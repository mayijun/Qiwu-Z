"""通用只读源路径/源内容分解探针（A818 工具化，source-usage-dual-endpoint-gate/v1）。

在任意兼容 JEPA ckpt + 评测 manifest 上逐记录做只读前向，覆盖：
- 路径分支：own/no_src/donor_full/donor_z_only/donor_src_only/zero_full/
  zero_z_only/zero_src_only/query_only/donor_z_no_src/zero_z_no_src；
- 源内容分支（mean/resid/perm/own_resid_shift）；
- 由源内容变体构造 z 的 masked/own 分支。

输出逐记录 CE、logit RMS、z 位移与 derived 双端点指标（masked_z_donor_resid
主内容端点、masked_donor_z/masked_z_donor_mean 均值端点等）。不训练、不改默认、
不绑定 run/ckpt/实验编号；protocol 见 dev/common/source_usage_gate.py。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dev.common import source_usage_gate as gate
from dev.common import sca_attention as sa

BRANCH_NAMES = (
    "own", "no_src", "donor_full", "donor_z_only", "donor_src_only",
    "zero_full", "zero_z_only", "zero_src_only", "query_only",
    "donor_z_no_src", "zero_z_no_src",
    "own_mean", "donor_mean", "donor_resid", "own_resid_shift", "own_perm",
    "donor_z_own_mean", "donor_z_donor_mean", "donor_z_donor_resid",
    "donor_z_own_perm",
    "z_own_mean_src_own", "z_donor_mean_src_own", "z_donor_resid_src_own",
    "z_own_perm_src_own", "z_own_resid_shift_src_own",
    "z_own_mean_src_no_src", "z_donor_mean_src_no_src",
    "z_donor_resid_src_no_src", "z_own_perm_src_no_src",
    "z_own_resid_shift_src_no_src",
)
Z_PAIRS = (
    "D_base", "D_zero", "D_query",
    "D_donor_mean", "D_donor_resid", "D_own_mean", "D_own_perm",
    "D_own_resid_shift",
)
SCHEMA = "source-path-decomp-probe/v1"
_READER_BATCH_MAX = 16
_DECODER_BATCH_MAX = 16
_POSITION_LOGIT_BUDGET = 512 << 20  # target-position logits fp32 字节预算（512MiB）


def _expand_batch(t, bsz):
    if t is None:
        return None
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if int(t.size(0)) == 1 and bsz > 1:
        return t.expand(bsz, *t.shape[1:])
    return t


def _batched_reader_z(model, q_z, q_valid, sources, source_valids):
    """一次批量计算多个图片源变体的 txt_from_img 输出（保持 per-record [1,...]）。"""
    n = len(sources)
    outs = []
    for start in range(0, n, _READER_BATCH_MAX):
        end = min(n, start + _READER_BATCH_MAX)
        b = end - start
        q = _expand_batch(q_z, b).contiguous()
        qv = _expand_batch(q_valid, b)
        src = torch.cat([sources[i] for i in range(start, end)], dim=0)
        sv = torch.cat([source_valids[i] for i in range(start, end)], dim=0)
        z = model.txt_from_img(q, src, q_valid=qv, source_valid=sv)
        outs.extend(z[i:i + 1] for i in range(b))
    return outs


def _decoder_pos_logits(model, z_stack, valid, src_stack, sv_stack,
                        pos_idx, chunk_cap, *, capture=None, capture_sink=None,
                        wanted=None, base_index=0):
    """批量 decoder 前向，只对 pos_idx 位置物化 head logits（float）。

    与 ``_dec`` + 全序列 logits 后取位置数值等价；按 logits 字节预算分块，
    避免 batch x 全序列 x vocab 的显存/带宽开销。传入 ``capture`` 时同时
    收集 ``text_decoder.source_cross_attn`` pre-hook 输入中 wanted 分支行。
    """
    bsz = int(z_stack.size(0))
    head = model.text_decoder.head
    vocab = int(getattr(head, "out_features", 0)) or 1
    p_count = int(pos_idx.numel())
    per_row_bytes = max(1, p_count) * vocab * 4
    chunk = max(1, min(bsz, int(_DECODER_BATCH_MAX),
                       int(chunk_cap // per_row_bytes)))
    valid_b = _expand_batch(valid, bsz)
    outs = []
    for start in range(0, bsz, chunk):
        end = min(bsz, start + chunk)
        if capture is not None:
            capture.last = None
        h = model.text_decoder(
            z_stack[start:end], valid=valid_b[start:end], return_logits=False,
            source=src_stack[start:end], source_valid=sv_stack[start:end])
        if capture is not None:
            if capture.last is None:
                raise RuntimeError(
                    "SCA pre-hook did not fire during source_path_decomp")
            cap = capture.last
            for i in range(end - start):
                gi = base_index + start + i
                if wanted is None or gi in wanted:
                    if capture_sink is not None:
                        capture_sink[gi] = tuple(
                            None if t is None else t[i:i + 1] for t in cap)
        h_pos = h[:, pos_idx, :]
        outs.append(head(h_pos).float())
    return torch.cat(outs, dim=0)


def set_deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=True)


def ce_at(logits, tokens, positions):
    if not positions:
        return None
    idx = torch.tensor(positions, dtype=torch.long, device=logits.device)
    return float(F.cross_entropy(logits[0, idx].float(),
                                 tokens[0, idx].to(logits.device),
                                 reduction="mean").item())


def logit_rms_at(logits_a, logits_b, positions):
    if not positions:
        return None
    idx = torch.tensor(positions, dtype=torch.long, device=logits_a.device)
    d = logits_a[0, idx].float() - logits_b[0, idx].float()
    return float(d.norm(dim=-1).mean().item())


def _l2_mean(t, positions):
    idx = torch.tensor(positions, dtype=torch.long, device=t.device)
    return float(t[0, idx].float().norm(dim=-1).mean().item())


def _valid_mean(src, valid):
    w = valid.to(src.dtype).unsqueeze(-1)
    return (src * w).sum(dim=1, keepdim=True) / w.sum(
        dim=1, keepdim=True).clamp_min(1.0)


def _mean_repeat(src, valid):
    return _valid_mean(src, valid).expand_as(src).clone()


def _masked_put(valid_mask, values):
    return torch.where(valid_mask.unsqueeze(-1), values, torch.zeros_like(values))


def make_source_variants(own_src, own_valid, donor_src, donor_valid,
                         perm_seed=20261230):
    """Source-content variants (mean/resid/perm/own_resid_shift/no_src)."""
    if own_src.shape != donor_src.shape:
        raise ValueError(
            f"own/donor source shape mismatch {tuple(own_src.shape)} vs "
            f"{tuple(donor_src.shape)}")
    own = own_src.detach().clone()
    donor = donor_src.detach().clone()
    ov = own_valid.detach().clone().to(torch.bool)
    dv = donor_valid.detach().clone().to(torch.bool)
    if ov.dim() == 1:
        ov = ov.unsqueeze(0).expand(own.size(0), -1)
    if dv.dim() == 1:
        dv = dv.unsqueeze(0).expand(donor.size(0), -1)
    if ov.shape != own.shape[:2] or dv.shape != donor.shape[:2]:
        raise ValueError("source_valid shape mismatch")
    own_mean_rep = _mean_repeat(own, ov)
    donor_mean_rep = _mean_repeat(donor, dv)
    donor_res = _masked_put(ov, donor - _mean_repeat(donor, dv))
    donor_res = torch.where(ov.unsqueeze(-1), own_mean_rep + donor_res,
                            torch.zeros_like(own))
    own_res_shift = torch.where(
        ov.unsqueeze(-1), donor_mean_rep + (own - own_mean_rep),
        torch.zeros_like(own))
    g = torch.Generator(device="cpu")
    g.manual_seed(int(perm_seed))
    own_perm = torch.zeros_like(own)
    for b in range(own.size(0)):
        idx = torch.nonzero(ov[b], as_tuple=False).flatten()
        n = int(idx.numel())
        if n <= 1:
            own_perm[b] = own[b]
            continue
        perm = torch.randperm(n, generator=g)
        own_perm[b, idx] = own[b, idx[perm]]
    zeros = torch.zeros_like(own)
    invalid = torch.zeros_like(ov)
    return {
        "own_mean": (_masked_put(ov, own_mean_rep), ov),
        "donor_mean": (_masked_put(dv, donor_mean_rep), dv),
        "donor_resid": (donor_res, ov),
        "own_resid_shift": (own_res_shift, ov),
        "own_perm": (own_perm, ov),
        "no_src": (zeros, invalid),
    }


def _dec(model, z, valid, src, sv):
    return model.text_decoder(z, valid=valid, source=src, source_valid=sv)


_ATTN_BRANCH_INDEX = {
    "own": BRANCH_NAMES.index("own"),
    "perm": BRANCH_NAMES.index("own_perm"),
    "donor_src": BRANCH_NAMES.index("donor_src_only"),
    "donor_z": BRANCH_NAMES.index("donor_z_only"),
}
_ATTN_WANTED = frozenset(_ATTN_BRANCH_INDEX.values())


def _run_record_impl(model, q_z, q_valid, own_img_z, own_valid, donor_img_z,
                     donor_valid, zero_img_z, zero_valid, valid, tokens,
                     subsets, *, sca_mod=None, capture=None):
    variants = make_source_variants(own_img_z, own_valid, donor_img_z,
                                    donor_valid)
    active_subs = [sub for sub, pos in subsets.items() if pos]
    if not active_subs:
        attn_row = (sa.row_from_stats({}, {}, own_valid)
                    if sca_mod is not None else None)
        return {}, attn_row
    with torch.no_grad():
        z_list = _batched_reader_z(
            model, q_z, q_valid,
            [own_img_z, donor_img_z, zero_img_z, zero_img_z,
             variants["own_mean"][0], variants["donor_mean"][0],
             variants["donor_resid"][0], variants["own_perm"][0],
             variants["own_resid_shift"][0]],
            [own_valid, donor_valid, own_valid, zero_valid,
             variants["own_mean"][1], variants["donor_mean"][1],
             variants["donor_resid"][1], variants["own_perm"][1],
             variants["own_resid_shift"][1]],
        )
    (z_own, z_donor, z_zero, z_query, z_own_mean, z_donor_mean,
     z_donor_resid, z_own_perm, z_own_resid_shift) = z_list
    branches = {
        "own": (z_own, own_img_z, own_valid),
        "no_src": (z_own, zero_img_z, zero_valid),
        "donor_full": (z_donor, donor_img_z, donor_valid),
        "donor_z_only": (z_donor, own_img_z, own_valid),
        "donor_src_only": (z_own, donor_img_z, donor_valid),
        "zero_full": (z_zero, zero_img_z, own_valid),
        "zero_z_only": (z_zero, own_img_z, own_valid),
        "zero_src_only": (z_own, zero_img_z, own_valid),
        "query_only": (z_query, zero_img_z, zero_valid),
        "donor_z_no_src": (z_donor, zero_img_z, zero_valid),
        "zero_z_no_src": (z_zero, zero_img_z, zero_valid),
        "own_mean": (z_own,) + variants["own_mean"],
        "donor_mean": (z_own,) + variants["donor_mean"],
        "donor_resid": (z_own,) + variants["donor_resid"],
        "own_resid_shift": (z_own,) + variants["own_resid_shift"],
        "own_perm": (z_own,) + variants["own_perm"],
        "donor_z_own_mean": (z_donor,) + variants["own_mean"],
        "donor_z_donor_mean": (z_donor,) + variants["donor_mean"],
        "donor_z_donor_resid": (z_donor,) + variants["donor_resid"],
        "donor_z_own_perm": (z_donor,) + variants["own_perm"],
        "z_own_mean_src_own": (z_own_mean, own_img_z, own_valid),
        "z_donor_mean_src_own": (z_donor_mean, own_img_z, own_valid),
        "z_donor_resid_src_own": (z_donor_resid, own_img_z, own_valid),
        "z_own_perm_src_own": (z_own_perm, own_img_z, own_valid),
        "z_own_resid_shift_src_own": (z_own_resid_shift, own_img_z,
                                      own_valid),
        "z_own_mean_src_no_src": (z_own_mean, zero_img_z, zero_valid),
        "z_donor_mean_src_no_src": (z_donor_mean, zero_img_z, zero_valid),
        "z_donor_resid_src_no_src": (z_donor_resid, zero_img_z, zero_valid),
        "z_own_perm_src_no_src": (z_own_perm, zero_img_z, zero_valid),
        "z_own_resid_shift_src_no_src": (z_own_resid_shift, zero_img_z,
                                         zero_valid),
    }
    assert set(branches) == set(BRANCH_NAMES)
    row = {}
    device = z_own.device
    union_pos = sorted({int(p) for sub in active_subs for p in subsets[sub]})
    pos_idx = torch.tensor(union_pos, dtype=torch.long, device=device)
    union_of = {p: i for i, p in enumerate(union_pos)}
    sub_idx = {sub: torch.tensor([union_of[int(p)] for p in subsets[sub]],
                                 dtype=torch.long, device=device)
               for sub in active_subs}
    tok_sub = {sub: tokens[0, subsets[sub]].to(device) for sub in active_subs}
    branch_list = [branches[name] for name in BRANCH_NAMES]
    captured = {} if sca_mod is not None else None
    attn_row = None
    with torch.no_grad():
        own_logits = None
        own_ce_t = {}
        ce_chunks = {sub: [] for sub in active_subs}
        rms_chunks = {sub: [] for sub in active_subs}
        n_rem = len(BRANCH_NAMES) - 1
        head = model.text_decoder.head
        vocab = int(getattr(head, "out_features", 0)) or 1
        per_row_bytes = max(1, len(union_pos)) * vocab * 4
        chunk = max(1, min(len(BRANCH_NAMES), _DECODER_BATCH_MAX,
                           int(_POSITION_LOGIT_BUDGET // per_row_bytes)))
        for start in range(0, len(BRANCH_NAMES), chunk):
            end = min(len(BRANCH_NAMES), start + chunk)
            z_c = torch.cat([branch_list[i][0] for i in range(start, end)], 0)
            src_c = torch.cat([branch_list[i][1] for i in range(start, end)], 0)
            sv_c = torch.cat([branch_list[i][2] for i in range(start, end)], 0)
            logits_c = _decoder_pos_logits(
                model, z_c, valid, src_c, sv_c, pos_idx,
                _POSITION_LOGIT_BUDGET,
                capture=capture if sca_mod is not None else None,
                capture_sink=captured, wanted=_ATTN_WANTED, base_index=start)
            if start == 0:
                own_logits = logits_c[0:1]
                for sub in active_subs:
                    t = sub_idx[sub]
                    own_ce_t[sub] = F.cross_entropy(
                        own_logits[0, t, :], tok_sub[sub], reduction="mean")
                logits_c = logits_c[1:]
            b = int(logits_c.size(0))
            if b > 0:
                for sub in active_subs:
                    t = sub_idx[sub]
                    k = int(t.numel())
                    ce = F.cross_entropy(
                        logits_c[:, t, :].reshape(b * k, -1),
                        tok_sub[sub].unsqueeze(0).expand(b, k).reshape(-1),
                        reduction="none").view(b, k).mean(dim=1)
                    d = own_logits[0:1, t, :] - logits_c[:, t, :]
                    rms = d.norm(dim=-1).mean(dim=1)
                    ce_chunks[sub].append(ce)
                    rms_chunks[sub].append(rms)
            del logits_c, z_c, src_c, sv_c
        z_diffs = {
            "D_base": z_own - z_donor,
            "D_zero": z_own - z_zero,
            "D_query": z_own - z_query,
            "D_donor_mean": z_own - z_donor_mean,
            "D_donor_resid": z_own - z_donor_resid,
            "D_own_mean": z_own - z_own_mean,
            "D_own_perm": z_own - z_own_perm,
            "D_own_resid_shift": z_own - z_own_resid_shift,
        }
        z_stack = torch.cat(
            [z_own[0:1, pos_idx, :].float()] +
            [z_diffs[k][0:1, pos_idx, :].float() for k in Z_PAIRS], dim=0)
        z_by_sub = {}
        for sub in active_subs:
            z_by_sub[sub] = (z_stack[:, sub_idx[sub], :]
                             .norm(dim=-1).mean(dim=1))
        own_ce_list = [own_ce_t[sub].reshape(1) for sub in active_subs]
        ce_by_sub = {sub: torch.cat(ce_chunks[sub], dim=0)
                     for sub in active_subs}
        rms_by_sub = {sub: torch.cat(rms_chunks[sub], dim=0)
                      for sub in active_subs}
        flat = torch.cat(
            own_ce_list +
            [ce_by_sub[sub] for sub in active_subs] +
            [rms_by_sub[sub] for sub in active_subs] +
            [z_by_sub[sub] for sub in active_subs], dim=0)
        vals = flat.detach().cpu().tolist()
        if sca_mod is not None:
            missing = _ATTN_WANTED - set(captured)
            if missing:
                raise RuntimeError(
                    f"SCA capture missing branch rows: {sorted(missing)}")
            ordered = [_ATTN_BRANCH_INDEX[name] for name in sa.BRANCHES]
            h4 = torch.cat([captured[i][0] for i in ordered], dim=0)
            src4 = torch.cat([captured[i][1] for i in ordered], dim=0)
            sv_rows = [captured[i][2] for i in ordered]
            if all(t is None for t in sv_rows):
                sv4 = None
            elif any(t is None for t in sv_rows):
                raise ValueError("mixed None/non-None source_valid in SCA capture")
            else:
                sv4 = torch.cat(sv_rows, dim=0)
            stats_by = sa.stats_from_batch(sca_mod, h4, src4, sv4)
            attn_row = sa.row_from_stats(stats_by, subsets, own_valid)
    cursor = 0
    own_ce_vals = {}
    for sub in active_subs:
        own_ce_vals[sub] = vals[cursor]
        cursor += 1
    ce_vals = {}
    for sub in active_subs:
        ce_vals[sub] = vals[cursor:cursor + n_rem]
        cursor += n_rem
    rms_vals = {}
    for sub in active_subs:
        rms_vals[sub] = vals[cursor:cursor + n_rem]
        cursor += n_rem
    z_vals = {}
    for sub in active_subs:
        z_vals[sub] = vals[cursor:cursor + len(Z_PAIRS) + 1]
        cursor += len(Z_PAIRS) + 1
    for sub in active_subs:
        row[f"{sub}_ce_own"] = own_ce_vals[sub]
        row[f"{sub}_ce_delta_own"] = 0.0
        row[f"{sub}_logit_rms_own"] = 0.0
    for j, name in enumerate(BRANCH_NAMES[1:]):
        for sub in active_subs:
            ce = ce_vals[sub][j]
            row[f"{sub}_ce_{name}"] = ce
            row[f"{sub}_ce_delta_{name}"] = ce - own_ce_vals[sub]
            row[f"{sub}_logit_rms_{name}"] = rms_vals[sub][j]
    for sub in active_subs:
        zs = z_vals[sub]
        row[f"{sub}_z_rms"] = zs[0]
        for j, k in enumerate(Z_PAIRS):
            row[f"{sub}_{k}"] = zs[j + 1]
    return row, attn_row


def run_record(model, q_z, q_valid, own_img_z, own_valid, donor_img_z,
               donor_valid, zero_img_z, zero_valid, valid, tokens, subsets):
    row, _ = _run_record_impl(
        model, q_z, q_valid, own_img_z, own_valid, donor_img_z, donor_valid,
        zero_img_z, zero_valid, valid, tokens, subsets)
    return row


def run_record_with_attention(
        model, sca_mod, capture, q_z, q_valid, own_img_z, own_valid,
        donor_img_z, donor_valid, zero_img_z, zero_valid, valid, tokens,
        subsets):
    """Reuse source_path_decomp's batched decoder pass to score SCA attention.

    Returns ``(source_path_row, attention_row)``; attention branches map to
    source_path_decomp branches: own, own_perm, donor_src_only, donor_z_only.
    """
    return _run_record_impl(
        model, q_z, q_valid, own_img_z, own_valid, donor_img_z, donor_valid,
        zero_img_z, zero_valid, valid, tokens, subsets,
        sca_mod=sca_mod, capture=capture)


def synthetic_test():
    torch.manual_seed(0)
    own = torch.randn(1, 6, 4)
    donor = torch.randn(1, 6, 4)
    valid = torch.ones(1, 6, dtype=torch.bool)
    valid[0, 5] = False
    variants = make_source_variants(own, valid, donor, valid)
    for k, (src, sv) in variants.items():
        assert src.shape == own.shape, (k, src.shape)
        assert sv.shape == valid.shape, (k, sv.shape)
        assert torch.isfinite(src).all(), k
    om = variants["own_mean"][0]
    mean_ref = own[0, :5].mean(dim=0)
    assert torch.allclose(om[0, :5], mean_ref.expand(5, 4), atol=1e-5)
    op = variants["own_perm"][0]
    assert torch.allclose(op[0, :5].sort(dim=0).values,
                          own[0, :5].sort(dim=0).values, atol=1e-6)
    assert torch.allclose(op[0, :5].mean(dim=0), mean_ref, atol=1e-5)
    dr = variants["donor_resid"][0]
    assert torch.allclose(dr[0, :5].mean(dim=0), mean_ref, atol=1e-5)
    assert len(BRANCH_NAMES) == len(set(BRANCH_NAMES)) == 30
    gate.self_test()
    print(json.dumps({"ok": True, "schema": SCHEMA, "contract":
                      gate.GATE_CONTRACT, "n_branches": len(BRANCH_NAMES),
                      "kinds": sorted(variants)}, ensure_ascii=False))
    return {"ok": True}


def paired_compare_files(a_path, b_path, reps=2000, seed=42, margins=None,
                         rows_a=None):
    """Paired D011 gate comparison B-A from two source_path_decomp probe JSONs."""
    a_obj = ({"rows": rows_a} if rows_a is not None
             else json.loads(Path(a_path).read_text(encoding="utf-8")))
    b_obj = json.loads(Path(b_path).read_text(encoding="utf-8"))
    ra = gate.rows_from_probe_json(a_obj)
    rb = gate.rows_from_probe_json(b_obj)
    assessment = gate.assess_pair(ra, rb, reps=reps, seed=seed, margins=margins)
    return {
        "schema": "source-usage-paired/v1",
        "gate_contract": gate.GATE_CONTRACT,
        "a": str(a_path), "b": str(b_path),
        "a_sha256": (gate.sha256_file(Path(a_path))
                     if Path(a_path).exists() else None),
        "b_sha256": gate.sha256_file(Path(b_path)),
        "reps": int(reps), "seed": int(seed),
        "margins": margins,
        "assessment": assessment,
    }


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if getattr(args, "self_test", False):
        return 0 if synthetic_test().get("ok") else 1
    if not all((getattr(args, "ckpt", ""), getattr(args, "manifest", ""),
                getattr(args, "out", ""))):
        raise SystemExit("source_path_decomp needs --ckpt --manifest --out")
    set_deterministic()
    device = torch.device(getattr(args, "device", "cpu"))
    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    from dev.common.ckpt import load_blob, build_model
    from dev.common import reconstruction_eval as rec

    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True,
                                  disable_gauge=False)
    model.eval()
    for m in model.modules():
        m.eval()
    if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
        raise SystemExit(
            "source_path_decomp fail-closed: decoder_source_cross_attn is not True")
    attn_out = getattr(args, "attention_out", "") or ""
    sca_mod = None
    capture = None
    attn_handle = None
    if attn_out:
        sca_mod = getattr(model.text_decoder, "source_cross_attn", None)
        if sca_mod is None:
            raise SystemExit(
                "source_path_decomp --attention-out fail-closed: "
                "text_decoder.source_cross_attn missing")
        capture = sa.SCACapture()
        attn_handle = sca_mod.register_forward_pre_hook(capture.hook)
    records, _ = rec.load_records(args.manifest)
    if int(getattr(args, "max_records", 0) or 0) > 0:
        records = records[:int(args.max_records)]
    donors = rec._resolve_donors(records, "cyclic")
    loader = rec.make_cli_image_loader(cfg)
    feature_cache = rec.make_eval_feature_cache(args.ckpt, device=device)
    pad_id = rec._pad_id(tok, records[0])
    mask_id = rec._mask_id(tok, records[0])
    weights = {}
    wpath = getattr(args, "weights", "") or ""
    if wpath:
        with open(wpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pos = [int(p) for p in (r.get("positions") or [])]
                pc = [float(v) for v in (r.get("p_cross") or [])]
                weights[str(r["id"])] = {p: v for p, v in zip(pos, pc)}
    rows, attn_rows, errors = [], [], []
    t0 = time.time()
    for idx, record in enumerate(records):
        try:
            rid = str(record.get("id", ""))
            tokens = rec._text_tokens(record, tok, int(cfg.text_len)).to(device)
            valid = tokens != pad_id
            target_positions = rec._target_positions(record, valid)
            query = rec._query_tokens(
                record, tok, int(cfg.text_len), target_positions,
                pad_id, mask_id).to(device)
            donor_i = donors[idx]
            if donor_i is None:
                raise ValueError("no cyclic donor")
            donor_record = records[int(donor_i)]
            with torch.no_grad():
                q_z, q_valid = rec._text_feature(model, query, pad_id)
                own_img_z, own_valid = rec._cached_image_feature(
                    model, record, cfg, loader, device, feature_cache)
                donor_img_z, donor_valid = rec._cached_image_feature(
                    model, donor_record, cfg, loader, device, feature_cache)
                zero_img_z = torch.zeros_like(own_img_z)
                zero_valid = torch.zeros_like(own_valid)
                spans = record.get("spans") or []
                tp_set = set(int(p) for p in target_positions)
                sd = sorted({int(p) for sp in spans
                             if str(sp.get("role", "")) == "source_decidable"
                             for p in (sp.get("positions") or [])
                             if int(p) in tp_set})
                qc = sorted({int(p) for sp in spans
                             if str(sp.get("role", "")) == "query_context"
                             for p in (sp.get("positions") or [])
                             if int(p) in tp_set})
                pmap = weights.get(rid, {})
                p_sd = [float(pmap.get(p, 0.0)) for p in sd]
                shared = [p for p in sd
                          if float(pmap.get(p, 0.0)) >= 0.15]
                sd_lo = [p for p in sd if float(pmap.get(p, 0.0)) < 0.15]
                subsets = {
                    "all_tgt": target_positions, "sd": sd, "qc": qc,
                    "shared": shared, "sd_lo": sd_lo,
                }
                if sca_mod is not None:
                    row, attn_row = run_record_with_attention(
                        model, sca_mod, capture, q_z, q_valid, own_img_z,
                        own_valid, donor_img_z, donor_valid, zero_img_z,
                        zero_valid, valid, tokens, subsets)
                else:
                    row = run_record(
                        model, q_z, q_valid, own_img_z, own_valid, donor_img_z,
                        donor_valid, zero_img_z, zero_valid, valid, tokens,
                        subsets)
                    attn_row = None
            meta = {
                "record_id": rid,
                "n_target_positions": len(target_positions),
                "n_sd_positions": len(sd),
                "n_qc_positions": len(qc),
                "n_shared_positions": len(shared),
                "p_cross_sd_mean": (
                    sum(p_sd) / len(p_sd)) if p_sd else None,
            }
            row.update(meta)
            row = gate.derive_row_metrics(row)
            rows.append(row)
            if attn_row is not None:
                attn_row.update(meta)
                attn_rows.append(attn_row)
        except Exception as exc:
            errors.append({"idx": idx, "id": record.get("id"),
                           "error": f"{type(exc).__name__}: {exc}"})
            if len(errors) >= 3:
                break
        if (idx + 1) % 50 == 0:
            print(f"[source_path_decomp] {idx+1}/{len(records)} ok={len(rows)} "
                  f"err={len(errors)} elapsed={time.time()-t0:.1f}s",
                  flush=True)
    if attn_handle is not None:
        attn_handle.remove()
    if errors:
        raise SystemExit(f"source_path_decomp errors: {errors[:5]}")

    def agg(key):
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return {"records": gate.bootstrap_ci(
            vals, reps=int(getattr(args, "bootstrap_reps", 2000)), seed=seed),
            "n_records": len(vals)}
    all_keys = sorted({k for r in rows for k in r.keys()})
    metrics = {}
    for k in all_keys:
        if k in ("record_id", "p_cross_sd_mean"):
            continue
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in vals):
            metrics[k] = agg(k)
    n_hi = sum(1 for r in rows if r.get("n_shared_positions", 0) > 0)
    out = {
        "schema": SCHEMA, "gate_contract": gate.GATE_CONTRACT,
        "ckpt": args.ckpt,
        "ckpt_sha256": gate.sha256_file(Path(args.ckpt)),
        "manifest": args.manifest,
        "manifest_sha256": gate.sha256_file(Path(args.manifest)),
        "weights": wpath,
        "weights_sha256": (gate.sha256_file(Path(wpath)) if wpath else None),
        "device": str(device), "seed": seed,
        "n_records": len(records), "n_ok": len(rows),
        "n_errors": len(errors), "n_records_with_shared": n_hi,
        "n_branches": len(BRANCH_NAMES),
        "metrics": metrics, "rows": rows, "errors": errors[:50],
        "elapsed_s": time.time() - t0,
        "boundary": (
            "read-only generic source path + source-content decomposition "
            "probe (A818 toolized); decoder_source_cross_attn must be enabled; "
            "reports path branches, mean/resid/perm variants and dual-gate "
            "derived metrics; no training/parameter update/default change; "
            "descriptive only, not a gate authorization"),
    }
    out["script_sha256"] = gate.sha256_file(Path(__file__))
    cmp_path = getattr(args, "compare_json", "") or ""
    cmp_out = getattr(args, "compare_out", "") or ""
    if cmp_path:
        margins = None
        mp = getattr(args, "margins_json", "") or ""
        if mp:
            margins = json.loads(Path(mp).read_text(encoding="utf-8"))
        paired = paired_compare_files(
            args.out, cmp_path, reps=int(getattr(args, "bootstrap_reps", 2000)),
            seed=seed, margins=margins, rows_a=rows)
        if cmp_out:
            Path(cmp_out).parent.mkdir(parents=True, exist_ok=True)
            Path(cmp_out).write_text(
                json.dumps(paired, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
        else:
            out["paired"] = paired
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    attn_metrics = None
    attn_n_hi = 0
    if attn_out:
        reps = int(getattr(args, "bootstrap_reps", 2000))
        all_attn_keys = sorted({k for r in attn_rows for k in r.keys()})
        attn_metrics = {}
        for k in all_attn_keys:
            if k in ("record_id", "p_cross_sd_mean"):
                continue
            vals = [r.get(k) for r in attn_rows if r.get(k) is not None]
            if vals and all(isinstance(v, (int, float))
                            and not isinstance(v, bool) for v in vals):
                attn_metrics[k] = sa.agg(attn_rows, k, reps=reps, seed=seed)
        attn_n_hi = sum(
            1 for r in attn_rows if r.get("n_shared_positions", 0) > 0)
        attn_obj = {
            "schema": (getattr(args, "attention_schema", "") or sa.SCHEMA),
            "ckpt": args.ckpt,
            "ckpt_sha256": gate.sha256_file(Path(args.ckpt)),
            "manifest": args.manifest,
            "manifest_sha256": gate.sha256_file(Path(args.manifest)),
            "weights": wpath,
            "weights_sha256": (gate.sha256_file(Path(wpath))
                               if wpath else None),
            "script_sha256": gate.sha256_file(Path(__file__)),
            "device": str(device), "seed": seed,
            "n_records": len(records), "n_ok": len(attn_rows),
            "n_errors": len(errors), "n_records_with_shared": attn_n_hi,
            "branches": list(sa.BRANCHES),
            "sca_meta": sa.sca_meta(sca_mod),
            "sca_calls": int(capture.calls),
            "metrics": attn_metrics, "rows": attn_rows,
            "errors": errors[:50],
            "elapsed_s": out["elapsed_s"],
            "merged_from": "source_path_decomp",
            "boundary": (
                "read-only final decoder source cross-attention attention "
                "audit computed in the same batched decoder pass as "
                "source_path_decomp (branches own/own_perm/donor_src_only/"
                "donor_z_only); probs recomputed in float32 from captured "
                "pre-SCA h/source/source_valid; no training/parameter update/"
                "default change; descriptive diagnostics only, not a gate."),
        }
        Path(attn_out).parent.mkdir(parents=True, exist_ok=True)
        Path(attn_out).write_text(
            json.dumps(attn_obj, ensure_ascii=False, indent=1),
            encoding="utf-8")

    def g(k):
        x = metrics.get(k, {}).get("records")
        return None if x is None else x["mean"]
    summary = {
        "n_ok": len(rows), "n_errors": len(errors), "n_shared": n_hi,
        "sd_masked_z_donor_resid": g("sd_masked_z_donor_resid"),
        "sd_masked_donor_z": g("sd_masked_donor_z"),
        "sd_masked_z_donor_mean": g("sd_masked_z_donor_mean"),
        "sd_ce_own": g("sd_ce_own"),
        "sd_ce_delta_donor_full": g("sd_ce_delta_donor_full"),
        "sd_ce_delta_zero_full": g("sd_ce_delta_zero_full"),
        "elapsed_s": out["elapsed_s"],
    }
    if attn_out:
        def ga(k):
            x = attn_metrics.get(k, {}).get("records")
            return None if x is None else x["mean"]
        summary.update({
            "attention_out": attn_out,
            "attn_n_ok": len(attn_rows), "attn_n_shared": attn_n_hi,
            "sca_meta": sa.sca_meta(sca_mod),
            "sd_own_norm_entropy_mean": ga("sd_own_norm_entropy_mean"),
            "sd_own_tv_uniform_mean": ga("sd_own_tv_uniform_mean"),
            "sd_own_max_prob_mean": ga("sd_own_max_prob_mean"),
            "sd_own_eff_count_ratio_mean": ga("sd_own_eff_count_ratio_mean"),
            "sd_own_logit_std_mean": ga("sd_own_logit_std_mean"),
            "sd_tv_own_perm": ga("sd_tv_own_perm"),
            "sd_tv_own_donor_src": ga("sd_tv_own_donor_src"),
            "sd_tv_own_donor_z": ga("sd_tv_own_donor_z"),
        })
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--compare-json", default="",
                    help="optional other arm source_path_decomp JSON (B; paired diff B-A)")
    ap.add_argument("--compare-out", default="",
                    help="optional paired gate JSON path; default embedded in --out")
    ap.add_argument("--margins-json", default="",
                    help="optional JSON file with D011 guard margin overrides")
    ap.add_argument("--attention-out", default="",
                    help="optional merged SCA attention JSON output (same pass)")
    ap.add_argument("--attention-schema", default="",
                    help="optional schema override for merged attention JSON")
    ap.add_argument("--self-test", action="store_true")
    raise SystemExit(run_cli(ap.parse_args()))
