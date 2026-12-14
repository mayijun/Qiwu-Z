#!/usr/bin/env python
"""统一探针入口：新探针优先做成这里的子命令，而不是新增顶层 dev/probe_*.py。

用法::

    .venv/bin/python dev/probe.py --list
    .venv/bin/python dev/probe.py supply <ckpt> <manifest> --output s.json
    .venv/bin/python dev/probe.py pooled_geometry --features f.pt --output g.json

设计约束（见 AGENTS.md「dev/ 目录通用化约束」）：

* 兼容层：``dev/probe.py <name> ...`` 会转发到既有的 ``dev/probe_<name>.py``，
  原脚本路径继续可用，历史命令与 experiments/ 记录不受影响；
* 收敛层：新探针在本文件内用 ``@command("name")`` 注册 ``run(argv)`` 函数，
  共享 ``dev/common/`` 原语，不再新增顶层文件；
* 一次性分析（绑定某个实验编号、某个 run、某个一次性特征导出）不进入这里，
  写 ``/tmp/<task>/`` 或 ``experiments/<date>_<slug>/scripts/``；
* 准入校验：``python scripts/check_repo_hygiene.py --staged``（pre-commit 执行）。

新增子命令示例::

    @command("my_probe")
    def _my_probe(argv=None):
        ap = argparse.ArgumentParser(prog="dev/probe.py my_probe")
        ap.add_argument("--features", required=True)
        ap.add_argument("--output", required=True)
        args = ap.parse_args(argv)
        ...
        return 0
"""
from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMMANDS: dict[str, callable] = {}


def command(name: str):
    """把一个 run(argv) 函数注册为 probe.py 的子命令。"""
    def register(fn):
        COMMANDS[name] = fn
        return fn
    return register


def legacy_modules() -> dict[str, Path]:
    """``dev/probe_<name>.py`` 形式的既有探针，作为兼容层自动发现。"""
    found = {}
    for path in sorted((ROOT / 'dev').glob('probe_*.py')):
        found[path.stem[len('probe_'):]] = path
    return found


def _summary(path: Path) -> str:
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8', errors='replace'))) or ''
    except SyntaxError:
        return '(语法错误)'
    for line in doc.splitlines():
        line = line.strip()
        if line:
            return line[:88]
    return '(无 docstring)'


def _run_legacy(name: str, path: Path, argv: list[str]) -> int:
    module = importlib.import_module(f'dev.{path.stem}')
    entry = getattr(module, 'main', None)
    if entry is None:
        print(f"[probe] {path.name} 没有 main()，无法通过统一入口调用", file=sys.stderr)
        return 2
    takes_argv = bool(inspect.signature(entry).parameters)
    if takes_argv:
        result = entry(argv)
    else:
        # 旧脚本按 sys.argv 解析：临时替换成它期望的命令行形状。
        saved = sys.argv
        try:
            sys.argv = [f'dev/{path.name}', *argv]
            result = entry()
        finally:
            sys.argv = saved
    return 0 if result is None else int(result)


def list_commands() -> int:
    print('内置子命令（dev/probe.py 内注册）:')
    if COMMANDS:
        for name in sorted(COMMANDS):
            doc = (COMMANDS[name].__doc__ or '').strip().splitlines()
            print(f'  {name:32s} {doc[0][:70] if doc else ""}')
    else:
        print('  (空：新探针用 @command 注册)')
    legacy = legacy_modules()
    print(f'\n兼容层：dev/probe_<name>.py（{len(legacy)} 个，逐步收敛为内置子命令）:')
    for name, path in legacy.items():
        print(f'  {name:32s} {_summary(path)}')
    return 0


@command("geometry_audit")
def _geometry_audit(argv=None):
    """PR/谱几何口径与 manifold capacity 三量的只读审计。"""
    import json
    from pathlib import Path

    import torch

    ap = argparse.ArgumentParser(prog="dev/probe.py geometry_audit")
    ap.add_argument("--features", required=True,
                    help="特征 .pt/.npz：任意 [N,d] 或 [N,L,d] 张量，或含该键的 dict")
    ap.add_argument("--tensor-key", default="",
                    help="dict 内的特征键；缺省依次尝试 image_final_mean/pooled/features/z")
    ap.add_argument("--paired-key", default="",
                    help="可选配对特征键（同一 N），用于 RSA/配对检索")
    ap.add_argument("--labels-key", default="",
                    help="可选标签键： [N] 单标签或 [N,K] 多标签 bool")
    ap.add_argument("--captions-from", default="",
                    help="可选 eval .pt；用 caption 词频构造弱类标签")
    ap.add_argument("--min-df", type=int, default=12)
    ap.add_argument("--max-df", type=float, default=0.5)
    ap.add_argument("--top-words", type=int, default=40)
    ap.add_argument("--min-samples", type=int, default=12)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--n-eff", type=float, default=None,
                    help="可选有效样本数（如 EMA 的 1/eta）；只记录，不改分母")
    ap.add_argument("--shrink-grid", default="0,0.05,0.1,0.2,0.4")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    from dev.common import geometry

    def load_any(path):
        if str(path).endswith(".npz"):
            import numpy as np
            return dict(np.load(path))
        return torch.load(path, map_location="cpu", weights_only=False)

    blob = load_any(args.features)
    key = args.tensor_key
    if not key:
        for cand in ("image_final_mean", "pooled", "features", "z", "tokens"):
            if isinstance(blob, dict) and cand in blob:
                key = cand
                break
        if not key and isinstance(blob, torch.Tensor):
            key = "<tensor>"
    if not key:
        raise SystemExit(f"无法确定特征键，请用 --tensor-key；现有键：{list(blob)[:12]}")
    x = blob if key == "<tensor>" else blob[key]
    if isinstance(x, dict):
        raise SystemExit(f"键 {key} 是 dict，不是张量")
    if not hasattr(x, "shape") or x.ndim not in (2, 3):
        raise SystemExit(f"特征形状不支持：{getattr(x, 'shape', None)}")
    shape = tuple(x.shape)
    if x.ndim == 3:
        n, length, d = x.shape
        x_sample = x.mean(dim=1)
        x_flat = x.reshape(n * length, d)
        view = f"token_flatten[{length}]"
    else:
        x_sample = x
        x_flat = x
        view = "sample"

    shrinks = tuple(float(s) for s in args.shrink_grid.split(",") if s)
    report = {
        "schema": "geometry-audit/v1",
        "args": vars(args),
        "provenance": {"features": args.features, "tensor_key": key,
                       "shape": shape, "view": view},
        "sample_level": geometry.geometry_audit(
            x_sample, n_eff=args.n_eff, shrink_grid=shrinks),
    }
    if view != "sample":
        report["token_flat"] = geometry.geometry_audit(
            x_flat, n_eff=args.n_eff, shrink_grid=shrinks)

    if args.paired_key:
        y = blob[args.paired_key] if isinstance(blob, dict) else None
        if y is None:
            raise SystemExit(f"paired key 不存在：{args.paired_key}")
        if y.ndim == 3:
            y_sample = y.mean(dim=1)
        else:
            y_sample = y
        if y_sample.size(0) != x_sample.size(0):
            raise SystemExit("paired 特征行数与主特征不一致")
        report["paired"] = {
            "key": args.paired_key,
            "rsa_centered": geometry.rsa(x_sample, y_sample, center=True),
            "retrieval_centered": geometry.retrieval_top1(
                x_sample, y_sample, center=True),
            "rsa_raw": geometry.rsa(x_sample, y_sample, center=False),
        }

    names = None
    membership = None
    if args.labels_key:
        labels = blob[args.labels_key]
        labels = labels if hasattr(labels, "shape") else torch.tensor(labels)
        if labels.ndim == 1:
            vals = [v for v in labels.tolist() if int(v) >= 0]
            uniq = sorted(set(int(v) for v in vals))
            membership = torch.zeros(labels.numel(), len(uniq), dtype=torch.bool)
            for k, v in enumerate(uniq):
                membership[:, k] = labels == v
            names = [f"class_{v}" for v in uniq]
        elif labels.ndim == 2:
            membership = labels.bool()
            names = [f"class_{k}" for k in range(labels.size(1))]
        else:
            raise SystemExit("labels 只支持 [N] 或 [N,K]")
    elif args.captions_from:
        ev = torch.load(args.captions_from, map_location="cpu", weights_only=False)
        captions = list(ev.get("captions") or [])
        if len(captions) != x_sample.size(0):
            raise SystemExit(
                f"caption 行数 {len(captions)} 与特征行数 {x_sample.size(0)} 不一致")
        names, membership = geometry.caption_word_labels(
            captions, min_df=args.min_df, max_df=args.max_df,
            top_words=args.top_words)
        report["label_source"] = {"type": "caption_word_presence",
                                  "captions_from": args.captions_from,
                                  "names": names,
                                  "df": membership.sum(0).tolist()}
    if membership is not None:
        report["manifold"] = geometry.manifold_audit(
            x_sample, membership, names, min_samples=args.min_samples,
            folds=args.folds)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({
        "output": args.output,
        "sample_pr_d": report["sample_level"]["views"]["centered_covariance"].get("pr_over_d"),
        "sample_rank99": report["sample_level"]["views"]["centered_covariance"].get("rank99"),
        "normalized_pr_d": report["sample_level"]["views"]["l2_normalized_centered"].get("pr_over_d"),
        "manifold": None if "manifold" not in report else {
            "n_classes": report["manifold"].get("n_classes"),
            "mean_dim_pr": report["manifold"].get("mean_dim_pr"),
            "ridge_macro_auc": report["manifold"].get("ridge_macro_auc"),
            "inter_class_corr_abs": report["manifold"].get("inter_class_corr_abs"),
        },
    }, ensure_ascii=False))
    return 0


def _mean_numeric(rows):
    """对逐样本 dict 的数值叶做均值聚合；非数值原样保留。"""
    if not rows:
        return {}
    out = {}
    keys = rows[0].keys()
    for k in keys:
        vals = [r.get(k) for r in rows]
        if all(isinstance(v, (int, float)) and v is not None for v in vals):
            out[k] = float(sum(vals) / len(vals))
        elif all(isinstance(v, dict) for v in vals):
            out[k] = _mean_numeric(vals)
        elif all(isinstance(v, list) and v and isinstance(v[0], dict) for v in vals):
            # 逐 probe 的 dict 列表：按 index 求均值，避免把第一条样本当聚合。
            m = min(len(v) for v in vals)
            out[k] = [_mean_numeric([v[i] for v in vals]) for i in range(m)]
        elif all(isinstance(v, list) and v and isinstance(v[0], (int, float)) for v in vals):
            out[k] = float(sum(sum(v) for v in vals) / sum(len(v) for v in vals))
        else:
            out[k] = vals[0]
    return out


@command("reader_rank")
def _reader_rank(argv=None):
    """验证 target-query reader 的有效秩/带宽：输出秩、梯度秩、注意力弥散、RSA。"""
    import json
    import math
    import os
    from pathlib import Path

    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser(prog="dev/probe.py reader_rank")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-pt", required=True)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--probes", type=int, default=16)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--pad-id", type=int, default=None)
    ap.add_argument("--mask-id", type=int, default=None)
    ap.add_argument("--attn-topk", type=int, default=None,
                    help="覆盖 cross_txt_attn_topk（0=旧 softmax；>0=top-k 支撑）")
    ap.add_argument("--attn-temp", type=float, default=None,
                    help="覆盖 cross_txt_attn_temp（1=旧行为）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-download", action="store_true",
                    help="允许 HF 在线解析；默认离线，避免诊断卡在 Hub 重试")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from dev.common import geometry
    from dev.common.eval_set import load_fixed_eval
    from model import MultimodalJEPA
    from model.config import config_from_checkpoint

    torch.set_num_threads(min(8, torch.get_num_threads()))
    try:
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    except (RuntimeError, TypeError):
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # 优化器状态对只读探针无用，先释放，避免 0.3B/0.7B ckpt 的峰值翻倍。
    blob.pop("optimizer", None)
    blob.pop("flow_optimizer", None)
    cfg = config_from_checkpoint(blob["cfg"])
    if args.attn_topk is not None or args.attn_temp is not None:
        if str(getattr(cfg, "cross_txt_reader", "attention")) != "attention":
            raise SystemExit("--attn-topk/--attn-temp 只支持 cross_txt_reader=attention")
        if args.attn_topk is not None:
            if int(args.attn_topk) < 0:
                raise SystemExit("--attn-topk 必须 >=0")
            cfg.cross_txt_attn_topk = int(args.attn_topk)
        if args.attn_temp is not None:
            if not math.isfinite(float(args.attn_temp)) or float(args.attn_temp) <= 0.0:
                raise SystemExit("--attn-temp 必须为正有限数")
            cfg.cross_txt_attn_temp = float(args.attn_temp)
    model = MultimodalJEPA(cfg, int(blob["vocab_size"]))
    model.load_state_dict_for_restore(blob["model"], strict=False)
    model.restore_missing_targets_from_online(blob["model"])
    blob.pop("model", None)
    model.to(torch.device(args.device)).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    images, text_ids, captions, _meta = load_fixed_eval(args.eval_pt)
    pad = args.pad_id
    if pad is None:
        pad = int(torch.mode(text_ids[:, -1]).values.item())
    mask = args.mask_id
    if mask is None:
        mask = int((blob.get("tokenizer_meta") or {}).get("mask_id", 4))
    reader = model.txt_from_img
    has_attn = hasattr(reader, "qkv")
    dim = int(cfg.dim)
    heads = int(getattr(reader, "heads", getattr(cfg, "heads", 1)))
    head_dim = dim // max(heads, 1)
    g = torch.Generator().manual_seed(int(args.seed))

    rows = []
    pooled_src, pooled_z, pooled_h = [], [], []
    for r in range(args.start, min(args.start + args.samples, images.size(0))):
        img = images[r].float().div(255.0).unsqueeze(0)
        ids = text_ids[r].long().unsqueeze(0)
        ce = ids != pad
        qids = ids.clone()
        qids[ce] = mask
        with torch.no_grad():
            src, valid = model.image_online(img)
            V, _ = model.text_online(qids, pad_id=pad)
            z0 = model.txt_from_img(V, src, q_valid=ce, source_valid=valid)
            h0 = model.text_decoder(z0, valid=ce, return_logits=False)
        sv = src[0][valid[0]]
        zv = z0[0][ce[0]]
        hv = h0[0][ce[0]]
        n_src, n_q = int(sv.size(0)), int(zv.size(0))
        src_spec = geometry.spectrum_report(sv, center=True)
        z_spec = geometry.spectrum_report(zv, center=True)
        h_spec = geometry.spectrum_report(hv, center=True)
        # 消息 vs query 残差：top-k 只能改消息；若消息远小于 query，锐化不会改变输出。
        with torch.no_grad():
            q_in = V if getattr(reader, "q_adapter", None) is None else reader.q_adapter(V)
            msg = reader._attend(q_in, src, valid)
        msg_norm = float(msg[0][ce[0]].norm(dim=-1).mean())
        q_norm = float(q_in[0][ce[0]].norm(dim=-1).mean())
        out_norm = float(z0[0][ce[0]].norm(dim=-1).mean())
        row = {
            "row": r,
            "caption": captions[r] if r < len(captions) else "",
            "n_source": n_src,
            "n_query": n_q,
            "message_norm": msg_norm,
            "query_norm": q_norm,
            "reader_out_norm": out_norm,
            "message_over_query": msg_norm / max(q_norm, 1e-12),
            "reader_out_over_query": out_norm / max(q_norm, 1e-12),
            "source": src_spec,
            "reader_out": z_spec,
            "decoder_out": h_spec,
            # 球面口径：与余弦读出匹配的几何；用于检查 PR/谱是否依赖归一化。
            "source_normalized": geometry.spectrum_report(
                F.normalize(sv, dim=-1, eps=1e-12), center=True),
            "reader_normalized": geometry.spectrum_report(
                F.normalize(zv, dim=-1, eps=1e-12), center=True),
            "decoder_normalized": geometry.spectrum_report(
                F.normalize(hv, dim=-1, eps=1e-12), center=True),
            "reader_rank_over_query": (
                z_spec.get("rank99") / max(n_q - 1, 1)) if z_spec.get("valid") else None,
            "reader_pr_over_source_pr": (
                z_spec.get("participation_ratio", 0.0) /
                max(src_spec.get("participation_ratio", 0.0), 1e-12)
                if z_spec.get("valid") and src_spec.get("valid") else None),
        }

        # 梯度秩：输出端的随机线性泛函回传到 source token。
        src_req = src.detach().clone().requires_grad_(True)
        z = model.txt_from_img(V, src_req, q_valid=ce, source_valid=valid)
        k_probe = max(1, min(int(args.probes), n_q))
        per_probe, flats, flat_grads = [], [], []
        for k in range(k_probe):
            v = torch.randn(z.shape, generator=g, dtype=z.dtype)
            v = v * ce.unsqueeze(-1).to(v.dtype)
            grad = torch.autograd.grad(
                (z * v).sum(), src_req, retain_graph=(k + 1 < k_probe))[0]
            gv = grad[0][valid[0]]
            gs = geometry.spectrum_report(gv, center=False)
            gc = geometry.spectrum_report(gv, center=True)
            gn = F.normalize(gv, dim=-1, eps=1e-12)
            cos = gn @ gn.t()
            off = cos[~torch.eye(cos.size(0), dtype=torch.bool)]
            per_probe.append({
                "pr_over_d": gs.get("pr_over_d"),
                "rank99": gs.get("rank99"),
                "centered_rank99": gc.get("rank99"),
                "row_cos_abs_mean": float(off.abs().mean()) if off.numel() else None,
            })
            flat_grads.append(gv.reshape(-1))
        stacked = torch.stack(flat_grads)
        grad_spec = geometry.spectrum_report(stacked, center=False)
        row["grad"] = {
            "probes": k_probe,
            "per_probe": per_probe,
            "stacked": grad_spec,
            "stacked_rank_over_probes": (
                grad_spec.get("rank99") / max(k_probe, 1)) if grad_spec.get("valid") else None,
            "stacked_pr_over_d": grad_spec.get("pr_over_d"),
        }

        if has_attn:
            with torch.no_grad():
                d = dim
                qkv = reader.qkv
                qp = F.linear(V, qkv.weight[:d], qkv.bias[:d])
                kp = F.linear(src, qkv.weight[d:2 * d], qkv.bias[d:2 * d])
                # V 含 pad 行，按完整长度 reshape，再只取有效 query 行做统计。
                qh = qp.view(1, V.size(1), heads, head_dim).transpose(1, 2)
                kh = kp.view(1, n_src, heads, head_dim).transpose(1, 2)
                _temp = float(getattr(cfg, "cross_txt_attn_temp", 1.0))
                _topk = int(getattr(cfg, "cross_txt_attn_topk", 0) or 0)
                scores = qh @ kh.transpose(-2, -1) / math.sqrt(max(head_dim, 1)) / _temp
                key_ok = valid.view(1, 1, 1, n_src)
                scores = scores.masked_fill(~key_ok, float("-inf"))
                if _topk > 0:
                    sel = min(_topk, n_src)
                    top = scores.topk(sel, dim=-1).indices
                    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)
                    scores = scores.masked_fill(~(keep & key_ok), float("-inf"))
                probs = torch.softmax(scores, dim=-1)[0][:, ce[0]]
                ent = -(probs.clamp_min(1e-12).log() * probs).sum(-1)
                maxw = probs.max(-1).values
                kk = max(1, min(int(args.topk), n_src))
                topm = probs.topk(kk, dim=-1).values.sum(-1)
            n_valid = float(valid.sum().item())
            row["attention"] = {
                "entropy_mean": float(ent.mean()),
                "entropy_over_log_s": float(ent.mean() / math.log(max(n_valid, 2.0))),
                "effective_support_mean": float(ent.exp().mean()),
                "effective_support_over_s": float(ent.exp().mean() / max(n_valid, 1.0)),
                "max_weight_mean": float(maxw.mean()),
                "topk_mass_mean": float(topm.mean()),
                "topk": kk,
            }

        rows.append(row)
        pooled_src.append(sv.mean(dim=0))
        pooled_z.append(zv.mean(dim=0))
        pooled_h.append(hv.mean(dim=0))

    S = torch.stack(pooled_src)
    Z = torch.stack(pooled_z)
    H = torch.stack(pooled_h)
    report = {
        "schema": "reader-rank/v1",
        "args": vars(args),
        "provenance": {
            "ckpt": args.ckpt,
            "step": blob.get("step"),
            "dim": dim,
            "depth": int(cfg.depth),
            "heads": heads,
            "reader": type(reader).__name__,
            "attn_topk": int(getattr(cfg, "cross_txt_attn_topk", 0) or 0),
            "attn_temp": float(getattr(cfg, "cross_txt_attn_temp", 1.0)),
            "n": len(rows),
            "pad_id": pad,
            "mask_id": mask,
        },
        "aggregate": _mean_numeric(rows),
        "relations": {
            "source_to_reader_rsa": geometry.rsa(S, Z, center=True),
            "source_to_decoder_rsa": geometry.rsa(S, H, center=True),
            "source_to_reader_retrieval": geometry.retrieval_top1(S, Z, center=True),
            "source_to_decoder_retrieval": geometry.retrieval_top1(S, H, center=True),
        },
        "per_sample": rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    agg = report["aggregate"]
    print(json.dumps({
        "output": args.output,
        "n": len(rows),
        "source_pr_d": agg.get("source", {}).get("pr_over_d"),
        "reader_pr_d": agg.get("reader_out", {}).get("pr_over_d"),
        "reader_rank99": agg.get("reader_out", {}).get("rank99"),
        "n_query": agg.get("n_query"),
        "reader_rank_over_query": agg.get("reader_rank_over_query"),
        "grad_stacked_rank_over_probes": agg.get("grad", {}).get("stacked_rank_over_probes"),
        "attention_entropy_over_log_s": agg.get("attention", {}).get("entropy_over_log_s"),
        "attention_max_weight": agg.get("attention", {}).get("max_weight_mean"),
        "source_to_reader_rsa": report["relations"]["source_to_reader_rsa"].get("pearson"),
        "source_to_reader_top1": report["relations"]["source_to_reader_retrieval"].get("without_self", {}).get("top1"),
    }, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    if argv[0] == '--list':
        return list_commands()

    name, rest = argv[0], argv[1:]
    if name in COMMANDS:
        result = COMMANDS[name](rest)
        return 0 if result is None else int(result)
    legacy = legacy_modules()
    if name in legacy:
        return _run_legacy(name, legacy[name], rest)

    print(f"未知探针子命令: {name}", file=sys.stderr)
    close = [n for n in list(COMMANDS) + list(legacy) if name in n or n in name]
    if close:
        print(f"相近子命令: {', '.join(sorted(close)[:6])}", file=sys.stderr)
    print('用 --list 查看全部；新探针请在本文件用 @command 注册', file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
