#!/usr/bin/env python3
"""只读梯度审计：文本 head excitation-only SADL（SADL-TX1，math/dev.md §2.2.77）。

不更新任何参数、不创建优化器、不提交 EMA、不写 checkpoint。每个 optimizer
window 做 ``grad_accum`` 个真实 microbatch 的前向/反传，只在反传前额外求
TX1 候选损失与既有反塌缩项对参数的分区梯度，用来回答：

  * TX1 在文本 head 的可训练低秩残差（u/v）上是否有非零梯度；
  * 它与既有 escape/token_spectral 梯度同向还是有明显夹角；
  * 在 ``w_S=1`` 时其范数相对既有项、全局梯度是否可忽略；
  * q/k、缺口与 ``-dS/dk`` 的实测值；
  * 配对置换不变性与尺度不变性的数值自检（对应 Lean 定理）。

用法（参数化，不绑定特定 run）：

  PYTHONPATH=. python dev/audit_supply_gradient.py \
      --ckpt CKPT --manifest /path/manifest.json \
      --split train --windows 2 --grad-accum 4 --w-s 1.0 --output OUT.json

本地接线自检（无需 ckpt/数据）：

  PYTHONPATH=. python dev/audit_supply_gradient.py --self-test --output /tmp/a.json

边界：只覆盖当前 ckpt、当前数据窗口与当前 step 协议；CPU/GPU 数值差异、
DDP 全局窗口、Adam 矩与全局裁剪后的真实位移都未被本审计证明。
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EPS_S = 1e-6
ENERGY_FLOOR = 1e-12


# ----------------------------------------------------------------------------
# 可微 F_exc（n < d 时用对偶 logdet，避免 d×d 特征分解）
# ----------------------------------------------------------------------------
def fexc_rows(h: torch.Tensor, gamma: float = 9.0) -> tuple[torch.Tensor, dict]:
    """论文式 excitation：归一化 logdet。h 为 [n,d]，可带梯度。"""
    n, d = int(h.shape[0]), int(h.shape[1])
    m = min(d, n - 1)
    zero = h.sum() * 0.0
    if n < 2 or m < 1 or not bool(torch.isfinite(h).all()):
        return zero, {"valid": False, "n": n, "d": d, "m": max(m, 0)}
    hf = h.float()
    mu = hf.mean(dim=0, keepdim=True)
    hc = hf - mu
    e = (hf.pow(2).sum() / (n * d)).clamp_min(ENERGY_FLOOR)
    # det(I_d + γΣ/e) = det(I_n + (γ/(n e)) Hc Hcᵀ)。
    # 行数多于坐标数时走 d×d 原式，避免 token 级 n×n 临时矩阵。
    if n <= d:
        k = (hc @ hc.t()) * (gamma / (n * e))
        eye = torch.eye(n, device=hf.device, dtype=hf.dtype)
        logdet = torch.linalg.slogdet(eye + k)[1]
    else:
        sigma = (hc.t() @ hc) / n
        eye = torch.eye(d, device=hf.device, dtype=hf.dtype)
        logdet = torch.linalg.slogdet(eye + (gamma / e) * sigma)[1]
    denom = m * math.log1p(gamma * d / m)
    score = logdet / denom
    info = {
        "valid": True, "n": n, "d": d, "m": m,
        "energy": float(e.detach()),
        "centered_trace_per_dim": float((hc.pow(2).sum() / (n * d)).detach()),
        "sample_energy_fraction": float(
            ((hc.pow(2).sum() / (n * d)) / e).detach()),
    }
    return score, info


@torch.no_grad()
def escape_d(z: torch.Tensor, tau: float = 1.0, std_eps: float = 1e-6) -> float:
    """逐维 std hinge 的 D_escape（detached）。"""
    n = z.shape[0]
    if n < 1:
        return 0.0
    zf = z.float()
    var = zf.pow(2).mean(dim=0) - zf.mean(dim=0).pow(2)
    std = (var.clamp_min(0.0) + std_eps).sqrt()
    return float(torch.relu(tau - std).mean())


def q_from_rows(z: torch.Tensor, tau: float = 1.0,
                std_eps: float = 1e-6) -> tuple[float, dict]:
    """detached demand：q = sqrt(q_reg^esc * q_exc(Z))。"""
    z = z.detach()
    qexc_t, info = fexc_rows(z)
    qexc = float(qexc_t)
    d_esc = escape_d(z, tau=tau, std_eps=std_eps)
    d0 = 1.0 - math.sqrt(std_eps)
    qreg = min(1.0, max(0.0, 1.0 - d_esc / d0))
    q = math.sqrt(max(qreg, 0.0) * max(qexc, 0.0))
    return q, {"qexc": qexc, "qreg_escape": qreg,
               "escape_D": d_esc, "escape_D0": d0, **info}


def collapse_proxy(z: torch.Tensor, tau: float = 1.0,
                   std_eps: float = 1e-6) -> tuple[torch.Tensor, dict]:
    """同窗口反塌缩代理（escape hinge + gauss 谱势），可微。

    仅当生产的 ``parts`` 不保留梯度时作为对照；它不是 M̄ 合并历史口径。
    """
    n = z.shape[0]
    d = z.shape[1]
    zf = z.float()
    zc = zf - zf.mean(dim=0, keepdim=True)
    C = zc.t() @ zc
    var = C.diagonal() / n
    std = (var.clamp_min(0.0) + std_eps).sqrt()
    esc = torch.relu(tau - std).mean()
    sig = C / n
    eye = torch.eye(d, device=z.device, dtype=torch.float32)
    gauss = ((sig - eye) ** 2).sum() / d
    return esc + gauss, {"proxy_escape": float(esc.detach()),
                         "proxy_gauss": float(gauss.detach())}


# ----------------------------------------------------------------------------
# 参数分区
# ----------------------------------------------------------------------------
def partition_params(model) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    """按模块前缀划分可训练参数；不假定 head 的具体结构（Linear 或低秩残差）。

    HEAD 子分区按参数基名动态生成（如 ``text_head_weight`` / ``text_head_u``），
    这样旧版 ``nn.Linear`` head 与新版 ``LowRankJLHead`` 都能报告各自的可训练面。
    """
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        "text_head": [], "text_frontend": [], "text_core": [],
        "image_head": [], "image_frontend": [], "image_core": [],
        "shared_core": [], "other_trainable": [],
    }
    shared = (getattr(model.text_online, "core", None) is getattr(
        model.image_online, "core", None)
        or any(n.startswith("shared_online.") for n, _ in model.named_parameters()))
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("shared_online."):
            groups["shared_core"].append((name, p))
        elif name.startswith("text_online.head."):
            groups["text_head"].append((name, p))
        elif name.startswith("text_online.core."):
            groups["shared_core" if shared else "text_core"].append((name, p))
        elif name.startswith("image_online.head."):
            groups["image_head"].append((name, p))
        elif name.startswith("image_online.core."):
            groups["shared_core" if shared else "image_core"].append((name, p))
        elif name.startswith("text_online."):
            groups["text_frontend"].append((name, p))
        elif name.startswith("image_online."):
            groups["image_frontend"].append((name, p))
        else:
            groups["other_trainable"].append((name, p))
    for name, p in list(groups["text_head"]):
        groups.setdefault(f"text_head_{name.rsplit('.', 1)[-1]}",
                          []).append((name, p))
    return groups


def flat_grads(loss: torch.Tensor,
               params: list[tuple[str, torch.nn.Parameter]],
               retain_graph: bool):
    """一次性对去重参数表求梯度；返回 {参数名: 展平梯度(float64)} 与缺失名。"""
    if not params:
        return {}, []
    if not loss.requires_grad:
        return {n: torch.zeros(p.numel(), device=p.device, dtype=torch.float64)
                for n, p in params}, [n for n, _ in params]
    plist = [p for _, p in params]
    grads = torch.autograd.grad(loss, plist, retain_graph=retain_graph,
                                allow_unused=True)
    out, missing = {}, []
    for (name, p), g in zip(params, grads):
        if g is None:
            missing.append(name)
            out[name] = torch.zeros(p.numel(), device=p.device,
                                    dtype=torch.float64)
        else:
            out[name] = g.detach().double().reshape(-1)
    return out, missing


def cos(a: torch.Tensor, b: torch.Tensor) -> float | None:
    if a.numel() == 0 or b.numel() == 0:
        return None
    na, nb = float(a.norm()), float(b.norm())
    if na <= 0.0 or nb <= 0.0:
        return None
    return float((a @ b) / (na * nb))


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def build_inputs(args, device, tokenizer=None):
    """返回 next_batch() -> (img[1,3,H,W], txt[1,L], pad_id, mask_id)。"""
    if args.self_test:
        from model.config import build_config
        cfg = build_config("tiny", image_size=64, text_max_len=16,
                           backbone="transformer", ssm_selective=0)
        img_h = cfg.image_size
        pad_id, mask_id = 0, 1
        vocab = 32

        def next_batch():
            image = torch.rand(1, 3, img_h, img_h, device=device)
            txt = torch.randint(2, vocab, (1, 16), device=device)
            return image, txt, pad_id, mask_id
        return cfg, next_batch
    from model.config import config_from_checkpoint
    from data_prepare.hf_datasets import mixture_iterator

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = config_from_checkpoint(blob["cfg"])
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    stream = mixture_iterator(
        manifest[args.split], tokenizer, tokenizer.pad_id, cfg.text_len,
        cfg.image_size, seed=args.seed, shuffle_buffer=0,
        include_source=False)
    for _ in range(args.skip):
        next(stream)

    def next_batch():
        image, ids = next(stream)
        ids = torch.as_tensor(ids, dtype=torch.long)
        img = torch.as_tensor(image).unsqueeze(0).to(device=device,
                                                     dtype=torch.float32)
        return img, ids.unsqueeze(0).to(device), tokenizer.pad_id, tokenizer.mask_id
    return cfg, next_batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--manifest")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip", type=int, default=0,
                    help="先消费多少个样本，用于选择独立数据窗口")
    ap.add_argument("--windows", type=int, default=2,
                    help="审计多少个 optimizer window（每个窗口 grad_accum 个 micro）")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--step", type=int, default=101,
                    help="审计时传给模型的绝对 step（与原训练续训协议一致）")
    ap.add_argument("--schedule-steps", type=int, default=100)
    ap.add_argument("--w-s", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=9.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--std-eps", type=float, default=1e-6)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if not args.self_test and (not args.ckpt or not args.manifest):
        raise SystemExit("需要 --ckpt 与 --manifest，或使用 --self-test")

    from model.jepa import MultimodalJEPA
    import training.losses as losses_mod

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    tokenizer = None
    blob = None
    if not args.self_test:
        from inference.run import _restore_tokenizer
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        tokenizer = _restore_tokenizer(blob)

    cfg, next_batch = build_inputs(args, device, tokenizer)
    if args.self_test:
        vocab_size = 32
        model = MultimodalJEPA(cfg, vocab_size).to(device)
    else:
        from model.config import config_from_checkpoint
        model = MultimodalJEPA(cfg, blob["vocab_size"])
        model.load_state_dict_for_restore(blob["model"])
        model = model.to(device)
    model.train()

    groups = partition_params(model)
    for g in groups.values():
        for _name, p in g:
            p.grad = None

    snapshot = {k: (p.detach().clone(), p)
                for k, p in model.named_parameters()}

    captured: dict = {}

    def text_encoder_hook(_module, _inputs, output):
        if captured.get("z_done"):
            return
        z, valid = output
        captured["z"] = z
        captured["valid"] = valid.detach().bool() if valid is not None else None
        captured["z_done"] = True

    def head_hook(_module, _inputs, output):
        if captured.get("h_done"):
            return
        captured["h"] = output
        captured["h_done"] = True

    handles = [model.text_online.register_forward_hook(text_encoder_hook),
               model.text_online.head.register_forward_hook(head_hook)]
    orig_observe = losses_mod.observe_valid_rows

    def patched_observe(m, modality, space, tokens, valid=None, *a, **kw):
        out = orig_observe(m, modality, space, tokens, valid, *a, **kw)
        if (space == "token" and modality == "text"
                and not captured.get("obs_done")):
            captured["obs_z"] = tokens
            captured["obs_valid"] = valid
            captured["obs_done"] = True
        return out

    losses_mod.observe_valid_rows = patched_observe

    all_params: list[tuple[str, torch.nn.Parameter]] = []
    _seen: set[int] = set()
    for _plist in groups.values():
        for _n, _p in _plist:
            if id(_p) not in _seen:
                _seen.add(id(_p))
                all_params.append((_n, _p))

    def part_vec(acc: dict[str, torch.Tensor],
                 plist: list[tuple[str, torch.nn.Parameter]]) -> torch.Tensor:
        vs = [acc[n] for n, _ in plist if n in acc]
        return torch.cat(vs) if vs else torch.zeros(0)

    # 只传当前模型签名支持的 kwarg：旧快照没有 region_meta 等新字段
    fwd_params = set(inspect.signature(model.forward).parameters)
    fwd_kwargs = {k: v for k, v in {
        "step": None, "total_steps": args.schedule_steps, "drift": None,
        "mbar_delta": None, "diagnostics": False, "return_contrib": False,
        "global_micro_step": None,
        "region_meta": None, "joint_window_recorder": None,
        "good_view_img": None, "good_view_txt": None,
    }.items() if k in fwd_params}

    reports: list[dict] = []
    try:
        for window in range(args.windows):
            step = args.step + window
            if hasattr(model, "_reset_ac_buffer"):
                model._reset_ac_buffer()
            prev_h: torch.Tensor | None = None
            prev_z: torch.Tensor | None = None
            micro_records: list[dict] = []
            acc_tx1: dict[str, torch.Tensor] = {}
            acc_d: dict[str, torch.Tensor] = {}
            missing_tx1: int = 0
            d_source = "production_parts"
            for micro in range(args.grad_accum):
                img, txt, pad_id, mask_id = next_batch()
                captured.clear()
                amp = torch.autocast("cuda", dtype=torch.bfloat16,
                                     enabled=(device.type == "cuda"))
                with amp:
                    kw = dict(fwd_kwargs, step=step)
                    if "global_micro_step" in fwd_params:
                        kw["global_micro_step"] = (window * args.grad_accum
                                                   + micro)
                    out = model(img, txt, pad_id, mask_id, **kw)
                loss, parts, _stats = out
                if not (captured.get("h_done") and captured.get("z_done")
                        and captured.get("obs_done")):
                    raise RuntimeError(
                        "未捕获到干净文本 head/Z/observe；模型前向顺序可能已变化")
                valid = captured["obs_valid"]
                if valid is None:
                    valid = torch.ones(captured["obs_z"].shape[:2],
                                       dtype=torch.bool, device=device)
                valid = valid.bool()
                h_rows = captured["h"][0][valid[0]].float()
                z_rows = captured["obs_z"][0][valid[0]].float()
                if h_rows.shape[0] != z_rows.shape[0] or h_rows.shape[0] < 2:
                    raise RuntimeError("有效文本行不足或 head/Z 行数不一致")

                h_prefix = (torch.cat([prev_h, h_rows], 0)
                            if prev_h is not None else h_rows)
                z_prefix = (torch.cat([prev_z, z_rows.detach()], 0)
                            if prev_z is not None else z_rows.detach())
                q_val, q_info = q_from_rows(z_prefix, tau=args.tau,
                                            std_eps=args.std_eps)
                k_t, k_info = fexc_rows(h_prefix, gamma=args.gamma)
                k_val = float(k_t.detach())
                ratio = (q_val + EPS_S) / (k_val + EPS_S)
                s_raw = max(math.log(max(ratio, 1e-30)), 0.0) ** 2
                s_t = args.w_s * torch.clamp(
                    torch.log((q_val + EPS_S) / (k_t + EPS_S)),
                    min=0.0) ** 2

                d_terms = {}
                if isinstance(parts, dict):
                    for name in ("escape_loss", "token_spectral",
                                 "align_higher"):
                        v = parts.get(name)
                        if torch.is_tensor(v) and v.requires_grad:
                            d_terms[name] = v.sum()
                if d_terms:
                    d_loss = sum(d_terms.values())
                    d_proxy_info = {}
                else:
                    d_loss, d_proxy_info = collapse_proxy(
                        z_prefix, tau=args.tau, std_eps=args.std_eps)
                    d_source = "same_window_proxy"

                for tag, lv in (("tx1", s_t), ("d", d_loss)):
                    gmap, missing = flat_grads(lv, all_params,
                                               retain_graph=True)
                    if tag == "tx1":
                        missing_tx1 += len(missing)
                        for n, g in gmap.items():
                            acc_tx1[n] = acc_tx1[n] + g if n in acc_tx1 else g
                    else:
                        for n, g in gmap.items():
                            acc_d[n] = acc_d[n] + g if n in acc_d else g
                (loss / args.grad_accum).backward()

                micro_records.append({
                    "micro": micro, "n": int(h_rows.shape[0]),
                    "q": q_val, "k": k_val, "s_raw": s_raw,
                    "s_weighted": float(s_t.detach()),
                    "minus_dS_dk": (2.0 * math.log(ratio) / (k_val + EPS_S)
                                    if ratio > 1.0 else 0.0),
                    "q_info": q_info, "k_info": k_info,
                    "d_terms": sorted(d_terms), "d_proxy": d_proxy_info,
                })
                prev_h = (torch.cat([prev_h, h_rows.detach()], 0)
                          if prev_h is not None else h_rows.detach())
                prev_z = z_prefix

            tx1_norms = {p: float(part_vec(acc_tx1, pl).norm())
                         for p, pl in groups.items() if pl}
            d_norms = {p: float(part_vec(acc_d, pl).norm())
                       for p, pl in groups.items() if pl}
            per_param_norm = {}
            total_sq = 0.0
            for name, p in model.named_parameters():
                if p.grad is None:
                    continue
                g = p.grad.detach().double().reshape(-1)
                n2 = float(g.norm()) ** 2
                per_param_norm[name] = math.sqrt(n2)
                total_sq += n2
            total_norm = math.sqrt(total_sq)
            clip = float(getattr(cfg, "max_grad_norm", 0.0) or 0.0)
            clip_coef = (clip / (total_norm + 1e-6)
                         if (clip > 0 and total_norm > clip) else 1.0)
            win = {
                "window": window, "step": step,
                "grad_accum": args.grad_accum,
                "micro_records": micro_records,
                "d_source": d_source,
                "tx1_grad_norm": tx1_norms,
                "d_grad_norm": d_norms,
                "missing_tx1_direct": missing_tx1,
                "per_param_grad_norm": per_param_norm,
                "total_grad_norm_preclip": total_norm,
                "global_clip": clip, "clip_coef_if_stepped": clip_coef,
                "cos_tx1_d": {}, "ratio_tx1_d": {},
            }
            for pname, plist in groups.items():
                if not plist or pname not in tx1_norms:
                    continue
                a = part_vec(acc_tx1, plist)
                b = part_vec(acc_d, plist)
                win["cos_tx1_d"][pname] = cos(a, b)
                dn = d_norms.get(pname, 0.0)
                win["ratio_tx1_d"][pname] = (tx1_norms[pname] / dn
                                             if dn > 0 else None)
            with torch.no_grad():
                perm = torch.randperm(prev_z.shape[0], device=prev_z.device)
                q0, _ = q_from_rows(prev_z, tau=args.tau, std_eps=args.std_eps)
                q1, _ = q_from_rows(prev_z[perm], tau=args.tau,
                                    std_eps=args.std_eps)
                k0, _ = fexc_rows(prev_h, gamma=args.gamma)
                k1, _ = fexc_rows(prev_h * 2.0, gamma=args.gamma)
                win["checks"] = {
                    "pairing_perm_abs_diff": abs(q0 - q1),
                    "scale_invariance_reldiff": abs(float(k0) - float(k1))
                    / max(abs(float(k0)), 1e-12),
                }
            reports.append(win)
            for p in model.parameters():
                p.grad = None
    finally:
        for h in handles:
            h.remove()
        losses_mod.observe_valid_rows = orig_observe

    unchanged = {k: bool(torch.equal(snap, p.detach()))
                 for k, (snap, p) in snapshot.items()}
    changed = [k for k, ok in unchanged.items() if not ok]
    payload = {
        "schema": "supply-gradient-audit/v1",
        "ckpt": args.ckpt, "manifest": args.manifest, "split": args.split,
        "seed": args.seed, "skip": args.skip, "windows": args.windows,
        "w_s": args.w_s, "gamma": args.gamma, "tau": args.tau,
        "device": str(device), "self_test": args.self_test,
        "forward_kwargs_used": sorted(fwd_kwargs),
        "text_head_type": type(model.text_online.head).__name__,
        "note": "no optimizer, no parameter update, no EMA commit, no save; "
                "gradients are pre-clip fixed-g accumulations",
        "trainable_partition_shapes": {
            k: [(n, list(p.shape)) for n, p in v]
            for k, v in groups.items() if v},
        "params_unchanged_all": not changed,
        "params_changed": changed,
        "n_params_checked": len(unchanged),
        "windows_report": reports,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(out)

    for w in reports:
        print(f"\n[window step={w['step']}] d_source={w['d_source']} "
              f"total_preclip={w['total_grad_norm_preclip']:.4g} "
              f"clip_coef={w['clip_coef_if_stepped']:.4g}")
        order = ["text_head", "text_frontend", "text_core", "shared_core",
                 "image_head", "image_core", "image_frontend",
                 "other_trainable"]
        order += sorted(p for p in w["tx1_grad_norm"]
                        if p.startswith("text_head_"))
        for pname in order:
            if pname not in w["tx1_grad_norm"]:
                continue
            print(f"  {pname:12s} |g_TX1|={w['tx1_grad_norm'][pname]:.4g} "
                  f"|g_D|={w['d_grad_norm'].get(pname, 0):.4g} "
                  f"cos={w['cos_tx1_d'].get(pname)} "
                  f"ratio={w['ratio_tx1_d'].get(pname)}")
        print("  checks:", w["checks"])
        for m in w["micro_records"]:
            print(f"   micro{m['micro']}: n={m['n']} q={m['q']:.4f} "
                  f"k={m['k']:.4f} S={m['s_weighted']:.5f} "
                  f"-dS/dk={m['minus_dS_dk']:.3f}")
    print("\nparams_unchanged_all:", not changed, "changed:", changed)
    print("wrote", out)


if __name__ == "__main__":
    main()
