"""PSCO/Ψ_h 只读诊断：从任意兼容 JEPA checkpoint 读取 psi_layer 权重，
统计 a_h 谱夹层分布、首步位移、闭式/迭代不动点残差、扫描-顺序数值误差与反塌缩指标。

不绑定 run/ckpt/维度/实验编号；支持外部真实 Z token 文件（.pt/.npz）或合成 Z 分布。
本模块只读，不修改 checkpoint，不训练。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch


def _quantile_dict(x: torch.Tensor, qs=(0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)):
    flat = x.detach().float().reshape(-1)
    if flat.numel() == 0:
        return {}
    vals = torch.quantile(flat, torch.tensor(qs, dtype=torch.float32))
    return {f"p{str(q).replace('.', '_')}": float(v) for q, v in zip(qs, vals)}


def _basic_stats(x: torch.Tensor, qs=(0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)):
    flat = x.detach().float().reshape(-1)
    if flat.numel() == 0:
        return {"count": 0}
    out = {
        "count": int(flat.numel()),
        "mean": float(flat.mean()),
        "std": float(flat.std(unbiased=False)),
        "min": float(flat.min()),
        "max": float(flat.max()),
    }
    out.update(_quantile_dict(flat, qs))
    return out


def _norm_stats(x: torch.Tensor, dim=-1):
    n = x.detach().float().norm(dim=dim)
    flat = n.reshape(-1)
    if flat.numel() == 0:
        return {"count": 0}
    q = torch.quantile(flat, torch.tensor([0.5, 0.95, 0.99], dtype=torch.float32))
    return {
        "count": int(flat.numel()),
        "mean": float(flat.mean()),
        "std": float(flat.std(unbiased=False)),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "p50": float(q[0]),
        "p95": float(q[1]),
        "p99": float(q[2]),
    }


def _pairwise_stats(x: torch.Tensor, max_rows: int = 512):
    flat = x.detach().float().reshape(-1, x.shape[-1])
    if flat.shape[0] > max_rows:
        idx = torch.linspace(0, flat.shape[0] - 1, max_rows).long()
        flat = flat[idx]
    n = flat.shape[0]
    if n < 2:
        return {"rows": int(n)}
    dist = torch.cdist(flat, flat)
    eye = torch.eye(n, dtype=torch.bool)
    off = ~eye
    cos = torch.nn.functional.normalize(flat, dim=-1)
    cosmat = cos @ cos.T
    return {
        "rows": int(n),
        "mean_pairwise_dist": float(dist[off].mean()),
        "median_pairwise_dist": float(dist[off].median()),
        "mean_pairwise_cos": float(cosmat[off].mean()),
    }


def _pr_over_d(x: torch.Tensor):
    flat = x.detach().float().reshape(-1, x.shape[-1])
    if flat.shape[0] < 2:
        return None
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / flat.shape[0]
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    s1 = eig.sum()
    s2 = eig.pow(2).sum()
    if s2 <= 0:
        return 0.0
    return float((s1 * s1 / s2) / flat.shape[-1])


def _per_dim_variance_stats(x: torch.Tensor, dead_threshold: float = 1e-6):
    flat = x.detach().float().reshape(-1, x.shape[-1])
    if flat.shape[0] < 2:
        return {}
    var = flat.var(dim=0, unbiased=False)
    return {
        "mean": float(var.mean()),
        "min": float(var.min()),
        "max": float(var.max()),
        "dead_dim_frac": float((var < dead_threshold).float().mean()),
        "pr_over_d": _pr_over_d(x),
    }


def load_psi_layer(ckpt_path: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
    """从 checkpoint 的 psi_layer.* 权重构造独立 PsiLayer（只读）。"""
    from dev.common.ckpt import load_blob, cfg_dict
    from model.operator import PsiLayer

    blob = load_blob(ckpt_path, mmap=True)
    cfg = cfg_dict(blob) or {}
    model_state = blob.get("model") or {}
    state = {k[len("psi_layer."):]: v for k, v in model_state.items() if k.startswith("psi_layer.")}
    if not state:
        raise ValueError(f"{ckpt_path} 不含 psi_layer.* 权重")
    layer = PsiLayer(
        dim=int(cfg.get("dim", 256)),
        transient_steps=int(cfg.get("psi_transient_steps", 2)),
        scan_steps=int(cfg.get("psi_scan_steps", 16)),
        delta=float(cfg.get("psi_delta", 0.05)),
        gamma=float(cfg.get("psi_gamma", 0.1)),
        residual=str(cfg.get("psi_residual", "none")),
        scan_backend="torch",
    )
    missing, unexpected = layer.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"psi_layer 权重不匹配：missing={missing} unexpected={unexpected}")
    layer = layer.to(device=device, dtype=dtype).eval()
    meta = {
        "ckpt_step": blob.get("step") or blob.get("global_step"),
        "cfg": {
            "dim": int(cfg.get("dim", 256)),
            "psi_enabled": bool(cfg.get("psi_enabled", False)),
            "psi_transient_steps": int(cfg.get("psi_transient_steps", 2)),
            "psi_scan_steps": int(cfg.get("psi_scan_steps", 16)),
            "psi_delta": float(cfg.get("psi_delta", 0.05)),
            "psi_gamma": float(cfg.get("psi_gamma", 0.1)),
            "psi_residual": str(cfg.get("psi_residual", "none")),
            "psi_nontriv_eps": float(cfg.get("psi_nontriv_eps", 0.1)),
        },
        "n_psi_tensors": len(state),
    }
    del blob
    return layer, meta


def make_z(z_dist: str, batch: int, tokens: int, dim: int, seed: int = 0,
           device: str = "cpu", dtype: torch.dtype = torch.float32):
    """合成 Z token 分布；仅用于无真实 Z 导出时的算子级探针。"""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    if z_dist == "iso":
        z = torch.randn(batch, tokens, dim, generator=g)
    elif z_dist == "common_mode":
        mu = torch.randn(1, 1, dim, generator=g)
        eps = torch.randn(batch, tokens, dim, generator=g)
        z = mu + 0.1 * eps
    elif z_dist == "low_rank":
        # 一维共享因子 + 小噪声：检验 a_h 对低秩方向的敏感性
        u = torch.randn(1, 1, dim, generator=g)
        a = torch.randn(batch, tokens, 1, generator=g)
        eps = torch.randn(batch, tokens, dim, generator=g)
        z = a * u + 0.1 * eps
    else:
        raise ValueError(f"未知 z_dist: {z_dist}")
    return z.to(device=device, dtype=dtype)


def load_z_file(path: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
    p = str(path)
    try:
        blob = torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        blob = None
    if isinstance(blob, dict):
        for key in ("z", "tokens", "features", "image_z", "text_z"):
            if key in blob:
                z = blob[key]
                break
        else:
            raise ValueError(f"{p} 是 dict 但缺少 z/tokens/features/image_z/text_z 键")
    elif blob is not None:
        z = blob
    else:
        import numpy as np
        z = torch.from_numpy(np.load(p, allow_pickle=True))
    if not torch.is_tensor(z):
        z = torch.as_tensor(z)
    if z.ndim == 2:
        z = z.unsqueeze(0)
    if z.ndim != 3:
        raise ValueError(f"Z 需要 [B,L,d] 或 [N,d]，得到 {tuple(z.shape)}")
    return z.to(device=device, dtype=dtype)


def _scan_sequential(a, b, z0, steps):
    z = z0
    for _ in range(int(steps)):
        z = a * z + b
    return z


def diagnose(layer, z: torch.Tensor, meta: dict, z_source: str) -> dict:
    """在给定 Z token 上做 PsiLayer 只读诊断。"""
    from model.psco import make_contractive_a  # noqa: F401  (确保纯函数可用)

    layer.eval()
    with torch.no_grad():
        z = z.detach().to(dtype=next(layer.parameters()).dtype)
        B, L, d = z.shape
        h = layer.infer_h(z)
        a_h, b_h, g = layer.linear_coeffs(h)
        z_trans = layer.transient(z, a_h, b_h, g)
        zstar = layer.forward(z)
        z_asym = layer.asymptotic(z_trans, a_h, b_h)
        z_fp = b_h / (1.0 - a_h)

        delta = float(layer.delta)
        upper = 1.0 - float(layer.gamma)
        a_flat = a_h.float().reshape(-1)

        # a_h 谱夹层分布
        edges = [delta, 0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.82, 0.87, upper + 1e-9]
        bin_fracs = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            frac = float(((a_flat >= lo) & (a_flat < hi)).float().mean())
            bin_fracs[f"[{lo:.2f},{hi:.2f})"] = frac
        a_stats = _basic_stats(a_h)
        a_stats.update({
            "delta": delta,
            "upper": upper,
            "frac_lt_delta_plus_0.01": float((a_flat < delta + 0.01).float().mean()),
            "frac_gt_upper_minus_0.01": float((a_flat > upper - 0.01).float().mean()),
            "frac_gt_0.85": float((a_flat > 0.85).float().mean()),
            "frac_gt_0.89": float((a_flat > 0.89).float().mean()),
            "bins": bin_fracs,
        })
        a_dim_std = a_h.float().std(dim=(0, 1), unbiased=False)
        a_stats["per_dim_std_mean"] = float(a_dim_std.mean())
        a_stats["per_dim_std_min"] = float(a_dim_std.min())
        a_stats["per_dim_std_max"] = float(a_dim_std.max())
        a_stats["frac_dims_std_lt_0.01"] = float((a_dim_std < 0.01).float().mean())
        a_token_std = a_h.float().std(dim=-1, unbiased=False)
        a_stats["per_token_std_mean"] = float(a_token_std.mean())

        # 首步位移
        inc = (a_h - 1.0) * z + b_h
        if layer.residual_mlp is not None:
            inc = inc + layer.residual_mlp(z)
        disp = (g * inc).norm(dim=-1)
        eps = float(meta["cfg"].get("psi_nontriv_eps", 0.1))
        disp_stats = _basic_stats(disp, qs=(0.01, 0.05, 0.5, 0.95, 0.99))
        disp_stats.update({
            "psi_nontriv_eps": eps,
            "frac_below_eps": float((disp < eps).float().mean()),
            "frac_below_0.01": float((disp < 0.01).float().mean()),
        })

        # 不动点残差：PsiLayer 输出 zstar 与闭式不动点 z_fp、渐近段理论残差、一步残差
        resid_fp = (zstar - z_fp).norm(dim=-1)
        z_fp_norm = z_fp.norm(dim=-1).clamp_min(1e-12)
        z_norm = z.norm(dim=-1).clamp_min(1e-12)
        rel_fp = resid_fp / z_fp_norm
        rel_z = resid_fp / z_norm
        N = int(layer.scan_steps)
        pred = (a_h ** N) * (z_trans - z_fp)
        closure_abs = (zstar - z_fp) - pred
        closure_abs_max = float(closure_abs.abs().max())
        closure_rel_max = float((closure_abs.norm(dim=-1) / z_fp_norm).max())
        asym_diff = float((zstar - z_asym).abs().max())
        one_step = (a_h * zstar + b_h - zstar).norm(dim=-1)
        one_step_rel = one_step / z_norm
        fixed_point = {
            "scan_steps": N,
            "resid_to_closed_form_norm": _basic_stats(resid_fp, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
            "resid_to_closed_form_rel_fp": _basic_stats(rel_fp, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
            "resid_to_closed_form_rel_z": _basic_stats(rel_z, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
            "predicted_resid_norm": _basic_stats((a_h ** N) * (z_trans - z_fp), qs=(0.5, 0.95, 0.99)),
            "closure_abs_max": closure_abs_max,
            "closure_rel_max": closure_rel_max,
            "zstar_vs_asymptotic_max_abs": asym_diff,
            "one_step_resid_norm": _basic_stats(one_step, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
            "one_step_resid_rel_z": _basic_stats(one_step_rel, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
            "zstar_rel_change_vs_z": _basic_stats((zstar - z).norm(dim=-1) / z_norm, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
        }

        # 状态依赖算子的迭代行为：Psi(z_{k+1}) 是否收敛到自洽不动点
        n_sub = min(256, B * L)
        z_sub = z.reshape(-1, d)[:n_sub].unsqueeze(0)
        z_cur = z_sub
        iter_deltas = []
        for k in range(12):
            z_next = layer.forward(z_cur)
            d_norm = (z_next - z_cur).norm(dim=-1)
            z_cur_norm = z_cur.norm(dim=-1).clamp_min(1e-12)
            iter_deltas.append({
                "iter": k + 1,
                "delta_mean": float(d_norm.mean()),
                "delta_p95": float(d_norm.quantile(0.95)),
                "delta_max": float(d_norm.max()),
                "delta_rel_mean": float((d_norm / z_cur_norm).mean()),
            })
            z_cur = z_next
        iter_fixed = {
            "n_tokens": int(n_sub),
            "iterations": iter_deltas,
            "first_delta_mean": iter_deltas[0]["delta_mean"],
            "last_delta_mean": iter_deltas[-1]["delta_mean"],
            "monotone_decreasing": all(
                iter_deltas[i + 1]["delta_mean"] <= iter_deltas[i]["delta_mean"] + 1e-12
                for i in range(len(iter_deltas) - 1)
            ),
            "final_delta_rel_mean": iter_deltas[-1]["delta_rel_mean"],
        }

        # 扫描 vs 顺序（fp32；可选 bf16）
        seq_fp = _scan_sequential(a_h, b_h, z_trans, N)
        scan_vs_seq = {
            "max_abs": float((z_asym - seq_fp).abs().max()),
            "mean_abs": float((z_asym - seq_fp).abs().mean()),
            "max_rel": float(((z_asym - seq_fp).norm(dim=-1) / seq_fp.norm(dim=-1).clamp_min(1e-12)).max()),
        }
        # bf16 小切片对照
        try:
            n_small = min(64, B * L)
            zs = z.reshape(-1, d)[:n_small].unsqueeze(0)
            layer_bf = layer.to(dtype=torch.bfloat16)
            zs_bf = zs.to(dtype=torch.bfloat16)
            h_bf = layer_bf.infer_h(zs_bf)
            a_bf, b_bf, g_bf = layer_bf.linear_coeffs(h_bf)
            zt_bf = layer_bf.transient(zs_bf, a_bf, b_bf, g_bf)
            za_bf = layer_bf.asymptotic(zt_bf, a_bf, b_bf)
            seq_bf = _scan_sequential(a_bf, b_bf, zt_bf, N)
            scan_vs_seq["bf16"] = {
                "n_tokens": int(n_small),
                "max_abs": float((za_bf - seq_bf).abs().max()),
                "mean_abs": float((za_bf - seq_bf).abs().mean()),
                "max_rel": float(((za_bf - seq_bf).norm(dim=-1) / seq_bf.norm(dim=-1).clamp_min(1e-12)).max()),
                "a_min": float(a_bf.min()),
                "a_max": float(a_bf.max()),
                "finite": bool(torch.isfinite(za_bf).all()),
            }
            layer.to(dtype=torch.float32)
        except Exception as exc:
            scan_vs_seq["bf16"] = {"error": f"{type(exc).__name__}: {exc}"}

        # 反塌缩/几何/读出头
        z_flat = z.reshape(-1, d).float()
        zs_flat = zstar.reshape(-1, d).float()
        cos = torch.nn.functional.cosine_similarity(z_flat, zs_flat, dim=-1)
        readout_err = (layer.readout(zstar) - z).norm(dim=-1) / z_norm
        collapse = {
            "z": {
                "pairwise": _pairwise_stats(z),
                "per_dim_var": _per_dim_variance_stats(z),
                "norm": _norm_stats(z),
            },
            "zstar": {
                "pairwise": _pairwise_stats(zstar),
                "per_dim_var": _per_dim_variance_stats(zstar),
                "norm": _norm_stats(zstar),
            },
            "cos_z_zstar": _basic_stats(cos, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
            "readout_rel_err": _basic_stats(readout_err, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
        }

        return {
            "schema": "psco-diag/v1",
            "ckpt": meta.get("ckpt_path"),
            "ckpt_step": meta.get("ckpt_step"),
            "psi_cfg": meta["cfg"],
            "z_source": z_source,
            "shape": [int(B), int(L), int(d)],
            "n_tokens": int(B * L),
            "summary": {
                "a_h": a_stats,
                "g_change": _basic_stats(g, qs=(0.01, 0.05, 0.5, 0.95, 0.99)),
                "b_h_norm": _norm_stats(b_h),
                "h_norm": _norm_stats(h),
                "h_per_dim_var": _per_dim_variance_stats(h, dead_threshold=1e-4),
                "first_step_disp": disp_stats,
                "fixed_point": fixed_point,
                "state_dependent_iteration": iter_fixed,
                "scan_vs_sequential": scan_vs_seq,
                "collapse": collapse,
            },
        }


def self_test(seed: int = 0) -> dict:
    """合成小层自检：a_h 夹层、闭式不动点、扫描等价、迭代收敛。"""
    from model.operator import PsiLayer
    torch.manual_seed(int(seed))
    layer = PsiLayer(64, transient_steps=2, scan_steps=16, delta=0.05, gamma=0.1,
                     residual="none", scan_backend="torch").eval()
    z = torch.randn(4, 8, 64)
    with torch.no_grad():
        h = layer.infer_h(z)
        a, b, g = layer.linear_coeffs(h)
        z_trans = layer.transient(z, a, b, g)
        zstar = layer.forward(z)
        z_asym = layer.asymptotic(z_trans, a, b)
        z_fp = b / (1 - a)
        pred = (a ** layer.scan_steps) * (z_trans - z_fp)
        closure = ((zstar - z_fp) - pred).abs().max().item()
        seq = _scan_sequential(a, b, z_trans, layer.scan_steps)
        scan_err = (z_asym - seq).abs().max().item()
    ok = bool(
        torch.isfinite(zstar).all()
        and a.min() >= layer.delta - 1e-6
        and a.max() <= 1 - layer.gamma + 1e-6
        and closure < 1e-4
        and scan_err < 1e-4
    )
    return {
        "ok": ok,
        "a_min": float(a.min()),
        "a_max": float(a.max()),
        "closure_max": float(closure),
        "scan_vs_seq_max": float(scan_err),
    }


def run_cli(args) -> dict:
    if args.self_test:
        result = self_test(args.seed)
        if args.output:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return result
    if not args.ckpt:
        raise SystemExit("需要 --ckpt（或 --self-test）")
    device = args.device
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    layer, meta = load_psi_layer(args.ckpt, device=device, dtype=dtype)
    meta["ckpt_path"] = str(args.ckpt)
    if args.z:
        z = load_z_file(args.z, device=device, dtype=dtype)
        z_source = f"file:{args.z}"
    else:
        z = make_z(args.z_dist, args.batch, args.tokens, meta["cfg"]["dim"],
                   seed=args.seed, device=device, dtype=dtype)
        z_source = f"synthetic:{args.z_dist}(seed={args.seed},B={args.batch},L={args.tokens})"
    result = diagnose(layer, z, meta, z_source)
    return result
