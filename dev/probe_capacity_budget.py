"""容量预算探针（§4.1.10 P2.3 / P2.8 的可检验推论）。

对 flow 端到端映射 `G_N: z₀ ↦ z(1)`（N 步积分，条件固定）测量：

    log_lip(N)     = log σ_max(J_{G_N})          可见商上的对数 Lipschitz
    log_absdet(N)  = log |det J_{G_N}|           可见商上的对数体积增益

以及速度场本身的 `log_lip_v(t) = log σ_max(J_{v(·,t)})`。P2.3/P2.8 的预言是：
把 N 步合成 1 步不降低总预算，只是把 `Σ_i log L_i` 全部压到单步上，故 `log_lip(1)`
应显著高于 `log_lip(N>1)`，而 `log_absdet` 的总量级不应凭空减少。

测量方式：可见商坐标 `u ∈ R^{L×r}`（`Vr` 为读出权重的右奇异向量 `[d,r]`，
`r = rank(J_D)`，即 §4.1.10 P1.9 的 `V = (ker J_D)ᗝ` 的坐标）。维数 `L·r` 不超过
`--max-jac-dim` 时构造**精确** Jacobian（`slogdet` + 谱范数）；超过时退化为
VJP-only 的 Hutchinson 估计，只报 Frobenius 估计并明确标注（Frobenius ≥ 谱范数，
是上界而非同一量；不再用近似值冒充 `log|det|`）。

**可复用性**（dev/ 准入）：分析对象全部由参数给出——`--ckpt`（任意 run 的 checkpoint，
cfg 从 checkpoint 读取）或 `--from-preset`（任意预设的随机初始化冒烟）、`--positions`、
`--steps`、`--solver`、`--readout-key`、`--points`。不绑定任何具体 run 名、ckpt 路径、
层命名或 loss 配方；模型结构或 cfg 变化后只需重新传参即可运行。既有 `dev/common/`
没有「对 flow 端点映射做可见商 Jacobian / 谱范数」的原语，无法仅靠传参完成，故新增本入口；
ckpt 装载复用 `dev/common/ckpt.py`。

用法（repo 根目录）：

    PYTHONPATH=. python3 dev/probe_capacity_budget.py --ckpt /path/to/ckpt.pt \
        --readout-key text_decoder.head.weight --steps 1,2,4,8 --positions 16 \
        --out /tmp/capacity.json
    PYTHONPATH=. python3 dev/probe_capacity_budget.py --from-preset tiny \
        --readout-key text_decoder.head.weight --steps 1,2
"""

from __future__ import annotations

import argparse
import json
import math

import torch

from model import MultimodalJEPA
from model.config import build_config, config_from_checkpoint
from model.flow import euler_sample, projection_components
from dev.common.ckpt import load_blob, step_of


def load_model(blob, device):
    """装载模型但**不重建 tokenizer**。

    本探针只用速度场（`c=None`），不需要 tokenizer；`dev.common.ckpt.build_model`
    会按 `tokenizer_meta` 拉 HF tokenizer，在离线主机上会卡住重试，故在此只装载模型权重。
    """
    cfg = config_from_checkpoint(blob["cfg"])
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=False)
    model.restore_missing_targets_from_online(blob["model"])
    return cfg, model.eval()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="§4.1.10 P2.3/P2.8 容量预算探针")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="checkpoint 路径；cfg 从 checkpoint 读取")
    src.add_argument("--from-preset", help="预设名（仅冒烟：随机初始化，不代表训练后行为）")
    p.add_argument("--vocab-size", type=int, default=512,
                   help="仅 --from-preset 使用（ckpt 模式从 blob 读取）")
    p.add_argument("--positions", type=int, default=None,
                   help="潜变量 token 数 L；默认取 cfg.n_patches（图像 patch 数）")
    p.add_argument("--steps", default="1,2,4,8", help="逗号分隔的积分数列表")
    p.add_argument("--solver", default="euler", help="euler / midpoint / heun")
    p.add_argument("--readout-key", default=None,
                   help="定义可见商的读出权重键名；缺省时在含 decoder+head 的二维权重中自动唯一匹配")
    p.add_argument("--readout-eps", type=float, default=1e-6, help="投影秩判定的相对阈值")
    p.add_argument("--points", type=int, default=1, help="独立 z₀ 采样点数（结果取平均）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-jac-dim", type=int, default=2048,
                   help="可见商维数 L·r 不超过该值时构造精确 Jacobian；否则退化为 Frobenius 估计")
    p.add_argument("--probes", type=int, default=16, help="Frobenius 估计的 Hutchinson 探针数")
    p.add_argument("--fd-iters", type=int, default=8,
                   help="退化为有限差分谱范数时的幂迭代次数")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None, help="结果 JSON 落盘路径（可选）")
    return p.parse_args(argv)


def resolve_readout(model, cfg, key):
    """取定义可见商的读出权重 [V, d]：显式 key 优先，否则在二维权重中唯一匹配。"""
    sd = dict(model.state_dict())
    if key is not None:
        if key not in sd:
            raise SystemExit(f"readout key 不存在：{key}")
        w = sd[key]
        if w.ndim != 2 or w.shape[1] != cfg.dim:
            raise SystemExit(f"readout key 形状不符：{tuple(w.shape)}（期望 [V, {cfg.dim}]）")
        return key, w
    cands = [k for k, v in sd.items()
             if v.ndim == 2 and v.shape[1] == cfg.dim and "decoder" in k and "head" in k
             and k.endswith("weight")]
    if len(cands) != 1:
        listing = "\n  ".join(cands) or "（无）"
        raise SystemExit(f"读出权重无法唯一确定，请用 --readout-key 指定。候选：\n  {listing}")
    return cands[0], sd[cands[0]]


def reduced_map(fn, Vr):
    """把 `[1,L,d] → [1,L,d]` 的映射压到可见商坐标 `[1,L,r] → [1,L,r]`。

    `Vr` 是读出权重的右奇异向量 `[d, r]`，`P = Vr Vrᵀ` 为正交投影。因为
    `(P x) Vr = x Vr`，输出侧只需右乘 `Vr`；输入侧以 `u ↦ u Vrᵀ` 嵌入可见子空间。
    """

    def g(u):
        return fn(u @ Vr.t()) @ Vr

    return g


def integrate(velocity, z0, n_steps, solver="euler", c=None):
    """与 `model.flow.euler_sample` 同步的积分器，但**保留梯度**。

    生产采样入口带 `@torch.no_grad()`，无法在其上求 Jacobian，故在此复刻同一迭代
    （euler / midpoint / heun），并在 `main` 里用 `euler_sample` 做一次数值一致性校验，
    防止两边公式漂移。
    """
    b = z0.size(0)
    dt = 1.0 / max(1, n_steps)
    z = z0
    for i in range(n_steps):
        t = torch.full((b,), i * dt, device=z0.device)
        if solver == "euler":
            z = z + velocity(z, t, c=c) * dt
        elif solver == "midpoint":
            k1 = velocity(z, t, c=c)
            k2 = velocity(z + 0.5 * k1 * dt, t + 0.5 * dt, c=c)
            z = z + k2 * dt
        elif solver == "heun":
            k1 = velocity(z, t, c=c)
            k2 = velocity(z + k1 * dt, t + dt, c=c)
            z = z + 0.5 * (k1 + k2) * dt
        else:
            raise SystemExit(f"未知 solver: {solver}（可选 euler / midpoint / heun）")
    return z


def exact_jacobian(g, u0, max_dim):
    """可见商坐标下的精确 Jacobian；维数超限返回 None（不糊弄近似值）。"""
    if u0.numel() > max_dim:
        return None
    shape = u0.shape

    def flat(x):
        return g(x.reshape(shape)).reshape(-1)

    x0 = u0.reshape(-1)
    try:
        return torch.autograd.functional.jacobian(flat, x0, vectorize=True)
    except (NotImplementedError, RuntimeError):
        # 个别算子不支持 vmap 版本的反向；退化为逐基向量反向。
        return torch.autograd.functional.jacobian(flat, x0, vectorize=False)


def spectral_norm(jac):
    return float(torch.linalg.matrix_norm(jac, ord=2))


def log_abs_det(jac):
    sign, logabs = torch.linalg.slogdet(jac)
    return float("-inf") if float(sign) == 0.0 else float(logabs)


def frobenius_sq_est(g, u0, gen, probes):
    """VJP-only Hutchinson 估计 `‖J‖_F²`（`E‖Jᵀw‖²`, `w ~ N(0,I)`）。"""
    out = g(u0)
    total = 0.0
    for _ in range(max(1, probes)):
        w = torch.randn(out.shape, generator=gen, dtype=out.dtype)
        _, vjp = torch.func.vjp(g, u0)
        jtw = vjp(w)[0]
        total += float((jtw * jtw).sum().detach())
    return total / max(1, probes)


def fd_spectral_norm(g, u0, iters, gen, eps=1e-3):
    """无法构造精确 Jacobian 时的谱范数估计：有限差分 JVP + 反向 VJP 做幂迭代。

    `torch.func.jvp` 在前向注意力（SDPA）上不可用，故 JVP 改用中心差分；VJP 仍走反向。
    差分步长 `eps` 按输入尺度缩放。只作为 `L·r` 过大时的退化路径，精度低于精确 Jacobian。
    """
    scale = eps * (1.0 + float(u0.detach().abs().max()))
    v = torch.randn(u0.shape, generator=gen, dtype=u0.dtype)
    v = v / v.norm()
    base = g(u0).detach()
    _, vjp = torch.func.vjp(g, u0)
    est = 0.0
    for _ in range(max(1, iters)):
        jv = ((g(u0 + scale * v) - base) / scale).detach()
        jtj = vjp(jv)[0]
        n = float(jtj.norm().detach())
        if n <= 0.0:
            return 0.0
        v = (jtj / n).detach()
        est = n
    return math.sqrt(max(est, 0.0))


def _avg(vals):
    """对多点采样取平均；全为 None（未计算）时返回 None。"""
    kept = [v for v in vals if v is not None]
    return sum(kept) / len(kept) if kept else None


def measure(g, u0, gen, args):
    jac = exact_jacobian(g, u0, args.max_jac_dim)
    if jac is not None:
        sigma = spectral_norm(jac)
        return {
            "spectral_norm": sigma,
            "log_lip": math.log(sigma) if sigma > 0 else None,
            "log_absdet": log_abs_det(jac),
            "frobenius_est": None,
            "jac_exact": True,
        }
    frob = math.sqrt(max(frobenius_sq_est(g, u0, gen, args.probes), 0.0))
    sigma = fd_spectral_norm(g, u0, args.fd_iters, gen)
    return {
        "spectral_norm": sigma,
        "log_lip": math.log(sigma) if sigma > 0 else None,
        "log_absdet": None,
        "frobenius_est": frob,
        "jac_exact": False,
    }


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    if args.ckpt:
        blob = load_blob(args.ckpt)
        cfg, model = load_model(blob, device)
        meta = {"ckpt": args.ckpt, "step": step_of(blob)}
    else:
        cfg = build_config(args.from_preset)
        model = MultimodalJEPA(cfg, args.vocab_size).to(device).eval()
        meta = {"from_preset": args.from_preset, "random_init": True}

    if getattr(model, "velocity", None) is None:
        raise SystemExit("该 checkpoint 未构建速度场（flow 未启用），无法测量端点映射")

    key, W = resolve_readout(model, cfg, args.readout_key)
    Vr = projection_components(W, args.readout_eps).to(device=device, dtype=torch.float32)
    dim, r = cfg.dim, Vr.shape[1]
    positions = args.positions or getattr(cfg, "n_patches", None)
    if not positions:
        raise SystemExit("无法从 cfg 推断潜变量 token 数，请显式传 --positions")
    steps = [int(s) for s in args.steps.split(",") if s.strip()]

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    rows, vel_rows = [], []

    # 一致性校验：本文件的可微积分器必须与生产采样入口数值一致。
    z_chk = torch.randn(1, positions, dim, generator=gen, dtype=torch.float32).to(device)
    with torch.no_grad():
        ref = euler_sample(model.velocity, z_chk, steps[0], solver=args.solver, c=None)
    got = integrate(model.velocity, z_chk, steps[0], solver=args.solver).detach()
    if not torch.allclose(ref, got, atol=1e-5, rtol=1e-4):
        raise SystemExit("可微积分器与 model.flow.euler_sample 不一致，拒绝在漂移的实现上测量")

    for n in steps:
        keys = ("spectral_norm", "log_lip", "log_absdet", "frobenius_est", "jac_exact")
        acc = {k: [] for k in keys}
        for _ in range(max(1, args.points)):
            z0 = torch.randn(1, positions, dim, generator=gen, dtype=torch.float32).to(device)
            u0 = (z0 @ Vr).detach().requires_grad_(True)
            g = reduced_map(
                lambda z, n=n: integrate(model.velocity, z, n, solver=args.solver), Vr)
            m = measure(g, u0, gen, args)
            for k in keys:
                acc[k].append(m[k])
        rows.append({
            "n_steps": n,
            "jac_exact": all(acc["jac_exact"]),
            "spectral_norm": _avg(acc["spectral_norm"]),
            "log_lip": _avg(acc["log_lip"]),
            "log_absdet": _avg(acc["log_absdet"]),
            "frobenius_est": _avg(acc["frobenius_est"]),
        })
        if n == steps[0]:
            for t_val in (0.25, 0.5, 0.75):
                t = torch.full((1,), t_val, device=device)
                z0 = torch.randn(1, positions, dim, generator=gen, dtype=torch.float32).to(device)
                u0 = (z0 @ Vr).detach().requires_grad_(True)
                vg = reduced_map(lambda u, t=t: model.velocity(u, t), Vr)
                vres = measure(vg, u0, gen, args)
                vel_rows.append({"t": t_val, "log_lip": vres["log_lip"],
                                 "frobenius_est": vres["frobenius_est"]})

    result = {
        **meta,
        "solver": args.solver,
        "dim": dim,
        "visible_rank": r,
        "positions": positions,
        "readout_key": key,
        "points": max(1, args.points),
        "max_jac_dim": args.max_jac_dim,
        "rows": rows,
        "velocity_log_lip": vel_rows,
    }

    print(f"[probe] readout={key} dim={dim} r={r} L={positions} solver={args.solver} "
          f"max_jac_dim={args.max_jac_dim}")
    print(f"{'N':>4} {'sigma_max':>12} {'log_lip':>10} {'log|det|':>12} {'frob_est':>10}")
    for row in rows:
        sig = "—" if row["spectral_norm"] is None else f"{row['spectral_norm']:.4f}"
        lip = "—" if row["log_lip"] is None else f"{row['log_lip']:.4f}"
        det = "—" if row["log_absdet"] is None else f"{row['log_absdet']:.4f}"
        frob = "—" if row["frobenius_est"] is None else f"{row['frobenius_est']:.4f}"
        print(f"{row['n_steps']:>4} {sig:>12} {lip:>10} {det:>12} {frob:>10}")
    if any(not row["jac_exact"] for row in rows):
        print("注意：部分步数的可见商维数超过 --max-jac-dim：谱范数来自有限差分幂迭代（近似），"
              "Frobenius 为 VJP 估计，log|det| 未计算。")
    for v in vel_rows:
        lip = "—" if v["log_lip"] is None else f"{v['log_lip']:.4f}"
        print(f"速度场 t={v['t']}: log_lip={lip}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"[probe] 已写入 {args.out}")
    return result


if __name__ == "__main__":
    main()
