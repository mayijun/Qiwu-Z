r"""读出度量几何探针（§4.1.11 P3.9(g) 的先行只读判据）。

测的是什么
----------
$\mathbf G(z)=J_D(z)^\\top J_D(z)$，$J_D=\\partial\\,\\text{logits}/\\partial z$ 为整条
`z → TextDecoder → head` 链的雅可比。要回答的问题只有一个：

    **G(z) 随 z 变化吗？**

若几乎不变，说明非线性解码器没有诱导可训练的度量，"换成低秩 / MLP 读出头就能得到
非平凡几何"这条路不成立（§4.1.11 P3.9(f)(g)）。

为什么不直接构造 Jacobian
------------------------
整条链的 Jacobian 是 $(L\\cdot V)\\times(L\\cdot d)$，$V$ 可达 125k，逐基向量反向不可行。
本工具只取两个**谱标量**，都能在 O(1) 次前向内估出：

- $\\lambda_{\\max}(\\mathbf G)$：对 $J^\\top J$ 做幂迭代，JVP 用中心差分（SDPA 不支持
  前向自动微分），VJP 走反向；
- $\\operatorname{tr}(\\mathbf G)=\\mathbb E\\,\\|Ju\\|^2,\\ u\\sim\\mathcal N(0,I)$：
  Hutchinson 探针，每个探针一次前向。

外加：**同一组固定探针方向**上的 Rayleigh 商 $q_k(z)=u_k^\\top\\mathbf G(z)u_k$。
固定 $u_k$ 后，若度量不随 $z$ 变，$q_k(z)$ 必须逐点相同——这是对"度量是否平移不变"
最直接、最省算力的检验。并报主特征向量的跨 $z$ 夹角漂移。

口径与边界
----------
- $z$ 采样默认高斯（`--scales` 控制尺度）或 ckpt 自带分布无关；**没有**用真实编码器输出，
  因为离线主机无法装载 tokenizer / 数据。故结论的形状是"解码器在随机 $z$ 上是否表现出
  度量变异"：若在随机 $z$ 上都几乎不变，对真实数据更强；若变化明显，仍需在真实 $z$ 上复测。
- 只读：不写 ckpt、不改模型、不占 GPU（默认 CPU）。
- 可复用：分析对象全部由参数给出，不绑定 run 名 / 层名 / 配方；`--readout-key` 缺省时
  在二维 `decoder+head` 权重中唯一匹配，匹配不唯一即报错而不是猜。

用法（repo 根目录）：

    PYTHONPATH=. python3 dev/probe_metric_geometry.py --ckpt /path/to/ckpt.pt \\
        --readout-key text_decoder.head.weight --positions 2 --scales 1.0 --zs 4 \\
        --out /tmp/metric_geom.json
"""

from __future__ import annotations

import argparse
import json
import math

import torch

from model import MultimodalJEPA
from model.config import build_config, config_from_checkpoint
from dev.common.ckpt import load_blob, step_of


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="§4.1.11 P3.9(g) 读出度量几何探针")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="checkpoint 路径；cfg 从 checkpoint 读取")
    src.add_argument("--from-preset", help="预设名（仅冒烟：随机初始化，不代表训练后行为）")
    p.add_argument("--vocab-size", type=int, default=512, help="仅 --from-preset 使用")
    p.add_argument("--positions", type=int, default=None,
                   help="潜变量 token 数 L；默认取 cfg.text_max_len")
    p.add_argument("--readout-key", default=None,
                   help="参考用的常数读出权重键名（仅用于对照 W^T W 的谱）")
    p.add_argument("--zs", type=int, default=4, help="独立 z 采样点数")
    p.add_argument("--scales", default="1.0", help="逗号分隔的 z 尺度列表（乘在标准正态上）")
    p.add_argument("--probes", type=int, default=32, help="Hutchinson / 固定探针数")
    p.add_argument("--iters", type=int, default=8, help="幂迭代次数")
    p.add_argument("--fd-eps", type=float, default=1e-3, help="中心差分的相对步长")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None, help="结果 JSON 落盘路径（可选）")
    return p.parse_args(argv)


def load_model(blob, device):
    """只装权重，不重建 tokenizer（离线主机上 `build_model` 会卡在 HF 重试）。"""
    cfg = config_from_checkpoint(blob["cfg"])
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=False)
    model.restore_missing_targets_from_online(blob["model"])
    return cfg, model.eval()


def resolve_readout(model, cfg, key):
    sd = dict(model.state_dict())
    if key is not None:
        if key not in sd:
            raise SystemExit(f"readout key 不存在：{key}")
        return key, sd[key]
    cands = [k for k, v in sd.items()
             if v.ndim == 2 and v.shape[1] == cfg.dim and "decoder" in k
             and "head" in k and k.endswith("weight")]
    if len(cands) != 1:
        listing = "\n  ".join(cands) or "（无）"
        raise SystemExit(f"读出权重无法唯一确定，请用 --readout-key 指定。候选：\n  {listing}")
    return cands[0], sd[cands[0]]


def jacobian_apply(fn, z, v, eps):
    """中心差分 JVP：`J v ≈ (f(z+εv) - f(z-εv)) / (2ε)`，不进计算图。"""
    with torch.no_grad():
        return (fn(z + eps * v) - fn(z - eps * v)) / (2.0 * eps)


def metric_spectrum(fn, z, gen, probes, iters, eps):
    """返回 `(λmax(G), tr(G), v_top)`；`G = JᵀJ`。

    λmax 用幂迭代（`‖JᵀJv‖ → λmax`），tr 用 Hutchinson（`E‖Ju‖² = tr G`）。
    """
    scale = eps * (1.0 + float(z.detach().abs().max()))
    base = fn(z).detach()

    v = torch.randn(z.shape, generator=gen, dtype=z.dtype)
    v = (v / v.norm()).detach()
    lam = 0.0
    for _ in range(max(1, iters)):
        jv = jacobian_apply(fn, z, v, scale)
        _, vjp = torch.func.vjp(fn, z)
        jtj = vjp(jv)[0].detach()
        n = float(jtj.norm())
        if n <= 0.0:
            return 0.0, 0.0, v
        v = jtj / n
        lam = n

    total = 0.0
    for _ in range(max(1, probes)):
        u = torch.randn(z.shape, generator=gen, dtype=z.dtype)
        u = u / u.norm() * math.sqrt(u.numel())  # 归一化到 tr 的无偏尺度
        ju = jacobian_apply(fn, z, u, scale)
        total += float((ju * ju).sum())
    tr = total / max(1, probes)
    del base
    return lam, tr, v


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

    dec = getattr(model, "text_decoder", None)
    if dec is None:
        raise SystemExit("该 checkpoint 没有 text_decoder，无法测读出度量")

    positions = args.positions or getattr(cfg, "text_max_len", None)
    if not positions:
        raise SystemExit("无法推断 token 数，请显式传 --positions")

    def fn(z):
        return dec(z)

    scales = [float(s) for s in args.scales.split(",") if s.strip()]
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    rows = []

    for scale in scales:
        lam_vals, tr_vals, v_tops = [], [], []
        probe_q = []
        for _ in range(max(1, args.zs)):
            z = (scale * torch.randn(1, positions, cfg.dim, generator=gen,
                                     dtype=torch.float32)).to(device)
            lam, tr, v = metric_spectrum(fn, z, gen, args.probes, args.iters, args.fd_eps)
            lam_vals.append(lam)
            tr_vals.append(tr)
            v_tops.append(v.reshape(-1))
            # 固定方向探针：同一组 u_k 在所有 z 上复用（用固定种子重放）
            if not probe_q:
                fixed = torch.Generator(device="cpu").manual_seed(12345)
                dirs = [torch.randn(z.shape, generator=fixed, dtype=z.dtype).to(device)
                        for _ in range(args.probes)]
                probe_q = [[0.0] * max(1, args.zs) for _ in dirs]
            for k, u in enumerate(dirs):
                un = u / u.norm()
                ju = jacobian_apply(fn, z, un, args.fd_eps * (1.0 + float(z.abs().max())))
                probe_q[k][len(lam_vals) - 1] = float((ju * ju).sum())

        def spread(vals):
            logs = [math.log(max(x, 1e-30)) for x in vals]
            m = sum(logs) / len(logs)
            var = sum((x - m) ** 2 for x in logs) / len(logs)
            return {"mean_log": m, "std_log": math.sqrt(var), "max_minus_min_log": max(logs) - min(logs)}

        cos_min = 1.0
        for i in range(len(v_tops)):
            for j in range(i + 1, len(v_tops)):
                c = float(torch.dot(v_tops[i], v_tops[j])
                          / (v_tops[i].norm() * v_tops[j].norm() + 1e-30))
                cos_min = min(cos_min, c)
        probe_rel = []
        for q in probe_q:
            mq = sum(q) / len(q)
            if mq > 0:
                probe_rel.append((max(q) - min(q)) / mq)
        rows.append({
            "scale": scale,
            "log_lambda_max": spread(lam_vals),
            "log_trace": spread(tr_vals),
            "top_eigvec_min_cos": cos_min if len(v_tops) > 1 else None,
            "probe_rel_range": (sum(probe_rel) / len(probe_rel)) if probe_rel else None,
        })

    ref = None
    key = None
    try:
        key, W = resolve_readout(model, cfg, args.readout_key)
        Wf = W.detach().float()
        s = torch.linalg.svdvals(Wf)
        ref = {"readout_key": key,
               "log_lambda_max_head": math.log(float(s[0] ** 2)),
               "log_trace_head": math.log(float((Wf * Wf).sum()))}
    except SystemExit:
        pass

    result = {**meta, "positions": positions, "zs": max(1, args.zs),
              "probes": args.probes, "iters": args.iters, "rows": rows, "head_reference": ref}

    print(f"[metric] positions={positions} zs={args.zs} probes={args.probes} iters={args.iters}")
    print(f"{'scale':>6} {'logλmax':>9} {'±':>8} {'span':>8} "
          f"{'log tr':>9} {'±':>8} {'cos_min':>8} {'probe_rel':>9}")
    for r in rows:
        lm, lt = r["log_lambda_max"], r["log_trace"]
        cos = "—" if r["top_eigvec_min_cos"] is None else f"{r['top_eigvec_min_cos']:.3f}"
        pr = "—" if r["probe_rel_range"] is None else f"{r['probe_rel_range']:.4f}"
        print(f"{r['scale']:>6} {lm['mean_log']:>9.3f} {lm['std_log']:>8.3f} "
              f"{lm['max_minus_min_log']:>8.3f} {lt['mean_log']:>9.3f} {lt['std_log']:>8.3f} "
              f"{cos:>8} {pr:>9}")
    if ref:
        print(f"[metric] 常数读出参考（{ref['readout_key']}）："
              f"logλmax={ref['log_lambda_max_head']:.3f} log tr={ref['log_trace_head']:.3f}")
    print("判读：probe_rel≈0 且 logλmax / log tr 的跨 z 跨度≈0 ⇒ 度量平移不变；"
          "两项显著大于 0 ⇒ 度量随 z 变化（注意 LayerNorm 的雅可比依赖 z，这种变化是结构性必然，"
          "不等于训练出了几何）。")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"[metric] 已写入 {args.out}")
    return result


if __name__ == "__main__":
    main()
