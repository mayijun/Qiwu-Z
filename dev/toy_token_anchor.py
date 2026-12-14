"""DEV §2.2.96 机制级 toy：token 读出的选择退化 vs 锚 + 有界残差。

对应 C338 的两臂事实：lr 2e-5 时 test +1.95pp、PR/d 不降；lr 2e-4 时 PR/d −57%、
test −1.3pp。本 toy 只检验结构性问题，不追求真实模型数值：

- 数据：K 个类、每样本 J 个 token，`s0_j = signal·W[y] + noise·ξ_j`，W 冻结正交行；
- 在线 token：`s_j = s0_j + γ_j·(s0_j A)`（共享 A 与逐 token γ，模拟图像路径的
  逐 token 自由度）；读出与 C328 相同：`u_k = τ·logsumexp_j⟨s_j,w_k⟩/τ`，P=I；
- 训练：B=1 SGD，CE（全类候选）；
- 臂：图像 lr × `eps_rel`（`s = s0 + Π_ε(s−s0)`，ε=eps_rel×初始平均锚距）。

判据（机制级）：高 lr 无锚是否出现 PR/d 塌缩与精度下降；加锚是否保住 PR/d、
精度是否不低于无锚同 lr；并报告精度是否随 lr 提升（增益是否被锚限死）。

用法（全部参数显式，无默认 run）：
  python dev/toy_token_anchor.py --lr 1e-2 --eps-rel 0 1 2 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F


def make_data(K, d, J, N, signal, noise, seed, hetero=False):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    W = q[:K].contiguous()                      # [K,d] 正交行
    y = torch.randint(0, K, (N,), generator=g)
    xi = torch.randn(N, J, d, generator=g)
    if hetero:
        # 异质 token：只有少数 token 携带强类信号（模拟真实 token 的位置差异）
        amp = torch.rand(J, generator=g) * signal
        s0 = amp.view(1, J, 1) * W[y].unsqueeze(1) + noise * xi
    else:
        s0 = signal * W[y].unsqueeze(1) + noise * xi
    return W, y, s0


def pr_over_d(tokens):
    x = tokens.detach().reshape(-1, tokens.shape[-1]).float()
    x = x - x.mean(0, keepdim=True)
    cov = x.t() @ x / max(1, x.shape[0] - 1)
    lam = torch.linalg.eigvalsh(cov).clamp_min(0)
    s1, s2 = lam.sum(), (lam ** 2).sum()
    return float((s1 * s1) / (s2 * tokens.shape[-1]).clamp_min(1e-12))


def readout(tokens, W, tau=1.0):
    scores = torch.einsum("njd,kd->njk", tokens, W) / tau
    return tau * torch.logsumexp(scores, dim=1)


def run_arm(W, y, s0, lr, eps_rel, steps, seed, log_every=50, tau=1.0,
            arch="linear", hidden=64, candidates=0):
    g = torch.Generator().manual_seed(seed + 1000)
    n, J, d = s0.shape
    K = W.shape[0]
    gamma = torch.nn.Parameter(torch.full((J,), 0.05))
    params = [gamma]
    layers = None
    if arch == "mlp":
        w1 = torch.nn.Parameter(torch.randn(d, hidden, generator=g) * (1.0 / d ** 0.5))
        b1 = torch.nn.Parameter(torch.zeros(hidden))
        w2 = torch.nn.Parameter(torch.randn(hidden, d, generator=g) * (1.0 / hidden ** 0.5))
        b2 = torch.nn.Parameter(torch.zeros(d))
        layers = (w1, b1, w2, b2)
        params += [w1, b1, w2, b2]
        A = None
    else:
        A = torch.nn.Parameter(torch.eye(d))
        params.append(A)
    opt = torch.optim.SGD(params, lr=lr)

    def raw_delta(s):
        if arch == "mlp":
            w1, b1, w2, b2 = layers
            h = torch.tanh(s @ w1 + b1)
            dlt = h @ w2 + b2
        else:
            dlt = s @ A
        return gamma.view(1, J, 1) * dlt

    with torch.no_grad():
        gap0 = float(raw_delta(s0).norm(dim=-1).mean())

    def online(s):
        delta = raw_delta(s)
        if eps_rel > 0:
            eps = eps_rel * gap0
            norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            delta = delta * (eps / norm).clamp(max=1.0)
        return s + delta

    init_pr = pr_over_d(online(s0))
    accs, prs = [], []
    for step in range(1, steps + 1):
        i = int(torch.randint(0, n, (1,), generator=g))
        logits = readout(online(s0[i:i + 1]), W, tau)
        if candidates and candidates < K:
            keep = torch.randperm(K, generator=g)[:candidates]
            if int(y[i]) not in keep.tolist():
                keep[0] = y[i]
            sel = logits[:, keep]
            tgt = (keep == y[i]).nonzero()[0]
            loss = F.cross_entropy(sel, tgt)
        else:
            loss = F.cross_entropy(logits, y[i:i + 1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                logits = readout(online(s0), W, tau)
                accs.append(float(logits.argmax(1).eq(y).float().mean()))
                prs.append(pr_over_d(online(s0)))
    with torch.no_grad():
        delta = raw_delta(s0)
        clip = float((delta.norm(dim=-1) > gap0 * eps_rel).float().mean()) if eps_rel > 0 else 0.0
    return {"acc": accs[-1], "acc_curve": accs, "pr": prs[-1], "pr_init": init_pr,
            "pr_min": min(prs), "pr_retain": prs[-1] / init_pr if init_pr > 0 else 0.0,
            "gap0": gap0, "clip_frac": clip, "gamma": gamma.detach().tolist()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classes", type=int, default=16)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--signal", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--arch", default="linear", choices=["linear", "mlp"])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--candidates", type=int, default=0,
                   help=">0 时每步只给 K 个随机候选（含 gold），模拟真实 cloze")
    p.add_argument("--signal-hetero", action="store_true",
                   help="只有少数 token 携带强类信号（异质 token，模拟真实位置差异）")
    p.add_argument("--lr", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1])
    p.add_argument("--eps-rel", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    W, y, s0 = make_data(args.classes, args.dim, args.tokens, args.samples,
                         args.signal, args.noise, args.data_seed,
                         hetero=args.signal_hetero)
    rows = []
    for lr in args.lr:
        for eps in args.eps_rel:
            accs, rets, mins, clips = [], [], [], []
            for seed in args.seeds:
                r = run_arm(W, y, s0, lr, eps, args.steps, seed, tau=args.tau,
                            arch=args.arch, hidden=args.hidden,
                            candidates=args.candidates)
                accs.append(r["acc"])
                rets.append(r["pr_retain"])
                mins.append(r["pr_min"] / r["pr_init"])
                clips.append(r["clip_frac"])
            rows.append({"lr": lr, "eps_rel": eps,
                         "acc_mean": sum(accs) / len(accs),
                         "acc_std": (sum((a - sum(accs) / len(accs)) ** 2
                                         for a in accs) / len(accs)) ** 0.5,
                         "pr_retain_mean": sum(rets) / len(rets),
                         "pr_min_rel_mean": sum(mins) / len(mins),
                         "clip_frac_mean": sum(clips) / len(clips)})
            r = rows[-1]
            print(f"lr {lr:<7g} eps {eps:<4g} acc {r['acc_mean']:.4f}"
                  f"±{r['acc_std']:.4f}  PR retain {r['pr_retain_mean']:.3f}"
                  f"  PR min {r['pr_min_rel_mean']:.3f}"
                  f"  clip {r['clip_frac_mean']:.3f}", flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "rows": rows}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
