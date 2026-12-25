"""训练 opt-in 损失函数（由 training.losses 按配置分支懒加载）。

2026-12-25 新分支清理后仅保留 0.3b_stream / E008 配方在用的
``pooled_mean_pr_term`` / ``ema_pooled_mean_pr_term``。
"""

import torch

from model.cumulative_memory import (
    minimum_pr_spectral_from_moments,
    moment_matmul,
)


def pooled_mean_pr_term(history, current, eps=1e-12, r_cap=None):
    """C103: PR hinge over equally weighted sequence means.

    ``history`` contains detached earlier rows; ``current`` is the current
    connected block ``[K,d]``.  Only valid, nonempty sequences are passed in.
    The function returns ``(loss, info)`` and never clamps a zero trace into a
    seemingly healthy spectrum.  ``r_cap`` is useful for tiny tests; runtime
    uses ``r=min(d,G-1)``.
    """
    history_rows = [h.detach().float() for h in (history or [])]
    n_history = sum(int(h.size(0)) for h in history_rows)
    g = n_history + int(current.size(0))
    d = int(current.size(1))
    q_alg = min(d, max(g - 1, 0))
    r = q_alg
    if r_cap is not None:
        r = min(r, int(r_cap))
    info = {"g": g, "r": r, "pr": None, "trace": None,
            "valid": False, "n_current": int(current.size(0)),
            "rank_mode": "adaptive", "q_alg": q_alg,
            "reason": "PENDING"}
    safe_current = torch.nan_to_num(current, nan=0.0, posinf=0.0, neginf=0.0)
    zero = safe_current.sum() * 0.0
    if current.size(0) == 0:
        info["reason"] = "INVALID_EMPTY_CURRENT"
        return zero, info
    x = torch.cat(history_rows + [current.float()], dim=0)
    if not bool(torch.isfinite(x).all()):
        info["reason"] = "INVALID_NONFINITE"
        return zero, info
    if g < 2 or r < 2:
        info["reason"] = "INVALID_RANK_CAP" if g >= 2 else "INVALID_G_LT_2"
        return zero, info
    centered = x - x.mean(dim=0, keepdim=True)
    c = moment_matmul(centered.t(), centered)
    n = x.new_tensor(float(g))
    loss, pr_info = minimum_pr_spectral_from_moments(
        n, c, r_cap=r if r_cap is None else int(r_cap), eps=float(eps))
    info.update(pr_info)
    info["g"] = g
    info["n_current"] = int(current.size(0))
    if not bool(pr_info["valid"]):
        info["pr"] = None if pr_info.get("pr") is None else pr_info["pr"]
        info["reason"] = "INVALID_ZERO_TRACE"
        return zero, info
    if not bool(torch.isfinite(loss.detach()).all()):
        info["pr"] = None
        info["reason"] = "INVALID_NONFINITE"
        return zero, info
    info["reason"] = "TARGET_VALID"
    return loss.to(current.dtype), info


def ema_pooled_mean_pr_term(state, current, beta, eps=1e-12, r_cap=None):
    """DEV (10s)/(10s-warmup) EMA 谱守卫：指数加权二阶矩/均值。

    ``state`` 为 ``{"m","M","updates"}``（fp32 detach 常数）或 ``None``；
    ``current`` 是当前 microbatch 的 pooled 行 ``[G,d]``（带梯度）。
    返回 ``(loss, info, new_state)``。梯度只通过 ``current``，历史 m/M detach。
    """
    G = int(current.size(0))
    d = int(current.size(1))
    zero = current.sum() * 0.0
    info = {"g": G, "r": 0, "pr": None, "trace": None, "valid": False,
            "n_current": G, "rank_mode": "ema", "ema_beta": float(beta),
            "ema_updates": int((state or {}).get("updates", 0)),
            "n_eff": None, "reason": "PENDING"}
    if G == 0:
        info["reason"] = "INVALID_EMPTY_CURRENT"
        return zero, info, state
    cur = current.float()
    if not bool(torch.isfinite(cur).all()):
        info["reason"] = "INVALID_NONFINITE"
        return zero, info, state
    if state is None:
        state = {"m": torch.zeros(d, device=cur.device, dtype=torch.float64),
                 "M": torch.zeros(d, d, device=cur.device, dtype=torch.float64),
                 "updates": 0}
    m_hist = state["m"].to(device=cur.device, dtype=torch.float64)
    M_hist = state["M"].to(device=cur.device, dtype=torch.float64)
    cur64 = cur.double()
    beta = float(beta)
    t = int(state.get("updates", 0)) + 1
    rho = 1.0 - beta
    w_sum = 1.0 - rho ** t
    w_sq_sum = beta * (1.0 - rho ** (2 * t)) / (2.0 - beta)
    if not (w_sum > 1e-12 and w_sq_sum > 0.0):
        info["reason"] = "INVALID_WARMUP_WEIGHTS"
        return zero, info, state
    m_new = (1.0 - beta) * m_hist + beta * cur64.mean(dim=0)
    M_new = (1.0 - beta) * M_hist + beta * (cur64.t() @ cur64) / float(G)
    m_hat = m_new / w_sum
    M_hat = M_new / w_sum
    cov = M_hat - torch.outer(m_hat, m_hat)
    cov = 0.5 * (cov + cov.t())
    n_eff = float(G) * (w_sum * w_sum) / w_sq_sum
    n_eff = max(n_eff, 1.0)
    n_t = cur64.new_tensor(float(n_eff))
    new_state = {"m": m_new.detach(), "M": M_new.detach(), "updates": t}
    info["ema_updates"] = t
    info["n_eff"] = n_eff
    info["ema_w_sum"] = w_sum
    info["q_alg"] = int(min(d, max(int(n_eff) - 1, 0)))
    r_use = int(r_cap) if r_cap is not None else min(d, max(G - 1, 0))
    loss, pr_info = minimum_pr_spectral_from_moments(
        n_t, n_eff * cov, r_cap=r_use, eps=float(eps))
    info.update(pr_info)
    info["g"] = G
    info["n_current"] = G
    info["r_requested"] = int(r_use)
    info["reason"] = ("TARGET_VALID"
                      if bool(pr_info.get("valid"))
                      else str(pr_info.get("reason") or "INVALID_RANK_CAP"))
    return loss.to(current.dtype), info, new_state
