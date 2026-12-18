"""DEV §2.2.215 ICB：实例内容对照绑定的原生 token 集合损失（Lean ``InstanceContentBinding``）。

无参数、无投影的双向 token 集合目标（固定 τ，不做可学习温度或投影）：

  F_τ(Q, S) = mean_{q∈Q} logsumexp_{s∈S}(⟨q, s⟩ / τ) − log |S|,
  L_icb = ½·[CE(own, matched, random) 文本→图像 + CE(own, matched, random) 图像→文本]。

实现边界（与 Lean 定理对应）：
- token 在 fp32 下 ℓ2 归一化，集合分数用 fp32 logsumexp；
- **仅 own 候选与 query 参与反向**；matched/random donor 由当前 optimizer step 的
  同一组参数 θ_t 当代重编码（C661 donor provenance；见 `model/icb.py` 中的
  `ICBDonorBank` 与 `donor_encoder`），不假设 B>1 或 batch 内负例
  （B=1/grad_accum=4 可运行）；
- C660/Lean `stale_donor_margin_counterexample`：跨参数步缓存旧 donor token 会让
  “当前 own 远离旧帧”产生虚假 margin；因此 bank 只存原始输入、不存旧 token；
- C662/C663 全局均值中心化：raw token 的全局均值方向可能占 98–99% 能量，
  ℓ2 归一化会把内容对比压成 O((σ/M)²) 并让 CE 靠拉平候选分数降到 log3
  （Lean `mean_dominance_suppresses_cosine` / `collapse_lowers_loss_without_positive_margin`）。
  评分前对 own 与 donor raw token 减去 per-modality 因果 running mean μ（只用
  历史样本估计、不含当前样本），再做 `normalize_tokens` 与 `setScore`；中心化对
  共同平移严格不变（`dot_center_translation`）；
- 空集合或零范数 token 视为 INVALID 并整条样本方向精确旁路（不在 Lean 定理内）；
- matched donor 只按 caption 的 surface token 相似度选，且必须与当前样本 image_key 不同、
  caption_key 不同（同图多 caption 是正例，不能当负例；重复行/同图均会被剔除）。

Lean 已证：内积保持变换下集合分数不变（坐标规范自由）、候选无关加性项相消、
均匀/塌缩候选下界 log K、常数相似度下 −log n 长度归一化、token 置换不变，
以及 stale donor 虚假 margin/CE 下界反例（§7）。
Lean 不证明：内容可辨识性、matched donor 质量、优化可达/收敛、decoder 源消费、
几何不塌缩、非空/零范数/bf16/eps 数值实现——这些由 Gate 0 与预注册实验另行裁决。
"""

from __future__ import annotations

import math
import random

import torch


ICB_TAU_DEFAULT = 0.07
ICB_EPS_DEFAULT = 1e-6
ICB_MEAN_WINDOW_DEFAULT = 200  # microbatches ≈ 50 optimizer steps (g=4)
ICB_OBJECTIVE_DEFAULT = "ce"
ICB_HINGE_MARGIN_DEFAULT = 0.5  # DEV §2.2.219：Fτ 单位下的正目标 margin


def caption_surface_features(token_ids, pad_id, special_ids=()):
    """从一条 padded caption token id 列表抽取 (caption_key, surface_tokens)。

    caption_key 去 pad，用于精确排除重复 caption；surface_tokens 再去特殊 token，
    用于 matched donor 的表面相似度打分（全特殊时退回 caption_key）。
    """
    cap = tuple(int(t) for t in token_ids if int(t) != int(pad_id))
    special = {int(x) for x in special_ids}
    surf = tuple(t for t in cap if t not in special)
    if not surf:
        surf = cap
    return cap, surf


class _SurfaceStats:
    __slots__ = ("bow", "bow_norm2", "tok_set", "bigram_set", "length")

    def __init__(self, surface):
        self.length = len(surface)
        bow = {}
        for token in surface:
            bow[token] = bow.get(token, 0) + 1
        self.bow = bow
        self.bow_norm2 = sum(c * c for c in bow.values())
        self.tok_set = frozenset(bow)
        self.bigram_set = frozenset(zip(surface[:-1], surface[1:]))


def _bow_cosine(a: _SurfaceStats, b: _SurfaceStats) -> float:
    if not a.bow or not b.bow:
        return 0.0
    if len(a.bow) > len(b.bow):
        a, b = b, a
    dot = sum(c * b.bow.get(t, 0) for t, c in a.bow.items())
    return dot / (math.sqrt(a.bow_norm2 * b.bow_norm2) + 1e-12)


def _jaccard(a, b) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def surface_match_score(q: _SurfaceStats, c: _SurfaceStats) -> float:
    """与 Gate 0 一致的表面相似度：BOW 余弦 + token/bigram Jaccard − 长度差。"""
    return (
        0.5 * _bow_cosine(q, c)
        + 0.5 * _jaccard(q.tok_set, c.tok_set)
        + 0.25 * _jaccard(q.bigram_set, c.bigram_set)
        - 0.05 * abs(q.length - c.length)
    )


def normalize_tokens(tokens, valid, eps=ICB_EPS_DEFAULT):
    """fp32 ℓ2 归一化；返回 (unit_tokens, ok_mask)。

    ok = valid 且 ‖x‖ > eps。零范数/无效 token 置零并在 ok 中排除，不产生 NaN。
    """
    x = tokens.float()
    n2 = (x * x).sum(dim=-1)
    ok = valid.bool() & (n2 > eps * eps)
    inv = torch.where(
        ok, torch.rsqrt(n2.clamp_min(eps * eps)), torch.zeros_like(n2))
    unit = x * inv.unsqueeze(-1)
    return unit, ok


def _set_score(q_unit, q_ok, s_unit, s_ok, tau):
    """F_τ(Q,S)：所有 token 均已单位化，故余弦=内积；空集合返回 None。"""
    q = q_unit[q_ok]
    s = s_unit[s_ok]
    if q.size(0) == 0 or s.size(0) == 0:
        return None
    logits = (q @ s.t()) / float(tau)
    row = torch.logsumexp(logits.float(), dim=1)
    return row.mean() - math.log(float(s.size(0)))


def _direction_candidate_loss(q_u, q_ok, own_u, own_ok,
                              mat_u, mat_ok, rnd_u, rnd_ok, tau,
                              objective=ICB_OBJECTIVE_DEFAULT,
                              hinge_margin=ICB_HINGE_MARGIN_DEFAULT):
    """单方向候选损失（own 为正），返回 (loss, scores, margins) 或 None。

    objective="ce"：三候选 softmax CE（旧路径）。
    objective="hinge2"：DEV §2.2.219 正目标平方铰链
      ½[relu(m−Δ_matched)² + relu(m−Δ_random)²]；m>0 时 margin=0 不再接近零损失。
    """
    own = _set_score(q_u, q_ok, own_u, own_ok, tau)
    mat = _set_score(q_u, q_ok, mat_u, mat_ok, tau)
    rnd = _set_score(q_u, q_ok, rnd_u, rnd_ok, tau)
    if own is None or mat is None or rnd is None:
        return None
    if objective == "ce":
        logits = torch.stack([own, mat, rnd])
        loss = torch.logsumexp(logits, dim=0) - own
    elif objective == "hinge2":
        m = float(hinge_margin)
        hm = torch.relu(m - (own - mat))
        hr = torch.relu(m - (own - rnd))
        loss = 0.5 * (hm * hm + hr * hr)
    else:
        raise ValueError(f"未知 icb_objective: {objective}")
    return loss, own, mat, rnd, own - mat, own - rnd


class ICBDonorBank:
    """FIFO donor 样本池：只存原始输入，donor token 由当前参数当代重编码。

    C660 诊断：若 bank 缓存 detached 旧 token，optimizer 步间参数更新后当前 own
    与旧权重 donor 处于不同表示帧，“远离旧帧”就能降低候选 CE，产生无当代判别力
    的虚假 margin（Lean `stale_donor_margin_counterexample`）。本池仅保存原始
    样本输入（训练 img 张量、文本 token ids 与身份/表面统计）的 detached CPU
    副本；每次被选为 donor 时由调用方用当前 optimizer step 的 θ_t 重新编码，
    保证 own 与 donor 同帧（`math/dev.md §2.2.215` C661 协议）。

    image_key 必须存在且非空；同 image_key（同图）或同 caption_key 的候选不作
    donor。bank 不进入 checkpoint。
    """

    def __init__(self, capacity=64, min_candidates=2, seed=123,
                 tau=ICB_TAU_DEFAULT, eps=ICB_EPS_DEFAULT,
                 mean_window=ICB_MEAN_WINDOW_DEFAULT):
        if int(capacity) < 3:
            raise ValueError("icb_bank_capacity 必须 >=3")
        if int(min_candidates) < 2:
            raise ValueError("ICB 至少需要 2 个有效 donor 候选（matched+random）")
        self.capacity = int(capacity)
        self.min_candidates = int(min_candidates)
        self.seed = int(seed)
        self.tau = float(tau)
        self.eps = float(eps)
        self.mean_window = max(1, int(mean_window))
        self._rng = random.Random(self.seed)
        self._entries = []
        # C663：per-modality 因果 running mean（detached CPU fp32 向量）；
        # 只在当前 microbatch 完成 ICB 评分后更新，永不用包含当前样本的均值中心化当前样本。
        self.mean_img = None
        self.mean_txt = None
        self.mean_count = 0

    def __len__(self):
        return len(self._entries)

    def clear(self):
        self._entries.clear()
        self._rng = random.Random(self.seed)
        self.mean_img = None
        self.mean_txt = None
        self.mean_count = 0

    def get_means(self, device):
        """返回当前 (μ_img, μ_txt)（CPU→device）；未初始化时返回 (None, None)。"""
        if self.mean_img is None or self.mean_txt is None:
            return None, None
        return self.mean_img.to(device), self.mean_txt.to(device)

    @torch.no_grad()
    def update_means(self, image_tokens, image_valid, text_tokens, text_valid):
        """用当前样本的 raw token 均值更新 running mean（detached，因果后置）。

        n=1 直接初始化为当前样本均值；n≤W 时按 1/n 累积平均；n>W 后
        β=1/W 指数滑动。任一模态无有效 token 时不更新。
        """
        vi = image_valid.bool()
        vt = text_valid.bool()
        if not bool(vi.any()) or not bool(vt.any()):
            return False
        mi = image_tokens.float()[vi].detach().mean(0).to("cpu")
        mt = text_tokens.float()[vt].detach().mean(0).to("cpu")
        n = self.mean_count + 1
        beta = 1.0 / float(min(n, self.mean_window))
        if self.mean_img is None:
            self.mean_img = mi.clone()
            self.mean_txt = mt.clone()
        else:
            self.mean_img = (1.0 - beta) * self.mean_img + beta * mi
            self.mean_txt = (1.0 - beta) * self.mean_txt + beta * mt
        self.mean_count = n
        return True

    def select(self, image_key, caption_key, surface):
        """选 (matched, random, matched_score, random_score)；不足候选返回 None。"""
        if not image_key:
            return None
        q_stats = _SurfaceStats(surface)
        cands = []
        for idx, entry in enumerate(self._entries):
            if entry["image_key"] == image_key:
                continue
            if caption_key and entry["caption_key"] == caption_key:
                continue
            cands.append(idx)
        if len(cands) < self.min_candidates:
            return None
        best_idx = None
        best_score = -1e30
        for idx in cands:
            score = surface_match_score(q_stats, self._entries[idx]["surface"])
            # 同分保留更早入队（更老）的候选，保证确定性。
            if score > best_score:
                best_score = score
                best_idx = idx
        rnd_cands = [idx for idx in cands if idx != best_idx]
        if not rnd_cands:
            return None
        rnd_idx = self._rng.choice(rnd_cands)
        rnd_score = surface_match_score(q_stats, self._entries[rnd_idx]["surface"])
        return {
            "matched": best_idx,
            "random": rnd_idx,
            "matched_score": float(best_score),
            "random_score": float(rnd_score),
        }

    def entry_inputs(self, idx):
        """取 donor 样本的原始输入 (img [1,C,H,W], txt [1,L])，位于 CPU。"""
        e = self._entries[idx]
        return e["image"], e["text"]

    @torch.no_grad()
    def enqueue(self, image, text, image_key, caption_key, surface):
        """入队当前样本的原始输入（detached CPU 副本；不存旧 token）。"""
        if not image_key:
            return False
        if image.size(0) != 1 or text.size(0) != 1:
            raise ValueError(
                f"ICBDonorBank 按单个样本入队，需 batch=1（得到 {image.size(0)}/{text.size(0)}）")
        entry = {
            "image": image.detach().to("cpu").clone(),
            "text": text.detach().to("cpu").clone(),
            "image_key": str(image_key),
            "caption_key": tuple(caption_key),
            "surface": _SurfaceStats(surface),
        }
        self._entries.append(entry)
        if len(self._entries) > self.capacity:
            self._entries.pop(0)
        return True


def _mean_or_none(values):
    return torch.stack(values).mean() if values else None


def compute_icb_loss(img_tokens, valid_i, txt_tokens, valid_t,
                     txt_ids, image_keys, bank, pad_id,
                     donor_encoder=None, img_raw=None,
                     special_ids=(), tau=ICB_TAU_DEFAULT,
                     eps=ICB_EPS_DEFAULT,
                     objective=ICB_OBJECTIVE_DEFAULT,
                     hinge_margin=ICB_HINGE_MARGIN_DEFAULT):
    """计算当前 microbatch 的 ICB 损失并更新 donor 样本池。

    img_tokens/txt_tokens 为干净在线编码器的原生 Z token [B,N,d]、[B,L,d]；
    txt_ids 为对应 token id [B,L]；img_raw 为对应原始图像输入 [B,C,H,W]。
    返回 (loss, stats)。batch 中每个样本独立处理；image_keys 缺失时 fail-closed
    抛错（不允许静默退化成无身份约束的 donor）。

    donor provenance（C661）：matched/random donor 不读取任何缓存 token，而是
    通过 `donor_encoder(img, txt)` 用当前 optimizer step 参数 θ_t 当代重编码；
    缺失 donor_encoder/img_raw 直接抛错，禁止回退到旧 token 帧。
    """
    if image_keys is None:
        raise RuntimeError(
            "icb_weight>0 需要 image_keys（图像身份）；真实流需 require_image_path，"
            "不允许静默退化成无身份约束 donor")
    if donor_encoder is None or img_raw is None:
        raise RuntimeError(
            "ICB 需要 donor_encoder 与 img_raw：donor 必须由当前参数当代重编码，"
            "禁止复用 bank 中的旧 token 帧")
    batch = img_tokens.size(0)
    if len(image_keys) != batch:
        raise RuntimeError(
            f"image_keys 长度 {len(image_keys)} 与 batch {batch} 不一致")
    if img_raw.size(0) != batch:
        raise RuntimeError(
            f"img_raw batch {img_raw.size(0)} 与 token batch {batch} 不一致")
    device = img_tokens.device
    tau = float(tau)
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("icb_tau 必须为有限正数")
    if objective not in ("ce", "hinge2"):
        raise ValueError(f"未知 icb_objective: {objective}")
    hinge_margin = float(hinge_margin)
    if objective == "hinge2" and (not math.isfinite(hinge_margin) or hinge_margin <= 0.0):
        raise ValueError("icb_hinge_margin 必须为有限正数")

    t2i_losses, t2i_own, t2i_mat, t2i_rnd = [], [], [], []
    t2i_mmat, t2i_mrnd = [], []
    i2t_losses, i2t_own, i2t_mat, i2t_rnd = [], [], [], []
    i2t_mmat, i2t_mrnd = [], []
    valid_fracs = []
    match_scores, rand_scores = [], []
    n_valid_t2i = n_valid_i2t = 0
    n_invalid = 0
    n_identity_missing = 0
    n_bank_enqueued = 0
    n_donor_reencoded = 0
    n_mean_updates = 0
    # C663 防共模观测：中心化后/前 token 范数比（own 样本，prior μ，detached）。
    cnr_img, cnr_txt = [], []
    mu_i, mu_t = bank.get_means(device)

    def _encode_donor(idx):
        """取 donor 原始输入并用当前参数重编码；减去当前 μ 后单位化。"""
        d_img_raw, d_txt_raw = bank.entry_inputs(idx)
        out = donor_encoder(d_img_raw.to(device), d_txt_raw.to(device))
        if not isinstance(out, (tuple, list)) or len(out) != 4:
            raise RuntimeError(
                "donor_encoder 必须返回 (img_tokens, img_valid, txt_tokens, txt_valid)")
        d_img_tok, d_img_val, d_txt_tok, d_txt_val = out
        if d_img_tok.size(0) != 1 or d_txt_tok.size(0) != 1:
            raise RuntimeError(
                f"donor_encoder 需返回 batch=1 的 token（得到 {d_img_tok.size(0)}/"
                f"{d_txt_tok.size(0)}）")
        du_i, ok_i = normalize_tokens(
            d_img_tok[0].float() - mu_i.unsqueeze(0), d_img_val[0], eps)
        du_t, ok_t = normalize_tokens(
            d_txt_tok[0].float() - mu_t.unsqueeze(0), d_txt_val[0], eps)
        return du_i, ok_i, du_t, ok_t

    for b in range(batch):
        image_key = image_keys[b] if isinstance(image_keys, (list, tuple)) else None
        if not isinstance(image_key, str) or not image_key:
            n_identity_missing += 1
            raise RuntimeError(
                f"ICB 第 {b} 个样本缺少有效 image_key（必须为非空字符串）")
        ids = txt_ids[b].detach().cpu().tolist()
        cap_key, surf = caption_surface_features(ids, pad_id, special_ids)
        raw_valid_i = valid_i[b].bool()
        raw_valid_t = valid_t[b].bool()

        # 任一模态原始 valid 为空 ⇒ 不入队、不计损失。
        if not bool(raw_valid_i.any()) or not bool(raw_valid_t.any()):
            n_invalid += 1
            continue

        img_ok = txt_ok = None
        img_u = txt_u = None
        if mu_i is not None and mu_t is not None:
            # C663：减去 prior running mean μ 后再 ℓ2 归一化（不含当前样本）。
            xi = img_tokens[b].float()
            xt = txt_tokens[b].float()
            ci = xi - mu_i.unsqueeze(0)
            ct = xt - mu_t.unsqueeze(0)
            img_u, img_ok = normalize_tokens(ci, raw_valid_i, eps)
            txt_u, txt_ok = normalize_tokens(ct, raw_valid_t, eps)
            # 防共模观测：‖x−μ‖/‖x‖（valid token 均值比；越小表示共模能量越主导）。
            with torch.no_grad():
                cnr_img.append(
                    ci[raw_valid_i].norm(dim=-1).mean()
                    / xi[raw_valid_i].norm(dim=-1).mean().clamp_min(eps))
                cnr_txt.append(
                    ct[raw_valid_t].norm(dim=-1).mean()
                    / xt[raw_valid_t].norm(dim=-1).mean().clamp_min(eps))

        if img_u is None or not bool(img_ok.any()) or not bool(txt_ok.any()):
            n_invalid += 1
        else:
            sel = bank.select(image_key, cap_key, surf)
            if sel is not None:
                mat_i, mat_i_ok, mat_t, mat_t_ok = _encode_donor(sel["matched"])
                rnd_i, rnd_i_ok, rnd_t, rnd_t_ok = _encode_donor(sel["random"])
                n_donor_reencoded += 2
                sample_dirs = 0

                res_t2i = _direction_candidate_loss(
                    txt_u, txt_ok, img_u, img_ok,
                    mat_i, mat_i_ok, rnd_i, rnd_i_ok, tau,
                    objective=objective, hinge_margin=hinge_margin)
                if res_t2i is not None:
                    loss, own, mat, rnd, mmat, mrnd = res_t2i
                    t2i_losses.append(loss)
                    t2i_own.append(own.detach())
                    t2i_mat.append(mat.detach())
                    t2i_rnd.append(rnd.detach())
                    t2i_mmat.append(mmat.detach())
                    t2i_mrnd.append(mrnd.detach())
                    n_valid_t2i += 1
                    sample_dirs += 1
                else:
                    n_invalid += 1

                res_i2t = _direction_candidate_loss(
                    img_u, img_ok, txt_u, txt_ok,
                    mat_t, mat_t_ok, rnd_t, rnd_t_ok, tau,
                    objective=objective, hinge_margin=hinge_margin)
                if res_i2t is not None:
                    loss, own, mat, rnd, mmat, mrnd = res_i2t
                    i2t_losses.append(loss)
                    i2t_own.append(own.detach())
                    i2t_mat.append(mat.detach())
                    i2t_rnd.append(rnd.detach())
                    i2t_mmat.append(mmat.detach())
                    i2t_mrnd.append(mrnd.detach())
                    n_valid_i2t += 1
                    sample_dirs += 1
                else:
                    n_invalid += 1
                match_scores.append(torch.tensor(sel["matched_score"], device=device))
                rand_scores.append(torch.tensor(sel["random_score"], device=device))
                valid_fracs.append(torch.tensor(sample_dirs / 2.0, device=device))
            else:
                n_invalid += 1

        # donor 选择完成后才入队当前样本（原始输入 CPU 副本，不存旧 token），
        # 因此当前样本永不成为自己的 donor；后续 microbatch 选择它时会按当前 θ_t 重编码。
        if bank.enqueue(img_raw[b:b + 1], txt_ids[b:b + 1],
                        image_key, cap_key, surf):
            n_bank_enqueued += 1
        # 评分完成后再更新 running mean，保证当前样本永远不用包含自身均值的 μ 中心化。
        if bank.update_means(img_tokens[b], raw_valid_i, txt_tokens[b], raw_valid_t):
            n_mean_updates += 1
        mu_i, mu_t = bank.get_means(device)

    direction_means = []
    if t2i_losses:
        direction_means.append(torch.stack(t2i_losses).mean())
    if i2t_losses:
        direction_means.append(torch.stack(i2t_losses).mean())
    if direction_means:
        loss = sum(direction_means) / float(len(direction_means))
    else:
        # 无有效方向（warmup 或空/零集合）：返回与图相连的精确零，避免破坏 DDP/反传。
        loss = (img_tokens.float().sum() + txt_tokens.float().sum()) * 0.0

    stats = {
        "icb_valid_t2i": n_valid_t2i,
        "icb_valid_i2t": n_valid_i2t,
        "icb_invalid": n_invalid,
        "icb_identity_missing": n_identity_missing,
        "icb_bank_size": len(bank),
        "icb_bank_enqueued": n_bank_enqueued,
        "icb_donor_reencoded": n_donor_reencoded,
        "icb_mean_count": int(bank.mean_count),
        "icb_mean_updates": n_mean_updates,
        "icb_mean_img_norm": (float(bank.mean_img.norm())
                              if bank.mean_img is not None else 0.0),
        "icb_mean_txt_norm": (float(bank.mean_txt.norm())
                              if bank.mean_txt is not None else 0.0),
        "icb_centered_norm_ratio_img": _mean_or_none(cnr_img),
        "icb_centered_norm_ratio_txt": _mean_or_none(cnr_txt),
        "icb_t2i": _mean_or_none(t2i_losses),
        "icb_i2t": _mean_or_none(i2t_losses),
        "icb_t2i_own": _mean_or_none(t2i_own),
        "icb_t2i_matched": _mean_or_none(t2i_mat),
        "icb_t2i_random": _mean_or_none(t2i_rnd),
        "icb_t2i_margin_matched": _mean_or_none(t2i_mmat),
        "icb_t2i_margin_random": _mean_or_none(t2i_mrnd),
        "icb_i2t_own": _mean_or_none(i2t_own),
        "icb_i2t_matched": _mean_or_none(i2t_mat),
        "icb_i2t_random": _mean_or_none(i2t_rnd),
        "icb_i2t_margin_matched": _mean_or_none(i2t_mmat),
        "icb_i2t_margin_random": _mean_or_none(i2t_mrnd),
        "icb_matched_surface_score": _mean_or_none(match_scores),
        "icb_random_surface_score": _mean_or_none(rand_scores),
        "icb_valid_frac": _mean_or_none(valid_fracs),
    }
    # 去掉未观测的诊断键，避免 TensorBoard 写入 None；counts 始终保留。
    stats = {k: v for k, v in stats.items() if v is not None}
    return loss, stats
