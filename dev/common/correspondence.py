"""逐 token 跨模态软对应原语：log-domain 非平衡 Sinkhorn + 公共轴聚合。

口径按 ``math/dev.md`` §2.2.116（L1 教师锚定软对应）定义：两侧 token 先单位化，
代价取 ``1-cos``，解**带 dustbin 的非平衡熵正则 OT**，再把计划沿**固定几何映射**
聚合到公共轴（粗网格胞元 / 词序号）后比较。

只读且逐样本：单样本独立求解（``B=1`` 可估），不依赖 batch 统计、不进入计算图、
不改变任何模型或数据状态。栅格与词聚合都是固定映射（不看表示、不学习），因此
不构成 §2.2.116 P1 的循环；代价与计划只依赖两侧相对帧，单侧旋转会改变它。

形状约定（输入 token 均已按 mask 筛过）：图像 patch ``[P,d]``、文本 token
``[L,d]``，token 计划 ``[L,P]``；聚合到胞元后 ``[L,C]``，再聚合到词后 ``[W,C]``。
两侧 ``P`` / ``L`` 可以不同，禁止用下标跨侧对齐。
"""

from __future__ import annotations

import math

import torch

from dev.common.memguard import guard_matrix

_TINY = 1e-12


def _mass_vector(mass, n, default):
    """把标量/一维边际参数规范成 ``[n,1]`` 浮点张量。"""
    if mass is None:
        return torch.full((n, 1), float(default), dtype=torch.float64)
    v = torch.as_tensor(mass).double().reshape(-1, 1)
    if v.numel() == 1:
        v = v.expand(n, 1)
    if v.size(0) != n:
        raise ValueError(f"mass length {v.size(0)} != expected {n}")
    return v.clamp_min(0.0)


def log_sinkhorn_unbalanced(cost, eps=0.05, tau=0.5, iters=60,
                            row_mass=None, col_mass=None):
    """KL 非平衡 Sinkhorn（Chizat 型），全程 log-domain。

    参数:
        cost: ``[L,J]`` 代价（可转 float64），典型为 ``1-cos`` ∈ ``[0,2]``。
        eps: 熵正则温度；核 ``K = exp(-cost/eps)``。
        tau: 行弃配罚（dustbin）。``tau`` 越小弃配越贵，行质量越贴近边际；
            ``tau`` 越大越容易把整行丢进 dustbin。
        iters: 交替缩放次数（``>=1``）。
        row_mass: 行边际上界，默认 ``1/L``；可为标量或 ``[L]``。
        col_mass: 列边际上界，默认 ``1/J``；可为标量或 ``[J]``。

    返回:
        ``(plan [L,J], dustbin_mass [L])``，其中
        ``dustbin_mass = clamp(row_mass - plan.sum(1), min=0)``（逐行，非负截断）。

    口径说明:
        行列质量是**上界式**松弛：缩放因子 ``(a/(Kv))^(tau/(tau+eps))`` 只把边际
        往目标值推，**不保证** ``plan.sum(1)`` 恰为 ``1/L``；差额就是 dustbin。
        这在 §2.2.116 里解释为"该词在本图中无视觉指称或不可定位"。全 log-domain
        迭代避免 ``1024×20`` 规模以外 ``exp`` 上溢/下溢。本函数只解一个有限维凸
        问题，不证明对应关系存在，也不给出语义解释。
    """
    if cost.dim() != 2:
        raise ValueError(f"cost must be [L,J], got {tuple(cost.shape)}")
    c = cost.double()
    if not bool(torch.isfinite(c).all()):
        raise ValueError("cost contains non-finite entries")
    rows, cols = int(c.size(0)), int(c.size(1))
    if rows < 1 or cols < 1:
        raise ValueError("cost must be non-empty")
    if int(iters) < 1:
        raise ValueError("iters must be >= 1")
    eps = float(eps)
    tau = float(tau)
    if eps <= 0.0 or tau <= 0.0:
        raise ValueError("eps and tau must be positive")

    a = _mass_vector(row_mass, rows, 1.0 / rows)
    b = _mass_vector(col_mass, cols, 1.0 / cols).t()  # [1,cols]
    alpha = tau / (tau + eps)
    log_k = -c / eps
    log_a = a.log()
    log_b = b.log()

    f = torch.zeros(rows, 1, dtype=c.dtype)
    g = torch.zeros(1, cols, dtype=c.dtype)
    for _ in range(int(iters)):
        f = alpha * (log_a - torch.logsumexp(log_k + g, dim=1, keepdim=True))
        g = alpha * (log_b - torch.logsumexp(log_k + f, dim=0, keepdim=True))

    plan = torch.exp(f + log_k + g)
    dust = (a - plan.sum(dim=1, keepdim=True)).clamp_min(0.0).reshape(-1)
    return plan, dust


def cosine_cost(x, y):
    """``1 - cos`` 代价矩阵 ``[L,J]``；对零范数行做 clamp。

    ``x`` 为文本侧 ``[L,d]``、``y`` 为图像侧 ``[J,d]``（同一帧，``d`` 必须相同）。
    零范数行被夹到 ``_TINY``，其代价退化为 1（该行无方向信息）。返回值夹在
    ``[0,2]`` 内以吃掉浮点误差。该代价满足 §2.2.116 的全局规范不变
    （两侧同乘正交 ``Q`` 不变），但**单侧**旋转会改变它。
    """
    a = torch.as_tensor(x).double()
    b = torch.as_tensor(y).double()
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(f"need [n,d] inputs, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.size(1) != b.size(1):
        raise ValueError(
            f"feature dim mismatch: {a.size(1)} vs {b.size(1)}; 1-cos 需要同一帧")
    an = a / a.norm(dim=1, keepdim=True).clamp_min(_TINY)
    bn = b / b.norm(dim=1, keepdim=True).clamp_min(_TINY)
    return (1.0 - an @ bn.t()).clamp(0.0, 2.0)


def grid_index(grid_hw, coarse):
    """把 ``h×w`` patch 栅格按**格心**归入 ``coarse×coarse`` 胞元。

    返回 ``LongTensor[h*w]``，行优先编号 ``cell = row*coarse + col``，与
    ``cell_centers`` 的编号一致；patch 顺序本身也是行优先（与 ``[P,d]`` 的
    展平顺序一致）。

    对任意 ``1 <= coarse <= min(h, w)`` 成立：每个 patch 唯一落入一个胞元。
    当 ``h`` 不是 ``coarse`` 的整数倍时，某些 patch 的格心会**正好落在胞元边界**
    （例如 14/4：patch 3 的格心 3.5 落在 0/1 边界），此时按 ``floor`` 统一取
    右（下）侧胞元——这里是确定性的 tie-break，不是面积多数。
    """
    h, w = int(grid_hw[0]), int(grid_hw[1])
    c = int(coarse)
    if h < 1 or w < 1:
        raise ValueError(f"invalid grid {grid_hw}")
    if not 1 <= c <= min(h, w):
        raise ValueError(f"coarse={c} must be in [1, min({h},{w})]")
    rows = torch.arange(h).double().add(0.5).mul(c / h).floor().long().clamp(0, c - 1)
    cols = torch.arange(w).double().add(0.5).mul(c / w).floor().long().clamp(0, c - 1)
    return (rows[:, None] * c + cols[None, :]).reshape(-1)


def aggregate_to_cells(plan, patch_cell, n_cells):
    """``[L,P]`` 计划按 patch→胞元归约成 ``[L,n_cells]``（scatter-add）。

    ``patch_cell`` 是**每个被提供 patch 的胞元编号**（``[P]``），必须与 ``plan``
    的列同序；若上游用 mask 筛掉了部分 patch，应先用同一 mask 过滤
    ``grid_index`` 的结果再传入，否则列与几何错位。
    """
    p = torch.as_tensor(plan).double()
    if p.dim() != 2:
        raise ValueError(f"plan must be [L,P], got {tuple(p.shape)}")
    cell = torch.as_tensor(patch_cell).long().reshape(-1)
    if cell.numel() != p.size(1):
        raise ValueError(f"patch_cell {cell.numel()} != plan columns {p.size(1)}")
    c = int(n_cells)
    if c < 1:
        raise ValueError("n_cells must be >= 1")
    if cell.numel() and (int(cell.min()) < 0 or int(cell.max()) >= c):
        raise ValueError(f"patch_cell out of [0,{c})")
    out = torch.zeros(p.size(0), c, dtype=p.dtype)
    out.index_add_(1, cell, p)
    return out


def aggregate_to_words(plan, word_ids, n_words):
    """``[L,C]`` 计划按 token→词序号求和成 ``[W,C]``；忽略 ``word_ids < 0``。

    ``word_ids`` 是**每个 token 所属词序号**（``[L]``）。``word_ids < 0`` 表示非
    content token（标点/特殊 token），其质量被丢弃；缺词保留全零行，以便两侧用
    同一条 caption 的并集词轴比较。
    """
    p = torch.as_tensor(plan).double()
    if p.dim() != 2:
        raise ValueError(f"plan must be [L,C], got {tuple(p.shape)}")
    ids = torch.as_tensor(word_ids).long().reshape(-1)
    if ids.numel() != p.size(0):
        raise ValueError(f"word_ids {ids.numel()} != plan rows {p.size(0)}")
    w = int(n_words)
    if w < 1:
        raise ValueError("n_words must be >= 1")
    out = torch.zeros(w, p.size(1), dtype=p.dtype)
    keep = ids >= 0
    if bool(keep.any()):
        idx = ids[keep]
        top = int(idx.max())
        if top >= w:
            raise ValueError(f"word id {top} >= n_words {w}")
        out.index_add_(0, idx, p[keep])
    return out


def plan_stats(plan_t, plan_s, conf_mask=None):
    """逐样本比较两个计划的整体一致度与定位退化程度。

    参数:
        plan_t: 教师计划 ``[N,W,C]``（float64/float32 均可）。
        plan_s: 学生计划 ``[N,W,C]``，与 ``plan_t`` 同形。
        conf_mask: ``[N,W]`` bool，仅这些词进入 ``top1_agree``；``None`` 表示全 True。

    返回 dict（键为逐样本 ``[N]`` 张量）:
        ``cosine``: 把 ``[W,C]`` 展平后的余弦（尺度不变，两个常数计划也会接近 1，
            因此必须与 null 一起读）；两侧全零时为 0。
        ``top1_agree``: ``argmax`` 胞元一致率，仅统计 ``conf_mask`` 为 True 且两侧
            该行有质量的词；无有效词时为 ``nan``。
        ``row_entropy``: **学生**计划的归一化行熵均值（逐行除以 ``log C``，只统计
            有质量的词；``C<=1`` 时为 0）。接近 1 表示定位退化，接近 0 表示压到
            单一胞元。

    该统计只描述给定计划，不证明对应语义正确；``cosine`` 高也可能来自两侧都
    退化到同一平坦分布，故 §2.2.116 要求同时报 null 与熵。
    """
    t = torch.as_tensor(plan_t).double()
    s = torch.as_tensor(plan_s).double()
    if t.dim() != 3 or s.dim() != 3:
        raise ValueError(f"need [N,W,C] plans, got {tuple(t.shape)} and {tuple(s.shape)}")
    if t.shape != s.shape:
        raise ValueError(f"plan shapes differ: {tuple(t.shape)} vs {tuple(s.shape)}")
    n, w, c = int(t.size(0)), int(t.size(1)), int(t.size(2))
    if conf_mask is None:
        conf = torch.ones(n, w, dtype=torch.bool)
    else:
        conf = torch.as_tensor(conf_mask).bool()
        if conf.shape != (n, w):
            raise ValueError(f"conf_mask {tuple(conf.shape)} != {(n, w)}")

    cosine = torch.zeros(n, dtype=torch.float64)
    top1 = torch.full((n,), float("nan"), dtype=torch.float64)
    entropy = torch.zeros(n, dtype=torch.float64)
    for i in range(n):
        ti = t[i]
        si = s[i]
        den = ti.norm() * si.norm()
        cosine[i] = (ti * si).sum() / den.clamp_min(_TINY)
        total_t = ti.sum(dim=1)
        total_s = si.sum(dim=1)
        valid = conf[i] & (total_t > _TINY) & (total_s > _TINY)
        if bool(valid.any()):
            agree = ti[valid].argmax(dim=1) == si[valid].argmax(dim=1)
            top1[i] = agree.double().mean()
        entropy[i] = _normalized_row_entropy(si)
    return {"cosine": cosine, "top1_agree": top1, "row_entropy": entropy}


def _normalized_row_entropy(plan):
    """``[W,C]`` 计划的归一化行熵均值（只统计有质量的词）。"""
    total = plan.sum(dim=1)
    keep = total > _TINY
    if not bool(keep.any()):
        return 0.0
    c = int(plan.size(1))
    if c <= 1:
        return 0.0
    p = plan[keep] / total[keep].unsqueeze(1)
    logp = p.clamp_min(_TINY).log()
    h = -(p * logp).sum(dim=1)
    return float(h.mean() / math.log(c))


def cell_centers(coarse):
    """``[coarse*coarse, 2]`` 胞元中心，``(x, y)`` 归一化到 ``[0,1]``。

    编号与 ``grid_index`` 一致（行优先 ``row*coarse + col``），``x`` 对应列、
    ``y`` 对应行。中心取 ``(k+0.5)/coarse``，用于把框判据落到离散胞元上。
    """
    c = int(coarse)
    if c < 1:
        raise ValueError("coarse must be >= 1")
    axis = (torch.arange(c).double() + 0.5) / c
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


def box_mass(plan, cell_xy, box, eps=1e-9):
    """每个词落在归一化框内的质量**占比** ``[W]``。

    ``plan`` 为 ``[W,C]``；``cell_xy`` 为 ``[C,2]`` 的 ``(x,y)``；``box`` 为
    ``[x0,y0,x1,y1]``（归一化坐标，``x1<x0`` 时自动交换）。分母是该词的**总
    质量**（含框外），空行返回 0。判据是"胞元中心是否在框内"，因此对离散胞元
    是 0/1 型，不会给出面积加权的连续值——框尺寸接近胞元尺寸时，随机框也可能
    整格命中，null 分位数必须同尺寸抽样后再读。
    """
    p = torch.as_tensor(plan).double()
    if p.dim() != 2:
        raise ValueError(f"plan must be [W,C], got {tuple(p.shape)}")
    xy = torch.as_tensor(cell_xy).double()
    if xy.dim() != 2 or xy.size(1) != 2:
        raise ValueError(f"cell_xy must be [C,2], got {tuple(xy.shape)}")
    if xy.size(0) != p.size(1):
        raise ValueError(f"cell_xy {xy.size(0)} != plan columns {p.size(1)}")
    vals = [float(v) for v in box]
    if len(vals) != 4:
        raise ValueError(f"box must be [x0,y0,x1,y1], got {vals}")
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    inside = ((xy[:, 0] >= x0) & (xy[:, 0] <= x1)
              & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
    if bool(inside.any()):
        mass = p[:, inside].sum(dim=1)
    else:
        mass = torch.zeros(p.size(0), dtype=p.dtype)
    total = p.sum(dim=1)
    return mass / total.clamp_min(float(eps))


def select_tokens(tokens, mask=None, dtype=torch.float64):
    """``[P,d]`` + ``[P]`` bool（可省略）→ 保留有效行的 ``[n,d]``。

    默认升 float64 便于逐样本数值计算；批量场景（如 L0 要把整批样本留在内存里）
    传 ``dtype=None`` 保留原 dtype，各特征函数会在单个样本内部再升精度，避免把
    整个 ``[N,P,d]`` 复制成 float64。
    """
    t = torch.as_tensor(tokens)
    if dtype is not None:
        t = t.to(dtype)
    if t.dim() != 2:
        raise ValueError(f"tokens must be [n,d], got {tuple(t.shape)}")
    if mask is None:
        return t
    m = torch.as_tensor(mask).bool().reshape(-1)
    if m.numel() != t.size(0):
        raise ValueError(f"mask length {m.numel()} != tokens {t.size(0)}")
    return t[m]


def token_plan(image_tokens, text_tokens, patch_cell, n_cells, word_ids=None, *,
               n_words=None, eps=0.05, tau=0.5, iters=60):
    """单样本软对应计划：``1-cos`` → 非平衡 Sinkhorn → 聚合到胞元（可选到词）。

    参数:
        image_tokens: ``[P,d]``（已按 mask 筛过的图像 patch）。
        text_tokens: ``[L,d]``（已按 mask 筛过的文本 token，同帧同维）。
        patch_cell: ``[P]`` long，每个**被提供** patch 的胞元编号
            （通常为 ``grid_index(grid_hw, coarse)[image_mask]``）。
        n_cells: 胞元数 ``C = coarse*coarse``。
        word_ids: ``[L]`` long 或 ``None``；``None`` 时按 marginal 口径把文本轴
            直接求和成 ``[1,C]``（弱口径，不得据此报 token 级对应）。
        n_words: 词轴宽度 ``W``；缺省取 ``max(word_ids)+1``。
        eps / tau / iters: 透传 ``log_sinkhorn_unbalanced``。

    返回 dict:
        ``plan``: ``[W,C]``（marginal 时 ``[1,C]``）。
        ``dustbin``: ``[W]``（marginal 时 ``[1]``），逐词弃配质量。
        ``plan_tokens``: ``[L,P]`` 原始 token 计划。
        ``dustbin_tokens``: ``[L]`` 原始逐 token 弃配质量。
        ``n_cells`` / ``n_words`` / ``n_patches`` / ``n_text``: 规模记录。
    """
    it = torch.as_tensor(image_tokens).double()
    tt = torch.as_tensor(text_tokens).double()
    if it.dim() != 2 or tt.dim() != 2:
        raise ValueError(
            f"need [P,d] and [L,d], got {tuple(it.shape)} and {tuple(tt.shape)}")
    cell = torch.as_tensor(patch_cell).long().reshape(-1)
    if cell.numel() != it.size(0):
        raise ValueError(f"patch_cell {cell.numel()} != patches {it.size(0)}")
    c = int(n_cells)

    cost = cosine_cost(tt, it)
    plan, dust = log_sinkhorn_unbalanced(cost, eps=eps, tau=tau, iters=iters)
    plan_cells = aggregate_to_cells(plan, cell, c)

    if word_ids is None:
        plan_w = plan_cells.sum(dim=0, keepdim=True)
        dust_w = dust.sum().reshape(1)
        width = 1
    else:
        ids = torch.as_tensor(word_ids).long().reshape(-1)
        width = int(n_words) if n_words is not None else int(ids.max()) + 1
        width = max(1, width)
        plan_w = aggregate_to_words(plan_cells, ids, width)
        dust_w = aggregate_to_words(dust.unsqueeze(1), ids, width).reshape(-1)

    return {
        "plan": plan_w,
        "dustbin": dust_w,
        "plan_tokens": plan,
        "dustbin_tokens": dust,
        "n_cells": c,
        "n_words": width,
        "n_patches": int(it.size(0)),
        "n_text": int(tt.size(0)),
    }


def anchor_points(samples, n_anchors, seed=123):
    """从池化 token 云里固定抽锚点（无放回、确定性），返回 ``[A,d]`` 浮点。

    ``samples`` 是逐样本 ``[n_i,d]`` 列表；抽样在全局 token 序号上做，不拼接
    整个 ``[N,P,d]``，避免大 blob 的显存/内存峰值。锚点只用坐标，不看任何标签。
    """
    counts = [int(s.size(0)) for s in samples]
    total = sum(counts)
    if total < 1:
        raise ValueError("no tokens to sample anchors from")
    k = max(1, min(int(n_anchors), total))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    pick = torch.randperm(total, generator=gen)[:k].sort().values
    offsets = torch.tensor(counts, dtype=torch.long).cumsum(0) - \
        torch.tensor(counts, dtype=torch.long)
    out = []
    for g in pick.tolist():
        si = int(torch.searchsorted(offsets, torch.tensor(g), right=True)) - 1
        local = g - int(offsets[si])
        out.append(torch.as_tensor(samples[si][local]).double())
    return torch.stack(out)


def median_bandwidth(anchors):
    """锚点两两欧氏距离的中位数（不含对角），作为 RBF 带宽。"""
    a = torch.as_tensor(anchors).double()
    if a.dim() != 2:
        raise ValueError(f"anchors must be [A,d], got {tuple(a.shape)}")
    n = int(a.size(0))
    if n < 2:
        return 1.0
    guard_matrix(n, n, 8, "median_bandwidth 的 [A,A] float64 距离矩阵")
    d = torch.cdist(a, a)
    off = d[~torch.eye(n, dtype=torch.bool)]
    val = float(off.median())
    return val if val > _TINY else 1.0


def set_kernel_features(samples, anchors, bandwidth):
    """样本级 RBF 核均值嵌入：每个样本一个 ``[A]`` 向量。

    第 ``i`` 个样本的第 ``k`` 维是 ``mean_j exp(-||x_j - a_k||^2 / (2*sigma^2))``，
    ``sigma`` 为 ``bandwidth``。它只描述 token 集合的**分布**，不含对应关系，
    因此是全套口径的 L0 下限检查（§2.2.116 L0）。
    """
    a = torch.as_tensor(anchors).double()
    sigma = max(float(bandwidth), 1e-6)
    inv = 1.0 / (2.0 * sigma * sigma)
    feats = []
    for s in samples:
        x = torch.as_tensor(s).double()
        d2 = torch.cdist(x, a).square()
        feats.append(torch.exp(-d2 * inv).mean(dim=0))
    return torch.stack(feats)


def mean_pool_features(samples):
    """样本级 mean-pool 基线：每个样本一个 ``[d]`` 向量。"""
    return torch.stack([torch.as_tensor(s).double().mean(dim=0) for s in samples])


def load_token_blob(path, *, image_key="image_tokens", text_key="text_tokens",
                    image_mask_key="image_mask", text_mask_key="text_mask",
                    word_ids_key=None):
    """读一个 token blob（dict）并做形状/掩码规范化（只读，不加载 ckpt）。

    返回 dict:
        ``image`` ``[N,P,d]``、``text`` ``[N,L,d]``（保留原 dtype，逐样本取用时
        再升 float64）；``image_mask`` ``[N,P]``、``text_mask`` ``[N,L]`` bool；
        ``word_ids`` ``[N,L]`` long 或 ``None``。

    边界：缺 ``*_mask`` 键时按全 True；缺 ``word_ids_key``（或显式给 ``None``）
    时 ``word_ids=None``，下游自动降级到 marginal 口径。``d`` 在两侧不要求相等
    （同一侧的图像与文本必须同帧，由调用方校验）。
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError(f"{path} 不是 dict blob（得到 {type(blob).__name__}）")
    for k in (image_key, text_key):
        if k not in blob:
            raise ValueError(f"{path} 缺少键 {k}；可用键={sorted(blob.keys())}")

    def _side(key):
        t = torch.as_tensor(blob[key])
        if t.dim() != 3:
            raise ValueError(f"{key} 需要 [N,T,d]，得到 {tuple(t.shape)}")
        return t

    image = _side(image_key)
    text = _side(text_key)
    if image.size(0) != text.size(0):
        raise ValueError(f"样本数不配对：{image_key}={image.size(0)} "
                         f"{text_key}={text.size(0)}")

    def _mask(key, ref):
        if blob.get(key) is None:
            return torch.ones(ref.size(0), ref.size(1), dtype=torch.bool)
        m = torch.as_tensor(blob[key]).bool()
        if m.shape != (ref.size(0), ref.size(1)):
            raise ValueError(f"{key} 需要 {tuple(ref.shape[:2])}，得到 {tuple(m.shape)}")
        return m

    word_ids = None
    if word_ids_key is not None and blob.get(word_ids_key) is not None:
        word_ids = torch.as_tensor(blob[word_ids_key]).long()
        if word_ids.shape != (text.size(0), text.size(1)):
            raise ValueError(
                f"{word_ids_key} 需要 {tuple(text.shape[:2])}，得到 {tuple(word_ids.shape)}")
    return {
        "image": image,
        "text": text,
        "image_mask": _mask(image_mask_key, image),
        "text_mask": _mask(text_mask_key, text),
        "word_ids": word_ids,
    }
