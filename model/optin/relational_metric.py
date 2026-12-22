"""§2.2.159 关系度量蒸馏：用冻结教师的**相对几何**给 pooled Z 装度量。

**要解决的问题。** pooled Z 的 raw 余弦跨模态检索在 chance，而冻结教师（SigLIP2）用同一个
余弦是 .83；但内容并不缺（§2.2.158：final 保住教师 pooler 的 51%，把两侧分别映到教师空间
后 n=400 就有 .465/.338）。缺的是**一个共同度量**。现有点积式蒸馏
（`native_pool_distill` / `shared_subspace_distill`）用一个可训练或闭式适配器把 pooled Z 映到
教师空间再取余弦：适配器可以吸收坐标失配，于是**对 Z 本身的压力很轻**（实测余弦已 .82 而
检索不动）。本模块改为匹配**成对相似度矩阵**：

    L_rel = mean_{i∈当前行, j≠i} ( <z_i,z_j>/(|z_i||z_j|) - <t_i,t_j>/(|t_i||t_j|) )^2

**性质（math/dev.md §2.2.159，Lean `RelationDistill` R1–R4 已过）**
- R1：`L_rel ≥ 0`，且 `L_rel = 0 ⟺ 两侧 Gram 相等`；
- R2：固定教师 Gram，最小点唯一是 `G_z = G_t`；
- R3：塌缩解（所有 pooled 行相同 ⇒ `G_z ≡ 1`）的损失为 `(1-g_t)²/2`，只要教师行不全同
  就**严格为正** ⇒ **塌缩永远不是最优解**（对齐与反塌缩是同一项）；
- R4：`n ≥ 3` 时关系数 `n(n-1) ≥ 2n`（每对样本摊到 ≥1 条关系约束）。

**实现边界。** 只用单位范数 Gram（`center=0`，与 Lean 的 R1–R3 前提一致）；去均值的变体
（`center=1`）会离开该前提，仅作诊断开关。退化行（范数低于 `row_norm_eps`，含全零行）整体
剔除：`normalize` 在 0 附近的导数 ~1/eps，且"全零行的 Gram"与"塌缩成单位向量"不是同一件事。
FIFO 保存 detach 的配对 `(z, t)`，梯度只经**当前 microbatch 的 z** 回传（B=1 可行，不依赖
batch 统计）。关闭时（weight=0）不建模块、不加 buffer、逐流旧路径。

**⚠ 一条必须记住的边界（实测）。** R3 只保证"塌缩解的**损失更高**"，**不**保证从精确塌缩点
能逃出去：余弦 Gram 对单行的导数 `∂g_ij/∂z_i ∝ (ẑ_j − g_ij ẑ_i)` 在所有行**完全相同**时恒为
零，故该点的梯度为零（实测 eps=0 时 `|grad|=1.1e-7`，eps=1e-4/1e-3/1e-2 时为
4.6e-5/2.4e-3/1.8e-2，随偏离量线性增长）。因此本项**必须**与显式方差/均匀性项（如
`escape_loss`、`token_spectral`）并用，不能单靠它反塌缩。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RelationalMetricMemory(nn.Module):
    """FIFO 记忆 + 教师 Gram 匹配损失（§2.2.159）。"""

    def __init__(self, dim: int, teacher_dim: int, capacity: int = 256,
                 min_rows: int = 32, image_weight: float = 1.0,
                 text_weight: float = 1.0, center: int = 0,
                 row_norm_eps: float = 1e-3, joint: int = 0,
                 paired_weight: float = 0.0) -> None:
        super().__init__()
        if dim <= 0 or teacher_dim <= 0:
            raise ValueError("dim/teacher_dim 必须为正")
        self.dim = int(dim)
        self.teacher_dim = int(teacher_dim)
        self.capacity = max(2, int(capacity))
        self.min_rows = max(2, int(min_rows))
        self.image_weight = float(image_weight)
        self.text_weight = float(text_weight)
        self.center = int(center)
        # §2.2.164：联合 Gram 把两侧行拼成一个集合，跨模态块因此进入目标函数。
        self.joint = int(joint)
        # §2.2.167：跨模态块对角（配对）项的平方残差权重。0 = 均匀平均（现行）；
        # n-1 = 让配对项与非配对项的总权重相等（n=1024 时约 1023）。
        self.paired_weight = float(paired_weight)
        # 退化行阈值：低于它的行整体剔除（normalize 在 0 附近导数 ~1/eps）。
        self.row_norm_eps = float(row_norm_eps)
        for name in ("z_img", "z_txt"):
            self.register_buffer(name, torch.zeros(self.capacity, self.dim))
        for name in ("t_img", "t_txt"):
            self.register_buffer(name, torch.zeros(self.capacity, self.teacher_dim))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("filled", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def observe(self, z_img: torch.Tensor, t_img: torch.Tensor,
                z_txt: torch.Tensor, t_txt: torch.Tensor,
                active: torch.Tensor | None = None) -> None:
        """把配对行写入 FIFO（detach、fp32）。`active` 为逐行有效掩码。"""
        if active is not None:
            keep = active.detach().bool()
            z_img, t_img = z_img[keep], t_img[keep]
            z_txt, t_txt = t_txt[keep], t_txt[keep]
        n = int(z_img.size(0))
        if n <= 0:
            return
        if n > self.capacity:                      # 超长 microbatch 只保留最后 capacity 行
            z_img, t_img = z_img[-self.capacity:], t_img[-self.capacity:]
            z_txt, t_txt = z_txt[-self.capacity:], t_txt[-self.capacity:]
            n = self.capacity
        idx = (self.ptr + torch.arange(n, device=self.ptr.device)) % self.capacity
        self.z_img[idx] = z_img.detach().float()
        self.t_img[idx] = t_img.detach().float()
        self.z_txt[idx] = z_txt.detach().float()
        self.t_txt[idx] = t_txt.detach().float()
        self.ptr.fill_((self.ptr + n) % self.capacity)
        self.filled.fill_(min(self.capacity, int(self.filled.item()) + n))

    def _gram(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """单位范数 Gram；center=1 时先各自去配对均值（离开 Lean 前提，仅诊断）。"""
        a = a.float()
        b = b.float()
        if self.center:
            a = a - a.mean(dim=0, keepdim=True)
            b = b - b.mean(dim=0, keepdim=True)
        return F.normalize(a, dim=1, eps=1e-6) @ F.normalize(b, dim=1, eps=1e-6).t()

    def _one(self, z_cur: torch.Tensor, t_cur: torch.Tensor,
             z_buf: torch.Tensor, t_buf: torch.Tensor) -> tuple[torch.Tensor, dict]:
        k = int(z_cur.size(0))
        m = int(self.filled.item())
        z_all = torch.cat([z_cur.float(), z_buf[:m].to(z_cur.device)], dim=0)
        t_all = torch.cat([t_cur.detach().float(), t_buf[:m].to(t_cur.device)], dim=0)
        # 退化行剔除：normalize 在 0 附近的导数 ~1/eps，会把梯度放大到不可用；同时
        # 全零行的 Gram 与"塌缩成单位向量"不是同一件事（R3 的前提是**非零**同向）。
        # 因此两侧范数都低于阈值（或非有限）的行整体不参与，专项日志记剔除比例。
        zn = z_all.norm(dim=1)
        tn = t_all.norm(dim=1)
        keep = (zn > self.row_norm_eps) & (tn > self.row_norm_eps)
        keep = keep & torch.isfinite(zn) & torch.isfinite(tn)
        n_keep = int(keep.sum().item())
        if n_keep < 2:
            zero = z_cur.sum() * 0.0
            return zero, {"rows": n_keep, "loss": 0.0, "collapse_penalty": 0.0,
                          "dropped": int(z_all.size(0) - n_keep)}
        idx = keep.nonzero(as_tuple=False).flatten()
        k_cur = int((idx < k).sum().item())          # 当前行在前，故保留部分仍连续
        if k_cur <= 0:
            zero = z_cur.sum() * 0.0
            return zero, {"rows": n_keep, "loss": 0.0, "collapse_penalty": 0.0,
                          "dropped": int(z_all.size(0) - n_keep)}
        z_sel, t_sel = z_all[idx], t_all[idx]
        gz = self._gram(z_sel, z_sel)[:k_cur]        # 只用当前行做 query
        gt = self._gram(t_sel, t_sel)[:k_cur]
        diff = (gz - gt) ** 2
        rows = torch.arange(k_cur, device=diff.device)
        diff[rows, rows] = 0.0                       # 对角两边都是 1，贡献恒 0
        denom = max(1, n_keep - 1)
        loss = diff.sum() / (k_cur * denom)
        # 诊断：若把 z 全塌缩成同一非零行，损失会是 (1-g_t)² 的非对角均值（R3）
        off = (1.0 - gt.detach()) ** 2
        off[rows, rows] = 0.0
        collapse = off.sum() / (k_cur * denom)
        return loss, {"rows": n_keep, "loss": float(loss.detach()),
                      "collapse_penalty": float(collapse),
                      "dropped": int(z_all.size(0) - n_keep)}

    def _stack(self, z_cur: torch.Tensor, t_cur: torch.Tensor,
               z_buf: torch.Tensor, t_buf: torch.Tensor,
               m: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """当前行 + FIFO 行拼成一个集合；返回 (z, t, keep) 与剔除计数。

        `keep` 只在这一侧内判退化行。联合模式必须再把两侧的 keep **求交**（见 `_joint`），
        否则逐侧独立剔除会让两侧第 k 行不再对应同一个样本，跨模态块的对角线就失去"配对"语义。
        """
        dev = z_cur.device
        z_all = torch.cat([z_cur.float(), z_buf[:m].to(dev)], dim=0)
        t_all = torch.cat([t_cur.detach().float(), t_buf[:m].to(dev)], dim=0)
        zn = z_all.norm(dim=1)
        tn = t_all.norm(dim=1)
        keep = (zn > self.row_norm_eps) & (tn > self.row_norm_eps)
        keep = keep & torch.isfinite(zn) & torch.isfinite(tn)
        return z_all, t_all, keep

    def _within(self, z: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """单侧 within 块：去对角的 Gram 均方误差（与 `_one` 同口径）。"""
        n = int(z.size(0))
        if n < 3:
            zero = z.sum() * 0.0
            return zero, {"rows": n, "loss": 0.0, "collapse_penalty": 0.0}
        gz = self._gram(z, z)
        gt = self._gram(t, t)
        off = ~torch.eye(n, dtype=torch.bool, device=z.device)
        diff = (gz - gt) ** 2
        loss = diff[off].mean()
        collapse = ((1.0 - gt.detach()) ** 2)[off].mean()
        return loss, {"rows": n, "loss": float(loss.detach()),
                      "collapse_penalty": float(collapse)}

    def _cross(self, z_i: torch.Tensor, t_i: torch.Tensor,
               z_t: torch.Tensor, t_t: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """跨模态块：全部配对（含配对行）的 Gram 均方误差。"""
        if z_i.size(0) < 1 or z_t.size(0) < 1:
            zero = z_i.sum() * 0.0 + z_t.sum() * 0.0
            return zero, {"rows": 0, "loss": 0.0, "collapse_penalty": 0.0}
        gz = self._gram(z_i, z_t)
        gt = self._gram(t_i, t_t)
        diff = (gz - gt) ** 2
        if self.paired_weight > 0.0:
            # §2.2.167：只放大**对角**（同一配对的图-文余弦）的平方残差，
            # 不改非配对项；权重归一化到总权重，避免整体尺度漂移。
            w = torch.ones_like(diff)
            k = min(int(gz.size(0)), int(gz.size(1)))
            idx = torch.arange(k, device=diff.device)
            w[idx, idx] = self.paired_weight
            loss = (diff * w).sum() / w.sum()
        else:
            loss = diff.mean()
        collapse = ((1.0 - gt.detach()) ** 2).mean()
        return loss, {"rows": int(z_i.size(0) + z_t.size(0)),
                      "loss": float(loss.detach()),
                      "collapse_penalty": float(collapse),
                      "paired_mean": float(gz.diagonal().detach().mean()),
                      "teacher_paired_mean": float(gt.diagonal().detach().mean())}

    def _joint(self, z_img: torch.Tensor, t_img: torch.Tensor,
               z_txt: torch.Tensor, t_txt: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """§2.2.164 联合 Gram：三块（within-img / within-txt / cross）各自取均值再平均。

        为什么要分块平均而不是把 2n×2n 全体元素一起平均：跨块的教师余弦本身很小
        （约 0.17），全体平均会把跨块残差稀释到 1e-3 量级（实测独立等距的
        联合损失只有 0.0019），梯度量级不足以推动。分块平均让"跨模态是否对齐"与
        "单侧几何是否正确"同权。
        """
        m = int(self.filled.item())
        z_i, t_i, keep_i = self._stack(z_img, t_img, self.z_img, self.t_img, m)
        z_t, t_t, keep_t = self._stack(z_txt, t_txt, self.z_txt, self.t_txt, m)
        # §2.2.164：两侧行按"同一个配对"对齐（当前行在前、FIFO 在后，索引一致）。
        # 逐侧独立剔除会错位配对 ⇒ 这里用**共同**掩码：任一侧退化就整对剔除。
        keep = keep_i & keep_t
        drop_i = int((~keep_i).sum().item())
        drop_t = int((~keep_t).sum().item())
        z_i, t_i, z_t, t_t = z_i[keep], t_i[keep], z_t[keep], t_t[keep]
        li, sub_i = self._within(z_i, t_i)
        lt, sub_t = self._within(z_t, t_t)
        lc, sub_c = self._cross(z_i, t_i, z_t, t_t)
        wi, wt = self.image_weight, self.text_weight
        denom = max(1e-6, wi + wt + 1.0)
        total = (li * wi + lt * wt + lc) / denom
        sub_i["dropped"] = drop_i
        sub_t["dropped"] = drop_t
        return total, {"image": sub_i, "text": sub_t, "cross": sub_c,
                       "valid": True, "rows": m, "joint": True}

    def loss(self, z_img: torch.Tensor, t_img: torch.Tensor,
             z_txt: torch.Tensor, t_txt: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """返回 (加权损失, 诊断)。行数不足 `min_rows` 时返回连接零（不污染日志）。"""
        info: dict = {"valid": False, "rows": int(self.filled.item())}
        if int(self.filled.item()) < self.min_rows:
            zero = z_img.sum() * 0.0 + z_txt.sum() * 0.0
            return zero, info
        if self.joint:
            total, sub = self._joint(z_img, t_img, z_txt, t_txt)
            info.update(sub)
            return total, info
        total = None
        for mod, w, zc, tc, zb, tb in (
                ("image", self.image_weight, z_img, t_img, self.z_img, self.t_img),
                ("text", self.text_weight, z_txt, t_txt, self.z_txt, self.t_txt)):
            if w <= 0.0:
                continue
            term, sub = self._one(zc, tc, zb, tb)
            info[mod] = sub
            total = term * w if total is None else total + term * w
        if total is None:
            total = z_img.sum() * 0.0 + z_txt.sum() * 0.0
        info["valid"] = True
        return total, info

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, teacher_dim={self.teacher_dim}, "
                f"capacity={self.capacity}, min_rows={self.min_rows}, "
                f"center={self.center}, joint={self.joint}, "
                f"paired_weight={self.paired_weight}, "
                f"rows={int(self.filled.item())}")
