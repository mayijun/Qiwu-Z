"""DEV §2.2.140.1：Z-only 图文匹配判别头（ITM）。

**要解决的问题**：C225/C226/C260 显示换图后文本 CE 只变 +2e-4 nat、CI 跨 0，而
C350–C353 把监督换成稠密教师读出后 decoder 才开始用源（val .120→.219）。⇒ 瓶颈
不是 decoder 不能用源，是**稀疏生成 CE 不要求它用**。本模块给出一个直接问
「这张图配不配这句话」的目标。

**定义**（与 `math/dev.md` §2.2.140.1 逐项一致）：

    h_ij = Reader(Z_I^(i), Q(Z_T^(j))),   s_ij = wᵀ φ(h_ij),
    L_ITM = (1/K) Σ_j BCE(σ(s_ij / τ), 1[j = i]).

候选集在**样本行**上构造：第 0 个候选是当前行自己的文本（正例），其余来自
运行池里**其他训练行**的文本。Flickr30k 训练流每行一图、`image.path` 全唯一
（C227 已核实 29000 行），因此池内其他行天然是不同图，不需要额外的 scene id。

**为什么是逐对 BCE 而不是余弦/margin**（Lean `PairedCrossMoment`）：

* `crossEntropy_ge_self`：加权交叉熵不低于标签分布自身的熵 ⇒ 常数预测器无法把
  平衡 K 候选 BCE 压到 0；下界 `ln K − ((K−1)/K)·ln(K−1)` **不含任何 Z 变量**，
  所以任何低于下界的损失都必然使用了样本特异信息。余弦/回归目标没有这个性质
  （常数解可以任意好）。
* `negLogistic_strictAnti`：正样本 logistic 损失在 logit=0 处等于 `ln 2` 且严格
  单调下降 ⇒ 两支各自斜率 ∓1/2，零初始化处梯度非零。
* `twoSidedSoftplus_even`：对称 margin 的 gap 响应是偶函数 ⇒ gap=0 处一阶信号为
  零，最速下降方向变成「把源压成常量」。这正是 C325/C332/C337 族的失败来源。

**B=1 语义**：每一行只对自己的正例产生正确梯度，负例来自**其他行**，所以
`microbatch B=1` 完全有定义；不需要 batch 内负例、也不需要 InfoNCE 的全局
归一化。`g=1` 且池为空时无负例，损失**显式旁路**（连接零、`valid=False`），
不伪装成 0 损失。

**池是运行状态，不入 checkpoint**：`observe` 在每次前向后把当前行 detach 入池，
`max_age_microbatches` 控制最多回溯多少个 microbatch（默认 16；`g=4` 时约 4 个
optimizer step）。这与 C323 的跨 step InfoNCE 队列不同：那里的正例是队列里的旧
样本、混帧会把类内方差压 3×；这里正例恒为**当前行**，旧行只当简单负例。

**Z-only 边界**：`reader` 必须是共同 Z 上的 cross-attention（`txt_from_img`），
不接受 Z 前 hidden、词/patch 嵌入或编码器 K/V cache。本模块只做池化、打分与
候选构造，不新增任何非 Z 输入。
"""

from __future__ import annotations

import collections
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def balanced_bce_floor(k: int) -> float:
    r"""平衡 `K` 候选逐对 BCE 的常数解下界 \(\ln K-\frac{K-1}{K}\ln(K-1)\)。

    与 Lean `crossEntropy_ge_self` 同口径：`K=2` 时为 `ln 2`。该值不含任何表示
    变量，因此是「是否用了样本特异信息」的判据，不是可优化的目标。
    """
    kk = float(int(k))
    if kk < 2.0:
        return 0.0
    return math.log(kk) - ((kk - 1.0) / kk) * math.log(kk - 1.0)


def _masked_mean(x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""逐行 masked mean：`x [N,L,d]`、`valid [N,L]` → `([N,d], [N] bool)`。

    全无效的行输出零向量并标记 `False`，由调用方跳过，不参与损失。
    """
    mask = valid.to(device=x.device, dtype=x.dtype)
    denom = mask.sum(dim=1)
    has = denom > 0
    pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / denom.clamp_min(1.0).unsqueeze(-1)
    return pooled, has


class ITMHead(nn.Module):
    r"""在共同 Z 的 reader 输出上做图文匹配二分类（§2.2.140.1）。

    参数只有两个：`LayerNorm(d)` 与线性打分 `w ∈ R^d`。reader 复用主模型的
    `txt_from_img`，不另外复制一套 K/V 通路。
    """

    def __init__(self, dim: int, temperature: float = 1.0, pool_rows: int = 16,
                 max_age_microbatches: int = 16):
        super().__init__()
        if int(dim) <= 0:
            raise ValueError("itm dim 必须为正")
        if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError("itm temperature 必须为正有限数")
        if int(pool_rows) < 0:
            raise ValueError("itm pool_rows 必须 >=0")
        if int(max_age_microbatches) < 0:
            raise ValueError("itm max_age_microbatches 必须 >=0")
        self.dim = int(dim)
        self.temperature = float(temperature)
        self.pool_rows = int(pool_rows)
        self.max_age_microbatches = int(max_age_microbatches)
        self.norm = nn.LayerNorm(self.dim)
        self.score = nn.Linear(self.dim, 1)
        # 运行池：普通 deque（**不是 buffer**），因此不进 state_dict、resume 从空开始。
        # 每项 = (img_z, img_valid, txt_z, txt_valid, tick)。
        self._pool = collections.deque(maxlen=max(self.pool_rows, 0))
        self._tick = 0

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, temperature={self.temperature}, "
                f"pool_rows={self.pool_rows}, "
                f"max_age_microbatches={self.max_age_microbatches}")

    @property
    def pool_size(self) -> int:
        return len(self._pool)

    @torch.no_grad()
    def clear(self) -> None:
        """清空运行池（`g=1` 或 ablation 用；默认不调用）。"""
        self._pool.clear()

    @torch.no_grad()
    def observe(self, img_z: torch.Tensor, img_valid: torch.Tensor,
                txt_z: torch.Tensor, txt_valid: torch.Tensor) -> int:
        """把当前 microbatch 的行 detach 入池；返回写入行数。

        只有两侧都非空的行走廊进入池——空行池化为零向量，会把负例分布拉偏。
        """
        if self.pool_rows <= 0:
            self._tick += 1
            return 0
        img = img_z.detach().float()
        txt = txt_z.detach().float()
        iv = img_valid.detach().bool()
        tv = txt_valid.detach().bool()
        keep = iv.any(dim=1) & tv.any(dim=1)
        sel = keep.nonzero(as_tuple=False).squeeze(-1)
        # 逐行入池：deque 的 maxlen 因此按**行**裁剪，`pool_size` 直接是行数。
        for idx in sel.tolist():
            self._pool.append((img[idx], iv[idx], txt[idx], tv[idx], self._tick))
        self._tick += 1
        return int(sel.numel())

    def _candidates(self):
        """按 age 过滤后返回池中的 `(txt_z, txt_valid)`；无可用候选时返回 None。"""
        if self.max_age_microbatches > 0:
            oldest = self._tick - self.max_age_microbatches + 1
            rows = [r for r in self._pool if r[4] >= oldest]
        else:
            rows = list(self._pool)
        if not rows:
            return None
        txt = torch.stack([r[2] for r in rows], dim=0)
        valid = torch.stack([r[3] for r in rows], dim=0)
        return txt, valid

    def forward(self, reader, img_z: torch.Tensor, img_valid: torch.Tensor,
                txt_z: torch.Tensor, txt_valid: torch.Tensor) -> tuple[torch.Tensor, dict]:
        r"""返回 `(loss, info)`；无负例或无有效行时 `loss` 是**连接零**且 `valid=False`。

        `loss` 在每个有效行上对 `K = B + n_pool` 个候选做逐对 BCE 后取行平均；
        正例是同一 batch 行自己的文本（索引 `b`）。`info["floor"]` 是该 `K` 的
        常数解下界（§2.2.140.1 D1）。

        **调用顺序**：必须先 `forward` 再 `observe`。否则当前行既在正例位、又在
        池里当负例，标签自相矛盾。
        """
        parts_txt = [txt_z]
        parts_valid = [txt_valid]
        pool = self._candidates()
        if pool is not None:
            parts_txt.append(pool[0].to(txt_z.device))
            parts_valid.append(pool[1].to(txt_valid.device))
        cand_txt = torch.cat(parts_txt, dim=0)
        cand_valid = torch.cat(parts_valid, dim=0)
        k = int(cand_txt.size(0))
        if k < 2:
            zero = img_z.sum() * 0.0 + txt_z.sum() * 0.0
            return zero, {"valid": False, "k": k, "floor": 0.0, "rows": 0,
                          "pool": self.pool_size, "acc": None,
                          "logit_own": None, "logit_other": None,
                          "pos_frac": None}
        losses = []
        accs = []
        own_logits = []
        other_logits = []
        pos_frac = []
        rows = 0
        for b in range(int(img_z.size(0))):
            src = img_z[b]
            src_valid = img_valid[b]
            if not bool(src_valid.any()):
                continue
            if not bool(cand_valid[b].any()):
                continue  # 本行文本无效 ⇒ 该图像没有正例候选
            # **位置随机化**：正例若恒在索引 0，模型只需学一个 bias 就能把损失
            # 压到 0，与内容无关。因此每行独立置换候选顺序，并记录正例位置比例。
            perm = torch.randperm(k, device=cand_txt.device)
            perm_txt = cand_txt[perm]
            perm_valid = cand_valid[perm]
            pos = int((perm == b).nonzero(as_tuple=False).item())
            # 一个 source（当前行图像）× K 个候选文本：batch 维放候选，
            # reader 逐 query 独立，因此与 K 次单独调用数学等价。
            src_rep = src.unsqueeze(0).expand(k, -1, -1)
            src_mask = src_valid.unsqueeze(0).expand(k, -1)
            fused = reader(perm_txt, src_rep,
                           q_valid=perm_valid, source_valid=src_mask)
            pooled, has = _masked_mean(fused.float(), perm_valid)
            if not bool(has.any()) or not bool(has[pos]):
                continue
            logits = self.score(self.norm(pooled)).squeeze(-1) / self.temperature
            # `has` 过滤掉无效候选后，正例位置要重算，不能假定仍是 `pos`。
            keep = has.nonzero(as_tuple=False).squeeze(-1)
            pos_kept = int((keep < pos).sum())
            logits = logits[keep]
            labels = torch.zeros(logits.numel(), device=logits.device)
            labels[pos_kept] = 1.0
            losses.append(F.binary_cross_entropy_with_logits(logits, labels))
            rows += 1
            with torch.no_grad():
                pred = int(logits.detach().argmax())
                accs.append(1.0 if pred == pos_kept else 0.0)
                pos_frac.append(float(pos_kept) / float(max(logits.numel() - 1, 1)))
                own_logits.append(float(logits.detach()[pos_kept]))
                rest = torch.cat([logits.detach()[:pos_kept],
                                  logits.detach()[pos_kept + 1:]])
                if rest.numel() > 0:
                    other_logits.append(float(rest.mean()))
        if rows == 0:
            zero = img_z.sum() * 0.0 + txt_z.sum() * 0.0
            return zero, {"valid": False, "k": k, "floor": balanced_bce_floor(k),
                          "rows": 0, "pool": self.pool_size, "acc": None,
                          "logit_own": None, "logit_other": None,
                          "pos_frac": None}
        loss = torch.stack(losses).mean()
        info = {"valid": True, "k": k, "floor": balanced_bce_floor(k),
                "rows": rows, "pool": self.pool_size,
                "acc": sum(accs) / len(accs) if accs else None,
                "logit_own": (sum(own_logits) / len(own_logits)) if own_logits else None,
                "logit_other": (sum(other_logits) / len(other_logits)
                                if other_logits else None),
                "pos_frac": (sum(pos_frac) / len(pos_frac)) if pos_frac else None}
        return loss, info
