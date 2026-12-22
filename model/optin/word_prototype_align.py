"""跨模态词原型对齐（WPA）：DEV §2.2.119.4(9c)，opt-in、默认不接入主训练。

要解决的问题（只读读数给出）：`cone_text`（文本词方向零拟合读图像）在
`pooled43` 上只有 .0649，而**同模态**零拟合上界是 .1698；oracle 全局正交帧只
解释其中 56%，剩下的是「两模态对同一个词方向的定义不同」。WPA 直接优化这一项。

机制（与配对锥 / 教师适配器的差别）：

- **不用逐样本配对**，只用「这条 caption 里出现过哪些词」（词存在性）；
- 两模态各维护 EMA 词原型 `P^I_w = mean{z^I : w∈caption}`（及全局运行均值），
  损失 = **以对方模态原型为分类权重**的多正例 softmax：

      L_I = -mean_{w∈caption} log softmax_w( cos(ẑ^I, û^T_w) / τ )

  原型全部 detach，梯度只到当前样本，因此没有新可训练参数。
- 必须用 **softmax（跨词竞争）**，不能用逐词 hinge：全塌缩时 softmax 损失是
  `ln C`（不是 0），而 hinge 在塌缩下仍可被满足（DEV 9 L1/L3）。但注意 `ln C` 是
  **正损失零梯度驻点**（softmax 与多正例目标总质量都为 1 ⇒ 对 query 的梯度严格为 0），
  所以本项**不能**自救：反塌缩由既有 var/escape/谱项负责，`words_collapsed_*` 只作诊断。

作用域（已实测的边界，DEV §2.2.119.4(9b)）：WPA 只能修**词子空间（秩 ≤ 词表大小
C）**。只用词存在性拟合的全局正交帧在拟合词上可达 .2131，但留出词只有 .1012
（配对 Procrustes .1884）⇒ 同词表读数可被「记住词方向」通过，验收必须用留出词。

边界（诚实）：

- 一阶梯度落在 `span{û_w : w∈全部 C 个 logits 键} + span{ẑ_b}`（**不是**只落在
  本 batch 在场词方向：未就绪/零残差以外的所有键都进入 softmax，且多正例 CE 的
  权重和不为 0，故还有一项沿样本自身方向 `ẑ_b`）。因此它保证的是「与这些方向
  正交的分量在一阶意义不受影响」，不是“只改 caption 中出现的词”；不排除多步
  累积与二阶交互（`experiments/.../scripts/smoke_wpa.py` 的 S3 数值验证这一条）；
- 冷启动首个 microbatch 没有历史原型，损失为连接输入的精确 0，只登记 bank；
  之后先用旧原型计算再更新。B=1 若先更新，当前行会被自身均值零中心化；
- 原型的 EMA 是陈旧/有噪估计，`B=1` 时每步只覆盖一个词子集；
- 不主张它能替代定帧（§2.2.119）、实例身份（§2.2.125）或 decoder 可消费性。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WordPrototypeBank(nn.Module):
    """两模态的 EMA 词原型 + 全局运行均值；buffer 随 state_dict 保存。"""

    def __init__(self, dim: int, num_words: int, momentum: float = 0.99):
        super().__init__()
        self.dim = int(dim)
        self.num_words = int(num_words)
        self.momentum = float(momentum)
        for side in ("image", "text"):
            self.register_buffer(f"proto_{side}", torch.zeros(num_words, dim))
            self.register_buffer(f"mean_{side}", torch.zeros(dim))
            self.register_buffer(f"count_{side}", torch.zeros(num_words))
        self.register_buffer("seen_steps", torch.zeros((), dtype=torch.long))
        # 活跃词掩码（留出词验收用，DEV §2.2.119.4(9b)）：False 的词既不作
        # softmax 键也不作正例。`persistent=False` 故不进 state_dict——它由配置
        # 重建，旧 ckpt 的 strict load 不受影响。
        self.register_buffer("active_words", torch.ones(num_words, dtype=torch.bool),
                             persistent=False)

    @torch.no_grad()
    def update(self, pooled: torch.Tensor, present: torch.Tensor, side: str) -> None:
        """用当前 batch 的词命中行更新一侧原型；`present` 为 [B,C] bool。

        每词动量取 `momentum ** n_w`（该词本步的命中数）：命中越多越信当前块，
        `B=1` 时 `n_w=1` 即普通 EMA。首次命中直接取块均值，避免从零慢启动。
        """
        if pooled.ndim != 2 or pooled.size(1) != self.dim:
            raise ValueError("pooled 必须是 [B,d] 且 d=bank.dim")
        L = present.to(torch.bool)
        if L.shape != (pooled.size(0), self.num_words):
            raise ValueError("present 必须是 [B,C] 且 C=bank.num_words")
        proto = getattr(self, f"proto_{side}")
        mean = getattr(self, f"mean_{side}")
        count = getattr(self, f"count_{side}")
        x = pooled.detach().to(proto.dtype)
        if int(self.seen_steps) == 0:
            mean.copy_(x.mean(0))
        else:
            mean.mul_(self.momentum).add_(x.mean(0), alpha=1.0 - self.momentum)
        n = L.sum(0)
        hit = n > 0
        if not bool(hit.any()):
            return
        sums = L.to(x.dtype).t() @ x                       # [C,d]
        block = sums[hit] / n[hit].unsqueeze(-1)           # [h,d]
        decay = self.momentum ** n[hit].clamp(min=1.0).to(proto.dtype)
        first = count[hit] <= 0
        new = torch.where(first.unsqueeze(-1), block,
                          decay.unsqueeze(-1) * proto[hit]
                          + (1.0 - decay).unsqueeze(-1) * block)
        proto[hit] = new
        count[hit] = count[hit] + n[hit]
        if side == "text":
            self.seen_steps += 1

    @torch.no_grad()
    def directions(self, side: str, min_count: float = 1.0, eps: float = 1e-8):
        """返回 `(unit [C,d], ready [C] bool, collapsed [C] bool)`。

        `ready` 只表示样本计数达标；已就绪但零残差的词仍保留在 softmax 的
        全部 C 个键中（unit=0 ⇒ logits=0），不能被当成“无原型”掩掉。否则
        所有词完全塌到共同均值时，正例会全部消失、损失静默变成 0。
        """
        proto = getattr(self, f"proto_{side}")
        mean = getattr(self, f"mean_{side}")
        count = getattr(self, f"count_{side}")
        d = proto - mean.unsqueeze(0)
        n = d.norm(dim=-1, keepdim=True)
        ready = count >= float(min_count)
        collapsed = ready & (n.squeeze(-1) <= eps)
        return d / n.clamp_min(eps), ready, collapsed


def _multi_positive_ce(z: torch.Tensor, units: torch.Tensor, mask: torch.Tensor,
                       tau: float, eps: float = 1e-8, active: torch.Tensor | None = None):
    """`z` 对 `units` 的余弦 logits + 多正例交叉熵（按正例数归一）。

    ``active``（[C] bool）非空时，非活跃词的 logits 被置为 -inf：它们既不进
    分母（softmax 键），也不进分子（正例）。这是留出词验收的实现口径——只把
    留出词从正例里删掉、仍留在 softmax 里，会**主动把它们当负例压下去**，
    使留出词读数系统性变差，不能当作泛化检验。
    """
    zn = z / z.norm(dim=-1, keepdim=True).clamp_min(eps)
    logits = (zn @ units.t()) / max(float(tau), eps)
    if active is not None:
        act = active.to(device=logits.device, dtype=torch.bool)
        if act.numel() != logits.size(-1):
            raise ValueError("active 长度必须等于词表大小")
        if not bool(act.all()):
            logits = logits.masked_fill(~act.unsqueeze(0), float("-inf"))
    logp = logits.log_softmax(-1)
    m = mask.to(logp.dtype)
    denom = m.sum()
    if float(denom) <= 0.0:
        return z.sum() * 0.0, 0.0, 0.0
    # 先按正例掩码再求和：留出词（active=False）的 logits 是 -inf，`-inf * 0 = nan`，
    # 直接逐元素乘会污染整条 loss；对有限 logits 两种写法逐位相同。
    keep = m > 0
    loss = -logp.masked_fill(~keep, 0.0).sum() / denom
    with torch.no_grad():
        # logits 是 cos/tau；日志与 S0 需要的是 cos 本身，不能把温度尺度
        # 当成余弦（tau=.1 时会放大 10 倍）。
        mean_cos = float((logits.masked_fill(~keep, 0.0).sum() / denom).detach().cpu()) \
            * float(tau)
    return loss, float(denom), mean_cos


def word_prototype_loss(pool_i, pool_t, present, bank: WordPrototypeBank,
                        tau: float = 0.1, min_count: float = 1.0,
                        eps: float = 1e-8, update: bool = True,
                        active: torch.Tensor | None = None):
    """两向多正例蒸馏损失；返回 `(loss_i, loss_t, info)`（未加权、逐侧可关）。

    原型侧全部 detach（`directions` 已在 `no_grad` 下取值），故梯度只进入
    `pool_i`/`pool_t`，没有新参数。当全部 C 个 logits 键是同一方向（包括零向量）
    时，各类 logit 相等，p 与多正例 q 的总质量都为 1，故损失为 `ln C` 且
    `dL/ds=(1/tau)(Σp u−Σq u)=0`：这是**正损失零梯度驻点**，不是“塌缩不可能/
    能够自救”的证明。若只有部分键相同而其余键方向不同，一般仍有梯度。
    """
    # 先用历史/当前已提交的原型计算，再更新 bank。B=1 时若先更新，
    # mean 与 proto 同时包含当前样本，首步查询残差会恰为 0，损失静默为 0。
    u_t, ready_t, collapsed_t = bank.directions("text", min_count, eps)
    u_i, ready_i, collapsed_i = bank.directions("image", min_count, eps)
    if active is None:
        active = getattr(bank, "active_words", None)
    mask_i = present.bool() & ready_t.unsqueeze(0)
    mask_t = present.bool() & ready_i.unsqueeze(0)
    if active is not None:
        act = active.to(device=present.device, dtype=torch.bool).unsqueeze(0)
        mask_i = mask_i & act
        mask_t = mask_t & act
    li, n_i, cos_i = _multi_positive_ce(pool_i.float() - bank.mean_image.float(),
                                        u_t.float(), mask_i, tau, eps, active=active)
    lt, n_t, cos_t = _multi_positive_ce(pool_t.float() - bank.mean_text.float(),
                                        u_i.float(), mask_t, tau, eps, active=active)
    if update:
        bank.update(pool_i, present, "image")
        bank.update(pool_t, present, "text")
    # G1 只读健康诊断：同词跨模态方向余弦 + 各侧跨词平均 |cos|。
    # 只用两侧都 ready 的词；零残差词不参与方向余弦（没有定义方向），
    # 其数量由 collapsed_* 单独报告，不能从 spread 中被悄悄删掉。
    common = ready_i & ready_t & ~collapsed_i & ~collapsed_t
    if bool(common.any()):
        pc = F.cosine_similarity(u_i[common], u_t[common], dim=-1)
        proto_pair_cos = float(pc.mean())
    else:
        proto_pair_cos = float("nan")

    def _spread(u, ready, collapsed):
        valid = ready & ~collapsed
        if int(valid.sum()) < 2:
            return float("nan")
        v = u[valid]
        gram = v @ v.t()
        c = gram.shape[0]
        off = (gram.abs().sum() - gram.diag().abs().sum()) / max(1, c * c - c)
        return float(off)

    info = {"valid": bool(n_i > 0 and n_t > 0), "pairs_image": n_i,
            "pairs_text": n_t, "cos_image_to_text_proto": cos_i,
            "cos_text_to_image_proto": cos_t,
            "proto_pair_cos": proto_pair_cos,
            "proto_spread_image": _spread(u_i, ready_i, collapsed_i),
            "proto_spread_text": _spread(u_t, ready_t, collapsed_t),
            "words_ready_image": int(ready_i.sum().detach().cpu()),
            "words_ready_text": int(ready_t.sum().detach().cpu()),
            "words_collapsed_image": int(collapsed_i.sum().detach().cpu()),
            "words_collapsed_text": int(collapsed_t.sum().detach().cpu())}
    return li, lt, info


def attach_word_prototype_bank(model, cfg) -> WordPrototypeBank:
    """在模型上惰性创建/复用 bank（默认关闭时不创建任何 buffer）。

    惰性创建而不是写进 `JEPA.__init__`：权重为 0 的旧配方必须与旧 ckpt
    state_dict 逐键一致（否则 `load_state_dict(strict=True)` 会因缺键失败）。
    """
    ids = getattr(model, "shared_concept_lexicon_ids", None)
    if ids is None:
        raise RuntimeError(
            "word_proto_weight>0 需要词表：请同时设置 --shared-concept-lexicon"
            "（模型会创建 shared_concept_lexicon_ids）")
    num_words = int(ids.numel()) if torch.is_tensor(ids) else len(ids)
    dim = int(getattr(cfg, "dim"))
    bank = getattr(model, "_word_prototype_bank", None)
    if bank is None or bank.dim != dim or bank.num_words != num_words:
        bank = WordPrototypeBank(
            dim, num_words,
            momentum=float(getattr(cfg, "word_proto_momentum", 0.99)))
        model._word_prototype_bank = bank
    # 每次 attach 都从配置重建掩码（幂等）：留出词只影响损失口径，不影响原型更新。
    holdout = tuple(int(v) for v in (getattr(cfg, "word_proto_holdout", ()) or ()))
    with torch.no_grad():
        bank.active_words.fill_(True)
        if holdout:
            idx = torch.tensor(holdout, dtype=torch.long)
            if int(idx.max()) >= bank.num_words:
                raise ValueError(
                    f"word_proto_holdout 下标越界：{int(idx.max())} >= {bank.num_words}")
            bank.active_words[idx] = False
            if int(bank.active_words.sum()) < 2:
                raise ValueError("word_proto_holdout 后活跃词不足 2 个")
    return bank
