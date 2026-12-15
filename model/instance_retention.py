"""实例保护：按样本键索引的**冻结码本** + 语义商空间绝对 log-loss（DEV §2.2.125，opt-in）。

动机（G1 实测，`experiments/2026-12-14_source-necessity-quotient/`）：
- init 的 pooled Z 在词集商空间里已有可识别的实例身份（stage1 CE_own 5.854）；
- 300 步主目标把它压到 6.232（配对 +0.378 nat，CI [+0.361,+0.396]），而词集读出与
  自拟合容量不变 ⇒ 实例方向被专门压掉；迁移/子空间重拟合测试都不回收 ⇒ 信息丢失。

为什么必须**冻结**码本：若正例取当前模型自己的图像码，文本与图像可以一起塌到常数
（正例相似度恒 1），损失先降、等 FIFO 被塌缩码填满才回到 ln(K+1)；100 步预算内
这个瞬态会奖励塌缩。冻结码本（init 时导出、永不动）使正例与负例都不随训练漂移：
常数解的代价立即是 ln(K+1)，没有任何免费下降方向。

接口：`z_text − P(z_text)·A_text` 与该样本的冻结图像码（同样商空间化）做 K 路绝对
log-loss；负例从冻结码本均匀抽样（固定 RNG，可复现）。P(z) 来自该行 caption 词集，
所以商空间只在配对口径有定义，不等于开放检索。

边界：码本只覆盖导出前缀（默认前 N 行），更靠后的行跳过；键是 caption token ids 的
确定性哈希，截断后长前缀相同的 caption 可能碰撞（记录在 meta）；FIFO/记忆是只读
制品，不随 checkpoint 保存，也不产生语义监督。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def caption_key(txt_ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """caption token ids 的确定性 64 位滚动哈希（逐行）。返回 [B] int64。

    只在 CPU 上算：B=1 的 token 张量很小，代价可忽略；哈希跨进程/跨设备稳定。
    """
    ids = txt_ids.detach().to("cpu", dtype=torch.int64)
    vm = valid.detach().to("cpu").bool()
    keys = torch.zeros(ids.size(0), dtype=torch.int64)
    prime = 1099511628211
    for t in range(ids.size(1)):
        k = (keys * prime) ^ (ids[:, t] + 1)
        keys = torch.where(vm[:, t], k, keys)
    return keys & 0x7FFFFFFFFFFFFFFF


class FrozenInstanceBank(nn.Module):
    """冻结的 (key → 商空间码) 表；只读，不随训练更新。"""

    def __init__(self, keys: torch.Tensor, codes: torch.Tensor):
        super().__init__()
        order = torch.argsort(keys)
        self.register_buffer("keys", keys[order].contiguous(), persistent=False)
        self.register_buffer("codes", F.normalize(codes[order].float(), dim=-1),
                             persistent=False)

    def size(self) -> int:
        return int(self.keys.numel())

    def lookup(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (码 [B,d], 命中掩码 [B])；未命中的行码为零。"""
        pos = torch.searchsorted(self.keys, keys.to(self.keys.device))
        pos_c = pos.clamp(max=self.size() - 1)
        hit = (pos < self.size()) & (self.keys[pos_c] == keys.to(self.keys.device))
        codes = self.codes[pos_c] * hit.unsqueeze(-1).to(self.codes.dtype)
        return codes, hit

    def sample_negatives(self, n: int, generator: torch.Generator | None = None):
        idx = torch.randint(0, self.size(), (n,), generator=generator,
                            device=self.codes.device)
        return self.codes[idx]


def instance_retention_loss(
    z_text: torch.Tensor,
    keys: torch.Tensor,
    word_p: torch.Tensor,
    A_text: torch.Tensor,
    bank: FrozenInstanceBank,
    tau: float = 0.07,
    negatives: int = 256,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict]:
    """商空间 K 路绝对 log-loss；返回 (loss, info)。"""
    rt = F.normalize(z_text - word_p.to(z_text.dtype) @ A_text.to(z_text.dtype), dim=-1)
    pos_codes, hit = bank.lookup(keys)
    neg = bank.sample_negatives(int(negatives), generator)
    if not bool(hit.any()):
        return torch.zeros((), device=rt.device), {
            "valid": False, "ce": 0.0, "floor": 0.0, "own_sim": 0.0,
            "hit": 0, "rows": int(rt.size(0))}
    own = (rt * pos_codes).sum(-1, keepdim=True)
    logits = torch.cat([own, rt @ neg.t()], dim=-1) / float(tau)
    target = torch.zeros(rt.size(0), dtype=torch.long, device=rt.device)
    loss = F.cross_entropy(logits, target)
    # 未命中行不参与梯度
    loss = (loss * hit.float().mean().clamp_min(1e-6)) if not bool(hit.all()) else loss
    with torch.no_grad():
        k = logits.size(-1)
        info = {
            "valid": True,
            "ce": float(loss.detach()),
            "floor": float(torch.log(torch.tensor(float(k)))),
            "own_sim": float((own.squeeze(-1) * hit).sum() / hit.sum().clamp_min(1)),
            "hit": int(hit.sum()),
            "rows": int(rt.size(0)),
            "bank": bank.size(),
        }
    return loss, info
