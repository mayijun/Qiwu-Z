"""实例保护：按样本键索引的**冻结码本** + 语义商空间绝对 log-loss（DEV §2.2.125，opt-in）。

动机（G1 实测，`experiments/2026-12-14_source-necessity-quotient/`）：
- stage1 pooled Z 在词集商空间里已有可识别的实例身份（CE_own 5.854、top1 3.61%）；
- 早期“主目标专门压掉实例方向”的跨码本因果解释已被 C413/C400 撤回：固定目标与
  fit-only 残差器后，control/no_cross 300 步重拟合 ridge 基本恢复，漂移主要在读出帧。
  本模块只保留默认关闭的冻结实例目标，不再以“信息必然被主目标摧毁”为前提。

为什么必须**冻结**码本：若正例取当前模型自己的图像码，文本与图像可以一起塌到常数
（正例相似度恒 1），损失先降、等 FIFO 被塌缩码填满才回到 ln(K+1)；100 步预算内
这个瞬态会奖励塌缩。冻结码本（init 时导出、永不动）使正例与负例都不随训练漂移：
常数解的代价立即是 ln(K+1)，没有任何免费下降方向。

接口：`z_text − P(z_text)·A_text` 与该样本的冻结图像码（同样商空间化）做 K 路绝对
log-loss；负例从冻结码本均匀抽样（固定 RNG，可复现）。P(z) 来自该行 caption 词集，
所以商空间只在配对口径有定义，不等于开放检索。

边界：银行只覆盖已导出并验证的数据流窗口，未命中行不产生损失；caption 身份只适用于
唯一 caption 的数据源，全量 Flickr30k 有 4 行重复 caption，应改用 image_path 身份。
image_path 是解码前原始 path/id 的稳定哈希，不承诺跨机器绝对路径一致，迁移数据时
必须重新核对路径契约与覆盖率。keys/codes 是只读外部制品，不随 checkpoint 保存，
也不产生语义监督。
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F


def image_path_key(path: str) -> int:
    """稳定的图像身份键；不同 path 允许哈希碰撞，银行构建时必须查唯一键。"""
    digest = hashlib.sha256(("image_path:" + str(path)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def read_instance_bank_identity(path: str) -> str:
    """Read only the identity kind before model construction/data pipeline setup.

    ``torch.load`` is intentional for this trusted, locally produced artifact;
    model construction performs the full schema/SHA validation later.
    """
    if not path:
        raise ValueError("读取实例银行 identity 需要非空 instance_retention_ckpt")
    art = torch.load(path, map_location="cpu", weights_only=False)
    kind = str(art.get("identity_kind", "caption"))
    if kind not in ("caption", "image_path"):
        raise ValueError(f"未知 instance bank identity_kind={kind!r}")
    return kind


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

    def __init__(self, keys: torch.Tensor, codes: torch.Tensor,
                 identity_kind: str = "caption"):
        super().__init__()
        if identity_kind not in ("caption", "image_path"):
            raise ValueError("identity_kind 只支持 caption|image_path")
        self.identity_kind = identity_kind
        order = torch.argsort(keys)
        self.register_buffer("keys", keys[order].contiguous(), persistent=False)
        self.register_buffer("codes", F.normalize(codes[order].float(), dim=-1),
                             persistent=False)

    def size(self) -> int:
        return int(self.keys.numel())

    def lookup(self, keys: torch.Tensor, return_indices: bool = False):
        """返回 (码 [B,d], 命中掩码 [B])；可选追加银行索引 [B]（miss=-1）。"""
        pos = torch.searchsorted(self.keys, keys.to(self.keys.device))
        pos_c = pos.clamp(max=self.size() - 1)
        hit = (pos < self.size()) & (self.keys[pos_c] == keys.to(self.keys.device))
        codes = self.codes[pos_c] * hit.unsqueeze(-1).to(self.codes.dtype)
        if not return_indices:
            return codes, hit
        indices = torch.where(hit, pos_c, torch.full_like(pos_c, -1))
        return codes, hit, indices

    def sample_negatives(self, n: int, generator: torch.Generator | None = None,
                         exclude: torch.Tensor | None = None):
        """Sample uniform negative codes; optionally exclude each row's positive.

        ``exclude`` is [B] bank indices, with -1 for misses.  Excluding the
        positive is required for a non-degenerate 1-positive CE: otherwise the
        same code can appear in the negative column, making two logits equal
        and cancelling that row's gradient even when its query is trainable.
        Sampling is with replacement among ``size-1`` other entries per row.
        """
        n = int(n)
        if n < 1:
            raise ValueError("instance_retention negatives 必须 >=1")
        if exclude is None:
            idx = torch.randint(0, self.size(), (n,), generator=generator,
                                device=self.codes.device)
            return self.codes[idx]
        if self.size() < 2:
            raise ValueError("排除正例后至少需要 2 个银行码")
        exclude = exclude.to(device=self.codes.device, dtype=torch.long)
        if exclude.ndim != 1:
            raise ValueError("exclude 必须是 [B] bank indices")
        raw = torch.randint(0, self.size() - 1, (exclude.numel(), n),
                            generator=generator, device=self.codes.device)
        # Map [0,K-2] to [0,K-1] skipping the positive index.  This preserves
        # uniformity over the other K-1 codes for each row.
        pos = exclude.clamp_min(0).unsqueeze(1)
        idx = raw + (raw >= pos).long()
        return self.codes[idx]


def verify_instance_bank_coverage(
    bank: FrozenInstanceBank,
    keys: torch.Tensor,
) -> dict:
    """核对一组实际训练 key 的覆盖率；只读，不生成或修改码本。

    ``keys`` 可以是任意顺序/重复的实际 caption key 流。返回逐行命中率、
    唯一 key 覆盖和缺失样例；调用方必须另外保证 key 流来自同一训练协议。
    """
    flat = keys.detach().to("cpu", dtype=torch.int64).reshape(-1)
    if flat.numel() == 0:
        return {"rows": 0, "hit": 0, "coverage": None, "valid": False}
    _, hit = bank.lookup(flat)
    unique = flat.unique()
    _, unique_hit = bank.lookup(unique)
    missing = unique[~unique_hit]
    return {
        "rows": int(flat.numel()),
        "hit": int(hit.sum()),
        "coverage": float(hit.float().mean()),
        "unique_keys": int(unique.numel()),
        "unique_hit": int(unique_hit.sum()),
        "unique_coverage": float(unique_hit.float().mean()),
        "missing_unique": int(missing.numel()),
        "missing_examples": [int(x) for x in missing[:10]],
        "bank_size": bank.size(),
        "valid": True,
    }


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
    pos_codes, hit, positive_indices = bank.lookup(keys, return_indices=True)
    if not bool(hit.any()):
        # 连接 rt，使全 miss 时仍是可反向的精确零，而不是与模型无关的常量。
        zero = rt.sum() * 0.0
        return zero, {
            "valid": False, "ce": 0.0, "floor": 0.0, "own_sim": 0.0,
            "hit": 0, "rows": int(rt.size(0))}
    neg = bank.sample_negatives(
        int(negatives), generator, exclude=positive_indices)
    own = (rt * pos_codes).sum(-1, keepdim=True)
    neg_sim = torch.einsum("bd,bnd->bn", rt, neg)
    logits = torch.cat([own, neg_sim], dim=-1) / float(tau)
    target = torch.zeros(rt.size(0), dtype=torch.long, device=rt.device)
    per_row = F.cross_entropy(logits, target, reduction="none")
    # 只对命中行求均值。未命中行的 pos_code 为零，若计入 CE 会把它当成
    # 假正例/负例；先乘平均命中率再缩放也不能修正被污染的行均值。
    hit_f = hit.to(per_row.dtype)
    denom = hit_f.sum().clamp_min(1.0)
    loss = (per_row * hit_f).sum() / denom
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
