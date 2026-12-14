"""解码器：共享 Z → 图像 / 文本（math.md §4）。

两个解码器都接收同一形状的潜 token [B,L,d]：图像 token 与文本 token 都走它们，
这正是「硬对齐 / 双向重建」能把两个模态焊在同一坐标系的原因。
"""

import torch
import torch.nn as nn

from .encoder import build_backbone, content_position_ids


class ImageDecoder(nn.Module):
    """R_I：把潜 token [B,L,d] 还原成图像 [B,C,H,W]（共享：图像 token 与文本 token 都走它）。

    主干与编码器同构（transformer / mamba / hybrid，§4.2(g) 对称架构），默认 hybrid。
    """

    def __init__(self, image_size, patch_size, channels, dim, heads, depth,
                 mlp_ratio=4.0, backbone="hybrid", attn_layers=2, grad_checkpoint=False):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.n_patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, dim))
        self.decoder = build_backbone(backbone, dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint)
        self.head = nn.Linear(dim, patch_size * patch_size * channels)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, z, valid=None):
        h = self.decoder(z + self.pos_embed[:, : z.size(1)], valid=valid)
        patches = self.head(h)  # [B,L,p*p*C]
        batch = z.size(0)
        p = self.patch_size
        c = self.channels
        hp = self.image_size // p
        # 把 patch 折叠回图像：像素混洗的逆过程。
        return patches.reshape(batch, hp, hp, p, p, c).permute(0, 5, 1, 3, 2, 4).reshape(
            batch, c, self.image_size, self.image_size
        )


class TextDecoder(nn.Module):
    """g：把潜 token [B,L,d] 还原成字符 logits [B,L,V]（共享：文本 token 与图像 token 都走它）。

    主干与编码器同构（transformer / mamba / hybrid，§4.2(g) 对称架构），默认 hybrid。
    """

    def __init__(self, vocab_size, max_len, dim, heads, depth,
                 mlp_ratio=4.0, backbone="hybrid", attn_layers=2, grad_checkpoint=False):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.decoder = build_backbone(backbone, dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint)
        self.head = nn.Linear(dim, vocab_size)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, z, return_logits=True, valid=None, position_ids=None,
                source=None, source_valid=None, source_position_id=None):
        """文本位置/有效位接口；``valid`` 只应用于文本源自 Z。

        图像→文本等跨模态调用不要把目标文本 mask 传给图像源：目标查询—源 Z
        的 cross-attention 属于 Architecture M4，当前等长 baseline 仍保持原路径。

        ``source``（DEV §2.2.90 / C331，opt-in）非空时，把源 token 序列接到输入
        序列尾部，让 decoder 的自注意力直接按内容检索每个源 token，而不是只读
        reader 汇聚出的消息。源 token 共用位置槽 ``source_position_id``（默认
        最后一个位置），不引入新参数；返回仍只覆盖前 ``z.size(1)`` 个位置。
        """
        L = z.size(1)
        if position_ids is None:
            if valid is not None:
                position_ids = content_position_ids(valid)
            else:
                position_ids = torch.arange(L, device=z.device).unsqueeze(0).expand(z.size(0), -1)
        pos = torch.nn.functional.embedding(position_ids.long(), self.pos_embed[0])
        if source is None:
            h = self.decoder(z + pos, valid=valid)
            return self.head(h) if return_logits else h
        if source.ndim != 3 or source.size(0) != z.size(0) or source.size(2) != z.size(2):
            raise ValueError(
                f"decoder source 形状 {tuple(source.shape)} 与 z {tuple(z.shape)} 不兼容")
        if source.size(1) == 0:
            h = self.decoder(z + pos, valid=valid)
            return self.head(h) if return_logits else h
        Ls = source.size(1)
        slot = (self.pos_embed.size(1) - 1) if source_position_id is None else int(source_position_id)
        if not 0 <= slot < self.pos_embed.size(1):
            raise ValueError(
                f"source_position_id={slot} 超出 pos_embed 范围 [0,{self.pos_embed.size(1)})")
        src_ids = torch.full((z.size(0), Ls), slot, device=z.device, dtype=torch.long)
        src_in = source + torch.nn.functional.embedding(src_ids, self.pos_embed[0])
        cat = torch.cat([z + pos, src_in], dim=1)
        if valid is None and source_valid is None:
            cat_valid = None
        else:
            text_valid = (torch.ones((z.size(0), L), dtype=torch.bool, device=z.device)
                          if valid is None else valid.to(torch.bool))
            src_valid = (torch.ones((z.size(0), Ls), dtype=torch.bool, device=z.device)
                         if source_valid is None else source_valid.to(torch.bool))
            cat_valid = torch.cat([text_valid, src_valid], dim=1)
        h = self.decoder(cat, valid=cat_valid)[:, :L]
        return self.head(h) if return_logits else h
