"""解码器：共享 Z → 图像 / 文本（math.md §4）。

两个解码器都接收同一形状的潜 token [B,L,d]：图像 token 与文本 token 都走它们，
这正是「硬对齐 / 双向重建」能把两个模态焊在同一坐标系的原因。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import _ckpt, build_backbone, content_position_ids


def _center_valid_tokens(z, valid=None):
    """DEV §2.2.269：仅对 query 路径按有效 token 中心化，去掉共同平移 m。"""
    zf = z.float()
    if valid is None:
        mean = zf.mean(dim=1, keepdim=True)
    else:
        vf = valid.to(dtype=zf.dtype).unsqueeze(-1)
        mean = (zf * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (zf - mean).to(dtype=z.dtype)


class ImageDecoder(nn.Module):
    """R_I：把潜 token [B,L,d] 还原成图像 [B,C,H,W]（共享：图像 token 与文本 token 都走它）。

    主干与编码器同构（transformer / mamba / hybrid，§4.2(g) 对称架构），默认 hybrid。
    """

    def __init__(self, image_size, patch_size, channels, dim, heads, depth,
                 mlp_ratio=4.0, backbone="hybrid", attn_layers=2, grad_checkpoint=False,
                 query_center_tokens=False):
        super().__init__()
        self.query_center_tokens = bool(query_center_tokens)
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.n_patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, dim))
        self.decoder = build_backbone(backbone, dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint)
        self.head = nn.Linear(dim, patch_size * patch_size * channels)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, z, valid=None):
        zq = _center_valid_tokens(z, valid) if self.query_center_tokens else z
        h = self.decoder(zq + self.pos_embed[:, : z.size(1)], valid=valid)
        patches = self.head(h)  # [B,L,p*p*C]
        batch = z.size(0)
        p = self.patch_size
        c = self.channels
        hp = self.image_size // p
        # 把 patch 折叠回图像：像素混洗的逆过程。
        return patches.reshape(batch, hp, hp, p, p, c).permute(0, 5, 1, 3, 2, 4).reshape(
            batch, c, self.image_size, self.image_size
        )


class SourceCrossAttention(nn.Module):
    """目标 query hidden → 源 Z token 的单层残差 cross-attention（DEV §2.2.198）。

    ``h_out = h + gate * O · Attn(LN(h), K(Z_source), V(Z_source))``；
    ``source_valid=False`` 的 key 不参与 softmax；整行无有效源时 message 置零，
    输出逐位等于输入。``gate=0`` 时恢复旧 hidden（Lean `ca_zero_gate_recovers`）。
    """

    def __init__(self, dim, heads, gate_init=1.0, out_std=0.02,
                 msg_ratio_cap=0.0, msg_cap_mode="hard", qk_norm="none",
                 bounded_linear=False, bound_out_norm=False, bound_out_unit=False,
                 content_line=False, content_alpha=0.5):
        super().__init__()
        if int(dim) % int(heads) != 0:
            raise ValueError(f"dim({dim}) 必须能被 heads({heads}) 整除")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = int(self.dim // self.heads)
        self.msg_ratio_cap = float(msg_ratio_cap)
        if not (self.msg_ratio_cap >= 0.0):
            raise ValueError("msg_ratio_cap 必须为非负有限数")
        if str(msg_cap_mode) not in ("hard", "soft"):
            raise ValueError("msg_cap_mode 只支持 hard|soft")
        self.msg_cap_mode = str(msg_cap_mode)
        if str(qk_norm) not in ("none", "cosine"):
            raise ValueError("qk_norm 只支持 none|cosine")
        self.qk_norm = str(qk_norm)
        self.bounded_linear = bool(bounded_linear)
        self.bound_out_norm = bool(bound_out_norm)
        self.bound_out_unit = bool(bound_out_unit)
        if sum((self.bounded_linear, self.bound_out_norm, self.bound_out_unit)) > 1:
            raise ValueError(
                "bounded_linear / bound_out_norm / bound_out_unit 互斥")
        self.out_std = float(out_std)
        self.content_line = bool(content_line)
        self.content_alpha = float(content_alpha)
        if self.content_line and not (0.0 <= self.content_alpha <= 1.0):
            raise ValueError("content_alpha 必须在 [0,1] 内")
        self.norm = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.kv_proj = nn.Linear(self.dim, 2 * self.dim)
        # DEV §2.2.216：bounded_linear 去掉 out_proj bias，并在前向把有效权重
        # 按 Frobenius 范数归一化为 1，保证 RMS(message)≤gate_value（Lean
        # BoundedLinearSource.bounded_residual_rms）；默认 False 逐位旧路径。
        self.out_proj = nn.Linear(self.dim, self.dim, bias=not self.bounded_linear)
        # DEV §2.2.221 / C 方向：message 源内容线（默认关闭，旧路径不创建模块/逐位不变）。
        if self.content_line:
            self.content_proj = nn.Linear(self.dim, self.dim, bias=False)
            nn.init.normal_(self.content_proj.weight, mean=0.0, std=float(out_std))
        else:
            self.content_proj = None
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=float(out_std))
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)
    def forward(self, h, source, source_valid=None):
        B, L, d = h.shape
        if source is None:
            return h
        if (source.ndim != 3 or source.size(0) != B or source.size(2) != d):
            raise ValueError(
                f"decoder source 形状 {tuple(source.shape)} 与 h {tuple(h.shape)} 不兼容")
        Ls = source.size(1)
        if Ls == 0:
            return h
        q = self.q_proj(self.norm(h)).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(source).chunk(2, dim=-1)
        k = k.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        if source_valid is None:
            attn_mask = None
            has_source = torch.ones(B, dtype=torch.bool, device=h.device)
            safe_valid = None
            mask_f = torch.ones(
                (B, 1, 1, Ls), dtype=torch.float32, device=h.device)
        else:
            sv = source_valid.to(device=h.device, dtype=torch.bool)
            if sv.dim() == 1:
                sv = sv.unsqueeze(0).expand(B, -1)
            if sv.shape != (B, Ls):
                raise ValueError(
                    f"source_valid 形状 {tuple(sv.shape)} 与 source 前两维 {(B, Ls)} 不符")
            has_source = sv.any(dim=1)
            safe = torch.where(has_source.unsqueeze(1), sv, torch.ones_like(sv))
            attn_mask = safe.unsqueeze(1).unsqueeze(1)
            safe_valid = safe
            mask_f = safe_valid.unsqueeze(1).unsqueeze(1).to(
                dtype=torch.float32)
        if self.qk_norm == "cosine":
            # DEV §2.2.212 / C652：逐头逐 token ℓ₂ 归一化，logits=cos(q,k)∈[-1,1]
            # （Lean CosineSourceAttention；乘回 sqrt(head_dim) 抵消 SDPA 默认缩放）。
            qn = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
            kn = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
            q = (qn * (self.head_dim ** 0.5)).to(q.dtype)
            k = kn.to(k.dtype)
        if self.bounded_linear:
            # DEV §2.2.216 / C655：V 逐头逐 token 无仿射 RMSNorm（RMS≤1）。
            vf = v.float()
            rms = vf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            v = (vf / rms).to(dtype=v.dtype)
        msg = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask)
        msg = msg.transpose(1, 2).contiguous().view(B, L, d)
        if self.bounded_linear:
            # DEV §2.2.216：前向有效 out_proj 权重按 Frobenius 范数归一化为 1
            # （无 bias；非优化器投影），只暴露方向不暴露整体幅度；与 V RMSNorm、
            # 固定 gate=ρ 共同给 RMS(message)≤ρ（Lean BoundedLinearSource）。
            w = self.out_proj.weight.float()
            w = w / w.norm().clamp_min(1e-6)
            msg = F.linear(msg.float(), w).to(dtype=msg.dtype)
        elif self.bound_out_norm:
            # DEV §2.2.235 / C695：固定 out_proj Frobenius 范数到初始化尺度
            # K=out_std*dim（不 RMSNorm V、不做逐 token 饱和；忽略 bias）。
            # Lean BoundedProjectionSource.bounded_projected_rms / linear_message_diff。
            w = self.out_proj.weight.float()
            k0 = self.out_std * float(self.dim)
            w = w * (k0 / w.norm().clamp_min(1e-6))
            msg = F.linear(msg.float(), w).to(dtype=msg.dtype)
        elif self.bound_out_unit:
            # DEV §2.2.236 / C696：unit-Frobenius out_proj 投影（不 RMSNorm V、
            # 忽略 bias；谱范数≤1）。Lean BoundedProjectionSource.unit_projected_rms。
            w = self.out_proj.weight.float()
            w = w / w.norm().clamp_min(1e-6)
            msg = F.linear(msg.float(), w).to(dtype=msg.dtype)
        else:
            msg = self.out_proj(msg)
        if self.content_line and self.content_proj is not None:
            # DEV §2.2.221：源内容最大池化线（置换不变、不被均匀注意力均值稀释）；
            # RMSNorm 后经 Frobenius 归一化投影，与注意力 message 做固定凸组合
            # (1-α)msg + α*cmsg，保持 RMS≤1 预算不变（Lean 凸组合 RMS 界）。
            pooled = v.float().amax(dim=2)  # (B, heads, head_dim)
            pooled = pooled.transpose(1, 2).contiguous().view(B, d)
            pooled = pooled / pooled.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            wc = self.content_proj.weight.float()
            wc = wc / wc.norm().clamp_min(1e-6)
            cmsg = F.linear(pooled, wc).to(dtype=msg.dtype).unsqueeze(1)
            a = self.content_alpha
            msg = (1.0 - a) * msg + a * cmsg
        if source_valid is not None:
            msg = msg * has_source.view(B, 1, 1).to(msg.dtype)
        if self.msg_ratio_cap > 0.0:
            # DEV §2.2.209 / §2.2.211：逐 token 径向限幅/软饱和，RMS(m̃) ≤ ρ RMS(h)。
            h_f = h.float()
            m_f = msg.float()
            h_rms = h_f.pow(2).mean(dim=-1, keepdim=True).sqrt()
            m_rms = m_f.pow(2).mean(dim=-1, keepdim=True).sqrt()
            r_cap = self.msg_ratio_cap * h_rms
            if self.msg_cap_mode == "soft":
                scale = r_cap / torch.sqrt(
                    m_rms.pow(2) + r_cap.pow(2) + 1e-24)
            else:
                scale = torch.clamp(r_cap / (m_rms + 1e-12), max=1.0)
            msg = (m_f * scale).to(dtype=msg.dtype)
        return h + self.gate.to(dtype=h.dtype) * msg

    def region_attention_loss(self, h, source, source_valid=None, region_groups=None):
        """DEV §2.2.347 DGRA：按当前 decoder SourceCrossAttention 的注意力 logits
        计算 target 位置对 grounded 区域 patch 的质量 `-log P`。

        与 forward 的 cosine/plain 分支逐项一致；只计算显式 group 行，
        不改变 forward 路径、不引入新参数/batch 统计。
        """
        device = h.device
        B, Lq, d = h.shape
        if source is None or region_groups is None:
            zero = h.sum() * 0.0 + (source.sum() * 0.0 if source is not None else 0.0)
            return zero, {"n_terms": 0, "region_mass_mean": 0.0}
        if source.ndim != 3 or source.size(0) != B or source.size(2) != d:
            raise ValueError(
                f"decoder region loss source 形状 {tuple(source.shape)} 与 h {tuple(h.shape)} 不兼容")
        Ls = source.size(1)
        if Ls == 0:
            zero = h.sum() * 0.0 + source.sum() * 0.0
            return zero, {"n_terms": 0, "region_mass_mean": 0.0}
        q = self.q_proj(self.norm(h)).view(B, Lq, self.heads, self.head_dim).transpose(1, 2)
        k = self.kv_proj(source).chunk(2, dim=-1)[0]
        k = k.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        if source_valid is None:
            valid_src = torch.ones(B, Ls, dtype=torch.bool, device=device)
        else:
            valid_src = source_valid.to(device=device, dtype=torch.bool)
            if valid_src.dim() == 1:
                valid_src = valid_src.unsqueeze(0).expand(B, -1)
            if valid_src.shape != (B, Ls):
                raise ValueError(
                    f"decoder region loss source_valid 形状 {tuple(valid_src.shape)} 与 {(B, Ls)} 不符")
        qf, kf = q.float(), k.float()
        if self.qk_norm == "cosine":
            qf = nn.functional.normalize(qf, p=2, dim=-1, eps=1e-6)
            kf = nn.functional.normalize(kf, p=2, dim=-1, eps=1e-6)
        terms, masses = [], []
        for b in range(B):
            bs = valid_src[b]
            if not bool(bs.any()):
                continue
            groups_b = region_groups[b] if b < len(region_groups) else None
            if not groups_b:
                continue
            q_b, k_b = qf[b], kf[b]
            mask_b = ~bs.view(1, 1, Ls)
            for group in groups_b:
                pos = sorted({int(p) for p in (group.get("token_positions") or [])
                              if 0 <= int(p) < Lq})
                reg = sorted({int(j) for j in (group.get("patch_indices") or [])
                              if 0 <= int(j) < Ls and bool(bs[int(j)])})
                if not reg or not pos:
                    continue
                qsel = q_b[:, pos, :]
                logits = torch.matmul(qsel, k_b.transpose(-1, -2))
                if self.qk_norm != "cosine":
                    logits = logits / math.sqrt(float(self.head_dim))
                logits = logits.masked_fill(mask_b, float("-inf"))
                lse_all = torch.logsumexp(logits, dim=-1)
                reg_idx = torch.tensor(reg, dtype=torch.long, device=device)
                lse_reg = torch.logsumexp(logits.index_select(-1, reg_idx), dim=-1)
                loss_bt = -(lse_reg - lse_all)
                if not bool(torch.isfinite(loss_bt).all()):
                    raise ValueError(
                        "decoder_region_attn_weight: non-finite region log-loss")
                terms.append(loss_bt.reshape(-1))
                masses.append(torch.exp(-loss_bt).reshape(-1).detach())
        if not terms:
            zero = h.sum() * 0.0 + source.sum() * 0.0
            return zero, {"n_terms": 0, "region_mass_mean": 0.0}
        flat = torch.cat(terms)
        mass = torch.cat(masses)
        return flat.mean(), {"n_terms": int(flat.numel()),
                             "region_mass_mean": float(mass.mean().detach().float())}


class TextDecoder(nn.Module):
    """g：把潜 token [B,L,d] 还原成字符 logits [B,L,V]（共享：文本 token 与图像 token 都走它）。

    主干与编码器同构（transformer / mamba / hybrid，§4.2(g) 对称架构），默认 hybrid。
    """

    def __init__(self, vocab_size, max_len, dim, heads, depth,
                 mlp_ratio=4.0, backbone="hybrid", attn_layers=2, grad_checkpoint=False,
                 source_skip=0.0, source_cross_attn=False,
                 source_msg_ratio_cap=0.0, source_msg_cap_mode="hard",
                 source_qk_norm="none", source_bounded_linear=False,
                 source_bound_out_norm=False, source_bound_out_unit=False,
                 source_content_line=False, source_content_alpha=0.5,
                 query_center_tokens=False):
        super().__init__()
        self.query_center_tokens = bool(query_center_tokens)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.decoder = build_backbone(backbone, dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint)
        self.head = nn.Linear(dim, vocab_size)
        # DEV §2.2.194：可选 reader Z 残差直通（α=0 时逐位旧路径）。
        self.source_skip = float(source_skip)
        # DEV §4.1.16：MLSR 逐 block 源条件重读模块由 MJEPA 顶层注册；同样只存引用。
        self._block_source_attn_ref = None
        # DEV §2.2.198 / M4：可选 decoder hidden → source Z cross-attention 残差。
        self.source_cross_attn = (
            SourceCrossAttention(dim, heads, msg_ratio_cap=source_msg_ratio_cap,
                                 msg_cap_mode=source_msg_cap_mode,
                                 qk_norm=source_qk_norm,
                                 bounded_linear=source_bounded_linear,
                                 bound_out_norm=source_bound_out_norm,
                                 bound_out_unit=source_bound_out_unit,
                                 content_line=source_content_line,
                                 content_alpha=source_content_alpha)
            if bool(source_cross_attn) else None)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _apply_source_skip(self, h, z):
        if self.source_skip == 0.0:
            return h
        return h + self.source_skip * z.to(dtype=h.dtype)

    def _decoder_with_block_source(self, x, valid, source, source_valid, ref):
        """按 decoder 现有 block 顺序逐层执行，并在每层后施加 MLSR 残差。"""
        reread = ref[0]
        blocks = self.decoder.blocks
        if len(blocks) != len(reread.block_sca):
            raise ValueError(
                f"MLSR block 数 {len(reread.block_sca)} 与 decoder blocks "
                f"{len(blocks)} 不一致")
        for i, block in enumerate(blocks):
            u = _ckpt(block, x, valid,
                      enabled=self.decoder.grad_checkpoint,
                      training=self.training)
            x = reread.apply_block(i, u, source, source_valid)
        return self.decoder.norm(x)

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
        zq = _center_valid_tokens(z, valid) if self.query_center_tokens else z
        if source is None:
            h = self.decoder(zq + pos, valid=valid)
            h = self._apply_source_skip(h, zq)
            return self.head(h) if return_logits else h
        if source.ndim != 3 or source.size(0) != z.size(0) or source.size(2) != z.size(2):
            raise ValueError(
                f"decoder source 形状 {tuple(source.shape)} 与 z {tuple(z.shape)} 不兼容")
        if source.size(1) == 0:
            h = self.decoder(zq + pos, valid=valid)
            h = self._apply_source_skip(h, zq)
            return self.head(h) if return_logits else h
        if self.source_cross_attn is not None:
            reread_ref = getattr(self, "_block_source_attn_ref", None)
            if reread_ref is not None:
                h = self._decoder_with_block_source(
                    zq + pos, valid, source, source_valid, reread_ref)
            else:
                h = self.decoder(zq + pos, valid=valid)
            h = self.source_cross_attn(h, source, source_valid)
            h = self._apply_source_skip(h, zq)
            return self.head(h) if return_logits else h
        Ls = source.size(1)
        slot = (self.pos_embed.size(1) - 1) if source_position_id is None else int(source_position_id)
        if not 0 <= slot < self.pos_embed.size(1):
            raise ValueError(
                f"source_position_id={slot} 超出 pos_embed 范围 [0,{self.pos_embed.size(1)})")
        src_ids = torch.full((z.size(0), Ls), slot, device=z.device, dtype=torch.long)
        src_in = source + torch.nn.functional.embedding(src_ids, self.pos_embed[0])
        cat = torch.cat([zq + pos, src_in], dim=1)
        if valid is None and source_valid is None:
            cat_valid = None
        else:
            text_valid = (torch.ones((z.size(0), L), dtype=torch.bool, device=z.device)
                          if valid is None else valid.to(torch.bool))
            src_valid = (torch.ones((z.size(0), Ls), dtype=torch.bool, device=z.device)
                         if source_valid is None else source_valid.to(torch.bool))
            cat_valid = torch.cat([text_valid, src_valid], dim=1)
        h = self.decoder(cat, valid=cat_valid)[:, :L]
        h = self._apply_source_skip(h, zq)
        return self.head(h) if return_logits else h
