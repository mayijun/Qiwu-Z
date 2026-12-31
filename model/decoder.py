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
                 content_line=False, content_alpha=0.5, source_dot_alpha=0.0,
                 source_dot_mode="bounded_debias", source_resid_gain=0.0,
                 source_vres_align_gain=0.0):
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
        # DEV §2.2.337/§2.2.338 QCSR：cosine logits 上叠加残差通道。
        # raw=旧 E077 的无界 (q·k)/√h 通道；bounded_debias=默认的有界去范数
        # tanh((q·k)/(||k||√h)/rms_qh) 通道（A822）。α=0 均逐位旧路径；
        # 开启需要 cosine qk_norm。无新参数/state_dict 键。
        self.source_dot_alpha = float(source_dot_alpha)
        if (not math.isfinite(self.source_dot_alpha)
                or self.source_dot_alpha < 0.0):
            raise ValueError("source_dot_alpha 必须为非负有限数")
        if self.source_dot_alpha > 0.0 and self.qk_norm != "cosine":
            raise ValueError("source_dot_alpha>0 需要 qk_norm=cosine")
        if str(source_dot_mode) not in ("raw", "bounded_debias"):
            raise ValueError("source_dot_mode 只支持 raw|bounded_debias")
        self.source_dot_mode = str(source_dot_mode)
        # DEV §2.2.339 QCSR-RR：E079 的 G2 诊断显示广覆盖注意力下中心化 V 残差
        # 被均值稀释；保留完整 m_attn 均值路径，额外注入逐 query/head 归一化
        # 中心化残差 β·u（u=r/max(RMS(r),eps)，r=m_attn-v̄）。β=0 逐位旧路径；
        # 无新参数/state_dict 键；>0 依赖 bounded_debias 分支（α>0、cosine）。
        self.source_resid_gain = float(source_resid_gain)
        if (not math.isfinite(self.source_resid_gain)
                or self.source_resid_gain < 0.0):
            raise ValueError("source_resid_gain 必须为非负有限数")
        if self.source_resid_gain > 0.0:
            if self.source_dot_alpha <= 0.0:
                raise ValueError("source_resid_gain>0 需要 source_dot_alpha>0")
            if self.qk_norm != "cosine" or self.source_dot_mode != "bounded_debias":
                raise ValueError(
                    "source_resid_gain>0 需要 qk_norm=cosine 且 "
                    "source_dot_mode=bounded_debias")
        # DEV §2.2.340 QCSR-VRA：value 残差语义对齐 logits。
        # δv_j=v_j-v̄，死区门+L2 归一化为 δu_j（||δu||≤1），
        # c_j=<q̂,δu_j>∈[-1,1]，cosine 分支等价 key 增广 k̂_j+γδu_j；
        # γ=0 逐位旧路径；无新参数/state_dict 键；不要求 α>0（覆盖 block SCA）。
        self.source_vres_align_gain = float(source_vres_align_gain)
        if (not math.isfinite(self.source_vres_align_gain)
                or self.source_vres_align_gain < 0.0):
            raise ValueError("source_vres_align_gain 必须为非负有限数")
        if self.source_vres_align_gain > 0.0 and self.qk_norm != "cosine":
            raise ValueError("source_vres_align_gain>0 需要 qk_norm=cosine")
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
        raw_dot = (self.qk_norm == "cosine" and self.source_dot_alpha > 0.0
                   and self.source_dot_mode == "raw")
        bounded_dot = (self.qk_norm == "cosine" and self.source_dot_alpha > 0.0
                       and self.source_dot_mode == "bounded_debias")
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
        vres_du = None
        if self.source_vres_align_gain > 0.0:
            # DEV §2.2.340：有效 key 中心化 V 残差经平滑死区门 + L2 归一化；
            # 逐样本/head 独立，无 batch 统计；常量 V/数值残差经死区门归零。
            vf0 = v.float()
            mask_v = mask_f.transpose(-2, -1)
            valid_c = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            vmean = (vf0 * mask_v).sum(dim=2, keepdim=True) / valid_c
            dv = vf0 - vmean
            rms_dv = dv.pow(2).mean(dim=-1, keepdim=True).sqrt()
            gate = ((rms_dv - 1e-6) / 1e-6).clamp(0.0, 1.0)
            norm_l2 = dv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            vres_du = dv * (gate / norm_l2)
        if self.qk_norm == "cosine":
            if raw_dot:
                # DEV §2.2.337 QCSR 旧路径（E077 复现）：拼接头维 2h 的 SDPA 实现
                # ℓ_j = cos(q̂,k̂_j) + α·(q·k_j)/√h（Lean QCSR_*）。
                # Q' = [√(2h)·q̂, α√2·q]，K' = [k̂, k]，V' = [v, 0]，
                # SDPA 默认缩放 1/√(2h) 精确还原两项 logit。
                qf = q.float()
                kf = k.float()
                qn = F.normalize(qf, p=2, dim=-1, eps=1e-6)
                kn = F.normalize(kf, p=2, dim=-1, eps=1e-6)
                if vres_du is not None:
                    # 第一项 key 增广：√(2h)·q̂·(k̂+γδu)/√(2h) = cos+γc。
                    kn = kn + self.source_vres_align_gain * vres_du
                a = self.source_dot_alpha
                q = torch.cat(
                    [qn * math.sqrt(2.0 * self.head_dim),
                     qf * (a * math.sqrt(2.0))], dim=-1).to(dtype=q.dtype)
                k = torch.cat([kn, kf], dim=-1).to(dtype=k.dtype)
                v = F.pad(v, (0, self.head_dim))
            elif not bounded_dot:
                # DEV §2.2.212 / C652：逐头逐 token ℓ₂ 归一化，logits=cos(q,k)∈[-1,1]
                # （Lean CosineSourceAttention；乘回 sqrt(head_dim) 抵消 SDPA 默认缩放）。
                qn = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
                kn = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
                if vres_du is not None:
                    # DEV §2.2.340 key 增广恒等式：q̂·(k̂+γδu)=cos+γc，
                    # 仍走 SDPA（block SCA 的 cosine 分支无显式 softmax 开销）。
                    kn = kn + self.source_vres_align_gain * vres_du
                q = (qn * (self.head_dim ** 0.5)).to(q.dtype)
                k = kn.to(k.dtype)
        if self.bounded_linear:
            # DEV §2.2.216 / C655：V 逐头逐 token 无仿射 RMSNorm（RMS≤1）。
            vf = v.float()
            rms = vf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            v = (vf / rms).to(dtype=v.dtype)
        if bounded_dot:
            # DEV §2.2.338 QCSR-BD（A822 tanh_rms_debias）：
            # debias_j = (q·k_j)/(||k_j||√h)，rho_qh = RMS_{valid j}(debias_j)，
            # r_j = tanh(debias_j/rho_qh)∈(-1,1)，ℓ_j = cos(q̂,k̂_j) + α·r_j。
            # 有界残差抑制尺度爆炸，按 key 范数去偏置；显式 logits+softmax
            # （final SCA 的 L_s 较小，O(B·H·L·L_s) 可接受）。
            qf = q.float()
            kf = k.float()
            vf = v.float()
            qn = F.normalize(qf, p=2, dim=-1, eps=1e-6)
            kn = F.normalize(kf, p=2, dim=-1, eps=1e-6)
            cos = torch.matmul(qn, kn.transpose(-2, -1))
            knorm = kf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kdot = torch.matmul(qf, kf.transpose(-2, -1))
            debias = kdot / (
                knorm.transpose(-2, -1) * math.sqrt(float(self.head_dim)))
            valid_count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            rho = ((debias.pow(2) * mask_f).sum(
                dim=-1, keepdim=True) / valid_count).sqrt().clamp_min(1e-6)
            resid = torch.tanh(debias / rho)
            logits = cos + self.source_dot_alpha * resid
            if vres_du is not None:
                # DEV §2.2.340 QCSR-VRA：有界对齐通道 γ·c_j，
                # c_j=<q̂,δu_j>∈[-1,1]；|logit|≤1+α+γ。
                vres_c = torch.matmul(
                    qn, vres_du.transpose(-2, -1).float())
                logits = logits + self.source_vres_align_gain * vres_c
            if attn_mask is not None:
                logits = logits.masked_fill(~attn_mask, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            pv = torch.matmul(probs, vf)
            if self.source_resid_gain > 0.0:
                # DEV §2.2.339 QCSR-RR（Lean DecoderSourceQueryReadResidualReadout）：
                # pv=m_attn=Σp_j v_j，v̄=有效 key 均值，r=pv-v̄=Σp_j(v_j-v̄)；
                # g=clip((RMS(r)-eps)/eps,0,1)，u=g·r/max(RMS(r),eps)，
                # msg=pv+β·u。保留均值路径；均匀 p 时 r=0 经死区门自动 no-op
                # （避免浮点舍入被 1/eps 放大）；逐样本/head 独立，B=1 可算，
                # 无 batch 统计/量化；RMS(u)≤1。
                mask_v = mask_f.transpose(-2, -1)
                vmean = (vf * mask_v).sum(dim=2, keepdim=True) / valid_count
                r = pv - vmean
                r_rms = r.pow(2).mean(dim=-1, keepdim=True).sqrt()
                gate = ((r_rms - 1e-6) / 1e-6).clamp(0.0, 1.0)
                u = r * (gate / r_rms.clamp_min(1e-6))
                pv = pv + self.source_resid_gain * u
            msg = pv.to(dtype=q.dtype)
        else:
            msg = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask)
            if raw_dot:
                # 拼接头维的 V 后半为零，取前半即原 h 维 message。
                msg = msg[..., : self.head_dim]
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
                 source_dot_alpha=0.0, source_dot_mode="bounded_debias",
                 source_resid_gain=0.0, source_vres_align_gain=0.0,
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
                                 content_alpha=source_content_alpha,
                                 source_dot_alpha=source_dot_alpha,
                                 source_dot_mode=source_dot_mode,
                                 source_resid_gain=source_resid_gain,
                                 source_vres_align_gain=source_vres_align_gain)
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
