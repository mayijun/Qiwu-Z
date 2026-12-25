"""解码器：共享 Z → 图像 / 文本（math.md §4）。

两个解码器都接收同一形状的潜 token [B,L,d]：图像 token 与文本 token 都走它们，
这正是「硬对齐 / 双向重建」能把两个模态焊在同一坐标系的原因。
"""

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
                 content_line=False, content_alpha=0.5, value_residual=False,
                 key_residual=False, key_mix=False, cos_gate=False,
                 orthogonal_frame=False):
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
        # DEV §2.2.290 DSVR（默认 False）：仅对直连源 cross-attention 的 value
        # 按有效源 token 去均值，移除 query/权重无关的均值消息；K 仍读完整源，
        # reader 与 CE 源保持完整 Z。无新参数/state，关闭逐位不变。
        self.value_residual = bool(value_residual)
        # DEV §2.2.291 DSKR（默认 False）：仅对直连源 cross-attention 的 key
        # 按有效源 token 去均值；V/reader/CE 源保持完整 Z。cosine 归一化下
        # 改变注意力路由为平移不变残差方向；无新参数/state，关闭逐位不变。
        self.key_residual = bool(key_residual)
        # DEV §2.2.292 LARM-SCA（默认 False）：逐头可学习凸混合完整 K 路由与
        # 去均值残差 K 路由；V 始终读完整 Z（混合权重是概率凸组合，V 均值系数
        # 恒为 1）。余弦注意力下由每头 gate logit 端到端学习路由比例；新增 H 个
        # 参数，关闭时不创建、路径逐位不变。
        self.key_mix = bool(key_mix)
        if self.key_mix:
            if self.qk_norm != "cosine":
                raise ValueError("key_mix 需要 qk_norm='cosine'")
            if self.value_residual or self.key_residual:
                raise ValueError(
                    "key_mix 与 value_residual/key_residual 互斥")
            self.key_mix_logits = nn.Parameter(torch.zeros(self.heads))
        else:
            self.key_mix_logits = None
        # DEV §2.2.293 CAG-SM（默认 False）：逐 token 余弦对齐门
        # g_t = 2*sigmoid(a*cos(h_t,m_t)+b)，a=b=0 时 g=1 精确恒等基线；
        # 仅缩放 out_proj 后的源消息幅度，不改 K/V/注意力权重；新增 2 个标量。
        self.cos_gate = bool(cos_gate)
        if self.cos_gate:
            if self.qk_norm != "cosine":
                raise ValueError("cos_gate 需要 qk_norm='cosine'")
            if not self.bound_out_unit:
                raise ValueError("cos_gate 需要 bound_out_unit=True")
            if (self.value_residual or self.key_residual or self.key_mix
                    or self.content_line or self.bounded_linear
                    or self.bound_out_norm or self.msg_ratio_cap > 0.0):
                raise ValueError(
                    "cos_gate 与 DSVR/DSKR/LARM/content_line/msg cap/"
                    "bounded_linear/bound_out_norm 互斥")
            self.cos_gate_logits = nn.Parameter(torch.zeros(2))
        else:
            self.cos_gate_logits = None
        if self.content_line and not (0.0 <= self.content_alpha <= 1.0):
            raise ValueError("content_alpha 必须在 [0,1] 内")
        # DEV §2.2.296 CCOSF（默认 False）：消息与固定 gate 之间的逐 token
        # 块对角正交帧 R(θ_t)，θ_t=<W,h_t>；W 零初始化、base lr 组；严格保范。
        self.orthogonal_frame = bool(orthogonal_frame)
        if self.orthogonal_frame:
            if self.qk_norm != "cosine" or not self.bound_out_unit:
                raise ValueError("orthogonal_frame 需要 qk_norm='cosine' 且 bound_out_unit=True")
            if (self.cos_gate or self.value_residual or self.key_residual
                    or self.key_mix or self.content_line
                    or self.bounded_linear or self.bound_out_norm
                    or self.msg_ratio_cap > 0.0):
                raise ValueError(
                    "orthogonal_frame 与 CAG/DSVR/DSKR/LARM/content_line/"
                    "bounded_linear/bound_out_norm/msg_ratio_cap 互斥")
            if self.dim < 2:
                raise ValueError("orthogonal_frame 需要 dim>=2")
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
        if self.orthogonal_frame:
            self.orthogonal_frame_rank = self.dim // 2
            self.orthogonal_frame_weight = nn.Parameter(
                torch.zeros(self.orthogonal_frame_rank, self.dim))
        else:
            self.orthogonal_frame_rank = 0
            self.orthogonal_frame_weight = None

    def _key_mix_message(self, q, k, v, source_valid, B, L, Ls):
        """LARM-SCA：完整 K 与有效 token 去均值残差 K 的逐头凸混合消息。

        q/k/v 已按头 reshape：q [B,H,L,d_h]，k/v [B,H,Ls,d_h]。两支权重均为
        softmax 概率分布，按每头 `alpha_h=sigmoid(logit_h)` 做凸混合；V 读完整
        源，故任意 alpha 下消息 = V 均值 + 加权零和残差（Lean
        DecoderSourceKeyMix.mixed_message_preserves_value_mean）。
        """
        if source_valid is None:
            sv = None
            has_source = torch.ones(B, dtype=torch.bool, device=q.device)
            attn_mask = None
        else:
            sv = source_valid.to(device=q.device, dtype=torch.bool)
            if sv.dim() == 1:
                sv = sv.unsqueeze(0).expand(B, -1)
            if sv.shape != (B, Ls):
                raise ValueError(
                    f"source_valid 形状 {tuple(sv.shape)} 与 source 前两维 {(B, Ls)} 不符")
            has_source = sv.any(dim=1)
            safe = torch.where(has_source.unsqueeze(1), sv, torch.ones_like(sv))
            attn_mask = safe.unsqueeze(1).unsqueeze(1)
        # K 投影按有效源 token 去均值（与 §2.2.291 DSKR 相同边界）；V 完整。
        k_flat = k.transpose(1, 2).contiguous().view(B, Ls, self.dim).float()
        if sv is None:
            k_mean = k_flat.mean(dim=1, keepdim=True)
        else:
            w = sv.to(dtype=k_flat.dtype).unsqueeze(-1)
            k_mean = (k_flat * w).sum(dim=1, keepdim=True) / w.sum(
                dim=1, keepdim=True).clamp_min(1.0)
        k_res = (k_flat - k_mean).view(
            B, Ls, self.heads, self.head_dim).transpose(1, 2).to(dtype=k.dtype)
        qn = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        qn = (qn * (self.head_dim ** 0.5)).to(dtype=q.dtype)
        k_full_n = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(dtype=k.dtype)
        k_res_n = F.normalize(k_res.float(), p=2, dim=-1, eps=1e-6).to(dtype=k.dtype)
        msg_full = F.scaled_dot_product_attention(
            qn, k_full_n, v, attn_mask=attn_mask)
        msg_res = F.scaled_dot_product_attention(
            qn, k_res_n, v, attn_mask=attn_mask)
        alpha = torch.sigmoid(self.key_mix_logits.float()).to(
            dtype=msg_full.dtype).view(1, self.heads, 1, 1)
        msg = (1.0 - alpha) * msg_full + alpha * msg_res
        return msg.transpose(1, 2).contiguous().view(B, L, self.dim), has_source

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
        if self.value_residual:
            # §2.2.290 DSVR：只在 V 投影后减有效源 token 均值（含 bias 常数项），
            # K/注意力权重与 reader/CE 源路径不变；全 invalid 行均值置零且后续
            # has_source 掩码使 message=0。
            vf = v.float()
            if source_valid is None:
                v_mean = vf.mean(dim=1, keepdim=True)
            else:
                sv_v = source_valid.to(device=v.device, dtype=torch.bool)
                if sv_v.dim() == 1:
                    sv_v = sv_v.unsqueeze(0).expand(B, -1)
                if sv_v.shape != (B, Ls):
                    raise ValueError(
                        f"source_valid 形状 {tuple(sv_v.shape)} 与 source 前两维 {(B, Ls)} 不符")
                wv = sv_v.to(dtype=vf.dtype).unsqueeze(-1)
                v_mean = (vf * wv).sum(dim=1, keepdim=True) / wv.sum(
                    dim=1, keepdim=True).clamp_min(1.0)
            v = (vf - v_mean).to(dtype=v.dtype)
        if self.key_residual:
            # §2.2.291 DSKR：只在 K 投影后减有效源 token 均值（含 bias 常数项），
            # V/注意力权重之外路径及 reader/CE 源不变；全 invalid 行均值置零且
            # 后续 has_source 掩码使 message=0。
            kf = k.float()
            if source_valid is None:
                k_mean = kf.mean(dim=1, keepdim=True)
            else:
                sv_k = source_valid.to(device=k.device, dtype=torch.bool)
                if sv_k.dim() == 1:
                    sv_k = sv_k.unsqueeze(0).expand(B, -1)
                if sv_k.shape != (B, Ls):
                    raise ValueError(
                        f"source_valid 形状 {tuple(sv_k.shape)} 与 source 前两维 {(B, Ls)} 不符")
                wk = sv_k.to(dtype=kf.dtype).unsqueeze(-1)
                k_mean = (kf * wk).sum(dim=1, keepdim=True) / wk.sum(
                    dim=1, keepdim=True).clamp_min(1.0)
            k = (kf - k_mean).to(dtype=k.dtype)
        k = k.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        if self.key_mix:
            msg, has_source = self._key_mix_message(
                q, k, v, source_valid, B, L, Ls)
        else:
            if self.qk_norm == "cosine":
                # DEV §2.2.212 / C652：逐头逐 token ℓ₂ 归一化，logits=cos(q,k)∈[-1,1]
                # （Lean CosineSourceAttention；乘回 sqrt(head_dim) 抵消 SDPA 默认缩放）。
                q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(q.dtype)
                k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(k.dtype)
                q = (q.float() * (self.head_dim ** 0.5)).to(q.dtype)
            if self.bounded_linear:
                # DEV §2.2.216 / C655：V 逐头逐 token 无仿射 RMSNorm（RMS≤1）。
                vf = v.float()
                rms = vf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                v = (vf / rms).to(dtype=v.dtype)
            if source_valid is None:
                attn_mask = None
                has_source = torch.ones(B, dtype=torch.bool, device=h.device)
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
            msg = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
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
        if self.cos_gate:
            # §2.2.293：a=b=0 时 z=0, 2*sigmoid(0)=1, 逐位退化为基线消息；
            # cosine 只作门控特征，消息方向不变，正门 g∈(0,2) 不翻转方向。
            cos_hm = F.cosine_similarity(
                h.float(), msg.float(), dim=-1, eps=1e-6)
            z_gate = (self.cos_gate_logits[0].float() * cos_hm
                      + self.cos_gate_logits[1].float())
            gate_tok = 2.0 * torch.sigmoid(z_gate)
            msg = (msg.float() * gate_tok.unsqueeze(-1)).to(dtype=msg.dtype)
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
        if self.orthogonal_frame:
            msg = apply_source_orthogonal_frame(
                msg, h, self.orthogonal_frame_weight)
        return h + self.gate.to(dtype=h.dtype) * msg


def apply_source_orthogonal_frame(msg, h, W):
    """DEV §2.2.296 CCOSF：逐 token 块对角正交帧 m_eff=R(θ_t)m_t，θ_t=<w_k,h_t>。

    W∈R^{r×d}（r=floor(d/2)），固定通道配对；前半 2r 通道按对旋转，奇数尾通道原样。
    在 fp32 计算 θ/cos/sin 与旋转，返回消息原 dtype；实算术下严格保范且 R(0)=I。
    """
    B, L, d = msg.shape
    r = int(W.shape[0])
    if r <= 0:
        return msg
    m_f = msg.float()
    theta = F.linear(h.float(), W.float())  # [B,L,r]
    c = torch.cos(theta)
    s = torch.sin(theta)
    pairs = m_f[..., : 2 * r].reshape(B, L, r, 2)
    x = pairs[..., 0]
    y = pairs[..., 1]
    rot = torch.stack((x * c - y * s, x * s + y * c), dim=-1).reshape(
        B, L, 2 * r)
    if 2 * r < d:
        rot = torch.cat((rot, m_f[..., 2 * r:]), dim=-1)
    return rot.to(dtype=msg.dtype)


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
                 query_center_tokens=False, source_value_residual=False,
                 source_key_residual=False, source_key_mix=False,
                 source_cos_gate=False, source_orthogonal_frame=False):
        super().__init__()
        self.query_center_tokens = bool(query_center_tokens)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.decoder = build_backbone(backbone, dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint)
        self.head = nn.Linear(dim, vocab_size)
        # DEV §2.2.194：可选 reader Z 残差直通（α=0 时逐位旧路径）。
        self.source_skip = float(source_skip)
        # DEV §4.1.15：源条件 AdaLN 模块由 MJEPA 顶层注册（参数位于 model.parameters()
        # 尾部，便于旧 ckpt resume 前缀保留）；此处只保存非 Module 引用列表。
        self._source_adaln_ref = None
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
                                 value_residual=source_value_residual,
                                 key_residual=source_key_residual,
                                 key_mix=source_key_mix,
                                 cos_gate=source_cos_gate,
                                 orthogonal_frame=source_orthogonal_frame)
            if bool(source_cross_attn) else None)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _apply_source_skip(self, h, z):
        if self.source_skip == 0.0:
            return h
        return h + self.source_skip * z.to(dtype=h.dtype)

    def _source_adaln_mods(self, source, source_valid):
        ref = getattr(self, "_source_adaln_ref", None)
        if ref is None or source is None:
            return None
        if source_valid is None:
            summary = source.mean(dim=1)
        else:
            w = source_valid.to(dtype=source.dtype).unsqueeze(-1)
            summary = (source * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        return ref[0](summary)

    def _decoder_with_block_source(self, x, valid, mods, source, source_valid, ref):
        """按 decoder 现有 block 顺序逐层执行，并在每层后施加 MLSR 残差。"""
        reread = ref[0]
        blocks = self.decoder.blocks
        if len(blocks) != len(reread.block_sca):
            raise ValueError(
                f"MLSR block 数 {len(reread.block_sca)} 与 decoder blocks "
                f"{len(blocks)} 不一致")
        for i, block in enumerate(blocks):
            if mods is not None and i < len(mods):
                u = _ckpt(block, x, valid, mods[i],
                          enabled=self.decoder.grad_checkpoint,
                          training=self.training)
            else:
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
            mods = self._source_adaln_mods(source, source_valid)
            reread_ref = getattr(self, "_block_source_attn_ref", None)
            if reread_ref is not None:
                h = self._decoder_with_block_source(
                    zq + pos, valid, mods, source, source_valid, reread_ref)
            elif mods is None:
                h = self.decoder(zq + pos, valid=valid)
            else:
                h = self.decoder(zq + pos, valid=valid, mods=mods)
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
