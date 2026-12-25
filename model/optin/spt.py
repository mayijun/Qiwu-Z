"""无噪 Z 内状态路径输运（SPT）最小实现。

SPT 与主流加噪 Flow Matching 的区别：
  - 起点 z_0 是当前条件/观测确定的定点，不采样噪声；
  - 路径始终在 Z 内做确定性更新 z_{k+1} = z_k + Δ_k * v_θ(z_k, c, k)；
  - K（循环预算）与 Δ（单步步长）解耦并受控；
  - 终点由可选区域/共享约束损失决定，不强迫整条 Z 回归单点样本。

对话协议：不再使用 `align`/`edit` 这类任务专用特殊 token。文本主链复用标准
chat template（role/user/assistant + modality placeholder）。Z 是统一语义空间，
同一个 Z 点可由文本 decoder 或图像 decoder 读出，因此输出模态只决定 decoder，
不决定是否启用 SPT：文本输出同样可以从文本起始 Z 沿 SPT 到新的文本目标 Z，
图像输出也可能是纯读出/对齐。

当前主干默认包含可学习的**状态输运门控**：
  s_θ(z_0,c) → g_θ = σ(s_θ / T)，g_θ 作用于整条路径的步长；
  描述性对齐/已满足样本应学成 g≈0（恒等），编辑/改写/生成样本应学成 g≈1。
调用方仍可传入 ``active_mask`` 作为外部 oracle/调试旁路，它会与学习门控相乘；
``active_mask=0`` 时保持 ``z_final=z_0`` 且步长输出 0。门控由
``training/optin/spt_losses.py`` 的 gate 损失/残差伪标签监督，不依赖输出模态 token。

本模块只提供主干与结构约束；训练目标见 training/optin/spt_losses.py 的 spt_loss /
spt_gate_loss，设计边界见 docs/z-state-path-transport.md 与 math/dev.md §4.1.14。

自动 z0 门控（DEV §4.1.17，默认 `spt_input_mode=auto`）：对 query Z 与 reader Z
做逐样本有界凸组合 z0=(1-α)·z_query+α·z_reader（α=σ(MLP(pooled z_query, pooled z_reader))），
不依赖输出模态/目标信息，无 batch 统计；explicit query/reader 仅保留作模型检测/对照。
"""

import torch
import torch.nn as nn

from ..encoder import TransformerBlock, _ckpt
from ..representation import CrossModalReader


def _masked_token_mean(x, valid):
    """对 [B,L,D] 按 [B,L] bool mask 做 token 均值；空行返回与 x 相连的零。"""
    if valid is None:
        return x.mean(dim=1)
    mask = valid.to(device=x.device, dtype=torch.bool)
    if mask.ndim != 2 or tuple(mask.shape) != tuple(x.shape[:2]):
        raise ValueError(
            "valid 形状必须为 [B,L]，"
            f"收到 {tuple(mask.shape)}，x 形状 {tuple(x.shape)}")
    weight = mask.unsqueeze(-1).to(dtype=x.dtype)
    denom = weight.sum(dim=1).clamp_min(1.0)
    return (x * weight).sum(dim=1) / denom


def box_clamp(x, low, high):
    """坐标箱式投影 clamp(x, low, high)，对应 Lean T30_boxClamp。"""
    if low is None or high is None:
        raise ValueError("box_clamp 需要同时提供 low 与 high")
    low_t = torch.as_tensor(low, device=x.device, dtype=x.dtype)
    high_t = torch.as_tensor(high, device=x.device, dtype=x.dtype)
    return torch.minimum(torch.maximum(x, low_t), high_t)


def anchored_clamp(x, low, high, anchor, alpha):
    """锚定投影 clamp(alpha*x + (1-alpha)*anchor, low, high)，对应 Lean T24。"""
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("anchored_clamp alpha 必须在 [0,1]")
    a = float(alpha)
    anchor_t = torch.as_tensor(anchor, device=x.device, dtype=x.dtype)
    return box_clamp(a * x + (1.0 - a) * anchor_t, low, high)


class SPTStatePath(nn.Module):
    """条件化共享 block 的无噪状态路径输运主干。

    ``forward`` 返回 dict：
      - ``z_final``: [B,L,D] 终点；
      - ``trajectory``: [K,B,L,D] 每步之后的路径状态；
      - ``step_sizes``: [K,B] 每步受控步长 Δ_k（含学习门控与 active_mask）；
      - ``step_energy``: [K,B] 每步路径能量 0.5·Δ_k·mean‖v_k‖²；
      - ``stop_logits`` / ``stop_probs``: [K,B] 停止头与概率；
      - ``gate_logits`` / ``gate_probs`` / ``gate_hard``: [B] 可学习输运门控。

    ``steps`` 可为 0（恒等路径，对应 S0 反射/零位移）到 ``max_steps``。
    ``z_0`` 必须由调用方给定；本模块不生成随机起点，也不向 Z 注入噪声。
    """

    def __init__(
        self,
        dim,
        depth,
        heads,
        mlp_ratio=4.0,
        grad_checkpoint=False,
        cond_heads=None,
        max_steps=4,
        step_min=0.05,
        step_max=1.0,
        stop_threshold=0.5,
        gate_enabled=True,
        gate_temperature=1.0,
        gate_init_bias=0.0,
        z0_blend=False,
    ):
        super().__init__()
        dim = int(dim)
        depth = int(depth)
        heads = int(heads)
        max_steps = int(max_steps)
        if dim < 1 or depth < 1 or heads < 1:
            raise ValueError("SPTStatePath dim/depth/heads 必须 >=1")
        if max_steps < 1:
            raise ValueError("SPTStatePath max_steps 必须 >=1")
        if not (0.0 <= float(step_min) <= float(step_max)):
            raise ValueError("SPTStatePath 需要 0 <= step_min <= step_max")
        if not (0.0 <= float(stop_threshold) <= 1.0):
            raise ValueError("SPTStatePath stop_threshold 必须在 [0,1]")
        if float(gate_temperature) <= 0.0:
            raise ValueError("SPTStatePath gate_temperature 必须 >0")
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.max_steps = max_steps
        self.step_min = float(step_min)
        self.step_max = float(step_max)
        self.stop_threshold = float(stop_threshold)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.gate_enabled = bool(gate_enabled)
        self.gate_temperature = float(gate_temperature)
        self.z0_blend = bool(z0_blend)

        # [step_fraction, remaining_fraction] → 逐样本步骤调制向量。
        self.step_embed = nn.Sequential(
            nn.Linear(2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.cond_reader = CrossModalReader(
            dim,
            heads if cond_heads is None else int(cond_heads),
            mlp_ratio=mlp_ratio,
            grad_checkpoint=grad_checkpoint,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

        # 小非零初始化方向头；前向逐 token 单位化，使 Δ_k 严格是 L2 步长
        # （方向与步长解耦，§4.1.14 T41；否则仅约束 Δ_k 不能约束位移幅度）。
        self.direction_head = nn.Linear(dim, dim)
        nn.init.normal_(self.direction_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.direction_head.bias)

        self.step_head = nn.Sequential(nn.SiLU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.step_head[-1].weight)
        nn.init.zeros_(self.step_head[-1].bias)

        self.stop_head = nn.Sequential(nn.SiLU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.stop_head[-1].weight)
        nn.init.zeros_(self.stop_head[-1].bias)

        # 状态输运门控：仅依赖 z0 与条件 c 的池化摘要，不依赖输出模态。
        self.gate_norm = None
        self.gate_cond_proj = None
        self.gate_head = None
        if self.gate_enabled:
            self.gate_norm = nn.LayerNorm(dim)
            self.gate_cond_proj = nn.Linear(dim, dim, bias=False)
            self.gate_head = nn.Sequential(nn.SiLU(), nn.Linear(dim, 1))
            nn.init.normal_(self.gate_cond_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.gate_head[-1].weight, mean=0.0, std=0.02)
            nn.init.constant_(self.gate_head[-1].bias, float(gate_init_bias))

        # DEV §4.1.17 自动 z0 凸组合门控：只在 auto 模式创建（显式 query/reader 诊断
        # 不建该模块，保持历史固定模式 key/参数数；默认关闭时不建任何参数）。
        self.z0_gate = None
        if self.z0_blend:
            self.z0_gate = nn.Sequential(
                nn.Linear(2 * dim, dim),
                nn.SiLU(),
                nn.Linear(dim, 1),
            )
            # 末层零初始化 ⇒ α=σ(0)=0.5；两输入对称起点，训练可学向任一端点。
            nn.init.zeros_(self.z0_gate[-1].weight)
            nn.init.zeros_(self.z0_gate[-1].bias)

    def _compute_gate(self, z0, c, target_valid_bool, source_valid):
        b = z0.shape[0]
        if not self.gate_enabled:
            zeros = z0.new_zeros(b)
            ones = z0.new_ones(b)
            return zeros, ones, ones > 0
        pooled_z = _masked_token_mean(z0, target_valid_bool)
        if c is not None:
            pooled_c = _masked_token_mean(c, source_valid)
            gate_in = pooled_z + self.gate_cond_proj(pooled_c.to(dtype=pooled_z.dtype))
        else:
            gate_in = pooled_z
        gate_hidden = self.gate_norm(gate_in)
        gate_logits = self.gate_head(gate_hidden).squeeze(-1) / self.gate_temperature
        gate_probs = torch.sigmoid(gate_logits)
        gate_hard = gate_logits > 0.0
        return gate_logits, gate_probs, gate_hard

    def _step_embedding(self, k, steps, batch, device, dtype):
        frac = (float(k) + 1.0) / float(steps)
        weight = self.step_embed[-1].weight
        feat = torch.tensor(
            [frac, 1.0 - frac], device=device, dtype=weight.dtype
        ).unsqueeze(0).expand(batch, -1)
        return self.step_embed(feat).to(dtype=dtype)

    def forward(
        self,
        z0,
        c=None,
        steps=None,
        source_valid=None,
        target_valid=None,
        active_mask=None,
        z0_alt=None,
    ):
        if z0.ndim != 3:
            raise ValueError(f"SPT z0 形状必须为 [B,L,D]，收到 {tuple(z0.shape)}")
        if steps is None:
            steps = self.max_steps
        steps = int(steps)
        if steps < 0 or steps > self.max_steps:
            raise ValueError(
                f"SPT steps 必须在 [0,{self.max_steps}]，收到 {steps}")
        b, l, d = z0.shape
        if d != self.dim:
            raise ValueError(f"SPT 输入最后一维 {d} 与 dim={self.dim} 不一致")
        target_valid_bool = None
        if target_valid is not None:
            target_valid_bool = target_valid.to(device=z0.device, dtype=torch.bool)
            if target_valid_bool.ndim != 2 or tuple(target_valid_bool.shape) != (b, l):
                raise ValueError(
                    "SPT target_valid 形状必须为 [B,L]，"
                    f"收到 {tuple(target_valid_bool.shape)}")
        # DEV §4.1.17：逐样本 z0 凸组合 α=σ(MLP(pooled zq, pooled zr))。
        z0_eff = z0
        z0_alpha = None
        if z0_alt is not None:
            if not self.z0_blend:
                raise ValueError(
                    "显式 spt_input_mode=query/reader 不接受 z0_alt；"
                    "自动 z0 门控需构造时 z0_blend=True")
            z0_alt = z0_alt.to(device=z0.device, dtype=z0.dtype)
            if tuple(z0_alt.shape) != tuple(z0.shape):
                raise ValueError(
                    "SPT z0_alt 形状必须与 z0 一致，"
                    f"收到 {tuple(z0_alt.shape)} vs {tuple(z0.shape)}")
            pooled_q = _masked_token_mean(z0, target_valid_bool)
            pooled_r = _masked_token_mean(z0_alt, target_valid_bool)
            gate_in = torch.cat([pooled_q, pooled_r], dim=-1)
            _gdt = self.z0_gate[0].weight.dtype
            alpha_logit = self.z0_gate(gate_in.to(dtype=_gdt))
            z0_alpha = torch.sigmoid(alpha_logit).to(dtype=z0.dtype)
            z0_eff = (1.0 - z0_alpha.unsqueeze(-1)) * z0 + z0_alpha.unsqueeze(-1) * z0_alt
        active = None
        if active_mask is not None:
            a = active_mask if torch.is_tensor(active_mask) else torch.as_tensor(active_mask)
            a = a.to(device=z0.device, dtype=z0.dtype)
            if a.ndim == 1 and a.shape[0] == b:
                a = a.view(b, 1, 1)
            elif a.ndim == 2 and tuple(a.shape) == (b, 1):
                a = a.view(b, 1, 1)
            elif a.ndim != 3 or tuple(a.shape) != (b, 1, 1):
                raise ValueError(
                    "SPT active_mask 形状必须为 [B]/[B,1]/[B,1,1]，"
                    f"收到 {tuple(a.shape)}")
            active = a

        gate_logits, gate_probs, gate_hard = self._compute_gate(
            z0_eff, c, target_valid_bool, source_valid)
        gate_eff = gate_probs
        if active is not None:
            gate_eff = gate_eff * active.view(b)

        if steps == 0:
            return {
                "z_final": z0_eff,
                "trajectory": z0.new_empty((0, b, l, d)),
                "step_sizes": z0.new_empty((0, b), dtype=torch.float32),
                "step_energy": z0.new_empty((0, b), dtype=torch.float32),
                "stop_logits": z0.new_empty((0, b), dtype=torch.float32),
                "stop_probs": z0.new_empty((0, b), dtype=torch.float32),
                "gate_logits": gate_logits,
                "gate_probs": gate_probs,
                "gate_hard": gate_hard,
                "z0_eff": z0_eff,
                "z0_alpha": z0_alpha,
            }

        z = z0_eff
        trajectory = []
        step_sizes = []
        step_energies = []
        stop_logits = []
        valid_mask = None
        if target_valid_bool is not None:
            valid_mask = target_valid_bool.unsqueeze(-1).to(dtype=z.dtype)
        update_mask = None
        if target_valid_bool is not None:
            update_mask = target_valid_bool.unsqueeze(-1).to(dtype=z.dtype)

        for k in range(steps):
            cond = None
            if c is not None:
                cond = self.cond_reader(z, c, source_valid=source_valid)
            h = z if cond is None else z + cond
            step_emb = self._step_embedding(
                k, steps, b, z.device, z.dtype).unsqueeze(1)
            h = h + step_emb
            for blk in self.blocks:
                h = _ckpt(
                    blk,
                    h,
                    target_valid_bool,
                    enabled=self.grad_checkpoint,
                    training=self.training,
                )
            h = self.norm(h)
            direction = self.direction_head(h)
            # 方向逐 token 单位化：||direction||_2 = 1（零向量保持 0）。
            # 配合 scalar step Δ_k ∈ [step_min, step_max]，单步位移范数 = Δ_k，
            # 与 §4.1.14 T41 / docs §8 的“方向与步长解耦、Δ 是有界步长”一致。
            direction = torch.nn.functional.normalize(
                direction, p=2, dim=-1, eps=1e-6)
            pooled = _masked_token_mean(h, target_valid_bool)
            raw_step = self.step_head(pooled).squeeze(-1)
            delta = self.step_min + (self.step_max - self.step_min) * torch.sigmoid(raw_step)
            stop_logit = self.stop_head(pooled).squeeze(-1)
            # 门控关闭（门控概率/外部 active=0）时步长与路径能量严格为 0。
            delta = delta * gate_eff
            update = delta.view(b, 1, 1) * direction
            if update_mask is not None:
                update = update_mask * update
            if valid_mask is not None:
                denom = valid_mask.sum(dim=1).clamp_min(1.0)
                dir_sq = (direction.pow(2).sum(-1) * valid_mask.squeeze(-1)).sum(dim=1) / denom
            else:
                dir_sq = direction.pow(2).sum(-1).mean(dim=1)
            step_energy = 0.5 * delta * dir_sq
            z = z + update
            trajectory.append(z)
            step_sizes.append(delta)
            step_energies.append(step_energy)
            stop_logits.append(stop_logit)

        stop_logits_t = torch.stack(stop_logits, dim=0)
        return {
            "z_final": z,
            "trajectory": torch.stack(trajectory, dim=0),
            "step_sizes": torch.stack(step_sizes, dim=0),
            "step_energy": torch.stack(step_energies, dim=0),
            "stop_logits": stop_logits_t,
            "stop_probs": torch.sigmoid(stop_logits_t),
            "gate_logits": gate_logits,
            "gate_probs": gate_probs,
            "gate_hard": gate_hard,
            "z0_eff": z0_eff,
            "z0_alpha": z0_alpha,
        }
