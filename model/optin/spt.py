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

import math

import torch
import torch.nn as nn

from ..encoder import TransformerBlock, _ckpt
from ..representation import CrossModalReader
from .geometry import is_identity_metric, is_spd_metric, metric_quad, normalize_metric


def _bundle_field(bundle, name, default=None):
    """兼容 GateBundle 与 dict 的字段读取。"""
    if bundle is None:
        return default
    if isinstance(bundle, dict):
        return bundle.get(name, default)
    return getattr(bundle, name, default)


def _bundle_valid(bundle):
    """GateBundle 是否可消费；缺失/无效 bundle 一律 fail-closed 不读取其字段。"""
    if bundle is None:
        return False
    return bool(_bundle_field(bundle, "valid", False))


def _broadcast_online_feature(value, b, l, device, dtype):
    """把 OnlineStats 标量/逐样本/逐 token 字段广播为 [B,L,1]；非法返回 None。"""
    if value is None:
        return None, True
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    v = value.to(device=device, dtype=dtype)
    if not bool(torch.isfinite(v).all()):
        return None, False
    if v.ndim == 0:
        v = v.view(1, 1, 1).expand(b, l, 1)
    elif v.ndim == 1:
        if v.shape[0] == b:
            v = v.view(b, 1, 1).expand(b, l, 1)
        elif v.shape[0] == l:
            v = v.view(1, l, 1).expand(b, l, 1)
        elif v.shape[0] == 1:
            v = v.view(1, 1, 1).expand(b, l, 1)
        else:
            return None, False
    elif v.ndim == 2:
        if tuple(v.shape) == (b, l):
            v = v.unsqueeze(-1)
        elif tuple(v.shape) == (b, 1):
            v = v.unsqueeze(-1).expand(b, l, 1)
        elif tuple(v.shape) == (1, l):
            v = v.unsqueeze(0).expand(b, l, 1)
        elif tuple(v.shape) == (1, 1):
            v = v.view(1, 1, 1).expand(b, l, 1)
        else:
            return None, False
    elif v.ndim == 3:
        if tuple(v.shape) == (b, l, 1):
            pass
        elif tuple(v.shape) == (1, 1, 1):
            v = v.expand(b, l, 1)
        else:
            return None, False
    else:
        return None, False
    return v, True


def _parse_online_stats(stats, b, l, d, device, dtype):
    """校验并广播目标 OnlineStats；任何字段非法时 fail-closed 返回无效。"""
    invalid = (False, None, None, 0.0, None)
    if stats is None or not bool(_bundle_field(stats, "valid", False)):
        return invalid
    try:
        anneal = float(_bundle_field(stats, "anneal", 0.0))
        n_eff = float(_bundle_field(stats, "n_eff", 0.0))
    except (TypeError, ValueError):
        return invalid
    if not math.isfinite(anneal) or not (0.0 <= anneal <= 1.0):
        return invalid
    if not math.isfinite(n_eff) or n_eff < 0.0:
        return invalid
    residual, ok = _broadcast_online_feature(
        _bundle_field(stats, "residual", None), b, l, device, dtype)
    if not ok:
        return invalid
    if residual is not None and bool((residual < 0.0).any()):
        return invalid
    predictability, ok = _broadcast_online_feature(
        _bundle_field(stats, "predictability", None), b, l, device, dtype)
    if not ok:
        return invalid
    if predictability is not None and (
            bool((predictability < 0.0).any())
            or bool((predictability > 1.0).any())):
        return invalid
    metric = None
    metric_raw = _bundle_field(stats, "metric", None)
    if metric_raw is not None:
        if not is_spd_metric(metric_raw, dim=d):
            return invalid
        m = metric_raw if torch.is_tensor(metric_raw) else torch.as_tensor(metric_raw)
        if m.ndim == 3 and m.shape[0] not in (1, b):
            return invalid
        if m.numel() > 0:
            metric = m.detach().to(device=device, dtype=dtype)
            if is_identity_metric(metric, d):
                metric = None
    if residual is None and predictability is None and metric is None:
        return invalid
    if (residual is not None or predictability is not None) and n_eff <= 0.0:
        return invalid
    return True, residual, predictability, anneal, metric


def _bundle_token_mask(bundle, name, b, l, device, dtype):
    """把 GateBundle 的 [B,L]/[B,L,1] token 分数转成 [B,L,1] 浮点 mask。"""
    m = _bundle_field(bundle, name)
    if m is None:
        return None
    if not torch.is_tensor(m):
        m = torch.as_tensor(m)
    m = m.to(device=device, dtype=dtype)
    if m.ndim == 0:
        return m.view(1, 1, 1).expand(b, l, 1)
    if m.ndim == 2:
        if tuple(m.shape) != (b, l):
            raise ValueError(
                f"GateBundle {name} 形状必须为 [{b},{l}]/[B,L,1]，收到 {tuple(m.shape)}")
        return m.unsqueeze(-1)
    if m.ndim == 3 and tuple(m.shape) == (b, l, 1):
        return m
    raise ValueError(
        f"GateBundle {name} 形状必须为 [{b},{l}]/[B,L,1]，收到 {tuple(m.shape)}")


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
        step_param="sigmoid",
        stop_threshold=0.5,
        gate_enabled=True,
        gate_temperature=1.0,
        gate_init_bias=0.0,
        z0_blend=False,
        three_way_router=False,
        private_reader=False,
        soft_modulation=False,
        soft_mod_init_bias=2.0,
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
        if str(step_param) not in ("sigmoid", "linear"):
            raise ValueError("SPTStatePath step_param 仅支持 sigmoid|linear")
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
        self.step_param = str(step_param)
        self.stop_threshold = float(stop_threshold)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.gate_enabled = bool(gate_enabled)
        self.gate_temperature = float(gate_temperature)
        self.z0_blend = bool(z0_blend)
        self.three_way_router = bool(three_way_router)
        self.private_reader_enabled = bool(private_reader)
        self.soft_modulation_enabled = bool(soft_modulation)
        if self.soft_modulation_enabled and (
                self.three_way_router or self.private_reader_enabled):
            raise ValueError(
                "SPT soft_modulation 与旧 three_way_router/private_reader 消融互斥")
        if not math.isfinite(float(soft_mod_init_bias)):
            raise ValueError("SPT soft_mod_init_bias 必须为有限数")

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
        self.private_reader = None
        if self.private_reader_enabled:
            self.private_reader = CrossModalReader(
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
        self.reset_step_head()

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

        # 两模态接口：三路 soft router（shared/private/free）；默认关闭不建参数。
        self.router_head = None
        if self.three_way_router:
            self.router_head = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.SiLU(),
                nn.Linear(dim, 3),
            )
            nn.init.normal_(self.router_head[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.router_head[-1].bias)

        # DEV §2.2.311 目标接口：统一连续软调制 m=1-η·σ(-a)，不预分角色。
        self.soft_mod_head = None
        if self.soft_modulation_enabled:
            self.soft_mod_head = nn.Sequential(
                nn.LayerNorm(dim + 3),
                nn.Linear(dim + 3, dim),
                nn.SiLU(),
                nn.Linear(dim, 1),
            )
            nn.init.zeros_(self.soft_mod_head[-1].weight)
            nn.init.constant_(self.soft_mod_head[-1].bias, float(soft_mod_init_bias))

    def reset_step_head(self):
        """DEV §2.2.319：按当前 step_param 重置步长头（sigmoid bias=0；linear bias=盒中点）。"""
        nn.init.zeros_(self.step_head[-1].weight)
        if self.step_param == "linear":
            nn.init.constant_(
                self.step_head[-1].bias,
                0.5 * (self.step_min + self.step_max))
        else:
            nn.init.zeros_(self.step_head[-1].bias)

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
        c_private=None,
        private_valid=None,
        pgsa_bundle=None,
        metric=None,
        metric_mode="none",
        online_stats=None,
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
        if c_private is not None and self.private_reader is None:
            raise ValueError(
                "SPT 传入 c_private 需要构造时 private_reader=True")
        metric_mode = str(metric_mode or "none")
        if metric_mode not in ("none", "g_r"):
            raise ValueError(
                f"SPT metric_mode 只支持 none|g_r，收到 {metric_mode}")
        target_mode = self.soft_mod_head is not None
        bundle_valid = False if target_mode else _bundle_valid(pgsa_bundle)
        stats_valid, online_res, online_pred, online_eta, online_metric = (
            _parse_online_stats(online_stats, b, l, d, z0.device, z0.dtype)
            if target_mode else (False, None, None, 0.0, None))
        if metric_mode == "g_r":
            # g_r 模式只消费有效接口的度量；显式 metric 参数优先（供直接调用/测试）。
            if metric is not None:
                metric_eff = metric
            elif target_mode and stats_valid and online_metric is not None:
                metric_eff = online_metric
            elif bundle_valid:
                metric_eff = _bundle_field(pgsa_bundle, "metric", None)
            else:
                metric_eff = None
        else:
            # none 模式严格固定 G_r=I：接口 metric 与显式 metric 参数均不消费。
            metric_eff = None
        if metric_eff is not None and is_identity_metric(metric_eff, d):
            metric_eff = None
        # 无效 bundle 不消费任何 token 分数；有效 bundle 才启用两模态路由掩码。
        token_shared = None
        token_private = None
        token_free = None
        if bundle_valid:
            token_shared = _bundle_token_mask(
                pgsa_bundle, "token_shared", b, l, z0.device, z0.dtype)
            token_private = _bundle_token_mask(
                pgsa_bundle, "token_private", b, l, z0.device, z0.dtype)
            token_free = _bundle_token_mask(
                pgsa_bundle, "token_free", b, l, z0.device, z0.dtype)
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
                "router_probs": (
                    z0.new_empty((0, b, l, 3)) if self.router_head is not None else None),
                "soft_modulation": (
                    z0.new_empty((0, b, l, 1)) if target_mode else None),
                "online_stats_valid": bool(stats_valid),
            }

        z = z0_eff
        trajectory = []
        step_sizes = []
        step_energies = []
        stop_logits = []
        router_steps = []
        soft_mod_steps = []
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
            if self.private_reader is not None and c_private is not None:
                pcond = self.private_reader(
                    z, c_private, source_valid=private_valid)
                cond = pcond if cond is None else cond + pcond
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
            # 方向逐 token 单位化：G_r=I 时退化为 ||direction||_2 = 1；
            # 非单位度量时按 G_r-范数单位化，Δ_k 为 G_r-步长（T41 推广）。
            direction = normalize_metric(direction, metric_eff, eps=1e-6)
            update_weight = None
            if self.router_head is not None:
                router_logits = self.router_head(h)
                router_probs = torch.softmax(router_logits, dim=-1)
                if token_shared is not None:
                    router_probs = router_probs.clone()
                    router_probs[..., 0:1] = router_probs[..., 0:1] * token_shared
                if token_private is not None:
                    if token_shared is None:
                        router_probs = router_probs.clone()
                    router_probs[..., 1:2] = router_probs[..., 1:2] * token_private
                if token_free is not None:
                    if token_shared is None and token_private is None:
                        router_probs = router_probs.clone()
                    router_probs[..., 2:3] = router_probs[..., 2:3] * token_free
                router_probs = router_probs / router_probs.sum(
                    dim=-1, keepdim=True).clamp_min(1e-8)
                router_steps.append(router_probs)
                update_weight = router_probs[..., 0:1] + router_probs[..., 1:2]
            soft_mod = None
            if self.soft_mod_head is not None:
                if stats_valid:
                    zero = z.new_zeros((b, l, 1))
                    r_feat = online_res if online_res is not None else zero
                    p_feat = online_pred if online_pred is not None else zero
                    r_tilde = r_feat / (1.0 + r_feat)
                    eta_feat = z.new_full((b, l, 1), float(online_eta))
                    feats = torch.cat([h, r_tilde, p_feat, eta_feat], dim=-1)
                    logit = self.soft_mod_head(feats)
                    soft_mod = 1.0 - float(online_eta) * torch.sigmoid(-logit)
                else:
                    soft_mod = z.new_ones((b, l, 1))
                soft_mod_steps.append(soft_mod)
            pooled = _masked_token_mean(h, target_valid_bool)
            raw_step = self.step_head(pooled).squeeze(-1)
            if self.step_param == "linear":
                # DEV §2.2.319 L-G2：线性步长，斜率恒 1，盒约束由 loss 软惩罚施加。
                delta = raw_step
            else:
                delta = self.step_min + (self.step_max - self.step_min) * torch.sigmoid(raw_step)
            stop_logit = self.stop_head(pooled).squeeze(-1)
            # 门控关闭（门控概率/外部 active=0）时步长与路径能量严格为 0。
            delta = delta * gate_eff
            update = delta.view(b, 1, 1) * direction
            if update_weight is not None:
                update = update * update_weight
            if soft_mod is not None:
                update = update * soft_mod
            if update_mask is not None:
                update = update_mask * update
            dir_sq = metric_quad(direction, metric_eff)
            if update_weight is not None:
                dir_sq = dir_sq * update_weight.squeeze(-1).pow(2)
            if soft_mod is not None:
                dir_sq = dir_sq * soft_mod.squeeze(-1).pow(2)
            if valid_mask is not None:
                denom = valid_mask.sum(dim=1).clamp_min(1.0)
                dir_sq = (dir_sq * valid_mask.squeeze(-1)).sum(dim=1) / denom
            else:
                dir_sq = dir_sq.mean(dim=1)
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
            "router_probs": (
                torch.stack(router_steps, dim=0) if router_steps else None),
            "soft_modulation": (
                torch.stack(soft_mod_steps, dim=0) if soft_mod_steps
                else (z.new_empty((0, b, l, 1)) if target_mode else None)),
            "online_stats_valid": bool(stats_valid),
        }
