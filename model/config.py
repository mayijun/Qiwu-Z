"""全仓配置单一事实源：模型结构 + 损失权重 + 训练编排默认值。

历史上模型超参在本文件、训练编排默认值在 `training/train_config.py`，两处易漂移。
现合并到本文件：
* `MJEPAConfig` + `PRESETS` + `build_config`：模型结构 / 损失权重（math.md 契约）。
  `MJEPAConfig` 继承 `model/optin/config.py` 的 `OptInConfig` mixin：默认主干字段留在本文件，
  默认关闭的实验字段集中在 opt-in mixin，便于随实验关闭整块清理。
* `TrainDefaults` + `DEFAULTS`：训练编排默认值（步数 / batch / lr / 优化器 / 数据源 / 落盘）。

`training/train_config.py` 仅保留向后兼容的 re-export，不再定义默认值。
入口脚本（AutoDL / dev 冒烟）一律只覆盖「环境 / 规模特异」项，其余不传 → 自动取本文件默认。

修改任意字段即可在「冒烟验证」与「大规模训练」间伸缩；PRESETS 只是常用起点。
"""

import math
from dataclasses import dataclass
from pathlib import Path

from .optin.config import OptInConfig


@dataclass
class _TrunkConfig:
    """默认主干与稳定公开配置字段（opt-in 字段见 model/optin/config.py）。"""


    image_size: int = 32       # 输入图像边长（H == W）。
    patch_size: int = 8        # 每个 patch 的边长。
    image_channels: int = 3    # RGB。
    dim: int = 128             # 共同 Z、关系核心、预测器与解码器宽度 d。
    depth: int = 4             # 两个模态解码器的层数。
    heads: int = 8             # 注意力头数（必须同时整除 hidden_dim 与 dim）。
    mlp_ratio: float = 4.0     # 前馈隐层宽度 = 所在模块宽度 * mlp_ratio。
    hidden_dim: int = 0        # 模态前端宽度 d_hidden；0 表示与 d 绑定。
    frontend_depth: int = 2    # 每个模态在 Z 投影前的前端层数。
    core_depth: int = 2        # d 维共同 Z 关系核心层数；0=仅保留 Z 投影。
    core_attn_layers: int = 1  # 核心 hybrid 中前若干层 attention。
    # C169：仅 d 维关系核心 attention 与两个跨模态 attention reader 的 Norm 位置。
    # pre=旧行为；post=残差相加后 Norm。SSM/前端/decoder/Flow reader 不在此开关范围。
    relation_norm_position: str = "pre"
    # C193：同一配对 batch 照常前向，只按 optimizer step 限制参数/EMA 更新。
    # all=旧行为；text/image=固定单一侧；cycle=按全局 step 循环 pattern；
    # phases=按 text:100,image:100,joint:300 的持续步数顺序切换。
    # 不改损失、前向、M̄ 观测或 requires_grad；非活动梯度置 None 以跳过 AdamW weight decay。
    modality_update_mode: str = "all"
    modality_update_pattern: str = "text,image,joint,joint"
    modality_update_schedule: str = "text:100,image:100,joint:300"
    # 三个主干字段显式分开：encoder=图像/文本编码器前端，trunk_backbone=共享 core/关系主干
    # （""=沿用 encoder），decoder=图像/文本解码器。
    encoder: str = "transformer"   # 编码器前端主干：transformer / mamba / hybrid
    # DEV §2.2.119 (10r)：共享主干（core）独立选主干与归一化。
    # 2026-12-25 新理论裁决：PSCO 不再必要，共享主干新配置/生产 preset 默认改为
    # transformer（旧 ckpt 已保存的 trunk_backbone 与 config_from_checkpoint 缺字段
    # 迁移保持历史值；0.3b_real 历史 pin 仍保留 hybrid+scalar_rms；显式覆盖保留用于
    # 历史复现/消融）。core_norm_kind 仍默认 layernorm，不因本次主干默认切换而改变。
    # ""=沿用 encoder。
    trunk_backbone: str = "transformer"  # transformer | mamba | hybrid | ""（沿用 encoder）
    # DEV §2.2.302：rms = 主流逐维 gain RMSNorm（无中心化/无 bias，opt-in，非默认）。
    core_norm_kind: str = "layernorm"  # layernorm | scalar_rms | rms
    # C645 / DEV §2.2.119.10：attention 块在 softmax 前对 Q/K 做逐头 RMS（Lean QkRmsStability）。
    # 默认 False = 逐字旧路径；只作用于 core（trunk），不影响前端与 decoder。
    core_qk_norm: bool = False
    decoder: str = "transformer"   # 解码器主干：transformer / mamba / hybrid
    # DEV §2.2.194：text_decoder 隐状态残差注入 reader Z（h_out = h + α z；0=关闭旧路径）
    decoder_source_skip: float = 0.0
    # DEV §2.2.198 / M4：text_decoder 目标 query → 源 Z token 的 cross-attention 残差。
    # 2026-12-17 起作为默认配置（C614/C616–C621：自然 caption 源消费正结果）。
    decoder_source_cross_attn: bool = True
    # DEV §4.1.16：MLSR 多层逐块 token-level 源条件重读（decoder 每 block 独立
    # SourceCrossAttention 残差 + 零初始化有界 outer gate 0.5*tanh(v_l)，原 final SCA
    # 保留；2026-12-25 用户指示改为默认开启以保证未来远程实验统一使用；显式设为
    # False 可关闭且不建参数/旧路径逐位不变；开启需要 decoder_source_cross_attn=True）。
    decoder_block_source_attn: bool = True
    # DEV §2.2.269：decoder query/self 路径先按有效 token 中心化（去掉共同平移），
    # source cross-attention 仍消费原始 Z；使 per-token 损失对语义均值通道 m 的
    # query 路径梯度为零，同时保留 decoder→source 对 m 的消费梯度。默认 False=旧路径。
    decoder_query_center_tokens: bool = False
    # C613：cross-attn 新分支专属学习率倍数（相对基础 lr；默认 25.0 = C614–C621 配方）。
    decoder_cross_attn_lr_scale: float = 25.0
    # C616：cross-attn 残差 gate 是否可学习（默认 False = 固定 gate；可学习 gate 在 C615/C616 200 步会塌缩到 ~.056 并关闭源消费）。
    decoder_cross_attn_gate_learnable: bool = False
    # DEV §2.2.213 / C653：固定 gate 的残差增益值（仅 gate_learnable=False 生效；
    # 2026-12-19 起默认 g=1/sqrt(depth)=0.2041241452319315（C696/C700/C707/C711 配方）；
    # 旧 ckpt 缺字段由 config_from_checkpoint 迁移为 1.0。
    decoder_cross_attn_gate_value: float = 0.2041241452319315
    # DEV §2.2.216 / C655：有界线性残差（V 逐头逐 token 无仿射 RMSNorm +
    # out_proj 去 bias 且前向有效权重按 Frobenius 范数归一化；默认 False = 旧路径）。
    decoder_cross_attn_bounded_linear: bool = False
    # DEV §2.2.235 / C695：固定范数 out_proj 投影（不 RMSNorm V；前向把 out_proj
    # 权重 Frobenius 范数固定为 out_std*dim 并忽略 bias；默认 False = 旧路径）。
    decoder_cross_attn_bound_out_norm: bool = False
    # DEV §2.2.236 / C696：unit-Frobenius out_proj 投影（不 RMSNorm V；前向把
    # out_proj 权重归一化到 ||W||_F=1 并忽略 bias；2026-12-19 起默认 True
    # （C696/C700/C707/C711 配方）；旧 ckpt 缺字段由 config_from_checkpoint 迁移为 False）。
    decoder_cross_attn_bound_out_unit: bool = True
    # DEV §2.2.209 / C646：cross-attn message 逐 token 径向限幅 ρ（0=关闭旧路径；
    # 激活时 RMS(m̃) ≤ ρ RMS(h)，Lean `DecoderSourceCrossAttnCap`）。
    decoder_cross_attn_msg_ratio_cap: float = 0.0
    # DEV §2.2.211 / C647：上界饱和函数形状 hard=min(1,R/r) | soft=R/sqrt(r²+R²)。
    decoder_cross_attn_msg_cap_mode: str = "hard"
    # DEV §2.2.212 / C652：source cross-attn Q/K 归一化 none=旧路径 | cosine=逐 token ℓ2 余弦 logits。
    # 2026-12-19 起默认 cosine（C696/C700/C707/C711 配方）；旧 ckpt 缺字段迁移为 none。
    decoder_cross_attn_qk_norm: str = "cosine"
    # DEV §2.2.221：decoder message 源内容线（源 token max-pool 内容线与 attention
    # message 做凸组合；默认关闭，旧路径逐位不变）。
    decoder_source_content_line: bool = False
    decoder_source_content_alpha: float = 0.5
    core_ema_blocks: int = 0           # 追加的标量门控 EMA 块数（0=不追加）
    attn_layers: int = 2       # 前端 hybrid 下前 attn_layers 层为注意力，其余为 SSM。
    share_trunk: bool = False   # 图文共享同一个 d 维 Z 关系核心；前端仍按模态独立。
    embed_factor: int = 0       # 文本词嵌入低秩分解维 F（0=关闭）。
    text_max_len: int = 16      # 文本独立最大长度，不再由图像 patch 数推导。
    text_frontend: str = "patch"  # patch|siglip2_text；后者需 SigLIP tokenizer 与独立 vocab。
    # DEV §4.1.20：冻结 SigLIP2 文本塔长文本分段编码（塔位置上限 W 分段，前 W 位
    # 与单段路径逐位一致；仅 text_frontend=siglip2_text 有效；默认关，超限显式报错）。
    text_tower_segment: bool = False
    # DEV §4.1.20：冻结 SigLIP2 文本塔长文本分段编码（塔位置上限 W 分段，前 W 位
    # 与单段路径逐位一致；仅 text_frontend=siglip2_text 有效；默认关，超限显式报错）。
    text_tower_segment: bool = False
    siglip2_text_model: str = "google/siglip2-base-patch16-224"
    freeze_text_tower: bool = True  # text_frontend=siglip2_text 时冻结预训练文本塔。
    # C195：文本 head 几何（默认 linear，等价旧行为）。
    # input_norm=running_std 时在 head 前做逐维 running 标准化；
    # residual_scale>0 时加入固定行正交 JL 残差分支 W H + s P H；
    # freeze_text_head 仅用于固定 JL 头对照。
    text_head_input_norm: str = "none"  # none | running_std
    text_head_norm_momentum: float = 0.01
    text_head_residual_scale: float = 0.0
    text_head_lowrank_rank: int = 0  # >0：P + U Vᵀ 可训练低秩残差（C195b）
    # C304：冻结 JL 基 + 稠密零初始化残差 W = base + delta，行空间可学习；
    # 默认关闭，开启时优先于 lowrank_rank，且与 residual_scale 互斥。
    text_head_dense_residual: bool = False
    text_head_jl_seed: int = 20261211
    # C431/DEV §3.19.10：core 输出后的零初始化 frontend→Z 线性残差旁路。
    # 默认 False；不绕过 Z 给 decoder 另送 hidden，也不引入 batch 统计。
    frontend_z_bypass: bool = False
    # DEV §8.12：零初始化 post-core 旁路的输入源；frontend=connector 输出（旧行为），
    # tower=冻结塔原始 hidden（需 siglip2_text）。tower 源在文本侧有更高共享内容。
    frontend_z_bypass_source: str = "frontend"
    # DEV §2.2.163 / README §3.36：池化侧**坐标分配**（保护 k 维 head 输出、其余维仍走 core）。
    # 行向量前向 `z = z_head R + z_core (I-R)`，R 是秩 k 斜投影（`R^2=R`），由 npz 构造。
    # mode=head 时保护标准化 head 读出泛函 Ux；mode=core 时保护 Uy（历史臂）。
    # 两者都让被保护泛函逐位等于 head 输出、core 写不进（split_readout_exact）。
    # 0=关闭（逐位旧路径）；>0 需要 `pooled_protect_basis` 指向含
    # `{image,text}_basis`/`_std_head`/`_std_core` 的 npz。非持久 buffer ⇒ 不进 state_dict。
    pooled_protect_rank: int = 0
    pooled_protect_basis: str = ""
    # 行向量前向 `z @ A` 的实际口径：
    # head = 保护标准化 head 读出泛函 Ux=D_x^-1 U（DEV §2.2.163 的列公式转置）；
    # core = 保护 Uy=D_y U（2026-12-16 旧实现/已跑训练臂）。
    # 新建配置默认 head；config_from_checkpoint 对缺字段旧 ckpt 迁移为 core。
    pooled_protect_mode: str = "head"
    # DEV §2.2.200 / C623：每 step 后恢复 online 保护 head 前 k 行/bias 到初始化快照
    # （保护坐标真正不随 optimizer 漂移；需 pooled_protect_rank>0 与 nn.Linear head）。
    freeze_protected_head: bool = False
    # DEV §2.2.207：一般保护读出子空间的仿射更新解耦。梯度裁剪前投影 QW/Qb，
    # optimizer/weight decay 后再回缩；保持 QW、Qb 为安装时标定值。
    # 与 freeze_protected_head 互斥；需要 pooled_protect_rank>0 与实际保护算子。
    subspace_protected_head: bool = False
    freeze_text_head: bool = False
    # C196：每个 optimizer step 后把在线文本 head 回拉到行正交 polar 因子；
    # 默认关闭。只约束 W 的 Gram，不保持能量/PR/语义，也不重置 Adam 状态。
    text_head_polar_retract: bool = False
    image_frontend: str = "patch"
    siglip2_model: str = "google/siglip2-base-patch16-224"
    freeze_vision: bool = True  # 冻结 SigLIP-2 视觉编码器（LLaDA-V 默认冻结，只训 MLP 投影 + 主干）。
    # C18：消融性冻结在线模态输入嵌入/位置/frontend（到 head 前），默认关闭。
    freeze_frontend_txt: bool = False
    freeze_frontend_img: bool = False
    # C53：在 freeze_frontend_*=1 时仅豁免 SigLIP patch_embed.proj 连接器，
    # 其余 frontend/嵌入/位置仍冻结；默认 False 保持 C18/C20 行为。
    train_native_connector_txt: bool = False
    train_native_connector_img: bool = False
    # DEV §2.2.142（TCA）：冻结文本 connector（SigLIPTextFrontend.proj）上的低秩
    # 旁路 h' = P(h) + (scale)·B(A h)，A: d→r、B: r→D，B 零初始化。0=关闭（逐位旧路径）。
    # 只训练 A/B；B=0 时与冻结 connector 完全一致，可加到任意已有 ckpt。
    text_connector_adapter_rank: int = 0
    text_connector_adapter_scale: float = 1.0
    # C57/DEV §2.2.16-c57：只取消 SigLIP 原生文本塔内部的 key mask；
    # 下游 frontend/core 仍使用 valid。固定长度协议消融，默认 False。
    native_text_no_mask: bool = False
    # DEV §2.2.152：让 EMA 文本 target 也使用原生 no-mask 协议（anchor 复制 online 自动跟随）。
    # 默认 False = 旧行为（target 仍 masked-valid）。平方损失下两协议不一致时，逐点最优解
    # 是中点，恰好把协议差方向压低一半（Lean ProtocolConsistency P1–P6）；只有 online 与
    # target 同步 no-mask 才满足协议一致条件。
    native_text_no_mask_target: bool = False
    # DEV §2.2.155 流式最小二乘 pooled 帧（buffer，非参数）：把配对二阶矩当记忆累加，
    # 闭式解 W=Σxy(Σyy+λ·tr/d·I)^{-1} 读出帧。B=1 精确、不产生梯度、不进优化器。
    # 为什么不训练 W：P1 的有限步球给出 100 步只能移动 ‖ΔW‖_∞≤T·lr=0.02，远小于帧
    # 起作用所需的 RMS(ΔW)≳0.05（C540 预注册的 B 臂因此不可达，见 §2.2.155 起点）。
    pooled_stream_frame: bool = False
    pooled_stream_frame_lam: float = 1e-3      # 相对 tr(Σyy)/d 的岭系数
    pooled_stream_frame_decay: float = 1.0     # 1=精确和（短程）；<1=EMA（跟踪漂移，有偏）
    pooled_stream_frame_refresh: int = 10      # 每多少次 observe 闭式 refresh 一次
    pooled_stream_frame_min_rows: int = 64     # 少于该累计行数时保持恒等帧
    ema_decay: float = 0.99    # 目标编码器的 EMA 系数 μ。
    # P3（§2.2.31）：目标 EMA 的 cosine 调度 μ_t=μ0+(μ1-μ0)(1-cos(πt/T))/2。
    # 默认 constant（旧行为）；cosine 要求 0<μ0≤μ1≤1，μ1=1 时末步目标完全冻结。
    ema_decay_schedule: str = "constant"  # constant | cosine
    ema_decay_start: float | None = None  # None → ema_decay
    ema_decay_end: float = 1.0
    mask_ratio: float = 0.5    # JEPA 掩码比例。
    # 文本侧单独的掩码比例；<0 表示沿用 mask_ratio（逐位旧路径）。文本只有 ~20 个内容
    # token，50% 掩码下"从另一半预测干净目标"接近无解，是文本侧有效秩随训练下降的
    # 首要嫌疑（C555 §5 的秩曲线：22.3→12.4→10.6→9.4）。
    text_mask_ratio: float = -1.0
    # DEV §2.2.171 语义锚定块：冻结教师 pooler 经**同一个**固定 JL 投到共享锚定空间。
    # 默认关闭；开启时模型持有非持久 buffer `semantic_anchor_proj`（不进 state_dict），
    # 只服务样本级语义读出，**不得**进入 JEPA 预测/重建/decoder。
    semantic_anchor_block: bool = False
    semantic_anchor_block_dim: int = 0      # 0 = 教师维（P 为方阵 ⇒ 余弦逐位不变）
    semantic_anchor_teacher_dim: int = 768  # 本仓库教师为 SigLIP2-base pooler
    semantic_anchor_block_seed: int = 20261211
    # 损失权重
    jepa_weight: float = 1.0
    # JEPA 逐 token 目标：cosine=旧行为；ln_l1/ln_l2=V-JEPA 式先 LayerNorm
    # 再 L1/L2，去掉尺度自由方向。默认 cosine。
    jepa_loss_kind: str = "cosine"  # cosine | ln_l1 | ln_l2 | uncertainty | uncertainty_feedback
    # DEV §2.2.294（默认关闭）：逐 token 置信度加权 JEPA 目标。
    # loss = w * (1 - cos) - prior * log(w)，w ∈ (exp(-s_max), 1)。
    # uncertainty=预测器标量头学习 w；uncertainty_feedback=逐 token 闭式负反馈
    # w=clip(prior/(1-cos), exp(-s_max), 1)（无额外参数/头）。
    jepa_uncertainty_prior: float = 0.25
    jepa_uncertainty_s_max: float = 4.0
    jepa_uncertainty_init_bias: float = 8.0
    # P0 最小 JEPA 阶梯（默认 full=现行完整配方）：
    #   image → text → shared → cross → decoder。
    # 非 full 时只保留对应阶段的自监督/重建项，其余辅助损失整体关闭。
    ladder_stage: str = "full"
    # 实验消融：full=既有总损失；paired_only=只保留 sample_contrast，其余
    # base 项在 total 组装前乘 0。不改变模型结构，也不是新的对齐目标。
    loss_scope: str = "full"
    recon_weight: float = 1.0
    cross_weight: float = 0.5   # 硬对齐（双向重建）权重。
    # C120：图像重建失真归约。pixel_mean=旧 F.mse_loss（对 B*C*H*W 平均）；
    # patch_sum_mean=每个图像 token 的 p^2*C 个通道求和，再对 B*L 平均。
    image_recon_reduction: str = "pixel_mean"
    # C120：none=decoder 输出原始 [0,1] 像素；fixed=decoder 输出固定训练集
    # 仿射标准化坐标。只影响图像重建目标/输出解释，不在线归一化编码器输入。
    rgb_normalization: str = "none"
    rgb_mean: tuple[float, ...] = ()
    rgb_scale: tuple[float, ...] = ()
    rgb_stats_n_images: int = 0
    rgb_stats_source: str = ""
    rgb_stats_sha256: str = ""
    # C96：文本 target 的跨模态 CE 独立权重；None=沿用 cross_weight（旧行为）。
    # 图像 target 的 cross-MSE 始终使用 cross_weight。仅用于尺度/稳定性实验。
    cross_txt_weight: float | None = None
    # 图像 target 的跨模态 MSE 独立权重；None=沿用 cross_weight（旧行为）。
    cross_img_weight: float | None = None
    # 跨模态读取的目标 query 语义：False=沿用本模态随机掩码上下文；
    # True=目标侧所有有效位置替换为 mask，去除可见本模态答案捷径。
    # 当前作用于文本→图像 CE；cross_mask=True 时也作用于双向 cross_pred。
    # 这不是源依赖性或对齐收敛保证；额外目标编码前向，默认关闭作对照。
    cross_text_all_mask_query: bool = False
    # True=跨模态文本 CE 监督全部有效位置，而非仅随机替换位置。
    # 必须与 cross_text_all_mask_query=True 同时使用，否则未替换标签会经 query 回灌。
    cross_text_dense_ce: bool = False
    # 条件泛化（2026-12-26）：跨模态文本 query 的 mask 密度随机化。
    # 空=旧行为（由 cross_text_all_mask_query 决定）；非空时按权重逐样本选择：
    # all=全 mask query（CE 监督 50% 随机替换语义位）；partial=50% mask query
    # （CE 监督同一批被替换语义位，无泄漏）；single=仅 mask 1 个语义 token
    # （CE 监督该位，对齐评测 1-mask 条件）。可重复值表示权重。
    # 要求 cross_text_dense_ce=False 且 cross_text_gen_point=reader。
    cross_text_query_mask_choices: tuple[str, ...] = ()
    # 条件段协议（DEV §4.1.19，opt-in）：跨模态 query mask 保留 condition 槽位
    # （semantic prompt / format instruction / tool schema）原 token，只 mask
    # 非 condition 有效位；默认 False 保持旧路径逐位不变。需要数据侧提供
    # text_condition_mask（render_chat_template 的 condition_mask）。
    cross_text_mask_preserve_condition: bool = False
    # 条件泛化（2026-12-26）：跨模态重建（CE 路径）的源模态 dropout 概率。
    # 0=旧行为；>0 时逐样本对源侧置零：一半保留 valid（对齐评测 zero 分支），
    # 一半清 valid（对齐 query_only 分支）。只作用于跨模态重建源（T→I 的文本源、
    # I→T 的图像源及其 decoder cross-attn/SPT 源），不改 cross_pred 与自重建。
    modality_dropout_prob: float = 0.0
    # C52：dense CE 进一步排除 text_special_token_ids（BOS/EOS/句界等）。
    # 默认 False；True 时要求 dense+all-mask，并由训练入口写入非空显式 ID 集合。
    cross_text_content_only_ce: bool = False
    text_special_token_ids: tuple[int, ...] = ()
    # 通用语义对齐 mask（2026-12-24）：跨模态语义对齐目标（cross CE / cross_pred
    # 文本目标）默认排除结构/特殊 token（BOS/EOS/pad/mask/sep/词表 special 及
    # manifest wrapper/separator token id）；它们仍可留在 Z 中作为结构控制 token，
    # 但不作为语义对齐目标加权。ids 由训练入口按实际 tokenizer + data manifest
    # 自动汇总到 text_special_token_ids；旧 ckpt 缺字段时迁移为 False 保持历史轨迹。
    semantic_alignment_exclude_special_tokens: bool = True
    # 显式把某些特殊 id 重新视为语义内容（例如需要参与对齐的特殊词）；
    # pad/mask 始终受保护，不会因 include 重新进入语义目标。
    semantic_text_include_token_ids: tuple[int, ...] = ()
    # C47：跨模态文本 decoder 是否接收目标 valid（内容位置/pad 隔离）。
    # 默认 False 保持历史训练路径；不改变 CE 目标集合，只改变 decoder 表示。
    cross_text_decoder_valid: bool = False
    # DEV §2.2.90 / C331：源 token 直连文本 decoder。
    # "off"（默认）与旧路径逐位相同；"append" 把图像源 token 序列接到文本 decoder
    # 输入尾部（共用最后一个位置槽，不新增参数），让 decoder 自注意力直接检索每个
    # 源 token，而不是只读 reader 汇聚出的消息。只允许图像源；文本源会泄漏答案。
    cross_text_source_access: str = "off"
    # DEV §2.2.110 / C364：源 token 视图（只改变 reader 看到的源，不改参数）。
    # "off"（默认）逐位不变；"centered" 去掉每图 bag 码，使均匀注意力变成零消息，
    # 从而任何 CE 收益都必须来自选择性注意力；"mean" 只留 bag 码（诊断用）。
    cross_text_source_view: str = "off"
    # C117：仅投影跨模态文本 CE 对 text_decoder 参数的梯度；0=旧行为，1=完全阻断。
    # 不 detach reader 输入，也不影响自重建或其他损失的 decoder 梯度。
    cross_text_decoder_grad_block: float = 0.0
    # C291：完整冻结 text_decoder 参数（recon/cross 均不更新），但保留
    # reader→decoder 输入梯度。默认关闭；不等同于 C117 的 cross-only 投影。
    freeze_text_decoder: bool = False
    # C302：I→T 跨模态 CE 的读取节点。reader=历史行为；predictor=复用
    # txt_from_img→shared predictor 的同一预测节点计算 CE 与 cross-pred latent。
    cross_text_gen_point: str = "reader"
    # C28/DEV §2.14：文本 query 读取图像 source 的 reader 基元。
    # attention=原 SDPA reader；relation_field=低秩多通道乘性门控消息；
    # linear=masked mean(source)+单线性映射的诊断瓶颈（§2.2.25）。
    # 仅替换 txt_from_img，不改 img_from_txt；默认保持旧路径与 checkpoint 行为。
    cross_txt_reader: str = "attention"
    # C66/DEV §2.2.16-c66：仅 txt_from_img 的 Q 支路逐位置残差适配器。
    # none 不创建参数；lif/gelu 等参，out 零初始化。只支持 attention reader。
    cross_txt_q_adapter: str = "none"
    cross_txt_q_adapter_steps: int = 4
    # DEV §2.2.340（默认 1.0=旧路径逐位不变）：仅 txt_from_img attention reader
    # 的 softmax logits 温度 τ>0；τ<1 锐化（P022 冻结后验：eff .885→.070，
    # base z resid_ratio 2.9%→20.9%，D011 内容端点 +0.0166 CI>0）。不作用于
    # img_from_txt / decoder；需要 cross_txt_reader=attention。
    cross_txt_attn_temp: float = 1.0
    # DEV §2.2.217 B1（默认关闭）：encoder 最终 Z 输出端按模态减因果 running mean μ
    #（online/target 同步、anchor 自更新；eval 只读 ckpt buffer），结构性去共模。
    z_output_center: bool = False
    z_output_center_window: int = 200
    # DEV §2.2.268 NFM-Z（默认关闭）：逐样本特征维归一化 token 均值通道 + 零和残差。
    # 使用原生 encoder tokens，不引入外部帧/保护行/stop-grad/running buffer；
    # 与 z_output_center/semantic_pool/protected 等互斥，需独立预注册。
    z_mean_feature_norm: bool = False
    z_mean_feature_norm_eps: float = 1e-6
    # DEV §2.2.218 B2（默认关闭）：全局均值能量占比平方铰链势垒。
    z_mean_energy_barrier_weight: float = 0.0
    z_mean_energy_barrier_max_ratio: float = 0.5
    # C42/DEV §2.2.16-c42：原生 SigLIP pooler 的逐样本方向保持；默认关闭。
    native_pool_distill_weight: float = 0.0
    native_pool_distill_eps: float = 1e-12
    # DEV §2.2.182（C569）帧保持的 head 初始化：把 k 个规范方向放进 head 的行空间，
    # precore 前 k 维即为 u 的固定线性函数。空路径 = 不启用。
    head_frame_init: str = ""
    head_frame_init_seed: int = 20261216
    # DEV §2.2.199 / C620：坐标保持 W_raw 帧是 0.3b_real 配方的必需标定产物；
    # 默认 False 保持旧路径/冒烟兼容，0.3b_real 预设置 True 并在缺产物时 fail-closed。
    require_head_frame_init: bool = False
    # C56/DEV §2.2.16-c56：直接 pooler 项的文本教师改用固定长度、无 attention
    # mask 的末位原生读出；不改变 JEPA target、C43 残差教师或 C46 token 教师。
    native_pool_text_last_nomask: bool = False
    # C43/DEV §2.2.16-c43：用上一 optimizer step 的 detach EMA 均值残差化
    # 学生 Z/投影与教师 pooler；不是当前 batch 中心化，B=1 有定义。
    native_pool_residual_weight: float = 0.0
    native_pool_residual_alpha: float = 0.1
    # DEV §2.2.172：历史 C562u 开关。默认 NP/NCE 已读干净 img_tokens/txt_tokens；
    # True 只会再做一次 clean 前向，并非 masked→unmasked。保留用于复现实验，
    # 新的 masked-ctx/clean 性能点消融必须使用独立、命名明确的 pooled_source。
    pooled_unmasked_tap: bool = False
    # C46/DEV §2.2.16-c46：同模态逐有效 token 的原生 hidden 方向保持。
    native_token_distill_weight: float = 0.0
    # §2.2.29(b)：C42 的 image/text 教师适配器共享同一映射。分开的适配器可以各自
    # 吸收模态；共享映射迫使两个模态落在同一教师坐标系（A(p_i)≈t_i、A(p_t)≈t_t，
    # t_i/t_t 已跨模态对齐），是“硬对齐=共享坐标系”的最小实现。
    native_pool_shared_adapter: bool = False
    # C560 配对实验：>0 时在独立 fork RNG 中初始化 NP 适配器，避免另一臂新增
    # sample_pool 模块改变其初值；0=保留历史初始化顺序（默认，旧路径不变）。
    native_pool_init_seed: int = 0
    # —— 样本级对比头 + B=1 FIFO 队列（math/active.md §2.2.18）——
    # 新建配置默认启用学生内容 pooled Z 的 InfoNCE；旧 ckpt 缺少权重字段时由
    # config_from_checkpoint 迁移为 0，避免恢复实验时意外改变损失。
    # 队列保存每条配对样本的 masked pooled Z；对比 key 为 detach 的当前全局
    # batch + 历史队列。B=1 用 InfoNCE（正梯度 O(1)）；SigLIP 仅作可选对照。
    # 反塌缩在样本级无偏方差/相关上计算；N>=d+1 前只是部分压力，不称成功。
    sample_contrast_weight: float = 1.0
    sample_contrast_loss: str = "infonce"  # infonce | siglip；B=1 大队列默认 infonce
    # key 来源：online=当前 online pooled Z（P1 原行为）；target=EMA target pooled Z
    # （P1-EMA §2.2.22）。切换来源不得在旧队列上 resume；首版 target 不与 anti 混用。
    sample_contrast_key_source: str = "online"
    sample_contrast_proj_dim: int = 128
    # True 时 image/text 共用同一投影 MLP（P0 基线结构）；默认 False 保持 P1 行为。
    sample_contrast_shared: bool = False
    # §2.2.27：投影头类型。linear=无 bias 单线性，限制对比特征只能来自 Z 的
    # 线性几何；mlp=旧两层 GELU MLP。
    sample_contrast_head_kind: str = "mlp"
    # §2.2.28 / §2.2.40：样本级池化读出。mean=旧 masked token mean；
    # attn=共享 query 的单 query attention；crossattn=样本条件 latent query
    # 多头 cross-attention（C205；用户明确选择的工程默认，非对齐有效性结论）。
    # 只用于样本级对比/教师蒸馏/探针，不接 decoder/reader/JEPA 主路径。
    # 旧 ckpt cfg 缺少此字段时由 config_from_checkpoint 迁移为 mean。
    sample_pool_kind: str = "crossattn"
    sample_pool_lr_scale: float = 10.0
    sample_pool_num_queries: int = 4
    sample_pool_heads: int = 4
    sample_pool_cond_rank: int = 32
    # False（新建默认）：学生 pooled Z 成为 query/key 和条件记忆行；教师只做
    # 审计/门控。旧 ckpt 缺少此字段时迁移为 True，保留历史教师 g 对比路由。
    sample_contrast_use_teacher_global: bool = False
    sample_contrast_queue_size: int = 1024
    sample_contrast_min_queue: int = 32
    sample_contrast_temperature: float = 0.07
    sample_contrast_bias: float = -10.0
    # —— 二阶反塌缩统一为谱势（math.md §2.2.10.7，2026-12-03 架构精简）——
    # 原 token 空间 var/cov、align 空间 gauss/cov、align_ema_var、token_rank 均为谱势族可等价替代项
    # （零集 {C=I} 被谱势覆盖，Lean spectralPenalty_zero_iff_gauss_cov_zero /
    # spectralPenalty_zero_implies_all_second_order_zero；且谱势塌缩点逃逸梯度非消失），已从总损失
    # 删除，由 token_spectral 统一承担 token 空间二阶反塌缩；escape_loss 保留作 onset 放大器。
    # 已移除字段：var_weight / cov_weight / align_cov_weight / align_gauss_weight / align_ema_weight /
    # align_ema_alpha / token_rank_weight。原 align_var_weight 更早已并入 escape_loss（τ=1.0 逐字等价）。
    # —— 冻结初始化锚点（Human-JEPA / SALT，§2.2.4(d) + DINOv3 Gram teacher）——
    # f₀ = 在线编码器的冻结副本，永不 EMA 更新；逐 token Gram-anchoring 锚到它，
    # 切断「在线塌缩 → EMA 目标跟塌缩 → 锚点失守」的连锁（Lean: Anchor.frozen_anchor_stationary）。
    anchor_frozen: bool = True
    # —— 图像 block masking（I-JEPA，§2.2.1）：连续多块掩码阻断「抄相邻可见 patch」捷径 ——
    block_mask: bool = True          # 图像侧用块掩码替代逐位置 Bernoulli（文本侧仍逐位置/span）
    block_mask_num: int = 4          # I-JEPA 式多块掩码的块数
    # —— 分布正则（LeWorldModel/LeJEPA/UniJEPA，§2.2.4(b) 补强）：对齐空间高斯 χ² 正则 ——
    # —— 谱势反塌缩（math.md §2.2.10/§2.2.11/§2.2.10.7，Lean: SpectralAntiCollapse.* 无 sorry/axiom）——
    # L_ρ = (1/d) Σ_i ρ(λ_i)，λ_i 为 M̄ 未缩放居中 Gram 按总体 n 归一化后的特征值。
    # 【架构统一 · 2026-12-03；口径修正 2026-12-04】谱势当前只作用于 token 空间。
    # 当前统一使用总体协方差 C/n；均值版零集见 meanGaussSpectralPenalty_zero_iff_isotropic。
    # 理想模型下零集可统一 gauss/cov，但这不证明训练动力学等价；标量 ρ'(0) 也不是
    # X/编码器梯度非零的证明，逃逸仍需实测。
    # token_spectral（token_spectral_weight）作用有效 token Z；经 M̄ observe 复用 C
    # （M2 梯度局部性）。n 是有效 token 行数，不是独立图像样本数。
    # escape_loss 保留作 onset 放大器（用户决策）；spectral_reg="none" 关闭谱势（退回仅 escape+higher+score）。
    spectral_reg: str = "gauss"      # none | gauss | bures | lower | logdet | logsq；lower=单边低谱候选（DEV §2.2.11.8，非默认）
    spectral_eps: float = 1e-6       # bures/logdet/logsq 的特征值 clamp_min；不影响 gauss/lower/rank_adaptive
    token_spectral_weight: float = 0.3  # 有效 token Z 的谱势权重；不再观察 align/pooled 空间。
    # C139（历史字段名）: 仅 token_spectral 改用等权 1/2 模态系数；不影响其他损失项
    # 与优化器分组（旧 PAC p/(1-p) 门控已于 2026-12-25 移除，当前门控恒 1.0）。
    token_spectral_pac_ungated: bool = False
    token_trace_weight: float = 0.0     # 平均谱能量 >1 时的 hinge²；候选防膨胀项，默认关闭。
    # C609/C611：encoder 共训反塌缩守卫（带条件默认）。
    # auto = 仅在 CE/源训练共训 encoder 时启用（jepa_weight<=0 且 recon_weight<=0）；
    # on = 强制启用；off = 关闭。启用时同时施加
    #   (a) 最近 K=32 行图像 token 的 FIFO 窗口总协方差 PR 铰链（r=32, w=100）；
    #   (b) 最近 K=32 个图像序列均值的 FIFO PR 铰链（r_cap=16, w=100）。
    # C609/C611 100/200 步 G0–G5 全过；边界：合成 cloze + 闭式 head + 单 seed。
    encoder_co_train_guard: str = "auto"
    co_train_window_pr_weight: float = 100.0
    co_train_window_pr_r: int = 32
    co_train_window_pr_samples: int = 32
    co_train_mean_pr_weight: float = 100.0
    co_train_mean_pr_r: int = 16
    co_train_mean_pr_samples: int = 32
    # C630 §2.2.201：fifo=旧 raw-token/mean deque（默认，逐位旧行为）；
    # sufficient=每图 (n,mean,S) 的图像等权充分统计量 FIFO（等长等价，变长推广）；
    # ema=token/mean 两路独立行数的指数加权协方差，r 随 n_eff 冷启动收缩。
    co_train_pr_backend: str = "fifo"
    # <=0 时由 mean_pr_samples 推导 beta=2/(K+1)；仅 ema 使用。
    co_train_pr_ema_beta: float = 0.0
    token_pos_pr_weight: float = 0.0
    # —— EMA 方差估计量反塌缩（math.md §2.2.8 命题 9 / P3）——已移除（2026-12-03 架构精简）——
    # align_ema_weight / align_ema_alpha：3B 实测死路（§2.2.8 项目 9），且为谱势族可等价替代项
    # （gauss 的零集子集），由谱势统一承担二阶反塌缩。M̄ 双时间常数 ema_fast/slow 仍保留作漂移
    # 诊断（Δ=σ_fast−σ_slow），由 mbar_ema_alpha / mbar_ema_fast_alpha / mbar_ema_slow_alpha 控制。
    # —— 反塌缩逃逸损失 L_esc（math.md §2.2.8.3，Lean: AntiCollapse/SecondOrder/EscapeLoss.*）——
    # onset-gated hinge：L_esc = w·λ·mean_j relu(τ−σ_j)，σ_j 取自有效 token Z 的 M̄ B_eff 矩（与 gauss 同口径）。
    # G'(0)=−1≠0 绕开 gauss 在塌缩点导数为 0 的 1560× 陷阱；健康点 σ≥τ ⇒ 恒 0 不扰动对齐（P_esc.2）；
    # 放进 adapt_avg 集合复用 Adapt-M5 λ_m onset 门控（adapt 关 ⇒ λ≡1）。
    # 【默认开启】已取代被删除的 align_var：二者在 τ=1.0 时逐字等价（同一 var_from_moments 实现，
    # 实测曲线完全重合），escape 是 τ 可配的严格推广。默认 0.5 / τ=1.0 = 旧 align_var 默认行为（B≥2 逐字等价）。
    escape_loss_weight: float = 0.5  # w_esc；默认 0.5（顶替已删除的 align_var）。0=关闭（无方差逃逸，非旧行为）
    escape_loss_tau: float = 1.0     # τ 阈值：σ_j≥τ 判健康；1.0 = 旧 align_var 的 relu(1−σ) 口径
    # —— 方向 A：边际高阶矩（峰度）反塌缩（math.md §2.2.14.8，Lean a1–a4 已证无 sorry）——
    # M̄ 扩展存边际 M3/M4（未缩放求和 [D]），Pébay 在线递推 / Chan 合并与二阶同架构，小 batch 友好。
    # L_higher = w·mean_j (M4_j/n − 3)²：目标 m4=3（标准正态 E[z⁴]，与 gauss/cov 的 σ²→1 同目标族），
    # 闭合 M6 缺口——二阶损失=0 但边际四阶残差>0 的退化（witness (±√2,0),(0,±√2)）。作用于有效 token Z，
    # 经 adapt_avg 跨模态组合，与 spectral 同口径。矩始终累积（开销可忽略），仅损失是否计入由 w 门控。
    # 诚实边界：A 只补**边际**高阶，不替代 score_anchor / 核（跨维联合），二者须叠加（math.md §2.2.14.8）。
    # 默认 0.1 开启（早期 1b/18attn+6ssm 实验：0.5 过大——loss 贡献 ~4.5 且 pooled_std/z_std 反而低于 ctrl，
    # 故降到 0.1 保留四阶反塌缩信号而不主导优化；该层数是历史配方，0=关闭退回旧行为）。
    higher_order_weight: float = 0.1   # w_higher；默认 0.1（实验 0.5 的 1/5）。0=关闭（逐字等价旧行为）
    # plug_in 保留 m4=3；gaussian_plug_in 使用 3((n-1)/n)^2 校正高斯 plug-in 期望偏差。
    higher_order_target_mode: str = "plug_in"
    # True 时 n=2,3,4 跳过四阶项，因为边际方差=1 与 m4=3 的联合目标不可达。
    # 默认开启以避免冲突目标；显式 False 仅用于复现旧实验。
    higher_order_joint_gate: bool = True
    # —— 增量记忆 M̄（math.md §2.2.14）：跨 microbatch/step 的矩 (n,μ,C) 累积，提供 B_eff 反塌缩估计 ——
    # window 尺度每 step 由 _reset_ac_buffer 重置（替代旧 _ac_buf_* 拼接对矩的估计）；
    # ema 尺度跨 step 持久（替代旧 _ema_var_buf_*）。mbar_enabled=False 退回 per-microbatch 矩（单因子对照）。
    # 三档同构、纯配置切换；矩以 fp32 存储、与权重精度解耦，由 train.py 单独落盘/恢复。
    mbar_enabled: bool = True
    mbar_ema_alpha: float = 1.0   # ema 尺度指数遗忘系数 α∈(0,1]；1=瞬时（M̄ 双时间常数的 base）
    # —— 双时间常数（math.md §2.2.14.3；DS 仅证明同一标量序列的响应/噪声权衡）——
    # fast（α_f 大）与 slow（α_s 小）提供两种时间尺度的诊断；Δ = σ_fast − σ_slow 只是
    # 启发式尺度差。矩阵 Chan-EMA 含均值差交叉项，再经 C/n 与 sqrt，故一般塌缩不保证
    # Δ<0，无漂移加噪声也不保证 Δ 精确趋零；|Δ| 不是已证明的平稳充分证书。
    # 两者都 =0 → 回退 mbar_ema_alpha（=1 瞬时），fast==slow，Δ≡0，等价旧单一 ema。
    # 默认非零（§2.2.14.16.4）：维护 DS 双时间常数矩（Δ=σ_fast−σ_slow），α_f=0.1 跟当前、α_s=0.01 锚长期；
    # 逐空间 TB 诊断只在 Adapt-M5 或 Δ 课程门控启用时记录，完整状态可用 dev/diag_mbar.py 离线查看。
    mbar_ema_fast_alpha: float = 0.1   # α_f∈(0,1]；0=回退 mbar_ema_alpha
    mbar_ema_slow_alpha: float = 0.01  # α_s∈(0,1]；0=回退 mbar_ema_alpha
    # —— Adapt-M5 自适应模态门控（math.md §2.2.14.11，Lean adaptM5_* 已证）——
    # λ_m(t)=λ_min+(λ_max−λ_min)·sigmoid(β·def_m − γ·Δ_m)，调制该模态反塌缩项强度：
    # def 高会提高 λ；Δ 对 λ 的影响取决于启发式权重与实际符号，不能假定塌缩必 Δ<0。
    # λ_min>0 只保 M5 的正权重零点契约，不保证真实梯度非零或反馈环稳定。
    # 默认关闭（False）⇒ 所有 λ≡1，完全旧行为，向后兼容；GPU 友善（仅几个标量 sigmoid，无额外前向）。
    adapt_gate_enabled: bool = False
    adapt_gate_lambda_min: float = 0.5
    adapt_gate_lambda_max: float = 2.0
    adapt_gate_beta: float = 1.0
    adapt_gate_gamma: float = 1.0
    adapt_gate_space: str = "token"   # 诊断信号取自哪个 M̄ 空间：token / h / psi
    # —— DINOv3 Gram-anchoring（§3.4）：冻结 Gram teacher 锚定 dense 特征 Gram 矩阵 ——
    gram_anchor_weight: float = 0.1  # ‖X_S·X_Sᵀ − X_G·X_Gᵀ‖²_F，X_G 来自冻结锚点
    token_anchor_weight: float = 0.0  # 逐 token 有效位 MSE 到冻结初始锚；默认关（DEV C6）
    # §2.2.106 谱带证书：每图去中心 token 协方差的特征值地板 μ=ρ·λ_max。
    # 0=关闭（逐位旧行为）；开启后模型前向（含 eval）即满足 PR/d ≥ ρ²。
    token_spectral_floor_rel: float = 0.0
    # C8：锚能量归一化居中几何 + detach 能量门控的当前 microbatch 序列内 PR。
    token_center_anchor_weight: float = 0.0
    token_center_anchor_min_energy: float = 0.01
    # C78：frontend norm 输出的 C8 式锚能量归一化平方残差，默认关闭。
    # 复用 token_center_anchor_min_energy；与 C16 的尺度不变余弦相互独立。
    token_frontend_center_anchor_weight: float = 0.0
    # Gram 矩阵为 O(N²)（N=token 数）。3B/7B 档 N=4096，峰值显存 = 4·B·N²·2B（gs+gg+diff+grad，bf16）。
    # 按 A800 80GB 等比例（Gram 项占 1% ≈ 819MB）：batch≤8 时完整 Gram ≤1GB，覆盖最大 N=4096 无需采样；
    # 仅 batch≥16 才需下调（K=⌊√(819MB/(8·B))⌋：B=16→2590、B=32→1831）。默认 4096 覆盖全部档。
    # 采样对 N 维无放回随机取 K 个 token，student/teacher 共用同一组索引（完整 Gram 的随机子采样近似，不改 §3.4 的 L_Gram）。
    gram_max_tokens: int = 4096       # 0=不采样（完整 Gram）；N>K 时采样到 K。tiny/small N=16 不受影响

    # —— 交叉掩码（§3.2 式 18）：本模态剩余 + 其他模态联合预测被掩部分，防模态坍缩 ——
    cross_mask: bool = True          # 启用跨模态交叉掩码
    cross_mask_weight: float = 1.0   # 交叉掩码损失权重
    # C70：legacy=旧 query/全部 valid 目标；ctx=第二次掩码上下文+实际 replaced 目标；
    # alternate=ctx 与全内容 mask query 按全局 microbatch 奇偶互补交替。
    cross_pred_query_mode: str = "legacy"
    # C75/DEV §2.2.16-c75：只改变 cross-prediction 距离，不改变 query/source、
    # 第二次 cm mask 或目标集合。cosine 为历史逐位路径；l1 为 token 等权、
    # 坐标平均的 masked L1。不作用于同模态 JEPA。
    cross_pred_loss: str = "cosine"
    # DEV §2.2.72：多边预测归一化。legacy=旧 target-only 分母、token 合并、
    # target-sum、scale=1；layered=显式 source/target/缺失/行权重协议。
    # 当前生产路由仍只有 image/text 两个模态；通用 K 边接口供三模态接入和测试。
    cross_pred_normalization: str = "legacy"  # legacy|layered
    cross_pred_source_norm: str = "mean"      # mean|sum
    cross_pred_target_norm: str = "mean"      # mean|sum
    cross_pred_row_weight: str = "instance"   # instance|token
    cross_pred_missing: str = "legacy_target_only"  # renormalize|fixed_k|legacy_target_only
    cross_pred_pair_scale: float = 2.0        # 仅 layered 最外层乘一次
    cross_mask_ratio_start: float = 0.2  # ρ_mask(t) 起始掩码比
    cross_mask_ratio_end: float = 0.8    # ρ_mask(t) 终点掩码比

    # —— 分层 lr ——
    # 旧 PAC 锚定课程（§3.4 式 21）已于 2026-12-25 移除；仅保留静态参数分层：
    # anchor_modality 指定锚模态（基准 lr），另一模态前端/解码器用 new_modality_lr_scale。
    anchor_modality: str = "image"   # 锚模态：image / text
    new_modality_lr_scale: float = 3.0  # 新模态前端/解码器参数组 lr 倍数（静态，无课程调度）

    # —— PSCO 状态依赖收缩算子（§3.7.3）：Z 空间自映射 Ψ_h，谱夹层防塌缩 ——
    psi_enabled: bool = True         # 启用 PsiLayer（§3.7.3 算子层，防塌缩第三层，已接入默认训练）
    psi_transient_steps: int = 2     # 瞬态段串行步数 m（含门控 + 残差）
    psi_scan_steps: int = 16         # 渐近段并行扫描步数 N
    psi_delta: float = 0.05          # 谱夹层下界 δ
    psi_gamma: float = 0.10          # 谱夹层上界 (1-γ)
    psi_residual: str = "none"       # 非线性残差 r_h：none（线性骨架）/ mlp
    scan_backend: str = "auto"       # Ψ 渐近段扫描内核：auto（有 CUDA 则 fla>mamba，否则 torch）/ fla / mamba / torch（model/scan.py；fla/mamba 为 pyproject 可选 extra，CPU 冒烟恒回退 torch）
    psi_readout_weight: float = 0.1  # 读出头锚定损失权重（防线 2）
    psi_var_weight: float = 0.1      # 方差正则权重（防线 3）
    psi_stop_weight: float = 0.1     # §3.7 L_stop 不动点/停止正则：Ψ_h(Z_clean)≈Z_clean（读端退化为恒等）
    psi_consist_weight: float = 0.1  # §3.7 L_consist 路径无关一致性：Ψ_h(Z_ctx)≈Z_tgt（改端变换到目标）
    psi_gen_weight: float = 0.1      # §3.9 生成 = D(Ψ(Z))：解码算子不动点 Z*=Ψ(Z_ctx) 重建目标（接通「算子→不动点→解码→生成」）
    # —— §3.7.3 防线 4：h 信息量约束（VICReg 方差 + 协方差，防 h 塌缩为常数 → 算子退化为常值映射）——
    psi_h_var_weight: float = 0.8    # h 的方差下界 relu(1−σ_j)：σ=0（常数塌缩）处取严格正值 1（Lean 已证 AntiCollapse.lean）。实测 h 塌缩最严重，0.1→0.5→0.8。
    psi_h_cov_weight: float = 0.3    # h 的协方差去相关：防 h 各维度冗余、退化为低秩子空间
    psi_h_ac_buffer: bool = True     # §2.2.8 实现补强第 5 条（命题 B）：h 的反塌缩统计跨 grad_accum microbatch 合并（与对齐投影 AC buffer 同语义），把 h 方差/协方差的有效样本从 B 扩到 grad_accum·B，降低估计噪声、补回组间信号；False 退回 per-microbatch（单因子对照用）
    psi_var_ac_buffer: bool = True   # §2.2.14.16.1：psi 输出 Z* 的方差正则（防线 3）接入 M̄，在 B_eff 上估；False 退回 per-microbatch 矩（单因子对照）
    # 修复 2 token_rank（IPR）已移除（2026-12-03 精简）：IPR 是协方差谱熵，零集被 token_spectral 蕴含
    # （{C=I}⇒满秩⇒IPR→最大），由谱势统一承担；token_ipr 诊断标量仍保留作监测。
    # —— §3.7.3 防线 5：轨迹非平凡性（瞬态段首步位移下界，防算子首步跳不动点/瞬态段被跳过）——
    psi_nontriv_weight: float = 0.1  # 首步位移下界惩罚权重
    psi_nontriv_eps: float = 0.1     # 首步位移下界阈值（设计断言，须实测标定）

    # —— Flow Matching（§4.1）：潜空间速度场 v_ψ，欧氏 OT 直线基线（测地整流/RFM 后续阶段）——
    flow_enabled: bool = True        # 启用速度场（§4.1.2 无条件生成，z_0=噪声 → z_1=冻结目标 Z）
    flow_depth: int = 2              # v_ψ 主干层数（位置混合）
    flow_loop_depth: int = 1         # DEV §4.1.12：同一组 flow_depth block 的深度回环次数；1=旧路径
    flow_heads: int = 4              # v_ψ 注意力头数（需整除 d）
    flow_steps: int = 8              # Euler 采样步数（§4.1.4）
    flow_weight: float = 0.1         # 流匹配损失权重（§4.1.2）
    flow_cond_enabled: bool = True   # 条件流（§4.1.8）：text→image / image→text 跨模态，z_0=噪声、c=源模态 Z
    flow_cond_weight: float = 0.1    # 条件流损失权重
    flow_adaln: bool = False         # 速度场主干：True=DiT AdaLN-Zero 条件（规模化档），False=加法注入（冒烟档）
    grad_checkpoint: bool = False    # 梯度检查点（显存优化）：重计算各层激活，省激活显存（规模档开）
    compile: bool = True             # torch.compile 训练热路径（CUDA 融合主干/预测器/解码器算子；config 默认开，CPU 由 train.py 设备守卫 + dev/launch_train.sh --compile 0 保护）

    # —— 主干 SSM 选择性扫描后端（math.md §3.7.4，Lean SelectiveScanSpectral 已证）——
    # 把 SSMBlock 内部手写对角扫描换成真 mamba_ssm.selective_scan：学到的 A=-exp(A_log)<0，
    # 输入依赖 Δ=clip(softplus(·),Δ_min,Δ_max)，Ā=exp(Δ⊙A)∈(0,1)（命题0 自动满足谱夹层上界）。
    # ssm_selective=False 时逐字等价旧行为（手写 SSMBlock + psco associative_scan），零破坏。
    # True 时 CUDA+mamba 可用走融合核，否则回退同一递推的 torch 实现（CPU 冒烟可跑，数值与 GPU 等价）。
    ssm_selective: bool = False      # 启用选择性扫描后端（auto：CUDA 且任一主干∈{mamba,hybrid} 时开）
    ssm_delta_min: float = 0.001     # Δ clip 下界 >0：保证 Ā=exp(ΔA)<1 且不瞬间塌缩（§3.7.4 诚实边界）
    ssm_delta_max: float = 1.0       # Δ clip 上界：与 A∈[A_lo,A_hi] 一起把 Ā 夹进谱夹层（命题1）
    ssm_spec_gamma: float = 0.05     # L_spec 上界余量 γ：软惩罚 Ā>1-γ（§3.7.4，默认 0 权重=关闭）
    ssm_spec_weight: float = 0.0     # L_spec 权重（>0 时兜底上界远离 1；默认 0 逐字等价旧行为）
    # C195c：SSM 扫描分支残差缩放。1.0=旧行为；<1 减弱因果低通 token mixing。
    ssm_scan_residual_scale: float = 1.0
    # C282：state=直接返回前缀扫描状态（旧行为）；cd_rms=输入相关 C + 局部 D
    # + 逐通道 RMS 门控读出。结构开关，resume 必须沿用，换结构用 init-from。
    ssm_readout: str = "state"
    # C307：仅 cd_rms 的 D/gamma 初始化标准差；0=C288 零初始化。C 仍恒等初始化。
    ssm_readout_init_std: float = 0.0
    # C307：读出参数独立 LR 倍率；1=留在原 shared/new 参数组，>1 建独立组。
    ssm_readout_lr_scale: float = 1.0
    # C12：SSM norm1 前逐序列有效 token 共模插值 x-λ·mean(x)；0=旧路径，1=完整去共模。
    # 只改变扫描分支输入，不改残差主路；不是跨样本统计或新的反塌缩损失（DEV §2.2.16-c12）。
    ssm_token_center: float = 0.0

    # —— EBReg 反塌缩 score 场（§2.2.9 速度-分数对偶）：复用 Flow 速度场主干 + score 头 ——
    # Lean `velocity_score_duality` 证明 OT 直线路径下速度 u 与 score s 仿射等价，可共享主干只换一个头。
    # score 头由 DSM（去噪 score matching）训练、entropy_max 把 encoder 推向最大熵目标 N(0,I)。
    score_enabled: bool = True         # 启用 score 头（VelocityField 共享主干双头）
    score_dsm_weight: float = 0.1      # DSM score 训练权重（训 score 头拟合 Z 的 score）
    score_anchor_weight: float = 0.1   # score 锚权重（encoder 反塌缩：‖z+s_ψ(z)‖² 最小化 = 推向 N(0,I)）
    score_valid_mask: bool = False     # C151：开启后 score/DSM 主干屏蔽 pad key，损失只按有效 B·L·d 元素归一化
    score_sigma_min: float = 0.01      # DSM 噪声尺度下界
    score_sigma_max: float = 1.0       # DSM 噪声尺度上界
    score_anchor_sigma: float = 0.1    # score 锚的平滑评估尺度

    # —— 课程模式（trunk 入口 training/curriculum.py）——
    # 旧多阶段课程（§3.4.2 平稳性门控）与 PAC 调度已于 2026-12-25 移除并归档。
    # "stream"（默认）固化最新主线 fresh-stream 实验配方：单阶段全损失静态开启、
    # 静态 lr，唯一随步数变化的是 cross-mask ratio 在 curriculum_schedule_steps
    # 内 0.2→0.8 线性爬升后恒定。"none" 不提供课程 horizon，归一化分母沿用 steps。
    # 实验性课程扩展放 model/optin/config.py + training/optin/curriculum.py（默认关闭）。
    curriculum_mode: str = "stream"
    curriculum_schedule_steps: int = 300   # stream 配方默认 schedule_steps（最新实验 300）
    flow_in_pretrain: bool = False         # 主预训是否计算 flow 损失；False ⇒ Flow 仅在冻结 E 的 train_flow_stage

    @property
    def vision_patch(self) -> int:
        """图像前端的 patch 边长：siglip2 用 16（SigLIP-2），patch 前端用 patch_size。"""
        return 16 if self.image_frontend == "siglip2" else self.patch_size

    @property
    def n_patches(self) -> int:
        return (self.image_size // self.vision_patch) ** 2

    @property
    def width(self) -> int:
        """模态前端宽度 d_hidden；0 时与 d 绑定。"""
        return self.hidden_dim or self.dim

    @property
    def text_len(self) -> int:
        """兼容数据入口的只读别名；文本长度不再等于图像 token 数。"""
        return self.text_max_len


@dataclass
class MJEPAConfig(OptInConfig, _TrunkConfig):
    """多模态 JEPA 的超参：默认主干字段 + opt-in 字段 mixin。"""

    pass


PRESETS = {
    # 冒烟档：前端与核心均可在 CPU 上快速验证；depth 仍控制解码器。
    "tiny": dict(image_size=32, patch_size=8, dim=64, depth=2, heads=4,
                 text_max_len=16, frontend_depth=1, core_depth=1,
                 core_attn_layers=1, attn_layers=1),
    "small": dict(image_size=32, patch_size=8, dim=128, depth=4, heads=8,
                  text_max_len=16, frontend_depth=2, core_depth=2,
                  core_attn_layers=1, attn_layers=1),
    "base": dict(image_size=64, patch_size=8, dim=256, depth=6, heads=8,
                 text_max_len=64, frontend_depth=4, core_depth=2,
                 core_attn_layers=2, attn_layers=2),
    # 中型：主干宽、潜空间窄，d = d_hidden / 4（冲生成，§2.2.7 允许 r∈[4,16]，d 翻倍给生成中间表示更多容量）。
    # Flow 速度场加深 + DiT AdaLN-Zero 冲生成质量（§4.1：flow_depth=12、flow_adaln=True、flow_steps=20）。
    # embed_factor=128：LLaDA 大词表（~126k）的 ALBERT 式低秩分解（V×F + F×H），单卡显存必需；
    #   tiny/small 用 char 词表且 hidden_dim 小，保持 0（关闭）。§2.2.7。
    # 生产档的前端与共享核心分别配置深度和 attention/SSM 层数；depth 只控制解码器，
    # 不能再用旧的 depth=24/32 推断主干层数。--attn-layers 只覆盖前端，核心由 core_attn_layers 控制。
    # 基类 attn_layers 默认 2 留给 tiny/small/base 冒烟档（保留 SSM 路径覆盖）；build_backbone 会钳位到前端深度。
    "0.3b": dict(image_size=256, patch_size=8, hidden_dim=1024, dim=256, depth=24, heads=16, share_trunk=True,
                encoder="hybrid", trunk_backbone="transformer", decoder="hybrid", core_norm_kind="layernorm",
                text_head_lowrank_rank=16,
                text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
                embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "1b": dict(image_size=256, patch_size=8, hidden_dim=2048, dim=512, depth=24, heads=16, share_trunk=True,
                encoder="hybrid", trunk_backbone="transformer", decoder="hybrid", core_norm_kind="layernorm",
               text_head_lowrank_rank=16,
               text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "3b": dict(image_size=512, patch_size=8, hidden_dim=3072, dim=768, depth=32, heads=32, share_trunk=True,
               encoder="hybrid", trunk_backbone="transformer", decoder="hybrid", core_norm_kind="layernorm",
               text_head_lowrank_rank=16,
               text_max_len=4096, frontend_depth=10, core_depth=8, core_attn_layers=2, attn_layers=8,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "7b": dict(image_size=512, patch_size=8, hidden_dim=4096, dim=1024, depth=32, heads=32, share_trunk=True,
               encoder="hybrid", trunk_backbone="transformer", decoder="hybrid", core_norm_kind="layernorm",
               text_head_lowrank_rank=16,
               text_max_len=4096, frontend_depth=14, core_depth=8, core_attn_layers=2, attn_layers=10,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
}

# 0.3B 真实数据对齐实验的"事实默认配方"（C585/C620/C622 全一致使用；2026-12-17 固化）。
# 结构/训练选项在此显式给定，避免每次用长 CLI 重写；M4 cross-attn 与 bf16 落盘等
# 通用默认来自 MJEPAConfig/TrainDefaults。W_raw 帧（head_frame_init）与 16k 保护基
# （pooled_protect_basis）是每个 init 专属的标定产物，不写死路径：使用本 preset 时
# 必须显式传 --head-frame-init 与 --pooled-protect-basis，缺任一在 build_config
# 阶段 fail-closed（require_head_frame_init=True / rank>0 校验）。
PRESETS["0.3b_real"] = {
    **PRESETS["0.3b"],
    "image_size": 256,
    "text_max_len": 64,
    "encoder": "hybrid",
    # C585/C620/C622 历史 pin：共享主干保留旧 hybrid，不随 2026-12-25 新默认切换。
    "trunk_backbone": "hybrid",
    "decoder": "hybrid",
    # 历史事实配方（C585/C620/C622）显式 pin 旧结构（scalar_rms + 旧 SAP 三开关），
    # 与 2026-12-24 起的生产默认（layernorm + cosine/ρ/bound_unit）区分。
    "core_norm_kind": "scalar_rms",
    "image_frontend": "siglip2",
    "siglip2_model": "google/siglip2-base-patch16-224",
    "freeze_vision": True,
    "text_frontend": "siglip2_text",
    "siglip2_text_model": "google/siglip2-base-patch16-224",
    "freeze_text_tower": True,
    "freeze_frontend_txt": True,
    "freeze_frontend_img": True,
    "native_text_no_mask": True,
    "native_text_no_mask_target": False,
    "text_mask_ratio": -1.0,
    "native_pool_text_last_nomask": False,
    "native_pool_distill_weight": 0.5,
    "native_pool_residual_weight": 0.05,
    "native_pool_shared_adapter": True,
    "sample_pool_kind": "mean",
    "pooled_unmasked_tap": False,
    "pooled_stream_frame": True,
    "pooled_stream_frame_lam": 1e-2,
    "pooled_stream_frame_decay": 1.0,
    "pooled_stream_frame_refresh": 10,
    "pooled_stream_frame_min_rows": 64,
    "anchor_frozen": True,
    "gram_anchor_weight": 0.1,
    "cross_text_all_mask_query": True,
    "cross_weight": 0.5,
    "cross_txt_weight": 0.5,
    "cross_txt_q_adapter": "lif",
    "cross_txt_q_adapter_steps": 4,
    "token_frontend_center_anchor_weight": 0.1,
    # C620/C622 实际均启用 token_center_anchor=0.1/min_energy=0.01（日志分项非零）。
    "token_center_anchor_weight": 0.1,
    "token_center_anchor_min_energy": 0.01,
    "text_head_lowrank_rank": 0,
    "compile": False,
    "grad_checkpoint": False,
    # 第 2 节：W_raw 坐标保持帧 + 96 维 head 坐标保护（artifact 路径按 init 提供）
    "require_head_frame_init": True,
    "pooled_protect_rank": 96,
    "pooled_protect_mode": "head",
    "head_frame_init": "",
    "pooled_protect_basis": "",
    # 第 2 节：M4 decoder 源 cross-attn（显式写出，不依赖后续全局默认变更）
    "decoder_source_skip": 0.0,
    "decoder_source_cross_attn": True,
    "decoder_block_source_attn": False,
    "decoder_cross_attn_lr_scale": 25.0,
    "decoder_cross_attn_gate_learnable": False,
    "decoder_cross_attn_gate_value": 1.0,
    "decoder_cross_attn_bounded_linear": False,
    "decoder_cross_attn_bound_out_norm": False,
    "decoder_cross_attn_bound_out_unit": False,
    "decoder_cross_attn_qk_norm": "none",
    "decoder_source_content_line": False,
    "decoder_source_content_alpha": 0.5,
}

# 0.3B fresh-stream 真实训练默认配方（C935–C955 逐 100/200 步连续续训使用；
# 2026-12-24 固化）。相对 `0.3b` 仅列实际生效的模型配置差异；训练编排默认
# （B=1、g=4、max_grad_norm=1.0、bf16、确定性运行时）来自 TrainDefaults。
# 该 preset 模型配置等价于 C955 run_train_chunk.sh 的全部模型 flag，旧
# `0.3b_real` 保持 C585/C620/C622 历史 pin 不变。真实数据 manifest/初始化
# ckpt/step 仍由入口显式提供。
PRESETS["0.3b_stream"] = {
    **PRESETS["0.3b"],
    "text_max_len": 64,
    "image_frontend": "siglip2",
    "text_frontend": "siglip2_text",
    "freeze_frontend_txt": True,
    "freeze_frontend_img": True,
    "native_text_no_mask": True,
    "pooled_stream_frame": True,
    "pooled_stream_frame_lam": 0.01,
    "compile": False,
    "grad_checkpoint": False,
    "cross_text_all_mask_query": True,
    "native_pool_distill_weight": 0.5,
    "native_pool_residual_weight": 0.05,
    "native_pool_shared_adapter": True,
    "sample_pool_kind": "mean",
    "teacher_global_token": True,
    "raw_teacher_mean_weight": 1.0,
    "semantic_pool_token": True,
    "semantic_pool_lr_scale": 10.0,
    "semantic_pool_stopgrad_non_rta": True,
    "encoder_co_train_guard": "on",
    "co_train_mean_pr_weight": 20.0,
    "co_train_mean_pr_r": 2,
    "pooled_mean_pr_weight": 20.0,
    "pooled_mean_pr_target_r": 2,
    "pooled_mean_pr_side": "text",
    "pooled_mean_pr_memory_capacity": 32,
    "token_frontend_center_anchor_weight": 0.1,
    "token_center_anchor_weight": 0.1,
    "cross_txt_q_adapter": "lif",
    "sample_contrast_weight": 0.0,
}

# 0.3B fresh-stream 长文本阶梯：继承 0.3b_stream 全部配方（冻结 SigLIP2 文本塔、
# semantic_pool_token 等），仅把 text_max_len 扩到 128/256/512 并开启冻结塔分段
# 编码（DEV §4.1.20）。前 64 位塔特征与单段路径逐位一致，用于条件段 + 格式/schema
# + 响应的长文本实验；仍需显式提供真实数据 manifest / 初始化 ckpt。
PRESETS["0.3b_stream_text128"] = {
    **PRESETS["0.3b_stream"],
    "text_max_len": 128,
    "text_tower_segment": True,
    "cross_text_mask_preserve_condition": True,
}
PRESETS["0.3b_stream_text256"] = {
    **PRESETS["0.3b_stream"],
    "text_max_len": 256,
    "text_tower_segment": True,
    "cross_text_mask_preserve_condition": True,
}
PRESETS["0.3b_stream_text512"] = {
    **PRESETS["0.3b_stream"],
    "text_max_len": 512,
    "text_tower_segment": True,
    "cross_text_mask_preserve_condition": True,
}

# 0.3B 文本长度阶梯（text_max_len=128/256/512）：基于 0.3b 完整架构，
# 使用默认 patch 文本前端（可训练文本嵌入 + 位置表，配 LLaDA 等词表），
# 用于多 caption 拼接 / 纯文本冒烟 / 图+文本指令的逐级文本长度实验。
# 注意：不继承 `0.3b_stream` 的冻结 SigLIP2 文本塔（塔 max_position_embeddings=64，
# text_max_len>64 会在构造/运行期显式报错）；需要冻结塔长文本时另做分段编码。
PRESETS["0.3b_text128"] = {
    **PRESETS["0.3b"],
    "text_max_len": 128,
    "text_frontend": "patch",
}
PRESETS["0.3b_text256"] = {
    **PRESETS["0.3b"],
    "text_max_len": 256,
    "text_frontend": "patch",
}
PRESETS["0.3b_text512"] = {
    **PRESETS["0.3b"],
    "text_max_len": 512,
    "text_frontend": "patch",
}


def validate_sequence_mean_memory_config(cfg, *, distributed=False):
    """Validate the opt-in C127 exact-row FIFO without changing C103 defaults."""
    target_r = int(getattr(cfg, "pooled_mean_pr_target_r", 0) or 0)
    side = str(getattr(cfg, "pooled_mean_pr_side", "both") or "both")
    if side not in ("both", "image", "text"):
        raise ValueError(
            "pooled_mean_pr_side 必须是 both/image/text 之一")
    if target_r < 0 or target_r == 1:
        raise ValueError("pooled_mean_pr_target_r 必须为 0（旧口径）或 >=2")
    ema_beta = float(getattr(cfg, "pooled_mean_pr_ema_beta", 0.0) or 0.0)
    if not (0.0 <= ema_beta <= 1.0):
        raise ValueError("pooled_mean_pr_ema_beta 必须在 [0,1]")
    capacity = int(getattr(cfg, "pooled_mean_pr_memory_capacity", 0) or 0)
    max_age = int(getattr(cfg, "pooled_mean_pr_memory_max_age", 0) or 0)
    if capacity < 0 or max_age < 0:
        raise ValueError("pooled_mean_pr_memory_capacity/max_age 必须非负")
    if capacity == 0:
        return
    weight = float(getattr(cfg, "pooled_mean_pr_weight", 0.0) or 0.0)
    eps = float(getattr(cfg, "pooled_mean_pr_eps", 1e-12) or 0.0)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("启用 pooled_mean_pr_memory 时 pooled_mean_pr_weight 必须为有限正数")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("pooled_mean_pr_eps 必须为有限非负数")
    if capacity < 3:
        raise ValueError("pooled_mean_pr_memory_capacity 必须为 0 或 >=3（保证 r>=2）")
    if distributed:
        raise ValueError("C127 sequence-mean FIFO 首版仅支持 world_size=1；"
                         "DDP 的跨 rank 行合并尚未定义")


def validate_cross_modal_config(cfg, require_content_ids=True):
    """阻止已知会造成标签泄漏、前端 id 协议错位或无效结构参数的组合。

    fresh build_config 阶段尚未读取 tokenizer，可暂时为空；tokenizer 装配后
    必须以 require_content_ids=True 复核，ckpt 恢复也走严格检查。
    """
    _zoc_w = int(getattr(cfg, "z_output_center_window", 200) or 0)
    if _zoc_w < 1:
        raise ValueError("z_output_center_window 必须 >=1")
    _zme_w = float(getattr(cfg, "z_mean_energy_barrier_weight", 0.0) or 0.0)
    _zme_r = float(getattr(cfg, "z_mean_energy_barrier_max_ratio", 0.5))
    if _zme_w < 0.0:
        raise ValueError("z_mean_energy_barrier_weight 必须非负")
    if _zme_w > 0.0 and not (0.0 < _zme_r < 1.0):
        raise ValueError("z_mean_energy_barrier_max_ratio 必须在 (0,1)")
    _tca_rank = int(getattr(cfg, "text_connector_adapter_rank", 0) or 0)
    if _tca_rank < 0:
        raise ValueError("text_connector_adapter_rank 必须非负")
    if _tca_rank > 0 and str(getattr(cfg, "text_frontend", "")) != "siglip2_text":
        raise ValueError(
            "text_connector_adapter_rank>0 需要 text_frontend=siglip2_text")
    if float(getattr(cfg, "text_connector_adapter_scale", 1.0)) < 0.0:
        raise ValueError("text_connector_adapter_scale 必须非负")
    _zbs = str(getattr(cfg, "frontend_z_bypass_source", "frontend"))
    if _zbs not in ("frontend", "tower"):
        raise ValueError("frontend_z_bypass_source 只支持 frontend|tower")
    if _zbs == "tower" and (not bool(getattr(cfg, "frontend_z_bypass", False))
                            or str(getattr(cfg, "text_frontend", "")) != "siglip2_text"):
        raise ValueError(
            "frontend_z_bypass_source=tower 需要 frontend_z_bypass=1 且 "
            "text_frontend=siglip2_text")
    # DEV §2.2.163：池化侧坐标分配（0=关闭）。
    _dss = float(getattr(cfg, "decoder_source_skip", 0.0) or 0.0)
    if not math.isfinite(_dss) or _dss < 0.0:
        raise ValueError("decoder_source_skip 必须为非负有限数")
    if bool(getattr(cfg, "decoder_source_cross_attn", False)) and str(
            getattr(cfg, "cross_text_source_access", "off")) != "off":
        raise ValueError(
            "decoder_source_cross_attn 与 cross_text_source_access=append 不能同时开启")
    _ca_lr = float(getattr(cfg, "decoder_cross_attn_lr_scale", 1.0) or 1.0)
    if not math.isfinite(_ca_lr) or _ca_lr <= 0.0:
        raise ValueError("decoder_cross_attn_lr_scale 必须为正有限数")
    _ca_gate = float(getattr(cfg, "decoder_cross_attn_gate_value", 1.0))
    if not math.isfinite(_ca_gate) or _ca_gate < 0.0:
        raise ValueError("decoder_cross_attn_gate_value 必须为非负有限数")
    if _ca_gate != 1.0 and not bool(getattr(cfg, "decoder_source_cross_attn", False)):
        raise ValueError(
            "decoder_cross_attn_gate_value!=1 需要 decoder_source_cross_attn=True")
    _ca_cap = float(getattr(cfg, "decoder_cross_attn_msg_ratio_cap", 0.0) or 0.0)
    if not math.isfinite(_ca_cap) or _ca_cap < 0.0:
        raise ValueError("decoder_cross_attn_msg_ratio_cap 必须为非负有限数")
    if _ca_cap > 0.0 and not bool(getattr(cfg, "decoder_source_cross_attn", False)):
        raise ValueError(
            "decoder_cross_attn_msg_ratio_cap>0 需要 decoder_source_cross_attn=True")
    if bool(getattr(cfg, "decoder_block_source_attn", False)) and not bool(
            getattr(cfg, "decoder_source_cross_attn", False)):
        raise ValueError(
            "decoder_block_source_attn 需要 decoder_source_cross_attn=True")
    if str(getattr(cfg, "decoder_cross_attn_msg_cap_mode", "hard")) not in (
            "hard", "soft"):
        raise ValueError("decoder_cross_attn_msg_cap_mode 只支持 hard|soft")
    if str(getattr(cfg, "decoder_cross_attn_qk_norm", "none")) not in (
            "none", "cosine"):
        raise ValueError("decoder_cross_attn_qk_norm 只支持 none|cosine")
    if str(getattr(cfg, "decoder_cross_attn_qk_norm", "none")) == "cosine" and not bool(
            getattr(cfg, "decoder_source_cross_attn", False)):
        raise ValueError(
            "decoder_cross_attn_qk_norm=cosine 需要 decoder_source_cross_attn=True")
    if bool(getattr(cfg, "decoder_cross_attn_bounded_linear", False)):
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_cross_attn_bounded_linear 需要 decoder_source_cross_attn=True")
        if bool(getattr(cfg, "decoder_cross_attn_gate_learnable", False)):
            raise ValueError(
                "decoder_cross_attn_bounded_linear 需要固定 gate（gate_learnable=False）")
        if _ca_cap > 0.0:
            raise ValueError(
                "decoder_cross_attn_bounded_linear 与 msg_ratio_cap>0 不能同时开启")
    if bool(getattr(cfg, "decoder_cross_attn_bound_out_norm", False)):
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_cross_attn_bound_out_norm 需要 decoder_source_cross_attn=True")
        if bool(getattr(cfg, "decoder_cross_attn_gate_learnable", False)):
            raise ValueError(
                "decoder_cross_attn_bound_out_norm 需要固定 gate（gate_learnable=False）")
        if bool(getattr(cfg, "decoder_cross_attn_bounded_linear", False)):
            raise ValueError(
                "decoder_cross_attn_bound_out_norm 与 bounded_linear 不能同时开启")
        if _ca_cap > 0.0:
            raise ValueError(
                "decoder_cross_attn_bound_out_norm 与 msg_ratio_cap>0 不能同时开启")
    if bool(getattr(cfg, "decoder_cross_attn_bound_out_unit", False)):
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_cross_attn_bound_out_unit 需要 decoder_source_cross_attn=True")
        if bool(getattr(cfg, "decoder_cross_attn_gate_learnable", False)):
            raise ValueError(
                "decoder_cross_attn_bound_out_unit 需要固定 gate（gate_learnable=False）")
        if bool(getattr(cfg, "decoder_cross_attn_bounded_linear", False)):
            raise ValueError(
                "decoder_cross_attn_bound_out_unit 与 bounded_linear 不能同时开启")
        if bool(getattr(cfg, "decoder_cross_attn_bound_out_norm", False)):
            raise ValueError(
                "decoder_cross_attn_bound_out_unit 与 bound_out_norm 不能同时开启")
        # C755 / DEV §2.2.247: bound_out_unit 与 msg_ratio_cap>0 可组合；
        # unit out_proj 约束谱范数，msg_ratio_cap 约束逐 token 相对幅度
        # （Lean DecoderSourceCrossAttnCap.postGate_capScale_ratio_le）。
    if bool(getattr(cfg, "decoder_source_content_line", False)):
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_source_content_line 需要 decoder_source_cross_attn=True")
        if not bool(getattr(cfg, "decoder_cross_attn_bounded_linear", False)):
            raise ValueError(
                "decoder_source_content_line 需要 decoder_cross_attn_bounded_linear=True")
        if str(getattr(cfg, "decoder_cross_attn_qk_norm", "none")) != "cosine":
            raise ValueError(
                "decoder_source_content_line 需要 decoder_cross_attn_qk_norm=cosine")
    _ca_alpha = float(getattr(cfg, "decoder_source_content_alpha", 0.5))
    if not (0.0 <= _ca_alpha <= 1.0):
        raise ValueError("decoder_source_content_alpha 必须在 [0,1] 内")
    # DEV §2.2.337 QCSR：cosine logits 上叠加 pre-norm query-key 内积残差通道。
    _ca_sdot = float(getattr(
        cfg, "decoder_cross_attn_source_dot_alpha", 0.0) or 0.0)
    if not math.isfinite(_ca_sdot) or _ca_sdot < 0.0:
        raise ValueError(
            "decoder_cross_attn_source_dot_alpha 必须为非负有限数，"
            f"收到 {_ca_sdot}")
    _ca_sdot_mode = str(getattr(
        cfg, "decoder_cross_attn_source_dot_mode", "bounded_debias")
        or "bounded_debias")
    if _ca_sdot_mode not in ("raw", "bounded_debias"):
        raise ValueError(
            "decoder_cross_attn_source_dot_mode 只支持 raw|bounded_debias，"
            f"收到 {_ca_sdot_mode!r}")
    if _ca_sdot > 0.0:
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_cross_attn_source_dot_alpha>0 需要 "
                "decoder_source_cross_attn=True")
        if str(getattr(cfg, "decoder_cross_attn_qk_norm", "none")) != "cosine":
            raise ValueError(
                "decoder_cross_attn_source_dot_alpha>0 需要 "
                "decoder_cross_attn_qk_norm=cosine")
    # DEV §2.2.339 QCSR-RR：有界注意力下源 token 值残差归一化读出。
    _ca_sres = float(getattr(
        cfg, "decoder_cross_attn_source_resid_gain", 0.0) or 0.0)
    if not math.isfinite(_ca_sres) or _ca_sres < 0.0:
        raise ValueError(
            "decoder_cross_attn_source_resid_gain 必须为非负有限数，"
            f"收到 {_ca_sres}")
    if _ca_sres > 0.0:
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_cross_attn_source_resid_gain>0 需要 "
                "decoder_source_cross_attn=True")
        if str(getattr(cfg, "decoder_cross_attn_qk_norm", "none")) != "cosine":
            raise ValueError(
                "decoder_cross_attn_source_resid_gain>0 需要 "
                "decoder_cross_attn_qk_norm=cosine")
        if _ca_sdot <= 0.0:
            raise ValueError(
                "decoder_cross_attn_source_resid_gain>0 需要 "
                "decoder_cross_attn_source_dot_alpha>0")
        if _ca_sdot_mode != "bounded_debias":
            raise ValueError(
                "decoder_cross_attn_source_resid_gain>0 需要 "
                "decoder_cross_attn_source_dot_mode=bounded_debias")
    # DEV §2.2.340 QCSR-VRA：value 残差语义对齐 logits（block+final SCA）。
    _ca_vra = float(getattr(
        cfg, "decoder_cross_attn_value_resid_align_gain", 0.0) or 0.0)
    if not math.isfinite(_ca_vra) or _ca_vra < 0.0:
        raise ValueError(
            "decoder_cross_attn_value_resid_align_gain 必须为非负有限数，"
            f"收到 {_ca_vra}")
    if _ca_vra > 0.0:
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_cross_attn_value_resid_align_gain>0 需要 "
                "decoder_source_cross_attn=True")
        if str(getattr(cfg, "decoder_cross_attn_qk_norm", "none")) != "cosine":
            raise ValueError(
                "decoder_cross_attn_value_resid_align_gain>0 需要 "
                "decoder_cross_attn_qk_norm=cosine")
    _ppr = int(getattr(cfg, "pooled_protect_rank", 0) or 0)
    if _ppr < 0 or _ppr > int(cfg.dim):
        raise ValueError("pooled_protect_rank 必须在 [0, dim] 内")
    if _ppr > 0 and not str(getattr(cfg, "pooled_protect_basis", "") or ""):
        raise ValueError("pooled_protect_rank>0 需要 pooled_protect_basis（npz 路径；"
                         "0.3b_real 需按 init 标定的 protect_frame_teacher16k_k96.npz）")
    if bool(getattr(cfg, "require_head_frame_init", False)) and not str(
            getattr(cfg, "head_frame_init", "") or ""):
        raise ValueError(
            "require_head_frame_init=True 需要 head_frame_init（0.3b_real 需按 init "
            "标定的 W_raw 坐标保持帧 .pt）")
    _guard_mode = str(getattr(cfg, "encoder_co_train_guard", "auto") or "auto").lower()
    if _guard_mode not in ("auto", "on", "off"):
        raise ValueError("encoder_co_train_guard 只支持 auto|on|off")
    for _w_name in ("co_train_window_pr_weight", "co_train_mean_pr_weight"):
        _w = float(getattr(cfg, _w_name, 0.0) or 0.0)
        if not math.isfinite(_w) or _w < 0.0:
            raise ValueError(f"{_w_name} 必须为非负有限数")
    for _r_name in ("co_train_window_pr_r", "co_train_mean_pr_r"):
        if int(getattr(cfg, _r_name, 0) or 0) < 2:
            raise ValueError(f"{_r_name} 必须 >=2")
    for _k_name in ("co_train_window_pr_samples", "co_train_mean_pr_samples"):
        if int(getattr(cfg, _k_name, 0) or 0) < 2:
            raise ValueError(f"{_k_name} 必须 >=2")
    _ct_backend = str(getattr(cfg, "co_train_pr_backend", "fifo") or "fifo").strip().lower()
    if _ct_backend not in ("fifo", "sufficient", "ema"):
        raise ValueError("co_train_pr_backend 只支持 fifo|sufficient|ema")
    _ct_beta = float(getattr(cfg, "co_train_pr_ema_beta", 0.0) or 0.0)
    if not math.isfinite(_ct_beta) or _ct_beta < 0.0 or _ct_beta > 1.0:
        raise ValueError("co_train_pr_ema_beta 必须位于 [0,1]，0 表示按 K 推导")
    _ppm = str(getattr(cfg, "pooled_protect_mode", "head") or "head")
    if _ppm not in ("head", "core"):
        raise ValueError("pooled_protect_mode 只支持 head|core")
    if bool(getattr(cfg, "freeze_protected_head", False)) and _ppr <= 0:
        raise ValueError("freeze_protected_head 需要 pooled_protect_rank>0")
    if bool(getattr(cfg, "subspace_protected_head", False)):
        if _ppr <= 0:
            raise ValueError("subspace_protected_head 需要 pooled_protect_rank>0")
        if not str(getattr(cfg, "pooled_protect_basis", "") or ""):
            raise ValueError("subspace_protected_head 需要 pooled_protect_basis")
        if bool(getattr(cfg, "freeze_protected_head", False)):
            raise ValueError(
                "freeze_protected_head 与 subspace_protected_head 互斥")
    if _ppr > 0 and bool(getattr(cfg, "frontend_z_bypass", False)):
        raise ValueError(
            "pooled_protect_rank 与 frontend_z_bypass 不能同时开启：旁路会往保护维里加内容")
    if _ppr > 0 and float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0) > 0.0:
        raise ValueError(
            "pooled_protect_rank 与 token_spectral_floor_rel 不能同时开启："
            "谱地板是全局缩放，会破坏保护维的逐位等式")
    center = float(getattr(cfg, "ssm_token_center", 0.0))
    if not math.isfinite(center) or not 0.0 <= center <= 1.0:
        raise ValueError("ssm_token_center 必须是 [0,1] 内的有限数")
    _loss_scope = str(getattr(cfg, "loss_scope", "full")).strip()
    if _loss_scope != "full":
        _scope_tokens = [t.strip() for t in _loss_scope.split(",") if t.strip()]
        if not _scope_tokens:
            raise ValueError("loss_scope 不能为空；使用 full 或逗号分隔的损失键")
        if not all(t.isidentifier() for t in _scope_tokens):
            raise ValueError(f"loss_scope 含非法损失键: {_scope_tokens}")
    if (_loss_scope == "paired_only"
            and float(getattr(cfg, "sample_contrast_weight", 0.0) or 0.0) <= 0.0):
        raise ValueError("loss_scope=paired_only 需要 sample_contrast_weight>0")
    if (getattr(cfg, "cross_text_dense_ce", False)
            and not getattr(cfg, "cross_text_all_mask_query", False)):
        raise ValueError("cross_text_dense_ce=True 要求 cross_text_all_mask_query=True")
    _qmask_choices = tuple(getattr(cfg, "cross_text_query_mask_choices", ()) or ())
    if _qmask_choices:
        if any(str(x) not in ("all", "partial", "single") for x in _qmask_choices):
            raise ValueError("cross_text_query_mask_choices 只支持 all|partial|single")
        if getattr(cfg, "cross_text_dense_ce", False):
            raise ValueError("cross_text_query_mask_choices 不支持 cross_text_dense_ce=True")
        if str(getattr(cfg, "cross_text_gen_point", "reader")) != "reader":
            raise ValueError("cross_text_query_mask_choices 要求 cross_text_gen_point=reader")
    # DEV §2.2.312 PSO-Loss v1 A1a（仅共享 CE 加权；默认关闭，不改旧路径）。
    _pso_on = bool(getattr(cfg, "predictability_stratified_loss", False))
    _pso_shared_w = float(getattr(cfg, "predictability_shared_weight", 0.5))
    _pso_cap = float(getattr(cfg, "predictability_weight_cap", 10.0))
    _pso_manifest = str(getattr(cfg, "predictability_weights_manifest", "") or "")
    _pso_manifest_sha = str(getattr(cfg, "predictability_manifest_sha", "") or "")
    if not math.isfinite(_pso_shared_w) or _pso_shared_w < 0.0:
        raise ValueError("predictability_shared_weight 必须为有限非负数")
    if not math.isfinite(_pso_cap) or _pso_cap <= 0.0:
        raise ValueError("predictability_weight_cap 必须为有限正数")
    if str(getattr(cfg, "predictability_cross_target_mode", "dense_all_mask")) != "dense_all_mask":
        raise ValueError("predictability_cross_target_mode 仅支持 dense_all_mask")
    if str(getattr(cfg, "predictability_apply_modalities", "text")) != "text":
        raise ValueError("阶段 1 predictability_apply_modalities 仅支持 text")
    if bool(getattr(cfg, "predictability_apply_jepa", False)):
        raise ValueError("阶段 1 predictability_apply_jepa 必须为 False（JEPA/image 侧留待阶段 2）")
    if bool(getattr(cfg, "predictability_residual_stopgrad", False)):
        raise ValueError(
            "A1a 实现仅支持 predictability_residual_stopgrad=False；"
            "完整 A1 残差 stop-grad 需另立实现与预注册"
        )
    if _pso_manifest_sha and len(_pso_manifest_sha) != 64:
        raise ValueError("predictability_manifest_sha 必须为 64 位 SHA256 十六进制")
    if _pso_on:
        if not _pso_manifest:
            raise ValueError("predictability_stratified_loss=True 需要 predictability_weights_manifest")
        if not Path(_pso_manifest).is_file():
            raise ValueError(f"predictability_weights_manifest 不存在: {_pso_manifest}")
        if not bool(getattr(cfg, "cross_text_all_mask_query", False)):
            raise ValueError("PSO-Loss 要求 cross_text_all_mask_query=True（全 mask 内容 query）")
        if _qmask_choices:
            raise ValueError("PSO-Loss 要求 cross_text_query_mask_choices 为空（不使用 partial/single 可见上下文 query）")
        if bool(getattr(cfg, "pgsa_nrs_enabled", False)):
            raise ValueError("PSO-Loss 阶段 1 要求 PGSA 关闭（pgsa_nrs_enabled=False）")
    # DEV §2.2.314 文本补全任务（prefix→suffix，opt-in，默认关闭）。
    _tcomp_w = float(getattr(cfg, "text_comp_weight", 0.0) or 0.0)
    _tcomp_r = float(getattr(cfg, "text_comp_ratio", 0.5))
    if not math.isfinite(_tcomp_w) or _tcomp_w < 0.0:
        raise ValueError("text_comp_weight 必须为有限非负数")
    if not math.isfinite(_tcomp_r) or not (0.0 < _tcomp_r < 1.0):
        raise ValueError("text_comp_ratio 必须在 (0,1)")
    if int(getattr(cfg, "text_comp_split_token_id", -1)) < -1:
        raise ValueError("text_comp_split_token_id 必须 >= -1")
    # DEV §2.2.315 图像接地文本补全（grounded prefix→suffix，opt-in，默认关闭）。
    _gtcomp_w = float(getattr(cfg, "grounded_text_comp_weight", 0.0) or 0.0)
    _gtcomp_r = float(getattr(cfg, "grounded_text_comp_ratio", 0.5))
    if not math.isfinite(_gtcomp_w) or _gtcomp_w < 0.0:
        raise ValueError("grounded_text_comp_weight 必须为有限非负数")
    if not math.isfinite(_gtcomp_r) or not (0.0 < _gtcomp_r < 1.0):
        raise ValueError("grounded_text_comp_ratio 必须在 (0,1)")
    # DEV §2.2.330 无提示词 I2T 辅助（opt-in，默认 0 关闭）。
    _ctnp_w = float(getattr(cfg, "cross_text_no_prompt_weight", 0.0) or 0.0)
    if not math.isfinite(_ctnp_w) or _ctnp_w < 0.0:
        raise ValueError("cross_text_no_prompt_weight 必须为有限非负数")
    # DEV §2.2.332 SMI（opt-in，默认 0 关闭）。
    _smi_w = float(getattr(cfg, "style_meta_invariance_weight", 0.0) or 0.0)
    if not math.isfinite(_smi_w) or _smi_w < 0.0:
        raise ValueError("style_meta_invariance_weight 必须为有限非负数")
    # DEV §2.2.332 (f) 几何修复字段校验（默认 0 无操作；非零几何权重需要 SMI 开关）。
    _smi_ref_w = float(getattr(cfg, "style_meta_invariance_ref_weight", 0.0) or 0.0)
    _smi_beta = float(getattr(cfg, "style_meta_invariance_ref_beta", 0.0) or 0.0)
    _smi_sep_w = float(getattr(cfg, "style_meta_invariance_sep_weight", 0.0) or 0.0)
    _smi_sep_m = float(getattr(cfg, "style_meta_invariance_sep_margin", 0.0) or 0.0)
    _smi_qsize = int(getattr(cfg, "style_meta_invariance_queue_size", 0) or 0)
    _smi_tr_w = float(getattr(cfg, "style_meta_invariance_trust_weight", 0.0) or 0.0)
    _smi_gs = float(getattr(cfg, "style_meta_invariance_sap_grad_scale", 1.0))
    if not math.isfinite(_smi_gs) or _smi_gs < 0.0:
        raise ValueError("style_meta_invariance_sap_grad_scale 必须为有限非负数")
    for _name, _val in (
            ("style_meta_invariance_ref_weight", _smi_ref_w),
            ("style_meta_invariance_ref_beta", _smi_beta),
            ("style_meta_invariance_sep_weight", _smi_sep_w),
            ("style_meta_invariance_sep_margin", _smi_sep_m),
            ("style_meta_invariance_trust_weight", _smi_tr_w)):
        if not math.isfinite(_val) or _val < 0.0:
            raise ValueError(f"{_name} 必须为有限非负数")
    if _smi_qsize < 0:
        raise ValueError("style_meta_invariance_queue_size 必须 >= 0")
    if (_smi_ref_w > 0.0 or _smi_sep_w > 0.0 or _smi_tr_w > 0.0) and _smi_w <= 0.0:
        raise ValueError(
            "SMI 几何修复项（ref/sep/trust）非零权重需要 style_meta_invariance_weight>0")
    if _smi_ref_w > 0.0 and _smi_beta <= 0.0:
        raise ValueError("style_meta_invariance_ref_weight>0 需要 ref_beta>0")
    if _smi_sep_w > 0.0:
        if _smi_sep_m <= 0.0:
            raise ValueError("style_meta_invariance_sep_weight>0 需要 sep_margin>0")
        if _smi_qsize < 2:
            raise ValueError("style_meta_invariance_sep_weight>0 需要 queue_size>=2")
    # DEV §2.2.317 图像 masked-region 补全（I2I，opt-in，默认关闭）。
    _icomp_w = float(getattr(cfg, "image_comp_weight", 0.0) or 0.0)
    _icomp_r = float(getattr(cfg, "image_comp_ratio", 0.5))
    if not math.isfinite(_icomp_w) or _icomp_w < 0.0:
        raise ValueError("image_comp_weight 必须为有限非负数")
    if not math.isfinite(_icomp_r) or not (0.0 < _icomp_r < 1.0):
        raise ValueError("image_comp_ratio 必须在 (0,1)")
    if bool(getattr(cfg, "text_tower_segment", False)) and str(
            getattr(cfg, "text_frontend", "patch")) != "siglip2_text":
        raise ValueError(
            "text_tower_segment=True 仅支持 text_frontend=siglip2_text")
    if bool(getattr(cfg, "text_tower_segment", False)) and str(
            getattr(cfg, "text_frontend", "patch")) != "siglip2_text":
        raise ValueError(
            "text_tower_segment=True 仅支持 text_frontend=siglip2_text")
    if bool(getattr(cfg, "cross_text_mask_preserve_condition", False)) and not (
            bool(getattr(cfg, "cross_text_all_mask_query", False)) or _qmask_choices):
        raise ValueError(
            "cross_text_mask_preserve_condition=True 需要 cross_text_all_mask_query=True "
            "或非空 cross_text_query_mask_choices")
    _mdrop = float(getattr(cfg, "modality_dropout_prob", 0.0) or 0.0)
    if not 0.0 <= _mdrop <= 1.0:
        raise ValueError(f"modality_dropout_prob 必须在 [0,1]，收到 {_mdrop}")
    _pssd_p = float(getattr(cfg, "decoder_crossattn_source_dropout_prob", 0.0) or 0.0)
    if not math.isfinite(_pssd_p) or not 0.0 <= _pssd_p <= 1.0:
        raise ValueError(
            "decoder_crossattn_source_dropout_prob 必须在 [0,1]，"
            f"收到 {_pssd_p}")
    if _pssd_p > 0.0:
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_crossattn_source_dropout_prob>0 需要 "
                "decoder_source_cross_attn=True")
        if str(getattr(cfg, "cross_text_source_access", "off")) == "append":
            raise ValueError(
                "decoder_crossattn_source_dropout_prob>0 与 "
                "cross_text_source_access=append 互斥")
    _dsc_p = float(getattr(
        cfg, "decoder_crossattn_source_corrupt_prob", 0.0) or 0.0)
    if not math.isfinite(_dsc_p) or not 0.0 <= _dsc_p <= 1.0:
        raise ValueError(
            "decoder_crossattn_source_corrupt_prob 必须在 [0,1]，"
            f"收到 {_dsc_p}")
    if _dsc_p > 0.0:
        if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_crossattn_source_corrupt_prob>0 需要 "
                "decoder_source_cross_attn=True")
        if str(getattr(cfg, "cross_text_source_access", "off")) == "append":
            raise ValueError(
                "decoder_crossattn_source_corrupt_prob>0 与 "
                "cross_text_source_access=append 互斥")
    _gen_point = str(getattr(cfg, "cross_text_gen_point", "reader"))
    if _gen_point not in ("reader", "predictor"):
        raise ValueError("cross_text_gen_point 只支持 reader|predictor")
    _src_access = str(getattr(cfg, "cross_text_source_access", "off"))
    if _src_access not in ("off", "append"):
        raise ValueError("cross_text_source_access 只支持 off|append")
    if _src_access == "append" and int(getattr(cfg, "text_max_len", 2)) < 2:
        raise ValueError("cross_text_source_access=append 需要 text_max_len>=2")
    _src_view = str(getattr(cfg, "cross_text_source_view", "off"))
    if _src_view not in ("off", "centered", "mean"):
        raise ValueError("cross_text_source_view 只支持 off|centered|mean")
    if _gen_point == "predictor":
        # C302：这些限制保证 CE 与 latent 目标共享 query/source/pred 节点，
        # 且不会在额外的 other/zero/ms 分支中绕过该节点。
        _same_point_requirements = (
            (bool(getattr(cfg, "cross_text_all_mask_query", False)),
             "cross_text_gen_point=predictor 要求 cross_text_all_mask_query=True"),
            (str(getattr(cfg, "cross_pred_query_mode", "legacy")) == "legacy",
             "cross_text_gen_point=predictor 仅支持 cross_pred_query_mode=legacy"),
            (bool(getattr(cfg, "cross_mask", True)),
             "cross_text_gen_point=predictor 要求 cross_mask=True"),
            (float(getattr(cfg, "cross_mask_weight", 0.0) or 0.0) > 0.0,
             "cross_text_gen_point=predictor 要求 cross_mask_weight>0"),
            (float(getattr(cfg, "cross_txt_weight", None)
                   if getattr(cfg, "cross_txt_weight", None) is not None
                   else getattr(cfg, "cross_weight", 0.0)) > 0.0,
             "cross_text_gen_point=predictor 要求正的文本 cross CE 权重"),
        )
        for _ok, _message in _same_point_requirements:
            if not _ok:
                raise ValueError(_message)
    update_mode = str(getattr(cfg, "modality_update_mode", "all"))
    if update_mode not in ("all", "text", "image", "text_decoder", "cycle", "phases"):
        raise ValueError("modality_update_mode 只支持 all|text|image|text_decoder|cycle|phases")
    pattern = str(getattr(cfg, "modality_update_pattern", ""))
    parsed_pattern = [x.strip() for x in pattern.split(",") if x.strip()]
    if not parsed_pattern or any(x not in ("text", "image", "joint")
                                 for x in parsed_pattern):
        raise ValueError("modality_update_pattern 只能包含 text,image,joint")
    schedule = str(getattr(cfg, "modality_update_schedule", ""))
    phases = []
    for item in schedule.split(","):
        item = item.strip()
        if not item:
            continue
        scope, sep, count = item.partition(":")
        if scope not in ("text", "image", "joint") or not sep:
            raise ValueError("modality_update_schedule 形如 text:100,image:100,joint:300")
        try:
            duration = int(count)
        except ValueError as exc:
            raise ValueError(f"非法阶段步数: {item}") from exc
        if duration <= 0:
            raise ValueError("阶段步数必须为正整数")
        phases.append((scope, duration))
    if not phases:
        raise ValueError("modality_update_schedule 不能为空")
    if str(getattr(cfg, "relation_norm_position", "pre")) not in ("pre", "post"):
        raise ValueError("relation_norm_position 只支持 pre|post")
    if str(getattr(cfg, "ssm_readout", "state")) not in ("state", "cd_rms"):
        raise ValueError("ssm_readout 只支持 state|cd_rms")
    _readout_init_std = float(getattr(cfg, "ssm_readout_init_std", 0.0))
    if not math.isfinite(_readout_init_std) or _readout_init_std < 0.0:
        raise ValueError("ssm_readout_init_std 必须为有限非负数")
    _readout_lr_scale = float(getattr(cfg, "ssm_readout_lr_scale", 1.0))
    if not math.isfinite(_readout_lr_scale) or _readout_lr_scale <= 0.0:
        raise ValueError("ssm_readout_lr_scale 必须为有限正数")
    if (str(getattr(cfg, "relation_norm_position", "pre")) == "post"
            and str(getattr(cfg, "cross_txt_reader", "attention")) == "relation_field"):
        raise ValueError("C169 post relation_norm_position 当前只支持 attention txt_from_img")
    if getattr(cfg, "cross_pred_query_mode", "legacy") not in ("legacy", "ctx", "alternate"):
        raise ValueError("cross_pred_query_mode 只支持 legacy|ctx|alternate")
    if getattr(cfg, "cross_pred_loss", "cosine") not in ("cosine", "l1"):
        raise ValueError("cross_pred_loss 只支持 cosine|l1")
    if getattr(cfg, "cross_pred_normalization", "legacy") not in ("legacy", "layered"):
        raise ValueError("cross_pred_normalization 只支持 legacy|layered")
    if getattr(cfg, "cross_pred_source_norm", "mean") not in ("mean", "sum"):
        raise ValueError("cross_pred_source_norm 只支持 mean|sum")
    if getattr(cfg, "cross_pred_target_norm", "mean") not in ("mean", "sum"):
        raise ValueError("cross_pred_target_norm 只支持 mean|sum")
    if getattr(cfg, "cross_pred_row_weight", "instance") not in ("instance", "token"):
        raise ValueError("cross_pred_row_weight 只支持 instance|token")
    if getattr(cfg, "cross_pred_missing", "renormalize") not in (
            "renormalize", "fixed_k", "legacy_target_only"):
        raise ValueError(
            "cross_pred_missing 只支持 renormalize|fixed_k|legacy_target_only")
    _cp_scale = float(getattr(cfg, "cross_pred_pair_scale", 2.0))
    if not math.isfinite(_cp_scale) or _cp_scale <= 0.0:
        raise ValueError("cross_pred_pair_scale 必须为有限正数")
    if (getattr(cfg, "cross_pred_normalization", "legacy") == "legacy"
            and getattr(cfg, "cross_pred_missing", "legacy_target_only") != "legacy_target_only"):
        raise ValueError("legacy 归一化不读取 cross_pred_missing；请勿显式混用")
    if getattr(cfg, "spectral_reg", "gauss") not in (
            "none", "gauss", "bures", "lower", "logdet", "logsq"):
        raise ValueError("spectral_reg 只支持 none|gauss|bures|lower|logdet|logsq")
    spectral_eps = float(getattr(cfg, "spectral_eps", 1e-6))
    if not math.isfinite(spectral_eps) or spectral_eps <= 0.0:
        raise ValueError("spectral_eps 必须为有限正数")
    for mod, freeze_name in (("txt", "freeze_frontend_txt"), ("img", "freeze_frontend_img")):
        if getattr(cfg, f"train_native_connector_{mod}", False) and not getattr(cfg, freeze_name, False):
            raise ValueError(f"train_native_connector_{mod}=1 要求 {freeze_name}=1")
    if (getattr(cfg, "native_pool_text_last_nomask", False)
            and float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0) <= 0.0):
        raise ValueError("native_pool_text_last_nomask=1 要求 native_pool_distill_weight>0")
    for _field in ("encoder", "decoder"):
        if str(getattr(cfg, _field, "transformer")) not in (
                "transformer", "mamba", "hybrid"):
            raise ValueError(f"{_field} 只支持 transformer|mamba|hybrid")
    _tb = str(getattr(cfg, "trunk_backbone", "") or "")
    if _tb not in ("", "transformer", "mamba", "hybrid"):
        raise ValueError("trunk_backbone 只支持 空|transformer|mamba|hybrid")
    if str(getattr(cfg, "core_norm_kind", "layernorm")) not in (
            "layernorm", "scalar_rms", "rms"):
        raise ValueError("core_norm_kind 只支持 layernorm|scalar_rms|rms")
    if int(getattr(cfg, "core_ema_blocks", 0) or 0) < 0:
        raise ValueError("core_ema_blocks 必须非负")
    if int(getattr(cfg, "lr_warmup_steps", 0) or 0) < 0:
        raise ValueError("lr_warmup_steps 必须非负")
    _lr_min = float(getattr(cfg, "lr_min_ratio", 0.1))
    if not 0.0 <= _lr_min <= 1.0:
        raise ValueError("lr_min_ratio 必须在 [0,1] 内")
    reader = str(getattr(cfg, "cross_txt_reader", "attention"))
    if reader not in ("attention", "relation_field", "linear"):
        raise ValueError("cross_txt_reader 只支持 attention|relation_field|linear")
    attn_temp = float(getattr(cfg, "cross_txt_attn_temp", 1.0))
    if not math.isfinite(attn_temp) or attn_temp <= 0.0:
        raise ValueError("cross_txt_attn_temp 必须为正有限数")
    if attn_temp != 1.0 and str(getattr(cfg, "cross_txt_reader", "attention")) != "attention":
        raise ValueError("cross_txt_attn_temp != 1.0 需要 cross_txt_reader=attention")
    q_adapter = str(getattr(cfg, "cross_txt_q_adapter", "none"))
    if q_adapter not in ("none", "lif", "gelu"):
        raise ValueError("cross_txt_q_adapter 只支持 none|lif|gelu")
    if q_adapter != "none":
        if reader != "attention":
            raise ValueError("cross_txt_q_adapter 目前只支持 cross_txt_reader=attention")
        ratio = float(cfg.cross_txt_q_adapter_ratio)
        beta = float(cfg.cross_txt_q_adapter_beta)
        threshold = float(cfg.cross_txt_q_adapter_threshold)
        gamma = float(cfg.cross_txt_q_adapter_gamma)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError("cross_txt_q_adapter_ratio 必须为正有限数")
        if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
            raise ValueError("cross_txt_q_adapter_beta 必须是 [0,1] 内的有限数")
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("cross_txt_q_adapter_threshold 必须为正有限数")
        if int(cfg.cross_txt_q_adapter_steps) < 1:
            raise ValueError("cross_txt_q_adapter_steps 必须 >= 1")
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("cross_txt_q_adapter_gamma 必须为正有限数")
    if int(getattr(cfg, "flow_loop_depth", 1)) < 1:
        raise ValueError("flow_loop_depth 必须 >= 1")
    from model.image_recon import validate_image_recon_config
    validate_image_recon_config(cfg)
    validate_sequence_mean_memory_config(cfg)
    if str(getattr(cfg, "ema_decay_schedule", "constant")) not in (
            "constant", "cosine"):
        raise ValueError("ema_decay_schedule 只支持 constant|cosine")
    if str(getattr(cfg, "ema_decay_schedule", "constant")) == "cosine":
        _mu0 = getattr(cfg, "ema_decay_start", None)
        _mu0 = float(cfg.ema_decay if _mu0 is None else _mu0)
        _mu1 = float(getattr(cfg, "ema_decay_end", 1.0))
        if not (0.0 < _mu0 <= _mu1 <= 1.0):
            raise ValueError("cosine EMA 需要 0 < μ0 <= μ1 <= 1")
    sc_w = float(getattr(cfg, "sample_contrast_weight", 0.0) or 0.0)
    if not math.isfinite(sc_w) or sc_w < 0.0:
        raise ValueError("sample_contrast_weight 必须为有限非负数")
    if sc_w > 0.0:
        qsize = int(getattr(cfg, "sample_contrast_queue_size", 1024))
        if qsize < 2:
            raise ValueError("sample_contrast_queue_size 必须 >=2")
        if int(getattr(cfg, "sample_contrast_proj_dim", 128)) < 1:
            raise ValueError("sample_contrast_proj_dim 必须 >=1")
        if str(getattr(cfg, "sample_contrast_loss", "infonce")) not in ("infonce", "siglip"):
            raise ValueError("sample_contrast_loss 只支持 infonce|siglip")
        _head_kind = str(getattr(cfg, "sample_contrast_head_kind", "mlp"))
        if _head_kind not in ("mlp", "linear", "identity"):
            raise ValueError("sample_contrast_head_kind 只支持 mlp|linear|identity")
        if _head_kind == "identity" and int(
                getattr(cfg, "sample_contrast_proj_dim", 128)) != int(cfg.dim):
            # identity 头 = 判别项直接落在 pooled Z 上（math/dev.md §2.2.137 P2）：
            # proj_dim 必须等于 dim，否则不是恒等映射，零空间会重新出现。
            raise ValueError(
                "sample_contrast_head_kind=identity 需要 sample_contrast_proj_dim == dim")
        _pool_kind = str(getattr(cfg, "sample_pool_kind", "crossattn"))
        if _pool_kind not in ("mean", "attn", "crossattn"):
            raise ValueError("sample_pool_kind 只支持 mean|attn|crossattn")
        _pool_scale = float(getattr(cfg, "sample_pool_lr_scale", 10.0))
        if not math.isfinite(_pool_scale) or _pool_scale <= 0.0:
            raise ValueError("sample_pool_lr_scale 必须为正有限数")
        _nq = int(getattr(cfg, "sample_pool_num_queries", 4))
        _nh = int(getattr(cfg, "sample_pool_heads", 4))
        _rank = int(getattr(cfg, "sample_pool_cond_rank", 32))
        if _nq < 1 or _nh < 1 or _rank < 1:
            raise ValueError("sample_pool_num_queries/heads/cond_rank 必须为正整数")
        if _pool_kind == "crossattn" and int(cfg.dim) % _nh:
            raise ValueError("crossattn 的 sample_pool_heads 必须整除 dim")
        temp = float(getattr(cfg, "sample_contrast_temperature", 0.07))
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError("sample_contrast_temperature 必须为正有限数")
        if not math.isfinite(float(getattr(cfg, "sample_contrast_bias", -10.0))):
            raise ValueError("sample_contrast_bias 必须为有限数")
        min_q = int(getattr(cfg, "sample_contrast_min_queue", 32))
        if min_q < 2 or min_q > qsize:
            raise ValueError("sample_contrast_min_queue 必须位于 [2,queue_size]")
    _rtm_w = float(getattr(cfg, "raw_teacher_mean_weight", 0.0) or 0.0)
    if not math.isfinite(_rtm_w) or _rtm_w < 0.0:
        raise ValueError("raw_teacher_mean_weight 必须为有限非负数")
    if _rtm_w > 0.0 and not bool(getattr(cfg, "teacher_global_token", False)):
        raise ValueError("raw_teacher_mean_weight>0 需要 teacher_global_token=True")
    _rtm_tc = bool(getattr(cfg, "raw_teacher_mean_target_center", False))
    _rtm_tc_win = int(getattr(cfg, "raw_teacher_mean_target_center_window", 200))
    if _rtm_tc_win < 1:
        raise ValueError("raw_teacher_mean_target_center_window 必须 >=1")
    if _rtm_w > 0.0 and _rtm_tc and bool(getattr(cfg, "z_output_center", False)):
        raise ValueError(
            "raw_teacher_mean_target_center 与 z_output_center 互斥："
            "目标规范中心化用于替代输出端 running-mean buffer；"
            "显式 --raw-teacher-mean-target-center 0 可回退 full-g RTA")
    _q_center = bool(getattr(cfg, "decoder_query_center_tokens", False))
    if _q_center:
        if bool(getattr(cfg, "semantic_pool_token", False)) and bool(
                getattr(cfg, "semantic_pool_stopgrad_non_rta", False)):
            raise ValueError(
                "decoder_query_center_tokens 与 semantic_pool_stopgrad_non_rta 同时开启会隔离源路径训练，"
                "联合 encoder/decoder 学习须设置 semantic_pool_stopgrad_non_rta=0")
        if bool(getattr(cfg, "semantic_pool_token", False)) and not bool(
                getattr(cfg, "decoder_source_cross_attn", False)):
            raise ValueError(
                "decoder_query_center_tokens + semantic_pool_token 需要 decoder_source_cross_attn=1 保留源消费")
    _z_mfn = bool(getattr(cfg, "z_mean_feature_norm", False))
    _z_mfn_eps = float(getattr(cfg, "z_mean_feature_norm_eps", 1e-6))
    if not math.isfinite(_z_mfn_eps) or _z_mfn_eps <= 0.0:
        raise ValueError("z_mean_feature_norm_eps 必须为有限正数")
    if _z_mfn:
        if bool(getattr(cfg, "z_output_center", False)):
            raise ValueError("z_mean_feature_norm 与 z_output_center 不可同时开启")
        if bool(getattr(cfg, "semantic_pool_token", False)):
            raise ValueError("z_mean_feature_norm 与 semantic_pool_token 不可同时开启")
        if int(getattr(cfg, "pooled_protect_rank", 0) or 0) > 0:
            raise ValueError("z_mean_feature_norm 与 pooled_protect_rank 不可同时开启")
        if bool(getattr(cfg, "frontend_z_bypass", False)):
            raise ValueError("z_mean_feature_norm 与 frontend_z_bypass 不可同时开启")
        if float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0) > 0.0:
            raise ValueError("z_mean_feature_norm 与 token_spectral_floor_rel 不可同时开启")
    _sem_pool = bool(getattr(cfg, "semantic_pool_token", False))
    _sem_pool_lr = float(getattr(cfg, "semantic_pool_lr_scale", 1.0) or 1.0)
    if not math.isfinite(_sem_pool_lr) or _sem_pool_lr <= 0.0:
        raise ValueError("semantic_pool_lr_scale 必须为有限正数")
    if bool(getattr(cfg, "semantic_pool_stopgrad_non_rta", False)) and not _sem_pool:
        raise ValueError("semantic_pool_stopgrad_non_rta 需要 semantic_pool_token=True")
    # DEV §2.2.307/§2.2.308/§2.2.309 PGSA-NRS opt-in 校验；默认关闭，不改旧路径。
    _pgsa_on = bool(getattr(cfg, "pgsa_nrs_enabled", False))
    def _pgsa_get(name, default):
        v = getattr(cfg, name, default)
        return default if v is None else v
    _pgsa_align_w = float(_pgsa_get("pgsa_nrs_align_weight", 0.0))
    _pgsa_noise_w = float(_pgsa_get("pgsa_nrs_noise_weight", 0.0))
    _pgsa_gate_c = float(_pgsa_get("pgsa_nrs_gate_c", 1.0))
    _pgsa_lambda = float(_pgsa_get("pgsa_nrs_lambda", 0.0))
    _pgsa_anneal = int(_pgsa_get("pgsa_nrs_anneal_steps", 0))
    _pgsa_decay = float(_pgsa_get("pgsa_nrs_ema_decay", 0.95))
    _pgsa_gamma = float(_pgsa_get("pgsa_nrs_gamma", 2.0))
    _pgsa_beta = float(_pgsa_get("pgsa_nrs_gate_ema_beta", 0.9))
    _pgsa_sr = int(_pgsa_get("pgsa_nrs_semantic_rank", 16))
    _pgsa_nr = int(_pgsa_get("pgsa_nrs_noise_rank", 8))
    _pgsa_every = int(_pgsa_get("pgsa_nrs_update_every", 10))
    _pgsa_fiber_target_w = float(_pgsa_get("pgsa_nrs_fiber_target_weight", 0.0))
    _pgsa_fiber_target_share = float(_pgsa_get("pgsa_nrs_fiber_target_share", 0.05))
    _pgsa_fiber_nc_w = float(_pgsa_get("pgsa_nrs_fiber_noncollapse_weight", 0.0))
    _pgsa_fiber_floor_share = float(_pgsa_get("pgsa_nrs_fiber_floor_share", 0.02))
    _pgsa_coupling_w = float(_pgsa_get("pgsa_nrs_coupling_weight", 0.0))
    _pgsa_fiber_cal_enabled = bool(_pgsa_get(
        "pgsa_nrs_fiber_calibrate_enabled", False))
    _pgsa_fiber_cal_decay = float(_pgsa_get(
        "pgsa_nrs_fiber_calibrate_decay", 0.95))
    _pgsa_fiber_cal_min = float(_pgsa_get(
        "pgsa_nrs_fiber_calibrate_min_share", 0.02))
    _pgsa_metric_head_enabled = bool(_pgsa_get("pgsa_nrs_metric_head_enabled", False))
    _pgsa_metric_head_hidden = int(_pgsa_get("pgsa_nrs_metric_head_hidden", 32))
    _pgsa_metric_head_cond_max = float(
        _pgsa_get("pgsa_nrs_metric_head_cond_max", 100.0))
    _pgsa_metric_head_stopgrad = bool(
        _pgsa_get("pgsa_nrs_metric_head_stopgrad_inputs", True))
    _pgsa_inv_w = float(_pgsa_get("pgsa_nrs_invariance_weight", 0.0))
    _pgsa_inv_scale = float(_pgsa_get("pgsa_nrs_invariance_noise_scale", 0.1))
    _pgsa_inv_stopgrad = bool(
        _pgsa_get("pgsa_nrs_invariance_stopgrad_target", True))
    _pgsa_inv_mse_w = float(
        _pgsa_get("pgsa_nrs_invariance_mse_weight", 1.0))
    _pgsa_inv_cos_w = float(
        _pgsa_get("pgsa_nrs_invariance_cos_weight", 1.0))
    _pgsa_inv_img_w = float(
        _pgsa_get("pgsa_nrs_invariance_image_weight", 1.0))
    _pgsa_inv_txt_w = float(
        _pgsa_get("pgsa_nrs_invariance_text_weight", 1.0))
    _pgsa_inv_txt_logit_w = float(
        _pgsa_get("pgsa_nrs_invariance_text_logit_weight", 0.1))
    for _pgsa_name, _pgsa_val in (
            ("pgsa_nrs_align_weight", _pgsa_align_w),
            ("pgsa_nrs_noise_weight", _pgsa_noise_w),
            ("pgsa_nrs_gate_c", _pgsa_gate_c),
            ("pgsa_nrs_lambda", _pgsa_lambda),
            ("pgsa_nrs_ema_decay", _pgsa_decay),
            ("pgsa_nrs_gamma", _pgsa_gamma),
            ("pgsa_nrs_gate_ema_beta", _pgsa_beta),
            ("pgsa_nrs_fiber_target_weight", _pgsa_fiber_target_w),
            ("pgsa_nrs_fiber_target_share", _pgsa_fiber_target_share),
            ("pgsa_nrs_fiber_noncollapse_weight", _pgsa_fiber_nc_w),
            ("pgsa_nrs_fiber_floor_share", _pgsa_fiber_floor_share),
            ("pgsa_nrs_coupling_weight", _pgsa_coupling_w),
            ("pgsa_nrs_fiber_calibrate_decay", _pgsa_fiber_cal_decay),
            ("pgsa_nrs_fiber_calibrate_min_share", _pgsa_fiber_cal_min),
            ("pgsa_nrs_metric_head_cond_max", _pgsa_metric_head_cond_max),
            ("pgsa_nrs_invariance_weight", _pgsa_inv_w),
            ("pgsa_nrs_invariance_noise_scale", _pgsa_inv_scale),
            ("pgsa_nrs_invariance_mse_weight", _pgsa_inv_mse_w),
            ("pgsa_nrs_invariance_cos_weight", _pgsa_inv_cos_w),
            ("pgsa_nrs_invariance_image_weight", _pgsa_inv_img_w),
            ("pgsa_nrs_invariance_text_weight", _pgsa_inv_txt_w),
            ("pgsa_nrs_invariance_text_logit_weight", _pgsa_inv_txt_logit_w)):
        if not math.isfinite(_pgsa_val):
            raise ValueError(f"{_pgsa_name} 必须为有限数")
    if _pgsa_align_w < 0.0 or _pgsa_noise_w < 0.0:
        raise ValueError("pgsa_nrs_align_weight/noise_weight 必须 >=0")
    if _pgsa_gate_c <= 0.0:
        raise ValueError("pgsa_nrs_gate_c 必须 >0")
    if not (0.0 <= _pgsa_lambda <= 1.0):
        raise ValueError("pgsa_nrs_lambda 必须在 [0,1]")
    if _pgsa_fiber_target_w < 0.0 or _pgsa_fiber_nc_w < 0.0 or _pgsa_coupling_w < 0.0:
        raise ValueError(
            "pgsa_nrs_fiber_target_weight/fiber_noncollapse_weight/coupling_weight 必须 >=0")
    if not (0.0 <= _pgsa_fiber_target_share <= 1.0):
        raise ValueError("pgsa_nrs_fiber_target_share 必须在 [0,1]")
    if not (0.0 <= _pgsa_fiber_floor_share <= 1.0):
        raise ValueError("pgsa_nrs_fiber_floor_share 必须在 [0,1]")
    if not (0.0 < _pgsa_fiber_cal_decay <= 1.0):
        raise ValueError("pgsa_nrs_fiber_calibrate_decay 必须在 (0,1]")
    if not (0.0 <= _pgsa_fiber_cal_min <= 1.0):
        raise ValueError("pgsa_nrs_fiber_calibrate_min_share 必须在 [0,1]")
    if _pgsa_fiber_cal_enabled and _pgsa_fiber_cal_min <= 0.0:
        raise ValueError(
            "pgsa_nrs_fiber_calibrate_enabled=True 需要 "
            "pgsa_nrs_fiber_calibrate_min_share>0")
    if _pgsa_metric_head_hidden < 1:
        raise ValueError("pgsa_nrs_metric_head_hidden 必须 >=1")
    if _pgsa_metric_head_cond_max <= 1.0:
        raise ValueError("pgsa_nrs_metric_head_cond_max 必须 >1")
    if _pgsa_inv_w < 0.0 or _pgsa_inv_scale < 0.0:
        raise ValueError(
            "pgsa_nrs_invariance_weight/noise_scale 必须 >=0")
    if _pgsa_inv_mse_w < 0.0 or _pgsa_inv_cos_w < 0.0:
        raise ValueError(
            "pgsa_nrs_invariance_mse_weight/cos_weight 必须 >=0")
    if (_pgsa_inv_img_w < 0.0 or _pgsa_inv_txt_w < 0.0
            or _pgsa_inv_txt_logit_w < 0.0):
        raise ValueError(
            "pgsa_nrs_invariance_image_weight/text_weight/text_logit_weight 必须 >=0")
    if (_pgsa_metric_head_enabled or _pgsa_inv_w > 0.0
            or _pgsa_fiber_cal_enabled) and not _pgsa_on:
        raise ValueError(
            "pgsa_nrs_metric_head_enabled/invariance_weight/"
            "fiber_calibrate_enabled 要求 pgsa_nrs_enabled=True")
    if _pgsa_anneal < 0:
        raise ValueError("pgsa_nrs_anneal_steps 必须 >=0")
    if not (0.0 < _pgsa_decay <= 1.0):
        raise ValueError("pgsa_nrs_ema_decay 必须在 (0,1]")
    if _pgsa_gamma <= 0.0:
        raise ValueError("pgsa_nrs_gamma 必须 >0")
    if not (0.0 <= _pgsa_beta < 1.0):
        raise ValueError("pgsa_nrs_gate_ema_beta 必须在 [0,1)")
    if _pgsa_every < 1:
        raise ValueError("pgsa_nrs_update_every 必须 >=1")
    if _pgsa_on and (
            _pgsa_sr < 1 or _pgsa_nr < 1
            or _pgsa_sr > int(cfg.dim) or _pgsa_nr > int(cfg.dim)):
        raise ValueError(f"pgsa_nrs ranks 必须在 [1,{int(cfg.dim)}]")
    if _pgsa_on and _pgsa_align_w == 0.0 and _pgsa_noise_w == 0.0:
        # 允许开启仅做测量（state 更新）；显式合法，不报错。
        pass
    # DEV §2.2.311 目标接口：OnlineStats → SPT 连续软调制（默认关闭）。
    _spt_online = bool(getattr(cfg, "spt_use_online_stats", False))
    _soft_bias = float(getattr(cfg, "spt_soft_mod_init_bias", 2.0))
    if not math.isfinite(_soft_bias):
        raise ValueError("spt_soft_mod_init_bias 必须为有限数")
    if _spt_online:
        if not bool(getattr(cfg, "spt_enabled", False)):
            raise ValueError("spt_use_online_stats=True 需要 spt_enabled=True")
        if not _pgsa_on:
            raise ValueError("spt_use_online_stats=True 需要 pgsa_nrs_enabled=True")
        if (bool(getattr(cfg, "spt_three_way_router", False))
                or bool(getattr(cfg, "spt_private_reader", False))
                or bool(getattr(cfg, "spt_use_pgsa_bundle", False))):
            raise ValueError(
                "spt_use_online_stats 与旧 three_way_router/"
                "private_reader/spt_use_pgsa_bundle 消融互斥")
    # DEV §2.2.329：SPT 语义目标 + decoder 侧 fiber 细节流（opt-in；默认关闭）。
    _spt_fiber_on = bool(getattr(cfg, "spt_fiber_decoder_enabled", False))
    _spt_fiber_img_w = float(getattr(cfg, "spt_fiber_image_weight", 1.0))
    _spt_fiber_txt_w = float(getattr(cfg, "spt_fiber_text_weight", 1.0))
    _spt_fiber_depth = int(getattr(cfg, "spt_fiber_depth", 2))
    _spt_fiber_heads = int(getattr(cfg, "spt_fiber_heads", 4))
    _spt_fiber_mlp = float(getattr(cfg, "spt_fiber_mlp_ratio", 2.0))
    _spt_fiber_floor = float(getattr(cfg, "spt_fiber_floor", 0.05))
    _spt_fiber_nc = float(getattr(cfg, "spt_fiber_noncollapse_weight", 0.1))
    _spt_fiber_steps = int(getattr(cfg, "spt_fiber_steps", 10))
    _spt_fiber_velocity_dim = int(getattr(cfg, "spt_fiber_velocity_dim", 0) or 0)
    _spt_fiber_endpoint_w = float(
        getattr(cfg, "spt_fiber_endpoint_weight", 0.0) or 0.0)
    for _fiber_name, _fiber_val in (
            ("spt_fiber_image_weight", _spt_fiber_img_w),
            ("spt_fiber_text_weight", _spt_fiber_txt_w),
            ("spt_fiber_mlp_ratio", _spt_fiber_mlp),
            ("spt_fiber_floor", _spt_fiber_floor),
            ("spt_fiber_noncollapse_weight", _spt_fiber_nc),
            ("spt_fiber_endpoint_weight", _spt_fiber_endpoint_w)):
        if not math.isfinite(_fiber_val):
            raise ValueError(f"{_fiber_name} 必须为有限数")
    if _spt_fiber_img_w < 0.0 or _spt_fiber_txt_w < 0.0:
        raise ValueError("spt_fiber_image_weight/text_weight 必须 >=0")
    if _spt_fiber_depth < 1:
        raise ValueError("spt_fiber_depth 必须 >=1")
    if _spt_fiber_heads < 1:
        raise ValueError("spt_fiber_heads 必须 >=1")
    if _spt_fiber_mlp <= 0.0:
        raise ValueError("spt_fiber_mlp_ratio 必须 >0")
    if _spt_fiber_floor < 0.0:
        raise ValueError("spt_fiber_floor 必须 >=0")
    if _spt_fiber_nc < 0.0:
        raise ValueError("spt_fiber_noncollapse_weight 必须 >=0")
    if _spt_fiber_steps < 1:
        raise ValueError("spt_fiber_steps 必须 >=1")
    if _spt_fiber_velocity_dim < 0:
        raise ValueError("spt_fiber_velocity_dim 必须 >=0（0=不做 bottleneck）")
    if _spt_fiber_endpoint_w < 0.0:
        raise ValueError("spt_fiber_endpoint_weight 必须 >=0")
    _fiber_img_dim = (int(getattr(cfg, "vision_patch"))
                      * int(getattr(cfg, "vision_patch"))
                      * int(getattr(cfg, "image_channels", 3)))
    if _spt_fiber_on:
        if not bool(getattr(cfg, "spt_enabled", False)):
            raise ValueError("spt_fiber_decoder_enabled=True 需要 spt_enabled=True")
        if _spt_fiber_velocity_dim > 0:
            if (_spt_fiber_velocity_dim > int(cfg.dim)
                    or _spt_fiber_velocity_dim > _fiber_img_dim):
                raise ValueError(
                    "spt_fiber_velocity_dim 不能大于文本/图像 fiber 维 "
                    f"({int(cfg.dim)}/{_fiber_img_dim})")
            if _spt_fiber_velocity_dim % _spt_fiber_heads != 0:
                raise ValueError(
                    "spt_fiber_velocity_dim 必须能被 spt_fiber_heads "
                    f"({_spt_fiber_heads}) 整除")
        elif (int(cfg.dim) % _spt_fiber_heads != 0
                or _fiber_img_dim % _spt_fiber_heads != 0):
            raise ValueError(
                "spt_fiber_heads 必须同时整除 cfg.dim"
                f"({int(cfg.dim)}) 与图像 patch 输出维({_fiber_img_dim})")
    # DEV §2.2.333：SPT 闭式 OU 平稳高斯图像纤维头（opt-in；默认关闭）。
    _spt_ou_on = bool(getattr(cfg, "spt_ou_fiber_enabled", False))
    _spt_ou_w = float(getattr(cfg, "spt_ou_fiber_image_weight", 1.0))
    _spt_ou_hidden = int(getattr(cfg, "spt_ou_fiber_hidden", 128))
    _spt_ou_init_var = float(getattr(cfg, "spt_ou_fiber_init_var", 1.0))
    _spt_ou_lv_min = float(getattr(cfg, "spt_ou_fiber_logvar_min", -8.0))
    _spt_ou_lv_max = float(getattr(cfg, "spt_ou_fiber_logvar_max", 4.0))
    for _ou_name, _ou_val in (
            ("spt_ou_fiber_image_weight", _spt_ou_w),
            ("spt_ou_fiber_init_var", _spt_ou_init_var),
            ("spt_ou_fiber_logvar_min", _spt_ou_lv_min),
            ("spt_ou_fiber_logvar_max", _spt_ou_lv_max)):
        if not math.isfinite(_ou_val):
            raise ValueError(f"{_ou_name} 必须为有限数")
    if _spt_ou_w < 0.0:
        raise ValueError("spt_ou_fiber_image_weight 必须 >=0")
    if _spt_ou_hidden < 1:
        raise ValueError("spt_ou_fiber_hidden 必须 >=1")
    if _spt_ou_init_var <= 0.0:
        raise ValueError("spt_ou_fiber_init_var 必须 >0")
    if _spt_ou_lv_min >= _spt_ou_lv_max:
        raise ValueError("spt_ou_fiber_logvar_min 必须 < logvar_max")
    if not (_spt_ou_lv_min <= math.log(_spt_ou_init_var) <= _spt_ou_lv_max):
        raise ValueError(
            "log(spt_ou_fiber_init_var) 必须位于 [logvar_min, logvar_max] 内")
    if _spt_ou_on:
        if not bool(getattr(cfg, "spt_enabled", False)):
            raise ValueError("spt_ou_fiber_enabled=True 需要 spt_enabled=True")
        if _spt_fiber_on:
            raise ValueError(
                "spt_ou_fiber_enabled 与 spt_fiber_decoder_enabled 互斥（单变量对照）")
    if _sem_pool:
        if (str(getattr(cfg, "image_frontend", "")) != "siglip2"
                or str(getattr(cfg, "text_frontend", "")) != "siglip2_text"):
            raise ValueError("semantic_pool_token 仅支持 siglip2/siglip2_text 双塔前端")
        if not bool(getattr(cfg, "native_text_no_mask", False)):
            raise ValueError("semantic_pool_token 需要 native_text_no_mask=True（对齐 no-mask 教师池化）")
        if (not bool(getattr(cfg, "freeze_vision", True))
                or not bool(getattr(cfg, "freeze_text_tower", True))):
            raise ValueError("semantic_pool_token 需要冻结 siglip2 双塔（保证 raw hidden 协议稳定）")
        if _rtm_w <= 0.0 or not bool(
                getattr(cfg, "teacher_global_token", False)):
            raise ValueError("semantic_pool_token 需要 raw_teacher_mean_weight>0 且 teacher_global_token=True")
        # C746：允许 semantic_pool_token + z_output_center；此时仅 online 语义均值
        # 通道做因果 running-mean 平移，target/anchor 保持 C696 旧残差行为
        # （math/dev.md §2.2.243）。
        if int(getattr(cfg, "pooled_protect_rank", 0) or 0) > 0:
            raise ValueError("semantic_pool_token 与 pooled_protect_rank 不可同时开启")
        if bool(getattr(cfg, "frontend_z_bypass", False)):
            raise ValueError("semantic_pool_token 与 frontend_z_bypass 不可同时开启")
        if float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0) > 0.0:
            raise ValueError("semantic_pool_token 与 token_spectral_floor_rel 不可同时开启")
    grad_block = float(getattr(cfg, "cross_text_decoder_grad_block", 0.0) or 0.0)
    if not math.isfinite(grad_block) or grad_block not in (0.0, 1.0):
        raise ValueError("cross_text_decoder_grad_block 仅支持 0（旧行为）或 1（完全阻断）")
    _floor_rel = float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0)
    if not (0.0 <= _floor_rel < 1.0):
        raise ValueError(
            "token_spectral_floor_rel 必须在 [0,1) 内（1 会把谱压成单位阵）")
    if getattr(cfg, "cross_text_content_only_ce", False):
        if not getattr(cfg, "cross_text_dense_ce", False):
            raise ValueError("cross_text_content_only_ce=True 要求 cross_text_dense_ce=True")
        if require_content_ids and not getattr(cfg, "text_special_token_ids", ()):
            raise ValueError("cross_text_content_only_ce=True 需要非空 text_special_token_ids")
    for _id_field in ("text_special_token_ids", "semantic_text_include_token_ids"):
        for _tid in (getattr(cfg, _id_field, ()) or ()):
            if (not isinstance(_tid, int) or isinstance(_tid, bool) or _tid < 0):
                raise ValueError(
                    f"{_id_field} 只接受非负整型 token id，收到 {_tid!r}")
    return cfg


def validate_tokenizer_frontend(cfg, tokenizer):
    """运行时核对词表/id 协议；cfg 本身不持久化 tokenizer 的全部身份。

    只在训练/诊断已经构造 tokenizer 后调用，避免 config 层 import transformers。
    不验证文本语义或 checkpoint 中旧 id 映射是否一致；那些由 tokenizer_meta 和
    同一模型名负责。
    """
    frontend = getattr(cfg, "text_frontend", "patch")
    meta_type = getattr(tokenizer, "tokenizer_type", None)
    if frontend == "siglip2_text" and meta_type != "siglip_text":
        raise ValueError("text_frontend=siglip2_text 必须配套 --tokenizer siglip_text")
    # 反向组合（siglip_text 词表 + patch 随机 embedding）是合法消融：
    # 词表可独立于预训练文本塔使用，不能禁止。
    return cfg


def text_mask_ratio_of(cfg) -> float:
    """解析文本侧掩码比例：`text_mask_ratio < 0` 时沿用 `mask_ratio`（逐位旧路径）。"""
    raw = float(getattr(cfg, "text_mask_ratio", -1.0) or -1.0)
    if raw < 0.0:
        return float(cfg.mask_ratio)
    if raw > 1.0:
        raise ValueError(f"text_mask_ratio 必须 <=1，得到 {raw}")
    return raw


def build_config(preset="1b", **overrides):
    cfg = MJEPAConfig(**PRESETS.get(preset, {}))
    overrides = dict(overrides)
    # 兼容旧字段名：backbone 作为三处默认主干的总开关，core_backbone 只覆盖 trunk。
    legacy_backbone = overrides.pop("backbone", None)
    legacy_core = overrides.pop("core_backbone", None)
    if legacy_backbone is not None:
        overrides.setdefault("encoder", legacy_backbone)
        overrides.setdefault("decoder", legacy_backbone)
    if legacy_core is not None:
        overrides.setdefault("trunk_backbone", legacy_core)
    elif legacy_backbone is not None:
        overrides.setdefault("trunk_backbone", legacy_backbone)
    for key, value in overrides.items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    return validate_cross_modal_config(cfg, require_content_ids=False)


def config_from_checkpoint(raw_cfg):
    """从 checkpoint 的原始 cfg 字典恢复配置，统一处理旧字段迁移。

    训练 resume、推理和诊断工具必须共用此入口：已删除字段直接忽略；历史
    ``align_var_weight`` 在 escape 未显式设置时迁移到 ``escape_loss_weight``。
    只做与权重结构无关的损失字段迁移，不根据当前 CLI 覆盖 checkpoint。
    """
    known = set(MJEPAConfig.__dataclass_fields__)
    values = dict(raw_cfg or {})
    if "new_modality_lr_scale" not in values:
        # 旧 ckpt 的 pac_new_lr_scale 更名为 new_modality_lr_scale（静态分层 lr）。
        _old_new_lr = values.get("pac_new_lr_scale")
        values["new_modality_lr_scale"] = (
            3.0 if _old_new_lr is None else _old_new_lr)
    if "curriculum_mode" not in values:
        # 旧 ckpt 保存于课程移除/stream 默认之前；缺省保持旧行为（全门控 1、
        # schedule 分母沿用训练 steps）。新训练默认 curriculum_mode="stream"。
        values["curriculum_mode"] = "none"
    if "subspace_protected_head" not in values:
        # §2.2.207 前的 checkpoint 不含该开关；缺省保持旧行为。
        values["subspace_protected_head"] = False
    if "pooled_protect_mode" not in values:
        # 2026-12-16 前的实现把列公式直接用于 `z @ A`，实际保护 Uy=D_core U。
        # 已启用保护的旧 ckpt（split/comb 臂）必须恢复 core；rank=0 的旧 ckpt
        # 没有实际投影，迁移为 head，之后新启用保护时采用数学设计口径。
        _old_ppr = int(values.get("pooled_protect_rank", 0) or 0)
        values["pooled_protect_mode"] = "core" if _old_ppr > 0 else "head"
    # 兼容旧字段 backbone/core_backbone：旧 ckpt 的 backbone 同时作用于前端、
    # 解码器和 core 回退；core_backbone=""（或缺省）表示 core 沿用 backbone。
    _legacy_bb = str(values.get("backbone", "hybrid") or "hybrid")
    if "encoder" not in values:
        values["encoder"] = _legacy_bb
    if "decoder" not in values:
        values["decoder"] = _legacy_bb
    if "trunk_backbone" not in values:
        values["trunk_backbone"] = str(values.get("core_backbone", "") or "")
    if "core_norm_kind" not in values:
        # 旧 ckpt 缺该字段时实际归一化为 LayerNorm；新配置默认也已回到 layernorm。
        values["core_norm_kind"] = "layernorm"
    if "semantic_alignment_exclude_special_tokens" not in values:
        # 旧 ckpt 没有该字段：历史实际路径是不过滤特殊 token 的语义 CE；
        # 迁移为 False，避免加载旧 ckpt 时静默改变损失目标。
        values["semantic_alignment_exclude_special_tokens"] = False
    if "semantic_text_include_token_ids" not in values:
        values["semantic_text_include_token_ids"] = ()
    # 2026-12-17 起新配置默认启用 M4 source cross-attn / 固定 gate / lr×25 与
    # encoder 共训 PR 守卫；旧 ckpt 缺字段时必须恢复历史行为（关闭/原默认）。
    if "decoder_source_skip" not in values:
        values["decoder_source_skip"] = 0.0
    if "decoder_source_cross_attn" not in values:
        values["decoder_source_cross_attn"] = False
    if "decoder_cross_attn_lr_scale" not in values:
        values["decoder_cross_attn_lr_scale"] = 1.0
    if "decoder_cross_attn_gate_learnable" not in values:
        values["decoder_cross_attn_gate_learnable"] = True
    if "decoder_cross_attn_gate_value" not in values:
        values["decoder_cross_attn_gate_value"] = 1.0
    if "decoder_cross_attn_bounded_linear" not in values:
        values["decoder_cross_attn_bounded_linear"] = False
    if "decoder_cross_attn_bound_out_norm" not in values:
        values["decoder_cross_attn_bound_out_norm"] = False
    if "decoder_cross_attn_bound_out_unit" not in values:
        values["decoder_cross_attn_bound_out_unit"] = False
    if "decoder_cross_attn_qk_norm" not in values:
        values["decoder_cross_attn_qk_norm"] = "none"
    if "decoder_cross_attn_source_dot_mode" not in values:
        # mode 引入前 α>0 的历史路径是无界 raw-dot（E077）；旧 ckpt 缺字段
        # 必须恢复 raw，避免加载时静默改成分段有界路径（α=0 时 mode 无效）。
        values["decoder_cross_attn_source_dot_mode"] = "raw"
    if "decoder_cross_attn_msg_ratio_cap" not in values:
        # C647 前的 checkpoint 未启用消息径向限幅；缺省恢复旧路径（cap=0）。
        values["decoder_cross_attn_msg_ratio_cap"] = 0.0
    if "decoder_cross_attn_msg_cap_mode" not in values:
        # 旧路径没有软饱和；缺省保持 hard。
        values["decoder_cross_attn_msg_cap_mode"] = "hard"
    if "decoder_source_content_line" not in values:
        values["decoder_source_content_line"] = False
    if "decoder_source_content_alpha" not in values:
        values["decoder_source_content_alpha"] = 0.5
    if "raw_teacher_mean_target_center" not in values:
        # 2026-12-22 起新配置默认启用 TGC-RTA；旧 ckpt 缺字段时其历史
        # 实际路径是 full-g RTA，必须恢复 False 以免加载时静默改变目标规范。
        values["raw_teacher_mean_target_center"] = False
    if "encoder_co_train_guard" not in values:
        values["encoder_co_train_guard"] = "off"
    if "co_train_pr_backend" not in values:
        # 旧 checkpoint 的实际状态是 raw-token/mean FIFO；不得因新默认改变其轨迹。
        values["co_train_pr_backend"] = "fifo"
    if "decoder_block_source_attn" not in values:
        # 2026-12-25 起 MLSR 默认开启：缺字段的旧 ckpt 若已启用
        # decoder_source_cross_attn，则按新默认迁移为 True；若旧 ckpt 本身
        # 未启用 source cross-attn，则保持 False 以满足依赖约束。
        values["decoder_block_source_attn"] = bool(
            values.get("decoder_source_cross_attn", False))
    if "co_train_pr_ema_beta" not in values:
        values["co_train_pr_ema_beta"] = 0.0
    if "require_head_frame_init" not in values:
        values["require_head_frame_init"] = False
    if "sample_pool_kind" not in values:
        # 2026-12-12 起新建配置默认 crossattn；旧 ckpt 没有该字段时其实际
        # 历史路径是 masked mean，必须保留，不能加载时随机启用新模块。
        values["sample_pool_kind"] = "mean"
    if "sample_contrast_weight" not in values:
        # 2026-12-12 前该字段默认 0。旧 ckpt 缺省意味着未启用，而不是采用
        # 新建配置的 InfoNCE=1；显式保存的 0/1 均原样保留。
        values["sample_contrast_weight"] = 0.0
    if "sample_contrast_use_teacher_global" not in values:
        # 历史行为：teacher_global_token 存在时优先用教师 g 做样本对比。
        values["sample_contrast_use_teacher_global"] = True
    if values.get("escape_loss_weight") in (None, 0.0, 0):
        old_var = values.get("align_var_weight")
        if old_var not in (None, 0.0, 0):
            values["escape_loss_weight"] = old_var
    return validate_cross_modal_config(
        MJEPAConfig(**{k: v for k, v in values.items() if k in known}))


@dataclass(frozen=True)
class TrainDefaults:
    """训练编排默认值（单一事实源，与模型超参同驻本文件）。

    模型结构 / 损失权重的默认值在上方 `MJEPAConfig`；本类只承载「训练编排」默认值
    （步数 / batch / lr / 优化器 / 数据源 / 落盘等）。`training.train` 的 argparse 对
    这些项一律 `default=None`，parse 后由本类回填，保证只有一个权威来源，避免「改了默认却没生效」的漂移。

    数值依据：
    * `preset`/`grad_accum`/`save_dtype` 等沿用 math.md 与 `MJEPAConfig` 已标定的默认；
      `preset` 默认 1b（CUDA 生产默认；前端、核心与解码器层数由 PRESETS 分别配置）。
    * `lr` 从旧的 2e-3 修正为 2e-4：2e-3 对 0.3b+ 预训偏高（典型 1e-4~3e-4），与 AutoDL 实测生产值一致；
      tiny/CPU 冒烟也安全（loss 正常下降）。CPU 上 `optim=adamw8bit` 会被 `build_optimizer` 自动回退 AdamW。
    * 入口默认都「不传这些项」→ 自动取本文件默认；只有环境 / 规模特异的项才显式覆盖（AutoDL / dev 冒烟）。
    """

    # —— 规模 / 优化（机器人默认 B=1；满足资源、延迟与样本独立性时可放宽，云端冷启动显式放大）——
    preset: str = "1b"  # 默认训练 1B（CUDA 生产默认）；0.3b 仍可显式指定（N>d 从 0.3b 起）
    steps: int = 200  # 冒烟步数；生产由入口覆盖（AutoDL 10000+）
    batch_size: int = 1  # 默认单样本前向，保证机器人显存/延迟底线；多路样本、短轨迹或 replay 可显式设为 2/4
    grad_accum: int = 4  # 默认累积 4 个 microbatch 后更新，B>1 时可同步调整；设 1 为严格单样本更新实验，不保证所有统计可估计
    lr: float = 2e-4  # 旧默认 2e-3 偏高，按 AutoDL 实测修正（1e-4~3e-4 区间）；尚未按有效 batch 自动缩放
    optim: str = "adamw8bit"  # bitsandbytes 省显存；CPU/未装时 build_optimizer 自动回退 AdamW
    weight_decay: float = 0.01  # AdamW 解耦权重衰减；消融时可显式设 0，避免零损失项仍更新参数
    max_grad_norm: float = 1.0  # 小样本更新的全局梯度裁剪；0=不裁剪，仅记录 grad_norm 供诊断
    # C645：可选 lr 调度（默认关闭 = 恒 lr 旧路径逐字等价）。warmup>0 时前 warmup 步线性升到 base_lr；
    # lr_cosine=True 时其后按 cosine 衰减到 base_lr*lr_min_ratio。只缩放 param_group 的 base_lr。
    lr_warmup_steps: int = 0
    lr_cosine: bool = False
    lr_min_ratio: float = 0.1

    # —— 数据 / tokenizer ——
    data: str = "synthetic"  # synthetic=离线合成冒烟；real=HF 真实图文
    tokenizer: str = "llada"  # llada=现成词表；char=字符级离线冒烟
    llada_model: str = "GSAI-ML/LLaDA-8B-Instruct"
    dataset_name: str = "lambdalabs/pokemon-blip-captions"
    dataset_config: str = ""
    split: str = "train"
    tokenizer_name: str = "gpt2"
    image_key: str = "image"
    text_key: str = "text"
    data_dir: str = ""  # 本地 imagefolder，优先于 dataset-name
    data_config: str = ""  # 中档 manifest（data_prepare.medium 生成）
    shuffle_buffer: int = 10000  # 流式 buffer shuffle（0=关）
    hf_endpoint: str = "https://hf-mirror.com"
    dataset_size: int = 2048  # synthetic 每 epoch 样本数

    # —— 评估 / 落盘 / 日志 ——
    eval_samples: int = 16
    seed: int = 42
    save: str = ""  # 空=训练结束不落盘
    save_dtype: str = "bf16"  # 2026-12-17 统一默认 bf16（step 整数保持 fp32）；CPU 冒烟同样可读
    save_every: int = 0  # 每 N 步原子落盘（0=仅结束时）
    resume: str = ""  # 从 checkpoint 续训
    ledger: str = ""  # 数据台账 SQLite（空=关）
    logdir: str = "runs/tensorboard"  # 空字符串关闭 TensorBoard
    diag_every: int = 25  # 重诊断/IPR/M̄ 健康统计间隔；首尾步始终采集
    tracking_optin: str = ""  # 训练日志 opt-in 分组（逗号分隔或 all；默认仅 trunk 核心指标）
    # C887：确定性运行时（math-SDPA，关 flash/mem；cudnn deterministic；确定性算法；
    # CUBLAS_WORKSPACE_CONFIG 缺省 :4096:8）。同 seed 逐位复现；C888 实测保留 flash/mem
    # 仅快 4–9% 却破坏复现；--deterministic 0 恢复旧快路径。
    deterministic: bool = True
    prefetch: int = 2  # 真实数据后台预取样本数（0=关；仅独立评估流启用）
    flow_stage_steps: int = 0  # >0 主训练后进入 Flow 阶段（§4.2(e)）
    health_samples: int = 4  # 健康断言平均的 batch 数


DEFAULTS = TrainDefaults()
