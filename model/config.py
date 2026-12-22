"""全仓配置单一事实源：模型结构 + 损失权重 + 训练编排默认值。

历史上模型超参在本文件、训练编排默认值在 `training/train_config.py`，两处易漂移。
现合并到本文件：
* `MJEPAConfig` + `PRESETS` + `build_config`：模型结构 / 损失权重（math.md 契约）。
* `TrainDefaults` + `DEFAULTS`：训练编排默认值（步数 / batch / lr / 优化器 / 数据源 / 落盘）。

`training/train_config.py` 仅保留向后兼容的 re-export，不再定义默认值。
入口脚本（AutoDL / dev 冒烟）一律只覆盖「环境 / 规模特异」项，其余不传 → 自动取本文件默认。

修改任意字段即可在「冒烟验证」与「大规模训练」间伸缩；PRESETS 只是常用起点。
"""

import math
from dataclasses import dataclass


@dataclass
class MJEPAConfig:
    """多模态 JEPA 的超参。"""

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
    # 2026-12-17 C637 2x2（同批复跑）：hybrid+scalar_rms 的 natural96 top1/CE 与
    # source512 点估计最好；T_RMS 复现 C624 劣势，而 T_LN 的 CE 显著优于 H_LN。
    # 即主干×归一化交互（top1 交互 -3.39pp、CE 交互 +.423 nat），不是 RMS 普遍差。
    # 当前配方暂定 hybrid+scalar_rms（单 seed42，待第二 seed 复核）；
    # transformer+layernorm 保留候选，T_RMS 不作默认。
    # ""=沿用 encoder；scalar_rms 去掉逐维 gain/bias，与正交帧交换（Lean ScalarFrameTrunk）。
    trunk_backbone: str = "hybrid"  # transformer | mamba | hybrid | ""（沿用 encoder）
    core_norm_kind: str = "scalar_rms"  # layernorm | scalar_rms
    # C645 / DEV §2.2.119.10：attention 块在 softmax 前对 Q/K 做逐头 RMS（Lean QkRmsStability）。
    # 默认 False = 逐字旧路径；只作用于 core（trunk），不影响前端与 decoder。
    core_qk_norm: bool = False
    decoder: str = "transformer"   # 解码器主干：transformer / mamba / hybrid
    # DEV §2.2.194：text_decoder 隐状态残差注入 reader Z（h_out = h + α z；0=关闭旧路径）
    decoder_source_skip: float = 0.0
    # DEV §2.2.198 / M4：text_decoder 目标 query → 源 Z token 的 cross-attention 残差。
    # 2026-12-17 起作为默认配置（C614/C616–C621：自然 caption 源消费正结果）。
    decoder_source_cross_attn: bool = True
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
    text_embedding_init: str = "random"  # random|llada_pca；只初始化，不加载 LLaDA 主干。
    text_embedding_init_path: str = ""   # llada_pca 的 .pt（含 right/left_vectors/eigenvalues）。
    text_embedding_projection: str = "random_orthogonal"  # random_orthogonal|prefix；仅初始化坐标。
    text_max_len: int = 16      # 文本独立最大长度，不再由图像 patch 数推导。
    text_frontend: str = "patch"  # patch|siglip2_text；后者需 SigLIP tokenizer 与独立 vocab。
    siglip2_text_model: str = "google/siglip2-base-patch16-224"
    freeze_text_tower: bool = True  # text_frontend=siglip2_text 时冻结预训练文本塔。
    # 图像前端：patch（单层卷积，冒烟）/ siglip2（LLaDA-V 前端：SigLIP-2 + MLP 投影 → 连续 Z）
    # 共享 SigLIP 前端投影（默认 False）：image/text 使用同一个冻结
    # patch_embed.proj。独立随机投影可各自旋转教师空间，破坏原生跨模态
    # 对齐；共享投影是归纳偏置，不是保距/保序定理，效果由探针判定。
    share_frontend_proj: bool = False
    # 前端投影类型：mlp=原两层 GELU（默认）；linear_iso=冻结线性等距
    # WᵀW=I，保留 SigLIP teacher 内积/跨模态 Gram（§2.2.23）。
    frontend_proj_kind: str = "mlp"  # mlp | linear_iso
    frontend_proj_seed: int = 20261211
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
    # DEV §8.14：可选 .pt（含 W0:[dim,768]，nn.Linear 权重方向）用于 init-from 之后
    # 热启动文本塔旁路；空=保持零初始化/ckpt 值。仅 source=tower 时允许。
    frontend_z_bypass_init: str = ""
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
    # DEV §2.2.202 / C632：训练期自适应坐标帧。off=旧路径；center=仅绑定均值；
    # ridge/cca=在线配对选向；learnable=队列 InfoNCE 学习 U；dual=软漂移罚。
    adaptive_frame: str = "off"
    adaptive_frame_k: int = 0          # 0=沿用 pooled_protect_rank，再回退 96
    adaptive_frame_center: bool = True
    adaptive_frame_momentum: float = 0.02
    adaptive_frame_lam: float = 1e-2
    adaptive_frame_decay: float = 1.0  # 1=精确累积；<1=EMA（有偏）
    adaptive_frame_refresh: int = 25   # optimizer steps
    adaptive_frame_min_rows: int = 64
    adaptive_frame_tau: float = 0.07
    adaptive_frame_var_weight: float = 0.01
    adaptive_frame_queue_size: int = 256
    adaptive_frame_dual_eps: float = 0.01
    adaptive_frame_dual_eta: float = 0.01
    adaptive_frame_dual_lambda0: float = 1.0
    adaptive_frame_dual_lambda_max: float = 100.0
    # DEV §2.2.210：同步 W_raw 保护仿射读出，并把编码器出口规范化为
    # 前 k 维=zU 的固定布局，供 decoder/reader 使用。默认 False=C632 旧路径。
    adaptive_frame_sync_readout: bool = False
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
    # DEV §2.2.154：学习式 pooled 帧。文本 pooled y 经线性 W 投到图像坐标，
    # 逐样本平方损失 E‖x − W y‖²/d（image 侧 stop-grad）。W 恒等初始化，
    # B=1 精确可算；推理时把 W 作用在文本 pooled Z 上（gauge 内化）。
    # 0=关闭（不建模块、逐位旧路径）。Lean G1–G3 已过（PooledFrame.lean）。
    pooled_frame_weight: float = 0.0
    # DEV §2.2.155 流式最小二乘 pooled 帧（buffer，非参数）：把配对二阶矩当记忆累加，
    # 闭式解 W=Σxy(Σyy+λ·tr/d·I)^{-1} 读出帧。B=1 精确、不产生梯度、不进优化器。
    # 为什么不训练 W：P1 的有限步球给出 100 步只能移动 ‖ΔW‖_∞≤T·lr=0.02，远小于帧
    # 起作用所需的 RMS(ΔW)≳0.05（C540 预注册的 B 臂因此不可达，见 §2.2.155 起点）。
    pooled_stream_frame: bool = False
    pooled_stream_frame_lam: float = 1e-3      # 相对 tr(Σyy)/d 的岭系数
    pooled_stream_frame_decay: float = 1.0     # 1=精确和（短程）；<1=EMA（跟踪漂移，有偏）
    pooled_stream_frame_refresh: int = 10      # 每多少次 observe 闭式 refresh 一次
    pooled_stream_frame_min_rows: int = 64     # 少于该累计行数时保持恒等帧
    # DEV §2.2.156 教师锚定流式帧（buffer，非参数）：把两侧 pooled Z 各映到冻结教师
    # pooler 空间，闭式 ridge 读出，再做跨模态检索。默认关闭（不建模块、逐位旧路径）。
    # 只在**校准**阶段需要教师；不产生梯度、不改 Z、不进优化器。
    # 目标协议必须与部署一致：`native_text_no_mask` + `native_pool_text_last_nomask`。
    teacher_anchor_frame: bool = False
    teacher_anchor_lam: float = 0.01           # 相对 tr(Σzz)/d 的岭系数
    teacher_anchor_decay: float = 1.0          # 1=精确和；<1=EMA（有效窗口≈1/(1-ρ)）
    teacher_anchor_refresh: int = 10           # 每多少次 observe 闭式 refresh 一次
    teacher_anchor_min_rows: int = 64          # 少于该累计行数时 fitted=False
    teacher_anchor_dim: int = 0                # 0=从教师 pooler 推断（首次 observe）
    # 可选方差下界守卫（对 W y 逐维 EMA 方差；B=1 用 running 统计）。0=关闭。
    pooled_frame_var_weight: float = 0.0
    pooled_frame_var_gamma: float = 0.5
    pooled_frame_beta: float = 0.05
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
    jepa_loss_kind: str = "cosine"  # cosine | ln_l1 | ln_l2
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
    # 跨模态读取的目标 query 语义：False=沿用本模态随机掩码上下文；
    # True=目标侧所有有效位置替换为 mask，去除可见本模态答案捷径。
    # 当前作用于文本→图像 CE；cross_mask=True 时也作用于双向 cross_pred。
    # 这不是源依赖性或对齐收敛保证；额外目标编码前向，默认关闭作对照。
    cross_text_all_mask_query: bool = False
    # 多 caption + 图像 crop 的 good-view target：同一图像取两条不同 caption，
    # 源视图为 random resized crop + caption A，目标视图为完整图像 + caption B；
    # 只用于 cross-pred 目标，self-JEPA/反塌缩仍用源视图。默认关闭；需要
    # parquet/HF manifest、cross_mask=True 且 cross_pred_query_mode=legacy。
    good_view_enabled: bool = False
    # C234 单变量消融：None 时继承 good_view_enabled（旧 checkpoint 兼容）。
    # data=True 改变源视图（crop + 随机 caption A）；target=True 让 cross-pred
    # 使用完整图像 + caption B。两者可独立开关，避免把数据分布变化误归因于目标。
    good_view_data: bool | None = None
    good_view_target: bool | None = None
    # C234 数据视图内部因子：None 继承 good_view_data。
    good_view_crop: bool | None = None
    good_view_random_caption: bool | None = None
    # True=跨模态文本 CE 监督全部有效位置，而非仅随机替换位置。
    # 必须与 cross_text_all_mask_query=True 同时使用，否则未替换标签会经 query 回灌。
    cross_text_dense_ce: bool = False
    # C52：dense CE 进一步排除 text_special_token_ids（BOS/EOS/句界等）。
    # 默认 False；True 时要求 dense+all-mask，并由训练入口写入非空显式 ID 集合。
    cross_text_content_only_ce: bool = False
    text_special_token_ids: tuple[int, ...] = ()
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
    # DEV §2.2.95 / C344：源 token → 文本 head 行的 logsumexp 加性读出项。
    # logits_k += weight * tau * logsumexp_j cos(P s_j, w_k) / tau，w_k 为文本 head 行。
    # 0（默认）= 不创建模块、不改变任何 logits，与旧路径逐位相同。
    source_word_readout_weight: float = 0.0
    source_word_readout_tau: float = 1.0
    source_word_readout_chunk: int = 64
    # True（默认）：逐分块 checkpoint，反向保存量 O(chunk·V) 而非 O(S·V)，
    # 代价是多一次分块 matmul；纯推理/无梯度时自动退化。
    source_word_readout_recompute: bool = True
    # True 时读出项的 source 侧 stop-gradient：只改 logits（对照臂），不给编码器对齐压力。
    source_word_readout_detach_source: bool = False
    # 可选：caption-bag 自监督预热的 P（dev/fit_source_word_readout.py 产物）。
    # 空 = 恒等初始化；freeze=True 时 P 不参与优化（只训练图像路径）。
    source_word_readout_init: str = ""
    source_word_readout_freeze: bool = False
    # DEV §2.2.101 / C351：配对记忆读出头（opt-in）。训练侧 FIFO 保存 detach 的
    # pooled 图像 Z 与词典金标，每 refit_every 个 optimizer step 做一次闭式岭回归
    # 重拟合；读出头不进入任何损失，因此对编码器零梯度，Z 的 PR/d/maxshare 不变。
    # False（默认）不创建任何对象，与旧路径逐位相同。
    word_readout_bank: bool = False
    word_readout_bank_capacity: int = 1024
    word_readout_bank_refit_every: int = 25
    # C117：仅投影跨模态文本 CE 对 text_decoder 参数的梯度；0=旧行为，1=完全阻断。
    # 不 detach reader 输入，也不影响自重建或其他损失的 decoder 梯度。
    cross_text_decoder_grad_block: float = 0.0
    # C291：完整冻结 text_decoder 参数（recon/cross 均不更新），但保留
    # reader→decoder 输入梯度。默认关闭；不等同于 C117 的 cross-only 投影。
    freeze_text_decoder: bool = False
    # C302：I→T 跨模态 CE 的读取节点。reader=历史行为；predictor=复用
    # txt_from_img→shared predictor 的同一预测节点计算 CE 与 cross-pred latent。
    cross_text_gen_point: str = "reader"
    # other-source 反事实 CE 排序；other 分支 stop-gradient，B=1/g=1 无历史时旁路。
    cross_cf_weight: float = 0.0
    cross_cf_margin: float = 0.1
    cross_cf_other_detach: bool = True
    # C100：只约束正确 token 的 own-other 平均 logit 差，不含 logsumexp；默认 0。
    # 复用 cross_cf_margin / cross_cf_other_detach 与上一 microbatch 源。
    cross_target_logit_weight: float = 0.0
    # C111：同 step 多源 logistic CE ranking；只使用先前 microbatch 的图像 Z。
    # 源 Z 始终 detach；False 保留 other 分支的共享 query/reader/decoder 梯度。
    cross_ms_weight: float = 0.0
    cross_ms_max_sources: int = 3
    cross_ms_other_detach: bool = False
    # C25：own CE 相对 detached zero-attention 基线的 source utility margin。
    # 不需要跨 batch 负源，B=1/g=1 有定义；不证明样本特异性或 grounding。
    cross_zero_util_weight: float = 0.0
    cross_zero_util_margin: float = 0.1
    # C407 / DEV §2.2.128：target-side minimal pair（默认关闭）。与 C1/C100 一族
    # （同目标换源）对偶：同一图像源 + 同一已被 mask 的目标位置把内容词换成语义同类
    # 单 token 词，用 softplus(m - (CE_neg - CE_own)) 拉开逐行 CE。不新增参数、不使用
    # 批内负例/队列，B=1 精确可算；lexicon 形如 "cat:dog,red:blue"，启动时只保留
    # 编码长度恰为 1 且 id 互不相同的词对。
    minimal_pair_enable: bool = False
    minimal_pair_weight: float = 0.0
    minimal_pair_margin: float = 0.1
    minimal_pair_lexicon: str = ""
    minimal_pair_require_scene_filter: bool = False
    minimal_pair_delta_reference: bool = True
    # DEV §2.2.130 / C525：reader 输出上的丢弃式内容词辅助头（默认关闭）。
    # 只在 txt_from_img 的 reader 输出（送 text decoder 之前的 z_j）上加
    # L_cw = CE(U z_j, w_j)：U∈R^{V_c×d} 线性无 bias，位置口径与跨模态文本 CE
    # 完全相同（ce_valid），label 为目标 token id 落在固定内容词 id 集合内的行。
    # U 由 trainer 持有、不进 model.state_dict，推理不使用；enable=0 或 weight=0
    # 时不创建 U、不加损失项、不改任何已有张量与随机流（与旧路径逐位等价）。
    content_word_head_enable: bool = False
    content_word_head_weight: float = 0.0
    content_word_head_ids: str = ""   # 逗号分隔的内容词 token id（升序去重后建头）
    # DEV §2.2.149：源必要内容对比（SNC，opt-in、默认关闭）。答案词 id 集合定义
    # 「哪里有内容答案位」；donor 队列由 model 侧持有（不进 ckpt）。
    snc_enable: bool = False
    snc_weight: float = 0.0
    snc_tau: float = 0.5
    snc_eps: float = 0.05
    snc_answer_ids: str = ""          # 逗号分隔的答案词 token id
    snc_donor_capacity: int = 64
    # DEV §2.2.180：different-answer donor 源下，对 donor 自己的答案做全词表
    # CE 的 ln2 铰链；0=原 SNC。相对 SNC 的系数，绝对系数=snc_weight*本值。
    # 只适用于 donor 标签在同一 query 模板中成立的任务。
    snc_donor_ce_weight: float = 0.0
    # C28/DEV §2.14：文本 query 读取图像 source 的 reader 基元。
    # attention=原 SDPA reader；relation_field=低秩多通道乘性门控消息；
    # linear=masked mean(source)+单线性映射的诊断瓶颈（§2.2.25）。
    # 仅替换 txt_from_img，不改 img_from_txt；默认保持旧路径与 checkpoint 行为。
    cross_txt_reader: str = "attention"
    # DEV §2.2.121：attention reader 的带宽/锐化旋钮（默认关闭，逐位保持旧路径）。
    # topk>0 时每个 query/head 只在得分最高的 topk 个有效 source 上归一化；
    # temp 是 softmax 温度（<1 更锐，1 为旧行为）。二者只支持 attention。
    cross_txt_attn_topk: int = 0
    cross_txt_attn_temp: float = 1.0
    # 可学习逐 head 温度：log_temp 初始 0（严格等价 temp=1），训练可选择锐化。
    cross_txt_attn_temp_learnable: bool = False
    # C397：reader 的 source-only extra readout slots；r=0 不创建参数。
    cross_txt_extra_slots: int = 0
    # §2.2.135：每个 slot 独立的 d->k->d 输出残差；默认关闭。
    cross_txt_slot_specific: bool = False
    cross_txt_slot_rank: int = 8
    cross_txt_slot_gamma: float = 0.1
    relation_field_k: int = 4
    relation_field_rank: int = 16
    relation_field_lambda: float = 1.0
    relation_field_eta: float = 1.0
    # C66/DEV §2.2.16-c66：仅 txt_from_img 的 Q 支路逐位置残差适配器。
    # none 不创建参数；lif/gelu 等参，out 零初始化。只支持 attention reader。
    cross_txt_q_adapter: str = "none"
    cross_txt_q_adapter_ratio: float = 0.25
    cross_txt_q_adapter_beta: float = 0.9
    cross_txt_q_adapter_threshold: float = 0.5
    cross_txt_q_adapter_steps: int = 4
    cross_txt_q_adapter_gamma: float = 1.0
    # DEV §2.2.86 / C325：txt_from_img 的 query 残差比例（1=旧行为，0=只用
    # source attention 输出）。G0 显示 query 旁路主导 reader 输出，调低它可让
    # donor margin 的源差从 ~.0003 升到 ~.014 CE；默认 1 保持逐位等价。
    cross_txt_query_residual_scale: float = 1.0
    # DEV §2.2.165 / C534：reader 尾部旁路，把 `_attend` 返回（out 之后、尾部之前）
    # 的消息逐位置直连 reader 输出：y = x + gate * (h 或 diag*gain 或 U Vᵀ h)。
    # none 不创建参数；三种模式都以标量门 gate 起步（默认 0 ⇒ 逐位等价旧路径）。
    cross_txt_bypass: str = "none"
    cross_txt_bypass_scale: float = 0.0
    cross_txt_bypass_rank: int = 8
    # DEV §2.2.86：源交换重建 margin（默认关闭）。FIFO 存历史图像 token Z 作
    # donor，margin = softplus(m + CE_donor - sg(CE_own))；只惩罚 donor CE，
    # 不重复加权 own CE。B=1 有定义，donor 与正例都 detach 入队。
    source_swap_margin_weight: float = 0.0
    source_swap_margin_m: float = 0.2
    source_swap_margin_capacity: int = 64
    # DEV §2.2.215 ICB（默认关闭）：原生 Z token 集合的无参数双向内容绑定损失。
    # own 为正、matched/random donor 来自 FIFO 样本池并由当前参数 θ_t 当代重编码
    #（C661 donor provenance，B=1/grad_accum=4 有定义）；C663 评分前 subtract per-modality
    # 因果 running mean μ 再 ℓ2 归一化（防 global-mean 主导/CE 塌缩）；固定 τ=0.07
    #（不作为可学习或扫描参数），fp32 logsumexp，空集合/零范数旁路。
    icb_weight: float = 0.0
    icb_tau: float = 0.07
    icb_bank_capacity: int = 64
    icb_seed: int = 123
    icb_eps: float = 1e-6
    # DEV §2.2.217 B1（默认关闭）：encoder 最终 Z 输出端按模态减因果 running mean μ
    #（online/target 同步、anchor 自更新；eval 只读 ckpt buffer），结构性去共模。
    z_output_center: bool = False
    z_output_center_window: int = 200
    # DEV §2.2.268 NFM-Z（默认关闭）：逐样本特征维归一化 token 均值通道 + 零和残差。
    # 使用原生 encoder tokens，不引入外部帧/保护行/stop-grad/running buffer；
    # 与 z_output_center/semantic_pool/protected/adaptive_frame 等互斥，需独立预注册。
    z_mean_feature_norm: bool = False
    z_mean_feature_norm_eps: float = 1e-6
    # DEV §2.2.218 B2（默认关闭）：全局均值能量占比平方铰链势垒。
    z_mean_energy_barrier_weight: float = 0.0
    z_mean_energy_barrier_max_ratio: float = 0.5
    # DEV §2.2.219 D（默认 ce，等价旧路径）：ICB 方向目标可换正目标平方铰链。
    icb_objective: str = "ce"
    icb_hinge_margin: float = 0.5
    # C42/DEV §2.2.16-c42：原生 SigLIP pooler 的逐样本方向保持；默认关闭。
    native_pool_distill_weight: float = 0.0
    native_pool_distill_eps: float = 1e-12
    # DEV §2.2.179 规范坐标蒸馏（C567）：用 16k 行在冻结前端上标定的 CCA 帧把 z 拉到
    # 共享坐标 u=f·A；目标逐样本、96 维、与 ckpt 无关。默认 0 ⇒ 旧路径逐位不变。
    canonical_distill_weight: float = 0.0
    canonical_frame_path: str = ""
    canonical_k: int = 96
    # C571（DEV §2.2.185）：帧的**输入空间**。frontend = trunk 池化行（masked-mean，
    # 1024 维，旧路径）；teacher = 冻结 SigLIP2 pooler（768 维，逐样本、已由
    # native_pool hook 捕获）。两者都只是"固定线性目标"的来源，不改蒸馏口径。
    canonical_source: str = "frontend"
    canonical_teacher_dim: int = 768  # 本仓库教师为 SigLIP2-base pooler
    # C571：监督哪一对。self = 复现自身（W z_own → u_own，C567 旧口径）；
    # cross = 预测**配对侧**（W z_i → u_t、W z_t → u_i），与读出 `ro(z_i W, u_t)` 同一目标。
    # 离线一阶判据：cos(∇L_ccd, ∇L_readout) = self **+.08/+.16**、cross **+.38**（两个目标空间同结论）；
    # 100 步 full-batch 模拟里 self 把读数改坏（−.02），cross 不坏（≈0）。
    canonical_objective: str = "self"
    # C568：把共享头固定在离线拟合的闭式解上（并冻结），使 100 步臂只检验主干
    # 能否把 u 拉成线性可读；空路径 = 从随机初始化开始训练（C567 旧路径）。
    canonical_head_init: str = ""
    canonical_head_frozen: bool = False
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
    # DEV §2.2.159：关系度量蒸馏（Gram 匹配，默认关闭）。
    # 与 §2.2.16-c42/c43 的点积式蒸馏不同：这里匹配**成对相似度的 Gram**，对正交变换与
    # 正尺度不变（保留 Z 自己的 gauge），且只要教师行不全同，塌缩解损失严格为正
    # （Lean RelationDistill R1–R3）⇒ 对齐与反塌缩是同一项。FIFO 只存 detach 配对行，
    # 梯度只经当前 microbatch 的 pooled Z 回传（B=1 可行）。weight=0 时不建模块。
    relational_metric_weight: float = 0.0
    relational_metric_queue: int = 256
    relational_metric_min_rows: int = 32
    relational_metric_image_weight: float = 1.0
    relational_metric_text_weight: float = 1.0
    # 0 = 单位范数 Gram（与 Lean R1–R3 的前提一致）；1 = 先去配对均值再算 Gram
    # （§2.2.157 的共模去除，但离开 Lean 前提，只作诊断开关）。
    relational_metric_center: int = 0
    # DEV §2.2.164：0 = 逐模态 Gram（现行，跨模态块自由 ⇒ 零损失也可能 chance 检索）；
    # 1 = 联合 Gram（把 image/text 行拼成 2n 行集合一起匹配，跨块被定住）。
    # 联合模式下损失按 within-img / within-txt / cross 三块各自取均值再平均。
    relational_metric_joint: int = 0
    # DEV §2.2.167：跨模态块对角（配对）项的平方残差权重。0 = 均匀平均；
    # n-1 = 配对项与非配对项总权重相等（梯度不再被 n²-n 个非配对残差淹没）。
    relational_metric_paired_weight: float = 0.0
    # DEV §2.2.170：队列 InfoNCE（逐样本对齐）。负例来自 FIFO 里其它样本的教师行；
    # 必须与共享适配器（native_pool_shared_adapter）同用才有定帧力。
    relational_metric_nce_weight: float = 0.0
    # DEV §2.2.172：历史 C562u 开关。默认 NP/NCE 已读干净 img_tokens/txt_tokens；
    # True 只会再做一次 clean 前向，并非 masked→unmasked。保留用于复现实验，
    # 新的 masked-ctx/clean 性能点消融必须使用独立、命名明确的 pooled_source。
    pooled_unmasked_tap: bool = False
    relational_metric_nce_tau: float = 0.07
    # C46/DEV §2.2.16-c46：同模态逐有效 token 的原生 hidden 方向保持。
    native_token_distill_weight: float = 0.0
    # §2.2.29(b)：C42 的 image/text 教师适配器共享同一映射。分开的适配器可以各自
    # 吸收模态；共享映射迫使两个模态落在同一教师坐标系（A(p_i)≈t_i、A(p_t)≈t_t，
    # t_i/t_t 已跨模态对齐），是“硬对齐=共享坐标系”的最小实现。
    native_pool_shared_adapter: bool = False
    # C560 配对实验：>0 时在独立 fork RNG 中初始化 NP 适配器，避免另一臂新增
    # sample_pool 模块改变其初值；0=保留历史初始化顺序（默认，旧路径不变）。
    native_pool_init_seed: int = 0
    # DEV §2.2.119 (9k)：C42 适配器类型。learned=旧的可训练 nn.Linear（逐位等价）；
    # closed_form=按 FIFO (学生 pooled, 教师 pooled) 行闭式岭回归的 non-trainable buffer。
    # 只用 pooled 行拟合，故与 native_token_distill_weight>0 互斥（见 validate）。
    native_pool_adapter_kind: str = "learned"  # learned | closed_form
    # DEV §2.2.119 (9l)：closed_form 下同时中心化拟合与余弦（P1b）；0=旧路径。
    native_pool_adapter_center: int = 0
    native_pool_adapter_ridge: float = 1e-3   # 相对岭：λ = ridge · mean(diag(XᵀX))
    native_pool_adapter_warmup: int = 512     # 首次拟合所需行数；须 > dim（(9k)(d)）
    native_pool_adapter_refit: int = 0        # 0=只拟合一次；>0=每新增 K 行重估
    native_pool_adapter_capacity: int = 1024  # FIFO 容量（行）
    # DEV §2.2.132：教师共享子空间的非对称蒸馏（SSD）。FIFO 存教师跨模态 pooler
    # 对与同行学生 pooled Z；每 refit 行闭式求岭化 CCA 的 top-k 共享坐标，学生侧
    # 经 non-trainable 闭式适配器对齐到该坐标（锚 = 共享坐标对均值）。默认关闭，
    # 关闭时逐位等价旧路径。
    shared_subspace_distill_weight: float = 0.0
    shared_subspace_distill_k: int = 16
    shared_subspace_distill_fifo: int = 512
    shared_subspace_distill_warmup_rows: int = 320
    shared_subspace_distill_refit_rows: int = 128
    shared_subspace_distill_cca_ridge: float = 10.0   # 相对岭：λ = ridge·mean(diag(cov))
    shared_subspace_distill_adapter_ridge: float = 1e-2  # 相对岭：λ' = ridge·mean(diag(XᵀX/n))
    shared_subspace_distill_side: str = "text"  # text | image
    # 目标坐标口径：average=(s_i+s_t)/2（预注册臂；两侧噪声估计的均值，held-out
    # 可读性更高：C436 k=16 text cos .429/top1 .093），paired=被训练侧对齐教师对侧
    # 共享坐标（文本→s_i、图像→s_t；C436 text→s_i .322/.025），供后续「度量对齐」
    # 臂使用。默认 average 与预注册一致。
    shared_subspace_distill_target: str = "average"  # average | paired
    # DEV §8.15：可选 .pt 标定（mu_i/mu_t/proj_i/proj_t/adapter/k/target 等），
    # 在 init-from 后覆盖 SSD 的 non-trainable 读出，使第 0 步就有非零 L_SSD；
    # 不填充 FIFO，故 warmup/refit 计数仍从本 run 的新样本开始。默认空=旧路径。
    shared_subspace_distill_init: str = ""
    # §2.2.29 token 级教师锚定：固定共享随机投影 R（教师 hidden D -> 共同 d，
    # 行正交并乘 sqrt(D/d)）把冻结教师 token 投到 Z 空间，逐有效 token 余弦。
    # 与 C46 的区别是 R 固定、不可学习，避免适配器吸收；默认 0。
    teacher_token_anchor_weight: float = 0.0
    teacher_token_anchor_seed: int = 20261211
    teacher_token_anchor_eps: float = 1e-6
    # §2.2.30 教师 pooler 全局 token：g = LN(R t_pooler)，R 为固定共享 JL 投影。
    # g 作为 Z 的样本级对齐锚点，只服务对比/探针；不进入 JEPA 预测或掩码重建，
    # 避免全图教师信息泄漏到被掩位置。默认关闭。
    teacher_global_token: bool = False
    teacher_global_token_seed: int = 20261211
    # §2.2.32 跨模态全局预测：共享 predictor 把“掩码输入的内容池化”映射到
    # 配对模态的干净教师 g；无泄漏（输入只看掩码内容）、B=1 逐样本。
    # 依赖 teacher_global_token=True。
    teacher_global_pred_weight: float = 0.0
    teacher_global_pred_hidden: int = 512
    # §2.2.34：predictor 输出队列上的 VICReg 反塌缩（防止 q 退化为常数）。
    teacher_global_pred_anti_weight: float = 0.0
    teacher_global_pred_anti_gamma: float = 1.0
    teacher_global_pred_anti_cov: float = 0.04
    teacher_global_pred_anti_min_count: int = 32
    teacher_global_pred_anti_queue: int = 512
    teacher_global_pred_anti_eps: float = 1e-6
    # §2.2.226 raw token-mean teacher-anchor regression：干净 token 均值直接
    # 回归到固定 JL-LN 教师 g；依赖 teacher_global_token=True；默认 0 不改变旧路径。
    raw_teacher_mean_weight: float = 0.0
    # §2.2.271 TGC-RTA：RTA 目标 g 按冻结教师目标共同均值因果中心化
    # （g - μ_g），使模型自身权重学习零跨样本均值语义坐标，替代输出 zoc buffer。
    # C833/C834（seed42/seed44 连续数据流）G2+G3 PASS 后默认 True；仅
    # raw_teacher_mean_weight>0 时生效，显式 False 回退 full-g RTA 旧路径；
    # 生效时与 z_output_center 互斥。
    raw_teacher_mean_target_center: bool = True
    raw_teacher_mean_target_center_window: int = 200
    # §2.2.256 PSA：固定教师 CCA 共享子空间基文件（.pt，键 basis_image/basis_text，
    # 形状 (d,k) 且列正交）。非空时 RTA 只约束共享投影；默认空保持 full-g 旧路径。
    raw_teacher_shared_proj: str = ""
    raw_teacher_shared_mode: str = "proj"
    # §2.2.259 WC-RTA：固定教师 CCA 方向/权重文件（.pt，键 canonical_image/
    # canonical_text/weights）；非空且 weight>0 时增加加权 canonical 对齐损失；
    # 默认空/0 不改变旧路径。
    raw_teacher_wc_basis: str = ""
    raw_teacher_wc_weight: float = 0.0
    # §2.2.275 候选 K 单目标 PGCT：冻结教师条件均值算子（fixed=加载标定 .pt；
    # online=训练流配对 FIFO 周期两阶段岭重拟合）。默认 weight=0 不建模块。
    raw_teacher_pgct_weight: float = 0.0
    raw_teacher_pgct_mode: str = "fixed"
    raw_teacher_pgct_basis: str = ""
    raw_teacher_pgct_private_weight: float = 1.0
    # §2.2.276 度量迹归一化（默认 none 保持旧行为）：trace 时按模态对
    # W_pred 乘 d/tr(W_pred)，使 tr(W̃)=d、平均特征值1；各向同性 W=cI→I。
    raw_teacher_pgct_metric_norm: str = "none"
    raw_teacher_pgct_stopgrad: bool = True
    raw_teacher_pgct_mask_seed: int = 20261222
    raw_teacher_pgct_mask_ratio: float = 0.5
    raw_teacher_pgct_online_capacity: int = 128
    raw_teacher_pgct_online_min_fit: int = 32
    raw_teacher_pgct_online_refit_every: int = 20
    raw_teacher_pgct_ridge: float = 1e-2
    raw_teacher_pgct_cov_ridge: float = 1e-4
    # §2.2.227 SAP：冻结塔原始 hidden token 上训练单查询注意力池化，得到语义
    # 池化 token m；用 z_i = m + (u_i - mean u) 替换旧样本均值通道（保留零和
    # 残差）。依赖冻结 SigLIP2 双塔、native_text_no_mask 与 RTA 监督；默认关。
    semantic_pool_token: bool = False
    semantic_pool_lr_scale: float = 1.0
    # Stage 1 候选：非 RTA 损失看到 detached `_sem`，仅 RTA 使用 attached
    # `_sem` 反传到 semantic_pool；默认关，不改变 C676 旧路径。
    semantic_pool_stopgrad_non_rta: bool = False
    # 配对集合 HSIC：在当前 optimizer window 的 paired masked-mean 上估计
    # 跨模态统计依赖；总损失为 -w*HSIC（最大化依赖）。G<min_pairs 或任一侧
    # 无变异时为 0；不是单独反塌缩或语义证明。
    # 默认 0；sigma>0 固定带宽平方，sigma=0 使用合并窗口距离中位数（detach）。
    paired_hsic_weight: float = 0.0
    paired_hsic_sigma: float = 0.0
    paired_hsic_min_pairs: int = 3
    # 当前 step 配对 masked-mean 的对称 InfoNCE 辅助对照；G<2 精确旁路。
    # 历史 detach、当前块可微；不跨 rank/step 收集负源，不是 token 对应目标。
    paired_contrast_weight: float = 0.0
    paired_contrast_temperature: float = 0.07
    paired_contrast_warmup_steps: int = 100
    # final=shared core 后的共同 Z（旧行为）；head=head 输出、shared core 前。
    # 仅选择同一辅助 InfoNCE 的作用点，不增加 decoder/reader 的 hidden 旁路。
    paired_contrast_source: str = "final"
    # §2.2.41 C209：共享 pooled Z -> caption 内容 token 多热 BCE 辅助头。
    # 默认 0；只有 >0 时创建 [vocab,dim] 线性头。不使用队列/负样本，不接 decoder。
    caption_bow_weight: float = 0.0
    caption_bow_vocab_size: int = 0
    # DEV §2.2.80：文本锚定在线概念分类器（默认关闭）。
    # 文本侧停梯度 pooled Z 训练线性头 W；图像侧用 detach(W) 的余弦 CE
    # 训练图像编码器。lexicon_ids 是固定视觉词 token id，由训练入口从
    # --shared-concept-lexicon JSON 写入；只对齐 Z/ker W 的语义商空间。
    shared_concept_weight: float = 0.0
    shared_concept_lexicon_ids: tuple[int, ...] = ()
    shared_concept_anchor_ckpt: str = ""
    shared_concept_tau: float = 0.07
    shared_concept_image_weight: float = 1.0
    shared_concept_text_weight: float = 1.0
    # DEV §2.2.117：对称双侧锚 CE。False（默认）= 文本路 detach（历史行为）；
    # True = 文本 CE 的梯度进入文本 token，需要 text_weight>0。
    shared_concept_text_grad: bool = False
    shared_concept_min_rows: int = 1
    # DEV §2.2.81：类平衡重加权（C317）。class_prior 是训练流 gold 类边缘
    # π_c（长度 = lexicon，非负、和为 1），class_balance 是 β：
    # ω_c=π_c^{-β}/Σ_{π>0}π^{1-β}，β=0 退化为 C315 的等权；只在显式启用时
    # 由训练入口从 --shared-concept-class-prior JSON 写入。
    shared_concept_class_prior: tuple[float, ...] = ()
    shared_concept_class_balance: float = 0.0
    shared_concept_class_balance_cap: float = 0.0
    # DEV §2.2.82：固定 p0h 参考类均值偏置（长度 = lexicon）。训练与读出都
    # 用 u-b，b 由 dev/eval_concept_anchor_features.py --save-reference-bias
    # 预计算；默认空 = 未校准（C315 路径）。
    shared_concept_logit_bias: tuple[float, ...] = ()
    # DEV §2.2.89 / C331：把固定偏置升级为跨 step EMA 类均值 logit 追踪。
    # b_{t+1}=(1-α)b_t+α·mean_i u_i（图像侧全类 logits，detach），训练与读出
    # 都用 u-b；α=0 关闭并逐位等价旧路径。初值取 shared_concept_logit_bias
    # （若给出）或首个 batch 的类均值，状态是模型 buffer，不进主干参数。
    shared_concept_logit_bias_ema: float = 0.0
    # DEV §2.2.83：caption 多词监督（同句所有词表词作为均匀正例）；默认关闭，
    # 与 class_balance 互斥，k=1 时退化为 §2.2.80 的单字 CE。
    shared_concept_multi_positive: bool = False
    # DEV §2.2.114：集合值文本锚 MIL（默认关闭）。对每个 caption 词在有效图像
    # token 上取 logsumexp，训练 token 集合覆盖词锚；不经过 pooled 读出。
    # coverage_weight>0 时加覆盖 hinge，gamma 是均匀份额 1/S 的比例。
    shared_concept_token_weight: float = 0.0
    shared_concept_token_coverage_weight: float = 0.0
    shared_concept_token_coverage_gamma: float = 0.5
    # 每图 token 去均值：对共同平移不变，消灭“所有 token 压到共模向量”的
    # 塌缩解；默认开启。原始余弦（0）只作机制诊断臂。
    shared_concept_token_center: bool = True
    # DEV §2.2.114 / C377：False=原 token 维覆盖目标；True=把 LSE 作为逐词
    # logit，在词类维对 caption present 集合做均匀多标签 CE。后者才有词类间
    # 竞争；token 维 logsumexp 自身的分母不是词类负例。
    shared_concept_token_class_ce: bool = False
    # DEV §2.2.84 / C323：per-class EMA 残差 + FIFO 双队列 InfoNCE（默认关闭）。
    # 用 gold 首词的 per-class EMA 均值 μ_y 把 pooled Z 分成 μ_y+r，在图文残差上
    # 做对称 InfoNCE；队列提供 B=1 负例，uniformity 项在残差常数塌缩点提供
    # 非零梯度障碍。纯记忆状态，不进入主干结构，不改 JEPA/reader/decoder。
    residual_queue_weight: float = 0.0
    residual_queue_capacity: int = 256
    residual_queue_beta: float = 0.05
    residual_queue_tau: float = 0.07
    residual_queue_uniformity_weight: float = 0.1
    # DEV §2.2.85 / C324：残差 VICReg（默认关闭）。图像残差对齐 detach 文本残差，
    # 队列图像残差做每维方差铰链（下限 var_target，按 C315 exp100 的类内 std 取
    # 0.21）与协方差去相关；没有负例，避免 C323 的异类分类捷径与类内方差收缩。
    residual_vicreg_weight: float = 0.0
    residual_vicreg_capacity: int = 256
    residual_vicreg_beta: float = 0.05
    residual_vicreg_align_weight: float = 0.1
    residual_vicreg_var_weight: float = 1.0
    residual_vicreg_var_target: float = 0.21
    residual_vicreg_cov_weight: float = 0.04
    residual_vicreg_eps: float = 1e-6
    # 白化跨模态谱目标 + 跨 step 协方差记忆（math/dev.md §2.2.93；默认关闭）。
    # 目标 J=tr(T^T T)，T=Sigma_xx^{-1/2}Sigma_xy Sigma_yy^{-1/2}；返回损失 1-J/d。
    # 三个 d×d 协方差以 EMA 跨 step 维护（B=1 下唯一可估路径），白化与自协方差
    # detach，只有当前 microbatch 的交叉项回传梯度；每样本先 L2 归一化。
    # eps_rel 是相对谱下限（隐式秩截断），放大倍数上界 1/eps_rel。
    cross_spectrum_weight: float = 0.0
    cross_spectrum_beta: float = 0.05
    cross_spectrum_eps_rel: float = 1e-2
    cross_spectrum_min_rows: int = 4
    # 无标签正交跨模态桥（math/dev.md §2.2.101；默认关闭）。
    # 记忆维护配对 pooled Z 的 mu/Sigma_xx/Sigma_xy/Sigma_yy（EMA），每
    # solve_every 个 optimizer step 用中心化交叉协方差做一次 d×d SVD，得到
    # 正交旋转 R=UV^T；readout=1 时把它作用到 shared_concept 的图像侧读出，
    # 使**同一个**冻结文本锚在图像侧生效。R 正交 ⇒ 范数/谱/PR/d 不变，
    # 桥不可能塌缩表示（与白化/岭映射相反）。
    cross_modal_bridge_enabled: bool = False
    cross_modal_bridge_beta: float = 0.0   # 0=纯累积平均（与离线估计器同口径）
    cross_modal_bridge_min_rows: int = 256
    cross_modal_bridge_solve_every: int = 25
    cross_modal_bridge_readout: bool = False
    # §2.2.140：精确配对行 FIFO（>0 时 solve 从这些行重算矩，而不是用 EMA 累积）。
    # C361 实测在线累积矩陈旧：同一 ckpt 在线 R 只有 1.80× 机会、新鲜重估 4.66×。
    # 必须 >= min_rows，否则 FIFO 永远凑不满会静默退化成 EMA。
    cross_modal_bridge_fifo_capacity: int = 0
    # §2.2.140：岭化 CCA 的 canonical 方向数；0=不建，保持旧路径逐位不变。
    cross_modal_bridge_cca_k: int = 0
    cross_modal_bridge_cca_ridge: float = 0.1
    # §2.2.140.1：Z-only 图文匹配判别头（ITM）。逐对 BCE，候选 = 当前行正例 +
    # 运行池里其他训练行的文本；常数解下界是 ln K − ((K−1)/K)ln(K−1)，不含 Z，
    # 因此低于下界即证明用上了样本特异信息。默认 0 时完全不创建。
    itm_weight: float = 0.0
    itm_pool_rows: int = 16           # 运行池容量（行）；0 时只剩 batch 内负例
    itm_max_age_microbatches: int = 16  # 池行的最大 age（以 microbatch 计）
    itm_temperature: float = 1.0
    # 默认 detach：阶段 A 只训 reader + 判别头，不把 ITM 梯度回传给 encoder。
    itm_detach_features: bool = True
    # 读出接口中心化（§2.2.101 附录 A）：shared_concept 的 cosine logits
    # 先减掉记忆里的运行均值，再与锚做余弦。未启用桥时也可单独打开。
    shared_concept_center: bool = False
    # 教师 Gram 锚定跨模态对齐（math/active.md §2.2.19；默认关闭）。
    # 当前 optimizer window 的学生 pooled Z 跨模态 Gram 回归冻结 SigLIP2
    # teacher Gram；教师 stop-gradient，G=1 旁路，G=4 只有 12 个非对角项。
    # 窗口 rank-local、每 step 清空，不入 M̄/EMA/checkpoint；不接 reader/decoder。
    teacher_cross_gram_weight: float = 0.0
    teacher_cross_gram_min_pairs: int = 2
    teacher_cross_gram_eps: float = 1e-6
    # 类均值 Gram 记忆目标（math/dev.md §2.2.109；默认关闭）。
    # 逐类 EMA 记忆图像 pooled Z（η_c=max(η,1/(n_c+1))，历史 stop-gradient、
    # 当前 microbatch 的行保梯度），把去共模余弦 Gram 对齐到冻结锚行 Gram。
    # B=1 可估；记忆 [C,d] 随 checkpoint 保存；不接 reader/decoder/JEPA/Flow。
    class_gram_weight: float = 0.0
    class_gram_eta: float = 0.05
    class_gram_min_count: int = 2
    class_gram_shrink: float = 8.0
    class_gram_eps: float = 1e-6
    # §2.2.109 D6：目标 Gram 的逆二阶谱加权（0=平权旧行为；0.01=相对地板 ρ=1% λ_max）
    class_gram_spectral_balance: float = 0.0
    # DEV §2.2.125：实例保护（opt-in，默认关闭）。语义商空间 z−P(z)·A 上的
    # 冻结银行绝对 log-loss；A 由 dev/build_instance_bank.py 从导出拟合行计算。
    # 0=关闭并逐位等价旧路径；本项不产生语义监督，也不改 decoder 的 Z-only 契约。
    instance_retention_weight: float = 0.0
    instance_retention_tau: float = 0.07
    instance_retention_capacity: int = 256
    instance_retention_seed: int = 1234
    instance_retention_ckpt: str = ""
    # 首次加载时写入实际文件 SHA256；resume 必须提供同一冻结制品。
    instance_retention_sha256: str = ""
    # 逐样本跨模态教师蒸馏（math/active.md §2.2.20；默认关闭）。
    # image pooled Z -> 配对 teacher text、text pooled Z -> 配对 teacher image，
    # 两个无 bias 线性适配器 + 余弦损失；B=1 逐样本有定义，无队列/负样本。
    cross_pool_distill_weight: float = 0.0
    cross_pool_distill_eps: float = 1e-6
    # DEV §2.2.119.2：两模态共用同一个无 bias 线性端（秩满时才可能定帧）。
    # 默认 False = 逐模态 adapter（旧行为，逐位等价）。
    cross_pool_distill_shared: bool = False
    # DEV §2.2.119.2：CPD 线性适配器的独立 lr 倍率（1.0=旧行为）。
    # 适配器是冻结教师目标的线性探针；短训里它若没拟合，帧力会被掩盖。
    cross_pool_distill_lr_mult: float = 1.0
    # DEV §2.2.119.4 语义锥（默认关闭）：中心化 pooled 配对余弦低于 τ 时对图像侧施
    # hinge，锥内不施力；文本侧默认 stop-grad（只把图像拉进文本帧）。目标不是教师
    # （§2.2.119.3 已证 pooled 级教师目标不可达），而是另一模态自身的内容方向。
    semantic_cone_weight: float = 0.0
    semantic_cone_tau: float = 0.5
    semantic_cone_text_weight: float = 0.0
    semantic_cone_eps: float = 1e-6
    # 锥的专用 M̄（masked-mean pooled Z）EMA 率；与 native_pool_residual_alpha 独立，
    # 因为两者中心化的是不同 pooled 空间（§2.2.119.4）。
    semantic_cone_mean_alpha: float = 0.1
    # DEV §2.2.119.4(10k)：把锥作用在冻结锚行空间的正交补（Lean
    # AnchorComplementCone.anchor_complement_stationary）。默认关，逐位旧路径。
    semantic_cone_anchor_project: bool = False
    # DEV §2.2.119.4(10p)：图像侧正交规范固定（gauge fix）。R 由配对 pooled Z 的
    # Procrustes 闭式估计（polar(Xcᵀ Yc)），以 ramp 方式作用在图像 token Z 上；
    # 正交 ⇒ 图像 Gram/PR 不变、文本侧冻结锚不动、R 无梯度不持久。默认关，逐位旧路径。
    image_gauge_fix: bool = False
    image_gauge_fix_init_frame: str = ""   # npz：image_final_mean/text_final_mean（配对行）
    image_gauge_fix_ramp_steps: int = 20   # 0=直接全量帧；>0=前 N 步 polar 插值
    # DEV §2.2.119 (10r)：帧作用位置。post_core=旧行为；pre_core=在 core 输入端施加
    # （帧来源应为 head 级配对特征），共享主干在公共坐标里计算。
    image_gauge_fix_position: str = "post_core"
    # 帧跟踪：每 track_every 步用最近 track_rows 对 pooled 行闭式重估 R_step 并左乘
    # （R ← R_step R）。0=不跟踪（固定 init 帧）。
    image_gauge_fix_track_every: int = 0
    image_gauge_fix_track_rows: int = 256
    # DEV §2.2.119.4(9c) 跨模态词原型对齐（WPA，默认关闭）：两模态各维护 EMA 词原型，
    # 损失=以对方模态原型为分类权重的多正例 softmax（不用逐样本配对，无新参数）。
    # 只修 rank≤C 的词子空间；验收必须用**留出词**（同词表读数可被记忆通过）。
    word_proto_weight_img: float = 0.0
    word_proto_weight_text: float = 0.0
    word_proto_tau: float = 0.1
    word_proto_momentum: float = 0.99
    word_proto_min_count: float = 1.0
    # 留出词（词表内下标）：这些词**不作为 softmax 的键**、也不进正例，用于
    # 「同词表记忆」与「真正学会词方向」的分离（DEV §2.2.119.4(9b)）。
    word_proto_holdout: tuple[int, ...] = ()
    # 冻结教师记忆检索蒸馏（math/active.md §2.2.21；默认关闭）。
    # FIFO 保存历史配对学生 pooled Z + 冻结 SigLIP2 teacher pooler；当前
    # query 的 student profile 匹配 teacher profile。M=64、min_size=8 前旁路。
    teacher_memory_distill_weight: float = 0.0
    teacher_memory_capacity: int = 64
    teacher_memory_min_size: int = 8
    teacher_memory_min_energy: float = 1e-4
    teacher_memory_eps: float = 1e-6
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
    # §2.2.119.7/§2.2.119.8：冻结共享读出。True 时把 shared+linear 头按对数
    # 等距谱重新初始化并置 requires_grad=False。可训练的共用端定帧力精确为零
    # （命题 A′，W'=W·R⁻¹ 逐位吸收）；冻结端对**相对**帧有力。proj_dim<dim 为
    # 子空间限制读出（S^⊥ 的私有内容不受该项约束），proj_dim=dim 为全空间
    # 度量读出；谱展布只决定各模式速率（§2.2.119.7 C3，§2.2.119.8）。
    # 默认关，逐位旧路径。
    sample_contrast_freeze_head: bool = False
    sample_contrast_head_condition: float = 10.0  # 冻结臂的 λmax/λmin = κ≥1
    sample_contrast_head_seed: int = 20261215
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
    # §2.2.52：共享槽读出（默认关闭）。K 个共享 query 的槽级对称 InfoNCE；
    # 队列保存历史 [K,d] 槽行。只有 crossattn 池化提供槽级输出。
    sample_pool_slot_weight: float = 0.0
    sample_pool_slot_queue: int = 256
    sample_pool_slot_min_queue: int = 32
    sample_pool_slot_temperature: float = 0.07
    sample_pool_slot_center: int = 1
    sample_pool_slot_var_weight: float = 0.0
    # False（新建默认）：学生 pooled Z 成为 query/key 和条件记忆行；教师只做
    # 审计/门控。旧 ckpt 缺少此字段时迁移为 True，保留历史教师 g 对比路由。
    sample_contrast_use_teacher_global: bool = False
    sample_contrast_queue_size: int = 1024
    sample_contrast_min_queue: int = 32
    sample_contrast_temperature: float = 0.07
    sample_contrast_bias: float = -10.0
    sample_anticollapse_weight: float = 0.0
    # P1+P2 完成版（§2.2.26，默认关闭）：target-key 队列路径的共模中心化与
    # 投影后 VICReg。center 用 target 队列的投影均值去共模再归一化；anti 在
    # 中心化后的**未归一化**投影上做 variance hinge + 相关惩罚，与 contrast 独立加权。
    sample_contrast_center: bool = False
    sample_contrast_anti_weight: float = 0.0
    sample_contrast_anti_gamma: float = 1.0
    sample_contrast_anti_cov_weight: float = 0.0
    sample_contrast_anti_min_count: int = 32
    sample_contrast_anti_eps: float = 1e-6
    # 同一 optimizer step 的 g 个 microbatch 当前窗口；检测即时塌缩，避免长队列
    # 历史行掩盖当前 collapse。rank-local，前缀 detach；g=4 时 N=4，不是满秩证书。
    sample_window_weight: float = 0.0
    sample_anticollapse_var_gamma: float = 1.0
    sample_anticollapse_cov_weight: float = 1.0
    sample_anticollapse_min_count: int = 16
    sample_window_min_count: int = 2
    sample_anticollapse_eps: float = 1e-6
    # 条件样本记忆（默认关闭）：fresh 无条件 FIFO、hard 按跨模态相似度条件插入、
    # stats 独立 FIFO 只做反塌缩。hard 有偏且当前只用 pooled Z 余弦，不证明语义负例；
    # 启用前仍需数学/Lean 门禁与 B=1/g=4 短程实验。仅支持 online key source。
    conditional_memory_enable: bool = False
    conditional_memory_fresh_size: int = 256
    conditional_memory_hard_size: int = 128
    conditional_memory_stats_size: int = 256
    conditional_memory_hard_tau: float = 0.9
    conditional_memory_hard_max_age: int = 512
    conditional_memory_hard_max_per_cluster: int = 32
    conditional_memory_min_count: int = 2
    # 反事实源 bank：存“与另一模态记忆混淆”的源行，供 source margin 选最难错误源。
    # 只服务负样本采样，不等于已验证的语义负例；默认关闭。
    conditional_memory_cf_size: int = 128
    conditional_memory_cf_tau: float = 0.8
    conditional_memory_cf_max_age: int = 512
    conditional_memory_cf_max_per_cluster: int = 32
    conditional_memory_cf_min_count: int = 2
    # source margin：同一 query 下正确源应比反事实错误源高 margin。
    # 只训练 query/positive 侧与投影头；错误源 detach。默认 0。
    source_margin_weight: float = 0.0
    source_margin_margin: float = 0.1
    source_margin_mode: str = "both"  # txt_from_img | img_from_txt | both
    # True 时若 cf bank 带教师 key，屏蔽教师相似度 >= teacher_audit_fn_tau 的负源。
    source_margin_teacher_gate: bool = True
    # 教师审计 bank（默认关闭）：存 teacher/student 双 key，记录师生一致度；
    # 一致度高进 anchor，分歧或教师疑似假负例进 audit。只做审计，不直接蒸馏。
    teacher_audit_enable: bool = False
    teacher_audit_anchor_size: int = 128
    teacher_audit_audit_size: int = 128
    teacher_audit_tau_agree: float = 0.9
    teacher_audit_tau_disagree: float = 0.5
    teacher_audit_fn_tau: float = 0.9
    teacher_audit_max_age: int = 512
    teacher_audit_max_per_cluster: int = 32
    # hard-pair token-level 路由（默认关闭）：token 级 replay 选最难源图像，复用
    # txt_from_img reader/decoder 做反事实 CE。仅 B=1 有定义；不改变默认 CE。
    hard_pair_token_enable: bool = False
    hard_pair_token_weight: float = 0.0
    hard_pair_token_margin: float = 0.1
    hard_pair_token_capacity: int = 16
    hard_pair_token_min_count: int = 1
    hard_pair_token_teacher_gate: bool = True
    # 对称 image→text token 路由（默认关闭）：bank 存源文本 token，当前图像 query
    # 选最难文本源，复用 img_from_txt reader/image_decoder 做反事实重建 MSE。
    # margin 以像素/位置均方计，不能沿用文本 CE 的 nats margin；仅 B=1 有定义。
    hard_pair_text_token_enable: bool = False
    hard_pair_text_token_weight: float = 0.0
    hard_pair_text_token_margin: float = 0.0
    hard_pair_text_token_capacity: int = 16
    hard_pair_text_token_min_count: int = 1
    hard_pair_text_token_teacher_gate: bool = True
    # §2.2.36：教师键控样本级对比（默认关闭）。query 是干净内容池化（掩码上下文
    # 池化在 §2.2.32 已证明信息不足），key 是冻结教师 g；key 队列存 g（dim），
    # query 队列只用于估计中心化均值（dim）。
    teacher_key_contrast_weight: float = 0.0
    teacher_key_contrast_loss: str = "infonce"
    teacher_key_contrast_shared: bool = True
    teacher_key_contrast_kind: str = "linear"
    teacher_key_contrast_queue: int = 256
    teacher_key_contrast_min_queue: int = 32
    teacher_key_contrast_temperature: float = 0.07
    teacher_key_contrast_bias: float = -10.0
    teacher_key_contrast_center: bool = True
    teacher_key_contrast_energy_weight: float = 0.0
    teacher_key_contrast_energy_gamma: float = 0.2
    # §2.2.46（DEV）：非对称教师键控方向。both=0.5*(i2t+t2i)（旧行为）；
    # i2t=只保留 0.5*i2t（image query -> text key），t2i=只保留 0.5*t2i。
    # 单方向仍保持与 both 中对应项相同的半权重，不把该方向权重翻倍。
    teacher_key_contrast_direction: str = "both"
    # §2.2.47（DEV）：教师相似度硬负例。0=关闭（旧行为）；>0 时每个 query
    # 只保留 top-k 教师 key 相似的负键，tau 为假负例门控（key-key cos >= tau
    # 的负键排除）。默认关闭，不改变旧 checkpoint 行为。
    teacher_key_contrast_hard_neg_k: int = 0
    teacher_key_contrast_hard_neg_tau: float = 0.9
    # §2.2.48（DEV）：配对余弦教师键目标。loss=pair 时使用逐样本
    # 0.5*(1-cos(q_i,k_t)) + 0.5*(1-cos(q_t,k_i))，不含 softmax 队列负例；
    # dual_weight>0 且 direction=both 时再加 dual_weight*(1-cos(q_i,q_t))。
    # 默认 0 保持旧 InfoNCE/SigLIP 行为。
    teacher_key_contrast_pair_dual_weight: float = 0.0
    # §2.2.48（DEV）：教师 key 的文本侧改用固定长度 no-mask 原生末位 pooler
    # （C228/C56 协议），不覆盖 JEPA/NP 的 valid 教师特征。默认 False。
    teacher_key_text_nomask: bool = False
    # §2.2.49（DEV）：冻结在训练清单上拟合的共享线性 query 读出 A（z->key）。
    # 只允许 kind=linear、shared=True；A 无梯度，损失下降只能来自内容 Z。
    # 默认 False；resume 时由 checkpoint cfg 保持冻结状态。
    teacher_key_query_frozen: bool = False
    # §2.2.39：teacher-key 的 query 来源；content=内容池化经投影头，tokens=冻结
    # token 上的可训练 attention-pool 读出（只服务样本级读出，不进 JEPA/decoder）。
    teacher_key_query_source: str = "content"
    # §2.2.36 4f / §2.2.38：P0 冻结教师 pooled 特征 + 可学习 projection + B=1 memory bank。
    # 只训 projection 头，不回传 encoder；用于隔离“强特征”与“JEPA 内容特征”的差距。
    frozen_bank_weight: float = 0.0
    frozen_bank_loss: str = "siglip"
    frozen_bank_bias: float = 0.0
    frozen_bank_queue: int = 256
    frozen_bank_min_queue: int = 32
    frozen_bank_temperature: float = 0.07
    frozen_bank_center: bool = True
    frozen_bank_head_kind: str = "linear"
    frozen_bank_shared: bool = True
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
    joint_window_spectral_correction: bool = False  # C192 DEV：步末把各块前缀 gauss 行梯度差补到最终 window；仅单卡/token总矩/full gauss，不改旧loss日志
    spectral_eps: float = 1e-6       # bures/logdet/logsq 的特征值 clamp_min；不影响 gauss/lower/rank_adaptive
    token_spectral_weight: float = 0.3  # 有效 token Z 的谱势权重；不再观察 align/pooled 空间。
    # C139: only this term replaces PAC p/(1-p) modality gates with 1/2 each;
    # PAC LR/curriculum and all other loss terms are unchanged.
    token_spectral_pac_ungated: bool = False
    token_trace_norm_weight: float = 0.0  # 迹归一化相对谱集中惩罚；默认关闭，与幅度项并行。
    token_mpr_weight: float = 0.0         # 最小参与比铰链；PR>=r_cap 后零惩罚，DEV C5.3。
    token_mpr_r_cap: int = 32             # r=min(d,n-1,r_cap)；r<2 或零迹时 valid=0 且零旁路。
    token_mpr_eps: float = 1e-12
    token_corr_weight: float = 0.0       # 活跃维相关矩阵非对角均方；不处理死维/绝对方差。
    token_corr_var_eps: float = 1e-8      # 仅排除数值不可靠的零方差维，不是健康 std 阈值。
    token_trace_weight: float = 0.0     # 平均谱能量 >1 时的 hinge²；候选防膨胀项，默认关闭。
    token_within_weight: float = 0.0    # 序列内 Cw 的 rank-adaptive 谱势；0=关闭。
    # C103/DEV §2.2.16-c103：等权 masked sequence mean 的前缀窗口 PR 铰链。
    # 每 microbatch 立即反向，故只用此前 detach 行+当前块；G<3 或零迹旁路。
    # 100步 w=.1 未显示配对/检索/区域收益，保持0，不据此转默认或扫参。
    pooled_mean_pr_weight: float = 0.0
    pooled_mean_pr_eps: float = 1e-12
    # C127：跨 optimizer step 的 detached 序列均值精确行 FIFO。0=旧的step内前缀。
    # 仅rank-local/world_size=1；max_age=0表示不按step年龄额外淘汰。
    pooled_mean_pr_memory_capacity: int = 0
    pooled_mean_pr_memory_max_age: int = 0
    # 2026-12-15 秩守卫扩展（DEV §2.2.119.4(10e)）：把 C103 的 r=min(d,G-1)
    # 显式化到接近惰性臂的自然窗口 PR，并可选只约束图像侧（对称平均会让文本侧
    # 的高 PR 掩盖图像侧塌缩）。0/"both" 与旧路径逐位相同。
    # Lean：MinimumParticipationRatio.loss_eq_zero_iff_pr_ge 对任意 r>0 成立。
    pooled_mean_pr_target_r: int = 0
    pooled_mean_pr_side: str = "both"
    # DEV (10s)：EMA 谱守卫。>0 时用跨 step 指数加权二阶矩/均值替代窗口样本谱，
    # 把有限样本 PR 偏差从 ~PR/n 压到 ~PR/n_eff（n_eff≈2/β）；β=1 且 cap=G 时
    # 与窗口版逐位相同（退化等价冒烟 S1）。0 = 旧路径逐位不变。
    pooled_mean_pr_ema_beta: float = 0.0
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
    # 按内容位置 q 跨 microbatch 中心化的 pooled 谱（dev §2.2.14.18 P8–P11）。
    # 使用 W/ν、ν=N-Q 与 r=min(d,ν)；rank-local、不入 M̄ checkpoint，默认 0。
    token_pos_spectral_weight: float = 0.0
    # DEV §2.2.11.9：统一 W/N 的固定目标 PR 铰链与可选逐维能量。
    # 两个分组可独立做单变量实验；nu<2 时 PR/能量均无当前组内梯度，精确旁路。
    token_within_pr_weight: float = 0.0
    token_pos_pr_weight: float = 0.0
    token_group_pr_r_goal: int = 4
    token_group_pr_eps: float = 1e-12
    token_within_energy_weight: float = 0.0
    token_pos_energy_weight: float = 0.0
    token_group_energy_tau: float = 1.0
    token_group_energy_std_eps: float = 1e-6
    # False：固定 g_sigma=1；True：以 detach 的 q_sigma 在 q0,q1 间线性软门控 PR。
    token_group_energy_gate: bool = False
    token_group_energy_q0: float = 0.1
    token_group_energy_q1: float = 0.5
    # full：保留完整 d×d gauss（n<d+1 时零集不可达，结构性正损失不是纯训练失败）。
    # rank_adaptive：实验性 L_r=(||Σ||_F²-2trΣ+r)/r，r=min(n-1,d)。
    # 注意 R26.0：它是 full gauss 的仿射重标定，不是只作用于 r 个特征方向。
    spectral_smallbatch_mode: str = "full"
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
    # §2.2.111 池化谱带：跨样本协方差的迹保持收缩（目标 PR/d = target_pr）。
    # target_pr<=0 关闭（逐位旧行为）；开启后 pooled 读出经 (z-mu)M+mu。
    pooled_spectral_band_target: float = 0.0
    pooled_spectral_band_ridge_rel: float = 0.05
    pooled_spectral_band_beta: float = 0.0
    pooled_spectral_band_min_rows: int = 512
    pooled_spectral_band_solve_every: int = 25
    # C8：锚能量归一化居中几何 + detach 能量门控的当前 microbatch 序列内 PR。
    token_center_anchor_weight: float = 0.0
    token_center_anchor_min_energy: float = 0.01
    # §2.2.33：逐序列 token 居中总能量下限（RMS 口径；B=1 只用序列内 token）。
    token_var_weight: float = 0.0
    token_var_gamma_img: float = 0.2
    token_var_gamma_txt: float = 0.1
    token_var_eps: float = 1e-6
    # §2.2.255 / C775：逐样本文本 token 中心化谱的秩敏感势
    # L_rank^eps = r*(frob2+eps)/(trace^2+eps)-1，r=min(d,L-1)。
    # 默认 0 关闭；仅 opt-in，开启时只作用于文本 token，不改旧路径。
    token_rank_sensitive_weight: float = 0.0
    token_rank_sensitive_eps: float = 1e-8
    token_center_pr_weight: float = 0.0
    token_center_pr_r_cap: int = 4
    token_center_pr_energy_low: float = 0.01
    token_center_pr_energy_high: float = 0.03
    token_center_pr_eps: float = 1e-12
    # C9：锚谱插值 top-r 匹配，共同 1/d 归一化；默认关闭，w=5 的 30 步 GPU 实验未通过验收。
    token_c9_weight: float = 0.0
    token_c9_r_cap: int = 16
    token_c9_eta: float = 0.125
    token_c9_r99_fraction: float = 0.99
    token_c9_min_anchor_energy: float = 0.01
    token_c9_energy_low: float = 0.01
    token_c9_energy_high: float = 0.03
    token_c9_eps: float = 1e-12
    # C10：可达子空间第 2..r 个弱方向的单侧地板；top1 豁免，默认关闭。
    token_c10_weight: float = 0.0
    token_c10_alpha: float = 0.02
    token_c10_r_cap: int = 16
    token_c10_eps: float = 1e-12
    # C11：指定 frontend block 输出到冻结初始锚的逐 token 余弦，默认关闭。
    token_mid_cos_weight: float = 0.0
    token_mid_cos_block: int = 5
    # C13：被替换位置的 context Z 直接对齐 stopgrad clean target（绕过 predictor）。
    token_direct_ctx_weight: float = 0.0
    # C14： masked context 经现有 decoder 重建被替换原始像素/token，默认关闭。
    token_ctx_recon_weight: float = 0.0
    # DEV §2.2.266：CG-MCE-M 同 caption 嵌套掩码上下文条件 token 软分布蒸馏（opt-in，
    # 默认关闭；关闭时不创建教师拷贝/不新增 state_dict 键/不改变旧损失）。
    # 启用时创建冻结 EMA `txt_from_img_target`/`text_decoder_target`，复用已有
    # `image_target`/`text_target`；目标位置 E⊆学生掩码位置，教师只掩 E（多看到
    # A=M_S\E 同 caption 上下文），在学生/教师词表分布间算软 CE。
    cg_mce_enabled: bool = False
    cg_mce_weight: float = 0.0
    # E 占学生掩码位置的比例 ρ∈(0,1]；1.0 时 M_T=M_S（无上下文富集，初始梯度可为零）。
    cg_mce_target_ratio: float = 0.5
    cg_mce_tau_teacher: float = 1.0
    cg_mce_tau_student: float = 1.0
    # M10 硬锚定混合教师 q_α=(1−α)p_T+α e_y；0 为纯软教师，1 退化为硬 CE。
    cg_mce_hard_anchor: float = 0.0
    # 分块词表 softmax/CE 的行块大小（仅前向临时峰值控制，不改变损失值）。
    cg_mce_chunk_rows: int = 256
    # C15：context Z 与冻结 anchor Z 逐序列去均值后的 replaced 余弦。
    token_center_cos_weight: float = 0.0
    token_center_cos_img_weight: float = 0.0
    # C16：frontend 最终 norm 输出（head 前）的逐序列居中 anchor 余弦，默认关闭。
    token_frontend_center_cos_weight: float = 0.0
    token_frontend_center_cos_img_weight: float = 0.0
    # C78：frontend norm 输出的 C8 式锚能量归一化平方残差，默认关闭。
    # 复用 token_center_anchor_min_energy；与 C16 的尺度不变余弦相互独立。
    token_frontend_center_anchor_weight: float = 0.0
    token_frontend_center_anchor_img_weight: float = 0.0
    # C79：固定低维投影上的掩码二阶统计预测；默认两者关闭。
    stat_pred_weight: float = 0.0
    stat_pred_img_weight: float = 0.0
    stat_pred_rank: int = 8
    stat_pred_hidden_ratio: float = 0.5
    stat_pred_seed: int = 7901
    stat_pred_hidden_dim: int = 0  # 0 => max(64, 2*K)
    # C17：detach anchor 特征基上的白化完整残差；默认关闭。
    token_c17_weight: float = 0.0
    token_c17_img_weight: float = 0.0
    token_c17_rho: float = 0.01
    token_c17_r_cap: int = 16
    token_c17_eps: float = 1e-12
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
    cross_pred_target_weights: str = ""       # 可选 JSON: {"image":1,"text":1,...}; 空=1
    cross_pred_center_weight: float = 0.0  # 序列内中心化辅助预测；默认关闭
    cross_pred_center_eps: float = 1e-6   # 目标残差范数门限，不是健康 std 阈值
    # §2.2.50（DEV）：cross-pred pooled 残差目标。先减 FIFO 历史 target 均值，
    # 再最小化预测/目标残差余弦；默认 0 保持旧行为。FIFO 只跨 step 累积。
    cross_pred_pool_residual_weight: float = 0.0
    cross_pred_pool_queue: int = 256
    cross_pred_pool_min_rows: int = 2
    cross_pred_pool_eps: float = 1e-6
    # C92/DEV：occurrence/chain phrase->masked-region JEPA；默认关闭。
    region_jepa_weight: float = 0.0
    region_jepa_max_groups: int = 8
    # C253/DEV：同图 phrase–region margin（math/dev.md §2.2.54）；默认关闭。
    region_phrase_margin_weight: float = 0.0
    region_phrase_margin: float = 0.1
    region_phrase_margin_max_groups: int = 8
    # ASV-D/DEV §2.2.55：最小每样本 masked-view 验证器。默认 0；负例使用
    # detach 的已有 txt_ctx，不是内容保持的语义硬负例，不证明语义 grounding。
    asv_verifier_weight: float = 0.0
    asv_verifier_margin: float = 0.1
    asv_verifier_eps: float = 1e-6
    cross_mask_ratio_start: float = 0.2  # ρ_mask(t) 起始掩码比
    cross_mask_ratio_end: float = 0.8    # ρ_mask(t) 终点掩码比

    # —— 渐进锚定课程 PAC（§3.4 式 21）：锚模态先定 Z，其余向锚对齐 ——
    pac_enabled: bool = True         # 启用 PAC（默认开启；`--pac 0` 可关闭，退回普通参数分组）
    anchor_modality: str = "image"   # 锚模态：image / text
    pac_anchor_p0: float = 1.0       # 锚概率初值
    pac_anchor_pinf: float = 0.5     # 锚概率终值（1/K，K=2）
    pac_tau: float = 0.1             # sigmoid 温度（归一化步数后）
    pac_t0: float = 0.2              # 锚概率开始下降的归一化时刻
    pac_new_lr_scale: float = 3.0    # 新模态 lr 倍数（锚低 lr、新高 lr）
    pac_z_lr_scale: float = 0.1      # S2 起 Z/共享层 lr 缩放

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

    # —— 动作条件转移（DEV §2.2.123 / G1）：动力学定帧参考 F(z,a)，默认关闭 ——
    dynamics_gauge_enable: bool = False
    dynamics_gauge_kind: str = "linear"   # linear（z+(A-I)z+Ba）/ mlp（z+net([z,a_enc])）
    dynamics_gauge_action_dim: int = 0    # enable 时必须 > 0
    dynamics_gauge_hidden: int = 0        # mlp 隐层；0 => 4*dim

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
    # C161：图像输出空间的可选随机 patch flow；默认0=不创建分支、不改变旧 ImageDecoder。
    image_flow_weight: float = 0.0
    image_flow_sample_steps: int = 8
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
    score_anchor_start: float = 0.0    # score_anchor 激活起点（归一化步数），与课程阶段解耦；
                                       # 默认 0.0=全程开启（实测无 ρ 下最优；原与 curriculum_s1_end 耦合）

    # —— 平稳性门控的多阶段课程（§3.4.2：上游 ε-平稳是下游适定的必要条件）——
    # 阶段偏序 S1 写/建 Z → S2 过渡 → S3 推理/Ψ 改端 → S4 生成/Flow，
    # 由 Curriculum.lean 定理 5（stage_chain_well_posedness）给出必要性排序。
    # 注：S2 原为「压/ρ」阶段，压缩子系统已移除（math.md §2.6），score_anchor 激活
    # 已解耦到 score_anchor_start（默认 0.0），故 S2 当前无独立训练内容，仅为向后兼容标签。
    # 全部带默认值，tiny/CPU 冒烟可直接跑；curriculum_enabled=False 时旁路，等价旧行为。
    curriculum_enabled: bool = True        # 总开关；False ⇒ 所有门控旁路（向后兼容）
    curriculum_s1_end: float = 0.45        # S1→S2 边界（归一化步数）：S1 只写/建 Z
    curriculum_s3_start: float = 0.55      # S3 起始（归一化步数）：Ψ 改端 L_consist/L_gen 从 0 拉起
    flow_in_pretrain: bool = False         # 主预训是否计算 flow 损失；False ⇒ Flow 仅在冻结 E 的 train_flow_stage
    curriculum_psi_read_scale: float = 0.3 # S1/S2 期间 Ψ 读端「薄接口」（readout/stop）权重缩放（学拟合 Z 的头，先薄接入）
    curriculum_psi_reg_scale: float = 1.0  # S1/S2 期间 Ψ 纯正则（var/h_var/h_cov）权重缩放：固定阈值、目标不漂移、无需薄接入，给全权重
    curriculum_psi_change_scale: float = 1.0  # S3 起 Ψ 改端（consist/gen）权重缩放（Z_tgt 已 ε-平稳后拉起）
    curriculum_eps: float = 0.02           # 动态门控 drift_t 平稳阈值 ε（设计断言，见 §3.4.2 的调度边界）：
                                           # drift_t=‖EMA(Z_tgt,t)-EMA(Z_tgt,t-w)‖<ε 判定 Z_tgt 已平稳；由 tiny/CPU 冒烟标定
    curriculum_stationary_window: int = 200  # 动态门控滑窗步数 w（设计断言）：drift_t 比较当前与 w 步前的 EMA 质心
    curriculum_dynamic_gating: bool = True   # S1→S3 指标动态门控总开关；True=用 drift_t/回退上界推进（见 math.md §3.4.2 / Lean CurriculumDynamicGating），
                                           # False=退回固定步数比例 curriculum_s3_start（向后兼容，逐字等价旧行为）
    curriculum_max_s1_frac: float = 0.6      # 动态门控有界回退上界 t_max：S3 最迟在归一化步数 t≥此时强制开启（前进性，设计断言）
    curriculum_use_mbar_delta: bool = False   # 合成门控：是否把 M̄ 方差尺度漂移 Δ=σ_fast−σ_slow 合取进 S3 推进判据（math.md §3.4.2）；
                                           # 默认 False=仅用质心 drift（逐字等价旧路径）；True 时需 drift<ε 且 |Δ|<δ 才推进
                                           # （Lean combined_stricter_than_base 已证合成更严=只延迟、不误推进；Δ≡0 回退等价旧路径）。
    curriculum_mbar_delta_eps: float = 0.1   # 合成门控 Δ 平稳阈值 δ（设计断言，tiny 冒烟标定）：|mean(σ_fast)−mean(σ_slow)|<δ 判定尺度平稳；
                                           # token 空间 Δ 从 M̄ EMA 读出（cumulative_memory.health_diagnostics），与 §2.2.14.11 Adapt-M5 同口径。

    # —— 统一重建–生成课程（DEV §2.2.75；默认关闭，逐字等价旧行为）——
    # 目标可见度阶梯 T0 复读锚 → T1 单向预测 → T2 联觉补全 → T3 联觉生成。
    # 仅调权重：w_cross 按步数先打开，w_gen 需源依赖门通过或到回退上界；
    # 不改变任何损失定义。Lean UnifiedReconGen 已证门控不误推进/必前进（U3）。
    unified_gen_curriculum: bool = False    # 总开关；False ⇒ unified_gen_weights 旁路
    gen_ramp_start: float = 0.55            # 跨模态权重开始上升的归一化步数（T1 打开）
    gen_ramp_end: float = 0.85              # 跨模态权重达 1 的归一化步数；<=start 时直接置 1
    source_gate_max_frac: float = 0.9       # 源依赖门回退上界：t≥此值强制开放生成（前进性，Lean gen_eventually_advances）
                                            # source_gate 须来自固定 dev 子集只读评测，不得反传
    source_gate_value: bool = False         # 只读评测门结果注入（dev/eval_source_gate.py 的 decision.source_gate）；
                                            # 只影响 w_gen 调度，不参与反传，False ⇒ 旧行为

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
                encoder="hybrid", trunk_backbone="hybrid", decoder="hybrid", core_norm_kind="scalar_rms",
                text_head_lowrank_rank=16,
                text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
                embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "1b": dict(image_size=256, patch_size=8, hidden_dim=2048, dim=512, depth=24, heads=16, share_trunk=True,
                encoder="hybrid", trunk_backbone="hybrid", decoder="hybrid", core_norm_kind="scalar_rms",
               text_head_lowrank_rank=16,
               text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "3b": dict(image_size=512, patch_size=8, hidden_dim=3072, dim=768, depth=32, heads=32, share_trunk=True,
               encoder="hybrid", trunk_backbone="hybrid", decoder="hybrid", core_norm_kind="scalar_rms",
               text_head_lowrank_rank=16,
               text_max_len=4096, frontend_depth=10, core_depth=8, core_attn_layers=2, attn_layers=8,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "7b": dict(image_size=512, patch_size=8, hidden_dim=4096, dim=1024, depth=32, heads=32, share_trunk=True,
               encoder="hybrid", trunk_backbone="hybrid", decoder="hybrid", core_norm_kind="scalar_rms",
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
    "trunk_backbone": "hybrid",
    "decoder": "hybrid",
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


def snc_answer_ids_from_spec(spec):
    """解析 ``snc_answer_ids``（逗号分隔 token id）为升序元组。

    与 ``content_word_ids_from_spec`` 同一规范化口径（升序、唯一、正整数），
    只把错误信息里的键名换成 SNC，便于定位预注册配置。
    """
    try:
        return content_word_ids_from_spec(spec)
    except ValueError as exc:
        raise ValueError(str(exc).replace("content_word_head_ids", "snc_answer_ids")) from exc


def content_word_ids_from_spec(spec):
    """解析 ``content_word_head_ids``（逗号分隔 token id）为**升序元组**。

    DEV §2.2.130 / C525：类别集与顺序是训练的固定契约（U 的行序、日志与远程
    ``CW_IDS`` 文件必须一致），因此升序是唯一规范化口径；重复 id 会静默合并两类，
    直接报错而不是去重。非整数或非正数同样报错。
    """
    ids = []
    for item in str(spec or "").replace("\n", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = int(item)
        except ValueError as exc:
            raise ValueError(f"content_word_head_ids 含非整数项: {item!r}") from exc
        if value <= 0:
            raise ValueError(f"content_word_head_ids 只能含正整数 id: {value}")
        ids.append(value)
    if len(set(ids)) != len(ids):
        raise ValueError("content_word_head_ids 不能有重复 id")
    return tuple(sorted(ids))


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
    _icb_obj = str(getattr(cfg, "icb_objective", "ce") or "ce")
    if _icb_obj not in ("ce", "hinge2"):
        raise ValueError("icb_objective 仅支持 ce / hinge2")
    if _icb_obj == "hinge2":
        _hm = float(getattr(cfg, "icb_hinge_margin", 0.5))
        if not math.isfinite(_hm) or _hm <= 0.0:
            raise ValueError("icb_hinge_margin 必须为有限正数")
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
    if str(getattr(cfg, "frontend_z_bypass_init", "") or "") and (
            not bool(getattr(cfg, "frontend_z_bypass", False)) or _zbs != "tower"):
        raise ValueError(
            "frontend_z_bypass_init 只在 frontend_z_bypass=1 且 source=tower 时允许")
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
    _af = str(getattr(cfg, "adaptive_frame", "off") or "off").lower()
    if _af not in ("off", "center", "ridge", "cca", "learnable", "dual"):
        raise ValueError("adaptive_frame 只支持 off|center|ridge|cca|learnable|dual")
    _af_k = int(getattr(cfg, "adaptive_frame_k", 0) or 0)
    if _af == "off" and bool(getattr(cfg, "adaptive_frame_sync_readout", False)):
        raise ValueError("adaptive_frame_sync_readout=1 需要 adaptive_frame!=off")
    if _af != "off":
        if _af_k == 0:
            _af_k = _ppr if _ppr > 0 else min(96, int(cfg.dim))
        if not 0 < _af_k <= int(cfg.dim):
            raise ValueError("adaptive_frame_k 必须在 (0,dim] 内")
        if bool(getattr(cfg, "freeze_protected_head", False)):
            raise ValueError("adaptive_frame 与 freeze_protected_head 互斥")
        if bool(getattr(cfg, "subspace_protected_head", False)):
            raise ValueError("adaptive_frame 与 subspace_protected_head 互斥")
        if bool(getattr(cfg, "adaptive_frame_sync_readout", False)):
            # 真正的 head 类型检查在模型构造时执行；这里只拒绝明确不兼容的极坐标回拉。
            if bool(getattr(cfg, "text_head_polar_retract", False)):
                raise ValueError(
                    "adaptive_frame_sync_readout 与 text_head_polar_retract 不能同时使用")
        # adaptive_frame_k>0 本身就指定了 U 的秩；pooled_protect_rank 只用于
        # 旧 npz 路径或省略 k 时的默认值，不再强制要求离线 basis。
        if _af_k <= 0:
            raise ValueError("adaptive_frame 需要有效的 adaptive_frame_k")
        if bool(getattr(cfg, "image_gauge_fix", False)):
            raise ValueError("adaptive_frame 与 image_gauge_fix 不能同时开启")
        if bool(getattr(cfg, "frontend_z_bypass", False)):
            raise ValueError("adaptive_frame 与 frontend_z_bypass 不能同时开启")
    for _af_name in ("adaptive_frame_momentum", "adaptive_frame_lam",
                     "adaptive_frame_decay", "adaptive_frame_tau",
                     "adaptive_frame_var_weight", "adaptive_frame_dual_eps",
                     "adaptive_frame_dual_eta", "adaptive_frame_dual_lambda0",
                     "adaptive_frame_dual_lambda_max"):
        _v = float(getattr(cfg, _af_name, 0.0) or 0.0)
        if not math.isfinite(_v) or _v < 0.0:
            raise ValueError(f"{_af_name} 必须为有限非负数")
    if float(getattr(cfg, "adaptive_frame_decay", 1.0)) > 1.0:
        raise ValueError("adaptive_frame_decay 必须 <=1")
    if float(getattr(cfg, "adaptive_frame_momentum", 0.0)) > 1.0:
        raise ValueError("adaptive_frame_momentum 必须 <=1")
    if int(getattr(cfg, "adaptive_frame_min_rows", 64)) < 2:
        raise ValueError("adaptive_frame_min_rows 必须 >=2")
    if int(getattr(cfg, "adaptive_frame_refresh", 25)) < 1:
        raise ValueError("adaptive_frame_refresh 必须 >=1")
    if float(getattr(cfg, "adaptive_frame_dual_lambda0", 0.0)) > float(
            getattr(cfg, "adaptive_frame_dual_lambda_max", 0.0)):
        raise ValueError("adaptive_frame_dual_lambda0 不能大于 lambda_max")
    if _ppr > 0 and bool(getattr(cfg, "image_gauge_fix", False)):
        raise ValueError(
            "pooled_protect_rank 与 image_gauge_fix 不能同时开启（保护维会被换基混掉）")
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
    # DEV §2.2.119.4 语义锥：中心化复用 native_pool_residual 的 M̄ 均值。
    _cone_w = float(getattr(cfg, "semantic_cone_weight", 0.0) or 0.0)
    if not math.isfinite(_cone_w) or _cone_w < 0.0:
        raise ValueError("semantic_cone_weight 必须是非负有限数")
    if _cone_w > 0.0:
        _tau = float(getattr(cfg, "semantic_cone_tau", 0.5))
        if not math.isfinite(_tau) or not 0.0 < _tau <= 1.0:
            raise ValueError("semantic_cone_tau 必须在 (0,1] 内")
        _cone_tw = float(getattr(cfg, "semantic_cone_text_weight", 0.0) or 0.0)
        if not math.isfinite(_cone_tw) or _cone_tw < 0.0:
            raise ValueError("semantic_cone_text_weight 必须是非负有限数")
        _cone_eps = float(getattr(cfg, "semantic_cone_eps", 1e-6))
        if not math.isfinite(_cone_eps) or _cone_eps <= 0.0:
            raise ValueError("semantic_cone_eps 必须为正有限数")
        _alpha = float(getattr(cfg, "semantic_cone_mean_alpha", 0.1))
        if not 0.0 < _alpha <= 1.0:
            raise ValueError("semantic_cone_mean_alpha 必须在 (0,1]")
        if bool(getattr(cfg, "semantic_cone_anchor_project", False)):
            if not str(getattr(cfg, "shared_concept_anchor_ckpt", "") or ""):
                raise ValueError(
                    "semantic_cone_anchor_project 需要 shared_concept_anchor_ckpt"
                    "（冻结锚行空间）")
            if float(getattr(cfg, "shared_concept_weight", 0.0) or 0.0) <= 0.0:
                raise ValueError(
                    "semantic_cone_anchor_project 需要 shared_concept_weight>0"
                    "（创建冻结锚读出头）")
        # DEV (10p) 图像侧 gauge fix：必须给配对帧来源，ramp 非负。
        if bool(getattr(cfg, "image_gauge_fix", False)):
            if not str(getattr(cfg, "image_gauge_fix_init_frame", "") or ""):
                raise ValueError(
                    "image_gauge_fix 需要 image_gauge_fix_init_frame（配对 npz）")
            if int(getattr(cfg, "image_gauge_fix_ramp_steps", 20) or 0) < 0:
                raise ValueError("image_gauge_fix_ramp_steps 必须非负")
            if int(getattr(cfg, "image_gauge_fix_track_every", 0) or 0) < 0:
                raise ValueError("image_gauge_fix_track_every 必须非负")
            if int(getattr(cfg, "image_gauge_fix_track_rows", 256) or 0) < 2:
                raise ValueError("image_gauge_fix_track_rows 必须 >=2")
    # DEV §2.2.119.4(9c) WPA：只要求非负有限；τ 是余弦温度的倒数口径，必须 >0。
    _wp_i = float(getattr(cfg, "word_proto_weight_img", 0.0) or 0.0)
    _wp_t = float(getattr(cfg, "word_proto_weight_text", 0.0) or 0.0)
    for _name, _v in (("word_proto_weight_img", _wp_i),
                      ("word_proto_weight_text", _wp_t)):
        if not math.isfinite(_v) or _v < 0.0:
            raise ValueError(f"{_name} 必须是非负有限数")
    if _wp_i > 0.0 or _wp_t > 0.0:
        _wp_tau = float(getattr(cfg, "word_proto_tau", 0.1))
        if not math.isfinite(_wp_tau) or _wp_tau <= 0.0:
            raise ValueError("word_proto_tau 必须为正有限数")
        _wp_m = float(getattr(cfg, "word_proto_momentum", 0.99))
        if not math.isfinite(_wp_m) or not 0.0 <= _wp_m < 1.0:
            raise ValueError("word_proto_momentum 必须在 [0,1) 内")
        _wp_mc = float(getattr(cfg, "word_proto_min_count", 1.0))
        if not math.isfinite(_wp_mc) or _wp_mc < 0.0:
            raise ValueError("word_proto_min_count 必须是非负有限数")
        _wp_ho = tuple(int(v) for v in (getattr(cfg, "word_proto_holdout", ()) or ()))
        if any(v < 0 for v in _wp_ho):
            raise ValueError("word_proto_holdout 只能是非负词表下标")
        if len(set(_wp_ho)) != len(_wp_ho):
            raise ValueError("word_proto_holdout 不能重复")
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
    # DEV §2.2.95 / C344：加性源词读出项
    _swr_w = float(getattr(cfg, "source_word_readout_weight", 0.0) or 0.0)
    if not math.isfinite(_swr_w) or _swr_w < 0.0:
        raise ValueError("source_word_readout_weight 必须是非负有限数")
    if _swr_w > 0.0:
        if float(getattr(cfg, "source_word_readout_tau", 1.0)) <= 0.0:
            raise ValueError("source_word_readout_tau 必须为正")
        if int(getattr(cfg, "source_word_readout_chunk", 64)) <= 0:
            raise ValueError("source_word_readout_chunk 必须为正")
    # DEV §2.2.101 / C351：配对记忆读出头
    if bool(getattr(cfg, "word_readout_bank", False)):
        if int(getattr(cfg, "word_readout_bank_capacity", 1024)) < 1:
            raise ValueError("word_readout_bank_capacity 必须 >=1")
        if int(getattr(cfg, "word_readout_bank_refit_every", 25)) < 1:
            raise ValueError("word_readout_bank_refit_every 必须 >=1")
        if not tuple(getattr(cfg, "shared_concept_lexicon_ids", ()) or ()):
            raise ValueError("word_readout_bank 需要 shared_concept_lexicon_ids")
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
            (not any(bool(getattr(cfg, _name, False)) for _name in
                     ("good_view_enabled", "good_view_data", "good_view_target")),
             "cross_text_gen_point=predictor 暂不支持 good_view"),
            (float(getattr(cfg, "cross_cf_weight", 0.0) or 0.0) == 0.0,
             "cross_text_gen_point=predictor 不与 cross_cf_weight>0 混用"),
            (float(getattr(cfg, "cross_target_logit_weight", 0.0) or 0.0) == 0.0,
             "cross_text_gen_point=predictor 不与 cross_target_logit_weight>0 混用"),
            (float(getattr(cfg, "cross_ms_weight", 0.0) or 0.0) == 0.0,
             "cross_text_gen_point=predictor 不与 cross_ms_weight>0 混用"),
            (float(getattr(cfg, "cross_zero_util_weight", 0.0) or 0.0) == 0.0,
             "cross_text_gen_point=predictor 不与 cross_zero_util_weight>0 混用"),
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
    _cp_target_weights = str(getattr(cfg, "cross_pred_target_weights", "") or "").strip()
    if _cp_target_weights:
        import json
        try:
            _cpw = json.loads(_cp_target_weights)
        except json.JSONDecodeError as exc:
            raise ValueError("cross_pred_target_weights 必须是 JSON 对象") from exc
        if not isinstance(_cpw, dict) or not _cpw:
            raise ValueError("cross_pred_target_weights 必须是非空 JSON 对象")
        for _mod, _w in _cpw.items():
            if not isinstance(_mod, str) or not _mod:
                raise ValueError("cross_pred_target_weights 的键必须是非空字符串")
            if isinstance(_w, bool) or not isinstance(_w, (int, float)):
                raise ValueError("cross_pred_target_weights 的值必须是数字")
            if not math.isfinite(float(_w)) or float(_w) < 0.0:
                raise ValueError("cross_pred_target_weights 必须为有限非负数")
    if (getattr(cfg, "cross_pred_normalization", "legacy") == "legacy"
            and getattr(cfg, "cross_pred_missing", "legacy_target_only") != "legacy_target_only"):
        raise ValueError("legacy 归一化不读取 cross_pred_missing；请勿显式混用")
    _cpr_w = float(getattr(cfg, "cross_pred_pool_residual_weight", 0.0) or 0.0)
    if not math.isfinite(_cpr_w) or _cpr_w < 0.0:
        raise ValueError("cross_pred_pool_residual_weight 必须为有限非负数")
    if _cpr_w > 0.0:
        if not bool(getattr(cfg, "cross_mask", True)):
            raise ValueError("cross_pred_pool_residual_weight>0 需要 cross_mask=True")
        _cpr_q = int(getattr(cfg, "cross_pred_pool_queue", 256))
        if _cpr_q < 2:
            raise ValueError("cross_pred_pool_queue 必须 >=2")
        _cpr_min = int(getattr(cfg, "cross_pred_pool_min_rows", 2))
        if _cpr_min < 2 or _cpr_min > _cpr_q:
            raise ValueError("cross_pred_pool_min_rows 必须位于 [2,queue]")
        _cpr_eps = float(getattr(cfg, "cross_pred_pool_eps", 1e-6))
        if not math.isfinite(_cpr_eps) or _cpr_eps <= 0.0:
            raise ValueError("cross_pred_pool_eps 必须为正有限数")
    if getattr(cfg, "spectral_reg", "gauss") not in (
            "none", "gauss", "bures", "lower", "logdet", "logsq"):
        raise ValueError("spectral_reg 只支持 none|gauss|bures|lower|logdet|logsq")
    spectral_eps = float(getattr(cfg, "spectral_eps", 1e-6))
    if not math.isfinite(spectral_eps) or spectral_eps <= 0.0:
        raise ValueError("spectral_eps 必须为有限正数")
    _sp_enabled = any(float(getattr(cfg, name, 0.0) or 0.0) > 0.0
                      for name in ("stat_pred_weight", "stat_pred_img_weight"))
    for name in ("stat_pred_weight", "stat_pred_img_weight"):
        if float(getattr(cfg, name, 0.0) or 0.0) < 0.0:
            raise ValueError(f"{name} 必须非负")
    if _sp_enabled:
        stat_rank = int(getattr(cfg, "stat_pred_rank", 8))
        if not 1 <= stat_rank <= int(cfg.dim):
            raise ValueError("启用 C79 时 stat_pred_rank 必须位于 [1,dim]")
    if not 0.0 <= float(getattr(cfg, "stat_pred_hidden_ratio", 0.5)) < 1.0:
        raise ValueError("stat_pred_hidden_ratio 必须位于 [0,1)")
    if int(getattr(cfg, "stat_pred_hidden_dim", 0)) < 0:
        raise ValueError("stat_pred_hidden_dim 必须非负（0=自动）")
    for mod, freeze_name in (("txt", "freeze_frontend_txt"), ("img", "freeze_frontend_img")):
        if getattr(cfg, f"train_native_connector_{mod}", False) and not getattr(cfg, freeze_name, False):
            raise ValueError(f"train_native_connector_{mod}=1 要求 {freeze_name}=1")
    if (getattr(cfg, "native_pool_text_last_nomask", False)
            and float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0) <= 0.0):
        raise ValueError("native_pool_text_last_nomask=1 要求 native_pool_distill_weight>0")
    _np_kind = str(getattr(cfg, "native_pool_adapter_kind", "learned"))
    if _np_kind not in ("learned", "closed_form"):
        raise ValueError("native_pool_adapter_kind 只支持 learned|closed_form")
    _np_center = int(getattr(cfg, "native_pool_adapter_center", 0) or 0)
    if _np_center not in (0, 1):
        raise ValueError("native_pool_adapter_center 只支持 0|1")
    if _np_center and _np_kind != "closed_form":
        raise ValueError(
            "native_pool_adapter_center=1 需要 native_pool_adapter_kind=closed_form")
    for _field in ("encoder", "decoder"):
        if str(getattr(cfg, _field, "transformer")) not in (
                "transformer", "mamba", "hybrid"):
            raise ValueError(f"{_field} 只支持 transformer|mamba|hybrid")
    _tb = str(getattr(cfg, "trunk_backbone", "") or "")
    if _tb not in ("", "transformer", "mamba", "hybrid"):
        raise ValueError("trunk_backbone 只支持 空|transformer|mamba|hybrid")
    if str(getattr(cfg, "core_norm_kind", "layernorm")) not in (
            "layernorm", "scalar_rms"):
        raise ValueError("core_norm_kind 只支持 layernorm|scalar_rms")
    if int(getattr(cfg, "core_ema_blocks", 0) or 0) < 0:
        raise ValueError("core_ema_blocks 必须非负")
    if int(getattr(cfg, "lr_warmup_steps", 0) or 0) < 0:
        raise ValueError("lr_warmup_steps 必须非负")
    _lr_min = float(getattr(cfg, "lr_min_ratio", 0.1))
    if not 0.0 <= _lr_min <= 1.0:
        raise ValueError("lr_min_ratio 必须在 [0,1] 内")
    _gp = str(getattr(cfg, "image_gauge_fix_position", "post_core") or "post_core")
    if _gp not in ("pre_core", "post_core"):
        raise ValueError("image_gauge_fix_position 只支持 pre_core|post_core")
    if _np_kind == "closed_form":
        _np_active = max(float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0),
                         float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0))
        if _np_active <= 0.0:
            raise ValueError(
                "native_pool_adapter_kind=closed_form 要求 native_pool_distill_weight"
                " 或 native_pool_residual_weight >0（否则适配器不会创建）")
        if float(getattr(cfg, "native_token_distill_weight", 0.0) or 0.0) > 0.0:
            raise ValueError(
                "closed_form 适配器只在 pooled 行上拟合，"
                "native_token_distill_weight>0 会把它套到 token 行（禁止）")
        if not 0.0 <= float(getattr(cfg, "native_pool_adapter_ridge", 1e-3)):
            raise ValueError("native_pool_adapter_ridge 必须非负")
        _np_warm = int(getattr(cfg, "native_pool_adapter_warmup", 512))
        _np_cap = int(getattr(cfg, "native_pool_adapter_capacity", 1024))
        if _np_warm < 1 or _np_cap < _np_warm:
            raise ValueError("native_pool_adapter_warmup 必须 >=1 且不超过 capacity")
        if int(getattr(cfg, "native_pool_adapter_refit", 0)) < 0:
            raise ValueError("native_pool_adapter_refit 必须非负")
    _ssd_w = float(getattr(cfg, "shared_subspace_distill_weight", 0.0) or 0.0)
    if _ssd_w > 0.0:
        if int(getattr(cfg, "shared_subspace_distill_k", 16)) < 1:
            raise ValueError("shared_subspace_distill_k 必须 >=1")
        _ssd_warm = int(getattr(cfg, "shared_subspace_distill_warmup_rows", 320))
        _ssd_cap = int(getattr(cfg, "shared_subspace_distill_fifo", 512))
        if _ssd_warm < 1 or _ssd_cap < _ssd_warm:
            raise ValueError(
                "shared_subspace_distill_warmup_rows 必须 >=1 且不超过 fifo")
        if int(getattr(cfg, "shared_subspace_distill_refit_rows", 128)) < 0:
            raise ValueError("shared_subspace_distill_refit_rows 必须非负")
        if float(getattr(cfg, "shared_subspace_distill_cca_ridge", 10.0)) < 0.0:
            raise ValueError("shared_subspace_distill_cca_ridge 必须非负")
        if float(getattr(cfg, "shared_subspace_distill_adapter_ridge", 1e-2)) < 0.0:
            raise ValueError("shared_subspace_distill_adapter_ridge 必须非负")
        if str(getattr(cfg, "shared_subspace_distill_side", "text")) not in (
                "text", "image"):
            raise ValueError("shared_subspace_distill_side 只支持 text|image")
        if str(getattr(cfg, "shared_subspace_distill_target", "average")) not in (
                "paired", "average"):
            raise ValueError("shared_subspace_distill_target 只支持 paired|average")
    elif str(getattr(cfg, "shared_subspace_distill_init", "") or ""):
        raise ValueError("shared_subspace_distill_init 要求 shared_subspace_distill_weight>0")
    reader = str(getattr(cfg, "cross_txt_reader", "attention"))
    if reader not in ("attention", "relation_field", "linear"):
        raise ValueError("cross_txt_reader 只支持 attention|relation_field|linear")
    _attn_topk = int(getattr(cfg, "cross_txt_attn_topk", 0) or 0)
    _attn_temp = float(getattr(cfg, "cross_txt_attn_temp", 1.0))
    if _attn_topk < 0:
        raise ValueError("cross_txt_attn_topk 必须 >=0")
    if not math.isfinite(_attn_temp) or _attn_temp <= 0.0:
        raise ValueError("cross_txt_attn_temp 必须为正有限数")
    _extra_slots = int(getattr(cfg, "cross_txt_extra_slots", 0) or 0)
    if _extra_slots < 0:
        raise ValueError("cross_txt_extra_slots 必须 >=0")
    if int(getattr(cfg, "cross_txt_slot_rank", 8)) <= 0:
        raise ValueError("cross_txt_slot_rank 必须 >0")
    if not math.isfinite(float(getattr(cfg, "cross_txt_slot_gamma", 0.1))):
        raise ValueError("cross_txt_slot_gamma 必须有限")
    if bool(getattr(cfg, "cross_txt_slot_specific", False)) and _extra_slots <= 0:
        raise ValueError("cross_txt_slot_specific 需要 cross_txt_extra_slots>0")
    if _extra_slots > 0:
        # 第一版 slots 只接主 cross CE；任何仍然直接调用 txt_from_img 的可选
        # 分支都会与 slots 的 forward 接口冲突，先显式拒绝而不是运行时静默。
        if str(getattr(cfg, "cross_text_source_access", "off")) != "off":
            raise ValueError("cross_txt_extra_slots 目前要求 cross_text_source_access=off")
        if str(getattr(cfg, "cross_text_gen_point", "reader")) != "reader":
            raise ValueError("cross_txt_extra_slots 目前要求 cross_text_gen_point=reader")
        for _name in ("source_swap_margin_weight", "cross_ms_weight", "cross_cf_weight",
                      "cross_target_logit_weight", "cross_zero_util_weight",
                      "hard_pair_token_weight", "minimal_pair_weight"):
            if float(getattr(cfg, _name, 0.0) or 0.0) > 0.0:
                raise ValueError(
                    f"cross_txt_extra_slots 目前不支持 {_name}>0（仍调用 txt_from_img）")
    if (_attn_topk > 0 or _attn_temp != 1.0
            or bool(getattr(cfg, "cross_txt_attn_temp_learnable", False))
            or _extra_slots > 0) and reader != "attention":
        raise ValueError("cross_txt_attn_topk/temp/extra_slots 只支持 cross_txt_reader=attention")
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
    _qres = float(getattr(cfg, "cross_txt_query_residual_scale", 1.0))
    if not math.isfinite(_qres) or not 0.0 <= _qres <= 1.0:
        raise ValueError("cross_txt_query_residual_scale 必须在 [0,1] 内的有限数")
    _bypass = str(getattr(cfg, "cross_txt_bypass", "none"))
    if _bypass not in ("none", "scalar", "diag", "lowrank"):
        raise ValueError("cross_txt_bypass 只支持 none|scalar|diag|lowrank")
    if _bypass != "none":
        if reader != "attention":
            raise ValueError("cross_txt_bypass 目前只支持 cross_txt_reader=attention")
        _bscale = float(getattr(cfg, "cross_txt_bypass_scale", 0.0))
        if not math.isfinite(_bscale):
            raise ValueError("cross_txt_bypass_scale 必须是有限数")
        if _bypass == "lowrank" and int(getattr(cfg, "cross_txt_bypass_rank", 8)) < 1:
            raise ValueError("cross_txt_bypass_rank 必须 >=1")
    _ssm_w = float(getattr(cfg, "source_swap_margin_weight", 0.0) or 0.0)
    if not math.isfinite(_ssm_w) or _ssm_w < 0.0:
        raise ValueError("source_swap_margin_weight 必须为有限非负数")
    _ssm_m = float(getattr(cfg, "source_swap_margin_m", 0.2))
    if not math.isfinite(_ssm_m) or _ssm_m < 0.0:
        raise ValueError("source_swap_margin_m 必须为有限非负数")
    if int(getattr(cfg, "source_swap_margin_capacity", 64)) < 1:
        raise ValueError("source_swap_margin_capacity 必须 >=1")
    if _ssm_w > 0.0 and getattr(cfg, "cross_pred_query_mode", "legacy") != "legacy":
        raise ValueError(
            "source_swap_margin 首版只支持 cross_pred_query_mode=legacy")
    _icb_w = float(getattr(cfg, "icb_weight", 0.0) or 0.0)
    if not math.isfinite(_icb_w) or _icb_w < 0.0:
        raise ValueError("icb_weight 必须为有限非负数")
    _icb_tau = float(getattr(cfg, "icb_tau", 0.07))
    if not math.isfinite(_icb_tau) or _icb_tau <= 0.0:
        raise ValueError("icb_tau 必须为有限正数")
    _icb_eps = float(getattr(cfg, "icb_eps", 1e-6))
    if not math.isfinite(_icb_eps) or _icb_eps <= 0.0:
        raise ValueError("icb_eps 必须为有限正数")
    if int(getattr(cfg, "icb_bank_capacity", 64) or 0) < 3:
        raise ValueError("icb_bank_capacity 必须 >=3")
    if _icb_w > 0.0 and (
            str(getattr(cfg, "head_frame_init", "") or "")
            or int(getattr(cfg, "pooled_protect_rank", 0) or 0) > 0
            or bool(getattr(cfg, "freeze_protected_head", False))
            or bool(getattr(cfg, "subspace_protected_head", False))
            or str(getattr(cfg, "adaptive_frame", "off") or "off").lower() != "off"
            or bool(getattr(cfg, "require_head_frame_init", False))):
        raise ValueError(
            "icb_weight>0 要求关闭坐标保护（head_frame_init='', pooled_protect_rank=0, "
            "freeze/subspace_protected_head=False, adaptive_frame=off, "
            "require_head_frame_init=False）")
    if not math.isfinite(float(getattr(cfg, "image_flow_weight", 0.0))):
        raise ValueError("image_flow_weight 必须为有限数")
    if int(getattr(cfg, "image_flow_sample_steps", 8)) <= 0:
        raise ValueError("image_flow_sample_steps 必须为正数")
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
    sa_w = float(getattr(cfg, "sample_anticollapse_weight", 0.0) or 0.0)
    sw_w = float(getattr(cfg, "sample_window_weight", 0.0) or 0.0)
    sca_w = float(getattr(cfg, "sample_contrast_anti_weight", 0.0) or 0.0)
    sc_center = bool(getattr(cfg, "sample_contrast_center", False))
    _pc_source = str(getattr(cfg, "paired_contrast_source", "final"))
    if _pc_source not in ("final", "head"):
        raise ValueError("paired_contrast_source 只支持 final|head")
    if (float(getattr(cfg, "paired_contrast_weight", 0.0) or 0.0) <= 0.0
            and _pc_source != "final"):
        raise ValueError("paired_contrast_source=head 需要 paired_contrast_weight>0")
    if not math.isfinite(sc_w) or sc_w < 0.0:
        raise ValueError("sample_contrast_weight 必须为有限非负数")
    if not math.isfinite(sa_w) or sa_w < 0.0:
        raise ValueError("sample_anticollapse_weight 必须为有限非负数")
    if not math.isfinite(sw_w) or sw_w < 0.0:
        raise ValueError("sample_window_weight 必须为有限非负数")
    if not math.isfinite(sca_w) or sca_w < 0.0:
        raise ValueError("sample_contrast_anti_weight 必须为有限非负数")
    _key_source = str(getattr(cfg, "sample_contrast_key_source", "online"))
    if (sc_center or sca_w > 0.0):
        if sc_w <= 0.0:
            raise ValueError("sample_contrast_center/anti 需要 sample_contrast_weight>0")
        if _key_source != "target" and sca_w > 0.0:
            raise ValueError(
                "sample_contrast_anti_weight 当前只支持 sample_contrast_key_source=target；"
                "online 内容队列的反塌缩请用 sample_anticollapse_weight")
        if sca_w > 0.0:
            _ag = float(getattr(cfg, "sample_contrast_anti_gamma", 1.0))
            _ac = float(getattr(cfg, "sample_contrast_anti_cov_weight", 0.0))
            _am = int(getattr(cfg, "sample_contrast_anti_min_count", 32))
            _ae = float(getattr(cfg, "sample_contrast_anti_eps", 1e-6))
            if not math.isfinite(_ag) or _ag <= 0.0:
                raise ValueError("sample_contrast_anti_gamma 必须为正有限数")
            if not math.isfinite(_ac) or _ac < 0.0:
                raise ValueError("sample_contrast_anti_cov_weight 必须为有限非负数")
            if _am < 2:
                raise ValueError("sample_contrast_anti_min_count 必须 >=2")
            if not math.isfinite(_ae) or _ae < 0.0:
                raise ValueError("sample_contrast_anti_eps 必须为有限非负数")
    if sc_w > 0.0 or sa_w > 0.0:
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
        if bool(getattr(cfg, "sample_contrast_freeze_head", False)):
            # §2.2.119.7：冻结（否则 W'=W·R⁻¹ 吸收）与满秩（否则 ker 方向无约束）
            # 是必要条件；κ=1 允许，等价于 identity 头/普通配对余弦（M2 对照）。
            if sc_w <= 0.0:
                raise ValueError(
                    "sample_contrast_freeze_head 需要 sample_contrast_weight>0")
            if not bool(getattr(cfg, "sample_contrast_shared", False)):
                raise ValueError(
                    "sample_contrast_freeze_head 需要 sample_contrast_shared=True")
            if _head_kind != "linear":
                raise ValueError(
                    "sample_contrast_freeze_head 需要 sample_contrast_head_kind=linear")
            if int(getattr(cfg, "sample_contrast_proj_dim", 128)) > int(cfg.dim):
                raise ValueError(
                    "sample_contrast_freeze_head 需要 proj_dim<=dim"
                    "（r<d 为子空间限制读出，r=d 为全空间度量读出）")
            _cond = float(getattr(cfg, "sample_contrast_head_condition", 10.0))
            if not math.isfinite(_cond) or _cond < 1.0:
                raise ValueError(
                    "sample_contrast_head_condition 必须 >=1（λmax/λmin；"
                    "κ=1 即正交端/M2 对照）")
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
        if sc_w > 0.0:
            min_q = int(getattr(cfg, "sample_contrast_min_queue", 32))
            if min_q < 2 or min_q > qsize:
                raise ValueError("sample_contrast_min_queue 必须位于 [2,queue_size]")
    ss_w = float(getattr(cfg, "sample_pool_slot_weight", 0.0) or 0.0)
    if not math.isfinite(ss_w) or ss_w < 0.0:
        raise ValueError("sample_pool_slot_weight 必须为有限非负数")
    if ss_w > 0.0:
        _pool_kind = str(getattr(cfg, "sample_pool_kind", "crossattn"))
        if _pool_kind != "crossattn":
            raise ValueError("sample_pool_slot_weight>0 需要 sample_pool_kind=crossattn")
        _sq = int(getattr(cfg, "sample_pool_slot_queue", 256))
        _smq = int(getattr(cfg, "sample_pool_slot_min_queue", 32))
        if _sq < 2 or _smq < 2 or _smq > _sq:
            raise ValueError("sample_pool_slot_queue/min_queue 必须满足 2<=min<=queue")
        _st = float(getattr(cfg, "sample_pool_slot_temperature", 0.07))
        if not math.isfinite(_st) or _st <= 0.0:
            raise ValueError("sample_pool_slot_temperature 必须为正有限数")
        _sv = float(getattr(cfg, "sample_pool_slot_var_weight", 0.0))
        if not math.isfinite(_sv) or _sv < 0.0:
            raise ValueError("sample_pool_slot_var_weight 必须为有限非负数")
    if sa_w > 0.0 or sw_w > 0.0:
        gamma = float(getattr(cfg, "sample_anticollapse_var_gamma", 1.0))
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("sample_anticollapse_var_gamma 必须为正有限数")
        cov_w = float(getattr(cfg, "sample_anticollapse_cov_weight", 1.0))
        if not math.isfinite(cov_w) or cov_w < 0.0:
            raise ValueError("sample_anticollapse_cov_weight 必须为有限非负数")
        eps = float(getattr(cfg, "sample_anticollapse_eps", 1e-6))
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError("sample_anticollapse_eps 必须为有限非负数")
        if sa_w > 0.0:
            min_n = int(getattr(cfg, "sample_anticollapse_min_count", 16))
            if min_n < 2:
                raise ValueError("sample_anticollapse_min_count 必须 >=2")
            if min_n > int(getattr(cfg, "sample_contrast_queue_size", 1024)) + 1:
                raise ValueError("sample_anticollapse_min_count 不能超过 queue_size+1")
        if sw_w > 0.0:
            min_win = int(getattr(cfg, "sample_window_min_count", 2))
            if min_win < 2:
                raise ValueError("sample_window_min_count 必须 >=2")
    if bool(getattr(cfg, "conditional_memory_enable", False)):
        if sc_w <= 0.0:
            raise ValueError("conditional_memory_enable 需要 sample_contrast_weight>0")
        if _key_source != "online":
            raise ValueError("conditional_memory_enable 当前只支持 online key source")
        if bool(getattr(cfg, "sample_contrast_center", False)):
            raise ValueError("conditional_memory_enable 暂不与 sample_contrast_center 混用")
        _fresh = int(getattr(cfg, "conditional_memory_fresh_size", 256))
        _hard = int(getattr(cfg, "conditional_memory_hard_size", 128))
        _stats = int(getattr(cfg, "conditional_memory_stats_size", 256))
        if _fresh < 2 or _hard < 1 or _stats < 2:
            raise ValueError("条件记忆 fresh/stats 容量必须 >=2，hard 容量必须 >=1")
        _tau = float(getattr(cfg, "conditional_memory_hard_tau", 0.9))
        if not math.isfinite(_tau) or not (0.0 <= _tau <= 1.0):
            raise ValueError("conditional_memory_hard_tau 必须位于 [0,1]")
        _age = int(getattr(cfg, "conditional_memory_hard_max_age", 512))
        if _age < 1:
            raise ValueError("conditional_memory_hard_max_age 必须 >=1")
        _cluster = int(getattr(cfg, "conditional_memory_hard_max_per_cluster", 32))
        if _cluster < 1:
            raise ValueError("conditional_memory_hard_max_per_cluster 必须 >=1")
        _min = int(getattr(cfg, "conditional_memory_min_count", 2))
        if _min < 2:
            raise ValueError("conditional_memory_min_count 必须 >=2")
        if _min > _fresh + _hard:
            raise ValueError("conditional_memory_min_count 不能超过 fresh+hard 容量")
        _cf_size = int(getattr(cfg, "conditional_memory_cf_size", 128))
        if _cf_size < 1:
            raise ValueError("conditional_memory_cf_size 必须 >=1")
        _cf_tau = float(getattr(cfg, "conditional_memory_cf_tau", 0.8))
        if not math.isfinite(_cf_tau) or not (-1.0 <= _cf_tau <= 1.0):
            raise ValueError("conditional_memory_cf_tau 必须位于 [-1,1]")
        _cf_age = int(getattr(cfg, "conditional_memory_cf_max_age", 512))
        if _cf_age < 1:
            raise ValueError("conditional_memory_cf_max_age 必须 >=1")
        _cf_cluster = int(getattr(cfg, "conditional_memory_cf_max_per_cluster", 32))
        if _cf_cluster < 1:
            raise ValueError("conditional_memory_cf_max_per_cluster 必须 >=1")
        _cf_min = int(getattr(cfg, "conditional_memory_cf_min_count", 2))
        if _cf_min < 1:
            raise ValueError("conditional_memory_cf_min_count 必须 >=1")
        if _cf_min > _cf_size:
            raise ValueError("conditional_memory_cf_min_count 不能超过 cf_size")
    _sm_w = float(getattr(cfg, "source_margin_weight", 0.0) or 0.0)
    if not math.isfinite(_sm_w) or _sm_w < 0.0:
        raise ValueError("source_margin_weight 必须为有限非负数")
    if _sm_w > 0.0:
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError("source_margin_weight>0 需要 conditional_memory_enable=True")
        if str(getattr(cfg, "source_margin_mode", "both")) not in (
                "txt_from_img", "img_from_txt", "both"):
            raise ValueError("source_margin_mode 只支持 txt_from_img|img_from_txt|both")
        _sm_margin = float(getattr(cfg, "source_margin_margin", 0.1))
        if not math.isfinite(_sm_margin) or _sm_margin < 0.0:
            raise ValueError("source_margin_margin 必须为有限非负数")
    if bool(getattr(cfg, "teacher_audit_enable", False)):
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError("teacher_audit_enable 需要 conditional_memory_enable=True")
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("teacher_audit_enable 需要 teacher_global_token=True")
        _ta_anchor = int(getattr(cfg, "teacher_audit_anchor_size", 128))
        _ta_audit = int(getattr(cfg, "teacher_audit_audit_size", 128))
        if _ta_anchor < 1 or _ta_audit < 1:
            raise ValueError("teacher_audit anchor/audit 容量必须 >=1")
        _ta_agree = float(getattr(cfg, "teacher_audit_tau_agree", 0.9))
        _ta_disagree = float(getattr(cfg, "teacher_audit_tau_disagree", 0.5))
        if not math.isfinite(_ta_agree) or not (0.0 <= _ta_agree <= 1.0):
            raise ValueError("teacher_audit_tau_agree 必须位于 [0,1]")
        if not math.isfinite(_ta_disagree) or not (0.0 <= _ta_disagree <= 1.0):
            raise ValueError("teacher_audit_tau_disagree 必须位于 [0,1]")
        if _ta_disagree >= _ta_agree:
            raise ValueError("teacher_audit_tau_disagree 必须小于 tau_agree")
        _ta_fn = float(getattr(cfg, "teacher_audit_fn_tau", 0.9))
        if not math.isfinite(_ta_fn) or not (0.0 <= _ta_fn <= 1.0):
            raise ValueError("teacher_audit_fn_tau 必须位于 [0,1]")
        _ta_age = int(getattr(cfg, "teacher_audit_max_age", 512))
        if _ta_age < 1:
            raise ValueError("teacher_audit_max_age 必须 >=1")
        _ta_cluster = int(getattr(cfg, "teacher_audit_max_per_cluster", 32))
        if _ta_cluster < 1:
            raise ValueError("teacher_audit_max_per_cluster 必须 >=1")
    _hp_w = float(getattr(cfg, "hard_pair_token_weight", 0.0) or 0.0)
    if not math.isfinite(_hp_w) or _hp_w < 0.0:
        raise ValueError("hard_pair_token_weight 必须为有限非负数")
    if _hp_w > 0.0 and not bool(getattr(cfg, "hard_pair_token_enable", False)):
        raise ValueError("hard_pair_token_weight>0 需要 hard_pair_token_enable=True")
    if bool(getattr(cfg, "hard_pair_token_enable", False)):
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError("hard_pair_token_enable 需要 conditional_memory_enable=True")
        _hp_cap = int(getattr(cfg, "hard_pair_token_capacity", 16))
        if _hp_cap < 1:
            raise ValueError("hard_pair_token_capacity 必须 >=1")
        _hp_min = int(getattr(cfg, "hard_pair_token_min_count", 1))
        if _hp_min < 1 or _hp_min > _hp_cap:
            raise ValueError("hard_pair_token_min_count 必须位于 [1,capacity]")
        _hp_margin = float(getattr(cfg, "hard_pair_token_margin", 0.1))
        if not math.isfinite(_hp_margin) or _hp_margin < 0.0:
            raise ValueError("hard_pair_token_margin 必须为有限非负数")
    _hpt_w = float(getattr(cfg, "hard_pair_text_token_weight", 0.0) or 0.0)
    if not math.isfinite(_hpt_w) or _hpt_w < 0.0:
        raise ValueError("hard_pair_text_token_weight 必须为有限非负数")
    if _hpt_w > 0.0 and not bool(getattr(
            cfg, "hard_pair_text_token_enable", False)):
        raise ValueError(
            "hard_pair_text_token_weight>0 需要 hard_pair_text_token_enable=True")
    if bool(getattr(cfg, "hard_pair_text_token_enable", False)):
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError(
                "hard_pair_text_token_enable 需要 conditional_memory_enable=True")
        _hpt_cap = int(getattr(cfg, "hard_pair_text_token_capacity", 16))
        if _hpt_cap < 1:
            raise ValueError("hard_pair_text_token_capacity 必须 >=1")
        _hpt_min = int(getattr(cfg, "hard_pair_text_token_min_count", 1))
        if _hpt_min < 1 or _hpt_min > _hpt_cap:
            raise ValueError("hard_pair_text_token_min_count 必须位于 [1,capacity]")
        _hpt_margin = float(getattr(cfg, "hard_pair_text_token_margin", 0.0))
        if not math.isfinite(_hpt_margin) or _hpt_margin < 0.0:
            raise ValueError("hard_pair_text_token_margin 必须为有限非负数")
    # C407 / DEV §2.2.128：target-side minimal pair（默认关闭，纯损失标量）。
    _mp_w = float(getattr(cfg, "minimal_pair_weight", 0.0) or 0.0)
    if not math.isfinite(_mp_w) or _mp_w < 0.0:
        raise ValueError("minimal_pair_weight 必须为有限非负数")
    _mp_margin = float(getattr(cfg, "minimal_pair_margin", 0.1))
    if not math.isfinite(_mp_margin) or _mp_margin < 0.0:
        raise ValueError("minimal_pair_margin 必须为有限非负数")
    if _mp_w > 0.0 and not bool(getattr(cfg, "minimal_pair_enable", False)):
        raise ValueError("minimal_pair_weight>0 需要 minimal_pair_enable=True")
    # DEV §2.2.130 / C525：reader 侧内容词辅助头（默认关闭，U 由 trainer 持有）。
    _cwh_w = float(getattr(cfg, "content_word_head_weight", 0.0) or 0.0)
    if not math.isfinite(_cwh_w) or _cwh_w < 0.0:
        raise ValueError("content_word_head_weight 必须为有限非负数")
    if _cwh_w > 0.0:
        if not bool(getattr(cfg, "content_word_head_enable", False)):
            raise ValueError(
                "content_word_head_weight>0 需要 content_word_head_enable=True")
        if not content_word_ids_from_spec(getattr(cfg, "content_word_head_ids", "")):
            raise ValueError(
                "content_word_head_weight>0 需要非空 content_word_head_ids")
        # 该头只读 reader 输出；predictor 生成点的 z 不是 reader 输出，属另一机制。
        if str(getattr(cfg, "cross_text_gen_point", "reader")) != "reader":
            raise ValueError(
                "content_word_head 只支持 cross_text_gen_point=reader")
    # DEV §2.2.149：源必要内容对比（默认关闭，纯损失标量 + donor 队列）。
    _snc_w = float(getattr(cfg, "snc_weight", 0.0) or 0.0)
    _snc_donor_ce_w = float(getattr(cfg, "snc_donor_ce_weight", 0.0) or 0.0)
    if not math.isfinite(_snc_w) or _snc_w < 0.0:
        raise ValueError("snc_weight 必须为有限非负数")
    if not math.isfinite(_snc_donor_ce_w) or _snc_donor_ce_w < 0.0:
        raise ValueError("snc_donor_ce_weight 必须为有限非负数")
    if _snc_donor_ce_w > 0.0 and _snc_w <= 0.0:
        raise ValueError("snc_donor_ce_weight>0 需要 snc_weight>0（复用 donor 分支）")
    if _snc_w > 0.0:
        if not bool(getattr(cfg, "snc_enable", False)):
            raise ValueError("snc_weight>0 需要 snc_enable=True")
        if not snc_answer_ids_from_spec(getattr(cfg, "snc_answer_ids", "")):
            raise ValueError("snc_weight>0 需要非空 snc_answer_ids")
        if str(getattr(cfg, "cross_text_gen_point", "reader")) != "reader":
            raise ValueError("SNC 只支持 cross_text_gen_point=reader")
        _snc_tau = float(getattr(cfg, "snc_tau", 0.5))
        _snc_eps = float(getattr(cfg, "snc_eps", 0.05))
        if not math.isfinite(_snc_tau) or _snc_tau <= 0.0:
            raise ValueError("snc_tau 必须为有限正数（S9：τ 绑定温度）")
        if not math.isfinite(_snc_eps) or _snc_eps < 0.0 or _snc_eps > _snc_tau:
            raise ValueError("snc_eps 必须满足 0 <= snc_eps <= snc_tau")
        if int(getattr(cfg, "snc_donor_capacity", 64)) < 2:
            raise ValueError("snc_donor_capacity 必须 >=2（需要另一行做 donor）")
    fb_w = float(getattr(cfg, "frozen_bank_weight", 0.0) or 0.0)
    if not math.isfinite(fb_w) or fb_w < 0.0:
        raise ValueError("frozen_bank_weight 必须为有限非负数")
    if fb_w > 0.0:
        if getattr(cfg, "image_frontend", None) != "siglip2" or getattr(cfg, "text_frontend", None) != "siglip2_text":
            raise ValueError("frozen_bank_weight>0 需要 siglip2 图像/文本前端")
        if str(getattr(cfg, "frozen_bank_loss", "siglip")) not in ("siglip", "infonce"):
            raise ValueError("frozen_bank_loss 只支持 siglip|infonce")
        if str(getattr(cfg, "frozen_bank_head_kind", "linear")) not in ("linear", "mlp"):
            raise ValueError("frozen_bank_head_kind 只支持 linear|mlp")
        _fb_q = int(getattr(cfg, "frozen_bank_queue", 256))
        if _fb_q < 2:
            raise ValueError("frozen_bank_queue 必须 >=2")
        _fb_m = int(getattr(cfg, "frozen_bank_min_queue", 32))
        if _fb_m < 2 or _fb_m > _fb_q:
            raise ValueError("frozen_bank_min_queue 必须位于 [2,queue]")
        _fb_t = float(getattr(cfg, "frozen_bank_temperature", 0.07))
        if not math.isfinite(_fb_t) or _fb_t <= 0.0:
            raise ValueError("frozen_bank_temperature 必须为正有限数")
        if not math.isfinite(float(getattr(cfg, "frozen_bank_bias", 0.0))):
            raise ValueError("frozen_bank_bias 必须为有限数")
    tk_w = float(getattr(cfg, "teacher_key_contrast_weight", 0.0) or 0.0)
    _tk_src = str(getattr(cfg, "teacher_key_query_source", "content"))
    if _tk_src not in ("content", "tokens"):
        raise ValueError("teacher_key_query_source 只支持 content|tokens")
    _tk_dir = str(getattr(cfg, "teacher_key_contrast_direction", "both"))
    if _tk_dir not in ("both", "i2t", "t2i"):
        raise ValueError("teacher_key_contrast_direction 只支持 both|i2t|t2i")
    _rtm_w = float(getattr(cfg, "raw_teacher_mean_weight", 0.0) or 0.0)
    if not math.isfinite(_rtm_w) or _rtm_w < 0.0:
        raise ValueError("raw_teacher_mean_weight 必须为有限非负数")
    if _rtm_w > 0.0 and not bool(getattr(cfg, "teacher_global_token", False)):
        raise ValueError("raw_teacher_mean_weight>0 需要 teacher_global_token=True")
    _rtm_tc = bool(getattr(cfg, "raw_teacher_mean_target_center", False))
    _rtm_tc_win = int(getattr(cfg, "raw_teacher_mean_target_center_window", 200))
    if _rtm_tc_win < 1:
        raise ValueError("raw_teacher_mean_target_center_window 必须 >=1")
    _pgct_w = float(getattr(cfg, "raw_teacher_pgct_weight", 0.0) or 0.0)
    if not math.isfinite(_pgct_w) or _pgct_w < 0.0:
        raise ValueError("raw_teacher_pgct_weight 必须为有限非负数")
    if (_rtm_tc and (_rtm_w > 0.0 or _pgct_w > 0.0)
            and bool(getattr(cfg, "z_output_center", False))):
        raise ValueError(
            "raw_teacher_mean_target_center 与 z_output_center 互斥："
            "目标规范中心化用于替代输出端 running-mean buffer；"
            "显式 --raw-teacher-mean-target-center 0 可回退 full-g RTA")
    _rtm_shared_proj = str(getattr(cfg, "raw_teacher_shared_proj", "") or "")
    _rtm_shared_mode = str(getattr(cfg, "raw_teacher_shared_mode", "proj") or "proj").lower()
    if _rtm_shared_mode not in ("proj", "remove"):
        raise ValueError("raw_teacher_shared_mode 只支持 proj|remove")
    if _rtm_shared_proj and _rtm_w <= 0.0:
        raise ValueError("raw_teacher_shared_proj 非空需要 raw_teacher_mean_weight>0")
    _wc_w = float(getattr(cfg, "raw_teacher_wc_weight", 0.0) or 0.0)
    if not math.isfinite(_wc_w) or _wc_w < 0.0:
        raise ValueError("raw_teacher_wc_weight 必须为有限非负数")
    _wc_basis = str(getattr(cfg, "raw_teacher_wc_basis", "") or "")
    if _wc_w > 0.0:
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("raw_teacher_wc_weight>0 需要 teacher_global_token=True")
        if not _wc_basis:
            raise ValueError("raw_teacher_wc_weight>0 需要 raw_teacher_wc_basis 非空")
    if _wc_basis and _wc_w <= 0.0:
        raise ValueError("raw_teacher_wc_basis 非空需要 raw_teacher_wc_weight>0")
    _pgct_mode = str(getattr(cfg, "raw_teacher_pgct_mode", "fixed") or "fixed").lower()
    if _pgct_mode not in ("fixed", "online"):
        raise ValueError("raw_teacher_pgct_mode 只支持 fixed|online")
    _pgct_basis = str(getattr(cfg, "raw_teacher_pgct_basis", "") or "")
    _pgct_priv = float(getattr(cfg, "raw_teacher_pgct_private_weight", 1.0) or 0.0)
    if not math.isfinite(_pgct_priv) or _pgct_priv <= 0.0:
        raise ValueError("raw_teacher_pgct_private_weight 必须为有限正数")
    _pgct_norm = str(getattr(cfg, "raw_teacher_pgct_metric_norm", "none") or "none").lower()
    if _pgct_norm not in ("none", "trace"):
        raise ValueError("raw_teacher_pgct_metric_norm 只支持 none|trace")
    if _pgct_norm == "trace" and _pgct_w <= 0.0:
        raise ValueError(
            "raw_teacher_pgct_metric_norm=trace 需要 raw_teacher_pgct_weight>0")
    _pgct_ratio = float(getattr(cfg, "raw_teacher_pgct_mask_ratio", 0.5) or 0.0)
    if not math.isfinite(_pgct_ratio) or not (0.0 < _pgct_ratio < 1.0):
        raise ValueError("raw_teacher_pgct_mask_ratio 必须在 (0,1)")
    _pgct_cap = int(getattr(cfg, "raw_teacher_pgct_online_capacity", 128) or 0)
    _pgct_min = int(getattr(cfg, "raw_teacher_pgct_online_min_fit", 32) or 0)
    _pgct_refit = int(getattr(cfg, "raw_teacher_pgct_online_refit_every", 20) or 0)
    if _pgct_cap < 8 or _pgct_min < 8 or _pgct_min > _pgct_cap:
        raise ValueError(
            "raw_teacher_pgct_online_capacity/min_fit 需满足 capacity>=min_fit>=8")
    if _pgct_refit < 1:
        raise ValueError("raw_teacher_pgct_online_refit_every 必须 >=1")
    if not math.isfinite(float(getattr(cfg, "raw_teacher_pgct_ridge", 1e-2))) \
            or float(getattr(cfg, "raw_teacher_pgct_ridge", 1e-2)) <= 0.0:
        raise ValueError("raw_teacher_pgct_ridge 必须为有限正数")
    if not math.isfinite(float(getattr(cfg, "raw_teacher_pgct_cov_ridge", 1e-4))) \
            or float(getattr(cfg, "raw_teacher_pgct_cov_ridge", 1e-4)) < 0.0:
        raise ValueError("raw_teacher_pgct_cov_ridge 必须为有限非负数")
    if _pgct_w > 0.0:
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("raw_teacher_pgct_weight>0 需要 teacher_global_token=True")
        if _pgct_mode == "fixed" and not _pgct_basis:
            raise ValueError(
                "raw_teacher_pgct_weight>0 且 mode=fixed 需要 raw_teacher_pgct_basis 非空")
    if _pgct_basis and _pgct_w <= 0.0:
        raise ValueError("raw_teacher_pgct_basis 非空需要 raw_teacher_pgct_weight>0")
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
        if str(getattr(cfg, "adaptive_frame", "off") or "off") != "off":
            raise ValueError("z_mean_feature_norm 仅支持 adaptive_frame=off")
        if bool(getattr(cfg, "frontend_z_bypass", False)):
            raise ValueError("z_mean_feature_norm 与 frontend_z_bypass 不可同时开启")
        if bool(getattr(cfg, "image_gauge_fix", False)):
            raise ValueError("z_mean_feature_norm 与 image_gauge_fix 不可同时开启")
        if float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0) > 0.0:
            raise ValueError("z_mean_feature_norm 与 token_spectral_floor_rel 不可同时开启")
    _sem_pool = bool(getattr(cfg, "semantic_pool_token", False))
    _sem_pool_lr = float(getattr(cfg, "semantic_pool_lr_scale", 1.0) or 1.0)
    if not math.isfinite(_sem_pool_lr) or _sem_pool_lr <= 0.0:
        raise ValueError("semantic_pool_lr_scale 必须为有限正数")
    if bool(getattr(cfg, "semantic_pool_stopgrad_non_rta", False)) and not _sem_pool:
        raise ValueError("semantic_pool_stopgrad_non_rta 需要 semantic_pool_token=True")
    if _sem_pool:
        if (str(getattr(cfg, "image_frontend", "")) != "siglip2"
                or str(getattr(cfg, "text_frontend", "")) != "siglip2_text"):
            raise ValueError("semantic_pool_token 仅支持 siglip2/siglip2_text 双塔前端")
        if not bool(getattr(cfg, "native_text_no_mask", False)):
            raise ValueError("semantic_pool_token 需要 native_text_no_mask=True（对齐 no-mask 教师池化）")
        if (not bool(getattr(cfg, "freeze_vision", True))
                or not bool(getattr(cfg, "freeze_text_tower", True))):
            raise ValueError("semantic_pool_token 需要冻结 siglip2 双塔（保证 raw hidden 协议稳定）")
        if (_rtm_w <= 0.0 and _wc_w <= 0.0 and _pgct_w <= 0.0) or not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("semantic_pool_token 需要 raw_teacher_mean_weight>0、raw_teacher_wc_weight>0 或 raw_teacher_pgct_weight>0 且 teacher_global_token=True")
        # C746：允许 semantic_pool_token + z_output_center；此时仅 online 语义均值
        # 通道做因果 running-mean 平移，target/anchor 保持 C696 旧残差行为
        # （math/dev.md §2.2.243）。
        if int(getattr(cfg, "pooled_protect_rank", 0) or 0) > 0:
            raise ValueError("semantic_pool_token 与 pooled_protect_rank 不可同时开启")
        if str(getattr(cfg, "adaptive_frame", "off") or "off") != "off":
            raise ValueError("semantic_pool_token 仅支持 adaptive_frame=off")
        if bool(getattr(cfg, "frontend_z_bypass", False)):
            raise ValueError("semantic_pool_token 与 frontend_z_bypass 不可同时开启")
        if bool(getattr(cfg, "image_gauge_fix", False)):
            raise ValueError("semantic_pool_token 与 image_gauge_fix 不可同时开启")
        if float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0) > 0.0:
            raise ValueError("semantic_pool_token 与 token_spectral_floor_rel 不可同时开启")
    _tk_hk = int(getattr(cfg, "teacher_key_contrast_hard_neg_k", 0))
    if _tk_hk < 0:
        raise ValueError("teacher_key_contrast_hard_neg_k 必须 >=0")
    _tk_ht = float(getattr(cfg, "teacher_key_contrast_hard_neg_tau", 0.9))
    if not math.isfinite(_tk_ht) or not (-1.0 <= _tk_ht <= 1.0):
        raise ValueError("teacher_key_contrast_hard_neg_tau 必须在 [-1,1]")
    if not math.isfinite(tk_w) or tk_w < 0.0:
        raise ValueError("teacher_key_contrast_weight 必须为有限非负数")
    if _tk_src == "tokens" and tk_w <= 0.0:
        raise ValueError("teacher_key_query_source=tokens 需要 teacher_key_contrast_weight>0")
    if tk_w > 0.0:
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("teacher_key_contrast_weight>0 需要 teacher_global_token=True")
        _tk_loss = str(getattr(cfg, "teacher_key_contrast_loss", "siglip"))
        if _tk_loss not in ("siglip", "infonce", "pair"):
            raise ValueError("teacher_key_contrast_loss 只支持 siglip|infonce|pair")
        if _tk_hk > 0 and _tk_loss != "infonce":
            raise ValueError("teacher_key_contrast_hard_neg_k>0 仅支持 infonce；"
                             "siglip/pair 不会使用 hard-neg softmax 路径")
        _tk_dual = float(getattr(cfg, "teacher_key_contrast_pair_dual_weight", 0.0))
        if not math.isfinite(_tk_dual) or _tk_dual < 0.0:
            raise ValueError("teacher_key_contrast_pair_dual_weight 必须为有限非负数")
        if _tk_dual > 0.0 and _tk_loss != "pair":
            raise ValueError("teacher_key_contrast_pair_dual_weight>0 仅支持 loss=pair")
        if _tk_dual > 0.0 and _tk_dir != "both":
            raise ValueError("teacher_key_contrast_pair_dual_weight>0 要求 direction=both")
        _tk_nomask = bool(getattr(cfg, "teacher_key_text_nomask", False))
        if _tk_nomask and str(getattr(cfg, "text_frontend", "")) != "siglip2_text":
            raise ValueError("teacher_key_text_nomask=1 需要 text_frontend=siglip2_text")
        if bool(getattr(cfg, "teacher_key_query_frozen", False)):
            if tk_w <= 0.0:
                raise ValueError("teacher_key_query_frozen=1 需要 teacher_key_contrast_weight>0")
            if str(getattr(cfg, "teacher_key_contrast_kind", "linear")) != "linear":
                raise ValueError("teacher_key_query_frozen=1 只支持 teacher_key_contrast_kind=linear")
            if not bool(getattr(cfg, "teacher_key_contrast_shared", True)):
                raise ValueError("teacher_key_query_frozen=1 需要 teacher_key_contrast_shared=True")
        if str(getattr(cfg, "teacher_key_contrast_kind", "linear")) not in ("linear", "mlp", "identity"):
            raise ValueError("teacher_key_contrast_kind 只支持 linear|mlp|identity")
        _tk_qsize = int(getattr(cfg, "teacher_key_contrast_queue", 256))
        if _tk_qsize < 2:
            raise ValueError("teacher_key_contrast_queue 必须 >=2")
        _tk_min = int(getattr(cfg, "teacher_key_contrast_min_queue", 32))
        if _tk_min < 2 or _tk_min > _tk_qsize:
            raise ValueError("teacher_key_contrast_min_queue 必须位于 [2,queue]")
        _tk_temp = float(getattr(cfg, "teacher_key_contrast_temperature", 0.07))
        if not math.isfinite(_tk_temp) or _tk_temp <= 0.0:
            raise ValueError("teacher_key_contrast_temperature 必须为正有限数")
        if not math.isfinite(float(getattr(cfg, "teacher_key_contrast_bias", -10.0))):
            raise ValueError("teacher_key_contrast_bias 必须为有限数")
        _tk_eg = float(getattr(cfg, "teacher_key_contrast_energy_gamma", 0.2))
        if not math.isfinite(_tk_eg) or _tk_eg <= 0.0:
            raise ValueError("teacher_key_contrast_energy_gamma 必须为正有限数")
    grad_block = float(getattr(cfg, "cross_text_decoder_grad_block", 0.0) or 0.0)
    if not math.isfinite(grad_block) or grad_block not in (0.0, 1.0):
        raise ValueError("cross_text_decoder_grad_block 仅支持 0（旧行为）或 1（完全阻断）")
    if grad_block == 1.0:
        auxiliary = ("cross_cf_weight", "cross_target_logit_weight",
                     "cross_ms_weight", "cross_zero_util_weight")
        if any(float(getattr(cfg, name, 0.0) or 0.0) > 0.0 for name in auxiliary):
            raise ValueError(
                "C117 仅投影主 cross_txt CE；暂不与 C1/C25/C100/C111 辅助 CE 同开")
    ms_w = float(getattr(cfg, "cross_ms_weight", 0.0) or 0.0)
    if not math.isfinite(ms_w) or ms_w < 0.0:
        raise ValueError("cross_ms_weight 必须为有限非负数")
    if int(getattr(cfg, "cross_ms_max_sources", 3)) < 1:
        raise ValueError("cross_ms_max_sources 必须 >=1")
    bow_w = float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0)
    if not math.isfinite(bow_w) or bow_w < 0.0:
        raise ValueError("caption_bow_weight 必须为有限非负数")
    _bow_vocab = int(getattr(cfg, "caption_bow_vocab_size", 0))
    if _bow_vocab < 0 or (_bow_vocab > 0 and _bow_vocab < 2):
        raise ValueError("caption_bow_vocab_size 必须为 0（加载 tokenizer 前占位）或 >=2")
    if bow_w > 0.0 and require_content_ids and _bow_vocab < 2:
        raise ValueError("caption_bow_weight>0 在模型/训练校验时需要 caption_bow_vocab_size>=2")
    # DEV §2.2.80：文本锚定概念头。ids 只在训练入口加载 lexicon 后写入；
    # 构建前的占位期允许为空，但 weight>0 的模型/训练校验必须非空。
    sc_w = float(getattr(cfg, "shared_concept_weight", 0.0) or 0.0)
    if not math.isfinite(sc_w) or sc_w < 0.0:
        raise ValueError("shared_concept_weight 必须为有限非负数")
    _sct_w = float(getattr(cfg, "shared_concept_token_weight", 0.0) or 0.0)
    if not math.isfinite(_sct_w) or _sct_w < 0.0:
        raise ValueError("shared_concept_token_weight 必须为有限非负数")
    _sct_cov = float(getattr(
        cfg, "shared_concept_token_coverage_weight", 0.0) or 0.0)
    if not math.isfinite(_sct_cov) or _sct_cov < 0.0:
        raise ValueError(
            "shared_concept_token_coverage_weight 必须为有限非负数")
    _sct_gamma = float(getattr(
        cfg, "shared_concept_token_coverage_gamma", 0.5) or 0.0)
    if not 0.0 < _sct_gamma <= 1.0:
        raise ValueError(
            "shared_concept_token_coverage_gamma 必须在 (0,1]")
    if _sct_cov > 0.0 and _sct_w <= 0.0:
        raise ValueError(
            "shared_concept_token_coverage_weight>0 需要 "
            "shared_concept_token_weight>0")
    _sc_ids = tuple(int(x) for x in
                    (getattr(cfg, "shared_concept_lexicon_ids", ()) or ()))
    if (sc_w > 0.0 or _sct_w > 0.0) and require_content_ids:
        if len(_sc_ids) < 2:
            raise ValueError(
                "shared_concept_weight>0 需要至少两个共享概念 lexicon ids")
        if len(set(_sc_ids)) != len(_sc_ids):
            raise ValueError("shared_concept_lexicon_ids 不能有重复")
    for _name in ("shared_concept_image_weight", "shared_concept_text_weight"):
        _v = float(getattr(cfg, _name, 1.0) or 0.0)
        if not math.isfinite(_v) or _v < 0.0:
            raise ValueError(f"{_name} 必须为有限非负数")
    if bool(getattr(cfg, "shared_concept_text_grad", False)) and \
            float(getattr(cfg, "shared_concept_text_weight", 1.0) or 0.0) <= 0.0:
        raise ValueError(
            "shared_concept_text_grad=True 需要 shared_concept_text_weight>0"
            "（否则文本 CE 不参与总损失，开关无效）")
    if float(getattr(cfg, "shared_concept_tau", 0.07) or 0.0) <= 0.0:
        raise ValueError("shared_concept_tau 必须 >0")
    if int(getattr(cfg, "shared_concept_min_rows", 1)) < 1:
        raise ValueError("shared_concept_min_rows 必须 >=1")
    _sc_beta = float(getattr(cfg, "shared_concept_class_balance", 0.0) or 0.0)
    if not math.isfinite(_sc_beta) or _sc_beta < 0.0:
        raise ValueError("shared_concept_class_balance 必须为有限非负数")
    _sc_prior = tuple(float(x) for x in
                      (getattr(cfg, "shared_concept_class_prior", ()) or ()))
    if _sc_prior:
        if not all(math.isfinite(x) and x >= 0.0 for x in _sc_prior):
            raise ValueError("shared_concept_class_prior 必须为有限非负数")
        if abs(sum(_sc_prior) - 1.0) > 1e-3:
            raise ValueError("shared_concept_class_prior 必须归一化到和=1")
        if not any(x > 0.0 for x in _sc_prior):
            raise ValueError("shared_concept_class_prior 至少需要一个正类")
        if sc_w > 0.0 and require_content_ids and len(_sc_prior) != len(_sc_ids):
            raise ValueError(
                "shared_concept_class_prior 长度必须等于 lexicon ids 长度")
    if _sc_beta > 0.0 and not _sc_prior:
        raise ValueError(
            "shared_concept_class_balance>0 需要 shared_concept_class_prior")
    _sc_cap = float(getattr(cfg, "shared_concept_class_balance_cap", 0.0) or 0.0)
    if not math.isfinite(_sc_cap) or _sc_cap < 0.0:
        raise ValueError("shared_concept_class_balance_cap 必须为有限非负数")
    if _sc_cap > 0.0 and _sc_beta <= 0.0:
        raise ValueError(
            "shared_concept_class_balance_cap>0 需要 class_balance>0")
    if bool(getattr(cfg, "shared_concept_multi_positive", False)) and _sc_beta > 0.0:
        raise ValueError(
            "shared_concept_multi_positive 与 class_balance 互斥")
    _sc_bias = tuple(float(x) for x in
                     (getattr(cfg, "shared_concept_logit_bias", ()) or ()))
    if _sc_bias:
        if not all(math.isfinite(x) for x in _sc_bias):
            raise ValueError("shared_concept_logit_bias 必须为有限值")
        if sc_w > 0.0 and require_content_ids and len(_sc_bias) != len(_sc_ids):
            raise ValueError(
                "shared_concept_logit_bias 长度必须等于 lexicon ids 长度")
    _sc_bias_ema = float(getattr(cfg, "shared_concept_logit_bias_ema", 0.0) or 0.0)
    if not math.isfinite(_sc_bias_ema) or not 0.0 <= _sc_bias_ema <= 1.0:
        raise ValueError("shared_concept_logit_bias_ema 必须在 [0,1]")
    if _sc_bias_ema > 0.0 and sc_w <= 0.0:
        raise ValueError(
            "shared_concept_logit_bias_ema>0 需要 shared_concept_weight>0")
    # DEV §2.2.84 / C323：residual queue InfoNCE。gold 词类取自同一 lexicon，
    # beta/tau 是 EMA 速率与余弦温度，uniformity 是塌缩障碍权重。
    _rq_w = float(getattr(cfg, "residual_queue_weight", 0.0) or 0.0)
    if not math.isfinite(_rq_w) or _rq_w < 0.0:
        raise ValueError("residual_queue_weight 必须为有限非负数")
    if int(getattr(cfg, "residual_queue_capacity", 256)) < 1:
        raise ValueError("residual_queue_capacity 必须 >=1")
    _rq_beta = float(getattr(cfg, "residual_queue_beta", 0.05))
    if not math.isfinite(_rq_beta) or not 0.0 < _rq_beta <= 1.0:
        raise ValueError("residual_queue_beta 必须在 (0,1]")
    _rq_tau = float(getattr(cfg, "residual_queue_tau", 0.07))
    if not math.isfinite(_rq_tau) or _rq_tau <= 0.0:
        raise ValueError("residual_queue_tau 必须为有限正数")
    _rq_uw = float(getattr(cfg, "residual_queue_uniformity_weight", 0.1))
    if not math.isfinite(_rq_uw) or _rq_uw < 0.0:
        raise ValueError("residual_queue_uniformity_weight 必须为有限非负数")
    if _rq_w > 0.0 and require_content_ids and len(_sc_ids) < 2:
        raise ValueError(
            "residual_queue_weight>0 需要 shared_concept_lexicon_ids"
            " 提供 >=2 个 gold 词类")
    # DEV §2.2.85 / C324：残差 VICReg。
    _rv_w = float(getattr(cfg, "residual_vicreg_weight", 0.0) or 0.0)
    if not math.isfinite(_rv_w) or _rv_w < 0.0:
        raise ValueError("residual_vicreg_weight 必须为有限非负数")
    if int(getattr(cfg, "residual_vicreg_capacity", 256)) < 2:
        raise ValueError("residual_vicreg_capacity 必须 >=2")
    _rv_beta = float(getattr(cfg, "residual_vicreg_beta", 0.05))
    if not math.isfinite(_rv_beta) or not 0.0 < _rv_beta <= 1.0:
        raise ValueError("residual_vicreg_beta 必须在 (0,1]")
    for _name in ("residual_vicreg_align_weight", "residual_vicreg_var_weight",
                  "residual_vicreg_cov_weight"):
        _v = float(getattr(cfg, _name, 0.0) or 0.0)
        if not math.isfinite(_v) or _v < 0.0:
            raise ValueError(f"{_name} 必须为有限非负数")
    _rv_target = float(getattr(cfg, "residual_vicreg_var_target", 0.21))
    if not math.isfinite(_rv_target) or _rv_target <= 0.0:
        raise ValueError("residual_vicreg_var_target 必须为有限正数")
    _rv_eps = float(getattr(cfg, "residual_vicreg_eps", 1e-6))
    if not math.isfinite(_rv_eps) or _rv_eps <= 0.0:
        raise ValueError("residual_vicreg_eps 必须为有限正数")
    # DEV §2.2.93 / C341：白化跨模态谱目标 + 跨 step 协方差记忆。
    _cs_w = float(getattr(cfg, "cross_spectrum_weight", 0.0) or 0.0)
    if not math.isfinite(_cs_w) or _cs_w < 0.0:
        raise ValueError("cross_spectrum_weight 必须为有限非负数")
    _cs_beta = float(getattr(cfg, "cross_spectrum_beta", 0.05))
    if not math.isfinite(_cs_beta) or not 0.0 < _cs_beta <= 1.0:
        raise ValueError("cross_spectrum_beta 必须在 (0,1]")
    _cs_eps = float(getattr(cfg, "cross_spectrum_eps_rel", 1e-2))
    if not math.isfinite(_cs_eps) or not 0.0 < _cs_eps < 1.0:
        raise ValueError("cross_spectrum_eps_rel 必须在 (0,1)")
    if int(getattr(cfg, "cross_spectrum_min_rows", 4)) < 1:
        raise ValueError("cross_spectrum_min_rows 必须 >=1")
    _cmb_beta = float(getattr(cfg, "cross_modal_bridge_beta", 0.0))
    if not math.isfinite(_cmb_beta) or not 0.0 <= _cmb_beta <= 1.0:
        raise ValueError("cross_modal_bridge_beta 必须在 [0,1]")
    if int(getattr(cfg, "cross_modal_bridge_min_rows", 256)) < 2:
        raise ValueError("cross_modal_bridge_min_rows 必须 >=2")
    if int(getattr(cfg, "cross_modal_bridge_solve_every", 25)) < 1:
        raise ValueError("cross_modal_bridge_solve_every 必须 >=1")
    _cmb_fifo = int(getattr(cfg, "cross_modal_bridge_fifo_capacity", 0))
    if _cmb_fifo < 0:
        raise ValueError("cross_modal_bridge_fifo_capacity 必须 >=0")
    if 0 < _cmb_fifo < int(getattr(cfg, "cross_modal_bridge_min_rows", 256)):
        raise ValueError(
            "cross_modal_bridge_fifo_capacity 必须为 0 或 >= min_rows"
            "（否则 FIFO 永远凑不满，会静默退化成 EMA 路径）")
    _cmb_cca_k = int(getattr(cfg, "cross_modal_bridge_cca_k", 0))
    if _cmb_cca_k < 0:
        raise ValueError("cross_modal_bridge_cca_k 必须 >=0")
    if _cmb_cca_k > int(getattr(cfg, "dim", _cmb_cca_k)):
        raise ValueError("cross_modal_bridge_cca_k 不能超过 dim")
    _cmb_cca_r = float(getattr(cfg, "cross_modal_bridge_cca_ridge", 0.1))
    if not math.isfinite(_cmb_cca_r) or _cmb_cca_r < 0.0:
        raise ValueError("cross_modal_bridge_cca_ridge 必须为有限非负数")
    _itm_w = float(getattr(cfg, "itm_weight", 0.0) or 0.0)
    if not math.isfinite(_itm_w) or _itm_w < 0.0:
        raise ValueError("itm_weight 必须为有限非负数")
    if int(getattr(cfg, "itm_pool_rows", 16)) < 0:
        raise ValueError("itm_pool_rows 必须 >=0")
    if int(getattr(cfg, "itm_max_age_microbatches", 16)) < 0:
        raise ValueError("itm_max_age_microbatches 必须 >=0")
    _itm_t = float(getattr(cfg, "itm_temperature", 1.0))
    if not math.isfinite(_itm_t) or _itm_t <= 0.0:
        raise ValueError("itm_temperature 必须为正有限数")
    if _itm_w > 0.0:
        # 池为 0 时只剩 batch 内负例；B=1/g=1 下 K=1 恒旁路，等于白开一个开关。
        if (int(getattr(cfg, "itm_pool_rows", 16)) <= 0
                and int(getattr(cfg, "itm_max_age_microbatches", 16)) <= 0):
            raise ValueError(
                "itm_weight>0 时 itm_pool_rows 与 itm_max_age_microbatches 不能同时为 0"
                "（否则 B=1/g=1 永远没有负例）")
    if (getattr(cfg, "cross_modal_bridge_readout", False)
            and not getattr(cfg, "cross_modal_bridge_enabled", False)):
        raise ValueError(
            "cross_modal_bridge_readout=1 需要 cross_modal_bridge_enabled=1")
    if (getattr(cfg, "cross_modal_bridge_readout", False)
            and float(getattr(cfg, "shared_concept_weight", 0.0) or 0.0) <= 0.0):
        raise ValueError(
            "cross_modal_bridge_readout=1 需要 shared_concept_weight>0（桥只接读出）")
    if (getattr(cfg, "shared_concept_center", False)
            and not getattr(cfg, "cross_modal_bridge_enabled", False)):
        raise ValueError(
            "shared_concept_center=1 需要 cross_modal_bridge_enabled=1"
            "（运行均值由桥记忆维护）")
    _band_p = float(getattr(cfg, "pooled_spectral_band_target", 0.0) or 0.0)
    if not (0.0 <= _band_p <= 1.0):
        raise ValueError("pooled_spectral_band_target 必须在 [0,1] 内")
    if _band_p > 0.0:
        if float(getattr(cfg, "pooled_spectral_band_ridge_rel", 0.05)) < 0.0:
            raise ValueError("pooled_spectral_band_ridge_rel 必须非负")
        if int(getattr(cfg, "pooled_spectral_band_min_rows", 512)) < 2:
            raise ValueError("pooled_spectral_band_min_rows 必须 >=2")
        if int(getattr(cfg, "pooled_spectral_band_solve_every", 25)) < 1:
            raise ValueError("pooled_spectral_band_solve_every 必须 >=1")
    _floor_rel = float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0)
    if not (0.0 <= _floor_rel < 1.0):
        raise ValueError(
            "token_spectral_floor_rel 必须在 [0,1) 内（1 会把谱压成单位阵）")
    if _rv_w > 0.0 and require_content_ids and len(_sc_ids) < 2:
        raise ValueError(
            "residual_vicreg_weight>0 需要 shared_concept_lexicon_ids"
            " 提供 >=2 个 gold 词类")
    # vocab=0 只允许出现在 tokenizer 加载前的 build_config 占位期；训练入口在
    # 模型创建前写入实际词表并再次 validate，MultimodalJEPA 也会拒绝 0。
    if getattr(cfg, "cross_text_content_only_ce", False):
        if not getattr(cfg, "cross_text_dense_ce", False):
            raise ValueError("cross_text_content_only_ce=True 要求 cross_text_dense_ce=True")
        if require_content_ids and not getattr(cfg, "text_special_token_ids", ()):
            raise ValueError("cross_text_content_only_ce=True 需要非空 text_special_token_ids")
    _cg_mce_w = float(getattr(cfg, "cg_mce_weight", 0.0) or 0.0)
    if not math.isfinite(_cg_mce_w) or _cg_mce_w < 0.0:
        raise ValueError("cg_mce_weight 必须为有限非负数")
    if _cg_mce_w > 0.0 and not bool(getattr(cfg, "cg_mce_enabled", False)):
        raise ValueError("cg_mce_weight>0 需要 cg_mce_enabled=True")
    _cg_mce_ratio = float(getattr(cfg, "cg_mce_target_ratio", 0.5))
    if not math.isfinite(_cg_mce_ratio) or not (0.0 < _cg_mce_ratio <= 1.0):
        raise ValueError("cg_mce_target_ratio 必须在 (0,1] 内")
    for _cg_tau_name in ("cg_mce_tau_teacher", "cg_mce_tau_student"):
        _cg_tau = float(getattr(cfg, _cg_tau_name, 1.0))
        if not math.isfinite(_cg_tau) or _cg_tau <= 0.0:
            raise ValueError(f"{_cg_tau_name} 必须为正有限数")
    _cg_anchor = float(getattr(cfg, "cg_mce_hard_anchor", 0.0))
    if not math.isfinite(_cg_anchor) or not (0.0 <= _cg_anchor <= 1.0):
        raise ValueError("cg_mce_hard_anchor 必须在 [0,1] 内")
    if int(getattr(cfg, "cg_mce_chunk_rows", 256)) < 1:
        raise ValueError("cg_mce_chunk_rows 必须 >=1")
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
    if "adaptive_frame" not in values:
        # C632 前的 checkpoint 不含在线帧；缺省必须逐位恢复旧路径。
        values["adaptive_frame"] = "off"
    if "adaptive_frame_sync_readout" not in values:
        # §2.2.210 前的 checkpoint 不含联合坐标同步；缺省保持 C632 行为。
        values["adaptive_frame_sync_readout"] = False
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
    prefetch: int = 2  # 真实数据后台预取样本数（0=关；仅独立评估流启用）
    flow_stage_steps: int = 0  # >0 主训练后进入 Flow 阶段（§4.2(e)）
    health_samples: int = 4  # 健康断言平均的 batch 数


DEFAULTS = TrainDefaults()
