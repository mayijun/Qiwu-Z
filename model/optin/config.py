"""opt-in 实验机制的配置字段（与默认主干分离；关闭实验时可直接删除）。

2026-12-25 新分支（transformer 主干 + MLSR + SPT auto-z0 + chat/content-mask +
stream 课程）清理后，仅保留新分支配方与 0.3b_stream 仍在使用的 opt-in 机制：
教师全局 token / RTA mean、SAP semantic_pool_token、pooled_mean_pr、reader LIF
q-adapter 参数、SPT 与课程扩展 hook。其余旧分支 opt-in 字段已删除。
"""

from dataclasses import dataclass


@dataclass
class OptInConfig:
    """opt-in 字段 mixin；由 model.config.MJEPAConfig 继承，默认值保持不变。"""

    # —— reader query adapter（0.3b_stream 使用 cross_txt_q_adapter=lif）——
    cross_txt_q_adapter_ratio: float = 0.25
    cross_txt_q_adapter_beta: float = 0.9
    cross_txt_q_adapter_threshold: float = 0.5
    cross_txt_q_adapter_gamma: float = 1.0

    # —— 冻结教师全局 token / raw token-mean teacher-anchor regression（RTA mean）——
    # §2.2.30：g = LN(R t_pooler)，R 为固定共享 JL 投影；只服务样本级对齐锚点。
    teacher_global_token: bool = False
    teacher_global_token_seed: int = 20261211
    # §2.2.226 raw token-mean teacher-anchor regression：干净 token 均值回归到
    # 固定 JL-LN 教师 g；依赖 teacher_global_token=True；默认 0 不改变旧路径。
    raw_teacher_mean_weight: float = 0.0
    # §2.2.271 TGC-RTA：RTA 目标 g 按冻结教师目标共同均值因果中心化（g - μ_g）；
    # 仅 raw_teacher_mean_weight>0 时生效，与 z_output_center 互斥。
    raw_teacher_mean_target_center: bool = True
    raw_teacher_mean_target_center_window: int = 200

    # —— §2.2.227 SAP：冻结塔原始 hidden token 上训练单查询注意力池化 ——
    # 得到语义池化 token m；用 z_i = m + (u_i - mean u) 替换旧样本均值通道。
    # 依赖冻结 SigLIP2 双塔、native_text_no_mask 与 RTA 监督；默认关。
    semantic_pool_token: bool = False
    semantic_pool_lr_scale: float = 1.0
    # Stage 1 候选：非 RTA 损失看到 detached `_sem`，仅 RTA 使用 attached `_sem`
    # 反传到 semantic_pool；默认关。
    semantic_pool_stopgrad_non_rta: bool = False

    # —— DEV §2.2.307/§2.2.308/§2.2.309 PGSA-NRS：可预测性门控光斑对齐 + 噪声参考软收缩 ——
    # 默认关闭；开启后只增加 EMA 统计 buffer（无新参数、无量化瓶颈），按 B=1 可更新。
    pgsa_nrs_enabled: bool = False
    pgsa_nrs_align_weight: float = 0.0
    pgsa_nrs_noise_weight: float = 0.0
    pgsa_nrs_gate_c: float = 1.0
    pgsa_nrs_lambda: float = 0.0
    pgsa_nrs_anneal_steps: int = 0
    pgsa_nrs_ema_decay: float = 0.95
    pgsa_nrs_gamma: float = 2.0
    pgsa_nrs_gate_ema_beta: float = 0.9
    pgsa_nrs_semantic_rank: int = 16
    pgsa_nrs_noise_rank: int = 8
    pgsa_nrs_update_every: int = 10
    # Fiber-preserving extensions (opt-in; default 0 keeps legacy shrink path
    # bitwise unchanged): match/floor noise-share and penalize semantic-fiber
    # coupling proxy (documented in docs/z-spt-submersion-noise-session.md).
    pgsa_nrs_fiber_target_weight: float = 0.0
    pgsa_nrs_fiber_target_share: float = 0.05
    pgsa_nrs_fiber_noncollapse_weight: float = 0.0
    pgsa_nrs_fiber_floor_share: float = 0.02
    pgsa_nrs_coupling_weight: float = 0.0
    # Stop-grad fiber share 自标定（opt-in；默认关闭保持常数 target/floor）：
    # 参考 EMA 正下界 clamp，有效 target=max(ref, floor) 保证 target≥floor。
    pgsa_nrs_fiber_calibrate_enabled: bool = False
    pgsa_nrs_fiber_calibrate_decay: float = 0.95
    pgsa_nrs_fiber_calibrate_min_share: float = 0.02
    # Definition E0 endogenous metric head (opt-in; default off/identity).
    pgsa_nrs_metric_head_enabled: bool = False
    pgsa_nrs_metric_head_hidden: int = 32
    pgsa_nrs_metric_head_cond_max: float = 100.0
    pgsa_nrs_metric_head_stopgrad_inputs: bool = True
    # Shared-noise semantic invariance (opt-in; default off).
    pgsa_nrs_invariance_weight: float = 0.0
    pgsa_nrs_invariance_noise_scale: float = 0.1
    pgsa_nrs_invariance_stopgrad_target: bool = True
    pgsa_nrs_invariance_mse_weight: float = 1.0
    pgsa_nrs_invariance_cos_weight: float = 1.0
    pgsa_nrs_invariance_image_weight: float = 1.0
    pgsa_nrs_invariance_text_weight: float = 1.0
    pgsa_nrs_invariance_text_logit_weight: float = 0.1
    # Deterministic modality-internal shared noise across paired/repeated calls (opt-in).
    pgsa_nrs_invariance_shared_noise: bool = False
    pgsa_nrs_invariance_shared_noise_seed: int = 20261229

    # —— DEV §2.2.312 PSO-Loss v1（A1a：仅共享 CE 软熵增益加权；默认关闭）——
    # 权重来自冻结离线 manifest（按 image_path 对齐 semantic content 位置），
    # 归一化权重 ã=min(p_cross/ā, w_max)；残差 stop-grad 属完整 A1，A1a 不启用。
    predictability_stratified_loss: bool = False
    predictability_weights_manifest: str = ""
    predictability_manifest_sha: str = ""
    predictability_shared_weight: float = 0.5
    predictability_weight_cap: float = 10.0
    predictability_cross_target_mode: str = "dense_all_mask"
    predictability_apply_modalities: str = "text"
    predictability_apply_jepa: bool = False
    predictability_residual_stopgrad: bool = False

    # —— DEV §2.2.314 文本补全任务（prefix→suffix，opt-in；默认关闭）——
    # query 由 txt 把 suffix content 位替换为 mask_id 构造，CE 只在 suffix 位计；
    # 复用 text_online/text_decoder，不新增参数；权重 w 乘在总损失上。
    text_comp_weight: float = 0.0
    text_comp_ratio: float = 0.5
    # DEV §2.2.323：>=0 时 text_comp 以该分隔 token 后的内容为 suffix（T2T rewrite），-1=ratio。
    text_comp_split_token_id: int = -1
    # DEV §2.2.326：rewrite 分支对 text_decoder 参数 stop-grad（仅 encoder 学 rewrite）。
    t2t_freeze_rewrite_decoder: bool = False
    # DEV §2.2.327：rewrite 分支零初始化残差适配器（仅 adapter 更新，隔离 encoder/decoder）。
    t2t_rewrite_adapter: bool = False
    # DEV §2.2.328：双 caption 样本同时保留主视图 ratio text_comp（恢复标准频率 100%）。
    t2t_keep_primary_text_comp: bool = False
    # DEV §2.2.330：无提示词 I2T 辅助（移除 condition prompt token 后全 mask cross_text CE）。
    cross_text_no_prompt_weight: float = 0.0
    # DEV §2.2.332 SMI：共享语义读出上的 style/meta 反事实不变性（同图 base/style/meta
    # 配对、stop-grad anchor、detail 配对排除；B=1 可估，无 batch 统计）。默认 0=关闭。
    style_meta_invariance_weight: float = 0.0
    # DEV §2.2.332 (f) 几何修复（opt-in；全部默认 0 关闭，权重/阈值由新预注册固定）：
    # 冻结参考锚点 1-cos(q,q*)+beta*||q-q*||^2（q* 为首次激活时冻结 SAP 读出）；
    # 跨图像分离 hinge（历史 detached base FIFO 队列 Q，容量 K>=2，不足跳过）；
    # SAP 参数信任域 ||theta_SAP-theta_SAP*||^2；SMI 对 SAP 的 straight-through 梯度缩放。
    style_meta_invariance_ref_weight: float = 0.0
    style_meta_invariance_ref_beta: float = 0.02
    style_meta_invariance_sep_weight: float = 0.0
    style_meta_invariance_sep_margin: float = 0.1
    style_meta_invariance_queue_size: int = 0
    style_meta_invariance_trust_weight: float = 0.0
    style_meta_invariance_sap_grad_scale: float = 1.0

    # —— DEV §2.2.329 SPT 语义目标 + decoder 侧 fiber 细节流（opt-in；默认关闭）——
    # base 投影固定为无噪 SPT 目标 z*，细节噪声只在 decoder 侧 fiber 中流动；
    # flow 靠近语义纤维 F_{z*}，不经过无噪点 (z*, 0)。默认关闭时不建参数/不改旧路径。
    spt_fiber_decoder_enabled: bool = False
    spt_fiber_image_weight: float = 1.0
    spt_fiber_text_weight: float = 1.0
    spt_fiber_depth: int = 2
    spt_fiber_heads: int = 4
    spt_fiber_mlp_ratio: float = 2.0
    spt_fiber_use_adaln: bool = True
    spt_fiber_grad_checkpoint: bool = False
    spt_fiber_stopgrad_cond: bool = True
    spt_fiber_floor: float = 0.05
    spt_fiber_noncollapse_weight: float = 0.1
    spt_fiber_steps: int = 10
    # 速度场瓶颈宽度（0=旧全宽路径；>0 时经 in/out 线性投影降参，identity fiber 不变）。
    spt_fiber_velocity_dim: int = 0
    # 直接残差端点重构辅助权重（0=仅 CFM；>0 同时给 linear readout head 梯度）。
    spt_fiber_endpoint_weight: float = 0.0

    # —— DEV §2.2.333 SPT 闭式 OU 平稳高斯图像纤维头（opt-in；默认关闭）——
    # 预测图像 patch 残差 N(m(z*), diag v(z*))，高斯 NLL 训练、闭式采样；
    # 条件/目标 detach，不写回共享 Z；与 spt_fiber_decoder_enabled 互斥。
    spt_ou_fiber_enabled: bool = False
    spt_ou_fiber_image_weight: float = 1.0
    spt_ou_fiber_hidden: int = 128
    spt_ou_fiber_init_var: float = 1.0
    spt_ou_fiber_logvar_min: float = -8.0
    spt_ou_fiber_logvar_max: float = 4.0
    spt_ou_fiber_stopgrad_cond: bool = True

    # —— DEV §2.2.315 图像接地文本补全（grounded prefix→suffix，opt-in；默认关闭）——
    # 同 text_comp 的 query/suffix，但经 txt_from_img 读取干净图像 token img_tokens；
    # 复用 text_online/txt_from_img/text_decoder，不新增参数；权重 w_g 乘在总损失上。
    grounded_text_comp_weight: float = 0.0
    grounded_text_comp_ratio: float = 0.5

    # —— DEV §2.2.317 图像 masked-region 补全（I2I，opt-in；默认关闭）——
    # 随机块 mask 图像 patch → image_online(mask=...) → image_decoder → masked-region MSE；
    # 复用 image_online/image_decoder，不新增参数；权重 w 乘在总损失上。
    image_comp_weight: float = 0.0
    image_comp_ratio: float = 0.5

    # —— C103/DEV §2.2.16-c103：等权 masked sequence mean 的前缀窗口 PR 铰链 ——
    pooled_mean_pr_weight: float = 0.0
    pooled_mean_pr_eps: float = 1e-12
    # C127：跨 optimizer step 的 detached 序列均值精确行 FIFO（0=step 内前缀）。
    pooled_mean_pr_memory_capacity: int = 0
    pooled_mean_pr_memory_max_age: int = 0
    # 秩守卫：r=min(d,G-1)，可只约束单侧；0/"both" 保持旧路径。
    pooled_mean_pr_target_r: int = 0
    pooled_mean_pr_side: str = "both"
    # DEV (10s)：EMA 谱守卫（0=旧窗口版）。
    pooled_mean_pr_ema_beta: float = 0.0

    # —— DEV §4.1.14 SPT：无噪 Z 内状态路径输运（默认关闭；不改默认路径/不建参数）——
    # 开启后跨模态文本 Z 由 SPTStatePath 生成：z_{k+1}=z_k+Δ_k v(z_k,c,k)，c 为源 token；
    # 默认 auto 使用自动 z0 门控（§4.1.17）：query/reader 两状态逐样本凸组合；
    # spt_input_mode 人工模式默认关闭，query/reader 仅保留用于模型检测/对照。
    spt_enabled: bool = False
    spt_input_mode: str = "auto"  # auto（默认自动 z0 门控）| query/reader（仅模型检测用显式覆盖）
    spt_depth: int = 4               # LOOP 内每步串联的 TransformerBlock 层数（默认 4 层；仅 spt_enabled=True 生效）
    spt_max_steps: int = 4
    spt_steps: int = 0               # 0=用 max_steps；>0 固定 K（须 ≤max_steps）
    spt_mlp_ratio: float = 4.0
    spt_step_min: float = 0.05
    spt_step_max: float = 1.0
    # DEV §2.2.319：步长参数化；sigmoid=旧路径（默认），linear=delta=raw_step + 盒约束软惩罚。
    spt_step_param: str = "sigmoid"
    spt_step_box_penalty: float = 0.0
    spt_apply_img_cross: bool = False
    spt_stop_threshold: float = 0.5
    spt_gate_enabled: bool = True
    spt_gate_temperature: float = 1.0
    spt_gate_init_bias: float = 0.0
    spt_grad_checkpoint: bool = False
    spt_endpoint_weight: float = 0.0      # 仅提供 z_target/box 时生效（当前跨模态路径端点由 decoder CE 提供）
    spt_path_cost_weight: float = 0.0     # 总步长/步数代价（Σ Δ_k）
    spt_path_energy_weight: float = 0.0   # 离散路径能量（Σ 0.5·Δ_k·mean‖v_k‖²）
    spt_intermediate_weight: float = 0.0  # 过程标签监督权重（需要 intermediate_targets）
    spt_stop_weight: float = 0.0          # 停止头 BCE（需要 stop_target）
    spt_free_weight: float = 0.0          # 自由方向保持（需要 free_mask）
    spt_gate_weight: float = 0.0          # 门控 BCE（需要 gate_target 或 gate_residual_threshold）
    spt_gate_residual_threshold: float | None = None  # None/≤0 表示未设置
    spt_gate_margin: float = 0.0          # 残差伪标签阈值附近忽略带宽度（≥0）
    spt_id_weight: float = 0.0            # 恒等/closed 样本零位移正则（需要 gate_target 或 active_mask）
    # 两模态接口：PGSA-NRS GateBundle → SPT；默认全关，G_r=none 走 G_r=I 退化路径。
    spt_three_way_router: bool = False    # shared/private/free 三路 soft router（旧消融）
    spt_private_reader: bool = False      # 同模态私有上下文 c_private 的第二 reader（旧消融）
    spt_use_pgsa_bundle: bool = False     # 消费 PGSA-NRS 导出的 GateBundle（旧消融）
    spt_metric_mode: str = "none"         # none（G_r=I）| g_r（使用有效 metric）
    # DEV §2.2.311 目标接口：OnlineStats → 统一连续软调制（不预分角色，无 MoE）。
    spt_use_online_stats: bool = False
    spt_soft_mod_init_bias: float = 2.0

    # —— 实验性课程扩展（opt-in；默认关闭；实现见 training/optin/curriculum.py）——
    # trunk 课程模式（none/stream）在 training/curriculum.py 与 model/config.py；
    # 实验性课程模式注册在 opt-in 包，仅当此处非 "none" 时懒加载，默认不导入。
    curriculum_optin_mode: str = "none"

    # —— DEV §2.2.335 PSSD：decoder cross-attn 源通路 dropout（opt-in；默认关闭）——
    # 训练期按概率 p 仅把 text_decoder cross-attn 的 source_valid 置 False
    # （消息严格为 0、输出恒等；txt_from_img/SPT/reader 源输入不变）；评估/推理不动。
    # 采样用 (seed, step) 派生的独立 CPU Generator，两臂数据/掩码随机流对齐。
    decoder_crossattn_source_dropout_prob: float = 0.0

    # —— DEV §2.2.336 DSC：decoder cross-attn 错源 token 替换（opt-in；默认关闭）——
    # 训练期以概率 p 把 text_decoder cross-attn 源 token 整行替换为历史 FIFO 队列中的
    # 另一来源真实源 Z token 序列（valid 同步替换）；txt_from_img/SPT/reader 源输入、
    # 目标 query 与 CE 不变；评估/推理不动；队列非持久、无新增训练参数。
    decoder_crossattn_source_corrupt_prob: float = 0.0

    # —— DEV §2.2.337/§2.2.338 QCSR：final decoder SCA 查询条件化残差 logits（opt-in；默认关闭）——
    # logits = cos(q̂,k̂) + α·r；α=0 逐位旧路径，无新参数/state_dict 键；
    # 只在 decoder_source_cross_attn=True 且 qk_norm=cosine 生效。
    # mode: bounded_debias（默认，§2.2.338/A822 tanh_rms_debias，有界去范数）| raw（E077 旧路径）。
    decoder_cross_attn_source_dot_alpha: float = 0.0
    decoder_cross_attn_source_dot_mode: str = "bounded_debias"
    # DEV §2.2.339 QCSR-RR：有界注意力下源 token 值残差归一化读出 β
    # （m=m_attn+β·u，u=(m_attn-v̄)/max(RMS(...),eps)）；0=逐位旧路径，
    # >0 需要 source_dot_alpha>0 + qk_norm=cosine + bounded_debias；无新参数。
    decoder_cross_attn_source_resid_gain: float = 0.0
    # DEV §2.2.340 QCSR-VRA：value 残差语义对齐 logits γ（c_j=<q̂,δu_j>，
    # δu_j 为死区门后 L2 单位化的中心化 V 残差方向）；0=逐位旧路径，
    # >0 需 qk_norm=cosine；统一作用于 MLSR block SCA 与 final SCA；无新参数。
    decoder_cross_attn_value_resid_align_gain: float = 0.0
