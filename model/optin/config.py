"""opt-in 实验机制的配置字段（与默认主干分离；关闭实验时可直接删除）。"""

from dataclasses import dataclass


@dataclass
class OptInConfig:
    """opt-in 字段 mixin；由 model.config.MJEPAConfig 继承，默认值保持不变。"""

    text_embedding_init: str = "random"  # random|llada_pca；只初始化，不加载 LLaDA 主干。
    text_embedding_init_path: str = ""   # llada_pca 的 .pt（含 right/left_vectors/eigenvalues）。
    text_embedding_projection: str = "random_orthogonal"  # random_orthogonal|prefix；仅初始化坐标。
    # 图像前端：patch（单层卷积，冒烟）/ siglip2（LLaDA-V 前端：SigLIP-2 + MLP 投影 → 连续 Z）
    # 共享 SigLIP 前端投影（默认 False）：image/text 使用同一个冻结
    # patch_embed.proj。独立随机投影可各自旋转教师空间，破坏原生跨模态
    # 对齐；共享投影是归纳偏置，不是保距/保序定理，效果由探针判定。
    share_frontend_proj: bool = False
    # DEV §2.2.297 MT-LRA：冻结 SigLIP 图像连接器 token 输出上的零均值低秩残差
    # p'_t = p_t + A B (u_t - mean_t u_t)，A 固定 DCT 正交基、B 零初始化；
    # 0=关闭（不建模块、逐位旧路径）；>0 需 image_frontend=siglip2 且 rank<hidden_dim。
    image_connector_token_adapter_rank: int = 0
    # 前端投影类型：mlp=原两层 GELU（默认）；linear_iso=冻结线性等距
    # WᵀW=I，保留 SigLIP teacher 内积/跨模态 Gram（§2.2.23）。
    frontend_proj_kind: str = "mlp"  # mlp | linear_iso
    frontend_proj_seed: int = 20261211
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
    # DEV §2.2.154：学习式 pooled 帧。文本 pooled y 经线性 W 投到图像坐标，
    # 逐样本平方损失 E‖x − W y‖²/d（image 侧 stop-grad）。W 恒等初始化，
    # B=1 精确可算；推理时把 W 作用在文本 pooled Z 上（gauge 内化）。
    # 0=关闭（不建模块、逐位旧路径）。Lean G1–G3 已过（PooledFrame.lean）。
    pooled_frame_weight: float = 0.0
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
    cross_txt_q_adapter_ratio: float = 0.25
    cross_txt_q_adapter_beta: float = 0.9
    cross_txt_q_adapter_threshold: float = 0.5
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
    # DEV §2.2.219 D（默认 ce，等价旧路径）：ICB 方向目标可换正目标平方铰链。
    icb_objective: str = "ce"
    icb_hinge_margin: float = 0.5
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
    relational_metric_nce_tau: float = 0.07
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
    # §2.2.278 BL-TCA：有界残差泄漏教师对齐公共子空间双通道目标（共享锚
    # Q_k^T(g-μ_g) + 同模态私有 μ_pr，独立线性读出头，stop-grad、单位迹方差
    # 归一）。默认 weight=0 不建模块、不改变旧路径；basis/operator 仅在开启时
    # 校验并加载。alpha 默认值为 C841 校准 pack（rows[26832,27344)，OOF 基/
    # 固定算子）每模态每坐标目标方差，换基/算子时需显式重标定。
    raw_teacher_bltca_weight: float = 0.0
    raw_teacher_bltca_basis: str = ""
    raw_teacher_bltca_operator: str = ""
    raw_teacher_bltca_private_weight: float = 1.0
    raw_teacher_bltca_alpha_sh_image: float = 0.45070987939834595
    raw_teacher_bltca_alpha_sh_text: float = 0.4481216073036194
    raw_teacher_bltca_alpha_pr_image: float = 0.029894649982452393
    raw_teacher_bltca_alpha_pr_text: float = 0.014131796546280384
    # §2.2.279 OBDC：固定正交坐标分块双通道目标（P_s=Q_sQ_s^T、P_p=I-P_s，
    # 无共享/私有可学习读出头；共享目标 P_s g、私有目标 P_p μ_pr，C850 独立
    # 冻结探针 PASS）。默认 weight=0 不建模块、不改变旧路径；alpha 默认值为
    # C841 校准 pack（rows[26832,27344)）每坐标目标方差，pr 为 P_p 投影后互补
    # 坐标方差，换基/算子时需显式重标定。
    raw_teacher_obdc_weight: float = 0.0
    raw_teacher_obdc_loss_mode: str = "trace"
    # §2.2.282 BSP-SAP：semantic_pool_token 冻结塔 token 上的共享/私有双查询双头；
    # 默认 0（单查询旧路径不变）；仅在 OBDC euclidean + 附加语义/中心化配置下显式启用。
    raw_teacher_obdc_block_split_pool: int = 0
    # §2.2.283 CAS-BSP：私有块幅度因果 OLS 校准（默认 0 关闭；仅 BSP+E-OBDC 合法）。
    # warmup 以训练 loss/微批更新次数计（与 private_mean_count 同计数器）。
    raw_teacher_obdc_private_shrink: int = 0
    raw_teacher_obdc_private_shrink_warmup: int = 40
    raw_teacher_obdc_private_shrink_raw_loss: int = 0
    # §2.2.285 OGC/ZOC：DC-BSP 臂允许输出端因果 running-mean 去均值
    # （z_output_center=1）与目标规范中心化/BSP 块保持并存；默认 0=旧路径。
    raw_teacher_obdc_output_center: int = 0
    raw_teacher_obdc_basis: str = ""
    raw_teacher_obdc_operator: str = ""
    raw_teacher_obdc_private_weight: float = 1.0
    raw_teacher_obdc_alpha_sh_image: float = 0.45053377747535706
    raw_teacher_obdc_alpha_sh_text: float = 0.44794657826423645
    raw_teacher_obdc_alpha_pr_image: float = 0.02336377277970314
    raw_teacher_obdc_alpha_pr_text: float = 0.01773877441883087
    # §2.2.281 CD-NRD：条件 dropout 单条件共享预测器（opt-in；默认 weight=0
    # 不建模块、不改旧路径）。条件集合 S∈{∅,{m},{o},{m,o}} 分别对应无、同模态
    # masked 上下文、跨模态观测、联合；按样本抽取 S，跨模态条件可替换为 donor
    # （B>1 用同批其他行，B=1 用持久 donor 历史缓冲；无 donor 时回退为丢弃）。
    # 测量通道以 no_grad EMA 记录四条件风险与增量，仅作诊断，不驱动损失权重。
    raw_teacher_cdnrd_weight: float = 0.0
    raw_teacher_cdnrd_ema_beta: float = 0.05
    raw_teacher_cdnrd_seed: int = 20261222
    raw_teacher_cdnrd_p_empty: float = 0.25
    raw_teacher_cdnrd_p_m: float = 0.25
    raw_teacher_cdnrd_p_o: float = 0.25
    raw_teacher_cdnrd_p_j: float = 0.25
    raw_teacher_cdnrd_swap_prob: float = 0.25
    raw_teacher_cdnrd_donor_capacity: int = 64
    # §2.2.281 §11 B1-B4 阶段 3 学习进度软权重（默认关；开启后仅用历史慢/快
    # 干净风险 EMA 状态计算 detached 权重，公式见 Lean cdnrdSoftWeight）：
    # w_S = (wmin+wmax)/2 + ((wmax-wmin)/2)*((m_S-f_S)/(m_S+f_S+eps))。
    raw_teacher_cdnrd_soft_weight: int = 0
    raw_teacher_cdnrd_w_min: float = 0.5
    raw_teacher_cdnrd_w_max: float = 1.5
    raw_teacher_cdnrd_soft_eps: float = 0.25
    raw_teacher_cdnrd_fast_ema_beta: float = 0.20
    # §2.2.286 RTA-SP-CDNRD 变体 A（opt-in，默认 0 关闭）：总损失
    # L_RTA + λ w_S ℓ_S(sg(z), g; θ_h)，确定性循环 C=(m,o,j,∅)，
    # S_{t,r}=C[(t*g+r-1) mod 4]；变体 A 的 sg(z) 使 encoder 梯度等同于
    # TGC-RTA，辅助项只训练共享预测器 θ_h；本阶段 w_S≡1（要求 soft_weight=0）。
    # 干净四条件风险按 optimizer step 聚合测量，仅诊断且 stop-grad。
    # 预测器参数排除在 global grad-norm clip 之外；默认关闭不建模块。
    raw_teacher_cdnrd_rta_sp: int = 0
    raw_teacher_cdnrd_rta_sp_lambda: float = 0.0
    # §2.2.227 SAP：冻结塔原始 hidden token 上训练单查询注意力池化，得到语义
    # 池化 token m；用 z_i = m + (u_i - mean u) 替换旧样本均值通道（保留零和
    # 残差）。依赖冻结 SigLIP2 双塔、native_text_no_mask 与 RTA 监督；默认关。
    semantic_pool_token: bool = False
    semantic_pool_lr_scale: float = 1.0
    # §2.2.288 QLR-SAP：查询参数独立学习率倍率（相对 base_lr）。0 关闭（沿用
    # semantic_pool 组旧行为）；>0 时仅 `query*` 参数进入 `semantic_pool_query`
    # 组，lr=base_lr×scale，head/其余仍用 semantic_pool_lr_scale；不改结构/Z/损失。
    semantic_pool_query_lr_scale: float = 0.0
    # §2.2.289 RSRA（默认 False）：只把 jepa 的 img_from_txt/txt_from_img 两个
    # CrossModalReader 的 K/V 源按有效 token 去均值，注意力只读 Z=s+r 的零和残差；
    # decoder 直连源与 CE 源仍读完整 Z（含语义均值 s）；无新参数/state 键，关闭逐位不变。
    reader_source_residual: bool = False
    # §2.2.290 DSVR（默认 False）：仅把 decoder 直连 source cross-attention 的
    # value 按有效源 token 去均值；K/注意力权重不变，reader 与 CE 源仍读完整 Z。
    # 无新参数/state 键，关闭逐位不变。
    decoder_source_value_residual: bool = False
    # §2.2.291 DSKR（默认 False）：仅把 decoder 直连 source cross-attention 的
    # key 按有效源 token 去均值；V 仍读完整 Z，reader 与 CE 源不变；要求
    # qk_norm=cosine（none 下可证与完整 K 等价 no-op）。无新参数/state，关闭逐位不变。
    decoder_source_key_residual: bool = False
    # §2.2.292 LARM-SCA（默认 False）：decoder 直连 source cross-attention 每头
    # 引入 gate logit（sigmoid，初始化 0.5），对完整 K 路由与去均值残差 K 路由做
    # 凸混合；V 仍读完整 Z，任意混合系数下 V 均值系数恒为 1。要求 cosine qk；
    # 与 DSKR/DSVR/content_line/msg cap/bounded_linear 互斥；新增 heads 个参数。
    decoder_source_key_mix: bool = False
    # §2.2.293 CAG-SM（默认 False）：decoder 直连 source cross-attention 逐
    # token 余弦对齐门 g=2*sigmoid(a*cos(h,m)+b)，a=b=0 时精确恒等基线；仅缩放
    # out_proj 后消息幅度、不改 K/V/注意力权重；要求 cosine qk + bound_out_unit +
    # 固定 gate，与 DSVR/DSKR/LARM/content_line/msg cap/bounded_linear/
    # bound_out_norm 互斥；新增 2 个标量参数/1 个 state key。
    decoder_source_cos_gate: bool = False
    # DEV §2.2.296 CCOSF（默认 False）：decoder 直连 source cross-attention
    # 消息与固定 gate 之间插入逐 token 块对角正交帧 R(θ_t)，θ_t=<W,h_t>，
    # 新增 W∈R^{floor(d/2)×d} 零初始化、走 base lr 组；严格保范、W=0 恒等，
    # 关闭时不创建参数且旧路径逐位不变。guard 校准切片见 C892/预注册。
    decoder_source_orthogonal_frame: bool = False
    # Stage 1 候选：非 RTA 损失看到 detached `_sem`，仅 RTA 使用 attached
    # `_sem` 反传到 semantic_pool；默认关，不改变 C676 旧路径。
    semantic_pool_stopgrad_non_rta: bool = False
    # §2.2.287 CORE-MS：每模态零初始化 W_m，s⁺ = s + W_m c（c 为 core token
    # 均值），Z_i = sg(s⁺) + r_i；W=0 时严格退化为 ctrl。依赖 semantic_pool_token
    # 与 semantic_pool_stopgrad_non_rta；默认关。
    semantic_core_residual: bool = False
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
    # §2.2.119.7/§2.2.119.8：冻结共享读出。True 时把 shared+linear 头按对数
    # 等距谱重新初始化并置 requires_grad=False。可训练的共用端定帧力精确为零
    # （命题 A′，W'=W·R⁻¹ 逐位吸收）；冻结端对**相对**帧有力。proj_dim<dim 为
    # 子空间限制读出（S^⊥ 的私有内容不受该项约束），proj_dim=dim 为全空间
    # 度量读出；谱展布只决定各模式速率（§2.2.119.7 C3，§2.2.119.8）。
    # 默认关，逐位旧路径。
    sample_contrast_freeze_head: bool = False
    sample_contrast_head_condition: float = 10.0  # 冻结臂的 λmax/λmin = κ≥1
    sample_contrast_head_seed: int = 20261215
    # §2.2.52：共享槽读出（默认关闭）。K 个共享 query 的槽级对称 InfoNCE；
    # 队列保存历史 [K,d] 槽行。只有 crossattn 池化提供槽级输出。
    sample_pool_slot_weight: float = 0.0
    sample_pool_slot_queue: int = 256
    sample_pool_slot_min_queue: int = 32
    sample_pool_slot_temperature: float = 0.07
    sample_pool_slot_center: int = 1
    sample_pool_slot_var_weight: float = 0.0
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
    token_trace_norm_weight: float = 0.0  # 迹归一化相对谱集中惩罚；默认关闭，与幅度项并行。
    token_mpr_weight: float = 0.0         # 最小参与比铰链；PR>=r_cap 后零惩罚，DEV C5.3。
    token_mpr_r_cap: int = 32             # r=min(d,n-1,r_cap)；r<2 或零迹时 valid=0 且零旁路。
    token_mpr_eps: float = 1e-12
    token_corr_weight: float = 0.0       # 活跃维相关矩阵非对角均方；不处理死维/绝对方差。
    token_corr_var_eps: float = 1e-8      # 仅排除数值不可靠的零方差维，不是健康 std 阈值。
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
    # 按内容位置 q 跨 microbatch 中心化的 pooled 谱（dev §2.2.14.18 P8–P11）。
    # 使用 W/ν、ν=N-Q 与 r=min(d,ν)；rank-local、不入 M̄ checkpoint，默认 0。
    token_pos_spectral_weight: float = 0.0
    # DEV §2.2.11.9：统一 W/N 的固定目标 PR 铰链与可选逐维能量。
    # 两个分组可独立做单变量实验；nu<2 时 PR/能量均无当前组内梯度，精确旁路。
    token_within_pr_weight: float = 0.0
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
    # §2.2.111 池化谱带：跨样本协方差的迹保持收缩（目标 PR/d = target_pr）。
    # target_pr<=0 关闭（逐位旧行为）；开启后 pooled 读出经 (z-mu)M+mu。
    pooled_spectral_band_target: float = 0.0
    pooled_spectral_band_ridge_rel: float = 0.05
    pooled_spectral_band_beta: float = 0.0
    pooled_spectral_band_min_rows: int = 512
    pooled_spectral_band_solve_every: int = 25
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

    # —— 动作条件转移（DEV §2.2.123 / G1）：动力学定帧参考 F(z,a)，默认关闭 ——
    dynamics_gauge_enable: bool = False
    dynamics_gauge_kind: str = "linear"   # linear（z+(A-I)z+Ba）/ mlp（z+net([z,a_enc])）
    dynamics_gauge_action_dim: int = 0    # enable 时必须 > 0
    dynamics_gauge_hidden: int = 0        # mlp 隐层；0 => 4*dim
    # C161：图像输出空间的可选随机 patch flow；默认0=不创建分支、不改变旧 ImageDecoder。
    image_flow_weight: float = 0.0
    image_flow_sample_steps: int = 8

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

    # —— DEV §2.2.304 SBPT Stage 1（默认关闭；不改默认路径）——
    # 训练优化器步按确定性周期混入配对成员：同一 all-mask query 长度、同一受监督位置 p、
    # 不同目标 token/图像（B=1 + 偶数 grad_accum 时每 paired step 精确含整对）。
    # 只把跨模态文本 CE 的 loss_valid 掩到 p；模型/其他损失不变。
    sbpt_step_period: int = 0      # 0=关闭；周期 q（optimizer steps）
    sbpt_step_paired: int = 0      # 每周期 p 个 paired step；要求 0<p≤q
    sbpt_manifest: str = ""        # 配对 manifest JSON（encode_text add_special_tokens=False 口径）
    sbpt_parquet: str = ""         # 源 image/caption parquet 路径（按 manifest row 取图）
    # —— DEV §4.1.14 SPT：无噪 Z 内状态路径输运（默认关闭；不改默认路径/不建参数）——
    # 开启后跨模态文本 Z 由 SPTStatePath 生成：z_{k+1}=z_k+Δ_k v(z_k,c,k)，c 为源 token；
    # 默认 auto 使用自动 z0 门控（§4.1.17）：query/reader 两状态逐样本凸组合；
    # spt_input_mode 人工模式默认关闭，query/reader 仅保留用于模型检测/对照。
    # 默认 spt_enabled=False 时不创建模块、不解码/损失/state_dict 改动，旧路径逐位相同。
    spt_enabled: bool = False
    spt_input_mode: str = "auto"  # auto（默认自动 z0 门控）| query/reader（仅模型检测用显式覆盖）
    spt_depth: int = 4               # LOOP 内每步串联的 TransformerBlock 层数（默认 4 层；仅 spt_enabled=True 生效）
    spt_max_steps: int = 4
    spt_steps: int = 0               # 0=用 max_steps；>0 固定 K（须 ≤max_steps）
    spt_mlp_ratio: float = 4.0
    spt_step_min: float = 0.05
    spt_step_max: float = 1.0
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
