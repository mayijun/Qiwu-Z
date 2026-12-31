"""训练侧 opt-in CLI 参数与 build_config 关键字（默认关闭实验机制）。

2026-12-25 新分支清理后，仅保留新分支配方 / 0.3b_stream 仍在使用的 opt-in
参数：reader LIF q-adapter、teacher_global_token / RTA mean、SAP
semantic_pool_token、pooled_mean_pr、SPT 与课程扩展 hook。
关闭实验时可直接删除本文件中对应 add_argument 与 kwargs 片段。
"""


def add_optin_arguments(parser):
    """注册保留的 opt-in 实验 CLI 参数。"""
    # —— reader LIF q-adapter 参数 ——
    parser.add_argument("--cross-txt-q-adapter-ratio", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-beta", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-threshold", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-gamma", type=float, default=None)

    # —— 冻结教师全局 token / RTA mean ——
    parser.add_argument("--teacher-global-token", type=int, default=None,
                        help="§2.2.30：教师 pooler 固定投影全局 token（默认 0）")
    parser.add_argument("--teacher-global-token-seed", type=int, default=None,
                        help="全局 token 固定投影种子（默认 20261211）")
    parser.add_argument("--raw-teacher-mean-weight", type=float, default=None,
                        help="§2.2.226 raw token-mean teacher-anchor 权重（默认 0；需 teacher_global_token=1）")
    parser.add_argument("--raw-teacher-mean-target-center", type=int, choices=[0, 1], default=None,
                        help="§2.2.271 TGC-RTA：RTA 目标按冻结教师目标共同均值因果中心化（默认 1，仅 raw_teacher_mean_weight>0 生效；0 回退 full-g）")
    parser.add_argument("--raw-teacher-mean-target-center-window", type=int, default=None,
                        help="DEV §2.2.271 TGC-RTA 教师目标均值窗口（默认 200）")

    # —— SAP semantic_pool_token ——
    parser.add_argument("--semantic-pool-token", type=int, default=None,
                        help="§2.2.227 SAP 语义注意力池化均值通道开关（0/1，默认 0）")
    parser.add_argument("--semantic-pool-stopgrad-non-rta", type=int, default=None,
                        help="Stage 1：非 RTA 损失看到 detached 语义通道，仅 RTA 反传到 semantic_pool（0/1，默认 0）")
    parser.add_argument("--semantic-pool-lr-scale", type=float, default=None,
                        help="§2.2.227 SAP 参数 lr 倍率（默认 1.0）")

    # —— pooled_mean_pr（C103 / C127）——
    parser.add_argument("--pooled-mean-pr-weight", type=float, default=None,
                        help="C103：等权序列均值前缀窗口 PR 铰链；G<3/零迹旁路，默认0")
    parser.add_argument("--pooled-mean-pr-eps", type=float, default=None)
    parser.add_argument("--pooled-mean-pr-memory-capacity", type=int, default=None,
                        help="C127：跨step序列均值FIFO容量；0=旧step内前缀，仅单rank")
    parser.add_argument("--pooled-mean-pr-memory-max-age", type=int, default=None,
                        help="C127：历史行最大step年龄；0=不额外按年龄淘汰")
    parser.add_argument("--pooled-mean-pr-target-r", type=int, default=None,
                        help="DEV §2.2.119.4(10f)：固定 PR 目标 r；0=旧口径 min(d,G-1)")
    parser.add_argument("--pooled-mean-pr-side", default=None,
                        choices=["both", "image", "text"],
                        help="DEV §2.2.119.4(10f)：PR 守卫作用侧；默认 both")
    parser.add_argument("--pooled-mean-pr-ema-beta", type=float, default=None,
                        help="DEV (10s)：>0 时用跨 step EMA 二阶矩替代窗口谱；"
                             "β=1 且 cap=G 与窗口版逐位相同；默认 0=旧路径")

    # —— 课程扩展 hook ——
    parser.add_argument("--curriculum-optin-mode", choices=["none"], default=None,
                        help="实验性课程扩展模式（opt-in；默认 none；实现见 training/optin/curriculum.py）")

    # —— DEV §4.1.14 SPT：无噪 Z 内状态路径输运（opt-in，默认关闭/不改旧路径）——
    parser.add_argument("--spt-enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启 SPT 跨模态 Z 输运主干（默认 False：不建模块/不改前向与损失）")
    parser.add_argument("--spt-input-mode", choices=["auto", "query", "reader"],
                        default=None,
                        help="SPT 起点 z0：默认 auto（自动门控凸组合 query/reader Z，人工模式关闭）；"
                             "query/reader 仅保留用于模型检测/对照")
    parser.add_argument("--spt-depth", type=int, default=None)
    parser.add_argument("--spt-max-steps", type=int, default=None)
    parser.add_argument("--spt-steps", type=int, default=None,
                        help="固定 K；0 表示用 max_steps")
    parser.add_argument("--spt-mlp-ratio", type=float, default=None)
    parser.add_argument("--spt-step-min", type=float, default=None)
    parser.add_argument("--spt-step-max", type=float, default=None)
    parser.add_argument("--spt-step-param", choices=["sigmoid", "linear"], default=None,
                        help="DEV §2.2.319 步长参数化：sigmoid=旧路径（默认）；linear=delta=raw_step+盒惩罚")
    parser.add_argument("--spt-step-box-penalty", type=float, default=None,
                        help="DEV §2.2.319 线性步长盒约束软惩罚权重（默认 0）")
    parser.add_argument("--spt-apply-img-cross", action="store_true", default=None,
                        help="DEV §2.2.320 将同一 SPT 路径用于 T2I img_from_txt 跨模态路径（默认关）")
    parser.add_argument("--spt-stop-threshold", type=float, default=None)
    parser.add_argument("--spt-gate-enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--spt-gate-temperature", type=float, default=None)
    parser.add_argument("--spt-gate-init-bias", type=float, default=None)
    parser.add_argument("--spt-grad-checkpoint",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--spt-endpoint-weight", type=float, default=None)
    parser.add_argument("--spt-path-cost-weight", type=float, default=None)
    parser.add_argument("--spt-path-energy-weight", type=float, default=None)
    parser.add_argument("--spt-intermediate-weight", type=float, default=None)
    parser.add_argument("--spt-stop-weight", type=float, default=None)
    parser.add_argument("--spt-free-weight", type=float, default=None)
    parser.add_argument("--spt-gate-weight", type=float, default=None)
    parser.add_argument("--spt-gate-residual-threshold", type=float, default=None)
    parser.add_argument("--spt-gate-margin", type=float, default=None)
    parser.add_argument("--spt-id-weight", type=float, default=None)
    parser.add_argument("--spt-three-way-router",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启 shared/private/free 三路 soft router（默认 False）")
    parser.add_argument("--spt-private-reader",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启同模态私有上下文 c_private 的第二 reader（默认 False）")
    parser.add_argument("--spt-use-pgsa-bundle",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="消费 PGSA-NRS 导出的 GateBundle（默认 False）")
    parser.add_argument("--spt-metric-mode", choices=["none", "g_r"], default=None,
                        help="SPT 度量模式：none=G_r=I 退化路径（默认）；g_r=用有效 metric")
    parser.add_argument("--spt-use-online-stats",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.311 目标接口：消费 PGSA-NRS OnlineStats 的统一连续软调制（默认 False）")
    parser.add_argument("--spt-soft-mod-init-bias", type=float, default=None,
                        help="连续软调制头末层偏置初始化（默认 2.0）")
    # —— DEV §2.2.329 SPT 语义目标 + decoder 侧 fiber 细节流（opt-in，默认关闭）——
    parser.add_argument("--spt-fiber-decoder-enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="开启 SPT 语义目标 + decoder 侧 fiber 细节流（默认关闭）")
    parser.add_argument("--spt-fiber-image-weight", type=float, default=None,
                        help="图像 fiber 细节流损失权重（默认 1.0）")
    parser.add_argument("--spt-fiber-text-weight", type=float, default=None,
                        help="文本 fiber 细节流损失权重（默认 1.0）")
    parser.add_argument("--spt-fiber-depth", type=int, default=None)
    parser.add_argument("--spt-fiber-heads", type=int, default=None)
    parser.add_argument("--spt-fiber-mlp-ratio", type=float, default=None)
    parser.add_argument("--spt-fiber-use-adaln",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None)
    parser.add_argument("--spt-fiber-grad-checkpoint",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None)
    parser.add_argument("--spt-fiber-stopgrad-cond",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None)
    parser.add_argument("--spt-fiber-floor", type=float, default=None)
    parser.add_argument("--spt-fiber-noncollapse-weight", type=float, default=None)
    parser.add_argument("--spt-fiber-steps", type=int, default=None)
    parser.add_argument("--spt-fiber-velocity-dim", type=int, default=None,
                        help="fiber 速度场瓶颈宽度（0=旧全宽；如 64/128 降参）")
    parser.add_argument("--spt-fiber-endpoint-weight", type=float, default=None,
                        help="直接残差端点重构辅助损失权重（默认 0）")
    # —— DEV §2.2.333 SPT 闭式 OU 平稳高斯图像纤维头（opt-in，默认关闭）——
    parser.add_argument("--spt-ou-fiber-enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="开启 SPT 闭式 OU 平稳高斯图像纤维头（默认关闭）")
    parser.add_argument("--spt-ou-fiber-image-weight", type=float, default=None,
                        help="图像 OU 纤维头高斯 NLL 权重（默认 1.0）")
    parser.add_argument("--spt-ou-fiber-hidden", type=int, default=None,
                        help="OU 纤维头隐藏宽度（默认 128）")
    parser.add_argument("--spt-ou-fiber-init-var", type=float, default=None,
                        help="logvar 头偏置初始方差（默认 1.0）")
    parser.add_argument("--spt-ou-fiber-logvar-min", type=float, default=None,
                        help="logvar clamp 下界（默认 -8）")
    parser.add_argument("--spt-ou-fiber-logvar-max", type=float, default=None,
                        help="logvar clamp 上界（默认 4）")
    parser.add_argument("--spt-ou-fiber-stopgrad-cond",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="OU 纤维条件/目标 stop-grad（默认 1）")

    # —— DEV §2.2.307/§2.2.308/§2.2.309 PGSA-NRS（opt-in，默认关闭/不改旧路径）——
    parser.add_argument("--pgsa-nrs-enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启 PGSA-NRS 可预测性门控对齐 + 噪声参考软收缩（默认 False）")
    parser.add_argument("--pgsa-nrs-align-weight", type=float, default=None,
                        help="PGSA-NRS gated anchor alignment 权重（默认 0）")
    parser.add_argument("--pgsa-nrs-noise-weight", type=float, default=None,
                        help="PGSA-NRS residual noise shrink 权重（默认 0）")
    parser.add_argument("--pgsa-nrs-gate-c", type=float, default=None,
                        help="可预测性门满权重尺度 c（默认 1.0）")
    parser.add_argument("--pgsa-nrs-lambda", type=float, default=None,
                        help="软收缩强度 λ∈[0,1]（默认 0）")
    parser.add_argument("--pgsa-nrs-anneal-steps", type=int, default=None,
                        help="相对本轮 start_step 的线性退火步数；0=不启用退火（默认 0）")
    parser.add_argument("--pgsa-nrs-ema-decay", type=float, default=None)
    parser.add_argument("--pgsa-nrs-gamma", type=float, default=None,
                        help="Kish 校正岭门控 γ：λ=γ·tr(C_ii)/n_eff（默认 2.0）")
    parser.add_argument("--pgsa-nrs-gate-ema-beta", type=float, default=None)
    parser.add_argument("--pgsa-nrs-semantic-rank", type=int, default=None)
    parser.add_argument("--pgsa-nrs-noise-rank", type=int, default=None)
    parser.add_argument("--pgsa-nrs-update-every", type=int, default=None)
    parser.add_argument("--pgsa-nrs-fiber-target-weight", type=float, default=None,
                        help="PGSA-NRS fiber noise-share 目标匹配权重（默认 0，关闭）")
    parser.add_argument("--pgsa-nrs-fiber-target-share", type=float, default=None,
                        help="PGSA-NRS fiber noise-share 目标值（默认 0.05，仅权重>0 生效）")
    parser.add_argument("--pgsa-nrs-fiber-noncollapse-weight", type=float, default=None,
                        help="PGSA-NRS fiber 非塌缩下界惩罚权重（默认 0，关闭）")
    parser.add_argument("--pgsa-nrs-fiber-floor-share", type=float, default=None,
                        help="PGSA-NRS fiber noise-share 下界（默认 0.02）")
    parser.add_argument("--pgsa-nrs-coupling-weight", type=float, default=None,
                        help="PGSA-NRS semantic-fiber 耦合代理惩罚权重（默认 0，关闭）")
    parser.add_argument("--pgsa-nrs-fiber-calibrate-enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="开启 stop-grad fiber share EMA 自标定（默认关闭）")
    parser.add_argument("--pgsa-nrs-fiber-calibrate-decay", type=float,
                        default=None,
                        help="fiber share 参考 EMA decay（默认 0.95）")
    parser.add_argument("--pgsa-nrs-fiber-calibrate-min-share", type=float,
                        default=None,
                        help="fiber share 参考正下界锚（默认 0.02，必须 >0 当开启）")
    parser.add_argument("--pgsa-nrs-metric-head-enabled", action="store_true",
                        default=None,
                        help="启用定义 E0 的内生 G_theta 学习头（默认关闭）")
    parser.add_argument("--pgsa-nrs-metric-head-hidden", type=int, default=None,
                        help="G_theta 学习头隐藏维度（默认 32）")
    parser.add_argument("--pgsa-nrs-metric-head-cond-max", type=float, default=None,
                        help="G_theta 条件数上界（默认 100，必须 >1）")
    parser.add_argument("--pgsa-nrs-metric-head-no-stopgrad", action="store_true",
                        default=False,
                        help="G_theta 头输入不 stop-grad（默认 stop-grad）")
    parser.add_argument("--pgsa-nrs-invariance-weight", type=float, default=None,
                        help="共享噪声语义不变性损失权重（默认 0，关闭）")
    parser.add_argument("--pgsa-nrs-invariance-noise-scale", type=float, default=None,
                        help="共享噪声注入 fiber 的尺度（默认 0.1）")
    parser.add_argument("--pgsa-nrs-invariance-no-stopgrad-target",
                        action="store_true", default=False,
                        help="不变性损失目标 anchor 不 stop-grad")
    parser.add_argument("--pgsa-nrs-invariance-mse-weight", type=float, default=None,
                        help="不变性损失 MSE 分量权重（默认 1.0）")
    parser.add_argument("--pgsa-nrs-invariance-cos-weight", type=float, default=None,
                        help="不变性损失 cosine 分量权重（默认 1.0）")
    parser.add_argument("--pgsa-nrs-invariance-image-weight", type=float, default=None,
                        help="不变性损失图像往返分支权重（默认 1.0）")
    parser.add_argument("--pgsa-nrs-invariance-text-weight", type=float, default=None,
                        help="不变性损失文本往返分支权重（默认 1.0）")
    parser.add_argument("--pgsa-nrs-invariance-text-logit-weight", type=float, default=None,
                        help="文本分支 decoder logits KL 权重（默认 0.1）")
    parser.add_argument("--pgsa-nrs-invariance-shared-noise",
                        action="store_true", default=None,
                        help="配对/重复调用间使用确定性模态内共享噪声（默认关闭）")
    parser.add_argument("--pgsa-nrs-invariance-shared-noise-seed", type=int,
                        default=None,
                        help="确定性共享噪声基础种子（默认 20261229）")

    # —— DEV §2.2.312 PSO-Loss v1 A1a（仅共享 CE 加权；默认关闭）——
    parser.add_argument("--predictability-stratified-loss",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启 PSO-Loss A1a 共享 CE 软熵增益加权（默认 False）")
    parser.add_argument("--predictability-weights-manifest", default=None,
                        help="冻结离线权重 manifest 路径（pso-weights/v1）")
    parser.add_argument("--predictability-manifest-sha", default=None,
                        help="可选 manifest SHA256；提供时加载校验")
    parser.add_argument("--predictability-shared-weight", type=float, default=None,
                        help="PSO 共享 CE 损失权重 λ_s（默认 0.5）")
    parser.add_argument("--predictability-weight-cap", type=float, default=None,
                        help="归一化权重上界 w_max（默认 10.0）")
    parser.add_argument("--predictability-cross-target-mode", choices=["dense_all_mask"],
                        default=None, help="跨模态 CE 目标模式；A1a 仅支持 dense_all_mask")
    parser.add_argument("--predictability-apply-modalities", choices=["text"],
                        default=None, help="阶段 1 仅 text")
    parser.add_argument("--predictability-apply-jepa",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="阶段 1 必须为 0（JEPA 侧留待阶段 2）")
    parser.add_argument("--predictability-residual-stopgrad",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="A1a 必须为 0；完整 A1 残差 stop-grad 另立实现")
    # —— DEV §2.2.314 文本补全任务（prefix→suffix，默认关闭）——
    parser.add_argument("--text-comp-weight", type=float, default=None,
                        help="文本 prefix→suffix 补全任务损失权重（默认 0=关闭）")
    parser.add_argument("--text-comp-ratio", type=float, default=None,
                        help="可见前缀占 content token 比例（默认 0.5）")
    parser.add_argument("--text-comp-split-token-id", type=int, default=None,
                        help="DEV §2.2.323：text_comp 分隔 token id（>=0 mask 其后 token；-1=ratio）")
    parser.add_argument("--t2t-freeze-rewrite-decoder", action="store_true", default=None,
                        help="DEV §2.2.326：rewrite 分支对 text_decoder 参数 stop-grad")
    parser.add_argument("--t2t-rewrite-adapter", action="store_true", default=None,
                        help="DEV §2.2.327：rewrite 分支零初始化残差适配器（仅 adapter 更新）")
    parser.add_argument("--t2t-keep-primary-text-comp", action="store_true", default=None,
                        help="DEV §2.2.328：双 caption 样本同时保留主视图 ratio text_comp")
    parser.add_argument("--cross-text-no-prompt-weight", type=float, default=None,
                        help="DEV §2.2.330：无提示词 I2T 辅助损失权重（默认 0 关闭）")
    # —— DEV §2.2.332 共享语义读出 style/meta 反事实不变性（默认关闭）——
    parser.add_argument("--style-meta-invariance-weight", type=float, default=None,
                        help="DEV §2.2.332：style/meta 反事实不变性损失权重（默认 0 关闭）")
    # DEV §2.2.332 (f) 几何修复（opt-in；默认关闭/无操作）
    parser.add_argument("--style-meta-invariance-ref-weight", type=float, default=None,
                        help="DEV §2.2.332 (f)：冻结参考锚点权重 λ_ref（默认 0 关闭）")
    parser.add_argument("--style-meta-invariance-ref-beta", type=float, default=None,
                        help="DEV §2.2.332 (f)：参考锚点 MSE 系数 β（默认 0.02）")
    parser.add_argument("--style-meta-invariance-sep-weight", type=float, default=None,
                        help="DEV §2.2.332 (f)：跨图像分离 hinge 权重 λ_sep（默认 0 关闭）")
    parser.add_argument("--style-meta-invariance-sep-margin", type=float, default=None,
                        help="DEV §2.2.332 (f)：分离 hinge margin m（默认 0.1）")
    parser.add_argument("--style-meta-invariance-queue-size", type=int, default=None,
                        help="DEV §2.2.332 (f)：历史 detached base q 队列容量 K（默认 0）")
    parser.add_argument("--style-meta-invariance-trust-weight", type=float, default=None,
                        help="DEV §2.2.332 (f)：SAP 参数信任域权重 λ_tr（默认 0 关闭）")
    parser.add_argument("--style-meta-invariance-sap-grad-scale", type=float, default=None,
                        help="DEV §2.2.332 (f)：SMI→SAP straight-through 梯度缩放（默认 1.0）")
    # —— DEV §2.2.335 PSSD decoder cross-attn 源通路 dropout（默认关闭）——
    parser.add_argument("--decoder-crossattn-source-dropout-prob", type=float,
                        default=None,
                        help="DEV §2.2.335：训练期仅屏蔽 decoder cross-attn 源通路概率 p（默认 0 关闭）")
    # —— DEV §2.2.336 DSC decoder cross-attn 错源 token 替换（默认关闭）——
    parser.add_argument("--decoder-crossattn-source-corrupt-prob", type=float,
                        default=None,
                        help="DEV §2.2.336：训练期把 decoder cross-attn 源 token 替换为历史错源的概率 p（默认 0 关闭）")
    # —— DEV §2.2.337 QCSR final decoder source cross-attn 残差 logits（默认关闭）——
    parser.add_argument("--decoder-crossattn-source-dot-alpha",
                        dest="decoder_cross_attn_source_dot_alpha",
                        type=float, default=None,
                        help="DEV §2.2.337/§2.2.338：final decoder SCA logits 叠加 α·r 残差通道（默认 0 关闭）")
    parser.add_argument("--decoder-crossattn-source-dot-mode",
                        dest="decoder_cross_attn_source_dot_mode",
                        type=str, default=None,
                        choices=("raw", "bounded_debias"),
                        help="DEV §2.2.338：残差通道模式 raw（E077 旧路径）| bounded_debias（默认有界去范数）")
    parser.add_argument("--decoder-crossattn-source-resid-gain",
                        dest="decoder_cross_attn_source_resid_gain",
                        type=float, default=None,
                        help="DEV §2.2.339 QCSR-RR：有界注意力下源 token 值残差归一化读出增益 β（默认 0 关闭；>0 需 α>0+cosine+bounded_debias）")
    parser.add_argument("--decoder-crossattn-value-resid-align-gain",
                        dest="decoder_cross_attn_value_resid_align_gain",
                        type=float, default=None,
                        help="DEV §2.2.341 QCSR-VRA：value 残差语义对齐 logits 增益 γ（默认 0 关闭；>0 需 cosine，作用于 block+final SCA）")
    # —— DEV §2.2.315 图像接地文本补全任务（grounded prefix→suffix，默认关闭）——
    parser.add_argument("--grounded-text-comp-weight", type=float, default=None,
                        help="图像接地 prefix→suffix 补全损失权重（默认 0=关闭）")
    parser.add_argument("--grounded-text-comp-ratio", type=float, default=None,
                        help="图像接地补全可见前缀占 content token 比例（默认 0.5）")
    # —— DEV §2.2.317 图像 masked-region 补全（I2I，默认关闭）——
    parser.add_argument("--image-comp-weight", type=float, default=None,
                        help="图像 masked-region 补全任务损失权重（默认 0=关闭）")
    parser.add_argument("--image-comp-ratio", type=float, default=None,
                        help="图像块 mask 比例（默认 0.5）")


def optin_config_kwargs(args, _scon_ids=(), _scon_prior=(), _scon_bias=(), _wp_holdout=()):
    """返回保留的 opt-in MJEPAConfig 字段关键字参数。"""
    return dict(
        cross_txt_q_adapter_ratio=args.cross_txt_q_adapter_ratio,
        cross_txt_q_adapter_beta=args.cross_txt_q_adapter_beta,
        cross_txt_q_adapter_threshold=args.cross_txt_q_adapter_threshold,
        cross_txt_q_adapter_gamma=args.cross_txt_q_adapter_gamma,
        teacher_global_token=args.teacher_global_token,
        teacher_global_token_seed=args.teacher_global_token_seed,
        raw_teacher_mean_weight=args.raw_teacher_mean_weight,
        raw_teacher_mean_target_center=(
            None if args.raw_teacher_mean_target_center is None
            else bool(args.raw_teacher_mean_target_center)),
        raw_teacher_mean_target_center_window=(
            args.raw_teacher_mean_target_center_window),
        semantic_pool_token=(None if args.semantic_pool_token is None
                             else bool(args.semantic_pool_token)),
        semantic_pool_stopgrad_non_rta=(
            None if args.semantic_pool_stopgrad_non_rta is None
            else bool(args.semantic_pool_stopgrad_non_rta)),
        semantic_pool_lr_scale=args.semantic_pool_lr_scale,
        pooled_mean_pr_weight=args.pooled_mean_pr_weight,
        pooled_mean_pr_eps=args.pooled_mean_pr_eps,
        pooled_mean_pr_memory_capacity=args.pooled_mean_pr_memory_capacity,
        pooled_mean_pr_memory_max_age=args.pooled_mean_pr_memory_max_age,
        pooled_mean_pr_target_r=args.pooled_mean_pr_target_r,
        pooled_mean_pr_ema_beta=args.pooled_mean_pr_ema_beta,
        pooled_mean_pr_side=args.pooled_mean_pr_side,
        curriculum_optin_mode=args.curriculum_optin_mode,
        # DEV §4.1.14 SPT（默认关闭）
        spt_enabled=(None if getattr(args, "spt_enabled", None) is None
                     else bool(args.spt_enabled)),
        spt_input_mode=getattr(args, "spt_input_mode", None),
        spt_depth=getattr(args, "spt_depth", None),
        spt_max_steps=getattr(args, "spt_max_steps", None),
        spt_steps=getattr(args, "spt_steps", None),
        spt_mlp_ratio=getattr(args, "spt_mlp_ratio", None),
        spt_step_min=getattr(args, "spt_step_min", None),
        spt_step_max=getattr(args, "spt_step_max", None),
        spt_step_param=getattr(args, "spt_step_param", None),
        spt_step_box_penalty=getattr(args, "spt_step_box_penalty", None),
        spt_apply_img_cross=getattr(args, "spt_apply_img_cross", None),
        spt_stop_threshold=getattr(args, "spt_stop_threshold", None),
        spt_gate_enabled=(None if getattr(args, "spt_gate_enabled", None) is None
                          else bool(args.spt_gate_enabled)),
        spt_gate_temperature=getattr(args, "spt_gate_temperature", None),
        spt_gate_init_bias=getattr(args, "spt_gate_init_bias", None),
        spt_grad_checkpoint=(None if getattr(args, "spt_grad_checkpoint", None) is None
                             else bool(args.spt_grad_checkpoint)),
        spt_endpoint_weight=getattr(args, "spt_endpoint_weight", None),
        spt_path_cost_weight=getattr(args, "spt_path_cost_weight", None),
        spt_path_energy_weight=getattr(args, "spt_path_energy_weight", None),
        spt_intermediate_weight=getattr(args, "spt_intermediate_weight", None),
        spt_stop_weight=getattr(args, "spt_stop_weight", None),
        spt_free_weight=getattr(args, "spt_free_weight", None),
        spt_gate_weight=getattr(args, "spt_gate_weight", None),
        spt_gate_residual_threshold=getattr(args, "spt_gate_residual_threshold", None),
        spt_gate_margin=getattr(args, "spt_gate_margin", None),
        spt_id_weight=getattr(args, "spt_id_weight", None),
        spt_three_way_router=(
            None if getattr(args, "spt_three_way_router", None) is None
            else bool(args.spt_three_way_router)),
        spt_private_reader=(
            None if getattr(args, "spt_private_reader", None) is None
            else bool(args.spt_private_reader)),
        spt_use_pgsa_bundle=(
            None if getattr(args, "spt_use_pgsa_bundle", None) is None
            else bool(args.spt_use_pgsa_bundle)),
        spt_metric_mode=getattr(args, "spt_metric_mode", None),
        spt_use_online_stats=(
            None if getattr(args, "spt_use_online_stats", None) is None
            else bool(args.spt_use_online_stats)),
        spt_soft_mod_init_bias=getattr(args, "spt_soft_mod_init_bias", None),
        # DEV §2.2.329 SPT 语义目标 + decoder 侧 fiber 细节流（默认关闭）
        spt_fiber_decoder_enabled=(
            None if getattr(args, "spt_fiber_decoder_enabled", None) is None
            else bool(args.spt_fiber_decoder_enabled)),
        spt_fiber_image_weight=getattr(
            args, "spt_fiber_image_weight", None),
        spt_fiber_text_weight=getattr(args, "spt_fiber_text_weight", None),
        spt_fiber_depth=getattr(args, "spt_fiber_depth", None),
        spt_fiber_heads=getattr(args, "spt_fiber_heads", None),
        spt_fiber_mlp_ratio=getattr(args, "spt_fiber_mlp_ratio", None),
        spt_fiber_use_adaln=(
            None if getattr(args, "spt_fiber_use_adaln", None) is None
            else bool(args.spt_fiber_use_adaln)),
        spt_fiber_grad_checkpoint=(
            None if getattr(args, "spt_fiber_grad_checkpoint", None) is None
            else bool(args.spt_fiber_grad_checkpoint)),
        spt_fiber_stopgrad_cond=(
            None if getattr(args, "spt_fiber_stopgrad_cond", None) is None
            else bool(args.spt_fiber_stopgrad_cond)),
        spt_fiber_floor=getattr(args, "spt_fiber_floor", None),
        spt_fiber_noncollapse_weight=getattr(
            args, "spt_fiber_noncollapse_weight", None),
        spt_fiber_steps=getattr(args, "spt_fiber_steps", None),
        spt_fiber_velocity_dim=getattr(args, "spt_fiber_velocity_dim", None),
        spt_fiber_endpoint_weight=getattr(args, "spt_fiber_endpoint_weight", None),
        # DEV §2.2.333 SPT 闭式 OU 平稳高斯纤维头（默认关闭）
        spt_ou_fiber_enabled=(
            None if getattr(args, "spt_ou_fiber_enabled", None) is None
            else bool(args.spt_ou_fiber_enabled)),
        spt_ou_fiber_image_weight=getattr(
            args, "spt_ou_fiber_image_weight", None),
        spt_ou_fiber_hidden=getattr(args, "spt_ou_fiber_hidden", None),
        spt_ou_fiber_init_var=getattr(args, "spt_ou_fiber_init_var", None),
        spt_ou_fiber_logvar_min=getattr(
            args, "spt_ou_fiber_logvar_min", None),
        spt_ou_fiber_logvar_max=getattr(
            args, "spt_ou_fiber_logvar_max", None),
        spt_ou_fiber_stopgrad_cond=(
            None if getattr(args, "spt_ou_fiber_stopgrad_cond", None) is None
            else bool(args.spt_ou_fiber_stopgrad_cond)),
        # DEV §2.2.307/§2.2.308/§2.2.309 PGSA-NRS（默认关闭）
        pgsa_nrs_enabled=(None if getattr(args, "pgsa_nrs_enabled", None) is None
                          else bool(args.pgsa_nrs_enabled)),
        pgsa_nrs_align_weight=getattr(args, "pgsa_nrs_align_weight", None),
        pgsa_nrs_noise_weight=getattr(args, "pgsa_nrs_noise_weight", None),
        pgsa_nrs_gate_c=getattr(args, "pgsa_nrs_gate_c", None),
        pgsa_nrs_lambda=getattr(args, "pgsa_nrs_lambda", None),
        pgsa_nrs_anneal_steps=getattr(args, "pgsa_nrs_anneal_steps", None),
        pgsa_nrs_ema_decay=getattr(args, "pgsa_nrs_ema_decay", None),
        pgsa_nrs_gamma=getattr(args, "pgsa_nrs_gamma", None),
        pgsa_nrs_gate_ema_beta=getattr(args, "pgsa_nrs_gate_ema_beta", None),
        pgsa_nrs_semantic_rank=getattr(args, "pgsa_nrs_semantic_rank", None),
        pgsa_nrs_noise_rank=getattr(args, "pgsa_nrs_noise_rank", None),
        pgsa_nrs_update_every=getattr(args, "pgsa_nrs_update_every", None),
        pgsa_nrs_fiber_target_weight=getattr(
            args, "pgsa_nrs_fiber_target_weight", None),
        pgsa_nrs_fiber_target_share=getattr(
            args, "pgsa_nrs_fiber_target_share", None),
        pgsa_nrs_fiber_noncollapse_weight=getattr(
            args, "pgsa_nrs_fiber_noncollapse_weight", None),
        pgsa_nrs_fiber_floor_share=getattr(
            args, "pgsa_nrs_fiber_floor_share", None),
        pgsa_nrs_coupling_weight=getattr(args, "pgsa_nrs_coupling_weight", None),
        pgsa_nrs_metric_head_enabled=(
            True if getattr(args, "pgsa_nrs_metric_head_enabled", False)
            else None),
        pgsa_nrs_metric_head_hidden=getattr(
            args, "pgsa_nrs_metric_head_hidden", None),
        pgsa_nrs_metric_head_cond_max=getattr(
            args, "pgsa_nrs_metric_head_cond_max", None),
        pgsa_nrs_metric_head_stopgrad_inputs=(
            False if getattr(args, "pgsa_nrs_metric_head_no_stopgrad", False)
            else None),
        pgsa_nrs_invariance_weight=getattr(
            args, "pgsa_nrs_invariance_weight", None),
        pgsa_nrs_invariance_noise_scale=getattr(
            args, "pgsa_nrs_invariance_noise_scale", None),
        pgsa_nrs_invariance_stopgrad_target=(
            False if getattr(
                args, "pgsa_nrs_invariance_no_stopgrad_target", False)
            else None),
        pgsa_nrs_invariance_mse_weight=getattr(
            args, "pgsa_nrs_invariance_mse_weight", None),
        pgsa_nrs_invariance_cos_weight=getattr(
            args, "pgsa_nrs_invariance_cos_weight", None),
        pgsa_nrs_invariance_image_weight=getattr(
            args, "pgsa_nrs_invariance_image_weight", None),
        pgsa_nrs_invariance_text_weight=getattr(
            args, "pgsa_nrs_invariance_text_weight", None),
        pgsa_nrs_invariance_text_logit_weight=getattr(
            args, "pgsa_nrs_invariance_text_logit_weight", None),
        # DEV §2.2.312 PSO-Loss v1 A1a（默认关闭）
        predictability_stratified_loss=(
            None if getattr(args, "predictability_stratified_loss", None) is None
            else bool(args.predictability_stratified_loss)),
        predictability_weights_manifest=getattr(args, "predictability_weights_manifest", None),
        predictability_manifest_sha=getattr(args, "predictability_manifest_sha", None),
        predictability_shared_weight=getattr(args, "predictability_shared_weight", None),
        predictability_weight_cap=getattr(args, "predictability_weight_cap", None),
        predictability_cross_target_mode=getattr(args, "predictability_cross_target_mode", None),
        predictability_apply_modalities=getattr(args, "predictability_apply_modalities", None),
        predictability_apply_jepa=(
            None if getattr(args, "predictability_apply_jepa", None) is None
            else bool(args.predictability_apply_jepa)),
        predictability_residual_stopgrad=(
            None if getattr(args, "predictability_residual_stopgrad", None) is None
            else bool(args.predictability_residual_stopgrad)),
        text_comp_weight=getattr(args, "text_comp_weight", None),
        text_comp_ratio=getattr(args, "text_comp_ratio", None),
        text_comp_split_token_id=getattr(args, "text_comp_split_token_id", None),
        t2t_freeze_rewrite_decoder=getattr(args, "t2t_freeze_rewrite_decoder", None),
        t2t_rewrite_adapter=getattr(args, "t2t_rewrite_adapter", None),
        t2t_keep_primary_text_comp=getattr(args, "t2t_keep_primary_text_comp", None),
        cross_text_no_prompt_weight=getattr(args, "cross_text_no_prompt_weight", None),
        style_meta_invariance_weight=getattr(
            args, "style_meta_invariance_weight", None),
        style_meta_invariance_ref_weight=getattr(
            args, "style_meta_invariance_ref_weight", None),
        style_meta_invariance_ref_beta=getattr(
            args, "style_meta_invariance_ref_beta", None),
        style_meta_invariance_sep_weight=getattr(
            args, "style_meta_invariance_sep_weight", None),
        style_meta_invariance_sep_margin=getattr(
            args, "style_meta_invariance_sep_margin", None),
        style_meta_invariance_queue_size=getattr(
            args, "style_meta_invariance_queue_size", None),
        style_meta_invariance_trust_weight=getattr(
            args, "style_meta_invariance_trust_weight", None),
        style_meta_invariance_sap_grad_scale=getattr(
            args, "style_meta_invariance_sap_grad_scale", None),
        decoder_crossattn_source_dropout_prob=getattr(
            args, "decoder_crossattn_source_dropout_prob", None),
        decoder_crossattn_source_corrupt_prob=getattr(
            args, "decoder_crossattn_source_corrupt_prob", None),
        decoder_cross_attn_source_dot_alpha=getattr(
            args, "decoder_cross_attn_source_dot_alpha", None),
        decoder_cross_attn_source_dot_mode=getattr(
            args, "decoder_cross_attn_source_dot_mode", None),
        decoder_cross_attn_source_resid_gain=getattr(
            args, "decoder_cross_attn_source_resid_gain", None),
        decoder_cross_attn_value_resid_align_gain=getattr(
            args, "decoder_cross_attn_value_resid_align_gain", None),
        grounded_text_comp_weight=getattr(args, "grounded_text_comp_weight", None),
        grounded_text_comp_ratio=getattr(args, "grounded_text_comp_ratio", None),
        image_comp_weight=getattr(args, "image_comp_weight", None),
        image_comp_ratio=getattr(args, "image_comp_ratio", None),
    )
