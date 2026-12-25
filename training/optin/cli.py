"""训练侧 opt-in CLI 参数与 build_config 关键字（默认关闭实验机制）。

由 training.train.main 在解析/构建配置时加载，主干 train.py 不保留这些字段。
关闭实验时可直接删除本文件中对应 add_argument 与 kwargs 片段。
"""


def add_optin_arguments(parser):
    """注册所有 opt-in 实验 CLI 参数。"""
    parser.add_argument("--adaptive-frame",
                        choices=("off", "center", "ridge", "cca", "learnable", "dual"),
                        default=None, help="DEV §2.2.202 / C632：自适应保护坐标帧")
    parser.add_argument("--adaptive-frame-k", type=int, default=None)
    parser.add_argument("--adaptive-frame-center", type=int, default=None)
    parser.add_argument("--adaptive-frame-momentum", type=float, default=None)
    parser.add_argument("--adaptive-frame-lam", type=float, default=None)
    parser.add_argument("--adaptive-frame-decay", type=float, default=None)
    parser.add_argument("--adaptive-frame-refresh", type=int, default=None)
    parser.add_argument("--adaptive-frame-min-rows", type=int, default=None)
    parser.add_argument("--adaptive-frame-tau", type=float, default=None)
    parser.add_argument("--adaptive-frame-var-weight", type=float, default=None)
    parser.add_argument("--adaptive-frame-queue-size", type=int, default=None)
    parser.add_argument("--adaptive-frame-dual-eps", type=float, default=None)
    parser.add_argument("--adaptive-frame-dual-eta", type=float, default=None)
    parser.add_argument("--adaptive-frame-dual-lambda0", type=float, default=None)
    parser.add_argument("--adaptive-frame-dual-lambda-max", type=float, default=None)
    parser.add_argument("--adaptive-frame-sync-readout",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.210：U→UR 时同步旋转 W_raw 的 C/c（q→qR）；默认 0")
    parser.add_argument("--image-connector-token-adapter-rank", type=int, default=None,
                        help="DEV §2.2.297 MT-LRA：冻结图像 connector token 输出的零均值低秩残差秩；0=关闭（默认）")
    parser.add_argument("--good-view-enabled", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="多 caption + 图像 crop 的 good-view 总开关（默认关闭；需 parquet/HF manifest）")
    parser.add_argument("--good-view-data", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：源视图使用 crop + 随机 caption A；None=继承 good-view-enabled")
    parser.add_argument("--good-view-target", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：cross-pred target 使用完整图 + caption B；None=继承 good-view-enabled")
    parser.add_argument("--good-view-crop", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：源图 random resized crop；None=继承 good-view-data")
    parser.add_argument("--good-view-random-caption", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：源 caption A 随机选择；False=首 caption；None=继承 data")
    parser.add_argument("--source-word-readout-weight", type=float, default=None,
                        help="DEV §2.2.95 / C344：源 token→文本 head 行的 logsumexp 加性读出权重（默认 0=关闭）")
    parser.add_argument("--source-word-readout-tau", type=float, default=None,
                        help="读出温度；tau→0 退化为 max_j cos(P s_j, w_k)")
    parser.add_argument("--source-word-readout-chunk", type=int, default=None,
                        help="[B,chunk,V] 中间张量分块大小（默认 64）")
    parser.add_argument("--source-word-readout-recompute",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=逐分块 checkpoint（默认，反向激活 O(chunk·V)）；0=直接保存 O(S·V)")
    parser.add_argument("--source-word-readout-detach-source",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=读出项 source 侧 stop-gradient（只改 logits 的对照臂）")
    parser.add_argument("--source-word-readout-init", default=None,
                        help="caption-bag 自监督预热的 P 文件（dev/fit_source_word_readout.py 产物；空=恒等初始化）")
    parser.add_argument("--source-word-readout-freeze",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=冻结预热的 P（只训练图像路径）")
    parser.add_argument("--word-readout-bank",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.101 / C351：训练侧配对记忆读出头（默认关闭；不进入损失）")
    parser.add_argument("--word-readout-bank-capacity", type=int, default=None,
                        help="FIFO 容量（默认 1024）")
    parser.add_argument("--word-readout-bank-refit-every", type=int, default=None,
                        help="每 N 个 optimizer step 闭式重拟合一次（默认 25）")
    parser.add_argument("--cross-cf-weight", type=float, default=None,
                        help="other-source 反事实 CE 排序权重；other 分支 detach，默认 0")
    parser.add_argument("--cross-cf-margin", type=float, default=None)
    parser.add_argument("--cross-cf-other-detach",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=other 分支 stop-gradient（默认）；0=保留完整 own-other 差分梯度")
    parser.add_argument("--cross-target-logit-weight", type=float, default=None,
                        help="C100：正确 token own-other 平均 logit margin 权重；默认 0")
    parser.add_argument("--cross-ms-weight", type=float, default=None,
                        help="C111：同 step 多源 logistic CE ranking 权重；默认 0")
    parser.add_argument("--cross-ms-max-sources", type=int, default=None)
    parser.add_argument("--cross-ms-other-detach",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--cross-zero-util-weight", type=float, default=None,
                        help="C25：own CE 相对 detached zero-attention 基线的 utility 权重，默认 0")
    parser.add_argument("--cross-zero-util-margin", type=float, default=None)
    parser.add_argument("--minimal-pair-enable", type=int, choices=[0, 1],
                        default=None,
                        help="C407：target-side minimal pair（同图像源换目标词），默认关闭")
    parser.add_argument("--minimal-pair-weight", type=float, default=None)
    parser.add_argument("--content-word-head-enable", type=int, choices=[0, 1],
                        default=None,
                        help="DEV §2.2.130 / C525：reader 输出上的丢弃式内容词辅助头（默认关闭）")
    parser.add_argument("--content-word-head-weight", type=float, default=None,
                        help="L_cw = CE(U r_j, w_j) 的权重；0=不创建头、不加损失")
    parser.add_argument("--content-word-head-ids", default=None,
                        help="逗号或换行分隔的内容词 token id（升序建头，集合/顺序即类别契约）")
    parser.add_argument("--snc-enable", type=int, choices=[0, 1], default=None,
                        help="DEV §2.2.149：源必要内容对比 SNC（默认关闭）")
    parser.add_argument("--snc-weight", type=float, default=None,
                        help="L_SNC = relu(tau - Δ) + deadzone_eps(Δ_ctl) 的权重；0=不加损失")
    parser.add_argument("--snc-tau", type=float, default=None,
                        help="内容双差的目标 margin（nat，绑定部署温度；默认 0.5）")
    parser.add_argument("--snc-eps", type=float, default=None,
                        help="同答案 donor 控制项的 deadzone 半宽（nat；默认 0.05）")
    parser.add_argument("--snc-answer-ids", default=None,
                        help="逗号或换行分隔的答案词 token id（决定哪里有内容答案位）")
    parser.add_argument("--snc-donor-capacity", type=int, default=None,
                        help="SNC donor 队列容量（行；默认 64，不进 ckpt）")
    parser.add_argument("--snc-donor-ce-weight", type=float, default=None,
                        help="DEV §2.2.180：donor 答案 CE 铰链的相对权重，绝对系数=snc_weight*本值；0=原 SNC")
    parser.add_argument("--minimal-pair-margin", type=float, default=None,
                        help="softplus(m - (CE_neg - CE_own)) 的 margin，单位 nats")
    parser.add_argument("--minimal-pair-lexicon", type=str, default=None,
                        help="同类单 token 词对，形如 'cat:dog,red:blue'；只在启动时解析一次")
    parser.add_argument("--minimal-pair-require-scene-filter", type=int,
                        choices=[0, 1], default=None,
                        help="1=负词不得出现在同图其他 caption；缺 scene 元数据即报错")
    parser.add_argument("--minimal-pair-delta-reference", type=int,
                        choices=[0, 1], default=None,
                        help="1=相对零注意力先验计算图像差分 delta（M1'，默认 1）")
    parser.add_argument("--cross-txt-attn-topk", type=int, default=None,
                        help="DEV §2.2.121：attention reader 每个 query/head 的 top-k 支撑；0=全 softmax")
    parser.add_argument("--cross-txt-attn-temp", type=float, default=None,
                        help="DEV §2.2.121：attention reader 的 softmax 温度；1=旧行为")
    parser.add_argument("--cross-txt-attn-temp-learnable",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.121：逐 head 可学习 log 温度；初始 0=旧行为")
    parser.add_argument("--cross-txt-extra-slots", type=int, default=None,
                        help="C397：reader 的 source-only extra readout slots 数；0=关闭")
    parser.add_argument("--cross-txt-slot-specific",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="§2.2.135：每个 slot 使用独立低秩输出残差")
    parser.add_argument("--cross-txt-slot-rank", type=int, default=None,
                        help="slot 专用低秩投影 rank（默认 8）")
    parser.add_argument("--cross-txt-slot-gamma", type=float, default=None,
                        help="slot 专用输出残差缩放（默认 .1）")
    parser.add_argument("--relation-field-k", type=int, default=None)
    parser.add_argument("--relation-field-rank", type=int, default=None)
    parser.add_argument("--relation-field-lambda", type=float, default=None)
    parser.add_argument("--relation-field-eta", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-ratio", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-beta", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-threshold", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-gamma", type=float, default=None)
    parser.add_argument("--cross-txt-bypass",
                        choices=["none", "scalar", "diag", "lowrank"], default=None,
                        help="DEV §2.2.165：reader 尾部旁路（gate 零初始化，0=逐位等价）")
    parser.add_argument("--cross-txt-bypass-scale", type=float, default=None)
    parser.add_argument("--cross-txt-bypass-rank", type=int, default=None)
    parser.add_argument("--canonical-distill-weight", type=float, default=None,
                        help="DEV §2.2.179：规范坐标蒸馏权重（逐样本、96 维目标）")
    parser.add_argument("--canonical-frame-path", type=str, default=None,
                        help="16k 行标定的 CCA 帧 npz（canonical_frame_probe.py 产出）")
    parser.add_argument("--canonical-k", type=int, default=None)
    parser.add_argument("--canonical-source", choices=["frontend", "teacher"], default=None,
                        help="C571：帧的输入空间（frontend=trunk 池化行；"
                             "teacher=冻结 SigLIP2 pooler）")
    parser.add_argument("--canonical-objective", choices=["self", "cross"], default=None,
                        help="C571：监督自身（self）还是配对侧（cross，与读出同目标）")
    parser.add_argument("--canonical-head-init", type=str, default=None,
                        help="C568：共享头初值（离线闭式解 W，[dim,k] 或 {'W': ...}）")
    parser.add_argument("--canonical-head-frozen", type=int, default=None,
                        help="C568：冻结共享头 ⇒ 该损失只推动主干（z）")
    parser.add_argument("--relational-metric-weight", type=float, default=None,
                        help="DEV §2.2.159：关系度量蒸馏（Gram 匹配）权重；默认 0（不建模块）")
    parser.add_argument("--relational-metric-queue", type=int, default=None)
    parser.add_argument("--relational-metric-min-rows", type=int, default=None)
    parser.add_argument("--relational-metric-image-weight", type=float, default=None)
    parser.add_argument("--relational-metric-text-weight", type=float, default=None)
    parser.add_argument("--relational-metric-center", type=int, default=None)
    parser.add_argument("--relational-metric-nce-weight", type=float, default=None,
                        help="DEV §2.2.170：队列 InfoNCE 权重；负例=队列里其它样本的教师行")
    parser.add_argument("--relational-metric-nce-tau", type=float, default=None)
    parser.add_argument("--relational-metric-paired-weight", type=float, default=None,
                        help="DEV §2.2.167：跨模态块对角（配对）项平方残差的权重；"
                             "0=均匀平均（默认），n-1=配对/非配对总权重相等")
    parser.add_argument("--relational-metric-joint", type=int, default=None,
                        help="DEV §2.2.164：0=逐模态 Gram（默认）；1=联合 Gram"
                             "（image/text 行拼成 2n 行集合，跨模态块进入目标函数）")
    parser.add_argument("--pooled-frame-weight", type=float, default=None,
                        help="DEV §2.2.154：学习式 pooled 帧（text→image 线性）平方对齐"
                             "权重；默认 0（不建模块）")
    parser.add_argument("--teacher-anchor-frame", type=float, default=None,
                        help="DEV §2.2.156：教师锚定流式帧（两侧 pooled Z → 冻结教师"
                             "空间；buffer 非参数，无梯度）。1=开启，0/缺省=关闭")
    parser.add_argument("--teacher-anchor-lam", type=float, default=None,
                        help="锚定帧的岭系数（相对 tr(Σzz)/d），默认 0.01")
    parser.add_argument("--teacher-anchor-decay", type=float, default=None,
                        help="二阶矩 EMA 衰减；1=精确和，<1=跟踪漂移（有偏）")
    parser.add_argument("--teacher-anchor-refresh", type=int, default=None,
                        help="每多少次 observe 闭式 refresh 一次，默认 10")
    parser.add_argument("--teacher-anchor-min-rows", type=int, default=None,
                        help="累计行数低于该值时 fitted=False，默认 64")
    parser.add_argument("--teacher-anchor-dim", type=int, default=None,
                        help="教师 pooler 维度；缺省 768（SigLIP2-base）")
    parser.add_argument("--image-gauge-fix-position", type=str, default=None,
                        help="DEV §2.2.119(10r)：帧位置 post_core|pre_core")
    parser.add_argument("--shared-subspace-distill-weight", type=float, default=None,
                        help="DEV §2.2.132 教师共享子空间非对称蒸馏权重（默认 0）")
    parser.add_argument("--shared-subspace-distill-k", type=int, default=None,
                        help="教师 CCA 共享坐标维数（默认 16）")
    parser.add_argument("--shared-subspace-distill-fifo", type=int, default=None,
                        help="教师对与学生 pooled 的 FIFO 容量（默认 512 行）")
    parser.add_argument("--shared-subspace-distill-warmup-rows", type=int, default=None,
                        help="首次 CCA 拟合所需行数（默认 320）")
    parser.add_argument("--shared-subspace-distill-refit-rows", type=int, default=None,
                        help="CCA/适配器重估间隔（新增行数；0=只拟合一次）")
    parser.add_argument("--shared-subspace-distill-cca-ridge", type=float, default=None,
                        help="CCA 相对岭（λ=ridge·mean(diag(cov))，默认 10）")
    parser.add_argument("--shared-subspace-distill-adapter-ridge", type=float, default=None,
                        help="学生适配器相对岭（默认 1e-2）")
    parser.add_argument("--shared-subspace-distill-side", type=str, default=None,
                        help="被训练的侧：text（默认）|image")
    parser.add_argument("--shared-subspace-distill-target", type=str, default=None,
                        choices=["paired", "average"],
                        help="目标坐标：average=两侧均值（默认）|paired=对侧共享坐标")
    parser.add_argument("--shared-subspace-distill-init", type=str, default=None,
                        help="DEV §8.15：p0h 离线 CCA/适配器 .pt；init-from 后覆盖读出，"
                             "FIFO 仍从空开始；禁止与 resume 同用")
    parser.add_argument("--teacher-token-anchor-weight", type=float, default=None,
                        help="§2.2.29 token 级教师锚定权重（固定共享投影，默认 0）")
    parser.add_argument("--teacher-token-anchor-seed", type=int, default=None,
                        help="固定教师 token 投影的构造种子（默认 20261211）")
    parser.add_argument("--teacher-global-token", type=int, default=None,
                        help="§2.2.30：教师 pooler 固定投影全局 token（默认 0）")
    parser.add_argument("--teacher-global-token-seed", type=int, default=None,
                        help="全局 token 固定投影种子（默认 20261211）")
    parser.add_argument("--teacher-global-pred-weight", type=float, default=None,
                        help="§2.2.32 跨模态全局预测权重（默认 0）")
    parser.add_argument("--teacher-global-pred-hidden", type=int, default=None,
                        help="共享 predictor 隐藏维（默认 512）")
    parser.add_argument("--teacher-global-pred-anti-weight", type=float, default=None,
                        help="§2.2.34 predictor 输出队列 VICReg 权重（默认 0）")
    parser.add_argument("--teacher-global-pred-anti-gamma", type=float, default=None)
    parser.add_argument("--teacher-global-pred-anti-cov", type=float, default=None)
    parser.add_argument("--teacher-global-pred-anti-min-count", type=int, default=None)
    parser.add_argument("--teacher-global-pred-anti-queue", type=int, default=None)
    parser.add_argument("--teacher-global-pred-anti-eps", type=float, default=None)
    parser.add_argument("--raw-teacher-mean-weight", type=float, default=None,
                        help="§2.2.226 raw token-mean teacher-anchor 权重（默认 0；需 teacher_global_token=1）")
    parser.add_argument("--raw-teacher-mean-target-center", type=int, choices=[0, 1], default=None,
                        help="§2.2.271 TGC-RTA：RTA 目标按冻结教师目标共同均值因果中心化（默认 1，仅 raw_teacher_mean_weight>0 生效；0 回退 full-g）")
    parser.add_argument("--raw-teacher-mean-target-center-window", type=int, default=None,
                        help="DEV §2.2.271 TGC-RTA 教师目标均值窗口（默认 200）")
    parser.add_argument("--raw-teacher-shared-proj", type=str, default=None,
                        help="§2.2.256 PSA 固定教师共享子空间基 .pt（键 basis_image/basis_text；默认空=full-g）")
    parser.add_argument("--raw-teacher-shared-mode", choices=["proj", "remove"], default=None,
                        help="§2.2.256 PSA 模式：proj=只约束共享投影残差；remove=目标压到共享投影（默认 proj）")
    parser.add_argument("--raw-teacher-wc-basis", type=str, default=None,
                        help="§2.2.259 WC-RTA 固定教师 CCA 方向/权重 .pt（键 canonical_image/canonical_text/weights）")
    parser.add_argument("--raw-teacher-wc-weight", type=float, default=None,
                        help="§2.2.259 WC-RTA 损失权重（默认 0；需 teacher_global_token=1 且 basis 非空）")
    parser.add_argument("--raw-teacher-pgct-weight", type=float, default=None,
                        help="§2.2.275 候选 K 单目标 PGCT 损失权重（默认 0，不建算子）")
    parser.add_argument("--raw-teacher-pgct-mode", choices=["fixed", "online"], default=None,
                        help="§2.2.275 PGCT 算子模式：fixed=加载标定 .pt；online=训练流 FIFO 周期岭重拟合")
    parser.add_argument("--raw-teacher-pgct-basis", type=str, default=None,
                        help="§2.2.275 PGCT 算子 .pt（schema jepa-pgct-operator/v1；fixed 必填，online 可作初始算子）")
    parser.add_argument("--raw-teacher-pgct-private-weight", type=float, default=None,
                        help="§2.2.275 PGCT 单目标 W_pred=W_lin+W_nl+lambda_p*W_pr 的 lambda_p（默认 1.0）")
    parser.add_argument("--raw-teacher-pgct-metric-norm", choices=["none", "trace"],
                        default=None,
                        help="§2.2.276 PGCT 损失度量归一化：none=旧行为；trace=逐模态乘 d/tr(W_pred) 使 tr=d")
    parser.add_argument("--raw-teacher-pgct-stopgrad", type=int, choices=[0, 1], default=None,
                        help="§2.2.275 PGCT 目标/算子 stop-grad 开关（默认 1；0 仅诊断/未来可训练算子）")
    parser.add_argument("--raw-teacher-pgct-mask-seed", type=int, default=None,
                        help="§2.2.275 PGCT masked-view 确定性 seed 基数（默认 20261222）")
    parser.add_argument("--raw-teacher-pgct-mask-ratio", type=float, default=None,
                        help="§2.2.275 PGCT masked-view 遮蔽比例（默认 0.5）")
    parser.add_argument("--raw-teacher-pgct-online-capacity", type=int, default=None,
                        help="§2.2.275 PGCT online FIFO 容量（默认 128）")
    parser.add_argument("--raw-teacher-pgct-online-min-fit", type=int, default=None,
                        help="§2.2.275 PGCT online 首次/最小拟合行数（默认 32）")
    parser.add_argument("--raw-teacher-pgct-online-refit-every", type=int, default=None,
                        help="§2.2.275 PGCT online 每新增多少样本重拟合一次（默认 20）")
    parser.add_argument("--raw-teacher-pgct-ridge", type=float, default=None,
                        help="§2.2.275 PGCT 两阶段岭/KRR 的 ridge lambda（默认 0.01）")
    parser.add_argument("--raw-teacher-pgct-cov-ridge", type=float, default=None,
                        help="§2.2.275 PGCT 白化协方差 ridge floor（默认 1e-4）")
    parser.add_argument("--raw-teacher-bltca-weight", type=float, default=None,
                        help="§2.2.278 BL-TCA 双通道目标权重（默认 0，不建模块）")
    parser.add_argument("--raw-teacher-bltca-basis", type=str, default=None,
                        help="§2.2.278 BL-TCA 公共正交基 .pt（schema jepa-bltca-basis/v1）")
    parser.add_argument("--raw-teacher-bltca-operator", type=str, default=None,
                        help="§2.2.278 BL-TCA 固定 PGCT 算子 .pt（schema jepa-pgct-operator/v1）")
    parser.add_argument("--raw-teacher-bltca-private-weight", type=float, default=None,
                        help="§2.2.278 BL-TCA 私有通道权重 λ_p（默认 1.0）")
    parser.add_argument("--raw-teacher-bltca-alpha-sh-image", type=float, default=None,
                        help="§2.2.278 BL-TCA 共享通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-bltca-alpha-sh-text", type=float, default=None,
                        help="§2.2.278 BL-TCA 共享通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-bltca-alpha-pr-image", type=float, default=None,
                        help="§2.2.278 BL-TCA 私有通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-bltca-alpha-pr-text", type=float, default=None,
                        help="§2.2.278 BL-TCA 私有通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-weight", type=float, default=None,
                        help="§2.2.279 OBDC 固定正交分块双通道目标权重（默认 0，不建模块）")
    parser.add_argument("--raw-teacher-obdc-loss-mode", type=str, default=None,
                        help="§2.2.279/§2.2.280 OBDC 损失模式 trace|euclidean（默认 trace）")
    parser.add_argument("--raw-teacher-obdc-block-split-pool", type=int, default=None,
                        help="§2.2.282 BSP-SAP 分块双查询双头语义池化开关（0/1，默认 0；需 euclidean+semantic_pool_token+stopgrad）")
    parser.add_argument("--raw-teacher-obdc-private-shrink", type=int, default=None,
                        help="§2.2.283 CAS-BSP 私有块因果 OLS 幅度校准开关（0/1，默认 0；仅 BSP+euclidean）")
    parser.add_argument("--raw-teacher-obdc-private-shrink-warmup", type=int, default=None,
                        help="§2.2.283 CAS-BSP 幅度校准热身更新次数（默认 40；期间保持 s=1）")
    parser.add_argument("--raw-teacher-obdc-private-shrink-raw-loss", type=int, default=None,
                        help="§2.2.284 DC-BSP raw-space 私有损失开关（0/1，默认 0；需 shrink=1+euclidean）")
    parser.add_argument("--raw-teacher-obdc-output-center", type=int, default=None,
                        help="§2.2.285 DC-BSP 输出端因果均值规范固定（OGC/ZOC）显式 opt-in（0/1，默认 0；需 z_output_center=1+BSP+raw_mean_weight=0）")
    parser.add_argument("--raw-teacher-obdc-basis", type=str, default=None,
                        help="§2.2.279 OBDC 正交基 .pt（schema jepa-bltca-basis/v1，k*=109）")
    parser.add_argument("--raw-teacher-obdc-operator", type=str, default=None,
                        help="§2.2.279 OBDC 固定 PGCT 算子 .pt（schema jepa-pgct-operator/v1）")
    parser.add_argument("--raw-teacher-obdc-private-weight", type=float, default=None,
                        help="§2.2.279 OBDC 私有通道权重 λ_p（默认 1.0）")
    parser.add_argument("--raw-teacher-obdc-alpha-sh-image", type=float, default=None,
                        help="§2.2.279 OBDC 共享通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-alpha-sh-text", type=float, default=None,
                        help="§2.2.279 OBDC 共享通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-alpha-pr-image", type=float, default=None,
                        help="§2.2.279 OBDC 私有互补通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-alpha-pr-text", type=float, default=None,
                        help="§2.2.279 OBDC 私有互补通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-cdnrd-weight", type=float, default=None,
                        help="§2.2.281 CD-NRD 条件 dropout 单条件预测器权重（默认 0 不建模块）")
    parser.add_argument("--raw-teacher-cdnrd-ema-beta", type=float, default=None,
                        help="§2.2.281 CD-NRD 风险测量 EMA 系数（默认 0.05）")
    parser.add_argument("--raw-teacher-cdnrd-seed", type=int, default=None,
                        help="§2.2.281 CD-NRD 条件 dropout 确定性 seed 基数（默认 20261222）")
    parser.add_argument("--raw-teacher-cdnrd-p-empty", type=float, default=None,
                        help="§2.2.281 CD-NRD 空条件采样概率（默认 0.25）")
    parser.add_argument("--raw-teacher-cdnrd-p-m", type=float, default=None,
                        help="§2.2.281 CD-NRD 同模态条件采样概率（默认 0.25）")
    parser.add_argument("--raw-teacher-cdnrd-p-o", type=float, default=None,
                        help="§2.2.281 CD-NRD 跨模态条件采样概率（默认 0.25）")
    parser.add_argument("--raw-teacher-cdnrd-p-j", type=float, default=None,
                        help="§2.2.281 CD-NRD 联合条件采样概率（默认 0.25）")
    parser.add_argument("--raw-teacher-cdnrd-swap-prob", type=float, default=None,
                        help="§2.2.281 CD-NRD 跨模态 swap 概率（默认 0.25）")
    parser.add_argument("--raw-teacher-cdnrd-donor-capacity", type=int, default=None,
                        help="§2.2.281 CD-NRD B=1 donor 历史缓冲容量（默认 64）")
    parser.add_argument("--raw-teacher-cdnrd-soft-weight", type=int, default=None,
                        help="§2.2.281 §11 B1-B4 阶段 3 学习进度软权重开关（0/1，默认 0）")
    parser.add_argument("--raw-teacher-cdnrd-w-min", type=float, default=None,
                        help="§2.2.281 软权重下界（默认 0.5）")
    parser.add_argument("--raw-teacher-cdnrd-w-max", type=float, default=None,
                        help="§2.2.281 软权重上界（默认 1.5）")
    parser.add_argument("--raw-teacher-cdnrd-soft-eps", type=float, default=None,
                        help="§2.2.281 软权重比值平滑 eps（默认 0.25）")
    parser.add_argument("--raw-teacher-cdnrd-fast-ema-beta", type=float, default=None,
                        help="§2.2.281 软权重快 EMA 系数（默认 0.20）")
    parser.add_argument("--raw-teacher-cdnrd-rta-sp", type=int, default=None,
                        help="§2.2.286 RTA-SP-CDNRD 变体 A 开关（0/1，默认 0；需 raw_teacher_mean_weight=1）")
    parser.add_argument("--raw-teacher-cdnrd-rta-sp-lambda", type=float, default=None,
                        help="§2.2.286 RTA-SP-CDNRD 辅助项系数 λ（默认 0.0；冻结前不得调参）")
    parser.add_argument("--semantic-pool-token", type=int, default=None,
                        help="§2.2.227 SAP 语义注意力池化均值通道开关（0/1，默认 0）")
    parser.add_argument("--semantic-pool-stopgrad-non-rta", type=int, default=None,
                        help="Stage 1：非 RTA 损失看到 detached 语义通道，仅 RTA 反传到 semantic_pool（0/1，默认 0）")
    parser.add_argument("--semantic-core-residual", type=int, default=None,
                        help="§2.2.287 CORE-MS：每模态零初始化 W_m，s⁺=s+W_m c（0/1，默认 0）")
    parser.add_argument("--semantic-pool-lr-scale", type=float, default=None,
                        help="§2.2.227 SAP 参数 lr 倍率（默认 1.0）")
    parser.add_argument("--semantic-pool-query-lr-scale", type=float, default=None,
                        help="§2.2.288 QLR-SAP：query 独立 lr 倍率（默认 0 关闭；>0 时 query lr=base_lr×scale）")
    parser.add_argument("--reader-source-residual", type=int, default=None,
                        help="§2.2.289 RSRA：reader K/V 源去有效 token 均值，仅注意力读零和残差（0/1，默认 0）")
    parser.add_argument("--decoder-source-value-residual", type=int, default=None,
                        help="§2.2.290 DSVR：decoder 直连源 V 投影去有效 token 均值（0/1，默认 0）")
    parser.add_argument("--decoder-source-key-residual", type=int, default=None,
                        help="§2.2.291 DSKR：decoder 直连源 K 投影去有效 token 均值，V 读完整 Z（0/1，默认 0）")
    parser.add_argument("--decoder-source-key-mix", type=int, default=None,
                        help="§2.2.292 LARM-SCA：decoder 直连源逐头学习完整/残差 K 路由凸混合（0/1，默认 0）")
    parser.add_argument("--decoder-source-cos-gate", type=int, default=None,
                        help="§2.2.293 CAG-SM：decoder 直连源逐 token 余弦对齐幅度门（0/1，默认 0）")
    parser.add_argument("--decoder-source-orthogonal-frame", type=int, default=None,
                        help="§2.2.296 CCOSF：decoder 直连源消息保范块对角正交帧（0/1，默认 0）")
    parser.add_argument("--cross-pred-target-weights", type=str, default=None,
                        help='JSON 对象，如 {"image":1,"text":1}；空=全部 1')
    parser.add_argument("--stat-pred-weight", type=float, default=None,
                        help="C79 文本低维二阶统计掩码预测权重，默认 0")
    parser.add_argument("--stat-pred-img-weight", type=float, default=None,
                        help="C79 图像低维二阶统计掩码预测权重，默认 0")
    parser.add_argument("--stat-pred-rank", type=int, default=None)
    parser.add_argument("--stat-pred-hidden-ratio", type=float, default=None)
    parser.add_argument("--stat-pred-seed", type=int, default=None)
    parser.add_argument("--stat-pred-hidden-dim", type=int, default=None)
    parser.add_argument("--region-jepa-weight", type=float, default=None,
                        help="C92 phrase->masked-region JEPA 权重，默认 0")
    parser.add_argument("--region-jepa-max-groups", type=int, default=None,
                        help="C92 每图最多 phrase group 数，默认 8")
    parser.add_argument("--region-phrase-margin-weight", type=float, default=None,
                        help="C253 同图 phrase–region margin 权重，默认 0")
    parser.add_argument("--region-phrase-margin", type=float, default=None,
                        help="C253 margin 间隔，默认 0.1")
    parser.add_argument("--region-phrase-margin-max-groups", type=int, default=None,
                        help="C253 每图最多 phrase group 数，默认 8")
    parser.add_argument("--asv-verifier-weight", type=float, default=None,
                        help="ASV-D 最小 masked-view 验证器权重，默认 0；不是语义硬负例")
    parser.add_argument("--asv-verifier-margin", type=float, default=None,
                        help="ASV-D 验证器 hinge margin，默认 0.1")
    parser.add_argument("--asv-verifier-eps", type=float, default=None,
                        help="ASV-D 余弦/非空行数值阈值，默认 1e-6")
    parser.add_argument("--cross-pred-center-weight", type=float, default=None,
                        help="序列内中心化 cross-prediction 辅助权重，默认 0")
    parser.add_argument("--cross-pred-center-eps", type=float, default=None,
                        help="中心化目标残差范数门限，默认 1e-6")
    parser.add_argument("--cross-pred-pool-residual-weight", type=float, default=None,
                        help="§2.2.50 pooled 残差余弦权重（先减 FIFO target 均值）；默认 0")
    parser.add_argument("--cross-pred-pool-queue", type=int, default=None,
                        help="§2.2.50 FIFO 容量；默认 256")
    parser.add_argument("--cross-pred-pool-min-rows", type=int, default=None,
                        help="§2.2.50 FIFO 最少行数；默认 2")
    parser.add_argument("--cross-pred-pool-eps", type=float, default=None,
                        help="§2.2.50 目标残差范数门限；默认 1e-6")
    parser.add_argument("--token-trace-norm-weight", type=float, default=None,
                        help="迹归一化相对谱集中惩罚；T<=eps 旁路，默认 0")
    parser.add_argument("--token-mpr-weight", type=float, default=None,
                        help="最小参与比铰链；PR>=r 后零惩罚，默认 0（DEV C5.3）")
    parser.add_argument("--token-mpr-r-cap", type=int, default=None,
                        help="r=min(d,n-1,r_cap)，默认 32；r<2/零迹时无效旁路")
    parser.add_argument("--token-mpr-eps", type=float, default=None)
    parser.add_argument("--token-corr-weight", type=float, default=None,
                        help="活跃维相关矩阵非对角均方；m<2/n<2/非有限时旁路，默认 0")
    parser.add_argument("--token-corr-var-eps", type=float, default=None,
                        help="相关谱仅排除 Σ_ii<=eps 的坐标，默认 1e-8")
    parser.add_argument("--text-embedding-init", choices=["random", "llada_pca"],
                        default=None, help="仅全新训练的文本嵌入初始化；resume/init-from 不覆盖权重")
    parser.add_argument("--text-embedding-init-path", type=str, default=None,
                        help="含 left/right_vectors、eigenvalues 的 LLaDA PCA .pt")
    parser.add_argument("--text-embedding-projection", choices=["random_orthogonal", "prefix"],
                        default=None, help="wte 4096→H 的初始化坐标投影，默认固定 seed 随机正交")
    parser.add_argument("--token-within-weight", type=float, default=None) # 序列内 rank-adaptive 谱势；0=关闭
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
    parser.add_argument("--token-pos-spectral-weight", type=float, default=None,
                        help="按内容位置跨 microbatch 中心化的 pooled 谱；ν=N-Q，默认 0")
    parser.add_argument("--token-within-pr-weight", type=float, default=None,
                        help="DEV §2.2.11.9：当前 microbatch 序列 W/N 的固定目标 PR 铰链，默认 0")
    parser.add_argument("--token-group-pr-r-goal", type=int, default=None,
                        help="分组 PR 固定目标；必须 >=2 且 <=min(d,ν)，否则精确旁路，默认 4")
    parser.add_argument("--token-group-pr-eps", type=float, default=None)
    parser.add_argument("--token-within-energy-weight", type=float, default=None,
                        help="序列 W/N 的逐坐标未平方 energy hinge；默认 0")
    parser.add_argument("--token-pos-energy-weight", type=float, default=None,
                        help="位置 q W/N 的逐坐标未平方 energy hinge；默认 0")
    parser.add_argument("--token-group-energy-tau", type=float, default=None)
    parser.add_argument("--token-group-energy-std-eps", type=float, default=None)
    parser.add_argument("--token-group-energy-gate",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="是否以 detach q_sigma 在 q0,q1 间门控 PR；默认 0=固定 gate=1")
    parser.add_argument("--token-group-energy-q0", type=float, default=None)
    parser.add_argument("--token-group-energy-q1", type=float, default=None)
    parser.add_argument("--paired-hsic-weight", type=float, default=None,
                        help="当前 step 配对 masked-mean 的 RBF HSIC；G<min-pairs 为 0（默认 0）")
    parser.add_argument("--paired-hsic-sigma", type=float, default=None,
                        help="RBF 带宽平方；0=当前窗口非零距离中位数（默认 0）")
    parser.add_argument("--paired-contrast-weight", type=float, default=None,
                        help="当前 step paired masked-mean 对称对比损失；G<2 为 0（默认 0）")
    parser.add_argument("--paired-contrast-temperature", type=float, default=None)
    parser.add_argument("--paired-contrast-warmup-steps", type=int, default=None)
    parser.add_argument("--paired-contrast-source", choices=["final", "head"], default=None,
                        help="辅助 InfoNCE 作用点：final=共同 Z（默认），head=shared core 前 head 输出")
    parser.add_argument("--caption-bow-weight", type=float, default=None,
                        help="§2.2.41 共享 pooled Z 内容 token 袋 BCE；默认 0")
    parser.add_argument("--shared-concept-weight", type=float, default=None,
                        help="§2.2.80 文本锚定概念分类器；默认 0")
    parser.add_argument("--shared-concept-anchor-ckpt", default=None,
                        help="可选：冻结文本锚 W 的 .pt（--save-anchor-w 输出）")
    parser.add_argument("--shared-concept-tau", type=float, default=None,
                        help="概念余弦 logits 温度；默认 0.07")
    parser.add_argument("--shared-concept-image-weight", type=float, default=None,
                        help="图像侧概念 CE 权重；默认 1")
    parser.add_argument("--shared-concept-text-weight", type=float, default=None,
                        help="文本侧锚 CE 权重；默认 1")
    parser.add_argument("--shared-concept-min-rows", type=int, default=None,
                        help="少于此有效行数时旁路；默认 1")
    parser.add_argument("--shared-concept-class-prior", default=None,
                        help="§2.2.81：训练流 gold 类先验 JSON（{prior:[...],ids:[...]}）")
    parser.add_argument("--shared-concept-class-balance", type=float, default=None,
                        help="§2.2.81：类平衡指数 β；0=等权（默认）")
    parser.add_argument("--shared-concept-class-balance-cap", type=float, default=None,
                        help="§2.2.81：权重上截断（0=不截断；C317 用 1）")
    parser.add_argument("--shared-concept-logit-bias", default=None,
                        help="§2.2.82：固定 p0h 参考类均值偏置 JSON（{bias,ids,tau}）")
    parser.add_argument("--shared-concept-logit-bias-ema", type=float, default=None,
                        help="§2.2.89：跨 step EMA 追踪类均值 logit；0=关闭（默认）")
    parser.add_argument("--shared-concept-text-grad", action="store_true",
                        default=None,
                        help="§2.2.117：文本 CE 梯度进入文本 token（对称双侧；默认关闭）")
    parser.add_argument("--shared-concept-multi-positive", action="store_true", default=None,
                        help="§2.2.83：同句所有词表词作为均匀正例（默认关闭）")
    parser.add_argument("--shared-concept-token-weight", type=float, default=None,
                        help="§2.2.114：集合值 token MIL（逐词 logsumexp）；默认 0")
    parser.add_argument("--shared-concept-token-coverage-weight", type=float,
                        default=None,
                        help="§2.2.114：覆盖 hinge 权重；默认 0（只监控）")
    parser.add_argument("--shared-concept-token-coverage-gamma", type=float,
                        default=None,
                        help="§2.2.114：覆盖阈值 γ 相对均匀份额 1/S 的比例；默认 0.5")
    parser.add_argument("--shared-concept-token-center", type=int, default=None,
                        help="§2.2.114：1=每图 token 去均值（默认），0=原始余弦")
    parser.add_argument("--shared-concept-token-class-ce", type=int,
                        choices=[0, 1], default=None,
                        help="§2.2.114/C377：1=词类维多标签 CE（替代纯覆盖项）；默认 0")
    parser.add_argument("--residual-queue-weight", type=float, default=None,
                        help="§2.2.84：per-class EMA 残差队列 InfoNCE；默认 0")
    parser.add_argument("--residual-queue-capacity", type=int, default=None,
                        help="§2.2.84：残差 FIFO 队列容量 K；默认 256")
    parser.add_argument("--residual-queue-beta", type=float, default=None,
                        help="§2.2.84：per-class EMA 速率 β；默认 0.05")
    parser.add_argument("--residual-queue-tau", type=float, default=None,
                        help="§2.2.84：残差余弦温度 τ；默认 0.07")
    parser.add_argument("--residual-queue-uniformity-weight", type=float, default=None,
                        help="§2.2.84：队列均匀性塌缩障碍权重；默认 0.1")
    parser.add_argument("--residual-vicreg-weight", type=float, default=None,
                        help="§2.2.85：残差 VICReg（对齐+方差+协方差）；默认 0")
    parser.add_argument("--cross-spectrum-weight", type=float, default=None,
                        help="§2.2.93：白化跨模态谱目标 1-J/d；默认 0（关闭）")
    parser.add_argument("--cross-spectrum-beta", type=float, default=None,
                        help="§2.2.93：跨 step 协方差 EMA 速率 β；默认 0.05")
    parser.add_argument("--cross-spectrum-eps-rel", type=float, default=None,
                        help="§2.2.93：白化相对谱下限（隐式秩截断）；默认 1e-2")
    parser.add_argument("--cross-spectrum-min-rows", type=int, default=None,
                        help="§2.2.93：协方差记忆就绪所需最小提交次数；默认 4")
    parser.add_argument("--cross-modal-bridge-enabled", type=int, default=None,
                        help="§2.2.101：启用无标签正交跨模态桥记忆；默认 0")
    parser.add_argument("--cross-modal-bridge-beta", type=float, default=None,
                        help="§2.2.101：矩记忆 EMA 速率；0=纯累积平均（默认）")
    parser.add_argument("--cross-modal-bridge-min-rows", type=int, default=None,
                        help="§2.2.101：桥就绪所需最小行数；默认 256")
    parser.add_argument("--cross-modal-bridge-solve-every", type=int, default=None,
                        help="§2.2.101：每多少个 optimizer step 刷新旋转 R；默认 25")
    parser.add_argument("--cross-modal-bridge-readout", type=int, default=None,
                        help="§2.2.101：把桥接进 shared_concept 图像侧读出；默认 0")
    parser.add_argument("--cross-modal-bridge-fifo-capacity", type=int, default=None,
                        help="§2.2.140：精确配对行 FIFO 容量；0=关闭（用 EMA 累积矩），"
                             ">0 时必须 >= min_rows")
    parser.add_argument("--cross-modal-bridge-cca-k", type=int, default=None,
                        help="§2.2.140：岭化 CCA 的 canonical 方向数；默认 0（不建）")
    parser.add_argument("--cross-modal-bridge-cca-ridge", type=float, default=None,
                        help="§2.2.140：CCA 相对岭系数；默认 0.1")
    parser.add_argument("--itm-weight", type=float, default=None,
                        help="§2.2.140.1：Z-only 图文匹配判别头权重；默认 0（不创建）")
    parser.add_argument("--itm-pool-rows", type=int, default=None,
                        help="§2.2.140.1：ITM 运行池容量（行）；默认 16")
    parser.add_argument("--itm-max-age-microbatches", type=int, default=None,
                        help="§2.2.140.1：池行最大 age（microbatch 计）；默认 16")
    parser.add_argument("--itm-temperature", type=float, default=None,
                        help="§2.2.140.1：打分温度；默认 1.0")
    parser.add_argument("--itm-detach-features", type=int, default=None,
                        help="§2.2.140.1：detach 共同 Z，只训 reader+头；默认 1")
    parser.add_argument("--shared-concept-center", type=int, default=None,
                        help="§2.2.101：shared_concept 读出先减运行均值；默认 0")
    parser.add_argument("--residual-vicreg-capacity", type=int, default=None,
                        help="§2.2.85：残差 FIFO 队列容量；默认 256")
    parser.add_argument("--residual-vicreg-beta", type=float, default=None,
                        help="§2.2.85：per-class EMA 速率 β；默认 0.05")
    parser.add_argument("--residual-vicreg-align-weight", type=float, default=None,
                        help="§2.2.85：对齐项权重；默认 0.1")
    parser.add_argument("--residual-vicreg-var-weight", type=float, default=None,
                        help="§2.2.85：方差铰链权重；默认 1.0")
    parser.add_argument("--residual-vicreg-var-target", type=float, default=None,
                        help="§2.2.85：每维 std 下限 γ；默认 0.21（C315 exp100）")
    parser.add_argument("--residual-vicreg-cov-weight", type=float, default=None,
                        help="§2.2.85：协方差去相关权重；默认 0.04")
    parser.add_argument("--residual-vicreg-eps", type=float, default=None,
                        help="§2.2.85：std/cos 平滑 eps；默认 1e-6")
    parser.add_argument("--cross-txt-query-residual-scale", type=float, default=None,
                        help="§2.2.86：txt_from_img query 残差比例；默认 1（0=只用 source attention）")
    parser.add_argument("--source-swap-margin-weight", type=float, default=None,
                        help="§2.2.86：源交换重建 margin；默认 0")
    parser.add_argument("--source-swap-margin-m", type=float, default=None,
                        help="§2.2.86：margin 目标间隔；默认 0.2")
    parser.add_argument("--source-swap-margin-capacity", type=int, default=None,
                        help="§2.2.86：donor bank 容量；默认 64")
    parser.add_argument("--icb-weight", type=float, default=None,
                        help="DEV §2.2.215：ICB 原生 token 集合内容绑定权重；默认 0")
    parser.add_argument("--icb-tau", type=float, default=None,
                        help="ICB 固定温度 τ（默认 0.07；预注册固定，不作扫描参数）")
    parser.add_argument("--icb-bank-capacity", type=int, default=None,
                        help="ICB detached FIFO donor bank 容量（默认 64）")
    parser.add_argument("--icb-seed", type=int, default=None,
                        help="ICB random donor 抽样种子（默认 123）")
    parser.add_argument("--icb-objective", type=str, default=None,
                        help="DEV §2.2.219 D：ICB 方向目标 ce / hinge2（默认 ce）")
    parser.add_argument("--icb-hinge-margin", type=float, default=None,
                        help="DEV §2.2.219 D：hinge2 目标 margin m（默认 0.5）")
    parser.add_argument("--teacher-cross-gram-weight", type=float, default=None,
                        help="教师 Gram 锚定跨模态对齐；G=1 旁路（默认 0）")
    parser.add_argument("--teacher-cross-gram-min-pairs", type=int, default=None)
    parser.add_argument("--teacher-cross-gram-eps", type=float, default=None)
    parser.add_argument("--class-gram-weight", type=float, default=None,
                        help="DEV §2.2.109：类均值 Gram 记忆目标（默认 0）；"
                             "需要 shared_concept_weight>0 提供冻结锚行")
    parser.add_argument("--class-gram-eta", type=float, default=None,
                        help="§2.2.109：逐类 EMA 速率下限；η_c=max(η,1/(n_c+1))，默认 0.05")
    parser.add_argument("--class-gram-min-count", type=int, default=None,
                        help="§2.2.109：进入 Gram 的最少类计数，默认 2")
    parser.add_argument("--class-gram-shrink", type=float, default=None,
                        help="§2.2.109：低计数类向类均值的收缩强度 λ，默认 8（0=不收缩）")
    parser.add_argument("--class-gram-eps", type=float, default=None)
    parser.add_argument("--class-gram-spectral-balance", type=float, default=None,
                        help="§2.2.109：目标 Gram 逆二阶谱加权的相对地板 ρ（0=平权，默认 0）")
    parser.add_argument("--instance-retention-weight", type=float, default=None,
                        help="DEV §2.2.125：实例保护（语义商空间 FIFO 码本 CE）权重，默认 0")
    parser.add_argument("--instance-retention-tau", type=float, default=None,
                        help="实例保护的余弦温度，默认 0.07")
    parser.add_argument("--instance-retention-capacity", type=int, default=None,
                        help="每个查询抽样的冻结负例数（不含正例），默认 256")
    parser.add_argument("--instance-retention-seed", type=int, default=None,
                        help="负例抽样的固定种子，默认 1234")
    parser.add_argument("--instance-retention-ckpt", type=str, default=None,
                        help="dev/build_instance_bank.py 导出的 jepa.instance_bank/v1 冻结制品")
    parser.add_argument("--cross-pool-distill-weight", type=float, default=None,
                        help="逐样本跨模态教师蒸馏；B=1 有定义（默认 0）")
    parser.add_argument("--cross-pool-distill-eps", type=float, default=None)
    parser.add_argument("--cross-pool-distill-shared", type=int, choices=[0, 1],
                        default=None,
                        help="两模态共用同一个无 bias 线性教师适配器（DEV §2.2.119.2）")
    parser.add_argument("--cross-pool-distill-lr-mult", type=float, default=None,
                        help="CPD 适配器的 lr 倍率（默认 1.0；短训里 10–30 可让它先拟合）")
    parser.add_argument("--semantic-cone-weight", type=float, default=None,
                        help="语义锥 hinge（DEV §2.2.119.4）；默认 0")
    parser.add_argument("--semantic-cone-tau", type=float, default=None,
                        help="锥阈值 τ∈(0,1]：中心化配对余弦低于 τ 才施力（默认 .5）")
    parser.add_argument("--semantic-cone-text-weight", type=float, default=None,
                        help="文本侧 hinge 权重；0=文本 stop-grad（默认 0）")
    parser.add_argument("--semantic-cone-eps", type=float, default=None)
    parser.add_argument("--semantic-cone-anchor-project", type=lambda v: str(v).lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.119.4(10k)：锥只作用在冻结锚行空间的正交补；默认关")
    parser.add_argument("--semantic-cone-mean-alpha", type=float, default=None,
                        help="锥的 masked-mean EMA 率（1=每个 optimizer step 直接用该 step "
                             "全部 microbatch 均值；默认 .1，过大滞后会自废 hinge）")
    parser.add_argument("--image-gauge-fix", type=lambda v: str(v).lower() in ("1", "true", "yes"),
                        default=None,
                        help="图像侧正交规范固定：R=polar(XcᵀYc) 作用在图像 token Z；默认关")
    parser.add_argument("--image-gauge-fix-init-frame", type=str, default=None,
                        help="配对 npz（image_final_mean/text_final_mean），用于闭式估计 R0")
    parser.add_argument("--image-gauge-fix-ramp-steps", type=int, default=None,
                        help="前 N 步用 polar 插值 ramp 到 R0；0=直接全量")
    parser.add_argument("--image-gauge-fix-track-every", type=int, default=None,
                        help="每 N 步用 FIFO 配对行闭式重估帧；0=固定 init 帧（默认 0）")
    parser.add_argument("--image-gauge-fix-track-rows", type=int, default=None,
                        help="重估帧所需最少行数（默认 256）")
    parser.add_argument("--word-proto-weight-img", type=float, default=None,
                        help="图像样本对文本词原型的多正例 softmax 权重（0=关）")
    parser.add_argument("--word-proto-weight-text", type=float, default=None,
                        help="文本样本对图像词原型的多正例 softmax 权重（0=关）")
    parser.add_argument("--word-proto-tau", type=float, default=None,
                        help="WPA 余弦温度（默认 0.1）")
    parser.add_argument("--word-proto-momentum", type=float, default=None,
                        help="词原型 EMA 动量（默认 0.99）")
    parser.add_argument("--word-proto-min-count", type=float, default=None,
                        help="某词命中数达到该值后才作为原型使用（默认 1）")
    parser.add_argument("--teacher-memory-distill-weight", type=float, default=None,
                        help="冻结教师记忆检索蒸馏；B=1 有定义（默认 0）")
    parser.add_argument("--teacher-memory-capacity", type=int, default=None)
    parser.add_argument("--teacher-memory-min-size", type=int, default=None)
    parser.add_argument("--teacher-memory-min-energy", type=float, default=None)
    parser.add_argument("--teacher-memory-eps", type=float, default=None)
    parser.add_argument("--sample-contrast-freeze-head", type=int, choices=[0, 1],
                        default=None,
                        help="§2.2.119.7：冻结 shared+linear 头并按对数等距谱初始化。"
                             "可训练的共用端定帧力精确为零（命题 A′），只有冻结且"
                             "谱展布足够大才有定帧力；默认 0（逐位旧路径）")
    parser.add_argument("--sample-contrast-head-condition", type=float, default=None,
                        help="冻结臂的谱条件数 κ≥2（默认 10）；定帧力幅度 ∝ 相对谱展布")
    parser.add_argument("--sample-contrast-head-seed", type=int, default=None,
                        help="冻结臂 W_0 的初始化种子（进 checkpoint）")
    parser.add_argument("--sample-pool-slot-weight", type=float, default=None,
                        help="§2.2.52 共享槽级 InfoNCE；默认 0")
    parser.add_argument("--sample-pool-slot-queue", type=int, default=None)
    parser.add_argument("--sample-pool-slot-min-queue", type=int, default=None)
    parser.add_argument("--sample-pool-slot-temperature", type=float, default=None)
    parser.add_argument("--sample-pool-slot-center", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--sample-pool-slot-var-weight", type=float, default=None)
    parser.add_argument("--sample-anticollapse-weight", type=float, default=None,
                        help="P1 样本级队列 VICReg 方差+协方差；默认 0")
    parser.add_argument("--sample-contrast-center", type=int, choices=[0, 1],
                        default=None,
                        help="1=用 target 队列投影均值去共模后再归一化（§2.2.26）")
    parser.add_argument("--sample-contrast-anti-weight", type=float, default=None,
                        help="P2：target 队列投影后的 VICReg 权重；默认 0")
    parser.add_argument("--sample-contrast-anti-gamma", type=float, default=None)
    parser.add_argument("--sample-contrast-anti-cov-weight", type=float, default=None)
    parser.add_argument("--sample-contrast-anti-min-count", type=int, default=None)
    parser.add_argument("--sample-contrast-anti-eps", type=float, default=None)
    parser.add_argument("--sample-window-weight", type=float, default=None,
                        help="P1 当前 optimizer-step 窗口 VICReg；检测即时塌缩（默认 0）")
    parser.add_argument("--sample-anticollapse-var-gamma", type=float, default=None)
    parser.add_argument("--sample-anticollapse-cov-weight", type=float, default=None)
    parser.add_argument("--sample-anticollapse-min-count", type=int, default=None)
    parser.add_argument("--sample-window-min-count", type=int, default=None)
    parser.add_argument("--sample-anticollapse-eps", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-weight", type=float, default=None,
                        help="§2.2.36 冻结教师 g 作队列 key 的样本级 SigLIP/InfoNCE；默认 0")
    parser.add_argument("--teacher-key-contrast-loss", choices=["siglip", "infonce", "pair"],
                        default=None, help="默认 infonce；siglip=逐对 sigmoid；"
                                           "pair=§2.2.48 逐样本配对余弦（无负例）")
    parser.add_argument("--teacher-key-contrast-shared", type=int, choices=[0, 1],
                        default=None, help="1=image/text 共用同一投影头（默认 1）")
    parser.add_argument("--teacher-key-contrast-kind", choices=["linear", "mlp", "identity"],
                        default=None, help="默认 linear；identity 无参数、仅用于 teacher-key 维度相同的 query")
    parser.add_argument("--teacher-key-contrast-queue", type=int, default=None)
    parser.add_argument("--teacher-key-contrast-min-queue", type=int, default=None)
    parser.add_argument("--teacher-key-contrast-temperature", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-bias", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-center", type=int, choices=[0, 1],
                        default=None, help="1=用教师/query 队列均值去共模（默认 1）")
    parser.add_argument("--teacher-key-contrast-energy-weight", type=float, default=None,
                        help="query 中心化残差的总能量下限权重；默认 0")
    parser.add_argument("--teacher-key-contrast-energy-gamma", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-direction",
                        choices=["both", "i2t", "t2i"], default=None,
                        help="§2.2.46 非对称方向：both=旧行为；i2t=只保留 0.5*i2t；"
                             "t2i=只保留 0.5*t2i")
    parser.add_argument("--teacher-key-contrast-hard-neg-k", type=int, default=None,
                        help="§2.2.47 教师相似度硬负例 top-k；0=关闭（默认）")
    parser.add_argument("--teacher-key-contrast-hard-neg-tau", type=float, default=None,
                        help="§2.2.47 假负例门控：key-key cos>=tau 的负键排除；默认 .9")
    parser.add_argument("--teacher-key-contrast-pair-dual-weight", type=float, default=None,
                        help="§2.2.48 pair 模式的 1-cos(q_i,q_t) 权重；默认 0，仅 direction=both")
    parser.add_argument("--teacher-key-text-nomask", type=int, choices=[0, 1],
                        default=None, help="§2.2.48 教师文本 key 用固定长度 no-mask 末位 pooler；默认 0")
    parser.add_argument("--teacher-key-query-source", choices=["content", "tokens"],
                        default=None, help="§2.2.39 query 来源；默认 content")
    parser.add_argument("--frozen-bank-weight", type=float, default=None,
                        help="§2.2.36 4f / §2.2.38 P0 冻结教师 pooled 特征 + 可学习 projection + B=1 bank；默认 0")
    parser.add_argument("--frozen-bank-loss", choices=["siglip", "infonce"], default=None)
    parser.add_argument("--frozen-bank-bias", type=float, default=None)
    parser.add_argument("--frozen-bank-queue", type=int, default=None)
    parser.add_argument("--frozen-bank-min-queue", type=int, default=None)
    parser.add_argument("--frozen-bank-temperature", type=float, default=None)
    parser.add_argument("--frozen-bank-center", type=int, choices=[0, 1], default=None)
    parser.add_argument("--frozen-bank-head-kind", choices=["linear", "mlp"], default=None)
    parser.add_argument("--frozen-bank-shared", type=int, choices=[0, 1], default=None)
    parser.add_argument("--conditional-memory-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--conditional-memory-fresh-size", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-size", type=int, default=None)
    parser.add_argument("--conditional-memory-stats-size", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-tau", type=float, default=None)
    parser.add_argument("--conditional-memory-hard-max-age", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-max-per-cluster", type=int,
                        default=None)
    parser.add_argument("--conditional-memory-min-count", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-size", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-tau", type=float, default=None)
    parser.add_argument("--conditional-memory-cf-max-age", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-max-per-cluster", type=int,
                        default=None)
    parser.add_argument("--conditional-memory-cf-min-count", type=int, default=None)
    parser.add_argument("--teacher-audit-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--teacher-audit-anchor-size", type=int, default=None)
    parser.add_argument("--teacher-audit-audit-size", type=int, default=None)
    parser.add_argument("--teacher-audit-tau-agree", type=float, default=None)
    parser.add_argument("--teacher-audit-tau-disagree", type=float, default=None)
    parser.add_argument("--teacher-audit-fn-tau", type=float, default=None)
    parser.add_argument("--teacher-audit-max-age", type=int, default=None)
    parser.add_argument("--teacher-audit-max-per-cluster", type=int, default=None)
    parser.add_argument("--hard-pair-token-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--hard-pair-token-weight", type=float, default=None)
    parser.add_argument("--hard-pair-token-margin", type=float, default=None)
    parser.add_argument("--hard-pair-token-capacity", type=int, default=None)
    parser.add_argument("--hard-pair-token-min-count", type=int, default=None)
    parser.add_argument("--hard-pair-token-teacher-gate", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--hard-pair-text-token-enable", type=int,
                        choices=[0, 1], default=None,
                        help="对称 image→text token 路由（默认关闭，仅 B=1）")
    parser.add_argument("--hard-pair-text-token-weight", type=float, default=None)
    parser.add_argument("--hard-pair-text-token-margin", type=float, default=None,
                        help="图像重建 MSE 单位的 margin，不能沿用文本 CE 的 nats margin")
    parser.add_argument("--hard-pair-text-token-capacity", type=int, default=None)
    parser.add_argument("--hard-pair-text-token-min-count", type=int, default=None)
    parser.add_argument("--hard-pair-text-token-teacher-gate", type=int,
                        choices=[0, 1], default=None)
    parser.add_argument("--paired-hsic-min-pairs", type=int, default=None,
                        help="HSIC 最少配对序列数，默认 3")
    parser.add_argument("--spectral-smallbatch-mode", choices=["full", "rank_adaptive"],
                        default=None, help="full=完整 C/n-I；rank_adaptive=按 r=min(n-1,d) 重标定 full gauss（非特征子空间选择，R26.0）")
    parser.add_argument("--pooled-spectral-band-target", type=float, default=None,
                        help="§2.2.111 池化谱带目标 PR/d；0=关闭。开启后 pooled 读出经 (z-mu)M+mu")
    parser.add_argument("--pooled-spectral-band-ridge-rel", type=float, default=None)
    parser.add_argument("--pooled-spectral-band-beta", type=float, default=None)
    parser.add_argument("--pooled-spectral-band-min-rows", type=int, default=None)
    parser.add_argument("--pooled-spectral-band-solve-every", type=int, default=None)
    parser.add_argument("--token-var-weight", type=float, default=None,
                        help="§2.2.33 逐序列 token 居中能量下限；默认 0")
    parser.add_argument("--token-var-gamma-img", type=float, default=None,
                        help="§2.2.33 图像 RMS 能量下限；默认 0.2")
    parser.add_argument("--token-var-gamma-txt", type=float, default=None,
                        help="§2.2.33 文本 RMS 能量下限；默认 0.1")
    parser.add_argument("--token-var-eps", type=float, default=None)
    parser.add_argument("--token-rank-sensitive-weight", type=float, default=None,
                        help="§2.2.255 / C775 逐样本文本 token 秩敏感势 L_rank^eps 权重；默认 0（opt-in）")
    parser.add_argument("--token-rank-sensitive-eps", type=float, default=None,
                        help="§2.2.255 秩敏感势正则 eps；默认 1e-8")
    parser.add_argument("--token-center-pr-weight", type=float, default=None,
                        help="能量门控的当前 microbatch 序列内 PR；默认 0（DEV C8）")
    parser.add_argument("--token-center-pr-r-cap", type=int, default=None)
    parser.add_argument("--token-center-pr-energy-low", type=float, default=None)
    parser.add_argument("--token-center-pr-energy-high", type=float, default=None)
    parser.add_argument("--token-center-pr-eps", type=float, default=None)
    parser.add_argument("--token-c9-weight", type=float, default=None,
                        help="C9：逐序列 top-r 锚谱插值匹配；默认 0（DEV）")
    parser.add_argument("--token-c9-r-cap", type=int, default=None)
    parser.add_argument("--token-c9-eta", type=float, default=None)
    parser.add_argument("--token-c9-r99-fraction", type=float, default=None)
    parser.add_argument("--token-c9-min-anchor-energy", type=float, default=None)
    parser.add_argument("--token-c9-energy-low", type=float, default=None)
    parser.add_argument("--token-c9-energy-high", type=float, default=None)
    parser.add_argument("--token-c9-eps", type=float, default=None)
    parser.add_argument("--token-c10-weight", type=float, default=None,
                        help="C10：第 2..r 弱方向单侧地板；默认 0（DEV）")
    parser.add_argument("--token-c10-alpha", type=float, default=None)
    parser.add_argument("--token-c10-r-cap", type=int, default=None)
    parser.add_argument("--token-c10-eps", type=float, default=None)
    parser.add_argument("--token-mid-cos-weight", type=float, default=None,
                        help="C11：指定 frontend block 到冻结锚的逐 token 余弦；默认 0")
    parser.add_argument("--token-mid-cos-block", type=int, default=None)
    parser.add_argument("--token-direct-ctx-weight", type=float, default=None,
                        help="C13：被替换位置 context Z→EMA target 直接余弦；默认 0")
    parser.add_argument("--token-ctx-recon-weight", type=float, default=None,
                        help="C14：masked context 仅在 replaced 位置做同模态重建；默认 0")
    parser.add_argument("--cg-mce-enabled", dest="cg_mce_enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="DEV §2.2.266：CG-MCE-M 同 caption 嵌套掩码软教师开关；默认关闭")
    parser.add_argument("--cg-mce-weight", type=float, default=None,
                        help="DEV §2.2.266：CG-MCE-M 损失权重；默认 0")
    parser.add_argument("--cg-mce-target-ratio", type=float, default=None,
                        help="DEV §2.2.266：目标集 E 占学生掩码位置比例 rho∈(0,1]；默认 0.5")
    parser.add_argument("--cg-mce-tau-teacher", type=float, default=None,
                        help="DEV §2.2.266：教师分布温度；默认 1.0")
    parser.add_argument("--cg-mce-tau-student", type=float, default=None,
                        help="DEV §2.2.266：学生分布温度；默认 1.0")
    parser.add_argument("--cg-mce-hard-anchor", type=float, default=None,
                        help="DEV §2.2.266 M10：硬锚定混合教师 α∈[0,1]；0 纯软，1 退化为硬 CE；默认 0")
    parser.add_argument("--cg-mce-chunk-rows", type=int, default=None,
                        help="DEV §2.2.266：词表 softmax/CE 分块行数；默认 256")
    parser.add_argument("--token-center-cos-weight", type=float, default=None,
                        help="C15：文本逐序列居中 context→frozen anchor 余弦；默认 0")
    parser.add_argument("--token-center-cos-img-weight", type=float, default=None,
                        help="C15：图像逐序列居中 context→frozen anchor 余弦；默认 0")
    parser.add_argument("--token-frontend-center-cos-weight", type=float, default=None,
                        help="C16：文本 frontend 最终 norm 输出的居中 anchor 余弦；默认 0")
    parser.add_argument("--token-frontend-center-anchor-img-weight", type=float, default=None,
                        help="C78：图像 frontend norm 的锚能量归一化残差，默认 0")
    parser.add_argument("--token-frontend-center-cos-img-weight", type=float, default=None,
                        help="C16：图像 frontend 最终 norm 输出的居中 anchor 余弦；默认 0")
    parser.add_argument("--token-c17-weight", type=float, default=None,
                        help="C17：文本 anchor 特征方向白化残差；默认 0（DEV）")
    parser.add_argument("--token-c17-img-weight", type=float, default=None,
                        help="C17：图像同构项；默认 0（DEV）")
    parser.add_argument("--token-c17-rho", type=float, default=None)
    parser.add_argument("--token-c17-r-cap", type=int, default=None)
    parser.add_argument("--token-c17-eps", type=float, default=None)
    parser.add_argument("--share-frontend-proj",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--frontend-proj-kind", choices=["mlp", "linear_iso"],
                        default=None)
    parser.add_argument("--frontend-proj-seed", type=int, default=None)
    parser.add_argument("--image-flow-weight", type=float, default=None,
                        help="C161 图像输出空间 patch flow 权重；默认0，不创建新分支")
    parser.add_argument("--image-flow-sample-steps", type=int, default=None,
                        help="C161 Euler 采样步数，仅生成/评价使用")
    parser.add_argument("--unified-gen-curriculum",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启统一重建–生成课程权重调度：w_cross 按步数先开，w_gen 需 source gate 或回退上界（默认 False=不改变任何损失权重）")
    parser.add_argument("--gen-ramp-start", type=float, default=None,
                        help="跨模态权重开始上升的归一化步数（默认 0.55，T1 打开）")
    parser.add_argument("--gen-ramp-end", type=float, default=None,
                        help="跨模态权重达 1 的归一化步数（默认 0.85）；<=start 时直接置 1")
    parser.add_argument("--source-gate-max-frac", type=float, default=None,
                        help="源依赖门回退上界（默认 0.9）：t≥此值强制开放生成，只影响 w_gen 调度")
    parser.add_argument("--source-gate-value",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="读入 dev/eval_source_gate.py 的 decision.source_gate（只读评测结果，不参与反传；默认 False）")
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


def optin_config_kwargs(args, _scon_ids=(), _scon_prior=(), _scon_bias=(), _wp_holdout=()):
    """返回 opt-in MJEPAConfig 字段的关键字参数。"""
    return dict(
        image_connector_token_adapter_rank=int(
            args.image_connector_token_adapter_rank or 0),
        pooled_frame_weight=args.pooled_frame_weight,
        teacher_anchor_frame=bool(args.teacher_anchor_frame
                                  if args.teacher_anchor_frame is not None else 0.0),
        teacher_anchor_lam=args.teacher_anchor_lam,
        teacher_anchor_decay=args.teacher_anchor_decay,
        teacher_anchor_refresh=args.teacher_anchor_refresh,
        teacher_anchor_min_rows=args.teacher_anchor_min_rows,
        teacher_anchor_dim=args.teacher_anchor_dim,
        adaptive_frame=args.adaptive_frame or "off",
        adaptive_frame_k=args.adaptive_frame_k or 0,
        adaptive_frame_center=bool(args.adaptive_frame_center
                                   if args.adaptive_frame_center is not None else True),
        adaptive_frame_momentum=(args.adaptive_frame_momentum
                                 if args.adaptive_frame_momentum is not None else 0.02),
        adaptive_frame_lam=(args.adaptive_frame_lam
                            if args.adaptive_frame_lam is not None else 1e-2),
        adaptive_frame_decay=(args.adaptive_frame_decay
                              if args.adaptive_frame_decay is not None else 1.0),
        adaptive_frame_refresh=(args.adaptive_frame_refresh
                                if args.adaptive_frame_refresh is not None else 25),
        adaptive_frame_min_rows=(args.adaptive_frame_min_rows
                                 if args.adaptive_frame_min_rows is not None else 64),
        adaptive_frame_tau=(args.adaptive_frame_tau
                            if args.adaptive_frame_tau is not None else 0.07),
        adaptive_frame_var_weight=(args.adaptive_frame_var_weight
                                   if args.adaptive_frame_var_weight is not None else 0.01),
        adaptive_frame_queue_size=(args.adaptive_frame_queue_size
                                   if args.adaptive_frame_queue_size is not None else 256),
        adaptive_frame_dual_eps=(args.adaptive_frame_dual_eps
                                 if args.adaptive_frame_dual_eps is not None else 0.01),
        adaptive_frame_dual_eta=(args.adaptive_frame_dual_eta
                                 if args.adaptive_frame_dual_eta is not None else 0.01),
        adaptive_frame_dual_lambda0=(args.adaptive_frame_dual_lambda0
                                     if args.adaptive_frame_dual_lambda0 is not None else 1.0),
        adaptive_frame_dual_lambda_max=(args.adaptive_frame_dual_lambda_max
                                        if args.adaptive_frame_dual_lambda_max is not None else 100.0),
        adaptive_frame_sync_readout=bool(args.adaptive_frame_sync_readout
                                         if args.adaptive_frame_sync_readout is not None else False),
        token_trace_norm_weight=args.token_trace_norm_weight,
        token_mpr_weight=args.token_mpr_weight,
        token_mpr_r_cap=args.token_mpr_r_cap,
        token_mpr_eps=args.token_mpr_eps,
        token_corr_weight=args.token_corr_weight,
        token_corr_var_eps=args.token_corr_var_eps,
        text_embedding_init=args.text_embedding_init,
        text_embedding_init_path=args.text_embedding_init_path,
        text_embedding_projection=args.text_embedding_projection,
        token_within_weight=args.token_within_weight,
        pooled_mean_pr_weight=args.pooled_mean_pr_weight,
        pooled_mean_pr_eps=args.pooled_mean_pr_eps,
        pooled_mean_pr_memory_capacity=args.pooled_mean_pr_memory_capacity,
        pooled_mean_pr_memory_max_age=args.pooled_mean_pr_memory_max_age,
        pooled_mean_pr_target_r=args.pooled_mean_pr_target_r,
        pooled_mean_pr_ema_beta=args.pooled_mean_pr_ema_beta,
        pooled_mean_pr_side=args.pooled_mean_pr_side,
        token_pos_spectral_weight=args.token_pos_spectral_weight,
        token_within_pr_weight=args.token_within_pr_weight,
        token_group_pr_r_goal=args.token_group_pr_r_goal,
        token_group_pr_eps=args.token_group_pr_eps,
        token_within_energy_weight=args.token_within_energy_weight,
        token_pos_energy_weight=args.token_pos_energy_weight,
        token_group_energy_tau=args.token_group_energy_tau,
        token_group_energy_std_eps=args.token_group_energy_std_eps,
        token_group_energy_gate=args.token_group_energy_gate,
        token_group_energy_q0=args.token_group_energy_q0,
        token_group_energy_q1=args.token_group_energy_q1,
        paired_hsic_weight=args.paired_hsic_weight,
        paired_hsic_sigma=args.paired_hsic_sigma,
        paired_hsic_min_pairs=args.paired_hsic_min_pairs,
        paired_contrast_weight=args.paired_contrast_weight,
        paired_contrast_temperature=args.paired_contrast_temperature,
        paired_contrast_warmup_steps=args.paired_contrast_warmup_steps,
        paired_contrast_source=args.paired_contrast_source,
        caption_bow_weight=args.caption_bow_weight,
        shared_concept_weight=args.shared_concept_weight,
        shared_concept_lexicon_ids=_scon_ids,
        shared_concept_anchor_ckpt=args.shared_concept_anchor_ckpt,
        shared_concept_tau=args.shared_concept_tau,
        shared_concept_image_weight=args.shared_concept_image_weight,
        shared_concept_text_weight=args.shared_concept_text_weight,
        shared_concept_text_grad=bool(args.shared_concept_text_grad),
        shared_concept_min_rows=args.shared_concept_min_rows,
        shared_concept_class_prior=_scon_prior,
        shared_concept_class_balance=args.shared_concept_class_balance,
        shared_concept_class_balance_cap=args.shared_concept_class_balance_cap,
        shared_concept_logit_bias=_scon_bias,
        shared_concept_logit_bias_ema=(
            float(args.shared_concept_logit_bias_ema)
            if getattr(args, "shared_concept_logit_bias_ema", None) is not None else 0.0),
        shared_concept_multi_positive=args.shared_concept_multi_positive,
        shared_concept_token_weight=args.shared_concept_token_weight,
        shared_concept_token_coverage_weight=(
            args.shared_concept_token_coverage_weight),
        shared_concept_token_coverage_gamma=(
            args.shared_concept_token_coverage_gamma),
        shared_concept_token_center=(
            None if args.shared_concept_token_center is None
            else bool(args.shared_concept_token_center)),
        shared_concept_token_class_ce=(
            None if args.shared_concept_token_class_ce is None
            else bool(args.shared_concept_token_class_ce)),
        residual_queue_weight=args.residual_queue_weight,
        residual_queue_capacity=args.residual_queue_capacity,
        residual_queue_beta=args.residual_queue_beta,
        residual_queue_tau=args.residual_queue_tau,
        residual_queue_uniformity_weight=args.residual_queue_uniformity_weight,
        residual_vicreg_weight=args.residual_vicreg_weight,
        cross_spectrum_weight=args.cross_spectrum_weight,
        cross_spectrum_beta=args.cross_spectrum_beta,
        cross_spectrum_eps_rel=args.cross_spectrum_eps_rel,
        cross_spectrum_min_rows=args.cross_spectrum_min_rows,
        cross_modal_bridge_enabled=(
            None if args.cross_modal_bridge_enabled is None
            else bool(args.cross_modal_bridge_enabled)),
        cross_modal_bridge_beta=args.cross_modal_bridge_beta,
        cross_modal_bridge_min_rows=args.cross_modal_bridge_min_rows,
        cross_modal_bridge_solve_every=args.cross_modal_bridge_solve_every,
        cross_modal_bridge_readout=(
            None if args.cross_modal_bridge_readout is None
            else bool(args.cross_modal_bridge_readout)),
        cross_modal_bridge_fifo_capacity=args.cross_modal_bridge_fifo_capacity,
        cross_modal_bridge_cca_k=args.cross_modal_bridge_cca_k,
        cross_modal_bridge_cca_ridge=args.cross_modal_bridge_cca_ridge,
        itm_weight=args.itm_weight,
        itm_pool_rows=args.itm_pool_rows,
        itm_max_age_microbatches=args.itm_max_age_microbatches,
        itm_temperature=args.itm_temperature,
        itm_detach_features=(
            None if args.itm_detach_features is None
            else bool(args.itm_detach_features)),
        shared_concept_center=(
            None if args.shared_concept_center is None
            else bool(args.shared_concept_center)),
        residual_vicreg_capacity=args.residual_vicreg_capacity,
        residual_vicreg_beta=args.residual_vicreg_beta,
        residual_vicreg_align_weight=args.residual_vicreg_align_weight,
        residual_vicreg_var_weight=args.residual_vicreg_var_weight,
        residual_vicreg_var_target=args.residual_vicreg_var_target,
        residual_vicreg_cov_weight=args.residual_vicreg_cov_weight,
        residual_vicreg_eps=args.residual_vicreg_eps,
        cross_txt_query_residual_scale=args.cross_txt_query_residual_scale,
        source_swap_margin_weight=args.source_swap_margin_weight,
        source_swap_margin_m=args.source_swap_margin_m,
        source_swap_margin_capacity=args.source_swap_margin_capacity,
        icb_weight=args.icb_weight,
        icb_tau=args.icb_tau,
        icb_bank_capacity=args.icb_bank_capacity,
        icb_seed=args.icb_seed,
        icb_objective=args.icb_objective,
        icb_hinge_margin=args.icb_hinge_margin,
        teacher_cross_gram_weight=args.teacher_cross_gram_weight,
        teacher_cross_gram_min_pairs=args.teacher_cross_gram_min_pairs,
        teacher_cross_gram_eps=args.teacher_cross_gram_eps,
        class_gram_weight=args.class_gram_weight,
        class_gram_eta=args.class_gram_eta,
        class_gram_min_count=args.class_gram_min_count,
        class_gram_shrink=args.class_gram_shrink,
        class_gram_eps=args.class_gram_eps,
        class_gram_spectral_balance=args.class_gram_spectral_balance,
        instance_retention_weight=args.instance_retention_weight,
        instance_retention_tau=args.instance_retention_tau,
        instance_retention_capacity=args.instance_retention_capacity,
        instance_retention_seed=args.instance_retention_seed,
        instance_retention_ckpt=(args.instance_retention_ckpt or None),
        cross_pool_distill_weight=args.cross_pool_distill_weight,
        cross_pool_distill_eps=args.cross_pool_distill_eps,
        cross_pool_distill_shared=(None if args.cross_pool_distill_shared is None
                                   else bool(args.cross_pool_distill_shared)),
        cross_pool_distill_lr_mult=args.cross_pool_distill_lr_mult,
        semantic_cone_weight=args.semantic_cone_weight,
        semantic_cone_tau=args.semantic_cone_tau,
        semantic_cone_text_weight=args.semantic_cone_text_weight,
        semantic_cone_eps=args.semantic_cone_eps,
        semantic_cone_mean_alpha=args.semantic_cone_mean_alpha,
        semantic_cone_anchor_project=args.semantic_cone_anchor_project,
        image_gauge_fix=args.image_gauge_fix,
        image_gauge_fix_init_frame=args.image_gauge_fix_init_frame,
        image_gauge_fix_ramp_steps=args.image_gauge_fix_ramp_steps,
        image_gauge_fix_track_every=args.image_gauge_fix_track_every,
        image_gauge_fix_track_rows=args.image_gauge_fix_track_rows,
        word_proto_weight_img=args.word_proto_weight_img,
        word_proto_weight_text=args.word_proto_weight_text,
        word_proto_tau=args.word_proto_tau,
        word_proto_momentum=args.word_proto_momentum,
        word_proto_min_count=args.word_proto_min_count,
        word_proto_holdout=_wp_holdout,
        teacher_memory_distill_weight=args.teacher_memory_distill_weight,
        teacher_memory_capacity=args.teacher_memory_capacity,
        teacher_memory_min_size=args.teacher_memory_min_size,
        teacher_memory_min_energy=args.teacher_memory_min_energy,
        teacher_memory_eps=args.teacher_memory_eps,
        sample_contrast_freeze_head=(None if args.sample_contrast_freeze_head is None
                                     else bool(args.sample_contrast_freeze_head)),
        sample_contrast_head_condition=args.sample_contrast_head_condition,
        sample_contrast_head_seed=args.sample_contrast_head_seed,
        sample_pool_slot_weight=args.sample_pool_slot_weight,
        sample_pool_slot_queue=args.sample_pool_slot_queue,
        sample_pool_slot_min_queue=args.sample_pool_slot_min_queue,
        sample_pool_slot_temperature=args.sample_pool_slot_temperature,
        sample_pool_slot_center=args.sample_pool_slot_center,
        sample_pool_slot_var_weight=args.sample_pool_slot_var_weight,
        sample_anticollapse_weight=args.sample_anticollapse_weight,
        sample_contrast_center=(None if args.sample_contrast_center is None
                                else bool(args.sample_contrast_center)),
        sample_contrast_anti_weight=args.sample_contrast_anti_weight,
        sample_contrast_anti_gamma=args.sample_contrast_anti_gamma,
        sample_contrast_anti_cov_weight=args.sample_contrast_anti_cov_weight,
        sample_contrast_anti_min_count=args.sample_contrast_anti_min_count,
        sample_contrast_anti_eps=args.sample_contrast_anti_eps,
        sample_window_weight=args.sample_window_weight,
        sample_anticollapse_var_gamma=args.sample_anticollapse_var_gamma,
        sample_anticollapse_cov_weight=args.sample_anticollapse_cov_weight,
        sample_anticollapse_min_count=args.sample_anticollapse_min_count,
        sample_window_min_count=args.sample_window_min_count,
        sample_anticollapse_eps=args.sample_anticollapse_eps,
        teacher_key_contrast_weight=args.teacher_key_contrast_weight,
        teacher_key_contrast_loss=args.teacher_key_contrast_loss,
        teacher_key_contrast_shared=(None if args.teacher_key_contrast_shared is None
                                     else bool(args.teacher_key_contrast_shared)),
        teacher_key_contrast_kind=args.teacher_key_contrast_kind,
        teacher_key_contrast_queue=args.teacher_key_contrast_queue,
        teacher_key_contrast_min_queue=args.teacher_key_contrast_min_queue,
        teacher_key_contrast_temperature=args.teacher_key_contrast_temperature,
        teacher_key_contrast_bias=args.teacher_key_contrast_bias,
        teacher_key_contrast_center=(None if args.teacher_key_contrast_center is None
                                     else bool(args.teacher_key_contrast_center)),
        teacher_key_contrast_energy_weight=args.teacher_key_contrast_energy_weight,
        teacher_key_contrast_energy_gamma=args.teacher_key_contrast_energy_gamma,
        teacher_key_contrast_direction=args.teacher_key_contrast_direction,
        teacher_key_contrast_hard_neg_k=args.teacher_key_contrast_hard_neg_k,
        teacher_key_contrast_hard_neg_tau=args.teacher_key_contrast_hard_neg_tau,
        teacher_key_contrast_pair_dual_weight=args.teacher_key_contrast_pair_dual_weight,
        teacher_key_text_nomask=(None if args.teacher_key_text_nomask is None
                                 else bool(args.teacher_key_text_nomask)),
        teacher_key_query_frozen=(args.teacher_key_query_ckpt is not None),
        teacher_key_query_source=args.teacher_key_query_source,
        frozen_bank_weight=args.frozen_bank_weight,
        frozen_bank_loss=args.frozen_bank_loss,
        frozen_bank_bias=args.frozen_bank_bias,
        frozen_bank_queue=args.frozen_bank_queue,
        frozen_bank_min_queue=args.frozen_bank_min_queue,
        frozen_bank_temperature=args.frozen_bank_temperature,
        frozen_bank_center=(None if args.frozen_bank_center is None
                            else bool(args.frozen_bank_center)),
        frozen_bank_head_kind=args.frozen_bank_head_kind,
        frozen_bank_shared=(None if args.frozen_bank_shared is None
                            else bool(args.frozen_bank_shared)),
        conditional_memory_enable=(
            None if args.conditional_memory_enable is None
            else bool(args.conditional_memory_enable)),
        conditional_memory_fresh_size=args.conditional_memory_fresh_size,
        conditional_memory_hard_size=args.conditional_memory_hard_size,
        conditional_memory_stats_size=args.conditional_memory_stats_size,
        conditional_memory_hard_tau=args.conditional_memory_hard_tau,
        conditional_memory_hard_max_age=args.conditional_memory_hard_max_age,
        conditional_memory_hard_max_per_cluster=(
            args.conditional_memory_hard_max_per_cluster),
        conditional_memory_min_count=args.conditional_memory_min_count,
        conditional_memory_cf_size=args.conditional_memory_cf_size,
        conditional_memory_cf_tau=args.conditional_memory_cf_tau,
        conditional_memory_cf_max_age=args.conditional_memory_cf_max_age,
        conditional_memory_cf_max_per_cluster=args.conditional_memory_cf_max_per_cluster,
        conditional_memory_cf_min_count=args.conditional_memory_cf_min_count,
        teacher_audit_enable=(
            None if args.teacher_audit_enable is None
            else bool(args.teacher_audit_enable)),
        teacher_audit_anchor_size=args.teacher_audit_anchor_size,
        teacher_audit_audit_size=args.teacher_audit_audit_size,
        teacher_audit_tau_agree=args.teacher_audit_tau_agree,
        teacher_audit_tau_disagree=args.teacher_audit_tau_disagree,
        teacher_audit_fn_tau=args.teacher_audit_fn_tau,
        teacher_audit_max_age=args.teacher_audit_max_age,
        teacher_audit_max_per_cluster=args.teacher_audit_max_per_cluster,
        hard_pair_token_enable=(
            None if args.hard_pair_token_enable is None
            else bool(args.hard_pair_token_enable)),
        hard_pair_token_weight=args.hard_pair_token_weight,
        hard_pair_token_margin=args.hard_pair_token_margin,
        hard_pair_token_capacity=args.hard_pair_token_capacity,
        hard_pair_token_min_count=args.hard_pair_token_min_count,
        hard_pair_token_teacher_gate=(
            None if args.hard_pair_token_teacher_gate is None
            else bool(args.hard_pair_token_teacher_gate)),
        hard_pair_text_token_enable=(
            None if args.hard_pair_text_token_enable is None
            else bool(args.hard_pair_text_token_enable)),
        hard_pair_text_token_weight=args.hard_pair_text_token_weight,
        hard_pair_text_token_margin=args.hard_pair_text_token_margin,
        hard_pair_text_token_capacity=args.hard_pair_text_token_capacity,
        hard_pair_text_token_min_count=args.hard_pair_text_token_min_count,
        hard_pair_text_token_teacher_gate=(
            None if args.hard_pair_text_token_teacher_gate is None
            else bool(args.hard_pair_text_token_teacher_gate)),
        spectral_smallbatch_mode=args.spectral_smallbatch_mode,
        pooled_spectral_band_target=args.pooled_spectral_band_target,
        pooled_spectral_band_ridge_rel=args.pooled_spectral_band_ridge_rel,
        pooled_spectral_band_beta=args.pooled_spectral_band_beta,
        pooled_spectral_band_min_rows=args.pooled_spectral_band_min_rows,
        pooled_spectral_band_solve_every=args.pooled_spectral_band_solve_every,
        token_var_weight=args.token_var_weight,
        token_var_gamma_img=args.token_var_gamma_img,
        token_var_gamma_txt=args.token_var_gamma_txt,
        token_var_eps=args.token_var_eps,
        token_rank_sensitive_weight=args.token_rank_sensitive_weight,
        token_rank_sensitive_eps=args.token_rank_sensitive_eps,
        token_center_pr_weight=args.token_center_pr_weight,
        token_center_pr_r_cap=args.token_center_pr_r_cap,
        token_center_pr_energy_low=args.token_center_pr_energy_low,
        token_center_pr_energy_high=args.token_center_pr_energy_high,
        token_center_pr_eps=args.token_center_pr_eps,
        token_c9_weight=args.token_c9_weight,
        token_c9_r_cap=args.token_c9_r_cap,
        token_c9_eta=args.token_c9_eta,
        token_c9_r99_fraction=args.token_c9_r99_fraction,
        token_c9_min_anchor_energy=args.token_c9_min_anchor_energy,
        token_c9_energy_low=args.token_c9_energy_low,
        token_c9_energy_high=args.token_c9_energy_high,
        token_c9_eps=args.token_c9_eps,
        token_c10_weight=args.token_c10_weight,
        token_c10_alpha=args.token_c10_alpha,
        token_c10_r_cap=args.token_c10_r_cap,
        token_c10_eps=args.token_c10_eps,
        token_mid_cos_weight=args.token_mid_cos_weight,
        token_mid_cos_block=args.token_mid_cos_block,
        token_direct_ctx_weight=args.token_direct_ctx_weight,
        token_ctx_recon_weight=args.token_ctx_recon_weight,
        cg_mce_enabled=args.cg_mce_enabled,
        cg_mce_weight=args.cg_mce_weight,
        cg_mce_target_ratio=args.cg_mce_target_ratio,
        cg_mce_tau_teacher=args.cg_mce_tau_teacher,
        cg_mce_tau_student=args.cg_mce_tau_student,
        cg_mce_hard_anchor=args.cg_mce_hard_anchor,
        cg_mce_chunk_rows=args.cg_mce_chunk_rows,
        token_center_cos_weight=args.token_center_cos_weight,
        token_center_cos_img_weight=args.token_center_cos_img_weight,
        token_frontend_center_cos_weight=args.token_frontend_center_cos_weight,
        token_frontend_center_cos_img_weight=args.token_frontend_center_cos_img_weight,
        token_frontend_center_anchor_img_weight=args.token_frontend_center_anchor_img_weight,
        token_c17_weight=args.token_c17_weight,
        token_c17_img_weight=args.token_c17_img_weight,
        token_c17_rho=args.token_c17_rho,
        token_c17_r_cap=args.token_c17_r_cap,
        token_c17_eps=args.token_c17_eps,
        cross_pred_target_weights=args.cross_pred_target_weights,
        region_jepa_weight=args.region_jepa_weight,
        region_jepa_max_groups=args.region_jepa_max_groups,
        region_phrase_margin_weight=args.region_phrase_margin_weight,
        region_phrase_margin=args.region_phrase_margin,
        region_phrase_margin_max_groups=args.region_phrase_margin_max_groups,
        asv_verifier_weight=args.asv_verifier_weight,
        asv_verifier_margin=args.asv_verifier_margin,
        asv_verifier_eps=args.asv_verifier_eps,
        stat_pred_weight=args.stat_pred_weight,
        stat_pred_img_weight=args.stat_pred_img_weight,
        stat_pred_rank=args.stat_pred_rank,
        stat_pred_hidden_ratio=args.stat_pred_hidden_ratio,
        stat_pred_seed=args.stat_pred_seed,
        stat_pred_hidden_dim=args.stat_pred_hidden_dim,
        source_word_readout_weight=args.source_word_readout_weight,
        source_word_readout_tau=args.source_word_readout_tau,
        source_word_readout_chunk=args.source_word_readout_chunk,
        source_word_readout_recompute=args.source_word_readout_recompute,
        source_word_readout_detach_source=args.source_word_readout_detach_source,
        source_word_readout_init=args.source_word_readout_init,
        source_word_readout_freeze=args.source_word_readout_freeze,
        word_readout_bank=args.word_readout_bank,
        word_readout_bank_capacity=args.word_readout_bank_capacity,
        word_readout_bank_refit_every=args.word_readout_bank_refit_every,
        good_view_enabled=args.good_view_enabled,
        good_view_data=args.good_view_data,
        good_view_target=args.good_view_target,
        good_view_crop=args.good_view_crop,
        good_view_random_caption=args.good_view_random_caption,
        cross_cf_weight=args.cross_cf_weight,
        cross_cf_margin=args.cross_cf_margin,
        cross_cf_other_detach=args.cross_cf_other_detach,
        cross_target_logit_weight=args.cross_target_logit_weight,
        cross_ms_weight=args.cross_ms_weight,
        cross_ms_max_sources=args.cross_ms_max_sources,
        cross_ms_other_detach=args.cross_ms_other_detach,
        cross_zero_util_weight=args.cross_zero_util_weight,
        cross_zero_util_margin=args.cross_zero_util_margin,
        minimal_pair_enable=(
            None if args.minimal_pair_enable is None
            else bool(args.minimal_pair_enable)),
        minimal_pair_weight=args.minimal_pair_weight,
        minimal_pair_margin=args.minimal_pair_margin,
        minimal_pair_lexicon=(args.minimal_pair_lexicon or None),
        minimal_pair_require_scene_filter=(
            None if args.minimal_pair_require_scene_filter is None
            else bool(args.minimal_pair_require_scene_filter)),
        minimal_pair_delta_reference=(
            None if args.minimal_pair_delta_reference is None
            else bool(args.minimal_pair_delta_reference)),
        content_word_head_enable=(
            None if args.content_word_head_enable is None
            else bool(args.content_word_head_enable)),
        content_word_head_weight=args.content_word_head_weight,
        content_word_head_ids=(args.content_word_head_ids or None),
        snc_enable=(None if args.snc_enable is None else bool(args.snc_enable)),
        snc_weight=args.snc_weight,
        snc_tau=args.snc_tau,
        snc_eps=args.snc_eps,
        snc_answer_ids=(args.snc_answer_ids or None),
        snc_donor_capacity=args.snc_donor_capacity,
        snc_donor_ce_weight=args.snc_donor_ce_weight,
        cross_txt_attn_topk=args.cross_txt_attn_topk,
        cross_txt_attn_temp=args.cross_txt_attn_temp,
        cross_txt_attn_temp_learnable=args.cross_txt_attn_temp_learnable,
        cross_txt_extra_slots=args.cross_txt_extra_slots,
        cross_txt_slot_specific=args.cross_txt_slot_specific,
        cross_txt_slot_rank=args.cross_txt_slot_rank,
        cross_txt_slot_gamma=args.cross_txt_slot_gamma,
        relation_field_k=args.relation_field_k,
        relation_field_rank=args.relation_field_rank,
        relation_field_lambda=args.relation_field_lambda,
        relation_field_eta=args.relation_field_eta,
        cross_txt_q_adapter_ratio=args.cross_txt_q_adapter_ratio,
        cross_txt_q_adapter_beta=args.cross_txt_q_adapter_beta,
        cross_txt_q_adapter_threshold=args.cross_txt_q_adapter_threshold,
        cross_txt_q_adapter_gamma=args.cross_txt_q_adapter_gamma,
        cross_txt_bypass=args.cross_txt_bypass,
        cross_txt_bypass_scale=args.cross_txt_bypass_scale,
        cross_txt_bypass_rank=args.cross_txt_bypass_rank,
        canonical_distill_weight=args.canonical_distill_weight,
        canonical_frame_path=args.canonical_frame_path,
        canonical_k=args.canonical_k,
        canonical_source=args.canonical_source or "frontend",
        canonical_objective=args.canonical_objective or "self",
        canonical_head_init=args.canonical_head_init or "",
        canonical_head_frozen=bool(args.canonical_head_frozen or 0),
        relational_metric_weight=args.relational_metric_weight,
        relational_metric_queue=args.relational_metric_queue,
        relational_metric_min_rows=args.relational_metric_min_rows,
        relational_metric_image_weight=args.relational_metric_image_weight,
        relational_metric_text_weight=args.relational_metric_text_weight,
        relational_metric_center=args.relational_metric_center,
        relational_metric_joint=args.relational_metric_joint,
        relational_metric_paired_weight=args.relational_metric_paired_weight,
        relational_metric_nce_weight=args.relational_metric_nce_weight,
        relational_metric_nce_tau=args.relational_metric_nce_tau,
        image_gauge_fix_position=args.image_gauge_fix_position,
        shared_subspace_distill_weight=args.shared_subspace_distill_weight,
        shared_subspace_distill_k=args.shared_subspace_distill_k,
        shared_subspace_distill_fifo=args.shared_subspace_distill_fifo,
        shared_subspace_distill_warmup_rows=args.shared_subspace_distill_warmup_rows,
        shared_subspace_distill_refit_rows=args.shared_subspace_distill_refit_rows,
        shared_subspace_distill_cca_ridge=args.shared_subspace_distill_cca_ridge,
        shared_subspace_distill_adapter_ridge=args.shared_subspace_distill_adapter_ridge,
        shared_subspace_distill_side=args.shared_subspace_distill_side,
        shared_subspace_distill_target=args.shared_subspace_distill_target,
        shared_subspace_distill_init=(
            args.shared_subspace_distill_init
            if args.shared_subspace_distill_init is not None else ""),
        teacher_token_anchor_weight=args.teacher_token_anchor_weight,
        teacher_token_anchor_seed=args.teacher_token_anchor_seed,
        teacher_global_token=args.teacher_global_token,
        teacher_global_token_seed=args.teacher_global_token_seed,
        teacher_global_pred_weight=args.teacher_global_pred_weight,
        teacher_global_pred_hidden=args.teacher_global_pred_hidden,
        teacher_global_pred_anti_weight=args.teacher_global_pred_anti_weight,
        teacher_global_pred_anti_gamma=args.teacher_global_pred_anti_gamma,
        teacher_global_pred_anti_cov=args.teacher_global_pred_anti_cov,
        teacher_global_pred_anti_min_count=args.teacher_global_pred_anti_min_count,
        teacher_global_pred_anti_queue=args.teacher_global_pred_anti_queue,
        teacher_global_pred_anti_eps=args.teacher_global_pred_anti_eps,
        raw_teacher_mean_weight=args.raw_teacher_mean_weight,
        raw_teacher_mean_target_center=(
            None if args.raw_teacher_mean_target_center is None
            else bool(args.raw_teacher_mean_target_center)),
        raw_teacher_mean_target_center_window=(
            args.raw_teacher_mean_target_center_window),
        raw_teacher_shared_proj=args.raw_teacher_shared_proj,
        raw_teacher_shared_mode=args.raw_teacher_shared_mode,
        raw_teacher_wc_basis=args.raw_teacher_wc_basis,
        raw_teacher_wc_weight=args.raw_teacher_wc_weight,
        raw_teacher_pgct_weight=args.raw_teacher_pgct_weight,
        raw_teacher_pgct_mode=args.raw_teacher_pgct_mode,
        raw_teacher_pgct_basis=args.raw_teacher_pgct_basis,
        raw_teacher_pgct_private_weight=args.raw_teacher_pgct_private_weight,
        raw_teacher_pgct_metric_norm=args.raw_teacher_pgct_metric_norm,
        raw_teacher_pgct_stopgrad=(
            None if args.raw_teacher_pgct_stopgrad is None
            else bool(args.raw_teacher_pgct_stopgrad)),
        raw_teacher_pgct_mask_seed=args.raw_teacher_pgct_mask_seed,
        raw_teacher_pgct_mask_ratio=args.raw_teacher_pgct_mask_ratio,
        raw_teacher_pgct_online_capacity=args.raw_teacher_pgct_online_capacity,
        raw_teacher_pgct_online_min_fit=args.raw_teacher_pgct_online_min_fit,
        raw_teacher_pgct_online_refit_every=args.raw_teacher_pgct_online_refit_every,
        raw_teacher_pgct_ridge=args.raw_teacher_pgct_ridge,
        raw_teacher_pgct_cov_ridge=args.raw_teacher_pgct_cov_ridge,
        raw_teacher_bltca_weight=args.raw_teacher_bltca_weight,
        raw_teacher_bltca_basis=args.raw_teacher_bltca_basis,
        raw_teacher_bltca_operator=args.raw_teacher_bltca_operator,
        raw_teacher_bltca_private_weight=args.raw_teacher_bltca_private_weight,
        raw_teacher_bltca_alpha_sh_image=args.raw_teacher_bltca_alpha_sh_image,
        raw_teacher_bltca_alpha_sh_text=args.raw_teacher_bltca_alpha_sh_text,
        raw_teacher_bltca_alpha_pr_image=args.raw_teacher_bltca_alpha_pr_image,
        raw_teacher_bltca_alpha_pr_text=args.raw_teacher_bltca_alpha_pr_text,
        raw_teacher_obdc_weight=args.raw_teacher_obdc_weight,
        raw_teacher_obdc_loss_mode=args.raw_teacher_obdc_loss_mode,
        raw_teacher_obdc_block_split_pool=args.raw_teacher_obdc_block_split_pool,
        raw_teacher_obdc_private_shrink=args.raw_teacher_obdc_private_shrink,
        raw_teacher_obdc_private_shrink_warmup=args.raw_teacher_obdc_private_shrink_warmup,
        raw_teacher_obdc_private_shrink_raw_loss=args.raw_teacher_obdc_private_shrink_raw_loss,
        raw_teacher_obdc_output_center=args.raw_teacher_obdc_output_center,
        raw_teacher_obdc_basis=args.raw_teacher_obdc_basis,
        raw_teacher_obdc_operator=args.raw_teacher_obdc_operator,
        raw_teacher_obdc_private_weight=args.raw_teacher_obdc_private_weight,
        raw_teacher_obdc_alpha_sh_image=args.raw_teacher_obdc_alpha_sh_image,
        raw_teacher_obdc_alpha_sh_text=args.raw_teacher_obdc_alpha_sh_text,
        raw_teacher_obdc_alpha_pr_image=args.raw_teacher_obdc_alpha_pr_image,
        raw_teacher_obdc_alpha_pr_text=args.raw_teacher_obdc_alpha_pr_text,
        raw_teacher_cdnrd_weight=args.raw_teacher_cdnrd_weight,
        raw_teacher_cdnrd_ema_beta=args.raw_teacher_cdnrd_ema_beta,
        raw_teacher_cdnrd_seed=args.raw_teacher_cdnrd_seed,
        raw_teacher_cdnrd_p_empty=args.raw_teacher_cdnrd_p_empty,
        raw_teacher_cdnrd_p_m=args.raw_teacher_cdnrd_p_m,
        raw_teacher_cdnrd_p_o=args.raw_teacher_cdnrd_p_o,
        raw_teacher_cdnrd_p_j=args.raw_teacher_cdnrd_p_j,
        raw_teacher_cdnrd_swap_prob=args.raw_teacher_cdnrd_swap_prob,
        raw_teacher_cdnrd_donor_capacity=args.raw_teacher_cdnrd_donor_capacity,
        raw_teacher_cdnrd_soft_weight=args.raw_teacher_cdnrd_soft_weight,
        raw_teacher_cdnrd_w_min=args.raw_teacher_cdnrd_w_min,
        raw_teacher_cdnrd_w_max=args.raw_teacher_cdnrd_w_max,
        raw_teacher_cdnrd_soft_eps=args.raw_teacher_cdnrd_soft_eps,
        raw_teacher_cdnrd_fast_ema_beta=args.raw_teacher_cdnrd_fast_ema_beta,
        raw_teacher_cdnrd_rta_sp=args.raw_teacher_cdnrd_rta_sp,
        raw_teacher_cdnrd_rta_sp_lambda=args.raw_teacher_cdnrd_rta_sp_lambda,
        semantic_pool_token=(None if args.semantic_pool_token is None
                             else bool(args.semantic_pool_token)),
        semantic_pool_stopgrad_non_rta=(
            None if args.semantic_pool_stopgrad_non_rta is None
            else bool(args.semantic_pool_stopgrad_non_rta)),
        semantic_core_residual=(
            None if args.semantic_core_residual is None
            else bool(args.semantic_core_residual)),
        semantic_pool_lr_scale=args.semantic_pool_lr_scale,
        semantic_pool_query_lr_scale=args.semantic_pool_query_lr_scale,
        reader_source_residual=(None if args.reader_source_residual is None
                                else bool(args.reader_source_residual)),
        decoder_source_value_residual=(
            None if getattr(args, "decoder_source_value_residual", None) is None
            else bool(args.decoder_source_value_residual)),
        decoder_source_key_residual=(
            None if getattr(args, "decoder_source_key_residual", None) is None
            else bool(args.decoder_source_key_residual)),
        decoder_source_key_mix=(
            None if getattr(args, "decoder_source_key_mix", None) is None
            else bool(args.decoder_source_key_mix)),
        decoder_source_cos_gate=(
            None if getattr(args, "decoder_source_cos_gate", None) is None
            else bool(args.decoder_source_cos_gate)),
        decoder_source_orthogonal_frame=(
            None if getattr(args, "decoder_source_orthogonal_frame", None) is None
            else bool(args.decoder_source_orthogonal_frame)),
        cross_pred_center_weight=args.cross_pred_center_weight,
        cross_pred_pool_residual_weight=args.cross_pred_pool_residual_weight,
        cross_pred_pool_queue=args.cross_pred_pool_queue,
        cross_pred_pool_min_rows=args.cross_pred_pool_min_rows,
        cross_pred_pool_eps=args.cross_pred_pool_eps,
        cross_pred_center_eps=args.cross_pred_center_eps,
        image_flow_weight=args.image_flow_weight,
        image_flow_sample_steps=args.image_flow_sample_steps,
        share_frontend_proj=args.share_frontend_proj,
        frontend_proj_kind=args.frontend_proj_kind,
        frontend_proj_seed=args.frontend_proj_seed,
        unified_gen_curriculum=args.unified_gen_curriculum,
        gen_ramp_start=args.gen_ramp_start,
        gen_ramp_end=args.gen_ramp_end,
        source_gate_max_frac=args.source_gate_max_frac,
        source_gate_value=args.source_gate_value,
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
    )
