# 关键实验简报（压缩归档）

> 归档日期：2026-12-17；2026-12-20 压缩为「每实验一句结论 + 链接」。
> 默认定位实验请用 [../experiment-index/README.md](../experiment-index/README.md) 或 [../current-status.md](../current-status.md)；完整协议、预注册门禁与原始数据点击实验链接进入目录。

### 1.1 基线与早期诊断（2026-12-05 ~ 12-10）
| 实验 | 一句结论 |
|---|---|
| [C66](../../../experiments/2026-12-08_c66-q-spiking-adapter/README.md) | LIF/GELU query 残差支路与后续大量实验的初始化基线（C66-LIF）；作为实验平台保留，不是默认对齐能力。 |
| [C92](../../../experiments/2026-12-08_c92-region-target-jepa/README.md) | phrase→chain 区域均值 JEPA 辅助项：五窗口同 query 配对未显示超过 C66-LIF 初始化的稳定增量，默认关闭。 |
| [C102](../../../experiments/2026-12-09_c102-fixed-pair-fit/README.md) | 固定 16 对可部分拟合，但 40 步 top1 仍低、未见流无改善：不能把“固定集可优化”当作“已对齐”。 |
| [C106](../../../experiments/2026-12-09_c106-optimizer-update/README.md) / [C108](../../../experiments/2026-12-09_c108-optimizer-update-windows/README.md) / [C109](../../../experiments/2026-12-09_c109-loss-path-attribution/README.md) | 实际 Adam 更新与负梯度弱对齐、窗口敏感；未找到跨窗一致的单一有害损失，不能据此清动量/换优化器/调 lr。 |
| [C111](../../../experiments/2026-12-09_c111-multisource-ranking/README.md) / [C115](../../../experiments/2026-12-09_c115-source-identity/README.md) | 固定集 own CE 大降常伴随 other CE 同降（decoder-only 可复现），且 unseen 无稳定收益；固定集验收必须同时报告 all-cell/off-diagonal 与未见流。 |
| [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | 粗粒度图像属性在 Z 上仍有线性可读性；reader/CE 响应弱且不稳，不能称 Z 已丢失全部内容，也不据扰动距离新增压缩/不变性目标。 |

### 1.2 P0/P1、读出几何与表示上限（2026-12-10 ~ 12-12）
| 实验 | 一句结论 |
|---|---|
| [P1 sample contrast](../../../experiments/2026-12-10_p1-sample-contrast/README.md) | 300 步样本级对比未改善对齐；queue anti 的 `N/n_cur` 尺度与历史 replay 不稳定，且 pooled 统计不能自动保护 token 几何。 |
| [TGA / teacher gram](../../../experiments/2026-12-10_tga-teacher-gram/README.md) | TGA、CPD、TMRD、共享/线性头等可把训练指标拟合到低位，但 held-out cross 检索仍≈随机：目标可拟合 ≠ 共享 Z 可检索身份。 |
| [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | 文本 head 几何：固定 JL 头可提高 head PR，但共享 core 继续压缩、direct 检索仍随机；head-only 几何不是对齐逃逸口。 |
| [C198](../../../experiments/2026-12-12_c198-frozen-key/README.md) / [C199](../../../experiments/2026-12-12_c199-token-readout/README.md) | 冻结教师 bank key / token readout 均未把跨模态身份写入内容 Z；样本级接口（`I_sample`）与内容 encoder 必须分开验收。 |
| [C203](../../../experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | pooled 共模占能量 89–97%；train-only 去均值/白化/CSLS 均未产生跨 ckpt 可复现检索收益，不接入默认。 |
| [C204](../../../experiments/2026-12-12_c204-token-information-ceiling/README.md) | 非线性/token 读出存在少量可复现跨模态信号，但稀薄（≈3–6%）；未证明 token 相对 pooled 有稳定增益。 |
| [C207](../../../experiments/2026-12-12_c207-eval-group-leakage/README.md) | 评测集唯一图/重复行审计；内容 final Z 有弱外部词义/场景可解码信息，但直接余弦实例/语义排序仍近随机。 |
| [C209](../../../experiments/2026-12-12_c209-caption-bow-objective/README.md) | caption token 袋 BCE 可下降，但外部语义 MAP/配对检索无稳定增益，默认关闭。 |
| [C213](../../../experiments/2026-12-12_c213-z-width-from-scratch-equal-budget/README.md) / [C214](../../../experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | 宽度 256→512 短程热启动/从零对照：先解决低秩工作点；恢复默认矩项只改善部分图像幅度，未恢复样本间几何。 |
| [C224](../../../experiments/2026-12-12_c224-reader-source-information/README.md) | reader 对源有响应，但跨模态 pooled 可读性弱；不能声称 core 抹掉信息或 decoder 无信息。 |
| [C228](../../../experiments/2026-12-12_c228-native-teacher-mask-audit/README.md) | 原生 SigLIP 文本 pooler 对 pad-valid attention mask 极敏感（no-mask≈94%，masked≈10–15%）；必须区分 masked/no-mask 教师协议。 |
| [C236](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md) | 强 bank-key / cross-attn 读出 100 步仍约 0–3/103：强教师/记忆 key 不自动把样本方向迁入内容 Z。 |
| [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | predictor 输出行间余弦≈.97–1.00 但中心化 PR 仅 2.8/1.3：高 cosine 主要是共模，不是语义对齐/健康反塌缩。 |
| [C246](../../../experiments/2026-12-13_c246-cross-pred-residual/README.md) | 去掉共模后的 cross-pred pooled 残差在 400 配对预算内无收益，停止权重/FIFO/步数扫描。 |
| [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | 线性/非线性/池化/token 子空间探针均显示：共享身份不是被线性或池化隐藏，而是缺乏可检索的样本级内容；优先改表示/信息源。 |
| [C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | 共享槽读出 100 步塌到共模，槽 PR≈2、raw direct≈1/103；重排/压缩同一批 token 不能创造共享信息。 |
| [C254](../../../experiments/2026-12-13_c254-teacher-g-source-counterfactual/README.md) | 直接把教师 pooled `g` 拼进 reader source 没有配对特异 decoder 收益；不实现该桥接。 |
| [C255](../../../experiments/2026-12-13_c255-multicaption-text-image-audit/README.md) | 多 caption 的文本→图像读出未过预注册门禁，不启动多 caption 训练；均值匹配不等于单句可迁移。 |
| [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) / [C258](../../../experiments/2026-12-13_c258-multipositive-semantic-retrieval/README.md) | ridge 可拟合且非严重过拟合；raw Z 的 broad 多正例 AP/Recall@10 与置换零不可区分，排除“唯一配对过严掩盖语义近邻”。 |
| [C259](../../../experiments/2026-12-13_c259-direct-student-pair-ridge/README.md) | 早期层存在可泛化的非对角配对映射，但 head/core 后减弱；这是离线仿射接口与语义近邻证据，不是 raw final Z 或训练损失。 |
| [C260](../../../experiments/2026-12-13_c260-text-source-mean-baseline/README.md) | 正确 own 图像源相对均值源 CE 差≈−.00015 nat（CI 跨 0），且冻结 clean final Z 只训 decoder 也恶化，不能简单归因于 decoder 转换。 |
| [C285](../../../experiments/2026-12-13_c285-failure-layer-token-reader-adam/README.md) | 失败层/文本 token 身份/reader/Adam 联合审计：token 身份在 head/final 仍部分可读，但未转为共同样本方向与正确 source→logit。 |

### 1.3 概念锚、源必要性、解码与读出（2026-12-13 ~ 12-15）
| 实验 | 一句结论 |
|---|---|
| [C313](../../../experiments/2026-12-13_c313-frozen-text-anchor-concept/README.md) | 在线可训练文本锚概念分类器被可训练头/先验吸收，固定锚 top1 0%；阴性来自在线头共适应。 |
| [C315](../../../experiments/2026-12-13_c315-frozen-anchor-image-align/README.md) | 冻结 p0h 文本锚 + 只训图像侧概念 CE：100 步图像词 top1 1.12%→17.32%，200 步部分复现后 test 回落；仅为 166 词 pooled 单 seed 词级结果，不是 instance/decoder 对齐。 |
| [C317](../../../experiments/2026-12-14_c317-class-balanced-frozen-anchor/README.md) | 有界类平衡 200 步与 C315 逐项相同；漂移主要是 class-mean logit 共模偏置，不是类先验；类先验/类平衡族关闭。 |
| [C319](../../../experiments/2026-12-14_c319-reference-logit-anchoring/README.md) | 把只读参考类均值 logit 锚定转成训练机制 200 步阴性；只读校准的正结果不能外推为训练修正。 |
| [C321](../../../experiments/2026-12-14_c321-multiword-frozen-anchor/README.md) | 多词软目标 100 步首词 top1 反降、any-correct 增益不显著；词级目标族（单字/类平衡/参考偏置/多词）到此为止。 |
| [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | 去掉 gold 词类均值后的残差检索不升反降；残差不是被 class-mean 掩盖的 instance 通道，跨模态可检索内容仍主要是词类均值。 |
| [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) / [C324](../../../experiments/2026-12-14_c324-residual-vicreg/README.md) | 残差队列 InfoNCE 造成类内方差/instance ridge 退化；去负例残差 VICReg 逐位恢复但无正例对齐作用 ⇒ 残差目标族关闭。 |
| [C325](../../../experiments/2026-12-14_c325-source-swap-margin/README.md) | 源交换 margin + qres0：own CE 回升但 own−donor Δ≈0；oracle 归因显示 reader 的 256→Lq 汇聚丢掉 92–98% 实例信号，该族判不可修复。 |
| [C328](../../../experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/README.md) / [C332](../../../experiments/2026-12-14_c332-source-direct-access/README.md) / [C337](../../../experiments/2026-12-14_c337-cloze-direct-access/README.md) | 源 token 直连 decoder 与 source-necessary cloze 仍阴性：own/shuffled 全 1/16、source logit 影响 ×0.13；接口不是瓶颈，弱信号<噪声。 |
| [C350](../../../experiments/2026-12-14_c350-frozen-source-full/README.md) | 冻结源读出教师蒸馏在 16 词任务上过选择门（val / gap / PR），但冻结源不训图像侧；不是图像对齐或开放词表证据。 |
| [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | 中心化读取 + 无标签正交桥：零样本检索 1.93×→11.80× 机会；桥是 ckpt 特异 post-hoc 接口，后续须逐 ckpt 重估，不证明训练收益。 |
| [C358](../../../experiments/2026-12-14_c358-intercept-only/README.md) | 只补截距即可恢复 centered 零样本与 instance MRR；一阶修复不等于二阶类均值 Gram/RSA 改善。 |
| [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | 在线累积矩 R 1.80× vs 新鲜行重估 4.66×；陈旧性使帧必须逐 ckpt post-hoc 重估，不能依赖 `beta=0` 累积。 |
| [C362](../../../experiments/2026-12-14_c362-anticollapse-attribution/README.md) | 语义损失的谱代价：绝对谱全线下降、尾部更快，PR/d 并非合适反塌缩闸门；改看信息/判别几何/绝对尺度/尾部残余。 |
| [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) / [C377](../../../experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | 类均值 Gram / RSA 目标 300 步阴性；几何骨架任务过门但语义/结构项未带来 instance 或 teacher 迁移；停止 Gram 权重与低秩变体。 |
| [C378](../../../experiments/2026-12-14_c378-set-mil/README.md) | 集合 MIL：未中心化读数四臂全败；去均值只排除共模单点，不排除锚锥覆盖；词级集合语义不是 instance/decoder 对齐。 |
| [C380](../../../experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md) / [C383](../../../experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | 词商空间 AP 收益不迁移到 decoder/source identity：other−own≈0、局部可优化方向无样本特异；词商空间 AP 不能当 decoder 使用或 RL readiness。 |
| [C381](../../../experiments/2026-12-14_c381-pooled-dose-response/README.md) / [C387](../../../experiments/2026-12-14_c387-pooled-seed43-300/README.md) | 固定锚接口剂量响应与 seed43 复现；线性可解码容量 init 已在~.20、训练未增；锚 AP 是跨模态接口读数而非语义容量读数。 |
| [C392](../../../experiments/2026-12-14_c392-calibrated-concept-anchor/README.md) | 把校准映射折成 V0 锚训练 100 步，原锚 AP 显著低于 pooled100；不转默认，不支持“加固定 adapter 训练即共享语义”。 |
| [C393](../../../experiments/2026-12-14_c393-bilateral-anchor-ce-300/README.md) | 对称双侧锚 CE 300 步复现冻结锚增益，但跨帧 identity 无改善（Δ−.0034）；锚系路线收束。 |
| [C401](../../../experiments/2026-12-14_c401-two-sided-geometry/README.md) | 双侧冻结教师几何：token 保真/PR 改善，但 256 候选学生配对 MRR 仍≈chance；不延长、不扫权重。 |
| [C402](../../../experiments/2026-12-14_c402-geometry-plus-task/README.md) | 几何锚 + 源必要残差：correct vs 错位 source CE 差≈1e−6、任务 loss 高于无源地板；源使用仍为零，停止当前 reader/均值场目标。 |
| [C403](../../../experiments/2026-12-15_c403-centered-pooled-target/README.md) | pooled 去中心目标阴性；旧 PR 口径未排除 pad，DC 均值符号/归因撤回；自身 bank 去中心只有弱 row/source 信号。 |
| [C404](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | 判别式 pooled/槽位 400 步：训练 bank top1 升但 held-out/G3–G5 未过；主要拟合训练键，不是共享配对；外部 ridge 读出不等于共享 Z。 |
| [C407](../../../experiments/2026-12-14_c407-minimal-pair-block/README.md) | 目标侧 minimal-pair 预检没有 own-image 特异 gap（−1.95e−5 nat），不启动 100 步 A/B。 |
| [C425](../../../experiments/2026-12-15_c425-shared-ridge-frame/README.md) | 共享斜率保留大部分同模态教师回归，却只保留约一半双侧互检 MRR；共享 ridge 帧不是共同 Z。 |
| [C427](../../../experiments/2026-12-15_c427-paired-teacher-target/README.md) | 共同/配对教师目标未带来双向检索改善，不启动新的 pooled 目标训练。 |
| [C431](../../../experiments/2026-12-15_c431-frontend-z-bypass/README.md) | frontend→Z 零初始化旁路：prehead 恢复但 centered Z MRR≈chance、颜色无改善；不扫 lr/init/layer。 |
| [C432](../../../experiments/2026-12-15_c432-cone-a1-same-host-control/README.md) | 语义锥 α=1 有真实但有限早期增益（100 步 +.0226），300 步净差异不再显著；判为早期加速/几何正则，不延长。 |
| [C436](../../../experiments/2026-12-15_c436-ridge-independent-test/README.md) / [C438](../../../experiments/2026-12-15_c438-ridge-pool2048-400/README.md) / [C440](../../../experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | 分模态 ridge 泛化被独立 holdout 支持，但原生共同 Z/prehead 健康/语义未过；`pool_detach=1` 恢复 prehead 秩但不恢复 raw Z 对齐。 |
| [C448](../../../experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | 冻结 projection 只训 head：PR 保持是结构不变量，不是防塌缩收益；token util/ridge code 反而下降，不采纳。 |
| [C464](../../../experiments/2026-12-15_c464-sched1200-holdout-confirm/README.md) / [C488](../../../experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | 同配方恢复 run 只在几何上弱迁移到官方流；source-candidate 未显示正确图像源选择，不能当 decoder 证据。 |
| [C474](../../../experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | 同 query 红/蓝互补目标对的配对特异 source 效应≈0，不训练、不扫参。 |
| [C529](../../../experiments/2026-12-15_c529-count-source-gate/README.md) | 计数源门：pooled 与 reader 消息计数均 1.000，但 decoder 内容对答词 margin ≤4e−4 nat（≈1/5000）⇒ `NO_POWER`；下一步源必要训练项，不是换任务/读出。 |

### 1.4 帧/读出协议、G2–G5 与多模态生命周期（2026-12-15 ~ 12-16）
| 实验 | 一句结论 |
|---|---|
| [three-view-frame-audit](../../../experiments/2026-12-15_three-view-frame-audit/README.md) | 三视图帧审计：教师锚定帧/读出层/文本 no-mask 协议等核心读数；记录 .719/.7764 等冻结特征图读数及其口径边界。 |
| [frame-calibration-cost](../../../experiments/2026-12-16_frame-calibration-cost/README.md) | 帧是函数不是坐标系：教师岭下 frontend 最强；Procrustes post-pool k96–128 依赖逐行监督+岭白化选向，CCA64 更像秩正则；COCO 跨域方向可迁移，100 步 K64 零样本优于 K0-final，但未证额外域不变几何或标定预算下降；逐块诊断指向首个 SSM block2 扫描/readout；训练 token 版 decoder own CE +.066/top1 −1.7–2.2pp，不转默认。 |
| [teacher-shared-distill](../../../experiments/2026-12-15_teacher-shared-distill/README.md) | 正确协议 W0+k32 两 seed Δtop1 .174/.164、ΔMRR .195/.197、G2 全过，但原始 Z 仍约 .012；reader 结果跨 seed 相反，跨组件替换显示 CE 主要敏感于文本 query、图像 source 无独立收益 ⇒ 只有 ridge 检索接口收益稳定，decoder/实例 grounding 未证实，不转默认。 |
| [E2 content gate table](../../../experiments/2026-12-16_e2-content-gate-table/README.md) | 内容门禁表：词义 62% headroom（仅 CCA 读数）、实例 12.9%、颜色低于 null；固化“内容类型 × 可泛化读数 × null × 同模态天花板”。 |
| [E3 frozen consumer](../../../experiments/2026-12-15_e3-frozen-consumer/README.md) | 冻结消费者：单源消费者只读自己的源（跨模态 own−donor≈0）；双侧训练能读两侧但 margin 仅 1/2–1/4；容量不是瓶颈，帧必要不充分。 |
| [E4 zb13 text capacity](../../../experiments/2026-12-15_e4-zb13-text-capacity/README.md) | SSD §8.13 联合臂第二主机复核：同向同量级 Δ+.0371（低于预注册门），按预注册关闭接口/注入点路线。 |
| [E5 token source necessity](../../../experiments/2026-12-15_e5-token-source-necessity/README.md) | 128 图 token 分层审计 `NO_TOKEN_STRATUM`：无分层过 E5b 启动门，不训练 token 级源损失、不回到 source-margin 族。 |
| [E6 pre-core preflight](../../../experiments/2026-12-16_e6-precore-preflight/README.md) | pre-core 旋转不等变（rel 图像 1.354/文本 1.268），主要来自 SSM 段；线性补偿不足，原 pre-core 帧双臂不触发，关闭该位置。 |
| [G2 v90](../../../experiments/2026-12-16_g2-real-feature-probe-v90/README.md) / [v101](../../../experiments/2026-12-16_g2-tap-frame-v101/README.md) / [v102](../../../experiments/2026-12-16_g2-scale-floor-v102/README.md) | G2 真实特征帧认证：生产门直接拒绝；换读出位置（teacher pool 配对 top1 .84 vs 学生 .001）有对应但没有正交帧；正交帧残差有尺度下界（Lean），语义新模态须改用对应型证据。 |
| [G2 v99](../../../experiments/2026-12-16_g2-instance-pairing-v99/README.md) / [v100](../../../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | token/真值区域–短语配对几乎只有样本无关语义、没有实例对应；mean-pool 无对应、无帧；不得为过门放宽帧门限。 |
| [G3 v120](../../../experiments/2026-12-16_g3-real-mask-calibration-v120/README.md) / [v124](../../../experiments/2026-12-16_g3-frame-identification-v124/README.md) / [v127](../../../experiments/2026-12-16_g3-three-regime-gate-v127/README.md) | 行级残差门控对真实特征有限；逐行帧识别 + 按行路由可把全局帧故障 top1 补回干净水平；三档无标签门控处理混合批；帧故障不能靠行掩码。 |
| [G3 v132](../../../experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md) / [v133](../../../experiments/2026-12-16_g3-protocol-mismatch-v133/README.md) | 帧库外帧 44.8% 被静默判成最近已知帧 ⇒ 帧身份必须数据管线声明、帧库只做闭集验证、缺声明 fail-closed；预处理协议错配与帧故障同级 ⇒ 声明须扩到“帧+预处理协议+tap”。 |
| [G4 v103](../../../experiments/2026-12-16_g4-correspondence-gate-v103/README.md) / [v104](../../../experiments/2026-12-16_g4-correspondence-power-v104/README.md) / [v105](../../../experiments/2026-12-16_g4-multi-candidate-v105/README.md) | 语义新模态走对应型接入：配对检索相对置换零（top1>max(q95,2/n)），`min_pairs` 标定 128，多候选 Šidák 折算；只允许不桥接、共享主干不更新、私有读出。 |
| [G4 v107](../../../experiments/2026-12-16_g4-promotion-cost-v107/README.md) / [v110](../../../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) / [v112](../../../experiments/2026-12-16_g4-linear-promotion-v112/README.md) | 提升读出路线显式二选一（refit 需重拟合预算 / shared 只需帧标定）；已知负例上对应门拒绝侧复核通过；线性映射能读到对应但不是共享帧。 |
| [G5 v118](../../../experiments/2026-12-16_g5-readout-transfer-v118/README.md) / [v119](../../../experiments/2026-12-16_g5-drift-geometry-v119/README.md) | 拟合读出跨 ckpt 可移植性：去均值后仍是全局线性变换（失配不只均值）；迁移存活靠近恒等读出 + 余弦对共同线性变换不敏感；不新增 recenter 路线。 |
| [dynamics gauge toy v1–v49](../../../experiments/2026-12-16_dynamics-gauge-toy-v46/README.md) | 冻结共享动力学定帧与故障隔离 toy 系列（v1–v49）：共享 URL 状态退役需清段/影子、参考相关下加 R 可能更危险、DKW 分位校准与切换条件化门、降级接管预算等；仅 DEV/toy，生产模块默认关闭。 |

### 1.5 结构对齐、坐标保护与最新臂（2026-12-16）
| 实验 | 一句结论 |
|---|---|
| [program-status](../../../experiments/2026-12-16_program-status.md) | 2026-12-16 对齐主线程序状态（本地记录）：三缺陷分层（gauge/行带宽/内容上限）、损失侧类闭合、结构侧锚定块、反塌缩修正与 §22 tap 错配；是横向汇总，不是实验 README。 |
| [C542](../../../experiments/2026-12-16_c542-teacher-anchor-100/README.md) | 教师锚定流式帧 100 步 A/B：G0/G1/G2/G_d 过、G4 未过（.20）；估计器与批量解逐位等价，折损来自观测行/漂移；训练期帧不作部署路径，frontend post-hoc 帧+CSLS 为可部署读出。 |
| [C543 stream frame λ=1e-2](../../../experiments/2026-12-16_c543-stream-frame-lam1e2-100/README.md) | 流式最小二乘帧 λ=1e-2 单臂：G1/G2/G4/G5 全过，模型帧 .0518/.0156 = 51.8× raw；是阅读框/读出线，不是端到端语义对齐。 |
| [C544](../../../experiments/2026-12-16_c544-np-pool-pressure-100/README.md) / [C547](../../../experiments/2026-12-16_c547-closed-form-adapter-100/README.md) / [C549](../../../experiments/2026-12-16_c549-closed-form-cap4096-200/README.md) | 逐点蒸馏/闭式 adapter 100→200 步：闭式拟合好但零拟合读出仍≈chance、行预算/分布是瓶颈；按预注册关闭该类扫描。 |
| [C552](../../../experiments/2026-12-16_c552-shared-adapter-100/README.md) | 共享学习式适配器 100 步：旧读数下无效应；§22 发现监督 tap（sample_pool）与读出 tap（masked-mean）错配，故其阴性只说明旧仪器盲，不等于机制已被测过。 |
| [C554](../../../experiments/2026-12-16_c554-reader-bypass/README.md) | reader 尾部旁路 100 步 A/B：δ 大幅收窄但 G1 未过、β 近零；保留 opt-in 与 Lean 代数，实验判未建立源特异性。 |
| [C555 semantic anchor block](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | 语义锚定块读出：固定共享行正交投影作用冻结教师两侧 pooler，k=768 逐位=教师（.879/.876）、k=512 .788/.820（90–94% 上限）且与 ckpt 无关；结构对齐、继承教师，禁入 JEPA/重建/decoder。 |
| [C556](../../../experiments/2026-12-16_c556-dz-inverse-dynamics-ab/README.md) | Δz 逆动力学三臂各 100 步：validation 主判据与 q 反事实均未过，q 支路只产生小扰动、无可泛化动作增量；不延长/不扫核方法。 |
| [transition-idm-fdm-pilot](../../../experiments/2026-12-16_transition-idm-fdm-pilot/README.md) | O2LaF 式 IDM→FDM：Lean/CPU 门禁通过，但 F1 完整视觉前端可塑（199.7M 参数）后 q-shuffle 仍仅 −0.000065% 且 CI 跨 0、[z,q] 动作 NMSE 反升 0.0158% ⇒ G1/G3 失败，no_q 未跑、G2 未测；停止该剂量线，不扫参。 |
| [C557](../../../experiments/2026-12-16_c557-text-mask-ratio-200/README.md) / [C558](../../../experiments/2026-12-16_c558-text-pr-guard-200/README.md) | 文本掩码剂量 C557 已取消排队（秩下降无可测危害）；文本 PR 守卫 C558 standby（仅在掩码假设读数触发时使用）。 |
| [C559](../../../experiments/2026-12-16_c559-batch4-passes-100/README.md) | B=4/g=4 四倍过样本（passes 假说）100 步：已预注册、暂停排队；因 tap 错配主读数对被检机制盲，等 C560 后决定。 |
| [C560](../../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | pooled tap 一致性双臂（T_xa/T_mean）严格 c560r1 100 步：2×512 max .0039/.0078（门 .20，≈chance）⇒ tap 错配不是损失侧闭包主因，不再沿 CE/margin/tap 重设。 |
| [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | 计数任务源 token 直连 decoder：固定权重反事实/顺序/主干审计；G0 过、G1/G2/G3 未过，只观察到稳定反预期 signed effect，不是内容选择性；不转默认、不扫参。 |
| [C569](../../../experiments/2026-12-16_c569-snc-text-scope-ab-100/README.md) | 固定图像/shared 的 text-scope SNC：确认网格 B−A Δ=+.9571、108/108 目标改善，但二候选仍 .667、全词表 36/54、count3 全错、仅两 donor 方向跟随，梯度 2.06×、zero-invalid CE 恶化 ⇒ 机制强但非普遍 decoder 内容消费，不转默认。 |
| [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | donor 自身答案全词表 CE 铰链 100 步：donor argmax 36→49/54、own 36→50/54、own CE −.158，但 2→3 18→13/18、Δctl 等价性/尾部、3.94×梯度与 cross-txt 硬门失败、zero-attn 标定恶化 ⇒ 部分内容增益但方向/控制/稳定失败，不扫参不延长。 |
| [C573](../../../experiments/2026-12-16_c573-snc-count-v2/README.md) | SNC 计数 v2（seed42/43 × A/B 各 100 步）：246 个确认性新目标 B−A Δ=+.713/+1.187（246/246 改善），G1/G2 过；但 token PR=.689/.724×A、eval rank99=.855/.685×A 使 G3 失败，seed43 n4 q90(abs Δctl)=.367 又使 G4 失败，冻结树判 `IDENTITY_SHORTCUT`；只读归因 G3 是 count 类间能量集中+局部 token PR 下降、G4 是同类图像 margin 场变宽而非平均 own 身份偏移，不延长/不扫参/不转默认。 |
| [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | S1/S2 轨迹预算与“黎曼优势”审计（eval-only）：数值终点 RMS 约 .147→.014，CE/几何选择无确认优势、source gap 跨 0；事后发现本 ckpt flow_step=0、velocity 训练来源未证实，全部生成候选仅该基线，不能裁决训练后能力；oracle 候选优于 reader 覆盖率 0/32，不据此训练/扫 λ。 |
| [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C575 第二轮 V7（来源门禁+条件一致性）：确认来源 U（flow_step=0、无 flow 优化器状态），随机重初始化对照 relative_shift≈1.00、拟合 cos(v,u)≈−0.01~−0.03、‖v‖≈0.60 vs ‖u‖≈1.39、R≈1.52≈正交基线 ⇒ 速度场几乎不含目标方向信息、等同初始化；瓶颈是 velocity 未训练与条件通路强度，不是度量；覆盖率仍 0/32，V8/V9 未运行。 |
| [C581](../../../experiments/2026-12-16_c581-flow-stage-precheck-c579/README.md) | 既有 Flow 阶段 200 步单变量预检：P1 过（cos(v,u) −.025→+.502、R_on 1.527→1.203、参考 RMS Nf=1 .041/Nf=4 .009），P2 更弱（S_v 4.7–7.0%→.09–.20%、R_on≈R_shuf、own−shuf CE 四组跨 0 ⇒ 条件未被内容相关使用），P3 改善但未跨两窗（平均 CE 6.58/6.32 仍差于 reader 6.05/5.77，覆盖率 w1 9/32、w2 1/32）⇒ V9 不开放，无黎曼优势证据。 |
| [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | donor-answer CE 的 decoder-only 隔离（100 步）：239 decoder 参数更新、0 非 decoder 参数变化；A/B own 与 donor argmax 均 36/54、B−A donor follow=0.0、Δ .604→.089（0% 目标改善）、own/donor CE +.152，控制尾部更小来自 margin 收缩，zero_attn/zero_invalid 改善系无源答案先验捷径 ⇒ decoder-only 不保留 C571 增益也不降代价，reader/encoder 可塑性必要；关闭该路线。 |
| [C584](../../../experiments/2026-12-16_c584-supervised-content-coordinate-100/README.md) | 监督内容坐标保护（frontend_mean→u ridge 列空间 QR 作 head_frame_init 前 96 行 + pooled_protect）：100 步后 final z→u .6260/.6982（0 步 .4961/.6143），达直接 ridge ceiling .6299/.7002 的 99.4%/99.7%；G1/G2/G3 过、image 强门 .630 差 .004；结构坐标保护，不等于语义学习或 decoder 消费。 |
| [C567 §10](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C569 帧保持 head（k=96，frontend CCA 帧）：修复 head_frame_init 被 init-from 覆盖后重跑，precore .5215/.5283、final .5098/.5234，G0–G3 全过；G4 text 残差 PR .0081（S0 .0282）FAIL ⇒ 不宣称反塌缩通过，不扩 200/300 步。 |
| [C568](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | 冻结闭式 CCA 头 100 步：G0 首步 cos .682/.833 PASS；G2 final z→u .4180/.4609（S0 .4121/.4629）FAIL；G1 PASS（主干动了但检索读数未改善，结局 3）；text 残差 PR .0517 与 p0h .0506 基本不变；重拟合模态独立 ridge cos 仍 .8266/.8888 ⇒ 更像坐标漂移/共享 W 不适配而非信息消失；不扫参、不延长。 |
| [C626](../../../experiments/2026-12-17_c626-c568-cross-objective/README.md) | C568 冻结共享 CCA 头 self→cross 唯一变量 100 步：G0/G1 PASS、G2 FAIL（final z→u .4199/.4648，Δ+.0019/+.0039 噪声内）；固定 W eval self/cross cos 降至 .1986/.1190、.2934/.1559，模态独立 ridge 仍 .8181/.8877 ⇒ 共享坐标 held-out 对齐未解决、u 信息仍在；按预注册停止，下一步只单变量检验模态独立冻结 W 或坐标归一化。 |
| [C634](../../../experiments/2026-12-17_c634-c568-modality-heads/README.md) | C568 共享冻结 W→image/text 独立冻结 W_i/W_t，100 步 seed42：G0/G1 PASS、G2 FAIL（final 图像→文本 .4238、文本→图像 .4893，C568 +.0058/+.0059 无实质改善）；固定头 self cos .5201/.7312、重拟合 self ridge .8373/.8886，但正确配对 cross cos 仅 .422/.439、correct−rival −.034/−.016 ⇒ 高分只证明自身 u 可读，不证明配对身份/坐标对齐；按预注册停止，不扫参不延长。 |
| [C548](../../../experiments/2026-12-16_c548-shared-frame-100/README.md) | 共享帧 100 步（C547 读数后排队）：预注册在排队/待跑时只作门槛记录，不把它当已完成结论。 |
