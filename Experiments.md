# 实验简报总览（Experiments.md）

> **定位**：[Architecture.md](Architecture.md) 只描述模型的目标形态与设计原则；本文记录为了把模型推进到该目标形态所做的实验简报，也是 `experiments/` 目录的集中入口。
> 只记录**简报与链接**，不复制协议、原始数字、脚本和调试细节；完整内容请进入各实验目录的 `README.md` 与 `raw/`。
>
> **最近更新**：2026-12-16。`experiments/` 按仓库约定为本地忽略目录（不进 git）；本文件是受跟踪的索引。
>
> **使用方法**：先看 [§0 主线结论速查](#0-主线结论速查2026-12-16) 与 [§2 已关闭方向与停止清单](#2-已关闭方向与停止清单) 判断当前最大问题与不要重试的方向；需要定位具体实验时查 [§1 关键实验简报](#1-关键实验简报) 或 [§3 完整实验目录索引](#3-完整实验目录索引)；从 Architecture.md 迁出的实现假设与待验证细节见 [§4](#arch-implementation-hypotheses)。

## 0. 主线结论速查（2026-12-16）

| 主题 | 当前简报 | 关键入口 |
|---|---|---|
| 对齐（结构侧，可部署读出） | **语义锚定块是结构对齐，不是 encoder 学会对齐**：把冻结教师两侧 pooler 经**同一固定行正交投影** \(P\) 投到 \(k\) 维；\(k=768\) 与教师余弦逐位相同，\(k=512\) 达教师检索上限约 90%/94%。与 ckpt 无关；opt-in、默认关闭、非持久 buffer；**不得进入 JEPA 预测/重建/decoder**。 | [C555](experiments/2026-12-16_c555-semantic-anchor-block/README.md)、[C542](experiments/2026-12-16_c542-teacher-anchor-100/README.md)、[DEV §2.2.171](math/dev.md#sec-2.2.171) |
| 对齐（训练侧，当前结论） | B=1/g=4、100–400 步下，Gram、共享适配器、逐点蒸馏、闭式适配器、互帧/锚定帧等损失侧机制，在统一锚定读出下对线性可解码跨模态身份的效应 ≤.02（与未训练 init 同档）；raw Z 余弦在任何臂上≈chance。**但 2026-12-16 11:2x 发现仪器错配**（pooled 损失作用于 `sample_pool`(crossattn)，读出/导出量的是 masked-mean），因此“损失侧机制闭合”只能算暂定，待 C560 复核。 | [program-status §12/§14/§22](experiments/2026-12-16_program-status.md)、[C552](experiments/2026-12-16_c552-shared-adapter-100/README.md)、[C560](experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) |
| 教师帧与 CSLS 读出 | 可部署读出是 **frontend post-hoc 教师帧 + CSLS**，逐 ckpt 标定；训练期在线流式帧折损大（C542 G4 未过），**不作部署路径**。帧是函数而非坐标，跨 ckpt、预处理协议、tap 都不能直接复用。 | [C542](experiments/2026-12-16_c542-teacher-anchor-100/README.md)、[three-view-frame-audit](experiments/2026-12-15_three-view-frame-audit/README.md)、[frame-calibration-cost](experiments/2026-12-16_frame-calibration-cost/README.md) |
| 帧/协议声明与读出路由 | 帧身份（ckpt 内容哈希）、预处理协议、tap 必须由数据管线声明；缺一 fail-closed。闭集帧库只做验证，**禁止开放集帧推断**；预处理/协议错配与帧故障同级。`model/readout_routing.py`、`modality_registry`/`modality_access`/`correspondence` 目前是 bookkeeping/规划器，尚未接前向。 | [G3 v132](experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md)、[G3 v133](experiments/2026-12-16_g3-protocol-mismatch-v133/README.md)、[G4 v103](experiments/2026-12-16_g4-correspondence-gate-v103/README.md) |
| 内容上限与共享 core | 共享 core 制造强共模（图文余弦≈+.43）；对文本有效秩是收缩（frontend 31.6→final 9.4，−70%），对图像是扩张（19.4→50.8，+162%）。监督式 head 初始化 + **k=64 坐标保护**（opt-in `pooled_protect_rank`）在短程 100–300 步把 final 读出抬到 .336/.365（相对 control +85%/+78%），代价约 +5% loss；**未验生成/长期/默认**。 | [program-status §12/§16](experiments/2026-12-16_program-status.md)、[frame-calibration-cost](experiments/2026-12-16_frame-calibration-cost/README.md)、[C548](experiments/2026-12-16_c548-shared-frame-100/README.md) |
| 反塌缩与有效秩 | 文本有效秩随训练下降（22.3→9.4），但同一 ckpt 的锚定读数 ±.01、`jepa_txt` 反而改善（.053→.031）、`recon_txt` 只 +2% ⇒ **当前配方无可测危害**。秩降是目标的解，不是稳定性失败；**秩只作监视量，不能当主门**，任何抬秩机制必须同时证明能力不降。 | [program-status §15/§18](experiments/2026-12-16_program-status.md) |
| 实例/语义/生成可消费性 | E2 内容门禁表：词义 headroom 62% 仅成立在 CCA 读出；实例绑定 headroom 12.9%；颜色低于 null；E5a token 级源必要性 `NO_TOKEN_STRATUM`；decoder 侧源内容 margin 近 0（C529/C562）。**能读≠可消费**；下一步是输入表示/实例级监督，不是继续调 margin/CE 权重。 | [E2](experiments/2026-12-16_e2-content-gate-table/README.md)、[E3](experiments/2026-12-15_e3-frozen-consumer/README.md)、[E5](experiments/2026-12-15_e5-token-source-necessity/README.md)、[C562](experiments/2026-12-16_c562-direct-count-source/README.md) |
| 池化与自适应权重 | 同一冻结前端上 mean/last/max 三种固定池化全部无跨模态 margin（≤.0001），教师 attention pooler 有 +.18 ⇒ 池化权重必须逐样本自适应；而共享 query 注意力池化在 400 样本预算下学不出（熵≈.9999）。固定池化不是免费杠杆。 | [program-status §20](experiments/2026-12-16_program-status.md) |
| 多模态路由/槽位/新模态 | **HOLD**：自适应路由 R0–R3、变长槽位、缺失模态协议均未实现，不得把接口可运行、loss 下降或 head 检索提升当作对齐；恢复须过 G1–G5。 | [Experiments §4.6](#multimodal-extension-hypotheses) |
| 当前第一优先未决项 | ① **仪器 tap 一致性**：C560（`T_xa`/`T_mean`）先修监督 tap 与读出 tap 不一致，再判损失侧机制；C559（B=4 passes）暂停排队，等 C560 读数。② **可消费性**：decoder 能否使用样本级源内容。③ 共享 core 单侧塌缩的结构性候选（先推导+Lean+预注册）。 | [program-status §22](experiments/2026-12-16_program-status.md)、[C560](experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) |

## 1. 关键实验简报

> 表中每行都是**一句话裁决 + 链接**；数值只保留帮助判断方向/量级的锚点。完整协议、预注册门禁、原始 JSON/日志与脚本点击进入实验目录。

### 1.1 基线与早期诊断（2026-12-05 ~ 12-10）

| 实验 | 简报 |
|---|---|
| [C66](experiments/2026-12-08_c66-q-spiking-adapter/README.md) | LIF/GELU query 残差支路与后续大量实验的初始化基线（C66-LIF）；作为实验平台保留，不是默认对齐能力。 |
| [C92](experiments/2026-12-08_c92-region-target-jepa/README.md) | phrase→chain 区域均值 JEPA 辅助项：五窗口同 query 配对未显示超过 C66-LIF 初始化的稳定增量，默认关闭。 |
| [C102](experiments/2026-12-09_c102-fixed-pair-fit/README.md) | 固定 16 对可部分拟合，但 40 步 top1 仍低、未见流无改善：不能把“固定集可优化”当作“已对齐”。 |
| [C106](experiments/2026-12-09_c106-optimizer-update/README.md) / [C108](experiments/2026-12-09_c108-optimizer-update-windows/README.md) / [C109](experiments/2026-12-09_c109-loss-path-attribution/README.md) | 实际 Adam 更新与负梯度弱对齐、窗口敏感；未找到跨窗一致的单一有害损失，不能据此清动量/换优化器/调 lr。 |
| [C111](experiments/2026-12-09_c111-multisource-ranking/README.md) / [C115](experiments/2026-12-09_c115-source-identity/README.md) | 固定集 own CE 大降常伴随 other CE 同降（decoder-only 可复现），且 unseen 无稳定收益；固定集验收必须同时报告 all-cell/off-diagonal 与未见流。 |
| [C159](experiments/2026-12-10_c159-grounding-nuisance/README.md) | 粗粒度图像属性在 Z 上仍有线性可读性；reader/CE 响应弱且不稳，不能称 Z 已丢失全部内容，也不据扰动距离新增压缩/不变性目标。 |

### 1.2 P0/P1、读出几何与表示上限（2026-12-10 ~ 12-12）

| 实验 | 简报 |
|---|---|
| [P1 sample contrast](experiments/2026-12-10_p1-sample-contrast/README.md) | 300 步样本级对比未改善对齐；queue anti 的 `N/n_cur` 尺度与历史 replay 不稳定，且 pooled 统计不能自动保护 token 几何。 |
| [TGA / teacher gram](experiments/2026-12-10_tga-teacher-gram/README.md) | TGA、CPD、TMRD、共享/线性头等可把训练指标拟合到低位，但 held-out cross 检索仍≈随机：目标可拟合 ≠ 共享 Z 可检索身份。 |
| [C195](experiments/2026-12-11_c195-text-head-compression/README.md) | 文本 head 几何：固定 JL 头可提高 head PR，但共享 core 继续压缩、direct 检索仍随机；head-only 几何不是对齐逃逸口。 |
| [C198](experiments/2026-12-12_c198-frozen-key/README.md) / [C199](experiments/2026-12-12_c199-token-readout/README.md) | 冻结教师 bank key / token readout 均未把跨模态身份写入内容 Z；样本级接口（`I_sample`）与内容 encoder 必须分开验收。 |
| [C203](experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | pooled 共模占能量 89–97%；train-only 去均值/白化/CSLS 均未产生跨 ckpt 可复现检索收益，不接入默认。 |
| [C204](experiments/2026-12-12_c204-token-information-ceiling/README.md) | 非线性/token 读出存在少量可复现跨模态信号，但稀薄（≈3–6%）；未证明 token 相对 pooled 有稳定增益。 |
| [C207](experiments/2026-12-12_c207-eval-group-leakage/README.md) | 评测集唯一图/重复行审计；内容 final Z 有弱外部词义/场景可解码信息，但直接余弦实例/语义排序仍近随机。 |
| [C209](experiments/2026-12-12_c209-caption-bow-objective/README.md) | caption token 袋 BCE 可下降，但外部语义 MAP/配对检索无稳定增益，默认关闭。 |
| [C213](experiments/2026-12-12_c213-z-width-from-scratch-equal-budget/README.md) / [C214](experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | 宽度 256→512 短程热启动/从零对照：先解决低秩工作点；恢复默认矩项只改善部分图像幅度，未恢复样本间几何。 |
| [C224](experiments/2026-12-12_c224-reader-source-information/README.md) | reader 对源有响应，但跨模态 pooled 可读性弱；不能声称 core 抹掉信息或 decoder 无信息。 |
| [C228](experiments/2026-12-12_c228-native-teacher-mask-audit/README.md) | 原生 SigLIP 文本 pooler 对 pad-valid attention mask 极敏感（no-mask≈94%，masked≈10–15%）；必须区分 masked/no-mask 教师协议。 |
| [C236](experiments/2026-12-12_c236-bank-key-content-readout/README.md) | 强 bank-key / cross-attn 读出 100 步仍约 0–3/103：强教师/记忆 key 不自动把样本方向迁入内容 Z。 |
| [C240](experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | predictor 输出行间余弦≈.97–1.00 但中心化 PR 仅 2.8/1.3：高 cosine 主要是共模，不是语义对齐/健康反塌缩。 |
| [C246](experiments/2026-12-13_c246-cross-pred-residual/README.md) | 去掉共模后的 cross-pred pooled 残差在 400 配对预算内无收益，停止权重/FIFO/步数扫描。 |
| [C249](experiments/2026-12-13_c249-representation-ceiling/README.md) | 线性/非线性/池化/token 子空间探针均显示：共享身份不是被线性或池化隐藏，而是缺乏可检索的样本级内容；优先改表示/信息源。 |
| [C250](experiments/2026-12-13_c250-shared-slot/README.md) | 共享槽读出 100 步塌到共模，槽 PR≈2、raw direct≈1/103；重排/压缩同一批 token 不能创造共享信息。 |
| [C254](experiments/2026-12-13_c254-teacher-g-source-counterfactual/README.md) | 直接把教师 pooled `g` 拼进 reader source 没有配对特异 decoder 收益；不实现该桥接。 |
| [C255](experiments/2026-12-13_c255-multicaption-text-image-audit/README.md) | 多 caption 的文本→图像读出未过预注册门禁，不启动多 caption 训练；均值匹配不等于单句可迁移。 |
| [C257](experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) / [C258](experiments/2026-12-13_c258-multipositive-semantic-retrieval/README.md) | ridge 可拟合且非严重过拟合；raw Z 的 broad 多正例 AP/Recall@10 与置换零不可区分，排除“唯一配对过严掩盖语义近邻”。 |
| [C259](experiments/2026-12-13_c259-direct-student-pair-ridge/README.md) | 早期层存在可泛化的非对角配对映射，但 head/core 后减弱；这是离线仿射接口与语义近邻证据，不是 raw final Z 或训练损失。 |
| [C260](experiments/2026-12-13_c260-text-source-mean-baseline/README.md) | 正确 own 图像源相对均值源 CE 差≈−.00015 nat（CI 跨 0）；冻结 clean final Z 只训 decoder 的 100 步 held-out 也恶化，不能把失败简单归因于 decoder 转换。 |
| [C285](experiments/2026-12-13_c285-failure-layer-token-reader-adam/README.md) | 失败层/文本 token 身份/reader/Adam 联合审计：token 身份在 head/final 仍部分可读，但未转为共同样本方向与正确 source→logit。 |

### 1.3 概念锚、源必要性、解码与读出（2026-12-13 ~ 12-15）

| 实验 | 简报 |
|---|---|
| [C313](experiments/2026-12-13_c313-frozen-text-anchor-concept/README.md) | 在线可训练文本锚概念分类器被可训练头/先验吸收，固定锚 top1 0%；阴性来自在线头共适应。 |
| [C315](experiments/2026-12-13_c315-frozen-anchor-image-align/README.md) | 冻结 p0h 文本锚 + 只训图像侧概念 CE：100 步图像词 top1 1.12%→17.32%（+16.2pp）；200 步部分复现、test 回落；是 166 词 pooled 单 seed 词级结果，不是 instance/decoder 对齐。 |
| [C317](experiments/2026-12-14_c317-class-balanced-frozen-anchor/README.md) | 有界类平衡 200 步与 C315 逐项相同；漂移主要是 class-mean logit 共模偏置，不是类先验；类先验/类平衡族关闭。 |
| [C319](experiments/2026-12-14_c319-reference-logit-anchoring/README.md) | 把只读参考类均值 logit 锚定转成训练机制 200 步阴性；只读校准的正结果不能外推为训练修正。 |
| [C321](experiments/2026-12-14_c321-multiword-frozen-anchor/README.md) | 多词软目标 100 步首词 top1 反降、any-correct 增益不显著；词级目标族（单字/类平衡/参考偏置/多词）到此为止。 |
| [C322](experiments/2026-12-14_c322-instance-residual-audit/README.md) | 去掉 gold 词类均值后的残差检索不升反降；残差不是被 class-mean 掩盖的 instance 通道，跨模态可检索内容仍主要是词类均值。 |
| [C323](experiments/2026-12-14_c323-residual-queue-infonce/README.md) / [C324](experiments/2026-12-14_c324-residual-vicreg/README.md) | 残差队列 InfoNCE 造成类内方差/instance ridge 退化；去负例残差 VICReg 逐位恢复但无正例对齐作用 ⇒ 残差目标族关闭。 |
| [C325](experiments/2026-12-14_c325-source-swap-margin/README.md) | 源交换 margin + qres0：own CE 回升但 own−donor Δ≈0；oracle 归因显示 reader 的 256→Lq 汇聚丢掉 92–98% 实例信号，该族判不可修复。 |
| [C328](experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/README.md) / [C332](experiments/2026-12-14_c332-source-direct-access/README.md) / [C337](experiments/2026-12-14_c337-cloze-direct-access/README.md) | 源 token 直连 decoder 与 source-necessary cloze 仍阴性：own/shuffled 全 1/16、source logit 影响 ×0.13；接口不是瓶颈，弱信号<噪声。 |
| [C350](experiments/2026-12-14_c350-frozen-source-full/README.md) | 冻结源读出教师蒸馏在 16 词任务上过选择门（val / gap / PR），但冻结源不训图像侧；不是图像对齐或开放词表证据。 |
| [C354](experiments/2026-12-14_c354-orthogonal-bridge/README.md) | 中心化读取 + 无标签正交桥：零样本检索 1.93×→11.80× 机会；桥是 ckpt 特异 post-hoc 接口，后续须逐 ckpt 重估，不证明训练收益。 |
| [C358](experiments/2026-12-14_c358-intercept-only/README.md) | 只补截距即可恢复 centered 零样本与 instance MRR；一阶修复不等于二阶类均值 Gram/RSA 改善。 |
| [C361](experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | 在线累积矩 R 1.80× vs 新鲜行重估 4.66×；陈旧性使帧必须逐 ckpt post-hoc 重估，不能依赖 `beta=0` 累积。 |
| [C362](experiments/2026-12-14_c362-anticollapse-attribution/README.md) | 语义损失的谱代价：绝对谱全线下降、尾部更快，PR/d 并非合适反塌缩闸门；改看信息/判别几何/绝对尺度/尾部残余。 |
| [C364](experiments/2026-12-14_c364-class-gram/README.md) / [C377](experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | 类均值 Gram / RSA 目标 300 步阴性；几何骨架任务过门但语义/结构项未带来 instance 或 teacher 迁移；停止 Gram 权重与低秩变体。 |
| [C378](experiments/2026-12-14_c378-set-mil/README.md) | 集合 MIL：未中心化读数四臂全败；去均值只排除共模单点，不排除锚锥覆盖；词级集合语义不是 instance/decoder 对齐。 |
| [C380](experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md) / [C383](experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | 词商空间 AP 收益不迁移到 decoder/source identity：other−own≈0、局部可优化方向无样本特异；词商空间 AP 不能当 decoder 使用或 RL readiness。 |
| [C381](experiments/2026-12-14_c381-pooled-dose-response/README.md) / [C387](experiments/2026-12-14_c387-pooled-seed43-300/README.md) | 固定锚接口剂量响应与 seed43 复现；线性可解码容量 init 已在~.20、训练未增；锚 AP 是跨模态接口读数而非语义容量读数。 |
| [C392](experiments/2026-12-14_c392-calibrated-concept-anchor/README.md) | 把校准映射折成 V0 锚训练 100 步，原锚 AP 显著低于 pooled100；不转默认，不支持“加固定 adapter 训练即共享语义”。 |
| [C393](experiments/2026-12-14_c393-bilateral-anchor-ce-300/README.md) | 对称双侧锚 CE 300 步复现冻结锚增益，但跨帧 identity 无改善（Δ−.0034）；锚系路线收束。 |
| [C401](experiments/2026-12-14_c401-two-sided-geometry/README.md) | 双侧冻结教师几何：token 保真/PR 改善，但 256 候选学生配对 MRR 仍≈chance；不延长、不扫权重。 |
| [C402](experiments/2026-12-14_c402-geometry-plus-task/README.md) | 几何锚 + 源必要残差：correct vs 错位 source CE 差≈1e−6、任务 loss 高于无源地板；源使用仍为零，停止当前 reader/均值场目标。 |
| [C403](experiments/2026-12-15_c403-centered-pooled-target/README.md) | pooled 去中心目标阴性；旧 PR 口径未排除 pad，DC 均值符号/归因撤回；自身 bank 去中心只有弱 row/source 信号。 |
| [C404](experiments/2026-12-15_c404-discriminative-pool/README.md) | 判别式 pooled/槽位 400 步：训练 bank top1 升但 held-out/G3–G5 未过；主要拟合训练键，不是共享配对；外部 ridge 读出不等于共享 Z。 |
| [C407](experiments/2026-12-14_c407-minimal-pair-block/README.md) | 目标侧 minimal-pair 预检没有 own-image 特异 gap（−1.95e−5 nat），不启动 100 步 A/B。 |
| [C425](experiments/2026-12-15_c425-shared-ridge-frame/README.md) | 共享斜率保留大部分同模态教师回归，却只保留约一半双侧互检 MRR；共享 ridge 帧不是共同 Z。 |
| [C427](experiments/2026-12-15_c427-paired-teacher-target/README.md) | 共同/配对教师目标未带来双向检索改善，不启动新的 pooled 目标训练。 |
| [C431](experiments/2026-12-15_c431-frontend-z-bypass/README.md) | frontend→Z 零初始化旁路：prehead 恢复但 centered Z MRR≈chance、颜色无改善；不扫 lr/init/layer。 |
| [C432](experiments/2026-12-15_c432-cone-a1-same-host-control/README.md) | 语义锥 α=1 有真实但有限早期增益（100 步 +.0226），300 步净差异不再显著；判为早期加速/几何正则，不延长。 |
| [C436](experiments/2026-12-15_c436-ridge-independent-test/README.md) / [C438](experiments/2026-12-15_c438-ridge-pool2048-400/README.md) / [C440](experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | 分模态 ridge 泛化被独立 holdout 支持，但原生共同 Z/prehead 健康/语义未过；`pool_detach=1` 恢复 prehead 秩但不恢复 raw Z 对齐。 |
| [C448](experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | 冻结 projection 只训 head：PR 保持是结构不变量，不是防塌缩收益；token util/ridge code 反而下降，不采纳。 |
| [C464](experiments/2026-12-15_c464-sched1200-holdout-confirm/README.md) / [C488](experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | 同配方恢复 run 只在几何上弱迁移到官方流；source-candidate 未显示正确图像源选择，不能当 decoder 证据。 |
| [C474](experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | 同 query 红/蓝互补目标对的配对特异 source 效应≈0，不训练、不扫参。 |
| [C529](experiments/2026-12-15_c529-count-source-gate/README.md) | 计数源门：pooled 与 reader 消息计数均 1.000，但 decoder 内容对答词 margin ≤4e−4 nat（≈1/5000）⇒ `NO_POWER`；下一步源必要训练项，不是换任务/读出。 |

### 1.4 帧/读出协议、G2–G5 与多模态生命周期（2026-12-15 ~ 12-16）

| 实验 | 简报 |
|---|---|
| [three-view-frame-audit](experiments/2026-12-15_three-view-frame-audit/README.md) | 三视图帧审计：教师锚定帧/读出层/文本 no-mask 协议等核心读数；记录 .719/.7764 等冻结特征图读数及其口径边界。 |
| [frame-calibration-cost](experiments/2026-12-16_frame-calibration-cost/README.md) | 帧是**函数**不是坐标系：教师岭下 frontend 最强；纯配对 Procrustes 的 post-pool k96–128 反超 precore/frontend，依赖逐行监督+岭白化选向（paired frontend 可替代教师，cross-cov 不足）；CCA64 更像秩正则。训练 token 版 decoder own CE +.066/top1 −1.7–2.2pp，不转默认。 |
| [teacher-shared-distill](experiments/2026-12-15_teacher-shared-distill/README.md) | SSD 共享子空间蒸馏：Gate 0 边际、首有效 200 步未过 G1；文本塔 hidden 有共享内容，冻结随机文本 connector 是瓶颈；E4 第二主机复核同向。 |
| [E2 content gate table](experiments/2026-12-16_e2-content-gate-table/README.md) | 内容门禁表：词义 62% headroom（仅 CCA 读数）、实例 12.9%、颜色低于 null；固化“内容类型 × 可泛化读数 × null × 同模态天花板”。 |
| [E3 frozen consumer](experiments/2026-12-15_e3-frozen-consumer/README.md) | 冻结消费者：单源消费者只读自己的源（跨模态 own−donor≈0）；双侧训练能读两侧但 margin 仅 1/2–1/4；容量不是瓶颈，帧必要不充分。 |
| [E4 zb13 text capacity](experiments/2026-12-15_e4-zb13-text-capacity/README.md) | SSD §8.13 联合臂第二主机复核：同向同量级 Δ+.0371（低于预注册门），按预注册关闭接口/注入点路线。 |
| [E5 token source necessity](experiments/2026-12-15_e5-token-source-necessity/README.md) | 128 图 token 分层审计 `NO_TOKEN_STRATUM`：无分层过 E5b 启动门，不训练 token 级源损失、不回到 source-margin 族。 |
| [E6 pre-core preflight](experiments/2026-12-16_e6-precore-preflight/README.md) | pre-core 旋转不等变（rel 图像 1.354/文本 1.268），主要来自 SSM 段；线性补偿不足，原 pre-core 帧双臂不触发，关闭该位置。 |
| [G2 v90](experiments/2026-12-16_g2-real-feature-probe-v90/README.md) / [v101](experiments/2026-12-16_g2-tap-frame-v101/README.md) / [v102](experiments/2026-12-16_g2-scale-floor-v102/README.md) | G2 真实特征帧认证：生产门直接拒绝；换读出位置（teacher pool 配对 top1 .84 vs 学生 .001）有对应但没有正交帧；正交帧残差有尺度下界（Lean），语义新模态须改用对应型证据。 |
| [G2 v99](experiments/2026-12-16_g2-instance-pairing-v99/README.md) / [v100](experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | token/真值区域–短语配对几乎只有样本无关语义、没有实例对应；mean-pool 无对应、无帧；不得为过门放宽帧门限。 |
| [G3 v120](experiments/2026-12-16_g3-real-mask-calibration-v120/README.md) / [v124](experiments/2026-12-16_g3-frame-identification-v124/README.md) / [v127](experiments/2026-12-16_g3-three-regime-gate-v127/README.md) | 行级残差门控对真实特征有限；逐行帧识别 + 按行路由可把全局帧故障 top1 补回干净水平；三档无标签门控处理混合批；帧故障不能靠行掩码。 |
| [G3 v132](experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md) / [v133](experiments/2026-12-16_g3-protocol-mismatch-v133/README.md) | 帧库外帧 44.8% 被静默判成最近已知帧 ⇒ 帧身份必须数据管线声明、帧库只做闭集验证、缺声明 fail-closed；预处理协议错配与帧故障同级 ⇒ 声明须扩到“帧+预处理协议+tap”。 |
| [G4 v103](experiments/2026-12-16_g4-correspondence-gate-v103/README.md) / [v104](experiments/2026-12-16_g4-correspondence-power-v104/README.md) / [v105](experiments/2026-12-16_g4-multi-candidate-v105/README.md) | 语义新模态走对应型接入：配对检索相对置换零（top1>max(q95,2/n)），`min_pairs` 标定 128，多候选 Šidák 折算；只允许不桥接、共享主干不更新、私有读出。 |
| [G4 v107](experiments/2026-12-16_g4-promotion-cost-v107/README.md) / [v110](experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) / [v112](experiments/2026-12-16_g4-linear-promotion-v112/README.md) | 提升读出路线显式二选一（refit 需重拟合预算 / shared 只需帧标定）；已知负例上对应门拒绝侧复核通过；线性映射能读到对应但不是共享帧。 |
| [G5 v118](experiments/2026-12-16_g5-readout-transfer-v118/README.md) / [v119](experiments/2026-12-16_g5-drift-geometry-v119/README.md) | 拟合读出跨 ckpt 可移植性：去均值后仍是全局线性变换（失配不只均值）；迁移存活靠近恒等读出 + 余弦对共同线性变换不敏感；不新增 recenter 路线。 |
| [dynamics gauge toy v1–v49](experiments/2026-12-16_dynamics-gauge-toy-v46/README.md) | 冻结共享动力学定帧、参考校准/故障隔离/生命周期门禁的 toy 系列（v1–v49）；代表结论：共享 URL 状态退役需清段/影子、参考相关下加 R 可能更危险、DKW 分位校准与切换条件化门、降级接管预算等；仅 DEV/toy，生产模块默认关闭。 |

### 1.5 结构对齐、坐标保护与最新臂（2026-12-16）

| 实验 | 简报 |
|---|---|
| [program-status](experiments/2026-12-16_program-status.md) | 2026-12-16 对齐主线程序状态（本地记录）：三缺陷分层（gauge/行带宽/内容上限）、损失侧类闭合、结构侧锚定块、反塌缩修正与 §22 tap 错配。不是实验 README，是横向汇总。 |
| [C542](experiments/2026-12-16_c542-teacher-anchor-100/README.md) | 教师锚定流式帧 100 步 A/B：G0/G1/G2/G_d 过、G4 未过（0.20）；估计器与批量解逐位等价，折损来自观测行/漂移；训练期帧不作部署路径，frontend post-hoc 帧+CSLS 为可部署读出。 |
| [C543 stream frame λ=1e-2](experiments/2026-12-16_c543-stream-frame-lam1e2-100/README.md) | 流式最小二乘帧 λ=1e-2 单臂：G1/G2/G4/G5 全过，模型帧 .0518/.0156 = 51.8× raw；是阅读框/读出线，不是端到端语义对齐。 |
| [C544](experiments/2026-12-16_c544-np-pool-pressure-100/README.md) / [C547](experiments/2026-12-16_c547-closed-form-adapter-100/README.md) / [C549](experiments/2026-12-16_c549-closed-form-cap4096-200/README.md) | 逐点蒸馏/闭式 adapter 100→200 步：闭式拟合好但零拟合读出仍≈chance、行预算/分布是瓶颈；按预注册关闭该类扫描。 |
| [C552](experiments/2026-12-16_c552-shared-adapter-100/README.md) | 共享学习式适配器 100 步：旧读数下无效应；§22 发现监督 tap（sample_pool）与读出 tap（masked-mean）错配，故其阴性只说明旧仪器盲，不等于机制已被测过。 |
| [C554](experiments/2026-12-16_c554-reader-bypass/README.md) | reader 尾部旁路 100 步 A/B：δ 大幅收窄但 G1 未过、β 近零；保留 opt-in 与 Lean 代数，实验判未建立源特异性。 |
| [C555 semantic anchor block](experiments/2026-12-16_c555-semantic-anchor-block/README.md) | 语义锚定块读出：固定共享行正交投影 \(P\) 作用冻结教师两侧 pooler；k=768 逐位=教师（.879/.876），k=512 .788/.820（90–94% 上限），与 ckpt 无关；结构对齐、继承教师，禁入 JEPA/重建/decoder。 |
| [C556](experiments/2026-12-16_c556-dz-inverse-dynamics-ab/README.md) | Δz 逆动力学三臂各 100 步：validation 主判据与 q 反事实均未过，q 支路只产生小扰动、无可泛化动作增量；不延长/不扫核方法。 |
| [transition-idm-fdm-pilot](experiments/2026-12-16_transition-idm-fdm-pilot/README.md) | O2LaF 式连续 q 的 IDM→FDM（DEV §2.2.177）：Lean/CPU 门禁通过；父级 100 步 q/no_q 的 G1/G2/G3 全失败。**F1 完整视觉前端可塑**（199.7M encoder 参数、峰值 5.88 GiB、各组梯度已验证）后 q-shuffle 仍仅 −0.000065% 且 CI 跨 0，`[z,q]` 动作 NMSE 反升 0.0158% ⇒ G1/G3 失败，no_q 未跑、G2 未测；停止该剂量线，不扫 lr/层/步数。 |
| [C557](experiments/2026-12-16_c557-text-mask-ratio-200/README.md) / [C558](experiments/2026-12-16_c558-text-pr-guard-200/README.md) | 文本掩码剂量 C557 已取消排队（秩下降无可测危害）；文本 PR 守卫 C558 standby（仅在掩码假设读数触发时使用）。 |
| [C559](experiments/2026-12-16_c559-batch4-passes-100/README.md) | B=4/g=4 四倍过样本（passes 假说）100 步：已预注册、暂停排队；因 tap 错配主读数对被检机制盲，等 C560 后决定。 |
| [C560](experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | pooled tap 一致性双臂（`T_xa`/`T_mean`）：先修监督 tap 与读出 tap 不一致，再判损失侧机制；当前第一优先实验。 |
| [C562](experiments/2026-12-16_c562-direct-count-source/README.md) | 计数任务源 token 直连 decoder：固定权重反事实/顺序/主干审计；G0 过、G1/G2/G3 未过，只观察到稳定反预期 signed effect，不是内容选择性；不转默认、不扫参。 |
| [C569](experiments/2026-12-16_c569-snc-text-scope-ab-100/README.md) | 固定图像/shared 的 text-scope SNC：确认网格 B−A Δ=+.9571、108/108 目标改善，但二候选仍 .667、全词表 36/54、count3 全错、仅两个 donor 方向跟随；梯度 2.06×、zero-invalid CE 恶化。机制强但非普遍 decoder 内容消费，不转默认。 |
| [C571](experiments/2026-12-16_c571-source-answer-ce-100/README.md) | §2.2.180 donor 自身答案全词表 CE 铰链：Lean A1–A4、默认关闭实现、隔离 C569 基线与 tiny B1/g4 预检完成；**100 步 A/B 未运行，等待可达空机**。主门为 571000 全词表 donor/own argmax 与 2→3/3→4/4→2 逐方向覆盖，不再用 Δ 代替生成。 |
| [C548](experiments/2026-12-16_c548-shared-frame-100/README.md) | 共享帧 100 步（C547 读数后排队）：预注册在排队/待跑时只作门槛记录，不把它当已完成结论。 |

## 2. 已关闭方向与停止清单

> 本清单整合 2026-12-09 的暂停清单与 2026-12-16 的读数关闭项。除非出现新的数学前提、不同统计单位或新证据，不要换名重试。

<a id="plan-2026-12-09"></a>
### 2.1 2026-12-09 方案调整（先区分更新失效与泛化失效）

C94–C106 后，所测配对、同图多 caption、文本 CE 相对尺度、other-source logit margin、等权序列均值 PR 与随机选句均未形成可迁移配对收益；AdamW8bit 与 fp32 AdamW 一步差异也不足以解释问题。因此：

1. **P0：只读更新轨迹，不先改优化器。** 后续审计见 [C106](experiments/2026-12-09_c106-optimizer-update/README.md)/[C108](experiments/2026-12-09_c108-optimizer-update-windows/README.md)/[C109](experiments/2026-12-09_c109-loss-path-attribution/README.md)/[C123](experiments/2026-12-09_c123-adam-component/README.md)：不支持“持续实际 Adam 反向更新/动量损坏”；停止动量/GRL/投影干预线。
2. **P1：固定小集合的“可优化性—泛化”分诊。** 固定 16 对验收必须同时报告 own CE、margin、top1、off-diagonal/all-cell 与未见流；不能把 own CE 下降当身份记忆或“只差泛化”。
3. **评价协议先于新训练。** 检索保留 any-caption 口径与图像簇 bootstrap；CE32/source16 至少两窗口并固定 valid/decoder 精度；region 比较使用相同 query/候选/donor 配对差值。
4. **明确暂停。** 不扫描 C96 文本权重、C100 margin/权重、C103 r/w、C105 caption 采样、C111 K/权重/detach、C114 M̄、C115 rotated offset/lr/步数/seed、C117 δ/层/lr；不简单延长或扩大 B；不直接最大化 pooled \(C_{IT}\)/Frobenius/nuclear；不重启普通 pooled/no-mask 教师蒸馏；不依据小样本审计做全量数据重排/清洗。
5. **反塌缩与配对分开验收。** 单一训练前缀低 PR 不等于 held-out 泛化失败；C119/C121 的精度修复不等同反塌缩改善或严格 PSD；EMA/W/B 只作只读诊断；C153/C158/C159 等不授权新增谱/压缩/不变性目标。

### 2.2 2026-12-16 读数与结构侧关闭项

- **不要再用 raw/identity 当唯一门禁**：验收同时报 `procrustes + cca_k(n≥2k) + null + 同模态天花板`；帧证书必须报支撑秩与 split-half 稳定性；帧只作逐 ckpt 事后标定的 non-trainable 接口缓冲，不得写入损失。
- **不再把 pooled 教师/词目标/锚 CE 当对齐主线**：池化级词目标族（单字、类平衡、参考偏置、多词、双边锚 CE）、普通 pooled 教师蒸馏、闭式 adapter/adapter 权重路线、共享槽位、中心化 pooled 共同目标均已按预注册关闭或收束。
- **不再改 shared core 的随机化/单调结构押注**：pre-core 帧（内部换基）、全 core 解冻、冻结 projection 只训 head、frontend→Z 零初始化旁路、SSM 段缩放/固定池化路线均已阴性；若重开共享主干公共坐标，先针对 SSM 段提新结构 + 数学/Lean + 新预注册。
- **不再用 CE/margin 族补 decoder 源使用**：source-swap margin、source-necessary CE、直连 source token、token 级源损失（`NO_TOKEN_STRATUM`）、C562 计数直连等均未建立样本特异内容；下一步是输入表示/实例级监督/匹配 tap 的消费者门，不是继续调权重。
- **不再重复帧/尺度伪修复**：低秩化/一致性正则/白化/CCLS 之外的经验性调参；跨 ckpt 复用帧；开放集帧推断；把闭集判帧分数当唯一门禁；把教师 pooler 确定性接入说成 encoder 已学会对齐。
- **不再做未过 G1–G5 的新模态路由/槽位实现**：详见 [Experiments §4.6](#multimodal-extension-hypotheses)；候选 A/B/C 在通过固定集、held-out、token 反塌缩与 B=1/g=4 前不得接默认/接回 encoder。

## 3. 完整实验目录索引

> 由 `experiments/*/README.md` 的标题与首条状态行自动整理，按日期倒序；`（无 README）` 表示该目录只有 raw/或脚本。**这里只是入口**，实际协议/数字/结论以对应 `README.md` 为准；新增实验请补充对应目录的 README，无需在此复制正文。

### 2026-12-16（104）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-16_c540-pooled-frame-100](experiments/2026-12-16_c540-pooled-frame-100/README.md) | C540 学习式 pooled 帧（§2.2.154）：100 步 A/B | 状态：关闭（未开跑）——§2.2.155 P1 判定该终点不可达，预算转 C541（流式最小二乘帧） |
| [2026-12-16_c541-stream-frame-100](experiments/2026-12-16_c541-stream-frame-100/README.md) | C541 流式最小二乘 pooled 帧（§2.2.155）：100 步 A/B | 状态：已实现、CPU 冒烟通过、排队等主机；主机竞争时让出第一个窗口给 |
| [2026-12-16_c542-teacher-anchor-100](experiments/2026-12-16_c542-teacher-anchor-100/README.md) | C542 教师锚定流式帧（§2.2.156）：100 步 A/B | 状态：已完成（2026-12-16 03:44）：G0/G1/G2/G_d 通过、G4 未通过； |
| [2026-12-16_c543-frontend-unfrozen-100](experiments/2026-12-16_c543-frontend-unfrozen-100/README.md) | C543：前端解冻 100 步（§6y.22 预注册门） | — |
| [2026-12-16_c543-stream-frame-lam1e2-100](experiments/2026-12-16_c543-stream-frame-lam1e2-100/README.md) | C543 流式帧 λ=1e-2（§2.2.155 G-est）：B 单臂 100 步 | 状态：已预注册、排队等主机 |
| [2026-12-16_c544-np-pool-pressure-100](experiments/2026-12-16_c544-np-pool-pressure-100/README.md) | C544 池化对齐压力 0.05 → 0.5（单变量，100 步） | 状态：已预注册、队列中（2026-12-16 04:20 起每 20 s 轮询；两台主机均被并行会话占用： |
| [2026-12-16_c545-ladder-200](experiments/2026-12-16_c545-ladder-200/README.md) | C545 阶梯第二步：200 步 / n=800（λ=1e-2 流式帧） | 状态：已预注册、脚本就绪，暂不排队（先让 C544 拿窗口，避免占两台机） |
| [2026-12-16_c546-relational-metric-100](experiments/2026-12-16_c546-relational-metric-100/README.md) | C546 关系度量蒸馏（§2.2.159）：两点剂量臂 × 100 步 | 状态：已预注册、脚本就绪、队列中（2026-12-16 05:50 起；单臂 B_rm50 w=0.5，见 §2 的修订） |
| [2026-12-16_c547-closed-form-adapter-100](experiments/2026-12-16_c547-closed-form-adapter-100/README.md) | C547 闭式 adapter（§2.2.16-c42 / 9k 已有能力）：单变量 100 步 | — |
| [2026-12-16_c548-shared-frame-100](experiments/2026-12-16_c548-shared-frame-100/README.md) | C548 共享闭式帧（一个 W 服务两模态）：单变量 100 步 | 状态：已预注册、待 C547 读数后排队（主机被并行会话占用） |
| [2026-12-16_c549-closed-form-cap4096-200](experiments/2026-12-16_c549-closed-form-cap4096-200/README.md) | C549 闭式 adapter 的样本量臂（capacity 4096，200 步） | 状态：已预注册，仅在 C547 的 G0（含 G3 机制生效）通过后启动 |
| [2026-12-16_c550-joint-gram-100](experiments/2026-12-16_c550-joint-gram-100/README.md) | C550 联合 Gram 关系度量（§2.2.164）：单臂 × 100 步 | 状态：已预注册、脚本就绪、队列中 |
| [2026-12-16_c551-joint-paired-weight-100](experiments/2026-12-16_c551-joint-paired-weight-100/README.md) | C551 联合 Gram + 配对项加权（§2.2.167）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C550 之后 |
| [2026-12-16_c552-shared-adapter-100](experiments/2026-12-16_c552-shared-adapter-100/README.md) | C552 共享学习式适配器（§2.2.169）：单臂 × 100 步 | 状态：已预注册、脚本就绪、与 C550/C551 一起排队 |
| [2026-12-16_c553-queue-nce-100](experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 |
| `2026-12-16_c553-reader-bypass` | （无标题） | — |
| [2026-12-16_c554-reader-bypass](experiments/2026-12-16_c554-reader-bypass/README.md) | C554 reader 尾部旁路 100 步 A/B：δ 大幅收窄但 G1 未过、β 近零（未被吸收为 0） | 状态：未过预注册 G1（negative 分支）；G2 仅 secondary 头踩线；代价门通过；不转默认 |
| `2026-12-16_c555-dz-inverse-dynamics-ab` | （无标题） | — |
| [2026-12-16_c555-semantic-anchor-block](experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） |
| [2026-12-16_c556-dz-inverse-dynamics-ab](experiments/2026-12-16_c556-dz-inverse-dynamics-ab/README.md) | C556 Δz 逆动力学 A/B：完成，机制门未通过（仅限本短训配方） | 当前状态：三臂各 100 optimizer steps 已完成；validation 主判据与 q 反事实均未通过。test 与训练对复评同向。不延长、不扫权重/尺度/核方法。 |
| [2026-12-16_c557-text-mask-ratio-200](experiments/2026-12-16_c557-text-mask-ratio-200/README.md) | C557 文本侧掩码剂量（200 步）：反塌缩单变量臂 | 状态：已预注册、脚本就绪、待空机 |
| [2026-12-16_c558-text-pr-guard-200](experiments/2026-12-16_c558-text-pr-guard-200/README.md) | C558 文本侧池化 PR 守卫（200 步）：反塌缩单变量臂（standby） | 状态：已预注册、脚本就绪；仅在 C557 的 G1 ✗ 且 G2 ✓ 时启动 |
| [2026-12-16_c559-batch4-passes-100](experiments/2026-12-16_c559-batch4-passes-100/README.md) | C559 四倍过样本（B=4 / g=4，100 步）：检验"passes 假说" | 状态：已预注册、脚本就绪、暂停排队（2026-12-16 11:2x：program-status §22 发现 pooled 侧 |
| [2026-12-16_c560-pooled-tap-consistency-100](experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | C560 pooled tap 一致性（100 步双臂）：先修仪器，再判机制 | 状态：已预注册、脚本就绪、待跑（2026-12-16 11:3x） |
| `2026-12-16_c561-direct-count-source` | （无标题） | — |
| [2026-12-16_c562-direct-count-source](experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓；G1/G2/G3 ✗。观察到稳定的反预期 signed effect，而不是可用的内容选择性。不转默认、不训练、不扫位置/层数/权重/seed。 |
| [2026-12-16_dynamics-gauge-toy-v33](experiments/2026-12-16_dynamics-gauge-toy-v33/README.md) | G4/v33：DKW 分位校准——相关故障下可用的认证口径（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v34](experiments/2026-12-16_dynamics-gauge-toy-v34/README.md) | G4/v34：分位校准的失效检测——漂移下证书必须自己作废（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v35](experiments/2026-12-16_dynamics-gauge-toy-v35/README.md) | G4/v35：anytime-valid 漂移检测——e-process vs 分块检验（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v36](experiments/2026-12-16_dynamics-gauge-toy-v36/README.md) | G4/v36：证书生命周期——失效 → 重校准 → 留出验证 → 重开（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v37](experiments/2026-12-16_dynamics-gauge-toy-v37/README.md) | G3/v37：GQA/MQA 下的掩码粒度——kv 组是最小安全粒度（DEV §2.2.124） | — |
| [2026-12-16_dynamics-gauge-toy-v38](experiments/2026-12-16_dynamics-gauge-toy-v38/README.md) | G4/v38：重开失败 → 退役——恢复决策与证书失效（DEV §2.2.124.2、§2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v39](experiments/2026-12-16_dynamics-gauge-toy-v39/README.md) | G4/v39：standby 替换——预校准证书与独立性前提（DEV §2.2.124.2、§2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v40](experiments/2026-12-16_dynamics-gauge-toy-v40/README.md) | G4/v40：主备联合失效监控——独立性的 anytime-valid 检验（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v41](experiments/2026-12-16_dynamics-gauge-toy-v41/README.md) | G4/v41：热备切换门禁——条件化联合失效的 SPRT（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v42](experiments/2026-12-16_dynamics-gauge-toy-v42/README.md) | G3/v42：多层 GQA 的掩码粒度与放置——整组 × 每层（DEV §2.2.124） | — |
| [2026-12-16_dynamics-gauge-toy-v43](experiments/2026-12-16_dynamics-gauge-toy-v43/README.md) | G3/v43：组级掩码的代价、端点支配与 per-task κ（DEV §2.2.124） | — |
| [2026-12-16_dynamics-gauge-toy-v44](experiments/2026-12-16_dynamics-gauge-toy-v44/README.md) | G3/v44：per-edge 路由下的掩码决策——κ 规则要逐组做（DEV §2.2.124） | — |
| [2026-12-16_dynamics-gauge-toy-v45](experiments/2026-12-16_dynamics-gauge-toy-v45/README.md) | G3/v45：多模态同时故障下 κ 决策的可分解性（DEV §2.2.124） | — |
| [2026-12-16_dynamics-gauge-toy-v46](experiments/2026-12-16_dynamics-gauge-toy-v46/README.md) | §2.2.124：共享对角 SSM 的退役残差与精确隔离（v46） | — |
| [2026-12-16_dynamics-gauge-toy-v47](experiments/2026-12-16_dynamics-gauge-toy-v47/README.md) | §2.2.124：选择性扫描下的精确退役与热接入污染（v47） | — |
| [2026-12-16_dynamics-gauge-toy-v48](experiments/2026-12-16_dynamics-gauge-toy-v48/README.md) | G4/v48：切换门禁的生命周期预算（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v49](experiments/2026-12-16_dynamics-gauge-toy-v49/README.md) | G4/v49：同一备用反复尝试时的预算语义（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v50](experiments/2026-12-16_dynamics-gauge-toy-v50/README.md) | G4/v50：吸收态判定在闭环里的备用耗尽（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v51](experiments/2026-12-16_dynamics-gauge-toy-v51/README.md) | 门控闭环 v51：失去备用 vs 误切共享失效源（DEV §2.2.124.3 / §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v52](experiments/2026-12-16_dynamics-gauge-toy-v52/README.md) | G4/v52：漂移窗口污染流式帧，认证门控把偏差压成"延迟×占比"（DEV §2.2.155 / §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v53](experiments/2026-12-16_dynamics-gauge-toy-v53/README.md) | G4/v53：错帧期能"修帧"而不是丢掉——但只对帧错位成立（DEV §2.2.155 / §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v54](experiments/2026-12-16_dynamics-gauge-toy-v54/README.md) | G4/v54：混合故障下 ProcResid 有盲区，稳健 Procrustes 反而更差（DEV §2.2.155 / §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v55](experiments/2026-12-16_dynamics-gauge-toy-v55/README.md) | G4/v55：残差对正交漂移恒不变，真实特征上正交帧估计不可用（DEV §2.2.155 / §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v56](experiments/2026-12-16_dynamics-gauge-toy-v56/README.md) | G4/v56：真实特征上"帧自监控"只看得见 ≥20° 漂移，小漂移必须靠投票证书（DEV §2.2.155 / §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v57](experiments/2026-12-16_dynamics-gauge-toy-v57/README.md) | G4/v57：短漂移对分块监控不可见，门控以数据饥饿换安全（DEV §2.2.124.2 / §2.2.155） | — |
| [2026-12-16_dynamics-gauge-toy-v58](experiments/2026-12-16_dynamics-gauge-toy-v58/README.md) | G4/v58：生命周期期望误差 = 偏置地板 + $p_{\rm dead}\times$ 漂移地板（DEV §2.2.124.2/.3） | — |
| [2026-12-16_dynamics-gauge-toy-v59](experiments/2026-12-16_dynamics-gauge-toy-v59/README.md) | G4/v59：重校准按样本量计费，$N^*$ ≫ 生命周期内可用帧 ⇒ 备用池只减不增（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v60](experiments/2026-12-16_dynamics-gauge-toy-v60/README.md) | G4/v60：证书过期的备用仍可接管——决策量是漂移后验，不是证书有效期（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v61](experiments/2026-12-16_dynamics-gauge-toy-v61/README.md) | G4/v61：恢复通道的两笔成本——漂移率标定是 K 次探针，证书重签才是 N* 票（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v62](experiments/2026-12-16_dynamics-gauge-toy-v62/README.md) | G4/v62：恢复通道接成生产策略后，渐进探针的启动代价（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v63](experiments/2026-12-16_dynamics-gauge-toy-v63/README.md) | G4/v63：多备用选择的选择偏差——挑最小的 $\hat\sigma$ 必须做多重比较修正（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v64](experiments/2026-12-16_dynamics-gauge-toy-v64/README.md) | G4/v64：序贯重看的 optional stopping——要么没保证，要么把恢复通道压死（DEV §2.2.124.2） | — |
| [2026-12-16_dynamics-gauge-toy-v65](experiments/2026-12-16_dynamics-gauge-toy-v65/README.md) | G2/v65：残差不能证认定帧——秩亏时 Procrustes 解在补集上任意（DEV §2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v66](experiments/2026-12-16_dynamics-gauge-toy-v66/README.md) | G2/v66：树不可检、单环不可定位、冗余环才定位（DEV §2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v67](experiments/2026-12-16_dynamics-gauge-toy-v67/README.md) | G2/v67：定位能力由环结构决定——多故障交集必失效，最小命中集才能解码（DEV §2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v68](experiments/2026-12-16_dynamics-gauge-toy-v68/README.md) | G2/v68：Procrustes 帧误差按 $\sigma d/\sqrt n$ 标度，残差不能当误差代理（DEV §2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v69](experiments/2026-12-16_dynamics-gauge-toy-v69/README.md) | G2/v69：各向异性让帧误差亚线性增长（$\kappa^{0.59}$），线性 $\kappa$ 界偏保守（DEV §2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v70](experiments/2026-12-16_dynamics-gauge-toy-v70/README.md) | G2/v70：$\kappa$ 指数由“病态方向数”决定——单方向病态几乎不放大（DEV §2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v74](experiments/2026-12-16_dynamics-gauge-toy-v74/README.md) | G2/v74：谱越陡，$\kappa$ 指数越高（幂律谱 $\approx0.75$，几何谱 $0.59$，单方向 $0.02$）（DEV §2.2.141） | — |
| [2026-12-16_dynamics-gauge-toy-v81](experiments/2026-12-16_dynamics-gauge-toy-v81/README.md) | G4/v81：退役/接入更新共享主干时，旧模态丢的是“帧”还是“信息”？（DEV §2.2.124.5） | — |
| [2026-12-16_dynamics-gauge-toy-v86](experiments/2026-12-16_dynamics-gauge-toy-v86/README.md) | G2/v86：适配器路由只认证**正交**帧；非正交关系靠残差门拒绝，白化后恢复（DEV §2.2.124.5） | — |
| [2026-12-16_dynamics-gauge-toy-v87](experiments/2026-12-16_dynamics-gauge-toy-v87/README.md) | G4/v87：适配器的两类参数化——自由线性 vs 正交 Procrustes（DEV §2.2.124.5） | — |
| [2026-12-16_e2-content-gate-table](experiments/2026-12-16_e2-content-gate-table/README.md) | E2：内容门禁表（内容类型 × 可泛化读数 × null × 同模态天花板） | — |
| [2026-12-16_e6-precore-preflight](experiments/2026-12-16_e6-precore-preflight/README.md) | E6 pre-core 只读预检：旋转等变性与线性补偿可达性 | — |
| [2026-12-16_frame-calibration-cost](experiments/2026-12-16_frame-calibration-cost/README.md) | 跨模态线性帧的标定成本与稳定性：帧是**函数**，不是坐标系 | 状态：完成（探索性，未预注册）。二十四条结论 + 两条对外部臂的独立复核（§3.20 门禁/预登记、§3.21 预登记被否；§3.24 改判：缺口来自 buffer 的跨时间混样，不是"流式矩 ≠ 批量解"）。最后十六条是 04:0x–07:0x 追加（含 四个臂的实测与 §3.36 的坐标分配曲线）： |
| [2026-12-16_g2-instance-pairing-v99](experiments/2026-12-16_g2-instance-pairing-v99/README.md) | G2/v99：token 特征里几乎只有"样本无关语义"，没有实例对应（真实特征，只读） | — |
| [2026-12-16_g2-layer-probe-v92](experiments/2026-12-16_g2-layer-probe-v92/README.md) | G2/v92：换表示层救不回线性对应——瓶颈是配对内容而非空间（真实特征，只读） | — |
| [2026-12-16_g2-mlp-subspace-v97](experiments/2026-12-16_g2-mlp-subspace-v97/README.md) | G2/v97：容量不是瓶颈——MLP 只比线性好 2%，朴素共享编码器会塌缩（真实 token 特征，只读） | — |
| [2026-12-16_g2-real-cca-probe-v91](experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — |
| [2026-12-16_g2-real-feature-probe-v90](experiments/2026-12-16_g2-real-feature-probe-v90/README.md) | G2/v90：真实 checkpoint 图文特征上的帧估计——生产门直接拒绝（DEV §2.2.124.5） | — |
| [2026-12-16_g2-region-phrase-pair-v100](experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | G2/v100：真值区域–短语配对上仍然没有实例对应（真实特征，只读） | — |
| [2026-12-16_g2-scale-floor-v102](experiments/2026-12-16_g2-scale-floor-v102/README.md) | G2/v102：正交帧残差的尺度下界，以及"为什么被拒"的原因诊断 | — |
| [2026-12-16_g2-tap-frame-v101](experiments/2026-12-16_g2-tap-frame-v101/README.md) | G2/v101：有对应、但没有帧——同一个估计器在四个读出位置上都说"没有正交帧"（真实特征，只读） | — |
| [2026-12-16_g2-token-pair-probe-v93](experiments/2026-12-16_g2-token-pair-probe-v93/README.md) | G2/v93：token 级配对也认证不了帧，但揭示了"线性信号在、帧不在"（真实特征，只读） | — |
| [2026-12-16_g2-vicreg-subspace-v98](experiments/2026-12-16_g2-vicreg-subspace-v98/README.md) | G2/v98：VICReg 修好塌缩，但共享空间仍过不了帧门（真实 token 特征，只读） | — |
| [2026-12-16_g3-both-retrieval-directions-v131](experiments/2026-12-16_g3-both-retrieval-directions-v131/README.md) | G3/v131：路由收益是否方向对称——i2t 与 t2i 双口径 | — |
| [2026-12-16_g3-drift-axis-calibration-v128](experiments/2026-12-16_g3-drift-axis-calibration-v128/README.md) | G3/v128：θ_high 随漂移幅度的标定曲线（特征插值轴） | — |
| [2026-12-16_g3-four-readout-sides-v129](experiments/2026-12-16_g3-four-readout-sides-v129/README.md) | G3/v129：双侧漂移的帧识别——四读出判「哪一侧陈旧」 | — |
| [2026-12-16_g3-frame-fault-gate-v121](experiments/2026-12-16_g3-frame-fault-gate-v121/README.md) | G3/v121：真实特征上的帧故障行门控——检出、代价、分诊与补救 | — |
| [2026-12-16_g3-frame-identification-v124](experiments/2026-12-16_g3-frame-identification-v124/README.md) | G3/v124：逐行帧识别与读出路由——有帧库时无标签定位「这一行来自另一帧」 | — |
| [2026-12-16_g3-protocol-mismatch-v133](experiments/2026-12-16_g3-protocol-mismatch-v133/README.md) | G3/v133：声明帧正确但预处理协议不同——闭集验证只识破一半 | — |
| [2026-12-16_g3-real-mask-calibration-v120](experiments/2026-12-16_g3-real-mask-calibration-v120/README.md) | G3/v120：真实特征上的行级残差门控——检出、代价与阈值标定 | — |
| [2026-12-16_g3-real-small-drift-v130](experiments/2026-12-16_g3-real-small-drift-v130/README.md) | G3/v130：真实小漂移对上的门控——c541 A/B 两臂 | — |
| [2026-12-16_g3-self-calibrated-tau-v126](experiments/2026-12-16_g3-self-calibrated-tau-v126/README.md) | G3/v126：二段阈值能否自校准——批次内双峰 vs 供体标定分位 | — |
| [2026-12-16_g3-shared-correction-triage-v122](experiments/2026-12-16_g3-shared-correction-triage-v122/README.md) | G3/v122：帧故障的分诊——「一次全局仿射校正能否解释坏行」 | — |
| [2026-12-16_g3-three-regime-gate-v127](experiments/2026-12-16_g3-three-regime-gate-v127/README.md) | G3/v127：三档门控——批级 flag 率识别全局帧故障，二段只用于混合批 | — |
| [2026-12-16_g3-triage-operating-characteristic-v123](experiments/2026-12-16_g3-triage-operating-characteristic-v123/README.md) | G3/v123：分诊统计的工作特性——收缩/插值混淆、尺度无关归位比与功效边界 | — |
| [2026-12-16_g3-two-stage-frame-gate-v125](experiments/2026-12-16_g3-two-stage-frame-gate-v125/README.md) | G3/v125：帧识别的二段验证——「路由后是否归位」压低内容故障误判 | — |
| [2026-12-16_g3-unknown-frame-reject-v132](experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md) | G3/v132：帧库外的帧能否被拒识 | — |
| [2026-12-16_g4-correspondence-gate-v103](experiments/2026-12-16_g4-correspondence-gate-v103/README.md) | G4/v103：语义新模态的对应型接入证据——置换零标定 + 协议实现 | — |
| [2026-12-16_g4-correspondence-power-v104](experiments/2026-12-16_g4-correspondence-power-v104/README.md) | G4/v104：对应型证据的功效曲线——`min_pairs` 从设计值变成标定值 | — |
| [2026-12-16_g4-correspondence-specificity-v110](experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) | G4/v110：对应门的拒绝侧特异性——在真值 region–phrase 已知负例上复核 | — |
| [2026-12-16_g4-linear-promotion-v112](experiments/2026-12-16_g4-linear-promotion-v112/README.md) | G4/v112：线性映射能读到对应，但不是共享帧 | — |
| [2026-12-16_g4-multi-candidate-v105](experiments/2026-12-16_g4-multi-candidate-v105/README.md) | G4/v105：多候选接入的显著性折算（Šidák）与功效代价 | — |
| [2026-12-16_g4-promotion-cost-v107](experiments/2026-12-16_g4-promotion-cost-v107/README.md) | G4/v107：提升的读出迁移代价——陈旧读出、共享读出与重拟合 | — |
| [2026-12-16_g5-drift-geometry-v119](experiments/2026-12-16_g5-drift-geometry-v119/README.md) | G5/v119：跨 ckpt 漂移的几何——不是"只是平移" | — |
| [2026-12-16_g5-readout-transfer-v118](experiments/2026-12-16_g5-readout-transfer-v118/README.md) | G5/v118：拟合读出的跨 ckpt 可移植性——失配几乎全在均值 | — |
| [2026-12-16_z-readability-toy](experiments/2026-12-16_z-readability-toy/README.md) | 合成 toy：瓶颈之后"内容还能不能线性读出"，取决于目标里有没有可读性 | 状态：完成（探索性，单 seed；seed 1 复算因本机负载过高未完成，不作为证据） |

### 2026-12-15（187）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-15_alignment-contradiction-synthesis](experiments/2026-12-15_alignment-contradiction-synthesis/README.md) | 跨模态对齐的主要矛盾与推进方案（综合，2026-12-15） | 裁决：关闭中心化 CFD 线；中心化只修复了容量/秩，没有把逐样本教师内容写进 |
| [2026-12-15_c403-centered-pooled-target](experiments/2026-12-15_c403-centered-pooled-target/README.md) | C403 池化目标去中心：把共模从优化问题里拿掉 | 状态：100 步完成并释放主机；G1 过，G2/G3/G4/G5 按驱动旧口径未过。 训练用的是“学生减教师均值”的非对称去中心，不能据此判 DC 容量不足或直接解冻 core。另发现文本 pr_t/pre_pr_t 未排除 pad，故“pre-head encoder 丢秩”归因撤回；valid-only PR 缺失。未存 ckpt。 |
| [2026-12-15_c404-discriminative-pool](experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | — |
| [2026-12-15_c418-c404-core-unfreeze-nce100](experiments/2026-12-15_c418-c404-core-unfreeze-nce100/README.md) | C418：C431 同配方下解冻共享 core 的 100 步判别 | 状态：有效 100 步已完成（EXIT=0）；H1/H2 未过，不延长、不扫 core lr、不转默认。 |
| [2026-12-15_c419-c404-core-unfreeze-nce100](experiments/2026-12-15_c419-c404-core-unfreeze-nce100/README.md) | C419：C404 core-unfreeze 诊断预留（未训练、已被优先级修正取代） | 当前状态：DEFERRED_NOT_RUN。不得把本目录引用为 C419 实验阴性、阳性或已完成预注册；若未来重开，需要重新预留/确认编号、写完整预注册与数学边界，并先取得新的 readout/data 证据。 |
| `2026-12-15_c420-source-frame-calibration` | （无标题） | — |
| [2026-12-15_c421-source-frame-calibration](experiments/2026-12-15_c421-source-frame-calibration/README.md) | C421 源 token 坐标校准：pooled 帧修正能否改变 decoder 源特异性 | 状态：正式远程 GPU CE 未完成；另完成本地 CPU fp32 两窗口各 8 行的补充协议，所有映射的源身份主指标均未过功能门。CPU 结果不能替代预注册 GPU 正式裁决，也不据此宣称全部映射/数据集已被否定。 02:48–03:08 排队期间两台主机分别被 cone/C404/WPA 占用，驱动按 20 分钟上限以 NO_LEASE 退出；L0… |
| `2026-12-15_c422-source-token-structure` | （无标题） | — |
| [2026-12-15_c423-source-token-structure](experiments/2026-12-15_c423-source-token-structure/README.md) | C423 源 token 的均值、残差与顺序：p0h 两窗口只读消融 | 状态：完成；未训练、未改模型/损失默认值、未使用远程 GPU |
| `2026-12-15_c424-shared-ridge-frame` | （无标题） | — |
| [2026-12-15_c425-shared-ridge-frame](experiments/2026-12-15_c425-shared-ridge-frame/README.md) | C425 独立双侧 ridge 与共享斜率：C404 的检索增益是不是共同标架？ | 状态：完成（只读，无训练） |
| `2026-12-15_c426-paired-teacher-target` | （无标题） | — |
| [2026-12-15_c427-paired-teacher-target](experiments/2026-12-15_c427-paired-teacher-target/README.md) | C427 共同配对教师目标：闭式检验不支持再换 pooled 回归目标 | 状态：完成，NO_GO；未训练 |
| `2026-12-15_c428-text-layer-readout-audit` | （无标题） | — |
| [2026-12-15_c429-text-layer-readout-audit](experiments/2026-12-15_c429-text-layer-readout-audit/README.md) | C429 文本/图像分层 ridge 审计：初版缓存混用，p0h 结论已更正 | 状态：初版 raw/layer_ridge.json 的 p0h 解释作废；同 p0h 重算由 C431 完成。本目录只保留事故与初版证据，不把旧表作为架构决策依据。 |
| `2026-12-15_c430-frontend-z-bypass` | （无标题） | — |
| [2026-12-15_c431-frontend-z-bypass](experiments/2026-12-15_c431-frontend-z-bypass/README.md) | C431：frontend→Z 零初始化残差 bypass——健康部分改善，直接 Z 对齐未恢复 | 状态：真实 0.3B 双臂 100 步完成，EXIT=0；不延长、不转默认 |
| [2026-12-15_c432-cone-a1-same-host-control](experiments/2026-12-15_c432-cone-a1-same-host-control/README.md) | C432：cone α=1/t15 的同主机 `w=0` 对照 | 状态：100 步对照与双口径探针完成。cone 对固定词方向读出有真实增量，但绝对身份读数低、split-half ridge 下降（fit4096 不显著）、梯度比 1.62×；按预注册的 .08 绝对下限（实测 .07932）不授权新的延长。 |
| `2026-12-15_c433-text-token-color-readout` | （无标题） | — |
| [2026-12-15_c434-text-token-color-readout](experiments/2026-12-15_c434-text-token-color-readout/README.md) | C434 文本 token 读出与颜色语义：跨模型预检，非 C404 同模型裁决 | 状态：只读完成；不能据此判定 C404 的 mean/last/max 谁更好。需要同一 C404 encoder 的全 eval token 读数。 |
| `2026-12-15_c435-ridge-independent-test` | （无标题） | — |
| [2026-12-15_c436-ridge-independent-test](experiments/2026-12-15_c436-ridge-independent-test/README.md) | C436：ridge400 独立行复现——实例迁移通过，反塌缩/语义/decoder 迁移未通过 | 状态：完成。R1/T1/D1 通过；H1 失败；S1 未见显著颜色语义；decoder/source 迁移未获支持。 |
| `2026-12-15_c437-ridge-pool2048-400` | （无标题） | — |
| [2026-12-15_c438-ridge-pool2048-400](experiments/2026-12-15_c438-ridge-pool2048-400/README.md) | C438：2048 行 ridge 读出 400 步——检索随数据量改善，但健康与绝对精度仍未达标 | 状态：完成；不转默认、不直接延长到长训 |
| `2026-12-15_c439-rdet-pool2048-400` | （无标题） | — |
| [2026-12-15_c440-rdet-pool2048-400](experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | C440：2048 行 ridge + pool-detach 400 步——编码器健康恢复，但直接 Z 仍不对齐 | 状态：完成，EXIT=0；单 seed；不转默认、不直接延长成长训 |
| `2026-12-15_c441-dc-residual-shared-z` | （无标题） | — |
| [2026-12-15_c443-raw-z-frame-transfer](experiments/2026-12-15_c443-raw-z-frame-transfer/README.md) | C443：raw-Z frame transfer（预留，尚未形成训练方案） | 状态：只有编号预留与只读证据，未训练、未实现新目标。 |
| [2026-12-15_c444-raw-z-frame-transfer](experiments/2026-12-15_c444-raw-z-frame-transfer/README.md) | C444：raw-Z 固定帧迁移与 sharedPCA256 教师语义确认 | 状态：原始 confirmation216 已完成：P1/P2 通过（教师 sharedPCA256 颜色 .580，类别轴 p=.0375/精确 .0417）；C444-E 为另一 split 的不确定复核；没有学生训练 |
| `2026-12-15_c445-region-source-necessity` | （无标题） | — |
| [2026-12-15_c446-region-source-necessity](experiments/2026-12-15_c446-region-source-necessity/README.md) | C446：C192 区域源必要预检——教师 crop 可解，学生未显示稳定区域特异性 | 状态：只读完成；G1/G2 未通过，不实现/不训练区域 ranking loss。 |
| `2026-12-15_c447-freeze-proj-head-only` | （无标题） | — |
| [2026-12-15_c448-freeze-proj-head-only](experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | C448：冻结 projection 的 head-only 100 步判别——prehead 不变是结构结果，拟合与检索显著退化 | 状态：有效 100 步已完成（PREFLIGHT_EXIT=0、ARM EXIT=0）；结构不变量通过，但 token 保持与 ridge 检索门失败，不采纳冻结 projection。 |
| `2026-12-15_c449-region-text-prior-audit` | （无标题） | — |
| [2026-12-15_c450-region-text-prior-audit](experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计；未产生模型评分，不可裁决文本先验。 |
| `2026-12-15_c451-contrast-only-region-source` | （无标题） | — |
| [2026-12-15_c452-contrast-only-region-source](experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成；G1/G2 未通过，不实现区域 ranking loss。 |
| `2026-12-15_c453-flickr-only-control` | （无标题） | — |
| [2026-12-15_c454-flickr-only-control](experiments/2026-12-15_c454-flickr-only-control/README.md) | C454 Flickr-only control for C405 OCR pairing | 状态：已完成 2 步预检、100 步训练与 Flickr 双窗口探针；同预算对照未见 OCR 一致增量，不转默认 |
| `2026-12-15_c455-c436-stage1-train4096-ridge` | （无标题） | — |
| [2026-12-15_c456-c436-stage1-train4096-ridge](experiments/2026-12-15_c456-c436-stage1-train4096-ridge/README.md) | C456 / C417b：stage1 专属 train4096 ridge 对照 | 状态：完成。G0/复训等价通过；G1 未达预注册训练增益门限，G2 原生 Z 非劣性失败，G3=stage1 已有强读出。只有 i2t 外部 ridge 的局部改善，伴随 t2i 与 direct Z 退化，不能宣称 encoder 对齐成功。 |
| `2026-12-15_c457-multipositive-geometry` | （无标题） | — |
| [2026-12-15_c458-multipositive-geometry](experiments/2026-12-15_c458-multipositive-geometry/README.md) | C458：同 scene 多 caption 的集合几何与假负例前提审计（只读，未训练） | 裁决：当前 p0h 直接 Z 的多 caption 训练提案否定停止；不实现生产数据通路、不启动训练。 这不是首次阴性：C415 已在同一 w1 特征上用三个内部 split 按预注册阈值给出 NO_GO_FOR_MULTICAP_TRAINING。C458 的独立增量是全窗口配对/长度 null、w2 复核、文本—文本聚簇、集合 CE、PC 假负例前… |
| `2026-12-15_c459-proj-lr-equal-base` | （无标题） | — |
| `2026-12-15_c460-proj-lr-equal-base` | （无标题） | — |
| `2026-12-15_c461-ocr-teacher-feasibility` | （无标题） | — |
| [2026-12-15_c462-ocr-teacher-feasibility](experiments/2026-12-15_c462-ocr-teacher-feasibility/README.md) | C462 OCR 教师信号可行性闸门 | 状态：已完成 256 图教师闸门；dedup OCR 有稳定教师信号，建议下一支只改“OCR 去重”做同预算短训 |
| `2026-12-15_c463-sched1200-holdout-confirm` | （无标题） | — |
| [2026-12-15_c464-sched1200-holdout-confirm](experiments/2026-12-15_c464-sched1200-holdout-confirm/README.md) | C464：sched1200 最强 direct-Z 的 holdout216 独立行确认 | 状态：有效 1200 步完成（EXIT=0）；original256 逐值复现 sched1200，holdout216 通过预注册描述性迁移门；但 top1/语义/decoder 证据仍弱，不延长、不称语义对齐。 |
| `2026-12-15_c465-caption-consensus-target` | （无标题） | — |
| [2026-12-15_c466-caption-consensus-target](experiments/2026-12-15_c466-caption-consensus-target/README.md) | C466：caption 共识中心性是共模信号，不是图像实例选择信号（只读） | 裁决：停止 reliability/consensus-weighted caption 训练方向。 两个学生窗口的“中心性→own-image cos”关联都显著为正，长度调整后仍正；但图像→scene MRR 相对统一均值的变化为 −.0027～+.0012（w1）和 −.0002～+.0006（w2），CI 全跨 0，远低于预注册 +.01 且… |
| `2026-12-15_c467-multicap-ridge-denoise` | （无标题） | — |
| [2026-12-15_c468-multicap-ridge-denoise](experiments/2026-12-15_c468-multicap-ridge-denoise/README.md) | C468：多 caption 均值的 ridge 降噪检验——增益不稳定，未过预注册门（只读） | 裁决：mean 降噪臂停止，不进入训练机制。 w1 只有 1/3 split 达到 +.03，w2 也只有 1/3；没有任何 split 的 mean ΔMRR CI 不含 0（w2/456 的 CI 为正，但 Δ=.0361 只满足该一个 split），且 w2/789 为负。未加权 all-rows 的较好数字只是 mean + λ/R 的正则化剂… |
| `2026-12-15_c469-hard-negative-reaudit` | （无标题） | — |
| [2026-12-15_c470-hard-negative-reaudit](experiments/2026-12-15_c470-hard-negative-reaudit/README.md) | C470：历史路线复核后的难候选审计——code 有信号，原生 Z 仍无直接对应 | 判定：按预注册规则 GO，仅授权 C476 core-unfreeze A/B。不是语义对齐、decoder 使用或 core 容量因果证明。 |
| `2026-12-15_c471-input-cdc-gate0` | （无标题） | — |
| [2026-12-15_c472-input-cdc-gate0](experiments/2026-12-15_c472-input-cdc-gate0/README.md) | C472 输入响应 CDC Gate 0：执行配置、运行手册与结果 | 状态：正式 32 图已完成；最终裁决 INCONCLUSIVE（不是 GO，也不是 NO_GO）。 |
| `2026-12-15_c473-color-counterfactual-source-gate` | （无标题） | — |
| [2026-12-15_c474-color-counterfactual-source-gate](experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | C474：相同全 mask query 的红/蓝互补目标对——数据可识别性与 source-use 门 | 状态：128 对有效评分完成；配对特异 source 效应为零量级，按预注册 WEAK_OR_FLAT，不训练、不扫参。事后发现约 .036 nat 的共同红−蓝 source 偏置，但不是正确图像配对信号。 |
| `2026-12-15_c475-core-unfreeze-fresh-confirm` | （无标题） | — |
| `2026-12-15_c476-core-unfreeze-fresh-confirm` | （无标题） | — |
| `2026-12-15_c477-native-z-paired-baseline` | （无标题） | — |
| [2026-12-15_c478-native-z-paired-baseline](experiments/2026-12-15_c478-native-z-paired-baseline/README.md) | C478：只让配对 InfoNCE 作用，并未把原生 Z 配对写得更好 | — |
| `2026-12-15_c479-crossce-source-vjp-anchor` | （无标题） | — |
| [2026-12-15_c480-crossce-source-vjp-anchor](experiments/2026-12-15_c480-crossce-source-vjp-anchor/README.md) | C480：cross-CE 源 token VJP 对冻结锚空间的一阶耦合 | 状态：完成（p0h，两窗口 32/31 有效行）：NO_PREFERENTIAL_COUPLING_DETECTED。只有小的次级方向偏好，不支持“cross-CE 源梯度强烈沿冻结语义锚方向”，也不证明语义隔离或训练后安全。 |
| `2026-12-15_c481-history-route-audit` | （无标题） | — |
| [2026-12-15_c482-history-route-audit](experiments/2026-12-15_c482-history-route-audit/README.md) | C482：历史实验路线复核台账 | 结论：值得做一次保存权重的官方 eval + source CE，不值得直接延长、扫切点或宣称语义对齐。→ C488。 |
| `2026-12-15_c483-ocr-dedup-v1` | （无标题） | — |
| [2026-12-15_c484-ocr-dedup-v1](experiments/2026-12-15_c484-ocr-dedup-v1/README.md) | C484 OCR 去重短训（C405 单变量 follow-up） | 状态：未开跑；原训练依据已被 C462 更正推翻，脚本仅留作可复用实现，不得按原假设直接启动 |
| `2026-12-15_c485-c464-frozen-center-hardneg` | （无标题） | — |
| [2026-12-15_c486-c464-frozen-center-hardneg](experiments/2026-12-15_c486-c464-frozen-center-hardneg/README.md) | C486：C464 direct-Z 的难候选与跨窗口冻结中心复核（只读，完成） | — |
| `2026-12-15_c487-c464-ckpt-official-transfer` | （无标题） | — |
| [2026-12-15_c488-c464-ckpt-official-transfer](experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | C488：C464 同配方恢复 run——官方 eval512 几何弱迁移通过，reader/decoder 源选择未通过 | — |
| `2026-12-15_c489-c464-decoder-bridge-feasibility` | （无标题） | — |
| [2026-12-15_c490-c464-decoder-bridge-feasibility](experiments/2026-12-15_c490-c464-decoder-bridge-feasibility/README.md) | C490：decoder own/other/zero 管线可行性——16 行区间跨 0，不构成源特异性 | — |
| `2026-12-15_c491-c464-recovery-decoder-eval512` | （无标题） | — |
| `2026-12-15_c492-c464-recovery-decoder-eval512` | （无标题） | — |
| `2026-12-15_c493-top1-direction-audit` | （无标题） | — |
| [2026-12-15_c494-top1-direction-audit](experiments/2026-12-15_c494-top1-direction-audit/README.md) | C494：C472 top1 响应方向的语义与跨图一致性审计 | — |
| `2026-12-15_c495-recolor-matched-query-gate` | （无标题） | — |
| `2026-12-15_c496-recolor-matched-query-gate` | （无标题） | — |
| `2026-12-15_c497-region-text-leakage-audit` | （无标题） | — |
| [2026-12-15_c498-region-text-leakage-audit](experiments/2026-12-15_c498-region-text-leakage-audit/README.md) | C498：C446/C452 答案词复制审计——直接泄漏仅 6/68，不能解释区域阴性 | 结论：可直接复制的目标答案 token 只出现在 6/68 个角色（6 对、5 张图），不是普遍现象；没有证据表明它解释了 C446 的无 own-region 优势。 C452 已 mask 全部字母/数字 subword，仍保持 own/other 阴性，因此区域结论的主要边界不是“答案词仍留在原句”。 |
| `2026-12-15_c499-sng-image-bank` | （无标题） | — |
| [2026-12-15_c500-sng-image-bank](experiments/2026-12-15_c500-sng-image-bank/README.md) | C500 SNG image-path frozen bank | 状态：Gate 0 未完成；真实 28k 导出与两臂训练尚未启动 |
| `2026-12-15_c501-synthetic-siglip-teacher-gate` | （无标题） | — |
| [2026-12-15_c502-synthetic-siglip-teacher-gate](experiments/2026-12-15_c502-synthetic-siglip-teacher-gate/README.md) | C502：受控合成因子的 SigLIP2 教师可读性门（只读） | 状态：GO_STUDENT_PREFLIGHT。 教师颜色/形状/位置图像 ridge = 1.00/1.00/.719，语义检索 top1 .359/.445 vs 实际 chance .0226；只授权 2-step 学生预检，不授权直接长训或宣称对齐。 |
| [2026-12-15_c503-ocr-lowercase-v1](experiments/2026-12-15_c503-ocr-lowercase-v1/README.md) | C503 OCR 小写化短训（C405 单变量 follow-up） | 状态：训练与双域探针已完成；预注册主判据未满足（见 §结果） |
| `2026-12-15_c504-source-necessary-content-gate` | （无标题） | — |
| [2026-12-15_c505-source-necessary-content-gate](experiments/2026-12-15_c505-source-necessary-content-gate/README.md) | C505：p0h_s400 图像源必要性门（只读） | 状态：SOURCE_USE_PARTIAL，但不支持“正确视觉内容被选择”。Gate 本身不授权训练；用户明确要求内容改变正对照后，另按冻结的区域协议执行。最终区域结果见第 5 节；结果汇总前不启动区域 ranking 或新的 source margin 训练。 |
| `2026-12-15_c506-synthetic-student-readout` | （无标题） | — |
| [2026-12-15_c507-synthetic-student-readout](experiments/2026-12-15_c507-synthetic-student-readout/README.md) | C507：p0h 学生在受控合成因子上的 pooled-Z 可读性门（只读） | 状态：COMPLETED_VALID_RUN = INCONCLUSIVE（2026-12-15 14:45，weste5090 GPU，256/128）。 因子线性读出很强，但跨模态语义 top1 处于 chance 或以下，按预注册冻结规则不构成 GO，也不构成 NO_GO；不授权 100 步训练。 |
| `2026-12-15_c508-synthetic-minimal-ce-preflight` | （无标题） | — |
| [2026-12-15_c509-synthetic-minimal-ce-preflight](experiments/2026-12-15_c509-synthetic-minimal-ce-preflight/README.md) | C509：合成最小 JEPA/recon/I→T CE 的两步接线预检 | 状态：修正版两步预检 PREFLIGHT_PASS（p0h CPU）；原两次运行 INVALID。有效结果只证明接线、贡献集合与梯度可达，不是训练有效性、源使用或对齐证据。C507 仍无有效结果，故不启动 100 步训练。 |
| `2026-12-15_c510-synthetic-source-ce-preflight` | （无标题） | — |
| [2026-12-15_c511-synthetic-source-ce-preflight](experiments/2026-12-15_c511-synthetic-source-ce-preflight/README.md) | C511 / S27：合成 K 因子 query 前提核验与 Lean 下界（无训练） | — |
| `2026-12-15_c512-synthetic-decoder-source-ce` | （无标题） | — |
| [2026-12-15_c513-synthetic-decoder-source-ce](experiments/2026-12-15_c513-synthetic-decoder-source-ce/README.md) | C513：合成因子上的 decoder source-CE 基线（p0h，只读） | 状态：BASELINE_FLAT_ON_PAIRING。 12 对修正输入后，swap−own 三 slot 效应 ≤.001 nat（color 的 CI 下界刚为 0）；own−zero 有 .22–.36 nat 的非特异差异。源身份未被使用。 |
| `2026-12-15_c514-synthetic-trainpy-preflight` | （无标题） | — |
| [2026-12-15_c515-synthetic-trainpy-preflight](experiments/2026-12-15_c515-synthetic-trainpy-preflight/README.md) | C515：生产 train.py 合成数据 2 步预检（CPU 不可行，待 GPU） | 状态：COMPLETED_PASS_GPU（2026-12-15 14:52，修正两处启动器缺陷后）。 首次 CPU 尝试记 UNTESTED_ON_CPU；首次 GPU 尝试（14:45）因 --psi 0 静默失效而含 psi 辅助项，作废；最终版 dense-CE=0/1 两次 2 步预检均 rc=0，非零贡献仅 jepa/recon/cross… |
| `2026-12-15_c516-synthetic-attribute-source-gate` | （无标题） | — |
| [2026-12-15_c517-synthetic-attribute-source-gate](experiments/2026-12-15_c517-synthetic-attribute-source-gate/README.md) | C517：合成属性源门（T-S，只读） | 状态：TASK_PRIOR_TOO_STRONG——任务通过 L0/L1，但答词位的语言先验中位 \|margin\| 为 1.56–1.90 nat，远超 0.10 的 L3 门槛；内容双差在 color 上为 0（且与 margin 同号），在 shape 上 +0.0022 nat 但 margin 反号，因此没有可用的内容选择性证据，且该任务不作为… |
| `2026-12-15_c518-synthetic-ce-source-conditioning` | （无标题） | — |
| [2026-12-15_c519-synthetic-ce-source-conditioning](experiments/2026-12-15_c519-synthetic-ce-source-conditioning/README.md) | C519：合成 top-down cross-text CE 是否创造 decoder 源条件化（CE-on vs CE-off，≤100 步） | — |
| `2026-12-15_c520-region-erasure-gate` | （无标题） | — |
| [2026-12-15_c521-region-erasure-gate](experiments/2026-12-15_c521-region-erasure-gate/README.md) | C521：区域擦除式归因判据的只读闸门 | 状态：GATE_INVALID_READOUT（两条读数都测不了这个判据；见 §4） |
| `2026-12-15_c522-sccv-source-verification` | （无标题） | — |
| [2026-12-15_c523-sccv-source-verification](experiments/2026-12-15_c523-sccv-source-verification/README.md) | C523：SCCV —— 让 CE 无法靠位置先验满足的同 caption 反事实验证（设计 + 预注册，未实现） | — |
| `2026-12-15_c524-content-word-head` | （无标题） | — |
| [2026-12-15_c525-content-word-head](experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支）——G1 不过（B 臂 held-out top-1 低于同臂置换上界），G2 也不过（固定 LM head 的 δ 点估计为负） |
| `2026-12-15_c527-content-word-head-v2` | （无标题） | — |
| [2026-12-15_c528-content-word-head-v2](experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门）——机制读数本身落在 identity_only 的形状上（G1 过、G2 不过），但没有达到预注册要求的可学密度，按预注册"有效行 <300 ⇒ 判本轮仍不足，不判机制，不改配置重跑"执行 |
| [2026-12-15_c529-count-source-gate](experiments/2026-12-15_c529-count-source-gate/README.md) | C529：计数源门（T-C）+ 无 decoder 的 reader 带宽探针（只读） | 状态：形式裁决 NO_POWER（L1 未过冻结门槛），但得到三条比裁决更有信息量的事实，其中 R1 是本条线第一次把「reader 丢内容」与「decoder 不用内容」分开： |
| `2026-12-15_c530-itm-b1-100` | （无标题） | — |
| [2026-12-15_c531-itm-b1-100](experiments/2026-12-15_c531-itm-b1-100/README.md) | C531：Z-only 图文匹配判别头（ITM）100 步单臂 | — |
| `2026-12-15_c532-content-word-head-v3-power` | （无标题） | — |
| [2026-12-15_c533-content-word-head-v3-power](experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 / 0.5%）——机制读数首次同时出现"G1 的 top-1 与 AP 双双高于置换上界、但 CI 下限仍未过多数类"和"G2 两窗 δ 点估计首次转正、但 CI 仍含 0"，按预注册仍不判机制 |
| [2026-12-15_c534-snc-loss-smoke](experiments/2026-12-15_c534-snc-loss-smoke/README.md) | C534：SNC 损失实现与 CPU 冒烟（opt-in，默认关闭） | 状态：实现完成、冒烟通过、未训练。默认配置逐位不变；weight=0 与不传任何 |
| [2026-12-15_c535-snc-count-ab](experiments/2026-12-15_c535-snc-count-ab/README.md) | C535：SNC 计数任务 A/B（100 步 × 2 臂，排队执行中） | 状态：排队中。两台 4090 都被其他实验占用（westc 的 C533、westb 的 C386）， |
| [2026-12-15_c536-text-nomask-100](experiments/2026-12-15_c536-text-nomask-100/README.md) | C536 文本塔 valid-mask 协议把共享秩从 8 压到 2（只读审计），以及 p0h 下的 no-mask A/B 预注册 | 状态：审计完成；A/B 预注册，等 GPU |
| `2026-12-15_c537-text-nomask-100` | （无标题） | — |
| [2026-12-15_centered-cfd-100](experiments/2026-12-15_centered-cfd-100/README.md) | P1b：中心化闭式适配器蒸馏（ccfd，200 步） | 状态：200 步完成、EXIT=0；G0a/G0b 失败，按预注册关闭中心化 CFD 线。 |
| [2026-12-15_closed-form-distill-100](experiments/2026-12-15_closed-form-distill-100/README.md) | CFD：闭式适配器蒸馏 200 步（DEV §2.2.119 (9k)） | 状态：200 步完成，EXIT=0；闭式求解成功（fitted=1、in-sample cos .887），但 G0a post-cos≥.60 与 G0b residual-cos≥.20 均未达到，按预注册关闭“只换闭式适配器”路线，不扫 λ/warmup/refit。 默认关闭。 |
| [2026-12-15_common-mode-notch-audit](experiments/2026-12-15_common-mode-notch-audit/README.md) | 共模分解与均值方向陷波：只读审计 | — |
| [2026-12-15_cone-anchor-complement-300](experiments/2026-12-15_cone-anchor-complement-300/README.md) | 锚正交补锥 300 步：把对齐力与冻结锚隔离 | 状态：已完成（A2/A3 fail，池化级对齐关闭），见 §5 |
| [2026-12-15_cone-guard-300](experiments/2026-12-15_cone-guard-300/README.md) | 锥 + 图像 PR 守卫 300 步 | 状态：待运行（等 ctrl300_prg50 结束、主机空闲） |
| [2026-12-15_dose400-recipe-guard](experiments/2026-12-15_dose400-recipe-guard/README.md) | 400 步剂量：唯一同时改善 identity 与锚的配方能否继续收益 | 状态：已完成 400 步与固定探针：D1 identity 平台，D2/D3 通过；按预注册不再加步，转生成式作用域/数据侧。文本 PR/d 明显下降，需作为额外健康警告。 |
| [2026-12-15_dynamics-gauge-module](experiments/2026-12-15_dynamics-gauge-module/README.md) | G1：ActionConditionedTransition 参考实现与冒烟（DEV §2.2.123） | — |
| [2026-12-15_dynamics-gauge-toy](experiments/2026-12-15_dynamics-gauge-toy/README.md) | 动力学定帧的最小 CPU 验证（DEV §2.2.123） | — |
| [2026-12-15_dynamics-gauge-toy-v10](experiments/2026-12-15_dynamics-gauge-toy-v10/README.md) | 动力学定帧 v10：双参考、二对二僵局与参考漂移（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v11](experiments/2026-12-15_dynamics-gauge-toy-v11/README.md) | 动力学定帧 v11：第三参考、多数投票与共模失效（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v12](experiments/2026-12-15_dynamics-gauge-toy-v12/README.md) | 动力学定帧 v12：参考失效相关性下的多数投票（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v13](experiments/2026-12-15_dynamics-gauge-toy-v13/README.md) | 动力学定帧 v13：共享 attention 主干的 route isolation 与补偿代价（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v14](experiments/2026-12-15_dynamics-gauge-toy-v14/README.md) | 动力学定帧 v14：把可靠性分数接进 attention 门控（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v15](experiments/2026-12-15_dynamics-gauge-toy-v15/README.md) | 动力学定帧 v15：残差 ROC × 门控代价 → 最优阈值（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v16](experiments/2026-12-15_dynamics-gauge-toy-v16/README.md) | 动力学定帧 v16：门控阈值的 held-out 校准（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v17](experiments/2026-12-15_dynamics-gauge-toy-v17/README.md) | 动力学定帧 v17：分布漂移下的门控阈值重校准（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v18](experiments/2026-12-15_dynamics-gauge-toy-v18/README.md) | 动力学定帧 v18：无标签阈值（Otsu / clean 分位数）vs 有监督代价最优（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v19](experiments/2026-12-15_dynamics-gauge-toy-v19/README.md) | 动力学定帧 v19：三模态 partial overlap + 树/森林（DEV §2.2.141 / G2） | — |
| [2026-12-15_dynamics-gauge-toy-v2](experiments/2026-12-15_dynamics-gauge-toy-v2/README.md) | 动力学定帧 v2：三模态、噪声、多步 rollout、非线性 F（DEV §2.2.123） | — |
| [2026-12-15_dynamics-gauge-toy-v20](experiments/2026-12-15_dynamics-gauge-toy-v20/README.md) | 动力学定帧 v20：树深、数据预算与噪声（DEV §2.2.141 / G2 扩展） | — |
| [2026-12-15_dynamics-gauge-toy-v21](experiments/2026-12-15_dynamics-gauge-toy-v21/README.md) | G3/v21：残差可靠性分数 + attention 门控的端到端整合（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v22](experiments/2026-12-15_dynamics-gauge-toy-v22/README.md) | G3/v22：小故障（10°）下端到端门控是否仍然值得？（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v23](experiments/2026-12-15_dynamics-gauge-toy-v23/README.md) | G3/v23：impact-aware 门控——敏感度 × 残差（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v24](experiments/2026-12-15_dynamics-gauge-toy-v24/README.md) | G3/v24：impact 阈值剂量（κ×prior）在 10°/45°/180° 的联合表现（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v25](experiments/2026-12-15_dynamics-gauge-toy-v25/README.md) | G3/v25：深层 attention 的故障泄漏、门控放置与 sensitivity 估计器（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v26](experiments/2026-12-15_dynamics-gauge-toy-v26/README.md) | G3/v26：多头部分掩码泄漏与 3 层隔离地板（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v27](experiments/2026-12-15_dynamics-gauge-toy-v27/README.md) | 门控闭环 v27：失帧塌缩、偏置稳态与每步判据（DEV §2.2.124.3） | — |
| [2026-12-15_dynamics-gauge-toy-v28](experiments/2026-12-15_dynamics-gauge-toy-v28/README.md) | 门控闭环 v28：非等距帧误差、带噪偏置与稳健门控（DEV §2.2.124.3） | — |
| [2026-12-15_dynamics-gauge-toy-v29](experiments/2026-12-15_dynamics-gauge-toy-v29/README.md) | G3/v29：内容故障与帧故障在深层 attention 中的增长（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v3](experiments/2026-12-15_dynamics-gauge-toy-v3/README.md) | 动力学定帧 v3：部分重合只在共享子空间定帧（DEV §2.2.123/§2.2.141） | — |
| [2026-12-15_dynamics-gauge-toy-v30](experiments/2026-12-15_dynamics-gauge-toy-v30/README.md) | G4/v30：参考认证 → 多数决策 → 反馈门控 → 闭环的端到端组合（DEV §2.2.124.2–.3） | — |
| [2026-12-15_dynamics-gauge-toy-v31](experiments/2026-12-15_dynamics-gauge-toy-v31/README.md) | G4/v31：认证多数需要多少校准与多少参考？（DEV §2.2.124.2） | — |
| [2026-12-15_dynamics-gauge-toy-v32](experiments/2026-12-15_dynamics-gauge-toy-v32/README.md) | G4/v32：把校准出的 `f_max` 接进 v30 闭环——相关故障下哪种口径还成立（DEV §2.2.124.2） | — |
| [2026-12-15_dynamics-gauge-toy-v4](experiments/2026-12-15_dynamics-gauge-toy-v4/README.md) | 动力学定帧 v4：故障隔离与共享统计污染（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v5](experiments/2026-12-15_dynamics-gauge-toy-v5/README.md) | 动力学定帧 v5：共享主干是故障传播路径（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v6](experiments/2026-12-15_dynamics-gauge-toy-v6/README.md) | 动力学定帧 v6：用动力学残差做可靠性门控（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v7](experiments/2026-12-15_dynamics-gauge-toy-v7/README.md) | 动力学定帧 v7：观测噪声下的可靠性门控 ROC（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v8](experiments/2026-12-15_dynamics-gauge-toy-v8/README.md) | 动力学定帧 v8：多步/跨模态残差抬升小故障检测（DEV §2.2.124） | — |
| [2026-12-15_dynamics-gauge-toy-v9](experiments/2026-12-15_dynamics-gauge-toy-v9/README.md) | 动力学定帧 v9：共识不能替代可信参考（DEV §2.2.124） | — |
| [2026-12-15_dz-interface-feasibility](experiments/2026-12-15_dz-interface-feasibility/README.md) | Δz 作为语义/动作接口的可行性：PushT 冻结表征只读探针 | 结论：Δz 不是通用 JEPA/视觉编码器天然具备的语义接口。 官方 INTACT 的 H/projector/shared-core 特征均显示显著 Δ 增量；p0h 与冻结 SigLIP 视觉塔没有显著增量。该差异与动作/逆动力学训练塑造一致，但本实验不能作因果归因。 |
| [2026-12-15_e3-frozen-consumer](experiments/2026-12-15_e3-frozen-consumer/README.md) | E3：冻结生成消费者（最小仪器） | 状态：E3 正式 512 行 + E3b 深度对照均完成：主臂 G0 通过、G1 失败；混合源可同时读两侧但很弱；depth 1→2 只提升同源读取，不提升跨模态 image margin。结论：瓶颈是跨模态 token 级接口/内容，不是消费者容量或帧。 见 §6–§8。 |
| [2026-12-15_e4-zb13-text-capacity](experiments/2026-12-15_e4-zb13-text-capacity/README.md) | E4：文本侧容量（SSD §8.13 联合臂）——塔旁路 + 池化侧共享目标 | 状态：两臂均完成（zb_ctrl13 22:24、zb_ssd13 22:48，TRAIN_EXIT=0）；G1 未过、G2 过，按停止规则关闭联合假设。 见 §5。 |
| [2026-12-15_e5-token-source-necessity](experiments/2026-12-15_e5-token-source-necessity/README.md) | E5：token 级源必要性审计 → 条件式 token 监督 | 状态：预注册写定；E5a 先用 C505 已有 32 行做分层描述，再决定是否扩到 128 行/GPU |
| `2026-12-15_focus-support-phase0` | （无标题） | — |
| [2026-12-15_frame-trunk-100](experiments/2026-12-15_frame-trunk-100/README.md) | 帧在共享主干输入端：attention core + 标量 RMSNorm（DEV §2.2.119 (10r)） | 状态：已完成（六臂，全部 EXIT=0）：B（attention-only + scalar_rms）为干净正结果；pre-core 帧判为内部换基并关闭（fit 行标定与随机正交帧对照已完成） |
| [2026-12-15_frozen-readout-metric-toy](experiments/2026-12-15_frozen-readout-metric-toy/README.md) | 冻结共享度量读出：速率谱、度量陷波与子空间限制（2026-12-15） | — |
| [2026-12-15_gauge-buffer-p0](experiments/2026-12-15_gauge-buffer-p0/README.md) | P0：ckpt 级规范缓冲与帧修正读数（只读，零训练） | 状态：完成。工具已落地：dev/common/gauge.py、dev/cross_frame_split_probe.py |
| [2026-12-15_gauge-fixed-readout-audit](experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成。结论：cone_text（原始坐标）的臂间差异主要是规范移动；帧修正后（cone_cca_256） |
| [2026-12-15_image-gauge-ema-guard-300](experiments/2026-12-15_image-gauge-ema-guard-300/README.md) | EMA 谱守卫 300 步：把「窗口样本谱」换成「跨 step EMA 谱」 | 状态：已完成（阴性）：identity .1170、锚 .0581、image PR/d .0130，G1/G2/G3 FAIL，G4/G5/G6 PASS；复核发现 EMA 冷启动未按 W_t 归一化且 r=17 自首步生效，本臂只证伪该未校正变体，是否修正后重跑待决策 |
| [2026-12-16_image-gauge-ema-warmup-300](experiments/2026-12-16_image-gauge-ema-warmup-300/README.md) | EMA 谱守卫 warmup 校正版：W_t/Q_t 归一化 + 时变 n_eff/r（gauge_ema_norm300） | 状态：已预注册并排队（β=.01、r=17、w=50、固定帧，同 v1 只修冷启动）；Lean 权重和命题通过，冒烟 S1–S6 + 24 旧测试通过 |
| [2026-12-15_image-gauge-fix-100](experiments/2026-12-15_image-gauge-fix-100/README.md) | 图像侧规范固定（gauge fix）300 步：把 Z 的坐标换到文本帧 | 状态：300 步臂已完成（G1 大幅 PASS、锚 G2 点估计 PASS、G3/G4 部分 FAIL），见 §5；跟踪臂待跑 |
| [2026-12-15_image-gauge-guard-300](experiments/2026-12-15_image-gauge-guard-300/README.md) | 固定帧 + binding population 守卫 300 步 | 状态：已排队（跟踪臂 T1–T5 全 FAIL ⇒ 按决定规则回退固定帧） |
| [2026-12-15_image-gauge-refctrl-100](experiments/2026-12-15_image-gauge-refctrl-100/README.md) | 图像侧 gauge 帧的双基线分解（只读，无训练） | — |
| [2026-12-15_image-gauge-track-300](experiments/2026-12-15_image-gauge-track-300/README.md) | 图像侧规范固定 + 帧跟踪 300 步：把「一次性换基」变成「稳定坐标」 | 状态：排队等主机（gauge_track300；固定帧臂已完成，见上游） |
| [2026-12-15_mean-gradient-projection](experiments/2026-12-15_mean-gradient-projection/README.md) | 损失项 / 梯度的均值方向投影：插桩与首轮 smoke | — |
| [2026-12-15_multi-positive-word-head-100](experiments/2026-12-15_multi-positive-word-head-100/README.md) | 多正例词头（mp）实验 + 语义对齐线状态导读 | 状态：mp 臂已跑完（阴性）；§3.3 追加规范修正审计（raw 增益是 gauge，主读数切换为 cone_cca_k）。 |
| [2026-12-15_recipe-pr-guard-300](experiments/2026-12-15_recipe-pr-guard-300/README.md) | 配方级图像 PR 守卫 300 步：配方增益是否依赖秩收缩 | 状态：运行中（ctrl300_prg20 于 05:26:23 启动；ctrl300_prg50 排队） |
| [2026-12-15_rmm-geometry-audit](experiments/2026-12-15_rmm-geometry-audit/README.md) | RMM / 数据支撑几何对 JEPA 的可迁移性审计 | — |
| [2026-12-15_sam-region-p0](experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 |
| [2026-12-15_sc0-recipe-baseline-cone-300](experiments/2026-12-15_sc0-recipe-baseline-cone-300/README.md) | SC0 预注册配方基线 + 锥 300 步 | 状态：待运行（等 PR 守卫链结束、主机空闲） |
| [2026-12-15_supply-cca-semantic-reaudit](experiments/2026-12-15_supply-cca-semantic-reaudit/README.md) | 2026-12-15 supply/CCA 语义只读复核 | — |
| [2026-12-15_teacher-shared-distill](experiments/2026-12-15_teacher-shared-distill/README.md) | 教师共享子空间的非对称蒸馏（SSD）：Gate 0 + 预注册 | 状态：首个有效 treatment ssd_fixed200d1 已完成并裁决为“平”：G0 边际通过，但 text→s_i cos Δ=−.0099（噪声地板 .017 内）、直接 Z 检索无稳定改善，文本 PR 健康通过；按预注册关闭本实现，不追加 seed43。 此前两次 ssd 启动分别因 INVALID_MISSING_SSD_ARGV 与… |
| [2026-12-15_three-view-frame-audit](experiments/2026-12-15_three-view-frame-audit/README.md) | 三视图定帧审计：图像–caption 配对边的噪声与可支撑子空间 | — |
| `2026-12-15_weste5090-drain` | （无标题） | — |
| [2026-12-15_wpa-guard-300](experiments/2026-12-15_wpa-guard-300/README.md) | WPA + 图像 PR 守卫 300 步：留出词检验 | 状态：待运行（排在 cone+guard 之后） |
| [2026-12-15_zid-frame-audit](experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成。三条结论： |
| [2026-12-15_zreadout-identity](experiments/2026-12-15_zreadout-identity/README.md) | zid200：让判别项看见评测 Z（§2.2.137；G1 弱正向，G2 不完整，未确认机制） | — |

### 2026-12-14（132）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| `2026-12-14_a800-drain` | （无标题） | — |
| [2026-12-14_c313-cec-gate0ppp](experiments/2026-12-14_c313-cec-gate0ppp/README.md) | C313 CEC Gate 0‴：公共模态只占三分之一，中心化残差仍未过 | 裁决：Gate 0‴ 未通过。top-8 公共方向只占标准化中心化源方差的 33–35%，低于 0.5 的前提；中心化线性残差的 Δ 两窗 CI 均跨 0，且 w1 点估计还略低于原始对照（0.048 vs 0.065）。Gate 1 未启动。 |
| [2026-12-14_c314-source-specific-info](experiments/2026-12-14_c314-source-specific-info/README.md) | C314 源 Z 可分特异信息审计 | — |
| [2026-12-14_c315-source-info-nonlinear](experiments/2026-12-14_c315-source-info-nonlinear/README.md) | C315 源 Z 的非线性 / 注意力探针 | — |
| [2026-12-14_c316-tsmr-gate0pppp](experiments/2026-12-14_c316-tsmr-gate0pppp/README.md) | C316 TSMR Gate 0⁗：词级信号稳定，全局匹配仍接近机会 | — |
| [2026-12-14_c317-class-balanced-frozen-anchor](experiments/2026-12-14_c317-class-balanced-frozen-anchor/README.md) | C317 有界类平衡冻结锚：200 步阴性——漂移不是类先验，而是类均值 logit 偏置 | — |
| [2026-12-14_c319-reference-logit-anchoring](experiments/2026-12-14_c319-reference-logit-anchoring/README.md) | C319 参考类均值 logit 锚定：200 步阴性——训练期偏置没有阻止 class-mean 漂移 | — |
| [2026-12-14_c321-multiword-frozen-anchor](experiments/2026-12-14_c321-multiword-frozen-anchor/README.md) | C321 Caption 多词监督冻结锚：100 步阴性——覆盖变宽但首词精度减半，any-correct 增益不显著 | — |
| [2026-12-14_c322-instance-residual-audit](experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的 instance 通道 | — |
| [2026-12-14_c323-residual-queue-infonce](experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance 检索未升，词级对齐保持 | — |
| [2026-12-14_c324-residual-vicreg](experiments/2026-12-14_c324-residual-vicreg/README.md) | C324 残差 VICReg：100 步阴性——反塌缩完全恢复、词级完全保持，但 instance 检索零变化 | — |
| [2026-12-14_c325-source-specificity-diagnostic](experiments/2026-12-14_c325-source-specificity-diagnostic/README.md) | C325 G0 只读诊断：跨模态 decoder 对源几乎不变——瓶颈在 reader 的源汇聚，不在 decoder 容量 | — |
| [2026-12-14_c325-source-swap-margin](experiments/2026-12-14_c325-source-swap-margin/README.md) | C325 源交换重建 margin（qres=0）100 步双臂：阴性；qres=0 让 attention 消息反而有害，margin 进一步把图像 token 实例方差压低 66% | — |
| [2026-12-14_c326-local-context-cloze-phase0](experiments/2026-12-14_c326-local-context-cloze-phase0/README.md) | C326 local-context cloze Phase 0：用固定局部 query 把上下文捷径变成构造性 1/K | 裁决：G1a 失败，且失败方式是 source 敏感度下降而非停滞；按预注册“100 步失败 + 结构信号”停止本任务族在当前 lr/全模型配方下的 400 步延长，不扫 lr/权重/K。边界：单 seed、100 步、一个 lr、全模型训练；不能据此否定该任务在更高 lr、更长预算、或“只训 reader/冻结读出”配方下的可学性（C316 正在测后者）。 |
| [2026-12-14_c327-local-context-cloze-g1](experiments/2026-12-14_c327-local-context-cloze-g1/README.md) | C327 local-context cloze G1：100/400 步双失败，source 对候选排序零影响 | — |
| [2026-12-14_c328-fixed-vocab-cloze-phase0](experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/README.md) | C328 固定词表 + 常数 query：把 source 变成样本间唯一变量 | 裁决：Phase 0 GO。 覆盖、构造、教师、切分四门均过；进入 G1 100 步。 |
| [2026-12-14_c329-balanced-frozen-anchor](experiments/2026-12-14_c329-balanced-frozen-anchor/README.md) | C329 冻结文本锚 + 平衡候选：100 步阴性——任务未学会，但平衡候选保住了 token 谱 | — |
| [2026-12-14_c330-token-cloze-encoder](experiments/2026-12-14_c330-token-cloze-encoder/README.md) | C330 token-level per-position selector：绕开 reader 的 pooled source | 裁决：G1a（after own ≥ max(0.25, initial+5pp)=20.07%）失败；G1b（own−shuffled ≥5pp）失败（+3.11pp，虽 CI 排除 0）；G2 健康通过。100 步图像路径 + P 的联合训练把冻结 token 读出从 15.07% 退化到 12.26%；best val 出现在 step 1，之后… |
| [2026-12-14_c331-ema-logit-bias](experiments/2026-12-14_c331-ema-logit-bias/README.md) | C331 跨 step EMA 类均值 logit 偏置：100 步——去偏消除类吞并，但 C315 的 17.3% 主要是类先验 | — |
| [2026-12-14_c332-source-direct-access](experiments/2026-12-14_c332-source-direct-access/README.md) | C332 源 token 直连 decoder：100 步后 own CE −0.74 nat，但 own−donor 仍为 0——接口不再是借口 | 判定：G1 失败（要求 CI 下界 >0 且点估计 ≥.05）。 |
| [2026-12-14_c333-combined-cloze-readout](experiments/2026-12-14_c333-combined-cloze-readout/README.md) | C333 reader + token 组合读出：只读判断两条接口是否互补 | 裁决：主门失败。 token 头与 reader 的候选信息不互补；在冻结 p0h 上把 token logits 加到 reader logits 会破坏 reader 的排序。按预注册停止“把候选 CE 直接加到图像路径”的路线；不再训练 token head 或扫 λ。 |
| [2026-12-14_c334-token-readout-transfer](experiments/2026-12-14_c334-token-readout-transfer/README.md) | C334 跨词表 token 读出迁移：P 是共享映射还是 object 专用探针？ | — |
| [2026-12-14_c335-data-scaling-token-readout](experiments/2026-12-14_c335-data-scaling-token-readout/README.md) | C335 数据放大：44 词 / 1936 条随机候选任务，检验 train-fit→test 转化 | 裁决：G0c/G1/G2/G3 全过（G2 用无偏 test）。这是目前最强的 B=1 词级 source 读出：44 词、K=16、无偏 test 57.7%、CE 低于 ln K 地板、PR/d 不降。 |
| [2026-12-14_c336-token-readout-multigroup](experiments/2026-12-14_c336-token-readout-multigroup/README.md) | C336 多词表共享 token 读出：单一 P 可覆盖 object/vehicle/animal | — |
| [2026-12-14_c337-cloze-direct-access](experiments/2026-12-14_c337-cloze-direct-access/README.md) | C337 source-necessary cloze + 源 token 直连 decoder：100 步仍塌到常数解——接口与任务都不是瓶颈 | 结论：即使把源 token 直接放进 decoder、且任务在数学上只有"用源"才能低于 ln16，100 步后模型仍收敛到常数类解，并且和 pooled 路径一样主动压低 source 影响。信息不在瓶颈（C328 的线性读出 P 在同样 token 上 val 55.6%），优化器也不在"没给足先验排除"（C328 已把 source-indepe… |
| [2026-12-14_c338-periodic-proj-refit](experiments/2026-12-14_c338-periodic-proj-refit/README.md) | C338 周期重拟合 P：交替最小化能否把 encoder 漂移转成无偏 test 提升 | 裁决：“训练提升 held-out 词级对齐”目前是 suggestive，不是 proven；而“稳定读出 + PR/d 不降 + CE 低于 ln K 地板”仍然成立（test 61.6–62.5% vs chance 6.25%）。【§3.13 进一步撤回增益表述：joint (token, P) 重拟合产物。】 |
| [2026-12-14_c339-mop-token-readout](experiments/2026-12-14_c339-mop-token-readout/README.md) | C339 MoP vs 单共享 P：混合组候选上的分组投影记忆 | 结论：图像 token 有组内词身份，但 P 是组特定线性轴；在混合组候选上按候选组选 P_g 是一个直接的记忆机制。 |
| [2026-12-14_c340-semantic-ceiling-audit](experiments/2026-12-14_c340-semantic-ceiling-audit/README.md) | C340 语义对齐到底缺什么：微平均＝先验加权，恒等坐标零迁移、无标签映射后 9× 机会 | — |
| [2026-12-14_c341-whitened-cross-spectrum](experiments/2026-12-14_c341-whitened-cross-spectrum/README.md) | C341 白化跨模态谱目标：机制级 toy 阴性，**缓跑**（不占主机时段） | 状态：implemented（opt-in、默认关闭、11 项单测、CPU 冒烟通过）→ deferred_mechanism_negative |
| [2026-12-14_c342-pfit138-rerun](experiments/2026-12-14_c342-pfit138-rerun/README.md) | 为什么周期性重拟合没有持续收益（pfit138 / refit 100 步复跑分析） | — |
| [2026-12-14_c342-vocab-scaling-token](experiments/2026-12-14_c342-vocab-scaling-token/README.md) | C342 — 138 词 token 读出的词表放大检验 | 状态：P 拟合 + 100 步周期 refit 完成（2026-12-14）。 |
| [2026-12-14_c343-readout-distill](experiments/2026-12-14_c343-readout-distill/README.md) | C343 读出教师蒸馏：own CE 首次跌破 ln16（2.69–2.72），但 token 秩塌到 0.5% | 结论：信息与线性读出都在，缺的是每样本的稠密信号——均匀点附近与标签无关的 logit 波动会增 CE，所以 CE 的最速下降是压低源波动（0.18 量级），而不是去找那 0.18 里与标签相关的方向。 |
| [2026-12-14_c344-source-word-readout](experiments/2026-12-14_c344-source-word-readout/README.md) | C344 源词读出加性 logits 路径：已实现、默认关闭、CPU 冒烟通过，预检待主机 | 状态：implemented_default_off；预检已执行（CPU fp32），G1 失败 → 100 步 A/B 不启动（见 §5）。不扫 λ、不延长；下一杠杆是显式 own-vs-shuffled 对比或退回候选集读出（需新数学+Lean）。 |
| [2026-12-14_c346-stream-refit-anchor](experiments/2026-12-14_c346-stream-refit-anchor/README.md) | C346 训练流重拟合锚：教师升级有效但不足——100 步 G1/G1b/G2 全未过 | — |
| [2026-12-14_c347-token-variance-floor](experiments/2026-12-14_c347-token-variance-floor/README.md) | C347 token 方差下界：软下界减速但不阻止秩塌缩，且压掉源信号（100 步已跑） | 状态：已跑（nma1a800，exit 0）；G1a/b/c 全失败；结论见 §2.1 |
| [2026-12-14_c348-frozen-source-rehearsal](experiments/2026-12-14_c348-frozen-source-rehearsal/README.md) | C348 冻结源 32 样本重复 SFT：解码器能读冻结源（CE gap +0.77 nat），但教师尺度混杂了容量门（已跑） | 状态：已跑（nma1a800，exit 0）；C2/C3 过、C1 失败（教师过自信）；结论见 §2.1 |
| [2026-12-14_c349-token-fifo-covariance](experiments/2026-12-14_c349-token-fifo-covariance/README.md) | C349 跨图 token FIFO + 非对角相关惩罚：把软反塌缩升级为秩证书（条件性预注册，未跑） | — |
| [2026-12-14_c350-frozen-source-full](experiments/2026-12-14_c350-frozen-source-full/README.md) | C350 冻结源全训练读出：校准蒸馏 + 冻结源首次同时给出 val CE<ln16、+0.56 nat 与满秩（已跑） | 状态：四条 100 步臂已跑（nma1a800，exit 0）；decoder scope 的 distill 臂 G1a 差 5.8pp、G1d/G1c 过；结论见 §2.1 |
| [2026-12-14_c350-query-conditioned-readout](experiments/2026-12-14_c350-query-conditioned-readout/README.md) | C350 查询条件化 token 读出：位置无关读出的词袋下限已被证明，下一步只能逐位置（预注册，未实现） | 裁决：G0 失败 → GPU 臂不启动，不扫 Q/λ/K、不延长。 |
| [2026-12-14_c351-readout-bank](experiments/2026-12-14_c351-readout-bank/README.md) | C351 配对记忆读出头：机制成立、几何零代价，但 100 步在线 FIFO 因覆盖与陈旧未过门 | — |
| [2026-12-14_c352-centered-token-readout](experiments/2026-12-14_c352-centered-token-readout/README.md) | C352 token 读出分解 + 源通道分解：准确率活在每图 bag 码，逐 token 项可拟合但源盲，decoder 换图只值 0.001 nat | 状态：preflight_completed_cpu；无训练、无 GPU 臂、无默认变更。主结果已写入 DEV §2.2.102 与章节索引；C346 报告追加"§8 后续更正"指向本节。 |
| [2026-12-14_c352-frozen-distill-200](experiments/2026-12-14_c352-frozen-distill-200/README.md) | C352 冻结源 + 校准蒸馏的 200 步增量：val own .151、gap +8.9pp、CI 排除 0（已跑） | 状态：已跑（nma1a800，exit 0）；G1a 差 1.1pp、G1d/G1c 过；结论见 §2.1 |
| [2026-12-14_c353-frozen-distill-300](experiments/2026-12-14_c353-frozen-distill-300/README.md) | C353 冻结源 + 校准蒸馏 300 步：首次通过选择门（val own .219，gap +14.1pp，CI 排除 0） | 状态：已跑（nma1a800，exit 0）；G1a/G1c/G1d 过，G1b 差 .008（fit top1 .242） |
| [2026-12-14_c354-orthogonal-bridge](experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — |
| [2026-12-14_c355-frozen-distill-400-seed7](experiments/2026-12-14_c355-frozen-distill-400-seed7/README.md) | C355 步数/种子稳健性：400 步 seed42 过门，300 步 seed7 只到 +8.3pp（已跑） | 状态：两臂已跑（nma1a800，exit 0）；A（400@42）G1a/G1b 过；B（300@7）G1a 差 1.7pp |
| `2026-12-14_c356-frozen-distill-multi-seed` | （无标题） | — |
| [2026-12-14_c356-frozen-distill-seeds](experiments/2026-12-14_c356-frozen-distill-seeds/README.md) | C356 400 步操作点的 seed 分布：seed7/13 均过选择门（3/3 seeds，已跑） | 状态：两臂已跑（nma1a800，exit 0）；两臂均过 G1a；G1b 只有 seed7 贴线过（.250） |
| [2026-12-14_c357-frozen-distill-35word](experiments/2026-12-14_c357-frozen-distill-35word/README.md) | C357 35 词固定物体词表：教师 .656，但学生只到 .115/+5.2pp（未过门；已跑） | 状态：已跑（nma1a800，exit 0）；G1a 差 4.8pp；教师强而学生欠拟合 |
| [2026-12-14_c358-intercept-only](experiments/2026-12-14_c358-intercept-only/README.md) | C358 只做截距（中心化）的消融臂：把 C354 的"截距 vs 旋转"分开 | 裁决：截距修正单独就能让零样本读出（centered 口径）从 ~0.5–0.7× 抬到 4.7–6.4×，且保住拟合读出（0.92×）；唯一未过的是几何（PR/d 0.59×）。按预注册的预期，这指向"有效梯度被放大 3.5×"的权重匹配复跑，而不是判机制塌缩。 |
| [2026-12-14_c359-frozen-35word-800](experiments/2026-12-14_c359-frozen-35word-800/README.md) | C359 35 词 @800 步：词表放大的短板是步数，val .240/+17.2pp 过门（已跑） | 状态：已跑（westb4090，exit 0）；G1a/G1b/G1c/G1d 全过 |
| [2026-12-14_c359-weight-matched](experiments/2026-12-14_c359-weight-matched/README.md) | C359（slug `c359-weight-matched`）权重份额复跑：把 shared_concept 的相对梯度份额折回 1/3（已跑 100 步，EXIT=0） | — |
| [2026-12-14_c360-soft-anchor-frontend](experiments/2026-12-14_c360-soft-anchor-frontend/README.md) | C360 软 token 锚 + 图像前端投影解冻：25 步内秩塌缩，软锚不能保几何（已跑，阴性） | 状态：三条臂已跑（westb4090，exit 0）；两臂 G1/G2 全失败；结论见 §2.1 |
| [2026-12-14_c361-bridge-memory-staleness](experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R 只有 2.52× | — |
| [2026-12-14_c362-anticollapse-attribution](experiments/2026-12-14_c362-anticollapse-attribution/README.md) | C362 反塌缩归因（自我更正）：PR/d 下跌是"尾部先塌"（尾 0.27× vs 头 0.65×），重建/预测/信息量都没付代价——PR/d 不是合适的反塌缩闸门 | — |
| [2026-12-14_c363-spectral-floor](experiments/2026-12-14_c363-spectral-floor/README.md) | C363 谱带地板：用构造性 PR 下界换语义读出的几何安全（已实现 + 单测，预注册未跑） | 状态：两臂已跑（nma1a800，exit 0）；G2 构造性过、G1 点估计过但配对非劣界不过、G3 失败（.76×） ⇒ 按停止规则否决 token 地板 |
| [2026-12-14_c364-class-gram](experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | 最终裁决：C364 作为“类均值 Gram 能提升二阶语义对齐”的证据为阴性/不可分辨；它没有损伤一阶与容量，但也没有达到 G3。可保留的结论仅是：损失下降、覆盖率上升、总 RSA 与基座不可分辨、谱段变化很小且集中在头部共享成分、探索性 AP 无提升。下一步应换用逐 token、逐词、样本量更大的集合级监督（已由并行工作推进的 C377/C378）或… |
| [2026-12-14_c364-pooled-band](experiments/2026-12-14_c364-pooled-band/README.md) | C364 池化谱带：PR 目标达成（.040→.078），但池化读出崩溃（5.61×→2.56×）——谱带族否决 | 状态：已跑（westb4090，exit 0）；G2 PASS、G1/G3 FAIL；按预注册停止规则放弃谱带族 |
| [2026-12-14_c364-westc-env-smoke](experiments/2026-12-14_c364-westc-env-smoke/README.md) | C364 — westc4090 新实例环境验证 + 0.3b 短程冒烟 | — |
| [2026-12-14_c364b-centered-source-captioning](experiments/2026-12-14_c364b-centered-source-captioning/README.md) | C364b 去 bag 的源视图训练臂：opt-in 已实现、默认关闭、未启动（D6 给出去 bag 后"均匀注意力=零消息"的结构性理由） | 状态：implemented_default_off；已执行 100 步 off/centered 双臂 —— G1/G2 双失败（空解吸收），stopped，不扫视图/步数。 |
| [2026-12-14_c365-weight-share-200](experiments/2026-12-14_c365-weight-share-200/README.md) | C365 权重份额 0.03 的 200 步延伸：稳定性与读数是否继续上升（已跑：200 步 + 同抽样 100 步对照） | 裁决：200 步优于 100 步（一阶 +32%、几何更好、容量不降），按步数纪律可进入 300 步；C364（class-gram）的 G3 阈值仍未被显著越过（RSA 1.40× 但 CI 跨 0）。 |
| [2026-12-14_c366-concept-set-readout](experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差**不改善**读出（CPU 阴性；GPU 臂被占用阻塞） | — |
| [2026-12-14_c366-weight-share-300](experiments/2026-12-14_c366-weight-share-300/README.md) | C366 权重份额 0.03 的 300 步延伸：一阶继续上升、几何完全恢复（已跑，EXIT=0） | 裁决：300 步全面优于 100/200 步（一阶 +49%、几何无代价、容量上升、步时不升）⇒ 按步数纪律可进入 400 步；同时说明 C363 的谱地板干预在本配方下没有必要（几何已自愈），应把资源押在二阶（C364）而非谱约束。 |
| [2026-12-14_c367-weight-share-400](experiments/2026-12-14_c367-weight-share-400/README.md) | C367 权重份额 0.03 的 400 步延伸：一阶在 300 步见顶（400 步回落），几何继续变好（已跑，EXIT=0） | — |
| [2026-12-14_c370-hard-anchor-frontend](experiments/2026-12-14_c370-hard-anchor-frontend/README.md) | C370 硬 token 锚 + 图像前端投影解冻：几何保住了，但图像侧几乎不动（已跑） | 状态：已跑（westb4090，exit 0）；按预注册 G1/G2/G3 过；~~关键发现是 anchor 只用了 ε 的 0.6%~~（该解释已被 C376 更正：实际用满 ε） |
| [2026-12-14_c371-projector-only-hard-anchor](experiments/2026-12-14_c371-projector-only-hard-anchor/README.md) | C371 只训图像投影 + 硬锚：读出任务几乎不给图像侧梯度（已跑） | 状态：已跑（westb4090，exit 0）；G1/G2 按门过，但投影没有真正学习（anchor 与 Δown 几乎不变） |
| [2026-12-14_c372-recon-image-side](experiments/2026-12-14_c372-recon-image-side/README.md) | C372 稠密像素重建 + 硬锚：梯度变强但被 image_decoder 吸收（已跑） | 状态：已跑（nma1a800，exit 0）；G3/G4 过，G1/G2 失败——重建梯度被 image_decoder 吸收 |
| [2026-12-14_c373-recon-projector-only](experiments/2026-12-14_c373-recon-projector-only/README.md) | C373 重建 + 全解码器冻结 + 只训投影：冻结解码器后梯度也消失（已跑，阴性） | 状态：已跑（westb4090，exit 0）；G3/G4 过，G1/G2 失败 |
| [2026-12-14_c374-fixed-readout-features](experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放）；梯度通路阳性、几何阴性（臂 B PR 塌到 .0074） |
| [2026-12-14_c375-centered-feature](experiments/2026-12-14_c375-centered-feature/README.md) | C375 去中心特征蒸馏：消除秩 1 捷径（待跑） | 状态：已跑（westb4090，exit 0，租约 L0081 已释放）；去中心没有阻止塌缩：PR .0061、teacher .151，但 val +3.1pp |
| [2026-12-14_c376-calibrated-feature-weight](experiments/2026-12-14_c376-calibrated-feature-weight/README.md) | C376 标定权重的去中心特征蒸馏：weight=200（待跑） | 状态：已跑（westb4090，exit 0，租约 L0085 已释放）；稠密项把 PR 从 .1332 抬到 .1530、feat 优化 67.7%，但冻结 reader 的准确率崩到 .1615 |
| [2026-12-14_c376-hard-anchor-unit-audit](experiments/2026-12-14_c376-hard-anchor-unit-audit/README.md) | C376 审计：C370–C373 把硬锚 ε **用满了**，“投影几乎没动/只用 0.6%”是单位误读 | — |
| [2026-12-14_c377-geometry-plus-cotrained-reader](experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | C377 稠密几何骨架 + 任务项对 Z 阻断梯度（已完成，准确率门未过） | 状态：主臂与去蒸馏副臂均完成；G_rank/G_feat/G_health 过，G_accuracy 失败。 C378 语义池化臂因远程链的 python3 缺失未启动有效实验（详见 C378 报告），与本报告的 C377 结果分开。 |
| [2026-12-14_c377-token-set-class-ce](experiments/2026-12-14_c377-token-set-class-ce/README.md) | C377 token-LSE 词类 CE：相对 pooled 无显著增量；语义目标相对 control 有强正效应 | 状态：100 步四臂完成；主假设 B>A 未通过，停止该 token-vs-pooled 路线的权重/温度/步数扫描 |
| [2026-12-14_c378-semantic-pooled-plus-structure](experiments/2026-12-14_c378-semantic-pooled-plus-structure/README.md) | C378 语义池化 + 去中心结构：让"语义"和"秩"各由一个目标承担（已预注册，随 C377 同窗口自动跑） | 状态：两次同 seed 正式执行完成；G_rank/G_feat/G_pool/G_health 过，G_accuracy 均失败，不转默认。 λ=170.148（本任务独占重跑）与 170.14（另一执行方的独立运行）分别得到 own=.1823/.1719、PR=.1181/.1148。自动链的空 λ/0 权重运行只是 C376 复现，不计作本机制结果。 |
| [2026-12-14_c378-set-mil](experiments/2026-12-14_c378-set-mil/README.md) | C378 集合值文本锚 MIL：每图 token 去均值 vs 原始余弦 vs pooled CE | 状态：已完成（阴性，不采纳）。四臂 2026-12-14 11:43–12:19 在 westb4090 顺序跑完（control 11:52、pooled 12:01、raw_mil 12:10、centered_mil 12:19，全部 EXIT=0）；固定 eval 特征与 token 集合分数已导出，G1/G2/G3 失败、G5 成立。west… |
| [2026-12-14_c379-alternating-geometry-semantics](experiments/2026-12-14_c379-alternating-geometry-semantics/README.md) | C379 几何/语义交替冻结：G 相位推秩、S 相位重建读数（待跑） | 状态：驱动与预注册就绪；不抢在 C377 之前跑 |
| [2026-12-14_c379-shape-certificate](experiments/2026-12-14_c379-shape-certificate/README.md) | C379 词宽度证书（预注册 + opt-in 实现）：用逐词 κ 上限约束对齐形状，未训练 | 状态：Lean 已过 + opt-in 实现 + CPU 冒烟通过；无训练、无默认变更 |
| [2026-12-14_c380-semantic-to-decoder-transfer](experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md) | C380 词级语义到 decoder/instance 的迁移：词 AP 复现，源身份仍为零（100 步） | 状态：100 步 control/pooled 完成，word/source/ridge 探针完成；G1 失败，G2/G3 不足以支持迁移，停止延长与扫参 |
| [2026-12-14_c381-pooled-dose-response](experiments/2026-12-14_c381-pooled-dose-response/README.md) | C381 pooled 文本锚 CE 的步数剂量响应（预注册，已完成） | 状态：已完成（G1/G2/G5 过；G3 的 maxshare 子门失败，但集中类是语义正确的 dog 11/13；G4 训练健康与 pooled 谱过，固定 eval token-PR 因 ckpt 已删缺失）。 三个 run 于 14:11/14:28/14:54 全部 EXIT=0；AP 剂量单调上升，control 两臂始终在 null。 |
| [2026-12-14_c382-t2i-source-sensitivity](experiments/2026-12-14_c382-t2i-source-sensitivity/README.md) | C382 T→I 图像重建的文本源敏感性：p0h 几乎为零（只读） | 状态：p0h 初始化基线完成；不启动训练 |
| [2026-12-14_c383-source-z-optimization-probe](experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | C383 source-Z 优化 oracle：能降低 CE，但不形成稳定身份间隔（p0h，8 行） | — |
| [2026-12-14_c384-multicaption-set-oracle](experiments/2026-12-14_c384-multicaption-set-oracle/README.md) | C384 同图多 caption 集合 oracle：不优于随机异图参考，未产生配对特异收益 | 状态：完成；不进入训练，不把多参考 CE 作为对齐机制 |
| [2026-12-14_c385-discriminative-target-z-oracle](experiments/2026-12-14_c385-discriminative-target-z-oracle/README.md) | C385 内容/稀有词目标能否提高 top-down 特异性：梯度共享下降，donor gap 仍近零 | 状态：完成；不进入编码器训练，不把 rare CE 当对齐目标 |
| [2026-12-14_c386-word-width-300](experiments/2026-12-14_c386-word-width-300/README.md) | C386 逐词角宽度 300 步剂量审计：w=0.10 收窄确认，w=0.03 不确定 | 状态：完成；B300 过 G1，A300 为 G3（CI 不含 0 但效应量低于 +0.02）；§6 事后控制显示该收窄与全局谱变化不可分离 |
| [2026-12-14_c387-pooled-seed43-300](experiments/2026-12-14_c387-pooled-seed43-300/README.md) | C387 第二 seed 复现：pooled 文本锚 CE 的 300 步 AP 增益（seed43） | 状态：已完成（接口效应复现；R1/R2/R3/R5 通过，R4 仅部分通过）：pooled@300 seed43 centered AP .0889（lift 2.44×，balanced .0896，OOF top1 macro .0742/maxshare .080/coverage .214），control43 .0379（1.02×），see… |
| [2026-12-14_c388-bilateral-concept-anchor](experiments/2026-12-14_c388-bilateral-concept-anchor/README.md) | C388 双侧词锚假设：训练前发现 text_weight 是无效梯度开关，未开跑 | 状态：BLOCKED_BEFORE_TRAINING / 无 GPU 占用、无新 checkpoint |
| [2026-12-14_c389-geometry-pool17-paired400](experiments/2026-12-14_c389-geometry-pool17-paired400/README.md) | C389 geometry-only vs pool17：保存 ckpt 的 400 步配对语义迁移复验（待独占主机） | 状态：已预注册并完成启动前准备；未启动、无 C389 ckpt。C391 完成后允许在独占 idle 的 westc4090 或 westb4090 执行；原 f5ef0e18 driver 已从 westb 找回，和 C391 版 8bb135f4 的差异仅为 cross-mean 目标/诊断，而 C389 两臂均设 cross_mean_weigh… |
| [2026-12-14_c390-lexicon-coverage-transfer](experiments/2026-12-14_c390-lexicon-coverage-transfer/README.md) | C390 扩大词覆盖能否解决语义迁移：双侧各自可读，文本词方向仍不迁移到图像（只读） | 状态：完成；不支持仅靠扩大词表/增加词类覆盖建立共享语义轴 |
| [2026-12-14_c391-caption-crossmean-guard](experiments/2026-12-14_c391-caption-crossmean-guard/README.md) | C391 完整 caption 跨模态均值 + 防塌缩守卫（400 步完成；检索/任务门失败） | 状态：400 步 EXIT=0、ckpt/argv 已验证；主假设未通过：X_loss 固定 val 勉强过线，但 X_retrieval 与 G_accuracy 失败，均值/秩/结构/健康门通过。正式 ckpt SHA256 9088bbbc20b8d6c9cab750ee14bfb2eef705cfe76f3bedb7aff147986a39b3… |
| [2026-12-14_c392-calibrated-concept-anchor](experiments/2026-12-14_c392-calibrated-concept-anchor/README.md) | C392 校准复合概念锚：V0 自读提升，但原锚迁移显著失败（SELF_READOUT_ONLY） | 裁决：SELF_READOUT_ONLY，停止该锚线，不延长、不扫 λ/权重。 G1 有效、G3 的 V0 自读与 G4 健康通过；G2 原锚迁移失败，独立图像容量未退化。OOF top-1 与先验语义守卫也明显弱于 C381 pooled100。G5 不声称 instance、decoder、generation 或全 Z 对齐。 |
| [2026-12-14_c393-bilateral-anchor-ce-300](experiments/2026-12-14_c393-bilateral-anchor-ce-300/README.md) | C393 对称双侧锚 CE：让文本 CE 也塑形文本塔（预注册，等待主机） | 状态：300 步完成（seed43，EXIT=0）；P1 共享帧失败，P2/P3 通过，P4 按训练窗口径通过（固定 eval token PR 未取得），P5 共享子空间失败；不转默认、不延长。 正式 ckpt SHA d3c8245c82d02e16af930743f44f73d25a8cf1dcdb3048ce3650f642238507d8，导… |
| [2026-12-14_c394-memory-bank-relational](experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — |
| `2026-12-14_c395-paired-ref-mean` | （无标题） | — |
| [2026-12-14_c396-paired-ref-mean](experiments/2026-12-14_c396-paired-ref-mean/README.md) | C396 固定参考的配对 caption 均值：让“只拟合共模”不再是最优（400 步完成；优化与准确率门失败） | 状态：有效 400 步已完成（2026-12-14 13:13Z，EXIT=0，protocol_ok=True）；P_loss/P_retrieval/G_accuracy 失败，P_mean_health/G_rank/G_feat/G_health 通过。 此前 /root/autodl-tmp/zx_c396 的旧产物为 paired_ref_… |
| [2026-12-14_c397-reader-extra-slots](experiments/2026-12-14_c397-reader-extra-slots/README.md) | C397 reader 带宽/接口：top-k、extra slots 与 slot 专用输出投影预检均为阴性 | 结论：固定锐化只改变支撑，不提高有效秩，且降低 RSA。消息/查询比 .855，说明不是消息太小；是 query-key 分数在初始化时近均匀、选不出实例 token。top-k 不可微、只让被选 token 收梯度，不能作为已验证修复。 |
| [2026-12-14_c398-variance-guarded-relational](experiments/2026-12-14_c398-variance-guarded-relational/README.md) | C398 带方差守卫的二阶目标：z-scored distance correlation 预注册 | — |
| [2026-12-14_c399-frozen-feat-t2i](experiments/2026-12-14_c399-frozen-feat-t2i/README.md) | C399 冻结语义场的文本→图像特征生成（臂 A） | 状态：A/B 双臂 100 步完成：均无源使用；own 文本 Z 塌缩（PR .0377→.0044），donor 保 PR 但同样无源（对照）；task-only 被否证 |
| [2026-12-14_c400-instance-collapse-attribution](experiments/2026-12-14_c400-instance-collapse-attribution/README.md) | C400 实例身份塌缩归因：关掉哪一项主损失能保住 init 的实例方向 | 状态：100 步五臂 + 300 步 no_cross 已完成；control300 需同导出协议重跑（C387 缺同 ckpt fit4096） |
| [2026-12-14_c401-two-sided-geometry](experiments/2026-12-14_c401-two-sided-geometry/README.md) | C401 双侧冻结教师几何：token + pooled 等距蒸馏 | 状态：有效 100 步完成（A8 no-mask pooled 修正）：G1/G3/G5 通过，G4 失败；G2 的文本 PR 使用未排除 pad 的旧口径，valid-only 反塌缩未验收。 不扩步、不扫权重，C402 的“C401 对照通过”前提未满足。首次 100 步因 valid-mask pooled 目标错误且 fit 诊断广播崩溃，只保… |
| [2026-12-14_c402-geometry-plus-task](experiments/2026-12-14_c402-geometry-plus-task/README.md) | C402 几何锚 + 源必要残差任务（联合训练） | 状态：100 步 own/donor 完成，G1 源必要失败，G3 几何保持通过、G4 检索保持失败；G2 因 valid-only PR 缺失不能判定。不扩步、不扫 task 权重。未保存 ckpt |
| `2026-12-14_c402-reliability-cka-audit` | （无标题） | — |
| [2026-12-14_c403-reliability-cka-audit](experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen；不推翻 C249 的检索/ridge/decoder 结论，不提出新训练损失 |
| `2026-12-14_c404-ocr-pair-v1` | （无标题） | — |
| [2026-12-14_c405-ocr-pair-v1](experiments/2026-12-14_c405-ocr-pair-v1/README.md) | C405 OCR 作为配对文本：第一版数据通路 pilot | 状态：第一版已完成：数据适配、真实 OCR 流、2 步预检、100 步 B=1/g=4 训练与双域探针均跑通；未见实例配对或通用检索收益，不转默认 |
| `2026-12-14_c406-minimal-pair-block` | （无标题） | — |
| [2026-12-14_c407-minimal-pair-block](experiments/2026-12-14_c407-minimal-pair-block/README.md) | C407 目标侧最小编辑反事实：id/数据门修复与 δ 先验差分预检 | 状态：未训练、未改默认；p0h 四窗口 CPU 预检完成：当前词对/protocol 不启动 100 步 A/B（δ 偏负、own−donor≈0）。§6 已补本地同图五 caption 审核配对重测，结论不变（δ=−.0418，row-CI [−.0631,−.0217]）。全量 GPU 与真实 Entities 图像流审核仍未做，不能外推为其他数据… |
| `2026-12-14_c408-teacher-cca-topk-audit` | （无标题） | — |
| [2026-12-14_c409-teacher-cca-topk-audit](experiments/2026-12-14_c409-teacher-cca-topk-audit/README.md) | C409 教师 CCA top-k 共享子空间审计：top1 是真实配对轴，但不足以支撑身份目标 | 状态：只读完成；不启动训练。未修改模型、损失或默认配置 |
| `2026-12-14_c410-teacher-fullspace-student-readout` | （无标题） | — |
| [2026-12-14_c411-teacher-fullspace-student-readout](experiments/2026-12-14_c411-teacher-fullspace-student-readout/README.md) | C411 教师全空间/PCA/随机投影的学生配对读出验证 | — |
| `2026-12-14_c412-instance-metric-reaudit` | （无标题） | — |
| [2026-12-14_c413-instance-metric-reaudit](experiments/2026-12-14_c413-instance-metric-reaudit/README.md) | C413 实例识别 CE 的共同码本复核：撤回“主目标专门压掉实例身份”的强结论 | — |
| `2026-12-14_c414-multicaption-scene-readout` | （无标题） | — |
| [2026-12-14_c415-multicaption-scene-readout](experiments/2026-12-14_c415-multicaption-scene-readout/README.md) | C415 新信息源：多 caption 场景均值读出 | 状态：只读完成；NO_GO_FOR_MULTICAP_TRAINING |
| `2026-12-14_c416-train4096-teacher-readout` | （无标题） | — |
| [2026-12-14_c417-train4096-teacher-readout](experiments/2026-12-14_c417-train4096-teacher-readout/README.md) | C417 新信息源剂量：train4096 配对拟合 → 独立 eval/test512 | — |
| [2026-12-14_concept-cone-zeroshot](experiments/2026-12-14_concept-cone-zeroshot/README.md) | 集合值词锥（零拟合）：文本词方向本身能不能读出图像里的这个词 | 状态：只读测量完成；无训练臂、不改默认 |
| [2026-12-14_cone-text-frame-100](experiments/2026-12-14_cone-text-frame-100/README.md) | 语义锥（文本帧）100 步：把「文本对应 Z 的一个区域」写成 hinge | 状态：2026-12-15 02:25 专用中心修复版 cone_fixedmean_s100 已完成并裁决：未产生跨帧/词方向收益，且 EMA 中心被证实严重滞后，训练内 S0 是共模伪信号。 EXIT=0、step100；P0=invalid_s0_centering_mismatch，P1 fail（identity .0640 vs poole… |
| [2026-12-14_cpd-shared-teacher-frame-100](experiments/2026-12-14_cpd-shared-teacher-frame-100/README.md) | 共用教师帧（CPD shared）：把两模态拉进同一坐标的语义版定帧（预注册，排队） | 状态：已预注册、排队（westb 由 GAUGE1/C393 链占用后接入；不抢他人租约） |
| [2026-12-14_cross-modal-mean-target](experiments/2026-12-14_cross-modal-mean-target/README.md) | 跨模态均值目标：把图像 token 均值对齐到冻结文本塔的语义均值（预注册，待跑） | 状态：原 query 版设计已撤回（2026-12-14 17:15），不得按原定义运行。C328 的 944 条样本全部 query_mode=constant，且只有一个唯一 query_ids=[MASK]+7×PAD；完整 caption 在独立 caption 字段。原目标实际近似常数文本向量，居中检索退化。修正版见 C391 2026-12… |
| [2026-12-14_frozen-readout-after-decoupled-geometry](experiments/2026-12-14_frozen-readout-after-decoupled-geometry/README.md) | 解耦几何后的“新鲜冻结读出”验证：Z 本身是否变得更可读（预注册，待跑） | 状态：已预注册并排队；westb4090/westc4090 均被并行实验占用，watcher /tmp/c37xg_watch.sh 等 westb4090 释放后自动执行 |
| [2026-12-14_gauge-instance-ceiling](experiments/2026-12-14_gauge-instance-ceiling/README.md) | 定帧的实例级天花板：正交 R 把词级 AP 拿走 92%，但实例 top1 仍 ≤0.68% | — |
| [2026-12-14_gauge-shared-head-100](experiments/2026-12-14_gauge-shared-head-100/README.md) | 定帧对照：共用线性对比头 vs 逐模态线性对比头（100 步，预注册，排队） | 状态：已预注册、排队（与 C393 串联在同一 westb4090 租约上，C393 成功后立即跑） |
| [2026-12-14_gauge-synthetic-probe](experiments/2026-12-14_gauge-synthetic-probe/README.md) | 定帧机制的合成探针：为什么 InfoNCE 不行、居中的强配对对齐才行 | — |
| [2026-12-14_m3-teacher-readout-ceiling](experiments/2026-12-14_m3-teacher-readout-ceiling/README.md) | 教师读出上限：共用教师适配器为何不能定帧（只读诊断，无训练、无 GPU） | — |
| [2026-12-14_modality-gap-rotation](experiments/2026-12-14_modality-gap-rotation/README.md) | 模态间隙是全局正交旋转（只读诊断） | 结论：z_img ≈ R·z_txt + 小内容残差，R 正交。这正是「规范（gauge）不一致」，不是「语义不通」。 |
| [2026-12-14_pooled-aux-cotrained-reader](experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册；在 westb4090 租约 L0094 内、600 步预算臂之后串行 |
| [2026-12-14_safe-exit-nma1a800](experiments/2026-12-14_safe-exit-nma1a800/README.md) | A800（nma1a800）安全退出归档 — 2026-12-14 | — |
| [2026-12-14_source-necessity-quotient](experiments/2026-12-14_source-necessity-quotient/README.md) | G1 源必要性基线：实例身份被语义子空间遮蔽，商空间里训练增益 5.5× | — |
| `2026-12-14_token-correspondence-p0h-s400` | （无标题） | — |
| [2026-12-14_word-prototype-align-100](experiments/2026-12-14_word-prototype-align-100/README.md) | 跨模态词原型对齐（WPA）：直接优化「文本词方向 = 图像词方向」这一被测量到的缺口 | 状态：已实现、默认关闭、CPU 冒烟全过（S1–S5）；未训练、未上远程 |
| [2026-12-14_word35-replication-decoupled-geometry](experiments/2026-12-14_word35-replication-decoupled-geometry/README.md) | 35 词复验：把已过门禁的解耦几何配方搬到 35 词 cloze（预注册，待跑） | 状态：已预注册并排队（watcher /tmp/c37xg_watch.sh，在冻结读出复核与跨模态臂之后同窗口执行） |

### 2026-12-13（88）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-13_c200-p0-head-curve](experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | — |
| [2026-12-13_c239-asym-i2t-identity100](experiments/2026-12-13_c239-asym-i2t-identity100/README.md) | C239 i2t identity query 100 步：去掉可学习头仍未通过 content 门禁 | 裁决：主门禁失败。identity query 的 teacher-key holdout i2t=3/103，但 content direct final i2t=1/103，独立 image final cross-ridge i2t=2/103，未达到预注册 ≥3/103；text/direct 也无同步改善。不能把个别 1→2 命中解释为 id… |
| [2026-12-13_c240-predictor-output-pair-geometry](experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE。 pred_i/pred_t 的原始行间余弦很高，但中心化后有效秩很低（image PR≈2.6–2.8，text PR≈1.3），教师 ridge 与双预测检索均弱。它没有表现出比 clean pooled Z 更丰富的样本配对几何。若继续 predictor… |
| [2026-12-13_c241-teacher-key-gradient-dose](experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md) | C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致 | 裁决：在 p0h 起点、40 条真实样本构成的临时 FIFO、8 个测量样本上，teacher-key raw core 梯度不是太小，而是约为 JEPA 的 162 倍（中位数），并在总 core 梯度中占绝对能量；它与各基础组近似正交、没有强负冲突，但跨样本方向也很不一致（两两 cos 均值约 .028）。因此“继续加大对比剂量”或“主要由与 JE… |
| [2026-12-13_c242-teacher-key-hard-neg](experiments/2026-12-13_c242-teacher-key-hard-neg/README.md) | C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败 | 裁决：硬负例机制有效激活（loss 低于 uniform 子集下界、队列/选择正常），但没有改善内容 Z 的独立几何；teacher-key i2t 2/103、content direct 1/103、image final ridge i2t 1/103，均未过预注册门禁，也未优于 control。按预注册停止硬负例线，不扫 k/tau、不扩 20… |
| [2026-12-13_c243-pair-teacher-key](experiments/2026-12-13_c243-pair-teacher-key/README.md) | C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动 | 裁决：配对余弦机制稳定运行，但 100 步只把 pair 损失从约 1.0 降到 0.894–0.920（图像/文本 key 余弦约 0.08–0.11），未过预注册机制门禁（≤0.85）。no-mask 文本 key 的 holdout 读出从 p0h 的约 1/103 升到 7/103，valid key 仍 2–3/103；但内容 direct… |
| [2026-12-13_c244-frozen-readout](experiments/2026-12-13_c244-frozen-readout/README.md) | C244 冻结教师键读出：起点 56/103，100 步后降到 20/103——400 配对预算过拟合 | 裁决：冻结读出把 key 对齐起点从 C243 的 c≈0.1 提到 c≈0.43（image→text holdout 56/103），并排除头吸收；但 100 步 pair 训练把训练队列损失从 0.971 降到 0.754，同时把同一读出的 holdout 从 56/103 降到 20/103。dual=1 臂进一步塌缩读出判别（top1 1/1… |
| [2026-12-13_c245-frozen-g16](experiments/2026-12-13_c245-frozen-g16/README.md) | C245 冻结读出 + g=16：1600 配对把读出从 20 拉回 38/103，仍不足且 raw direct 未过门禁 | 裁决：把每步唯一配对数从 4 提到 16（400→1600 配对）后，eval-mean 读出 image→text holdout 从 C244 的 20/103 回升到 38/103，c 从约 0.20 升到约 0.40；居中 content direct 从 1/2 升到 4/4。但读出仍低于起点 56/103，raw direct 2/1 <3… |
| [2026-12-13_c246-cross-pred-residual](experiments/2026-12-13_c246-cross-pred-residual/README.md) | C246 cross-pred pooled 残差：目标激活但没有改善 direct，400 配对下 loss 反弹 | 裁决：残差项在 step 3 正常激活，但训练残差从 0.798（step50）反弹到 0.903（step100）；固定 eval 内容 direct 1/1、居中 2/2、ridge 1/5、frozen-bank 19/18，均未过门禁。按预注册停止该线，不扫权重/FIFO 容量/步数。 |
| [2026-12-13_c247-frozen-g16-200](experiments/2026-12-13_c247-frozen-g16-200/README.md) | C247 冻结读出 200 步 / g=16：读出 45/103 未达 50，raw direct 首次到 3/103 但文本接口一致小幅改善 | 裁决：3200 配对把 eval-mean 读出从 C245 的 38 推到 45/103，仍未达预注册 50，且比零训练起点 56 低 11；raw direct 首次到 3/2（i2t 达 3/103 门禁，仅比 C245 多 1 个样本），居中 5/2。文本侧多个独立接口一致改善：readout t2i 0→4、dual 0→3、no-mask… |
| [2026-12-13_c248-predictor-readout-audit](experiments/2026-12-13_c248-predictor-readout-audit/README.md) | C248 predictor/source 教师可读性审计：跨目标回归弱，但同目标 dual 与 source 同量级 | 裁决：必须区分两种“对齐”。 |
| [2026-12-13_c249-representation-ceiling](experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份。token 云子空间 overlap 在所有 rank/视图/split 上与随机配对持平或更低；RBF 非线性读出能把同模态教师 key 几乎完美恢复（self 98–103/103，R² 0.30–0.43），但跨模态教师 key 只有 3–13/103（null 0–2，R² 0… |
| [2026-12-13_c250-shared-slot](experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103），四个槽的读出任一相同、槽 PR 仅 2.13/1.43（PR/d 0.008/0.006），槽损失从 1.935 升到 2.489（未下降）；raw direct 1/1、居中 4/1，均未过门禁。共享槽在 100 步内没有学出共同码，槽塌缩到共模；按预注册停止共享槽… |
| `2026-12-13_c251-teacher-global-source-ce` | （无标题） | — |
| [2026-12-13_c252-caption-prefix-trim-length](experiments/2026-12-13_c252-caption-prefix-trim-length/README.md) | C252 首 caption deterministic trim：短前缀可复现部分 text PR 下降，长度因果仍未隔离 | 裁决：证据不足，不能把 C234 的随机 caption 效应单独归因于长度。 两种 trim 都使 text PR 相对 control 下降约 1.8–1.9，但幅度小于 random-caption 的 −2.78 和 data-only 的 −5.12；EOS 保留几乎不改变 PR。i2t ridge 对 EOS 处理敏感且方向不一致，所有臂仍… |
| [2026-12-13_c253-region-phrase-margin](experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无 top1/身份/内容收益 | 裁决：不转默认、不延长、不扫权重/margin/K/步数。 同图 margin 在两个窗口有统计可辨的正位移（约 +0.001 cosine），但 top1 没有提升、C192 identity advantage 反而下降、content pooled 仍随机、source 使用略弱；训练 hinge 也没有下降趋势。按实际意义判为阴性/微弱。 |
| [2026-12-13_c254-teacher-g-source-counterfactual](experiments/2026-12-13_c254-teacher-g-source-counterfactual/README.md) | C254 教师 g-source 反事实：无配对特异增益，追加 g 甚至轻微恶化 CE | 裁决：主指标 CE(content+other-g) − CE(content+own-g) = −0.000176 nats，配对序列 bootstrap 95% CI [−0.000538, +0.000145]，跨 0；other 更差 65/128。追加 own-g 相对 content 使 CE 平均增加 +0.000445 nats，CI… |
| [2026-12-13_c255-multicaption-text-image-audit](experiments/2026-12-13_c255-multicaption-text-image-audit/README.md) | C255 多 caption 文本→图像审计：五句预测集成未过门禁，均值训练不迁移到单句 | 裁决：主对照 cap0 → 五句预测均值只有 9→10/103；MRR .1810→.2127，配对增益 .0317，95% CI [−.0304, +.0941]，跨 0。未达到“+5 top1、集成 ≥10、MRR CI 下界 >0”的联合门禁，因此不启动多 caption 训练。 |
| [2026-12-13_c256-asv-masked-view-minimal](experiments/2026-12-13_c256-asv-masked-view-minimal/README.md) | C256 ASV-D 最小 masked-view 验证器：可训练、无跨模态迁移 | 裁决：机制激活且未造成 NaN/OOM，但没有显示 raw/centered 跨模态、教师 bank 或 source-CE 迁移；不转默认、不扫权重/margin/seed、不延长。 |
| [2026-12-13_c257-train4096-ridge-fit-generalization](experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合。 image→own-image teacher、text→own-text teacher 的 centered \(R^2\) 从 fit 到 holdout/eval 只小幅下降；但 text→image teacher 的跨模态样本信息很弱，pred↔pred dual 仍接近随机。图像/文本… |
| [2026-12-13_c257-vg-relation-grounding](experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练）。VG 原生数据规模、谓词覆盖与集中度达标；但 p0h 冻结 Z 上的真/腐蚀 object 二选一 val 仅 47.5%（chance 50%），image-only 44.5%，geometry 49.0%。高频谓词分类的 100% 完全由 predicate 文本自身贡献，图像区域-only 仅 23.… |
| [2026-12-13_c258-multipositive-semantic-retrieval](experiments/2026-12-13_c258-multipositive-semantic-retrieval/README.md) | C258 多正例语义检索：raw student 未超过置换 null，教师显著有效 | 裁决：“唯一配对 top1 太严格，掩盖了语义近邻”不能解释 raw Z 的失败。 在去 top25 高频词后的词袋相关性下，student image/text 的 AP、Recall@10、nDCG@10 均处于 20 次行置换 null 的分布内；教师 pooler 的对应指标全部高于 null（20/20 中最大，经验 \(p=1/21≈.04… |
| [2026-12-13_c259-direct-student-pair-ridge](experiments/2026-12-13_c259-direct-student-pair-ridge/README.md) | C259 直接学生配对 ridge：早期层存在可泛化配对结构，head/core 后减弱 | — |
| [2026-12-13_c260-text-source-mean-baseline](experiments/2026-12-13_c260-text-source-mean-baseline/README.md) | C260 文本条件生成的源先验与 decoder 可达性：正确图像源不优于训练均值 | 裁决：own 图像源相对 train512 全局/逐位置均值源没有任务特异优势。位置均值−own 的 CE 差为 −0.000166 / −0.000144 nats，95% CI 均跨 0，远低于预注册 +0.01 nats 的实际效应门槛。不应据此启动新的 SFT/RL/验证器或扫描 source loss。 |
| [2026-12-13_c261-text-decoder-clean-z-fit](experiments/2026-12-13_c261-text-decoder-clean-z-fit/README.md) | C261 decoder-only clean-Z SFT：400 行有限拟合、不迁移；16 行重复记忆恶化 held-out | 裁决：400 行主实验只让 fit64 all-valid CE 降 0.327 nats（未达 0.5 门槛），top1 反降；train-holdout 无改善，eval 小幅恶化。16 行 sanity 虽把 fit CE 降约 2.40 nats，但 top1 仅 25.6%，train-holdout/eval 恶化 1.35–1.64 na… |
| [2026-12-13_c262-asv-representation-information-gate](experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准；不启动真正内容保持腐蚀验证器训练，不扫 C256 权重/温度/步数。 同时不能写成“所有层、所有非线性或更多数据都没有配对信息”。 |
| [2026-12-13_c263-text-token-prototype-readout](experiments/2026-12-13_c263-text-token-prototype-readout/README.md) | C263 final text Z 的 token 原型读出：fit 可记、held-out 不优于高频多数类 | 裁决：held-out 上没有超过同 eligible 子集的多数类基线。不能称 final Z 已保留可泛化 token 身份，也不能称“信息存在、只是 decoder 不会用”。该结论仅限 final 层和这个线性原型读出，不排除早期层、非线性或局部位置信息。 |
| [2026-12-13_c264-paired-memory-ridge-bridge](experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线。 在 p0h valid-mask final 上，按数据流顺序的前 256/512/1024 对作为记忆，test512 的 bridge 相对 mean-only 的标准化 MSE 改善弱且方向不一致，i2t 多个预算不优于均值，top1 仅 2–8/512。不能把 C259 的 3277 行随机 fit… |
| [2026-12-13_c265-raw-core-skip-geometry](experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct 仍近随机 | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1，train4096 均值中心后的 centered direct 也仅 1–3 个；没有达到 +10/512 且双窗口同向的预注册门槛。C259 的 core-skip 增益属于“每个 γ 重新拟合 ridge 的外部读出”，不是 raw Z 共同几何改善。不实现生产… |
| [2026-12-13_c266-text-head-decoder-sft](experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化，head-only 只读旁路相对改善 | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval all-valid CE 5.5006→5.5686、odd CE 5.8755→5.9183，top1 下降。相对地，训练后的 head 直接送 decoder 的只读旁路在 eval 上从 5.7719 降至 5.6515、top1 15.9%→19.1%，trai… |
| [2026-12-13_c267-text-head-only-sft](experiments/2026-12-13_c267-text-head-only-sft/README.md) | C267 head-only 文本 SFT：held-out CE 稳定下降，绝对内容恢复仍不完整 | 裁决：相对泛化门禁通过：fit64 CE −0.780，train-holdout/eval 均约 −0.37 nats且 CI 不跨0，eval content top1 +5.43pp。绝对恢复未完全通过：eval all CE=5.408 ≤ 原 final 5.501，但 odd top1=14.14% < 16.75% 目标，也略低于原 fi… |
| [2026-12-13_c268-head-only-decoder-control](experiments/2026-12-13_c268-head-only-decoder-control/README.md) | C268 head-only decoder-only 对照：复现大部分泛化，C267 的 head 额外贡献约 0.13 nats | 裁决：decoder 对 head-only 输入分布的适应解释了 C267 的大部分 CE 改善。eval all-valid CE 5.7719→5.5400（−0.2319），train-holdout −0.2480；C267 可训练 head 在两窗口额外贡献约 −0.13 nats，但 eval odd top1 与 C267 基本相同（1… |
| [2026-12-13_c269-head-sft-crossmodal-transfer](experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge 均无实质改善 | 裁决：跨模态没有迁移。512 候选 raw direct before/after i2t=2/2、t2i=1/1；centered 为 1/0、1/1。103 holdout 的 ridge before/after 也仅 i2t 6/6、t2i 4/4，R² 基本不变。C267/C268 应保留为文本 decoder/head 接口适应证据，不能称… |
| [2026-12-13_c270-layer-paired-information-decomposition](experiments/2026-12-13_c270-layer-paired-information-decomposition/README.md) | C270 逐层配对信息分解：主要可恢复损失在 frontend→head，core 对源/目标作用不对称 | 裁决：在当前线性可读、pooled、no-mask 协议下，frontend→head（1024→256 connector 阶段）是两模态最一致、最显著的配对 rank 损失阶段；head→final（shared core）不是统一的继续损失阶段。 不据此实现早期旁路、残差、可训练 bridge 或新损失。 |
| [2026-12-13_c271-valid-embed-memory-bridge-budget](experiments/2026-12-13_c271-valid-embed-memory-bridge-budget/README.md) | C271 valid 小记忆 early-embed 桥预算：i2t 几乎无增益，不实现 FIFO ridge | 裁决：不满足在线桥预注册门禁。 1024 对时 final→embed 的 t2i/i2t bridge/mean MSE 比为 0.960/0.996，top1 仅 13/10；i2t 在 256/512/1024 均无实质优于均值。不实现 FIFO 求逆、不做梯度剂量或 100 步训练，不扫 λ/容量/层。 |
| [2026-12-13_c272-valid-layer-information-decomposition](experiments/2026-12-13_c272-valid-layer-information-decomposition/README.md) | C272 valid 逐层信息分解：C270 的 connector 结论依赖 mask/模态，core 后损失在 valid 更一致 | 判定：mixed，不是 C270 的逐字复现。 text 源在 frontend→head 与 head→final 均稳定损失；image 源的 frontend→head 两窗方向不一致/不稳定，但 head→final 稳定损失。固定桥目标 gallery 的效应更小且依模态而异。不能把 no-mask 的“两模态一致 connector 损失”… |
| [2026-12-13_c273-paired-ridge-rank-curve](experiments/2026-12-13_c273-paired-ridge-rank-curve/README.md) | C273 配对 ridge 的 SVD 秩曲线：语义低秩、唯一实例排序较高秩 | — |
| [2026-12-13_c274-text-pad-counterfactual-ridge](experiments/2026-12-13_c274-text-pad-counterfactual-ridge/README.md) | C274 文本 pad 位置反事实：no-mask 的强跨模态 ridge 主要来自递增 pad 位置 | 裁决：no-mask 的强配对读出主要是 pad/物理位置协议效应，不能作为语义信息或训练方案证据。 将 pad 位置置 0 消除约 89% 的 embed top1 增益；将 pad 位置固定为最后一个有效位置后，top1 从 no-mask 176 降到 12，final 从 88 降到 3。替换 pad token 为 mask id 仍保留 1… |
| [2026-12-13_c275-valid-pair-nuisance-null](experiments/2026-12-13_c275-valid-pair-nuisance-null/README.md) | C275 valid 配对 ridge 的长度层内 null：长度不能解释信号，大记忆仍不足 | 裁决：长度层内配对零模型被显著超过；二次长度残差化后信号仍在。 但这只排除所测长度解释，不证明人工语义、MI、raw Z 对齐或 decoder 使用。前 4096 对的大记忆 final→embed 桥仍弱，不支持直接实现/扩大 FIFO。 |
| [2026-12-13_c276-frontend-paired-contrast100](experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口 raw/ridge 无稳定收益 | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400。 两臂训练 own/other cos 同步升高；raw direct 与 train4096 固定 ridge 在两个 eval512 窗口均无一致改善。相对 p0h 的 paired reciprocal-rank 区间全部跨 0；head 对 final 的 w… |
| [2026-12-13_c277-valid-instance-subspace-gradient](experiments/2026-12-13_c277-valid-instance-subspace-gradient/README.md) | C277：valid 实例高秩方向的梯度、参数组尺度与裁剪归因 | 裁决：证据不足以上调任何损失、改默认 mask/结构或直接实施分组裁剪；支持把“大梯度参数组主导统一全局裁剪、稀释内容编码器更新”列为优先验证的优化瓶颈假设。 |
| [2026-12-13_c278-pair-gradient-influence](experiments/2026-12-13_c278-pair-gradient-influence/README.md) | C278 配对梯度影响：去共模排序复现梯度大小，对齐排序受长度驱动 | 裁决：不支持“按去共模梯度大小记忆错题”的强版本。 总损失梯度排序几乎等价于原始梯度大小；对齐梯度排序虽然不同，但被 caption 长度驱动，且四个窗口的排序都与教师配对 margin 无关。donor cross-pred 差结构性零和，不能作为 source 特异性证据。 |
| [2026-12-13_c280-residual-surprise-p0h](experiments/2026-12-13_c280-residual-surprise-p0h/README.md) | C280 p0h 残差惊喜诊断：上下文可约性稳定，异常尺度不稳定 | 裁决：可约性在两切片复现，但留出白化异常不稳定。不能把“高残差/高惊喜”直接作为 FIFO/M̄ 写入优先级，也不能实现 C278.6 的记忆门。 若继续该方向，只能研究上下文可约性/覆盖盲区，且需进一步证明它不是 mask 协议、长度或上下文泄漏造成的。 |
| [2026-12-13_c281-learnability-prediction-counterfactual](experiments/2026-12-13_c281-learnability-prediction-counterfactual/README.md) | C281 可纠正性与预测级反事实：梯度残差预测局部优化响应，不预测语义/source 价值 | 裁决：C278 的去共模残差梯度稳定预测同一配对随后 3 次局部更新的损失下降（ρ=.64/.77，top−bottom +.0118/.0109），但不预测教师 margin、预测级 source 响应或 own CE。它测量的是局部优化响应/曲率，不足以证明“语义错题”或 replay 的泛化价值。全局 100 步后，残差排序仍不能预测 held-… |
| [2026-12-13_c282-c66-text-supply-seed](experiments/2026-12-13_c282-c66-text-supply-seed/README.md) | C282：C66 文本 excitation 供给缺口的跨 step / 第二 seed 复核 | 裁决：在本报告限定的 q_escape、四序列窗口和 eval32 口径下，跨 step 与跨 seed 均复现。 但 q_exc 与 gauss 需求缺口始终未复现，图像始终为负，且没有任何配对、检索、decoder 或训练收益证据。因此它是稳定的文本单侧、需求定义相关的边际几何信号，不是“完整 SADL 缺口”或“需要立即上 SADL”的证明。 |
| [2026-12-13_c282-ssm-readout](experiments/2026-12-13_c282-ssm-readout/README.md) | C282：逐层梯度诊断与 SSM C/D/RMS 读出头 | 结论：至少在该 checkpoint/样本/损失上，早期与深层均有非零梯度，不支持把“早期有特征、后面消失”直接归因于反向梯度消失。这不是全部层、全部样本或激活 Jacobian 的普适证明；前向低通/秩压缩仍由 C195b/C195c 的逐层表征与 α 因果消融支持。 |
| [2026-12-13_c283-sadl-common-gradient-p0h](experiments/2026-12-13_c283-sadl-common-gradient-p0h/README.md) | C283：p0h 共同方向梯度与 head 投影核空间只读审计 | 结论：在 p0h、这 4 个固定 eval 样本和本 replay 下，不支持“head 投影的雅可比核把 PC/总损失的共同方向校正整体截断”这一强表述；也没有发现 PC 在 \(H\) 上的零梯度。 观察到的是三件不同的事： |
| [2026-12-13_c284-residual-context-shuffle](experiments/2026-12-13_c284-residual-context-shuffle/README.md) | C284 文本上下文行内置换：顺序/搭配贡献一部分可约性，但不是全部 | 裁决：原句顺序/局部搭配解释了一部分文本残差下降，但不是全部。 两窗口方向一致、幅度不同，按预注册记为 mixed，不宣称“顺序是主因”或“顺序无关”，也不授权记忆门。 |
| [2026-12-13_c285-failure-layer-token-reader-adam](experiments/2026-12-13_c285-failure-layer-token-reader-adam/README.md) | C285：失败层的三项只读定位——token 保持、reader 源消息、Adam 更新 | 结论：失败不是“final 文本 Z 完全没有 token 信息”，也不是“bank 梯度主导实际 Adam 步长”。更具体的断点是 text frontend→head 的大幅 token 身份可恢复性下降，以及正确图像源信息进入 reader attention 后没有转成稳定的目标 token logit 优势；Adam 解析反事实更新则高度集中… |
| [2026-12-13_c286-crosscaption-layer-transfer-v2](experiments/2026-12-13_c286-crosscaption-layer-transfer-v2/README.md) | C286 cap0 拟合的跨 caption ridge：有迁移，但窗口/句子/长度混杂下不稳定 | 裁决：mixed / inconclusive。 cap0 拟合的文本→图像映射确实能迁移到部分其他 caption，不能称为“只识别首句字符串”；但 w1 的正向点估计未达非劣门槛，w2 方向相反，且 caption 顺序与长度/细节强混杂。不启动跨 caption 训练，不扫描长度子集、层、λ 或多句聚合。 |
| [2026-12-13_c287-synthetic-semantic-capacity](experiments/2026-12-13_c287-synthetic-semantic-capacity/README.md) | C287 合成因子能力 sanity check：source 条件使用可增强，raw/共享 pooled 几何未建立 | 裁决：能力混合 / 不支持直接宣布对齐成功。 因子信息可被外部 ridge 读出；跨模态文本 CE 与 PC 可增强图像 source 对目标字符 CE 的因果式敏感性，PC200 时 other/zero-attention 效应明显增大。但 raw pooled Z 在训练集和 heldout 上都接近随机，ridge 语义检索的多数区间相对 in… |
| [2026-12-13_c288-query-context-decomposition](experiments/2026-12-13_c288-query-context-decomposition/README.md) | C280c 查询/可见角色分解与文本上下文置换 | — |
| [2026-12-13_c288-ssm-readout100](experiments/2026-12-13_c288-ssm-readout100/README.md) | C288：SSM C/D/RMS 读出头 100 步单变量 A/B | 裁决：未通过机制与迁移验收。不转默认、不扫参、不延长。 |
| [2026-12-13_c289-source-candidate-ranking](experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力。 fp32 两窗 top1 为 0–4.7%，低于 16 候选机会 6.25%；MRR .150–.195，候选内置换零模型约 .21，观测不高于零模型（p≈.69–.99）。own−mean donor CE 的区间均跨 0。clean text-Z 直送 decoder 的 32 行正对照 t… |
| [2026-12-13_c290-reader-delta-intervention](experiments/2026-12-13_c290-reader-delta-intervention/README.md) | C290 reader 输出差分放大与同范数随机方向干预 | 裁决：general perturbation / 证据不足。 α=16 时真实 donor 差分与同 Frobenius 范数的随机方向都显著抬高目标 CE、降低 top1；没有观察到“真实方向特异而随机方向不敏感”的供体语义因果证据。α=4 时真实差分的 CE/logit 绝对变化小于随机方向，但两窗口幅度小且 w1 的 CE 区间跨 0，不能据此… |
| [2026-12-13_c291-full-text-decoder-freeze100](experiments/2026-12-13_c291-full-text-decoder-freeze100/README.md) | C291 完整 text-decoder 冻结：优化剂量下降，但 source 收益跨窗反转、raw Z 无改善 | 裁决：机制按设计成立，研究假设未通过稳定复现。 freeze 的 decoder 权重 239 个张量全部不变、梯度为 0，reader/shared 仍更新；全局 grad norm 与裁剪减少，token 健康基本不变。候选 source MRR 在原 w1/w2 为正，但新增 w3/w4 反转为负；四窗合并区间跨 0。raw pooled fin… |
| [2026-12-13_c292-replay-priority-ab](experiments/2026-12-13_c292-replay-priority-ab/README.md) | C292 优先级回放 A/B：无放回 priority 无显著优势，有放回 high-frequency 仅呈探索性相对收益 | 裁决：预注册的无放回 high 对 random 没有显著 val/alignment 优势；不能据此启用梯度优先级。事后增加的有放回 high_freq 相对 random_freq 在 val total 与 holdout32 上呈正向差异，但 absolute total 仍多为恶化、单 seed、多重比较未校正，只能作为待复现的探索信号。 |
| [2026-12-13_c293-text-head-nonlinear-recoverability](experiments/2026-12-13_c293-text-head-nonlinear-recoverability/README.md) | C293 文本 token 身份的非线性 MLP 可恢复性 | 裁决：严格 nonlinear-rescue 门槛未通过；odd-content head 只有小幅、初始化/汇总口径敏感的部分增益，final 无稳定增益。 不支持“head/final 的身份损失可被一个小 MLP 基本恢复”，也不证明信息不存在或跨模态对齐改善。 |
| [2026-12-13_c294-text-nonlinear-token-strata](experiments/2026-12-13_c294-text-nonlinear-token-strata/README.md) | C294 token 分层：head 的 open-class 身份可被 MLP 部分恢复，final 不稳定 | 裁决：预注册的 open-class 子集 material-rescue 描述成立于 head；final 的 odd-content 不成立。 该分层标签不推翻 C293 对总体 odd-content“未稳定达到两窗 ≥5 pp”的裁决。这是 token 身份读出的分层证据，不是语义恢复、图像—文本配对、decoder 使用或跨模态对齐改善。 |
| [2026-12-13_c295-synthetic-minimal-donor-margin](experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) | C295 合成单因子 donor margin：after 评价缓存失效，结论由 C298 live-source 替代 | 状态：原 after source 结果作废。 训练前缓存了图像 Z，after 评价未随 own image encoder 更新，因此本报告早先的 own-better、DID、detach 对比与“margin 恶化/改善”均不能作为证据。 |
| [2026-12-13_c296-context-specificity](experiments/2026-12-13_c296-context-specificity/README.md) | C296 文本上下文特异性与 decoder 使用分解 | 状态：已完成两个正式窗口的六臂对照；有效 decoder 结果为 raw/w*_r1.json。r1 修正了文本自重建的 source_is_text=True 与显式 valid=ids!=pad，JEPA/reader 数值与 r0 完全一致；r0 decoder 数字不得引用，旧文件仅作协议留档。 |
| [2026-12-13_c297-head-identity-retention](experiments/2026-12-13_c297-head-identity-retention/README.md) | C297：head 是否主动丢弃跨模态成对身份（预注册只读检验） | — |
| [2026-12-13_c298-donor-margin-gradient-conflict](experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象；detached-other 改善 source CE，但非双向共享对齐 | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效。C298 live-source 复核中，detached-other 在已知语法的 color/shape donor 上显著改善 margin 与 own-better 率；full 的 before→after margin 区间跨 0。raw/语义检索只有 i2… |
| [2026-12-13_c299-reader-decoder-token-use](experiments/2026-12-13_c299-reader-decoder-token-use/README.md) | C299：clean-text 可读性与 masked-query reader/decoder 使用的逐 token 归因 | 裁决：在 C294 odd-content 可连接的高频 open-class 目标上，other−own CE 两窗分别为 +0.000025 / −0.000159 nats，95% 序列级 CI 均跨 0，符合预注册的 \|Δ\|<0.02 nats 描述性近零。没有观察到稳定的正确图像 source CE/target-logit 优势。 这不是“… |
| [2026-12-13_c300-crossmodal-generation-probe](experiments/2026-12-13_c300-crossmodal-generation-probe/README.md) | C300 跨模态生成判据（DEV §3.19）只读探针：p0h_s400 上 Δ 不可测 | — |
| `2026-12-13_c300-replay-priority-replication` | （无标题） | — |
| [2026-12-13_c301-pooled-whitening-direct-retrieval-v2](experiments/2026-12-13_c301-pooled-whitening-direct-retrieval-v2/README.md) | C301 pooled Z 固定白化/去共模：无稳定直接检索收益 | 裁决：未显示稳定收益，不继续扫描。 val 多数选 raw；所有规格的两窗 MRR 约 .012–.020，仍接近 512 候选随机量级，top1 总数仅 0–7/512。没有任何变换在两层/两方向/两窗口形成一致且有实际意义的提升。 |
| [2026-12-13_c302-masked-query-reader-token-readout](experiments/2026-12-13_c302-masked-query-reader-token-readout/README.md) | C302 masked-query token 读出：query 仅有有限先验，own-image reader 未增加目标身份 | 裁决：reader 没有在 query 之上增加可读出的目标 token 身份；h_own 本身低于 query_z，z_own 与 query_z 基本持平。 query/z 相对全局/位置多数类仍有小幅优势，不能称“完全无信息”。该结果不证明图像 Z 无内容、MI=0、decoder 完全不用 source，也不授权 bypass 或新损失。 |
| [2026-12-13_c303-urgc-source-gate-b-arm](experiments/2026-12-13_c303-urgc-source-gate-b-arm/README.md) | C303 URGC T0+T1 短训：B=1 训练可行，但图像源依赖门在两个窗口都未打开 | 裁决：训练健康成立、调度按设计执行（生成项 100 步恒为 0），但源依赖门在 step 400 与 step 500 的两窗口都不通过。按预注册 gate_closed_after_t1 分支：T3 保持关闭，下一步只做只读诊断，不追加训练、不调阈值。 |
| [2026-12-13_c304-roundtrip-idempotence-probe](experiments/2026-12-13_c304-roundtrip-idempotence-probe/README.md) | C304 往返幂等残差探针（math/dev.md §3.20.7 第 3 步） | — |
| [2026-12-13_c305-reader-clean-text-source-oracle](experiments/2026-12-13_c305-reader-clean-text-source-oracle/README.md) | C305 reader clean-text-source oracle：远程实例切换，原始结果未回收，不作科学裁决 | — |
| [2026-12-13_c306-c302-predictor-samepoint100](experiments/2026-12-13_c306-c302-predictor-samepoint100/README.md) | C306 C302 同点 predictor 条件生成 100 步：未显示稳定 source/配对收益 | 裁决：证据不足，不转默认，不据此延长或扫参。 训练稳定、无明显塌缩，predictor 降低同 checkpoint own-source CE，但两个 held-out 窗口的 source ranking 相对 C291 control 方向不一致，raw pooled Z 仍接近随机。 |
| [2026-12-13_c307-ssm-readout-sweep](experiments/2026-12-13_c307-ssm-readout-sweep/README.md) | C307：SSM 读出 α / Dγ 初始化 / 读出 LR 六臂窄扫参 | 裁决：六臂均未通过 direct retrieval / source 配对迁移验收，不转默认、不继续扩参或延长。α 有明确的 PR/能量剂量效应，LR×10 有小幅 PR 恢复，但都不是跨模态对齐改善。 |
| [2026-12-13_c308-reader-position-message-geometry](experiments/2026-12-13_c308-reader-position-message-geometry/README.md) | C308：逐目标位置 reader 消息几何——换图主要产生序列共同偏移 | 裁决：两窗均支持“z_other−z_own 主要是序列共同偏移”的描述：共同能量占 99.679% / 99.767%，位置相关部分仅 0.321% / 0.233%。这不是“attention 完全无 query 条件”“图像 Z 无信息”或“decoder 不使用位置信息”的证明，也不授权池化/bypass、新损失或训练。 |
| [2026-12-13_c309-scrg-gate0](experiments/2026-12-13_c309-scrg-gate0/README.md) | C309 SCRG Gate 0：秩覆盖通过，线性残差与梯度预算未通过 | — |
| [2026-12-13_c310-scrg-gate0-v2](experiments/2026-12-13_c310-scrg-gate0-v2/README.md) | C310 SCRG Gate 0（判据 v2）：线性残差仍未过，秩覆盖通过 | 裁决：Gate 0（v2）仍未通过，第 4 步不启动。结论收敛为"低秩子空间成立（δ_r/δ 0.71–0.87），但当前线性残差族不可达"。 |
| [2026-12-13_c311-vscg-gate0prime](experiments/2026-12-13_c311-vscg-gate0prime/README.md) | C311 VSCG Gate 0′：rank-8 加性残差族没有源特异方向 | 裁决：Gate 0′ 未通过。oracle 确实能在 rank-8 子空间里降低 own CE（增益 CI 为正），但置换臂被同等降低，配对 gap 的 95% CI 紧贴 0（±0.003 量级）。也就是说，该子空间里可被局部残差利用的方向是源无关的通用 CE 方向，不是身份方向。Gate 1 未启动。 |
| [2026-12-13_c311-westb4090-env-smoke](experiments/2026-12-13_c311-westb4090-env-smoke/README.md) | C311 — westb4090 新实例环境验证 + BF16 + 0.3b 短程冒烟 | — |
| [2026-12-13_c312-cloze-phase0](experiments/2026-12-13_c312-cloze-phase0/README.md) | C312 判别性 cloze Phase 0：教师可解性强，但上下文门与覆盖门互斥 | 裁决：按预注册，G0 的 go 条件不成立，且已触发 stop 条件——G0b 无法在不牺牲覆盖的前提下达到 0.10。 因此本记录不授权实现、不授权训练、不改默认、不加记忆写入。 |
| [2026-12-13_c312-frsd-gate0pp](experiments/2026-12-13_c312-frsd-gate0pp/README.md) | C312 FRSD Gate 0″：条件流候选有展布，但没有可放大的源倾斜 | 裁决：Gate 0″ 未通过。候选展布和臂内选择都很大（spread 2.1–2.3 nats、选择增益 1.2 nats），说明失败不是零展布；但配对 best-gap 在 w1 跨 0、在 w2 显著为负（置换源的 best 更低 0.118 nats），即条件流在候选层面没有正的源倾斜，w2 甚至反向。null gap 与 best gap 同量… |
| [2026-12-13_c313-frozen-text-anchor-concept](experiments/2026-12-13_c313-frozen-text-anchor-concept/README.md) | C313 文本锚定概念分类器：Gate 0 与 100 步 A/B 均阴性（训练 CE 下降但固定文本锚迁移为 0） | 结论：0.3B 的 head/buffer/CLI/--init-config-from init 合并路径、B=1/g=4 前反向和落盘可用； |
| [2026-12-13_c314-cloze-g05-ab](experiments/2026-12-13_c314-cloze-g05-ab/README.md) | C314 判别性 cloze 修正协议：G0.5 冻结 reader 可学性 | 裁决：按预注册，主门失败、诊断门成立 → reader/interface 瓶颈。不启动全模型 cloze A/B；下一阶段是 reader-only frozen-head cloze（冻结 encoder/decoder，用一个在 r-q 上拟合后冻结的线性候选头训练 reader），需新预注册。 |
| [2026-12-13_c315-frozen-anchor-image-align](experiments/2026-12-13_c315-frozen-anchor-image-align/README.md) | C315 冻结文本锚：100 步 val+test 1.1%→17.3%，200 步 14.5%（val 强、test 回落） | 裁决：100 步是当前最干净的跨窗正结果；200 步只算部分复现（combined 通过、val 通过、test 不过 null）。停止在 200，不扩 300/400；下一步先解释 val/test 异质性（179 行小样本、gold 类分布、训练流与固定锚的词表覆盖），或改 anchor/eval 设计后再增长训练。 |
| [2026-12-13_c316-reader-frozen-head-cloze](experiments/2026-12-13_c316-reader-frozen-head-cloze/README.md) | C316 reader-only frozen-head cloze：冻结读出下训练 reader | 裁决：失败。 当前 txt_from_img 函数类无法在冻结候选头下把 source 路由进读出；训练 reader 反而把 r−q 推离冻结头拟合时的流形，test 显著低于冻结基线。own−shuffled 的小幅正值只说明训练对源有一点选择性，但不足以弥补整体退化，且 CI 跨 0。按预注册停止：不扫 lr/权重/步数、不延长、不改默认。 |
| `2026-12-13_teacher-bank-artifact` | （无标题） | — |
| [2026-12-13_teacher-interface-audit](experiments/2026-12-13_teacher-interface-audit/README.md) | 教师 bank 样本级接口审计：train-center 85/84 是当前唯一稳定对齐，content 仅 4/3 | 裁决：教师 bank key 是当前唯一稳定的样本级对齐接口：训练清单中心（v2）在 103 holdout 上 i2t/t2i 85/84，hybrid v2 82/85；同一 eval 的 content Z 只有 4/3，冻结线性读出 56/0/1。v1 的 256 行队列中心把 t2i 拉到 36（i2t 85），说明瓶颈之一在中心记忆的估计，… |
| [2026-12-13_text-source-audit](experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因。512 条 caption 全部唯一、平均 17.2 词、最长 41 词（远低于 64 上限），71% 以 a/an/the 开头，前缀模板确实重复；但把前 3 个词替换成中性词与把中间 3 个内容词替换成同一中性词，对教师 key 的影响几乎相同（key cosine 0.843 vs… |
| [2026-12-13_train-step-profile](experiments/2026-12-13_train-step-profile/README.md) | p0h B=1 训练步性能剖面：diagnostics 约 +13.7%，CPU/launch bound | 裁决：B=1 fwd+bwd 中位 688 ms（无 diagnostics）/ 782 ms（diagnostics），diagnostics 增加约 94 ms（+13.7%）；峰值显存 5.62 GB。GPU 总 CUDA 时间仅约 209 ms，wall 782 ms，说明当前步是 CPU/launch/小算子 bound；copy_ 18.5… |

### 2026-12-12（45）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-12_c198-frozen-key](experiments/2026-12-12_c198-frozen-key/README.md) | C198 冻结教师线性 key 映射（P0 bank → 内容 query） | — |
| [2026-12-12_c199-token-readout](experiments/2026-12-12_c199-token-readout/README.md) | C199 冻结 token 上的可训练读出（§2.2.39） | 裁决：不扩步、不扫 pooling 结构/权重/队列，不转默认。 冻结 token 路线在当前预算下不通过；剩余可靠样本级对齐仍是确定性教师 pooler \(g\)。 |
| [2026-12-12_c201-information-ceiling-probe](experiments/2026-12-12_c201-information-ceiling-probe/README.md) | C201 内容 Z 的非线性可解码性、外部复核与硬负例对照 | 裁决：否定“final 内容 Z 已具备可用的直接跨模态实例对齐”；但不是“任何非线性信号都不存在”。 不按原假设直接启动 1600 步 P2；先决定是否值得为“教师空间中的弱可解码语义”改变目标或表示接口。 |
| [2026-12-12_c202-image-text-source-sensitivity](experiments/2026-12-12_c202-image-text-source-sensitivity/README.md) | C202：对称 image→text token 路由的文本源敏感性预检 | — |
| [2026-12-12_c203-pooled-common-mode-geometry](experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | C203 pooled 共模几何：去均值 / 去 PC / 白化 / CSLS 的零训练对照 | 裁决：否定“通用去共模/白化足以恢复跨模态配对检索”；不转默认、不继续扫 k/γ。保留通用工具与完整候选表。 |
| [2026-12-12_c204-token-information-ceiling](experiments/2026-12-12_c204-token-information-ceiling/README.md) | C204 非线性与 token 级信息上限探针 | 裁决：存在少量可非线性解码的跨模态配对信息，但稀薄；token 相对 pooled 没有稳定增益。允许一次有明确停止条件的 ≥6400 配对验证，不据此宣布内容 Z 已对齐。 |
| [2026-12-12_c205-pooled-crossattn-readout](experiments/2026-12-12_c205-pooled-crossattn-readout/README.md) | C205 pooled → 样本条件 cross-attention 只读读出实验 | 裁决：否定。conditional 没有超过 mean/static，更未达到 ≥10% 的预注册成功线；不转默认、不扫 query 数/head/rank/lr，不替换 JEPA/decoder 路径。 |
| [2026-12-12_c206-head-core-identity-compression](experiments/2026-12-12_c206-head-core-identity-compression/README.md) | C206 内容 Z 的 head/core 压缩定位：学习的 head 残差不是主因 | 裁决：否定“学习的 text head 残差或 image head 病态是主要压缩源”。 压缩分布在冻结文本前端、1024→256 JL 投影和 shared core 三处；单变量 head/core 训练的可回收上限约 +2 pp hard-16，不足以解决直接 Z 身份缺失。 |
| [2026-12-12_c207-eval-group-leakage](experiments/2026-12-12_c207-eval-group-leakage/README.md) | C207 固定评测重复、多 caption 与词义可解码性审计 | 裁决：主 512 holdout 未受同图跨切分重复污染；后 512“外部”只有 502 个新唯一行。多 caption 假负例不能解释内容 Z 的近随机检索。内容 Z 有可外部解码的弱词义/场景信号，但直接跨模态几何仍弱。 |
| [2026-12-12_c208-default-infonce-bank](experiments/2026-12-12_c208-default-infonce-bank/README.md) | C208 默认学生 Z InfoNCE + FIFO bank：配置启用与 100 步验证 | 裁决：实现/运行通过；对齐效果未通过。 损失与 bank 正常激活，但两窗口 pooled 直接检索接近随机，all-mask CE/source 没有稳定改善，token 无 dead。不扩到 200/300 步、不扫权重/队列/温度。默认值按用户决定保留，但不得表述为“已证明有效的对齐机制”。 |
| [2026-12-12_c209-caption-bow-objective](experiments/2026-12-12_c209-caption-bow-objective/README.md) | C209 共享 caption 内容 token 袋辅助目标：100 步 A/B 未通过（含证据拼接更正） | 裁决：不通过，不扩步、不扫权重、不转默认。 两个 BCE 臂的训练损失均下降，但独立 test 的外部概念 MAP 相对 control 仅 +0.0020（w1）/+0.0005（w0.05），去高频词重叠未提高；直接实例检索仍接近随机。保留默认 0 的 DEV 实现和 Lean 有限命题，不宣称词义对齐目标有效。 |
| [2026-12-12_c210-z-width512-warmstart](experiments/2026-12-12_c210-z-width512-warmstart/README.md) | C210 Z 宽度 256→512：热启动单变量探针 | 状态：训练、固定探针、事件与报告归档已完成；最终裁决为“短程热启动阴性，不转默认”。证据完整性有保留：最终 ckpt 内部 step/cfg 未直接导出，width 外部 holdout R² 未落盘。两个最终 ckpt 在本次收尾前已不存在，本次未执行删除。 |
| [2026-12-12_c211-core-semantic-gain](experiments/2026-12-12_c211-core-semantic-gain/README.md) | C211 shared core 语义增益只读审计：静态 core、final LN 与线性读出都不是主因 | 裁决：H2（后置 LayerNorm 压缩）与 C1（线性读出失效）被否定；H3（SSM 扫描）只有约 0.01 MAP 的弱定位证据；H1（稀疏 BCE 先验梯度主导）只在 zero-logit 目标几何上成立，不能解释一个并不存在的大幅概念 MAP 下降。更正后的 C209 同 checkpoint 协议显示 w1/w0.05 文本 final M… |
| [2026-12-12_c212-source-teacher-strata](experiments/2026-12-12_c212-source-teacher-strata/README.md) | C212 source-CE 的教师可辨识性分层：未复现，停止训练化 | 裁决：否定“教师越能辨识的样本，学生正确图像源的 CE 优势越大”这一当前配方假设。不得据此新增 teacher-margin 损失、调权、扫阈值或启动短训。 |
| [2026-12-12_c213-z-width-from-scratch-equal-budget](experiments/2026-12-12_c213-z-width-from-scratch-equal-budget/README.md) | C213 从零初始化、等预算的 Z 宽度对照（256 vs 512） | 状态：s100 与追加的 s300 均完成；按预注册停止延长。 s100 已呈高 top1 能量/低秩；s300 时 base 部分恢复（image dead 53/256），wide 仍 512/512 image dead。因此“健康表示下宽度是否改善身份”未获有效检验，不是已证明宽度无效。s300 直接 Z 仍无宽臂收益，教师 t2i 线索单独保留。 |
| [2026-12-12_c214-scratch-default-anticollapse](experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | C214 从零恢复默认反塌缩包：部分幅度改善，秩与身份未恢复 | 状态：训练/事件/cfg/探针完成；未达到预注册健康成功条件，不扩步、不扫权重、不转默认。 |
| [2026-12-12_c215-instance-subspace-d0](experiments/2026-12-12_c215-instance-subspace-d0/README.md) | C215 / D0：实例子空间与共模遮蔽审计——H1′ 未获支持 | 裁决：H1′“共模稳定遮蔽实例方向”未通过。 两个窗口方向不一致、CI 均跨 0、且不优于同维随机去除；paired-only r=8 也不高于打乱配对 null。岭回归只改善平均排名，几乎不改善 top1，且相对 center 的 margin 增量消失。不建议以“恢复被压制实例方向”为前提直接进入 D1。 |
| `2026-12-12_c217-core-gradient-drift-d1` | （无标题） | — |
| [2026-12-12_c218-scratch-no-z-lr-drop](experiments/2026-12-12_c218-scratch-no-z-lr-drop/README.md) | C218 从零保持 shared lr：未改善反塌缩，语义证据不一致 | 裁决：健康成功条件未达到；不扩步、不扫 lr、不改课程阈值、不转默认。 |
| [2026-12-12_c219-core-gradient-drift-d1b](experiments/2026-12-12_c219-core-gradient-drift-d1b/README.md) | C219 / D1：shared-core 梯度与历史参数漂移小规模定位 | — |
| [2026-12-12_c220-image-query-path-token-bottleneck](experiments/2026-12-12_c220-image-query-path-token-bottleneck/README.md) | C220：图像 query 实际通路与 token 瓶颈审计 | — |
| [2026-12-12_c221-image-mse-gradient-dose](experiments/2026-12-12_c221-image-mse-gradient-dose/README.md) | C221 图像 MSE 梯度剂量与路径尺度：不是单纯像素平均，也不是 core 单点截断 | 裁决：原始梯度不均衡存在，且沿 decoder backbone/reader/core 持续缩小；像素平均不是充分解释，shared core 也不是唯一截断点。不能据此直接做 10×/25×/768× 训练。 |
| [2026-12-12_c222-image-adam-update-dose](experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross。 Adam 归一化后图像方向 RMS 约 0.19–0.21，文本约 0.21–0.83，差距明显缩小且有样本重叠；继续 8×/22.6×/768× 会把方向尺度推得很大。 |
| [2026-12-12_c223-p0h-image-source-mean-baseline](experiments/2026-12-12_c223-p0h-image-source-mean-baseline/README.md) | C223 图像跨模态源敏感性与均值基线：p0h 图像 MSE 未超过训练平均图 | 裁决：p0h 在两个窗口的图像 MSE 都略差于训练 512 行像素均值基线；other/zero 源虽改变 reader/预测，但没有稳定改善或恶化 MSE。图像重建 MSE 不能作为实例学习、跨模态 grounding 或语义对齐证据。 |
| [2026-12-12_c224-reader-source-information](experiments/2026-12-12_c224-reader-source-information/README.md) | C224 source/query/reader 可读性与源跟随：跨模态信号弱，reader 并非忽略 source | 裁决：同模态信息高度可读，跨模态配对信息弱；pre-Z 没有显示被 shared core 抹掉的大量额外跨模态信息。reader 对 other source 有明确响应并向 donor 教师目标移动，不能称为“完全不读 source”。文本侧 query/长度先验贡献很大。加性 query+source 拼接的首窗口优势未在第二窗口稳定复现，因此不… |
| [2026-12-12_c225-decoder-source-information-link](experiments/2026-12-12_c225-decoder-source-information-link/README.md) | C225 图像 source 到真实文本 decoder：other 对正确目标 CE/logit 的平均影响近零 | 裁决：other−own CE 平均 +0.000177 nats，95% paired CI [−0.000669,+0.000989]；正确目标 logit 差 −0.000523，CI 跨 0。没有证据表明下一图像源改善原配对文本目标。zero-attention 点估计使 CE 略升，但区间跨 0，不能宣称稳定配对或一般源缺失效应。 |
| [2026-12-12_c226-decoder-donor-token-contrast](experiments/2026-12-12_c226-decoder-donor-token-contrast/README.md) | C226 decoder 同位 donor-token logit：未发现稳定的 donor 词汇移动 | 裁决：other source 没有把相同位置的 decoder logits 稳定推向 donor caption token。 1007 个 different-token cells 的行级 donor-vs-own contrast 变化均值 −0.000126，95% CI [−0.000915,+0.000679]；donor-token… |
| [2026-12-12_c227-source-query-pair-quality](experiments/2026-12-12_c227-source-query-pair-quality/README.md) | C227：source 样本特异性、query 占位与数据对应质量联合审计 | 裁决：没有发现大规模图文错配、train–eval 图像泄漏或 other donor 同图/同 caption 污染；reader 会响应 source，但真实 decoder 基本不把 source 变化转化为正确目标或 donor-token 输出。query/长度/位置先验对 C224/C227 使用的 valid-mask 弱文本教师坐标有较… |
| [2026-12-12_c228-native-teacher-mask-audit](experiments/2026-12-12_c228-native-teacher-mask-audit/README.md) | C228 原生 SigLIP 文本 mask 审计：强教师揭示图像→文本可读性被低估 | 裁决：C224 使用的 teacher_text 是传入 pad-valid attention mask 的弱 pooler，不是 SigLIP 原生固定末位 no-mask 协议。换成 no-mask 强教师后，图像 final/pre-Z→文本教师的 holdout top1 从约 4–6% 升至约 19–30%，三格复核稳定；文本→图像仍弱。此… |
| [2026-12-12_c229-p0h-cpd-nomask100](experiments/2026-12-12_c229-p0h-cpd-nomask100/README.md) | C229 p0h 强 no-mask 教师 × CPD 100 步：独立 Z 无增益，不转默认 | 裁决：两臂 100 步后的独立 ridge 几乎相同，CPD 未给共享 Z 带来可迁移增益；direct pooled 跨模态检索仍近零。CPD 臂的损失仅从约 1.006 降到诊断步 0.935–0.937，不能称为对齐改善。不转默认、不扫权、不延长。 |
| [2026-12-12_c230-dual-teacher-prediction-geometry](experiments/2026-12-12_c230-dual-teacher-prediction-geometry/README.md) | C230 双预测到同一教师空间：坐标校准不足以建立共同配对方向 | 裁决：image 与 text 各自都能预测真实教师，但把两侧预测放到同一教师坐标后，配对检索仍只有约 2.5–6%，仅略高于置换 null 和 direct-Z。问题不只是两个模态缺少同一个线性坐标系；两侧预测的样本方向/误差没有形成强一致。CPD 100 步前后基本不变。 |
| [2026-12-12_c231-image-pred-multicaption-semantics](experiments/2026-12-12_c231-image-pred-multicaption-semantics/README.md) | C231 图像 ridge 的跨措辞语义：同图任一 caption 显著高于机械 null，但全库实例检索仍弱 | 裁决：支持“线性可提取的图像内容含有跨措辞语义成分”，否定“20–25% 首句 top1 完全只是 caption0 措辞或长度捷径”这一更强怀疑。但它只在 holdout 图像 gallery 中成立；扩大到含训练行的 512 图 gallery 后 top1 仅约 5–16%，且 direct Z、双预测共同方向和 decoder groundin… |
| [2026-12-12_c232-moment-bank-readout](experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代 InfoNCE”路线；不启动矩损失 100 步 A/B，不扫权重/温度。 |
| [2026-12-12_c233-dual-multicaption-agreement](experiments/2026-12-12_c233-dual-multicaption-agreement/README.md) | C233 五句均值目标下的双预测：语义自预测改善，共同配对仍弱 | 裁决：否定“C230 双预测只有 3–6% 主要是单句措辞噪声”的解释。图像 self→mean 明显改善，但 image↔text 双预测 top1/MRR 没有稳定提升；预测余弦上升也未转化为唯一配对。不应仅凭 C231 的均值 ridge 线索启动多句训练损失。 |
| [2026-12-12_c234-goodview-single-factor-ablation](experiments/2026-12-12_c234-goodview-single-factor-ablation/README.md) | C234 good-view 单变量消融：text PR 下降主要来自随机 caption，而非 B/full target | 裁决：目标单独消融基本恢复 control；数据单独消融复现 text PR 与 i2t ridge 下降。进一步因子拆分显示随机 caption 是主要单一因素，crop 不是；crop + random caption 仍有非加法效应。good-view 不转默认。 |
| [2026-12-12_c235-c66-p0h-native-teacher-delta](experiments/2026-12-12_c235-c66-p0h-native-teacher-delta/README.md) | C235 c66→p0h 的同源 final-mean 对照：语义信号多为继承，共同配对缺口早已存在 | 裁决：c66 已有明显的图像跨措辞 ridge 信号，p0h 同源 mean-only 点估计略升；文本跨措辞信号基本不变。双预测共同配对在 c66 就接近随机，p0h 仍弱。不能把 C228–C233 的图像语义可读性全部归因于 p0h 的 frozen-bank 或这 400 步，也不能把小幅上升解释成某一损失的因果收益。 |
| [2026-12-12_c236-bank-key-content-readout](experiments/2026-12-12_c236-bank-key-content-readout/README.md) | C236 强教师 bank key × 内容 token 读出：100 步仍在地板 | 裁决：否定“只要 key 足够强、query 换成内容 token 注意力读出，100 步教师键控对比就能把跨模态样本身份写进内容 Z”。 teacher_key_contrast 全程在 \(\ln K\) 地板附近，teacher_key_head holdout 仍为 0–5/103；crossattn 读出没有优于 mean，反而略差。不扩步、… |
| [2026-12-12_c237-asym-i2t-teacher-key](experiments/2026-12-12_c237-asym-i2t-teacher-key/README.md) | C237 非对称 i2t 教师键控：方向机制激活，head i2t 翻倍，content direct 仍未过门禁 | 裁决：方向机制有效——i2t-only 的 teacher_key_contrast 首次出现低于 \(\ln K\) 的下降，teacher_key_head i2t holdout 从 C236 的 2/103 提到 4/103，t2i 如预期降到 2/103；但 content direct 仍 1/103，独立 content→teacher… |
| [2026-12-12_c237-dual-prediction-error-decomposition](experiments/2026-12-12_c237-dual-prediction-error-decomposition/README.md) | C237 双预测误差分解：单侧误差足以破坏配对，decoder 有序列级响应但缺 token 定向移动 | 裁决：不能把低双预测 top1 直接等同于联合几何完全缺失。把任一侧 gallery 换成真实教师可恢复到各 self map 的 15–25%，说明单侧预测误差是主要破坏因素之一。去除沿真教师方向的强收缩后，正交残差只有弱配对信号；train+val 重拟合没有稳定恢复双预测。两窗口位置级 decoder 探针显示：序列平均 reader 位移与 l… |
| [2026-12-12_c238-asym-i2t-200](experiments/2026-12-12_c238-asym-i2t-200/README.md) | C238 非对称 i2t 的 200 步延伸：head 信号未继续增长，content 指标不动，门禁失败 | 裁决：i2t-only 的头空间信号没有从 100 步的 4/103 继续增长（200 步为 3/103），content direct 仅 2/103、独立 image content→teacher ridge 仍 1/9；预注册双门禁均失败。按预注册停止 i2t head 线，不跑 400/1600、不扫权重/队列/温度/读出；判定为 head… |
| [2026-12-12_head-load-audit](experiments/2026-12-12_head-load-audit/README.md) | 样本级投影头加载 bug 审计（2026-12-12） | — |
| `2026-12-12_p0_crossmodal_cca` | （无标题） | — |
| [2026-12-12_r0-bits-ledger](experiments/2026-12-12_r0-bits-ledger/README.md) | R0：条件文本 NLL bits 账本 | — |
| [2026-12-12_semantic-alignment](experiments/2026-12-12_semantic-alignment/README.md) | 样本级语义对齐只读探针（2026-12-12） | — |
| [2026-12-12_validator-confusion](experiments/2026-12-12_validator-confusion/README.md) | 验证器伪配对审计：高精度覆盖不足，双向一致性与多正例上界均低 | — |

### 2026-12-11-text-head-audit（1）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| `2026-12-11-text-head-audit` | （无标题） | — |

### 2026-12-11-peira-ridge-audit（1）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| `2026-12-11-peira-ridge-audit` | （无标题） | — |

### 2026-12-11-layer-supply-audit（1）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| `2026-12-11-layer-supply-audit` | （无标题） | — |

### 2026-12-11-e21-crossview-layers（1）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| `2026-12-11-e21-crossview-layers` | （无标题） | — |

### 2026-12-11（6）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-11_c195-text-head-compression](experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — |
| [2026-12-11_c196-polar-head-train](experiments/2026-12-11_c196-polar-head-train/README.md) | C196 polar 文本 head：冻结与逐步回拉（2026-12-11） | — |
| [2026-12-11_c197-conditional-memory-ab](experiments/2026-12-11_c197-conditional-memory-ab/README.md) | C197 条件记忆与反事实对齐短程 A/B | — |
| [2026-12-11_p0-frozen-baseline](experiments/2026-12-11_p0-frozen-baseline/README.md) | P0 冻结 SigLIP 双塔检索基线（2026-12-11） | 结论：同预算下，冻结教师的 32 候选检索上限约为 native 的 6–8/32；JEPA control 的 direct cross 1/32 远低于该上限，不能用“数据不可读”或“100 步对任何头都不够”解释。 |
| [2026-12-11_semantic-anchors](experiments/2026-12-11_semantic-anchors/README.md) | Phase 0：离线语义关系锚点验证（2026-12-11） | — |
| [2026-12-11_teacher-projection](experiments/2026-12-11_teacher-projection/README.md) | 教师 pooler 投影方案基准（2026-12-11） | — |

### 2026-12-10（57）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-10_c140-spatial-permutation](experiments/2026-12-10_c140-spatial-permutation/README.md) | C140：正确图像的 patch 空间置换——CE/rank 只读反事实 | — |
| [2026-12-10_c141-reader-source-identity](experiments/2026-12-10_c141-reader-source-identity/README.md) | C141：reader pooled 消息的源身份与 query×source 交互——只读探针 | — |
| [2026-12-10_c142-attention-conditions](experiments/2026-12-10_c142-attention-conditions/README.md) | C142：reader attention 的 query 条件性与 own/non-own 差异——只读诊断 | — |
| [2026-12-10_c143-attention-position](experiments/2026-12-10_c143-attention-position/README.md) | C143：重排/平均目标位置的 attention 输出——候选 CE 反事实 | — |
| [2026-12-10_c144-reader-qk-vout](experiments/2026-12-10_c144-reader-qk-vout/README.md) | C144：reader Q/K 与 V/out 的固定16对可优化性分诊 | — |
| [2026-12-10_c147-step-profile](experiments/2026-12-10_c147-step-profile/README.md) | C147：GC=0 单 microbatch 前反向 profile 与诊断成本拆分 | — |
| [2026-12-10_c148-w1-packing-audit](experiments/2026-12-10_c148-w1-packing-audit/README.md) | C148：W1 变长 / 有效位置与 packing 边界审计 | — |
| [2026-12-10_c149-clamped-spectral-zero-sets](experiments/2026-12-10_c149-clamped-spectral-zero-sets/README.md) | C149：生产 clamp 谱势的精确零集与数学表述更正 | — |
| [2026-12-10_c150-copy-profile](experiments/2026-12-10_c150-copy-profile/README.md) | C150：消除 Hillis–Steele 扫描中的 clone + 原地切片拷贝 | — |
| [2026-12-10_c151-score-valid-mask](experiments/2026-12-10_c151-score-valid-mask/README.md) | C151：score/DSM 的 target-valid 协议（默认关闭） | 状态：实现、CPU/A800 预检、百步训练与固定探针评估完成；不转默认、不扫参、不延长。 |
| [2026-12-10_c152-uncentered-spectral](experiments/2026-12-10_c152-uncentered-spectral/README.md) | C152：非中心化二阶矩谱的常数点逃逸边界 | 裁决：不实现训练项、不跑远程实验、不改变默认谱势。 |
| [2026-12-10_c153-gradient-row-space](experiments/2026-12-10_c153-gradient-row-space/README.md) | C153：谱梯度的当前残差行空间可达性 | 裁决： PR 目标对所训练的 text-head/shared-core 参数可达，并确实降低了谱集中度；但它同时降低绝对能量相关的 top1、提高 CE，未显示正确源排序或语义迁移。不能把 PR 上升单独称为反塌缩成功，也不能据此提出新的生产损失、扫 \(w/r/\mathrm{lr}\)、延长训练或扩大 B。该结果只覆盖这一固定集、单次校准和短程… |
| [2026-12-10_c154-phrase-box-oracle](experiments/2026-12-10_c154-phrase-box-oracle/README.md) | C154：phrase–box source intervention oracle | — |
| [2026-12-10_c155-within-pr-reachability-final](experiments/2026-12-10_c155-within-pr-reachability-final/README.md) | C155：固定小集合 PR-only 可达性正对照 | — |
| [2026-12-10_c156-phrase-crop-oracle](experiments/2026-12-10_c156-phrase-crop-oracle/README.md) | C156：phrase 原图 crop 正对照 | 裁决：GT crop 相对同尺寸随机 crop / 错框 crop 没有跨窗口一致的特异 CE 或排名收益；不实现 region 选择/对齐训练，不扫参、不延长。 |
| [2026-12-10_c157-phrase-masked-box-oracle](experiments/2026-12-10_c157-phrase-masked-box-oracle/README.md) | C157：phrase-only-mask 的 phrase–box oracle | — |
| [2026-12-10_c158-optimizer-dose-control](experiments/2026-12-10_c158-optimizer-dose-control/README.md) | C158：PR / CE / zero-decay 等步数优化器对照 | — |
| [2026-12-10_c159-grounding-nuisance](experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — |
| [2026-12-10_c160-gradient-conflict](experiments/2026-12-10_c160-gradient-conflict/README.md) | C160：PR 与文本/跨模态 CE 的同批梯度几何 | — |
| [2026-12-10_c161-image-flow](experiments/2026-12-10_c161-image-flow/README.md) | C161：局部接地路径实验设计 + 图像随机 flow 首实现与 B=1 验证 | — |
| [2026-12-10_c162-adam-update](experiments/2026-12-10_c162-adam-update/README.md) | C162：PR/CE 的 Adam 预处理更新反事实 | — |
| [2026-12-10_c163-crossce-reach](experiments/2026-12-10_c163-crossce-reach/README.md) | C163：固定 8 对跨模态 CE 可达性与源依赖 | — |
| [2026-12-10_c164-reader-reach](experiments/2026-12-10_c164-reader-reach/README.md) | C164：额外训练 reader 的固定 8 对跨模态 CE 对照 | — |
| [2026-12-10_c165-decoder-reach](experiments/2026-12-10_c165-decoder-reach/README.md) | C165（decoder-reach）：额外训练 text decoder 的固定 8 对对照 | — |
| [2026-12-10_c165-image-flow-validation](experiments/2026-12-10_c165-image-flow-validation/README.md) | C165：图像 flow 速度学习与随机采样验证 | 结论：停止在 FID/属性生成/完整联合训练之前；当前100步冻结主干 adapter 未显示有用的条件生成能力。默认 image_flow_weight=0 不变，不延长、不扫参、不转默认。 |
| [2026-12-10_c166-native-student-region-info](experiments/2026-12-10_c166-native-student-region-info/README.md) | C166：native SigLIP 区域特征与学生区域 Z 的信息通路分诊 | — |
| [2026-12-10_c167-mask-empty-audit](experiments/2026-12-10_c167-mask-empty-audit/README.md) | C167：B=1 文本 mask 空目标审计与整 step 计数 | 结论：空 CE 微批不是罕见异常，尤其在短文本中约 11%；但“整个 optimizer step 的跨模态 CE 全部为空”很少见。 它会造成不同 step 的有效目标数量和 CE 梯度剂量波动，不能直接等同于整步训练失败。 |
| [2026-12-10_c168-ce-normalization](experiments/2026-12-10_c168-ce-normalization/README.md) | C168：空目标微批的 CE 归一化边界 | — |
| [2026-12-10_c169-pre-post-ln](experiments/2026-12-10_c169-pre-post-ln/README.md) | C169：关系核心与 reader 的 Pre-LN / Post-LN 对照 | — |
| [2026-12-10_c170-source-protocol](experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | 裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的 region/pooling/contrastive 损失。skip32 context 的 paired CI 虽刚不跨 0，但： |
| [2026-12-10_c171-uniform-source-oracle](experiments/2026-12-10_c171-uniform-source-oracle/README.md) | C171：统一 source 协议下的 native/学生/答案正对照 | — |
| [2026-12-10_c172-skip-between](experiments/2026-12-10_c172-skip-between/README.md) | C172：跳过非诊断 `Cb` 计算的性能审计（实施后撤回） | — |
| `2026-12-10_c174-query-region-g0` | （无标题） | — |
| [2026-12-10_c174-text-answer-oracle](experiments/2026-12-10_c174-text-answer-oracle/README.md) | C174：逐 token 干净答案序列 oracle | — |
| [2026-12-10_c175-query-region-g0-v2](experiments/2026-12-10_c175-query-region-g0-v2/README.md) | C175 G0：query→同图区域选择与 score–CE 耦合门禁 | — |
| [2026-12-10_c176-prefix-window](experiments/2026-12-10_c176-prefix-window/README.md) | C176：B=1/g=4 的前缀窗口与最终窗口谱梯度差异 | — |
| [2026-12-10_c177-param-window](experiments/2026-12-10_c177-param-window/README.md) | C177：前缀/最终窗口谱损失的编码器参数梯度 | — |
| [2026-12-10_c178-reader-scale](experiments/2026-12-10_c178-reader-scale/README.md) | C178：固定 query、隔离 reader 输出尺度的 CE 反事实 | — |
| [2026-12-10_c179-reader-components](experiments/2026-12-10_c179-reader-components/README.md) | C179：分离 reader 的 source message 与 q 残差尺度 | — |
| [2026-12-10_c180-joint-window](experiments/2026-12-10_c180-joint-window/README.md) | C180：全窗口联合最终谱目标的共享参数梯度 | — |
| [2026-12-10_c181-decoder-use](experiments/2026-12-10_c181-decoder-use/README.md) | C181：reader 增量使用、源身份选择性与 decoder 文本 Z 对照 | — |
| [2026-12-10_c182-window-protocol-audit](experiments/2026-12-10_c182-window-protocol-audit/README.md) | C182：C176–C180 窗口探针的生产口径核对 | — |
| [2026-12-10_c183-strict-g1](experiments/2026-12-10_c183-strict-g1/README.md) | C183：严格 B=1、grad_accum=1 的 100 步训练验证 | — |
| [2026-12-10_c184-target-logit-readout](experiments/2026-12-10_c184-target-logit-readout/README.md) | C184：目标 logit 分解与 decoder 逐层 readout | — |
| [2026-12-10_c185-region-utility-g0b](experiments/2026-12-10_c185-region-utility-g0b/README.md) | C185 G0b：区域 CE 效用的噪声、query 条件性与 train-only 可学习性 | — |
| [2026-12-10_c186-rank-causal](experiments/2026-12-10_c186-rank-causal/README.md) | C186：文本 q 谱形的因果隔离实验 | — |
| [2026-12-10_c187-query-region-g0c](experiments/2026-12-10_c187-query-region-g0c/README.md) | C187 G0c：query×region 2×2 交互与上下文增益审计 | — |
| [2026-12-10_c188-vision-reuse-perf](experiments/2026-12-10_c188-vision-reuse-perf/README.md) | C188：B=1 视觉位置插值缓存与干净 ViT 前向共享性能核查 | — |
| [2026-12-10_c189-text-layer-oracle](experiments/2026-12-10_c189-text-layer-oracle/README.md) | C189：文本答案信息的逐层恢复 oracle | — |
| [2026-12-10_c190-c188-hard-negative-replication](experiments/2026-12-10_c190-c188-hard-negative-replication/README.md) | C190：独立 test 复现 correct−shuffle 与核验对立 hard negatives | — |
| [2026-12-10_c191-rank-qpath](experiments/2026-12-10_c191-rank-qpath/README.md) | C191：谱干预的 attention-Q 与 q 残差通路隔离 | — |
| [2026-12-10_c192-joint-window](experiments/2026-12-10_c192-joint-window/README.md) | C192：前缀谱→最终 window 的一阶差分回放 | 状态：机制可执行，但未显示稳定对齐/反塌缩收益；保持默认关闭，不扫权重、不扩大 B、不延长。 |
| [2026-12-10_c192-opposite-dataset](experiments/2026-12-10_c192-opposite-dataset/README.md) | C192：最小对立难负例数据集构建 | — |
| `2026-12-10_c192-regression` | （无标题） | — |
| [2026-12-10_c193-modality-scope](experiments/2026-12-10_c193-modality-scope/README.md) | C193：混合配对 batch 的按模态更新掩码与 EMA 冻结 | 状态：500+500 步及全部固定评价已完成；课程未通过主要配对门禁，不转默认、不扫阶段比例/lr、不延长。 |
| [2026-12-10_p1-sample-contrast](experiments/2026-12-10_p1-sample-contrast/README.md) | P1 样本级对比头与 B=1 队列反塌缩：300 步远程对照（2026-12-10） | — |
| [2026-12-10_tga-teacher-gram](experiments/2026-12-10_tga-teacher-gram/README.md) | 教师锚定跨模态对齐诊断与 TGA/CPD 100 步负结果（2026-12-10） | 结论：问题不是“Z 没有身份”，而是身份按模态分居；现有 cross 重建/reader 没有把配对身份写进共享 Z 的线性几何。该探针不证明因果或 reader 完全未用图像源。 |

### 2026-12-09（45）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-09_c100-target-logit-margin](experiments/2026-12-09_c100-target-logit-margin/README.md) | C100：目标 logit 差 other-source margin 百步实验 | — |
| [2026-12-09_c101-data-pairing](experiments/2026-12-09_c101-data-pairing/README.md) | C101：训练图文配对与原生 SigLIP 读出审计 | — |
| [2026-12-09_c102-fixed-pair-fit](experiments/2026-12-09_c102-fixed-pair-fit/README.md) | C102：固定16对 CE 优化诊断（不是泛化实验） | — |
| [2026-12-09_c103-pooled-mean-pr](experiments/2026-12-09_c103-pooled-mean-pr/README.md) | C103：等权序列均值 PR 谱势百步实验 | — |
| [2026-12-09_c104-multicaption](experiments/2026-12-09_c104-multicaption/README.md) | C104：Flickr30k 同图多 caption 检索审计 | — |
| [2026-12-09_c105-random-caption](experiments/2026-12-09_c105-random-caption/README.md) | C105：训练时随机选择同图 caption 的百步实验 | — |
| [2026-12-09_c106-optimizer-update](experiments/2026-12-09_c106-optimizer-update/README.md) | C106：实际 Adam 更新与 8-bit/fp32 反事实预检 | — |
| [2026-12-09_c107-moment-reset](experiments/2026-12-09_c107-moment-reset/README.md) | C107：Adam 历史动量冲突定位与一次性清零反事实 | — |
| `2026-12-09_c107-optimizer-update-trajectory` | （无标题） | — |
| [2026-12-09_c108-optimizer-update-windows](experiments/2026-12-09_c108-optimizer-update-windows/README.md) | C108：同 step 多窗口实际 Adam 更新复核 | — |
| [2026-12-09_c109-loss-path-attribution](experiments/2026-12-09_c109-loss-path-attribution/README.md) | C109：活跃损失项 × 参数路径归因 | — |
| [2026-12-09_c110-train-loss-path-stability](experiments/2026-12-09_c110-train-loss-path-stability/README.md) | C110：train 窗口损失路径稳定性 | — |
| [2026-12-09_c111-multisource-ranking](experiments/2026-12-09_c111-multisource-ranking/README.md) | C111：同 step 多源 logistic CE ranking 百步实验 | — |
| [2026-12-09_c112-full-path-loss-attribution](experiments/2026-12-09_c112-full-path-loss-attribution/README.md) | C112：全可训练参数路径的活跃损失归因 | — |
| [2026-12-09_c113-checkpoint-step-audit](experiments/2026-12-09_c113-checkpoint-step-audit/README.md) | C113：同 run 不同 step checkpoint 审计与“负系数同向化”边界 | — |
| `2026-12-09_c113-checkpoint-step-audit-c113` | （无标题） | — |
| [2026-12-09_c114-mbar-ab](experiments/2026-12-09_c114-mbar-ab/README.md) | C114：\(\bar M\) window 历史合并的 on/off 百步 A/B | — |
| [2026-12-09_c115-source-identity](experiments/2026-12-09_c115-source-identity/README.md) | C115：固定集 CE 下降中的源身份与参数路径分解 | — |
| [2026-12-09_c116-mbar-diagnostics](experiments/2026-12-09_c116-mbar-diagnostics/README.md) | C116：M̄ 最终窗口口径、EMA 滞后与 W/G/B 只读审计 | — |
| [2026-12-09_c117-decoder-grad-block](experiments/2026-12-09_c117-decoder-grad-block/README.md) | C117：跨模态文本 CE 的 decoder 参数梯度阻断 | — |
| [2026-12-09_c118-core-route-audit-window](experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off。 target 割集与窗口恢复检查通过 |
| [2026-12-09_c118-subspace-audit](experiments/2026-12-09_c118-subspace-audit/README.md) | C118：固定随机子空间谱势的可估计性审计 | — |
| [2026-12-09_c119-mbar-psd](experiments/2026-12-09_c119-mbar-psd/README.md) | C119：M̄ 二阶矩的 autocast 精度缺陷与修复 | — |
| [2026-12-09_c120-image-recon-norm-source-audit-v2](experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证；不转默认，不声称训练收益。 源审计显示图像 MSE 的总梯度主要由 image decoder 共同路径贡献，文本源交换只解释较小的相对差异。固定 RGB/patch-sum 的百步收益尚未检验。 |
| [2026-12-09_c121-autocast-stat-audit](experiments/2026-12-09_c121-autocast-stat-audit/README.md) | C121：C119 之后的二阶/Gram 统计 autocast 审计与精度修复 | — |
| [2026-12-09_c122-cross-step-adam](experiments/2026-12-09_c122-cross-step-adam/README.md) | C122：同谱系跨 step 的 Adam 方向持续性审计 | — |
| [2026-12-09_c123-adam-component](experiments/2026-12-09_c123-adam-component/README.md) | C123：reader 的 Adam 方向逐损失线性分解 | — |
| [2026-12-09_c125-zero-old-m](experiments/2026-12-09_c125-zero-old-m/README.md) | C125：零旧动量反事实的构造性同向与停止裁决 | — |
| [2026-12-09_c127-sequence-fifo](experiments/2026-12-09_c127-sequence-fifo/README.md) | C127：跨 step 序列均值精确行 FIFO 的实现与 GPU 预检 | — |
| [2026-12-09_c130-sequence-fifo-ab](experiments/2026-12-09_c130-sequence-fifo-ab/README.md) | C130：序列均值跨 step FIFO 的百步同配方 A/B | — |
| [2026-12-09_c131-scalar-log-batch](experiments/2026-12-09_c131-scalar-log-batch/README.md) | C131：训练标量日志批量取回与单卡开销剖析 | — |
| [2026-12-09_c132-pooled-confounds](experiments/2026-12-09_c132-pooled-confounds/README.md) | C132：pooled 序列均值的长度与低维共模混杂审计 | — |
| `2026-12-09_c133-text-within` | （无标题） | — |
| [2026-12-09_c133-token-source](experiments/2026-12-09_c133-token-source/README.md) | C133：逐 token 跨模态源敏感性的位置分层与 fp32 精度审计 | — |
| [2026-12-09_c134-token-within-spectrum](experiments/2026-12-09_c134-token-within-spectrum/README.md) | C134：序列内 W 的固定目标 PR + 能量百步训练臂 | — |
| [2026-12-09_c135-sequence-within-v](experiments/2026-12-09_c135-sequence-within-v/README.md) | C135：序列内 W/V 谱口径与 within-PR 梯度预检 | — |
| [2026-12-09_c136-flickr-pairing-audit](experiments/2026-12-09_c136-flickr-pairing-audit/README.md) | C136：普通 Flickr30k parquet 图文同源性全量元数据审计 | — |
| [2026-12-09_c137-grad-checkpoint-perf](experiments/2026-12-09_c137-grad-checkpoint-perf/README.md) | C137：0.3B/B=1/g=4 梯度检查点开销与 eigh 批量/后端基准 | — |
| [2026-12-09_c138-teacher-ce](experiments/2026-12-09_c138-teacher-ce/README.md) | C138：教师语义相似度能否解释学生 CE 候选排序 | — |
| [2026-12-09_c139-spectral-pac-ungate](experiments/2026-12-09_c139-spectral-pac-ungate/README.md) | C139：`token_spectral` 与 PAC 模态门控解耦的百步 A/B | — |
| [2026-12-09_c95-direction-grad16](experiments/2026-12-09_c95-direction-grad16/README.md) | C95：16 个 B=1 微批的 I2T/T2I 梯度方向与分量审计 | — |
| [2026-12-09_c96-cross-txt-weight](experiments/2026-12-09_c96-cross-txt-weight/README.md) | C96：文本 cross-CE 独立权重百步验收 | — |
| [2026-12-09_c97-source-gradient](experiments/2026-12-09_c97-source-gradient/README.md) | C97：own/other/zero 源交换的 CE 梯度敏感性 | — |
| [2026-12-09_c98-accumulated-gradient](experiments/2026-12-09_c98-accumulated-gradient/README.md) | C98：B=1/g=4 累积后的源交换梯度 | — |
| [2026-12-09_c99-logit-direction](experiments/2026-12-09_c99-logit-direction/README.md) | C99：CE 差梯度是否沿正确目标 logit 方向 | — |

### 2026-12-08（48）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-08_c48-relation-readout-perf](experiments/2026-12-08_c48-relation-readout-perf/README.md) | C48 教师关系分布读出预检与单卡性能诊断：关系 KL 未显示泛化收益，compile 路径失败 | 裁决：不实现历史教师队列关系 KL，不跑 100 步训练，不扫温度/队列长度；不启用 torch.compile 作为当前环境默认。 本轮没有建立新的对齐或反塌缩能力。 |
| [2026-12-08_c49-cross-pred-route](experiments/2026-12-08_c49-cross-pred-route/README.md) | C49 cross-prediction reader 路由修复：消除目标/源角色互换，配对仍未恢复 | 裁决：保留正确路由，不把旧 cross_pred 曲线当作正确实现的证据；不据此转新的对齐默认、不扫权重/延长。 100 步后仍无稳定 pooled/候选配对改善。 |
| [2026-12-08_c50-loss-attribution](experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正。不据此声称配对、反塌缩、收敛或单卡性能改善。 默认 anchor_modality=image 的历史 total/梯度不因本次映射修复改变；CF 的重复门控只影响 detached 归因表，不影响 total/梯度。 |
| [2026-12-08_c51-dense-ce](experiments/2026-12-08_c51-dense-ce/README.md) | C51 高秩全 mask + dense cross-CE：训练稳定，但候选配对与一般源效用均未改善 | 裁决：不转默认、不扫权重/目标子集/层、不延长、不扩大 B。 dense 训练 CE 下降和少量弱正间隔不等于样本级配对；zero-attention 反事实也没有复现 C49 的一般源必要性。 |
| [2026-12-08_c52-content-only-ce](experiments/2026-12-08_c52-content-only-ce/README.md) | C52 非特殊内容词-only dense CE：未恢复内容词或样本级配对 | 裁决：不转默认、不扫 special 列表/目标比例/权重、不延长、不扩大 B。 排除 BOS/EOS/句界 token 后，内容词 held-out CE 没有改善，候选排名和 source 方向反而更弱。 |
| [2026-12-08_c53-native-connector](experiments/2026-12-08_c53-native-connector/README.md) | C53 仅解冻 SigLIP 原生连接器：参数确实更新，但文本秩下降且配对未改善 | 裁决：不转默认、不扫连接器 lr/层/权重、不延长。 四个连接器均实际更新，NP 训练 cos 仅小幅提高；但图像/文本 rank99 从 161/58 降至 115/10，pooled 仍随机，CE32 最高 3/32 且跨窗口不稳。step 时间还增加约 14%。 |
| [2026-12-08_c54-crossmodal-ridge](experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失。 C49 的弱正则 ridge 可在 128 个训练行上完全拟合，但两个 held-out 窗口最好仅 4/32；高预测余弦主要来自向训练目标均值收缩，不等于样本配对。 |
| [2026-12-08_c55-native-text-readout](experiments/2026-12-08_c55-native-text-readout/README.md) | C55 原生 SigLIP 文本读出协议：32/32 可复现，但依赖固定长度、无 mask 的末位路径 | 结论：此前“32/32 原生参照”不是虚构，但也不是 pad/位置无关的句向量结果。它在 固定 64 位 right-pad、attention_mask=None、取物理最后位置并过 text head 时两个窗口均为 32/32；加 valid mask、左 pad、截断到 EOS 或取真实 EOS 都明显削弱。随机替换内部词后接近随机，词序打乱仍… |
| [2026-12-08_c56-native-last-teacher](experiments/2026-12-08_c56-native-last-teacher/README.md) | C56 no-mask 固定末位文本教师：训练方向可拟合，held-out 配对仍未恢复 | 裁决：不转默认、不扫权重/λ/读出位置、不延长、不扩大 B；停止继续更换 pooled 教师读出。 学生 NP 文本 cos 升至约 0.465，但 pooled、投影、残差检索均近随机，CE top1≤3/32 且跨窗口/query/decoder 协议不稳，source16 正确方向仅 7–9/16。教师自身的强候选几何没有转化为学生 held-o… |
| [2026-12-08_c57-native-text-nomask](experiments/2026-12-08_c57-native-text-nomask/README.md) | C57a 原生文本塔师生同变：直接配对仍弱，ridge 改善不能单独归因于学生 mask | 裁决：C57a 不转默认、不扫 mask 变体/权重/长度、不延长。 原 Z pooled、CE32 与 source16 没有跨窗口稳定的正确配对改善；固定 λ=10 的强教师 ridge 在两个 eval 窗口为 top1=6/5、rank≈9.8/9.1，文本 held-out \(R^2≈0.12–0.13\)，但该信号属于师生/目标共同变化的… |
| [2026-12-08_c57b-online-only](experiments/2026-12-08_c57b-online-only/README.md) | C57b online-only 文本塔 no-mask：线性可读性仍在，直接配对与 source 方向未改善 | 裁决：不转默认、不扫 mask 变体/权重/λ/长度、不延长，本轮不再新增组合臂。 online-only 仍有一定强教师 ridge 可读性，但原 Z pooled 随机、CE32 第二窗口明显转负、source16 correct-other 方向为负且计数仅 5–6/16。 |
| [2026-12-08_c59-region-phrase](experiments/2026-12-08_c59-region-phrase/README.md) | C59 区域—短语细粒度对齐第一阶段：数据可行，学生线性对应未通过 | 裁决：暂不实现区域—短语辅助损失，不进入多正例端到端训练，不扩大 B。 数据和映射可用，但当前学生 Z 的 held-out 排名与随机多正例期望、框几何先验及同图 phrase 置换同档，未证明利用了正确文本身份。native 教师有较弱正信号，但不足以推出学生可学习或可泛化。 |
| [2026-12-08_c60-region-mask](experiments/2026-12-08_c60-region-mask/README.md) | C60 框内随机 mask 干预：局部排名变化不具备 phrase 选择性 | 裁决：不提出“框内 mask→原 phrase”的端到端训练目标，不进入数学/Lean 实现门禁。 目标框遮挡确实改变区域表示和同图排名，但正确 phrase 与同图错误 phrase 的变化几乎相同，未显示文本对应的选择性视觉内容使用。 |
| [2026-12-08_c60-region-repro-reader](experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | — |
| [2026-12-08_c61-cross-mask](experiments/2026-12-08_c61-cross-mask/README.md) | C61 高秩 checkpoint 的 phrase×box 双交叉与文本 span 遮挡：未发现稳定选择性 | 裁决：未复现稳定的 phrase 选择性，不进入“框内/文本 span mask 一致性”训练。 35 个不同图像对的 phrase×box 余弦交互均值≈+0.00097，bootstrap 95% CI 跨 0，正向样本约 51%；图像和文本主效应也未在 A/B、rank 和两个窗口间形成一致模式。 |
| [2026-12-08_c62-multibox-subgroups](experiments/2026-12-08_c62-multibox-subgroups/README.md) | C62 多框富集、1/2/4 框与 phrase 分层：仍无正向选择性，CE 指标对图像干预不敏感 | 裁决：不启动独立 seed 长训练，不转默认，不扫框数/权重，不实现 mask 一致性损失。 扩大样本后 phrase×box 交互稳定为负，且随框数增加而减弱；文本弱正效应主要集中于句首 people/2 词短语，存在位置与类型混淆。CE 在三种 query 协议下对图像干预均无有效响应，不能作为本轮选择性证据。 |
| [2026-12-08_c63-textfront-unfreeze](experiments/2026-12-08_c63-textfront-unfreeze/README.md) | C63 完整解冻文本 frontend：文本 query/表示重新集中，配对未恢复 | 裁决：不转默认、不扫学习率/解冻层/权重、不延长、不扩大 B。 完整解冻使文本投影后的 masked query 接近单一方向，最终文本聚合 rank99=2；pooled 与 CE 没有形成跨窗口稳定的样本级配对。 |
| [2026-12-08_c64-token-frontend-distill](experiments/2026-12-08_c64-token-frontend-distill/README.md) | C64 C63 + 逐 token native hidden 保持：早期能量骤降未被阻止，最终仍低秩且无配对改善 | 裁决：不转默认、不扫 token/NP 权重、不延长。 C46 项没有阻止 step1–10 的文本能量骤降，也没有阻止最终 rank99=2；CE/source/pooled/ridge 均无跨窗口稳定改善。 |
| [2026-12-08_c65-region-matched-pairs](experiments/2026-12-08_c65-region-matched-pairs/README.md) | C65 A/B 协变量匹配：类型、长度、句首位置与框面积只能部分解释文本弱效应 | 裁决：不实现新训练目标，不启动独立 seed 训练，不扩大 B，不继续扫描匹配卡钳/权重。 类型、词数和面积的共同支撑匹配会降低部分文本效应并使若干区间跨 0，但句首位置及“另一短语”的结构不对称无法在保留足够样本的同时消除。因此不能宣称文本弱正效应已被四个协变量完全解释，也不能把宽松匹配后的正值当作 phrase 身份选择性。 |
| [2026-12-08_c66-q-spiking-adapter](experiments/2026-12-08_c66-q-spiking-adapter/README.md) | C66 CrossModalReader Q 支路 LIF/GELU 适配器：实现、Lean/CPU 门禁与 100 步对照 | 状态：默认 none；Lean、CPU 全量回归、2 步真实数据预检及 100 步 GELU/LIF 对照均完成。 |
| [2026-12-08_c67-lr1-textfront](experiments/2026-12-08_c67-lr1-textfront/README.md) | C67 解冻文本 frontend + new 组 lr=1：几何有限改善，配对与稳定性未通过 | 裁决：不转默认、不扫 lr、不继续拆组延长。 online 文本 rank99 从 2 到 4、query 多样性略恢复，但 target rank99 仍为 2，pooled 仍随机，CE/source 跨窗口/协议不一致，ridge \(R^2<0\)，且 step100 total/grad 高于 C63。 |
| [2026-12-08_c68-reader-q-skip](experiments/2026-12-08_c68-reader-q-skip/README.md) | C68 Reader q 残差反事实：移除 q 捷径损害 CE，配对方向跨 checkpoint 不稳定 | 裁决：不实施 q=0、不训练 q 门控、不扫描 g。 两个 checkpoint 的 own CE 都升高；GELU 两窗口排名/other−own 恶化，LIF 仅 skip32 弱改善而 main 不成立，不能称为稳定配对收益。 |
| [2026-12-08_c69-decoder-fp32](experiments/2026-12-08_c69-decoder-fp32/README.md) | C69 文本 decoder bf16→fp32 精度审计：小候选排序对微小 CE 差高度敏感 | 裁决：后续不得把 32 候选 top1 的 1–2 个样本变化或平均排名的几名差异当作稳定机制效应。 组级 own CE 与较大效应仍可参考；微小 other−own Δ、单行 rank 和 top1 必须同时报告精度敏感性、中位数/离群与跨窗口一致性。无需、也不应据此重跑全部历史实验；关键结论若依赖微小排名，应降级为不确定。 |
| [2026-12-08_c71-train-fit](experiments/2026-12-08_c71-train-fit/README.md) | C71 Flickr train-fit 与原生教师对照：强数据信号存在，学生 train 域 CE 仍随机 | 结论：同一 Flickr train 流上的强 no-mask 原生教师检索达 31–32/32，而学生 train-prefix 32 候选 all-mask top1=0/32、Δ≈+0.00015~0.00039。 数据配对和教师可读性不是主要瓶颈；缺口在学生表征/reader/decoder 的利用或优化。该实验不是逐样本训练记忆测试，也不证明… |
| [2026-12-08_c72-direction-grad](experiments/2026-12-08_c72-direction-grad/README.md) | C72 B=1 双向跨模态梯度审计：共享 core 未见强抵消或 >10× 失衡 | 裁决：按探针预注册工程规则，结果为 AGD_NOT_PRIORITIZED。不支持“共享 core 上两个方向强烈负余弦/极端范数失衡是首要瓶颈”；但不排除其他 step、其他参数组、Adam 更新或 loss 尺度问题。 |
| [2026-12-08_c73-spectral-gradient](experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建。 文本 head 上三项均有与 JEPA/cross 同量级的非零梯度；token_spectral↔recon 在 3/4 样本为中等负余弦，但 escape/higher 与 recon 多数为正，shared-core 上大多数余弦接近 0。该结果不支持直接扫描权重或宣称已找到文本… |
| [2026-12-08_c74-native-layer-readout](experiments/2026-12-08_c74-native-layer-readout/README.md) | C74 学生逐层→强 native 教师线性读出：可拟合但泛化弱，经 head/core 后配对排序衰减 | 裁决：不据此再做普通 pooled 教师方向蒸馏或扫 ridge。 所有层均可拟合 train128，但 held-out \(R^2\) 多为负；教师余弦几何中的双向检索不对称，native/frontend/proj 仍保留部分排序，最终 Z 的行方向明显减弱。负 \(R^2\) 不等于“零信息”，高 train-fit/高 cos 也不等于泛化或… |
| [2026-12-08_c76-c70-modality-dropout](experiments/2026-12-08_c76-c70-modality-dropout/README.md) | C76 C70 目标内容 dropout：ctx/alternate 100 步对照，跨窗口配对未改善 | 裁决：不转默认，C70 保留 DEV；本次 alternate 方案否定作为默认候选。 不是对所有 query dropout、其他数据域或更长训练的普遍否定。 |
| [2026-12-08_c77-c75-j1a-cross-pred-l1](experiments/2026-12-08_c77-c75-j1a-cross-pred-l1/README.md) | C75-J1a cross-prediction masked L1：训练误差下降，但跨窗口配对未改善 | 裁决：不转默认、不扫 L1 权重/mask ratio/ε、不改用平滑 L1/Huber/MSE、不延长。 L1 训练值明显下降，最终图像/文本 rank99=161/62、dead=0；但 pooled 仍约 1/32，CE32 top1≤2/32，第二窗口 context/all-mask 的 other−own 均转负。source16 的弱正信… |
| [2026-12-08_c78-frontend-anchor](experiments/2026-12-08_c78-frontend-anchor/README.md) | C78 frontend 归一化锚残差：早期骤降未被阻止，文本几何部分改善但配对未通过 | — |
| `2026-12-08_c79-stat-mask-predict` | （无标题） | — |
| `2026-12-08_c80-stat-mask-predict` | （无标题） | — |
| [2026-12-08_c80-stat-predictability](experiments/2026-12-08_c80-stat-predictability/README.md) | C80 方案 A 只读预检：低维二阶摘要可拟合但 held-out 泛化弱，长度先验解释主要文本收益 | 裁决：不建议据此进入方案 A 的端到端训练。 图像 held-out 整体不如 train-mean；文本的一些改善可由有效长度 \(N\) 基线解释，context 特征没有稳定的额外泛化收益；能量预测跨窗口/适配器不稳定。该结论只覆盖当前低维投影、ridge 和 100 步 checkpoint，不是信息论上界，也不排除更强非线性/更大 \(r\)… |
| [2026-12-08_c81-offdiag-crosscov](experiments/2026-12-08_c81-offdiag-crosscov/README.md) | C81：LIF 文本 offdiag 新窗口复验与 reader-aligned \(C_{IT}\) 预测 | — |
| [2026-12-08_c82-cross-image-region](experiments/2026-12-08_c82-cross-image-region/README.md) | C82 跨图区域—短语链级检索：学生无身份优势，native 仅有有限弱信号 | 裁决：不实现区域—短语训练目标。 学生 ridge 没有超过 phrase 置换或几何/随机基线；native 教师显示有限的身份优势，但绝对 top1 仅约 8.8%，不能称为可用定位器、跨模态对应或学生可学习性的证明。 |
| [2026-12-08_c83-c75-j1b-rng-paired-final](experiments/2026-12-08_c83-c75-j1b-rng-paired-final/README.md) | C83 / C75-J1b：严格同 RNG 的 ctx+Y_hit cosine vs L1 | 裁决：J1b 未通过。不转默认、不扫权重/mask ratio/ε、不延长。 L1 相对同目标集合 cosine 在全部 8 组 CE 协议中提高 own CE，7/8 组 other−own 配对差均值下降，source16 配对间隔也转弱；pooled 仍约随机，反塌缩指标未恶化。 |
| [2026-12-08_c84-balanced-region](experiments/2026-12-08_c84-balanced-region/README.md) | C84 平衡跨图区域—短语评价与第二窗口：学生出现有限 exact 排序信号，尚非稳定身份对应 | 结论：主同层 phrase 置换对照下，学生 exact 合并 top1/MRR 差值为 +6.90 pp / +0.0406，图像簇95% CI 均为正；但分窗口 CI 均跨0，跨图 donor 粗层不稳，连续首词位置与 other-span 混杂仍在。只能称有限、候选池依赖的排序信号，不能宣称稳定定位、完全的 phrase 身份选择性或训练收益。 |
| [2026-12-08_c85-strict-b1-g1](experiments/2026-12-08_c85-strict-b1-g1/README.md) | C85：真实 Flickr 数据 B=1/g=1 严格单样本更新——有限性通过，配对未改善 | 结论：100 步前向、反向、裁剪、优化器、EMA 与 checkpoint 保存/探针加载均有限完成；没有 OOM/NaN。 未做完整 optimizer-resume 续训验证。pooled、CE、source 与谱指标未显示稳定样本级配对改善，故不改变默认 grad_accum=4、学习率、谱权重或任何损失开关。 |
| [2026-12-08_c86-c85-balanced-region-rep](experiments/2026-12-08_c86-c85-balanced-region-rep/README.md) | C86 第二变体、第三窗口与 target/other 联合平衡：小候选池中出现有限复现 | — |
| [2026-12-08_c87-checkpoint-perf](experiments/2026-12-08_c87-checkpoint-perf/README.md) | C87：0.3B / B=1/g=1 关闭梯度检查点的 20 步性能预检 | — |
| [2026-12-08_c88-seed43-region](experiments/2026-12-08_c88-seed43-region/README.md) | C88：独立 seed43 复现 C66-LIF 的小池 AB region 信号——主层通过，全 phrase 未一致通过 | 结论：预注册 AB 主层在 seed43 单 run 达到有限复现门槛：合并 top1/MRR CI 均高于0，3/3 窗口方向一致。 但全 phrase target-exact 的合并 CI 跨0，宽 people×首词层也跨0；因此只能称“AB 子总体、小候选池的独立 seed 有限复现”，不能称所有 phrase 或完整 grounding 复… |
| [2026-12-08_c89-c87-context-invariance-synonym](experiments/2026-12-08_c89-c87-context-invariance-synonym/README.md) | C89 全 other-span 上下文不变性与同义/异述控制：非劣未通过，新窗口身份效应未复现 | 结论：两 arm 均未通过预注册的“上下文非劣 + mask 后身份保持”标准。不能声称区域—短语对应独立于其他 span 的上下文角色；也不能据此反过来说全部信号已被上下文解释。 |
| [2026-12-08_c90-cross-seed-stability](experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对 donor 的额外增益”在 seed42/43 间几乎不相关。 合并正效应不是单张图像造成，但不能据此宣称学到了稳定、可迁移的 phrase→region 身份对应。 |
| [2026-12-08_c91-spatial-source](experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context 为有限阳性 | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨 arm/窗口/query 的一致空间布局效应。 own-context 在 LIF 两窗口为正且 CI 下界>0，但 GELU 同向点估计的区间跨0，且 own 改变候选间相对分布；因此只能作为 LIF 特异、有限的正确图置换敏感性，不能称跨变体稳定或“破坏空间结构改… |
| [2026-12-08_c92-region-target-jepa](experiments/2026-12-08_c92-region-target-jepa/README.md) | C92：occurrence/chain 区域目标 JEPA 百步验收 | — |
| [2026-12-08_c93-joint-moments](experiments/2026-12-08_c93-joint-moments/README.md) | C93：联合模态向量与 \(C_{IT}\) 独立矩工具 | — |
| [2026-12-08_c94-pooled-cross-moment](experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — |
| [2026-12-08_p0-direction-conflict](experiments/2026-12-08_p0-direction-conflict/README.md) | P0 跨模态方向梯度审计（LIF 复验 + mask 补充）：共享 core 无稳定方向冲突 | 裁决：两臂均为 AGD_NOT_PRIORITIZED。 不启动方向级 AGD，不新增共享/私有专家。下一步优先 P1，但必须先明确 masked L1 使用哪一份 mask；只改距离而不统一 mask 集合不等于 MJEPA 的统一 masked prediction。 |

### 2026-12-07（39）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-07_c15-centered-anchor](experiments/2026-12-07_c15-centered-anchor/README.md) | C15 居中 anchor 余弦：文本局部几何部分改善，但未达秩/配对门槛 | 裁决：文本 PR/rank99 与 mask 响应有部分改善，但 rank99=4、图像 rank99=4、检索 1/32；不转默认。图像同构项预检有梯度，另跑独立 bimodal 单变量扩展，不与其他损失混合。 |
| [2026-12-07_c16-frontend-center](experiments/2026-12-07_c16-frontend-center/README.md) | C16 frontend norm 居中 anchor：低能量相对秩保留，但最终 Z 与配对失败 | 裁决：不转默认、不扫权、不追加图像臂。 它没有恢复最终 Z 能量/rank99，也没有改善检索或候选 CE；“frontend 相对方向仍有秩”不能替代最终表示和配对验收。 |
| [2026-12-07_c17-whitened-anchor](experiments/2026-12-07_c17-whitened-anchor/README.md) | C17 anchor 特征方向白化残差：直接通道未恢复文本秩或跨模态间隔 | 裁决：不转默认、不扫权、不追加图像臂。 C17 raw loss 未下降，文本最终 rank99 仍为 2、pooled 检索仍近随机，候选 CE 没有稳定 own/other 间隔。文本 std/dead 与 PR 有部分改善，但不能据此宣称反塌缩或跨模态对齐成功。 |
| [2026-12-07_c18-frozen-frontend](experiments/2026-12-07_c18-frozen-frontend/README.md) | C18 冻结文本前端：文本秩显著恢复，但图像与样本配对未恢复 | 裁决：文本抗塌缩部分显著改善，保留该默认关闭开关供后续定位；不直接转默认、不宣称对齐成功。 图像仍 rank99=4，pooled 检索约随机，CE own/other 间隔不稳健。下一步只做图像前端冻结的独立单臂，不扫 lr/权重。 |
| [2026-12-07_c19-pc-frozen-both](experiments/2026-12-07_c19-pc-frozen-both/README.md) | C19 高秩双臂冻结 + 对称 pooled 对比：共同余弦升高，正确配对仍不突出 | 裁决：不转默认、不扫温度/权重、不延长、不扩大 B，停止该 pooled 对比路径。 高秩与能量得以保持，但检索仍随机，CE 没有稳定 own/other 间隔。 |
| [2026-12-07_c20-siglip-frozen](experiments/2026-12-07_c20-siglip-frozen/README.md) | C20 冻结 SigLIP 图像前端：图像高秩进一步提高，配对仍未建立 | 裁决：不转默认、不扫权、不延长。 图像秩很高，但 pooled/CE 配对没有稳定改善；只支持“冻结预训练视觉前端可保留很高 token 谱多样性”，不支持“语义对齐已恢复”。 |
| [2026-12-07_c21-cf-siglip-frozen](experiments/2026-12-07_c21-cf-siglip-frozen/README.md) | C21 高秩 SigLIP 冻结 + own/other CE margin：首窗口弱正，第二窗口未复现 | 裁决：不转默认、不扫权重/margin、不追加 full-detach 对照。 第一个 eval 窗口的候选 CE 平均间隔转为正，但第二个窗口未复现，且 top-1/检索仍弱；只能记为不稳定的 reader 局部信号。 |
| [2026-12-07_c22-alternating](experiments/2026-12-07_c22-alternating/README.md) | C22 短程交替优化：未形成稳定样本级对应，单次窗口符号对 mask 随机性敏感 | 裁决：不延长、不扫阶段长度/lr、不转默认 schedule。 各臂保持高秩，但没有跨两个 CE 窗口一致的 own/other 改善，pooled 检索仍随机；未固定 mask RNG 的重复 B 出现不同符号，说明不能把单次 25 步窗口当成稳定机制证据。 |
| [2026-12-07_c24-token-set](experiments/2026-12-07_c24-token-set/README.md) | C24 token-set 检索：高秩 Z 上未发现 pooled 均值掩盖的稳定局部对应 | 裁决：不实现 Chamfer/top-k 训练损失，不扫 k/温度/中心方式，不扩大 B。 raw 与去共模变体均未显示稳定、可迁移的正确配对优势。 |
| [2026-12-07_c25-zero-util](experiments/2026-12-07_c25-zero-util/README.md) | C25 zero-attention source utility：候选 CE 间隔小正，但未形成正确源/检索优势 | 裁决：不转默认、不扫权重/margin、不延长。 两个 eval 窗口的 context other−own 均值均为小正，但 top-1/排名、single-other source16、pooled 检索和 zero−own 没有同步改善；不能把候选平均间隔解释为正确图文对应。 |
| [2026-12-07_c26-allmask-zero-util](experiments/2026-12-07_c26-allmask-zero-util/README.md) | C26 全 mask query：zero utility 增强一般图像源使用，但未建立正确配对 | 裁决：不转默认、不扫权重/margin、不延长。 C25 在 held-out all-mask source16 上明显提高了 zero-attention 惩罚，说明“一般图像 attention 对 CE 的必要性”可以被该目标增强；但 other−own、候选 top-1/排名与 pooled 检索没有正确样本对应改善。源效用 ≠ 配对特异性。 |
| [2026-12-07_c27-allmask-cf](experiments/2026-12-07_c27-allmask-cf/README.md) | C27 全 mask query + other-source CE margin：single-other 方向有限改善，候选选择与检索仍未恢复 | 裁决：不转默认、不扫权重/margin、不延长、不扩大 B。 all-mask source16 的 other−own 均值由 C26 A 的 −0.00290（7/16）变为 C27 的 +0.00190（10/16），是有限的方向性改善；但 main32/skip32 候选 CE 的 other−own 仍全部为负，top-1 最多 2/32，p… |
| [2026-12-07_c28-relation-field](experiments/2026-12-07_c28-relation-field/README.md) | C28 低秩乘性关系 reader：弱正间隔未转化为正确选择，不转默认 | 裁决：不转默认、不扫 K/r/η/lr、不延长、不扩大 B。 λ=1 在四个 CE 模式中 other−own 均为弱正，但 top1 仅 1–3/32、平均排名 12.94–15.50，pooled 随机，source16 仅 8/16 other 更差；λ=0 的首窗口优势未在第二窗口复现。只能记录有限的方向变化，不能宣称配对、grounding… |
| [2026-12-07_c29-reader-fixed4](experiments/2026-12-07_c29-reader-fixed4/README.md) | C29 固定 4 对 reader/decoder 拟合：能记忆但不迁移 | 裁决：通路可以记忆 4 对，但没有 held-out 配对泛化；不据此提出新训练损失、不扫 lr/步数、不延长。 reader+decoder 的严重 held-out CE 恶化还包含 decoder 在 4 条 caption 上过拟合，不能全部归因于 reader。 |
| [2026-12-07_c30-negative-audit](experiments/2026-12-07_c30-negative-audit/README.md) | C30 32 候选负例审计：未发现精确/近重复图文 | 结论：前 32 条 Flickr30k-val 中没有发现精确/近重复 caption，也没有发现字节相同、8×8 aHash 相同或 Hamming 距离 ≤4 的图像对。 因此没有证据把当前 CE/检索接近随机主要归因于这一窗口的明显重复负例；但不能排除语义近似、不同裁剪/压缩、同图其他 caption 或更大窗口中的假负例。 |
| [2026-12-07_c31-text-tower-mask](experiments/2026-12-07_c31-text-tower-mask/README.md) | C31 冻结 SigLIP 文本塔 mask 反事实：小幅 CE 变化，未恢复配对 | — |
| [2026-12-07_c32-reader-isolation](experiments/2026-12-07_c32-reader-isolation/README.md) | C32 reader-only 隔离训练：一般源效用增强，候选配对仍未恢复 | 裁决：不转默认、不延长、不扫 lr/权重。 source16 的 zero-attention 惩罚明显增强，但 32 候选 all-mask 两窗口 other−own 均为负、top1=0，pooled 不变；仍不构成正确配对或检索恢复。 |
| [2026-12-07_c33-train-window-ce](experiments/2026-12-07_c33-train-window-ce/README.md) | C33 train-split 32 候选 CE：分布内弱正间隔，top1 仍低 | — |
| [2026-12-07_c34-native-ridge](experiments/2026-12-07_c34-native-ridge/README.md) | C34 JEPA pooled Z→原生 SigLIP 教师 ridge：高读出余弦，不恢复配对 | 裁决：不进入 pooled ridge/蒸馏扫参。 文本教师读出 cos≈0.93–0.94、图像≈0.77–0.78，但 joint 检索 top1 仅 1–2/32，own−other 小且对 λ/窗口不稳定。 |
| [2026-12-07_c35-gradient-reach](experiments/2026-12-07_c35-gradient-reach/README.md) | C35 cross/recon/JEPA 梯度可达性：cross 非零且量级可比，不支持“零梯度/直接冲突”解释 | 结论：cross 梯度可达，全可训练参数范数与 recon/JEPA 同量级；代表 core 参数上较小，但与 total 的余弦为正。 这不能证明实际 Adam 更新方向或因果，但不支持“cross 完全没梯度”或“与 total 必然冲突”作为首要解释。 |
| [2026-12-07_c36-resume300](experiments/2026-12-07_c36-resume300/README.md) | C36 C27 续训至 step300：一般源依赖继续增强，配对仍未恢复 | 裁决：不再延长、不扫参、不转默认。 main32 context/all-mask 均转为负间隔、top1=1/32，pooled 随机；skip32 all-mask 仅弱正。source16 zero−own 升至 +0.269、14/16，进一步说明一般图像源依赖增强，而非正确样本对应恢复。 |
| [2026-12-07_c37-token-ce-delta](experiments/2026-12-07_c37-token-ce-delta/README.md) | C37 逐目标 token 的 other−own CE：词频/内容词分层无跨窗口稳定信号 | 结论：没有发现可支持加权 CE 的稳定分层。 长内容词、高频词与常见 token 的方向在 skip0/skip32 之间不一致，故不提出词频或词性加权损失，也不进入数学/Lean 实现门禁。 |
| [2026-12-07_c38-train-data-audit](experiments/2026-12-07_c38-train-data-audit/README.md) | C38 训练域与 COCO 同图多 caption 审计 | — |
| [2026-12-07_c39-flickr-only](experiments/2026-12-07_c39-flickr-only/README.md) | C39 Flickr-only 训练对照：COCO 混合域不是主要解释 | 裁决：不转默认、不继续数据域扫参。 Flickr-only 没有改善 held-out 配对，train32 all-mask 反而明显变差；COCO 重复结构是数据审计必须处理的问题，但不足以解释当前 Flickr eval 的失败。 |
| `2026-12-07_c40-frozen-tower-readout` | （无标题） | — |
| [2026-12-07_c41-native-pooling](experiments/2026-12-07_c41-native-pooling/README.md) | C41 原生 SigLIP pooling 模式分离：强配对信号依赖双端原生 pooler | 裁决：只有视觉 vpool 与文本 tpool 同时使用时才出现稳定的候选配对信号；任一换成 token 均值，或只保留文本最后位置 hidden 而不过原生 head，检索都接近随机。 这支持“读出坐标/非线性 head 很重要”的具体判断，但不证明信息论损失、学生不可学习或 token 级对应不存在。 |
| [2026-12-07_c42-native-pool](experiments/2026-12-07_c42-native-pool/README.md) | C42 原生 pooler 逐对余弦保持：教师方向可拟合，但未恢复配对/检索 | 裁决：不转默认、不扫权重/eps、不延长、不扩大 B。 教师余弦在训练窗口明显上升，但 held-out 原 Z pooled 仍为 1/32、1/32，投影后仅 2/32、1/32；候选 CE 间隔只在 3/4 个窗口为正且 top-1≤2/32，source16 的正确 other 方向仍为负。只能称“逐对教师方向拟合取得有限成功，部分 CE 平均… |
| [2026-12-07_c43-mean-residual](experiments/2026-12-07_c43-mean-residual/README.md) | C43 历史均值残差蒸馏：教师残差信号增强，学生拟合有限且未恢复配对 | 裁决：不转默认、不扫 α/λ/eps、不延长、不扩大 B。 教师自身的 train128 均值中心化明显改善候选检索；C43a 的 held-out 残差教师余弦较 C42 提高，C43b 的 CE 四窗口平均间隔均为弱正，但两版 pooled top-1 都≤2/32、CE top-1≤2/32，C43b 原 Z 残差间隔仍为负。source16 s… |
| [2026-12-07_c44-source-path-gain](experiments/2026-12-07_c44-source-path-gain/README.md) | C44 reader 源通路增益与文本 oracle：不是简单的 attention 幅度过弱 | 裁决：不实施 attention/residual 增益，不新增 pooled 或 oracle 蒸馏损失。 pre-LN 正增益被 LayerNorm 基本抵消；post-LN 0.25–4 未形成稳定正确方向；干净文本 oracle 经同一图像 reader 也只有与图像源相近的弱间隔。问题不能简化为“source 幅度不够”或“图像 Z 单独缺信息”。 |
| [2026-12-07_c45-ce-calibration](experiments/2026-12-07_c45-ce-calibration/README.md) | C45 CE 校准、直接文本可读性与逐 token ridge：未发现被难度偏置掩盖的强配对 | 裁决：不把弱 CE 间隔归因于 caption 难度加性偏置，不据此新增校准损失或继续 pooled/线性读出扫参。 最好的 leave-one-target-row-out source 校准单窗口为 top1=4/32、top5=8/32、平均 rank≈12.72（随机基线 rank≈16.5），仍不足以支持样本级配对。直接干净文本 Z 的 de… |
| [2026-12-07_c46-native-token](experiments/2026-12-07_c46-native-token/README.md) | C46 逐 token 原生 hidden 蒸馏：训练方向拟合下降，held-out 可读性与配对均未改善 | 裁决：不转默认、不扫权重/层/λ、不延长、不扩大 B。 训练 token loss 从约 1.010 降至 0.524，训练图像/文本 cos 升至约 0.249/0.675；但 pooled top1 仍为 1/32、1/32，CE top1≤1/32，main32 context 与 skip32 all-mask 的 other−own 为负，s… |
| [2026-12-07_c47-decoder-valid](experiments/2026-12-07_c47-decoder-valid/README.md) | C47 decoder valid 协议审计与 100 步对照（训练进行中，结果待补） | 当前状态：100 步训练与双协议探针完成；不转默认、不扫参、不延长。 开关默认 False，供后续实验显式统一训练/评测协议。 |
| [2026-12-07_dual-siglip-frontend](experiments/2026-12-07_dual-siglip-frontend/README.md) | 双侧冻结 SigLIP 前端：训练拟合改善，但配对与有效秩仍未恢复 | — |
| [2026-12-07_gram0-anchor-ablation](experiments/2026-12-07_gram0-anchor-ablation/README.md) | Gram=0（保留 C7-N）100 步消融：未解除集中或配对失败 | — |
| [2026-12-07_native-pair-data-audit](experiments/2026-12-07_native-pair-data-audit/README.md) | 原生 SigLIP 配对数据与 pad-mask 口径审计 | 结论：没有发现 eval 图文样本错配；但“原生 SigLIP 32/32”与 JEPA 文本前端使用不同的 attention-mask / pooled-readout 契约，不能直接当作同一表示空间的参照。 是否让冻结塔采用原生未 mask 行为是另一个需要数学推导、Lean 边界和训练对照的前端候选，本轮不改默认。 |
| [2026-12-07_otd-dustbin-phasea](experiments/2026-12-07_otd-dustbin-phasea/README.md) | OT-D 双 dustbin 阶段 A：固定代价集合匹配未通过配对门槛 | 状态：只读可行性诊断；未登记 C 编号、未写生产模型推导、未新增 Lean、未修改 reader、未训练。 |
| [2026-12-07_pac-off-ablation](experiments/2026-12-07_pac-off-ablation/README.md) | PAC 包关闭：损失权重与优化器调度同时改变，配对/秩仍未恢复 | — |
| [2026-12-07_separate-core-ablation](experiments/2026-12-07_separate-core-ablation/README.md) | 独立模态 core：未恢复配对，step100 出现任务/谱瞬态 | — |
| [2026-12-07_text-information-path](experiments/2026-12-07_text-information-path/README.md) | 文本信息通路分阶段诊断：冻结塔有响应，压缩发生在 projection 之后 | 裁决：不提出 pooled 关系蒸馏或 C16 图像→文本关系损失。 文本 online/target 仍保留部分粗粒度语义关系，但图像 online/anchor 与这些关系几乎无关；仅匹配文本侧关系不能给图像提供正确配对方向，小窗口关系矩阵还会引入假负例与共同位置/长度因素。上述是 64 个 eval 样本的描述性证据，不排除非线性关系、token… |

### 2026-12-06（40）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-06_amplifier-ablation](experiments/2026-12-06_amplifier-ablation/README.md) | 单因子放大器消融：只关 higher 或只关 gauss | — |
| [2026-12-06_b1-spectral-spikes](experiments/2026-12-06_b1-spectral-spikes/README.md) | B=1/g=4 谱势/高阶尖峰归因（进行中） | — |
| [2026-12-06_c10-preflight](experiments/2026-12-06_c10-preflight/README.md) | C10 弱方向地板：精确秩 1 梯度边界与 E1 GPU 预检否决 | — |
| [2026-12-06_c11-mid-cos](experiments/2026-12-06_c11-mid-cos/README.md) | C11 中间 frontend block5 余弦锚：训练稳定，但最终秩与配对未改善 | — |
| [2026-12-06_c12-token-center](experiments/2026-12-06_c12-token-center/README.md) | C12 SSM 预归一化共模插值：λ0.25 未通过联合验收，不继续扫 λ | 裁决：图像相对秩有部分改善，但绝对能量/死亡维度、文本 rank99 与检索未达标；不转默认、不增大 λ、不延长同一 30 步配方。 |
| [2026-12-06_c13-direct-context](experiments/2026-12-06_c13-direct-context/README.md) | C13 context→target 直接余弦：损失下降，但 mask 不敏感性与配对未改善 | 裁决：不转默认、不扫更大权重、不延长同一配方。直接项确实从 0.550 降到 0.047，但 clean–masked 文本余弦仍约 0.9998，held-out 能量—秩—检索门槛均未通过；只能声称拟合了辅助同向目标，不能声称恢复了被掩输入信息或跨模态样本对应。 |
| [2026-12-06_c14-context-reconstruction](experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文，谱与检索未改善 | 裁决：不转默认、不扫权重、不延长同一配方。图像 masked MSE 与文本 CE 在训练窗明显下降，但 held-out 图像 PR/rank99=1.104/4、文本=1.226/2、检索 1/32；全 mask 对照中文本 logits 与正常 context 仅有 bf16 量化级差异，说明该辅助任务主要拟合位置/词表先验，而非利用可见文本内容… |
| [2026-12-06_c7-rank-targets](experiments/2026-12-06_c7-rank-targets/README.md) | C7 + 尺度匹配 rank-adaptive 谱：先测 \(r,T_{a,r},\alpha\)，再定 \(\eta\) | — |
| [2026-12-06_c8-e0-control](experiments/2026-12-06_c8-e0-control/README.md) | C8-E0 同开关对照：C7-N 提高图像能量，但进一步集中方向；两臂均未通过联合验收 | — |
| [2026-12-06_c8-e1-c7n](experiments/2026-12-06_c8-e1-c7n/README.md) | C8-E1：C7-N 单因子 30 步——局部能量恢复，但秩集中与能量尖峰未通过 | 状态：E1 已完成；不进入 E2，不转默认；无 held-out GPU 探针 |
| [2026-12-06_c8-g1-gradient](experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — |
| `2026-12-06_c8-g2-pr-gradient` | （无标题） | — |
| [2026-12-06_c8-g3-no-psivar](experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱；关闭与 C7-N 反向的 psi_var/h_var 后，方向集中仍未改善。停止继续叠加 C7-N/psi 消融，转向直接谱形/弱方向目标。 |
| [2026-12-06_c9-e1-spectral](experiments/2026-12-06_c9-e1-spectral/README.md) | C9-E1：在 C7-N 能量恢复背景上增加 top-r 锚谱插值（预注册） | 状态：COMPLETED / 未通过联合验收，不转默认；含 step17 大幅梯度瞬态 |
| [2026-12-06_centered-anchor-audit](experiments/2026-12-06_centered-anchor-audit/README.md) | C7 只读逐序列锚审计 | 结论：在本次 64 个样本（32 held-out + 32 train，每样本图像/文本各一条序列，共 128 个模态序列）上，C7 的“锚非恒定、\(N_g\ge2\)、可计算居中几何”前提通过；未发现单 token、空有效序列、mask 不一致或锚精确恒定。该结果不证明锚语义正确、逐维谱达到健康标准、参数梯度非零或 C7 训练有效。 |
| [2026-12-06_centered-anchor-feasibility](experiments/2026-12-06_centered-anchor-feasibility/README.md) | C7 居中冻结锚几何保持：数学门禁与可行性报告 | 结论：有限代数与表示空间方向导数的 Lean 门禁已通过；机制在数学上可实现，但尚未接入训练、尚未做 CPU/GPU/远程训练验证，不能据此声称能恢复有效秩、稳定小 batch 训练或建立跨模态对齐。 |
| [2026-12-06_centered-cross-pred](experiments/2026-12-06_centered-cross-pred/README.md) | 序列内中心化 cross-prediction：双 seed 短训与预训练检索参照 | — |
| [2026-12-06_correlation-spectrum](experiments/2026-12-06_correlation-spectrum/README.md) | 活跃维相关谱：逐维去相关的短程实验 | — |
| [2026-12-06_fixed-pair-memorization](experiments/2026-12-06_fixed-pair-memorization/README.md) | 固定 4 对重复训练：四种配置都未建立样本级对应 | 裁决：四臂都没有在重复 100 步的 4 对上得到可靠 4/4 对应，held-out 也没有配对收益；两个 PC-only 都伴随图像能量近零与大量死亡维。严格无 PSI 对照确认该失败不是残余 PSI 损失造成，但仍不能排除其他实现/优化/数据因素。 |
| [2026-12-06_frontend-information-loss](experiments/2026-12-06_frontend-information-loss/README.md) | 前端信息保留定位：attention→首个 SSM→head/core 的逐层谱证据 | — |
| [2026-12-06_frontend-reader-audit](experiments/2026-12-06_frontend-reader-audit/README.md) | Reader 更新、数据配对与 SigLIP-2 前端审计 | — |
| [2026-12-06_frozen-token-anchor](experiments/2026-12-06_frozen-token-anchor/README.md) | 逐 token 冻结锚回归 C6：幅度部分维持，但未恢复多样性或配对 | — |
| [2026-12-06_grad-attribution](experiments/2026-12-06_grad-attribution/README.md) | 逐损失梯度归因：B=1/g=4 谱势尖峰的放大位置 | — |
| [2026-12-06_gradient-balance](experiments/2026-12-06_gradient-balance/README.md) | 损失梯度平衡与 recon 降权：100/200 步诊断 | — |
| [2026-12-06_jepa-only-mechanism](experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — |
| [2026-12-06_llada-wte-init](experiments/2026-12-06_llada-wte-init/README.md) | LLaDA wte 低秩初始化：同形状迁移实验 | — |
| [2026-12-06_lower-spectral](experiments/2026-12-06_lower-spectral/README.md) | 单边低谱势 `lower`：30 步短程对照（未通过） | — |
| [2026-12-06_lr-schedule](experiments/2026-12-06_lr-schedule/README.md) | PAC shared 学习率消融：`pac_z_lr_scale=1.0` | — |
| [2026-12-06_min-pr-hinge](experiments/2026-12-06_min-pr-hinge/README.md) | 最小参与比铰链 `mpr`：相对秩上升但绝对能量崩塌（A1 否决） | — |
| [2026-12-06_nocrossrec-frontend-mechanism](experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md) | Recon=0 + Cross=0：前端集中仍存在 | — |
| [2026-12-06_optimizer-update](experiments/2026-12-06_optimizer-update/README.md) | 实际 optimizer 更新诊断：梯度范数不等于更新量 | — |
| [2026-12-06_paired-contrast](experiments/2026-12-06_paired-contrast/README.md) | 配对 masked-mean 对称对比：0.3B / B=1,g=4 / 100 步 | — |
| [2026-12-06_query-context](experiments/2026-12-06_query-context/README.md) | Query 可见上下文对照：target-mask vs 全 mask | — |
| [2026-12-06_recon0-frontend-mechanism](experiments/2026-12-06_recon0-frontend-mechanism/README.md) | Recon=0 前端机制消融：recon 不是集中的必要驱动 | — |
| [2026-12-06_siglip-text-frontend](experiments/2026-12-06_siglip-text-frontend/README.md) | SigLIP 文本前端三臂对照：词表、预训练塔与小 batch 对齐 | 结论：没有建立样本级跨模态对齐收益，也没有看到文本反塌缩改善；text_frontend 保持默认 "patch"，不转为默认配置。 |
| [2026-12-06_teacher-grounding-health](experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — |
| [2026-12-06_teacher-predictability](experiments/2026-12-06_teacher-predictability/README.md) | Student pooled Z → SigLIP 教师：线性可预测性与配对排序探针 | — |
| [2026-12-06_trace-norm-spectrum](experiments/2026-12-06_trace-norm-spectrum/README.md) | 迹归一化谱势：梯度尺度、谱形状与配对边界 | — |
| [2026-12-06_update-response](experiments/2026-12-06_update-response/README.md) | 文本 JEPA 反转定位与新模态 lr 对照：更新响应、路径和梯度诊断 | 裁决：文本任务拟合和短期稳定性明显改善，但没有样本级跨模态对应或有效秩恢复。不得把 JEPA cos 接近 1 解释为语义对齐。 |
| [2026-12-06_within-sequence](experiments/2026-12-06_within-sequence/README.md) | 序列内 rank-adaptive 谱 `token_within_weight=0.3`：30 步对照 | — |

### 2026-12-05（9）

| 实验 | 标题/简报 | README 首条状态/裁决 |
|---|---|---|
| [2026-12-05_counterfactual-source](experiments/2026-12-05_counterfactual-source/README.md) | Other-source 反事实 CE 排序：stop-grad 与完整差分对照 | — |
| [2026-12-05_cross-text-allmask](experiments/2026-12-05_cross-text-allmask/README.md) | 跨模态 query 去捷径：CE / cross_pred 全 mask 短程对照 | — |
| [2026-12-05_dense-cross-ce](experiments/2026-12-05_dense-cross-ce/README.md) | 修复非零 pad + dense 跨模态 CE：0.3B / B=1,g=4 / 100 步对照 | — |
| [2026-12-05_flickr-paired-data](experiments/2026-12-05_flickr-paired-data/README.md) | Flickr/COCO 配对数据消融与读取容量诊断 | 结论：在纯 Flickr 配对 eval 上，换图对 CE 的平均影响仍只有约 0.0014–0.0018 nats/token，方向略支持 own，但远小于单样本波动，计数接近对半。不能再把此前的近零结果完全归因于 ImageNet/Flickr 混合。zero-attention 的平均 CE 略微上升，但这不证明样本特异对应；它可能只反映共同图像… |
| [2026-12-05_mbar-position-q](experiments/2026-12-05_mbar-position-q/README.md) | M̄ 序列 W/G 与内容位置 q 诊断：短程验证报告 | — |
| `2026-12-05_mbar-wg-b1g4-g8` | （无标题） | — |
| [2026-12-05_paired-hsic](experiments/2026-12-05_paired-hsic/README.md) | 配对 HSIC 短程实验：高/低权重与置换检验 | — |
| [2026-12-05_position-spectral](experiments/2026-12-05_position-spectral/README.md) | 内容位置 pooled 谱实验：0.3B / B=1,g=4 / 100 步 | — |
| [2026-12-05_source-path-diagnosis](experiments/2026-12-05_source-path-diagnosis/README.md) | Source-path 诊断：Z/V、注意力、reader 与 logits 的样本差异 | — |
<a id="arch-implementation-hypotheses"></a>
## 4. 架构实现假设与待验证细节（自 Architecture.md 迁移）

> 本节收纳从 Architecture.md 迁出的“如何实现 / 如何验收”细节。它们只是候选实现假设与方法记录，**未必正确、需要在实验中检验**；Architecture.md 只保留目标形态与高层设计原则，不再把实现细节写成架构约束。相关实验证据与现状见 §0、§1 与 `experiments/`。

<a id="alignment-verification-hypotheses"></a>
### 4.1 对齐、表示、可消费性的验收假设

- **三类目标分开验收（候选原则）**：对齐（跨模态语义关系是否有稳定可比较度量）、表示（共享 \(Z\) 是否保留任务内容、几何是否健康、优化是否稳定）、可消费性（decoder 或任务头是否真正使用共享 \(Z\) 的样本级信息）。三者互不蕴含；低损失、方差健康、低秩修复或谱健康不能单独证明对齐；能线性读出或检索不等于下游可消费。
- **单一指标不能替代跨层验证**：对齐既可以由训练目标塑造，也可以由结构、外部语义接口或后处理标定提供，具体路径应由实验决定，不在架构层固定。`Experiments.md §0` 记录了当前统一读数下的经验判断（含结构对齐、损失侧机制、tap 口径错配等），它们仍是待验证/可修正的实验结论。
- **语义接口线与表示学习线（候选分工）**：语义接口线提供稳定的跨模态语义度量、检索与记忆接口，服务评估、外部记忆与任务读取，可为只读结构/外部教师读出，不干预生成主路径；表示学习线在连续共享 \(Z\) 上学习内容、关系与动力学，由记忆系统作为训练指南针辅助在线训练。两条线共享连续 \(Z\) 接口与验收纪律，不要求由同一组损失/参数同时完成，也不得互相外推收益。
- **读出与训练解耦（候选实现约束）**：语义检索、教师读出、记忆读出、教师 bank / 样本级评测建议作为独立、只读、可关闭接口；不得进入 JEPA 目标、reader、decoder 或 Flow，也不得绕过 \(Z\)-only 边界。具体候选（语义锚定、教师帧+CSLS、声明式读出路由、坐标保护等）见 §0/§1.5；它们不是架构承诺。
- **口径一致（实验假设）**：训练损失作用的对象与评测读出的对象必须一致（例如 pooled 损失所用 tap 与导出/评测 tap 必须同源），否则阴性与阳性都只在该口径内成立，不能外推。仪器错配的发现与复核实验见 §0 与 §1.5。

<a id="multimodal-access-hypotheses"></a>
### 4.2 模态接入、厚接口与记忆系统的实现假设

- **变长接入与训练路径**：新模态需要自己的编码器、变长接口、有效位置协议、共同维度投影，以及与已有 \(Z\) 或任务相连的训练目标；可先冻结已有共享核心训练新接口，再做受限联合微调并混合旧通道数据。
- **对齐资源必须有数据支持**：模态之间没有配对、同步、外部教师、冻结动力学或共同任务时，不能假定自动共享坐标系；没有数据支持的分量应标记为未校准，不能用“接口可运行”或 loss 下降代替语义对齐。细节见 [DEV §2.15](math/dev.md#sec-2.15)。
- **新模态接入隔离（候选操作假设）**：旧 query 默认不自动订阅新源；新模态接入或旧模态退役时，旧路径的输入、位置、时间和版本语义保持稳定；缺失、无效、未到时间、版本不匹配与检索为空分别表达，不把缺失当成 pad 内容；共享核心的更新方式（冻结、适配器、受限联合微调）由数据与遗忘代价决定。
- **记忆系统（在线训练指南针）假设**：观察 Z、轨迹与健康统计，维护统计、健康证据、参考锚点与必要历史；把统计与健康状态转化为训练侧方向信号（损失/正则调节、课程、门控建议、参考目标或健康约束），帮助在线训练避开塌缩、共模、漂移与样本不足区域；不直接改写 Z、不是预测—反馈闭环的一环、不向 decoder 提供内容。可选承载语义关系/版本化参考记忆：参考锚点与命名空间可版本化，新增模态不改变旧坐标；有配对/同步/任务反馈时做跨模态校准，无配对流只做模态内学习与接入；不得泄漏到 JEPA 目标或 decoder 旁路。
- **自反馈的两个层级（候选实现解释）**：预测动作重编码后重新进入 \(Z\) 展开是内部闭环；真实执行后的新观测/结果经 encoder 写入 \(Z\) 是外部硬反馈。软自洽或重编码本身不证明现实预测正确或闭环稳定。
- **条件与元数据隔离**：目标位置编号、valid/mask、长度、时间、噪声尺度、采样随机性、方向控制等作为非内容条件输入，不能成为源编码器私有特征或干净答案旁路。

<a id="memory-anticollapse-hypotheses"></a>
### 4.3 记忆统计、反塌缩与健康判定的实现细节

- **记忆内容候选**：各模态/观察点的有限阶统计（均值、协方差、高阶矩、有效计数）；健康证据（能量、方差、有效秩、共模、漂移、塌缩风险、缺失/无效状态）；参考锚点/校准/目标状态；可选训练历史/经验（需明确无偏性、陈旧性与假负例边界）。
- **统计口径（候选）**：按“模态 × 观察点”维护；统计单位可为有效 token 行、序列、事件或样本，必须与目标定义一致并明确有效样本数；支持窗口、跨 step 慢/快 EMA 与可选校准；说明可估计边界、detach 范围与恢复语义。有限样本矩不等于总体分布/时间联合律/跨模态联合语义；跨模态混合边际统计不能替代逐模态健康，也不能恢复跨模态对应。
- **伪健康与旁路**：只更新历史统计而不产生有效梯度、或只有辅助头健康而序列内 Z 塌缩都不允许；有效样本不足、秩亏或统计不可估计时应显式旁路或标 INVALID，不能把人为常数当信号。
- **反塌缩机制分层候选**：token/序列几何与谱约束；方差/escape 推离；边际高阶矩；均匀性/排斥；冻结锚与 Gram 约束；score/DSM；算子正则；记忆系统统计；可选样本级对比/记忆分支（队列是历史 replay，有陈旧与假负例边界）。各自边界见下：小样本秩亏不能当训练失败；逃逸项是放大器不构成塌缩排除证明；高阶矩只覆盖边际；零向量/非有限值/样本不足须标 INVALID；锚不证明语义正确；score/DSM 不排除常数解；算子正则不能压掉需保留信息。
- **健康判定协议**：必须区分 PASS、FAIL、INVALID、SKIP；必需证据缺失/样本不足/零迹/零向量/非有限值/未知状态不能算 PASS；非必需未启用可 SKIP 但显式要求不可跳过；各模态分别判定，不用跨模态平均掩盖单侧失败；单 batch/短窗口结论范围受限，不能把 token 数当独立样本数；损失为零、余弦高或二阶矩健康不能单独证明对齐/信息完整/泛化；反塌缩必须与重建/JEPA/检索/生成等能力同报；评测口径必须一致。

<a id="architecture-mechanism-hypotheses"></a>
### 4.4 目标信息流与模块机制的实现假设

- **长度脱锚实现**：前端把各模态长度、位置与有效位写入共同 \(Z\)；源 token 携带 valid；目标 query 可使用与源不同的长度与位置编号；源 pad 不进入 attention key/value、损失分母、统计或可选 readout；当前实现主要覆盖每行一条序列、定长张量 + 逐样本有效位 + 文本长度变化，packing / 段身份 / 段间隔离 / SSM 段首重置 / 逐段统计仍是待实现项。
- **厚接口与共享核心分配**：模态前端负责信号特有 tokenization、局部结构与位置处理并投影到共同 \(Z\)；共享核心在 \(d\) 维 \(Z\) 上处理通用关系计算；解码器不能读取前端 hidden 或其他非 Z 输出；前端宽度与 Z 维度、核心深度可配置解耦，参数/显存/迁移代价决定厚度分配；独立主干只作为结构问题对照，不预设为默认。
- **去池化**：样本级池化不作为对齐/JEPA/PSCO/Flow/解码的前置压缩；Z 在任务与轨迹中保持 token 级与有效位；若未来证据表明全局 readout 必要，再以显式可关闭分支加入并复核统计口径与小 batch 可估计性。
- **JEPA / 预测与目标**：JEPA 从上下文预测目标模态潜在表示，目标侧 stop-gradient；共享预测器让图文路径梯度共享，但不自动证明正迁移、梯度一致或收敛更快；条件预测不得让干净目标 token 经干净 Z、上下文编码或 skip 泄漏答案；自重建、跨模态条件预测与任务目标分开核算。
- **PSCO 算子（候选实现）**：从每个目标 token 自身状态与有效位推断条件，产生受谱夹层约束的逐维收缩系数、偏移与可选门控；瞬态段少量串行更新并可加非线性残差；渐近段在固定系数下多步仿射递推并关联扫描；谱夹层只保证固定系数线性骨架稳定，不自动推出状态依赖/非线性/反馈耦合系统的全局收敛；中间状态、滚动重规划、DEQ 反向与完整自反馈闭环为后续设计。
- **解码器 / Flow / score（候选实现）**：重建与生成统一为“Z 轨迹 + 同一目标解码器”；解码器只读共同 Z 及同维派生状态；Flow 时间与 DSM 噪声尺度使用独立条件编码；条件 Flow/score 通过共同 Z 源 token K/V 与目标 query cross-attention 注入条件；条件均值回归、数值积分和子空间投影不保证采样端点落在真实可解码流形，端点可解码性与生成质量需单独验证；图像输出空间 patch flow 等是实验分支，不是默认架构承诺。
- **语义读出接口（候选实现）**：语义读出接口只读、可关闭；语义可来自固定结构、外部教师或后处理标定；读出接口的对齐不代表 encoder 自身学会对齐；标定、版本与失效状态由接口合同管理，不得绕过 Z-only 解码边界。
- **记忆系统与统计面**：不是主数据流一级、不压缩/丢弃 token、不直接向 decoder 提供内容；观察编码器输出、关系核心、算子状态与轨迹等观察点；维护可合并统计、健康证据、参考与必要历史，为在线训练提供方向/课程/门控指导。

<a id="training-recovery-scale-hypotheses"></a>
### 4.5 训练组织、恢复与规模实现细节

- **小 batch 与梯度累积**：在线路径默认 B=1；显存/延迟/独立性允许时可使用 B>1；有效 batch 为 B·g·world_size，但连续轨迹/相邻帧会降低有效独立样本量；改变 B/g/world_size 需重新核对学习率、损失尺度、窗口统计与梯度噪声；不能把增大 batch 当修复伪统计量、异常梯度、错误 mask 或课程错误的唯一手段；g=1 可作实验但不宣称所有跨样本统计可估计或训练稳定。
- **调度与课程**：学习率、损失权重、课程、PAC、S1/S2/S3/S4/Flow 等是优化/调度假设，不是收敛定理；S2 曾为兼容标签；动态门控可保证状态机安全但不证明识别真实平稳；旧课程阶段顺序不是收敛必要条件。
- **保存恢复与持续学习**：保存/恢复模型、EMA/目标、冻结锚、优化器、归一化与记忆系统状态（统计、健康证据、参考与必要历史）、课程进度与随机状态；数据流式游标不能由 RNG 精确恢复；旧 checkpoint 只保留代码显式支持的迁移，不承诺旧优化器/RNG/课程/输出逐位复现；跨 step 陈旧记忆与历史统计需处理分布漂移。
- **规模与 GPU 实现**：CPU 冒烟档（小参数、分钟级、纯 CPU 可运行）；GPU 真实数据档（0.3B–7B，成熟 attention/SDPA/bf16/AMP/梯度检查点/`torch.compile`/可选融合扫描内核）；大规模验证档（同时扩大数据与模型，测 throughput/显存/数据瓶颈/收益拐点）；性能优化与对齐/反塌缩变量分开测量。
- **验证原则**：所有能力以 held-out 数据、独立数据流与真实任务指标验收，不能以训练集拟合/单窗口/单一指标代替；验证模型内部健康（有效位、token 几何、能量、梯度、保存恢复）、跨模态可消费性与下游任务；至少覆盖单样本严格/累积更新与保存恢复，云端大 batch 只作冷启动/诊断；数学/Lean/实验门禁与未过门禁保持实验状态，具体细节见实验目录与数学文档。

<a id="multimodal-extension-hypotheses"></a>
### 4.6 多模态扩展、自适应接入与槽位候选细节

- **目标能力候选**：任意模态通过自己的编码器和 Z 投影接入；支持变长 encoder 接入；新模态通过额外 encoder 和 decoder 接入，只需少量训练加 Z 对齐即可融入；每模态有私有部分与共享部分，对应厚接口 + 共享主干；不要求 O(K²) 两两模态结构。
- **接入与路由候选**：query 长度与 source 长度独立，支持每样本不同有效长度与缺失；新增模态不自动改变旧 query 的输入、位置、时间与版本语义；多源读取可按模态内归一化 + 模态级门控避免新源 token 数量稀释旧权重；新增/移除/热备等生命周期先做元数据规划与校验，不默认接入前向。
- **缺失与无配对语义**：缺失、无效、时间未到、版本拒绝、检索为空等状态分别表达；无配对数据流不宣称跨模态对齐，有配对/同步/动作结果/任务数据时才能建立对应；无法校准的分量标记未校准。
- **自适应槽位候选**：若引入自适应槽位/事件读出，完整 token Z 仍服务 JEPA、局部解码与覆盖回退；槽位只作事件读出、检索、记忆接口，不成为唯一信息瓶颈；候选 query 生成槽位、离散保留/top-k/阈值和 slot_valid 分离；需定义覆盖回退、容量上限、B=1 可估计性、训练/推理一致与保存恢复；重构覆盖、任务充分性、语义对齐分别验收。
- **门禁候选**：固定表示信息门、固定小集拟合与未见流泛化、token/序列反塌缩与稳定性、小 batch（B=1/g=1 与 g=4）保存恢复、非图文模态接口验证 G1–G5；未通过前不进入默认模型/训练。详细推导与候选 A/B/C（联合事件部分视图、条件分布/Flow、局部软对应）见 [DEV §2.15](math/dev.md#sec-2.15) 与 `adaptive_mutlimodal` 历史版本（已并入后在本文留档）。

<a id="adaptive-multimodal-draft-migrated"></a>
### 4.7 自适应多模态设计草案（自 Architecture.md / adaptive_mutlimodal.md 迁出留档）

> 本节保留此前并入 Architecture.md 的自适应多模态草案细节；它们不是现行架构或实施授权，保持 HOLD，需要在实验中验证后方可恢复实现。完整数学推导见 [DEV §2.15](math/dev.md#sec-2.15)。

- **HOLD 原因（2026-12-11）**：同模态身份可读、跨模态配对身份弱；学习目标可拟合但不转化为共享 Z 的可检索身份；教师 token 与最终 pooler 不同层几何；池化可能先丢身份；反塌缩不能只看投影头/pooled 方差；几何健康不等于配对身份；小数据预算下短程阴性不能无限外推。
- **当前“变长”边界（草案创建时）**：
  - 文本有效长度：`ids != pad_id` 生成 `[B,L]` valid；内容位置、self-attention key mask、SSM pad 隔离和损失分母已处理；
  - 图像 token 数：预处理通常统一 resize 到 `image_size`，非每样本任意分辨率；JEPA mask token 仍为 valid；
  - 图文长度解耦：文本长度与图像 patch 数可不同，reader 的 query/source 长度也可不同；
  - 每样本不同图像网格：SigLIP2 `spatial_shapes` 由同一 `gh,gw` 扩展到 batch，尚无通用协议；
  - ragged/packing：尚未完整支持；`position_ids` 不是 `segment_id`，缺少段间 attention 隔离、SSM 段首重置、逐段位置与逐段统计；
  - 样本级池化：`SampleAttentionPool` 主要服务样本级读出/对比，完整 token Z 仍服务 JEPA、reader、decoder；
  - 空 source：`CrossModalReader` 临时允许安全 key 以避免 softmax NaN，随后把整个 reader 输出置零；不是只清零消息并保留 query 残差。
  - 表述边界：“支持变长”仅指定长张量 + 逐样本有效位 + 文本长度变化，不表示已支持任意分辨率、任意 packing 或全模态流式事件。
- **目标形态**：厚模态接口 + 连续 Z + 共享关系/动力学核心 + 模态专用输出；任何模态可通过自己的编码器和 Z 投影接入；query/source 长度独立；缺失/无效/未来/错版记忆显式隔离；不引入 O(K²) 两两 reader；对齐、反塌缩和局部对应可由配对、同步、结果或任务数据训练。架构不自动保证 Z 保留任务信息、无配对可辨识实例对应、attention 选择正确对象、跨模态坐标一致、新增源不干扰旧模态、槽位/重构/高 PR 等价语义对齐、任意模态正迁移。
- **路由候选**：
  - **R0 旧 query 默认不订阅新源**：为每个 query 配置 source 白名单 \(\mathcal A_q\)，\(\widetilde v_{q,j}=v_j\,\mathbf 1[m_j\in\mathcal A_q]\,\operatorname{admit}(p_q,k_j)\)。新增模态时不自动加入旧 query；旧 token 顺序/位置/时间/版本保持；若要旧函数严格不变，还须冻结旧 reader、共享 core、Norm、预测器和 EMA/优化器更新，不能只冻结 encoder。
  - **R1 多源 query 使用模态内归一化与模态级门控**：每模态先独立聚合 \(r_{q,m}=\sum_{j\in\mathcal S_{q,m}}\alpha_{q,m,j}W_{V,m}z_j^m,\ \sum_j\alpha=1\)，再组合 \(r_q=\sum_m\gamma_{q,m}W_{O,m}r_{q,m},\ \gamma\ge0,\sum_m\gamma=1\)，避免新增模态 token 数直接稀释旧模态 softmax。
  - **R2 旧 query 可选独立零门控 Adapter**：\(F_q=F_q^{(0)}+g_\beta A_\phi,\ g_\beta=\gamma_{\max}\tanh\beta,\ \beta=0\) 初始化；仅当 \(A_\phi\ne0\) 且上游损失梯度非零时门控才有学习信号。
  - **R3 缺失模态协议**：分别记录不存在、全 padding、时间未到、版本拒绝和检索为空；新 query 可采用 query-only 或旧模态回退并保留 query 残差；旧 query 保持原空源语义；DDP 冻结必须在梯度归约前。
- **自适应槽位候选**：
  - 完整 token 与槽位双轨保留：`Z tokens [B,Lmax,d]+token_valid`、`candidates [B,Mmax,d]`、`slots [B,Mmax,d]+slot_valid`；每样本有效槽位数 K_b 可不同但不立即引入动态 shape；完整 token Z 继续服务 JEPA、局部解码与覆盖回退；槽位只作事件读出、检索和记忆接口，不成为唯一信息瓶颈。
  - 可学习 query 生成候选：\(\alpha_{r,j}=v_j\exp s_{r,j}/\sum_\ell v_\ell\exp s_{r,\ell}\)，\(c_r=W_O\sum_j\alpha_{r,j}W_Vz_j\)；只有样本级配对时不预设每个槽位对应某个词或区域。
  - 离散保留与训练—推理一致：候选计算与 top-k/阈值选择分离；用注意力质量/使用度/重复度/覆盖残差决定保留；`slot_valid` 排除未保留槽位；训练后期模拟推理 K_b 或 slot dropout；top-k/排序不可微，不能声称离散选择通过梯度学习；B=1 时不用 batch 内槽位方差，可用逐样本覆盖/注意力熵/重构误差/跨 step EMA 并恢复。
  - 覆盖回退与任务充分性：若槽位承担通用 Z 记忆，可从保留槽位重建 token 并相对逐样本 masked-mean 基线计算误差；达 K_max 不达标标 `capacity_cap`，回退完整 token reader 或增大容量；区分重构覆盖、任务充分性（预测 Y 的 held-out 风险）、语义对齐（跨模态可迁移/检索/预测关系）。
- **一般性方案必须先回答的问题**：信息位于哪里；以什么统计单位对齐；B=1 下如何有定义；如何同时防止序列内塌缩；如何避免共模捷径；如何区分记忆与泛化；如何区分几何修复与对齐修复；需要多少配对预算。
- **候选筛选标准**：不依赖图文专属教师；只要求统一接口；P/U 轨边界清楚；小 batch 友善；反塌缩作用于共享内容表示而非仅辅助头；GPU 友善；失败可诊断；成本按实际 token 数报告。
- **不应直接重复的方向**：扫描 Gram/CPD/TMRD/对比/锚点/谱/能量项权重；继续延长已否定的 100 步同族配方或扩大 B；把 pooled 对比头的 VICReg/方差改善当 Z 反塌缩；用随机/固定 JL、白化、低秩头或纯 PR 提升替代身份对齐；重复无配对 k-means 关系签名、CCA/Procrustes 已否定投影；只清 Adam 动量/调 lr/换优化器/改损失符号；无 segment mask 和段首状态重置直接启用 packing；把教师 pooler 确定性接入或只读读出接口说成 encoder 已学会跨模态对齐。
- **恢复修改的门禁（G1–G5）**：G1 数学与 Lean（输入/目标/统计单位/有效样本数/信息前提，非空/空集/mask/梯度零点/反塌缩零集/跨 step 估计/冻结范围核心命题）；G2 固定表示信息门（冻结 checkpoint 从 token/pooled/中间层 Z 读取目标属性或配对身份，比较完整 Z/槽位/均值/已有投影）；G3 固定集优化与未见流泛化（own/all-cell CE、margin、rank、top1、多正例，两窗口/bootstrap/CI，预登记配对预算）；G4 反塌缩与稳定性（token/序列能量、std、PR/rank、dead、target/pred RMS、梯度；排除常数/低秩/单模态主导/序列内共享常数解；B=1/g=1 与 g=4 前向反向裁剪保存恢复；反塌缩项不能被压制数量级）；G5 全模态迁移（至少一个非图文模态，优先动作—结果/时间同步传感器事件；不用图文教师 pooler；新模态只加 encoder/adapter/decoder；旧 query 路由隔离/旧参数冻结；报告 B=1/g=4 显存/步时/缺失/恢复/下游；U 轨不用跨模态 top1 当对齐证据）。
- **当前裁决与候选（2026-12-11/16）**：尚未找到在本仓库通过固定集、held-out、token 反塌缩和 B=1/g=4 验证的一般性方案，保持 HOLD；候选 A（联合事件部分视图预测 + 内容级非塌缩，target 走 stop-gradient/EMA，modality dropout，私有重建路径，innovation 保持项，先固定 checkpoint 做证伪实验）；候选 B（条件分布/Flow 预测 \(p_\psi(Z_1\mid Z_0=t,Z_{\rm src})\) 替代单点配对回归；仓库 `conditional_flow_loss` 与 `VelocityField.cond_reader` 当前按冻结目标潜变量训练、`flow_in_pretrain=False`，接回 encoder 需重定 detach/EMA/目标/权重/resume；先做只读前置门）；候选 C（事件级 + 局部 token 软对应，当前 phrase-box/oracle 与区域 ridge 证据不稳，仅备选）。停止与升级规则：只降 own CE/cos、只提 head 方差或只拟合训练窗口不升级；依赖大 batch 负样本/图文专属教师/固定 token 下标/全量重排不能称通用能力；达预算仍不优于均值/置换基线即停，不扫权重/温度/队列长度/槽位阈值；通过 G1–G5 后才修改 §4.6 的路由/槽位实现并同步文档。
