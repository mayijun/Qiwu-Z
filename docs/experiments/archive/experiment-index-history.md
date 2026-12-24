# 实验方向索引·历史归档（2026-12-16 之前 + 近期失败/关闭裁决）

> **归档说明（2026-12-22）**：本页收纳从 [../experiment-index/](../experiment-index/README.md) 15 个方向页移出的历史行，使现行方向页只保留主线/活跃与通过的近期条目。
> **归档判定**：(1) 日期早于 2026-12-16 的实验（早期探索/稳定边界，多数对应 [closed-directions.md](../closed-directions.md) §2.1–2.2）；(2) 2026-12-16 及之后、最终裁决为失败/阴性/关闭且未被现行 [current-status.md](../current-status.md)/[findings.md](../findings.md)/[closed-directions.md](../closed-directions.md) 引用的条目。
> **保留**：近期主线通过、活跃/待运行、PASS/ready 与现行文档引用的关键证据仍在现行方向页；所有实验目录与 README 保留，链接格式与方向页一致。
> 共归档 **1241** 条方向归属（多标签）。

## 语义对齐、坐标帧与跨模态对应（alignment-coordinate，79 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步 | COMPLETED — `source_health_fail`（G0–G3 PASS、G4 FAIL；raw `.375/.477`、centered `.613/.664`；source512 CI 跨 0、natural96 CE/top1 `6.461/.1225`） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[读出/探针][]、[Decoder 源消费][] |
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-15 | [2026-12-15_teacher-shared-distill](../../../experiments/2026-12-15_teacher-shared-distill/README.md) | 教师共享子空间的非对称蒸馏（SSD）：Gate 0 + 预注册 | 状态：首个有效 treatment ssd_fixed200d1 已完成并裁决为“平”：G0… | [损失目标][] |
| 2026-12-15 | [2026-12-15_supply-cca-semantic-reaudit](../../../experiments/2026-12-15_supply-cca-semantic-reaudit/README.md) | 2026-12-15 supply/CCA 语义只读复核 | — | — |
| 2026-12-15 | [2026-12-15_sc0-recipe-baseline-cone-300](../../../experiments/2026-12-15_sc0-recipe-baseline-cone-300/README.md) | SC0 预注册配方基线 + 锥 300 步 | 状态：待运行（等 PR 守卫链结束、主机空闲） | — |
| 2026-12-15 | [2026-12-15_multi-positive-word-head-100](../../../experiments/2026-12-15_multi-positive-word-head-100/README.md) | 多正例词头（mp）实验 + 语义对齐线状态导读 | 状态：mp 臂已跑完（阴性） | — |
| 2026-12-15 | [2026-12-15_frame-trunk-100](../../../experiments/2026-12-15_frame-trunk-100/README.md) | 帧在共享主干输入端：attention core + 标量 RMSNorm（DEV §2.2.119… | 状态：已完成（六臂，全部 EXIT=0）：B（attention-only +… | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-15 | [2026-12-15_cone-guard-300](../../../experiments/2026-12-15_cone-guard-300/README.md) | 锥 + 图像 PR 守卫 300 步 | 状态：待运行（等 ctrl300_prg50 结束、主机空闲） | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_cone-anchor-complement-300](../../../experiments/2026-12-15_cone-anchor-complement-300/README.md) | 锚正交补锥 300 步：把对齐力与冻结锚隔离 | 状态：已完成（A2/A3 fail，池化级对齐关闭），见 §5 | [反塌缩/几何][] |
| 2026-12-15 | [C480](../../../experiments/2026-12-15_c480-crossce-source-vjp-anchor/README.md) | C480：cross-CE 源 token VJP 对冻结锚空间的一阶耦合 | 状态：完成（p0h，两窗口 32/31 有效行）… | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C478](../../../experiments/2026-12-15_c478-native-z-paired-baseline/README.md) | C478：只让配对 InfoNCE 作用，并未把原生 Z 配对写得更好 | — | [损失目标][] |
| 2026-12-15 | [C472](../../../experiments/2026-12-15_c472-input-cdc-gate0/README.md) | C472 输入响应 CDC Gate 0：执行配置、运行手册与结果 | 状态：正式 32 图已完成 | [读出/探针][] |
| 2026-12-15 | [C443](../../../experiments/2026-12-15_c443-raw-z-frame-transfer/README.md) | C443：raw-Z frame transfer（预留，尚未形成训练方案） | 状态：只有编号预留与只读证据，未训练、未实现新目标 | — |
| 2026-12-15 | [C440](../../../experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | C440：2048 行 ridge + pool-detach 400 步——编码器健康恢复，但直接 Z… | 状态：完成，EXIT=0 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-15 | [C432](../../../experiments/2026-12-15_c432-cone-a1-same-host-control/README.md) | C432：cone α=1/t15 的同主机 w=0 对照 | 状态：100 步对照与双口径探针完成 | [Encoder/主干][] |
| 2026-12-15 | [C431](../../../experiments/2026-12-15_c431-frontend-z-bypass/README.md) | C431：frontend→Z 零初始化残差 bypass——健康部分改善，直接 Z 对齐未恢复 | 状态：真实 0.3B 双臂 100 步完成，EXIT=0 | [Encoder/主干][] |
| 2026-12-15 | [C427](../../../experiments/2026-12-15_c427-paired-teacher-target/README.md) | C427 共同配对教师目标：闭式检验不支持再换 pooled 回归目标 | 状态：完成，NO_GO | [Encoder/主干][] |
| 2026-12-15 | [C425](../../../experiments/2026-12-15_c425-shared-ridge-frame/README.md) | C425 独立双侧 ridge 与共享斜率：C404 的检索增益是不是共同标架？ | 状态：完成（只读，无训练） | [读出/探针][] |
| 2026-12-15 | [C421](../../../experiments/2026-12-15_c421-source-frame-calibration/README.md) | C421 源 token 坐标校准：pooled 帧修正能否改变 decoder 源特异性 | 状态：正式远程 GPU CE 未完成 | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-15 | [2026-12-15_alignment-contradiction-synthesis](../../../experiments/2026-12-15_alignment-contradiction-synthesis/README.md) | 跨模态对齐的主要矛盾与推进方案（综合，2026-12-15） | 裁决：关闭中心化 CFD 线 | — |
| 2026-12-14 | [2026-12-14_word-prototype-align-100](../../../experiments/2026-12-14_word-prototype-align-100/README.md) | 跨模态词原型对齐（WPA）：直接优化「文本词方向 = 图像词方向」这一被测量到的缺口 | 状态：已实现、默认关闭、CPU 冒烟全过（S1–S5） | — |
| 2026-12-14 | [2026-12-14_cross-modal-mean-target](../../../experiments/2026-12-14_cross-modal-mean-target/README.md) | 跨模态均值目标：把图像 token 均值对齐到冻结文本塔的语义均值（预注册，待跑） | 状态：原 query 版设计已撤回（2026-12-14 17:15），不得按原定义运行 | [多模态接入][] |
| 2026-12-14 | [2026-12-14_cone-text-frame-100](../../../experiments/2026-12-14_cone-text-frame-100/README.md) | 语义锥（文本帧）100 步：把「文本对应 Z 的一个区域」写成 hinge | 状态：2026-12-15 02:25 专用中心修复版 cone_fixedmean_s100… | [反塌缩/几何][]、[区域 Grounding][] |
| 2026-12-14 | [2026-12-14_concept-cone-zeroshot](../../../experiments/2026-12-14_concept-cone-zeroshot/README.md) | 集合值词锥（零拟合）：文本词方向本身能不能读出图像里的这个词 | 状态：只读测量完成 | [读出/探针][] |
| 2026-12-14 | [C409](../../../experiments/2026-12-14_c409-teacher-cca-topk-audit/README.md) | C409 教师 CCA top-k 共享子空间审计：top1 是真实配对轴，但不足以支撑身份目标 | 状态：只读完成 | [读出/探针][]、[数据/评测][] |
| 2026-12-14 | [C403](../../../experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen | [反塌缩/几何][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-14 | [C399](../../../experiments/2026-12-14_c399-frozen-feat-t2i/README.md) | C399 冻结语义场的文本→图像特征生成（臂 A） | 状态：A/B 双臂 100 步完成：均无源使用 | [Decoder 输出][] |
| 2026-12-14 | [C396](../../../experiments/2026-12-14_c396-paired-ref-mean/README.md) | C396 固定参考的配对 caption 均值：让“只拟合共模”不再是最优（400 步完成… | 状态：有效 400 步已完成（2026-12-14 13:13Z，EXIT=0… | [反塌缩/几何][] |
| 2026-12-14 | [C393](../../../experiments/2026-12-14_c393-bilateral-anchor-ce-300/README.md) | C393 对称双侧锚 CE：让文本 CE 也塑形文本塔（预注册，等待主机） | 状态：300 步完成（seed43，EXIT=0） | [损失目标][] |
| 2026-12-14 | [C392](../../../experiments/2026-12-14_c392-calibrated-concept-anchor/README.md) | C392 校准复合概念锚：V0 自读提升，但原锚迁移显著失败（SELF_READOUT_ONLY） | 裁决：SELF_READOUT_ONLY，停止该锚线，不延长、不扫 λ/权重 | [读出/探针][] |
| 2026-12-14 | [C388](../../../experiments/2026-12-14_c388-bilateral-concept-anchor/README.md) | C388 双侧词锚假设：训练前发现 text_weight 是无效梯度开关，未开跑 | 状态：BLOCKED_BEFORE_TRAINING / 无 GPU 占用、无新… | [读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-shape-certificate/README.md) | C379 词宽度证书（预注册 + opt-in 实现）：用逐词 κ 上限约束对齐形状，未训练 | 状态：Lean 已过 + opt-in 实现 + CPU 冒烟通过 | [Encoder/主干][]、[Gauge/故障][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-token-set-class-ce/README.md) | C377 token-LSE 词类 CE：相对 pooled 无显著增量；语义目标相对 control… | 状态：100 步四臂完成 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | — | [记忆/矩][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [C363](../../../experiments/2026-12-14_c363-spectral-floor/README.md) | C363 谱带地板：用构造性 PR 下界换语义读出的几何安全（已实现 + 单测，预注册未跑） | 状态：两臂已跑（nma1a800，exit 0） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — | [反塌缩/几何][]、[归一化/尺度][]、[读出/探针][] |
| 2026-12-14 | [C346](../../../experiments/2026-12-14_c346-stream-refit-anchor/README.md) | C346 训练流重拟合锚：教师升级有效但不足——100 步 G1/G1b/G2 全未过 | — | — |
| 2026-12-14 | [C342](../../../experiments/2026-12-14_c342-pfit138-rerun/README.md) | 为什么周期性重拟合没有持续收益（pfit138 / refit 100 步复跑分析） | 结论： | [读出/探针][] |
| 2026-12-14 | [C340](../../../experiments/2026-12-14_c340-semantic-ceiling-audit/README.md) | C340 语义对齐到底缺什么：微平均＝先验加权，恒等坐标零迁移、无标签映射后 9× 机会 | — | [数据/评测][] |
| 2026-12-14 | [C331](../../../experiments/2026-12-14_c331-ema-logit-bias/README.md) | C331 跨 step EMA 类均值 logit 偏置：100 步——去偏消除类吞并，但 C315 的… | — | [记忆/矩][]、[Decoder 输出][] |
| 2026-12-14 | [C329](../../../experiments/2026-12-14_c329-balanced-frozen-anchor/README.md) | C329 冻结文本锚 + 平衡候选：100 步阴性——任务未学会，但平衡候选保住了 token 谱 | — | [反塌缩/几何][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [反塌缩/几何][]、[记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-14 | [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的… | — | [反塌缩/几何][]、[读出/探针][]、[数据/评测][] |
| 2026-12-14 | [C321](../../../experiments/2026-12-14_c321-multiword-frozen-anchor/README.md) | C321 Caption 多词监督冻结锚：100 步阴性——覆盖变宽但首词精度减半，any-correct… | — | — |
| 2026-12-14 | [C319](../../../experiments/2026-12-14_c319-reference-logit-anchoring/README.md) | C319 参考类均值 logit 锚定：200 步阴性——训练期偏置没有阻止 class-mean 漂移 | — | [Decoder 输出][] |
| 2026-12-14 | [C317](../../../experiments/2026-12-14_c317-class-balanced-frozen-anchor/README.md) | C317 有界类平衡冻结锚：200 步阴性——漂移不是类先验，而是类均值 logit 偏置 | — | [Decoder 输出][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [Decoder 源消费][]、[读出/探针][]、[多模态接入][]、[数据/评测][] |
| 2026-12-13 | [2026-12-13_teacher-interface-audit](../../../experiments/2026-12-13_teacher-interface-audit/README.md) | 教师 bank 样本级接口审计：train-center 85/84 是当前唯一稳定对齐，content 仅… | 裁决：教师 bank key 是当前唯一稳定的样本级对齐接口：训练清单中心（v2）在 103… | [记忆/矩][]、[数据/评测][] |
| 2026-12-13 | [C315](../../../experiments/2026-12-13_c315-frozen-anchor-image-align/README.md) | C315 冻结文本锚：100 步 val+test 1.1%→17.3%，200 步 14.5%（val 强… | 裁决：100 步是当前最干净的跨窗正结果 | — |
| 2026-12-13 | [C298](../../../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象… | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效 | [Decoder 源消费][]、[损失目标][]、[训练/优化][] |
| 2026-12-13 | [C278](../../../experiments/2026-12-13_c278-pair-gradient-influence/README.md) | C278 配对梯度影响：去共模排序复现梯度大小，对齐排序受长度驱动 | 裁决：不支持“按去共模梯度大小记忆错题”的强版本 | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-13 | [C273](../../../experiments/2026-12-13_c273-paired-ridge-rank-curve/README.md) | C273 配对 ridge 的 SVD 秩曲线：语义低秩、唯一实例排序较高秩 | — | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合 | [反塌缩/几何][]、[读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无… | 裁决：不转默认、不延长、不扫权重/margin/K/步数 | [损失目标][]、[读出/探针][]、[区域 Grounding][] |
| 2026-12-13 | [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份 | [读出/探针][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-13 | [C243](../../../experiments/2026-12-13_c243-pair-teacher-key/README.md) | C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动 | 裁决：配对余弦机制稳定运行，但 100 步只把 pair 损失从约 1.0 降到… | [损失目标][]、[读出/探针][] |
| 2026-12-13 | [C242](../../../experiments/2026-12-13_c242-teacher-key-hard-neg/README.md) | C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败 | 裁决：硬负例机制有效激活（loss 低于 uniform 子集下界、队列/选择正常）… | [反塌缩/几何][]、[损失目标][] |
| 2026-12-13 | [C241](../../../experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md) | C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致 | 裁决：在 p0h 起点、40 条真实样本构成的临时 FIFO、8 个测量样本上… | [Encoder/主干][]、[训练/优化][] |
| 2026-12-12 | [2026-12-12_semantic-alignment](../../../experiments/2026-12-12_semantic-alignment/README.md) | 样本级语义对齐只读探针（2026-12-12） | — | [读出/探针][] |
| 2026-12-12 | [C237](../../../experiments/2026-12-12_c237-asym-i2t-teacher-key/README.md) | C237 非对称 i2t 教师键控：方向机制激活，head i2t 翻倍，content direct… | 裁决：方向机制有效 | — |
| 2026-12-12 | [C236](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md) | C236 强教师 bank key × 内容 token 读出：100 步仍在地板 | 裁决：否定“只要 key 足够强、query 换成内容 token 注意力读出，100… | [记忆/矩][]、[读出/探针][] |
| 2026-12-12 | [C235](../../../experiments/2026-12-12_c235-c66-p0h-native-teacher-delta/README.md) | C235 c66→p0h 的同源 final-mean 对照：语义信号多为继承，共同配对缺口早已存在 | 裁决：c66 已有明显的图像跨措辞 ridge 信号，p0h 同源 mean-only 点估计略升 | — |
| 2026-12-12 | [C233](../../../experiments/2026-12-12_c233-dual-multicaption-agreement/README.md) | C233 五句均值目标下的双预测：语义自预测改善，共同配对仍弱 | 裁决：否定“C230 双预测只有 3–6% 主要是单句措辞噪声”的解释 | [Gauge/故障][]、[数据/评测][] |
| 2026-12-12 | [C230](../../../experiments/2026-12-12_c230-dual-teacher-prediction-geometry/README.md) | C230 双预测到同一教师空间：坐标校准不足以建立共同配对方向 | 裁决：image 与 text 各自都能预测真实教师，但把两侧预测放到同一教师坐标后… | [反塌缩/几何][] |
| 2026-12-12 | [C203](../../../experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | C203 pooled 共模几何：去均值 / 去 PC / 白化 / CSLS 的零训练对照 | 裁决：否定“通用去共模/白化足以恢复跨模态配对检索” | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-11 | [2026-12-11_semantic-anchors](../../../experiments/2026-12-11_semantic-anchors/README.md) | Phase 0：离线语义关系锚点验证（2026-12-11） | — | — |
| 2026-12-11 | [C197](../../../experiments/2026-12-11_c197-conditional-memory-ab/README.md) | C197 条件记忆与反事实对齐短程 A/B | — | [记忆/矩][] |
| 2026-12-10 | [2026-12-10_tga-teacher-gram](../../../experiments/2026-12-10_tga-teacher-gram/README.md) | 教师锚定跨模态对齐诊断与 TGA/CPD 100 步负结果（2026-12-10） | 结论：问题不是“Z 没有身份”，而是身份按模态分居 | [损失目标][] |
| 2026-12-08 | [C81](../../../experiments/2026-12-08_c81-offdiag-crosscov/README.md) | C81：LIF 文本 offdiag 新窗口复验与 reader-aligned \(C_{IT}\) 预测 | 裁决： | [Decoder 源消费][] |
| 2026-12-08 | [C59](../../../experiments/2026-12-08_c59-region-phrase/README.md) | C59 区域—短语细粒度对齐第一阶段：数据可行，学生线性对应未通过 | 裁决：暂不实现区域—短语辅助损失，不进入多正例端到端训练，不扩大 B | [数据/评测][]、[区域 Grounding][] |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [记忆/矩][]、[读出/探针][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-07 | [2026-12-07_otd-dustbin-phasea](../../../experiments/2026-12-07_otd-dustbin-phasea/README.md) | OT-D 双 dustbin 阶段 A：固定代价集合匹配未通过配对门槛 | 状态：只读可行性诊断 | — |
| 2026-12-06 | [2026-12-06_siglip-text-frontend](../../../experiments/2026-12-06_siglip-text-frontend/README.md) | SigLIP 文本前端三臂对照：词表、预训练塔与小 batch 对齐 | 结论：没有建立样本级跨模态对齐收益，也没有看到文本反塌缩改善 | [Encoder/主干][] |
| 2026-12-06 | [2026-12-06_frozen-token-anchor](../../../experiments/2026-12-06_frozen-token-anchor/README.md) | 逐 token 冻结锚回归 C6：幅度部分维持，但未恢复多样性或配对 | — | — |
| 2026-12-06 | [2026-12-06_centered-anchor-feasibility](../../../experiments/2026-12-06_centered-anchor-feasibility/README.md) | C7 居中冻结锚几何保持：数学门禁与可行性报告 | 结论：有限代数与表示空间方向导数的 Lean 门禁已通过 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-05 | [2026-12-05_paired-hsic](../../../experiments/2026-12-05_paired-hsic/README.md) | 配对 HSIC 短程实验：高/低权重与置换检验 | — | [损失目标][]、[数据/评测][] |

## 反塌缩、表示几何与谱健康（anticollapse-geometry，144 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步 | COMPLETED — `source_health_fail`（G0–G3 PASS、G4 FAIL；centered trace `74.7/91.3`、PR/d `.113/.101`；source512 CI 跨 0） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[读出/探针][]、[Decoder 源消费][] |
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-17 | [C610](../../../experiments/2026-12-17_c610-cloze-mean-pr-200/README.md) | C610 C609 配方 200 步单 epoch 尝试（未达 200 步；暴露重标定依赖） | 状态：INCOMPLETE / INVALID（G0 FAIL：WARN only 188… | [读出/探针][] |
| 2026-12-16 | [2026-12-16_image-gauge-ema-warmup-300](../../../experiments/2026-12-16_image-gauge-ema-warmup-300/README.md) | EMA 谱守卫 warmup 校正版 300 步（gauge_ema_norm300） | 状态：已完成 · G2/G5/G6 PASS，G1/G3/G4 FAIL（阴性） | [记忆/矩][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [归一化/尺度][]、[读出/探针][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_wpa-guard-300](../../../experiments/2026-12-15_wpa-guard-300/README.md) | WPA + 图像 PR 守卫 300 步：留出词检验 | 状态：待运行（排在 cone+guard 之后） | — |
| 2026-12-15 | [2026-12-15_sam-region-p0](../../../experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 | [数据/评测][]、[区域 Grounding][] |
| 2026-12-15 | [2026-12-15_rmm-geometry-audit](../../../experiments/2026-12-15_rmm-geometry-audit/README.md) | RMM / 数据支撑几何对 JEPA 的可迁移性审计 | — | [损失目标][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_recipe-pr-guard-300](../../../experiments/2026-12-15_recipe-pr-guard-300/README.md) | 配方级图像 PR 守卫 300 步：配方增益是否依赖秩收缩 | 状态：运行中（ctrl300_prg20 于 05:26:23 启动；ctrl300_prg50… | — |
| 2026-12-15 | [2026-12-15_image-gauge-guard-300](../../../experiments/2026-12-15_image-gauge-guard-300/README.md) | 固定帧 + binding population 守卫 300 步 | 状态：已排队（跟踪臂 T1–T5 全 FAIL ⇒ 按决定规则回退固定帧） | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_image-gauge-ema-guard-300](../../../experiments/2026-12-15_image-gauge-ema-guard-300/README.md) | EMA 谱守卫 300 步：把「窗口样本谱」换成「跨 step EMA 谱」 | 状态：已完成 · G1/G2/G3 FAIL、G4/G5/G6 PASS（阴性… | [记忆/矩][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_frozen-readout-metric-toy](../../../experiments/2026-12-15_frozen-readout-metric-toy/README.md) | 冻结共享度量读出：速率谱、度量陷波与子空间限制（2026-12-15） | — | [读出/探针][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v28](../../../experiments/2026-12-15_dynamics-gauge-toy-v28/README.md) | 门控闭环 v28：非等距帧误差、带噪偏置与稳健门控（DEV §2.2.124.3） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v27](../../../experiments/2026-12-15_dynamics-gauge-toy-v27/README.md) | 门控闭环 v27：失帧塌缩、偏置稳态与每步判据（DEV §2.2.124.3） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v11](../../../experiments/2026-12-15_dynamics-gauge-toy-v11/README.md) | 动力学定帧 v11：第三参考、多数投票与共模失效（DEV §2.2.124） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dose400-recipe-guard](../../../experiments/2026-12-15_dose400-recipe-guard/README.md) | 400 步剂量：唯一同时改善 identity 与锚的配方能否继续收益 | 状态：已完成 400 步与固定探针：D1 identity 平台，D2/D3 通过 | [读出/探针][] |
| 2026-12-15 | [2026-12-15_cone-guard-300](../../../experiments/2026-12-15_cone-guard-300/README.md) | 锥 + 图像 PR 守卫 300 步 | 状态：待运行（等 ctrl300_prg50 结束、主机空闲） | [语义对齐][] |
| 2026-12-15 | [2026-12-15_cone-anchor-complement-300](../../../experiments/2026-12-15_cone-anchor-complement-300/README.md) | 锚正交补锥 300 步：把对齐力与冻结锚隔离 | 状态：已完成（A2/A3 fail，池化级对齐关闭），见 §5 | [语义对齐][] |
| 2026-12-15 | [2026-12-15_common-mode-notch-audit](../../../experiments/2026-12-15_common-mode-notch-audit/README.md) | 共模分解与均值方向陷波：只读审计 | — | [数据/评测][] |
| 2026-12-15 | [C488](../../../experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | C488：C464 同配方恢复 run——官方 eval512 几何弱迁移通过，reader/decoder… | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-15 | [C466](../../../experiments/2026-12-15_c466-caption-consensus-target/README.md) | C466：caption 共识中心性是共模信号，不是图像实例选择信号（只读） | 裁决：停止 reliability/consensus-weighted caption 训练方向 | [Gauge/故障][] |
| 2026-12-15 | [C458](../../../experiments/2026-12-15_c458-multipositive-geometry/README.md) | C458：同 scene 多 caption 的集合几何与假负例前提审计（只读，未训练） | 裁决：当前 p0h 直接 Z 的多 caption 训练提案否定停止 | [数据/评测][] |
| 2026-12-15 | [C436](../../../experiments/2026-12-15_c436-ridge-independent-test/README.md) | C436：ridge400 独立行复现——实例迁移通过，反塌缩/语义/decoder 迁移未通过 | 状态：完成 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-15 | [C403](../../../experiments/2026-12-15_c403-centered-pooled-target/README.md) | C403 池化目标去中心：把共模从优化问题里拿掉 | 状态：100 步完成并释放主机 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_word35-replication-decoupled-geometry](../../../experiments/2026-12-14_word35-replication-decoupled-geometry/README.md) | 35 词复验：把已过门禁的解耦几何配方搬到 35 词 cloze（预注册，待跑） | 状态：已预注册并排队（watcher /tmp/c37xg_watch.sh… | — |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [Decoder 源消费][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_modality-gap-rotation](../../../experiments/2026-12-14_modality-gap-rotation/README.md) | 模态间隙是全局正交旋转（只读诊断） | 结论：z_img ≈ R·z_txt + 小内容残差，R 正交 | [多模态接入][] |
| 2026-12-14 | [2026-12-14_gauge-instance-ceiling](../../../experiments/2026-12-14_gauge-instance-ceiling/README.md) | 定帧的实例级天花板：正交 R 把词级 AP 拿走 92%，但实例 top1 仍 ≤0.68% | — | [Gauge/故障][] |
| 2026-12-14 | [2026-12-14_frozen-readout-after-decoupled-geometry](../../../experiments/2026-12-14_frozen-readout-after-decoupled-geometry/README.md) | 解耦几何后的“新鲜冻结读出”验证：Z 本身是否变得更可读（预注册，待跑） | 状态：已预注册并排队 | [读出/探针][] |
| 2026-12-14 | [2026-12-14_cone-text-frame-100](../../../experiments/2026-12-14_cone-text-frame-100/README.md) | 语义锥（文本帧）100 步：把「文本对应 Z 的一个区域」写成 hinge | 状态：2026-12-15 02:25 专用中心修复版 cone_fixedmean_s100… | [语义对齐][]、[区域 Grounding][] |
| 2026-12-14 | [C403](../../../experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen | [语义对齐][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-14 | [C402](../../../experiments/2026-12-14_c402-geometry-plus-task/README.md) | C402 几何锚 + 源必要残差任务（联合训练） | 状态：100 步 own/donor 完成，G1 源必要失败，G3 几何保持通过、G4 检索保持失败 | — |
| 2026-12-14 | [C401](../../../experiments/2026-12-14_c401-two-sided-geometry/README.md) | C401 双侧冻结教师几何：token + pooled 等距蒸馏 | 状态：有效 100 步完成（A8 no-mask pooled 修正）：G1/G3/G5 通过… | [损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [C400](../../../experiments/2026-12-14_c400-instance-collapse-attribution/README.md) | C400 实例身份塌缩归因：关掉哪一项主损失能保住 init 的实例方向 | 状态：100 步五臂 + 300 步 no_cross 已完成 | [损失目标][]、[读出/探针][] |
| 2026-12-14 | [C398](../../../experiments/2026-12-14_c398-variance-guarded-relational/README.md) | C398 带方差守卫的二阶目标：z-scored distance correlation 预注册 | — | [记忆/矩][] |
| 2026-12-14 | [C396](../../../experiments/2026-12-14_c396-paired-ref-mean/README.md) | C396 固定参考的配对 caption 均值：让“只拟合共模”不再是最优（400 步完成… | 状态：有效 400 步已完成（2026-12-14 13:13Z，EXIT=0… | [语义对齐][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [Decoder 源消费][]、[记忆/矩][]、[数据/评测][] |
| 2026-12-14 | [C391](../../../experiments/2026-12-14_c391-caption-crossmean-guard/README.md) | C391 完整 caption 跨模态均值 + 防塌缩守卫（400 步完成；检索/任务门失败） | 状态：400 步 EXIT=0、ckpt/argv 已验证 | [读出/探针][] |
| 2026-12-14 | [C389](../../../experiments/2026-12-14_c389-geometry-pool17-paired400/README.md) | C389 geometry-only vs pool17：保存 ckpt 的 400… | 状态：已预注册并完成启动前准备 | [Encoder/主干][]、[训练/优化][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-alternating-geometry-semantics/README.md) | C379 几何/语义交替冻结：G 相位推秩、S 相位重建读数（待跑） | 状态：驱动与预注册就绪 | [损失目标][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | C377 稠密几何骨架 + 任务项对 Z 阻断梯度（已完成，准确率门未过） | 状态：主臂与去蒸馏副臂均完成 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [损失目标][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C370](../../../experiments/2026-12-14_c370-hard-anchor-frontend/README.md) | C370 硬 token 锚 + 图像前端投影解冻：几何保住了，但图像侧几乎不动（已跑） | 状态：已跑（westb4090，exit 0） | [Encoder/主干][] |
| 2026-12-14 | [C367](../../../experiments/2026-12-14_c367-weight-share-400/README.md) | C367 权重份额 0.03 的 400 步延伸：一阶在 300 步见顶（400 步回落）… | 裁决（按 §3 判据矩阵）："G1 下降"分支 ⇒ 一阶读数在 300 步见顶，400 步回落… | [损失目标][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-weight-share-300/README.md) | C366 权重份额 0.03 的 300 步延伸：一阶继续上升、几何完全恢复（已跑，EXIT=0） | 裁决：300 步全面优于 100/200 步（一阶 +49%、几何无代价、容量上升、步时不升）⇒… | [损失目标][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [记忆/矩][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-pooled-band/README.md) | C364 池化谱带：PR 目标达成（.040→.078）… | 状态：已跑（westb4090，exit 0） | [读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [C363](../../../experiments/2026-12-14_c363-spectral-floor/README.md) | C363 谱带地板：用构造性 PR 下界换语义读出的几何安全（已实现 + 单测，预注册未跑） | 状态：两臂已跑（nma1a800，exit 0） | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C362](../../../experiments/2026-12-14_c362-anticollapse-attribution/README.md) | C362 反塌缩归因（自我更正）：PR/d 下跌是"尾部先塌"（尾 0.27× vs 头 0.65×）… | — | [损失目标][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [记忆/矩][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C360](../../../experiments/2026-12-14_c360-soft-anchor-frontend/README.md) | C360 软 token 锚 + 图像前端投影解冻：25 步内秩塌缩，软锚不能保几何（已跑，阴性） | 状态：三条臂已跑（westb4090，exit 0） | [Encoder/主干][] |
| 2026-12-14 | [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — | [语义对齐][]、[归一化/尺度][]、[读出/探针][] |
| 2026-12-14 | [C351](../../../experiments/2026-12-14_c351-readout-bank/README.md) | C351 配对记忆读出头：机制成立、几何零代价，但 100 步在线 FIFO 因覆盖与陈旧未过门 | — | [记忆/矩][]、[读出/探针][] |
| 2026-12-14 | [C349](../../../experiments/2026-12-14_c349-token-fifo-covariance/README.md) | C349 跨图 token FIFO + 非对角相关惩罚：把软反塌缩升级为秩证书（条件性预注册，未跑） | — | [记忆/矩][] |
| 2026-12-14 | [C347](../../../experiments/2026-12-14_c347-token-variance-floor/README.md) | C347 token 方差下界：软下界减速但不阻止秩塌缩，且压掉源信号（100 步已跑） | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C341](../../../experiments/2026-12-14_c341-whitened-cross-spectrum/README.md) | C341 白化跨模态谱目标：机制级 toy 阴性，缓跑（不占主机时段） | 状态：implemented（opt-in、默认关闭、11 项单测、CPU 冒烟通过）→… | — |
| 2026-12-14 | [C329](../../../experiments/2026-12-14_c329-balanced-frozen-anchor/README.md) | C329 冻结文本锚 + 平衡候选：100 步阴性——任务未学会，但平衡候选保住了 token 谱 | — | [语义对齐][] |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-swap-margin/README.md) | C325 源交换重建 margin（qres=0）100 步双臂：阴性；qres=0 让 attention… | — | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C324](../../../experiments/2026-12-14_c324-residual-vicreg/README.md) | C324 残差 VICReg：100 步阴性——反塌缩完全恢复、词级完全保持，但 instance 检索零变化 | — | [读出/探针][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-14 | [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的… | — | [语义对齐][]、[读出/探针][]、[数据/评测][] |
| 2026-12-14 | [C313](../../../experiments/2026-12-14_c313-cec-gate0ppp/README.md) | C313 CEC Gate 0‴：公共模态只占三分之一，中心化残差仍未过 | 裁决：Gate 0‴ 未通过 | [归一化/尺度][] |
| 2026-12-13 | [C311](../../../experiments/2026-12-13_c311-vscg-gate0prime/README.md) | C311 VSCG Gate 0′：rank-8 加性残差族没有源特异方向 | 裁决：Gate 0′ 未通过 | — |
| 2026-12-13 | [C308](../../../experiments/2026-12-13_c308-reader-position-message-geometry/README.md) | C308：逐目标位置 reader 消息几何——换图主要产生序列共同偏移 | 裁决：两窗均支持“z_other−z_own 主要是序列共同偏移”的描述：共同能量占… | [Decoder 源消费][] |
| 2026-12-13 | [C301](../../../experiments/2026-12-13_c301-pooled-whitening-direct-retrieval-v2/README.md) | C301 pooled Z 固定白化/去共模：无稳定直接检索收益 | 裁决：未显示稳定收益，不继续扫描 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [Decoder 源消费][]、[损失目标][]、[数据/评测][] |
| 2026-12-13 | [C287](../../../experiments/2026-12-13_c287-synthetic-semantic-capacity/README.md) | C287 合成因子能力 sanity check：source 条件使用可增强，raw/共享 pooled… | 裁决：能力混合 / 不支持直接宣布对齐成功 | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-13 | [C278](../../../experiments/2026-12-13_c278-pair-gradient-influence/README.md) | C278 配对梯度影响：去共模排序复现梯度大小，对齐排序受长度驱动 | 裁决：不支持“按去共模梯度大小记忆错题”的强版本 | [语义对齐][]、[训练/优化][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [损失目标][]、[读出/探针][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C273](../../../experiments/2026-12-13_c273-paired-ridge-rank-curve/README.md) | C273 配对 ridge 的 SVD 秩曲线：语义低秩、唯一实例排序较高秩 | — | [语义对齐][]、[读出/探针][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[归一化/尺度][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合 | [语义对齐][]、[读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C252](../../../experiments/2026-12-13_c252-caption-prefix-trim-length/README.md) | C252 首 caption deterministic trim：短前缀可复现部分 text PR 下降… | 裁决：证据不足，不能把 C234 的随机 caption 效应单独归因于长度 | — |
| 2026-12-13 | [C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103）… | [读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C242](../../../experiments/2026-12-13_c242-teacher-key-hard-neg/README.md) | C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败 | 裁决：硬负例机制有效激活（loss 低于 uniform 子集下界、队列/选择正常）… | [语义对齐][]、[损失目标][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [归一化/尺度][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-12 | [C234](../../../experiments/2026-12-12_c234-goodview-single-factor-ablation/README.md) | C234 good-view 单变量消融：text PR 下降主要来自随机 caption，而非… | 裁决：目标单独消融基本恢复 control | [损失目标][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-12 | [C230](../../../experiments/2026-12-12_c230-dual-teacher-prediction-geometry/README.md) | C230 双预测到同一教师空间：坐标校准不足以建立共同配对方向 | 裁决：image 与 text 各自都能预测真实教师，但把两侧预测放到同一教师坐标后… | [语义对齐][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [记忆/矩][]、[损失目标][]、[训练/优化][] |
| 2026-12-12 | [C218](../../../experiments/2026-12-12_c218-scratch-no-z-lr-drop/README.md) | C218 从零保持 shared lr：未改善反塌缩，语义证据不一致 | 裁决：健康成功条件未达到 | [训练/优化][] |
| 2026-12-12 | [C215](../../../experiments/2026-12-12_c215-instance-subspace-d0/README.md) | C215 / D0：实例子空间与共模遮蔽审计——H1′ 未获支持 | 裁决：H1′“共模稳定遮蔽实例方向”未通过 | [数据/评测][] |
| 2026-12-12 | [C214](../../../experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | C214 从零恢复默认反塌缩包：部分幅度改善，秩与身份未恢复 | 状态：训练/事件/cfg/探针完成 | [读出/探针][]、[Gauge/故障][] |
| 2026-12-12 | [C203](../../../experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | C203 pooled 共模几何：去均值 / 去 PC / 白化 / CSLS 的零训练对照 | 裁决：否定“通用去共模/白化足以恢复跨模态配对检索” | [语义对齐][]、[Encoder/主干][] |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [读出/探针][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-10 | [2026-12-10_p1-sample-contrast](../../../experiments/2026-12-10_p1-sample-contrast/README.md) | P1 样本级对比头与 B=1 队列反塌缩：300 步远程对照（2026-12-10） | — | [记忆/矩][]、[损失目标][] |
| 2026-12-10 | [C192](../../../experiments/2026-12-10_c192-joint-window/README.md) | C192：前缀谱→最终 window 的一阶差分回放 | 状态：机制可执行，但未显示稳定对齐/反塌缩收益 | — |
| 2026-12-10 | [C191](../../../experiments/2026-12-10_c191-rank-qpath/README.md) | C191：谱干预的 attention-Q 与 q 残差通路隔离 | — | — |
| 2026-12-10 | [C186](../../../experiments/2026-12-10_c186-rank-causal/README.md) | C186：文本 q 谱形的因果隔离实验 | — | — |
| 2026-12-10 | [C180](../../../experiments/2026-12-10_c180-joint-window/README.md) | C180：全窗口联合最终谱目标的共享参数梯度 | — | [训练/优化][] |
| 2026-12-10 | [C177](../../../experiments/2026-12-10_c177-param-window/README.md) | C177：前缀/最终窗口谱损失的编码器参数梯度 | — | [损失目标][]、[训练/优化][] |
| 2026-12-10 | [C176](../../../experiments/2026-12-10_c176-prefix-window/README.md) | C176：B=1/g=4 的前缀窗口与最终窗口谱梯度差异 | — | [训练/优化][] |
| 2026-12-10 | [C162](../../../experiments/2026-12-10_c162-adam-update/README.md) | C162：PR/CE 的 Adam 预处理更新反事实 | — | [训练/优化][] |
| 2026-12-10 | [C160](../../../experiments/2026-12-10_c160-gradient-conflict/README.md) | C160：PR 与文本/跨模态 CE 的同批梯度几何 | — | [训练/优化][] |
| 2026-12-10 | [C158](../../../experiments/2026-12-10_c158-optimizer-dose-control/README.md) | C158：PR / CE / zero-decay 等步数优化器对照 | — | [训练/优化][] |
| 2026-12-10 | [C155](../../../experiments/2026-12-10_c155-within-pr-reachability-final/README.md) | C155：固定小集合 PR-only 可达性正对照 | — | — |
| 2026-12-10 | [C153](../../../experiments/2026-12-10_c153-gradient-row-space/README.md) | C153：谱梯度的当前残差行空间可达性 | — | [训练/优化][] |
| 2026-12-10 | [C152](../../../experiments/2026-12-10_c152-uncentered-spectral/README.md) | C152：非中心化二阶矩谱的常数点逃逸边界 | 裁决：不实现训练项、不跑远程实验、不改变默认谱势 | [归一化/尺度][]、[记忆/矩][] |
| 2026-12-10 | [C149](../../../experiments/2026-12-10_c149-clamped-spectral-zero-sets/README.md) | C149：生产 clamp 谱势的精确零集与数学表述更正 | — | — |
| 2026-12-10 | [C140](../../../experiments/2026-12-10_c140-spatial-permutation/README.md) | C140：正确图像的 patch 空间置换——CE/rank 只读反事实 | — | [Encoder/主干][]、[数据/评测][] |
| 2026-12-09 | [C139](../../../experiments/2026-12-09_c139-spectral-pac-ungate/README.md) | C139：token_spectral 与 PAC 模态门控解耦的百步 A/B | — | [损失目标][]、[Gauge/故障][] |
| 2026-12-09 | [C135](../../../experiments/2026-12-09_c135-sequence-within-v/README.md) | C135：序列内 W/V 谱口径与 within-PR 梯度预检 | — | [数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C134](../../../experiments/2026-12-09_c134-token-within-spectrum/README.md) | C134：序列内 W 的固定目标 PR + 能量百步训练臂 | — | — |
| 2026-12-09 | [C132](../../../experiments/2026-12-09_c132-pooled-confounds/README.md) | C132：pooled 序列均值的长度与低维共模混杂审计 | — | [Encoder/主干][]、[数据/评测][] |
| 2026-12-09 | [C122](../../../experiments/2026-12-09_c122-cross-step-adam/README.md) | C122：同谱系跨 step 的 Adam 方向持续性审计 | — | [数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C119](../../../experiments/2026-12-09_c119-mbar-psd/README.md) | C119：M̄ 二阶矩的 autocast 精度缺陷与修复 | — | [记忆/矩][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-subspace-audit/README.md) | C118：固定随机子空间谱势的可估计性审计 | — | [数据/评测][] |
| 2026-12-09 | [C111](../../../experiments/2026-12-09_c111-multisource-ranking/README.md) | C111：同 step 多源 logistic CE ranking 百步实验 | — | [Decoder 源消费][]、[损失目标][] |
| 2026-12-09 | [C107](../../../experiments/2026-12-09_c107-moment-reset/README.md) | C107：Adam 历史动量冲突定位与一次性清零反事实 | — | [记忆/矩][]、[训练/优化][] |
| 2026-12-09 | [C103](../../../experiments/2026-12-09_c103-pooled-mean-pr/README.md) | C103：等权序列均值 PR 谱势百步实验 | — | [Encoder/主干][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [记忆/矩][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C93](../../../experiments/2026-12-08_c93-joint-moments/README.md) | C93：联合模态向量与 \(C_{IT}\) 独立矩工具 | — | [记忆/矩][] |
| 2026-12-08 | [C78](../../../experiments/2026-12-08_c78-frontend-anchor/README.md) | C78 frontend 归一化锚残差：早期骤降未被阻止，文本几何部分改善但配对未通过 | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [损失目标][]、[Decoder 输出][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C67](../../../experiments/2026-12-08_c67-lr1-textfront/README.md) | C67 解冻文本 frontend + new 组 lr=1：几何有限改善，配对与稳定性未通过 | 裁决：不转默认、不扫 lr、不继续拆组延长 | [Encoder/主干][]、[训练/优化][] |
| 2026-12-08 | [C64](../../../experiments/2026-12-08_c64-token-frontend-distill/README.md) | C64 C63 + 逐 token native hidden 保持：早期能量骤降未被阻止… | 裁决：不转默认、不扫 token/NP 权重、不延长 | [损失目标][]、[Encoder/主干][] |
| 2026-12-07 | [2026-12-07_separate-core-ablation](../../../experiments/2026-12-07_separate-core-ablation/README.md) | 独立模态 core：未恢复配对，step100 出现任务/谱瞬态 | — | [Encoder/主干][] |
| 2026-12-07 | [2026-12-07_dual-siglip-frontend](../../../experiments/2026-12-07_dual-siglip-frontend/README.md) | 双侧冻结 SigLIP 前端：训练拟合改善，但配对与有效秩仍未恢复 | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-07 | [C17](../../../experiments/2026-12-07_c17-whitened-anchor/README.md) | C17 anchor 特征方向白化残差：直接通道未恢复文本秩或跨模态间隔 | 裁决：不转默认、不扫权、不追加图像臂 | — |
| 2026-12-07 | [C16](../../../experiments/2026-12-07_c16-frontend-center/README.md) | C16 frontend norm 居中 anchor：低能量相对秩保留，但最终 Z 与配对失败 | 裁决：不转默认、不扫权、不追加图像臂 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-07 | [C15](../../../experiments/2026-12-07_c15-centered-anchor/README.md) | C15 居中 anchor 余弦：文本局部几何部分改善，但未达秩/配对门槛 | 裁决：文本 PR/rank99 与 mask 响应有部分改善，但 rank99=4、图像… | [归一化/尺度][] |
| 2026-12-06 | [2026-12-06_within-sequence](../../../experiments/2026-12-06_within-sequence/README.md) | 序列内 rank-adaptive 谱 token_within_weight=0.3：30 步对照 | — | — |
| 2026-12-06 | [2026-12-06_trace-norm-spectrum](../../../experiments/2026-12-06_trace-norm-spectrum/README.md) | 迹归一化谱势：梯度尺度、谱形状与配对边界 | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_min-pr-hinge](../../../experiments/2026-12-06_min-pr-hinge/README.md) | 最小参与比铰链 mpr：相对秩上升但绝对能量崩塌（A1 否决） | — | — |
| 2026-12-06 | [2026-12-06_lower-spectral](../../../experiments/2026-12-06_lower-spectral/README.md) | 单边低谱势 lower：30 步短程对照（未通过） | — | — |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [记忆/矩][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_grad-attribution](../../../experiments/2026-12-06_grad-attribution/README.md) | 逐损失梯度归因：B=1/g=4 谱势尖峰的放大位置 | — | [损失目标][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_frontend-information-loss](../../../experiments/2026-12-06_frontend-information-loss/README.md) | 前端信息保留定位：attention→首个 SSM→head/core 的逐层谱证据 | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_correlation-spectrum](../../../experiments/2026-12-06_correlation-spectrum/README.md) | 活跃维相关谱：逐维去相关的短程实验 | — | — |
| 2026-12-06 | [2026-12-06_centered-anchor-feasibility](../../../experiments/2026-12-06_centered-anchor-feasibility/README.md) | C7 居中冻结锚几何保持：数学门禁与可行性报告 | 结论：有限代数与表示空间方向导数的 Lean 门禁已通过 | [语义对齐][]、[归一化/尺度][] |
| 2026-12-06 | [C9](../../../experiments/2026-12-06_c9-e1-spectral/README.md) | C9-E1：在 C7-N 能量恢复背景上增加 top-r 锚谱插值（预注册） | 状态：COMPLETED / 未通过联合验收，不转默认 | — |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [损失目标][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [损失目标][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-e1-c7n/README.md) | C8-E1：C7-N 单因子 30 步——局部能量恢复，但秩集中与能量尖峰未通过 | 状态：E1 已完成 | — |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-e0-control/README.md) | C8-E0 同开关对照：C7-N 提高图像能量，但进一步集中方向；两臂均未通过联合验收 | — | — |
| 2026-12-06 | [C7](../../../experiments/2026-12-06_c7-rank-targets/README.md) | C7 + 尺度匹配 rank-adaptive 谱：先测 \(r,T_{a,r},\alpha\)，再定… | — | [归一化/尺度][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-06 | [C12](../../../experiments/2026-12-06_c12-token-center/README.md) | C12 SSM 预归一化共模插值：λ0.25 未通过联合验收，不继续扫 λ | 裁决：图像相对秩有部分改善，但绝对能量/死亡维度、文本 rank99 与检索未达标 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_b1-spectral-spikes](../../../experiments/2026-12-06_b1-spectral-spikes/README.md) | B=1/g=4 谱势/高阶尖峰归因（进行中） | — | — |
| 2026-12-06 | [2026-12-06_amplifier-ablation](../../../experiments/2026-12-06_amplifier-ablation/README.md) | 单因子放大器消融：只关 higher 或只关 gauss | — | [损失目标][] |
| 2026-12-05 | [2026-12-05_position-spectral](../../../experiments/2026-12-05_position-spectral/README.md) | 内容位置 pooled 谱实验：0.3B / B=1,g=4 / 100 步 | — | [Encoder/主干][] |

## 数据、评测与实验协议审计（data-eval-protocol，124 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-15 | [2026-12-15_zreadout-identity](../../../experiments/2026-12-15_zreadout-identity/README.md) | zid200：让判别项看见评测 Z（§2.2.137；G1 弱正向，G2 不完整，未确认机制） | — | [读出/探针][] |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [反塌缩/几何][]、[归一化/尺度][]、[读出/探针][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_three-view-frame-audit](../../../experiments/2026-12-15_three-view-frame-audit/README.md) | 三视图定帧审计：图像–caption 配对边的噪声与可支撑子空间 | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_sam-region-p0](../../../experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 | [反塌缩/几何][]、[区域 Grounding][] |
| 2026-12-15 | [2026-12-15_rmm-geometry-audit](../../../experiments/2026-12-15_rmm-geometry-audit/README.md) | RMM / 数据支撑几何对 JEPA 的可迁移性审计 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成 | [读出/探针][]、[Encoder/主干][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_e5-token-source-necessity](../../../experiments/2026-12-15_e5-token-source-necessity/README.md) | E5：token 级源必要性审计 → 条件式 token 监督 | 状态：预注册写定 | [Decoder 源消费][] |
| 2026-12-15 | [2026-12-15_e3-frozen-consumer](../../../experiments/2026-12-15_e3-frozen-consumer/README.md) | E3：冻结生成消费者（最小仪器） | 状态：E3 正式 512 行 + E3b 深度对照均完成：主臂 G0 通过、G1 失败 | [Decoder 源消费][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v32](../../../experiments/2026-12-15_dynamics-gauge-toy-v32/README.md) | G4/v32：把校准出的 f_max 接进 v30 闭环——相关故障下哪种口径还成立（DEV… | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v26](../../../experiments/2026-12-15_dynamics-gauge-toy-v26/README.md) | G3/v26：多头部分掩码泄漏与 3 层隔离地板（DEV §2.2.124） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v25](../../../experiments/2026-12-15_dynamics-gauge-toy-v25/README.md) | G3/v25：深层 attention 的故障泄漏、门控放置与 sensitivity 估计器（DEV… | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v20](../../../experiments/2026-12-15_dynamics-gauge-toy-v20/README.md) | 动力学定帧 v20：树深、数据预算与噪声（DEV §2.2.141 / G2 扩展） | — | [Gauge/故障][]、[训练/优化][] |
| 2026-12-15 | [2026-12-15_common-mode-notch-audit](../../../experiments/2026-12-15_common-mode-notch-audit/README.md) | 共模分解与均值方向陷波：只读审计 | — | [反塌缩/几何][] |
| 2026-12-15 | [C536](../../../experiments/2026-12-15_c536-text-nomask-100/README.md) | C536 文本塔 valid-mask 协议把共享秩从 8 压到 2（只读审计），以及 p0h 下的… | 状态：审计完成 | — |
| 2026-12-15 | [C515](../../../experiments/2026-12-15_c515-synthetic-trainpy-preflight/README.md) | C515：生产 train.py 合成数据 2 步预检（CPU 不可行，待 GPU） | 状态：COMPLETED_PASS_GPU（2026-12-15 14:52，修正两处启动器缺陷后） | [训练/优化][] |
| 2026-12-15 | [C511](../../../experiments/2026-12-15_c511-synthetic-source-ce-preflight/README.md) | C511 / S27：合成 K 因子 query 前提核验与 Lean 下界（无训练） | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-15 | [C509](../../../experiments/2026-12-15_c509-synthetic-minimal-ce-preflight/README.md) | C509：合成最小 JEPA/recon/I→T CE 的两步接线预检 | 状态：修正版两步预检 PREFLIGHT_PASS（p0h CPU） | [损失目标][]、[训练/优化][] |
| 2026-12-15 | [C503](../../../experiments/2026-12-15_c503-ocr-lowercase-v1/README.md) | C503 OCR 小写化短训（C405 单变量 follow-up） | 状态：训练与双域探针已完成 | — |
| 2026-12-15 | [C498](../../../experiments/2026-12-15_c498-region-text-leakage-audit/README.md) | C498：C446/C452 答案词复制审计——直接泄漏仅 6/68，不能解释区域阴性 | 结论：可直接复制的目标答案 token 只出现在 6/68 个角色（6 对、5 张图），不是普遍现象 | [区域 Grounding][] |
| 2026-12-15 | [C494](../../../experiments/2026-12-15_c494-top1-direction-audit/README.md) | C494：C472 top1 响应方向的语义与跨图一致性审计 | 结论仅限于“没有观察到明显的关键词类别方向聚类” | — |
| 2026-12-15 | [C484](../../../experiments/2026-12-15_c484-ocr-dedup-v1/README.md) | C484 OCR 去重短训（C405 单变量 follow-up） | 状态：未开跑 | — |
| 2026-12-15 | [C482](../../../experiments/2026-12-15_c482-history-route-audit/README.md) | C482：历史实验路线复核台账 | 结论：值得做一次保存权重的官方 eval + source CE，不值得直接延长… | [多模态接入][] |
| 2026-12-15 | [C474](../../../experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | C474：相同全 mask query 的红/蓝互补目标对——数据可识别性与 source-use 门 | 状态：128 对有效评分完成 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C470](../../../experiments/2026-12-15_c470-hard-negative-reaudit/README.md) | C470：历史路线复核后的难候选审计——code 有信号，原生 Z 仍无直接对应 | — | [损失目标][] |
| 2026-12-15 | [C462](../../../experiments/2026-12-15_c462-ocr-teacher-feasibility/README.md) | C462 OCR 教师信号可行性闸门 | 状态：已完成 256 图教师闸门 | — |
| 2026-12-15 | [C458](../../../experiments/2026-12-15_c458-multipositive-geometry/README.md) | C458：同 scene 多 caption 的集合几何与假负例前提审计（只读，未训练） | 裁决：当前 p0h 直接 Z 的多 caption 训练提案否定停止 | [反塌缩/几何][] |
| 2026-12-15 | [C454](../../../experiments/2026-12-15_c454-flickr-only-control/README.md) | C454 Flickr-only control for C405 OCR pairing | 状态：已完成 2 步预检、100 步训练与 Flickr 双窗口探针 | — |
| 2026-12-15 | [C450](../../../experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计 | [Decoder 输出][]、[区域 Grounding][] |
| 2026-12-15 | [C438](../../../experiments/2026-12-15_c438-ridge-pool2048-400/README.md) | C438：2048 行 ridge 读出 400 步——检索随数据量改善，但健康与绝对精度仍未达标 | 状态：完成 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-15 | [C429](../../../experiments/2026-12-15_c429-text-layer-readout-audit/README.md) | C429 文本/图像分层 ridge 审计：初版缓存混用，p0h 结论已更正 | 状态：初版 raw/layer_ridge.json 的 p0h 解释作废 | [读出/探针][]、[训练/优化][] |
| 2026-12-14 | [2026-12-14_safe-exit-nma1a800](../../../experiments/2026-12-14_safe-exit-nma1a800/README.md) | A800（nma1a800）安全退出归档 — 2026-12-14 | — | [训练/优化][] |
| 2026-12-14 | [C417](../../../experiments/2026-12-14_c417-train4096-teacher-readout/README.md) | C417 新信息源剂量：train4096 配对拟合 → 独立 eval/test512 | — | [读出/探针][] |
| 2026-12-14 | [C415](../../../experiments/2026-12-14_c415-multicaption-scene-readout/README.md) | C415 新信息源：多 caption 场景均值读出 | 状态：只读完成 | [读出/探针][] |
| 2026-12-14 | [C409](../../../experiments/2026-12-14_c409-teacher-cca-topk-audit/README.md) | C409 教师 CCA top-k 共享子空间审计：top1 是真实配对轴，但不足以支撑身份目标 | 状态：只读完成 | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C407](../../../experiments/2026-12-14_c407-minimal-pair-block/README.md) | C407 目标侧最小编辑反事实：id/数据门修复与 δ 先验差分预检 | 状态：未训练、未改默认 | [损失目标][] |
| 2026-12-14 | [C405](../../../experiments/2026-12-14_c405-ocr-pair-v1/README.md) | C405 OCR 作为配对文本：第一版数据通路 pilot | 状态：第一版已完成：数据适配、真实 OCR 流、2 步预检、100 步 B=1/g=4… | — |
| 2026-12-14 | [C403](../../../experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen | [语义对齐][]、[反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [Decoder 源消费][]、[反塌缩/几何][]、[记忆/矩][] |
| 2026-12-14 | [C386](../../../experiments/2026-12-14_c386-word-width-300/README.md) | C386 逐词角宽度 300 步剂量审计：w=0.10 收窄确认，w=0.03 不确定 | 状态：完成 | [Encoder/主干][] |
| 2026-12-14 | [C384](../../../experiments/2026-12-14_c384-multicaption-set-oracle/README.md) | C384 同图多 caption 集合 oracle：不优于随机异图参考，未产生配对特异收益 | 状态：完成 | — |
| 2026-12-14 | [C376](../../../experiments/2026-12-14_c376-hard-anchor-unit-audit/README.md) | C376 审计：C370–C373 把硬锚 ε 用满了，“投影几乎没动/只用 0.6%”是单位误读 | — | — |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-westc-env-smoke/README.md) | C364 — westc4090 新实例环境验证 + 0.3b 短程冒烟 | — | [训练/优化][] |
| 2026-12-14 | [C340](../../../experiments/2026-12-14_c340-semantic-ceiling-audit/README.md) | C340 语义对齐到底缺什么：微平均＝先验加权，恒等坐标零迁移、无标签映射后 9× 机会 | — | [语义对齐][] |
| 2026-12-14 | [C335](../../../experiments/2026-12-14_c335-data-scaling-token-readout/README.md) | C335 数据放大：44 词 / 1936 条随机候选任务，检验 train-fit→test 转化 | 裁决：G0c/G1/G2/G3 全过（G2 用无偏 test） | [归一化/尺度][]、[读出/探针][] |
| 2026-12-14 | [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的… | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C314](../../../experiments/2026-12-14_c314-source-specific-info/README.md) | C314 源 Z 可分特异信息审计 | — | [Decoder 源消费][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[Decoder 源消费][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [2026-12-13_teacher-interface-audit](../../../experiments/2026-12-13_teacher-interface-audit/README.md) | 教师 bank 样本级接口审计：train-center 85/84 是当前唯一稳定对齐，content 仅… | 裁决：教师 bank key 是当前唯一稳定的样本级对齐接口：训练清单中心（v2）在 103… | [语义对齐][]、[记忆/矩][] |
| 2026-12-13 | [C314](../../../experiments/2026-12-13_c314-cloze-g05-ab/README.md) | C314 判别性 cloze 修正协议：G0.5 冻结 reader 可学性 | 裁决：按预注册，主门失败、诊断门成立 → reader/interface 瓶颈 | [Decoder 源消费][] |
| 2026-12-13 | [C311](../../../experiments/2026-12-13_c311-westb4090-env-smoke/README.md) | C311 — westb4090 新实例环境验证 + BF16 + 0.3b 短程冒烟 | — | [训练/优化][] |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [Decoder 源消费][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-13 | [C288](../../../experiments/2026-12-13_c288-query-context-decomposition/README.md) | C280c 查询/可见角色分解与文本上下文置换 | — | — |
| 2026-12-13 | [C284](../../../experiments/2026-12-13_c284-residual-context-shuffle/README.md) | C284 文本上下文行内置换：顺序/搭配贡献一部分可约性，但不是全部 | 裁决：原句顺序/局部搭配解释了一部分文本残差下降，但不是全部 | — |
| 2026-12-13 | [C283](../../../experiments/2026-12-13_c283-sadl-common-gradient-p0h/README.md) | C283：p0h 共同方向梯度与 head 投影核空间只读审计 | — | [训练/优化][] |
| 2026-12-13 | [C275](../../../experiments/2026-12-13_c275-valid-pair-nuisance-null/README.md) | C275 valid 配对 ridge 的长度层内 null：长度不能解释信号，大记忆仍不足 | 裁决：长度层内配对零模型被显著超过 | [记忆/矩][]、[读出/探针][] |
| 2026-12-13 | [C258](../../../experiments/2026-12-13_c258-multipositive-semantic-retrieval/README.md) | C258 多正例语义检索：raw student 未超过置换 null，教师显著有效 | 裁决：“唯一配对 top1 太严格，掩盖了语义近邻”不能解释 raw Z 的失败 | [读出/探针][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练） | [读出/探针][]、[区域 Grounding][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合 | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-13 | [C255](../../../experiments/2026-12-13_c255-multicaption-text-image-audit/README.md) | C255 多 caption 文本→图像审计：五句预测集成未过门禁，均值训练不迁移到单句 | 裁决：主对照 cap0 → 五句预测均值只有 9→10/103 | — |
| 2026-12-13 | [C248](../../../experiments/2026-12-13_c248-predictor-readout-audit/README.md) | C248 predictor/source 教师可读性审计：跨目标回归弱，但同目标 dual 与… | 裁决：必须区分两种“对齐” | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-13 | [C200](../../../experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | 结论（收窄）：P0 bank 读出在 1600 次配对采样处达到 holdout… | [记忆/矩][]、[训练/优化][] |
| 2026-12-12 | [2026-12-12_validator-confusion](../../../experiments/2026-12-12_validator-confusion/README.md) | 验证器伪配对审计：高精度覆盖不足，双向一致性与多正例上界均低 | — | [归一化/尺度][] |
| 2026-12-12 | [2026-12-12_head-load-audit](../../../experiments/2026-12-12_head-load-audit/README.md) | 样本级投影头加载 bug 审计（2026-12-12） | — | — |
| 2026-12-12 | [C233](../../../experiments/2026-12-12_c233-dual-multicaption-agreement/README.md) | C233 五句均值目标下的双预测：语义自预测改善，共同配对仍弱 | 裁决：否定“C230 双预测只有 3–6% 主要是单句措辞噪声”的解释 | [语义对齐][]、[Gauge/故障][] |
| 2026-12-12 | [C231](../../../experiments/2026-12-12_c231-image-pred-multicaption-semantics/README.md) | C231 图像 ridge 的跨措辞语义：同图任一 caption 显著高于机械 null，但全库实例检索仍弱 | 裁决：支持“线性可提取的图像内容含有跨措辞语义成分”，否定“20–25% 首句 top1 完全只是… | [读出/探针][] |
| 2026-12-12 | [C228](../../../experiments/2026-12-12_c228-native-teacher-mask-audit/README.md) | C228 原生 SigLIP 文本 mask 审计：强教师揭示图像→文本可读性被低估 | 裁决：C224 使用的 teacher_text 是传入 pad-valid attention… | [读出/探针][] |
| 2026-12-12 | [C227](../../../experiments/2026-12-12_c227-source-query-pair-quality/README.md) | C227：source 样本特异性、query 占位与数据对应质量联合审计 | 裁决：没有发现大规模图文错配、train–eval 图像泄漏或 other donor 同图/同… | [Decoder 源消费][] |
| 2026-12-12 | [C220](../../../experiments/2026-12-12_c220-image-query-path-token-bottleneck/README.md) | C220：图像 query 实际通路与 token 瓶颈审计 | — | — |
| 2026-12-12 | [C215](../../../experiments/2026-12-12_c215-instance-subspace-d0/README.md) | C215 / D0：实例子空间与共模遮蔽审计——H1′ 未获支持 | 裁决：H1′“共模稳定遮蔽实例方向”未通过 | [反塌缩/几何][] |
| 2026-12-12 | [C211](../../../experiments/2026-12-12_c211-core-semantic-gain/README.md) | C211 shared core 语义增益只读审计：静态 core、final LN 与线性读出都不是主因 | 裁决：H2（后置 LayerNorm 压缩）与 C1（线性读出失效）被否定 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-12 | [C207](../../../experiments/2026-12-12_c207-eval-group-leakage/README.md) | C207 固定评测重复、多 caption 与词义可解码性审计 | 裁决：主 512 holdout 未受同图跨切分重复污染 | [读出/探针][] |
| 2026-12-10 | [C192](../../../experiments/2026-12-10_c192-opposite-dataset/README.md) | C192：最小对立难负例数据集构建 | 裁决理由：data/opposite_region_v1/review/decisions_*.j… | — |
| 2026-12-10 | [C190](../../../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md) | C190：独立 test 复现 correct−shuffle 与核验对立 hard negatives | — | [损失目标][] |
| 2026-12-10 | [C187](../../../experiments/2026-12-10_c187-query-region-g0c/README.md) | C187 G0c：query×region 2×2 交互与上下文增益审计 | — | [区域 Grounding][] |
| 2026-12-10 | [C182](../../../experiments/2026-12-10_c182-window-protocol-audit/README.md) | C182：C176–C180 窗口探针的生产口径核对 | — | [读出/探针][] |
| 2026-12-10 | [C172](../../../experiments/2026-12-10_c172-skip-between/README.md) | C172：跳过非诊断 Cb 计算的性能审计（实施后撤回） | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-10 | [C171](../../../experiments/2026-12-10_c171-uniform-source-oracle/README.md) | C171：统一 source 协议下的 native/学生/答案正对照 | — | [Decoder 源消费][] |
| 2026-12-10 | [C170](../../../experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | 裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的… | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-10 | [C167](../../../experiments/2026-12-10_c167-mask-empty-audit/README.md) | C167：B=1 文本 mask 空目标审计与整 step 计数 | 结论：空 CE 微批不是罕见异常，尤其在短文本中约 11% | — |
| 2026-12-10 | [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-10 | [C151](../../../experiments/2026-12-10_c151-score-valid-mask/README.md) | C151：score/DSM 的 target-valid 协议（默认关闭） | 状态：实现、CPU/A800 预检、百步训练与固定探针评估完成 | [动力学/Flow][] |
| 2026-12-10 | [C150](../../../experiments/2026-12-10_c150-copy-profile/README.md) | C150：消除 Hillis–Steele 扫描中的 clone + 原地切片拷贝 | — | — |
| 2026-12-10 | [C148](../../../experiments/2026-12-10_c148-w1-packing-audit/README.md) | C148：W1 变长 / 有效位置与 packing 边界审计 | — | — |
| 2026-12-10 | [C140](../../../experiments/2026-12-10_c140-spatial-permutation/README.md) | C140：正确图像的 patch 空间置换——CE/rank 只读反事实 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-09 | [C95](../../../experiments/2026-12-09_c95-direction-grad16/README.md) | C95：16 个 B=1 微批的 I2T/T2I 梯度方向与分量审计 | — | [训练/优化][] |
| 2026-12-09 | [C136](../../../experiments/2026-12-09_c136-flickr-pairing-audit/README.md) | C136：普通 Flickr30k parquet 图文同源性全量元数据审计 | — | — |
| 2026-12-09 | [C135](../../../experiments/2026-12-09_c135-sequence-within-v/README.md) | C135：序列内 W/V 谱口径与 within-PR 梯度预检 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-09 | [C133](../../../experiments/2026-12-09_c133-token-source/README.md) | C133：逐 token 跨模态源敏感性的位置分层与 fp32 精度审计 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-09 | [C132](../../../experiments/2026-12-09_c132-pooled-confounds/README.md) | C132：pooled 序列均值的长度与低维共模混杂审计 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-09 | [C122](../../../experiments/2026-12-09_c122-cross-step-adam/README.md) | C122：同谱系跨 step 的 Adam 方向持续性审计 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-09 | [C121](../../../experiments/2026-12-09_c121-autocast-stat-audit/README.md) | C121：C119 之后的二阶/Gram 统计 autocast 审计与精度修复 | — | [记忆/矩][]、[损失目标][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[归一化/尺度][]、[损失目标][]、[训练/优化][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-subspace-audit/README.md) | C118：固定随机子空间谱势的可估计性审计 | — | [反塌缩/几何][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [Encoder/主干][]、[多模态接入][]、[训练/优化][] |
| 2026-12-09 | [C116](../../../experiments/2026-12-09_c116-mbar-diagnostics/README.md) | C116：M̄ 最终窗口口径、EMA 滞后与 W/G/B 只读审计 | — | [记忆/矩][] |
| 2026-12-09 | [C113](../../../experiments/2026-12-09_c113-checkpoint-step-audit/README.md) | C113：同 run 不同 step checkpoint 审计与“负系数同向化”边界 | — | [训练/优化][] |
| 2026-12-09 | [C105](../../../experiments/2026-12-09_c105-random-caption/README.md) | C105：训练时随机选择同图 caption 的百步实验 | — | — |
| 2026-12-09 | [C104](../../../experiments/2026-12-09_c104-multicaption/README.md) | C104：Flickr30k 同图多 caption 检索审计 | — | [读出/探针][] |
| 2026-12-09 | [C102](../../../experiments/2026-12-09_c102-fixed-pair-fit/README.md) | C102：固定16对 CE 优化诊断（不是泛化实验） | — | — |
| 2026-12-09 | [C101](../../../experiments/2026-12-09_c101-data-pairing/README.md) | C101：训练图文配对与原生 SigLIP 读出审计 | — | [读出/探针][] |
| 2026-12-08 | [2026-12-08_p0-direction-conflict](../../../experiments/2026-12-08_p0-direction-conflict/README.md) | P0 跨模态方向梯度审计（LIF 复验 + mask 补充）：共享 core 无稳定方向冲突 | 裁决：两臂均为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[训练/优化][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [反塌缩/几何][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [Decoder 源消费][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-08 | [C85](../../../experiments/2026-12-08_c85-strict-b1-g1/README.md) | C85：真实 Flickr 数据 B=1/g=1 严格单样本更新——有限性通过，配对未改善 | 结论：100 步前向、反向、裁剪、优化器、EMA 与 checkpoint 保存/探针加载均有限完成 | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[损失目标][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-08 | [C72](../../../experiments/2026-12-08_c72-direction-grad/README.md) | C72 B=1 双向跨模态梯度审计：共享 core 未见强抵消或 >10× 失衡 | 裁决：按探针预注册工程规则，结果为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[训练/优化][] |
| 2026-12-08 | [C71](../../../experiments/2026-12-08_c71-train-fit/README.md) | C71 Flickr train-fit 与原生教师对照：强数据信号存在，学生 train 域 CE 仍随机 | 结论：同一 Flickr train 流上的强 no-mask 原生教师检索达 31–32/32… | — |
| 2026-12-08 | [C69](../../../experiments/2026-12-08_c69-decoder-fp32/README.md) | C69 文本 decoder bf16→fp32 精度审计：小候选排序对微小 CE 差高度敏感 | 裁决：后续不得把 32 候选 top1 的 1–2 个样本变化或平均排名的几名差异当作稳定机制效应 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-08 | [C59](../../../experiments/2026-12-08_c59-region-phrase/README.md) | C59 区域—短语细粒度对齐第一阶段：数据可行，学生线性对应未通过 | 裁决：暂不实现区域—短语辅助损失，不进入多正例端到端训练，不扩大 B | [语义对齐][]、[区域 Grounding][] |
| 2026-12-08 | [C55](../../../experiments/2026-12-08_c55-native-text-readout/README.md) | C55 原生 SigLIP 文本读出协议：32/32 可复现，但依赖固定长度、无 mask 的末位路径 | 结论：此前“32/32 原生参照”不是虚构，但也不是 pad/位置无关的句向量结果 | [读出/探针][] |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正 | [损失目标][]、[Gauge/故障][]、[动力学/Flow][] |
| 2026-12-07 | [2026-12-07_native-pair-data-audit](../../../experiments/2026-12-07_native-pair-data-audit/README.md) | 原生 SigLIP 配对数据与 pad-mask 口径审计 | 结论：没有发现 eval 图文样本错配 | — |
| 2026-12-07 | [C47](../../../experiments/2026-12-07_c47-decoder-valid/README.md) | C47 decoder valid 协议审计与 100 步对照（训练进行中，结果待补） | 当前状态：100 步训练与双协议探针完成 | [Decoder 源消费][] |
| 2026-12-07 | [C39](../../../experiments/2026-12-07_c39-flickr-only/README.md) | C39 Flickr-only 训练对照：COCO 混合域不是主要解释 | 裁决：不转默认、不继续数据域扫参 | — |
| 2026-12-07 | [C38](../../../experiments/2026-12-07_c38-train-data-audit/README.md) | C38 训练域与 COCO 同图多 caption 审计 | — | — |
| 2026-12-07 | [C31](../../../experiments/2026-12-07_c31-text-tower-mask/README.md) | C31 冻结 SigLIP 文本塔 mask 反事实：小幅 CE 变化，未恢复配对 | — | [损失目标][] |
| 2026-12-07 | [C30](../../../experiments/2026-12-07_c30-negative-audit/README.md) | C30 32 候选负例审计：未发现精确/近重复图文 | 结论：前 32 条 Flickr30k-val 中没有发现精确/近重复 caption… | — |
| 2026-12-06 | [2026-12-06_teacher-grounding-health](../../../experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — | [损失目标][]、[区域 Grounding][] |
| 2026-12-06 | [2026-12-06_frontend-reader-audit](../../../experiments/2026-12-06_frontend-reader-audit/README.md) | Reader 更新、数据配对与 SigLIP-2 前端审计 | 结论： | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_fixed-pair-memorization](../../../experiments/2026-12-06_fixed-pair-memorization/README.md) | 固定 4 对重复训练：四种配置都未建立样本级对应 | 裁决：四臂都没有在重复 100 步的 4 对上得到可靠 4/4 对应，held-out… | — |
| 2026-12-06 | [2026-12-06_centered-anchor-audit](../../../experiments/2026-12-06_centered-anchor-audit/README.md) | C7 只读逐序列锚审计 | 结论：在本次 64 个样本（32 held-out + 32 train… | [归一化/尺度][] |
| 2026-12-06 | [C10](../../../experiments/2026-12-06_c10-preflight/README.md) | C10 弱方向地板：精确秩 1 梯度边界与 E1 GPU 预检否决 | — | [训练/优化][] |
| 2026-12-05 | [2026-12-05_paired-hsic](../../../experiments/2026-12-05_paired-hsic/README.md) | 配对 HSIC 短程实验：高/低权重与置换检验 | — | [语义对齐][]、[损失目标][] |
| 2026-12-05 | [2026-12-05_flickr-paired-data](../../../experiments/2026-12-05_flickr-paired-data/README.md) | Flickr/COCO 配对数据消融与读取容量诊断 | 结论：在纯 Flickr 配对 eval 上，换图对 CE 的平均影响仍只有约… | [损失目标][] |

## Decoder 文本输出、LM Head 与生成解码（decoder-output-head，25 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Decoder 源消费][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [Decoder 源消费][]、[损失目标][]、[读出/探针][]、[Gauge/故障][] |
| 2026-12-15 | [C531](../../../experiments/2026-12-15_c531-itm-b1-100/README.md) | C531：Z-only 图文匹配判别头（ITM）100 步单臂 | — | — |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[损失目标][]、[读出/探针][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [Decoder 源消费][]、[损失目标][]、[读出/探针][] |
| 2026-12-15 | [C450](../../../experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计 | [数据/评测][]、[区域 Grounding][] |
| 2026-12-14 | [C399](../../../experiments/2026-12-14_c399-frozen-feat-t2i/README.md) | C399 冻结语义场的文本→图像特征生成（臂 A） | 状态：A/B 双臂 100 步完成：均无源使用 | [语义对齐][] |
| 2026-12-14 | [C348](../../../experiments/2026-12-14_c348-frozen-source-rehearsal/README.md) | C348 冻结源 32 样本重复 SFT：解码器能读冻结源（CE gap +0.77 nat）… | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-14 | [C331](../../../experiments/2026-12-14_c331-ema-logit-bias/README.md) | C331 跨 step EMA 类均值 logit 偏置：100 步——去偏消除类吞并，但 C315 的… | — | [语义对齐][]、[记忆/矩][] |
| 2026-12-14 | [C319](../../../experiments/2026-12-14_c319-reference-logit-anchoring/README.md) | C319 参考类均值 logit 锚定：200 步阴性——训练期偏置没有阻止 class-mean 漂移 | — | [语义对齐][] |
| 2026-12-14 | [C317](../../../experiments/2026-12-14_c317-class-balanced-frozen-anchor/README.md) | C317 有界类平衡冻结锚：200 步阴性——漂移不是类先验，而是类均值 logit 偏置 | — | [语义对齐][] |
| 2026-12-13 | [C293](../../../experiments/2026-12-13_c293-text-head-nonlinear-recoverability/README.md) | C293 文本 token 身份的非线性 MLP 可恢复性 | 裁决：严格 nonlinear-rescue 门槛未通过 | [读出/探针][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [归一化/尺度][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C267](../../../experiments/2026-12-13_c267-text-head-only-sft/README.md) | C267 head-only 文本 SFT：held-out CE 稳定下降，绝对内容恢复仍不完整 | 裁决：相对泛化门禁通过：fit64 CE −0.780，train-holdout/eval 均约… | [读出/探针][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [Decoder 源消费][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [读出/探针][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-13 | [C261](../../../experiments/2026-12-13_c261-text-decoder-clean-z-fit/README.md) | C261 decoder-only clean-Z SFT：400 行有限拟合、不迁移；16 行重复记忆恶化… | 裁决：400 行主实验只让 fit64 all-valid CE 降 0.327 nats（未达… | [Decoder 源消费][]、[记忆/矩][] |
| 2026-12-13 | [C256](../../../experiments/2026-12-13_c256-asv-masked-view-minimal/README.md) | C256 ASV-D 最小 masked-view 验证器：可训练、无跨模态迁移 | 裁决：机制激活且未造成 NaN/OOM，但没有显示 raw/centered 跨模态、教师… | [多模态接入][] |
| 2026-12-12 | [C238](../../../experiments/2026-12-12_c238-asym-i2t-200/README.md) | C238 非对称 i2t 的 200 步延伸：head 信号未继续增长，content 指标不动，门禁失败 | 裁决：i2t-only 的头空间信号没有从 100 步的 4/103 继续增长（200 步为… | [损失目标][] |
| 2026-12-11 | [C196](../../../experiments/2026-12-11_c196-polar-head-train/README.md) | C196 polar 文本 head：冻结与逐步回拉（2026-12-11） | — | [Encoder/主干][] |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [反塌缩/几何][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-10 | [C181](../../../experiments/2026-12-10_c181-decoder-use/README.md) | C181：reader 增量使用、源身份选择性与 decoder 文本 Z 对照 | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-10 | [C174](../../../experiments/2026-12-10_c174-text-answer-oracle/README.md) | C174：逐 token 干净答案序列 oracle | — | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[损失目标][]、[数据/评测][]、[训练/优化][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [反塌缩/几何][]、[损失目标][]、[读出/探针][] |

## Decoder 源消费、reader 与源条件通路（decoder-source，139 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C695](../../../experiments/2026-12-19_c695-sap-bounded-out-proj/README.md) | C695 SAP + 余弦 Q/K + 固定线性增益 g=ρ + 固定范数 out_proj 投影（K=out_std·d） | 状态：COMPLETED —— `source_health_fail`（G0–G3 PASS、G4/G5 FAIL；natural96 CE/top1 `7.556/.1418`；msg/h `1.6154`、raw msg/h `7.9146`、Δno_cross_attn `−1.6947`；Frobenius K 不约束谱增益） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C693](../../../experiments/2026-12-19_c693-sap-cosine-linear-gain/README.md) | C693 SAP stop-grad 300 + decoder cross-attn 余弦 Q/K + 固定线性增益 g=ρ（seed42） | 状态：COMPLETED —— `mechanism_fail`（G0–G4 PASS、G5 FAIL；source512 ΔCE `+.0900` CI 正、natural96 CE/top1 `5.861/.1628`；msg/h `.5192`、Δno_cross_attn `−.2881`；覆盖读数探针 caveat 待 C694） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步（seed42；G4 source health 边界） | 状态：COMPLETED —— `source_health_fail`（G0/G1/G2/G3 PASS、G4 FAIL；source512 ΔCE `+.116` CI `[-.0094,.2484]`、natural96 CE/top1 `6.461/.1225`；不扫参，转只读 source/message 诊断） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[读出/探针][]、[Decoder 源消费][] |
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Encoder/主干][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-16 | [C554](../../../experiments/2026-12-16_c554-reader-bypass/README.md) | C554 reader 尾部旁路 100 步 A/B：δ 大幅收窄但 G1 未过、β 近零（未被吸收为 0） | 状态：未过预注册 G1（negative 分支） | [Encoder/主干][] |
| 2026-12-15 | [2026-12-15_e5-token-source-necessity](../../../experiments/2026-12-15_e5-token-source-necessity/README.md) | E5：token 级源必要性审计 → 条件式 token 监督 | 状态：预注册写定 | [数据/评测][] |
| 2026-12-15 | [2026-12-15_e3-frozen-consumer](../../../experiments/2026-12-15_e3-frozen-consumer/README.md) | E3：冻结生成消费者（最小仪器） | 状态：E3 正式 512 行 + E3b 深度对照均完成：主臂 G0 通过、G1 失败 | [数据/评测][] |
| 2026-12-15 | [C535](../../../experiments/2026-12-15_c535-snc-count-ab/README.md) | C535 SNC 计数任务 A/B：机制显著，但 G3/G2 不过、主门符号写错，不能判… | 状态：证据不足 / 不可转默认 | — |
| 2026-12-15 | [C534](../../../experiments/2026-12-15_c534-snc-loss-smoke/README.md) | C534：SNC 损失实现与 CPU 冒烟（opt-in，默认关闭） | 状态：实现完成、冒烟通过、未训练 | [损失目标][]、[训练/优化][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [损失目标][]、[读出/探针][]、[Gauge/故障][]、[Decoder 输出][] |
| 2026-12-15 | [C529](../../../experiments/2026-12-15_c529-count-source-gate/README.md) | C529：计数源门（T-C）+ 无 decoder 的 reader 带宽探针（只读） | 状态：形式裁决 NO_POWER（L1 未过冻结门槛），但得到三条比裁决更有信息量的事实，其中… | [读出/探针][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [损失目标][]、[读出/探针][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-15 | [C523](../../../experiments/2026-12-15_c523-sccv-source-verification/README.md) | C523：SCCV —— 让 CE 无法靠位置先验满足的同 caption 反事实验证（设计 + 预注册… | — | — |
| 2026-12-15 | [C521](../../../experiments/2026-12-15_c521-region-erasure-gate/README.md) | C521：区域擦除式归因判据的只读闸门 | 状态：GATE_INVALID_READOUT（两条读数都测不了这个判据；见 §4） | [区域 Grounding][] |
| 2026-12-15 | [C519](../../../experiments/2026-12-15_c519-synthetic-ce-source-conditioning/README.md) | C519：合成 top-down cross-text CE 是否创造 decoder 源条件化（CE-on… | 裁决（冻结）：ZERO_ONLY_STOP | — |
| 2026-12-15 | [C517](../../../experiments/2026-12-15_c517-synthetic-attribute-source-gate/README.md) | C517：合成属性源门（T-S，只读） | 状态：TASK_PRIOR_TOO_STRONG | [读出/探针][] |
| 2026-12-15 | [C513](../../../experiments/2026-12-15_c513-synthetic-decoder-source-ce/README.md) | C513：合成因子上的 decoder source-CE 基线（p0h，只读） | 状态：BASELINE_FLAT_ON_PAIRING | — |
| 2026-12-15 | [C511](../../../experiments/2026-12-15_c511-synthetic-source-ce-preflight/README.md) | C511 / S27：合成 K 因子 query 前提核验与 Lean 下界（无训练） | — | [数据/评测][]、[训练/优化][] |
| 2026-12-15 | [C505](../../../experiments/2026-12-15_c505-source-necessary-content-gate/README.md) | C505：p0h_s400 图像源必要性门（只读） | 状态：SOURCE_USE_PARTIAL，但不支持“正确视觉内容被选择” | [读出/探针][] |
| 2026-12-15 | [C490](../../../experiments/2026-12-15_c490-c464-decoder-bridge-feasibility/README.md) | C490：decoder own/other/zero 管线可行性——16 行区间跨 0，不构成源特异性 | — | [读出/探针][] |
| 2026-12-15 | [C488](../../../experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | C488：C464 同配方恢复 run——官方 eval512 几何弱迁移通过，reader/decoder… | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-15 | [C480](../../../experiments/2026-12-15_c480-crossce-source-vjp-anchor/README.md) | C480：cross-CE 源 token VJP 对冻结锚空间的一阶耦合 | 状态：完成（p0h，两窗口 32/31 有效行）… | [语义对齐][]、[损失目标][] |
| 2026-12-15 | [C474](../../../experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | C474：相同全 mask query 的红/蓝互补目标对——数据可识别性与 source-use 门 | 状态：128 对有效评分完成 | [损失目标][]、[数据/评测][] |
| 2026-12-15 | [C452](../../../experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成 | [损失目标][]、[区域 Grounding][] |
| 2026-12-15 | [C446](../../../experiments/2026-12-15_c446-region-source-necessity/README.md) | C446：C192 区域源必要预检——教师 crop 可解，学生未显示稳定区域特异性 | 状态：只读完成 | [区域 Grounding][] |
| 2026-12-15 | [C436](../../../experiments/2026-12-15_c436-ridge-independent-test/README.md) | C436：ridge400 独立行复现——实例迁移通过，反塌缩/语义/decoder 迁移未通过 | 状态：完成 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-15 | [C423](../../../experiments/2026-12-15_c423-source-token-structure/README.md) | C423 源 token 的均值、残差与顺序：p0h 两窗口只读消融 | 状态：完成 | [损失目标][]、[Encoder/主干][] |
| 2026-12-15 | [C421](../../../experiments/2026-12-15_c421-source-frame-calibration/README.md) | C421 源 token 坐标校准：pooled 帧修正能否改变 decoder 源特异性 | 状态：正式远程 GPU CE 未完成 | [语义对齐][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_source-necessity-quotient](../../../experiments/2026-12-14_source-necessity-quotient/README.md) | G1 源必要性基线：实例身份被语义子空间遮蔽，商空间里训练增益 5.5× | 结论据此收紧为：锚项比 init 略好（−0.035 nat，CI 排除 0），主目标破坏… | [读出/探针][] |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [C397](../../../experiments/2026-12-14_c397-reader-extra-slots/README.md) | C397 reader 带宽/接口：top-k、extra slots 与 slot 专用输出投影预检均为阴性 | 结论：固定锐化只改变支撑，不提高有效秩，且降低 RSA | [多模态接入][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [反塌缩/几何][]、[记忆/矩][]、[数据/评测][] |
| 2026-12-14 | [C385](../../../experiments/2026-12-14_c385-discriminative-target-z-oracle/README.md) | C385 内容/稀有词目标能否提高 top-down 特异性：梯度共享下降，donor gap 仍近零 | 状态：完成 | [训练/优化][] |
| 2026-12-14 | [C383](../../../experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | C383 source-Z 优化 oracle：能降低 CE，但不形成稳定身份间隔（p0h，8 行） | — | [读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C382](../../../experiments/2026-12-14_c382-t2i-source-sensitivity/README.md) | C382 T→I 图像重建的文本源敏感性：p0h 几乎为零（只读） | 状态：p0h 初始化基线完成 | [损失目标][] |
| 2026-12-14 | [C380](../../../experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md) | C380 词级语义到 decoder/instance 的迁移：词 AP 复现，源身份仍为零（100 步） | 状态：100 步 control/pooled 完成，word/source/ridge 探针完成 | [读出/探针][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | C377 稠密几何骨架 + 任务项对 Z 阻断梯度（已完成，准确率门未过） | 状态：主臂与去蒸馏副臂均完成 | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-14 | [C372](../../../experiments/2026-12-14_c372-recon-image-side/README.md) | C372 稠密像素重建 + 硬锚：梯度变强但被 image_decoder 吸收（已跑） | 状态：已跑（nma1a800，exit 0） | [损失目标][]、[训练/优化][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364b-centered-source-captioning/README.md) | C364b 去 bag 的源视图训练臂：opt-in 已实现、默认关闭、未启动（D6 给出去 bag… | 状态：implemented_default_off | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-centered-token-readout/README.md) | C352 token 读出分解 + 源通道分解：准确率活在每图 bag 码，逐 token 项可拟合但源盲… | — | [归一化/尺度][]、[读出/探针][] |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-frozen-source-full/README.md) | C350 冻结源全训练读出：校准蒸馏 + 冻结源首次同时给出 val CE<ln16、+0.56 nat… | 状态：四条 100 步臂已跑（nma1a800，exit 0） | [损失目标][]、[读出/探针][] |
| 2026-12-14 | [C348](../../../experiments/2026-12-14_c348-frozen-source-rehearsal/README.md) | C348 冻结源 32 样本重复 SFT：解码器能读冻结源（CE gap +0.77 nat）… | 状态：已跑（nma1a800，exit 0） | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-14 | [C344](../../../experiments/2026-12-14_c344-source-word-readout/README.md) | C344 源词读出加性 logits 路径：已实现、默认关闭、CPU 冒烟通过，预检待主机 | — | [读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C343](../../../experiments/2026-12-14_c343-readout-distill/README.md) | C343 读出教师蒸馏：own CE 首次跌破 ln16（2.69–2.72），但 token 秩塌到… | 结论：信息与线性读出都在，缺的是每样本的稠密信号 | [损失目标][]、[读出/探针][] |
| 2026-12-14 | [C337](../../../experiments/2026-12-14_c337-cloze-direct-access/README.md) | C337 source-necessary cloze + 源 token 直连 decoder：100… | 结论：即使把源 token 直接放进 decoder、且任务在数学上只有"用源"才能低于 ln16… | — |
| 2026-12-14 | [C333](../../../experiments/2026-12-14_c333-combined-cloze-readout/README.md) | C333 reader + token 组合读出：只读判断两条接口是否互补 | 裁决：主门失败 | [读出/探针][] |
| 2026-12-14 | [C332](../../../experiments/2026-12-14_c332-source-direct-access/README.md) | C332 源 token 直连 decoder：100 步后 own CE −0.74 nat，但… | — | — |
| 2026-12-14 | [C330](../../../experiments/2026-12-14_c330-token-cloze-encoder/README.md) | C330 token-level per-position selector：绕开 reader 的… | 裁决：G1a（after own ≥ max(0.25,… | [Encoder/主干][] |
| 2026-12-14 | [C328](../../../experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/README.md) | C328 固定词表 + 常数 query：把 source 变成样本间唯一变量 | 裁决：Phase 0 GO | — |
| 2026-12-14 | [C327](../../../experiments/2026-12-14_c327-local-context-cloze-g1/README.md) | C327 local-context cloze G1：100/400 步双失败，source… | — | — |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-swap-margin/README.md) | C325 源交换重建 margin（qres=0）100 步双臂：阴性；qres=0 让 attention… | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-specificity-diagnostic/README.md) | C325 G0 只读诊断：跨模态 decoder 对源几乎不变——瓶颈在 reader 的源汇聚，不在… | 结论修正：源不变性不只是"256-token 平均稀释"，而是 reader 输出的 Z… | — |
| 2026-12-14 | [C315](../../../experiments/2026-12-14_c315-source-info-nonlinear/README.md) | C315 源 Z 的非线性 / 注意力探针 | — | [读出/探针][] |
| 2026-12-14 | [C314](../../../experiments/2026-12-14_c314-source-specific-info/README.md) | C314 源 Z 可分特异信息审计 | — | [数据/评测][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[读出/探针][]、[多模态接入][]、[数据/评测][] |
| 2026-12-13 | [C316](../../../experiments/2026-12-13_c316-reader-frozen-head-cloze/README.md) | C316 reader-only frozen-head cloze：冻结读出下训练 reader | 裁决：失败 | [读出/探针][] |
| 2026-12-13 | [C314](../../../experiments/2026-12-13_c314-cloze-g05-ab/README.md) | C314 判别性 cloze 修正协议：G0.5 冻结 reader 可学性 | 裁决：按预注册，主门失败、诊断门成立 → reader/interface 瓶颈 | [数据/评测][] |
| 2026-12-13 | [C308](../../../experiments/2026-12-13_c308-reader-position-message-geometry/README.md) | C308：逐目标位置 reader 消息几何——换图主要产生序列共同偏移 | 裁决：两窗均支持“z_other−z_own 主要是序列共同偏移”的描述：共同能量占… | [反塌缩/几何][] |
| 2026-12-13 | [C306](../../../experiments/2026-12-13_c306-c302-predictor-samepoint100/README.md) | C306 C302 同点 predictor 条件生成 100 步：未显示稳定 source/配对收益 | 裁决：证据不足，不转默认，不据此延长或扫参 | — |
| 2026-12-13 | [C305](../../../experiments/2026-12-13_c305-reader-clean-text-source-oracle/README.md) | C305 reader clean-text-source oracle：远程实例切换，原始结果未回收… | — | — |
| 2026-12-13 | [C303](../../../experiments/2026-12-13_c303-urgc-source-gate-b-arm/README.md) | C303 URGC T0+T1 短训：B=1 训练可行，但图像源依赖门在两个窗口都未打开 | 裁决：训练健康成立、调度按设计执行（生成项 100 步恒为 0），但源依赖门在 step 400… | [损失目标][] |
| 2026-12-13 | [C302](../../../experiments/2026-12-13_c302-masked-query-reader-token-readout/README.md) | C302 masked-query token 读出：query 仅有有限先验，own-image… | 裁决：reader 没有在 query 之上增加可读出的目标 token 身份 | [读出/探针][] |
| 2026-12-13 | [C299](../../../experiments/2026-12-13_c299-reader-decoder-token-use/README.md) | C299：clean-text 可读性与 masked-query reader/decoder 使用的逐… | 裁决：在 C294 odd-content 可连接的高频 open-class 目标上… | [读出/探针][] |
| 2026-12-13 | [C298](../../../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象… | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效 | [语义对齐][]、[损失目标][]、[训练/优化][] |
| 2026-12-13 | [C296](../../../experiments/2026-12-13_c296-context-specificity/README.md) | C296 文本上下文特异性与 decoder 使用分解 | 状态：已完成两个正式窗口的六臂对照 | — |
| 2026-12-13 | [C295](../../../experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) | C295 合成单因子 donor margin：after 评价缓存失效，结论由 C298… | 状态：原 after source 结果作废 | [损失目标][]、[训练/优化][] |
| 2026-12-13 | [C291](../../../experiments/2026-12-13_c291-full-text-decoder-freeze100/README.md) | C291 完整 text-decoder 冻结：优化剂量下降，但 source 收益跨窗反转、raw Z… | 裁决：机制按设计成立，研究假设未通过稳定复现 | — |
| 2026-12-13 | [C290](../../../experiments/2026-12-13_c290-reader-delta-intervention/README.md) | C290 reader 输出差分放大与同范数随机方向干预 | 裁决：general perturbation / 证据不足 | — |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [反塌缩/几何][]、[损失目标][]、[数据/评测][] |
| 2026-12-13 | [C287](../../../experiments/2026-12-13_c287-synthetic-semantic-capacity/README.md) | C287 合成因子能力 sanity check：source 条件使用可增强，raw/共享 pooled… | 裁决：能力混合 / 不支持直接宣布对齐成功 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-13 | [C285](../../../experiments/2026-12-13_c285-failure-layer-token-reader-adam/README.md) | C285：失败层的三项只读定位——token 保持、reader 源消息、Adam 更新 | 结论：失败不是“final 文本 Z 完全没有 token 信息”，也不是“bank 梯度主导实际… | [训练/优化][] |
| 2026-12-13 | [C281](../../../experiments/2026-12-13_c281-learnability-prediction-counterfactual/README.md) | C281 可纠正性与预测级反事实：梯度残差预测局部优化响应，不预测语义/source 价值 | 裁决：C278 的去共模残差梯度稳定预测同一配对随后 3 次局部更新的损失下降（ρ=.64/.77… | [训练/优化][] |
| 2026-12-13 | [C268](../../../experiments/2026-12-13_c268-head-only-decoder-control/README.md) | C268 head-only decoder-only 对照：复现大部分泛化，C267 的 head… | 裁决：decoder 对 head-only 输入分布的适应解释了 C267 的大部分 CE 改善 | [读出/探针][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [读出/探针][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [反塌缩/几何][]、[归一化/尺度][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C261](../../../experiments/2026-12-13_c261-text-decoder-clean-z-fit/README.md) | C261 decoder-only clean-Z SFT：400 行有限拟合、不迁移；16 行重复记忆恶化… | 裁决：400 行主实验只让 fit64 all-valid CE 降 0.327 nats（未达… | [记忆/矩][]、[Decoder 输出][] |
| 2026-12-13 | [C260](../../../experiments/2026-12-13_c260-text-source-mean-baseline/README.md) | C260 文本条件生成的源先验与 decoder 可达性：正确图像源不优于训练均值 | 裁决：own 图像源相对 train512 全局/逐位置均值源没有任务特异优势 | — |
| 2026-12-13 | [C254](../../../experiments/2026-12-13_c254-teacher-g-source-counterfactual/README.md) | C254 教师 g-source 反事实：无配对特异增益，追加 g 甚至轻微恶化 CE | 裁决：主指标 CE(content+other-g) − CE(content+own-g) =… | — |
| 2026-12-13 | [C248](../../../experiments/2026-12-13_c248-predictor-readout-audit/README.md) | C248 predictor/source 教师可读性审计：跨目标回归弱，但同目标 dual 与… | 裁决：必须区分两种“对齐” | [读出/探针][]、[数据/评测][] |
| 2026-12-12 | [C237](../../../experiments/2026-12-12_c237-dual-prediction-error-decomposition/README.md) | C237 双预测误差分解：单侧误差足以破坏配对，decoder 有序列级响应但缺 token 定向移动 | 裁决：不能把低双预测 top1 直接等同于联合几何完全缺失 | — |
| 2026-12-12 | [C227](../../../experiments/2026-12-12_c227-source-query-pair-quality/README.md) | C227：source 样本特异性、query 占位与数据对应质量联合审计 | 裁决：没有发现大规模图文错配、train–eval 图像泄漏或 other donor 同图/同… | [数据/评测][] |
| 2026-12-12 | [C226](../../../experiments/2026-12-12_c226-decoder-donor-token-contrast/README.md) | C226 decoder 同位 donor-token logit：未发现稳定的 donor 词汇移动 | 裁决：other source 没有把相同位置的 decoder logits 稳定推向… | [损失目标][] |
| 2026-12-12 | [C225](../../../experiments/2026-12-12_c225-decoder-source-information-link/README.md) | C225 图像 source 到真实文本 decoder：other 对正确目标 CE/logit… | 裁决：other−own CE 平均 +0.000177 nats，95% paired CI… | — |
| 2026-12-12 | [C224](../../../experiments/2026-12-12_c224-reader-source-information/README.md) | C224 source/query/reader 可读性与源跟随：跨模态信号弱，reader 并非忽略… | 裁决：同模态信息高度可读，跨模态配对信息弱 | [读出/探针][] |
| 2026-12-12 | [C223](../../../experiments/2026-12-12_c223-p0h-image-source-mean-baseline/README.md) | C223 图像跨模态源敏感性与均值基线：p0h 图像 MSE 未超过训练平均图 | 裁决：p0h 在两个窗口的图像 MSE 都略差于训练 512 行像素均值基线 | — |
| 2026-12-12 | [C212](../../../experiments/2026-12-12_c212-source-teacher-strata/README.md) | C212 source-CE 的教师可辨识性分层：未复现，停止训练化 | 裁决：否定“教师越能辨识的样本，学生正确图像源的 CE 优势越大”这一当前配方假设 | — |
| 2026-12-12 | [C205](../../../experiments/2026-12-12_c205-pooled-crossattn-readout/README.md) | C205 pooled → 样本条件 cross-attention 只读读出实验 | 裁决：否定 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-12 | [C202](../../../experiments/2026-12-12_c202-image-text-source-sensitivity/README.md) | C202：对称 image→text token 路由的文本源敏感性预检 | — | [多模态接入][] |
| 2026-12-10 | [C184](../../../experiments/2026-12-10_c184-target-logit-readout/README.md) | C184：目标 logit 分解与 decoder 逐层 readout | — | [读出/探针][] |
| 2026-12-10 | [C181](../../../experiments/2026-12-10_c181-decoder-use/README.md) | C181：reader 增量使用、源身份选择性与 decoder 文本 Z 对照 | — | [读出/探针][]、[Decoder 输出][] |
| 2026-12-10 | [C179](../../../experiments/2026-12-10_c179-reader-components/README.md) | C179：分离 reader 的 source message 与 q 残差尺度 | — | [归一化/尺度][] |
| 2026-12-10 | [C178](../../../experiments/2026-12-10_c178-reader-scale/README.md) | C178：固定 query、隔离 reader 输出尺度的 CE 反事实 | — | [归一化/尺度][] |
| 2026-12-10 | [C172](../../../experiments/2026-12-10_c172-skip-between/README.md) | C172：跳过非诊断 Cb 计算的性能审计（实施后撤回） | — | [数据/评测][]、[训练/优化][] |
| 2026-12-10 | [C171](../../../experiments/2026-12-10_c171-uniform-source-oracle/README.md) | C171：统一 source 协议下的 native/学生/答案正对照 | — | [数据/评测][] |
| 2026-12-10 | [C170](../../../experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | 裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的… | [数据/评测][]、[区域 Grounding][] |
| 2026-12-10 | [C169](../../../experiments/2026-12-10_c169-pre-post-ln/README.md) | C169：关系核心与 reader 的 Pre-LN / Post-LN 对照 | — | — |
| 2026-12-10 | [C165](../../../experiments/2026-12-10_c165-decoder-reach/README.md) | C165（decoder-reach）：额外训练 text decoder 的固定 8 对对照 | — | — |
| 2026-12-10 | [C164](../../../experiments/2026-12-10_c164-reader-reach/README.md) | C164：额外训练 reader 的固定 8 对跨模态 CE 对照 | — | — |
| 2026-12-10 | [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — | [数据/评测][]、[区域 Grounding][] |
| 2026-12-10 | [C154](../../../experiments/2026-12-10_c154-phrase-box-oracle/README.md) | C154：phrase–box source intervention oracle | — | [区域 Grounding][] |
| 2026-12-10 | [C144](../../../experiments/2026-12-10_c144-reader-qk-vout/README.md) | C144：reader Q/K 与 V/out 的固定16对可优化性分诊 | 结论： | — |
| 2026-12-10 | [C142](../../../experiments/2026-12-10_c142-attention-conditions/README.md) | C142：reader attention 的 query 条件性与 own/non-own 差异——只读诊断 | — | — |
| 2026-12-10 | [C141](../../../experiments/2026-12-10_c141-reader-source-identity/README.md) | C141：reader pooled 消息的源身份与 query×source 交互——只读探针 | — | [读出/探针][]、[Encoder/主干][] |
| 2026-12-09 | [C97](../../../experiments/2026-12-09_c97-source-gradient/README.md) | C97：own/other/zero 源交换的 CE 梯度敏感性 | — | [训练/优化][] |
| 2026-12-09 | [C133](../../../experiments/2026-12-09_c133-token-source/README.md) | C133：逐 token 跨模态源敏感性的位置分层与 fp32 精度审计 | — | [数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C123](../../../experiments/2026-12-09_c123-adam-component/README.md) | C123：reader 的 Adam 方向逐损失线性分解 | — | [损失目标][]、[训练/优化][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [归一化/尺度][]、[损失目标][]、[数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C117](../../../experiments/2026-12-09_c117-decoder-grad-block/README.md) | C117：跨模态文本 CE 的 decoder 参数梯度阻断 | — | [训练/优化][] |
| 2026-12-09 | [C115](../../../experiments/2026-12-09_c115-source-identity/README.md) | C115：固定集 CE 下降中的源身份与参数路径分解 | — | [读出/探针][] |
| 2026-12-09 | [C111](../../../experiments/2026-12-09_c111-multisource-ranking/README.md) | C111：同 step 多源 logistic CE ranking 百步实验 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-09 | [C100](../../../experiments/2026-12-09_c100-target-logit-margin/README.md) | C100：目标 logit 差 other-source margin 百步实验 | — | [损失目标][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [损失目标][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C81](../../../experiments/2026-12-08_c81-offdiag-crosscov/README.md) | C81：LIF 文本 offdiag 新窗口复验与 reader-aligned \(C_{IT}\) 预测 | 裁决： | [语义对齐][] |
| 2026-12-08 | [C69](../../../experiments/2026-12-08_c69-decoder-fp32/README.md) | C69 文本 decoder bf16→fp32 精度审计：小候选排序对微小 CE 差高度敏感 | 裁决：后续不得把 32 候选 top1 的 1–2 个样本变化或平均排名的几名差异当作稳定机制效应 | [数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C68](../../../experiments/2026-12-08_c68-reader-q-skip/README.md) | C68 Reader q 残差反事实：移除 q 捷径损害 CE，配对方向跨 checkpoint 不稳定 | 裁决：不实施 q=0、不训练 q 门控、不扫描 g | [训练/优化][] |
| 2026-12-08 | [C66](../../../experiments/2026-12-08_c66-q-spiking-adapter/README.md) | C66 CrossModalReader Q 支路 LIF/GELU 适配器：实现、Lean/CPU 门禁与… | 状态：默认 none | [Encoder/主干][]、[多模态接入][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | 结论： | [训练/优化][]、[区域 Grounding][] |
| 2026-12-08 | [C57](../../../experiments/2026-12-08_c57b-online-only/README.md) | C57b online-only 文本塔 no-mask：线性可读性仍在，直接配对与 source 方向未改善 | 裁决：不转默认、不扫 mask 变体/权重/λ/长度、不延长，本轮不再新增组合臂 | [读出/探针][] |
| 2026-12-08 | [C52](../../../experiments/2026-12-08_c52-content-only-ce/README.md) | C52 非特殊内容词-only dense CE：未恢复内容词或样本级配对 | 裁决：不转默认、不扫 special 列表/目标比例/权重、不延长、不扩大 B | [损失目标][] |
| 2026-12-08 | [C49](../../../experiments/2026-12-08_c49-cross-pred-route/README.md) | C49 cross-prediction reader 路由修复：消除目标/源角色互换，配对仍未恢复 | 裁决：保留正确路由，不把旧 cross_pred 曲线当作正确实现的证据 | [损失目标][]、[多模态接入][] |
| 2026-12-07 | [C47](../../../experiments/2026-12-07_c47-decoder-valid/README.md) | C47 decoder valid 协议审计与 100 步对照（训练进行中，结果待补） | 当前状态：100 步训练与双协议探针完成 | [数据/评测][] |
| 2026-12-07 | [C44](../../../experiments/2026-12-07_c44-source-path-gain/README.md) | C44 reader 源通路增益与文本 oracle：不是简单的 attention 幅度过弱 | 裁决：不实施 attention/residual 增益，不新增 pooled 或 oracle… | — |
| 2026-12-07 | [C37](../../../experiments/2026-12-07_c37-token-ce-delta/README.md) | C37 逐目标 token 的 other−own CE：词频/内容词分层无跨窗口稳定信号 | 结论：没有发现可支持加权 CE 的稳定分层 | — |
| 2026-12-07 | [C32](../../../experiments/2026-12-07_c32-reader-isolation/README.md) | C32 reader-only 隔离训练：一般源效用增强，候选配对仍未恢复 | 裁决：不转默认、不延长、不扫 lr/权重 | [训练/优化][] |
| 2026-12-07 | [C29](../../../experiments/2026-12-07_c29-reader-fixed4/README.md) | C29 固定 4 对 reader/decoder 拟合：能记忆但不迁移 | 裁决：通路可以记忆 4 对，但没有 held-out 配对泛化 | [记忆/矩][] |
| 2026-12-07 | [C28](../../../experiments/2026-12-07_c28-relation-field/README.md) | C28 低秩乘性关系 reader：弱正间隔未转化为正确选择，不转默认 | 裁决：不转默认、不扫 K/r/η/lr、不延长、不扩大 B | — |
| 2026-12-07 | [C27](../../../experiments/2026-12-07_c27-allmask-cf/README.md) | C27 全 mask query + other-source CE margin：single-other… | 裁决：不转默认、不扫权重/margin、不延长、不扩大 B | [损失目标][]、[读出/探针][] |
| 2026-12-07 | [C26](../../../experiments/2026-12-07_c26-allmask-zero-util/README.md) | C26 全 mask query：zero utility 增强一般图像源使用，但未建立正确配对 | 裁决：不转默认、不扫权重/margin、不延长 | [损失目标][] |
| 2026-12-07 | [C25](../../../experiments/2026-12-07_c25-zero-util/README.md) | C25 zero-attention source utility：候选 CE 间隔小正… | 裁决：不转默认、不扫权重/margin、不延长 | [读出/探针][] |
| 2026-12-07 | [C21](../../../experiments/2026-12-07_c21-cf-siglip-frozen/README.md) | C21 高秩 SigLIP 冻结 + own/other CE margin：首窗口弱正，第二窗口未复现 | 裁决：不转默认、不扫权重/margin、不追加 full-detach 对照 | [损失目标][] |
| 2026-12-06 | [2026-12-06_frontend-reader-audit](../../../experiments/2026-12-06_frontend-reader-audit/README.md) | Reader 更新、数据配对与 SigLIP-2 前端审计 | 结论： | [Encoder/主干][]、[数据/评测][] |
| 2026-12-05 | [2026-12-05_source-path-diagnosis](../../../experiments/2026-12-05_source-path-diagnosis/README.md) | Source-path 诊断：Z/V、注意力、reader 与 logits 的样本差异 | — | — |
| 2026-12-05 | [2026-12-05_cross-text-allmask](../../../experiments/2026-12-05_cross-text-allmask/README.md) | 跨模态 query 去捷径：CE / cross_pred 全 mask 短程对照 | — | [损失目标][] |
| 2026-12-05 | [2026-12-05_counterfactual-source](../../../experiments/2026-12-05_counterfactual-source/README.md) | Other-source 反事实 CE 排序：stop-grad 与完整差分对照 | — | [损失目标][]、[训练/优化][] |

## 动力学、Flow/Score、动作与轨迹（dynamics-flow-action，13 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-20 | [C763](../../../experiments/2026-12-20_c763-flow-condition-leak-diagnosis/README.md) | C763 Flow 条件使用失败只读诊断与线性插值泄漏命题（C744/C740 归档历史 + 静态源码） | 预注册裁决 `inconclusive_or_mechanical_fail`：G0/G1/G2 PASS（shortcut 相对误差 `4.93e-12`；C744 Δ_psi/Δ_flow last50 `3.17×`、eval `7.56×`），G3 C740 train last50 子门 FAIL（`1.36×`、`.00577>.005`）；eval-seen C740 `4.19×`；heldout 两臂 ≈0/负 | [区域 Grounding][] |
| 2026-12-19 | [C744](../../../experiments/2026-12-19_c744-z-transform-amplitude-simplified/README.md) | C744 C740 简化指令集对照（5 训练指令：identity + 4 亮度幅度） | 裁决：`base_gates_fail`（G5/G6/G7 全 PASS：方向共享修复 `.931`/`.835`、alpha 比 `4.36`/`2.59`；PSCO G1/G2 PASS；Flow G1 端点 `.9817×` 与 G2 cond Δ `.00091` FAIL） | [区域 Grounding][] |
| 2026-12-19 | [C740](../../../experiments/2026-12-19_c740-z-transform-amplitude-calibration/README.md) | C740 相对区域头幅度校准与方向学习（8 指令含幅度对） | 裁决：`base_gates_fail`（幅度序 G5 PASS：alpha 比 `4.58`/`2.41`；方向语义 G7 PASS；Flow 条件使用 G2 FAIL：cond Δ `.00133` < `.00811`；同向方向共享 G6 FAIL：brighten `.754 < .80`） | [区域 Grounding][] |
| 2026-12-19 | [C734](../../../experiments/2026-12-19_c734-z-transform-relative-both-integration/README.md) | C734 相对区域头 + text 条件 + 条件隔离 both 集成 | 裁决：最终 `relative_both_pass`，但第一次重复运行 `relative_both_fail`（Flow cond Δ `.00716` vs `.01380`），单 seed 不稳定 | [区域 Grounding][] |
| 2026-12-15 | [2026-12-15_dz-interface-feasibility](../../../experiments/2026-12-15_dz-interface-feasibility/README.md) | Δz 作为语义/动作接口的可行性：PushT 冻结表征只读探针 | 结论：Δz 不是通用 JEPA/视觉编码器天然具备的语义接口 | [读出/探针][] |
| 2026-12-13 | [C312](../../../experiments/2026-12-13_c312-frsd-gate0pp/README.md) | C312 FRSD Gate 0″：条件流候选有展布，但没有可放大的源倾斜 | 裁决：Gate 0″ 未通过 | — |
| 2026-12-10 | [C175](../../../experiments/2026-12-10_c175-query-region-g0-v2/README.md) | C175 G0：query→同图区域选择与 score–CE 耦合门禁 | — | [区域 Grounding][] |
| 2026-12-10 | [C165](../../../experiments/2026-12-10_c165-image-flow-validation/README.md) | C165：图像 flow 速度学习与随机采样验证 | 结论：停止在 FID/属性生成/完整联合训练之前 | — |
| 2026-12-10 | [C161](../../../experiments/2026-12-10_c161-image-flow/README.md) | C161：局部接地路径实验设计 + 图像随机 flow 首实现与 B=1 验证 | — | — |
| 2026-12-10 | [C151](../../../experiments/2026-12-10_c151-score-valid-mask/README.md) | C151：score/DSM 的 target-valid 协议（默认关闭） | 状态：实现、CPU/A800 预检、百步训练与固定探针评估完成 | [数据/评测][] |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正 | [损失目标][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |

## Encoder、主干与池化/序列结构（encoder-trunk-pooling，112 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步 | COMPLETED — `source_health_fail`（G0–G3 PASS、G4 FAIL；raw `.375/.477`、centered `.613/.664`；PR/d `.113/.101`） | [语义对齐](../experiment-index/alignment-coordinate.md)、[反塌缩/几何](../experiment-index/anticollapse-geometry.md)、[读出/探针](../experiment-index/readout-probe.md)、[Decoder 源消费](../experiment-index/decoder-source.md) |
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Decoder 源消费][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-16 | [C554](../../../experiments/2026-12-16_c554-reader-bypass/README.md) | C554 reader 尾部旁路 100 步 A/B：δ 大幅收窄但 G1 未过、β 近零（未被吸收为 0） | 状态：未过预注册 G1（negative 分支） | [Decoder 源消费][] |
| 2026-12-15 | [2026-12-15_mean-gradient-projection](../../../experiments/2026-12-15_mean-gradient-projection/README.md) | 损失项 / 梯度的均值方向投影：插桩与首轮 smoke | — | [损失目标][]、[训练/优化][] |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成 | [读出/探针][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_frame-trunk-100](../../../experiments/2026-12-15_frame-trunk-100/README.md) | 帧在共享主干输入端：attention core + 标量 RMSNorm（DEV §2.2.119… | 状态：已完成（六臂，全部 EXIT=0）：B（attention-only +… | [语义对齐][]、[归一化/尺度][] |
| 2026-12-15 | [2026-12-15_e4-zb13-text-capacity](../../../experiments/2026-12-15_e4-zb13-text-capacity/README.md) | E4：文本侧容量（SSD §8.13 联合臂）——塔旁路 + 池化侧共享目标 | 状态：两臂均完成（zb_ctrl13 22:24、zb_ssd13 22:48… | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v5](../../../experiments/2026-12-15_dynamics-gauge-toy-v5/README.md) | 动力学定帧 v5：共享主干是故障传播路径（DEV §2.2.124） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v13](../../../experiments/2026-12-15_dynamics-gauge-toy-v13/README.md) | 动力学定帧 v13：共享 attention 主干的 route isolation 与补偿代价（DEV… | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_closed-form-distill-100](../../../experiments/2026-12-15_closed-form-distill-100/README.md) | CFD：闭式适配器蒸馏 200 步（DEV §2.2.119 (9k)） | 状态：200 步完成，EXIT=0 | [损失目标][] |
| 2026-12-15 | [2026-12-15_centered-cfd-100](../../../experiments/2026-12-15_centered-cfd-100/README.md) | P1b：中心化闭式适配器蒸馏（ccfd，200 步） | 状态：200 步完成、EXIT=0 | [归一化/尺度][]、[损失目标][] |
| 2026-12-15 | [C507](../../../experiments/2026-12-15_c507-synthetic-student-readout/README.md) | C507：p0h 学生在受控合成因子上的 pooled-Z 可读性门（只读） | 状态：COMPLETED_VALID_RUN = INCONCLUSIVE（2026-12-15… | [读出/探针][] |
| 2026-12-15 | [C448](../../../experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | C448：冻结 projection 的 head-only 100 步判别——prehead… | 状态：有效 100 步已完成（PREFLIGHT_EXIT=0、ARM EXIT=0） | [读出/探针][] |
| 2026-12-15 | [C440](../../../experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | C440：2048 行 ridge + pool-detach 400 步——编码器健康恢复，但直接 Z… | 状态：完成，EXIT=0 | [语义对齐][]、[读出/探针][] |
| 2026-12-15 | [C438](../../../experiments/2026-12-15_c438-ridge-pool2048-400/README.md) | C438：2048 行 ridge 读出 400 步——检索随数据量改善，但健康与绝对精度仍未达标 | 状态：完成 | [读出/探针][]、[数据/评测][] |
| 2026-12-15 | [C432](../../../experiments/2026-12-15_c432-cone-a1-same-host-control/README.md) | C432：cone α=1/t15 的同主机 w=0 对照 | 状态：100 步对照与双口径探针完成 | [语义对齐][] |
| 2026-12-15 | [C431](../../../experiments/2026-12-15_c431-frontend-z-bypass/README.md) | C431：frontend→Z 零初始化残差 bypass——健康部分改善，直接 Z 对齐未恢复 | 状态：真实 0.3B 双臂 100 步完成，EXIT=0 | [语义对齐][] |
| 2026-12-15 | [C427](../../../experiments/2026-12-15_c427-paired-teacher-target/README.md) | C427 共同配对教师目标：闭式检验不支持再换 pooled 回归目标 | 状态：完成，NO_GO | [语义对齐][] |
| 2026-12-15 | [C423](../../../experiments/2026-12-15_c423-source-token-structure/README.md) | C423 源 token 的均值、残差与顺序：p0h 两窗口只读消融 | 状态：完成 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C421](../../../experiments/2026-12-15_c421-source-frame-calibration/README.md) | C421 源 token 坐标校准：pooled 帧修正能否改变 decoder 源特异性 | 状态：正式远程 GPU CE 未完成 | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-15 | [C419](../../../experiments/2026-12-15_c419-c404-core-unfreeze-nce100/README.md) | C419：C404 core-unfreeze 诊断预留（未训练、已被优先级修正取代） | 当前状态：DEFERRED_NOT_RUN | — |
| 2026-12-15 | [C418](../../../experiments/2026-12-15_c418-c404-core-unfreeze-nce100/README.md) | C418：C431 同配方下解冻共享 core 的 100 步判别 | 状态：有效 100 步已完成（EXIT=0） | — |
| 2026-12-15 | [C404](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | 状态（2026-12-15 08:55 更新）： | [读出/探针][]、[多模态接入][] |
| 2026-12-15 | [C403](../../../experiments/2026-12-15_c403-centered-pooled-target/README.md) | C403 池化目标去中心：把共模从优化问题里拿掉 | 状态：100 步完成并释放主机 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [Decoder 源消费][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [2026-12-14_m3-teacher-readout-ceiling](../../../experiments/2026-12-14_m3-teacher-readout-ceiling/README.md) | 教师读出上限：共用教师适配器为何不能定帧（只读诊断，无训练、无 GPU） | — | [读出/探针][]、[Gauge/故障][] |
| 2026-12-14 | [C401](../../../experiments/2026-12-14_c401-two-sided-geometry/README.md) | C401 双侧冻结教师几何：token + pooled 等距蒸馏 | 状态：有效 100 步完成（A8 no-mask pooled 修正）：G1/G3/G5 通过… | [反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [C389](../../../experiments/2026-12-14_c389-geometry-pool17-paired400/README.md) | C389 geometry-only vs pool17：保存 ckpt 的 400… | 状态：已预注册并完成启动前准备 | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-14 | [C387](../../../experiments/2026-12-14_c387-pooled-seed43-300/README.md) | C387 第二 seed 复现：pooled 文本锚 CE 的 300 步 AP 增益（seed43） | 状态：已完成（接口效应复现；R1/R2/R3/R5 通过，R4 仅部分通过）：pooled@300… | — |
| 2026-12-14 | [C386](../../../experiments/2026-12-14_c386-word-width-300/README.md) | C386 逐词角宽度 300 步剂量审计：w=0.10 收窄确认，w=0.03 不确定 | 状态：完成 | [数据/评测][] |
| 2026-12-14 | [C381](../../../experiments/2026-12-14_c381-pooled-dose-response/README.md) | C381 pooled 文本锚 CE 的步数剂量响应（预注册，已完成） | 状态：已完成（G1/G2/G5 过；G3 的 maxshare 子门失败，但集中类是语义正确的… | [训练/优化][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-shape-certificate/README.md) | C379 词宽度证书（预注册 + opt-in 实现）：用逐词 κ 上限约束对齐形状，未训练 | 状态：Lean 已过 + opt-in 实现 + CPU 冒烟通过 | [语义对齐][]、[Gauge/故障][] |
| 2026-12-14 | [C378](../../../experiments/2026-12-14_c378-set-mil/README.md) | C378 集合值文本锚 MIL：每图 token 去均值 vs 原始余弦 vs pooled CE | 状态：已完成（阴性，不采纳） | — |
| 2026-12-14 | [C378](../../../experiments/2026-12-14_c378-semantic-pooled-plus-structure/README.md) | C378 语义池化 + 去中心结构：让"语义"和"秩"各由一个目标承担（已预注册，随 C377 同窗口自动跑） | 状态：两次同 seed 正式执行完成 | — |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-token-set-class-ce/README.md) | C377 token-LSE 词类 CE：相对 pooled 无显著增量；语义目标相对 control… | 状态：100 步四臂完成 | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C370](../../../experiments/2026-12-14_c370-hard-anchor-frontend/README.md) | C370 硬 token 锚 + 图像前端投影解冻：几何保住了，但图像侧几乎不动（已跑） | 状态：已跑（westb4090，exit 0） | [反塌缩/几何][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364b-centered-source-captioning/README.md) | C364b 去 bag 的源视图训练臂：opt-in 已实现、默认关闭、未启动（D6 给出去 bag… | 状态：implemented_default_off | [Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-pooled-band/README.md) | C364 池化谱带：PR 目标达成（.040→.078）… | 状态：已跑（westb4090，exit 0） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | — | [语义对齐][]、[记忆/矩][]、[损失目标][] |
| 2026-12-14 | [C360](../../../experiments/2026-12-14_c360-soft-anchor-frontend/README.md) | C360 软 token 锚 + 图像前端投影解冻：25 步内秩塌缩，软锚不能保几何（已跑，阴性） | 状态：三条臂已跑（westb4090，exit 0） | [反塌缩/几何][] |
| 2026-12-14 | [C338](../../../experiments/2026-12-14_c338-periodic-proj-refit/README.md) | C338 周期重拟合 P：交替最小化能否把 encoder 漂移转成无偏 test 提升 | 裁决：“训练提升 held-out 词级对齐”目前是 suggestive，不是 proven | — |
| 2026-12-14 | [C330](../../../experiments/2026-12-14_c330-token-cloze-encoder/README.md) | C330 token-level per-position selector：绕开 reader 的… | 裁决：G1a（after own ≥ max(0.25,… | [Decoder 源消费][] |
| 2026-12-13 | [C307](../../../experiments/2026-12-13_c307-ssm-readout-sweep/README.md) | C307：SSM 读出 α / Dγ 初始化 / 读出 LR 六臂窄扫参 | 裁决：六臂均未通过 direct retrieval / source 配对迁移验收，不转默认… | [读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C301](../../../experiments/2026-12-13_c301-pooled-whitening-direct-retrieval-v2/README.md) | C301 pooled Z 固定白化/去共模：无稳定直接检索收益 | 裁决：未显示稳定收益，不继续扫描 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-13 | [C288](../../../experiments/2026-12-13_c288-ssm-readout100/README.md) | C288：SSM C/D/RMS 读出头 100 步单变量 A/B | 裁决：未通过机制与迁移验收 | [读出/探针][] |
| 2026-12-13 | [C287](../../../experiments/2026-12-13_c287-synthetic-semantic-capacity/README.md) | C287 合成因子能力 sanity check：source 条件使用可增强，raw/共享 pooled… | 裁决：能力混合 / 不支持直接宣布对齐成功 | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-ssm-readout/README.md) | C282：逐层梯度诊断与 SSM C/D/RMS 读出头 | 结论：至少在该 checkpoint/样本/损失上，早期与深层均有非零梯度，不支持把“早期有特征… | [读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-c66-text-supply-seed/README.md) | C282：C66 文本 excitation 供给缺口的跨 step / 第二 seed 复核 | 裁决：在本报告限定的 q_escape、四序列窗口和 eval32 口径下，跨 step 与跨… | [损失目标][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[损失目标][]、[读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C272](../../../experiments/2026-12-13_c272-valid-layer-information-decomposition/README.md) | C272 valid 逐层信息分解：C270 的 connector 结论依赖 mask/模态，core… | — | [损失目标][] |
| 2026-12-13 | [C270](../../../experiments/2026-12-13_c270-layer-paired-information-decomposition/README.md) | C270 逐层配对信息分解：主要可恢复损失在 frontend→head，core 对源/目标作用不对称 | 裁决：在当前线性可读、pooled、no-mask 协议下… | [损失目标][]、[读出/探针][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[反塌缩/几何][]、[归一化/尺度][]、[读出/探针][] |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [读出/探针][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C259](../../../experiments/2026-12-13_c259-direct-student-pair-ridge/README.md) | C259 直接学生配对 ridge：早期层存在可泛化配对结构，head/core 后减弱 | — | [读出/探针][] |
| 2026-12-13 | [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份 | [语义对齐][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C246](../../../experiments/2026-12-13_c246-cross-pred-residual/README.md) | C246 cross-pred pooled 残差：目标激活但没有改善 direct，400 配对下… | 裁决：残差项在 step 3 正常激活，但训练残差从 0.798（step50）反弹到… | [损失目标][] |
| 2026-12-13 | [C241](../../../experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md) | C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致 | 裁决：在 p0h 起点、40 条真实样本构成的临时 FIFO、8 个测量样本上… | [语义对齐][]、[训练/优化][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [反塌缩/几何][]、[归一化/尺度][]、[损失目标][] |
| 2026-12-12 | [C221](../../../experiments/2026-12-12_c221-image-mse-gradient-dose/README.md) | C221 图像 MSE 梯度剂量与路径尺度：不是单纯像素平均，也不是 core 单点截断 | 裁决：原始梯度不均衡存在，且沿 decoder backbone/reader/core 持续缩小 | [归一化/尺度][]、[训练/优化][] |
| 2026-12-12 | [C219](../../../experiments/2026-12-12_c219-core-gradient-drift-d1b/README.md) | C219 / D1：shared-core 梯度与历史参数漂移小规模定位 | — | [训练/优化][] |
| 2026-12-12 | [C213](../../../experiments/2026-12-12_c213-z-width-from-scratch-equal-budget/README.md) | C213 从零初始化、等预算的 Z 宽度对照（256 vs 512） | 状态：s100 与追加的 s300 均完成 | [训练/优化][] |
| 2026-12-12 | [C211](../../../experiments/2026-12-12_c211-core-semantic-gain/README.md) | C211 shared core 语义增益只读审计：静态 core、final LN 与线性读出都不是主因 | 裁决：H2（后置 LayerNorm 压缩）与 C1（线性读出失效）被否定 | [读出/探针][]、[数据/评测][] |
| 2026-12-12 | [C210](../../../experiments/2026-12-12_c210-z-width512-warmstart/README.md) | C210 Z 宽度 256→512：热启动单变量探针 | 状态：训练、固定探针、事件与报告归档已完成 | [读出/探针][] |
| 2026-12-12 | [C206](../../../experiments/2026-12-12_c206-head-core-identity-compression/README.md) | C206 内容 Z 的 head/core 压缩定位：学习的 head 残差不是主因 | 裁决：否定“学习的 text head 残差或 image head 病态是主要压缩源” | [读出/探针][] |
| 2026-12-12 | [C205](../../../experiments/2026-12-12_c205-pooled-crossattn-readout/README.md) | C205 pooled → 样本条件 cross-attention 只读读出实验 | 裁决：否定 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-12 | [C203](../../../experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | C203 pooled 共模几何：去均值 / 去 PC / 白化 / CSLS 的零训练对照 | 裁决：否定“通用去共模/白化足以恢复跨模态配对检索” | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-11 | [2026-12-11_teacher-projection](../../../experiments/2026-12-11_teacher-projection/README.md) | 教师 pooler 投影方案基准（2026-12-11） | — | — |
| 2026-12-11 | [C196](../../../experiments/2026-12-11_c196-polar-head-train/README.md) | C196 polar 文本 head：冻结与逐步回拉（2026-12-11） | — | [Decoder 输出][] |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [反塌缩/几何][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-10 | [C189](../../../experiments/2026-12-10_c189-text-layer-oracle/README.md) | C189：文本答案信息的逐层恢复 oracle | — | [读出/探针][] |
| 2026-12-10 | [C141](../../../experiments/2026-12-10_c141-reader-source-identity/README.md) | C141：reader pooled 消息的源身份与 query×source 交互——只读探针 | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-10 | [C140](../../../experiments/2026-12-10_c140-spatial-permutation/README.md) | C140：正确图像的 patch 空间置换——CE/rank 只读反事实 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C132](../../../experiments/2026-12-09_c132-pooled-confounds/README.md) | C132：pooled 序列均值的长度与低维共模混杂审计 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [多模态接入][]、[数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C103](../../../experiments/2026-12-09_c103-pooled-mean-pr/README.md) | C103：等权序列均值 PR 谱势百步实验 | — | [反塌缩/几何][] |
| 2026-12-08 | [2026-12-08_p0-direction-conflict](../../../experiments/2026-12-08_p0-direction-conflict/README.md) | P0 跨模态方向梯度审计（LIF 复验 + mask 补充）：共享 core 无稳定方向冲突 | 裁决：两臂均为 AGD_NOT_PRIORITIZED | [数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [反塌缩/几何][]、[记忆/矩][]、[数据/评测][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [Decoder 源消费][]、[损失目标][]、[数据/评测][] |
| 2026-12-08 | [C78](../../../experiments/2026-12-08_c78-frontend-anchor/README.md) | C78 frontend 归一化锚残差：早期骤降未被阻止，文本几何部分改善但配对未通过 | — | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-08 | [C74](../../../experiments/2026-12-08_c74-native-layer-readout/README.md) | C74 学生逐层→强 native 教师线性读出：可拟合但泛化弱，经 head/core 后配对排序衰减 | 裁决：不据此再做普通 pooled 教师方向蒸馏或扫 ridge | [读出/探针][] |
| 2026-12-08 | [C72](../../../experiments/2026-12-08_c72-direction-grad/README.md) | C72 B=1 双向跨模态梯度审计：共享 core 未见强抵消或 >10× 失衡 | 裁决：按探针预注册工程规则，结果为 AGD_NOT_PRIORITIZED | [数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C67](../../../experiments/2026-12-08_c67-lr1-textfront/README.md) | C67 解冻文本 frontend + new 组 lr=1：几何有限改善，配对与稳定性未通过 | 裁决：不转默认、不扫 lr、不继续拆组延长 | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-08 | [C66](../../../experiments/2026-12-08_c66-q-spiking-adapter/README.md) | C66 CrossModalReader Q 支路 LIF/GELU 适配器：实现、Lean/CPU 门禁与… | 状态：默认 none | [Decoder 源消费][]、[多模态接入][] |
| 2026-12-08 | [C64](../../../experiments/2026-12-08_c64-token-frontend-distill/README.md) | C64 C63 + 逐 token native hidden 保持：早期能量骤降未被阻止… | 裁决：不转默认、不扫 token/NP 权重、不延长 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-08 | [C63](../../../experiments/2026-12-08_c63-textfront-unfreeze/README.md) | C63 完整解冻文本 frontend：文本 query/表示重新集中，配对未恢复 | 裁决：不转默认、不扫学习率/解冻层/权重、不延长、不扩大 B | — |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[记忆/矩][]、[读出/探针][]、[多模态接入][] |
| 2026-12-08 | [C53](../../../experiments/2026-12-08_c53-native-connector/README.md) | C53 仅解冻 SigLIP 原生连接器：参数确实更新，但文本秩下降且配对未改善 | 裁决：不转默认、不扫连接器 lr/层/权重、不延长 | — |
| 2026-12-07 | [2026-12-07_text-information-path](../../../experiments/2026-12-07_text-information-path/README.md) | 文本信息通路分阶段诊断：冻结塔有响应，压缩发生在 projection 之后 | — | — |
| 2026-12-07 | [2026-12-07_separate-core-ablation](../../../experiments/2026-12-07_separate-core-ablation/README.md) | 独立模态 core：未恢复配对，step100 出现任务/谱瞬态 | — | [反塌缩/几何][] |
| 2026-12-07 | [2026-12-07_dual-siglip-frontend](../../../experiments/2026-12-07_dual-siglip-frontend/README.md) | 双侧冻结 SigLIP 前端：训练拟合改善，但配对与有效秩仍未恢复 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-07 | [C42](../../../experiments/2026-12-07_c42-native-pool/README.md) | C42 原生 pooler 逐对余弦保持：教师方向可拟合，但未恢复配对/检索 | 裁决：不转默认、不扫权重/eps、不延长、不扩大 B | [读出/探针][] |
| 2026-12-07 | [C41](../../../experiments/2026-12-07_c41-native-pooling/README.md) | C41 原生 SigLIP pooling 模式分离：强配对信号依赖双端原生 pooler | 裁决：只有视觉 vpool 与文本 tpool 同时使用时才出现稳定的候选配对信号 | — |
| 2026-12-07 | [C34](../../../experiments/2026-12-07_c34-native-ridge/README.md) | C34 JEPA pooled Z→原生 SigLIP 教师 ridge：高读出余弦，不恢复配对 | 裁决：不进入 pooled ridge/蒸馏扫参 | [损失目标][]、[读出/探针][] |
| 2026-12-07 | [C24](../../../experiments/2026-12-07_c24-token-set/README.md) | C24 token-set 检索：高秩 Z 上未发现 pooled 均值掩盖的稳定局部对应 | 裁决：不实现 Chamfer/top-k 训练损失，不扫 k/温度/中心方式，不扩大 B | [读出/探针][] |
| 2026-12-07 | [C20](../../../experiments/2026-12-07_c20-siglip-frozen/README.md) | C20 冻结 SigLIP 图像前端：图像高秩进一步提高，配对仍未建立 | 裁决：不转默认、不扫权、不延长 | — |
| 2026-12-07 | [C19](../../../experiments/2026-12-07_c19-pc-frozen-both/README.md) | C19 高秩双臂冻结 + 对称 pooled 对比：共同余弦升高，正确配对仍不突出 | 裁决：不转默认、不扫温度/权重、不延长、不扩大 B，停止该 pooled 对比路径 | [损失目标][] |
| 2026-12-07 | [C18](../../../experiments/2026-12-07_c18-frozen-frontend/README.md) | C18 冻结文本前端：文本秩显著恢复，但图像与样本配对未恢复 | 裁决：文本抗塌缩部分显著改善，保留该默认关闭开关供后续定位 | — |
| 2026-12-07 | [C16](../../../experiments/2026-12-07_c16-frontend-center/README.md) | C16 frontend norm 居中 anchor：低能量相对秩保留，但最终 Z 与配对失败 | 裁决：不转默认、不扫权、不追加图像臂 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-06 | [2026-12-06_teacher-predictability](../../../experiments/2026-12-06_teacher-predictability/README.md) | Student pooled Z → SigLIP 教师：线性可预测性与配对排序探针 | — | [读出/探针][] |
| 2026-12-06 | [2026-12-06_siglip-text-frontend](../../../experiments/2026-12-06_siglip-text-frontend/README.md) | SigLIP 文本前端三臂对照：词表、预训练塔与小 batch 对齐 | 结论：没有建立样本级跨模态对齐收益，也没有看到文本反塌缩改善 | [语义对齐][] |
| 2026-12-06 | [2026-12-06_recon0-frontend-mechanism](../../../experiments/2026-12-06_recon0-frontend-mechanism/README.md) | Recon=0 前端机制消融：recon 不是集中的必要驱动 | — | [记忆/矩][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_nocrossrec-frontend-mechanism](../../../experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md) | Recon=0 + Cross=0：前端集中仍存在 | — | [记忆/矩][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_llada-wte-init](../../../experiments/2026-12-06_llada-wte-init/README.md) | LLaDA wte 低秩初始化：同形状迁移实验 | — | — |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_frontend-reader-audit](../../../experiments/2026-12-06_frontend-reader-audit/README.md) | Reader 更新、数据配对与 SigLIP-2 前端审计 | 结论： | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-06 | [2026-12-06_frontend-information-loss](../../../experiments/2026-12-06_frontend-information-loss/README.md) | 前端信息保留定位：attention→首个 SSM→head/core 的逐层谱证据 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-06 | [C12](../../../experiments/2026-12-06_c12-token-center/README.md) | C12 SSM 预归一化共模插值：λ0.25 未通过联合验收，不继续扫 λ | 裁决：图像相对秩有部分改善，但绝对能量/死亡维度、文本 rank99 与检索未达标 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-06 | [C11](../../../experiments/2026-12-06_c11-mid-cos/README.md) | C11 中间 frontend block5 余弦锚：训练稳定，但最终秩与配对未改善 | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-05 | [2026-12-05_position-spectral](../../../experiments/2026-12-05_position-spectral/README.md) | 内容位置 pooled 谱实验：0.3B / B=1,g=4 / 100 步 | — | [反塌缩/几何][] |
| 2026-12-05 | [2026-12-05_mbar-position-q](../../../experiments/2026-12-05_mbar-position-q/README.md) | M̄ 序列 W/G 与内容位置 q 诊断：短程验证报告 | — | [记忆/矩][] |

## 动力学定帧（Gauge）、故障隔离与可靠性门控（gauge-fault-isolation，58 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [2026-12-16_image-gauge-ema-warmup-300](../../../experiments/2026-12-16_image-gauge-ema-warmup-300/README.md) | EMA 谱守卫 warmup 校正版 300 步（gauge_ema_norm300） | 状态：已完成 · G2/G5/G6 PASS，G1/G3/G4 FAIL（阴性） | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [反塌缩/几何][]、[归一化/尺度][]、[读出/探针][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_three-view-frame-audit](../../../experiments/2026-12-15_three-view-frame-audit/README.md) | 三视图定帧审计：图像–caption 配对边的噪声与可支撑子空间 | — | [数据/评测][] |
| 2026-12-15 | [2026-12-15_image-gauge-track-300](../../../experiments/2026-12-15_image-gauge-track-300/README.md) | 图像侧规范固定 + 帧跟踪 300 步：把「一次性换基」变成「稳定坐标」 | 状态：排队等主机（gauge_track300；固定帧臂已完成，见上游） | — |
| 2026-12-15 | [2026-12-15_image-gauge-refctrl-100](../../../experiments/2026-12-15_image-gauge-refctrl-100/README.md) | 图像侧 gauge 帧的双基线分解（只读，无训练） | — | — |
| 2026-12-15 | [2026-12-15_image-gauge-guard-300](../../../experiments/2026-12-15_image-gauge-guard-300/README.md) | 固定帧 + binding population 守卫 300 步 | 状态：已排队（跟踪臂 T1–T5 全 FAIL ⇒ 按决定规则回退固定帧） | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_image-gauge-fix-100](../../../experiments/2026-12-15_image-gauge-fix-100/README.md) | 图像侧规范固定（gauge fix）300 步：把 Z 的坐标换到文本帧 | 状态：300 步臂已完成（G1 大幅 PASS、锚 G2 点估计 PASS、G3/G4 部分… | — |
| 2026-12-15 | [2026-12-15_image-gauge-ema-guard-300](../../../experiments/2026-12-15_image-gauge-ema-guard-300/README.md) | EMA 谱守卫 300 步：把「窗口样本谱」换成「跨 step EMA 谱」 | 状态：已完成 · G1/G2/G3 FAIL、G4/G5/G6 PASS（阴性… | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成 | [读出/探针][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_gauge-buffer-p0](../../../experiments/2026-12-15_gauge-buffer-p0/README.md) | P0：ckpt 级规范缓冲与帧修正读数（只读，零训练） | 状态：完成 | [训练/优化][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v9](../../../experiments/2026-12-15_dynamics-gauge-toy-v9/README.md) | 动力学定帧 v9：共识不能替代可信参考（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v8](../../../experiments/2026-12-15_dynamics-gauge-toy-v8/README.md) | 动力学定帧 v8：多步/跨模态残差抬升小故障检测（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v7](../../../experiments/2026-12-15_dynamics-gauge-toy-v7/README.md) | 动力学定帧 v7：观测噪声下的可靠性门控 ROC（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v6](../../../experiments/2026-12-15_dynamics-gauge-toy-v6/README.md) | 动力学定帧 v6：用动力学残差做可靠性门控（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v5](../../../experiments/2026-12-15_dynamics-gauge-toy-v5/README.md) | 动力学定帧 v5：共享主干是故障传播路径（DEV §2.2.124） | — | [Encoder/主干][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v4](../../../experiments/2026-12-15_dynamics-gauge-toy-v4/README.md) | 动力学定帧 v4：故障隔离与共享统计污染（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v32](../../../experiments/2026-12-15_dynamics-gauge-toy-v32/README.md) | G4/v32：把校准出的 f_max 接进 v30 闭环——相关故障下哪种口径还成立（DEV… | — | [数据/评测][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v31](../../../experiments/2026-12-15_dynamics-gauge-toy-v31/README.md) | G4/v31：认证多数需要多少校准与多少参考？（DEV §2.2.124.2） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v30](../../../experiments/2026-12-15_dynamics-gauge-toy-v30/README.md) | G4/v30：参考认证 → 多数决策 → 反馈门控 → 闭环的端到端组合（DEV §2.2.124.2–.3） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v3](../../../experiments/2026-12-15_dynamics-gauge-toy-v3/README.md) | 动力学定帧 v3：部分重合只在共享子空间定帧（DEV §2.2.123/§2.2.141） | 状态 $s=(s_1,s_2,p)\in\mathbb R^3$：共享 2D + 私有 1D | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v29](../../../experiments/2026-12-15_dynamics-gauge-toy-v29/README.md) | G3/v29：内容故障与帧故障在深层 attention 中的增长（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v28](../../../experiments/2026-12-15_dynamics-gauge-toy-v28/README.md) | 门控闭环 v28：非等距帧误差、带噪偏置与稳健门控（DEV §2.2.124.3） | — | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v27](../../../experiments/2026-12-15_dynamics-gauge-toy-v27/README.md) | 门控闭环 v27：失帧塌缩、偏置稳态与每步判据（DEV §2.2.124.3） | — | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v26](../../../experiments/2026-12-15_dynamics-gauge-toy-v26/README.md) | G3/v26：多头部分掩码泄漏与 3 层隔离地板（DEV §2.2.124） | — | [数据/评测][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v25](../../../experiments/2026-12-15_dynamics-gauge-toy-v25/README.md) | G3/v25：深层 attention 的故障泄漏、门控放置与 sensitivity 估计器（DEV… | — | [数据/评测][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v24](../../../experiments/2026-12-15_dynamics-gauge-toy-v24/README.md) | G3/v24：impact 阈值剂量（κ×prior）在 10°/45°/180° 的联合表现（DEV… | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v23](../../../experiments/2026-12-15_dynamics-gauge-toy-v23/README.md) | G3/v23：impact-aware 门控——敏感度 × 残差（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v22](../../../experiments/2026-12-15_dynamics-gauge-toy-v22/README.md) | G3/v22：小故障（10°）下端到端门控是否仍然值得？（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v21](../../../experiments/2026-12-15_dynamics-gauge-toy-v21/README.md) | G3/v21：残差可靠性分数 + attention 门控的端到端整合（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v20](../../../experiments/2026-12-15_dynamics-gauge-toy-v20/README.md) | 动力学定帧 v20：树深、数据预算与噪声（DEV §2.2.141 / G2 扩展） | — | [数据/评测][]、[训练/优化][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v2](../../../experiments/2026-12-15_dynamics-gauge-toy-v2/README.md) | 动力学定帧 v2：三模态、噪声、多步 rollout、非线性 F（DEV §2.2.123） | 状态 $s\in\mathbb R^2$ | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v19](../../../experiments/2026-12-15_dynamics-gauge-toy-v19/README.md) | 动力学定帧 v19：三模态 partial overlap + 树/森林（DEV §2.2.141 / G2） | 状态 = 共享 2D + 私有 1D | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v18](../../../experiments/2026-12-15_dynamics-gauge-toy-v18/README.md) | 动力学定帧 v18：无标签阈值（Otsu / clean 分位数）vs 有监督代价最优（DEV… | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v17](../../../experiments/2026-12-15_dynamics-gauge-toy-v17/README.md) | 动力学定帧 v17：分布漂移下的门控阈值重校准（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v16](../../../experiments/2026-12-15_dynamics-gauge-toy-v16/README.md) | 动力学定帧 v16：门控阈值的 held-out 校准（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v15](../../../experiments/2026-12-15_dynamics-gauge-toy-v15/README.md) | 动力学定帧 v15：残差 ROC × 门控代价 → 最优阈值（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v14](../../../experiments/2026-12-15_dynamics-gauge-toy-v14/README.md) | 动力学定帧 v14：把可靠性分数接进 attention 门控（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v13](../../../experiments/2026-12-15_dynamics-gauge-toy-v13/README.md) | 动力学定帧 v13：共享 attention 主干的 route isolation 与补偿代价（DEV… | — | [Encoder/主干][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v12](../../../experiments/2026-12-15_dynamics-gauge-toy-v12/README.md) | 动力学定帧 v12：参考失效相关性下的多数投票（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v11](../../../experiments/2026-12-15_dynamics-gauge-toy-v11/README.md) | 动力学定帧 v11：第三参考、多数投票与共模失效（DEV §2.2.124） | — | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v10](../../../experiments/2026-12-15_dynamics-gauge-toy-v10/README.md) | 动力学定帧 v10：双参考、二对二僵局与参考漂移（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy](../../../experiments/2026-12-15_dynamics-gauge-toy/README.md) | 动力学定帧的最小 CPU 验证（DEV §2.2.123） | 状态 $s\in\mathbb R^2$，真实动力学 $s'=As+Ba$ | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-module](../../../experiments/2026-12-15_dynamics-gauge-module/README.md) | G1：ActionConditionedTransition 参考实现与冒烟（DEV §2.2.123） | — | [训练/优化][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [Decoder 源消费][]、[损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-15 | [C466](../../../experiments/2026-12-15_c466-caption-consensus-target/README.md) | C466：caption 共识中心性是共模信号，不是图像实例选择信号（只读） | 裁决：停止 reliability/consensus-weighted caption 训练方向 | [反塌缩/几何][] |
| 2026-12-15 | [C444](../../../experiments/2026-12-15_c444-raw-z-frame-transfer/README.md) | C444：raw-Z 固定帧迁移与 sharedPCA256 教师语义确认 | 状态：原始 confirmation216 已完成：P1/P2 通过（教师… | — |
| 2026-12-14 | [2026-12-14_m3-teacher-readout-ceiling](../../../experiments/2026-12-14_m3-teacher-readout-ceiling/README.md) | 教师读出上限：共用教师适配器为何不能定帧（只读诊断，无训练、无 GPU） | — | [读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_gauge-synthetic-probe](../../../experiments/2026-12-14_gauge-synthetic-probe/README.md) | 定帧机制的合成探针：为什么 InfoNCE 不行、居中的强配对对齐才行 | — | [损失目标][]、[读出/探针][] |
| 2026-12-14 | [2026-12-14_gauge-shared-head-100](../../../experiments/2026-12-14_gauge-shared-head-100/README.md) | 定帧对照：共用线性对比头 vs 逐模态线性对比头（100 步，预注册，排队） | 状态：已预注册、排队（与 C393 串联在同一 westb4090 租约上，C393 成功后立即跑） | [损失目标][] |
| 2026-12-14 | [2026-12-14_gauge-instance-ceiling](../../../experiments/2026-12-14_gauge-instance-ceiling/README.md) | 定帧的实例级天花板：正交 R 把词级 AP 拿走 92%，但实例 top1 仍 ≤0.68% | — | [反塌缩/几何][] |
| 2026-12-14 | [2026-12-14_cpd-shared-teacher-frame-100](../../../experiments/2026-12-14_cpd-shared-teacher-frame-100/README.md) | 共用教师帧（CPD shared）：把两模态拉进同一坐标的语义版定帧（预注册，排队） | 状态：已预注册、排队（westb 由 GAUGE1/C393 链占用后接入；不抢他人租约） | [损失目标][] |
| 2026-12-14 | [C403](../../../experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen | [语义对齐][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-shape-certificate/README.md) | C379 词宽度证书（预注册 + opt-in 实现）：用逐词 κ 上限约束对齐形状，未训练 | 状态：Lean 已过 + opt-in 实现 + CPU 冒烟通过 | [语义对齐][]、[Encoder/主干][] |
| 2026-12-12 | [C233](../../../experiments/2026-12-12_c233-dual-multicaption-agreement/README.md) | C233 五句均值目标下的双预测：语义自预测改善，共同配对仍弱 | 裁决：否定“C230 双预测只有 3–6% 主要是单句措辞噪声”的解释 | [语义对齐][]、[数据/评测][] |
| 2026-12-12 | [C214](../../../experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | C214 从零恢复默认反塌缩包：部分幅度改善，秩与身份未恢复 | 状态：训练/事件/cfg/探针完成 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-12 | [C208](../../../experiments/2026-12-12_c208-default-infonce-bank/README.md) | C208 默认学生 Z InfoNCE + FIFO bank：配置启用与 100 步验证 | 裁决：实现/运行通过 | [记忆/矩][]、[损失目标][] |
| 2026-12-09 | [C139](../../../experiments/2026-12-09_c139-spectral-pac-ungate/README.md) | C139：token_spectral 与 PAC 模态门控解耦的百步 A/B | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正 | [损失目标][]、[动力学/Flow][]、[数据/评测][] |

## 损失目标、蒸馏与训练目标设计（loss-objective，137 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-15 | [2026-12-15_teacher-shared-distill](../../../experiments/2026-12-15_teacher-shared-distill/README.md) | 教师共享子空间的非对称蒸馏（SSD）：Gate 0 + 预注册 | 状态：首个有效 treatment ssd_fixed200d1 已完成并裁决为“平”：G0… | [语义对齐][] |
| 2026-12-15 | [2026-12-15_rmm-geometry-audit](../../../experiments/2026-12-15_rmm-geometry-audit/README.md) | RMM / 数据支撑几何对 JEPA 的可迁移性审计 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_mean-gradient-projection](../../../experiments/2026-12-15_mean-gradient-projection/README.md) | 损失项 / 梯度的均值方向投影：插桩与首轮 smoke | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-15 | [2026-12-15_closed-form-distill-100](../../../experiments/2026-12-15_closed-form-distill-100/README.md) | CFD：闭式适配器蒸馏 200 步（DEV §2.2.119 (9k)） | 状态：200 步完成，EXIT=0 | [Encoder/主干][] |
| 2026-12-15 | [2026-12-15_centered-cfd-100](../../../experiments/2026-12-15_centered-cfd-100/README.md) | P1b：中心化闭式适配器蒸馏（ccfd，200 步） | 状态：200 步完成、EXIT=0 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-15 | [C534](../../../experiments/2026-12-15_c534-snc-loss-smoke/README.md) | C534：SNC 损失实现与 CPU 冒烟（opt-in，默认关闭） | 状态：实现完成、冒烟通过、未训练 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [Decoder 源消费][]、[读出/探针][]、[Gauge/故障][]、[Decoder 输出][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-15 | [C509](../../../experiments/2026-12-15_c509-synthetic-minimal-ce-preflight/README.md) | C509：合成最小 JEPA/recon/I→T CE 的两步接线预检 | 状态：修正版两步预检 PREFLIGHT_PASS（p0h CPU） | [数据/评测][]、[训练/优化][] |
| 2026-12-15 | [C486](../../../experiments/2026-12-15_c486-c464-frozen-center-hardneg/README.md) | C486：C464 direct-Z 的难候选与跨窗口冻结中心复核（只读，完成） | — | — |
| 2026-12-15 | [C480](../../../experiments/2026-12-15_c480-crossce-source-vjp-anchor/README.md) | C480：cross-CE 源 token VJP 对冻结锚空间的一阶耦合 | 状态：完成（p0h，两窗口 32/31 有效行）… | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-15 | [C478](../../../experiments/2026-12-15_c478-native-z-paired-baseline/README.md) | C478：只让配对 InfoNCE 作用，并未把原生 Z 配对写得更好 | — | [语义对齐][] |
| 2026-12-15 | [C474](../../../experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | C474：相同全 mask query 的红/蓝互补目标对——数据可识别性与 source-use 门 | 状态：128 对有效评分完成 | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-15 | [C470](../../../experiments/2026-12-15_c470-hard-negative-reaudit/README.md) | C470：历史路线复核后的难候选审计——code 有信号，原生 Z 仍无直接对应 | — | [数据/评测][] |
| 2026-12-15 | [C452](../../../experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成 | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-15 | [C423](../../../experiments/2026-12-15_c423-source-token-structure/README.md) | C423 源 token 的均值、残差与顺序：p0h 两窗口只读消融 | 状态：完成 | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [Decoder 源消费][]、[反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_gauge-synthetic-probe](../../../experiments/2026-12-14_gauge-synthetic-probe/README.md) | 定帧机制的合成探针：为什么 InfoNCE 不行、居中的强配对对齐才行 | — | [读出/探针][]、[Gauge/故障][] |
| 2026-12-14 | [2026-12-14_gauge-shared-head-100](../../../experiments/2026-12-14_gauge-shared-head-100/README.md) | 定帧对照：共用线性对比头 vs 逐模态线性对比头（100 步，预注册，排队） | 状态：已预注册、排队（与 C393 串联在同一 westb4090 租约上，C393 成功后立即跑） | [Gauge/故障][] |
| 2026-12-14 | [2026-12-14_cpd-shared-teacher-frame-100](../../../experiments/2026-12-14_cpd-shared-teacher-frame-100/README.md) | 共用教师帧（CPD shared）：把两模态拉进同一坐标的语义版定帧（预注册，排队） | 状态：已预注册、排队（westb 由 GAUGE1/C393 链占用后接入；不抢他人租约） | [Gauge/故障][] |
| 2026-12-14 | [C407](../../../experiments/2026-12-14_c407-minimal-pair-block/README.md) | C407 目标侧最小编辑反事实：id/数据门修复与 δ 先验差分预检 | 状态：未训练、未改默认 | [数据/评测][] |
| 2026-12-14 | [C401](../../../experiments/2026-12-14_c401-two-sided-geometry/README.md) | C401 双侧冻结教师几何：token + pooled 等距蒸馏 | 状态：有效 100 步完成（A8 no-mask pooled 修正）：G1/G3/G5 通过… | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C400](../../../experiments/2026-12-14_c400-instance-collapse-attribution/README.md) | C400 实例身份塌缩归因：关掉哪一项主损失能保住 init 的实例方向 | 状态：100 步五臂 + 300 步 no_cross 已完成 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C393](../../../experiments/2026-12-14_c393-bilateral-anchor-ce-300/README.md) | C393 对称双侧锚 CE：让文本 CE 也塑形文本塔（预注册，等待主机） | 状态：300 步完成（seed43，EXIT=0） | [语义对齐][] |
| 2026-12-14 | [C382](../../../experiments/2026-12-14_c382-t2i-source-sensitivity/README.md) | C382 T→I 图像重建的文本源敏感性：p0h 几乎为零（只读） | 状态：p0h 初始化基线完成 | [Decoder 源消费][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-alternating-geometry-semantics/README.md) | C379 几何/语义交替冻结：G 相位推秩、S 相位重建读数（待跑） | 状态：驱动与预注册就绪 | [反塌缩/几何][] |
| 2026-12-14 | [C376](../../../experiments/2026-12-14_c376-calibrated-feature-weight/README.md) | C376 标定权重的去中心特征蒸馏：weight=200（待跑） | 状态：已跑（westb4090，exit 0，租约 L0085 已释放） | [读出/探针][] |
| 2026-12-14 | [C375](../../../experiments/2026-12-14_c375-centered-feature/README.md) | C375 去中心特征蒸馏：消除秩 1 捷径（待跑） | 状态：已跑（westb4090，exit 0，租约 L0081 已释放） | [归一化/尺度][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [反塌缩/几何][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C373](../../../experiments/2026-12-14_c373-recon-projector-only/README.md) | C373 重建 + 全解码器冻结 + 只训投影：冻结解码器后梯度也消失（已跑，阴性） | 状态：已跑（westb4090，exit 0） | [训练/优化][] |
| 2026-12-14 | [C372](../../../experiments/2026-12-14_c372-recon-image-side/README.md) | C372 稠密像素重建 + 硬锚：梯度变强但被 image_decoder 吸收（已跑） | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C367](../../../experiments/2026-12-14_c367-weight-share-400/README.md) | C367 权重份额 0.03 的 400 步延伸：一阶在 300 步见顶（400 步回落）… | 裁决（按 §3 判据矩阵）："G1 下降"分支 ⇒ 一阶读数在 300 步见顶，400 步回落… | [反塌缩/几何][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-weight-share-300/README.md) | C366 权重份额 0.03 的 300 步延伸：一阶继续上升、几何完全恢复（已跑，EXIT=0） | 裁决：300 步全面优于 100/200 步（一阶 +49%、几何无代价、容量上升、步时不升）⇒… | [反塌缩/几何][] |
| 2026-12-14 | [C365](../../../experiments/2026-12-14_c365-weight-share-200/README.md) | C365 权重份额 0.03 的 200 步延伸：稳定性与读数是否继续上升（已跑：200 步 + 同抽样… | 裁决：200 步优于 100 步（一阶 +32%、几何更好、容量不降），按步数纪律可进入 300 步 | — |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | — | [语义对齐][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-14 | [C362](../../../experiments/2026-12-14_c362-anticollapse-attribution/README.md) | C362 反塌缩归因（自我更正）：PR/d 下跌是"尾部先塌"（尾 0.27× vs 头 0.65×）… | — | [反塌缩/几何][] |
| 2026-12-14 | [C358](../../../experiments/2026-12-14_c358-intercept-only/README.md) | C358 只做截距（中心化）的消融臂：把 C354 的"截距 vs 旋转"分开 | 裁决：截距修正单独就能让零样本读出（centered 口径）从 ~0.5–0.7× 抬到… | [归一化/尺度][] |
| 2026-12-14 | [C357](../../../experiments/2026-12-14_c357-frozen-distill-35word/README.md) | C357 35 词固定物体词表：教师 .656，但学生只到 .115/+5.2pp（未过门；已跑） | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C356](../../../experiments/2026-12-14_c356-frozen-distill-seeds/README.md) | C356 400 步操作点的 seed 分布：seed7/13 均过选择门（3/3 seeds，已跑） | 状态：两臂已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C355](../../../experiments/2026-12-14_c355-frozen-distill-400-seed7/README.md) | C355 步数/种子稳健性：400 步 seed42 过门，300 步 seed7 只到 +8.3pp（已跑） | 状态：两臂已跑（nma1a800，exit 0） | [训练/优化][] |
| 2026-12-14 | [C353](../../../experiments/2026-12-14_c353-frozen-distill-300/README.md) | C353 冻结源 + 校准蒸馏 300 步：首次通过选择门（val own .219，gap +14.1pp… | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-frozen-distill-200/README.md) | C352 冻结源 + 校准蒸馏的 200 步增量：val own .151、gap +8.9pp、CI 排除… | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-frozen-source-full/README.md) | C350 冻结源全训练读出：校准蒸馏 + 冻结源首次同时给出 val CE<ln16、+0.56 nat… | 状态：四条 100 步臂已跑（nma1a800，exit 0） | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C343](../../../experiments/2026-12-14_c343-readout-distill/README.md) | C343 读出教师蒸馏：own CE 首次跌破 ln16（2.69–2.72），但 token 秩塌到… | 结论：信息与线性读出都在，缺的是每样本的稠密信号 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C326](../../../experiments/2026-12-14_c326-local-context-cloze-phase0/README.md) | C326 local-context cloze Phase 0：用固定局部 query… | — | — |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-swap-margin/README.md) | C325 源交换重建 margin（qres=0）100 步双臂：阴性；qres=0 让 attention… | — | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-13 | [C312](../../../experiments/2026-12-13_c312-cloze-phase0/README.md) | C312 判别性 cloze Phase 0：教师可解性强，但上下文门与覆盖门互斥 | 裁决：按预注册，G0 的 go 条件不成立，且已触发 stop 条件 | — |
| 2026-12-13 | [C303](../../../experiments/2026-12-13_c303-urgc-source-gate-b-arm/README.md) | C303 URGC T0+T1 短训：B=1 训练可行，但图像源依赖门在两个窗口都未打开 | 裁决：训练健康成立、调度按设计执行（生成项 100 步恒为 0），但源依赖门在 step 400… | [Decoder 源消费][] |
| 2026-12-13 | [C298](../../../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象… | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效 | [语义对齐][]、[Decoder 源消费][]、[训练/优化][] |
| 2026-12-13 | [C295](../../../experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) | C295 合成单因子 donor margin：after 评价缓存失效，结论由 C298… | 状态：原 after source 结果作废 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [Decoder 源消费][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-c66-text-supply-seed/README.md) | C282：C66 文本 excitation 供给缺口的跨 step / 第二 seed 复核 | 裁决：在本报告限定的 q_escape、四序列窗口和 eval32 口径下，跨 step 与跨… | [Encoder/主干][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[读出/探针][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C272](../../../experiments/2026-12-13_c272-valid-layer-information-decomposition/README.md) | C272 valid 逐层信息分解：C270 的 connector 结论依赖 mask/模态，core… | — | [Encoder/主干][] |
| 2026-12-13 | [C270](../../../experiments/2026-12-13_c270-layer-paired-information-decomposition/README.md) | C270 逐层配对信息分解：主要可恢复损失在 frontend→head，core 对源/目标作用不对称 | 裁决：在当前线性可读、pooled、no-mask 协议下… | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无… | 裁决：不转默认、不延长、不扫权重/margin/K/步数 | [语义对齐][]、[读出/探针][]、[区域 Grounding][] |
| 2026-12-13 | [C246](../../../experiments/2026-12-13_c246-cross-pred-residual/README.md) | C246 cross-pred pooled 残差：目标激活但没有改善 direct，400 配对下… | 裁决：残差项在 step 3 正常激活，但训练残差从 0.798（step50）反弹到… | [Encoder/主干][] |
| 2026-12-13 | [C243](../../../experiments/2026-12-13_c243-pair-teacher-key/README.md) | C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动 | 裁决：配对余弦机制稳定运行，但 100 步只把 pair 损失从约 1.0 降到… | [语义对齐][]、[读出/探针][] |
| 2026-12-13 | [C242](../../../experiments/2026-12-13_c242-teacher-key-hard-neg/README.md) | C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败 | 裁决：硬负例机制有效激活（loss 低于 uniform 子集下界、队列/选择正常）… | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [反塌缩/几何][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-12 | [2026-12-12_r0-bits-ledger](../../../experiments/2026-12-12_r0-bits-ledger/README.md) | R0：条件文本 NLL bits 账本 | — | — |
| 2026-12-12 | [C238](../../../experiments/2026-12-12_c238-asym-i2t-200/README.md) | C238 非对称 i2t 的 200 步延伸：head 信号未继续增长，content 指标不动，门禁失败 | 裁决：i2t-only 的头空间信号没有从 100 步的 4/103 继续增长（200 步为… | [Decoder 输出][] |
| 2026-12-12 | [C234](../../../experiments/2026-12-12_c234-goodview-single-factor-ablation/README.md) | C234 good-view 单变量消融：text PR 下降主要来自随机 caption，而非… | 裁决：目标单独消融基本恢复 control | [反塌缩/几何][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-12 | [C229](../../../experiments/2026-12-12_c229-p0h-cpd-nomask100/README.md) | C229 p0h 强 no-mask 教师 × CPD 100 步：独立 Z 无增益，不转默认 | 裁决：两臂 100 步后的独立 ridge 几乎相同，CPD 未给共享 Z 带来可迁移增益 | — |
| 2026-12-12 | [C226](../../../experiments/2026-12-12_c226-decoder-donor-token-contrast/README.md) | C226 decoder 同位 donor-token logit：未发现稳定的 donor 词汇移动 | 裁决：other source 没有把相同位置的 decoder logits 稳定推向… | [Decoder 源消费][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [反塌缩/几何][]、[记忆/矩][]、[训练/优化][] |
| 2026-12-12 | [C209](../../../experiments/2026-12-12_c209-caption-bow-objective/README.md) | C209 共享 caption 内容 token 袋辅助目标：100 步 A/B 未通过（含证据拼接更正） | 裁决：不通过，不扩步、不扫权重、不转默认 | — |
| 2026-12-12 | [C208](../../../experiments/2026-12-12_c208-default-infonce-bank/README.md) | C208 默认学生 Z InfoNCE + FIFO bank：配置启用与 100 步验证 | 裁决：实现/运行通过 | [记忆/矩][]、[Gauge/故障][] |
| 2026-12-10 | [2026-12-10_tga-teacher-gram](../../../experiments/2026-12-10_tga-teacher-gram/README.md) | 教师锚定跨模态对齐诊断与 TGA/CPD 100 步负结果（2026-12-10） | 结论：问题不是“Z 没有身份”，而是身份按模态分居 | [语义对齐][] |
| 2026-12-10 | [2026-12-10_p1-sample-contrast](../../../experiments/2026-12-10_p1-sample-contrast/README.md) | P1 样本级对比头与 B=1 队列反塌缩：300 步远程对照（2026-12-10） | — | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-10 | [C190](../../../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md) | C190：独立 test 复现 correct−shuffle 与核验对立 hard negatives | — | [数据/评测][] |
| 2026-12-10 | [C177](../../../experiments/2026-12-10_c177-param-window/README.md) | C177：前缀/最终窗口谱损失的编码器参数梯度 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-10 | [C163](../../../experiments/2026-12-10_c163-crossce-reach/README.md) | C163：固定 8 对跨模态 CE 可达性与源依赖 | — | — |
| 2026-12-10 | [C143](../../../experiments/2026-12-10_c143-attention-position/README.md) | C143：重排/平均目标位置的 attention 输出——候选 CE 反事实 | — | [读出/探针][] |
| 2026-12-09 | [C96](../../../experiments/2026-12-09_c96-cross-txt-weight/README.md) | C96：文本 cross-CE 独立权重百步验收 | — | — |
| 2026-12-09 | [C139](../../../experiments/2026-12-09_c139-spectral-pac-ungate/README.md) | C139：token_spectral 与 PAC 模态门控解耦的百步 A/B | — | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-09 | [C138](../../../experiments/2026-12-09_c138-teacher-ce/README.md) | C138：教师语义相似度能否解释学生 CE 候选排序 | — | [读出/探针][] |
| 2026-12-09 | [C123](../../../experiments/2026-12-09_c123-adam-component/README.md) | C123：reader 的 Adam 方向逐损失线性分解 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-09 | [C121](../../../experiments/2026-12-09_c121-autocast-stat-audit/README.md) | C121：C119 之后的二阶/Gram 统计 autocast 审计与精度修复 | — | [记忆/矩][]、[数据/评测][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[归一化/尺度][]、[数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C112](../../../experiments/2026-12-09_c112-full-path-loss-attribution/README.md) | C112：全可训练参数路径的活跃损失归因 | — | — |
| 2026-12-09 | [C111](../../../experiments/2026-12-09_c111-multisource-ranking/README.md) | C111：同 step 多源 logistic CE ranking 百步实验 | — | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-09 | [C110](../../../experiments/2026-12-09_c110-train-loss-path-stability/README.md) | C110：train 窗口损失路径稳定性 | — | [训练/优化][] |
| 2026-12-09 | [C109](../../../experiments/2026-12-09_c109-loss-path-attribution/README.md) | C109：活跃损失项 × 参数路径归因 | — | — |
| 2026-12-09 | [C100](../../../experiments/2026-12-09_c100-target-logit-margin/README.md) | C100：目标 logit 差 other-source margin 百步实验 | — | [Decoder 源消费][] |
| 2026-12-08 | [C92](../../../experiments/2026-12-08_c92-region-target-jepa/README.md) | C92：occurrence/chain 区域目标 JEPA 百步验收 | — | [区域 Grounding][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [Decoder 源消费][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C83](../../../experiments/2026-12-08_c83-c75-j1b-rng-paired-final/README.md) | C83 / C75-J1b：严格同 RNG 的 ctx+Y_hit cosine vs L1 | 裁决：J1b 未通过 | — |
| 2026-12-08 | [C77](../../../experiments/2026-12-08_c77-c75-j1a-cross-pred-l1/README.md) | C75-J1a cross-prediction masked L1：训练误差下降，但跨窗口配对未改善 | 裁决：不转默认、不扫 L1 权重/mask ratio/ε、不改用平滑 L1/Huber/MSE… | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[Decoder 输出][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C64](../../../experiments/2026-12-08_c64-token-frontend-distill/README.md) | C64 C63 + 逐 token native hidden 保持：早期能量骤降未被阻止… | 裁决：不转默认、不扫 token/NP 权重、不延长 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-08 | [C52](../../../experiments/2026-12-08_c52-content-only-ce/README.md) | C52 非特殊内容词-only dense CE：未恢复内容词或样本级配对 | 裁决：不转默认、不扫 special 列表/目标比例/权重、不延长、不扩大 B | [Decoder 源消费][] |
| 2026-12-08 | [C51](../../../experiments/2026-12-08_c51-dense-ce/README.md) | C51 高秩全 mask + dense cross-CE：训练稳定，但候选配对与一般源效用均未改善 | 裁决：不转默认、不扫权重/目标子集/层、不延长、不扩大 B | [训练/优化][] |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正 | [Gauge/故障][]、[动力学/Flow][]、[数据/评测][] |
| 2026-12-08 | [C49](../../../experiments/2026-12-08_c49-cross-pred-route/README.md) | C49 cross-prediction reader 路由修复：消除目标/源角色互换，配对仍未恢复 | 裁决：保留正确路由，不把旧 cross_pred 曲线当作正确实现的证据 | [Decoder 源消费][]、[多模态接入][] |
| 2026-12-07 | [2026-12-07_pac-off-ablation](../../../experiments/2026-12-07_pac-off-ablation/README.md) | PAC 包关闭：损失权重与优化器调度同时改变，配对/秩仍未恢复 | — | [训练/优化][] |
| 2026-12-07 | [2026-12-07_gram0-anchor-ablation](../../../experiments/2026-12-07_gram0-anchor-ablation/README.md) | Gram=0（保留 C7-N）100 步消融：未解除集中或配对失败 | — | — |
| 2026-12-07 | [C46](../../../experiments/2026-12-07_c46-native-token/README.md) | C46 逐 token 原生 hidden 蒸馏：训练方向拟合下降，held-out 可读性与配对均未改善 | 裁决：不转默认、不扫权重/层/λ、不延长、不扩大 B | [读出/探针][] |
| 2026-12-07 | [C43](../../../experiments/2026-12-07_c43-mean-residual/README.md) | C43 历史均值残差蒸馏：教师残差信号增强，学生拟合有限且未恢复配对 | 裁决：不转默认、不扫 α/λ/eps、不延长、不扩大 B | — |
| 2026-12-07 | [C35](../../../experiments/2026-12-07_c35-gradient-reach/README.md) | C35 cross/recon/JEPA 梯度可达性：cross 非零且量级可比… | 结论：cross 梯度可达，全可训练参数范数与 recon/JEPA 同量级 | [训练/优化][] |
| 2026-12-07 | [C34](../../../experiments/2026-12-07_c34-native-ridge/README.md) | C34 JEPA pooled Z→原生 SigLIP 教师 ridge：高读出余弦，不恢复配对 | 裁决：不进入 pooled ridge/蒸馏扫参 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-07 | [C33](../../../experiments/2026-12-07_c33-train-window-ce/README.md) | C33 train-split 32 候选 CE：分布内弱正间隔，top1 仍低 | — | — |
| 2026-12-07 | [C31](../../../experiments/2026-12-07_c31-text-tower-mask/README.md) | C31 冻结 SigLIP 文本塔 mask 反事实：小幅 CE 变化，未恢复配对 | — | [数据/评测][] |
| 2026-12-07 | [C27](../../../experiments/2026-12-07_c27-allmask-cf/README.md) | C27 全 mask query + other-source CE margin：single-other… | 裁决：不转默认、不扫权重/margin、不延长、不扩大 B | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-07 | [C26](../../../experiments/2026-12-07_c26-allmask-zero-util/README.md) | C26 全 mask query：zero utility 增强一般图像源使用，但未建立正确配对 | 裁决：不转默认、不扫权重/margin、不延长 | [Decoder 源消费][] |
| 2026-12-07 | [C22](../../../experiments/2026-12-07_c22-alternating/README.md) | C22 短程交替优化：未形成稳定样本级对应，单次窗口符号对 mask 随机性敏感 | 裁决：不延长、不扫阶段长度/lr、不转默认 schedule | — |
| 2026-12-07 | [C21](../../../experiments/2026-12-07_c21-cf-siglip-frozen/README.md) | C21 高秩 SigLIP 冻结 + own/other CE margin：首窗口弱正，第二窗口未复现 | 裁决：不转默认、不扫权重/margin、不追加 full-detach 对照 | [Decoder 源消费][] |
| 2026-12-07 | [C19](../../../experiments/2026-12-07_c19-pc-frozen-both/README.md) | C19 高秩双臂冻结 + 对称 pooled 对比：共同余弦升高，正确配对仍不突出 | 裁决：不转默认、不扫温度/权重、不延长、不扩大 B，停止该 pooled 对比路径 | [Encoder/主干][] |
| 2026-12-06 | [2026-12-06_update-response](../../../experiments/2026-12-06_update-response/README.md) | 文本 JEPA 反转定位与新模态 lr 对照：更新响应、路径和梯度诊断 | — | [多模态接入][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_teacher-grounding-health](../../../experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — | [数据/评测][]、[区域 Grounding][] |
| 2026-12-06 | [2026-12-06_recon0-frontend-mechanism](../../../experiments/2026-12-06_recon0-frontend-mechanism/README.md) | Recon=0 前端机制消融：recon 不是集中的必要驱动 | — | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_query-context](../../../experiments/2026-12-06_query-context/README.md) | Query 可见上下文对照：target-mask vs 全 mask | — | — |
| 2026-12-06 | [2026-12-06_paired-contrast](../../../experiments/2026-12-06_paired-contrast/README.md) | 配对 masked-mean 对称对比：0.3B / B=1,g=4 / 100 步 | — | — |
| 2026-12-06 | [2026-12-06_nocrossrec-frontend-mechanism](../../../experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md) | Recon=0 + Cross=0：前端集中仍存在 | — | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_lr-schedule](../../../experiments/2026-12-06_lr-schedule/README.md) | PAC shared 学习率消融：pac_z_lr_scale=1.0 | — | [训练/优化][] |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [反塌缩/几何][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_gradient-balance](../../../experiments/2026-12-06_gradient-balance/README.md) | 损失梯度平衡与 recon 降权：100/200 步诊断 | — | [训练/优化][] |
| 2026-12-06 | [2026-12-06_grad-attribution](../../../experiments/2026-12-06_grad-attribution/README.md) | 逐损失梯度归因：B=1/g=4 谱势尖峰的放大位置 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_frontend-information-loss](../../../experiments/2026-12-06_frontend-information-loss/README.md) | 前端信息保留定位：attention→首个 SSM→head/core 的逐层谱证据 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_centered-cross-pred](../../../experiments/2026-12-06_centered-cross-pred/README.md) | 序列内中心化 cross-prediction：双 seed 短训与预训练检索参照 | — | [归一化/尺度][]、[读出/探针][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [反塌缩/几何][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [反塌缩/几何][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [反塌缩/几何][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-06 | [C13](../../../experiments/2026-12-06_c13-direct-context/README.md) | C13 context→target 直接余弦：损失下降，但 mask 不敏感性与配对未改善 | 裁决：不转默认、不扫更大权重、不延长同一配方 | — |
| 2026-12-06 | [2026-12-06_amplifier-ablation](../../../experiments/2026-12-06_amplifier-ablation/README.md) | 单因子放大器消融：只关 higher 或只关 gauss | — | [反塌缩/几何][] |
| 2026-12-05 | [2026-12-05_paired-hsic](../../../experiments/2026-12-05_paired-hsic/README.md) | 配对 HSIC 短程实验：高/低权重与置换检验 | — | [语义对齐][]、[数据/评测][] |
| 2026-12-05 | [2026-12-05_flickr-paired-data](../../../experiments/2026-12-05_flickr-paired-data/README.md) | Flickr/COCO 配对数据消融与读取容量诊断 | 结论：在纯 Flickr 配对 eval 上，换图对 CE 的平均影响仍只有约… | [数据/评测][] |
| 2026-12-05 | [2026-12-05_dense-cross-ce](../../../experiments/2026-12-05_dense-cross-ce/README.md) | 修复非零 pad + dense 跨模态 CE：0.3B / B=1,g=4 / 100 步对照 | — | — |
| 2026-12-05 | [2026-12-05_cross-text-allmask](../../../experiments/2026-12-05_cross-text-allmask/README.md) | 跨模态 query 去捷径：CE / cross_pred 全 mask 短程对照 | — | [Decoder 源消费][] |
| 2026-12-05 | [2026-12-05_counterfactual-source](../../../experiments/2026-12-05_counterfactual-source/README.md) | Other-source 反事实 CE 排序：stop-grad 与完整差分对照 | — | [Decoder 源消费][]、[训练/优化][] |

## 记忆系统、M̄ 与矩统计（memory-moments，44 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [2026-12-16_image-gauge-ema-warmup-300](../../../experiments/2026-12-16_image-gauge-ema-warmup-300/README.md) | EMA 谱守卫 warmup 校正版 300 步（gauge_ema_norm300） | 状态：已完成 · G2/G5/G6 PASS，G1/G3/G4 FAIL（阴性） | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_image-gauge-ema-guard-300](../../../experiments/2026-12-15_image-gauge-ema-guard-300/README.md) | EMA 谱守卫 300 步：把「窗口样本谱」换成「跨 step EMA 谱」 | 状态：已完成 · G1/G2/G3 FAIL、G4/G5/G6 PASS（阴性… | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-15 | [C500](../../../experiments/2026-12-15_c500-sng-image-bank/README.md) | C500 SNG image-path frozen bank | 状态：Gate 0 未完成 | — |
| 2026-12-14 | [C398](../../../experiments/2026-12-14_c398-variance-guarded-relational/README.md) | C398 带方差守卫的二阶目标：z-scored distance correlation 预注册 | — | [反塌缩/几何][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [Decoder 源消费][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [反塌缩/几何][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | — | [语义对齐][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [反塌缩/几何][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C351](../../../experiments/2026-12-14_c351-readout-bank/README.md) | C351 配对记忆读出头：机制成立、几何零代价，但 100 步在线 FIFO 因覆盖与陈旧未过门 | — | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C349](../../../experiments/2026-12-14_c349-token-fifo-covariance/README.md) | C349 跨图 token FIFO + 非对角相关惩罚：把软反塌缩升级为秩证书（条件性预注册，未跑） | — | [反塌缩/几何][] |
| 2026-12-14 | [C339](../../../experiments/2026-12-14_c339-mop-token-readout/README.md) | C339 MoP vs 单共享 P：混合组候选上的分组投影记忆 | 结论：图像 token 有组内词身份，但 P 是组特定线性轴 | [读出/探针][] |
| 2026-12-14 | [C331](../../../experiments/2026-12-14_c331-ema-logit-bias/README.md) | C331 跨 step EMA 类均值 logit 偏置：100 步——去偏消除类吞并，但 C315 的… | — | [语义对齐][]、[Decoder 输出][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[读出/探针][] |
| 2026-12-13 | [2026-12-13_teacher-interface-audit](../../../experiments/2026-12-13_teacher-interface-audit/README.md) | 教师 bank 样本级接口审计：train-center 85/84 是当前唯一稳定对齐，content 仅… | 裁决：教师 bank key 是当前唯一稳定的样本级对齐接口：训练清单中心（v2）在 103… | [语义对齐][]、[数据/评测][] |
| 2026-12-13 | [C275](../../../experiments/2026-12-13_c275-valid-pair-nuisance-null/README.md) | C275 valid 配对 ridge 的长度层内 null：长度不能解释信号，大记忆仍不足 | 裁决：长度层内配对零模型被显著超过 | [读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C271](../../../experiments/2026-12-13_c271-valid-embed-memory-bridge-budget/README.md) | C271 valid 小记忆 early-embed 桥预算：i2t 几乎无增益，不实现 FIFO ridge | 裁决：不满足在线桥预注册门禁 | [读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [读出/探针][]、[多模态接入][]、[训练/优化][] |
| 2026-12-13 | [C261](../../../experiments/2026-12-13_c261-text-decoder-clean-z-fit/README.md) | C261 decoder-only clean-Z SFT：400 行有限拟合、不迁移；16 行重复记忆恶化… | 裁决：400 行主实验只让 fit64 all-valid CE 降 0.327 nats（未达… | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-13 | [C200](../../../experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | 结论（收窄）：P0 bank 读出在 1600 次配对采样处达到 holdout… | [数据/评测][]、[训练/优化][] |
| 2026-12-12 | [C236](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md) | C236 强教师 bank key × 内容 token 读出：100 步仍在地板 | 裁决：否定“只要 key 足够强、query 换成内容 token 注意力读出，100… | [语义对齐][]、[读出/探针][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [反塌缩/几何][]、[损失目标][]、[读出/探针][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |
| 2026-12-12 | [C208](../../../experiments/2026-12-12_c208-default-infonce-bank/README.md) | C208 默认学生 Z InfoNCE + FIFO bank：配置启用与 100 步验证 | 裁决：实现/运行通过 | [损失目标][]、[Gauge/故障][] |
| 2026-12-12 | [C198](../../../experiments/2026-12-12_c198-frozen-key/README.md) | C198 冻结教师线性 key 映射（P0 bank → 内容 query） | 裁决（内容侧）：不扩到 200/300/400 步，不扫权重/队列/温度，不转默认 | — |
| 2026-12-11 | [C197](../../../experiments/2026-12-11_c197-conditional-memory-ab/README.md) | C197 条件记忆与反事实对齐短程 A/B | — | [语义对齐][] |
| 2026-12-10 | [2026-12-10_p1-sample-contrast](../../../experiments/2026-12-10_p1-sample-contrast/README.md) | P1 样本级对比头与 B=1 队列反塌缩：300 步远程对照（2026-12-10） | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-10 | [C193](../../../experiments/2026-12-10_c193-modality-scope/README.md) | C193：混合配对 batch 的按模态更新掩码与 EMA 冻结 | — | [多模态接入][] |
| 2026-12-10 | [C152](../../../experiments/2026-12-10_c152-uncentered-spectral/README.md) | C152：非中心化二阶矩谱的常数点逃逸边界 | 裁决：不实现训练项、不跑远程实验、不改变默认谱势 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-09 | [C130](../../../experiments/2026-12-09_c130-sequence-fifo-ab/README.md) | C130：序列均值跨 step FIFO 的百步同配方 A/B | — | — |
| 2026-12-09 | [C127](../../../experiments/2026-12-09_c127-sequence-fifo/README.md) | C127：跨 step 序列均值精确行 FIFO 的实现与 GPU 预检 | — | — |
| 2026-12-09 | [C121](../../../experiments/2026-12-09_c121-autocast-stat-audit/README.md) | C121：C119 之后的二阶/Gram 统计 autocast 审计与精度修复 | — | [损失目标][]、[数据/评测][] |
| 2026-12-09 | [C119](../../../experiments/2026-12-09_c119-mbar-psd/README.md) | C119：M̄ 二阶矩的 autocast 精度缺陷与修复 | — | [反塌缩/几何][] |
| 2026-12-09 | [C116](../../../experiments/2026-12-09_c116-mbar-diagnostics/README.md) | C116：M̄ 最终窗口口径、EMA 滞后与 W/G/B 只读审计 | — | [数据/评测][] |
| 2026-12-09 | [C114](../../../experiments/2026-12-09_c114-mbar-ab/README.md) | C114：\(\bar M\) window 历史合并的 on/off 百步 A/B | — | — |
| 2026-12-09 | [C107](../../../experiments/2026-12-09_c107-moment-reset/README.md) | C107：Adam 历史动量冲突定位与一次性清零反事实 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [反塌缩/几何][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C93](../../../experiments/2026-12-08_c93-joint-moments/README.md) | C93：联合模态向量与 \(C_{IT}\) 独立矩工具 | — | [反塌缩/几何][] |
| 2026-12-08 | [C80](../../../experiments/2026-12-08_c80-stat-predictability/README.md) | C80 方案 A 只读预检：低维二阶摘要可拟合但 held-out 泛化弱，长度先验解释主要文本收益 | 裁决：不建议据此进入方案 A 的端到端训练 | — |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[读出/探针][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-07 | [C29](../../../experiments/2026-12-07_c29-reader-fixed4/README.md) | C29 固定 4 对 reader/decoder 拟合：能记忆但不迁移 | 裁决：通路可以记忆 4 对，但没有 held-out 配对泛化 | [Decoder 源消费][] |
| 2026-12-06 | [2026-12-06_recon0-frontend-mechanism](../../../experiments/2026-12-06_recon0-frontend-mechanism/README.md) | Recon=0 前端机制消融：recon 不是集中的必要驱动 | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_nocrossrec-frontend-mechanism](../../../experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md) | Recon=0 + Cross=0：前端集中仍存在 | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-05 | [2026-12-05_mbar-position-q](../../../experiments/2026-12-05_mbar-position-q/README.md) | M̄ 序列 W/G 与内容位置 q 诊断：短程验证报告 | — | [Encoder/主干][] |

## 多模态接入、路由、槽位与对应性（multimodal-access-routing，21 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-15 | [C482](../../../experiments/2026-12-15_c482-history-route-audit/README.md) | C482：历史实验路线复核台账 | 结论：值得做一次保存权重的官方 eval + source CE，不值得直接延长… | [数据/评测][] |
| 2026-12-15 | [C404](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | 状态（2026-12-15 08:55 更新）： | [读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_modality-gap-rotation](../../../experiments/2026-12-14_modality-gap-rotation/README.md) | 模态间隙是全局正交旋转（只读诊断） | 结论：z_img ≈ R·z_txt + 小内容残差，R 正交 | [反塌缩/几何][] |
| 2026-12-14 | [2026-12-14_cross-modal-mean-target](../../../experiments/2026-12-14_cross-modal-mean-target/README.md) | 跨模态均值目标：把图像 token 均值对齐到冻结文本塔的语义均值（预注册，待跑） | 状态：原 query 版设计已撤回（2026-12-14 17:15），不得按原定义运行 | [语义对齐][] |
| 2026-12-14 | [C397](../../../experiments/2026-12-14_c397-reader-extra-slots/README.md) | C397 reader 带宽/接口：top-k、extra slots 与 slot 专用输出投影预检均为阴性 | 结论：固定锐化只改变支撑，不提高有效秩，且降低 RSA | [Decoder 源消费][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[Decoder 源消费][]、[读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C300](../../../experiments/2026-12-13_c300-crossmodal-generation-probe/README.md) | C300 跨模态生成判据（DEV §3.19）只读探针：p0h_s400 上 Δ 不可测 | — | [读出/探针][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [归一化/尺度][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [记忆/矩][]、[读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [读出/探针][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-13 | [C256](../../../experiments/2026-12-13_c256-asv-masked-view-minimal/README.md) | C256 ASV-D 最小 masked-view 验证器：可训练、无跨模态迁移 | 裁决：机制激活且未造成 NaN/OOM，但没有显示 raw/centered 跨模态、教师… | [Decoder 输出][] |
| 2026-12-13 | [C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103）… | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-13 | [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份 | [语义对齐][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-12 | [C202](../../../experiments/2026-12-12_c202-image-text-source-sensitivity/README.md) | C202：对称 image→text token 路由的文本源敏感性预检 | — | [Decoder 源消费][] |
| 2026-12-10 | [C193](../../../experiments/2026-12-10_c193-modality-scope/README.md) | C193：混合配对 batch 的按模态更新掩码与 EMA 冻结 | — | [记忆/矩][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [Encoder/主干][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C76](../../../experiments/2026-12-08_c76-c70-modality-dropout/README.md) | C76 C70 目标内容 dropout：ctx/alternate 100 步对照，跨窗口配对未改善 | 裁决：不转默认，C70 保留 DEV | — |
| 2026-12-08 | [C66](../../../experiments/2026-12-08_c66-q-spiking-adapter/README.md) | C66 CrossModalReader Q 支路 LIF/GELU 适配器：实现、Lean/CPU 门禁与… | 状态：默认 none | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[记忆/矩][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-08 | [C49](../../../experiments/2026-12-08_c49-cross-pred-route/README.md) | C49 cross-prediction reader 路由修复：消除目标/源角色互换，配对仍未恢复 | 裁决：保留正确路由，不把旧 cross_pred 曲线当作正确实现的证据 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_update-response](../../../experiments/2026-12-06_update-response/README.md) | 文本 JEPA 反转定位与新模态 lr 对照：更新响应、路径和梯度诊断 | — | [损失目标][]、[训练/优化][] |

## 归一化、中心化与尺度/温度（normalization-scaling，35 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [反塌缩/几何][]、[读出/探针][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_frame-trunk-100](../../../experiments/2026-12-15_frame-trunk-100/README.md) | 帧在共享主干输入端：attention core + 标量 RMSNorm（DEV §2.2.119… | 状态：已完成（六臂，全部 EXIT=0）：B（attention-only +… | [语义对齐][]、[Encoder/主干][] |
| 2026-12-15 | [2026-12-15_centered-cfd-100](../../../experiments/2026-12-15_centered-cfd-100/README.md) | P1b：中心化闭式适配器蒸馏（ccfd，200 步） | 状态：200 步完成、EXIT=0 | [损失目标][]、[Encoder/主干][] |
| 2026-12-15 | [C403](../../../experiments/2026-12-15_c403-centered-pooled-target/README.md) | C403 池化目标去中心：把共模从优化问题里拿掉 | 状态：100 步完成并释放主机 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C375](../../../experiments/2026-12-14_c375-centered-feature/README.md) | C375 去中心特征蒸馏：消除秩 1 捷径（待跑） | 状态：已跑（westb4090，exit 0，租约 L0081 已释放） | [损失目标][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364b-centered-source-captioning/README.md) | C364b 去 bag 的源视图训练臂：opt-in 已实现、默认关闭、未启动（D6 给出去 bag… | 状态：implemented_default_off | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-14 | [C358](../../../experiments/2026-12-14_c358-intercept-only/README.md) | C358 只做截距（中心化）的消融臂：把 C354 的"截距 vs 旋转"分开 | 裁决：截距修正单独就能让零样本读出（centered 口径）从 ~0.5–0.7× 抬到… | [损失目标][] |
| 2026-12-14 | [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-centered-token-readout/README.md) | C352 token 读出分解 + 源通道分解：准确率活在每图 bag 码，逐 token 项可拟合但源盲… | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C348](../../../experiments/2026-12-14_c348-frozen-source-rehearsal/README.md) | C348 冻结源 32 样本重复 SFT：解码器能读冻结源（CE gap +0.77 nat）… | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-14 | [C342](../../../experiments/2026-12-14_c342-vocab-scaling-token/README.md) | C342 — 138 词 token 读出的词表放大检验 | 状态：P 拟合 + 100 步周期 refit 完成（2026-12-14） | [读出/探针][] |
| 2026-12-14 | [C335](../../../experiments/2026-12-14_c335-data-scaling-token-readout/README.md) | C335 数据放大：44 词 / 1936 条随机候选任务，检验 train-fit→test 转化 | 裁决：G0c/G1/G2/G3 全过（G2 用无偏 test） | [读出/探针][]、[数据/评测][] |
| 2026-12-14 | [C313](../../../experiments/2026-12-14_c313-cec-gate0ppp/README.md) | C313 CEC Gate 0‴：公共模态只占三分之一，中心化残差仍未过 | 裁决：Gate 0‴ 未通过 | [反塌缩/几何][] |
| 2026-12-13 | [C280](../../../experiments/2026-12-13_c280-residual-surprise-p0h/README.md) | C280 p0h 残差惊喜诊断：上下文可约性稳定，异常尺度不稳定 | 裁决：可约性在两切片复现，但留出白化异常不稳定 | — |
| 2026-12-13 | [C277](../../../experiments/2026-12-13_c277-valid-instance-subspace-gradient/README.md) | C277：valid 实例高秩方向的梯度、参数组尺度与裁剪归因 | 裁决：证据不足以上调任何损失、改默认 mask/结构或直接实施分组裁剪 | [训练/优化][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [读出/探针][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[反塌缩/几何][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-12 | [2026-12-12_validator-confusion](../../../experiments/2026-12-12_validator-confusion/README.md) | 验证器伪配对审计：高精度覆盖不足，双向一致性与多正例上界均低 | — | [数据/评测][] |
| 2026-12-12 | [C221](../../../experiments/2026-12-12_c221-image-mse-gradient-dose/README.md) | C221 图像 MSE 梯度剂量与路径尺度：不是单纯像素平均，也不是 core 单点截断 | 裁决：原始梯度不均衡存在，且沿 decoder backbone/reader/core 持续缩小 | [Encoder/主干][]、[训练/优化][] |
| 2026-12-10 | [C179](../../../experiments/2026-12-10_c179-reader-components/README.md) | C179：分离 reader 的 source message 与 q 残差尺度 | — | [Decoder 源消费][] |
| 2026-12-10 | [C178](../../../experiments/2026-12-10_c178-reader-scale/README.md) | C178：固定 query、隔离 reader 输出尺度的 CE 反事实 | — | [Decoder 源消费][] |
| 2026-12-10 | [C168](../../../experiments/2026-12-10_c168-ce-normalization/README.md) | C168：空目标微批的 CE 归一化边界 | — | — |
| 2026-12-10 | [C152](../../../experiments/2026-12-10_c152-uncentered-spectral/README.md) | C152：非中心化二阶矩谱的常数点逃逸边界 | 裁决：不实现训练项、不跑远程实验、不改变默认谱势 | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[损失目标][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C78](../../../experiments/2026-12-08_c78-frontend-anchor/README.md) | C78 frontend 归一化锚残差：早期骤降未被阻止，文本几何部分改善但配对未通过 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-07 | [C16](../../../experiments/2026-12-07_c16-frontend-center/README.md) | C16 frontend norm 居中 anchor：低能量相对秩保留，但最终 Z 与配对失败 | 裁决：不转默认、不扫权、不追加图像臂 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-07 | [C15](../../../experiments/2026-12-07_c15-centered-anchor/README.md) | C15 居中 anchor 余弦：文本局部几何部分改善，但未达秩/配对门槛 | 裁决：文本 PR/rank99 与 mask 响应有部分改善，但 rank99=4、图像… | [反塌缩/几何][] |
| 2026-12-06 | [2026-12-06_trace-norm-spectrum](../../../experiments/2026-12-06_trace-norm-spectrum/README.md) | 迹归一化谱势：梯度尺度、谱形状与配对边界 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_centered-cross-pred](../../../experiments/2026-12-06_centered-cross-pred/README.md) | 序列内中心化 cross-prediction：双 seed 短训与预训练检索参照 | — | [损失目标][]、[读出/探针][] |
| 2026-12-06 | [2026-12-06_centered-anchor-feasibility](../../../experiments/2026-12-06_centered-anchor-feasibility/README.md) | C7 居中冻结锚几何保持：数学门禁与可行性报告 | 结论：有限代数与表示空间方向导数的 Lean 门禁已通过 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-06 | [2026-12-06_centered-anchor-audit](../../../experiments/2026-12-06_centered-anchor-audit/README.md) | C7 只读逐序列锚审计 | 结论：在本次 64 个样本（32 held-out + 32 train… | [数据/评测][] |
| 2026-12-06 | [C7](../../../experiments/2026-12-06_c7-rank-targets/README.md) | C7 + 尺度匹配 rank-adaptive 谱：先测 \(r,T_{a,r},\alpha\)，再定… | — | [反塌缩/几何][] |
| 2026-12-06 | [C12](../../../experiments/2026-12-06_c12-token-center/README.md) | C12 SSM 预归一化共模插值：λ0.25 未通过联合验收，不继续扫 λ | 裁决：图像相对秩有部分改善，但绝对能量/死亡维度、文本 rank99 与检索未达标 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-06 | [C11](../../../experiments/2026-12-06_c11-mid-cos/README.md) | C11 中间 frontend block5 余弦锚：训练稳定，但最终秩与配对未改善 | — | [Encoder/主干][]、[训练/优化][] |

## 读出、线性探针与检索/语义测量（readout-probe，163 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 | `source_health_fail`（G0–G3 PASS、G4 FAIL；raw/centered `.375/.477`/`.613/.664`；source512 CI 跨 0） | [语义对齐](../experiment-index/alignment-coordinate.md)、[反塌缩/几何](../experiment-index/anticollapse-geometry.md)、[Encoder/主干](../experiment-index/encoder-trunk-pooling.md)、[Decoder 源消费](../experiment-index/decoder-source.md) |
| 2026-12-17 | [C610](../../../experiments/2026-12-17_c610-cloze-mean-pr-200/README.md) | C610 C609 配方 200 步单 epoch 尝试（未达 200 步；暴露重标定依赖） | 状态：INCOMPLETE / INVALID（G0 FAIL：WARN only 188… | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_zreadout-identity](../../../experiments/2026-12-15_zreadout-identity/README.md) | zid200：让判别项看见评测 Z（§2.2.137；G1 弱正向，G2 不完整，未确认机制） | — | [数据/评测][] |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [反塌缩/几何][]、[归一化/尺度][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成 | [Encoder/主干][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_frozen-readout-metric-toy](../../../experiments/2026-12-15_frozen-readout-metric-toy/README.md) | 冻结共享度量读出：速率谱、度量陷波与子空间限制（2026-12-15） | — | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_dz-interface-feasibility](../../../experiments/2026-12-15_dz-interface-feasibility/README.md) | Δz 作为语义/动作接口的可行性：PushT 冻结表征只读探针 | 结论：Δz 不是通用 JEPA/视觉编码器天然具备的语义接口 | [动力学/Flow][] |
| 2026-12-15 | [2026-12-15_dose400-recipe-guard](../../../experiments/2026-12-15_dose400-recipe-guard/README.md) | 400 步剂量：唯一同时改善 identity 与锚的配方能否继续收益 | 状态：已完成 400 步与固定探针：D1 identity 平台，D2/D3 通过 | [反塌缩/几何][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [Decoder 源消费][]、[损失目标][]、[Gauge/故障][]、[Decoder 输出][] |
| 2026-12-15 | [C529](../../../experiments/2026-12-15_c529-count-source-gate/README.md) | C529：计数源门（T-C）+ 无 decoder 的 reader 带宽探针（只读） | 状态：形式裁决 NO_POWER（L1 未过冻结门槛），但得到三条比裁决更有信息量的事实，其中… | [Decoder 源消费][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[损失目标][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [Decoder 源消费][]、[损失目标][]、[Decoder 输出][] |
| 2026-12-15 | [C517](../../../experiments/2026-12-15_c517-synthetic-attribute-source-gate/README.md) | C517：合成属性源门（T-S，只读） | 状态：TASK_PRIOR_TOO_STRONG | [Decoder 源消费][] |
| 2026-12-15 | [C507](../../../experiments/2026-12-15_c507-synthetic-student-readout/README.md) | C507：p0h 学生在受控合成因子上的 pooled-Z 可读性门（只读） | 状态：COMPLETED_VALID_RUN = INCONCLUSIVE（2026-12-15… | [Encoder/主干][] |
| 2026-12-15 | [C505](../../../experiments/2026-12-15_c505-source-necessary-content-gate/README.md) | C505：p0h_s400 图像源必要性门（只读） | 状态：SOURCE_USE_PARTIAL，但不支持“正确视觉内容被选择” | [Decoder 源消费][] |
| 2026-12-15 | [C502](../../../experiments/2026-12-15_c502-synthetic-siglip-teacher-gate/README.md) | C502：受控合成因子的 SigLIP2 教师可读性门（只读） | 状态：GO_STUDENT_PREFLIGHT | — |
| 2026-12-15 | [C490](../../../experiments/2026-12-15_c490-c464-decoder-bridge-feasibility/README.md) | C490：decoder own/other/zero 管线可行性——16 行区间跨 0，不构成源特异性 | — | [Decoder 源消费][] |
| 2026-12-15 | [C472](../../../experiments/2026-12-15_c472-input-cdc-gate0/README.md) | C472 输入响应 CDC Gate 0：执行配置、运行手册与结果 | 状态：正式 32 图已完成 | [语义对齐][] |
| 2026-12-15 | [C468](../../../experiments/2026-12-15_c468-multicap-ridge-denoise/README.md) | C468：多 caption 均值的 ridge 降噪检验——增益不稳定，未过预注册门（只读） | 裁决：mean 降噪臂停止，不进入训练机制 | — |
| 2026-12-15 | [C456](../../../experiments/2026-12-15_c456-c436-stage1-train4096-ridge/README.md) | C456 / C417b：stage1 专属 train4096 ridge 对照 | 状态：完成 | — |
| 2026-12-15 | [C448](../../../experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | C448：冻结 projection 的 head-only 100 步判别——prehead… | 状态：有效 100 步已完成（PREFLIGHT_EXIT=0、ARM EXIT=0） | [Encoder/主干][] |
| 2026-12-15 | [C440](../../../experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | C440：2048 行 ridge + pool-detach 400 步——编码器健康恢复，但直接 Z… | 状态：完成，EXIT=0 | [语义对齐][]、[Encoder/主干][] |
| 2026-12-15 | [C438](../../../experiments/2026-12-15_c438-ridge-pool2048-400/README.md) | C438：2048 行 ridge 读出 400 步——检索随数据量改善，但健康与绝对精度仍未达标 | 状态：完成 | [Encoder/主干][]、[数据/评测][] |
| 2026-12-15 | [C436](../../../experiments/2026-12-15_c436-ridge-independent-test/README.md) | C436：ridge400 独立行复现——实例迁移通过，反塌缩/语义/decoder 迁移未通过 | 状态：完成 | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-15 | [C434](../../../experiments/2026-12-15_c434-text-token-color-readout/README.md) | C434 文本 token 读出与颜色语义：跨模型预检，非 C404 同模型裁决 | 状态：只读完成 | — |
| 2026-12-15 | [C429](../../../experiments/2026-12-15_c429-text-layer-readout-audit/README.md) | C429 文本/图像分层 ridge 审计：初版缓存混用，p0h 结论已更正 | 状态：初版 raw/layer_ridge.json 的 p0h 解释作废 | [数据/评测][]、[训练/优化][] |
| 2026-12-15 | [C425](../../../experiments/2026-12-15_c425-shared-ridge-frame/README.md) | C425 独立双侧 ridge 与共享斜率：C404 的检索增益是不是共同标架？ | 状态：完成（只读，无训练） | [语义对齐][] |
| 2026-12-15 | [C404](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | 状态（2026-12-15 08:55 更新）： | [Encoder/主干][]、[多模态接入][] |
| 2026-12-14 | [2026-12-14_source-necessity-quotient](../../../experiments/2026-12-14_source-necessity-quotient/README.md) | G1 源必要性基线：实例身份被语义子空间遮蔽，商空间里训练增益 5.5× | 结论据此收紧为：锚项比 init 略好（−0.035 nat，CI 排除 0），主目标破坏… | [Decoder 源消费][] |
| 2026-12-14 | [2026-12-14_m3-teacher-readout-ceiling](../../../experiments/2026-12-14_m3-teacher-readout-ceiling/README.md) | 教师读出上限：共用教师适配器为何不能定帧（只读诊断，无训练、无 GPU） | — | [Encoder/主干][]、[Gauge/故障][] |
| 2026-12-14 | [2026-12-14_gauge-synthetic-probe](../../../experiments/2026-12-14_gauge-synthetic-probe/README.md) | 定帧机制的合成探针：为什么 InfoNCE 不行、居中的强配对对齐才行 | — | [损失目标][]、[Gauge/故障][] |
| 2026-12-14 | [2026-12-14_frozen-readout-after-decoupled-geometry](../../../experiments/2026-12-14_frozen-readout-after-decoupled-geometry/README.md) | 解耦几何后的“新鲜冻结读出”验证：Z 本身是否变得更可读（预注册，待跑） | 状态：已预注册并排队 | [反塌缩/几何][] |
| 2026-12-14 | [2026-12-14_concept-cone-zeroshot](../../../experiments/2026-12-14_concept-cone-zeroshot/README.md) | 集合值词锥（零拟合）：文本词方向本身能不能读出图像里的这个词 | 状态：只读测量完成 | [语义对齐][] |
| 2026-12-14 | [C417](../../../experiments/2026-12-14_c417-train4096-teacher-readout/README.md) | C417 新信息源剂量：train4096 配对拟合 → 独立 eval/test512 | — | [数据/评测][] |
| 2026-12-14 | [C415](../../../experiments/2026-12-14_c415-multicaption-scene-readout/README.md) | C415 新信息源：多 caption 场景均值读出 | 状态：只读完成 | [数据/评测][] |
| 2026-12-14 | [C413](../../../experiments/2026-12-14_c413-instance-metric-reaudit/README.md) | C413 实例识别 CE 的共同码本复核：撤回“主目标专门压掉实例身份”的强结论 | — | — |
| 2026-12-14 | [C411](../../../experiments/2026-12-14_c411-teacher-fullspace-student-readout/README.md) | C411 教师全空间/PCA/随机投影的学生配对读出验证 | — | — |
| 2026-12-14 | [C409](../../../experiments/2026-12-14_c409-teacher-cca-topk-audit/README.md) | C409 教师 CCA top-k 共享子空间审计：top1 是真实配对轴，但不足以支撑身份目标 | 状态：只读完成 | [语义对齐][]、[数据/评测][] |
| 2026-12-14 | [C400](../../../experiments/2026-12-14_c400-instance-collapse-attribution/README.md) | C400 实例身份塌缩归因：关掉哪一项主损失能保住 init 的实例方向 | 状态：100 步五臂 + 300 步 no_cross 已完成 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [C392](../../../experiments/2026-12-14_c392-calibrated-concept-anchor/README.md) | C392 校准复合概念锚：V0 自读提升，但原锚迁移显著失败（SELF_READOUT_ONLY） | 裁决：SELF_READOUT_ONLY，停止该锚线，不延长、不扫 λ/权重 | [语义对齐][] |
| 2026-12-14 | [C391](../../../experiments/2026-12-14_c391-caption-crossmean-guard/README.md) | C391 完整 caption 跨模态均值 + 防塌缩守卫（400 步完成；检索/任务门失败） | 状态：400 步 EXIT=0、ckpt/argv 已验证 | [反塌缩/几何][] |
| 2026-12-14 | [C390](../../../experiments/2026-12-14_c390-lexicon-coverage-transfer/README.md) | C390 扩大词覆盖能否解决语义迁移：双侧各自可读，文本词方向仍不迁移到图像（只读） | 状态：完成 | — |
| 2026-12-14 | [C388](../../../experiments/2026-12-14_c388-bilateral-concept-anchor/README.md) | C388 双侧词锚假设：训练前发现 text_weight 是无效梯度开关，未开跑 | 状态：BLOCKED_BEFORE_TRAINING / 无 GPU 占用、无新… | [语义对齐][]、[训练/优化][] |
| 2026-12-14 | [C383](../../../experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | C383 source-Z 优化 oracle：能降低 CE，但不形成稳定身份间隔（p0h，8 行） | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C380](../../../experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md) | C380 词级语义到 decoder/instance 的迁移：词 AP 复现，源身份仍为零（100 步） | 状态：100 步 control/pooled 完成，word/source/ridge 探针完成 | [Decoder 源消费][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-token-set-class-ce/README.md) | C377 token-LSE 词类 CE：相对 pooled 无显著增量；语义目标相对 control… | 状态：100 步四臂完成 | [语义对齐][]、[Encoder/主干][] |
| 2026-12-14 | [C376](../../../experiments/2026-12-14_c376-calibrated-feature-weight/README.md) | C376 标定权重的去中心特征蒸馏：weight=200（待跑） | 状态：已跑（westb4090，exit 0，租约 L0085 已释放） | [损失目标][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |
| 2026-12-14 | [C371](../../../experiments/2026-12-14_c371-projector-only-hard-anchor/README.md) | C371 只训图像投影 + 硬锚：读出任务几乎不给图像侧梯度（已跑） | 状态：已跑（westb4090，exit 0） | [训练/优化][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [反塌缩/几何][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-pooled-band/README.md) | C364 池化谱带：PR 目标达成（.040→.078）… | 状态：已跑（westb4090，exit 0） | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C363](../../../experiments/2026-12-14_c363-spectral-floor/README.md) | C363 谱带地板：用构造性 PR 下界换语义读出的几何安全（已实现 + 单测，预注册未跑） | 状态：两臂已跑（nma1a800，exit 0） | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [反塌缩/几何][]、[记忆/矩][]、[训练/优化][] |
| 2026-12-14 | [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — | [语义对齐][]、[反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-centered-token-readout/README.md) | C352 token 读出分解 + 源通道分解：准确率活在每图 bag 码，逐 token 项可拟合但源盲… | — | [Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-14 | [C351](../../../experiments/2026-12-14_c351-readout-bank/README.md) | C351 配对记忆读出头：机制成立、几何零代价，但 100 步在线 FIFO 因覆盖与陈旧未过门 | — | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-query-conditioned-readout/README.md) | C350 查询条件化 token 读出：位置无关读出的词袋下限已被证明，下一步只能逐位置（预注册，未实现） | 裁决：G0 失败 → GPU 臂不启动，不扫 Q/λ/K、不延长 | — |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-frozen-source-full/README.md) | C350 冻结源全训练读出：校准蒸馏 + 冻结源首次同时给出 val CE<ln16、+0.56 nat… | 状态：四条 100 步臂已跑（nma1a800，exit 0） | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C344](../../../experiments/2026-12-14_c344-source-word-readout/README.md) | C344 源词读出加性 logits 路径：已实现、默认关闭、CPU 冒烟通过，预检待主机 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C343](../../../experiments/2026-12-14_c343-readout-distill/README.md) | C343 读出教师蒸馏：own CE 首次跌破 ln16（2.69–2.72），但 token 秩塌到… | 结论：信息与线性读出都在，缺的是每样本的稠密信号 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C342](../../../experiments/2026-12-14_c342-vocab-scaling-token/README.md) | C342 — 138 词 token 读出的词表放大检验 | 状态：P 拟合 + 100 步周期 refit 完成（2026-12-14） | [归一化/尺度][] |
| 2026-12-14 | [C342](../../../experiments/2026-12-14_c342-pfit138-rerun/README.md) | 为什么周期性重拟合没有持续收益（pfit138 / refit 100 步复跑分析） | 结论： | [语义对齐][] |
| 2026-12-14 | [C339](../../../experiments/2026-12-14_c339-mop-token-readout/README.md) | C339 MoP vs 单共享 P：混合组候选上的分组投影记忆 | 结论：图像 token 有组内词身份，但 P 是组特定线性轴 | [记忆/矩][] |
| 2026-12-14 | [C336](../../../experiments/2026-12-14_c336-token-readout-multigroup/README.md) | C336 多词表共享 token 读出：单一 P 可覆盖 object/vehicle/animal | — | — |
| 2026-12-14 | [C335](../../../experiments/2026-12-14_c335-data-scaling-token-readout/README.md) | C335 数据放大：44 词 / 1936 条随机候选任务，检验 train-fit→test 转化 | 裁决：G0c/G1/G2/G3 全过（G2 用无偏 test） | [归一化/尺度][]、[数据/评测][] |
| 2026-12-14 | [C334](../../../experiments/2026-12-14_c334-token-readout-transfer/README.md) | C334 跨词表 token 读出迁移：P 是共享映射还是 object 专用探针？ | — | — |
| 2026-12-14 | [C333](../../../experiments/2026-12-14_c333-combined-cloze-readout/README.md) | C333 reader + token 组合读出：只读判断两条接口是否互补 | 裁决：主门失败 | [Decoder 源消费][] |
| 2026-12-14 | [C324](../../../experiments/2026-12-14_c324-residual-vicreg/README.md) | C324 残差 VICReg：100 步阴性——反塌缩完全恢复、词级完全保持，但 instance 检索零变化 | — | [反塌缩/几何][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-14 | [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的… | — | [语义对齐][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-14 | [C316](../../../experiments/2026-12-14_c316-tsmr-gate0pppp/README.md) | C316 TSMR Gate 0⁗：词级信号稳定，全局匹配仍接近机会 | — | — |
| 2026-12-14 | [C315](../../../experiments/2026-12-14_c315-source-info-nonlinear/README.md) | C315 源 Z 的非线性 / 注意力探针 | — | [Decoder 源消费][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[Decoder 源消费][]、[多模态接入][]、[数据/评测][] |
| 2026-12-13 | [C316](../../../experiments/2026-12-13_c316-reader-frozen-head-cloze/README.md) | C316 reader-only frozen-head cloze：冻结读出下训练 reader | 裁决：失败 | [Decoder 源消费][] |
| 2026-12-13 | [C313](../../../experiments/2026-12-13_c313-frozen-text-anchor-concept/README.md) | C313 文本锚定概念分类器：Gate 0 与 100 步 A/B 均阴性（训练 CE… | — | — |
| 2026-12-13 | [C310](../../../experiments/2026-12-13_c310-scrg-gate0-v2/README.md) | C310 SCRG Gate 0（判据 v2）：线性残差仍未过，秩覆盖通过 | 裁决：Gate 0（v2）仍未通过，第 4 步不启动 | — |
| 2026-12-13 | [C309](../../../experiments/2026-12-13_c309-scrg-gate0/README.md) | C309 SCRG Gate 0：秩覆盖通过，线性残差与梯度预算未通过 | — | [训练/优化][] |
| 2026-12-13 | [C307](../../../experiments/2026-12-13_c307-ssm-readout-sweep/README.md) | C307：SSM 读出 α / Dγ 初始化 / 读出 LR 六臂窄扫参 | 裁决：六臂均未通过 direct retrieval / source 配对迁移验收，不转默认… | [Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C304](../../../experiments/2026-12-13_c304-roundtrip-idempotence-probe/README.md) | C304 往返幂等残差探针（math/dev.md §3.20.7 第 3 步） | — | — |
| 2026-12-13 | [C302](../../../experiments/2026-12-13_c302-masked-query-reader-token-readout/README.md) | C302 masked-query token 读出：query 仅有有限先验，own-image… | 裁决：reader 没有在 query 之上增加可读出的目标 token 身份 | [Decoder 源消费][] |
| 2026-12-13 | [C301](../../../experiments/2026-12-13_c301-pooled-whitening-direct-retrieval-v2/README.md) | C301 pooled Z 固定白化/去共模：无稳定直接检索收益 | 裁决：未显示稳定收益，不继续扫描 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-13 | [C300](../../../experiments/2026-12-13_c300-crossmodal-generation-probe/README.md) | C300 跨模态生成判据（DEV §3.19）只读探针：p0h_s400 上 Δ 不可测 | — | [多模态接入][] |
| 2026-12-13 | [C299](../../../experiments/2026-12-13_c299-reader-decoder-token-use/README.md) | C299：clean-text 可读性与 masked-query reader/decoder 使用的逐… | 裁决：在 C294 odd-content 可连接的高频 open-class 目标上… | [Decoder 源消费][] |
| 2026-12-13 | [C297](../../../experiments/2026-12-13_c297-head-identity-retention/README.md) | C297：head 是否主动丢弃跨模态成对身份（预注册只读检验） | — | — |
| 2026-12-13 | [C294](../../../experiments/2026-12-13_c294-text-nonlinear-token-strata/README.md) | C294 token 分层：head 的 open-class 身份可被 MLP 部分恢复，final 不稳定 | 裁决：预注册的 open-class 子集 material-rescue 描述成立于 head | — |
| 2026-12-13 | [C293](../../../experiments/2026-12-13_c293-text-head-nonlinear-recoverability/README.md) | C293 文本 token 身份的非线性 MLP 可恢复性 | 裁决：严格 nonlinear-rescue 门槛未通过 | [Decoder 输出][] |
| 2026-12-13 | [C288](../../../experiments/2026-12-13_c288-ssm-readout100/README.md) | C288：SSM C/D/RMS 读出头 100 步单变量 A/B | 裁决：未通过机制与迁移验收 | [Encoder/主干][] |
| 2026-12-13 | [C286](../../../experiments/2026-12-13_c286-crosscaption-layer-transfer-v2/README.md) | C286 cap0 拟合的跨 caption ridge：有迁移，但窗口/句子/长度混杂下不稳定 | 裁决：mixed / inconclusive | — |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-ssm-readout/README.md) | C282：逐层梯度诊断与 SSM C/D/RMS 读出头 | 结论：至少在该 checkpoint/样本/损失上，早期与深层均有非零梯度，不支持把“早期有特征… | [Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C275](../../../experiments/2026-12-13_c275-valid-pair-nuisance-null/README.md) | C275 valid 配对 ridge 的长度层内 null：长度不能解释信号，大记忆仍不足 | 裁决：长度层内配对零模型被显著超过 | [记忆/矩][]、[数据/评测][] |
| 2026-12-13 | [C274](../../../experiments/2026-12-13_c274-text-pad-counterfactual-ridge/README.md) | C274 文本 pad 位置反事实：no-mask 的强跨模态 ridge 主要来自递增 pad 位置 | 裁决：no-mask 的强配对读出主要是 pad/物理位置协议效应，不能作为语义信息或训练方案证据 | — |
| 2026-12-13 | [C273](../../../experiments/2026-12-13_c273-paired-ridge-rank-curve/README.md) | C273 配对 ridge 的 SVD 秩曲线：语义低秩、唯一实例排序较高秩 | — | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C271](../../../experiments/2026-12-13_c271-valid-embed-memory-bridge-budget/README.md) | C271 valid 小记忆 early-embed 桥预算：i2t 几乎无增益，不实现 FIFO ridge | 裁决：不满足在线桥预注册门禁 | [记忆/矩][]、[训练/优化][] |
| 2026-12-13 | [C270](../../../experiments/2026-12-13_c270-layer-paired-information-decomposition/README.md) | C270 逐层配对信息分解：主要可恢复损失在 frontend→head，core 对源/目标作用不对称 | 裁决：在当前线性可读、pooled、no-mask 协议下… | [损失目标][]、[Encoder/主干][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [归一化/尺度][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C268](../../../experiments/2026-12-13_c268-head-only-decoder-control/README.md) | C268 head-only decoder-only 对照：复现大部分泛化，C267 的 head… | 裁决：decoder 对 head-only 输入分布的适应解释了 C267 的大部分 CE 改善 | [Decoder 源消费][] |
| 2026-12-13 | [C267](../../../experiments/2026-12-13_c267-text-head-only-sft/README.md) | C267 head-only 文本 SFT：held-out CE 稳定下降，绝对内容恢复仍不完整 | 裁决：相对泛化门禁通过：fit64 CE −0.780，train-holdout/eval 均约… | [Decoder 输出][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [Decoder 源消费][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[反塌缩/几何][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [记忆/矩][]、[多模态接入][]、[训练/优化][] |
| 2026-12-13 | [C263](../../../experiments/2026-12-13_c263-text-token-prototype-readout/README.md) | C263 final text Z 的 token 原型读出：fit 可记、held-out 不优于高频多数类 | 裁决：held-out 上没有超过同 eligible 子集的多数类基线 | — |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [Encoder/主干][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C259](../../../experiments/2026-12-13_c259-direct-student-pair-ridge/README.md) | C259 直接学生配对 ridge：早期层存在可泛化配对结构，head/core 后减弱 | — | [Encoder/主干][] |
| 2026-12-13 | [C258](../../../experiments/2026-12-13_c258-multipositive-semantic-retrieval/README.md) | C258 多正例语义检索：raw student 未超过置换 null，教师显著有效 | 裁决：“唯一配对 top1 太严格，掩盖了语义近邻”不能解释 raw Z 的失败 | [数据/评测][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练） | [数据/评测][]、[区域 Grounding][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合 | [语义对齐][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无… | 裁决：不转默认、不延长、不扫权重/margin/K/步数 | [语义对齐][]、[损失目标][]、[区域 Grounding][] |
| 2026-12-13 | [C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103）… | [反塌缩/几何][]、[多模态接入][] |
| 2026-12-13 | [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份 | [语义对齐][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-13 | [C248](../../../experiments/2026-12-13_c248-predictor-readout-audit/README.md) | C248 predictor/source 教师可读性审计：跨目标回归弱，但同目标 dual 与… | 裁决：必须区分两种“对齐” | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-13 | [C247](../../../experiments/2026-12-13_c247-frozen-g16-200/README.md) | C247 冻结读出 200 步 / g=16：读出 45/103 未达 50，raw direct 首次到… | 裁决：3200 配对把 eval-mean 读出从 C245 的 38 推到 45/103… | — |
| 2026-12-13 | [C245](../../../experiments/2026-12-13_c245-frozen-g16/README.md) | C245 冻结读出 + g=16：1600 配对把读出从 20 拉回 38/103，仍不足且 raw… | 裁决：把每步唯一配对数从 4 提到 16（400→1600 配对）后，eval-mean 读出… | — |
| 2026-12-13 | [C244](../../../experiments/2026-12-13_c244-frozen-readout/README.md) | C244 冻结教师键读出：起点 56/103，100 步后降到 20/103——400 配对预算过拟合 | 裁决：冻结读出把 key 对齐起点从 C243 的 c≈0.1 提到… | [训练/优化][] |
| 2026-12-13 | [C243](../../../experiments/2026-12-13_c243-pair-teacher-key/README.md) | C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动 | 裁决：配对余弦机制稳定运行，但 100 步只把 pair 损失从约 1.0 降到… | [语义对齐][]、[损失目标][] |
| 2026-12-13 | [C239](../../../experiments/2026-12-13_c239-asym-i2t-identity100/README.md) | C239 i2t identity query 100 步：去掉可学习头仍未通过 content 门禁 | 裁决：主门禁失败 | — |
| 2026-12-12 | [2026-12-12_semantic-alignment](../../../experiments/2026-12-12_semantic-alignment/README.md) | 样本级语义对齐只读探针（2026-12-12） | — | [语义对齐][] |
| 2026-12-12 | [C236](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md) | C236 强教师 bank key × 内容 token 读出：100 步仍在地板 | 裁决：否定“只要 key 足够强、query 换成内容 token 注意力读出，100… | [语义对齐][]、[记忆/矩][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-12 | [C231](../../../experiments/2026-12-12_c231-image-pred-multicaption-semantics/README.md) | C231 图像 ridge 的跨措辞语义：同图任一 caption 显著高于机械 null，但全库实例检索仍弱 | 裁决：支持“线性可提取的图像内容含有跨措辞语义成分”，否定“20–25% 首句 top1 完全只是… | [数据/评测][] |
| 2026-12-12 | [C228](../../../experiments/2026-12-12_c228-native-teacher-mask-audit/README.md) | C228 原生 SigLIP 文本 mask 审计：强教师揭示图像→文本可读性被低估 | 裁决：C224 使用的 teacher_text 是传入 pad-valid attention… | [数据/评测][] |
| 2026-12-12 | [C224](../../../experiments/2026-12-12_c224-reader-source-information/README.md) | C224 source/query/reader 可读性与源跟随：跨模态信号弱，reader 并非忽略… | 裁决：同模态信息高度可读，跨模态配对信息弱 | [Decoder 源消费][] |
| 2026-12-12 | [C214](../../../experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | C214 从零恢复默认反塌缩包：部分幅度改善，秩与身份未恢复 | 状态：训练/事件/cfg/探针完成 | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-12 | [C211](../../../experiments/2026-12-12_c211-core-semantic-gain/README.md) | C211 shared core 语义增益只读审计：静态 core、final LN 与线性读出都不是主因 | 裁决：H2（后置 LayerNorm 压缩）与 C1（线性读出失效）被否定 | [Encoder/主干][]、[数据/评测][] |
| 2026-12-12 | [C210](../../../experiments/2026-12-12_c210-z-width512-warmstart/README.md) | C210 Z 宽度 256→512：热启动单变量探针 | 状态：训练、固定探针、事件与报告归档已完成 | [Encoder/主干][] |
| 2026-12-12 | [C207](../../../experiments/2026-12-12_c207-eval-group-leakage/README.md) | C207 固定评测重复、多 caption 与词义可解码性审计 | 裁决：主 512 holdout 未受同图跨切分重复污染 | [数据/评测][] |
| 2026-12-12 | [C206](../../../experiments/2026-12-12_c206-head-core-identity-compression/README.md) | C206 内容 Z 的 head/core 压缩定位：学习的 head 残差不是主因 | 裁决：否定“学习的 text head 残差或 image head 病态是主要压缩源” | [Encoder/主干][] |
| 2026-12-12 | [C205](../../../experiments/2026-12-12_c205-pooled-crossattn-readout/README.md) | C205 pooled → 样本条件 cross-attention 只读读出实验 | 裁决：否定 | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-12 | [C204](../../../experiments/2026-12-12_c204-token-information-ceiling/README.md) | C204 非线性与 token 级信息上限探针 | 裁决：存在少量可非线性解码的跨模态配对信息，但稀薄 | — |
| 2026-12-12 | [C201](../../../experiments/2026-12-12_c201-information-ceiling-probe/README.md) | C201 内容 Z 的非线性可解码性、外部复核与硬负例对照 | 裁决：否定“final 内容 Z 已具备可用的直接跨模态实例对齐” | — |
| 2026-12-12 | [C199](../../../experiments/2026-12-12_c199-token-readout/README.md) | C199 冻结 token 上的可训练读出（§2.2.39） | 裁决：不扩步、不扫 pooling 结构/权重/队列，不转默认 | — |
| 2026-12-11 | [2026-12-11_p0-frozen-baseline](../../../experiments/2026-12-11_p0-frozen-baseline/README.md) | P0 冻结 SigLIP 双塔检索基线（2026-12-11） | 结论：同预算下，冻结教师的 32 候选检索上限约为 native 的 6–8/32 | — |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [反塌缩/几何][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-10 | [C189](../../../experiments/2026-12-10_c189-text-layer-oracle/README.md) | C189：文本答案信息的逐层恢复 oracle | — | [Encoder/主干][] |
| 2026-12-10 | [C184](../../../experiments/2026-12-10_c184-target-logit-readout/README.md) | C184：目标 logit 分解与 decoder 逐层 readout | — | [Decoder 源消费][] |
| 2026-12-10 | [C182](../../../experiments/2026-12-10_c182-window-protocol-audit/README.md) | C182：C176–C180 窗口探针的生产口径核对 | — | [数据/评测][] |
| 2026-12-10 | [C181](../../../experiments/2026-12-10_c181-decoder-use/README.md) | C181：reader 增量使用、源身份选择性与 decoder 文本 Z 对照 | — | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-10 | [C143](../../../experiments/2026-12-10_c143-attention-position/README.md) | C143：重排/平均目标位置的 attention 输出——候选 CE 反事实 | — | [损失目标][] |
| 2026-12-10 | [C141](../../../experiments/2026-12-10_c141-reader-source-identity/README.md) | C141：reader pooled 消息的源身份与 query×source 交互——只读探针 | — | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-09 | [C138](../../../experiments/2026-12-09_c138-teacher-ce/README.md) | C138：教师语义相似度能否解释学生 CE 候选排序 | — | [损失目标][] |
| 2026-12-09 | [C115](../../../experiments/2026-12-09_c115-source-identity/README.md) | C115：固定集 CE 下降中的源身份与参数路径分解 | — | [Decoder 源消费][] |
| 2026-12-09 | [C104](../../../experiments/2026-12-09_c104-multicaption/README.md) | C104：Flickr30k 同图多 caption 检索审计 | — | [数据/评测][] |
| 2026-12-09 | [C101](../../../experiments/2026-12-09_c101-data-pairing/README.md) | C101：训练图文配对与原生 SigLIP 读出审计 | — | [数据/评测][] |
| 2026-12-08 | [C90](../../../experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对… | [训练/优化][]、[区域 Grounding][] |
| 2026-12-08 | [C89](../../../experiments/2026-12-08_c89-c87-context-invariance-synonym/README.md) | C89 全 other-span 上下文不变性与同义/异述控制：非劣未通过，新窗口身份效应未复现 | 结论：两 arm 均未通过预注册的“上下文非劣 + mask 后身份保持”标准 | — |
| 2026-12-08 | [C84](../../../experiments/2026-12-08_c84-balanced-region/README.md) | C84 平衡跨图区域—短语评价与第二窗口：学生出现有限 exact 排序信号，尚非稳定身份对应 | 结论：主同层 phrase 置换对照下，学生 exact 合并 top1/MRR 差值为… | [区域 Grounding][] |
| 2026-12-08 | [C82](../../../experiments/2026-12-08_c82-cross-image-region/README.md) | C82 跨图区域—短语链级检索：学生无身份优势，native 仅有有限弱信号 | 裁决：不实现区域—短语训练目标 | [区域 Grounding][] |
| 2026-12-08 | [C74](../../../experiments/2026-12-08_c74-native-layer-readout/README.md) | C74 学生逐层→强 native 教师线性读出：可拟合但泛化弱，经 head/core 后配对排序衰减 | 裁决：不据此再做普通 pooled 教师方向蒸馏或扫 ridge | [Encoder/主干][] |
| 2026-12-08 | [C57](../../../experiments/2026-12-08_c57b-online-only/README.md) | C57b online-only 文本塔 no-mask：线性可读性仍在，直接配对与 source 方向未改善 | 裁决：不转默认、不扫 mask 变体/权重/λ/长度、不延长，本轮不再新增组合臂 | [Decoder 源消费][] |
| 2026-12-08 | [C57](../../../experiments/2026-12-08_c57-native-text-nomask/README.md) | C57a 原生文本塔师生同变：直接配对仍弱，ridge 改善不能单独归因于学生 mask | 裁决：C57a 不转默认、不扫 mask 变体/权重/长度、不延长 | — |
| 2026-12-08 | [C55](../../../experiments/2026-12-08_c55-native-text-readout/README.md) | C55 原生 SigLIP 文本读出协议：32/32 可复现，但依赖固定长度、无 mask 的末位路径 | 结论：此前“32/32 原生参照”不是虚构，但也不是 pad/位置无关的句向量结果 | [数据/评测][] |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[记忆/矩][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-08 | [C48](../../../experiments/2026-12-08_c48-relation-readout-perf/README.md) | C48 教师关系分布读出预检与单卡性能诊断：关系 KL 未显示泛化收益，compile 路径失败 | 裁决：不实现历史教师队列关系 KL，不跑 100 步训练，不扫温度/队列长度 | [训练/优化][] |
| 2026-12-07 | [C46](../../../experiments/2026-12-07_c46-native-token/README.md) | C46 逐 token 原生 hidden 蒸馏：训练方向拟合下降，held-out 可读性与配对均未改善 | 裁决：不转默认、不扫权重/层/λ、不延长、不扩大 B | [损失目标][] |
| 2026-12-07 | [C45](../../../experiments/2026-12-07_c45-ce-calibration/README.md) | C45 CE 校准、直接文本可读性与逐 token ridge：未发现被难度偏置掩盖的强配对 | 裁决：不把弱 CE 间隔归因于 caption 难度加性偏置，不据此新增校准损失或继续… | — |
| 2026-12-07 | [C42](../../../experiments/2026-12-07_c42-native-pool/README.md) | C42 原生 pooler 逐对余弦保持：教师方向可拟合，但未恢复配对/检索 | 裁决：不转默认、不扫权重/eps、不延长、不扩大 B | [Encoder/主干][] |
| 2026-12-07 | [C34](../../../experiments/2026-12-07_c34-native-ridge/README.md) | C34 JEPA pooled Z→原生 SigLIP 教师 ridge：高读出余弦，不恢复配对 | 裁决：不进入 pooled ridge/蒸馏扫参 | [损失目标][]、[Encoder/主干][] |
| 2026-12-07 | [C27](../../../experiments/2026-12-07_c27-allmask-cf/README.md) | C27 全 mask query + other-source CE margin：single-other… | 裁决：不转默认、不扫权重/margin、不延长、不扩大 B | [Decoder 源消费][]、[损失目标][] |
| 2026-12-07 | [C25](../../../experiments/2026-12-07_c25-zero-util/README.md) | C25 zero-attention source utility：候选 CE 间隔小正… | 裁决：不转默认、不扫权重/margin、不延长 | [Decoder 源消费][] |
| 2026-12-07 | [C24](../../../experiments/2026-12-07_c24-token-set/README.md) | C24 token-set 检索：高秩 Z 上未发现 pooled 均值掩盖的稳定局部对应 | 裁决：不实现 Chamfer/top-k 训练损失，不扫 k/温度/中心方式，不扩大 B | [Encoder/主干][] |
| 2026-12-06 | [2026-12-06_teacher-predictability](../../../experiments/2026-12-06_teacher-predictability/README.md) | Student pooled Z → SigLIP 教师：线性可预测性与配对排序探针 | — | [Encoder/主干][] |
| 2026-12-06 | [2026-12-06_centered-cross-pred](../../../experiments/2026-12-06_centered-cross-pred/README.md) | 序列内中心化 cross-prediction：双 seed 短训与预训练检索参照 | — | [归一化/尺度][]、[损失目标][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [反塌缩/几何][]、[损失目标][]、[Decoder 输出][] |

## 区域—短语 Grounding 与区域源选择性（region-grounding，34 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C744](../../../experiments/2026-12-19_c744-z-transform-amplitude-simplified/README.md) | C744 C740 简化指令集对照（5 训练指令：identity + 4 亮度幅度） | 裁决：`base_gates_fail`（G5/G6/G7 PASS；G6 方向共享 `.931`/`.835` 修复；PSCO G1/G2 PASS；Flow G1 端点 `.9817×` 与 G2 cond Δ `.00091` FAIL；region member `.9276`、中心等变 `2.39e-7`） | [动力学/Flow][] |
| 2026-12-19 | [C740](../../../experiments/2026-12-19_c740-z-transform-amplitude-calibration/README.md) | C740 相对区域头幅度校准与方向学习（8 指令含幅度对） | 裁决：`base_gates_fail`（幅度序 G5 PASS、方向语义 G7 PASS；Flow 条件使用 G2 FAIL、同向方向共享 G6 FAIL；alpha 校准比 `4.58`/`2.41` vs 目标 `2.70`/`2.26`） | [动力学/Flow][] |
| 2026-12-19 | [C709](../../../experiments/2026-12-19_c709-z-transform-v2/README.md) | C709 P1/P2 条件 PSCO/Flow v2 原型（区域 member/width/interval + 条件交换） | 裁决：`partial_pass:psco,flow`；区域指标健康但 both 臂 Flow 端点 G1 FAIL；不转默认 | [动力学/Flow][] |
| 2026-12-15 | [2026-12-15_sam-region-p0](../../../experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-15 | [C521](../../../experiments/2026-12-15_c521-region-erasure-gate/README.md) | C521：区域擦除式归因判据的只读闸门 | 状态：GATE_INVALID_READOUT（两条读数都测不了这个判据；见 §4） | [Decoder 源消费][] |
| 2026-12-15 | [C498](../../../experiments/2026-12-15_c498-region-text-leakage-audit/README.md) | C498：C446/C452 答案词复制审计——直接泄漏仅 6/68，不能解释区域阴性 | 结论：可直接复制的目标答案 token 只出现在 6/68 个角色（6 对、5 张图），不是普遍现象 | [数据/评测][] |
| 2026-12-15 | [C452](../../../experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C450](../../../experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计 | [Decoder 输出][]、[数据/评测][] |
| 2026-12-15 | [C446](../../../experiments/2026-12-15_c446-region-source-necessity/README.md) | C446：C192 区域源必要预检——教师 crop 可解，学生未显示稳定区域特异性 | 状态：只读完成 | [Decoder 源消费][] |
| 2026-12-14 | [2026-12-14_cone-text-frame-100](../../../experiments/2026-12-14_cone-text-frame-100/README.md) | 语义锥（文本帧）100 步：把「文本对应 Z 的一个区域」写成 hinge | 状态：2026-12-15 02:25 专用中心修复版 cone_fixedmean_s100… | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练） | [读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无… | 裁决：不转默认、不延长、不扫权重/margin/K/步数 | [语义对齐][]、[损失目标][]、[读出/探针][] |
| 2026-12-10 | [C187](../../../experiments/2026-12-10_c187-query-region-g0c/README.md) | C187 G0c：query×region 2×2 交互与上下文增益审计 | — | [数据/评测][] |
| 2026-12-10 | [C185](../../../experiments/2026-12-10_c185-region-utility-g0b/README.md) | C185 G0b：区域 CE 效用的噪声、query 条件性与 train-only 可学习性 | — | — |
| 2026-12-10 | [C175](../../../experiments/2026-12-10_c175-query-region-g0-v2/README.md) | C175 G0：query→同图区域选择与 score–CE 耦合门禁 | — | [动力学/Flow][] |
| 2026-12-10 | [C170](../../../experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | 裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的… | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-10 | [C166](../../../experiments/2026-12-10_c166-native-student-region-info/README.md) | C166：native SigLIP 区域特征与学生区域 Z 的信息通路分诊 | — | — |
| 2026-12-10 | [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-10 | [C157](../../../experiments/2026-12-10_c157-phrase-masked-box-oracle/README.md) | C157：phrase-only-mask 的 phrase–box oracle | — | — |
| 2026-12-10 | [C156](../../../experiments/2026-12-10_c156-phrase-crop-oracle/README.md) | C156：phrase 原图 crop 正对照 | 裁决：GT crop 相对同尺寸随机 crop / 错框 crop 没有跨窗口一致的特异 CE… | — |
| 2026-12-10 | [C154](../../../experiments/2026-12-10_c154-phrase-box-oracle/README.md) | C154：phrase–box source intervention oracle | — | [Decoder 源消费][] |
| 2026-12-08 | [C92](../../../experiments/2026-12-08_c92-region-target-jepa/README.md) | C92：occurrence/chain 区域目标 JEPA 百步验收 | — | [损失目标][] |
| 2026-12-08 | [C90](../../../experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对… | [读出/探针][]、[训练/优化][] |
| 2026-12-08 | [C88](../../../experiments/2026-12-08_c88-seed43-region/README.md) | C88：独立 seed43 复现 C66-LIF 的小池 AB region 信号——主层通过，全… | 结论：预注册 AB 主层在 seed43 单 run 达到有限复现门槛：合并 top1/MRR… | — |
| 2026-12-08 | [C86](../../../experiments/2026-12-08_c86-c85-balanced-region-rep/README.md) | C86 第二变体、第三窗口与 target/other 联合平衡：小候选池中出现有限复现 | — | — |
| 2026-12-08 | [C84](../../../experiments/2026-12-08_c84-balanced-region/README.md) | C84 平衡跨图区域—短语评价与第二窗口：学生出现有限 exact 排序信号，尚非稳定身份对应 | 结论：主同层 phrase 置换对照下，学生 exact 合并 top1/MRR 差值为… | [读出/探针][] |
| 2026-12-08 | [C82](../../../experiments/2026-12-08_c82-cross-image-region/README.md) | C82 跨图区域—短语链级检索：学生无身份优势，native 仅有有限弱信号 | 裁决：不实现区域—短语训练目标 | [读出/探针][] |
| 2026-12-08 | [C65](../../../experiments/2026-12-08_c65-region-matched-pairs/README.md) | C65 A/B 协变量匹配：类型、长度、句首位置与框面积只能部分解释文本弱效应 | 裁决：不实现新训练目标，不启动独立 seed 训练，不扩大 B，不继续扫描匹配卡钳/权重 | — |
| 2026-12-08 | [C62](../../../experiments/2026-12-08_c62-multibox-subgroups/README.md) | C62 多框富集、1/2/4 框与 phrase 分层：仍无正向选择性，CE 指标对图像干预不敏感 | 裁决：不启动独立 seed 长训练，不转默认，不扫框数/权重，不实现 mask 一致性损失 | — |
| 2026-12-08 | [C61](../../../experiments/2026-12-08_c61-cross-mask/README.md) | C61 高秩 checkpoint 的 phrase×box 双交叉与文本 span 遮挡：未发现稳定选择性 | 裁决：未复现稳定的 phrase 选择性，不进入“框内/文本 span mask 一致性”训练 | [训练/优化][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | 结论： | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-mask/README.md) | C60 框内随机 mask 干预：局部排名变化不具备 phrase 选择性 | 裁决：不提出“框内 mask→原 phrase”的端到端训练目标，不进入数学/Lean 实现门禁 | — |
| 2026-12-08 | [C59](../../../experiments/2026-12-08_c59-region-phrase/README.md) | C59 区域—短语细粒度对齐第一阶段：数据可行，学生线性对应未通过 | 裁决：暂不实现区域—短语辅助损失，不进入多正例端到端训练，不扩大 B | [语义对齐][]、[数据/评测][] |
| 2026-12-06 | [2026-12-06_teacher-grounding-health](../../../experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — | [损失目标][]、[数据/评测][] |

## 训练、优化器、调度与恢复（training-optimizer，113 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Decoder 源消费][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-15 | [2026-12-15_mean-gradient-projection](../../../experiments/2026-12-15_mean-gradient-projection/README.md) | 损失项 / 梯度的均值方向投影：插桩与首轮 smoke | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-15 | [2026-12-15_gauge-buffer-p0](../../../experiments/2026-12-15_gauge-buffer-p0/README.md) | P0：ckpt 级规范缓冲与帧修正读数（只读，零训练） | 状态：完成 | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v20](../../../experiments/2026-12-15_dynamics-gauge-toy-v20/README.md) | 动力学定帧 v20：树深、数据预算与噪声（DEV §2.2.141 / G2 扩展） | — | [Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-module](../../../experiments/2026-12-15_dynamics-gauge-module/README.md) | G1：ActionConditionedTransition 参考实现与冒烟（DEV §2.2.123） | — | [Gauge/故障][] |
| 2026-12-15 | [C534](../../../experiments/2026-12-15_c534-snc-loss-smoke/README.md) | C534：SNC 损失实现与 CPU 冒烟（opt-in，默认关闭） | 状态：实现完成、冒烟通过、未训练 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-15 | [C515](../../../experiments/2026-12-15_c515-synthetic-trainpy-preflight/README.md) | C515：生产 train.py 合成数据 2 步预检（CPU 不可行，待 GPU） | 状态：COMPLETED_PASS_GPU（2026-12-15 14:52，修正两处启动器缺陷后） | [数据/评测][] |
| 2026-12-15 | [C511](../../../experiments/2026-12-15_c511-synthetic-source-ce-preflight/README.md) | C511 / S27：合成 K 因子 query 前提核验与 Lean 下界（无训练） | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-15 | [C509](../../../experiments/2026-12-15_c509-synthetic-minimal-ce-preflight/README.md) | C509：合成最小 JEPA/recon/I→T CE 的两步接线预检 | 状态：修正版两步预检 PREFLIGHT_PASS（p0h CPU） | [损失目标][]、[数据/评测][] |
| 2026-12-15 | [C488](../../../experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | C488：C464 同配方恢复 run——官方 eval512 几何弱迁移通过，reader/decoder… | — | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-15 | [C464](../../../experiments/2026-12-15_c464-sched1200-holdout-confirm/README.md) | C464：sched1200 最强 direct-Z 的 holdout216 独立行确认 | 状态：有效 1200 步完成（EXIT=0） | — |
| 2026-12-15 | [C429](../../../experiments/2026-12-15_c429-text-layer-readout-audit/README.md) | C429 文本/图像分层 ridge 审计：初版缓存混用，p0h 结论已更正 | 状态：初版 raw/layer_ridge.json 的 p0h 解释作废 | [读出/探针][]、[数据/评测][] |
| 2026-12-14 | [2026-12-14_safe-exit-nma1a800](../../../experiments/2026-12-14_safe-exit-nma1a800/README.md) | A800（nma1a800）安全退出归档 — 2026-12-14 | — | [数据/评测][] |
| 2026-12-14 | [C389](../../../experiments/2026-12-14_c389-geometry-pool17-paired400/README.md) | C389 geometry-only vs pool17：保存 ckpt 的 400… | 状态：已预注册并完成启动前准备 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C388](../../../experiments/2026-12-14_c388-bilateral-concept-anchor/README.md) | C388 双侧词锚假设：训练前发现 text_weight 是无效梯度开关，未开跑 | 状态：BLOCKED_BEFORE_TRAINING / 无 GPU 占用、无新… | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C385](../../../experiments/2026-12-14_c385-discriminative-target-z-oracle/README.md) | C385 内容/稀有词目标能否提高 top-down 特异性：梯度共享下降，donor gap 仍近零 | 状态：完成 | [Decoder 源消费][] |
| 2026-12-14 | [C383](../../../experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | C383 source-Z 优化 oracle：能降低 CE，但不形成稳定身份间隔（p0h，8 行） | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C381](../../../experiments/2026-12-14_c381-pooled-dose-response/README.md) | C381 pooled 文本锚 CE 的步数剂量响应（预注册，已完成） | 状态：已完成（G1/G2/G5 过；G3 的 maxshare 子门失败，但集中类是语义正确的… | [Encoder/主干][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | C377 稠密几何骨架 + 任务项对 Z 阻断梯度（已完成，准确率门未过） | 状态：主臂与去蒸馏副臂均完成 | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [反塌缩/几何][]、[损失目标][]、[读出/探针][] |
| 2026-12-14 | [C373](../../../experiments/2026-12-14_c373-recon-projector-only/README.md) | C373 重建 + 全解码器冻结 + 只训投影：冻结解码器后梯度也消失（已跑，阴性） | 状态：已跑（westb4090，exit 0） | [损失目标][] |
| 2026-12-14 | [C372](../../../experiments/2026-12-14_c372-recon-image-side/README.md) | C372 稠密像素重建 + 硬锚：梯度变强但被 image_decoder 吸收（已跑） | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C371](../../../experiments/2026-12-14_c371-projector-only-hard-anchor/README.md) | C371 只训图像投影 + 硬锚：读出任务几乎不给图像侧梯度（已跑） | 状态：已跑（westb4090，exit 0） | [读出/探针][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-westc-env-smoke/README.md) | C364 — westc4090 新实例环境验证 + 0.3b 短程冒烟 | — | [数据/评测][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-14 | [C359](../../../experiments/2026-12-14_c359-weight-matched/README.md) | C359（slug c359-weight-matched）权重份额复跑：把 shared_concept… | 裁决（按 §3 判据矩阵）："G1 过且 PR/d ≥0.75× 或 s1 ≤.20" ⇒… | — |
| 2026-12-14 | [C359](../../../experiments/2026-12-14_c359-frozen-35word-800/README.md) | C359 35 词 @800 步：词表放大的短板是步数，val .240/+17.2pp 过门（已跑） | 状态：已跑（westb4090，exit 0） | — |
| 2026-12-14 | [C355](../../../experiments/2026-12-14_c355-frozen-distill-400-seed7/README.md) | C355 步数/种子稳健性：400 步 seed42 过门，300 步 seed7 只到 +8.3pp（已跑） | 状态：两臂已跑（nma1a800，exit 0） | [损失目标][] |
| 2026-12-14 | [C344](../../../experiments/2026-12-14_c344-source-word-readout/README.md) | C344 源词读出加性 logits 路径：已实现、默认关闭、CPU 冒烟通过，预检待主机 | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-13 | [2026-12-13_train-step-profile](../../../experiments/2026-12-13_train-step-profile/README.md) | p0h B=1 训练步性能剖面：diagnostics 约 +13.7%，CPU/launch bound | 裁决：B=1 fwd+bwd 中位 688 ms（无 diagnostics）/ 782… | — |
| 2026-12-13 | [C311](../../../experiments/2026-12-13_c311-westb4090-env-smoke/README.md) | C311 — westb4090 新实例环境验证 + BF16 + 0.3b 短程冒烟 | — | [数据/评测][] |
| 2026-12-13 | [C309](../../../experiments/2026-12-13_c309-scrg-gate0/README.md) | C309 SCRG Gate 0：秩覆盖通过，线性残差与梯度预算未通过 | — | [读出/探针][] |
| 2026-12-13 | [C307](../../../experiments/2026-12-13_c307-ssm-readout-sweep/README.md) | C307：SSM 读出 α / Dγ 初始化 / 读出 LR 六臂窄扫参 | 裁决：六臂均未通过 direct retrieval / source 配对迁移验收，不转默认… | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C298](../../../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象… | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效 | [语义对齐][]、[Decoder 源消费][]、[损失目标][] |
| 2026-12-13 | [C295](../../../experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) | C295 合成单因子 donor margin：after 评价缓存失效，结论由 C298… | 状态：原 after source 结果作废 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-13 | [C292](../../../experiments/2026-12-13_c292-replay-priority-ab/README.md) | C292 优先级回放 A/B：无放回 priority 无显著优势，有放回 high-frequency… | 裁决：预注册的无放回 high 对 random 没有显著 val/alignment 优势 | — |
| 2026-12-13 | [C285](../../../experiments/2026-12-13_c285-failure-layer-token-reader-adam/README.md) | C285：失败层的三项只读定位——token 保持、reader 源消息、Adam 更新 | 结论：失败不是“final 文本 Z 完全没有 token 信息”，也不是“bank 梯度主导实际… | [Decoder 源消费][] |
| 2026-12-13 | [C283](../../../experiments/2026-12-13_c283-sadl-common-gradient-p0h/README.md) | C283：p0h 共同方向梯度与 head 投影核空间只读审计 | — | [数据/评测][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-ssm-readout/README.md) | C282：逐层梯度诊断与 SSM C/D/RMS 读出头 | 结论：至少在该 checkpoint/样本/损失上，早期与深层均有非零梯度，不支持把“早期有特征… | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C281](../../../experiments/2026-12-13_c281-learnability-prediction-counterfactual/README.md) | C281 可纠正性与预测级反事实：梯度残差预测局部优化响应，不预测语义/source 价值 | 裁决：C278 的去共模残差梯度稳定预测同一配对随后 3 次局部更新的损失下降（ρ=.64/.77… | [Decoder 源消费][] |
| 2026-12-13 | [C278](../../../experiments/2026-12-13_c278-pair-gradient-influence/README.md) | C278 配对梯度影响：去共模排序复现梯度大小，对齐排序受长度驱动 | 裁决：不支持“按去共模梯度大小记忆错题”的强版本 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C277](../../../experiments/2026-12-13_c277-valid-instance-subspace-gradient/README.md) | C277：valid 实例高秩方向的梯度、参数组尺度与裁剪归因 | 裁决：证据不足以上调任何损失、改默认 mask/结构或直接实施分组裁剪 | [归一化/尺度][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[损失目标][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C271](../../../experiments/2026-12-13_c271-valid-embed-memory-bridge-budget/README.md) | C271 valid 小记忆 early-embed 桥预算：i2t 几乎无增益，不实现 FIFO ridge | 裁决：不满足在线桥预注册门禁 | [记忆/矩][]、[读出/探针][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [记忆/矩][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C244](../../../experiments/2026-12-13_c244-frozen-readout/README.md) | C244 冻结教师键读出：起点 56/103，100 步后降到 20/103——400 配对预算过拟合 | 裁决：冻结读出把 key 对齐起点从 C243 的 c≈0.1 提到… | [读出/探针][] |
| 2026-12-13 | [C241](../../../experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md) | C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致 | 裁决：在 p0h 起点、40 条真实样本构成的临时 FIFO、8 个测量样本上… | [语义对齐][]、[Encoder/主干][] |
| 2026-12-13 | [C200](../../../experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | 结论（收窄）：P0 bank 读出在 1600 次配对采样处达到 holdout… | [记忆/矩][]、[数据/评测][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-12 | [C221](../../../experiments/2026-12-12_c221-image-mse-gradient-dose/README.md) | C221 图像 MSE 梯度剂量与路径尺度：不是单纯像素平均，也不是 core 单点截断 | 裁决：原始梯度不均衡存在，且沿 decoder backbone/reader/core 持续缩小 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-12 | [C219](../../../experiments/2026-12-12_c219-core-gradient-drift-d1b/README.md) | C219 / D1：shared-core 梯度与历史参数漂移小规模定位 | — | [Encoder/主干][] |
| 2026-12-12 | [C218](../../../experiments/2026-12-12_c218-scratch-no-z-lr-drop/README.md) | C218 从零保持 shared lr：未改善反塌缩，语义证据不一致 | 裁决：健康成功条件未达到 | [反塌缩/几何][] |
| 2026-12-12 | [C213](../../../experiments/2026-12-12_c213-z-width-from-scratch-equal-budget/README.md) | C213 从零初始化、等预算的 Z 宽度对照（256 vs 512） | 状态：s100 与追加的 s300 均完成 | [Encoder/主干][] |
| 2026-12-10 | [C188](../../../experiments/2026-12-10_c188-vision-reuse-perf/README.md) | C188：B=1 视觉位置插值缓存与干净 ViT 前向共享性能核查 | — | — |
| 2026-12-10 | [C183](../../../experiments/2026-12-10_c183-strict-g1/README.md) | C183：严格 B=1、grad_accum=1 的 100 步训练验证 | — | — |
| 2026-12-10 | [C180](../../../experiments/2026-12-10_c180-joint-window/README.md) | C180：全窗口联合最终谱目标的共享参数梯度 | — | [反塌缩/几何][] |
| 2026-12-10 | [C177](../../../experiments/2026-12-10_c177-param-window/README.md) | C177：前缀/最终窗口谱损失的编码器参数梯度 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-10 | [C176](../../../experiments/2026-12-10_c176-prefix-window/README.md) | C176：B=1/g=4 的前缀窗口与最终窗口谱梯度差异 | — | [反塌缩/几何][] |
| 2026-12-10 | [C172](../../../experiments/2026-12-10_c172-skip-between/README.md) | C172：跳过非诊断 Cb 计算的性能审计（实施后撤回） | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-10 | [C162](../../../experiments/2026-12-10_c162-adam-update/README.md) | C162：PR/CE 的 Adam 预处理更新反事实 | — | [反塌缩/几何][] |
| 2026-12-10 | [C160](../../../experiments/2026-12-10_c160-gradient-conflict/README.md) | C160：PR 与文本/跨模态 CE 的同批梯度几何 | — | [反塌缩/几何][] |
| 2026-12-10 | [C158](../../../experiments/2026-12-10_c158-optimizer-dose-control/README.md) | C158：PR / CE / zero-decay 等步数优化器对照 | — | [反塌缩/几何][] |
| 2026-12-10 | [C153](../../../experiments/2026-12-10_c153-gradient-row-space/README.md) | C153：谱梯度的当前残差行空间可达性 | — | [反塌缩/几何][] |
| 2026-12-10 | [C147](../../../experiments/2026-12-10_c147-step-profile/README.md) | C147：GC=0 单 microbatch 前反向 profile 与诊断成本拆分 | — | — |
| 2026-12-09 | [C99](../../../experiments/2026-12-09_c99-logit-direction/README.md) | C99：CE 差梯度是否沿正确目标 logit 方向 | — | — |
| 2026-12-09 | [C98](../../../experiments/2026-12-09_c98-accumulated-gradient/README.md) | C98：B=1/g=4 累积后的源交换梯度 | — | — |
| 2026-12-09 | [C97](../../../experiments/2026-12-09_c97-source-gradient/README.md) | C97：own/other/zero 源交换的 CE 梯度敏感性 | — | [Decoder 源消费][] |
| 2026-12-09 | [C95](../../../experiments/2026-12-09_c95-direction-grad16/README.md) | C95：16 个 B=1 微批的 I2T/T2I 梯度方向与分量审计 | — | [数据/评测][] |
| 2026-12-09 | [C137](../../../experiments/2026-12-09_c137-grad-checkpoint-perf/README.md) | C137：0.3B/B=1/g=4 梯度检查点开销与 eigh 批量/后端基准 | — | — |
| 2026-12-09 | [C135](../../../experiments/2026-12-09_c135-sequence-within-v/README.md) | C135：序列内 W/V 谱口径与 within-PR 梯度预检 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C133](../../../experiments/2026-12-09_c133-token-source/README.md) | C133：逐 token 跨模态源敏感性的位置分层与 fp32 精度审计 | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-09 | [C131](../../../experiments/2026-12-09_c131-scalar-log-batch/README.md) | C131：训练标量日志批量取回与单卡开销剖析 | — | — |
| 2026-12-09 | [C125](../../../experiments/2026-12-09_c125-zero-old-m/README.md) | C125：零旧动量反事实的构造性同向与停止裁决 | — | — |
| 2026-12-09 | [C123](../../../experiments/2026-12-09_c123-adam-component/README.md) | C123：reader 的 Adam 方向逐损失线性分解 | — | [Decoder 源消费][]、[损失目标][] |
| 2026-12-09 | [C122](../../../experiments/2026-12-09_c122-cross-step-adam/README.md) | C122：同谱系跨 step 的 Adam 方向持续性审计 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[归一化/尺度][]、[损失目标][]、[数据/评测][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [Encoder/主干][]、[多模态接入][]、[数据/评测][] |
| 2026-12-09 | [C117](../../../experiments/2026-12-09_c117-decoder-grad-block/README.md) | C117：跨模态文本 CE 的 decoder 参数梯度阻断 | — | [Decoder 源消费][] |
| 2026-12-09 | [C113](../../../experiments/2026-12-09_c113-checkpoint-step-audit/README.md) | C113：同 run 不同 step checkpoint 审计与“负系数同向化”边界 | — | [数据/评测][] |
| 2026-12-09 | [C110](../../../experiments/2026-12-09_c110-train-loss-path-stability/README.md) | C110：train 窗口损失路径稳定性 | — | [损失目标][] |
| 2026-12-09 | [C108](../../../experiments/2026-12-09_c108-optimizer-update-windows/README.md) | C108：同 step 多窗口实际 Adam 更新复核 | — | — |
| 2026-12-09 | [C107](../../../experiments/2026-12-09_c107-moment-reset/README.md) | C107：Adam 历史动量冲突定位与一次性清零反事实 | — | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-09 | [C106](../../../experiments/2026-12-09_c106-optimizer-update/README.md) | C106：实际 Adam 更新与 8-bit/fp32 反事实预检 | — | — |
| 2026-12-08 | [2026-12-08_p0-direction-conflict](../../../experiments/2026-12-08_p0-direction-conflict/README.md) | P0 跨模态方向梯度审计（LIF 复验 + mask 补充）：共享 core 无稳定方向冲突 | 裁决：两臂均为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C90](../../../experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对… | [读出/探针][]、[区域 Grounding][] |
| 2026-12-08 | [C87](../../../experiments/2026-12-08_c87-checkpoint-perf/README.md) | C87：0.3B / B=1/g=1 关闭梯度检查点的 20 步性能预检 | — | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[损失目标][]、[Decoder 输出][]、[数据/评测][] |
| 2026-12-08 | [C72](../../../experiments/2026-12-08_c72-direction-grad/README.md) | C72 B=1 双向跨模态梯度审计：共享 core 未见强抵消或 >10× 失衡 | 裁决：按探针预注册工程规则，结果为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C69](../../../experiments/2026-12-08_c69-decoder-fp32/README.md) | C69 文本 decoder bf16→fp32 精度审计：小候选排序对微小 CE 差高度敏感 | 裁决：后续不得把 32 候选 top1 的 1–2 个样本变化或平均排名的几名差异当作稳定机制效应 | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-08 | [C68](../../../experiments/2026-12-08_c68-reader-q-skip/README.md) | C68 Reader q 残差反事实：移除 q 捷径损害 CE，配对方向跨 checkpoint 不稳定 | 裁决：不实施 q=0、不训练 q 门控、不扫描 g | [Decoder 源消费][] |
| 2026-12-08 | [C67](../../../experiments/2026-12-08_c67-lr1-textfront/README.md) | C67 解冻文本 frontend + new 组 lr=1：几何有限改善，配对与稳定性未通过 | 裁决：不转默认、不扫 lr、不继续拆组延长 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-08 | [C61](../../../experiments/2026-12-08_c61-cross-mask/README.md) | C61 高秩 checkpoint 的 phrase×box 双交叉与文本 span 遮挡：未发现稳定选择性 | 裁决：未复现稳定的 phrase 选择性，不进入“框内/文本 span mask 一致性”训练 | [区域 Grounding][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | 结论： | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-08 | [C56](../../../experiments/2026-12-08_c56-native-last-teacher/README.md) | C56 no-mask 固定末位文本教师：训练方向可拟合，held-out 配对仍未恢复 | 裁决：不转默认、不扫权重/λ/读出位置、不延长、不扩大 B | — |
| 2026-12-08 | [C51](../../../experiments/2026-12-08_c51-dense-ce/README.md) | C51 高秩全 mask + dense cross-CE：训练稳定，但候选配对与一般源效用均未改善 | 裁决：不转默认、不扫权重/目标子集/层、不延长、不扩大 B | [损失目标][] |
| 2026-12-08 | [C48](../../../experiments/2026-12-08_c48-relation-readout-perf/README.md) | C48 教师关系分布读出预检与单卡性能诊断：关系 KL 未显示泛化收益，compile 路径失败 | 裁决：不实现历史教师队列关系 KL，不跑 100 步训练，不扫温度/队列长度 | [读出/探针][] |
| 2026-12-07 | [2026-12-07_pac-off-ablation](../../../experiments/2026-12-07_pac-off-ablation/README.md) | PAC 包关闭：损失权重与优化器调度同时改变，配对/秩仍未恢复 | — | [损失目标][] |
| 2026-12-07 | [2026-12-07_dual-siglip-frontend](../../../experiments/2026-12-07_dual-siglip-frontend/README.md) | 双侧冻结 SigLIP 前端：训练拟合改善，但配对与有效秩仍未恢复 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-07 | [C36](../../../experiments/2026-12-07_c36-resume300/README.md) | C36 C27 续训至 step300：一般源依赖继续增强，配对仍未恢复 | 裁决：不再延长、不扫参、不转默认 | — |
| 2026-12-07 | [C35](../../../experiments/2026-12-07_c35-gradient-reach/README.md) | C35 cross/recon/JEPA 梯度可达性：cross 非零且量级可比… | 结论：cross 梯度可达，全可训练参数范数与 recon/JEPA 同量级 | [损失目标][] |
| 2026-12-07 | [C32](../../../experiments/2026-12-07_c32-reader-isolation/README.md) | C32 reader-only 隔离训练：一般源效用增强，候选配对仍未恢复 | 裁决：不转默认、不延长、不扫 lr/权重 | [Decoder 源消费][] |
| 2026-12-06 | [2026-12-06_update-response](../../../experiments/2026-12-06_update-response/README.md) | 文本 JEPA 反转定位与新模态 lr 对照：更新响应、路径和梯度诊断 | — | [损失目标][]、[多模态接入][] |
| 2026-12-06 | [2026-12-06_trace-norm-spectrum](../../../experiments/2026-12-06_trace-norm-spectrum/README.md) | 迹归一化谱势：梯度尺度、谱形状与配对边界 | — | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-06 | [2026-12-06_optimizer-update](../../../experiments/2026-12-06_optimizer-update/README.md) | 实际 optimizer 更新诊断：梯度范数不等于更新量 | — | — |
| 2026-12-06 | [2026-12-06_lr-schedule](../../../experiments/2026-12-06_lr-schedule/README.md) | PAC shared 学习率消融：pac_z_lr_scale=1.0 | — | [损失目标][] |
| 2026-12-06 | [2026-12-06_gradient-balance](../../../experiments/2026-12-06_gradient-balance/README.md) | 损失梯度平衡与 recon 降权：100/200 步诊断 | — | [损失目标][] |
| 2026-12-06 | [2026-12-06_grad-attribution](../../../experiments/2026-12-06_grad-attribution/README.md) | 逐损失梯度归因：B=1/g=4 谱势尖峰的放大位置 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [反塌缩/几何][]、[损失目标][]、[动力学/Flow][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [反塌缩/几何][]、[损失目标][]、[动力学/Flow][] |
| 2026-12-06 | [C11](../../../experiments/2026-12-06_c11-mid-cos/README.md) | C11 中间 frontend block5 余弦锚：训练稳定，但最终秩与配对未改善 | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-06 | [C10](../../../experiments/2026-12-06_c10-preflight/README.md) | C10 弱方向地板：精确秩 1 梯度边界与 E1 GPU 预检否决 | — | [数据/评测][] |
| 2026-12-05 | [2026-12-05_counterfactual-source](../../../experiments/2026-12-05_counterfactual-source/README.md) | Other-source 反事实 CE 排序：stop-grad 与完整差分对照 | — | [Decoder 源消费][]、[损失目标][] |


[Decoder 源消费]: ../experiment-index/decoder-source.md
[Decoder 输出]: ../experiment-index/decoder-output-head.md
[Encoder/主干]: ../experiment-index/encoder-trunk-pooling.md
[Gauge/故障]: ../experiment-index/gauge-fault-isolation.md
[动力学/Flow]: ../experiment-index/dynamics-flow-action.md
[区域 Grounding]: ../experiment-index/region-grounding.md
[反塌缩/几何]: ../experiment-index/anticollapse-geometry.md
[多模态接入]: ../experiment-index/multimodal-access-routing.md
[归一化/尺度]: ../experiment-index/normalization-scaling.md
[损失目标]: ../experiment-index/loss-objective.md
[数据/评测]: ../experiment-index/data-eval-protocol.md
[训练/优化]: ../experiment-index/training-optimizer.md
[记忆/矩]: ../experiment-index/memory-moments.md
[语义对齐]: ../experiment-index/alignment-coordinate.md
[读出/探针]: ../experiment-index/readout-probe.md


## 2026-12-23 从现行方向页移出（与当前 Architecture.md 不兼容）

> 这些行原位于现行方向页；按当前 Architecture.md 硬约束/评测口径移至 archive。完整协议与读数保留在对应 `experiments/<dir>/README.md` 与 `raw/`。

### 原 alignment-coordinate.md

| 日期 | 实验 | 标题 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-22 | [C860](../../../experiments/2026-12-22_c860-cas-bsp-100-pilot/README.md) | §2.2.283 CAS-BSP 私有分支因果 OLS 幅度校准 100 步两臂 pilot（TGC-RTA 对照 vs CAS-BSP，B=1/g=4/seed42；原冻结 prereg `cf51ee63…`，分析书记 `e53a4e5d…`） | `pilot_fail_stop_100`：G1 20/20 PASS；G2 语义非劣 FAIL（val256 raw `.3574` vs ctrl `.4277` -7.03pp、centered `.4004` vs `.4531` -5.27pp）且 source zeroattn 两臂负（ctrl `-.04058`/cas `-.01459`）；G3 shared fixed mean `.118333→.119376` +0.88% FAIL、private 相对 `.136032→.009634` -92.92% 但绝对 rel_zero mean `.98049` 未达 ≤.95（image `.97228`/text `.98869` 首次<1）；G0 官方 FAIL 仅审计脚本 buffer 计数 396810 vs 真参数 396800 / bf16 OLS 容差；停 100 不扩 200/seed/不调参 | [loss-objective.md](loss-objective.md)、[readout-probe.md](readout-probe.md) |
| 2026-12-22 | [C859](../../../experiments/2026-12-22_c859-cas-bsp-optin-smoke/README.md) | §2.2.283 CAS-BSP 私有分支因果最小二乘幅度校准 opt-in B=1 GPU 1-step smoke（warmup=0 触发首步更新） | `smoke PASS 38/38`：两池持久 `private_scale` + `private_shrink_{P,C,T,count}` buffers、非 grad；首步 buffers 与 captured z/target OLS `P=.274593/C=-.005889/T=.005184`（img）、`.053318/-.002362/.008912`（txt）精确匹配，**初/首步 C<0→floor .001 验证 warmup=40 必要**；块读出 `5.55e-7`、Z/参数梯度仅 12+12 SAP 张量、跨泄漏 <1e-4；loss `4.2573` finite；forward 1.108s/fwd+bwd 1.687s；CPU 270 passed；远程清理/L0938 释放 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C858](../../../experiments/2026-12-22_c858-bsp-eobdc-100-pilot/README.md) | §2.2.282 BSP-E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs 分块双查询双头 BSP-E-OBDC，B=1/g=4/seed42；冻结内名 C857，归档改名避并行冲突） | `pilot_fail_stop_100`：G0/G1 PASS、G2/G3 FAIL 停 100；G2 语义非劣 FAIL（val raw mean `.4141→.3320` -8.20pp、centered `.4395→.3887` -5.08pp；绝对门/own-minus-other `.311/.338`/train256 `.385/.412` 过），**source zeroattn 门 PASS（`+.08422` vs ctrl `+.08764`，修复 C854 `-.10488`）**；G3 **shared 欧氏 fixed mean `.116721→.116386`（+0.29% 改善）、image +0.86%≤1.05×/text -1.34% 全过**，private 相对 -81.09% 但绝对 rel_zero image `3.384`/text `1.723`/mean `2.554` 未达 <1.0/≤.95；结构审计全 PASS（`bsp_param_count=396800`、块读出 rel 5.89e-7）；默认关闭；远程清理/L0936 释放 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C856](../../../experiments/2026-12-22_c856-bsp-sap-optin-smoke/README.md) | §2.2.282 BSP-SAP 分块双查询双头语义池化 opt-in B=1 GPU 1-step smoke（p0h_s400，TGC/E-OBDC 公共配方）与全可训练参数解耦审计 | `1-step smoke PASS 35/35`：2 个 block-split semantic_pool（k*=109/private=147），`bsp_param_count=396800`，块读出相对误差 5.55e-7；全可训练参数仅 12+12 个 SAP 张量获 OBDC shared/private 梯度，参数 cos -9.12e-8，分支跨泄漏 2.57e-7/6.69e-7；OBDC .5943/private share 30.16%；loss finite/grad norm 39.49/peak 5884MB；默认关闭/旧路径不变；远程清理/L0935 释放 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C854](../../../experiments/2026-12-22_c854-eobdc-100-pilot/README.md) | §2.2.280 E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs E-OBDC 等权欧氏，B=1/g=4/seed42）与固定目标 val512 探针 | `pilot_fail_stop_100`：G0/G1/G2 PASS、G3 FAIL 停在 100；val256 raw mean `.4395→.3965`、centered `.4531→.4160`（非劣/绝对门过；C852 `.0977/.1074`），own-minus-other `.3236/.3566`；G3 shared `.11676→.12209`（+4.56% 变差；image +11.34% 超 1.05x、text -1.75%），private 相对 -84.66% 但绝对 rel_zero image 2.70/text 1.54/mean 2.12 未过零基线；private 占 part 23.9→12.5%；source zeroattn delta 由 +.024 变 -.105（非预注册门）；结构审计全 PASS；不扩 200/seed、不调参、默认关闭 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C853](../../../experiments/2026-12-22_c853-eobdc-optin-smoke/README.md) | §2.2.280 E-OBDC opt-in 实现 + CPU 105 passed + B=1 GPU 1-step smoke | `smoke_pass_eobdc_optin`：27/27 checks PASS；loss `5.0179`、OBDC part `0.6135`、audit 私有份额 `31.13%`（vs C852 trace step1 82.8%）、欧氏目标差 0、块和误差 `1.53e-5`、Z 梯度余弦 `-6.11e-10/+7.01e-9`、参数余弦 `1.66e-4`（6 张量边界）、grad norm `29.77`、峰值 `5883.6MB`、无 NaN/Inf；默认 trace/关闭、无训练 ckpt、远程清理 L0930 释放 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C852](../../../experiments/2026-12-22_c852-obdc-100-pilot/README.md) | §2.2.279 OBDC 预注册 100 步两臂 pilot（TGC-RTA 对照 vs OBDC 替换，B=1/g=4/seed42） | `pilot_fail_stop_100`：G0/G1 PASS；G2 FAIL（val256 raw mean `.4395→.0977`、centered `.4629→.1074`；train256 同步 `.4727→.1055`）；G3 shared fixed loss FAIL（`.6110→.8455` 变差 +38.4%；private 相对 -76.8% 但绝对仍高于零基线）；不扩 200/seed、不调参 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C851](../../../experiments/2026-12-22_c851-obdc-optin-smoke/README.md) | §2.2.279 OBDC opt-in 实现 + B=1 GPU smoke + 参数梯度耦合审计（p0h_s400，固定 Q_s/Q_p） | `smoke_pass_obdc_optin` 24/24 PASS；CPU 104 passed + 11 subtests；loss `21.6495`、OBDC part `17.2451`、Z 梯度余弦 `-6.04e-9/+2.73e-9`、参数梯度余弦 `1.66e-4`（6 张量）、峰值 5883.5MB；默认关闭 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C850](../../../experiments/2026-12-22_c850-obdc-stage1-probe/README.md) | §2.2.279 OBDC 独立冻结特征探针（fixed orthogonal split \(Q=[Q_s,Q_p]\)，train rows[24000,24512) 512×5） | `probe_pass_obdc_stage1`：G0–G4 75/75 PASS；shared anchor mean `.6234`/rel `.8363`，z* `.6285`（vs anchor `+.0051`），private retention `.461/.744`，OOF p_perp R² `.758/.505`（full−shared `+.147/+.134`） | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 预注册 100 步两臂 pilot（TGC-RTA ctrl vs BL-TCA 替换） | `pilot_fail_stop_100`：G0/G1 PASS；G2 FAIL（raw mean .441→.334、centered .449→.352）；G3 FAIL（shared .614→.698、private ridge .555→.587）；不调参不扩步 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 预注册 100 步两臂 pilot（TGC-RTA ctrl vs BL-TCA 替换） | `pilot_fail_stop_100`：G0/G1 PASS；G2 FAIL（raw mean .441→.334、centered .449→.352）；G3 FAIL（shared .614→.698、private ridge .555→.587）；不调参不扩步 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C847](../../../experiments/2026-12-22_c847-bltca-shared-anchor-probe/README.md) | §2.2.278 BL-TCA 公共子空间共享锚+私有通道独立冻结探针（rows[22000,22512) 512×5） | `probe_pass_bltca_anchor`：G0–G3 PASS；centered `.615/.459` mean .537（相对 .809）、泄漏 .369/.348、交叉项 .209/.147、nl 保留 .167/.122；未实现 | [损失目标][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测） | — | [损失目标][]、[读出/探针][] |
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [Decoder 源消费][]、[Encoder/主干][] |

### 原 anticollapse-geometry.md

| 日期 | 实验 | 标题 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 WC-RTA+cap 四臂长程联合门（seed44/43 × cap1.95/0，C749 s600→s1800，fresh stream） | 联合门 `c812_joint_gate_fail`：两 cap-on 臂 G4 图像有效秩绝对门失败（四臂 `pr_img` 21.9–22.9<25、/C749 `.54–.57<.80`），文本秩/trace 与 G0/G1/G2 绝对/G3/G5 全过；cap 裁决 `cap_seed_mixed_or_inconclusive`；C819 μ/r 归因示主要为不可预测残差收缩，不改裁决 | [读出/探针][]、[Decoder 源消费][]、[损失目标][] |
| 2026-12-21 | [C819](../../../experiments/2026-12-21_c819-c812-predictable-residual-attribution/README.md) | C819 C812 两臂 μ/r 子空间归因：残差收缩、可预测分量保留 | 冻结 `mixed_partial_attribution`（S 因 trace fraction 分母稀释未触发）；证据 residual shrink + predictable preserved：8/8 preserved、0 collapse，残差 trace `.54–.57×`、private trace `.31–.46×`；G4 两臂仅 img PR 同步 FAIL；不改门 | [读出/探针][]、[损失目标][] |

### 原 decoder-source.md

| 日期 | 实验 | 标题 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 四臂长程联合门：decoder/source/shared geometry/private 检索与 `msg/h` 健康 | 两 cap-on 臂 G4 decoder/source/shared/private 子项全过（source `Δother−own` `.39–.48` CI 正、shared ratio `.992–1.000`），G5 cap-on `.36/.36<.40`；仅 cap-off `wcap0_s43` val256 `msg/h=.4050` 越 `<=.40` 界；联合门失败点是图像 PR 绝对门而非源消费 | [读出/探针][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-snc-count-decoder-100/README.md) | C567 计数 SNC：逐行 margin 修复与训练前预检（未开 0.3B 臂） | 状态：重复预留，不运行 | [损失目标][] |
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [语义对齐][]、[Encoder/主干][] |

### 原 encoder-trunk-pooling.md

| 日期 | 实验 | 标题 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-16 | [C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） | [读出/探针][]、[Gauge/故障][] |

### 原 gauge-fault-isolation.md

| 日期 | 实验 | 标题 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） | [读出/探针][]、[Encoder/主干][] |

### 原 loss-objective.md

| 日期 | 实验 | 标题 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-22 | [C869](../../../experiments/2026-12-22_c869-dc-bsp-ogc-200-pilot/README.md) | §2.2.285 OGC/ZOC + DC-BSP 阶段 4 独立 200 步扩展（按 C866 `pilot_pass_continue_200` 新独立预注册；冻结 `310d3a55…`；source 与 C866 冻结快照逐项相同；ctrl_s200 TGC-RTA 同 C866 ctrl 不变 vs dc_s200 冻结 C866 DC-BSP+OGC 配方，B=1/g=4/seed42/200 步，同一 `p0h_s400.pt` 独立起跑不 resume C866；G0–G3 阈值同 C866，仅计数 400→800/日志 100→200） | `extension_fail_stop_200`：G0 16/16 PASS（dc online `z_out_mean_count=800`、norm `.36765/.31538`、target/anchor 无 buffer；ctrl 无 z_out keys；探针 readout-vs-raw 差 dc `6.40%/5.52%` vs ctrl `≈0`；`bsp_param_count=396800`、`bsp_shrink_buffer_count=10`、OLS rel<1e-2、scale `.20898/.29492`、raw/cal shift `.7493/.4954`）、G1 20/20 PASS（feats finite、dead 0/0、PR `21.49/24.91`、norm `5.91/5.84`）、**G2 21/22 FAIL**（仅 `dc_raw_mean_noninferior_5pp`：val256 ctrl raw/centered `.625/.625` vs dc `.5625/.5781`，raw `-6.25pp` miss 门槛 1.25pp；centered `-4.69pp` PASS、own-minus-other `.4177/.4408`、train256 `-7.62/-6.05pp`、source `+.03922`/zeroattn `+.16574` PASS）、**G3 39/40 FAIL**（仅 `shared_mean_noninferior_1.00x`：`.092036→.095128 +3.36%`；各模态 image +4.00%/text +2.71%≤1.05×；private `.151928→.008846` -94.18%、rel_zero `.8296/.9651/.8974≤.95`、OGC/结构审计全过）；C866 100 步 PASS 未维持；按预注册停止分支，不扩 300/400、不调参/改门/换名；远程清理/L0953 释放 | [对齐/坐标](alignment-coordinate.md)、[读出/探针](readout-probe.md) |
| 2026-12-22 | [C866](../../../experiments/2026-12-22_c866-dc-bsp-ogc-100-pilot/README.md) | §2.2.285 OGC/ZOC 输出因果均值规范固定 + DC-BSP 阶段 3 新独立预注册 100 步两臂 pilot（ctrl TGC-RTA 同 C863 不变 vs dc 冻结 C863 DC-BSP + `z_output_center=1` window200 + `raw_teacher_obdc_output_center=1`，A1 readout-only；配方/门/数据/C841 资产同 C863 + OGC 审计，探针改读部署 token masked mean） | `pilot_pass_continue_200`：G0 16/16 PASS（dc online `z_out_mean_count=400`、norm `.3698/.4123`、target/anchor 无 buffer；ctrl 无 z_out keys；`raw_loss=1`、`bsp_param_count=396800`、OLS rel<1e-2、scale `.10791/.11963`、raw/calibrated 分离 `.8218/.6644`）、G1 20/20 PASS（dead 0/0、PR 18.81/20.24、norm 6.00/5.40）、G2 22/22 PASS（val256 ctrl raw/centered `.4082/.4277` vs dc `.3691/.4141`，raw `-3.91pp`、centered `-1.37pp` 均过 5pp 非劣；source `+.02136`/zeroattn `+.24469`）、G3 40/40 PASS（shared `.11877→.11807` `-0.58%`、private `.13298→.00926` `-93.04%`、rel_zero `.9188/.9645/.9417≤.95`；探针 readout-vs-raw 差 dc `6.31%/7.78%` vs ctrl `≈0`、zoc/结构审计全过）；仅允许另立独立 200 步预注册扩展，不调参/不改门/不换名；远程清理/L0950 释放 | [对齐/坐标](alignment-coordinate.md)、[读出/探针](readout-probe.md) |
| 2026-12-22 | [C863](../../../experiments/2026-12-22_c863-dc-bsp-100-pilot/README.md) | §2.2.284 DC-BSP 修复 CLI 接线后新独立预注册 100 步两臂 pilot（ctrl TGC-RTA vs DC-BSP，B=1/g=4/seed42，同 C862 门/配方/数据，唯一差接线修复+回归测试） | `pilot_fail_stop_100`：G0 PASS（`raw_loss=1`、分离 `.820/.667`、scale `.108/.121`）、G1 PASS、G3 PASS（shared `-0.19%`、private `-93.09%`、rel_zero `.9099/.9647/.9373` 首过）、G2 仅 raw_mean 非劣差 0.07pp FAIL（`.3555` vs `.4062`）；按预注册停止不扩 200/不调参；远程清理/L0942 释放 | [对齐/坐标](alignment-coordinate.md)、[读出/探针](readout-probe.md) |
| 2026-12-22 | [C862](../../../experiments/2026-12-22_c862-dc-bsp-100-pilot/README.md) | §2.2.284 DC-BSP 阶段 3 100 步两臂 pilot（ctrl TGC-RTA vs DC-BSP，B=1/g=4/seed42，同 C860 严格 G2/G3 门 + 审计脚本修正） | `pilot_fail_stop_100`：G0 正确拦截处理未施加臂（dc ckpt `raw_loss=0`、raw/calibrated 分离 0；dc 实跑 CAS-BSP 复现 C860：shared `.12156`、private `.00957`、rel_zero `.9665/.9807` mean `.9736`；G2 语义 -8.01/-6.45pp FAIL）；根因 `optin_config_kwargs()` 漏字段+`build_config` 跳过 `None`；已修 `cli.py`+回归测试+CPU 272 passed；远程清理/L0941 释放 | [对齐/坐标](alignment-coordinate.md)、[读出/探针](readout-probe.md) |
| 2026-12-22 | [C861](../../../experiments/2026-12-22_c861-dc-bsp-optin-smoke/README.md) | §2.2.284 DC-BSP opt-in 实现 + B=1 GPU 1-step smoke（raw-space 私有平方损失 `y_pr/s_det` + detached 输出校准，默认关闭/旧路径不变） | `smoke PASS 42/42`：初始 s=1 raw/calibrated 私有损失逐位相等（img `.291554`/txt `.066955`）；loss `4.257317`、OBDC `.594285`、shared/private `.415031/.179254`；首步统计 P/C/T 与 captured target 精确一致、C<0→floor `.001`、count1；块读出 rel `5.55e-7`、Z/参数梯度块解耦、跨泄漏 `2.57e-7/6.69e-7`、grad_norm `39.42`、peak `5884.1MB`；CPU 271 passed（含 s=.1/.05 raw 梯度独立于缩放）；远程清理/L0940 释放 | [对齐/坐标](alignment-coordinate.md)、[读出/探针](readout-probe.md) |
| 2026-12-22 | [C860](../../../experiments/2026-12-22_c860-cas-bsp-100-pilot/README.md) | §2.2.283 CAS-BSP 私有分支因果 OLS 幅度校准 100 步两臂 pilot（TGC-RTA 对照 vs CAS-BSP；训练因果窗口统计 P/C/T 定 s=clip(C/P,1e-3,1)，warmup=40） | `pilot_fail_stop_100`：G1 PASS；G2 语义非劣 -7.03/-5.27pp FAIL + source zeroattn 两臂负 FAIL；G3 shared +0.88% 变差 FAIL、private 相对 -92.92% 且单模态 rel_zero `.972/.989<1` 但 mean `.9805`≤.95 FAIL；机制 s≈.02/.013 把 private 梯度压小 50–100×、cos `.174/.111`；G0 仅审计脚本容差/计数缺陷；停 100 不扩 200/seed/不调参 | [alignment-coordinate.md](alignment-coordinate.md)、[readout-probe.md](readout-probe.md) |
| 2026-12-22 | [C859](../../../experiments/2026-12-22_c859-cas-bsp-optin-smoke/README.md) | §2.2.283 CAS-BSP opt-in B=1 GPU 1-step smoke：私有分支因果最小二乘幅度校准（warmup=0 首步）| `smoke PASS 38/38`：两池持久 scale/stat buffers、非 grad；首步 OLS 统计与 captured z/target 精确一致（P/C/T img `.274593/-.005889/.005184`、txt `.053318/-.002362/.008912`），初/首步 C<0→floor `.001` 说明预热必要；loss `4.2573` finite、块读出 5.55e-7、仅 12+12 SAP 梯度分流；CPU 270 passed；默认关闭；远程清理/L0938 释放 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C858](../../../experiments/2026-12-22_c858-bsp-eobdc-100-pilot/README.md) | §2.2.282 BSP-E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs 分块双查询/双头池化 + E-OBDC 等权欧氏，B=1/g=4/seed42） | `pilot_fail_stop_100`：G0/G1 PASS、G2/G3 FAIL 停 100；训练 OBDC part `.604→.126`，private 占 part `25.0%→15.1%`、train private cos `.502/.400`（val `.336/.208`）；G2 语义绝对门/own-minus-other `.311/.338`/train256 `.385/.412` 过，但 raw/centered `.332/.3887` 落后 ctrl `.4141/.4395`（-8.20pp/-5.08pp 非劣 FAIL）；source other-minus-own `+.0047` 与 zeroattn `+.0842` 门全过；G3 shared 欧氏 fixed mean `.116721→.116386`（+0.29% 改善）、image +0.86%≤1.05×/text -1.34% 全过，private 相对 -81.09% 但绝对 rel_zero image `3.384`/text `1.723`/mean `2.554` FAIL；不扩 200/seed、不调参、默认关闭 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C856](../../../experiments/2026-12-22_c856-bsp-sap-optin-smoke/README.md) | §2.2.282 BSP-SAP opt-in B=1 GPU 1-step smoke：分块双查询/双头池化 + E-OBDC 等权欧氏目标与全参数梯度解耦审计 | `smoke PASS 35/35`：双 pool 109/147，`bsp_param_count=396800`，块读出 rel 5.55e-7；OBDC `.5943`/shared `.4150`/private `.1793`/private share 30.16%；全可训练参数仅 12+12 个 SAP 张量有 OBDC 梯度，param cos `-9.12e-8`，跨泄漏 `2.57e-7/6.69e-7`；默认关闭/旧路径不变；远程清理/L0935 释放 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C854](../../../experiments/2026-12-22_c854-eobdc-100-pilot/README.md) | §2.2.280 E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs E-OBDC 等权欧氏 MSE，无 α/λ） | `pilot_fail_stop_100`：G0/G1/G2 PASS、G3 FAIL 停 100；训练 E-OBDC part `.6266→.1208`（last10 .1335 vs ctrl .3077）、private 占 part 23.9→12.5%；G2 val raw mean `.4395→.3965`、centered `.4531→.4160` 语义恢复；G3 shared `.11676→.12209`（+4.56% 变差；image +11.34% 超 1.05x、text -1.75%），private 相对 -84.66% 但绝对 rel_zero image 2.70/text 1.54/mean 2.12 未过零基线；不扩 200/seed、不调参、默认关闭 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C853](../../../experiments/2026-12-22_c853-eobdc-optin-smoke/README.md) | §2.2.280 E-OBDC opt-in 实现 + CPU 105 passed + B=1 GPU 1-step smoke（无 α/λ 等权欧氏 MSE） | `smoke_pass_eobdc_optin`：27/27 checks；loss `5.0179`、audit 私有份额 `31.13%`、欧氏目标差 0、Z 梯度余弦 `-6.1e-10/+7.0e-9`、grad norm `29.77` 有限；默认 trace/关闭、无 ckpt | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C852](../../../experiments/2026-12-22_c852-obdc-100-pilot/README.md) | §2.2.279 OBDC 100 步两臂 pilot（TGC-RTA 对照 vs OBDC 替换） | `pilot_fail_stop_100`：G0/G1 PASS；G2 语义 FAIL（raw mean `.4395→.0977`、centered `.4629→.1074`）；G3 shared fixed loss `.6110→.8455`（+38.4% 变差）FAIL；private 占 part 82.8%→74.8%、仍约 ctrl 11.6×；不扩 200/seed/不调参 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C851](../../../experiments/2026-12-22_c851-obdc-optin-smoke/README.md) | §2.2.279 OBDC opt-in 实现 + B=1 GPU smoke（固定正交坐标分块双通道损失接入） | `smoke_pass_obdc_optin` 24/24 PASS；CPU 104 passed；loss `21.6495`、OBDC `17.2451`、Z 梯度 ~正交、参数梯度余弦 `1.66e-4`；默认 `raw_teacher_obdc_weight=0` | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C850](../../../experiments/2026-12-22_c850-obdc-stage1-probe/README.md) | §2.2.279 OBDC 固定正交坐标分块双通道目标独立冻结探针（P_s/P_p，全 d 覆盖） | `probe_pass_obdc_stage1`：G0–G4 75/75 PASS；shared .6234/rel .8363、z* .6285、private retention .461/.744、OOF full .758/.505（full−shared +.147/+.134）；未实现不改默认 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C848](../../../experiments/2026-12-22_c848-bltca-optin-smoke/README.md) | §2.2.278 BL-TCA 双通道目标 opt-in 实现与 B=1 smoke | `smoke_pass`：固定 basis/算子非持久、共享 Q_k^T 初始化/私有零初始化读出头、私有均值 buffer、默认 weight=0；CPU 99 passed/11 subtests；GPU action all PASS | [读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 100 步两臂 pilot（替换 TGC-RTA） | `pilot_fail_stop_100`：训练 loss -73.6% 但 G2/G3 FAIL；共享 Z 梯度耦合 + 去掉全 d 锚致语义/几何退化；按预注册停止 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C848](../../../experiments/2026-12-22_c848-bltca-optin-smoke/README.md) | §2.2.278 BL-TCA 双通道目标 opt-in 实现与 B=1 smoke | `smoke_pass`：固定 basis/算子非持久、共享 Q_k^T 初始化/私有零初始化读出头、私有均值 buffer、默认 weight=0；CPU 99 passed/11 subtests；GPU action all PASS | [读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 100 步两臂 pilot（替换 TGC-RTA） | `pilot_fail_stop_100`：训练 loss -73.6% 但 G2/G3 FAIL；共享 Z 梯度耦合 + 去掉全 d 锚致语义/几何退化；按预注册停止 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C847](../../../experiments/2026-12-22_c847-bltca-shared-anchor-probe/README.md) | §2.2.278 BL-TCA 有界残差泄漏公共子空间锚+私有通道冻结探针 | `probe_pass_bltca_anchor`：G0–G3 PASS；语义 .537（相对 .809）、泄漏 .359、交叉项 .209/.147、nl 增益保留 .167/.122；未实现不改默认 | [语义对齐][] |
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 WC-RTA shared-only `soft32_rho2` 固定配方 × cap1.95/0 hard × seed44/43 长程配对联合门 | 联合门 FAIL（两 cap-on 臂 G4 图像 PR 绝对门）；G1/G2 绝对/G3/G5 与 decoder/source 全过；cap 裁决 `cap_seed_mixed_or_inconclusive`：cap-off 两臂图像秩同步收缩、s43 cap-off 另越 `msg/h`/G2 roll 界；不产生 cap 必需性结论、不改默认（WC-RTA 仍 opt-in） | [读出/探针][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-snc-count-decoder-100/README.md) | C567 计数 SNC：逐行 margin 修复与训练前预检（未开 0.3B 臂） | 状态：重复预留，不运行 | [Decoder 源消费][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测） | — | [语义对齐][]、[读出/探针][] |

### 原 readout-probe.md

| 日期 | 实验 | 标题 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-22 | [C860](../../../experiments/2026-12-22_c860-cas-bsp-100-pilot/README.md) | §2.2.283 CAS-BSP 固定目标 val512 读出/结构/scale 审计 + 语义 val256/train256 + source val512（TGC-RTA 对照 vs CAS-BSP 100 步） | `pilot_fail_stop_100`：G1 PASS；fixed-target private rel_zero image `.97228`/text `.98869` 首次 <1 但 mean `.98049` 未过 ≤.95，private cos `.174/.111`；shared fixed mean +0.88% FAIL；语义 raw/centered -7.03/-5.27pp、source zeroattn 负 FAIL；CAS scale `.02026/.01312`、count400、buffers/统计审计过（OLS 1e-4 bf16 容差与 param buffer 计数脚本缺陷） | [语义对齐](alignment-coordinate.md)、[损失目标](loss-objective.md) |
| 2026-12-22 | [C859](../../../experiments/2026-12-22_c859-cas-bsp-optin-smoke/README.md) | §2.2.283 CAS-BSP 私有幅度校准 buffer/OLS/块读出/全可训练参数梯度审计（B=1 GPU 1-step smoke） | `smoke PASS 38/38`：两池 `private_scale` + `private_shrink_{P,C,T,count}` 持久/非 grad，RELOAD state 保留；首步统计与 captured z/target 精确一致（P/C/T img `0.2746/-0.0059/0.0052`、txt `0.0533/-0.0024/0.0089`），C<0→floor `.001` 显示 warmup 必要；块读出 rel `5.55e-7`、仅 12+12 SAP 梯度张量、跨泄漏 <1e-4；loss `4.2573` finite；CPU 270 passed；远程清理/L0938 释放 | [语义对齐](alignment-coordinate.md)、[损失目标](loss-objective.md) |
| 2026-12-22 | [C858](../../../experiments/2026-12-22_c858-bsp-eobdc-100-pilot/README.md) | §2.2.282 BSP-E-OBDC 固定目标 val512 探针（固定 Q_s^T z/Q_p^T z 无学习头 + 欧氏主口径/trace 诊断 + 双查询结构审计）与 source val512 | `pilot_fail_stop_100`：G0/G1 PASS、G2/G3 FAIL；G2 语义非劣 FAIL（raw `.4141→.3320` -8.20pp、centered `.4395→.3887` -5.08pp），source zeroattn `+.08422` PASS；G3 shared 全过（mean `.116721→.116386` +0.29%），private 相对 -81.09% 但绝对 rel_zero image `3.384`/text `1.723`/mean `2.554` FAIL；结构审计全 PASS；默认关闭；停 100 不扩 200/seed/不调参 | [语义对齐](alignment-coordinate.md)、[损失目标](loss-objective.md) |
| 2026-12-22 | [C856](../../../experiments/2026-12-22_c856-bsp-sap-optin-smoke/README.md) | §2.2.282 BSP-SAP 分块双查询/双头固定基读出与全可训练参数共享/私有梯度解耦审计（B=1 GPU smoke） | `smoke PASS 35/35`：2 个 dual SAP pool（k*=109/private=147；12 个 dual state keys，无旧单 query/head；basis 非持久）、块读出 rel 5.55e-7；全可训练参数仅 12+12 个 SAP 张量有 OBDC 梯度（其余 754/766 无）、param cos `-9.12e-8`、分支跨泄漏 `2.57e-7/6.69e-7`、OBDC `.594285`/private share 30.16%；loss finite/grad norm 39.49/peak 5884MB；默认关闭/旧路径不变；远程清理/L0935 释放 | [语义对齐](alignment-coordinate.md)、[损失目标](loss-objective.md) |
| 2026-12-22 | [C854](../../../experiments/2026-12-22_c854-eobdc-100-pilot/README.md) | §2.2.280 E-OBDC 固定目标 val512 读出探针（固定 Q_s^T z/Q_p^T z 无学习头 + 欧氏主口径/trace 诊断 + 结构审计） | `pilot_fail_stop_100`：G0/G1/G2 PASS、G3 FAIL；shared 欧氏 `.11676→.12209`（+4.56% 变差；image +11.34% >1.05x、text -1.75%），private 相对 `.13391→.02055`（-84.66%，paired 100% 更低）但绝对 rel_zero image 2.70/text 1.54/mean 2.12 未过零基线，cos .373/.208 低于 ctrl；source zeroattn delta 由 +.024 变 -.105（非门诊断）；结构审计全 PASS；默认关闭 | [语义对齐][]、[损失目标][] |
| 2026-12-22 | [C853](../../../experiments/2026-12-22_c853-eobdc-optin-smoke/README.md) | §2.2.280 E-OBDC opt-in B=1 GPU smoke 与欧氏目标/梯度审计（固定 Q_s/Q_p 无学习读出） | `smoke_pass_eobdc_optin`：27/27 checks；loss `5.0179`、audit 私有份额 `31.13%`、欧氏目标差 0、块和误差 `1.53e-5`、Z 梯度余弦 `-6.11e-10/+7.01e-9`、参数余弦 `1.66e-4`（6 张量边界）、峰值 `5883.6MB`、无 ckpt/默认 trace 关闭 | [语义对齐][]、[损失目标][] |
| 2026-12-22 | [C852](../../../experiments/2026-12-22_c852-obdc-100-pilot/README.md) | §2.2.279 OBDC 固定目标 val512 读出探针（固定 Q_s^T z/Q_p^T z 无学习头 + 结构审计） | `pilot_fail_stop_100`：shared fixed loss `.6110→.8455`（+38.4% 变差，cos `.674→.532`/`.677→.463`）；private fixed loss 相对 -76.8% 但绝对仍 image `5.23×`/text `1.77×` 零基线且 cos 下降；结构审计全 PASS；G2 语义 FAIL | [语义对齐][]、[损失目标][] |
| 2026-12-22 | [C851](../../../experiments/2026-12-22_c851-obdc-optin-smoke/README.md) | §2.2.279 OBDC opt-in GPU smoke 与梯度耦合审计（固定 Q_s/Q_p 无学习读出，参数梯度余弦） | `smoke_pass_obdc_optin` 24/24 PASS；CPU 104 passed；Z 梯度余弦 `-6.04e-9/+2.73e-9`、参数梯度余弦 `1.66e-4`（6 个直接接入张量）、峰值 5883.5MB；默认关闭 | [语义对齐][]、[损失目标][] |
| 2026-12-22 | [C850](../../../experiments/2026-12-22_c850-obdc-stage1-probe/README.md) | §2.2.279 OBDC 独立冻结探针与 OOF ridge 审计（P_s g / P_p μ_pr / z*，5-fold×5 rotation） | `probe_pass_obdc_stage1`：G0–G4 75/75 PASS；OOF R² p_perp from full g `.758/.505` vs shared `.611/.370`（delta `.147/.134`）；z* retrieval `.6285` ≥ anchor `.6234` | [语义对齐][]、[损失目标][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 冻结目标 val512 读出探针（固定 C841 中心/基/算子；共享 Q_k^T z + 私有 2 折 ridge） | `pilot_fail_stop_100`：shared fixed loss .614→.698、private ridge .555→.587（均变差）；shared head 漂移 4.34%/rank 109；private head 有效秩 18.9/18.0；训练 loss 降但 held-out 对齐降 | [语义对齐][]、[损失目标][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 冻结目标 val512 读出探针（固定 C841 中心/基/算子；共享 Q_k^T z + 私有 2 折 ridge） | `pilot_fail_stop_100`：shared fixed loss .614→.698、private ridge .555→.587（均变差）；shared head 漂移 4.34%/rank 109；private head 有效秩 18.9/18.0；训练 loss 降但 held-out 对齐降 | [语义对齐][]、[损失目标][] |
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 四臂长程联合门：多 split R² 地板、edited-token 私有 CE、shared 非劣、decoder/source 与反塌缩全套探针 | 联合门 FAIL：G1 绝对 8/8 过（R²_mu val `.8338–.8354`/eval `.9157–.9161`，配对也过）、G2 四臂绝对过（s43 配对 roll 仅进 cap 裁决）、G3 全过；G4 图像 `pr_img` 绝对门两 cap-on 臂失败；G5 cap-on `.359–.365<.40` | [反塌缩/几何][]、[Decoder 源消费][]、[损失目标][] |
| 2026-12-21 | [C819](../../../experiments/2026-12-21_c819-c812-predictable-residual-attribution/README.md) | C819 C812 两臂可预测-残差子空间归因（cross-fitted KRR μ/r、PR/effrank/trace） | 冻结 `mixed_partial_attribution`；8/8 可预测分量保留（PR `.88–.95×`、trace `1.10–1.26×`、R²(μ) `.8338/.9157`），残差 trace `.54–.57×`、private trace `.31–.46×`；edited-token/decoder PASS；G4 全空间门误伤残差收缩 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测） | — | [语义对齐][]、[损失目标][] |
| 2026-12-16 | [C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） | [Encoder/主干][]、[Gauge/故障][] |



## 2026-12-23 从现行方向页移出（与当前 Architecture.md 不兼容）

> 这些行原位于现行方向页；按当前 Architecture.md 硬约束/评测口径移至 archive。完整协议与读数保留在对应 `experiments/<dir>/README.md` 与 `raw/`。


## 2026-12-24 从现行方向页移出（C600 之前）

> 这些行原位于现行方向页（C600 之前实验，2026-12-16～17，共 97 条方向归属 / 50 个实验）；按 2026-12-24 归档决定移至 archive。现行方向页只保留 C600+ 与未编号早期条目。完整协议与读数保留在对应 `experiments/<dir>/README.md` 与 `raw/`。

### 原 alignment-coordinate.md（12 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-16 | [C585](../../../experiments/2026-12-16_c585-supervised-content-coordinate-16k-100/README.md) | C585 监督内容坐标保护（16k 标定）：同一线性帧 + protect，标定行数 4096→16384 | 状态：COMPLETED（100 步，EXIT=0，2026-12-16 23:23 导出） | [读出/探针][] |
| 2026-12-16 | [C584](../../../experiments/2026-12-16_c584-supervised-content-coordinate-100/README.md) | C584 监督内容坐标保护：前端均值→教师帧的线性帧 + head 行空间 + pooled_protect | 状态：脚本与离线标定已完成，等待主机运行 | [Encoder/主干][] |
| 2026-12-16 | [C565](../../../experiments/2026-12-16_c565-frame-lambda-anchor/README.md) | C565 帧的正则化、教师锚定与 Z 的秩：.35 → .43 / .60，瓶颈是 256 维 | 状态：离线部分已完成 | [损失目标][] |
| 2026-12-16 | [C563](../../../experiments/2026-12-16_c563-cca-multitap-frame/README.md) | C563 多 tap CCA 共享帧：不做训练，把"对齐在 Z 里"做成闭式可部署 | 状态：已完成（2026-12-16 13:3x，离线） | [数据/评测][] |
| 2026-12-16 | [C548](../../../experiments/2026-12-16_c548-shared-frame-100/README.md) | C548 共享闭式帧（一个 W 服务两模态）：单变量 100 步 | 状态：已预注册、待 C547 读数后排队（主机被并行会话占用） | — |
| 2026-12-16 | [C545](../../../experiments/2026-12-16_c545-ladder-200/README.md) | C545 阶梯第二步：200 步 / n=800（λ=1e-2 流式帧） | 状态：已预注册、脚本就绪，暂不排队（先让 C544 拿窗口，避免占两台机） | — |
| 2026-12-16 | [C544](../../../experiments/2026-12-16_c544-np-pool-pressure-100/README.md) | C544 池化对齐压力 0.05 → 0.5（单变量，100 步） | 状态：已预注册、队列中（2026-12-16 04:20 起每 20 s… | [Encoder/主干][] |
| 2026-12-16 | [C543](../../../experiments/2026-12-16_c543-stream-frame-lam1e2-100/README.md) | C543 流式帧 λ=1e-2（§2.2.155 G-est）：B 单臂 100 步 | 状态：已预注册、排队等主机 | — |
| 2026-12-16 | [C542](../../../experiments/2026-12-16_c542-teacher-anchor-100/README.md) | C542 教师锚定流式帧（§2.2.156）：100 步 A/B | 状态：已完成（2026-12-16 03:44）：G0/G1/G2/G_d 通过、G4 未通过 | — |
| 2026-12-16 | [C541](../../../experiments/2026-12-16_c541-stream-frame-100/README.md) | C541 流式最小二乘 pooled 帧（§2.2.155）：100 步 A/B | 状态：已实现、CPU 冒烟通过、排队等主机 | [Encoder/主干][] |
| 2026-12-16 | [C540](../../../experiments/2026-12-16_c540-pooled-frame-100/README.md) | C540 学习式 pooled 帧（§2.2.154）：100 步 A/B | 状态：关闭（未开跑）——§2.2.155 P1 判定该终点不可达，预算转 C541（流式最小二乘帧） | [Encoder/主干][] |

### 原 anticollapse-geometry.md（3 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | C575 轨迹预算与“黎曼优势”证伪：深度收敛，但 CE/几何选择无确认收益 | 裁决：在这个 Flow 训练来源未证实的 velocity 基线上，数值截断随步数下降… | [动力学/Flow][]、[训练/优化][] |
| 2026-12-16 | [C558](../../../experiments/2026-12-16_c558-text-pr-guard-200/README.md) | C558 文本侧池化 PR 守卫（200 步）：反塌缩单变量臂（standby） | 状态：已预注册、脚本就绪 | [Encoder/主干][] |
| 2026-12-16 | [C557](../../../experiments/2026-12-16_c557-text-mask-ratio-200/README.md) | C557 文本侧掩码剂量（200 步）：反塌缩单变量臂 | 状态：已预注册、脚本就绪、待空机 | — |

### 原 data-eval-protocol.md（5 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C577](../../../experiments/2026-12-16_c577-topic-hardneg-margin/README.md) | C577：同主题难负例的细粒度局部次序 | 状态：已完成（2026-12-16 20:20）：阴性，主机制与联合门禁失败，停止本 hinge… | [损失目标][] |
| 2026-12-16 | [C563](../../../experiments/2026-12-16_c563-cca-multitap-frame/README.md) | C563 多 tap CCA 共享帧：不做训练，把"对齐在 Z 里"做成闭式可部署 | 状态：已完成（2026-12-16 13:3x，离线） | [语义对齐][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-unmasked-pooled-tap-100/README.md) | C562 未掩码池化 tap（§2.2.172）：机制前提无效，clean-vs-clean 重复臂 | 状态：已完成并核验（EXIT=0、100 步；2026-12-16 13:28 生成确定性汇总） | [Encoder/主干][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-16 | [C560](../../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | C560 pooled tap 一致性（100 步双臂）：先修仪器，再判机制 | 状态：已预注册、脚本就绪、待跑（2026-12-16 11:3x） | [Encoder/主干][] |

### 原 decoder-output-head.md（9 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C599](../../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md) | C599 输出头标定的原空间中心化岭回归（C598 续）：去掉逐维标准化的 1/sd 放大 | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C598](../../../experiments/2026-12-17_c598-cloze-head-holdtemp/README.md) | C598 输出头标定的真留出温度校准（C597 续）：在不交 train 留出集联合选 λ 与 τ | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C597](../../../experiments/2026-12-17_c597-cloze-head-augcal/README.md) | C597 输出头标定的增强分布匹配（C596 续）：标定/重标定包含水平翻转副本 | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [归一化/尺度][]、[损失目标][]、[读出/探针][] |
| 2026-12-17 | [C595](../../../experiments/2026-12-17_c595-cloze-head-temp/README.md) | C595 文本输出头标定的温度校准（C594 续）：控制 logit 尺度并检验训练健康 | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C594](../../../experiments/2026-12-17_c594-cloze-head-recalibrated/README.md) | C594 周期性文本输出头重标定（C593b 续）：跟踪 decoder hidden 漂移… | 状态：COMPLETED | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [语义对齐][]、[Decoder 源消费][]、[读出/探针][] |
| 2026-12-17 | [C592](../../../experiments/2026-12-17_c592-cloze-stage-probe/README.md) | C592 固定词表 cloze 分级线性探针：源类别信息在输出头处断崖 | 状态：COMPLETED（westb4090/L0719… | [读出/探针][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 源消费][]、[训练/优化][] |

### 原 decoder-source.md（13 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C594](../../../experiments/2026-12-17_c594-cloze-head-recalibrated/README.md) | C594 周期性文本输出头重标定（C593b 续）：跟踪 decoder hidden 漂移… | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [语义对齐][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C591](../../../experiments/2026-12-17_c591-cloze-source-residual-train/README.md) | C591 可训练源条件 logit 残差（C590 对照：ridge_frozen →… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C590](../../../experiments/2026-12-17_c590-cloze-source-residual/README.md) | C590 源条件闭式 logit 残差（C589 固定词表 cloze）：首次跨过 decoder 源消费地板 | 状态：COMPLETED | — |
| 2026-12-17 | [C589](../../../experiments/2026-12-17_c589-fixed-cloze-protected-z/README.md) | C589 固定词表 source-necessary cloze × 保护帧 Z（decoder… | 状态：COMPLETED | — |
| 2026-12-16 | [C588](../../../experiments/2026-12-16_c588-source-swap-margin-c585/README.md) | C588 保护帧 Z + append + source-swap margin：强源身份信号下… | 状态：COMPLETED | [损失目标][]、[读出/探针][] |
| 2026-12-16 | [C587](../../../experiments/2026-12-16_c587-source-access-append-c585/README.md) | C587 保护帧 Z + decoder 直接 source 条件访问（append）：decoder… | 状态：COMPLETED | — |
| 2026-12-16 | [C586](../../../experiments/2026-12-16_c586-decoder-source-gate-c585/README.md) | C586 decoder 源消费门（C585 保护帧 Z 上）：100 步复现 + 只读… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [动力学/Flow][]、[训练/优化][] |
| 2026-12-16 | [C573](../../../experiments/2026-12-16_c573-snc-count-v2/README.md) | C573 SNC 计数 v2：增量双 seed 复现（+.71 / +1.19 nat，246 目标… | 状态：机制增量成立、不可转默认 | [读出/探针][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 输出][]、[训练/优化][] |
| 2026-12-16 | [C569](../../../experiments/2026-12-16_c569-snc-text-scope-ab-100/README.md) | C569：冻结图像/shared 后，SNC 增强源×词选择性；全词表 argmax 改善但 count3… | 状态：MECHANISM_STRONG / PARTIAL_SOURCE_FOLLOWING /… | — |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Encoder/主干][]、[数据/评测][] |

### 原 dynamics-flow-action.md（4 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C581](../../../experiments/2026-12-16_c581-flow-stage-precheck-c579/README.md) | C581 S1/S2 轨迹预算 · 现有 Flow 阶段 200 步最短预检 | — | [训练/优化][] |
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-16 | [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | C575 轨迹预算与“黎曼优势”证伪：深度收敛，但 CE/几何选择无确认收益 | 裁决：在这个 Flow 训练来源未证实的 velocity 基线上，数值截断随步数下降… | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-16 | [C556](../../../experiments/2026-12-16_c556-dz-inverse-dynamics-ab/README.md) | C556 Δz 逆动力学 A/B：完成，机制门未通过（仅限本短训配方） | 当前状态：三臂各 100 optimizer steps 已完成 | — |

### 原 encoder-trunk-pooling.md（15 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C584](../../../experiments/2026-12-16_c584-supervised-content-coordinate-100/README.md) | C584 监督内容坐标保护：前端均值→教师帧的线性帧 + head 行空间 + pooled_protect | 状态：脚本与离线标定已完成，等待主机运行 | [语义对齐][] |
| 2026-12-16 | [C564](../../../experiments/2026-12-16_c564-pooler-distill-100/README.md) | C564 教师注意力池化蒸馏：用逐 token 稠密目标修"池化 −40%" | 状态：已实现、待跑（2026-12-16 14:0x） | [损失目标][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-unmasked-pooled-tap-100/README.md) | C562 未掩码池化 tap（§2.2.172）：机制前提无效，clean-vs-clean 重复臂 | 状态：已完成并核验（EXIT=0、100 步；2026-12-16 13:28 生成确定性汇总） | [数据/评测][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-16 | [C560](../../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | C560 pooled tap 一致性（100 步双臂）：先修仪器，再判机制 | 状态：已预注册、脚本就绪、待跑（2026-12-16 11:3x） | [数据/评测][] |
| 2026-12-16 | [C558](../../../experiments/2026-12-16_c558-text-pr-guard-200/README.md) | C558 文本侧池化 PR 守卫（200 步）：反塌缩单变量臂（standby） | 状态：已预注册、脚本就绪 | [反塌缩/几何][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [记忆/矩][]、[损失目标][] |
| 2026-12-16 | [C552](../../../experiments/2026-12-16_c552-shared-adapter-100/README.md) | C552 共享学习式适配器（§2.2.169）：单臂 × 100 步 | 状态：已预注册、脚本就绪、与 C550/C551 一起排队 | — |
| 2026-12-16 | [C549](../../../experiments/2026-12-16_c549-closed-form-cap4096-200/README.md) | C549 闭式 adapter 的样本量臂（capacity 4096，200 步） | 状态：已预注册，仅在 C547 的 G0（含 G3 机制生效）通过后启动 | — |
| 2026-12-16 | [C547](../../../experiments/2026-12-16_c547-closed-form-adapter-100/README.md) | C547 闭式 adapter（§2.2.16-c42 / 9k 已有能力）：单变量 100 步 | — | — |
| 2026-12-16 | [C544](../../../experiments/2026-12-16_c544-np-pool-pressure-100/README.md) | C544 池化对齐压力 0.05 → 0.5（单变量，100 步） | 状态：已预注册、队列中（2026-12-16 04:20 起每 20 s… | [语义对齐][] |
| 2026-12-16 | [C543](../../../experiments/2026-12-16_c543-frontend-unfrozen-100/README.md) | C543：前端解冻 100 步（§6y.22 预注册门） | — | — |
| 2026-12-16 | [C541](../../../experiments/2026-12-16_c541-stream-frame-100/README.md) | C541 流式最小二乘 pooled 帧（§2.2.155）：100 步 A/B | 状态：已实现、CPU 冒烟通过、排队等主机 | [语义对齐][] |
| 2026-12-16 | [C540](../../../experiments/2026-12-16_c540-pooled-frame-100/README.md) | C540 学习式 pooled 帧（§2.2.154）：100 步 A/B | 状态：关闭（未开跑）——§2.2.155 P1 判定该终点不可达，预算转 C541（流式最小二乘帧） | [语义对齐][] |

### 原 loss-objective.md（10 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-16 | [C588](../../../experiments/2026-12-16_c588-source-swap-margin-c585/README.md) | C588 保护帧 Z + append + source-swap margin：强源身份信号下… | 状态：COMPLETED | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-16 | [C577](../../../experiments/2026-12-16_c577-topic-hardneg-margin/README.md) | C577：同主题难负例的细粒度局部次序 | 状态：已完成（2026-12-16 20:20）：阴性，主机制与联合门禁失败，停止本 hinge… | [数据/评测][] |
| 2026-12-16 | [C565](../../../experiments/2026-12-16_c565-frame-lambda-anchor/README.md) | C565 帧的正则化、教师锚定与 Z 的秩：.35 → .43 / .60，瓶颈是 256 维 | 状态：离线部分已完成 | [语义对齐][] |
| 2026-12-16 | [C564](../../../experiments/2026-12-16_c564-pooler-distill-100/README.md) | C564 教师注意力池化蒸馏：用逐 token 稠密目标修"池化 −40%" | 状态：已实现、待跑（2026-12-16 14:0x） | [Encoder/主干][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-16 | [C551](../../../experiments/2026-12-16_c551-joint-paired-weight-100/README.md) | C551 联合 Gram + 配对项加权（§2.2.167）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C550 之后 | — |
| 2026-12-16 | [C550](../../../experiments/2026-12-16_c550-joint-gram-100/README.md) | C550 联合 Gram 关系度量（§2.2.164）：单臂 × 100 步 | 状态：已预注册、脚本就绪、队列中 | — |
| 2026-12-16 | [C546](../../../experiments/2026-12-16_c546-relational-metric-100/README.md) | C546 关系度量蒸馏（§2.2.159）：两点剂量臂 × 100 步 | 状态：已预注册、脚本就绪、队列中（2026-12-16 05:50 起；单臂 B_rm50… | — |

### 原 memory-moments.md（2 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [损失目标][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [损失目标][]、[Encoder/主干][] |

### 原 normalization-scaling.md（4 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C599](../../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md) | C599 输出头标定的原空间中心化岭回归（C598 续）：去掉逐维标准化的 1/sd 放大 | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C598](../../../experiments/2026-12-17_c598-cloze-head-holdtemp/README.md) | C598 输出头标定的真留出温度校准（C597 续）：在不交 train 留出集联合选 λ 与 τ | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C595](../../../experiments/2026-12-17_c595-cloze-head-temp/README.md) | C595 文本输出头标定的温度校准（C594 续）：控制 logit 尺度并检验训练健康 | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |

### 原 readout-probe.md（14 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C599](../../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md) | C599 输出头标定的原空间中心化岭回归（C598 续）：去掉逐维标准化的 1/sd 放大 | 状态：COMPLETED | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-17 | [C598](../../../experiments/2026-12-17_c598-cloze-head-holdtemp/README.md) | C598 输出头标定的真留出温度校准（C597 续）：在不交 train 留出集联合选 λ 与 τ | 状态：COMPLETED | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-17 | [C597](../../../experiments/2026-12-17_c597-cloze-head-augcal/README.md) | C597 输出头标定的增强分布匹配（C596 续）：标定/重标定包含水平翻转副本 | 状态：COMPLETED | [Decoder 输出][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [归一化/尺度][]、[损失目标][]、[Decoder 输出][] |
| 2026-12-17 | [C595](../../../experiments/2026-12-17_c595-cloze-head-temp/README.md) | C595 文本输出头标定的温度校准（C594 续）：控制 logit 尺度并检验训练健康 | 状态：COMPLETED | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-17 | [C594](../../../experiments/2026-12-17_c594-cloze-head-recalibrated/README.md) | C594 周期性文本输出头重标定（C593b 续）：跟踪 decoder hidden 漂移… | 状态：COMPLETED | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [语义对齐][]、[Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-17 | [C592](../../../experiments/2026-12-17_c592-cloze-stage-probe/README.md) | C592 固定词表 cloze 分级线性探针：源类别信息在输出头处断崖 | 状态：COMPLETED（westb4090/L0719… | [Decoder 输出][] |
| 2026-12-17 | [C591](../../../experiments/2026-12-17_c591-cloze-source-residual-train/README.md) | C591 可训练源条件 logit 残差（C590 对照：ridge_frozen →… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-16 | [C588](../../../experiments/2026-12-16_c588-source-swap-margin-c585/README.md) | C588 保护帧 Z + append + source-swap margin：强源身份信号下… | 状态：COMPLETED | [Decoder 源消费][]、[损失目标][] |
| 2026-12-16 | [C586](../../../experiments/2026-12-16_c586-decoder-source-gate-c585/README.md) | C586 decoder 源消费门（C585 保护帧 Z 上）：100 步复现 + 只读… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-16 | [C585](../../../experiments/2026-12-16_c585-supervised-content-coordinate-16k-100/README.md) | C585 监督内容坐标保护（16k 标定）：同一线性帧 + protect，标定行数 4096→16384 | 状态：COMPLETED（100 步，EXIT=0，2026-12-16 23:23 导出） | [语义对齐][] |
| 2026-12-16 | [C573](../../../experiments/2026-12-16_c573-snc-count-v2/README.md) | C573 SNC 计数 v2：增量双 seed 复现（+.71 / +1.19 nat，246 目标… | 状态：机制增量成立、不可转默认 | [Decoder 源消费][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[损失目标][]、[Encoder/主干][] |

### 原 region-grounding.md（1 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C184](../../../experiments/2026-12-16_c184-phrase-region-candidates/README.md) | §2.2.184 G0：指称安全的 phrase→region 候选辨识性（只读，预注册） | 状态：标注侧预注册完成 | — |

### 原 training-optimizer.md（5 条）

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [C581](../../../experiments/2026-12-16_c581-flow-stage-precheck-c579/README.md) | C581 S1/S2 轨迹预算 · 现有 Flow 阶段 200 步最短预检 | — | [动力学/Flow][] |
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [Decoder 源消费][]、[动力学/Flow][] |
| 2026-12-16 | [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | C575 轨迹预算与“黎曼优势”证伪：深度收敛，但 CE/几何选择无确认收益 | 裁决：在这个 Flow 训练来源未证实的 velocity 基线上，数值截断随步数下降… | [反塌缩/几何][]、[动力学/Flow][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-16 | [C559](../../../experiments/2026-12-16_c559-batch4-passes-100/README.md) | C559 四倍过样本（B=4 / g=4，100 步）：检验"passes 假说" | 状态：已预注册、脚本就绪、暂停排队（2026-12-16 11:2x：program-status… | — |
