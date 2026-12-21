# 已关闭方向与停止清单（原 §2）

> 本清单整合 2026-12-09 的暂停清单与 2026-12-16 的读数关闭项。除非出现新的数学前提、不同统计单位或新证据，不要换名重试。
> 归档日期：2026-12-17；原 `Experiments.md` §2 内容原样搬迁，锚点 `plan-2026-12-09` 保留。

<a id="plan-2026-12-09"></a>
### 2.1 2026-12-09 方案调整（先区分更新失效与泛化失效）

C94–C106 后，所测配对、同图多 caption、文本 CE 相对尺度、other-source logit margin、等权序列均值 PR 与随机选句均未形成可迁移配对收益；AdamW8bit 与 fp32 AdamW 一步差异也不足以解释问题。因此：

1. **P0：只读更新轨迹，不先改优化器。** 后续审计见 [C106](../../experiments/2026-12-09_c106-optimizer-update/README.md)/[C108](../../experiments/2026-12-09_c108-optimizer-update-windows/README.md)/[C109](../../experiments/2026-12-09_c109-loss-path-attribution/README.md)/[C123](../../experiments/2026-12-09_c123-adam-component/README.md)：不支持“持续实际 Adam 反向更新/动量损坏”；停止动量/GRL/投影干预线。
2. **P1：固定小集合的“可优化性—泛化”分诊。** 固定 16 对验收必须同时报告 own CE、margin、top1、off-diagonal/all-cell 与未见流；不能把 own CE 下降当身份记忆或“只差泛化”。
3. **评价协议先于新训练。** 检索保留 any-caption 口径与图像簇 bootstrap；CE32/source16 至少两窗口并固定 valid/decoder 精度；region 比较使用相同 query/候选/donor 配对差值。
4. **明确暂停。** 不扫描 C96 文本权重、C100 margin/权重、C103 r/w、C105 caption 采样、C111 K/权重/detach、C114 M̄、C115 rotated offset/lr/步数/seed、C117 δ/层/lr；不简单延长或扩大 B；不直接最大化 pooled \(C_{IT}\)/Frobenius/nuclear；不重启普通 pooled/no-mask 教师蒸馏；不依据小样本审计做全量数据重排/清洗。
5. **反塌缩与配对分开验收。** 单一训练前缀低 PR 不等于 held-out 泛化失败；C119/C121 的精度修复不等同反塌缩改善或严格 PSD；EMA/W/B 只作只读诊断；C153/C158/C159 等不授权新增谱/压缩/不变性目标。

### 2.2 2026-12-16 读数与结构侧关闭项

- **不要再用 raw/identity 当唯一门禁**：验收同时报 `procrustes + cca_k(n≥2k) + null + 同模态天花板`；帧证书必须报支撑秩与 split-half 稳定性；帧只作逐 ckpt 事后标定的 non-trainable 接口缓冲，不得写入损失。
- **不再把 pooled 教师/词目标/锚 CE 当对齐主线**：池化级词目标族（单字、类平衡、参考偏置、多词、双边锚 CE）、普通 pooled 教师蒸馏、闭式 adapter/adapter 权重路线、共享槽位、中心化 pooled 共同目标均已按预注册关闭或收束。
- **不再改 shared core 的随机化/单调结构押注**：pre-core 帧（内部换基）、全 core 解冻、冻结 projection 只训 head、frontend→Z 零初始化旁路、SSM 段缩放/固定池化路线均已阴性；若重开共享主干公共坐标，先针对 SSM 段提新结构 + 数学/Lean + 新预注册。
- **不再用 CE/margin 族补 decoder 源使用**：source-swap margin、source-necessary CE、直连 source token、token 级源损失（`NO_TOKEN_STRATUM`）、C562 计数直连等均未建立样本特异内容；C583 进一步表明冻结 reader/encoder 的 decoder-only donor-answer CE 不仅无增益，还坍缩为答案先验/方向捷径且代价不降（3.88× 梯度、cross_txt +.081），关闭 decoder-only 隔离路线；下一步是输入表示/实例级监督/匹配 tap 的消费者门，不是继续调权重。
- **不再重复帧/尺度伪修复**：低秩化/一致性正则/白化/CCLS 之外的经验性调参；跨 ckpt 复用帧；开放集帧推断；把闭集判帧分数当唯一门禁；把教师 pooler 确定性接入说成 encoder 已学会对齐。
- **不再做未过 G1–G5 的新模态路由/槽位实现**：详见 [实现假设 §4.6](hypotheses.md#multimodal-extension-hypotheses)；候选 A/B/C 在通过固定集、held-out、token 反塌缩与 B=1/g=4 前不得接默认/接回 encoder。

### 2.3 2026-12-18 C676 SAP+RTA 精确配方停止项（不等于永久关闭注意力池化）

- **停止 C676 预注册的精确单臂配方**：SAP（冻结 SigLIP2 hidden 单查询无 value-proj 注意力池化语义 token + 零和残差 `z=m+r`）+ C675 RTA（`raw_teacher_mean_weight=1.0`、`teacher_global_token=1`）+ M4 gate=1.0 unbounded decoder、`semantic_pool_lr_scale=10.0`、seed42/100 步/B=1/g=4。裁决 `semantic_fail`：G0/G2/G3 PASS（eval512 raw token own−matched/random margin `.31/.43` CI 正；mean-dominance ratio 从 C675 `.00377/.00712` 修到 `.0391/.0317` 过阈），但 G1（eval256 raw `.0469/.0273`、centered `.1875/.1563` 远低于 `.20/.35` 门）与 G4（source512 ΔCE `+.0605` CI 跨 0）FAIL。按预注册不扫 lr/λ/权重/seed/步数、不扩 B、不加长、不把 `semantic_pool_token` 转默认。
- **不要扩大解释为「注意力池化/均值—残差因子化永久无效」**：G2/G3 的正向结构信号（token 绑定强、共模能量从 `.996/.987` 降到 `.614/.749`）说明该结构确实改变了均值通道；被关闭的是「在 400 样本/100 步内仅靠 RTA 均值回归 + 单查询池化即可获得 pooled 语义检索」这一具体假设。重开需要新的只读诊断（RTA train cos↔eval256 retrieval 分离、token binding↔pooled semantics 分离、source512 宽 CI 方差来源）、新数学命题与 Lean 证明、新预注册；不得换名重扫本轮已固定的超参网格。证据：[C676 README](../../experiments/2026-12-18_c676-sap-semantic-pool/README.md)、[verdict_c676.json](../../experiments/2026-12-18_c676-sap-semantic-pool/raw/verdict_c676.json)、[DEV §2.2.227](../../math/dev.md#sec-2.2.227)。

### 2.4 2026-12-21 C813 PG-fiber 同构造目标调参停止项（不等于关闭条件扩充后的可预测性几何）

- **停止在 C813 冻结数据与 fiber 构造上继续修补 PG-JS / PG-FCL / PG-DO**：不得仅通过调整温度、RFF 宽度、KRR/CCA 正则、bootstrap/seed、阈值、G 网格、候选权重或更换相似估计器来重跑同一假设；也不得把其中任一候选直接实现为训练损失。C813 预注册 M1–M6 全量探针裁决为 `pg_fiber_all_candidates_negative`：三候选均有 P0+P1 统计信号，但未同时通过泄漏削减、残差中立、稳健性/小样本与几何门。
- **不要扩大解释为「所有 fiber / 分布几何 / 非线性可预测性目标永久无效」**：被关闭的是“仅使用同图多 caption 构造的 C749/C753 冻结特征，在当前 PG-JS/PG-FCL/PG-DO 候选与固定阈值内找到可训练联合目标”这一具体路线。若要重开，必须引入新的条件变量或统计单位（如编辑操作、mask/同模态上下文、未来真实动作数据、跨时间轨迹），形成新数学提案、Lean 核心命题、新冻结探针与新预注册；C812 的端到端 WC-RTA 联合门是独立证据线，不受本停止项改写。
- 证据：[C813 README](../../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md)、[result.json](../../experiments/2026-12-21_c813-pg-fiber-joint-probe/raw/probe/result.json)、[DEV §2.2.262](../../math/dev.md#sec-2.2.262)。
