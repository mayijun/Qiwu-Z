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

### 2.5 2026-12-21 C812 预注册长程联合门停止项（不等于关闭 WC-RTA 机制或所有反塌缩秩门）

- **停止 C812 预注册的“WC-RTA shared-only `soft32_rho2` + cap1.95/0 hard × seed44/43，C749 s600→s1800 fresh stream（skip=2400，B=1/g=4）”四臂联合门问题**：权威裁决 `c812_joint_gate_fail`，且 `cap_seed_mixed_or_inconclusive`；不得在同一冻结包上追跑、加 seed/加臂、加长训练、调 G4 阈值，或事后把 `pr_img≥25`/`ratio≥0.80` 改成 μ-only 门后重判。
- **不要扩大解释**：(1) 不关闭 WC-RTA 机制本身——C797/C807/C808 在 step600 的可预测分量联合门两 seed PASS，C812 检验的是 step1800 + fresh stream 的长程条件；(2) 不把 G4 全空间有效秩门永久判为错误——C819 的 μ/r 归因仅覆盖 s44 两臂且为 post-hoc 描述，其“对可预测 μ 设秩地板”的候选必须先有数学推导（残差收缩在何种意义上是架构目标所预期/所不预期）、Lean 核心命题与新预注册；(3) 本实验没有 WC-RTA-off 的 1800 步长程臂，不能把图像秩收缩因果归于 WC-RTA、fresh stream 或续训长度中的任一单一因素；(4) cap1.95 既未被证明必需也未被证明不必需，生产默认仍为 `0.0/hard`，WC-RTA 仍为 opt-in。
- 证据：[C812 README](../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md)、[verdict.json](../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/raw/verdict.json)、[C819 README](../../experiments/2026-12-21_c819-c812-predictable-residual-attribution/README.md)。

### 2.6 2026-12-22 C817 pooled CG-RC / CG-FCL-C 同冻结包探针停止项（不关闭 CG-MCE Stage B2，也不关闭新条件变量路线）

- **停止在 C817 同一 C780/C783/C782 冻结包、同一 ψ 特征表、同一 cal256 阈值（θ0=.02、θ5=.027515/.028750）、同一 seeds/估计量（加性 RBF-KRR、standardized ridge、RFF）、同一保守分母（2880）与 R1–R13 冻结口径下，继续修补、调参、换估计量、加 seed 或改门重跑 pooled CG-RC 与 CG-FCL-C**：权威 Stage B 裁决 `context_conditional_fiber_all_negative`、`selection=null`（result SHA256 `f0ed5584…0cda5`）。CG-RC 死在 G_C3（`eta_res_q=.24743>.20`、q/unweighted `.8854>.5`）与 G_C4（三估计量符号冲突：KRR `+.09446`、ridge `−2.70310`、RFF `+.07250`）；CG-FCL-C 另死在 G_C2（残差移除 KL 中位数 `.22144>.05`）及同一 G_C3/G_C4。G_C0/G_C1/G_C5/G_C6 虽 PASS 且 Holm `p_holm=.0009995` 显著，但按冻结 R4 Holm 仅作多重性报告，不替代两 ckpt 全部适用硬门；共享 p 也不是两个独立复现证据。
- **不要扩大解释**：(1) 不关闭 **CG-MCE token 级 Stage B2**——它在 C817 中为 `pending_stage_b2`，需独立 token 校准协议（Flickr val1000 行 `[768,1000)` 编辑样本或 C782/C783 未使用改写对）与**另一次用户批准**；C821/C822 是 CG-MCE-M 训练超参校准/端到端草案，不替代 Stage B2。(2) 不关闭“引入新条件变量后的条件 fiber/残差几何”路线——重开仍须新数学推导（`math/dev.md` 新 §）、Lean 核心命题 build 通过、新冻结探针与新预注册；本停止项与 §2.4（C813）并列但不互相替代。(3) 本结果不授权任何生产代码、默认值或训练集成变更，也不改写 C812/C813/C819 裁决。
- 证据：[C817 README](../../experiments/2026-12-21_c817-context-conditional-fiber-probe/README.md)、[result.json](../../experiments/2026-12-21_c817-context-conditional-fiber-probe/raw/probe/result.json)、[preregistration.json `amendments[0]`](../../experiments/2026-12-21_c817-context-conditional-fiber-probe/preregistration.json)、[归档 §2.2.265](../../math/archive.md#sec-2.2.265)。

### 2.7 2026-12-22 C849 BL-TCA / C852 OBDC / C854 E-OBDC / C858 BSP-E-OBDC / C860 CAS-BSP 当前定义停止项（不关闭“保留全 d TGC-RTA 语义锚 + 有界私有项”、块保持/参数解耦与私有幅度校准新路线）

- **停止 BL-TCA §2.2.278、OBDC §2.2.279 与 E-OBDC §2.2.280 当前 100 步定义**：C849（BL-TCA 替换 TGC-RTA）G0/G1 PASS、G2 语义非劣 FAIL（val256 raw mean `.4414→.3340`、centered `.4492→.3516`）、G3 固定目标 FAIL（shared `.61445→.69816`、private ridge `.55467→.58710`）；C852（OBDC 替换 TGC-RTA）G0/G1 PASS、G2 语义 FAIL（val raw mean `.4395→.0977`、centered `.4629→.1074`；train256 `.4727→.1055`/`.4707→.1074`）、G3 shared fixed loss FAIL（`.6110→.8455`，+38.4% 变差），private fixed Q_p 虽相对 -76.8% 但绝对仍为 image `5.23×`/text `1.77×` 零输出基线且 cos 下降；**C854（E-OBDC 等权欧氏替换）G0/G1/G2 PASS、G3 FAIL**（val raw mean `.4395→.3965`、centered `.4531→.4160` 语义恢复；G3 Euclidean shared mean `.11676→.12209` 变差 +4.56%、image `.11268→.12546` +11.34% 超 1.05x、text -1.75%；private 相对 -84.66% 但绝对 rel_zero image `2.695×`/text `1.544×`/mean `2.120×` >1.0/0.95 零输出门，cos `.373/.208` 低于 ctrl）；不得在这些冻结定义上扩 200/seed、调 λ_p/α/γ/权重/基/operator/门，或换名重试。
- **不要扩大解释**：(1) 不关闭“保留全 d TGC-RTA 语义锚 + 私有可预测项”路线，但私有项必须有界/不主导并给出语义非劣证明；(2) 不把 C852 失败归因于固定正交分块/Z 梯度正交本身，也不能单归因于参数级耦合（C852 未在 step100 审计参数梯度/块外 Jacobian；C851 仅初始化 1-step 6 张量参数余弦记录）；C854 证明移除 α/λ 等权欧氏可消除 C852 的 private 主导（占比 82.8→12.5%）并恢复语义非劣/健康，但 held-out shared 略差、private 仍差于零基线且 source zeroattn delta 转负，不能把 C854 当作成功或把 C852 崩坏单一归因；(3) OBDC 的 α 归一化使 private 占 OBDC part 82.8%→74.8%、part 末 10 步仍约 ctrl 的 11.6 倍，尺度/权重假设已由 §2.2.280 E-OBDC 独立检验但 G3 未过；任何后续目标/门改动须新数学/Lean 提案后再独立预注册，不得直接改默认或调参重跑。
- 证据：[C849 README](../../experiments/2026-12-22_c849-bltca-100-pilot/README.md)、[C852 README](../../experiments/2026-12-22_c852-obdc-100-pilot/README.md)、[C854 README](../../experiments/2026-12-22_c854-eobdc-100-pilot/README.md)、[§2.2.278](../../math/archive.md#sec-2.2.278)、[§2.2.279](../../math/dev.md#sec-2.2.279)、[§2.2.280](../../math/dev.md#sec-2.2.280)。

- **停止 BSP-E-OBDC §2.2.282 当前 100 步定义（C858，冻结内名 C857）**：C858 两臂 pilot G0/G1 PASS、G2/G3 FAIL 按预注册停 100——G2 语义非劣 FAIL（val256 raw mean `.4141→.3320` -8.20pp、centered `.4395→.3887` -5.08pp，要求 ≥ctrl−5pp；绝对门/own-minus-other `.311/.338`/train256 `.385/.412` 均过）；G3 shared 全过（欧氏 fixed mean `.116721→.116386` +0.29% 改善、image +0.86%≤1.05×、text -1.34%）、source 新 zeroattn 门 PASS（`+.08422` vs ctrl `+.08764`，修复 C854 `-.10488`），但 private 绝对 rel_zero image `3.384`/text `1.723`/mean `2.554` 未达 <1.0/≤.95（比 C854 `2.695/1.544/2.12` 更差；private cos `.336/.208`）。不得扩 200/seed、不得调 α/λ/γ/权重/基/operator/门、不得换名重试当前 BSP-E-OBDC 定义。
- **不要扩大解释**：(1) 不关闭块保持/双查询参数解耦方向——C858 已实证其可修复 C854 的 shared 固定目标退化并恢复 decoder source 消费；(2) 不把 private 绝对失败简单归因于参数耦合（独立 query/解耦后 private 绝对 rel_zero 仍 >1，且比 C854 略差；train private cos `.50/.40` vs val `.34/.21` 提示泛化/目标几何边界）；(3) 语义 top1 非劣失败需与新候选一起用只读诊断/数学区分 109 维 shared 容量、z 全 256 读出中的私有块噪声与探针/seed 影响，不得事后改门或放宽预注册。
- 证据：[C856 README](../../experiments/2026-12-22_c856-bsp-sap-optin-smoke/README.md)、[C858 README](../../experiments/2026-12-22_c858-bsp-eobdc-100-pilot/README.md)、[verdict.json](../../experiments/2026-12-22_c858-bsp-eobdc-100-pilot/raw/verdict.json)、[DEV §2.2.282](../../math/dev.md#sec-2.2.282)。

- **停止 CAS-BSP §2.2.283 当前 100 步定义（C860）**：C860 两臂 pilot `pilot_fail_stop_100`（G1 20/20 PASS；G2 FAIL：val256 ctrl raw/centered `.4277/.4531` vs cas `.3574/.4004`，-7.03pp/-5.27pp 未过 5pp 非劣；source zeroattn ctrl `-.04058`/cas `-.01459` 均负，C858 同 ctrl 为 `+.08764`；G3 FAIL：shared fixed mean `.118333→.119376` +0.88% 超 ≤1.00×，private 相对 `.136032→.009634` -92.92%、绝对 rel_zero image `.97228`/text `.98869` 首次均<1 但 mean `.98049` 未达 ≤.95，private cos `.174/.111` 低于 C858 `.336/.208`；G0 官方 FAIL 仅审计脚本把 10 个 shrink buffer 计入 `bsp_param_count=396810`（真 trainable 396800）及 bf16 ckpt 与 OLS 1e-4 绝对容差不兼容，非配置失败）。不得在该 CAS 定义上调 warmup/window/floor/门/基/operator/权重、扩 200/seed 或换名重试。
- **不要扩大解释**：(1) 不关闭“训练因果标量幅度校准”方向本身——C860 实证其把 private 相对 fixed target loss 改善从 C858 的 -81.1% 提到 -92.9%，并首次让单模态绝对 rel_zero <1（`.972/.989`），且结构/统计/解耦审计通过（除审计容差缺陷）；(2) 崩溃/不足的新机制证据是校准与学习的耦合：`z=Q_s y_s+Q_p(s y_p^raw)` 令私有分支梯度含因子 s，warmup 后 s≈.020/.013 将私有梯度压小 50–100×，private cos 从 `.336/.208` 降到 `.174/.111`；静态 OLS 最优（Lean 已证固定 raw 预测）不等于在线训练可学性；(3) 失败还表明语义非劣与 source zeroattn 稳定性跨 run 仍未解决，不能把问题单归因于 private 幅度或简单放宽门；(4) 重开须新数学/Lean 提案处理校准—梯度解耦、语义 shared 锚/全 z 几何、source 稳定性与审计脚本修正，后再新预注册。
- 证据：[C859 README](../../experiments/2026-12-22_c859-cas-bsp-optin-smoke/README.md)、[C860 README](../../experiments/2026-12-22_c860-cas-bsp-100-pilot/README.md)、[verdict.json](../../experiments/2026-12-22_c860-cas-bsp-100-pilot/raw/verdict.json)、[DEV §2.2.283](../../math/dev.md#sec-2.2.283)。
