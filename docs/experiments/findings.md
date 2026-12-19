# 高价值发现（现行压缩版）

> **定位**：每次新实验前与 [current-status.md](current-status.md)、[closed-directions.md](closed-directions.md) 一起读。只收跨实验或强单点、能改变方向 / 仪器 / 门禁 / 假设的发现；每条只留「结论 + 证据入口 + 边界/决策」，不复制协议与原始读数。
> **归档**：拆分前的完整发现原表在 [archive/findings-full.md](archive/findings-full.md)；原始数字留在对应实验 `README.md` / `raw/`。
> **更新**：2026-12-19 12:22（C709 v2 PSCO/Flow 单臂 G0–G3 PASS、both 臂 G1 FAIL，`partial_pass:psco,flow`，见 A8；C707 三 seed 长步证据见 A4）。

## A. 当前主线（2026-12-16 ~ 2026-12-19）

### A1. 语义对齐、坐标保护与 decoder cross-attn

| 发现（压缩） | 证据入口 | 边界 / 决策 |
|---|---|---|
| **W_raw 坐标保持帧（C620/C621）**：非 QR 监督岭 `W_raw` 保护坐标 raw `.3438/.3242`、centered `.6797/.6562`，源消费 ΔCE +.02565 CI 正；C621 seed43 复现语义。 | [C620](../../experiments/2026-12-17_c620-coordinate-frame-alignment/README.md)、[C621](../../experiments/2026-12-17_c621-coordinate-frame-seed43/README.md) | QR 丢跨模态坐标语义；单/双 seed、100 步、检索代理；不转默认。 |
| **冻结保护 head 前 96 行+bias（C623）**：raw `.71484/.75391`、centered `.71875/.74609`、源消费 ΔCE `+.04690` CI 正；C627–C629 跨 seed/200 步复现，C629 ΔCE `+.10053` CI 正。 | [C623](../../experiments/2026-12-17_c623-protected-head-freeze/README.md)、[C627](../../experiments/2026-12-17_c627-protected-head-freeze-seed43/README.md)、[C628](../../experiments/2026-12-17_c628-protected-head-freeze-200/README.md)、[C629](../../experiments/2026-12-17_c629-protected-head-freeze-200-seed43/README.md) | 冻结行失去适应；natural96 余量小；`freeze_protected_head` 为 opt-in，不转默认。 |
| **M4b pre-decoder cross-attn（C635）**：输出健康崩坏、G7 CI 跨 0，阴性。 | [C635](../../experiments/2026-12-17_c635-protected-head-freeze-pre-cross-attn/README.md) | 不采纳、不扫参。 |
| **300 步路径分解（C640）**：G1 CI 跨 0、G3 own CE 6.33>6.20；msg/h `.6607`、key 13.3，M4 承担源敏感但抬 own CE `.74 nat`。 | [C640](../../experiments/2026-12-17_c640-protected-head-freeze-300/README.md) | 不转默认；需约束 cross-attn 残差。 |
| **范数上界（C646/C647）**：消除 CE 伤害但 attention 覆盖坍缩（key 1.1、熵 .01–.02）。 | [C646](../../experiments/2026-12-17_c646-cross-attn-msg-cap/README.md)、[C647](../../experiments/2026-12-17_c647-cross-attn-softcap/README.md) | 源敏感坍缩主因是 attention 分配；不调参。 |
| **余弦 Q/K（C652）**：覆盖恢复（key 250/256、熵 .996）但 ΔCE≈0 ⇒ 瓶颈在 message 构造。 | [C652](../../experiments/2026-12-17_c652-cosine-source-attention/README.md) | 覆盖是必要非充分条件；默认 `none`。 |
| **固定线性增益 g=ρ（C653）与余弦+增益（C654）**：C653 行为门过但 msg/h `.349`、key 1.22；C654 覆盖健康但 msg/h `.302` 超预算。 | [C653](../../experiments/2026-12-17_c653-linear-source-gain/README.md)、[C654](../../experiments/2026-12-17_c654-cosine-linear-gain/README.md) | 不宣称 win、不转默认。 |
| **V RMSNorm + unit-Frobenius（C655）**：G0/G3–G7 PASS、G1/G2 FAIL；msg/h `.0477`、ΔCE 仅 `+.0019`、Jaccard 1.0 ⇒ 过度收缩。 | [C655](../../experiments/2026-12-17_c655-bounded-linear-gain/README.md) | 不调 g/归一化；瓶颈在 message 源内容。 |
| **保护读出同步旋转（C651）**：raw 坐标 FAIL，`no_effect`。 | [C651](../../experiments/2026-12-17_c651-sync-readout-rotation/README.md) | 默认保持 False。 |

### A2. Decoder 源消费线（C586–C622）

- **C586–C589 阴性**：decoder 用 reader 消息但忽略 own/other 身份；CE 优化压掉 source，需源条件结构/先验去偏。证据：[C586](../../experiments/2026-12-16_c586-decoder-source-gate-c585/README.md)、[C589](../../experiments/2026-12-17_c589-fixed-cloze-protected-z/README.md)。
- **C590–C592 断崖定位**：信息在 reader 已有，丢在 decoder hidden 压缩与 head 方向失配，不是 reader/Z 宽度。证据：[C590](../../experiments/2026-12-17_c590-cloze-source-residual/README.md)、[C592](../../experiments/2026-12-17_c592-cloze-stage-probe/README.md)。
- **C593b–C599 输出头标定**：中心化原空间岭回归 + 留出 CE 选 λ + 周期重标定首次稳定过门（C599 val top1 .5208/CE 2.5549）。证据：[C599](../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md)。
- **C600/C601 共训塌缩与自然缺口**：CE-only 共训共享主干使 token PR/d `.1794→.0259`；自然 caption hidden 源差仅 .00557 ⇒ 首要缺口是 reader/decoder hidden 源保真。证据：[C600](../../experiments/2026-12-17_c600-cloze-unfreeze-shared/README.md)、[C601](../../experiments/2026-12-17_c601-natural-head-probe/README.md)。
- **C603–C605**：仅 residual/调 lr/margin 不够。证据：[C603](../../experiments/2026-12-17_c603-natural-source-skip/README.md)、[C605](../../experiments/2026-12-17_c605-natural-head-lr/README.md)。
- **C612–C618 M4 cross-attn 线**：C614 去 skip 首次自然 caption 源消费正结果（ΔCE `+.06064` CI 正）；C616 固定 unit gate；C617/C618 跨 seed 复现；student Z 语义仍近 chance。证据：[C614](../../experiments/2026-12-17_c614-natural-crosstn-noskip/README.md)、[C618](../../experiments/2026-12-17_c618-natural-crosstn-seed44-256/README.md)。
- **C622 200 步**：G0/G1/G2/G4/G5 PASS，G3 32 对 top1 `.1425` 窄 FAIL。证据：[C622](../../experiments/2026-12-17_c622-wraw-200step/README.md)。

### A3. 反塌缩、共训与 EMA 守卫（C606–C611, C630, C639）

- **C606–C609**：C606 共训 + token PR 铰链全门 PASS；C608 窗口总协方差 G4 FAIL；C609 图像均值 FIFO PR 守卫后全门 PASS（token PR/d .1283）。证据：[C606](../../experiments/2026-12-17_c606-cloze-unfreeze-prguard/README.md)、[C609](../../experiments/2026-12-17_c609-cloze-mean-pr/README.md)。
- **C610/C611**：200 步 + pre/post-refit 全门 PASS，但周期闭式重标定仍是高读数主要来源。证据：[C611](../../experiments/2026-12-17_c611-cloze-mean-pr-200b/README.md)。
- **C630/C639 EMA**：C630 合成冷启动优、长轨迹不等价；C639 自然 caption CE 稳健但 top1 方向相反 ⇒ 仅 DEV。证据：[C630](../../experiments/2026-12-17_c630-c625-cotrain-adaptive-fifo/README.md)、[C639](../../experiments/2026-12-17_c639-c638-ema-natural-multiseed/README.md)。
- **C657 FIFO 标定教训**：过高的 mean-PR target 会主导尖峰；target 必须低于自然轨迹，权重只作灾变底线。证据：[C657](../../experiments/2026-12-17_c657-icb-protection-off/README.md)。

### A4. ICB、去共模与 SAP decoder 修复（C657–C707）

| 发现（压缩） | 证据入口 | 边界 / 决策 |
|---|---|---|
| **C657–C659 protection-off + ICB**：C658 定位 rank0 丢弃文本头；C659 rank16 恢复几何但 G0/G1/G2/G4 FAIL ⇒ 几何健康不等于对齐。 | [C657](../../experiments/2026-12-17_c657-icb-protection-off/README.md)、[C658](../../experiments/2026-12-18_c658-collapse-decomposition/README.md)、[C659](../../experiments/2026-12-18_c659-head-restored-icb/README.md) | 单 seed/100 步；不转默认。 |
| **C660–C661 donor provenance**：detached FIFO bank 旧权重 donor 是漂移捷径；改当代重编码后 margin 消失，ICB 目标近均匀下界。 | [C660](../../experiments/2026-12-18_c660-icb-gap-diagnosis/README.md)、[C661](../../experiments/2026-12-18_c661-contemporary-donor-icb/README.md) | 不把训练 margin 当对齐证据。 |
| **C662–C664 共模与 CE 塌缩**：raw token 全局均值占能量 98–99.7%；中心化恢复 eval margin；CE 可无正 margin 降 log3。 | [C662](../../experiments/2026-12-18_c662-icb-scale-diagnosis/README.md)、[C664](../../experiments/2026-12-18_c664-common-mode-origin/README.md) | 不把中心化诊断当对齐证据。 |
| **C665/C669 结构去共模**：running-mean 去共模仍 `semantic_fail`（energy .94–.99、源效应≈0）。 | [C665](../../experiments/2026-12-18_c665-z-output-center/README.md)、[C669](../../experiments/2026-12-18_c669-fast-zcenter/README.md) | 不扫 W/步数/seed。 |
| **C666–C668 势垒/hinge²/源内容线**：G0 FAIL 或 source_content_fail；无结构去共模时换目标绕不开共模。 | [C666](../../experiments/2026-12-18_c666-mean-energy-barrier/README.md)、[C668](../../experiments/2026-12-18_c668-content-line/README.md) | 停止线。 |
| **C675 RTA raw-mean 教师回归**：ctrl G0 PASS 但 G1–G4 FAIL；RTA 主要拟合教师共模方向。 | [C675](../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | 不扫 λ/步数/seed。 |
| **C676 SAP 均值—残差 + RTA**：100 步 `semantic_fail`；token 绑定强≠pooled 语义，RTA grad 在 `semantic_pool` 弱（1.27 vs 12.37）。 | [C676](../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | 不转默认。 |
| **C683/C684 SAP stop-grad**：C683 100 步 `semantic_fail`（G4 PASS、raw i2t 窄失败）；C684 300 步 G0–G3 PASS、G4 FAIL（source512 std 1.48 CI 跨 0、natural96 CE/top1 6.461/.1225）。 | [C683](../../experiments/2026-12-18_c683-sap-rta-only-stopgrad/README.md)、[C684](../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | G4 失败后不直接加长或扫参。 |
| **C690–C692 诊断**：C690 全局校准漂移 + window robust（manifest eval=train 内容，overfit gap 不可检验）；C691 缩放 message α 1→0 使 own CE 6.519→5.725、ΔCE std 1.48→.036（`message_gain_cause`）；C692 msg/h .993、key 1.62、CE 税 −.794。 | [C690](../../experiments/2026-12-18_c690-source-calibration-diag/README.md)、[C691](../../experiments/2026-12-18_c691-source-message-scale-diag/README.md)、[C692](../../experiments/2026-12-19_c692-decoder-message-anatomy/README.md) | 只读诊断；α 仅推理期。 |
| **C693/C694 余弦+固定 g=ρ**：C693 G0–G4 PASS、G5 FAIL（msg/h .519、CE 税 −.288）；C694 qk-aware 探针确认覆盖健康（key 238.9、熵 .9873），失败仅 msg/h 与 CE 税。 | [C693](../../experiments/2026-12-19_c693-sap-cosine-linear-gain/README.md)、[C694](../../experiments/2026-12-19_c694-c693-qk-aware-path-split/README.md) | 不宣称 win、不调参。 |
| **C695 固定范数 K=out_std·d**：G4/G5 FAIL（msg/h 1.615、CE 税 −1.695、natural96 CE 7.556）⇒ 不约束谱增益且随维度增长。 | [C695](../../experiments/2026-12-19_c695-sap-bounded-out-proj/README.md) | 否定；不调 K/g/步数。 |
| **C696–C698 unit-Frobenius out_proj（WIN）**：三 seed（42/43/44）G0–G5 全 PASS；source512 ΔCE `+.0559/+.0473/+.0405`、natural96 CE `5.563/5.529/5.628`、msg/h `.1574/.1538/.1693`、CE 税 `+.0212/+.0331/+.0051`、key `249.1/246.7/252.7`。 | [C696](../../experiments/2026-12-19_c696-sap-bound-out-unit/README.md)、[C697](../../experiments/2026-12-19_c697-sap-bound-out-unit-seed43/README.md)、[C698](../../experiments/2026-12-19_c698-sap-bound-out-unit-seed44/README.md) | 300 步/B=1/g=4；不转默认。 |
| **C699 held-out val1k**：三 seed H0–H3 全 PASS；source512 ΔCE `+.0454/+.0414/+.0448`、natural96 CE/top1 `5.859/5.889/5.887` 与 `.1658/.1678/.1524`、msg/h `.1544/.1575/.1637`。 | [C699](../../experiments/2026-12-19_c699-heldout-val-eval/README.md) | 只读 val1k；语义弱代理；不证长训/更大规模。 |
| **C700/C702 step600 续训与 held-out**：C700 G0–G5 PASS（source512 ΔCE `+.1299`、natural96 CE/top1 `5.551/.1881`、msg/h `.2975`、有效谱范数 `.512`）；C702 val1k H0–H3 PASS（ΔCE `+.1183`、CE/top1 `5.886/.1647`、msg/h `.2898`）。 | [C700](../../experiments/2026-12-19_c700-sap-bound-out-unit-s600/README.md)、[C702](../../experiments/2026-12-19_c702-c700-heldout-val-eval/README.md) | 单 seed42 续训、schedule 固定 300；不转默认。 |
| **C703 C697 seed43 step300→step600 续训**：G0–G5 全 PASS → `long_horizon_seed43_pass`。G1 raw `.5078/.5547`、centered `.6836/.7031`、own−other `.1562/.3634`；G2 `1.413/1.501`；G3 PASS（content centered PR/d `.1356/.1309`）；G4 source512 ΔCE `+.1197` CI `[+.0994,+.1408]` std `.2473` own CE `5.692`、natural96 CE/top1 `5.515/.1911` source_absdiff `.832` hidden_absdiff `.235` delta `+.1312`；G5 msg/h `.3078`、raw `1.5083`、Δno_cross `+.0805`、Δcross `+.1334`、Δreader `+.0015`、keys `248.08/256`、熵 `.9943`、msg/h/src norm `4.618/14.999/17.767`。与 C700 seed42 step600 高度一致，形成双 seed 长步证据。 | [C703](../../experiments/2026-12-19_c703-sap-bound-out-unit-s600-seed43/README.md)、[verdict](../../experiments/2026-12-19_c703-sap-bound-out-unit-s600-seed43/raw/verdict_c703.json)、[DEV §2.2.236](../../math/dev.md#sec-2.2.236) | 单 seed43 续训、schedule_steps 固定 300、B=1/g=4；G1/G4 同分布 manifest；不证收敛/更大规模；不自动转默认。 |
| **C707 C698 seed44 step300→step600 续训**：G0–G5 全 PASS → `long_horizon_seed44_pass`。G1 raw `.4844/.5547`、centered `.6953/.7266`、own−other `.1555/.3625`；G2 `1.446/1.480`；G3 PASS（content centered PR/d `.1401/.1242`）；G4 source512 ΔCE `+.1071` CI `[+.0889,+.1262]` std `.2209` own CE `5.681`、natural96 CE/top1 `5.578/.1674` source_absdiff `.828` hidden_absdiff `.246` delta `+.1022`；G5 msg/h `.2881`、raw `1.4115`、Δno_cross `+.0307`、Δcross `+.1101`、Δreader `+.0037`、keys `250.97/256`、熵 `.9964`、msg/h/src norm `4.414/15.309/17.744`。与 C700/C703 一致，三 seed 长步证据完成。 | [C707](../../experiments/2026-12-19_c707-sap-bound-out-unit-s600-seed44/README.md)、[verdict](../../experiments/2026-12-19_c707-sap-bound-out-unit-s600-seed44/raw/verdict_c707.json)、[DEV §2.2.236](../../math/dev.md#sec-2.2.236) | 单 seed44 续训、schedule_steps 固定 300、B=1/g=4；G1/G4 同分布 manifest；不证收敛/更大规模；不自动转默认。 |

### A5. 主干 core / norm 与 QK norm（C624, C637, C645, C649）

- **C624/C637 core×norm**：hybrid+LayerNorm 优于 transformer+scalar_rms，但 C637 2×2 显示交互；当前暂定 hybrid+scalar_rms，待第二 seed。证据：[C624](../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md)、[C637](../../experiments/2026-12-17_c637-core-norm-2x2-position/README.md)。
- **C645/C649 QK norm**：C645 同批显著但效应量不稳，C649 未复现，裁决 `inconclusive` ⇒ 撤回，`core_qk_norm` 默认关。证据：[C645](../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md)、[C649](../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md)。

### A6. 读出、帧、表示与 2026-12-16 关键读数

- **C584b/C585**：监督内容坐标保护 100 步把 final `z→u` 推到 .626/.698（ridge 上限 99%+）。证据：[C584](../../experiments/2026-12-16_c584-supervised-content-coordinate-100/README.md)、[C585](../../experiments/2026-12-16_c585-supervised-content-coordinate-16k-100/README.md)。
- **C560r1/C567**：严格 tap 双臂≈chance；Z 瓶颈是 1024→256 head 子空间朝向不是秩。证据：[C560](../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md)、[C567](../../experiments/2026-12-16_c567-canonical-distill-100/README.md)。
- **C566/C567/C565/C563**：接线/宽度/标定买不到新对齐；对齐已在 Z 共享子空间，缺同一坐标（帧逐 ckpt 标定）。证据：[C566](../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md)、[C563](../../experiments/2026-12-16_c563-cca-multitap-frame/README.md)。
- **C564/C555 池化与语义锚定**：固定池化无跨模态 margin；C555 是冻结教师两侧 pooler 结构对齐，非 encoder 学会对齐，opt-in 默认关。证据：[C564](../../experiments/2026-12-16_c564-pooler-distill-100/README.md)、[C555](../../experiments/2026-12-16_c555-semantic-anchor-block/README.md)。
- **仪器口径**：pooled 损失监督 `sample_pool` 而导出 `masked-mean`（cos≈.036）；文本有效秩下降≠塌缩，秩只作监视量。证据：[C552](../../experiments/2026-12-16_c552-shared-adapter-100/README.md)、[C557](../../experiments/2026-12-16_c557-text-mask-ratio-200/README.md)。
- **能读≠可消费**：E2 词义 headroom 仅 CCA 读出成立；E3 冻结消费者 own−donor≈0；C529 decoder margin ≤4e-4 nat。证据：[E2](../../experiments/2026-12-16_e2-content-gate-table/README.md)、[E3](../../experiments/2026-12-15_e3-frozen-consumer/README.md)、[C529](../../experiments/2026-12-15_c529-count-source-gate/README.md)。
- **帧是函数不是坐标系**：同一帧跨 ckpt 复用掉到 .01–.04；帧身份/预处理协议/tap 由数据管线声明，缺声明 fail-closed。证据：[frame-calibration-cost](../../experiments/2026-12-16_frame-calibration-cost/README.md)、[G3 v132](../../experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md)。
- **高余弦/低损失≠对齐**：pooled 共模占能量 89–97%；predictor 行间余弦 .97–1.00 但中心化 PR 仅 2.8/1.3；离线 InfoNCE 可把共享 W 抬到 .184/.200。证据：[C203](../../experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md)、[C240](../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md)、[C561](../../experiments/2026-12-16_c561-shared-head-nce-100/README.md)。
- **教师文本协议与多模态接入**：SigLIP 文本 pooler 对 mask 极敏感；新模态只允许不桥接、共享主干冻结、私有读出；跨 ckpt 失配是全局线性变换。证据：[C228](../../experiments/2026-12-12_c228-native-teacher-mask-audit/README.md)、[G4 v103](../../experiments/2026-12-16_g4-correspondence-gate-v103/README.md)、[G5 v118](../../experiments/2026-12-16_g5-readout-transfer-v118/README.md)。

### A7. Patch Policy × 冻结 JEPA dense Z 融合（C672/C674/C677/C679）

| 发现（压缩） | 证据入口 | 边界 / 决策 |
|---|---|---|
| **C672 官方配方兼容**：薄 adapter 把冻结 0.3b_real dense Z 接成 Push-T VQ-BeT encoder，2-epoch 全流程与 eval 跑通；final coverage 约 .0054。 | [C672](../../experiments/2026-12-18_c672-patch-policy-pusht-repro/README.md) | 仅接口 smoke，非 400-epoch 复现，不转默认。 |
| **C674/C677 可读≠可优化**：dense 残差对空间状态线性可读（R² .779），但 P1 mean-residual dual adapter 短 gate 无正信号。 | [C674](../../experiments/2026-12-18_c674-p0-dense-spatial-probe/README.md)、[C677](../../experiments/2026-12-18_c677-p1-mean-residual-dual/README.md) | 单 ckpt/2 epoch；线性探针只证可读。 |
| **C679 residual_only 短 gate 信号**：仅 residual_only 满足三条件（loss −9.26%、action_diff −11.92%）；被均值 token 抵消；coverage 未改善。 | [C679](../../experiments/2026-12-18_c679-p2-dual-disassembly/README.md) | 单 ckpt/2 epoch；需独立 seed 复现。 |
| **C680 不跨 seed + 延迟相变**：seed43 配对无优势（−0.19%/−0.26%）；step-level 显示延迟相变/右删失，coverage 未改善。 | [C680](../../experiments/2026-12-18_c680-p3-residual-replication/README.md) | 不进入 400-epoch；重开需配对多 seed + 变点端点。 |
| **C681/C682 短 gate 与线性对照**：2-epoch 短 gate 对 encoder 身份不可区分（C681）；DINOv2 与冻结 Z 线性状态/动作可读性同量级（C682 `linear_parity`）。 | [C681](../../experiments/2026-12-18_c681-p4-official-dino-calibration/README.md)、[C682](../../experiments/2026-12-18_c682-p5-dino-vs-z-probe/README.md) | 单 ckpt/2 epoch；coverage 地板；非因果。 |
| **C685/C686 prefit-VQ**：C685 final-ckpt VQ 健康、无过拟合、相变延迟；C686 prefit-VQ 两 seed 进入 obs-conditioned（total 191/554≤650、obs zero +523%/+126%），解除右删失。 | [C685](../../experiments/2026-12-18_c685-dense-patch-ckpt-diag/README.md)、[C686](../../experiments/2026-12-18_c686-dense-patch-prefit-vq/README.md) | 2-epoch/2 seeds；coverage 噪声；不证明长预算/闭环。 |
| **C688 S1 pooled dense-token skip 主门 FAIL**：raw dense 2 seeds 停在忽略 obs 先验解（total 859/854，obs zero 不足）；零初始化 + 1 policy epoch 学习不足，非接线错误。 | [C688](../../experiments/2026-12-18_c688-dense-patch-pooled-skip/README.md) | 仅 raw dense/2 seeds；不证明非零初始化/更大预算无效。 |
| **C687/C701 残差内在几何**：JEPA vs DINOv2 spectral-ratio `.5694` 显著高于零分布 `.2291` 但仅中等对齐；C701 显示差距为分布式 per-token 各向异性 + 状态因子结构，非单一塌缩/坏 token。 | [C687](../../experiments/2026-12-18_c687-c685-residual-msa/README.md)、[C701](../../experiments/2026-12-19_c701-c687-residual-msa-decompose/README.md) | 只读；单 ckpt/Push-T/单域；不改默认。 |

### A8. Z 变换 / 区域条件 PSCO 与 Flow（C705/C708/C709，DEV）

| 发现（压缩） | 证据入口 | 边界 / 决策 |
|---|---|---|
| **C705/C708 负结果**：冻结 Z 条件 PSCO/Flow pilot 两臂未过 G1；C708 修正 region_energy 后 PSCO 端点仅好 1.8%、Flow 条件交换 delta `-6.7e-8`。 | [C705](../../experiments/2026-12-19_c705-z-transform-psco-flow/README.md)、[C708](../../experiments/2026-12-19_c708-z-transform-psco-fixed/README.md) | 不扫参、不转默认；结构重做为 C709 v2。 |
| **C709 v2 单臂 PASS、组合臂 G1 FAIL**：冻结 C696 encoder + 合成光度变换指令，300 步/B=1/g=4/seed42。PSCO v2 端点 MSE `.1786` vs identity `.2213`（`.807×`）、cos `.9003>.8811`、cond swap psi Δ`+.0151`/L1 `.0707`、var `.1891`（target `.2369`）→ G0–G3 PASS；Flow v2 端点 `.1826` vs `.2065`（`.885×`）、cos `.8996>.8890`、cond swap flow Δ`+.0090`/L1 `.0512`、vel Δ`+.0086`、var `.1953` → G0–G3 PASS；both 臂 PSCO 端点过门（`.1688`，`.818×`）但 Flow 端点 MSE `.2023`（`.980×`）未过 0.95× 门 → G1 FAIL。 | [C709](../../experiments/2026-12-19_c709-z-transform-v2/README.md)、[DEV §2.2.237](../../math/dev.md#sec-2.2.237) | 冻结 encoder、合成指令、固定 eval、单 seed/300 步；不扫参、不转默认、未接入主模型；不证真实指令/长训/自由生成。 |

## B. 早期稳定边界（2026-12-05 ~ 2026-12-15，压缩保留）

| 发现（压缩） | 证据入口 | 边界 / 决策 |
|---|---|---|
| **优化器/动量不是语义对齐主因**：8bit/fp32 Adam 更新几乎一致；更新与负梯度余弦仅 +.008/−.044；权重衰减 .08–1.14%。 | [C106](../../experiments/2026-12-09_c106-optimizer-update/README.md)、[C109](../../experiments/2026-12-09_c109-loss-path-attribution/README.md) | 停止动量/GRL/投影/换优化器/调 lr 干预线。 |
| **固定评测重复图与多 caption 假负例**：`eval_fixed_1024` 仅 1014 唯一图像；每图 5 caption。 | [C207](../../experiments/2026-12-12_c207-eval-group-leakage/README.md) | 固定 eval 按图像簇去重、保留 any-caption 口径。 |
| **强教师 bank key/可训练 token 读出/共享槽位/教师 g 不写入样本级身份**。 | [C198](../../experiments/2026-12-12_c198-frozen-key/README.md)、[C236](../../experiments/2026-12-12_c236-bank-key-content-readout/README.md)、[C250](../../experiments/2026-12-13_c250-shared-slot/README.md) | 停止“加强 key/槽位即可写入内容 Z”。 |
| **源通道失败是结构性的**：oracle 干净源经 reader 后 own−donor 仅 +.020；加 margin 恢复 CE 但 own−donor≈0；cloze/source token 直连塌到常数解。 | [C325](../../experiments/2026-12-14_c325-source-swap-margin/README.md)、[C328](../../experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/README.md)、[C332](../../experiments/2026-12-14_c332-source-direct-access/README.md) | 停止调 CE/margin/bank 与旧 reader 通道。 |
| **冻结文本锚只到词级**：100 步图像词 top1 1.12%→17.32%，200 步回落 10.23%；漂移是 class-mean logit 偏置。 | [C315](../../experiments/2026-12-13_c315-frozen-anchor-image-align/README.md)、[C322](../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | 词级 anchor/CE 族收束；不能当 instance/decoder 对齐。 |
| **离线 ridge 可泛化≠原生共同 Z 对齐/健康**：分模态 ridge 泛化被 holdout 支持，但共同 Z/prehead 未过；共享 ridge 只保留约 55%/52% MRR。 | [C425](../../experiments/2026-12-15_c425-shared-ridge-frame/README.md)、[C436](../../experiments/2026-12-15_c436-ridge-independent-test/README.md) | 离线 ridge 与原生 Z/健康/语义/decoder 门禁分开。 |
| **读出接口缺截距与一阶桥**：类均值共模是主项（类偏置 31×）；正交桥不改变线性读出集合、不增信息；桥 ckpt 特异。 | [C354](../../experiments/2026-12-14_c354-orthogonal-bridge/README.md)、[C358](../../experiments/2026-12-14_c358-intercept-only/README.md) | 读出/后处理增益不是 Z 对齐或训练收益。 |
| **PR/d 与谱占比不能当反塌缩主门**：语义损失使绝对谱下降、尾部先塌；s1 占比上升只是尾塌镜像。 | [C362](../../experiments/2026-12-14_c362-anticollapse-attribution/README.md)、[C448](../../experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | 反塌缩门禁必须与能力/绝对尺度同报。 |
| **表示上限与丢失位置**：最终内容表示几乎无跨模态共享身份；RBF 可恢复同模态教师 key 98–103/103，跨模态仅 3–13/103。 | [C249](../../experiments/2026-12-13_c249-representation-ceiling/README.md)、[C204](../../experiments/2026-12-12_c204-token-information-ceiling/README.md) | 不只改读出/pooling/子空间对齐。 |
