# 语义对齐、坐标帧与跨模态对应

> **关注问题**：跨模态共享坐标/语义对齐：W_raw/QR 坐标保护帧、CCA/Procrustes/规范帧、语义锚定块、教师锚点与 frame transfer/标定、共享坐标与跨模态语义/身份对齐。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **70** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-22 | [C854](../../../experiments/2026-12-22_c854-eobdc-100-pilot/README.md) | §2.2.280 E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs E-OBDC 等权欧氏，B=1/g=4/seed42）与固定目标 val512 探针 | `pilot_fail_stop_100`：G0/G1/G2 PASS、G3 FAIL 停在 100；val256 raw mean `.4395→.3965`、centered `.4531→.4160`（非劣/绝对门过；C852 `.0977/.1074`），own-minus-other `.3236/.3566`；G3 shared `.11676→.12209`（+4.56% 变差；image +11.34% 超 1.05x、text -1.75%），private 相对 -84.66% 但绝对 rel_zero image 2.70/text 1.54/mean 2.12 未过零基线；private 占 part 23.9→12.5%；source zeroattn delta 由 +.024 变 -.105（非预注册门）；结构审计全 PASS；不扩 200/seed、不调参、默认关闭 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C853](../../../experiments/2026-12-22_c853-eobdc-optin-smoke/README.md) | §2.2.280 E-OBDC opt-in 实现 + CPU 105 passed + B=1 GPU 1-step smoke | `smoke_pass_eobdc_optin`：27/27 checks PASS；loss `5.0179`、OBDC part `0.6135`、audit 私有份额 `31.13%`（vs C852 trace step1 82.8%）、欧氏目标差 0、块和误差 `1.53e-5`、Z 梯度余弦 `-6.11e-10/+7.01e-9`、参数余弦 `1.66e-4`（6 张量边界）、grad norm `29.77`、峰值 `5883.6MB`、无 NaN/Inf；默认 trace/关闭、无训练 ckpt、远程清理 L0930 释放 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C852](../../../experiments/2026-12-22_c852-obdc-100-pilot/README.md) | §2.2.279 OBDC 预注册 100 步两臂 pilot（TGC-RTA 对照 vs OBDC 替换，B=1/g=4/seed42） | `pilot_fail_stop_100`：G0/G1 PASS；G2 FAIL（val256 raw mean `.4395→.0977`、centered `.4629→.1074`；train256 同步 `.4727→.1055`）；G3 shared fixed loss FAIL（`.6110→.8455` 变差 +38.4%；private 相对 -76.8% 但绝对仍高于零基线）；不扩 200/seed、不调参 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C851](../../../experiments/2026-12-22_c851-obdc-optin-smoke/README.md) | §2.2.279 OBDC opt-in 实现 + B=1 GPU smoke + 参数梯度耦合审计（p0h_s400，固定 Q_s/Q_p） | `smoke_pass_obdc_optin` 24/24 PASS；CPU 104 passed + 11 subtests；loss `21.6495`、OBDC part `17.2451`、Z 梯度余弦 `-6.04e-9/+2.73e-9`、参数梯度余弦 `1.66e-4`（6 张量）、峰值 5883.5MB；默认关闭 | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C850](../../../experiments/2026-12-22_c850-obdc-stage1-probe/README.md) | §2.2.279 OBDC 独立冻结特征探针（fixed orthogonal split \(Q=[Q_s,Q_p]\)，train rows[24000,24512) 512×5） | `probe_pass_obdc_stage1`：G0–G4 75/75 PASS；shared anchor mean `.6234`/rel `.8363`，z* `.6285`（vs anchor `+.0051`），private retention `.461/.744`，OOF p_perp R² `.758/.505`（full−shared `+.147/+.134`） | [损失目标][]、[读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 预注册 100 步两臂 pilot（TGC-RTA ctrl vs BL-TCA 替换） | `pilot_fail_stop_100`：G0/G1 PASS；G2 FAIL（raw mean .441→.334、centered .449→.352）；G3 FAIL（shared .614→.698、private ridge .555→.587）；不调参不扩步 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 预注册 100 步两臂 pilot（TGC-RTA ctrl vs BL-TCA 替换） | `pilot_fail_stop_100`：G0/G1 PASS；G2 FAIL（raw mean .441→.334、centered .449→.352）；G3 FAIL（shared .614→.698、private ridge .555→.587）；不调参不扩步 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C847](../../../experiments/2026-12-22_c847-bltca-shared-anchor-probe/README.md) | §2.2.278 BL-TCA 公共子空间共享锚+私有通道独立冻结探针（rows[22000,22512) 512×5） | `probe_pass_bltca_anchor`：G0–G3 PASS；centered `.615/.459` mean .537（相对 .809）、泄漏 .369/.348、交叉项 .209/.147、nl 保留 .167/.122；未实现 | [损失目标][] |
| 2026-12-22 | [C817](../../../experiments/2026-12-21_c817-context-conditional-fiber-probe/README.md) | C817 上下文条件 fiber 三候选离线探针（Stage B 全负；CG-MCE Stage B2 pending） | `context_conditional_fiber_all_negative`：CG-RC/CG-FCL-C 均未过 G_C3/G_C4（学生端配对改善不足、三估计量符号冲突），FCL 另败 G_C2 残差中立；在线可表达性审计示仅 CG-MCE 同 caption mask 可定义，其 token 门需独立 Stage B2 协议与另一次批准（C821/C822 不替代） | [损失目标][]、[数据/评测][] |
| 2026-12-20 | [C769b](../../../experiments/2026-12-20_c769b-semantic-fail-decomposition/README.md) | C769b C769 semantic_fail 只读分解（fresh-stream text PR vs cap val top1） | `decomposition_confirmed`：G0/G1/G2 全 PASS；text PR 下降为 fresh-stream 共享（C769 `43.233/47.536` ≈ C767 `43.249/47.66`，C753 `46.697/51.87`）；val top1 下降 cap/step 特定（`.68066` vs `.7080/.7021`，eval `.6460≥.6401`）；教师对齐改善；不改变 C769 裁决/CG-C | [读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711` 比 C753 低 `−.0654/−.1198`、source ΔCE `.4622/.3697`）；仅 G1 NI vs C753 FAIL（val centered top1 `.68066<.6821`、raw `.67773<.6851`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`）；CG-C 仍未满足 | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-20 | [C752](../../../experiments/2026-12-20_c752-zout-buffer-trajectory-diagnostic/README.md) | C752 z_output_center buffer 轨迹仪表化诊断（C749 step600 续训 50 步记录 m_t/μ_t） | COMPLETED（仪表化诊断，无模型门）— 预注册 `noise_dominated`/`no_predictor_gain`；事后慢方向：残余沿 u 在 ~5–10 步衰减（fast transient），非慢漂移；mode probe 排除 train/eval/bf16 | [读出/探针][]、[反塌缩/几何][] |
| 2026-12-19 | [C750](../../../experiments/2026-12-19_c750-zmean-residual-decomposition/README.md) | C750 eval 残余均值只读分解（C749 step600 seed44；`r_eval=A+B+C`） | COMPLETED（只读，无门）— `lag_dominant`：image val512 `proj_C .916`、‖C‖ 1.466、‖A‖ .636、‖B‖ .039（eval1024 `proj_C .924`）；text `proj_C .991`、‖C‖ 1.680；有序/打乱与 flip 非主项；‖C‖≈3.0–3.1× EMA 预测 | [读出/探针][]、[反塌缩/几何][] |
| 2026-12-19 | [C749](../../../experiments/2026-12-19_c749-semantic-mean-centering-s600-seed44/README.md) | C749 C746 配方 seed44 step300→600 长步复现（三 seed 补齐） | `seed44_long_horizon_semantic_mean_centering_pass`（G0–G6 全 PASS）：eval256 raw mean `.6895`、val256 raw `.7480`、val512 raw `.5938/.6523`；val512 mean/centered `.158/.148`；source/ICB/geometry/path split PASS；seed42 一致性容差内 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C748](../../../experiments/2026-12-19_c748-semantic-mean-centering-s600-seed43/README.md) | C748 C746 配方 seed43 step300→600 长步复现 | `seed43_long_horizon_semantic_mean_centering_pass`（G0–G6 全 PASS）：eval256 raw `.7031/.7305`、val256 raw `.7266/.7539`、val512 raw `.5957/.6738`；val512 mean/centered `.191/.156`；source/ICB/geometry/path split PASS；seed42 一致性容差内 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C747](../../../experiments/2026-12-19_c747-semantic-mean-centering-s600/README.md) | C747 C746 step300→600 长步续训 | `long_horizon_semantic_mean_centering_pass`（G0–G6 全 PASS）：eval256 raw `.7070/.7578`、val512 raw `.6074/.6543`；val512 mean/centered `.174/.143`；source/ICB/geometry PASS | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C746](../../../experiments/2026-12-19_c746-semantic-mean-centering/README.md) | C746 输出端因果 running-mean 去共模（`z_output_center=1`，300 步） | 预注册字面 `centering_mechanism_fail`（G6 ratio 方向写反 erratum）；G0–G5 PASS：eval256 raw `.6328/.7031`、val512 raw `.5410/.5879`、mean energy `.665→.0439`；意图方向通过（`semantic_mean_centering_pass`） | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C745](../../../experiments/2026-12-19_c745-native-z-readonly-diagnostic/README.md) | C745 原生 Z 语义/反塌缩只读诊断（共模、分层、保护帧/后验帧、教师上限） | COMPLETED（只读，无门）— c626/p0h/bridge 共模承载 raw 余弦且内容项 .000–.002；C696 centered_pure .138–.142、centered−raw +.2334/+.2505；W_raw(frontend) .56/.76 vs 原生近 chance；native centered .498/.586 低于教师 JL-LN .675/.724；train 均值迁移 val512 .5820≈.5859 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C711](../../../experiments/2026-12-19_c711-sap-heldout-fullgate-protocol/README.md) | C711 SAP step600 三 seed 独立 held-out 全门 | COMPLETED（只读）— `heldout_step600_fullgate_pass`；native centered i2t/t2i .7227/.7461/.7383 与 .7422/.7695/.7969；后验帧仅诊断；centered gap +.031–+.070 | [Decoder 源消费][]、[反塌缩/几何][]、[读出/探针][]、[数据/评测][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道（冻结 SigLIP2 hidden 单查询无 value-proj… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C662](../../../experiments/2026-12-18_c662-icb-scale-diagnosis/README.md) | C662 C661 ICB 尺度/中心化只读诊断（global-mean 主导、CE 塌缩捷径、梯度量级） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C661](../../../experiments/2026-12-18_c661-contemporary-donor-icb/README.md) | C661 当代 donor provenance 修复的 ICB 100 步（rank16… | 状态：COMPLETED | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C660](../../../experiments/2026-12-18_c660-icb-gap-diagnosis/README.md) | C660 C659 ICB train/eval gap 只读诊断（fresh/stale donor… | 状态：COMPLETED（只读诊断） | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C659](../../../experiments/2026-12-18_c659-head-restored-icb/README.md) | C659 恢复 p0h 兼容文本头（LowRankJLHead rank16）+… | 状态：COMPLETED | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C658](../../../experiments/2026-12-18_c658-collapse-decomposition/README.md) | C658 C657 protection-off 文本几何塌缩分层分解（诊断） | 状态：COMPLETED（只读诊断） | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-17 | [C657](../../../experiments/2026-12-17_c657-icb-protection-off/README.md) | C657 关闭坐标保护 + ICB 100 步（v1 守卫主导中止 / v2 守卫尖峰机械失败 / v3… | 状态：COMPLETED（2026-12-18 01:15） | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-17 | [C656](../../../experiments/2026-12-17_c656-icb-gate0/README.md) | C656 ICB Gate 0：matched donor 表面控制、重复/假负例检查与… | 状态：COMPLETED（2026-12-17 23:10，本地 CPU） | [损失目标][] |
| 2026-12-17 | [C651](../../../experiments/2026-12-17_c651-sync-readout-rotation/README.md) | C651：W_raw 保护读出与坐标同步旋转（ridge/CCA × sync_readout） | 裁决：按预注册 no_effect——“C632 崩坏不是同步缺失单独导致” | [读出/探针][] |
| 2026-12-17 | [C640](../../../experiments/2026-12-17_c640-protected-head-freeze-300/README.md) | C640 冻结保护 head 行 + 固定 curriculum 300… | 状态：COMPLETED | [Decoder 源消费][]、[损失目标][] |
| 2026-12-17 | [C635](../../../experiments/2026-12-17_c635-protected-head-freeze-pre-cross-attn/README.md) | C635 pre-decoder source… | 状态：COMPLETED | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-17 | [C632](../../../experiments/2026-12-17_c632-adaptive-frame-online/README.md) | C632：自适应坐标帧（在线统计 / 可学习 U / 对偶软保护） | — | — |
| 2026-12-17 | [C629](../../../experiments/2026-12-17_c629-protected-head-freeze-200-seed43/README.md) | C629 冻结保护 head 行 + 固定 curriculum 200 步 seed43——G0–G6 全… | 状态：COMPLETED | [损失目标][] |
| 2026-12-17 | [C628](../../../experiments/2026-12-17_c628-protected-head-freeze-200/README.md) | C628 冻结保护 head 行 + 固定 curriculum 200 步——G0–G6 全… | 状态：COMPLETED | [Decoder 源消费][]、[损失目标][] |
| 2026-12-17 | [C627](../../../experiments/2026-12-17_c627-protected-head-freeze-seed43/README.md) | C627 冻结保护 head 行 seed43 复现——G4 原始语义检索与 G6 种子不变性精确复现；G3… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C626](../../../experiments/2026-12-17_c626-c568-cross-objective/README.md) | C626：C568 冻结共享 CCA 头 self→cross 目标单变量实验 | — | [损失目标][] |
| 2026-12-17 | [C624](../../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md) | C624 core/norm A/B——当前 W_raw+protect+M4 配方保留 hybrid +… | 状态：COMPLETED | [Decoder 源消费][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | [C623](../../../experiments/2026-12-17_c623-protected-head-freeze/README.md) | C623 冻结保护 head 行/bias——G0–G5 全 PASS（保护坐标 raw 语义检索… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C622](../../../experiments/2026-12-17_c622-wraw-200step/README.md) | C622 固定 curriculum 200 步剂量检验——源消费 G1 512 显著增强（+.0399）… | 状态：COMPLETED | [Decoder 源消费][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-17 | [C621](../../../experiments/2026-12-17_c621-coordinate-frame-seed43/README.md) | C621 坐标保持 W_raw 帧 seed43 复现——语义对齐 G4 复现，源消费 G1 256 样本… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C620](../../../experiments/2026-12-17_c620-coordinate-frame-alignment/README.md) | C620 坐标保持 W_raw 内容坐标帧——G0–G4 全 PASS（首次跨模态语义对齐 +… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-16 | [2026-12-16_g4-linear-promotion-v112](../../../experiments/2026-12-16_g4-linear-promotion-v112/README.md) | G4/v112：线性映射能读到对应，但不是共享帧 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-unknown-frame-reject-v132](../../../experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md) | G3/v132：帧库外的帧能否被拒识 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-two-stage-frame-gate-v125](../../../experiments/2026-12-16_g3-two-stage-frame-gate-v125/README.md) | G3/v125：帧识别的二段验证——「路由后是否归位」压低内容故障误判 | — | [多模态接入][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g3-frame-identification-v124](../../../experiments/2026-12-16_g3-frame-identification-v124/README.md) | G3/v124：逐行帧识别与读出路由——有帧库时无标签定位「这一行来自另一帧」 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-frame-fault-gate-v121](../../../experiments/2026-12-16_g3-frame-fault-gate-v121/README.md) | G3/v121：真实特征上的帧故障行门控——检出、代价、分诊与补救 | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g2-tap-frame-v101](../../../experiments/2026-12-16_g2-tap-frame-v101/README.md) | G2/v101：有对应、但没有帧——同一个估计器在四个读出位置上都说"没有正交帧"（真实特征，只读） | — | [反塌缩/几何][]、[读出/探针][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g2-region-phrase-pair-v100](../../../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | G2/v100：真值区域–短语配对上仍然没有实例对应（真实特征，只读） | — | [区域 Grounding][] |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [反塌缩/几何][]、[读出/探针][]、[多模态接入][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g2-instance-pairing-v99](../../../experiments/2026-12-16_g2-instance-pairing-v99/README.md) | G2/v99：token 特征里几乎只有"样本无关语义"，没有实例对应（真实特征，只读） | — | — |
| 2026-12-16 | [2026-12-16_frame-calibration-cost](../../../experiments/2026-12-16_frame-calibration-cost/README.md) | 跨模态线性帧的标定成本与稳定性：帧是函数，不是坐标系 | 状态：主链已结算（探索性，单 seed、100–300 步；部分臂有 §6 预注册） | [读出/探针][] |
| 2026-12-16 | [C585](../../../experiments/2026-12-16_c585-supervised-content-coordinate-16k-100/README.md) | C585 监督内容坐标保护（16k 标定）：同一线性帧 + protect，标定行数 4096→16384 | 状态：COMPLETED（100 步，EXIT=0，2026-12-16 23:23 导出） | [读出/探针][] |
| 2026-12-16 | [C584](../../../experiments/2026-12-16_c584-supervised-content-coordinate-100/README.md) | C584 监督内容坐标保护：前端均值→教师帧的线性帧 + head 行空间 + pooled_protect | 状态：脚本与离线标定已完成，等待主机运行 | [Encoder/主干][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测） | — | [损失目标][]、[读出/探针][] |
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-16 | [C565](../../../experiments/2026-12-16_c565-frame-lambda-anchor/README.md) | C565 帧的正则化、教师锚定与 Z 的秩：.35 → .43 / .60，瓶颈是 256 维 | 状态：离线部分已完成 | [损失目标][] |
| 2026-12-16 | [C563](../../../experiments/2026-12-16_c563-cca-multitap-frame/README.md) | C563 多 tap CCA 共享帧：不做训练，把"对齐在 Z 里"做成闭式可部署 | 状态：已完成（2026-12-16 13:3x，离线） | [数据/评测][] |
| 2026-12-16 | [C548](../../../experiments/2026-12-16_c548-shared-frame-100/README.md) | C548 共享闭式帧（一个 W 服务两模态）：单变量 100 步 | 状态：已预注册、待 C547 读数后排队（主机被并行会话占用） | — |
| 2026-12-16 | [C545](../../../experiments/2026-12-16_c545-ladder-200/README.md) | C545 阶梯第二步：200 步 / n=800（λ=1e-2 流式帧） | 状态：已预注册、脚本就绪，暂不排队（先让 C544 拿窗口，避免占两台机） | — |
| 2026-12-16 | [C544](../../../experiments/2026-12-16_c544-np-pool-pressure-100/README.md) | C544 池化对齐压力 0.05 → 0.5（单变量，100 步） | 状态：已预注册、队列中（2026-12-16 04:20 起每 20 s… | [Encoder/主干][] |
| 2026-12-16 | [C543](../../../experiments/2026-12-16_c543-stream-frame-lam1e2-100/README.md) | C543 流式帧 λ=1e-2（§2.2.155 G-est）：B 单臂 100 步 | 状态：已预注册、排队等主机 | — |
| 2026-12-16 | [C542](../../../experiments/2026-12-16_c542-teacher-anchor-100/README.md) | C542 教师锚定流式帧（§2.2.156）：100 步 A/B | 状态：已完成（2026-12-16 03:44）：G0/G1/G2/G_d 通过、G4 未通过 | — |
| 2026-12-16 | [C541](../../../experiments/2026-12-16_c541-stream-frame-100/README.md) | C541 流式最小二乘 pooled 帧（§2.2.155）：100 步 A/B | 状态：已实现、CPU 冒烟通过、排队等主机 | [Encoder/主干][] |
| 2026-12-16 | [C540](../../../experiments/2026-12-16_c540-pooled-frame-100/README.md) | C540 学习式 pooled 帧（§2.2.154）：100 步 A/B | 状态：关闭（未开跑）——§2.2.155 P1 判定该终点不可达，预算转 C541（流式最小二乘帧） | [Encoder/主干][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
