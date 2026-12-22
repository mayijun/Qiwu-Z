# 语义对齐、坐标帧与跨模态对应

> **关注问题**：跨模态共享坐标/语义对齐：W_raw/QR 坐标保护帧、CCA/Procrustes/规范帧、语义锚定块、教师锚点与 frame transfer/标定、共享坐标与跨模态语义/身份对齐。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **141** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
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
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步 | COMPLETED — `source_health_fail`（G0–G3 PASS、G4 FAIL；raw `.375/.477`、centered `.613/.664`；source512 CI 跨 0、natural96 CE/top1 `6.461/.1225`） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[读出/探针][]、[Decoder 源消费][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道（冻结 SigLIP2 hidden 单查询无 value-proj… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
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
