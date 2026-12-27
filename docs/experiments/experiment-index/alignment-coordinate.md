# 语义对齐、坐标帧与跨模态对应

> **关注问题**：跨模态共享坐标/语义对齐：W_raw/QR 坐标保护帧、CCA/Procrustes/规范帧、语义锚定块、教师锚点与 frame transfer/标定、共享坐标与跨模态语义/身份对齐。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **55** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-27 | [E020](../../../experiments/2026-12-26_e020-pgsa-nrs-from0-long/README.md) | [E] E020 PGSA-NRS from-zero 长训 s100→s4900（v2 门禁 11 stage PASS；对比 E008 s4900） | `long_run_completed_with_regression`：全 stage G0/G1/G2 PASS；s4900 vs E008：A text CE −.123、sd CE −.210、primary +.016、qc CE −.020、cos 持平，但 `own−q` −.216（q_lo +.214，超 0.05 容差）、own top1 .018→.006；保持 DEV opt-in 默认关 | [损失目标][] |
| 2026-12-26 | [E017](../../../experiments/2026-12-26_e017-pgsa-nrs-kish-pilot/README.md) | [E] E017 PGSA-NRS GPU pilot（Kish+df 门控、相对退火、归一化噪声；E008 s5700→s5800 配对 100 步） | `pilot_pass_mechanism_and_noninferior`：G0/G1/G2 全 PASS；Kish `n_eff=39.0`、df=11.57、`R²_adj=.035`、`g_ema=.036`（不饱和）、η .02→1、noise share `.076`；cos_img −.001、sd_ce +.001、primary +.005；仅单 seed/100 步 pilot，不改默认 | [损失目标][] |
| 2026-12-26 | [E015](../../../experiments/2026-12-26_e015-pgsa-nrs-pilot/README.md) | [E] E015 PGSA-NRS GPU pilot（E008 s5700→s5800 配对 100 步） | `pilot_fail_stop`：G0/G1 结构门通过（updates=400、basis_valid=1、g_ema=.98），G2 失败：teacher cos_img −.368/cos_txt −.198、sd_ce +.262、primary −.162、own−q −.118、token_spectral 5.78→2.09；η=1 未退火 + 门控过拟合饱和 + shrink 过强，不改默认/不调参重试 | [损失目标][] |
| 2026-12-26 | [P003](../../../experiments/2026-12-26_p003-pgsa-nrs-prepilot-screen/README.md) | [P] P003 PGSA-NRS pre-pilot screen（冻结 E008 s4500 val512 特征） | 13/13 必需检查 PASS：global gate .2254/caption .0160/residual private +.0074；residual top-8 PCs 与语义 Q 重叠 31.0%，盲缩 λ=.5 伤语义 17.96%；去语义 T 重叠 1e-13、语义保留误差 1.9e-13、能量恒等误差 9.8e-8、min norm ratio .703；仅只读 screen，不是训练收益 | [损失目标][]、[读出/探针][] |
| 2026-12-26 | [A802](../../../experiments/2026-12-26_a802-text-multires-predictability-census/README.md) | [A] A802 文本多分辨率可预测性普查（token→word→span→caption，条件 o/m/j，OOF ridge + 图像打乱 null） | 三包 g_o token `.08–.13`→caption `.15–.22`；E008 token `.004–.024`/caption `.161`，池化行内残差≈0；细条件(区域+位置bin)行内残差非零（full `.109–.114`/null `.073`，单句 `.289–.303`/null `.185`），区域8 +`.004–.015`；不改默认 | [读出/探针][]、[损失目标][] |
| 2026-12-26 | [A804](../../../experiments/2026-12-26_a804-head-geometry-spot-scan/README.md) | [A] A804 投影头/光斑只读几何扫描（E008 s4500 val512） | text pre ray 1.003/top1 .303 vs image 1.362/.118；text head PR216/cond2.69 vs image 201/5.25；whiten ray1.034但post residual +36%，p4 .709/seqPR2.7，rank16 .828；semantic_pool 使 anchor 不受 head 控制；不改默认 | [读出/探针][]、[损失目标][] |
| 2026-12-26 | [A806](../../../experiments/2026-12-26_a806-anchor-residual-spot-noise-scan/README.md) | [A] A806 anchor+residual 光斑/噪声扫描（E008 s4500 val512） | token residual text PR18.2/top1 .206/MP .684 vs image 132.7/.035/.577；anchor global cos .303/top1 .699/g .225；caption Rayleigh .664/g .016/top1 .191；l2norm caption Rayleigh .664→.739；whiten/spectral 使 top1 崩至 .008–.301；不改默认 | [读出/探针][]、[损失目标][] |
| 2026-12-22 | [C817](../../../experiments/2026-12-21_c817-context-conditional-fiber-probe/README.md) | [P] C817 上下文条件 fiber 三候选离线探针（Stage B 全负；CG-MCE Stage B2 pending） | `context_conditional_fiber_all_negative`：CG-RC/CG-FCL-C 均未过 G_C3/G_C4（学生端配对改善不足、三估计量符号冲突），FCL 另败 G_C2 残差中立；在线可表达性审计示仅 CG-MCE 同 caption mask 可定义，其 token 门需独立 Stage B2 协议与另一次批准（C821/C822 不替代） | [损失目标][]、[数据/评测][] |
| 2026-12-20 | [C769b](../../../experiments/2026-12-20_c769b-semantic-fail-decomposition/README.md) | [A] C769b C769 semantic_fail 只读分解（fresh-stream text PR vs cap val top1） | `decomposition_confirmed`：G0–G2 全 PASS；text PR 下降为 fresh-stream 共享，val top1 下降 cap/step 特定（eval `.6460≥.6401`）；不改 C769 裁决 | [读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | [E] C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1/G2/G3/G4/G5 PASS，仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval `pr_txt 47.536<48.9`）；CG-C 未满足 | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | [P] C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | [E] C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | [E] C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | [E] C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | [E] C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-20 | [C752](../../../experiments/2026-12-20_c752-zout-buffer-trajectory-diagnostic/README.md) | [A] C752 z_output_center buffer 轨迹仪表化诊断（C749 step600 续训 50 步记录 m_t/μ_t） | COMPLETED（仪表化诊断，无模型门）— 预注册 `noise_dominated`/`no_predictor_gain`；事后慢方向：残余沿 u 在 ~5–10 步衰减（fast transient），非慢漂移；mode probe 排除 train/eval/bf16 | [读出/探针][]、[反塌缩/几何][] |
| 2026-12-19 | [C750](../../../experiments/2026-12-19_c750-zmean-residual-decomposition/README.md) | [A] C750 eval 残余均值只读分解（C749 step600 seed44；`r_eval=A+B+C`） | COMPLETED（只读，无门）— `lag_dominant`：image val512 `proj_C .916`、‖C‖ 1.466、‖A‖ .636、‖B‖ .039（eval1024 `proj_C .924`）；text `proj_C .991`、‖C‖ 1.680；有序/打乱与 flip 非主项；‖C‖≈3.0–3.1× EMA 预测 | [读出/探针][]、[反塌缩/几何][] |
| 2026-12-19 | [C749](../../../experiments/2026-12-19_c749-semantic-mean-centering-s600-seed44/README.md) | [E] C749 C746 配方 seed44 step300→600 长步复现（三 seed 补齐） | `seed44_long_horizon_semantic_mean_centering_pass`（G0–G6 全 PASS）：eval256 raw mean `.6895`、val256 raw `.7480`、val512 raw `.5938/.6523`；val512 mean/centered `.158/.148`；source/ICB/geometry/path split PASS；seed42 一致性容差内 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C748](../../../experiments/2026-12-19_c748-semantic-mean-centering-s600-seed43/README.md) | [E] C748 C746 配方 seed43 step300→600 长步复现 | `seed43_long_horizon_semantic_mean_centering_pass`（G0–G6 全 PASS）：eval256 raw `.7031/.7305`、val256 raw `.7266/.7539`、val512 raw `.5957/.6738`；val512 mean/centered `.191/.156`；source/ICB/geometry/path split PASS；seed42 一致性容差内 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C747](../../../experiments/2026-12-19_c747-semantic-mean-centering-s600/README.md) | [E] C747 C746 step300→600 长步续训 | `long_horizon_semantic_mean_centering_pass`（G0–G6 全 PASS）：eval256 raw `.7070/.7578`、val512 raw `.6074/.6543`；val512 mean/centered `.174/.143`；source/ICB/geometry PASS | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C746](../../../experiments/2026-12-19_c746-semantic-mean-centering/README.md) | [E] C746 输出端因果 running-mean 去共模（`z_output_center=1`，300 步） | 预注册字面 `centering_mechanism_fail`（G6 ratio 方向写反 erratum）；G0–G5 PASS：eval256 raw `.6328/.7031`、val512 raw `.5410/.5879`、mean energy `.665→.0439`；意图方向通过（`semantic_mean_centering_pass`） | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C745](../../../experiments/2026-12-19_c745-native-z-readonly-diagnostic/README.md) | [A] C745 原生 Z 语义/反塌缩只读诊断（共模、分层、保护帧/后验帧、教师上限） | COMPLETED（只读，无门）— c626/p0h/bridge 共模承载 raw 余弦且内容项 .000–.002；C696 centered_pure .138–.142、centered−raw +.2334/+.2505；W_raw(frontend) .56/.76 vs 原生近 chance；native centered .498/.586 低于教师 JL-LN .675/.724；train 均值迁移 val512 .5820≈.5859 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C711](../../../experiments/2026-12-19_c711-sap-heldout-fullgate-protocol/README.md) | [P] C711 SAP step600 三 seed 独立 held-out 全门 | COMPLETED（只读）— `heldout_step600_fullgate_pass`；native centered i2t/t2i .7227/.7461/.7383 与 .7422/.7695/.7969；后验帧仅诊断；centered gap +.031–+.070 | [Decoder 源消费][]、[反塌缩/几何][]、[读出/探针][]、[数据/评测][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | [E] C676 SAP 语义注意力池化均值通道（冻结 SigLIP2 hidden 单查询无 value-proj… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | [A] C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C662](../../../experiments/2026-12-18_c662-icb-scale-diagnosis/README.md) | [A] C662 C661 ICB 尺度/中心化只读诊断（global-mean 主导、CE 塌缩捷径、梯度量级） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C661](../../../experiments/2026-12-18_c661-contemporary-donor-icb/README.md) | [E] C661 当代 donor provenance 修复的 ICB 100 步（rank16… | 状态：COMPLETED | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C660](../../../experiments/2026-12-18_c660-icb-gap-diagnosis/README.md) | [A] C660 C659 ICB train/eval gap 只读诊断（fresh/stale donor… | 状态：COMPLETED（只读诊断） | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C659](../../../experiments/2026-12-18_c659-head-restored-icb/README.md) | [E] C659 恢复 p0h 兼容文本头（LowRankJLHead rank16）+… | 状态：COMPLETED | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C658](../../../experiments/2026-12-18_c658-collapse-decomposition/README.md) | [A] C658 C657 protection-off 文本几何塌缩分层分解（诊断） | 状态：COMPLETED（只读诊断） | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-17 | [C657](../../../experiments/2026-12-17_c657-icb-protection-off/README.md) | [E] C657 关闭坐标保护 + ICB 100 步（v1 守卫主导中止 / v2 守卫尖峰机械失败 / v3… | 状态：COMPLETED（2026-12-18 01:15） | [反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-17 | [C656](../../../experiments/2026-12-17_c656-icb-gate0/README.md) | [P] C656 ICB Gate 0：matched donor 表面控制、重复/假负例检查与… | 状态：COMPLETED（2026-12-17 23:10，本地 CPU） | [损失目标][] |
| 2026-12-17 | [C651](../../../experiments/2026-12-17_c651-sync-readout-rotation/README.md) | [E] C651：W_raw 保护读出与坐标同步旋转（ridge/CCA × sync_readout） | 裁决：按预注册 no_effect——“C632 崩坏不是同步缺失单独导致” | [读出/探针][] |
| 2026-12-17 | [C640](../../../experiments/2026-12-17_c640-protected-head-freeze-300/README.md) | [E] C640 冻结保护 head 行 + 固定 curriculum 300… | 状态：COMPLETED | [Decoder 源消费][]、[损失目标][] |
| 2026-12-17 | [C635](../../../experiments/2026-12-17_c635-protected-head-freeze-pre-cross-attn/README.md) | [E] C635 pre-decoder source… | 状态：COMPLETED | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-17 | [C632](../../../experiments/2026-12-17_c632-adaptive-frame-online/README.md) | [E] C632：自适应坐标帧（在线统计 / 可学习 U / 对偶软保护） | — | — |
| 2026-12-17 | [C629](../../../experiments/2026-12-17_c629-protected-head-freeze-200-seed43/README.md) | [E] C629 冻结保护 head 行 + 固定 curriculum 200 步 seed43——G0–G6 全… | 状态：COMPLETED | [损失目标][] |
| 2026-12-17 | [C628](../../../experiments/2026-12-17_c628-protected-head-freeze-200/README.md) | [E] C628 冻结保护 head 行 + 固定 curriculum 200 步——G0–G6 全… | 状态：COMPLETED | [Decoder 源消费][]、[损失目标][] |
| 2026-12-17 | [C627](../../../experiments/2026-12-17_c627-protected-head-freeze-seed43/README.md) | [E] C627 冻结保护 head 行 seed43 复现——G4 原始语义检索与 G6 种子不变性精确复现；G3… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C626](../../../experiments/2026-12-17_c626-c568-cross-objective/README.md) | [E] C626：C568 冻结共享 CCA 头 self→cross 目标单变量实验 | — | [损失目标][] |
| 2026-12-17 | [C624](../../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md) | [E] C624 core/norm A/B——当前 W_raw+protect+M4 配方保留 hybrid +… | 状态：COMPLETED | [Decoder 源消费][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | [C623](../../../experiments/2026-12-17_c623-protected-head-freeze/README.md) | [E] C623 冻结保护 head 行/bias——G0–G5 全 PASS（保护坐标 raw 语义检索… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C622](../../../experiments/2026-12-17_c622-wraw-200step/README.md) | [E] C622 固定 curriculum 200 步剂量检验——源消费 G1 512 显著增强（+.0399）… | 状态：COMPLETED | [Decoder 源消费][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-17 | [C621](../../../experiments/2026-12-17_c621-coordinate-frame-seed43/README.md) | [E] C621 坐标保持 W_raw 帧 seed43 复现——语义对齐 G4 复现，源消费 G1 256 样本… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C620](../../../experiments/2026-12-17_c620-coordinate-frame-alignment/README.md) | [E] C620 坐标保持 W_raw 内容坐标帧——G0–G4 全 PASS（首次跨模态语义对齐 +… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-16 | [2026-12-16_g4-linear-promotion-v112](../../../experiments/2026-12-16_g4-linear-promotion-v112/README.md) | [P] G4/v112：线性映射能读到对应，但不是共享帧 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-unknown-frame-reject-v132](../../../experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md) | [P] G3/v132：帧库外的帧能否被拒识 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-two-stage-frame-gate-v125](../../../experiments/2026-12-16_g3-two-stage-frame-gate-v125/README.md) | [P] G3/v125：帧识别的二段验证——「路由后是否归位」压低内容故障误判 | — | [多模态接入][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g3-frame-identification-v124](../../../experiments/2026-12-16_g3-frame-identification-v124/README.md) | [P] G3/v124：逐行帧识别与读出路由——有帧库时无标签定位「这一行来自另一帧」 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-frame-fault-gate-v121](../../../experiments/2026-12-16_g3-frame-fault-gate-v121/README.md) | [P] G3/v121：真实特征上的帧故障行门控——检出、代价、分诊与补救 | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g2-tap-frame-v101](../../../experiments/2026-12-16_g2-tap-frame-v101/README.md) | [P] G2/v101：有对应、但没有帧——同一个估计器在四个读出位置上都说"没有正交帧"（真实特征，只读） | — | [反塌缩/几何][]、[读出/探针][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g2-region-phrase-pair-v100](../../../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | [P] G2/v100：真值区域–短语配对上仍然没有实例对应（真实特征，只读） | — | [区域 Grounding][] |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | [P] G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [反塌缩/几何][]、[读出/探针][]、[多模态接入][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g2-instance-pairing-v99](../../../experiments/2026-12-16_g2-instance-pairing-v99/README.md) | [P] G2/v99：token 特征里几乎只有"样本无关语义"，没有实例对应（真实特征，只读） | — | — |
| 2026-12-16 | [2026-12-16_frame-calibration-cost](../../../experiments/2026-12-16_frame-calibration-cost/README.md) | [E] 跨模态线性帧的标定成本与稳定性：帧是函数，不是坐标系 | 状态：主链已结算（探索性，单 seed、100–300 步；部分臂有 §6 预注册） | [读出/探针][] |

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
