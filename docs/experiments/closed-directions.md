# 已关闭方向与停止清单（原 §2）

> 本清单整合 2026-12-09 暂停清单与后续读数关闭项；除非出现新数学前提、不同统计单位或新证据，不要换名重试。逐项完整读数/边界见 [closed-directions-details.md](archive/closed-directions-details.md)；默认状态与下一步见 [current-status.md](current-status.md)。
>
> 注：§2.5、§2.7–§2.15、§2.17 已按当前 Architecture.md 不兼容口径移入 [archive/architecture-incompatible-2026-12-23.md](archive/architecture-incompatible-2026-12-23.md)；本页仅保留其余方向。
>
> 自动语义查重门禁：新实验/新预注册冻结前运行 `python3 scripts/repo_tool.py exp closed-check --experiment <id>` / `--prereg <json>` / `"提案文本"`；命中 closed/archived 条目默认阻断（非零退出），`--strict` 连 review 也失败，`--override-reason` 需显式记录新前提/证据。

<a id="plan-2026-12-09"></a>
### 2.1 2026-12-09 方案调整（先区分更新失效与泛化失效）

- **P0 只读更新轨迹，不先改优化器**：C106/C108/C109/C123 不支持“Adam 更新/动量损坏”；停止动量/GRL/投影干预线。
- **P1 固定小集合分诊**：固定 16 对验收同时报 own CE、margin、top1、off-diagonal/all-cell 与未见流；不把 own CE 下降当身份记忆。
- **评价协议先于训练**：检索保留 any-caption + 图像簇 bootstrap；CE32/source16 至少两窗口并固定 valid/decoder 精度；region 用同 query/候选/donor 配对差值。
- **明确暂停**：不扫 C96/C100/C103/C105/C111/C114/C115/C117 参数；不简单延长或扩 B；不直接最大化 pooled \(C_{IT}\)；不重启普通 pooled/no-mask 教师蒸馏；不据小样本审计做全量重排。
- **反塌缩与配对分开验收**：低 PR 不等于 held-out 泛化失败；C119/C121 精度修复不等同反塌缩；C153/C158/C159 不授权新增谱/压缩/不变性目标。

### 2.2 2026-12-16 读数与结构侧关闭项

- 不用 raw/identity 作唯一门禁：验收并报 `procrustes + cca_k(n≥2k) + null + 同模态天花板`；帧证书报支撑秩与 split-half 稳定性，帧仅作逐 ckpt 事后标定，不写入损失。
- 不再把 pooled 教师/词目标/锚 CE 当对齐主线；不再押注 shared core 随机化/单调结构（pre-core 帧、全 core 解冻、只训 head、零初始化旁路、SSM 段缩放/固定池化均阴性）。
- 不再用 CE/margin 族补 decoder 源使用（source-swap margin、source-necessary CE、直连 source token、token 级源损失、C562、C583 decoder-only 隔离均未建立样本特异内容）。
- 不再重复帧/尺度伪修复，也不做未过 G1–G5 的新模态路由/槽位实现（见 [hypotheses §4.6](hypotheses.md#multimodal-extension-hypotheses)）。

### 2.3 2026-12-18 C676 SAP+RTA 精确配方停止项

- 停止 C676 精确单臂配方（SAP + C675 RTA + M4 gate=1.0 unbounded + `semantic_pool_lr_scale=10`，seed42/100 步/B=1/g=4）：裁决 `semantic_fail`（G1 eval256 raw/centered 远低门、G4 source ΔCE 跨 0）。不扫 lr/λ/权重/seed/步数、不扩 B、不把 `semantic_pool_token` 转默认。
- 不扩大为“注意力池化/均值—残差因子化永久无效”；重开需新只读诊断、新数学/Lean 与新预注册。

### 2.4 2026-12-21 C813 PG-fiber 同构造目标调参停止项

- 停止在 C813 冻结数据与 fiber 构造上调温度/RFF 宽度/KRR-CCA 正则/bootstrap/阈值/G 网格/估计器重跑 PG-JS/PG-FCL/PG-DO；裁决 `pg_fiber_all_candidates_negative`（无候选过 M1–M6），不得直接实现为训练损失。
- 不扩大为所有 fiber/分布几何目标永久无效；重开须新条件变量（编辑操作、mask/同模态上下文、动作、时间轨迹）+新数学/Lean+冻结探针+预注册（[DEV §2.2.262](../../math/dev.md#sec-2.2.262)）。

### 2.6 2026-12-22 C817 pooled CG-RC / CG-FCL-C 停止项

- 停止在 C817 冻结包/特征表/阈值/seeds/估计量/分母下修补 pooled CG-RC 与 CG-FCL-C：裁决 `context_conditional_fiber_all_negative`、`selection=null`（CG-RC 败 G_C3/G_C4，CG-FCL-C 另败 G_C2）。
- 不关闭 CG-MCE token 级 Stage B2（需独立 token 校准协议与另一次批准，C821/C822 不替代），也不关闭新条件变量路线。

## 2.16 CD-NRD / RTA-SP-CDNRD（§2.2.281 / §2.2.286，C864/C867/C868/C873 关闭）

- 定义：§2.2.281 条件 dropout 嵌套残差分解 + 在线可预测性场，默认关 `raw_teacher_cdnrd_weight=0.0`；§2.2.286 后继 RTA-SP-CDNRD 变体 A（每步显式 TGC-RTA 主锚点 + predictor-only 辅助项），默认关 `raw_teacher_cdnrd_rta_sp=0`、`raw_teacher_cdnrd_rta_sp_lambda=0.0`。
- 关闭依据：§2.2.281 阶段 3 C864 两臂与 C867 三臂均 `pilot_fail_stop_100`：G0/G1 通过，但 CD-NRD 处理臂 G2 语义 val256 raw/centered 比 ctrl 低 12–16pp、train256 低 15–18pp，G3 shared 高 25–26%、private image 超 1.10×；uniform 与 soft 失败幅度接近，问题在基础目标稀释/耦合而非软权重公式。后继 §2.2.286 变体 A C868 100 步全门 PASS，但独立 200 步 C873 `extension_fail_stop_200`：G0/G1/G2 PASS，唯一 G3 `rtasp_s200_shared_mean_noninferior_1.00x` FAIL（shared mean `.0913397→.0916352`，+0.3235%）。不扩 300/不调参/不改门/不换名重试；默认不变。
- 证据：[C864 README](../../experiments/2026-12-22_c864-cdnrd-stage3-softweight-pilot/README.md)、[C867 verdict](../../experiments/2026-12-22_c867-cdnrd-stage3-control-three-arm-pilot/verdict.json)、[C868 report](../../experiments/2026-12-22_c868-rta-sp-cdnrd-variant-a-two-arm-pilot/README.md)、[C873 report](../../experiments/2026-12-23_c873-rta-sp-cdnrd-variant-a-200-extension/README.md)、[DEV §2.2.281](../../math/dev.md#sec-2.2.281)、[DEV §2.2.286](../../math/dev.md#sec-2.2.286)。

## 2026-12-23 C910 MT-LRA 100 步 1-step screen FAIL（关闭）

- 机制：§2.2.297 零均值低秩连接器适配器 `p'_t=p_t+A B (u_t -\bar u_t)`，rank=32，固定 DCT 正交 A，B 零初始化；A1/B1 口径。
- 预注册冻结：`experiments/2026-12-23_c910-mtlra-pilot100/raw/preregistration_frozen.json`（SHA `4ba55eab…1215`）；两臂 100 步 B=1/g=4 seed42 C887 确定性 recipe，p0h_s400 旧 ckpt + flickr manifest。
- 结果：B1 source_decidable grounded accuracy ctrl 35/497 (.07042) → mtlra 35/497 (.07042)，Δ=0.0 [0,0]，**主门 FAIL**；contradiction_rate 均 .03018；A/C non-inferiority PASS；两臂 finite，ckpt 三处 B key、online norm .2847/target .1328/anchor 0。
- 关闭规则：100 步 screen FAIL 后不设默认、不扩 200 步、不调参/重试/换名；不改 `math/current-contract.md`；证据 [C910](../../experiments/2026-12-23_c910-mtlra-pilot100/README.md)。
- 后续审计注记（2026-12-23）：[C911](../../experiments/2026-12-23_c911-eval-protocol-audit/README.md)/[C912](../../experiments/2026-12-23_c912-eval-decoder-source-fix/README.md) 发现本轮冻结 `reconstruction_eval` B/C 漏传 decoder source token，关闭了 C713 默认的 decoder source cross-attn 通路，故本 FAIL 不是对 MT-LRA 机制有效性的否证；但两臂 ckpt 已清理且不自动重开/扩步，任何重评须用新 evaluator SHA `9912ab1a…4370` 并新独立预注册与用户批准。
- 新 evaluator 复评（2026-12-23 **C919**，用户批准重开）：按 C918 `source-faithfulness/v1` 与 evaluator SHA `a6b4c47e…f449` 独立预注册（`3b1a65c3…de11`，p0h_s400，100 步 B=1/g=4）复评 ctrl_s100 vs mtlra_s100(rank32)，训练数值逐项复现 C910。主门 `source_decidable support_log_odds own−donor` Δ **+.00611 nat [−.01044,+.02236]**（规则 ≥+.10且 CI>0）**FAIL**；次要 C donor change_agreement Δ −.03989 [−.07024,−.01016] **FAIL**；A/健康/ckpt audit PASS，exact-token 38→35/497（仅诊断）。结论：C910 的失败不能归因于 evaluator 缺陷；MT-LRA 仍关闭，不设默认/不扩 200/不调参重试/不改契约（[C919](../../experiments/2026-12-23_c919-mtlra-reeval-prereg/README.md)）。

## 2026-12-23 C925–C930 decoder source 后验小杠杆只读诊断关闭（不训练、不改默认）

- 对象：在 c753 + C893 detail 497 + `source-faithfulness/v1` 上只读测试 attention 温度 β (C925)、注入深度 (C926)、源非线性/token-selective 上限 (C927)、逐通道乘性读出 α (C928)、query 替换为 Z/Z+pos (C929)、LM head 行范数归一化 (C930)。
- 结果：C925 β0/1 近同、β↑单调略降（entropy .9915、eff keys 233.5/256）；C926 pre-final 注入 +.174~+.179 远低于默认 +.5906；C927 RBF/MLP/MIL 仅比线性 +.01~.03、number ≤多数类；C928 最大 +.0038 nat 无意义；C929 query 替换近同（+.5913/+.5914 vs +.5906）；C930 主读数 +2.457 但 own allowed_logprob −4.34→−8.60、zero CE delta −1.542、donor change_agreement 下降，判为 head 校准/类先验几何扭曲的非机制收益。
- 关闭规则：不实现温度/深度/query/乘性读出/head 归一化默认，不据 C930 主读数改动评测门；source-faithfulness 主读数须与 CE/zero-branch/A 健康联合解读（度量仅对全局共同平移不变，对词表行范数相对比例不具不变性）。证据：各 C925–C930 `README.md`（raw 仅本机）。

## 2026-12-30 E077 QCSR final decoder SCA 查询条件化残差 logits screen FAIL（停止，不默认化）

- 机制：DEV §2.2.337 在 final `text_decoder.source_cross_attn` cosine logits 上叠加归一化前 query-key 内积残差 `α·(q·k)/√h_raw`（opt-in `decoder_cross_attn_source_dot_alpha` 默认 0；无新参数；Lean QCSR-1..8）。
- 预注册：E008 s6500→s6600 100 步配对（A α=0 / B α=1.0），D011 `source-usage-dual-endpoint-gate/v1` 主内容端点 `sd_masked_z_donor_resid` + A820 注意力激活门 + guards `sd_ce_own`/`sd_ce_delta_donor_full`；G0/G3 守卫 PASS、G1 字面 PASS 但 attention 近 one-hot 饱和（logit std .400→1388.8、eff keys .9127→.00393、maxp .00963→.99848）；**G2 主端点 FAIL**：Δ −.00064 [−.00428,+.00305]（跨 0）；mean 端点不显著；own CE +.109。
- 关闭规则：`screen_fail_content_or_guards` / `content_mechanism_not_supported`；**不默认化、不扩步、不扫 α、不换 seed 重试**；实现与字段 `decoder_cross_attn_source_dot_alpha` 已于 2027-01-01 清理删除（推导/Lean 保留）；任何新 query-conditioned 读取参数化须新数学推导 + Lean + 独立预注册。证据 [E077](../../experiments/2026-12-30_e077-qcsr-query-conditioned-source-read-screen-s100/README.md)。后续新参数化 QCSR-BD（DEV §2.2.338，有界去范数 `tanh_rms_debias`）属独立机制，E079 已执行并停止（见下）；不重开 E077 raw-dot 路径。

## 2026-12-31 E091 QCSR-VRA value 残差语义对齐 logits screen FAIL（停止，不默认化）

- 机制：DEV §2.2.341（Lean `DecoderSourceQueryReadValueResidualAlignment.lean` VRA-1..7）在 decoder 全部 source SCA（MLSR block+final）保留 `m_attn=Σp_j v_j` 均值路径，计算中心化 V 残差 `δv_j=v_j-v̄` 经平滑死区门与 L2 单位化 `δu_j`（`||δu_j||≤1`），`c_j=<q̂,δu_j>∈[-1,1]`，logits 加有界 `γc_j`（cosine block 等价 key 增广 `k̂_j+γδu_j` 保持 SDPA）；opt-in `decoder_cross_attn_value_resid_align_gain` 默认 0.0，无新参数/键；CPU 测试 7/7。
- 预注册：E008 s6500→s6600 100 步配对（α=1 bounded_debias、β=0，唯一变量 γ=0 vs 1.0，block+final 同规则）；D011 主端点+guards+激活门。G0/G1/G3 PASS：两臂 audit pass、keys/numel 1844/758,514,552、无 nan/inf；probe 957/0 error/shared53，eff .7285→.7063、maxp .0195→.0229，entropy −.005596 CI 显著、logit_std +.057932 CI 显著（activation 四项全过）；**G2 FAIL**：`sd_masked_z_donor_resid` Δ −.00033826 CI [−.00106715,+.00035433]（跨 0、点估计略负、正例 49.0%）；守卫 `sd_ce_own` −.012108 CI [−.016774,−.007875]、`sd_ce_delta_donor_full` −.004610 CI [−.009996,+.000978] PASS；路径 `zero_full −.026916 = zero_z_only −.026661 + zero_src_only +.002312 + zero_interaction −.002568`、`D_donor_resid +.000577 NS`、`sd_src_mean_effect +.002229`、`shared_ce_own +.013749`。
- 关闭规则：`screen_fail_content_or_guards` / `content_mechanism_not_supported`；**不默认化、不扩步、不扫 γ/不扫 α/不扫 β、不换 seed、不增层重试**；实现与字段 `decoder_cross_attn_value_resid_align_gain` 已于 2027-01-01 清理删除（Lean 有界/几何边界保留）；任何新 value-residual 对齐/可学习度量方案须新数学推导 + Lean + 独立预注册。证据 [E091](../../experiments/2026-12-31_e091-qcsr-vra-value-resid-align-screen-s100/README.md)。

## 2026-12-31 E097 QCSR-ZRA decoder 输入 Z token 残差归一化放大 screen FAIL（停止，不默认化）

- 机制：DEV §2.2.342（Lean `DecoderInputResidualAmplification.lean` ZRA-1..5）在 `TextDecoder` 的 `query_center_tokens` 后、加位置编码/所有 decoder 与 source 分支（含 `source_valid` 全 false 的 D011 主端点分支）前，对有效 token 中心化残差 `δz=z−z̄` 做平滑死区门 + L2 单位化 `δu`，注入 `z_in=z+β_zra·δu`（opt-in `decoder_z_resid_gain` 默认 0.0；无新参数/键/batch 统计/RNG；CPU 测试 8/8）。
- 预注册：E008 s6500→s6600 100 步配对（α=1 bounded_debias、β_resid=0、γ_vra=0，唯一变量 β_zra=0 vs 1.0）；D011 主端点+guards + final SCA 探针配置/非退化门（不要求 attention 激活）。G0/G1/G3 PASS：两臂 audit pass、keys/numel 1844/758,514,552、无 nan/inf、TB 100 步；probe 957/0 error/shared53，eff .72846/.72798、maxp .01946/.01948，attention 诊断仅 entropy/eff 微显著（Δ −8.98e−5/−4.82e−4，比 E091 小 1–2 数量级）；**G2 FAIL**：`sd_masked_z_donor_resid` Δ −.00036759 CI [−.00279762,+.00174790]（跨 0、点估计略负、正例 50.3%、SD .0340）；守卫 `sd_ce_own` −.055662 CI [−.073232,−.041347]、`sd_ce_delta_donor_full` +.015043 CI [−.000752,+.033676] PASS；均值/几何诊断 `masked_z_donor_mean +.024231 CI>0`、`D_donor_resid +.024350 CI>0`、`z_rms +.118944`、`masked_donor_z +.015427 CI 含 0`、`sd_src_mean_effect NS`；路径 `zero_full −.038801 = zero_z_only −.036696 + zero_src_only −.000651 + zero_interaction −.001454`、`ce_no_src −.056181`、`query_only −.101691`。与 E091 对比：两实验 A 臂锚点逐值一致、主内容端点均 FAIL 且量级相近；E091 改 attention 不改残差几何，E097 改残差几何/均值但不改 attention，均未提升 D011 内容端点。
- 关闭规则：`screen_fail_content_or_guards` / `content_mechanism_not_supported`；**不默认化、不扩步、不扫 β_zra/ε/注入位置、不扫 α/β_resid/γ、不换 seed、不增层重试**；实现与字段 `decoder_z_resid_gain` 已于 2027-01-01 清理删除（Lean 有界/几何边界保留）；任何新 decoder 输入残差放大/对齐方案须新数学推导 + Lean + 独立预注册。证据 [E097](../../experiments/2026-12-31_e097-qcsr-zra-decoder-input-resid-screen-s100/README.md)。

## 2026-12-30 E081 QCSR-RR final decoder SCA 源 token 值残差归一化读出 screen FAIL（停止，不默认化）

- 机制：DEV §2.2.339（Lean `DecoderSourceQueryReadResidualReadout.lean` RR-1..7）在 E079 的 α=1 `bounded_debias` 分支上保留 `m_attn=Σp_jv_j` 均值路径，额外注入中心化 V 残差经平滑死区门/RMS 归一化方向 `β·g(r)·r/max(RMS(r),ε)`（opt-in `decoder_cross_attn_source_resid_gain` 默认 0.0，>0 需 α>0+cosine+bounded_debias；无新参数/键；CPU 测试 6/6；closed_check OVERRIDE：新增数学/Lean + E079 G2 证据，非重命名重试）。
- 预注册：E008 s6500→s6600 100 步配对（α=1.0, mode=bounded_debias，β=0 vs 1.0），D011 主内容端点 `sd_masked_z_donor_resid` + guards；G0/G1/G3 PASS（探针 957/0 error，两臂 eff .7285/.7126、maxp .0195/.0206）；**G2 FAIL**：Δ −.00079794 CI [−.00258422,+.00056389]（跨 0、点估计略负）；守卫 sd_ce_own Δ −.0093、sd_ce_delta_donor_full Δ +.0071；路径诊断 zero_full −.03099、D_donor_resid +.0301、z_rms +.0433。
- 关闭规则：`screen_fail_content_or_guards` / `content_mechanism_not_supported`；**不默认化、不扩步、不扫 β/不扫 α、不换 seed 重试**；实现与字段 `decoder_cross_attn_source_resid_gain` 已于 2027-01-01 清理删除（Lean 有界/归一化/RMS 预算保留，但内容机制不支持）；任何新源残差读出/对齐参数化须新数学推导 + Lean + 独立预注册。证据 [E081](../../experiments/2026-12-30_e081-qcsr-rr-residual-readout-screen-s100/README.md)。

## 2026-12-30 E079 QCSR-BD bounded_debias final decoder SCA 有界去范数残差 screen FAIL（停止，不默认化）

- 机制：DEV §2.2.338 在 final `text_decoder.source_cross_attn` cosine logits 上叠加 `α·tanh((q·k_j/(||k_j||√h))/ρ_qh)`（逐 query/head 有效 key RMS、无 batch 统计；opt-in `decoder_cross_attn_source_dot_alpha` 默认 0、`source_dot_mode=bounded_debias`；无新参数；Lean BD-1..5）。
- 预注册：E008 s6500→s6600 100 步配对（A α=0 / B α=1.0 bounded_debias），D011 `source-usage-dual-endpoint-gate/v1` 主内容端点 `sd_masked_z_donor_resid` + 注意力 G1 激活/非退化门 + guards `sd_ce_own`/`sd_ce_delta_donor_full`；G0/G1/G3 PASS：bounded 激活修复 E077 近 one-hot（logit std .400→.810、eff .913→.728、maxp .0096→.0195、四项方向 CI 显著、两臂 nondeg 通过），own CE +.039、donor_full −.009；但 **G2 主端点 FAIL**：Δ −.000098 [−.001166,+.001107]（CI 跨 0、点估计略负）。
- 关闭规则：`screen_fail_content_or_guards` / `content_mechanism_not_supported`；**不默认化、不扩步、不扫 α/不扫 mode、不换 seed 重试**；`bounded_debias` 实现与字段已于 2027-01-01 清理删除（有界残差本身已由 CPU/Lean 证明，但内容机制不支持）；任何新 query-conditioned 读取参数化须新数学推导 + Lean + 独立预注册。证据 [E079](../../experiments/2026-12-30_e079-qcsr-bd-bounded-debias-screen-s100/README.md)。

- E083 reader-temp FAIL (τ=.125): G2 CI<0; 实现与字段 `cross_txt_attn_temp` 已于 2027-01-01 清理删除；**功效边界（2026-12-31 注记）**：观测 Δ +.02098 CI [−.00122,+.04453]、per-record SD .3647/n=956、power@obs≈.43 < .80，属 underpowered screen FAIL（非确定性否定）；历史 verdict 不追溯，重开须新数学+Lean+新预注册且含充足功效/多 seed，不换名重试. [E083](../../experiments/2026-12-30_e083-reader-attn-temp-screen-s100/README.md)
- E087 SMI几何晋升FAIL: 200步 G2过但G3b aniso/G4 T2T过界; 默认全关不重试. [E087](../../experiments/2026-12-31_e087-smi-geom-promotion-s200/README.md)
- E095 grounded+no-prompt多seed晋升FAIL: Stage1 seed43 G0–G4过但heldout932 I2T zero−own Δ −.2536 < −.05; 默认仍0、不调参/不换seed重试. [E095](../../experiments/2026-12-31_e095-gn-promotion-multiseed-s200/README.md)

## 2026-12-31 QCSR 族封盘（E077/E079/E081/E091/E097 全 G2 FAIL；停止，不默认化）

- 结论：final source SCA raw-dot / bounded_debias / value-resid RR / VRA / decoder 输入 Z 残差 ZRA 五代机制均 G0/G1/G3 PASS 但 D011 主内容端点 `sd_masked_z_donor_resid` 无正向效应（点估计 −1.0e−4~−8.0e−4，CI 全跨 0）；不再开 QCSR 同族小变体（不改层/注入点/β/γ/α/ε/seed/步数重试）。该族 opt-in 实现、配置字段、CLI、tracking 与 dev/test 已于 2027-01-01 整块删除，历史推导/Lean 保留在 `math/dev.md` 与 `lean-math/`。
- 结构原因：D011 主端点评测分支 `source_valid` 全 false，source SCA 级机制在主端点不执行（路径错位）；E097 改到 decoder 输入端后机制虽“在场”，放大的仍是幅度/均值方向而非 masked source token 残差内容。
- 新预注册（2026-12-31 起）改用 `source-usage-dual-endpoint-gate/v2`（`dev/common/source_usage_gate.py`）：`mechanism_path ∈ {z_path, source_sca, both}` 决定主端点（source_sca 用 `sd_z_own_donor_resid_effect`），输出功率诊断与 `content_mechanism_inconclusive_underpowered` 三态，并要求 `screen_early_gates`（promotion 级门提前到 screen）；历史 v1 裁决不追溯重判。
- 分类口径：`underpowered screen FAIL` 与 `definitively negative` 分开标注（E083 属前者）；下一主线是 lever 1——构造 token 级可预测的 source 残差任务/数据（编辑/重写/同模态上下文/动作轨迹），符合 Architecture §2.3 可预测性边界；在此之前不再做吸收层（lever 2）参数化。
