# 已关闭方向与停止清单（原 §2）

> 本清单整合 2026-12-09 暂停清单与后续读数关闭项；除非出现新数学前提、不同统计单位或新证据，不要换名重试。逐项完整读数/边界见 [closed-directions-details.md](archive/closed-directions-details.md)；默认状态与下一步见 [current-status.md](current-status.md)。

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

### 2.5 2026-12-21 C812 预注册长程联合门停止项

- 停止 C812 四臂联合门（WC-RTA shared-only soft32_rho2 + cap1.95/0 × seed44/43，s600→s1800 fresh stream）：裁决 `c812_joint_gate_fail`，cap `cap_seed_mixed_or_inconclusive`；不追跑、不加 seed/臂/加长、不改 G4 阈值后重判。
- 不关闭 WC-RTA 本身或所有反塌缩秩门；C819 归因仅 post-hoc，对可预测 μ 设秩地板需新数学/Lean/预注册。默认仍 cap `0.0/hard`、WC-RTA opt-in。

### 2.6 2026-12-22 C817 pooled CG-RC / CG-FCL-C 停止项

- 停止在 C817 冻结包/特征表/阈值/seeds/估计量/分母下修补 pooled CG-RC 与 CG-FCL-C：裁决 `context_conditional_fiber_all_negative`、`selection=null`（CG-RC 败 G_C3/G_C4，CG-FCL-C 另败 G_C2）。
- 不关闭 CG-MCE token 级 Stage B2（需独立 token 校准协议与另一次批准，C821/C822 不替代），也不关闭新条件变量路线。

### 2.7 2026-12-22 C849/C852/C854/C858/C860 分块私有目标当前定义停止项

- 停止 BL-TCA §2.2.278（C849）、OBDC §2.2.279（C852）与 E-OBDC §2.2.280（C854）当前 100 步定义：G2 语义非劣与/或 G3 固定目标 FAIL；不扩 200/seed、不调 λ_p/α/γ/权重/基/operator/门、不换名重试。
- 停止 BSP-E-OBDC §2.2.282（C858）与 CAS-BSP §2.2.283（C860）当前定义：C858 语义非劣与 private 绝对 rel_zero 2.554 FAIL；C860 语义非劣/source zeroattn/shared FAIL，s≈.02 压低私有梯度（静态 OLS 最优≠在线可学性）。
- 不关闭“保留全 d TGC-RTA 语义锚+有界私有项”、块保持/参数解耦与私有幅度校准方向；重开须新数学/Lean 处理校准—梯度解耦、语义非劣与 source 稳定性后再预注册。

### 2.8 2026-12-22 C869 DC-BSP + OGC/ZOC 200 步扩展停止项

- 停止 C869 独立 200 步扩展（`extension_fail_stop_200`）：C866 100 步全门 PASS 未维持——G2 raw 语义差 −6.25pp miss 1.25pp、G3 shared +3.36% >1.00×；private −94.18%/rel_zero 过。不扩 300/400、不调参/改门/换名。
- 不否定 §2.2.285 有限代数或 OGC 真实执行；重开须新数学/Lean 解释 100→200 反转与 shared/private 权衡（[DEV §2.2.285](../../math/dev.md#sec-2.2.285)）。

### 2.9 2026-12-23 C874 QLR-SAP 当前定义停止项

- 停止 QLR-SAP §2.2.288 当前定义（C874 `pilot_fail_stop_100`）：G0/G1/G3 PASS，仅 G2 `qlr_s100_zeroattn_noninferior_0.02` FAIL（zeroattn delta `.0666→.0367`，差 .00997）；拟合/语义改善。不扩 200/调参/调倍率/扩 seed/改门/换名。
- 不关闭 SAP 查询优化/头解耦方向；重开须新数学/Lean 处理“语义拟合加速 vs decoder 源消费”耦合。默认 `semantic_pool_query_lr_scale=0.0`。

## 2.10 RSRA（读者源残差注意力，§2.2.289，C875/C876 关闭）

- 定义：仅 `CrossModalReader._attend` 对有效源 token 去均值读 `Z=sg(s)+r`，decoder 直连源/CE 仍读完整 Z；无新参数/state，默认关闭。
- 关闭依据：C875 100 步 67/67 PASS；C876 独立 200 步 `extension_fail_stop_200`，唯一 G2 `rsrc_s200_zeroattn_pos` FAIL（zeroattn−own `−.0529`），reader 残差注意力贡献转负。禁止调参/改门/扩 seed/换名重试；`reader_source_residual=False`。
- 证据：[C876 report](../../experiments/2026-12-23_c876-rsra-200-extension/report.md)、[archive §2.2.289](../../math/archive.md#sec-2.2.289)。

## 2.11 DSVR（解码器直连源值残差化，§2.2.290，C878 关闭）

- 定义：仅 `SourceCrossAttention` V 投影按有效源 token 去均值（K/权重、reader/CE 全 Z），无新参数/state，默认关闭。
- 关闭依据：C878 100 步 `pilot_fail_stop_100`：G2 own CE `+.02009` 超门、G3 shared `+1.35%` >1.00×。禁止调参/扩步/扩 seed/改门/换名；`decoder_source_value_residual=False`。
- 证据：[C878 report](../../experiments/2026-12-23_c878-dsvr-100-pilot/report.md)、[archive §2.2.290](../../math/archive.md#sec-2.2.290)。

## 2.12 DSKR（解码器直连源键残差化，§2.2.291，C880 关闭）

- 定义：仅 `SourceCrossAttention` K 投影按有效源 token 去均值（V/reader/CE 全 Z；要求 cosine qk），无新参数/state，默认关闭。
- 关闭依据：C880 100 步 `pilot_fail_stop_100`：仅 G2 `dskr_s100_own_ce_noninferior_ctrl_0.02` FAIL（own CE `+.03747`>+.02），其余门过。禁止调参/扩步/扩 seed/改门/换名；`decoder_source_key_residual=False`。
- 证据：[C880 report](../../experiments/2026-12-23_c880-dskr-100-pilot/report.md)、[archive §2.2.291](../../math/archive.md#sec-2.2.291)。

## 2.13 LARM-SCA（可学习逐头凸混合源注意力路由，§2.2.292，C881 关闭）

- 定义：每头 gate logit（0 init）混合完整 K 与有效 token 去均值残差 K 消息（同完整 V）；+H 参数/1 state key，默认关闭。
- 关闭依据：C881 100 步 `pilot_fail_stop_100`：G2 own CE `+.0948`、zeroattn−own 转负 FAIL；G0/G1/G3 过、门未饱和。禁止调参/改初值/改门/扩 seed/换名；`decoder_source_key_mix=False`。
- 证据：[C881 report](../../experiments/2026-12-23_c881-larm-100-pilot/report.md)、[archive §2.2.292](../../math/archive.md#sec-2.2.292)。

## 2.14 CAG-SM（余弦对齐门控的源消息幅度残差，§2.2.293，C882 关闭）

- 定义：逐 token 门 `g_t=2σ(a cos(h_t,m_t)+b)` 缩放 out_proj 后消息；`a=b=0` 恒等基线，不改 K/V/注意力/方向；+2 标量/1 state key，默认关闭。
- 关闭依据：C882 100 步 `pilot_fail_stop_100`：G2 own CE `+.1194`、zeroattn 转负、G3 shared `+.31%` FAIL；门学到 `a≈.008, b≈−.161`（近全局缩小 ~8%）。禁止调参/改初值/改门/扩 seed/换名；`decoder_source_cos_gate=False`。
- 证据：[C882 report](../../experiments/2026-12-23_c882-cag-100-pilot/report.md)、[archive §2.2.293](../../math/archive.md#sec-2.2.293)。

## 2.15 UWI（学习式置信度头加权 JEPA，§2.2.294，C883 关闭）

- 定义：`jepa_loss_kind="uncertainty"`，预测器新增标量置信度头（weight `[1,1024]` 零初始化、bias `[1]=8.0`），逐 token 置信度权重 `w=exp(-4)+(1-exp(-4))σ(a·h+b)`，损失 `w(1-cos)-0.25 log w`；仅 opt-in，默认 `cosine` 且旧 ckpt 键不变。注意：同 §2.2.294 的 `uncertainty_feedback` 是无头闭式负反馈独立分支，C883 未测试、未据此关闭。
- 关闭依据：C883 100 步 `pilot_fail_stop_100`：G0/G1/G2 PASS（source own CE `−0.1185`、zeroattn−own 转正、val256 raw `−0.59pp`/centered 持平、fit 改善），但 G3 fixed shared mean `+0.0596%`（`0.11907343→0.11914445`）越过严格 `1.00×` 门槛 FAIL；G4 `uwise_head_learned_bias` FAIL（保存 ckpt bias 仍为 8.0；bf16 在 8.0 处 ULP=0.0625，且权重全程 `0.99967–0.99991`、low fraction=0，机制未形成有效 downweight）。按预注册不调参、不放宽门槛、不扩 200 步、不换名重试；学习头分支关闭，`jepa_loss_kind="uncertainty"` 保留关闭 opt-in。
- 证据：[C883 report](../../experiments/2026-12-23_c883-uwise-100-pilot/report.md)。
- 补充关闭 UFB（同 §2.2.294 的无头闭式反馈分支，C885）：100 步 `pilot_fail_stop_100`；G0/G1/G3/G4 PASS，G2 source own CE `6.131116→6.349640`（+.218524>+.02）且 zeroattn−own 转负 `+.089260→−.082801`。不调参/放宽门槛/扩 200/换名；默认仍 `jepa_loss_kind="cosine"`。证据：[C885 report](../../experiments/2026-12-23_c885-ufb-100-pilot/report.md)。

## 2.17 CCOSF（decoder 源正交帧，§2.2.296，C900 关闭）

- 定义：decoder `SourceCrossAttention` 消息 `m` 经逐 token 块对角正交帧 `m_eff=R(θ)m` 后再走固定 gate 残差；W `[d/2,d]` 零初始化、专用 base-lr 组，opt-in 默认 `decoder_source_orthogonal_frame=False`。
- 关闭依据：C900 100 步预注册（用户批准 A1/B1，冻结 SHA `3e0ca3d4…f172`，seed42/B=1/g=4）`pilot_fail_stop_100`：B1 source_decidable grounded accuracy `35/497 → 36/497`（Δ +0.00201，CI [0,+.00604]，< +0.03 且非改善），A `text_self_ce` Δ +0.183 > +0.10，C donor change agreement Δ −0.0564 < −0.03；仅 contradiction 非劣、A image_mse 略好、fixed shared/private（−0.48%/+2.77%）与结构/guard（accept 81/reject 19）PASS。按预注册停止，不扩 200 步、不调阈值/参数/seed、不换名重试；不改生产默认与 `math/current-contract.md`。
- 证据：[C900 report](../../experiments/2026-12-23_c900-ccosf-pilot100/report.md)、[DEV §2.2.296](../../math/dev.md#sec-2.2.296)。

## 2.16 CD-NRD / RTA-SP-CDNRD（§2.2.281 / §2.2.286，C864/C867/C868/C873 关闭）

- 定义：§2.2.281 条件 dropout 嵌套残差分解 + 在线可预测性场，默认关 `raw_teacher_cdnrd_weight=0.0`；§2.2.286 后继 RTA-SP-CDNRD 变体 A（每步显式 TGC-RTA 主锚点 + predictor-only 辅助项），默认关 `raw_teacher_cdnrd_rta_sp=0`、`raw_teacher_cdnrd_rta_sp_lambda=0.0`。
- 关闭依据：§2.2.281 阶段 3 C864 两臂与 C867 三臂均 `pilot_fail_stop_100`：G0/G1 通过，但 CD-NRD 处理臂 G2 语义 val256 raw/centered 比 ctrl 低 12–16pp、train256 低 15–18pp，G3 shared 高 25–26%、private image 超 1.10×；uniform 与 soft 失败幅度接近，问题在基础目标稀释/耦合而非软权重公式。后继 §2.2.286 变体 A C868 100 步全门 PASS，但独立 200 步 C873 `extension_fail_stop_200`：G0/G1/G2 PASS，唯一 G3 `rtasp_s200_shared_mean_noninferior_1.00x` FAIL（shared mean `.0913397→.0916352`，+0.3235%）。不扩 300/不调参/不改门/不换名重试；默认不变。
- 证据：[C864 README](../../experiments/2026-12-22_c864-cdnrd-stage3-softweight-pilot/README.md)、[C867 verdict](../../experiments/2026-12-22_c867-cdnrd-stage3-control-three-arm-pilot/verdict.json)、[C868 report](../../experiments/2026-12-22_c868-rta-sp-cdnrd-variant-a-two-arm-pilot/report.md)、[C873 report](../../experiments/2026-12-23_c873-rta-sp-cdnrd-variant-a-200-extension/report.md)、[DEV §2.2.281](../../math/dev.md#sec-2.2.281)、[DEV §2.2.286](../../math/dev.md#sec-2.2.286)。
