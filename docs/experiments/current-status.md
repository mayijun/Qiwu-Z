# 实验主线当前状态（默认入口）

> 本页只回答「现在到哪一步、当前最大问题、现行配方/默认开关、下一步优先级、哪些不能重试」；原始读数、协议与边界以各实验 `README.md` / `raw/` 与 [现行数学契约](../../math/current-contract.md) 为准。配套：[findings.md](findings.md)、[closed-directions.md](closed-directions.md)、[experiment-index/README.md](experiment-index/README.md)、[hypotheses.md](hypotheses.md)、[Experiments.md](../../Experiments.md)、[历史完整快照](archive/current-status-snapshot-2026-12-22.md)、[2026-12 更新详细记录](archive/experiment-updates-2026-12.md)。
> 维护规则：本页仅保留最新 5 条主线更新；更早更新与细节移入历史快照/archive，不在本页累积。

## 0. 最近主线更新（最新 5 条，倒序）

- **2026-12-23 C883 UWI（学习式置信度头 uncertainty）§2.2.294 `pilot_fail_stop_100`**：G0/G1/G2 PASS（source own CE `−0.1185`、zeroattn−own 转正、val256 raw `−0.586pp`/centered 持平、fit cos `+0.00306`）；G3 only fixed shared mean `0.11907343→0.11914445`（`+0.0596%` >1.00×）FAIL；G4 `uwise_head_learned_bias` FAIL（bf16 ckpt 在 8.0 处 ULP=0.0625 存回 8.0；权重全程 `0.99967–0.99991`、low fraction=0，未有效 downweight）。按预注册关闭学习头分支，不调参/不放宽门槛/不扩 200 步/不换名；`uncertainty_feedback` 为独立无头分支，C883 未测。详见 [C883 report](../../experiments/2026-12-23_c883-uwise-100-pilot/report.md)。
- **2026-12-23 C882 CAG-SM §2.2.293 `pilot_fail_stop_100`（按预注册关闭归档）**：G0 25/25、G1 14/14 PASS；G2 own CE `6.090006→6.209377`（+.119371>+.02）、zeroattn−own `+.0103→−.0873` FAIL；G3 shared mean +0.309% >1.00× FAIL；val256 raw/centered −0.59pp 仍在非劣内。门仅学到 `[a=.00836,b=−.16113]`（a≈0，近全局缩小 ~8%）；screen 33/33、smoke 43/43。已归档；不扩 200/300、不调参/改门/扩 seed/换名重试；§2.2.293 迁 `math/archive.md`，closed-directions §2.14；默认仍 TGC-RTA+SAP、`decoder_source_cos_gate=False`。详见 [C882 report](../../experiments/2026-12-23_c882-cag-100-pilot/report.md)。
- **2026-12-23 C881 LARM-SCA §2.2.292 `pilot_fail_stop_100`**：G0/G1/G3 PASS；G2 own CE `+.094826`、zeroattn−own 转负 FAIL；val256 raw/centered +1.37/+0.78pp、fixed shared −0.21%/private +2.02%、RTA fit 改善、门 α 未饱和。已归档；不扩/不调参；`decoder_source_key_mix=False`。详见 [C881 report](../../experiments/2026-12-23_c881-larm-100-pilot/report.md)。
- **2026-12-23 C880 DSKR §2.2.291 `pilot_fail_stop_100`**：G0/G1/G3 PASS；G2 仅 own CE `6.068333→6.105801`（+.037468>+.02）FAIL；source other−own/zeroattn 改善、fixed shared −0.69%/private −3.81%。已归档；`decoder_source_key_residual=False`。详见 [C880 report](../../experiments/2026-12-23_c880-dskr-100-pilot/report.md)。
- **2026-12-23 C878 DSVR §2.2.290 `pilot_fail_stop_100`**：G0/G1 PASS；G2 own CE `+.020090` 超门 0.00009、G3 shared `+1.349%` FAIL；val256 raw/centered −1.17/−1.95pp 仍非劣、source 两门正。已归档；`decoder_source_value_residual=False`。详见 [C878 report](../../experiments/2026-12-23_c878-dsvr-100-pilot/report.md)。
- **2026-12-23 C876 RSRA §2.2.289 独立 200 步 `extension_fail_stop_200`**：G0/G1/G3 PASS，唯一 G2 `rsrc_s200_zeroattn_pos` FAIL（zeroattn−own `+.04247→−.05286`）；语义/拟合/fixed shared 改善（raw +3.71pp、shared −1.89%）但 reader 残差注意力贡献转负。C875 100 步 67/67 PASS 未维持；已归档；§2.2.289 迁 `math/archive.md`、closed-directions §2.10；默认关。详见 [C876 report](../../experiments/2026-12-23_c876-rsra-200-extension/report.md)。

> 更早更新（C874/C869/C873/C872/C866/C863/C862/C860 等）完整记录见 [archive/experiment-updates-2026-12.md](archive/experiment-updates-2026-12.md)。

## 1. 当前最大问题（一句话）

C883 关闭 §2.2.294 学习式置信度头 `uncertainty` 分支；`uncertainty_feedback`（无头闭式负反馈）为独立分支，未由 C883 验证。**最大问题**：连续四个 decoder 直连源注意力路由/幅度机制（DSVR +0.0201、DSKR +0.0375、LARM +0.0948、CAG +0.1194；后三者 zeroattn 转负或恶化）均 own CE 失败；CAG 显示近全局 ~8% 幅度收缩也打破耦合；C883 学习头虽改善 source/fit，但未形成有效 downweight 且 fixed shared mean 以 +0.06% 越过 1.00×。下一步需新数学/证据方案解释并打破 decoder source 消息与 own CE/reader 的耦合，不得对已关闭定义调参/换名重试。

**现行默认背景**：TGC-RTA（`raw_teacher_mean_target_center=True` 仅 `raw_teacher_mean_weight>0` 生效）已由 C833/C834 300 步连续流 G2+G3 PASS 转默认；C835 确认 SAP 分支与 `semantic_pool_stopgrad_non_rta=1` 仍必要。`z_output_center=False`、`raw_teacher_mean_weight=0.0`、`raw_teacher_pgct_weight=0.0`、`raw_teacher_pgct_metric_norm="none"`、`raw_teacher_wc_weight=0.0`、`raw_teacher_bltca_weight=0.0`、`raw_teacher_obdc_weight=0.0`、`raw_teacher_cdnrd_weight=0.0`、`semantic_pool_token=False`（均需显式 opt-in）。

**历史主线关闭项**：目标—可预测性边界线（C784/C798/C800）、WC-RTA 长程联合门 C812 FAIL、PG-fiber C813 全负、C817 pooled CG-RC/CG-FCL-C 全负；CG-MCE Stage B2 pending（需独立 token 校准协议与另一次批准，C821/C822 不替代）。详见 [closed-directions.md](closed-directions.md)。

## 2. 当前状态速查

| 主题 | 当前结论（压缩） | 关键入口 |
|---|---|---|
| **最新主线（C874–C883）** | QLR-SAP、RSRA、DSVR、DSKR、LARM-SCA、CAG-SM 与 C883 学习式置信度头 UWI 均按预注册关闭；C883 学习头 G0/G1/G2 PASS、source/fit 改善，但 fixed shared mean +0.06% 与 bf16 bias 学习门 FAIL；均 opt-in 默认关、不调参/换名重试；`uncertainty_feedback` 独立分支未由 C883 验证 | [closed-directions §2.9–2.15](closed-directions.md)、[详细记录](archive/closed-directions-details.md) |
| **PGCT / BL-TCA / OBDC 线（已停）** | C836–C846 探针后 BL-TCA/OBDC/E-OBDC/BSP/CAS/DC-BSP/OGC 逐个 100 步 pilot 停止（仅 C866 100 步 PASS，C869 200 步 FAIL）；默认仍 TGC-RTA，全部关闭 | [findings A1](findings.md)、[closed-directions §2.7–2.8](closed-directions.md) |
| **TGC-RTA 默认化** | C833 seed42 / C834 seed44 连续流 300 步 G2/G3 PASS → `raw_teacher_mean_target_center` 默认 True（仅 weight>0、与 z_output_center 互斥）；C835 支架消融确认 SAP+stopgrad 必要 | [C833](../../experiments/2026-12-22_c833-c832-stream-continuous-replication/README.md)、[§2.2.271](../../math/dev.md#sec-2.2.271) |
| **SAP decoder 修复（默认已启用）** | C696–C713 三开关默认化（cosine/gate .2041/bound_out_unit）；C746–C749 去共模后 semantic centered 提升；C753 长程仅 G5 msg/h FAIL，C755–C769 训练期 cap/CE drift 未过 G1/G4，默认仍 `0.0/hard` | [C713](../../experiments/2026-12-19_c713-sap-defaultization-patch/README.md)、[C753](../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md)、[findings A4](findings.md) |
| **可预测性目标历史线（多数关闭）** | C784/C798/C800 错位；C793–C808 WC-RTA 探针/端到端多关闭；C812 长程联合门 FAIL；C813 PG-fiber 全负；C817 pooled 全负、CG-MCE Stage B2 pending | [closed-directions §2.4–2.6](closed-directions.md)、[C812](../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) |
| **反塌缩机制门（B=1）** | C761 可估计性边界；C764/C765/C770–C774/C787/788/C794 形状/谱/迹锚势冻结特征机制门通过（仅机制证据，不转端到端）；C742/C751 prototype 失败；C855 CD-NRD 阶段 1 探针 61/61 PASS | [findings A3](findings.md)、[experiment-index/anticollapse-geometry.md](experiment-index/anticollapse-geometry.md) |
| **Patch Policy / Z 变换 / Flow（DEV）** | C672–C688/C701 Push-T 2 epoch 证据；C705–C744 光度变换/Flow 条件目标大多 base gates FAIL，C763 条件泄漏诊断；未接入主模型/不转默认 | [findings A7/A8](findings.md)、[archive/findings-a8-z-transform.md](archive/findings-a8-z-transform.md) |
| **默认配置（生产）** | `decoder_source_cross_attn=True`、`decoder_cross_attn_lr_scale=25.0`、`gate_learnable=False`、`decoder_source_skip=0.0`、`qk_norm=cosine`、`gate_value=0.2041241452319315`、`bound_out_unit=True`、`raw_teacher_mean_target_center=True`（仅 weight>0）；其余见左列默认开关 | [config](../../model/config.py)、[current-contract](../../math/current-contract.md) |

## 3. 下一步优先级

1. **§2.2.294 逐 token 置信度加权 JEPA（DEV opt-in，默认关闭）**：已实现 `jepa_loss_kind="uncertainty"` 与 `uncertainty_feedback`（闭式负反馈 `w*=clip(prior/e,w_min,1)`；Lean 29 条过；CPU 单测+B=1/g=4 微模型冒烟通过）；默认仍 cosine、旧 ckpt 键不变；待独立预注册 GPU smoke/100 步 pilot，未验证前不宣称收益或改默认。
2. **CD-NRD §2.2.281**：阶段 1 C855 探针 61/61 PASS（交互项 iota 显著为负）；下一步另立阶段 2 预注册（opt-in 实现+CPU/GPU smoke，默认关），阶段 2 过再考虑阶段 3 100 步 pilot；禁止跳阶。
3. **CG-MCE Stage B2（等待批准）**：需独立 token 校准协议与另一次用户批准，C821/C822 不替代；不重试 C817 pooled CG-RC/CG-FCL-C。
4. **新机制提案约束**：连续 4 个 decoder 源路由/幅度机制 own CE 失败；任何新候选须先新数学推导+Lean+独立预注册，覆盖 own CE 保护、zeroattn 正向与 100→200 步稳定性；不调参/换名重试已关闭定义。
5. **文档维护**：实验结束只在 findings 追加 1–3 句压缩条目、更新本页最近 5 条与方向页；旧细节入 archive，先跑 `python3 scripts/check_repo_hygiene.py --budget` 自查。

## 4. 不能重试 / 已关闭

- 见 [closed-directions.md](closed-directions.md)：§2.1 暂停清单、§2.2 2026-12-16 关闭族、§2.3 C676、§2.4 C813、§2.5 C812、§2.6 C817、§2.7 C849–C860 分块私有目标、§2.8 C869、§2.9 C874 QLR-SAP、§2.10–2.14 RSRA/DSVR/DSKR/LARM-SCA/CAG-SM。详细读数见 [closed-directions-details.md](archive/closed-directions-details.md)。
- 不换名重扫已固定超参网格、不放松/事后提高阈值、不把离线探针通过写成端到端收益。
