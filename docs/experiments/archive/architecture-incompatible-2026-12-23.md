# 与当前 Architecture.md 不兼容的实验记录（归档）

- 归档日期：2026-12-23。
- 依据：[Architecture.md](../../../Architecture.md) 的硬约束（§1.3 不预设固定语义槽/维度、§2.1 可学习几何、§2.2 解码器/读取器只读共同 Z、§2.3 可预测性边界由学习确定、不预设固定子空间划分或硬阈值二分、§2.5 记忆只作训练指南针、§2.6 重建评测输入集合必须与目标匹配）与过时评测/目标口径。
- 处理：从现行 `current-status.md`、`findings.md`、`closed-directions.md` 与 `experiment-index/` 移入本页；不删除本地实验目录与原始读数，保留历史链接供回查，**不再作为现行结论、默认配置或下一步依据**。
- 相关历史快照与细节仍在 [current-status-snapshot-2026-12-22.md](current-status-snapshot-2026-12-22.md)、[findings-snapshot-2026-12-22.md](findings-snapshot-2026-12-22.md)、[closed-directions-details.md](closed-directions-details.md)、[experiment-index-history.md](experiment-index-history.md)。

## G1a. 固定 CCA / WC-RTA / PSA 线性子空间目标（违反 §2.3 不预设固定子空间划分、由学习确定；§2.1 可学习几何）

| 实验 | 原记录摘要 | 原状态/裁决 |
|---|---|---|
| [C784 · C784 语义对齐目标一致性审计](../../../experiments/2026-12-20_c784-semantic-target-consistency/README.md) | C784 语义对齐目标一致性审计 |  |
| [C785 · C785 可预测子空间对齐（PSA）：RTA 目标只约束教师跨模态共享分量](../../../experiments/2026-12-20_c785-psa-predictable-subspace-alignment/README.md) | C785 可预测子空间对齐（PSA）：RTA 目标只约束教师跨模态共享分量 |  |
| [C789 · C789 teacher private residual 的可预测性层级归因 + native Z 语义自足性](../../../experiments/2026-12-20_c789-residual-layer-and-native-self-sufficiency/README.md) | C789 teacher private residual 的可预测性层级归因 + native Z 语义自足性 |  |
| [C790 · C790 分级/软权重 canonical readout 探针](../../../experiments/2026-12-20_c790-graded-shared-target-probe/README.md) | C790 分级/软权重 canonical readout 探针 |  |
| [C791 · C791 教师固定 CCA 基下的 WC-RTA 本地目标探针](../../../experiments/2026-12-20_c791-wc-rta-fixed-basis-probe/README.md) | C791 教师固定 CCA 基下的 WC-RTA 本地目标探针 |  |
| [C792 · C792 WC-RTA opt-in 实现与本地 B=1 冒烟](../../../experiments/2026-12-20_c792-wc-rta-optin/README.md) | C792 WC-RTA opt-in 实现与本地 B=1 冒烟 |  |
| [C793 · C793 WC-RTA soft32_rho2 端到端 A0/A1 对照](../../../experiments/2026-12-20_c793-wc-rta-end-to-end/README.md) | C793 WC-RTA soft32_rho2 端到端 A0/A1 对照 |  |
| [C795 · C795 C793 A0/A1 的 shared/private 几何分解](../../../experiments/2026-12-21_c795-c793-geometry-decomposition/README.md) | C795 C793 A0/A1 的 shared/private 几何分解 |  |
| [C796 · C796 C793 A0/A1 shared/private/full 检索诊断](../../../experiments/2026-12-21_c796-c793-private-shared-retrieval/README.md) | C796 C793 A0/A1 shared/private/full 检索诊断 |  |
| [C797 · C797 归一化权重 WC-RTA soft32_rho2 端到端 A1 对照](../../../experiments/2026-12-21_c797-wc-rta-normalized/README.md) | C797 归一化权重 WC-RTA soft32_rho2 端到端 A1 对照 |  |
| [C798 · C798 C797 A0/A1 private 补空间 tail33-64 vs rest>64 分解 + KRR 可预](../../../experiments/2026-12-21_c798-c797-private-subspace-split/README.md) | C798 C797 A0/A1 private 补空间 tail33-64 vs rest>64 分解 + KRR 可预测性诊断 |  |
| [C799 · C799 三种朴素非线性目标候选本地探针（C753/C749）](../../../experiments/2026-12-21_c799-nonlinear-target-candidates-local/README.md) | C799 三种朴素非线性目标候选本地探针（C753/C749） |  |
| [C800 · C800 rest>64 子空间的 C783 最小对语义 margin](../../../experiments/2026-12-21_c800-rest64-pair-semantics/README.md) | C800 rest>64 子空间的 C783 最小对语义 margin |  |
| [C801 · C801 C797 A1 vs C793 A0 的 C783 最小对语义 margin（远端只读探针）](../../../experiments/2026-12-21_c801-c797-pair-semantics/README.md) | C801 C797 A1 vs C793 A0 的 C783 最小对语义 margin（远端只读探针） |  |
| [C802 · C802 联合 pair cosine 几何的 C783 层内相关诊断](../../../experiments/2026-12-21_c802-joint-pair-cosine-geometry/README.md) | C802 联合 pair cosine 几何的 C783 层内相关诊断 |  |
| [C803 · C803 C797 A1 vs C793 A0 的可预测分量 held-out 探针](../../../experiments/2026-12-21_c803-predictability-probe/README.md) | C803 C797 A1 vs C793 A0 的可预测分量 held-out 探针 |  |
| [C804 · C804 eval1024 上复现 C803 的可预测分量探针](../../../experiments/2026-12-21_c804-eval1024-predictability/README.md) | C804 eval1024 上复现 C803 的可预测分量探针 |  |
| [C805 · C805 多 split 可预测分量稳健性探针](../../../experiments/2026-12-21_c805-predictability-multisplit/README.md) | C805 多 split 可预测分量稳健性探针 |  |
| [C806 · C806 按可预测性门重新评估 C797](../../../experiments/2026-12-21_c806-predictability-gated-c797/README.md) | C806 按可预测性门重新评估 C797 |  |
| [C807 · C807 seed43 可预测性门多 seed 验证](../../../experiments/2026-12-21_c807-c797-predictability-multiseed/README.md) | C807 seed43 可预测性门多 seed 验证 |  |
| [C808 · C808 C797 跨 seed 可预测性综合](../../../experiments/2026-12-21_c808-c797-cross-seed-synthesis/README.md) | C808 C797 跨 seed 可预测性综合 |  |
| [C812 · C812 WC-RTA shared-only `soft32_rho2` 固定配方 × cap1.95/0 hard](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 WC-RTA shared-only `soft32_rho2` 固定配方 × cap1.95/0 hard × seed44/43 长程配对联合门 | 联合门 FAIL（两 cap-on 臂 G4 图像 PR 绝对门）；G1/G2 绝对/G3/G5 与 decoder/source 全过；cap 裁决 `cap_seed_mixed_or_inconclusive`：cap-off 两臂图像秩同步收缩、s43 cap-off 另越 `msg/h`/G2 roll 界；不产生 cap 必需性结论、不改默认（W |
| [C819 · C819 C812 两臂可预测-残差子空间归因（cross-fitted KRR μ/r、PR/effrank/trac](../../../experiments/2026-12-21_c819-c812-predictable-residual-attribution/README.md) | C819 C812 两臂可预测-残差子空间归因（cross-fitted KRR μ/r、PR/effrank/trace） | 冻结 `mixed_partial_attribution`；8/8 可预测分量保留（PR `.88–.95×`、trace `1.10–1.26×`、R²(μ) `.8338/.9157`），残差 trace `.54–.57×`、private trace `.31–.46×`；edited-token/decoder PASS；G4 全空间门误伤残差收 |

## G1b. PGCT 固定教师算子 / 固定教师基分解（违反 §2.3 固定划分/硬分块由学习确定）

| 实验 | 原记录摘要 | 原状态/裁决 |
|---|---|---|
| [C836 · C836 PGCT 候选 K 独立冻结特征探针（C817 cal256）：共享/私有增益成立，但非线性 rest64 与](../../../experiments/2026-12-22_c836-pgct-k-frozen-probe/README.md) | C836 PGCT 候选 K 独立冻结特征探针（C817 cal256）：共享/私有增益成立，但非线性 rest64 与 q 和容差未过门 |  |
| [C837 · C837 PGCT 线性残差化非线性增量探针（Flickr val1000 rows[768,1000)）：预注册全门](../../../experiments/2026-12-22_c837-pgct-linear-residualized-nonlinear/README.md) | C837 PGCT 线性残差化非线性增量探针（Flickr val1000 rows[768,1000)）：预注册全门 PASS |  |
| [C838 · C838 PGCT 在线可用 masked-view 同模态上下文探针（train rows[27488,28000)）](../../../experiments/2026-12-22_c838-pgct-masked-context-probe/README.md) | C838 PGCT 在线可用 masked-view 同模态上下文探针（train rows[27488,28000)）：预注册主门全 PASS |  |
| [C840 · C840 候选 K PGCT 固定/在线两阶段岭条件均值算子 + stop-grad 单目标损失实现](../../../experiments/2026-12-22_c840-pgct-operator-implementation/README.md) | C840 候选 K PGCT 固定/在线两阶段岭条件均值算子 + stop-grad 单目标损失实现 |  |
| [C841 · C841 真实 0.3B 固定 PGCT 算子校准 + 独立 C838 验证 + B=1 GPU 1-step smok](../../../experiments/2026-12-22_c841-pgct-real-operator-smoke/README.md) | C841 真实 0.3B 固定 PGCT 算子校准 + 独立 C838 验证 + B=1 GPU 1-step smoke |  |
| [C842 · C842 PGCT-fixed vs TGC-RTA 100 步 B=1 pilot（seed42，预注册两臂）](../../../experiments/2026-12-22_c842-pgct-fixed-100-pilot/README.md) | C842 PGCT-fixed vs TGC-RTA 100 步 B=1 pilot（seed42，预注册两臂） |  |
| [C843 · C843 PGCT 度量迹归一化实现 + 离线/GPU 1-step smoke（默认仍 none）](../../../experiments/2026-12-22_c843-pgct-trace-metric-implementation/README.md) | C843 PGCT 度量迹归一化实现 + 离线/GPU 1-step smoke（默认仍 none） |  |
| [C844 · C844 PGCT-trace vs TGC-RTA 100 步 B=1 pilot（seed42，预注册两臂，归一化度](../../../experiments/2026-12-22_c844-pgct-trace-100-pilot/README.md) | C844 PGCT-trace vs TGC-RTA 100 步 B=1 pilot（seed42，预注册两臂，归一化度量） |  |
| [C846 · C846 §2.2.277 OOD-PGCT 独立校准/评估冻结特征探针（新 train rows[16000,1651](../../../experiments/2026-12-22_c846-ood-pgct-independent-probe/README.md) | C846 §2.2.277 OOD-PGCT 独立校准/评估冻结特征探针（新 train rows[16000,16512) 512 images×5）：G1 共享语义 FAIL，G2 私有/非线性 PASS |  |

## G1c. BL-TCA / OBDC / E-OBDC / BSP / CAS-BSP / DC-BSP / OGC 固定硬分块（违反 §2.3 不预设固定子空间划分或硬阈值二分）

| 实验 | 原记录摘要 | 原状态/裁决 |
|---|---|---|
| [C847 · §2.2.278 BL-TCA 公共子空间共享锚+私有通道独立冻结探针（rows[22000,22512) 512×5）](../../../experiments/2026-12-22_c847-bltca-shared-anchor-probe/README.md) | §2.2.278 BL-TCA 公共子空间共享锚+私有通道独立冻结探针（rows[22000,22512) 512×5） | `probe_pass_bltca_anchor`：G0–G3 PASS；centered `.615/.459` mean .537（相对 .809）、泄漏 .369/.348、交叉项 .209/.147、nl 保留 .167/.122；未实现 |
| [C848 · §2.2.278 BL-TCA 双通道目标 opt-in 实现与 B=1 smoke](../../../experiments/2026-12-22_c848-bltca-optin-smoke/README.md) | §2.2.278 BL-TCA 双通道目标 opt-in 实现与 B=1 smoke | `smoke_pass`：固定 basis/算子非持久、共享 Q_k^T 初始化/私有零初始化读出头、私有均值 buffer、默认 weight=0；CPU 99 passed/11 subtests；GPU action all PASS |
| [C849 · §2.2.278 BL-TCA 冻结目标 val512 读出探针（固定 C841 中心/基/算子；共享 Q_k^T z](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 冻结目标 val512 读出探针（固定 C841 中心/基/算子；共享 Q_k^T z + 私有 2 折 ridge） | `pilot_fail_stop_100`：shared fixed loss .614→.698、private ridge .555→.587（均变差）；shared head 漂移 4.34%/rank 109；private head 有效秩 18.9/18.0；训练 loss 降但 held-out 对齐降 |
| [C850 · §2.2.279 OBDC 独立冻结特征探针（fixed orthogonal split \(Q=[Q_s,Q_p]\](../../../experiments/2026-12-22_c850-obdc-stage1-probe/README.md) | §2.2.279 OBDC 独立冻结特征探针（fixed orthogonal split \(Q=[Q_s,Q_p]\)，train rows[24000,24512) 512×5） | `probe_pass_obdc_stage1`：G0–G4 75/75 PASS；shared anchor mean `.6234`/rel `.8363`，z* `.6285`（vs anchor `+.0051`），private retention `.461/.744`，OOF p_perp R² `.758/.505`（full−shared  |
| [C851 · §2.2.279 OBDC opt-in 实现 + B=1 GPU smoke + 参数梯度耦合审计（p0h_s400，](../../../experiments/2026-12-22_c851-obdc-optin-smoke/README.md) | §2.2.279 OBDC opt-in 实现 + B=1 GPU smoke + 参数梯度耦合审计（p0h_s400，固定 Q_s/Q_p） | `smoke_pass_obdc_optin` 24/24 PASS；CPU 104 passed + 11 subtests；loss `21.6495`、OBDC part `17.2451`、Z 梯度余弦 `-6.04e-9/+2.73e-9`、参数梯度余弦 `1.66e-4`（6 张量）、峰值 5883.5MB；默认关闭 |
| [C852 · §2.2.279 OBDC 预注册 100 步两臂 pilot（TGC-RTA 对照 vs OBDC 替换，B=1/g=](../../../experiments/2026-12-22_c852-obdc-100-pilot/README.md) | §2.2.279 OBDC 预注册 100 步两臂 pilot（TGC-RTA 对照 vs OBDC 替换，B=1/g=4/seed42） | `pilot_fail_stop_100`：G0/G1 PASS；G2 FAIL（val256 raw mean `.4395→.0977`、centered `.4629→.1074`；train256 同步 `.4727→.1055`）；G3 shared fixed loss FAIL（`.6110→.8455` 变差 +38.4%；private 相 |
| [C853 · §2.2.280 E-OBDC opt-in 实现 + CPU 105 passed + B=1 GPU 1-step](../../../experiments/2026-12-22_c853-eobdc-optin-smoke/README.md) | §2.2.280 E-OBDC opt-in 实现 + CPU 105 passed + B=1 GPU 1-step smoke（无 α/λ 等权欧氏 MSE） | `smoke_pass_eobdc_optin`：27/27 checks；loss `5.0179`、audit 私有份额 `31.13%`、欧氏目标差 0、Z 梯度余弦 `-6.1e-10/+7.0e-9`、grad norm `29.77` 有限；默认 trace/关闭、无 ckpt |
| [C854 · §2.2.280 E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs E-OBDC 等权欧氏，B=1/](../../../experiments/2026-12-22_c854-eobdc-100-pilot/README.md) | §2.2.280 E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs E-OBDC 等权欧氏，B=1/g=4/seed42）与固定目标 val512 探针 | `pilot_fail_stop_100`：G0/G1/G2 PASS、G3 FAIL 停在 100；val256 raw mean `.4395→.3965`、centered `.4531→.4160`（非劣/绝对门过；C852 `.0977/.1074`），own-minus-other `.3236/.3566`；G3 shared `.11676→ |
| [C856 · §2.2.282 BSP-SAP 分块双查询双头语义池化 opt-in B=1 GPU 1-step smoke（p0h](../../../experiments/2026-12-22_c856-bsp-sap-optin-smoke/README.md) | §2.2.282 BSP-SAP 分块双查询双头语义池化 opt-in B=1 GPU 1-step smoke（p0h_s400，TGC/E-OBDC 公共配方）与全可训练参数解耦审计 | `1-step smoke PASS 35/35`：2 个 block-split semantic_pool（k*=109/private=147），`bsp_param_count=396800`，块读出相对误差 5.55e-7；全可训练参数仅 12+12 个 SAP 张量获 OBDC shared/private 梯度，参数 cos -9.12e-8， |
| [C858 · §2.2.282 BSP-E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs 分块双查询双头 BSP-](../../../experiments/2026-12-22_c858-bsp-eobdc-100-pilot/README.md) | §2.2.282 BSP-E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs 分块双查询双头 BSP-E-OBDC，B=1/g=4/seed42；冻结内名 C857，归档改名避并行冲突） | `pilot_fail_stop_100`：G0/G1 PASS、G2/G3 FAIL 停 100；G2 语义非劣 FAIL（val raw mean `.4141→.3320` -8.20pp、centered `.4395→.3887` -5.08pp；绝对门/own-minus-other `.311/.338`/train256 `.385/.412 |
| [C859 · §2.2.283 CAS-BSP 私有分支因果最小二乘幅度校准 opt-in B=1 GPU 1-step smoke（](../../../experiments/2026-12-22_c859-cas-bsp-optin-smoke/README.md) | §2.2.283 CAS-BSP 私有分支因果最小二乘幅度校准 opt-in B=1 GPU 1-step smoke（warmup=0 触发首步更新） | `smoke PASS 38/38`：两池持久 `private_scale` + `private_shrink_{P,C,T,count}` buffers、非 grad；首步 buffers 与 captured z/target OLS `P=.274593/C=-.005889/T=.005184`（img）、`.053318/-.002362/. |
| [C860 · §2.2.283 CAS-BSP 私有分支因果 OLS 幅度校准 100 步两臂 pilot（TGC-RTA 对照 vs](../../../experiments/2026-12-22_c860-cas-bsp-100-pilot/README.md) | §2.2.283 CAS-BSP 私有分支因果 OLS 幅度校准 100 步两臂 pilot（TGC-RTA 对照 vs CAS-BSP，B=1/g=4/seed42；原冻结 prereg `cf51ee63…`，分析书记 `e53a4e5d…`） | `pilot_fail_stop_100`：G1 20/20 PASS；G2 语义非劣 FAIL（val256 raw `.3574` vs ctrl `.4277` -7.03pp、centered `.4004` vs `.4531` -5.27pp）且 source zeroattn 两臂负（ctrl `-.04058`/cas `-.01459`）； |
| [C861 · §2.2.284 DC-BSP opt-in 实现 + B=1 GPU 1-step smoke（raw-space 私](../../../experiments/2026-12-22_c861-dc-bsp-optin-smoke/README.md) | §2.2.284 DC-BSP opt-in 实现 + B=1 GPU 1-step smoke（raw-space 私有平方损失 `y_pr/s_det` + detached 输出校准，默认关闭/旧路径不变） | `smoke PASS 42/42`：初始 s=1 raw/calibrated 私有损失逐位相等（img `.291554`/txt `.066955`）；loss `4.257317`、OBDC `.594285`、shared/private `.415031/.179254`；首步统计 P/C/T 与 captured target 精确一致、C<0 |
| [C862 · §2.2.284 DC-BSP 阶段 3 100 步两臂 pilot（ctrl TGC-RTA vs DC-BSP，B=](../../../experiments/2026-12-22_c862-dc-bsp-100-pilot/README.md) | §2.2.284 DC-BSP 阶段 3 100 步两臂 pilot（ctrl TGC-RTA vs DC-BSP，B=1/g=4/seed42，同 C860 严格 G2/G3 门 + 审计脚本修正） | `pilot_fail_stop_100`：G0 正确拦截处理未施加臂（dc ckpt `raw_loss=0`、raw/calibrated 分离 0；dc 实跑 CAS-BSP 复现 C860：shared `.12156`、private `.00957`、rel_zero `.9665/.9807` mean `.9736`；G2 语义 -8.01/ |
| [C863 · §2.2.284 DC-BSP 修复 CLI 接线后新独立预注册 100 步两臂 pilot（ctrl TGC-RTA](../../../experiments/2026-12-22_c863-dc-bsp-100-pilot/README.md) | §2.2.284 DC-BSP 修复 CLI 接线后新独立预注册 100 步两臂 pilot（ctrl TGC-RTA vs DC-BSP，B=1/g=4/seed42，同 C862 门/配方/数据，唯一差接线修复+回归测试） | `pilot_fail_stop_100`：G0 PASS（`raw_loss=1`、分离 `.820/.667`、scale `.108/.121`）、G1 PASS、G3 PASS（shared `-0.19%`、private `-93.09%`、rel_zero `.9099/.9647/.9373` 首过）、G2 仅 raw_mean 非劣差 0. |
| [C865 · C865 DC-BSP + OGC/ZOC opt-in B=1 GPU 1-step smoke（§2.2.285，2](../../../experiments/2026-12-22_c865-dc-bsp-ogc-optin-smoke/README.md) | C865 DC-BSP + OGC/ZOC opt-in B=1 GPU 1-step smoke（§2.2.285，2026-12-22） |  |
| [C866 · §2.2.285 OGC/ZOC 输出因果均值规范固定 + DC-BSP 阶段 3 新独立预注册 100 步两臂 pil](../../../experiments/2026-12-22_c866-dc-bsp-ogc-100-pilot/README.md) | §2.2.285 OGC/ZOC 输出因果均值规范固定 + DC-BSP 阶段 3 新独立预注册 100 步两臂 pilot（ctrl TGC-RTA 同 C863 不变 vs dc 冻结 C863 DC-BSP + `z_output_center=1` window200 + `raw_teac | `pilot_pass_continue_200`：G0 16/16 PASS（dc online `z_out_mean_count=400`、norm `.3698/.4123`、target/anchor 无 buffer；ctrl 无 z_out keys；`raw_loss=1`、`bsp_param_count=396800`、OLS rel<1 |
| [C869 · §2.2.285 OGC/ZOC + DC-BSP 阶段 4 独立 200 步扩展（按 C866 `pilot_pass](../../../experiments/2026-12-22_c869-dc-bsp-ogc-200-pilot/README.md) | §2.2.285 OGC/ZOC + DC-BSP 阶段 4 独立 200 步扩展（按 C866 `pilot_pass_continue_200` 新独立预注册；冻结 `310d3a55…`；source 与 C866 冻结快照逐项相同；ctrl_s200 TGC-RTA 同 C866 ctrl  | `extension_fail_stop_200`：G0 16/16 PASS（dc online `z_out_mean_count=800`、norm `.36765/.31538`、target/anchor 无 buffer；ctrl 无 z_out keys；探针 readout-vs-raw 差 dc `6.40%/5.52%` vs ctrl  |

## G2. 固定槽位 / 教师 bank·key 内容读出目标 / 固定语义锚定与规范坐标（违反 §1.3 不预设固定语义槽数与语义维度；§2.2/§2.5 reader 只读 Z、记忆不向 decoder 提供内容；读出不得进入 JEPA 目标）

| 实验 | 原记录摘要 | 原状态/裁决 |
|---|---|---|
| [C198 · C198 冻结教师线性 key 映射（P0 bank → 内容 query）](../../../experiments/2026-12-12_c198-frozen-key/README.md) | C198 冻结教师线性 key 映射（P0 bank → 内容 query） | 裁决（内容侧）：不扩到 200/300/400 步，不扫权重/队列/温度，不转默认 |
| [C199 · C199 冻结 token 上的可训练读出（§2.2.39）](../../../experiments/2026-12-12_c199-token-readout/README.md) | C199 冻结 token 上的可训练读出（§2.2.39） | 裁决：不扩步、不扫 pooling 结构/权重/队列，不转默认 |
| [C200 · C200 P0 冻结 bank 头的数据/步数曲线（100 → 200）](../../../experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | 结论（收窄）：P0 bank 读出在 1600 次配对采样处达到 holdout… |
| [C236 · C236 强教师 bank key × 内容 token 读出：100 步仍在地板](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md) | C236 强教师 bank key × 内容 token 读出：100 步仍在地板 | 裁决：否定“只要 key 足够强、query 换成内容 token 注意力读出，100… |
| [C237 · C237 非对称 i2t 教师键控：方向机制激活，head i2t 翻倍，content direct…](../../../experiments/2026-12-12_c237-asym-i2t-teacher-key/README.md) | C237 非对称 i2t 教师键控：方向机制激活，head i2t 翻倍，content direct… | 裁决：方向机制有效 |
| [C241 · C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致](../../../experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md) | C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致 | 裁决：在 p0h 起点、40 条真实样本构成的临时 FIFO、8 个测量样本上… |
| [C242 · C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败](../../../experiments/2026-12-13_c242-teacher-key-hard-neg/README.md) | C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败 | 裁决：硬负例机制有效激活（loss 低于 uniform 子集下界、队列/选择正常）… |
| [C243 · C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动](../../../experiments/2026-12-13_c243-pair-teacher-key/README.md) | C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动 | 裁决：配对余弦机制稳定运行，但 100 步只把 pair 损失从约 1.0 降到… |
| [C244 · C244 冻结教师键读出：起点 56/103，100 步后降到 20/103——400 配对预算过拟合](../../../experiments/2026-12-13_c244-frozen-readout/README.md) | C244 冻结教师键读出：起点 56/103，100 步后降到 20/103——400 配对预算过拟合 | 裁决：冻结读出把 key 对齐起点从 C243 的 c≈0.1 提到… |
| [C250 · C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善](../../../experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103）… |
| [C254 · C254 教师 g-source 反事实：无配对特异增益，追加 g 甚至轻微恶化 CE](../../../experiments/2026-12-13_c254-teacher-g-source-counterfactual/README.md) | C254 教师 g-source 反事实：无配对特异增益，追加 g 甚至轻微恶化 CE | 裁决：主指标 CE(content+other-g) − CE(content+own-g) =… |
| [C397 · C397 reader 带宽/接口：top-k、extra slots 与 slot 专用输出投影预检均为阴性](../../../experiments/2026-12-14_c397-reader-extra-slots/README.md) | C397 reader 带宽/接口：top-k、extra slots 与 slot 专用输出投影预检均为阴性 | 结论：固定锐化只改变支撑，不提高有效秩，且降低 RSA |
| [C404 · C404 池化目标的判别式改造 + 语义槽位读出](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | 状态（2026-12-15 08:55 更新）： |
| [C418 · C418：C431 同配方下解冻共享 core 的 100 步判别](../../../experiments/2026-12-15_c418-c404-core-unfreeze-nce100/README.md) | C418：C431 同配方下解冻共享 core 的 100 步判别 | 状态：有效 100 步已完成（EXIT=0） |
| [C419 · C419：C404 core-unfreeze 诊断预留（未训练、已被优先级修正取代）](../../../experiments/2026-12-15_c419-c404-core-unfreeze-nce100/README.md) | C419：C404 core-unfreeze 诊断预留（未训练、已被优先级修正取代） | 当前状态：DEFERRED_NOT_RUN |
| [C555 · C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） |
| [C567 · C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测）](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测） | — |

## G3. 池化全宽 skip：前端非 Z hidden 进入池化/读出（违反 §2.2 解码器及其读取器只从共同 Z 取内容）

| 实验 | 原记录摘要 | 原状态/裁决 |
|---|---|---|
| [C566 · C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现）](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） |

## G4. 多模态 own CE / zeroattn 作为主门或保真判据的关闭裁决（违反 §2.6 输入集合必须与目标匹配：多模态输入下 own CE 只作参考条件 NLL 诊断）

| 实验 | 原记录摘要 | 原状态/裁决 |
|---|---|---|
| [C874 · C874 QLR-SAP：query-head LR 解耦 100 步两臂 pilot](../../../experiments/2026-12-23_c874-qlr-sap-100-pilot/report.md) | 2026-12-23_c874-qlr-sap-100-pilot |  |
| [C875 · C875 RSRA：读者源残差注意力 100 步两臂 pilot](../../../experiments/2026-12-23_c875-rsra-100-pilot/report.md) | 2026-12-23_c875-rsra-100-pilot |  |
| [C876 · C876 RSRA：读者源残差注意力独立 200 步扩展](../../../experiments/2026-12-23_c876-rsra-200-extension/report.md) | 2026-12-23_c876-rsra-200-extension |  |
| [C878 · C878 DSVR（§2.2.290）独立 100 步两臂 pilot 报告（2026-12-23）](../../../experiments/2026-12-23_c878-dsvr-100-pilot/report.md) | 2026-12-23_c878-dsvr-100-pilot |  |
| [C880 · C880 DSKR（§2.2.291）独立 100 步两臂 pilot 报告（2026-12-23）](../../../experiments/2026-12-23_c880-dskr-100-pilot/report.md) | 2026-12-23_c880-dskr-100-pilot |  |
| [C881 · C881 LARM-SCA（§2.2.292）独立 100 步两臂 pilot 报告（2026-12-23）](../../../experiments/2026-12-23_c881-larm-100-pilot/report.md) | 2026-12-23_c881-larm-100-pilot |  |
| [C882 · C882 CAG-SM（§2.2.293）独立 100 步两臂 pilot 报告（2026-12-23）](../../../experiments/2026-12-23_c882-cag-100-pilot/report.md) | 2026-12-23_c882-cag-100-pilot |  |
| [C883 · C883 — §2.2.294 Uncertainty-Weighted JEPA independent 100-st](../../../experiments/2026-12-23_c883-uwise-100-pilot/report.md) | 2026-12-23_c883-uwise-100-pilot |  |
| [C885 · C885 §2.2.294 `uncertainty_feedback` 闭式逐 token 负反馈 JEPA 独立 1](../../../experiments/2026-12-23_c885-ufb-100-pilot/README.md) | C885 §2.2.294 `uncertainty_feedback` 闭式逐 token 负反馈 JEPA 独立 100 步 pilot |  |
| [C900 · C900 CCOSF 100 步确定性 pilot（ctrl vs opt-in decoder_source_orth](../../../experiments/2026-12-23_c900-ccosf-pilot100/report.md) | 2026-12-23_c900-ccosf-pilot100 |  |
| [C901 · C901 C900 失败后验：CCOSF 的源注意力“通用依赖增强、源内容判别未增强”](../../../experiments/2026-12-23_c901-c900-postmortem/report.md) | 2026-12-23_c901-c900-postmortem |  |

## 原处置说明

- G1a 中的 C784 是固定 CCA 子空间的目标一致性审计；其结论口径随 §2.3 更新而过时，故一并归档保留。
- G2 中的 C394 未列入（主体为 reader 几何审计）；C555 为读出侧固定语义锚定块，仍按固定语义锚定维度/目标口径归档。
- G3 仅列 C566；C332/C562 的源 Z token 直连、C554 reader 侧 Z 派生旁路、C603 Z 派生残差、C430/C431 写入 Z 的前端残差不在此列。
- G4 只归档最近按 own CE/zeroattn 主门口径关闭的机制记录；当前默认配方证据链（C696–C713、C745–C769、C833–C834）暂留现行文档，待另行确认口径。



## 从现行文档移出的原文片段

### 原 findings.md 移出条目

- **2026-12-23 C885 UFB §2.2.294 `pilot_fail_stop_100`**：G0/G1/G3/G4 PASS；G2 own CE `6.1311→6.3496`（+0.2185）、zeroattn−own `+.0893→−.0828` FAIL；语义 raw 持平/centered +0.2pp、fixed shared −1.38%/private −3.55%、fit 略优；闭式反馈权重末段几乎回到 1，说明 JEPA 加权未对准 decoder source/own CE 耦合。
- **2026-12-23 C883 UWI §2.2.294 `pilot_fail_stop_100`**：G0/G1/G2 PASS（source own CE −0.1185、zeroattn 转正、fit 改善）；仅 G3 fixed shared mean +0.06% >1.00× 与 G4 bf16 bias 学习门 FAIL；学习头全程权重 0.9997–0.9999、low=0，未形成有效 downweight；与 C885 构成交叉现象，§2.2.294 双分支归档。
- **2026-12-23 C882 CAG-SM §2.2.293 `pilot_fail_stop_100`**：G0/G1 PASS；G2 own CE +0.1194、zeroattn 转负、G3 shared +0.31% FAIL；门仅近全局缩小 ~8% 仍打破 own CE/decoder 耦合。
- **2026-12-23 C881 LARM-SCA §2.2.292 `pilot_fail_stop_100`**：G0/G1/G3 PASS；G2 own CE +0.0948、zeroattn 转负 FAIL；拟合/固定目标改善。
- **2026-12-23 C880 DSKR §2.2.291 `pilot_fail_stop_100`**：G0/G1/G3 PASS；仅 G2 own CE +0.03747 超门；source/fixed 改善。
> 上述 5 条均已按预注册关闭归档，不调参/扩步/扩 seed/改门/换名重试；详细读数见 [archive/experiment-updates-2026-12.md](experiment-updates-2026-12.md)、[closed-directions.md](../closed-directions.md)。
| **C784 目标一致性审计**：teacher top-k 线性共享子空间仅占 text 能量 `.368/.399`；private residual 跨模态可预测性仅 ~2–4%，RTA MSE 80–84% 落 private residual；C753→C769 full top1 `.7021→.6807`，shared cross-fit 基本不变。 | [C784](../../../experiments/2026-12-20_c784-semantic-target-consistency/README.md) | 目标与架构错位；不改旧裁决。 |
| **C789–C791 WC-RTA 静态探针**：teacher residual P0 占 `.335`、private-only P0 margin `+.0250`；软权重 `soft32_rho2/soft64_rho2` 保留 P0/P1 并压低 P2/P3，hard 变体不满足；C791 固定基下 native−teacher P0 差缩小。 | [C789](../../../experiments/2026-12-20_c789-residual-layer-and-native-self-sufficiency/README.md)、[C790](../../../experiments/2026-12-20_c790-graded-shared-target-probe/README.md)、[C791](../../../experiments/2026-12-20_c791-wc-rta-fixed-basis-probe/README.md) | 只读诊断，不证端到端。 |
| **C793–C796 WC-RTA 端到端与收缩**：C793 weight=1.0 shared top1 提升（`.4674→.4782`）但总 PR 严重收缩（val512 ratio `.509`）；C795 private trace fraction 降至 `.331–.386`；C796 private top1 降 `−.0918/−.0664`、norm ratio `.678→.388`。 | [C793](../../../experiments/2026-12-20_c793-wc-rta-end-to-end/README.md)、[C795](../../../experiments/2026-12-21_c795-c793-geometry-decomposition/README.md)、[C796](../../../experiments/2026-12-21_c796-c793-private-shared-retrieval/README.md) | weight=1.0 过度收缩；不放松 `.90` 门、不重跑/转默认。 |
| **C797/C803–C808 归一化 WC-RTA 可预测性门**：`w̃=w/Σw` 后 G1 shared top1 `+.0085/+.0101`、cos `+.044/+.037`，旧 private 门裁决保留；C803–C805 可预测分量 val512 R²(μ) `+.0535`、eval1024 `−.0019`；C806–C808 两 seed 复现（val512 `+.0542`、eval1024 `−.0012`）。 | [C797](../../../experiments/2026-12-21_c797-wc-rta-normalized/README.md)、[C806](../../../experiments/2026-12-21_c806-predictability-gated-c797/README.md)、[C808](../../../experiments/2026-12-21_c808-c797-cross-seed-synthesis/README.md) | 仍非默认化；旧裁决保留。 |
| **C798–C802 rest>64/非线性/pair 度量**：C798 rest>64 损失集中（top1 `.1289→.0527`）且含非线性可预测结构；C799 朴素非线性目标不足；C800 rest>64 P0 margin 有 teacher gap；C801 C797 rest>64 P0 `.0107→.0073` 真实语义代价；C802 pair cosine 有 P0 信号但层不可分。 | [C798](../../../experiments/2026-12-21_c798-c797-private-subspace-split/README.md)、[C799](../../../experiments/2026-12-21_c799-nonlinear-target-candidates-local/README.md)、[C800](../../../experiments/2026-12-21_c800-rest64-pair-semantics/README.md) | 本地只读/单域；不改旧裁决。 |
| **C812/C819 长程联合门与归因**：四臂 s600→s1800 fresh stream G1/G2/G3/G5/decoder/source 过，唯一联合门失败为两 cap-on 臂 G4 `pr_img 21.9–22.9<25`（ratio `.538–.569<.80`）；C819 归因可预测 μ 保留、残差 trace 缩至 `.540–.570×`（全空间门误伤残差收缩）；不改门/裁决。 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md)、[C819](../../../experiments/2026-12-21_c819-c812-predictable-residual-attribution/README.md) | 无 WC-RTA-off 长程臂；不追跑/调阈值。 |
| **C849–C869 分块私有 / OGC 线（全部关闭，已迁 archive）**：BL-TCA、OBDC、E-OBDC、BSP-SAP、CAS-BSP、DC-BSP、OGC/ZOC 当前定义逐个 100/200 步 pilot 停止；仅 DC-BSP+OGC C866 100 步全门 PASS，C869 200 步 G2 raw −6.25pp miss 1.25pp、G3 shared +3.36% FAIL；C863 首过 private rel_zero、shared/source/反坍缩保持。 | [closed-directions §2.7–2.8](../closed-directions.md)、[details](closed-directions-details.md)、[§2.2.284](../../../math/dev.md#sec-2.2.284)、[§2.2.285](../../../math/dev.md#sec-2.2.285) | 默认仍 TGC-RTA，全部 opt-in 关闭；不调参/扩步/改门/换名重试；重开须新数学/Lean。 |
- **C560r1/C567**：严格 tap 双臂≈chance；Z 瓶颈是 1024→256 head 子空间朝向不是秩。证据：[C560](../../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md)、[C567](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md)。
- **C566/C567/C565/C563**：接线/宽度/标定买不到新对齐；对齐已在 Z 共享子空间，缺同一坐标（帧逐 ckpt 标定）。证据：[C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md)、[C563](../../../experiments/2026-12-16_c563-cca-multitap-frame/README.md)。
- **C564/C555 池化与语义锚定**：固定池化无跨模态 margin；C555 是冻结教师两侧 pooler 结构对齐，非 encoder 学会对齐，opt-in 默认关。证据：[C564](../../../experiments/2026-12-16_c564-pooler-distill-100/README.md)、[C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md)。
| **强教师 bank key/可训练 token 读出/共享槽位/教师 g 不写入样本级身份**。 | [C198](../../../experiments/2026-12-12_c198-frozen-key/README.md)、[C236](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md)、[C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | 停止“加强 key/槽位即可写入内容 Z”。 |

- **2026-12-23 C900 CCOSF 100 步 `pilot_fail_stop_100` + C901 后验**：B1 source accuracy 35→36/497（Δ +.00201，CI [0,+.006]）FAIL，A text CE Δ +.183（451/497 条变差）FAIL，C donor agreement Δ −.0564 FAIL；fixed shared/private −0.48%/+2.77%、guard 81/19、结构不变量 PASS。C901 后验：source `other−own` −18% 但 `zeroattn−own` +54%，仅 1 条 source 预测翻转，query_context +2.62pp——说明机制增强的是通用 source attention 依赖而非源内容判别；不设默认、不扩 200、不换名重试（[C900](../../../experiments/2026-12-23_c900-ccosf-pilot100/report.md)、[C901](../../../experiments/2026-12-23_c901-c900-postmortem/report.md)）。

### 原 closed-directions.md 移出条目

### 2.5 2026-12-21 C812 预注册长程联合门停止项

- 停止 C812 四臂联合门（WC-RTA shared-only soft32_rho2 + cap1.95/0 × seed44/43，s600→s1800 fresh stream）：裁决 `c812_joint_gate_fail`，cap `cap_seed_mixed_or_inconclusive`；不追跑、不加 seed/臂/加长、不改 G4 阈值后重判。
- 不关闭 WC-RTA 本身或所有反塌缩秩门；C819 归因仅 post-hoc，对可预测 μ 设秩地板需新数学/Lean/预注册。默认仍 cap `0.0/hard`、WC-RTA opt-in。


---

### 2.7 2026-12-22 C849/C852/C854/C858/C860 分块私有目标当前定义停止项

- 停止 BL-TCA §2.2.278（C849）、OBDC §2.2.279（C852）与 E-OBDC §2.2.280（C854）当前 100 步定义：G2 语义非劣与/或 G3 固定目标 FAIL；不扩 200/seed、不调 λ_p/α/γ/权重/基/operator/门、不换名重试。
- 停止 BSP-E-OBDC §2.2.282（C858）与 CAS-BSP §2.2.283（C860）当前定义：C858 语义非劣与 private 绝对 rel_zero 2.554 FAIL；C860 语义非劣/source zeroattn/shared FAIL，s≈.02 压低私有梯度（静态 OLS 最优≠在线可学性）。
- 不关闭“保留全 d TGC-RTA 语义锚+有界私有项”、块保持/参数解耦与私有幅度校准方向；重开须新数学/Lean 处理校准—梯度解耦、语义非劣与 source 稳定性后再预注册。


---

### 2.8 2026-12-22 C869 DC-BSP + OGC/ZOC 200 步扩展停止项

- 停止 C869 独立 200 步扩展（`extension_fail_stop_200`）：C866 100 步全门 PASS 未维持——G2 raw 语义差 −6.25pp miss 1.25pp、G3 shared +3.36% >1.00×；private −94.18%/rel_zero 过。不扩 300/400、不调参/改门/换名。
- 不否定 §2.2.285 有限代数或 OGC 真实执行；重开须新数学/Lean 解释 100→200 反转与 shared/private 权衡（[DEV §2.2.285](../../../math/dev.md#sec-2.2.285)）。


---

### 2.9 2026-12-23 C874 QLR-SAP 当前定义停止项

- 停止 QLR-SAP §2.2.288 当前定义（C874 `pilot_fail_stop_100`）：G0/G1/G3 PASS，仅 G2 `qlr_s100_zeroattn_noninferior_0.02` FAIL（zeroattn delta `.0666→.0367`，差 .00997）；拟合/语义改善。不扩 200/调参/调倍率/扩 seed/改门/换名。
- 不关闭 SAP 查询优化/头解耦方向；重开须新数学/Lean 处理“语义拟合加速 vs decoder 源消费”耦合。默认 `semantic_pool_query_lr_scale=0.0`。


---

## 2.10 RSRA（读者源残差注意力，§2.2.289，C875/C876 关闭）

- 定义：仅 `CrossModalReader._attend` 对有效源 token 去均值读 `Z=sg(s)+r`，decoder 直连源/CE 仍读完整 Z；无新参数/state，默认关闭。
- 关闭依据：C875 100 步 67/67 PASS；C876 独立 200 步 `extension_fail_stop_200`，唯一 G2 `rsrc_s200_zeroattn_pos` FAIL（zeroattn−own `−.0529`），reader 残差注意力贡献转负。禁止调参/改门/扩 seed/换名重试；`reader_source_residual=False`。
- 证据：[C876 report](../../../experiments/2026-12-23_c876-rsra-200-extension/report.md)、[archive §2.2.289](../../../math/archive.md#sec-2.2.289)。


---

## 2.11 DSVR（解码器直连源值残差化，§2.2.290，C878 关闭）

- 定义：仅 `SourceCrossAttention` V 投影按有效源 token 去均值（K/权重、reader/CE 全 Z），无新参数/state，默认关闭。
- 关闭依据：C878 100 步 `pilot_fail_stop_100`：G2 own CE `+.02009` 超门、G3 shared `+1.35%` >1.00×。禁止调参/扩步/扩 seed/改门/换名；`decoder_source_value_residual=False`。
- 证据：[C878 report](../../../experiments/2026-12-23_c878-dsvr-100-pilot/report.md)、[archive §2.2.290](../../../math/archive.md#sec-2.2.290)。


---

## 2.12 DSKR（解码器直连源键残差化，§2.2.291，C880 关闭）

- 定义：仅 `SourceCrossAttention` K 投影按有效源 token 去均值（V/reader/CE 全 Z；要求 cosine qk），无新参数/state，默认关闭。
- 关闭依据：C880 100 步 `pilot_fail_stop_100`：仅 G2 `dskr_s100_own_ce_noninferior_ctrl_0.02` FAIL（own CE `+.03747`>+.02），其余门过。禁止调参/扩步/扩 seed/改门/换名；`decoder_source_key_residual=False`。
- 证据：[C880 report](../../../experiments/2026-12-23_c880-dskr-100-pilot/report.md)、[archive §2.2.291](../../../math/archive.md#sec-2.2.291)。


---

## 2.13 LARM-SCA（可学习逐头凸混合源注意力路由，§2.2.292，C881 关闭）

- 定义：每头 gate logit（0 init）混合完整 K 与有效 token 去均值残差 K 消息（同完整 V）；+H 参数/1 state key，默认关闭。
- 关闭依据：C881 100 步 `pilot_fail_stop_100`：G2 own CE `+.0948`、zeroattn−own 转负 FAIL；G0/G1/G3 过、门未饱和。禁止调参/改初值/改门/扩 seed/换名；`decoder_source_key_mix=False`。
- 证据：[C881 report](../../../experiments/2026-12-23_c881-larm-100-pilot/report.md)、[archive §2.2.292](../../../math/archive.md#sec-2.2.292)。


---

## 2.14 CAG-SM（余弦对齐门控的源消息幅度残差，§2.2.293，C882 关闭）

- 定义：逐 token 门 `g_t=2σ(a cos(h_t,m_t)+b)` 缩放 out_proj 后消息；`a=b=0` 恒等基线，不改 K/V/注意力/方向；+2 标量/1 state key，默认关闭。
- 关闭依据：C882 100 步 `pilot_fail_stop_100`：G2 own CE `+.1194`、zeroattn 转负、G3 shared `+.31%` FAIL；门学到 `a≈.008, b≈−.161`（近全局缩小 ~8%）。禁止调参/改初值/改门/扩 seed/换名；`decoder_source_cos_gate=False`。
- 证据：[C882 report](../../../experiments/2026-12-23_c882-cag-100-pilot/report.md)、[archive §2.2.293](../../../math/archive.md#sec-2.2.293)。


---

## 2.15 UWI（学习式置信度头加权 JEPA，§2.2.294，C883 关闭）

- 定义：`jepa_loss_kind="uncertainty"`，预测器新增标量置信度头（weight `[1,1024]` 零初始化、bias `[1]=8.0`），逐 token 置信度权重 `w=exp(-4)+(1-exp(-4))σ(a·h+b)`，损失 `w(1-cos)-0.25 log w`；仅 opt-in，默认 `cosine` 且旧 ckpt 键不变。注意：同 §2.2.294 的 `uncertainty_feedback` 是无头闭式负反馈独立分支，C883 未测试、未据此关闭。
- 关闭依据：C883 100 步 `pilot_fail_stop_100`：G0/G1/G2 PASS（source own CE `−0.1185`、zeroattn−own 转正、val256 raw `−0.59pp`/centered 持平、fit 改善），但 G3 fixed shared mean `+0.0596%`（`0.11907343→0.11914445`）越过严格 `1.00×` 门槛 FAIL；G4 `uwise_head_learned_bias` FAIL（保存 ckpt bias 仍为 8.0；bf16 在 8.0 处 ULP=0.0625，且权重全程 `0.99967–0.99991`、low fraction=0，机制未形成有效 downweight）。按预注册不调参、不放宽门槛、不扩 200 步、不换名重试；学习头分支关闭，`jepa_loss_kind="uncertainty"` 保留关闭 opt-in。
- 证据：[C883 report](../../../experiments/2026-12-23_c883-uwise-100-pilot/report.md)。
- 补充关闭 UFB（同 §2.2.294 的无头闭式反馈分支，C885）：100 步 `pilot_fail_stop_100`；G0/G1/G3/G4 PASS，G2 source own CE `6.131116→6.349640`（+.218524>+.02）且 zeroattn−own 转负 `+.089260→−.082801`。不调参/放宽门槛/扩 200/换名；默认仍 `jepa_loss_kind="cosine"`。证据：[C885 report](../../../experiments/2026-12-23_c885-ufb-100-pilot/report.md)。


---

## 2.17 CCOSF（decoder 源正交帧，§2.2.296，C900 关闭）

- 定义：decoder `SourceCrossAttention` 消息 `m` 经逐 token 块对角正交帧 `m_eff=R(θ)m` 后再走固定 gate 残差；W `[d/2,d]` 零初始化、专用 base-lr 组，opt-in 默认 `decoder_source_orthogonal_frame=False`。
- 关闭依据：C900 100 步预注册（用户批准 A1/B1，冻结 SHA `3e0ca3d4…f172`，seed42/B=1/g=4）`pilot_fail_stop_100`：B1 source_decidable grounded accuracy `35/497 → 36/497`（Δ +0.00201，CI [0,+.00604]，< +0.03 且非改善），A `text_self_ce` Δ +0.183 > +0.10，C donor change agreement Δ −0.0564 < −0.03；仅 contradiction 非劣、A image_mse 略好、fixed shared/private（−0.48%/+2.77%）与结构/guard（accept 81/reject 19）PASS。按预注册停止，不扩 200 步、不调阈值/参数/seed、不换名重试；不改生产默认与 `math/current-contract.md`。
- 证据：[C900 report](../../../experiments/2026-12-23_c900-ccosf-pilot100/report.md)、[DEV §2.2.296](../../../math/dev.md#sec-2.2.296)。

### 原 current-status.md §3 已归档机制计划细节

5. **新机制提案约束与只读评测实现（用户已选新 decoder-source 优先）**：连续 4 个 decoder 源路由/幅度机制 own CE 失败且 C886 证明单 seed 100 步端点噪声地板大于多数 gate 效应；任何新候选须先新数学推导+Lean+约束符合性表 A1–D6+独立预注册，先用 C887 确定性配置/多 seed 配对报告噪声地板（D6），门不得用噪声地板内差异判失败/通过；不调参/换名重试已关闭定义，不重解旧关闭实验。用户已批准只读评测实现：`dev/common/reconstruction_eval.py` + `dev/probe.py reconstruction_eval` 已支持 A/B/C、输入集合声明匹配、双窗口/配对 bootstrap CI、冻结 SHA 与 gates/trajectory guard；CPU tiny 自检与 synthetic CLI 冒烟通过，**真实 ckpt 只读探索基线已由 C896 在 C893 detail 草案上采集（c753/p0h_sca，497/497 匹配，非主门），冻结阈值尚未设定**（实现报告 `experiments/2026-12-23_reconstruction-eval-impl/report.md`；基线报告 `experiments/2026-12-23_c896-baseline-abc/report.md`）。**2026-12-23 新数学提案 §2.2.296 CCOSF（DEV）**：上下文条件化正交源读出帧 + 固定校准批接受/回退，数学推导 + 约束符合性表 A1–D6 + Lean 21 条（`lake build LeanMath` PASS；范数守恒/CAG 标量收缩不可达/径向一阶为零/guard 回退）。**Stage 0 最小核心本地+真实 ckpt 只读探针已补齐（PASS，有边界）**：归档回放复现 C754 固定权重 shrink 略降 CE 与 C882 训练 +.1194 反号；CPU tiny 通过；C890 真实 ckpt 只读探针（`experiments/2026-12-23_c890-ccosf-stage0-probe/report.md`）在 C753 训练态 SCA 实测 `s=.92` ΔCE `−.00608`、`s=0` +.12595、CE 梯度切向 98.46%/径向 1.54%、等范数切向扰动 CE 灵敏度约 75× 径向、`W=0` 梯度解析/正交误差 0；`p0h_s400.pt` 无 SCA 参数，按 C887 超参新建 SCA(seed42) step0 `msg/hidden=.00695` 近 inert、T1/T2 通过。**C3 归档预判门回放已 PASS（C891）**：冻结规则 R_FWG/R_NOISE 拒绝两类错误归因（C882 Δown CE `+0.119371` 与所有固定权重径向预测反号且幅度比 14.3–23.7×；超过 C886 同 seed 重复地板 4.92×），轨迹符号翻转 49/43/29/44 复核一致；**阶段 2 opt-in 实现 + CPU 16/16 + 确定性真实 0.3B C3-G 1-step smoke 已 PASS（C892，`experiments/2026-12-23_c892-ccosf-stage2/report.md`）**：`decoder_source_orthogonal_frame=False` 默认关闭；W `[128,256]` 零初始化 32768 参数、专用 base lr 2e-4 组（非 25× SCA 组）；G_id loss/331 旧梯度 diff 0、`‖∇W‖|_0=.01592`；G_signal 径向 `.00229`/切向 `.99771`/`msg/hidden=.00417`；G_norm f32 `1.15e-7`/bf16 `7.37e-4`；G_step 2×B=1 guard 真实拒绝（Δ`+0.002232`）且 W/Adam 精确回退、旧参数正常更新、`3.903s`、peak `6413.8MB`；B_cal/B_pre 固定切片 tensor SHA 已归档并写入预注册草案（有边界：仅 1-step，非训练收益，不授权 100 步）。**C895 已补做 `training.train.train()` tiny CPU 1-step 循环集成 smoke PASS**：guard 标量写入 writer、W 专用 `decoder_source_orthogonal_frame` 组、opt state 更新、关闭时无 W/无 guard 标量（报告 `experiments/2026-12-23_c895-train-loop-smoke/report.md`；非 0.3B/非 100 步）。**C893 已生成 C782 detail 受控 span 草案（497 条，本机 raw，pending user review；`experiments/2026-12-23_c893-ccosf-c782-span-draft/report.md`）**：source_decidable 为 detail 改写 changed token 位置（allowed=base、contradiction=改写 token），query_context 为其余可见 caption0；仅 detail 类别、非人工校验标签、未设阈值。**C894 评测器分母缺陷修复**：`_span_metrics` 原先把 `contradiction_positions` 仅在命中时计数且命中时跳过 grounded 分母，导致 `contradiction_rate` 无命中为 None/有命中恒 1.0、grounded 偏高；现按协议定义对所有携带 contradiction 集合的位置计数、命中仍计 grounded 分母但不计 supported；CPU 自检 14 项 checks 全 PASS。**C897 评测器 CUDA 设备缺陷修复**：C896 远程 GPU 运行暴露两处只读路径设备 bug（shuffle `torch.Generator` 默认 CPU、B 分支 `valid` 未随 tokens 搬到 device）；修复后 497/497 全量运行成功；`dev/common/reconstruction_eval.py` 最终 SHA `4657a7caca90d854145a372a2f7e18823524fec9805457a4d24b52ef15c95570`（报告 `experiments/2026-12-23_c894-eval-contradiction-fix/report.md`、`experiments/2026-12-23_c897-eval-cuda-device-fix/report.md`）。**C896 只读 A/B/C 探索基线（C893 草案）**：c753 / p0h_sca 各 497 条全量匹配；A text CE `4.678/7.896`、image MSE `.0594/.0886`；B 全聚合 grounded acc `.621/.767` 被可见 query_context 主导，source_decidable 准确率仅 `.0905/.0282`、contradiction rate `.0322/.0282`；C donor change agreement `-.0196/+.0568`；非主门、未设阈值（报告 `experiments/2026-12-23_c896-baseline-abc/report.md`）。**C898 统计审计**：64 条窗口 source accuracy CI 宽 0.09–0.14、全量 497 条约 0.05；按 subtype source 信号主要来自 object（c753 39/141，p0h_sca 14/141 全为 contradiction），color 251 两臂全 0、action/relation 全 0 且样本 26/2；建议预注册 B 口径采用全量或大窗口而非 64 条小窗（报告 `experiments/2026-12-23_c898-prereg-stats-audit/report.md`）。**C899 预注册决策包**：已整理 A1/A2/A3 span 范围与 B1/B2/B3 指标/窗口选项及 C896/C898 依据，明确所有阈值/窗口/口径待用户裁决，未冻结、未授权训练（报告 `experiments/2026-12-23_c899-prereg-decision-packet/report.md`）。**C900 CCOSF 100 步 pilot（用户选择 A1/B1 并批准 100 步执行，预注册冻结 SHA `3e0ca3d4…f172`）已完成并 screen FAIL**：两臂各 100 步完成、nonfinite=0、ctrl 无 W / cosf 仅新增 W `[128,256]`（norm `.4638`）、guard accept 81/reject 19、fixed shared/private 相对差 −0.48%/+2.77% PASS；但 B1 source accuracy 35/497→36/497（Δ **+0.00201** < +0.03，CI lower 0）FAIL，A `text_self_ce` Δ **+0.183** > +0.10 FAIL，C donor change agreement Δ **−0.0564** < −0.03 FAIL；按停止规则**不设默认、不改 `math/current-contract.md`、不启动 200 步**（报告 `experiments/2026-12-23_c900-ccosf-pilot100/report.md`；远程 ckpt/临时目录已清理、L0987 已释放）。当前默认与数学契约未改，下一步不继续该方向训练；若另提新机制须重新数学推导/Lean/独立预注册与用户批准。
