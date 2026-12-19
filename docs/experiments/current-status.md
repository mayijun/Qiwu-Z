# 实验主线当前状态（默认入口）

> **更新**：2026-12-19 08:25 C702（C700 step600 检查点 held-out val1k）H0–H3 全 PASS → `heldout_step600_pass`：source512 ΔCE `+.1183` CI `[+.0994,+.1385]`、natural96 CE/top1 `5.886/.1647`、msg/h `.2898`、keys `249.16`、熵 `.9951`。与 C700 训练分布及 C699 step300 held-out 一致；仍不自动转默认，更大规模/更多长步需新预注册。详见 [C702 README](../../experiments/2026-12-19_c702-c700-heldout-val-eval/README.md)、[dev §2.2.236](../../math/dev.md#sec-2.2.236)。
>
> 本页只回答「现在到哪一步、当前最大问题、现行配方/默认开关、下一步优先级、哪些不能重试」；原始读数、协议与边界以各实验 `README.md` / `raw/` 与 [现行数学契约](../../math/current-contract.md) 为准。配套：[findings.md](findings.md)、[closed-directions.md](closed-directions.md)、[experiment-index/README.md](experiment-index/README.md)、[hypotheses.md](hypotheses.md)、[Experiments.md](../../Experiments.md)。

## 1. 当前最大问题（一句话）

**SAP decoder cross-attn message 幅度问题已闭环修复**：C684 的 G4 失败由 message 幅度过大因果驱动；C693（余弦 Q/K + 固定 `g=ρ=.2041`）行为门过但 G5 机制门失败；C696 加 unit-Frobenius out_proj 投影（`‖W‖_F=1`、不 RMSNorm V）后 G0–G5 全 PASS，并在 C697/C698 三 seed、C699 held-out val1k、C700 300→600 续训及 C702 step600 held-out 全部复现。当前剩余问题是**默认化/更大规模验证**，不是继续修该机制。

## 2. 当前状态速查

| 主题 | 当前结论（压缩） | 关键入口 |
|---|---|---|
| **SAP 修复（最新主线）** | C696/C697/C698（seed42/43/44，300 步）均 G0–G5 全 PASS；C699 三 ckpt held-out val1k H0–H3 全 PASS；C700 step600 续训 G0–G5 全 PASS（source512 ΔCE `+.1299`、msg/h `.2975`、有效谱范数 `.512`）；C702 step600 held-out 全 PASS。不自动转默认。 | [C696](../../experiments/2026-12-19_c696-sap-bound-out-unit/README.md)、[C697](../../experiments/2026-12-19_c697-sap-bound-out-unit-seed43/README.md)、[C698](../../experiments/2026-12-19_c698-sap-bound-out-unit-seed44/README.md)、[C699](../../experiments/2026-12-19_c699-heldout-val-eval/README.md)、[C700](../../experiments/2026-12-19_c700-sap-bound-out-unit-s600/README.md)、[C702](../../experiments/2026-12-19_c702-c700-heldout-val-eval/README.md)、[DEV §2.2.236](../../math/dev.md#sec-2.2.236) |
| **被否定的前序候选** | C693 余弦+固定 g：G0–G4 PASS、G5 FAIL（msg/h `.5192`、CE 税 `−.2881`）；C695 Frobenius `K=out_std·d`：G4/G5 FAIL（msg/h `1.6154`、CE 税 `−1.6947`）；C684 G4 失败经 C690–C692 定位为 message 幅度因果。 | [C693](../../experiments/2026-12-19_c693-sap-cosine-linear-gain/README.md)、[C694](../../experiments/2026-12-19_c694-c693-qk-aware-path-split/README.md)、[C695](../../experiments/2026-12-19_c695-sap-bounded-out-proj/README.md)、[C692](../../experiments/2026-12-19_c692-decoder-message-anatomy/README.md) |
| **默认配置** | 新配置默认：`decoder_source_cross_attn=True`、`decoder_cross_attn_lr_scale=25.0`、`gate_learnable=False`（unit gate=1.0）、`decoder_source_skip=0.0`；新增预设 `0.3b_real`；patch policy 兼容 gate（C672）通过。SAP 修复三开关（cosine / gate ρ / bound_out_unit）仍为显式参数，不转默认。 | [C672](../../experiments/2026-12-17_c672-patch-policy-encoder-gate/README.md) |
| **Decoder 源消费与机制** | C614/C616–C618/C622 源消费主门成立；C640/C646/C647/C652/C653 定位 message 构造瓶颈；C654 余弦 Q/K + 线性增益候选；C692–C695 排除高 msg 与错误范数投影；C696–C702 完成修复验证。 | [decoder-source 索引](experiment-index/decoder-source.md) |
| **语义对齐/坐标保护** | W_raw 坐标保持帧（C620）使 raw i2t/t2i `.3438/.3242`、centered `.6797/.6562`；冻结保护 head 前 96 行+bias（C623）把 raw 提到 `.71484/.75391`、源消费 ΔCE `+.04690` CI 正；C627–C629 跨 seed 复现。 | [findings A1](findings.md) |
| **ICB/去共模** | C657–C675 证明保护-off+ICB 只过几何、detached donor bank 是旧权重捷径、共模主导与 CE 塌缩捷径；结构层 EMA 去共模（C665/C669）仍 `semantic_fail`；SAP 均值—残差（C676）`semantic_fail`；SAP stop-grad C683 `semantic_fail`、C684 `source_health_fail`。 | [findings A4](findings.md)、[closed-directions.md](closed-directions.md) |
| **反塌缩/共训** | CE/源共训需显式几何守卫；C606 共训+token PR 铰链全门 PASS；C608 窗口总协方差守卫 G4 FAIL；C609 图像均值 FIFO PR 守卫后全门 PASS；C611 200 步复现。 | [findings A3](findings.md) |
| **主干 core/norm 与 QK norm** | C624 hybrid+LayerNorm 优于 transformer+scalar_rms，但 C637 显示交互、暂定 hybrid+scalar_rms；C645 QK norm 效应量不稳、C649 未复现，`core_qk_norm` 保持默认关。 | [findings A5](findings.md) |
| **读出与帧协议** | 可部署语义读出仍是 frontend post-hoc 教师帧 + CSLS，逐 ckpt 标定；帧是函数不是坐标；闭集帧库只做验证，禁止开放集帧推断。 | [findings A6](findings.md) |
| **Patch Policy / 多模态** | C672/C674/C677/C679/C685/C686/C688 见 findings A7（C686 prefit-VQ 机制门 PASS，C688 主门 FAIL）；多模态接入/路由/槽位 HOLD，恢复须过 G1–G5。 | [findings A7](findings.md)、[hypotheses §4.6](hypotheses.md) |
| **已关闭方向** | 停止清单（CE/margin/source-swap/bank/旧 reader 源通道、pooled 教师蒸馏、帧/尺度伪修复、多模态未过门路由等）见 [closed-directions.md](closed-directions.md)；重开需新数学前提/新证据。 | [closed-directions.md](closed-directions.md) |

## 3. 下一步优先级

1. **当前完成**：C696–C698 三 seed、C699 held-out、C700 长步、C702 step600 held-out 均 PASS；C701（C687 残差 MSA 分解）只读诊断完成，详见 [C701 README](../../experiments/2026-12-19_c701-c687-residual-msa-decompose/README.md)。
2. **下一步**：默认化/第二档验证需新预注册（多 seed 长步、更大规模/数据；不改默认、不扫参）；若默认化，先补齐多 seed 长步与第二档证据。
3. **验收口径**：统一对齐/语义、源消费、几何/反塌缩、输出健康、长步不变性；边界默认单 seed、300 步、B=1/g=4，转默认须多 seed 与第二档验证。
4. **不重试**：旧 CE/margin/直连源 token/池化/加宽/标定路线不得换名重试，见 [closed-directions.md](closed-directions.md)。

## 4. 最近主线更新（倒序，细节见 findings / 实验 README）

- **2026-12-19 08:25 C702 C700 step600 held-out val1k（PASS）**：H0–H3 全 PASS → `heldout_step600_pass`；source512 ΔCE `+.1183` CI `[+.0994,+.1385]`、natural96 CE/top1 `5.886/.1647`、msg/h `.2898`、keys `249.16`、熵 `.9951`、Δno_cross `+.0619`、Δcross `+.1447`。报告 [C702 README](../../experiments/2026-12-19_c702-c700-heldout-val-eval/README.md)。
- **2026-12-19 08:01 C700 C696 step300→step600 续训（PASS）**：G0–G5 全 PASS → `long_horizon_pass`；source512 ΔCE `+.1299` CI `[+.1089,+.1499]`、natural96 CE/top1 `5.551/.1881`、msg/h `.2975`、keys `249.06`、熵 `.9950`；存储 out_proj Frobenius `27.7→38.5` 但有效谱范数 `.507→.512`。报告 [C700 README](../../experiments/2026-12-19_c700-sap-bound-out-unit-s600/README.md)。
- **2026-12-19 07:00 C701 C687 残差空间几何分解（只读）**：flattened 复现 C687（res `.5693`），per-token SR 均值 `.2541`、`token_gap_heterogeneous=False`，差距分布式而非少数坏 token；JEPA residual 对角敏感度约为 DINO `1.04–1.32×`。报告 [C701 README](../../experiments/2026-12-19_c701-c687-residual-msa-decompose/README.md)。
- **2026-12-19 06:25 C699 held-out val1k（PASS）**：C696/C697/C698 三 seed 在独立 val1k H0–H3 全 PASS；source512 ΔCE `+.0454/+.0414/+.0448`、natural96 CE/top1 `5.859/5.889/5.887` 与 `.1658/.1678/.1524`、msg/h `.1544/.1575/.1637`、keys `249.0/246.5/252.7`。报告 [C699 README](../../experiments/2026-12-19_c699-heldout-val-eval/README.md)。
- **2026-12-19 04:01–05:40 C696/C697/C698 三 seed（WIN）**：均 G0–G5 全 PASS；source512 ΔCE `+.0559/+.0473/+.0405`、natural96 CE `5.563/5.529/5.628`、msg/h `.1574/.1538/.1693`、CE 税 `+.0212/+.0331/+.0051`。报告 [C696](../../experiments/2026-12-19_c696-sap-bound-out-unit/README.md)、[C697](../../experiments/2026-12-19_c697-sap-bound-out-unit-seed43/README.md)、[C698](../../experiments/2026-12-19_c698-sap-bound-out-unit-seed44/README.md)。
