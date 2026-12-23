# 数学契约与假设登记表

> 本表登记**现行执行路径上绑定到代码与测试的机制**，把每条机制的 § 推导、Lean 命题、代码锚点、测试锚点和前提/边界放在同一行。
> 由 `python scripts/repo_tool.py math check` 机械校验四向链接与状态一致性；`active.md#sec-1.0` 仍是全量 Lean 命题目录，本表不替代它。
> 维护约定：**改到即登记**——修改现行 loss / config 字段 / 机制时，同步新增或更新对应行；不要求一次性回填全部历史机制。

## 字段说明

- `claim_id`：稳定 snake_case，全表唯一。
- `section`：`<doc>#sec-<num>`，须在 `section-index.md` 中存在；`status` 决定分册：`verified/partial/measured/assumed` → `active`，`dev` → `dev`，`archived` → `archive`。
- `status`：`verified`（Lean 已证核心 + 测试覆盖）、`partial`（Lean 只证限定前提/代数核心 + 测试覆盖）、`measured`（无 Lean，测试/实验证据支撑）、`assumed`（无 Lean 也无自动测试的纯假设）、`dev`（未进现行路径的候选）、`archived`（已否定/被替代，禁止作为实现依据）。
- `lean`：`相对 lean-math/LeanMath 的路径 : 定理1, 定理2`（也接受 `LeanMath/` 或 `lean-math/LeanMath/` 前缀；支持命名空间限定名）；多个文件锚点用 `;` 分隔；无则 `-`。`verified/partial` 必填。
- `code`：`相对仓库根的路径::符号`，多个用 `;` 分隔；符号支持 `func`、`Class`、`Class.field`；`verified/partial/measured` 必填。
- `tests`：`tests/test_x.py::Class::method` 或 `tests/test_x.py::func`，多个用 `;`；`verified/partial` 必填。
- `premises`：非空，分号分隔前提/边界；无条件写 `none`；单元格内字面 `|` 写成 `\|`。

## 登记表

| claim_id | section | status | lean | code | tests | premises |
|---|---|---|---|---|---|---|
| spectral_family_zero_set | active#sec-2.2.10 | verified | AntiCollapse/Spectral/SpectralAntiCollapse.lean : spectralPenalty_zero_iff_isotropic | model/cumulative_memory.py::spectral_from_moments | tests/test_memory_and_losses.py::MemoryTests::test_forward_losses_passes_configured_spectral_eps | 理想总体协方差口径; 给定可对角化谱; 不证编码器梯度或训练动力学 |
| escape_loss_onset_gate | active#sec-2.2.8.3 | partial | AntiCollapse/SecondOrder/EscapeLoss.lean : escape_deriv_at_collapse, escape_zero_when_healthy | training/losses.py::forward_losses | tests/test_memory_and_losses.py::LossContributionTests::test_detached_weighted_contributions_reconcile_with_total | 一元 σ 导数与健康点零贡献已证; 不证 dL/dX 或编码器梯度非零; 不证训练动力学 |
| ema_schedule_cosine | active#sec-2.2.9 | measured | - | training/train.py::ema_decay_at | tests/test_ema_schedule.py::EmaScheduleTests::test_cosine_endpoints_monotone_and_midpoint | 仅覆盖端点/单调/夹取与配置校验; 不证训练稳定或收敛 |
| cross_mask_no_collapse_assertion | active#sec-3.2 | assumed | - | model/config.py::_TrunkConfig.cross_mask | - | 训练动力学设计断言; 非可形式化定理; 不证交叉掩码梯度拽回非平凡 |
| b1_anticollapse_estimability_boundary | dev#sec-2.2.251 | dev | AntiCollapse/SecondOrder/SingleSampleAnchors.lean : singleton_covMatrix_eq_zero; AntiCollapse/Kernel/KernelFullDistribution.lean : kernelMMD2_gaussKer_singleton_strict_min_at_origin, cosh_lt_exp_half_sq; AntiCollapse/SecondOrder/FiniteSampleGeometry.lean : covariance_rank_le_min, isotropic_requires_dim_add_one, fullGaussSpectralLoss_ge_one_sub_r_div_d, rankAdaptiveSpectralLoss_eq_zero_of_ones_on, isotropic_exists_d1_n2, isotropic_exists_d2_n3, gauss_cov_zero_at_boundary_d1; AntiCollapse/SecondOrder/RankDeficiencyMemory.lean : rankAdaptive_eq_zero_iff_ones_on; AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean : covMatrix_constant_add_smul_eq_sq, covMatrix_constant_path_hasDerivAt_zero; AntiCollapse/SecondOrder/UncenteredSpectral.lean : rawGauss_unit_rank_one_constant_path_deriv_zero; Encoder/InstanceContentBinding.lean : ema_lag_bound; Encoder/PrototypeObjective.lean : empiricalProb_singleton_entropy_zero, deadCount_singleton | - | - | 有限样本代数、秩可达性、精确塌缩一阶导数与标量 EMA 滞后界; 不证优化收敛、梯度方差、语义质量、跨域泛化或训练收益; 未接生产路径 |
| conditioned_dynamics_algebra | dev#sec-2.2.252 | dev | Encoder/ConditionedDynamics.lean : rollout_zero_conditions_const, rollout_const_of_zero_steps, rollout_zero_global_start, rollout_equivariant, scalar_gate_modulation_equivariant, vector_gate_not_equivariant, rollout_collapse_of_equal_conditions, affine_step_separates, modulation_norm_le, modulation_state_norm_le, rollout_displacement_le, affine_gate_zero_init_deriv, affine_gate_nonzero_init_deriv, affine_gate_nonzero_init_zero_value | - | - | 抽象 rollout 归纳、线性 gauge 等变、标量导数 witness 与范数三角不等式; 不证优化收敛、梯度方差、MLP 非线性、真实 autograd、候选选择收益或未来正确性; CPU toy 已核对 P1–P6，未接生产路径 |
