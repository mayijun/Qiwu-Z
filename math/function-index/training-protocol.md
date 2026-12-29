# 训练课程、优化器、数据与评测协议

> **关注问题**：训练过程与协议：trunk 课程（默认 stream / none）与 opt-in 课程扩展、静态分层 lr、URGC、EMA 调度、P0 阶梯、参数冻结、优化器/更新/动量诊断、梯度归因、loss 口径、冻结/共训、训练顺序/幂等、数据掩码/valid/padding/空目标聚合协议。（旧 PAC/平稳性课程已归档，见 §3.4/§3.4.2）
> **lean-math 对应**：[`LeanMath/Reasoning/`](../../lean-math/LeanMath/Reasoning) · [`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) · [`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory)
> **相关实验方向**：[训练、优化器、调度与恢复](../../docs/experiments/experiment-index/training-optimizer.md) · [数据、评测与实验协议审计](../../docs/experiments/experiment-index/data-eval-protocol.md) · [损失目标、蒸馏与训练目标设计](../../docs/experiments/experiment-index/loss-objective.md)
> **相关功能页**：[损失目标、跨模态 CE、对比与蒸馏](loss-objective.md) · [推理、算子谱系、时间轴与反馈](reasoning-operator.md) · [损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md) · [语义对齐、坐标帧与源接口](alignment-coordinate.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **42** 条（现行 3 / DEV 36 / 归档 3 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.3](../active.md#sec-2.2.3) | EMA 目标更新 | 现行 | — |
| [§2.2.16 C106](../dev.md#sec-2.2.16-c106) | 恢复 C66-LIF step100 的参数、M̄ 与 Adam 矩；两个 B=1/g=4 窗口使用相同裁剪梯度，比较原生 AdamW8bit 与同反量化矩的 fp32 AdamW… | DEV | — |
| [§2.2.16 C107](../dev.md#sec-2.2.16-c107) | C66-LIF/GELU 的 train/eval 更新窗口、16连续微批 cross/cross-pred 与历史m方向… | DEV | — |
| [§2.2.16 C108](../dev.md#sec-2.2.16-c108) | C66-LIF/GELU step100 各4个固定 eval 窗口独立重放 update101；同梯度/反量化矩比较8bit/fp32 Adam… | DEV | — |
| [§2.2.16 C109](../dev.md#sec-2.2.16-c109) | C66-LIF/GELU step100 各4 eval窗口，weighted 损失按 reader Q/K/V、out/norm/MLP/Q-adapter 与 shared… | DEV | — |
| [§2.2.16 C110](../dev.md#sec-2.2.16-c110) | C109同协议仅eval→train，LIF/GELU step100各4窗；reader cross/cross_pred、QKV/out/MLP/adapter、shared… | DEV | — |
| [§2.2.16 C112](../dev.md#sec-2.2.16-c112) | C109/C110之外补全text/image decoder backbone/out/position、heads、predictor、flow/other；4个train窗… | DEV | — |
| [§2.2.16 C168](../dev.md#sec-2.2.16-c168) | 给定g个微批目标数n_i与非空CE均值ℓ_i：固定1/g的L_F、活跃a个微批均值L_A、全目标token加权L_T；L_F=(a/g)L_A，活跃n_i=k时L_T=L_A… | DEV | [DenseCrossModalCE.lean](../../lean-math/LeanMath/Encoder/DenseCrossModalCE.lean) |
| [§2.2.31](../active.md#sec-2.2.31) | 目标 EMA 的 cosine 调度：μ_t=μ0+(μ1−μ0)(1−cos(πt/T))/2，端点/界/单调 | 现行 | — |
| [§2.2.35](../active.md#sec-2.2.35) | P0 最小 JEPA 阶梯：image→text→shared→cross→decoder 的阶段门；非 full 只保留对应损失 | 现行 | — |
| [§2.2.70](../dev.md#sec-2.2.70) | 完整 text-decoder 参数冻结、grad=None 跳过 Adam/weight decay 与 reader 输入梯度保留 | DEV·默认关闭 | — |
| [§2.2.75](../dev.md#sec-2.2.75) | 统一重建–生成课程（URGC）：任务可见度阶梯、源依赖门与代数边界 | DEV | [UnifiedReconGen.lean](../../lean-math/LeanMath/Reasoning/UnifiedReconGen.lean) |
| [§3.4](../archive.md#sec-3.4) | 多模态硬对齐的训练策略（PAC，2026-12-25 已移除归档） | 归档 | [JEPAAntiCollapse.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/JEPAAntiCollapse.lean) |
| [§3.4.2](../archive.md#sec-3.4.2) | 平稳性门控的多阶段课程（Stationarity-Gated Curriculum，2026-12-25 已移除归档） | 归档 | [LossAttribution.lean](../../lean-math/LeanMath/Encoder/LossAttribution.lean) · [Curriculum.lean](../../lean-math/LeanMath/Reasoning/Curriculum.lean) · [CurriculumDynamicGating.lean](../../lean-math/LeanMath/Reasoning/CurriculumDynamicGating.lean) · 等4个 |
| [§3.4.2 C50](../archive.md#sec-3.4.2-c50) | 损失观测 parts 与实际 loss_contrib 的口径、按目标模态的 PAC 门控（历史）、CF 单次门控归因及 ZU 组装 | 归档 | [LossAttribution.lean](../../lean-math/LeanMath/Encoder/LossAttribution.lean) · [CurriculumGating.lean](../../lean-math/LeanMath/Reasoning/CurriculumGating.lean) |
| [§3.20](../dev.md#sec-3.20) | 训练顺序与幂等对齐：重建 / 生成的有序组合（对齐 = 幂等投影而非往返恒等、解码器单射性决定顺序、同模态零残差不产生对齐、幂等残差两端退化）；未实现 | DEV | [IdempotentAlignment.lean](../../lean-math/LeanMath/Reasoning/IdempotentAlignment.lean) |
| [§3.20.2](../dev.md#sec-3.20.2) | 命题 A：像集 = 不动点集、交换性充分条件、非交换反例 | DEV | — |
| [§3.20.3](../dev.md#sec-3.20.3) | 命题 B/C：解码器单射性决定算子可辨识性；同模态残差为零不产生对齐 | DEV | — |
| [§3.20.4](../dev.md#sec-3.20.4) | 命题 D：幂等残差的两个平凡端与三个护栏 | DEV | — |
| [§3.20.8](../dev.md#sec-3.20.8) | 重建 × 反塌缩为何不构成对齐约束：重建对联合分布零约束（任意 \(P\) 零误差可达）、真实约束来自贝叶斯下界、\(\Sigma_{mm}=I\wedge\Sigma_{it}… | DEV | [ReconInformationGap.lean](../../lean-math/LeanMath/InfoTheory/ReconInformationGap.lean) · [ReconAlignmentScope.lean](../../lean-math/LeanMath/Reasoning/ReconAlignmentScope.lean) |
| [§6](../dev.md#sec-6) | 落到本模型的可检验推论与实验 | DEV | — |
| [§2.2.230](../dev.md#sec-2.2.230) | 语义通道的梯度稀释与污染：1/L、共同模梯度、共同平移不变条件与 stop-grad 下一臂候选（只读理论边界） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.231](../dev.md#sec-2.2.231) | C679/C680 后的数学补充：seed×treatment 不可辨识、线性可读性与优化增益的规范分离、残差投影几何（只读理论边界） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.232](../dev.md#sec-2.2.232) | C679/C680 step-level 只读重分析：延迟相变、固定 2-epoch 右删失与决策边界（只读证据） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.233](../dev.md#sec-2.2.233) | C685 final-ckpt 只读诊断（VQ code usage/loss gap/obs 条件化）与 prefit-VQ + pooled skip-readout 候选（DEV；C686 prefit-VQ 机制门 PASS） | DEV | [DensePatchReadout.lean](../../lean-math/LeanMath/Encoder/DensePatchReadout.lean) |
| [§2.2.234](../dev.md#sec-2.2.234) | 结构 S1 落地：pooled dense-token skip-readout（raw dense + official 2-epoch paired seeds 42/43；C688 预注册；含 residual_only 退化 `poolMean_residual`） | DEV | [DensePatchReadout.lean](../../lean-math/LeanMath/Encoder/DensePatchReadout.lean) |
| <a id="sec-2.2.288"></a>[§2.2.288](../archive.md#sec-2.2.288) | 语义池化查询—头学习率解耦（QLR-SAP）：query 独立 lr 组，不改参数/前向/损失/Z；Lean 5；C874 100 步 G0/G1/G3 PASS，仅 G2 zeroattn 非劣 FAIL 停止 | ARCHIVE（C874 停；默认关） | [SemanticPoolQueryLR.lean](../../lean-math/LeanMath/Encoder/SemanticPoolQueryLR.lean)（5 条） |
| [§2.2.304](../dev.md#sec-2.2.304) | 源平衡配对训练分布（SBPT）：只改训练数据分布（同 query 异源异目标配对），标准 CE 不变；源无关配对 CE≥log2、先验偏移不能破地板、配对 CE<log2 为源使用证书；Lean 9 条；未实现、未预注册、不改默认 | DEV | [SourceBalancedPairing.lean](../../lean-math/LeanMath/Encoder/SourceBalancedPairing.lean) |
| [§2.2.305](../dev.md#sec-2.2.305) | 训练-评测查询协议一致性（Cloze-TC）：全 mask query 训练 p(y\|z) 与 cloze 评测 p(y\|q,z) 的协议错位风险差=I(Y;Q\|Z)≥0；条件独立为零；2×2×2 见证 gap=log2；复用 `cross_text_all_mask_query=False` 开关 + resume 显式覆盖；Lean P1–P4；未预注册前不改默认 | DEV | [ProtocolConditionalGap.lean](../../lean-math/LeanMath/InfoTheory/ProtocolConditionalGap.lean) |
| [§2.2.312](../dev.md#sec-2.2.312) | 可预测性分层训练目标（PSO-Loss v1）：冻结熵增益三层权重 $a/b/r$；共享跨模态 CE 逐 token 加权、自重建 $Z$ 梯度按 $p=1-r$ 掩码；条件受控源使用主门（2×2 条件矩阵、own−donor/own−q、$R^2(\mu)$、MDE/守卫、A0/A1/A2 对照）；Lean L1–L10；未实现/未预注册/不改默认 | DEV | [PredictabilityStratifiedObjective.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityStratifiedObjective.lean) |
| [§2.2.313](../dev.md#sec-2.2.313) | 任务组成与四能力支持（DEV 分析）：恒等/变换混合下 SPT 最优步 ρΔ 与上下文门控必要性；四能力任务/科目组成缺口（A809 审计：25.03% 行零 p_cross、people 93%、text_len=64 仅留 2.44/5 caption）；Lean `TaskCompositionSpt.lean`；不改默认/未预注册 | DEV | [TaskCompositionSpt.lean](../../lean-math/LeanMath/Reasoning/TaskCompositionSpt.lean) |
| [§2.2.314](../dev.md#sec-2.2.314) | 文本补全任务（prefix→suffix）Stage 1 数学门禁：恒等+补全加权最优步 w·d/(1+w)、门控增益、权重单调（L-D1–L-D5）；P013 own CE 9.47/top1 .010 vs no_prefix 8.45/.030；E029/E030 screen 通过、E031 900 步进行中；opt-in 默认关闭 | DEV | [TaskCompositionSpt.lean](../../lean-math/LeanMath/Reasoning/TaskCompositionSpt.lean) |
| [§2.2.315](../dev.md#sec-2.2.315) | 图像接地文本补全（grounded prefix→suffix）E041 前置数学门禁：条件信息分解 G_I/G_P/G_T、源必要性 KL 判据、忽略图像退化与 donor−own=0、共享 reader 干扰与零接地拉回；已实现 opt-in 默认关闭（`dev/common/test_grounded_text_comp_loss.py` 7 passed）；需新增 grounded 端点与数据审计；未预注册/不改默认 | DEV | [GroundedTextCompletion.lean](../../lean-math/LeanMath/InfoTheory/GroundedTextCompletion.lean) |
| [§2.2.316](../dev.md#sec-2.2.316) | 四能力任务组成与显式任务上下文：多任务加权方差分解、最优共享步 d̄、门控增益=加权方差、位移不同时上下文分离严格更优（L-E1–E5）；partial alignment mask 与不可预测坐标 point-MSE 双倍方差（L-F1–F7）；SPT 步长 sigmoid 负饱和斜率界（L-G1）；Lean `FourTaskComposition.lean` 15 条；只读 A816；不改默认、未预注册 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.317](../dev.md#sec-2.2.317) | 图像 masked-region 补全（I2I）任务：block mask → image_online(mask) → image_decoder → masked-region MSE；与 self-recon 加权混合最优步 u*=wc/(ws+wc)d、最小风险非负（Lean I1/I1b）；端点 masked_mse own/zero/shuffle；opt-in 已实现（image_comp_weight/ratio，默认 0/0.5）、CPU 测试 7 项、未预注册训练 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.318](../dev.md#sec-2.2.318) | 提示词上下文混合（prompt choices + prompt drop）数据/协议：`user_prompt_choices` + `user_prompt_drop_prob` 确定性混合；两上下文加权二次风险分解与最优步（Lean H1–H1d）；仅 manifest 资产、默认关闭 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.319](../dev.md#sec-2.2.319) | SPT 步长参数化修复：线性步长 + 盒约束软惩罚（`spt_step_param=linear` + `spt_step_box_penalty`）；线性响应恒 1、盒内惩罚 0、盒外严格下降（Lean L-G2a–c）；默认 sigmoid 不变 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.320](../dev.md#sec-2.2.320) | 将 SPT 路径用于 T2I `img_from_txt` 跨模态路径（`spt_apply_img_cross` opt-in 默认关闭）；T2I 端点风险标量最优步（Lean L-T2I-1）；未预注册 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.321](../dev.md#sec-2.2.321) | E044 诊断：带符号线性路径代价 `C=wΣδ` + 软盒惩罚的标量极小点 `δ*=s_min−w/(2λ)`（可负，Lean L-G3）；移除路径代价的 E045 候选 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.322](../dev.md#sec-2.2.322) | T2I cross-MSE 独立权重 `cross_img_weight`（默认 None=沿用 cross_weight）；加权共享步拉向 T2I（Lean L-E6）；未默认化 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.323](../dev.md#sec-2.2.323) | T2T caption rewrite：双 caption `\n\n`(token 109) 分隔 + `text_comp_split_token_id` 边界 suffix mask；新端点 detail957 source→target 改写；Lean L-T2T-1 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.324](../dev.md#sec-2.2.324) | T2T 混合单/双 caption manifest + `text_comp_split_token_id` 缺省回退 ratio mask；单 caption 保持旧行为；Lean L-T2T-2/3/4 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.325](../dev.md#sec-2.2.325) | 模态无关统一训练协议接口（P3）：`ModalitySpec`（encoder/decoder/target_spaces/loss_adapters/condition_slots）+ `TaskSpec`（source/target/space/mask/weight/mode）；legacy 映射与默认关闭；B=1/g=4、空源/空目标；Lean U1–U10 | DEV | [UnifiedTaskProtocol.lean](../../lean-math/LeanMath/Reasoning/UnifiedTaskProtocol.lean) |
| [§2.2.326](../dev.md#sec-2.2.326) | rewrite 分支 text_decoder 参数 stop-grad（`t2t_freeze_rewrite_decoder` opt-in 默认 False）；decoder 只由标准单 caption 损失更新，encoder 保留 rewrite 梯度；Lean L-T2T-8/9/10 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.327](../dev.md#sec-2.2.327) | rewrite 零初始化残差适配器（`t2t_rewrite_adapter` opt-in 默认 False）；detach encoder + freeze decoder，仅 adapter 更新；T2T 端点应用 adapter；Lean L-T2T-11/12/13 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.328](../dev.md#sec-2.2.328) | 双 caption 双 text_comp：主视图 ratio 标准补全（恢复 A0 100% 频率）+ 完整视图 adapter rewrite；`t2t_keep_primary_text_comp` opt-in 默认 False；Lean L-T2T-14/15 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
