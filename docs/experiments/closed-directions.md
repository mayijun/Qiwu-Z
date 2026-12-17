# 已关闭方向与停止清单（原 §2）

> 本清单整合 2026-12-09 的暂停清单与 2026-12-16 的读数关闭项。除非出现新的数学前提、不同统计单位或新证据，不要换名重试。
> 归档日期：2026-12-17；原 `Experiments.md` §2 内容原样搬迁，锚点 `plan-2026-12-09` 保留。

<a id="plan-2026-12-09"></a>
### 2.1 2026-12-09 方案调整（先区分更新失效与泛化失效）

C94–C106 后，所测配对、同图多 caption、文本 CE 相对尺度、other-source logit margin、等权序列均值 PR 与随机选句均未形成可迁移配对收益；AdamW8bit 与 fp32 AdamW 一步差异也不足以解释问题。因此：

1. **P0：只读更新轨迹，不先改优化器。** 后续审计见 [C106](../../experiments/2026-12-09_c106-optimizer-update/README.md)/[C108](../../experiments/2026-12-09_c108-optimizer-update-windows/README.md)/[C109](../../experiments/2026-12-09_c109-loss-path-attribution/README.md)/[C123](../../experiments/2026-12-09_c123-adam-component/README.md)：不支持“持续实际 Adam 反向更新/动量损坏”；停止动量/GRL/投影干预线。
2. **P1：固定小集合的“可优化性—泛化”分诊。** 固定 16 对验收必须同时报告 own CE、margin、top1、off-diagonal/all-cell 与未见流；不能把 own CE 下降当身份记忆或“只差泛化”。
3. **评价协议先于新训练。** 检索保留 any-caption 口径与图像簇 bootstrap；CE32/source16 至少两窗口并固定 valid/decoder 精度；region 比较使用相同 query/候选/donor 配对差值。
4. **明确暂停。** 不扫描 C96 文本权重、C100 margin/权重、C103 r/w、C105 caption 采样、C111 K/权重/detach、C114 M̄、C115 rotated offset/lr/步数/seed、C117 δ/层/lr；不简单延长或扩大 B；不直接最大化 pooled \(C_{IT}\)/Frobenius/nuclear；不重启普通 pooled/no-mask 教师蒸馏；不依据小样本审计做全量数据重排/清洗。
5. **反塌缩与配对分开验收。** 单一训练前缀低 PR 不等于 held-out 泛化失败；C119/C121 的精度修复不等同反塌缩改善或严格 PSD；EMA/W/B 只作只读诊断；C153/C158/C159 等不授权新增谱/压缩/不变性目标。

### 2.2 2026-12-16 读数与结构侧关闭项

- **不要再用 raw/identity 当唯一门禁**：验收同时报 `procrustes + cca_k(n≥2k) + null + 同模态天花板`；帧证书必须报支撑秩与 split-half 稳定性；帧只作逐 ckpt 事后标定的 non-trainable 接口缓冲，不得写入损失。
- **不再把 pooled 教师/词目标/锚 CE 当对齐主线**：池化级词目标族（单字、类平衡、参考偏置、多词、双边锚 CE）、普通 pooled 教师蒸馏、闭式 adapter/adapter 权重路线、共享槽位、中心化 pooled 共同目标均已按预注册关闭或收束。
- **不再改 shared core 的随机化/单调结构押注**：pre-core 帧（内部换基）、全 core 解冻、冻结 projection 只训 head、frontend→Z 零初始化旁路、SSM 段缩放/固定池化路线均已阴性；若重开共享主干公共坐标，先针对 SSM 段提新结构 + 数学/Lean + 新预注册。
- **不再用 CE/margin 族补 decoder 源使用**：source-swap margin、source-necessary CE、直连 source token、token 级源损失（`NO_TOKEN_STRATUM`）、C562 计数直连等均未建立样本特异内容；C583 进一步表明冻结 reader/encoder 的 decoder-only donor-answer CE 不仅无增益，还坍缩为答案先验/方向捷径且代价不降（3.88× 梯度、cross_txt +.081），关闭 decoder-only 隔离路线；下一步是输入表示/实例级监督/匹配 tap 的消费者门，不是继续调权重。
- **不再重复帧/尺度伪修复**：低秩化/一致性正则/白化/CCLS 之外的经验性调参；跨 ckpt 复用帧；开放集帧推断；把闭集判帧分数当唯一门禁；把教师 pooler 确定性接入说成 encoder 已学会对齐。
- **不再做未过 G1–G5 的新模态路由/槽位实现**：详见 [实现假设 §4.6](hypotheses.md#multimodal-extension-hypotheses)；候选 A/B/C 在通过固定集、held-out、token 反塌缩与 B=1/g=4 前不得接默认/接回 encoder。
