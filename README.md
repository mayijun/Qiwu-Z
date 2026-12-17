# 多模态 JEPA：共享潜空间 Z

本项目研究图像与文本如何进入同一个**连续潜空间** \(Z\)，并在其中完成 JEPA 掩码预测、跨模态对齐、状态依赖推理、解码与 Flow 生成。Z 内不使用离散码本或语义量化瓶颈；离散 token 只出现在输入与读出端。

当前第一阶段聚焦图像 + 文本的非对称共享 \(Z\) 改造，探索在线 / EMA 编码、共享关系核心、模态解码器、PSCO 算子、Flow / score、记忆系统与反塌缩；目标是形成“encoder 输入器官 + Z 大脑 + decoder 输出器官 + 记忆系统在线训练指南针”的整体结构。视频、语音、机器人多通道与完整自反馈闭环属于后续方向。

> **命名区分**：早期私有模态记忆 \(M\) 已移除；记忆系统是在线训练的指南针（统计、健康证据、参考与必要历史），不承担自反馈学习，不压缩或丢弃 token，也不向 decoder 提供内容。具体实现与实验现状见 [实验文档索引](Experiments.md) 与数学文档。

## 项目关注的问题

- 不同模态如何在不强制等长、同位置和完整互相重建的前提下共享连续表示；
- 如何在小 batch、持续训练和有限 GPU 条件下维持非平凡表征与可靠的健康证据；
- 如何把 JEPA、Z 内算子、跨模态读取与生成式解码连接成可验证的架构；
- 哪些结论已由源码、实验或 Lean 支持，哪些仍只是设计假设、候选理论或开放问题。

## 快速开始

CPU 冒烟：

```bash
uv sync --extra cpu --extra data --extra hf --extra train
uv run python -m training.train --preset tiny --steps 150 --tokenizer char --encoder transformer --decoder transformer
```

GPU 真实数据训练、推理、数据准备、AutoDL、预设规模与 checkpoint 说明见 [使用指南](docs/getting-started.md)。

## 文档入口

| 文档 | 内容 |
|---|---|
| [Architecture.md](Architecture.md) | **唯一架构入口**：目标形态、整体结构、核心设计原则、职责边界与演进约束；不写实现细节或实验记录 |
| [Experiments.md](Experiments.md) | **实验文档导航入口**：默认先读 [当前主线状态](docs/experiments/current-status.md)；现行高价值发现、停止清单、实现假设、按日期实验目录索引与历史归档分册见 `docs/experiments/` |
| [使用指南](docs/getting-started.md) | 环境安装、训练 / 推理、数据准备、预设、扫描后端与 checkpoint 操作 |
| [数学文档索引](math.md) | 现行契约、完整推导、DEV 候选、archive 否定理论及 § 路由 |
| [现行数学契约](math/current-contract.md) | 修改模型前的默认入口：当前公式、损失口径、开关、小 batch / DDP 边界与证明限制 |
| [Lean 形式化说明](lean-math/README.md) | 核心命题、证明范围、构建方式与已知缺口 |
| [主干选型](docs/backbone-selection.md) / [解码器选型](docs/decoder-selection.md) | 成熟模块、规模代价与条件性选型建议；旧预设数字以当前 config 为准 |

## 代码导航

- `model/`：编码器、共享关系核心、target-query reader、解码器、JEPA 预测器、PSCO、Flow、记忆系统统计基础设施与模型组装；
- `training/`：损失、课程 / PAC、训练循环、DDP、Flow 阶段与 checkpoint；
- `data_prepare/`：语料、真实图文流、tokenizer、数据下载与台账；
- `inference/`、`evaluation/`：推理生成、检索 / 重建评测与健康证据；
- `dev/`：通过参数指定 ckpt、events 或 run 的通用诊断工具；
- `scripts/`：AutoDL 环境与数据流程；
- `lean-math/`：核心数学命题的 Lean 4 形式化。

**文档分工**：目标架构与设计原则看 [Architecture.md](Architecture.md)；实验简报、当前进展、实现假设与待验证细节看 [Experiments.md](Experiments.md) 导航的 `docs/experiments/` 分册（默认入口为 [current-status.md](docs/experiments/current-status.md)）和 `experiments/`；现行公式、损失口径与默认开关看 [现行数学契约](math/current-contract.md)；实际默认值以 [`model/config.py`](model/config.py)、preset、训练入口和运行配置为准。
