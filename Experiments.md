# 实验文档索引（Experiments.md）

> **定位**：[Architecture.md](Architecture.md) 描述模型目标形态与设计原则；本页只做实验文档的**轻量导航与默认阅读路由**，不保存实验结论、协议或原始读数。
> 受跟踪的实验文档已按 `math.md` 的分册方式拆到 [docs/experiments/](docs/experiments/)；`experiments/` 仍是本地实验目录（被 `.gitignore` 忽略），完整协议、原始 JSON/日志与脚本以各实验目录的 `README.md` 和 `raw/` 为准。
>
> **最近更新**：2026-12-17（拆分自原约 455KB/1248 行 `Experiments.md`，原文归档到 `docs/experiments/archive/`）。

## 文档入口

| 文件 | 作用 | 阅读时机 |
|---|---|---|
| [当前主线状态](docs/experiments/current-status.md) | 当前到哪一步、最大问题、现行配方/默认开关、下一步优先级 | **默认入口**；每次新实验前先读 |
| [现行高价值发现](docs/experiments/findings.md) | 压缩后的有效发现：一句话结论 + 证据入口 + 边界/决策 | 每次新实验前；按主题选读 |
| [已关闭方向与停止清单](docs/experiments/closed-directions.md) | 暂停/关闭清单与不得换名重试的方向 | 开新臂或考虑重试前必读 |
| [实验方向索引](docs/experiments/experiment-index/README.md) | 按研究问题方向组织的 `experiments/` 历史实验入口（多标签：同一实验可同时出现在多个方向页） | 研究某类问题、回查已有尝试或定位实验时先看方向页 |
| [实现假设与待验证细节](docs/experiments/hypotheses.md) | 原 §4（自 Architecture.md 迁出），含验收/实现假设 | 设计实现、验收或架构边界时 |
| [历史关键实验简报（压缩归档）](docs/experiments/archive/key-briefs.md) | 原 §1 各阶段关键实验简报，压缩为每实验一句结论 + 链接 | 回查历史阶段结论时 |
| [高价值发现（压缩归档）](docs/experiments/archive/findings-full.md) | 拆分前发现表，压缩为每实验一句结论 + 证据链接 | 回查历史发现时 |
| [math/current-contract.md](math/current-contract.md) | 现行公式、损失口径、默认配置与证明边界 | 修改模型/损失/采样前必须读 |

## 推荐阅读顺序

1. **新实验 / 新臂前**：[current-status.md](docs/experiments/current-status.md) → [findings.md](docs/experiments/findings.md)（当前主线相关章节）→ [closed-directions.md](docs/experiments/closed-directions.md)；再查直接相关的 `experiments/<date>_cNN-.../README.md`、`math/current-contract.md` 与 `math/dev.md` 对应 § 节点。
2. **定位具体实验 / 回查某方向历史**：先开 [experiment-index/README.md](docs/experiments/experiment-index/README.md)，按问题方向进入对应方向页（一个实验可能同时列在多个方向页，行内「其他方向」给出交叉入口）；目录内协议/读数以 `README.md` 与 `raw/` 为准。
3. **回查历史**：按需读 [archive/key-briefs.md](docs/experiments/archive/key-briefs.md) 或 [archive/findings-full.md](docs/experiments/archive/findings-full.md)，默认不要整册通读。
4. **实现假设 / 验收设计**：读 [hypotheses.md](docs/experiments/hypotheses.md)（含多模态接入 HOLD、对齐/表示/可消费性验收假设）。
5. **数学或源码冲突**：以源码、[math/current-contract.md](math/current-contract.md) 与实验 `raw/` 证据为准，并同步修正文档。

## 常用路由

| 任务 | 入口 |
|---|---|
| 先看当前最大问题、下一步与现行默认开关 | [current-status.md](docs/experiments/current-status.md) |
| 判断某方向是否已关闭/不能重试 | [closed-directions.md](docs/experiments/closed-directions.md) |
| 新实验/新预注册前自动查重已关闭方向 | `python3 scripts/repo_tool.py exp closed-check --experiment <id>` / `--prereg <json>` / `"提案文本"`（blocked 非零退出；`--strict` 连 review 也失败；`--override-reason` 记录显式新前提） |
| 研究某类问题 / 查某个实验编号 / 历史目录 | [experiment-index/README.md](docs/experiments/experiment-index/README.md) → 对应方向页（也可 `rg -n "C652" docs/experiments/experiment-index/`） |
| 多模态接入、路由、槽位（HOLD） | [hypotheses.md §4.6](docs/experiments/hypotheses.md#multimodal-extension-hypotheses) |
| 对齐/表示/可消费性验收假设 | [hypotheses.md §4.1](docs/experiments/hypotheses.md#alignment-verification-hypotheses) |
| 历史阶段关键简报 / 早期发现结论 | [archive/key-briefs.md](docs/experiments/archive/key-briefs.md)、[archive/findings-full.md](docs/experiments/archive/findings-full.md) |
| 现行数学契约、默认配置与证明边界 | [math/current-contract.md](math/current-contract.md) |
| 目标架构与设计原则 | [Architecture.md](Architecture.md) |
| 快速定位实验/数学章节、检查索引与未索引本地实验（只读） | `python3 scripts/repo_tool.py exp status` / `math find <keywords>`（可选本地工具，用法见同目录 `SKILL.md`） |
| 新机制进 GPU pilot 前的 pre-pilot 筛选门与 `pre_pilot_screen` 字段 | [hypotheses.md §4.8](docs/experiments/hypotheses.md#pre-pilot-screen)（工具：`dev/probe.py screen`） |

## 维护规则（保持默认阅读路径短）

- **实验结束时**：在对应 `experiments/<date>_cNN-.../README.md` 写完整协议/读数/边界与 `raw/` 证据；更新 [current-status.md](docs/experiments/current-status.md) 的当前状态/最大问题/下一步/最近更新（§4 只保留最近 5 条，旧条目移出）；在 [findings.md](docs/experiments/findings.md) 只追加 1–3 句压缩条目（结论 + 证据链接 + 边界），不复制原始读数；在 [experiment-index/](docs/experiments/experiment-index/README.md) 中把该实验加入它涉及的**一个或多个**问题方向页（跨方向则各页都挂，并更新其他方向列；方向定义见 `experiment-index/README.md`）。
- **`docs/experiments/archive/`**：2026-12-17 的既有快照表（`findings-full.md`、`key-briefs.md`）已于 2026-12-20 压缩为「每实验一句结论 + 链接」，不再回写；完整协议与原始读数以各实验 `README.md` / `raw/` 为准。需要拆出的长文/详细表以**新建独立 archive 页面**归档（如 `archive/findings-a8-z-transform.md`），由 `current-status.md` / `findings.md` 链接，不并入旧快照表。
- **长度约束与分层**：写文档前先运行 `python3 scripts/check_repo_hygiene.py --budget` 查看各索引剩余容量；单次更新不得超过该文件容量的 20%（pre-commit `I4`），达到 80% 会打印 warn（`I1`/`I2`/`I3`/`I5` 仍硬阻断；`I5` 限制单列单元格长度，超长链接列可用 `python3 scripts/check_repo_hygiene.py --docs --fix` 自动压成「前 N 个 + 等N个」）。分层写入：完整协议/读数只进实验 `README.md` 与 `raw/`；`current-status.md` 只留当前状态/最大问题/下一步/最近 5 条更新；`findings.md` 每条只留结论 + 证据链接 + 边界（不复制协议与原始读数），旧条目/长表拆到独立 archive 页面；`experiment-index/` 每实验一行、单行 ≤ 400 字符。
- **锚点约定**：`plan-2026-12-09` 在 [closed-directions.md](docs/experiments/closed-directions.md#plan-2026-12-09)；`arch-implementation-hypotheses` 等在 [hypotheses.md](docs/experiments/hypotheses.md#arch-implementation-hypotheses)。新增文档间链接请直接指向对应分册。
