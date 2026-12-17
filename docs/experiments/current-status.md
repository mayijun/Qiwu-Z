# 实验主线当前状态（默认入口）

> **更新**：2026-12-17 21:10（C653 完成；C654 已预注册、尚未完成）。
> 本页是每次新实验前的**默认入口**：只回答「现在到哪一步、当前最大问题、现行配方/默认开关、下一步优先级、哪些不能重试」。原始读数、协议与边界以各实验 `README.md` / `raw/` 与 [现行数学契约](../../math/current-contract.md) 为准；本页与源码/契约冲突时，以源码与契约核实并修正本页。
>
> 配套阅读：[findings.md](findings.md)（压缩版高价值发现）、[closed-directions.md](closed-directions.md)（停止清单）、[experiment-index/README.md](experiment-index/README.md)（按问题方向定位实验）、[hypotheses.md](hypotheses.md)（实现假设与验收）。

## 1. 当前最大问题（一句话）

**decoder 源消费的瓶颈已从「源信息有没有到 decoder」转到 cross-attn 的 message 构造与注意力分布**：C653 固定线性增益 `g=ρ` 首次在 300 步 seed42 同时通过 G0–G6（源消费显著为正、CE 健康、保护语义/几何/长步不变），但 G7 机制门失败——attention 再坍缩（熵 .027、有效 key 1.22/256）且 `msg/h=.349` 超预算 `.2242`，相对无 cross-attn 仍有约 `.100 nat` own CE 税；按预注册判 `negative`，不转默认、不改门。下一步是已预注册的 **C654「余弦 Q/K + 固定线性增益 g=ρ」**（C653 ckpt 上的推理时探索性预览：`msg/h .177`、熵 `.981`、有效 key `230/256`、`delta_cross_only +.0249` CI 正、natural32 own CE `5.478`/top1 `.2254`，支持该假设；正式结论待 C654 完成）。

## 2. 当前状态速查

| 主题 | 当前结论（压缩） | 关键入口 |
|---|---|---|
| **默认配置固化（2026-12-17）** | 新配置默认：`decoder_source_cross_attn=True`、`decoder_cross_attn_lr_scale=25.0`、`decoder_cross_attn_gate_learnable=False`（unit gate=1.0）、`decoder_source_skip=0.0`；新增预设 `0.3b_real`：双 SigLIP 塔冻结 + `native_text_no_mask` + W_raw 坐标保护帧（`pooled_protect_rank=96`、`mode=head`、`require_head_frame_init=True`）+ `hybrid+scalar_rms`（C637 暂定）+ `encoder_co_train_guard="auto"`。细节与迁移例外以契约顶部为准。 | [current-contract](../../math/current-contract.md)、[config.py](../../model/config.py) |
| **语义对齐 / 坐标保护** | **W_raw 坐标保持帧**（C620，非 QR）使保护坐标 raw i2t/t2i `.3438/.3242`（Q 帧 0/0）、centered `.6797/.6562`；**冻结保护 head 前 96 行+bias**（C623）把 raw 提到 **`.71484/.75391`**、centered `.71875/.74609`，同时源消费 G1 ΔCE **+.04690** CI [+.02678,+.06731]（系列最强）。C627/C628/C629 跨 seed、200 步复现（raw 差 ≤.0078；C629 G1 +.10053 CI [+.08179,+.12025]）；C640/C646/C647/C652/C653 300 步下保护坐标与几何保持（vs C623 差 ≤.0039）。边界：单/双 seed、4k/16k 标定、检索代理，不等同自由生成或长训；`freeze_protected_head` 为实验 opt-in，未进 preset。 | [C620](../../experiments/2026-12-17_c620-coordinate-frame-alignment/README.md)、[C623](../../experiments/2026-12-17_c623-protected-head-freeze/README.md)、[C629](../../experiments/2026-12-17_c629-protected-head-freeze-200-seed43/README.md)、[DEV §2.2.199–200](../../math/dev.md#sec-2.2.199) |
| **Decoder 源消费** | C614（M4 cross-attn、去 skip、固定 unit gate=1.0）首次在自然 caption 过源消费主门（32 对 ΔCE +.06064 CI [+.0320,+.0925]、own CE 5.5904/top1 .2135）；C616–C618 跨 seed/256 主样本复现（三 seed 合并 +.0341 CI [+.0204,+.0484]）；C622 200 步 +.03993 CI [+.0061,+.0695]，G3 32 对 top1 .1425 贴线失败。**C653（300 步配方，最新行为读数）**：G1 512 ΔCE **+.02812** CI [+.00547,+.05087]、hidden **.29590**、own CE **5.6483**/top1 **.1848**、G4/G5/G6 PASS，one-shot own/other Jaccard `.8789`（开始出现源相关生成差异）；但 G7 机制门失败（见 §1），不转默认。 | [C614](../../experiments/2026-12-17_c614-natural-crosstn-noskip/README.md)、[C618](../../experiments/2026-12-17_c618-natural-crosstn-seed44-256/README.md)、[C653](../../experiments/2026-12-17_c653-linear-source-gain/README.md) |
| **Cross-attn 机制定位** | C640 路径分解：M4 cross-attn 单独承担源敏感（cross-only 换源 ΔCE +.1438 CI 正），但抬高 own CE `.74 nat`；C646 硬 RMS 上界 / C647 软饱和保住 CE 健康与范数上界（natural96 CE 5.539–5.553），但源敏感仍坍缩（有效 key 1.1–1.14）；C652 余弦 Q/K 把覆盖完全恢复（有效 key 250/256、熵 .9957）但 ΔCE −.00017 CI 跨 0、hidden .0072 ⇒ **瓶颈在 message 构造而非注意力覆盖本身**。C653 固定线性增益让行为门全过，但 attention 仍单 key 坍缩且无输入依赖的绝对幅度上界。 | [C640](../../experiments/2026-12-17_c640-protected-head-freeze-300/README.md)、[C646](../../experiments/2026-12-17_c646-cross-attn-msg-cap/README.md)、[C647](../../experiments/2026-12-17_c647-cross-attn-softcap/README.md)、[C652](../../experiments/2026-12-17_c652-cosine-source-attention/README.md)、[C653](../../experiments/2026-12-17_c653-linear-source-gain/README.md) |
| **反塌缩 / 共训** | CE/源共训（无 JEPA/重建）在解冻 encoder 时需要显式几何守卫：C606（shared_online 共训 + token PR 铰链）全门 PASS；C608 窗口总协方差守卫 G4 FAIL（between 主导）；**C609 加图像序列均值 FIFO PR 守卫后 G0–G4 全 PASS**（首个全 encoder 123.5M 共训正结果，token PR/d .1283）；C611 真 200 步 pre/post-refit 均 PASS（G5 余量小）。C639 EMA 守卫两 seed 自然 caption CE 改善稳健（−.222/−.329）但 top1 方向相反 ⇒ 只保留 DEV，不转默认。 | [C609](../../experiments/2026-12-17_c609-cloze-mean-pr/README.md)、[C611](../../experiments/2026-12-17_c611-cloze-mean-pr-200b/README.md)、[C639](../../experiments/2026-12-17_c639-c638-ema-natural-multiseed/README.md)、[DEV §2.2.195–197](../../math/dev.md#sec-2.2.196)、[§2.2.201](../../math/dev.md#sec-2.2.201) |
| **主干 core / norm** | C624 在 C622 配方下 hybrid+LayerNorm 显著优于 transformer+scalar_rms（natural96 top1 .1663 vs .1324）；C637 2×2 显示是交互而非普遍主效应（H_LN/T_LN/H_RMS/T_RMS top1 .1512/.1547/.1657/.1353），当前 `MJEPAConfig` 与 preset **暂定 hybrid+scalar_rms**，待第二 seed 复核；位置诊断显示 T 不缺位置特征但缺顺序混合。 | [C624](../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md)、[C637](../../experiments/2026-12-17_c637-core-norm-2x2-position/README.md) |
| **Transformer QK norm** | C645 同批三格 P1/P2 显著（T_LN+QK 与 T_RMS+QK 优于 T_LN），但效应量与跨批波动同量级（同配置 C637 vs C645 own CE 差 .176）；C649 两 seed 复核未复现，裁决 `inconclusive` ⇒ 撤回该候选，`core_qk_norm` 保持默认关；后续结构小臂须先固定可复现测量口径。 | [C645](../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md)、[C649](../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md) |
| **读出与帧协议** | 可部署语义读出仍是 **frontend post-hoc 教师帧 + CSLS**，逐 ckpt 标定；帧是函数不是坐标（跨 ckpt 复用掉到 .01–.04），帧身份/预处理协议/tap 由数据管线声明、缺声明 fail-closed；闭集帧库只做验证，禁止开放集帧推断。语义锚定块（C555）是结构对齐而非 encoder 学会对齐，不得进入 JEPA/重建/decoder。C651 同步旋转 A/B 判 `no_effect`（不恢复跨子空间 raw 保护坐标）。 | [C555](../../experiments/2026-12-16_c555-semantic-anchor-block/README.md)、[C651](../../experiments/2026-12-17_c651-sync-readout-rotation/README.md)、[frame-calibration-cost](../../experiments/2026-12-16_frame-calibration-cost/README.md) |
| **多模态接入 / 路由 / 槽位** | **HOLD**：自适应路由 R0–R3、变长槽位、缺失模态协议均未实现；恢复须过 G1–G5（对应型证据与声明式准入），不得以接口可运行、loss 下降或 head 检索提升代替对齐。 | [hypotheses §4.6](hypotheses.md#multimodal-extension-hypotheses)、[closed-directions](closed-directions.md) |
| **已关闭方向** | 停止清单（CE/margin/source-swap/bank/旧 reader 源通道、pooled 教师蒸馏、帧/尺度伪修复、多模态未过门路由等）统一见 [closed-directions.md](closed-directions.md)；重开需新数学前提/新证据。 | [closed-directions.md](closed-directions.md) |

## 3. 下一步优先级

1. **C654（已预注册，未完成）**：`余弦 Q/K + 固定线性增益 g=ρ`，检验能否同时保住注意力覆盖、源敏感、CE 健康与残差预算（C653 探索性预览支持，见 [C654 目录](../../experiments/2026-12-17_c654-cosine-linear-gain/)）。
2. **若 C654 仍不过机制门**：按 C652/C653 边界，不调 Q/K/ρ 与饱和形状；转向 **message 构造**或 **reader 源差通路**（先数学 + Lean + 预注册，见 DEV §2.2.212–214 与 findings）。
3. **不重复**：先读 [closed-directions.md](closed-directions.md)；不在旧 CE/margin/源残差直通/池化/加宽/标定路线换名重试。
4. **验收口径**：统一对齐/语义、源消费、几何/反塌缩、输出健康、长步不变性；边界默认单 seed、100–300 步、B=1/g=4，转默认须多 seed 与第二档验证。

## 4. 最近主线更新（倒序，细节见 findings / 实验 README）

- **2026-12-17 21:03 C653**：线性增益 `g=ρ` 300 步 G0–G6 全 PASS、G7 FAIL（`negative`：机制门失败、行为门全过）；探索性预览指向 C654。
- **2026-12-17 20:04 C652**：余弦 Q/K 300 步 G0/G3–G7 PASS、G1/G2 FAIL（`attention_cover_only`：覆盖恢复但 message 仍源无关）。
- **2026-12-17 19:22 C651**：保护读出同步旋转 `no_effect`。
- **2026-12-17 17:12 / 16:25 C647 / C646**：软/硬 message 范数上界保住 CE 健康与上界，但源敏感坍缩、注意力单 key。
- **2026-12-17 15:34 C640**：300 步路径分解把源敏感归到 M4 cross-attn，同时抬高 own CE .74 nat。
- **2026-12-17 15:15 / 11:45 C639 / C630**：EMA 守卫 CE 改善跨 seed 稳健但 top1/检索不稳健，仅 DEV。
- **2026-12-17 12:24–08:42 C629 / C628 / C627 / C623**：冻结保护 head + 固定 curriculum 跨 seed/200 步全门 PASS，保护坐标与源消费稳固。
- **2026-12-17 18:40 / 15:05 / 10:48 C649 / C637 / C624**：core/norm 交互与 QK norm 复核（撤回 QK 候选，暂定 hybrid+scalar_rms）。
