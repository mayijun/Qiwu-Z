# SPT 语义目标、黎曼淹没纤维噪声与 PGSA-NRS 讨论整理

日期：2026-12-29
状态：DEV 讨论/定理草稿记录；不改变默认路径、不改现有实验结论、未预注册。

## 1. 会话主题与结论摘要

本会话围绕 `Architecture.md` 的约束——“共同 Z 保持连续、无量化瓶颈、理想无噪；不可预测细节由 decoder 优先或 Z 外过程承担”——讨论了以下问题：

1. 当前文本生成是 flow 还是自回归；
2. SPT 找到无噪语义目标 $z^\*$ 后，如何“反向加噪”补不可预测细节供 decoder 使用；
3. 为什么 flow 应靠近 $z^\*$ 所在的语义纤维，而不是经过无噪点 $z^\*$；
4. 将语义 base / 细节 fiber 的黎曼淹没、O'Neill 曲率项、SPT 反向加噪收敛性写成 Lean 4 定理草稿；
5. encoder 是否是生成过程的逆过程，以及训练时同一样本能否共享同一噪声起点；
6. Z 空间语义对齐最优范围如何与分辨率、黎曼度量选择联系；
7. 结合 PGSA-NRS 的优化方案。

核心共识：**语义 base（共同 Z）与细节 fiber 应分开**。SPT/flow 的语义投影收敛到 $z^\*$ 所在纤维，细节噪声留在 fiber/decoder 侧，不写回无噪 Z。

## 2. 文本生成机制澄清

当前代码里有两种“生成”语义，要分开看：

- **旧自由生成入口** `inference/run.py`（`generate_text` / `conditional_generate`）：仍是从高斯噪声 $z_0\sim\mathcal N(0,I)$ 用 velocity ODE 积分到 $z_1$，再由并行、非因果的文本 decoder `model/decoder.py` 一次性输出整序列 logits。它是旧式 flow matching（噪声→Z），默认 `flow_in_pretrain=False`，不是理想无噪 Z 条件下的条件变换语义。
- **当前主要训练/评测路径**：`training/losses.py` 中 `text_comp`、grounded、T2T rewrite 等是 teacher-forced 并行 CE；解码器也不是自回归逐 token 生成。当前条件任务主要是“源/条件 Z → 目标 Z/文本位”的确定性或门控对齐。

因此结论是：**现状是过渡态**——自由生成保留旧 flow（噪声→Z），条件训练和 SPT 路径是无噪 Z 条件变换 + 并行 decoder。理想设定下条件生成应统一为无噪 Z 条件输运 + decoder 侧细节生成，而不是把高斯噪声注入共同 Z。

## 3. SPT 目标与“反向加噪”的正确几何位置

用户澄清的两段式：

1. SPT 在无噪 Z 空间中找到语义目标 $z^\*$（可预测/半可预测语义与结构）；
2. 在 $z^\*$ 上“反向加噪”补不可预测细节，供 decoder 渲染输出。

对应数学位置：

- 普通 flow matching 是噪声 $\to$ Z；
- 这里应是 **SPT 得到无噪 $z^\*$ $\to$ 结构化细节噪声/残差生成 $\to$ decoder 补细节**；
- 噪声属于 $z^\*$ 之外的 fiber/渲染状态，不污染共同 Z 的语义内容。

后续进一步修正：若把中间时刻设为 $z_\tau=z^\*$（硬锚点），等价于在中间把细节噪声清零，违反“Z 无噪但生成仍需细节噪声”的要求。正确语义是 **flow 靠近语义纤维 $\pi^{-1}(z^\*)$，而不是经过无噪点 $(z^\*,0)$**。

## 4. 黎曼淹没模型与核心命题

设 decoder 侧环境状态空间为黎曼淹没：

$$
\pi:(M,g)\longrightarrow(\mathcal B,h),\qquad x=(b,r),
$$

- $b=\pi(x)$：语义 base 分量（投影到共同 Z 的语义区域/流形，目标为 $z^\*$）；
- $r$：细节纤维分量（不可预测细节，位于 Z 语义之外）；
- 语义纤维 $F_{z^\*}=\{(z^\*,s)\mid s\in\mathbb R\}$。

核心要求：在 flow 的中间/目标时刻，base 投影靠近 $z^\*$，但 fiber 细节 $r\neq0$：

$$
b_{t^\*}\approx z^\*,\qquad r_{t^\*}\neq0,\qquad
d_g^2\big(x_{t^\*},(z^\*,0)\big)=\|r_{t^\*}\|^2>0.
$$

### 4.1 优化目标与正则

- 条件 flow matching 到最终带细节目标 $x_1$：
  $$L_{\rm CFM}=\mathbb E\big\|v_\theta(x_t,t,c)-\dot x_t\big\|_g^2;$$
- 语义纤维靠近项（只约束 base 投影）：
  $$L_{\rm sem}=\mathbb E_t\big[\kappa(t)\,d_B^2(\pi(x_t),z^\*)\big],$$
  更严格可写成到纤维集合 $F_{z^\*}$ 的距离（只依赖 base 距离）；必要时加纤维非塌缩项，如
  $$\max\big(0,\delta^2-\|r_t\|^2\big)^2.$$

### 4.2 O'Neill 曲率项

Riemannian submersion 的 O'Neill A 张量：

$$
A_XY=\frac12 V([X,Y]),\qquad
K_B(\pi_*X,\pi_*Y)=K_M(X,Y)+3\|A_XY\|^2
=K_M(X,Y)+\frac34\|V([X,Y])\|^2.
$$

其作用：$K_A=3\sup\|A\|^2\ge0$ 提高 base 曲率系数，收紧 SPT 步长条件；在 Heisenberg 局部模型上 $K_M=-3/4$、$K_A=3/4$，商基曲率 $K_B=0$，正好抵消负曲率。

### 4.3 SPT 反向加噪收敛性定理（SPT-RN，草稿）

假设固定步长 $\eta>0$，语义 base 误差一步递推

$$
e_{k+1}\le \rho e_k+\eta^2\varepsilon_{\rm flow},\qquad
e_k=d_B(b_k,z^\*),\qquad
\rho=1-\eta\mu+\eta^2\kappa_B,
$$

其中 $\mu>0$ 为语义收缩率，$\kappa_B=\bar K_M+K_A$，$K_A=3\sup\|A\|^2\ge0$，并假设 $\eta\kappa_B<\mu$、$0\le\rho<1$。则：

1. 语义 base 几何收敛：
   $$e_k\le \rho^k e_0+\frac{1-\rho^k}{1-\rho}\eta^2\varepsilon_{\rm flow};$$
   $\varepsilon_{\rm flow}=0$ 时 $e_k\le\rho^k e_0\to0$；
2. 由纤维距离恒等式
   $$d^2\big((b_k,r_k),F_{z^\*}\big)=e_k^2\to0,$$
   而到无噪点距离
   $$d^2\big((b_k,r_k),(z^\*,0)\big)=e_k^2+\|r_k\|^2$$
   只要 fiber 细节非退化就不趋于零：flow 收敛到语义纤维，而非经过 $z^\*$；
3. 细节反向加噪采用 OU 型注入：
   $$r_{k+1}=(1-\eta\lambda)r_k+\eta\lambda m(z^\*)
     +\sqrt{\eta}\,\Sigma_{\rm inj}^{1/2}\xi_k,$$
   $\Sigma_{\rm inj}=\lambda(2-\eta\lambda)\Sigma(z^\*)$，$0<\eta\lambda<2$，则均值误差按 $(1-\eta\lambda)^k\to0$ 收敛、协方差不动点为
   $$v_\infty=\frac{\sigma^2}{\lambda(2-\eta\lambda)},$$
   选择注入协方差后平稳协方差正好等于目标 $\Sigma(z^\*)$；各向异性结构保留。

## 5. Encoder 是否是完全相反的过程？

结论：**只在语义 base/商空间成立，fiber 上不是全局逆**。

- 生成侧是多对一：同一 $z^\*$ 加上不同细节噪声/纤维 $r$ 可生成不同细节输出 $y$；
- encoder $E(y)$ 可视为 base 商空间上的逆投影/逆输运：
  $$E\big(D(z^\*,r)\big)\approx z^\*,$$
  即语义 base 的噪声不变右逆；
- 但完整状态不能从 Z 恢复细节；若要精确逆，需要保留 fiber 细节 $r$，而它不能进入共同 Z，推理期 decoder 也不能读 encoder 私有旁路；
- 因此 encoder 是 **base 水平方向的近似逆**，不是完整观测的全局逆。

### 5.1 同一样本共享噪声起点

训练时可以对同一样本抽一次细节噪声 $r_0$，在 decoder 细节流、训练期后验重参数化、循环一致性损失中复用同一 $r_0$（common random numbers）：

- 降低配对训练方差，保证不同分支比较同一细节样本；
- 但 encoder 输出 $E(y)$ 不能依赖 $r_0$，否则噪声会进入 Z；
- 对真实数据，$r_0$ 不是“真实生成该样本的噪声”，只是人为耦合；只有 decoder 自生成且保存 $r_0$ 的 replay/合成数据才谈得上精确逆过程；
- 训练目标可写成语义一致 + 细节配对：
  $$L_{\rm pair}=\mathbb E_{y,r_0}\Big[\ell\big(D_\phi(E(y),\Phi(r_0;E(y))),y\big)\Big]
    +\lambda_{\rm sem}\big\|E(D_\phi(E(y),r_1))-E(y)\big\|^2.$$

## 6. Z 语义对齐最优范围、分辨率与黎曼度量

不能先验定死成一个全局常数；可操作定义是 **分辨率/条件条件化的 base 区域/度量球**：

$$
\mathcal R_{r,c}=\{z\in\mathcal B:\ d_{h_{r,c}}(z,z^\*)^2\le \rho_{r,c}^2\},\qquad
h_{r,c}\approx\Sigma_{\rm sem}^{-1}(r,c)\ \text{或 Fisher 型度量}.
$$

要点：

- 到纤维的距离只依赖 base 投影：
  $$d^2\big((b,r),F_{z^\*}\big)=d_B^2(b,z^\*),$$
  所以语义对齐范围是在 base 上量出的区域，不是把 base/fiber 混在一起的固定欧氏半径；
- 分辨率决定语义/细节分界：高分辨率下更多高频内容进入 fiber，base 对齐范围应收缩/重塑；固定 Z 容量下分辨率与语义对齐范围存在权衡；
- “最优半径”可按风险最小化定义：语义漏对齐风险 + 细节被硬拉进 base 的泄漏风险 + 容量代价，实际用条件协方差分位半径标定；
- 黎曼空间选择本质是选 base 度量 $h$、水平分布 $H$ 与 fiber 度量 $g_V$；语义对齐范围按 $h$ 定义，O'Neill 项 $3\|A\|^2$ 衡量水平分布不可积造成的曲率/步长代价，好的度量应让语义方向尽量水平、细节方向尽量垂直并控制 $A$。

## 7. 结合 PGSA-NRS 的优化方案

背景：`PGSA-NRS`（§2.2.307–311，`model/optin/pgsa_nrs.py`，默认关闭）当前包含可预测性门控对齐 `gated alignment`、噪声参考软收缩 `noise shrink`、语义/噪声基 $Q/T$、Kish 有效样本量门控、相对退火和外部注入度量 $G$；定义 E0 的内生 $G_\theta$ 头尚未实现。既有结果：E015 `pilot_fail_stop`；E017 修正后单 seed/100 步 pilot pass；E020 长训 `long_run_completed_with_regression`，其中 `own−q` 回退；仍为 DEV opt-in，默认关闭。

**第一轮 opt-in 实现（2026-12-29，默认全关，旧路径不变）**：已落地 7.1 的 fiber 方差保持/非塌缩项与 7.2 的可观测耦合代理：
- `model/optin/pgsa_nrs.py` 新增 `pgsa_coupling_proxy`（G-正交 $Q/T$ 坐标下 residual 交叉协方差归一化能量，∈[0,1] 数值界）与 `pgsa_fiber_share_penalties`（目标 share 匹配 + 下界惩罚）；
- 新增配置/CLI：`pgsa_nrs_fiber_target_weight`（默认 0）、`pgsa_nrs_fiber_target_share`（默认 0.05）、`pgsa_nrs_fiber_noncollapse_weight`（默认 0）、`pgsa_nrs_fiber_floor_share`（默认 0.02）、`pgsa_nrs_coupling_weight`（默认 0）；均已接入 `model/config.py` 校验、`training/optin/cli.py` 与 `training/train.py` resume 显式覆盖；
- 新权重为 0 时 `pgsa_nrs_noise` 与旧 classic shrink 逐项一致；新增诊断键 `pgsa_nrs_noise_classic`、`pgsa_nrs_fiber_target`、`pgsa_nrs_fiber_noncollapse`、`pgsa_nrs_coupling_proxy`、`pgsa_nrs_coupling`；
- 新增 CPU 测试 `dev/common/test_pgsa_nrs_fiber.py` 6/6 通过；既有 D002 PGSA CPU smoke 7/7 通过；改动文件 `py_compile` 通过。

**第二轮 opt-in 实现（2026-12-29，默认全关）**：已落地 7.2 内生 $G_\theta$ 学习头与 7.3 共享噪声语义不变性损失：
- `model/optin/pgsa_nrs.py` 新增 `PGSAEndogenousMetric`（定义 E0）：输入 detached 语义 anchor + PGSA 在线反馈（g_ema/noise_share/eta/逐样本 residual 能量），逐样本输出对角 SPD `G_theta [B,d,d]`；`u=clamp(logits,-c,c), c=0.5*log(cond_max)`，`diag=exp(u)/mean(exp(u))`，故 `tr=d`、`cond≤cond_max`、非有限行 fail-closed 回退 `I`；输出层零权重 + 极小非均匀 bias ramp 避免 `is_identity_metric` 切断梯度（初始 G≈I），stop-grad 输入默认开；
- `pgsa_nrs_loss` 支持 head 度量 `[B,d,d]`：base 对齐、per-sample fiber energy/share/coupling 与 `export_gate_bundle/export_online_stats(metric=...)` 全链路消费，无 batch 统计；新增 `pgsa_nrs_metric_head/trace/cond_mean/cond_max/diag_min/diag_max` 诊断键；
- 新增 `model/optin/pgsa_invariance.py::shared_noise_semantic_invariance_loss`：
  - 图像分支 `Z -> image_decoder -> denormalize/clamp -> image_online -> Z` 往返；
  - 文本分支 `Z -> text_decoder(logits) -> argmax ids -> text_online -> Z` 往返，并附加 detached clean logits 的 KL 约束（避免 argmax 离散路径切断 decoder 梯度）；
  - **噪声只在模态内共享，不跨模态**：图像与文本分支分别使用 `shared_noise_image [B,k]` / `shared_noise_text [B,k]`（未提供时各自独立采样），因为图像/文本细节噪声统计不同；单模态激活才接受 legacy `shared_noise`，两模态同时激活传入会报错；噪声先投影到 PGSA noise_basis（fiber）再扰动 decoder 输入；重编码语义 anchor 对齐原 anchor（默认 stop-grad 防止常数塌缩）；缺失/非法的单个分支 fail-closed 跳过，全部无效时返回零损失；
- 配置/CLI/resume 已接入：`pgsa_nrs_metric_head_enabled`（默认 False）、`pgsa_nrs_metric_head_hidden`（32）、`pgsa_nrs_metric_head_cond_max`（100）、`pgsa_nrs_metric_head_stopgrad_inputs`（True）；`pgsa_nrs_invariance_weight`（0）、`pgsa_nrs_invariance_noise_scale`（0.1）、`pgsa_nrs_invariance_stopgrad_target`（True）、`pgsa_nrs_invariance_mse_weight`（1）、`pgsa_nrs_invariance_cos_weight`（1）、`pgsa_nrs_invariance_image_weight`（1）、`pgsa_nrs_invariance_text_weight`（1）、`pgsa_nrs_invariance_text_logit_weight`（0.1）；启用 head 或 invariance_weight>0 强制要求 `pgsa_nrs_enabled=True`；
- 新增测试 `dev/common/test_pgsa_nrs_fiber.py` 8/8、`dev/common/test_pgsa_invariance.py` 7/7 通过（含 tiny 模型图像+文本往返 forward/backward、head 条件数与回退、共享噪声梯度、文本分支梯度与失败关闭）；D002 PGSA CPU smoke 7/7 仍通过。

尚未做：$G_\theta$ 头与不变性损失的预注册 100 步配对 screen 与多 seed 验证；所有新增项保持 DEV opt-in，默认关闭。

**E053 预注册实验（2026-12-29）**：已创建 `experiments/2026-12-29_e053-pgsa-nrs-fiber-metric-invariance-screen-s100/`，在 E023 冻结代码底上叠加本 session 新模块，冻结 `assets/frozen_code` 与 `raw/protocol_e053.json`；arms 为 `legacy`（E023 PGSA-NRS full）与 `new`（legacy + fiber 保持/耦合代理 + 内生 $G_\theta$ 头 + 图像/文本共享噪声语义不变性组合包）。已入队 Q0376（westb4090，E052 之后），待结果回写。Lean 文件补充 `PgsaNrsV2` 三条核心命题（fiber 惩罚非负、不变性损失非负、对角 SPD 度量抽象性质）并构建通过。

### 7.1 语义 base 对齐 + fiber 方差保持（优先、低风险）

把当前 noise shrink（沿 $T$ 压小 $r$）改为 fiber 结构化保持：

- `gated alignment` 只作用于语义 base 方向 $Q$，保留门控、Kish 校正、相对退火；
- 将噪声项改为：
  $$L_{\rm fiber}=\lambda_{\rm cov}\|\hat\Sigma_T-\Sigma_T^{\rm target}\|_F^2
    +\lambda_{\rm nc}\big[\delta^2-\operatorname{tr}\hat\Sigma_T\big]_+^2,$$
  其中 $\hat\Sigma_T$ 为 $T$ 基下 residual 协方差，$\Sigma_T^{\rm target}$ 来自配对视图残差 EMA 或按 OU 公式 $\Sigma_{\rm inj}=\lambda(2-\eta\lambda)\Sigma_{\rm target}$ 校准；
- 目的：避免把不可预测细节压为零或硬压进语义约束，针对性缓解 E020 `own−q` 回退；同时保留 PGSA-NRS 的可预测性门控语义对齐。

### 7.2 内生有效分辨率度量 $G_\theta$ + O'Neill 耦合代理

- 按 §2.2.310 定义 E0 实现有界对角/低秩 Cholesky 的 $G_\theta(z,c)$，迹归一、谱界、条件数上限，非法/失败 fail-closed 退回 $G=I$；
- $G_\theta$ 用来白化语义 base 对齐（G-余弦/投影/门控），按样本/token 计算，不用 batch 统计，保持 B=1/g=4；
- 用可计算代理约束 base-fiber 耦合：
  $$L_{\rm coupling}=\lambda_A\|Q^\top G_\theta T\|_F^2$$
  或 residual 协方差 Q/T 块的非对角能量。明确：这是 O'Neill $3\|A\|^2$ 的可观测代理/诊断，不是严格曲率；它对应步长条件 $\eta(\bar K_M+3\|A\|^2)<\mu$ 中的耦合代价。

### 7.3 共享噪声语义不变性训练

- 同一样本/配对分支抽一次细节噪声 $r_0$ 复用；
- 加 encoder 语义一致性：
  $$L_{\rm inv}=\lambda_{\rm inv}\big\|E(D(z,r_0))-z\big\|^2
    +\lambda_{\rm cos}\big(1-\cos_G(E(D(z,r_0)),E(D(z,0)))\big),$$
  约束细节噪声只改变 fiber 渲染，不泄漏进共同 Z；
- 训练期可用细节后验，推理期仍禁止 decoder 读 encoder 私有旁路。

### 7.4 分辨率条件化对齐范围与门控校准

- 用当前统计在线构造 $G_\theta\approx\Sigma_{\rm sem}^{-1}$ 或 Fisher 型度量；
- 语义对齐信任区域按分辨率/条件自适应，半径由预测分位/Kish $n_{\rm eff}$ 和验证语义误差标定；
- 监控新增指标：fiber 方差/熵（防塌缩）、$C_{QT}$ 耦合代理、$G_\theta$ 谱界/退化率、`own−q`、sd CE、semantic top1。

## 8. Lean 4 定理草稿状态与边界

完整草稿文件：`lean-math/LeanMath/Reasoning/SptDetailResidual.lean`（已在 `lean-math/LeanMath.lean` 注册 import）。

包含四个命名空间：

- `SptDetailResidual`（L-DR-*）：有限样本条件均值 MSE 分解、残差零均值、残差流线性端点、独立加噪 MSE 边界、纤维距离恒等式、base 零距离但环境距离为正；
- `OneillSubmersion`（L-Oneill-*）：抽象 O'Neill A 张量反对称/非负/`3‖A‖²=(3/4)‖V([X,Y])‖²`；三维 Heisenberg 局部模型显式 Koszul 联络/曲率验证 `K_B=K_M+3‖A‖²`（`K_M=-3/4`、`K_B=0`、修正 `3/4`）；
- `SptReverseConvergence`（L-SPT-RN-*）：含 O'Neill 修正收缩率 `<1`、递推几何误差界、`ρ^k→0`、base 收敛到纤维且不经过无噪点、OU 均值/协方差不动点与收敛；
- `SptEncoderEquivalence`（L-ENC-*）：encoder 是 base 噪声不变右逆 `enc(gen b r)=b`，不是完整环境状态全局逆；同噪声起点配对训练不泄漏进 Z。

验证命令：

```bash
cd lean-math
lake build LeanMath.Reasoning.SptDetailResidual
```

已通过；各定理 `#print axioms` 均为标准 `[propext, Classical.choice, Quot.sound]`，无 `sorry`/额外公理。

**明确边界**：

1. Mathlib 当前没有完整仿射联络/测地线/一般黎曼流形 ODE API；本草稿形式化的是有限维/标量局部模型、纤维距离恒等式、显式 Heisenberg 淹没见证和标量收敛核心，不是任意弯曲流形上的完整全局收敛定理。
2. 语义误差递推中 $\eta^2\kappa_B$ 二阶曲率界是局部 Taylor/曲率上界模型假设；OU 细节收敛仅覆盖均值/协方差/Gaussian 情形，不覆盖任意非 Gaussian 多峰细节分布。
3. 本轮未改生产模型/默认配置/训练脚本；PGSA-NRS 优化建议尚未实施、未预注册、未做 CPU/GPU 验证。后续若实施任何方案，仍需按仓库门禁：数学推导（`math/dev.md`）→ Lean 核心命题 → opt-in 实现与 CPU 测试 → 预注册 100 步配对 screen → 多 seed/held-out 复验，不能直接默认化，也不能调参重试已失败配方。
