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
7. 结合 PGSA-NRS 的优化方案；
8. 在该黎曼淹没/纤维分离理论下如何提高 source usage（§9：几何信噪比判据、四条可检验杠杆、诊断顺序、与 encoder 流形半可逆性的结合及边界）。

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
lake build LeanMath.Reasoning.SourceSemiInverse
lake build LeanMath.Reasoning.FiberSelfCalibration
```

已通过；各定理 `#print axioms` 均为标准 `[propext, Classical.choice, Quot.sound]`，无 `sorry`/额外公理。补充文件 `lean-math/LeanMath/Reasoning/SourceSemiInverse.lean`（L-SI-1..16）覆盖 §9 的半可逆/源 usage 度量推导（严格右逆等距、误差夹逼、不可制造源差、可检测阈值、fiber 不泄漏、近似 fiber 变化界、垂直注入保持纤维距离、SNR 阈值，以及 §9.5 的充分/不可检测界、SNR margin 等价、SNR 形式充分/必要条件、零误差极限等距与期望版夹逼）；`lean-math/LeanMath/Reasoning/FiberSelfCalibration.lean`（L-SC-1..7）覆盖 §9.6 的 fiber 自标定不自指/不塌缩逃逸核心；信息等式 $I(S;Y)=I(S;Z)$ 属测度论/条件独立链式法则边界，未形式化。

**明确边界**：

1. Mathlib 当前没有完整仿射联络/测地线/一般黎曼流形 ODE API；本草稿形式化的是有限维/标量局部模型、纤维距离恒等式、显式 Heisenberg 淹没见证和标量收敛核心，不是任意弯曲流形上的完整全局收敛定理。
2. 语义误差递推中 $\eta^2\kappa_B$ 二阶曲率界是局部 Taylor/曲率上界模型假设；OU 细节收敛仅覆盖均值/协方差/Gaussian 情形，不覆盖任意非 Gaussian 多峰细节分布。
3. 本轮未改生产模型/默认配置/训练脚本；PGSA-NRS 优化建议尚未实施、未预注册、未做 CPU/GPU 验证。后续若实施任何方案，仍需按仓库门禁：数学推导（`math/dev.md`）→ Lean 核心命题 → opt-in 实现与 CPU 测试 → 预注册 100 步配对 screen → 多 seed/held-out 复验，不能直接默认化，也不能调参重试已失败配方。

## 9. 在该理论下如何提高 source usage（DEV 推导草稿，2026-12-29）

状态：DEV 推导；不改默认、未预注册、未新增实现或测试；引用的读数均来自已归档实验（E008/E027/E048–E054/P011/A809/A814 等）。目标：把“如何提高 source usage”写成黎曼淹没/base–fiber 分解下的可检验条件，而不是继续试损失权重。

### 9.1 source usage 的几何表达

记源（source）$s$、查询（query）$q$、目标语义位 $e$。评测侧既有口径（`source-faithfulness/v2`、P011、T2T 主门）：own/donor/zero/query_only 反事实，$\Delta_{\rm spec}=\mathrm{CE}_{\rm donor}-\mathrm{CE}_{\rm own}$、$\Delta_{\rm prior}=\mathrm{CE}_{\rm zero}-\mathrm{CE}_{\rm own}$；T2T 用 specificity（donor−own）与 usage（no-prefix−own）。按本理论的分解，源内容属于**语义 base**（可预测/半可预测的源语义），细节属于 **fiber**。于是对每个目标位：

- 令 $b(s)=\pi(Z_s)$ 为源编码后的 base 投影，$z^*_e(s)$ 为源决定的语义目标；把反事实源 $s'$ 的 base 位移记为
  $$D_s:=d_B\big(z^*_e(s),z^*_e(s')\big)\quad(\text{局部可用 }\|\log_{z^*}b(s')\|_{h}).$$
- 解码器输出差异只能经 base 通路传播：$\|J_D\operatorname{log}_{z^*}b(s')\|_y$，而细节噪声锥尺度为 $\sigma_{\rm det}\sim\|J_D r\|$（与 §4.3 误差底、§6 风险最优半径同构的“不可分辨底”）。因此
  $$\Delta_{\rm spec}>0\ \text{的必要条件：}\quad
    D_s\gtrsim\max\!\big(\epsilon_{\rm sem},\ \sigma_{\rm det}\big)
    \quad\Longleftrightarrow\quad
    \mathrm{SNR}_s:=\frac{D_s}{\sqrt{\epsilon_{\rm sem}^2+\sigma_{\rm det}^2}}\gtrsim 1 .$$
  即：**source usage 是一个几何信噪比问题，不是损失加权问题**。当 $D_s$ 低于底噪（很多位本身 $p_{\rm cross}=0$，属于 fiber 细节），任何 CE/margin 重加权都只是在给不可分辨量加权，不能制造源使用。近似半可逆下更精确的加性阈值与充分/必要界见 §9.5。

现有读数与这个判据一致：E008 s6500 detail497 `source_decidable` 仅 497/9984≈4.98%，own top1 .012 而 qc top1 .810；A809 显示 25.03% 训练行全位 $p_{\rm cross}=0$（vehicle 桶 44.4%）、仅 17.84% 行含 $p_{\rm cross}\ge0.15$ 共享位——绝大多数位 $D_s\approx0$；P011 T2I donor−own 仅 ~.0016–.0017（文本源使用弱）；反过来 T2T rewrite（E048/E050/E054）是真实变换任务，specificity +.39–.43、usage +.51–.88，说明只有任务让 $D_s$ 超过底噪时源特异性才出现。

### 9.2 四条可检验杠杆（按“先诊断供给/读取，再选一门”）

1. **任务/数据：制造超过底噪的 base 位移 $D_s$**。由 §2.2.313 L-A/L-B，恒等/读出任务 $Z_t^*=Z_s$ 最优步 $u^*=0$，混合比例 $\rho$ 下 $u^*=\rho d$：没有变换任务就必然恒等。caption-only 的 SPT 贴近下界（A814：`step_head` 饱和 `step_min=.01`，`disp_rmse≈.0022`）正是几何上 $D_s$ 太小的症状。可做：提高 $p_{\rm cross}$ 高位的任务/配比（T2T rewrite 已验证）、对 $p_{\rm cross}=0$ 行降到 fiber 侧不强行拉 base、按条件/分辨率维护任务混合；不重开 CE/margin 族（`closed-directions`：source-swap margin、source-necessary CE、直连源 token、token 级源损失、C562/C583 均未建立样本特异内容），也不重试 PSO-Loss v1（E027 `screen_fail_stop_record`，A1a−A0 CM-P P1 −0.1448）。
2. **base 供给：编码器的 $b(s)$ 必须保留源方向、不可塌缩**。若跨模态对齐靠把 $b(s)$ 拉向与源无关的公共常数/query 常模来达成，则 $D_s\to0$（common mode）；对齐目标 $z^*_e(s)$ 在 $p_{\rm cross}$ 高的位必须是**依赖源的**，否则对齐成功与源无关。诊断：冻结 ckpt 在 $S_{\rm shared}$ 上测 $D_s$ 的分布、base 源方向方差/可分性、$G_\theta$ 白化后是否把源方向压掉；反塌缩约束要落在 base 的源方向而不只是总体方差。
3. **decoder 读取：语义只能从 base 读，不能被 fiber/先验替代**。把纤维细节随机化（OU 注入、共享 $r_0$，§7.3 已实现图像+文本往返的 `shared_noise_semantic_invariance_loss`；离散文本的纤维对应 logits 的 Gumbel/温度扰动并用分布级 KL 约束）：细节先验不可依赖后，decoder 只能用 base 稳定语义。进一步可在**同一细节噪声 $r_0$** 下配对 own/donor 源做反事实（common random numbers），把源差异与细节差异分开；训练期配对反事实属于新提案，必须先预注册（反事实目前只在评测侧）。若测到 $D_s$ 大而 $\|J_D\delta b\|$ 小，则问题在 decoder 源通路（cross-attn/reader），不是继续给 CE 加权。
4. **度量与耦合：压低 $A$、控制噪声锥 $\sigma_{\rm det}$**。`pgsa_nrs_coupling_proxy`（$Q^\top G T$ 交叉能量）是 O'Neill $3\|A\|^2$ 的可观测代理；$A$ 大意味着 base–fiber 混叠，decoder 可以拿细节先验“冒充”源语义，测得 source usage 低。同时 $\delta$（fiber floor）不能设大：$\sigma_{\rm det}$ 抬高会把 $D_s$ 掩进噪声锥（$\mathrm{SNR}_s$ 降），$\epsilon_{\rm sem}$ 也不能设大到把 $D_s$ 当容差内噪声抹掉——这正是上一轮 §4.3/§6 两个阈值在 source usage 上的耦合约束：$\epsilon_{\rm sem}<D_s$ 且 $\sigma_{\rm det}\lesssim\|J_D\delta b\|$。

### 9.3 只读诊断顺序（先分供给/读取，再用新预注册选臂）

1. 冻结 ckpt，在 $S_{\rm shared}$（$p_{\rm cross}\ge\tau_{\rm hi,shared}$）上量 $d_B(b_{\rm own},b_{\rm donor})$ 的分布，与 $\epsilon_{\rm sem}$、$\|r\|$ 比较，得 $\mathrm{SNR}_s$；同时对照 own vs zero / query_only。
2. 量 decoder 路径敏感度 $\|J_D\delta b\|/\sigma_{\rm det}$（或只读有限差分/局部 Jacobian 估计）。
3. 量 `pgsa_nrs_coupling_proxy`、`pgsa_nrs_noise_share`/fiber share、base 源方向方差、$G_\theta$ 谱界。
4. 判读：$\mathrm{SNR}_s$ 低 → 供给/数据侧（杠杆 1、2）；$\mathrm{SNR}_s$ 高但 $\Delta_{\rm spec}$ 低 → 读取侧（杠杆 3、4）；两者都高但 own/donor 端点或语义指标不涨 → 看 guard 交互（grounded/CM-P/CM-NP 等已有退化面）。
5. 用 $T=E\circ D$ 做同噪声 $r_0$ 的 own/donor 配对，计算 $\Delta T_s$ 与 $\mathrm{SNR}^T_s$，按 §9.4 区分 encoder 端不可读与 decoder 端不写回。

### 9.4 与 encoder 流形半可逆性的结合

§5 已说明 encoder 只在 base 商空间上是半可逆的噪声不变右逆：$E(D(b,r))\approx b$（多对一、fiber 不可恢复；Lean `SptEncoderEquivalence` 的 L-ENC-*），即 $E$ 把 fiber 投影掉是**正确的 base 投影**而不是缺陷。由此得到一个可观测的语义读出：

$$T:=E\circ D:\quad (b,r)\longmapsto \hat b,\qquad T(b,r_0)\approx b\ \ (\text{误差 }\epsilon_{\rm inv}).$$

把 §9.1 的 source usage 判据从“编码器内部 base 差 $D_s$”推进到“输出端可被 encoder 读出的 base 差”：

- **细节不变性**：同一 base 下 $d_B\big(T(b,r_0),T(b,0)\big)\le\epsilon_{\rm inv}$ —— fiber 细节不泄进 base，正是 §7.3 的 `shared_noise_semantic_invariance_loss`（$E(D(z,r_0))\approx z$ 且 target stop-grad）；
- **源跟随性**：在 $p_{\rm cross}$ 高（$S_{\rm shared}$）位，$T$ 应贴近源决定的语义目标、且 own 与 donor 在 $T$ 下可分辨：
  $$d_B\big(T(b(s),r_0),z^*_e(s)\big)\le\epsilon_{\rm sem},\qquad
    \Delta T_s:=d_B\big(T(b(s),r_0),T(b(s'),r_0)\big)\gtrsim\max\!\big(\epsilon_{\rm inv},\epsilon_{\rm sem}\big).$$
  两条合起来就是：**$T$ 在 base 上是“源决定、细节不变”的投影**。可用 $T$ 直接定义可观测的源信噪比
  $$\mathrm{SNR}^T_s=\frac{\Delta T_s}{\sqrt{\epsilon_{\rm inv}^2+\epsilon_{\rm sem}^2}}$$
  —— 只需 encoder+decoder 前向（不需真值 $J_D$），可直接落到只读探针和训练诊断；若 $\Delta T_s$ 被 $\epsilon_{\rm inv}$ 淹没，source usage 在评测上只能表现为噪声。

**两种失败归因（可用 $T$ 只读分辨）**：
1. **encoder 端不可读**：真实/生成输出上 $d_B(E(y_s),E(y_{s'}))\approx 0$（encoder 源方向塌缩，或数据本身 $D_s\approx0$）→ §9.2 杠杆 1/2；
2. **decoder 端不写回**：$E(y)$ 能区分源，但 $D(b(s),r_0)$ 的 $T$ 对源不变（decoder 用 prior/fiber 代替 base）→ 杠杆 3/4。

**边界与陷阱**：
- $E$ 对 fiber 的丢弃使 round-trip **只能约束 base 语义**，不能验证/训练细节（细节留在 decoder/OE 侧，不进 $Z$）；也只在 base 商空间谈逆，完整生成过程 $E$ 不是全局逆（§5）。
- $E,D$ 联合训练存在**共塌缩**：两者都忽略源方向时 round-trip 仍可能局部低 loss。必须 stop-grad target（当前 `pgsa_nrs_invariance_stopgrad_target=True` 是必要非充分）+ 冻结或慢 EMA 的 encoder 参照 + 源位移门槛（$p_{\rm cross}$ 高、$D_s$ 超底噪），并持续诊断 base 源方向方差。
- 共享噪声 $r_0$ 配对（common random numbers）合法的前提正是 $E$ 是噪声不变右逆：$T$ 的差只由 base 差贡献；encoder 输出 $E(y)$ 不能依赖 $r_0$（否则噪声进 $Z$）。
- §9.4 的度量/可检测性推论已形式化并验证：`lean-math/LeanMath/Reasoning/SourceSemiInverse.lean`（已注册 import）的 `SourceSemiInverse` L-SI-1..9 覆盖严格右逆等距、误差夹逼（任意度量空间/弯曲 base 适用）、`2ε<D_s` 可检测阈值、理想 fiber 不泄漏、近似 fiber 变化界、垂直注入保持到纤维距离、SNR 阈值等价；`lake build LeanMath.Reasoning.SourceSemiInverse` 通过，`#print axioms` 仅标准三公理、无 `sorry`/`axiom`。**信息等式 $I(S;Y)=I(S;Z)$ 属有限/测度论条件独立与互信息链式法则，未在本次 Lean 形式化（边界）**。

### 9.5 L-SI-2 / L-SI-8 推导展开：为什么近似半可逆给出源使用 SNR 阈值

设定底空间 $(\mathcal B,d_B)$ 为度量空间（黎曼测地距离是度量，弯曲 base 适用），$T:=E\circ D$，近似半可逆假设
$$\forall b,r,\qquad d_B\big(T(b,r),b\big)\le\varepsilon_{\rm inv}. \tag{H}$$
own/donor base 为 $b_s,b_{s'}$，源位移 $D_s:=d_B(b_s,b_{s'})$，同一 fiber 噪声 $r$ 下输出可读出的语义源差 $M:=d_B\big(T(b_s,r),T(b_{s'},r)\big)$。

1. **L-SI-2（仅用三角不等式的加性夹逼）**：
   - 下界：链 $b_s\to T(b_s,r)\to T(b_{s'},r)\to b_{s'}$ 给出
     $$D_s\le \underbrace{d_B(b_s,T(b_s,r))}_{\le\varepsilon_{\rm inv}}+M+\underbrace{d_B(T(b_{s'},r),b_{s'})}_{\le\varepsilon_{\rm inv}}
       \;\Rightarrow\; M\ge D_s-2\varepsilon_{\rm inv}.$$
   - 上界：链 $T(b_s,r)\to b_s\to b_{s'}\to T(b_{s'},r)$ 给出
     $$M\le d_B(T(b_s,r),b_s)+D_s+d_B(b_{s'},T(b_{s'},r))\le D_s+2\varepsilon_{\rm inv}.$$
   合并即
   $$D_s-2\varepsilon_{\rm inv}\;\le\;M\;\le\;D_s+2\varepsilon_{\rm inv}. \tag{1}$$
   要点：只用量度公理（弯曲 base 同样成立）；误差是加性 $2\varepsilon_{\rm inv}$ 而非乘性；若 (H) 仅期望/\(L^2\) 成立，Jensen/期望三角不等式给期望版（已由 L-SI-16 在概率测度/可积假设下形式化）；Lean 中由 `dist_triangle` 两串 + `linarith` 完成。

2. **L-SI-8（纯标量代数）**：对门限 $s:=\sqrt{\epsilon_{\rm sem}^2+\sigma_{\rm det}^2}>0$，
   $$s<D_s\iff 1<\mathrm{SNR}_s:=\frac{D_s}{s}. \tag{2}$$
   Lean 证明用 `lt_div_iff₀ (Real.sqrt_pos.mpr hden)` 把 `1 < D_s/s` 化为 `1*s < D_s`，再 `simp`。

3. **合成源使用阈值**：输出端可检测要求读出语义源差 $M$ 超过底噪 $s$；$s$ 中 $\epsilon_{\rm sem}$ 为语义容差底，$\sigma_{\rm det}$ 为 decoder 细节噪声锥（理想半可逆下 fiber 不泄漏，L-SI-5；近似下由 L-SI-9 界住为 $2\varepsilon_{\rm inv}$ 量级）。由 (1)：
   - **充分**：$M>s$ 当 $D_s>s+2\varepsilon_{\rm inv}$，即
     $$\frac{D_s-2\varepsilon_{\rm inv}}{s}>1
       \iff
       \mathrm{SNR}_s>1+\frac{2\varepsilon_{\rm inv}}{s}. \tag{3}$$
   - **不可检测**：若 $D_s\le s-2\varepsilon_{\rm inv}$，则 $M\le s$，decoder 无法制造可检测源差（L-SI-3/4 的阈值形式）。
   - **无噪声极限**：$\varepsilon_{\rm inv}\to0$ 时 (3) 与不可检测界退化为 $D_s>s$，由 (2) 即 $\mathrm{SNR}_s>1$。
   - **中间带** $s-2\varepsilon_{\rm inv}<D_s<s+2\varepsilon_{\rm inv}$：仅靠夹逼不能判定，需实测 $M$ 或收紧 $\varepsilon_{\rm inv}$。

   直观：近似半可逆把 base 源位移 $D_s$ 以**加性误差预算 $2\varepsilon_{\rm inv}$** 传到输出可读出的语义差 $M$；可检测性于是成为与底噪 $s$ 的信噪比比较，$\varepsilon_{\rm inv}$ 只把阈值移动 margin $2\varepsilon_{\rm inv}/s$。若数据上 $D_s$ 本身低于底噪（大量 $p_{\rm cross}=0$ 位），任何 CE/margin 重加权都不能产出可检测 source usage。这是 base 度量层面的必要条件，不是 CE/$\Delta_{\rm spec}$ 增益的充分条件；到端点的提升仍需实测与预注册。

4. **Lean 形式化状态**：§9.5 的核心推导已以 `lean-math/LeanMath/Reasoning/SourceSemiInverse.lean` 的 `Threshold` 段实现并验证——`threshold`/`sourceSNR` 定义，L-SI-10（充分可检测 `s+2ε<D_s ⇒ M>s`）、L-SI-11（不可检测 `D_s≤s−2ε ⇒ M≤s`）、L-SI-12（`D_s>s+2ε ↔ 1+2ε/s<D_s/s`）、L-SI-13/14（SNR 形式充分/必要条件 `1+2ε/s<SNR_s ⇒ M>s` 与 `M>s ⇒ 1−2ε/s<SNR_s`）、L-SI-15（零误差极限 `ε=0 ⇒ M=D_s`），连同 `L_SI_2_squeeze` 与 `L_SI_8_snr_threshold`；期望版由 `Expected` 段 L-SI-16 形式化（概率测度下两分支逐点误差可积且积分均值 ≤ ε 时，期望语义源差同型夹逼；`L²` 界经 Jensen 得 `L¹` 后套用，未单独形式化）。`lake build LeanMath.Reasoning.SourceSemiInverse` 与 `SptDetailResidual` 均通过，`#print axioms` 仅标准三公理、无 `sorry`/`axiom`。

### 9.6 自标定 running quantile/EMA buffer 的不自指条件（Lean L-SC-*）

仓库已有一半自反馈：`gate` 用 `g_ema`（$R^2_{\rm adj}$ EMA）自定门槛、`noise_share_ema`、`PGSAEndogenousMetric` 的 $G_\theta$、以及 `pgsa_relative_anneal`。缺的是把 `fiber_target_share/floor_share` 从常数换成 running quantile/EMA buffer；该自标定必须满足“估计器不自指/不塌缩逃逸”，其标量核心已形式化于 `lean-math/LeanMath/Reasoning/FiberSelfCalibration.lean`（L-SC-1..7）：

1. **自指版本必然退化**：若 target=floor=share，则匹配项与非塌缩项恒为 0（L-SC-1）；若 floor$=\alpha\cdot\mathrm{share}$ 且 $0\le\alpha\le1$，则非塌缩项 $\max(0,\alpha s-s)$ 恒为 0，约束完全失效（L-SC-2/2b）；若 target$=\alpha\cdot\mathrm{share}$ 且 $\alpha<1$，则 $s>0$ 时匹配误差 $(1-\alpha)s$ 严格为正，唯一零损失点是 $s=0$（塌缩吸引子，L-SC-2c）。
2. **正锚定排除塌缩**：锚定 target $t>0$（或 floor $f>0$）时，塌缩点 $s=0$ 的匹配损失/非塌缩罚项严格为正（L-SC-3/4）；固定 floor $f>0$ 且 $s_1<s_2\le f$ 时，非塌缩罚项严格递减，最小化把 share 推向 $f$ 而非 0（L-SC-5）。
3. **stop-grad 参考锚定**：参考观测序列 $x_k\ge c>0$、buffer 初值 $\ge c$、$0\le\alpha\le1$ 时，EMA 递推 $b_{k+1}=(1-\alpha)b_k+\alpha x_k$ 保持 $b_k\ge c>0$（L-SC-6）；参考样本加权凸组合也保持同一下界（L-SC-7）。因此 target/floor 由独立/冻结参考统计给出时，不会被当前塌缩 share 拉低。stop-grad 语义在 Lean 中建模为“参考序列 $x_k$ 与当前优化变量 $s$ 独立”。

**边界**：本形式化是标量优化/统计不变量核心，不涉及自动微分 stop-grad 实现、running quantile 的流式状态存取或 GPU 路径；若把 `noise_share_ema` 等替换为 quantile buffer，仍需按门禁在 `math/dev.md`/实现处补齐流式估计器与 CPU 测试、并预注册 100 步配对 screen，不能直接默认化。

### 9.7 边界

- 本节不声称上述任何一条已提高 source usage；T2T 强 usage 伴随 guards 退化（E048–E054），不能默认化；几何对齐/纤维分离只是必要条件不是充分条件（同 §2.2.313.3）。
- $\mathrm{SNR}_s$、$J_D$、$d_B$ 均为局部/切空间近似（曲率修正见 §4.2 与上述曲率讨论），实际测量需固定度量与分辨率/条件，不得跨条件复用同一常数。
- 任何新机制（配对反事实训练、源方向反塌缩、fiber 随机化加强、round-trip 源跟随项等）仍需门禁：`math/dev.md` 推导 → Lean 核心命题 → opt-in 实现 + CPU 测试 → 预注册 100 步配对 screen → 多 seed/held-out；不改默认、不重试已关闭族。
