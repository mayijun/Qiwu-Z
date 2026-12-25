# 全量数学章节索引 · §5–§8、§19 与无 § 编号历史诊断/实验行

> 分片入口：[section-index.md](../section-index.md)。按功能 / 机制检索：[function-index/README.md](../function-index/README.md)。
> 返回 [math.md](../../math.md)。状态“现行 / DEV / 归档”按章节正文归类；“混合”表示父节下同时有不同状态的子节。`math-Lnnn` 是拆分前 `math.md` 第 nnn 行的兼容锚点，保留在本分片对应行。

| 章节 | 主题 | 状态 |
|---|---|---|
| C170（无新 §编号；[报告](../../experiments/2026-12-10_c170-source-protocol/README.md)） | C166 own-only区域/先验替换与完整图other协议不同；零值但有效单token也约0.59 top1… | 只读 |
| C189（current-contract §2.3；[报告](../../experiments/2026-12-10_c189-text-layer-oracle/README.md)） | phrase-only mask 后在 text tower/proj/frontend/head/Z 输出恢复 clean 当前… | 只读 |
| C188（无新 §编号；[报告](../../experiments/2026-12-10_c188-vision-reuse-perf/README.md)） | C66/0.3B/B1/GC0 单次 fwd+bwd；冻结 SigLIP 位置插值缓存6→0次bicubic… | 性能 |
| <a id="sec-19"></a>[§19 C190](../dev.md#sec-19) | 官方test复现C187的query×region交互并核验对立hard negatives… | DEV |
| C187（无新 §编号；[报告](../../experiments/2026-12-10_c187-query-region-g0c/README.md)） | 同图phrase p/q×最大非重叠框A/B的2×2交互；clean phrase-only Q/K/raw cos与train-only… | 只读 |
| C190（[DEV §19](../dev.md#sec-19)；[报告](../../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md)） | 官方test独立复现 \(I_D=I(CE_{\rm shuffle}-CE_{\rm correct})\)… | 只读 |
| C185（无新 §编号；[报告](../../experiments/2026-12-10_c185-region-utility-g0b/README.md)） | 区域CE效用repeat噪声、same/cross-image query依赖；train109图/205… | 只读 |
| C175（无新 §编号；[报告](../../experiments/2026-12-10_c175-query-region-g0-v2/README.md)） | 同图非重叠框候选、精确多正例 chance、Q/K cos/dot、raw cos、面积/图像中心/patch 数；每框单 Z 均值… | 只读 |
| C166（无新 §编号；[报告](../../experiments/2026-12-10_c166-native-student-region-info/README.md)） | C66-LIF 五层 native/proj/frontend/head/Z 区域→phrase 文本Z ridge… | 只读 |
| C167（current-contract §2.3；[报告](../../experiments/2026-12-10_c167-mask-empty-audit/README.md)） | B=1随机文本mask空replaced目标：长度L概率(1−ρ)^L；Flickr 512×20实测5.45%，9–16… | 边界 |
| C165-decoder-reach（附 §2.2.11.9；[报告](../../experiments/2026-12-10_c165-decoder-reach/README.md)） | C163同协议额外训练text_decoder 82.4M参数、lr6e-4，相对L2≈.137；fit own CE… | 阴性 |
| C164（附 §2.2.11.9；[报告](../../experiments/2026-12-10_c164-reader-reach/README.md)） | C163同协议额外联合训练reader 823,360参数、lr2e-4；reader相对L2≈.019，确认更新；fit own… | 阴性 |
| C163（附 §2.2.11.9；[报告](../../experiments/2026-12-10_c163-crossce-reach/README.md)） | 固定8对/20步B1/g4，冻结reader/image/decoder，仅text-head/shared-core；fit… | 阴性 |
| C162（附 §2.2.11.9；[报告](../../experiments/2026-12-10_c162-adam-update/README.md)） | 4个固定B=1样本的PR/CE独立fp32 Adam更新；恢复step100反量化历史与零矩fresh分开，比较更新余弦、投影和负梯度对齐 | 只读 |
| C160（附 §2.2.11.9；[报告](../../experiments/2026-12-10_c160-gradient-conflict/README.md)） | 同8固定B=1样本的PR/recon/cross-CE原始梯度余弦与一维投影；text/shared负余弦多但弱… | 只读 |
| C158（附 §2.2.11.9；[报告](../../experiments/2026-12-10_c158-optimizer-dose-control/README.md)） | C155 的 PR、CE与显式零梯度三臂同初始化/数据/步数对照；PR逐值复现，CE匹配初始梯度比剂量，参数位移量级相近… | 诊断 |
| C156（无新 §；[报告](../../experiments/2026-12-10_c156-phrase-crop-oracle/README.md)） | C154 的 GT patch-subset 无特异收益后，改做原始图像 GT/同尺寸随机/错框 crop，各保留256视觉token… | 只读 |
| C159（无新 §编号；[报告](../../experiments/2026-12-10_c159-grounding-nuisance/README.md)） | H_raw/Z/reader 三层反事实、弱类型属性 AUROC、own-only other/shuffle/donor/zero… | 只读 |
| C153（dev §2.2.14.9；[报告](../../experiments/2026-12-10_c153-gradient-row-space/README.md)） | 谱梯度的矩阵秩与逐行残差空间分离；D8 无历史仿射 Gram 留在 S，D9 历史 C 可离开 S；escape 对角权重同理… | 只读 |
| C152（dev §2.2.11.2；[报告](../../experiments/2026-12-10_c152-uncentered-spectral/README.md)） | 非中心化 \(Q=C/n+\mu\mu^\top\) 的零集与常数路径：raw Q=I 可伴非零均值和 centered 秩1… | 阴性 |
| C150（active §3.7.3；[报告](../../experiments/2026-12-10_c150-copy-profile/README.md)） | torch `associative_scan` 每轮以 cat 替代 clone+原地切片；保留仿射复合/深度/N≤1 clone… | 性能 |
| C149（dev §2.2.11.2 生产 clamp 更正；[报告](../../experiments/2026-12-10_c149-clamped-spectral-zero-sets/README.md)） | clamp-logdet 精确零集 \(\prod\max(\lambda_i,\epsilon)=1\)、原 det=0… | 契约 |
| C148（无新 §编号；[报告](../../experiments/2026-12-10_c148-w1-packing-audit/README.md)） | 数据/位置/self/cross attention/SSM/pooled/paired/W-G/FIFO/region/flow 的逐… | 边界 |
| C147（无新 §编号；[报告](../../experiments/2026-12-10_c147-step-profile/README.md)） | GC=0单B=1 microbatch前反向、diagnostics开关、CUDA event与profiler、M̄快照恢复及峰值显存口径 | 性能 |
| C144（无新 §编号；[报告](../../experiments/2026-12-10_c144-reader-qk-vout/README.md)） | 固定16对仅训练reader Q/K(含Q adapter)或V/out… | 诊断 |
| C143（无新 §编号；[报告](../../experiments/2026-12-10_c143-attention-position/README.md)） | 仅CE目标位置的attention输出均值/物理顺序循环移位… | 只读 |
| C142（无新 §编号；[报告](../../experiments/2026-12-10_c142-attention-conditions/README.md)） | reader逐head有效query/source熵、caption内位置差异、跨caption同源/跨源图相似、同V均匀基线与own/n… | 只读 |
| C141（无新 §编号；[报告](../../experiments/2026-12-10_c141-reader-source-identity/README.md)） | reader `_attend` pooled 消息的双向 source/query/residual 能量、跨 query LOO… | 只读 |
| C140（无新 §编号；[报告](../../experiments/2026-12-10_c140-spatial-permutation/README.md)） | 仅 own 图16×16 RGB patch 置换、非对角 CE 不变量、bf16/decoder-fp32 配对 rank/CE | 只读 |
| C165（§4.1.9；[报告](../../experiments/2026-12-10_c165-image-flow-validation/README.md)） | 图像 flow 256图 adapter-only 100步 B1/g4；固定 t 两窗评价、噪声/own-other/Euler… | 阴性 |
| <a id="math-L5498"></a><a id="sec-5"></a>[§5](../dev.md#sec-5) | 阶段四 · 自反馈修正：闭环校正 | DEV |
| <a id="math-L5526"></a><a id="sec-6"></a>[§6](../dev.md#sec-6) | 落到本模型的可检验推论与实验 | DEV |
| <a id="math-L5539"></a><a id="sec-7"></a>[§7](../active.md#sec-7) | 参考文献 | 现行 |
| <a id="math-L5559"></a><a id="sec-8"></a>[§8](../archive.md#sec-8) | 附录 · 跨模态 ρ 融合：从「模态内私有丢/留」到「跨模态联合选材」（可行性分析，规划级） | 归档 |
| <a id="math-L5565"></a><a id="sec-8.1"></a>[§8.1](../archive.md#sec-8.1) | 问题重述与 §2.6 的既有结论 | 归档 |
| <a id="math-L5582"></a><a id="sec-8.2"></a>[§8.2](../archive.md#sec-8.2) | 信息论根基：共同原因 $W$ 与条件独立 | 归档 |
| <a id="math-L5594"></a><a id="sec-8.3"></a>[§8.3](../archive.md#sec-8.3) | 冗余 vs 互补：PID 分解与「机器人先验」 | 归档 |
| <a id="math-L5612"></a><a id="sec-8.4"></a>[§8.4](../archive.md#sec-8.4) | 跨模态 $\rho$ 的单调占优（可行性定理） | 归档 |
| <a id="math-L5637"></a><a id="sec-8.5"></a>[§8.5](../archive.md#sec-8.5) | 关键难点 1：决策可跨模态，存储/前端不可简单合并 | 归档 |
| <a id="math-L5652"></a><a id="sec-8.6"></a>[§8.6](../archive.md#sec-8.6) | 关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式 | 归档 |
| <a id="math-L5670"></a><a id="sec-8.7"></a>[§8.7](../archive.md#sec-8.7) | 规模缩减到底省在哪 | 归档 |
| <a id="math-L5682"></a><a id="sec-8.8"></a>[§8.8](../archive.md#sec-8.8) | 前提核对（对照 math.md 既有契约） | 归档 |
| <a id="math-L5691"></a><a id="sec-8.9"></a>[§8.9](../archive.md#sec-8.9) | 结论与落地判据 | 归档 |
