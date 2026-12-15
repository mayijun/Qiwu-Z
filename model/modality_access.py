"""模态接入 / 退役的接入协议（DEV §2.2.141、§2.2.124.2；纯规划，不改注册表）。

注册表（`modality_registry`）只存状态；本模块回答"能不能接、接上以后帧秩与
认证状态怎么变、退役会断掉谁"：

- **接入**：新模态必须至少有一条数据支持边（paired/sync/teacher/dynamics）；
  `dynamics` 边必须带冻结 `F` 的版本；没有支持只能显式标 `uncalibrated`。
  新节点可以桥接两个原本断开的分量（两条边分别有支持时），此时帧秩按合并后
  的节点数计。
- **桥接需要帧证书**：两个原本断开的分量之间相对帧不可观测（§2.2.141），
  用 paired/sync/teacher 边把它们粘起来是**断言**而非观测，必须出示
  `FrameCertificate`（§2.2.124.2 的认证结果，绑定票数/`f_max`/ρ/α/锚/版本）。
  唯一例外是**全 dynamics 桥**：所有桥接边都是同一冻结 `F` 版本，相对帧由
  `F` 直接钉住，不需要投票认证。已有证书但被拒绝时一律 fail-closed。
- **共享权重域（v81）**：生产主干按模态分别调用、只共享权重，所以接入/退役
  的真实风险是**重定帧**：更新共享主干会让所有旧模态落到新基上（几何不变、
  旧 decoder / 读出全部失效）。默认 `shared_trunk_update=False`（冻结主干，
  新模态用适配器对齐）；要求更新主干时必须出示旧模态探针并列出
  `requires_recertification`，否则 `trunk_update_without_probes` fail-closed。
- **语义新模态走对应型证据（v101/v103）**：真实跨模态关系"有对应、没有正交帧"
  （teacher pool 的 i2t top1 .839，而四个读出跨半帧差 1.33–1.41≈√2），v102 的
  尺度下界又说明正交帧判据在语义模态上恒拒。因此与现有模态没有共同物理帧的
  模态用 `plan_semantic_attach`：证据是配对检索相对**置换零**的超出量，且要求
  同一分量（不桥接）、不更新共享主干、新模态读出私有（`private_until_frame`）。
- **提升（v106）**：语义节点攒够帧证据后用 `plan_promote` 升到共享读出；比接入
  更严——证书必须 `accepted`+`has_evidence`+覆盖该节点（裸票不行）、帧身份一致、
  对应仍在、并有显式重拟合预算（v81：换帧后旧读出 .0495→1.3511，100 行重拟合
  才回 .0523）。通过后该节点的私有读出进 `stale_readouts`。
- **退役**：删除节点会删掉它的所有边；若它曾是某分量的唯一通路，退役后
  拆出的单节点分量失去参考，必须重新认证（`requires_recertification`）；
  锚包含该节点的证书同时失效（`stale_certificates`）。共享 SSM 的状态里还有
  该模态的历史贡献，退役必须**清段或扣影子**（`requires_state_clear` /
  `state_clear_policy`，§2.2.124 / v46）：只停写会留 $\bar A^t$ 残差，
  读出端掩码不是隔离。
- **热备接管**：`plan_switch` 把"换参考集"变成可审计操作——备用证书必须
  有效、锚覆盖备用节点、带**同一帧身份**（`frame_version`），两端在同一
  连通分量，且 `SwitchGate.decide()` 已放行；通过后旧证书被列
  `superseded_certificates` 而不得再当有效证据。
- **降级接管**：`plan_degraded_switch` 处理"证书已过期、但重校准买不起"
  的稳态（v59：$N^*\gg$ 生命周期帧数 ⇒ 池只减不增）。判据不是证书有效期，
  而是漂移后验的风险上界：给定漂移率 $\sigma_d$、年龄 $\tau$ 与击穿主参考
  的漂移量 $\theta$，尾质量 $\exp(-\theta^2/(2\sigma_d^2\tau))\le\alpha$
  才放行（v60；Lean `DegradedTakeover.tau_star_iff`）。计划显式标
  `degraded=True` 并记录 $(\theta,\sigma_d,\tau,\alpha)$ 与算出的风险，
  不得被当成有效证书证据。

所有计划都只做预演（用注册表快照），不写回；调用方确认后再执行
`add_modality`/`add_edge`/`retire`，并自行完成读出重拟合。本模块默认不被训练入口调用。
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .frame_estimator import FrameEstimate, required_rows
from .modality_registry import SUPPORT_KINDS, FrameCertificate, ModalityRegistry
from .reference_monitor import SwitchDecision


@dataclass(frozen=True)
class SupportOffer:
    anchor: str
    support: str
    evidence_version: str = ""


@dataclass(frozen=True)
class AdapterEvidence:
    """新模态适配器的帧证据（v83）：由 G2 `estimate_relative_frame` 出具。

    适配器把新模态的特征对齐到冻结主干；它是不是"够准"不能由训练损失自证，
    必须用留出配对跑帧估计，`frame.ok`（满秩 + 病态方向 ≤1 + 残差 ≤ tol）
    才是放行依据（v65/v70/v71）。`frame_version` 绑定这一版适配器。

    **适用域（v100/v101）**：该证据只证明"适配器把信号搬进了现有帧"，不证明两个
    语义模态之间存在帧。真实图文配对在 frontend/precore/final/teacher-pool 四个
    读出上跨半帧差都是 1.33–1.41≈√2（两半估出的帧互相正交），而 teacher pool 的
    配对检索 i2t top1 有 .84 ⇒ **有对应、没有正交帧**。因此语义新模态的接入必须
    另配对应型证据（配对检索提升 / 任务收益 / 真值配对协议），不要为让 `frame.ok`
    通过去放宽 `residual_tol`。
    """
    frame: FrameEstimate
    frame_version: str = ""
    rows: int = 0
    preprocessing: str = ""      # "zca" 等；v86：非正交预算必须显式声明
    registry_epoch: str = ""     # v109：绑定签发表世代（空=未绑定）


@dataclass(frozen=True)
class LinearAdapterEvidence:
    """自由线性适配器的证据（v87/v94）：留出残差 + 参数预算。

    v87 的 toy：`free` 类（无约束线性，$d^2$ 参数）在 $n=d^2$ 才到误差地板，
    $n=16$（$d$=8）时过拟合；它比正交类能吸收缩放/剪切，但参数更多。因此这条
    路由不能借用 `FrameEstimate.ok`（那是正交帧的判据），必须给**留出残差**与
    **样本量**两项：`rows >= dim**2`（设计阈值，来自 v87，不是定理）且
    `heldout_residual <= tol`。
    """
    heldout_residual: float
    rows: int
    dim: int
    frame_version: str = ""
    preprocessing: str = ""
    calibrated: bool = True
    registry_epoch: str = ""     # v109：绑定签发表世代（空=未绑定）


@dataclass(frozen=True)
class AttachPlan:
    allowed: bool
    reason: str
    node_id: str
    calibration: str
    components_before: Tuple[Tuple[str, ...], ...]
    frame_rank_before: int
    frame_rank_after: int
    merges: bool
    reference: Tuple[str, ...]
    certificate_version: str = ""
    requires_state_init: bool = False
    state_init_policy: str = ""       # "zero"（非零初值需另行举证）
    shared_trunk_update: bool = False
    requires_recertification: Tuple[str, ...] = ()
    recertification_evidence: str = ""   # "probes"（旧模态探针已保留）
    adapter_rows: int = 0                # 适配器帧估计用到的留出配对数（v83）
    adapter_min_rows: int = 0            # 按 v68 标度反解的最少配对数（v84）
    adapter_preprocessing: str = ""      # 适配器声明的前处理（v88）
    adapter_class: str = ""              # "orth" | "free"（v94）
    linear_adapter_rows: int = 0         # 自由线性适配器的配对数（v94）
    linear_adapter_min_rows: int = 0     # 自由线性适配器的最少配对数 = dim²（v94）
    correspondence_top1: float = 0.0     # 配对检索 top1（v103）
    correspondence_null_q95: float = 0.0  # 置换零的 95% 分位（v103）
    correspondence_pairs: int = 0        # 参与检索的配对数（v103）
    frame_gap: float = 0.0               # 同批配对的跨半帧差（v103）
    readout_policy: str = ""             # "private_until_frame"（无帧时新模态自留读出）
    correspondence_alpha: float = 0.0    # 分位水平（v105）
    correspondence_candidates: int = 1   # 已折算的候选数（v105）
    node_spec: Tuple[str, str, str, str] = ("", "0", "1", "sensor")
    # v117：`(name, instance, version, kind)`——计划必须**可重放**，否则它只是
    # 一段注释而不是审计记录。空 name = 旧计划（无法重放，序列预演会报 unsupported）。
    supports: Tuple[Tuple[str, str, str], ...] = ()
    # v117：`(anchor, support, evidence_version)`，逐条对应要写的边


@dataclass(frozen=True)
class CorrespondenceEvidence:
    """语义新模态的对应型证据（v101/v103）：配对检索的置换零检验。

    v101 说明真实跨模态关系**有对应、没有正交帧**：teacher pool 的 i2t top1 有
    .839，而四个读出（frontend/precore/final/teacher-pool）的跨半帧差都 1.33–1.41
    ≈√2；v102 又给出正交帧残差的尺度下界 $|s-1|/s$，说明 `FrameEstimate.ok`
    在语义模态上恒拒（不是数据太脏，而是模型类不对）。

    因此语义模态的接入证据只能是**对应型**：把文本行随机置换得到零分布，观测
    top1 必须显著高于它（v103 实测零均值 .0009、95% 分位 .0020–.0029；teacher
    pool .839）。`frame_gap` 是同批配对的跨半帧差，必须 `> frame_gap_tol`
    （默认 .2）：若帧路线也能过，必须走帧证书（更强），不得把帧关系误标成
    "只有语义对应"。

    多候选同时筛选（v105）：`alpha` 记录 `null_q95` 的**分位水平**，`candidates`
    记录它已折算的候选数。`correspondence_evidence(..., candidates=K)` 用
    Šidák 水平 $1-(1-\alpha)^{1/K}$ 取分位；规划器会核对这两个字段，
    不匹配即 `correspondence_level_mismatch`（防止"用单候选的 q95 去筛 K 个"）。

    **读出过程（v112/v113）**：v112 实测"残差最优的线性映射会把对应从 .833 压到
    .376"，而 student Z 的对应只有**有监督读出**才看得见（raw/去共模余弦都 .001、
    去共模岭 .125/.113）。因此证据必须声明它是在什么读出上算的：

    - `readout_fit_pairs`：拟合该读出用掉多少**配对**（0 = 固定变换，如居中/白化）；
    - `null_source`：`"row_permutation"`（v103 口径：在给定特征上置换行）或
      `"shuffled_fit"`（打乱配对后**重跑同一拟合过程**）。

    判据：`readout_fit_pairs > 0` 且 `null_source != "shuffled_fit"` 时，
    规划器一律 `correspondence_null_mismatch`——用行置换零去评一个"看过配对"的
    映射，测到的是映射容量而不是节点对应。
    """
    top1: float
    null_q95: float
    n_pairs: int
    frame_gap: float
    frame_version: str = ""
    preprocessing: str = ""
    alpha: float = 0.05
    candidates: int = 1
    readout_fit_pairs: int = 0            # v113：读出用多少对拟合（0=固定变换）
    null_source: str = "row_permutation"  # v113："row_permutation" | "shuffled_fit"

    def __post_init__(self) -> None:
        if self.null_source not in ("row_permutation", "shuffled_fit"):
            raise ValueError(
                "access: null_source 必须是 row_permutation / shuffled_fit，"
                f"收到 {self.null_source!r}")
        if int(self.readout_fit_pairs) < 0:
            raise ValueError("access: readout_fit_pairs 不能为负")


@dataclass(frozen=True)
class RetirePlan:
    allowed: bool
    reason: str
    node_id: str
    components_before: Tuple[Tuple[str, ...], ...]
    components_after: Tuple[Tuple[str, ...], ...]
    newly_uncalibrated: Tuple[str, ...]
    requires_recertification: bool
    stale_certificates: Tuple[str, ...] = ()
    requires_state_clear: bool = False
    state_clear_policy: str = ""      # "drop_segment" | "subtract_shadow"


def _components_tuple(reg: ModalityRegistry) -> Tuple[Tuple[str, ...], ...]:
    return tuple(tuple(g) for g in reg.components())


def _component_of(comps: Sequence[Sequence[str]], node: str) -> Tuple[str, ...]:
    for g in comps:
        if node in g:
            return tuple(g)
    raise ValueError(f"access: {node} 不在任何分量中")


def _epoch_ok(binding: str, reg: ModalityRegistry) -> bool:
    """证据绑定注册表世代时要求一致；空串=未绑定（保持旧行为，v109）。"""
    return (not binding) or str(binding) == reg.epoch


def _versions_ok(cert: FrameCertificate, reg: ModalityRegistry) -> bool:
    """证书绑定节点版本时要求一致（v114）；空绑定=旧行为。

    `epoch` 只有整表粒度：局部升级（只换一个节点的编码器/适配器，`epoch` 不变）
    它看不见，旧证书仍会被 `covers()` 接受（v108 的边界）。绑定 `node_versions`
    后，节点版本一变即 `certificate_node_version_mismatch`——版本变更是否保持帧
    不可由协议推断，必须重新出证据。
    """
    if not cert.node_versions:
        return True
    current = {n: reg.node(n).version for n in cert.anchors if reg.has(n)}
    return not cert.version_mismatches(current)


def plan_attach(reg: ModalityRegistry, *, name: str, instance: str = "0",
                version: str = "1", kind: str = "sensor",
                supports: Sequence[SupportOffer] = (),
                allow_uncalibrated: bool = False,
                certificate: FrameCertificate | None = None,
                adapter: AdapterEvidence | None = None,
                linear_adapter: LinearAdapterEvidence | None = None,
                adapter_max_error: float = 5e-2,
                adapter_orth_tol: float = 2e-2,
                linear_adapter_tol: float = 5e-2,
                shared_trunk_update: bool = False,
                recertification_probes: bool = False) -> AttachPlan:
    """预演接入；`supports` 是新模态到已有节点的数据支持边。

    `certificate` 只在**桥接两个断开分量**且不是全 `dynamics` 桥时必需：
    此时相对帧不可观测，接入等于断言两分量同帧（DEV §2.2.124.2 / v32）。
    放行时 `requires_state_init=True`、`state_init_policy="zero"`：新段必须从
    零 state 进入（v47：复制当前共享 state 的"热启动"把已有历史凭空加倍，
    残差 0.85–0.93）；非零初值须另行举证。

    共享主干（v81）：默认**冻结**（`shared_trunk_update=False`），新模态自己
    用适配器对齐到冻结主干，旧模态零漂移。若调用方要更新共享主干，则所有
    在用模态都被重定帧——计划必须列出 `requires_recertification`，且没有旧
    模态探针时直接拒绝（`trunk_update_without_probes`）：没有探针就没有重定帧，
    旧 decoder 会静默失效（v81：旧读出误差 .0495→1.3511，100 行探针重拟合
    才回到 .0523）。

    适配器路由（v83）：桥接两个断开分量时，除投票证书外也可出示
    `AdapterEvidence`——留出配对上的帧估计必须 `ok`（满秩 + 病态方向 ≤1 +
    残差 ≤ tol），否则 `adapter_evidence_rejected`。训练损失下降不能替代该证据
    （残差不是误差代理，v68）。`adapter.rows` 还必须满足 v68 标度反解出的
    最少配对数（`required_rows`，预算由 `adapter_max_error` 给出、谱放大用
    `FrameEstimate.cond` 按线性上界 $\kappa^1$ 计入），否则
    `adapter_underpowered`：`ok` 只说明帧可辨识，不说明配对数够把旋转误差压到
    预算内。

    非正交预算（v88）：`residual_rel > adapter_orth_tol`（默认 2e-2，约两倍
    噪声地板）说明这条关系已偏离正交帧（v86：`scale1.1` 残差 .0358、
    `shear0.3` .0746，而纯正交族 ≈ .0100）；此时必须显式声明
    `preprocessing`（如 `"zca"`）且 `frame_version` 非空，否则
    `adapter_nonorthogonal_undocumented`——白化/岭帧是适配器的一部分，
    不能事后静默补上。

    自由线性适配器（v87/v94）：桥接也可用 `LinearAdapterEvidence`（`free` 类），
    但它的证据不是正交帧判据，而是留出残差 + 参数预算：`rows >= dim²`
    （v87：$d$=8 时 64 对到地板、16 对过拟合）且 `heldout_residual <=
    linear_adapter_tol`，并显式 `calibrated=True`；否则分别
    `linear_adapter_underpowered` / `linear_adapter_residual_too_large` /
    `linear_adapter_uncertified`。优先级：证书 > 正交适配器 > 自由适配器。
    """
    node_id = f"{name}#{instance}"
    comps = _components_tuple(reg)

    def deny(reason: str, calibration: str = "uncalibrated",
             rank_after: int = 0, merges: bool = False,
             reference: Tuple[str, ...] = (),
             adapter_min_rows: int = 0) -> AttachPlan:
        return AttachPlan(False, reason, node_id, calibration, comps,
                          0, rank_after, merges, reference,
                          shared_trunk_update=shared_trunk_update,
                          requires_recertification=(),
                          adapter_min_rows=adapter_min_rows)

    if reg.has(node_id):
        return deny("already_registered")
    if kind not in ("sensor", "actuator"):
        return deny("bad_kind")
    for offer in supports:
        if offer.support not in SUPPORT_KINDS:
            return deny(f"bad_support:{offer.support}")
        if not reg.has(offer.anchor):
            return deny(f"unknown_anchor:{offer.anchor}")
        if reg.is_retired(offer.anchor):
            return deny(f"retired_anchor:{offer.anchor}")
        if offer.support == "dynamics" and not offer.evidence_version:
            return deny(f"dynamics_without_version:{offer.anchor}")

    live = reg.active_nodes()
    if shared_trunk_update and live and not recertification_probes:
        return deny("trunk_update_without_probes")
    recert = tuple(sorted(live)) if shared_trunk_update else ()
    evidence = "probes" if recertification_probes else ""

    if not supports:
        if not allow_uncalibrated:
            return deny("no_data_support")
        return AttachPlan(True, "uncalibrated", node_id, "uncalibrated", comps,
                          0, 0, False, (), "", True, "zero",
                          shared_trunk_update=shared_trunk_update,
                          requires_recertification=recert,
                          recertification_evidence=evidence)

    anchors = sorted({o.anchor for o in supports})
    touched = []
    for a in anchors:
        g = _component_of(comps, a)
        if g not in touched:
            touched.append(g)
    merged_size = sum(len(g) for g in touched) + 1
    rank_after = merged_size - 1
    rank_before = sum(len(g) - 1 for g in touched)
    merges = len(touched) > 1
    via_adapter = False
    via_linear = False
    if merges:
        # 全 dynamics 桥：同一冻结 F 版本直接钉住相对帧，不需要投票证书
        pinned = (all(o.support == "dynamics" for o in supports)
                  and len({o.evidence_version for o in supports}) == 1)
        if not pinned:
            if certificate is None and adapter is not None:
                if not adapter.frame.ok:
                    return deny("adapter_evidence_rejected",
                                rank_after=rank_after, merges=True)
                if not _epoch_ok(adapter.registry_epoch, reg):
                    return deny("adapter_registry_mismatch",
                                rank_after=rank_after, merges=True)
                if not math.isfinite(adapter.frame.cond):
                    return deny("adapter_evidence_rejected",
                                rank_after=rank_after, merges=True)
                if (adapter.frame.residual_rel > adapter_orth_tol
                        and (not adapter.preprocessing
                             or not adapter.frame_version)):
                    return deny("adapter_nonorthogonal_undocumented",
                                rank_after=rank_after, merges=True)
                min_rows = required_rows(adapter.frame,
                                         max_error=adapter_max_error)
                if adapter.rows < min_rows:
                    return deny("adapter_underpowered", rank_after=rank_after,
                                merges=True, adapter_min_rows=min_rows)
                via_adapter = True
            elif certificate is None and linear_adapter is not None:
                if not linear_adapter.calibrated:
                    return deny("linear_adapter_uncertified",
                                rank_after=rank_after, merges=True)
                if not _epoch_ok(linear_adapter.registry_epoch, reg):
                    return deny("adapter_registry_mismatch",
                                rank_after=rank_after, merges=True)
                need = int(linear_adapter.dim) ** 2
                if linear_adapter.rows < need:
                    return deny("linear_adapter_underpowered",
                                rank_after=rank_after, merges=True,
                                adapter_min_rows=need)
                if linear_adapter.heldout_residual > linear_adapter_tol:
                    return deny("linear_adapter_residual_too_large",
                                rank_after=rank_after, merges=True)
                via_linear = True
            elif certificate is None:
                return deny("bridge_uncertified", rank_after=rank_after,
                            merges=True)
            else:
                if not certificate.accepted:
                    return deny("bridge_certificate_rejected",
                                rank_after=rank_after, merges=True)
                if not _epoch_ok(certificate.registry_epoch, reg):
                    return deny("certificate_registry_mismatch",
                                rank_after=rank_after, merges=True)
                if not _versions_ok(certificate, reg):
                    return deny("certificate_node_version_mismatch",
                                rank_after=rank_after, merges=True)
                if not certificate.covers(anchors):
                    return deny("bridge_certificate_anchors_mismatch",
                                rank_after=rank_after, merges=True)
                versions = {o.evidence_version for o in supports if o.evidence_version}
                if versions and certificate.reference_version not in versions:
                    return deny("bridge_certificate_version_mismatch",
                                rank_after=rank_after, merges=True)
    elif certificate is not None and not certificate.accepted:
        return deny("certificate_rejected", rank_after=rank_after)
    dyn = [o for o in supports if o.support == "dynamics"]
    if dyn:
        calibration = "dynamics"
        reference = tuple(sorted({o.evidence_version for o in dyn}))
    elif via_adapter:
        calibration = "adapter"
        reference = (adapter.frame_version,) if adapter.frame_version else ()
    elif via_linear:
        calibration = "adapter_free"
        reference = ((linear_adapter.frame_version,)
                     if linear_adapter.frame_version else ())
    else:
        calibration = "+".join(sorted({o.support for o in supports}))
        reference = tuple(anchors)
    frame_version = (adapter.frame_version if via_adapter
                     else linear_adapter.frame_version if via_linear
                     else certificate.reference_version if certificate is not None
                     else "")
    return AttachPlan(True, "ok", node_id, calibration, comps,
                      rank_before, rank_after, merges, reference,
                      frame_version, True, "zero",
                      shared_trunk_update=shared_trunk_update,
                      requires_recertification=recert,
                      recertification_evidence=evidence,
                      node_spec=(str(name), str(instance), str(version), str(kind)),
                      supports=tuple((o.anchor, o.support, o.evidence_version)
                                     for o in supports),
                      adapter_rows=adapter.rows if via_adapter else 0,
                      adapter_min_rows=min_rows if via_adapter else 0,
                      adapter_preprocessing=adapter.preprocessing if via_adapter else "",
                      adapter_class=("orth" if via_adapter else
                                     "free" if via_linear else ""),
                      linear_adapter_rows=(linear_adapter.rows if via_linear else 0),
                      linear_adapter_min_rows=(
                          int(linear_adapter.dim) ** 2 if via_linear else 0))


def plan_semantic_attach(reg: ModalityRegistry, *, name: str,
                         instance: str = "0", version: str = "1",
                         kind: str = "sensor",
                         supports: Sequence[SupportOffer] = (),
                         correspondence: CorrespondenceEvidence | None = None,
                         min_pairs: int = 128,
                         frame_gap_tol: float = 0.2,
                         alpha: float = 0.05,
                         candidates: int = 1) -> AttachPlan:
    """预演"语义新模态"的接入：证据是**配对检索**，不是帧（v101/v103）。

    适用于与现有模态没有共同物理帧、也没有可认证适配器的模态（例如从零接入的
    语音/触觉）。它与 `plan_attach` 的分工是硬的：

    - **不桥接**：`supports` 的锚必须落在**同一个**已存在分量里；若会把两个断开
      分量粘起来，等于断言两分量同帧，对应型证据做不到 ⇒ `bridge_requires_frame`。
    - **不更新共享主干**：`shared_trunk_update` 在语义路径上恒拒绝
      （`semantic_attach_requires_frame`），因为没有帧就没有"旧读出仍有效"的说法。
    - **新模态自留读出**：通过时 `readout_policy="private_until_frame"`，即新模态
      可以复用共享主干做表示，但 decoder/读出在拿到帧证书之前必须是私有的；
      这与 v81 的"冻结主干 + 适配器"是同一条边界的两种情形。
    - **零 state 进入**：`requires_state_init=True`、`state_init_policy="zero"`
      （v47：复制当前共享 state 等于把已有历史凭空加倍）。

    证据判据（全部 fail-closed）：

    - `no_correspondence_evidence`：没给证据；
    - `correspondence_underpowered`：`n_pairs < min_pairs`（默认 **128**，由 v104 的
      功效曲线标定：把配对稀释到 10% 正确时，n=128 的通过率 1.00、n=64 为 .83–.88、
      n=32 为 .46–.54，而零信号下误放率 ≤.12（24 次重复、名义 .05，属抽样噪声）。
      多候选同时接入时应升到 256 或对 α 做 δ/K 修正）；
    - `correspondence_below_null`：`top1 <= max(null_q95, 2/n)`；v103 实测零均值
      .0009、95% 分位 .0020–.0029，teacher pool .839；
    - `correspondence_level_mismatch`：证据的分位水平 `alpha` 或已折算候选数
      `candidates` 达不到本次筛选要求（v105：K 个候选时要求
      `alpha <= 1-(1-α)^{1/K}` 且 `candidates >= K`）；
    - `frame_present_use_frame_path`：`frame_gap <= frame_gap_tol`（默认 .2）说明
      这批配对本来就有帧关系，必须走 `plan_attach` 的证书/适配器路线，不得用
      较弱的对应型证据替代帧证书。
    """
    node_id = f"{name}#{instance}"
    comps = _components_tuple(reg)

    def deny(reason: str, calibration: str = "uncalibrated") -> AttachPlan:
        return AttachPlan(False, reason, node_id, calibration, comps,
                          0, 0, False, (), readout_policy="private_until_frame")

    if reg.has(node_id):
        return deny("already_registered")
    if kind not in ("sensor", "actuator"):
        return deny("bad_kind")
    if correspondence is None:
        return deny("no_correspondence_evidence")
    for offer in supports:
        if offer.support not in SUPPORT_KINDS:
            return deny(f"bad_support:{offer.support}")
        if not reg.has(offer.anchor):
            return deny(f"unknown_anchor:{offer.anchor}")
        if reg.is_retired(offer.anchor):
            return deny(f"retired_anchor:{offer.anchor}")
        if offer.support == "dynamics" and not offer.evidence_version:
            return deny(f"dynamics_without_version:{offer.anchor}")
    anchors = sorted({o.anchor for o in supports})
    if not anchors:
        return deny("no_data_support")
    touched = []
    for a in anchors:
        g = _component_of(comps, a)
        if g not in touched:
            touched.append(g)
    if len(touched) > 1:
        return deny("bridge_requires_frame")
    if correspondence.n_pairs < int(min_pairs):
        return deny("correspondence_underpowered")
    if (int(correspondence.readout_fit_pairs) > 0
            and correspondence.null_source != "shuffled_fit"):
        return deny("correspondence_null_mismatch")
    need = 1.0 - (1.0 - float(alpha)) ** (1.0 / max(1, int(candidates)))
    if (correspondence.alpha > need + 1e-12
            or correspondence.candidates < int(candidates)):
        return deny("correspondence_level_mismatch")
    floor = max(float(correspondence.null_q95), 2.0 / max(1, correspondence.n_pairs))
    if not (correspondence.top1 > floor):
        return deny("correspondence_below_null")
    if correspondence.frame_gap <= frame_gap_tol:
        return deny("frame_present_use_frame_path")
    g = touched[0]
    return AttachPlan(True, "ok", node_id, "correspondence", comps,
                      len(g) - 1, len(g), False, tuple(sorted(g)),
                      str(correspondence.frame_version), True, "zero",
                      readout_policy="private_until_frame",
                      node_spec=(str(name), str(instance), str(version), str(kind)),
                      supports=tuple((o.anchor, o.support, o.evidence_version)
                                     for o in supports),
                      correspondence_top1=float(correspondence.top1),
                      correspondence_null_q95=float(correspondence.null_q95),
                      correspondence_pairs=int(correspondence.n_pairs),
                      frame_gap=float(correspondence.frame_gap),
                      correspondence_alpha=float(correspondence.alpha),
                      correspondence_candidates=int(correspondence.candidates))


@dataclass(frozen=True)
class PromotePlan:
    """把"只有对应"的模态提升到共享帧读出的预演（v106；只读，不写回）。"""
    allowed: bool
    reason: str
    node_id: str
    from_calibration: str
    to_calibration: str = ""
    frame_version: str = ""
    certificate_version: str = ""
    requires_readout_recertification: bool = False
    stale_readouts: Tuple[str, ...] = ()
    readout_refit_rows: int = 0
    readout_route: str = ""              # "refit" | "shared"（v107）
    calibration_rows: int = 0            # shared 路线用到的帧标定行数（v107）
    correspondence_top1: float = 0.0
    correspondence_null_q95: float = 0.0


def plan_promote(reg: ModalityRegistry, *, node_id: str,
                 current_calibration: str,
                 certificate: FrameCertificate | None = None,
                 adapter: "AdapterEvidence | None" = None,
                 frame_version: str = "",
                 correspondence: "CorrespondenceEvidence | None" = None,
                 require_correspondence: bool = True,
                 readout_route: str = "refit",
                 readout_refit_rows: int = 0,
                 calibration_rows: int = 0) -> PromotePlan:
    """预演"对应型接入 → 共享帧读出"的提升（v106）。

    v103 的语义接入把新模态的读出设为 `private_until_frame`：它能用共享主干做
    表示，但 decoder/读出必须私有，因为当时没有帧。一旦攒够配对、拿到**带帧证据**
    的证书（或满秩适配器），这个模态就应当被提升到共享读出；否则它会永远停在
    私有读出上，接入的收益无法汇入共享 Z。

    提升比接入的要求更严（fail-closed）：

    - 证书必须 `accepted` 且**带帧证据**（`has_evidence`，v71/v77）并覆盖本节点；
      裸票证书不能用来提升（v65：票不等于可辨识）；
    - 若目标是适配器，`adapter.frame.ok` 必须为真；
    - 若 `frame_version` 与证据的帧身份不一致 ⇒ `frame_version_mismatch`；
    - 对应必须还在（`top1 > max(null_q95, 2/n)`，v103）：提升后共享读出仍要
      保持检索对应，否则只是把私有读出换成更差的共享读出；
    - 必须显式给 `readout_refit_rows > 0`：v81 显示换帧后旧读出误差 .0495→1.3511
      （27×），100 行重拟合才回到 .0523 ⇒ 没有重拟合预算的提升会留下陈旧读出。

    **读出路线（v107）。** `readout_route` 二选一：

    - `"refit"`（默认）：在 $\\hat Z=U\\hat R$ 上重拟合节点读出，需要
      `readout_refit_rows > 0`；v107 实测 $d$=16 时 **64 行**已回到地板（16 行 .314、
      32 行 .096），且对**非正交帧**同样有效（重拟合把尺度吸收掉）；
    - `"shared"`：直接套共享读出，只需要**帧标定行数** `calibration_rows > 0`；
      v107：正交帧下 $n_{\\rm cal}$=32 即回到地板（.077），但**非正交帧会卡在 3×
      地板**（.156）——因此 shared 路线只允许配"正交帧"证据（证书带 `FrameEstimate`
      或适配器 `frame.ok`，两者都来自正交 Procrustes），非正交帧必须走 refit 或
      先白化（v86：$n_{\\rm cal}\\ge d$）。

    两条路线都作废原私有读出（`stale_readouts=(node_id,)`）；v107 实测直接把私有
    读出用在共享坐标上误差 **1.5**（地板 .05 的 30×），这是必须避免的"只换坐标
    不换读出"。

    返回的 `stale_readouts=(node_id,)` 表示该节点的私有读出在提升后作废；本函数
    不做写回，调用方确认后再重拟合读出并更新注册表。
    """
    if not reg.has(node_id):
        return PromotePlan(False, "unknown_node", node_id, current_calibration, "")
    if reg.is_retired(node_id):
        return PromotePlan(False, "retired_node", node_id, current_calibration, "")
    if current_calibration not in ("correspondence", "uncalibrated"):
        return PromotePlan(False, "already_framed", node_id, current_calibration, "")
    if certificate is None and adapter is None:
        return PromotePlan(False, "no_frame_evidence", node_id, current_calibration, "")
    if certificate is not None:
        if not certificate.accepted:
            return PromotePlan(False, "certificate_rejected", node_id,
                               current_calibration, "")
        if not _epoch_ok(certificate.registry_epoch, reg):
            return PromotePlan(False, "certificate_registry_mismatch", node_id,
                               current_calibration, "")
        if not _versions_ok(certificate, reg):
            return PromotePlan(False, "certificate_node_version_mismatch", node_id,
                               current_calibration, "")
        if not certificate.covers([node_id]):
            return PromotePlan(False, "certificate_anchors_mismatch", node_id,
                               current_calibration, "")
        if not certificate.has_evidence:
            return PromotePlan(False, "promotion_requires_frame_evidence", node_id,
                               current_calibration, "")
        if frame_version and certificate.frame_version != frame_version:
            return PromotePlan(False, "frame_version_mismatch", node_id,
                               current_calibration, "")
        to_calibration = "frame"
        evidence_version = certificate.frame_version
        certificate_version = certificate.reference_version
    else:
        if not adapter.frame.ok:
            return PromotePlan(False, "adapter_evidence_rejected", node_id,
                               current_calibration, "")
        if not _epoch_ok(adapter.registry_epoch, reg):
            return PromotePlan(False, "adapter_registry_mismatch", node_id,
                               current_calibration, "")
        if frame_version and adapter.frame_version != frame_version:
            return PromotePlan(False, "frame_version_mismatch", node_id,
                               current_calibration, "")
        to_calibration = "adapter"
        evidence_version = adapter.frame_version
        certificate_version = adapter.frame_version
    if require_correspondence:
        if correspondence is None:
            return PromotePlan(False, "no_correspondence_evidence", node_id,
                               current_calibration, to_calibration)
        if (int(correspondence.readout_fit_pairs) > 0
                and correspondence.null_source != "shuffled_fit"):
            return PromotePlan(False, "correspondence_null_mismatch", node_id,
                               current_calibration, to_calibration)
        floor = max(float(correspondence.null_q95),
                    2.0 / max(1, correspondence.n_pairs))
        if not (correspondence.top1 > floor):
            return PromotePlan(False, "correspondence_lost", node_id,
                               current_calibration, to_calibration)
    if readout_route not in ("refit", "shared"):
        return PromotePlan(False, "bad_readout_route", node_id,
                           current_calibration, to_calibration)
    if readout_route == "refit":
        if int(readout_refit_rows) <= 0:
            return PromotePlan(False, "readout_budget_missing", node_id,
                               current_calibration, to_calibration)
    elif int(calibration_rows) <= 0:
        return PromotePlan(False, "calibration_budget_missing", node_id,
                           current_calibration, to_calibration)
    return PromotePlan(True, "ok", node_id, current_calibration, to_calibration,
                       str(evidence_version), str(certificate_version),
                       True, (node_id,), int(readout_refit_rows),
                       readout_route=readout_route,
                       calibration_rows=int(calibration_rows),
                       correspondence_top1=(float(correspondence.top1)
                                            if correspondence else 0.0),
                       correspondence_null_q95=(float(correspondence.null_q95)
                                                if correspondence else 0.0))


@dataclass(frozen=True)
class ResignPlan:
    """重签预演（v114）：哪些锚的版本变了、新证书该绑定什么（只预演，不签发）。

    `must_reframe` 在需要重签时恒为 True：协议无法判断"版本变化是否保持帧"，
    因此不继承旧 `FrameEstimate`——与 v82 的"主干更新必须重认证"同一条纪律。
    """
    needed: bool
    reason: str
    stale_nodes: Tuple[str, ...] = ()
    unchanged_nodes: Tuple[str, ...] = ()
    missing_nodes: Tuple[str, ...] = ()
    must_reframe: bool = False
    bind_versions: Tuple[Tuple[str, str], ...] = ()
    frame_version: str = ""
    registry_epoch: str = ""


def plan_resign(reg: ModalityRegistry, certificate: FrameCertificate) -> ResignPlan:
    """预演重签：节点版本变了以后旧证书还能不能用、新证书该绑定什么。

    - `certificate_unbound`：旧证书没有 `node_versions`，无从判断 ⇒ 必须重签
      （fail-closed，与 v89 的"裸票默认拒绝"同一取向）；
    - `anchor_missing`：锚里的节点已不在注册表，证书不能原样重签；
    - `node_version_changed`：至少一个锚的版本变了 ⇒ 必须重新出帧证据并重签；
    - `up_to_date`：绑定版本与当前一致，不需要重签。

    本函数不签发证书：调用方拿 `bind_versions` 去
    `certify_frame(..., node_versions=...)`，计划不接受"继承旧证据"。
    """
    anchors = tuple(certificate.anchors)
    if not anchors:
        raise ValueError("access: 证书没有锚，无法重签")
    current = {n: reg.node(n).version for n in anchors if reg.has(n)}
    missing = tuple(n for n in anchors if n not in current)
    bind = tuple(sorted(current.items()))
    if not certificate.node_versions:
        return ResignPlan(True, "certificate_unbound", anchors, (), missing,
                          True, bind, certificate.frame_version, reg.epoch)
    stale = tuple(n for n in certificate.version_mismatches(current)
                  if n in current)
    unchanged = tuple(n for n in anchors if n not in stale and n not in missing)
    if missing:
        return ResignPlan(True, "anchor_missing", stale, unchanged, missing,
                          True, bind, certificate.frame_version, reg.epoch)
    if stale:
        return ResignPlan(True, "node_version_changed", stale, unchanged, (),
                          True, bind, certificate.frame_version, reg.epoch)
    return ResignPlan(False, "up_to_date", (), unchanged, (), False, bind,
                      certificate.frame_version, reg.epoch)


def plan_retire(reg: ModalityRegistry, node_id: str,
                certificates: Sequence[FrameCertificate] = (),
                state_is_segmented: bool = False) -> RetirePlan:
    """预演退役：报告拆出的无参考分量、失效证书、重新认证与**状态清除**。

    退役不只是删节点：共享 SSM 的状态里还有该模态的历史贡献（v46）。只停止
    写入会让残差按 $\bar A^{t-T}$ 衰减（$\bar A=.99$ 时总残差 23%、半衰期
    69 步），读出端掩码连其它模态的贡献一起删、残差反而更大。所以
    `allowed=True` 时总是要求清状态：

    - `state_is_segmented=True`（模型用逐段 state）⇒ `drop_segment`（精确）；
    - 否则（共享 state）⇒ `subtract_shadow`：退役时扣掉该模态的影子状态。

    本函数只报告要求，不做前向改动；`state_clear_policy` 供调用方接线。
    """
    comps = _components_tuple(reg)
    if not reg.has(node_id):
        return RetirePlan(False, "unknown_node", node_id, comps, comps, (), False)
    if reg.is_retired(node_id):
        return RetirePlan(False, "already_retired", node_id, comps, comps, (), False)

    before = _component_of(comps, node_id)
    sim = ModalityRegistry.from_dict(reg.to_dict())
    sim.retire(node_id)
    after = _components_tuple(sim)
    survived = {n for g in after for n in g}
    # 退役前与 node 同分量、退役后变成孤立单点分量的节点
    newly = sorted(n for n in before
                   if n != node_id and n in survived
                   and any(len(g) == 1 and g[0] == n for g in after))
    stale = sorted({c.reference_version or "unversioned"
                    for c in certificates if node_id in c.anchors})
    policy = "drop_segment" if state_is_segmented else "subtract_shadow"
    return RetirePlan(True, "ok", node_id, comps, after, tuple(newly),
                      bool(newly) or bool(stale), tuple(stale),
                      True, policy)


@dataclass(frozen=True)
class SwitchPlan:
    allowed: bool
    reason: str
    from_node: str
    to_node: str
    same_component: bool
    certificate_version: str
    frame_version: str
    gate_reason: str
    gate_informative: int
    superseded_certificates: Tuple[str, ...] = ()
    gate_tested: bool = False        # 门禁真的被问过（供写回时计拒绝数）


def plan_switch(reg: ModalityRegistry, *, from_node: str, to_node: str,
                certificate: FrameCertificate, gate: SwitchDecision,
                active_certificates: Sequence[FrameCertificate] = ()) -> SwitchPlan:
    """预演热备接管：备用证书有效 ∧ 同帧 ∧ 同分量 ∧ 门禁放行（§2.2.124.2 / v41）。

    `from_node` 是当前生效的主参考节点，`to_node` 是预签发的备用节点，`gate`
    是 `reference_monitor.SwitchGate.decide()` 的结果。四条 fail-closed：

    1. 两端都注册且未退役；
    2. 备用证书 `accepted`、锚覆盖 `to_node`、且带**非空帧身份**；
    3. 主备证书的 `frame_version` 相同，且两端在**同一连通分量**——跨分量
       切换等于换帧（§2.2.141），不是接管；
    4. `gate.allowed`（条件化 SPRT 未判共享失效源、且备用自身未漂移）。

    通过后 `superseded_certificates` 列出锚含 `from_node` 的旧证书版本：
    它们仍可审计，但不得再当作该帧的有效证据。本函数只预演，不改注册表。

    门禁结论必须绑定到 `(to_node, certificate.frame_version)`：同一对
    (备用, 帧版本) 一旦被判 `coupled`，不得换新门禁重掷（v49：100 次重掷把
    误放率从 ~0.3% 抬到 34%）；重试只能继续喂同一个门禁。绑定本身是吸收态，
    而吸收态会随切换次数耗尽备用池（v50：单备用、$S$=20 时 3.7% 的生命周期
    失去接管），所以允许重试时必须先用 `set_gate_budget` **预提交**拒绝上限
    $R$（每次只用 $\beta/R,\delta/R$）；用尽后本函数重新返回
    `gate_coupled_persisted`，接管成功不消耗该预算。
    """
    comps = _components_tuple(reg)
    if not reg.has(from_node):
        return SwitchPlan(False, "unknown_from_node", from_node, to_node,
                          False, "", "", "", 0)
    if reg.is_retired(from_node):
        return SwitchPlan(False, "from_retired", from_node, to_node,
                          False, "", "", "", 0)
    if not reg.has(to_node):
        return SwitchPlan(False, "unknown_node", from_node, to_node,
                          False, "", "", "", 0)
    if reg.is_retired(to_node):
        return SwitchPlan(False, "already_retired", from_node, to_node,
                          False, "", "", "", 0)
    if not certificate.accepted:
        return SwitchPlan(False, "certificate_rejected", from_node, to_node,
                          False, certificate.reference_version,
                          certificate.frame_version, "", 0)
    if not _epoch_ok(certificate.registry_epoch, reg):
        return SwitchPlan(False, "certificate_registry_mismatch", from_node,
                          to_node, False, certificate.reference_version,
                          certificate.frame_version, "", 0)
    if not _versions_ok(certificate, reg):
        return SwitchPlan(False, "certificate_node_version_mismatch", from_node,
                          to_node, False, certificate.reference_version,
                          certificate.frame_version, "", 0)
    if not certificate.covers((to_node,)):
        return SwitchPlan(False, "certificate_anchors_mismatch", from_node,
                          to_node, False, certificate.reference_version,
                          certificate.frame_version, "", 0)
    if not certificate.frame_version:
        return SwitchPlan(False, "certificate_without_frame_version",
                          from_node, to_node, False,
                          certificate.reference_version, "", "", 0)
    record = reg.gate_record(to_node, certificate.frame_version)
    if record.verdict == "coupled" and record.rejects >= record.max_rejects:
        # 判定已绑定到 (备用, 帧版本)，且预提交的拒绝预算已用尽 ⇒ 吸收态
        return SwitchPlan(False, "gate_coupled_persisted", from_node, to_node,
                          False, certificate.reference_version,
                          certificate.frame_version, "coupled", 0)
    # v50：预先声明 max_rejects>1 ⇒ 允许用拆过的预算重试（β/R、δ/R）

    same = _component_of(comps, from_node) == _component_of(comps, to_node)
    if not same:
        return SwitchPlan(False, "cross_component_switch", from_node, to_node,
                          False, certificate.reference_version,
                          certificate.frame_version, "", 0)

    active = [c for c in active_certificates if from_node in c.anchors]
    if not active:
        return SwitchPlan(False, "missing_active_certificate", from_node,
                          to_node, True, certificate.reference_version,
                          certificate.frame_version, "", 0)
    if any(c.frame_version != certificate.frame_version for c in active):
        return SwitchPlan(False, "frame_version_mismatch", from_node, to_node,
                          True, certificate.reference_version,
                          certificate.frame_version, "", 0)
    if not gate.allowed:
        return SwitchPlan(False, f"gate_{gate.reason}", from_node, to_node,
                          True, certificate.reference_version,
                          certificate.frame_version, gate.reason,
                          gate.informative, gate_tested=True)

    superseded = tuple(sorted({c.reference_version or "unversioned"
                               for c in active}))
    return SwitchPlan(True, "ok", from_node, to_node, True,
                      certificate.reference_version,
                      certificate.frame_version, gate.reason,
                      gate.informative, superseded, gate_tested=True)


def record_switch_outcome(reg: ModalityRegistry,
                          plan: SwitchPlan | DegradedSwitchPlan) -> str:
    """把一次切换预演的结论写回注册表（审计闭环，v49 / v50）。

    - `allowed` ⇒ 记 `independent`（接管成功，不消耗拒绝预算）；
    - `gate_joint_failure_evidence` ⇒ 记 `coupled` 并累加拒绝数；拒绝数达到
      预先声明的 `max_rejects` 后，`plan_switch` 对同一 (备用, 帧版本) 返回
      `gate_coupled_persisted`（吸收态）；声明更大预算则允许拆预算重试；
    - 其它拒绝（证书/分量/帧身份等，门禁未被问过）⇒ 不写判定，返回 `""`。

    只在调用方**确认执行**后调用；`plan_switch` 本身仍不写回。
    """
    if plan.allowed:
        verdict = "independent"
    elif plan.reason == "gate_joint_failure_evidence":
        verdict = "coupled"
    else:
        return ""
    reg.set_gate_verdict(plan.to_node, plan.frame_version, verdict)
    return verdict


@dataclass(frozen=True)
class DegradedSwitchPlan:
    allowed: bool
    reason: str
    from_node: str
    to_node: str
    same_component: bool
    frame_version: str
    certificate_version: str
    age_frames: float
    drift_std_deg_per_frame: float
    drift_budget_deg: float
    risk_alpha: float
    risk_bound: float
    age_limit_frames: float
    degraded: bool = True
    gate_reason: str = ""
    superseded_certificates: Tuple[str, ...] = ()


def degraded_age_limit(*, drift_budget_deg: float,
                       drift_std_deg_per_frame: float,
                       alpha_risk: float) -> float:
    r"""可用年龄上界 $\tau^\star=\theta^2/(2\sigma_d^2\ln(1/\alpha))$（v60）。

    Lean `DegradedTakeover.tau_star_iff` 给出该闭式与尾质量约束
    $\exp(-\theta^2/(2\sigma_d^2\tau))\le\alpha$ 的等价性。$\sigma_d\le0$
    （无漂移）时返回 `inf`；$\alpha\ge1$（不设约束）时返回 `inf`；
    $\theta\le0$ 时返回 0（任何年龄都不可接管）。
    """
    if drift_budget_deg <= 0:
        return 0.0
    if drift_std_deg_per_frame <= 0 or alpha_risk >= 1.0:
        return float("inf")
    if alpha_risk <= 0:
        return 0.0
    return (drift_budget_deg ** 2
            / (2.0 * drift_std_deg_per_frame ** 2 * math.log(1.0 / alpha_risk)))


def degraded_risk(*, age_frames: float, drift_budget_deg: float,
                  drift_std_deg_per_frame: float) -> float:
    r"""漂移后验的尾质量 $\exp(-\theta^2/(2\sigma_d^2\tau))$。

    2D 随机游走（每帧每轴 $\sigma_d$）在 $\tau$ 帧后的相对角服从 Rayleigh，
    超过 $\theta$ 的概率即上式（v60 §3）。
    """
    if drift_budget_deg <= 0:
        return 1.0
    if age_frames <= 0:
        return 0.0
    if drift_std_deg_per_frame <= 0:
        return 0.0
    return math.exp(-(drift_budget_deg ** 2)
                    / (2.0 * drift_std_deg_per_frame ** 2 * age_frames))


def drift_std_upper_bound(observations_deg: Sequence[float],
                          ages_frames: Sequence[float], *,
                          delta: float = 0.05,
                          satterthwaite: bool = True) -> float:
    r"""从 $K$ 次稀疏探针给出 $\sigma_d$ 的置信上界（v61；DEV §2.2.124.2）。

    探针在年龄 $\tau_i$ 测得相对帧漂移 $\hat\varphi_i$（度）。2D 随机游走下
    $\mathbb{E}\|\Delta\|^2=2\sigma_d^2\tau$，故

    $$\hat\sigma^2=\frac{\sum_i\hat\varphi_i^2}{2\sum_i\tau_i}$$

    无偏，且 $\sum_i\tau_i\chi^2_2(i)$ 是加权卡方，故

    $$\bar\sigma=\hat\sigma\sqrt{\nu/\chi^2_{\nu,\delta}},\qquad
      \nu=\begin{cases}2K & \text{等年龄}\\ 2(\sum\tau)^2/\sum\tau^2 &
      \text{否则}\end{cases}$$

    （$\chi^2$ 下分位用 Wilson–Hilferty，$\nu\ge6$ 误差 <1%，不引入 scipy）。

    方向性：`risk_mono_std`（Lean）保证 $\sigma\le\bar\sigma$ ⇒ 用 $\bar\sigma$
    算的风险不小于真风险，故按 $\bar\sigma$ 卡预算时**实际风险不超过预算**
    （代价是年龄上限缩到 $1/k^2$，$k=\bar\sigma/\sigma$）。

    v61 实测（$K$=20、$\delta$=.05、$\tau_k=k\cdot g$）：$k_{\rm med}$=1.24；
    naive 的 $\nu=2K$ 在递增年龄网格上覆盖率只有 .917–.943（**不是上界**），
    Satterthwaite 修正后回到 .940–.978。$\sigma_d$=.2、$K\ge20$ 的两格仍略低于
    名义值，需要时把 `delta` 按 $\delta/2$ 下达。
    """
    obs = [float(x) for x in observations_deg]
    ages = [float(x) for x in ages_frames]
    if not obs or len(obs) != len(ages):
        raise ValueError("drift_std_upper_bound: 观测与年龄必须等长非空")
    if any(a <= 0 for a in ages):
        raise ValueError("drift_std_upper_bound: 年龄必须为正")
    if any(o < 0 for o in obs):
        raise ValueError("drift_std_upper_bound: 漂移观测不能为负")
    if not 0.0 < delta < 1.0:
        raise ValueError("drift_std_upper_bound: delta 必须在 (0,1)")
    k = len(obs)
    s2 = sum(o * o for o in obs) / (2.0 * sum(ages))
    if s2 <= 0.0:
        return 0.0
    if satterthwaite:
        nu = 2.0 * sum(ages) ** 2 / sum(a * a for a in ages)
    else:
        nu = float(2 * k)
    z = statistics.NormalDist().inv_cdf(delta)
    chi2 = nu * (1.0 - 2.0 / (9.0 * nu) + z * math.sqrt(2.0 / (9.0 * nu))) ** 3
    return math.sqrt(s2 * nu / chi2)


def plan_degraded_switch(reg: ModalityRegistry, *, from_node: str, to_node: str,
                         certificate: FrameCertificate, gate: SwitchDecision,
                         age_frames: float, drift_std_deg_per_frame: float,
                         drift_budget_deg: float, alpha_risk: float = 0.05,
                         active_certificates: Sequence[FrameCertificate] = ()
                         ) -> DegradedSwitchPlan:
    r"""预演**过期证书的有界风险接管**（v60；DEV §2.2.124.2）。

    `plan_switch` 要求备用证书当前有效；但 v59 已证明重校准按样本量计费
    （$N^*$=1600–12800 $\gg$ 生命周期帧数），池耗尽后系统只能空转。本函数
    是第三条路：证书过期仍可接管，条件换成"劣化的后验概率有界"。

    判据（与证书是否在有效期内无关，只与年龄和漂移率有关）：

    $$\exp\!\Big(-\frac{\theta^2}{2\sigma_d^2\tau}\Big)\le\alpha_{\rm risk},$$

    其中 $\theta$ = `drift_budget_deg` 是击穿主参考的漂移量（v51/v60 的地板
    盈亏平衡点 $\varphi^\star=\theta$），$\tau$ = `age_frames`。仍保留
    `plan_switch` 的硬约束：两端注册未退役、备用证书锚覆盖、**同一帧身份**
    （`frame_version`）、同一连通分量、门禁放行、判定绑定预算（v49/v50）。

    放行时 `degraded=True` 并记录 $(\theta,\sigma_d,\tau,\alpha)$ 与算出的
    `risk_bound`：该计划**不得**被当作有效证书证据，调用方必须在审计里区分
    它与 `plan_switch` 的成功。漂移率失配按 $\alpha^{1/k^2}$ 放大（$k$ 为
    $\sigma_{\rm true}/\sigma_{\rm assumed}$），所以传入的 $\sigma_d$ 应是
    上界而非点估计。
    """
    comps = _components_tuple(reg)

    def deny(reason: str, same: bool = False, risk: float = float("nan"),
             limit: float = float("nan")) -> DegradedSwitchPlan:
        return DegradedSwitchPlan(
            False, reason, from_node, to_node, same,
            certificate.frame_version, certificate.reference_version,
            age_frames, drift_std_deg_per_frame, drift_budget_deg,
            alpha_risk, risk, limit)

    if not reg.has(from_node):
        return deny("unknown_from_node")
    if reg.is_retired(from_node):
        return deny("from_retired")
    if not reg.has(to_node):
        return deny("unknown_node")
    if reg.is_retired(to_node):
        return deny("already_retired")
    if not certificate.covers((to_node,)):
        return deny("certificate_anchors_mismatch")
    if not certificate.frame_version:
        return deny("certificate_without_frame_version")
    if age_frames <= 0:
        return deny("no_age")
    if drift_budget_deg <= 0:
        return deny("bad_drift_budget")
    if drift_std_deg_per_frame < 0:
        return deny("bad_drift_std")
    if not 0.0 < alpha_risk < 1.0:
        return deny("bad_alpha")
    same = _component_of(comps, from_node) == _component_of(comps, to_node)
    if not same:
        return deny("cross_component_switch")
    active = [c for c in active_certificates if from_node in c.anchors]
    if not active:
        return deny("missing_active_certificate", same=True)
    if any(c.frame_version != certificate.frame_version for c in active):
        return deny("frame_version_mismatch", same=True)
    record = reg.gate_record(to_node, certificate.frame_version)
    if record.verdict == "coupled" and record.rejects >= record.max_rejects:
        return deny("gate_coupled_persisted", same=True)
    risk = degraded_risk(age_frames=age_frames,
                         drift_budget_deg=drift_budget_deg,
                         drift_std_deg_per_frame=drift_std_deg_per_frame)
    limit = degraded_age_limit(drift_budget_deg=drift_budget_deg,
                               drift_std_deg_per_frame=drift_std_deg_per_frame,
                               alpha_risk=alpha_risk)
    if risk > alpha_risk:
        return deny("risk_exceeds_budget", same=True, risk=risk, limit=limit)
    if not gate.allowed:
        return DegradedSwitchPlan(
            False, f"gate_{gate.reason}", from_node, to_node, True,
            certificate.frame_version, certificate.reference_version,
            age_frames, drift_std_deg_per_frame, drift_budget_deg,
            alpha_risk, risk, limit, True, gate.reason)
    superseded = tuple(sorted({c.reference_version or "unversioned"
                               for c in active}))
    return DegradedSwitchPlan(
        True, "ok", from_node, to_node, True, certificate.frame_version,
        certificate.reference_version, age_frames, drift_std_deg_per_frame,
        drift_budget_deg, alpha_risk, risk, limit, True, gate.reason,
        superseded)


@dataclass(frozen=True)
class SequencePlan:
    """一批计划的**顺序**预演（v117）：在模拟表上逐步执行，报告首个失效步。

    单个计划各自合法，不代表它们连在一起合法：先退役再接入（支持边指向已退役锚）、
    同一 id 接两次、边重复，都只会在**应用时**才炸。本计划把这条检查提前：

    - `step_rejected`：该步计划本身在生成时就被拒（`allowed=False`）；
    - `conflict`：该步计划在**当时的模拟状态**上应用失败（重复注册 / 指向已退役锚 /
      重复边），`failed_reason` 是注册表抛出的原因；
    - `unsupported_step`：该步是 `plan_promote` / `plan_switch` 等**没有注册表写回**
      的计划（校准状态在注册表之外），或旧计划缺少 `node_spec` 无法重放；
    - `empty`：没有计划。

    模拟用 `to_dict`/`from_dict` 的忠实副本（含 `epoch`，v115），不改动真实注册表。
    """
    allowed: bool
    reason: str
    failed_index: int = -1
    failed_reason: str = ""
    applied: int = 0
    steps: Tuple[str, ...] = ()
    components_before: Tuple[Tuple[str, ...], ...] = ()
    components_after: Tuple[Tuple[str, ...], ...] = ()


def plan_sequence(reg: ModalityRegistry, plans: Sequence[object]) -> SequencePlan:
    """按给定顺序预演一批计划；返回首个失效步与最终分量（不改真实注册表）。

    只支持**有注册表写回**的两种计划：`AttachPlan`（加节点 + 写支持边）与
    `RetirePlan`（退役）。提升/切换 / 降级切换不在此列——它们的写回在注册表之外
    （校准状态、门禁判定），序列预演不能假装知道它们的效果，一律
    `unsupported_step`，fail-closed。
    """
    sim = ModalityRegistry.from_dict(reg.to_dict())
    before = _components_tuple(sim)
    if not plans:
        return SequencePlan(False, "empty", components_before=before,
                            components_after=before)
    steps: List[str] = []
    applied = 0
    for i, plan in enumerate(plans):
        if isinstance(plan, AttachPlan):
            steps.append(f"attach:{plan.node_id}")
            if not plan.allowed:
                return SequencePlan(False, "step_rejected", i, plan.reason,
                                    applied, tuple(steps), before,
                                    _components_tuple(sim))
            name, instance, version, kind = plan.node_spec
            if not name:
                return SequencePlan(False, "unsupported_step", i,
                                    "plan_without_node_spec", applied,
                                    tuple(steps), before, _components_tuple(sim))
            try:
                node = sim.add_modality(name, instance, version, kind)
                for anchor, support, evidence_version in plan.supports:
                    sim.add_edge(anchor, node, support, evidence_version)
            except ValueError as exc:
                return SequencePlan(False, "conflict", i, str(exc), applied,
                                    tuple(steps), before, _components_tuple(sim))
            applied += 1
        elif isinstance(plan, RetirePlan):
            steps.append(f"retire:{plan.node_id}")
            if not plan.allowed:
                return SequencePlan(False, "step_rejected", i, plan.reason,
                                    applied, tuple(steps), before,
                                    _components_tuple(sim))
            try:
                sim.retire(plan.node_id)
            except ValueError as exc:
                return SequencePlan(False, "conflict", i, str(exc), applied,
                                    tuple(steps), before, _components_tuple(sim))
            applied += 1
        else:
            steps.append(f"unsupported:{type(plan).__name__}")
            return SequencePlan(False, "unsupported_step", i,
                                type(plan).__name__, applied, tuple(steps),
                                before, _components_tuple(sim))
    return SequencePlan(True, "ok", -1, "", applied, tuple(steps), before,
                        _components_tuple(sim))


@dataclass(frozen=True)
class SequencePlan:
    """一批计划的**顺序**预演（v117）：在模拟表上逐步执行，报告首个失效步。

    单个计划各自合法，不代表它们连在一起合法：先退役再接入（支持边指向已退役锚）、
    同一 id 接两次、边重复，都只会在**应用时**才炸。本计划把这条检查提前：

    - `step_rejected`：该步计划本身在生成时就被拒（`allowed=False`）；
    - `conflict`：该步计划在**当时的模拟状态**上应用失败（重复注册 / 指向已退役锚 /
      重复边），`failed_reason` 是注册表抛出的原因；
    - `unsupported_step`：该步是 `plan_promote` / `plan_switch` 等**没有注册表写回**
      的计划（校准状态在注册表之外），或旧计划缺少 `node_spec` 无法重放；
    - `empty`：没有计划。

    模拟用 `to_dict`/`from_dict` 的忠实副本（含 `epoch`，v115），不改动真实注册表。
    """
    allowed: bool
    reason: str
    failed_index: int = -1
    failed_reason: str = ""
    applied: int = 0
    steps: Tuple[str, ...] = ()
    components_before: Tuple[Tuple[str, ...], ...] = ()
    components_after: Tuple[Tuple[str, ...], ...] = ()


def plan_sequence(reg: ModalityRegistry, plans: Sequence[object]) -> SequencePlan:
    """按给定顺序预演一批计划；返回首个失效步与最终分量（不改真实注册表）。

    只支持**有注册表写回**的两种计划：`AttachPlan`（加节点 + 写支持边）与
    `RetirePlan`（退役）。提升/切换 / 降级切换不在此列——它们的写回在注册表之外
    （校准状态、门禁判定），序列预演不能假装知道它们的效果，一律
    `unsupported_step`，fail-closed。
    """
    sim = ModalityRegistry.from_dict(reg.to_dict())
    before = _components_tuple(sim)
    if not plans:
        return SequencePlan(False, "empty", components_before=before,
                            components_after=before)
    steps: List[str] = []
    applied = 0
    for i, plan in enumerate(plans):
        if isinstance(plan, AttachPlan):
            steps.append(f"attach:{plan.node_id}")
            if not plan.allowed:
                return SequencePlan(False, "step_rejected", i, plan.reason,
                                    applied, tuple(steps), before,
                                    _components_tuple(sim))
            name, instance, version, kind = plan.node_spec
            if not name:
                return SequencePlan(False, "unsupported_step", i,
                                    "plan_without_node_spec", applied,
                                    tuple(steps), before, _components_tuple(sim))
            try:
                node = sim.add_modality(name, instance, version, kind)
                for anchor, support, evidence_version in plan.supports:
                    sim.add_edge(anchor, node, support, evidence_version)
            except ValueError as exc:
                return SequencePlan(False, "conflict", i, str(exc), applied,
                                    tuple(steps), before, _components_tuple(sim))
            applied += 1
        elif isinstance(plan, RetirePlan):
            steps.append(f"retire:{plan.node_id}")
            if not plan.allowed:
                return SequencePlan(False, "step_rejected", i, plan.reason,
                                    applied, tuple(steps), before,
                                    _components_tuple(sim))
            try:
                sim.retire(plan.node_id)
            except ValueError as exc:
                return SequencePlan(False, "conflict", i, str(exc), applied,
                                    tuple(steps), before, _components_tuple(sim))
            applied += 1
        else:
            steps.append(f"unsupported:{type(plan).__name__}")
            return SequencePlan(False, "unsupported_step", i,
                                type(plan).__name__, applied, tuple(steps),
                                before, _components_tuple(sim))
    return SequencePlan(True, "ok", -1, "", applied, tuple(steps), before,
                        _components_tuple(sim))
