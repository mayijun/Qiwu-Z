"""模态 / 参考注册表（DEV §2.2.124.2、§2.2.141；纯 bookkeeping，未接训练）。

动态接入、退役与故障隔离需要一个可版本化的注册表：节点是模态类型/实例，
边是数据支持（配对 / 同步 / 冻结教师 / 冻结动力学），参考是带版本与失效
模式的锚。本模块只记录与检查不变量，**不参与前向、不复制帧矩阵、不估计
故障率或相关性**；`f_max` 与 `rho` 必须由外部校准后传入。

三条 fail-closed 条件的计数依据是 Lean `ReferenceMajority`：
`majority_unique`（严格多数至多一个值）、`tie_witness`（`R = 2f` 可平局）、
`majority_all_of_const`（共模全错 ⇒ 错值是多数）。

`f_max` 必须是**原始故障计数**的上界；`rho` 只用于共模严重性守卫。
不能用设计效应 `R_eff` 顶替原始计数：`R_eff > 2f_max` 通过而
`R <= 2f_max` 时，`2f_max` 守卫对真实票数失效（DEV §2.2.124.2 / v32）。

默认不被训练入口调用；`MultimodalJEPA` 不依赖本模块。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Mapping, Tuple

MODALITY_KINDS = ("sensor", "actuator")
SUPPORT_KINDS = ("paired", "sync", "teacher", "dynamics")
REFERENCE_FAILURE_MODES = ("independent", "common_mode")


@dataclass
class Modality:
    name: str
    instance: str = "0"
    version: str = "1"
    kind: str = "sensor"
    retired: bool = False

    @property
    def node_id(self) -> str:
        return f"{self.name}#{self.instance}"


@dataclass
class Edge:
    a: str
    b: str
    support: str
    evidence_version: str = ""


@dataclass
class Reference:
    name: str
    version: str
    frozen: bool = True
    failure_mode: str = "independent"
    agree: float = 1.0

    @property
    def certified(self) -> bool:
        return self.frozen and self.failure_mode == "independent"


def majority_decision(votes: Dict[str, int], f_max: int,
                      rho: float, rho_max: float = 0.5) -> dict:
    """严格多数判定（Lean `ReferenceMajority`），三条件任一命中即 abstain。

    `f_max` 必须是**原始计数**上界（`cantelli` 校准模式的输出）；
    `rho` 只做共模守卫。把 `R_eff` 与原始票数混用会绕过 `n <= 2f_max`
    （例如 R=50、f_max=3 时 35:15 仍被判为认证，DEV §2.2.124.2 / v32）。
    """
    n = int(sum(votes.values()))
    reasons: List[str] = []
    if n <= 2 * int(f_max):
        reasons.append("certified_refs_not_gt_2f")
    if float(rho) > float(rho_max):
        reasons.append("reference_correlation")
    winners = [v for v, c in votes.items() if 2 * int(c) > n]
    if len(winners) != 1:
        reasons.append("no_strict_majority")
    accept = not reasons
    return {"accept": accept, "value": winners[0] if accept else None,
            "reasons": reasons, "n": n}


def certify_agreement(votes: Dict[str, int], f_max: int,
                      rho: float = 0.0, rho_max: float = 0.5) -> dict:
    """帧认证：只有严格多数的值是 ``"agree"`` 才算通过。

    `majority_decision` 回答"哪个值获胜"；认证问的是"agree 是否获胜"，
    所以 ``value == "disagree"`` 的多数同样意味着**不认证**。
    """
    out = majority_decision(votes, f_max, rho, rho_max)
    out["certified"] = bool(out["accept"] and out["value"] == "agree")
    return out


@dataclass(frozen=True)
class FrameCertificate:
    """一次帧认证的可审计结果：绑定票数、校准量、α、版本、锚与**帧身份**。

    `accepted` 同时要求认证通过**且**校准本身可认证（`calib.certifiable`）；
    未认证的票不能因为"多数是 agree"就放行（fail-closed）。

    `frame_version` 是这张证书所认证的**帧身份**（例如冻结 `F` 的版本或
    通道/工装标识）。两张证书只有在帧身份相同时才能互相替换：热备接管
    换的是参考集而不是帧（§2.2.141、§2.2.124.2 / v41）。

    `registry_epoch` 可选地绑定签发表（`ModalityRegistry.epoch`）：锚只是
    节点 id，跨注册表重建且 id/帧身份都没变时，旧证书会被 `covers()` 接受；
    绑定世代后计划比对不一致即拒绝（v109）。空串=未绑定（旧行为）。

    `node_versions` 绑定**被认证的节点版本**（v114）：`epoch` 是整表粒度，
    局部升级（只换一个节点的编码器/适配器版本、`epoch` 不变）它看不见。绑定后
    `version_mismatches()` 能给出哪些锚的版本已变；空=未绑定（旧行为）。
    """

    accepted: bool
    reasons: Tuple[str, ...]
    votes: Tuple[Tuple[str, int], ...]
    f_max: int
    rho: float
    alpha: float
    n_cal: int
    n_refs: int
    dependence: str
    reference_version: str
    anchors: Tuple[str, ...]
    frame_version: str = ""
    has_evidence: bool = False
    registry_epoch: str = ""
    node_versions: Tuple[Tuple[str, str], ...] = ()

    def covers(self, anchors: Iterable[str]) -> bool:
        """证书是否覆盖给定锚集（用于桥接接入的锚一致性检查）。"""
        return set(anchors) <= set(self.anchors)

    def version_mismatches(self, versions: Mapping[str, str]) -> Tuple[str, ...]:
        """绑定版本与当前不一致的节点；空绑定（旧证书）返回空。

        `versions` 是当前注册表的 `node_id -> version`；缺失视为不一致——
        节点消失同样使它的帧证据失效。
        """
        if not self.node_versions:
            return ()
        return tuple(sorted(n for n, v in self.node_versions
                            if versions.get(n) != v))


def certify_frame(votes: Dict[str, int], calib, *, anchors: Iterable[str],
                  reference_version: str = "", frame_version: str = "",
                  rho_max: float = 0.5, evidence=None,
                  consistency=None, registry_epoch: str = "",
                  node_versions: Mapping[str, str] | None = None) -> FrameCertificate:
    """把帧认证封成证书；`calib` 是 `reference_calibration.FmaxCalibration`。

    `node_versions`（v114）绑定被认证节点的版本；只能绑定本证书锚内的节点，
    否则 `ValueError`（给锚外节点绑版本没有意义，只会误导审计）。
    """
    anchors = tuple(sorted(anchors))
    bound: Tuple[Tuple[str, str], ...] = ()
    if node_versions:
        extra = set(map(str, node_versions)) - set(anchors)
        if extra:
            raise ValueError(
                f"modality: node_versions 含锚外节点 {sorted(extra)}")
        bound = tuple(sorted((str(k), str(v)) for k, v in node_versions.items()))
    out = certify_agreement(votes, calib.f_max, calib.rho, rho_max)
    reasons = list(out["reasons"])
    if not calib.certifiable:
        reasons.append("calibration_not_certifiable")
    # v71 证据门：票数只证明"参考相互一致"，不证明"帧可辨识"；给出
    # `FrameEstimate` 时必须同时过它的 ok 判据（满秩 + 病态方向数 ≤1）。
    if evidence is not None and not getattr(evidence, "ok", False):
        reasons.append("frame_evidence_rejected")
    # v72 一致性门：环定位若给出"检出但歧义"，或唯一嫌疑落在本证书的锚上，
    # 一律 fail-closed（歧义 = 不知道坏在哪，不能当成证据）。
    if consistency is not None and getattr(consistency, "detected", False):
        if getattr(consistency, "ambiguous", True):
            reasons.append("frame_consistency_ambiguous")
        else:
            blamed = {tuple(e) for e in getattr(consistency, "suspects", ())}
            anchors_sorted = sorted(anchors)
            if any(set(e) <= set(tuple(anchors_sorted)) for e in blamed):
                reasons.append("frame_inconsistent")
    return FrameCertificate(
        accepted=bool(out["certified"] and calib.certifiable
                      and (evidence is None or getattr(evidence, "ok", False))
                      and not reasons),
        reasons=tuple(reasons),
        votes=tuple(sorted((str(k), int(v)) for k, v in votes.items())),
        f_max=int(calib.f_max), rho=float(calib.rho), alpha=float(calib.alpha),
        n_cal=int(calib.n_cal), n_refs=int(calib.n_refs),
        dependence=str(calib.dependence),
        reference_version=str(reference_version),
        anchors=anchors,
        frame_version=str(frame_version),
        has_evidence=evidence is not None,
        registry_epoch=str(registry_epoch),
        node_versions=bound)


@dataclass
class GateRecord:
    """一次 (备用, 帧版本) 上的门禁记录：判定、已记拒绝数、预提交上限。

    v50：判定绑定后如果**永不解除**，备用池会随切换次数单调缩小——好备被
    误拒（$\delta$）一次就永久出局。所以上限必须**预先声明**：`max_rejects=1`
    是吸收态（v49），`max_rejects=R` 表示承诺每次只用 $\beta/R,\delta/R$
    的预算重试，总花费仍 $\le\beta,\delta$（v50：$n=2$、$S=20$ 时吸收态
    3.7% 的生命周期失去备用，$R=3$ 拆预算回到 1.3%，代价 +18% 证据量）。
    只有 `coupled` 计入拒绝数；`independent`（接管成功）不消耗该上限。
    """

    verdict: str = ""
    rejects: int = 0
    max_rejects: int = 1


class ModalityRegistry:
    """节点 / 边 / 参考的版本化注册表，只做不变量检查。

    `epoch` 是这张表的**世代标识**（例如重建时用的 ckpt 摘要或运维批次）。
    证书/适配器证据可选地绑定它（`registry_epoch`），三个计划在绑定时比对：
    同一批 id 在换 ckpt 后重建、`frame_version` 又没变时，旧证书不会被静默接受。
    默认空串表示"未绑定"，保持旧行为。
    """

    def __init__(self, epoch: str = "") -> None:
        self.epoch = str(epoch)
        self._nodes: Dict[str, Modality] = {}
        self._edges: Dict[Tuple[str, str], Edge] = {}
        self._refs: Dict[str, Reference] = {}
        self._gate_records: Dict[Tuple[str, str], GateRecord] = {}

    # —— 模态 ——
    def _require_node(self, node_id: str) -> Modality:
        if node_id not in self._nodes:
            raise ValueError(f"modality: {node_id} 未注册")
        return self._nodes[node_id]

    def _require_ref(self, name: str) -> Reference:
        if name not in self._refs:
            raise ValueError(f"modality: 参考 {name} 未注册")
        return self._refs[name]

    def node(self, node_id: str) -> Modality:
        """按 id 取节点（未注册则报错）。"""
        return self._require_node(node_id)

    def has(self, node_id: str) -> bool:
        return node_id in self._nodes

    def is_retired(self, node_id: str) -> bool:
        return self._require_node(node_id).retired

    def add_modality(self, name: str, instance: str = "0", version: str = "1",
                     kind: str = "sensor") -> str:
        if kind not in MODALITY_KINDS:
            raise ValueError(f"modality: kind 必须是 {MODALITY_KINDS}，收到 {kind!r}")
        node = Modality(name=name, instance=instance, version=version, kind=kind)
        if node.node_id in self._nodes:
            raise ValueError(f"modality: {node.node_id} 已注册")
        self._nodes[node.node_id] = node
        return node.node_id

    def retire(self, node_id: str) -> None:
        node = self._require_node(node_id)
        node.retired = True
        self._edges = {k: v for k, v in self._edges.items()
                       if node_id not in k}

    def active_nodes(self) -> List[str]:
        return sorted(k for k, v in self._nodes.items() if not v.retired)

    # —— 边 ——
    def add_edge(self, a: str, b: str, support: str,
                 evidence_version: str = "") -> None:
        if support not in SUPPORT_KINDS:
            raise ValueError(f"modality: support 必须是 {SUPPORT_KINDS}，收到 {support!r}")
        if a == b:
            raise ValueError("modality: 边不能自连")
        for node_id in (a, b):
            node = self._require_node(node_id)
            if node.retired:
                raise ValueError(f"modality: {node_id} 已退役，不能加边")
        key = tuple(sorted((a, b)))
        if key in self._edges:
            raise ValueError(f"modality: 边 {key} 已存在")
        if support == "dynamics" and not evidence_version:
            raise ValueError(
                "modality: dynamics 边必须带冻结 F 的 evidence_version"
                "（§2.2.123 要求 F 冻结/版本化）")
        self._edges[key] = Edge(a=key[0], b=key[1], support=support,
                                evidence_version=evidence_version)

    def edges(self) -> List[Edge]:
        return list(self._edges.values())

    # —— 连通分量与帧秩 ——
    def components(self) -> List[List[str]]:
        nodes = self.active_nodes()
        parent = {n: n for n in nodes}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for (a, b) in self._edges:
            if a in parent and b in parent:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
        groups: Dict[str, List[str]] = {}
        for n in nodes:
            groups.setdefault(find(n), []).append(n)
        return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])

    def frame_rank(self, component: Iterable[str]) -> int:
        """一个连通分量的相对帧秩 = K−1（共同旋转不可观测，§2.2.141）。"""
        return max(len(list(component)) - 1, 0)

    def uncalibrated(self) -> List[List[str]]:
        """没有数据支持边的单节点分量：只能标 `uncalibrated`。"""
        return [g for g in self.components() if len(g) == 1]

    # —— 参考 ——
    def add_reference(self, name: str, version: str, frozen: bool = True,
                      failure_mode: str = "independent", agree: float = 1.0) -> None:
        if failure_mode not in REFERENCE_FAILURE_MODES:
            raise ValueError(
                f"modality: failure_mode 必须是 {REFERENCE_FAILURE_MODES}，"
                f"收到 {failure_mode!r}")
        if name in self._refs:
            raise ValueError(f"modality: 参考 {name} 已存在（版本用 set_reference_version）")
        self._refs[name] = Reference(name=name, version=version, frozen=frozen,
                                     failure_mode=failure_mode, agree=float(agree))

    def set_reference_version(self, name: str, version: str) -> None:
        self._require_ref(name).version = version

    def certified_references(self) -> List[Reference]:
        return [r for r in self._refs.values() if r.certified]

    # —— 决策 ——
    def majority_decision(self, votes: Dict[str, int], f_max: int,
                          rho: float, rho_max: float = 0.5) -> dict:
        """在**已认证**参考的投票上做严格多数判定（Lean `ReferenceMajority`）。

        `votes` 只应统计 `certified_references()` 的票；`f_max` 是允许的故障
        参考数上界，`rho` 是参考间相关性估计。返回 `accept`/`value`/`reasons`；
        任一 fail-closed 条件命中都 `accept=False`（abstain，不取最大票数）。
        """
        return majority_decision(votes, f_max, rho, rho_max)

    # —— 切换判定绑定（v49 / v50） ——
    def set_gate_budget(self, node_id: str, frame_version: str,
                        max_rejects: int) -> None:
        """预先声明该 (备用, 帧版本) 允许的**拒绝次数上限**（默认 1 = 吸收态）。

        v50：吸收态保证安全但会让备用池随切换次数缩小；允许重试就必须预先
        提交预算（每次 $\beta/R,\delta/R$），因此上限必须在**第一次尝试前**
        声明，不能事后放宽。已记拒绝数已超过新上限时报错。
        """
        if int(max_rejects) < 1:
            raise ValueError(
                f"modality: max_rejects 必须 >= 1，收到 {max_rejects}")
        if not str(frame_version):
            raise ValueError("modality: 门禁预算必须绑定非空 frame_version")
        key = (str(node_id), str(frame_version))
        cur = self._gate_records.get(key, GateRecord())
        if int(max_rejects) < cur.rejects:
            raise ValueError(
                f"modality: 已记 {cur.rejects} 次拒绝，上限不能再降到 {max_rejects}")
        self._gate_records[key] = GateRecord(
            verdict=cur.verdict, rejects=cur.rejects,
            max_rejects=int(max_rejects))

    def set_gate_verdict(self, node_id: str, frame_version: str,
                         verdict: str) -> None:
        """把切换门禁的判定绑定到 `(备用节点, 帧版本)`。

        v49：同一备用换新门禁重掷会把误放率从单次 ~0.3% 抬到 34%，所以判定
        必须持久化；`verdict` 只允许 `"independent"` / `"coupled"`。只有
        `coupled` 计入拒绝数；超过 `max_rejects` 说明调用方绕过了预算（v50），
        直接报错。
        """
        if verdict not in ("independent", "coupled"):
            raise ValueError(
                f"modality: verdict 必须是 independent/coupled，收到 {verdict!r}")
        if not str(frame_version):
            raise ValueError("modality: 门禁判定必须绑定非空 frame_version")
        key = (str(node_id), str(frame_version))
        cur = self._gate_records.get(key, GateRecord())
        rejects = cur.rejects + (1 if verdict == "coupled" else 0)
        if rejects > cur.max_rejects:
            raise ValueError(
                f"modality: {key} 的拒绝次数已用尽"
                f"（{cur.rejects}/{cur.max_rejects}），需先声明更大预算")
        self._gate_records[key] = GateRecord(
            verdict=verdict, rejects=rejects,
            max_rejects=cur.max_rejects)

    def gate_verdict(self, node_id: str, frame_version: str) -> str:
        """返回已绑定的判定（无记录时为空串）。"""
        return self.gate_record(node_id, frame_version).verdict

    def gate_record(self, node_id: str, frame_version: str) -> GateRecord:
        """返回完整门禁记录（无记录时是吸收态默认值）。"""
        return self._gate_records.get((str(node_id), str(frame_version)),
                                      GateRecord())

    # —— 序列化 ——
    def to_dict(self) -> dict:
        return {
            "format": "modality-registry/v1",
            "epoch": self.epoch,
            "nodes": [asdict(n) for n in self._nodes.values()],
            "edges": [asdict(e) for e in self._edges.values()],
            "references": [asdict(r) for r in self._refs.values()],
            "gate_verdicts": [
                {"node": n, "frame_version": f, "verdict": r.verdict,
                 "rejects": r.rejects, "max_rejects": r.max_rejects}
                for (n, f), r in sorted(self._gate_records.items())],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModalityRegistry":
        if data.get("format") != "modality-registry/v1":
            raise ValueError(f"modality: 未知格式 {data.get('format')!r}")
        # v115：epoch 必须随表持久化。丢了它，忠实保存/重载后所有绑定世代的
        # 证书都会被拒（可用性），而"忘记重设"的表又会让 v109 的保护静默失效。
        reg = cls(epoch=str(data.get("epoch", "")))
        for n in data.get("nodes", []):
            node = Modality(**n)
            reg._nodes[node.node_id] = node
        for e in data.get("edges", []):
            edge = Edge(**e)
            reg._edges[tuple(sorted((edge.a, edge.b)))] = edge
        for r in data.get("references", []):
            ref = Reference(**r)
            reg._refs[ref.name] = ref
        for g in data.get("gate_verdicts", []):
            reg._gate_records[(g["node"], g["frame_version"])] = GateRecord(
                verdict=g.get("verdict", ""),
                rejects=int(g.get("rejects", 1 if g.get("verdict") == "coupled" else 0)),
                max_rejects=int(g.get("max_rejects", 1)))
        return reg
