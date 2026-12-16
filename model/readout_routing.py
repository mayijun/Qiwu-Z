"""读出作用域的路由闸门：`private_until_frame` 必须可执行（DEV §2.2.141.5）。

`plan_semantic_attach` 只把"新模态读出必须私有"写成一个**标签**
（`AttachPlan.readout_policy="private_until_frame"`），`plan_promote` 只把作废的
私有读出名进 `stale_readouts`。两者都是**预演**：没有任何东西阻止调用方拿着私有
读出当共享读出用。而 v107 实测"只换坐标不换读出"的误差是地板（.053）的 **29×**
（1.51–1.55）——这不是调参能压下去的偏差，而是帧缺口在标签空间里的再现。

本模块把那条边界落成可执行状态机：

- **绑定**：每个节点最多一个有效读出 `(readout_id, scope, frame_version,
  registry_epoch)`；`scope` 只有 `private` / `shared` 两种。
- **共享读**：`route(node, "shared")` 只对 `scope="shared"` 且帧身份与当前共享帧
  一致、世代一致、未被作废的绑定放行；任何一条不满足都 fail-closed。
- **私有读**：`route(node, "private")` 只对 `scope="private"` 的绑定放行；提升后
  节点只剩共享读，再要私有读是 `shared_readout_not_private`（旧私有读出已作废）。
- **批量读**：`route_batch(nodes, "shared")` 只要有一个节点不合格就**整批拒绝**
  （`blocked` 列出全部不合格节点）——部分聚合会把两套坐标系的读出静默混合。

为什么必须是**结构**拦截而不是容差（推导见 §2.2.141.5）：设节点 $k$ 的私有读出
$W$ 是在它的私有坐标 $z_k=R_kZ$ 上拟合的，即 $Wz_k\\approx y$。直接把它用在共享
坐标上得 $WZ=WR_k^{-1}z_k\\approx R_k^{-1}y$，误差就是
$\\|(R_k^{-1}-I)y\\|$。$R_k$ 正交时
$\\|R_k^{\\top}y-y\\|^2=2\\|y\\|^2-2\\langle y,R_ky\\rangle$；跨半帧差 $\\sqrt2$ 正是
$\\langle y,R_ky\\rangle\\approx0$，故相对误差 $\\approx\\sqrt2$——与 v101/v102 的帧缺口
同源，读出端再怎么重拟合也消不掉。

边界：本模块只做**访问控制**（不计算任何统计、不改前向、不写注册表）；它不判断
读出质量，也不替代证书——"这个绑定是否合法"仍由 `modality_registry` /
`modality_access` 的计划回答，这里只回答"给定绑定，这次读能不能发生"。
v134 起另加 `route_with_claim`（证据见 v133）：它只比较**声明字符串**与绑定字符串，不计算任何分数；
判帧与二段归位验证在模块外完成，这里只负责"声明不全/与绑定不符就 fail-closed"。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

SCOPES = ("private", "shared")


@dataclass(frozen=True)
class ReadoutBinding:
    """一个节点的读出归属：作用域、帧身份与世代。"""
    node: str
    readout_id: str
    scope: str
    frame_version: str = ""      # shared 必填：该读出在哪个共享帧上拟合
    registry_epoch: str = ""     # v109：空串=未绑定（保持旧行为）
    preprocessing: str = ""      # v134：该读出拟合时的预处理协议（如 nomask/masked）
    tap: str = ""                # v134：该读出消费的特征层（如 image_final_mean）


@dataclass(frozen=True)
class FrameClaim:
    """一条特征行声明的身份（v134；证据 §2.2.124.19/v133）：帧 + 预处理协议 + tap。

    三者缺一即不可验证，必须 fail-closed。`source="evidence"` 表示该身份由判帧
    推断而来——v132 已证开放集判帧只识破一半，因此这种来源必须 `verified=True`
    （即通过 v125 的二段归位验证）才允许使用声明式读取之外的路径。
    """
    frame_version: str = ""
    preprocessing: str = ""
    tap: str = ""
    source: str = "declared"
    verified: bool = False


@dataclass(frozen=True)
class RouteDecision:
    """一次读请求的判定；`blocked` 只在批量读时非空。"""
    allowed: bool
    reason: str
    node: str = ""
    readout_id: str = ""
    scope: str = ""
    frame_version: str = ""
    blocked: Tuple[str, ...] = ()


class ReadoutRouter:
    """作用域路由闸门（只读状态机；调用方在计划放行后写绑定）。

    `frame_version` 是**当前**共享帧身份：节点绑定里的帧身份与它不一致，说明
    读出是在旧帧上拟合的（v41：帧身份不可互换；v107：换帧后旧读出误差 1.35，
    重拟合才回到 .05），必须重拟合后重新绑定，不能继续读。
    """

    def __init__(self, *, registry_epoch: str = "",
                 frame_version: str = "") -> None:
        self.registry_epoch = str(registry_epoch)
        self.frame_version = str(frame_version)
        self._bindings: Dict[str, ReadoutBinding] = {}
        self._stale: Dict[str, Tuple[str, ...]] = {}
        self._retired: set[str] = set()

    # ---- 写侧（只由计划放行后调用） ----

    def bind(self, node: str, readout_id: str, scope: str, *,
             frame_version: str = "",
             registry_epoch: str | None = None,
             preprocessing: str = "",
             tap: str = "") -> ReadoutBinding:
        """登记一个绑定。`registry_epoch=None` 取路由器当前世代。"""
        if scope not in SCOPES:
            raise ValueError(f"readout: scope 必须是 {SCOPES}，收到 {scope!r}")
        if not readout_id:
            raise ValueError("readout: readout_id 不能为空")
        epoch = self.registry_epoch if registry_epoch is None else str(registry_epoch)
        if str(node) in self._retired:
            raise ValueError(f"readout: {node} 已退役，不能重新绑定")
        binding = ReadoutBinding(node=str(node), readout_id=str(readout_id),
                                 scope=scope, frame_version=str(frame_version),
                                 registry_epoch=epoch,
                                 preprocessing=str(preprocessing),
                                 tap=str(tap))
        self._bindings[binding.node] = binding
        return binding

    def apply_attach(self, plan, readout_id: str) -> ReadoutBinding:
        """按 `AttachPlan` 登记私有读出（v103：`private_until_frame`）。

        计划未放行、或策略不是私有，说明调用方在错误的位置写绑定——直接报错，
        不做"尽量登记"。
        """
        if not getattr(plan, "allowed", False):
            raise ValueError(f"readout: 接入计划未放行（{plan.reason}）")
        policy = getattr(plan, "readout_policy", "")
        if policy != "private_until_frame":
            raise ValueError(f"readout: 接入策略不是 private_until_frame（{policy!r}）")
        return self.bind(plan.node_id, readout_id, "private")

    def apply_promote(self, plan, readout_id: str) -> ReadoutBinding:
        """按 `PromotePlan` 把节点改绑到共享读出，并作废旧私有读出（v106/v107）。

        提升后旧私有读出必须立刻失效：它的坐标是提升前的私有坐标，继续读就是
        v107 实测的 29× 地板。
        """
        if not getattr(plan, "allowed", False):
            raise ValueError(f"readout: 提升计划未放行（{plan.reason}）")
        node = str(plan.node_id)
        stale = tuple(str(x) for x in getattr(plan, "stale_readouts", ()) if str(x))
        if node in stale:
            old = self._bindings.get(node)
            if old is not None and old.readout_id:
                self._stale[node] = self._stale.get(node, ()) + (old.readout_id,)
        return self.bind(node, readout_id, "shared",
                         frame_version=plan.frame_version)

    def retire(self, node: str) -> None:
        """退役节点：之后任何读都拒绝（`retired_node`）。"""
        self._retired.add(str(node))

    # ---- 读侧 ----

    def binding(self, node: str) -> ReadoutBinding | None:
        return self._bindings.get(str(node))

    def stale_readouts(self, node: str) -> Tuple[str, ...]:
        return self._stale.get(str(node), ())

    def route(self, node: str, want: str = "shared") -> RouteDecision:
        """单个节点的读判定。`want` 只能取 `private` / `shared`。"""
        if want not in SCOPES:
            raise ValueError(f"readout: want 必须是 {SCOPES}，收到 {want!r}")
        node = str(node)
        if node in self._retired:
            return RouteDecision(False, "retired_node", node)
        b = self._bindings.get(node)
        if b is None:
            return RouteDecision(False, "unknown_node", node)
        if b.readout_id in self._stale.get(node, ()):
            return RouteDecision(False, "stale_readout", node, b.readout_id, b.scope,
                                 b.frame_version)
        if b.registry_epoch and b.registry_epoch != self.registry_epoch:
            return RouteDecision(False, "registry_epoch_mismatch", node, b.readout_id,
                                 b.scope, b.frame_version)
        if want == "private":
            if b.scope != "private":
                return RouteDecision(False, "shared_readout_not_private", node,
                                     b.readout_id, b.scope, b.frame_version)
            return RouteDecision(True, "ok", node, b.readout_id, b.scope,
                                 b.frame_version)
        if b.scope != "shared":
            return RouteDecision(False, "private_scope_blocked", node, b.readout_id,
                                 b.scope, b.frame_version)
        if not b.frame_version:
            return RouteDecision(False, "missing_frame_version", node, b.readout_id,
                                 b.scope, b.frame_version)
        if b.frame_version != self.frame_version:
            return RouteDecision(False, "frame_version_mismatch", node, b.readout_id,
                                 b.scope, b.frame_version)
        return RouteDecision(True, "ok", node, b.readout_id, b.scope, b.frame_version)

    def route_batch(self, nodes: Iterable[str], want: str = "shared") -> RouteDecision:
        """批量读：任一节点不合格即整批拒绝（禁止部分聚合两套坐标系）。"""
        decisions = [self.route(n, want) for n in nodes]
        if not decisions:
            return RouteDecision(False, "empty_batch")
        bad = [d for d in decisions if not d.allowed]
        if bad:
            return RouteDecision(False, bad[0].reason, "", "", want, "",
                                 tuple(d.node for d in bad))
        return RouteDecision(True, "ok", "", "", want, self.frame_version, ())

    def route_with_claim(self, node: str, claim: FrameClaim,
                         want: str = "shared") -> RouteDecision:
        """带身份声明的读判定：声明必须覆盖帧、预处理协议与 tap（v134）。

        先走 `route`（作用域/世代/帧/作废全部照旧），再验证声明与绑定是否一致。
        任何一项缺失或不等都 fail-closed——v133 实测"声明帧正确、预处理协议不同"
        的批 top1 从 .0977 掉到 .0049，而分数验证只识破一半（.494），所以这里
        不允许"验证不了就放行"。
        """
        base = self.route(node, want)
        if not base.allowed:
            return base
        b = self._bindings[str(node)]
        if not (claim.frame_version and claim.preprocessing and claim.tap):
            return RouteDecision(False, "frame_claim_incomplete", node, b.readout_id,
                                 b.scope, b.frame_version)
        if not (b.preprocessing and b.tap):
            return RouteDecision(False, "binding_undeclared", node, b.readout_id,
                                 b.scope, b.frame_version)
        if claim.source == "evidence" and not claim.verified:
            return RouteDecision(False, "frame_claim_unverified", node, b.readout_id,
                                 b.scope, b.frame_version)
        if claim.frame_version != b.frame_version:
            return RouteDecision(False, "frame_claim_mismatch", node, b.readout_id,
                                 b.scope, b.frame_version)
        if claim.preprocessing != b.preprocessing:
            return RouteDecision(False, "preprocessing_claim_mismatch", node,
                                 b.readout_id, b.scope, b.frame_version)
        if claim.tap != b.tap:
            return RouteDecision(False, "tap_claim_mismatch", node, b.readout_id,
                                 b.scope, b.frame_version)
        return RouteDecision(True, "ok", node, b.readout_id, b.scope, b.frame_version)
