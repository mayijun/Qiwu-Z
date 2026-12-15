r"""跨边定帧的环一致性与单边故障定位（框架能力「多模态定帧」，DEV §2.2.141）。

只断言代数不变量：一致时环积为 1、单边故障把环积精确抬成故障本身、
全局重定帧不改变任何残差、树结构无环因此不可检测、单环只能检出而定位需要
冗余环的交集。

对应证据：Lean ``GaugeCycle.edge_invariant`` / ``cycle_shift``、v66
（检测/定位随冗余环数变化）。
"""

from __future__ import annotations

import math

import pytest
import torch

from model.frame_consistency import (
    check_cycles,
    cycle_residual,
    frames_to_edges,
    independent_cycles,
    localize,
)


def _orth(d, g):
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return q


def _rot_z(d, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    m = torch.eye(d, dtype=torch.float64)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def _world(names, d=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: _orth(d, g) for n in names}


def test_consistent_frames_have_zero_cycles():
    frames = _world("abc")
    edges = frames_to_edges(frames)
    assert cycle_residual(edges, ("a", "b", "c")) < 1e-12
    checks = check_cycles(edges, [("a", "b", "c")])
    assert checks[0].ok and checks[0].residual < 1e-12
    # 反向环同残差（环积取转置，范数不变）
    assert cycle_residual(edges, ("a", "c", "b")) < 1e-12


def test_single_edge_fault_shifts_cycle_exactly():
    frames = _world("abc")
    edges = frames_to_edges(frames)
    c = _rot_z(3, 10.0)
    bad = dict(edges)
    bad[("a", "b")] = c @ edges[("a", "b")]
    expected = float(torch.linalg.matrix_norm(c - torch.eye(3, dtype=torch.float64)))
    assert cycle_residual(bad, ("a", "b", "c")) == pytest.approx(expected, rel=1e-9)
    assert not check_cycles(bad, [("a", "b", "c")], tol=1e-2)[0].ok


def test_gauge_change_leaves_residuals_invariant():
    frames = _world("abc")
    edges = frames_to_edges(frames)
    c = _rot_z(3, 7.0)
    bad = dict(edges)
    bad[("a", "b")] = _rot_z(3, 12.0) @ edges[("a", "b")]
    before = cycle_residual(bad, ("a", "b", "c"))
    gauged = {k: (c @ f) for k, f in frames.items()}
    edges2 = frames_to_edges(gauged)
    edges2[("a", "b")] = _rot_z(3, 12.0) @ edges2[("a", "b")]
    assert cycle_residual(edges2, ("a", "b", "c")) == pytest.approx(before, rel=1e-9)


def test_one_cycle_detects_but_cannot_localize():
    frames = _world("abc")
    edges = frames_to_edges(frames)
    bad = dict(edges)
    bad[("a", "b")] = _rot_z(3, 15.0) @ edges[("a", "b")]
    loc = localize(bad, [("a", "b", "c")], tol=1e-2)
    assert loc.detected and loc.ambiguous and loc.bad_cycles == 1
    assert len(loc.suspects) == 3


def test_two_cycles_localize_the_shared_edge():
    frames = _world("abcd")
    edges = frames_to_edges(frames)
    edges.pop(("c", "d"))                       # 5 条边、2 个独立环
    assert independent_cycles(4, 5) == 2
    cycles = [("a", "b", "c"), ("a", "b", "d")]
    bad = dict(edges)
    bad[("a", "b")] = _rot_z(3, 5.0) @ edges[("a", "b")]
    loc = localize(bad, cycles, tol=1e-2)
    assert loc.detected and not loc.ambiguous and loc.bad_cycles == 2
    assert loc.suspects == (("a", "b"),)
    # 故障在只属于一个环的边上 ⇒ 仍不可定位
    bad2 = dict(edges)
    bad2[("b", "c")] = _rot_z(3, 5.0) @ edges[("b", "c")]
    loc2 = localize(bad2, cycles, tol=1e-2)
    assert loc2.detected and loc2.ambiguous and loc2.bad_cycles == 1


def test_tree_has_no_cycle_to_check():
    frames = _world("abc")
    edges = frames_to_edges(frames)
    edges.pop(("a", "c"))                       # 树：2 条边
    assert independent_cycles(3, 2) == 0
    assert check_cycles(edges, []) == ()
    loc = localize(edges, [], tol=1e-2)
    assert not loc.detected and loc.bad_cycles == 0
    with pytest.raises(KeyError):
        cycle_residual(edges, ("a", "b", "c"))
    with pytest.raises(ValueError):
        cycle_residual(edges, ("a", "b"))
    with pytest.raises(ValueError):
        independent_cycles(0, 0)


def _star_edges(faults=(), d=3, seed=0):
    frames = _world("01234", d=d, seed=seed)
    all_edges = frames_to_edges(frames)
    keep = [("0", "1"), ("0", "2"), ("0", "3"), ("0", "4"),
            ("1", "2"), ("2", "3"), ("3", "4")]
    edges = {k: all_edges[k] for k in keep}
    for f in faults:
        edges[f] = _rot_z(d, 10.0) @ edges[f]
    return edges


def test_two_faults_can_be_aliased_by_a_single_edge():
    # 故障 (0,1) 与 (2,3)：坏环 c1=(0,1,2)、c2=(0,2,3) 的公共边是 (0,2)
    # ⇒ 交集给出"单条 (0,2)"这个**自信但错误**的结论（别名）
    edges = _star_edges(faults=[("0", "1"), ("2", "3")])
    cycles = [("0", "1", "2"), ("0", "2", "3"), ("0", "3", "4")]
    inter = localize(edges, cycles, tol=1e-2)
    assert inter.detected and not inter.ambiguous
    assert inter.suspects == (("0", "2"),)
    hs = localize(edges, cycles, tol=1e-2, mode="hitting_set")
    assert not hs.ambiguous and hs.suspects == (("0", "2"),)


def test_disjoint_cycles_give_multiple_min_hitting_sets():
    edges = _star_edges(faults=[("1", "2"), ("3", "4")])
    cycles = [("0", "1", "2"), ("0", "2", "3"), ("0", "3", "4")]
    inter = localize(edges, cycles, tol=1e-2)
    assert inter.detected and inter.ambiguous and inter.suspects == ()
    hs = localize(edges, cycles, tol=1e-2, mode="hitting_set")
    assert hs.detected and hs.ambiguous and len(hs.solutions) > 1
    assert len(hs.suspects) > 2


def test_single_fault_hitting_set_matches_intersection():
    edges = _star_edges(faults=[("0", "2")])
    cycles = [("0", "1", "2"), ("0", "2", "3"), ("0", "3", "4")]
    a = localize(edges, cycles, tol=1e-2)
    b = localize(edges, cycles, tol=1e-2, mode="hitting_set")
    assert a.suspects == b.suspects == (("0", "2"),)
    assert not a.ambiguous and not b.ambiguous


def _star_edges(faults=(), d=3, seed=0):
    frames = _world("01234", d=d, seed=seed)
    all_edges = frames_to_edges(frames)
    keep = [("0", "1"), ("0", "2"), ("0", "3"), ("0", "4"),
            ("1", "2"), ("2", "3"), ("3", "4")]
    edges = {k: all_edges[k] for k in keep}
    for f in faults:
        edges[f] = _rot_z(d, 10.0) @ edges[f]
    return edges


def test_two_faults_can_be_aliased_by_a_single_edge():
    # 故障 (0,1) 与 (2,3)：坏环 c1=(0,1,2)、c2=(0,2,3) 的公共边是 (0,2)
    # ⇒ 交集给出"单条 (0,2)"这个**自信但错误**的结论（别名）
    edges = _star_edges(faults=[("0", "1"), ("2", "3")])
    cycles = [("0", "1", "2"), ("0", "2", "3"), ("0", "3", "4")]
    inter = localize(edges, cycles, tol=1e-2)
    assert inter.detected and not inter.ambiguous
    assert inter.suspects == (("0", "2"),)
    hs = localize(edges, cycles, tol=1e-2, mode="hitting_set")
    assert not hs.ambiguous and hs.suspects == (("0", "2"),)


def test_disjoint_cycles_give_multiple_min_hitting_sets():
    edges = _star_edges(faults=[("1", "2"), ("3", "4")])
    cycles = [("0", "1", "2"), ("0", "2", "3"), ("0", "3", "4")]
    inter = localize(edges, cycles, tol=1e-2)
    assert inter.detected and inter.ambiguous and inter.suspects == ()
    hs = localize(edges, cycles, tol=1e-2, mode="hitting_set")
    assert hs.detected and hs.ambiguous and len(hs.solutions) > 1
    assert len(hs.suspects) > 2


def test_single_fault_hitting_set_matches_intersection():
    edges = _star_edges(faults=[("0", "2")])
    cycles = [("0", "1", "2"), ("0", "2", "3"), ("0", "3", "4")]
    a = localize(edges, cycles, tol=1e-2)
    b = localize(edges, cycles, tol=1e-2, mode="hitting_set")
    assert a.suspects == b.suspects == (("0", "2"),)
    assert not a.ambiguous and not b.ambiguous
