"""DEV §2.2.312 PSO-Loss v1 A1a：共享 CE 软熵增益权重加载与对齐。

离线 manifest（`pso-weights/v1`）按 `image_path` 冻结每个语义内容位置的
`p_cross`（以及可选的 `p_same`）与全局 `a_mean`；训练时只读、fail-closed：

- 缺失 image_path / 目标位置不匹配 / 权重非有限或为负 / a_mean<=0 直接报错；
- 归一化权重 `ã = min(p_cross / a_mean, w_max)`，在 target positions 上写入，
  其余位置为 0；加权 CE 的分母仍是有效目标位置数（保持旧损失尺度）。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

SCHEMA = "pso-weights/v1"
_MANIFEST_CACHE: dict[tuple, dict] = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_weights_list(values, name: str, key: str) -> list[float]:
    out = [float(v) for v in values]
    for v in out:
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(
                f"predictability manifest {key!r} {name} 必须在 [0,1] 且有限，收到 {v!r}"
            )
    return out


def load_predictability_manifest(path: str | Path, expected_sha256: str = "") -> dict:
    """加载并校验 `pso-weights/v1` manifest（JSON dict 或 JSONL：首行 meta，后续行记录）。"""
    p = Path(str(path))
    if not str(path):
        raise ValueError("predictability_weights_manifest 不能为空")
    if not p.is_file():
        raise FileNotFoundError(f"predictability weights manifest 不存在: {p}")
    st = p.stat()
    cache_key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size),
                 str(expected_sha256 or "").strip().lower())
    if cache_key in _MANIFEST_CACHE:
        return _MANIFEST_CACHE[cache_key]
    sha = _sha256_file(p)
    expected = str(expected_sha256 or "").strip().lower()
    if expected and sha.lower() != expected:
        raise ValueError(
            f"predictability manifest SHA 不匹配: expected={expected} actual={sha}"
        )
    suffix = p.suffix.lower()
    meta: dict | None = None
    rows: list[dict] = []
    if suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"predictability manifest JSON 顶层必须是对象: {p}")
        meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else obj
        raw_rows = obj.get("records")
        if raw_rows is None:
            raw_rows = obj.get("weights")
        if not isinstance(raw_rows, list):
            raise ValueError(f"predictability manifest JSON 需要 records 列表: {p}")
        rows = raw_rows
    else:
        for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{line_no} JSON 解析失败: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{p}:{line_no} 必须是 JSON 对象")
            if meta is None:
                if row.get("type") not in ("meta", "header") and "schema" not in row:
                    raise ValueError(f"{p}:{line_no} 首行必须是 meta（含 schema/type=meta）")
                meta = row
                continue
            rows.append(row)
    if not isinstance(meta, dict):
        raise ValueError(f"predictability manifest 缺少 meta: {p}")
    if str(meta.get("schema") or "") != SCHEMA:
        raise ValueError(
            f"predictability manifest schema 必须为 {SCHEMA!r}，收到 {meta.get('schema')!r}"
        )
    a_mean = float(meta.get("a_mean", float("nan")))
    if not math.isfinite(a_mean) or a_mean <= 0.0:
        raise ValueError(f"predictability manifest a_mean 必须为有限正数，收到 {meta.get('a_mean')!r}")
    calibration_sha = str(meta.get("calibration_sha") or "").strip()
    if not calibration_sha:
        raise ValueError("predictability manifest meta 必须包含非空 calibration_sha")
    records: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("predictability manifest record 必须是对象")
        key = str(row.get("image_path") or row.get("id") or "").strip()
        if not key:
            raise ValueError("predictability manifest record 缺少 image_path/id")
        if key in records:
            raise ValueError(f"predictability manifest 重复 image_path: {key!r}")
        positions_raw = row.get("positions")
        if not isinstance(positions_raw, list) or not positions_raw:
            raise ValueError(f"predictability manifest {key!r} positions 必须是非空列表")
        positions = [int(x) for x in positions_raw]
        if any(x < 0 for x in positions) or len(set(positions)) != len(positions):
            raise ValueError(f"predictability manifest {key!r} positions 必须非负且不重复")
        p_cross_raw = row.get("p_cross")
        if not isinstance(p_cross_raw, list) or len(p_cross_raw) != len(positions):
            raise ValueError(f"predictability manifest {key!r} p_cross 长度必须与 positions 一致")
        p_cross = _validate_weights_list(p_cross_raw, "p_cross", key)
        p_same = None
        if row.get("p_same") is not None:
            p_same_raw = row.get("p_same")
            if not isinstance(p_same_raw, list) or len(p_same_raw) != len(positions):
                raise ValueError(f"predictability manifest {key!r} p_same 长度必须与 positions 一致")
            p_same = _validate_weights_list(p_same_raw, "p_same", key)
        records[key] = {
            "positions": positions,
            "p_cross": p_cross,
            "p_same": p_same,
        }
    if not records:
        raise ValueError(f"predictability manifest 无权重记录: {p}")
    manifest = {
        "schema": SCHEMA,
        "meta": dict(meta),
        "a_mean": a_mean,
        "calibration_sha": calibration_sha,
        "weights_sha": str(meta.get("weights_sha") or ""),
        "manifest_sha256": sha,
        "path": str(p),
        "records": records,
    }
    _MANIFEST_CACHE[cache_key] = manifest
    return manifest


def build_shared_weights(
    cfg,
    image_keys,
    target_mask: torch.Tensor,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    """构造 [B,L] 共享 CE 归一化权重并返回只读统计；任何对齐缺失 fail-closed。"""
    if image_keys is None:
        raise ValueError(
            "predictability_stratified_loss 需要 batch 提供 image_keys（image_path）以对齐离线权重"
        )
    manifest = load_predictability_manifest(
        str(getattr(cfg, "predictability_weights_manifest", "") or ""),
        str(getattr(cfg, "predictability_manifest_sha", "") or ""),
    )
    a_mean = float(manifest["a_mean"])
    if not math.isfinite(a_mean) or a_mean <= 0.0:
        raise ValueError(f"predictability manifest a_mean 必须为有限正数，收到 {a_mean!r}")
    cap = float(getattr(cfg, "predictability_weight_cap", 10.0))
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"predictability_weight_cap 必须为有限正数，收到 {cap!r}")
    if target_mask.ndim != 2 or int(target_mask.shape[1]) != int(seq_len):
        raise ValueError(
            f"target_mask 形状必须为 [B,{int(seq_len)}]，收到 {tuple(target_mask.shape)}"
        )
    batch = int(target_mask.shape[0])
    keys = list(image_keys)
    if len(keys) != batch:
        raise ValueError(f"image_keys 数量 {len(keys)} 与 batch {batch} 不一致")
    records = manifest["records"]
    weights = torch.zeros((batch, int(seq_len)), dtype=torch.float32, device=device)
    target_positions_all: list[int] = []
    weights_all: list[float] = []
    for b, raw_key in enumerate(keys):
        key = str(raw_key).strip() if raw_key is not None else ""
        if not key:
            raise ValueError(f"batch[{b}] image_key 为空，无法对齐 predictability manifest")
        rec = records.get(key)
        if rec is None:
            raise ValueError(
                f"predictability manifest 缺少 image_path={key!r}（fail-closed；请检查 manifest 覆盖范围）"
            )
        tpos = torch.nonzero(target_mask[b].detach().bool(), as_tuple=False).flatten()
        tpos_list = [int(x) for x in tpos.detach().cpu().tolist()]
        mpos = rec["positions"]
        wmap = {int(pos): float(pc) for pos, pc in zip(mpos, rec["p_cross"])}
        missing = [pos for pos in tpos_list if pos not in wmap]
        if missing:
            raise ValueError(
                f"predictability manifest 缺少 batch 目标位 key={key!r}: "
                f"missing={missing[:8]} (target_n={len(tpos_list)}, manifest_n={len(mpos)})"
            )
        vals = []
        for pos in tpos_list:
            w = min(wmap[pos] / a_mean, cap)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(
                    f"归一化 predictability 权重非法 key={key!r} pos={pos} w={w!r}"
                )
            weights[b, pos] = float(w)
            vals.append(float(w))
        target_positions_all.extend(tpos_list)
        weights_all.extend(vals)
    if weights_all:
        mean_w = sum(weights_all) / len(weights_all)
        max_w = max(weights_all)
        zero_frac = sum(1 for w in weights_all if w <= 0.0) / len(weights_all)
        cap_frac = sum(1 for w in weights_all if w >= cap) / len(weights_all)
    else:
        mean_w = max_w = zero_frac = cap_frac = 0.0
    info = {
        "predictability_weights_active": 1.0,
        "predictability_manifest_a_mean": a_mean,
        "predictability_weight_cap": cap,
        "predictability_target_positions": float(len(target_positions_all)),
        "predictability_weight_mean": float(mean_w),
        "predictability_weight_max": float(max_w),
        "predictability_weight_zero_frac": float(zero_frac),
        "predictability_weight_cap_frac": float(cap_frac),
    }
    return weights, info
