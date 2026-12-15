#!/usr/bin/env python3
"""构建实例保护用的**冻结实例码本**（jepa.instance_bank/v1）。

输入：一份配对 pooled 特征导出（前缀行）、对应 caption 文件、冻结词表。
输出（KB–MB 级）：
  A_image / A_text  [C,d]  词集→特征岭回归，用于商空间 z−P(z)·A
  keys              [N]    caption token ids 的确定性哈希（与训练侧同函数）
  codes             [N,d]  该样本图像 pooled 码的**商空间**表示（L2 归一化）
  lexicon_ids, meta

为什么冻结：自生成正例允许"文本与图像一起塌到常数"，损失先降、码本轮换后才回到
ln(K+1)，会用瞬态奖励塌缩（见 model/instance_retention.py 的说明与 DEV §2.2.125）。
冻结码本使正/负例都不随训练漂移，常数解立即付出 ln(K+1)。

泛化：任意配对特征导出 / caption 文件 / 词表；不写死 ckpt、run、维度或行数。

例：
  python dev/build_instance_bank.py \
    --features experiments/<run>/raw/features/fit4096.npz \
    --captions experiments/<run>/raw/features/fit4096_captions.json \
    --lexicon .trae/<run>/visual_lexicon_siglip.json \
    --identity image_path --verify-keys experiments/<run>/raw/features/window.npz \
    --out experiments/<run>/raw/instance_bank.pt

``--features`` / ``--verify-keys`` 同时接受真正的 ``np.savez`` 与历史
``torch.save`` 特征字典（部分旧导出也使用 ``.npz`` 后缀）。image_path 模式要求
导出时加 ``--require-image-path --save-text-ids``，且原始 path 非空、唯一。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import load_captions, load_siglip_tokenizer, tokenize  # noqa: E402
from dev.common.ckpt import (  # noqa: E402
    feature_meta, feature_rows, feature_tensor, load_feature_blob)
from model.instance_retention import (  # noqa: E402
    FrozenInstanceBank, caption_key, image_path_key,
    verify_instance_bank_coverage)
from model.shared_concept import concept_labels  # noqa: E402


def fit_A(x: torch.Tensor, P: torch.Tensor, ridge: float) -> torch.Tensor:
    return torch.linalg.solve(P.t() @ P + ridge * torch.eye(P.size(1)), P.t() @ x)


def audit_image_source(parquet_path: str, paths: list[str]) -> dict:
    """Compare bank identities with every row of a parquet image struct."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["image.path"])
    source_paths = []
    for row in table.to_pylist():
        # pq.read_table(columns=["image.path"]) may return either
        # {"image": {"path": ...}} or the projected leaf {"path": ...}.
        image = row.get("image", row)
        path = image.get("path") if isinstance(image, dict) else None
        if path is None or str(path) == "":
            raise ValueError(f"图像源含空 image.path：{parquet_path}")
        source_paths.append(str(path))
    if len(set(source_paths)) != len(source_paths):
        raise ValueError("图像源 path 不唯一，不能用集合相等作逐行覆盖证明")
    bank_set, source_set = set(paths), set(source_paths)
    missing = sorted(source_set - bank_set)
    extra = sorted(bank_set - source_set)
    result = {
        "parquet": str(parquet_path),
        "parquet_sha256": hashlib.sha256(Path(parquet_path).read_bytes()).hexdigest(),
        "source_rows": len(source_paths),
        "bank_rows": len(paths),
        "missing_from_bank": len(missing),
        "extra_in_bank": len(extra),
        "missing_examples": [Path(x).name for x in missing[:10]],
        "extra_examples": [Path(x).name for x in extra[:10]],
        "exact_set_match": not missing and not extra and len(paths) == len(source_paths),
    }
    if not result["exact_set_match"]:
        raise ValueError(
            "银行与 --verify-image-source 路径集合不一致："
            f"missing={len(missing)} extra={len(extra)}；"
            "不得宣称全量训练覆盖或混入 held-out/额外行")
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, help="fit/前缀行配对 pooled 特征 .npz")
    p.add_argument("--captions", default="",
                   help="caption JSON；若 features 已含 text_ids 可省略")
    p.add_argument("--lexicon", required=True)
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--identity", choices=("caption", "image_path"), default="caption")
    p.add_argument("--out", required=True)
    p.add_argument("--verify-keys", default="",
                   help="可选：另一份含 text_ids/text_ids_valid 的 NPZ，"
                        "用于检查实际训练窗口 key 覆盖率，不参与拟合 A")
    p.add_argument("--verify-image-source", default="",
                   help="image_path 模式：只读 parquet 的 image.path，要求银行与该"
                        "源路径集合完全相等（不缺行、不混入 val/额外行）")
    a = p.parse_args(argv)

    lex = json.loads(Path(a.lexicon).read_text(encoding="utf-8"))
    ids = [int(v) for v in lex["ids"]]
    b = load_feature_blob(a.features)
    source_feature_meta = feature_meta(b) or {}
    if a.identity == "image_path":
        selection = source_feature_meta.get("data_text_selection")
        if selection is not None and selection != "first":
            raise ValueError(
                f"image_path 银行要求导出 text_selection=first，实际 {selection!r}；"
                "随机/good-view 文本与固定商空间残差器口径不一致")
    zi = feature_tensor(b[a.image_key]).float()
    zt = feature_tensor(b[a.text_key]).float()
    n = zi.size(0)
    if n < 2 or zt.size(0) != n:
        raise ValueError("image/text 特征行数必须一致且 ≥2")
    if not torch.isfinite(zi).all() or not torch.isfinite(zt).all():
        raise ValueError("特征含非有限值，不能构建冻结银行")
    if "text_ids" in b:
        ids_t = feature_tensor(b["text_ids"]).long()
        valid = feature_tensor(b["text_ids_valid"]).bool()
        if ids_t.size(0) != n:
            raise ValueError("text_ids 行数与特征不一致")
    else:
        if not a.captions:
            raise ValueError("features 不含 text_ids 时必须提供 --captions")
        tok, pad = load_siglip_tokenizer(lex.get("model"))
        tlen = int(lex.get("text_len") or 64)
        ids_t, valid = tokenize(load_captions(a.captions, 0), tok, int(pad), tlen)
        if ids_t.size(0) != n:
            raise ValueError(f"captions 行数 {ids_t.size(0)} 与特征行数 {n} 不一致")
    P, _, _ = concept_labels(ids_t, valid, torch.tensor(ids))
    P = P.float()
    A_i, A_t = fit_A(zi, P, a.ridge), fit_A(zt, P, a.ridge)
    codes = torch.nn.functional.normalize(zi - P @ A_i, dim=-1)
    if a.identity == "image_path":
        if "image_paths" not in b:
            raise ValueError("image_path 身份要求 features 含 image_paths")
        paths = [str(x) for x in feature_rows(b["image_paths"])]
        if len(paths) != n or any(not x for x in paths):
            raise ValueError("image_paths 必须与特征等长且非空")
        if len(set(paths)) != len(paths):
            raise ValueError("image_paths 原始路径重复，不能作为逐行图像身份")
        keys = torch.tensor([image_path_key(x) for x in paths], dtype=torch.int64)
        identity_paths = paths
    else:
        keys = caption_key(ids_t, valid)
        identity_paths = None
    if keys.unique().numel() != keys.numel():
        raise ValueError(
            f"{a.identity} keys 不唯一：{keys.unique().numel()}/{keys.numel()}；"
            "需先处理重复/哈希碰撞，不能静默覆盖正例")
    bank = FrozenInstanceBank(keys, codes, identity_kind=a.identity)
    source_audit = None
    if a.verify_image_source:
        if a.identity != "image_path" or identity_paths is None:
            raise ValueError("--verify-image-source 只适用于 image_path 身份")
        source_audit = audit_image_source(a.verify_image_source, identity_paths)
    coverage = None
    if a.verify_keys:
        vb = load_feature_blob(a.verify_keys)
        if a.identity == "image_path":
            if "image_paths" not in vb:
                raise ValueError("image_path 覆盖检查需要 image_paths")
            v_paths = [str(x) for x in feature_rows(vb["image_paths"])]
            if any(not x for x in v_paths):
                raise ValueError("覆盖检查包含空 image_path；不得哈希空身份")
            v_keys = torch.tensor([image_path_key(x) for x in v_paths], dtype=torch.int64)
        else:
            if "text_ids" not in vb or "text_ids_valid" not in vb:
                raise ValueError("--verify-keys 需要 text_ids/text_ids_valid")
            v_ids = feature_tensor(vb["text_ids"]).long()
            v_valid = feature_tensor(vb["text_ids_valid"]).bool()
            if v_ids.size(0) != v_valid.size(0):
                raise ValueError("verify text_ids/valid 行数不一致")
            v_keys = caption_key(v_ids, v_valid)
        coverage = verify_instance_bank_coverage(bank, v_keys)
    out = {
        "schema": "jepa.instance_bank/v1",
        "A_image": A_i, "A_text": A_t,
        "keys": keys, "codes": codes,
        "lexicon_ids": ids,
        "identity_kind": a.identity,
        **({"image_paths": identity_paths} if identity_paths is not None else {}),
        "meta": {
            "features": str(a.features), "captions": str(a.captions),
            "lexicon": str(a.lexicon), "rows": int(n), "dim": int(zi.size(1)),
            "classes": len(ids), "ridge": a.ridge,
            "keys_unique": int(keys.unique().numel()),
            "coverage_verification": coverage,
            "image_source_audit": source_audit,
            "feature_meta": source_feature_meta,
            "coverage_contract": (
                "仅覆盖与导出流同 specs/seed/shuffle/text_selection 的行；"
                "训练流必须逐行命中，未命中应跳过且不得作为负例。"
                "这不是 held-out 评估银行，也不证明训练数据全覆盖。"),
            "boundary": ("identity keys 必须唯一；商空间需要该行词集；"
                         "A 由当前导出拟合行计算；path 身份不保证跨机器绝对路径一致。"),
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"wrote {a.out} rows={n} dim={zi.size(1)} classes={len(ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
