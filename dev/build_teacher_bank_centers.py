"""Rebuild a TeacherBank artifact's centers from a training feature dump.

The v1 artifact stores the p0h frozen-bank queue centers (256-row replay).
The queue mean is a noisy/stale estimate; projecting the full training-manifest
teacher features gives a per-modality center that is stable and deployable.
This tool only changes `image_center`/`text_center`; weights are preserved and
provenance metadata is added. It is CPU-only and never trains.

Usage:
  python dev/build_teacher_bank_centers.py --artifact V1.pt \
      --train-features FEATURES.pt --output V2.pt
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.teacher_bank import TeacherBank  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_centers(bank, train_features, *, image_key="teacher_image",
                  text_key="teacher_text_nomask"):
    """Return ``(center_image, center_text, report)`` from teacher features."""
    if not torch.is_tensor(train_features[image_key]) or not torch.is_tensor(
            train_features[text_key]):
        raise ValueError("train_features 必须包含张量 teacher_image/text")
    ti = train_features[image_key].float()
    tt = train_features[text_key].float()
    if ti.ndim != 2 or tt.ndim != 2:
        raise ValueError("teacher 特征必须是 [N,D]")
    if int(ti.size(1)) != int(bank.teacher_dim_image):
        raise ValueError("image teacher 维度与 bank 输入维度不一致")
    if int(tt.size(1)) != int(bank.teacher_dim_text):
        raise ValueError("text teacher 维度与 bank 输入维度不一致")
    shared = bool(bank.metadata.get("projection", {}).get("shared", True))
    r_i = bank.image_weight.float()
    r_t = r_i if shared else bank.text_weight.float()
    ci = (ti @ r_i.t()).mean(dim=0)
    ct = (tt @ r_t.t()).mean(dim=0)
    if not torch.isfinite(ci).all() or not torch.isfinite(ct).all():
        raise ValueError("中心包含非有限值")
    report = {
        "rows_image": int(ti.size(0)),
        "rows_text": int(tt.size(0)),
        "center_norm_image": float(ci.norm()),
        "center_norm_text": float(ct.norm()),
        "shared_projection": shared,
    }
    return ci, ct, report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", required=True)
    p.add_argument("--train-features", required=True,
                   help=".pt dump with teacher_image / teacher_text_nomask")
    p.add_argument("--output", required=True)
    p.add_argument("--image-key", default="teacher_image")
    p.add_argument("--text-key", default="teacher_text_nomask")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}；如需覆盖请加 --overwrite")
    bank = TeacherBank.load(args.artifact)
    dump = torch.load(args.train_features, map_location="cpu", weights_only=True)
    ci, ct, report = build_centers(
        bank, dump, image_key=args.image_key, text_key=args.text_key)
    metadata = dict(bank.metadata)
    metadata.update({
        "center_source": "train_manifest_teacher_mean",
        "center_rows_image": report["rows_image"],
        "center_rows_text": report["rows_text"],
        "center_recipe": "dev/build_teacher_bank_centers.py",
        "parent_artifact": Path(args.artifact).name,
        "parent_artifact_sha256": _sha256(Path(args.artifact)),
        "train_features": Path(args.train_features).name,
        "train_features_sha256": _sha256(Path(args.train_features)),
        "interface_boundary": (
            "sample-level teacher-bank key; not content-Z raw alignment, "
            "semantic grounding or decoder/grounding evidence"),
    })
    new_bank = TeacherBank(
        bank.image_weight, bank.text_weight, ci, ct, metadata=metadata)
    new_bank.save(out, overwrite=True)
    report.update({
        "source_artifact": str(args.artifact),
        "train_features": str(args.train_features),
        "output": str(out),
        "metadata_center_source": metadata["center_source"],
    })
    Path(str(out) + ".builder.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
