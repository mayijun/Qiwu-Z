"""Visual Genome relationship export and quality audit (C257, Phase 0).

The official VG ``image_data.json`` maps most images to a ``flickr_id`` that
does **not** overlap the Flickr30k population used by this repo.  This module
therefore supports explicit image-ID manifests: COCO 2014 image IDs for the
native VG/COCO subset, or a direct VG image-ID list.  It never infers split
from row order.

Outputs are JSONL relationship records plus a summary JSON.  Images are not
downloaded here.  Each record keeps the original VG image/object/relationship
IDs, boxes and predicate so a later loader can map them to model patches.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_image_data(path: Path) -> dict[int, dict]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".json"))
            rows = json.load(archive.open(name))
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    return {int(row["image_id"]): row for row in rows}


def load_relationships(path: Path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".json"))
            yield from json.load(archive.open(name))
    else:
        yield from json.loads(path.read_text(encoding="utf-8"))


def coco_image_ids(paths: list[Path]) -> set[int]:
    ids: set[int] = set()
    for path in paths:
        table = pq.read_table(path, columns=["image_id"])
        ids.update(int(x) for x in table["image_id"].to_pylist())
    return ids


def _name(obj: dict) -> str:
    names = obj.get("names") or ([obj["name"]] if obj.get("name") else [])
    return str(names[0]).strip() if names else ""


def _box(obj: dict) -> list[float] | None:
    try:
        x, y = float(obj["x"]), float(obj["y"])
        w, h = float(obj["w"]), float(obj["h"])
    except (KeyError, TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return [x, y, x + w, y + h]


def _valid_box(box, width, height) -> bool:
    x0, y0, x1, y1 = box
    return (0 <= x0 < x1 <= width + 1 and 0 <= y0 < y1 <= height + 1
            and x1 - x0 >= 2 and y1 - y0 >= 2)


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(min(area_a, area_b), 1e-9)


ACTION_PREDICATES = {
    "holding", "riding", "playing", "eating", "drinking", "wearing",
    "carrying", "using", "looking at", "standing on", "sitting on",
    "walking on", "running on", "playing with", "talking to",
}
SPACE_PREDICATES = {
    "on", "in", "under", "behind", "next to", "near", "on top of",
    "inside", "above", "below", "left of", "right of", "in front of",
    "beside", "between", "over",
}


def export_split(*, image_data: dict[int, dict], relationship_rows,
                 selected_coco_ids: set[int] | None, selected_vg_ids: set[int] | None,
                 split: str, output: Path, max_per_image: int = 32,
                 coco_image_dims: dict[int, tuple[int, int]] | None = None):
    records = []
    rejected = collections.Counter()
    predicate_counts = collections.Counter()
    image_ids = set()
    action_ids = set()
    space_ids = set()
    per_image = collections.Counter()
    for row in relationship_rows:
        vg_id = int(row["image_id"])
        meta = image_data.get(vg_id)
        if meta is None:
            rejected["missing_image_meta"] += 1
            continue
        coco_id = meta.get("coco_id")
        if selected_coco_ids is not None:
            if coco_id is None or int(coco_id) not in selected_coco_ids:
                continue
        if selected_vg_ids is not None and vg_id not in selected_vg_ids:
            continue
        width, height = int(meta["width"]), int(meta["height"])
        if coco_image_dims is not None and coco_id is not None:
            actual = coco_image_dims.get(int(coco_id))
            if actual is None:
                rejected["missing_coco_image_bytes"] += 1
                continue
            if tuple(actual) != (width, height):
                rejected["coco_vg_dimension_mismatch"] += 1
                continue
        for rel in row.get("relationships") or []:
            predicate = str(rel.get("predicate", "")).strip().lower()
            if not predicate:
                rejected["empty_predicate"] += 1
                continue
            subject, obj = rel.get("subject") or {}, rel.get("object") or {}
            sb, ob = _box(subject), _box(obj)
            if sb is None or ob is None:
                rejected["bad_box_format"] += 1
                continue
            if not _valid_box(sb, width, height) or not _valid_box(ob, width, height):
                rejected["box_out_of_bounds"] += 1
                continue
            if subject.get("object_id") == obj.get("object_id"):
                rejected["same_object"] += 1
                continue
            overlap = _overlap(sb, ob)
            if overlap > 0.95:
                rejected["near_identical_boxes"] += 1
                continue
            if per_image[vg_id] >= max_per_image:
                rejected["max_per_image"] += 1
                continue
            s_name, o_name = _name(subject), _name(obj)
            if not s_name or not o_name:
                rejected["empty_object_name"] += 1
                continue
            rec = {
                "schema": "c257-vg-relationship/v1",
                "split": split,
                "vg_image_id": vg_id,
                "coco_image_id": int(coco_id) if coco_id is not None else None,
                "flickr_id": meta.get("flickr_id"),
                "width": width,
                "height": height,
                "relationship_id": rel.get("relationship_id"),
                "predicate": predicate,
                "predicate_synsets": rel.get("synsets") or [],
                "subject": {"object_id": subject.get("object_id"),
                            "name": s_name, "box": sb,
                            "synsets": subject.get("synsets") or []},
                "object": {"object_id": obj.get("object_id"),
                           "name": o_name, "box": ob,
                           "synsets": obj.get("synsets") or []},
                "box_overlap": overlap,
            }
            records.append(rec)
            image_ids.add(vg_id)
            per_image[vg_id] += 1
            predicate_counts[predicate] += 1
            if predicate in ACTION_PREDICATES:
                action_ids.add(rel["relationship_id"])
            if predicate in SPACE_PREDICATES:
                space_ids.add(rel["relationship_id"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    top_images = per_image.most_common(10)
    total = len(records)
    summary = {
        "split": split,
        "relationships": total,
        "images": len(image_ids),
        "action_relationships": len(action_ids),
        "space_relationships": len(space_ids),
        "top10_predicate_share": (sum(n for _, n in predicate_counts.most_common(10))
                                   / max(total, 1)),
        "top10_image_share": sum(n for _, n in top_images) / max(total, 1),
        "top_predicates": predicate_counts.most_common(30),
        "top_images": top_images,
        "rejected": dict(rejected),
        "max_per_image": max_per_image,
        "output": str(output),
        "output_sha256": sha256_file(output),
    }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-data", required=True)
    parser.add_argument("--relationships", required=True)
    parser.add_argument("--coco-train-parquet", nargs="*", default=[])
    parser.add_argument("--coco-val-parquet", nargs="*", default=[])
    parser.add_argument("--coco-image-dims", default=None,
                        help="optional JSON {coco_id: [width,height]} from actual image bytes; "
                             "relationships whose VG dimensions differ are rejected")
    parser.add_argument("--vg-train-ids", default=None,
                        help="optional newline list of VG image IDs instead of COCO")
    parser.add_argument("--vg-val-ids", default=None)
    parser.add_argument("--holdout-from-train", type=int, default=0,
                        help="deterministically move this many COCO train images to val; "
                             "val IDs are removed from train before export")
    parser.add_argument("--holdout-seed", type=int, default=257)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-per-image", type=int, default=32)
    args = parser.parse_args(argv)

    image_data = load_image_data(Path(args.image_data))
    relationship_rows = load_relationships(Path(args.relationships))
    coco_dims = None
    if args.coco_image_dims:
        raw_dims = json.loads(Path(args.coco_image_dims).read_text(encoding="utf-8"))
        coco_dims = {int(k): tuple(v) for k, v in raw_dims.items()}
    out_dir = Path(args.output_dir)
    summaries = {}
    coco_sets = {}
    if args.coco_train_parquet or args.coco_val_parquet:
        coco_sets["train"] = coco_image_ids([Path(p) for p in args.coco_train_parquet])
        coco_sets["val"] = coco_image_ids([Path(p) for p in args.coco_val_parquet])
        overlap = coco_sets["train"] & coco_sets["val"]
        if overlap:
            raise SystemExit(f"COCO train/val image IDs overlap: {len(overlap)}")
        if args.holdout_from_train:
            import random
            rng = random.Random(int(args.holdout_seed))
            ordered = sorted(coco_sets["train"])
            rng.shuffle(ordered)
            moved = set(ordered[:int(args.holdout_from_train)])
            if len(moved) != int(args.holdout_from_train):
                raise SystemExit("holdout-from-train exceeds train image count")
            coco_sets["train"] -= moved
            coco_sets["val"] |= moved
            out_dir.mkdir(parents=True, exist_ok=True)
            (Path(args.output_dir) / "holdout_coco_ids.json").write_text(
                json.dumps({"seed": args.holdout_seed, "count": len(moved),
                            "ids": sorted(moved)}, indent=2) + "\n",
                encoding="utf-8")
    vg_sets = {}
    for split, path in (("train", args.vg_train_ids), ("val", args.vg_val_ids)):
        if path:
            vg_sets[split] = {int(x) for x in Path(path).read_text().split() if x}

    # Load the full relationship JSON once: export_split consumes rows per split.
    rows = list(relationship_rows)
    for split in ("train", "val"):
        selected_coco = coco_sets.get(split)
        selected_vg = vg_sets.get(split)
        if selected_coco is None and selected_vg is None:
            continue
        summaries[split] = export_split(
            image_data=image_data, relationship_rows=rows,
            selected_coco_ids=selected_coco, selected_vg_ids=selected_vg,
            split=split, output=out_dir / f"{split}.jsonl",
            max_per_image=args.max_per_image, coco_image_dims=coco_dims)
    summary = {
        "schema": "c257-vg-relationship-audit/v1",
        "image_data": str(args.image_data),
        "relationships": str(args.relationships),
        "image_data_sha256": sha256_file(Path(args.image_data)),
        "relationships_sha256": sha256_file(Path(args.relationships)),
        "splits": summaries,
        "note": "COCO IDs are used only as an explicit image subset; this does not "
                "make the task COCO captions or prove visual grounding.",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
