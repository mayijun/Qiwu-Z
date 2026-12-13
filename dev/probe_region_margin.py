"""C253：区域–短语同图 margin 的只读探针（math/dev.md §2.2.54）。

直接使用模型 clean token Z，不训练、不拟合 ridge。两种输入：

1. `--entities-root ... --split val`：官方 Flickr30k Entities split，按首句
   构建 phrase–region groups，报告同图 phrase→region top1 / margin；
2. `--pairs-jsonl ...`：C192 `pairs.jsonl`（每图一对 p/q），报告二选一 top1 /
   margin，作为最小对立区域挑战集。

B=1 推理；`--samples/--skip` 只控制读取窗口，不做模型选择。所有候选都来自
同一张图的 annotations，donor 对照使用另一张图的区域均值，仅作共模参考。
本工具不证明语义 grounding、decoder 使用或跨域泛化。
"""

import argparse
import json
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.flickr_entities import (  # noqa: E402
    box_patches, build_sample_metadata, phrase_token_positions, read_boxes,
    read_sentences)
from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from model.config import config_from_checkpoint  # noqa: E402
from model.jepa import MultimodalJEPA  # noqa: E402


def _load_model(ckpt, device):
    blob = load_blob(ckpt)
    cfg = config_from_checkpoint(blob["cfg"])
    tok = restore_tok(blob)
    if tok is None:
        raise SystemExit("checkpoint 缺少 tokenizer_meta")
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=False)
    model.restore_missing_targets_from_online(blob["model"])
    model.eval()
    return model, cfg, tok


def _encode_ids(tok, sentence, text_len, pad_id, device):
    encoded = tok.tok(sentence, add_special_tokens=True,
                      return_offsets_mapping=True)
    raw = encoded["input_ids"][:text_len]
    ids = torch.full((1, text_len), pad_id, dtype=torch.long, device=device)
    ids[0, :len(raw)] = torch.tensor(raw, dtype=torch.long, device=device)
    return ids, encoded["offset_mapping"]


def _encode_image(model, path, cfg, device):
    with Image.open(path) as img:
        width, height = img.size
        tensor = image_transform(img, cfg.image_size, train=False)
    return tensor.unsqueeze(0).to(device), width, height


def _means(z, indices, device):
    idx = torch.tensor(indices, dtype=torch.long, device=device)
    return F.normalize(z.index_select(0, idx).float().mean(0), dim=0, eps=1e-6)


def _valid_pairs(groups):
    pairs = []
    for k in range(len(groups)):
        for l in range(len(groups)):
            if k == l:
                continue
            if set(groups[k]["patch_indices"]) & set(groups[l]["patch_indices"]):
                continue
            if set(groups[k]["token_positions"]) & set(groups[l]["token_positions"]):
                continue
            if groups[k]["phrase"] == groups[l]["phrase"]:
                continue
            pairs.append((k, l))
    return pairs


def _pair_metrics(groups, phrase_means, region_means):
    pairs = _valid_pairs(groups)
    if not pairs:
        return None
    scores = phrase_means @ region_means.t()
    valid_neg = torch.zeros_like(scores, dtype=torch.bool)
    for k, l in pairs:
        valid_neg[k, l] = True
    rows = valid_neg.any(dim=1)
    if not bool(rows.any()):
        return None
    candidates = valid_neg.clone()
    candidates.fill_diagonal_(True)
    masked = scores.masked_fill(~candidates, float("-inf"))
    top1 = float((masked.argmax(dim=1)[rows]
                  == torch.arange(scores.size(0), device=scores.device)[rows]
                  ).float().mean())
    margin = []
    for k in range(scores.size(0)):
        neg = [float(scores[k, l]) for l in range(scores.size(0))
               if valid_neg[k, l]]
        if neg:
            margin.append(float(scores[k, k]) - max(neg))
    return {
        "n_groups": len(groups), "n_pairs": len(pairs),
        "n_queries": int(rows.sum()), "top1": top1,
        "margin": sum(margin) / max(len(margin), 1),
        "pos_cos": sum(float(scores[k, k]) for k in range(scores.size(0))) / len(groups),
    }


def _collect_entities(args, model, cfg, tok, device):
    root = Path(args.entities_root)
    images_root = Path(args.images_root)
    ids = [x.strip() for x in (root / f"{args.split}.txt").read_text().splitlines()
           if x.strip()]
    records = []
    for image_id in ids[int(args.skip):]:
        if len(records) >= int(args.samples):
            break
        image_path = images_root / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = images_root / image_id
        if not image_path.exists():
            continue
        try:
            sentences = read_sentences(root / "Sentences" / f"{image_id}.txt")
            boxes = read_boxes(root / "Annotations" / f"{image_id}.xml")
            image_t, width, height = _encode_image(model, image_path, cfg, device)
        except (OSError, ValueError):
            continue
        chosen = None
        for row in sentences:
            ids_t, offsets = _encode_ids(
                tok, row["sentence"], cfg.text_len, tok.pad_id, device)
            meta = build_sample_metadata(
                image_id, row["sentence"], row["phrases"], boxes, width, height,
                offsets, cfg.text_len, cfg.image_size, cfg.vision_patch,
                False, max_groups=int(args.max_groups))
            groups = [g for g in meta["groups"]
                      if g["patch_indices"] and g["token_positions"]]
            if len(groups) >= 2:
                chosen = (row["sentence"], ids_t, groups)
                break
        if chosen is None:
            continue
        _sentence, ids_t, groups = chosen
        with torch.no_grad():
            img_z, _ = model.image_online(image_t)
            txt_z, txt_valid = model.text_online(ids_t, pad_id=tok.pad_id)
        valid = txt_valid[0]
        keep = []
        for g in groups:
            pos = torch.tensor(g["token_positions"], dtype=torch.long,
                               device=device)
            if bool(valid[pos].all()):
                keep.append(g)
        if len(keep) < 2:
            continue
        region_means = torch.stack([
            _means(img_z[0], g["patch_indices"], device) for g in keep])
        phrase_means = torch.stack([
            _means(txt_z[0], g["token_positions"], device) for g in keep])
        records.append({
            "image_id": image_id, "groups": keep,
            "region_means": region_means.detach().float().cpu(),
            "phrase_means": phrase_means.detach().float().cpu(),
        })
    return records


def _collect_pairs(args, model, cfg, tok, device):
    images_root = Path(args.images_root)
    records = []
    with open(args.pairs_jsonl, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            pair = json.loads(line)
            image_id = str(pair["image_id"])
            image_path = images_root / f"{image_id}.jpg"
            if not image_path.exists():
                image_path = images_root / image_id
            if not image_path.exists():
                continue
            try:
                image_t, width, height = _encode_image(model, image_path, cfg, device)
                sentence = str(pair["sentence"])
                ids_t, offsets = _encode_ids(
                    tok, sentence, cfg.text_len, tok.pad_id, device)
            except (OSError, ValueError):
                continue
            words = sentence.split()
            groups = []
            for key in ("p", "q"):
                item = pair[key]
                phrase = str(item["phrase"])
                span = phrase.split()
                matches = [i for i in range(len(words) - len(span) + 1)
                           if words[i:i + len(span)] == span]
                occurrence = int(item.get("occurrence", 0))
                first = matches[occurrence] if occurrence < len(matches) else (
                    matches[0] if matches else -1)
                positions = phrase_token_positions(
                    sentence, first, phrase, offsets, cfg.text_len) if first >= 0 else None
                if not positions:
                    continue
                patches = box_patches(
                    item["box"], width, height, cfg.image_size, cfg.vision_patch)
                groups.append({
                    "phrase": phrase,
                    "token_positions": positions,
                    "patch_indices": patches,
                    "chain_id": str(item.get("chain_id", "")),
                })
            if len(groups) < 2:
                continue
            with torch.no_grad():
                img_z, _ = model.image_online(image_t)
                txt_z, txt_valid = model.text_online(ids_t, pad_id=tok.pad_id)
            valid = txt_valid[0]
            keep = []
            for g in groups:
                pos = torch.tensor(g["token_positions"], dtype=torch.long,
                                   device=device)
                if bool(valid[pos].all()):
                    keep.append(g)
            if len(keep) < 2:
                continue
            records.append({
                "image_id": image_id, "groups": keep,
                "region_means": torch.stack([
                    _means(img_z[0], g["patch_indices"], device) for g in keep
                ]).detach().float().cpu(),
                "phrase_means": torch.stack([
                    _means(txt_z[0], g["token_positions"], device) for g in keep
                ]).detach().float().cpu(),
            })
            if len(records) >= int(args.samples):
                break
    return records


def _summarize(records, donors=5, seed=42):
    metrics = []
    for rec in records:
        m = _pair_metrics(rec["groups"], rec["phrase_means"], rec["region_means"])
        if m is not None:
            m["image_id"] = rec["image_id"]
            metrics.append(m)
    if not metrics:
        return {"n_images": 0, "n_queries": 0, "top1": 0.0, "margin": 0.0,
                "records": []}
    rng = random.Random(int(seed))
    donor_cos = []
    for i, rec in enumerate(records):
        others = [r for j, r in enumerate(records) if j != i]
        if not others:
            continue
        for _ in range(int(donors)):
            donor = others[rng.randrange(len(others))]
            for k, group in enumerate(rec["groups"]):
                j = k % donor["region_means"].size(0)
                donor_cos.append(float(
                    rec["phrase_means"][k] @ donor["region_means"][j]))
    pos = sum(m["pos_cos"] * m["n_queries"] for m in metrics) / max(
        sum(m["n_queries"] for m in metrics), 1)
    return {
        "n_images": len(metrics),
        "n_queries": sum(m["n_queries"] for m in metrics),
        "n_pairs": sum(m["n_pairs"] for m in metrics),
        "top1": sum(m["top1"] * m["n_queries"] for m in metrics) / max(
            sum(m["n_queries"] for m in metrics), 1),
        "margin": sum(m["margin"] * m["n_queries"] for m in metrics) / max(
            sum(m["n_queries"] for m in metrics), 1),
        "pos_cos": pos,
        "donor_cos": sum(donor_cos) / max(len(donor_cos), 1),
        "identity_advantage": pos - (sum(donor_cos) / max(len(donor_cos), 1)),
        "records": metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--entities-root", default=None)
    parser.add_argument("--pairs-jsonl", default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--max-groups", type=int, default=8)
    parser.add_argument("--donors", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if not args.entities_root and not args.pairs_jsonl:
        parser.error("必须提供 --entities-root 或 --pairs-jsonl 之一")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, tok = _load_model(args.ckpt, device)
    use_amp = device.type == "cuda"
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    with amp:
        if args.pairs_jsonl:
            records = _collect_pairs(args, model, cfg, tok, device)
            summary = {"c192": _summarize(records, donors=args.donors,
                                          seed=args.seed)}
        else:
            records = _collect_entities(args, model, cfg, tok, device)
            summary = {"entities": _summarize(records, donors=args.donors,
                                              seed=args.seed)}
    out = {
        "kind": "region_phrase_margin_probe",
        "ckpt": str(args.ckpt),
        "split": args.split if args.entities_root else None,
        "pairs_jsonl": str(args.pairs_jsonl) if args.pairs_jsonl else None,
        "skip": int(args.skip),
        "samples": int(args.samples),
        "seed": int(args.seed),
        "device": str(device),
        **summary,
        "boundary": (
            "within-image phrase-region cosine on clean token Z; not semantic "
            "grounding, decoder use, cross-domain generalization or training gain"),
    }
    Path(args.output).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
