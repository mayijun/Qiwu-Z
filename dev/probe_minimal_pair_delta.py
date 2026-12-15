#!/usr/bin/env python3
"""Read-only minimal-pair target gap / prior-delta probe for any JEPA ckpt.

For each eligible masked-target candidate position j, computes
  g       = CE(w'|s) - CE(w|s)
  g_prior = CE(w'|s0) - CE(w|s0),  s0 = zero-attention source
  delta   = g - g_prior.
Only delta measures the source-differential component; g alone may be prior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-pt", required=True, help="dev/export_eval_set.py fixed eval")
    ap.add_argument("--pairs", required=True, help="word pairs e.g. red:blue,dog:cat")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--donor-offset", type=int, default=1,
                    help="deterministic other-image row offset inside the scan window; "
                         "0 disables the donor control. donor is not guaranteed semantically negative")
    ap.add_argument("--scan-images", type=int, default=64)
    ap.add_argument("--max-edits", type=int, default=64)
    ap.add_argument("--seed", type=int, default=407)
    ap.add_argument("--mask-ratio", type=float, default=.5)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--gallery", default=None,
                    help="同图全部 caption 的 JSON（rows[].row + rows[].captions，按 --eval-pt 行对齐）；"
                         "给定时负词还要满足「不在该图任何 caption 的 token id 中」")
    ap.add_argument("--manifest", default=None,
                    help="审核后编辑位清单（--audit-out 写出的 audited_pairs.json）；"
                         "给定则只测清单里的 (row, position, w, w')，不再自行过滤")
    ap.add_argument("--audit-out", default=None,
                    help="构造审核配对并写入该目录（audited_pairs.json / audit_summary.json）")
    ap.add_argument("--audit-only", action="store_true",
                    help="配合 --audit-out：写完审核配对后立即退出，不做前向")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.set_num_threads(max(1, args.threads))

    from dev.common.ckpt import build_model, restore_tok
    from dev.common.eval_set import load_fixed_eval
    from dev.common.stats import paired_effect_summary
    from model.config import config_from_checkpoint
    from training.losses import text_reconstruction_loss
    from training.train import _parse_minimal_pair_lexicon

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    blob.pop("optimizer", None)
    blob.pop("flow_optimizer", None)
    model = None
    if args.audit_only:
        # 审核配对只依赖词表，不必构建 0.3B 模型。
        cfg = config_from_checkpoint(blob["cfg"])
        tok = restore_tok(blob)
        if tok is None:
            raise SystemExit("checkpoint 没有 tokenizer_meta")
    else:
        cfg, tok, model = build_model(blob, torch.device(args.device), eval_mode=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    pad, mask = tok.pad_id, tok.mask_id
    pairs, kept, dropped = _parse_minimal_pair_lexicon(tok, args.pairs, pad, mask)
    partner = {int(a): int(b) for a, b in pairs.tolist()}
    partner.update({int(b): int(a) for a, b in pairs.tolist()})
    if not partner:
        raise SystemExit("no valid one-token pairs")

    images, text_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)
    text_len = int(getattr(cfg, "text_len", 0) or text_ids.size(1))

    def word_of_id(kept_entries):
        out = {}
        for entry in kept_entries:
            for part in str(entry).split(":"):
                word, _, ident = part.strip().rpartition("=")
                if word and ident.isdigit():
                    out.setdefault(int(ident), word.strip())
        return out

    id_word = word_of_id(kept)

    def load_gallery(path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        groups = {}
        for item in data.get("rows") or []:
            if not item:
                continue
            groups[int(item["row"])] = [str(c) for c in item.get("captions") or []]
        return groups

    def scene_ids(group):
        """同图全部 caption 的 token id 并集（含目标句本身）；按 id 判断，不按字符串。"""
        out = set()
        for text in group:
            out.update(int(t) for t in tok.encode(text, text_len) if int(t) != pad)
        return out

    def audited_candidates(r, groups):
        """同句过滤 + （有 gallery 时）同图全部 caption 负词过滤。返回 (candidates, drops)。"""
        ids = text_ids[r]
        valid = ids != pad
        present = {int(t) for t in ids.tolist() if int(t) != pad}
        group = groups.get(r) if groups is not None else None
        scene = scene_ids(group) if group else None
        out, drops = [], {"src_not_unique_in_sentence": 0, "neg_in_own_sentence": 0,
                          "neg_in_other_same_image_captions": 0, "src_not_in_lexicon": 0}
        for j in range(ids.numel()):
            if not bool(valid[j]):
                continue
            src = int(ids[j])
            if src not in partner:
                drops["src_not_in_lexicon"] += 1
                continue
            dst = partner[src]
            if int(((ids == src) & valid).sum()) != 1:
                drops["src_not_unique_in_sentence"] += 1
                continue
            if dst in present:
                drops["neg_in_own_sentence"] += 1
                continue
            if scene is not None and dst in scene:
                drops["neg_in_other_same_image_captions"] += 1
                continue
            out.append((j, src, dst))
        return out, drops

    gallery = load_gallery(args.gallery) if args.gallery else None
    if gallery is not None:
        have = sum(1 for r in range(images.size(0)) if gallery.get(r))
        print(f"[minimal_pair_delta] gallery 覆盖 {have}/{images.size(0)} 行；"
              f"每行 caption 数分布 "
              f"{sorted({len(v) for v in gallery.values()})}", file=sys.stderr)

    if args.audit_out:
        if gallery is None:
            raise SystemExit("--audit-out 需要 --gallery（同图全部 caption）")
        rows_out, totals = [], {"src_not_unique_in_sentence": 0, "neg_in_own_sentence": 0,
                                "neg_in_other_same_image_captions": 0, "src_not_in_lexicon": 0}
        n_base_rows = n_aud_rows = n_base_pos = n_aud_pos = 0
        n_caption0_verified = 0
        caption_count_hist = {}
        for r in range(images.size(0)):
            group = gallery.get(r) or []
            caption_count_hist[str(len(group))] = caption_count_hist.get(str(len(group)), 0) + 1
            base, drops = audited_candidates(r, None)
            cand, drops_aud = audited_candidates(r, gallery)
            for k, v in drops_aud.items():
                totals[k] = totals.get(k, 0) + v
            # 目标句必须是该图第 0 条 caption：用 token id 逐位核对。
            if group and torch.equal(
                    torch.tensor(tok.encode(group[0], text_len), dtype=text_ids.dtype),
                    text_ids[r]):
                n_caption0_verified += 1
            n_base_pos += len(base)
            n_aud_pos += len(cand)
            if base:
                n_base_rows += 1
            if cand:
                n_aud_rows += 1
            if base or cand:
                rows_out.append({
                    "row": r,
                    "n_captions": len(group),
                    "caption": captions[r] if r < len(captions) else "",
                    "edits": [{"position": j, "src": s, "dst": d,
                               "src_word": id_word.get(s), "dst_word": id_word.get(d)}
                              for j, s, d in cand],
                    "base_positions": len(base),
                    "dropped": {k: v for k, v in drops_aud.items() if v},
                })
        n_rows = int(images.size(0))
        pairs_payload = {
            "schema": "c407-audited-pairs/v1",
            "eval_pt": args.eval_pt,
            "eval_pt_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
            "gallery": args.gallery,
            "gallery_sha256": hashlib.sha256(Path(args.gallery).read_bytes()).hexdigest(),
            "lexicon_pairs": len(pairs),
            "seed": args.seed, "mask_ratio": args.mask_ratio,
            "sentence_rule": "目标句 = 该图第 0 条 caption（= eval text_ids 行）",
            "filters": ("w 在同句有效 token 中唯一；w' 不在同句；w' 不在该图任何标注 "
                        "caption 的 token id 中（同图全部 caption，按 id 判断）"),
            "rows": rows_out,
        }
        summary = {
            "schema": "c407-audit-summary/v1",
            "eval_pt": args.eval_pt,
            "gallery": args.gallery,
            "n_rows": n_rows,
            "captions_per_row_histogram": caption_count_hist,
            "sentence_is_caption0_verified": n_caption0_verified,
            "baseline": {"rows_with_candidate": n_base_rows,
                         "row_rate": n_base_rows / max(1, n_rows),
                         "positions": n_base_pos},
            "audited": {"rows_with_candidate": n_aud_rows,
                        "row_rate": n_aud_rows / max(1, n_rows),
                        "positions": n_aud_pos,
                        "positions_per_row": n_aud_pos / max(1, n_rows)},
            "drop_reasons": totals,
            "boundary": ("只做「w' 不在该图的任何标注 caption 中」的文本级审核，"
                         "不证明 w' 在图上为假，也不证明该位置可学；mask 命中的编辑位在探针"
                         "阶段再筛一次（ratio=%.2f, seed=%d）。" % (args.mask_ratio, args.seed)),
        }
        outdir = Path(args.audit_out)
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "audited_pairs.json").write_text(
            json.dumps(pairs_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (outdir / "audit_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.audit_only:
            return 0

    manifest_map = None
    if args.manifest:
        mb = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        manifest_map = {}
        for item in mb.get("rows") or []:
            row = int(item["row"])
            edits = [(int(e["position"]), int(e["src"]), int(e["dst"]))
                     for e in item.get("edits") or []]
            if edits:
                manifest_map[row] = edits
        for row, edits in manifest_map.items():
            for _j, s, d in edits:
                if partner.get(s) != d:
                    raise SystemExit(f"manifest 行 {row} 的 {s}->{d} 不在给定词对中")

    g = torch.Generator().manual_seed(args.seed)
    records = []
    scanned = 0
    start = max(0, args.skip)
    stop = min(images.size(0), start + args.scan_images)
    if stop <= start:
        raise SystemExit("empty scan window")
    n_window = stop - start
    if args.donor_offset and (n_window < 2 or args.donor_offset % n_window == 0):
        raise SystemExit("donor control requires a nonzero offset modulo a window of at least two images")
    source_cache = {}

    def image_source(row):
        if row not in source_cache:
            image = images[row:row+1].float().div(255.0).to(args.device)
            source_cache[row] = model.image_online(image)
        return source_cache[row]

    if manifest_map is not None:
        row_order = [r for r in range(start, stop) if manifest_map.get(r)]
        if not row_order:
            raise SystemExit("manifest 在扫描窗内没有任何编辑位")
    else:
        row_order = list(range(start, stop))

    for r in row_order:
        ids = text_ids[r]
        valid = ids != pad
        if manifest_map is not None:
            candidates = list(manifest_map[r])
        else:
            candidates, _drops = audited_candidates(r, gallery)
        if not candidates:
            continue
        scanned += 1
        clean = ids.unsqueeze(0).to(args.device)
        # Fixed random target mask; evaluate only sampled/replaced positions.
        target_mask = ((torch.rand(ids.shape, generator=g) < args.mask_ratio)
                       & valid).unsqueeze(0).to(args.device)
        q = clean.clone()
        q[target_mask] = mask
        with torch.no_grad():
            q_z, _ = model.text_online(q, pad_id=pad)

            def decoder_logits(source_z, source_valid, zero_attention=False):
                def zero_attend(_q, source, _sv):
                    return source.new_zeros(
                        (source.size(0), _q.size(1), model.txt_from_img.dim))

                if zero_attention:
                    with mock.patch.object(model.txt_from_img, "_attend", side_effect=zero_attend):
                        read_z = model.txt_from_img(
                            q_z, source_z, q_valid=valid.unsqueeze(0),
                            source_valid=source_valid)
                else:
                    read_z = model.txt_from_img(
                        q_z, source_z, q_valid=valid.unsqueeze(0),
                        source_valid=source_valid)
                _, logits, loss_mask = text_reconstruction_loss(
                    model.text_decoder, read_z, clean, pad, source_is_text=False,
                    valid=valid.unsqueeze(0), loss_valid=target_mask)
                return logits, loss_mask

            src_z, src_valid = image_source(r)
            own_logits, ce_mask = decoder_logits(src_z, src_valid)
            prior_logits, _ = decoder_logits(src_z, src_valid, zero_attention=True)
            donor_row = ((start + (r - start + args.donor_offset) % n_window)
                         if args.donor_offset else None)
            if donor_row is not None:
                donor_z, donor_valid = image_source(donor_row)
                donor_logits, donor_mask = decoder_logits(donor_z, donor_valid)
                if not torch.equal(ce_mask, donor_mask):
                    raise RuntimeError("donor forward changed the target position mask")
            else:
                donor_logits = None
        positions = ce_mask[0].nonzero(as_tuple=False).flatten().tolist()
        for j, src, dst in candidates:
            if not bool(target_mask[0, j]):
                continue
            if j not in positions:
                continue
            idx = positions.index(j)
            lo, lp = own_logits[idx].float(), prior_logits[idx].float()
            target_ids = torch.tensor([src, dst], device=args.device)

            def pair_ce(logits):
                return [float(F.cross_entropy(logits, t)) for t in target_ids]

            ce_w, ce_v = pair_ce(lo)
            pr_w, pr_v = pair_ce(lp)
            gap = ce_v - ce_w
            gap_prior = pr_v - pr_w
            record = {
                "row": r, "position": j, "src": src, "dst": dst,
                "own_ce_w": ce_w, "own_ce_v": ce_v,
                "prior_ce_w": pr_w, "prior_ce_v": pr_v,
                "g": gap, "g_prior": gap_prior, "delta": gap - gap_prior,
                "caption": captions[r] if r < len(captions) else "",
            }
            if donor_logits is not None:
                ld = donor_logits[idx].float()
                do_w, do_v = pair_ce(ld)
                gap_donor = do_v - do_w
                record.update({
                    "donor_row": donor_row,
                    "donor_caption": captions[donor_row] if donor_row < len(captions) else "",
                    "donor_ce_w": do_w, "donor_ce_v": do_v,
                    "g_donor": gap_donor,
                    "delta_donor": gap_donor - gap_prior,
                    "own_minus_donor_gap": gap - gap_donor,
                    "own_minus_donor_delta": (gap - gap_prior) - (gap_donor - gap_prior),
                })
            records.append(record)
            if len(records) >= args.max_edits:
                break
        if len(records) >= args.max_edits:
            break

    out = {
        "schema": "c407-minimal-pair-delta/v1",
        "ckpt": args.ckpt,
        "ckpt_sha256": hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest(),
        "eval_pt": args.eval_pt,
        "eval_pt_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
        "eval_meta": eval_meta, "skip": args.skip, "seed": args.seed,
        "mask_ratio": args.mask_ratio, "pair_variants": len(pairs),
        "donor_offset": args.donor_offset,
        "kept_pairs": kept, "dropped_pairs": dropped,
        "scanned_candidate_images": scanned, "records": records,
        "gallery": args.gallery,
        "gallery_sha256": (hashlib.sha256(Path(args.gallery).read_bytes()).hexdigest()
                           if args.gallery else None),
        "manifest": args.manifest,
        "manifest_sha256": (hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
                            if args.manifest else None),
        "edit_position_rule": ("manifest（审核后编辑位）" if manifest_map is not None
                               else ("同图全部 caption 负词过滤后的同句候选" if gallery
                                     else "same-sentence filters only")),
        "boundary": (("same-image all-caption negative filter applied; w' absent from every "
                      "annotated caption of that image by token id, which does not prove w' is "
                      "visually false, and the eligible subset is not random; ")
                     if (manifest_map is not None or gallery) else
                     ("same-sentence filters only; no same-scene other-caption filter "
                      "unless input was prefiltered; ")) +
                    ("delta is relative to zero-attention, not proof of other-image "
                     "specificity, visual truth, semantic alignment or generalization; "
                     "donor is only a deterministic other-image control and need not "
                     "be a semantically invalid referent; CIs cover sampled rows only "
                     "and the mask realisation is redrawn when the eligible set changes"),
    }
    if records:
        rows = [x["row"] for x in records]
        summary = {
            "g": paired_effect_summary([x["g"] for x in records], rows,
                                  bootstrap=args.bootstrap, seed=args.seed + 405),
            "g_prior": paired_effect_summary([x["g_prior"] for x in records], rows,
                                        bootstrap=args.bootstrap, seed=args.seed + 406),
            "delta": paired_effect_summary([x["delta"] for x in records], rows,
                                     bootstrap=args.bootstrap, seed=args.seed + 407),
        }
        if all("g_donor" in x for x in records):
            summary["g_donor"] = paired_effect_summary(
                [x["g_donor"] for x in records], rows,
                bootstrap=args.bootstrap, seed=args.seed + 408)
            summary["delta_donor"] = paired_effect_summary(
                [x["delta_donor"] for x in records], rows,
                bootstrap=args.bootstrap, seed=args.seed + 409)
            summary["own_minus_donor_gap"] = paired_effect_summary(
                [x["own_minus_donor_gap"] for x in records], rows,
                bootstrap=args.bootstrap, seed=args.seed + 410)
            summary["own_minus_donor_delta"] = paired_effect_summary(
                [x["own_minus_donor_delta"] for x in records], rows,
                bootstrap=args.bootstrap, seed=args.seed + 411)
            # Exact §2.2.128(128.6): reference prior cancels per edit.
            err = max(abs(x["own_minus_donor_delta"] - x["own_minus_donor_gap"])
                      for x in records)
            summary["donor_identity_max_abs_err"] = err
        out["summary"] = summary
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out.get("summary", {"n": 0}), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
