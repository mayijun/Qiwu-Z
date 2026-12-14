#!/usr/bin/env python
"""只读诊断 JEPA 预测残差：噪声样偏离、跨窗稳定性与上下文可约性。

通用工具：checkpoint 与数据路径必须显式传入，不绑定任何 run。对每个
modality × context 级别，在**相同查询位**上比较预测与 EMA clean target：

1. leave-one-window-out 对角二阶矩白化；
2. 各 window 残差谱与跨 window 主子空间重叠；
3. less→more context 的配对能量变化 rho；
4. pooled 目标置换的描述性零基线。

三种 context 协议：
  visible-fraction：固定 query，按固定随机顺序嵌套恢复其余非 query 内容；
  mask-ratio：固定 query，每个级别独立采样非 query 内容（非严格嵌套）；
  clean-oracle：0=无额外上下文，1=暴露完整干净输入（答案泄漏上界）。

图像输入 mask=True 表示遮蔽 patch；文本 query 位置替换为 mask_id。target
只编码一次并复用。脚本不训练、不写 M̄、不改变模型权重，也不把 token
行数当作独立样本数。

示例：
  PYTHONPATH=. .venv/bin/python dev/diag_residual_surprise.py CKPT \
    --eval-pt /path/eval_fixed_512.pt --max-samples 32 \
    --levels 0,0.5,1 --json /tmp/residual.json

远程只有 checkpoint/manifest 时可用 --manifest 替代 --eval-pt。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, make_batch_fn  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.common.surprise import (  # noqa: E402
    cross_window_whitening, energy_summary, pooled_sequence_rows,
    quadrant_counts, reducibility, residual_rows, spectral_summary,
    target_swap_summary,
)


def parse_levels(text):
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            value = float(part)
            if not 0.0 <= value <= 1.0:
                raise argparse.ArgumentTypeError("context 比例必须在 [0,1]")
            values.append(value)
    if len(values) < 2:
        raise argparse.ArgumentTypeError("至少需要两个逗号分隔级别")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise argparse.ArgumentTypeError("levels 必须严格递增（可见上下文增加）")
    return values


def _ranks(scores):
    return torch.argsort(torch.argsort(scores, dim=1), dim=1)


def make_query_masks(valid_i, valid_t, txt, mask_id, ratio, generator):
    """每行选择固定数量的查询位；查询集合在所有 context 级别不变。"""
    def select(valid):
        scores = torch.rand(valid.shape, device=valid.device, generator=generator)
        scores = scores.masked_fill(~valid, float("inf"))
        counts = valid.sum(dim=1)
        n_query = torch.ceil(counts.to(torch.float32) * float(ratio)).to(torch.long)
        n_query = torch.minimum(n_query, counts)
        n_query = torch.where(counts > 0, n_query.clamp_min(1), n_query)
        return valid & (_ranks(scores) < n_query[:, None])

    image_query = select(valid_i)
    text_eligible = valid_t & (txt != int(mask_id))
    text_query = select(text_eligible)
    return image_query, text_query


class ContextBuilder:
    def __init__(self, txt, valid_i, valid_t, image_query, text_query,
                 mask_id, pad_id, generator, protocol, context_mode="clean",
                 permutation_seed=284):
        self.txt = txt
        self.valid_i = valid_i
        self.valid_t = valid_t
        self.image_query = image_query
        self.text_query = text_query
        self.mask_id = int(mask_id)
        self.pad_id = int(pad_id)
        self.generator = generator
        self.protocol = protocol
        if context_mode not in ("clean", "text_within_row_permute"):
            raise ValueError(f"unknown context_mode={context_mode}")
        self.context_mode = context_mode
        self.permutation_generator = torch.Generator(device=txt.device).manual_seed(
            int(permutation_seed))
        self.image_candidates = valid_i & ~image_query
        self.text_candidates = (
            valid_t & ~text_query
            & (txt != self.mask_id) & (txt != self.pad_id))
        self.image_order = torch.rand(valid_i.shape, device=txt.device, generator=generator)
        self.text_order = torch.rand(txt.shape, device=txt.device, generator=generator)

    @staticmethod
    def _nested_keep(candidates, order, fraction):
        if fraction <= 0.0:
            return torch.zeros_like(candidates)
        if fraction >= 1.0:
            return candidates
        scores = order.masked_fill(~candidates, float("inf"))
        counts = candidates.sum(dim=1)
        keep_n = torch.floor(counts.to(torch.float32) * fraction).to(torch.long)
        return candidates & (_ranks(scores) < keep_n[:, None])

    @staticmethod
    def _independent_keep(candidates, generator, fraction):
        if fraction <= 0.0:
            return torch.zeros_like(candidates)
        if fraction >= 1.0:
            return candidates
        noise = torch.rand(candidates.shape, device=candidates.device,
                           generator=generator)
        return candidates & (noise < fraction)

    def build(self, level):
        """返回图像 mask(True=遮蔽)、文本 ids、oracle 标志和显式可见 mask。"""
        oracle_all = self.protocol == "clean-oracle" and level >= 1.0
        if oracle_all:
            visible_i = self.valid_i.clone()
            visible_t = self.valid_t.clone()
            return None, self.txt, True, (visible_i, visible_t)
        if self.protocol == "clean-oracle":
            keep_i = torch.zeros_like(self.image_candidates)
            keep_t = torch.zeros_like(self.text_candidates)
        elif self.protocol == "visible-fraction":
            keep_i = self._nested_keep(self.image_candidates, self.image_order, level)
            keep_t = self._nested_keep(self.text_candidates, self.text_order, level)
        else:
            keep_i = self._independent_keep(self.image_candidates, self.generator, level)
            keep_t = self._independent_keep(self.text_candidates, self.generator, level)
        image_mask = self.image_query | (self.image_candidates & ~keep_i)
        # Text must mask BOTH query and unselected context candidates.  A
        # query-only mask accidentally leaks the whole sentence at level=0.
        txt_ctx = self.txt.clone()
        text_to_mask = self.text_query | self.text_candidates
        txt_ctx[text_to_mask] = self.mask_id
        if keep_t.any():
            if self.context_mode == "clean":
                txt_ctx[keep_t] = self.txt[keep_t]
            else:
                # Permute only among positions visible at THIS level.  Query,
                # mask/pad positions, token multiset and keep mask stay fixed.
                # A separate RNG stream preserves clean-arm masks under a
                # matched seed.  B is normally 1 but this also works per row.
                txt_ctx[keep_t] = self.txt[keep_t]
                for row in range(self.txt.size(0)):
                    positions = torch.nonzero(keep_t[row], as_tuple=False).flatten()
                    if positions.numel() > 1:
                        perm = torch.randperm(
                            positions.numel(), generator=self.permutation_generator,
                            device=positions.device)
                        original = self.txt[row, positions]
                        txt_ctx[row, positions] = original[perm]
        visible_i = self.valid_i & ~image_mask
        return image_mask, txt_ctx, False, (visible_i, keep_t)


def _batches(args, cfg, tok, device):
    if args.eval_pt:
        images, ids, _captions, _meta = load_fixed_eval(args.eval_pt)
        if images.shape[0] < 1:
            raise ValueError("eval-pt 为空")
        total = int(images.shape[0])
        skip = int(args.skip_samples)
        if skip < 0 or skip >= total:
            raise ValueError(f"--skip-samples 必须在 [0,{total - 1}]")
        n = min(total - skip, int(args.max_samples or total - skip))
        for offset in range(0, n, int(args.batch_size)):
            start = skip + offset
            end = min(skip + n, start + int(args.batch_size))
            yield (images[start:end].float().to(device) / 255.0,
                   ids[start:end].long().to(device),
                   {"window": offset // int(args.batch_size),
                    "index_start": start, "index_end": end})
        return
    if not args.manifest:
        raise ValueError("必须提供 --eval-pt 或 --manifest")
    batch_fn, _ = make_batch_fn(
        cfg, tok, args.manifest, int(args.batch_size), device, seed=args.seed)
    for window in range(int(args.max_batches)):
        img, txt = batch_fn()
        yield img, txt, {"window": window, "index_start": None, "index_end": None}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not (value == value and abs(value) != float("inf")):
        return None
    return value


def render(report):
    lines = [
        f"ckpt={report['ckpt']} step={report['step']} protocol={report['protocol']}",
        f"levels={report['levels']} ridge={report['whitening']['ridge']} "
        f"spectral_k={report['spectral_k']}",
        "注意: token 行不是独立样本；rho 是固定模型的上下文敏感性，不是噪声真值。",
    ]
    if report["protocol"] == "clean-oracle":
        lines.append("WARNING: level=1 直接暴露干净答案，仅是信息泄漏上界，不是可学习上下文。")
    for modality, entry in report["modalities"].items():
        lines.append(f"\n[{modality}] d={entry['d']} "
                     f"effective_query_fraction={entry['effective_query_fraction_of_valid']}")
        for level, energy in zip(report["levels"], entry["energy"]):
            value = energy.get("mean_window_energy") if energy.get("valid") else None
            lines.append(f"  level {level:g}: mean window cosine distance="
                         f"{value:.6f}" if value is not None else f"  level {level:g}: INVALID")
        red = entry["reducibility"]
        if red.get("valid"):
            lines.append(
                f"  reducibility {report['levels'][0]:g}→{report['levels'][-1]:g}: "
                f"rho={red['rho']:+.4f} improved={red['improved_windows']}/"
                f"{red['comparable_windows']} ΔE={red['delta_more_minus_less']:+.3e}")
        else:
            lines.append(f"  reducibility INVALID: {red.get('reason')}")
        for level, white in zip(report["levels"], entry["whitening_by_level"]):
            if white.get("valid"):
                ex = [f["excess_over_d_mean"] for f in white["folds"]
                      if f.get("score_mean") is not None]
                mean_ex = sum(ex) / len(ex) if ex else float("nan")
                lines.append(f"  whitening level {level:g}: mean excess over d={mean_ex:+.3f} "
                             f"({white['n_scored_windows']}/{white['n_windows']} folds)")
            else:
                lines.append(f"  whitening level {level:g}: INVALID {white.get('reason')}")
        spec = entry["spectral"]
        if spec.get("valid") and spec.get("mean_pair_overlap") is not None:
            lines.append(
                f"  residual subspace overlap={spec['mean_pair_overlap']:.3f} "
                f"(k={spec['k_effective']}, random ref≈"
                f"{spec['random_subspace_reference_k_over_d']:.3f})")
        swap = entry["pooled_target_swap"]
        if swap.get("valid"):
            lines.append(f"  pooled target permutation: null−own={swap['null_minus_own']:+.5f} "
                         f"own={swap['own_cosine_distance']:.5f}")
        quad = entry["quadrants"]
        if quad.get("valid"):
            lines.append(f"  first-level window quadrants: {quad['counts']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ckpt")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--eval-pt", help="export_eval_set.py 生成的固定 uint8 评测集")
    data.add_argument("--manifest", help="真实数据流 manifest（与 --eval-pt 二选一）")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="固定 eval-pt 最多取多少对；0=全部")
    parser.add_argument("--skip-samples", type=int, default=0,
                        help="固定 eval-pt 起始行偏移，用于不重叠第二窗口")
    parser.add_argument("--max-batches", type=int, default=8,
                        help="manifest 模式读取多少个 batch/window")
    parser.add_argument("--query-ratio", type=float, default=0.5,
                        help="固定查询 patch/token 比例；不会随 context level 改变")
    parser.add_argument("--levels", type=parse_levels, default=[0.0, 1.0],
                        help="非 query 内容保留比例，严格递增；clean-oracle 用 0,1")
    parser.add_argument("--protocol", choices=("visible-fraction", "mask-ratio", "clean-oracle"),
                        default="visible-fraction")
    parser.add_argument("--text-context-mode", choices=("clean", "within-row-permute"),
                        default="clean",
                        help="within-row-permute: shuffle only visible non-query text tokens at each level")
    parser.add_argument("--permutation-seed", type=int, default=284)
    parser.add_argument("--whiten-ridge", type=float, default=0.1)
    parser.add_argument("--whiten-floor", type=float, default=1e-6)
    parser.add_argument("--spectral-k", type=int, default=8)
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=277)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json", dest="json_path")
    parser.add_argument("--residual-dump-dir",
                        help="可选：把逐序列查询残差保存到该目录，供跨切片/低秩校准")
    parser.add_argument("--dump-level", type=float, default=0.0,
                        help="导出哪个 context level；默认 0（与异常主分析一致）")
    args = parser.parse_args(argv)
    if args.protocol == "clean-oracle" and args.levels != [0.0, 1.0]:
        parser.error("clean-oracle 必须使用 --levels 0,1")
    if not Path(args.ckpt).is_file():
        parser.error(f"checkpoint 不存在: {args.ckpt}")
    if not 0.0 < args.query_ratio <= 1.0:
        parser.error("--query-ratio 必须在 (0,1]")
    if args.batch_size < 1 or args.max_batches < 1:
        parser.error("batch-size/max-batches 必须为正")
    if not 0.0 <= args.whiten_ridge < 1.0:
        parser.error("--whiten-ridge 必须在 [0,1)")
    if args.whiten_floor < 0.0:
        parser.error("--whiten-floor 必须非负")
    if args.dump_level not in args.levels:
        parser.error("--dump-level 必须是 --levels 中的一个值")

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    if tok is None:
        raise RuntimeError("checkpoint 缺少 tokenizer_meta；无法安全构造文本输入")
    pad_id = int(tok.pad_id)
    mask_id = int(tok.mask_id)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    levels = args.levels
    collected = {m: {level: [] for level in levels} for m in ("image", "text")}
    pooled = {m: {level: [] for level in levels} for m in ("image", "text")}
    d_seen = {}
    query_totals = {m: [0, 0] for m in ("image", "text")}
    dump_samples = {m: [] for m in ("image", "text")}
    n_batches = 0

    with torch.no_grad():
        for img, txt, meta in _batches(args, cfg, tok, device):
            target_i, target_valid_i = model.image_target(img)
            target_t, target_valid_t = model.text_target(txt, pad_id=pad_id)
            valid_i = target_valid_i.to(device=device, dtype=torch.bool)
            valid_t = target_valid_t.to(device=device, dtype=torch.bool)
            if target_i.shape[:2] != valid_i.shape:
                raise RuntimeError("image target valid 与 token 形状不一致")
            generator = torch.Generator(device=device).manual_seed(
                int(args.seed) + int(meta["window"]))
            image_query, text_query = make_query_masks(
                valid_i, valid_t, txt, mask_id, args.query_ratio, generator)
            builder = ContextBuilder(
                txt, valid_i, valid_t, image_query, text_query,
                mask_id, pad_id, generator, args.protocol,
                context_mode=("text_within_row_permute"
                              if args.text_context_mode == "within-row-permute"
                              else "clean"),
                permutation_seed=int(args.permutation_seed) + int(meta["window"]))
            for level in levels:
                image_mask, txt_ctx, oracle_all, _visible = builder.build(level)
                z_i, _ = model.image_online(img, mask=image_mask)
                z_t, _ = model.text_online(txt_ctx, pad_id=pad_id)
                pred_i = model.predictor(z_i.float())
                pred_t = model.predictor(z_t.float())
                for modality, pred, target, valid, query in (
                        ("image", pred_i, target_i, valid_i, image_query),
                        ("text", pred_t, target_t, valid_t, text_query)):
                    if pred.shape != target.shape:
                        raise RuntimeError(f"{modality} pred/target shape mismatch")
                    score_mask = query & valid
                    row = residual_rows(pred, target, score_mask, sequence_valid=valid)
                    row["window"] = int(meta["window"])
                    row["index_start"] = meta["index_start"]
                    row["index_end"] = meta["index_end"]
                    row["oracle_answer_exposed"] = bool(oracle_all)
                    if row["nonfinite"]:
                        raise RuntimeError(f"{modality} level={level} 出现非有限残差")
                    if args.residual_dump_dir and level == args.dump_level:
                        from dev.common.residual_calibration import sequence_samples_from_row
                        dump_samples[modality].extend(sequence_samples_from_row(row, meta))
                    collected[modality][level].append(row)
                    pp, yy = pooled_sequence_rows(pred, target, score_mask)
                    if pp.numel():
                        pooled[modality][level].append((pp, yy))
                    d_seen[modality] = row["d"]
                    query_totals[modality][0] += int(score_mask.sum())
                    query_totals[modality][1] += int(valid.sum())
            n_batches += 1

    report = {
        "ckpt": str(args.ckpt),
        "step": (blob.get("step") or blob.get("global_step")
                 or blob.get("train_state", {}).get("step")),
        "protocol": args.protocol,
        "text_context_mode": args.text_context_mode,
        "permutation_seed": int(args.permutation_seed),
        "levels": levels,
        "query_ratio": args.query_ratio,
        "eval_skip_samples": int(args.skip_samples) if args.eval_pt else None,
        "eval_max_samples": int(args.max_samples) if args.eval_pt else None,
        "n_batches": n_batches,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "spectral_k": args.spectral_k,
        "whitening": {"ridge": args.whiten_ridge, "floor": args.whiten_floor},
        "scope": "read-only same-query JEPA residual; no training/Mbar/ckpt writes",
        "modalities": {},
    }
    for modality in ("image", "text"):
        by_level = [collected[modality][level] for level in levels]
        d = d_seen.get(modality, cfg.dim)
        pred_pooled = [torch.cat([p for p, _ in pooled[modality][level]], dim=0)
                       if pooled[modality][level] else torch.empty(0, d)
                       for level in levels]
        target_pooled = [torch.cat([y for _, y in pooled[modality][level]], dim=0)
                         if pooled[modality][level] else torch.empty(0, d)
                         for level in levels]
        white_by_level = [cross_window_whitening(
            windows, ridge=args.whiten_ridge, floor=args.whiten_floor)
            for windows in by_level]
        reduction = reducibility(by_level[0], by_level[-1])
        report["modalities"][modality] = {
            "d": d_seen.get(modality),
            "effective_query_fraction_of_valid": (
                query_totals[modality][0] / max(query_totals[modality][1], 1)),
            "query_tokens": query_totals[modality][0],
            "valid_tokens": query_totals[modality][1],
            "energy": [energy_summary(windows) for windows in by_level],
            "reducibility": reduction,
            "whitening_by_level": white_by_level,
            "spectral": spectral_summary(by_level[0], k=args.spectral_k),
            "pooled_target_swap": target_swap_summary(
                pred_pooled[-1], target_pooled[-1],
                permutations=args.permutations, seed=args.seed),
            "quadrants": quadrant_counts(white_by_level[0], reduction),
        }

    print(render(report))
    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        print(f"\nJSON: {path}")
    if args.residual_dump_dir:
        directory = Path(args.residual_dump_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for modality, samples in dump_samples.items():
            payload = {
                "schema": "jepa-residual-samples/v1",
                "ckpt": str(args.ckpt),
                "step": report["step"],
                "modality": modality,
                "level": float(args.dump_level),
                "protocol": args.protocol,
                "text_context_mode": args.text_context_mode,
                "query_ratio": args.query_ratio,
                "length_semantics": "length=full valid target positions; query_length=selected query rows",
                "seed": args.seed,
                "split": {
                    "eval_pt": args.eval_pt,
                    "skip_samples": args.skip_samples,
                    "max_samples": args.max_samples,
                    "manifest": args.manifest,
                },
                "samples": samples,
            }
            target = directory / f"{modality}.pt"
            torch.save(payload, target)
            print(f"RESIDUAL_DUMP {modality}: {target} sequences={len(samples)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
