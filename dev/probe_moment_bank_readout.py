#!/usr/bin/env python
"""C232/§2.2.45 同队列双读出：精确 InfoNCE vs 二阶矩 Bank。

通用只读工具，不写模型权重、不训练。两种用法：

1. ``--rows PT``：PT 为 ``{image,text}`` 的样本级原始 pooled 行（可带
   ``meta``），适合对已保存特征做快速协议检查。
2. ``--ckpt CKPT --manifest MANIFEST``：加载完整训练 checkpoint（保留
   sample_contrast 头与 FIFO），在真实 eval 流上采集 pooled Z，并分别用
   ckpt 队列和因果历史窗口比较读出。

对每个 query 与每个候选负键集合，记录：

- exact：真实负键 logsumexp / softmax 倾斜均值（BK-2）；
- moment：``n, μ, Σ`` 的高斯/二阶 cumulant 代理（BK-6/7）；
- mean：只用 ``μ``、忽略 ``Σq`` 的消融。

梯度比较统一在 L2 归一化的切空间进行：``g_tan = g - q(q·g)``。
这是表示空间诊断，不是编码器参数梯度、Adam 更新、收敛或语义证据。

示例：
  python dev/probe_moment_bank_readout.py --rows features.pt \
      --output readout.json --queue-sizes 32,128

  python dev/probe_moment_bank_readout.py --ckpt run.pt \
      --manifest data.json --samples 256 --use-ckpt-queue \
      --output readout.json --features-out rows.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _stats(values):
    if not values:
        return {"n": 0}
    t = torch.as_tensor(values, dtype=torch.float64)
    return {
        "n": int(t.numel()),
        "mean": float(t.mean()),
        "median": float(t.median()),
        "p10": float(t.quantile(0.1)),
        "p90": float(t.quantile(0.9)),
    }


def compare_readouts(q, kp, neg, *, scale, eps=1e-12):
    """单 query 的 exact/moment/mean 损失与切向梯度。

    q/kp 为已归一化向量，neg 为 ``[M,d]`` 已归一化负键。返回可 JSON 化的
    标量；不反向传播，所有计算在 fp64/no_grad 下进行。
    """
    q = q.double()
    kp = kp.double()
    neg = neg.double()
    m = int(neg.size(0))
    if m < 2:
        raise ValueError("at least two negative keys are required")
    logits = float(scale) * (neg @ q)
    lse_neg = torch.logsumexp(logits, dim=0)
    p = torch.softmax(logits, dim=0)
    tilted = p @ neg
    pos_logit = float(scale) * float(q @ kp)
    p_pos = torch.sigmoid(lse_neg - pos_logit)
    g_exact = float(scale) * float(p_pos) * (tilted - kp)

    mu = neg.mean(dim=0)
    xc = neg - mu
    sigma = xc.t() @ xc / float(m)
    sq = sigma @ q
    quad = float(q @ sq)
    m_logit = (math.log(float(m)) + float(scale) * float(q @ mu)
               + 0.5 * float(scale) ** 2 * quad - pos_logit)
    p_mom = torch.sigmoid(torch.as_tensor(m_logit))
    # 纯 mean bank 有自己的一阶配分 m_mean，不能借用含 Σq 的 p_mom；
    # 另用精确 p_pos 固定门控，分解“概率校准误差”和“方向误差”。
    m_mean = math.log(float(m)) + float(scale) * float(q @ mu) - pos_logit
    p_mean = torch.sigmoid(torch.as_tensor(m_mean))
    base = mu + float(scale) * sq
    g_moment = float(scale) * float(p_mom) * (base - kp)
    g_mean = float(scale) * float(p_mean) * (mu - kp)
    g_moment_exactp = float(scale) * float(p_pos) * (base - kp)
    g_mean_exactp = float(scale) * float(p_pos) * (mu - kp)

    def tan(g):
        # q 已归一化；显式除以 q·q 以保持定义对数值舍入稳健。
        return g - q * ((q @ g) / (q @ q).clamp_min(eps))

    ge, gm, g0 = tan(g_exact), tan(g_moment), tan(g_mean)
    gm_ep, g0_ep = tan(g_moment_exactp), tan(g_mean_exactp)
    ge_norm = float(ge.norm())
    gm_norm = float(gm.norm())
    g0_norm = float(g0.norm())

    def cosine(a, b):
        denom = float(a.norm() * b.norm())
        return float(a @ b / denom) if denom > eps else None

    # BK-1：原始（未做切向投影）exact 梯度在 span{kp, μ, Σq} 上的投影外比例。
    # 用 lstsq 而不是正规方程，避免近共线时把数值误差当成“超出 3 维”。
    span = torch.stack([kp, mu, sq], dim=1)
    ge_raw_norm = float(g_exact.norm())
    if ge_raw_norm > eps:
        coef = torch.linalg.lstsq(span, g_exact.unsqueeze(1)).solution.squeeze(1)
        outside = float((g_exact - span @ coef).norm() / ge_raw_norm)
    else:
        outside = None

    exact_loss = float(-pos_logit + torch.logaddexp(
        torch.as_tensor(pos_logit, dtype=torch.float64), lse_neg))
    moment_loss = float(F.softplus(torch.as_tensor(m_logit, dtype=torch.float64)))
    mean_loss = float(F.softplus(torch.as_tensor(m_mean, dtype=torch.float64)))
    return {
        "exact_loss": exact_loss,
        "moment_loss": moment_loss,
        "mean_loss": mean_loss,
        "loss_gap_moment_minus_exact": moment_loss - exact_loss,
        "loss_gap_mean_minus_exact": mean_loss - exact_loss,
        "pos_logit": pos_logit,
        "neg_logit_mean": float(logits.mean()),
        "p_pos": float(p_pos),
        "ess_neg": float(1.0 / (p * p).sum()),
        "q_sigma_q": quad,
        "neg_mu_norm": float(mu.norm()),
        "g_exact_norm": ge_norm,
        "g_moment_norm": gm_norm,
        "g_mean_norm": g0_norm,
        "moment_exact_cos_tan": cosine(ge, gm),
        "mean_exact_cos_tan": cosine(ge, g0),
        "moment_exact_norm_ratio_tan": gm_norm / ge_norm if ge_norm > eps else None,
        "moment_exact_relerr_tan": (
            float((gm - ge).norm()) / ge_norm if ge_norm > eps else None),
        "mean_exact_relerr_tan": (
            float((g0 - ge).norm()) / ge_norm if ge_norm > eps else None),
        "moment_direction_exactp_cos_tan": cosine(ge, gm_ep),
        "mean_direction_exactp_cos_tan": cosine(ge, g0_ep),
        "moment_direction_exactp_relerr_tan": (
            float((gm_ep - ge).norm()) / ge_norm if ge_norm > eps else None),
        "mean_direction_exactp_relerr_tan": (
            float((g0_ep - ge).norm()) / ge_norm if ge_norm > eps else None),
        "cov_to_exact_norm_tan": (
            float((float(scale) * float(p_pos) * (float(scale) * sq))
                  .norm()) / ge_norm if ge_norm > eps else None),
        "outside_three_span_fraction": outside,
    }


def _summarize_records(records):
    numeric = {}
    for key in (
        "exact_loss", "moment_loss", "mean_loss",
        "loss_gap_moment_minus_exact", "loss_gap_mean_minus_exact", "p_pos",
        "ess_neg", "q_sigma_q", "g_exact_norm", "g_moment_norm",
        "moment_exact_cos_tan", "mean_exact_cos_tan",
        "moment_exact_norm_ratio_tan", "moment_exact_relerr_tan",
        "mean_exact_relerr_tan", "moment_direction_exactp_cos_tan",
        "mean_direction_exactp_cos_tan",
        "moment_direction_exactp_relerr_tan",
        "mean_direction_exactp_relerr_tan", "cov_to_exact_norm_tan",
        "outside_three_span_fraction",
    ):
        vals = [r[key] for r in records if r.get(key) is not None
                and math.isfinite(float(r[key]))]
        numeric[key] = _stats(vals)
    return numeric


def evaluate_stream(image_rows, text_rows, *, scale, queue_sizes,
                    max_queries=0, history_offset=0, center=False):
    """因果历史窗口：query i 的负键只用 i 之前的行。

    对 i2t，q=image[i]、kp=text[i]、neg=text[i-M:i]；t2i 对称。
    无 center 时每行先 L2 归一化。``center=True`` 时 query 与 key 分别使用
    **各自模态** i 之前全部行的均值（训练实现也是两个模态各自的队列均值），
    去中心后再归一化；不能把 image/text 两侧共用一个中心。
    """
    raw_i = image_rows.double()
    raw_t = text_rows.double()
    qi = F.normalize(raw_i, dim=1)
    kt = F.normalize(raw_t, dim=1)
    n = min(qi.size(0), kt.size(0))
    out = {"kind": "causal_history", "n_rows": n, "scale": scale,
           "center": bool(center), "queue_sizes": [], "records": []}
    for m in queue_sizes:
        m = int(m)
        if m < 2 or m >= n:
            continue
        directions = {}
        for direction, (qrows, krows, qraw, kraw) in {
            "i2t": (qi, kt, raw_i, raw_t),
            "t2i": (kt, qi, raw_t, raw_i),
        }.items():
            records = []
            indices = list(range(m + max(0, history_offset), n))
            if max_queries > 0:
                indices = indices[:int(max_queries)]
            for i in indices:
                if center:
                    qc = qraw[:i].mean(dim=0, keepdim=True)
                    kc = kraw[:i].mean(dim=0, keepdim=True)
                    q = F.normalize(qraw[i:i + 1] - qc, dim=1)[0]
                    kp = F.normalize(kraw[i:i + 1] - kc, dim=1)[0]
                    neg = F.normalize(kraw[i - m:i] - kc, dim=1)
                else:
                    q, kp, neg = qrows[i], krows[i], krows[i - m:i]
                rec = compare_readouts(q, kp, neg, scale=scale)
                rec.update(index=i, direction=direction, m=m)
                records.append(rec)
                out["records"].append(rec)
            directions[direction] = _summarize_records(records)
        out["queue_sizes"].append({"m": m, "directions": directions})
    return out


def project_head_rows(head, image_rows, text_rows):
    """用训练后的共享/独立头投影样本级 pooled 行，返回 CPU fp64。"""
    if head is None:
        raise ValueError("project_head_rows 需要 sample_contrast 头")
    param = next(head.parameters())
    device, dtype = param.device, param.dtype
    with torch.no_grad():
        pi = head.project(
            image_rows.to(device=device, dtype=dtype), "image").double().cpu()
        pt = head.project(
            text_rows.to(device=device, dtype=dtype), "text").double().cpu()
    return pi, pt


def evaluate_ckpt_queue(head, raw_i, raw_t, queue_i, queue_t, *,
                         scale, center=False, max_queries=0):
    """使用 checkpoint 中真实 FIFO 作为负键，当前行作为 query/正键。

    注意：FIFO 是训练分布的历史行，当前 eval 行与它不是同一数据流位置；
    本函数只比较同一固定键集合上的读出，不把它称为 eval 检索或无偏分布。
    若 ``center=True``，中心取每侧 FIFO 原始投影均值（与训练实现一致），
    并对 q/k 同时去中心后归一化。
    """
    if head is None:
        raise ValueError("--use-ckpt-queue 需要 checkpoint 中的 sample_contrast 头")
    param = next(head.parameters())
    head_device, head_dtype = param.device, param.dtype
    with torch.no_grad():
        proj_i = head.project(
            raw_i.to(device=head_device, dtype=head_dtype), "image").double().cpu()
        proj_t = head.project(
            raw_t.to(device=head_device, dtype=head_dtype), "text").double().cpu()
        hist_i = queue_i.snapshot().to(device=head_device, dtype=head_dtype)
        hist_t = queue_t.snapshot().to(device=head_device, dtype=head_dtype)
        kh_i = head.project(hist_i, "image").double().cpu()
        kh_t = head.project(hist_t, "text").double().cpu()
    n = min(proj_i.size(0), proj_t.size(0))
    if max_queries > 0:
        n = min(n, int(max_queries))
    out = {"kind": "checkpoint_fifo", "scale": scale, "center": bool(center),
           "queue_image": int(kh_i.size(0)), "queue_text": int(kh_t.size(0)),
           "n_queries": n, "directions": {}, "records": []}
    for direction, (qrows, kpos, knegs, qhist) in {
        "i2t": (proj_i, proj_t, kh_t, kh_i),
        "t2i": (proj_t, proj_i, kh_i, kh_t),
    }.items():
        if knegs.size(0) < 2:
            out["directions"][direction] = {"valid": False, "reason": "EMPTY_QUEUE"}
            continue
        if center:
            # 训练实现：query 用 query 模态的历史队列均值，key 用 key 模态的。
            qmu = qhist.mean(dim=0, keepdim=True)
            kmu = knegs.mean(dim=0, keepdim=True)
        else:
            qmu = torch.zeros_like(qrows[:1])
            kmu = torch.zeros_like(knegs[:1])
        qn = F.normalize(qrows[:n] - qmu, dim=1)
        kpn = F.normalize(kpos[:n] - kmu, dim=1)
        negn = F.normalize(knegs - kmu, dim=1)
        records = []
        for i in range(n):
            rec = compare_readouts(qn[i], kpn[i], negn, scale=scale)
            rec.update(index=i, direction=direction, m=int(negn.size(0)))
            records.append(rec)
            out["records"].append(rec)
        out["directions"][direction] = _summarize_records(records)
    return out


def evaluate_fifo_self(head, queue_i, queue_t, *, scale, max_queries=0):
    """把 FIFO 自身的成对行作为 query/正键，并排除自己的正键。

    队列 snapshot 在两个模态中采用相同入队顺序，因此位置 i 是同一训练样本。
    与“新 eval/train 行 + 历史队列”相比，本检查不涉及查询分布外推。
    """
    param = next(head.parameters())
    device, dtype = param.device, param.dtype
    with torch.no_grad():
        raw_i = queue_i.snapshot().to(device=device, dtype=dtype)
        raw_t = queue_t.snapshot().to(device=device, dtype=dtype)
        hi = F.normalize(head.project(raw_i, "image").double().cpu(), dim=1)
        ht = F.normalize(head.project(raw_t, "text").double().cpu(), dim=1)
    n = min(hi.size(0), ht.size(0))
    if max_queries > 0:
        n = min(n, int(max_queries))
    out = {"kind": "fifo_self_rows_exclude_own",
           "protocol": ("queued paired row i as query/positive; all other "
                        "queued pairs as negatives; normalized head space"),
           "n_queries": n, "n_neg": max(n - 1, 0),
           "directions": {}, "records": []}
    for direction, (qrows, krows) in {"i2t": (hi, ht), "t2i": (ht, hi)}.items():
        records = []
        for i in range(n):
            idx = torch.arange(krows.size(0)) != i
            rec = compare_readouts(qrows[i], krows[i], krows[idx], scale=scale)
            rec.update(index=i, direction=direction, m=int(idx.sum()))
            records.append(rec)
            out["records"].append(rec)
        out["directions"][direction] = _summarize_records(records)
    return out


def load_head_fifo(path):
    """读取 C232 风格的小型 ``{cfg,model}`` head/FIFO 工件。"""
    from model.config import config_from_checkpoint
    from model.sample_contrast import SampleContrastiveHead, SampleQueue

    blob = torch.load(path, map_location="cpu", weights_only=False)
    raw_cfg = blob.get("cfg", {})
    cfg = config_from_checkpoint(raw_cfg)
    sd = blob.get("model", blob.get("state_dict", {}))
    head = SampleContrastiveHead(
        cfg.dim, int(getattr(cfg, "sample_contrast_proj_dim", 128)),
        shared=bool(getattr(cfg, "sample_contrast_shared", False)),
        kind=str(getattr(cfg, "sample_contrast_head_kind", "mlp")))
    head_sd = {k[len("sample_contrast."):]: v for k, v in sd.items()
               if k.startswith("sample_contrast.")}
    if not head_sd:
        raise ValueError("head-FIFO 工件缺少 sample_contrast.* 权重")
    head.load_state_dict(head_sd)
    head.float().eval()
    capacity = int(getattr(cfg, "sample_contrast_queue_size", 1024))
    queues = []
    for prefix in ("image", "text"):
        q = SampleQueue(capacity, cfg.dim)
        qsd = {k[len(f"sample_queue_{prefix}."):]: v for k, v in sd.items()
               if k.startswith(f"sample_queue_{prefix}.")}
        if not qsd:
            raise ValueError(f"head-FIFO 工件缺少 sample_queue_{prefix}.*")
        q.load_state_dict(qsd)
        queues.append(q)
    meta = {k: blob.get(k) for k in ("step", "global_micro_step", "format")}
    return head, queues[0], queues[1], meta


def _load_rows(path, image_key="image", text_key="text"):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError("--rows 需要 dict")
    # 兼容 e21 层级特征文件：张量位于 obj["layers"]，键如 image:core。
    pool = obj
    if image_key not in pool and isinstance(obj.get("layers"), dict):
        pool = obj["layers"]
    if image_key not in pool or text_key not in pool:
        raise ValueError(
            f"--rows 缺少 {image_key}/{text_key}；可用 --image-key/--text-key 指定，"
            f"顶层键={list(obj)[:12]}")
    meta = obj.get("meta", {k: v for k, v in obj.items() if k != "layers"})
    return pool[image_key], pool[text_key], meta


def _collect_ckpt_rows(args):
    from data_prepare.hf_datasets import mixture_iterator
    from evaluation.sample_interface import masked_pool
    from inference.run import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    # load_checkpoint 为省显存删除 target/anchor，但保留 sample_contrast/FIFO。
    if model.sample_contrast is None:
        raise ValueError("checkpoint 没有 sample_contrast 头；无法做 ckpt-queue 双读出")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    stream = mixture_iterator(
        manifest[args.split], tokenizer, tokenizer.pad_id, cfg.text_len,
        cfg.image_size, seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        include_source=False, augment=False)
    images, texts = [], []
    n_total = int(args.samples)
    for _ in range(n_total):
        batch, ids = next(stream)
        image = batch.unsqueeze(0).to(device=device, dtype=torch.float32)
        text_ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=device.type == "cuda"):
            z_i, valid_i = model.image_online(image)
            z_t, valid_t = model.text_online(text_ids, pad_id=tokenizer.pad_id)
            pool_i = masked_pool(z_i.float(), valid_i).cpu()
            pool_t = masked_pool(z_t.float(), valid_t).cpu()
        images.append(pool_i)
        texts.append(pool_t)
    return (torch.cat(images), torch.cat(texts),
            {"ckpt": str(args.ckpt), "manifest": str(args.manifest),
             "split": args.split, "seed": args.seed,
             "shuffle_buffer": args.shuffle_buffer, "samples": n_total}, model)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--rows", help="已保存的 {image,text} pooled 行 .pt")
    p.add_argument("--image-key", default="image",
                   help="--rows 的图像行键；e21 layers 文件可用 image:core")
    p.add_argument("--text-key", default="text",
                   help="--rows 的文本行键；e21 layers 文件可用 text:core")
    src.add_argument("--ckpt", help="完整训练 checkpoint（含对比头/FIFO）")
    src.add_argument("--head-fifo", help="小型 {cfg,model} 对比头/FIFO 工件")
    p.add_argument("--manifest", help="--ckpt 模式的 eval manifest")
    p.add_argument("--split", default="eval")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--queue-sizes", default="32,128",
                   help="因果历史负键数，逗号分隔；必须 >=2 且 < 行数")
    p.add_argument("--max-queries", type=int, default=0,
                   help=">0 时每个方向只取前 N 个有效 query（调试用）")
    p.add_argument("--history-offset", type=int, default=0)
    p.add_argument("--use-ckpt-queue", action="store_true",
                   help="--ckpt 模式额外比较 checkpoint FIFO（当前 eval 行作 query/正键）")
    p.add_argument("--head-space", action="store_true",
                   help="--ckpt 模式同时比较训练后 sample_contrast 头空间的因果窗口")
    p.add_argument("--center", action="store_true",
                   help="按各自模态历史投影均值去中心（训练 §2.2.26 口径）")
    p.add_argument("--features-out", help="可选保存采集的原始 pooled 行")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    if args.ckpt and not args.manifest:
        raise SystemExit("--ckpt 模式需要 --manifest")
    queue_sizes = [int(x) for x in args.queue_sizes.split(",") if x.strip()]
    scale = 1.0 / float(args.temperature)

    model = None
    if args.rows:
        image, text, meta = _load_rows(args.rows, args.image_key, args.text_key)
    elif args.head_fifo:
        head, qi, qt, meta = load_head_fifo(args.head_fifo)
        report_head_fifo = evaluate_fifo_self(
            head, qi, qt, scale=scale, max_queries=args.max_queries)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "kind": "moment_bank_readout",
            "schema": "jepa-moment-bank-readout/v1",
            "source_meta": meta, "temperature": float(args.temperature),
            "fifo_self": report_head_fifo,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for direction, stats in report_head_fifo["directions"].items():
            cos = stats["moment_exact_cos_tan"]
            rel = stats["moment_exact_relerr_tan"]
            print(f"FIFO-self {direction}: n={cos['n']} "
                  f"cos_med={cos['median']} relerr_med={rel['median']}")
        print(f"wrote {out}")
        return
    else:
        image, text, meta, model = _collect_ckpt_rows(args)
    report = {
        "kind": "moment_bank_readout",
        "schema": "jepa-moment-bank-readout/v1",
        "date": "2026-12-12",
        "mathematical_boundary": (
            "Representation-space finite-key comparison only; not encoder "
            "parameter gradients, optimizer updates, convergence, semantic "
            "alignment or training benefit. Moment surrogate is a second-order "
            "approximation, not a bound on exact softmax partition."),
        "source_meta": meta,
        "temperature": float(args.temperature),
    }
    report["causal"] = evaluate_stream(
        image, text, scale=scale, queue_sizes=queue_sizes,
        max_queries=args.max_queries, history_offset=args.history_offset,
        center=args.center)
    if args.head_space:
        if model is None or model.sample_contrast is None:
            raise SystemExit("--head-space 需要 --ckpt 且 checkpoint 含 sample_contrast")
        hi, ht = project_head_rows(model.sample_contrast, image, text)
        report["head_causal"] = evaluate_stream(
            hi, ht, scale=scale, queue_sizes=queue_sizes,
            max_queries=args.max_queries, history_offset=args.history_offset,
            center=args.center)
    if args.use_ckpt_queue:
        if model is None:
            raise SystemExit("--use-ckpt-queue 只支持 --ckpt 模式")
        report["ckpt_queue"] = evaluate_ckpt_queue(
            model.sample_contrast, image, text,
            model.sample_queue_image, model.sample_queue_text,
            scale=scale, center=args.center, max_queries=args.max_queries)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    if args.features_out:
        torch.save({"image": image, "text": text, "meta": meta}, args.features_out)
    # 控制台只打印摘要，完整逐 query records 留在 JSON。
    for block in report["causal"]["queue_sizes"]:
        for direction, stats in block["directions"].items():
            cos = stats.get("moment_exact_cos_tan", {})
            rel = stats.get("moment_exact_relerr_tan", {})
            ess = stats.get("ess_neg", {})
            print(f"causal M={block['m']} {direction}: n={cos.get('n', 0)} "
                  f"cos_med={cos.get('median')} relerr_med={rel.get('median')} "
                  f"ess_med={ess.get('median')}")
    if "ckpt_queue" in report:
        for direction, stats in report["ckpt_queue"]["directions"].items():
            cos = stats.get("moment_exact_cos_tan", {})
            rel = stats.get("moment_exact_relerr_tan", {})
            ess = stats.get("ess_neg", {})
            print(f"ckpt-FIFO {direction}: n={cos.get('n', 0)} "
                  f"cos_med={cos.get('median')} relerr_med={rel.get('median')} "
                  f"ess_med={ess.get('median')}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
