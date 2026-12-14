#!/usr/bin/env python3
"""只读探针：跨模态生成判据（math/dev.md §3.19.6 第 3 步）在当前 ckpt 上的可测性。

用法：
  python dev/probe_crossmodal_generation.py CKPT --eval-pt EVAL.pt \
      --samples 32 --k 8 --candidates 8 --output out.json \
      [--manifest MANIFEST --unigram-samples 512] [--skip 0] [--mask-ratio 0.8]

测三个通道，全部样本内、B=1、无梯度：

1. token 通道（图→文）：content-mask 文本 query + 干净图像源，比较 own / shuffled
   图像源的目标 token CE，Δ = CE_shuf − CE_own；同时报告两臂绝对 CE、decoder top1。
2. 潜空间通道（图→文、文→图）：复用 cross_mask 训练时的 target-query 读取
   （reader + predictor，目标为 EMA target Z）。以 K 个随机掩码作为 ξ 采样
   q(z_y|c)，报告 Δ_latent、生成式检索 top-1 与 tr Σ̂(c)；own/shuffle 两臂共用
   同一组掩码（common random numbers），并用 source_shift / noise 比值判断生成器
   是否真的读源。
3. 条件流通道（可选）：velocity 的 cond / uncond flow 损失与零速度基线比较，
   判断 flow 生成器是否被训练过；未训练时该通道不能承载 §3.19 的 Δ。

正对照：clean text Z 直送 text decoder（own / donor），验证 decoder 本身能否区分
正确目标 Z；train unigram CE 作为"只学目标边缘"的参考水平。

边界：不改权重、不训练、不写 checkpoint；只覆盖给定 ckpt、评测集、样本数与协议。
这不是检索准确率、语义负例、MI 估计或训练收益证明。Δ 的符号约定为
"置换源减正确源"，正值表示正确源 CE 更低。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_source import paired_bootstrap, sparse_top1  # noqa: E402
from training.losses import (  # noqa: E402
    mask_patches, mask_text, text_reconstruction_loss)
from model.flow import (  # noqa: E402
    cached_projection, conditional_flow_loss, euler_sample, flow_loss)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_ordinals(ids, pad_id):
    """[1,L] 非 pad 内容位与其 0-based 内容序号。"""
    content = ids != pad_id
    return content, content.long().cumsum(dim=1) - 1


def apply_ordinal_mask(donor_ids, own_ids, own_mask, pad_id, mask_id):
    """把 own 被掩的内容序号搬到 donor 上，保持两臂掩码位置语义一致。"""
    _, own_ord = content_ordinals(own_ids, pad_id)
    selected = own_ord[own_mask]
    out = donor_ids.clone()
    if selected.numel() == 0:
        return out
    donor_content, donor_ord = content_ordinals(donor_ids, pad_id)
    out[donor_content & torch.isin(donor_ord, selected)] = mask_id
    return out


def masked_token_sqdist(pred, target, valid):
    """[K,1,L,d]（或 [1,L,d]）预测到 [1,L,d] 目标的逐 token 平方距离。"""
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    diff = (pred.float() - target.float()).pow(2).sum(-1)  # [K,1,L]
    w = valid.float()
    return ((diff * w).sum(-1) / w.sum().clamp_min(1.0)).flatten()  # [K]


def token_trace(samples, valid):
    """K 次采样的 tr Σ̂(c)：逐 token 方差对 d 求和，再按有效 token 平均。"""
    var = samples.float().var(dim=0, unbiased=False).sum(-1)  # [1,L]
    w = valid.float()
    return float((var * w).sum() / w.sum().clamp_min(1.0))


def retrieval_rank(query_dist, own_dist):
    """own 在候选中的 1-based 名次；并列时取平均名次。"""
    values = [own_dist] + [float(x) for x in query_dist]
    own = values[0]
    better = sum(1 for x in values[1:] if x < own)
    ties = sum(1 for x in values[1:] if x == own)
    return 1.0 + better + 0.5 * ties


def latent_metrics(own_samples, shuf_samples, target, valid, cand_targets):
    """同一目标、own/shuffled 两臂的 Δ、tr Σ̂、源/噪声比与候选名次。"""
    own_mean = own_samples.float().mean(dim=0)
    shuf_mean = shuf_samples.float().mean(dim=0)
    w = valid.float()
    own_dist = float(masked_token_sqdist(own_samples, target, valid).mean())
    shuf_dist = float(masked_token_sqdist(shuf_samples, target, valid).mean())
    trace = token_trace(own_samples, valid)
    shift = float(((own_mean - shuf_mean).float().pow(2).sum(-1) * w).sum()
                  / w.sum().clamp_min(1.0))
    noise = float(masked_token_sqdist(own_samples, own_mean, valid).mean())
    dists = [float(masked_token_sqdist(own_mean, z, v).mean())
             for z, v in cand_targets]
    return {
        'own_dist': own_dist, 'shuf_dist': shuf_dist,
        'trace': trace, 'source_shift': shift, 'mask_noise': noise,
        'source_over_noise': shift / max(noise, 1e-12),
        'rank': retrieval_rank(dists[1:], dists[0]),
    }


def conditional_samples(model, c, source_valid, target_len, k, steps, seed,
                        projection):
    """固定源 c，用 K 组独立噪声走 Euler 条件采样（样本内统计）。"""
    out = []
    for j in range(int(k)):
        gen = torch.Generator(device='cpu').manual_seed(int(seed) + j)
        z_0 = torch.randn(1, int(target_len), int(model.dim),
                          generator=gen).to(device=c.device, dtype=c.dtype)
        out.append(euler_sample(model.velocity, z_0, int(steps),
                                projection=projection, c=c,
                                source_valid=source_valid))
    return torch.stack(out)


def build_unigram(manifest_path, tokenizer, cfg, n_rows, seed, vocab):
    """train 流前 n_rows 条 caption 的全局 token unigram（含平滑）。"""
    from data_prepare.hf_datasets import mixture_iterator
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if not manifest.get('train'):
        raise SystemExit('manifest 缺少非空 train split')
    stream = mixture_iterator(
        manifest['train'], tokenizer, tokenizer.pad_id, cfg.text_len,
        cfg.image_size, seed=seed, shuffle_buffer=0, include_source=False,
        augment=False)
    counts = torch.zeros(int(vocab), dtype=torch.float64)
    total = 0
    for _ in range(int(n_rows)):
        ids = torch.as_tensor(next(stream)[1], dtype=torch.long)
        valid = (ids != tokenizer.pad_id) & (ids < counts.numel())
        counts += torch.bincount(ids[valid], minlength=counts.numel())
        total += int(valid.sum())
    if total <= 0:
        raise SystemExit('unigram 估计没有有效 token')
    return {'counts': counts, 'total': total, 'n_rows': int(n_rows),
            'smoothing': 0.1}


def unigram_ce(unigram, target_ids):
    counts = unigram['counts']
    vocab = counts.numel()
    probs = (counts + unigram['smoothing']) / (
        unigram['total'] + unigram['smoothing'] * vocab)
    return float(-probs[target_ids.detach().cpu().long()].log().mean())


def flow_generator_check(model, img, ids, donor_img, donor_ids, pad_id):
    """velocity 的 cond/uncond 损失、own/shuffled 源条件损失与零速度基线。"""
    if model.velocity is None:
        return {'enabled': False}
    with torch.no_grad():
        img_t, vi = model.image_target(img)
        txt_t, vt = model.text_target(ids, pad_id=pad_id)
        img_c, iv = model.image_online(img)
        txt_c, tv = model.text_online(ids, pad_id=pad_id)
        dimg_c, div = model.image_online(donor_img)
        dtxt_c, dtv = model.text_online(donor_ids, pad_id=pad_id)
        uncond = 0.5 * (
            float(flow_loss(model.velocity, img_t, target_valid=vi))
            + float(flow_loss(model.velocity, txt_t, target_valid=vt)))
        cond_own = 0.5 * (
            float(conditional_flow_loss(
                model.velocity, txt_c, img_t, source_valid=tv, target_valid=vi))
            + float(conditional_flow_loss(
                model.velocity, img_c, txt_t, source_valid=iv, target_valid=vt)))
        cond_shuf = 0.5 * (
            float(conditional_flow_loss(
                model.velocity, dtxt_c, img_t, source_valid=dtv, target_valid=vi))
            + float(conditional_flow_loss(
                model.velocity, dimg_c, txt_t, source_valid=div, target_valid=vt)))
        dim = int(img_t.size(-1))

        def zero_speed_baseline(z, valid):
            sq = z.float().pow(2).sum(-1)
            w = valid.float()
            return float((sq * w).sum() / w.sum().clamp_min(1.0)) + dim

        baseline = 0.5 * (
            zero_speed_baseline(img_t, vi) + zero_speed_baseline(txt_t, vt))
    return {
        'enabled': True, 'cond_flow_loss': cond_own, 'uncond_flow_loss': uncond,
        'cond_flow_loss_shuffled_source': cond_shuf,
        'cond_shuf_over_own': cond_shuf / max(cond_own, 1e-12),
        'zero_velocity_baseline': baseline,
        'cond_over_baseline': cond_own / max(baseline, 1e-12),
        'boundary': 'velocity loss levels only; not sampling quality or training proof',
    }


def summarize_rows(rows, bootstrap, seed):
    out = {}
    specs = {
        'token': ('token_own_ce', 'token_shuf_ce'),
        'latent_img2txt': ('latent_img2txt_own_dist', 'latent_img2txt_shuf_dist'),
        'latent_txt2img': ('latent_txt2img_own_dist', 'latent_txt2img_shuf_dist'),
        'flow_img2txt': ('flow_img2txt_own_dist', 'flow_img2txt_shuf_dist'),
        'flow_txt2img': ('flow_txt2img_own_dist', 'flow_txt2img_shuf_dist'),
        'control_text_z': ('control_own_ce', 'control_donor_ce'),
    }
    for name, (own_key, other_key) in specs.items():
        usable = [r for r in rows if r.get(own_key) is not None
                  and r.get(other_key) is not None]
        out[name] = paired_bootstrap(
            usable, own_key, other_key, bootstrap=bootstrap, seed=seed)
    return out


def ci_of(summary, key):
    entry = summary.get(key) or {}
    return entry.get('paired_bootstrap95')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True,
                        help='dev/export_eval_set.py 固定评测集（行号稳定）')
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--k', type=int, required=True,
                        help='每条 query 的潜空间采样数（§3.19 诊断 K=8）')
    parser.add_argument('--candidates', type=int, default=8,
                        help='生成式检索候选数（含 own）')
    parser.add_argument('--mask-ratio', type=float, default=None,
                        help='cross_mask 源掩码比例；默认取 cfg.cross_mask_ratio_end')
    parser.add_argument('--query-mask', choices=('content', 'all_valid'),
                        default='content')
    parser.add_argument('--all-valid-targets', action='store_true')
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--manifest', default=None,
                        help='可选 train manifest，仅用于 unigram 基线')
    parser.add_argument('--unigram-samples', type=int, default=0)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--flow-check', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--flow-steps', type=int, default=0,
                        help='>0 时加入条件流采样通道（Euler 步数）；0=关闭')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    if args.samples <= 0 or args.k <= 0:
        parser.error('--samples 与 --k 必须为正')
    if args.candidates < 2:
        parser.error('--candidates 至少为 2（own + 1 donor）')
    if args.unigram_samples and not args.manifest:
        parser.error('--unigram-samples 需要 --manifest')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法/单测检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    del blob
    pad_id, mask_id = int(tokenizer.pad_id), int(tokenizer.mask_id)
    images, text_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)
    n_rows = int(images.size(0))
    if args.skip < 0 or args.skip + args.samples + args.candidates > n_rows:
        raise SystemExit(f'评测集只有 {n_rows} 行，skip+samples+candidates 越界')
    mask_ratio = (float(args.mask_ratio) if args.mask_ratio is not None
                  else float(getattr(cfg, 'cross_mask_ratio_end', 0.8)))
    if not 0.0 < mask_ratio < 1.0:
        raise SystemExit('mask-ratio 必须在 (0,1) 内')

    unigram = None
    if args.unigram_samples:
        unigram = build_unigram(args.manifest, tokenizer, cfg,
                                args.unigram_samples, args.seed,
                                int(model.text_decoder.head.out_features))

    target_cache = {}

    def image_target_of(row):
        key = ('image', int(row))
        if key not in target_cache:
            with torch.no_grad():
                img = images[row].float().div(255.).unsqueeze(0).to(device)
                target_cache[key] = model.image_target(img)
        return target_cache[key]

    def text_target_of(row):
        key = ('text', int(row))
        if key not in target_cache:
            with torch.no_grad():
                ids = text_ids[row].long().unsqueeze(0).to(device)
                target_cache[key] = model.text_target(ids, pad_id=pad_id)
        return target_cache[key]

    rows = []
    target_ids_seen = []
    captions = list(captions) or [''] * n_rows
    for i in range(args.samples):
        own_row = args.skip + i
        donor_row = own_row + 1
        img = images[own_row].float().div(255.).unsqueeze(0).to(device)
        dimg = images[donor_row].float().div(255.).unsqueeze(0).to(device)
        ids = text_ids[own_row].long().unsqueeze(0).to(device)
        dids = text_ids[donor_row].long().unsqueeze(0).to(device)
        valid = ids != pad_id
        dvalid = dids != pad_id
        content = text_content_mask(ids, tokenizer, pad_id)
        content_ord = content.long().cumsum(dim=1) - 1
        if args.all_valid_targets:
            target_mask = valid.clone()
        else:
            target_mask = content & (content_ord % 2 == 1) & (content.sum() >= 4)
        if int(target_mask.sum()) == 0:
            continue
        target_ids_seen.append(ids[target_mask])

        with torch.no_grad():
            # —— 通道 1：token 空间（图→文）——
            if args.query_mask == 'content':
                masked_ids = ids.clone()
                masked_ids[content] = mask_id
            else:
                masked_ids = ids.clone()
                masked_ids[valid] = mask_id
            query_txt, _ = model.text_online(masked_ids, pad_id=pad_id)
            img_z, img_valid = model.image_online(img)
            donor_img_z, donor_img_valid = model.image_online(dimg)
            own_reader = model.txt_from_img(
                query_txt, img_z, q_valid=valid, source_valid=img_valid)
            shuf_reader = model.txt_from_img(
                query_txt, donor_img_z, q_valid=valid, source_valid=donor_img_valid)
            ce_own, log_own, ce_mask = text_reconstruction_loss(
                model.text_decoder, own_reader, ids, pad_id,
                source_is_text=False, valid=None, loss_valid=target_mask)
            ce_shuf, log_shuf, _ = text_reconstruction_loss(
                model.text_decoder, shuf_reader, ids, pad_id,
                source_is_text=False, valid=None, loss_valid=target_mask)
            ce_mask = ce_mask & valid
            target_ids = ids[ce_mask]
            token_top1 = sparse_top1(log_own.float(), target_ids)
            shuf_top1 = sparse_top1(log_shuf.float(), target_ids)

            # —— 正对照：clean text Z 直送 decoder ——
            clean_txt_z, _ = model.text_online(ids, pad_id=pad_id)
            donor_txt_z, _ = model.text_online(dids, pad_id=pad_id)
            ctrl_own, _, _ = text_reconstruction_loss(
                model.text_decoder, clean_txt_z, ids, pad_id,
                source_is_text=True, valid=valid, loss_valid=target_mask)
            ctrl_donor, _, _ = text_reconstruction_loss(
                model.text_decoder, donor_txt_z, ids, pad_id,
                source_is_text=True, valid=valid, loss_valid=target_mask)

            txt_tgt, txt_tgt_valid = text_target_of(own_row)
            txt_tgt_valid = txt_tgt_valid & valid
            img_tgt, img_tgt_valid = image_target_of(own_row)

            # —— 通道 2a：潜空间 图→文 ——
            all_txt_mask = ids.masked_fill(valid, mask_id)
            img2txt_q, _ = model.text_online(all_txt_mask, pad_id=pad_id)
            gen_own, gen_shuf = [], []
            for k in range(args.k):
                torch.manual_seed(args.seed * 100003 + i * 101 + k)
                patch_mask = mask_patches(1, cfg.n_patches, mask_ratio, device)
                src_own, src_own_valid = model.image_online(img, mask=patch_mask)
                src_shuf, src_shuf_valid = model.image_online(dimg, mask=patch_mask)
                gen_own.append(model.predictor(model.txt_from_img(
                    img2txt_q, src_own, q_valid=valid, source_valid=src_own_valid)))
                gen_shuf.append(model.predictor(model.txt_from_img(
                    img2txt_q, src_shuf, q_valid=valid, source_valid=src_shuf_valid)))
            own_samples = torch.stack(gen_own)   # [K,1,L,d]
            shuf_samples = torch.stack(gen_shuf)
            own_mean = own_samples.float().mean(dim=0)
            shuf_mean = shuf_samples.float().mean(dim=0)
            i2t_own = float(masked_token_sqdist(own_samples, txt_tgt, txt_tgt_valid).mean())
            i2t_shuf = float(masked_token_sqdist(shuf_samples, txt_tgt, txt_tgt_valid).mean())
            i2t_trace = token_trace(own_samples, txt_tgt_valid)
            i2t_shift = float(((own_mean - shuf_mean).float().pow(2).sum(-1)
                               * txt_tgt_valid.float()).sum()
                              / txt_tgt_valid.float().sum().clamp_min(1.0))
            i2t_noise = float(masked_token_sqdist(
                own_samples, own_mean.expand_as(own_samples), txt_tgt_valid).mean())

            # 生成式检索（图→文）：条件均值距离候选 text target Z
            cand_rows = [own_row] + [own_row + 1 + j
                                     for j in range(args.candidates - 1)]
            txt_cands = []
            for row in cand_rows:
                cand_tgt, cand_valid = text_target_of(row)
                cand_valid = cand_valid & (text_ids[row].long()
                                           .unsqueeze(0).to(device) != pad_id)
                txt_cands.append((cand_tgt, cand_valid))
            i2t_dists = [float(masked_token_sqdist(
                own_mean, z, v).mean()) for z, v in txt_cands]
            i2t_rank = retrieval_rank(i2t_dists[1:], i2t_dists[0])

            # —— 通道 2b：潜空间 文→图 ——
            all_img_mask = torch.ones(1, cfg.n_patches, dtype=torch.bool,
                                      device=device)
            txt2img_q, _ = model.image_online(img, mask=all_img_mask)
            gen_own_i, gen_shuf_i = [], []
            for k in range(args.k):
                torch.manual_seed(args.seed * 100003 + i * 101 + 5000 + k)
                src_txt_ids = mask_text(ids, mask_id, mask_ratio, device,
                                        pad_id=pad_id)
                donor_mask = (src_txt_ids != ids) & content
                src_txt_ids_d = apply_ordinal_mask(
                    dids, ids, donor_mask, pad_id, mask_id)
                src_txt, src_txt_valid = model.text_online(
                    src_txt_ids, pad_id=pad_id)
                src_txt_d, src_txt_d_valid = model.text_online(
                    src_txt_ids_d, pad_id=pad_id)
                gen_own_i.append(model.predictor(model.img_from_txt(
                    txt2img_q, src_txt, q_valid=img_valid,
                    source_valid=src_txt_valid)))
                gen_shuf_i.append(model.predictor(model.img_from_txt(
                    txt2img_q, src_txt_d, q_valid=img_valid,
                    source_valid=src_txt_d_valid)))
            own_samples_i = torch.stack(gen_own_i)
            shuf_samples_i = torch.stack(gen_shuf_i)
            own_mean_i = own_samples_i.float().mean(dim=0)
            shuf_mean_i = shuf_samples_i.float().mean(dim=0)
            t2i_own = float(masked_token_sqdist(
                own_samples_i, img_tgt, img_tgt_valid).mean())
            t2i_shuf = float(masked_token_sqdist(
                shuf_samples_i, img_tgt, img_tgt_valid).mean())
            t2i_trace = token_trace(own_samples_i, img_tgt_valid)
            t2i_shift = float(((own_mean_i - shuf_mean_i).float().pow(2).sum(-1)
                               * img_tgt_valid.float()).sum()
                              / img_tgt_valid.float().sum().clamp_min(1.0))
            t2i_noise = float(masked_token_sqdist(
                own_samples_i, own_mean_i.expand_as(own_samples_i),
                img_tgt_valid).mean())

            t2i_dists = []
            img_cands = []
            for row in cand_rows:
                cand_tgt, cand_valid = image_target_of(row)
                img_cands.append((cand_tgt, cand_valid))
                t2i_dists.append(float(masked_token_sqdist(
                    own_mean_i, cand_tgt, cand_valid).mean()))
            t2i_rank = retrieval_rank(t2i_dists[1:], t2i_dists[0])

            # —— 通道 3：条件流采样（若启用且 velocity 可用）——
            flow_i2t = flow_t2i = None
            if args.flow_steps > 0 and model.velocity is not None:
                proj_cache = getattr(model, '_flow_projection_cache', None)
                if proj_cache is None:
                    proj_cache = {}
                    model._flow_projection_cache = proj_cache
                proj_txt = cached_projection(
                    proj_cache, 'text', model.text_decoder.head.weight)
                proj_img = cached_projection(
                    proj_cache, 'image', model.image_decoder.head.weight)
                seed_t = args.seed * 100003 + i * 101 + 900000
                streamline_i2t_own = conditional_samples(
                    model, img_z, img_valid, txt_tgt.size(1), args.k,
                    args.flow_steps, seed_t, proj_txt)
                streamline_i2t_shuf = conditional_samples(
                    model, donor_img_z, donor_img_valid, txt_tgt.size(1),
                    args.k, args.flow_steps, seed_t, proj_txt)
                flow_i2t = latent_metrics(
                    streamline_i2t_own, streamline_i2t_shuf,
                    txt_tgt, txt_tgt_valid, txt_cands)
                streamline_t2i_own = conditional_samples(
                    model, clean_txt_z, valid, img_tgt.size(1), args.k,
                    args.flow_steps, seed_t + 5000, proj_img)
                streamline_t2i_shuf = conditional_samples(
                    model, donor_txt_z, dvalid, img_tgt.size(1), args.k,
                    args.flow_steps, seed_t + 5000, proj_img)
                flow_t2i = latent_metrics(
                    streamline_t2i_own, streamline_t2i_shuf,
                    img_tgt, img_tgt_valid, img_cands)

            row_record = {
                'index': i, 'source_index': own_row, 'donor_index': donor_row,
                'caption': str(captions[own_row])[:200] if own_row < len(captions) else '',
                'n_ce': int(ce_mask.sum()),
                'token_own_ce': float(ce_own), 'token_shuf_ce': float(ce_shuf),
                'token_delta': float(ce_shuf) - float(ce_own),
                'token_top1_own': token_top1, 'token_top1_shuf': shuf_top1,
                'control_own_ce': float(ctrl_own),
                'control_donor_ce': float(ctrl_donor),
                'control_delta': float(ctrl_donor) - float(ctrl_own),
                'latent_img2txt_own_dist': i2t_own,
                'latent_img2txt_shuf_dist': i2t_shuf,
                'latent_img2txt_trace': i2t_trace,
                'latent_img2txt_source_shift': i2t_shift,
                'latent_img2txt_mask_noise': i2t_noise,
                'latent_img2txt_source_over_noise': i2t_shift / max(i2t_noise, 1e-12),
                'latent_img2txt_rank': i2t_rank,
                'latent_txt2img_own_dist': t2i_own,
                'latent_txt2img_shuf_dist': t2i_shuf,
                'latent_txt2img_trace': t2i_trace,
                'latent_txt2img_source_shift': t2i_shift,
                'latent_txt2img_mask_noise': t2i_noise,
                'latent_txt2img_source_over_noise': t2i_shift / max(t2i_noise, 1e-12),
                'latent_txt2img_rank': t2i_rank,
            }
            for tag, metrics in (('flow_img2txt', flow_i2t),
                                 ('flow_txt2img', flow_t2i)):
                if metrics is None:
                    continue
                row_record.update({
                    f'{tag}_own_dist': metrics['own_dist'],
                    f'{tag}_shuf_dist': metrics['shuf_dist'],
                    f'{tag}_trace': metrics['trace'],
                    f'{tag}_source_shift': metrics['source_shift'],
                    f'{tag}_mask_noise': metrics['mask_noise'],
                    f'{tag}_source_over_noise': metrics['source_over_noise'],
                    f'{tag}_rank': metrics['rank'],
                })
            rows.append(row_record)

    if not rows:
        raise SystemExit('没有任何样本产生有效目标位置')

    summary = summarize_rows(rows, args.bootstrap, args.seed)
    summary['token']['own_top1_mean'] = sum(
        r['token_top1_own'] or 0.0 for r in rows) / len(rows)
    summary['token']['shuf_top1_mean'] = sum(
        r['token_top1_shuf'] or 0.0 for r in rows) / len(rows)
    for name in ('latent_img2txt', 'latent_txt2img',
                 'flow_img2txt', 'flow_txt2img'):
        if name not in summary or summary[name].get('n', 0) == 0:
            continue
        summary[name]['trace_mean'] = sum(
            r[f'{name}_trace'] for r in rows) / len(rows)
        summary[name]['trace_p50'] = float(
            sorted(r[f'{name}_trace'] for r in rows)[len(rows) // 2])
        summary[name]['source_over_noise_mean'] = sum(
            r[f'{name}_source_over_noise'] for r in rows) / len(rows)
        summary[name]['rank_mean'] = sum(
            r[f'{name}_rank'] for r in rows) / len(rows)
        summary[name]['top1'] = sum(
            1 for r in rows if r[f'{name}_rank'] == 1.0) / len(rows)

    unigram_value = None
    if unigram is not None and target_ids_seen:
        unigram_value = unigram_ce(unigram, torch.cat(target_ids_seen))
        summary['token']['unigram_ce'] = unigram_value
        summary['token']['own_minus_unigram'] = (
            summary['token']['own_ce_mean'] - unigram_value)

    flow_check = None
    if args.flow_check:
        sample_row = args.skip
        flow_check = flow_generator_check(
            model,
            images[sample_row].float().div(255.).unsqueeze(0).to(device),
            text_ids[sample_row].long().unsqueeze(0).to(device),
            images[sample_row + 1].float().div(255.).unsqueeze(0).to(device),
            text_ids[sample_row + 1].long().unsqueeze(0).to(device),
            pad_id)

    token_ci = ci_of(summary, 'token')
    i2t_ci = ci_of(summary, 'latent_img2txt')
    t2i_ci = ci_of(summary, 'latent_txt2img')
    f_i2t_ci = ci_of(summary, 'flow_img2txt')
    f_t2i_ci = ci_of(summary, 'flow_txt2img')
    checks = {
        'token_delta_ci_lower_positive': bool(token_ci and token_ci[0] > 0),
        'latent_img2txt_delta_ci_lower_positive': bool(i2t_ci and i2t_ci[0] > 0),
        'latent_txt2img_delta_ci_lower_positive': bool(t2i_ci and t2i_ci[0] > 0),
        'flow_img2txt_delta_ci_lower_positive': bool(f_i2t_ci and f_i2t_ci[0] > 0),
        'flow_txt2img_delta_ci_lower_positive': bool(f_t2i_ci and f_t2i_ci[0] > 0),
        'flow_cond_over_baseline': (flow_check or {}).get('cond_over_baseline'),
        'flow_cond_shuf_over_own': (flow_check or {}).get('cond_shuf_over_own'),
        'boundary': ('CI 只覆盖同一固定评测集上的 query；不同样本行不保证独立图像；'
                     'unigram CE 是 train 边缘参考，不是 H(y|c) 估计；'
                     'latent Δ 用 EMA target Z 的 L2 距离，不是 token CE。'),
    }

    payload = {
        'schema': 'crossmodal-generation-probe/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'eval_meta': eval_meta,
        'protocol': {
            'samples': args.samples, 'skip': args.skip, 'k': args.k,
            'candidates': args.candidates, 'mask_ratio': mask_ratio,
            'query_mask': args.query_mask,
            'targets': 'all_valid' if args.all_valid_targets
                       else 'odd_content_with_ge4_content',
            'decoder_valid': False, 'decoder_input_float': False,
            'mask_source': 'cross_mask-style random patch/content masks',
            'flow_steps': args.flow_steps,
            'seed': args.seed, 'bootstrap': args.bootstrap,
            'cfg': {k: getattr(cfg, k, None) for k in (
                'dim', 'depth', 'backbone', 'image_size', 'text_len',
                'cross_mask', 'cross_mask_ratio_end', 'cross_text_weight',
                'cross_txt_weight', 'cross_pred_loss', 'flow_in_pretrain',
                'flow_cond_enabled', 'flow_cond_weight', 'image_flow_weight')},
        },
        'rows': rows,
        'summary': summary,
        'flow_check': flow_check,
        'stop_condition_checks': checks,
        'boundary': (
            '只读、无梯度、不写 checkpoint；单 ckpt、固定评测集、有限样本。'
            'Δ>0 表示置换源的目标损失更高；Δ 的绝对值受两臂欠拟合衰减，'
            '必须与 CE/KL 水平、正对照和 source/noise 比值一起解读。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[probe] rows={len(rows)} output={args.output}')
    print(f"[probe] token delta={summary['token']['other_minus_own_mean']:.5f} "
          f"ci={token_ci}")
    if i2t_ci:
        print(f"[probe] img2txt latent delta={summary['latent_img2txt']['other_minus_own_mean']:.5f} "
              f"ci={i2t_ci}")
    if t2i_ci:
        print(f"[probe] txt2img latent delta={summary['latent_txt2img']['other_minus_own_mean']:.5f} "
              f"ci={t2i_ci}")
    if f_i2t_ci:
        print(f"[probe] img2txt flow delta={summary['flow_img2txt']['other_minus_own_mean']:.5f} "
              f"ci={f_i2t_ci}")
    if f_t2i_ci:
        print(f"[probe] txt2img flow delta={summary['flow_txt2img']['other_minus_own_mean']:.5f} "
              f"ci={f_t2i_ci}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
