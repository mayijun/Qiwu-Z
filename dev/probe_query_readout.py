#!/usr/bin/env python
'C350 G0 预检：逐位置读出在 Q=0（位置无关）vs Q 可训（查询条件化）下的身份对比。\n\n只读、CPU/GPU 均可、冻结 p0h。协议：\n- 行 0..fit_rows-1 拟合 P（可选 Q），行 eval_start..eval_start+eval_samples-1 评测；\n- 每个被监督位置的候选 = 该位置 gold + `--negatives` 个随机词表行；\n- 读出 u_{i,k} = tau * logsumexp_j cos(P s_j, w_k + Q q_i)/tau，\n  s_j 为图像 token，q_i 为文本 decoder 在位置 i 的隐状态；\n- 指标：逐位置 top1 / CE（train 与 held-out），以及 own vs shuffled 图像的 CE 差。\n\nQ=0 时 u 与位置无关，B1（§2.2.99）给出平衡词袋下界；Q 可训时逐位置 logits 可以\n不同（B2 见证）。本探针只回答"查询条件化在冻结特征上是否可学、是否产生身份"，\n不训练编码器、不写 ckpt、不改默认。\n'
from __future__ import annotations
import argparse; import json; import random; import sys; from pathlib import Path; import torch; import torch.nn.functional as F; _HERE = Path(__file__).resolve()
for _p in [_HERE.parent, *_HERE.parents]:
    if (_p / 'model' / '__init__.py').exists(): sys.path.insert(0, str(_p)); break
from dev.common.ckpt import load_blob, build_model; from dev.common.eval_set import load_fixed_eval; from model.optin.source_word_readout import SourceWordReadout
def parse_args(argv=None): p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('--ckpt', required=True); p.add_argument('--eval-pt', required=True); p.add_argument('--output', required=True); p.add_argument('--fit-start', type=int, default=0); p.add_argument('--fit-rows', type=int, default=128); p.add_argument('--eval-start', type=int, default=400); p.add_argument('--eval-samples', type=int, default=16); p.add_argument('--epochs', type=int, default=2); p.add_argument('--batch-size', type=int, default=8); p.add_argument('--lr', type=float, default=0.001); p.add_argument('--negatives', type=int, default=63); p.add_argument('--tau', type=float, default=1.0); p.add_argument('--lambdas', default='0.3,1.0'); p.add_argument('--score', default='cos', choices=['cos', 'dot'], help='dot 与 TokenClozeHead 逐字一致，且满足 §2.2.100 的精确分解'); p.add_argument('--fit-view', default='raw', choices=['raw', 'centered', 'mean', 'global', 'globalmean']); p.add_argument('--token-views', default='raw', help='逗号分隔的评测视图 raw,centered,mean,global,globalmean，共用同一投影'); p.add_argument('--arms', default='shared,query', help='shared,query 的子集'); p.add_argument('--cache-out', default='', help='非空时把 token/hidden 缓存存盘，供后续 --cache-in 复用（省 CPU）'); p.add_argument('--cache-in', default='', help='复用之前 --cache-out 的缓存（行集合须一致）'); p.add_argument('--other-shift', type=int, default=1, help='换源时用第 r+shift 行作为其他图像（默认 1；>1 检验敏感度稳定性）'); p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--seed', type=int, default=42); return p.parse_args(argv)
def special_ids(tok): ids = set(getattr(getattr(tok, 'tok', None), 'all_special_ids', []) or []); ids.add(int(tok.pad_id)); ids.add(int(tok.mask_id)); return ids
def cache_rows(model, cfg, tok, images, text_ids, rows, device, banned, keep_base):
    out = {}; pad = int(tok.pad_id); mask = int(tok.mask_id)
    with torch.no_grad():
        for r in rows:
            img = images[r].float()
            if float(img.max()) > 1.5: img = img.div(255.0)
            src, valid = model.image_online(img.unsqueeze(0).to(device)); ids = text_ids[r].unsqueeze(0).to(device); ce = ids != pad; qids = ids.clone(); qids[ce] = mask; V, _ = model.text_online(qids, pad_id=pad); z = model.txt_from_img(V, src, q_valid=ce, source_valid=valid); h = model.text_decoder(z, valid=ce, return_logits=False); entry = {'src': src[0].float().cpu(), 'valid': valid[0].cpu(), 'h': h[0][ce[0]].float().cpu(), 'gold': ids[0][ce[0]].cpu()}
            if r in keep_base: entry['base'] = model.text_decoder.head(h)[0][ce[0]].float().cpu()
            out[r] = entry
    return out
def token_view(src, valid, view, global_mean=None):
    if view == 'raw': return src
    v = valid.unsqueeze(-1).to(src.dtype); n = valid.sum().clamp_min(1).to(src.dtype); mean = (src * v).sum(dim=0) / n
    if view == 'centered': return (src - mean) * v
    if view == 'mean': return mean.unsqueeze(0).expand_as(src) * v
    if view in ('global', 'globalmean'):
        if global_mean is None: raise ValueError('global/globalmean 视图需要 --global-center 统计')
        shifted = src - global_mean.to(device=src.device, dtype=src.dtype)
        if view == 'global': return shifted * v
        gm = (shifted * v).sum(dim=0) / n; return gm.unsqueeze(0).expand_as(src) * v
    raise ValueError(f'未知 token 视图 {view}')
def readout_u(proj, qmap, src, valid, h, head_rows, tau, view='raw', score='cos', global_mean=None):
    dev = next(proj.parameters()).device; src = token_view(src.to(dev), valid.to(dev), view, global_mean); valid = valid.to(dev); h = h.to(dev); head_rows = head_rows.to(dev); s = proj(src).float(); rows = head_rows
    if qmap is not None and h.numel() > 0: rows = rows + qmap(h).unsqueeze(1)
    if score == 'cos': s = F.normalize(s, dim=-1, eps=1e-06); rows = F.normalize(rows, dim=-1, eps=1e-06)
    elif score != 'dot': raise ValueError(f'未知 score {score}')
    cos = torch.einsum('sd,nkd->nsk', s, rows); cos = cos.masked_fill(~valid.view(1, -1, 1), float('-inf')); return float(tau) * torch.logsumexp(cos / float(tau), dim=1)
def token_stats(src, valid):
    x = src[valid].float()
    if x.size(0) < 3: return {'pr_d': 0.0, 'mean_frac': 0.0, 'rms': 0.0}
    d = x.size(1); mean = x.mean(dim=0); centered = x - mean; sv = torch.linalg.svdvals(centered); lam = sv.square(); pr = float(lam.sum() ** 2 / lam.square().sum().clamp_min(1e-12)); energy = float(x.square().sum(dim=1).mean()); return {'pr_d': round(pr / d, 5), 'mean_frac': round(float(mean.square().sum()) / max(energy, 1e-12), 5), 'rms': round(float(x.square().mean().sqrt()), 5)}
def make_candidates(gold, vocab, rng, negatives):
    golds = [int(g) for g in gold.tolist()]; out = []
    for g in golds:
        cand = [g]
        for other in golds:
            if other != g and other not in cand and (len(cand) < negatives + 1): cand.append(other)
        while len(cand) < negatives + 1:
            k = rng.randrange(vocab)
            if k not in cand: cand.append(k)
        out.append(cand)
    return torch.tensor(out, dtype=torch.long)
def fit(cache, rows, head, vocab, args, use_q, device, rng, head_rows_cache, global_mean=None):
    proj = SourceWordReadout(head.shape[1]).to(device); qmap = torch.nn.Linear(head.shape[1], head.shape[1], bias=False).to(device); torch.nn.init.zeros_(qmap.weight); params = list(proj.parameters()) + (list(qmap.parameters()) if use_q else [])
    if not use_q: qmap.weight.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=args.lr)
    for epoch in range(args.epochs):
        rng.shuffle(rows); total = 0.0; steps = 0
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]; opt.zero_grad(set_to_none=True); losses = []
            for r in batch: c = cache[r]; cand = make_candidates(c['gold'], vocab, rng, args.negatives); rows_w = head_rows_cache[cand]; u = readout_u(proj, qmap if use_q else None, c['src'], c['valid'], c['h'], rows_w, args.tau, view=args.fit_view, score=args.score, global_mean=global_mean); losses.append(F.cross_entropy(u, torch.zeros(u.size(0), dtype=torch.long)))
            loss = torch.stack(losses).mean(); loss.backward(); opt.step(); total += float(loss.detach()); steps += 1
        print(json.dumps({'arm': 'query' if use_q else 'shared', 'epoch': epoch, 'train_ce': round(total / max(steps, 1), 4)}), flush=True)
    return (proj, qmap)
def evaluate(cache, rows, proj, qmap, head, vocab, args, device, rng, head_rows_cache, other_shift=1, views=('raw',), global_mean=None):
    out = {view: {lam: {'own': [], 'shuf': []} for lam in args.lambdas} for view in views}; tops = {view: [] for view in views}
    with torch.no_grad():
        for r in rows:
            c = cache[r]; o = cache.get(r + other_shift)
            if o is None: continue
            cand = make_candidates(c['gold'], vocab, rng, args.negatives); rows_w = head_rows_cache[cand]; gold_idx = torch.zeros(cand.size(0), dtype=torch.long)
            for view in views:
                u_own = readout_u(proj, qmap, c['src'], c['valid'], c['h'], rows_w, args.tau, view=view, score=args.score, global_mean=global_mean); u_shf = readout_u(proj, qmap, o['src'], o['valid'], c['h'], rows_w, args.tau, view=view, score=args.score, global_mean=global_mean); tops[view].append(float((u_own.argmax(1) == gold_idx).float().mean()))
                if 'base' in c:
                    base_c = c['base'].gather(1, cand).to(device)
                    for lam in args.lambdas: lo = base_c + lam * u_own; ls = base_c + lam * u_shf; out[view][lam]['own'].append(float(F.cross_entropy(lo, gold_idx))); out[view][lam]['shuf'].append(float(F.cross_entropy(ls, gold_idx)))
    res = {}
    for view in views:
        rv = {}; top1 = round(sum(tops[view]) / max(len(tops[view]), 1), 4)
        for lam, d in out[view].items():
            if not d['own']: rv[str(lam)] = {'top1': top1}; continue
            own = sum(d['own']) / len(d['own']); shf = sum(d['shuf']) / len(d['shuf']); rv[str(lam)] = {'own_ce': round(own, 4), 'shuf_ce': round(shf, 4), 'delta_shuf_own': round(shf - own, 4), 'top1': top1}
        res[view] = rv
    return res
def main(argv=None):
    args = parse_args(argv); args.lambdas = [float(x) for x in args.lambdas.split(',') if x]; device = torch.device(args.device); blob = load_blob(args.ckpt); cfg, tok, model = build_model(blob, device); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    head = model.text_decoder.head.weight.detach().float().cpu(); vocab, dim = head.shape; head_dev = head.to(device); images, text_ids, _caps, _meta = load_fixed_eval(args.eval_pt); banned = special_ids(tok); fit_rows = list(range(args.fit_start, args.fit_start + args.fit_rows)); eval_rows = list(range(args.eval_start, args.eval_start + args.eval_samples)); print(json.dumps({'stage': 'cache', 'fit': len(fit_rows), 'eval': len(eval_rows), 'device': str(device)}), flush=True)
    if args.cache_in and Path(args.cache_in).exists(): cache = torch.load(args.cache_in, map_location='cpu', weights_only=False); print(json.dumps({'stage': 'cache_loaded', 'rows': len(cache)}), flush=True)
    else:
        cache = cache_rows(model, cfg, tok, images, text_ids, fit_rows + eval_rows, device, banned, keep_base=set(eval_rows))
        if args.cache_out: Path(args.cache_out).parent.mkdir(parents=True, exist_ok=True); torch.save(cache, args.cache_out); print(json.dumps({'stage': 'cache_saved', 'path': args.cache_out}), flush=True)
    rng = random.Random(args.seed); views = [v for v in args.token_views.split(',') if v]; tot = None; cnt = 0.0
    for r in fit_rows:
        if r not in cache: continue
        c = cache[r]; part = (c['src'] * c['valid'].unsqueeze(-1)).sum(dim=0); tot = part if tot is None else tot + part; cnt += float(c['valid'].sum())
    global_mean = None if tot is None else tot / max(cnt, 1.0); agg = {v: {'pr_d': 0.0, 'mean_frac': 0.0, 'rms': 0.0} for v in ('raw', 'centered')}; stats_rows = [r for r in eval_rows if r in cache]
    for r in stats_rows:
        c = cache[r]
        for v in agg:
            st = token_stats(token_view(c['src'], c['valid'], v), c['valid'])
            for k in agg[v]: agg[v][k] += st[k]
    for v in agg: n = max(len(stats_rows), 1); agg[v] = {k: round(val / n, 5) for k, val in agg[v].items()}
    report = {'schema': 'query-readout-g0/v3', 'args': vars(args), 'vocab': vocab, 'dim': dim, 'token_stats': agg, 'global_mean': {'rms': round(float(global_mean.square().mean().sqrt()), 5), 'rows': len([r for r in fit_rows if r in cache]), 'tokens': int(cnt)} if global_mean is not None else None, 'arms': {}}; arm_specs = [(False, 'shared_Q0'), (True, 'query_Q')]
    if args.arms: keep = {a.strip() for a in args.arms.split(',') if a.strip()}; arm_specs = [(q, n) for q, n in arm_specs if ('query' if q else 'shared') in keep]
    for use_q, name in arm_specs: proj, qmap = fit(cache, [r for r in fit_rows if r in cache], head_dev, vocab, args, use_q, device, rng, head_dev, global_mean=global_mean); tr = evaluate(cache, [r for r in fit_rows if r + 1 in cache], proj, qmap if use_q else None, head_dev, vocab, args, device, rng, head_dev, views=views, global_mean=global_mean, other_shift=args.other_shift); te = evaluate(cache, [r for r in eval_rows if r + args.other_shift in cache], proj, qmap if use_q else None, head_dev, vocab, args, device, rng, head_dev, views=views, global_mean=global_mean, other_shift=args.other_shift); report['arms'][name] = {'train': tr, 'heldout': te}; print(json.dumps({'arm': name, 'train': tr, 'heldout': te}), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)); return 0
if __name__ == '__main__': sys.exit(main())
