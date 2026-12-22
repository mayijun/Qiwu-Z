#!/usr/bin/env python
'跨帧词读数（split-half / fit-row）+ 容量探针：判断两模态是否在同一坐标。\n\n口径（DEV §2.2.119）：\n- 词帧 `W_txt` 用**文本特征**岭回归到 caption 多热词标签；\n- 在同一批行的**图像特征**上逐词 AP（macro），并给 identity / 正交 Procrustes /\n  全线性三种图像侧变换——三者之差就是「规范间隙」；\n- `text_self` / `image_self` 是各自模态内的容量参照（同一岭回归口径）；\n- `--concept-cone` 额外给**集合值词锥**读数：不做任何拟合，直接用文本侧为词 `w`\n  给出的方向 `u_w^T`（fit 行含/不含 `w` 的中心化均值差）在图像上读 `cos(ẑ_i,u_w^T)`，\n  并给同模态方向 `u_w^I`（零拟合上界）与「图像整体过 Procrustes 帧后用 `u_w^T`」两列，\n  以及可行 $\tau$ 的标定（正例均值、负例均值/p90、正例超阈比例）。\n\n两种切分：\n- `--split fit`：在 `--fit-features` 上拟合、在 `--features` 上读数（跨帧、无拟合泄漏）；\n- `--split half`：每份特征自己对半切，一半拟合一半读数、两向平均（适合只有 1024 行）。\n\n本工具只读归档特征，不训练、不改模型；所有路径/词表/λ 由参数给出，不写死 run 名。\n'
from __future__ import annotations
import argparse; import json; import re; import sys; from pathlib import Path; import numpy as np; import torch; torch.set_num_threads(1); ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from dev.eval_anchor_gate import load_captions, load_siglip_tokenizer, tokenize; from dev.eval_anchor_ap import ap_per_word; from dev.common import gauge as gauge_buffer; from model.optin.shared_concept import concept_labels
def load_pair(path: Path, keys=('image_final_mean', 'text_final_mean')):
    if path.suffix == '.npz': b = np.load(path); return (torch.from_numpy(b[keys[0]]).float(), torch.from_numpy(b[keys[1]]).float())
    b = torch.load(path, map_location='cpu', weights_only=False); return (b[keys[0]].float(), b[keys[1]].float())
def ridge(x, y, lam): xc = x - x.mean(0, keepdim=True); return torch.linalg.solve(xc.t() @ xc + float(lam) * torch.eye(x.size(1)), xc.t() @ (y - y.mean(0, keepdim=True)))
def procrustes(x, y): xc = x - x.mean(0, keepdim=True); yc = y - y.mean(0, keepdim=True); U, _, Vt = torch.linalg.svd(xc.t() @ yc); return U @ Vt
def polar(m): U, _, Vt = torch.linalg.svd(m); return U @ Vt
def frame_at(t, R, d): return polar((1.0 - float(t)) * torch.eye(d) + float(t) * R)
def whiten_psd(x, ridge=0.1): cov = x.t() @ x / max(1, x.size(0) - 1); lam, U = torch.linalg.eigh(cov); lam = lam.clamp_min(0); s = lam.mean().clamp_min(1e-12); return U @ torch.diag((lam + float(ridge) * s).pow(-0.5)) @ U.t()
def cca_canonical(xi_fit, xt_fit, xi_ev, xt_ev, ks, ridge=0.1, perm_seed=None):
    mu_i = xi_fit.mean(0, keepdim=True); mu_t = xt_fit.mean(0, keepdim=True); xif, xtf = (xi_fit - mu_i, xt_fit - mu_t); xie, xte = (xi_ev - mu_i, xt_ev - mu_t); Wi, Wt = (whiten_psd(xif, ridge), whiten_psd(xtf, ridge)); Ci_f, Ct_f = (xif @ Wi, xtf @ Wt); Ci_e, Ct_e = (xie @ Wi, xte @ Wt)
    if perm_seed is not None: g = torch.Generator().manual_seed(int(perm_seed)); Ct_pair = Ct_f[torch.randperm(Ct_f.size(0), generator=g)]
    else: Ct_pair = Ct_f
    M = Ci_f.t() @ Ct_pair / max(1, Ci_f.size(0) - 1); U, S, Vh = torch.linalg.svd(M); V = Vh.t(); out = {}
    for k in sorted({int(v) for v in ks if int(v) > 0}): kk = min(int(k), int(S.numel())); Ua, Va = (U[:, :kk], V[:, :kk]); out[kk] = (Ci_f @ Ua, Ct_f @ Va, Ci_e @ Ua, Ct_e @ Va, float(S[:kk].mean()))
    return out
def word_labels(cap_path, rows, lex_ids, tok, pad, tlen): ids, valid = tokenize(load_captions(cap_path, 0), tok, int(pad), int(tlen)); present, _, active = concept_labels(ids, valid, torch.tensor(lex_ids)); return (present[:rows].float(), active[:rows])
def concept_direction(z_fit, P_fit, c, eps=1e-08):
    pos = P_fit[:, c] > 0.5
    if int(pos.sum()) < 2 or int((~pos).sum()) < 2: return []
    out = []; d = z_fit[pos].mean(0) - z_fit[~pos].mean(0)
    if float(d.norm()) >= eps: out.append((d / d.norm(), float(d.norm()), 'diff'))
    units = z_fit[pos] / z_fit[pos].norm(dim=-1, keepdim=True).clamp_min(eps); m = units.mean(0)
    if float(m.norm()) >= eps: out.append((m / m.norm(), float(m.norm()), 'proto'))
    return out
def concept_cone_block(zi_fit, zt_fit, P_fit, zi_ev, zt_ev, P_ev, act_ev, keep, R=None, cone_pca_k=(), cone_pca_side='text', cone_kprotos=(), cca_ks=(), cca_ridge=0.1, cca_null_seed=None):
    zi_fit_c = zi_fit - zi_fit.mean(0, keepdim=True); zt_fit_c = zt_fit - zt_fit.mean(0, keepdim=True); zi_ev_c = (zi_ev - zi_fit.mean(0, keepdim=True))[act_ev]; Pe = P_ev[act_ev]; rows = {'cone_ap_text_dir': [], 'cone_ap_image_dir': [], 'cone_ap_procrustes': [], 'cone_ap_text_proto': [], 'cone_ap_proto_procrustes': [], 'cone_u_norm_proto': [], 'cone_ap_swapped': [], 'cone_ap_procrustes_swapped': [], 'cone_ap_contrastive': [], 'cone_ap_contrastive_procrustes': [], 'cone_prevalence': [], 'cone_ap_reverse': [], 'cone_ap_reverse_swapped': [], 'cone_ap_text_self': [], 'cone_pos_mean': [], 'cone_neg_mean': [], 'cone_neg_p90': [], 'cone_pos_frac_above_tau': []}; zt_ev_c = (zt_ev - zt_fit.mean(0, keepdim=True))[act_ev]; canon = cca_canonical(zi_fit, zt_fit, zi_ev[act_ev], zt_ev[act_ev], cca_ks, cca_ridge) if cca_ks else {}; canon_null = cca_canonical(zi_fit, zt_fit, zi_ev[act_ev], zt_ev[act_ev], cca_ks, cca_ridge, perm_seed=cca_null_seed) if cca_ks and cca_null_seed is not None else {}; canon_corr = {str(k): v[4] for k, v in canon.items()}; kept_dirs = []; calib_inputs = []
    for c in keep:
        dts = {k: (u, n) for u, n, k in concept_direction(zt_fit_c, P_fit, c)}; dis = {k: (u, n) for u, n, k in concept_direction(zi_fit_c, P_fit, c)}
        if 'diff' not in dts: continue
        u_t = dts['diff'][0]; lab = Pe[:, c] > 0.5
        if int(lab.sum()) < 2 or int((~lab).sum()) < 2: continue
        kept_dirs.append((c, u_t, lab)); calib_inputs.append((zi_ev_c @ u_t, lab))
        for _k in cone_kprotos: _C = kprotos(zi_fit_c[P_fit[:, c] > 0.5], int(_k)).float(); _s = (zi_ev_c @ _C.t()).max(-1).values; rows.setdefault(f'cone_ap_k{int(_k)}', []).append(ap_per_word(_s, lab)); rows.setdefault(f'cone_auc_k{int(_k)}', []).append(rank_auc(_s, lab)); rows.setdefault(f'cone_calib_k{int(_k)}', []).append(cone_calibration([(_s, lab)])['leak_per_word_mean'])
        rows['cone_prevalence'].append(float(lab.float().mean())); s = zi_ev_c @ u_t; rows['cone_ap_text_dir'].append(ap_per_word(s, lab))
        if 'diff' in dis: rows['cone_ap_image_dir'].append(ap_per_word(zi_ev_c @ dis['diff'][0], lab))
        if R is not None: rows['cone_ap_procrustes'].append(ap_per_word(zi_ev_c @ R @ u_t, lab))
        for _k, (CiF, CtF, CiE, CtE, _cc) in canon.items():
            dts_k = {kk: u for u, _n, kk in concept_direction(CtF, P_fit, c)}
            if 'diff' in dts_k: rows.setdefault(f'cone_cca_{_k}', []).append(ap_per_word(CiE @ dts_k['diff'], lab))
            dis_k = {kk: u for u, _n, kk in concept_direction(CiF, P_fit, c)}
            if 'diff' in dis_k: rows.setdefault(f'cone_cca_self_{_k}', []).append(ap_per_word(CiE @ dis_k['diff'], lab)); rows.setdefault(f'cone_cca_reverse_{_k}', []).append(ap_per_word(CtE @ dis_k['diff'], lab))
            _pos = CtF[P_fit[:, c] > 0.5]
            if _pos.size(0) >= 2:
                _m = _pos.mean(0); _nn = float(_m.norm())
                if _nn > 1e-08: rows.setdefault(f'cone_cca_raw_{_k}', []).append(ap_per_word(CiE @ (_m / _nn), lab))
        for _k, (CiF, CtF, CiE, CtE, _cc) in canon_null.items():
            dts_k = {kk: u for u, _n, kk in concept_direction(CtF, P_fit, c)}
            if 'diff' in dts_k: rows.setdefault(f'cone_cca_null_{_k}', []).append(ap_per_word(CiE @ dts_k['diff'], lab))
        rows['cone_ap_text_self'].append(ap_per_word(zt_ev_c @ u_t, lab))
        if 'diff' in dis: rows['cone_ap_reverse'].append(ap_per_word(zt_ev_c @ dis['diff'][0], lab))
        if 'proto' in dts:
            u_p, n_p = dts['proto']; rows['cone_u_norm_proto'].append(n_p); rows['cone_ap_text_proto'].append(ap_per_word(zi_ev_c @ u_p, lab))
            if R is not None: rows['cone_ap_proto_procrustes'].append(ap_per_word(zi_ev_c @ R @ u_p, lab))
        pos, neg = (s[lab], s[~lab]); tau_c = float((pos.mean() + neg.quantile(0.9)) / 2.0); rows['cone_pos_mean'].append(float(pos.mean())); rows['cone_neg_mean'].append(float(neg.mean())); rows['cone_neg_p90'].append(float(neg.quantile(0.9))); rows['cone_pos_frac_above_tau'].append(float((pos >= tau_c).float().mean()))
    if len(kept_dirs) >= 3:
        for i, (_, _, lab) in enumerate(kept_dirs):
            u_other = kept_dirs[(i + 1) % len(kept_dirs)][1]; rows['cone_ap_swapped'].append(ap_per_word(zi_ev_c @ u_other, lab))
            if R is not None: rows['cone_ap_procrustes_swapped'].append(ap_per_word(zi_ev_c @ R @ u_other, lab))
            col = kept_dirs[(i + 1) % len(kept_dirs)][0]; got = {k: u for u, _, k in concept_direction(zi_fit_c, P_fit, col)}
            if 'diff' in got: rows['cone_ap_reverse_swapped'].append(ap_per_word(zt_ev_c @ got['diff'], lab))
        S = torch.stack([zi_ev_c @ u for _, u, _ in kept_dirs], dim=1); S_pr = torch.stack([zi_ev_c @ R @ u for _, u, _ in kept_dirs], dim=1) if R is not None else None; n_dir = len(kept_dirs)
        for j, (_, _, lab) in enumerate(kept_dirs):
            others = [i for i in range(n_dir) if i != j]; rows['cone_ap_contrastive'].append(ap_per_word(S[:, j] - S[:, others].mean(1), lab))
            if S_pr is not None: rows['cone_ap_contrastive_procrustes'].append(ap_per_word(S_pr[:, j] - S_pr[:, others].mean(1), lab))
        for k in cone_pca_k:
            A_t = nuisance_projection(zt_fit_c, k) if cone_pca_side in ('text', 'both') else None; A_i = nuisance_projection(zi_fit_c, k) if cone_pca_side in ('image', 'both') else None; tag = f'cone_ap_pca{int(k)}_{cone_pca_side}'; vals, vals_sw = ([], []); pattern = A_t if A_t is not None else torch.eye(zi_ev_c.size(1))
            for j, (_, u, lab) in enumerate(kept_dirs):
                u_p = pattern @ u
                if A_i is not None: u_p = A_i @ u_p
                u_p = u_p / u_p.norm().clamp_min(1e-08); vals.append(ap_per_word(zi_ev_c @ u_p, lab)); u_other = kept_dirs[(j + 1) % n_dir][1]; u_o = pattern @ u_other
                if A_i is not None: u_o = A_i @ u_o
                u_o = u_o / u_o.norm().clamp_min(1e-08); vals_sw.append(ap_per_word(zi_ev_c @ u_o, lab))
            rows[tag] = vals; rows[tag + '_swapped'] = vals_sw
    pw = {'n': [], 'col': [], 'ap_text': [], 'ap_image': [], 'ap_proto': [], 'ap_procrustes': []}
    for key in ('cone_ap_text_dir', 'cone_ap_procrustes'):
        if key in rows and len(rows[key]) == len(kept_dirs): v = rows[key]; rows[key + '_half_even'] = [float(np.mean(v[0::2]))]; rows[key + '_half_odd'] = [float(np.mean(v[1::2]))]
    if 'cone_ap_text_dir' in rows and len(rows['cone_ap_text_dir']) == len(kept_dirs):
        for j, (c, _, _) in enumerate(kept_dirs):
            pw['n'].append(int((P_fit[:, c] > 0.5).sum())); pw['col'].append(int(c)); pw['ap_text'].append(rows['cone_ap_text_dir'][j])
            for key, src in (('ap_image', 'cone_ap_image_dir'), ('ap_proto', 'cone_ap_text_proto'), ('ap_procrustes', 'cone_ap_procrustes')):
                if src in rows and len(rows[src]) == len(kept_dirs): pw[key].append(rows[src][j])
            for _k in canon:
                for _kind, _src in (('cca', f'cone_cca_{_k}'), ('cca_self', f'cone_cca_self_{_k}')):
                    if _src in rows and len(rows[_src]) == len(kept_dirs): pw.setdefault(f'{_kind}_{_k}', []).append(rows[_src][j])
    if calib_inputs:
        aucs = [rank_auc(sc, lab) for sc, lab in calib_inputs]; rows['cone_calib_auc_mean'] = [float(np.nanmean(aucs))]; calib = cone_calibration(calib_inputs)
        for _k in ('leak_shared', 'leak_per_word_mean', 'tau_per_word_cv'):
            if _k in calib: rows[f'cone_calib_{_k}'] = [calib[_k]]
    out = {k: float(np.mean(v)) if v else None for k, v in rows.items()}
    if canon_corr: out['cca_canon_corr'] = canon_corr
    return (out, rows, pw)
def kprotos(pos, k, iters=8, seed=2026):
    x = pos; kk = max(1, min(int(k), x.size(0)))
    if kk == 1: mu = x.mean(0, keepdim=True); return mu / mu.norm().clamp_min(1e-08)
    cent = [x.mean(0)]; d2 = (x - cent[0]).pow(2).sum(-1)
    for _ in range(kk - 1): idx = int(d2.argmax()); cent.append(x[idx]); d2 = torch.minimum(d2, (x - x[idx]).pow(2).sum(-1))
    C = torch.stack(cent, 0)
    for _ in range(int(iters)):
        lab = (x[:, None, :] - C[None, :, :]).pow(2).sum(-1).argmin(-1); new = []
        for j in range(kk): m = lab == j; new.append(x[m].mean(0) if bool(m.any()) else C[j])
        C = torch.stack(new, 0)
    return C / C.norm(dim=-1, keepdim=True).clamp_min(1e-08)
def nuisance_projection(z_fit_c, k):
    if int(k) <= 0: return None
    d = z_fit_c.size(1); kk = min(int(k), d, z_fit_c.size(0) - 1); _, _, Vt = torch.linalg.svd(z_fit_c, full_matrices=False); Vk = Vt[:kk]; return torch.eye(d) - Vk.t() @ Vk
def word_dir_matrix(z_fit_c, P_fit, keep, eps=1e-08):
    rows, idx = ([], [])
    for j, c in enumerate(keep):
        got = concept_direction(z_fit_c, P_fit, c); d = next((u for u, _, k in got if k == 'diff'), None)
        if d is not None: rows.append(d); idx.append(j)
    if len(rows) < 3: return (None, [])
    return (torch.stack(rows, 0), idx)
def frame_from_prototypes(zi_fit_c, zt_fit_c, P_fit, keep, rank_frac=None, subset=None):
    keep_use = list(keep) if subset is None else [keep[j] for j in subset]; UI, idx = word_dir_matrix(zi_fit_c, P_fit, keep_use); UT, _ = word_dir_matrix(zt_fit_c, P_fit, keep_use)
    if UI is None or UT is None or UI.size(0) != UT.size(0): return (None, None, None)
    R = polar(UI.t() @ UT); _, S, Vh = torch.linalg.svd(UI, full_matrices=False); r = int((S > 1e-06).sum())
    if rank_frac is not None: r = max(1, min(UI.size(0), int(float(rank_frac) * UI.size(1))))
    Q = Vh[:r].t(); P_span = Q @ Q.t(); d = zi_fit_c.size(1); R_sub = P_span @ R + (torch.eye(d) - P_span); return (R, R_sub, {'rank': r, 'words_fit': int(UI.size(0)), 'fit_residual': float((UI @ R - UT).norm() / max(1e-08, float(UT.norm())))})
def rank_auc(scores, labels):
    y = labels.bool(); n_pos = int(y.sum()); n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0: return float('nan')
    order = scores.argsort(); ranks = torch.empty_like(order, dtype=torch.float); ranks[order] = torch.arange(1, scores.numel() + 1, dtype=torch.float); return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
def cone_calibration(score_sets, cover=0.9):
    pos_all, neg_all, per_word = ([], [], [])
    for s, lab in score_sets:
        y = lab.bool()
        if int(y.sum()) < 2 or int((~y).sum()) < 2: continue
        pos_all.append(s[y]); neg_all.append(s[~y]); per_word.append((s, y))
    if not per_word: return {'n_words': 0}
    P, N = (torch.cat(pos_all), torch.cat(neg_all)); tau_shared = float(P.quantile(1.0 - float(cover))); leaks, taus = ([], [])
    for s, y in per_word: tau_w = float(s[y].quantile(1.0 - float(cover))); taus.append(tau_w); leaks.append(float((s[~y] >= tau_w).float().mean()))
    return {'n_words': len(per_word), 'cover': float(cover), 'tau_shared': tau_shared, 'leak_shared': float((N >= tau_shared).float().mean()), 'leak_per_word_mean': float(np.mean(leaks)), 'tau_per_word_std': float(np.std(taus)), 'tau_per_word_cv': float(np.std(taus) / max(1e-09, abs(np.mean(taus))))}
def read_block(zi_fit, zt_fit, P_fit, zi_ev, zt_ev, P_ev, act_ev, keep, lam, frame_path=(), frame_from='procrustes', frame_seed=2026, mix_fractions=(), mix_null_seed=99, concept_cone=False, cone_pca_k=(), cone_pca_side='text', proto_frame=False, cone_kprotos=(), cone_cca_k=(), cone_cca_ridge=0.1, cone_cca_null_seed=None, frame_R=None):
    Wt = ridge(zt_fit, P_fit, lam); Wi = ridge(zi_fit, P_fit, lam); R = procrustes(zi_fit, zt_fit) if frame_R is None else frame_R.to(device=zi_fit.device, dtype=zi_fit.dtype)
    if frame_from == 'random': g = torch.Generator().manual_seed(int(frame_seed)); R = polar(torch.randn(zi_fit.size(1), zi_fit.size(1), generator=g))
    A = ridge(zi_fit, zt_fit, lam); mu_i = zi_fit.mean(0, keepdim=True); mu_t = zt_fit.mean(0, keepdim=True); out, per_word = ({}, {}); _d = int(R.size(0)); _tr = float(torch.diagonal(R).sum()); _cos = max(-1.0, min(1.0, (_tr - 1.0) / max(1, _d - 1))); out['frame_angle_deg'] = float(np.degrees(np.arccos(_cos))); out['frame_residual'] = float(torch.linalg.matrix_norm(R - torch.eye(_d)).item() / (2.0 * _d) ** 0.5)
    for tag, x in (('identity', zi_ev[act_ev] - mu_i), ('procrustes', (zi_ev[act_ev] - mu_i) @ R), ('linear_ridge', (zi_ev[act_ev] - mu_i) @ A)): s = x @ Wt; per_word[tag] = np.array([ap_per_word(s[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); out[tag] = float(per_word[tag].mean())
    if proto_frame:
        Rp, Rps, meta = frame_from_prototypes(zi_fit - mu_i, zt_fit - mu_t, P_fit, keep)
        if Rp is not None:
            out['proto_frame_meta'] = meta
            for tag, Mtx in (('proto_frame', Rp), ('proto_frame_sub', Rps)): x_ev = (zi_ev[act_ev] - mu_i) @ Mtx; s = x_ev @ Wt; per_word[tag] = np.array([ap_per_word(s[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); out[tag] = float(per_word[tag].mean()); Wi_f = ridge(zi_fit - mu_i, P_fit, lam) if Mtx is Rp else None; Wi_r = ridge((zi_fit - mu_i) @ Mtx, P_fit, lam); vals_self = np.array([ap_per_word((x_ev @ Wi_r)[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); out[f'{tag}_self_refit'] = float(vals_self.mean())
        n_keep = len(keep); two = [list(range(0, n_keep, 2)), list(range(1, n_keep, 2))]; ho = {'fit': [], 'holdout': [], 'holdout_sub': []}
        for a_idx, b_idx in (two, two[::-1]):
            Rh, Rhs, _meta = frame_from_prototypes(zi_fit - mu_i, zt_fit - mu_t, P_fit, keep, subset=a_idx)
            if Rh is None: continue
            for tag, Mtx, key in (('fit', Rh, 'fit'), ('holdout', Rh, 'holdout'), ('holdout_sub', Rhs, 'holdout_sub')): s = (zi_ev[act_ev] - mu_i) @ Mtx @ Wt; cols = keep if key == 'fit' else [keep[j] for j in b_idx]; ho[key].append(np.mean([ap_per_word(s[:, c], P_ev[act_ev][:, c] > 0.5) for c in cols]))
        out['proto_frame_holdout'] = {k: float(np.mean(v)) if v else None for k, v in ho.items()}
    if frame_path:
        out['frame_path'] = {}; x_i = zi_ev[act_ev] - mu_i
        for t in frame_path: Rt = frame_at(t, R, zi_fit.size(1)); s = x_i @ Rt @ Wt; vals = np.array([ap_per_word(s[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); out['frame_path'][f'{float(t):.2f}'] = float(vals.mean()); per_word[f'frame_{float(t):.2f}'] = vals
    if mix_fractions:
        out['mix_path'] = {}; x_i = zi_ev[act_ev] - mu_i; x_t = zt_ev[act_ev] - mu_t; scale = x_i.norm(dim=-1, keepdim=True); unit_t = x_t / x_t.norm(dim=-1, keepdim=True).clamp_min(1e-08); g = torch.Generator().manual_seed(int(mix_null_seed)); perm = torch.randperm(x_t.size(0), generator=g)
        for s_frac in mix_fractions:
            for tag, target in (('mix', unit_t), ('mix_null', unit_t[perm])):
                z = (1.0 - float(s_frac)) * x_i + float(s_frac) * scale * target; vals = np.array([ap_per_word((z @ Wt)[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); key = f'{tag}_{float(s_frac):.2f}'; out['mix_path'][key] = float(vals.mean()); per_word[key] = vals
                if tag == 'mix': vals_self = np.array([ap_per_word((z @ Wi)[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); out['mix_path'][f'image_self_{float(s_frac):.2f}'] = float(vals_self.mean())
    s_t = (zt_ev[act_ev] - mu_t) @ Wt; per_word['text_self'] = np.array([ap_per_word(s_t[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); out['text_self'] = float(per_word['text_self'].mean()); s_i = (zi_ev[act_ev] - mu_i) @ Wi; per_word['image_self'] = np.array([ap_per_word(s_i[:, c], P_ev[act_ev][:, c] > 0.5) for c in keep]); out['image_self'] = float(per_word['image_self'].mean())
    if concept_cone:
        cone, cone_rows, cone_pw = concept_cone_block(zi_fit, zt_fit, P_fit, zi_ev, zt_ev, P_ev, act_ev, keep, R=R, cone_pca_k=cone_pca_k, cone_pca_side=cone_pca_side, cone_kprotos=cone_kprotos, cca_ks=cone_cca_k, cca_ridge=cone_cca_ridge, cca_null_seed=cone_cca_null_seed); out['cone'] = cone; out['cone_per_word'] = cone_pw
        for k, v in cone_rows.items():
            if v: per_word[k] = np.array(v)
    out['words'] = len(keep); return (out, per_word)
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--features', action='append', required=True, help='name:path（.npz/.pt；读数批次）'); p.add_argument('--fit-features', default='', help='split=fit 时每个臂的拟合批次，形如 name:path（可多次）'); p.add_argument('--split', choices=['fit', 'half'], default='half'); p.add_argument('--fit-captions', default='', help='split=fit 时拟合行的 captions'); p.add_argument('--captions', required=True); p.add_argument('--lexicon', required=True); p.add_argument('--lambda', dest='lam', type=float, default=10.0); p.add_argument('--min-positives', type=int, default=5); p.add_argument('--pairs', default='', help='a:b,... 按词配对 bootstrap'); p.add_argument('--frame-path', default='', help='t 列表（如 0.1,0.25,0.5,0.75,1）：用 R_t=polar((1-t)I+tR) 读数，量化读数对帧精度的敏感度；空=不算'); p.add_argument('--frame-from', choices=['procrustes', 'random'], default='procrustes', help='帧路径的终点帧：procrustes=配对拟合帧；random=固定种子随机正交（对照）'); p.add_argument('--frame-seed', type=int, default=2026); p.add_argument('--mix-fractions', default='', help='s 列表：把图像中心化向量按 s 混向配对文本方向后读数（锥约束的只读代理），同时给出打散配对的对照；空=不算'); p.add_argument('--mix-null-seed', type=int, default=99); p.add_argument('--z-keys', default='image_final_mean,text_final_mean', help='特征列名：image 键,text 键；用于比较同一 dump 的 frontend/head 深度'); p.add_argument('--concept-cone', action='store_true', help='额外给集合值词锥读数（零拟合：文本侧词方向直接读图像，含同模态上界与 Procrustes 后读数、可行 tau 标定）；默认关闭'); p.add_argument('--cone-pca-k', default='', help='k 列表（如 1,4,16,64）：把词方向投到 fit 行 top-k 主方向补空间后再读数（无监督 nuisance 扫描，含同投影的 null）；空=不算'); p.add_argument('--cone-pca-side', choices=['text', 'image', 'both'], default='text', help='nuisance 子空间取自哪一侧的 fit 残差（默认 text）'); p.add_argument('--cone-kprotos', default='', help='k 列表（如 1,2,4,8）：每个词建成 k 个原型，读出取 max_j cos，测「词=一组 Z 坐标」比单方向强多少；空=不算'); p.add_argument('--cone-cca-k', default='', help='k 列表（如 32,64,256）：在配对 CCA 规范坐标里做同一零拟合读数（fit 行估计白化+top-k 奇异方向，eval 行套用）；空=不算'); p.add_argument('--cone-cca-ridge', type=float, default=0.1, help='CCA 白化的相对岭（相对平均特征值）；默认 .1 与 (9i) 的 .277 同口径'); p.add_argument('--cone-cca-null-seed', type=int, default=-1, help='>=0 时额外给打散配对 CCA 旋转的 null 读数（cone_cca_null_*）'); p.add_argument('--proto-frame', action='store_true', help='额外用**只用词身份**（不用配对）拟合帧：R=polar(U_IᵀU_T) 与只在 span(U_I) 上生效的 R_sub；同报两者下的 AP 与 image_self'); p.add_argument('--instance', action='store_true', help='额外报实例级配对检索（identity / procrustes / cca_k 的 i2t/t2i top1/top5/中位排名）；需要 --split fit'); p.add_argument('--instance-null-seed', type=int, default=-1, help='>=0 时用打散 fit 配对重估正交帧，作为实例级 null'); p.add_argument('--frame-diag', action='store_true', help='报支撑秩、split-half 全帧弦距离与 top-r 子空间主角（诊断，不是门禁）'); p.add_argument('--frame-save-dir', default='', help='把每个臂在 fit 行上估的正交帧存成 <dir>/<name>.npz（含 n_fit/support_rank）'); p.add_argument('--frame-load', default='', help='加载外部帧 npz（只复用 R，均值仍由目标臂 fit 行估计；用于跨 ckpt 借帧反作弊）'); p.add_argument('--fit-max-rows', type=int, default=0, help='只用前/随机 n 行 fit 特征估计帧（预算曲线）；0=全部'); p.add_argument('--fit-subset-seed', type=int, default=2026, help='--fit-max-rows 的随机子集种子；<0 表示取前 n 行而非随机子集'); p.add_argument('--bootstrap', type=int, default=1000); p.add_argument('--seed', type=int, default=2026); p.add_argument('--out', required=True); a = p.parse_args(argv); fracs = tuple((float(v) for v in a.frame_path.split(',') if v.strip())); mixes = tuple((float(v) for v in a.mix_fractions.split(',') if v.strip())); z_keys = tuple((v.strip() for v in a.z_keys.split(','))); pca_ks = tuple((int(v) for v in a.cone_pca_k.split(',') if v.strip())); kprotos_k = tuple((int(v) for v in a.cone_kprotos.split(',') if v.strip())); cca_k = tuple((int(v) for v in a.cone_cca_k.split(',') if v.strip())); cca_null = int(a.cone_cca_null_seed) if int(a.cone_cca_null_seed) >= 0 else None
    if a.instance and a.split != 'fit': raise SystemExit('--instance 需要 --split fit（fit 行估帧、eval 行读实例）')
    frame_R, frame_meta = gauge_buffer.load_frame(Path(a.frame_load)) if a.frame_load else (None, None); lex = json.loads(Path(a.lexicon).read_text(encoding='utf-8')); lex_ids = [int(v) for v in lex['ids']]; tok, pad = load_siglip_tokenizer(lex.get('model')); tlen = int(lex.get('text_len') or 64); n_lex = len(lex_ids); out = {'protocol': {'split': a.split, 'lambda': a.lam, 'instance': bool(a.instance), 'frame_diag': bool(a.frame_diag), 'frame_load': a.frame_load or None, 'fit_max_rows': int(a.fit_max_rows), 'arms': {}}, 'arms': {}, 'pairs': {}}; words = {}
    if a.split == 'fit':
        fit_map = {}
        for spec in a.fit_features.split(','):
            if spec.strip(): name, path = spec.split(':', 1); fit_map[name] = load_pair(Path(path), z_keys)
        for spec in a.features:
            name, path = spec.split(':', 1); zi_e, zt_e = load_pair(Path(path), z_keys); zi_f, zt_f = fit_map[name]; Pf, _ = word_labels(a.fit_captions, zi_f.size(0), lex_ids, tok, pad, tlen)
            if int(a.fit_max_rows) > 0 and int(zi_f.size(0)) > int(a.fit_max_rows):
                n_fit = int(a.fit_max_rows)
                if int(a.fit_subset_seed) >= 0: g = torch.Generator().manual_seed(int(a.fit_subset_seed)); idx = torch.randperm(zi_f.size(0), generator=g)[:n_fit].sort().values
                else: idx = torch.arange(n_fit)
                zi_f, zt_f, Pf = (zi_f[idx], zt_f[idx], Pf[idx])
            Pe, act_e = word_labels(a.captions, zi_e.size(0), lex_ids, tok, pad, tlen); act = torch.where(act_e)[0]; keep = [c for c in range(n_lex) if int(Pe[act][:, c].sum()) >= a.min_positives]; res, pw = read_block(zi_f, zt_f, Pf, zi_e, zt_e, Pe, act, keep, a.lam, fracs, a.frame_from, a.frame_seed, mixes, concept_cone=a.concept_cone, cone_pca_k=pca_ks, cone_pca_side=a.cone_pca_side, proto_frame=a.proto_frame, cone_kprotos=kprotos_k, cone_cca_k=cca_k, cone_cca_ridge=a.cone_cca_ridge, cone_cca_null_seed=cca_null, frame_R=frame_R); out['arms'][name] = res; words[name] = pw
            if a.instance:
                R_inst = frame_R if frame_R is not None else gauge_buffer.fit_procrustes(zi_f, zt_f)['R']; inst = gauge_buffer.instance_metrics(zi_f, zt_f, zi_e, zt_e, frame_R=R_inst, cca_ks=cca_k, cca_ridge=a.cone_cca_ridge)
                if int(a.instance_null_seed) >= 0: g = torch.Generator().manual_seed(int(a.instance_null_seed)); perm = torch.randperm(zi_f.size(0), generator=g); R_null = gauge_buffer.fit_procrustes(zi_f, zt_f[perm])['R']; inst['null'] = gauge_buffer.instance_metrics(zi_f, zt_f, zi_e, zt_e, frame_R=R_null)['procrustes']
                res['instance'] = inst; vals = {k: v['i2t']['top1'] for k, v in inst.items() if isinstance(v, dict) and 'i2t' in v}; print(f'{name:14s} instance i2t top1 ' + ' '.join((f'{k}={v:.4f}' for k, v in vals.items())))
            if a.frame_diag:
                diag = gauge_buffer.frame_diagnostics(zi_f, zt_f)
                if frame_meta is not None: diag['loaded_frame_meta'] = frame_meta
                res['frame_diag'] = diag; sh = diag['split_half'][0]; print(f"{name:14s} frame diag support {diag['singular_ratio_1e2']}/{diag['singular_ratio_1e3']} | split-half chord {sh['full_frame_chord']:.3f} | top64 right med {sh['subspace']['64']['right_median']:.1f}°")
            if a.frame_save_dir: fr = gauge_buffer.fit_procrustes(zi_f, zt_f) if frame_R is None else {'R': frame_R, 's': None, 'mu_x': zi_f.mean(0, keepdim=True), 'mu_y': zt_f.mean(0, keepdim=True)}; meta = {'arm': name, 'n_fit': int(zi_f.size(0)), 'd': int(zi_f.size(1)), 'split': a.split, 'z_keys': list(z_keys), 'lambda': float(a.lam), 'instance': bool(a.instance), 'frame_diag': bool(a.frame_diag)}; gauge_buffer.save_frame(Path(a.frame_save_dir) / f'{name}.npz', fr, meta)
            if a.proto_frame and 'proto_frame' in res: ho = res.get('proto_frame_holdout', {}); print(f"{name:14s} proto_frame {res['proto_frame']:.4f} (self-refit {res['proto_frame_self_refit']:.4f}) | sub {res['proto_frame_sub']:.4f} (self-refit {res['proto_frame_sub_self_refit']:.4f}) | holdout-word {ho.get('holdout')} (sub {ho.get('holdout_sub')}) | fit-res {res['proto_frame_meta']['fit_residual']:.3f}")
            print(f"{name:14s} identity {res['identity']:.4f} | procrustes {res['procrustes']:.4f} | ridge {res['linear_ridge']:.4f} | text_self {res['text_self']:.4f} | image_self {res['image_self']:.4f} | words {res['words']} | frame {res.get('frame_angle_deg', float('nan')):.1f}° res {res.get('frame_residual', float('nan')):.3f}")
            if a.concept_cone and res.get('cone'):
                c = res['cone']; print(f"{name:14s} cone_text {c['cone_ap_text_dir']:.4f} | cone_image {c['cone_ap_image_dir']} | cone_procrustes {c['cone_ap_procrustes']} | pos_mean {c['cone_pos_mean']:.3f} | neg_mean {c['cone_neg_mean']:.3f} | swap {c['cone_ap_swapped']:.4f}/{c['cone_ap_procrustes_swapped']:.4f} | proto {c['cone_ap_text_proto']:.4f} (|u| {c['cone_u_norm_proto']:.2f}) / {c['cone_ap_proto_procrustes']:.4f}")
                for _k in sorted((k for k in c if re.fullmatch('cone_cca_\\d+', k))): _kk = _k.rsplit('_', 1)[1]; _self = c.get(f'cone_cca_self_{_kk}'); _cc = (c.get('cca_canon_corr') or {}).get(_kk); print(f'{name:14s} cca k={_kk:>3s} text {c[_k]:.4f} (self {(_self if _self is None else round(_self, 4))}) | canon_corr {(None if _cc is None else round(_cc, 3))}')
    else:
        for spec in a.features:
            name, path = spec.split(':', 1); zi, zt = load_pair(Path(path), z_keys); P, act_e = word_labels(a.captions, zi.size(0), lex_ids, tok, pad, tlen); act = torch.where(act_e)[0]; half = int(act.numel()) // 2; halves = [(act[:half], act[half:]), (act[half:], act[:half])]; per_dir, per_word = ([], []); keep = [c for c in range(n_lex) if min(int((P[halves[0][0]][:, c] > 0.5).sum()), int((P[halves[1][0]][:, c] > 0.5).sum())) >= a.min_positives]
            for fit_rows, ev_rows in halves: local = torch.arange(ev_rows.numel()); res, pw = read_block(zi[fit_rows], zt[fit_rows], P[fit_rows], zi[ev_rows], zt[ev_rows], P[ev_rows], local, keep, a.lam, fracs, a.frame_from, a.frame_seed, mixes, concept_cone=a.concept_cone, cone_pca_k=pca_ks, cone_pca_side=a.cone_pca_side, proto_frame=a.proto_frame, cone_kprotos=kprotos_k, cone_cca_k=cca_k, cone_cca_ridge=a.cone_cca_ridge, cone_cca_null_seed=cca_null, frame_R=frame_R); per_dir.append(res); per_word.append(pw)
            keys = ('identity', 'procrustes', 'linear_ridge', 'text_self', 'image_self', 'frame_angle_deg', 'frame_residual'); res = {k: float(np.mean([d[k] for d in per_dir])) for k in keys}; res['words'] = per_dir[0]['words']; res['per_direction'] = per_dir
            if fracs: res['frame_path'] = {t: float(np.mean([d['frame_path'][t] for d in per_dir])) for t in per_dir[0]['frame_path']}
            out['arms'][name] = res; shared_keys = [k for k in per_word[0] if all((k in pw for pw in per_word))]; words[name] = {k: np.mean([pw[k] for pw in per_word], axis=0) for k in shared_keys}
            if a.concept_cone and per_dir[0].get('cone'):
                res['cone'] = {}
                for k, v0 in per_dir[0]['cone'].items():
                    if isinstance(v0, dict): res['cone'][k] = v0; continue
                    vals = [d['cone'][k] for d in per_dir if isinstance(d['cone'].get(k), (int, float))]; res['cone'][k] = float(np.mean(vals)) if vals else None
            if a.proto_frame and 'proto_frame' in res: ho = res.get('proto_frame_holdout', {}); print(f"{name:14s} proto_frame {res['proto_frame']:.4f} (self-refit {res['proto_frame_self_refit']:.4f}) | sub {res['proto_frame_sub']:.4f} (self-refit {res['proto_frame_sub_self_refit']:.4f}) | holdout-word {ho.get('holdout')} (sub {ho.get('holdout_sub')}) | fit-res {res['proto_frame_meta']['fit_residual']:.3f}")
            print(f"{name:14s} identity {res['identity']:.4f} | procrustes {res['procrustes']:.4f} | ridge {res['linear_ridge']:.4f} | text_self {res['text_self']:.4f} | image_self {res['image_self']:.4f} | words {res['words']} | frame {res.get('frame_angle_deg', float('nan')):.1f}° res {res.get('frame_residual', float('nan')):.3f}")
            if a.concept_cone and res.get('cone'):
                c = res['cone']; print(f"{name:14s} cone_text {c['cone_ap_text_dir']:.4f} | cone_image {c['cone_ap_image_dir']} | cone_procrustes {c['cone_ap_procrustes']} | pos_mean {c['cone_pos_mean']:.3f} | neg_mean {c['cone_neg_mean']:.3f} | swap {c['cone_ap_swapped']:.4f}/{c['cone_ap_procrustes_swapped']:.4f} | proto {c['cone_ap_text_proto']:.4f} (|u| {c['cone_u_norm_proto']:.2f}) / {c['cone_ap_proto_procrustes']:.4f}")
                for _k in sorted((k for k in c if re.fullmatch('cone_cca_\\d+', k))): _kk = _k.rsplit('_', 1)[1]; _self = c.get(f'cone_cca_self_{_kk}'); _cc = (c.get('cca_canon_corr') or {}).get(_kk); print(f'{name:14s} cca k={_kk:>3s} text {c[_k]:.4f} (self {(_self if _self is None else round(_self, 4))}) | canon_corr {(None if _cc is None else round(_cc, 3))}')
    rng = np.random.default_rng(a.seed)
    for spec in [s for s in a.pairs.split(',') if s.strip()]:
        x, y = spec.split(':')
        if x not in words or y not in words: continue
        pair_keys = ['identity', 'procrustes', 'linear_ridge', 'text_self', 'image_self', 'ap_text', 'ap_procrustes']; pair_keys += sorted({k for k in words[x] if k.startswith(('cca_', 'ap_cca'))} & {k for k in words[y] if k.startswith(('cca_', 'ap_cca'))})
        for key in pair_keys:
            if key not in words[x] or key not in words[y]: continue
            diff = words[x][key] - words[y][key]; idx = rng.integers(0, diff.size, size=(int(a.bootstrap), diff.size)); means = diff[idx].mean(axis=1); out['pairs'][f'{x}-{y}:{key}'] = {'delta': float(diff.mean()), 'ci95': [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))], 'words_pos': int((diff > 0).sum()), 'words': int(diff.size)}
        d = out['pairs'][f'{x}-{y}:identity']; print(f"Δ {x}-{y}: identity {d['delta']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] | procrustes {out['pairs'][f'{x}-{y}:procrustes']['delta']:+.4f}")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); return 0
if __name__ == '__main__': raise SystemExit(main())
