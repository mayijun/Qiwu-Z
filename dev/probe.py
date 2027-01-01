#!/usr/bin/env python
'统一探针入口：新探针优先做成这里的子命令，而不是新增顶层 dev/probe_*.py。\n\n用法::\n\n    .venv/bin/python dev/probe.py --list\n    .venv/bin/python dev/probe.py supply <ckpt> <manifest> --output s.json\n    .venv/bin/python dev/probe.py pooled_geometry --features f.pt --output g.json\n\n设计约束（见 AGENTS.md「dev/ 目录通用化约束」）：\n\n* 兼容层：``dev/probe.py <name> ...`` 会转发到既有的 ``dev/probe_<name>.py``，\n  原脚本路径继续可用，历史命令与 experiments/ 记录不受影响；\n* 收敛层：新探针在本文件内用 ``@command("name")`` 注册 ``run(argv)`` 函数，\n  共享 ``dev/common/`` 原语，不再新增顶层文件；\n* 一次性分析（绑定某个实验编号、某个 run、某个一次性特征导出）不进入这里，\n  写 ``/tmp/<task>/`` 或 ``experiments/<date>_<slug>/scripts/``；\n* 准入校验：``python scripts/check_repo_hygiene.py --staged``（pre-commit 执行）。\n\n新增子命令示例::\n\n    @command("my_probe")\n    def _my_probe(argv=None):\n        ap = argparse.ArgumentParser(prog="dev/probe.py my_probe")\n        ap.add_argument("--features", required=True)\n        ap.add_argument("--output", required=True)\n        args = ap.parse_args(argv)\n        ...\n        return 0\n'
from __future__ import annotations
import argparse; import ast; import importlib; import inspect; import sys; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
COMMANDS: dict[str, callable] = {}
def command(name: str):
    def register(fn): COMMANDS[name] = fn; return fn
    return register
def legacy_modules() -> dict[str, Path]:
    found = {}
    for path in sorted((ROOT / 'dev').glob('probe_*.py')): found[path.stem[len('probe_'):]] = path
    return found
def _summary(path: Path) -> str:
    try: doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8', errors='replace'))) or ''
    except SyntaxError: return '(语法错误)'
    for line in doc.splitlines():
        line = line.strip()
        if line: return line[:88]
    return '(无 docstring)'
def _run_legacy(name: str, path: Path, argv: list[str]) -> int:
    module = importlib.import_module(f'dev.{path.stem}'); entry = getattr(module, 'main', None)
    if entry is None: print(f'[probe] {path.name} 没有 main()，无法通过统一入口调用', file=sys.stderr); return 2
    takes_argv = bool(inspect.signature(entry).parameters)
    if takes_argv: result = entry(argv)
    else:
        saved = sys.argv
        try: sys.argv = [f'dev/{path.name}', *argv]; result = entry()
        finally: sys.argv = saved
    return 0 if result is None else int(result)
def list_commands() -> int:
    print('内置子命令（dev/probe.py 内注册）:')
    if COMMANDS:
        for name in sorted(COMMANDS): doc = (COMMANDS[name].__doc__ or '').strip().splitlines(); print(f"  {name:32s} {(doc[0][:70] if doc else '')}")
    else: print('  (空：新探针用 @command 注册)')
    legacy = legacy_modules(); print(f'\n兼容层：dev/probe_<name>.py（{len(legacy)} 个，逐步收敛为内置子命令）:')
    for name, path in legacy.items(): print(f'  {name:32s} {_summary(path)}')
    return 0
@command('geometry_audit')
def _geometry_audit(argv=None):
    import json; from pathlib import Path; import torch; ap = argparse.ArgumentParser(prog='dev/probe.py geometry_audit'); ap.add_argument('--features', required=True, help='特征 .pt/.npz：任意 [N,d] 或 [N,L,d] 张量，或含该键的 dict'); ap.add_argument('--tensor-key', default='', help='dict 内的特征键；缺省依次尝试 image_final_mean/pooled/features/z'); ap.add_argument('--paired-key', default='', help='可选配对特征键（同一 N），用于 RSA/配对检索'); ap.add_argument('--labels-key', default='', help='可选标签键： [N] 单标签或 [N,K] 多标签 bool'); ap.add_argument('--captions-from', default='', help='可选 eval .pt；用 caption 词频构造弱类标签'); ap.add_argument('--min-df', type=int, default=12); ap.add_argument('--max-df', type=float, default=0.5); ap.add_argument('--top-words', type=int, default=40); ap.add_argument('--min-samples', type=int, default=12); ap.add_argument('--folds', type=int, default=4); ap.add_argument('--n-eff', type=float, default=None, help='可选有效样本数（如 EMA 的 1/eta）；只记录，不改分母'); ap.add_argument('--shrink-grid', default='0,0.05,0.1,0.2,0.4'); ap.add_argument('--target-key', default='', help='可选目标/潜变量特征键（同 N；[N]/[N,k]/[N,L,k]），用于 held-out linear R² 与 first-PC order'); ap.add_argument('--pr-low', type=float, default=None, help='联合塌缩判据的 PR 低阈值（需与 --r2-high/--min-candidate-n 同给）；缺省只报告读数不判型'); ap.add_argument('--r2-high', type=float, default=None, help='联合塌缩判据的 held-out 线性 R² 高阈值'); ap.add_argument('--target-rank', type=int, default=None, help='目标潜维 k（可替代 --pr-low 作为低秩条件 PR<=k）'); ap.add_argument('--auc-high', type=float, default=None, help='manifold 弱标签 held-out AUC 候选阈值'); ap.add_argument('--min-candidate-n', type=int, default=None, help='候选/判型所需最小样本数（显式；缺省不判候选）'); ap.add_argument('--partition-key', default='', help='可选二分分区标签键（恰好两个取值），用于两分区 PCA 主子空间主角对齐'); ap.add_argument('--principal-rank', type=int, default=None, help='主子空间固定秩（缺省按 --principal-energy-threshold 选支撑秩）'); ap.add_argument('--principal-energy-threshold', type=float, default=0.99, help='主子空间累计能量阈值（显式）'); ap.add_argument('--output', required=True); args = ap.parse_args(argv); from dev.common import geometry
    from dev.common.ckpt import load_any_blob
    blob = load_any_blob(args.features); key = args.tensor_key
    if not key:
        for cand in ('image_final_mean', 'pooled', 'features', 'z', 'tokens'):
            if isinstance(blob, dict) and cand in blob: key = cand; break
        if not key and isinstance(blob, torch.Tensor): key = '<tensor>'
    if not key: raise SystemExit(f'无法确定特征键，请用 --tensor-key；现有键：{list(blob)[:12]}')
    x = blob if key == '<tensor>' else blob[key]
    if isinstance(x, dict): raise SystemExit(f'键 {key} 是 dict，不是张量')
    if not hasattr(x, 'shape') or x.ndim not in (2, 3): raise SystemExit(f"特征形状不支持：{getattr(x, 'shape', None)}")
    shape = tuple(x.shape)
    if x.ndim == 3: n, length, d = x.shape; x_sample = x.mean(dim=1); x_flat = x.reshape(n * length, d); view = f'token_flatten[{length}]'
    else: x_sample = x; x_flat = x; view = 'sample'
    shrinks = tuple((float(s) for s in args.shrink_grid.split(',') if s)); target = None; target_key = args.target_key or None
    if target_key:
        if not isinstance(blob, dict) or target_key not in blob: raise SystemExit(f'target key 不存在：{target_key}')
        t = blob[target_key]; t = t if torch.is_tensor(t) else torch.as_tensor(t)
        if t.ndim == 3: t = t.mean(dim=1)
        elif t.ndim == 1: t = t.reshape(-1, 1)
        if t.ndim != 2 or t.size(0) != x_sample.size(0): raise SystemExit(f'target 形状 {tuple(t.shape)} 与主特征行数 {x_sample.size(0)} 不一致')
        target = t.detach().double()
    sample_audit = geometry.geometry_audit(x_sample, n_eff=args.n_eff, shrink_grid=shrinks, target=target, min_n=2, sufficient_n=args.min_candidate_n, pr_low=args.pr_low, r2_high=args.r2_high, target_rank=args.target_rank)
    report = {'schema': 'geometry-audit/v1', 'args': vars(args), 'provenance': {'features': args.features, 'tensor_key': key, 'target_key': target_key, 'shape': shape, 'view': view}, 'sample_level': sample_audit}
    if view != 'sample': report['token_flat'] = geometry.geometry_audit(x_flat, n_eff=args.n_eff, shrink_grid=shrinks)
    if args.paired_key:
        y = blob[args.paired_key] if isinstance(blob, dict) else None
        if y is None: raise SystemExit(f'paired key 不存在：{args.paired_key}')
        if y.ndim == 3: y_sample = y.mean(dim=1)
        else: y_sample = y
        if y_sample.size(0) != x_sample.size(0): raise SystemExit('paired 特征行数与主特征不一致')
        report['paired'] = {'key': args.paired_key, 'rsa_centered': geometry.rsa(x_sample, y_sample, center=True), 'retrieval_centered': geometry.retrieval_top1(x_sample, y_sample, center=True), 'rsa_raw': geometry.rsa(x_sample, y_sample, center=False)}
    names = None; membership = None
    if args.labels_key:
        labels = blob[args.labels_key]; labels = labels if hasattr(labels, 'shape') else torch.tensor(labels)
        if labels.ndim == 1:
            vals = [v for v in labels.tolist() if int(v) >= 0]; uniq = sorted(set((int(v) for v in vals))); membership = torch.zeros(labels.numel(), len(uniq), dtype=torch.bool)
            for k, v in enumerate(uniq): membership[:, k] = labels == v
            names = [f'class_{v}' for v in uniq]
        elif labels.ndim == 2: membership = labels.bool(); names = [f'class_{k}' for k in range(labels.size(1))]
        else: raise SystemExit('labels 只支持 [N] 或 [N,K]')
    elif args.captions_from:
        ev = torch.load(args.captions_from, map_location='cpu', weights_only=False); captions = list(ev.get('captions') or [])
        if len(captions) != x_sample.size(0): raise SystemExit(f'caption 行数 {len(captions)} 与特征行数 {x_sample.size(0)} 不一致')
        names, membership = geometry.caption_word_labels(captions, min_df=args.min_df, max_df=args.max_df, top_words=args.top_words); report['label_source'] = {'type': 'caption_word_presence', 'captions_from': args.captions_from, 'names': names, 'df': membership.sum(0).tolist()}
    if membership is not None: report['manifold'] = geometry.manifold_audit(x_sample, membership, names, min_samples=args.min_samples, folds=args.folds, candidate_pr_low=args.pr_low, candidate_auc_high=args.auc_high, candidate_min_n=args.min_candidate_n)
    if args.partition_key:
        if not isinstance(blob, dict) or args.partition_key not in blob: raise SystemExit(f'partition key 不存在：{args.partition_key}')
        pv = blob[args.partition_key]
        raw = pv.reshape(-1).tolist() if torch.is_tensor(pv) else (pv.reshape(-1).tolist() if hasattr(pv, 'reshape') else pv)
        def _flat(v): return sum((_flat(e) for e in v), []) if isinstance(v, (list, tuple)) else [v]
        flat = _flat(raw)
        if len(flat) != x_sample.size(0): raise SystemExit(f'partition 行数 {len(flat)} 与特征行数 {x_sample.size(0)} 不一致')
        uniq = list(dict.fromkeys(flat))
        if len(uniq) != 2: raise SystemExit(f'partition-key 需要恰好两个取值，得到 {uniq[:8]}')
        mask = torch.tensor([v == uniq[0] for v in flat], dtype=torch.bool)
        if int(mask.sum()) < 2 or int((~mask).sum()) < 2: raise SystemExit('每个分区至少需要 2 行')
        pa = geometry.principal_angle_alignment(x_sample[mask], x_sample[~mask], subspace='feature', rank=args.principal_rank, energy_threshold=args.principal_energy_threshold)
        pa['partition_key'] = args.partition_key; pa['partition_values'] = [str(uniq[0]), str(uniq[1])]
        report['principal_alignment'] = pa
    manifold_summary = None
    if 'manifold' in report:
        mf = report['manifold']; manifold_summary = {'n_classes': mf.get('n_classes'), 'mean_dim_pr': mf.get('mean_dim_pr'), 'ridge_macro_auc': mf.get('ridge_macro_auc'), 'inter_class_corr_abs': mf.get('inter_class_corr_abs'), 'candidate_readout': mf.get('candidate_readout')}
    pa_summary = None
    if 'principal_alignment' in report:
        pa = report['principal_alignment']; pa_summary = {'valid': pa.get('valid'), 'x_rank': pa.get('x_rank'), 'y_rank': pa.get('y_rank'), 'x_support_energy_fraction': pa.get('x_support_energy_fraction'), 'y_support_energy_fraction': pa.get('y_support_energy_fraction'), 'principal_cosines': pa.get('principal_cosines')}
    summary = {'output': args.output, 'sample_pr_d': report['sample_level']['views']['centered_covariance'].get('pr_over_d'), 'sample_rank99': report['sample_level']['views']['centered_covariance'].get('rank99'), 'normalized_pr_d': report['sample_level']['views']['l2_normalized_centered'].get('pr_over_d'), 'trace': report['sample_level'].get('trace'), 'linear_r2': report['sample_level'].get('linear_r2'), 'order': report['sample_level'].get('order'), 'typology': report['sample_level'].get('typology'), 'reason_codes': (report['sample_level'].get('collapse_typology') or {}).get('reason_codes'), 'manifold': manifold_summary, 'principal_alignment': pa_summary}
    report['summary'] = {k: v for k, v in summary.items() if k != 'output'}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)); print(json.dumps(summary, ensure_ascii=False)); return 0
_geometry_audit.__doc__ = 'PR/谱几何口径、联合塌缩类型学（trace/linear_r2/order/typology）与 manifold capacity 三量的只读审计；PR/rank99 仅为谱形状读数，不单独判健康；manifold 候选只读弱标签 AUC/R²，不称 NC1。'
@command('shared_rank')
def _shared_rank(argv=None):
    import json; from pathlib import Path; import torch; torch.set_num_threads(min(4, torch.get_num_threads())); ap = argparse.ArgumentParser(prog='dev/probe.py shared_rank'); ap.add_argument('--features', default='', help='含两模态 [N,d] 行的 .pt/.npz/dict（同 N 配对）'); ap.add_argument('--image-key', default='', help='第一模态的行特征键'); ap.add_argument('--text-key', default='', help='第二模态的行特征键'); ap.add_argument('--k', type=int, default=8, help='报告前 k 个互相关奇异值'); ap.add_argument('--permutations', type=int, default=200, help='行置换次数；Bonferroni 阈值 alpha/k 要求 P+1 >= k/alpha'); ap.add_argument('--quantile', type=float, default=0.95); ap.add_argument('--alpha', type=float, default=0.05); ap.add_argument('--effect-ratio', type=float, default=2.0, help='效应量判据：s_k/null_quantile_k >= 该值才计入 effect_rank'); ap.add_argument('--splits', type=int, default=8, help='split-half 重复次数；0 表示跳过帧迁移'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--self-test', action='store_true', help='用合成数据验证判据：r=2 共享因子应判 2，独立应判 0'); ap.add_argument('--output', default=''); args = ap.parse_args(argv); from dev.common import cca, geometry
    if args.self_test: gen = torch.Generator().manual_seed(int(args.seed)); n, d, r = (512, 64, 2); s = torch.randn(n, r, generator=gen); a = torch.linalg.qr(torch.randn(d, r, generator=gen)).Q[:, :r]; b = torch.linalg.qr(torch.randn(d, r, generator=gen)).Q[:, :r]; xi_s = s @ a.t() + 0.05 * torch.randn(n, d, generator=gen); xt_s = s @ b.t() + 0.05 * torch.randn(n, d, generator=gen); xi_i = torch.randn(n, d, generator=gen); xt_i = torch.randn(n, d, generator=gen); shared = cca.cross_spectrum_null(xi_s, xt_s, k=8, permutations=200, seed=int(args.seed)); indep = cca.cross_spectrum_null(xi_i, xt_i, k=8, permutations=200, seed=int(args.seed)); n2, d2, r2 = (2000, 768, 2); s2 = torch.randn(n2, r2, generator=gen); a2 = torch.linalg.qr(torch.randn(d2, r2, generator=gen)).Q[:, :r2]; b2 = torch.linalg.qr(torch.randn(d2, r2, generator=gen)).Q[:, :r2]; xw = s2 @ a2.t() + 0.6 * torch.randn(n2, d2, generator=gen); yw = s2 @ b2.t() + 0.6 * torch.randn(n2, d2, generator=gen); weak = cca.cross_spectrum_null(xw, yw, k=8, permutations=200, seed=int(args.seed)); ok = shared['shared_rank'] == r and shared['effect_rank'] == r and (indep['shared_rank'] == 0) and (weak['shared_rank'] == r2); print(json.dumps({'self_test': 'PASS' if ok else 'FAIL', 'expected_shared_rank': r, 'shared_rank_dependent': shared['shared_rank'], 'effect_rank_dependent': shared['effect_rank'], 'shared_rank_independent': indep['shared_rank'], 'weak_2d_shared_rank': weak['shared_rank'], 'weak_2d_effect_rank': weak['effect_rank'], 'weak_2d_ratio': [round(v, 2) for v in weak['ratio'][:3]], 'boundary_note': 'weak_2d_effect_rank<2 是阈值边界，不是检测失败；组间比较必须用同 n 相对差', 'dependent_ratio': [round(v, 2) for v in shared['ratio']], 'dependent_p_values': [round(v, 4) for v in shared['p_values']], 'independent_p_values': [round(v, 4) for v in indep['p_values']], 'bonferroni_threshold': round(shared['bonferroni_threshold'], 5)}, ensure_ascii=False)); return 0 if ok else 1
    if not args.output: raise SystemExit('--output 必填（或用 --self-test）')
    for flag, val in (('--features', args.features), ('--image-key', args.image_key), ('--text-key', args.text_key)):
        if not val: raise SystemExit(f'{flag} 必填（或用 --self-test）')
    from dev.common.ckpt import load_any_blob
    blob = load_any_blob(args.features)
    if not isinstance(blob, dict): raise SystemExit('--features 需要 dict/npz，并用 --image-key/--text-key 指定两模态')
    for key in (args.image_key, args.text_key):
        if key not in blob: raise SystemExit(f'缺少键 {key}；现有键：{list(blob)[:12]}')
    xi = torch.as_tensor(blob[args.image_key]).float(); xt = torch.as_tensor(blob[args.text_key]).float()
    if xi.ndim != 2 or xt.ndim != 2 or xi.shape[0] != xt.shape[0]: raise SystemExit(f'需要同一 N 的 [N,d]：得到 {tuple(xi.shape)} / {tuple(xt.shape)}')
    def modal(x): return {'spectrum': geometry.spectrum_report(x, center=True), 'common_mean_energy': float(x.mean(dim=0).square().sum() / x.square().sum(dim=1).mean().clamp_min(1e-12))}
    report = {'schema': 'shared-rank/v1', 'args': vars(args), 'provenance': {'features': args.features, 'n': int(xi.shape[0]), 'd_image': int(xi.shape[1]), 'd_text': int(xt.shape[1])}, 'image': modal(xi), 'text': modal(xt), 'cross': cca.cross_spectrum_null(xi, xt, k=args.k, permutations=args.permutations, seed=args.seed, quantile=args.quantile, alpha=args.alpha, effect_ratio=args.effect_ratio), 'split_half': cca.split_half_transfer(xi, xt, repeats=args.splits, seed=args.seed) if args.splits > 0 else {'skipped': True}}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)); print(json.dumps({'output': args.output, 'shared_rank': report['cross']['shared_rank'], 'effect_rank': report['cross']['effect_rank'], 'effect_ratio_threshold': report['cross']['effect_ratio_threshold'], 'p_values': [round(v, 4) for v in report['cross']['p_values']], 'bonferroni_threshold': round(report['cross']['bonferroni_threshold'], 5), 'ratio': [round(v, 2) for v in report['cross']['ratio']], 'split_half_ratio': round(report['split_half']['ratio'], 2) if not report['split_half'].get('skipped') else None, 'pr_image': round(report['image']['spectrum'].get('participation_ratio') or 0.0, 2), 'pr_text': round(report['text']['spectrum'].get('participation_ratio') or 0.0, 2), 'common_image': round(report['image']['common_mean_energy'], 3), 'common_text': round(report['text']['common_mean_energy'], 3)}, ensure_ascii=False)); return 0
_shared_rank.__doc__ = '跨模态共享秩：互相关谱 vs 行置换 null + split-half 帧迁移（只读）。\n\n    回答“两模态之间有多少个显著共享方向”，而不是单模态有效维度：单模态 PR\n    可以很高而共享秩仍为 1（pooled 全局匹配方向）。参数只接受两模态行特征文件\n    与键名，不绑定 ckpt / run / 数据集，因此对任意新模态对、token 级或区域级\n    特征都可用。判定量刻意不用 CCA：n 与 d 同量级时 ridge-CCA 的 s₁ 恒为 1.0，\n    会产生“第 2 方向才是真信号”的假象。\n\n    **跨表示比较的硬约束**：``ratio``/``effect_rank`` 依赖协方差结构，**不能**\n    用在不同压缩/白化方式的表示之间（实测：教师 PCA→256 后 top1 从 .616 只降到\n    .611，但 effect_rank 从 4 掉到 0）。跨表示/跨层比较只能看 ``split_half``\n    的 top1 或 MRR；``ratio`` 仅用于同一表示内的剂量、分组与控制变量比较。\n    '
@command('cross_modal_frame')
def _cross_modal_frame(argv=None):
    import json; from pathlib import Path; import torch; torch.set_num_threads(min(4, torch.get_num_threads())); ap = argparse.ArgumentParser(prog='dev/probe.py cross_modal_frame'); ap.add_argument('--fit', required=True, help='拟合用的配对特征文件（.pt/.npz，含两个键）'); ap.add_argument('--eval', required=True, help='留出评估用的配对特征文件'); ap.add_argument('--image-key', default='image_final_mean'); ap.add_argument('--text-key', default='text_final_mean'); ap.add_argument('--concat-image-keys', default='', help='逗号分隔的键列表；给出时用它拼接替代 --image-key（多 tap CCA，§2.2.173）'); ap.add_argument('--concat-text-keys', default='', help='同上，文本侧'); ap.add_argument('--method', choices=('cca', 'ridge'), default='cca'); ap.add_argument('--lam', type=float, default=0.01, help='ridge 的相对正则'); ap.add_argument('--k', type=int, default=64, help='CCA 保留的共享维数'); ap.add_argument('--stability', action='store_true', help='把 fit 劈两半分别拟合再评估'); ap.add_argument('--save-frame', default='', help='把帧保存成 npz（含均值/标准差/变换）'); ap.add_argument('--output', default=''); args = ap.parse_args(argv); _ci = [k.strip() for k in str(args.concat_image_keys or '').split(',') if k.strip()]; _ct = [k.strip() for k in str(args.concat_text_keys or '').split(',') if k.strip()]
    def load(path):
        p = Path(path)
        if p.suffix == '.npz': import numpy as np; b = {k: torch.from_numpy(np.asarray(b[k])) for k in np.load(p).files}
        else: b = torch.load(p, map_location='cpu', weights_only=False)
        if _ci: return (torch.cat([torch.as_tensor(b[k]).float() for k in _ci], dim=1), torch.cat([torch.as_tensor(b[k]).float() for k in _ct], dim=1))
        return (torch.as_tensor(b[args.image_key]).float(), torch.as_tensor(b[args.text_key]).float())
    def fit_frame(zt, zi): mx, sx = (zt.mean(0, keepdim=True), zt.std(0, keepdim=True).clamp_min(1e-06)); my, sy = (zi.mean(0, keepdim=True), zi.std(0, keepdim=True).clamp_min(1e-06)); xt, yi = ((zt - mx) / sx, (zi - my) / sy); cxx = xt.t() @ xt / xt.size(0); cyy = yi.t() @ yi / yi.size(0); cxy = xt.t() @ yi / xt.size(0); ex, vx = torch.linalg.eigh(cxx); ey, vy = torch.linalg.eigh(cyy); wx = vx @ torch.diag((ex.clamp_min(1e-08) + args.lam).rsqrt()) @ vx.t(); wy = vy @ torch.diag((ey.clamp_min(1e-08) + args.lam).rsqrt()) @ vy.t(); u, s, vh = torch.linalg.svd((xt @ wx).t() @ (yi @ wy)); k = min(int(args.k), int(s.numel())); return {'mx': mx, 'sx': sx, 'my': my, 'sy': sy, 'a': wx @ u[:, :k], 'b': wy @ vh[:k].t(), 'sv': s[:k]}
    def fit_ridge(zt, zi): mx, sx = (zt.mean(0, keepdim=True), zt.std(0, keepdim=True).clamp_min(1e-06)); my, sy = (zi.mean(0, keepdim=True), zi.std(0, keepdim=True).clamp_min(1e-06)); xt, yi = ((zt - mx) / sx, (zi - my) / sy); gram = xt.t() @ xt; lam_abs = args.lam * float(torch.diagonal(gram).mean()); w = torch.linalg.solve(gram + lam_abs * torch.eye(xt.size(1)), xt.t() @ yi); return {'mx': mx, 'sx': sx, 'my': my, 'sy': sy, 'w': w}
    def apply_frame(fr, zt, zi):
        xt = (zt - fr['mx']) / fr['sx']; yi = (zi - fr['my']) / fr['sy']
        if 'w' in fr: return (yi, xt @ fr['w'])
        return (yi @ fr['b'], xt @ fr['a'])
    def metrics(zi, zt): from dev.common.retrieval_geometry import cosine_scores, retrieval_metrics; m = retrieval_metrics(cosine_scores(zi, zt), include_ranks=False); return ({s: {'top1': round(float(m[s]['top1']), 4), 'top5': round(float(m[s]['top5']), 4), 'median_rank': round(float(m[s]['median_rank']), 1)} for s in ('i2t', 't2i')}, round(float(m['chance_top1']), 5))
    zi_f, zt_f = load(args.fit); zi_e, zt_e = load(args.eval); raw, chance = metrics(zi_e, zt_e); fr = fit_frame(zt_f, zi_f) if args.method == 'cca' else fit_ridge(zt_f, zi_f); ie, te = apply_frame(fr, zt_e, zi_e); framed, _ = metrics(ie, te); ridge_ref = fit_ridge(zt_f, zi_f); lin_pred = (zt_f - ridge_ref['mx']) / ridge_ref['sx'] @ ridge_ref['w']; lin_tgt = (zi_f - ridge_ref['my']) / ridge_ref['sy']; fit_r2_linear = 1.0 - float(((lin_tgt - lin_pred) ** 2).sum() / ((lin_tgt - lin_tgt.mean(0)) ** 2).sum())
    if args.method == 'cca': pred = (zt_f - fr['mx']) / fr['sx'] @ fr['a']; tgt = (zi_f - fr['my']) / fr['sy'] @ fr['b']; r2 = 1.0 - float(((tgt - pred) ** 2).sum() / ((tgt - tgt.mean(0)) ** 2).sum())
    else: r2 = fit_r2_linear
    out = {'fit': str(args.fit), 'eval': str(args.eval), 'method': args.method, 'n_fit': int(zi_f.size(0)), 'n_eval': int(zi_e.size(0)), 'chance': chance, 'raw': raw, 'framed': framed, 'fit_r2': round(r2, 4), 'fit_r2_linear': round(fit_r2_linear, 4)}
    if args.stability:
        n = zi_f.size(0); halves = {}
        for label, sl in (('half0', slice(0, n // 2)), ('half1', slice(n // 2, n))): f2 = fit_frame(zt_f[sl], zi_f[sl]) if args.method == 'cca' else fit_ridge(zt_f[sl], zi_f[sl]); i2, t2 = apply_frame(f2, zt_e, zi_e); halves[label], _ = metrics(i2, t2)
        out['stability'] = halves
    if args.save_frame: import numpy as np; payload = {k: v.detach().cpu().numpy() for k, v in fr.items()}; payload.update({'method': args.method, 'image_key': args.image_key, 'text_key': args.text_key, 'fit': str(args.fit)}); np.savez(args.save_frame, **payload); out['saved_frame'] = str(args.save_frame)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.output: Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return 0
_cross_modal_frame.__doc__ = '跨模态定帧：fit 行拟合逐侧可逆线性帧，eval 行测检索（只读）。\n\n    为什么需要它：C536（`experiments/2026-12-15_c536-text-nomask-100/`）里 p0h 的\n    raw pooled cosine 检索在 chance（1/1024），但在 fit 行上估计的 CCA 帧把 held-out\n    top1 抬到 24–27%。这说明内容在 Z 里、缺的是跨模态坐标系。本命令把这套标定与\n    held-out 评估变成通用工具：参数只有两个配对特征文件与键名，不绑定 ckpt/run。\n\n    口径：\n    - 逐侧标准化（fit 均值/标准差）后做 CCA（whitening + 旋转）或 ridge（text→image）；\n    - **只用 fit 行估计**，所有检索读数都在 eval 行上算，避免 in-sample 虚高；\n    - `--stability` 额外把 fit 行劈成两半分别拟合，报告帧的半样本稳定性。\n\n    边界：线性二阶方法；需要配对标定数据；不证明语义，也不改变模型内部 Z。\n    '
@command('anchored_frame')
def _anchored_frame(argv=None):
    import json; import torch; from dev.common.retrieval_geometry import cosine_scores, retrieval_metrics; torch.set_num_threads(min(4, torch.get_num_threads())); ap = argparse.ArgumentParser(prog='dev/probe.py anchored_frame'); ap.add_argument('--fit', required=True, help='拟合用的配对特征文件（.pt/.npz）'); ap.add_argument('--eval', required=True, help='留出评估用的配对特征文件'); ap.add_argument('--image-keys', default='image_final_mean', help='逗号分隔；拼接后作为图像侧 Z'); ap.add_argument('--text-keys', default='text_final_mean', help='逗号分隔；拼接后作为文本侧 Z'); ap.add_argument('--image-teacher-key', default='image_pool'); ap.add_argument('--text-teacher-key', default='text_pool'); ap.add_argument('--lam-grid', default='1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1', help='岭正则网格（相对协方差对角均值）；在 fit 内部留出上选'); ap.add_argument('--val-frac', type=float, default=0.25, help='fit 行里用于选 λ 的比例（尾部切出）'); ap.add_argument('--save-map', default='', help='把两侧映射保存成 npz'); ap.add_argument('--output', default=''); args = ap.parse_args(argv); ik = [k.strip() for k in str(args.image_keys).split(',') if k.strip()]; tk = [k.strip() for k in str(args.text_keys).split(',') if k.strip()]
    def load(path):
        p = Path(path)
        if p.suffix == '.npz': import numpy as np; b = {k: torch.from_numpy(np.asarray(np.load(p)[k])) for k in np.load(p).files}
        else: b = torch.load(p, map_location='cpu', weights_only=False)
        zi = torch.cat([torch.as_tensor(b[k]).float() for k in ik], dim=1); zt = torch.cat([torch.as_tensor(b[k]).float() for k in tk], dim=1); return (zi, zt, torch.as_tensor(b[args.image_teacher_key]).float(), torch.as_tensor(b[args.text_teacher_key]).float())
    def std(fit, other): m, s = (fit.mean(0, keepdim=True), fit.std(0, keepdim=True).clamp_min(1e-06)); return ((fit - m) / s, (other - m) / s, m, s)
    def ridge(x, y, lam): g = x.t() @ x; eye = torch.eye(g.size(0), dtype=g.dtype); return torch.linalg.solve(g + lam * float(torch.diagonal(g).mean()) * eye, x.t() @ y)
    def top1(ui, ut): m = retrieval_metrics(cosine_scores(ui, ut), include_ranks=False); return (round(float(m['i2t']['top1']), 4), round(float(m['t2i']['top1']), 4))
    grid = [float(x) for x in str(args.lam_grid).split(',') if x.strip()]; zi_f, zt_f, ti_f, tt_f = load(args.fit); zi_e, zt_e, ti_e, tt_e = load(args.eval); n = zi_f.size(0); n_val = max(1, int(round(n * float(args.val_frac)))); n_tr = n - n_val
    def pick(xs_f, tgt_f, tgt_val, which):
        best = (-1.0, grid[0]); xt, xv, _, _ = std(xs_f[:n_tr], xs_f[n_tr:])
        for lam in grid:
            w = ridge(xt, tgt_f[:n_tr], lam); v = top1(xv @ w, tgt_val)[which]
            if v > best[0]: best = (v, lam)
        return (best[1], best[0])
    lam_i, val_i = pick(zi_f, ti_f, tt_f[n_tr:], 0); lam_t, val_t = pick(zt_f, tt_f, ti_f[n_tr:], 1); xi_f, xi_e, mxi, sxi = std(zi_f, zi_e); xt_f, xt_e, mxt, sxt = std(zt_f, zt_e); w_i = ridge(xi_f, ti_f, lam_i); w_t = ridge(xt_f, tt_f, lam_t); i2t = top1(xi_e @ w_i, tt_e); t2i = top1(ti_e, xt_e @ w_t); raw = top1(zi_e, zt_e); teacher_raw = top1(ti_e, tt_e); out = {'fit': str(args.fit), 'eval': str(args.eval), 'image_keys': ik, 'text_keys': tk, 'n_fit': int(n), 'n_eval': int(zi_e.size(0)), 'n_val': int(n_val), 'lam_image': lam_i, 'lam_text': lam_t, 'val_i2T': round(float(val_i), 4), 'val_t2I': round(float(val_t), 4), 'anchored': {'i2T': i2t[0], 't2I': t2i[1], 'i2T_full': i2t, 't2I_full': t2i}, 'raw': {'i2t': raw[0], 't2i': raw[1]}, 'teacher_raw': {'i2t': teacher_raw[0], 't2i': teacher_raw[1]}, 'chance': round(1.0 / zi_e.size(0), 6)}; print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.save_map: import numpy as np; np.savez(args.save_map, image_mean=mxi.numpy(), image_std=sxi.numpy(), image_map=w_i.numpy(), text_mean=mxt.numpy(), text_std=sxt.numpy(), text_map=w_t.numpy(), lam_image=lam_i, lam_text=lam_t, image_keys=ik, text_keys=tk); out['saved_map'] = str(args.save_map)
    if args.output: Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return 0
_anchored_frame.__doc__ = '锚定帧：一侧 Z 线性映到**同模态**教师空间，再查另一模态教师库（只读）。\n\n    为什么需要它：C565（`experiments/2026-12-16_c565-frame-lambda-anchor`）实测，\n    把 Z 直接映到**另一模态**的教师空间只有 .40–.54，而"映到**同模态**教师 pool、\n    再借教师自己的图文几何"到 .60/.75（1024 选 1）。机制是同模态映射的线性可达性\n    接近 1（→教师 image pool 的身份读出 .999），跨模态那一步是教师自己的强项。\n    本命令把这套标定做成通用工具：参数只有特征文件、键名、λ 网格，不绑定 ckpt/run。\n\n    口径：\n    - 逐维标准化（fit 均值/方差）后做岭回归 `Z -> 同模态教师 pool`；\n    - λ 只在 fit 的 3/4–1/4 内部留出上选（**eval 行不参与选参**），再用全部 fit 行重拟合；\n    - 读数：`i2T` = 映后的图像行 vs 真教师文本行，`t2I` = 真教师图像行 vs 映后的文本行；\n      `raw` 与教师 raw 一并报出，便于说明"仪器/映射"的贡献；\n    - `--save-map` 保存两侧的均值/标准差/线性映射与 λ，供部署复用。\n\n    边界：线性二阶方法；需要配对标定行；部署期需要另一模态的教师特征可离线预计算\n    （教师视觉塔不参与推理）；不证明语义正确性，也不证明 reader/decoder 能消费该映射。\n    '
@command('teacher_frame')
def _teacher_frame(argv=None):
    import json; from pathlib import Path; import torch; from dev.common.frame_calibration import apply_teacher_anchor, fit_teacher_anchor; from dev.common.retrieval_geometry import cosine_scores, csls_scores, retrieval_metrics; torch.set_num_threads(min(4, torch.get_num_threads())); ap = argparse.ArgumentParser(prog='dev/probe.py teacher_frame'); ap.add_argument('--features', default='', help='单一特征文件（内部切 fit/eval）'); ap.add_argument('--fit', default='', help='拟合用特征文件（与 --eval 同时给）'); ap.add_argument('--eval', default='', help='留出评估用特征文件'); ap.add_argument('--image-key', default='image_final_mean'); ap.add_argument('--text-key', default='text_final_mean'); ap.add_argument('--image-teacher-key', default='image_pool'); ap.add_argument('--text-teacher-key', default='text_pool'); ap.add_argument('--fit-rows', type=int, default=1024); ap.add_argument('--eval-rows', type=int, default=1024); ap.add_argument('--splits', type=int, default=1); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--lam', type=float, default=0.01); ap.add_argument('--lam-select', default='', help='逗号分隔的 λ 候选；非空时先从 fit 行切出一部分做内层验证选 λ，再用全部 fit 行按选中值重拟合（无需 eval 标签）'); ap.add_argument('--lam-select-frac', type=float, default=0.25, help='内层验证占 fit 行的比例（默认 1/4）'); ap.add_argument('--center-by', choices=('fit', 'gallery'), default='fit', help='教师侧中心化用 fit 行均值（严格，默认）还是 gallery 自身均值（可离线预计算，数值略高）'); ap.add_argument('--concat-image-keys', default='', help='逗号分隔的多个图像侧键，按维拼接后当作 image-key（测跨层互补信息，如 frontend+precore+final）'); ap.add_argument('--concat-text-keys', default='', help='同上，用于文本侧'); ap.add_argument('--rect-query-rows', type=int, default=0, help='>0 时启用矩形检索：eval 文件的前 N 行作 query、整个 eval 文件作库（用于大库 G_l 门；0=方阵）'); ap.add_argument('--csls-ks', default='5,10,30'); ap.add_argument('--self-test', action='store_true', help='用合成数据自检：图像侧教师由学生 Z 生成 ⇒ 单侧应高、双侧应 chance'); ap.add_argument('--save-frame', default='', help='把两侧帧（mz/sz/w/lam + 键名）存成 npz，供部署侧直接加载'); ap.add_argument('--output', default=''); args = ap.parse_args(argv); ks = [int(x) for x in args.csls_ks.split(',') if x.strip()]; keys = (args.image_key, args.text_key, args.image_teacher_key, args.text_teacher_key); ks_img = [x.strip() for x in args.concat_image_keys.split(',') if x.strip()]; ks_txt = [x.strip() for x in args.concat_text_keys.split(',') if x.strip()]; lams_sel = [float(x) for x in args.lam_select.split(',') if x.strip()]; need = list(dict.fromkeys(list(keys) + ks_img + ks_txt)); synth = None
    if args.self_test: g = torch.Generator().manual_seed(0); n, d, m = (1024, 32, 64); perm = torch.randperm(n, generator=g); fi, ei = (perm[:512], perm[512:]); zi = torch.randn(n, d, generator=g); zt = torch.randn(n, d, generator=g); common = zi @ torch.randn(d, m, generator=g); ti = common + 0.05 * torch.randn(n, m, generator=g); tt = common + 0.05 * torch.randn(n, m, generator=g); synth = (fi, ei, {'zi': zi, 'zt': zt, 'ti': ti, 'tt': tt}); args.splits = 1; args.lam = 1e-06
    def load(path):
        b = torch.load(Path(path), map_location='cpu', weights_only=False); missing = [k for k in need if k not in b]
        if missing: raise SystemExit(f'{path} 缺少键 {missing}')
        d = {k: b[k].float() for k in need}
        if ks_img: d[args.image_key] = torch.cat([d[k] for k in ks_img], dim=1)
        if ks_txt: d[args.text_key] = torch.cat([d[k] for k in ks_txt], dim=1)
        return d
    def top1(zi, zt): m = retrieval_metrics(cosine_scores(zi, zt), include_ranks=False); return (round(float(m['i2t']['top1']), 4), round(float(m['t2i']['top1']), 4), round(float(m['chance_top1']), 5))
    def top1_csls(zi, zt, k): s = cosine_scores(zi, zt); corr, _ = csls_scores(s, k); m = retrieval_metrics(corr, include_ranks=False); return (round(float(m['i2t']['top1']), 4), max(float(m['i2t']['top1']), float(m['t2i']['top1'])))
    def top1_at(sim, pos): idx = torch.arange(sim.size(0)); hit = sim[idx, pos] >= sim.max(dim=1).values; return round(float(hit.float().mean()), 4)
    rows = []; saved_idx = None
    for sp in range(max(1, args.splits)):
        if synth is not None: fi, ei, d = synth; f = {keys[0]: d['zi'][fi], keys[1]: d['zt'][fi], keys[2]: d['ti'][fi], keys[3]: d['tt'][fi]}; e = {keys[0]: d['zi'][ei], keys[1]: d['zt'][ei], keys[2]: d['ti'][ei], keys[3]: d['tt'][ei]}
        elif args.fit and args.eval: f, e = (load(args.fit), load(args.eval))
        else:
            if not args.features: raise SystemExit('需要 --features，或同时给 --fit/--eval')
            d = load(args.features); n = int(d[args.image_key].size(0)); need_rows = args.fit_rows + args.eval_rows
            if n < need_rows: raise SystemExit(f'行数不足：{n} < {need_rows}')
            g = torch.Generator().manual_seed(args.seed + sp); perm = torch.randperm(n, generator=g); fi = perm[:args.fit_rows]; ei = perm[args.fit_rows:args.fit_rows + args.eval_rows]
            if sp == 0: saved_idx = (fi.clone(), ei.clone())
            f = {k: d[k][fi] for k in keys}; e = {k: d[k][ei] for k in keys}
        lam_i = args.lam; inner_log = None
        if lams_sel and int(f[args.image_key].size(0)) >= 8:
            nf = int(f[args.image_key].size(0)); cut = max(1, int(round(nf * (1.0 - args.lam_select_frac)))); sub, vsub = (slice(0, cut), slice(cut, nf)); inner_log = {}
            for lam in lams_sel: fin = fit_teacher_anchor(f[args.image_key][sub], f[args.image_teacher_key][sub], lam=lam); pin = apply_teacher_anchor(fin, f[args.image_key][vsub]); lib_in = f[args.text_teacher_key][vsub] - f[args.text_teacher_key][sub].mean(0, keepdim=True); inner_log[str(lam)] = top1_csls(pin, lib_in, ks[0])[0]
            lam_i = max(lams_sel, key=lambda l: (inner_log[str(l)], -l))
        fr_i = fit_teacher_anchor(f[args.image_key], f[args.image_teacher_key], lam=lam_i); fr_t = fit_teacher_anchor(f[args.text_key], f[args.text_teacher_key], lam=lam_i); p_i = apply_teacher_anchor(fr_i, e[args.image_key]); p_t = apply_teacher_anchor(fr_t, e[args.text_key]); base_i = f[args.image_teacher_key].mean(0, keepdim=True) if args.center_by == 'fit' else e[args.image_teacher_key].mean(0, keepdim=True); base_t = f[args.text_teacher_key].mean(0, keepdim=True) if args.center_by == 'fit' else e[args.text_teacher_key].mean(0, keepdim=True); t_i = e[args.image_teacher_key] - base_i; t_t = e[args.text_teacher_key] - base_t; bil, bil_rev, chance = top1(p_i, p_t); raw_bil = round(top1(e[args.image_key], e[args.text_key])[0], 4) if e[args.image_key].size(1) == e[args.text_key].size(1) else None; raw_i2t, raw_t2i, _ = top1(e[args.image_key], e[args.text_key]) if raw_bil is not None else (None, None, None); s_img, s_img_rev, _ = top1(p_i, t_t); s_txt, _, _ = top1(p_t, t_i); ceil_i2t, ceil_t2i, _ = top1(t_i, t_t); single_i_csls = {f'k{k}': top1_csls(p_i, t_t, k)[0] for k in ks}; ceil_i_csls = {f'k{k}': top1_csls(t_i, t_t, k)[0] for k in ks}
        if args.rect_query_rows > 0:
            q = min(int(args.rect_query_rows), int(p_i.size(0))); pos = torch.arange(q); s_img = top1_at(cosine_scores(p_i[:q], t_t), pos); ceil_i2t = top1_at(cosine_scores(t_i[:q], t_t), pos); single_i_csls = {}; ceil_i_csls = {}
            for k in ks: corr, _ = csls_scores(cosine_scores(p_i[:q], t_t), k); single_i_csls[f'k{k}'] = top1_at(corr, pos); corr_t, _ = csls_scores(cosine_scores(t_i[:q], t_t), k); ceil_i_csls[f'k{k}'] = top1_at(corr_t, pos)
        row = {'chance': chance, 'bilateral_i2t': bil, 'bilateral_t2i': bil_rev, 'bilateral_best': max(bil, bil_rev), 'bilateral_csls_i2t': {f'k{k}': top1_csls(p_i, p_t, k)[0] for k in ks}, 'raw_i2t': raw_i2t, 'raw_t2i': raw_t2i, 'single_image_to_teacher_text': s_img, 'single_text_to_teacher_image': s_txt, 'single_image_csls': single_i_csls, 'single_text_csls': {f'k{k}': top1_csls(p_t, t_i, k)[0] for k in ks}, 'teacher_ceiling': ceil_i2t, 'teacher_ceiling_best': max(ceil_i2t, ceil_t2i), 'teacher_ceiling_csls': ceil_i_csls, 'gallery_rows': int(t_t.size(0)), 'query_rows': int(p_i.size(0)) if args.rect_query_rows == 0 else int(min(args.rect_query_rows, p_i.size(0))), 'lam_used': float(lam_i), 'lam_inner': inner_log}; rows.append(row)
    if args.save_frame:
        import numpy as np; payload = {}
        for tag, fr in (('image', fr_i), ('text', fr_t)):
            for k in ('mz', 'sz', 'w'): payload[f'{tag}_{k}'] = fr[k].detach().cpu().numpy()
            payload[f'{tag}_lam'] = np.array(fr['lam']); payload[f'{tag}_n_fit'] = np.array(fr['n_fit'])
        payload['meta'] = np.array(json.dumps({'image_key': args.image_key, 'text_key': args.text_key, 'image_teacher_key': args.image_teacher_key, 'text_teacher_key': args.text_teacher_key, 'center_by': args.center_by, 'lam': args.lam, 'fit_rows': args.fit_rows, 'seed': args.seed, 'splits': args.splits, 'source': args.features or args.fit}, ensure_ascii=False))
        if saved_idx is not None: payload['fit_index'] = saved_idx[0].numpy().astype(np.int32); payload['eval_index'] = saved_idx[1].numpy().astype(np.int32)
        np.savez(args.save_frame, **payload)
    def agg(key):
        vals = []
        for r in rows: v = r[key]; vals.append(v if isinstance(v, (int, float)) else None)
        vals = [v for v in vals if v is not None]; return round(sum(vals) / len(vals), 4) if vals else None
    def agg_nested(key):
        out = {}
        for k in rows[0][key]: out[k] = round(sum((r[key][k] for r in rows)) / len(rows), 4)
        return out
    out = {'schema': 'teacher-frame-probe/v1', 'config': {k: v for k, v in vars(args).items()}, 'n_splits': len(rows), 'chance': rows[0]['chance'], 'query_rows': rows[0].get('query_rows'), 'gallery_rows': rows[0].get('gallery_rows'), 'lam_used': agg('lam_used'), 'lam_selected_per_split': [r['lam_used'] for r in rows], 'lam_inner': rows[0].get('lam_inner'), 'raw_i2t': agg('raw_i2t'), 'raw_t2i': agg('raw_t2i'), 'bilateral_i2t': agg('bilateral_i2t'), 'bilateral_t2i': agg('bilateral_t2i'), 'bilateral_best': agg('bilateral_best'), 'bilateral_csls_i2t': agg_nested('bilateral_csls_i2t'), 'single_image_to_teacher_text': agg('single_image_to_teacher_text'), 'single_text_to_teacher_image': agg('single_text_to_teacher_image'), 'single_image_csls': agg_nested('single_image_csls'), 'single_text_csls': agg_nested('single_text_csls'), 'teacher_ceiling': agg('teacher_ceiling'), 'teacher_ceiling_best': agg('teacher_ceiling_best'), 'teacher_ceiling_csls': agg_nested('teacher_ceiling_csls')}
    if out['teacher_ceiling']: out['share_of_ceiling_single_image'] = round(out['single_image_to_teacher_text'] / out['teacher_ceiling'], 4)
    out['share_of_ceiling_csls'] = {f'k{k}': round(out['single_image_csls'][f'k{k}'] / out['teacher_ceiling_csls'][f'k{k}'], 4) for k in ks if out['teacher_ceiling_csls'].get(f'k{k}')}; txt = json.dumps(out, ensure_ascii=False, indent=2); print(txt)
    if args.self_test: s_img = out['single_image_to_teacher_text']; bil = out['bilateral_i2t']; ok = s_img is not None and bil is not None and (s_img > 5 * out['chance']) and (s_img > 0.3) and (bil < 0.1); print(f"self_test={('PASS' if ok else 'FAIL')} single={s_img} bilateral={bil} chance={out['chance']}"); return 0 if ok else 1
    if args.output: Path(args.output).write_text(txt + '\n', encoding='utf-8')
    return 0
_teacher_frame.__doc__ = '教师锚定帧的 post-hoc 标定与单侧可部署读数（只读）。\n\n    为什么需要它：§6y（`experiments/2026-12-15_three-view-frame-audit`）把这条线收敛到\n    “帧 + CSLS、主读数用**单侧**”——图像 Z 经一个 ridge 映射投到**冻结教师 pooler 空间**，\n    再去查**离线教师文本库**（文本库可离线预计算，图像不可）。该读数在 5 个 ckpt 上稳定在\n    .58–.61，frontend 层 + CSLS 到 .81（p0h 教师上限的 98%）。本命令把这条部署链路做成\n    通用工具：参数只有特征文件、四个键名、标定行预算、λ 与 CSLS 的 k，不绑定 ckpt/run/维度。\n\n    口径：\n    - 帧只用 fit 行估计（`--features` 单文件时内部切分，eval 行不参与）；\n    - 单侧读数 = 学生一侧帧 vs **真教师另一侧**（离线库）；双侧 = 两侧帧互查；\n    - 教师上限 = 真教师两侧互查，用来报“占上限比例”；\n    - CSLS 复用 `dev/common/retrieval_geometry.csls_scores`（transductive、无标签）。\n\n    边界：线性二阶方法，需要配对标定行；单侧读数要求另一模态的教师特征可离线预计算；\n    不证明语义，不改模型内部 Z，不证明 reader/decoder 可消费（它们只收 d 维 Z）。\n    '
def _mean_numeric(rows):
    if not rows: return {}
    out = {}; keys = rows[0].keys()
    for k in keys:
        vals = [r.get(k) for r in rows]
        if all((isinstance(v, (int, float)) and v is not None for v in vals)): out[k] = float(sum(vals) / len(vals))
        elif all((isinstance(v, dict) for v in vals)): out[k] = _mean_numeric(vals)
        elif all((isinstance(v, list) and v and isinstance(v[0], dict) for v in vals)): m = min((len(v) for v in vals)); out[k] = [_mean_numeric([v[i] for v in vals]) for i in range(m)]
        elif all((isinstance(v, list) and v and isinstance(v[0], (int, float)) for v in vals)): out[k] = float(sum((sum(v) for v in vals)) / sum((len(v) for v in vals)))
        else: out[k] = vals[0]
    return out
@command('reader_rank')
def _reader_rank(argv=None):
    import json; import math; import os; from pathlib import Path; import torch; import torch.nn.functional as F; ap = argparse.ArgumentParser(prog='dev/probe.py reader_rank'); ap.add_argument('--ckpt', required=True); ap.add_argument('--eval-pt', required=True); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--start', type=int, default=0); ap.add_argument('--probes', type=int, default=16); ap.add_argument('--topk', type=int, default=8); ap.add_argument('--pad-id', type=int, default=None); ap.add_argument('--mask-id', type=int, default=None); ap.add_argument('--attn-topk', type=int, default=None, help='覆盖 cross_txt_attn_topk（0=旧 softmax；>0=top-k 支撑）'); ap.add_argument('--device', default='cpu'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--allow-download', action='store_true', help='允许 HF 在线解析；默认离线，避免诊断卡在 Hub 重试'); ap.add_argument('--output', required=True); args = ap.parse_args(argv)
    if not args.allow_download: os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from dev.common import geometry; from dev.common.eval_set import load_fixed_eval; from model import MultimodalJEPA; from model.config import config_from_checkpoint; torch.set_num_threads(min(8, torch.get_num_threads()))
    try: blob = torch.load(args.ckpt, map_location='cpu', weights_only=False, mmap=True)
    except (RuntimeError, TypeError): blob = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    blob.pop('optimizer', None); blob.pop('flow_optimizer', None); cfg = config_from_checkpoint(blob['cfg'])
    if args.attn_topk is not None:
        if str(getattr(cfg, 'cross_txt_reader', 'attention')) != 'attention': raise SystemExit('--attn-topk 只支持 cross_txt_reader=attention')
        if int(args.attn_topk) < 0: raise SystemExit('--attn-topk 必须 >=0')
        cfg.cross_txt_attn_topk = int(args.attn_topk)
    model = MultimodalJEPA(cfg, int(blob['vocab_size'])); model.load_state_dict_for_restore(blob['model'], strict=False); model.restore_missing_targets_from_online(blob['model']); blob.pop('model', None); model.to(torch.device(args.device)).eval()
    for p in model.parameters(): p.requires_grad_(False)
    images, text_ids, captions, _meta = load_fixed_eval(args.eval_pt); pad = args.pad_id
    if pad is None: pad = int(torch.mode(text_ids[:, -1]).values.item())
    mask = args.mask_id
    if mask is None: mask = int((blob.get('tokenizer_meta') or {}).get('mask_id', 4))
    reader = model.txt_from_img; has_attn = hasattr(reader, 'qkv'); dim = int(cfg.dim); heads = int(getattr(reader, 'heads', getattr(cfg, 'heads', 1))); head_dim = dim // max(heads, 1); g = torch.Generator().manual_seed(int(args.seed)); rows = []; pooled_src, pooled_z, pooled_h = ([], [], [])
    for r in range(args.start, min(args.start + args.samples, images.size(0))):
        img = images[r].float().div(255.0).unsqueeze(0); ids = text_ids[r].long().unsqueeze(0); ce = ids != pad; qids = ids.clone(); qids[ce] = mask
        with torch.no_grad(): src, valid = model.image_online(img); V, _ = model.text_online(qids, pad_id=pad); z0 = model.txt_from_img(V, src, q_valid=ce, source_valid=valid); h0 = model.text_decoder(z0, valid=ce, return_logits=False)
        sv = src[0][valid[0]]; zv = z0[0][ce[0]]; hv = h0[0][ce[0]]; n_src, n_q = (int(sv.size(0)), int(zv.size(0))); src_spec = geometry.spectrum_report(sv, center=True); z_spec = geometry.spectrum_report(zv, center=True); h_spec = geometry.spectrum_report(hv, center=True)
        with torch.no_grad(): q_in = V if getattr(reader, 'q_adapter', None) is None else reader.q_adapter(V); msg = reader._attend(q_in, src, valid)
        msg_norm = float(msg[0][ce[0]].norm(dim=-1).mean()); q_norm = float(q_in[0][ce[0]].norm(dim=-1).mean()); out_norm = float(z0[0][ce[0]].norm(dim=-1).mean()); row = {'row': r, 'caption': captions[r] if r < len(captions) else '', 'n_source': n_src, 'n_query': n_q, 'message_norm': msg_norm, 'query_norm': q_norm, 'reader_out_norm': out_norm, 'message_over_query': msg_norm / max(q_norm, 1e-12), 'reader_out_over_query': out_norm / max(q_norm, 1e-12), 'source': src_spec, 'reader_out': z_spec, 'decoder_out': h_spec, 'source_normalized': geometry.spectrum_report(F.normalize(sv, dim=-1, eps=1e-12), center=True), 'reader_normalized': geometry.spectrum_report(F.normalize(zv, dim=-1, eps=1e-12), center=True), 'decoder_normalized': geometry.spectrum_report(F.normalize(hv, dim=-1, eps=1e-12), center=True), 'reader_rank_over_query': z_spec.get('rank99') / max(n_q - 1, 1) if z_spec.get('valid') else None, 'reader_pr_over_source_pr': z_spec.get('participation_ratio', 0.0) / max(src_spec.get('participation_ratio', 0.0), 1e-12) if z_spec.get('valid') and src_spec.get('valid') else None}; src_req = src.detach().clone().requires_grad_(True); z = model.txt_from_img(V, src_req, q_valid=ce, source_valid=valid); k_probe = max(1, min(int(args.probes), n_q)); per_probe, flats, flat_grads = ([], [], [])
        for k in range(k_probe): v = torch.randn(z.shape, generator=g, dtype=z.dtype); v = v * ce.unsqueeze(-1).to(v.dtype); grad = torch.autograd.grad((z * v).sum(), src_req, retain_graph=k + 1 < k_probe)[0]; gv = grad[0][valid[0]]; gs = geometry.spectrum_report(gv, center=False); gc = geometry.spectrum_report(gv, center=True); gn = F.normalize(gv, dim=-1, eps=1e-12); cos = gn @ gn.t(); off = cos[~torch.eye(cos.size(0), dtype=torch.bool)]; per_probe.append({'pr_over_d': gs.get('pr_over_d'), 'rank99': gs.get('rank99'), 'centered_rank99': gc.get('rank99'), 'row_cos_abs_mean': float(off.abs().mean()) if off.numel() else None}); flat_grads.append(gv.reshape(-1))
        stacked = torch.stack(flat_grads); grad_spec = geometry.spectrum_report(stacked, center=False); row['grad'] = {'probes': k_probe, 'per_probe': per_probe, 'stacked': grad_spec, 'stacked_rank_over_probes': grad_spec.get('rank99') / max(k_probe, 1) if grad_spec.get('valid') else None, 'stacked_pr_over_d': grad_spec.get('pr_over_d')}
        if has_attn:
            with torch.no_grad():
                d = dim; qkv = reader.qkv; qp = F.linear(V, qkv.weight[:d], qkv.bias[:d]); kp = F.linear(src, qkv.weight[d:2 * d], qkv.bias[d:2 * d]); qh = qp.view(1, V.size(1), heads, head_dim).transpose(1, 2); kh = kp.view(1, n_src, heads, head_dim).transpose(1, 2); _topk = int(getattr(cfg, 'cross_txt_attn_topk', 0) or 0); scores = qh @ kh.transpose(-2, -1) / math.sqrt(max(head_dim, 1)); key_ok = valid.view(1, 1, 1, n_src); scores = scores.masked_fill(~key_ok, float('-inf'))
                if _topk > 0: sel = min(_topk, n_src); top = scores.topk(sel, dim=-1).indices; keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True); scores = scores.masked_fill(~(keep & key_ok), float('-inf'))
                probs = torch.softmax(scores, dim=-1)[0][:, ce[0]]; ent = -(probs.clamp_min(1e-12).log() * probs).sum(-1); maxw = probs.max(-1).values; kk = max(1, min(int(args.topk), n_src)); topm = probs.topk(kk, dim=-1).values.sum(-1)
            n_valid = float(valid.sum().item()); row['attention'] = {'entropy_mean': float(ent.mean()), 'entropy_over_log_s': float(ent.mean() / math.log(max(n_valid, 2.0))), 'effective_support_mean': float(ent.exp().mean()), 'effective_support_over_s': float(ent.exp().mean() / max(n_valid, 1.0)), 'max_weight_mean': float(maxw.mean()), 'topk_mass_mean': float(topm.mean()), 'topk': kk}
        rows.append(row); pooled_src.append(sv.mean(dim=0)); pooled_z.append(zv.mean(dim=0)); pooled_h.append(hv.mean(dim=0))
    S = torch.stack(pooled_src); Z = torch.stack(pooled_z); H = torch.stack(pooled_h); report = {'schema': 'reader-rank/v1', 'args': vars(args), 'provenance': {'ckpt': args.ckpt, 'step': blob.get('step'), 'dim': dim, 'depth': int(cfg.depth), 'heads': heads, 'reader': type(reader).__name__, 'attn_topk': int(getattr(cfg, 'cross_txt_attn_topk', 0) or 0), 'n': len(rows), 'pad_id': pad, 'mask_id': mask}, 'aggregate': _mean_numeric(rows), 'relations': {'source_to_reader_rsa': geometry.rsa(S, Z, center=True), 'source_to_decoder_rsa': geometry.rsa(S, H, center=True), 'source_to_reader_retrieval': geometry.retrieval_top1(S, Z, center=True), 'source_to_decoder_retrieval': geometry.retrieval_top1(S, H, center=True)}, 'per_sample': rows}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)); agg = report['aggregate']; print(json.dumps({'output': args.output, 'n': len(rows), 'source_pr_d': agg.get('source', {}).get('pr_over_d'), 'reader_pr_d': agg.get('reader_out', {}).get('pr_over_d'), 'reader_rank99': agg.get('reader_out', {}).get('rank99'), 'n_query': agg.get('n_query'), 'reader_rank_over_query': agg.get('reader_rank_over_query'), 'grad_stacked_rank_over_probes': agg.get('grad', {}).get('stacked_rank_over_probes'), 'attention_entropy_over_log_s': agg.get('attention', {}).get('entropy_over_log_s'), 'attention_max_weight': agg.get('attention', {}).get('max_weight_mean'), 'source_to_reader_rsa': report['relations']['source_to_reader_rsa'].get('pearson'), 'source_to_reader_top1': report['relations']['source_to_reader_retrieval'].get('without_self', {}).get('top1')}, ensure_ascii=False)); return 0
_reader_rank.__doc__ = '验证 target-query reader 的有效秩/带宽：输出秩、梯度秩、注意力弥散、RSA。'
@command('crop_locality')
def _crop_locality(argv=None):
    import json; import math; import os; import torch; ap = argparse.ArgumentParser(prog='dev/probe.py crop_locality'); ap.add_argument('--ckpt', required=True); ap.add_argument('--eval-pt', required=True); ap.add_argument('--samples', type=int, default=8); ap.add_argument('--start', type=int, default=0); ap.add_argument('--crop-frac', type=float, default=0.75, help='子网格边长占比；网格对齐且不 resize（§2.2.126 E7）'); ap.add_argument('--n-crops', type=int, default=5, help='每图采样数，顺序为四角 + 中心'); ap.add_argument('--edge-band', type=int, default=1, help='边界带宽度（token 数）；内部带取 dist > edge-band'); ap.add_argument('--by-layer', action='store_true', help='同时输出 patch/frontend/head/core 每个观察点的分层泄漏（§2.2.126 逐层定位）'); ap.add_argument('--image-frontend', default=None, help='覆盖 cfg.image_frontend 做结构对照（如 patch ↔ siglip2）；shape 不匹配的键被丢弃，其余权重照常加载'); ap.add_argument('--seed', type=int, default=0, help='随机初始化种子；仅 --image-frontend 覆盖时生效，保证随机前端对照可复现'); ap.add_argument('--mask-side', choices=['all', 'center', 'prefix', 'suffix'], default='all', help='方向诊断：center=crop 外全掩但只用中心 crop；prefix 只掩行优先扫描的前序（上方条带）、suffix 只掩后继（下方条带）'); ap.add_argument('--device', default='cpu'); ap.add_argument('--allow-download', action='store_true', help='允许 HF 在线解析；默认离线，避免诊断卡在 Hub 重试'); ap.add_argument('--output', required=True); args = ap.parse_args(argv)
    if not args.allow_download: os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    if not 0.5 <= float(args.crop_frac) <= 1.0: raise SystemExit('--crop-frac 必须落在 [0.5, 1.0]（§2.2.126 E9 的面积下界）')
    from dev.common import geometry; from dev.common.ckpt import build_model, load_blob; from dev.common.eval_set import load_fixed_eval; torch.set_num_threads(min(8, torch.get_num_threads())); blob = load_blob(args.ckpt); blob.pop('optimizer', None); blob.pop('flow_optimizer', None); dropped = 0
    if args.image_frontend:
        from model import MultimodalJEPA; from model.config import config_from_checkpoint as _cfg_from_ckpt; cfg = _cfg_from_ckpt(blob['cfg']); cfg.image_frontend = str(args.image_frontend); torch.manual_seed(int(args.seed))
        for _f in ('native_pool_distill_weight', 'native_pool_residual_weight', 'native_token_distill_weight', 'teacher_token_anchor_weight', 'teacher_global_pred_anti_weight', 'teacher_global_pred_weight'):
            if hasattr(cfg, _f): setattr(cfg, _f, 0.0)
        for _f in ('native_pool_text_last_nomask', 'teacher_global_token'):
            if hasattr(cfg, _f): setattr(cfg, _f, False)
        model = MultimodalJEPA(cfg, int(blob['vocab_size'])); _sd = model.state_dict(); _keep = {k: v for k, v in blob['model'].items() if k in _sd and tuple(_sd[k].shape) == tuple(v.shape)}; dropped = len(blob['model']) - len(_keep); model.load_state_dict(_keep, strict=False); model.restore_missing_targets_from_online(_keep); model.to(torch.device(args.device)).eval()
        for _p in model.parameters(): _p.requires_grad_(False)
    else: cfg, _tok, model = build_model(blob, torch.device(args.device))
    images, _ids, _caps, _meta = load_fixed_eval(args.eval_pt); enc = model.image_online; frontend = str(getattr(cfg, 'image_frontend', 'patch')); mask_semantics = 'zero_fill' if frontend == 'siglip2' else 'mask_token'; dev = torch.device(args.device); n_img = int(images.size(0)); per_sample, per_crop = ([], []); dist_err, dist_energy, dist_n = ({}, {}, {}); edge_err = edge_energy = int_err = int_energy = 0.0; captured: dict[str, torch.Tensor] = {}; layer_order: list[str] = []; hooks = []; layer_stat: dict[str, dict[str, float]] = {}
    def _tap(name):
        def _hook(_module, _inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            if isinstance(t, torch.Tensor): captured[name] = t.detach()
        return _hook
    if args.by_layer:
        def _pre_hook(_module, inputs): captured['pre'] = inputs[0].detach()
        layer_order.append('pre'); hooks.append(enc.frontend.register_forward_pre_hook(_pre_hook))
        for _k, _blk in enumerate(enc.frontend.blocks): layer_order.append(f'f{_k}'); hooks.append(_blk.register_forward_hook(_tap(f'f{_k}')))
        if hasattr(enc.frontend, 'norm'): layer_order.append('fnorm'); hooks.append(enc.frontend.norm.register_forward_hook(_tap('fnorm')))
        layer_order.append('head'); hooks.append(enc.head.register_forward_hook(_tap('head')))
        for _k, _blk in enumerate(enc.core.blocks): layer_order.append(f'c{_k}'); hooks.append(_blk.register_forward_hook(_tap(f'c{_k}')))
        if hasattr(enc.core, 'norm'): layer_order.append('cnorm'); hooks.append(enc.core.norm.register_forward_hook(_tap('cnorm')))
        layer_order.append('final')
    for i in range(args.start, min(args.start + args.samples, n_img)):
        img = images[i].float().div(255.0).unsqueeze(0).to(dev)
        with torch.no_grad(): z_full, _valid = enc(img)
        full_layers = dict(captured) if args.by_layer else {}; captured.clear(); n_tok = int(z_full.size(1)); side = int(round(math.isqrt(n_tok)))
        if side * side != n_tok: raise SystemExit(f'token 数 {n_tok} 不是完全平方，无法按 2D 网格处理')
        H = W = side; h = max(2, int(round(H * float(args.crop_frac)))); w = max(2, int(round(W * float(args.crop_frac)))); rmax, cmax = (H - h, W - w); cand = [(0, 0), (0, cmax), (rmax, 0), (rmax, cmax), (rmax // 2, cmax // 2)]
        if args.mask_side in ('center', 'prefix', 'suffix'): crops = [cand[-1]]
        else: crops = cand[:max(1, min(int(args.n_crops), len(cand)))]
        zc = z_full[0] - z_full[0].mean(0, keepdim=True); spec = geometry.spectrum_report(z_full[0], center=True); per_sample.append({'row': i, 'grid': [H, W], 'n_token': n_tok, 'token_seq_var': float(zc.pow(2).sum(-1).mean()), 'token_pr_over_d': spec.get('pr_over_d'), 'token_rank99': spec.get('rank99')})
        for r0, c0 in crops:
            rows = torch.arange(r0, r0 + h, device=dev).view(-1, 1).expand(h, w); cols = torch.arange(c0, c0 + w, device=dev).view(1, -1).expand(h, w); flat = (rows * W + cols).reshape(-1); mask = torch.zeros(1, n_tok, dtype=torch.bool, device=dev)
            if args.mask_side in ('all', 'center'): mask.fill_(True); mask.view(-1)[flat] = False
            elif args.mask_side == 'prefix': mask.view(-1)[:r0 * W] = True
            else: mask.view(-1)[(r0 + h) * W:] = True
            with torch.no_grad(): z_mask, _v = enc(img, mask=mask)
            mask_layers = dict(captured) if args.by_layer else {}; captured.clear(); diff = (z_mask - z_full).pow(2).sum(-1)[0][flat]; energy = z_full.pow(2).sum(-1)[0][flat]; dist = torch.minimum(torch.minimum(rows - r0, r0 + h - 1 - rows), torch.minimum(cols - c0, c0 + w - 1 - cols)).reshape(-1); denom = max(float(energy.sum()), 1e-12); eps_loc = float(diff.sum()) / denom; e_sel = dist <= int(args.edge_band); i_sel = ~e_sel; eps_edge = float(diff[e_sel].sum()) / max(float(energy[e_sel].sum()), 1e-12); eps_int = float(diff[i_sel].sum()) / max(float(energy[i_sel].sum()), 1e-12) if bool(i_sel.any()) else None; edge_err += float(diff[e_sel].sum()); edge_energy += float(energy[e_sel].sum())
            if eps_int is not None: int_err += float(diff[i_sel].sum()); int_energy += float(energy[i_sel].sum())
            for dd in range(int(dist.max().item()) + 1): sel = dist == dd; dist_err[dd] = dist_err.get(dd, 0.0) + float(diff[sel].sum()); dist_energy[dd] = dist_energy.get(dd, 0.0) + float(energy[sel].sum()); dist_n[dd] = dist_n.get(dd, 0) + int(sel.sum())
            if args.by_layer:
                full_layers['final'] = z_full; mask_layers['final'] = z_mask
                for _name in layer_order:
                    _a = full_layers.get(_name); _b = mask_layers.get(_name)
                    if _a is None or _b is None or _a.dim() != 3 or (_a.shape != _b.shape): continue
                    if int(_a.size(1)) != n_tok: continue
                    _d = (_b - _a).pow(2).sum(-1)[0][flat]; _e = _a.pow(2).sum(-1)[0][flat]; _st = layer_stat.setdefault(_name, {'dim': int(_a.size(-1)), 'err': 0.0, 'energy': 0.0, 'edge_err': 0.0, 'edge_en': 0.0, 'int_err': 0.0, 'int_en': 0.0}); _st['err'] += float(_d.sum()); _st['energy'] += float(_e.sum()); _st['edge_err'] += float(_d[e_sel].sum()); _st['edge_en'] += float(_e[e_sel].sum()); _st['int_err'] += float(_d[i_sel].sum()); _st['int_en'] += float(_e[i_sel].sum())
            per_crop.append({'row': i, 'crop': [r0, c0], 'eps_loc': eps_loc, 'eps_edge': eps_edge, 'eps_interior': eps_int, 'interior_over_edge': eps_int / max(eps_edge, 1e-12) if eps_int is not None else None, 'crop_energy': float(energy.sum())})
    by_distance = [{'dist': dd, 'n_tokens': dist_n[dd], 'err': dist_err[dd], 'energy': dist_energy[dd], 'rel': dist_err[dd] / max(dist_energy[dd], 1e-12)} for dd in sorted(dist_err)]; total_err = sum(dist_err.values()); total_energy = sum(dist_energy.values()); agg = {'eps_loc': total_err / max(total_energy, 1e-12), 'eps_edge': edge_err / max(edge_energy, 1e-12), 'eps_interior': int_err / max(int_energy, 1e-12) if int_energy > 0 else None, 'interior_over_edge': int_err / max(int_energy, 1e-12) / max(edge_err / max(edge_energy, 1e-12), 1e-12) if int_energy > 0 else None, 'n_tokens_interior': int_energy > 0, 'by_distance': by_distance, 'token_seq_var_mean': _mean_numeric(per_sample).get('token_seq_var'), 'token_pr_over_d_mean': _mean_numeric(per_sample).get('token_pr_over_d')}; by_layer = []
    for _name in layer_order:
        _st = layer_stat.get(_name)
        if not _st: continue
        _el = _st['err'] / max(_st['energy'], 1e-12); _ee = _st['edge_err'] / max(_st['edge_en'], 1e-12); _ei = _st['int_err'] / max(_st['int_en'], 1e-12) if _st['int_en'] > 0 else None; by_layer.append({'layer': _name, 'dim': _st['dim'], 'eps_loc': _el, 'eps_edge': _ee, 'eps_interior': _ei, 'interior_over_edge': _ei / max(_ee, 1e-12) if _ei is not None else None})
    for _h in hooks: _h.remove()
    report = {'ckpt': str(args.ckpt), 'eval_pt': str(args.eval_pt), 'step': blob.get('step'), 'image_frontend': frontend, 'image_frontend_override': args.image_frontend, 'dropped_keys': dropped, 'mask_semantics': mask_semantics, 'grid': None if not per_sample else per_sample[0]['grid'], 'crop_frac': float(args.crop_frac), 'edge_band': int(args.edge_band), 'n_samples': len(per_sample), 'n_crop_pairs': len(per_crop), 'aggregate': agg, 'by_layer': by_layer, 'per_sample': per_sample, 'per_crop': per_crop}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)); print(json.dumps({'output': args.output, 'frontend': frontend, 'grid': report['grid'], 'eps_loc': agg['eps_loc'], 'eps_edge': agg['eps_edge'], 'eps_interior': agg['eps_interior'], 'interior_over_edge': agg['interior_over_edge'], 'token_seq_var': agg['token_seq_var_mean'], 'token_pr_over_d': agg['token_pr_over_d_mean']}, ensure_ascii=False))
    if by_layer:
        print(f"{'layer':>7s} {'dim':>5s} {'eps_loc':>8s} {'edge':>8s} {'interior':>9s} {'int/edge':>9s}")
        for r in by_layer: ii = r['interior_over_edge']; ei = r['eps_interior']; print(f"{r['layer']:>7s} {r['dim']:5d} {r['eps_loc']:8.4f} {r['eps_edge']:8.4f} {(ei if ei is not None else float('nan')):9.4f} {(ii if ii is not None else float('nan')):9.3f}")
    return 0
_crop_locality.__doc__ = 'crop 局部性诊断：区域内 token 对区域外内容的泄漏按到边界距离分层（DEV §2.2.126 E8）。'
@command('reliability_cka')
def _reliability_cka(argv=None):
    import json; import math; from pathlib import Path; import numpy as np; import torch; ap = argparse.ArgumentParser(prog='dev/probe.py reliability_cka', description='arXiv:2611.37526 §3 的线性 CKA 测量分解；输入 scene×caption 特征，不加载 ckpt、不训练。'); ap.add_argument('--text-observations', default='', help='.npz/.pt，含 [N,R,d] 或 [N*R,d] 文本观测'); ap.add_argument('--text-key', default='text_final_mean'); ap.add_argument('--image-features', default='', help='.pt/.npz，含 [N,d] 或 [N,1,d] 图像特征'); ap.add_argument('--image-key', default='image_final_mean'); ap.add_argument('--n-obs', type=int, default=5, help='每个 scene 的文本观测数 R'); ap.add_argument('--group-key', default='image_row', help='flat 文本表中的 scene id 字段；空串表示按连续 N*R 行'); ap.add_argument('--obs-index-key', default='caption_index', help='flat 文本表中的观测序号字段；空串表示按行内顺序'); ap.add_argument('--pca-k', default='0', help='逗号分隔的去主成分维数，如 0,8；每个 k 单独出一份分解'); ap.add_argument('--bootstrap', type=int, default=1000); ap.add_argument('--permutations', type=int, default=50); ap.add_argument('--seed', type=int, default=403); ap.add_argument('--shuffle-obs', action='store_true', help='每个 scene 用固定 seed 随机重排观测（论文 §4.1 的 exchangeability 协议）；关闭时保留输入顺序，仅用于诊断顺序异质性'); ap.add_argument('--shuffle-seed', type=int, default=40301); ap.add_argument('--normalize-rows', action='store_true', help='敏感性视图：每个 scene/caption 向量先 L2 归一化；主分析不归一化'); ap.add_argument('--threads', type=int, default=1, help='torch CPU 线程；共享机器默认 1，避免 BLAS 超订'); ap.add_argument('--synthetic-control', action='store_true', help='额外运行已知 B/W 的合成恢复控制'); ap.add_argument('--synthetic-n', type=int, default=800); ap.add_argument('--label', default=''); ap.add_argument('--output', required=True); args = ap.parse_args(argv); torch.set_num_threads(max(1, int(args.threads))); from dev.common.reliability_cka import apply_pca_residuals, audit_pair, fit_pca_basis
    def load_blob(path):
        if path.endswith('.npz'): z = np.load(path, allow_pickle=True); return {k: z[k] for k in z.files}
        return torch.load(path, map_location='cpu', weights_only=False)
    def get_array(blob, key, path):
        if key not in blob: raise SystemExit(f'{path} 缺少 {key}；可用键={sorted(blob.keys())[:30]}')
        return blob[key]
    def as_tensor(value):
        if isinstance(value, torch.Tensor): return value.detach().cpu().double()
        return torch.as_tensor(np.asarray(value)).double()
    def jsonable(value):
        if isinstance(value, dict): return {str(k): jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [jsonable(v) for v in value]
        if isinstance(value, (np.integer,)): return int(value)
        if isinstance(value, (np.floating,)): value = float(value)
        if isinstance(value, float): return value if math.isfinite(value) else None
        if isinstance(value, torch.Tensor): return jsonable(value.tolist())
        return value
    report = {'schema': 'reliability-cka-audit/v1', 'paper': 'arXiv:2611.37526v2 §3.1-3.5', 'label': args.label, 'text_observations': args.text_observations, 'text_key': args.text_key, 'image_features': args.image_features, 'image_key': args.image_key, 'bootstrap': args.bootstrap, 'permutations': args.permutations, 'seed': args.seed, 'shuffle_obs': bool(args.shuffle_obs), 'shuffle_seed': args.shuffle_seed if args.shuffle_obs else None, 'normalize_rows': bool(args.normalize_rows), 'boundary': '线性 CKA/HSIC 的测量分解，不是检索 top1、MI、语义正确性或训练收益；CKA* 依赖 A1/A2 与有限 R 的 B/W 估计，b<=0 时为 null；去 PC 视图是独立的描述性口径，不与 raw 混用。', 'views': {}}
    if args.synthetic_control: from dev.common.reliability_cka import linear_gram, modality_components_fast; gen = torch.Generator().manual_seed(args.seed + 101); n, r, d = (int(args.synthetic_n), 5, 4); mu = torch.randn(n, d, generator=gen); noise = 0.5 * torch.randn(n, r, d, generator=gen); yy = mu[:, None, :] + noise; gs = [linear_gram(yy[:, j]) for j in range(r)]; b, v = modality_components_fast(gs); report['synthetic_control'] = {'n': n, 'r': r, 'd': d, 'true_B_frob2': float(d), 'true_V_frob2': float(d * 1.25 ** 2), 'b_hat': float(b), 'v_hat': float(v), 'b_rel_err': abs(float(b) - d) / d, 'v_rel_err': abs(float(v) - d * 1.25 ** 2) / (d * 1.25 ** 2), 'note': 'B=I, W=0.25I, V=1.25I；仅验证估计量实现，不是数据结论'}
    if not args.text_observations or not args.image_features:
        if args.synthetic_control: Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2)); print(json.dumps(report['synthetic_control'], ensure_ascii=False)); return 0
        raise SystemExit('需要 --text-observations 与 --image-features，或仅用 --synthetic-control')
    tblob = load_blob(args.text_observations); y_raw = as_tensor(get_array(tblob, args.text_key, args.text_observations)); iblob = load_blob(args.image_features); x_raw = as_tensor(get_array(iblob, args.image_key, args.image_features))
    if x_raw.dim() == 3 and x_raw.size(1) == 1: x_raw = x_raw[:, 0, :]
    if x_raw.dim() != 2: raise SystemExit(f'image 需要 [N,d]/[N,1,d]，得到 {tuple(x_raw.shape)}')
    r = int(args.n_obs)
    if y_raw.dim() == 3:
        if y_raw.size(1) != r: raise SystemExit(f'文本张量 R={y_raw.size(1)} 与 --n-obs={r} 不一致')
        y = y_raw; n = y.size(0)
    elif y_raw.dim() == 2:
        rows = y_raw.size(0)
        if rows % r: raise SystemExit(f'文本行数 {rows} 不能被 R={r} 整除')
        n = rows // r
        if args.group_key:
            groups = np.asarray(get_array(tblob, args.group_key, args.text_observations)); obs_idx = np.asarray(get_array(tblob, args.obs_index_key, args.text_observations)) if args.obs_index_key else np.tile(np.arange(r), n)
            if len(groups) != rows or len(obs_idx) != rows: raise SystemExit('group/obs-index 字段长度与文本行数不一致')
            first_groups = []; seen = set()
            for g in groups.tolist():
                if g not in seen: seen.add(g); first_groups.append(g)
            if len(first_groups) != n: raise SystemExit(f'scene 数 {len(first_groups)} != N={n}')
            expected = np.repeat(np.asarray(first_groups), r)
            if not np.array_equal(groups, expected): raise SystemExit('同一 scene 的观测未连续成组；请先按 (scene, obs) 排序，并确保图像行顺序=scene 首次出现顺序')
            obs_mat = obs_idx.reshape(n, r)
            if not all((np.array_equal(obs_mat[i], np.arange(r)) for i in range(n))): raise SystemExit('每个 scene 的 caption_index 必须恰为 0..R-1')
        y = y_raw.reshape(n, r, -1)
    else: raise SystemExit(f'文本需要 [N,R,d]/[N*R,d]，得到 {tuple(y_raw.shape)}')
    if x_raw.size(0) != n: raise SystemExit(f'图像行数 {x_raw.size(0)} != scene 数 {n}')
    order_digest = None
    if args.shuffle_obs: gen = torch.Generator().manual_seed(int(args.shuffle_seed)); perms = torch.stack([torch.randperm(r, generator=gen) for _ in range(n)]); y = torch.gather(y, 1, perms[:, :, None].expand(-1, -1, y.size(-1))); import hashlib; order_digest = hashlib.sha256(perms.numpy().tobytes()).hexdigest()
    if args.normalize_rows: import torch.nn.functional as F; x_raw = F.normalize(x_raw, p=2, dim=1, eps=1e-12); y = F.normalize(y, p=2, dim=2, eps=1e-12)
    pca_ks = []
    for part in str(args.pca_k).split(','):
        part = part.strip()
        if part: pca_ks.append(int(part))
    for k in pca_ks:
        if k > 0: xm = x_raw; ym = y.mean(dim=1); bx = fit_pca_basis(xm, k); by = fit_pca_basis(ym, k); xk = apply_pca_residuals(xm, bx); yk = torch.stack([apply_pca_residuals(y[:, j], by) for j in range(r)], dim=1)
        else: xk, yk = (x_raw, y)
        result = audit_pair(xk, yk, bootstrap=int(args.bootstrap), seed=int(args.seed), permutations=int(args.permutations)); result['pca_k'] = k; result['n_scenes'] = n; result['n_obs'] = r; result['obs_order_sha256'] = order_digest; report['views'][f'pca{k}'] = result
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2)); summary = {}
    for name, view in report['views'].items(): c = view['components_all_r']; d = view['curve']['disjoint_test']; parts = view['curve'].get('all_disjoint_partitions'); summary[name] = {'rho1': c['reliability1'], 'raw_mean_pairwise': c['raw_mean_pairwise'], 'raw_model': c['raw_model'], 'avg5': c['cka_mean_r'], 'cka_star': c['cka_star'], 'ratio': c['star_over_raw_model'], 'disjoint3_obs': None if d is None else d['observed'], 'disjoint3_p': None if d is None else d['p_matrix'], 'disjoint3_e': None if d is None else d['e_matrix'], 'partitions10_mae_matrix': None if not parts else parts['mae_matrix_mean'], 'partitions10_mean_e': None if not parts else parts['mean_e_matrix'], 'partitions10_mae_sb': None if not parts else parts['mae_sb_mean']}
    print(json.dumps({'output': args.output, 'n': n, 'r': r, 'views': summary, 'synthetic': report.get('synthetic_control')}, ensure_ascii=False, indent=2)); return 0
_reliability_cka.__doc__ = '重复观测 CKA 可靠性分解：单 caption 衰减、CKA*、两观测均值预测（只读）。'
@command('self_attention_stats')
def _self_attention_stats(argv=None):
    import json; import math; import os; import torch; ap = argparse.ArgumentParser(prog='dev/probe.py self_attention_stats'); ap.add_argument('--ckpt', required=True); ap.add_argument('--eval-pt', required=True); ap.add_argument('--samples', type=int, default=4); ap.add_argument('--start', type=int, default=0); ap.add_argument('--device', default='cpu'); ap.add_argument('--allow-download', action='store_true'); ap.add_argument('--output', required=True); args = ap.parse_args(argv)
    if not args.allow_download: os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from dev.common.ckpt import build_model, load_blob; from dev.common.eval_set import load_fixed_eval; torch.set_num_threads(min(8, torch.get_num_threads())); blob = load_blob(args.ckpt); blob.pop('optimizer', None); blob.pop('flow_optimizer', None); cfg, _tok, model = build_model(blob, torch.device(args.device)); images, _ids, _caps, _meta = load_fixed_eval(args.eval_pt); enc = model.image_online; dev = torch.device(args.device); targets = []
    for name, module in enc.named_modules():
        if module.__class__.__name__ == 'SelfAttention': targets.append((name, module))
    if not targets: raise SystemExit('未找到 SelfAttention 模块；该 ckpt 可能全是 SSM')
    stats: dict[str, dict] = {}; hooks = []; grid_geo = {}
    def _geo(L):
        if L in grid_geo: return grid_geo[L]
        side = int(round(math.isqrt(L)))
        if side * side != L: grid_geo[L] = None; return None
        rr = torch.arange(L, device=dev).view(-1, 1) // side; cc = torch.arange(L, device=dev).view(-1, 1) % side; qr, qc = (rr, cc); kr, kc = (rr.t(), cc.t()); dist = torch.maximum((qr - kr).abs(), (qc - kc).abs()); grid_geo[L] = (side, dist); return grid_geo[L]
    def _make_hook(name, module):
        def _hook(_module, inputs, _output):
            x = inputs[0]; B, L, _ = x.shape; q, k, _v = module.qkv(x).chunk(3, dim=-1); q = q.view(B, L, module.heads, module.head_dim).transpose(1, 2).float(); k = k.view(B, L, module.heads, module.head_dim).transpose(1, 2).float(); scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(module.head_dim); p = torch.softmax(scores, dim=-1); ent = -(p * p.clamp_min(1e-12).log()).sum(-1); rec = stats.setdefault(name, {'heads': module.heads, 'dim': module.dim, 'L': L, 'n': 0, 'entropy_ratio_sum': 0.0, 'max_weight_sum': 0.0, 'self_weight_sum': 0.0, 'distance_mass': {}, 'distance_per_key': {}}); rec['n'] += 1; rec['entropy_ratio_sum'] += float((ent / math.log(L)).mean()); rec['max_weight_sum'] += float(p.amax(-1).mean()); eye = torch.arange(L, device=dev); rec['self_weight_sum'] += float(p[..., eye, eye].mean()); geo = _geo(L)
            if geo is not None:
                side, dist = geo; dmax = int(dist.max()); flat_dist = dist.reshape(-1); flat_p = p.reshape(B, module.heads, L * L); idx = flat_dist.view(1, 1, -1).expand(B, module.heads, -1); n_dist = dmax + 1; sums = torch.zeros(B, module.heads, n_dist, dtype=p.dtype, device=dev); sums.scatter_add_(2, idx, flat_p); cnt = torch.bincount(flat_dist, minlength=n_dist).clamp_min(1).to(p.dtype); mass = sums.mean(dim=(0, 1)); per_key = (sums / cnt.view(1, 1, -1)).mean(dim=(0, 1))
                for d in range(n_dist): rec['distance_mass'][d] = rec['distance_mass'].get(d, 0.0) + float(mass[d]); rec['distance_per_key'][d] = rec['distance_per_key'].get(d, 0.0) + float(per_key[d])
        return _hook
    for name, module in targets: hooks.append(module.register_forward_hook(_make_hook(name, module)))
    n_img = int(images.size(0))
    try:
        for i in range(args.start, min(args.start + args.samples, n_img)):
            img = images[i].float().div(255.0).unsqueeze(0).to(dev)
            with torch.no_grad(): enc(img)
    finally:
        for h in hooks: h.remove()
    layers = []
    for name, _module in targets:
        rec = stats.get(name)
        if not rec or not rec['n']: continue
        n = rec['n']; dmax = max(rec['distance_mass']) if rec['distance_mass'] else -1; L = int(rec['L']); layers.append({'layer': name, 'heads': rec['heads'], 'dim': rec['dim'], 'L': L, 'n_forwards': n, 'entropy_over_log_L': rec['entropy_ratio_sum'] / n, 'max_weight_mean': rec['max_weight_sum'] / n, 'self_weight_mean': rec['self_weight_sum'] / n, 'uniform_weight': 1.0 / float(L), 'distance': [{'dist': d, 'mass': rec['distance_mass'][d] / n, 'per_key': rec['distance_per_key'][d] / n} for d in range(dmax + 1)]})
    report = {'ckpt': str(args.ckpt), 'eval_pt': str(args.eval_pt), 'step': blob.get('step'), 'n_samples': len(range(args.start, min(args.start + args.samples, n_img))), 'layers': layers, 'note': '显式 softmax(QK^T/sqrt(d_h)) 只读重算；图像 token 全有效，不含 pad mask。'}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)); print(f"{'layer':>24s} {'H/logL':>7s} {'maxw':>8s} {'self':>8s} {'pk@1':>9s} {'pk@4':>9s} {'pk@8':>9s} {'uniform':>9s}")
    for r in layers: dist = {x['dist']: x['per_key'] for x in r['distance']}; uni = r.get('uniform_weight') or float('nan'); print(f"{r['layer']:>24s} {r['entropy_over_log_L']:7.4f} {r['max_weight_mean']:8.5f} {r['self_weight_mean']:8.5f} {dist.get(1, float('nan')):9.5f} {dist.get(4, float('nan')):9.5f} {dist.get(8, float('nan')):9.5f} {uni:9.5f}")
    print(json.dumps({'output': args.output, 'n_layers': len(layers)}, ensure_ascii=False)); return 0
_self_attention_stats.__doc__ = 'encoder self-attention 的熵/最大权重/二维距离剖面（只读，DEV §2.2.126 机制核验）。'
@command('setvalued_text')
def _setvalued_text(argv=None):
    import json; import random; import torch; import torch.nn.functional as F; from dev.common.ckpt import build_model, load_blob; ap = argparse.ArgumentParser(prog='dev/probe.py setvalued_text'); ap.add_argument('--ckpt', required=True, help='任意含 text_online/image_online 的 ckpt'); ap.add_argument('--parquet', required=True, help='含 caption 列的 parquet（list[str] 或 str）'); ap.add_argument('--samples-jsonl', default=None, help='可选：只测这些 row（与训练/评测同口径）'); ap.add_argument('--n-images', type=int, default=128); ap.add_argument('--skip', type=int, default=0, help='跳过前 N 行（与其它探针的行段对齐）'); ap.add_argument('--captions-per-image', type=int, default=5); ap.add_argument('--text-len', type=int, default=64); ap.add_argument('--image-batch', type=int, default=16); ap.add_argument('--text-batch', type=int, default=32); ap.add_argument('--device', default='cpu'); ap.add_argument('--output', required=True); args = ap.parse_args(argv); import pyarrow.parquet as pq; wanted = None
    if args.samples_jsonl:
        wanted = set()
        with open(args.samples_jsonl, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line: wanted.add(int(json.loads(line)['row']))
    rows: dict[int, list[str]] = {}; pf = pq.ParquetFile(args.parquet); col = 'caption' if 'caption' in pf.schema_arrow.names else 'text'; seen = 0
    for batch in pf.iter_batches(columns=[col], batch_size=256):
        for payload in batch.column(0).to_pylist():
            if seen >= args.skip and (wanted is None or seen in wanted):
                caps = payload if isinstance(payload, (list, tuple)) else [payload]; caps = [c for c in caps if isinstance(c, str) and c.strip()]
                if len(caps) >= 2:
                    rows[seen] = caps[:args.captions_per_image]
                    if len(rows) >= args.n_images: break
            seen += 1
        if len(rows) >= args.n_images: break
    if len(rows) < 2: print('可用图像不足（需要 ≥2 张且有 ≥2 条 caption）', file=sys.stderr); return 2
    order = sorted(rows); from dev.common.cloze import load_images; images = load_images(args.parquet, set(order)); order = [r for r in order if r in images]
    if len(order) < 2: print('可用图像不足（读图失败）', file=sys.stderr); return 2
    device = torch.device(args.device); blob = load_blob(args.ckpt); cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True); pad = int(tok.pad_id); from data_prepare.hf_datasets import image_transform; from dev.common.cloze import encode_caption
    def last_valid(x, valid): idx = valid.to(torch.long).sum(dim=1).clamp_min(1) - 1; return x[torch.arange(x.shape[0], device=x.device), idx]
    text_pooled, text_tokens, token_ids = ([], [], [])
    with torch.no_grad():
        buf, buf_ids = ([], [])
        def flush():
            if not buf: return
            ids = torch.tensor(buf, dtype=torch.long, device=device); z, v = model.text_online(ids, pad_id=pad); text_pooled.append(last_valid(z.float(), v).cpu()); text_tokens.append(z.float().cpu()); token_ids.append(ids.cpu()); buf.clear(); buf_ids.clear()
        for r in order:
            for cap in rows[r]: buf.append(encode_caption(tok, cap, int(args.text_len))); flush() if len(buf) >= args.text_batch else None
        flush(); img_pooled = []
        for i in range(0, len(order), args.image_batch): chunk = order[i:i + args.image_batch]; px = torch.stack([image_transform(images[r], cfg.image_size, train=False) for r in chunk]).to(device); z, v = model.image_online(px); w = v.to(z.dtype).unsqueeze(-1); img_pooled.append(((z.float() * w).sum(1) / w.sum(1).clamp_min(1.0)).cpu())
    P = torch.cat(text_pooled); I = torch.cat(img_pooled); T = torch.cat(text_tokens); IDS = torch.cat(token_ids); owner = torch.tensor([i for i, r in enumerate(order) for _ in rows[r]]); Pn = F.normalize(P, dim=-1); In = F.normalize(I, dim=-1); sim = Pn @ Pn.T; same = owner[:, None] == owner[None, :]; off = ~torch.eye(sim.shape[0], dtype=torch.bool); within = sim[same & off]; across_mask = ~same & off; across_vals = sim[across_mask]
    if across_vals.numel() > 4000: g = torch.Generator().manual_seed(0); across_vals = across_vals[torch.randperm(across_vals.numel(), generator=g)[:4000]]
    cap2img = Pn @ In.T; top1 = cap2img.argmax(dim=1); hit = (top1 == owner).float(); agree = [bool((top1[owner == i] == i).all()) for i in range(len(order))]; img_all_agree = float(sum(agree) / len(agree)); flat = T.reshape(-1, T.shape[-1]); flat_ids = IDS.reshape(-1); flat_img = owner[:, None].expand(-1, IDS.shape[1]).reshape(-1); valid = flat_ids != pad; rng = random.Random(0); same_token = []; by_id: dict[int, list[int]] = {}
    for j in valid.nonzero().flatten().tolist(): by_id.setdefault(int(flat_ids[j]), []).append(j)
    keys = [k for k, v in by_id.items() if len(v) >= 2]; rng.shuffle(keys)
    for k in keys[:400]:
        idx = by_id[k]; a, b = rng.sample(idx, 2)
        if flat_img[a] != flat_img[b]: same_token.append(float(F.cosine_similarity(flat[a], flat[b], dim=0).item()))
    valid_idx = valid.nonzero().flatten(); rand_pairs = []
    for _ in range(min(400, max(1, valid_idx.numel() // 2))): a, b = rng.sample(valid_idx.tolist(), 2); rand_pairs.append(float(F.cosine_similarity(flat[a], flat[b], dim=0).item()))
    report = {'n_images': len(order), 'n_captions': int(P.shape[0]), 'dim': int(P.shape[1]), 'within_caption_cos': float(within.mean().item()) if within.numel() else None, 'across_caption_cos': float(across_vals.mean().item()) if across_vals.numel() else None, 'separation': float((across_vals.mean() - within.mean()).item()) if within.numel() and across_vals.numel() else None, 'caption_top1': float(hit.mean().item()), 'image_all_captions_agree': img_all_agree, 'chance_top1': 1.0 / len(order), 'same_token_cos': float(sum(same_token) / len(same_token)) if same_token else None, 'random_token_cos': float(sum(rand_pairs) / len(rand_pairs)) if rand_pairs else None, 'n_same_token_pairs': len(same_token), 'ckpt': args.ckpt, 'parquet': args.parquet, 'text_len': int(args.text_len), 'note': '只读代理读数；多 caption 的集合性由解码纤维承载（P3.3–P3.13），本探针不证因果。'}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)); print(json.dumps(report, ensure_ascii=False, indent=2)); return 0
_setvalued_text.__doc__ = '多 caption 的集合值文本读数（P3.6 代理）：类内离散度、caption→图像一致率、商上可分性、同词跨上下文。\n\n    语义：文本是有损压缩，同一图像的多个 caption 应落成一组相邻的 Z 坐标；\n    因此测「同图 caption 之间的余弦」是否显著高于「跨图」、以及每图 caption 的\n    最近邻图像是否一致。只读，不训练；不证因果，也不替代逐 token 对应。\n    '
@command('minimal_pair_delta')
def _minimal_pair_delta(argv=None):
    import json; from pathlib import Path; from unittest import mock; import torch; import torch.nn.functional as F; ap = argparse.ArgumentParser(prog='dev/probe.py minimal_pair_delta', description="DEV §2.2.128 / C407 只读探针。coverage：数据门禁，测单 token 词对在真实 caption 上的覆盖率（不需要 ckpt）。delta：在 held-out 流上按训练同口径 mask 取可编辑位，对 own / zero-attention / other 三种源分别算 CE(w) 与 CE(w')，输出 g 与 δ 的分位数和按行配对 bootstrap 95% CI。退出码：0=通过；1=coverage 门禁未达 --min-coverage；2=输入不可用（无存活词对、缺 ckpt、缺数据、ckpt 通路与 zero-attention 参考不兼容）。"); ap.add_argument('--mode', choices=('coverage', 'delta'), required=True); ap.add_argument('--lexicon', default=None, help="同类单 token 词对，如 'cat:dog,red:blue'；delta 模式缺省读 ckpt cfg"); ap.add_argument('--ckpt', default=None, help='delta 必需；coverage 在 --tokenizer ckpt 时必需'); ap.add_argument('--tokenizer', choices=('ckpt', 'char', 'siglip_text'), default='ckpt', help='coverage 用哪种词表；delta 恒用 ckpt 词表'); ap.add_argument('--tokenizer-model', default='google/siglip2-base-patch16-224', help='--tokenizer siglip_text 的 HF 模型名'); ap.add_argument('--mask-id', type=int, default=None, help='--tokenizer siglip_text 的 mask id（默认 4）'); ap.add_argument('--texts', default=None, help='coverage：纯文本文件，每行一条 caption（离线小样本）'); ap.add_argument('--data-config', default=None, help='coverage/delta：manifest JSON（取 --split 段）；coverage 只读文本 id'); ap.add_argument('--split', default='eval', help='manifest 中的 split 名'); ap.add_argument('--num', type=int, default=50, help='coverage 统计的 caption 条数'); ap.add_argument('--min-coverage', type=float, default=0.15, help='coverage 门禁阈值（C407 预注册 .15）'); ap.add_argument('--skip', type=int, nargs='+', default=[0, 32], help='delta：held-out 流的窗口起点（每个起点一个短窗口）'); ap.add_argument('--samples', type=int, default=32, help='delta：每个窗口取多少条样本'); ap.add_argument('--seed', type=int, default=123, help='delta：流/掩码/共享元数据 seed'); ap.add_argument('--shuffle-buffer', type=int, default=0, help='delta：流 buffer shuffle；预注册口径为 0'); ap.add_argument('--mask-ratio', type=float, default=None, help='覆盖 cfg.mask_ratio；与训练 mask_text 同一 Bernoulli 口径'); ap.add_argument('--max-edits', type=int, default=256, help='delta：最多保留多少个编辑位'); ap.add_argument('--bootstrap', type=int, default=1000, help='配对 bootstrap 次数'); ap.add_argument('--margin', type=float, default=0.1, help='frac_gt_margin 用的 margin（nats）'); ap.add_argument('--text-len', type=int, default=None, help='覆盖 cfg.text_len'); ap.add_argument('--image-size', type=int, default=None, help='覆盖 cfg.image_size'); ap.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto'); ap.add_argument('--threads', type=int, default=4, help='torch CPU 线程；共享机器请保持小值'); ap.add_argument('--output', default='/tmp/minimal_pair_delta.json', help='唯一写入路径（默认 /tmp/）'); args = ap.parse_args(argv); torch.set_num_threads(max(1, int(args.threads))); from training.losses import mask_text, text_reconstruction_loss; from training.train import _parse_minimal_pair_lexicon; need_ckpt = args.mode == 'delta' or args.tokenizer == 'ckpt'
    if need_ckpt and (not args.ckpt): print(f'[minimal_pair_delta] --mode {args.mode} 且 --tokenizer {args.tokenizer} 需要 --ckpt（或用 --tokenizer char/siglip_text 只跑覆盖率）', file=sys.stderr); return 2
    def load_state():
        from dev.common.ckpt import build_model, load_blob; blob = load_blob(args.ckpt); blob.pop('optimizer', None); blob.pop('flow_optimizer', None); dev = args.device
        if dev == 'auto': dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        device = torch.device(dev); cfg, tok, model = build_model(blob, device, eval_mode=True); model.eval()
        for p in model.parameters(): p.requires_grad_(False)
        return (cfg, tok, model, device)
    def build_tokenizer(corpus_text=''):
        if args.tokenizer == 'char': from data_prepare.synthetic import CharTokenizer; return CharTokenizer(corpus_text + str(args.lexicon or ''))
        if args.tokenizer == 'siglip_text': from data_prepare.hf_datasets import SigLIPTokenizer; mask_id = 4 if args.mask_id is None else int(args.mask_id); return SigLIPTokenizer(args.tokenizer_model, mask_id=mask_id)
        return None
    def partner_map(pairs): partner = {int(a): int(b) for a, b in pairs.tolist()}; partner.update({int(b): int(a) for a, b in pairs.tolist()}); return partner
    def eligible_positions(ids, partner, pad, scene_ids=None):
        valid = ids != pad; clean = ids.tolist(); present = {int(x) for x in clean if int(x) != pad}; scene_present = None
        if scene_ids is not None:
            scene_present = set()
            for seq in scene_ids: scene_present.update((int(x) for x in seq if int(x) != pad))
        out = []
        for j, token in enumerate(clean):
            if not bool(valid[j]): continue
            if token not in partner: continue
            dst = partner[token]
            if int(((ids == token) & valid).sum()) != 1: continue
            if dst in present: continue
            if scene_present is not None and dst in scene_present: continue
            out.append((j, token, dst))
        return out
    if args.mode == 'coverage':
        if args.texts is None and args.data_config is None: print('[minimal_pair_delta] coverage 需要 --texts 或 --data-config', file=sys.stderr); return 2
        if not args.lexicon: print('[minimal_pair_delta] coverage 需要 --lexicon', file=sys.stderr); return 2
        corpus_text = ''
        if args.texts is not None: corpus_text = Path(args.texts).read_text(encoding='utf-8', errors='replace')
        tok = build_tokenizer(corpus_text if args.tokenizer == 'char' else '')
        if tok is None: cfg, tok, _model, device = load_state()
        else: cfg = None; device = None
        pad, mask_id = (int(tok.pad_id), int(tok.mask_id)); pairs, kept, dropped = _parse_minimal_pair_lexicon(tok, args.lexicon, pad, mask_id)
        if int(pairs.size(0)) == 0: print(f'[minimal_pair_delta] 无存活单 token 词对，数据门禁不成立：{dropped}', file=sys.stderr); return 2
        partner = partner_map(pairs); text_len = int(args.text_len or (getattr(cfg, 'text_len', None) or 64))
        def caption_ids():
            if args.texts is not None:
                n = 0
                for line in Path(args.texts).read_text(encoding='utf-8', errors='replace').splitlines():
                    line = line.strip()
                    if not line: continue
                    yield (torch.tensor(tok.encode(line, text_len), dtype=torch.long), None); n += 1
                    if n >= int(args.num): return
            if args.data_config is not None:
                from data_prepare.hf_datasets import mixture_iterator; manifest = json.loads(Path(args.data_config).read_text(encoding='utf-8'))
                if args.split not in manifest or not manifest[args.split]: raise SystemExit(f'manifest 缺少非空 split={args.split!r}')
                stream = mixture_iterator(manifest[args.split], tok, pad, text_len, int(args.image_size or 256), seed=args.seed, shuffle_buffer=args.shuffle_buffer, include_source=False, augment=False)
                for _ in range(int(args.num)): item = next(stream); meta = item[2] if len(item) > 2 and isinstance(item[2], dict) else None; scene = meta.get('scene_text_ids') if meta else None; yield (torch.as_tensor(item[1], dtype=torch.long), scene)
        n_captions = 0; n_raw = 0; n_eligible = 0; total_edits = 0; per_caption = []
        for ids, scene in caption_ids():
            n_captions += 1; valid = ids != pad
            if bool(torch.isin(ids[valid], torch.tensor(sorted(partner))).any()): n_raw += 1
            edits = eligible_positions(ids, partner, pad, scene); per_caption.append(len(edits)); total_edits += len(edits)
            if edits: n_eligible += 1
        if n_captions == 0: print('[minimal_pair_delta] 没有读到任何 caption', file=sys.stderr); return 2
        coverage = n_eligible / n_captions; gate_pass = coverage >= float(args.min_coverage); report = {'schema': 'c407-minimal-pair-coverage/v1', 'mode': 'coverage', 'ckpt': args.ckpt, 'tokenizer': args.tokenizer, 'tokenizer_model': args.tokenizer_model if args.tokenizer == 'siglip_text' else None, 'lexicon': args.lexicon, 'kept_pairs': kept, 'dropped_pairs': dropped, 'n_pairs': int(pairs.size(0)), 'pair_ids': [[int(a), int(b)] for a, b in pairs.tolist()], 'texts': args.texts, 'data_config': args.data_config, 'split': args.split if args.data_config else None, 'seed': args.seed, 'shuffle_buffer': args.shuffle_buffer, 'text_len': text_len, 'n_captions': n_captions, 'captions_with_raw_pair_token': n_raw, 'raw_coverage': n_raw / n_captions, 'captions_with_eligible_edit': n_eligible, 'coverage': coverage, 'mean_editable_positions_per_caption': total_edits / n_captions, 'editable_positions_histogram': {str(k): int(sum((1 for v in per_caption if v == k))) for k in sorted(set(per_caption))}, 'gate': {'pass': bool(gate_pass), 'min_coverage': float(args.min_coverage), 'coverage': coverage, 'rule': 'captions_with_eligible_edit / n_captions >= min_coverage'}, 'filters': 'src 在该句有效 token 中只出现一次；dst 不在同句；scene 元数据可用时 dst 不在同图其它 caption', 'boundary': '覆盖率高只说明词对在该数据流上可命中，不说明替换词在图中为假、不说明 δ>0 或该位置可学；raw_coverage 只统计原词是否出现，不作门禁。场景过滤依赖 spec 的 include_scene_text；缺失时与训练 scene_text_ids=None 同口径。'}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print(json.dumps({k: v for k, v in report.items() if k != 'editable_positions_histogram'}, ensure_ascii=False, indent=2)); return 0 if gate_pass else 1
    if args.data_config is None: print('[minimal_pair_delta] delta 需要 --data-config（manifest 里的 held-out split）', file=sys.stderr); return 2
    manifest_path = Path(args.data_config)
    if not manifest_path.is_file(): print(f'[minimal_pair_delta] 找不到 manifest: {manifest_path}', file=sys.stderr); return 2
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if args.split not in manifest or not manifest[args.split]: print(f'[minimal_pair_delta] manifest 缺少非空 split={args.split!r}；可用 split={sorted(manifest)}', file=sys.stderr); return 2
    cfg, tok, model, device = load_state(); pad, mask_id = (int(tok.pad_id), int(tok.mask_id)); lexicon_spec = args.lexicon if args.lexicon is not None else str(getattr(cfg, 'minimal_pair_lexicon', '') or ''); pairs, kept, dropped = _parse_minimal_pair_lexicon(tok, lexicon_spec, pad, mask_id)
    if int(pairs.size(0)) == 0: print(f'[minimal_pair_delta] 无存活单 token 词对，δ 无法定义：{dropped}', file=sys.stderr); return 2
    partner = partner_map(pairs)
    if getattr(model, 'txt_from_img', None) is None: print('[minimal_pair_delta] 该 ckpt 没有 txt_from_img reader', file=sys.stderr); return 2
    if str(getattr(cfg, 'cross_text_source_access', 'off')) == 'append' or float(getattr(cfg, 'source_word_readout_weight', 0.0) or 0.0) > 0.0 or int(getattr(cfg, 'cross_txt_extra_slots', 0) or 0) > 0: print('[minimal_pair_delta] cfg 启用了 source_access=append / source-word-readout / extra slots；zero-attention 参考通路未统一，δ 不可比（同 losses.py 门禁）', file=sys.stderr); return 2
    if bool(getattr(cfg, 'minimal_pair_require_scene_filter', False)): print('[minimal_pair_delta] cfg 要求 scene 过滤；请确认 manifest 的 spec 打开了 include_scene_text（本探针从 meta 读取 scene_text_ids）', file=sys.stderr)
    mask_ratio = float(getattr(cfg, 'mask_ratio', 0.5) if args.mask_ratio is None else args.mask_ratio); param_dtype = next(model.image_online.parameters()).dtype; gen_point = str(getattr(cfg, 'cross_text_gen_point', 'reader')); all_mask_query = bool(getattr(cfg, 'cross_text_all_mask_query', False)); dense_ce = bool(getattr(cfg, 'cross_text_dense_ce', False)); content_only = bool(getattr(cfg, 'cross_text_content_only_ce', False)); special_ids = torch.tensor(sorted({int(x) for x in getattr(cfg, 'text_special_token_ids', ()) or ()}), dtype=torch.long) if content_only else None; decoder_valid = bool(getattr(cfg, 'cross_text_decoder_valid', False)); text_len = int(args.text_len or cfg.text_len); torch.manual_seed(int(args.seed))
    def decode_caption(ids_row):
        try: return tok.decode(ids_row.tolist())
        except TypeError: return tok.decode(ids_row.tolist(), skip_special_tokens=True)
    def decoder_logits(txt, txt_ctx, source_z, source_valid, valid, ce_targets, zero_attention=False):
        reader = model.txt_from_img
        def _zero_attend(_q, source, _source_valid): return source.new_zeros((source.size(0), _q.size(1), reader.dim))
        if zero_attention:
            with mock.patch.object(reader, '_attend', side_effect=_zero_attend): read_z = reader(txt_ctx, source_z, q_valid=valid, source_valid=source_valid)
        else: read_z = reader(txt_ctx, source_z, q_valid=valid, source_valid=source_valid)
        if gen_point == 'predictor': read_z = model.predictor(read_z)
        _loss, logits, ce_mask = text_reconstruction_loss(model.text_decoder, read_z, txt, pad, source_is_text=False, valid=valid if decoder_valid else None, loss_valid=ce_targets); return (logits, ce_mask)
    from data_prepare.hf_datasets import mixture_iterator; records = []; scene_available = False
    for window_start in [int(x) for x in args.skip]:
        stream = mixture_iterator(manifest[args.split], tok, pad, text_len, int(args.image_size or cfg.image_size), seed=int(args.seed), shuffle_buffer=int(args.shuffle_buffer), include_source=False, augment=False)
        for _ in range(window_start): next(stream)
        prev_source = None
        for offset in range(int(args.samples)):
            item = next(stream); image, ids_raw = (item[0], item[1]); meta = item[2] if len(item) > 2 and isinstance(item[2], dict) else None; scene_ids = meta.get('scene_text_ids') if meta else None; scene_available = scene_available or scene_ids is not None; ids = torch.as_tensor(ids_raw, dtype=torch.long); row = window_start + offset; valid = (ids != pad).unsqueeze(0).to(device); txt = ids.unsqueeze(0).to(device); txt_masked = mask_text(txt, mask_id, mask_ratio, device, pad_id=pad); replaced = valid & (txt != txt_masked); ce_targets = valid if dense_ce else replaced
            if content_only: ce_targets = ce_targets & ~torch.isin(txt, special_ids.to(device))
            ctx_ids = txt.masked_fill(valid, mask_id) if all_mask_query else txt_masked
            with torch.no_grad():
                img_in = image.unsqueeze(0).to(device=device, dtype=param_dtype); own_tokens, own_valid = model.image_online(img_in); txt_ctx, _ = model.text_online(ctx_ids, pad_id=pad); own_logits, ce_mask = decoder_logits(txt, txt_ctx, own_tokens, own_valid, valid, ce_targets); zero_logits, zero_mask = decoder_logits(txt, txt_ctx, own_tokens, own_valid, valid, ce_targets, zero_attention=True)
                if not torch.equal(ce_mask, zero_mask): raise RuntimeError('zero-attention 支改变了 CE 位置掩码')
                other_logits = None
                if prev_source is not None:
                    other_logits, other_mask = decoder_logits(txt, txt_ctx, prev_source[0], prev_source[1], valid, ce_targets)
                    if not torch.equal(ce_mask, other_mask): raise RuntimeError('other 支改变了 CE 位置掩码')
            positions = ce_mask[0].nonzero(as_tuple=False).flatten().tolist(); eligible = eligible_positions(ids, partner, pad, scene_ids); caption = decode_caption(ids) if hasattr(tok, 'decode') else ''
            for j, src_id, dst_id in eligible:
                if j not in positions: continue
                k = positions.index(j); targets = torch.tensor([src_id, dst_id], device=device); row_own = own_logits[k].float(); row_zero = zero_logits[k].float(); ce_w, ce_v = [float(F.cross_entropy(row_own, t)) for t in targets]; z_w, z_v = [float(F.cross_entropy(row_zero, t)) for t in targets]; g_own = ce_v - ce_w; g_prior = z_v - z_w; record = {'window_skip': window_start, 'row': row, 'offset': offset, 'position': int(j), 'src': int(src_id), 'dst': int(dst_id), 'own_ce_w': ce_w, 'own_ce_v': ce_v, 'zero_ce_w': z_w, 'zero_ce_v': z_v, 'other_ce_w': None, 'other_ce_v': None, 'g_own': g_own, 'g_prior': g_prior, 'delta_zero': g_own - g_prior, 'delta_other': None, 'caption': caption}
                if other_logits is not None: row_other = other_logits[k].float(); o_w, o_v = [float(F.cross_entropy(row_other, t)) for t in targets]; record.update({'other_ce_w': o_w, 'other_ce_v': o_v, 'g_other': o_v - o_w, 'delta_other': o_v - o_w - g_prior})
                records.append(record)
                if len(records) >= int(args.max_edits): break
            prev_source = (own_tokens, own_valid)
            if len(records) >= int(args.max_edits): break
        if len(records) >= int(args.max_edits): break
    from dev.common.stats import paired_effect_summary; summary = {}
    if records:
        for key in ('g_own', 'g_prior', 'delta_zero', 'delta_other'):
            vals = [(r[key], r['row']) for r in records if r.get(key) is not None]
            if not vals: summary[key] = {'n': 0}; continue
            stat = paired_effect_summary([v for v, _ in vals], [r for _, r in vals], bootstrap=int(args.bootstrap), seed=int(args.seed) + 407, margin=float(args.margin)); xs = torch.tensor([v for v, _ in vals], dtype=torch.float64); stat['q25'] = float(torch.quantile(xs, 0.25)); stat['q75'] = float(torch.quantile(xs, 0.75)); stat['min'] = float(xs.min()); stat['max'] = float(xs.max()); stat['ci95'] = stat.get('mean_ci95_row_cluster_bootstrap'); summary[key] = stat
    report = {'schema': 'c407-minimal-pair-delta/v2', 'mode': 'delta', 'ckpt': args.ckpt, 'data_config': args.data_config, 'split': args.split, 'windows': [int(x) for x in args.skip], 'samples_per_window': int(args.samples), 'seed': int(args.seed), 'shuffle_buffer': int(args.shuffle_buffer), 'mask_ratio': mask_ratio, 'device': str(device), 'gen_point': gen_point, 'all_mask_query': all_mask_query, 'dense_cross_ce': dense_ce, 'content_only_ce': content_only, 'decoder_valid': decoder_valid, 'scene_filter_available': bool(scene_available), 'lexicon': lexicon_spec, 'kept_pairs': kept, 'dropped_pairs': dropped, 'n_records': len(records), 'n_rows_with_edits': len({r['row'] for r in records}), 'other_source_rule': '同窗口内前一条样本的图像（确定性，不用随机）；每个窗口首条无前驱', 'summary': summary, 'records': records, 'boundary': "单 seed / 两个短窗口 / 小样本，CI 只重采样本探针实际取到的行，不外推到整条 held-out 流。δ 只相对 zero-attention 参考源（s0），不排除全局源均值、共模、长度统计或 other 源也能产生的效应，也不证明 other-image 特异性、视觉真实性或语义对齐；替换词 'w′ 不在标注中' ≠ '图中为假'（标注不完备）。other 源是确定性前一条样本，并未审计为语义负例，且与 own 行共享一条样本，行间不独立。掩码由探针自己的 torch RNG(seed) 现场生成，与训练某一步的掩码不同；只覆盖与 cfg 一致的 mask 口径（mask_ratio / all_mask_query / dense_ce / content_only / gen_point / decoder_valid）。训练每行只消费第一个合格编辑位，本探针报出所有合格位，故每行可有多条记录。"}; Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print(json.dumps({k: v for k, v in report.items() if k != 'records'}, ensure_ascii=False, indent=2)); return 0 if records else 2
_minimal_pair_delta.__doc__ = "C407 只读门禁：单 token 词对覆盖率（coverage）与 g/δ 配对读数（delta），不训练不写 ckpt。\n\n    ``--mode coverage`` 不需要 ckpt：按 ``--lexicon`` 解析单 token 词对，在\n    ``--texts``/``--data-config`` 给的 caption 上统计「至少含一个可替换词」的样本\n    比例与每句平均可替换词数（同句 src 唯一、dst 不在同句，与损失过滤一致）。\n    ``--mode delta`` 需要 ckpt：在与训练相同的 mask 构造下取可编辑位，分别用\n    own / zero-attention / other（同窗口前一条）源算 CE(w)、CE(w')，给出\n    ``g_own``、``delta_zero``、``delta_other`` 的分位数与按行配对 bootstrap CI。\n    "
def hard_candidate_galleries(rows, captions, lengths, teacher_i, teacher_t, mode, direction, k, seed=470):
    import random; import torch.nn.functional as F; n = len(rows)
    if not 2 <= k <= n: raise ValueError(f'K must be in [2,{n}], got {k}')
    if direction not in ('i2t', 't2i'): raise ValueError(direction)
    if mode not in ('random', 'length', 'lexical', 'teacher_cross', 'teacher_visual'): raise ValueError(mode)
    ti = F.normalize(teacher_i.double(), dim=1); tt = F.normalize(teacher_t.double(), dim=1); cross = ti @ tt.t(); visual = ti @ ti.t()
    def words(i): text = str(captions.get(int(rows[i]), '')).lower(); return set(text.replace('.', ' ').replace(',', ' ').split())
    word_sets = [words(i) for i in range(n)]; galleries = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        if mode == 'random': rng = random.Random(int(seed) + 1000003 * i); rng.shuffle(others); chosen = others[:k - 1]
        elif mode == 'length':
            if lengths is None: raise ValueError('length galleries require valid_len_t')
            chosen = sorted(others, key=lambda j: (abs(int(lengths[j]) - int(lengths[i])), int(rows[j]), j))[:k - 1]
        elif mode == 'lexical':
            wi = word_sets[i]
            def jac(j):
                wj = word_sets[j]
                if not wi or not wj: return 0.0
                return len(wi & wj) / max(len(wi | wj), 1)
            chosen = sorted(others, key=lambda j: (-jac(j), int(rows[j]), j))[:k - 1]
        elif mode == 'teacher_cross': sim = cross[i] if direction == 'i2t' else cross[:, i]; chosen = sorted(others, key=lambda j: (-float(sim[j]), int(rows[j]), j))[:k - 1]
        else: sim = visual[i]; chosen = sorted(others, key=lambda j: (-float(sim[j]), int(rows[j]), j))[:k - 1]
        galleries.append([i, *chosen])
    return galleries
def hard_rank_matrices(scores): import torch; s = scores.double(); n, k = s.shape; greater = (s[:, None, :] > s[:, :, None]).sum(dim=2); equal = (s[:, None, :] == s[:, :, None]).sum(dim=2); avg_rank = greater + (equal + 1.0) / 2.0; rr = 1.0 / avg_rank; is_max = greater == 0; top1 = torch.where(is_max, 1.0 / equal.clamp_min(1.0), torch.zeros_like(s)); return (rr, top1)
def _hard_candidate_metrics(scores, reps=2000, seed=470470, bootstrap=2000, bootstrap_seed=470471):
    import torch; rr, top1 = hard_rank_matrices(scores); n, k = rr.shape; obs_rr = rr[:, 0]; obs_top1 = top1[:, 0]; null_rr = rr.mean(dim=1); null_top1 = top1.mean(dim=1); g = torch.Generator().manual_seed(int(seed)); pseudo = torch.randint(0, k, (int(reps), n), generator=g); row_ids = torch.arange(n).view(1, n); mc_rr = rr[row_ids, pseudo].mean(dim=1); mc_top1 = top1[row_ids, pseudo].mean(dim=1); obs = float(obs_rr.mean()); null_mean = float(null_rr.mean()); p_rr = float((1 + int((mc_rr >= obs).sum())) / (int(reps) + 1)); p_top1 = float((1 + int((mc_top1 >= float(obs_top1.mean())).sum())) / (int(reps) + 1))
    def boot(values):
        if bootstrap <= 0: return None
        gen = torch.Generator().manual_seed(int(bootstrap_seed)); idx = torch.randint(0, n, (int(bootstrap), n), generator=gen); means = values[idx].mean(dim=1); return [float(means.quantile(0.025)), float(means.quantile(0.975))]
    return {'n': n, 'k': k, 'mrr': obs, 'mrr_exact_null_mean': null_mean, 'mrr_ratio_over_null': obs / max(null_mean, 1e-15), 'mrr_null_q95': float(mc_rr.quantile(0.95)), 'mrr_permutation_p': p_rr, 'mrr_row_bootstrap_ci95': boot(obs_rr), 'top1': float(obs_top1.mean()), 'top1_exact_null_mean': float(null_top1.mean()), 'top1_ratio_over_null': float(obs_top1.mean()) / max(float(null_top1.mean()), 1e-15), 'top1_null_q95': float(mc_top1.quantile(0.95)), 'top1_permutation_p': p_top1, 'top1_row_bootstrap_ci95': boot(obs_top1), '_row_rr': obs_rr, '_row_top1': obs_top1}
@command('hard_candidates')
def _hard_candidates(argv=None):
    import hashlib; import json; from pathlib import Path; import numpy as np; import torch; import torch.nn.functional as F; ap = argparse.ArgumentParser(prog='dev/probe.py hard_candidates'); ap.add_argument('--features', required=True, help='pooled .pt 或 .npz'); ap.add_argument('--rows-file', default='', help='NPZ 无 rows 时的全局行号文件'); ap.add_argument('--row-slice', default='', help='例如 256:472，作用于特征和 rows'); ap.add_argument('--captions', required=True, help='含 row/caption 的 JSONL'); ap.add_argument('--view', action='append', required=True, help='name:image_key:text_key，可重复；如 student:mean_i:mean_t'); ap.add_argument('--mode', default='random,length,lexical,teacher_cross,teacher_visual'); ap.add_argument('--k', type=int, default=32); ap.add_argument('--centering', choices=('eval', 'raw'), default='eval'); ap.add_argument('--permutations', type=int, default=2000); ap.add_argument('--bootstrap', type=int, default=2000); ap.add_argument('--seed', type=int, default=470); ap.add_argument('--output', required=True); args = ap.parse_args(argv); path = Path(args.features)
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=True) as z: blob = {k: z[k] for k in z.files}
    else: blob = torch.load(path, map_location='cpu', weights_only=False)
    rows = None
    if 'rows' in blob: rows = [int(v) for v in blob['rows']]
    elif args.rows_file: rows = [int(x) for x in Path(args.rows_file).read_text().split() if x.strip()]
    if rows is None: raise SystemExit("需要 blob['rows'] 或 --rows-file")
    sl = slice(None)
    if args.row_slice: a, b = args.row_slice.split(':', 1); sl = slice(int(a or 0), int(b) if b else None)
    rows = rows[sl]; captions = {}
    for line in Path(args.captions).read_text(encoding='utf-8').splitlines():
        if line.strip(): rec = json.loads(line); captions[int(rec['row'])] = str(rec.get('caption') or '')
    lengths = None
    if 'valid_len_t' in blob: lengths = torch.as_tensor(blob['valid_len_t']).reshape(-1)[sl].tolist()
    def tensor(key):
        if key not in blob: raise SystemExit(f'缺少特征键 {key}; 可用键={list(blob)}')
        value = torch.as_tensor(blob[key]).float()[sl]
        if value.ndim != 2 or value.size(0) != len(rows): raise SystemExit(f'{key} 形状/行数不合法：{tuple(value.shape)}, rows={len(rows)}')
        return value
    teacher_i, teacher_t = (tensor('p_i'), tensor('p_t')); modes = [m.strip() for m in args.mode.split(',') if m.strip()]; views = []
    for spec in args.view:
        parts = spec.split(':')
        if len(parts) != 3: raise SystemExit(f'--view 必须为 name:image_key:text_key，收到 {spec}')
        name, ik, tk = parts; views.append((name, tensor(ik), tensor(tk)))
    def sha256():
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
        return h.hexdigest()
    report = {'schema': 'jepa-hard-candidate-audit/v1', 'features': str(path.resolve()), 'features_sha256': sha256(), 'row_slice': args.row_slice or 'all', 'rows': rows, 'n': len(rows), 'k': int(args.k), 'centering': args.centering, 'candidate_seed': int(args.seed), 'mc_seed': 470470, 'bootstrap_seed': 470471, 'boundary': 'Teacher-selected galleries are difficult/nuisance candidates, not verified semantic negatives. Row bootstrap does not cover scene clusters, training seeds or gallery-composition uncertainty.', 'galleries': {}, 'results': {}}
    for mode in modes:
        for direction in ('i2t', 't2i'):
            g = hard_candidate_galleries(rows, captions, lengths, teacher_i, teacher_t, mode, direction, args.k, args.seed); report['galleries'][f'{mode}:{direction}'] = g; word_cache = {}
            def row_words(j):
                if j not in word_cache: text = str(captions.get(int(rows[j]), '')).lower(); word_cache[j] = set(text.replace('.', ' ').replace(',', ' ').split())
                return word_cache[j]
            lex_scores, len_scores = ([], [])
            for i, candidates in enumerate(g):
                wi = row_words(i); lex_row, len_row = ([], [])
                for j in candidates:
                    wj = row_words(j); lex_row.append(len(wi & wj) / max(len(wi | wj), 1) if wi and wj else 0.0)
                    if lengths is not None: len_row.append(-abs(int(lengths[j]) - int(lengths[i])))
                lex_scores.append(lex_row)
                if lengths is not None: len_scores.append(len_row)
            baseline_block = {'__interpretation__': 'TAUTOLOGICAL_ORACLE_BY_CONSTRUCTION: own caption is identical to itself and own length difference is zero; not a competitor baseline'}
            for bname, bscores in (('own_caption_jaccard_oracle', lex_scores), ('own_length_oracle', len_scores)):
                if not bscores: continue
                bm = _hard_candidate_metrics(torch.tensor(bscores, dtype=torch.float64), reps=args.permutations, bootstrap=0); bm.pop('_row_rr', None); bm.pop('_row_top1', None); baseline_block[bname] = bm
            report.setdefault('construction_rule_scores', {})[f'{mode}:{direction}'] = baseline_block
            for name, xi, xt in views:
                q, k = (xi, xt) if direction == 'i2t' else (xt, xi)
                if args.centering == 'eval': q = q - q.mean(0, keepdim=True); k = k - k.mean(0, keepdim=True)
                qn, kn = (F.normalize(q.double(), dim=1), F.normalize(k.double(), dim=1)); scores = torch.stack([qn[i] @ kn[torch.tensor(g[i], dtype=torch.long)].t() for i in range(len(rows))]); metrics = _hard_candidate_metrics(scores, reps=args.permutations, bootstrap=args.bootstrap); row_rr = metrics.pop('_row_rr').tolist(); row_top1 = metrics.pop('_row_top1').tolist(); metrics['row_mrr'] = row_rr; metrics['row_top1_credit'] = row_top1; key = f'{name}:{mode}:{direction}'; report['results'][key] = metrics; print(f"{key:42s} MRR {metrics['mrr']:.4f} null {metrics['mrr_exact_null_mean']:.4f} x{metrics['mrr_ratio_over_null']:.2f} p={metrics['mrr_permutation_p']:.4f} top1 {metrics['top1']:.3f}")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8'); print(f'[done] {out}'); return 0
_hard_candidates.__doc__ = '固定 K 候选画廊的长度/词汇/教师难负例与精确金标置换审计。'
@command('frame_ratio')
def _frame_ratio(argv=None):
    import json; from pathlib import Path; import torch; ap = argparse.ArgumentParser(prog='dev/probe.py frame_ratio'); ap.add_argument('--fit-features', required=True, help='fit 导出 .pt（需含 image_pool/text_pool 与各 stage 均值）'); ap.add_argument('--eval-features', required=True, help='eval 导出 .pt（键同上）'); ap.add_argument('--stages', default='frontend,precore,final'); ap.add_argument('--rows', type=int, default=352, help='拟合行数（默认 352 = warmup96/refit64 下 100 步的末次拟合行数）'); ap.add_argument('--ridge', type=float, default=0.001, help='相对岭系数'); ap.add_argument('--teacher-image-key', default='image_pool'); ap.add_argument('--teacher-text-key', default='text_pool'); ap.add_argument('--output', required=True); args = ap.parse_args(argv); from dev.common.retrieval_geometry import retrieval_metrics; torch.set_num_threads(4); fit = torch.load(args.fit_features, map_location='cpu', weights_only=False); eva = torch.load(args.eval_features, map_location='cpu', weights_only=False)
    def top1(pred, lib): p = torch.nn.functional.normalize(pred.float(), dim=1); q = torch.nn.functional.normalize(lib.float(), dim=1); m = retrieval_metrics(p @ q.t(), include_ranks=False); return {'i2t_top1': round(float(m['i2t']['top1']), 4), 't2i_top1': round(float(m['t2i']['top1']), 4), 'chance_top1': round(float(m['chance_top1']), 5)}
    def fit_ridge(x, y, lam): xtx = x.t() @ x; eye = torch.eye(xtx.size(0), dtype=xtx.dtype); w = torch.linalg.solve(xtx + lam * eye, x.t() @ y); res = x @ w - y; obj = float((res * res).sum() + lam * (w * w).sum()); return (w, obj)
    ti_k, tt_k = (args.teacher_image_key, args.teacher_text_key)
    for k in (ti_k, tt_k):
        if k not in fit or k not in eva: raise SystemExit(f'缺教师键 {k}（先导出 --with-teacher-pool）')
    Ti, Tt = (fit[ti_k].float(), fit[tt_k].float()); Yie, Yte = (eva[ti_k].float(), eva[tt_k].float()); report = {'rows': int(args.rows), 'ridge': float(args.ridge), 'stages': {}}; print(f"{'stage':12s} {'d_in':>5s} | {'image per':>9s} {'shared':>7s} {'ratio':>5s} | {'text per':>8s} {'shared':>7s} {'ratio':>5s} {'gap_rel':>8s}", flush=True)
    for stage in [s.strip() for s in str(args.stages).split(',') if s.strip()]:
        ki, kt = (f'image_{stage}_mean', f'text_{stage}_mean')
        if ki not in fit or kt not in fit or ki not in eva or (kt not in eva): report['stages'][stage] = {'missing': [k for k in (ki, kt) if k not in fit or k not in eva]}; print(f'{stage:12s} 缺键，跳过', flush=True); continue
        n = min(int(args.rows), fit[ki].size(0), fit[kt].size(0)); Xi, Xt = (fit[ki][:n].float(), fit[kt][:n].float()); Yi, Yt = (Ti[:n], Tt[:n]); Xie, Xte = (eva[ki].float(), eva[kt].float()); xall = torch.cat([Xi, Xt]); lam = float(args.ridge) * float((xall.t() @ xall).diagonal().mean()); wi, fi = fit_ridge(Xi, Yi, lam); wt, ft = fit_ridge(Xt, Yt, lam); ws, fsh = fit_ridge(xall, torch.cat([Yi, Yt]), lam); gap = fsh - (fi + ft); gap_rel = gap / max(fi + ft, 1e-12); per_i, per_t = (top1(Xie @ wi, Yte), top1(Xte @ wt, Yie)); sh_i, sh_t = (top1(Xie @ ws, Yte), top1(Xte @ ws, Yie)); cross_t = top1(Xte @ wi, Yie); best = lambda cell: max(cell['i2t_top1'], cell['t2i_top1']); ri = best(sh_i) / max(best(per_i), 1e-09); rt = best(sh_t) / max(best(per_t), 1e-09)
        def ceiling(x, t): q = torch.linalg.qr(x.float()).Q; res = float(((t - q @ (q.t() @ t)) ** 2).sum()); tot = float((t ** 2).sum()); k = min(x.size(1), t.size(0)); s = torch.linalg.svdvals(t.float()); floor = float((s ** 2).sum() - (s[:k] ** 2).sum()); return (round(res / max(tot, 1e-12), 4), round(floor / max(tot, 1e-12), 4) if k < t.size(0) else None)
        ci, ct = (ceiling(Xi, Yi), ceiling(Xt, Yt)); report['stages'][stage] = {'d_in': int(Xi.size(1)), 'rows_used': int(n), 'lambda': lam, 'image_per_modality': per_i, 'image_shared': sh_i, 'text_per_modality': per_t, 'text_shared': sh_t, 'ratio_image': round(ri, 3), 'ratio_text': round(rt, 3), 'cross_use_text_on_image_frame': cross_t, 'ls_obj_per_image': round(fi, 4), 'ls_obj_per_text': round(ft, 4), 'ls_obj_shared': round(fsh, 4), 'ls_gap': round(gap, 4), 'ls_gap_rel': round(gap_rel, 4), 'proj_resid_rel_image': ci[0], 'ey_floor_rel_image': ci[1], 'proj_resid_rel_text': ct[0], 'ey_floor_rel_text': ct[1], 'ceiling_ratio_image': round(ci[0] / ci[1], 2) if ci[1] else None, 'ceiling_ratio_text': round(ct[0] / ct[1], 2) if ct[1] else None}; print(f"{stage:12s} {Xi.size(1):5d} | {best(per_i):9.4f} {best(sh_i):7.4f} {ri:5.2f} | {best(per_t):8.4f} {best(sh_t):7.4f} {rt:5.2f} {gap_rel:8.3f} | 天花板 image {ci[0]:.3f}/{(ci[1] if ci[1] else float('nan')):.3f} text {ct[0]:.3f}/{(ct[1] if ct[1] else float('nan')):.3f}", flush=True)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8'); print(f'[done] {out}'); return 0
_frame_ratio.__doc__ = '"共同帧 / 每模态帧"比值：两个模态的线性畸变有多不同（只读）。\n\n    对每个 stage（如 frontend/precore/final）分别做：\n      per  —— 各模态一个闭式岭帧 W_img、W_txt（学生 pooled → 教师 pooler），\n               用教师**另一模态**做库读跨模态检索；\n      shared —— 一个 W 同时拟合两模态行（两模态被迫共用同一线性帧）；\n      ratio —— shared / per（= 1 表示"一个共同线性帧就够"，即两模态在 Z 里线性同向）。\n    另给 cross_use（text 行用 W_img 读出）作为"错配即 chance"的对照，以及**帧缺口**\n    `ls_gap = min f_sh − (f_i + f_t)` 与归一化 `ls_gap_rel`（§2.2.161；三个拟合共用同一 λ）。\n    注意 `ls_gap_rel` 随 λ、d、n 变化，只能同 stage / 同 d / 同 λ 做前后对比。\n    还报**读出天花板**（§2.2.162）：`proj_resid_rel_*`（col(X) 的投影残差占目标能量）、\n    `ey_floor_rel_*`（任意秩 ≤ d 线性码的 Eckart–Young 下界）与 `ceiling_ratio_*`；\n    `d ≥ n` 时下界为 0（可插值），比值记 None。\n\n    输入是 `dev/export_eval_pooled_features.py` 导出的 eval/fit 特征（含\n    `image_pool`/`text_pool` 教师池与 `image_<stage>_mean`/`text_<stage>_mean`）。\n    '
@command('gram_mismatch')
def _gram_mismatch(argv=None):
    import json; from pathlib import Path; import torch; import torch.nn.functional as F; ap = argparse.ArgumentParser(prog='dev/probe.py gram_mismatch'); ap.add_argument('--features', required=True, help='导出 .pt（需含教师池 image_pool/text_pool 与各 stage 均值）'); ap.add_argument('--stages', default='frontend_mean,precore_mean,final_mean', help='stage 后缀列表；对应键为 image_<stage>/text_<stage>'); ap.add_argument('--teacher-image-key', default='image_pool'); ap.add_argument('--teacher-text-key', default='text_pool'); ap.add_argument('--row-norm-eps', type=float, default=0.001, help='与训练同口径：两侧范数低于该值的行整体剔除'); ap.add_argument('--max-rows', type=int, default=0, help='只用前 N 行（0=全部）；用于控制 n² Gram 的内存'); ap.add_argument('--output', required=True); args = ap.parse_args(argv); torch.set_num_threads(4); blob = torch.load(args.features, map_location='cpu', weights_only=False)
    def _unit(x): x = x.float(); return F.normalize(x, dim=1, eps=1e-06)
    def _block(a, b): return float((_unit(a) @ _unit(b).t()).mean())
    def _cross_stats(a, b): c = _unit(a) @ _unit(b).t(); n = c.size(0); off = ~torch.eye(n, dtype=torch.bool); paired = c.diagonal(); return {'mean_all': float(c.mean()), 'mean_paired': float(paired.mean()), 'sd_paired': float(paired.std()), 'mean_off': float(c[off].mean()), 'sd_off': float(c[off].std()), 'margin': float(paired.mean() - c[off].mean())}
    def _pair_stats(z, t, name):
        zn, tn = (z.norm(dim=1), t.norm(dim=1)); keep = (zn > args.row_norm_eps) & (tn > args.row_norm_eps); keep &= torch.isfinite(zn) & torch.isfinite(tn); idx = keep.nonzero(as_tuple=False).flatten(); z, t = (z[idx], t[idx]); n = int(z.size(0))
        if n < 3: return {'valid': False, 'n': n, 'd': int(z.size(1))}
        gz = _unit(z) @ _unit(z).t(); gt = _unit(t) @ _unit(t).t(); off = ~torch.eye(n, dtype=torch.bool); diff = (gz - gt) ** 2; l_rel = float(diff[off].mean()); collapse = float(((1.0 - gt) ** 2)[off].mean()); return {'valid': True, 'n': n, 'd': int(z.size(1)), 'dropped': int(keep.numel() - n), 'l_rel': l_rel, 'teacher_within_mean': float(gt[off].mean()), 'student_within_mean': float(gz[off].mean()), 'collapse_penalty': collapse, 'ratio': l_rel / collapse if collapse > 0 else None, 'teacher_within_sd': float(gt[off].std()), 'student_within_sd': float(gz[off].std())}
    report = {'schema': 'gram-mismatch/v1', 'args': vars(args), 'stages': {}}; ti, tt = (blob[args.teacher_image_key].float(), blob[args.teacher_text_key].float()); n_rows = ti.size(0)
    if args.max_rows: n_rows = min(n_rows, int(args.max_rows))
    ti, tt = (ti[:n_rows], tt[:n_rows]); tc = _cross_stats(ti, tt); report['teacher_cross'] = {'n': n_rows, **tc, 'student_note': '跨模态块：mean_all=共模，margin=配对信号（检索依赖量）'}
    for stage in [s.strip() for s in args.stages.split(',') if s.strip()]:
        ki, kt = (f'image_{stage}', f'text_{stage}')
        if ki not in blob or kt not in blob: continue
        zi = blob[ki].float()[:n_rows]; zt = blob[kt].float()[:n_rows]; entry = {'image': _pair_stats(zi, ti, 'image'), 'text': _pair_stats(zt, tt, 'text'), 'cross': {'student': _cross_stats(zi, zt), 'teacher': tc}}; _cz = _unit(zi) @ _unit(zt).t(); _ct = _unit(ti) @ _unit(tt).t(); entry['cross']['l_rel'] = float(((_cz - _ct) ** 2).mean()); entry['joint_l_rel'] = (entry['image'].get('l_rel', 0.0) + entry['text'].get('l_rel', 0.0) + entry['cross']['l_rel']) / 3.0; report['stages'][stage] = entry; ii, ss = (entry['image'], entry['text']); cz = entry['cross']['student']; print(f"{stage:16s} d={ii.get('d')}/{ss.get('d')} | L_rel img {ii.get('l_rel', float('nan')):.4f} txt {ss.get('l_rel', float('nan')):.4f} | ratio img {(ii.get('ratio') if ii.get('ratio') is None else round(ii['ratio'], 3))} txt {(ss.get('ratio') if ss.get('ratio') is None else round(ss['ratio'], 3))} | cross all {cz['mean_all']:+.4f} paired {cz['mean_paired']:+.4f} off {cz['mean_off']:+.4f} margin {cz['margin']:+.4f} (teacher margin {tc['margin']:+.4f})", flush=True)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8'); print(f'[done] {out}'); return 0
_gram_mismatch.__doc__ = '成对余弦 Gram 失配：学生各 stage 的行间几何与教师差多远（§2.2.159 同口径，只读）。\n\n    训练项 `L_rel`（`model/relational_metric.py`）匹配的是**单位范数 Gram**：\n\n        L_rel = mean_{i, j≠i} ( <z_i,z_j>/|z_i||z_j| - <t_i,t_j>/|t_i||t_j| )²\n\n    本探针在导出的特征上算同一个量（逐模态计算，与训练一致），并额外给出跨模态块\n    （检索真正依赖的部分）。同时报**塌缩罚** `mean (1-g_t)²`：把学生行全塌缩成同一行时的\n    损失值，故 `ratio = L_rel / collapse_penalty` 是 0–1 的归一化失配（0 = 完美，1 = 与全塌缩\n    一样差）。这样不同 stage 的行数/维数/尺度都能横向比。\n\n    典型用途：定位"共享主干是帮助还是破坏"——同一 ckpt 的 frontend / precore / final\n    三个阶段分别在哪个 stage 上 Gram 失配最小。\n\n    输入是 `dev/export_eval_pooled_features.py` 的导出（需 `image_pool`/`text_pool`）。\n    '
@command('consumer_exposure')
def _consumer_exposure(argv=None):
    import json; from pathlib import Path; ap = argparse.ArgumentParser(prog='dev/probe.py consumer_exposure'); ap.add_argument('--clean', required=True, help='clean 臂 JSON 记录'); ap.add_argument('--perturbed', action='append', required=True, metavar='NAME=PATH', help='扰动臂；可重复，例如 shuffle=q_shuffle.json'); ap.add_argument('--value-key', default='value'); ap.add_argument('--unit-key', default='unit'); ap.add_argument('--row-key', default='key'); ap.add_argument('--bootstrap', choices=('unit', 'row'), default='unit'); ap.add_argument('--replicates', type=int, default=10000); ap.add_argument('--seed', type=int, default=20261216); ap.add_argument('--confidence', type=float, default=0.95); ap.add_argument('--include-rows', action='store_true', help='在 JSON 中保留逐行 clean/perturbed/difference'); ap.add_argument('--output', required=True); args = ap.parse_args(argv); from dev.common.consumer_exposure import compare_arms, load_arm_rows, paired_differences
    def load(path): return load_arm_rows(path, value_key=args.value_key, unit_key=args.unit_key, row_key=args.row_key)
    clean = load(args.clean); report = {'schema': 'consumer-exposure-report/v1', 'inputs': {'clean': args.clean, 'perturbed': [item.split('=', 1)[-1] for item in args.perturbed]}, 'value_key': args.value_key, 'unit_key': args.unit_key, 'row_key': args.row_key, 'comparisons': {}}; print(f"{'comparison':28s} {'rows':>5s} {'units':>6s} {'delta':>11s} {'rel':>9s} {'95% CI (perturbed-clean)':>30s}")
    for spec in args.perturbed:
        if '=' not in spec: raise SystemExit('--perturbed 必须为 NAME=PATH')
        name, path = spec.split('=', 1)
        if not name: raise SystemExit('扰动臂 NAME 不得为空')
        perturbed = load(path); result = compare_arms(clean, perturbed, replicates=args.replicates, seed=args.seed, bootstrap=args.bootstrap, confidence=args.confidence)
        if args.include_rows: result['rows'] = paired_differences(clean, perturbed)
        report['comparisons'][name] = result; rel = result['relative_difference_to_clean']; ci = result.get('ci95') or result.get('ci'); ci_text = 'None' if ci is None else f'[{ci[0]:+.6g},{ci[1]:+.6g}]'; rel_text = 'None' if rel is None else f'{rel:+.3%}'; print(f"{name[:28]:28s} {result['n_rows']:5d} {result['n_units']:6d} {result['mean_difference']:+11.6g} {rel_text:>9s} {ci_text:>30s}")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + '\n', encoding='utf-8'); print(f'[done] {out}'); return 0
_consumer_exposure.__doc__ = '配对 clean/perturbed 逐行指标：按 episode/序列等整组 bootstrap 审计消费必要性。\n\n    输入 JSON 为记录列表，或含 ``rows`` 列表的对象；每条记录至少有 ``unit``、\n    ``key``、``value``。``key`` 是 unit 内的单元格身份（可用数组/对象），两臂\n    必须完全一致；value 约定越低越好。``--perturbed NAME=PATH`` 可重复。\n\n    该入口只做通用统计，不连接模型、不绑定某个实验的 JSON 结构。C 系列或\n    其他原始产物先由一次性适配器展平为上述记录；适配器放 /tmp 或实验目录。\n    区间只覆盖固定评测行与重采样单位，不是独立 seed/总体泛化证据，也不证明\n    互信息、语义或因果动作。\n    '
@command('trajectory_budget')
def _trajectory_budget(argv=None):
    import json; from pathlib import Path; from dev.common.trajectory_budget import run_audit, self_check; ap = argparse.ArgumentParser(prog='dev/probe.py trajectory_budget'); ap.add_argument('--ckpt', help='任意兼容 JEPA checkpoint；self-check 时可省略'); ap.add_argument('--eval-pt', help='eval_fixed_*.pt；self-check 时可省略'); ap.add_argument('--output', help='逐样本 JSON 输出'); ap.add_argument('--samples', type=int, default=32); ap.add_argument('--skip', type=int, default=0); ap.add_argument('--k', type=int, default=4, help='每个 Nf 的同源候选数'); ap.add_argument('--steps-list', default='1,2,4,8'); ap.add_argument('--solver', choices=('euler', 'midpoint', 'heun'), default='euler'); ap.add_argument('--reference-steps', type=int, default=32); ap.add_argument('--reference-samples', type=int, default=4); ap.add_argument('--bootstrap', type=int, default=2000); ap.add_argument('--seed', type=int, default=123); ap.add_argument('--device', default='cuda'); ap.add_argument('--include-shuffled', action='store_true'); ap.add_argument('--use-projection', action='store_true', help='启用现有软投影；满秩 head 时它通常为恒等'); ap.add_argument('--all-valid-targets', action='store_true'); ap.add_argument('--self-check', action='store_true', help='运行 V6 已知代数阳性对照，不需要 ckpt/数据'); ap.add_argument('--resume', action='store_true', help='从 --output 的逐行 checkpoint 复用已完成查询（协议必须一致）'); ap.add_argument('--nonlinear-metric', action='store_true', help='对前 --nonlinear-samples 行记录 decoder hidden 方向速度（昂贵）'); ap.add_argument('--nonlinear-samples', type=int, default=4); ap.add_argument('--fm-t', default='0.1,0.5,0.9', help='V7 条件残差的时间点，逗号分隔；各条件共享同一 z0 抽样'); ap.add_argument('--no-reinit-control', dest='reinit_control', action='store_false', help='跳过 V7-2 velocity 随机重初始化对照（默认在第 1 行执行一次）'); ap.set_defaults(reinit_control=True); args = ap.parse_args(argv)
    if args.self_check:
        result = self_check(); text = json.dumps(result, ensure_ascii=False, indent=1); print(text)
        if args.output: out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
        return 0
    if not args.ckpt or not args.eval_pt: ap.error('真实审计需要 --ckpt 与 --eval-pt；或使用 --self-check')
    if args.samples <= 0 or args.k <= 0: ap.error('samples/k 必须为正')
    result = run_audit(args); text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    if args.output: out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8'); print(f'[done] {out}')
    s = result['summary']; print(json.dumps({'n_rows': s['n_rows'], 'depths': {nf: {'own_mean_ce': d['own_mean_ce']['mean'], 'l2_vs_lg_benefit': d['l2_vs_lg_benefit']['benefit_mean'], 'same_index_rate': d['l2_lg_same_index_rate']} for nf, d in s['depths'].items()}}, ensure_ascii=False, indent=1)); return 0
_trajectory_budget.__doc__ = 'S1/S2 轨迹预算只读审计：Nf 收敛、常数拉回路径长度、同候选选择分解、V7 条件残差与来源门禁。'
@command('lipschitz_c0')
def _lipschitz_c0(argv=None):
    import json; ap = argparse.ArgumentParser(prog='dev/probe.py lipschitz_c0'); ap.add_argument('--ckpt', required=True, help='任意兼容 JEPA checkpoint'); ap.add_argument('--eval-pt', required=True, help='含 images/text_ids 的 eval .pt；图像 uint8 自动 /255'); ap.add_argument('--output', required=True, help='JSON 结果（本机记录）'); ap.add_argument('--samples', type=int, default=8); ap.add_argument('--jvp-samples', type=int, default=2); ap.add_argument('--jvp-steps', type=int, default=10); ap.add_argument('--jvp-tolerance', type=float, default=0.0001); ap.add_argument('--input-scale', type=float, default=0.001, help='图像高斯扰动相对输入 RMS 的比例'); ap.add_argument('--latent-scale', type=float, default=0.001, help='Z 高斯扰动相对有效 Z RMS 的比例'); ap.add_argument('--text-replace-frac', type=float, default=0.1); ap.add_argument('--text-reencode', action='store_true', help='额外测 argmax token→文本 encoder 的离散两点差'); ap.add_argument('--soft-cycle', action='store_true', help='额外测 softmax token embedding 连续闭环（仅 patch 文本前端）'); ap.add_argument('--save-rows', action='store_true'); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--device', default='cuda' if __import__('torch').cuda.is_available() else 'cpu'); args = ap.parse_args(argv)
    if args.samples <= 0: ap.error('--samples 必须为正')
    if args.jvp_steps < 0 or args.jvp_samples < 0: ap.error('JVP 参数不能为负')
    if args.input_scale < 0 or args.latent_scale < 0: ap.error('扰动尺度不能为负')
    from dev.common.lipschitz_c0 import run_audit; result = run_audit(args); print(json.dumps({'status': result['status'], 'samples': result['samples'], 'summary': {k: {'pair_l2_max': v['pair_l2']['max'], 'pair_l2_median': v['pair_l2']['median']} for k, v in result['summary'].items()}, 'jvp': result['jvp'], 'output': args.output}, ensure_ascii=False, indent=2)); return 0
_lipschitz_c0.__doc__ = 'C0 经验 Lipschitz 两点/JVP 标定；只给下界与近似，不认证 q<1。'
@command('pooled_geometry')
def _pooled_geometry(argv=None):
    import json; from pathlib import Path; import torch; ap = argparse.ArgumentParser(prog='dev/probe.py pooled_geometry'); ap.add_argument('--features', action='append', required=True, help='name:path.npz|name=path.pt（可重复；每个臂一份特征导出）'); ap.add_argument('--sides', default='image,text'); ap.add_argument('--image-key', default='image_final_mean'); ap.add_argument('--text-key', default='text_final_mean'); ap.add_argument('--out', default=''); args = ap.parse_args(argv); from dev.common.ckpt import load_any_blob; from dev.common.stats import representation_geometry
    sides = tuple((s.strip() for s in args.sides.split(',') if s.strip())); keys = {'image': args.image_key, 'text': args.text_key}; result = {'protocol': {'sides': sides, 'keys': keys}, 'arms': {}, 'boundary': 'PR/d/rank99/excitation are spectrum-shape readouts, not standalone collapse-health or anti-collapse gate improvements'}
    def geometry_of(path, sides, keys):
        blob = load_any_blob(path)
        if not isinstance(blob, dict): raise SystemExit(f'{path} 不是特征字典（得到 {type(blob).__name__}）')
        out = {}
        for side in sides:
            key = keys[side]
            if key not in blob: raise SystemExit(f'{path} 缺少 {key}（可用键：{sorted(map(str, blob.keys()))}）')
            x = blob[key].detach().double() if torch.is_tensor(blob[key]) else torch.as_tensor(blob[key]).double()
            out[side] = representation_geometry(x)
        return out
    print(f"{'arm':18s} " + ' '.join(f'{s[:3]} exc/PRd/top1/rank99/mshare' for s in sides))
    for spec in args.features:
        sep = ':' if ':' in spec else '=' if '=' in spec else ''
        if not sep: raise SystemExit(f'--features 需要 name:path，收到 {spec}')
        name, path = spec.split(sep, 1); g = geometry_of(Path(path), sides, keys); result['arms'][name] = g; cells = []
        for s in sides:
            v = g[s]; cells.append(f"{v.get('score', float('nan')):.3f}/{v.get('pr_over_d', float('nan')):.3f}/{v.get('top1_energy', float('nan')):.3f}/{v.get('rank99')}/{v.get('mean_norm_sq_over_energy', float('nan')):.3f}")
        print(f'{name:18s} ' + ' '.join(cells))
    if args.out: out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return 0
_pooled_geometry.__doc__ = '任意特征导出（npz/pt）的多臂逐模态 PR/excitation/top1/rank99/mean-share 谱形状几何审计；PR/rank99 不单独作塌缩健康或反塌缩门禁。'
@command('ce_triple')
def _ce_triple(argv=None):
    import json; from pathlib import Path; ap = argparse.ArgumentParser(prog='dev/probe.py ce_triple'); ap.add_argument('--spec', default='', help='反例三元组 spec JSON（schema=ce-triple-spec/v1）；--self-test 时可省略'); ap.add_argument('--features', default='', help='可选特征 bundle .pt/.npz（含 image/text 行或 tokens）'); ap.add_argument('--ckpt', default='', help='可选 JEPA checkpoint；用于 A 台账检查与特征抽取'); ap.add_argument('--preset', default='', help='可选预设（如 tiny，用于无 ckpt CPU 冒烟）'); ap.add_argument('--eval-pt', default='', help='可选固定 eval .pt（与 --ckpt 联用；缺省且给了 preset 时用合成 batch）'); ap.add_argument('--samples', type=int, default=32); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--device', default='cpu'); ap.add_argument('--output', default='', help='可选 JSON 报告输出（缺省仅打印摘要）'); ap.add_argument('--strict-exit', action='store_true', help='按 verdict 返回非零码（2=PROBE, 3=BLOCK）；默认 advisory 模式恒返 0，不阻断路线'); ap.add_argument('--self-test', action='store_true', help='运行合成 PASS/PROBE/BLOCK 自检，无需外部文件'); args = ap.parse_args(argv); import torch as _torch; _torch.set_num_threads(min(4, _torch.get_num_threads())); from dev.common import ce_triple
    if args.self_test:
        result = ce_triple.self_test(int(args.seed)); text = json.dumps(result, ensure_ascii=False, indent=2); print(text)
        if args.output: out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
        return 0 if result['ok'] else 1
    if not args.spec: ap.error('需要 --spec（或 --self-test）')
    spec_path = Path(args.spec); spec = ce_triple.load_spec(spec_path); report = ce_triple.run_check(spec, features=args.features or None, ckpt=args.ckpt or None, preset=args.preset or None, eval_pt=args.eval_pt or None, samples=int(args.samples), seed=int(args.seed), device=args.device, spec_path=str(spec_path)); text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output: out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
    summary = ce_triple.summarize_report(report); summary['output'] = args.output or None; print(json.dumps(summary, ensure_ascii=False, indent=2)); return {'PASS': 0, 'PROBE': 2, 'BLOCK': 3}.get(report['verdict'], 3) if args.strict_exit else 0
_ce_triple.__doc__ = '反例三元组 (A, θ_bad, M) 推荐提前判别（advisory，非强制）：前提台账、退化见证、门禁负见证；默认恒返 0，--strict-exit 才按 PASS/PROBE/BLOCK 返 0/2/3。'
@command('psco_diag')
def _psco_diag(argv=None):
    import json; from pathlib import Path; ap = argparse.ArgumentParser(prog='dev/probe.py psco_diag'); ap.add_argument('--ckpt', default='', help='任意兼容 JEPA checkpoint；--self-test 时可省略'); ap.add_argument('--z', default='', help='可选真实 Z token 文件（.pt/.npz，[B,L,d] 或 [N,d]）；缺省用合成分布'); ap.add_argument('--z-dist', choices=('iso', 'common_mode', 'low_rank'), default='iso'); ap.add_argument('--batch', type=int, default=64); ap.add_argument('--tokens', type=int, default=64); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--dtype', choices=('fp32', 'bf16'), default='fp32'); ap.add_argument('--device', default='cpu'); ap.add_argument('--self-test', action='store_true', help='运行合成小层自检，不需要 ckpt'); ap.add_argument('--output', default='', help='JSON 结果输出（本机记录）'); args = ap.parse_args(argv)
    from dev.common.psco_diag import run_cli; result = run_cli(args); text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    if args.output: out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
    if args.self_test: print(json.dumps(result, ensure_ascii=False, indent=1)); return 0 if result.get('ok') else 1
    s = result['summary']; print(json.dumps({'ckpt': result['ckpt'], 'z_source': result['z_source'], 'shape': result['shape'], 'a_h': {k: s['a_h'][k] for k in ('min', 'p0_05', 'p0_5', 'p0_95', 'max', 'frac_lt_delta_plus_0.01', 'frac_gt_upper_minus_0.01')}, 'first_step_disp': {k: s['first_step_disp'][k] for k in ('mean', 'p0_5', 'p0_95', 'psi_nontriv_eps', 'frac_below_eps')}, 'fixed_point': {k: s['fixed_point'][k] for k in ('resid_to_closed_form_rel_fp', 'closure_abs_max', 'one_step_resid_rel_z')}, 'scan_vs_sequential': s['scan_vs_sequential']}, ensure_ascii=False, indent=1)); return 0
_psco_diag.__doc__ = 'PSCO/Ψ_h 只读诊断：a_h 谱夹层分布、首步位移、闭式/迭代不动点残差、扫描-顺序误差与反塌缩指标；参数化 ckpt/Z/分布/seed/dtype。'
@command('frozen_z_bench')
def _frozen_z_bench(argv=None):
    import json; from pathlib import Path; ap = argparse.ArgumentParser(prog='dev/probe.py frozen_z_bench'); ap.add_argument('--features', action='append', default=[], help='name=path 或 name:path（可重复；export_eval_pooled_features 导出的 .pt/.npz）'); ap.add_argument('--baseline', default='', help='多臂 delta 的基线臂名；缺省第一臂'); ap.add_argument('--image-key', default='image_final_mean'); ap.add_argument('--text-key', default='text_final_mean'); ap.add_argument('--teacher-image-key', default='image_pool'); ap.add_argument('--teacher-text-key', default='text_pool'); ap.add_argument('--text-length-key', default='text_length'); ap.add_argument('--text-tokens-key', default='text_z'); ap.add_argument('--text-valid-key', default='text_valid'); ap.add_argument('--eval-pt', default='', help='可选固定 eval .pt（取 captions 做词重叠弱代理）'); ap.add_argument('--slices-json', default='', help='可选元数据切片 JSON：{"row_slices": {key: [...]}} 或直接 {key: [...]}'); ap.add_argument('--contrast', action='append', default=[], metavar='KEY:A,B', help='可选切片对比（delta = B - A，可重复）'); ap.add_argument('--csls-k', type=int, default=10, help='CSLS 邻域 k；0 关闭'); ap.add_argument('--length-bins', type=int, default=3, help='text_length 分位切片数；<2 关闭'); ap.add_argument('--frame-ks', default='16,64', help='post-hoc 帧 CCA 维度列表；空串关闭'); ap.add_argument('--frame-fit-frac', type=float, default=0.5); ap.add_argument('--frame-max-rows', type=int, default=1024); ap.add_argument('--frame-ridge', type=float, default=0.001); ap.add_argument('--slice-min-n', type=int, default=8, help='切片内检索/几何的最小行数'); ap.add_argument('--bootstrap', type=int, default=1000); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--max-rows', type=int, default=0, help='每臂最多使用前 N 行（0=全部；按 seed 随机子采样）'); ap.add_argument('--max-token-rows', type=int, default=20000); ap.add_argument('--caption-min-df', type=int, default=12); ap.add_argument('--caption-max-df', type=float, default=0.5); ap.add_argument('--caption-top-words', type=int, default=40); ap.add_argument('--external-json', action='append', default=[], metavar='NAME=PATH', help='挂接模型级探针 JSON 证据（可重复）'); ap.add_argument('--self-test', action='store_true', help='合成特征端到端自检，不需要外部文件'); ap.add_argument('--output', default=''); args = ap.parse_args(argv)
    from dev.common import frozen_z_bench
    if args.self_test:
        result = frozen_z_bench.self_test(int(args.seed)); text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False); print(text)
        if args.output: out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('ok') else 1
    if not args.features: ap.error('需要 --features name=path（或用 --self-test）')
    if not args.output: ap.error('--output 必填')
    report = frozen_z_bench.run_bench(args); text = json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
    summary = {'output': str(out), 'schema': report['schema'], 'baseline': report['summary']['baseline'], 'track_status': report['track_status'], 'arms': report['summary']['arms'], 'delta_vs_baseline': report['summary']['delta_vs_baseline'], 'geometry_interpretation': 'PR/rank/spectrum deltas are spectrum-shape changes, not collapse-health improvements', 'warnings': report['warnings']}; print(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False)); return 0
_frozen_z_bench.__doc__ = '多 track frozen-Z bench：语义检索/教师上限/caption 弱代理、几何反塌缩、长度边界、元数据切片与对比、post-hoc 帧标定、外部证据挂接（只读）。\n\n    输入是 `dev/export_eval_pooled_features.py` 导出的特征（或任意含同 N 的\n    `image_final_mean`/`text_final_mean` 的 .pt/.npz）；所有口径由参数给出，\n    不绑定 ckpt/run/维度/数据集。只做有限样本描述统计：切片对比是独立组行\n    bootstrap，不是独立 seed 或总体泛化证据；caption 词重叠只是弱语义代理；\n    post-hoc 帧是读出不是原生 Z 对齐；PR/d/rank99 是谱形状读数，不单独判塌缩健康或反塌缩门禁，几何 delta 仅表示 spectrum-shape change。模型级\n    source/decoder 消费不在这里重算，用 `--external-json` 挂接已有探针 JSON。\n    '
@command('semantic_alignment')
def _semantic_alignment(argv=None):
    import json; from pathlib import Path; import torch; ap = argparse.ArgumentParser(prog='dev/probe.py semantic_alignment')
    ap.add_argument('--features', action='append', default=[], help='sample-level 语义对齐：name=path（可重复；同 N 的 image/text 特征）')
    ap.add_argument('--pairs', action='append', default=[], help='最小对反事实：name=path（可重复；row-level pair bundle .pt/.npz）')
    ap.add_argument('--same-modal', action='append', default=[], help='同模态保留：name=path（可重复；context_final_mean/target_final_mean bundle，可选 base/decoder/可预测性分数）')
    ap.add_argument('--modality-drop', action='append', default=[], help='模态缺失干预：name=path（可重复；context/target + condition/task/modality，含 full 与 drop/mask/shuffle/zero 条件）')
    ap.add_argument('--eval-pt', default='', help='sample-level 可选 eval .pt（取 captions 做词重叠弱代理）')
    ap.add_argument('--image-key', default='image_final_mean'); ap.add_argument('--text-key', default='text_final_mean')
    ap.add_argument('--teacher-image-key', default='image_pool'); ap.add_argument('--teacher-text-key', default='text_pool')
    ap.add_argument('--text-length-key', default='text_length'); ap.add_argument('--text-tokens-key', default='text_z'); ap.add_argument('--text-valid-key', default='text_valid')
    ap.add_argument('--csls-k', type=int, default=10); ap.add_argument('--max-rows', type=int, default=0)
    ap.add_argument('--caption-min-df', type=int, default=12); ap.add_argument('--caption-max-df', type=float, default=0.5); ap.add_argument('--caption-top-words', type=int, default=40)
    ap.add_argument('--seeds', default='123,124,125', help='最小对 CCA cross-fit split seeds，逗号分隔')
    ap.add_argument('--cca-rank', type=int, default=64); ap.add_argument('--cca-lambda', type=float, default=1.0); ap.add_argument('--shared-k', type=int, default=32)
    ap.add_argument('--teacher-jl-seed', type=int, default=20261211); ap.add_argument('--jl-dim', type=int, default=0, help='teacher JL 输出维度；0 跟随 native 维度或 256')
    ap.add_argument('--text-len', type=int, default=64, help='剔除任一方 text_length>=该值的截断最小对；0 关闭')
    ap.add_argument('--bootstrap', type=int, default=2000); ap.add_argument('--contrast', action='append', default=[], metavar='A:B', help='可选类别/子类型配对对比（A:B，按图像配对，可重复）')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--self-test', action='store_true'); ap.add_argument('--output', default='')
    ap.add_argument('--strict-ckpt-check', action='store_true', help='必检模式：ckpt_check.status != pass（缺 sample-level/最小对必检类别）时返回非零')
    args = ap.parse_args(argv)
    if args.threads > 0: torch.set_num_threads(int(args.threads))
    from dev.common import semantic_alignment_probe as sap
    if args.self_test:
        result = sap.self_test(int(args.seed)); text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False); print(text)
        if args.output: out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('self_test') == 'PASS' else 1
    if not args.features and not args.pairs and not args.same_modal and not args.modality_drop: ap.error('至少需要 --features、--pairs、--same-modal 或 --modality-drop（或用 --self-test）')
    if not args.output: ap.error('--output 必填')
    report = sap.run_probe(args); text = json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
    summary = {'output': str(out), 'schema': report['schema'], 'track_status': report['track_status'], 'ckpt_check': report.get('ckpt_check')}
    sem = report.get('sample_level_semantic_alignment') or {}
    if sem.get('arms'):
        summary['sample_level_arms'] = {}
        for arm, track in sem['arms'].items():
            raw = (((track.get('variants') or {}).get('raw') or {}).get('retrieval') or {}); ceil = ((track.get('teacher_ceiling') or {}).get('retrieval') or {})
            summary['sample_level_arms'][arm] = {'mean_top1_raw': raw.get('mean_top1'), 'mean_mrr_raw': raw.get('mean_mrr'), 'teacher_ceiling_mean_top1': ceil.get('mean_top1')}
    cf = (report.get('counterfactual_alignment') or {}).get('arms') or {}
    if cf:
        summary['counterfactual_arms'] = {}
        for arm, res in cf.items():
            reps = {}
            for rep_name, rep in (res.get('representations') or {}).items():
                reps[rep_name] = {f"{row['category']}/{row['subtype']}": {k: row.get(k) for k in ('pair_change_cos', 'pair_shared_frac', 'margin_diff')} for row in (rep.get('by_subtype') or [])}
            summary['counterfactual_arms'][arm] = {'status': res.get('status'), 'n_pairs': res.get('n_pairs'), 'representations': reps}
    sm = (report.get('same_modal_alignment') or {}).get('arms') or {}
    if sm:
        summary['same_modal_arms'] = {}
        for arm, res in sm.items():
            ov = res.get('overall') or {}
            summary['same_modal_arms'][arm] = {
                'status': res.get('status'), 'n_rows': res.get('n_rows'),
                'predictability_scores_status': res.get('predictability_scores_status'),
                'readout_cos': ov.get('readout_cos'), 'readout_r2': ov.get('readout_r2'),
                'decoder_ce_delta': ov.get('decoder_ce_delta'),
            }
    if report.get('decoder_retention'):
        dr = report['decoder_retention']
        summary['decoder_retention'] = {
            'status': dr.get('status'), 'gate_status': dr.get('gate_status'),
            'direction_ok': dr.get('direction_ok'),
            'direction_positive_rate': dr.get('direction_positive_rate'),
            'missing_subtypes': dr.get('missing_subtypes'),
        }
    md = (report.get('modality_drop') or {}).get('arms') or {}
    if md:
        summary['modality_drop_arms'] = {}
        for arm, res in md.items():
            ov = res.get('overall') or {}
            summary['modality_drop_arms'][arm] = {
                'status': res.get('status'), 'gate_status': res.get('gate_status'),
                'n_rows': res.get('n_rows'), 'conditions': res.get('conditions'),
                'tasks': res.get('tasks'), 'n_contrasts': len(res.get('contrasts') or {}),
                'readout_cos': ov.get('readout_cos'), 'readout_r2': ov.get('readout_r2'),
            }
    print(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False))
    strict_ok = (report.get('ckpt_check') or {}).get('status') == 'pass'
    return 0 if (not getattr(args, 'strict_ckpt_check', False) or strict_ok) else 1
_semantic_alignment.__doc__ = '固定模型语义对齐检测（只读；每个 ckpt 必检项，合并 sample-level 语义对齐与受控最小对反事实对齐）。\n\n    ``--features name=path``：复用 ``frozen_z_bench`` 的 semantic_alignment track\n    （raw/centered/CSLS 检索、教师上限、caption 词重叠弱代理、几何反塌缩）；\n    ``--pairs name=path``：最小对 row-level 特征包，计算 pair_change_cos、\n    PCA-CCA shared/private 投影、图像-文本 margin_diff、hit/hit_drop、相对 base 的\n    change_cos，按图像 cross-fit 并做 cluster bootstrap；默认比较 native_z 与\n    teacher_jl_ln，并给出 teacher_minus_native 配对差。\n    ``--same-modal name=path``：同模态 context/target 特征包，计算 context-target\n    cos、cross-fit 岭读出、change_cos、可选 decoder CE/top1 delta 与可预测性分数；\n    ``decoder_retention`` 按 modal-private subtype 分层汇总 decoder_ce_delta /\n    decoder_top1_delta 与 direction_ok。\n    ``--modality-drop name=path``：模态缺失干预 bundle（condition/task/modality），\n    比较 full 与 drop/mask/shuffle/zero 条件，输出 by_condition/by_task/\n    by_task_condition、按 image 配对的 contrasts 与 gate_status（要求同时覆盖\n    cross_modal 与 same_modal task）。\n    四类输入可单用或同时给。\n    报告含 ``ckpt_check``（mandatory=true）：required_tracks（sample-level /\n    counterfactual / same-modal / decoder_retention / modality_drop）全 ok、最小对\n    覆盖充分（每必检 subtype 达到最小 n_pairs/n_images）、且 required_axes\n    （same_modal_retention / predictability_inferability）均 measured 才为 pass；\n    缺任一即 incomplete；PASS 仅表示数据/覆盖/轴测量齐全，semantic_verdict 固定\n    not_evaluated_continuous_only。\n    ``--strict-ckpt-check`` 时 incomplete 返回非零。所有口径由参数给出，不绑定\n    ckpt/run/数据集；不训练、不改权重。证据见 C782/C783 README。\n    '
@command('edited_token_ce')
def _edited_token_ce(argv=None):
    import json; from pathlib import Path
    ap = argparse.ArgumentParser(prog='dev/probe.py edited_token_ce')
    ap.add_argument('--ckpt', default='', help='任意兼容 JEPA checkpoint；--self-test 时可省略')
    ap.add_argument('--pairs-feats', action='append', default=[], metavar='name=path', help='row-level 最小对特征包（含 text_ids/image_index/subtype/variant_id），可重复作为多臂')
    ap.add_argument('--base-map-feats', action='append', default=[], metavar='[name=]path', help='可选 multicap 风格包：只保留 image 出现在 caption_index==0 的行；name=path 按臂匹配，裸路径作为默认')
    ap.add_argument('--subtypes', default='', help='逗号分隔的 subtype 白名单；缺省使用包内全部 subtype')
    ap.add_argument('--max-target-rows', type=int, default=0, help='每臂只取过滤后前 N 个目标行（0=全部；用于真实 ckpt 小样本冒烟）')
    ap.add_argument('--donor', nargs='+', choices=('roll', 'pair'), default=['roll', 'pair'], help='donor 语义：roll=过滤后行序全局 roll-by-1（复刻 bundle decoder_ce_base）；pair=同图同对 A/B 互为 donor')
    ap.add_argument('--text-len', type=int, default=64, help='text_length>=该值的行剔除；0 关闭')
    ap.add_argument('--pad-id', type=int, default=-1, help='pad token id；缺省从 ckpt tokenizer 读取')
    ap.add_argument('--batch-texts', type=int, default=64, help='text_online 编码批大小')
    ap.add_argument('--row-batch', type=int, default=8, help='decoder 行微批（控制大词表 logits 内存峰值）')
    ap.add_argument('--token-chunk', type=int, default=2048, help='decoder head 词表 logits 的 token 分块大小')
    ap.add_argument('--bootstrap', type=int, default=2000, help='按 image 簇 cluster bootstrap 次数；0 只给均值')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--output', default='', help='JSON 报告输出路径')
    ap.add_argument('--self-test', action='store_true', help='纯函数恒等/配对自检 + tiny 随机模型 decoder 协议冒烟，不需要 ckpt')
    args = ap.parse_args(argv)
    from dev.common import edited_token_ce as etc
    report = etc.run_cli(args)
    text = json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)
    if args.output:
        out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n', encoding='utf-8')
    if args.self_test:
        print(text)
        return 0 if report.get('ok') else 1
    print(json.dumps(etc.summarize_report(report), ensure_ascii=False, indent=1, allow_nan=False))
    if args.output:
        print(json.dumps({'output': str(Path(args.output))}, ensure_ascii=False))
    return 0
_edited_token_ce.__doc__ = '编辑位置 token 级 decoder CE/top1 审计：拆分 edited/common 位置，roll/pair 两种 donor，按 image cluster bootstrap。'
@command('screen')
def _screen(argv=None):
    import json; from pathlib import Path; ap = argparse.ArgumentParser(prog='dev/probe.py screen')
    ap.add_argument('--spec', default='', help='冻结筛选规格 JSON（schema=jepa-pre-pilot-screen/v1）')
    ap.add_argument('--prereg', default='', help='preregistration.json；读取 pre_pilot_screen.path/sha256 并校验 sha')
    ap.add_argument('--metrics', action='append', default=[], metavar='NAME=PATH', help='诊断指标 JSON（可重复）；check.source 对应 NAME')
    ap.add_argument('--output', default='', help='screen 报告 JSON 输出路径')
    ap.add_argument('--strict-exit', action='store_true', help='PASS/FAIL/INCOMPLETE 返回 0/1/2；默认恒返 0（advisory）')
    ap.add_argument('--self-test', action='store_true', help='合成 PASS/FAIL/INCOMPLETE 自检，不需要外部文件')
    args = ap.parse_args(argv)
    from dev.common import pre_pilot_screen as pps
    if args.self_test:
        result = pps.self_test(); text = json.dumps(result, ensure_ascii=False, indent=2)
        print(text)
        if args.output:
            out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('ok') else 1
    try:
        report = pps.run_cli(args, root=ROOT)
    except pps.ScreenInputError as exc:
        print(f'[screen] {exc}', file=sys.stderr); return 2
    text = json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)
    if args.output:
        out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text + '\n', encoding='utf-8')
    summary = pps.summarize_report(report); summary['output'] = args.output or None
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return {'pass': 0, 'fail': 1, 'incomplete': 2}.get(str(report.get('status')), 2) if args.strict_exit else 0
_screen.__doc__ = 'pre-pilot 筛选门：按冻结 spec（jepa-pre-pilot-screen/v1）对照诊断指标 JSON 判定 PASS/FAIL/INCOMPLETE，校验 pre_pilot_screen sha256；PASS 仅必要非充分，不替代 Lean/CPU 单测/GPU smoke/G0-G3；--strict-exit 才返回 0/1/2。'
@command('reconstruction_eval')
def _reconstruction_eval(argv=None):
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog='dev/probe.py reconstruction_eval')
    ap.add_argument('--ckpt', default='', help='兼容 JEPA checkpoint；--self-test 可省略')
    ap.add_argument('--records', default='', help='评测记录 JSON/JSONL（含 image_path/caption/tokens/query_tokens/spans）')
    ap.add_argument('--declaration', default='', help='可选输入集合声明 JSON（input_set/target_modality/target_distribution）')
    ap.add_argument('--input-set', default='', choices=('', 'text_self', 'image_self', 'text_query+image_source', 'image_query+text_source'))
    ap.add_argument('--target-modality', default='', choices=('', 'text', 'image'))
    ap.add_argument('--target-distribution', default='')
    ap.add_argument('--manifest', default='', help='可选冻结数据 manifest 路径/标识')
    ap.add_argument('--split', default=''); ap.add_argument('--tokenizer', default='')
    ap.add_argument('--precision', default='fp32'); ap.add_argument('--device', default='cpu')
    ap.add_argument('--window-skips', nargs='*', type=int, default=None, help='独立窗口起点，如 0 32；缺省 [0]')
    ap.add_argument('--window-size', type=int, default=None, help='每个窗口记录数；缺省取到末尾')
    ap.add_argument('--donor-policy', choices=('cyclic', 'next', 'prev', 'none'), default='cyclic')
    ap.add_argument('--condition-matrix-dir', default='', help='2x2 条件矩阵四单元 manifest 目录（CM-NP/CM-P/CV-NP/CV-P）')
    ap.add_argument('--predictability-manifest', default='', help='可选逐记录软权重 JSONL/JSON（id/positions/p_cross/p_same）')
    ap.add_argument('--predictability-manifest-dir', default='', help='条件矩阵逐单元软权重 manifest 目录（文件命名同条件单元；条件矩阵带权重时必须使用本参数）')
    ap.add_argument('--tau-hi-shared', type=float, default=0.15, help='S_shared 的 p_cross 阈值（默认 0.15）')
    ap.add_argument('--tau-lo', type=float, default=0.02, help='S_private 的 p_cross 上界阈值（默认 0.02）')
    ap.add_argument('--tau-hi-private', type=float, default=0.03, help='S_private 的 p_same 阈值（默认 0.03）')
    ap.add_argument('--rho', type=float, default=0.8, help='G1 条件捷径守卫 CV/CM 比值阈值（默认 0.8）')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bootstrap-reps', type=int, default=1000)
    ap.add_argument('--gates-json', default='', help='冻结门槛 JSON（metric/op/threshold）；无则 gates=[]')
    ap.add_argument('--trajectory-json', default='', help='可选多步汇总 JSON：[{step,summary},...] 供轨迹守卫')
    ap.add_argument('--trajectory-spec-json', default='', help='轨迹守卫规格 JSON（interval/steps/limits）')
    ap.add_argument('--disable-gauge', action='store_true')
    ap.add_argument('--out', default='', help='JSON 报告输出路径')
    ap.add_argument('--self-test', action='store_true', help='CPU tiny 模型 A/B/C 只读自检')
    args = ap.parse_args(argv)
    from dev.common import reconstruction_eval as rec_eval
    if args.self_test:
        result = rec_eval.run_cli(args)
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        print(text)
        if args.out:
            p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('ok') else 1
    if args.declaration:
        decl = json.loads(Path(args.declaration).read_text(encoding='utf-8'))
        args.input_set = args.input_set or decl.get('input_set', '')
        args.target_modality = args.target_modality or decl.get('target_modality', '')
        args.target_distribution = args.target_distribution or decl.get('target_distribution', '')
        args.manifest = args.manifest or decl.get('manifest', '')
        args.split = args.split or decl.get('split', '')
    if args.condition_matrix_dir:
        if not args.ckpt or not args.input_set or not args.target_modality:
            ap.error('条件矩阵需要 --ckpt --input-set --target-modality --condition-matrix-dir')
    elif not args.ckpt or not args.records or not args.input_set or not args.target_modality:
        ap.error('需要 --ckpt --records --input-set --target-modality（均见草案输入集合声明）')
    if not args.target_distribution:
        ap.error('需要 --target-distribution（输入集合匹配声明）')
    result = rec_eval.run_cli(args)
    if not args.out:
        print(json.dumps({'summary': result['summary'], 'gates': result.get('gates', [])}, ensure_ascii=False, indent=1, allow_nan=False))
    return 0
_reconstruction_eval.__doc__ = ('只读重建评测（A 单模态自重建保真 / B 受控 grounded 与矛盾/无依据率 / C 反事实源变化一致性），'
    '支持 2x2 条件矩阵（CM-NP/CM-P/CV-NP/CV-P）、可预测性分层（S_shared/S_private/S_resid）与 P1/P2/G1 + MDE/deff 输出，'
    '输出显式输入集合声明、边界与冻结 SHA；不改默认、不训练。')

@command('tgc_rta_audit')
def _tgc_rta_audit(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py tgc_rta_audit')
    ap.add_argument('--ckpt', default='', help='只读加载的 JEPA checkpoint')
    ap.add_argument('--eval-set', default='', help='固定 eval 导出 .pt（images/text_ids/captions/meta）')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0, help='0 表示全部样本')
    ap.add_argument('--device', default='auto', help='auto|cpu|cuda')
    ap.add_argument('--out', default='', help='可选 JSON 输出路径')
    ap.add_argument('--self-test', action='store_true', help='纯函数 CPU 自检')
    args = ap.parse_args(argv)
    import json
    from dev.common import alignment_audit as aa
    if args.self_test:
        result = aa.self_test(); text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        print(text)
        if args.out:
            p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('ok') else 1
    if not args.ckpt or not args.eval_set:
        ap.error('需要 --ckpt 与 --eval-set（或 --self-test）')
    result = aa.run_tgc_audit(args.ckpt, args.eval_set, batch_size=args.batch_size, limit=args.limit, device=args.device)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.out:
        p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
    return 0

_tgc_rta_audit.__doc__ = ('只读 TGC-RTA 分解审计：在任意兼容 ckpt + 固定 eval 上分别对 image/text 计算 '
    'raw vs target-center 的 cohort-mean（gauge）项与 centered 逐样本项、running-mean buffer 的范数/cos/lag、'
    'student/teacher 范数与余弦；不更新参数、不改默认、不写训练状态。')

@command('image_text_alignment_audit')
def _image_text_alignment_audit(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py image_text_alignment_audit')
    ap.add_argument('--ckpt', default='', help='只读加载的 JEPA checkpoint')
    ap.add_argument('--eval-set', default='', help='固定 eval 导出 .pt（images/text_ids/captions/meta）')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0, help='0 表示全部样本')
    ap.add_argument('--device', default='auto', help='auto|cpu|cuda')
    ap.add_argument('--caption-groups', default='', help='可选 .pt：[G,K,L] text_ids 或 list[[K,L]]，审计多 caption 教师分散度')
    ap.add_argument('--permutations', type=int, default=4, help='shuffled 对照置换次数；0 跳过')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='', help='可选 JSON 输出路径')
    ap.add_argument('--self-test', action='store_true', help='纯函数 CPU 自检')
    args = ap.parse_args(argv)
    import json
    from dev.common import alignment_audit as aa
    if args.self_test:
        result = aa.self_test(); text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        print(text)
        if args.out:
            p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('ok') else 1
    if not args.ckpt or not args.eval_set:
        ap.error('需要 --ckpt 与 --eval-set（或 --self-test）')
    result = aa.run_image_text_audit(
        args.ckpt, args.eval_set, batch_size=args.batch_size, limit=args.limit, device=args.device,
        caption_groups=(args.caption_groups or None), permutations=args.permutations, seed=args.seed,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.out:
        p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
    return 0

_image_text_alignment_audit.__doc__ = ('只读 image/text 几何审计：对 teacher JL-LN target、SAP 语义通道、'
    'z-mean 残差通道分别计算 paired/offdiag cos、双向检索 top1/MRR、RSA、线性 CKA、正交 Procrustes 及 shuffle 对照；'
    '输出通道能量/正交性、可选多 caption 教师分散度；不更新参数、不改默认、不写训练状态。')

@command('format_condition')
def _format_condition(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py format_condition')
    ap.add_argument('--ckpt', default='', help='只读加载的 JEPA checkpoint')
    ap.add_argument('--data', default='', help='配对格式数据 parquet/jsonl（含 image、messages_json、pair_id、format_kind）')
    ap.add_argument('--device', default='auto', help='auto|cpu|cuda')
    ap.add_argument('--max-pairs', type=int, default=0, help='0 表示全部 pair')
    ap.add_argument('--limit-rows', type=int, default=0, help='0 表示全部行')
    ap.add_argument('--image-key', default='image')
    ap.add_argument('--messages-key', default='messages_json')
    ap.add_argument('--pair-key', default='pair_id')
    ap.add_argument('--kind-key', default='format_kind')
    ap.add_argument('--text-len', type=int, default=0, help='覆盖 ckpt text_max_len（0=用 ckpt）')
    ap.add_argument('--text-tower-segment', action='store_true', help='覆盖开启冻结塔分段编码（长文本诊断）')
    ap.add_argument('--no-resize-pos-embed', action='store_true', help='禁止只读诊断的 text_decoder.pos_embed 前缀扩展')
    ap.add_argument('--out', default='', help='可选 JSON 输出路径')
    ap.add_argument('--self-test', action='store_true', help='纯函数 CPU 自检')
    args = ap.parse_args(argv)
    import json
    from dev.common import format_condition_eval as fce
    if args.self_test:
        result = fce.self_test()
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        print(text)
        if args.out:
            p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('ok') else 1
    if not args.ckpt or not args.data:
        ap.error('需要 --ckpt 与 --data（或 --self-test）')
    result = fce.run_eval(
        args.ckpt, args.data, device=args.device, max_pairs=args.max_pairs,
        limit_rows=args.limit_rows, image_key=args.image_key,
        messages_key=args.messages_key, pair_key=args.pair_key, kind_key=args.kind_key,
        text_len=(args.text_len or None),
        text_tower_segment=(True if args.text_tower_segment else None),
        resize_text_pos_embed=not bool(args.no_resize_pos_embed))
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.out:
        p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
    return 0

_format_condition.__doc__ = ('只读格式条件反事实评测（DEV §4.1.19）：同图配对数据上交换 encoder 条件段，'
    '比较 own/swap 响应 CE、top1、首 token 命中与条件识别率；不训练、不改默认。')

@command('eval_pair_bootstrap')
def _eval_pair_bootstrap(argv=None):
    import json; from pathlib import Path
    ap = argparse.ArgumentParser(prog='dev/probe.py eval_pair_bootstrap')
    ap.add_argument('--a', required=True, help='对照 A 的 eval_arm BC JSON（同 C919/source-faithfulness 协议）')
    ap.add_argument('--b', required=True, help='对照 B 的 eval_arm BC JSON')
    ap.add_argument('--output', required=True, help='输出 JSON 路径')
    ap.add_argument('--metrics', default='', help='逗号分隔指标；缺省用模块 DEFAULT_METRICS')
    ap.add_argument('--cluster-keys', default='variant_id,token_pair', help='逗号分隔的 strata 聚类键')
    ap.add_argument('--reps', type=int, default=2000, help='bootstrap 重复次数')
    ap.add_argument('--seed', type=int, default=42, help='bootstrap 随机种子')
    ap.add_argument('--primary-metric', default='', help='可选主端点指标名（标记 is_primary；仍同时输出 Holm/BH 校正）')
    args = ap.parse_args(argv)
    from dev.common.eval_pair_bootstrap import compare_eval_pair
    metrics = tuple(x.strip() for x in args.metrics.split(',') if x.strip()) or None
    keys = tuple(x.strip() for x in args.cluster_keys.split(',') if x.strip()) or None
    report = compare_eval_pair(args.a, args.b, metrics=metrics, cluster_keys=keys, reps=args.reps, seed=args.seed, primary_metric=args.primary_metric or None)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(out), 'n_common_records': report['n_common_records'], 'metrics': list(report['metrics']), 'reps': report['reps'], 'seed': report['seed'], 'primary_metric': report.get('primary_metric')}, ensure_ascii=False))
    return 0

_eval_pair_bootstrap.__doc__ = ('两份同协议 eval_arm BC JSON 的配对对比：按 id 对齐，输出逐指标点估计、'
    'iid 与 variant/token_pair 等 cluster bootstrap CI、p 值/Holm/BH 校正与 MDE80；仅统计汇总，不绑定 run/ckpt/数据集。')

@command('predictability_r2')
def _predictability_r2(argv=None):
    import json; from pathlib import Path
    ap = argparse.ArgumentParser(prog='dev/probe.py predictability_r2')
    ap.add_argument('--teacher-x', default='', help='teacher 条件变量特征矩阵（.pt/.npy/.npz）')
    ap.add_argument('--teacher-y', default='', help='teacher 目标特征矩阵（与 teacher-x 同行数）')
    ap.add_argument('--teacher-x-key', default='', help='teacher-x 为 dict 时的键名（可选）')
    ap.add_argument('--teacher-y-key', default='', help='teacher-y 为 dict 时的键名（可选）')
    ap.add_argument('--student', action='append', default=[], help='student 特征臂 NAME=PATH，可重复；第一个或 --baseline 为对照臂')
    ap.add_argument('--student-key', default='', help='student 特征为 dict 时的键名（可选，自动识别 image_final_mean/features 等）')
    ap.add_argument('--baseline', default='', help='对照臂名称；缺省取第一个 --student')
    ap.add_argument('--split-seeds', nargs='*', type=int, default=None, help='split seeds；缺省 42 43 44 45 46（C805 口径）')
    ap.add_argument('--train-frac', type=float, default=0.5, help='训练 split 比例（默认 0.5）')
    ap.add_argument('--krr-lambda', type=float, default=1e-2, help='RBF KRR 正则（C803 默认 1e-2）')
    ap.add_argument('--ridge-lambda', type=float, default=1e-2, help='ridge 读出正则（C803 默认 1e-2）')
    ap.add_argument('--delta-ni', type=float, default=None, help='可选非劣性界 delta_ni；缺省只报描述性结果')
    ap.add_argument('--bootstrap-reps', type=int, default=1000, help='split 级 bootstrap 重复数')
    ap.add_argument('--seed', type=int, default=0, help='split bootstrap 随机种子')
    ap.add_argument('--out', default='', help='可选 JSON 输出路径')
    ap.add_argument('--self-test', action='store_true', help='合成数据 CPU 自检')
    args = ap.parse_args(argv)
    from dev.common import predictability_r2 as pr2
    if args.self_test:
        result = pr2.self_test(seed=args.seed)
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        print(text)
        if args.out:
            p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
        return 0 if result.get('ok') else 1
    if not args.teacher_x or not args.teacher_y or not args.student:
        ap.error('需要 --teacher-x --teacher-y --student NAME=PATH（或 --self-test）')
    seeds = args.split_seeds if args.split_seeds else list(pr2.DEFAULT_SPLIT_SEEDS)
    result = pr2.run_r2_probe(
        args.teacher_x, args.teacher_y, args.student,
        teacher_x_key=args.teacher_x_key, teacher_y_key=args.teacher_y_key,
        student_key=args.student_key, split_seeds=seeds,
        train_frac=args.train_frac, krr_lambda=args.krr_lambda,
        ridge_lambda=args.ridge_lambda, baseline=args.baseline,
        delta_ni=args.delta_ni, bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.out:
        p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + '\n', encoding='utf-8')
    return 0

_predictability_r2.__doc__ = ('独立 R²(μ) 可预测分量探针（C803–C808 held-out 条件期望 KRR 协议）：'
    'teacher 条件变量拟合 μ 与残差 r，student 特征 ridge 读出 held-out R²(actual/mu/residual)，'
    '多 split 报 ΔR²(μ) 均值/最小值/CI 与可选 δ_ni 非劣性；仅只读测量，不训练、不改默认。')

@command('manifest_image_audit')
def _manifest_image_audit(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py manifest_image_audit')
    ap.add_argument('--manifest', required=True, help='manifest JSONL（image_path/image/path）')
    ap.add_argument('--out', default='', help='JSON 输出路径（可选）')
    ap.add_argument('--remap', action='append', default=[], help='路径前缀替换 OLD=NEW，可重复')
    ap.add_argument('--relative-to-manifest', action='store_true', help='相对路径按 manifest 目录解析')
    ap.add_argument('--max-examples', type=int, default=10)
    ap.add_argument('--no-decode', action='store_true', help='只读图片头不完整解码')
    args = ap.parse_args(argv)
    from dev.common import manifest_image_audit as mia
    return mia.run_cli(args)
_manifest_image_audit.__doc__ = ('通用只读 manifest 图片审计：逐条检查 image_path 存在、可打开、尺寸分布；'
    '支持 --remap 前缀映射与 --relative-to-manifest；fail-closed 返回非零。')

@command('ckpt_audit')
def _ckpt_audit(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py ckpt_audit')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--expect-step', type=int, default=None)
    ap.add_argument('--expect', action='append', default=[], help='KEY=VALUE（值按 JSON 解析，失败退化为字符串），可重复')
    ap.add_argument('--expect-json', default='', help='JSON 对象文件，提供 cfg 期望键值')
    ap.add_argument('--require-prefix', action='append', default=[], help='要求 model state key 前缀存在且有限，可重复')
    ap.add_argument('--require-nonzero-prefix', action='append', default=[], help='要求该前缀参数非零，可重复')
    ap.add_argument('--forbid-key-substring', action='append', default=[], help='禁止 model key 包含该子串，可重复')
    ap.add_argument('--no-finite-check', action='store_true')
    args = ap.parse_args(argv)
    from dev.common import ckpt_audit as ca
    return ca.run_cli(args)
_ckpt_audit.__doc__ = ('通用只读 ckpt preflight/postflight 审计：step、cfg 期望键值、weights finite、'
    'key/参数量、必需前缀存在/非零与禁止 key 子串；实验期望由外部参数传入，不写死。')

@command('sca_reader_attribution')
def _sca_reader_attribution(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py sca_reader_attribution')
    ap.add_argument('--ckpt', default='', help='兼容 JEPA ckpt（--self-test 可省）')
    ap.add_argument('--manifest', default='')
    ap.add_argument('--weights', default='', help='可选 predictability weights JSONL（p_cross）')
    ap.add_argument('--out', default='')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bootstrap-reps', type=int, default=2000)
    ap.add_argument('--max-records', type=int, default=0)
    ap.add_argument('--shared-p-cross-threshold', type=float, default=0.15)
    ap.add_argument('--self-test', '--synthetic-test', dest='self_test', action='store_true')
    args = ap.parse_args(argv)
    from dev.common import sca_reader_attribution as sra
    return sra.run_cli(args)
_sca_reader_attribution.__doc__ = ('通用只读 decoder source reader 归因：跨 block SCA + final SCA 的源内容分支'
    '（mean/resid/perm）与逐模块单 swap 归因，输出逐记录 CE/ΔCE/logit RMS/消息比与可选 p_cross 相关；'
    '只读、不改默认、描述性诊断；final SCA 注意力分布另见 sca_attention。')

@command('smi_probe')
def _smi_probe(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py smi_probe')
    ap.add_argument('--ckpt', default='', help='兼容 JEPA ckpt（--self-test 可省）')
    ap.add_argument('--rewrites', default='', help='受控 rewrite JSON（base_captions + rows）')
    ap.add_argument('--out-dir', default='', help='输出目录（smi_probe_*.json / smi_records_*.json / smi_q_*.pt）')
    ap.add_argument('--tag', default='probe', help='输出文件名标签，默认 probe')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--self-test', '--synthetic-test', dest='self_test', action='store_true')
    args = ap.parse_args(argv)
    from dev.common import smi_probe as sp
    return sp.run_cli(args)
_smi_probe.__doc__ = ('通用只读 style/meta/detail 反事实与 base-anchor 检索探针：参数化 ckpt 与 rewrite JSON，'
    '输出逐记录 cos/top1/rank、分组均值、检索与 base q 几何；不训练、不改默认、描述性诊断。')

@command('eval_arm')
def _eval_arm(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py eval_arm')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--manifest-bc', required=True)
    ap.add_argument('--manifest-a', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--split', required=True, help='manifest split label recorded in declaration')
    ap.add_argument('--runs', default='bc,a_text,a_image', help='comma-separated subset of bc,a_text,a_image')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bootstrap-reps', type=int, default=2000)
    args = ap.parse_args(argv)
    from dev.common import eval_arm as ea
    return ea.run_cli(args)
_eval_arm.__doc__ = ('通用只读 post-training eval_arm：参数化 ckpt/manifest-bc/manifest-a/split/runs，'
    '产出 bc/a_text/a_image 逐 run JSON 供 eval_pair_bootstrap 配对对比；只读、不改默认。')

@command('source_usage_geometry')
def _source_usage_geometry(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py source_usage_geometry')
    ap.add_argument('--ckpt', default='', help='兼容 JEPA ckpt（--self-test 可省）')
    ap.add_argument('--manifest', default='')
    ap.add_argument('--weights', default='', help='可选 predictability weights JSONL（p_cross）')
    ap.add_argument('--out', default='')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bootstrap-reps', type=int, default=1000)
    ap.add_argument('--max-records', type=int, default=0)
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--shared-p-cross-threshold', type=float, default=0.15)
    ap.add_argument('--self-test', '--synthetic-test', dest='self_test', action='store_true')
    args = ap.parse_args(argv)
    from dev.common import source_usage_geometry as sug
    return sug.run_cli(args)
_source_usage_geometry.__doc__ = ('通用只读 source-usage 几何诊断：Z 位移 D_base/D_zero/D_query、'
    'own→donor 局部插值 CE/logit 斜率、image-source Z 位移，按 sd/qc/shared 子集与可选 p_cross 相关；'
    '只读、不改默认、描述性诊断。')

@command('stream_pair_coverage')
def _stream_pair_coverage(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py stream_pair_coverage')
    ap.add_argument('--parquet', default='', help='训练 parquet（--self-test 可省）')
    ap.add_argument('--pairs', default='', help='pair table JSONL（image_path/image/path）')
    ap.add_argument('--out', default='')
    ap.add_argument('--events-csv', default='', help='可选 events scalars CSV，用于核对 observed zero steps')
    ap.add_argument('--active-tag', default='style_meta_invariance_active_rows', help='active_rows 标量 tag 名')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--shuffle-buffer', type=int, default=10000)
    ap.add_argument('--skip', type=int, default=0)
    ap.add_argument('--window', type=int, default=400)
    ap.add_argument('--microbatch-size', type=int, default=4)
    ap.add_argument('--base-step', type=int, default=0)
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args(argv)
    from dev.common import stream_pair_coverage as spc
    return spc.run_cli(args)
_stream_pair_coverage.__doc__ = ('通用只读数据流配对覆盖审查：参数化 parquet/pairs/seed/shuffle-buffer/'
    'skip/window/microbatch/base-step/events，预测最后一个 microbatch 无配对时的 active_rows=0 步并与观测核对；'
    '只读、不改数据或默认。')

@command('sca_attention')
def _sca_attention(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py sca_attention')
    ap.add_argument('--ckpt', default='', help='兼容 JEPA ckpt（--self-test 可省）')
    ap.add_argument('--manifest', default='', help='评测 manifest JSONL（含 image/caption/spans）')
    ap.add_argument('--weights', default='', help='可选 predictability weights JSONL（p_cross；缺省 shared 为空）')
    ap.add_argument('--out', default='', help='JSON 输出路径')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bootstrap-reps', type=int, default=2000)
    ap.add_argument('--max-records', type=int, default=0)
    ap.add_argument('--shared-p-cross-threshold', type=float, default=0.15)
    ap.add_argument('--compare-json', default='', help='可选另一 sca_attention 输出，逐记录配对 bootstrap B-A')
    ap.add_argument('--compare-out', default='', help='配对结果输出路径（缺省写入主 JSON 的 paired 字段）')
    ap.add_argument('--self-test', '--synthetic-test', dest='self_test', action='store_true',
                    help='纯函数 CPU 自检（不加载 ckpt）')
    args = ap.parse_args(argv)
    from dev.common import sca_attention as sa
    return sa.run_cli(args)
_sca_attention.__doc__ = ('通用只读 final decoder source cross-attention 注意力分布审计：'
    'own/perm/donor_src/donor_z 分支的均匀性、有效支撑、max prob、logit 分布与 TV 诊断，'
    '支持 qk_norm/raw-dot 残差通道与可选配对 bootstrap；任意 ckpt/manifest/weights 参数化，'
    '只读、不训练、不改默认；描述性诊断，不单独作为源使用验收门。')

@command('source_path_decomp')
def _source_path_decomp(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py source_path_decomp')
    ap.add_argument('--ckpt', default='', help='兼容 JEPA ckpt（--self-test 可省）')
    ap.add_argument('--manifest', default='', help='评测 manifest JSONL（含 image/caption/spans）')
    ap.add_argument('--weights', default='', help='可选 predictability weights JSONL（p_cross；缺省 shared 为空）')
    ap.add_argument('--out', default='', help='JSON 输出路径')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bootstrap-reps', type=int, default=2000)
    ap.add_argument('--max-records', type=int, default=0)
    ap.add_argument('--compare-json', default='', help='可选另一臂 source_path_decomp JSON（B；配对差 B-A）')
    ap.add_argument('--compare-out', default='', help='配对 D011 gate JSON 输出路径；缺省写入主 JSON 的 paired 字段')
    ap.add_argument('--margins-json', default='', help='可选 JSON 文件覆盖 D011 guard margins')
    ap.add_argument('--attention-out', default='', help='可选：同一前向过程合并输出 SCA attention JSON（复用 source_path_decomp 分支）')
    ap.add_argument('--attention-schema', default='', help='可选：覆盖合并 attention JSON 的 schema 字段')
    ap.add_argument('--self-test', action='store_true', help='纯函数 CPU 自检（不加载 ckpt）')
    args = ap.parse_args(argv)
    from dev.common import source_path_decomp as spd
    return spd.run_cli(args)
_source_path_decomp.__doc__ = ('通用只读源路径/源内容分解（A818 工具化，source-usage-dual-endpoint-gate/v1）：'
    '路径 11 分支 + mean/resid/perm/own_resid_shift 源与 z 变体，输出 masked 双端点（content=masked_z_donor_resid，mean=masked_donor_z/masked_z_donor_mean）与路径结构诊断；'
    '支持 --compare-json/--compare-out 对另一臂做配对 D011 gate 判定（B-A）；'
    '任意 ckpt/manifest/weights 参数化，不绑定 run/实验编号、不训练、不改默认；协议见 dev/common/source_usage_gate.py。')

@command('endpoint_eval')
def _endpoint_eval(argv=None):
    ap = argparse.ArgumentParser(prog='dev/probe.py endpoint_eval')
    ap.add_argument('--ckpt', required=True, help='兼容 JEPA ckpt')
    ap.add_argument('--records', default='', help='detail JSONL（--source detail 必填）')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch-size', type=int, default=16, help='批大小；1 等价原逐样本循环')
    ap.add_argument('--samples', type=int, default=957)
    ap.add_argument('--t2i-samples', type=int, default=0, help='t2i 采样数；0 表示同 --samples')
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--text-output', default='', help='gen-endpoints/v2 JSON 输出路径')
    ap.add_argument('--grounded-output', default='', help='e041-grounded-endpoint/v1 JSON 输出路径')
    ap.add_argument('--t2i-output', default='', help='t2i-source-usage/v1 JSON 输出路径')
    ap.add_argument('--image-comp-output', default='', help='p015-image-comp-endpoint/v1 JSON 输出路径')
    ap.add_argument('--source', choices=['detail', 'train'], default='detail',
                    help='grounded source；train 仅支持 --grounded-output')
    ap.add_argument('--parquet', default='', help='gen training-style 或 grounded train parquet')
    ap.add_argument('--parquet-samples', type=int, default=0,
                    help='0=按端点默认（gen training_style 128；grounded train 256）')
    ap.add_argument('--ratios', default='0.5,0.33')
    ap.add_argument('--modes', default='cm,base')
    ap.add_argument('--ratio', type=float, default=0.5, help='image_comp block mask ratio')
    ap.add_argument('--skip-text', action='store_true')
    ap.add_argument('--skip-image', action='store_true')
    ap.add_argument('--skip-training-style', action='store_true')
    args = ap.parse_args(argv)
    from dev.common import endpoint_eval as ee
    return ee.run_cli(args)
_endpoint_eval.__doc__ = ('四端点批量去重只读评测（gen-endpoints/v2 + e041-grounded/source probe/'
    't2i-source-usage/v1 + p015-image-comp-endpoint/v1）：一次加载模型，共享渲染/图像/clean 与 all-mask '
    'image token、图片 MSE 行与相同 text_online 查询（gen/grounded 的 q_own/q_np 等），--batch-size 控制批；'
    '输出 schema/字段/bootstrap seed 与原脚本逐项兼容；--batch-size 1 等价逐样本；不训练、不改默认。')

@command('ricd_resolution_select')
def _ricd_resolution_select(argv=None):
    """RICD-RS 绝对可预测能量分辨率选择（DEV §2.2.345）：读取 ricd-rs-census/v1 估计，按 95% CI 门控与容量约束选择分辨率；不训练、不改默认。"""
    import json; from pathlib import Path
    ap = argparse.ArgumentParser(prog='dev/probe.py ricd_resolution_select')
    ap.add_argument('--input', default='', help='census 估计 JSON 路径（schema ricd-rs-census/v1）')
    ap.add_argument('--capacity', type=float, default=None, help='容量预算 C（分辨率 cost <= C 可行）')
    ap.add_argument('--tau-step', type=float, default=0.0, help='S1 最小绝对能量增量阈值 τ_step')
    ap.add_argument('--tie-tol', type=float, default=0.0, help='g_hat 平局绝对容差（默认 0）')
    ap.add_argument('--min-rel-gain', type=float, default=0.01, help='S1 相对增量下限（相对粗分辨率 g_adj，默认 0.01）')
    ap.add_argument('--n1-rel-tol', type=float, default=0.05, help='N1 等价带（相对 g_adj，默认 0.05）')
    ap.add_argument('--tie-rel-tol', type=float, default=0.01, help='argmax 平局相对容差（默认 0.01）')
    ap.add_argument('--no-bias-correct', action='store_true', help='禁用 null_g_hat 偏差校正（诊断用）')
    ap.add_argument('--out', default='', help='可选输出 JSON 路径（ricd-rs-selection/v1）')
    ap.add_argument('--self-test', action='store_true', help='合成 census 自检，不读输入')
    args = ap.parse_args(argv)
    from dev.common import resolution_selection as rs
    if args.self_test:
        result = rs.self_test()
    else:
        if not args.input or args.capacity is None:
            ap.error('需要 --input 与 --capacity（或使用 --self-test）')
        result = rs.run_selection_probe(
            args.input, args.capacity, tau_step=args.tau_step, tie_tol=args.tie_tol,
            bias_correct=not args.no_bias_correct, min_rel_gain=args.min_rel_gain,
            n1_rel_tol=args.n1_rel_tol, tie_rel_tol=args.tie_rel_tol)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.out:
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n', encoding='utf-8')
    if args.self_test:
        return 0 if result.get('ok') else 1
    return 0


@command('ricd_census')
def _ricd_census(argv=None):
    """RICD-RS 只读分辨率 census 完整执行：manifest→held-out 绝对可预测能量/增量 CI→选择 verdict；不训练、不改默认。"""
    import json; from pathlib import Path
    ap = argparse.ArgumentParser(prog='dev/probe.py ricd_census')
    ap.add_argument('--manifest', default='', help='ricd-rs-census-manifest/v1 JSON 路径')
    ap.add_argument('--capacity', type=float, default=None, help='容量预算 C（覆盖 manifest.capacity）')
    ap.add_argument('--tau-step', type=float, default=None, help='S1 最小绝对增量阈值 τ_step（覆盖 manifest）')
    ap.add_argument('--tie-tol', type=float, default=None, help='g_hat 平局容差（覆盖 manifest）')
    ap.add_argument('--census-out', default='', help='输出 ricd-rs-census/v1 JSON 路径')
    ap.add_argument('--selection-out', default='', help='输出 ricd-rs-selection/v1 JSON 路径')
    ap.add_argument('--self-test', action='store_true', help='合成 census 全流程自检，不读输入')
    args = ap.parse_args(argv)
    from dev.common import resolution_census as rc
    if args.self_test:
        result = rc.self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result.get('ok') else 1
    if not args.manifest or not args.census_out or not args.selection_out:
        ap.error('需要 --manifest、--census-out、--selection-out（或使用 --self-test）')
    out = rc.run_census_manifest(args.manifest, capacity=args.capacity,
                                 tau_step=args.tau_step, tie_tol=args.tie_tol)
    ctext = json.dumps(out['census'], ensure_ascii=False, indent=2, allow_nan=False)
    stext = json.dumps(out['selection'], ensure_ascii=False, indent=2, allow_nan=False)
    cp = Path(args.census_out); cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(ctext + '\n', encoding='utf-8')
    sp = Path(args.selection_out); sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(stext + '\n', encoding='utf-8')
    print(stext)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'): print(__doc__); return 0 if argv else 2
    if argv[0] == '--list': return list_commands()
    name, rest = (argv[0], argv[1:])
    if name in COMMANDS: result = COMMANDS[name](rest); return 0 if result is None else int(result)
    legacy = legacy_modules()
    if name in legacy: return _run_legacy(name, legacy[name], rest)
    print(f'未知探针子命令: {name}', file=sys.stderr); close = [n for n in list(COMMANDS) + list(legacy) if name in n or n in name]
    if close: print(f"相近子命令: {', '.join(sorted(close)[:6])}", file=sys.stderr)
    print('用 --list 查看全部；新探针请在本文件用 @command 注册', file=sys.stderr); return 2
if __name__ == '__main__': sys.exit(main())
