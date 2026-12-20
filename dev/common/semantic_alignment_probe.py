"""固定模型语义对齐检测（只读、特征级；每个 ckpt 的必检项）。

本模块把两类检测合并为一个固定口径，并登记为 ``MANDATORY_CKPT_CHECK``：

1. **sample-level semantic alignment**：复用 ``frozen_z_bench`` 的
   ``semantic_alignment`` track（raw/centered/CSLS 检索、教师上限、caption 词重叠
   弱代理）与几何审计；
2. **counterfactual minimal-pair alignment**：按可预测性分级的受控最小对
   （visual detail / era / exact year / situational / social / subjective /
   evidential / style / neutral），计算
   ``pair_change_cos``、PCA-reduced CCA 的 shared/private 投影、
   图像-文本 ``margin_A/B/diff``、``hit_A/B/hit_drop``、相对 base 的
   ``change_cos``，按图像 cross-fit 并做 cluster bootstrap。

重大架构问题（C782/C783；后续实验必须显式考虑，不能再用旧口径默认 Z 已干净）：

目标架构要求 **Z 只承载跨通道可预测/可接地的语义**；不可预测的细节、主观评价、
文本风格由 encoder 丢弃、decoder 在生成时补全。但“可预测”不是二值，必须按
可预测程度分层，不能把背景/时代/情境与纯主观文本混为一类：

- **P0 直接可见/可接地事实**：物体、颜色、数量、动作、空间关系。应进入 Z，且
  图像-文本对齐应对正确事实有正 ``margin_diff``；共享子空间占比应较高。
- **P1 背景/时代/情境可推理信息**：时代/年代、场景/事件类型、社会关系等。
  可预测程度是渐变的：例如“2018”作为时代背景可能由服饰/建筑/画质线索推理，
  但“2018 vs 2019”的精确年份视觉不可恢复；“旅行”“朋友拍照”是条件可预测的
  情境/关系信息。应单独报告，不能直接判为不可预测污染。
- **P2 主观评价/叙事/文本描绘**：难忘、美、无聊、摄影师喜好、情绪评价。明确
  不可预测，应由 decoder 生成补全；若仍显著改变 Z 并影响图像对齐，说明泄漏。
- **P3 表层风格/格式/来源语气**：句式、语气、长度、标点、``reportedly`` /
  “朋友说”这类 evidential framing。不是图像语义，应尽量不改变 Z 的对齐。

C782 的 ``meta`` 模板混了 P1/P2/P3（``reportedly taken in 2018`` = evidential +
年份/时代；``A friend said this was a memorable trip`` = 来源归因 + 情境 + 主观），
所以不能整体称为“不可预测信息混入”。C783 最小对拆解（C753 native）显示：
object/color 有显著正 ``margin_diff`` 且 shared 占比高；number 近乎无感（可预测
细节被漏掉）；era 远强于 exact year（后者近零）；trip/friend 有正对齐偏好
（可能是背景可推理信息）；subjective/evidential 仍有非零泄漏；neutral 同义词
本身有 ``change_cos`` 但无对齐偏好。因此不能用单一 retrieval top1 或单一
``change_cos`` 判断 Z 是否干净，必须同时看类别分层、``margin_diff``、
shared/private 投影、``hit``/``hit_drop`` 与 neutral 词面/长度对照。

必检协议（每个新/发布 ckpt 在语义/默认化验收前必须运行）：
``dev/probe.py semantic_alignment --features ... --pairs ...``；必须同时提供
sample-level 特征包与覆盖 P0-P3 必检类别/子类型的最小对 bundle，并检查报告中的
``ckpt_check.status == 'pass'`` 与 ``ckpt_check.pair_coverage_ok``。缺失必检类别/
子类型时状态为 ``incomplete``，不得声称语义边界通过；``--strict-ckpt-check`` 可让
CLI 在 incomplete 时返回非零。完整协议与证据见
``experiments/2026-12-20_c783-minimal-pair-counterfactual/README.md`` 与
``experiments/2026-12-20_c782-controlled-caption-counterfactual/README.md``。

边界：所有读数都是固定行/有限样本上的描述统计；caption 词重叠和最小对类别是
操作代理，不是语义真值；P1 的可预测性尚未由外部 VLM/人工独立标定；PCA-CCA
shared/private 是线性二阶操作分解，不是语义 oracle；不训练、不改权重，不证明
因果或 decoder 生成能力。
"""
from __future__ import annotations

import hashlib
import json
import math
from argparse import Namespace
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from dev.common import cca
from dev.common.frozen_z_bench import run_bench as _frozen_z_bench_run

SCHEMA = 'semantic-alignment-probe/v1'
BOUNDARY = (
    'read-only finite-sample descriptive readouts; sample-level caption-word overlap '
    'is a weak semantic proxy; minimal-pair categories (visual detail / background-era / '
    'exact year / situational / social / subjective / evidential / style / neutral) are '
    'operational proxies, not verified predictability labels; PCA-CCA shared/private '
    'projection is a linear second-order decomposition, not a semantic oracle; no '
    'training, no weight changes, no causal or decoder-generation proof'
)
PAIR_METRICS = (
    'pair_change_cos', 'pair_shared_frac', 'pair_shared_norm', 'pair_private_norm',
    'margin_A', 'margin_B', 'margin_diff', 'hit_A', 'hit_B',
    'hit_drop_A', 'hit_drop_B', 'change_cos_A', 'change_cos_B',
    'length_A', 'length_B', 'delta_len_AB',
)
KEY_METRICS = (
    'pair_change_cos', 'pair_shared_frac', 'pair_shared_norm', 'pair_private_norm',
    'margin_diff', 'hit_A', 'hit_B', 'change_cos_A', 'change_cos_B',
)
MANDATORY_CKPT_CHECK = True
CKPT_CHECK_ID = 'semantic_alignment'
CKPT_CHECK_ENTRYPOINT = 'dev/probe.py semantic_alignment'
PREDICTABILITY_TIERS = {
    'P0_visual_groundable': {
        'label': '直接可见/可接地事实',
        'categories': ['visual_detail'],
        'required_subtypes': ['detail_object', 'detail_color', 'detail_number', 'detail_action'],
        'expected': '进入 Z，共享子空间占比高，图像对齐应对正确事实有正 margin_diff；number 是完整性哨兵。',
    },
    'P1_background_inferable': {
        'label': '背景/时代/情境可推理信息（渐变）',
        'categories': ['era', 'exact_year', 'situational', 'social'],
        'required_subtypes': ['era_2018_vs_1988', 'year_2018_vs_2019', 'trip_vs_party', 'friend_vs_stranger'],
        'expected': 'era 应强于 exact year（后者近零）；trip/friend 可有条件保留并影响对齐；不能整体判为不可预测污染。',
    },
    'P2_subjective_text': {
        'label': '主观评价/叙事/文本描绘',
        'categories': ['subjective'],
        'required_subtypes': ['memorable_vs_ordinary', 'loved_vs_disliked'],
        'expected': '明确不可预测，应由 decoder 补全；若仍显著改变 Z 并影响图像对齐即为泄漏。',
    },
    'P3_style_evidential': {
        'label': '表层风格/格式/来源语气',
        'categories': ['evidential', 'style', 'neutral'],
        'required_subtypes': ['reportedly_vs_plain', 'style_appears_seems', 'neutral_photo_picture'],
        'expected': '纯风格/中性词面应对齐近零；evidential 若改变对齐即为来源语气泄漏；neutral 是词面/长度对照。',
    },
}
MANDATORY_PAIR_CATEGORIES = tuple(
    cat for tier in PREDICTABILITY_TIERS.values() for cat in tier['categories']
)
MANDATORY_PAIR_SUBTYPES = tuple(
    sub for tier in PREDICTABILITY_TIERS.values() for sub in tier['required_subtypes']
)
OPTIONAL_PAIR_SUBTYPES = ('detail_relation',)
CKPT_CHECK_REQUIRED_INPUTS = (
    '--features name=path：同 N 的 image/text 特征（sample-level 语义对齐与几何）',
    '--pairs name=path：含 image_final_mean/image_pool/base_text_* 与覆盖 P0-P3 最小对行的 bundle',
)


def ckpt_check_manifest() -> dict:
    """每个 ckpt 必检项的机器可读登记（供文档/验收脚本引用）。"""
    return _clean({
        'id': CKPT_CHECK_ID,
        'version': SCHEMA,
        'mandatory': bool(MANDATORY_CKPT_CHECK),
        'entrypoint': CKPT_CHECK_ENTRYPOINT,
        'required_inputs': list(CKPT_CHECK_REQUIRED_INPUTS),
        'required_pair_categories': list(MANDATORY_PAIR_CATEGORIES),
        'required_pair_subtypes': list(MANDATORY_PAIR_SUBTYPES),
        'optional_pair_subtypes': list(OPTIONAL_PAIR_SUBTYPES),
        'predictability_tiers': PREDICTABILITY_TIERS,
        'required_metrics': list(KEY_METRICS),
        'gate_rule': 'ckpt_check.status == pass 要求 sample-level ok、counterfactual ok 且必检类别/子类型齐全；缺失即 incomplete，不得声称语义边界通过。',
        'evidence': [
            'experiments/2026-12-20_c783-minimal-pair-counterfactual/README.md',
            'experiments/2026-12-20_c782-controlled-caption-counterfactual/README.md',
        ],
        'boundary': BOUNDARY,
    })


def pair_coverage(pairs: list[dict]) -> dict:
    """检查最小对 bundle 是否覆盖 P0-P3 必检类别/子类型。"""
    cats = {str(p.get('category')) for p in pairs}
    subs = {str(p.get('subtype')) for p in pairs}
    missing_cats = [c for c in MANDATORY_PAIR_CATEGORIES if c not in cats]
    missing_subs = [s for s in MANDATORY_PAIR_SUBTYPES if s not in subs]
    return {
        'coverage_ok': not missing_cats and not missing_subs,
        'present_categories': sorted(cats),
        'present_subtypes': sorted(subs),
        'missing_categories': missing_cats,
        'missing_subtypes': missing_subs,
        'required_categories': list(MANDATORY_PAIR_CATEGORIES),
        'required_subtypes': list(MANDATORY_PAIR_SUBTYPES),
        'optional_subtypes': list(OPTIONAL_PAIR_SUBTYPES),
    }


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _clean(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if torch.is_tensor(value):
        return _clean(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(float(value)) else None
    if hasattr(value, 'tolist'):
        try:
            return _clean(value.tolist())
        except Exception:
            pass
    return str(value)


def _tensor(value) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu().float()
    return torch.as_tensor(value, dtype=torch.float32)


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if hasattr(value, 'tolist'):
        return value.tolist()
    return list(value)


def _parse_named_specs(specs, what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in specs or []:
        if isinstance(spec, (list, tuple)) and len(spec) == 2:
            name, path = str(spec[0]), str(spec[1])
        else:
            text = str(spec)
            sep = '=' if '=' in text else ':' if ':' in text else ''
            if not sep:
                raise ValueError(f'{what} 需要 name=path 或 name:path，收到 {text!r}')
            name, path = text.split(sep, 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f'{what} 的 name/path 不能为空：{spec!r}')
        if name in out:
            raise ValueError(f'{what} 出现重复名称 {name!r}')
        out[name] = path
    return out


def _load_blob(path: str | Path) -> dict:
    p = Path(path)
    if p.suffix == '.npz':
        import numpy as np
        with np.load(p, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    blob = torch.load(p, map_location='cpu', weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError(f'{path} 不是特征字典（得到 {type(blob).__name__}）')
    return blob


def jl_layer_norm(pool, dim: int = 256, seed: int = 20261211) -> torch.Tensor:
    """冻结教师 pooler -> 固定随机正交 JL 投影 -> LayerNorm（只读）。"""
    t = _tensor(pool).double()
    if t.ndim != 2:
        raise ValueError(f'pool 需要 [N,d] 二维张量，得到 {tuple(t.shape)}')
    th = int(t.size(1))
    d = int(dim)
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(th, d, generator=gen, dtype=torch.float64))
    r_mat = q.float().t() * math.sqrt(th / d)
    return F.layer_norm(t @ r_mat.double().t(), (d,))


def _pca_fit(x: torch.Tensor, train_idx: torch.Tensor, rank: int):
    xt = x[train_idx].double()
    mx = xt.mean(0)
    xc = xt - mx
    n = xc.size(0)
    cov = xc.t() @ xc / max(n, 1)
    ev, vec = torch.linalg.eigh(0.5 * (cov + cov.t()))
    ev = ev.flip(0).clamp_min(0.0)
    vec = vec.flip(1)
    r = min(int(rank), int(vec.size(1)), max(1, n - 1))
    return mx, vec[:, :r], ev[:r]


def _fit_pca_cca(x_img: torch.Tensor, y_base: torch.Tensor, train_idx: torch.Tensor, rank: int, lam: float):
    mx, px, _ = _pca_fit(x_img, train_idx, rank)
    my, py, _ = _pca_fit(y_base, train_idx, rank)
    xtr = (x_img[train_idx].double() - mx) @ px
    ytr = (y_base[train_idx].double() - my) @ py
    model = cca.fit_cca_rows(xtr, ytr, ridge=float(lam))
    modes = min(int(rank), int(model['s'].numel()), int(px.size(1)), int(py.size(1)))
    ai, bt = cca.projections(model, modes)
    return {'mxi': mx, 'myi': my, 'Ui': px @ ai, 'Ut': py @ bt}


def _retrieval_metrics(img: torch.Tensor, cap: torch.Tensor, img_local: torch.Tensor):
    xi = F.normalize(img.double(), dim=1)
    yt = F.normalize(cap.double(), dim=1)
    sim = yt @ xi.t()
    n_img = int(xi.size(0))
    hit = (sim.argmax(dim=1) == img_local).double()
    own = sim[torch.arange(int(img_local.numel())), img_local]
    other = (sim.sum(1) - own) / max(1, n_img - 1)
    return hit, own - other


def _cluster_boot(diff: torch.Tensor, img_idx: torch.Tensor, mask: torch.Tensor, n_img: int, reps: int, seed: int):
    d = diff[mask].double()
    ii = img_idx[mask]
    if d.numel() == 0:
        return {'delta': None, 'ci95': None, 'n_pairs': 0, 'n_images': 0}
    counts = torch.zeros(n_img, dtype=torch.float64).scatter_add_(0, ii, torch.ones_like(d))
    sums = torch.zeros(n_img, dtype=torch.float64).scatter_add_(0, ii, d)
    present = counts > 0
    d_img = sums[present] / counts[present]
    if int(reps) <= 0:
        return {'delta': float(d.mean()), 'ci95': None, 'n_pairs': int(d.numel()), 'n_images': int(present.sum())}
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    idx = torch.randint(0, int(d_img.numel()), (int(reps), int(d_img.numel())), generator=gen)
    boot = d_img[idx].mean(dim=1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype))
    return {
        'delta': float(d.mean()),
        'ci95': [float(lo), float(hi)],
        'n_pairs': int(d.numel()),
        'n_images': int(present.sum()),
    }


def _img_mean(values: torch.Tensor, img_idx: torch.Tensor, mask: torch.Tensor, n_img: int):
    d = values[mask].double()
    ii = img_idx[mask]
    out = torch.full((n_img,), float('nan'), dtype=torch.float64)
    if d.numel() == 0:
        return out
    counts = torch.zeros(n_img, dtype=torch.float64).scatter_add_(0, ii, torch.ones_like(d))
    sums = torch.zeros(n_img, dtype=torch.float64).scatter_add_(0, ii, d)
    present = counts > 0
    out[present] = sums[present] / counts[present]
    return out


def _paired_group_diff(values: torch.Tensor, img_idx: torch.Tensor, mask_a: torch.Tensor, mask_b: torch.Tensor,
                       n_img: int, reps: int, seed: int):
    a_img = _img_mean(values, img_idx, mask_a, n_img)
    b_img = _img_mean(values, img_idx, mask_b, n_img)
    ok = torch.isfinite(a_img) & torch.isfinite(b_img)
    if int(ok.sum()) < 2:
        return {'delta': None, 'ci95': None, 'n_images': int(ok.sum())}
    d = a_img[ok] - b_img[ok]
    if int(reps) <= 0:
        return {'delta': float(d.mean()), 'ci95': None, 'n_images': int(ok.sum())}
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    idx = torch.randint(0, int(d.numel()), (int(reps), int(d.numel())), generator=gen)
    boot = d[idx].mean(dim=1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype))
    return {'delta': float(d.mean()), 'ci95': [float(lo), float(hi)], 'n_images': int(ok.sum())}


def prepare_pair_bundle(blob: dict, *, text_len: int = 64):
    """把 row-level 最小对特征字典整理为 pair 列表与图像/base 特征。

    标准 row-level 键：
      text_final_mean [R,d], text_pool [R,d_t]（可选）, image_index [R],
      pair_id [R] + member [R]（A/B），或 variant_id [R]='pair|A'；
      category [R], subtype [R], text_length [R]（可选）, valid [R]（可选）。
    图像/base 键（可选但 shared 指标需要）：
      image_final_mean [N_img,d], image_pool [N_img,d_t],
      base_text_final_mean [N_img,d], base_text_pool [N_img,d_t]。
    """
    row_keys = [k for k in ('text_final_mean', 'text_pool') if k in blob]
    if not row_keys:
        raise ValueError('pair bundle 至少需要 text_final_mean 或 text_pool')
    n_rows = int(torch.as_tensor(blob[row_keys[0]]).shape[0])
    if 'image_index' not in blob:
        raise ValueError('pair bundle 缺少 image_index')
    img_index = torch.as_tensor(blob['image_index']).long().flatten()
    if int(img_index.numel()) != n_rows:
        raise ValueError(f'image_index 行数 {img_index.numel()} != 特征行数 {n_rows}')
    if 'member' in blob:
        members = [str(x).upper() for x in _as_list(blob['member'])]
        if 'pair_id' not in blob:
            raise ValueError('pair bundle 需要 pair_id + member，或 variant_id=pair|A')
        pair_ids = [str(x) for x in _as_list(blob['pair_id'])]
    elif 'variant_id' in blob:
        vids = [str(x) for x in _as_list(blob['variant_id'])]
        pair_ids, members = [], []
        for v in vids:
            if '|' not in v:
                raise ValueError(f'variant_id 需要 pair|A/B 形式，得到 {v!r}')
            pid, mem = v.rsplit('|', 1)
            pair_ids.append(pid)
            members.append(mem.upper())
    else:
        raise ValueError('pair bundle 需要 pair_id+member 或 variant_id=pair|A/B')
    if len(pair_ids) != n_rows or len(members) != n_rows:
        raise ValueError('pair_id/member 行数与特征不一致')
    category = [str(x) for x in _as_list(blob['category'])] if 'category' in blob else ['uncategorized'] * n_rows
    subtype = [str(x) for x in _as_list(blob['subtype'])] if 'subtype' in blob else category
    if len(category) != n_rows or len(subtype) != n_rows:
        raise ValueError('category/subtype 行数与特征不一致')
    lengths = torch.as_tensor(blob['text_length']).long().flatten() if 'text_length' in blob else None
    if lengths is not None and int(lengths.numel()) != n_rows:
        raise ValueError('text_length 行数与特征不一致')
    valid = torch.as_tensor(blob['valid']).bool().flatten() if 'valid' in blob else torch.ones(n_rows, dtype=torch.bool)
    if int(valid.numel()) != n_rows:
        raise ValueError('valid 行数与特征不一致')
    texts = [str(x) for x in _as_list(blob['text'])] if 'text' in blob else None
    if texts is not None and len(texts) != n_rows:
        texts = None

    def feat2d(key):
        if key not in blob:
            return None
        t = _tensor(blob[key])
        if t.ndim != 2:
            raise ValueError(f'{key} 需要 [N,d] 二维张量，得到 {tuple(t.shape)}')
        return t

    image_native = feat2d('image_final_mean')
    image_teacher = feat2d('image_pool')
    base_native = feat2d('base_text_final_mean')
    base_teacher = feat2d('base_text_pool')
    text_native = feat2d('text_final_mean')
    text_teacher = feat2d('text_pool')
    if image_native is not None and text_native is not None and image_native.size(1) != text_native.size(1):
        raise ValueError(f'image_final_mean dim {image_native.size(1)} != text_final_mean dim {text_native.size(1)}')
    if image_teacher is not None and text_teacher is not None and image_teacher.size(1) != text_teacher.size(1):
        raise ValueError(f'image_pool dim {image_teacher.size(1)} != text_pool dim {text_teacher.size(1)}')
    if image_native is not None and base_native is not None and base_native.size(0) != image_native.size(0):
        raise ValueError('base_text_final_mean 行数必须等于 image_final_mean 图像行数')
    if image_teacher is not None and base_teacher is not None and base_teacher.size(0) != image_teacher.size(0):
        raise ValueError('base_text_pool 行数必须等于 image_pool 图像行数')
    if image_native is not None:
        n_img = int(image_native.size(0))
    elif image_teacher is not None:
        n_img = int(image_teacher.size(0))
    else:
        n_img = int(img_index.max().item()) + 1 if int(img_index.numel()) else 0
    if n_img <= 0:
        raise ValueError('无法确定图像行数')

    groups: dict[tuple[str, int], dict[str, int]] = {}
    excluded = Counter()
    for r in range(n_rows):
        mem = members[r]
        if mem not in ('A', 'B'):
            excluded['bad_member'] += 1
            continue
        key = (pair_ids[r], int(img_index[r]))
        if mem in groups.setdefault(key, {}):
            excluded['duplicate_member'] += 1
        groups[key][mem] = r
    pairs = []
    for (pid, img), d in sorted(groups.items()):
        if 'A' not in d or 'B' not in d:
            excluded['incomplete'] += 1
            continue
        ra, rb = d['A'], d['B']
        if img < 0 or img >= n_img:
            excluded['image_index_out_of_range'] += 1
            continue
        if not (bool(valid[ra]) and bool(valid[rb])):
            excluded['invalid'] += 1
            continue
        if lengths is not None and int(text_len) > 0 and (int(lengths[ra]) >= int(text_len) or int(lengths[rb]) >= int(text_len)):
            excluded['truncated'] += 1
            continue
        if category[ra] != category[rb] or subtype[ra] != subtype[rb]:
            excluded['metadata_mismatch'] += 1
            continue
        pairs.append({
            'pair_id': pid, 'image_index': img,
            'category': category[ra], 'subtype': subtype[ra],
            'a_row': ra, 'b_row': rb,
            'text_a': texts[ra] if texts is not None else None,
            'text_b': texts[rb] if texts is not None else None,
            'length_a': int(lengths[ra]) if lengths is not None else None,
            'length_b': int(lengths[rb]) if lengths is not None else None,
        })
    return {
        'pairs': pairs, 'n_rows': n_rows, 'n_images': n_img,
        'excluded': {str(k): int(v) for k, v in sorted(excluded.items())},
        'image_native': image_native, 'image_teacher': image_teacher,
        'base_native': base_native, 'base_teacher': base_teacher,
        'text_native': text_native, 'text_teacher': text_teacher,
    }


def _build_reps(prep: dict, jl_dim: int, teacher_jl_seed: int):
    reps, skipped = {}, {}
    if prep['image_native'] is not None and prep['text_native'] is not None and prep['base_native'] is not None:
        reps['native_z'] = {'image': prep['image_native'].double(), 'text': prep['text_native'].double(), 'base': prep['base_native'].double()}
    else:
        skipped['native_z'] = '缺少 image_final_mean/text_final_mean/base_text_final_mean'
    if prep['image_teacher'] is not None and prep['text_teacher'] is not None and prep['base_teacher'] is not None:
        dim = int(jl_dim) if int(jl_dim) > 0 else (int(prep['image_native'].size(1)) if prep['image_native'] is not None else 256)
        reps['teacher_jl_ln'] = {
            'image': jl_layer_norm(prep['image_teacher'], dim, teacher_jl_seed),
            'text': jl_layer_norm(prep['text_teacher'], dim, teacher_jl_seed),
            'base': jl_layer_norm(prep['base_teacher'], dim, teacher_jl_seed),
        }
    else:
        skipped['teacher_jl_ln'] = '缺少 image_pool/text_pool/base_text_pool'
    return reps, skipped


def _run_rep(pairs: list[dict], rep: dict, n_img: int, *, seeds: list[int], rank: int, lam: float,
             shared_k: int, bootstrap: int, seed: int):
    n_pairs = len(pairs)
    img = rep['image']
    text = rep['text']
    base = rep['base']
    img_idx = torch.tensor([p['image_index'] for p in pairs], dtype=torch.long)
    yA_all = text[torch.tensor([p['a_row'] for p in pairs], dtype=torch.long)]
    yB_all = text[torch.tensor([p['b_row'] for p in pairs], dtype=torch.long)]
    len_a = torch.tensor([p['length_a'] if p['length_a'] is not None else -1 for p in pairs], dtype=torch.float64)
    len_b = torch.tensor([p['length_b'] if p['length_b'] is not None else -1 for p in pairs], dtype=torch.float64)
    pairs_by_img = [((img_idx == i).nonzero(as_tuple=False).squeeze(1)).tolist() for i in range(n_img)]
    acc = {k: torch.zeros(n_pairs, dtype=torch.float64) for k in PAIR_METRICS}
    cnt = torch.zeros(n_pairs, dtype=torch.float64)
    for split_seed in seeds:
        perm = torch.randperm(n_img, generator=torch.Generator().manual_seed(int(split_seed)))
        h = n_img // 2
        folds = [(perm[:h], perm[h:]), (perm[h:], perm[:h])]
        for tr_img, te_img in folds:
            tr_img = tr_img.sort().values
            te_img = te_img.sort().values
            fit = _fit_pca_cca(img, base, tr_img, rank, lam)
            xi_all = img - fit['mxi']
            base_centered = base - fit['myi']
            base_hit_all, base_margin_all = _retrieval_metrics(xi_all, base_centered, torch.arange(n_img))
            te_pairs = []
            for i in te_img.tolist():
                te_pairs.extend(pairs_by_img[i])
            if not te_pairs:
                continue
            te_pairs_t = torch.tensor(te_pairs, dtype=torch.long)
            yA = yA_all[te_pairs_t] - fit['myi']
            yB = yB_all[te_pairs_t] - fit['myi']
            yb = base[img_idx[te_pairs_t]] - fit['myi']
            delta = yA - yB
            kk = min(int(shared_k), int(fit['Ut'].size(1)))
            Qt = torch.linalg.qr(fit['Ut'][:, :kk])[0]
            proj = delta @ Qt
            d_norm = delta.norm(dim=1)
            frac = proj.square().sum(1) / d_norm.square().clamp_min(1e-18)
            frac = torch.where(d_norm > 1e-12, frac, torch.full_like(frac, float('nan')))
            hit_a, margin_a = _retrieval_metrics(xi_all, yA, img_idx[te_pairs_t])
            hit_b, margin_b = _retrieval_metrics(xi_all, yB, img_idx[te_pairs_t])
            vals = {
                'pair_change_cos': 1.0 - F.cosine_similarity(yA, yB, dim=1),
                'pair_shared_frac': frac,
                'pair_shared_norm': proj.norm(dim=1),
                'pair_private_norm': (delta - proj @ Qt.t()).norm(dim=1),
                'margin_A': margin_a,
                'margin_B': margin_b,
                'margin_diff': margin_a - margin_b,
                'hit_A': hit_a,
                'hit_B': hit_b,
                'hit_drop_A': base_hit_all[img_idx[te_pairs_t]] - hit_a,
                'hit_drop_B': base_hit_all[img_idx[te_pairs_t]] - hit_b,
                'change_cos_A': 1.0 - F.cosine_similarity(yb, yA, dim=1),
                'change_cos_B': 1.0 - F.cosine_similarity(yb, yB, dim=1),
                'length_A': len_a[te_pairs_t],
                'length_B': len_b[te_pairs_t],
                'delta_len_AB': len_a[te_pairs_t] - len_b[te_pairs_t],
            }
            for k, v in vals.items():
                acc[k][te_pairs_t] += v
            cnt[te_pairs_t] += 1.0
    for k in PAIR_METRICS:
        acc[k] = torch.where(cnt > 0, acc[k] / cnt.clamp_min(1.0), torch.full_like(acc[k], float('nan')))
    return acc, cnt


def _summarize_groups(pairs: list[dict], acc: dict, cnt: torch.Tensor, key_name: str):
    groups: dict[tuple[str, str], list[int]] = {}
    for i, p in enumerate(pairs):
        if float(cnt[i]) <= 0:
            continue
        if key_name == 'subtype':
            groups.setdefault((p['category'], p['subtype']), []).append(i)
        else:
            groups.setdefault((p['category'], p['category']), []).append(i)
    rows = []
    for (cat, sub), idxs in sorted(groups.items()):
        idx = torch.tensor(idxs, dtype=torch.long)
        row = {
            'category': cat, 'subtype': sub, 'n_pairs': int(idx.numel()),
            'n_images': int(len({pairs[i]['image_index'] for i in idxs})),
        }
        for k in PAIR_METRICS:
            v = acc[k][idx]
            row[k] = float(v.mean()) if torch.isfinite(v).any() else None
        rows.append(row)
    return rows


def _group_mask(pairs: list[dict], name: str) -> torch.Tensor:
    return torch.tensor([p['subtype'] == name or p['category'] == name for p in pairs], dtype=torch.bool)


def _teacher_native_diff(pairs: list[dict], acc_t: dict, acc_n: dict, cnt_t: torch.Tensor, cnt_n: torch.Tensor,
                         n_img: int, bootstrap: int, seed: int):
    img_idx = torch.tensor([p['image_index'] for p in pairs], dtype=torch.long)
    valid = (cnt_t > 0) & (cnt_n > 0)
    out = {'by_subtype': {}, 'by_category': {}}
    for key_name in ('subtype', 'category'):
        groups = {}
        for p in pairs:
            groups.setdefault((p['category'], p['subtype'] if key_name == 'subtype' else p['category']), None)
        for (cat, sub), _ in sorted(groups.items()):
            mask = valid & torch.tensor([
                (p['category'] == cat and (key_name == 'category' or p['subtype'] == sub)) for p in pairs
            ], dtype=torch.bool)
            if not bool(mask.any()):
                continue
            name = sub if key_name == 'subtype' else cat
            out[f'by_{key_name}'][name] = {
                k: _cluster_boot(acc_t[k] - acc_n[k], img_idx, mask, n_img, bootstrap, seed + idx)
                for idx, k in enumerate(KEY_METRICS)
            }
    return out


def run_pair_probe(bundle_path: str | Path, args) -> dict:
    blob = _load_blob(bundle_path)
    prep = prepare_pair_bundle(blob, text_len=int(getattr(args, 'text_len', 64) or 0))
    pairs = prep['pairs']
    coverage = pair_coverage(pairs)
    out = {
        'status': 'ok' if pairs else 'unavailable',
        'n_rows': int(prep['n_rows']), 'n_images': int(prep['n_images']),
        'n_pairs': len(pairs), 'excluded': prep['excluded'],
        'required_coverage': coverage,
        'representations': {}, 'skipped_representations': {},
        'teacher_minus_native': {}, 'contrasts': {},
        'boundary': BOUNDARY,
    }
    if not pairs:
        out['reason'] = 'no complete valid pair after filtering'
        return _clean(out)
    reps, skipped = _build_reps(prep, int(getattr(args, 'jl_dim', 0) or 0), int(getattr(args, 'teacher_jl_seed', 20261211)))
    out['skipped_representations'] = skipped
    seeds = [int(x) for x in str(getattr(args, 'seeds', '123,124,125')).split(',') if str(x).strip()]
    bootstrap = int(getattr(args, 'bootstrap', 2000) or 0)
    seed0 = int(getattr(args, 'seed', 0) or 0)
    accs, cnts = {}, {}
    for rep_name, rep in reps.items():
        acc, cnt = _run_rep(
            pairs, rep, int(prep['n_images']), seeds=seeds,
            rank=int(getattr(args, 'cca_rank', 64)), lam=float(getattr(args, 'cca_lambda', 1.0)),
            shared_k=int(getattr(args, 'shared_k', 32)), bootstrap=bootstrap, seed=seed0,
        )
        accs[rep_name], cnts[rep_name] = acc, cnt
        out['representations'][rep_name] = {
            'status': 'ok',
            'n_pairs_valid': int((cnt > 0).sum()),
            'by_category': _summarize_groups(pairs, acc, cnt, 'category'),
            'by_subtype': _summarize_groups(pairs, acc, cnt, 'subtype'),
        }
    if 'teacher_jl_ln' in accs and 'native_z' in accs:
        out['teacher_minus_native'] = _teacher_native_diff(
            pairs, accs['teacher_jl_ln'], accs['native_z'], cnts['teacher_jl_ln'], cnts['native_z'],
            int(prep['n_images']), bootstrap, seed0 + 1000,
        )
    contrasts = []
    for spec in getattr(args, 'contrast', None) or []:
        text = str(spec)
        if ':' not in text:
            continue
        a_name, b_name = [x.strip() for x in text.split(':', 1)]
        if not a_name or not b_name:
            continue
        contrasts.append((a_name, b_name))
    if contrasts:
        img_idx = torch.tensor([p['image_index'] for p in pairs], dtype=torch.long)
        for rep_name, acc in accs.items():
            cnt = cnts[rep_name]
            valid = cnt > 0
            cd = {}
            for a_name, b_name in contrasts:
                mask_a = valid & _group_mask(pairs, a_name)
                mask_b = valid & _group_mask(pairs, b_name)
                if not bool(mask_a.any()) or not bool(mask_b.any()):
                    continue
                cd[f'{a_name}_minus_{b_name}'] = {
                    k: _paired_group_diff(acc[k], img_idx, mask_a, mask_b, int(prep['n_images']), bootstrap, seed0 + idx)
                    for idx, k in enumerate(KEY_METRICS)
                }
            out['contrasts'][rep_name] = cd
    return _clean(out)


def run_sample_level(feature_specs: dict[str, str], args) -> dict:
    if not feature_specs:
        return {'status': 'unavailable', 'reason': 'no --features', 'arms': {}, 'geometry': {}}
    ns = Namespace(
        features=[f'{k}={v}' for k, v in feature_specs.items()],
        baseline=next(iter(feature_specs)),
        image_key=str(getattr(args, 'image_key', 'image_final_mean')),
        text_key=str(getattr(args, 'text_key', 'text_final_mean')),
        teacher_image_key=str(getattr(args, 'teacher_image_key', 'image_pool')),
        teacher_text_key=str(getattr(args, 'teacher_text_key', 'text_pool')),
        text_length_key=str(getattr(args, 'text_length_key', 'text_length')),
        text_tokens_key=str(getattr(args, 'text_tokens_key', 'text_z')),
        text_valid_key=str(getattr(args, 'text_valid_key', 'text_valid')),
        eval_pt=str(getattr(args, 'eval_pt', '') or ''),
        slices_json='', contrast=[],
        csls_k=int(getattr(args, 'csls_k', 10)),
        length_bins=1, frame_ks='', frame_fit_frac=0.5, frame_max_rows=0, frame_ridge=0.001,
        slice_min_n=8, bootstrap=int(getattr(args, 'bootstrap', 2000)),
        seed=int(getattr(args, 'seed', 0)),
        max_rows=int(getattr(args, 'max_rows', 0)),
        max_token_rows=10000,
        caption_min_df=int(getattr(args, 'caption_min_df', 12)),
        caption_max_df=float(getattr(args, 'caption_max_df', 0.5)),
        caption_top_words=int(getattr(args, 'caption_top_words', 40)),
        external_json=[], output='',
    )
    bench = _frozen_z_bench_run(ns)
    return {
        'status': 'ok',
        'source': 'frozen_z_bench.semantic_alignment',
        'n_arms': len(feature_specs),
        'arms': bench['tracks']['semantic_alignment']['arms'],
        'geometry': bench['tracks']['geometry_anticollapse']['arms'],
        'provenance': bench['provenance'],
        'warnings': bench['warnings'],
        'boundary': bench['boundary'],
    }


def run_probe(args) -> dict:
    feature_specs = _parse_named_specs(getattr(args, 'features', None), '--features')
    pair_specs = _parse_named_specs(getattr(args, 'pairs', None), '--pairs')
    if not feature_specs and not pair_specs:
        raise ValueError('至少需要 --features 或 --pairs')
    report = {
        'schema': SCHEMA,
        'args': _clean(vars(args) if isinstance(args, Namespace) else dict(args)),
        'track_status': {},
        'provenance': {'features': {}, 'pairs': {}},
        'sample_level_semantic_alignment': None,
        'counterfactual_alignment': {'arms': {}},
        'boundary': BOUNDARY,
    }
    for name, path in feature_specs.items():
        report['provenance']['features'][name] = {'path': str(path), 'sha256': _sha256(path)}
    for name, path in pair_specs.items():
        report['provenance']['pairs'][name] = {'path': str(path), 'sha256': _sha256(path)}
    if feature_specs:
        sample = run_sample_level(feature_specs, args)
        report['sample_level_semantic_alignment'] = sample
        report['track_status']['sample_level_semantic_alignment'] = sample.get('status', 'ok')
    else:
        report['sample_level_semantic_alignment'] = {'status': 'unavailable', 'reason': 'no --features'}
        report['track_status']['sample_level_semantic_alignment'] = 'unavailable'
    if pair_specs:
        statuses = []
        for name, path in pair_specs.items():
            result = run_pair_probe(path, args)
            report['counterfactual_alignment']['arms'][name] = result
            statuses.append(result.get('status', 'ok'))
        report['track_status']['counterfactual_alignment'] = (
            'ok' if statuses and all(s == 'ok' for s in statuses) else
            'partial' if any(s == 'ok' for s in statuses) else (statuses[0] if statuses else 'unavailable')
        )
    else:
        report['counterfactual_alignment']['arms'] = {}
        report['counterfactual_alignment']['status'] = 'unavailable'
        report['counterfactual_alignment']['reason'] = 'no --pairs'
        report['track_status']['counterfactual_alignment'] = 'unavailable'
    pair_arms = (report.get('counterfactual_alignment') or {}).get('arms') or {}
    missing_cats, missing_subs = set(), set()
    pair_coverage_ok = bool(pair_arms)
    for arm in pair_arms.values():
        cov = arm.get('required_coverage') or {}
        pair_coverage_ok = pair_coverage_ok and bool(cov.get('coverage_ok'))
        missing_cats.update(cov.get('missing_categories') or [])
        missing_subs.update(cov.get('missing_subtypes') or [])
    sample_ok = report['track_status'].get('sample_level_semantic_alignment') == 'ok'
    counterfactual_ok = report['track_status'].get('counterfactual_alignment') == 'ok'
    report['ckpt_check'] = {
        'id': CKPT_CHECK_ID,
        'version': SCHEMA,
        'mandatory': bool(MANDATORY_CKPT_CHECK),
        'entrypoint': CKPT_CHECK_ENTRYPOINT,
        'status': 'pass' if (sample_ok and counterfactual_ok and pair_coverage_ok) else 'incomplete',
        'sample_level_ok': bool(sample_ok),
        'counterfactual_ok': bool(counterfactual_ok),
        'pair_coverage_ok': bool(pair_coverage_ok),
        'missing_categories': sorted(missing_cats),
        'missing_subtypes': sorted(missing_subs),
        'required_categories': list(MANDATORY_PAIR_CATEGORIES),
        'required_subtypes': list(MANDATORY_PAIR_SUBTYPES),
        'optional_subtypes': list(OPTIONAL_PAIR_SUBTYPES),
        'gate_rule': 'pass 要求 sample-level ok、counterfactual ok 且必检类别/子类型齐全；缺失即 incomplete，不得声称语义边界通过。',
        'note': 'P0 可见事实应正 margin_diff；P1 era 应强于 exact year（exact year 近零）；P2 主观/P3 evidential 若仍影响对齐即泄漏；number 为可预测细节完整性哨兵；neutral 为词面/长度对照。',
    }
    return _clean(report)


def self_test(seed: int = 0) -> dict:
    """合成特征 + 最小对端到端自检；不依赖外部文件。"""
    import tempfile
    from argparse import Namespace

    g = torch.Generator(device='cpu').manual_seed(int(seed))
    n_img, d, dt, r_shared = 64, 24, 32, 4
    s = torch.randn(n_img, r_shared, generator=g)
    ai = torch.randn(d, r_shared, generator=g)
    at = ai + 0.05 * torch.randn(d, r_shared, generator=g)
    zi = s @ ai.t() + 0.05 * torch.randn(n_img, d, generator=g) + 0.2 * torch.randn(d, generator=g)
    zt_base = s @ at.t() + 0.05 * torch.randn(n_img, d, generator=g) + 0.2 * torch.randn(d, generator=g)
    bi = torch.randn(dt, r_shared, generator=g)
    bt = bi + 0.05 * torch.randn(dt, r_shared, generator=g)
    pi = s @ bi.t() + 0.05 * torch.randn(n_img, dt, generator=g)
    pt_base = s @ bt.t() + 0.05 * torch.randn(n_img, dt, generator=g)
    rows_text, rows_pool = [], []
    img_index, pair_id, member, category, subtype, lengths = [], [], [], [], [], []
    sub_to_cat = {
        'detail_object': 'visual_detail', 'detail_color': 'visual_detail',
        'detail_number': 'visual_detail', 'detail_action': 'visual_detail',
        'era_2018_vs_1988': 'era', 'year_2018_vs_2019': 'exact_year',
        'trip_vs_party': 'situational', 'friend_vs_stranger': 'social',
        'memorable_vs_ordinary': 'subjective', 'loved_vs_disliked': 'subjective',
        'reportedly_vs_plain': 'evidential', 'style_appears_seems': 'style',
        'neutral_photo_picture': 'neutral',
    }
    for i in range(n_img):
        # visual detail: A 朝图像方向，B 背离图像方向
        a_v, b_v = zt_base[i] + 0.8 * zi[i], zt_base[i] - 0.8 * zi[i]
        a_vt, b_vt = pt_base[i] + 0.8 * pi[i], pt_base[i] - 0.8 * pi[i]
        # neutral：小幅非共享扰动
        noise = 0.05 * torch.randn(d, generator=g)
        a_n, b_n = zt_base[i] + noise, zt_base[i] - noise
        noise_t = 0.05 * torch.randn(dt, generator=g)
        a_nt, b_nt = pt_base[i] + noise_t, pt_base[i] - noise_t
        for sub in MANDATORY_PAIR_SUBTYPES:
            cat = sub_to_cat[sub]
            if sub.startswith('detail_'):
                ta, tb, pa, pb = a_v, b_v, a_vt, b_vt
            else:
                ta, tb, pa, pb = a_n, b_n, a_nt, b_nt
            for mem, tx, pl in (('A', ta, pa), ('B', tb, pb)):
                rows_text.append(tx)
                rows_pool.append(pl)
                img_index.append(i)
                pair_id.append(f'{sub}_{i}')
                member.append(mem)
                category.append(cat)
                subtype.append(sub)
                lengths.append(12)
    pair_blob = {
        'text_final_mean': torch.stack(rows_text),
        'text_pool': torch.stack(rows_pool),
        'image_final_mean': zi,
        'image_pool': pi,
        'base_text_final_mean': zt_base,
        'base_text_pool': pt_base,
        'image_index': torch.tensor(img_index, dtype=torch.long),
        'pair_id': pair_id, 'member': member,
        'category': category, 'subtype': subtype,
        'text_length': torch.tensor(lengths, dtype=torch.long),
    }
    sample_blob = {
        'image_final_mean': zi, 'text_final_mean': zt_base,
        'image_pool': pi, 'text_pool': pt_base,
        'text_length': torch.full((n_img,), 12, dtype=torch.long),
        'meta': {'eval_sha256': 'synthetic', 'ckpt': 'synthetic-self-test'},
    }
    captions = [f'scene {i} common alpha beta' for i in range(n_img)]
    with tempfile.TemporaryDirectory(prefix='semantic_alignment_probe_') as td:
        td_path = Path(td)
        pair_path = td_path / 'pairs.pt'
        feat_path = td_path / 'features.pt'
        eval_path = td_path / 'eval.pt'
        torch.save(pair_blob, pair_path)
        torch.save(sample_blob, feat_path)
        torch.save({'captions': captions}, eval_path)
        args = Namespace(
            features=[f'a={feat_path}'], pairs=[f'a={pair_path}'], eval_pt=str(eval_path),
            image_key='image_final_mean', text_key='text_final_mean',
            teacher_image_key='image_pool', teacher_text_key='text_pool',
            text_length_key='text_length', text_tokens_key='text_z', text_valid_key='text_valid',
            csls_k=8, bootstrap=200, seed=int(seed), max_rows=0,
            caption_min_df=4, caption_max_df=0.8, caption_top_words=20,
            seeds='123,124', cca_rank=8, cca_lambda=1.0, shared_k=4,
            teacher_jl_seed=20261211, jl_dim=0, text_len=64, contrast=['visual_detail:neutral'],
            threads=2, output='', self_test=False,
        )
        report = run_probe(args)
        text = json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)
        saved = json.loads(text)
        pair_arm = saved['counterfactual_alignment']['arms']['a']
        native = {r['subtype']: r for r in pair_arm['representations']['native_z']['by_subtype']}
        teacher = {r['subtype']: r for r in pair_arm['representations']['teacher_jl_ln']['by_subtype']}
        sem_arm = saved['sample_level_semantic_alignment']['arms']['a']
        raw_top1 = sem_arm['variants']['raw']['retrieval']['mean_top1']
        chance = sem_arm['chance_top1']
        checks = {
            'schema_ok': saved.get('schema') == SCHEMA,
            'both_tracks_ok': saved['track_status'].get('sample_level_semantic_alignment') == 'ok'
                              and saved['track_status'].get('counterfactual_alignment') == 'ok',
            'visual_change_gt_neutral': native['detail_color']['pair_change_cos'] > 2.0 * native['neutral_photo_picture']['pair_change_cos'],
            'visual_margin_positive': native['detail_color']['margin_diff'] > 0.0,
            'teacher_visual_margin_positive': teacher['detail_color']['margin_diff'] > 0.0,
            'sample_level_above_chance': raw_top1 > chance,
            'teacher_native_diff_present': bool(pair_arm.get('teacher_minus_native', {}).get('by_subtype')),
            'contrast_present': bool(pair_arm.get('contrasts', {}).get('native_z')),
            'ckpt_check_pass': (saved.get('ckpt_check') or {}).get('status') == 'pass',
        }
        return _clean({
            'self_test': 'PASS' if all(checks.values()) else 'FAIL',
            'checks': checks,
            'native_visual': {k: native['detail_color'].get(k) for k in ('pair_change_cos', 'pair_shared_frac', 'margin_diff', 'hit_A', 'hit_B')},
            'native_neutral': {k: native['neutral_photo_picture'].get(k) for k in ('pair_change_cos', 'pair_shared_frac', 'margin_diff')},
            'teacher_visual': {k: teacher['detail_color'].get(k) for k in ('pair_change_cos', 'pair_shared_frac', 'margin_diff')},
            'sample_level_mean_top1': raw_top1,
            'chance_top1': chance,
            'ckpt_check': saved.get('ckpt_check'),
            'boundary': BOUNDARY,
        })
