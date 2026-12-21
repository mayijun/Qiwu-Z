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

重大架构问题（C782/C783；2026-12-21 边界修正；后续实验必须显式考虑，不能再用旧口径默认 Z 已干净）：

目标架构要求 **Z 承载同模态与跨模态两类可预测/可推理语义**（decoder 只读 Z）；其中
跨模态可预测/可推理成分需要跨模态对齐，同模态可预测/可推理成分进入 Z 的模态私有
成分、不参与跨模态对齐（没有对齐对象），否则 decoder 会遗漏重要信息；对应机器人/
人类特性：遮住耳朵（缺一个模态通道）时，人既能用视觉补全跨模态信息，也能补全
同模态的空间/时序想象。只有既非同模态也非跨模态可预测/可推理的细节才由 encoder
丢弃、decoder 在生成时结合先验/随机性补全。“可预测”包括可推理性，且不是二值，必须按可预测程度分层，不能把
背景/时代/情境与纯主观文本混为一类：

- **P0 直接可见/可接地事实**：物体、颜色、数量、动作、空间关系。应进入 Z 的共享
  对齐成分，且图像-文本对齐应对正确事实有正 ``margin_diff``；共享子空间占比应较高；
  ``number`` 是完整性哨兵（可预测但 Z 不敏感即信息遗漏）。
- **P1 背景/时代/情境可推理信息**：时代/年代、场景/事件类型、社会关系等。
  可预测/可推理程度是渐变的：例如“2018”作为时代背景可能由服饰/建筑/画质线索
  推理，但“2018 vs 2019”的精确年份视觉不可恢复；“旅行”“朋友拍照”是条件可预测的
  情境/关系信息。应单独报告，不能直接判为不可预测污染；exact year 若由文本同模态
  可预测（文本明确写出年份），应保留在 Z 的文本私有成分供文本 decoder 使用，但不应
  要求图像跨模态对齐。2018 vs 2019 是精确年份对照，不是时代推断正例；时间推断应使用
  多档时间差（如 1y/5y/10y/30y）并尽量控制图像内容。
- **P2 主观评价/叙事/文本描绘**：难忘、美、无聊、摄影师喜好、情绪评价。跨模态
  明确不可预测，不应进入共享对齐成分；若同模态文本上下文可预测/可推理，可保留在
  Z 的文本私有成分供文本 decoder 使用。只有当它显著改变共享对齐成分或图像-文本
  对齐时才是泄漏。
- **P3 表层风格/格式/来源语气**：句式、语气、长度、标点、``reportedly`` /
  “朋友说”这类 evidential framing。不是图像语义，不应影响跨模态对齐；若同模态
  文本上下文可预测/可推理，可保留在 Z 的文本私有成分；``neutral`` 是词面/长度对照。

C782 的 ``meta`` 模板混了 P1/P2/P3（``reportedly taken in 2018`` = evidential +
年份/时代；``A friend said this was a memorable trip`` = 来源归因 + 情境 + 主观），
所以不能整体称为“不可预测信息混入”。C783 最小对拆解（C753 native）显示：
object/color 有显著正 ``margin_diff`` 且 shared 占比高；number 近乎无感（可预测
细节被漏掉）；era 远强于 exact year（后者跨模态近零）；trip/friend 有正对齐偏好
（可能是背景可推理信息）；subjective/evidential 仍有非零变化，但需按同模态/跨模态
2×2 分层判断它落在共享对齐成分还是模态私有成分：只有改变跨模态对齐成分或图像-
文本 margin 才是跨模态泄漏，若仅存在于模态私有成分则可作为同模态可预测信息保留；
neutral 同义词本身有 ``change_cos`` 但无对齐偏好。因此不能用单一 retrieval top1 或
单一 ``change_cos`` 判断 Z 是否干净，必须同时看类别分层、``margin_diff``、
shared/private 投影、``hit``/``hit_drop``、同模态/跨模态可预测性分层与 neutral 词面/
长度对照。

必检协议（每个新/发布 ckpt 在语义/默认化验收前必须运行）：
``dev/probe.py semantic_alignment --features ... --pairs ...``；必须同时提供
sample-level 特征包与覆盖 P0-P3 必检类别/子类型的最小对 bundle，并检查报告中的
``ckpt_check.status == 'pass'`` 与 ``ckpt_check.pair_coverage_ok``。缺失必检类别/
子类型时状态为 ``incomplete``，不得声称语义边界通过；``--strict-ckpt-check`` 可让
CLI 在 incomplete 时返回非零。完整协议与证据见
``experiments/2026-12-20_c783-minimal-pair-counterfactual/README.md`` 与
``experiments/2026-12-20_c782-controlled-caption-counterfactual/README.md``。

连续分数与不确定性（2026-12-21）：
``semantic_alignment`` 的 counterfactual 轨输出按 subtype/category/overall 的
``continuous_scores``（cross_modal_alignment_margin、cross_modal_preference_rate、
shared_semantic_fraction、pair_change_score、hit_A_rate、hit_B_rate、change_cos_A/B）
与按图像聚类的 bootstrap ``uncertainty``（se、ci95、ci_width、n_pairs、n_images、
boot_reps）；sample-level 轨输出 retrieval 连续指标及独立行 bootstrap ``uncertainty``。
当前 bundle 没有同模态上下文/目标，``same_modal_retention`` 与
``predictability_inferability`` 明确标记 ``not_measured``；不输出硬 pass/fail 语义标签，
``ckpt_check.status`` 仅表示数据/覆盖齐全。

边界：所有读数都是固定行/有限样本上的描述统计；caption 词重叠和最小对类别是
操作代理，不是语义真值；P1 的可预测性、同模态可预测性尚未由外部 VLM/人工独立
标定；**可预测/可推理边界是连续、模糊、含噪声的**（依赖模型容量、上下文与数据
分布，人类标注与训练 caption 本身也含语义噪声），不能硬编码为二值分区；
**共享/私有可分离性由学习与实验决定，架构不预设固定子空间划分**；PCA-CCA
shared/private 是线性二阶操作分解，不是语义 oracle；不训练、不改权重，不证明
因果或 decoder 生成能力；同模态可预测性需另设同模态 probe/掩码/重建门验收。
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
    'operational proxies, not verified predictability/inferability labels; same-modal and '
    'cross-modal predictability are not independently calibrated; PCA-CCA shared/private '
    'projection is a linear second-order decomposition, not a semantic oracle; alignment '
    'is evaluated on cross-modal predictable components, while same-modal predictable '
    'content may reside in Z modal-private components; predictability/inferability '
    'boundary is graded, fuzzy and noisy, and shared/private separability is learned '
    'rather than an architectural premise; no training, no weight changes, no causal or '
    'decoder-generation proof'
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
SAME_MODAL_METRICS = (
    'context_target_cos', 'context_target_mse', 'readout_cos', 'readout_r2',
    'change_cos', 'change_norm',
    'decoder_ce', 'decoder_ce_base', 'decoder_ce_delta',
    'decoder_top1', 'decoder_top1_base', 'decoder_top1_delta',
    'same_modal_predictability', 'cross_modal_predictability',
)
SAME_MODAL_KEY_METRICS = (
    'context_target_cos', 'readout_cos', 'readout_r2', 'change_cos',
    'decoder_ce_delta', 'decoder_top1_delta',
)
SAME_MODAL_CONTINUOUS_SCORE_DEFS = {
    'same_modal_context_cos': 'mean(cos(context, target))：同模态上下文与目标的表示一致性',
    'same_modal_readout_cos': 'cross-fit 岭读出预测与目标的余弦（同模态可预测/保留代理）',
    'same_modal_readout_r2': 'cross-fit 岭读出 held-out R²（同模态可预测/保留代理）',
    'same_modal_change_cos': 'mean(1 - cos(base, target))：同模态改写引起的变化幅度',
    'same_modal_decoder_ce_delta': 'mean(decoder_ce - decoder_ce_base)：decoder 对同模态可预测内容的消费变化（负=更好）',
    'same_modal_decoder_top1_delta': 'mean(decoder_top1 - decoder_top1_base)：decoder 对同模态可预测内容的 top1 变化',
    'same_modal_predictability': 'mean(same_modal_predictability)：若 bundle 提供连续同模态可预测性分数',
    'cross_modal_predictability': 'mean(cross_modal_predictability)：若 bundle 提供连续跨模态可预测性分数',
}
EXPECTED_ROLE_PRIOR = {
    'detail_object': 'shared_aligned',
    'detail_color': 'shared_aligned',
    'detail_number': 'shared_aligned',
    'detail_action': 'shared_aligned',
    'detail_relation': 'shared_aligned',
    'era_2018_vs_1988': 'shared_aligned',
    'year_2018_vs_2019': 'modal_private',
    'trip_vs_party': 'shared_aligned',
    'friend_vs_stranger': 'shared_aligned',
    'memorable_vs_ordinary': 'modal_private',
    'loved_vs_disliked': 'modal_private',
    'reportedly_vs_plain': 'modal_private',
    'style_appears_seems': 'modal_private',
    'neutral_photo_picture': 'control',
}
MODAL_PRIVATE_SUBTYPES = tuple(k for k, v in EXPECTED_ROLE_PRIOR.items() if v == 'modal_private')
REQUIRED_TRACKS = (
    'sample_level_semantic_alignment',
    'counterfactual_alignment',
    'same_modal_alignment',
    'decoder_retention',
    'modality_drop',
)
REQUIRED_AXES = ('same_modal_retention', 'predictability_inferability')
PAIR_MIN_PAIRS_PER_SUBTYPE = 16
PAIR_MIN_IMAGES_PER_SUBTYPE = 8
PREDICTABILITY_SCORE_THRESHOLD = 0.5
MANDATORY_CKPT_CHECK = True
CKPT_CHECK_ID = 'semantic_alignment'
CKPT_CHECK_ENTRYPOINT = 'dev/probe.py semantic_alignment'
PREDICTABILITY_AXES = {
    'same_modal': '同模态上下文可预测/可推理（本模态语境、遮挡、指代、风格等）',
    'cross_modal': '跨模态可预测/可推理（可由另一模态预测/接地）',
    'residual': '同模态与跨模态都不可预测/不可推理（由 decoder 先验/随机性补全）',
}
Z_ADMISSION_SCOPES = {
    'shared_aligned': '跨模态可预测/可推理：进入 Z 的共享对齐内容，参与跨模态对齐',
    'modal_private': '同模态可预测/可推理、跨模态不可预测：进入 Z 的模态私有内容，不参与跨模态对齐，供本模态 decoder 使用',
    'decoder_prior': '同模态与跨模态都不可预测/不可推理：不进入 Z，由 decoder 先验/随机性补全',
}
PREDICTABILITY_BOUNDARY_NOTE = (
    '可预测/可推理边界是连续、模糊、模型/数据相关且含噪声的，不是二值分区；'
    '共享/私有可分离性是学习结果，架构不预设固定子空间划分。'
)
CI_LEVEL = 0.95
CONTINUOUS_SCORE_DEFS = {
    'cross_modal_alignment_margin': 'mean(margin_A - margin_B)：跨模态对齐偏好的连续值，正=偏向正确成员',
    'cross_modal_preference_rate': 'mean(margin_diff > 0)：连续偏好率（0-1）',
    'shared_semantic_fraction': 'mean(pair_shared_frac)：最小对变化落在 shared CCA 子空间的比例（线性代理，0-1）',
    'private_semantic_fraction': 'mean(1 - pair_shared_frac)：最小对变化落在线性 CCA private 补空间的比例（线性代理，0-1）',
    'pair_change_score': 'mean(pair_change_cos)：最小对改写引起的文本表示变化（连续）',
    'hit_A_rate': 'mean(hit_A)：A 成员检索命中率（0-1）',
    'hit_B_rate': 'mean(hit_B)：B 成员检索命中率（0-1）',
    'change_cos_A': 'mean(change_cos_A)：A 相对 base 的变化（连续）',
    'change_cos_B': 'mean(change_cos_B)：B 相对 base 的变化（连续）',
}
UNMEASURED_AXES = {
    'same_modal_retention': {
        'status': 'not_measured',
        'reason': '当前最小对 bundle 没有同模态上下文/目标；需 --same-modal 同模态 context/target bundle，或同模态 masked prediction/reconstruction 门',
        'measured_when': 'same_modal_alignment track status=ok',
    },
    'predictability_inferability': {
        'status': 'not_measured',
        'reason': '当前 probe 未直接估计条件可预测性/可推理性；需 pair bundle 提供 cross_modal_predictability，且 same-modal bundle 提供 same_modal_predictability，或 held-out 条件期望/KRR',
        'measured_when': 'pair 与 same-modal bundle 均提供连续可预测性分数',
    },
}
UNCERTAINTY_METHOD = {
    'method': 'cluster_bootstrap_by_image',
    'ci_level': CI_LEVEL,
    'cluster_unit': 'image_index',
    'note': '按图像聚类的 bootstrap；区间宽度/标准误反映有限样本不确定性，不替代独立 seed 或总体泛化证据。',
}
PREDICTABILITY_TIERS = {
    'P0_visual_groundable': {
        'label': '直接可见/可接地事实',
        'categories': ['visual_detail'],
        'required_subtypes': ['detail_object', 'detail_color', 'detail_number', 'detail_action'],
        'cross_modal_predictability': 'expected',
        'same_modal_predictability': 'expected',
        'z_admission': 'shared_aligned',
        'alignment_expected': 'positive_margin_diff',
        'expected': '进入 Z 的共享对齐成分；共享子空间占比高，图像对齐应对正确事实有正 margin_diff；number 是完整性哨兵（若同模态/跨模态可预测但 Z 不敏感，说明 Z 漏掉应保留信息）。',
    },
    'P1_background_inferable': {
        'label': '背景/时代/情境可推理信息（渐变）',
        'categories': ['era', 'exact_year', 'situational', 'social'],
        'required_subtypes': ['era_2018_vs_1988', 'year_2018_vs_2019', 'trip_vs_party', 'friend_vs_stranger'],
        'cross_modal_predictability': 'gradient',
        'same_modal_predictability': 'gradient',
        'z_admission': 'shared_aligned_when_cross_modal_inferable; modal_private_when_same_modal_only',
        'alignment_expected': 'era_stronger_than_exact_year; exact_year_near_zero_cross_modal',
        'expected': '可预测/可推理程度渐变：era 应强于 exact year（后者跨模态近零）；trip/friend 可有条件保留并影响对齐；exact year 若由文本同模态可预测（文本明确写出年份），应保留在 Z 的文本私有成分供文本 decoder 使用，但不应要求图像跨模态对齐；不能整体判为不可预测污染。',
    },
    'P2_subjective_text': {
        'label': '主观评价/叙事/文本描绘',
        'categories': ['subjective'],
        'required_subtypes': ['memorable_vs_ordinary', 'loved_vs_disliked'],
        'cross_modal_predictability': 'unpredictable_expected',
        'same_modal_predictability': 'to_measure',
        'z_admission': 'modal_private_if_same_modal_predictable',
        'alignment_expected': 'no_cross_modal_alignment',
        'expected': '跨模态明确不可预测，不应进入共享对齐成分；若同模态文本上下文可预测/可推理，可保留在 Z 的文本私有成分供文本 decoder 使用；只有当它显著改变共享对齐成分或图像-文本 margin 时才是泄漏。',
    },
    'P3_style_evidential': {
        'label': '表层风格/格式/来源语气',
        'categories': ['evidential', 'style', 'neutral'],
        'required_subtypes': ['reportedly_vs_plain', 'style_appears_seems', 'neutral_photo_picture'],
        'cross_modal_predictability': 'unpredictable_expected',
        'same_modal_predictability': 'expected',
        'z_admission': 'modal_private_if_same_modal_predictable',
        'alignment_expected': 'no_cross_modal_alignment',
        'expected': '纯风格/中性词面跨模态对齐应近零；若同模态文本上下文可预测/可推理（句式/语气/evidential framing），可保留在 Z 的文本私有成分供文本 decoder 使用，不参与跨模态对齐；evidential 若改变共享对齐成分或图像对齐即为来源语气泄漏；neutral 是词面/长度对照。',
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
    '--pairs name=path：含 image_final_mean/image_pool/base_text_* 与覆盖 P0-P3 最小对行的 bundle；可选 cross_modal_predictability/same_modal_predictability 连续分数',
    '--same-modal name=path：同模态 context/target 特征 bundle（context_final_mean/target_final_mean，可选 base_final_mean、decoder_ce/decoder_ce_base/decoder_top1/decoder_top1_base 与可预测性分数）',
    '--modality-drop name=path：模态缺失干预 bundle（context_final_mean/target_final_mean + condition/task/modality，condition 至少含 full 与一个 drop/mask/shuffle/zero 条件）',
)


def z_admission_scope(same_modal_predictable: bool, cross_modal_predictable: bool) -> str:
    """2×2 粗略操作标签：跨模态可预测优先共享对齐；否则同模态可预测留私有；都不可预测交 decoder 先验。

    实际可预测/可推理边界是连续、含噪、模型相关的，不是硬分区；共享/私有可分离性由学习决定。
    """
    if cross_modal_predictable:
        return 'shared_aligned'
    if same_modal_predictable:
        return 'modal_private'
    return 'decoder_prior'


def expected_role_for_subtype(subtype: str) -> str:
    """按 P0-P3 先验返回期望功能角色；未知 subtype 返回 'unknown'（不是语义真值）。"""
    return EXPECTED_ROLE_PRIOR.get(str(subtype), 'unknown')


def _pair_role_summary(pairs: list[dict], threshold: float = PREDICTABILITY_SCORE_THRESHOLD) -> dict:
    """把可选的连续可预测性分数映射为 2×2 measured_role，并与 subtype 先验角色对比。"""
    counts = Counter()
    n_measured = 0
    for p in pairs:
        exp = expected_role_for_subtype(p.get('subtype', ''))
        cm = p.get('cross_modal_predictability')
        sm = p.get('same_modal_predictability')
        if cm is not None and sm is not None and math.isfinite(float(cm)) and math.isfinite(float(sm)):
            meas = z_admission_scope(float(sm) >= threshold, float(cm) >= threshold)
            n_measured += 1
        else:
            meas = 'not_measured'
        counts[(exp, meas)] += 1
    if not pairs:
        status = 'not_measured'
    elif n_measured == len(pairs):
        status = 'measured'
    elif n_measured == 0:
        status = 'not_measured'
    else:
        status = 'partial'
    agreements = sum(v for (exp, meas), v in counts.items() if meas != 'not_measured' and exp == meas)
    return {
        'predictability_scores_status': status,
        'threshold': float(threshold),
        'n_pairs': len(pairs),
        'n_measured': int(n_measured),
        'agreement_rate': float(agreements / n_measured) if n_measured else None,
        'counts': [
            {'expected_role': exp, 'measured_role': meas, 'n_pairs': int(v)}
            for (exp, meas), v in sorted(counts.items())
        ],
    }


def ckpt_check_manifest() -> dict:
    """每个 ckpt 必检项的机器可读登记（供文档/验收脚本引用）。"""
    return _clean({
        'id': CKPT_CHECK_ID,
        'version': SCHEMA,
        'mandatory': bool(MANDATORY_CKPT_CHECK),
        'entrypoint': CKPT_CHECK_ENTRYPOINT,
        'required_inputs': list(CKPT_CHECK_REQUIRED_INPUTS),
        'required_tracks': list(REQUIRED_TRACKS),
        'required_axes': list(REQUIRED_AXES),
        'required_pair_categories': list(MANDATORY_PAIR_CATEGORIES),
        'required_pair_subtypes': list(MANDATORY_PAIR_SUBTYPES),
        'optional_pair_subtypes': list(OPTIONAL_PAIR_SUBTYPES),
        'coverage_requirements': {
            'min_pairs_per_subtype': PAIR_MIN_PAIRS_PER_SUBTYPE,
            'min_images_per_subtype': PAIR_MIN_IMAGES_PER_SUBTYPE,
        },
        'predictability_axes': PREDICTABILITY_AXES,
        'z_admission_scopes': Z_ADMISSION_SCOPES,
        'expected_role_prior': EXPECTED_ROLE_PRIOR,
        'predictability_boundary_note': PREDICTABILITY_BOUNDARY_NOTE,
        'predictability_tiers': PREDICTABILITY_TIERS,
        'continuous_score_definitions': CONTINUOUS_SCORE_DEFS,
        'same_modal_continuous_score_definitions': SAME_MODAL_CONTINUOUS_SCORE_DEFS,
        'same_modal_metrics': list(SAME_MODAL_METRICS),
        'modal_private_subtypes': list(MODAL_PRIVATE_SUBTYPES),
        'decoder_retention_metrics': [
            'decoder_ce', 'decoder_ce_base', 'decoder_ce_delta',
            'decoder_top1', 'decoder_top1_base', 'decoder_top1_delta',
        ],
        'modality_drop_metrics': list(SAME_MODAL_KEY_METRICS),
        'modality_drop_conditions': {
            'full': '未干预对照',
            'drop_*': '屏蔽对应模态',
            'mask_*': 'mask 同模态上下文/目标',
            'shuffle_*': '打乱对应模态配对',
            'zero_*': '置零对应模态表征',
        },
        'predictability_score_fields': {
            'pair_bundle': ['cross_modal_predictability', 'same_modal_predictability'],
            'same_modal_bundle': ['same_modal_predictability', 'cross_modal_predictability'],
            'threshold': PREDICTABILITY_SCORE_THRESHOLD,
        },
        'unmeasured_axes': UNMEASURED_AXES,
        'uncertainty_method': UNCERTAINTY_METHOD,
        'required_metrics': list(KEY_METRICS),
        'gate_rule': 'ckpt_check.status == pass 要求 required_tracks 全 ok（sample-level、counterfactual、same-modal、decoder_retention、modality_drop）、最小对覆盖充分（每必检 subtype 达到最小 n_pairs/n_images）、且 required_axes（same_modal_retention、predictability_inferability）均为 measured；任一缺失即 incomplete，不得声称新语义边界通过。PASS 仅表示数据/覆盖/轴测量齐全，不等于语义边界已干净；semantic_verdict 固定为 not_evaluated_continuous_only。',
        'semantic_gate_rule': '不输出硬 pass/fail 语义标签；语义边界由 continuous_scores 与 uncertainty 连续评估，边界模糊含噪，可分离性由学习与实验决定。',
        'evidence': [
            'experiments/2026-12-20_c783-minimal-pair-counterfactual/README.md',
            'experiments/2026-12-20_c782-controlled-caption-counterfactual/README.md',
        ],
        'boundary': BOUNDARY,
    })


def pair_coverage(pairs: list[dict], *, min_pairs_per_subtype: int = PAIR_MIN_PAIRS_PER_SUBTYPE,
                  min_images_per_subtype: int = PAIR_MIN_IMAGES_PER_SUBTYPE) -> dict:
    """检查最小对 bundle 是否覆盖 P0-P3 必检类别/子类型，并检查每 subtype 的最小样本量。"""
    cats = {str(p.get('category')) for p in pairs}
    subs = {str(p.get('subtype')) for p in pairs}
    missing_cats = [c for c in MANDATORY_PAIR_CATEGORIES if c not in cats]
    missing_subs = [s for s in MANDATORY_PAIR_SUBTYPES if s not in subs]
    subtype_counts = {}
    for sub in MANDATORY_PAIR_SUBTYPES:
        rows = [p for p in pairs if str(p.get('subtype')) == sub]
        imgs = {p.get('image_index') for p in rows if p.get('image_index') is not None}
        subtype_counts[sub] = {'n_pairs': len(rows), 'n_images': len(imgs)}
    insufficient_subs = [
        sub for sub, c in subtype_counts.items()
        if c['n_pairs'] < int(min_pairs_per_subtype) or c['n_images'] < int(min_images_per_subtype)
    ]
    return {
        'coverage_ok': not missing_cats and not missing_subs and not insufficient_subs,
        'present_categories': sorted(cats),
        'present_subtypes': sorted(subs),
        'missing_categories': missing_cats,
        'missing_subtypes': missing_subs,
        'insufficient_subtypes': insufficient_subs,
        'subtype_counts': subtype_counts,
        'min_pairs_per_subtype': int(min_pairs_per_subtype),
        'min_images_per_subtype': int(min_images_per_subtype),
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
    valid = mask & torch.isfinite(diff)
    d = diff[valid].double()
    ii = img_idx[valid]
    if d.numel() == 0:
        return {'delta': None, 'ci95': None, 'se': None, 'ci_width': None, 'n_pairs': 0, 'n_images': 0, 'boot_reps': 0}
    counts = torch.zeros(n_img, dtype=torch.float64).scatter_add_(0, ii, torch.ones_like(d))
    sums = torch.zeros(n_img, dtype=torch.float64).scatter_add_(0, ii, d)
    present = counts > 0
    d_img = sums[present] / counts[present]
    if int(reps) <= 0:
        return {
            'delta': float(d.mean()), 'ci95': None, 'se': None, 'ci_width': None,
            'n_pairs': int(d.numel()), 'n_images': int(present.sum()), 'boot_reps': 0,
        }
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    idx = torch.randint(0, int(d_img.numel()), (int(reps), int(d_img.numel())), generator=gen)
    boot = d_img[idx].mean(dim=1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype))
    return {
        'delta': float(d.mean()),
        'ci95': [float(lo), float(hi)],
        'se': float(boot.std(unbiased=True)) if boot.numel() > 1 else None,
        'ci_width': float(hi - lo),
        'n_pairs': int(d.numel()),
        'n_images': int(present.sum()),
        'boot_reps': int(reps),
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
        return {'delta': None, 'ci95': None, 'se': None, 'ci_width': None, 'n_images': int(ok.sum()), 'boot_reps': 0}
    d = a_img[ok] - b_img[ok]
    if int(reps) <= 0:
        return {
            'delta': float(d.mean()), 'ci95': None, 'se': None, 'ci_width': None,
            'n_images': int(ok.sum()), 'boot_reps': 0,
        }
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    idx = torch.randint(0, int(d.numel()), (int(reps), int(d.numel())), generator=gen)
    boot = d[idx].mean(dim=1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype))
    return {
        'delta': float(d.mean()),
        'ci95': [float(lo), float(hi)],
        'se': float(boot.std(unbiased=True)) if boot.numel() > 1 else None,
        'ci_width': float(hi - lo),
        'n_images': int(ok.sum()),
        'boot_reps': int(reps),
    }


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

    def row_scores(key):
        if key not in blob:
            return None
        t = _tensor(blob[key]).flatten()
        if int(t.numel()) != n_rows:
            raise ValueError(f'{key} 行数 {t.numel()} != 特征行数 {n_rows}')
        return t

    cross_scores = row_scores('cross_modal_predictability')
    same_scores = row_scores('same_modal_predictability')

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
            'cross_modal_predictability': (
                float(0.5 * (cross_scores[ra] + cross_scores[rb])) if cross_scores is not None else None
            ),
            'same_modal_predictability': (
                float(0.5 * (same_scores[ra] + same_scores[rb])) if same_scores is not None else None
            ),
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


def _continuous_scores(acc: dict, mask: torch.Tensor, img_idx: torch.Tensor, n_img: int,
                       bootstrap: int, seed: int) -> dict:
    """按组计算连续分数与按图像聚类的 bootstrap 不确定性。"""
    margin = acc['margin_diff']
    preference = torch.where(
        torch.isfinite(margin), (margin > 0).double(), torch.full_like(margin, float('nan'))
    )
    metric_values = {
        'cross_modal_alignment_margin': margin,
        'cross_modal_preference_rate': preference,
        'shared_semantic_fraction': acc['pair_shared_frac'],
        'private_semantic_fraction': 1.0 - acc['pair_shared_frac'],
        'pair_change_score': acc['pair_change_cos'],
        'hit_A_rate': acc['hit_A'],
        'hit_B_rate': acc['hit_B'],
        'change_cos_A': acc['change_cos_A'],
        'change_cos_B': acc['change_cos_B'],
    }
    out = {}
    for offset, (name, values) in enumerate(metric_values.items()):
        stat = _cluster_boot(values, img_idx, mask, n_img, bootstrap, seed + offset)
        out[name] = {
            'value': stat.get('delta'),
            'uncertainty': {
                'se': stat.get('se'),
                'ci95': stat.get('ci95'),
                'ci_width': stat.get('ci_width'),
                'n_pairs': stat.get('n_pairs'),
                'n_images': stat.get('n_images'),
                'boot_reps': stat.get('boot_reps'),
            },
        }
    return out


def _group_row(cat: str, sub: str, idxs: list[int], pairs: list[dict], acc: dict, cnt: torch.Tensor,
               img_idx: torch.Tensor, n_img: int, bootstrap: int, seed: int):
    idx = torch.tensor(idxs, dtype=torch.long)
    row = {
        'category': cat, 'subtype': sub, 'n_pairs': int(idx.numel()),
        'n_images': int(len({pairs[i]['image_index'] for i in idxs})),
    }
    for k in PAIR_METRICS:
        v = acc[k][idx]
        finite = v[torch.isfinite(v)]
        row[k] = float(finite.mean()) if finite.numel() else None
    mask = torch.zeros(len(pairs), dtype=torch.bool)
    mask[idx] = True
    row['continuous_scores'] = _continuous_scores(acc, mask, img_idx, n_img, bootstrap, seed)
    return row


def _summarize_groups(pairs: list[dict], acc: dict, cnt: torch.Tensor, key_name: str,
                      *, img_idx: torch.Tensor | None = None, n_img: int = 0,
                      bootstrap: int = 0, seed: int = 0):
    if img_idx is None:
        img_idx = torch.tensor([p['image_index'] for p in pairs], dtype=torch.long)
    groups: dict[tuple[str, str], list[int]] = {}
    for i, p in enumerate(pairs):
        if float(cnt[i]) <= 0:
            continue
        if key_name == 'subtype':
            groups.setdefault((p['category'], p['subtype']), []).append(i)
        else:
            groups.setdefault((p['category'], p['category']), []).append(i)
    rows = []
    for gi, ((cat, sub), idxs) in enumerate(sorted(groups.items())):
        rows.append(_group_row(cat, sub, idxs, pairs, acc, cnt, img_idx, n_img, bootstrap, seed + gi * 17))
    return rows


def _summarize_overall(pairs: list[dict], acc: dict, cnt: torch.Tensor,
                       *, img_idx: torch.Tensor | None = None, n_img: int = 0,
                       bootstrap: int = 0, seed: int = 0):
    if img_idx is None:
        img_idx = torch.tensor([p['image_index'] for p in pairs], dtype=torch.long)
    idxs = [i for i in range(len(pairs)) if float(cnt[i]) > 0]
    if not idxs:
        return None
    return _group_row('overall', 'overall', idxs, pairs, acc, cnt, img_idx, n_img, bootstrap, seed)


def _group_mask(pairs: list[dict], name: str) -> torch.Tensor:
    return torch.tensor([p['subtype'] == name or p['category'] == name for p in pairs], dtype=torch.bool)


def _teacher_native_diff(pairs: list[dict], acc_t: dict, acc_n: dict, cnt_t: torch.Tensor, cnt_n: torch.Tensor,
                         n_img: int, bootstrap: int, seed: int):
    img_idx = torch.tensor([p['image_index'] for p in pairs], dtype=torch.long)
    valid = (cnt_t > 0) & (cnt_n > 0)
    out = {'overall': {}, 'by_subtype': {}, 'by_category': {}}
    if bool(valid.any()):
        out['overall'] = {
            k: _cluster_boot(acc_t[k] - acc_n[k], img_idx, valid, n_img, bootstrap, seed + 9000 + idx)
            for idx, k in enumerate(KEY_METRICS)
        }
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


def _pick_2d(blob: dict, keys: tuple[str, ...], label: str):
    for key in keys:
        if key in blob:
            t = _tensor(blob[key])
            if t.ndim != 2:
                raise ValueError(f'{label} 需要 [N,d] 二维张量，得到 {tuple(t.shape)}')
            return t
    return None


def _pick_rows(blob: dict, keys: tuple[str, ...], n_rows: int, default: str):
    for key in keys:
        if key in blob:
            vals = _as_list(blob[key])
            if len(vals) != n_rows:
                raise ValueError(f'{key} 行数 {len(vals)} != 特征行数 {n_rows}')
            return [str(x) for x in vals]
    return [default] * n_rows


def _pick_float_rows(blob: dict, key: str, n_rows: int):
    if key not in blob:
        return None
    t = _tensor(blob[key]).flatten().double()
    if int(t.numel()) != n_rows:
        raise ValueError(f'{key} 行数 {t.numel()} != 特征行数 {n_rows}')
    return t


def prepare_same_modal_bundle(blob: dict) -> dict:
    """整理同模态 context/target bundle（可选 base、可预测性分数、decoder 指标）。"""
    context = _pick_2d(blob, ('context_final_mean', 'context'), 'context_final_mean')
    target = _pick_2d(blob, ('target_final_mean', 'target'), 'target_final_mean')
    if context is None or target is None:
        raise ValueError('same-modal bundle 至少需要 context_final_mean 与 target_final_mean')
    if context.size(1) != target.size(1):
        raise ValueError(f'context dim {context.size(1)} != target dim {target.size(1)}')
    n_rows = int(context.size(0))
    base = _pick_2d(blob, ('base_final_mean', 'base'), 'base_final_mean')
    if base is not None and int(base.size(0)) != n_rows:
        raise ValueError('base_final_mean 行数必须等于 context/target 行数')
    modality = _pick_rows(blob, ('modality',), n_rows, 'unknown')
    category = _pick_rows(blob, ('category',), n_rows, 'uncategorized')
    subtype = _pick_rows(blob, ('subtype',), n_rows, 'uncategorized')
    condition = _pick_rows(blob, ('condition',), n_rows, 'full')
    task = _pick_rows(blob, ('task',), n_rows, 'same_modal')
    valid = torch.as_tensor(blob['valid']).bool().flatten() if 'valid' in blob else torch.ones(n_rows, dtype=torch.bool)
    if int(valid.numel()) != n_rows:
        raise ValueError('valid 行数与特征不一致')
    image_index = None
    if 'image_index' in blob:
        image_index = torch.as_tensor(blob['image_index']).long().flatten()
        if int(image_index.numel()) != n_rows:
            raise ValueError('image_index 行数与特征不一致')
    scores = {
        'same_modal_predictability': _pick_float_rows(blob, 'same_modal_predictability', n_rows),
        'cross_modal_predictability': _pick_float_rows(blob, 'cross_modal_predictability', n_rows),
        'decoder_ce': _pick_float_rows(blob, 'decoder_ce', n_rows),
        'decoder_ce_base': _pick_float_rows(blob, 'decoder_ce_base', n_rows),
        'decoder_top1': _pick_float_rows(blob, 'decoder_top1', n_rows),
        'decoder_top1_base': _pick_float_rows(blob, 'decoder_top1_base', n_rows),
    }
    keep = valid.nonzero(as_tuple=False).squeeze(1)
    return {
        'context': context[keep].double(),
        'target': target[keep].double(),
        'base': base[keep].double() if base is not None else None,
        'modality': [modality[int(i)] for i in keep.tolist()],
        'category': [category[int(i)] for i in keep.tolist()],
        'subtype': [subtype[int(i)] for i in keep.tolist()],
        'condition': [condition[int(i)] for i in keep.tolist()],
        'task': [task[int(i)] for i in keep.tolist()],
        'image_index': image_index[keep] if image_index is not None else None,
        'scores': {k: (v[keep] if v is not None else None) for k, v in scores.items()},
        'n_rows': int(keep.numel()),
        'n_rows_raw': n_rows,
    }


def _ridge_predict(x: torch.Tensor, y: torch.Tensor, train_idx: torch.Tensor, lam: float):
    xt = x[train_idx].double()
    yt = y[train_idx].double()
    mx = xt.mean(0)
    my = yt.mean(0)
    xc = xt - mx
    yc = yt - my
    n = max(1, int(xc.size(0)))
    d = int(xc.size(1))
    gram = xc.t() @ xc / n
    scale = float(gram.diagonal().mean().clamp_min(1e-6))
    reg = float(lam) * scale * torch.eye(d, dtype=torch.float64)
    w = torch.linalg.solve(gram + reg, xc.t() @ yc / n)
    return (x.double() - mx) @ w + my, my


def _same_modal_metrics(prep: dict, seeds: list[int], lam: float):
    ctx, tgt, base = prep['context'], prep['target'], prep['base']
    n = int(ctx.size(0))
    img_idx = prep['image_index'] if prep['image_index'] is not None else torch.arange(n, dtype=torch.long)
    n_img = int(img_idx.max().item()) + 1 if n else 0
    acc = {k: torch.full((n,), float('nan'), dtype=torch.float64) for k in SAME_MODAL_METRICS}
    for k in ('readout_cos', 'readout_r2'):
        acc[k] = torch.zeros((n,), dtype=torch.float64)
    cnt = torch.zeros(n, dtype=torch.float64)
    if prep['image_index'] is not None and n_img >= 2:
        for split_seed in seeds:
            perm = torch.randperm(n_img, generator=torch.Generator().manual_seed(int(split_seed)))
            h = n_img // 2
            folds = [(perm[:h], perm[h:]), (perm[h:], perm[:h])]
            for tr_img, te_img in folds:
                tr_set = set(tr_img.tolist())
                tr_mask = torch.tensor([int(i) in tr_set for i in img_idx.tolist()], dtype=torch.bool)
                te_mask = ~tr_mask
                tr_rows = tr_mask.nonzero(as_tuple=False).squeeze(1)
                te_rows = te_mask.nonzero(as_tuple=False).squeeze(1)
                if int(tr_rows.numel()) == 0 or int(te_rows.numel()) == 0:
                    continue
                pred, train_mean = _ridge_predict(ctx, tgt, tr_rows, lam)
                pt, tt = pred[te_rows], tgt[te_rows]
                cos = F.cosine_similarity(pt, tt, dim=1)
                sse = (pt - tt).square().sum(1)
                denom = (tt - train_mean).square().sum(1)
                r2 = torch.where(denom > 1e-12, 1.0 - sse / denom.clamp_min(1e-12), torch.full_like(denom, float('nan')))
                acc['readout_cos'][te_rows] += cos
                acc['readout_r2'][te_rows] += r2
                cnt[te_rows] += 1.0
    else:
        for split_seed in seeds:
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(split_seed)))
            h = n // 2
            for tr_rows, te_rows in ((perm[:h], perm[h:]), (perm[h:], perm[:h])):
                if int(tr_rows.numel()) == 0 or int(te_rows.numel()) == 0:
                    continue
                pred, train_mean = _ridge_predict(ctx, tgt, tr_rows, lam)
                pt, tt = pred[te_rows], tgt[te_rows]
                cos = F.cosine_similarity(pt, tt, dim=1)
                sse = (pt - tt).square().sum(1)
                denom = (tt - train_mean).square().sum(1)
                r2 = torch.where(denom > 1e-12, 1.0 - sse / denom.clamp_min(1e-12), torch.full_like(denom, float('nan')))
                acc['readout_cos'][te_rows] += cos
                acc['readout_r2'][te_rows] += r2
                cnt[te_rows] += 1.0
    for k in ('readout_cos', 'readout_r2'):
        acc[k] = torch.where(cnt > 0, acc[k] / cnt.clamp_min(1.0), torch.full_like(acc[k], float('nan')))
    acc['context_target_cos'] = F.cosine_similarity(ctx, tgt, dim=1)
    acc['context_target_mse'] = (ctx - tgt).square().mean(1)
    if base is not None:
        acc['change_cos'] = 1.0 - F.cosine_similarity(base, tgt, dim=1)
        acc['change_norm'] = (tgt - base).norm(dim=1)
    scores = prep['scores']
    if scores['decoder_ce'] is not None:
        acc['decoder_ce'] = scores['decoder_ce']
    if scores['decoder_ce_base'] is not None:
        acc['decoder_ce_base'] = scores['decoder_ce_base']
    if scores['decoder_ce'] is not None and scores['decoder_ce_base'] is not None:
        acc['decoder_ce_delta'] = scores['decoder_ce'] - scores['decoder_ce_base']
    if scores['decoder_top1'] is not None:
        acc['decoder_top1'] = scores['decoder_top1']
    if scores['decoder_top1_base'] is not None:
        acc['decoder_top1_base'] = scores['decoder_top1_base']
    if scores['decoder_top1'] is not None and scores['decoder_top1_base'] is not None:
        acc['decoder_top1_delta'] = scores['decoder_top1'] - scores['decoder_top1_base']
    if scores['same_modal_predictability'] is not None:
        acc['same_modal_predictability'] = scores['same_modal_predictability']
    if scores['cross_modal_predictability'] is not None:
        acc['cross_modal_predictability'] = scores['cross_modal_predictability']
    return acc, cnt, img_idx, n_img


def _same_modal_group(prep: dict, acc: dict, idxs: list[int], *, group_kind: str, group_name: str,
                      img_idx: torch.Tensor, n_img: int, bootstrap: int, seed: int):
    idx = torch.tensor(idxs, dtype=torch.long)
    n_images = int(len({int(img_idx[i]) for i in idxs})) if prep['image_index'] is not None else int(idx.numel())
    row = {
        'group': group_kind, 'name': group_name,
        'n_rows': int(idx.numel()), 'n_images': n_images,
    }
    for k in SAME_MODAL_METRICS:
        v = acc[k][idx]
        finite = v[torch.isfinite(v)]
        row[k] = float(finite.mean()) if finite.numel() else None
    mask = torch.zeros(int(prep['n_rows']), dtype=torch.bool)
    mask[idx] = True
    metric_values = {
        'same_modal_context_cos': acc['context_target_cos'],
        'same_modal_readout_cos': acc['readout_cos'],
        'same_modal_readout_r2': acc['readout_r2'],
        'same_modal_change_cos': acc['change_cos'],
        'same_modal_decoder_ce_delta': acc['decoder_ce_delta'],
        'same_modal_decoder_top1_delta': acc['decoder_top1_delta'],
        'same_modal_predictability': acc['same_modal_predictability'],
        'cross_modal_predictability': acc['cross_modal_predictability'],
    }
    continuous = {}
    for offset, (name, values) in enumerate(metric_values.items()):
        stat = _cluster_boot(values, img_idx, mask, n_img, bootstrap, seed + offset)
        continuous[name] = {
            'value': stat.get('delta'),
            'uncertainty': {
                'se': stat.get('se'),
                'ci95': stat.get('ci95'),
                'ci_width': stat.get('ci_width'),
                'n_pairs': stat.get('n_pairs'),
                'n_images': stat.get('n_images'),
                'boot_reps': stat.get('boot_reps'),
            },
        }
    row['continuous_scores'] = continuous
    return row


def run_same_modal_probe(bundle_path: str | Path, args) -> dict:
    blob = _load_blob(bundle_path)
    prep = prepare_same_modal_bundle(blob)
    n = int(prep['n_rows'])
    out = {
        'status': 'ok' if n else 'unavailable',
        'n_rows': n, 'n_rows_raw': int(prep['n_rows_raw']),
        'n_images': int(prep['image_index'].max().item()) + 1 if prep['image_index'] is not None and n else n,
        'by_subtype': [], 'by_category': [], 'by_modality': [], 'overall': None,
        'continuous_score_definitions': SAME_MODAL_CONTINUOUS_SCORE_DEFS,
        'boundary': (
            'same-modal context/target readout is a representation-level retention proxy; '
            'decoder_ce/top1 deltas are only computed when supplied; no training, no weight changes, '
            'no causal or decoder-generation proof'
        ),
        'boundary_note': PREDICTABILITY_BOUNDARY_NOTE,
    }
    if not n:
        out['reason'] = 'no valid row in same-modal bundle'
        return _clean(out)
    seeds = [int(x) for x in str(getattr(args, 'seeds', '123,124,125')).split(',') if str(x).strip()]
    bootstrap = int(getattr(args, 'bootstrap', 2000) or 0)
    seed0 = int(getattr(args, 'seed', 0) or 0)
    acc, cnt, img_idx, n_img = _same_modal_metrics(prep, seeds, lam=float(getattr(args, 'cca_lambda', 1.0)))
    scores = prep['scores']
    has_same = scores['same_modal_predictability'] is not None
    has_cross = scores['cross_modal_predictability'] is not None
    out['predictability_scores_status'] = (
        'measured' if (has_same and has_cross) else 'partial' if (has_same or has_cross) else 'not_measured'
    )
    groups = {'subtype': {}, 'category': {}, 'modality': {}}
    for i in range(n):
        if float(cnt[i]) <= 0:
            continue
        groups['subtype'].setdefault((prep['category'][i], prep['subtype'][i]), []).append(i)
        groups['category'].setdefault((prep['category'][i], prep['category'][i]), []).append(i)
        groups['modality'].setdefault((prep['modality'][i], prep['modality'][i]), []).append(i)
    for gi, ((cat, sub), idxs) in enumerate(sorted(groups['subtype'].items())):
        row = _same_modal_group(prep, acc, idxs, group_kind='subtype', group_name=sub,
                                img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + gi * 17)
        row['category'] = cat
        row['subtype'] = sub
        out['by_subtype'].append(row)
    for gi, ((cat, _), idxs) in enumerate(sorted(groups['category'].items())):
        row = _same_modal_group(
            prep, acc, idxs, group_kind='category', group_name=cat,
            img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + 100 + gi * 17,
        )
        row['category'] = cat
        out['by_category'].append(row)
    for gi, ((mod, _), idxs) in enumerate(sorted(groups['modality'].items())):
        row = _same_modal_group(
            prep, acc, idxs, group_kind='modality', group_name=mod,
            img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + 200 + gi * 17,
        )
        row['modality'] = mod
        out['by_modality'].append(row)
    all_idx = [i for i in range(n) if float(cnt[i]) > 0]
    if all_idx:
        out['overall'] = _same_modal_group(
            prep, acc, all_idx, group_kind='overall', group_name='overall',
            img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + 5000,
        )
    return _clean(out)


def _mean_finite(values):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(sum(vals) / len(vals)) if vals else None


def _build_decoder_retention(same_modal_arms: dict) -> dict:
    """按 modal-private subtype 汇总 decoder retention（只读检测，不是训练损失）。"""
    required = list(MODAL_PRIVATE_SUBTYPES)
    collected = {sub: [] for sub in required}
    for arm in (same_modal_arms or {}).values():
        if arm.get('status') != 'ok':
            continue
        for row in arm.get('by_subtype') or []:
            sub = row.get('subtype') or row.get('name')
            if sub in collected:
                collected[sub].append(row)
    by_subtype = []
    positive = 0
    measured = 0
    for sub in required:
        rows = collected[sub]
        ce = _mean_finite([r.get('decoder_ce') for r in rows])
        ce_base = _mean_finite([r.get('decoder_ce_base') for r in rows])
        ce_delta = _mean_finite([r.get('decoder_ce_delta') for r in rows])
        top1 = _mean_finite([r.get('decoder_top1') for r in rows])
        top1_base = _mean_finite([r.get('decoder_top1_base') for r in rows])
        top1_delta = _mean_finite([r.get('decoder_top1_delta') for r in rows])
        has_metric = ce_delta is not None or top1_delta is not None
        if has_metric:
            measured += 1
        direction = (
            (ce_delta is not None and ce_delta < 0.0)
            or (top1_delta is not None and top1_delta > 0.0)
        )
        if has_metric and direction:
            positive += 1
        by_subtype.append({
            'subtype': sub, 'category': (rows[0].get('category') if rows else None),
            'n_rows': sum(int(r.get('n_rows') or 0) for r in rows),
            'n_images': sum(int(r.get('n_images') or 0) for r in rows),
            'decoder_ce': ce, 'decoder_ce_base': ce_base, 'decoder_ce_delta': ce_delta,
            'decoder_top1': top1, 'decoder_top1_base': top1_base, 'decoder_top1_delta': top1_delta,
            'direction_positive': bool(has_metric and direction),
            'continuous_scores': (rows[0].get('continuous_scores') if rows else None),
        })
    missing = [sub for sub in required if not collected[sub]]
    status = 'ok' if measured == len(required) and required else ('partial' if measured else 'unavailable')
    return {
        'status': status,
        'gate_status': 'ok' if status == 'ok' else 'incomplete',
        'required_subtypes': required,
        'missing_subtypes': missing,
        'n_required_subtypes': len(required),
        'n_measured_subtypes': measured,
        'n_positive_subtypes': positive,
        'direction_positive_rate': (positive / len(required)) if required else None,
        'direction_ok': (positive == len(required)) if status == 'ok' else None,
        'by_subtype': by_subtype,
        'criteria': 'decoder_ce_delta = decoder_ce(with Z) - decoder_ce_base(ablated/base Z)，负值表示 Z 降低 CE（decoder 消费）；decoder_top1_delta > 0 同理。direction_ok 要求所有 modal-private 必检 subtype 方向为正；只作连续/方向证据，不作硬语义 pass/fail。',
        'boundary': 'decoder retention 只做 frozen ckpt 的分层读出/消融，不反传、不改权重；若 bundle 未提供 decoder_ce/decoder_top1 字段则无法测量。',
    }


def run_modality_drop_probe(bundle_path: str | Path, args) -> dict:
    """模态缺失干预评测：对比 full 与 drop/mask/shuffle/zero 条件下的跨模态/同模态补全。"""
    blob = _load_blob(bundle_path)
    prep = prepare_same_modal_bundle(blob)
    n = int(prep['n_rows'])
    out = {
        'status': 'ok' if n else 'unavailable',
        'gate_status': 'unavailable',
        'n_rows': n, 'n_rows_raw': int(prep['n_rows_raw']),
        'n_images': int(prep['image_index'].max().item()) + 1 if prep['image_index'] is not None and n else n,
        'conditions': [], 'tasks': [], 'modalities': [],
        'full_present': False, 'drop_conditions': [], 'tasks_complete': False,
        'by_condition': [], 'by_task': [], 'by_modality': [], 'by_task_condition': [],
        'overall': None, 'contrasts': {},
        'continuous_score_definitions': SAME_MODAL_CONTINUOUS_SCORE_DEFS,
        'boundary': (
            'modality-drop is an inference-time intervention on frozen features; '
            'it compares full vs drop/mask/shuffle/zero conditions and does not train or change weights'
        ),
        'boundary_note': PREDICTABILITY_BOUNDARY_NOTE,
    }
    if not n:
        out['reason'] = 'no valid row in modality-drop bundle'
        return _clean(out)
    seeds = [int(x) for x in str(getattr(args, 'seeds', '123,124,125')).split(',') if str(x).strip()]
    bootstrap = int(getattr(args, 'bootstrap', 2000) or 0)
    seed0 = int(getattr(args, 'seed', 0) or 0)
    acc, cnt, img_idx, n_img = _same_modal_metrics(prep, seeds, lam=float(getattr(args, 'cca_lambda', 1.0)))
    scores = prep['scores']
    has_same = scores['same_modal_predictability'] is not None
    has_cross = scores['cross_modal_predictability'] is not None
    out['predictability_scores_status'] = (
        'measured' if (has_same and has_cross) else 'partial' if (has_same or has_cross) else 'not_measured'
    )
    valid_idx = [i for i in range(n) if float(cnt[i]) > 0]
    conditions = sorted(set(prep['condition']))
    tasks = sorted(set(prep['task']))
    modalities = sorted(set(prep['modality']))
    out['conditions'] = conditions
    out['tasks'] = tasks
    out['modalities'] = modalities
    out['full_present'] = 'full' in conditions
    out['drop_conditions'] = [c for c in conditions if c != 'full']
    out['tasks_complete'] = {'cross_modal', 'same_modal'}.issubset(set(tasks))
    groups = {'condition': {}, 'task': {}, 'modality': {}, 'task_condition': {}}
    for i in valid_idx:
        groups['condition'].setdefault(prep['condition'][i], []).append(i)
        groups['task'].setdefault(prep['task'][i], []).append(i)
        groups['modality'].setdefault(prep['modality'][i], []).append(i)
        key = (prep['task'][i], prep['modality'][i], prep['condition'][i])
        groups['task_condition'].setdefault(key, []).append(i)
    for gi, (cond, idxs) in enumerate(sorted(groups['condition'].items())):
        row = _same_modal_group(prep, acc, idxs, group_kind='condition', group_name=cond,
                                img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + gi * 17)
        row['condition'] = cond
        out['by_condition'].append(row)
    for gi, (task, idxs) in enumerate(sorted(groups['task'].items())):
        row = _same_modal_group(prep, acc, idxs, group_kind='task', group_name=task,
                                img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + 100 + gi * 17)
        row['task'] = task
        out['by_task'].append(row)
    for gi, (mod, idxs) in enumerate(sorted(groups['modality'].items())):
        row = _same_modal_group(prep, acc, idxs, group_kind='modality', group_name=mod,
                                img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + 200 + gi * 17)
        row['modality'] = mod
        out['by_modality'].append(row)
    for gi, ((task, mod, cond), idxs) in enumerate(sorted(groups['task_condition'].items())):
        row = _same_modal_group(prep, acc, idxs, group_kind='task_condition', group_name=f'{task}:{mod}:{cond}',
                                img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + 300 + gi * 17)
        row.update({'task': task, 'modality': mod, 'condition': cond})
        out['by_task_condition'].append(row)
    if valid_idx:
        out['overall'] = _same_modal_group(
            prep, acc, valid_idx, group_kind='overall', group_name='overall',
            img_idx=img_idx, n_img=n_img, bootstrap=bootstrap, seed=seed0 + 5000,
        )
    if prep['image_index'] is not None and out['full_present'] and out['drop_conditions']:
        for task in tasks:
            for mod in modalities:
                base_mask = torch.tensor(
                    [prep['task'][i] == task and prep['modality'][i] == mod for i in range(n)], dtype=torch.bool
                )
                full_mask = base_mask & torch.tensor([c == 'full' for c in prep['condition']], dtype=torch.bool)
                for cond in out['drop_conditions']:
                    drop_mask = base_mask & torch.tensor([c == cond for c in prep['condition']], dtype=torch.bool)
                    if int(full_mask.sum()) == 0 or int(drop_mask.sum()) == 0:
                        continue
                    for offset, metric in enumerate(('readout_cos', 'context_target_cos', 'decoder_ce_delta', 'decoder_top1_delta')):
                        stat = _paired_group_diff(acc[metric], img_idx, full_mask, drop_mask, n_img, bootstrap, seed0 + offset)
                        key = f'{task}:{mod}:full:{cond}:{metric}'
                        out['contrasts'][key] = {
                            **stat, 'metric': metric, 'task': task, 'modality': mod,
                            'condition_a': 'full', 'condition_b': cond,
                        }
    out['gate_status'] = (
        'ok' if (out['full_present'] and out['drop_conditions'] and out['tasks_complete'] and out['contrasts'])
        else 'partial' if (out['full_present'] or out['drop_conditions']) else 'unavailable'
    )
    out['gate_rule'] = 'gate_status=ok 要求 bundle 同时含 full 与至少一个 drop/mask/shuffle/zero 条件、同时覆盖 cross_modal 与 same_modal 两个 task、且按 image 配对得到 contrasts；只表示干预数据齐全，方向由 contrasts/continuous_scores 连续评估。'
    return _clean(out)


def run_pair_probe(bundle_path: str | Path, args) -> dict:
    blob = _load_blob(bundle_path)
    prep = prepare_pair_bundle(blob, text_len=int(getattr(args, 'text_len', 64) or 0))
    pairs = prep['pairs']
    coverage = pair_coverage(pairs)
    role_summary = _pair_role_summary(pairs)
    out = {
        'status': 'ok' if pairs else 'unavailable',
        'n_rows': int(prep['n_rows']), 'n_images': int(prep['n_images']),
        'n_pairs': len(pairs), 'excluded': prep['excluded'],
        'required_coverage': coverage,
        'role_summary': role_summary,
        'predictability_scores_status': role_summary['predictability_scores_status'],
        'representations': {}, 'skipped_representations': {},
        'teacher_minus_native': {}, 'contrasts': {},
        'continuous_score_definitions': CONTINUOUS_SCORE_DEFS,
        'unmeasured_axes': UNMEASURED_AXES,
        'uncertainty_method': {**UNCERTAINTY_METHOD, 'bootstrap_reps': int(getattr(args, 'bootstrap', 2000) or 0)},
        'boundary': BOUNDARY,
        'boundary_note': PREDICTABILITY_BOUNDARY_NOTE,
    }
    if not pairs:
        out['reason'] = 'no complete valid pair after filtering'
        return _clean(out)
    reps, skipped = _build_reps(prep, int(getattr(args, 'jl_dim', 0) or 0), int(getattr(args, 'teacher_jl_seed', 20261211)))
    out['skipped_representations'] = skipped
    seeds = [int(x) for x in str(getattr(args, 'seeds', '123,124,125')).split(',') if str(x).strip()]
    bootstrap = int(getattr(args, 'bootstrap', 2000) or 0)
    seed0 = int(getattr(args, 'seed', 0) or 0)
    img_idx = torch.tensor([p['image_index'] for p in pairs], dtype=torch.long)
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
            'overall': _summarize_overall(
                pairs, acc, cnt, img_idx=img_idx, n_img=int(prep['n_images']),
                bootstrap=bootstrap, seed=seed0 + 5000,
            ),
            'by_category': _summarize_groups(
                pairs, acc, cnt, 'category', img_idx=img_idx, n_img=int(prep['n_images']),
                bootstrap=bootstrap, seed=seed0 + 100,
            ),
            'by_subtype': _summarize_groups(
                pairs, acc, cnt, 'subtype', img_idx=img_idx, n_img=int(prep['n_images']),
                bootstrap=bootstrap, seed=seed0 + 200,
            ),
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
        'uncertainty_method': {
            'method': 'row_bootstrap',
            'ci_level': CI_LEVEL,
            'bootstrap_reps': int(getattr(args, 'bootstrap', 2000) or 0),
            'note': '按样本行独立 bootstrap，不是按图像聚类 bootstrap；连续检索指标与区间见各 arm variants.uncertainty。',
        },
        'boundary': bench['boundary'],
    }


def run_probe(args) -> dict:
    feature_specs = _parse_named_specs(getattr(args, 'features', None), '--features')
    pair_specs = _parse_named_specs(getattr(args, 'pairs', None), '--pairs')
    same_modal_specs = _parse_named_specs(getattr(args, 'same_modal', None), '--same-modal')
    modality_drop_specs = _parse_named_specs(getattr(args, 'modality_drop', None), '--modality-drop')
    if not feature_specs and not pair_specs and not same_modal_specs and not modality_drop_specs:
        raise ValueError('至少需要 --features、--pairs、--same-modal 或 --modality-drop')
    report = {
        'schema': SCHEMA,
        'args': _clean(vars(args) if isinstance(args, Namespace) else dict(args)),
        'track_status': {},
        'provenance': {'features': {}, 'pairs': {}, 'same_modal': {}, 'modality_drop': {}},
        'sample_level_semantic_alignment': None,
        'counterfactual_alignment': {'arms': {}},
        'same_modal_alignment': {'arms': {}},
        'decoder_retention': None,
        'modality_drop': {'arms': {}},
        'continuous_score_definitions': CONTINUOUS_SCORE_DEFS,
        'same_modal_continuous_score_definitions': SAME_MODAL_CONTINUOUS_SCORE_DEFS,
        'unmeasured_axes': UNMEASURED_AXES,
        'uncertainty_method': {
            'counterfactual_alignment': (
                {**UNCERTAINTY_METHOD, 'bootstrap_reps': int(getattr(args, 'bootstrap', 2000) or 0)}
                if pair_specs else None
            ),
            'sample_level_semantic_alignment': (
                {
                    'method': 'row_bootstrap',
                    'ci_level': CI_LEVEL,
                    'bootstrap_reps': int(getattr(args, 'bootstrap', 2000) or 0),
                    'note': '按样本行独立 bootstrap，不是按图像聚类 bootstrap；连续检索指标与区间见各 arm variants.uncertainty。',
                }
                if feature_specs else None
            ),
        },
        'boundary_note': PREDICTABILITY_BOUNDARY_NOTE,
        'boundary': BOUNDARY,
    }
    for name, path in feature_specs.items():
        report['provenance']['features'][name] = {'path': str(path), 'sha256': _sha256(path)}
    for name, path in pair_specs.items():
        report['provenance']['pairs'][name] = {'path': str(path), 'sha256': _sha256(path)}
    for name, path in same_modal_specs.items():
        report['provenance']['same_modal'][name] = {'path': str(path), 'sha256': _sha256(path)}
    for name, path in modality_drop_specs.items():
        report['provenance']['modality_drop'][name] = {'path': str(path), 'sha256': _sha256(path)}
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
    if same_modal_specs:
        sm_statuses = []
        for name, path in same_modal_specs.items():
            result = run_same_modal_probe(path, args)
            report['same_modal_alignment']['arms'][name] = result
            sm_statuses.append(result.get('status', 'ok'))
        report['track_status']['same_modal_alignment'] = (
            'ok' if sm_statuses and all(s == 'ok' for s in sm_statuses) else
            'partial' if any(s == 'ok' for s in sm_statuses) else (sm_statuses[0] if sm_statuses else 'unavailable')
        )
    else:
        report['same_modal_alignment']['arms'] = {}
        report['same_modal_alignment']['status'] = 'unavailable'
        report['same_modal_alignment']['reason'] = 'no --same-modal'
        report['track_status']['same_modal_alignment'] = 'unavailable'
    if modality_drop_specs:
        md_statuses = []
        for name, path in modality_drop_specs.items():
            result = run_modality_drop_probe(path, args)
            report['modality_drop']['arms'][name] = result
            md_statuses.append(result.get('gate_status', 'unavailable'))
        report['track_status']['modality_drop'] = (
            'ok' if md_statuses and all(s == 'ok' for s in md_statuses) else
            'partial' if any(s in ('ok', 'partial') for s in md_statuses) else 'unavailable'
        )
    else:
        report['modality_drop']['arms'] = {}
        report['modality_drop']['status'] = 'unavailable'
        report['modality_drop']['reason'] = 'no --modality-drop'
        report['track_status']['modality_drop'] = 'unavailable'
    same_modal_arms_for_retention = (report.get('same_modal_alignment') or {}).get('arms') or {}
    report['decoder_retention'] = _build_decoder_retention(same_modal_arms_for_retention)
    report['track_status']['decoder_retention'] = report['decoder_retention'].get('status', 'unavailable')
    pair_arms = (report.get('counterfactual_alignment') or {}).get('arms') or {}
    missing_cats, missing_subs, insufficient_subs = set(), set(), set()
    pair_coverage_ok = bool(pair_arms)
    for arm in pair_arms.values():
        cov = arm.get('required_coverage') or {}
        pair_coverage_ok = pair_coverage_ok and bool(cov.get('coverage_ok'))
        missing_cats.update(cov.get('missing_categories') or [])
        missing_subs.update(cov.get('missing_subtypes') or [])
        insufficient_subs.update(cov.get('insufficient_subtypes') or [])
    sample_ok = report['track_status'].get('sample_level_semantic_alignment') == 'ok'
    counterfactual_ok = report['track_status'].get('counterfactual_alignment') == 'ok'
    same_modal_arms = (report.get('same_modal_alignment') or {}).get('arms') or {}
    same_modal_ok = report['track_status'].get('same_modal_alignment') == 'ok'
    decoder_retention_ok = report['track_status'].get('decoder_retention') == 'ok'
    modality_drop_ok = report['track_status'].get('modality_drop') == 'ok'
    pair_pred_statuses = [arm.get('predictability_scores_status', 'not_measured') for arm in pair_arms.values()]
    sm_pred_statuses = [arm.get('predictability_scores_status', 'not_measured') for arm in same_modal_arms.values()]
    pair_pred_measured = bool(pair_pred_statuses) and all(s == 'measured' for s in pair_pred_statuses)
    same_modal_pred_measured = bool(sm_pred_statuses) and all(s == 'measured' for s in sm_pred_statuses)
    predictability_ok = pair_pred_measured and same_modal_pred_measured
    axes_status = {
        'same_modal_retention': 'measured' if same_modal_ok else 'not_measured',
        'predictability_inferability': 'measured' if predictability_ok else 'not_measured',
    }
    missing_axes = [k for k, v in axes_status.items() if v != 'measured']
    missing_tracks = [t for t in REQUIRED_TRACKS if report['track_status'].get(t) != 'ok']
    data_status = 'complete' if (
        sample_ok and counterfactual_ok and same_modal_ok and decoder_retention_ok
        and modality_drop_ok and pair_coverage_ok
    ) else 'incomplete'
    status = 'pass' if (data_status == 'complete' and not missing_axes) else 'incomplete'
    report['ckpt_check'] = {
        'id': CKPT_CHECK_ID,
        'version': SCHEMA,
        'mandatory': bool(MANDATORY_CKPT_CHECK),
        'entrypoint': CKPT_CHECK_ENTRYPOINT,
        'status': status,
        'data_status': data_status,
        'semantic_verdict': 'not_evaluated_continuous_only',
        'sample_level_ok': bool(sample_ok),
        'counterfactual_ok': bool(counterfactual_ok),
        'same_modal_ok': bool(same_modal_ok),
        'decoder_retention_ok': bool(decoder_retention_ok),
        'decoder_retention_direction_ok': (report.get('decoder_retention') or {}).get('direction_ok'),
        'modality_drop_ok': bool(modality_drop_ok),
        'pair_coverage_ok': bool(pair_coverage_ok),
        'predictability_ok': bool(predictability_ok),
        'axes_status': axes_status,
        'missing_axes': missing_axes,
        'required_axes': list(REQUIRED_AXES),
        'required_tracks': list(REQUIRED_TRACKS),
        'missing_tracks': missing_tracks,
        'missing_categories': sorted(missing_cats),
        'missing_subtypes': sorted(missing_subs),
        'insufficient_subtypes': sorted(insufficient_subs),
        'coverage_requirements': {
            'min_pairs_per_subtype': PAIR_MIN_PAIRS_PER_SUBTYPE,
            'min_images_per_subtype': PAIR_MIN_IMAGES_PER_SUBTYPE,
        },
        'required_categories': list(MANDATORY_PAIR_CATEGORIES),
        'required_subtypes': list(MANDATORY_PAIR_SUBTYPES),
        'optional_subtypes': list(OPTIONAL_PAIR_SUBTYPES),
        'predictability_axes': PREDICTABILITY_AXES,
        'z_admission_scopes': Z_ADMISSION_SCOPES,
        'expected_role_prior': EXPECTED_ROLE_PRIOR,
        'predictability_boundary_note': PREDICTABILITY_BOUNDARY_NOTE,
        'continuous_scores_status': 'available' if pair_arms else 'unavailable',
        'same_modal_scores_status': 'available' if same_modal_arms else 'unavailable',
        'predictability_scores_status': {
            'pair': 'measured' if pair_pred_measured else ('partial' if any(s == 'partial' for s in pair_pred_statuses) else 'not_measured'),
            'same_modal': 'measured' if same_modal_pred_measured else ('partial' if any(s == 'partial' for s in sm_pred_statuses) else 'not_measured'),
        },
        'continuous_score_definitions': CONTINUOUS_SCORE_DEFS,
        'same_modal_continuous_score_definitions': SAME_MODAL_CONTINUOUS_SCORE_DEFS,
        'unmeasured_axes': UNMEASURED_AXES,
        'uncertainty_method': {
            **UNCERTAINTY_METHOD,
            'bootstrap_reps': int(getattr(args, 'bootstrap', 2000) or 0),
        },
        'gate_rule': 'pass 要求 required_tracks 全 ok（sample-level、counterfactual、same-modal、decoder_retention、modality_drop）、最小对覆盖充分（每必检 subtype 达到最小 n_pairs/n_images）、且 required_axes（same_modal_retention、predictability_inferability）均为 measured；任一缺失即 incomplete，不得声称新语义边界通过。PASS 仅表示数据/覆盖/轴测量齐全，不等于语义边界已干净；semantic_verdict 固定为 not_evaluated_continuous_only。',
        'semantic_gate_rule': '不输出硬 pass/fail 语义标签；语义边界由 continuous_scores 与 uncertainty 连续评估，边界模糊含噪，可分离性由学习与实验决定。',
        'note': 'P0 可见事实应正 margin_diff（共享对齐成分）；P1 era 应强于 exact year（exact year 跨模态近零，但若同模态文本可预测可留在 Z 模态私有成分）；P2 主观/P3 evidential 不应影响跨模态对齐；若同模态可预测可留在 Z 模态私有成分；number 为可预测细节完整性哨兵；neutral 为词面/长度对照。',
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
    cross_pred, same_pred = [], []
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
            if sub.startswith('detail_'):
                cm, sm = 0.9, 0.9
            elif sub in ('era_2018_vs_1988', 'trip_vs_party', 'friend_vs_stranger'):
                cm, sm = 0.7, 0.8
            else:
                cm, sm = 0.1, 0.9
            for mem, tx, pl in (('A', ta, pa), ('B', tb, pb)):
                rows_text.append(tx)
                rows_pool.append(pl)
                img_index.append(i)
                pair_id.append(f'{sub}_{i}')
                member.append(mem)
                category.append(cat)
                subtype.append(sub)
                lengths.append(12)
                cross_pred.append(cm)
                same_pred.append(sm)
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
        'cross_modal_predictability': torch.tensor(cross_pred, dtype=torch.float32),
        'same_modal_predictability': torch.tensor(same_pred, dtype=torch.float32),
    }
    # 同模态 context/target bundle：同模态可预测信号 + 可选 decoder 指标
    u = torch.randn(n_img, 2, generator=g)
    ac = torch.randn(d, 2, generator=g)
    at2 = ac + 0.2 * torch.randn(d, 2, generator=g)
    sm_ctx = u @ ac.t() + 0.05 * torch.randn(n_img, d, generator=g)
    sm_tgt = u @ at2.t() + 0.05 * torch.randn(n_img, d, generator=g)
    sm_rows_ctx, sm_rows_tgt, sm_rows_base = [], [], []
    sm_img, sm_mod, sm_cat, sm_sub = [], [], [], []
    sm_same, sm_cross, sm_ce, sm_ce_base, sm_top1, sm_top1_base = [], [], [], [], [], []
    sm_subtypes = ['detail_object'] + list(MODAL_PRIVATE_SUBTYPES)
    for i in range(n_img):
        for sub in sm_subtypes:
            sm_rows_ctx.append(sm_ctx[i])
            sm_rows_tgt.append(sm_tgt[i])
            sm_rows_base.append(sm_ctx[i])
            sm_img.append(i)
            sm_mod.append('text')
            sm_cat.append(sub_to_cat[sub])
            sm_sub.append(sub)
            sm_same.append(0.9)
            sm_cross.append(0.9 if sub.startswith('detail_') else 0.1)
            sm_ce.append(1.0)
            sm_ce_base.append(1.2)
            sm_top1.append(0.8)
            sm_top1_base.append(0.7)
    same_modal_blob = {
        'context_final_mean': torch.stack(sm_rows_ctx),
        'target_final_mean': torch.stack(sm_rows_tgt),
        'base_final_mean': torch.stack(sm_rows_base),
        'image_index': torch.tensor(sm_img, dtype=torch.long),
        'modality': sm_mod, 'category': sm_cat, 'subtype': sm_sub,
        'same_modal_predictability': torch.tensor(sm_same, dtype=torch.float32),
        'cross_modal_predictability': torch.tensor(sm_cross, dtype=torch.float32),
        'decoder_ce': torch.tensor(sm_ce, dtype=torch.float32),
        'decoder_ce_base': torch.tensor(sm_ce_base, dtype=torch.float32),
        'decoder_top1': torch.tensor(sm_top1, dtype=torch.float32),
        'decoder_top1_base': torch.tensor(sm_top1_base, dtype=torch.float32),
    }
    # 模态缺失干预：full vs drop/shuffle（跨模态补全）与 full vs mask（同模态补全）
    md_rows_ctx, md_rows_tgt = [], []
    md_img, md_cond, md_task, md_mod, md_cat, md_sub = [], [], [], [], [], []
    perm = torch.randperm(n_img, generator=torch.Generator().manual_seed(int(seed) + 7))
    for i in range(n_img):
        noise = 0.02 * torch.randn(d, generator=g)
        entries = [
            ('cross_modal', 'text', 'full', sm_ctx[i]),
            ('cross_modal', 'text', 'drop_text', 0.3 * sm_ctx[i] + noise),
            ('cross_modal', 'text', 'shuffle_text', sm_ctx[int(perm[i])]),
            ('same_modal', 'text', 'full', sm_ctx[i]),
            ('same_modal', 'text', 'mask_text', 0.5 * sm_ctx[i] + noise),
        ]
        for task, mod, cond, ctx in entries:
            md_rows_ctx.append(ctx)
            md_rows_tgt.append(sm_tgt[i])
            md_img.append(i)
            md_cond.append(cond)
            md_task.append(task)
            md_mod.append(mod)
            sub = 'year_2018_vs_2019' if task == 'cross_modal' else 'memorable_vs_ordinary'
            md_cat.append(sub_to_cat[sub])
            md_sub.append(sub)
    modality_drop_blob = {
        'context_final_mean': torch.stack(md_rows_ctx),
        'target_final_mean': torch.stack(md_rows_tgt),
        'image_index': torch.tensor(md_img, dtype=torch.long),
        'condition': md_cond, 'task': md_task, 'modality': md_mod,
        'category': md_cat, 'subtype': md_sub,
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
        sm_path = td_path / 'same_modal.pt'
        md_path = td_path / 'modality_drop.pt'
        eval_path = td_path / 'eval.pt'
        torch.save(pair_blob, pair_path)
        torch.save(sample_blob, feat_path)
        torch.save(same_modal_blob, sm_path)
        torch.save(modality_drop_blob, md_path)
        torch.save({'captions': captions}, eval_path)
        args = Namespace(
            features=[f'a={feat_path}'], pairs=[f'a={pair_path}'], same_modal=[f'a={sm_path}'],
            modality_drop=[f'a={md_path}'],
            eval_pt=str(eval_path),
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
        visual_continuous = native['detail_color'].get('continuous_scores') or {}
        visual_margin = visual_continuous.get('cross_modal_alignment_margin') or {}
        sample_uncertainty = (sem_arm.get('variants') or {}).get('raw', {}).get('uncertainty') or {}
        sm_arm = saved['same_modal_alignment']['arms']['a']
        sm_overall = sm_arm.get('overall') or {}
        md_arm = saved['modality_drop']['arms']['a']
        dec_ret = saved.get('decoder_retention') or {}
        role_summary = pair_arm.get('role_summary') or {}
        axes_status = (saved.get('ckpt_check') or {}).get('axes_status') or {}
        checks = {
            'schema_ok': saved.get('schema') == SCHEMA,
            'both_tracks_ok': saved['track_status'].get('sample_level_semantic_alignment') == 'ok'
                              and saved['track_status'].get('counterfactual_alignment') == 'ok',
            'same_modal_track_ok': saved['track_status'].get('same_modal_alignment') == 'ok',
            'decoder_retention_track_ok': saved['track_status'].get('decoder_retention') == 'ok',
            'decoder_retention_direction_ok': dec_ret.get('direction_ok') is True,
            'modality_drop_track_ok': saved['track_status'].get('modality_drop') == 'ok',
            'modality_drop_contrasts_present': bool(md_arm.get('contrasts')),
            'modality_drop_tasks_complete': md_arm.get('tasks_complete') is True,
            'visual_change_gt_neutral': native['detail_color']['pair_change_cos'] > 2.0 * native['neutral_photo_picture']['pair_change_cos'],
            'visual_margin_positive': native['detail_color']['margin_diff'] > 0.0,
            'teacher_visual_margin_positive': teacher['detail_color']['margin_diff'] > 0.0,
            'continuous_scores_present': visual_margin.get('value') is not None and visual_margin.get('value') > 0.0,
            'continuous_uncertainty_present': (visual_margin.get('uncertainty') or {}).get('ci95') is not None,
            'overall_row_present': bool(pair_arm['representations']['native_z'].get('overall')),
            'unmeasured_axes_present': bool(pair_arm.get('unmeasured_axes')),
            'sample_level_uncertainty_present': bool(sample_uncertainty),
            'sample_level_above_chance': raw_top1 > chance,
            'teacher_native_diff_present': bool(pair_arm.get('teacher_minus_native', {}).get('by_subtype')),
            'contrast_present': bool(pair_arm.get('contrasts', {}).get('native_z')),
            'same_modal_readout_positive': (sm_overall.get('readout_cos') or -1.0) > 0.3,
            'same_modal_decoder_delta_negative': (sm_overall.get('decoder_ce_delta') or 0.0) < 0.0,
            'same_modal_predictability_measured': sm_arm.get('predictability_scores_status') == 'measured',
            'role_summary_measured': role_summary.get('predictability_scores_status') == 'measured',
            'axes_measured': all(v == 'measured' for v in axes_status.values()) and bool(axes_status),
            'ckpt_check_pass': (saved.get('ckpt_check') or {}).get('status') == 'pass',
        }
        return _clean({
            'self_test': 'PASS' if all(checks.values()) else 'FAIL',
            'checks': checks,
            'native_visual': {k: native['detail_color'].get(k) for k in ('pair_change_cos', 'pair_shared_frac', 'margin_diff', 'hit_A', 'hit_B')},
            'native_visual_continuous': visual_continuous,
            'native_neutral': {k: native['neutral_photo_picture'].get(k) for k in ('pair_change_cos', 'pair_shared_frac', 'margin_diff')},
            'teacher_visual': {k: teacher['detail_color'].get(k) for k in ('pair_change_cos', 'pair_shared_frac', 'margin_diff')},
            'same_modal_overall': {k: sm_overall.get(k) for k in SAME_MODAL_KEY_METRICS},
            'decoder_retention': dec_ret,
            'modality_drop_summary': {
                'gate_status': md_arm.get('gate_status'),
                'conditions': md_arm.get('conditions'),
                'tasks': md_arm.get('tasks'),
                'n_contrasts': len(md_arm.get('contrasts') or {}),
                'overall': {k: (md_arm.get('overall') or {}).get(k) for k in SAME_MODAL_KEY_METRICS},
            },
            'role_summary': role_summary,
            'sample_level_mean_top1': raw_top1,
            'sample_level_uncertainty': sample_uncertainty,
            'chance_top1': chance,
            'ckpt_check': saved.get('ckpt_check'),
            'boundary': BOUNDARY,
        })
