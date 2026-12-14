#!/usr/bin/env python
"""tfevents 只读诊断族：原 diag_tfevents / diag_traj / diag_steprate / compare_runs。

四个子命令共用同一套 ``EventAccumulator`` 装载口径；events 路径与 run 名全部由
参数传入，不绑定任何具体实验，可直接对任意 run 复用：

  tfevents  PATH                  标量进度 + 关键反塌缩指标（默认子命令）
  trajectory PATH                 关键指标逐步对齐表
  steprate  PATH [--stride N]     吞吐 / 卡顿统计 + 阶段轨迹
  runs      A B [NAME_A NAME_B]   两个 run 的标量轨迹按 step 对齐对照

用法::

  .venv/bin/python dev/diag.py tfevents /path/to/events
  .venv/bin/python dev/diag.py trajectory /path/to/events
  .venv/bin/python dev/diag.py steprate /path/to/events --stride 100
  .venv/bin/python dev/diag.py runs runA runB baseline fix

所有子命令只读，不写模型、不训练。
"""
from __future__ import annotations

import argparse
import bisect
import statistics
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

KEY_METRICS = [
    'train/loss', 'train/jepa', 'train/recon_img', 'train/recon_txt',
    'train/align', 'train/align_spectral', 'train/token_spectral',
    'train/escape_loss', 'train/align_higher', 'train/align_gauss',
    'train/z_std_img', 'train/z_std_txt', 'train/pooled_std_img',
    'train/pooled_std_txt', 'train/token_ipr_img', 'train/token_ipr_txt',
    'train/readout_cos_img', 'train/align_std', 'train/grad_norm', 'train/lr',
]
TRAJECTORY_TAGS = [
    'train/loss', 'train/z_std_img', 'train/z_std_txt', 'train/token_ipr_img',
    'train/align', 'train/align_spectral', 'train/escape_loss', 'train/grad_norm',
]
COMPARE_METRICS = [
    'train/loss', 'train/jepa', 'train/align', 'train/align_spectral',
    'train/token_spectral', 'train/escape_loss', 'train/align_higher',
    'train/align_gauss', 'train/align_std', 'train/cross_cos_sim',
    'train/z_std_img', 'train/z_std_txt', 'train/token_std_img',
    'train/token_std_txt', 'train/token_pr_over_d_img', 'train/token_pr_over_d_txt',
    'train/token_top1_energy_img', 'train/token_top1_energy_txt',
    'train/token_window_between_energy_image',
    'train/token_window_between_energy_text', 'train/pooled_std_img',
    'train/pooled_std_txt', 'train/readout_cos_img', 'train/readout_cos_txt',
    'train/token_ipr_img', 'train/token_ipr_txt', 'train/grad_norm',
    'train/grad_norm_shared', 'train/lr_shared', 'train/psi_gen',
    'train/psi_consist', 'train/stage', 'train/p_anchor',
]
STEPRATE_TAGS = [
    'train/loss', 'train/align_spectral', 'train/token_spectral',
    'train/escape_loss', 'train/align_gauss', 'train/token_ipr_img',
    'train/z_std_img', 'train/z_std_txt', 'train/pooled_std_img',
    'train/pooled_std_txt', 'train/grad_norm', 'train/lr', 'train/ema_l2',
    'train/stage', 'train/p_anchor',
]


def _load(path):
    """装载单个 events 文件或目录；不存在时按调用方口径报错或退出。"""
    ea = EventAccumulator(str(path), size_guidance={'scalars': 0})
    ea.Reload()
    return ea


def print_trajectory(ea):
    """逐步关键指标对齐表（原 diag_traj 功能）。"""
    tags = set(ea.Tags().get('scalars', []))
    series = {t: [(p.step, p.value) for p in ea.Scalars(t)]
              for t in TRAJECTORY_TAGS if t in tags}
    series = {t: s for t, s in series.items() if s}
    steps = sorted({step for s in series.values() for step, _ in s})
    if not series or not steps:
        print('(no requested scalar data or logged steps found)')
        return 0
    print(f"step range: {steps[0]}..{steps[-1]} ({len(steps)} logged)")
    print('step  ' + '  '.join(
        t.replace('train/', '')[:12].rjust(12) for t in TRAJECTORY_TAGS
        if t in series))
    for step in steps:
        row = [f"{step:5d}"]
        for key in TRAJECTORY_TAGS:
            if key in series:
                value = dict(series[key]).get(step)
                row.append(f"{value:12.4f}" if value is not None else ' ' * 12)
        print('  '.join(row))
    return 0


def _tfevents(argv):
    """标量进度 + 关键指标最后值 + loss 轨迹（原 diag_tfevents 默认输出）。"""
    parser = argparse.ArgumentParser(
        prog='dev/diag.py tfevents',
        description='Dump TensorBoard 标量进度和关键反塌缩指标')
    parser.add_argument('events_file', help='TensorBoard events 文件或日志目录')
    parser.add_argument('--trajectory', action='store_true',
                        help='输出关键指标的逐步对齐表（等价于 trajectory 子命令）')
    args = parser.parse_args(argv)
    path = Path(args.events_file)
    if not path.exists():
        print(f"error: events 文件或目录不存在: {path}", file=sys.stderr)
        return 1
    ea = _load(path)
    if args.trajectory:
        return print_trajectory(ea)
    tags = ea.Tags().get('scalars', [])
    print(f"scalar tags: {len(tags)}")
    if not tags:
        print('(no scalars yet)')
        return 0
    max_step = 0
    last = {}
    for tag in tags:
        points = ea.Scalars(tag)
        if points:
            max_step = max(max_step, points[-1].step)
            last[tag] = points[-1].step, points[-1].value, len(points)
    print(f"max step seen: {max_step}")
    print(f"tags with data: {len(last)}")
    print('\n=== key metrics (last value @ step) ===')
    for tag in KEY_METRICS:
        if tag in last:
            step, value, count = last[tag]
            print(f"  {tag:28s} step={step:5d}  value={value:+.4f}  (n={count})")
        else:
            suffix = tag.replace('train/', '')
            found = None
            for candidate in tags:
                if candidate.endswith('/' + suffix) or candidate == suffix:
                    points = ea.Scalars(candidate)
                    if points:
                        found = candidate, points[-1].step, points[-1].value
                        break
            if found:
                print(f"  {tag:28s} [tag={found[0]}] step={found[1]:5d} value={found[2]:+.4f}")
            else:
                print(f"  {tag:28s} (absent)")
    print('\n=== loss trajectory (every ~250 steps) ===')
    for tag in ['train/loss', 'loss']:
        if tag in tags:
            points = ea.Scalars(tag)
            stride = max(1, len(points) // 12)
            for point in points[::stride][:15]:
                print(f"  step {point.step:5d}  loss={point.value:+.4f}")
            break
    return 0


def _steprate(argv):
    """吞吐 / 卡顿统计 + 关键反塌缩曲线的阶段轨迹（原 diag_steprate）。"""
    parser = argparse.ArgumentParser(
        prog='dev/diag.py steprate',
        description='tfevents 的 step_time 统计与阶段轨迹')
    parser.add_argument('events', help='tfevents 文件路径')
    parser.add_argument('--stride', type=int, default=100, help='轨迹采样步长')
    args = parser.parse_args(argv)
    ea = _load(args.events)
    tags = set(ea.Tags().get('scalars', []))
    print(f"events: {args.events}")
    print(f"scalar tags: {len(tags)}")
    step_tag = 'train/step_time_ms'
    if step_tag in tags:
        points = ea.Scalars(step_tag)
        values = [p.value for p in points]
        count = len(values)
        ordered = sorted(values)
        mean = statistics.mean(values)
        median = statistics.median(values)
        low, high = min(values), max(values)
        p95 = ordered[min(count - 1, int(count * .95))] if count else .0
        stalls = [p for p in points if p.value > 2 * median]
        print(f"\n=== step_time_ms (n={count}, 纯计算步：4 microbatch fwd/bwd + optim + EMA) ===")
        print(f"  mean={mean:8.1f}  median={median:8.1f}  min={low:8.1f}  max={high:8.1f}  p95={p95:8.1f}")
        print(f"  -> s/step  mean={mean / 1000:5.2f}   median={median / 1000:5.2f}")
        print(f"  -> steps/h (mean)={3600 / (mean / 1000):.0f}   (median)={3600 / (median / 1000):.0f}")
        if stalls:
            print(f"  stalls (>2x median={2 * median:.0f}ms): {len(stalls)} 次")
            for point in stalls[:25]:
                print(f"      step {point.step:5d}  {point.value:8.0f}ms  ({point.value / 1000:.2f}s)")
        else:
            print('  stalls (>2x median): none')
        ips_tag = 'train/images_per_sec'
        if ips_tag in tags:
            ips = [p.value for p in ea.Scalars(ips_tag)]
            print(f"  images_per_sec: mean={statistics.mean(ips):.2f}  last={ips[-1]:.2f}  (=batch {ips[-1] * (mean / 1000):.1f} equiv)")
    else:
        print('\n(no train/step_time_ms tag)')
    series = {t: {p.step: p.value for p in ea.Scalars(t)}
              for t in STEPRATE_TAGS if t in tags}
    steps = sorted({s for values in series.values() for s in values})
    if not steps:
        print('\n(no trajectory tags)')
        return 0
    first, final = steps[0], steps[-1]
    sampled = []
    cursor = first
    while cursor <= final:
        sampled.append(cursor)
        cursor += args.stride
    if sampled[-1] != final:
        sampled.append(final)
    print(f"\n=== trajectory (stride={args.stride}, {len(sampled)} pts; step {first}..{final}) ===")
    columns = [(t, t.replace('train/', '')[:11]) for t in STEPRATE_TAGS if t in series]
    print('step  ' + ' '.join(title.rjust(11) for _, title in columns))
    for step in sampled:
        row = [f"{step:5d}"]
        for tag, _ in columns:
            value = series[tag].get(step)
            row.append(f"{value:11.4f}" if value is not None else ' ' * 11)
        print(' '.join(row))
    return 0


def _runs(argv):
    """两个 run 的标量轨迹按 step 对齐对照（原 compare_runs）。"""
    parser = argparse.ArgumentParser(
        prog='dev/diag.py runs',
        description='对比两个 tfevents run 的标量轨迹（按 step 对齐）')
    parser.add_argument('events1', help='第一个 tfevents 文件或目录')
    parser.add_argument('events2', help='第二个 tfevents 文件或目录')
    parser.add_argument('name1', nargs='?', default='run1', help='第一个 run 的显示名')
    parser.add_argument('name2', nargs='?', default='run2', help='第二个 run 的显示名')
    args = parser.parse_args(argv)

    def load(p):
        ea = _load(p)
        tags = set(ea.Tags().get('scalars', []))
        data = {}
        for tag in tags:
            data[tag] = dict((p.step, p.value) for p in ea.Scalars(tag))
        return data, tags

    d1, t1 = load(args.events1)
    d2, t2 = load(args.events2)
    s1 = sorted({step for values in d1.values() for step in values})
    s2 = sorted({step for values in d2.values() for step in values})
    if not s1 or not s2:
        raise SystemExit('至少一个事件文件没有标量 step，无法比较')
    n1, n2 = args.name1, args.name2
    print(f"=== {n1}: {len(s1)} steps [{s1[0]}..{s1[-1]}] | "
          f"{n2}: {len(s2)} steps [{s2[0]}..{s2[-1]}] ===")
    metrics = [m for m in COMPARE_METRICS if m in t1 or m in t2]

    def val_at(data, steps, step):
        if not steps:
            return None
        index = bisect.bisect_right(steps, step) - 1
        return data[steps[index]] if index >= 0 else None

    common_end = min(s1[-1], s2[-1])
    sample = sorted(set([0, 25, 50, 100, 250, 500, 750, 1000, 1250, 1500,
                         1750, 2000, 2250] + list(range(0, common_end + 1, 250))))
    sample = [s for s in sample if s <= common_end]

    def short(tag):
        return (tag.replace('train/', '').replace('z_std_', 'zs_')
                .replace('pooled_std_', 'ps_').replace('token_ipr_', 'tipr_')
                .replace('readout_cos_', 'rcos_').replace('align_spectral', 'aspec')
                .replace('token_spectral', 'tspec').replace('align_higher', 'ahigh')
                .replace('grad_norm', 'gnorm').replace('align_gauss', 'agauss'))

    print(f"\n{'step':>5}  " + '  '.join(f"{short(m):>16}" for m in metrics))
    for step in sample:
        row = [f"{step:5d}"]
        for metric in metrics:
            v1 = val_at(d1.get(metric, {}), sorted(d1.get(metric, {}).keys()), step) if metric in t1 else None
            v2 = val_at(d2.get(metric, {}), sorted(d2.get(metric, {}).keys()), step) if metric in t2 else None
            if v1 is not None and v2 is not None:
                row.append(f"{v1:8.3f}/{v2:6.3f}")
            elif v1 is not None:
                row.append(f"{v1:8.3f}/{'--':>6}")
            elif v2 is not None:
                row.append(f"{'--':>8}/{v2:6.3f}")
            else:
                row.append(f"{'--':>8}/{'--':>6}")
        print('  '.join(row))
    print(f"\n(格式: {n1}/{n2}，-- 表示该 run 无此标签)")
    print('\n=== 首尾趋势（各自全程）===')
    print(f"{'metric':22s}  {n1:>10s}->{n1 + '_end':>10s} (Δ)   |   "
          f"{n2:>10s}->{n2 + '_end':>10s} (Δ)")

    def endpoints(data, steps):
        if not steps:
            return None, None
        return data[steps[0]], data[steps[-1]]

    for metric in metrics:
        a, b = endpoints(d1.get(metric, {}), sorted(d1.get(metric, {}).keys())) if metric in t1 else (None, None)
        c, dd = endpoints(d2.get(metric, {}), sorted(d2.get(metric, {}).keys())) if metric in t2 else (None, None)

        def fmt(x, y):
            if x is None:
                return f"{'--':>10s} {'--':>10s} {'--':>8s}"
            return f"{x:10.4f} {y:10.4f} {y - x:+8.4f}"

        print(f"{short(metric):22s}  {fmt(a, b)}   |   {fmt(c, dd)}")
    print('\n=== 反塌缩 / 梯度有效性判定 ===')

    def last(data, metric, steps):
        return data[metric][steps[-1]] if metric in data and steps else None

    for metric, target, direction in [
            ('train/align_std', .05, '应>0.05（投影空间展开）'),
            ('train/z_std_img', .01, '应>0.01'),
            ('train/z_std_txt', .01, '应>0.01'),
            ('train/token_ipr_img', None, '应远离 1（共模秩-1）'),
            ('train/readout_cos_img', .992, '应<0.992'),
            ('train/align_gauss', .0, '应→0 下降'),
            ('train/grad_norm', None, '应>0 稳定（梯度活着）')]:
        v1e = last(d1, metric, s1)
        v2e = last(d2, metric, s2)
        print(f"  {short(metric):12s} target={str(target):>5} {direction:18s} | "
              f"{n1}_end={v1e if v1e is None else f'{v1e:.4f}'}  "
              f"{n2}_end={v2e if v2e is None else f'{v2e:.4f}'}")
    print('[done]')
    return 0


COMMANDS = {
    'tfevents': _tfevents,
    'trajectory': print_trajectory,
    'steprate': _steprate,
    'runs': _runs,
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    command = argv[0]
    if command not in COMMANDS:
        print(f"未知子命令: {command}\n可用: {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    handler = COMMANDS[command]
    if handler is print_trajectory:
        if len(argv) != 2:
            print('用法: dev/diag.py trajectory <events>', file=sys.stderr)
            return 2
        return print_trajectory(_load(argv[1]))
    return handler(argv[1:])


if __name__ == '__main__':
    sys.exit(main())
