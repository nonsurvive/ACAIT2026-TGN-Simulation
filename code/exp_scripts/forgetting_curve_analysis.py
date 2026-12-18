# -*- coding: utf-8 -*-
"""
自然遗忘曲线分析（贡献①实证工具）

读取 TGN 评估导出的逐边预测 CSV（exports/{prefix}-{data}-test-{i}.csv 与
exports/{prefix}-{data}-nntest-{i}.csv），结合完整事件历史 data/ml_{data}.csv，
计算每条测试正边的间隔：
  gap_src  = ts - 源节点上次参与事件的时间
  gap_dst  = ts - 目标节点上次参与事件的时间
  gap_pair = ts - 该节点对上次交互的时间
按间隔分桶，逐 run 计算桶内 AUC/AP，再跨 run 求均值±标准差，输出“性能—间隔”曲线。
若长间隔桶明显下降，即“时序遗忘”现象的直接证据（贡献①）。

用法（在 TGN 仓库根目录执行，导出文件由打补丁后的训练脚本生成）：
  python F:\\...\\work\\forgetting_curve_analysis.py \
      --data-csv data/ml_wikipedia.csv \
      --exports-dir exports \
      --prefix wiki-mem-p15e \
      --data wikipedia \
      --n-runs 5 \
      --out forgetting_curve_wiki_mem.png

依赖：pandas / numpy / scikit-learn / matplotlib（缺 matplotlib 只出表格与 CSV，不出图）。
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BUCKET_EDGES = [0, 3600, 6 * 3600, 24 * 3600, 3 * 24 * 3600, 7 * 24 * 3600,
                14 * 24 * 3600, np.inf]
BUCKET_LABELS = ['<1h', '1-6h', '6-24h', '1-3d', '3-7d', '7-14d', '>=14d']
OVERLAY_COLORS = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd']


def load_export(path):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def compute_gaps(ml_path, all_export_dfs):
    """基于完整事件历史（严格 ts' < ts）计算每条测试边的三个 gap。"""
    events = pd.read_csv(ml_path)
    events = events.sort_values('ts').reset_index(drop=True)

    test_idx = set()
    for df in all_export_dfs:
        if df is not None:
            test_idx.update(df['idx'].astype(int).tolist())

    last_node = {}
    last_pair = {}
    gaps = {}
    for row in events.itertuples(index=False):
        u, i, ts = int(row.u), int(row.i), float(row.ts)
        idx = int(row.idx)
        if idx in test_idx:
            gs = ts - last_node.get(u, np.nan)
            gd = ts - last_node.get(i, np.nan)
            pair = (min(u, i), max(u, i))
            gp = ts - last_pair.get(pair, np.nan)
            gaps[idx] = (gs, gd, gp)
        pair = (min(u, i), max(u, i))
        if ts > last_node.get(u, -np.inf):
            last_node[u] = ts
        if ts > last_node.get(i, -np.inf):
            last_node[i] = ts
        if ts > last_pair.get(pair, -np.inf):
            last_pair[pair] = ts
    return gaps


def bucket_metrics(gap_values, pos_scores, neg_scores):
    gap = np.asarray(gap_values, dtype=float)
    valid = ~np.isnan(gap)
    bin_idx = np.digitize(gap[valid], BUCKET_EDGES[1:-1])
    results = []
    for b in range(len(BUCKET_LABELS)):
        sel = np.where(bin_idx == b)[0]
        if len(sel) < 2:
            results.append((b, int(len(sel)), np.nan, np.nan))
            continue
        scores = np.concatenate([pos_scores[valid][sel], neg_scores[valid][sel]])
        y = np.concatenate([np.ones(len(sel)), np.zeros(len(sel))])
        results.append((b, int(len(sel)), roc_auc_score(y, scores),
                        average_precision_score(y, scores)))
    return results


def analyze_run(df, gaps):
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    rows_gap = df['idx'].astype(int).map(lambda x: gaps.get(x, (np.nan, np.nan, np.nan)))
    df['gap_src'] = [v[0] for v in rows_gap]
    df['gap_dst'] = [v[1] for v in rows_gap]
    df['gap_pair'] = [v[2] for v in rows_gap]

    pos = df['pos_score'].to_numpy(dtype=float)
    neg = df['neg_score'].to_numpy(dtype=float)
    out = []
    for gap_col in ['gap_src', 'gap_pair']:
        vals = df[gap_col].to_numpy(dtype=float)
        for b, n, auc, ap in bucket_metrics(vals, pos, neg):
            out.append((gap_col, b, n, auc, ap))
    return out


def overlay_main(args):
    """Multi-model forgetting-curve overlay: one curve per --overlay-prefixes entry."""
    prefixes = [s.strip() for s in args.overlay_prefixes.split(',')]
    labels = [s.strip() for s in (args.overlay_labels or args.overlay_prefixes).split(',')]
    if len(labels) != len(prefixes):
        raise SystemExit('--overlay-labels count must match --overlay-prefixes')

    all_dfs = {}
    for pref in prefixes:
        dfs = []
        for i in range(args.n_runs):
            df = load_export(os.path.join(args.exports_dir,
                                          f'{pref}-{args.data}-test-{i}.csv'))
            if df is not None:
                dfs.append(df)
        if not dfs:
            raise SystemExit(f'{pref}: no test exports found in {args.exports_dir}')
        all_dfs[pref] = dfs
        print(f'{pref}: loaded {len(dfs)} runs')

    flat = [df for dfs in all_dfs.values() for df in dfs]
    gaps = compute_gaps(args.data_csv, flat)

    records = []
    for pref, label in zip(prefixes, labels):
        per_run = [r for r in (analyze_run(df, gaps) for df in all_dfs[pref])
                   if r is not None]
        for gap_col in ['gap_src', 'gap_pair']:
            for b in range(len(BUCKET_LABELS)):
                offset = 0 if gap_col == 'gap_src' else len(BUCKET_LABELS)
                idx = offset + b
                aucs = [r[idx][3] for r in per_run if not np.isnan(r[idx][3])]
                aps = [r[idx][4] for r in per_run if not np.isnan(r[idx][4])]
                ns = [r[idx][2] for r in per_run]
                if not aucs:
                    continue
                records.append({
                    'prefix': pref, 'label': label, 'gap': gap_col,
                    'bucket': BUCKET_LABELS[b],
                    'n_edges_mean': float(np.mean(ns)),
                    'auc_mean': float(np.mean(aucs)),
                    'auc_std': float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
                    'ap_mean': float(np.mean(aps)),
                    'ap_std': float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
                })

    table = pd.DataFrame(records)
    csv_out = args.out.replace('.png', '.csv')
    table.to_csv(csv_out, index=False)
    print(table.to_string(index=False))
    print(f'overlay CSV saved: {csv_out}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xs = []
    for i in range(len(BUCKET_LABELS)):
        left, right = BUCKET_EDGES[i], BUCKET_EDGES[i + 1]
        if left == 0:
            x = 1800.0
        elif np.isinf(right):
            x = left * 1.5
        else:
            x = np.sqrt(left * right)
        xs.append(x)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ci, pref in enumerate(prefixes):
        sub = table[table['prefix'] == pref]
        color = OVERLAY_COLORS[ci % len(OVERLAY_COLORS)]
        for axi, gap_col in zip(axes, ['gap_src', 'gap_pair']):
            g = sub[sub['gap'] == gap_col].set_index('bucket').reindex(BUCKET_LABELS)
            for metric, ls, mk in (('auc', '-', 'o'), ('ap', '--', 's')):
                axi.errorbar(xs, g[f'{metric}_mean'], yerr=g[f'{metric}_std'],
                             marker=mk, ms=4, capsize=3, ls=ls, color=color,
                             label=f'{labels[ci]} ({metric.upper()})')

    for axi, gap_col in zip(axes, ['gap_src', 'gap_pair']):
        axi.set_xscale('log')
        axi.set_xticks(xs)
        axi.set_xticklabels(BUCKET_LABELS, rotation=30, ha='right', fontsize=9)
        axi.set_xlabel('time since last interaction', fontsize=11)
        axi.set_ylabel('AUC / AP', fontsize=11)
        axi.set_title(f'test set - {gap_col}', fontsize=13)
        axi.set_ylim(0.5, 1.0)
        axi.grid(alpha=0.3, linestyle='--')
        axi.legend(fontsize=8, loc='lower left', ncol=2, framealpha=0.9)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(args.out, dpi=200, bbox_inches='tight')
    print(f'overlay figure saved: {args.out}')


def main():
    parser = argparse.ArgumentParser(description='Forgetting curve analysis for TGN exports.')
    parser.add_argument('--data-csv', default='data/ml_wikipedia.csv')
    parser.add_argument('--exports-dir', default='exports')
    parser.add_argument('--prefix', default=None)
    parser.add_argument('--data', default='wikipedia')
    parser.add_argument('--n-runs', type=int, default=5)
    parser.add_argument('--out', default='forgetting_curve.png')
    parser.add_argument('--overlay-prefixes', default=None,
                        help='Comma-separated prefixes to overlay on one figure')
    parser.add_argument('--overlay-labels', default=None,
                        help='Comma-separated legend labels for --overlay-prefixes')
    args = parser.parse_args()
    if not args.overlay_prefixes and not args.prefix:
        parser.error('--prefix is required unless --overlay-prefixes is given')
    if args.overlay_prefixes:
        overlay_main(args)
        return

    test_dfs, nn_dfs = [], []
    for i in range(args.n_runs):
        test_dfs.append(load_export(os.path.join(args.exports_dir,
                                                 f'{args.prefix}-{args.data}-test-{i}.csv')))
        nn_dfs.append(load_export(os.path.join(args.exports_dir,
                                               f'{args.prefix}-{args.data}-nntest-{i}.csv')))

    if all(d is None for d in test_dfs + nn_dfs):
        raise SystemExit('未找到任何导出文件，请确认先用打补丁后的脚本重跑训练。')

    gaps = compute_gaps(args.data_csv, test_dfs + nn_dfs)
    records = []
    for name, dfs in [('test', test_dfs), ('nntest', nn_dfs)]:
        per_run = []
        for i, df in enumerate(dfs):
            r = analyze_run(df, gaps)
            if r is not None:
                per_run.append(r)
        if not per_run:
            continue
        for gap_col in ['gap_src', 'gap_pair']:
            for b in range(len(BUCKET_LABELS)):
                offset = 0 if gap_col == 'gap_src' else len(BUCKET_LABELS)
                idx = offset + b
                aucs = [r[idx][3] for r in per_run]
                aps = [r[idx][4] for r in per_run]
                ns = [r[idx][2] for r in per_run]
                aucs = [x for x in aucs if not np.isnan(x)]
                aps = [x for x in aps if not np.isnan(x)]
                if not aucs:
                    continue
                records.append({
                    'set': name, 'gap': gap_col, 'bucket': BUCKET_LABELS[b],
                    'n_edges_mean': float(np.mean(ns)),
                    'auc_mean': float(np.mean(aucs)), 'auc_std': float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
                    'ap_mean': float(np.mean(aps)), 'ap_std': float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
                })

    table = pd.DataFrame(records)
    csv_out = args.out.replace('.png', '.csv')
    table.to_csv(csv_out, index=False)
    print(table.to_string(index=False))
    print(f'\n表格已保存: {csv_out}')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('未安装 matplotlib，跳过绘图（表格与 CSV 已保存）。')
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, gap_col in zip(axes, ['gap_src', 'gap_pair']):
        sub = table[(table['set'] == 'test') & (table['gap'] == gap_col)].reset_index(drop=True)

        # 修复：重新计算每个桶的x坐标，适配对数轴，避免0值导致标签堆叠
        xs = []
        for i in range(len(BUCKET_LABELS)):
            left = BUCKET_EDGES[i]
            right = BUCKET_EDGES[i + 1]
            if left == 0:
                # 第一个桶(<1h)用0.5小时作为代表点，避免0值在对数轴上无意义
                x = 1800.0
            elif np.isinf(right):
                # 最后一个桶(>=14d)用左边界1.5倍作为代表点，避免过度靠右
                x = left * 1.5
            else:
                # 中间桶用几何平均，在对数轴上居中
                x = np.sqrt(left * right)
            xs.append(x)

        ax.errorbar(xs, sub['auc_mean'].to_numpy(), yerr=sub['auc_std'].to_numpy(),
                    marker='o', capsize=3, label='AUC', linewidth=1.5)
        ax.errorbar(xs, sub['ap_mean'].to_numpy(), yerr=sub['ap_std'].to_numpy(),
                    marker='s', capsize=3, label='AP', linewidth=1.5)

        ax.set_xscale('log')
        ax.set_xticks(xs)
        ax.set_xticklabels(BUCKET_LABELS, rotation=30, ha='right', fontsize=9)
        ax.set_xlabel('time since last interaction', fontsize=11)
        ax.set_ylabel('AUC / AP', fontsize=11)
        ax.set_title(f'test set - {gap_col}', fontsize=13)
        ax.set_ylim(0.5, 1.0)
        ax.grid(alpha=0.3, linestyle='--')
        ax.legend(loc='lower left', framealpha=0.9)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)  # 给x轴旋转标签预留底部空间，防止被截断
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print(f'曲线已保存: {args.out}')


if __name__ == '__main__':
    main()