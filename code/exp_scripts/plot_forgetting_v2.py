# -*- coding: utf-8 -*-
"""Single-panel forgetting curves (gap-src AUC) for a set of experiment prefixes.

Usage:
  python exp_scripts/plot_forgetting_v2.py \
      --prefixes wiki-nomem-p15e,wiki-mem-p15e,jodie-wiki,wiki-rmfL-causal,wiki-rmf-causal \
      --labels "TGAT-style (no memory),JODIE,TGN,RMF-TGN (running mean),RMF-TGN (ours)" \
      --data wikipedia --n-runs 5 --out forgetting_curves.png
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BUCKET_EDGES = [0, 3600, 6 * 3600, 24 * 3600, 3 * 24 * 3600, 7 * 24 * 3600,
                14 * 24 * 3600, np.inf]
BUCKET_LABELS = ['<1h', '1-6h', '6-24h', '1-3d', '3-7d', '7-14d', '>=14d']


def compute_gaps(ml_path, wanted):
    events = pd.read_csv(ml_path).sort_values('ts').reset_index(drop=True)
    wanted = set(int(i) for i in wanted)
    last_node, out = {}, {}
    for row in events.itertuples(index=False):
        u, i, ts, idx = int(row.u), int(row.i), float(row.ts), int(row.idx)
        if idx in wanted:
            out[idx] = ts - last_node.get(u, np.nan)
        if ts > last_node.get(u, -np.inf):
            last_node[u] = ts
        if ts > last_node.get(i, -np.inf):
            last_node[i] = ts
    return out


def bucket_auc(gap, pos, neg):
    gap = np.asarray(gap, float)
    ok = ~np.isnan(gap)
    b = np.digitize(gap, BUCKET_EDGES[1:-1])
    res = []
    for k in range(len(BUCKET_LABELS)):
        sel = np.where(ok & (b == k))[0]
        if len(sel) < 5:
            res.append(np.nan)
            continue
        y = np.concatenate([np.ones(len(sel)), np.zeros(len(sel))])
        res.append(roc_auc_score(y, np.concatenate([pos[sel], neg[sel]])))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefixes', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--data', default='wikipedia')
    ap.add_argument('--data-csv', default=None)
    ap.add_argument('--exports', default='exports')
    ap.add_argument('--n-runs', type=int, default=5)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    prefixes = [s.strip() for s in args.prefixes.split(',')]
    labels = [s.strip() for s in args.labels.split(',')]
    data_csv = args.data_csv or f'data/ml_{args.data}.csv'

    dfs = {}
    for p in prefixes:
        runs = []
        for i in range(args.n_runs):
            f = os.path.join(args.exports, f'{p}-{args.data}-test-{i}.csv')
            if os.path.exists(f):
                runs.append(pd.read_csv(f))
        dfs[p] = runs
        print(f'{p}: {len(runs)} runs')

    all_idx = set()
    for runs in dfs.values():
        for d in runs:
            all_idx.update(d['idx'].astype(int).tolist())
    gaps = compute_gaps(data_csv, all_idx)

    curves = {}
    for p in prefixes:
        per = []
        for d in dfs[p]:
            g = d['idx'].astype(int).map(lambda x: gaps.get(x, np.nan)).to_numpy(float)
            per.append(bucket_auc(g, d['pos_score'].to_numpy(float),
                                  d['neg_score'].to_numpy(float)))
        a = np.array(per, float)
        curves[p] = (np.nanmean(a, axis=0), np.nanstd(a, axis=0, ddof=1)
                     if len(per) > 1 else np.zeros(len(BUCKET_LABELS)))
        print(p, np.round(curves[p][0], 4))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xs = [1800.0] + [np.sqrt(BUCKET_EDGES[i] * BUCKET_EDGES[i + 1]) for i in range(1, 6)] + \
         [BUCKET_EDGES[6] * 1.5]
    colors = ['#7f7f7f', '#ff7f0e', '#d62728', '#9467bd', '#1f77b4']
    markers = ['v', '^', 'o', 's', 'D']
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    for k, p in enumerate(prefixes):
        m, s = curves[p]
        ax.errorbar(xs, m, yerr=s, marker=markers[k % 5], ms=4, lw=1.5, capsize=2.5,
                    color=colors[k % 5], label=labels[k])
    ax.set_xscale('log')
    ax.set_xticks(xs)
    ax.set_xticklabels(BUCKET_LABELS, fontsize=8)
    ax.set_xlabel('time since the source node\u2019s last interaction', fontsize=9)
    ax.set_ylabel('AUC', fontsize=9)
    ax.set_ylim(0.62, 1.005)
    ax.grid(alpha=0.3, ls='--', lw=0.6)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, loc='lower left', ncol=2, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=300, bbox_inches='tight')
    print('saved', args.out)


if __name__ == '__main__':
    main()
