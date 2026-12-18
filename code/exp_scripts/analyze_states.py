# -*- coding: utf-8 -*-
"""Frozen-probe analysis: is temporal forgetting a storage or a utilization problem?

Given a capture produced by exp_scripts/capture_states.py, we fit linear probes on
the earlier half of the test edges and evaluate on the later half, comparing three
read-out paths on exactly the same edges and gap buckets:

    model score   the trained model's own prediction
    probe S       logistic regression on the causal memory states  [S(u), S(v)]
    probe h       logistic regression on the message-passing states [h(u), h(v)]

If probe S stays flat across gap buckets while the model score decays, the memory
still holds the long-gap information and the loss happens downstream (utilization).
If probe h also decays, the information is already lost in message passing.

Usage:
  python exp_scripts/analyze_states.py --npz diag/wiki-mem.npz \
      --data-csv data/ml_wikipedia.csv --label "TGN (single memory)" \
      --out diag/wiki-mem-probe
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BUCKET_EDGES = [0, 3600, 6 * 3600, 24 * 3600, 3 * 24 * 3600, 7 * 24 * 3600,
                14 * 24 * 3600, np.inf]
BUCKET_LABELS = ['<1h', '1-6h', '6-24h', '1-3d', '3-7d', '7-14d', '>=14d']


def compute_gaps(ml_path, idx_wanted):
    """gap for each requested edge index, using the full event history (strictly earlier)."""
    events = pd.read_csv(ml_path).sort_values('ts').reset_index(drop=True)
    wanted = set(int(i) for i in idx_wanted)
    last_node, last_pair, out = {}, {}, {}
    for row in events.itertuples(index=False):
        u, i, ts, idx = int(row.u), int(row.i), float(row.ts), int(row.idx)
        if idx in wanted:
            gs = ts - last_node.get(u, np.nan)
            gd = ts - last_node.get(i, np.nan)
            gp = ts - last_pair.get((min(u, i), max(u, i)), np.nan)
            out[idx] = (gs, gd, gp)
        if ts > last_node.get(u, -np.inf):
            last_node[u] = ts
        if ts > last_node.get(i, -np.inf):
            last_node[i] = ts
        if ts > last_pair.get((min(u, i), max(u, i)), -np.inf):
            last_pair[(min(u, i), max(u, i))] = ts
    return out


def bucket_auc(gap, pos, neg):
    gap = np.asarray(gap, dtype=float)
    valid = ~np.isnan(gap)
    b = np.digitize(gap, BUCKET_EDGES[1:-1])
    out = []
    for k in range(len(BUCKET_LABELS)):
        sel = np.where(valid & (b == k))[0]
        if len(sel) < 5:
            out.append((BUCKET_LABELS[k], int(len(sel)), np.nan))
            continue
        y = np.concatenate([np.ones(len(sel)), np.zeros(len(sel))])
        s = np.concatenate([pos[sel], neg[sel]])
        out.append((BUCKET_LABELS[k], int(len(sel)), roc_auc_score(y, s)))
    return out


def fit_probe(X, y):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--data-csv', required=True)
    ap.add_argument('--label', default='model')
    ap.add_argument('--out', required=True)
    ap.add_argument('--fit-frac', type=float, default=0.5)
    args = ap.parse_args()

    z = np.load(args.npz)
    idx, ts = z['idx'], z['ts']
    src, dst, neg = z['src'], z['dst'], z['neg']
    pos, neg_s = z['pos'], z['neg_s']
    order = np.argsort(ts, kind='stable')
    gaps = compute_gaps(args.data_csv, idx)
    g = np.array([gaps.get(int(i), (np.nan,) * 3)[0] for i in idx], dtype=float)

    n = len(idx)
    cut = int(n * args.fit_frac)
    fit_sel, ev_sel = order[:cut], order[cut:]

    Xs_pos = np.concatenate([z['S_src'], z['S_dst']], axis=1)
    Xs_neg = np.concatenate([z['S_src'], z['S_neg']], axis=1)
    Xh_pos = np.concatenate([z['h_src'], z['h_dst']], axis=1)
    Xh_neg = np.concatenate([z['h_src'], z['h_neg']], axis=1)

    def probe_curve(Xp, Xn):
        Xf = np.concatenate([Xp[fit_sel], Xn[fit_sel]], axis=0)
        yf = np.concatenate([np.ones(len(fit_sel)), np.zeros(len(fit_sel))])
        f = fit_probe(Xf, yf)
        return f(Xp[ev_sel]), f(Xn[ev_sel])

    pS, nS = probe_curve(Xs_pos, Xs_neg)
    pH, nH = probe_curve(Xh_pos, Xh_neg)

    rows = []
    for name, pp, pn in (('model', pos[ev_sel], neg_s[ev_sel]),
                         ('probe_S', pS, nS),
                         ('probe_h', pH, nH)):
        for bucket, cnt, auc in bucket_auc(g[ev_sel], pp, pn):
            rows.append({'model': args.label, 'readout': name, 'bucket': bucket,
                         'n_edges': cnt, 'auc': auc})
        y = np.concatenate([np.ones(len(ev_sel)), np.zeros(len(ev_sel))])
        auc_all = roc_auc_score(y, np.concatenate([pp, pn]))
        ap_all = average_precision_score(y, np.concatenate([pp, pn]))
        rows.append({'model': args.label, 'readout': name, 'bucket': 'ALL',
                     'n_edges': len(ev_sel), 'auc': auc_all, 'ap': ap_all})

    df = pd.DataFrame(rows)
    df.to_csv(args.out + '.csv', index=False)
    print(df.to_string(index=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xs = [1800.0] + [np.sqrt(BUCKET_EDGES[i] * BUCKET_EDGES[i + 1]) for i in range(1, 6)] + \
         [BUCKET_EDGES[6] * 1.5]
    styles = {'model': ('o-', '#d62728'), 'probe_S': ('s--', '#1f77b4'),
              'probe_h': ('^-.', '#2ca02c')}
    for name in ('model', 'probe_S', 'probe_h'):
        sub = df[(df.readout == name) & (df.bucket != 'ALL')].set_index('bucket').reindex(
            BUCKET_LABELS)
        mk, col = styles[name]
        ax.plot(xs, sub['auc'], mk, color=col, ms=4, lw=1.4, label=name)
    ax.set_xscale('log')
    ax.set_xticks(xs); ax.set_xticklabels(BUCKET_LABELS, rotation=30, ha='right', fontsize=8)
    ax.set_xlabel('time since last interaction'); ax.set_ylabel('AUC')
    ax.set_ylim(0.6, 1.0); ax.grid(alpha=0.3, ls='--')
    ax.legend(fontsize=8, loc='lower left')
    ax.set_title(args.label, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out + '.png', dpi=200, bbox_inches='tight')
    print('saved', args.out + '.csv/.png')
    print(json.dumps({'label': args.label,
                      'all': df[df.bucket == 'ALL'][['readout', 'auc', 'ap']].to_dict('records')},
                     indent=2, default=float))


if __name__ == '__main__':
    main()
