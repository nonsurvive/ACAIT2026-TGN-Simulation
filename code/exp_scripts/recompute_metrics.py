# -*- coding: utf-8 -*-
"""Recompute transductive (old-node) and inductive (new-node) AUC/AP for every
experiment prefix from the per-edge prediction exports.

Usage:  python recompute_metrics.py [--exports exports] [--out metrics_all.csv]
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def run_metrics(path):
    df = pd.read_csv(path)
    if len(df) == 0:
        return None
    pos = df['pos_score'].to_numpy(dtype=float)
    neg = df['neg_score'].to_numpy(dtype=float)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    return roc_auc_score(y, s), average_precision_score(y, s), len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exports', default='exports')
    ap.add_argument('--out', default='metrics_all.csv')
    args = ap.parse_args()

    pat = re.compile(r'^(?P<prefix>.+?)-(?P<data>[a-z_]+)-(?P<kind>test|nntest)-(?P<run>\d+)\.csv$')
    groups = defaultdict(lambda: {'test': {}, 'nntest': {}})
    for fn in sorted(os.listdir(args.exports)):
        m = pat.match(fn)
        if not m:
            continue
        key = (m.group('prefix'), m.group('data'))
        groups[key][m.group('kind')][int(m.group('run'))] = os.path.join(args.exports, fn)

    rows = []
    for (prefix, data), kinds in sorted(groups.items()):
        rec = {'prefix': prefix, 'data': data}
        for kind, label in (('test', 'old'), ('nntest', 'new')):
            aucs, aps, ns = [], [], []
            for run, path in sorted(kinds[kind].items()):
                r = run_metrics(path)
                if r is None:
                    continue
                aucs.append(r[0]); aps.append(r[1]); ns.append(r[2])
            if not aucs:
                continue
            # collapsed-run diagnostics
            rec[f'{label}_runs'] = len(aucs)
            rec[f'{label}_auc_mean'] = float(np.mean(aucs))
            rec[f'{label}_auc_std'] = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
            rec[f'{label}_ap_mean'] = float(np.mean(aps))
            rec[f'{label}_ap_std'] = float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0
            rec[f'{label}_auc_all'] = ','.join(f'{a:.4f}' for a in aucs)
            keep = [a for a in aucs if a > 0.6]
            if keep and len(keep) < len(aucs):
                rec[f'{label}_auc_mean_kept'] = float(np.mean(keep))
                rec[f'{label}_auc_std_kept'] = float(np.std(keep, ddof=1)) if len(keep) > 1 else 0.0
                rec[f'{label}_n_excluded'] = len(aucs) - len(keep)
        rows.append(rec)

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 50)
    cols = ['prefix', 'data', 'old_runs', 'old_auc_mean', 'old_auc_std', 'old_ap_mean',
            'old_auc_mean_kept', 'old_auc_std_kept', 'old_n_excluded',
            'new_auc_mean', 'new_auc_std', 'old_auc_all']
    print(table[[c for c in cols if c in table.columns]].to_string(index=False))
    print(f'\nsaved: {args.out}')


if __name__ == '__main__':
    main()
