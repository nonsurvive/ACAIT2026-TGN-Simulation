# -*- coding: utf-8 -*-
"""Quantify the end-of-batch memory-read pitfall.

With --memory_update_at_end, TGN writes the current batch's messages into memory
inside compute_temporal_embeddings.  A fusion head that then reads
memory[node] observes states that already contain the event being scored:
every true destination of the batch has just been written, whereas a uniformly
sampled negative almost never has.  This script measures how separable the two
groups are by that "was this node written in this batch" indicator alone.

Usage: python exp_scripts/leak_statistics.py --data wikipedia --batch 200
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import RandEdgeSampler
from utils.data_processing import get_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='wikipedia')
    ap.add_argument('--batch', type=int, default=200)
    args = ap.parse_args()

    _, _, full_data, train_data, val_data, test_data, _, _ = get_data(args.data)
    sampler = RandEdgeSampler(full_data.sources, full_data.destinations, seed=2)

    n = len(test_data.sources)
    nb = -(-n // args.batch)
    tot_pos_fresh = tot_neg_fresh = tot = 0
    neg_in_src_fresh = 0
    for k in range(nb):
        a, b = k * args.batch, min(n, (k + 1) * args.batch)
        s, d = test_data.sources[a:b], test_data.destinations[a:b]
        _, neg = sampler.sample(len(s))
        written = set(np.concatenate([s, d]).tolist())
        pos_fresh = np.isin(d, list(written)).sum()
        neg_fresh = np.isin(neg, list(written)).sum()
        tot_pos_fresh += int(pos_fresh)
        tot_neg_fresh += int(neg_fresh)
        tot += len(s)
    print(f'dataset={args.data} batch={args.batch} test_edges={tot}')
    print(f'true destinations written in their own batch : {tot_pos_fresh/tot:.4f}')
    print(f'negative destinations written in same batch  : {tot_neg_fresh/tot:.4f}')
    p, q = tot_pos_fresh / tot, tot_neg_fresh / tot
    if p * (1 - q) + q * (1 - p) > 0:
        print(f'balanced accuracy of the "written-this-batch" indicator alone: '
              f'{0.5*(p + (1-q)):.4f}')
    print(f'chance-level AUC of that indicator: {0.5*(p + 1 - q):.4f}')


if __name__ == '__main__':
    main()
