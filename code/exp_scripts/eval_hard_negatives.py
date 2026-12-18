# -*- coding: utf-8 -*-
"""Re-evaluate trained checkpoints under harder negative sampling.

The standard TGN protocol draws one negative destination uniformly from all nodes,
which makes "inactive" nodes frequent negatives.  Following the critique of dynamic
link-prediction evaluation [23], [24], we add a *historical* sampler that draws the
negative destination uniformly from the destinations of events that occurred strictly
before the scored edge, i.e. from nodes that are actually active.

The same negative samples are used for every model, so differences between models are
not attributable to the sampler.

Usage:
  python exp_scripts/eval_hard_negatives.py --data wikipedia \
      --models "wiki-mem-p15e=--use_memory;\
wiki-rmf-causal=--use_memory --dual_memory --no_gap_gate --fusion_uses_short --causal_fusion;\
wiki-rmf-gate-short-causal=--use_memory --dual_memory --fusion_uses_short --causal_fusion" \
      --out diag/hard_neg_wikipedia.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.tgn import TGN
from utils.utils import RandEdgeSampler, get_neighbor_finder
from utils.data_processing import get_data, compute_time_statistics

BATCH = 200
NB = 10
BUCKET_EDGES = [0, 3600, 6 * 3600, 24 * 3600, 3 * 24 * 3600, 7 * 24 * 3600,
                14 * 24 * 3600, np.inf]
BUCKET_LABELS = ['<1h', '1-6h', '6-24h', '1-3d', '3-7d', '7-14d', '>=14d']


def build_model(prefix, data, device, flags):
    nf, ef, full, train, val, test, _, _ = get_data(data)
    tr_ngh = get_neighbor_finder(train, False)
    full_ngh = get_neighbor_finder(full, False)
    ms, ss, md, sd = compute_time_statistics(full.sources, full.destinations, full.timestamps)
    kw = {}
    for f in flags.split():
        kw[f.lstrip('-')] = True
    use_memory = kw.pop('use_memory', False) or kw.get('dual_memory', False)
    model = TGN(neighbor_finder=tr_ngh, node_features=nf, edge_features=ef, device=device,
                n_layers=1, n_heads=2, dropout=0.1, use_memory=use_memory,
                memory_update_at_start=False, message_dimension=100, memory_dimension=172,
                embedding_module_type='graph_attention', message_function='identity',
                aggregator_type='last', memory_updater_type='gru', n_neighbors=NB,
                mean_time_shift_src=ms, std_time_shift_src=ss,
                mean_time_shift_dst=md, std_time_shift_dst=sd, **kw)
    ckpt = os.path.join('saved_models', f'{prefix}-{data}.pth')
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    return model.to(device).eval(), train, val, test, full, full_ngh, tr_ngh


def historical_negatives(full_data, test_data, seed=7):
    """One negative destination per test edge, drawn from destinations seen earlier."""
    rng = np.random.RandomState(seed)
    dests = full_data.destinations
    n = len(test_data.sources)
    out = np.empty(n, dtype=np.int64)
    for k in range(n):
        pool = int(test_data.edge_idxs[k])
        cand = dests[rng.randint(0, pool)] if pool > 0 else dests[0]
        for _ in range(20):
            if cand != test_data.destinations[k]:
                break
            cand = dests[rng.randint(0, pool)] if pool > 0 else dests[0]
        out[k] = cand
    return out


def score_batch(model, s, d, n, t, eidx):
    ns = len(s)
    nodes = np.concatenate([s, d, n])
    timestamps = np.concatenate([t, t, t])
    memory = model.memory.get_memory(list(range(model.n_nodes)))
    lu = model.memory.last_update.clone()   # pre-update clock (the live tensor is written below)
    fused_pre = None
    if model.dual_memory:
        fused_pre = (memory[nodes] if model.fusion_uses_short
                     else model.memory.get_long_memory(nodes).clone())
    et = torch.LongTensor(t).to(model.device)
    td = torch.cat([
        (et - lu[s].long() - model.mean_time_shift_src) / model.std_time_shift_src,
        (et - lu[d].long() - model.mean_time_shift_dst) / model.std_time_shift_dst,
        (et - lu[n].long() - model.mean_time_shift_dst) / model.std_time_shift_dst])
    emb = model.embedding_module.compute_embedding(
        memory=memory, source_nodes=nodes, timestamps=timestamps, n_layers=model.n_layers,
        n_neighbors=NB, time_diffs=td)
    se, de, ne = emb[:ns], emb[ns:2 * ns], emb[2 * ns:]

    us, sm = model.get_raw_messages(s, se, d, de, t, eidx)
    ud, dm = model.get_raw_messages(d, de, s, se, t, eidx)
    model.update_memory(us, sm)
    model.update_memory(ud, dm)

    h = torch.cat([se, de, ne], dim=0)
    if model.dual_memory:
        gate = 1.0
        if not model.no_gap_gate:
            node_times = torch.cat([torch.LongTensor(t)] * 3).to(model.device)
            dt = (node_times - lu[nodes].long()).float()
            dt = (dt - model.mean_time_shift_dst) / model.std_time_shift_dst
            gate = torch.sigmoid(model.gap_gamma * (dt - model.gap_tau)).unsqueeze(-1)
        proj = fused_pre if model.identity_proj else model.long_term_proj(fused_pre)
        h = h + gate * proj
    sc = model.affinity_score(
        torch.cat([h[:ns], h[:ns]], dim=0),
        torch.cat([h[ns:2 * ns], h[2 * ns:]])).squeeze(0)
    return sc[:ns].sigmoid(), sc[ns:].sigmoid()


def evaluate(model, data, negatives, warm_train, warm_val, tr_s, va_s, tr_ngh, full_ngh):
    """negatives: array of negative destinations, one per test edge."""
    if model.use_memory:
        model.memory.__init_memory__()
    model.set_neighbor_finder(tr_ngh)
    _replay(model, warm_train, tr_s)
    model.set_neighbor_finder(full_ngh)
    _replay(model, warm_val, va_s)

    n = len(data.sources)
    ps, ns_ = [], []
    with torch.no_grad():
        for k in range(-(-n // BATCH)):
            a, b = k * BATCH, min(n, (k + 1) * BATCH)
            p, q = score_batch(model, data.sources[a:b], data.destinations[a:b],
                               negatives[a:b], data.timestamps[a:b], data.edge_idxs[a:b])
            ps.append(p.cpu().numpy()); ns_.append(q.cpu().numpy())
    return np.concatenate(ps), np.concatenate(ns_)


def _replay(model, data, sampler):
    n = len(data.sources)
    with torch.no_grad():
        for k in range(-(-n // BATCH)):
            a, b = k * BATCH, min(n, (k + 1) * BATCH)
            _, neg = sampler.sample(b - a)
            score_batch(model, data.sources[a:b], data.destinations[a:b], neg,
                        data.timestamps[a:b], data.edge_idxs[a:b])


def compute_gaps(ml_path, idx_wanted):
    events = pd.read_csv(ml_path).sort_values('ts').reset_index(drop=True)
    wanted = set(int(i) for i in idx_wanted)
    last, out = {}, {}
    for row in events.itertuples(index=False):
        u, i, ts, idx = int(row.u), int(row.i), float(row.ts), int(row.idx)
        if idx in wanted:
            out[idx] = ts - last.get(u, np.nan)
        if ts > last.get(u, -np.inf):
            last[u] = ts
        if ts > last.get(i, -np.inf):
            last[i] = ts
    return out


def bucket_auc(gap, pos, neg):
    g = np.asarray(gap, float)
    ok = ~np.isnan(g)
    b = np.digitize(g, BUCKET_EDGES[1:-1])
    res = {}
    for k in range(len(BUCKET_LABELS)):
        sel = np.where(ok & (b == k))[0]
        if len(sel) < 5:
            continue
        y = np.concatenate([np.ones(len(sel)), np.zeros(len(sel))])
        res[BUCKET_LABELS[k]] = float(roc_auc_score(
            y, np.concatenate([pos[sel], neg[sel]])))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--models', required=True,
                    help='prefix=flags pairs separated by ";"')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    torch.manual_seed(0); np.random.seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # data and negative sets are shared across models
    nf, ef, full, train, val, test, _, _ = get_data(args.data)
    tr_s = RandEdgeSampler(train.sources, train.destinations)
    va_s = RandEdgeSampler(full.sources, full.destinations, seed=0)
    te_s = RandEdgeSampler(full.sources, full.destinations, seed=2)
    hist = historical_negatives(full, test, seed=args.seed)
    _, uni = te_s.sample(len(test.sources))
    gaps = compute_gaps(f'data/ml_{args.data}.csv', test.edge_idxs)
    gap_arr = np.array([gaps.get(int(i), np.nan) for i in test.edge_idxs], float)

    rows = []
    for spec in args.models.split(';'):
        prefix, _, flags = spec.partition('=')
        prefix, flags = prefix.strip(), flags.strip()
        model, _, _, _, _, full_ngh, tr_ngh = build_model(prefix, args.data, device, flags)
        out = {'prefix': prefix, 'data': args.data}
        for name, negs in (('uniform', uni), ('historical', hist)):
            p, q = evaluate(model, test, negs, train, val, tr_s, va_s, tr_ngh, full_ngh)
            y = np.concatenate([np.ones(len(p)), np.zeros(len(p))])
            s = np.concatenate([p, q])
            out[name] = {'auc': float(roc_auc_score(y, s)),
                         'ap': float(average_precision_score(y, s)),
                         'curve': bucket_auc(gap_arr, p, q)}
            print(f'{prefix:32s} {name:11s} AUC={out[name]["auc"]:.4f} '
                  f'AP={out[name]["ap"]:.4f}', flush=True)
        rows.append(out)
        del model
        torch.cuda.empty_cache()

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2)
    print('saved', args.out)


if __name__ == '__main__':
    main()
