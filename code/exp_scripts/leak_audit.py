# -*- coding: utf-8 -*-
"""Read-out audit: evaluate one trained checkpoint under both memory read-out conventions.

  post : read the fused channel after the batch update (non-causal, leaks the scored edge)
  pre  : read the pre-batch snapshot (causal, used everywhere in the paper)

Usage:
  python exp_scripts/leak_audit.py --prefix wiki-dual12-shortproj-p15e --data wikipedia \
      --flags "--use_memory --dual_memory --no_gap_gate --fusion_uses_short" --out diag/audit_old
  python exp_scripts/leak_audit.py --prefix wiki-rmf-causal --data wikipedia \
      --flags "--use_memory --dual_memory --no_gap_gate --fusion_uses_short --causal_fusion" \
      --out diag/audit_causal
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.tgn import TGN
from utils.utils import RandEdgeSampler, get_neighbor_finder
from utils.data_processing import get_data, compute_time_statistics

BATCH = 200
NB = 10
BUCKET_EDGES = [0, 3600, 6 * 3600, 24 * 3600, 3 * 24 * 3600, 7 * 24 * 3600,
                14 * 24 * 3600, np.inf]
BUCKET_LABELS = ['<1h', '1-6h', '6-24h', '1-3d', '3-7d', '7-14d', '>=14d']


def build(prefix, data, device, flags):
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
    model.load_state_dict(torch.load(os.path.join('saved_models', f'{prefix}-{data}.pth'),
                                     map_location=device, weights_only=False))
    return model.to(device).eval(), train, val, test, full, full_ngh, tr_ngh


def score(model, s, d, n, t, eidx, mode):
    ns = len(s)
    nodes = np.concatenate([s, d, n])
    timestamps = np.concatenate([t, t, t])
    memory = model.memory.get_memory(list(range(model.n_nodes)))
    lu = model.memory.last_update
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
        fused = memory[nodes] if mode == 'pre' else model.memory.get_memory(nodes)
        h = h + model.long_term_proj(fused)
    sc = model.affinity_score(
        torch.cat([h[:ns], h[:ns]], dim=0),
        torch.cat([h[ns:2 * ns], h[2 * ns:]])).squeeze(0)
    return sc[:ns].sigmoid(), sc[ns:].sigmoid()


def run(model, data, sampler, mode, want_gap=False):
    n = len(data.sources)
    ps, ns_, idx, ts = [], [], [], []
    with torch.no_grad():
        for k in range(-(-n // BATCH)):
            a, b = k * BATCH, min(n, (k + 1) * BATCH)
            s, d = data.sources[a:b], data.destinations[a:b]
            t, ei = data.timestamps[a:b], data.edge_idxs[a:b]
            _, neg = sampler.sample(len(s))
            p, q = score(model, s, d, neg, t, ei, mode)
            ps.append(p.cpu().numpy()); ns_.append(q.cpu().numpy())
            idx.append(ei); ts.append(t)
    ps = np.concatenate(ps); ns_ = np.concatenate(ns_)
    y = np.concatenate([np.ones(len(ps)), np.zeros(len(ps))])
    auc = roc_auc_score(y, np.concatenate([ps, ns_]))
    if not want_gap:
        return auc, None
    return auc, (np.concatenate(idx), np.concatenate(ts), ps, ns_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--flags', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gap-csv', default=None)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    torch.manual_seed(0); np.random.seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model, train, val, test, full, full_ngh, tr_ngh = build(
        args.prefix, args.data, device, args.flags)
    tr_s = RandEdgeSampler(train.sources, train.destinations)
    va_s = RandEdgeSampler(full.sources, full.destinations, seed=0)
    te_s = RandEdgeSampler(full.sources, full.destinations, seed=2)

    out = {'prefix': args.prefix}
    for mode in ('pre', 'post'):
        if model.use_memory:
            model.memory.__init_memory__()
        model.set_neighbor_finder(tr_ngh); run(model, train, tr_s, mode)
        model.set_neighbor_finder(full_ngh); run(model, val, va_s, mode)
        auc, extra = run(model, test, te_s, mode, want_gap=bool(args.gap_csv))
        out[mode] = float(auc)
        print(f'{args.prefix:32s} {mode:5s} AUC = {auc:.4f}', flush=True)
        if extra is not None:
            idx, ts, p, q = extra
            ev = pd.read_csv(args.gap_csv).sort_values('ts').reset_index(drop=True)
            want = set(int(i) for i in idx)
            last, gaps = {}, {}
            for row in ev.itertuples(index=False):
                u, i2, tt, ix = int(row.u), int(row.i), float(row.ts), int(row.idx)
                if ix in want:
                    gaps[ix] = tt - last.get(u, np.nan)
                if tt > last.get(u, -np.inf):
                    last[u] = tt
                if tt > last.get(i2, -np.inf):
                    last[i2] = tt
            g = np.array([gaps.get(int(i), np.nan) for i in idx], float)
            ok = ~np.isnan(g)
            bidx = np.digitize(g, BUCKET_EDGES[1:-1])
            curve = {}
            for k in range(len(BUCKET_LABELS)):
                sel = np.where(ok & (bidx == k))[0]
                if len(sel) < 5:
                    continue
                yy = np.concatenate([np.ones(len(sel)), np.zeros(len(sel))])
                curve[BUCKET_LABELS[k]] = float(roc_auc_score(
                    yy, np.concatenate([p[sel], q[sel]])))
            out[mode + '_curve'] = curve
            print('   bucket AUC:', {k: round(v, 4) for k, v in curve.items()}, flush=True)
    with open(args.out + '.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
