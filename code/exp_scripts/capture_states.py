# -*- coding: utf-8 -*-
"""Capture per-edge states of a trained model on the test split.

For every test edge (u, v, t) we record the quantities available at prediction
time: the source gap, the model score, the pre-batch (causal) memory states
S(u), S(v) and the message-passing outputs h(u), h(v).  A separate analysis
script fits frozen linear probes on these states to locate where long-gap
information is lost.

Usage:
  python exp_scripts/capture_states.py --prefix wiki-mem-p15e --data wikipedia \
      --flags "--use_memory" --out diag/wiki-mem
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.tgn import TGN
from utils.utils import RandEdgeSampler, get_neighbor_finder
from utils.data_processing import get_data, compute_time_statistics

BATCH = 200
NUM_NEIGHBORS = 10


def build(prefix, data, device, flags):
    node_features, edge_features, full_data, train_data, val_data, test_data, _, _ = get_data(data)
    train_ngh = get_neighbor_finder(train_data, False)
    full_ngh = get_neighbor_finder(full_data, False)
    ms, ss, md, sd = compute_time_statistics(full_data.sources, full_data.destinations,
                                             full_data.timestamps)
    kw = {}
    for f in flags.split():
        kw[f.lstrip('-')] = True
    use_memory = kw.pop('use_memory', False) or kw.get('dual_memory', False)
    model = TGN(neighbor_finder=train_ngh, node_features=node_features,
                edge_features=edge_features, device=device, n_layers=1, n_heads=2, dropout=0.1,
                use_memory=use_memory, memory_update_at_start=False, message_dimension=100,
                memory_dimension=172, embedding_module_type='graph_attention',
                message_function='identity', aggregator_type='last', memory_updater_type='gru',
                n_neighbors=NUM_NEIGHBORS, mean_time_shift_src=ms, std_time_shift_src=ss,
                mean_time_shift_dst=md, std_time_shift_dst=sd, **kw)
    ckpt = os.path.join('saved_models', f'{prefix}-{data}.pth')
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    return model.to(device).eval(), train_data, val_data, test_data, full_data, full_ngh, train_ngh


def score_batch(model, s, d, n, t, eidx, capture=False):
    n_samples = len(s)
    nodes = np.concatenate([s, d, n])
    timestamps = np.concatenate([t, t, t])

    memory = None
    td = None
    fused_pre = None
    if model.use_memory:
        memory = model.memory.get_memory(list(range(model.n_nodes)))
        if model.dual_memory:
            fused_pre = (memory[nodes] if model.fusion_uses_short
                         else model.memory.get_long_memory(nodes).clone())
        lu = model.memory.last_update
        et = torch.LongTensor(t).to(model.device)
        td = torch.cat([
            (et - lu[s].long() - model.mean_time_shift_src) / model.std_time_shift_src,
            (et - lu[d].long() - model.mean_time_shift_dst) / model.std_time_shift_dst,
            (et - lu[n].long() - model.mean_time_shift_dst) / model.std_time_shift_dst])

    emb = model.embedding_module.compute_embedding(
        memory=memory, source_nodes=nodes, timestamps=timestamps, n_layers=model.n_layers,
        n_neighbors=NUM_NEIGHBORS, time_diffs=td)
    src_e, dst_e, neg_e = emb[:n_samples], emb[n_samples:2 * n_samples], emb[2 * n_samples:]

    if model.use_memory:
        us, sm = model.get_raw_messages(s, src_e, d, dst_e, t, eidx)
        ud, dm = model.get_raw_messages(d, dst_e, s, src_e, t, eidx)
        model.update_memory(us, sm)
        model.update_memory(ud, dm)

    h = torch.cat([src_e, dst_e, neg_e], dim=0)
    combined = h
    if model.dual_memory:
        if model.causal_fusion:
            fused = fused_pre
        else:
            fused = (model.memory.get_memory(nodes) if model.fusion_uses_short
                     else model.memory.get_long_memory(nodes))
        combined = h + (fused if model.identity_proj else model.long_term_proj(fused))

    sc = model.affinity_score(
        torch.cat([combined[:n_samples], combined[:n_samples]], dim=0),
        torch.cat([combined[n_samples:2 * n_samples], combined[2 * n_samples:]])).squeeze(0)
    pos, neg = sc[:n_samples].sigmoid(), sc[n_samples:].sigmoid()
    if not capture:
        return pos, neg
    return dict(idx=eidx, ts=t, src=s, dst=d, neg=n, pos=pos.cpu().numpy(),
                neg_s=neg.cpu().numpy(), h_src=h[:n_samples].cpu().numpy(),
                h_dst=h[n_samples:2 * n_samples].cpu().numpy(),
                h_neg=h[2 * n_samples:].cpu().numpy(),
                S_src=(memory[s].cpu().numpy() if memory is not None else np.zeros((n_samples, 1))),
                S_dst=(memory[d].cpu().numpy() if memory is not None else np.zeros((n_samples, 1))),
                S_neg=(memory[n].cpu().numpy() if memory is not None else np.zeros((n_samples, 1))))


def run_split(model, data, sampler, capture=False):
    n = len(data.sources)
    nb = math.ceil(n / BATCH)
    acc = []
    with torch.no_grad():
        for k in range(nb):
            a, b = k * BATCH, min(n, (k + 1) * BATCH)
            s, d = data.sources[a:b], data.destinations[a:b]
            t, ei = data.timestamps[a:b], data.edge_idxs[a:b]
            _, neg = sampler.sample(len(s))
            out = score_batch(model, s, d, neg, t, ei, capture=capture)
            if capture:
                acc.append(out)
    if not capture:
        return None
    return {k: np.concatenate([a[k] for a in acc]) for k in acc[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--flags', default='--use_memory')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model, train_data, val_data, test_data, full_data, full_ngh, train_ngh = build(
        args.prefix, args.data, device, args.flags)

    tr_s = RandEdgeSampler(train_data.sources, train_data.destinations)
    va_s = RandEdgeSampler(full_data.sources, full_data.destinations, seed=0)
    te_s = RandEdgeSampler(full_data.sources, full_data.destinations, seed=2)

    if model.use_memory:
        model.memory.__init_memory__()
    model.set_neighbor_finder(train_ngh); run_split(model, train_data, tr_s)
    model.set_neighbor_finder(full_ngh); run_split(model, val_data, va_s)
    cap = run_split(model, test_data, te_s, capture=True)
    np.savez_compressed(args.out + '.npz', **cap)
    print(f'{args.prefix}: captured {len(cap["pos"])} test edges -> {args.out}.npz')


if __name__ == '__main__':
    main()
