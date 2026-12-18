# -*- coding: utf-8 -*-
"""Mechanism diagnostics for RMF-TGN.

Loads a trained checkpoint, replays train/val/test memory, and captures for every
test edge:
  * source gap (time since the source node's previous interaction)
  * model scores under three read-out modes:
      full        - the model as trained
      no_residual - the residual memory path zeroed at inference
      memory_only - score computed from the memory state alone
  * the norms of the message-passing output h and of the residual term
  * the pre-update memory state S and the message-passing output h of the
    source / destination, so that frozen linear probes can be fitted later and
    compared with the model's own predictions per gap bucket.

Outputs an .npz capture file plus a small JSON summary.

Usage:
  python exp_scripts/diagnose_mechanism.py --prefix wiki-mem-p15e --data wikipedia \
      --flags "" --out diag/wiki-mem
  python exp_scripts/diagnose_mechanism.py --prefix wiki-dual12-shortproj-p15e \
      --data wikipedia --flags "--dual_memory --no_gap_gate --fusion_uses_short" \
      --out diag/wiki-rmf
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.tgn import TGN
from utils.utils import RandEdgeSampler, get_neighbor_finder
from utils.data_processing import get_data, compute_time_statistics

BATCH = 200
NUM_NEIGHBORS = 10


def build_model(prefix, data, device, flags):
    node_features, edge_features, full_data, train_data, val_data, test_data, \
        new_node_val_data, new_node_test_data = get_data(data)
    train_ngh = get_neighbor_finder(train_data, False)
    full_ngh = get_neighbor_finder(full_data, False)
    mean_s, std_s, mean_d, std_d = compute_time_statistics(
        full_data.sources, full_data.destinations, full_data.timestamps)

    kw = dict(dual_memory=False, ema_gate=False, no_gap_gate=False, fusion_uses_short=False)
    for f in flags.split():
        kw[f.lstrip('-')] = True

    use_memory = '--use_memory' in (' ' + flags) or kw.get('dual_memory', False)
    if use_memory:
        kw['dual_memory'] = kw.get('dual_memory', False)
    model = TGN(neighbor_finder=train_ngh, node_features=node_features,
                edge_features=edge_features, device=device, n_layers=1, n_heads=2,
                dropout=0.1, use_memory=use_memory, memory_update_at_start=False,
                message_dimension=100, memory_dimension=172,
                embedding_module_type='graph_attention', message_function='identity',
                aggregator_type='last', memory_updater_type='gru', n_neighbors=NUM_NEIGHBORS,
                mean_time_shift_src=mean_s, std_time_shift_src=std_s,
                mean_time_shift_dst=mean_d, std_time_shift_dst=std_d, **kw)
    ckpt = os.path.join('saved_models', f'{prefix}-{data}.pth')
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model = model.to(device).eval()
    return model, train_data, val_data, test_data, full_data, full_ngh, train_ngh


def score_batch(model, s, d, n, t, eidx, mode):
    """Replicates TGN.compute_edge_probabilities while capturing intermediates."""
    n_samples = len(s)
    nodes = np.concatenate([s, d, n])
    timestamps = np.concatenate([t, t, t])
    memory = None
    time_diffs = None
    if model.use_memory:
        memory = model.memory.get_memory(list(range(model.n_nodes)))
        last_update = model.memory.last_update
        et = torch.LongTensor(t).to(model.device)
        sdiff = (et - last_update[s].long() - model.mean_time_shift_src) / model.std_time_shift_src
        ddiff = (et - last_update[d].long() - model.mean_time_shift_dst) / model.std_time_shift_dst
        ndiff = (et - last_update[n].long() - model.mean_time_shift_dst) / model.std_time_shift_dst
        time_diffs = torch.cat([sdiff, ddiff, ndiff], dim=0)

    emb = model.embedding_module.compute_embedding(
        memory=memory, source_nodes=nodes, timestamps=timestamps,
        n_layers=model.n_layers, n_neighbors=NUM_NEIGHBORS, time_diffs=time_diffs)
    src_e, dst_e, neg_e = emb[:n_samples], emb[n_samples:2 * n_samples], emb[2 * n_samples:]

    s_state = memory[s] if memory is not None else None

    if model.use_memory:
        us, sm = model.get_raw_messages(s, src_e, d, dst_e, t, eidx)
        ud, dm = model.get_raw_messages(d, dst_e, s, src_e, t, eidx)
        model.update_memory(us, sm)
        model.update_memory(ud, dm)

    h = torch.cat([src_e, dst_e, neg_e], dim=0)
    res = torch.zeros_like(h)
    if model.dual_memory:
        w = torch.ones((len(nodes), 1), device=model.device)
        if not model.no_gap_gate:
            node_times = torch.cat([torch.LongTensor(t)] * 3).to(model.device)
            dt = (node_times - model.memory.last_update[nodes].long()).float()
            dt = (dt - model.mean_time_shift_dst) / model.std_time_shift_dst
            w = torch.sigmoid(model.gap_gamma * (dt - model.gap_tau)).unsqueeze(-1)
        fused = model.memory.get_memory(nodes) if model.fusion_uses_short \
            else model.memory.get_long_memory(nodes)
        res = w * model.long_term_proj(fused)

    if mode == 'no_residual':
        combined = h
    else:
        combined = h + res

    if mode == 'memory_only' and model.dual_memory:
        fused = model.memory.get_memory(nodes) if model.fusion_uses_short \
            else model.memory.get_long_memory(nodes)
        combined = fused

    score = model.affinity_score(
        torch.cat([combined[:n_samples], combined[:n_samples]], dim=0),
        torch.cat([combined[n_samples:2 * n_samples], combined[2 * n_samples:]])).squeeze(0)
    pos = score[:n_samples].sigmoid()
    neg = score[n_samples:].sigmoid()
    return pos, neg, h, res, s_state


def replay(model, data, sampler, capture=None):
    """Run the given split, optionally capturing diagnostics for its edges."""
    n = len(data.sources)
    nb = math.ceil(n / BATCH)
    out = {k: [] for k in ('idx', 'ts', 'src', 'dst', 'neg', 'pos', 'neg_s',
                           'h', 'res', 'S_src', 'S_dst', 'S_neg')}
    with torch.no_grad():
        model.embedding_module.neighbor_finder = model.neighbor_finder
        for k in range(nb):
            a, b = k * BATCH, min(n, (k + 1) * BATCH)
            s, d = data.sources[a:b], data.destinations[a:b]
            t, eidx = data.timestamps[a:b], data.edge_idxs[a:b]
            _, ns = sampler.sample(len(s))
            pos, neg, h, res, S = score_batch(model, s, d, ns, t, eidx, 'full')
            if capture:
                out['idx'].append(eidx); out['ts'].append(t)
                out['src'].append(s); out['dst'].append(d); out['neg'].append(ns)
                out['pos'].append(pos.cpu().numpy()); out['neg_s'].append(neg.cpu().numpy())
                out['h'].append(h.cpu().numpy()); out['res'].append(res.cpu().numpy())
                out['S_src'].append(S[s].cpu().numpy())
                out['S_dst'].append(S[d].cpu().numpy())
                out['S_neg'].append(S[ns].cpu().numpy())
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--flags', default='--use_memory')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0); np.random.seed(0)

    model, train_data, val_data, test_data, full_data, full_ngh, train_ngh = build_model(
        args.prefix, args.data, device, args.flags)

    test_sampler = RandEdgeSampler(full_data.sources, full_data.destinations, seed=2)
    val_sampler = RandEdgeSampler(full_data.sources, full_data.destinations, seed=0)
    train_sampler = RandEdgeSampler(train_data.sources, train_data.destinations)

    if model.use_memory:
        model.memory.__init_memory__()
    model.set_neighbor_finder(train_ngh)
    replay(model, train_data, train_sampler)          # warm memory
    model.set_neighbor_finder(full_ngh)
    replay(model, val_data, val_sampler)              # as in training

    cap = replay(model, test_data, test_sampler, capture=True)
    full_auc = roc_auc_score(
        np.concatenate([np.ones(len(cap['pos'])), np.zeros(len(cap['pos']))]),
        np.concatenate([cap['pos'], cap['neg_s']]))

    # ---- inference-time ablation of the residual path ----
    ab = {}
    if model.dual_memory:
        model.set_neighbor_finder(full_ngh)
        model.memory.__init_memory__()
        model.set_neighbor_finder(train_ngh); replay(model, train_data, train_sampler)
        model.set_neighbor_finder(full_ngh); replay(model, val_data, val_sampler)
        n = len(test_data.sources); nb = math.ceil(n / BATCH)
        for mode in ('no_residual', 'memory_only'):
            ps, ns_ = [], []
            with torch.no_grad():
                for k in range(nb):
                    a, b = k * BATCH, min(n, (k + 1) * BATCH)
                    s, d = test_data.sources[a:b], test_data.destinations[a:b]
                    t, eidx = test_data.timestamps[a:b], test_data.edge_idxs[a:b]
                    _, neg = test_sampler.sample(len(s))
                    p, q, _, _, _ = score_batch(model, s, d, neg, t, eidx, mode)
                    ps.append(p.cpu().numpy()); ns_.append(q.cpu().numpy())
            ps = np.concatenate(ps); ns_ = np.concatenate(ns_)
            ab[mode] = float(roc_auc_score(
                np.concatenate([np.ones(len(ps)), np.zeros(len(ps))]),
                np.concatenate([ps, ns_])))

    summary = {'prefix': args.prefix, 'data': args.data, 'flags': args.flags,
               'test_auc_full': float(full_auc), 'ablation': ab,
               'h_norm_mean': float(np.linalg.norm(cap['h'], axis=1).mean()),
               'res_norm_mean': float(np.linalg.norm(cap['res'], axis=1).mean()),
               'n_edges': int(len(cap['pos']))}
    np.savez_compressed(args.out + '.npz', **cap)
    with open(args.out + '.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
