# -*- coding: utf-8 -*-
"""Check whether the residual memory fusion reads pre-batch or post-batch memory.

In TGN with --memory_update_at_end, `compute_temporal_embeddings` writes the
current batch's messages into the memory before returning. The dual-memory
fusion in `compute_edge_probabilities` then calls `self.memory.get_memory(nodes)`,
i.e. it reads memory that already contains the very event being scored.
This script quantifies the effect by scoring the test set three ways:

  post (as implemented)  h + W * S_post      S read after the batch update
  pre  (causal)          h + W * S_pre       S read from the pre-batch snapshot
  none                   h                   no residual path
"""
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.tgn import TGN
from utils.utils import RandEdgeSampler, get_neighbor_finder
from utils.data_processing import get_data, compute_time_statistics
from evaluation.evaluation import eval_edge_prediction

BATCH = 200
NUM_NEIGHBORS = 10
PREFIX = 'wiki-dual12-shortproj-p15e'
DATA = 'wikipedia'


def build(device):
    node_features, edge_features, full_data, train_data, val_data, test_data, nv, nt = get_data(DATA)
    train_ngh = get_neighbor_finder(train_data, False)
    full_ngh = get_neighbor_finder(full_data, False)
    ms, ss, md, sd = compute_time_statistics(full_data.sources, full_data.destinations,
                                             full_data.timestamps)
    model = TGN(neighbor_finder=train_ngh, node_features=node_features,
                edge_features=edge_features, device=device, n_layers=1, n_heads=2, dropout=0.1,
                use_memory=True, memory_update_at_start=False, message_dimension=100,
                memory_dimension=172, embedding_module_type='graph_attention',
                message_function='identity', aggregator_type='last', memory_updater_type='gru',
                n_neighbors=NUM_NEIGHBORS, mean_time_shift_src=ms, std_time_shift_src=ss,
                mean_time_shift_dst=md, std_time_shift_dst=sd,
                dual_memory=True, no_gap_gate=True, fusion_uses_short=True)
    model.load_state_dict(torch.load(os.path.join('saved_models', f'{PREFIX}-{DATA}.pth'),
                                     map_location=device, weights_only=False))
    return model.to(device).eval(), train_data, val_data, test_data, full_data, full_ngh, train_ngh


def pass_split(model, data, sampler, mode):
    n = len(data.sources)
    nb = -(-n // BATCH)
    ps, ns = [], []
    with torch.no_grad():
        for k in range(nb):
            a, b = k * BATCH, min(n, (k + 1) * BATCH)
            s, d = data.sources[a:b], data.destinations[a:b]
            t, ei = data.timestamps[a:b], data.edge_idxs[a:b]
            _, neg = sampler.sample(len(s))
            p, q = score(model, s, d, neg, t, ei, mode)
            ps.append(p.cpu().numpy()); ns.append(q.cpu().numpy())
    ps = np.concatenate(ps); ns = np.concatenate(ns)
    y = np.concatenate([np.ones(len(ps)), np.zeros(len(ps))])
    return roc_auc_score(y, np.concatenate([ps, ns]))


def score(model, s, d, n, t, eidx, mode):
    n_samples = len(s)
    nodes = np.concatenate([s, d, n])
    timestamps = np.concatenate([t, t, t])
    memory = model.memory.get_memory(list(range(model.n_nodes)))
    last_update = model.memory.last_update
    et = torch.LongTensor(t).to(model.device)
    td = torch.cat([
        (et - last_update[s].long() - model.mean_time_shift_src) / model.std_time_shift_src,
        (et - last_update[d].long() - model.mean_time_shift_dst) / model.std_time_shift_dst,
        (et - last_update[n].long() - model.mean_time_shift_dst) / model.std_time_shift_dst])
    emb = model.embedding_module.compute_embedding(
        memory=memory, source_nodes=nodes, timestamps=timestamps, n_layers=model.n_layers,
        n_neighbors=NUM_NEIGHBORS, time_diffs=td)
    src_e, dst_e, neg_e = emb[:n_samples], emb[n_samples:2 * n_samples], emb[2 * n_samples:]

    us, sm = model.get_raw_messages(s, src_e, d, dst_e, t, eidx)
    ud, dm = model.get_raw_messages(d, dst_e, s, src_e, t, eidx)
    model.update_memory(us, sm)
    model.update_memory(ud, dm)

    h = torch.cat([src_e, dst_e, neg_e], dim=0)
    if mode == 'none':
        combined = h
    else:
        fused = memory[nodes] if mode == 'pre' else model.memory.get_memory(nodes)
        combined = h + model.long_term_proj(fused)
    sc = model.affinity_score(
        torch.cat([combined[:n_samples], combined[:n_samples]], dim=0),
        torch.cat([combined[n_samples:2 * n_samples], combined[2 * n_samples:]])).squeeze(0)
    return sc[:n_samples].sigmoid(), sc[n_samples:].sigmoid()


def main():
    torch.manual_seed(0); np.random.seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model, train_data, val_data, test_data, full_data, full_ngh, train_ngh = build(device)
    tr_s = RandEdgeSampler(train_data.sources, train_data.destinations)
    va_s = RandEdgeSampler(full_data.sources, full_data.destinations, seed=0)
    te_s = RandEdgeSampler(full_data.sources, full_data.destinations, seed=2)

    model.memory.__init_memory__()
    model.set_neighbor_finder(train_ngh); pass_split(model, train_data, tr_s, 'none')
    model.set_neighbor_finder(full_ngh); pass_split(model, val_data, va_s, 'none')

    base = model.memory.backup_memory()
    res = {}
    for mode in ('post', 'pre', 'none'):
        model.memory.restore_memory(base)
        res[mode] = pass_split(model, test_data, te_s, mode)
        print(f'{mode:6s} test AUC = {res[mode]:.4f}', flush=True)
    print('post-pre gap = %.4f' % (res['post'] - res['pre']))
    print('pre-none gap = %.4f' % (res['pre'] - res['none']))


if __name__ == '__main__':
    main()
