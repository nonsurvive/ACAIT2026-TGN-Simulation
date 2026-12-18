# -*- coding: utf-8 -*-
"""
遗忘曲线叠加图（修复版）：无记忆 / 单记忆 / 双通道画在同一张图上。

修复内容：
1) 自动定位仓库路径（默认 F:\\TGN_仿真实验\\tgn-master\\tgn-master），不再依赖运行时工作目录；
2) 找不到导出文件时明确报错，并打印实际查找的目录与文件名模式；
3) 输出 PNG + CSV（逐桶均值±标准差，可直接进 LaTeX 表格）。

用法（任意目录运行，venv 需 matplotlib）：
    python exp_scripts/plot_forgetting_overlay.py \
        --prefixes wiki-nomem-p15e,wiki-mem-p15e,wiki-dual12-nogate-p15e \
        --labels no-mem,TGN,DMR-TGN \
        --n-runs 5 \
        --out forgetting_curve_overlay.png
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(r"F:\TGN_仿真实验\tgn-master\tgn-master")
BUCKET_EDGES = [0, 3600, 6 * 3600, 24 * 3600, 3 * 24 * 3600, 7 * 24 * 3600,
                14 * 24 * 3600, np.inf]
BUCKET_LABELS = ["<1h", "1-6h", "6-24h", "1-3d", "3-7d", "7-14d", ">=14d"]


def auc_ap(y, scores):
    """sklearn 兼容：AUC 并列取平均排名；AP 为标准 average precision。"""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(y))
    ranks[order] = np.arange(1, len(y) + 1)
    ss = scores[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = np.mean(np.arange(i + 1, j + 2))
        i = j + 1
    a = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    order2 = np.argsort(-scores, kind="mergesort")
    ys = y[order2]
    tp = 0.0
    ps = 0.0
    for k, yi in enumerate(ys, 1):
        if yi:
            tp += 1
            ps += tp / k
    return a, ps / n_pos


def compute_gaps(ml_path, test_idxs):
    events = pd.read_csv(ml_path).sort_values("ts").reset_index(drop=True)
    last_node, last_pair, gaps = {}, {}, {}
    for row in events.itertuples(index=False):
        u, i, ts, idx = int(row.u), int(row.i), float(row.ts), int(row.idx)
        if idx in test_idxs:
            pair = (min(u, i), max(u, i))
            gaps[idx] = (ts - last_node.get(u, np.nan),
                         ts - last_node.get(i, np.nan),
                         ts - last_pair.get(pair, np.nan))
        pair = (min(u, i), max(u, i))
        if ts > last_node.get(u, -np.inf):
            last_node[u] = ts
        if ts > last_node.get(i, -np.inf):
            last_node[i] = ts
        if ts > last_pair.get(pair, -np.inf):
            last_pair[pair] = ts
    return gaps


def run_buckets(df, gaps):
    df = df.copy()
    g = df["idx"].astype(int).map(lambda x: gaps.get(x, (np.nan, np.nan, np.nan)))
    df["gs"] = [v[0] for v in g]
    df["gp"] = [v[2] for v in g]
    pos = df["pos_score"].to_numpy(float)
    neg = df["neg_score"].to_numpy(float)
    rows = []
    for col in ("gs", "gp"):
        vals = df[col].to_numpy(float)
        valid = ~np.isnan(vals)
        bins = np.digitize(vals[valid], BUCKET_EDGES[1:-1])
        for b in range(len(BUCKET_LABELS)):
            sel = np.where(bins == b)[0]
            if len(sel) < 2:
                rows.append((col, b, len(sel), np.nan, np.nan))
                continue
            s = np.concatenate([pos[valid][sel], neg[valid][sel]])
            y = np.concatenate([np.ones(len(sel)), np.zeros(len(sel))])
            a, p = auc_ap(y, s)
            rows.append((col, b, len(sel), a, p))
    return rows


def compute_summary(exports_dir, data_csv, prefixes, labels, data, n_runs):
    all_runs = {}
    for pref in prefixes:
        runs = []
        for i in range(n_runs):
            p = Path(exports_dir) / f"{pref}-{data}-test-{i}.csv"
            if p.exists():
                runs.append(pd.read_csv(p))
        all_runs[pref] = runs
        print(f"{pref}: 加载 {len(runs)} 个 test 导出文件")
        if not runs:
            raise SystemExit(f"{pref} 无导出文件：{Path(exports_dir)} 下应有 {pref}-{data}-test-*.csv")

    test_idxs = set()
    for runs in all_runs.values():
        for df in runs:
            test_idxs.update(df["idx"].astype(int).tolist())
    gaps = compute_gaps(data_csv, test_idxs)

    summary = []
    for pref, label in zip(prefixes, labels):
        per_run = [run_buckets(df, gaps) for df in all_runs[pref]]
        for col, gap_name in (("gs", "gap_src"), ("gp", "gap_pair")):
            for b in range(len(BUCKET_LABELS)):
                aucs = [r[3] for run_rows in per_run for r in run_rows
                        if r[0] == col and r[1] == b and not np.isnan(r[3])]
                aps = [r[4] for run_rows in per_run for r in run_rows
                       if r[0] == col and r[1] == b and not np.isnan(r[4])]
                n = next((r[2] for run_rows in per_run for r in run_rows
                          if r[0] == col and r[1] == b), 0)
                summary.append({
                    "prefix": pref, "label": label, "gap": gap_name,
                    "bucket": BUCKET_LABELS[b], "n": n,
                    "auc_mean": np.mean(aucs) if aucs else np.nan,
                    "auc_std": np.std(aucs) if len(aucs) > 1 else 0.0,
                    "ap_mean": np.mean(aps) if aps else np.nan,
                    "ap_std": np.std(aps) if len(aps) > 1 else 0.0,
                })
    return pd.DataFrame(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-csv", default=str(REPO_ROOT / "data" / "ml_wikipedia.csv"))
    ap.add_argument("--exports-dir", default=str(REPO_ROOT / "exports"))
    ap.add_argument("--prefixes", required=True, help="逗号分隔")
    ap.add_argument("--labels", required=True, help="逗号分隔，与 prefixes 对应")
    ap.add_argument("--data", default="wikipedia")
    ap.add_argument("--n-runs", type=int, default=5)
    ap.add_argument("--out", default="forgetting_curve_overlay.png")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    exports_dir, data_csv = Path(args.exports_dir), Path(args.data_csv)
    if not exports_dir.exists():
        raise SystemExit(f"exports 目录不存在：{exports_dir}")
    if not data_csv.exists():
        raise SystemExit(f"数据文件不存在：{data_csv}")

    prefixes = args.prefixes.split(",")
    labels = args.labels.split(",")
    assert len(prefixes) == len(labels), "prefixes 与 labels 数量不一致"

    df = compute_summary(exports_dir, data_csv, prefixes, labels, args.data, args.n_runs)
    out_csv = Path(args.out_csv) if args.out_csv else Path(args.out).with_suffix(".csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"CSV 已保存：{out_csv}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = ["#d62728", "#1f77b4", "#2ca02c"]
    for ci, (pref, label) in enumerate(zip(prefixes, labels)):
        sub = df[df.prefix == pref]
        for axi, gap_name in zip(axes, ("gap_src", "gap_pair")):
            g = sub[sub.gap == gap_name]
            xs = np.arange(len(BUCKET_LABELS))
            g = g.set_index("bucket").reindex(BUCKET_LABELS)
            for metric, ls in (("auc", "-"), ("ap", "--")):
                axi.errorbar(xs, g[f"{metric}_mean"], yerr=g[f"{metric}_std"],
                             capsize=3, marker="o", ms=4, ls=ls,
                             color=colors[ci],
                             label=f"{label} ({metric.upper()})")
    for axi, title in zip(axes, ("test set - gap_src", "test set - gap_pair")):
        axi.set_xticks(range(len(BUCKET_LABELS)))
        axi.set_xticklabels(BUCKET_LABELS, rotation=45, ha="right")
        axi.set_title(title)
        axi.grid(alpha=0.3)
        axi.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("AUC / AP")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"图已保存：{args.out}")


if __name__ == "__main__":
    main()
