# -*- coding: utf-8 -*-
"""
参数敏感性图（修复版）：数值标签移到误差棒上方并加留白，避免与参考线 / 误差棒重叠。
数值由 exports 逐边预测重算（2026-08-03），与实验记录第 24/26 节一致（±0.0001）。
同时输出 CSV（Old / New AUC 的 mean±std）。

用法：python exp_scripts/plot_sensitivity.py --out sensitivity.png
"""

import argparse
from pathlib import Path

import pandas as pd

# (变体, Old AUC mean, Old std, New AUC mean, New std)
VARIANTS = [
    ("Baseline (1L,10N,2H)", 0.9952, 0.0004, 0.9942, 0.0003),
    ("Layers = 2", 0.9945, 0.0015, 0.9935, 0.0012),
    ("Neighbors = 20", 0.9951, 0.0004, 0.9937, 0.0002),
    ("Heads = 4", 0.9949, 0.0004, 0.9937, 0.0006),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sensitivity.png")
    ap.add_argument("--out-csv", default="sensitivity.csv")
    args = ap.parse_args()

    rows = [{"variant": v[0], "old_auc_mean": v[1], "old_auc_std": v[2],
             "new_auc_mean": v[3], "new_auc_std": v[4]} for v in VARIANTS]
    pd.DataFrame(rows).to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"CSV 已保存：{args.out_csv}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [v[0] for v in VARIANTS]
    means = [v[1] for v in VARIANTS]
    stds = [v[2] for v in VARIANTS]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(range(len(VARIANTS)), means, yerr=stds, capsize=5,
                  color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"], alpha=0.85)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.00035, f"{m:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(VARIANTS)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Old AUC")
    ax.set_ylim(0.9915, 0.9975)
    ax.axhline(0.9952, color="0.75", ls="--", lw=0.8, zorder=0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Parameter sensitivity of DMR-TGN on Wikipedia")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"图已保存：{args.out}")


if __name__ == "__main__":
    main()
