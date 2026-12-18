# -*- coding: utf-8 -*-
"""
Figure 1 模型框架图（matplotlib 骨架）。

布局：事件流 → 双通道记忆（短期 S / 长期 L）+ 时序消息传递 → 残差融合 → 链路预测头。
输出矢量 PDF（IEEE 用）+ PNG 预览。文字为英文，配色可再调。

用法（venv，需 matplotlib）：
    python plot_framework.py --out figures/framework.png
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def box(ax, x, y, w, h, text, fc="#eaf3fb", ec="#1f77b4", fs=10, bold=False):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, text=None, color="#555555"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                        linewidth=1.4, color=color)
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.02, text, ha="center", va="bottom",
                fontsize=8.5, color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/framework.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 输入
    box(ax, 0.01, 0.42, 0.13, 0.16, "Temporal events\n(u, v, t, x)", fc="#fff3e0", ec="#e65100")

    # 双通道记忆
    box(ax, 0.22, 0.62, 0.17, 0.16, "Short-term $S_u$\nGRU per-event update", fc="#e8f5e9", ec="#2e7d32")
    box(ax, 0.22, 0.18, 0.17, 0.16, "Long-term $L_u$\nrunning mean (full history)", fc="#e8f5e9", ec="#2e7d32")
    arrow(ax, 0.305, 0.62, 0.305, 0.34, text="running-mean\nupdate", color="#2e7d32")

    # 消息传递
    box(ax, 0.47, 0.42, 0.17, 0.16, "Temporal message passing\ntime encoding + attention", fc="#f3e5f5", ec="#6a1b9a")

    # 残差融合
    box(ax, 0.70, 0.42, 0.15, 0.16, "Residual fusion\n$h_u(t) \\leftarrow h_u(t) + W L_u(t)$",
        fc="#fffde7", ec="#f9a825", fs=9)

    # 预测头
    box(ax, 0.90, 0.42, 0.09, 0.16, "Link predictor\n$p(u,v|t)$", fc="#eceff1", ec="#37474f", fs=9)

    # 连线
    arrow(ax, 0.14, 0.55, 0.22, 0.68)          # 事件流 -> S
    arrow(ax, 0.14, 0.45, 0.22, 0.30)          # 事件流 -> L
    arrow(ax, 0.14, 0.50, 0.47, 0.50)          # 事件流 -> 消息传递
    arrow(ax, 0.39, 0.68, 0.47, 0.56)          # S -> 消息传递
    arrow(ax, 0.39, 0.30, 0.775, 0.44, text="$L_u$")   # L -> 融合
    arrow(ax, 0.64, 0.50, 0.70, 0.50)          # 消息传递 -> 融合
    arrow(ax, 0.85, 0.50, 0.90, 0.50)          # 融合 -> 头

    ax.text(0.5, 0.06, "Objective: $\\mathcal{L}_{link}$ (BCE with time-aware negatives)",
            ha="center", fontsize=10, style="italic", color="#37474f")

    fig.tight_layout()
    out = args.out
    fig.savefig(out, dpi=200)
    fig.savefig(str(out).rsplit(".", 1)[0] + ".pdf", bbox_inches="tight")
    print(f"已保存：{out}（含 PDF 矢量版）")


if __name__ == "__main__":
    main()
