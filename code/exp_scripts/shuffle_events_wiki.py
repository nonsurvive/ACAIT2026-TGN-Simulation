# -*- coding: utf-8 -*-
"""
Wikipedia 打乱自检：把 data/ml_wikipedia.csv 的行序打乱（时间戳不变），
并复制对应的 npy 文件，供 `-d wikipedia_shuffled` 直接加载。

为什么不需要重排 npy：
    ml_wikipedia.csv 是 preprocess 后的 TGN 六列格式（u,i,ts,label,idx）；
    ml_wikipedia.npy 是边特征矩阵，第 k 行对应 idx=k（首行为空填充），
    训练/评估时按 edge_features[edge_idxs] 索引，与 CSV 行位置无关，
    因此只需复制、内容不变。ml_wikipedia_node.npy 按节点 id 索引，同样直接复制。

用法（在 TGN 仓库根目录 F:\\TGN_仿真实验\\tgn-master\\tgn-master 下执行）：
    python exp_scripts/shuffle_events_wiki.py --seed 42

生成：
    data/ml_wikipedia_shuffled.csv
    data/ml_wikipedia_shuffled.npy
    data/ml_wikipedia_shuffled_node.npy

随后（注意：无需 preprocess）：
    python train_self_supervised.py -d wikipedia_shuffled --use_memory
        --memory_update_at_end --dual_memory --no_gap_gate
        --prefix wiki-shuf-r3 --n_runs 3 --patience 15

⚠️ 重要：
    打乱后事件顺序不再满足时间单调性，modules/memory_updater.py 中的
    “Trying to update memory to time in the past” 断言会在训练/评估时触发。
    运行打乱训练前，请临时注释以下三处断言（跑完对照后恢复）：
      第 22 行（SequenceMemoryUpdater.update_memory）
      第 36 行（SequenceMemoryUpdater.get_updated_memory）
      第 89 行（DualMemoryUpdater.update_memory，--dual_memory 走这一处）
    对照（有序）训练不需要注释。
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shuffle Wikipedia event order for TGN temporal-leakage check."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="TGN 数据目录（相对仓库根目录，默认 data）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    src_csv = data_dir / "ml_wikipedia.csv"
    out_csv = data_dir / "ml_wikipedia_shuffled.csv"
    src_feat = data_dir / "ml_wikipedia.npy"
    out_feat = data_dir / "ml_wikipedia_shuffled.npy"
    src_node = data_dir / "ml_wikipedia_node.npy"
    out_node = data_dir / "ml_wikipedia_shuffled_node.npy"

    for p in (src_csv, src_feat, src_node):
        if not p.exists():
            raise FileNotFoundError(f"缺少文件：{p.resolve()}（请确认在 TGN 仓库根目录执行）")

    df = pd.read_csv(src_csv)
    required = {"u", "i", "ts", "label", "idx"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ml_wikipedia.csv 缺少列 {sorted(missing)}，格式应为 TGN 六列")
    if not df.idx.is_unique or df.idx.min() != 1 or df.idx.max() != len(df):
        raise ValueError("idx 列必须为 1..N 且唯一（请用官方 preprocess_data.py 重新生成）")

    # 只打乱行序：idx、时间戳、标签、特征列整体一起移动，任何一列都不改值
    shuffled = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    shuffled.to_csv(out_csv, index=False)

    # 边特征按 idx 键索引、节点特征按节点 id 索引，内容不变，直接复制
    shutil.copyfile(src_feat, out_feat)
    shutil.copyfile(src_node, out_node)

    # 校验
    feats = np.load(out_feat)
    same_rows = len(shuffled) == len(df)
    key = ["u", "i", "ts"]
    same_edges = df[key].sort_values(key).reset_index(drop=True).equals(
        shuffled[key].sort_values(key).reset_index(drop=True)
    )
    order_changed = not df[key].equals(shuffled[key])

    print(f"input rows: {len(df)}; output rows: {len(shuffled)}; rows equal: {same_rows}")
    print(f"same edge set (ignoring order): {same_edges}")
    print(f"row order actually changed: {order_changed}")
    print(f"npy shape: {feats.shape} (应为 {len(df) + 1} 行 x 172 列)")
    print(f"ts range: {df['ts'].min()} ~ {df['ts'].max()} (unchanged by design)")
    print()
    print("next 1/3: python train_self_supervised.py -d wikipedia_shuffled --use_memory "
          "--memory_update_at_end --dual_memory --no_gap_gate --prefix wiki-shuf-r3 "
          "--n_runs 3 --patience 15")
    print("next 2/3: python train_self_supervised.py -d wikipedia --use_memory "
          "--memory_update_at_end --dual_memory --no_gap_gate --prefix wiki-ordered-r3 "
          "--n_runs 3 --patience 15")
    print("next 3/3: 跑完后恢复 modules/memory_updater.py 中被注释的 3 处断言")


if __name__ == "__main__":
    main()
