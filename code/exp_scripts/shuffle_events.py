# -*- coding: utf-8 -*-
"""
打乱自检：将 bitcoin_otc.csv 的行序打乱，输出 shuffled 版本。

TGN 官方训练代码按 CSV 行序分批处理事件；打乱行序后，
记忆更新顺序与真实时间顺序不一致。若模型表现几乎不变，
说明训练循环存在泄漏或没有真正利用时序信息。

用法（在 TGN 根目录执行）：
    python shuffle_events.py \
        --input data/bitcoin_otc.csv \
        --output data/bitcoin_otc_shuffled.csv \
        --seed 42

随后：
    python utils/preprocess_data.py --data bitcoin_otc_shuffled
    python train_self_supervised.py -d bitcoin_otc_shuffled \
        --use_memory --prefix tgn-shuffled --n_runs 3

注意：
- idx 列保持原值（唯一编号），只改变行顺序；
- 时间戳（ts）不做任何修改；
- 若 utils/preprocess_data.py 内部按时间排序，shuffle 会被还原，
  该测试无效，需要先确认 preprocess 不排序。
"""

import argparse

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shuffle event order for TGN temporal-leakage check."
    )
    parser.add_argument("--input", required=True, help="Path to bitcoin_otc.csv")
    parser.add_argument("--output", required=True, help="Path to shuffled csv")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    shuffled = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    shuffled.to_csv(args.output, index=False)

    same_rows = len(shuffled) == len(df)
    same_edges = df[["u", "i", "ts"]].sort_values(
        ["ts", "u", "i"]
    ).reset_index(drop=True).equals(
        shuffled[["u", "i", "ts"]].sort_values(["ts", "u", "i"]).reset_index(drop=True)
    )
    order_changed = not df[["u", "i", "ts"]].equals(shuffled[["u", "i", "ts"]])

    print(f"input rows: {len(df)}; output rows: {len(shuffled)}; rows equal: {same_rows}")
    print(f"same edge set (ignoring order): {same_edges}")
    print(f"row order actually changed: {order_changed}")
    print(f"ts range: {df['ts'].min()} ~ {df['ts'].max()} (unchanged by design)")
    print("next: python utils/preprocess_data.py --data bitcoin_otc_shuffled")


if __name__ == "__main__":
    main()
