# -*- coding: utf-8 -*-
"""
将 SNAP bitcoin-OTC 原始 CSV 转换为 TGN 官方仓库要求的格式。

SNAP 原始格式（四列，无表头）：
    SOURCE,TARGET,WEIGHT,TIMESTAMP

TGN 仓库 preprocess_data.py 要求的格式（五列，带表头）：
    u,i,ts,label,idx

用法（先把 soc-sign-bitcoinotc.csv 解压到 data/ 下）：
    python convert_bitcoin_otc.py \
        --input data/soc-sign-bitcoinotc.csv \
        --output data/bitcoin_otc.csv

然后：
    python utils/preprocess_data.py --data bitcoin_otc
    python train_self_supervised.py -d bitcoin_otc --use_memory \
        --prefix tgn-btc --n_runs 1

注意：
- label 全部填 1：训练时的负样本由 TGN 的随机负采样器生成；
- idx 为全边唯一编号（TGN 用于时间前缀切分）；
- 相同 (SOURCE, TARGET, TIMESTAMP) 的重复行会被去重，其余重复交互
  （同一对用户不同时间多次评分）保留为独立事件；
- WEIGHT（评分 -10~+10）暂不使用，二元链路预测只看是否存在交互；
- bitcoin-OTC 不是二分图，预处理时不要加 --bipartite。
"""

import argparse

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SNAP bitcoin-OTC to TGN format.")
    parser.add_argument("--input", required=True, help="Path to soc-sign-bitcoinotc.csv")
    parser.add_argument("--output", required=True, help="Path to output bitcoin_otc.csv")
    args = parser.parse_args()

    raw = pd.read_csv(
        args.input,
        header=None,
        names=["SOURCE", "TARGET", "WEIGHT", "TIMESTAMP"],
    )
    raw = raw.dropna().drop_duplicates(
        subset=["SOURCE", "TARGET", "TIMESTAMP"]
    )
    raw = raw.sort_values("TIMESTAMP").reset_index(drop=True)

    out = pd.DataFrame(
        {
            "u": raw["SOURCE"],
            "i": raw["TARGET"],
            "ts": raw["TIMESTAMP"],
            "label": 1,
            "idx": raw.index,
        }
    )
    out.to_csv(args.output, index=False)

    print(f"edges: {len(out)}")
    print(f"unique users: {out['u'].nunique() + out['i'].nunique()}")
    print(f"time range: {out['ts'].min()} ~ {out['ts'].max()} (unix seconds)")
    print(f"saved to: {args.output}")


if __name__ == "__main__":
    main()
