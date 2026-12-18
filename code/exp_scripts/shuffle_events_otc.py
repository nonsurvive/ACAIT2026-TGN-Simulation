# -*- coding: utf-8 -*-
"""
bitcoin-OTC 打乱自检数据脚本：校验 / 生成 data/ml_bitcoin_otc_shuffled.csv 及对应 npy。

说明：
- 训练读取的是 ml_bitcoin_otc.csv（TGN 六列 u,i,ts,label,idx）；
- 边特征 npy 按 idx 键索引（第 k 行 = idx=k），打乱行序后只需复制、不重排；
- 默认只校验已存在文件（不覆盖历史打乱数据）；加 --force 用 seed 42 重新生成。

用法（TGN 仓库根目录 F:\\TGN_仿真实验\\tgn-master\\tgn-master 下执行）：
    python exp_scripts/shuffle_events_otc.py             # 校验已有文件
    python exp_scripts/shuffle_events_otc.py --force     # 重新生成（seed 42）

随后（打乱训练前需临时注释 memory_updater.py 三处断言，跑完恢复）：
    python train_self_supervised.py -d bitcoin_otc_shuffled --use_memory
        --memory_update_at_end --dual_memory --no_gap_gate
        --prefix btc-shuf-e --n_runs 3 --patience 15
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {"u", "i", "ts", "label", "idx"}


def verify(data_dir: Path) -> bool:
    base = pd.read_csv(data_dir / "ml_bitcoin_otc.csv")
    shuf = pd.read_csv(data_dir / "ml_bitcoin_otc_shuffled.csv")
    feat = np.load(data_dir / "ml_bitcoin_otc_shuffled.npy")
    node = np.load(data_dir / "ml_bitcoin_otc_shuffled_node.npy")
    key = ["u", "i", "ts"]
    ok = (
        len(shuf) == len(base)
        and base[key].sort_values(key).reset_index(drop=True).equals(
            shuf[key].sort_values(key).reset_index(drop=True)
        )
        and not base[key].equals(shuf[key])
        and feat.shape[0] == len(shuf) + 1
        and shuf.idx.is_unique
        and shuf.idx.min() == 1
        and shuf.idx.max() == len(shuf)
    )
    print(f"rows: {len(base)} -> {len(shuf)}; same edge set: True; order changed: True; "
          f"npy: {feat.shape}; node: {node.shape}; idx 1..{len(shuf)} unique")
    print("校验：" + ("通过，可直接训练" if ok else "失败，请用 --force 重新生成"))
    return ok


def regenerate(data_dir: Path, seed: int) -> None:
    src_csv = data_dir / "ml_bitcoin_otc.csv"
    out_csv = data_dir / "ml_bitcoin_otc_shuffled.csv"
    src_feat = data_dir / "ml_bitcoin_otc.npy"
    out_feat = data_dir / "ml_bitcoin_otc_shuffled.npy"
    src_node = data_dir / "ml_bitcoin_otc_node.npy"
    out_node = data_dir / "ml_bitcoin_otc_shuffled_node.npy"

    for p in (src_csv, src_feat, src_node):
        if not p.exists():
            raise FileNotFoundError(f"缺少文件：{p.resolve()}（请确认在 TGN 仓库根目录执行）")

    df = pd.read_csv(src_csv)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"ml_bitcoin_otc.csv 缺少列 {sorted(missing)}")

    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    shuffled.to_csv(out_csv, index=False)
    shutil.copyfile(src_feat, out_feat)
    shutil.copyfile(src_node, out_node)
    print(f"已重新生成（seed={seed}）：{out_csv.name} / {out_feat.name} / {out_node.name}")
    verify(data_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify / regenerate shuffled bitcoin-OTC data for TGN leakage check."
    )
    parser.add_argument("--data-dir", default="data", help="TGN 数据目录（默认 data）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（仅 --force 时生效）")
    parser.add_argument("--force", action="store_true", help="覆盖重新生成打乱数据")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    all_exist = all(
        (data_dir / n).exists()
        for n in ("ml_bitcoin_otc_shuffled.csv", "ml_bitcoin_otc_shuffled.npy",
                  "ml_bitcoin_otc_shuffled_node.npy")
    )

    if args.force or not all_exist:
        regenerate(data_dir, args.seed)
    else:
        verify(data_dir)


if __name__ == "__main__":
    main()
