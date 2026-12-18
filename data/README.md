# 数据准备

本仓库**不包含**数据集（原始和预处理后的文件都很大，且均公开可得）。按下面的步骤准备到 `code/data/`。

需要的文件（TGN 官方预处理格式）：

```
code/data/
├── wikipedia.csv            # 原始（JODIE/SNAP）
├── reddit.csv
├── soc-sign-bitcoinotc.csv  # 原始（SNAP，解压后）
├── bitcoin_otc.csv          # 由 convert_bitcoin_otc.py 生成的中间文件
├── ml_wikipedia.csv / .npy / _node.npy
├── ml_reddit.csv    / .npy / _node.npy
└── ml_bitcoin_otc.csv / .npy / _node.npy
```

## 1. Wikipedia、Reddit

来自 JODIE 的公开数据：<http://snap.stanford.edu/jodie/>（`wikipedia.csv`、`reddit.csv`，也可从同一页的 Google Drive 镜像获取）。

```bash
mkdir -p code/data
# 把 wikipedia.csv、reddit.csv 解压/拷贝到 code/data/ 后，在 code/ 目录下运行：
python utils/preprocess_data.py --data wikipedia --bipartite
python utils/preprocess_data.py --data reddit   --bipartite
```

预处理会把 `.csv` 转成 TGN 使用的 `ml_{name}.csv` + 稠密特征 `.npy`。Wikipedia 与 Reddit 是二分图，**要加 `--bipartite`**。

## 2. bitcoin-OTC

来自 SNAP 的带符号信任网络：<http://snap.stanford.edu/data/soc-sign-bitcoinotc.html>（下载 `soc-sign-bitcoinotc.csv.gz` 并解压为 `soc-sign-bitcoinotc.csv`）。

SNAP 原始格式是四列无表头 `SOURCE,TARGET,WEIGHT,TIMESTAMP`，需要先转成 TGN 要求的 `u,i,ts,label,idx` 五列带表头：

```bash
python exp_scripts/convert_bitcoin_otc.py \
    --input  data/soc-sign-bitcoinotc.csv \
    --output data/bitcoin_otc.csv

# bitcoin-OTC 不是二分图，不要加 --bipartite
python utils/preprocess_data.py --data bitcoin_otc
```

`convert_bitcoin_otc.py` 的几点约定（详见脚本头部注释）：`label` 全填 1（负样本由 TGN 的随机负采样器生成）；`idx` 为全边唯一编号；相同 `(SOURCE, TARGET, TIMESTAMP)` 的重复行会被去重；`WEIGHT` 暂不使用（只看是否存在交互）。

## 3. 对照用的打乱顺序数据集（可选，打乱自检用）

`exp_scripts/shuffle_events_wiki.py`、`shuffle_events_otc.py` 会写出一份时间戳不变、事件顺序被打乱的 `*_shuffled` 数据（训练命令里用 `-d wikipedia_shuffled` / `-d bitcoin_otc_shuffled`）。不打乱自检的话可以跳过。

## 数据规模

| 数据集 | 节点 | 边 | 特征 | 时间跨度 |
| --- | --- | --- | --- | --- |
| Wikipedia | 9,227 | 157,474 | 172 维 LIWC | 30 天 |
| Reddit | 10,984 | 672,447 | 172 维 LIWC | 30 天 |
| bitcoin-OTC | 5,881 | 35,592 | —（零向量） | 2010–2016 |

通用的切分与训练协议见根目录 [`README.md`](../README.md)：按时间 70/15/15 切分，10% 的测试期节点留作归纳评估；batch 200、lr 1e-4、最多 50 epoch、patience 15、1 层注意力、10 邻居、2 头、memory dim 172；记忆在 batch 末更新（`--memory_update_at_end`）。
