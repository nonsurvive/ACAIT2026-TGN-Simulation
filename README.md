# ACAIT2026-TGN仿真

> 仓库地址：<https://github.com/nonsurvive/ACAIT2026-TGN-Simulation>（GitHub 仓库名只接受 ASCII 字符，中文项目名「ACAIT2026-TGN仿真」存为仓库简介与本文标题）

基于 [twitter-research/tgn](https://github.com/twitter-research/tgn) 改造的时序图网络（TGN）实验代码：双通道记忆（短期 GRU 记忆 `S` + 全历史运行均值 `L`）、残差记忆融合，以及遗忘曲线、读取审计、负采样复评等分析脚本。

## 目录结构

```
.
├── code/                        可运行的 TGN 实验代码
│   ├── train_self_supervised.py   训练 / 评估入口（链接预测，自监督）
│   ├── train_supervised.py
│   ├── model/                   TGN、时间编码、时序注意力
│   ├── modules/                 记忆、记忆更新器、消息聚合、嵌入模块
│   ├── utils/                   数据加载与预处理
│   ├── evaluation/              逐边导出（exports/*.csv）与指标
│   ├── exp_scripts/             分析脚本（见下表）
│   └── README.md                上游 TGN 的原始 README
├── data/README.md               数据集获取与预处理
├── requirements.txt
├── LICENSE                      Apache License 2.0（继承上游 tgn）
└── README.md
```

## 环境安装

- Python 3.10
- PyTorch 2.6.0（CUDA 12.4）、numpy 2.2.6、pandas 2.3.3、scikit-learn 1.7.2、matplotlib 3.10.9

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate

pip install -r requirements.txt
```

全部实验在 NVIDIA GeForce RTX 3060 Laptop GPU（6 GB）上完成。

## 数据准备

三个数据集都公开可得（Wikipedia、Reddit 来自 JODIE/SNAP；bitcoin-OTC 来自 SNAP）。
获取与预处理步骤见 [`data/README.md`](data/README.md)：预处理后的文件放到 `code/data/`，命名形如 `ml_wikipedia.csv` / `ml_wikipedia.npy`（TGN 官方格式）。

| 数据集 | 节点 | 边 | 特征 | 时间跨度 |
| --- | --- | --- | --- | --- |
| Wikipedia | 9,227 | 157,474 | 172 维 LIWC | 30 天 |
| Reddit | 10,984 | 672,447 | 172 维 LIWC | 30 天 |
| bitcoin-OTC | 5,881 | 35,592 | —（零向量） | 2010–2016 |

## 运行

命令都在 `code/` 目录下运行。公共参数：`--n_epoch 50 --patience 15 --n_layer 1 --n_degree 10`。

```bash
# 单记忆 TGN 基线
python train_self_supervised.py -d wikipedia --prefix wiki-mem-p15e \
    --use_memory --memory_update_at_end \
    --n_runs 5 --n_epoch 50 --patience 15 --n_layer 1 --n_degree 10

# 无记忆对照
python train_self_supervised.py -d wikipedia --prefix wiki-nomem-p15e \
    --n_runs 5 --n_epoch 50 --patience 15 --n_layer 1 --n_degree 10

# 双通道记忆 + 残差融合（融合短时态 S）
python train_self_supervised.py -d wikipedia --prefix wiki-dual12-shortproj-p15e \
    --use_memory --memory_update_at_end --dual_memory --no_gap_gate --fusion_uses_short \
    --n_runs 5 --n_epoch 50 --patience 15 --n_layer 1 --n_degree 10
```

- **Reddit**：`-d reddit`，prefix 分别为 `reddit-nomem-p15` / `reddit-mem-p15` / `reddit-dual-shortproj-p15`，`--n_runs 3`。
- **bitcoin-OTC**：`-d bitcoin_otc`，prefix `btc-base-r5`（TGN，5 runs）与 `btc-dual-shortproj-e`（RMF-TGN，3 runs）。

训练时会在 `code/exports/` 下写逐边预测 `<prefix>-<data>-test-<run>.csv`（以及 `-nntest-` 归纳结果）。指标由这些文件统一重算：

```bash
python exp_scripts/recompute_metrics.py --exports exports --out metrics_all.csv
```

### 其它实验（prefix 与开关）

| 实验 | prefix | 关键开关 |
| --- | --- | --- |
| 单记忆 TGN | wiki-mem-p15e | `--use_memory --memory_update_at_end` |
| 无记忆对照 | wiki-nomem-p15e | 不加 `--use_memory` |
| 双通道 v1：随机固定门 | wiki-dual-p15e | `--dual_memory` |
| EMA 门控 | wiki-dual-ema-p15e | `--dual_memory --ema_gate` |
| EMA 门控 + 拼接 | wiki-dual11-p15e | `--dual_memory --ema_gate` |
| 全历史均值 L + 间隔门控 | wiki-dual12-p15e | `--dual_memory` |
| 去掉门控的均值通道 | wiki-dual12-nogate-p15e | `--dual_memory --no_gap_gate` |
| 默认模型（融合短时态 S） | wiki-dual12-shortproj-p15e | `--dual_memory --no_gap_gate --fusion_uses_short` |
| 2 层 | wiki-dual12-nogate-l2 | 上 + `--n_layer 2` |
| 20 邻居 | wiki-deg20 | `--n_degree 20` |
| 4 头 | wiki-head4 | `--n_head 4` |
| 打乱事件顺序（有序 / 打乱） | wiki-ordered-r3 / wiki-shuf-r3 | `-d wikipedia` / `-d wikipedia_shuffled` |

## 命令行开关

`train_self_supervised.py` 相对上游 tgn 新增的开关：

| 开关 | 含义 |
| --- | --- |
| `--dual_memory` | 启用双通道记忆：短期 GRU 记忆 `S` + 全历史运行均值 `L` |
| `--ema_gate` | 诊断用：用固定 EMA 门代替可学习门 |
| `--fusion_uses_short` | 残差融合的是 `S` 而不是 `L` |
| `--no_gap_gate` | 关闭间隔门控（恒为 1） |
| `--causal_fusion` | 融合支路从 batch 更新前的快照读取记忆（因果读取） |
| `--identity_proj` | 消融：不用可学习投影，直接 `ĥ + m` |
| `--monotonic_clock` | 把 last-update 时钟钳制为单调不减（非二分图上避免时钟回退） |

## 实验脚本（exp_scripts）

| 脚本 | 用途 |
| --- | --- |
| `recompute_metrics.py` | 从 `exports/*.csv` 重算每个 prefix 的 AUC/AP（转导 + 归纳） |
| `forgetting_curve_analysis.py` | 按交互间隔分桶算 AUC/AP，画遗忘曲线 |
| `plot_forgetting_overlay.py` / `plot_forgetting_v2.py` | 多模型遗忘曲线叠加 / 单图 |
| `plot_sensitivity.py` / `plot_framework.py` | 参数敏感性图 / 框架图 |
| `shuffle_events_wiki.py` / `shuffle_events_otc.py` | 打乱事件顺序（时间戳不变）的因果性检验 |
| `convert_bitcoin_otc.py` | SNAP bitcoin-OTC → TGN 格式 |
| `leak_statistics.py` | 读取审计：「该节点是否在本批被写过」这一单比特指示量的 AUC |
| `leak_audit.py` | 同一组权重在「批末读取 / 更新前读取」两种时机下的对照审计 |
| `check_fusion_leakage.py` | 早期诊断：post / pre / none 三种读取的 AUC 对比 |
| `eval_hard_negatives.py` | 均匀负采样 vs 历史负采样两种评测协议下重评 |
| `capture_states.py` / `analyze_states.py` / `diagnose_mechanism.py` | 记忆状态探针与冻结线性读出 |

## 引用

```bibtex
@inproceedings{li2026temporal,
  title     = {Temporal Forgetting in Temporal Graph Networks: Measurement and Mitigation via Residual Memory Fusion},
  author    = {Li, Lanfeng and Zou, Wei and Li, Jingjing and Yang, Boran},
  booktitle = {Asian Conference on Artificial Intelligence Technology (ACAIT)},
  year      = {2026}
}

@inproceedings{rossi2020temporal,
  title     = {Temporal Graph Networks for Deep Learning on Dynamic Graphs},
  author    = {Rossi, Emanuele and Chamberlain, Benjamin and Frasca, Fabrizio and Eynard, Davide and Monti, Federico and Bronstein, Michael},
  booktitle = {ICLR Workshop on Graph Representation Learning},
  year      = {2020}
}
```

## 许可

Apache License 2.0，继承自 [twitter-research/tgn](https://github.com/twitter-research/tgn)（见 [`LICENSE`](LICENSE)；`code/` 下的上游 README 与 LICENSE 一并保留）。

相对上游 tgn 的主要改动位于 `code/model/tgn.py`（双通道记忆、残差融合、因果读取快照）、`code/modules/memory_updater.py`（双通道 / EMA 门控 / 单调时钟）、`code/modules/memory.py`（`DualMemory`）与 `code/train_self_supervised.py`（上表的新增开关），以及整个 `code/exp_scripts/` 目录。
