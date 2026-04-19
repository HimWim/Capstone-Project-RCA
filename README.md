## MultiModal LogGraph-HDFS

Research-grade, production-quality **multimodal anomaly detection** for the preprocessed HDFS dataset, designed to **outperform LogGraph-style baselines** by fusing:

- **Event count features** (E1–E29 occurrence vector)
- **Event sequence traces** (tokenized `[E5,E22,...]`)
- **Time interval statistics** (mean/std/max/nonzero count)
- **Latency features** (raw + `log1p`)
- **Optional graph branch** from event transitions (enabled only if PyTorch Geometric is installed)

This project trains a single model to predict:

- **0 = Normal**
- **1 = Anomaly**

---

## Dataset (already preprocessed)

Located under `HDFS/preprocessed/`:

- **`anomaly_label.csv`**
  - `BlockId`, `Label` (`Normal` / `Anomaly`)
- **`Event_occurrence_matrix.csv`**
  - `BlockId`, `Label`, `Type`, and **`E1..E29`** count features
- **`Event_traces.csv`**
  - `BlockId`, `Label`, `Type`, `Features` (sequence), `TimeInterval` (list), `Latency` (scalar)
- **`HDFS.log_templates.csv`**
  - `EventId`, `EventTemplate` (event vocabulary; available for future semantic enhancements)

Label normalization is robust:

- **Normal / Success → 0**
- **Anomaly / Fail → 1**

---

## Folder structure

```
HDFS/
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── utils.py
│   └── graph_model.py
│
├── outputs/
│   ├── checkpoints/      # model checkpoints + scalers + splits
│   ├── logs/             # training/eval logs
│   ├── metrics/          # confusion matrix, ROC/PR curves, reports, json metrics
│   ├── predictions/      # inference outputs
│   └── processed/        # cached processed arrays (npz + manifest)
│
├── notebooks/
│   └── eda.ipynb
│
├── requirements.txt
├── config.yaml
└── run.py
```

---

## Installation

From `RCA/HDFS/`:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Optional graph branch (PyTorch Geometric):

- Install PyG separately (platform-specific). If not installed, the pipeline will still work and the graph branch will be disabled.

---

## Run commands (CLI)

All commands run from `RCA/HDFS/`.

- **Train**

```bash
python run.py --mode train
```

- **Evaluate (test split)**

```bash
python run.py --mode eval
```

- **Infer a single sample**

```bash
python run.py --mode infer --sample_id blk_-1608999687919862906
```

- **Noise robustness testing**

```bash
python run.py --mode noise_test
```

You can also override config path:

```bash
python run.py --mode train --config config.yaml
```

---

## Model architecture (high level)

- **Branch A (sequence encoder)**: embedding + Transformer encoder (default) with attention pooling
- **Branch B (counts)**: MLP on standardized 29-dim occurrence vector
- **Branch C (time/latency)**: MLP on standardized features:
  - latency
  - `log1p(latency)`
  - interval mean/std/max/nonzero count
- **Branch D (optional graph)**: transition graph from sequence (E\(i\)→E\(i+1\)); GAT/GCN + global mean pool
- **Fusion**: concatenation → MLP → 2-class logits

---

## Outputs you should expect

After training/eval you will see:

- **Checkpoints/scalers/splits**: `outputs/checkpoints/`
  - `best_*.pt`
  - `counts_scaler.joblib`, `time_scaler.joblib`
  - `splits.json`
- **Metrics & plots**: `outputs/metrics/`
  - `*_classification_report.txt`
  - `*_confusion_matrix.png`
  - `*_roc_curve.png`
  - `*_pr_curve.png`
  - `*_metrics.json`
- **Inference predictions**: `outputs/predictions/`

---

## Expected results

This pipeline is engineered for strong performance via multimodal fusion, robust normalization, class balancing, early stopping, and optional graph structure.

Actual scores depend on:

- split seed
- max sequence length
- encoder choice (Transformer vs BiLSTM)
- whether graph branch is enabled

Tune `config.yaml` to push performance beyond LogGraph-style baselines.

---

## Future improvements

- **Semantic branch**: encode `EventTemplate` text with a lightweight sentence encoder, then fuse per-event semantics into the sequence/graph branches.
- **Self-supervised pretraining**: masked-event modeling or next-event prediction before supervised anomaly training.
- **Calibration**: temperature scaling and threshold tuning for better PR trade-offs.
- **Hard negative mining**: emphasize “almost normal” anomalies.

---

## Citation (dataset)

If you use the HDFS_v1 dataset from LogHub, cite:

- Wei Xu, Ling Huang, Armando Fox, David Patterson, Michael Jordan. *Detecting Large-Scale System Problems by Mining Console Logs*, SOSP 2009. (`https://people.eecs.berkeley.edu/~jordan/papers/xu-etal-sosp09.pdf`)
- Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. (`https://arxiv.org/abs/2008.06448`)
