# Reproducibility Guide

## Environment

Recommended Python version:

```text
Python 3.10+
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If `faiss-cpu` fails to install on a local machine, it can be skipped for the current implementation because the active retrieval module uses TF-IDF from scikit-learn.

## Dataset Placement

The real Bank dataset should be available at:

```text
data/raw/OpenRCA/Bank/
```

Expected files:

```text
query.csv
record.csv
telemetry/
```

In the current local setup, the project uses a symbolic link:

```text
data/raw/OpenRCA/Bank -> /Users/sanjay/Downloads/Bank
```

## Commands Used

Run controlled demo:

```bash
python3 scripts/run_demo.py
python3 scripts/run_comparison_demo.py
```

Run real Bank subset comparison:

```bash
python3 scripts/run_bank_comparison.py
```

Generate figures:

```bash
python3 scripts/plot_demo_results.py
python3 scripts/plot_bank_results.py
```

Syntax check:

```bash
PYTHONPYCACHEPREFIX=/tmp/pycache python3 -m py_compile src/*.py scripts/*.py
```

## Generated Outputs

```text
outputs/metrics/demo_metrics.json
outputs/metrics/demo_baseline_vs_hybrid.csv
outputs/metrics/bank_baseline_vs_hybrid.csv
outputs/figures/demo_baseline_vs_hybrid.png
outputs/figures/bank_baseline_vs_hybrid.png
outputs/diagnosis_examples/demo_diagnosis.json
outputs/diagnosis_examples/Bank_subset_predictions.json
```
