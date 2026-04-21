# HybridRCA-Agent: Evidence-Guided Root Cause Analysis

This capstone project is based on the recent paper **OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?** from ICLR 2025.

The selected paper studies whether LLMs can locate the root cause of software failures from large telemetry data containing logs, metrics, and traces. The paper introduces the OpenRCA benchmark and an RCA-agent baseline. Its main observation is that current LLM agents still struggle with large, noisy telemetry.

## Our Improvement

We extend the OpenRCA idea into **HybridRCA-Agent**, an evidence-guided RCA pipeline. Instead of diagnosing directly from a large amount of raw telemetry, the method first filters, scores, ranks, and retrieves the most useful evidence.

```text
Failure Query
   -> Time-window Telemetry Filtering
   -> Log, Metric, and Trace Anomaly Scoring
   -> Candidate Component Ranking
   -> Similar Failure Retrieval
   -> Evidence-Grounded Diagnosis
   -> Structured RCA Summary
```

## Main Contributions

- Adds telemetry pre-filtering to reduce noisy context before diagnosis.
- Adds multi-modal anomaly scoring across logs, metrics, and traces.
- Adds candidate root cause component ranking.
- Adds similar failure retrieval for historical evidence.
- Generates a structured diagnosis summary with root cause component, reason, evidence, and recommended action.

## Repository Structure

```text
RCA_Capstone_Final/
├── configs/
├── data/
├── docs/
├── notebooks/
├── outputs/
├── report/
├── scripts/
└── src/
```

## Quick Demo

Run the demo pipeline:

```bash
python3 scripts/run_demo.py
```

The demo writes outputs to:

```text
outputs/metrics/
outputs/diagnosis_examples/
```

## Real Bank Subset Result

The project was also executed on a real OpenRCA **Bank** subset containing 10 component/reason RCA cases.

| Model | Top-1 Component Accuracy | Top-3 Component Accuracy | Reason Accuracy | Diagnosis Completeness |
|---|---:|---:|---:|---:|
| Telemetry-only RCA baseline | 0.00 | 0.10 | 0.50 | 1.00 |
| HybridRCA-Agent with fault knowledge | 0.60 | 0.80 | 0.80 | 0.80 |

The result files are:

```text
outputs/metrics/bank_baseline_vs_hybrid.csv
outputs/figures/bank_baseline_vs_hybrid.png
outputs/diagnosis_examples/Bank_subset_predictions.json
```

Run the real Bank comparison after placing/linking the Bank dataset:

```bash
python3 scripts/run_bank_comparison.py
```

## Full Dataset

The full OpenRCA dataset is large, so it should be downloaded separately from the official Microsoft OpenRCA instructions:

https://github.com/microsoft/OpenRCA

Place downloaded OpenRCA systems under:

```text
data/raw/OpenRCA/
```

Large raw telemetry files are intentionally excluded from Git using `.gitignore`.

Expected structure:

```text
data/raw/OpenRCA/
├── Bank/
├── Market/
└── Telecom/
```

## Evaluation Metrics

The project compares a telemetry-only RCA baseline and the improved HybridRCA-Agent using:

- Root cause component accuracy
- Root cause reason accuracy
- Top-1, Top-3, and Top-5 component localization
- Context reduction ratio
- Evidence coverage score
- Diagnosis completeness score
