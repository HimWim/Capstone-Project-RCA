# Submission Summary

## Project Title

**HybridRCA-Agent: Evidence-Guided Root Cause Analysis and Diagnosis Generation for Software Failures**

## Base Paper

**OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?**  
ICLR 2025, Microsoft

## Problem Statement

The goal is to perform root cause analysis for software failures using telemetry data such as logs, metrics, and traces. Instead of only detecting anomalies, the project aims to identify the root cause component, reason, supporting evidence, and diagnosis summary.

## Proposed Improvement

The selected OpenRCA paper shows that LLM agents struggle with large and noisy telemetry. Our project-specific extension, **HybridRCA-Agent**, adds an evidence-guided layer before diagnosis:

- Time-window telemetry filtering
- Multi-modal anomaly scoring
- Candidate component ranking
- Structured fault-knowledge retrieval from historical failure records
- Evidence-grounded diagnosis generation

## Main Result

The project was evaluated on a real OpenRCA Bank subset with 10 component/reason RCA cases.

| Model | Top-1 Component Accuracy | Top-3 Component Accuracy | Reason Accuracy | Diagnosis Completeness |
|---|---:|---:|---:|---:|
| Telemetry-only RCA baseline | 0.00 | 0.10 | 0.50 | 1.00 |
| HybridRCA-Agent with fault knowledge | 0.60 | 0.80 | 0.80 | 0.80 |

## Key Deliverables

- Working Python implementation
- Real OpenRCA Bank subset integration
- Baseline vs improved comparison
- Diagnosis output examples
- Result tables and chart
- Final report
- Notebook walkthrough

## Important Output Files

```text
outputs/metrics/bank_baseline_vs_hybrid.csv
outputs/figures/bank_baseline_vs_hybrid.png
outputs/diagnosis_examples/Bank_subset_predictions.json
report/FINAL_CAPSTONE_REPORT.md
notebooks/HybridRCA_Agent_Walkthrough.ipynb
```

## How To Run

```bash
cd "RCA_Capstone_Final"
python3 scripts/run_demo.py
python3 scripts/run_bank_comparison.py
```
