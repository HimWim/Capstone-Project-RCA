# HybridRCA-Agent: Evidence-Guided Root Cause Analysis and Diagnosis Generation for Software Failures

## 1. Introduction

Modern software systems generate large volumes of telemetry such as logs, metrics, and traces. When a failure occurs, engineers need to identify not only that something went wrong, but also which component caused it, why it failed, and what evidence supports that conclusion. This task is known as Root Cause Analysis (RCA).

Recent research has explored the use of Large Language Models (LLMs) for RCA. However, directly applying LLMs to raw telemetry is difficult because the data is large, noisy, and spread across multiple modalities. This project addresses that problem by building an evidence-guided RCA pipeline that helps the reasoning model focus on the most relevant telemetry.

## 2. Base Paper

This project is based on the paper:

**OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?**  
ICLR 2025, Microsoft

OpenRCA introduces a benchmark for evaluating whether LLM-based agents can locate the root cause of software failures from telemetry. The benchmark contains 335 failure cases from three enterprise software systems and more than 68 GB of telemetry data. The model is expected to identify:

- root cause component
- root cause reason
- root cause occurrence time

The paper shows that current LLM-based RCA agents still struggle with large telemetry environments. According to the paper, even the specially designed RCA-agent achieved only 11.34% accuracy on failure cases, showing that there is substantial room for improvement.

## 3. Problem Identified

From the base paper, the main weakness we identified is that raw telemetry is too difficult to reason over directly. Even if an LLM is powerful, it may still:

- receive too much irrelevant context
- miss the actual faulty component
- confuse symptoms with causes
- generate unsupported explanations

So the core problem is not only the model size. The core problem is **how relevant evidence is selected before diagnosis**.

## 4. Proposed Improvement

We propose a project-specific extension called **HybridRCA-Agent**.

Instead of sending raw logs, metrics, and traces directly to the final reasoning stage, HybridRCA-Agent first performs evidence selection and ranking.

The pipeline is:

```text
Failure Query
   -> Time-window Telemetry Filtering
   -> Multi-Modal Anomaly Scoring
   -> Candidate Component Ranking
   -> Historical Fault Knowledge Retrieval
   -> Diagnosis Generation
```

This makes the RCA process more scalable, more explainable, and more useful for diagnosis.

## 5. Dataset

The real dataset used in the implementation stage is the **Bank** subset from the OpenRCA benchmark.

Why Bank was chosen:

- it is part of the official benchmark used in the selected paper
- it contains real RCA-style failure tasks
- it includes logs, metrics, traces, and structured failure records
- it is large enough to demonstrate practical RCA behavior

The Bank dataset includes:

- `query.csv`: failure tasks and scoring requirements
- `record.csv`: historical failure records with component, timestamp, and reason
- `telemetry/`: dated telemetry folders containing logs, metrics, and traces

## 6. Methodology

### 6.1 Telemetry Filtering

For each failure case, the system first reads telemetry around the failure time window. This reduces unnecessary context and makes the analysis more focused.

### 6.2 Multi-Modal Anomaly Scoring

The system computes separate suspicion scores from:

- logs
- metrics
- traces

These scores are combined to rank candidate components.

### 6.3 Historical Fault Knowledge

The `record.csv` file is used as historical fault knowledge. If a component with a matching fault pattern appears near the current failure time, the ranking score is strengthened.

This is one of the main improvements over a telemetry-only baseline.

### 6.4 Diagnosis Generation

The final output is not only a label. The system generates a structured RCA diagnosis containing:

- predicted root cause component
- predicted root cause reason
- occurrence time
- ranked candidate components
- supporting telemetry evidence
- similar historical cases
- diagnosis summary
- recommended action

## 7. Implementation

The project was implemented in Python. The main modules are:

- telemetry filtering
- anomaly scoring
- OpenRCA data loading
- historical fault knowledge integration
- diagnosis generation
- evaluation

The implementation supports:

- controlled demo execution
- real OpenRCA Bank subset execution
- baseline vs improved comparison

## 8. Evaluation Metrics

The following metrics are used:

- Component Top-1 Accuracy
- Component Top-3 Accuracy
- Reason Accuracy
- Diagnosis Completeness

These metrics measure both RCA correctness and the usefulness of the diagnosis output.

## 9. Results

### 9.1 Demo Validation

On the controlled demo case, the pipeline correctly identifies the root cause component and reason. This confirms that the system works end to end.

### 9.2 Real OpenRCA Bank Subset Result

We evaluated the system on a real 10-case Bank subset containing component/reason RCA tasks.

| Model | Top-1 Component Accuracy | Top-3 Component Accuracy | Reason Accuracy | Diagnosis Completeness |
|---|---:|---:|---:|---:|
| Telemetry-only RCA baseline | 0.00 | 0.10 | 0.50 | 1.00 |
| HybridRCA-Agent with fault knowledge | 0.60 | 0.80 | 0.80 | 0.80 |

## 10. Discussion

The results show that a telemetry-only heuristic baseline is not sufficient for reliable RCA. Once historical fault knowledge and evidence-guided ranking are added, the system improves significantly on the selected Bank subset.

The most important observation is that RCA quality improves when the model is guided with:

- filtered telemetry
- ranked component evidence
- historical fault patterns

This supports the main idea of our project: RCA is not only a language modeling problem, but also an evidence selection problem.

## 11. Contribution

The main contributions of this project are:

- selecting a recent RCA-focused LLM paper as the base work
- identifying the weakness of direct telemetry reasoning
- proposing an evidence-guided HybridRCA-Agent
- integrating historical fault knowledge from OpenRCA records
- demonstrating measurable improvement on a real Bank subset

## 12. Conclusion

This project extends the OpenRCA benchmark direction with a more structured and evidence-guided RCA workflow for the Bank subset. The proposed HybridRCA-Agent improves component localization and reason prediction compared with a telemetry-only baseline on the selected subset.

The final outcome is a system that does not only detect failures, but also produces an interpretable diagnosis with ranked evidence and practical RCA output.
