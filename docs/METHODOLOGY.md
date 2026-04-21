# Methodology: HybridRCA-Agent

## Objective

The objective is to improve root cause analysis by reducing noisy telemetry before diagnosis and generating a structured explanation for each incident.

## Pipeline

```text
Failure Query
   -> Telemetry Filtering
   -> Multi-Modal Anomaly Scoring
   -> Component Ranking
   -> Similar Failure Retrieval
   -> Evidence-Grounded Diagnosis
   -> Evaluation
```

## Step 1: Telemetry Filtering

For each failure case, the system selects logs, metrics, and traces around the failure timestamp. This prevents the model from processing unnecessary telemetry from unrelated time periods.

## Step 2: Multi-Modal Anomaly Scoring

Each component receives separate scores from:

- Logs: severity level, error keywords, timeout/failure terms
- Metrics: z-score style deviation from normal values
- Traces: failed status, timeout status, high latency

The final component score is computed as:

```text
final_score = 0.35 * log_score + 0.40 * metric_score + 0.25 * trace_score
```

## Step 3: Component Ranking

Components are ranked by final anomaly score. The top-ranked components become candidate root causes. This helps the diagnosis stage focus on the most suspicious services instead of scanning all telemetry blindly.

## Step 4: Similar Failure Retrieval

Historical failure cases are converted into text and indexed using TF-IDF retrieval in the current implementation. This can be upgraded later to embedding-based retrieval if larger experiments are required.

## Step 5: Diagnosis Generation

The diagnosis module generates:

- Root cause component
- Root cause reason
- Occurrence timestamp
- Ranked candidate components
- Supporting telemetry evidence
- Similar historical cases
- Human-readable diagnosis summary
- Recommended action

## Step 6: Evaluation

The project evaluates both RCA correctness and diagnosis usefulness:

- Component Top-1 accuracy
- Component Top-3 accuracy
- Reason accuracy
- Diagnosis completeness
- Context reduction ratio
- Evidence coverage score

## Expected Improvement Over OpenRCA-style Baseline

The original RCA-agent directly reasons over large telemetry. HybridRCA-Agent first produces a compact evidence set and then performs RCA, which should improve scalability and reduce unsupported reasoning.
