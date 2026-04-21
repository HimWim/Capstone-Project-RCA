# Paper Selection

## Selected Paper

**OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?**  
Venue: ICLR 2025  
Repository: https://github.com/microsoft/OpenRCA

## Reason for Selection

This paper was selected because it directly matches the capstone topic: root cause analysis for software failures using large language models. Unlike many log anomaly detection papers that only classify a log sequence as normal or abnormal, OpenRCA asks the model to locate the actual root cause component, root cause reason, and occurrence time from telemetry.

The benchmark is also large and realistic. It contains 335 failure cases and over 68 GB of telemetry data across logs, metrics, and traces. This makes it more suitable for a capstone project focused on scalable RCA and diagnosis.

## Gap Identified

The original paper shows that LLM agents still struggle with RCA over large telemetry. The main reason is that telemetry data is noisy, long, heterogeneous, and difficult to inspect completely. If the LLM receives too much raw context, it can miss the important evidence or hallucinate unsupported conclusions.

## Proposed Improvement

We propose **HybridRCA-Agent**, an evidence-guided RCA pipeline that improves the OpenRCA-style agent by adding:

- Time-window telemetry filtering
- Multi-modal anomaly scoring
- Candidate root cause component ranking
- Similar failure retrieval
- Evidence-grounded diagnosis summary generation

The goal is to make RCA more scalable, explainable, and useful for real incident diagnosis.
