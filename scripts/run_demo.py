from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.anomaly_scoring import MultiModalAnomalyScorer
from src.diagnosis_generator import DiagnosisGenerator
from src.evaluate import evaluate_predictions
from src.hybrid_rca_agent import HybridRCAAgent
from src.retrieval import SimilarCaseRetriever
from src.telemetry_filter import TelemetryFilter
from src.utils import ensure_dir, write_json


def build_demo_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], list[dict], pd.DataFrame]:
    timestamps = pd.date_range("2026-04-18 10:00:00", periods=12, freq="5min")
    logs = pd.DataFrame(
        [
            [timestamps[0], "frontend", "INFO", "request completed successfully"],
            [timestamps[1], "checkout", "INFO", "payment workflow started"],
            [timestamps[2], "payment", "WARN", "dependency latency increased"],
            [timestamps[3], "payment", "ERROR", "payment service timeout while calling gateway"],
            [timestamps[4], "payment", "ERROR", "request failed after retry timeout"],
            [timestamps[5], "cart", "INFO", "cart updated"],
            [timestamps[6], "gateway", "WARN", "upstream response latency high"],
            [timestamps[7], "payment", "ERROR", "critical timeout error in payment processor"],
            [timestamps[8], "frontend", "WARN", "checkout response delayed"],
            [timestamps[9], "orders", "INFO", "order record pending"],
        ],
        columns=["timestamp", "component", "level", "message"],
    )
    metrics = pd.DataFrame(
        [
            [timestamps[1], "frontend", "latency_ms", 120],
            [timestamps[2], "checkout", "latency_ms", 180],
            [timestamps[3], "payment", "latency_ms", 980],
            [timestamps[4], "payment", "error_rate", 0.35],
            [timestamps[5], "gateway", "latency_ms", 760],
            [timestamps[6], "payment", "cpu_usage", 0.91],
            [timestamps[7], "orders", "latency_ms", 240],
        ],
        columns=["timestamp", "component", "metric", "value"],
    )
    traces = pd.DataFrame(
        [
            [timestamps[2], "checkout", "ok", 210],
            [timestamps[3], "payment", "timeout", 1300],
            [timestamps[4], "payment", "failed", 1550],
            [timestamps[5], "gateway", "error", 900],
            [timestamps[7], "payment", "timeout", 1700],
        ],
        columns=["timestamp", "component", "status", "latency_ms"],
    )
    cases = [
        {
            "case_id": "demo-case-001",
            "failure_time": "2026-04-18 10:35:00",
            "description": "Checkout requests became slow and some payments failed.",
        }
    ]
    ground_truth = [
        {
            "case_id": "demo-case-001",
            "root_cause_component": "payment",
            "root_cause_reason": "service latency or timeout fault",
        }
    ]
    historical_cases = pd.DataFrame(
        [
            {
                "case_id": "hist-001",
                "case_text": "payment timeout gateway latency checkout failed",
                "root_cause_component": "payment",
                "root_cause_reason": "service latency or timeout fault",
            },
            {
                "case_id": "hist-002",
                "case_text": "cart memory oom container restarted",
                "root_cause_component": "cart",
                "root_cause_reason": "memory resource fault",
            },
            {
                "case_id": "hist-003",
                "case_text": "frontend connection refused network unavailable",
                "root_cause_component": "frontend",
                "root_cause_reason": "network or service connectivity fault",
            },
        ]
    )
    return logs, metrics, traces, cases, ground_truth, historical_cases


def main() -> None:
    logs, metrics, traces, cases, ground_truth, historical_cases = build_demo_data()

    retriever = SimilarCaseRetriever(top_k=3)
    retriever.fit(historical_cases)

    agent = HybridRCAAgent(
        telemetry_filter=TelemetryFilter(time_window_minutes=30),
        scorer=MultiModalAnomalyScorer(),
        retriever=retriever,
        diagnosis_generator=DiagnosisGenerator(),
        top_k_components=5,
    )

    predictions = [agent.run_case(case, logs, metrics, traces) for case in cases]
    metrics_report = evaluate_predictions(predictions, ground_truth)

    metrics_dir = ensure_dir(PROJECT_ROOT / "outputs" / "metrics")
    diagnosis_dir = ensure_dir(PROJECT_ROOT / "outputs" / "diagnosis_examples")

    write_json(metrics_dir / "demo_metrics.json", metrics_report)
    write_json(diagnosis_dir / "demo_diagnosis.json", predictions[0])

    pd.DataFrame(predictions[0]["ranked_components"]).to_csv(
        metrics_dir / "demo_component_ranking.csv", index=False
    )

    print("HybridRCA-Agent demo completed.")
    print(metrics_report)
    print(f"Outputs written under: {PROJECT_ROOT / 'outputs'}")


if __name__ == "__main__":
    main()
