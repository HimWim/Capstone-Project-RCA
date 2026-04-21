from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from scripts.run_demo import build_demo_data
from src.anomaly_scoring import MultiModalAnomalyScorer
from src.diagnosis_generator import DiagnosisGenerator
from src.evaluate import evaluate_predictions
from src.hybrid_rca_agent import HybridRCAAgent
from src.retrieval import SimilarCaseRetriever
from src.telemetry_filter import TelemetryFilter
from src.utils import ensure_dir


def run_query_only_baseline(cases: list[dict]) -> list[dict]:
    """Simple baseline that uses only the incident query text.

    This represents an unguided RCA baseline where no telemetry filtering or
    ranking evidence is provided before diagnosis.
    """
    predictions = []
    for case in cases:
        description = str(case.get("description", "")).lower()
        if "checkout" in description:
            component = "checkout"
        elif "payment" in description:
            component = "payment"
        else:
            component = "unknown"
        predictions.append(
            {
                "case_id": case["case_id"],
                "prediction": {
                    "root_cause_component": component,
                    "root_cause_reason": "abnormal component behavior observed across telemetry",
                },
                "ranked_components": [{"component": component}],
                "supporting_evidence": [],
                "diagnosis_summary": "Query-only baseline prediction without telemetry evidence.",
                "recommended_action": "Inspect the predicted component.",
            }
        )
    return predictions


def run_hybrid_agent(
    logs: pd.DataFrame,
    metrics: pd.DataFrame,
    traces: pd.DataFrame,
    cases: list[dict],
    historical_cases: pd.DataFrame,
) -> list[dict]:
    retriever = SimilarCaseRetriever(top_k=3)
    retriever.fit(historical_cases)
    agent = HybridRCAAgent(
        telemetry_filter=TelemetryFilter(time_window_minutes=30),
        scorer=MultiModalAnomalyScorer(),
        retriever=retriever,
        diagnosis_generator=DiagnosisGenerator(),
        top_k_components=5,
    )
    return [agent.run_case(case, logs, metrics, traces) for case in cases]


def main() -> None:
    logs, metrics, traces, cases, ground_truth, historical_cases = build_demo_data()

    baseline_predictions = run_query_only_baseline(cases)
    hybrid_predictions = run_hybrid_agent(logs, metrics, traces, cases, historical_cases)

    baseline_metrics = evaluate_predictions(baseline_predictions, ground_truth)
    hybrid_metrics = evaluate_predictions(hybrid_predictions, ground_truth)

    comparison = pd.DataFrame(
        [
            {"model": "Query-only baseline", **baseline_metrics},
            {"model": "HybridRCA-Agent", **hybrid_metrics},
        ]
    )

    output_dir = ensure_dir(PROJECT_ROOT / "outputs" / "metrics")
    comparison.to_csv(output_dir / "demo_baseline_vs_hybrid.csv", index=False)
    print(comparison)
    print(f"Comparison written to {output_dir / 'demo_baseline_vs_hybrid.csv'}")


if __name__ == "__main__":
    main()
