from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.anomaly_scoring import MultiModalAnomalyScorer
from src.diagnosis_generator import DiagnosisGenerator
from src.evaluate import evaluate_predictions
from src.fault_knowledge import FaultKnowledgeBase
from src.hybrid_rca_agent import HybridRCAAgent
from src.openrca_loader import OpenRCALoader
from src.retrieval import SimilarCaseRetriever
from src.telemetry_filter import TelemetryFilter
from src.utils import ensure_dir, write_json


def build_historical_cases(ground_truth: list[dict]) -> pd.DataFrame:
    rows = []
    for item in ground_truth:
        rows.append(
            {
                "case_id": item["case_id"],
                "case_text": f"{item.get('root_cause_component', '')} {item.get('root_cause_reason', '')}",
                "root_cause_component": item.get("root_cause_component", ""),
                "root_cause_reason": item.get("root_cause_reason", ""),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HybridRCA-Agent on an OpenRCA subset.")
    parser.add_argument("--dataset", required=True, help="Path to one OpenRCA system folder containing query.csv.")
    parser.add_argument("--max-cases", type=int, default=10)
    parser.add_argument("--max-files-per-modality", type=int, default=20)
    parser.add_argument("--sample-rows-per-file", type=int, default=200000)
    parser.add_argument(
        "--task-filter",
        choices=["all", "component_reason"],
        default="component_reason",
        help="Use component/reason RCA tasks by default for cleaner evaluation.",
    )
    parser.add_argument(
        "--disable-knowledge",
        action="store_true",
        help="Run without record.csv knowledge ranking for baseline comparison.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    loader = OpenRCALoader(dataset_path)
    all_cases = loader.load_queries()
    all_truth = loader.load_ground_truth()
    if args.task_filter == "component_reason":
        paired = [
            (case, truth)
            for case, truth in zip(all_cases, all_truth)
            if truth.get("root_cause_component") and truth.get("root_cause_reason")
        ]
    else:
        paired = list(zip(all_cases, all_truth))
    cases = [case for case, _ in paired[: args.max_cases]]
    ground_truth = [truth for _, truth in paired[: args.max_cases]]
    telemetry = loader.load_telemetry(
        max_files_per_modality=args.max_files_per_modality,
        cases=cases,
        sample_rows_per_file=args.sample_rows_per_file,
    )

    knowledge_base = None if args.disable_knowledge else FaultKnowledgeBase(dataset_path)
    historical_cases = knowledge_base.as_historical_cases() if knowledge_base is not None else pd.DataFrame()
    if historical_cases.empty:
        historical_cases = build_historical_cases(ground_truth)
    retriever = SimilarCaseRetriever(top_k=3)
    retriever.fit(historical_cases)

    agent = HybridRCAAgent(
        telemetry_filter=TelemetryFilter(
            time_window_minutes=30,
            max_logs=300,
            max_metrics=2000,
            max_traces=2000,
        ),
        scorer=MultiModalAnomalyScorer(),
        retriever=retriever,
        diagnosis_generator=DiagnosisGenerator(),
        top_k_components=5,
        knowledge_base=knowledge_base,
    )

    predictions = [
        agent.run_case(case, telemetry["logs"], telemetry["metrics"], telemetry["traces"])
        for case in cases
    ]
    metrics = evaluate_predictions(predictions, ground_truth)

    output_dir = ensure_dir(PROJECT_ROOT / "outputs" / "metrics")
    diagnosis_dir = ensure_dir(PROJECT_ROOT / "outputs" / "diagnosis_examples")
    dataset_name = dataset_path.name.replace("/", "_")

    write_json(output_dir / f"{dataset_name}_subset_metrics.json", metrics)
    write_json(diagnosis_dir / f"{dataset_name}_subset_predictions.json", predictions)

    print(metrics)
    print(f"Predictions written to {diagnosis_dir}")


if __name__ == "__main__":
    main()
