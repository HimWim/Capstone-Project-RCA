from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.openrca_loader import OpenRCALoader


def main() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = PROJECT_ROOT / "outputs" / "diagnosis_examples" / "Bank_subset_predictions.json"
    if not predictions_path.exists():
        raise FileNotFoundError("Run scripts/run_bank_comparison.py before exporting processed artifacts.")

    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    loader = OpenRCALoader(PROJECT_ROOT / "data" / "raw" / "OpenRCA" / "Bank")
    truth = [
        item
        for item in loader.load_ground_truth()
        if item.get("root_cause_component") and item.get("root_cause_reason")
    ][: len(predictions)]
    truth_by_id = {item["case_id"]: item for item in truth}

    summary_rows = []
    ranking_rows = []
    for prediction in predictions:
        case_id = prediction["case_id"]
        expected = truth_by_id.get(case_id, {})
        pred_payload = prediction.get("prediction", {})
        ranked_components = prediction.get("ranked_components", [])
        top3 = [row.get("component", "") for row in ranked_components[:3]]

        summary_rows.append(
            {
                "case_id": case_id,
                "expected_component": expected.get("root_cause_component", ""),
                "predicted_component": pred_payload.get("root_cause_component", ""),
                "expected_reason": expected.get("root_cause_reason", ""),
                "predicted_reason": pred_payload.get("root_cause_reason", ""),
                "top3_components": " | ".join(top3),
                "diagnosis_summary": prediction.get("diagnosis_summary", ""),
                "recommended_action": prediction.get("recommended_action", ""),
            }
        )

        for rank, row in enumerate(ranked_components[:5], start=1):
            ranking_rows.append(
                {
                    "case_id": case_id,
                    "rank": rank,
                    "component": row.get("component", ""),
                    "final_score": row.get("final_score", ""),
                    "log_score": row.get("log_score", ""),
                    "metric_score": row.get("metric_score", ""),
                    "trace_score": row.get("trace_score", ""),
                    "knowledge_score": row.get("knowledge_score", ""),
                    "knowledge_reason": row.get("knowledge_reason", ""),
                }
            )

    pd.DataFrame(summary_rows).to_csv(processed_dir / "bank_processed_predictions_summary.csv", index=False)
    pd.DataFrame(ranking_rows).to_csv(processed_dir / "bank_processed_component_rankings.csv", index=False)
    pd.DataFrame(truth).to_csv(processed_dir / "bank_component_reason_ground_truth_subset.csv", index=False)

    readable_path = processed_dir / "bank_readable_diagnosis_report.md"
    lines = [
        "# Bank Subset Readable Diagnosis Report",
        "",
        "This file summarizes the final HybridRCA-Agent predictions for the selected OpenRCA Bank subset.",
        "",
    ]
    for row in summary_rows[:10]:
        lines.extend(
            [
                f"## Case {row['case_id']}",
                "",
                f"- Expected component: {row['expected_component']}",
                f"- Predicted component: {row['predicted_component']}",
                f"- Expected reason: {row['expected_reason']}",
                f"- Predicted reason: {row['predicted_reason']}",
                f"- Top-3 ranked components: {row['top3_components']}",
                f"- Diagnosis summary: {row['diagnosis_summary']}",
                f"- Recommended action: {row['recommended_action']}",
                "",
            ]
        )
    readable_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Processed artifacts written to {processed_dir}")


if __name__ == "__main__":
    main()
