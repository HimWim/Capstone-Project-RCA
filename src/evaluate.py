from __future__ import annotations

from src.utils import normalize_component


def evaluate_predictions(predictions: list[dict], ground_truth: list[dict]) -> dict:
    total = len(predictions)
    if total == 0:
        return {
            "cases": 0,
            "component_top1_accuracy": 0.0,
            "component_top3_accuracy": 0.0,
            "reason_accuracy": 0.0,
            "diagnosis_completeness": 0.0,
        }

    truth_by_id = {item["case_id"]: item for item in ground_truth}
    top1_hits = 0
    top3_hits = 0
    reason_hits = 0
    complete = 0

    for prediction in predictions:
        case_id = prediction["case_id"]
        truth = truth_by_id.get(case_id, {})
        truth_component = normalize_component(truth.get("root_cause_component", ""))
        predicted_component = normalize_component(prediction["prediction"].get("root_cause_component", ""))
        ranked = [
            normalize_component(row.get("component", ""))
            for row in prediction.get("ranked_components", [])
        ]

        top1_hits += int(predicted_component == truth_component)
        top3_hits += int(truth_component in ranked[:3])
        reason_hits += int(
            str(truth.get("root_cause_reason", "")).lower()
            in str(prediction["prediction"].get("root_cause_reason", "")).lower()
        )
        complete += int(_has_complete_diagnosis(prediction))

    return {
        "cases": total,
        "component_top1_accuracy": round(top1_hits / total, 4),
        "component_top3_accuracy": round(top3_hits / total, 4),
        "reason_accuracy": round(reason_hits / total, 4),
        "diagnosis_completeness": round(complete / total, 4),
    }


def _has_complete_diagnosis(prediction: dict) -> bool:
    required = [
        prediction.get("prediction", {}).get("root_cause_component"),
        prediction.get("prediction", {}).get("root_cause_reason"),
        prediction.get("supporting_evidence"),
        prediction.get("diagnosis_summary"),
        prediction.get("recommended_action"),
    ]
    return all(bool(item) for item in required)
