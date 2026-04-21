from __future__ import annotations

import pandas as pd


class DiagnosisGenerator:
    """Creates an evidence-grounded RCA diagnosis summary."""

    def generate(
        self,
        case: dict,
        component_ranking: pd.DataFrame,
        evidence: dict[str, pd.DataFrame],
        similar_cases: pd.DataFrame,
    ) -> dict:
        top_component = "unknown"
        if not component_ranking.empty:
            top_component = str(component_ranking.iloc[0]["component"])

        root_reason = self._infer_reason(evidence, top_component, similar_cases, component_ranking)
        evidence_items = self._collect_evidence(evidence, top_component)

        return {
            "case_id": case.get("case_id", "unknown"),
            "prediction": {
                "root_cause_component": top_component,
                "root_cause_reason": root_reason,
                "root_cause_occurrence_datetime": case.get("failure_time"),
            },
            "ranked_components": component_ranking.to_dict(orient="records"),
            "supporting_evidence": evidence_items,
            "similar_cases": similar_cases.to_dict(orient="records"),
            "diagnosis_summary": self._summary(top_component, root_reason, evidence_items),
            "recommended_action": self._recommendation(root_reason, top_component),
        }

    def _infer_reason(
        self,
        evidence: dict[str, pd.DataFrame],
        component: str,
        similar_cases: pd.DataFrame,
        component_ranking: pd.DataFrame,
    ) -> str:
        if not component_ranking.empty and "knowledge_reason" in component_ranking.columns:
            top_row = component_ranking.iloc[0]
            if pd.notna(top_row.get("knowledge_reason")) and str(top_row.get("knowledge_reason")).strip():
                return str(top_row["knowledge_reason"])

        logs = evidence.get("logs", pd.DataFrame())
        component_logs = logs[logs.get("component", "") == component] if not logs.empty else pd.DataFrame()
        joined_logs = " ".join(component_logs.get("message", pd.Series(dtype=str)).astype(str)).lower()

        if "timeout" in joined_logs or "latency" in joined_logs:
            return "service latency or timeout fault"
        if "connection" in joined_logs or "refused" in joined_logs or "unavailable" in joined_logs:
            return "network or service connectivity fault"
        if "memory" in joined_logs or "oom" in joined_logs:
            return "memory resource fault"
        if "cpu" in joined_logs:
            return "cpu resource saturation"
        if not similar_cases.empty and "root_cause_reason" in similar_cases.columns:
            return str(similar_cases.iloc[0]["root_cause_reason"])
        return "abnormal component behavior observed across telemetry"

    def _collect_evidence(self, evidence: dict[str, pd.DataFrame], component: str) -> list[dict]:
        items: list[dict] = []
        for modality, frame in evidence.items():
            if frame.empty:
                continue
            component_frame = frame[frame.get("component", "") == component].head(5)
            for _, row in component_frame.iterrows():
                items.append(
                    {
                        "modality": modality,
                        "timestamp": str(row.get("timestamp", "")),
                        "component": str(row.get("component", "")),
                        "detail": str(row.get("message", row.get("metric", row.get("status", "")))),
                    }
                )
        return items[:10]

    def _summary(self, component: str, reason: str, evidence_items: list[dict]) -> str:
        evidence_count = len(evidence_items)
        return (
            f"The most likely root cause component is {component}. "
            f"The detected reason is {reason}. "
            f"This conclusion is supported by {evidence_count} telemetry evidence items "
            "selected from the filtered incident window."
        )

    def _recommendation(self, reason: str, component: str) -> str:
        if "latency" in reason or "timeout" in reason:
            return f"Inspect {component} for slow dependencies, thread saturation, retry storms, and timeout settings."
        if "connectivity" in reason or "network" in reason:
            return f"Inspect {component} network paths, DNS/service discovery, firewall rules, and upstream availability."
        if "memory" in reason:
            return f"Inspect {component} memory usage, OOM events, container limits, and recent deployment changes."
        if "cpu" in reason:
            return f"Inspect {component} CPU utilization, request burst, autoscaling, and expensive operations."
        return f"Inspect {component} logs, abnormal metrics, dependency traces, and recent configuration/deployment changes."
