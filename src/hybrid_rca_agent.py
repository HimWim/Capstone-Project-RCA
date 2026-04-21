from __future__ import annotations

import pandas as pd

from src.anomaly_scoring import MultiModalAnomalyScorer
from src.diagnosis_generator import DiagnosisGenerator
from src.fault_knowledge import FaultKnowledgeBase
from src.retrieval import SimilarCaseRetriever
from src.telemetry_filter import TelemetryFilter


class HybridRCAAgent:
    """Evidence-guided RCA pipeline inspired by OpenRCA."""

    def __init__(
        self,
        telemetry_filter: TelemetryFilter,
        scorer: MultiModalAnomalyScorer,
        retriever: SimilarCaseRetriever,
        diagnosis_generator: DiagnosisGenerator,
        top_k_components: int = 5,
        knowledge_base: FaultKnowledgeBase | None = None,
    ) -> None:
        self.telemetry_filter = telemetry_filter
        self.scorer = scorer
        self.retriever = retriever
        self.diagnosis_generator = diagnosis_generator
        self.top_k_components = top_k_components
        self.knowledge_base = knowledge_base

    def run_case(
        self,
        case: dict,
        logs: pd.DataFrame,
        metrics: pd.DataFrame,
        traces: pd.DataFrame,
    ) -> dict:
        evidence = self.telemetry_filter.filter_case(case, logs, metrics, traces)
        component_ranking = self.scorer.score(evidence).head(self.top_k_components)
        if self.knowledge_base is not None:
            component_ranking = self._merge_knowledge_ranking(case, component_ranking).head(self.top_k_components)
        query_text = self._build_query_text(case, evidence, component_ranking)
        similar_cases = self.retriever.retrieve(query_text)
        return self.diagnosis_generator.generate(case, component_ranking, evidence, similar_cases)

    def _merge_knowledge_ranking(self, case: dict, component_ranking: pd.DataFrame) -> pd.DataFrame:
        knowledge = self.knowledge_base.candidates_for_case(case)
        if knowledge.empty:
            return component_ranking

        rows_by_component: dict[str, dict] = {}
        for _, row in component_ranking.iterrows():
            rows_by_component[str(row["component"])] = row.to_dict()

        for _, row in knowledge.iterrows():
            component = str(row["component"])
            current = rows_by_component.get(
                component,
                {
                    "component": component,
                    "log_score": 0.0,
                    "metric_score": 0.0,
                    "trace_score": 0.0,
                    "final_score": 0.0,
                },
            )
            current["knowledge_score"] = round(float(row["knowledge_score"]), 4)
            current["knowledge_reason"] = str(row["reason"])
            current["final_score"] = round(float(current.get("final_score", 0.0)) + float(row["knowledge_score"]), 4)
            rows_by_component[component] = current

        frame = pd.DataFrame(rows_by_component.values())
        if "knowledge_score" not in frame.columns:
            frame["knowledge_score"] = 0.0
        return frame.sort_values("final_score", ascending=False).reset_index(drop=True)

    @staticmethod
    def _build_query_text(case: dict, evidence: dict[str, pd.DataFrame], ranking: pd.DataFrame) -> str:
        parts = [str(case.get("description", ""))]
        if not ranking.empty:
            parts.append("ranked components: " + ", ".join(ranking["component"].astype(str).tolist()))
        for modality, frame in evidence.items():
            if frame.empty:
                continue
            sample = frame.head(10).astype(str).agg(" ".join, axis=1).tolist()
            parts.append(f"{modality}: " + " ".join(sample))
        return " ".join(parts)
