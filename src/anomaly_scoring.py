from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


ERROR_TERMS = (
    "error",
    "exception",
    "failed",
    "timeout",
    "unavailable",
    "refused",
    "critical",
    "denied",
    "latency",
)


class MultiModalAnomalyScorer:
    """Ranks suspicious components using log, metric, and trace evidence."""

    def __init__(self, log_weight: float = 0.35, metric_weight: float = 0.40, trace_weight: float = 0.25) -> None:
        self.log_weight = log_weight
        self.metric_weight = metric_weight
        self.trace_weight = trace_weight

    def score(self, evidence: dict[str, pd.DataFrame]) -> pd.DataFrame:
        log_scores = self._score_logs(evidence.get("logs", pd.DataFrame()))
        metric_scores = self._score_metrics(evidence.get("metrics", pd.DataFrame()))
        trace_scores = self._score_traces(evidence.get("traces", pd.DataFrame()))

        components = sorted(set(log_scores) | set(metric_scores) | set(trace_scores))
        rows = []
        for component in components:
            log_score = log_scores.get(component, 0.0)
            metric_score = metric_scores.get(component, 0.0)
            trace_score = trace_scores.get(component, 0.0)
            final_score = (
                self.log_weight * log_score
                + self.metric_weight * metric_score
                + self.trace_weight * trace_score
            )
            rows.append(
                {
                    "component": component,
                    "log_score": round(log_score, 4),
                    "metric_score": round(metric_score, 4),
                    "trace_score": round(trace_score, 4),
                    "final_score": round(final_score, 4),
                }
            )

        if not rows:
            return pd.DataFrame(columns=["component", "log_score", "metric_score", "trace_score", "final_score"])
        return pd.DataFrame(rows).sort_values("final_score", ascending=False).reset_index(drop=True)

    def _score_logs(self, logs: pd.DataFrame) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        if logs.empty:
            return scores
        for _, row in logs.iterrows():
            component = str(row.get("component", "unknown"))
            if component.lower() == "unknown":
                continue
            message = str(row.get("message", "")).lower()
            severity = str(row.get("level", "")).lower()
            score = 0.05
            score += 0.4 if severity in {"error", "fatal", "critical", "warn"} else 0.0
            message_for_scoring = message.replace("allocation failure", "allocation")
            score += min(sum(term in message_for_scoring for term in ERROR_TERMS) * 0.2, 0.8)
            if "outofmemory" in message or "java heap" in message or "cms initial mark" in message:
                score += 0.15
            scores[component] += score
        return self._normalize(scores)

    def _score_metrics(self, metrics: pd.DataFrame) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        if metrics.empty or "value" not in metrics.columns:
            return scores
        metric_frame = metrics.copy()
        metric_frame["value"] = pd.to_numeric(metric_frame["value"], errors="coerce")
        metric_frame = metric_frame.dropna(subset=["value"])
        if metric_frame.empty:
            return scores

        metric_frame["metric"] = metric_frame.get("metric", "metric").astype(str)
        metric_frame["component"] = metric_frame.get("component", "unknown").astype(str)
        metric_frame = metric_frame[metric_frame["component"].str.lower() != "unknown"]

        for _, row in metric_frame.iterrows():
            component = str(row.get("component", "unknown"))
            metric = str(row.get("metric", "")).lower()
            value = float(row["value"])
            same_metric = metric_frame[metric_frame["metric"].str.lower() == metric]
            mean = same_metric["value"].mean()
            std = same_metric["value"].std() or 1.0
            z_score = abs((value - mean) / std)
            score = float(min(z_score / 3.0, 1.0))
            if any(term in metric for term in ["memory", "mem", "heap"]):
                score *= 1.35
            if any(term in metric for term in ["cpu", "load"]):
                score *= 1.15
            if any(term in metric for term in ["network", "tcp", "packet", "drop"]):
                score *= 1.25
            scores[component] += min(score, 1.5)
        return self._normalize(scores)

    def _score_traces(self, traces: pd.DataFrame) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        if traces.empty:
            return scores
        for _, row in traces.iterrows():
            component = str(row.get("component", "unknown"))
            if component.lower() == "unknown":
                continue
            status = str(row.get("status", "")).lower()
            latency = pd.to_numeric(row.get("latency_ms", 0), errors="coerce")
            score = 0.2
            score += 0.6 if status in {"error", "failed", "timeout", "5xx"} else 0.0
            if not pd.isna(latency):
                score += min(float(latency) / 1000.0, 0.8)
            scores[component] += score
        return self._normalize(scores)

    @staticmethod
    def _normalize(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return scores
        max_score = max(scores.values()) or 1.0
        return {component: float(value / max_score) for component, value in scores.items()}
