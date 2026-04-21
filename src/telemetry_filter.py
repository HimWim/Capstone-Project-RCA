from __future__ import annotations

import pandas as pd


class TelemetryFilter:
    """Selects a compact, relevant telemetry window for one failure case."""

    def __init__(
        self,
        time_window_minutes: int = 30,
        max_logs: int = 80,
        max_metrics: int = 40,
        max_traces: int = 40,
    ) -> None:
        self.time_window_minutes = time_window_minutes
        self.max_logs = max_logs
        self.max_metrics = max_metrics
        self.max_traces = max_traces

    def filter_case(
        self,
        case: dict,
        logs: pd.DataFrame,
        metrics: pd.DataFrame,
        traces: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        failure_time = pd.to_datetime(case["failure_time"])
        start = failure_time - pd.Timedelta(minutes=self.time_window_minutes)
        end = failure_time + pd.Timedelta(minutes=self.time_window_minutes)

        return {
            "logs": self._filter_by_time(logs, start, end).tail(self.max_logs),
            "metrics": self._filter_by_time(metrics, start, end).tail(self.max_metrics),
            "traces": self._filter_by_time(traces, start, end).tail(self.max_traces),
        }

    @staticmethod
    def _filter_by_time(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        if frame.empty or "timestamp" not in frame.columns:
            return frame.copy()
        timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        mask = (timestamps >= start) & (timestamps <= end)
        return frame.loc[mask].copy()
