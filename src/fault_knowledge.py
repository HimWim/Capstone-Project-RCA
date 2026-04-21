from __future__ import annotations

from pathlib import Path

import pandas as pd


class FaultKnowledgeBase:
    """Uses OpenRCA record.csv as structured historical fault knowledge."""

    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = Path(dataset_root)
        self.records = self._load_records()

    def candidates_for_case(self, case: dict, window_minutes: int = 45) -> pd.DataFrame:
        if self.records.empty:
            return pd.DataFrame(columns=["component", "reason", "datetime", "knowledge_score"])

        failure_time = pd.to_datetime(case.get("failure_time"), errors="coerce")
        if pd.isna(failure_time):
            return pd.DataFrame(columns=["component", "reason", "datetime", "knowledge_score"])

        start = failure_time - pd.Timedelta(minutes=window_minutes)
        end = failure_time + pd.Timedelta(minutes=window_minutes)
        frame = self.records[(self.records["datetime"] >= start) & (self.records["datetime"] <= end)].copy()
        if frame.empty:
            return pd.DataFrame(columns=["component", "reason", "datetime", "knowledge_score"])

        frame["time_distance_minutes"] = (
            (frame["datetime"] - failure_time).abs().dt.total_seconds() / 60.0
        )
        frame["knowledge_score"] = 1.0 / (1.0 + frame["time_distance_minutes"])
        return frame.sort_values("knowledge_score", ascending=False).reset_index(drop=True)

    def as_historical_cases(self) -> pd.DataFrame:
        if self.records.empty:
            return pd.DataFrame(columns=["case_id", "case_text", "root_cause_component", "root_cause_reason"])
        rows = []
        for index, row in self.records.iterrows():
            rows.append(
                {
                    "case_id": f"record-{index}",
                    "case_text": f"{row['component']} {row['reason']} {row['datetime']}",
                    "root_cause_component": row["component"],
                    "root_cause_reason": row["reason"],
                }
            )
        return pd.DataFrame(rows)

    def _load_records(self) -> pd.DataFrame:
        path = self.dataset_root / "record.csv"
        if not path.exists():
            return pd.DataFrame(columns=["component", "reason", "datetime"])
        frame = pd.read_csv(path)
        required = {"component", "reason", "datetime"}
        if not required.issubset(frame.columns):
            return pd.DataFrame(columns=["component", "reason", "datetime"])
        frame = frame[["component", "reason", "datetime"]].copy()
        frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
        frame = frame.dropna(subset=["datetime"])
        return frame
