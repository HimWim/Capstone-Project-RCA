from __future__ import annotations

from pathlib import Path
import re

import pandas as pd


class OpenRCALoader:
    """Best-effort loader for OpenRCA-style datasets.

    The official OpenRCA telemetry folders contain logs, metrics, and traces
    under dated telemetry directories. File schemas can vary by system, so this
    loader normalizes common column names into the format required by
    HybridRCA-Agent.
    """

    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = Path(dataset_root)

    def load_queries(self) -> list[dict]:
        query_path = self.dataset_root / "query.csv"
        if not query_path.exists():
            raise FileNotFoundError(f"Missing query file: {query_path}")

        frame = pd.read_csv(query_path)
        cases = []
        for index, row in frame.iterrows():
            instruction = str(row.get("instruction", row.get("query", row.get("description", ""))))
            scoring_points = str(row.get("scoring_points", ""))
            failure_time = row.get(
                "root cause occurrence datetime",
                row.get("failure_time", row.get("timestamp", self._extract_failure_time(instruction, scoring_points))),
            )
            if not failure_time:
                failure_time = self._extract_failure_time(instruction, scoring_points)
            cases.append(
                {
                    "case_id": self._case_id(row, index),
                    "failure_time": str(failure_time),
                    "description": instruction,
                    "raw": row.to_dict(),
                }
            )
        return cases

    def load_ground_truth(self) -> list[dict]:
        query_path = self.dataset_root / "query.csv"
        frame = pd.read_csv(query_path)
        truth = []
        for index, row in frame.iterrows():
            scoring_points = str(row.get("scoring_points", ""))
            truth.append(
                {
                    "case_id": self._case_id(row, index),
                    "root_cause_component": str(
                        row.get("root cause component", row.get("component", self._extract_component(scoring_points)))
                    ),
                    "root_cause_reason": str(
                        row.get("root cause reason", row.get("reason", self._extract_reason(scoring_points)))
                    ),
                }
            )
        return truth

    def load_telemetry(
        self,
        max_files_per_modality: int = 20,
        cases: list[dict] | None = None,
        sample_rows_per_file: int | None = 200000,
    ) -> dict[str, pd.DataFrame]:
        telemetry_root = self.dataset_root / "telemetry"
        if not telemetry_root.exists():
            raise FileNotFoundError(f"Missing telemetry folder: {telemetry_root}")

        date_filter = self._dates_for_cases(cases or [])
        time_windows = self._time_windows_for_cases(cases or [], minutes=45)
        return {
            "logs": self._load_modality(
                telemetry_root, "log", max_files_per_modality, date_filter, time_windows, sample_rows_per_file
            ),
            "metrics": self._load_modality(
                telemetry_root, "metric", max_files_per_modality, date_filter, time_windows, sample_rows_per_file
            ),
            "traces": self._load_modality(
                telemetry_root, "trace", max_files_per_modality, date_filter, time_windows, sample_rows_per_file
            ),
        }

    def _load_modality(
        self,
        telemetry_root: Path,
        name: str,
        max_files: int,
        date_filter: set[str],
        time_windows: list[tuple[pd.Timestamp, pd.Timestamp]],
        sample_rows_per_file: int | None,
    ) -> pd.DataFrame:
        candidates = list(telemetry_root.rglob(f"*{name}*.csv"))
        if not candidates:
            candidates = list((telemetry_root).rglob("*.csv"))
            candidates = [path for path in candidates if name in str(path.parent).lower()]
        if date_filter:
            candidates = [path for path in candidates if any(date in str(path) for date in date_filter)]

        frames = []
        for path in candidates[:max_files]:
            try:
                frames.append(self._read_csv_for_windows(path, name, time_windows, sample_rows_per_file))
            except Exception:
                continue

        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def _read_csv_for_windows(
        self,
        path: Path,
        modality: str,
        time_windows: list[tuple[pd.Timestamp, pd.Timestamp]],
        max_rows: int | None,
    ) -> pd.DataFrame:
        if not time_windows:
            raw = pd.read_csv(path, low_memory=False, nrows=max_rows)
            return self._normalize(raw, modality)

        matched = []
        matched_rows = 0
        for chunk in pd.read_csv(path, low_memory=False, chunksize=200000):
            normalized = self._normalize(chunk, modality)
            if normalized.empty or "timestamp" not in normalized.columns:
                continue
            mask = pd.Series(False, index=normalized.index)
            for start, end in time_windows:
                mask |= (normalized["timestamp"] >= start) & (normalized["timestamp"] <= end)
            filtered = normalized.loc[mask]
            if filtered.empty:
                continue
            matched.append(filtered)
            matched_rows += len(filtered)
            if max_rows is not None and matched_rows >= max_rows:
                break

        if not matched:
            return pd.DataFrame()
        result = pd.concat(matched, ignore_index=True)
        if max_rows is not None:
            return result.head(max_rows)
        return result

    def _normalize(self, frame: pd.DataFrame, modality: str) -> pd.DataFrame:
        normalized = frame.copy()
        lower_map = {column: column.lower().strip() for column in normalized.columns}
        normalized = normalized.rename(columns=lower_map)

        normalized["timestamp"] = self._first_existing(
            normalized,
            ["timestamp", "time", "datetime", "date", "start_time", "end_time"],
            default="",
        )
        normalized["component"] = self._first_existing(
            normalized,
            ["component", "service", "pod", "node", "cmdb_id", "container", "host"],
            default="unknown",
        )

        if modality == "log":
            normalized["level"] = self._first_existing(normalized, ["level", "severity", "status"], default="info")
            normalized["message"] = self._first_existing(
                normalized,
                ["message", "msg", "content", "log", "event", "template", "value", "log_name"],
                default="",
            )
            normalized["timestamp"] = self._normalize_timestamp(normalized["timestamp"])
            return normalized[["timestamp", "component", "level", "message"]]

        if modality == "metric":
            normalized["metric"] = self._first_existing(
                normalized,
                ["kpi_name", "name", "kpi", "key", "metric"],
                default="metric",
            )
            normalized["value"] = self._first_existing(
                normalized,
                ["value", "val", "metric_value", "rr", "sr", "cnt", "mrt", "cpu", "mem"],
                default=0,
            )
            normalized["component"] = self._first_existing(
                normalized,
                ["cmdb_id", "tc", "service", "pod", "node", "container", "host", "component"],
                default="unknown",
            )
            normalized["timestamp"] = self._normalize_timestamp(normalized["timestamp"])
            return normalized[["timestamp", "component", "metric", "value"]]

        normalized["status"] = self._first_existing(normalized, ["status", "code", "result"], default="ok")
        normalized["latency_ms"] = self._first_existing(
            normalized,
            ["latency_ms", "duration", "elapsed", "rt", "response_time"],
            default=0,
        )
        normalized["timestamp"] = self._normalize_timestamp(normalized["timestamp"])
        return normalized[["timestamp", "component", "status", "latency_ms"]]

    @staticmethod
    def _first_existing(frame: pd.DataFrame, columns: list[str], default):
        for column in columns:
            if column in frame.columns:
                return frame[column]
        return default

    @staticmethod
    def _normalize_timestamp(series) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce")
        if values.notna().any():
            median = values.dropna().median()
            unit = "ms" if median > 10_000_000_000 else "s"
            return pd.to_datetime(values, unit=unit, errors="coerce") + pd.Timedelta(hours=8)
        return pd.to_datetime(series, errors="coerce") + pd.Timedelta(hours=8)

    @staticmethod
    def _extract_failure_time(instruction: str, scoring_points: str) -> str:
        match = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", scoring_points)
        if match:
            return match.group(1)
        date_match = re.search(r"March (\d{1,2}), 2021.*?(\d{2}:\d{2})", instruction)
        if date_match:
            return f"2021-03-{int(date_match.group(1)):02d} {date_match.group(2)}:00"
        return ""

    @staticmethod
    def _extract_component(scoring_points: str) -> str:
        match = re.search(r"root cause component is ([^\n]+)", scoring_points, flags=re.IGNORECASE)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_reason(scoring_points: str) -> str:
        match = re.search(r"root cause reason is ([^\n]+)", scoring_points, flags=re.IGNORECASE)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _dates_for_cases(cases: list[dict]) -> set[str]:
        dates = set()
        for case in cases:
            timestamp = pd.to_datetime(case.get("failure_time"), errors="coerce")
            if pd.isna(timestamp):
                continue
            dates.add(timestamp.strftime("%Y_%m_%d"))
        return dates

    @staticmethod
    def _time_windows_for_cases(cases: list[dict], minutes: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        windows = []
        for case in cases:
            timestamp = pd.to_datetime(case.get("failure_time"), errors="coerce")
            if pd.isna(timestamp):
                continue
            windows.append((timestamp - pd.Timedelta(minutes=minutes), timestamp + pd.Timedelta(minutes=minutes)))
        return windows

    @staticmethod
    def _case_id(row, index: int) -> str:
        base = str(row.get("id", row.get("case_id", row.get("task_index", "task"))))
        return f"{index:04d}_{base}"
