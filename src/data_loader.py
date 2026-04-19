from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .utils import normalize_label_to_int


@dataclass
class RawTables:
    labels: pd.DataFrame
    occurrence: pd.DataFrame
    traces: pd.DataFrame
    templates: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    # Robust CSV read (handles large files, mixed types).
    return pd.read_csv(path, engine="c", low_memory=False)


def load_raw_tables(base_dir: Path, cfg: Dict[str, Any]) -> RawTables:
    labels_p = (base_dir / cfg["data"]["anomaly_label_csv"]).resolve()
    occ_p = (base_dir / cfg["data"]["occurrence_csv"]).resolve()
    traces_p = (base_dir / cfg["data"]["traces_csv"]).resolve()
    templ_p = (base_dir / cfg["data"]["templates_csv"]).resolve()

    labels = _read_csv(labels_p)
    occurrence = _read_csv(occ_p)
    traces = _read_csv(traces_p)
    templates = _read_csv(templ_p)

    # Normalize labels into y in each table where applicable.
    if "Label" in labels.columns:
        labels["y"] = labels["Label"].map(normalize_label_to_int).astype(np.int64)
    if "Label" in occurrence.columns:
        occurrence["y"] = occurrence["Label"].map(normalize_label_to_int).astype(np.int64)
    if "Label" in traces.columns:
        traces["y"] = traces["Label"].map(normalize_label_to_int).astype(np.int64)

    return RawTables(labels=labels, occurrence=occurrence, traces=traces, templates=templates)


def merge_by_block_id(raw: RawTables, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Merge occurrence + traces + label table on BlockId.
    Preference for label source:
      anomaly_label.csv (manually curated) > traces/occurrence label.
    """
    labels = raw.labels.copy()
    occurrence = raw.occurrence.copy()
    traces = raw.traces.copy()

    # Deduplicate on BlockId just in case.
    labels = labels.drop_duplicates(subset=["BlockId"], keep="first")
    occurrence = occurrence.drop_duplicates(subset=["BlockId"], keep="first")
    traces = traces.drop_duplicates(subset=["BlockId"], keep="first")

    df = pd.merge(traces, occurrence, on="BlockId", how="outer", suffixes=("_tr", "_occ"))
    df = pd.merge(df, labels[["BlockId", "y"]], on="BlockId", how="left", suffixes=("", "_lbl"))

    # Choose y: label table if present, else traces, else occurrence.
    y = df["y"]
    y = y.fillna(df.get("y_tr"))
    y = y.fillna(df.get("y_occ"))
    df["y"] = y.fillna(0).astype(np.int64)

    # Keep canonical columns.
    keep_cols = ["BlockId", "y"]
    for c in ["Features", "TimeInterval", "Latency"]:
        if c in df.columns:
            keep_cols.append(c)
        elif f"{c}_tr" in df.columns:
            df[c] = df[f"{c}_tr"]
            keep_cols.append(c)

    count_cols = cfg["data"]["count_feature_cols"]
    for c in count_cols:
        if c in df.columns:
            keep_cols.append(c)
        elif f"{c}_occ" in df.columns:
            df[c] = df[f"{c}_occ"]
            keep_cols.append(c)
        else:
            df[c] = 0.0
            keep_cols.append(c)

    out = df[keep_cols].copy()

    # Missing handling.
    out["Features"] = out["Features"].fillna("")
    out["TimeInterval"] = out["TimeInterval"].fillna("")
    out["Latency"] = pd.to_numeric(out["Latency"], errors="coerce").fillna(0.0).astype(np.float32)
    for c in count_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).astype(np.float32)

    return out

