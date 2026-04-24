from __future__ import annotations

# Dataclass decorator for structured containers
from dataclasses import dataclass

# Path handling
from pathlib import Path

# Type hints
from typing import Any, Dict, List, Optional, Tuple

# Numerical computing
import numpy as np

# DataFrame operations
import pandas as pd

# Utility to normalize labels into binary integers
from .utils import normalize_label_to_int


@dataclass
class RawTables:
    """
    Stores all raw CSV tables after loading.

    labels     -> anomaly labels table
    occurrence -> event count features table
    traces     -> sequence/log trace table
    templates  -> event template mapping table
    """
    labels: pd.DataFrame
    occurrence: pd.DataFrame
    traces: pd.DataFrame
    templates: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    """
    Robust CSV reader.

    Uses:
    - C engine for speed
    - low_memory=False for mixed datatypes
    """
    return pd.read_csv(path, engine="c", low_memory=False)


def load_raw_tables(base_dir: Path, cfg: Dict[str, Any]) -> RawTables:
    """
    Load all raw input CSV files from configured paths.

    Returns:
        RawTables dataclass
    """

    # Resolve paths from config
    labels_p = (base_dir / cfg["data"]["anomaly_label_csv"]).resolve()
    occ_p = (base_dir / cfg["data"]["occurrence_csv"]).resolve()
    traces_p = (base_dir / cfg["data"]["traces_csv"]).resolve()
    templ_p = (base_dir / cfg["data"]["templates_csv"]).resolve()

    # Read CSV files
    labels = _read_csv(labels_p)
    occurrence = _read_csv(occ_p)
    traces = _read_csv(traces_p)
    templates = _read_csv(templ_p)

    # ---------------- Normalize Labels ----------------
    # Convert textual labels like:
    # Normal / Anomaly / 0 / 1
    # into integer:
    # 0 = normal
    # 1 = anomaly

    if "Label" in labels.columns:
        labels["y"] = labels["Label"].map(
            normalize_label_to_int
        ).astype(np.int64)

    if "Label" in occurrence.columns:
        occurrence["y"] = occurrence["Label"].map(
            normalize_label_to_int
        ).astype(np.int64)

    if "Label" in traces.columns:
        traces["y"] = traces["Label"].map(
            normalize_label_to_int
        ).astype(np.int64)

    return RawTables(
        labels=labels,
        occurrence=occurrence,
        traces=traces,
        templates=templates
    )


def merge_by_block_id(raw: RawTables, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Merge all useful tables using HDFS BlockId.

    Combines:
        - traces
        - occurrence counts
        - labels

    Label priority:
        anomaly_label.csv > traces label > occurrence label

    Returns:
        Clean merged DataFrame
    """

    # Work on copies (avoid mutating original tables)
    labels = raw.labels.copy()
    occurrence = raw.occurrence.copy()
    traces = raw.traces.copy()

    # ---------------- Remove Duplicate BlockIds ----------------
    # Keep first occurrence only
    labels = labels.drop_duplicates(
        subset=["BlockId"],
        keep="first"
    )

    occurrence = occurrence.drop_duplicates(
        subset=["BlockId"],
        keep="first"
    )

    traces = traces.drop_duplicates(
        subset=["BlockId"],
        keep="first"
    )

    # ---------------- Merge Trace + Count Tables ----------------
    df = pd.merge(
        traces,
        occurrence,
        on="BlockId",
        how="outer",
        suffixes=("_tr", "_occ")
    )

    # Merge labels
    df = pd.merge(
        df,
        labels[["BlockId", "y"]],
        on="BlockId",
        how="left",
        suffixes=("", "_lbl")
    )

    # ---------------- Final Label Selection ----------------
    # Use best available label source

    y = df["y"]

    # If missing in label table, use trace label
    y = y.fillna(df.get("y_tr"))

    # If still missing, use occurrence label
    y = y.fillna(df.get("y_occ"))

    # Remaining unknown labels treated as normal
    df["y"] = y.fillna(0).astype(np.int64)

    # ---------------- Select Final Columns ----------------
    keep_cols = ["BlockId", "y"]

    # Canonical sequence/time columns
    for c in ["Features", "TimeInterval", "Latency"]:

        if c in df.columns:
            keep_cols.append(c)

        elif f"{c}_tr" in df.columns:
            # Use trace version if renamed during merge
            df[c] = df[f"{c}_tr"]
            keep_cols.append(c)

    # Count feature columns (E1...E29 etc.)
    count_cols = cfg["data"]["count_feature_cols"]

    for c in count_cols:

        if c in df.columns:
            keep_cols.append(c)

        elif f"{c}_occ" in df.columns:
            # Use occurrence version if renamed
            df[c] = df[f"{c}_occ"]
            keep_cols.append(c)

        else:
            # Missing count feature -> fill zero
            df[c] = 0.0
            keep_cols.append(c)

    # Final selected dataframe
    out = df[keep_cols].copy()

    # ---------------- Missing Value Handling ----------------

    # Missing event sequence -> empty string
    out["Features"] = out["Features"].fillna("")

    # Missing time intervals -> empty string
    out["TimeInterval"] = out["TimeInterval"].fillna("")

    # Convert latency to numeric
    out["Latency"] = pd.to_numeric(
        out["Latency"],
        errors="coerce"
    ).fillna(0.0).astype(np.float32)

    # Convert count columns to numeric
    for c in count_cols:
        out[c] = pd.to_numeric(
            out[c],
            errors="coerce"
        ).fillna(0.0).astype(np.float32)

    return out