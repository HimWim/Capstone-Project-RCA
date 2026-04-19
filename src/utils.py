from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(*paths: str | os.PathLike) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def setup_logging(log_path: str | os.PathLike) -> logging.Logger:
    logger = logging.getLogger("mm_loggraph_hdfs")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


LABEL_POSITIVE = {"anomaly", "fail", "failure", "abnormal", "1", "true", "yes"}
LABEL_NEGATIVE = {"normal", "success", "0", "false", "no"}


def normalize_label_to_int(label: Any) -> int:
    if label is None:
        return 0
    s = str(label).strip().lower()
    if s in LABEL_NEGATIVE:
        return 0
    if s in LABEL_POSITIVE:
        return 1
    # Fall back: anything not explicitly normal is considered anomaly for safety.
    return 1


_EVENT_RE = re.compile(r"E(\d+)")


def parse_event_sequence(features_str: str | None) -> List[int]:
    """
    Parse event token list from strings like:
      "[E5,E22,E5,E11]" or '"[E5,E22,...]"'
    Returns a list of int event ids (e.g., [5,22,5,11]).
    """
    if not features_str:
        return []
    s = str(features_str).strip()
    # Extract E<number> robustly, ignoring brackets/quotes/spaces.
    return [int(m.group(1)) for m in _EVENT_RE.finditer(s)]


def parse_float_list(list_str: str | None) -> List[float]:
    """
    Parse float list from strings like:
      "[0.0, 1.0, 0.0, 2.0]"
    Robust to quotes/spaces and missing values.
    """
    if not list_str:
        return []
    s = str(list_str).strip().strip('"').strip("'")
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")):
        # Best effort: find numbers.
        nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", s)
        return [float(x) for x in nums]
    inner = s[1:-1].strip()
    if inner == "":
        return []
    parts = inner.split(",")
    out: List[float] = []
    for p in parts:
        p2 = p.strip()
        if p2 == "" or p2.lower() == "nan":
            out.append(0.0)
        else:
            try:
                out.append(float(p2))
            except ValueError:
                out.append(0.0)
    return out


def pad_truncate(seq: Sequence[int], max_len: int, pad_value: int = 0) -> Tuple[List[int], List[int]]:
    """
    Returns (padded_seq, attention_mask) where attention_mask=1 for real tokens.
    """
    seq2 = list(seq[:max_len])
    mask = [1] * len(seq2)
    if len(seq2) < max_len:
        pad_n = max_len - len(seq2)
        seq2.extend([pad_value] * pad_n)
        mask.extend([0] * pad_n)
    return seq2, mask


def interval_stats(intervals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(intervals, dtype=np.float32)
    if arr.size == 0:
        return np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    nz = float(np.count_nonzero(arr))
    return np.asarray(
        [float(arr.mean()), float(arr.std(ddof=0)), float(arr.max()), nz],
        dtype=np.float32,
    )


@dataclass
class ArtifactPaths:
    outputs_dir: Path
    artifacts_dir: Path
    logs_dir: Path
    metrics_dir: Path
    predictions_dir: Path
    processed_dir: Path

    @staticmethod
    def from_config(cfg: Dict[str, Any], base_dir: Path) -> "ArtifactPaths":
        out_dir = (base_dir / cfg["paths"]["outputs_dir"]).resolve()
        artifacts = (base_dir / cfg["paths"]["artifacts_dir"]).resolve()
        logs = (base_dir / cfg["paths"]["logs_dir"]).resolve()
        metrics = (base_dir / cfg["paths"]["metrics_dir"]).resolve()
        preds = (base_dir / cfg["paths"]["predictions_dir"]).resolve()
        processed = (out_dir / "processed").resolve()
        ensure_dirs(out_dir, artifacts, logs, metrics, preds, processed)
        return ArtifactPaths(out_dir, artifacts, logs, metrics, preds, processed)


def save_json(path: str | os.PathLike, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

