from __future__ import annotations

# Built-in modules for JSON handling, logging, OS paths, randomness, regex, and timestamps
import json
import logging
import os
import random
import re
import time

# Dataclass decorator for cleaner class definitions
from dataclasses import dataclass

# Object-oriented path handling
from pathlib import Path

# Type hints for readability and static checking
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Numerical computing
import numpy as np

# PyTorch library
import torch

# YAML config parsing
import yaml


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    """
    Load YAML config file and return as Python dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(*paths: str | os.PathLike) -> None:
    """
    Create directories if they do not already exist.
    Supports multiple paths at once.
    """
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    """
    Set random seed for reproducibility across:
    - Python random
    - NumPy
    - PyTorch CPU
    - PyTorch GPU
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Force deterministic CUDA behavior (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Return CUDA device if GPU available, otherwise CPU.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def now_str() -> str:
    """
    Current timestamp string used for logs/checkpoints.
    Example: 20260424_143522
    """
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def setup_logging(log_path: str | os.PathLike) -> logging.Logger:
    """
    Configure logger to output:
    1. Console logs
    2. File logs

    Returns logger instance.
    """
    logger = logging.getLogger("mm_loggraph_hdfs")

    logger.setLevel(logging.INFO)

    # Remove old handlers if rerun multiple times
    logger.handlers.clear()

    # Common log format
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    # Console output handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File output handler
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# Strings interpreted as anomaly labels
LABEL_POSITIVE = {"anomaly", "fail", "failure", "abnormal", "1", "true", "yes"}

# Strings interpreted as normal labels
LABEL_NEGATIVE = {"normal", "success", "0", "false", "no"}


def normalize_label_to_int(label: Any) -> int:
    """
    Convert many label formats into integer class labels:

    Normal  -> 0
    Anomaly -> 1

    Unknown values default to anomaly for safety.
    """
    if label is None:
        return 0

    s = str(label).strip().lower()

    if s in LABEL_NEGATIVE:
        return 0

    if s in LABEL_POSITIVE:
        return 1

    # Conservative fallback:
    # anything not explicitly normal becomes anomaly
    return 1


# Regex to extract event IDs like E5, E22 etc.
_EVENT_RE = re.compile(r"E(\d+)")


def parse_event_sequence(features_str: str | None) -> List[int]:
    """
    Parse event sequence strings like:

        "[E5,E22,E5,E11]"

    into integer list:

        [5, 22, 5, 11]
    """
    if not features_str:
        return []

    s = str(features_str).strip()

    # Extract all E<number> patterns robustly
    return [int(m.group(1)) for m in _EVENT_RE.finditer(s)]


def parse_float_list(list_str: str | None) -> List[float]:
    """
    Parse string list of floats like:

        "[0.0, 1.5, 2.3]"

    into:

        [0.0, 1.5, 2.3]

    Handles:
    - quotes
    - spaces
    - missing values
    - malformed strings
    """
    if not list_str:
        return []

    s = str(list_str).strip().strip('"').strip("'")
    s = s.strip()

    # If malformed, attempt regex number extraction
    if not (s.startswith("[") and s.endswith("]")):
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
    Pad or truncate token sequence to fixed max_len.

    Returns:
        padded_seq
        attention_mask

    attention_mask:
        1 = real token
        0 = padding
    """
    # Truncate if too long
    seq2 = list(seq[:max_len])

    # Mark existing tokens
    mask = [1] * len(seq2)

    # Pad if too short
    if len(seq2) < max_len:
        pad_n = max_len - len(seq2)

        seq2.extend([pad_value] * pad_n)
        mask.extend([0] * pad_n)

    return seq2, mask


def interval_stats(intervals: Sequence[float]) -> np.ndarray:
    """
    Compute summary statistics for time interval list.

    Returns:
        [mean, std, max, nonzero_count]
    """
    arr = np.asarray(intervals, dtype=np.float32)

    if arr.size == 0:
        return np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    nz = float(np.count_nonzero(arr))

    return np.asarray(
        [
            float(arr.mean()),
            float(arr.std(ddof=0)),
            float(arr.max()),
            nz,
        ],
        dtype=np.float32,
    )


@dataclass
class ArtifactPaths:
    """
    Stores all important output folders.
    """
    outputs_dir: Path
    artifacts_dir: Path
    logs_dir: Path
    metrics_dir: Path
    predictions_dir: Path
    processed_dir: Path

    @staticmethod
    def from_config(cfg: Dict[str, Any], base_dir: Path) -> "ArtifactPaths":
        """
        Build all project output paths from config.
        Also creates directories automatically.
        """
        out_dir = (base_dir / cfg["paths"]["outputs_dir"]).resolve()

        artifacts = (base_dir / cfg["paths"]["artifacts_dir"]).resolve()

        logs = (base_dir / cfg["paths"]["logs_dir"]).resolve()

        metrics = (base_dir / cfg["paths"]["metrics_dir"]).resolve()

        preds = (base_dir / cfg["paths"]["predictions_dir"]).resolve()

        # Processed cache directory
        processed = (out_dir / "processed").resolve()

        # Ensure folders exist
        ensure_dirs(out_dir, artifacts, logs, metrics, preds, processed)

        return ArtifactPaths(
            out_dir,
            artifacts,
            logs,
            metrics,
            preds,
            processed
        )


def save_json(path: str | os.PathLike, obj: Any) -> None:
    """
    Save Python object as formatted JSON file.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def load_json(path: str | os.PathLike) -> Any:
    """
    Load JSON file into Python object.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)