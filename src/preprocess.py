from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from .utils import interval_stats, pad_truncate, parse_event_sequence, parse_float_list, save_json


def _hash_config_for_cache(cfg: Dict[str, Any]) -> str:
    # Include only data/feature relevant fields.
    relevant = {
        "max_len": cfg["data"]["max_len"],
        "pad_token_id": cfg["data"]["pad_token_id"],
        "count_feature_cols": cfg["data"]["count_feature_cols"],
        "use_sequence": cfg["features"]["use_sequence"],
        "use_counts": cfg["features"]["use_counts"],
        "use_time_latency": cfg["features"]["use_time_latency"],
        "seed": cfg["project"]["seed"],
        "test_size": cfg["split"]["test_size"],
        "val_size": cfg["split"]["val_size"],
    }
    h = hashlib.sha256(repr(relevant).encode("utf-8")).hexdigest()
    return h[:16]


def build_features_arrays(
    df,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      seq_tokens: (N, L) int64
      seq_mask: (N, L) int64
      counts: (N, 29) float32
      time_feats: (N, 6) float32  [latency, log1p(latency), interval_mean, interval_std, interval_max, interval_nonzero]
      y: (N,) int64
      block_ids: (N,) object/str
    """
    N = len(df)
    L = int(cfg["data"]["max_len"])
    pad_id = int(cfg["data"]["pad_token_id"])
    count_cols = cfg["data"]["count_feature_cols"]

    seq_tokens = np.zeros((N, L), dtype=np.int64)
    seq_mask = np.zeros((N, L), dtype=np.int64)
    counts = df[count_cols].to_numpy(dtype=np.float32, copy=True)
    time_feats = np.zeros((N, 6), dtype=np.float32)
    y = df["y"].to_numpy(dtype=np.int64, copy=True)
    block_ids = df["BlockId"].astype(str).to_numpy()

    for i, (feat_s, ti_s, lat) in enumerate(zip(df["Features"], df["TimeInterval"], df["Latency"])):
        tokens = parse_event_sequence(feat_s)
        tokens, mask = pad_truncate(tokens, max_len=L, pad_value=pad_id)
        seq_tokens[i, :] = np.asarray(tokens, dtype=np.int64)
        seq_mask[i, :] = np.asarray(mask, dtype=np.int64)

        intervals = parse_float_list(ti_s)
        stats = interval_stats(intervals)  # 4 dims
        lat_f = float(lat) if lat is not None else 0.0
        time_feats[i, 0] = lat_f
        time_feats[i, 1] = np.log1p(max(lat_f, 0.0))
        time_feats[i, 2:] = stats

    return seq_tokens, seq_mask, counts, time_feats, y, block_ids


def fit_transform_scalers(
    counts_train: np.ndarray,
    time_train: np.ndarray,
    counts_all: np.ndarray,
    time_all: np.ndarray,
    artifacts_dir: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standardize counts and time features using scalers fit on TRAIN only.
    Saves:
      - counts_scaler.joblib
      - time_scaler.joblib
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    counts_scaler = StandardScaler()
    time_scaler = StandardScaler()

    counts_scaler.fit(counts_train)
    time_scaler.fit(time_train)

    joblib.dump(counts_scaler, artifacts_dir / "counts_scaler.joblib")
    joblib.dump(time_scaler, artifacts_dir / "time_scaler.joblib")

    counts_z = counts_scaler.transform(counts_all).astype(np.float32, copy=False)
    time_z = time_scaler.transform(time_all).astype(np.float32, copy=False)
    return counts_z, time_z


def load_scalers(artifacts_dir: Path):
    counts_scaler = joblib.load(artifacts_dir / "counts_scaler.joblib")
    time_scaler = joblib.load(artifacts_dir / "time_scaler.joblib")
    return counts_scaler, time_scaler


def maybe_build_cache(
    *,
    df,
    cfg: Dict[str, Any],
    base_dir: Path,
    processed_dir: Path,
    artifacts_dir: Path,
    split_indices: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """
    Builds (or reuses) a cached NPZ with processed arrays.
    The scalers are fit on train split only.

    Returns a manifest dict containing paths and shapes.
    """
    cache_npz = (base_dir / cfg["data"]["cache_npz"]).resolve()
    cache_manifest = (base_dir / cfg["data"]["cache_manifest"]).resolve()
    cache_npz.parent.mkdir(parents=True, exist_ok=True)

    cfg_hash = _hash_config_for_cache(cfg)
    manifest = {
        "cfg_hash": cfg_hash,
        "num_rows": int(len(df)),
        "max_len": int(cfg["data"]["max_len"]),
        "paths": {"cache_npz": str(cache_npz), "counts_scaler": str((artifacts_dir / "counts_scaler.joblib").resolve())},
    }

    if cache_npz.exists() and cache_manifest.exists():
        try:
            existing = joblib.load(cache_manifest) if str(cache_manifest).endswith(".joblib") else None
        except Exception:
            existing = None
        # Use JSON manifest (preferred)
        try:
            import json

            with open(cache_manifest, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            pass
        if isinstance(existing, dict) and existing.get("cfg_hash") == cfg_hash and existing.get("num_rows") == int(len(df)):
            return existing

    seq_tokens, seq_mask, counts, time_feats, y, block_ids = build_features_arrays(df, cfg)

    tr_idx = split_indices["train"]
    counts_z, time_z = fit_transform_scalers(
        counts_train=counts[tr_idx],
        time_train=time_feats[tr_idx],
        counts_all=counts,
        time_all=time_feats,
        artifacts_dir=artifacts_dir,
    )

    np.savez_compressed(
        cache_npz,
        seq_tokens=seq_tokens,
        seq_mask=seq_mask,
        counts=counts_z,
        time_feats=time_z,
        y=y,
        block_ids=block_ids,
    )

    # Save manifest JSON
    manifest.update(
        {
            "arrays": {
                "seq_tokens": list(seq_tokens.shape),
                "seq_mask": list(seq_mask.shape),
                "counts": list(counts_z.shape),
                "time_feats": list(time_z.shape),
                "y": list(y.shape),
                "block_ids": list(block_ids.shape),
            }
        }
    )
    save_json(cache_manifest, manifest)
    return manifest


def load_cache(cache_npz: Path) -> Dict[str, np.ndarray]:
    data = np.load(cache_npz, allow_pickle=True)
    return {k: data[k] for k in data.files}

