from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data_loader import load_raw_tables, merge_by_block_id
from .dataset import HDFSMultiModalDataset, SplitData
from .model import MultiModalLogGraphModel
from .preprocess import load_cache, maybe_build_cache
from .utils import ArtifactPaths, get_device, now_str, save_json, set_global_seed
from .evaluate import evaluate_model

def build_splits(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """
    Splits the dataset based on unique log patterns to prevent identical sequences
    from appearing in both train and test splits (data leakage).
    """
    # Group by unique features to get unique patterns and their labels
    # If a pattern is ever anomalous, we consider the pattern anomalous for stratification
    unique_df = df.groupby("Features")["y"].max().reset_index()

    test_size = float(cfg["split"]["test_size"])
    val_size = float(cfg["split"]["val_size"])
    seed = int(cfg["project"]["seed"])

    # Split unique patterns into (train+val) and test, stratifying by label
    train_val_patterns, test_patterns = train_test_split(
        unique_df["Features"],
        test_size=test_size,
        random_state=seed,
        stratify=unique_df["y"]
    )

    # Calculate validation size relative to the train_val set
    relative_val_size = val_size / (1.0 - test_size) if test_size < 1.0 else val_size
    train_val_labels = unique_df.set_index("Features").loc[train_val_patterns, "y"]

    train_patterns, val_patterns = train_test_split(
        train_val_patterns,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val_labels
    )

    # Map the split patterns back to the original dataframe indices
    train_idx = df.index[df["Features"].isin(train_patterns)].to_numpy()
    val_idx   = df.index[df["Features"].isin(val_patterns)].to_numpy()
    test_idx  = df.index[df["Features"].isin(test_patterns)].to_numpy()

    return {"train": train_idx, "val": val_idx, "test": test_idx}

def _make_loader(
    split: SplitData,
    cfg: Dict[str, Any],
    *,
    shuffle: bool,
) -> DataLoader:
    ds = HDFSMultiModalDataset(
        split,
        use_sequence=bool(cfg["features"]["use_sequence"]),
        use_counts=bool(cfg["features"]["use_counts"]),
        use_time_latency=bool(cfg["features"]["use_time_latency"]),
    )
    return DataLoader(
        ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=bool(cfg["train"]["pin_memory"]) and torch.cuda.is_available(),
        drop_last=False,
    )


class EarlyStopper:
    def __init__(self, patience: int, mode: str = "max", min_delta: float = 0.0) -> None:
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best: Optional[float] = None
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False

        improved = (value > self.best + self.min_delta) if self.mode == "max" else (value < self.best - self.min_delta)
        if improved:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def train(cfg: Dict[str, Any], *, base_dir: Path, artifacts: ArtifactPaths, logger) -> Path:
    set_global_seed(int(cfg["project"]["seed"]))
    device = get_device()
    logger.info(f"Device: {device}")

    raw = load_raw_tables(base_dir, cfg)
    df = merge_by_block_id(raw, cfg)
    splits = build_splits(df, cfg)

    # Build cache + scalers (fit on train only).
    maybe_build_cache(
        df=df,
        cfg=cfg,
        base_dir=base_dir,
        processed_dir=artifacts.processed_dir,
        artifacts_dir=artifacts.artifacts_dir,
        split_indices=splits,
    )
    cache_npz = (base_dir / cfg["data"]["cache_npz"]).resolve()
    cached = load_cache(cache_npz)

    def to_split(indices: np.ndarray) -> SplitData:
        return SplitData(
            seq_tokens=cached["seq_tokens"][indices],
            seq_mask=cached["seq_mask"][indices],
            counts=cached["counts"][indices],
            time_feats=cached["time_feats"][indices],
            y=cached["y"][indices],
            block_ids=cached["block_ids"][indices],
        )

    tr = to_split(splits["train"])
    va = to_split(splits["val"])
    te = to_split(splits["test"])

    # Persist split ids for reproducibility + inference.
    save_json(
        artifacts.artifacts_dir / "splits.json",
        {k: splits[k].tolist() for k in splits},
    )
    np.save(artifacts.artifacts_dir / "block_ids.npy", cached["block_ids"])

    train_loader = _make_loader(tr, cfg, shuffle=True)
    val_loader = _make_loader(va, cfg, shuffle=False)

    model = MultiModalLogGraphModel(cfg).to(device)

    # Loss with optional class balancing
    if str(cfg["train"].get("class_weight", "balanced")).lower() == "balanced":
        classes = np.array([0, 1], dtype=np.int64)
        cw = compute_class_weight(class_weight="balanced", classes=classes, y=tr.y)
        weight = torch.tensor(cw, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight)
        logger.info(f"Using class weights: {cw.tolist()}")
    else:
        criterion = nn.CrossEntropyLoss()

    optim = AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    sched_cfg = cfg["train"]["scheduler"]
    scheduler = None
    if str(sched_cfg.get("name", "plateau")).lower() == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="max", factor=float(sched_cfg["factor"]), patience=int(sched_cfg["patience"]), min_lr=float(sched_cfg["min_lr"])
        )
    elif str(sched_cfg.get("name", "none")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=int(cfg["train"]["epochs"]))

    amp_enabled = bool(cfg["train"].get("amp", True)) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    es_cfg = cfg["train"]["early_stopping"]
    early = EarlyStopper(
        patience=int(es_cfg["patience"]),
        mode=str(es_cfg.get("mode", "max")).lower(),
        min_delta=float(es_cfg.get("min_delta", 0.0)),
    ) if bool(es_cfg.get("enabled", True)) else None

    run_id = now_str()
    best_path = artifacts.artifacts_dir / f"best_{run_id}.pt"
    best_metric = -1e9

    logger.info(f"Train size: {len(tr.y)} | Val size: {len(va.y)} | Test size: {len(te.y)}")
    logger.info(f"Graph branch enabled: {getattr(model, 'graph_enabled', False)}")

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)
        for batch in pbar:
            y = batch["y"].to(device, non_blocking=True)

            for k in ("seq_tokens", "seq_mask", "counts", "time_feats"):
                if k in batch:
                    batch[k] = batch[k].to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(batch)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            if float(cfg["train"]["grad_clip_norm"]) > 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip_norm"]))
            scaler.step(optim)
            scaler.update()

            losses.append(float(loss.item()))
            pbar.set_postfix(loss=f"{np.mean(losses):.4f}", lr=f"{optim.param_groups[0]['lr']:.2e}")

        # Validate
        val_metrics = evaluate_model(model, val_loader, device=device, threshold=cfg["eval"].get("threshold", None))
        val_f1 = float(val_metrics["f1"])
        logger.info(
            f"Epoch {epoch:02d} | train_loss={np.mean(losses):.4f} | val_f1={val_f1:.4f} | val_auc={val_metrics.get('roc_auc', float('nan')):.4f}"
        )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_f1)
            else:
                scheduler.step()

        if val_f1 > best_metric:
            best_metric = val_f1
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "cfg": cfg,
                    "run_id": run_id,
                    "best_val_f1": best_metric,
                },
                best_path,
            )

        if early is not None and early.step(val_f1):
            logger.info(f"Early stopping at epoch {epoch} (best val metric={early.best:.4f})")
            break

    logger.info(f"Best checkpoint: {best_path} (val_f1={best_metric:.4f})")
    return best_path

