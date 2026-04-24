from __future__ import annotations

# Math utilities (not heavily used here but imported)
import math

# Convert dataclass to dictionary if needed
from dataclasses import asdict

# Path handling
from pathlib import Path

# Type hints
from typing import Any, Dict, Optional, Tuple

# Numerical operations
import numpy as np

# DataFrame handling
import pandas as pd

# PyTorch
import torch
import torch.nn as nn

# Dataset split utility
from sklearn.model_selection import train_test_split

# Compute class weights for imbalance handling
from sklearn.utils.class_weight import compute_class_weight

# Optimizer
from torch.optim import AdamW

# Batch loading
from torch.utils.data import DataLoader

# Progress bar
from tqdm import tqdm

# Load and merge raw HDFS data
from .data_loader import load_raw_tables, merge_by_block_id

# Dataset object + structured split container
from .dataset import HDFSMultiModalDataset, SplitData

# Main multimodal anomaly detection model
from .model import MultiModalLogGraphModel

# Feature cache utilities
from .preprocess import load_cache, maybe_build_cache

# Common utilities
from .utils import ArtifactPaths, get_device, now_str, save_json, set_global_seed

# Validation metrics
from .evaluate import evaluate_model


def build_splits(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """
    Create train / validation / test splits.

    IMPORTANT:
    Splitting is done based on unique log patterns ("Features")
    instead of raw rows.

    This prevents identical sequences appearing in both train/test,
    which would cause data leakage and inflated metrics.
    """

    # Group by unique event sequence pattern.
    # If any sample with same pattern is anomaly,
    # mark the whole pattern as anomaly for stratification.
    unique_df = df.groupby("Features")["y"].max().reset_index()

    # Read split config
    test_size = float(cfg["split"]["test_size"])
    val_size = float(cfg["split"]["val_size"])
    seed = int(cfg["project"]["seed"])

    # First split:
    # unique patterns -> train+val and test
    train_val_patterns, test_patterns = train_test_split(
        unique_df["Features"],
        test_size=test_size,
        random_state=seed,
        stratify=unique_df["y"]
    )

    # Validation size relative to remaining train_val data
    relative_val_size = val_size / (1.0 - test_size) if test_size < 1.0 else val_size

    # Labels of train_val patterns (used for stratified val split)
    train_val_labels = unique_df.set_index("Features").loc[train_val_patterns, "y"]

    # Second split:
    # train_val -> train and val
    train_patterns, val_patterns = train_test_split(
        train_val_patterns,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val_labels
    )

    # Convert selected patterns back into original row indices
    train_idx = df.index[df["Features"].isin(train_patterns)].to_numpy()
    val_idx   = df.index[df["Features"].isin(val_patterns)].to_numpy()
    test_idx  = df.index[df["Features"].isin(test_patterns)].to_numpy()

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx
    }


def _make_loader(
    split: SplitData,
    cfg: Dict[str, Any],
    *,
    shuffle: bool,
) -> DataLoader:
    """
    Build PyTorch DataLoader from SplitData.
    """

    # Wrap arrays into dataset object
    ds = HDFSMultiModalDataset(
        split,
        use_sequence=bool(cfg["features"]["use_sequence"]),
        use_counts=bool(cfg["features"]["use_counts"]),
        use_time_latency=bool(cfg["features"]["use_time_latency"]),
    )

    # Create batch loader
    return DataLoader(
        ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=shuffle,                 # Shuffle only for training
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=bool(cfg["train"]["pin_memory"]) and torch.cuda.is_available(),
        drop_last=False,
    )


class EarlyStopper:
    """
    Stop training if validation metric stops improving.
    """

    def __init__(self, patience: int, mode: str = "max", min_delta: float = 0.0) -> None:
        self.patience = patience          # epochs to wait
        self.mode = mode                  # max or min metric
        self.min_delta = min_delta        # minimum improvement needed
        self.best: Optional[float] = None
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """
        Returns True if training should stop.
        """

        # First metric seen
        if self.best is None:
            self.best = value
            return False

        # Improvement logic
        improved = (
            (value > self.best + self.min_delta)
            if self.mode == "max"
            else
            (value < self.best - self.min_delta)
        )

        if improved:
            self.best = value
            self.bad_epochs = 0
            return False

        self.bad_epochs += 1

        # Stop if patience exceeded
        return self.bad_epochs >= self.patience


def train(cfg: Dict[str, Any], *, base_dir: Path, artifacts: ArtifactPaths, logger) -> Path:
    """
    Full training pipeline.

    Steps:
    1. Load raw data
    2. Build leakage-safe splits
    3. Build feature cache
    4. Train model
    5. Validate each epoch
    6. Save best checkpoint
    """

    # Reproducibility
    set_global_seed(int(cfg["project"]["seed"]))

    # CPU / GPU selection
    device = get_device()
    logger.info(f"Device: {device}")

    # ---------------- Load Dataset ----------------
    raw = load_raw_tables(base_dir, cfg)

    # Merge all sources into one dataframe
    df = merge_by_block_id(raw, cfg)

    # Safe train/val/test split
    splits = build_splits(df, cfg)

    # ---------------- Build Cache ----------------
    # Generates processed numpy arrays and fits scalers on train only
    maybe_build_cache(
        df=df,
        cfg=cfg,
        base_dir=base_dir,
        processed_dir=artifacts.processed_dir,
        artifacts_dir=artifacts.artifacts_dir,
        split_indices=splits,
    )

    # Load processed arrays
    cache_npz = (base_dir / cfg["data"]["cache_npz"]).resolve()
    cached = load_cache(cache_npz)

    # Helper function to extract one split
    def to_split(indices: np.ndarray) -> SplitData:
        return SplitData(
            seq_tokens=cached["seq_tokens"][indices],
            seq_mask=cached["seq_mask"][indices],
            counts=cached["counts"][indices],
            time_feats=cached["time_feats"][indices],
            y=cached["y"][indices],
            block_ids=cached["block_ids"][indices],
        )

    # Build train / val / test datasets
    tr = to_split(splits["train"])
    va = to_split(splits["val"])
    te = to_split(splits["test"])

    # Save split indices for reproducibility
    save_json(
        artifacts.artifacts_dir / "splits.json",
        {k: splits[k].tolist() for k in splits},
    )

    # Save BlockIds
    np.save(artifacts.artifacts_dir / "block_ids.npy", cached["block_ids"])

    # Create dataloaders
    train_loader = _make_loader(tr, cfg, shuffle=True)
    val_loader = _make_loader(va, cfg, shuffle=False)

    # ---------------- Build Model ----------------
    model = MultiModalLogGraphModel(cfg).to(device)

    # ---------------- Loss Function ----------------
    # Handle class imbalance if requested
    if str(cfg["train"].get("class_weight", "balanced")).lower() == "balanced":
        classes = np.array([0, 1], dtype=np.int64)

        cw = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=tr.y
        )

        weight = torch.tensor(cw, dtype=torch.float32, device=device)

        criterion = nn.CrossEntropyLoss(weight=weight)

        logger.info(f"Using class weights: {cw.tolist()}")

    else:
        criterion = nn.CrossEntropyLoss()

    # ---------------- Optimizer ----------------
    optim = AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    # ---------------- Scheduler ----------------
    sched_cfg = cfg["train"]["scheduler"]
    scheduler = None

    if str(sched_cfg.get("name", "plateau")).lower() == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim,
            mode="max",
            factor=float(sched_cfg["factor"]),
            patience=int(sched_cfg["patience"]),
            min_lr=float(sched_cfg["min_lr"])
        )

    elif str(sched_cfg.get("name", "none")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim,
            T_max=int(cfg["train"]["epochs"])
        )

    # Mixed precision if GPU available
    amp_enabled = bool(cfg["train"].get("amp", True)) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    # ---------------- Early Stopping ----------------
    es_cfg = cfg["train"]["early_stopping"]

    early = EarlyStopper(
        patience=int(es_cfg["patience"]),
        mode=str(es_cfg.get("mode", "max")).lower(),
        min_delta=float(es_cfg.get("min_delta", 0.0)),
    ) if bool(es_cfg.get("enabled", True)) else None

    # Run ID for checkpoint naming
    run_id = now_str()

    best_path = artifacts.artifacts_dir / f"best_{run_id}.pt"

    best_metric = -1e9

    logger.info(
        f"Train size: {len(tr.y)} | "
        f"Val size: {len(va.y)} | "
        f"Test size: {len(te.y)}"
    )

    logger.info(f"Graph branch enabled: {getattr(model, 'graph_enabled', False)}")

    # ================= TRAIN LOOP =================
    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):

        model.train()

        losses = []

        pbar = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)

        for batch in pbar:

            # True labels
            y = batch["y"].to(device, non_blocking=True)

            # Move feature tensors to device
            for k in ("seq_tokens", "seq_mask", "counts", "time_feats"):
                if k in batch:
                    batch[k] = batch[k].to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)

            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(batch)
                loss = criterion(logits, y)

            # Backpropagation
            scaler.scale(loss).backward()

            # Optional gradient clipping
            if float(cfg["train"]["grad_clip_norm"]) > 0:
                scaler.unscale_(optim)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(cfg["train"]["grad_clip_norm"])
                )

            scaler.step(optim)
            scaler.update()

            losses.append(float(loss.item()))

            # Update progress bar
            pbar.set_postfix(
                loss=f"{np.mean(losses):.4f}",
                lr=f"{optim.param_groups[0]['lr']:.2e}"
            )

        # ---------------- Validation ----------------
        val_metrics = evaluate_model(
            model,
            val_loader,
            device=device,
            threshold=cfg["eval"].get("threshold", None)
        )

        val_f1 = float(val_metrics["f1"])

        logger.info(
            f"Epoch {epoch:02d} | "
            f"train_loss={np.mean(losses):.4f} | "
            f"val_f1={val_f1:.4f} | "
            f"val_auc={val_metrics.get('roc_auc', float('nan')):.4f}"
        )

        # Step scheduler
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_f1)
            else:
                scheduler.step()

        # Save best model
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

        # Check early stopping
        if early is not None and early.step(val_f1):
            logger.info(
                f"Early stopping at epoch {epoch} "
                f"(best val metric={early.best:.4f})"
            )
            break

    logger.info(f"Best checkpoint: {best_path} (val_f1={best_metric:.4f})")

    return best_path