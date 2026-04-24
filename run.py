from __future__ import annotations

# Used for command-line argument parsing
import argparse

# Path handling for files/directories
from pathlib import Path

# Type hints for better readability
from typing import Any, Dict, Optional

# Numerical operations
import numpy as np

# PyTorch core library
import torch

# Utility for batching dataset samples
from torch.utils.data import DataLoader

# Load raw CSV files and merge them into one dataframe
from src.data_loader import load_raw_tables, merge_by_block_id

# Dataset wrapper and container for split arrays
from src.dataset import HDFSMultiModalDataset, SplitData

# Evaluation utilities: metrics, ablation study, robustness testing, plots
from src.evaluate import evaluate_model, modality_ablation_f1, noise_test_f1, save_eval_artifacts

# Inference utilities and checkpoint loading
from src.inference import infer_by_block_id, load_checkpoint

# Feature cache creation/loading
from src.preprocess import load_cache, maybe_build_cache

# Training pipeline and split creation
from src.train import build_splits, train as train_main

# Common utility functions
from src.utils import ArtifactPaths, get_device, load_config, now_str, save_json, set_global_seed, setup_logging


def _make_loader(split: SplitData, cfg: Dict[str, Any], *, shuffle: bool) -> DataLoader:
    """
    Create a PyTorch DataLoader from SplitData.

    split  -> contains arrays for one split (train/val/test)
    cfg    -> config dictionary
    shuffle-> True for training, False for eval/inference
    """

    # Create custom multimodal dataset
    ds = HDFSMultiModalDataset(
        split,
        use_sequence=bool(cfg["features"]["use_sequence"]),
        use_counts=bool(cfg["features"]["use_counts"]),
        use_time_latency=bool(cfg["features"]["use_time_latency"]),
    )

    # Return batched loader
    return DataLoader(
        ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=bool(cfg["train"]["pin_memory"]) and torch.cuda.is_available(),
        drop_last=False,
    )


def _ensure_cache_and_splits(base_dir: Path, cfg: Dict[str, Any], artifacts: ArtifactPaths, logger):
    """
    Ensure that:
    1. Raw data is loaded and merged
    2. Train/val/test splits exist
    3. Processed cache (.npz) exists

    Returns:
        cached arrays, split indices
    """

    # Load CSV tables
    raw = load_raw_tables(base_dir, cfg)

    # Merge into final dataframe
    df = merge_by_block_id(raw, cfg)

    # Path of saved split file
    splits_path = artifacts.artifacts_dir / "splits.json"

    # Load existing split if available
    if splits_path.exists():
        splits = _load_splits_json(splits_path)
    else:
        # Otherwise create new split
        splits = build_splits(df["y"].to_numpy(dtype=np.int64), cfg)

        # Save for reproducibility
        save_json(splits_path, {k: splits[k].tolist() for k in splits})

    # Build feature cache if missing/outdated
    maybe_build_cache(
        df=df,
        cfg=cfg,
        base_dir=base_dir,
        processed_dir=artifacts.processed_dir,
        artifacts_dir=artifacts.artifacts_dir,
        split_indices=splits,
    )

    # Load cached numpy arrays
    cache_npz = (base_dir / cfg["data"]["cache_npz"]).resolve()
    cached = load_cache(cache_npz)

    return cached, splits


def _load_splits_json(path: Path) -> Dict[str, np.ndarray]:
    """
    Load split indices from JSON file.
    Converts list -> numpy arrays.
    """
    import json

    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    return {k: np.asarray(v, dtype=np.int64) for k, v in d.items()}


def cmd_train(cfg: Dict[str, Any], *, base_dir: Path, artifacts: ArtifactPaths, logger) -> None:
    """
    Run training pipeline.
    """

    ckpt_path = train_main(cfg, base_dir=base_dir, artifacts=artifacts, logger=logger)

    logger.info(f"Training done. Best checkpoint saved to: {ckpt_path}")


def cmd_eval(cfg: Dict[str, Any], *, base_dir: Path, artifacts: ArtifactPaths, logger, checkpoint: Optional[str]) -> None:
    """
    Evaluate trained model on test set.
    Also saves:
        - confusion matrix
        - ROC curve
        - PR curve
        - metrics json
        - modality ablation
    """

    # Ensure cache and split files exist
    cached, splits = _ensure_cache_and_splits(base_dir, cfg, artifacts, logger)

    device = get_device()

    # ---------------- Select Checkpoint ----------------
    if checkpoint is not None:
        ckpt_path = Path(checkpoint).resolve()
    else:
        # Automatically choose latest best model
        cands = sorted(artifacts.artifacts_dir.glob("best_*.pt"))

        if not cands:
            raise FileNotFoundError(f"No checkpoint found under {artifacts.artifacts_dir}. Run train first.")

        ckpt_path = cands[-1]

    # Load model
    model, cfg_from_ckpt = load_checkpoint(ckpt_path, device=device)

    cfg_used = cfg_from_ckpt

    # ---------------- Prepare Test Split ----------------
    te_idx = splits["test"]

    te = SplitData(
        seq_tokens=cached["seq_tokens"][te_idx],
        seq_mask=cached["seq_mask"][te_idx],
        counts=cached["counts"][te_idx],
        time_feats=cached["time_feats"][te_idx],
        y=cached["y"][te_idx],
        block_ids=cached["block_ids"][te_idx],
    )

    test_loader = _make_loader(te, cfg_used, shuffle=False)

    # ---------------- Evaluate ----------------
    metrics = evaluate_model(model, test_loader, device=device, threshold=cfg_used["eval"].get("threshold", None))

    prefix = f"test_{now_str()}"

    # Save graphs/artifacts
    plot_metrics = save_eval_artifacts(
        y_true=metrics["y_true"],
        y_pred=metrics["y_pred"],
        y_prob=metrics["y_prob"],
        out_dir=artifacts.metrics_dir,
        prefix=prefix,
    )

    # Keep only summary values
    summary = {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision")}

    summary.update(plot_metrics)

    # ---------------- Modality Ablation ----------------
    # Check importance of sequence / counts / time branches
    ablations = {}

    try:
        base_f1 = float(summary["f1"])

        for name in ["sequence", "counts", "time"]:
            ab_f1 = modality_ablation_f1(model=model, loader=test_loader, device=device, ablate=name)

            ablations[name] = {
                "f1": ab_f1,
                "delta": float(base_f1 - ab_f1)
            }

        summary["modality_ablation"] = ablations

    except Exception:
        summary["modality_ablation"] = None

    # Save metrics json
    save_json(artifacts.metrics_dir / f"{prefix}_metrics.json", summary)

    logger.info(f"Test metrics saved under: {artifacts.metrics_dir}")
    logger.info(f"Test summary: {summary}")


def cmd_infer(cfg: Dict[str, Any], *, base_dir: Path, artifacts: ArtifactPaths, logger, sample_id: str, checkpoint: Optional[str]) -> None:
    """
    Predict anomaly for one BlockId.
    """

    # Select checkpoint
    if checkpoint is not None:
        ckpt_path = Path(checkpoint).resolve()
    else:
        cands = sorted(artifacts.artifacts_dir.glob("best_*.pt"))

        if not cands:
            raise FileNotFoundError(f"No checkpoint found under {artifacts.artifacts_dir}. Run train first.")

        ckpt_path = cands[-1]

    # Output file path
    out_path = artifacts.predictions_dir / f"infer_{sample_id}.json"

    # Run inference
    pred = infer_by_block_id(
        base_dir=base_dir,
        cfg=cfg,
        checkpoint_path=ckpt_path,
        block_id=sample_id,
        out_path=out_path
    )

    logger.info(f"Inference saved to: {out_path}")
    logger.info(f"Prediction: {pred}")


def cmd_noise_test(cfg: Dict[str, Any], *, base_dir: Path, artifacts: ArtifactPaths, logger, checkpoint: Optional[str]) -> None:
    """
    Evaluate model robustness under noisy/corrupted logs.
    Tests:
        - loss      (remove events)
        - dup       (duplicate events)
        - disorder  (shuffle local order)
    """

    cached, splits = _ensure_cache_and_splits(base_dir, cfg, artifacts, logger)

    device = get_device()

    # Select checkpoint
    if checkpoint is not None:
        ckpt_path = Path(checkpoint).resolve()
    else:
        cands = sorted(artifacts.artifacts_dir.glob("best_*.pt"))

        if not cands:
            raise FileNotFoundError(f"No checkpoint found under {artifacts.artifacts_dir}. Run train first.")

        ckpt_path = cands[-1]

    # Load model
    model, cfg_from_ckpt = load_checkpoint(ckpt_path, device=device)

    cfg_used = cfg_from_ckpt

    # Prepare test split
    te_idx = splits["test"]

    te = SplitData(
        seq_tokens=cached["seq_tokens"][te_idx],
        seq_mask=cached["seq_mask"][te_idx],
        counts=cached["counts"][te_idx],
        time_feats=cached["time_feats"][te_idx],
        y=cached["y"][te_idx],
        block_ids=cached["block_ids"][te_idx],
    )

    test_loader = _make_loader(te, cfg_used, shuffle=False)

    # Noise settings
    levels = [float(x) for x in cfg_used["noise_test"]["corruption_levels"]]

    pad_id = int(cfg_used["data"]["pad_token_id"])

    disorder_window = float(cfg_used["noise_test"].get("disorder_window", 0.25))

    seed = int(cfg_used["project"]["seed"])

    results = {}

    # Random event deletion
    if bool(cfg_used["noise_test"].get("random_log_loss", True)):
        results.update(
            noise_test_f1(
                model=model,
                loader=test_loader,
                device=device,
                corruption="loss",
                levels=levels,
                pad_token_id=pad_id,
                disorder_window=disorder_window,
                seed=seed,
            )
        )

    # Event duplication
    if bool(cfg_used["noise_test"].get("log_duplication", True)):
        results.update(
            noise_test_f1(
                model=model,
                loader=test_loader,
                device=device,
                corruption="dup",
                levels=levels,
                pad_token_id=pad_id,
                disorder_window=disorder_window,
                seed=seed + 1,
            )
        )

    # Sequence disorder
    if bool(cfg_used["noise_test"].get("sequence_disorder", True)):
        results.update(
            noise_test_f1(
                model=model,
                loader=test_loader,
                device=device,
                corruption="disorder",
                levels=levels,
                pad_token_id=pad_id,
                disorder_window=disorder_window,
                seed=seed + 2,
            )
        )

    prefix = f"noise_{now_str()}"

    # Save results
    save_json(artifacts.metrics_dir / f"{prefix}_noise_results.json", results)

    logger.info(f"Noise robustness results saved to: {artifacts.metrics_dir / f'{prefix}_noise_results.json'}")
    logger.info(f"Noise results: {results}")


def main() -> None:
    """
    Main entry point of project.
    Supports:
        train
        eval
        infer
        noise_test
    """

    parser = argparse.ArgumentParser(description="MultiModal LogGraph-HDFS runner")

    parser.add_argument("--mode", type=str, required=True, choices=["train", "eval", "infer", "noise_test"])

    parser.add_argument("--config", type=str, default="config.yaml")

    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint .pt (optional)")

    parser.add_argument("--sample_id", type=str, default=None, help="BlockId for inference (infer mode)")

    args = parser.parse_args()

    # Base project directory
    base_dir = Path(__file__).resolve().parent

    # Load config
    cfg = load_config(base_dir / args.config)

    # Create artifact directories
    artifacts = ArtifactPaths.from_config(cfg, base_dir)

    # Set random seed
    set_global_seed(int(cfg["project"]["seed"]))

    # Setup logger
    log_path = artifacts.logs_dir / f"{args.mode}_{now_str()}.log"

    logger = setup_logging(log_path)

    logger.info(f"Mode: {args.mode}")

    # ---------------- Run Mode ----------------
    if args.mode == "train":
        cmd_train(cfg, base_dir=base_dir, artifacts=artifacts, logger=logger)

    elif args.mode == "eval":
        cmd_eval(cfg, base_dir=base_dir, artifacts=artifacts, logger=logger, checkpoint=args.checkpoint)

    elif args.mode == "infer":
        if not args.sample_id:
            raise ValueError("--sample_id is required for infer mode")

        cmd_infer(
            cfg,
            base_dir=base_dir,
            artifacts=artifacts,
            logger=logger,
            sample_id=args.sample_id,
            checkpoint=args.checkpoint
        )

    else:
        cmd_noise_test(cfg, base_dir=base_dir, artifacts=artifacts, logger=logger, checkpoint=args.checkpoint)


# Run main only when file executed directly
if __name__ == "__main__":
    main()