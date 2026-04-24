from __future__ import annotations

# Path handling
from pathlib import Path

# Type hints
from typing import Any, Dict, Optional, Tuple

# Numerical computing
import numpy as np

# PyTorch
import torch

# Structured dataset container (imported but not directly used here)
from .dataset import SplitData

# Main anomaly detection model
from .model import MultiModalLogGraphModel

# Load cached processed arrays
from .preprocess import load_cache

# Utility functions
from .utils import get_device, load_json, normalize_label_to_int, save_json


def load_checkpoint(
    checkpoint_path: Path,
    *,
    device: torch.device
) -> Tuple[MultiModalLogGraphModel, Dict[str, Any]]:
    """
    Load saved model checkpoint.

    Returns:
        model -> restored PyTorch model in eval mode
        cfg   -> config dictionary stored inside checkpoint
    """

    # Load checkpoint file (.pt)
    ckpt = torch.load(checkpoint_path, map_location=device)

    # Recover config used during training
    cfg = ckpt["cfg"]

    # Recreate model architecture
    model = MultiModalLogGraphModel(cfg)

    # Load learned weights
    model.load_state_dict(ckpt["model_state"], strict=True)

    # Move model to CPU/GPU
    model.to(device)

    # Set inference mode
    model.eval()

    return model, cfg


@torch.no_grad()
def predict_one(
    *,
    model: MultiModalLogGraphModel,
    sample: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Predict one single sample.

    Input:
        sample = {
            seq_tokens,
            seq_mask,
            counts,
            time_feats
        }

    Returns:
        {
            pred,
            prob_normal,
            prob_anomaly
        }
    """

    batch = {}

    # Add batch dimension and move tensors to device
    for k in ("seq_tokens", "seq_mask", "counts", "time_feats"):
        if k in sample:
            batch[k] = sample[k].unsqueeze(0).to(device)

    # Forward pass
    logits = model(batch)

    # Convert logits -> probabilities
    prob = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()

    # Predicted class index
    pred = int(np.argmax(prob))

    return {
        "pred": pred,                       # 0=Normal, 1=Anomaly
        "prob_normal": float(prob[0]),
        "prob_anomaly": float(prob[1]),
    }


def infer_by_block_id(
    *,
    base_dir: Path,
    cfg: Dict[str, Any],
    checkpoint_path: Path,
    block_id: str,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run inference for one HDFS BlockId.

    Steps:
    1. Load trained checkpoint
    2. Load cached processed arrays
    3. Find requested BlockId
    4. Predict anomaly probability
    5. Optionally save JSON result

    Returns:
        {
            BlockId,
            pred,
            prob_normal,
            prob_anomaly
        }
    """

    # Select CPU / GPU
    device = get_device()

    # Load trained model
    model, cfg2 = load_checkpoint(checkpoint_path, device=device)

    # Use checkpoint config as source of truth
    # (ensures architecture/settings match training)
    cfg_used = cfg2

    # Path to processed cache arrays
    cache_npz = (base_dir / cfg_used["data"]["cache_npz"]).resolve()

    # Load cached arrays:
    # seq_tokens, counts, labels, block_ids etc.
    cached = load_cache(cache_npz)

    # Convert all block IDs to string for matching
    block_ids = cached["block_ids"].astype(str)

    # Find matching row index for requested block_id
    matches = np.where(block_ids == str(block_id))[0]

    if matches.size == 0:
        raise KeyError(f"BlockId not found: {block_id}")

    # Use first matching sample
    i = int(matches[0])

    # Build single sample tensors
    sample = {
        "seq_tokens": torch.tensor(
            cached["seq_tokens"][i],
            dtype=torch.long
        ),

        "seq_mask": torch.tensor(
            cached["seq_mask"][i],
            dtype=torch.long
        ),

        "counts": torch.tensor(
            cached["counts"][i],
            dtype=torch.float32
        ),

        "time_feats": torch.tensor(
            cached["time_feats"][i],
            dtype=torch.float32
        ),
    }

    # Predict anomaly
    pred = predict_one(
        model=model,
        sample=sample,
        device=device
    )

    # Add BlockId into output
    out = {
        "BlockId": str(block_id),
        **pred
    }

    # Save JSON file if path provided
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        save_json(out_path, out)

    return out