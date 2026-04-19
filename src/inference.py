from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .dataset import SplitData
from .model import MultiModalLogGraphModel
from .preprocess import load_cache
from .utils import get_device, load_json, normalize_label_to_int, save_json


def load_checkpoint(checkpoint_path: Path, *, device: torch.device) -> Tuple[MultiModalLogGraphModel, Dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["cfg"]
    model = MultiModalLogGraphModel(cfg)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_one(
    *,
    model: MultiModalLogGraphModel,
    sample: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    batch = {}
    for k in ("seq_tokens", "seq_mask", "counts", "time_feats"):
        if k in sample:
            batch[k] = sample[k].unsqueeze(0).to(device)
    logits = model(batch)
    prob = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
    pred = int(np.argmax(prob))
    return {"pred": pred, "prob_normal": float(prob[0]), "prob_anomaly": float(prob[1])}


def infer_by_block_id(
    *,
    base_dir: Path,
    cfg: Dict[str, Any],
    checkpoint_path: Path,
    block_id: str,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    device = get_device()
    model, cfg2 = load_checkpoint(checkpoint_path, device=device)
    # Use cfg from checkpoint as source of truth (but keep paths from current cfg if present).
    cfg_used = cfg2

    cache_npz = (base_dir / cfg_used["data"]["cache_npz"]).resolve()
    cached = load_cache(cache_npz)
    block_ids = cached["block_ids"].astype(str)

    matches = np.where(block_ids == str(block_id))[0]
    if matches.size == 0:
        raise KeyError(f"BlockId not found: {block_id}")
    i = int(matches[0])

    sample = {
        "seq_tokens": torch.tensor(cached["seq_tokens"][i], dtype=torch.long),
        "seq_mask": torch.tensor(cached["seq_mask"][i], dtype=torch.long),
        "counts": torch.tensor(cached["counts"][i], dtype=torch.float32),
        "time_feats": torch.tensor(cached["time_feats"][i], dtype=torch.float32),
    }
    pred = predict_one(model=model, sample=sample, device=device)
    out = {"BlockId": str(block_id), **pred}

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(out_path, out)
    return out

