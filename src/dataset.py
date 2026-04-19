from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SplitData:
    seq_tokens: np.ndarray  # (N, L) int64
    seq_mask: np.ndarray  # (N, L) int64
    counts: np.ndarray  # (N, 29) float32
    time_feats: np.ndarray  # (N, 6) float32
    y: np.ndarray  # (N,) int64
    block_ids: np.ndarray  # (N,) str/object


class HDFSMultiModalDataset(Dataset):
    def __init__(self, data: SplitData, *, use_sequence: bool, use_counts: bool, use_time_latency: bool):
        self.data = data
        self.use_sequence = use_sequence
        self.use_counts = use_counts
        self.use_time_latency = use_time_latency

    def __len__(self) -> int:
        return int(self.data.y.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "y": torch.tensor(self.data.y[idx], dtype=torch.long),
        }

        if self.use_sequence:
            out["seq_tokens"] = torch.tensor(self.data.seq_tokens[idx], dtype=torch.long)
            out["seq_mask"] = torch.tensor(self.data.seq_mask[idx], dtype=torch.long)

        if self.use_counts:
            out["counts"] = torch.tensor(self.data.counts[idx], dtype=torch.float32)

        if self.use_time_latency:
            out["time_feats"] = torch.tensor(self.data.time_feats[idx], dtype=torch.float32)

        # For inference/analysis
        out["block_id"] = torch.tensor(idx, dtype=torch.long)  # placeholder index id (resolved externally)
        return out

