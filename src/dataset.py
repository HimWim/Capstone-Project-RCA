from __future__ import annotations

# Dataclass utility for structured containers
from dataclasses import dataclass

# Type hints
from typing import Dict, Optional, Tuple

# Numerical arrays
import numpy as np

# PyTorch tensors
import torch

# Base dataset class for DataLoader compatibility
from torch.utils.data import Dataset


@dataclass
class SplitData:
    """
    Container for one dataset split
    (train / validation / test).

    Stores all modalities as NumPy arrays.
    """

    # Sequence token IDs
    # Shape: (N, L)
    # N = number of samples
    # L = max sequence length
    seq_tokens: np.ndarray

    # Attention mask
    # 1 = valid token
    # 0 = padding
    # Shape: (N, L)
    seq_mask: np.ndarray

    # Event occurrence count vectors
    # Example: E1..E29 frequencies
    # Shape: (N, 29)
    counts: np.ndarray

    # Time + latency engineered features
    # Shape: (N, 6)
    time_feats: np.ndarray

    # Labels
    # 0 = Normal
    # 1 = Anomaly
    # Shape: (N,)
    y: np.ndarray

    # Original HDFS block IDs
    # Shape: (N,)
    block_ids: np.ndarray


class HDFSMultiModalDataset(Dataset):
    """
    PyTorch Dataset wrapper for multimodal HDFS anomaly detection.

    Supports optional modalities:
        - sequence
        - counts
        - time features
    """

    def __init__(
        self,
        data: SplitData,
        *,
        use_sequence: bool,
        use_counts: bool,
        use_time_latency: bool
    ):
        # Store split arrays
        self.data = data

        # Feature toggles from config
        self.use_sequence = use_sequence
        self.use_counts = use_counts
        self.use_time_latency = use_time_latency

    def __len__(self) -> int:
        """
        Total number of samples.
        """
        return int(self.data.y.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Return one sample as dictionary of tensors.

        Output keys depend on enabled modalities.
        """

        # Label always included
        out: Dict[str, torch.Tensor] = {
            "y": torch.tensor(
                self.data.y[idx],
                dtype=torch.long
            ),
        }

        # ---------------- Sequence Branch ----------------
        if self.use_sequence:

            # Token IDs
            out["seq_tokens"] = torch.tensor(
                self.data.seq_tokens[idx],
                dtype=torch.long
            )

            # Attention mask
            out["seq_mask"] = torch.tensor(
                self.data.seq_mask[idx],
                dtype=torch.long
            )

        # ---------------- Count Branch ----------------
        if self.use_counts:

            out["counts"] = torch.tensor(
                self.data.counts[idx],
                dtype=torch.float32
            )

        # ---------------- Time Branch ----------------
        if self.use_time_latency:

            out["time_feats"] = torch.tensor(
                self.data.time_feats[idx],
                dtype=torch.float32
            )

        # ---------------- Metadata ----------------
        # Placeholder numeric index.
        # Useful during debugging/inference analysis.
        # Real BlockId can be mapped externally using block_ids array.
        out["block_id"] = torch.tensor(
            idx,
            dtype=torch.long
        )

        return out