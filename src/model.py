from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .graph_model import PYG_AVAILABLE, GraphEncoder


class AttnPool(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D)
        mask: (B, L) where 1 indicates valid token
        """
        q = self.query.unsqueeze(0).unsqueeze(-1)  # (1, D, 1)
        scores = (x @ q).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        w = torch.softmax(scores, dim=1)  # (B, L)
        w = self.dropout(w)
        return (x * w.unsqueeze(-1)).sum(dim=1)


class TransformerSeqEncoder(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        dim: int,
        num_layers: int,
        num_heads: int,
        ff_mult: int,
        dropout: float,
        pad_token_id: int,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        self.pad_token_id = pad_token_id
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=pad_token_id)
        self.pos_embed = nn.Embedding(2048, dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * ff_mult,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.pooling = pooling
        if pooling == "attention":
            self.pool = AttnPool(dim, dropout=dropout)
        else:
            self.pool = None

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        tokens: (B, L)
        mask: (B, L) where 1 valid, 0 pad
        """
        B, L = tokens.shape
        pos = torch.arange(L, device=tokens.device).unsqueeze(0).expand(B, L)
        x = self.embed(tokens) + self.pos_embed(pos)
        x = self.dropout(x)
        key_padding = mask == 0  # True where pad
        x = self.encoder(x, src_key_padding_mask=key_padding)

        if self.pooling == "mean":
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
            return (x * mask.unsqueeze(-1)).sum(dim=1) / denom
        if self.pooling == "last":
            # Last valid token per sequence.
            idx = (mask.sum(dim=1) - 1).clamp_min(0)  # (B,)
            return x[torch.arange(B, device=tokens.device), idx]
        # attention pooling
        return self.pool(x, mask)  # type: ignore[arg-type]


class BiLSTMSeqEncoder(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        dim: int,
        num_layers: int,
        dropout: float,
        pad_token_id: int,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=pad_token_id)
        self.lstm = nn.LSTM(
            input_size=dim,
            hidden_size=dim // 2,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.pooling = pooling
        if pooling == "attention":
            self.pool = AttnPool(dim, dropout=dropout)
        else:
            self.pool = None

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        x, _ = self.lstm(x)
        x = self.dropout(x)
        if self.pooling == "mean":
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
            return (x * mask.unsqueeze(-1)).sum(dim=1) / denom
        if self.pooling == "last":
            B = x.size(0)
            idx = (mask.sum(dim=1) - 1).clamp_min(0)
            return x[torch.arange(B, device=x.device), idx]
        return self.pool(x, mask)  # type: ignore[arg-type]


def _make_mlp(in_dim: int, layer_dims: List[int], dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = in_dim
    for h in layer_dims:
        layers.append(nn.Linear(d, h))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        d = h
    return nn.Sequential(*layers)


class MultiModalLogGraphModel(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        feat_cfg = cfg["features"]
        mcfg = cfg["model"]
        dcfg = cfg["data"]

        self.use_sequence = bool(feat_cfg["use_sequence"])
        self.use_counts = bool(feat_cfg["use_counts"])
        self.use_time_latency = bool(feat_cfg["use_time_latency"])
        self.use_graph = bool(feat_cfg.get("use_graph", False))

        hidden = int(mcfg["hidden_dim"])
        dropout = float(mcfg["dropout"])
        vocab_size = int(dcfg["vocab_size"])
        pad_id = int(dcfg["pad_token_id"])
        self.pad_token_id = pad_id

        branch_out_dims: List[int] = []

        if self.use_sequence:
            if str(mcfg.get("seq_encoder", "transformer")).lower() == "bilstm":
                self.seq_encoder = BiLSTMSeqEncoder(
                    vocab_size=vocab_size,
                    dim=hidden,
                    num_layers=int(mcfg["num_layers"]),
                    dropout=dropout,
                    pad_token_id=pad_id,
                    pooling=str(mcfg.get("pooling", "attention")).lower(),
                )
            else:
                self.seq_encoder = TransformerSeqEncoder(
                    vocab_size=vocab_size,
                    dim=hidden,
                    num_layers=int(mcfg["num_layers"]),
                    num_heads=int(mcfg["num_heads"]),
                    ff_mult=int(mcfg["ff_mult"]),
                    dropout=dropout,
                    pad_token_id=pad_id,
                    pooling=str(mcfg.get("pooling", "attention")).lower(),
                )
            branch_out_dims.append(hidden)
        else:
            self.seq_encoder = None

        if self.use_counts:
            self.count_encoder = _make_mlp(29, [int(x) for x in mcfg["count_mlp_layers"]], dropout=dropout)
            branch_out_dims.append(int(mcfg["count_mlp_layers"][-1]))
        else:
            self.count_encoder = None

        if self.use_time_latency:
            self.time_encoder = _make_mlp(6, [int(x) for x in mcfg["time_mlp_layers"]], dropout=dropout)
            branch_out_dims.append(int(mcfg["time_mlp_layers"][-1]))
        else:
            self.time_encoder = None

        self.graph_enabled = False
        if self.use_graph and PYG_AVAILABLE:
            try:
                self.graph_encoder = GraphEncoder(
                    vocab_size=vocab_size,
                    embed_dim=hidden,
                    hidden_dim=int(mcfg["graph_hidden_dim"]),
                    num_layers=int(mcfg["graph_num_layers"]),
                    dropout=dropout,
                    conv="gat",
                )
                self.graph_enabled = True
                branch_out_dims.append(int(mcfg["graph_hidden_dim"]))
            except Exception:
                self.graph_encoder = None
                self.graph_enabled = False
        else:
            self.graph_encoder = None
            self.graph_enabled = False

        fusion_dim = int(sum(branch_out_dims))
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        feats: List[torch.Tensor] = []

        if self.use_sequence and self.seq_encoder is not None:
            feats.append(self.seq_encoder(batch["seq_tokens"], batch["seq_mask"]))

        if self.use_counts and self.count_encoder is not None:
            feats.append(self.count_encoder(batch["counts"]))

        if self.use_time_latency and self.time_encoder is not None:
            feats.append(self.time_encoder(batch["time_feats"]))

        if self.graph_enabled and self.graph_encoder is not None:
            feats.append(self.graph_encoder(batch["seq_tokens"], batch["seq_mask"], pad_token_id=self.pad_token_id))

        x = torch.cat(feats, dim=1)
        return self.fusion(x)

