from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


def _try_import_pyg():
    try:
        import torch_geometric  # noqa: F401
        from torch_geometric.data import Data  # noqa: F401
        from torch_geometric.nn import GATConv, GCNConv, global_mean_pool  # noqa: F401

        return True
    except Exception:
        return False


PYG_AVAILABLE = _try_import_pyg()


def build_transition_graph_from_sequence(
    seq_tokens: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    pad_token_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build an edge_index and node_ids for a *single* sequence.

    seq_tokens: (L,)
    seq_mask: (L,) where 1 indicates real token
    Returns:
      node_ids: (num_nodes,) original event ids
      edge_index: (2, num_edges) edges between node indices (0..num_nodes-1)
    """
    tokens = seq_tokens[seq_mask.bool()]
    tokens = tokens[tokens != pad_token_id]
    if tokens.numel() < 2:
        node_ids = tokens.unique(sorted=True)
        edge_index = torch.empty((2, 0), dtype=torch.long, device=seq_tokens.device)
        return node_ids, edge_index

    src = tokens[:-1]
    dst = tokens[1:]
    
    combined = torch.cat([src, dst])
    node_ids, inverse_indices = torch.unique(combined, sorted=True, return_inverse=True)
    
    src_idx = inverse_indices[:src.size(0)]
    dst_idx = inverse_indices[src.size(0):]
    edge_index = torch.stack([src_idx, dst_idx], dim=0)
    
    return node_ids, edge_index


class GraphEncoder(nn.Module):
    """
    Optional graph encoder using PyTorch Geometric if installed.
    If PyG isn't available, this module raises at init (caller should disable gracefully).
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        conv: str = "gat",  # gat | gcn
    ) -> None:
        super().__init__()
        if not PYG_AVAILABLE:
            raise RuntimeError("torch_geometric not available; disable graph branch or install PyG.")

        from torch_geometric.nn import GATConv, GCNConv  # type: ignore

        self.node_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        convs = []
        in_ch = embed_dim
        for _ in range(num_layers):
            if conv.lower() == "gcn":
                convs.append(GCNConv(in_ch, hidden_dim))
            else:
                # 1-head GAT (stable and simple)
                convs.append(GATConv(in_ch, hidden_dim, heads=1, concat=True))
            in_ch = hidden_dim
        self.convs = nn.ModuleList(convs)
        self.act = nn.ReLU()

    def forward(
        self,
        seq_tokens: torch.Tensor,  # (B, L)
        seq_mask: torch.Tensor,  # (B, L)
        *,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        """
        Returns pooled graph vectors: (B, hidden_dim)
        """
        from torch_geometric.data import Data  # type: ignore
        from torch_geometric.nn import global_mean_pool  # type: ignore

        B, _ = seq_tokens.shape
        device = seq_tokens.device

        datas = []
        batch_vec = []
        node_offset = 0
        for b in range(B):
            node_ids, edge_index = build_transition_graph_from_sequence(
                seq_tokens[b], seq_mask[b], pad_token_id=pad_token_id
            )
            if node_ids.numel() == 0:
                node_ids = torch.tensor([pad_token_id], dtype=torch.long, device=device)
            x = self.node_embed(node_ids)
            datas.append((x, edge_index))
            batch_vec.append(torch.full((x.size(0),), b, dtype=torch.long, device=device))

        # Concatenate into a single big graph batch.
        xs = torch.cat([x for x, _ in datas], dim=0)
        batch = torch.cat(batch_vec, dim=0)

        edge_indices = []
        for (x, edge_index) in datas:
            if edge_index.numel() == 0:
                edge_indices.append(edge_index)
            else:
                edge_indices.append(edge_index + node_offset)
            node_offset += x.size(0)
        edge_index_all = torch.cat(edge_indices, dim=1) if len(edge_indices) else torch.empty((2, 0), device=device)

        h = self.dropout(xs)
        for conv in self.convs:
            h = conv(h, edge_index_all)
            h = self.act(h)
            h = self.dropout(h)

        pooled = global_mean_pool(h, batch)  # (B, hidden_dim)
        return pooled

