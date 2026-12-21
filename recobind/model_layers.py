"""Sequence and fusion layers used by ReCoBind, with checkpoint-stable names."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .data_core import PAD, SEP


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    weights = mask.to(x.dtype).unsqueeze(-1)
    return (x * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)


class SequenceEncoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layers: int, dropout: float, max_len: int = 4096):
        super().__init__()
        self.token = nn.Embedding(SEP + 1, d_model, padding_idx=PAD)
        self.position = nn.Embedding(max_len, d_model)
        block = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        # Transformer attention cannot accept a row where every token is padding.
        safe_mask = mask.clone()
        safe_mask[~present.bool(), 0] = True
        x = self.token(ids) + self.position(positions)
        x = self.encoder(x, src_key_padding_mask=~safe_mask)
        pooled = self.norm(masked_mean(x, safe_mask))
        return pooled * present.to(x.dtype).unsqueeze(-1)


class AntigenConditionedCDREncoder(nn.Module):
    """Final hierarchical CDR interaction encoder.

    This stronger CDR branch explicitly models:
    1) residue-level CDR self-attention with H1/H2/H3/L1/L2/L3 segment ids;
    2) pooling into six CDR-region tokens;
    3) CDR-region self-attention;
    4) cross-attention from CDR regions to antigen residue features;
    5) explicit CDR-residue x antigen-residue interaction pooling;
    6) an H3-enhanced fusion path.

    It uses precomputed antigen residue embeddings when available and falls back
    to antigen token embeddings when ESM-2 features are missing. If antigen
    sequence modality is unavailable or randomly dropped, the CDR path falls
    back to CDR-only hierarchical encoding and does not leak antigen sequence.
    """

    def __init__(self, d_model: int, n_heads: int, layers: int, dropout: float,
                 pretrained_dim: int = 0, max_cdr_len: int = 512, max_antigen_len: int = 4096,
                 num_segments: int = 7, *, use_residue_match: bool = True):
        super().__init__()
        self.pretrained_dim = int(pretrained_dim or 0)
        self.use_residue_match = use_residue_match
        self.token = nn.Embedding(SEP + 1, d_model, padding_idx=PAD)
        self.position = nn.Embedding(max_cdr_len, d_model)
        self.segment = nn.Embedding(num_segments, d_model, padding_idx=0)
        self.antigen_token = nn.Embedding(SEP + 1, d_model, padding_idx=PAD)
        self.antigen_position = nn.Embedding(max_antigen_len, d_model)
        self.antigen_pretrained = nn.Linear(self.pretrained_dim, d_model) if self.pretrained_dim > 0 else None

        cdr_block = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
        self.cdr_encoder = nn.TransformerEncoder(cdr_block, layers, enable_nested_tensor=False)
        region_block = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout, batch_first=True,
                                                  norm_first=True, activation="gelu")
        self.region_encoder = nn.TransformerEncoder(region_block, max(1, layers), enable_nested_tensor=False)
        self.region_embedding = nn.Embedding(num_segments, d_model, padding_idx=0)
        self.cdr_to_antigen = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)
        self.pair_cdr = nn.Linear(d_model, d_model)
        self.pair_antigen = nn.Linear(d_model, d_model)
        self.pair_segment_bias = nn.Embedding(num_segments, 1, padding_idx=0)
        self.pair_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.pair_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 1), nn.Sigmoid())
        self.region_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.region_pool = nn.Sequential(
            nn.Linear(d_model, max(1, d_model // 2)),
            nn.GELU(),
            nn.Linear(max(1, d_model // 2), 1),
        )
        self.h3_adapter = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout))
        self.h3_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 1), nn.Sigmoid())
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _antigen_features(self, antigen_ids: torch.Tensor, antigen_mask: torch.Tensor,
                          antigen_available: torch.Tensor, embedding: torch.Tensor | None,
                          embedding_mask: torch.Tensor | None,
                          embedding_present: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(antigen_ids.shape[1], device=antigen_ids.device).unsqueeze(0)
        positions = positions.clamp_max(self.antigen_position.num_embeddings - 1)
        token_features = self.antigen_token(antigen_ids) + self.antigen_position(positions)
        token_mask = antigen_mask & antigen_available.bool().unsqueeze(1)
        if self.antigen_pretrained is None or embedding is None or embedding_mask is None or embedding_present is None:
            return token_features, token_mask
        projected = self.antigen_pretrained(embedding)
        use_pretrained = (embedding_present.bool() & antigen_available.bool()).view(-1, 1, 1)
        features = torch.where(use_pretrained, projected, token_features)
        mask = torch.where(use_pretrained.squeeze(-1), embedding_mask, antigen_mask)
        mask = mask & antigen_available.bool().unsqueeze(1)
        return features, mask

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, segment_ids: torch.Tensor | None,
                present: torch.Tensor, antigen_ids: torch.Tensor, antigen_mask: torch.Tensor,
                antigen_available: torch.Tensor, antigen_embedding: torch.Tensor | None,
                antigen_embedding_mask: torch.Tensor | None,
                antigen_embedding_present: torch.Tensor | None) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        positions = positions.clamp_max(self.position.num_embeddings - 1)
        safe_mask = mask.clone()
        safe_mask[~present.bool(), 0] = True
        if segment_ids is None:
            segment_ids = torch.zeros_like(ids)
        segment_ids = segment_ids.clamp_min(0).clamp_max(self.segment.num_embeddings - 1)

        cdr_residue = self.token(ids) + self.position(positions) + self.segment(segment_ids)
        cdr_residue = self.cdr_encoder(cdr_residue, src_key_padding_mask=~safe_mask)

        region_tokens: list[torch.Tensor] = []
        region_present: list[torch.Tensor] = []
        for region_id in range(1, 7):
            region_mask = (segment_ids == region_id) & mask
            region_tokens.append(masked_mean(cdr_residue, region_mask))
            region_present.append(region_mask.any(dim=1))
        regions = torch.stack(region_tokens, dim=1)
        region_available = torch.stack(region_present, dim=1)
        region_ids = torch.arange(1, 7, device=ids.device).unsqueeze(0).expand(ids.shape[0], -1)
        regions = regions + self.region_embedding(region_ids)

        safe_region_available = region_available.clone()
        safe_region_available[~present.bool(), 0] = True
        regions = self.region_encoder(regions, src_key_padding_mask=~safe_region_available)
        regions = regions * region_available.to(regions.dtype).unsqueeze(-1)

        antigen_features, antigen_feature_mask = self._antigen_features(
            antigen_ids, antigen_mask, antigen_available,
            antigen_embedding, antigen_embedding_mask, antigen_embedding_present,
        )
        antigen_has_features = antigen_feature_mask.any(dim=1)
        safe_antigen_mask = antigen_feature_mask.clone()
        safe_antigen_mask[~antigen_has_features, 0] = True
        antigen_context, _ = self.cdr_to_antigen(
            query=regions,
            key=antigen_features,
            value=antigen_features,
            key_padding_mask=~safe_antigen_mask,
            need_weights=False,
        )
        antigen_context = antigen_context * antigen_has_features.to(antigen_context.dtype).view(-1, 1, 1)
        regions = self.cross_norm(regions + self.dropout(antigen_context))
        fused_regions = self.region_fusion(torch.cat([regions, antigen_context], dim=-1))
        fused_regions = fused_regions * region_available.to(fused_regions.dtype).unsqueeze(-1)

        if self.use_residue_match:
            pair_cdr_mask = (segment_ids > 0) & mask & present.bool().unsqueeze(1)
            pair_antigen_mask = antigen_feature_mask & antigen_has_features.unsqueeze(1)
            pair_valid = pair_cdr_mask[:, :, None] & pair_antigen_mask[:, None, :]
            has_pair = pair_valid.flatten(1).any(dim=1)
            pair_logits = torch.bmm(
                self.pair_cdr(cdr_residue),
                self.pair_antigen(antigen_features).transpose(1, 2),
            ) * (cdr_residue.shape[-1] ** -0.5)
            pair_logits = pair_logits + self.pair_segment_bias(segment_ids).squeeze(-1).unsqueeze(-1)
            pair_logits = pair_logits.masked_fill(~pair_valid, -1e4)
            flat_pair_logits = pair_logits.flatten(1)
            flat_pair_logits = torch.where(has_pair[:, None], flat_pair_logits, torch.zeros_like(flat_pair_logits))
            pair_weights = flat_pair_logits.softmax(dim=1).view_as(pair_logits)
            pair_weights = pair_weights * has_pair.to(pair_weights.dtype).view(-1, 1, 1)
            cdr_pair_importance = pair_weights.sum(dim=2)
            antigen_pair_importance = pair_weights.sum(dim=1)
            pair_cdr_summary = (cdr_residue * cdr_pair_importance.unsqueeze(-1)).sum(dim=1)
            pair_antigen_summary = (antigen_features * antigen_pair_importance.unsqueeze(-1)).sum(dim=1)
            pair_summary = self.pair_fusion(torch.cat([
                pair_cdr_summary,
                pair_antigen_summary,
                pair_cdr_summary * pair_antigen_summary,
            ], dim=-1))
            pair_summary = pair_summary * has_pair.to(pair_summary.dtype).unsqueeze(-1)

        pool_mask = region_available.clone()
        pool_mask[~present.bool(), 0] = True
        scores = self.region_pool(fused_regions).squeeze(-1).masked_fill(~pool_mask, -1e4)
        weights = scores.softmax(dim=1).unsqueeze(-1)
        pooled = (fused_regions * weights).sum(dim=1)

        h3 = fused_regions[:, 2]
        h3_present = region_available[:, 2].to(h3.dtype).unsqueeze(-1)
        h3 = h3 * h3_present
        h3_gate = self.h3_gate(torch.cat([pooled, h3], dim=-1)) * h3_present
        base = pooled + h3_gate * self.h3_adapter(h3)
        if self.use_residue_match:
            pair_gate = self.pair_gate(torch.cat([base, pair_summary], dim=-1))
            pair_gate = pair_gate * has_pair.to(pair_gate.dtype).unsqueeze(-1)
            base = base + pair_gate * pair_summary
        out = self.norm(base)
        return out * present.to(out.dtype).unsqueeze(-1)


class PretrainedResidueEncoder(nn.Module):
    """Project frozen residue embeddings such as ESM-2 into the model space."""

    def __init__(self, input_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )

    def forward(self, embedding: torch.Tensor, mask: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        if embedding.shape[-1] == 0:
            return torch.zeros(embedding.shape[0], self.projection[-1].normalized_shape[0], device=embedding.device)
        x = self.projection(embedding)
        pooled = masked_mean(x, mask)
        return pooled * present.to(x.dtype).unsqueeze(-1)


class EGNNStructureEncoder(nn.Module):
    """Dependency-free EGNN-lite encoder for residue graphs.

    It uses coordinate k-NN neighborhoods, radial distances, and relative coordinate
    directions for message passing. This is intentionally lighter than a full
    SE(3)-Transformer/GVP stack, but is more geometry-aware than mean-neighbor GNN.
    """

    def __init__(self, node_dim: int, d_model: int, layers: int, dropout: float, k: int = 12):
        super().__init__()
        self.k = k
        self.input = nn.Linear(node_dim, d_model)
        self.edge_mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d_model * 2 + 1, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )
            for _ in range(layers)
        )
        self.node_mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
            for _ in range(layers)
        )
        self.coord_mlps = nn.ModuleList(nn.Sequential(nn.Linear(d_model, 1), nn.Tanh()) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, node: torch.Tensor, coords: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        node_mask = node.abs().sum(-1) > 0
        x = self.input(node) * node_mask.unsqueeze(-1)
        coords = coords * node_mask.unsqueeze(-1)
        distance = torch.cdist(coords, coords)
        valid_pairs = node_mask[:, :, None] & node_mask[:, None, :]
        eye = torch.eye(node.shape[1], dtype=torch.bool, device=node.device).unsqueeze(0)
        distance = distance.masked_fill(~valid_pairs | eye, 1e6)
        k = min(self.k, node.shape[1])
        neighbors = distance.topk(k, dim=-1, largest=False).indices
        batch = torch.arange(node.shape[0], device=node.device)[:, None, None]

        for edge_mlp, node_mlp, coord_mlp, norm in zip(self.edge_mlps, self.node_mlps, self.coord_mlps, self.norms):
            h_i = x.unsqueeze(2).expand(-1, -1, k, -1)
            h_j = x[batch, neighbors]
            c_i = coords.unsqueeze(2).expand(-1, -1, k, -1)
            c_j = coords[batch, neighbors]
            rel = c_i - c_j
            dist = rel.norm(dim=-1, keepdim=True).clamp_max(1e3)
            neighbor_valid = node_mask[batch, neighbors].to(x.dtype).unsqueeze(-1)
            # Keep invalid neighbor slots numerically tame before the MLP. They
            # are still zeroed out by neighbor_valid, but avoiding large radial
            # inputs prevents unstable activations on all-missing structure rows.
            dist = dist * neighbor_valid
            rel = rel * neighbor_valid
            message = edge_mlp(torch.cat([h_i, h_j, dist], dim=-1)) * neighbor_valid
            aggregated = message.sum(2) / neighbor_valid.sum(2).clamp_min(1.0)
            x = norm(x + self.dropout(node_mlp(torch.cat([x, aggregated], dim=-1))))
            x = x * node_mask.unsqueeze(-1)

            coord_weight = coord_mlp(message) * neighbor_valid
            coord_update = (rel * coord_weight).sum(2) / neighbor_valid.sum(2).clamp_min(1.0)
            coords = coords + 0.05 * coord_update * node_mask.unsqueeze(-1)

        pooled = masked_mean(x, node_mask)
        return pooled * present.to(x.dtype).unsqueeze(-1)


class MissingModalityMoE(nn.Module):
    def __init__(self, d_model: int, num_experts: int, dropout: float):
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(d_model))
            for _ in range(num_experts)
        )
        self.gate = nn.Sequential(nn.Linear(d_model + 5, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, num_experts))

    def forward(self, features: list[torch.Tensor], context: torch.Tensor,
                availability: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expert_values = torch.stack([expert(x) for expert, x in zip(self.experts, features)], dim=1)
        logits = self.gate(torch.cat([context, availability.to(context.dtype)], dim=-1))
        expert_available = torch.stack([
            availability[:, :3].any(dim=1), availability.any(dim=1), availability[:, 3:].any(dim=1)
        ], dim=1)
        logits = logits.masked_fill(~expert_available, -1e4)
        weights = logits.softmax(dim=-1)
        return (expert_values * weights.unsqueeze(-1)).sum(1), weights
