"""Published ReCoBind architecture with checkpoint-compatible parameter names."""
import torch
from torch import nn

from .data_core import AA_TO_ID
from .model_layers import (AntigenConditionedCDREncoder, EGNNStructureEncoder,
                           MissingModalityMoE, PretrainedResidueEncoder, SequenceEncoder, masked_mean)


class MultimodalBindingModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        allowed = {'sequence_encoder_type', 'pretrained_dim', 'structure_encoder_type', 'cdr_encoder_type',
                   'd_model', 'n_heads', 'seq_layers', 'cross_layers', 'graph_layers', 'dropout',
                   'num_experts', 'factorized_compatibility', 'factorized_prediction_mode'}
        if (set(cfg) - allowed or cfg.get('sequence_encoder_type') != 'pretrained_residue'
                or cfg.get('cdr_encoder_type') != 'antigen_cross' or cfg.get('structure_encoder_type') != 'egnn'
                or cfg.get('factorized_prediction_mode', 'residual') != 'residual' or cfg['num_experts'] != 3):
            raise ValueError('Only the public ReCoBind and ReCoBind-Seq architectures are supported')
        d, n, dropout = cfg['d_model'], cfg['n_heads'], cfg['dropout']
        self.antigen_encoder = SequenceEncoder(d, n, cfg['seq_layers'], dropout)
        self.antibody_encoder = SequenceEncoder(d, n, cfg['seq_layers'], dropout)
        self.antigen_pretrained_encoder = PretrainedResidueEncoder(cfg['pretrained_dim'], d, dropout)
        self.antibody_pretrained_encoder = PretrainedResidueEncoder(cfg['pretrained_dim'], d, dropout)
        self.cdr_encoder = AntigenConditionedCDREncoder(
            d, n, max(1, cfg['seq_layers'] - 1), dropout, pretrained_dim=cfg['pretrained_dim'])
        # Keep the historical slots and parameter layout for strict checkpoint loading.
        self.structure_encoder = EGNNStructureEncoder(len(AA_TO_ID), d, cfg['graph_layers'], dropout)
        self.modality_embedding = nn.Parameter(torch.randn(5, d) * 0.02)
        block = nn.TransformerEncoderLayer(d, n, d * 4, dropout, batch_first=True,
                                           norm_first=True, activation='gelu')
        self.cross = nn.TransformerEncoder(block, cfg['cross_layers'], enable_nested_tensor=False)
        self.sequence_fusion = nn.Sequential(nn.Linear(d * 3, d), nn.GELU(), nn.LayerNorm(d))
        self.structure_fusion = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.LayerNorm(d))
        self.moe = MissingModalityMoE(d, cfg['num_experts'], dropout)
        self.bind_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, 1))
        self.affinity_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, 1))
        self.factorized_compatibility_enabled = bool(cfg.get('factorized_compatibility', False))
        if self.factorized_compatibility_enabled:
            def head():
                return nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, 1))

            self.factorized_ab_head = head()
            self.factorized_ag_head = head()
            self.factorized_pair_encoder = nn.Sequential(
                nn.Linear(d * 4, d), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(d))
            self.factorized_pair_head = head()
            for module in (self.factorized_ab_head, self.factorized_ag_head, self.factorized_pair_head):
                nn.init.zeros_(module[-1].weight)
                nn.init.zeros_(module[-1].bias)

    def _encode(self, batch, entity, key, available):
        token = getattr(self, f'{entity}_encoder')(
            batch[entity], batch[f'{entity}_mask'], batch[f'{key}_seq_present'])
        embedding = getattr(self, f'{entity}_pretrained_encoder')(
            batch[f'{key}_embedding'], batch[f'{key}_embedding_mask'], batch[f'{key}_embedding_present'])
        result = torch.where(batch[f'{key}_embedding_present'].bool().unsqueeze(-1), embedding, token)
        return result * available.to(result.dtype).unsqueeze(-1)

    def forward(self, batch):
        ag_available = batch['ag_seq_present'] | batch['ag_embedding_present']
        ab_available = batch['ab_seq_present'] | batch['ab_embedding_present']
        cdr_available = batch['cdr_present']
        unavailable = torch.zeros_like(ag_available)
        availability = torch.stack([ag_available, ab_available, cdr_available, unavailable, unavailable], dim=1)
        ag = self._encode(batch, 'antigen', 'ag', ag_available)
        ab = self._encode(batch, 'antibody', 'ab', ab_available)
        cdr = self.cdr_encoder(batch['cdr'], batch['cdr_mask'], batch['cdr_segment'], cdr_available,
                               batch['antigen'], batch['antigen_mask'], ag_available,
                               batch['ag_embedding'], batch['ag_embedding_mask'], batch['ag_embedding_present'])
        if self.training:
            # Keep the legacy dropout RNG sequence for public training.
            ag_struct = self.structure_encoder(batch['ag_node'], batch['ag_coords'], unavailable)
            ab_struct = self.structure_encoder(batch['ab_node'], batch['ab_coords'], unavailable)
        else:
            ag_struct, ab_struct = torch.zeros_like(ag), torch.zeros_like(ab)
        modalities = torch.stack([ag, ab, cdr, ag_struct, ab_struct], dim=1)
        cross_tokens = self.cross(modalities + self.modality_embedding.unsqueeze(0),
                                  src_key_padding_mask=~availability)
        cross = masked_mean(cross_tokens, availability)
        seq = self.sequence_fusion(torch.cat([ag, ab, cdr], dim=-1))
        struct = self.structure_fusion(torch.cat([ag_struct, ab_struct], dim=-1))
        fused, _ = self.moe([seq, cross, struct], cross, availability)
        bind = self.bind_head(fused).squeeze(-1)
        pkd = self.affinity_head(fused).squeeze(-1)
        result = {'bind_logit': bind, 'pkd': pkd}
        if self.factorized_compatibility_enabled:
            ab_score = self.factorized_ab_head(ab).squeeze(-1)
            ag_score = self.factorized_ag_head(ag).squeeze(-1)
            pair_features = torch.cat([ab, ag, ab * ag, (ab - ag).abs()], dim=-1)
            pair_score = self.factorized_pair_head(self.factorized_pair_encoder(pair_features)).squeeze(-1)
            result.update(bind_logit=bind + (pair_score + ab_score + ag_score), factorized_pair_logit=pair_score)
        return result
