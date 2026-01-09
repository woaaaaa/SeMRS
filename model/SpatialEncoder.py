"""
SpatialEncoder with MLGE (Multi-Level Geohash Encoder)

Treats POI coordinates as multi-level Geohash tokens at six precision levels (5-10)
and adaptively fuses them to capture both coarse regional structure and precise locations.
"""

import torch
import torch.nn as nn
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM

from .base import Encoder
from .bert import get_batch_mask


def get_encoder(model_path, model_class):
    """Get pre-trained language model encoder."""
    if model_class == 'pythia-70M':
        from .llm_enhanced import CustomPythiaModel
        model = CustomPythiaModel(model_path='/home/liux/MobilityLLM/params/pythia-70M')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/pythia-70M')
        emb_size = 512
        hidden_size = 512
    elif model_class == 'pythia-1B':
        from .llm_enhanced import CustomPythiaModel
        model = CustomPythiaModel(model_path='/home/liux/MobilityLLM/params/pythia-1B')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/pythia-1B')
        emb_size = 2048
        hidden_size = 2048
    elif model_class == 'gpt2':
        model = AutoModelForCausalLM.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        emb_size = model.config.n_embd
        hidden_size = model.config.n_embd
    else:
        raise NotImplementedError(f"model_class '{model_class}' is not supported")
    return model, tokenizer, emb_size, hidden_size


class SemanticModule(nn.Module):
    """
    Trainable Semantic Module for POI-category fusion.

    Uses learnable category embeddings instead of frozen LLM,
    enabling fully differentiable semantic modeling.
    """

    def __init__(self, category_cnt, embedding_dim=512, dropout=0.1):
        super().__init__()
        self.category_cnt = category_cnt
        self.embedding_dim = embedding_dim

        self.category_emb = nn.Embedding(category_cnt, 64)
        self.poi_category_fusion = nn.Sequential(
            nn.Linear(embedding_dim + 64, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )
        self.semantic_encoder = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=8,
            dim_feedforward=embedding_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.output_proj = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )

    def forward(self, poi_emb, category_ids, mask=None):
        """
        Args:
            poi_emb: [B, L, embedding_dim] POI embeddings
            category_ids: [B, L] category indices
            mask: [B, L] attention mask (optional)
        Returns:
            semantic_emb: [B, L, embedding_dim] semantic embeddings
        """
        B, L, D = poi_emb.shape
        category_ids = category_ids.clamp(0, self.category_cnt - 1)
        cat_emb = self.category_emb(category_ids)

        combined = torch.cat([poi_emb, cat_emb], dim=-1)
        fused = self.poi_category_fusion(combined)

        if mask is None:
            src_key_padding_mask = None
        else:
            src_key_padding_mask = ~mask

        semantic_emb = self.semantic_encoder(fused, src_key_padding_mask=src_key_padding_mask)
        semantic_emb = self.output_proj(semantic_emb)

        return semantic_emb


class SpatialEncoder(Encoder):
    """
    Spatial Encoder with MLGE (Multi-Level Geohash Encoder)

    Combines multi-level geohash encoding with LLM backbone for
    adaptive spatial representation learning.
    """

    def __init__(self, model_path, loc_size, device, output_size=256,
                 model_class='pythia-70M', learnable_param_size=1, category_size=318):
        super().__init__('SpatialEncoder')

        self.output_size = output_size
        self.loc_size = loc_size
        self.model_class = model_class
        self.device = device
        self.learnable_param_size = learnable_param_size
        self.category_size = category_size

        self.encoder, self.tokenizer, self.emb_size, self.hidden_size = get_encoder(model_path, model_class)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.semantic_module = SemanticModule(
            category_cnt=category_size,
            embedding_dim=self.emb_size,
            dropout=0.1
        )

        self.embedder = nn.Embedding(self.loc_size, self.emb_size)
        self.out_linear = nn.Sequential(
            nn.Linear(self.hidden_size, output_size, bias=False),
            nn.LayerNorm(output_size),
            nn.ReLU(inplace=True),
            nn.Linear(output_size, output_size)
        )

        self.time_linear = nn.Sequential(
            nn.Linear(1, 16),
            nn.LayerNorm(16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 16)
        )

        self.cat_linear = nn.Sequential(
            nn.Linear(self.emb_size + 16, self.emb_size),
            nn.LayerNorm(self.emb_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.emb_size, self.emb_size)
        )

        self.cls_token = nn.Parameter(
            torch.zeros(self.learnable_param_size, self.emb_size).float(),
            requires_grad=True
        )

        # MLGE: Multi-Level Geohash Encoder scale
        self.mlge_scale = nn.Parameter(torch.tensor(1.0))

        # Semantic scale
        self.semantic_scale = nn.Parameter(torch.tensor(1.5))

        # MLGE projection layer (lazy init)
        self.mlge_proj = None

    def forward(self, x, valid_len, time, category, geohash_, **kwargs):
        return self.forward_suffix(x, valid_len, time, category, geohash_, self.cls_token, **kwargs)

    def forward_suffix(self, x, valid_len, time, category, geohash_, tokens, **kwargs):
        """P-tuning-like suffix forward with MLGE."""
        ablation_config = kwargs.get("ablation_config", {}) or {}

        B, L, E_in = x.unsqueeze(-1).shape

        trip_batch_mask = get_batch_mask(B, L + self.learnable_param_size, valid_len)
        batch_mask = get_batch_mask(B, L + self.learnable_param_size, valid_len + self.learnable_param_size)

        masked_values = torch.zeros_like(x)
        x = torch.where(
            get_batch_mask(B, L, valid_len).unsqueeze(-1),
            x.unsqueeze(-1),
            masked_values.unsqueeze(-1)
        )
        x_embeddings = self.embedder(x).squeeze(-2)

        time_embeddings = self.time_linear(time.unsqueeze(-1))

        # Semantic processing
        if ablation_config.get("wo_semantic", False):
            semantic_embeddings = torch.zeros(B, L, self.emb_size, device=self.device)
        else:
            if category is not None and torch.is_tensor(category):
                category_ids = category.long()
            else:
                category_ids = (x.squeeze(-1) % self.category_size).long()

            semantic_mask = get_batch_mask(B, L, valid_len)
            semantic_embeddings = self.semantic_module(
                poi_emb=x_embeddings,
                category_ids=category_ids,
                mask=semantic_mask
            )

        x_embeddings = self.cat_linear(torch.cat((x_embeddings, time_embeddings), dim=-1))
        x_embeddings = x_embeddings + semantic_embeddings * self.semantic_scale

        # MLGE (Multi-Level Geohash Encoder)
        if not ablation_config.get("wo_hlem", False) and geohash_ is not None:
            try:
                if torch.is_tensor(geohash_):
                    geohash_features = geohash_.float()

                    if self.mlge_proj is None:
                        D = geohash_features.size(-1)
                        self.mlge_proj = nn.Linear(D, self.emb_size).to(self.device)
                        self.add_module('mlge_proj', self.mlge_proj)

                    mlge_emb = self.mlge_proj(geohash_features) * self.mlge_scale
                elif isinstance(geohash_, list):
                    mlge_emb = torch.zeros(B, L, self.emb_size, device=self.device)
                else:
                    mlge_emb = torch.zeros(B, L, self.emb_size, device=self.device)

                x_embeddings = x_embeddings + mlge_emb

            except Exception as e:
                logging.warning(f"[MLGE] Processing failed: {e}")
                mlge_emb = torch.zeros(B, L, self.emb_size, device=self.device)
                x_embeddings = x_embeddings + mlge_emb

        h = torch.zeros(B, L + self.learnable_param_size, self.emb_size).to(x.device)
        h[:, :-self.learnable_param_size] = x_embeddings

        if not isinstance(tokens, torch.Tensor):
            tokens = self.cls_token
        tokens = tokens.to(x.device)

        h[(batch_mask.long() - trip_batch_mask.long()) == 1] = tokens.repeat(B, 1)

        # LLM Encoding
        if self.model_class in ['pythia-70M', 'pythia-1B']:
            attention_mask_expanded = batch_mask.unsqueeze(-1).unsqueeze(1).expand(
                -1, -1, -1, batch_mask.shape[-1]
            )
            h = self.encoder(inputs_embeds=h, attention_mask=attention_mask_expanded)

        elif self.model_class == 'gpt2':
            encoder_output = self.encoder(
                inputs_embeds=h,
                attention_mask=batch_mask.unsqueeze(-1),
                output_hidden_states=True
            )
            h = encoder_output.hidden_states[-1]

        else:
            raise NotImplementedError(f"Forward not implemented for {self.model_class}")

        h = torch.nan_to_num(h)
        output = self.out_linear(h)

        return output
