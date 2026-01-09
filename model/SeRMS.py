"""
SeRMS: Semantic-Regularized Multi-Granularity Spatial Representation Learning
for Next POI Recommendation

Core Modules:
- MLGE: Multi-Level Geohash Encoder
- SDSM: Statistics-Driven Semantic Mapper
- TPM: Temporal Preference Memory
- DIN: Dynamic Intent Mixture Network
"""

import logging
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .SpatialEncoder import SpatialEncoder
from .SDSM import StatisticsDrivenSemanticMapper


class TemporalAggregator(nn.Module):
    """Aggregates user historical POI visits across 168 time slots."""

    def __init__(self, config):
        super().__init__()
        self.time_slots = config.get('time_slots', 168)
        self.top_k = config.get('historical_top_k', 10)
        self.loc_emb_size = int(config['loc_emb_size'])
        self.hidden_size = int(config['hidden_size'])
        self.time_decay_tau = float(config.get('time_decay_tau', 7.0))

        att_dim = min(64, self.loc_emb_size // 2)
        self.q = nn.Linear(self.loc_emb_size, att_dim)
        self.k = nn.Linear(self.loc_emb_size, att_dim)
        self.v = nn.Linear(self.loc_emb_size, self.loc_emb_size)
        self.out = nn.Linear(self.loc_emb_size, self.loc_emb_size)

    def _compute_decay_vec(self, current_slot: int, device: torch.device) -> torch.Tensor:
        T = self.time_slots
        d = torch.zeros(T, device=device)
        if current_slot is None:
            return torch.ones(T, device=device)
        for s in range(T):
            f = (current_slot - s) % T
            b = (s - current_slot) % T
            day = min(f, b) / 24.0
            day = min(day / max(self.time_decay_tau, 1.0), 10.0)
            d[s] = torch.exp(torch.tensor(-day, device=device))
        return torch.clamp(d, min=0.01, max=1.0)

    def forward(self, user_historical_pois: Dict[int, torch.Tensor], emb_loc: nn.Embedding,
                user_order: List[int], current_time_slots: Optional[List[int]] = None) -> torch.Tensor:
        device = next(emb_loc.parameters()).device
        B = len(user_order)
        cache = {}
        outs = []

        hist_batch = []
        for uid in user_order:
            hist = user_historical_pois.get(uid, torch.zeros(self.time_slots, self.top_k, dtype=torch.long))
            hist_batch.append(hist.to(device))

        for i, uid in enumerate(user_order):
            cur_slot = None
            if current_time_slots is not None and i < len(current_time_slots):
                cur_slot = int(current_time_slots[i])
            key = (uid, cur_slot)
            if key in cache:
                outs.append(cache[key])
                continue

            hist = hist_batch[i]
            decay = self._compute_decay_vec(cur_slot, device)
            slot_vecs = []

            for s in range(self.time_slots):
                ids = hist[s]
                valid = (ids > 0) & (ids < emb_loc.num_embeddings)
                if valid.any():
                    vecs = emb_loc(ids[valid])
                    q, k, v = self.q(vecs), self.k(vecs), self.v(vecs)
                    att = torch.matmul(q, k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
                    att = torch.clamp(att, -10.0, 10.0)
                    w = F.softmax(att, dim=-1)
                    pooled = torch.matmul(w, v).mean(dim=0)
                    slot = self.out(pooled)
                else:
                    slot = torch.zeros(self.loc_emb_size, device=device)
                slot = slot * decay[s]
                slot_vecs.append(slot)
            user_hist = torch.stack(slot_vecs, dim=0)
            cache[key] = user_hist
            outs.append(user_hist)
        return torch.stack(outs, dim=0)


class TemporalPatternEncoder(nn.Module):
    """Encodes 168-slot temporal patterns using BiGRU."""

    def __init__(self, config):
        super().__init__()
        self.loc_emb_size = int(config['loc_emb_size'])
        self.hidden_size = int(config['hidden_size'])
        self.time_slots = int(config.get('time_slots', 168))
        self.in_proj = nn.Linear(self.loc_emb_size, self.hidden_size)
        self.gru = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size // 2,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(self.hidden_size)
        self.out = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        x = torch.clamp(self.in_proj(x), -10.0, 10.0)
        x, _ = self.gru(x)
        x = self.norm(x)
        x = torch.clamp(self.out(x), -10.0, 10.0)
        return x


class TemporalFusionModule(nn.Module):
    """Fuses current trajectory with historical temporal patterns via gating."""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = int(config['hidden_size'])
        self.time_slots = int(config.get('time_slots', 168))
        self.time_window = int(config.get('time_window', 24))
        self.gate = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def _ctx_for_sample(self, hpe_row: torch.Tensor, cur_slot: Optional[int]) -> torch.Tensor:
        if cur_slot is None:
            return hpe_row.mean(dim=0, keepdim=True)
        rel = []
        half = self.time_window // 2
        T = hpe_row.size(0)
        for off in range(-half, half + 1):
            s = (cur_slot + off) % T
            rel.append(hpe_row[s:s+1, :])
        return torch.mean(torch.stack(rel, dim=0), dim=0)

    def forward(self, cur_traj: torch.Tensor, hpe: torch.Tensor,
                current_time_slots: Optional[List[int]] = None) -> torch.Tensor:
        B, L, H = cur_traj.shape
        outs = []
        for i in range(B):
            cur_slot = None
            if current_time_slots is not None and i < len(current_time_slots):
                cur_slot = int(current_time_slots[i])
            ctx = self._ctx_for_sample(hpe[i], cur_slot)
            ctx = ctx.expand(L, -1)
            g = self.gate(torch.cat([cur_traj[i], ctx], dim=-1))
            fused = self.fuse(torch.cat([(1 - g) * cur_traj[i], g * ctx], dim=-1))
            outs.append(fused.unsqueeze(0))
        return torch.cat(outs, dim=0)


class TPM(nn.Module):
    """
    Temporal Preference Memory (TPM)

    Builds 168-slot user-specific periodic memory aggregating top-K visited POIs
    per hourly slot with exponential time decay, capturing long-term weekly routines.
    """

    def __init__(self, config):
        super().__init__()
        self.use_tpm = bool(config.get('use_tpm', True))
        if self.use_tpm:
            self.aggregator = TemporalAggregator(config)
            self.encoder = TemporalPatternEncoder(config)
            self.fusion = TemporalFusionModule(config)

    def forward(self, user_historical_pois: Dict[int, torch.Tensor],
                current_trajectory_emb: torch.Tensor,
                emb_loc_layer: nn.Embedding, user_order: List[int],
                current_time_slots: Optional[List[int]] = None) -> torch.Tensor:
        if not self.use_tpm or user_historical_pois is None:
            return current_trajectory_emb
        try:
            hist = self.aggregator(user_historical_pois, emb_loc_layer, user_order, current_time_slots)
            encoded = self.encoder(hist)
            fused = self.fusion(current_trajectory_emb, encoded, current_time_slots)
            return fused
        except Exception as e:
            logging.warning(f'TPM error, falling back: {e}')
            return current_trajectory_emb


class DIN(nn.Module):
    """
    Dynamic Intent Mixture Network (DIN)

    Models heterogeneous mobility intents via mixture-of-experts with
    orthogonality and diversity regularization.
    """

    def __init__(self, hidden_size: int, num_intents: int, loc_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_intents = num_intents
        self.loc_size = loc_size

        self.intent_emb = nn.Parameter(torch.randn(num_intents, 64))
        nn.init.orthogonal_(self.intent_emb)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size + 64, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 128)
            ) for _ in range(num_intents)
        ])
        self.heads = nn.ModuleList([nn.Linear(128, loc_size) for _ in range(num_intents)])
        self.gate = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, num_intents))

    def forward(self, h, mode='train'):
        logits_list = []
        for i in range(self.num_intents):
            e = self.intent_emb[i].unsqueeze(0).expand(h.size(0), -1)
            z = self.experts[i](torch.cat([h, e], dim=-1))
            logits_list.append(self.heads[i](z))

        gate = F.softmax(self.gate(h), dim=1)
        logits = torch.zeros_like(logits_list[0])
        for i in range(self.num_intents):
            logits = logits + gate[:, i:i+1] * logits_list[i]

        loss = torch.tensor(0.0, device=h.device)
        if mode == 'train':
            # Orthogonality loss
            q = F.normalize(self.intent_emb, dim=1)
            G = torch.matmul(q, q.t())
            I = torch.eye(self.num_intents, device=h.device)
            orth = F.mse_loss(G, I)

            # Diversity loss
            div = 0.0
            cnt = 0
            avgs = [lg.mean(dim=0) for lg in logits_list]
            for i in range(self.num_intents):
                for j in range(i+1, self.num_intents):
                    sim = F.cosine_similarity(avgs[i].unsqueeze(0), avgs[j].unsqueeze(0)).abs()
                    div += sim
                    cnt += 1
            if cnt > 0:
                div = div / cnt
            loss = orth + div

        return logits, loss


class SeRMS(nn.Module):
    """
    SeRMS: Semantic-Regularized Multi-Granularity Spatial Representation Learning

    A hierarchical framework for next POI recommendation with four key modules:
    - MLGE: Multi-Level Geohash Encoder (in SpatialEncoder)
    - SDSM: Statistics-Driven Semantic Mapper
    - TPM: Temporal Preference Memory
    - DIN: Dynamic Intent Mixture Network
    """

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.loc_size = int(config['loc_size'])
        self.user_size = int(config['user_size'])
        self.hidden_size = int(config['hidden_size'])
        self.device = config.get('device', 'cuda:0')

        self.use_sdsm = bool(
            config.get('use_agent_semantic', False)
            or config.get('use_semantic_agent', False)
            or config.get('use_semantic', False)
        )

        self.category_cnt = int(config.get('category_cnt', 1))
        self.has_pseudo_category = 'pseudo_category_map' in config and isinstance(config['pseudo_category_map'], list)
        if self.has_pseudo_category:
            loc2cat = torch.tensor(config['pseudo_category_map'], dtype=torch.long, device=self.device)
            assert int(loc2cat.numel()) == int(self.loc_size)
            self.register_buffer('loc2cat', loc2cat, persistent=False)
        else:
            self.loc2cat = None

        # MLGE + Base Spatial Encoder
        model_class = config.get('model_class', 'pythia-70M')
        self.spatial_encoder = SpatialEncoder(
            model_path=f"/home/liux/MobilityLLM/params/{model_class}",
            loc_size=self.loc_size,
            device=self.device,
            output_size=self.hidden_size,
            model_class=model_class,
            learnable_param_size=int(config.get('learnable_param_size', 1)),
            category_size=int(self.category_cnt),
        )

        self.use_mlge = bool(config.get('use_v2_hlem', True))
        self.use_base_semantic = bool(config.get('use_v2_semantic', True))

        # TPM: Temporal Preference Memory
        self.use_tpm = bool(config.get('use_agent_hlem', True))
        if self.use_tpm:
            tpm_cfg = {
                'use_tpm': True,
                'time_slots': int(config.get('time_slots', 168)),
                'historical_top_k': int(config.get('historical_top_k', 10)),
                'loc_emb_size': int(config['loc_emb_size']),
                'hidden_size': self.hidden_size,
                'user_emb_size': int(config['user_emb_size']),
                'time_decay_tau': float(config.get('time_decay_tau', 7.0)),
                'time_window': int(config.get('time_window', 24)),
            }
            self.tpm = TPM(tpm_cfg)
            self.tpm_scale = nn.Parameter(torch.tensor(0.6))

        # SDSM: Statistics-Driven Semantic Mapper
        if self.use_sdsm:
            sdsm_cfg = {
                'device': self.device,
                'model_class': model_class,
                'hidden_size': self.hidden_size,
                'loc_size': self.loc_size,
                'max_constraint_tokens': int(config.get('max_constraint_tokens', 50)),
                'semantic_weight': float(config.get('semantic_weight', 0.15)),
                'constraint_threshold': float(config.get('constraint_threshold', 0.5)),
                'category_size': int(self.category_cnt),
                'pseudo_category_map': config.get('pseudo_category_map', None),
                'pseudo_category_names': config.get('pseudo_category_names', None),
                'pseudo_category_prompts': config.get('pseudo_category_prompts', None),
                'feature_category': config.get('feature_category', None),
                'semantic_fast_encoding': bool(config.get('semantic_fast_encoding', True)),
            }
            self.sdsm = StatisticsDrivenSemanticMapper(sdsm_cfg)
            self.semantic_to_spatial = nn.Linear(self.hidden_size, self.hidden_size)
            self.semantic_fusion = nn.MultiheadAttention(
                embed_dim=self.hidden_size, num_heads=8, dropout=0.1, batch_first=True
            )
            self.semantic_norm = nn.LayerNorm(self.hidden_size)
            self.sdsm_weight = float(config.get('semantic_weight', 0.15))

        # DIN: Dynamic Intent Mixture Network
        self.use_din = bool(config.get('use_intent', True))
        if self.use_din:
            self.din = DIN(self.hidden_size, int(config.get('num_intents', 4)), self.loc_size)
            self.adaptive_intent_gate = bool(config.get('adaptive_intent_gate', False))
            if self.adaptive_intent_gate:
                self.intent_gate_mlp = nn.Sequential(
                    nn.Linear(self.hidden_size, 64), nn.ReLU(), nn.Linear(64, 1)
                )
            else:
                self.intent_fusion_weight = nn.Parameter(torch.tensor(0.3))

        # Embeddings & Prediction Head
        self.emb_user = nn.Embedding(self.user_size, int(config['user_emb_size']))
        self.emb_loc = nn.Embedding(self.loc_size, int(config['loc_emb_size']))
        self.dense = nn.Linear(self.hidden_size + int(config['user_emb_size']), self.loc_size)

        # Loss weights
        self.lambda_din = float(config.get('lambda_intent', 0.1))
        self.lambda_base_semantic = float(config.get('lambda_v2_semantic', 0.15))
        self.lambda_sdsm = float(config.get('lambda_agent_semantic', 0.05))
        self.category_vector = config.get('category_vector', None)

    @staticmethod
    def _per_sample_time_slots(batch) -> List[int]:
        slots = []
        if hasattr(batch, 'X_all_tim') and hasattr(batch, 'X_lengths'):
            B = batch.X_all_tim.size(0)
            for i in range(B):
                L = int(batch.X_lengths[i])
                if L <= 0:
                    slots.append(0)
                else:
                    t = float(batch.X_all_tim[i, L-1].item())
                    hour = int(t) % 24
                    weekday = (int(t) // 24) % 7
                    slots.append((weekday * 24 + hour) % 168)
        else:
            return None
        return slots

    @staticmethod
    def _flatten_by_lengths(tensors_list: List[torch.Tensor], lengths: List[int]) -> torch.Tensor:
        out = []
        for i, t in enumerate(tensors_list):
            out.append(t[: lengths[i], :])
        return torch.cat(out, dim=0)

    def forward(self, batch, mode: str = 'train', ablation_config: Optional[Dict] = None,
                user_historical_pois=None):
        if ablation_config is None:
            ablation_config = {}

        use_mlge = ablation_config.get('use_v2_hlem', self.use_mlge)
        use_base_semantic = ablation_config.get('use_v2_semantic', self.use_base_semantic)
        use_tpm = ablation_config.get('use_agent_hlem', self.use_tpm)
        use_sdsm = ablation_config.get('use_agent_semantic', self.use_sdsm)
        use_din = ablation_config.get('use_intent', self.use_din)
        module_order = ablation_config.get('agent_order', 'semantic_first')

        locs = batch.X_all_loc
        tims = batch.X_all_tim
        labels = batch.Y_location
        users = batch.X_users
        B = locs.size(0)
        all_len = batch.X_lengths
        cur_len = batch.target_lengths
        valid_len = torch.tensor(all_len, dtype=torch.long, device=self.device)

        if self.loc2cat is not None:
            category = self.loc2cat[locs]
        else:
            category = batch.X_all_loc_category
        geohash = batch.X_all_geohash

        # Step 1: MLGE Spatial Encoding
        base_ablate = {'wo_hlem': not use_mlge, 'wo_semantic': not use_base_semantic}
        spatial_out = self.spatial_encoder.forward_suffix(
            x=locs, valid_len=valid_len, time=tims.float(), category=category, geohash_=geohash,
            tokens=self.spatial_encoder.cls_token, ablation_config=base_ablate
        )
        S = self.spatial_encoder.learnable_param_size
        spatial_out = spatial_out[:, :-S, :]

        cur_trajs, anchors = [], []
        for i in range(B):
            s = all_len[i] - cur_len[i]
            e = all_len[i]
            seg = spatial_out[i, s:e, :]
            cur_trajs.append(seg)
            anchors.append(seg.mean(dim=0, keepdim=True))

        maxL = max([int(l) for l in cur_len])
        padded = []
        for seg in cur_trajs:
            if seg.size(0) < maxL:
                pad = torch.zeros(maxL - seg.size(0), seg.size(1), device=seg.device)
                seg = torch.cat([seg, pad], dim=0)
            padded.append(seg.unsqueeze(0))
        cur_traj_batch = torch.cat(padded, dim=0)
        anchor_batch = torch.cat(anchors, dim=0)
        final_out = self._flatten_by_lengths([t for t in cur_traj_batch], [int(l) for l in cur_len])

        din_loss = torch.tensor(0.0, device=self.device)
        sdsm_loss = torch.tensor(0.0, device=self.device)
        per_slots = self._per_sample_time_slots(batch)
        per_slots = [int(x) % 168 if x is not None else 0 for x in (per_slots or [0]*B)]

        def apply_sdsm(final_out_flat, cur_traj_batch, cur_len_list):
            nonlocal sdsm_loss
            if not (use_sdsm and hasattr(self, 'sdsm')):
                return final_out_flat
            try:
                sem_emb, cons_emb, _ = self.sdsm.process_batch_semantics(batch, self.category_vector)
                sem_norm = F.normalize(sem_emb, dim=1)
                anc_norm = F.normalize(anchor_batch.detach(), dim=1)
                cos = (sem_norm * anc_norm).sum(dim=1)
                sdsm_loss = (1 - cos).mean()

                sem_proj = self.semantic_to_spatial(sem_emb)
                sem_exp = sem_proj.unsqueeze(1).expand(-1, cur_traj_batch.size(1), -1)
                fused, _ = self.semantic_fusion(cur_traj_batch, sem_exp, sem_exp)
                cur_traj_new = self.semantic_norm(cur_traj_batch + fused * self.sdsm_weight)
                return self._flatten_by_lengths([t for t in cur_traj_new], [int(l) for l in cur_len_list])
            except Exception as e:
                logging.warning(f'[SDSM] Processing failed: {e}')
                return final_out_flat

        def apply_tpm(flat_out, cur_len):
            if not (use_tpm and hasattr(self, 'tpm')):
                return flat_out

            device = flat_out.device
            dtype = flat_out.dtype

            if torch.is_tensor(cur_len):
                cur_len = [int(x) for x in cur_len.tolist()]
            else:
                cur_len = [int(x) for x in cur_len]
            B = len(cur_len)
            hidden = flat_out.size(-1)
            max_cur_len = max(cur_len) if B > 0 else 1

            repacked = []
            start = 0
            for i in range(B):
                Li = cur_len[i]
                seg = flat_out[start:start + Li, :] if Li > 0 else torch.zeros(0, hidden, device=device, dtype=dtype)
                start += Li
                if seg.dim() == 2:
                    seg = seg.unsqueeze(0)
                if seg.size(1) < max_cur_len:
                    pad_len = max_cur_len - seg.size(1)
                    pad = torch.zeros(1, pad_len, hidden, device=device, dtype=dtype)
                    seg = torch.cat([seg, pad], dim=1)
                elif seg.size(1) > max_cur_len:
                    seg = seg[:, :max_cur_len, :]
                repacked.append(seg)

            rec_batch = torch.cat(repacked, dim=0) if len(repacked) > 0 else torch.zeros(1, max_cur_len, hidden, device=device, dtype=dtype)
            users_list = batch.X_users.cpu().tolist()

            try:
                tpm_out = self.tpm(
                    user_historical_pois=user_historical_pois,
                    current_trajectory_emb=rec_batch,
                    emb_loc_layer=self.emb_loc,
                    user_order=users_list,
                    current_time_slots=per_slots,
                )

                fused_flat = []
                for i in range(B):
                    Li = cur_len[i]
                    if Li > 0:
                        fused_flat.append(tpm_out[i, :Li, :])
                tpm_flat = torch.cat(fused_flat, dim=0) if len(fused_flat) > 0 else torch.zeros_like(flat_out)
                return flat_out + tpm_flat * self.tpm_scale
            except Exception as e:
                logging.warning(f'[TPM] Processing failed: {e}')
                return flat_out

        # Module order control
        if module_order == 'hlem_first':
            final_out = apply_tpm(final_out, cur_len)
            start = 0
            new_list = []
            for i in range(B):
                L = int(cur_len[i])
                seg = final_out[start:start+L, :]
                if L < maxL:
                    seg = torch.cat([seg, torch.zeros(maxL-L, seg.size(1), device=seg.device)], dim=0)
                new_list.append(seg.unsqueeze(0))
                start += L
            cur_traj_batch = torch.cat(new_list, dim=0)
            final_out = apply_sdsm(final_out, cur_traj_batch, cur_len)
        else:
            final_out = apply_sdsm(final_out, cur_traj_batch, cur_len)
            start = 0
            new_list = []
            for i in range(B):
                L = int(cur_len[i])
                seg = final_out[start:start+L, :]
                if L < maxL:
                    seg = torch.cat([seg, torch.zeros(maxL-L, seg.size(1), device=seg.device)], dim=0)
                new_list.append(seg.unsqueeze(0))
                start += L
            cur_traj_batch = torch.cat(new_list, dim=0)
            final_out = apply_tpm(final_out, cur_len)

        # Base prediction head
        user_emb = self.emb_user(users)
        all_user = user_emb[0].unsqueeze(0).repeat(int(cur_len[0]), 1)
        for i in range(1, B):
            all_user = torch.cat([all_user, user_emb[i].unsqueeze(0).repeat(int(cur_len[i]), 1)], dim=0)
        pred_in = torch.cat([final_out, all_user], dim=1)
        base_logits = self.dense(pred_in)

        # DIN
        intent_logits = None
        if use_din and hasattr(self, 'din'):
            intent_logits, din_loss = self.din(final_out, mode=mode)

        # Fusion
        if intent_logits is not None:
            if hasattr(self, 'adaptive_intent_gate') and self.adaptive_intent_gate:
                alpha_b = torch.sigmoid(self.intent_gate_mlp(anchor_batch)).squeeze(-1)
                alpha_rep = []
                for i in range(B):
                    alpha_rep.append(alpha_b[i].repeat(int(cur_len[i])))
                alpha_rep = torch.cat(alpha_rep, dim=0).unsqueeze(1)
                logits = (1 - alpha_rep) * base_logits + alpha_rep * intent_logits
            else:
                a = torch.sigmoid(self.intent_fusion_weight)
                logits = (1 - a) * base_logits + a * intent_logits
        else:
            logits = base_logits

        outputs = {'logits': logits}

        if mode == 'train':
            ce = F.cross_entropy(logits, labels)
            total = ce + self.lambda_din * din_loss + self.lambda_sdsm * sdsm_loss
            outputs['loss'] = total
            outputs['loss_details'] = {
                'ce': float(ce.item()),
                'din': float(din_loss.item() if isinstance(din_loss, torch.Tensor) else 0.0),
                'sdsm': float(sdsm_loss.item() if isinstance(sdsm_loss, torch.Tensor) else 0.0),
                'total': float(total.item()),
            }
        return outputs

    def get_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
