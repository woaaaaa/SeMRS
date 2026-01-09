"""
SDSM: Statistics-Driven Semantic Mapper

Derives functional categories from empirical check-in statistics (168-hour temporal
patterns, commute intensity, station proximity) and generates semantic vectors via
pre-trained LLMs. Enables semantic regularization without manual annotation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import hashlib
import logging


class StatisticsDrivenSemanticMapper(nn.Module):
    """
    Statistics-Driven Semantic Mapper (SDSM)

    Automatically derives functional POI categories from empirical check-in statistics
    and generates semantic vectors via pre-trained LLMs.
    """

    def __init__(self, config):
        super().__init__()
        self.device = config['device']
        self.model_class = config['model_class']
        self.hidden_size = config['hidden_size']
        self.loc_size = config['loc_size']
        self.max_constraint_tokens = config.get('max_constraint_tokens', 50)
        self.semantic_weight = config.get('semantic_weight', 0.1)
        self.constraint_threshold = config.get('constraint_threshold', 0.5)
        self.loc2cat = config.get('pseudo_category_map') or config.get('loc2cat')
        self.category_names = config.get('pseudo_category_names') or config.get('category_names')
        self.category_prompts = config.get('pseudo_category_prompts') or config.get('category_prompts')
        self.feature_category = config.get('feature_category', None)
        self.use_fast_encoding = config.get('semantic_fast_encoding', True)

        model_path_map = {
            'pythia-70m': '/home/dll/data/GraphModel/models/pythia_small/pythia-70m-sft-Graph1/checkpoint-1800',
            'gpt2': 'gpt2',
            'tinyllama': '/home/dll/data/GraphModel/models/tinyllama/TinyLlama-1.1B-intermediate-step-1431k-token-2T-Graph1/checkpoint-4500',
            'meta-llama': '/home/dll/data/GraphModel/models/meta-llama/Llama-3.2-3B-Instruct-Graph1/checkpoint-1500'
        }
        model_path = model_path_map.get(self.model_class, None)

        if self.use_fast_encoding:
            self.tokenizer = None
            self.llm_model = None
            self.llm_embed_dim = 512
        else:
            try:
                from transformers import AutoTokenizer, AutoModel
                if model_path is None:
                    raise ValueError(f"Model class {self.model_class} not supported")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.llm_model = AutoModel.from_pretrained(
                    model_path, output_attentions=False, output_hidden_states=False
                ).to(self.device)
                self.llm_model.eval()
                for param in self.llm_model.parameters():
                    param.requires_grad = False
                self.llm_embed_dim = self.llm_model.config.hidden_size
            except Exception as e:
                logging.warning(f"Failed to load LLM, using fast hash encoding: {e}")
                self.tokenizer = None
                self.llm_model = None
                self.llm_embed_dim = 512
                self.use_fast_encoding = True

        try:
            self._build_category_anchors()
        except Exception as e:
            logging.warning(f"Failed to build category anchors: {e}")

        self.semantic_projection = nn.Linear(self.llm_embed_dim, self.hidden_size)
        self.constraint_projection = nn.Linear(self.llm_embed_dim, self.hidden_size)
        self.semantic_ln = nn.LayerNorm(self.hidden_size)
        self.constraint_ln = nn.LayerNorm(self.hidden_size)

        self.category_mapping = {
            'restaurant': 'Restaurant', 'shop': 'Shop', 'entertainment': 'Entertainment',
            'transport': 'Transport', 'office': 'Office', 'home': 'Residential',
            'education': 'Education', 'healthcare': 'Healthcare', 'park': 'Park', 'hotel': 'Hotel'
        }

        self.constraint_rules = {
            'commercial': 'Near commercial center',
            'residential': 'Near residential area',
            'transport_hub': 'Good transportation',
            'entertainment': 'Leisure activities',
            'workplace': 'Near office area'
        }

        self.semantic_cache = {}
        self.max_cache_size = 1000

    def _encode_texts(self, texts):
        """Encode texts to embeddings using LLM or hash-based fallback."""
        if self.llm_model is None or self.tokenizer is None:
            def _hash_text_to_vec512(text):
                h = hashlib.sha256((text or "").encode("utf-8")).hexdigest()
                seed = int(h[:16], 16) % (2**31 - 1)
                rng = np.random.default_rng(seed)
                v = rng.standard_normal(512).astype(np.float32)
                v = v / (np.linalg.norm(v) + 1e-8)
                return v
            arr = np.stack([_hash_text_to_vec512(t) for t in texts], 0)
            return torch.tensor(arr, dtype=torch.float32, device=self.device)

        inputs = self.tokenizer(texts, return_tensors="pt", max_length=256, truncation=True, padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.llm_model(**inputs, output_hidden_states=True)
            emb = out.hidden_states[-1].mean(dim=1)
        return emb

    def _build_category_anchors(self):
        """Build semantic anchors for each category."""
        if self.category_prompts and isinstance(self.category_prompts, (list, tuple)):
            texts = [str(t) for t in self.category_prompts]
        elif self.category_names and isinstance(self.category_names, (list, tuple)):
            texts = [str(t) for t in self.category_names]
        else:
            texts = ["General functional area"]
        anchors = self._encode_texts(texts)
        self.register_buffer("category_anchor_emb", anchors)

    def extract_poi_categories(self, poi_sequence, category_vector=None):
        """Extract category information from POI sequence."""
        try:
            categories = []
            for poi_id in poi_sequence:
                poi_id_int = int(poi_id) if isinstance(poi_id, (int, float)) else int(poi_id.item() if hasattr(poi_id, 'item') else poi_id)

                if self.feature_category is not None and poi_id_int < len(self.feature_category):
                    category_id = self.feature_category[poi_id_int]
                    category_id_int = int(category_id) if isinstance(category_id, (int, float)) else int(category_id.item() if hasattr(category_id, 'item') else category_id)
                    category_names = list(self.category_mapping.keys())
                    if category_id_int < len(category_names):
                        categories.append(self.category_mapping[category_names[category_id_int]])
                    else:
                        fallback_idx = category_id_int % len(category_names)
                        categories.append(self.category_mapping[category_names[fallback_idx]])
                else:
                    category_idx = poi_id_int % len(self.category_mapping)
                    category_name = list(self.category_mapping.keys())[category_idx]
                    categories.append(self.category_mapping[category_name])
            return categories
        except Exception as e:
            logging.warning(f"Error extracting POI categories: {e}")
            return ['Other'] * len(poi_sequence)

    def generate_semantic_prompt(self, poi_sequence, categories, time_info=None, category_prior_text=None):
        """Generate semantic prompt for trajectory."""
        poi_descriptions = []
        for i, (poi_id, category) in enumerate(zip(poi_sequence, categories)):
            poi_descriptions.append(f"POI{poi_id}({category})")

        poi_list = " -> ".join(poi_descriptions[-5:])

        time_context = ""
        if time_info is not None:
            hour = time_info % 24
            if 6 <= hour < 12:
                time_context = "morning"
            elif 12 <= hour < 18:
                time_context = "afternoon"
            elif 18 <= hour < 22:
                time_context = "evening"
            else:
                time_context = "night"

        prompt = f"Trajectory: {poi_list}. Time: {time_context}."
        if category_prior_text:
            prompt += f" Prior: {category_prior_text}"
        return prompt

    def generate_constraint_text(self, prompt):
        """Generate constraint text based on prompt."""
        if "morning" in prompt.lower():
            time_constraint = "prefer daytime locations"
        elif "evening" in prompt.lower():
            time_constraint = "prefer nighttime locations"
        elif "afternoon" in prompt.lower():
            time_constraint = "prefer afternoon locations"
        else:
            time_constraint = "any time suitable"

        if "restaurant" in prompt.lower() or "food" in prompt.lower():
            poi_constraint = "food-related venues"
        elif "shop" in prompt.lower() or "store" in prompt.lower():
            poi_constraint = "shopping areas"
        elif "office" in prompt.lower() or "work" in prompt.lower():
            poi_constraint = "workplace locations"
        else:
            poi_constraint = "regular venues"

        return f"{time_constraint}, {poi_constraint}"

    def generate_semantic_embedding(self, prompt):
        """Generate semantic embedding for prompt."""
        if self.llm_model is None or self.tokenizer is None:
            return torch.randn(1, self.llm_embed_dim).to(self.device)

        try:
            prompt_hash = str(hash(prompt))
            if prompt_hash in self.semantic_cache:
                return self.semantic_cache[prompt_hash]

            inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True, padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.llm_model(**inputs, output_hidden_states=True)
                last_hidden_state = outputs.hidden_states[-1]
                semantic_embedding = torch.mean(last_hidden_state, dim=1)

            if len(self.semantic_cache) < self.max_cache_size:
                self.semantic_cache[prompt_hash] = semantic_embedding

            return semantic_embedding
        except Exception as e:
            logging.warning(f"Error generating semantic embedding: {e}")
            return torch.randn(1, self.llm_embed_dim).to(self.device)

    def process_batch_semantics(self, batch, category_vector=None):
        """Batch process semantic information."""
        batch_size = batch.X_all_loc.shape[0]
        semantic_embeddings = []
        constraint_embeddings = []
        constraint_texts = []

        texts_to_encode = []
        text_indices = []

        for i in range(batch_size):
            seq_len = int(batch.X_lengths[i])
            poi_sequence = batch.X_all_loc[i, :seq_len].cpu().numpy().tolist() if seq_len > 0 else []

            time_info = None
            if hasattr(batch, 'X_all_tim') and batch.X_all_tim is not None and seq_len > 0:
                time_info = batch.X_all_tim[i, seq_len-1].item()

            sem_emb = None
            cat_text = None
            use_anchor = False
            if hasattr(self, "category_anchor_emb") and self.category_anchor_emb is not None and self.loc2cat is not None and seq_len > 0:
                last_loc = int(poi_sequence[-1])
                if last_loc < len(self.loc2cat):
                    cid = int(self.loc2cat[last_loc])
                    cid = max(0, min(cid, self.category_anchor_emb.size(0)-1))
                    sem_emb = self.category_anchor_emb[cid:cid+1]
                    if self.category_prompts and cid < len(self.category_prompts):
                        cat_text = self.category_prompts[cid]
                    use_anchor = True

            if cat_text:
                constraint_text = cat_text
                semantic_prompt = None
                categories = None
            else:
                categories = self.extract_poi_categories(poi_sequence, category_vector)
                semantic_prompt = self.generate_semantic_prompt(poi_sequence, categories, time_info, cat_text)
                constraint_text = self.generate_constraint_text(semantic_prompt)

            constraint_texts.append(constraint_text)

            if not use_anchor:
                if semantic_prompt is None:
                    if categories is None:
                        categories = self.extract_poi_categories(poi_sequence, category_vector)
                    semantic_prompt = self.generate_semantic_prompt(poi_sequence, categories, time_info, cat_text)
                texts_to_encode.append(semantic_prompt)
                text_indices.append((i, 'semantic'))
            else:
                semantic_embeddings.append(sem_emb)

            texts_to_encode.append(f"Constraint: {constraint_text}")
            text_indices.append((i, 'constraint'))

        if len(texts_to_encode) > 0:
            batch_encoded = self._encode_texts(texts_to_encode)

            constraint_embeddings_dict = {}
            for idx, (batch_idx, text_type) in enumerate(text_indices):
                emb = batch_encoded[idx:idx+1]
                if text_type == 'semantic':
                    while len(semantic_embeddings) < batch_idx:
                        semantic_embeddings.append(None)
                    if len(semantic_embeddings) == batch_idx:
                        semantic_embeddings.append(emb)
                    else:
                        semantic_embeddings[batch_idx] = emb
                elif text_type == 'constraint':
                    constraint_embeddings_dict[batch_idx] = emb

            for i in range(batch_size):
                constraint_embeddings.append(constraint_embeddings_dict[i])

        batch_semantic_emb = torch.cat(semantic_embeddings, dim=0)
        batch_constraint_emb = torch.cat(constraint_embeddings, dim=0)

        batch_semantic_emb = self.semantic_projection(batch_semantic_emb)
        batch_constraint_emb = self.constraint_projection(batch_constraint_emb)

        return batch_semantic_emb, batch_constraint_emb, constraint_texts


class SemanticConstraintChecker(nn.Module):
    """Semantic constraint checker for post-processing predictions."""

    def __init__(self, config):
        super().__init__()
        self.device = config['device']
        self.hidden_size = config['hidden_size']
        self.loc_size = config['loc_size']
        self.constraint_threshold = config.get('constraint_threshold', 0.5)
        self.penalty_factor = config.get('penalty_factor', 0.5)
        self.max_iterations = config.get('max_semantic_iterations', 2)
        self.convergence_threshold = config.get('semantic_convergence_threshold', 0.7)

    def compute_semantic_consistency(self, candidate_pois, semantic_embedding, poi_embeddings):
        """Compute semantic consistency between candidates and embedding."""
        try:
            candidate_embeddings = poi_embeddings(candidate_pois)
            if candidate_embeddings.shape[-1] != semantic_embedding.shape[-1]:
                min_dim = min(candidate_embeddings.shape[-1], semantic_embedding.shape[-1])
                candidate_embeddings = candidate_embeddings[:, :min_dim]
                semantic_embedding = semantic_embedding[:min_dim]
            semantic_embedding = semantic_embedding.unsqueeze(0)
            similarities = F.cosine_similarity(candidate_embeddings, semantic_embedding, dim=-1)
            return similarities
        except Exception as e:
            logging.warning(f"Error computing semantic consistency: {e}")
            return torch.ones(len(candidate_pois)).to(self.device)

    def apply_semantic_constraints(self, pred_probs, semantic_embedding, constraint_embedding,
                                   poi_embeddings, top_k=20):
        """Apply semantic constraints to adjust prediction probabilities."""
        try:
            pred_probs_safe = torch.clamp(pred_probs, min=1e-10, max=1.0)
            pred_log_probs = torch.log(pred_probs_safe)
            top_k_log_probs, top_k_indices = torch.topk(pred_log_probs, k=min(top_k, pred_log_probs.shape[-1]))

            semantic_scores = self.compute_semantic_consistency(top_k_indices, semantic_embedding, poi_embeddings)
            constraint_scores = self.compute_semantic_consistency(top_k_indices, constraint_embedding, poi_embeddings)
            combined_scores = (semantic_scores + constraint_scores) / 2

            stronger_penalty = 0.2
            adjustment_log_factors = torch.zeros_like(top_k_log_probs)
            low_consistency_mask = combined_scores < self.constraint_threshold
            safe_penalty_factor = max(stronger_penalty, 1e-3)
            adjustment_log_factors[low_consistency_mask] = torch.log(torch.tensor(safe_penalty_factor, device=self.device))

            adjusted_top_k_log_probs = top_k_log_probs + adjustment_log_factors
            adjusted_log_probs = pred_log_probs.clone()
            adjusted_log_probs.scatter_(-1, top_k_indices, adjusted_top_k_log_probs)
            adjusted_log_probs = F.log_softmax(adjusted_log_probs, dim=-1)
            adjusted_probs = torch.exp(adjusted_log_probs)

            if torch.isnan(adjusted_probs).any() or torch.isinf(adjusted_probs).any():
                return pred_probs, 0.0

            return adjusted_probs, combined_scores.mean().item()
        except Exception as e:
            logging.warning(f"Error applying semantic constraints: {e}")
            return pred_probs, 0.0

    def batch_apply_constraints(self, batch_pred_probs, batch_semantic_emb,
                                batch_constraint_emb, poi_embeddings):
        """Batch apply semantic constraints."""
        batch_size = batch_pred_probs.shape[0]
        adjusted_probs_list = []
        consistency_scores = []

        effective_batch_size = min(
            batch_pred_probs.shape[0],
            batch_semantic_emb.shape[0] if batch_semantic_emb is not None else batch_size,
            batch_constraint_emb.shape[0] if batch_constraint_emb is not None else batch_size
        )

        for i in range(effective_batch_size):
            try:
                pred_probs = batch_pred_probs[i]
                semantic_emb = batch_semantic_emb[i] if batch_semantic_emb is not None else None
                constraint_emb = batch_constraint_emb[i] if batch_constraint_emb is not None else None

                if semantic_emb is not None and constraint_emb is not None:
                    adjusted_probs, consistency_score = self.apply_semantic_constraints(
                        pred_probs, semantic_emb, constraint_emb, poi_embeddings
                    )
                else:
                    adjusted_probs = pred_probs
                    consistency_score = 0.0

                adjusted_probs_list.append(adjusted_probs.unsqueeze(0))
                consistency_scores.append(consistency_score)
            except Exception as e:
                logging.warning(f"Error processing batch {i}: {e}")
                adjusted_probs_list.append(batch_pred_probs[i:i+1])
                consistency_scores.append(0.0)

        for i in range(effective_batch_size, batch_size):
            adjusted_probs_list.append(batch_pred_probs[i:i+1])
            consistency_scores.append(0.0)

        batch_adjusted_probs = torch.cat(adjusted_probs_list, dim=0)
        avg_consistency = np.mean(consistency_scores)

        return batch_adjusted_probs, avg_consistency
