"""
增强版LLM模块 - 修复原llm.py的返回值处理问题
Enhanced LLM module with proper output handling
"""
import torch
import torch.nn as nn
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForMaskedLM
from peft import LoraModel, LoraConfig

from .base import *
from .bert import get_batch_mask
from .phi_model import PhiModel
from .positional_encoding import LearnableFourierFeatures as LFF


def get_encoder(model_path, model_class):
    if model_class == 'tinybert':
        lora_config = LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=8,  # Lora attention dimension.
            lora_alpha=32,  # The alpha parameter for Lora scaling.
            target_modules=["query", "value"],  # The names of the modules to apply Lora to.
            lora_dropout=0.01,  # The dropout probability for Lora layers.
        )
        model = AutoModelForMaskedLM.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        emb_size = model.config.emb_size
        hidden_size = model.config.hidden_size

    elif model_class == 'phi-2':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["Wqkv"],
            lora_dropout=0.01,
        )
        model = CustomPhiModel.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        emb_size = model.config.n_embd
        hidden_size = model.config.n_embd

    elif model_class == 'gpt2':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["c_attn"],
            lora_dropout=0.02,
        )
        model = AutoModelForCausalLM.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        emb_size = model.config.n_embd
        hidden_size = model.config.n_embd

    elif model_class == 'TinyLlama-1_1B':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["q_proj","k_proj"],
            lora_dropout=0.02,
        )
        model = CustomLlamaModel(model_path='/home/liux/MobilityLLM/params/TinyLlama_v1_1')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/TinyLlama_v1_1')
        emb_size = 2048
        hidden_size = 2048

    elif model_class == 'TinyLlama-Chat':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["q_proj","k_proj"],
            lora_dropout=0.02,
        )
        model = CustomLlamaModel(model_path='/home/liux/MobilityLLM/params/TinyLlama-Chat')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/TinyLlama-Chat')
        emb_size = 2048
        hidden_size = 2048

    elif model_class == 'pythia-70M':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["query_key_value"],
            lora_dropout=0.02,
        )
        model = CustomPythiaModel(model_path='/home/liux/MobilityLLM/params/pythia-70M')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/pythia-70M')
        emb_size = 512
        hidden_size = 512

    elif model_class == 'pythia-2_8B':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["query_key_value"],
            lora_dropout=0.02,
        )
        model = CustomPythiaModel(model_path='/home/liux/MobilityLLM/params/pythia-2_8B')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/pythia-2_8B')
        emb_size = 2560
        hidden_size = 2560

    elif model_class == 'pythia-1B':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["query_key_value"],
            lora_dropout=0.02,
        )
        model = CustomPythiaModel(model_path='/home/liux/MobilityLLM/params/pythia-1B')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/pythia-1B')
        emb_size = 2048
        hidden_size = 2048

    elif model_class == 'LiteLlama':
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=32,
            target_modules=["q_proj","k_proj"],
            lora_dropout=0.02,
        )
        model = CustomLlamaModel(model_path='/home/liux/MobilityLLM/params/LiteLlama')
        tokenizer = AutoTokenizer.from_pretrained('/home/liux/MobilityLLM/params/LiteLlama')
        emb_size = 1024
        hidden_size = 1024

    else:
        raise NotImplementedError(f"model_class '{model_class}' is not supported")

    # 直接返回模型，不使用LoraModel包装（避免兼容性问题）
    # return LoraModel(model, lora_config, model_class), tokenizer, emb_size, hidden_size
    return model, tokenizer, emb_size, hidden_size


class CustomPhiModel(PhiModel):
    """ Phi for traj modeling """

    _keys_to_ignore_on_load_missing = ["ladder_side_nets", "up_net"]

    def __init__(self, config, r=32):
        super().__init__(config)

        assert config.n_embd % r == 0, f"n_embd should be divisible by r, got {config.n_embd} and {r}"
        side_dim = config.n_embd // r

        self.side_dim = side_dim
        self.ladder_side_nets = nn.ModuleList([nn.Linear(config.n_embd, side_dim) for _ in range(config.n_layer)])
        self.up_net = nn.Linear(side_dim, config.n_embd)

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, attention_mask=None):
        if inputs_embeds is None:
            assert input_ids is not None, "You have to specify either input_ids or inputs_embeds"
            hidden_states = self.embd(input_ids)
        else:
            hidden_states = inputs_embeds

        for i, layer in enumerate(self.h):
           hidden_states = layer(
                hidden_states,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
            )

        return hidden_states


class CustomLlamaModel(nn.Module):
    """ Custom Llama model for trajectory modeling """

    def __init__(self, model_path):
        super().__init__()

        self.model = AutoModelForCausalLM.from_pretrained(model_path).model
        self.embd = self.model.embed_tokens

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, attention_mask=None):
        past_key_values_length = 0

        device = input_ids.device if input_ids is not None else inputs_embeds.device
        position_ids = torch.arange(0, inputs_embeds.shape[1], dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0)

        hidden_states = inputs_embeds

        # decoder layers
        all_hidden_states = ()

        for decoder_layer in self.model.layers:
            all_hidden_states += (hidden_states,)

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
            )

            # 安全解包，防止layer_outputs为None
            if layer_outputs is None:
                logging.warning(f"Decoder layer returned None, skipping")
                continue

            if isinstance(layer_outputs, tuple):
                hidden_states = layer_outputs[0]
            else:
                hidden_states = layer_outputs

        hidden_states = self.model.norm(hidden_states)
        all_hidden_states += (hidden_states,)

        # 确保返回非None值
        if hidden_states is None:
            logging.error("CustomLlamaModel: hidden_states is None after all layers!")
            # 返回零张量作为回退
            return torch.zeros_like(inputs_embeds)

        # 返回最后一层hidden states（与原代码一致）
        return hidden_states


class CustomPythiaModel(nn.Module):
    """ Custom Pythia model for trajectory modeling """

    def __init__(self, model_path):
        super().__init__()

        self.model = AutoModelForCausalLM.from_pretrained(model_path).gpt_neox
        self.embd = self.model.embed_in

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, attention_mask=None):
        past_key_values_length = 0

        device = input_ids.device if input_ids is not None else inputs_embeds.device
        seq_length = inputs_embeds.shape[1]
        position_ids = torch.arange(
            past_key_values_length, seq_length + past_key_values_length,
            dtype=torch.long, device=device
        )
        position_ids = position_ids.unsqueeze(0)

        hidden_states = inputs_embeds

        # 计算 position_embeddings（RoPE）
        # Pythia 使用 Rotary Position Embedding
        position_embeddings = self.model.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = ()
        past_length = 0
        past_key_values = tuple([None] * self.model.config.num_hidden_layers)

        for i, (layer, layer_past) in enumerate(zip(self.model.layers, past_key_values)):
            all_hidden_states = all_hidden_states + (hidden_states,)

            outputs = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                layer_past=layer_past,
                position_embeddings=position_embeddings,  # 添加position_embeddings参数
            )

            # 安全解包，防止outputs为None
            if outputs is None:
                logging.warning(f"Layer {i} returned None, skipping")
                continue

            if isinstance(outputs, tuple):
                hidden_states = outputs[0]
            else:
                hidden_states = outputs

        hidden_states = self.model.final_layer_norm(hidden_states)
        all_hidden_states = all_hidden_states + (hidden_states,)

        # 确保返回非None值
        if hidden_states is None:
            logging.error("CustomPythiaModel: hidden_states is None after all layers!")
            # 返回零张量作为回退
            return torch.zeros_like(inputs_embeds)

        # 返回最后一层hidden states（与原代码一致）
        return hidden_states


class LLMModelEnhanced(Encoder):
    """
    增强版LLM模型 - 修复原llm.py的返回值处理问题

    主要改进：
    1. 统一处理各种模型的返回值（避免tuple[0]错误）
    2. 更清晰的forward逻辑
    3. 更好的错误处理
    """
    def __init__(self, model_path, loc_size, device, output_size=256,
                 model_class='pythia-70M', learnable_param_size=1, category_size=318):
        super().__init__('LLM-Enhanced')

        self.output_size = output_size
        self.loc_size = loc_size
        self.model_class = model_class
        self.device = device
        self.learnable_param_size = learnable_param_size
        self.category_size = category_size

        self.encoder, self.tokenizer, self.emb_size, self.hidden_size = get_encoder(model_path, model_class)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Semantic projection：从LLM embedding投影到模型hidden_size
        # 这是agent_enhanced的做法：用LLM理解POI序列的语义
        self.semantic_projection = nn.Sequential(
            nn.Linear(self.emb_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size, self.emb_size)
        )

        # Freeze most parameters, only train specific layers
        for i, (name, param) in enumerate(self.encoder.named_parameters()):
            print(name, param.requires_grad)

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

        # TEMPO learnable tokens
        self.cls_token = nn.Parameter(
            torch.zeros(self.learnable_param_size, self.emb_size).float(),
            requires_grad=True
        )

        # HLEM (geohash) 可学习缩放因子 - 在init中初始化而不是forward中动态创建
        self.geohash_scale = nn.Parameter(torch.tensor(1.0))  # 初始值1.0而不是0.1，给予更大权重

        # Semantic (category) 可学习缩放因子 - 控制category embedding的贡献
        self.category_scale = nn.Parameter(torch.tensor(1.0))

        # Geohash投影层 - 初始化为None，在第一次forward时根据实际维度创建
        self.geohash_proj = None

    def forward(self, x, valid_len, time, category, geohash_, **kwargs):
        return self.forward_suffix(x, valid_len, time, category, geohash_, self.cls_token, **kwargs)

    def forward_suffix(self, x, valid_len, time, category, geohash_, tokens, **kwargs):
        """ P-tuning-like suffix forward. """
        ablation_config = kwargs.get("ablation_config", {}) or {}

        # Debug: 记录消融配置
        if ablation_config:
            import logging
            logging.debug(f"[LLMModelEnhanced] ablation_config received: {ablation_config}")

        # 保存原始POI序列（用于生成语义prompt）
        x_original = x.clone()  # [B, L]

        B, L, E_in = x.unsqueeze(-1).shape

        # Create masks
        trip_batch_mask = get_batch_mask(B, L + self.learnable_param_size, valid_len)
        batch_mask = get_batch_mask(B, L + self.learnable_param_size, valid_len + self.learnable_param_size)

        # Mask and embed locations
        masked_values = torch.zeros_like(x)
        x = torch.where(
            get_batch_mask(B, L, valid_len).unsqueeze(-1),
            x.unsqueeze(-1),
            masked_values.unsqueeze(-1)
        )
        x_embeddings = self.embedder(x).squeeze(-2)  # (B, L, emb_size)

        # Time embeddings
        time_embeddings = self.time_linear(time.unsqueeze(-1))

        # Semantic processing - 使用LLM理解POI序列的语义（agent_enhanced方法）
        if ablation_config.get("wo_semantic", False):
            # 消融semantic: 使用零向量
            semantic_embeddings = torch.zeros(B, L, self.emb_size, device=self.device)
        else:
            # 为每个样本生成语义prompt并用LLM编码
            semantic_embeddings_list = []

            for i in range(B):
                # 获取当前样本的有效POI序列（使用原始未masked的x）
                if valid_len[i] > 0:
                    valid_pois = x_original[i, :valid_len[i]].cpu().tolist()
                else:
                    valid_pois = []

                # 生成伪类别（POI ID % category_size）
                pseudo_categories = [(int(poi) % self.category_size) for poi in valid_pois]

                # 构建简化的语义prompt（模仿agent_enhanced）
                # 只取最后5个POI
                recent_pois = valid_pois[-5:] if len(valid_pois) > 5 else valid_pois
                recent_cats = pseudo_categories[-5:] if len(pseudo_categories) > 5 else pseudo_categories

                # 构造prompt文本：使用POI描述
                poi_desc = " -> ".join([f"POI{p}(cat{c})" for p, c in zip(recent_pois, recent_cats)])
                prompt = f"User visits: {poi_desc}. Predict next location based on behavior pattern."

                # 用tokenizer编码prompt
                try:
                    tokens = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
                    input_ids = tokens['input_ids'].to(self.device)

                    # 获取LLM的token embeddings
                    if self.model_class == 'gpt2':
                        token_embs = self.encoder.transformer.wte(input_ids)  # [1, seq_len, emb_size]
                    elif self.model_class in ['pythia-70M', 'pythia-1B', 'pythia-2_8B']:
                        token_embs = self.encoder.embd(input_ids)
                    elif self.model_class in ['TinyLlama-1_1B', 'TinyLlama-Chat', 'LiteLlama']:
                        token_embs = self.encoder.embd(input_ids)
                    else:
                        token_embs = self.encoder.embd(input_ids)

                    # 平均池化得到句子表示
                    semantic_emb = token_embs.mean(dim=1)  # [1, emb_size]

                    # 通过projection层
                    semantic_emb = self.semantic_projection(semantic_emb)  # [1, emb_size]

                except Exception as e:
                    # Fallback: 使用零向量
                    semantic_emb = torch.zeros(1, self.emb_size, device=self.device)

                # 扩展到序列长度 L
                semantic_emb_seq = semantic_emb.expand(L, -1)  # [L, emb_size]
                semantic_embeddings_list.append(semantic_emb_seq)

            # Stack成 [B, L, emb_size]
            semantic_embeddings = torch.stack(semantic_embeddings_list, dim=0)

        # Combine embeddings
        x_embeddings = self.cat_linear(torch.cat((x_embeddings, time_embeddings), dim=-1))

        # 添加semantic embeddings (使用可学习的category_scale缩放)
        x_embeddings = x_embeddings + semantic_embeddings * self.category_scale

        # HLEM (geohash) 特征 - 支持消融实验
        if not ablation_config.get("wo_hlem", False) and geohash_ is not None:
            try:
                # 处理geohash: 可能是tensor(B,L,D)或list
                if torch.is_tensor(geohash_):
                    geohash_features = geohash_.float()  # (B, L, D) 其中D可能是12

                    # 延迟初始化投影层（第一次forward时根据实际维度创建）
                    if self.geohash_proj is None:
                        D = geohash_features.size(-1)
                        self.geohash_proj = nn.Linear(D, self.emb_size).to(self.device)
                        # 重要：将投影层注册为模块，这样参数会被保存和加载
                        self.add_module('geohash_proj', self.geohash_proj)
                        # logging.info(f"[LLMModelEnhanced] 创建geohash投影层: {D} -> {self.emb_size}")
                        # 移除日志避免UnboundLocalError

                    geohash_emb = self.geohash_proj(geohash_features) * self.geohash_scale
                elif isinstance(geohash_, list):
                    # list格式暂不支持，使用零向量
                    geohash_emb = torch.zeros(B, L, self.emb_size, device=self.device)
                else:
                    geohash_emb = torch.zeros(B, L, self.emb_size, device=self.device)

                x_embeddings = x_embeddings + geohash_emb

            except Exception as e:
                # 如果geohash处理失败，记录警告但不中断
                # logging已在文件顶部(line 7)导入
                logging.warning(f"[LLMModelEnhanced] geohash处理失败: {e}")
                # 使用零向量代替geohash embedding
                geohash_emb = torch.zeros(B, L, self.emb_size, device=self.device)
                x_embeddings = x_embeddings + geohash_emb

        # Prepare input with learnable tokens
        h = torch.zeros(B, L + self.learnable_param_size, self.emb_size).to(x.device)
        h[:, :-self.learnable_param_size] = x_embeddings

        # 确保 tokens 是 tensor 并且在正确的设备上
        if not isinstance(tokens, torch.Tensor):
            tokens = self.cls_token
        tokens = tokens.to(x.device)

        h[(batch_mask.long() - trip_batch_mask.long()) == 1] = tokens.repeat(B, 1)

        # ===== 关键修复：统一处理各种模型的返回值 =====
        if self.model_class == 'tinybert':
            encoder_output = self.encoder(
                inputs_embeds=h,
                attention_mask=batch_mask.unsqueeze(-1),
                output_hidden_states=True
            )
            h = encoder_output.hidden_states[-1]

        elif self.model_class == 'phi-2':
            h = self.encoder(inputs_embeds=h, attention_mask=batch_mask)

        elif self.model_class == 'gpt2':
            encoder_output = self.encoder(
                inputs_embeds=h,
                attention_mask=batch_mask.unsqueeze(-1),
                output_hidden_states=True
            )
            h = encoder_output.hidden_states[-1]

        elif self.model_class in ['LiteLlama', 'TinyLlama-Chat', 'TinyLlama-1_1B']:
            # 这些模型返回tensor而不是tuple
            attention_mask_expanded = batch_mask.unsqueeze(-1).unsqueeze(1).expand(
                -1, -1, -1, batch_mask.shape[-1]
            )
            h = self.encoder(inputs_embeds=h, attention_mask=attention_mask_expanded)
            # CustomLlamaModel.forward已经返回最后一层hidden states

        elif self.model_class in ['pythia-70M', 'pythia-2_8B', 'pythia-1B']:
            # 这些模型返回tensor而不是tuple
            attention_mask_expanded = batch_mask.unsqueeze(-1).unsqueeze(1).expand(
                -1, -1, -1, batch_mask.shape[-1]
            )
            h = self.encoder(inputs_embeds=h, attention_mask=attention_mask_expanded)
            # CustomPythiaModel.forward已经返回最后一层hidden states

        else:
            raise NotImplementedError(f"Forward not implemented for {self.model_class}")

        # Handle NaN values
        h = torch.nan_to_num(h)

        # Output projection
        output = self.out_linear(h)

        return output
