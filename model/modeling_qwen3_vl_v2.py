
import itertools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationMixin
from ...integrations import use_kernel_forward_from_hub, use_kernel_func_from_hub, use_kernelized_func
from ...masking_utils import create_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling, ModelOutput
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, torch_compilable_check
from ...utils.generic import (
    accepts_precomputed_kwargs,
    is_flash_attention_requested,
    maybe_autocast,
    merge_with_config_defaults,
)
from ...utils.output_capturing import capture_outputs
from ...vision_utils import get_vision_bilinear_indices_and_weights, get_vision_cu_seqlens, get_vision_position_ids
from .configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig

@auto_docstring
@dataclass
class BaseModelOutputWithDeepstackFeatures(BaseModelOutputWithPooling):

    deepstack_features: list[torch.FloatTensor] | None = None

class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))

class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states

class Qwen3VLVisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)

class Qwen3VLVisionPatchMerger(nn.Module):
    def __init__(
        self,
        config: Qwen3VLVisionConfig,
        use_postshuffle_norm=False,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)
        self.act_fn = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x

@dataclass
class QueryExtractorOutput:

    last_hidden_state: torch.Tensor
    novelty: torch.Tensor
    gate: torch.Tensor
    hi_summary: torch.Tensor
    lo_summary: torch.Tensor

class Qwen3VLVisionQueryExtractor(nn.Module):

    def __init__(self, config: Qwen3VLVisionConfig, num_query_tokens: int = 128) -> None:
        super().__init__()
        self.num_query_tokens = num_query_tokens
        self.hidden_size = config.hidden_size
        self.out_hidden_size = config.out_hidden_size
        self.num_heads = config.num_heads

        self.queries_hi = nn.Parameter(
            torch.zeros(1, num_query_tokens, config.hidden_size),
        )
        self.queries_lo = nn.Parameter(
            torch.zeros(1, num_query_tokens, config.hidden_size),
        )

        self.cross_attn_hi = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads,
            batch_first=True,
        )
        self.cross_attn_lo = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads,
            batch_first=True,
        )
        self.norm_q_hi  = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm_kv_hi = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm_q_lo  = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm_kv_lo = nn.LayerNorm(config.hidden_size, eps=1e-6)

        self.gate_proj = nn.Linear(config.hidden_size, config.hidden_size)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        nn.init.constant_(self.gate_proj.bias, -2.0)

        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, config.out_hidden_size),
        )
        self.norm_out = nn.LayerNorm(config.out_hidden_size, eps=1e-6)

    def forward(
        self,
        hidden_states_lo: torch.Tensor,
        hidden_states_hi: torch.Tensor,
    ) -> QueryExtractorOutput:
        x_hi = hidden_states_hi.unsqueeze(0)
        x_lo = hidden_states_lo.unsqueeze(0)

        q_hi = self.norm_q_hi(self.queries_hi.expand(1, -1, -1))
        kv_hi = self.norm_kv_hi(x_hi)
        hi_attn, _ = self.cross_attn_hi(q_hi, kv_hi, kv_hi, need_weights=False)
        hi_summary = q_hi + hi_attn

        q_lo = self.norm_q_lo(self.queries_lo.expand(1, -1, -1))
        kv_lo = self.norm_kv_lo(x_lo)
        lo_attn, _ = self.cross_attn_lo(q_lo, kv_lo, kv_lo, need_weights=False)
        lo_summary = q_lo + lo_attn

        gate = torch.sigmoid(self.gate_proj(lo_summary))
        novelty = hi_summary * (1.0 - gate)

        out = self.ffn(novelty)
        out = self.norm_out(out)

        return QueryExtractorOutput(
            last_hidden_state=out.squeeze(0),
            novelty=novelty,
            gate=gate,
            hi_summary=hi_summary,
            lo_summary=lo_summary,
        )

def query_extractor_diversity_loss(
    hi_summary: torch.Tensor,
    lo_summary: torch.Tensor,
) -> torch.Tensor:
    cos = F.cosine_similarity(hi_summary, lo_summary, dim=-1)
    return cos.pow(2).mean()

def query_extractor_gate_balance_loss(
    gate: torch.Tensor,
    target_mean: float = 0.5,
) -> torch.Tensor:
    return (gate.mean() - target_mean).pow(2)

def query_extractor_novelty_loss(
    novelty: torch.Tensor,
    target_norm: float = 1.0,
) -> torch.Tensor:
    norm = novelty.norm(dim=-1).mean()
    return (norm - target_norm).pow(2)

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights

class Qwen3VLVisionAttention(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        if is_flash_attention_requested(self.config):
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]

            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output

class Qwen3VLVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config=config)
        self.mlp = Qwen3VLVisionMLP(config=config)

    @auto_docstring
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states

class Qwen3VLTextRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: Qwen3VLTextConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

        self.mrope_section = config.rope_parameters.get("mrope_section", [24, 20, 20])

    @staticmethod
    def compute_default_rope_parameters(
        config: Qwen3VLTextConfig | None = None,
        device: Optional["torch.device"] = None,
        seq_len: int | None = None,
    ) -> tuple["torch.Tensor", float]:
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0

        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

@use_kernel_forward_from_hub("RMSNorm")
class Qwen3VLTextRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

@use_kernel_func_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

@use_kernelized_func(apply_rotary_pos_emb)
class Qwen3VLTextAttention(nn.Module):

    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3VLTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

class Qwen3VLTextMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj

class Qwen3VLTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3VLTextAttention(config=config, layer_idx=layer_idx)

        self.mlp = Qwen3VLTextMLP(config)
        self.input_layernorm = Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

@auto_docstring()
@dataclass
class Qwen3VLModelOutputWithPast(ModelOutput):

    last_hidden_state: torch.FloatTensor | None = None
    past_key_values: Cache | None = None
    hidden_states: tuple[torch.FloatTensor] | None = None
    attentions: tuple[torch.FloatTensor] | None = None
    rope_deltas: torch.LongTensor | None = None

@auto_docstring
class Qwen3VLPreTrainedModel(PreTrainedModel):
    config: Qwen3VLConfig
    base_model_prefix = "model"
    input_modalities = ("image", "video", "text")
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3VLTextDecoderLayer,
        "attentions": Qwen3VLTextAttention,
    }
    _keys_to_ignore_on_load_missing = [r"\.lora_[AB]$"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3VLVisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)
        if isinstance(module, Qwen3VLVisionQueryExtractor):
            init.normal_(module.queries_hi, mean=0.0, std=module.hidden_size**-0.5)
            init.normal_(module.queries_lo, mean=0.0, std=module.hidden_size**-0.5)

class Qwen3VLVisionModel(Qwen3VLPreTrainedModel):
    config: Qwen3VLVisionConfig
    input_modalities = ("image", "video")
    _no_split_modules = ["Qwen3VLVisionBlock"]
    _can_record_outputs = {
        "hidden_states": Qwen3VLVisionBlock,
        "attentions": Qwen3VLVisionAttention,
    }

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.use_dual_branch = getattr(config, "use_dual_branch", False)
        self.low_res_spatial_merge_size = getattr(config, "low_res_spatial_merge_size", self.spatial_merge_size * 2)
        self.num_query_tokens = getattr(config, "num_query_tokens", 128)

        self.patch_embed = Qwen3VLVisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList(
            [Qwen3VLVisionBlock(config)
             for _ in range(config.depth)]
        )

        if self.use_dual_branch:
            import copy
            self.low_res_blocks = copy.deepcopy(self.blocks)

        self.merger = Qwen3VLVisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLVisionPatchMerger(
                    config=config,
                    use_postshuffle_norm=True,
                )
                for _ in range(len(config.deepstack_visual_indexes))
            ]
        )

        if self.use_dual_branch:
            from dataclasses import replace as _dc_replace

            try:
                low_res_vision_config = _dc_replace(config, spatial_merge_size=self.low_res_spatial_merge_size)
            except Exception:
                import copy

                low_res_vision_config = copy.deepcopy(config)
                low_res_vision_config.spatial_merge_size = self.low_res_spatial_merge_size

            self.low_res_merger = Qwen3VLVisionPatchMerger(
                config=low_res_vision_config,
                use_postshuffle_norm=False,
            )
            self.lo_out_norm = nn.RMSNorm(config.out_hidden_size, eps=1e-6)
            self.query_extractor = Qwen3VLVisionQueryExtractor(
                config=config,
                num_query_tokens=self.num_query_tokens,
            )

            n_ds_query = getattr(
                config, "num_deepstack_query_tokens", self.num_query_tokens
            )
            self.num_deepstack_query_tokens = n_ds_query
            self.deepstack_query_extractors = nn.ModuleList(
                [
                    Qwen3VLVisionQueryExtractor(
                        config=config,
                        num_query_tokens=n_ds_query,
                    )
                    for _ in range(len(self.deepstack_visual_indexes))
                ]
            )
            self.deepstack_low_res_merger_list = nn.ModuleList(
                [
                    Qwen3VLVisionPatchMerger(
                        config=low_res_vision_config,
                        use_postshuffle_norm=False,
                    )
                    for _ in range(len(self.deepstack_visual_indexes))
                ]
            )

        self.gradient_checkpointing = False

        self.post_init()

    def freeze_pretrained_components(self):
        trainable_substrings = (
            "low_res_merger",
            "query_extractor",
            "deepstack_query_extractors",
            "deepstack_low_res_merger_list",
        )
        for name, param in self.named_parameters():
            param.requires_grad = any(s in name for s in trainable_substrings)

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        warnings.warn(
            f"`{self.__class__.__name__}.rot_pos_emb` is deprecated and will be removed in v5.11. Use `get_vision_position_ids` from `transformers.vision_utils` and apply the rotary embedding module.",
            FutureWarning,
            stacklevel=2,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        rotary_pos_emb = self.rotary_pos_emb(position_ids)
        return rotary_pos_emb

    def fast_pos_embed_interpolate(self, grid_thw):
        warnings.warn(
            f"`{self.__class__.__name__}.fast_pos_embed_interpolate` is deprecated and will be removed in v5.11. Use `get_vision_bilinear_indices_and_weights` from `transformers.vision_utils` and apply `self.pos_embed`.",
            FutureWarning,
            stacklevel=2,
        )
        bilinear_indices, bilinear_weights = get_vision_bilinear_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.config.spatial_merge_size,
        )
        return (self.pos_embed(bilinear_indices) * bilinear_weights[:, :, None]).sum(0)

    def _encode_branch(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        kwargs,
        return_layer_hidden: bool = False,
        branch: str = "hi",
    ) -> torch.Tensor:
        if branch == "lo" and getattr(self, "use_dual_branch", False):
            backbone = self.low_res_blocks
            merger = self.low_res_merger
            ds_merger_list = self.deepstack_low_res_merger_list
            spatial_merge_size = self.low_res_spatial_merge_size
        else:
            backbone = self.blocks
            merger = self.merger
            ds_merger_list = self.deepstack_merger_list
            spatial_merge_size = self.spatial_merge_size

        bilinear_indices, bilinear_weights = get_vision_bilinear_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size, kwargs=kwargs)
        cu_seqlens = get_vision_cu_seqlens(grid_thw, kwargs=kwargs)

        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(bilinear_indices) * bilinear_weights[:, :, None]).sum(0)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        rotary_pos_emb = self.rotary_pos_emb(position_ids)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        deepstack_feature_lists = []
        layer_hidden_lists: list[torch.Tensor] = []
        ds_index_set = set(int(i) for i in self.deepstack_visual_indexes)
        for layer_num, blk in enumerate(backbone):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if layer_num in ds_index_set:
                deepstack_feature = ds_merger_list[
                    self.deepstack_visual_indexes.index(layer_num)
                ](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)
                if return_layer_hidden:
                    layer_hidden_lists.append(hidden_states)

        merged = merger(hidden_states)
        if return_layer_hidden:
            return hidden_states, deepstack_feature_lists, merged, layer_hidden_lists
        return hidden_states, deepstack_feature_lists, merged

    def _compute_low_res_merged(
        self,
        hidden_states_low: torch.Tensor,
        grid_thw_low: torch.Tensor,
        kwargs,
        branch: str = "lo",
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        bilinear_indices_low, bilinear_weights_low = get_vision_bilinear_indices_and_weights(
            grid_thw_low,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.low_res_spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids_low = get_vision_position_ids(
            grid_thw_low, self.low_res_spatial_merge_size, kwargs=kwargs
        )
        cu_seqlens_low = get_vision_cu_seqlens(grid_thw_low, kwargs=kwargs)

        hidden_states_low = self.patch_embed(hidden_states_low)
        pos_embeds_low = (
            self.pos_embed(bilinear_indices_low) * bilinear_weights_low[:, :, None]
        ).sum(0)
        hidden_states_low = hidden_states_low + pos_embeds_low.to(hidden_states_low.dtype)
        rotary_pos_emb_low = self.rotary_pos_emb(position_ids_low)

        seq_len_low, _ = hidden_states_low.size()
        hidden_states_low = hidden_states_low.reshape(seq_len_low, -1)
        rotary_pos_emb_low = rotary_pos_emb_low.reshape(seq_len_low, -1)
        emb_low = torch.cat((rotary_pos_emb_low, rotary_pos_emb_low), dim=-1)
        position_embeddings_low = (emb_low.cos(), emb_low.sin())

        lo_deepstack_hidden_states: list[torch.Tensor] = []
        ds_index_set = set(int(i) for i in self.deepstack_visual_indexes)
        for layer_num, blk in enumerate(self.low_res_blocks):
            hidden_states_low = blk(
                hidden_states_low,
                cu_seqlens=cu_seqlens_low,
                position_embeddings=position_embeddings_low,
                **kwargs,
            )
            if layer_num in ds_index_set:
                lo_deepstack_hidden_states.append(hidden_states_low)

        lo_pre_merge = hidden_states_low
        lo_merged = self.low_res_merger(lo_pre_merge)
        lo_merged = self.lo_out_norm(lo_merged)
        return lo_pre_merge, lo_merged, lo_deepstack_hidden_states

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        hidden_states_low: torch.Tensor | None = None,
        grid_thw_low: torch.Tensor | None = None,
        branch_hi: str = "hi",
        branch_lo: str = "lo",
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        if self.use_dual_branch:
            if hidden_states_low is None or grid_thw_low is None:
                raise ValueError(
                    "`use_dual_branch=True` requires both `hidden_states_low` and "
                    "`grid_thw_low` to be provided to `Qwen3VLVisionModel.forward`."
                )

            hi_pre_merge, deepstack_feature_lists, _hi_merged, hi_deepstack_hidden = self._encode_branch(
                hidden_states, grid_thw, kwargs, return_layer_hidden=True, branch=branch_hi
            )

            lo_pre_merge, lo_merged, lo_deepstack_hidden = self._compute_low_res_merged(
                hidden_states_low, grid_thw_low, kwargs, branch=branch_lo
            )

            cu_seqlens_hi = get_vision_cu_seqlens(grid_thw, kwargs=kwargs)
            cu_seqlens_lo = get_vision_cu_seqlens(grid_thw_low, kwargs=kwargs)
            assert (
                len(cu_seqlens_hi) == len(cu_seqlens_lo)
            ), f"hi-res and lo-res must have the same number of images: got {len(cu_seqlens_hi)-1} vs {len(cu_seqlens_lo)-1}"

            per_image_qeos: list[QueryExtractorOutput] = []
            for i in range(len(cu_seqlens_lo) - 1):
                lo_i = lo_pre_merge[cu_seqlens_lo[i] : cu_seqlens_lo[i + 1]]
                hi_i = hi_pre_merge[cu_seqlens_hi[i] : cu_seqlens_hi[i + 1]]
                per_image_qeos.append(self.query_extractor(lo_i, hi_i))

            query_out = QueryExtractorOutput(
                last_hidden_state=torch.cat(
                    [q.last_hidden_state for q in per_image_qeos], dim=0
                ),
                novelty=torch.cat([q.novelty for q in per_image_qeos], dim=1),
                gate=torch.cat([q.gate for q in per_image_qeos], dim=1),
                hi_summary=torch.cat([q.hi_summary for q in per_image_qeos], dim=1),
                lo_summary=torch.cat([q.lo_summary for q in per_image_qeos], dim=1),
            )
            self._last_query_extractor_output = query_out

            merged_hidden_states = torch.cat(
                [query_out.last_hidden_state, lo_merged], dim=0
            )

            ds_qeos: list[QueryExtractorOutput] = []
            new_deepstack_feature_lists: list[torch.Tensor] = []
            for i, ds_extractor in enumerate(self.deepstack_query_extractors):
                per_image_ds_qeos: list[QueryExtractorOutput] = []
                per_image_ds_lo_merged: list[torch.Tensor] = []
                for j in range(len(cu_seqlens_lo) - 1):
                    lo_layer_h_j = lo_deepstack_hidden[i][
                        cu_seqlens_lo[j] : cu_seqlens_lo[j + 1]
                    ]
                    hi_layer_h_j = hi_deepstack_hidden[i][
                        cu_seqlens_hi[j] : cu_seqlens_hi[j + 1]
                    ]
                    ds_qeo_j = ds_extractor(lo_layer_h_j, hi_layer_h_j)
                    per_image_ds_qeos.append(ds_qeo_j)
                    per_image_ds_lo_merged.append(
                        self.deepstack_low_res_merger_list[i](lo_layer_h_j)
                    )
                ds_qeo = QueryExtractorOutput(
                    last_hidden_state=torch.cat(
                        [q.last_hidden_state for q in per_image_ds_qeos], dim=0
                    ),
                    novelty=torch.cat(
                        [q.novelty for q in per_image_ds_qeos], dim=1
                    ),
                    gate=torch.cat([q.gate for q in per_image_ds_qeos], dim=1),
                    hi_summary=torch.cat(
                        [q.hi_summary for q in per_image_ds_qeos], dim=1
                    ),
                    lo_summary=torch.cat(
                        [q.lo_summary for q in per_image_ds_qeos], dim=1
                    ),
                )
                ds_qeos.append(ds_qeo)
                ds_lo_merged = self.lo_out_norm(
                    torch.cat(per_image_ds_lo_merged, dim=0)
                )
                ds_combined = torch.cat(
                    [ds_qeo.last_hidden_state, ds_lo_merged], dim=0
                )
                new_deepstack_feature_lists.append(ds_combined)

            self._last_deepstack_query_outputs = ds_qeos
            deepstack_feature_lists = new_deepstack_feature_lists
        else:
            hi_pre_merge, deepstack_feature_lists, merged_hidden_states = self._encode_branch(
                hidden_states, grid_thw, kwargs, branch=branch_hi
            )

        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=hi_pre_merge if self.use_dual_branch else hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_feature_lists,
        )

@auto_docstring(
    custom_intro=(
        "Text part of Qwen3VL, "
        "not a pure text-only model, as DeepStack integrates visual features into the early hidden states."
    )
)
class Qwen3VLTextModel(Qwen3VLPreTrainedModel):
    config: Qwen3VLTextConfig
    input_modalities = ("text",)
    _no_split_modules = ["Qwen3VLTextDecoderLayer"]

    def __init__(self, config: Qwen3VLTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3VLTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple | BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        hidden_states = inputs_embeds

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs

            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    def _deepstack_process(
        self, hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor, visual_embeds: torch.Tensor
    ):
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        hidden_states = hidden_states.clone()
        local_this = hidden_states[visual_pos_masks, :] + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states

@auto_docstring
class Qwen3VLModel(Qwen3VLPreTrainedModel):
    base_model_prefix = "model"
    accepts_loss_kwargs = False
    config: Qwen3VLConfig
    _no_split_modules = ["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.visual = Qwen3VLVisionModel._from_config(config.vision_config)
        self.language_model = Qwen3VLTextModel._from_config(config.text_config)
        self.rope_deltas = None

        self.post_init()

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: list[int, int, int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device: str | torch.device | None = None,
    ):
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_width = torch.arange(llm_grid_w, device=device) + start_position
        position_height = torch.arange(llm_grid_h, device=device) + start_position

        position_width = position_width.repeat(llm_grid_h * llm_grid_t)
        position_height = position_height.repeat_interleave(llm_grid_w).repeat(llm_grid_t)
        position_temporal = position_temporal.repeat_interleave(llm_grid_h * llm_grid_w) + start_position
        vision_position_ids = torch.stack([position_temporal, position_height, position_width], dim=0)

        return vision_position_ids

    def _num_low_res_merger_tokens(self, grid_thw_low: torch.Tensor) -> list[int]:
        s2 = self.visual.low_res_spatial_merge_size ** 2
        return (grid_thw_low.prod(-1) // s2).tolist()

    def _num_dual_branch_tokens(
        self,
        image_grid_thw: torch.Tensor | None = None,
        image_grid_thw_low: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        video_grid_thw_low: torch.Tensor | None = None,
    ) -> list[int]:
        use_dual = getattr(self.visual, "use_dual_branch", False)
        if not use_dual:
            return None
        n_query = self.visual.num_query_tokens
        out: list[int] = []
        if image_grid_thw is not None and image_grid_thw_low is not None:
            for hi_g, lo_g in zip(image_grid_thw, image_grid_thw_low):
                out.append(n_query + lo_g.prod().item() // self.visual.low_res_spatial_merge_size ** 2)
        if video_grid_thw is not None and video_grid_thw_low is not None:
            for hi_g, lo_g in zip(video_grid_thw, video_grid_thw_low):
                out.append(n_query + lo_g.prod().item() // self.visual.low_res_spatial_merge_size ** 2)
        return out

    def _dual_branch_item_token_count(self, grid_thw_low_row: torch.Tensor) -> int:
        return self.visual.num_query_tokens + int(
            grid_thw_low_row.prod().item()
        ) // (self.visual.low_res_spatial_merge_size ** 2)

    def _dual_branch_position_ids(
        self,
        start_position: int,
        grid_thw_row: torch.Tensor,
        grid_thw_low_row: torch.Tensor,
        device: torch.device | str | None,
    ) -> torch.Tensor:
        n_query = self.visual.num_query_tokens
        n_low = int(grid_thw_low_row.prod().item()) // (self.visual.low_res_spatial_merge_size ** 2)

        if n_query > 0:
            h_q = max(1, int(n_query ** 0.5))
            while n_query % h_q != 0:
                h_q -= 1
            w_q = n_query // h_q

            H_merge = max(1, int(grid_thw_row[1]) // self.visual.spatial_merge_size)
            W_merge = max(1, int(grid_thw_row[2]) // self.visual.spatial_merge_size)

            h_idx = torch.arange(h_q, device=device)
            w_idx = torch.arange(w_q, device=device)
            H_local = ((h_idx + 0.5) * H_merge / h_q).long().clamp(max=H_merge - 1)
            W_local = ((w_idx + 0.5) * W_merge / w_q).long().clamp(max=W_merge - 1)

            H_local = H_local[:, None].expand(h_q, w_q).reshape(-1)
            W_local = W_local[None, :].expand(h_q, w_q).reshape(-1)

            t_pos = torch.full((n_query,), start_position, dtype=torch.long, device=device)
            h_pos = start_position + H_local
            w_pos = start_position + W_local
            query_pos = torch.stack([t_pos, h_pos, w_pos], dim=0)
        else:
            query_pos = torch.zeros((3, 0), dtype=torch.long, device=device)

        if n_low == 0:
            return query_pos

        low_pos = self.get_vision_position_ids(
            start_position + 1,
            grid_thw_low_row,
            temp_merge_size=1,
            spatial_merge_size=self.visual.low_res_spatial_merge_size,
            device=device,
        )
        low_pos = low_pos.clone()
        low_pos[0] = torch.full((n_low,), start_position, dtype=torch.long, device=device)

        if low_pos.shape[1] != n_low:
            low_pos = (
                torch.arange(n_low, dtype=torch.long, device=device)
                .view(1, -1)
                .expand(3, -1)
                + (start_position + 1)
            )
            low_pos = low_pos.clone()
            low_pos[0] = torch.full((n_low,), start_position, dtype=torch.long, device=device)

        return torch.cat([query_pos, low_pos], dim=1)

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        image_grid_thw_low: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        video_grid_thw_low: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        use_dual_branch = (
            getattr(self.visual, "use_dual_branch", False)
            and image_grid_thw_low is not None
        )

        mrope_position_deltas = []
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }
        low_grid_iters = {
            1: iter(image_grid_thw_low) if image_grid_thw_low is not None else None,
            2: iter(video_grid_thw_low) if video_grid_thw_low is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                else:
                    grid_thw = next(grid_iters[modality_type])
                    if use_dual_branch and low_grid_iters[modality_type] is not None:
                        grid_thw_low = next(low_grid_iters[modality_type])
                        vision_position_ids = self._dual_branch_position_ids(
                            current_pos, grid_thw, grid_thw_low, device=input_ids.device
                        )
                        llm_pos_ids_list.append(vision_position_ids)
                        current_pos += self._dual_branch_item_token_count(grid_thw_low)
                    else:
                        vision_position_ids = self.get_vision_position_ids(
                            current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                        )
                        llm_pos_ids_list.append(vision_position_ids)
                        current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    @accepts_precomputed_kwargs(modality="video")
    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos_low: torch.FloatTensor | None = None,
        video_grid_thw_low: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        return self.get_image_features(
            pixel_values_videos,
            video_grid_thw,
            pixel_values_low=pixel_values_videos_low,
            grid_thw_low=video_grid_thw_low,
            **kwargs,
        )

    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_low: torch.FloatTensor | None = None,
        grid_thw_low: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output: BaseModelOutputWithDeepstackFeatures = self.visual(
            pixel_values,
            grid_thw=image_grid_thw,
            hidden_states_low=pixel_values_low,
            grid_thw_low=grid_thw_low,
            return_dict=True,
            **kwargs,
        )
        image_embeds = vision_output.pooler_output
        if getattr(self.visual, "use_dual_branch", False):
            if grid_thw_low is None:
                raise ValueError(
                    "`use_dual_branch=True` but `grid_thw_low` is missing in "
                    "`get_image_features`; cannot compute per-image split sizes."
                )
            split_sizes = [
                self.visual.num_query_tokens + int(g.prod().item()) // self.visual.low_res_spatial_merge_size ** 2
                for g in grid_thw_low
            ]
        else:
            split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        vision_output.pooler_output = image_embeds

        return vision_output

    def get_placeholder_mask(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ):
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_video_mask = special_video_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if image_features is not None:
            torch_compilable_check(
                inputs_embeds[special_image_mask].numel() == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {image_features.shape[0]}",
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if video_features is not None:
            torch_compilable_check(
                inputs_embeds[special_video_mask].numel() == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features: {video_features.shape[0]}",
            )
        return special_image_mask, special_video_mask

    def compute_3d_position_ids(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        image_grid_thw_low: torch.Tensor | None = None,
        video_grid_thw_low: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        past_key_values_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError(
                "Multimodal data was passed (via `image_grid_thw` or `video_grid_thw`) but `mm_token_type_ids` is "
                "missing. Please pass `mm_token_type_ids` to the model so that multimodal RoPE (M-RoPE) can be "
                "computed correctly. `mm_token_type_ids` is returned by the processor alongside `input_ids`."
            )
        can_compute_mrope = input_ids is not None and mm_token_type_ids is not None and has_multimodal

        if can_compute_mrope and (self.rope_deltas is None or past_key_values_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                image_grid_thw_low=image_grid_thw_low,
                video_grid_thw=video_grid_thw,
                video_grid_thw_low=video_grid_thw_low,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            self.rope_deltas = rope_deltas
        elif self.rope_deltas is not None and (past_key_values_length > 0 or input_ids is None):
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(past_key_values_length, past_key_values_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(device=inputs_embeds.device)
        else:
            position_ids = None
        return position_ids

    @auto_docstring
    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        pixel_values_low: torch.Tensor | None = None,
        image_grid_thw_low: torch.LongTensor | None = None,
        pixel_values_videos_low: torch.FloatTensor | None = None,
        video_grid_thw_low: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen3VLModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None

        if pixel_values is not None:
            image_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
                pixel_values,
                image_grid_thw,
                pixel_values_low=pixel_values_low,
                grid_thw_low=image_grid_thw_low,
                return_dict=True,
                **kwargs,
            )
            image_embeds = image_outputs.pooler_output
            deepstack_image_embeds = image_outputs.deepstack_features
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithDeepstackFeatures = self.get_video_features(
                pixel_values_videos,
                video_grid_thw,
                pixel_values_videos_low=pixel_values_videos_low,
                video_grid_thw_low=video_grid_thw_low,
                return_dict=True,
                **kwargs,
            )
            video_embeds = video_outputs.pooler_output
            deepstack_video_embeds = video_outputs.deepstack_features
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                image_grid_thw_low=image_grid_thw_low,
                video_grid_thw=video_grid_thw,
                video_grid_thw_low=video_grid_thw_low,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        return Qwen3VLModelOutputWithPast(
            **outputs,
            rope_deltas=self.rope_deltas,
        )

@auto_docstring()
@dataclass
class Qwen3VLCausalLMOutputWithPast(ModelOutput):

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    past_key_values: Cache | None = None
    hidden_states: tuple[torch.FloatTensor] | None = None
    attentions: tuple[torch.FloatTensor] | None = None
    rope_deltas: torch.LongTensor | None = None

class Qwen3VLForConditionalGeneration(Qwen3VLPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    accepts_loss_kwargs = False
    config: Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)

        self.post_init()

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos_low: torch.FloatTensor | None = None,
        video_grid_thw_low: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        return self.model.get_video_features(
            pixel_values_videos,
            video_grid_thw,
            pixel_values_videos_low=pixel_values_videos_low,
            video_grid_thw_low=video_grid_thw_low,
            **kwargs,
        )

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_low: torch.FloatTensor | None = None,
        image_grid_thw_low: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        return self.model.get_image_features(
            pixel_values,
            image_grid_thw,
            pixel_values_low=pixel_values_low,
            image_grid_thw_low=image_grid_thw_low,
            **kwargs,
        )

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        pixel_values_low: torch.Tensor | None = None,
        image_grid_thw_low: torch.LongTensor | None = None,
        pixel_values_videos_low: torch.FloatTensor | None = None,
        video_grid_thw_low: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen3VLCausalLMOutputWithPast:

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values_low=pixel_values_low,
            image_grid_thw_low=image_grid_thw_low,
            pixel_values_videos_low=pixel_values_videos_low,
            video_grid_thw_low=video_grid_thw_low,
            **kwargs,
        )

        hidden_states = outputs[0]

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size)

        return Qwen3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        is_first_iteration=False,
        pixel_values_low=None,
        image_grid_thw_low=None,
        pixel_values_videos_low=None,
        video_grid_thw_low=None,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        model_inputs["pixel_values_low"] = pixel_values_low
        model_inputs["image_grid_thw_low"] = image_grid_thw_low
        model_inputs["pixel_values_videos_low"] = pixel_values_videos_low
        model_inputs["video_grid_thw_low"] = video_grid_thw_low

        if not is_first_iteration and use_cache:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None
            model_inputs["pixel_values_low"] = None
            model_inputs["image_grid_thw_low"] = None
            model_inputs["pixel_values_videos_low"] = None
            model_inputs["video_grid_thw_low"] = None

        return model_inputs

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):

        text_positions = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)

        past_length = 0
        if (cache := model_kwargs.get("past_key_values")) is not None:
            past_length = cache.get_seq_length()
        if past_length != 0 and self.model.rope_deltas is not None:
            position_ids = text_positions[None, ...] + self.model.rope_deltas
            return position_ids

        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]

        is_input_ids = len(inputs_tensor.shape) == 2 and inputs_tensor.dtype in [torch.int, torch.long]
        if (
            is_input_ids
            and model_kwargs.get("mm_token_type_ids") is not None
            and (model_kwargs.get("image_grid_thw") is not None or model_kwargs.get("video_grid_thw") is not None)
        ):
            model_kwargs = {k: v for k, v in model_kwargs.items() if k != "input_ids"}
            vision_positions, rope_deltas = self.model.get_rope_index(inputs_tensor, **model_kwargs)
            self.model.rope_deltas = rope_deltas
        else:
            vision_positions = text_positions.unsqueeze(0).expand(3, -1, -1)
            self.model.rope_deltas = torch.zeros(
                inputs_tensor.shape[0], 1, dtype=torch.long, device=inputs_tensor.device
            )

        text_positions = text_positions[None, ...]
        position_ids = torch.cat([text_positions, vision_positions], dim=0)

        return position_ids

    def _get_image_nums_and_video_nums(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id

        if inputs_embeds is not None:
            vision_start_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(vision_start_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            image_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            video_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
        else:
            vision_start_mask = input_ids == vision_start_token_id
            image_mask = input_ids == image_token_id
            video_mask = input_ids == video_token_id

        vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
        image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)

        return image_nums, video_nums

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:

        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = [
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "pixel_values_low",
            "image_grid_thw_low",
            "pixel_values_videos_low",
            "video_grid_thw_low",
        ]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_grid_thw_low = model_kwargs.get("image_grid_thw_low", None)
            video_grid_thw_low = model_kwargs.get("video_grid_thw_low", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=model_kwargs.get("inputs_embeds", None)
            )

            if video_grid_thw is not None:
                cumulative_frame_counts = torch.cumsum(video_grid_thw[:, 0], dim=0)
                cumulative_token_video_counts = torch.cumsum(video_nums, dim=0)
                video_boundary_indices = torch.searchsorted(cumulative_frame_counts, cumulative_token_video_counts)
                video_nums = torch.diff(torch.cat([-video_boundary_indices.new_ones(1), video_boundary_indices]))

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat([sample.repeat(*repeat_args) for sample in samples], dim=0)
                return result

            visual_key_map = {
                "pixel_values": (image_grid_thw, image_nums),
                "pixel_values_low": (image_grid_thw_low, image_nums),
                "image_grid_thw": (image_grid_thw, image_nums),
                "image_grid_thw_low": (image_grid_thw_low, image_nums),
                "pixel_values_videos": (video_grid_thw, video_nums),
                "pixel_values_videos_low": (video_grid_thw_low, video_nums),
                "video_grid_thw": (video_grid_thw, video_nums),
                "video_grid_thw_low": (video_grid_thw_low, video_nums),
            }

            for key in dict_to_expand:
                if key not in visual_key_map:
                    continue
                grid_thw, sample_lengths = visual_key_map[key]
                if grid_thw is None:
                    continue
                if key.startswith("pixel_values"):
                    samples = torch.split(grid_thw, list(sample_lengths))
                    lengths = [int(torch.prod(sample, dim=1).sum()) for sample in samples]
                else:
                    lengths = list(sample_lengths)
                dict_to_expand[key] = _repeat_interleave_samples(
                    dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                )
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                if key == "position_ids" and dict_to_expand[key].ndim == 3:
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=1)
                elif (
                    dict_to_expand[key] is not None
                    and isinstance(dict_to_expand[key], torch.Tensor)
                    and key not in visual_keys
                ):
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        model_kwargs = _expand_dict_for_generation_visual(model_kwargs)

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs

__all__ = [
    "Qwen3VLVisionModel",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLModel",
    "Qwen3VLPreTrainedModel",
    "Qwen3VLTextModel",
]
