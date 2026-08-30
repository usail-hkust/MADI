import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, SlidingWindowCache, StaticCache
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import flash_attn_supports_top_left_mask, is_flash_attn_available
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import auto_docstring, can_return_tuple, is_torch_flex_attn_available, logging
from .configuration_qwen2_5_vl import Qwen2_5_VL_TSConfig, Qwen2_5_VLTextConfig, Qwen2_5_VLVisionConfig
from .modeling_timeseries_encoder import BasicBlock
from .vector_quantize import VectorQuantize
from .vector_quantize_sim import SimVQ
# from .vector_quantize_residual import ResidualVQ


if is_flash_attn_available():
    from transformers.modeling_flash_attention_utils import apply_rotary_emb, flash_attn_varlen_func


if is_flash_attn_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward

if is_torch_flex_attn_available():
    from torch.nn.attention.flex_attention import BlockMask

    from transformers.integrations.flex_attention import make_flex_block_causal_mask


logger = logging.get_logger(__name__)


def has_nan(tensor):
    """检查tensor是否包含NaN值"""
    return torch.isnan(tensor).any().item()

class Qwen2_5_VLMLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class Qwen2_5_VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen2_5_VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class SafeLayerNorm(nn.Module):

    def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
    
    def forward(self, x):
        
        input_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        mean = x_f32.mean(dim=-1, keepdim=True)
        variance = x_f32.var(dim=-1, keepdim=True, unbiased=False)
        x_normalized = (x_f32 - mean) / torch.sqrt(variance + self.eps)
        x_normalized = x_normalized.to(input_dtype)
        if self.elementwise_affine:
            x_normalized = self.weight * x_normalized + self.bias
        
        return x_normalized
    
    def extra_repr(self):
        
        return '{normalized_shape}, eps={eps}, ' \
               'elementwise_affine={elementwise_affine}'.format(**self.__dict__)

class Qwen2_5_VLPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = Qwen2RMSNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
        return x


def apply_rotary_pos_emb_flashatt(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.chunk(2, dim=-1)[0].contiguous()
    sin = sin.chunk(2, dim=-1)[0].contiguous()
    q_embed = apply_rotary_emb(q.float(), cos.float(), sin.float()).type_as(q)
    k_embed = apply_rotary_emb(k.float(), cos.float(), sin.float()).type_as(k)
    return q_embed, k_embed


class Qwen2_5_VLVisionFlashAttention2(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_flashatt(q.unsqueeze(0), k.unsqueeze(0), cos, sin)
        q = q.squeeze(0)
        k = k.squeeze(0)

        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
        attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
            seq_length, -1
        )
        attn_output = self.proj(attn_output)
        return attn_output


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


class Qwen2_5_VLVisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        attention_mask = torch.full(
            [1, seq_length, seq_length], torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype
        )
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = 0

        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        attn_weights = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.head_dim)
        attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(0, 1)
        attn_output = attn_output.reshape(seq_length, -1)
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen2_5_VLVisionSdpaAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        attn_output = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attention_mask, dropout_p=0.0
        )
        attn_output = attn_output.squeeze(0).transpose(0, 1)
        attn_output = attn_output.reshape(seq_length, -1)
        attn_output = self.proj(attn_output)
        return attn_output


QWEN2_5_VL_VISION_ATTENTION_CLASSES = {
    "eager": Qwen2_5_VLVisionAttention,
    "flash_attention_2": Qwen2_5_VLVisionFlashAttention2,
    "sdpa": Qwen2_5_VLVisionSdpaAttention,
}


class Qwen2_5_VLVisionBlock(nn.Module):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.norm2 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.attn = QWEN2_5_VL_VISION_ATTENTION_CLASSES[attn_implementation](
            config.hidden_size, num_heads=config.num_heads
        )
        self.mlp = Qwen2_5_VLMLP(config, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


@auto_docstring
class Qwen2_5_VLPreTrainedModel(PreTrainedModel):
    config_class = Qwen2_5_VL_TSConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2_5_VLDecoderLayer", "Qwen2_5_VLVisionBlock"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_static_cache = False  # TODO (joao): fix. torch.compile failing probably due to `cache_positions`

    def _init_weights(self, module):
        std = self.config.get_text_config().initializer_range
        if isinstance(module, (nn.Linear, nn.Conv3d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, Qwen2RMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, SafeLayerNorm):
            # LayerNorm初始化：权重设为1，偏置设为0
            module.weight.data.fill_(1.0)
            if module.bias is not None:
                module.bias.data.zero_()


class Qwen2_5_VisionTransformerPretrainedModel(Qwen2_5_VLPreTrainedModel):
    config_class = Qwen2_5_VLVisionConfig
    _no_split_modules = ["Qwen2_5_VLVisionBlock"]

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.fullatt_block_indexes = config.fullatt_block_indexes
        self.window_size = config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen2_5_VisionPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
        )

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList(
            [Qwen2_5_VLVisionBlock(config, config._attn_implementation) for _ in range(config.depth)]
        )
        self.merger = Qwen2_5_VLPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
        )
        self.gradient_checkpointing = False

    def rot_pos_emb(self, grid_thw):
        pos_ids = []
        for t, h, w in grid_thw:
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = hpos_ids.permute(0, 2, 1, 3)
            hpos_ids = hpos_ids.flatten()

            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = wpos_ids.permute(0, 2, 1, 3)
            wpos_ids = wpos_ids.flatten()
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = grid_thw[:, 1:].max()
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
        return rotary_pos_emb

    def get_window_index(self, grid_thw):
        window_index: list = []
        cu_window_seqlens: list = [0]
        window_index_id = 0
        vit_merger_window_size = self.window_size // self.spatial_merge_size // self.patch_size

        for grid_t, grid_h, grid_w in grid_thw:
            llm_grid_h, llm_grid_w = (
                grid_h // self.spatial_merge_size,
                grid_w // self.spatial_merge_size,
            )
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
            pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
            num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
            num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(
                grid_t,
                num_windows_h,
                vit_merger_window_size,
                num_windows_w,
                vit_merger_window_size,
            )
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
                grid_t,
                num_windows_h * num_windows_w,
                vit_merger_window_size,
                vit_merger_window_size,
            )
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            index_padded = index_padded.reshape(-1)
            index_new = index_padded[index_padded != -100]
            window_index.append(index_new + window_index_id)
            cu_seqlens_tmp = seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += (grid_t * llm_grid_h * llm_grid_w).item()
        window_index = torch.cat(window_index, dim=0)

        return window_index, cu_window_seqlens

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        cu_window_seqlens = torch.tensor(
            cu_window_seqlens,
            device=hidden_states.device,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden_states = hidden_states[window_index, :, :]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        rotary_pos_emb = rotary_pos_emb[window_index, :, :]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            # Select dtype based on the following factors:
            #  - FA2 requires that cu_seqlens_q must have dtype int32
            #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
            # See https://github.com/huggingface/transformers/pull/34852 for more information
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                cu_seqlens_now = cu_seqlens
            else:
                cu_seqlens_now = cu_window_seqlens
            if self.gradient_checkpointing and self.training:
                hidden_states = self._gradient_checkpointing_func(
                    blk.__call__, hidden_states, cu_seqlens_now, None, position_embeddings
                )
            else:
                hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings)

        hidden_states = self.merger(hidden_states)
        reverse_indices = torch.argsort(window_index)
        hidden_states = hidden_states[reverse_indices, :]

        return hidden_states


@dataclass
class Qwen2_5_VLModelOutputWithPast(ModelOutput):
    """
    Base class for Llava outputs, with hidden states and attentions.

    Args:
        last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Sequence of hidden-states at the output of the last layer of the model.
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

            Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
    """

    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[List[torch.FloatTensor]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None
    extra_loss_dict: Optional[dict] = None


class Qwen2_5_VLRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen2_5_VLTextConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        # In contrast to other models, Qwen2_5_VL has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Qwen2MLP(nn.Module):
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


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Applies Rotary Position Embedding with Multimodal Sections to the query and key tensors (https://qwenlm.github.io/blog/qwen2-vl/).

    Explanation:
        Multimodal 3D rotary position embedding is an extension to 1D rotary position embedding. The input embedding
        sequence contains vision (images / videos) embedding and text embedding or just contains text embedding. For
        vision embedding part, we apply rotary position embedding on temporal, height and width dimension separately.
        Here we split the channel dimension to 3 chunks for the temporal, height and width rotary position embedding.
        For text embedding part, we just apply 1D rotary position embedding. The three rotary position index (temporal,
        height and width) of text embedding is always the same, so the text embedding rotary position embedding has no
        difference with modern LLMs.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        mrope_section(`List(int)`):
            Multimodal rope section is for channel dimension of temporal, height and width in rope calculation.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen2_5_VLAttention(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2_5_VLTextConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        self.rope_scaling = config.rope_scaling

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = Qwen2_5_VLRotaryEmbedding(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # Fix precision issues in Qwen2-VL float16 inference
        # Replace inf values with zeros in attention weights to prevent NaN propagation
        if query_states.dtype == torch.float16:
            attn_weights = torch.where(torch.isinf(attn_weights), torch.zeros_like(attn_weights), attn_weights)

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class Qwen2_5_VLFlashAttention2(Qwen2_5_VLAttention):
    """
    Qwen2_5_VL flash attention module, following Qwen2_5_VL attention module. This module inherits from `Qwen2_5_VLAttention`
    as the weights of the module stays untouched. The only required change would be on the forward pass
    where it needs to correctly call the public API of flash attention and deal with padding tokens
    in case the input contains any of them. Additionally, for sliding window attention, we apply SWA only to the bottom
    config.max_window_layers layers.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: Should be removed once Flash Attention for RoCm is bumped to 2.1.
        # flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignment, that was made default for flash_attn>=2.1. This attribute is used to handle this difference. Reference: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.1.0.
        # Beware that with flash_attn<2.1, using q_seqlen != k_seqlen (except for the case q_seqlen == 1) produces a wrong mask (top-left).
        self._flash_attn_uses_top_left_mask = flash_attn_supports_top_left_mask()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
    ):
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        # Because the input can be padded, the absolute sequence length depends on the max position id.
        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        dropout_rate = 0.0 if not self.training else self.attention_dropout

        # In PEFT, usually we cast the layer norms in float32 for training stability reasons
        # therefore the input hidden states gets silently casted in float32. Hence, we need
        # cast them back in float16 just to be sure everything works as expected.
        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            if torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            # Handle the case where the model is quantized
            elif hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        # Reashape to the expected shape for Flash Attention
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if (
            self.config.use_sliding_window
            and getattr(self.config, "sliding_window", None) is not None
            and self.layer_idx >= self.config.max_window_layers
        ):
            sliding_window = self.config.sliding_window
        else:
            sliding_window = None

        attn_output = _flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            q_len,
            dropout=dropout_rate,
            sliding_window=sliding_window,
            is_causal=self.is_causal,
            use_top_left_mask=self._flash_attn_uses_top_left_mask,
        )

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class Qwen2_5_VLSdpaAttention(Qwen2_5_VLAttention):
    """
    Qwen2 attention module using torch.nn.functional.scaled_dot_product_attention. This module inherits from
    `Qwen2Attention` as the weights of the module stays untouched. The only changes are on the forward pass to adapt to
    SDPA API.
    """

    # Adapted from Qwen2Attention.forward
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            # TODO: Improve this warning with e.g. `model.config.attn_implementation = "manual"` once this is implemented.
            logger.warning_once(
                "Qwen2_5_VLModel is using Qwen2_5_VLSdpaAttention, but `torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to the manual attention implementation, "
                'but specifying the manual implementation will be required from Transformers version v5.0.0 onwards. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        # The q_len > 1 is necessary to match with AttentionMaskConverter.to_causal_4d that does not create a causal mask in case q_len == 1.
        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, -1)

        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value


QWEN2_5_VL_ATTENTION_CLASSES = {
    "eager": Qwen2_5_VLAttention,
    "flash_attention_2": Qwen2_5_VLFlashAttention2,
    "sdpa": Qwen2_5_VLSdpaAttention,
}


class Qwen2_5_VLDecoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5_VLTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        if config.use_sliding_window and config._attn_implementation != "flash_attention_2":
            logger.warning_once(
                f"Sliding Window Attention is enabled but not implemented for `{config._attn_implementation}`; "
                "unexpected results may be encountered."
            )
        self.self_attn = QWEN2_5_VL_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)

        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, sequence_length)` where padding elements are indicated by 0.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
            cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
                Indices depicting the position of the input sequence tokens in the sequence.
            position_embeddings (`Tuple[torch.FloatTensor, torch.FloatTensor]`, *optional*):
                Tuple containing the cosine and sine positional embeddings of shape `(batch_size, seq_len, head_dim)`,
                with `head_dim` being the embedding dimension of each attention head.
            kwargs (`dict`, *optional*):
                Arbitrary kwargs to be ignored, used for FSDP and other methods that injects code
                into the model
        """

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


@auto_docstring
class Qwen2_5_VLTextModel(Qwen2_5_VLPreTrainedModel):
    config_class = Qwen2_5_VLTextConfig

    def __init__(self, config: Qwen2_5_VLTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2_5_VLDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2_5_VLRotaryEmbedding(config=config)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    def _update_causal_mask(
        self,
        attention_mask: Union[torch.Tensor, "BlockMask"],
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool = False,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and past_key_values is not None:
                is_padding_right = attention_mask[:, -1].sum().item() != input_tensor.size()[0]
                if is_padding_right:
                    raise ValueError(
                        "You are attempting to perform batched generation with padding_side='right'"
                        " this may lead to unexpected behaviour for Flash Attention version of Qwen2_5_VL. Make sure to "
                        " call `tokenizer.padding_side  = 'left'` before tokenizing the input. "
                    )
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None
        if self.config._attn_implementation == "flex_attention":
            if isinstance(attention_mask, torch.Tensor):
                attention_mask = make_flex_block_causal_mask(attention_mask)
            return attention_mask

        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)
        using_sliding_window_cache = isinstance(past_key_values, SlidingWindowCache)

        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        if (
            self.config._attn_implementation == "sdpa"
            and not (using_static_cache or using_sliding_window_cache)
            and not output_attentions
        ):
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                sliding_window=self.config.sliding_window,
                is_training=self.training,
            ):
                return None

        dtype = input_tensor.dtype
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        # SlidingWindowCache or StaticCache
        if using_sliding_window_cache or using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        # DynamicCache or no cache
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
            config=self.config,
            past_key_values=past_key_values,
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu", "npu"]
            and not output_attentions
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask

    @staticmethod
    def _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        cache_position: torch.Tensor,
        batch_size: int,
        config: Qwen2_5_VL_TSConfig,
        past_key_values: Cache,
    ):
        """
        Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
        `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

        Args:
            attention_mask (`torch.Tensor`):
                A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape `(batch_size, 1, query_length, key_value_length)`.
            sequence_length (`int`):
                The sequence length being processed.
            target_length (`int`):
                The target length: when generating with static cache, the mask should be as long as the static cache, to account for the 0 padding, the part of the cache that is not filled yet.
            dtype (`torch.dtype`):
                The dtype to use for the 4D attention mask.
            cache_position (`torch.Tensor`):
                Indices depicting the position of the input sequence tokens in the sequence.
            batch_size (`torch.Tensor`):
                Batch size.
            config (`Qwen2_5_VL_TSConfig`):
                The model's configuration class
            past_key_values (`Cache`):
                The cache class that is being used currently to generate
        """
        if attention_mask is not None and attention_mask.dim() == 4:
            # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
            causal_mask = attention_mask
        else:
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=cache_position.device
            )
            diagonal_attend_mask = torch.arange(target_length, device=cache_position.device) > cache_position.reshape(
                -1, 1
            )
            text_config = config.get_text_config()
            if getattr(text_config, "use_sliding_window", True) and text_config.sliding_window is not None:
                # if we have sliding window, we should not attend to tokens beyond sliding window length, so we mask them out also
                # the check is needed to verify is current checkpoint was trained with sliding window or not
                if not isinstance(past_key_values, SlidingWindowCache) or sequence_length > target_length:
                    sliding_attend_mask = torch.arange(target_length, device=cache_position.device) <= (
                        cache_position.reshape(-1, 1) - text_config.sliding_window
                    )
                    diagonal_attend_mask.bitwise_or_(sliding_attend_mask)
            causal_mask *= diagonal_attend_mask
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
                if attention_mask.shape[-1] > target_length:
                    attention_mask = attention_mask[:, :target_length]
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(
                    causal_mask.device
                )
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )
        return causal_mask


class TimeSeriesEmbedding(nn.Module):
    
    def __init__(self, config):
        super(TimeSeriesEmbedding, self).__init__()
        self.patch_size = config['patch_size']
        self.num_layers = config['num_layers']
        self.hidden_size = config['hidden_size']
        self.max_sequence_length = config['max_sequence_length']  # Maximum time series length
        self.use_position_embedding = config.get('use_position_embedding', False)
        self.use_position_idx = config.get('use_position_idx', False)
        self.embedding_dim = config.get('embedding_dim', 16)  # Embedding dimension
        
        assert self.use_position_embedding
        # Extended vocabulary: [0, max_sequence_length) for real positions, max_sequence_length for padding
        self.position_embedding = nn.Embedding(self.max_sequence_length + 1, self.embedding_dim)
        self.padding_idx = self.max_sequence_length  # Special index for padding
        input_size = 1 * self.patch_size + self.embedding_dim * self.patch_size
        
        # Build MLP layers
        layers = []
        for _ in range(self.num_layers - 1):
            layers.append(nn.Linear(input_size, self.hidden_size))
            layers.append(nn.GELU())
            input_size = self.hidden_size
        layers.append(nn.Linear(input_size, self.hidden_size))

        self.mlp = nn.Sequential(*layers)
        
        self.blocks = nn.ModuleList([BasicBlock(dim=config['hidden_size'], num_heads=8, mlp_ratio=4., qkv_bias=True, qk_norm=False, 
                proj_drop=0.0, attn_drop=0.0, init_values=None, drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, 
                prefix_token_length=0
            ) for _ in range(4)])
        
        self.ts_proj_head = nn.Linear(config['hidden_size'], config['out_hidden_size'])
        
    def _create_attention_mask(self, num_tokens_per_sample, max_len, device):

        batch_size = num_tokens_per_sample.shape[0]
        attention_mask = torch.zeros(batch_size, max_len, device=device)
        
        for i in range(batch_size):
            seq_len = num_tokens_per_sample[i]
            attention_mask[i, :seq_len] = 1
        
        return attention_mask.bool()

    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):

        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, tensor.shape[-1], 
                                  device=tensor.device, dtype=tensor.dtype)
        # batch_tensor = []
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            # batch_tensor.append(tensor[start_idx:end_idx])
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor

    def _unpad_to_tokens(self, x, num_tokens_per_sample):

        batch_size, max_len, d_model = x.shape
        total_tokens = num_tokens_per_sample.sum().item()
        
        unpadded_tensor = torch.zeros(total_tokens, d_model, 
                                    device=x.device, dtype=x.dtype)
        
        start_idx = 0
        for i in range(batch_size):
            num_tokens = num_tokens_per_sample[i]
            valid_slice = x[i, :num_tokens]
            end_idx = start_idx + num_tokens
            unpadded_tensor[start_idx:end_idx] = valid_slice
            start_idx = end_idx
        
        return unpadded_tensor

    def forward(self, x, patch_cnt, ts_pad_cnt):
        
        batch_size = patch_cnt.shape[0]
        all_position_indices = []
        for i in range(batch_size):
            position_indices = torch.arange(patch_cnt[i] * self.patch_size - ts_pad_cnt[i], device=x.device)
            padding_positions = torch.full((ts_pad_cnt[i],), self.padding_idx, device=x.device)
            position_indices = torch.cat([padding_positions, position_indices], dim=0)
            position_indices = position_indices.reshape(patch_cnt[i], self.patch_size)
            all_position_indices.append(position_indices)
        batch_position_indices = torch.cat(all_position_indices, dim=0)
        batch_pos_emb = self.position_embedding(batch_position_indices)
        batch_inputs = torch.cat([x, batch_pos_emb.flatten(1)], dim=-1)
        
        x = self.mlp(batch_inputs)
        
        # x = self.patch_embedding(x)
        x = self._pad_to_batch(x, patch_cnt, patch_cnt.max().item())
        x = x.unsqueeze(-1).permute(0, 3, 1, 2) # B, 1, L, D
        attn_mask = self._create_attention_mask(patch_cnt, patch_cnt.max().item(), x.device)
        for layer in self.blocks:
            x = layer(x, prefix_seq_len=None, attn_mask=attn_mask)
        x = self.ts_proj_head(x)
        x = self._unpad_to_tokens(x.squeeze(1), patch_cnt)
        assert not has_nan(x)
        
        return x


class PatchTST(nn.Module):
    
    def __init__(self, config):
        super(PatchTST, self).__init__()
        
        self.layers = nn.ModuleList([
            BasicBlock(
                dim=config['hidden_size'],
                num_heads=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_norm=False,
                proj_drop=0.0,
                attn_drop=0.0,
                init_values=None,
                drop_path=0.,
                act_layer=nn.GELU,
                norm_layer=Qwen2RMSNorm,
                prefix_token_length=0
            ) for _ in range(4)
        ])
        self.norm = Qwen2RMSNorm(config['hidden_size'])
        self.patch_embedding = nn.Sequential(
            nn.Linear(config['patch_size'], config['hidden_size'], bias=False),
            nn.Dropout(0.0)
        )
        
        self.ts_proj_head = nn.Linear(config['hidden_size'], config['out_hidden_size'])
        # self.ts_pool_head = SiglipMultiheadAttentionPoolingHead(config)
    
    def encode(self, x, attn_mask):
        B,n_vars,N,C = x.shape
        for layer in self.layers:
            x = layer(x, prefix_seq_len=None, attn_mask=attn_mask)
        
        x_ori = x
        x = self.norm(x)
        try:
            assert not has_nan(x)
        except:
            print("$$", x_ori.abs().max().item(), x_ori.dtype, self.norm.weight.dtype)
            raise ValueError
        return x

    def forward(self, x, patch_cnt, ts_pad_cnt):

        x = self._pad_to_batch(x, patch_cnt, patch_cnt.max().item()) # B, L, P
        attn_mask = self._create_attention_mask(patch_cnt, patch_cnt.max().item(), x.device)  # (B, L)
        x = x.unsqueeze(-1).permute(0, 3, 1, 2) # B, 1, L, P
        x = self.patch_embedding(x) # B, 1, L, D
        x = self.encode(x, attn_mask) # B, 1, L, D
        x = self._unpad_to_tokens(x.squeeze(1), patch_cnt)
        x = self.ts_proj_head(x)
        # batch_ts_pool_tokens = self.ts_pool_head(x, patch_cnt)

        return x
    
    def _create_attention_mask(self, num_tokens_per_sample, max_len, device):

        batch_size = num_tokens_per_sample.shape[0]
        attention_mask = torch.zeros(batch_size, max_len, device=device)
        
        for i in range(batch_size):
            seq_len = num_tokens_per_sample[i]
            attention_mask[i, :seq_len] = 1
        
        return attention_mask.bool()

    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):

        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, tensor.shape[-1], 
                                  device=tensor.device, dtype=tensor.dtype)
        # batch_tensor = []
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            # batch_tensor.append(tensor[start_idx:end_idx])
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor

    def _unpad_to_tokens(self, x, num_tokens_per_sample):

        batch_size, max_len, d_model = x.shape
        total_tokens = num_tokens_per_sample.sum().item()
        
        unpadded_tensor = torch.zeros(total_tokens, d_model, 
                                    device=x.device, dtype=x.dtype)
        
        start_idx = 0
        for i in range(batch_size):
            num_tokens = num_tokens_per_sample[i]
            valid_slice = x[i, :num_tokens]
            end_idx = start_idx + num_tokens
            unpadded_tensor[start_idx:end_idx] = valid_slice
            start_idx = end_idx
        
        return unpadded_tensor

class AttentionPooling(nn.Module):
    
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Attention mechanism: learnable query vector
        self.attention_query = nn.Parameter(torch.randn(hidden_size))
        
        # Linear transformation for keys
        self.key_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # Scale factor for attention scores (sqrt(d_k))
        self.scale = hidden_size ** -0.5
    
    def forward(self, token_embeddings, token_counts):
        """
        Args:
            token_embeddings: Tensor of shape (N, D) where N is total tokens across all samples
            token_counts: Tensor of shape (B,) indicating number of tokens for each sample
        Returns:
            pooled_embeddings: Tensor of shape (B, D)
        """
        batch_size = token_counts.shape[0]
        hidden_size = self.hidden_size
        
        # 1. Create attention mask from token_counts
        max_tokens = token_counts.max().item()
        attention_mask = self._create_attention_mask(token_counts, max_tokens)
        
        # 2. Reshape token_embeddings to (B, max_tokens, D)
        padded_embeddings = self._pad_and_reshape(token_embeddings, token_counts, max_tokens)
        
        # 3. Compute attention scores
        # Project to key space: (B, max_tokens, D)
        keys = self.key_proj(padded_embeddings)
        
        # Expand query to match batch size: (B, 1, D)
        query = self.attention_query.unsqueeze(0).unsqueeze(1).expand(batch_size, 1, hidden_size)
        
        # Compute attention scores: (B, 1, max_tokens)
        attn_scores = torch.bmm(query, keys.transpose(1, 2)) * self.scale
        
        # 4. Apply attention mask and softmax
        # Convert mask to attention mask format (1 for valid, 0 for padding)
        extended_mask = attention_mask.unsqueeze(1)  # (B, 1, max_tokens)
        
        # Fill masked positions with very small value before softmax
        attn_scores = attn_scores.masked_fill(
            extended_mask == 0, 
            torch.finfo(attn_scores.dtype).min
        )
        
        # Apply softmax (use float32 for numerical stability)
        attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(attn_scores.dtype)
        
        # 5. Apply attention weights to get pooled embeddings
        # (B, 1, max_tokens) @ (B, max_tokens, D) -> (B, 1, D)
        pooled_embeddings = torch.bmm(attn_weights, padded_embeddings)
        
        # Squeeze to (B, D)
        pooled_embeddings = pooled_embeddings.squeeze(1)
        
        return pooled_embeddings
    
    def _create_attention_mask(self, token_counts, max_tokens):
        """
        Create attention mask from token counts.
        
        Args:
            token_counts: Tensor of shape (B,)
            max_tokens: int, maximum number of tokens in batch
            
        Returns:
            attention_mask: Tensor of shape (B, max_tokens) where 1 indicates valid tokens
        """
        batch_size = token_counts.shape[0]
        device = token_counts.device
        
        # Create range tensor: [0, 1, 2, ..., max_tokens-1]
        range_tensor = torch.arange(max_tokens, device=device).unsqueeze(0).expand(batch_size, max_tokens)
        
        # Create mask: for each sample, first 'token_count' positions are valid
        token_counts_expanded = token_counts.unsqueeze(1).expand(batch_size, max_tokens)
        attention_mask = (range_tensor < token_counts_expanded).to(torch.float32)
        
        return attention_mask
    
    def _pad_and_reshape(self, token_embeddings, token_counts, max_tokens):
        """
        Pad and reshape the concatenated token embeddings to batched format.
        
        Args:
            token_embeddings: (N, D)
            token_counts: (B,)
            max_tokens: int
            
        Returns:
            padded_embeddings: (B, max_tokens, D)
        """
        batch_size = token_counts.shape[0]
        hidden_size = token_embeddings.shape[1]
        device = token_embeddings.device
        
        # Split the concatenated embeddings into list of tensors
        embeddings_list = torch.split(token_embeddings, token_counts.tolist())
        
        # Pad each sequence to max_tokens
        padded_list = []
        for emb in embeddings_list:
            if emb.shape[0] < max_tokens:
                # Need padding
                padding_size = max_tokens - emb.shape[0]
                padding = torch.zeros(padding_size, hidden_size, device=device, dtype=emb.dtype)
                padded_emb = torch.cat([emb, padding], dim=0)
            else:
                padded_emb = emb
            padded_list.append(padded_emb)
        
        # Stack to create batched tensor
        padded_embeddings = torch.stack(padded_list, dim=0)
        
        return padded_embeddings

class ControlAttentionPooling(nn.Module):
    
    def __init__(self, hidden_size, num_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Attention mechanism: learnable query vector
        self.attention_query = nn.Parameter(torch.randn(num_size, hidden_size))
        self.num_size = num_size
        
        # Linear transformation for keys
        self.key_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # Scale factor for attention scores (sqrt(d_k))
        self.scale = hidden_size ** -0.5
    
    def forward(self, token_embeddings, token_counts):
        """
        Args:
            token_embeddings: Tensor of shape (N, D) where N is total tokens across all samples
            token_counts: Tensor of shape (B,) indicating number of tokens for each sample
        Returns:
            pooled_embeddings: Tensor of shape (B, D)
        """
        batch_size = token_counts.shape[0]
        hidden_size = self.hidden_size
        
        # 1. Create attention mask from token_counts
        max_tokens = token_counts.max().item()
        attention_mask = self._create_attention_mask(token_counts, max_tokens)
        
        # 2. Reshape token_embeddings to (B, max_tokens, D)
        padded_embeddings = self._pad_and_reshape(token_embeddings, token_counts, max_tokens)
        
        # 3. Compute attention scores
        # Project to key space: (B, max_tokens, D)
        keys = self.key_proj(padded_embeddings)
        
        # Expand query to match batch size: (B, n, D)
        query = self.attention_query.unsqueeze(0).expand(batch_size, self.num_size, hidden_size)
        
        # Compute attention scores: (B, 1, max_tokens)
        attn_scores = torch.bmm(query, keys.transpose(1, 2)) * self.scale
        
        # 4. Apply attention mask and softmax
        # Convert mask to attention mask format (1 for valid, 0 for padding)
        extended_mask = attention_mask.unsqueeze(1).expand(batch_size, self.num_size, max_tokens)  # (B, n, max_tokens)
        
        # Fill masked positions with very small value before softmax
        attn_scores = attn_scores.masked_fill(
            extended_mask == 0, 
            torch.finfo(attn_scores.dtype).min
        )
        
        # Apply softmax (use float32 for numerical stability)
        attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(attn_scores.dtype)
        
        # 5. Apply attention weights to get pooled embeddings
        # (B, n, max_tokens) @ (B, max_tokens, D) -> (B, n, D)
        pooled_embeddings = torch.bmm(attn_weights, padded_embeddings)
        
        return pooled_embeddings
    
    def _create_attention_mask(self, token_counts, max_tokens):
        """
        Create attention mask from token counts.
        
        Args:
            token_counts: Tensor of shape (B,)
            max_tokens: int, maximum number of tokens in batch
            
        Returns:
            attention_mask: Tensor of shape (B, max_tokens) where 1 indicates valid tokens
        """
        batch_size = token_counts.shape[0]
        device = token_counts.device
        
        # Create range tensor: [0, 1, 2, ..., max_tokens-1]
        range_tensor = torch.arange(max_tokens, device=device).unsqueeze(0).expand(batch_size, max_tokens)
        
        # Create mask: for each sample, first 'token_count' positions are valid
        token_counts_expanded = token_counts.unsqueeze(1).expand(batch_size, max_tokens)
        attention_mask = (range_tensor < token_counts_expanded).to(torch.float32)
        
        return attention_mask
    
    def _pad_and_reshape(self, token_embeddings, token_counts, max_tokens):
        """
        Pad and reshape the concatenated token embeddings to batched format.
        
        Args:
            token_embeddings: (N, D)
            token_counts: (B,)
            max_tokens: int
            
        Returns:
            padded_embeddings: (B, max_tokens, D)
        """
        batch_size = token_counts.shape[0]
        hidden_size = token_embeddings.shape[1]
        device = token_embeddings.device
        
        # Split the concatenated embeddings into list of tensors
        embeddings_list = torch.split(token_embeddings, token_counts.tolist())
        
        # Pad each sequence to max_tokens
        padded_list = []
        for emb in embeddings_list:
            if emb.shape[0] < max_tokens:
                # Need padding
                padding_size = max_tokens - emb.shape[0]
                padding = torch.zeros(padding_size, hidden_size, device=device, dtype=emb.dtype)
                padded_emb = torch.cat([emb, padding], dim=0)
            else:
                padded_emb = emb
            padded_list.append(padded_emb)
        
        # Stack to create batched tensor
        padded_embeddings = torch.stack(padded_list, dim=0)
        
        return padded_embeddings


class CrossAttentionModalityFusion(nn.Module):
    """Cross attention module for modality fusion between TS and image features"""
    
    def __init__(self, hidden_size, num_heads, dropout=0.1, use_detach=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_detach = use_detach
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Pre-LayerNorm for query, key, value projections
        self.q_norm = Qwen2RMSNorm(hidden_size)
        self.kv_norm = Qwen2RMSNorm(hidden_size)
        
        # Linear projections for query, key, value
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Scale factor
        self.scale = self.head_dim ** -0.5
        
    def forward(self, q, kv, q_num_tokens_per_sample=None, kv_num_tokens_per_sample=None):
        """
        Args:
            q: query tensor of shape (total_q_tokens, hidden_size)
            kv: key/value tensor of shape (total_kv_tokens, hidden_size)
            q_num_tokens_per_sample: tensor of shape (batch_size,) indicating number of query tokens per sample
            kv_num_tokens_per_sample: tensor of shape (batch_size,) indicating number of key/value tokens per sample
        Returns:
            attended features of shape (total_q_tokens, hidden_size)
        """
        q_batch_flag, kv_batch_flag = False, False
        if q_num_tokens_per_sample is None:
            assert len(q.shape) == 3
            q_num_tokens_per_sample = torch.tensor([q.shape[1]] * q.shape[0], device=q.device).long()
            q_batch_flag = True
        if kv_num_tokens_per_sample is None:
            assert len(kv.shape) == 3
            kv_num_tokens_per_sample = torch.tensor([kv.shape[1]] * kv.shape[0], device=kv.device).long()
            kv_batch_flag = True
            
        batch_size = q_num_tokens_per_sample.shape[0]
        assert batch_size == kv_num_tokens_per_sample.shape[0]
        if self.use_detach:
            kv = kv.detach()
        
        # Apply pre-LayerNorm
        q_norm = self.q_norm(q)
        kv_norm = self.kv_norm(kv)
        
        # Project to query, key, value
        Q = self.q_proj(q_norm)  # (total_q_tokens, hidden_size)
        K = self.k_proj(kv_norm)  # (total_kv_tokens, hidden_size)
        V = self.v_proj(kv_norm)  # (total_kv_tokens, hidden_size)
        
        # Pad sequences to same length for batch processing
        max_q_len = q_num_tokens_per_sample.max().item()
        max_kv_len = kv_num_tokens_per_sample.max().item()
        
        # Pad Q to (batch_size, max_q_len, hidden_size)
        Q_padded = self._pad_to_batch(Q, q_num_tokens_per_sample, max_q_len, flag=q_batch_flag)
        # Pad K, V to (batch_size, max_kv_len, hidden_size)
        K_padded = self._pad_to_batch(K, kv_num_tokens_per_sample, max_kv_len, flag=kv_batch_flag)
        V_padded = self._pad_to_batch(V, kv_num_tokens_per_sample, max_kv_len, flag=kv_batch_flag)
        
        # Reshape for multi-head attention
        Q_padded = Q_padded.view(batch_size, max_q_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_q_len, head_dim)
        K_padded = K_padded.view(batch_size, max_kv_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_kv_len, head_dim)
        V_padded = V_padded.view(batch_size, max_kv_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_kv_len, head_dim)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q_padded, K_padded.transpose(-2, -1)) * self.scale  # (bs, num_heads, max_q_len, max_kv_len)
        
        # Create attention mask
        if not (q_batch_flag and kv_batch_flag):
            attention_mask = self._create_attention_mask(
                q_num_tokens_per_sample, 
                kv_num_tokens_per_sample, 
                max_q_len, 
                max_kv_len, 
                Q.device
            )
            attn_scores = attn_scores.masked_fill(attention_mask.unsqueeze(1) == 0, torch.finfo(Q.dtype).min)
        
        # Apply softmax
        # attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = nn.functional.softmax(attn_scores, dim=-1, dtype=torch.float32).to(Q.dtype)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V_padded)  # (bs, num_heads, max_q_len, head_dim)
        
        # Reshape back and remove padding
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, max_q_len, self.hidden_size)
        attn_output = self._unpad_from_batch(attn_output, q_num_tokens_per_sample, flag=q_batch_flag)  # (total_q_tokens, hidden_size)
        
        # Output projection
        attn_output = self.out_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        
        return attn_output

    def _create_attention_mask(self, q_num_tokens_per_sample, kv_num_tokens_per_sample, max_q_len, max_kv_len, device):
        """
        Create attention mask to prevent cross-sample attention and handle padding
        Args:
            q_num_tokens_per_sample: tensor of shape (batch_size,)
            kv_num_tokens_per_sample: tensor of shape (batch_size,)
            max_q_len: maximum query length
            max_kv_len: maximum key/value length
        Returns:
            attention_mask: tensor of shape (batch_size, max_q_len, max_kv_len)
        """
        batch_size = q_num_tokens_per_sample.shape[0]
        attention_mask = torch.zeros(batch_size, max_q_len, max_kv_len, device=device)
        
        for i in range(batch_size):
            q_len = q_num_tokens_per_sample[i]
            kv_len = kv_num_tokens_per_sample[i]
            attention_mask[i, :q_len, :kv_len] = 1
        
        return attention_mask.bool()

    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len, flag=False):
        """Pad flattened tokens to batch format"""
        if flag:
            return tensor
        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, self.hidden_size, device=tensor.device, dtype=tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor

    def _unpad_from_batch(self, padded_tensor, num_tokens_per_sample, flag=False):
        """Convert batch format back to flattened tokens"""
        if flag:
            return padded_tensor
        batch_size, max_len, hidden_size = padded_tensor.shape
        total_tokens = num_tokens_per_sample.sum().item()
        unpadded_tensor = torch.zeros(total_tokens, hidden_size, device=padded_tensor.device, dtype=padded_tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            unpadded_tensor[start_idx:end_idx] = padded_tensor[i, :num_tokens]
            start_idx = end_idx
        
        return unpadded_tensor

class TSAsQAttention(CrossAttentionModalityFusion):
    """Time series as query, image as key/value attention"""
    pass

class ImgAsQAttention(CrossAttentionModalityFusion):
    """Image as query, time series as key/value attention"""
    pass

class AdaptiveAddition(nn.Module):
    
    def __init__(self, hidden_size, add_mode="single", granularity="dim", pooling_type="attn"):
        super().__init__()
        self.hidden_size = hidden_size
        self.pooling_type = pooling_type
        
        if add_mode != "naive":
            if granularity == "dim":
                self.gate = nn.Sequential(
                    nn.Linear(hidden_size * 2, hidden_size),
                    nn.GELU(),
                    nn.Linear(hidden_size, hidden_size),
                    nn.Sigmoid()
                )
            elif granularity == "token":
                self.gate = nn.Sequential(
                    nn.Linear(hidden_size * 2, hidden_size),
                    nn.GELU(),
                    nn.Linear(hidden_size, 1),
                    nn.Sigmoid()
                )
            elif granularity == "seq":
                self.gate = nn.Sequential(
                    nn.Linear(hidden_size * 2, hidden_size),
                    nn.GELU(),
                    nn.Linear(hidden_size, 1),
                    nn.Sigmoid()
                )
                # 注意力池化权重
                if pooling_type == "attn":
                    self.attention_pool = nn.Sequential(
                        nn.Linear(hidden_size * 2, hidden_size),
                        nn.Tanh(),
                        nn.Linear(hidden_size, 1),
                        nn.Softmax(dim=1)
                    )
        else:
            self.gate = None
            
        self.add_mode = add_mode
        self.granularity = granularity
        
    def forward(self, x1, x2):
        if self.add_mode == "naive":
            return 0.5 * (x1 + x2)

        gate_input = torch.cat([x1, x2], dim=-1)
        
        if self.granularity == "seq":
            raise ValueError
            if self.pooling_type == "mean":
                # 平均池化
                global_feature = torch.mean(gate_input, dim=1)
            elif self.pooling_type == "attn":
                # 注意力池化
                attention_scores = self.attention_pool(gate_input)  # (B, L, 1)
                global_feature = torch.sum(attention_scores * gate_input, dim=1)
            else:
                raise ValueError(f"Unsupported pooling_type: {self.pooling_type}") 
            gate_weights = self.gate(global_feature) # (B, 1)
            gate_weights = gate_weights.unsqueeze(1)
        elif self.granularity == "token":
            gate_weights = self.gate(gate_input)
        elif self.granularity == "dim":
            gate_weights = self.gate(gate_input)
        else:
            raise ValueError(f"Unsupported granularity: {self.granularity}")
        
        if self.add_mode == "single":
            fused_output = x1 + gate_weights * x2
        elif self.add_mode == "both":
            fused_output = gate_weights * x1 + (1 - gate_weights) * x2
        else:
            raise ValueError(f"Unsupported add_mode: {self.add_mode}")
        
        return fused_output

class SimpleVAE(nn.Module):
    
    def __init__(self, input_dim):
        super().__init__()
        latent_dim = input_dim // 4
        hidden_dim = latent_dim * 2
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
        
        self.latent_dim = latent_dim
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def forward(self, ts_embeds, img_embeds=None, num_ts_tokens_per_sample=None, num_img_tokens_per_sample=None):
        """
        Args:
            ts_embeds: (N, D) text token embeddings
            img_embeds: (N, D) image token embeddings  
            num_ts_tokens_per_sample: (B,) number of text tokens per sample
            num_img_tokens_per_sample: (B,) number of image tokens per sample
        Returns:
            total_loss: scalar tensor
            recon_loss: scalar tensor
            kl_loss: scalar tensor
            recon_embeds: (N, D) reconstructed image embeddings
        """
        # Encode text tokens to hidden representation
        hidden = self.encoder(ts_embeds)  # (N, hidden_dim)
        
        # Get mu and logvar by chunking hidden
        mu, logvar = hidden.chunk(2, dim=-1)  # both (N, hidden_dim//2)
        mu = mu * 0.1
        logvar = logvar * 0.001
        
        # Sample latent z
        z = self.reparameterize(mu, logvar)  # (N, hidden_dim//2)
        
        # Decode to reconstruct image tokens
        recon_embeds = self.decoder(z)  # (N, D)
        
        if img_embeds is not None:
            recon_loss = F.l1_loss(recon_embeds, img_embeds, reduction='mean')
            kl_loss = 0.5 * torch.sum(mu.pow(2) + torch.exp(logvar) - logvar - 1)
        else:
            recon_loss, kl_loss = None, None
        
        return recon_embeds, recon_loss, kl_loss


class ImagePatternExtraction(nn.Module):
    """Extract pattern tokens from image features with diversity constraint"""
    
    def __init__(self, hidden_size, num_patterns=16, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_patterns = num_patterns
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Learnable pattern tokens
        self.pattern_tokens = nn.Parameter(torch.randn(num_patterns, hidden_size))
        nn.init.normal_(self.pattern_tokens, std=0.02)
        
        # Normalization
        self.pattern_norm = Qwen2RMSNorm(hidden_size)
        self.img_norm = Qwen2RMSNorm(hidden_size)
        
        # Projections for attention
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Scale factor
        self.scale = self.head_dim ** -0.5
        
    def forward(self, img_embeds, num_img_tokens_per_sample, values=None):
        """
        Args:
            img_embeds: image embeddings of shape (total_img_tokens, hidden_size)
            num_img_tokens_per_sample: tensor of shape (batch_size,) indicating number of image tokens per sample
        Returns:
            pattern_embeds: extracted pattern tokens (batch_size, num_patterns, hidden_size)
            diversity_loss: diversity constraint loss (scalar)
        """
        batch_size = num_img_tokens_per_sample.shape[0]
        max_img_len = num_img_tokens_per_sample.max().item()
        
        # Normalize
        img_norm = self.img_norm(img_embeds)
        if values is not None:
            v_img_norm = self.img_norm(values)
        pattern_norm = self.pattern_norm(self.pattern_tokens)
        
        # Expand pattern tokens for each sample in batch
        pattern_expanded = pattern_norm.unsqueeze(0).expand(batch_size, -1, -1)  # (bs, num_patterns, hidden_size)
        
        # Project
        Q = self.q_proj(pattern_expanded)  # (bs, num_patterns, hidden_size)
        K = self.k_proj(img_norm)  # (total_img_tokens, hidden_size)
        if values is not None:
            V = self.v_proj(v_img_norm)  # (total_img_tokens, hidden_size)
        else:
            V = self.v_proj(img_norm)  # (total_img_tokens, hidden_size)
        
        # Pad image features
        K_padded = self._pad_to_batch(K, num_img_tokens_per_sample, max_img_len)  # (bs, max_img_len, hidden_size)
        V_padded = self._pad_to_batch(V, num_img_tokens_per_sample, max_img_len)  # (bs, max_img_len, hidden_size)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, self.num_patterns, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, num_patterns, head_dim)
        K_padded = K_padded.view(batch_size, max_img_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_img_len, head_dim)
        V_padded = V_padded.view(batch_size, max_img_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_img_len, head_dim)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K_padded.transpose(-2, -1)) * self.scale  # (bs, num_heads, num_patterns, max_img_len)
        
        # Create attention mask for padding
        attention_mask = self._create_attention_mask(num_img_tokens_per_sample, max_img_len, img_embeds.device)
        attn_scores = attn_scores.masked_fill(attention_mask.unsqueeze(1).unsqueeze(2) == 0, torch.finfo(Q.dtype).min)
        
        # Apply softmax with float32 precision
        attn_weights = nn.functional.softmax(attn_scores, dim=-1, dtype=torch.float32).to(Q.dtype)  # (bs, num_heads, num_patterns, max_img_len)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Compute diversity loss (penalize similar attention patterns)
        diversity_loss = self._compute_diversity_loss(attn_weights, attention_mask)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V_padded)  # (bs, num_heads, num_patterns, head_dim)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, self.num_patterns, self.hidden_size)
        
        # Output projection
        pattern_embeds = self.out_proj(attn_output)
        pattern_embeds = self.resid_dropout(pattern_embeds)
        
        return pattern_embeds, diversity_loss
    
    def _compute_diversity_loss(self, attn_weights, attention_mask):
        """
        Compute diversity loss to ensure different patterns attend to different regions
        Args:
            attn_weights: (bs, num_heads, num_patterns, max_img_len)
            attention_mask: (bs, max_img_len)
        Returns:
            diversity_loss: scalar
        """
        # Average over heads
        attn_avg = attn_weights.mean(dim=1)  # (bs, num_patterns, max_img_len)
        
        # Mask out padding positions
        attn_avg = attn_avg * attention_mask.unsqueeze(1).float()
        
        # Normalize to sum to 1 for each pattern
        # attn_sum = attn_avg.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        # attn_normalized = attn_avg / attn_sum  # (bs, num_patterns, max_img_len)
        attn_normalized = F.normalize(attn_avg, p=2, dim=-1)
        attn_flat = attn_normalized  # (bs, num_patterns, seq_len)
        batch_size, num_patterns, seq_len = attn_flat.shape
        
        # Compute dot product between all pairs of patterns
        similarity = torch.bmm(attn_flat, attn_flat.transpose(1, 2))  # (bs, num_patterns, num_patterns)
        
        # Mask out diagonal (self-similarity)
        mask = torch.eye(num_patterns, device=similarity.device, dtype=torch.bool).unsqueeze(0)
        similarity = similarity.masked_fill(mask, 0)
        diversity_loss = similarity.mean()
        
        return diversity_loss
    
    def _create_attention_mask(self, num_tokens_per_sample, max_len, device):
        """Create mask for padded positions"""
        batch_size = num_tokens_per_sample.shape[0]
        attention_mask = torch.zeros(batch_size, max_len, device=device)
        
        for i in range(batch_size):
            num_tokens = num_tokens_per_sample[i]
            attention_mask[i, :num_tokens] = 1
        
        return attention_mask.bool()
    
    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):
        """Pad flattened tokens to batch format"""
        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, self.hidden_size, device=tensor.device, dtype=tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor

class NumericalPatternFusion(nn.Module):
    """Fuse decomposed time series with images and pattern tokens"""
    
    def __init__(self, hidden_size, num_heads=8, dropout=0.1, kernel_size=3, adadd_flag=False, use_ts_stat=False, use_dcross=False, fuse_param=None, 
                 decomp_type=None, gen_param=None, nosem=False, fuse_details=False, fuse_homo=False, fuse_details_ori=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.img_simple = fuse_param["img_simple"]
        self.decomp_type = decomp_type
        self.gen_param = gen_param
        self.fuse_homo = fuse_homo
        if self.fuse_homo:
            assert fuse_details
            self.fuse_homo_ts_layer = AdaptiveAddition(hidden_size, add_mode="single", granularity="token")
            self.fuse_homo_img_layer = AdaptiveAddition(hidden_size, add_mode="single", granularity="token")
        
        if "gen" in self.decomp_type:
            self.vae_model = SimpleVAE(hidden_size)
            self.recon_post_probe = nn.Linear(hidden_size, hidden_size)
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Learnable fusion weights for decomposed TS components
        if not self.img_simple:
            self.trend_layer = nn.Linear(hidden_size, hidden_size)
            self.seasonal_layer = nn.Linear(hidden_size, hidden_size)
            self.noise_layer = nn.Linear(hidden_size, hidden_size)
            self.img_layer = nn.Conv1d(in_channels=hidden_size, out_channels=hidden_size, kernel_size=kernel_size,
                stride=1, padding=(kernel_size - 1) // 2, bias=True)
            self.weight_generator = nn.Linear(hidden_size, 3)
        
        # Pattern-to-TS attention (pattern tokens as KV, TS as Q)
        self.ts_norm = Qwen2RMSNorm(hidden_size)
        self.pattern_norm = Qwen2RMSNorm(hidden_size)
        
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        self.scale = self.head_dim ** -0.5
        
        self.use_dcross = use_dcross
        if use_dcross:
            self.img_as_q_attention = ImgAsQAttention(hidden_size=hidden_size, num_heads=8, dropout=0.) 
            # if self.img_simple:
            #     self.img_as_q_attention_2 = ImgAsQAttention(hidden_size=hidden_size, num_heads=8, dropout=0.)
            #     self.img_as_q_attention_3 = ImgAsQAttention(hidden_size=hidden_size, num_heads=8, dropout=0.)
        self.nosem = nosem
        if nosem:
            self.ts_as_q_attention = TSAsQAttention(hidden_size=hidden_size, num_heads=8, dropout=0.) 
        self.fuse_details = fuse_details
        self.fuse_details_ori = fuse_details_ori
        if fuse_details:
            self.img_as_q_attention_disent = ImgAsQAttention(hidden_size=hidden_size, num_heads=8, dropout=0.) 
        
        self.adadd_flag = adadd_flag
        if adadd_flag:
            self.img_adaptive_fusion = AdaptiveAddition(hidden_size, add_mode=fuse_param["adadd_mode"], granularity=fuse_param["gran"])
            self.ts_adaptive_fusion = AdaptiveAddition(hidden_size, add_mode=fuse_param["adadd_mode"], granularity=fuse_param["gran"])
        
        self.use_ts_stat = use_ts_stat
        if use_ts_stat:
            self.stat_img_adaptive_fusion = AdaptiveAddition(hidden_size, add_mode=fuse_param["stat_mode"], granularity=fuse_param["gran"])
            self.ts_as_q_stat_as_kv_attention = TSAsQAttention(hidden_size=hidden_size, num_heads=8, dropout=0.)
        
    def forward(self, ts_embeds, ts_stat_embeds, ts_trend, ts_seasonal, ts_noise, img_embeds, pattern_embeds, num_stat_tokens_per_sample, 
                num_ts_tokens_per_sample, num_img_tokens_per_sample, img_only=False, dp_param=None, disent_inputs=None, is_llm_freeze=None):
        """
        Args:
            ts_embeds: original TS embeddings (total_ts_tokens, hidden_size)
            ts_trend: trend component embeddings (total_ts_tokens, hidden_size)
            ts_seasonal: seasonal component embeddings (total_ts_tokens, hidden_size)
            ts_noise: noise component embeddings (total_ts_tokens, hidden_size)
            img_embeds: image embeddings (total_img_tokens, hidden_size)
            pattern_embeds: extracted pattern tokens (batch_size, num_patterns, hidden_size)
            num_ts_tokens_per_sample: (batch_size,)
            num_img_tokens_per_sample: (batch_size,)
        Returns:
            fused_ts_embeds: TS with pattern information (total_ts_tokens, hidden_size)
            fused_img_embeds: Images with decomposed TS information (total_img_tokens + 3*total_ts_tokens, hidden_size)
        """
        batch_size = num_ts_tokens_per_sample.shape[0]
        loss_dict = {}

        if dp_param is not None and dp_param["no_img"]:
            fused_img_embeds = img_embeds
        else:
            # Step 1: Fuse decomposed TS components into image tokens
            # construct token-wise fusion weights
            if "gen" in self.decomp_type:
                _, recon_loss, kl_loss = self.vae_model(ts_embeds.detach(), img_embeds.detach())
                ts_recon_embeds, _, _ = self.vae_model(ts_embeds.detach())
                fused_decomp_ts_feats = self.recon_post_probe(ts_recon_embeds.detach())
                if self.training:
                    loss_dict.update({"recon": recon_loss, "kl": kl_loss})
            elif self.decomp_type == "none":
                fused_decomp_ts_feats = self.img_as_q_attention(q=img_embeds, kv=ts_embeds, 
                                                        q_num_tokens_per_sample=num_img_tokens_per_sample, 
                                                        kv_num_tokens_per_sample=num_ts_tokens_per_sample)
            else:
                if self.img_simple:
                    if self.use_dcross:
                        trend_transformed = self.img_as_q_attention(q=img_embeds, kv=ts_trend, 
                                                                q_num_tokens_per_sample=num_img_tokens_per_sample, 
                                                                kv_num_tokens_per_sample=num_ts_tokens_per_sample)
                        seasonal_transformed = self.img_as_q_attention(q=img_embeds, kv=ts_seasonal, 
                                                                q_num_tokens_per_sample=num_img_tokens_per_sample, 
                                                                kv_num_tokens_per_sample=num_ts_tokens_per_sample)
                        noise_transformed = self.img_as_q_attention(q=img_embeds, kv=ts_noise, 
                                                                q_num_tokens_per_sample=num_img_tokens_per_sample, 
                                                                kv_num_tokens_per_sample=num_ts_tokens_per_sample)
                    else:
                        trend_transformed, seasonal_transformed, noise_transformed = ts_trend, ts_seasonal, ts_noise
                    fused_decomp_ts_feats = trend_transformed + seasonal_transformed + noise_transformed
                else:
                    max_img_len = num_img_tokens_per_sample.max().item()
                    img_embeds_padded = self._pad_to_batch(img_embeds, num_img_tokens_per_sample, max_img_len)
                    img_transformed_padded = self.img_layer(img_embeds_padded.permute(0, 2, 1)).permute(0, 2, 1)
                    img_transformed = self._unpad_from_batch(img_transformed_padded, num_img_tokens_per_sample)
                    fuse_weights = self.weight_generator(img_transformed) # N, 3
                    fuse_weights = F.softmax(fuse_weights, dim=-1, dtype=torch.float32).to(img_transformed.dtype) # N, 3
                    
                    # fuse trend, seasonal, noise
                    trend_transformed = self.trend_layer(ts_trend) # N, D
                    seasonal_transformed = self.seasonal_layer(ts_seasonal) # N, D
                    noise_transformed = self.noise_layer(ts_noise) # N, D
                    fused_decomp_ts_feats = (fuse_weights.unsqueeze(-1) * torch.stack(
                        [trend_transformed, seasonal_transformed, noise_transformed], dim=1)).sum(1) # N, D
                    if self.use_dcross:
                        fused_decomp_ts_feats = self.img_as_q_attention(q=img_embeds, kv=fused_decomp_ts_feats, 
                                                                q_num_tokens_per_sample=num_img_tokens_per_sample, 
                                                                kv_num_tokens_per_sample=num_ts_tokens_per_sample)
            if self.adadd_flag:
                fused_img_embeds = self.img_adaptive_fusion(img_embeds, fused_decomp_ts_feats)
            else:
                fused_img_embeds = img_embeds + fused_decomp_ts_feats 
        
        if self.fuse_homo:
            (ts_embeds_homo, ts_embeds_hetero), (img_embeds_homo, img_embeds_hetero), disentangle_param = disent_inputs
        
        assert dp_param["no_img"]
        if self.fuse_details:
            if not (dp_param["trainable_fuse"] and is_llm_freeze is not None and is_llm_freeze):
                (ts_embeds_homo, ts_embeds_hetero), _, disentangle_param = disent_inputs
                if self.fuse_details_ori and not self.fuse_homo:
                    assert ts_embeds_hetero is None
                fused_decomp_ts_feats = self.img_as_q_attention_disent(q=img_embeds, kv=ts_embeds_hetero if not self.fuse_details_ori else ts_embeds, 
                                                    q_num_tokens_per_sample=num_img_tokens_per_sample, 
                                                    kv_num_tokens_per_sample=num_ts_tokens_per_sample)
                if self.fuse_homo:
                    fused_img_embeds = self.fuse_homo_img_layer(img_embeds, img_embeds_homo) + fused_decomp_ts_feats 
                else:
                    fused_img_embeds = img_embeds + fused_decomp_ts_feats 
        
        if img_only:
            fused_ts_embeds = None
        elif dp_param is not None and dp_param["no_ts"]:
            fused_ts_embeds = ts_embeds
        else:
            # Step 2: Fuse pattern tokens into TS tokens via attention
            # TS tokens as queries, pattern tokens as key-values
            if self.nosem:
                assert len(pattern_embeds.shape) == 2
                attn_output = self.ts_as_q_attention(q=ts_embeds, kv=pattern_embeds, 
                                                    q_num_tokens_per_sample=num_ts_tokens_per_sample, 
                                                    kv_num_tokens_per_sample=num_img_tokens_per_sample)
            else:
                if disent_inputs is not None:
                    (ts_embeds_homo, ts_embeds_hetero), _, disentangle_param = disent_inputs
                    if disentangle_param["fuse"]["use_fuse"] and disentangle_param["fuse"]["q"] != "ori":
                        if disentangle_param["fuse"]["q"] == "homo":
                            ts_norm = self.ts_norm(ts_embeds_homo)
                        elif disentangle_param["fuse"]["q"] == "hetero":
                            ts_norm = self.ts_norm(ts_embeds_hetero)
                        else:
                            raise ValueError
                    else:
                        ts_norm = self.ts_norm(ts_embeds)
                else:
                    ts_norm = self.ts_norm(ts_embeds)
                pattern_flat = pattern_embeds.view(batch_size * pattern_embeds.shape[1], -1)  # (bs * num_patterns, hidden_size)
                pattern_norm = self.pattern_norm(pattern_flat)
                
                # Project
                Q = self.q_proj(ts_norm)  # (total_ts_tokens, hidden_size)
                K = self.k_proj(pattern_norm)  # (bs * num_patterns, hidden_size)
                V = self.v_proj(pattern_norm)  # (bs * num_patterns, hidden_size)
                
                # Pad to batch format
                max_ts_len = num_ts_tokens_per_sample.max().item()
                num_patterns = pattern_embeds.shape[1]
                
                Q_padded = self._pad_to_batch(Q, num_ts_tokens_per_sample, max_ts_len)  # (bs, max_ts_len, hidden_size)
                
                # Reshape K, V for each sample in batch
                K_batched = K.view(batch_size, num_patterns, self.hidden_size)  # (bs, num_patterns, hidden_size)
                V_batched = V.view(batch_size, num_patterns, self.hidden_size)  # (bs, num_patterns, hidden_size)
                
                # Reshape for multi-head attention
                Q_padded = Q_padded.view(batch_size, max_ts_len, self.num_heads, self.head_dim).transpose(1, 2)
                K_batched = K_batched.view(batch_size, num_patterns, self.num_heads, self.head_dim).transpose(1, 2)
                V_batched = V_batched.view(batch_size, num_patterns, self.num_heads, self.head_dim).transpose(1, 2)
                
                # Compute attention scores
                attn_scores = torch.matmul(Q_padded, K_batched.transpose(-2, -1)) * self.scale
                
                # Create mask for TS padding
                ts_mask = self._create_ts_mask(num_ts_tokens_per_sample, max_ts_len, ts_embeds.device)
                attn_scores = attn_scores.masked_fill(ts_mask.unsqueeze(1).unsqueeze(-1) == 0, torch.finfo(Q_padded.dtype).min)
                
                # Softmax with float32 precision
                attn_weights = nn.functional.softmax(attn_scores, dim=-1, dtype=torch.float32).to(Q_padded.dtype)
                attn_weights = self.attn_dropout(attn_weights)
                
                # Apply attention
                attn_output = torch.matmul(attn_weights, V_batched)
                attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, max_ts_len, self.hidden_size)
                
                # Unpad
                attn_output = self._unpad_from_batch(attn_output, num_ts_tokens_per_sample)
                
                # Output projection and residual
                attn_output = self.out_proj(attn_output)
                attn_output = self.resid_dropout(attn_output)
            if self.use_ts_stat:
                assert ts_stat_embeds is not None and num_stat_tokens_per_sample is not None
                ts_stat_attn_output = self.ts_as_q_stat_as_kv_attention(q=ts_embeds, kv=ts_stat_embeds, 
                                                    q_num_tokens_per_sample=num_ts_tokens_per_sample, 
                                                    kv_num_tokens_per_sample=num_stat_tokens_per_sample)
                attn_output = self.stat_img_adaptive_fusion(attn_output, ts_stat_attn_output)
            assert not self.adadd_flag
            if self.adadd_flag:
                fused_ts_embeds = self.ts_adaptive_fusion(ts_embeds, attn_output)
            else:
                if self.fuse_homo:
                    fused_ts_embeds = self.fuse_homo_ts_layer(ts_embeds, ts_embeds_homo) + attn_output
                else:
                    fused_ts_embeds = ts_embeds + attn_output
        
        return fused_ts_embeds, fused_img_embeds, loss_dict
    
    def _create_ts_mask(self, num_tokens_per_sample, max_len, device):
        """Create mask for padded TS positions"""
        batch_size = num_tokens_per_sample.shape[0]
        mask = torch.zeros(batch_size, max_len, device=device)
        
        for i in range(batch_size):
            num_tokens = num_tokens_per_sample[i]
            mask[i, :num_tokens] = 1
        
        return mask.bool()
    
    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):
        """Pad flattened tokens to batch format"""
        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, self.hidden_size, device=tensor.device, dtype=tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor
    
    def _unpad_from_batch(self, padded_tensor, num_tokens_per_sample):
        """Convert batch format back to flattened tokens"""
        batch_size, max_len, hidden_size = padded_tensor.shape
        total_tokens = num_tokens_per_sample.sum().item()
        unpadded_tensor = torch.zeros(total_tokens, hidden_size, device=padded_tensor.device, dtype=padded_tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            unpadded_tensor[start_idx:end_idx] = padded_tensor[i, :num_tokens]
            start_idx = end_idx
        
        return unpadded_tensor


class BaseAlignFormerBlock(nn.Module):
    """Single transformer encoder layer"""
    
    def __init__(self, hidden_size, num_heads, dropout=0.0, del_ffn=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        self.del_ffn = del_ffn
        
        # Pre-LayerNorm
        self.norm1 = Qwen2RMSNorm(hidden_size)
        self.norm2 = Qwen2RMSNorm(hidden_size)
        
        # Self-attention
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        # Feed-forward network
        if not self.del_ffn:
            self.fc1 = nn.Linear(hidden_size, hidden_size * 4)
            self.fc2 = nn.Linear(hidden_size * 4, hidden_size)
        self.activation = nn.GELU()
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)
        
    def forward(self, hidden_states, attention_mask=None):
        """
        Args:
            hidden_states: (batch_size, seq_len, hidden_size)
            attention_mask: (batch_size, seq_len, seq_len) or None
        """
        # Self-attention with residual connection
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        
        batch_size, seq_len = hidden_states.shape[:2]
        
        # Project to Q, K, V
        Q = self.q_proj(hidden_states)
        K = self.k_proj(hidden_states)
        V = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        # Apply attention mask
        if attention_mask is not None:
            attn_scores = attn_scores.masked_fill(
                attention_mask.unsqueeze(1) == 0, torch.finfo(Q.dtype).min
            )
        
        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(Q.dtype)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        attn_output = self.out_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        
        # First residual connection
        hidden_states = residual + attn_output
        
        # Feed-forward network with residual connection
        if not self.del_ffn:
            residual = hidden_states
            hidden_states = self.norm2(hidden_states)
            
            hidden_states = self.fc1(hidden_states)
            hidden_states = self.activation(hidden_states)
            hidden_states = self.ffn_dropout(hidden_states)
            hidden_states = self.fc2(hidden_states)
            hidden_states = self.resid_dropout(hidden_states)
            
            # Second residual connection
            hidden_states = residual + hidden_states
        
        return hidden_states

class BaseAlignFormer(nn.Module):
    """Base Q-Former like module with prepended queries and transformer encoder layers"""
    
    def __init__(self, hidden_size, num_heads, num_layers=2, num_queries=32, 
                 use_query_param=True, q_batch=True, kv_batch=True, dropout=0.0, del_ffn=False, use_detach=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_queries = num_queries
        self.use_query_param = use_query_param 
        self.q_batch = q_batch
        self.kv_batch = kv_batch
        self.head_dim = hidden_size // num_heads
        self.del_ffn = del_ffn
        self.use_detach = use_detach
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Learnable query parameters if needed
        if self.use_query_param:
            self.query_params = nn.Parameter(torch.randn(num_queries, hidden_size))
        
        # Transformer encoder layers
        self.layers = nn.ModuleList([
            BaseAlignFormerBlock(hidden_size, num_heads, dropout, self.del_ffn)
            for _ in range(num_layers)
        ])
        
    def forward(self, q=None, q_last=None, kv=None, kv_num_tokens_per_sample=None, attention_mask=None, q_expand_size=None):
        
        if kv is not None and self.kv_batch:
            batch_size = kv.shape[0]
        elif kv_num_tokens_per_sample is not None:
            batch_size = kv_num_tokens_per_sample.shape[0]
        else:
            raise ValueError("Cannot determine batch size")

        if self.use_query_param:
            queries = self.query_params.unsqueeze(0).expand(batch_size, -1, -1)  # (bs, num_queries, hidden_size)
            if q is not None:
                queries_fuse = q  # Already in batch format
                assert q_expand_size is not None
                queries_fuse = torch.repeat_interleave(queries_fuse, q_expand_size, dim=0)
                assert queries_fuse.shape[0] == batch_size 
                queries = queries + queries_fuse
            if q_last is not None:
                assert queries.shape == q_last.shape
                queries = queries + q_last
        else:
            if q is None:
                raise ValueError("Query must be provided when use_query_param=False")
            queries = q  # Already in batch format
            if queries.shape[0] != batch_size:
                assert q_expand_size is not None
                queries = torch.repeat_interleave(queries, q_expand_size, dim=0)
            assert queries.shape[0] == batch_size 
            
        assert kv is not None
        if self.use_detach:
            kv = kv.detach()
        if self.kv_batch:
            kv_tokens = kv  # Already in batch format
            assert attention_mask is not None
            kv_len = attention_mask.shape[1]
            total_len = self.num_queries + kv_len
            combined_1d_mask = torch.zeros(batch_size, total_len, 
                                        device=attention_mask.device, dtype=attention_mask.dtype)
            combined_1d_mask[:, :self.num_queries] = 1
            combined_1d_mask[:, self.num_queries:] = attention_mask
            combined_mask = combined_1d_mask.unsqueeze(1) * combined_1d_mask.unsqueeze(2)
        else:
            # Convert to batch format
            if kv_num_tokens_per_sample is None:
                raise ValueError("kv_num_tokens_per_sample required when kv_batch=False")
            max_kv_len = kv_num_tokens_per_sample.max().item()
            kv_tokens = self._pad_to_batch(kv, kv_num_tokens_per_sample, max_kv_len)
            combined_mask = self._create_combined_mask(
                self.num_queries, kv_num_tokens_per_sample, kv_tokens.shape[1], queries.device
            )
        
        # Concatenate queries with kv tokens
        combined_tokens = torch.cat([queries, kv_tokens], dim=1)  # (bs, num_queries + kv_len, hidden_size)
        
        # Apply transformer layers
        hidden_states = combined_tokens
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=combined_mask)
        
        # Extract query part (first num_queries tokens)
        output = hidden_states[:, :self.num_queries]  # (bs, num_queries, hidden_size)
        
        return output
    
    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):
        """Pad flattened tokens to batch format"""
        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, self.hidden_size, device=tensor.device, dtype=tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor
    
    def _create_combined_mask(self, num_queries, kv_num_tokens_per_sample, max_kv_len, device):
        """Create attention mask for combined queries + kv tokens"""
        batch_size = kv_num_tokens_per_sample.shape[0]
        total_len = num_queries + max_kv_len
        
        # Create mask: queries can attend to everything, kv tokens only to valid positions
        mask = torch.ones(batch_size, total_len, total_len, device=device)
        
        for i in range(batch_size):
            kv_len = kv_num_tokens_per_sample[i]
            # Mask out padding positions in kv
            mask[i, :, num_queries + kv_len:] = 0
            mask[i, num_queries + kv_len:, :] = 0
        
        return mask.bool()

class TextEncoder(nn.Module):
    """Text encoder that applies self-attention layers without prepended queries"""
    
    def __init__(self, hidden_size, num_heads, num_layers=2, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.head_dim = hidden_size // num_heads
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Transformer encoder layers
        self.layers = nn.ModuleList([
            BaseAlignFormerBlock(hidden_size, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
    def forward(self, inputs, num_tokens_per_sample=None, attention_mask=None):
        """
        Args:
            inputs: Input tensor, either:
                   - Flattened format: (total_tokens, hidden_size) when num_tokens_per_sample is provided
                   - Batch format: (batch_size, seq_len, hidden_size) when attention_mask is provided
            num_tokens_per_sample: tensor of shape (batch_size,) indicating number of tokens per sample
                                 Required when inputs is in flattened format
            attention_mask: tensor of shape (batch_size, seq_len) indicating valid positions
                          Required when inputs is in batch format
        Returns:
            encoded features with same shape as inputs
        """
        
        # Determine input format and convert to batch format if needed
        if num_tokens_per_sample is not None:
            # Input is in flattened format, convert to batch format
            batch_size = num_tokens_per_sample.shape[0]
            max_len = num_tokens_per_sample.max().item()
            
            # Pad to batch format
            batched_inputs = self._pad_to_batch(inputs, num_tokens_per_sample, max_len)
            
            # Create attention mask
            batch_attention_mask = self._create_attention_mask(num_tokens_per_sample, max_len, inputs.device)
            
            input_was_flattened = True
        else:
            raise ValueError
        
        # Apply transformer layers
        hidden_states = batched_inputs
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=batch_attention_mask)
        
        # Convert back to original format if needed
        if input_was_flattened:
            # Convert back to flattened format
            output = self._unpad_from_batch(hidden_states, num_tokens_per_sample)
        else:
            # Keep in batch format
            output = hidden_states
            
        return output
    
    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):
        """Pad flattened tokens to batch format"""
        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, self.hidden_size, 
                                  device=tensor.device, dtype=tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor
    
    def _unpad_from_batch(self, padded_tensor, num_tokens_per_sample):
        """Convert batch format back to flattened tokens"""
        batch_size, max_len, hidden_size = padded_tensor.shape
        total_tokens = num_tokens_per_sample.sum().item()
        unpadded_tensor = torch.zeros(total_tokens, hidden_size, 
                                    device=padded_tensor.device, dtype=padded_tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            unpadded_tensor[start_idx:end_idx] = padded_tensor[i, :num_tokens]
            start_idx = end_idx
        
        return unpadded_tensor
    
    def _create_attention_mask(self, num_tokens_per_sample, max_len, device):
        """Create 2D attention mask from token counts"""
        batch_size = num_tokens_per_sample.shape[0]
        attention_mask = torch.zeros(batch_size, max_len, max_len, device=device)
        
        for i in range(batch_size):
            seq_len = num_tokens_per_sample[i]
            # Allow attention within valid sequence length
            attention_mask[i, :seq_len, :seq_len] = 1
        
        return attention_mask.bool()
    
    def _convert_1d_to_2d_mask(self, attention_mask_1d):
        """Convert 1D attention mask to 2D format for self-attention"""
        batch_size, seq_len = attention_mask_1d.shape
        
        # Create 2D mask where positions can attend to each other if both are valid
        attention_mask_2d = attention_mask_1d.unsqueeze(1) * attention_mask_1d.unsqueeze(2)
        
        return attention_mask_2d.bool()

class PrototypeEncoder(nn.Module):
    """Text prototype encoder with learnable prototype tokens"""
    
    def __init__(self, hidden_size=4096, num_prototypes=16, num_heads=8, dropout=0.0, use_rand_proto=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_prototypes = num_prototypes
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Learnable prototype tokens
        self.prototype_tokens = nn.Parameter(torch.randn(num_prototypes, hidden_size))
        self.use_rand_proto = use_rand_proto
        
        if not self.use_rand_proto:
            self.probe_token = nn.Parameter(torch.randn(1, hidden_size))  # learnable probe for attention pooling
            # Text encoding layers (attention pooling for CLS token generation)
            self.text_norm = Qwen2RMSNorm(hidden_size)
            self.pool_q_proj = nn.Linear(hidden_size, hidden_size)
            self.pool_k_proj = nn.Linear(hidden_size, hidden_size)
            self.pool_v_proj = nn.Linear(hidden_size, hidden_size)
            self.pool_out_proj = nn.Linear(hidden_size, hidden_size)
            self.pool_attn_dropout = nn.Dropout(dropout)
            
            # Cross attention for prototype aggregation
            self.proto_norm = Qwen2RMSNorm(hidden_size)
            self.cls_norm = Qwen2RMSNorm(hidden_size)
            
            self.q_proj = nn.Linear(hidden_size, hidden_size)  # cls as query
            self.k_proj = nn.Linear(hidden_size, hidden_size)  # prototype as key
            self.v_proj = nn.Linear(hidden_size, hidden_size)  # prototype as value
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
    def forward(self, text_tokens, num_tokens_per_sample, compute_loss=True, num_topk=4, distance_type='euclidean'):
        """
        Args:
            text_tokens: flattened text tokens of shape (total_tokens, hidden_size)
            num_tokens_per_sample: tensor of shape (batch_size,) indicating number of tokens per sample
        Returns:
            prototype_features: aggregated prototype features of shape (batch_size, hidden_size)
        """
        batch_size = num_tokens_per_sample.shape[0]
        max_len = num_tokens_per_sample.max().item()
        
        if self.use_rand_proto:
            prototypes = self.prototype_tokens.unsqueeze(0).expand(batch_size, -1, -1)  # (B, N, D)
            prototype_features = prototypes.mean(1) # (B, D)
            prototype_features = self.out_proj(prototype_features)  # (B, D)
            prototype_features = self.resid_dropout(prototype_features)
            raise ValueError
        else:
            # Pad text tokens to batch format
            text_padded = self._pad_to_batch(text_tokens, num_tokens_per_sample, max_len)  # (B, L, D)
            
            # Create attention mask for valid tokens
            attention_mask = torch.zeros(batch_size, max_len, device=text_tokens.device)
            for i in range(batch_size):
                attention_mask[i, :num_tokens_per_sample[i]] = 1
            
            # Text encoding: generate CLS token via attention pooling
            text_normed = self.text_norm(text_padded)  # (B, L, D)
            
            # Attention pooling with learnable probe
            probe = self.probe_token.unsqueeze(0).expand(batch_size, -1, -1)  # (B, 1, D)
            
            # Project to Q, K, V for pooling
            pool_Q = self.pool_q_proj(probe)  # (B, 1, D) - probe as query
            pool_K = self.pool_k_proj(text_normed)  # (B, L, D) - text as key
            pool_V = self.pool_v_proj(text_normed)  # (B, L, D) - text as value
            
            # Reshape for multi-head attention
            pool_Q = pool_Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, head_dim)
            pool_K = pool_K.view(batch_size, max_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, head_dim)
            pool_V = pool_V.view(batch_size, max_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, head_dim)
            
            # Compute attention scores for pooling
            pool_scores = torch.matmul(pool_Q, pool_K.transpose(-2, -1)) * self.scale  # (B, H, 1, L)
            
            # Apply attention mask
            pool_scores = pool_scores.masked_fill(
                attention_mask.unsqueeze(1).unsqueeze(1) == 0, torch.finfo(pool_Q.dtype).min
            )
            
            # Apply softmax
            pool_weights = nn.functional.softmax(pool_scores, dim=-1, dtype=torch.float32).to(pool_Q.dtype)
            pool_weights = self.pool_attn_dropout(pool_weights)
            
            # Apply attention to values
            cls_output = torch.matmul(pool_weights, pool_V)  # (B, H, 1, head_dim)
            
            # Reshape back
            cls_tokens = cls_output.transpose(1, 2).contiguous().view(batch_size, 1, self.hidden_size)
            cls_tokens = self.pool_out_proj(cls_tokens).squeeze(1)  # (B, D)
            
            # Cross attention: cls tokens as query, prototype tokens as key/value
            prototypes = self.prototype_tokens.unsqueeze(0).expand(batch_size, -1, -1)  # (B, N, D)
            
            # Apply normalization
            cls_normed = self.cls_norm(cls_tokens.unsqueeze(1))  # (B, 1, D)
            proto_normed = self.proto_norm(prototypes)  # (B, N, D)
            
            # Project to Q, K, V
            Q = self.q_proj(cls_normed)    # (B, 1, D) - cls as query
            K = self.k_proj(proto_normed)  # (B, N, D) - prototypes as key
            V = self.v_proj(proto_normed)  # (B, N, D) - prototypes as value
            
            # Reshape for multi-head attention
            Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, head_dim)
            K = K.view(batch_size, self.num_prototypes, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, head_dim)
            V = V.view(batch_size, self.num_prototypes, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, head_dim)
            
            # Compute attention scores
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, H, 1, N)
            
            # Apply softmax
            attn_weights = nn.functional.softmax(attn_scores, dim=-1, dtype=torch.float32).to(Q.dtype)
            attn_weights = self.attn_dropout(attn_weights)
            
            # Apply attention to values
            attn_output = torch.matmul(attn_weights, V)  # (B, H, 1, head_dim)
            
            # Reshape back
            attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, 1, self.hidden_size)
            attn_output = self.out_proj(attn_output).squeeze(1)  # (B, D)
            attn_output = self.resid_dropout(attn_output)
            
            # # Add residual connection with cls tokens
            # prototype_features = cls_tokens + attn_output  # (B, D)
            prototype_features = attn_output
        
        loss_dict = {}
        if self.training and compute_loss:

            k_proto = max(min(num_topk, self.num_prototypes // 2), 1)
            k_cls = max(min(num_topk, batch_size // 2), 1)
            assert k_proto > 0 and k_cls > 0
            
            proto_tokens = self.prototype_tokens  # (N, D)
            diversity_loss = self._compute_diversity_loss(proto_tokens, distance_type)
            loss_dict['diversity_loss'] = diversity_loss
            
            if not self.use_rand_proto:
                cls_to_proto_loss, proto_to_cls_loss = self._compute_topk_alignment_loss(
                    cls_tokens, proto_tokens, k_proto, k_cls, distance_type, 
                    use_soft_topk=True, temperature=0.1
                )
                loss_dict['cls_to_proto_loss'] = cls_to_proto_loss
                loss_dict['proto_to_cls_loss'] = proto_to_cls_loss
        
        return prototype_features, loss_dict

    def _compute_diversity_loss(self, tokens, distance_type='euclidean'):
        """
        Compute diversity loss to encourage prototypes to be different from each other
        Args:
            tokens: tensor of shape (N, D) where N is number of tokens
            distance_type: 'cosine' or 'euclidean'
        Returns:
            diversity_loss: scalar loss (higher similarity = higher loss, encouraging diversity)
        """
        N, D = tokens.shape
        
        if distance_type == 'cosine':
            # Normalize tokens for cosine similarity
            tokens_norm = F.normalize(tokens, p=2, dim=1)  # (N, D)
            # Compute pairwise cosine similarities
            similarity_matrix = torch.mm(tokens_norm, tokens_norm.t())  # (N, N)
            # Remove diagonal (self-similarities)
            mask = torch.eye(N, device=tokens.device).bool()
            similarities = similarity_matrix.masked_select(~mask)  # (N*(N-1),)
            # Diversity loss: minimize similarity (maximize diversity)
            diversity_loss = similarities.mean()
            
        elif distance_type == 'euclidean':
            # Compute pairwise squared euclidean distances
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a·b
            tokens_sq_norm = (tokens ** 2).sum(dim=1, keepdim=True)  # (N, 1)
            distances_sq = tokens_sq_norm + tokens_sq_norm.t() - 2 * torch.mm(tokens, tokens.t())  # (N, N)
            distances_sq /= 1000
            # Remove diagonal
            mask = torch.eye(N, device=tokens.device).bool()
            distances_sq = distances_sq.masked_select(~mask)  # (N*(N-1),)
            # Diversity loss: maximize distance (minimize negative distance)
            diversity_loss = -distances_sq.mean()  # Negative because we want to maximize distance
            
        else:
            raise ValueError(f"Unsupported distance_type: {distance_type}")
        
        return max(0., 10. + diversity_loss)

    def _compute_topk_alignment_loss(self, cls_tokens, proto_tokens, k_proto, k_cls, distance_type='euclidean', 
                                    use_soft_topk=True, temperature=0.1):
        """
        Compute topk alignment losses between cls tokens and prototype tokens
        Args:
            cls_tokens: tensor of shape (B, D)
            proto_tokens: tensor of shape (N, D)  
            k_proto: number of top prototypes to align with each cls
            k_cls: number of top cls tokens to align with each prototype
            distance_type: 'cosine' or 'euclidean'
            use_soft_topk: if True, use soft attention weights instead of hard topk
            temperature: temperature for soft topk (lower = more focused on top elements)
        Returns:
            cls_to_proto_loss: loss for cls->prototype alignment
            proto_to_cls_loss: loss for prototype->cls alignment
        """
        B, D = cls_tokens.shape
        N = proto_tokens.shape[0]
        
        if distance_type == 'cosine':
            # Normalize for cosine similarity
            cls_norm = F.normalize(cls_tokens, p=2, dim=1)  # (B, D)
            proto_norm = F.normalize(proto_tokens, p=2, dim=1)  # (N, D)
            # Compute similarity matrix
            similarity_matrix = torch.mm(cls_norm, proto_norm.t())  # (B, N)
            
            if use_soft_topk:
                # Soft topk: use temperature-scaled softmax to focus on top similarities
                # CLS to Prototype alignment
                weights = F.softmax(similarity_matrix / temperature, dim=1, dtype=torch.float32).to(cls_tokens.dtype)  # (B, N)
                # Weighted average of similarities (all positions get gradients)
                cls_to_proto_loss = -(weights * similarity_matrix).sum(dim=1).mean()
                
                # Prototype to CLS alignment
                similarity_matrix_T = similarity_matrix.t()  # (N, B)
                weights_T = F.softmax(similarity_matrix_T / temperature, dim=1, dtype=torch.float32).to(cls_tokens.dtype)  # (N, B)
                proto_to_cls_loss = -(weights_T * similarity_matrix_T).sum(dim=1).mean()
            else:
                # Hard topk: only selected positions get gradients
                # CLS to Prototype alignment
                topk_similarities, topk_indices = torch.topk(similarity_matrix, k_proto, dim=1)  # (B, k_proto)
                cls_to_proto_loss = -topk_similarities.mean()  # Negative because we want to maximize similarity
                
                # Prototype to CLS alignment  
                similarity_matrix_T = similarity_matrix.t()  # (N, B)
                topk_similarities_T, topk_indices_T = torch.topk(similarity_matrix_T, k_cls, dim=1)  # (N, k_cls)
                proto_to_cls_loss = -topk_similarities_T.mean()  # Negative because we want to maximize similarity
            
        elif distance_type == 'euclidean':
            # Compute squared euclidean distance matrix
            cls_sq_norm = (cls_tokens ** 2).sum(dim=1, keepdim=True)  # (B, 1)
            proto_sq_norm = (proto_tokens ** 2).sum(dim=1, keepdim=True)  # (N, 1)
            distance_matrix = cls_sq_norm + proto_sq_norm.t() - 2 * torch.mm(cls_tokens, proto_tokens.t())  # (B, N)
            distance_matrix /= 1000
            
            if use_soft_topk:
                # Soft topk: use temperature-scaled softmax on negative distances (to focus on small distances)
                weights = F.softmax(-distance_matrix / temperature, dim=1, dtype=torch.float32).to(cls_tokens.dtype)  # (B, N)
                # Weighted average of distances (all positions get gradients)
                cls_to_proto_loss = (weights * distance_matrix).sum(dim=1).mean()
                
                # Prototype to CLS alignment
                distance_matrix_T = distance_matrix.t()  # (N, B)
                weights_T = F.softmax(-distance_matrix_T / temperature, dim=1, dtype=torch.float32).to(cls_tokens.dtype)  # (N, B)
                proto_to_cls_loss = (weights_T * distance_matrix_T).sum(dim=1).mean()
            else:
                # Hard topk: only selected positions get gradients
                # CLS to Prototype alignment
                topk_distances, topk_indices = torch.topk(distance_matrix, k_proto, dim=1, largest=False)  # (B, k_proto)
                cls_to_proto_loss = topk_distances.mean()  # Minimize distance
                
                # Prototype to CLS alignment
                distance_matrix_T = distance_matrix.t()  # (N, B)
                topk_distances_T, topk_indices_T = torch.topk(distance_matrix_T, k_cls, dim=1, largest=False)  # (N, k_cls)
                proto_to_cls_loss = topk_distances_T.mean()  # Minimize distance
            
        else:
            raise ValueError(f"Unsupported distance_type: {distance_type}")
        
        return cls_to_proto_loss, proto_to_cls_loss
        
    def _pad_to_batch(self, tensor, num_tokens_per_sample, max_len):
        """Pad flattened tokens to batch format"""
        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, self.hidden_size, device=tensor.device, dtype=tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor


class SingleLayerSelfAttention(nn.Module):
    """Single layer self-attention for encoding representations"""
    
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0, use_lin: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        self.use_lin = use_lin
        if use_lin:
            self.fc1 = nn.Linear(hidden_size, hidden_size)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden_size, hidden_size)
        else:
            # Projections
            self.q_proj = nn.Linear(hidden_size, hidden_size)
            self.k_proj = nn.Linear(hidden_size, hidden_size)
            self.v_proj = nn.Linear(hidden_size, hidden_size)
            self.out_proj = nn.Linear(hidden_size, hidden_size)
            
            # Dropout
            self.attn_dropout = nn.Dropout(dropout)
            self.resid_dropout = nn.Dropout(dropout)
            
            self.scale = self.head_dim ** -0.5
        
    def forward(self, x: torch.Tensor, num_tokens_per_sample: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (total_tokens, hidden_size)
            num_tokens_per_sample: (batch_size,)
        Returns:
            encoded: (total_tokens, hidden_size)
        """
        
        if self.use_lin:
            return self.fc2(self.act(self.fc1(x)))
        
        batch_size = num_tokens_per_sample.shape[0]
        max_len = num_tokens_per_sample.max().item()
        device = x.device
        dtype = x.dtype
        
        # Pad to batch format
        x_padded = self._pad_to_batch(x, num_tokens_per_sample, max_len)  # (bs, max_len, hidden_size)
        
        # Project queries, keys, values
        Q = self.q_proj(x_padded)
        K = self.k_proj(x_padded)
        V = self.v_proj(x_padded)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, max_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_len, head_dim)
        K = K.view(batch_size, max_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_len, head_dim)
        V = V.view(batch_size, max_len, self.num_heads, self.head_dim).transpose(1, 2)  # (bs, num_heads, max_len, head_dim)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (bs, num_heads, max_len, max_len)
        
        # Create attention mask
        attention_mask = self._create_attention_mask(num_tokens_per_sample, max_len, device)
        attn_scores = attn_scores.masked_fill(attention_mask.unsqueeze(1) == 0, 
                                            torch.finfo(dtype).min)
        
        # Apply softmax with float32 for stability
        attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(dtype)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)  # (bs, num_heads, max_len, head_dim)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, max_len, self.hidden_size)
        
        # Output projection
        output = self.out_proj(attn_output)
        output = self.resid_dropout(output)
        
        # Unpad back to flattened format
        output_flat = self._unpad_from_batch(output, num_tokens_per_sample)
        
        return output_flat
    
    def _create_attention_mask(self, num_tokens_per_sample: torch.Tensor, max_len: int, device: torch.device) -> torch.Tensor:
        """Create attention mask for padded positions"""
        batch_size = num_tokens_per_sample.shape[0]
        attention_mask = torch.zeros(batch_size, max_len, device=device, dtype=torch.bool)
        
        for i in range(batch_size):
            num_tokens = num_tokens_per_sample[i]
            attention_mask[i, :num_tokens] = True
        
        # Expand to (bs, max_len, max_len) for cross-token attention
        mask_expanded = attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)
        return mask_expanded
    
    def _pad_to_batch(self, tensor: torch.Tensor, num_tokens_per_sample: torch.Tensor, max_len: int) -> torch.Tensor:
        """Pad flattened tokens to batch format"""
        batch_size = num_tokens_per_sample.shape[0]
        padded_tensor = torch.zeros(batch_size, max_len, self.hidden_size, 
                                  device=tensor.device, dtype=tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            padded_tensor[i, :num_tokens] = tensor[start_idx:end_idx]
            start_idx = end_idx
        
        return padded_tensor
    
    def _unpad_from_batch(self, padded_tensor: torch.Tensor, num_tokens_per_sample: torch.Tensor) -> torch.Tensor:
        """Unpad batch format back to flattened tokens"""
        batch_size = num_tokens_per_sample.shape[0]
        total_tokens = num_tokens_per_sample.sum().item()
        unpadded_tensor = torch.zeros(total_tokens, self.hidden_size,
                                    device=padded_tensor.device, dtype=padded_tensor.dtype)
        
        start_idx = 0
        for i, num_tokens in enumerate(num_tokens_per_sample):
            end_idx = start_idx + num_tokens
            unpadded_tensor[start_idx:end_idx] = padded_tensor[i, :num_tokens]
            start_idx = end_idx
        
        return unpadded_tensor

class ModalityDisentangle(nn.Module):
    """Disentangle modality representations into common and specific parts"""
    
    def __init__(self, hidden_size, dis_param, num_modal=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.dis_param = dis_param
        self.num_modal = num_modal
        
        # Get parameters with defaults
        self.num_heads = dis_param.get('num_heads', 8)
        self.dropout = dis_param.get('dropout', 0.0)
        self.mode = dis_param["mode"]
        self.loss_ws = dis_param["loss"]
        use_lin = dis_param["use_lin"]
        
        self.head_dim = hidden_size // self.num_heads
        assert self.head_dim * self.num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Shared components for all modalities
        self.shared_encoder = SingleLayerSelfAttention(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            dropout=self.dropout,
            use_lin=use_lin
        )
        
        assert self.mode in ["add", "dual", "decoder"]
        if self.mode != "add":
            # Modal-specific components will be created on-demand
            self.specific_encoders = nn.ModuleList([
                SingleLayerSelfAttention(
                    hidden_size=self.hidden_size,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                    use_lin=use_lin
                ) for i in range(num_modal)
            ])
            if self.mode == "decoder":
                self.specific_decoders = nn.ModuleList([
                    SingleLayerSelfAttention(
                        hidden_size=self.hidden_size,
                        num_heads=self.num_heads,
                        dropout=self.dropout,
                        use_lin=use_lin
                    ) for i in range(num_modal)
                ])
    
    def forward(self, modal_inputs, modal_thw):

        num_modals = len(modal_inputs)
        assert num_modals == self.num_modal
        batch_size = modal_thw[0].shape[0]
        
        # Encode common and specific representations for each modality
        common_embeds = []
        specific_embeds = []
        
        assert num_modals == 2
        assert self.dis_param["cl"]["use_cl"] and self.dis_param["cl"]["ts_detach"]
        modal_inputs.append(modal_inputs[0].detach())
        modal_thw.append(modal_thw[0])
        modal_inputs.append(modal_inputs[1].detach())
        modal_thw.append(modal_thw[1])
        if self.dis_param["fuse"]["use_fuse"]:
            if self.dis_param["fuse"]["q"] == "ori" and not self.dis_param["fuse"]["fuse_details"]:
                modal_inputs[0] = None
                modal_thw[0] = None
            if self.dis_param["fuse"]["kv"] == "ori":
                modal_inputs[1] = None
                modal_thw[1] = None
        # if self.dis_param["cl"]["use_cl"]:
        #     modal_inputs.append(modal_inputs[0].detach())
        #     modal_thw.append(modal_thw[0])
        #     modal_inputs.append(modal_inputs[1].detach())
        #     modal_thw.append(modal_thw[1])
        # else:
        #     modal_inputs.append(None)
        #     modal_thw.append(None)
        #     modal_inputs.append(None)
        #     modal_thw.append(None)
        #     if self.dis_param["fuse"]["use_fuse"]:
        #         if self.dis_param["fuse"]["q"] == "ori" and not self.dis_param["fuse"]["fuse_details"]:
        #             modal_inputs[0] = None
        #             modal_thw[0] = None
        #         if self.dis_param["fuse"]["kv"] == "ori":
        #             modal_inputs[1] = None
        #             modal_thw[1] = None
        
        for i, (modal_input, modal_tokens) in enumerate(zip(modal_inputs, modal_thw)):
            if modal_input is None:
                common_embeds.append(None)
                specific_embeds.append(None)
                continue
            
            # Encode common representation
            common_embed = self.shared_encoder(modal_input, modal_tokens)
            common_embeds.append(common_embed)
            
            if self.mode != "add":
                # Encode specific representation
                specific_embed = self.specific_encoders[i % self.num_modal](modal_input, modal_tokens)
                specific_embeds.append(specific_embed)
            else:
                specific_embed = modal_input - common_embed
                specific_embeds.append(specific_embed)
        
        # Compute losses
        if self.training:
            loss_dict = self._compute_losses(
                modal_inputs[2:], modal_thw[2:], common_embeds[2:], specific_embeds[2:], batch_size
            )
        else:
            loss_dict = {}
        
        # Prepare output: each modality returns (common, specific)
        disentangled_embeds = []
        for common, specific in zip(common_embeds, specific_embeds):
            disentangled_embeds.append((common, specific))
        
        return disentangled_embeds, loss_dict
    
    def _compute_losses(self, 
                       modal_inputs: List[torch.Tensor],
                       modal_thw: List[torch.Tensor], 
                       common_embeds: List[torch.Tensor],
                       specific_embeds: List[torch.Tensor],
                       batch_size: int) -> Dict[str, torch.Tensor]:
        """Compute all disentanglement losses"""
        loss_dict = {}
        
        if self.mode == "decoder":
            # Reconstruction loss
            recon_loss = self._compute_reconstruction_loss(
                modal_inputs, modal_thw, common_embeds, specific_embeds
            )
            loss_dict['recon_loss'] = [recon_loss, self.loss_ws["recon"]]
        
        # Orthogonality loss
        if self.loss_ws["ortho"] > 0:
            ortho_loss = self._compute_orthogonality_loss(common_embeds, specific_embeds)
            loss_dict['ortho_loss'] = [ortho_loss, self.loss_ws["ortho"]]
        
        return loss_dict
    
    def _compute_reconstruction_loss(self,
                                   modal_inputs: List[torch.Tensor],
                                   modal_thw: List[torch.Tensor],
                                   common_embeds: List[torch.Tensor],
                                   specific_embeds: List[torch.Tensor]) -> torch.Tensor:
        """Compute reconstruction loss for each modality"""
        recon_loss = 0.0
        num_modals = len(modal_inputs)
        assert num_modals == 2
        
        for i, (modal_input, modal_tokens, common, specific) in enumerate(
            zip(modal_inputs, modal_thw, common_embeds, specific_embeds)):
            assert common is not None and modal_input is not None
            
            decoder = self.specific_decoders[i % self.num_modal]
            combined = common + specific
            reconstructed = decoder(combined, modal_tokens)
            
            # Compute MSE loss
            mse_loss = F.mse_loss(reconstructed, modal_input, reduction='mean')
            recon_loss += mse_loss
        
        return recon_loss / num_modals
    
    def _compute_orthogonality_loss(self,
                                  common_embeds: List[torch.Tensor],
                                  specific_embeds: List[torch.Tensor]) -> torch.Tensor:
        """Compute orthogonality loss between common and specific representations"""
        ortho_loss = 0.0
        num_modals = len(common_embeds)
        assert num_modals == 2
        
        for common, specific in zip(common_embeds, specific_embeds):
            assert common is not None
            
            common_flat = common.view(-1, self.hidden_size)
            specific_flat = specific.view(-1, self.hidden_size)
            
            # 方法1: 使用余弦相似度 (推荐)
            cos_sim = F.cosine_similarity(common_flat, specific_flat, dim=-1)
            # 我们希望余弦相似度接近0 (正交)，所以惩罚相似度的绝对值
            ortho_loss += torch.abs(cos_sim).mean()
            
        return ortho_loss / num_modals

def has_nan_inf(x):
    
    return torch.isnan(x).any() or torch.isinf(x).any()

class VectorQuantizer(nn.Module):
    """Vector Quantization layer"""
    
    def __init__(self, hidden_size, num_embeddings, commitment_cost=0.25, use_lin=False):
        super().__init__()
        self.num_embeddings = num_embeddings
        embedding_dim = hidden_size
        self.hidden_size = hidden_size
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.num_heads = 8
        self.dropout = 0.
        
        self.encoder = SingleLayerSelfAttention(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            dropout=self.dropout,
            use_lin=use_lin
        )
        self.decoder = SingleLayerSelfAttention(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            dropout=self.dropout,
            use_lin=use_lin
        )
        
        # Initialize codebook embeddings
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        
    def forward(self, x, modal_thw):
        
        x_ori = x
        flat_inputs = self.encoder(x, modal_thw)  # (N, D)
        distances = (
            torch.sum(flat_inputs**2, dim=-1, keepdim=True) +
            torch.sum(self.embedding.weight**2, dim=-1) -
            2 * torch.matmul(flat_inputs, self.embedding.weight.t())
        )  # (N, num_embeddings)
        encoding_indices = torch.argmin(distances, dim=-1)  # (N,)
        
        # Quantize inputs
        quantized = self.embedding(encoding_indices)  # (N, embedding_dim)
        
        # Calculate loss
        vq_loss = None
        if self.training:
            commitment_loss = F.mse_loss(flat_inputs, quantized.detach())
            codebook_loss = F.mse_loss(quantized, flat_inputs.detach())
            vq_loss = codebook_loss + self.commitment_cost * commitment_loss
        
        # Straight-through estimator
        quantized = flat_inputs + (quantized - flat_inputs).detach()
        
        recon_loss = None
        if self.training:
            y = self.decoder(quantized, modal_thw)  # (N, D)
            recon_loss = F.mse_loss(y, x_ori)
        
        return quantized, encoding_indices, vq_loss, recon_loss

class EMAVectorQuantizer(nn.Module):
    
    def __init__(self, hidden_size, num_embeddings, commitment_cost=0.25, decay=0.99, eps=1e-4, use_lin=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.eps = eps
        
        # Codebook - 使用buffer注册，不参与某些优化器更新
        self.embedding = nn.Embedding(num_embeddings, hidden_size)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        self.embedding.weight.requires_grad = False
        self.register_buffer("cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("embed_avg", None)
        
        # 编码器解码器保持不变
        self.encoder = SingleLayerSelfAttention(
            hidden_size=self.hidden_size,
            num_heads=8,
            dropout=0.,
            use_lin=use_lin
        )
        self.decoder = SingleLayerSelfAttention(
            hidden_size=self.hidden_size,
            num_heads=8,
            dropout=0.,
            use_lin=use_lin
        )
    
    def forward(self, x, modal_thw):
        # 编码
        z_e = self.encoder(x, modal_thw)  # 连续特征
        
        # 准备量化
        flatten = z_e.reshape(-1, self.hidden_size)
        
        assert not self.embedding.weight.requires_grad
        # 计算距离并找到最近邻
        with torch.no_grad():
            distances = (
                flatten.pow(2).sum(1, keepdim=True)
                - 2 * flatten @ self.embedding.weight.t()
                + self.embedding.weight.pow(2).sum(1, keepdim=True).t()
            )
            encoding_indices = torch.argmin(distances, dim=1)
        
        # 量化
        quantized_hard = self.embedding(encoding_indices).view_as(z_e)
        
        # EMA更新codebook (训练时)
        if self.training:
            with torch.no_grad():
                if self.embed_avg is None:
                    self.embed_avg = self.embedding.weight.t().clone()
                
                embed_onehot = F.one_hot(encoding_indices, self.num_embeddings).type(flatten.dtype)
                embed_onehot_sum = embed_onehot.sum(0)
                embed_sum = flatten.transpose(0, 1) @ embed_onehot
                
                # EMA更新
                self.cluster_size.data.mul_(self.decay).add_(embed_onehot_sum, alpha=1 - self.decay)
                self.embed_avg.data.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
                
                # 重新标准化codebook
                n = self.cluster_size.sum()
                cluster_size = (self.cluster_size + self.eps) / (n + self.num_embeddings * self.eps) * n
                embed_normalized = self.embed_avg / cluster_size.unsqueeze(0)
                self.embedding.weight.data.copy_(embed_normalized.t())
        
        # VQ Loss (只有commitment loss,因为是EMA更新)
        vq_loss = None
        if self.training:
            commitment_loss = F.l1_loss(z_e, quantized_hard.detach())
            vq_loss = commitment_loss
        
        # Straight-through estimator
        quantized = z_e + (quantized_hard - z_e).detach()
        
        # Reconstruction loss (如果需要的话)
        recon_loss = None
        if self.training:
            y = self.decoder(quantized, modal_thw)
            recon_loss = F.l1_loss(y, x)
        
        return quantized, encoding_indices, vq_loss, recon_loss

class HierVectorQuantize(nn.Module):
    
    def __init__(self, codebook_dim, codebook_size, decay, commitment_weight, rotation_trick, kmeans_init, 
                 threshold_ema_dead_code, use_cosine_sim, factorized_dim, quantize_heads, separate_codebook, hier_param):
        super().__init__()
        
        self.num_levels = hier_param["num_levels"]
        self.hier_ratio = hier_param["hier_ratio"]
        self.hier_booksize = hier_param["hier_booksize"]
        self.hier_assign = hier_param["hier_assign"]
        self.coarse_first = hier_param["coarse_first"]
        self.use_residual = hier_param["use_residual"]
        self.use_proj = hier_param["use_proj"]
        self.use_attn_pool = hier_param["use_attn_pool"]
        assert not self.hier_assign
        
        quantizer_list = []
        for level_idx in range(self.num_levels):
            quantizer_list.append(
                VectorQuantize(dim=codebook_dim, codebook_size=codebook_size // (self.hier_ratio ** (self.num_levels - 1 - level_idx)) if self.hier_booksize else codebook_size, 
                               decay=decay, commitment_weight=commitment_weight, rotation_trick=rotation_trick, kmeans_init=kmeans_init, 
                               threshold_ema_dead_code=threshold_ema_dead_code, use_cosine_sim=use_cosine_sim, codebook_dim=factorized_dim, heads=quantize_heads, 
                               separate_codebook_per_head=separate_codebook))
        self.quantizers = nn.ModuleList(quantizer_list)
        if self.use_attn_pool:
            self.pool_query = nn.Parameter(torch.randn(codebook_dim))
            self.key_proj = nn.Linear(codebook_dim, codebook_dim, bias=False)
            self.attn_scale = codebook_dim ** 0.5
        if self.use_proj:
            self.fuse_layer = nn.Linear(codebook_dim, codebook_dim)
        
    def forward(self, x, thw):
        
        quantized_x = None
        total_commit_loss = 0
        input_x = x # input_x is residual
        
        level_list = list(range(self.num_levels))
        if self.use_residual and not self.coarse_first:
            level_list = level_list[::-1]
        
        for list_idx, level_idx in enumerate(level_list):
            if self.use_residual or list_idx == 0:
                splitted_x = self.local_splitting(input_x, thw)
            down_group_size = self.hier_ratio ** (self.num_levels - 1 - level_idx)
            down_x, assign_book = self.down_and_concat(splitted_x, down_group_size, thw)
            quantized, _, commit_loss = self.quantizers[level_idx](down_x)
            quantized_x, current_quantized = self.update_quantized(quantized_x, quantized, assign_book)
            if self.use_residual:
                input_x = input_x - current_quantized
            total_commit_loss = total_commit_loss + commit_loss
        if self.use_proj:
            quantized_x = self.fuse_layer(quantized_x)
        total_commit_loss = total_commit_loss / self.num_levels
            
        return quantized_x, _, total_commit_loss

    def down_and_concat_old(self, splitted_x, down_group_size, thw):
        
        if down_group_size == 1:
            return torch.cat(splitted_x, dim=0), torch.arange(thw.sum(), device=splitted_x[0].device)
        
        down_samples = []
        assign_book_list = []
        current_global_idx = 0
        
        for i, sample in enumerate(splitted_x):
            num_tokens = sample.shape[0]
            
            if num_tokens <= down_group_size:
                # 如果token数量小于等于group_size，直接使用所有token的平均值
                if self.use_attn_pool:
                    projected_keys = self.key_proj(sample)
                    attn_scores = torch.mm(projected_keys, self.pool_query.unsqueeze(-1)).squeeze(-1) / self.attn_scale
                    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(attn_scores.dtype)
                    down_sample = torch.matmul(attn_weights, sample)
                else:
                    down_sample = sample.mean(dim=0, keepdim=True)
                sample_assign = torch.zeros(num_tokens, dtype=torch.long, device=sample.device)
            else:
                # 计算需要分成多少组
                num_groups = (num_tokens + down_group_size - 1) // down_group_size  # 向上取整
                
                down_sample = []
                sample_assign = []
                
                for group_idx in range(num_groups):
                    start_idx = group_idx * down_group_size
                    end_idx = min((group_idx + 1) * down_group_size, num_tokens)
                    
                    # 对组内token进行平均池化
                    group_tokens = sample[start_idx:end_idx]
                    if self.use_attn_pool:
                        projected_keys = self.key_proj(group_tokens)
                        attn_scores = torch.mm(projected_keys, self.pool_query.unsqueeze(-1)).squeeze(-1) / self.attn_scale
                        attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(attn_scores.dtype)
                        group_mean = torch.matmul(attn_weights, group_tokens)
                    else:
                        group_mean = group_tokens.mean(dim=0)
                    down_sample.append(group_mean)
                    
                    # 记录该组内所有原始token都指向这个下采样token
                    group_size = end_idx - start_idx
                    sample_assign.extend([group_idx] * group_size)
                
                down_sample = torch.stack(down_sample)
                sample_assign = torch.tensor(sample_assign, device=sample.device)
            
            down_samples.append(down_sample)
            # 将sample内的索引转换为全局索引
            global_assign = sample_assign + current_global_idx
            assign_book_list.append(global_assign)
            current_global_idx += down_sample.shape[0]
        
        # 合并所有下采样结果
        down_x = torch.cat(down_samples, dim=0)
        assign_book = torch.cat(assign_book_list, dim=0)
        
        return down_x, assign_book

    def down_and_concat(self, splitted_x, down_group_size, thw):
        if down_group_size == 1:
            return torch.cat(splitted_x, dim=0), torch.arange(thw.sum(), device=splitted_x[0].device)
        
        all_groups = []
        group_metadata = []  # 记录每个分组属于哪个样本、起始位置等信息
        sample_group_ranges = []  # 记录每个样本对应的分组范围
        
        for i, sample in enumerate(splitted_x):
            num_tokens = sample.shape[0]
            sample_groups = []
            
            if num_tokens <= down_group_size:
                # 小样本直接作为一个分组
                all_groups.append(sample)
                sample_groups = [len(all_groups) - 1]
            else:
                # 将样本分成多个分组
                num_groups = (num_tokens + down_group_size - 1) // down_group_size
                for group_idx in range(num_groups):
                    start_idx = group_idx * down_group_size
                    end_idx = min((group_idx + 1) * down_group_size, num_tokens)
                    group_tokens = sample[start_idx:end_idx]
                    all_groups.append(group_tokens)
                    sample_groups.append(len(all_groups) - 1)
            
            sample_group_ranges.append(sample_groups)
        
        if self.use_attn_pool:
            max_group_size = max(group.shape[0] for group in all_groups)
            padded_groups = []
            group_masks = []
            original_shapes = []
            
            for group in all_groups:
                group_size = group.shape[0]
                padded_group = torch.cat([
                    group,
                    torch.zeros(max_group_size - group_size, group.shape[1], 
                            device=group.device, dtype=group.dtype)
                ], dim=0)
                padded_groups.append(padded_group)
                
                # 创建注意力mask
                mask = torch.cat([
                    torch.ones(group_size, device=group.device),
                    torch.zeros(max_group_size - group_size, device=group.device)
                ], dim=0).bool()
                group_masks.append(mask)
                original_shapes.append(group_size)
            
            # 批量计算注意力
            batch_groups = torch.stack(padded_groups)  # [num_groups, max_group_size, dim]
            batch_masks = torch.stack(group_masks)     # [num_groups, max_group_size]
            projected_keys = self.key_proj(batch_groups)  # [num_groups, max_group_size, key_dim]
            attn_scores = torch.bmm(
                projected_keys, 
                self.pool_query.unsqueeze(0).unsqueeze(-1).expand(projected_keys.shape[0], -1, -1)
            ).squeeze(-1) / self.attn_scale  # [num_groups, max_group_size]
            attn_scores = attn_scores.masked_fill(~batch_masks, torch.finfo(attn_scores.dtype).min)
            attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(attn_scores.dtype)
            down_samples = torch.bmm(attn_weights.unsqueeze(1), batch_groups).squeeze(1)
        else:
            # 非注意力池化：直接计算均值
            down_samples = []
            for group in all_groups:
                down_sample = group.mean(dim=0)
                down_samples.append(down_sample)
            
            down_samples = torch.stack(down_samples)
        
        # 重新组织结果
        down_samples_list = []
        assign_book_list = []
        current_global_idx = 0
        
        for i, sample in enumerate(splitted_x):
            num_tokens = sample.shape[0]
            sample_group_indices = sample_group_ranges[i]
            
            if num_tokens <= down_group_size:
                # 单个分组
                down_sample = down_samples[sample_group_indices[0]].unsqueeze(0)
                sample_assign = torch.zeros(num_tokens, dtype=torch.long, device=sample.device)
            else:
                # 多个分组
                sample_down_samples = down_samples[sample_group_indices]
                num_groups = len(sample_group_indices)
                
                # 构建分配关系
                sample_assign = []
                for group_idx in range(num_groups):
                    start_idx = group_idx * down_group_size
                    end_idx = min((group_idx + 1) * down_group_size, num_tokens)
                    group_size = end_idx - start_idx
                    sample_assign.extend([group_idx] * group_size)
                
                sample_assign = torch.tensor(sample_assign, device=sample.device)
                down_sample = sample_down_samples
            
            down_samples_list.append(down_sample)
            global_assign = sample_assign + current_global_idx
            assign_book_list.append(global_assign)
            current_global_idx += down_sample.shape[0]
        
        down_x = torch.cat(down_samples_list, dim=0)
        assign_book = torch.cat(assign_book_list, dim=0)
        
        return down_x, assign_book

    def update_quantized(self, quantized_x, quantized, assign_book):

        # 根据assign_book将下采样token映射回原始token位置
        current_level_quantized = quantized[assign_book]
        
        if quantized_x is None:
            # 第一次调用，直接使用当前level的结果
            return current_level_quantized, current_level_quantized
        else:
            # 累加到之前的量化结果上
            return quantized_x + current_level_quantized, current_level_quantized

    def local_splitting(self, embeds, num_tokens_in_sample):
        
        local_features = []
        start_idx = 0
        for num_tokens in num_tokens_in_sample:
            end_idx = start_idx + num_tokens
            sample_embeds = embeds[start_idx:end_idx]
            local_features.append(sample_embeds)
            start_idx = end_idx
        return local_features

class LibVectorQuantizer(nn.Module):
    
    def __init__(self, hidden_size, num_embeddings, use_lin=False, vqlib_param=None, use_decoder=True):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.low_rank = vqlib_param["use_lowrank"]
        self.use_factorize = vqlib_param["use_factorize"]
        self.use_multihead = vqlib_param["use_multihead"]
        if self.low_rank:
            self.down_layer = nn.Linear(hidden_size, vqlib_param["lowrank_dim"])
            self.up_layer = nn.Linear(vqlib_param["lowrank_dim"], hidden_size)
            self.hidden_size = vqlib_param["lowrank_dim"]
        else:
            self.hidden_size = hidden_size
        
        if self.use_multihead:
            quantize_heads = vqlib_param["num_heads"]
            separate_codebook = True
        else:
            quantize_heads = 1
            separate_codebook = False
        if self.use_factorize:
            factorized_dim = vqlib_param["lowrank_dim"] // quantize_heads
            assert factorized_dim * quantize_heads == vqlib_param["lowrank_dim"]
        else:
            if self.use_multihead:
                factorized_dim = self.hidden_size // quantize_heads
                assert factorized_dim * quantize_heads == self.hidden_size
            else:
                factorized_dim = None
            
        
        self.use_encoder = vqlib_param["use_encoder"]
        if self.use_encoder:
            self.encoder = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
        self.use_decoder = use_decoder
        if use_decoder:
            self.decoder = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
        
        self.no_discrete = vqlib_param["no_discrete"]
        if not self.no_discrete:
            self.base_class = vqlib_param["base_class"]
            if self.base_class == "vq":
                codebook_dim = self.hidden_size
                codebook_size = num_embeddings
                use_kmeans_init = vqlib_param["use_kmeans_init"] if "use_kmeans_init" in vqlib_param else False
                use_cosine = vqlib_param["use_cosine"] if "use_cosine" in vqlib_param else False
                self.quantizer = VectorQuantize(dim=codebook_dim, codebook_size=codebook_size, decay=vqlib_param["ema_decay"], commitment_weight=1., 
                                                rotation_trick=vqlib_param["use_rotation"], kmeans_init=use_kmeans_init,
                                                threshold_ema_dead_code=2, use_cosine_sim=use_cosine, 
                                                codebook_dim=factorized_dim, heads=quantize_heads, separate_codebook_per_head=separate_codebook)
            elif self.base_class == "hier-vq":
                codebook_dim = self.hidden_size
                codebook_size = num_embeddings
                use_kmeans_init = vqlib_param["use_kmeans_init"] if "use_kmeans_init" in vqlib_param else False
                use_cosine = vqlib_param["use_cosine"] if "use_cosine" in vqlib_param else False
                self.quantizer = HierVectorQuantize(codebook_dim=codebook_dim, codebook_size=codebook_size, decay=vqlib_param["ema_decay"], commitment_weight=1., 
                                                rotation_trick=vqlib_param["use_rotation"], kmeans_init=use_kmeans_init,
                                                threshold_ema_dead_code=2, use_cosine_sim=use_cosine, hier_param=vqlib_param["hier_param"], 
                                                factorized_dim=factorized_dim, quantize_heads=quantize_heads, separate_codebook=separate_codebook)
            elif self.base_class == "svq":
                codebook_dim = self.hidden_size
                codebook_size = num_embeddings
                self.quantizer = SimVQ(dim=codebook_dim, codebook_size=codebook_size, commitment_weight=1., 
                                    codebook_transform = nn.Linear(codebook_dim, codebook_dim),
                                    rotation_trick=vqlib_param["use_rotation"])
            else:
                raise ValueError
    
    def forward(self, x, modal_thw, return_loss=True):

        if self.use_encoder:
            z_e = self.encoder(x)
        else:
            z_e = x
        if not self.no_discrete:
            if self.low_rank:
                z_e = self.down_layer(z_e)
            quantized, indices, commit_loss = self.quantizer(z_e) if self.base_class != "hier-vq" else self.quantizer(z_e, modal_thw)
            if self.low_rank:
                quantized = self.up_layer(quantized)
        else:
            quantized = z_e
            indices = None
            commit_loss = None
        
        if self.training and return_loss:
            if self.use_decoder:
                y = self.decoder(quantized)
                recon_loss = F.mse_loss(y, x)
            else:
                recon_loss = None
            if commit_loss is not None and commit_loss.ndim > 0:
                assert commit_loss.ndim == 1 and commit_loss.shape[0] == 1
                commit_loss = commit_loss[0]
        else:
            commit_loss = None
            recon_loss = None
        
        return quantized, indices, commit_loss, recon_loss

class VariationalMIEstimator(nn.Module):
    
    def __init__(self, hidden_size: int, reduction: int = 4):
        super().__init__()
        # 使用bottleneck结构减少参数
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // reduction),
            nn.GELU(),
            nn.Linear(hidden_size // reduction, hidden_size * 2)
        )
        
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        params = self.bottleneck(x)
        mu, log_var = params.chunk(2, dim=-1)
        
        precision = torch.exp(-log_var)
        log_prob = -0.5 * (
            (y - mu).square() * precision +
            log_var +
            math.log(2 * math.pi)
        )

        return (log_prob / log_prob.shape[-1]).sum(dim=-1)

class CrossModalLibVectorQuantizer(nn.Module):
    
    def __init__(self, hidden_size, num_embeddings, use_lin=False, vqlib_param=None, use_decoder=True):
        raise ValueError
        super().__init__()
        self.num_embeddings = num_embeddings
        self.low_rank = vqlib_param["use_lowrank"]
        if self.low_rank:
            self.down_layer = nn.Linear(hidden_size, vqlib_param["lowrank_dim"])
            self.up_layer = nn.Linear(vqlib_param["lowrank_dim"], hidden_size)
            self.hidden_size = vqlib_param["lowrank_dim"]
        else:
            self.hidden_size = hidden_size
        
        self.use_encoder = vqlib_param["use_encoder"]
        if self.use_encoder:
            self.encoder = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
        self.fuse_index_layer = nn.Linear(self.hidden_size, self.hidden_size)
        self.use_decoder = use_decoder
        if use_decoder:
            self.decoder = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
        
        self.no_discrete = vqlib_param["no_discrete"]
        assert not self.no_discrete
        if not self.no_discrete:
            self.base_class = vqlib_param["base_class"]
            if self.base_class == "vq":
                codebook_dim = self.hidden_size
                codebook_size = num_embeddings
                use_kmeans_init = vqlib_param["use_kmeans_init"] if "use_kmeans_init" in vqlib_param else False
                use_cosine = vqlib_param["use_cosine"] if "use_cosine" in vqlib_param else False
                self.quantizer = VectorQuantize(dim=codebook_dim, codebook_size=codebook_size, decay=vqlib_param["ema_decay"], commitment_weight=1., 
                                                rotation_trick=vqlib_param["use_rotation"], kmeans_init=use_kmeans_init,
                                                threshold_ema_dead_code=2, use_cosine_sim=use_cosine)
            elif self.base_class == "hier-vq":
                codebook_dim = self.hidden_size
                codebook_size = num_embeddings
                use_kmeans_init = vqlib_param["use_kmeans_init"] if "use_kmeans_init" in vqlib_param else False
                use_cosine = vqlib_param["use_cosine"] if "use_cosine" in vqlib_param else False
                self.quantizer = HierVectorQuantize(dim=codebook_dim, codebook_size=codebook_size, decay=vqlib_param["ema_decay"], commitment_weight=1., 
                                                rotation_trick=vqlib_param["use_rotation"], kmeans_init=use_kmeans_init,
                                                threshold_ema_dead_code=2, use_cosine_sim=use_cosine, hier_param=vqlib_param["hier_param"])
            elif self.base_class == "svq":
                codebook_dim = self.hidden_size
                codebook_size = num_embeddings
                self.quantizer = SimVQ(dim=codebook_dim, codebook_size=codebook_size, commitment_weight=1., 
                                    codebook_transform = nn.Linear(codebook_dim, codebook_dim),
                                    rotation_trick=vqlib_param["use_rotation"])
            else:
                raise ValueError
    
    def forward(self, modal_inputs, modal_thw, return_loss=True):
        
        x1, x2 = modal_inputs
        if self.use_encoder:
            z_e1 = self.encoder(x1)
            z_e2 = self.encoder(x2)
        else:
            z_e1 = x1
            z_e2 = x2
            
        if not self.no_discrete:
            if self.low_rank:
                z_e1 = self.down_layer(z_e1)
                z_e2 = self.down_layer(z_e2)
            z_e_query = self.fuse_index_layer(z_e1 + z_e2)
            quantized, indices, commit_loss = self.quantizer(z_e_query) if self.base_class != "hier-vq" else self.quantizer(z_e_query, modal_thw)
            if self.low_rank:
                quantized = self.up_layer(quantized)
        else:
            raise ValueError
        
        if self.training and return_loss:
            if self.use_decoder:
                y = self.decoder(quantized)
                recon_loss_1 = F.mse_loss(y, x1)
                recon_loss_2 = F.mse_loss(y, x2)
                recon_loss = (recon_loss_1 + recon_loss_2) / 2
            else:
                recon_loss = None
            if commit_loss is not None and commit_loss.ndim > 0:
                assert commit_loss.ndim == 1 and commit_loss.shape[0] == 1
                commit_loss = commit_loss[0]
        else:
            commit_loss = None
            recon_loss = None
        
        return quantized, indices, commit_loss, recon_loss


class VQModalityDisentangle(nn.Module):
    """Disentangle modality representations into common and specific parts"""
    
    def __init__(self, hidden_size, dis_param, num_modal=2, use_ema=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.dis_param = dis_param
        self.num_modal = num_modal
        
        # Get parameters with defaults
        self.num_heads = dis_param.get('num_heads', 8)
        self.dropout = dis_param.get('dropout', 0.0)
        self.mode = dis_param["mode"]
        self.loss_ws = dis_param["loss"]
        use_lin = dis_param["use_lin"]
        use_vqlib = dis_param["use_vqlib"]
        vqlib_param = dis_param["vqlib_param"]
        self.use_club = dis_param["use_club"]
        self.hetero_trans = dis_param.get("hetero_trans", False)
        if self.hetero_trans:
            assert self.mode == "add"
            self.hetero_trans_layer = nn.Linear(hidden_size, hidden_size)
        
        self.code_same = vqlib_param["code_same"]
        if self.code_same:
            assert use_vqlib
        self.no_discrete = vqlib_param["no_discrete"]
        
        self.head_dim = hidden_size // self.num_heads
        assert self.head_dim * self.num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # assert not dis_param["cl"]["homo_cl"]
        if use_vqlib:
            if self.code_same:
                self.quantizer = CrossModalLibVectorQuantizer(hidden_size, self.dis_param["quant_param"]["num_embeds"], 
                                                use_lin=use_lin, vqlib_param=vqlib_param, use_decoder=self.dis_param["quant_param"]["recon_lw"]>0)
            else:
                self.quantizer = LibVectorQuantizer(hidden_size, self.dis_param["quant_param"]["num_embeds"], 
                                                use_lin=use_lin, vqlib_param=vqlib_param, use_decoder=self.dis_param["quant_param"]["recon_lw"]>0)
        else:
            if use_ema:
                self.quantizer = EMAVectorQuantizer(hidden_size, self.dis_param["quant_param"]["num_embeds"], use_lin=use_lin)
            else:
                self.quantizer = VectorQuantizer(hidden_size, self.dis_param["quant_param"]["num_embeds"], use_lin=use_lin)
        
        self.use_inter_recon = vqlib_param["use_inter_recon"]
        if self.use_inter_recon and self.dis_param["quant_param"]["recon_lw"] > 0:
            if not vqlib_param["inter_new_param"] and self.quantizer.use_decoder:
                self.inter_decoder = self.quantizer.decoder
            else:
                self.inter_decoder = nn.Sequential(
                    nn.Linear(hidden_size, hidden_size),
                    nn.GELU(),
                    nn.Linear(hidden_size, hidden_size),
                )
        
        if self.use_club:
            self.mi_estimator = VariationalMIEstimator(hidden_size)
        
        assert self.mode in ["add", "dual", "decoder"]
        if self.mode != "add":
            # Modal-specific components will be created on-demand
            self.specific_encoders = nn.ModuleList([
                SingleLayerSelfAttention(
                    hidden_size=self.hidden_size,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                    use_lin=use_lin
                ) for i in range(num_modal)
            ])
            if self.mode == "decoder":
                self.specific_decoders = nn.ModuleList([
                    SingleLayerSelfAttention(
                        hidden_size=self.hidden_size,
                        num_heads=self.num_heads,
                        dropout=self.dropout,
                        use_lin=use_lin
                    ) for i in range(num_modal)
                ])
    
    def forward(self, modal_inputs, modal_thw):

        num_modals = len(modal_inputs)
        assert num_modals == self.num_modal
        batch_size = modal_thw[0].shape[0]
        
        # Encode common and specific representations for each modality
        common_embeds = []
        specific_embeds = []
        
        assert num_modals == 2
        assert self.dis_param["cl"]["use_cl"] and self.dis_param["cl"]["ts_detach"]
        modal_inputs.append(modal_inputs[0].detach())
        modal_thw.append(modal_thw[0])
        modal_inputs.append(modal_inputs[1].detach())
        modal_thw.append(modal_thw[1])
        if self.dis_param["fuse"]["use_fuse"] and not self.code_same and not self.dis_param["fuse"]["fuse_homo"]:
            if self.dis_param["fuse"]["q"] == "ori" and not (self.dis_param["fuse"]["fuse_details"] and not self.dis_param["fuse"]["fuse_details_ori"]):
                modal_inputs[0] = None
                modal_thw[0] = None
            if self.dis_param["fuse"]["kv"] == "ori":
                modal_inputs[1] = None
                modal_thw[1] = None
        
        if self.code_same:
            common_embed, _, _, _ = self.quantizer((modal_inputs[0], modal_inputs[1]), modal_thw[0], return_loss=False)
            if not (self.dis_param["fuse"]["q"] == "ori" and not self.dis_param["fuse"]["fuse_details"]):
                common_embeds.append(common_embed)
            else:
                common_embeds.append(None)
            if not (self.dis_param["fuse"]["kv"] == "ori"):
                common_embeds.append(common_embed)
            else:
                common_embeds.append(None)

            common_embed, _, vq_loss, recon_loss = self.quantizer((modal_inputs[2], modal_inputs[3]), modal_thw[2], return_loss=True)
            common_embeds.append(common_embed)
            common_embeds.append(common_embed)
            
            assert self.mode == "add"
            for modal_input, common_embed in zip(modal_inputs, common_embeds):
                if common_embed is None:
                    specific_embeds.append(None)
                    continue
                specific_embed = modal_input - common_embed
                if self.hetero_trans:
                    specific_embed = self.hetero_trans_layer(specific_embed)
                specific_embeds.append(specific_embed)
            if self.training:
                if not self.no_discrete:
                    vq_code_loss = vq_loss
                if self.dis_param["quant_param"]["recon_lw"] > 0:
                    assert not self.use_inter_recon
                    vq_recon_loss = recon_loss
        else:
            vq_code_loss_list, vq_recon_loss_list = [], []
            for i, (modal_input, modal_tokens) in enumerate(zip(modal_inputs, modal_thw)):
                if modal_input is None:
                    common_embeds.append(None)
                    specific_embeds.append(None)
                    continue
                
                # Encode common representation
                common_embed, _, vq_loss, recon_loss = self.quantizer(modal_input, modal_tokens, 
                                                                    return_loss=(i>=self.num_modal))
                common_embeds.append(common_embed)
                if i >= self.num_modal and self.training:
                    vq_code_loss_list.append(vq_loss)
                    vq_recon_loss_list.append(recon_loss)
                
                if self.mode != "add":
                    # Encode specific representation
                    specific_embed = self.specific_encoders[i % self.num_modal](modal_input, modal_tokens)
                    specific_embeds.append(specific_embed)
                else:
                    specific_embed = modal_input - common_embed
                    if self.hetero_trans:
                        specific_embed = self.hetero_trans_layer(specific_embed)
                    specific_embeds.append(specific_embed)
            if self.training:
                assert len(vq_code_loss_list) == 2
                if not self.no_discrete:
                    vq_code_loss = torch.stack(vq_code_loss_list).mean()
                if self.dis_param["quant_param"]["recon_lw"] > 0:
                    if self.use_inter_recon:
                        vq_recon_loss_list.append(
                            F.mse_loss(self.inter_decoder(common_embeds[2]), modal_inputs[3])) # ts -> img
                        vq_recon_loss_list.append(
                            F.mse_loss(self.inter_decoder(common_embeds[3]), modal_inputs[2])) # img -> ts
                        assert len(vq_recon_loss_list) == 4
                    vq_recon_loss = torch.stack(vq_recon_loss_list).mean()
        
        # Compute losses
        if self.training:
            loss_dict = self._compute_losses(
                modal_inputs[2:], modal_thw[2:], common_embeds[2:], specific_embeds[2:], batch_size
            )
            if not self.no_discrete:
                loss_dict["vq_code_loss"] = [vq_code_loss, self.dis_param["quant_param"]["code_lw"]]
            if self.dis_param["quant_param"]["recon_lw"] > 0:
                loss_dict["vq_recon_loss"] = [vq_recon_loss, self.dis_param["quant_param"]["recon_lw"]]
        else:
            loss_dict = {}
        
        # Prepare output: each modality returns (common, specific)
        disentangled_embeds = []
        for common, specific in zip(common_embeds, specific_embeds):
            disentangled_embeds.append((common, specific))
        
        return disentangled_embeds, loss_dict
    
    def _compute_losses(self, 
                       modal_inputs: List[torch.Tensor],
                       modal_thw: List[torch.Tensor], 
                       common_embeds: List[torch.Tensor],
                       specific_embeds: List[torch.Tensor],
                       batch_size: int) -> Dict[str, torch.Tensor]:
        """Compute all disentanglement losses"""
        loss_dict = {}
        
        if self.mode == "decoder":
            # Reconstruction loss
            recon_loss = self._compute_reconstruction_loss(
                modal_inputs, modal_thw, common_embeds, specific_embeds
            )
            loss_dict['recon_loss'] = [recon_loss, self.loss_ws["recon"]]
        
        # Orthogonality loss
        if self.loss_ws["ortho"] > 0:
            ortho_loss = self._compute_orthogonality_loss(common_embeds, specific_embeds)
            loss_dict['ortho_loss'] = [ortho_loss, self.loss_ws["ortho"]]
        
        return loss_dict
    
    def _compute_reconstruction_loss(self,
                                   modal_inputs: List[torch.Tensor],
                                   modal_thw: List[torch.Tensor],
                                   common_embeds: List[torch.Tensor],
                                   specific_embeds: List[torch.Tensor]) -> torch.Tensor:
        """Compute reconstruction loss for each modality"""
        recon_loss = 0.0
        num_modals = len(modal_inputs)
        assert num_modals == 2
        
        for i, (modal_input, modal_tokens, common, specific) in enumerate(
            zip(modal_inputs, modal_thw, common_embeds, specific_embeds)):
            assert common is not None and modal_input is not None
            
            decoder = self.specific_decoders[i % self.num_modal]
            combined = common + specific
            reconstructed = decoder(combined, modal_tokens)
            
            # Compute MSE loss
            mse_loss = F.mse_loss(reconstructed, modal_input, reduction='mean')
            recon_loss += mse_loss
        
        return recon_loss / num_modals
    
    def _compute_orthogonality_loss(self,
                                  common_embeds: List[torch.Tensor],
                                  specific_embeds: List[torch.Tensor]) -> torch.Tensor:
        """Compute orthogonality loss between common and specific representations"""
        ortho_loss = 0.0
        num_modals = len(common_embeds)
        assert num_modals == 2
        
        for common, specific in zip(common_embeds, specific_embeds):
            assert common is not None
            
            common_flat = common.view(-1, self.hidden_size)
            specific_flat = specific.view(-1, self.hidden_size)
            assert not has_nan_inf(common_flat)
            
            if self.use_club:
                positive_log_prob = self.mi_estimator(common_flat, specific_flat)
                idx_negative = torch.randperm(specific_flat.shape[0], device=common_flat.device)
                specific_negative = specific_flat[idx_negative]
                negative_log_prob = self.mi_estimator(common_flat, specific_negative)
                modal_mi_upper = (positive_log_prob - negative_log_prob).mean()
                ortho_loss += modal_mi_upper
            else:
                cos_sim = F.cosine_similarity(common_flat, specific_flat, dim=-1, eps=1e-6)
                ortho_loss += torch.abs(cos_sim).mean()
            
        return ortho_loss / num_modals



@auto_docstring
class Qwen2_5_VLModel(Qwen2_5_VLPreTrainedModel):
    base_model_prefix = ""
    _checkpoint_conversion_mapping = {"^model": "language_model", "^model.ts_model": "ts_model", "^model.visual_proj": "visual_proj", 
                                      "^model.ts_projection": "ts_projection", "^model.img_projection": "img_projection", 
                                      "^model.ts_proj_norm": "ts_proj_norm", "^model.img_proj_norm": "img_proj_norm", 
                                      "^model.ts_as_q_attention": "ts_as_q_attention", "^model.img_as_q_attention": "img_as_q_attention", 
                                      "^model.text_former": "text_former", "^model.image_former": "image_former", "^model.ts_former": "ts_former",
                                      "^model.text_encoder": "text_encoder", "^model.text_proto_encoder": "text_proto_encoder",
                                      "^model.proto_fuse_layer": "proto_fuse_layer", "^model.image_pattern_extraction": "image_pattern_extraction",
                                      "^model.numerical_pattern_fusion": "numerical_pattern_fusion", "^model.img_as_q_attention_2": "img_as_q_attention_2", 
                                      "^model.adaptive_addition": "adaptive_addition", "^model.text_pooling": "text_pooling", "^model.modal_disentangle": "modal_disentangle",
                                      "^model.text_pooler": "text_pooler"
                                      }
    config_class = Qwen2_5_VL_TSConfig
    _no_split_modules = ["Qwen2_5_VLDecoderLayer", "Qwen2_5_VLVisionBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.visual = Qwen2_5_VisionTransformerPretrainedModel._from_config(config.vision_config)
        self.language_model = Qwen2_5_VLTextModel._from_config(config.text_config)
        self.rope_deltas = None  # cache rope_deltas here
        if not config.align["del_ts"]:
            self.ts_model = TimeSeriesEmbedding(config.ts)
        self.no_img_proj = config.align["no_img_proj"]
        if not self.no_img_proj:
            self.visual_proj = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size),
                nn.GELU(),
                nn.Linear(config.hidden_size, config.hidden_size),
            )
        
        self.imgae_merge_size = config.vision_config.spatial_merge_size
        self.del_ts, self.del_img = config.align["del_ts"], config.align["del_img"]
        assert not (self.del_ts and self.del_img)
        self.use_disentangle = config.align["use_disentangle"]
        self.disentangle_param = config.align["disentangle_param"]
        self.cl_align = config.align["cl_align"]
        self.cl_loss = config.align["cl_loss"]
        self.cl_param = config.align["cl_param"]
        self.attn_align = config.align["attn_align"]
        self.attn_mode = config.align["attn_mode"]
        self.dp_param = config.align["d&p_param"]
        self.decomp_type = config.align["decomp_type"]
        self.gen_param = config.align["gen_param"]
        self.use_ts_stat = config.align["use_ts_stat"]
        self.fuse_param = config.align["fuse_param"]
        self.pattern_loss = config.align["pattern_loss"]
        self.use_proto = config.align["use_proto"]
        self.proto_loss = config.align["proto_loss"]
        self.use_cross = config.align["use_cross"]
        self.use_raw = config.align["use_raw"]
        self.use_detach = config.align["use_detach"]
        self.del_ffn = config.align["del_ffn"]
        self.add_prompt = config.align["add_prompt"]
        self.prompt_token_id = config.align["prompt_token_id"]
        self.prepend_ts = config.align["prepend_ts"]
        self.prepend_param = config.align["prepend_param"]
        self.no_text_q = config.align["no_text_q"]
        self.qformer_num_tokens = config.align["num_tokens"]
        self.text_first = config.align["text_first"]
        self.text_no_former = config.align["text_no_former"]
        self.fuse_text_pooler = config.align["fuse_text_pooler"]
        self.disable_text_guide = config.align["disable_text_guide"]
        self.disable_interact = config.align["disable_interact"]
        if self.fuse_text_pooler:
            assert self.no_text_q and self.text_no_former
        assert self.attn_mode in ["dual", "ts", "img", "text_casc", "text_para", "text_casc_dual", "text_para_dual", 
                                  "text_casc_dual_nores", "text_para_dual_nores", "d&p", "text_para_d&p", "text_para_dcross_d&p", 
                                  "text_para_img_d&p", "text_para_img_only_d&p", "text_para_img_cross_d&p", 
                                  "text_para_dcross_img_d&p", "text_para_dcross_img_only_d&p", "text_para_dcross_img_cross_d&p", 
                                  "text_para_dcross_img_adadd_d&p", 
                                  "text_para_adadd_d&p", 
                                  "text_d&p_graph", "text_d&p_dual_graph", "text_para_dual_d&p"]
        
        if self.attn_align and not self.disable_interact:  
            if self.attn_mode in ["dual", "ts"] or any([self.attn_mode.endswith(p) for p in ["_dual", "_dual_nores", "dual_d&p"]]):
                self.ts_as_q_attention = TSAsQAttention(
                    hidden_size=config.hidden_size,
                    num_heads=config.align.get("num_heads", 8),
                    dropout=config.align.get("dropout", 0.0)
                )
            if self.attn_mode in ["dual", "img"] or any([self.attn_mode.endswith(p) for p in ["_dual", "_dual_nores", "dual_d&p"]]):
                self.img_as_q_attention = ImgAsQAttention(
                    hidden_size=config.hidden_size,
                    num_heads=config.align.get("num_heads", 8),
                    dropout=config.align.get("dropout", 0.0)
                )      
            if self.attn_mode == "d&p" or any([self.attn_mode.endswith(p) for p in ["_d&p"]]):
                if not (self.use_disentangle and self.disentangle_param["fuse"]["use_fuse"] and self.disentangle_param["fuse"]["kv"] == "nosem-hetero"):
                    self.image_pattern_extraction = ImagePatternExtraction(
                        hidden_size=config.hidden_size,
                        num_patterns=config.align.get("num_patterns", 8),
                        num_heads=config.align.get("num_heads", 8),
                        dropout=config.align.get("dropout", 0.0)
                    )
                self.numerical_pattern_fusion = NumericalPatternFusion(
                    hidden_size=config.hidden_size,
                    num_heads=config.align.get("num_heads", 8),
                    dropout=config.align.get("dropout", 0.0),
                    adadd_flag="_adadd_" in self.attn_mode and "_img_adadd_" not in self.attn_mode,
                    use_ts_stat=self.use_ts_stat,
                    use_dcross="_dcross_" in self.attn_mode,
                    fuse_param=self.fuse_param,
                    decomp_type=self.decomp_type,
                    gen_param=self.gen_param,
                    nosem=self.use_disentangle and self.disentangle_param["fuse"]["use_fuse"] and self.disentangle_param["fuse"]["kv"] == "nosem-hetero",
                    fuse_details=self.use_disentangle and self.disentangle_param["fuse"]["use_fuse"] and self.disentangle_param["fuse"]["fuse_details"],
                    fuse_homo=self.use_disentangle and self.disentangle_param["fuse"]["use_fuse"] and self.disentangle_param["fuse"]["fuse_homo"],
                    fuse_details_ori=self.use_disentangle and self.disentangle_param["fuse"]["use_fuse"] and self.disentangle_param["fuse"]["fuse_details_ori"],
                )    
                if "_img_cross_" in self.attn_mode:
                    self.img_as_q_attention_2 = ImgAsQAttention(
                        hidden_size=config.hidden_size,
                        num_heads=config.align.get("num_heads", 8),
                        dropout=config.align.get("dropout", 0.0)
                    ) 
                if "_img_adadd_" in self.attn_mode:
                    self.adaptive_addition = AdaptiveAddition(hidden_size=config.hidden_size)
            
        if self.attn_align and not self.disable_text_guide:  
            # if self.attn_mode.endswith("_graph"):
            #     self.ts_img_graph_model = BipartiteGraphSLModel(mode=self.attn_mode, hidden=config.hidden_size)
            if self.attn_mode.startswith("text"):
                if "_img_" not in self.attn_mode:
                    # assert not (self.del_ts or self.del_img)
                    pass
                else:
                    assert self.del_ts
                if not (self.no_text_q and not self.fuse_text_pooler) or self.add_prompt:
                    self.text_encoder = TextEncoder(hidden_size=config.hidden_size, num_heads=8, num_layers=2)   
                    if self.text_no_former:
                        self.text_pooler = ControlAttentionPooling(hidden_size=config.hidden_size, num_size=self.qformer_num_tokens)
                    else:  
                        self.text_former = BaseAlignFormer(hidden_size=config.hidden_size, num_heads=8, num_layers=1, num_queries=self.qformer_num_tokens, 
                                                        use_query_param=True, q_batch=True, kv_batch=False)
                    
                if self.use_cross:
                    # assert not self.use_detach
                    self.image_former = ImgAsQAttention(
                        hidden_size=config.hidden_size,
                        num_heads=config.align.get("num_heads", 8),
                        dropout=config.align.get("dropout", 0.0),
                        use_detach=self.use_detach
                    )
                    if "_img_" not in self.attn_mode:
                        self.ts_former = TSAsQAttention(
                            hidden_size=config.hidden_size,
                            num_heads=config.align.get("num_heads", 8),
                            dropout=config.align.get("dropout", 0.0),
                            use_detach=self.use_detach
                        )
                else:
                    if self.no_text_q:
                        self.image_former = BaseAlignFormer(hidden_size=config.hidden_size, num_heads=8, num_layers=1, num_queries=self.qformer_num_tokens, 
                                                        use_query_param=True, q_batch=True, kv_batch=False, del_ffn=self.del_ffn, use_detach=self.use_detach)
                        if "_img_" not in self.attn_mode:
                            self.ts_former = BaseAlignFormer(hidden_size=config.hidden_size, num_heads=8, num_layers=1, num_queries=self.qformer_num_tokens, 
                                                            use_query_param=True, q_batch=True, kv_batch=False, del_ffn=self.del_ffn, use_detach=self.use_detach)
                    else:
                        self.image_former = BaseAlignFormer(hidden_size=config.hidden_size, num_heads=8, num_layers=1, num_queries=self.qformer_num_tokens, 
                                                        use_query_param=False, q_batch=True, kv_batch=False, del_ffn=self.del_ffn, use_detach=self.use_detach)
                        if "_img_" not in self.attn_mode:
                            self.ts_former = BaseAlignFormer(hidden_size=config.hidden_size, num_heads=8, num_layers=1, num_queries=self.qformer_num_tokens, 
                                                            use_query_param=False, q_batch=True, kv_batch=False, del_ffn=self.del_ffn, use_detach=self.use_detach)
            if self.use_proto:
                self.text_proto_encoder = PrototypeEncoder(hidden_size=config.hidden_size, use_rand_proto=self.proto_loss["rand_proto"])
                if not self.proto_loss["proto_only"]:
                    self.proto_fuse_layer = nn.Sequential(
                        nn.Linear(2*config.hidden_size, 2*config.hidden_size),
                        nn.GELU(),
                        nn.Linear(2*config.hidden_size, config.hidden_size),
                    )
            
        if self.cl_align and self.cl_param["stat"]:
            self.text_pooling = AttentionPooling(config.hidden_size)
        
        if self.attn_align and not self.disable_interact:  
            if self.use_disentangle:
                if self.disentangle_param["use_quant"]:
                    self.modal_disentangle = VQModalityDisentangle(hidden_size=config.hidden_size, dis_param=self.disentangle_param, 
                                                                use_ema=self.disentangle_param["quant_param"]["use_ema"])
                else:
                    self.modal_disentangle = ModalityDisentangle(hidden_size=config.hidden_size, dis_param=self.disentangle_param)
            
        # Initialize weights and apply final processing
        self.post_init()
    
    def prepend_tokens(self, ts_embeds, ts_vs, num_ts_tokens_in_sample_tensor):
        
        batch_size = num_ts_tokens_in_sample_tensor.shape[0]
        # ts_splits = torch.split(ts_embeds, num_ts_tokens_in_sample_tensor.cpu().tolist())
        # prepended_ts_embeds = torch.cat([torch.cat([ts_vs[i], ts_splits[i]], dim=0) for i in range(batch_size)], dim=0)
        cum_num_ts_tokens = torch.cumsum(torch.cat([torch.tensor([0], device=num_ts_tokens_in_sample_tensor.device), 
                                        num_ts_tokens_in_sample_tensor]), dim=0)
        total_ts_tokens = cum_num_ts_tokens[-1] + batch_size * ts_vs.shape[1]
        prepended_ts_embeds = torch.empty(total_ts_tokens, ts_embeds.size(-1), 
                                        device=ts_embeds.device, dtype=ts_embeds.dtype)
        for i in range(batch_size):
            start_idx = cum_num_ts_tokens[i] + i * ts_vs.shape[1]
            end_idx = cum_num_ts_tokens[i+1] + (i + 1) * ts_vs.shape[1]
            assert end_idx - start_idx == num_ts_tokens_in_sample_tensor[i].item() + ts_vs.shape[1]
            prepended_ts_embeds[start_idx:start_idx+ts_vs.shape[1]] = ts_vs[i]
            prepended_ts_embeds[start_idx+ts_vs.shape[1]:end_idx] = \
                ts_embeds[cum_num_ts_tokens[i]:cum_num_ts_tokens[i+1]]
        
        return prepended_ts_embeds
        
    def attention_alignment(self, text_embeds, ts_embeds, img_embeds, ts_thw, ts_pad_cnt, image_grid_thw, text_thw, q_expand_size, 
                            attn_mask=None, decomp_ts_embeds=None, ts_stat_embeds=None, ts_stat_thw=None, disent_inputs=None):
        
        batch_size = ts_thw.shape[0]
        num_text_tokens_in_sample_tensor = text_thw
        num_stat_tokens_in_sample_tensor = ts_stat_thw
        num_ts_tokens_in_sample_tensor = ts_thw
        num_img_tokens_in_sample_tensor = torch.tensor([e.prod() // (self.imgae_merge_size ** 2) for e in image_grid_thw]).long().to(image_grid_thw.device)
        assert num_img_tokens_in_sample_tensor.shape[0] == batch_size
        assert q_expand_size.shape[0] == text_thw.shape[0] and q_expand_size.sum() == batch_size
        aligned_prefix_embeds = None
        
        loss_dict = {}
        if self.attn_mode == "ts":
            assert self.del_img
            ts_as_q_embeds = self.ts_as_q_attention(q=ts_embeds, kv=img_embeds, 
                                                    q_num_tokens_per_sample=num_ts_tokens_in_sample_tensor, 
                                                    kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor)
            aligned_ts_embeds = ts_embeds + ts_as_q_embeds
            aligned_img_embeds = img_embeds
        elif self.attn_mode == "img":
            assert self.del_ts
            img_as_q_embeds = self.img_as_q_attention(q=img_embeds, kv=ts_embeds, 
                                                    q_num_tokens_per_sample=num_img_tokens_in_sample_tensor, 
                                                    kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor)
            aligned_ts_embeds = ts_embeds
            aligned_img_embeds = img_embeds + img_as_q_embeds
        elif self.attn_mode == "dual":
            assert not (self.del_ts or self.del_img)
            ts_as_q_embeds = self.ts_as_q_attention(q=ts_embeds, kv=img_embeds, 
                                                    q_num_tokens_per_sample=num_ts_tokens_in_sample_tensor, 
                                                    kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor)
            img_as_q_embeds = self.img_as_q_attention(q=img_embeds, kv=ts_embeds, 
                                                    q_num_tokens_per_sample=num_img_tokens_in_sample_tensor, 
                                                    kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor)
            aligned_ts_embeds = ts_embeds + ts_as_q_embeds
            aligned_img_embeds = img_embeds + img_as_q_embeds
        elif self.attn_mode == "d&p":
            assert not (self.del_ts or self.del_img)
            assert decomp_ts_embeds is not None
            ts_trend, ts_seasonal, ts_noise = decomp_ts_embeds
            pattern_embeds, diversity_loss = self.image_pattern_extraction(
                img_embeds, num_img_tokens_in_sample_tensor
            )
            if self.training:
                loss_dict["pat_div"] = [diversity_loss, self.pattern_loss["div"]]
            pat_aug_ts_embeds, num_aug_img_embeds = self.numerical_pattern_fusion(
                ts_embeds=ts_embeds,
                ts_trend=ts_trend,
                ts_seasonal=ts_seasonal,
                ts_noise=ts_noise,
                img_embeds=img_embeds,
                pattern_embeds=pattern_embeds,
                num_ts_tokens_per_sample=num_ts_tokens_in_sample_tensor,
                num_img_tokens_per_sample=num_img_tokens_in_sample_tensor
            )
            aligned_ts_embeds = pat_aug_ts_embeds
            aligned_img_embeds = num_aug_img_embeds
        elif self.attn_mode.startswith("text"):
            if self.use_ts_stat:
                assert ts_stat_embeds.shape[0] == ts_stat_thw.sum()
                if not self.fuse_param["no_stat_enc"]:
                    ts_stat_embeds = self.text_encoder(ts_stat_embeds, num_stat_tokens_in_sample_tensor)
            else:
                ts_stat_embeds = None
                
            ts_embeds_ori, img_embeds_ori = ts_embeds, img_embeds
            if self.disable_interact:
                pass
            else:
                if not self.text_first:
                    if self.attn_mode.endswith("_dual_nores"):
                        assert not (self.del_ts or self.del_img)
                        ts_as_q_embeds = self.ts_as_q_attention(q=ts_embeds, kv=img_embeds, 
                                                                q_num_tokens_per_sample=num_ts_tokens_in_sample_tensor, 
                                                                kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor)
                        img_as_q_embeds = self.img_as_q_attention(q=img_embeds, kv=ts_embeds, 
                                                                q_num_tokens_per_sample=num_img_tokens_in_sample_tensor, 
                                                                kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor)
                        ts_embeds = img_as_q_embeds
                        img_embeds = ts_as_q_embeds
                    elif self.attn_mode.endswith("_dual"):
                        assert not (self.del_ts or self.del_img)
                        ts_as_q_embeds = self.ts_as_q_attention(q=ts_embeds, kv=img_embeds, 
                                                                q_num_tokens_per_sample=num_ts_tokens_in_sample_tensor, 
                                                                kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor)
                        img_as_q_embeds = self.img_as_q_attention(q=img_embeds, kv=ts_embeds, 
                                                                q_num_tokens_per_sample=num_img_tokens_in_sample_tensor, 
                                                                kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor)
                        ts_embeds = ts_embeds + ts_as_q_embeds
                        img_embeds = img_embeds + img_as_q_embeds
                    elif self.attn_mode.endswith("_dual_d&p"):
                        raise ValueError
                        assert not (self.del_ts or self.del_img)
                        ts_as_q_embeds = self.ts_as_q_attention(q=ts_embeds, kv=img_embeds, 
                                                                q_num_tokens_per_sample=num_ts_tokens_in_sample_tensor, 
                                                                kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor)
                        img_as_q_embeds = self.img_as_q_attention(q=img_embeds, kv=ts_embeds, 
                                                                q_num_tokens_per_sample=num_img_tokens_in_sample_tensor, 
                                                                kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor)
                        
                        assert decomp_ts_embeds is not None
                        ts_trend, ts_seasonal, ts_noise = decomp_ts_embeds
                        pattern_embeds, diversity_loss = self.image_pattern_extraction(
                            img_embeds, num_img_tokens_in_sample_tensor
                        )
                        if self.training:
                            loss_dict["pat_div"] = [diversity_loss, self.pattern_loss["div"]]
                        pat_aug_ts_embeds, num_aug_img_embeds = self.numerical_pattern_fusion(
                            ts_embeds=ts_embeds,
                            ts_trend=ts_trend,
                            ts_seasonal=ts_seasonal,
                            ts_noise=ts_noise,
                            img_embeds=img_embeds,
                            pattern_embeds=pattern_embeds,
                            num_ts_tokens_per_sample=num_ts_tokens_in_sample_tensor,
                            num_img_tokens_per_sample=num_img_tokens_in_sample_tensor
                        )
                        ts_embeds = pat_aug_ts_embeds + ts_as_q_embeds
                        img_embeds = num_aug_img_embeds + img_as_q_embeds
                        # raise ValueError
                    elif self.attn_mode.endswith("_d&p"):
                        if "_img_" not in self.attn_mode:
                            # assert not (self.del_ts or self.del_img)
                            pass
                        else:
                            assert self.del_ts
                        if decomp_ts_embeds is not None:
                            ts_trend, ts_seasonal, ts_noise = decomp_ts_embeds
                        else:
                            ts_trend, ts_seasonal, ts_noise = None, None, None
                        if self.attn_mode.endswith("_img_only_d&p"):
                            pattern_embeds, diversity_loss = None, None
                        else:
                            if self.use_disentangle and self.disentangle_param["fuse"]["use_fuse"] and self.disentangle_param["fuse"]["kv"] != "ori":
                                _, (_, img_embeds_hetero), _= disent_inputs
                                if self.disentangle_param["fuse"]["kv"] == "hetero":
                                    pattern_embeds, diversity_loss = self.image_pattern_extraction(
                                        img_embeds_hetero, num_img_tokens_in_sample_tensor
                                    )
                                elif self.disentangle_param["fuse"]["kv"] == "ori-hetero":
                                    pattern_embeds, diversity_loss = self.image_pattern_extraction(
                                        img_embeds, num_img_tokens_in_sample_tensor, values=img_embeds_hetero
                                    )
                                elif self.disentangle_param["fuse"]["kv"] == "nosem-hetero":
                                    pattern_embeds, diversity_loss = img_embeds_hetero, None
                                else:
                                    raise ValueError                          
                            else:
                                pattern_embeds, diversity_loss = self.image_pattern_extraction(
                                    img_embeds, num_img_tokens_in_sample_tensor
                                )
                            if self.training and diversity_loss is not None:
                                loss_dict["pat_div"] = [diversity_loss, self.pattern_loss["div"]]
                        pat_aug_ts_embeds, num_aug_img_embeds, gen_loss_dict = self.numerical_pattern_fusion(
                            ts_embeds=ts_embeds,
                            ts_stat_embeds=ts_stat_embeds,
                            ts_trend=ts_trend,
                            ts_seasonal=ts_seasonal,
                            ts_noise=ts_noise,
                            img_embeds=img_embeds,
                            pattern_embeds=pattern_embeds,
                            num_stat_tokens_per_sample=num_stat_tokens_in_sample_tensor,
                            num_ts_tokens_per_sample=num_ts_tokens_in_sample_tensor,
                            num_img_tokens_per_sample=num_img_tokens_in_sample_tensor,
                            img_only=self.attn_mode.endswith("_img_only_d&p"),
                            dp_param=self.dp_param,
                            disent_inputs=disent_inputs,
                            is_llm_freeze=not next(self.language_model.parameters()).requires_grad
                        )
                        if len(gen_loss_dict) > 0:
                            loss_dict.update({
                                "gen_recon": [gen_loss_dict["recon"], self.gen_param["recon"]], 
                                "gen_kl": [gen_loss_dict["kl"], self.gen_param["kl"]]
                            })
                        if self.attn_mode.endswith("_img_only_d&p"):
                            ts_embeds = None
                            img_embeds = num_aug_img_embeds
                            # raise ValueError
                        elif self.attn_mode.endswith("_img_cross_d&p"):
                            ts_embeds = None
                            img_embeds = num_aug_img_embeds + self.img_as_q_attention_2(q=num_aug_img_embeds, kv=pat_aug_ts_embeds, 
                                q_num_tokens_per_sample=num_img_tokens_in_sample_tensor, kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor)
                        elif self.attn_mode.endswith("_img_adadd_d&p"):
                            ts_embeds = None
                            img_embeds = self.adaptive_addition(num_aug_img_embeds, pat_aug_ts_embeds)
                        elif self.attn_mode.endswith("_img_d&p"):
                            ts_embeds = None
                            img_embeds = num_aug_img_embeds + pat_aug_ts_embeds
                        else:
                            ts_embeds = pat_aug_ts_embeds
                            img_embeds = num_aug_img_embeds
                
            if self.disable_text_guide:
                aligned_ts_embeds, aligned_img_embeds = ts_embeds, img_embeds
            else: 
                if not (self.no_text_q and not self.fuse_text_pooler) or self.add_prompt:
                    text_embeds = self.text_encoder(text_embeds, num_text_tokens_in_sample_tensor)
                    if self.text_no_former:
                        text_vs = self.text_pooler(text_embeds, num_text_tokens_in_sample_tensor)
                    else:
                        text_vs = self.text_former(q=None, kv=text_embeds, kv_num_tokens_per_sample=num_text_tokens_in_sample_tensor) # B, Nq, D
                    if self.use_proto:
                        text_proto_feats, proto_loss_dict = self.text_proto_encoder(text_embeds, num_text_tokens_in_sample_tensor)
                        if self.proto_loss["proto_only"]:
                            text_vs = text_proto_feats.unsqueeze(1).expand_as(text_vs)
                        else:
                            text_vs = self.proto_fuse_layer(torch.concat([text_vs, text_proto_feats.unsqueeze(1).expand_as(text_vs)], dim=-1)) # B, Nq, 2*D -> B, Nq, D
                        if self.training:
                            if self.proto_loss["rand_proto"]:
                                proto_loss_dict = {'pro_div': [proto_loss_dict['diversity_loss'], self.proto_loss['div']]}
                            else:
                                if self.proto_loss["nop2c"]:
                                    proto_loss_dict = {
                                        'pro_div': [proto_loss_dict['diversity_loss'], self.proto_loss['div']], 
                                        'cls2pro': [proto_loss_dict['cls_to_proto_loss'], self.proto_loss['assign']] * 2
                                    }
                                else:
                                    proto_loss_dict = {
                                        'pro_div': [proto_loss_dict['diversity_loss'], self.proto_loss['div']], 
                                        'cls2pro': [proto_loss_dict['cls_to_proto_loss'], self.proto_loss['assign']],
                                        'pro2cls': [proto_loss_dict['proto_to_cls_loss'], self.proto_loss['assign']]
                                    }
                        else:
                            proto_loss_dict = {}
                    else:
                        proto_loss_dict = {}
                else:
                    proto_loss_dict = {}
                loss_dict.update(proto_loss_dict)
                if self.add_prompt:
                    aligned_prefix_embeds = text_vs
                
                ts_vs = None
                if self.use_cross:
                    # assert not self.prepend_ts
                    assert not self.no_text_q
                    text_queries = torch.repeat_interleave(text_vs, q_expand_size, dim=0)
                    img_vs = self.image_former(q=text_queries, kv=img_embeds_ori if self.use_raw else img_embeds, 
                                        kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor)
                    if "_img_" not in self.attn_mode:
                        ts_vs = self.ts_former(q=text_queries, kv=ts_embeds_ori if self.use_raw else ts_embeds, 
                                            kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor)
                else:
                    if self.no_text_q:
                        if not self.prepend_param["no_img"] or self.prepend_param["img2ts"]:
                            img_vs = self.image_former(q=text_vs if self.fuse_text_pooler else None, kv=img_embeds_ori if self.use_raw else img_embeds, 
                                                kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor, q_expand_size=q_expand_size) # B, Nq, D
                        if "_img_" not in self.attn_mode and not self.prepend_param["no_ts"]:
                            ts_vs = self.ts_former(q=text_vs if self.fuse_text_pooler else None, q_last=img_vs if self.prepend_param["img2ts"] else None,
                                                kv=ts_embeds_ori if self.use_raw else ts_embeds, 
                                                kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor, q_expand_size=q_expand_size) # B, Nq, D
                    else:
                        img_vs = self.image_former(q=text_vs, kv=img_embeds_ori if self.use_raw else img_embeds, 
                                                kv_num_tokens_per_sample=num_img_tokens_in_sample_tensor, 
                                                q_expand_size=q_expand_size) # B, Nq, D
                        if "_img_" not in self.attn_mode:
                            if self.attn_mode.startswith("text_para"):
                                ts_vs = self.ts_former(q=text_vs, kv=ts_embeds_ori if self.use_raw else ts_embeds, 
                                                    kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor, 
                                                    q_expand_size=q_expand_size) # B, Nq, D
                            elif self.attn_mode.startswith("text_casc"):
                                ts_vs = self.ts_former(q=img_vs, kv=ts_embeds_ori if self.use_raw else ts_embeds, 
                                                    kv_num_tokens_per_sample=num_ts_tokens_in_sample_tensor) # B, Nq, D
                            else:
                                raise ValueError("Attention mode not valid!")
                
                if self.text_first:
                    assert not self.prepend_ts
                    if self.attn_mode.endswith("_dual_nores"):
                        assert not (self.del_ts or self.del_img)
                        ts_as_q_vs = self.ts_as_q_attention(q=ts_vs, kv=img_vs)
                        img_as_q_vs = self.img_as_q_attention(q=img_vs, kv=ts_vs)
                        ts_vs = img_as_q_vs
                        img_vs = ts_as_q_vs
                    elif self.attn_mode.endswith("_dual"):
                        assert not (self.del_ts or self.del_img)
                        ts_as_q_vs = self.ts_as_q_attention(q=ts_vs, kv=img_vs)
                        img_as_q_vs = self.img_as_q_attention(q=img_vs, kv=ts_vs)
                        ts_vs = ts_vs + img_as_q_vs
                        img_vs = img_vs + ts_as_q_vs
                    assert not self.attn_mode.endswith("_d&p")
                                        
                if self.prepend_ts:
                    if ts_vs is not None:
                        if not self.prepend_param["no_ts"]:
                            prepended_ts_embeds = self.prepend_tokens(ts_embeds, ts_vs, num_ts_tokens_in_sample_tensor)
                        else:
                            prepended_ts_embeds = ts_embeds
                    else:
                        prepended_ts_embeds = None
                    if not self.prepend_param["no_img"]:
                        prepended_img_embeds = self.prepend_tokens(img_embeds, img_vs, num_img_tokens_in_sample_tensor)
                    else:
                        prepended_img_embeds = img_embeds
                    aligned_ts_embeds, aligned_img_embeds = prepended_ts_embeds, prepended_img_embeds
                else:
                    aligned_ts_embeds, aligned_img_embeds = ts_vs.flatten(0, 1) if ts_vs is not None else None, img_vs.flatten(0, 1)
            
        else:
            raise ValueError("Attention mode not valid!")
        
        return aligned_ts_embeds, aligned_img_embeds, aligned_prefix_embeds, loss_dict

    def contrastive_alignment(self, ts_embeds, image_embeds, ts_thw, ts_pad_cnt, image_grid_thw, patch_stat_embeds, patch_stat_thw, disent_inputs, decomp_ts_embeds=None):
        
        batch_size = ts_thw.shape[0]
        num_ts_tokens_in_sample_tensor = ts_thw
        num_img_tokens_in_sample_tensor = torch.tensor([e.prod() // (self.imgae_merge_size ** 2) for e in image_grid_thw]).long().to(image_grid_thw.device)
        assert num_img_tokens_in_sample_tensor.shape[0] == batch_size
        
        def local_splitting(embeds, num_tokens_in_sample):
            local_features = []
            start_idx = 0
            for num_tokens in num_tokens_in_sample:
                end_idx = start_idx + num_tokens
                sample_embeds = embeds[start_idx:end_idx]
                local_features.append(sample_embeds)
                start_idx = end_idx
            return local_features
        
        def get_contrastive_loss(ts_samples, img_samples, temperature=0.05, subseq_length=None, eps=None, use_cpc_loss=False):
            
            if use_cpc_loss:
                loss_cpc_ts2img, loss_cpc_img2ts = get_bidirectional_cpc_loss(ts_samples, img_samples, 
                                                                              temperature=temperature, eps=eps)
                return (loss_cpc_ts2img + loss_cpc_img2ts) / 2, 0.
            
            if subseq_length is not None:
                seq_len = ts_samples.shape[0]
                num_subseq = seq_len // subseq_length
                ts_samples = ts_samples[-num_subseq*subseq_length:, ].reshape(num_subseq, subseq_length, -1).mean(dim=1)
                img_samples = img_samples[-num_subseq*subseq_length:, ].reshape(num_subseq, subseq_length, -1).mean(dim=1)
            
            batch_size = ts_samples.shape[0]
            assert ts_samples.shape[0] == img_samples.shape[0]
            if eps is not None:
                ts_samples = F.normalize(ts_samples, p=2, dim=-1, eps=eps)
                img_samples = F.normalize(img_samples, p=2, dim=-1, eps=eps)
            else:
                ts_samples = F.normalize(ts_samples, p=2, dim=-1)
                img_samples = F.normalize(img_samples, p=2, dim=-1)
            ts_logits = torch.matmul(ts_samples, img_samples.t()) / temperature  # [batch_size, batch_size]
            # img_logits = ts_logits.t()
            
            # pos-neg determination: the feature of the same idx is the positive one, while others are negative
            labels = torch.arange(batch_size, device=ts_samples.device)
            ts_loss = F.cross_entropy(ts_logits, labels)
            # img_loss = F.cross_entropy(img_logits, labels)
             
            return ts_loss, 0.
        
        def get_reverse_contrastive_loss(ts_samples, img_samples, temperature=0.05, subseq_length=None, method="negative_cosine"):
            if subseq_length is not None:
                seq_len = ts_samples.shape[0]
                num_subseq = seq_len // subseq_length
                ts_samples = ts_samples[-num_subseq*subseq_length:, ].reshape(num_subseq, subseq_length, -1).mean(dim=1)
                img_samples = img_samples[-num_subseq*subseq_length:, ].reshape(num_subseq, subseq_length, -1).mean(dim=1)
            
            batch_size = ts_samples.shape[0]
            assert ts_samples.shape[0] == img_samples.shape[0]
            ts_samples = F.normalize(ts_samples, p=2, dim=-1)
            img_samples = F.normalize(img_samples, p=2, dim=-1)
            similarity_matrix = torch.matmul(ts_samples, img_samples.t()) / temperature
            
            pos_similarity = similarity_matrix.diag()
            pos_loss = -torch.log(1 - pos_similarity.sigmoid() + 1e-8).mean()
            mask = ~torch.eye(batch_size, device=ts_samples.device, dtype=torch.bool)
            neg_similarities = similarity_matrix[mask].reshape(batch_size, batch_size-1)
            neg_loss = torch.exp(neg_similarities).mean(dim=1).mean()
            
            reverse_loss = pos_loss + 0.1 * neg_loss
            
            return reverse_loss        

        def get_cpc_loss(ts_samples, img_samples, lookahead=[1, 2, 3], temperature=0.05, eps=None):
            """
            Contrastive Predictive Coding (CPC) loss
            ts_samples: 文本模态特征作为上下文 [batch_size, seq_len, hidden_dim] 或 [seq_len, hidden_dim]
            img_samples: 图像模态特征作为目标 [batch_size, seq_len, hidden_dim] 或 [seq_len, hidden_dim]
            lookahead: 预测未来多少步
            """

            # 确保输入是3D [batch_size, seq_len, hidden_dim]
            if len(ts_samples.shape) == 2:
                ts_samples = ts_samples.unsqueeze(0)  # [1, seq_len, hidden_dim]
                img_samples = img_samples.unsqueeze(0)
            
            batch_size, seq_len, hidden_dim = ts_samples.shape
            
            # 归一化
            if eps is not None:
                ts_samples = F.normalize(ts_samples, p=2, dim=-1, eps=eps)
                img_samples = F.normalize(img_samples, p=2, dim=-1, eps=eps)
            else:
                ts_samples = F.normalize(ts_samples, p=2, dim=-1)
                img_samples = F.normalize(img_samples, p=2, dim=-1)
            
            # 处理lookahead参数
            if isinstance(lookahead, int):
                lookaheads = [lookahead]
            else:
                lookaheads = lookahead
        
            ts_contexts = []
            cumulative_sum = torch.zeros_like(ts_samples[:, 0, :])  # [batch_size, hidden_dim]
            for t in range(seq_len):
                cumulative_sum = cumulative_sum + ts_samples[:, t, :]
                ts_contexts.append(cumulative_sum / (t + 1))  # 平均表示
            
            ts_contexts = torch.stack(ts_contexts, dim=1)  # [batch_size, seq_len, hidden_dim]
            cpc_losses = []
            for k in lookaheads:
                valid_steps = seq_len - k
                if valid_steps <= 0:
                    continue   
                contexts = ts_contexts[:, :valid_steps, :]  # [batch_size, valid_steps, hidden_dim]
                future_targets = img_samples[:, k:k+valid_steps, :]  # [batch_size, valid_steps, hidden_dim]
                contexts_flat = contexts.reshape(-1, hidden_dim)  # [batch_size * valid_steps, hidden_dim]
                future_targets_flat = future_targets.reshape(-1, hidden_dim)  # [batch_size * valid_steps, hidden_dim]
                logits = torch.matmul(contexts_flat, future_targets_flat.t()) / temperature  # [batch_size*valid_steps, batch_size*valid_steps]
                labels = torch.arange(batch_size * valid_steps, device=ts_samples.device)
                loss = F.cross_entropy(logits, labels)
                cpc_losses.append(loss)
            if not cpc_losses:
                raise ValueError
            cpc_loss = torch.stack(cpc_losses).mean()
            return cpc_loss

        def get_bidirectional_cpc_loss(ts_samples, img_samples, lookahead=1, temperature=0.05, eps=None):
            """
            双向CPC损失: 文本预测图像 + 图像预测文本
            """
            cpc_ts2img = get_cpc_loss(ts_samples, img_samples, lookahead, temperature, eps) 
            cpc_img2ts = get_cpc_loss(img_samples, ts_samples, lookahead, temperature, eps)
            
            return cpc_ts2img, cpc_img2ts
        
        def cauchy_schwarz_divergence_euc(x, y, sigma=1.0, scale_factor=1.):

            M = x.shape[0]
            N = y.shape[0]
            
            # 计算x内部的核矩阵
            x_norm = torch.sum(x**2, dim=1, keepdim=True)
            x_dists = x_norm + x_norm.t() - 2.0 * torch.mm(x, x.t())
            k_xx = torch.exp(-x_dists / (2 * sigma**2) * scale_factor)
            
            # 计算y内部的核矩阵
            y_norm = torch.sum(y**2, dim=1, keepdim=True)
            y_dists = y_norm + y_norm.t() - 2.0 * torch.mm(y, y.t())
            k_yy = torch.exp(-y_dists / (2 * sigma**2) * scale_factor)
            
            # 计算x和y之间的核矩阵
            xy_dists = x_norm + y_norm.t() - 2.0 * torch.mm(x, y.t())
            k_xy = torch.exp(-xy_dists / (2 * sigma**2) * scale_factor)
            # print(f"### {x_dists.max()} {y_dists.max()} {xy_dists.max()}")
            
            # 计算Cauchy-Schwarz divergence
            term1 = torch.log(torch.mean(k_xx) + 1e-8)
            term2 = torch.log(torch.mean(k_yy) + 1e-8)
            term3 = torch.log(torch.mean(k_xy) + 1e-8)
            
            cs_div = term1 + term2 - 2 * term3
            
            return cs_div
        
        def cauchy_schwarz_divergence_cos(x, y, temperature=0.5):
            M = x.shape[0]
            N = y.shape[0]
            
            # 使用余弦相似度作为核函数
            # 由于输入已经归一化，点积就是余弦相似度
            k_xx = torch.exp(torch.mm(x, x.t()) / temperature)  # [M, M]
            k_yy = torch.exp(torch.mm(y, y.t()) / temperature)  # [N, N] 
            k_xy = torch.exp(torch.mm(x, y.t()) / temperature)  # [M, N]
            
            # 计算Cauchy-Schwarz divergence
            term1 = torch.log(torch.mean(k_xx) + 1e-8)
            term2 = torch.log(torch.mean(k_yy) + 1e-8)
            term3 = torch.log(torch.mean(k_xy) + 1e-8)
            
            cs_div = term1 + term2 - 2 * term3
            
            return cs_div

        loss_dict = {}
        local_ts_embeds = local_splitting(ts_embeds, num_ts_tokens_in_sample_tensor)
        if disent_inputs is not None and self.disentangle_param["cl"]["use_cl"]:
            (ts_embeds_homo, ts_embeds_hetero), (img_embeds_homo, img_embeds_hetero), _ = disent_inputs
            if self.disentangle_param["cl"]["homo_cl"] and not (self.disentangle_param["use_quant"] and self.disentangle_param["use_vqlib"] and self.disentangle_param["vqlib_param"]["code_same"]):
                local_ts_homo_embeds = local_splitting(ts_embeds_homo, num_ts_tokens_in_sample_tensor)
                local_img_homo_embeds = local_splitting(img_embeds_homo, num_img_tokens_in_sample_tensor)
                local_ts_homo_loss_list = []
                for i in range(batch_size):
                    ts_homo_loss, _ = get_contrastive_loss(local_ts_homo_embeds[i], local_img_homo_embeds[i], eps=1e-6, 
                                                           use_cpc_loss=self.disentangle_param["use_homo_cpc"])
                    local_ts_homo_loss_list.append(ts_homo_loss)
                local_ts_homo_loss = torch.stack(local_ts_homo_loss_list).mean()
                loss_dict.update({"cl_homo_ts": [local_ts_homo_loss, self.cl_loss["ts"] * self.disentangle_param["loss"]["homo_factor"]]})
            
            if self.disentangle_param["cl"]["hetero_cl"]:
                local_ts_hetero_embeds = local_splitting(ts_embeds_hetero, num_ts_tokens_in_sample_tensor)
                local_img_hetero_embeds = local_splitting(img_embeds_hetero, num_img_tokens_in_sample_tensor)
                if self.disentangle_param["cl"]["hetero_uniform"]:
                    local_ts_hetero_loss_list = []
                    for i in range(batch_size):
                        ts_samples = local_ts_hetero_embeds[i]
                        img_samples = local_img_hetero_embeds[i]
                        ts_samples = F.normalize(ts_samples, p=2, dim=-1)
                        img_samples = F.normalize(img_samples, p=2, dim=-1)
                        rev_loss = get_reverse_contrastive_loss(ts_samples, img_samples)
                        local_ts_hetero_loss_list.append(rev_loss)
                    local_ts_hetero_loss = torch.stack(local_ts_hetero_loss_list).mean()
                    hetero_weight = self.cl_loss["uniform"]
                elif self.disentangle_param["cl"]["hetero_dist"]:
                    local_ts_hetero_loss_list = []
                    for i in range(batch_size):
                        ts_samples = local_ts_hetero_embeds[i]
                        img_samples = local_img_hetero_embeds[i]
                        if self.cl_param["dist_type"] == "cos":
                            ts_samples = F.normalize(ts_samples, p=2, dim=-1)
                            img_samples = F.normalize(img_samples, p=2, dim=-1)
                            cs_div = cauchy_schwarz_divergence_cos(ts_samples, img_samples)
                        elif self.cl_param["dist_type"] == "euc":
                            ts_samples = F.normalize(ts_samples, p=2, dim=-1)
                            img_samples = F.normalize(img_samples, p=2, dim=-1)
                            cs_div = cauchy_schwarz_divergence_euc(ts_samples, img_samples)
                        elif self.cl_param["dist_type"] == "euc_raw":
                            cs_div = cauchy_schwarz_divergence_euc(ts_samples, img_samples, scale_factor=0.001)
                        local_ts_hetero_loss_list.append(cs_div)
                    local_ts_hetero_loss = torch.stack(local_ts_hetero_loss_list).mean()
                    hetero_weight = self.cl_loss["dist"]
                else:
                    local_ts_hetero_loss_list = []
                    for i in range(batch_size):
                        ts_hetero_loss, _ = get_contrastive_loss(local_ts_hetero_embeds[i], local_img_hetero_embeds[i])
                        local_ts_hetero_loss_list.append(ts_hetero_loss)
                    local_ts_hetero_loss = torch.stack(local_ts_hetero_loss_list).mean()
                    hetero_weight = self.cl_loss["ts"] * 0.1
                loss_dict.update({"cl_hetero_ts": [local_ts_hetero_loss, hetero_weight]})

        if not self.cl_param["disable_ori"]:
            if not (disent_inputs is not None and self.disentangle_param["cl"]["use_cl"] and self.disentangle_param["cl"]["no_ori"]):
                local_img_embeds = local_splitting(image_embeds.detach(), num_img_tokens_in_sample_tensor)
                local_ts_loss_list, local_img_loss_list = [], []
                for i in range(batch_size):
                    ts_loss, img_loss = get_contrastive_loss(local_ts_embeds[i], local_img_embeds[i], 
                                                             use_cpc_loss=self.disentangle_param["use_ori_cpc"])
                    local_ts_loss_list.append(ts_loss)
                    local_img_loss_list.append(img_loss)
                local_ts_loss = torch.stack(local_ts_loss_list).mean()
                # local_img_loss = torch.stack(local_img_loss_list).mean()
                loss_dict.update({
                    "cl_ts": [local_ts_loss, self.cl_loss["ts"]], 
                    # "cl_img": [local_img_loss, self.cl_loss["ts"]]
                })
            
            if self.cl_param["dist"]:
                local_dist_loss_list = []
                for i in range(batch_size):
                    ts_samples = local_ts_embeds[i]
                    img_samples = local_img_embeds[i]
                    ts_samples = F.normalize(ts_samples, p=2, dim=-1)
                    img_samples = F.normalize(img_samples, p=2, dim=-1)
                    if self.cl_param["dist_type"] == "cos":
                        cs_div = cauchy_schwarz_divergence_cos(ts_samples, img_samples)
                    elif self.cl_param["dist_type"] == "euc":
                        cs_div = cauchy_schwarz_divergence_euc(ts_samples, img_samples)
                    local_dist_loss_list.append(cs_div)
                local_dist_loss = torch.stack(local_dist_loss_list).mean()
                loss_dict.update({"cl_dist": [local_dist_loss, self.cl_loss["dist"]]})           
            if self.cl_param["series"]:
                local_ts_series_loss_list = []
                for i in range(batch_size):
                    ts_series_loss, _ = get_contrastive_loss(local_ts_embeds[i], local_img_embeds[i], subseq_length=4, 
                                                             use_cpc_loss=self.disentangle_param["use_ori_cpc"])
                    local_ts_series_loss_list.append(ts_series_loss)
                local_ts_series_loss = torch.stack(local_ts_series_loss_list).mean()
                loss_dict.update({"cl_ts_series": [local_ts_series_loss, self.cl_loss["series"]]})
            if self.cl_param["global"]:
                pass
            if self.cl_param["stat"]:
                assert self.attn_mode.startswith("text")
                assert patch_stat_embeds is not None and patch_stat_thw.shape[0] == ts_thw.sum()
                if self.cl_param["stat_detach"]:
                    patch_stat_embeds = patch_stat_embeds.detach()
                if not self.cl_param["no_stat_enc"]:
                    patch_stat_embeds = self.text_encoder(patch_stat_embeds, patch_stat_thw)  
                    patch_stat_embeds = self.text_pooling(patch_stat_embeds.detach(), patch_stat_thw)
                else:
                    patch_stat_embeds = self.text_pooling(patch_stat_embeds, patch_stat_thw)
                assert patch_stat_embeds.shape == ts_embeds.shape
                local_stat_embeds = local_splitting(patch_stat_embeds, num_ts_tokens_in_sample_tensor)
                local_ts_stat_loss_list = []
                for i in range(batch_size):
                    ts_stat_loss, _ = get_contrastive_loss(local_ts_embeds[i], local_stat_embeds[i], 
                                                           use_cpc_loss=self.disentangle_param["use_ori_cpc"])
                    local_ts_stat_loss_list.append(ts_stat_loss)
                local_ts_stat_loss = torch.stack(local_ts_stat_loss_list).mean()
                loss_dict.update({"cl_ts_stat": [local_ts_stat_loss, self.cl_loss["stat"]]})
            
        return loss_dict

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_rope_index(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the 3D rope index based on image and video's temporal, height and width in LLM.

        Explanation:
            Each embedding sequence contains vision embedding and text embedding or just contains text embedding.

            For pure text embedding sequence, the rotary position embedding has no difference with modern LLMs.
            Examples:
                input_ids: [T T T T T], here T is for text.
                temporal position_ids: [0, 1, 2, 3, 4]
                height position_ids: [0, 1, 2, 3, 4]
                width position_ids: [0, 1, 2, 3, 4]

            For vision and text embedding sequence, we calculate 3D rotary position embedding for vision part
            and 1D rotary position embedding for text part.
            Examples:
                Temporal (Time): 3 patches, representing different segments of the video in time.
                Height: 2 patches, dividing each frame vertically.
                Width: 2 patches, dividing each frame horizontally.
                We also have some important parameters:
                fps (Frames Per Second): The video's frame rate, set to 1. This means one frame is processed each second.
                tokens_per_second: This is a crucial parameter. It dictates how many "time-steps" or "temporal tokens" are conceptually packed into a one-second interval of the video. In this case, we have 25 tokens per second. So each second of the video will be represented with 25 separate time points. It essentially defines the temporal granularity.
                temporal_patch_size: The number of frames that compose one temporal patch. Here, it's 2 frames.
                interval: The step size for the temporal position IDs, calculated as tokens_per_second * temporal_patch_size / fps. In this case, 25 * 2 / 1 = 50. This means that each temporal patch will be have a difference of 50 in the temporal position IDs.
                input_ids: [V V V V V V V V V V V V T T T T T], here V is for vision.
                vision temporal position_ids: [0, 0, 0, 0, 50, 50, 50, 50, 100, 100, 100, 100]
                vision height position_ids: [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
                vision width position_ids: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
                text temporal position_ids: [101, 102, 103, 104, 105]
                text height position_ids: [101, 102, 103, 104, 105]
                text width position_ids: [101, 102, 103, 104, 105]
                Here we calculate the text start position_ids as the max vision position_ids plus 1.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
                it.
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
            second_per_grid_ts (`torch.Tensor` of shape `(num_videos)`, *optional*):
                The time interval (in seconds) for each grid along the temporal dimension in the 3D position IDs.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

        Returns:
            position_ids (`torch.LongTensor` of shape `(3, batch_size, sequence_length)`)
            mrope_position_deltas (`torch.Tensor` of shape `(batch_size)`)
        """
        
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id
        mrope_position_deltas = []
        if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            total_input_ids = input_ids
            if attention_mask is None:
                attention_mask = torch.ones_like(total_input_ids)
            position_ids = torch.ones(
                3,
                input_ids.shape[0],
                input_ids.shape[1],
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            image_index, video_index = 0, 0
            attention_mask = attention_mask.to(total_input_ids.device)
            for i, input_ids in enumerate(total_input_ids):
                input_ids = input_ids[attention_mask[i] == 1]
                image_nums, video_nums = 0, 0
                vision_start_indices = torch.argwhere(input_ids == vision_start_token_id).squeeze(1)
                vision_tokens = input_ids[vision_start_indices + 1]
                image_nums = (vision_tokens == image_token_id).sum()
                video_nums = (vision_tokens == video_token_id).sum()
                input_tokens = input_ids.tolist()
                llm_pos_ids_list: list = []
                st = 0
                remain_images, remain_videos = image_nums, video_nums
                for _ in range(image_nums + video_nums):
                    if image_token_id in input_tokens and remain_images > 0:
                        ed_image = input_tokens.index(image_token_id, st)
                    else:
                        ed_image = len(input_tokens) + 1
                    if video_token_id in input_tokens and remain_videos > 0:
                        ed_video = input_tokens.index(video_token_id, st)
                    else:
                        ed_video = len(input_tokens) + 1
                    if ed_image < ed_video:
                        t, h, w = (
                            image_grid_thw[image_index][0],
                            image_grid_thw[image_index][1],
                            image_grid_thw[image_index][2],
                        )
                        second_per_grid_t = 0
                        image_index += 1
                        remain_images -= 1
                        ed = ed_image

                    else:
                        t, h, w = (
                            video_grid_thw[video_index][0],
                            video_grid_thw[video_index][1],
                            video_grid_thw[video_index][2],
                        )
                        if second_per_grid_ts is not None:
                            second_per_grid_t = second_per_grid_ts[video_index]
                        else:
                            second_per_grid_t = 1.0
                        video_index += 1
                        remain_videos -= 1
                        ed = ed_video
                    llm_grid_t, llm_grid_h, llm_grid_w = (
                        t.item(),
                        h.item() // spatial_merge_size,
                        w.item() // spatial_merge_size,
                    )
                    text_len = ed - st

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                    range_tensor = torch.arange(llm_grid_t).view(-1, 1)
                    expanded_range = range_tensor.expand(-1, llm_grid_h * llm_grid_w)

                    ## normalize type, send to device.
                    second_per_grid_t = torch.as_tensor(
                        second_per_grid_t, dtype=range_tensor.dtype, device=range_tensor.device
                    )

                    time_tensor = expanded_range * second_per_grid_t * self.config.vision_config.tokens_per_second

                    time_tensor_long = time_tensor.long()
                    t_index = time_tensor_long.flatten()

                    h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
                    w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
                    llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
                    st = ed + llm_grid_t * llm_grid_h * llm_grid_w

                if st < len(input_tokens):
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    text_len = len(input_tokens) - st
                    llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
                position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
                mrope_position_deltas.append(llm_positions.max() + 1 - len(total_input_ids[i]))
            mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
            return position_ids, mrope_position_deltas
        else:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
                max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
                mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
            else:
                position_ids = (
                    torch.arange(input_ids.shape[1], device=input_ids.device)
                    .view(1, 1, -1)
                    .expand(3, input_ids.shape[0], -1)
                )
                mrope_position_deltas = torch.zeros(
                    [input_ids.shape[0], 1],
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                )

            return position_ids, mrope_position_deltas

    def get_video_features(
        self, pixel_values_videos: torch.FloatTensor, video_grid_thw: Optional[torch.LongTensor] = None
    ):
        """
        Encodes videos into continuous embeddings that can be forwarded to the language model.

        Args:
            pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input videos.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
        """
        pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
        video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
        return video_embeds

    def get_image_features(self, pixel_values: torch.FloatTensor, image_grid_thw: Optional[torch.LongTensor] = None):
        """
        Encodes images into continuous embeddings that can be forwarded to the language model.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input images.
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
        """
        pixel_values = pixel_values.type(self.visual.dtype)
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        if not self.no_img_proj:
            image_embeds = self.visual_proj(image_embeds)
        
        return image_embeds

    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        timeseries: Optional[torch.Tensor] = None,
        ts_thw: Optional[torch.Tensor] = None,
        ts_pad_cnt: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        query_input_ids: Optional[torch.LongTensor] = None, 
        query_thw: Optional[torch.LongTensor] = None,
        ts_stat_input_ids: Optional[torch.LongTensor] = None,
        ts_stat_thw: Optional[torch.LongTensor] = None,
        patch_stat_input_ids: Optional[torch.LongTensor] = None,
        patch_stat_thw: Optional[torch.LongTensor] = None,
        timeseries_trend: Optional[torch.LongTensor] = None,
        timeseries_season: Optional[torch.LongTensor] = None,
        timeseries_noise: Optional[torch.LongTensor] = None,
        batch_ts_cnt: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, Qwen2_5_VLModelOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        ts_img_contrast_loss = None

        loss_dict = {}
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            if timeseries is not None and pixel_values is not None:
                if not self.del_ts:
                    ts_embeds = self.ts_model(timeseries, ts_thw, ts_pad_cnt)
                    if timeseries_trend is not None:
                        ts_trend_embeds = self.ts_model(timeseries_trend, ts_thw, ts_pad_cnt)
                        ts_season_embeds = self.ts_model(timeseries_season, ts_thw, ts_pad_cnt)
                        ts_noise_embeds = self.ts_model(timeseries_noise, ts_thw, ts_pad_cnt)
                        decomp_ts_embeds=(ts_trend_embeds, ts_season_embeds, ts_noise_embeds)
                    else:
                        decomp_ts_embeds = None
                image_embeds = self.get_image_features(pixel_values, image_grid_thw)
                if self.use_disentangle and not self.disable_interact:
                    image_thw = torch.tensor([e.prod() // (self.imgae_merge_size ** 2) for e in image_grid_thw]).long().to(image_grid_thw.device)
                    (disent_ts_embeds, disent_img_embeds, disent_ts_embeds_detach, disent_img_embeds_detach), disent_loss_dict = \
                        self.modal_disentangle(modal_inputs=[ts_embeds, image_embeds], modal_thw=[ts_thw, image_thw])
                    disent_inputs_fuse = (disent_ts_embeds, disent_img_embeds, self.disentangle_param)
                    disent_inputs_cl = (disent_ts_embeds_detach if self.disentangle_param["cl"]["ts_detach"] else disent_ts_embeds, disent_img_embeds_detach, self.disentangle_param)
                    loss_dict.update(disent_loss_dict)
                else:
                    disent_inputs = None
                    disent_inputs_fuse = None
                    disent_inputs_cl = None
                if self.cl_align and self.training:
                    if self.cl_param["stat"]:
                        patch_stat_embeds = self.get_input_embeddings()(patch_stat_input_ids)
                    else:
                        patch_stat_embeds = None
                    cl_loss_dict = self.contrastive_alignment(ts_embeds, image_embeds, ts_thw, ts_pad_cnt, image_grid_thw, patch_stat_embeds, patch_stat_thw, disent_inputs_cl)
                    loss_dict.update(cl_loss_dict)
                if self.attn_align:
                    assert query_thw.shape[0] == input_ids.shape[0]
                    query_embeds = self.get_input_embeddings()(query_input_ids)
                    if self.use_ts_stat:
                        assert ts_stat_thw.shape[0] == ts_thw.shape[0]
                        ts_stat_embeds = self.get_input_embeddings()(ts_stat_input_ids)
                    else:
                        ts_stat_embeds = None
                    ts_embeds, image_embeds, prefix_embeds, attn_loss_dict = self.attention_alignment(query_embeds, ts_embeds, image_embeds, ts_thw, ts_pad_cnt, 
                                                                       image_grid_thw, query_thw, batch_ts_cnt, decomp_ts_embeds=decomp_ts_embeds, 
                                                                       ts_stat_embeds=ts_stat_embeds, ts_stat_thw=ts_stat_thw, disent_inputs=disent_inputs_fuse)
                    loss_dict.update(attn_loss_dict)
                if self.add_prompt:
                    assert prefix_embeds is not None
                    prefix_embeds = prefix_embeds.flatten(0, 1)
                    n_prefix_tokens = (input_ids == self.prompt_token_id).sum().item()
                    assert n_prefix_tokens == prefix_embeds.shape[0]
                    mask = input_ids == self.prompt_token_id
                    mask_unsqueezed = mask.unsqueeze(-1)
                    mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                    prefix_mask = mask_expanded.to(inputs_embeds.device)
                    prefix_embeds = prefix_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(prefix_mask, prefix_embeds)
                
                n_ts_tokens = (input_ids == self.config.ts_token_id).sum().item()
                if n_ts_tokens > 0 and not self.del_ts:
                    assert n_ts_tokens == ts_embeds.shape[0]
                    # if n_ts_tokens != ts_embeds.shape[0]:
                    #     assert input_ids.shape[-1] >= 10000
                    #     assert n_ts_tokens < ts_embeds.shape[0]
                    #     ts_embeds = ts_embeds[:n_ts_tokens]
                    mask = input_ids == self.config.ts_token_id
                    mask_unsqueezed = mask.unsqueeze(-1)
                    mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                    ts_mask = mask_expanded.to(inputs_embeds.device)
                    ts_embeds = ts_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(ts_mask, ts_embeds)

                n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                if n_image_tokens > 0 and not self.del_img:
                    assert n_image_tokens == image_embeds.shape[0]
                    # if n_image_tokens != image_embeds.shape[0]:
                    #     assert input_ids.shape[-1] >= 10000
                    #     assert n_image_tokens < image_embeds.shape[0]
                    #     image_embeds = image_embeds[:n_image_tokens]
                    mask = input_ids == self.config.image_token_id
                    mask_unsqueezed = mask.unsqueeze(-1)
                    mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                    image_mask = mask_expanded.to(inputs_embeds.device)
                    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            
            assert pixel_values_videos is None

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # if we get 4D attention mask we cannot calculate rope deltas anymore. TODO @raushan fixme
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            # calculate RoPE index once per generation in the pre-fill stage only
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    second_per_grid_ts,
                    attention_mask,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
        )

        output = Qwen2_5_VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
            extra_loss_dict=loss_dict
        )
        return output if return_dict else output.to_tuple()


@dataclass
class Qwen2_5_VLCausalLMOutputWithPast(ModelOutput):
    """
    Base class for Qwen2_5_VL causal language model (or autoregressive) outputs.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

            Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[List[torch.FloatTensor]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None


class Qwen2_5_VL_TSForConditionalGeneration(Qwen2_5_VLPreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {
        "^visual": "model.visual",
        r"^model(?!\.(language_model|visual|ts_model|visual_proj|ts_projection|img_projection|ts_proj_norm|img_proj_norm|ts_as_q_attention|img_as_q_attention|text_former|image_former|ts_former|text_encoder|text_proto_encoder|proto_fuse_layer|image_pattern_extraction|numerical_pattern_fusion|img_as_q_attention_2|adaptive_addition|text_pooling|modal_disentangle|text_pooler))": "model.language_model",
    }
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2_5_VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)

        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    # Make modules available throught conditional class for BC
    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        timeseries: Optional[torch.Tensor] = None,
        ts_thw: Optional[torch.Tensor] = None,
        ts_pad_cnt: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        query_input_ids: Optional[torch.LongTensor] = None, 
        query_thw: Optional[torch.LongTensor] = None,
        ts_stat_input_ids: Optional[torch.LongTensor] = None,
        ts_stat_thw: Optional[torch.LongTensor] = None,
        patch_stat_input_ids: Optional[torch.LongTensor] = None,
        patch_stat_thw: Optional[torch.LongTensor] = None,
        timeseries_trend: Optional[torch.LongTensor] = None,
        timeseries_season: Optional[torch.LongTensor] = None,
        timeseries_noise: Optional[torch.LongTensor] = None,
        batch_ts_cnt: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        pixel_values_videos (`torch.FloatTensor` of shape `(seq_length, num_channels * temporal_size * image_size * image_size)):
            The tensors corresponding to the input videos. Pixel values can be obtained using
            [`AutoImageProcessor`]. See [`Qwen2_5_VLImageProcessor.__call__`] for details. [`Qwen2_5_VLProcessor`] uses
            [`Qwen2_5_VLImageProcessor`] for processing videos.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        second_per_grid_ts (`torch.Tensor` of shape `(num_videos)`, *optional*):
            The time interval (in seconds) for each grid along the temporal dimension in the 3D position IDs.

        Example:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        >>> model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

        >>> messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "What is shown in this image?"},
                ],
            },
        ]
        >>> url = "https://www.ilankelman.org/stopsigns/australia.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        >>> inputs = processor(text=[text], images=[image], vision_infos=[vision_infos])

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "The image shows a street scene with a red stop sign in the foreground. In the background, there is a large red gate with Chinese characters ..."
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            timeseries=timeseries,
            ts_thw=ts_thw,
            ts_pad_cnt=ts_pad_cnt,
            image_grid_thw=image_grid_thw,
            query_input_ids=query_input_ids, 
            query_thw=query_thw,
            ts_stat_input_ids=ts_stat_input_ids,
            ts_stat_thw=ts_stat_thw,
            patch_stat_input_ids=patch_stat_input_ids,
            patch_stat_thw=patch_stat_thw,
            timeseries_trend=timeseries_trend,
            timeseries_season=timeseries_season,
            timeseries_noise=timeseries_noise,
            batch_ts_cnt=batch_ts_cnt,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        extra_loss_dict = outputs.extra_loss_dict

        loss = None
        extra_info = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
            extra_info = f"main({loss.item():.2e}) / "
        if len(extra_loss_dict) > 0:
            extra_loss = 0.
            for k, v in extra_loss_dict.items():
                if torch.isnan(v[0]).any() or torch.isinf(v[0]).any():
                    print(f"\033[33m@@@{k}-{v[0]}\033[0m")
                    exit(-1)
                extra_loss += v[0] * v[1]
                extra_info += f"{k}({v[0].item():.2e}-{v[0].item() * v[1]:.2e}) / "
            # try:
            #     assert not (torch.isnan(extra_loss).any() or torch.isinf(extra_loss).any())
            # except:
            #     print(f"\033[32m@@@{extra_info}\033[0m")
            #     raise ValueError
            loss += extra_loss * self.model.config.align["extra_loss_factor"]
            extra_info += f"total({loss.item():.2e})"
        # print(f"\033[36m{extra_info}\033[0m")
        # exit(-1)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2_5_VLCausalLMOutputWithPast(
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
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        timeseries=None,
        ts_thw=None,
        ts_pad_cnt=None,
        image_grid_thw=None,
        query_input_ids=None, 
        query_thw=None,
        ts_stat_input_ids=None,
        ts_stat_thw=None,
        patch_stat_input_ids=None,
        patch_stat_thw=None,
        timeseries_trend=None,
        timeseries_season=None,
        timeseries_noise=None,
        batch_ts_cnt=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            timeseries=timeseries,
            ts_thw=ts_thw,
            ts_pad_cnt=ts_pad_cnt,
            image_grid_thw=image_grid_thw,
            query_input_ids=query_input_ids, 
            query_thw=query_thw,
            ts_stat_input_ids=ts_stat_input_ids,
            ts_stat_thw=ts_stat_thw,
            patch_stat_input_ids=patch_stat_input_ids,
            patch_stat_thw=patch_stat_thw,
            timeseries_trend=timeseries_trend,
            timeseries_season=timeseries_season,
            timeseries_noise=timeseries_noise,
            batch_ts_cnt=batch_ts_cnt,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            use_cache=use_cache,
            **kwargs,
        )

        # Qwen2-5-VL position_ids are prepareed with rope_deltas in forward
        model_inputs["position_ids"] = None

        if cache_position[0] != 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None
            model_inputs["timeseries"] = None

        return model_inputs

    def _get_image_nums_and_video_nums(
        self,
        input_ids: Optional[torch.LongTensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
        These parameters are not passed through the processor to avoid unpredictable impacts from interface modifications.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary.

        Returns:
            image_nums (`torch.LongTensor` of shape `(batch_size, num_images_sample)`)
            video_nums (`torch.LongTensor` of shape `(batch_size, num_videos_sample)`)
        """
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id

        vision_start_mask = input_ids == vision_start_token_id
        vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
        image_mask = input_ids == image_token_id
        video_mask = input_ids == video_token_id
        image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)

        return image_nums, video_nums

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: Optional[torch.LongTensor] = None,
        **model_kwargs,
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        # Overwritten -- Support for expanding tensors without a batch size dimension
        # e.g., pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, second_per_grid_t
        # pixel_values.shape[0] is sum(seqlen_images for samples)
        # image_grid_thw.shape[0] is sum(num_images for samples)

        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts"]
        
        raise ValueError("time series modality not implemented yet!")

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(input_ids)

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat([sample.repeat(*repeat_args) for sample in samples], dim=0)
                return result

            for key in dict_to_expand:
                if key == "pixel_values":
                    # split images into samples
                    samples = torch.split(image_grid_thw, list(image_nums))
                    # compute the sequence length of images for each sample
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "image_grid_thw":
                    # get the num of images for each sample
                    lengths = list(image_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "pixel_values_videos":
                    samples = torch.split(video_grid_thw, list(video_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "video_grid_thw":
                    lengths = list(video_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "second_per_grid_ts":
                    if not isinstance(dict_to_expand[key], list):
                        raise TypeError(
                            f"Expected value for key '{key}' to be a list, but got {type(dict_to_expand[key])} instead."
                        )
                    tensor = torch.tensor(dict_to_expand[key])
                    lengths = list(video_nums)
                    tensor = _repeat_interleave_samples(tensor, lengths=lengths, repeat_times=expand_size)
                    dict_to_expand[key] = tensor.tolist()
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                if (
                    key != "cache_position"
                    and dict_to_expand[key] is not None
                    and isinstance(dict_to_expand[key], torch.Tensor)
                    and key not in visual_keys
                ):
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        # input_ids is required for expanding visual inputs
        # If input_ids is unavailable, visual inputs will not be used; therefore, there is no need to expand visual inputs.
        if input_ids is not None and input_ids.numel() != 0:
            model_kwargs = _expand_dict_for_generation_visual(model_kwargs)

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs

    @staticmethod
    def _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        cache_position: torch.Tensor,
        batch_size: int,
        **kwargs,
    ):
        """
        Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
        `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

        Args:
            attention_mask (`torch.Tensor`):
                A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape
                `(batch_size, 1, query_length, key_value_length)`.
            sequence_length (`int`):
                The sequence length being processed.
            target_length (`int`):
                The target length: when generating with static cache, the mask should be as long as the static cache,
                to account for the 0 padding, the part of the cache that is not filled yet.
            dtype (`torch.dtype`):
                The dtype to use for the 4D attention mask.
            cache_position (`torch.Tensor`):
                Indices depicting the position of the input sequence tokens in the sequence.
            batch_size (`torch.Tensor`):
                Batch size.
        """
        if attention_mask is not None and attention_mask.dim() == 4:
            # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
            causal_mask = attention_mask
        else:
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=cache_position.device
            )
            if sequence_length != 1:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(
                    causal_mask.device
                )
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )

        return causal_mask
