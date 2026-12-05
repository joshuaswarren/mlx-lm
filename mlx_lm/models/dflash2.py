# Copyright © 2026 Joshua Warren / mlx-lm contributors.
#
# DFlash 2 block-diffusion draft model, ported from mlx-vlm's
# speculative/drafters/{qwen3_dflash,dflash2} reference (pinned at
# Neywa-Labs/mlx-vlm@36494b4). Pure-mx so it runs on every backend
# fast::metal_kernel supports and everywhere it does not.

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from .activations import swiglu
from .base import BaseModelArgs, create_causal_mask
from .cache import KVCache, RotatingKVCache
from .rope_utils import initialize_rope


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "dflash2"
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    rope_theta: float = 10000000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    rope_is_neox_style: bool = True
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    block_size: int = 16
    mask_token_id: int = 248070
    target_layer_ids: List[int] = field(default_factory=lambda: [1, 8, 15, 22, 29])
    num_target_layers: int = 32
    layer_types: List[str] = field(default_factory=list)
    sliding_window: Optional[int] = None
    sliding_window_non_causal: bool = False
    final_logit_softcapping: Optional[float] = None
    runtime_block_size: Optional[int] = None
    draft_window_size: Optional[int] = None
    is_causal: Optional[bool] = None
    attention_sink_bias: bool = False
    hidden_act: str = "silu"
    input_embedding_scale: float = 1.0
    output_multiplier: float = 1.0
    conv_kernel_size: int = 0
    conv_group_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0
    no_rope_layers: List[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, params):
        flat = dict(params)
        dflash_cfg = flat.pop("dflash_config", None) or {}
        for key in (
            "mask_token_id",
            "target_layer_ids",
            "num_target_layers",
            "runtime_block_size",
            "draft_window_size",
            "attention_sink_bias",
        ):
            if key in dflash_cfg:
                flat[key] = dflash_cfg[key]
        if "causal" in dflash_cfg:
            flat["is_causal"] = bool(dflash_cfg["causal"])
        elif "dflash_query_causal" in flat:
            flat["is_causal"] = bool(flat.pop("dflash_query_causal"))
        # Checkpoints ship num_target_layers as null when it only restates
        # the target's layer count (RadixArk/Qwen4-35B-A3B-Dflash2).
        if not flat.get("num_target_layers"):
            ids = flat.get("target_layer_ids") or []
            flat["num_target_layers"] = (max(ids) + 1) if ids else 1
        return super().from_dict(flat)

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = ["full_attention"] * self.num_hidden_layers


class BufferedRotatingKVCache(RotatingKVCache):
    """Temporal sliding-window cache with rollback slack for speculative blocks.

    Port of mlx-vlm `models.cache.BufferedRotatingKVCache`: the buffer holds
    max_size + buffer_size slots in temporal order so a rejected draft block
    is trimmed off the tail instead of forcing a window rewrite.
    """

    def __init__(self, max_size: int, keep: int = 0, buffer_size: int = 64):
        super().__init__(max_size=max_size, keep=keep)
        self.buffer_size = max(0, int(buffer_size))
        self.start_position = 0

    @classmethod
    def from_cache(
        cls, other: RotatingKVCache, buffer_size: int = 64
    ) -> "BufferedRotatingKVCache":
        cache = cls(other.max_size, other.keep, buffer_size=buffer_size)
        cache.offset = int(other.offset)
        if other.keys is None:
            return cache

        keys = other._temporal_order(other.keys)
        values = other._temporal_order(other.values)
        keep = min(int(keys.shape[2]), other.max_size)
        keys = keys[..., -keep:, :]
        values = values[..., -keep:, :]

        k_shape = (*keys.shape[:2], max(keep, 1), keys.shape[-1])
        v_shape = (*values.shape[:2], max(keep, 1), values.shape[-1])
        cache.keys = mx.zeros(k_shape, dtype=keys.dtype)
        cache.values = mx.zeros(v_shape, dtype=values.dtype)
        cache.keys[..., :keep, :] = keys
        cache.values[..., :keep, :] = values
        cache._idx = keep
        cache.start_position = cache.offset - keep
        return cache

    def _target_size(self, incoming: int = 0) -> int:
        return self.max_size + max(self.buffer_size, incoming)

    def _capacity_for(self, needed: int) -> int:
        target = max(needed, self._target_size())
        return ((target + self.step - 1) // self.step) * self.step

    def _planned_drop(self, incoming: int) -> int:
        needed = self._idx + incoming
        target_size = self._target_size(incoming)
        if needed <= target_size:
            return 0
        target_start = max(0, self.offset - self.max_size + 1)
        return min(max(0, target_start - self.start_position), self._idx)

    def _compact(self, drop: int) -> None:
        if drop <= 0:
            return
        keep = self._idx - drop
        keys = self.keys[..., drop : self._idx, :]
        values = self.values[..., drop : self._idx, :]
        capacity = self.keys.shape[2]
        new_keys = mx.zeros((*keys.shape[:2], capacity, keys.shape[-1]), keys.dtype)
        new_values = mx.zeros(
            (*values.shape[:2], capacity, values.shape[-1]), values.dtype
        )
        new_keys[..., :keep, :] = keys
        new_values[..., :keep, :] = values
        self.keys = new_keys
        self.values = new_values
        self.start_position += drop
        self._idx = keep

    def _ensure_capacity(self, keys: mx.array, values: mx.array, needed: int) -> None:
        if self.keys is not None and needed <= self.keys.shape[2]:
            return

        capacity = self._capacity_for(needed)
        k_shape = (*keys.shape[:2], capacity, keys.shape[-1])
        v_shape = (*values.shape[:2], capacity, values.shape[-1])
        new_keys = mx.zeros(k_shape, dtype=keys.dtype)
        new_values = mx.zeros(v_shape, dtype=values.dtype)
        if self.keys is not None and self._idx > 0:
            new_keys[..., : self._idx, :] = self.keys[..., : self._idx, :]
            new_values[..., : self._idx, :] = self.values[..., : self._idx, :]
        self.keys = new_keys
        self.values = new_values

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        if self.keep:
            return super().update_and_fetch(keys, values)

        incoming = int(keys.shape[2])
        drop = self._planned_drop(incoming)
        self._compact(drop)
        needed = self._idx + incoming
        self._ensure_capacity(keys, values, needed)

        self.keys[..., self._idx : needed, :] = keys
        self.values[..., self._idx : needed, :] = values
        self._idx = needed
        self.offset += incoming
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    def trim(self, n):
        n = min(int(n), self._idx, self.offset)
        self.offset -= n
        self._idx -= n
        return n

    def is_trimmable(self):
        return True

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        if self.keep:
            return super().make_mask(
                N, window_size=window_size, return_array=return_array
            )

        window_size = window_size or self.max_size
        drop = self._planned_drop(N)
        start = self.start_position + drop
        end = self.offset + N
        key_len = end - start
        if N == 1 and key_len <= window_size and not return_array:
            return None

        q_idx = mx.arange(self.offset, end)[:, None]
        k_idx = mx.arange(start, end)[None, :]
        mask = (q_idx >= k_idx) & (q_idx < k_idx + window_size)
        if N > 1 and key_len <= window_size and not return_array:
            return "causal"
        return mask

    @property
    def state(self):
        if self.keys is None:
            return None, None
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    @state.setter
    def state(self, v):
        if v is None:
            self.keys = None
            self.values = None
            self._idx = 0
            return
        keys, values = v
        self.keys = keys
        self.values = values
        self._idx = keys.shape[2]

    @property
    def meta_state(self):
        return (
            str(self.keep),
            str(self.max_size),
            str(self.offset),
            str(self._idx),
            str(self.start_position),
            str(self.buffer_size),
        )

    @meta_state.setter
    def meta_state(self, v):
        (
            keep,
            max_size,
            offset,
            idx,
            start_position,
            buffer_size,
        ) = map(str, v)
        self.keep = int(keep)
        self.max_size = int(max_size)
        self.offset = int(offset)
        self._idx = int(idx)
        self.start_position = int(start_position)
        self.buffer_size = int(buffer_size)


def _no_rope(x, offset=0):
    return x


def _build_rope(config: ModelArgs):
    # Qwen-family checkpoints normally use split-half (NeoX) pairing. DSpark
    # checkpoints expose rope_is_neox_style explicitly; MLX calls the
    # interleaved GPT-J pairing "traditional".
    traditional = not bool(getattr(config, "rope_is_neox_style", True))
    return initialize_rope(
        dims=config.head_dim,
        base=config.rope_theta,
        traditional=traditional,
        scaling_config=config.rope_scaling,
        max_position_embeddings=config.max_position_embeddings,
    )


def _grouped_dynamic_convolve(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
) -> mx.array:
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
    output = mx.zeros_like(blocks)
    for offset in range(base.shape[0]):
        values = (
            blocks
            if offset == 0
            else mx.concatenate(
                [mx.zeros_like(blocks[:, :offset]), blocks[:, :-offset]], axis=1
            )
        )
        kernel = base[offset].reshape(1, 1, groups, group_size).astype(hidden.dtype)
        output = output + (kernel + dynamic[:, :, offset]) * values
    return output.reshape(hidden.shape)


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, group_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * groups, bias=False
        )

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        prepared = _grouped_dynamic_convolve(
            hidden,
            dynamic[..., 0, :, :],
            self.base_kernel[0],
            self.group_size,
        )
        return prepared, dynamic[..., 1, :, :]

    def finish(self, hidden: mx.array, dynamic: mx.array) -> mx.array:
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size
        )


class DFlashAttention(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        layer_types = (
            config.layer_types or ["full_attention"] * config.num_hidden_layers
        )
        self.is_sliding = layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        causal = getattr(config, "is_causal", None)
        self.is_causal = (
            self.is_sliding and not getattr(config, "sliding_window_non_causal", False)
            if causal is None
            else bool(causal)
        )
        self.attention_sink_bias = (
            mx.zeros((self.n_heads,))
            if getattr(config, "attention_sink_bias", False)
            else None
        )
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _project_kv(self, x: mx.array):
        """Project keys and values. Subclasses may share one projection."""
        return self.k_proj(x), self.v_proj(x)

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope,
        cache: KVCache,
        projected_context=None,
    ):
        B, L, _ = x.shape
        S = x_ctx.shape[1]
        if self.is_sliding:
            if self.sliding_window is None:
                raise ValueError(
                    "DFlash draft config must define sliding_window for sliding layers."
                )
            keep_ctx = self.sliding_window - 1
            if S > keep_ctx:
                skip = S - keep_ctx
                x_ctx = x_ctx[:, skip:]
                if projected_context is not None:
                    projected_context = tuple(
                        value[:, skip:] for value in projected_context
                    )
                S = x_ctx.shape[1]
                cache.offset += skip

        # Project context and proposal separately so only context KV
        # is committed to the cache.
        queries = self.q_proj(x)
        ctx_keys, ctx_values = (
            self._project_kv(x_ctx) if projected_context is None else projected_context
        )
        prop_keys, prop_values = self._project_kv(x)
        queries = self.q_norm(queries.reshape(B, L, self.n_heads, -1)).transpose(
            0, 2, 1, 3
        )
        ctx_keys = self.k_norm(ctx_keys.reshape(B, S, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        ctx_values = ctx_values.reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        prop_keys = self.k_norm(prop_keys.reshape(B, L, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        prop_values = prop_values.reshape(B, L, self.n_kv_heads, -1).transpose(
            0, 2, 1, 3
        )
        queries = rope(queries, offset=cache.offset + S)
        ctx_keys = rope(ctx_keys, offset=cache.offset)
        prop_keys = rope(prop_keys, offset=cache.offset + S)
        keys, values = cache.update_and_fetch(ctx_keys, ctx_values)
        keys = mx.concatenate([keys, prop_keys], axis=2)
        values = mx.concatenate([values, prop_values], axis=2)
        mask = (
            create_causal_mask(
                L,
                offset=keys.shape[2] - L,
                window_size=self.sliding_window,
            )
            if self.is_causal
            else None
        )
        o = mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=self.scale,
            mask=mask,
            sinks=self.attention_sink_bias,
        )
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class Qwen3MLP(nn.Module):
    """Qwen3-style gated MLP (matches mlx_lm.models.qwen3.MLP weights)."""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class DFlashDecoderLayer(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = DFlashAttention(config, layer_idx)
        self.mlp = Qwen3MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(self, x, x_ctx, rope, cache, projected_context=None):
        h = x + self.self_attn(
            self.input_layernorm(x),
            x_ctx,
            rope,
            cache,
            projected_context,
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class DFlash2DecoderLayer(DFlashDecoderLayer):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config, layer_idx)
        self.use_rope = layer_idx not in config.no_rope_layers
        self.attention_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )
        self.mlp_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )

    def __call__(self, x, x_ctx, rope, cache, projected_context=None):
        if not self.use_rope:
            rope = _no_rope
        return self._forward(
            x, lambda h: self.self_attn(h, x_ctx, rope, cache, projected_context)
        )

    def forward_batch(self, x, contexts, rope, caches, projected_contexts):
        if not self.use_rope:
            rope = _no_rope
        return self._forward(
            x,
            lambda h: mx.concatenate(
                [
                    self.self_attn(h[row : row + 1], context, rope, cache, projected)
                    for row, (context, cache, projected) in enumerate(
                        zip(contexts, caches, projected_contexts)
                    )
                ]
            ),
        )

    def _forward(self, x, attend):
        residual = x
        x, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        x = residual + self.attention_conv.finish(attend(x), kernel)
        residual = x
        x, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return residual + self.mlp_conv.finish(self.mlp(x), kernel)


class CandidateSelector(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.top_k = config.selector_top_k
        self.predecessor_codebook = nn.Embedding(
            config.vocab_size, config.selector_rank
        )
        self.successor_codebook = nn.Embedding(config.vocab_size, config.selector_rank)
        self.hidden_projection = nn.Linear(
            config.hidden_size, config.selector_rank, bias=False
        )

    def select(
        self,
        hidden: mx.array,
        logits: mx.array,
        anchor_ids: mx.array,
        sampler: Callable[[mx.array], mx.array],
    ) -> mx.array:
        candidates = mx.argpartition(logits, -self.top_k, axis=-1)[..., -self.top_k :]
        unary = mx.take_along_axis(logits, candidates, axis=-1)
        hidden = self.hidden_projection(hidden)
        predecessor = anchor_ids.reshape(-1)
        path = []
        sample_proposal = getattr(sampler, "sample_proposal", None)
        for position in range(hidden.shape[1]):
            edges = mx.sum(
                self.predecessor_codebook(predecessor)[:, None]
                * hidden[:, position, None]
                * self.successor_codebook(candidates[:, position]),
                axis=-1,
            )
            scores = unary[:, position] + edges
            selected = (
                sample_proposal(scores)
                if callable(sample_proposal)
                else mx.argmax(scores, axis=-1)
            ).reshape(-1)
            predecessor = mx.take_along_axis(
                candidates[:, position], selected[:, None], axis=-1
            )[:, 0]
            path.append(predecessor)
        return mx.stack(path, axis=1)


class Model(nn.Module):
    layer_class = DFlash2DecoderLayer
    prefer_requested_block_size = False
    dflash_initial_block_size = 3
    dflash_min_block_size = 3

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        if not self.config.layer_types:
            self.config.layer_types = ["full_attention"] * self.config.num_hidden_layers
        concat_dim = len(config.target_layer_ids) * config.hidden_size
        self.fc = nn.Linear(concat_dim, config.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [
            self.layer_class(config, i) for i in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rope = _build_rope(config)
        self.embed_tokens = None
        self.embed_scale = 1.0
        self.lm_head = None
        self.argmax_from_hidden = None
        self.candidate_selector = CandidateSelector(config)
        self._fused_context_kv_weight = None
        self.accept_lens: List[int] = []
        self.draft_lens: List[int] = []

    def validate_target_compatibility(self, target_model) -> None:
        config = self.config
        inner = getattr(target_model, "model", target_model)
        layers = getattr(inner, "layers", None)
        layer_count = len(layers) if layers is not None else None
        if layer_count is not None and config.num_target_layers != layer_count:
            raise ValueError(
                f"DFlash2 num_target_layers={config.num_target_layers} does not "
                f"match the target's {layer_count} layers."
            )
        expected = len(config.target_layer_ids) * config.hidden_size
        if self.fc.weight.shape[-1] != expected:
            raise ValueError(
                f"DFlash2 fc expects {expected} target features, got "
                f"{self.fc.weight.shape[-1]}."
            )

    def bind(self, target_model) -> "Model":
        if self.embed_tokens is None:
            if hasattr(target_model, "embed_tokens"):
                inner = target_model
            elif hasattr(target_model, "model") and hasattr(
                target_model.model, "embed_tokens"
            ):
                inner = target_model.model
            elif (
                hasattr(target_model, "language_model")
                and hasattr(target_model.language_model, "model")
                and hasattr(target_model.language_model.model, "embed_tokens")
            ):
                inner = target_model.language_model.model
            elif (
                hasattr(target_model, "language_model")
                and hasattr(target_model.language_model, "backbone")
                and hasattr(target_model.language_model.backbone, "embeddings")
            ):
                inner = target_model.language_model.backbone
            else:
                raise AttributeError(
                    f"Cannot find embed_tokens in {type(target_model).__name__}"
                )
            self.embed_tokens = (
                inner.embed_tokens
                if hasattr(inner, "embed_tokens")
                else inner.embeddings
            )
            self.embed_scale = getattr(
                self.embed_tokens, "embed_scale", getattr(inner, "embed_scale", 1.0)
            )
        lm = getattr(target_model, "language_model", target_model)
        self.lm_head = (
            getattr(target_model, "lm_head", None)
            or getattr(lm, "lm_head", None)
            or self.embed_tokens.as_linear
        )
        self.argmax_from_hidden = getattr(lm, "speculative_argmax_from_hidden", None)
        return self

    def make_cache(self) -> List[KVCache]:
        window = getattr(self.config, "draft_window_size", None)
        if window is not None and int(window) > 0:
            return [
                BufferedRotatingKVCache(max_size=int(window), buffer_size=64)
                for _ in self.layers
            ]
        caches = []
        for layer_type in self.config.layer_types:
            if layer_type == "sliding_attention":
                if self.config.sliding_window is None:
                    raise ValueError(
                        "DFlash draft config must define sliding_window for sliding layers."
                    )
                caches.append(
                    RotatingKVCache(max_size=self.config.sliding_window - 1, keep=0)
                )
            else:
                caches.append(KVCache())
        return caches

    def reset(self, target_model) -> List[KVCache]:
        self.bind(target_model)
        self.accept_lens = []
        self.draft_lens = []
        return self.make_cache()

    def draft_block(
        self,
        last_bonus,
        hidden: mx.array,
        cache: List[KVCache],
        block_size: int,
        sampler: Callable[[mx.array], mx.array],
        token_dtype: mx.Dtype = mx.int32,
    ) -> mx.array:
        proposal_length = int(block_size) - 1
        if proposal_length <= 0:
            batch = 1 if isinstance(last_bonus, int) else int(last_bonus.shape[0])
            return mx.zeros((batch, 0), dtype=token_dtype)
        anchor = (
            mx.array([last_bonus], dtype=token_dtype)
            if isinstance(last_bonus, int)
            else last_bonus.reshape(-1).astype(token_dtype)
        )
        masks = mx.full(
            (anchor.shape[0], proposal_length),
            int(self.config.mask_token_id),
            dtype=token_dtype,
        )
        draft_inputs = mx.concatenate([anchor[:, None], masks], axis=1)
        draft_hidden = self._hidden(draft_inputs, hidden, cache)[:, 1:]
        return self.candidate_selector.select(
            draft_hidden,
            self._logits(draft_hidden),
            anchor,
            sampler,
        ).astype(token_dtype)

    def draft_batch(self, anchors, hidden, caches, block_size, sampler, token_dtype):
        """Share dense draft work while retaining each request's attention cache."""
        if len(anchors) == 1:
            return self.draft_block(
                anchors[0], hidden[0], caches[0], block_size, sampler, token_dtype
            )
        count = int(block_size) - 1
        if count <= 0:
            return mx.zeros((len(anchors), 0), dtype=token_dtype)
        anchor = mx.array(anchors, dtype=token_dtype)
        masks = mx.full(
            (len(anchors), count), int(self.config.mask_token_id), dtype=token_dtype
        )
        x = self._embed_input_tokens(mx.concatenate([anchor[:, None], masks], axis=1))
        context = self.hidden_norm(self.fc(mx.concatenate(hidden, axis=1)))
        boundaries, offset = [], 0
        for segment in hidden[:-1]:
            offset += segment.shape[1]
            boundaries.append(offset)
        contexts = mx.split(context, boundaries, axis=1)
        projected = self._project_context_kv(context)
        for index, layer in enumerate(self.layers):
            if projected is None:
                layer_contexts = [None] * len(anchors)
            else:
                layer_contexts = list(
                    zip(*(mx.split(v, boundaries, axis=1) for v in projected[index]))
                )
            x = layer.forward_batch(
                x,
                contexts,
                self.rope,
                [cache[index] for cache in caches],
                layer_contexts,
            )
        x = self.norm(x)[:, 1:]
        return self.candidate_selector.select(
            x, self._logits(x), anchor, sampler
        ).astype(token_dtype)

    def _hidden(
        self,
        inputs: mx.array,
        target_hidden: mx.array,
        cache: List[KVCache],
    ) -> mx.array:
        h = self._embed_input_tokens(inputs)
        h_ctx = self.hidden_norm(self.fc(target_hidden))
        projected_context = self._project_context_kv(h_ctx)
        for index, (layer, c) in enumerate(zip(self.layers, cache)):
            layer_context = (
                None if projected_context is None else projected_context[index]
            )
            h = layer(h, h_ctx, self.rope, c, layer_context)
        return self.norm(h)

    def _project_context_kv(self, hidden: mx.array):
        projections = [
            projection
            for layer in self.layers
            for projection in (
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
            )
        ]
        if not all(isinstance(projection, nn.Linear) for projection in projections):
            return None
        if self._fused_context_kv_weight is None:
            self._fused_context_kv_weight = mx.concatenate(
                [projection.weight for projection in projections], axis=0
            )
        projected = hidden @ self._fused_context_kv_weight.T
        chunks = mx.split(projected, len(projections), axis=-1)
        return list(zip(chunks[::2], chunks[1::2]))

    def _embed_input_tokens(self, inputs: mx.array) -> mx.array:
        return (
            self.embed_tokens(inputs)
            * self.embed_scale
            * self.config.input_embedding_scale
        )

    def _logits(self, hidden: mx.array) -> mx.array:
        logits = self.lm_head(hidden) * self.config.output_multiplier
        if self.config.final_logit_softcapping is not None:
            softcap = self.config.final_logit_softcapping
            logits = mx.tanh(logits / softcap) * softcap
        return logits

    def __call__(
        self,
        inputs: mx.array,
        target_hidden: mx.array,
        cache: List[KVCache],
    ) -> mx.array:
        return self._logits(self._hidden(inputs, target_hidden, cache))

    def sanitize(self, weights: Mapping[str, mx.array]) -> dict:
        normalized = {}
        codebooks = {
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        }
        for key, value in weights.items():
            key = key.removeprefix("model.")
            if key in codebooks:
                key = f"{key}.weight"
            if key in normalized:
                raise ValueError(
                    f"Duplicate DFlash2 weight key after sanitization: {key}"
                )
            normalized[key] = value
        return normalized


DFlashKVCache = KVCache
