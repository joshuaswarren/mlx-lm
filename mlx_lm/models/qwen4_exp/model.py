# Copyright © 2026 Apple Inc.

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.pipeline import PipelineMixin
from mlx_lm.models.qwen4_exp import checkpoint
from mlx_lm.models.qwen4_exp.config import ModelArgs, TextArgs
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual, RMSNorm
from mlx_lm.models.qwen4_exp.loop import LoopAdapter

__all__ = [
    "Model",
    "Qwen4ExpModel",
]


class MtpModule(nn.Module):
    """The MTP draft head of an oQ4e-mtp checkpoint.

    One draft step: the backbone's pre-final-mixer multi-stream and the
    new token's embedding are normed and projected (``fc_hidden`` per
    stream, ``fc_embedding`` for the token), combined into every stream
    with unit weight, then run through a single full-attention layer and
    the mixer's gated mean. Returns the collapsed stream for the LM head
    and the multi-stream for the next draft step (scheme A).
    """

    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        d = args.hidden_size
        attn_idx = args.layer_types.index("full_attention")
        self.pre_fc_norm_embedding = RMSNorm(d, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(d * args.hc_count, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        self.layers = [DecoderLayer(args, layer_idx=attn_idx)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self._embed_tokens = None  # bound to the trunk embedding by Model

    def __call__(
        self,
        ids: mx.array,
        hidden: mx.array,
        cache: Any | None = None,
        embed_tokens: Any | None = None,
    ) -> tuple[mx.array, mx.array]:
        B, L = ids.shape
        d = hidden.shape[-1] // self.hc
        emb_layer = embed_tokens if embed_tokens is not None else self._embed_tokens
        emb = self.fc_embedding(self.pre_fc_norm_embedding(emb_layer(ids)))
        h = self.pre_fc_norm_hidden(hidden).reshape(B, L, self.hc, d)
        h = self.fc_hidden(h)
        # Unit-weight combine of the embedding branch into every stream.
        h = (h + emb[..., None, :]).reshape(B, L, -1)
        mask = create_attention_mask(h, cache=cache[0] if cache is not None else None)
        h = self.layers[0](h, mask=mask, conv_mask=None, cache=cache, ids=ids)
        return self.hyper_connection_mixer(h), h


class Qwen4ExpModel(PipelineMixin, nn.Module):
    # Class default: an instance Dtype attribute cannot be deepcopied.
    _act_dtype = mx.bfloat16

    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        self.hidden_size = args.hidden_size
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        # No final norm: the mixer normalizes the streams before it merges them.
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.first_attention: int | None = args.layer_types.index("full_attention")
        self.first_linear: int | None = args.layer_types.index("linear_attention")
        self._rank0_has_attention: bool = self.first_attention is not None
        self.loop: LoopAdapter | None = None

    def attach_loop(self, path) -> None:
        loop = LoopAdapter.from_dir(path)
        if loop.hc_count != self.hc or loop.hidden_size != self.hidden_size:
            raise ValueError(
                f"loop adapter is hc={loop.hc_count}x{loop.hidden_size}, model is "
                f"{self.hc}x{self.hidden_size}"
            )
        n = len(self.layers)
        if not (0 < loop.core_start < loop.core_end <= n):
            raise ValueError(
                f"loop core [{loop.core_start}, {loop.core_end}) outside "
                f"{n} layers"
            )
        self.loop = loop

    def pipeline(self, group, split=None):
        emb = self.embed_tokens
        if emb is not None:
            self._act_dtype = (
                emb.scales.dtype if hasattr(emb, "scales") else emb.weight.dtype
            )
        all_layers = list(self.layers)
        if split is None:
            super().pipeline(group)
            base, extra = divmod(len(all_layers), group.size())
            rank0_count = base + (1 if extra > 0 else 0)
        else:
            super().pipeline(group, split=split)
            rank0_count = split[0]
        self._rank0_has_attention = any(
            l.layer_type == "full_attention" for l in all_layers[-rank0_count:]
        )
        held = self.pipeline_layers
        self.first_attention = next(
            (i for i, l in enumerate(held) if l.layer_type == "full_attention"),
            None,
        )
        self.first_linear = next(
            (i for i, l in enumerate(held) if l.layer_type == "linear_attention"),
            None,
        )

    def __call__(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        if self.loop is not None:
            if self.pipeline_size != 1:
                raise ValueError("looped qwen4_exp does not support pipelining")
            return self._looped_call(ids, cache, input_embeddings)
        held = self.pipeline_layers
        if cache is None:
            cache = [None] * len(held)
        else:
            # A combined cache may carry MTP draft entries at the tail.
            cache = cache[: len(held)]

        if self.pipeline_rank == self.pipeline_size - 1:
            h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
            h = mx.tile(h, (1, 1, self.hc))
        else:
            b, t = (
                input_embeddings.shape[:2]
                if input_embeddings is not None
                else ids.shape[:2]
            )
            h = mx.distributed.recv_like(
                mx.zeros((b, t, self.hc * self.hidden_size), dtype=self._act_dtype),
                self.pipeline_rank + 1,
            )

        # Each kind of layer shares the mask of its first held layer.
        attn_cache = (
            cache[self.first_attention] if self.first_attention is not None else None
        )
        mask = (
            create_attention_mask(
                h, cache=attn_cache[0] if attn_cache is not None else None
            )
            if self.first_attention is not None
            else None
        )
        # The deltanet and PLE must skip the padding.
        conv_mask = (
            create_ssm_mask(h, cache=cache[self.first_linear])
            if self.first_linear is not None
            else None
        )

        pos0 = attn_cache[0].offset if attn_cache is not None else 0
        for layer, c in zip(held, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)

        # Keep the pre-final-mixer multi-stream where the MTP draft head
        # can reach it, prefixed by the previous call's tail stream so a
        # lookup one position behind the window still resolves. Captured on
        # rank 0 before all_gather so prefill/replay never force an unmatched
        # gather on lazy transports. Batched calls have per-row offsets; the
        # draft is not batched, so skip.
        if self.pipeline_rank == 0 and isinstance(pos0, int):
            tail, tail_pos = getattr(self, "_draft_tail", (None, None))
            start = pos0 - 1 if tail is not None and tail_pos == pos0 - 1 else pos0
            buf = mx.concatenate([tail, h], 1) if start != pos0 else h
            self._draft_buf = (start, buf)
            self._draft_tail = (h[:, -1:], pos0 + h.shape[1] - 1)

        if self.pipeline_rank != 0:
            h = mx.distributed.send(h, (self.pipeline_rank - 1) % self.pipeline_size)
            if cache and cache[-1] is not None:
                last = cache[-1]
                if hasattr(last, "keys") and last.keys is not None:
                    last.keys = mx.depends(last.keys, h)
                elif hasattr(last, "caches") and last.caches:
                    c0 = last.caches[0]
                    if hasattr(c0, "keys") and c0.keys is not None:
                        c0.keys = mx.depends(c0.keys, h)
                elif hasattr(last, "__getitem__") and hasattr(last, "__setitem__"):
                    c0 = last[0]
                    if c0 is not None:
                        if hasattr(c0, "keys") and c0.keys is not None:
                            c0.keys = mx.depends(c0.keys, h)
                        else:
                            last[0] = mx.depends(c0, h)
        if self.pipeline_size > 1:
            h = mx.distributed.all_gather(h)[: h.shape[0]]

        return self.hyper_connection_mixer(h)

    @staticmethod
    def _group_masks(h, layers, caches):
        attn_cache = next(
            (c for l, c in zip(layers, caches) if l.layer_type == "full_attention"),
            None,
        )
        lin_cache = next(
            (c for l, c in zip(layers, caches) if l.layer_type == "linear_attention"),
            None,
        )
        mask = (
            create_attention_mask(h, cache=attn_cache[0])
            if attn_cache is not None
            else None
        )
        conv_mask = (
            create_ssm_mask(h, cache=lin_cache) if lin_cache is not None else None
        )
        return mask, conv_mask

    def _run_layers(self, h, layers, caches, ids):
        mask, conv_mask = self._group_masks(h, layers, caches)
        for layer, c in zip(layers, caches, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
        return h

    def _looped_call(self, ids, cache, input_embeddings):
        loop = self.loop
        cs, ce, T = loop.core_start, loop.core_end, loop.num_passes
        n_core = ce - cs
        held = self.layers
        prelude, core, coda = held[:cs], held[cs:ce], held[ce:]
        n_cache = cs + T * n_core + len(coda)
        if cache is None:
            cache = [None] * n_cache
        else:
            if len(cache) < n_cache:
                raise ValueError(
                    f"loop cache has {len(cache)} slots, expected {n_cache} "
                    f"(prelude {cs} + {T} x core {n_core} + coda {len(coda)})"
                )
            # A combined cache may carry MTP draft entries at the tail.
            cache = cache[:n_cache]
        core_caches = [
            cache[cs + p * n_core : cs + (p + 1) * n_core] for p in range(T)
        ]
        coda_cache = cache[cs + T * n_core :]

        # Read the call-start offset from any attention cache; every pass
        # advances its own cache by the same token count.
        coda_attn = next(
            (c for l, c in zip(coda, coda_cache) if l.layer_type == "full_attention"),
            None,
        )
        pos0 = coda_attn[0].offset if coda_attn is not None else 0

        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        h = mx.tile(h, (1, 1, self.hc))
        h = self._run_layers(h, prelude, cache[:cs], ids)
        anchor = h

        m_prev = self._run_layers(anchor, core, core_caches[0], ids)
        s0 = m_prev
        for p in range(1, T):
            out = loop.workspace_entry(p, anchor, m_prev)
            mask, conv_mask = self._group_masks(out, core, core_caches[p])
            for i, (layer, c) in enumerate(zip(core, core_caches[p])):
                out = loop.mixer(p, cs + i, out, m_prev)
                out = layer(out, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
            m_prev = out

        ref = s0 if loop.loop_cd_ref == "first" else m_prev
        h = loop.apply_loop_cd(m_prev, ref)
        h = self._run_layers(h, coda, coda_cache, ids)

        # Same pre-final-mixer capture as the single-pass path.
        if isinstance(pos0, int):
            tail, tail_pos = getattr(self, "_draft_tail", (None, None))
            start = pos0 - 1 if tail is not None and tail_pos == pos0 - 1 else pos0
            buf = mx.concatenate([tail, h], 1) if start != pos0 else h
            self._draft_buf = (start, buf)
            self._draft_tail = (h[:, -1:], pos0 + h.shape[1] - 1)

        return self.hyper_connection_mixer(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args.text)
        if args.text.mtp_num_hidden_layers > 0:
            self.mtp = MtpModule(args.text)
            self.mtp._embed_tokens = self.model.embed_tokens
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = self.model(inputs, cache, input_embeddings)
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool]:
        def predicate(path: str, _: nn.Module) -> bool:
            # The MoE router is not quantized.
            return not path.endswith("mlp.gate")

        return predicate

    def load_loop_adapter(self, path) -> None:
        self.model.attach_loop(path)

    @property
    def layers(self) -> list[DecoderLayer]:
        held = self.model.pipeline_layers
        loop = self.model.loop
        if loop is None:
            return held
        # Each extra core pass gets its own cache slot, so the layer list
        # repeats the core span once per pass. Callers that slice caches at
        # len(model.layers) then line up, with MTP caches still at the tail.
        cs, ce = loop.core_start, loop.core_end
        return held[:cs] + held[cs:ce] * loop.num_passes + held[ce:]

    def make_cache(self) -> list[Any]:
        caches = []
        for layer in self.layers:
            if layer.layer_type == "full_attention":
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                # The deltanet conv and recurrent state; a PLE layer adds its
                # conv state and n-gram context.
                caches.append(ArraysCache(2 if layer.ple is None else 4))
        # The MTP draft layer's caches ride at the tail of the list so a
        # combined prompt cache slices them off at len(model.layers). Only
        # the final pipeline stage (rank 0) runs the MTP head.
        if (
            getattr(self, "mtp", None) is not None
            and self.model.pipeline_rank == 0
            and (
                self.model.pipeline_size == 1
                or getattr(self.model, "_rank0_has_attention", True)
            )
        ):
            caches.append(CacheList(KVCache(), KVCache()))
        return caches

    @property
    def mtp_draft(self) -> "MtpDraftModel | None":
        if self.model.pipeline_size > 1 and not getattr(
            self.model, "_rank0_has_attention", True
        ):
            return None
        if self.model.pipeline_rank == 0:
            if getattr(self, "mtp", None) is None:
                return None
            if self.model.embed_tokens is None:
                raise RuntimeError(
                    "MTP drafting on pipeline rank 0 requires embed_tokens"
                )
            # Rebind after nn.quantize/load_weights so the MTP head uses the
            # quantized trunk embedding instead of the stale pre-quant copy.
            self.mtp._embed_tokens = self.model.embed_tokens
        elif self.args.text.mtp_num_hidden_layers <= 0:
            return None
        draft = self.__dict__.get("_mtp_draft")
        if draft is None:
            draft = MtpDraftModel(self)
            object.__setattr__(self, "_mtp_draft", draft)
        return draft


class MtpDraftModel(nn.Module):
    """Adapts a model's MTP head to the ``speculative_generate_step``
    draft-model interface: token ids in, logits out, cache slice in.

    The trunk records its pre-final-mixer multi-stream in
    ``Qwen4ExpModel._draft_buf`` each call; this resolves the hidden
    input for every drafted position from that buffer, from a zero
    stream (position -1), or from the previous draft step's own
    multi-stream output once positions run past the trunk's window.
    """

    supports_pipeline = True

    def __init__(self, model: "Model"):
        super().__init__()
        # Keep back-references out of nn.Module's dict so tree_reduce (e.g.
        # wired_limit on Metal) never recurses through model <-> _mtp_draft.
        object.__setattr__(self, "_mtp_target", model)
        object.__setattr__(self, "model", model)
        self.layers = (
            model.mtp.layers
            if model.model.pipeline_rank == 0
            and getattr(model, "mtp", None) is not None
            else []
        )
        self._own = None
        self._own_pos = -1
        self._zero = None

    def _hidden_for(self, doff: int, n_in: int) -> mx.array:
        start, buf = self.model.model._draft_buf
        parts = []
        j = 0
        while j < n_in:
            # Draft cache position i pairs token t_{i+1} with trunk hidden h_i.
            p = doff + j
            if start <= p < start + buf.shape[1]:
                # Prefer the trunk's verified stream whenever p is in the
                # current window (prefill, all-accept verify, or post-rejection
                # replay); only chain on _own for draft steps past the trunk.
                end = min(j + (start + buf.shape[1] - p), n_in)
                parts.append(buf[:, p - start : p - start + (end - j)])
                j = end
            elif p == self._own_pos and self._own is not None:
                parts.append(self._own)
                j += 1
            else:
                raise ValueError(f"MTP draft: no hidden stream for position {p}")
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, 1)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        *,
        last_only: bool = False,
    ) -> mx.array:
        if self.model.model.pipeline_rank != 0:
            raise RuntimeError("MtpDraftModel only runs on pipeline rank 0")
        mtp = self.model.mtp
        c = cache[0] if cache is not None else None
        doff = c[0].offset if c is not None else 0
        if doff == 0:
            self._own = None
            self._own_pos = -1
        hidden = self._hidden_for(doff, inputs.shape[1])
        out, multi = mtp(inputs, hidden, c, embed_tokens=self.model.model.embed_tokens)
        self._own = multi[:, -1:]
        self._own_pos = doff + inputs.shape[1]
        if last_only and out.shape[1] > 1:
            out = out[:, -1:]
        if self.model.args.text.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(out)
        return self.model.lm_head(out)
