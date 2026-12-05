# Copyright © 2026 Apple Inc.

import re

import mlx.core as mx
import mlx.nn as nn
import numpy as np

__all__ = [
    "sanitize",
]

# Norms stored as `w` for a `1 + w` scale; `linear_attn.norm` is not one.
_FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)

_NGRAM_CONSTANTS = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.")

_EXPERT_RE = re.compile(
    r"(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight"
)


def _dequant_fp8(weight: mx.array, scale_inv: mx.array) -> mx.array:
    """An FP8 weight with one scale for each 128 x 128 block, in bfloat16."""
    b = 128
    m, n = weight.shape
    weight = mx.from_fp8(weight, dtype=mx.bfloat16)
    weight = mx.pad(weight, [(0, -m % b), (0, -n % b)])
    rows, cols = weight.shape
    weight = weight.reshape(rows // b, b, cols // b, b) * scale_inv[:, None, :, None]
    return weight.reshape(rows, cols)[:m, :n].astype(mx.bfloat16)


def _check_ngram_constant(model, key: str, value: mx.array) -> None:
    layer = int(key.split(".layers.")[1].split(".")[0])
    table = model.model.layers[layer].ple.ple_embedding
    rebuilt = {
        "layer_multipliers": table._mults,
        "ngram_heads_vocab_sizes": table._sizes,
        "ngram_heads_offsets": table._offsets,
    }[key.rsplit(".", 1)[1]]
    if not mx.array_equal(rebuilt, value.astype(rebuilt.dtype)):
        raise ValueError(
            f"{key}: the n-gram hash constants rebuilt from the config do "
            f"not match the checkpoint ({rebuilt.tolist()} vs "
            f"{value.tolist()}); check `seed` and the hash parameters"
        )


def _merge_linears(
    weights: dict[str, mx.array], parts: list[str], *, target: str
) -> None:
    """Concatenate the layers `parts` into `target` along the output axis,
    with their scales and biases when quantized."""
    for name in ("weight", "scales", "biases"):
        keys = [f"{p}.{name}" for p in parts]
        if all(k in weights for k in keys):
            weights[f"{target}.{name}"] = mx.concatenate(
                [weights.pop(k) for k in keys], axis=-2
            )


def _split_rows(shards: list[mx.array], sizes: list[int]) -> list[mx.array]:
    """Split a table stored as equal row shards into tables of `sizes` rows."""
    rows = shards[0].shape[0]
    tables, start = [], 0
    for size in sizes:
        end = start + size
        first, last = start // rows, (end - 1) // rows
        pieces = [
            s[max(start - i * rows, 0) : min(end - i * rows, rows)]
            for i, s in enumerate(shards[first : last + 1], first)
        ]
        tables.append(mx.concatenate(pieces))
        start = end
    return tables


def _np_split_rows(shards, sizes):
    rows = shards[0].shape[0]
    tables, start = [], 0
    for size in sizes:
        end = start + size
        if size <= 0:
            tables.append(np.empty((0,) + shards[0].shape[1:], dtype=shards[0].dtype))
            start = end
            continue
        first, last = start // rows, (end - 1) // rows
        pieces = [
            s[max(start - i * rows, 0) : min(end - i * rows, rows)]
            for i, s in enumerate(shards[first : last + 1], first)
        ]
        tables.append(np.concatenate(pieces))
        start = end
    return tables


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    # HF and mlx-vlm (flat layout, `shards.{i}` n-gram names) store these norms
    # as `w` for a `1 + w` scale; other checkpoints already hold `1 + w`.
    fold = any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in weights
    )

    # FP8 checkpoints store each expert on its own, with 128 x 128 block scales.
    weights = dict(weights)
    for k in [k for k in weights if k.endswith(".weight_scale_inv")]:
        w = k[: -len("_scale_inv")]
        weights[w] = _dequant_fp8(weights[w], weights.pop(k))
    for k in [k for k in weights if k.endswith("ngram_embedding.weight_scale")]:
        p, scale = k[: -len("weight_scale")], weights.pop(k)
        for q in [q for q in weights if q.startswith(p)]:
            v = weights[q]
            if v.dtype == mx.uint8 and q.endswith(".weight"):
                v = mx.from_fp8(v, dtype=scale.dtype)
            if mx.issubdtype(v.dtype, mx.floating):
                weights[q] = v * scale

    # The PLE n-gram tables (~13 GB) cannot live in the Vulkan heap on
    # constrained hosts: download them to host RAM and drop the mx copies,
    # after `weight_scale` has folded into the shard values. bf16 is
    # parked as uint16 bits (a bitcast needs no GPU op).
    # Heap-gated (R28): when the device heap admits the tables alongside
    # the rest of the model, leave the quantized shards in `weights` -
    # the PLE layers load as quantized embeddings (the checkpoint's
    # own group-16 8-bit affine scheme) and every decode
    # token skips the host round trip (measured: 40-50 ms GPU-idle per
    # round trip, 7 stalls per 16-token census, 48% GPU-idle share).
    ple_keys = [k for k in weights if ".ple.ple_embedding.ngram_embedding.shards." in k]
    if ple_keys:
        # Keep resident only when the layers actually built quantized
        # tables (config.ple_quantized); a float-embedding model cannot
        # bind packed shards, so park them instead and let the host path
        # dequantize.
        first_head = None
        for layer in model.model.layers:
            ple = getattr(layer, "ple", None)
            emb = getattr(ple, "ple_embedding", None) if ple else None
            if emb is not None and emb.ngram_embedding:
                first_head = emb.ngram_embedding[0]
                break
        if not isinstance(first_head, nn.QuantizedEmbedding):
            ple_keys = []
    if ple_keys:
        ple_bytes = sum(weights[k].nbytes for k in ple_keys)
        weights_bytes = sum(
            v.nbytes
            for k, v in weights.items()
            if ".ple.ple_embedding.ngram_embedding.shards." not in k
        )
        heap = 0
        try:
            heap = int(mx.device_info().get("max_recommended_working_set_size", 0))
        except Exception:
            heap = 0
        # The recommended working set is NOT the allocator budget: on jwm2
        # (Honeykrisp over Vulkan) the driver OOMs near ~16 GiB active while
        # reporting a 66.6 GiB working set. Admit only when everything fits
        # a quarter of it, which tracks the real budget on this backend.
        park = heap <= 0 or (weights_bytes + ple_bytes) > int(heap * 0.25)
        if not park:
            # Vulkan gathers bind one storage buffer per table; a single
            # assembled table above the per-binding range cannot be kept
            # resident. 2 GiB is conservative across current drivers.
            cap = 2 * 1024**3
            biggest = 0
            for k in ple_keys:
                base, si, name = k.rsplit(".", 2)
                if name != "weight":
                    continue
                shp = weights[k].shape
                row_bytes = int(np.prod(shp[1:])) * weights[k].dtype.size
                lay = int(base.split(".layers.")[1].split(".")[0])
                sizes = model.model.layers[lay].ple.ple_embedding.head_vocab_sizes
                biggest = max(biggest, max(int(n) for n in sizes) * row_bytes)
            park = biggest > cap
    else:
        park = False
    print(
        f"[ple-gate] keys={len(ple_keys)} park={park}",
        flush=True,
    )
    ple_raw = {}
    if park:
        for k in ple_keys:
            v = weights.pop(k)
            ple_raw[k] = (np.asarray(v.view(mx.uint8)), v.dtype, v.shape[-1])
            del v
    else:
        # The per-head modules bind as `ngram_embedding.{h}.{name}`; the
        # checkpoint splits each table into row-chunks spelled
        # `ngram_embedding.shards.{i}.{name}` - concatenate and re-split
        # by the per-head row counts, as the park path does for host RAM.
        # The assembly runs in numpy: an on-device concatenate of the full
        # table binds more than the per-storage-buffer range allows.
        groups = {}
        for k in ple_keys:
            base, si, name = k.rsplit(".", 2)
            groups.setdefault((base, name), {})[int(si)] = k
        for (base, name), by_i in sorted(groups.items()):
            lay = int(base.split(".layers.")[1].split(".")[0])
            emb = model.model.layers[lay].ple.ple_embedding
            ks = [by_i[i] for i in sorted(by_i)]
            dt = weights[ks[0]].dtype
            # Assemble and upload ONE head at a time: a whole-table numpy
            # concatenate peaks ~13 GB of host RAM and OOM-kills on hosts
            # where the desktop already holds most of it. The head's rows
            # span the shard row-chunks, so slice only the shards each
            # head needs (~500 MB peak) and eval the upload before
            # dropping the numpy piece.
            rows_per_shard = weights[ks[0]].shape[0]
            mod_base = base[: -len(".shards")]
            start = 0
            for h, n in enumerate(emb.head_vocab_sizes):
                n = int(n)
                if n > 0:
                    end = start + n
                    first, last = start // rows_per_shard, (end - 1) // rows_per_shard
                    pieces = []
                    for i in range(first, last + 1):
                        lo = max(start - i * rows_per_shard, 0)
                        hi = min(end - i * rows_per_shard, rows_per_shard)
                        pieces.append(np.asarray(weights[ks[i]].view(mx.uint8))[lo:hi])
                    piece = np.concatenate(pieces, axis=0)
                    if name == "biases":
                        # The checkpoint stores one bias per group; the
                        # dequantized row is per-dim. Expand each group's
                        # bias across its dims so the lookup add is
                        # elementwise.
                        piece = np.repeat(piece, emb.head_dim // piece.shape[1], axis=1)
                    key = f"{mod_base}.{h}.{name}"
                    weights[key] = mx.array(piece).view(dt)
                    mx.eval(weights[key])
                    print(f"[ple-assembly] {key} rows={n}", flush=True)
                    del piece, pieces
                start += n
            for k in ks:
                del weights[k]

    out, experts = {}, {}
    for k, v in weights.items():
        # The MTP head is kept: the draft head module binds it for
        # speculative decoding. Only the vision tower stays dropped.
        if k.startswith("model.mtp."):
            k = "mtp." + k[len("model.mtp.") :]
        elif k.startswith("model.language_model.mtp."):
            k = "mtp." + k[len("model.language_model.mtp.") :]
        if k.startswith(("model.visual.", "visual.", "vision_tower.")):
            continue

        # Prefixes: HF `model.language_model.`, mlx-vlm `language_model.`.
        if k.startswith("model.language_model."):
            k = "model." + k[len("model.language_model.") :]
        elif k.startswith("language_model."):
            k = k[len("language_model.") :]
        if k.startswith("model.mtp."):
            k = "mtp." + k[len("model.mtp.") :]

        # The n-gram hash constants: check them against the config, then drop.
        if k.endswith(_NGRAM_CONSTANTS):
            _check_ngram_constant(model, k, v)
            continue

        # Rename the n-gram shards to `shards.{i}`, as mlx-vlm saves them.
        k = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1.", k)

        # The experts stack as (E, out, in); gate_up_proj holds gate, then up.
        if k.endswith("mlp.experts.gate_up_proj"):
            base = k[: -len("experts.gate_up_proj")]
            mid = v.shape[-2] // 2
            out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if k.endswith("mlp.experts.down_proj"):
            base = k[: -len("experts.down_proj")]
            out[base + "switch_mlp.down_proj.weight"] = v
            continue
        if m := _EXPERT_RE.fullmatch(k):
            experts.setdefault((m[1], m[3]), {})[int(m[2])] = v
            continue

        # torch (C, 1, K) to mlx (C, K, 1); a converted weight has shape[1] > 1.
        if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        if fold and k.endswith(_FOLD_ONE):
            v = 1.0 + v
        out[k] = v

    for (base, proj), parts in experts.items():
        out[f"{base}.switch_mlp.{proj}.weight"] = mx.stack(
            [parts[i] for i in range(len(parts))]
        )

    # Merge the checkpoint's block inject into the mix down.
    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down"
        _merge_linears(out, [down, p + "block_inject_weight"], target=down)

    # The checkpoint has equal row shards; the model keeps one table per head.
    for k in [k for k in out if k.endswith("ngram_embedding.shards.0.weight")]:
        p = k[: -len("shards.0.weight")]
        n = sum(q.startswith(p + "shards.") and q.endswith(".weight") for q in out)
        layer = int(k.split(".layers.")[1].split(".")[0])
        sizes = model.model.layers[layer].ple.ple_embedding.head_vocab_sizes
        # A quantized table splits its scales and biases by the same rows.
        for name in ("weight", "scales", "biases"):
            if f"{p}shards.0.{name}" in out:
                shards = [out.pop(f"{p}shards.{i}.{name}") for i in range(n)]
                for h, table in enumerate(_split_rows(shards, sizes)):
                    out[f"{p}{h}.{name}"] = table

    # Reassemble per-head PLE host tables from the parked shard arrays.
    ple_tabs = {}
    for k, meta in ple_raw.items():
        kk = k
        if kk.startswith("model.language_model."):
            kk = "model." + kk[len("model.language_model.") :]
        elif kk.startswith("language_model."):
            kk = kk[len("language_model.") :]
        if kk.startswith("model.mtp."):
            kk = "mtp." + kk[len("model.mtp.") :]
        base, name = kk.rsplit(".", 1)
        emb_base, si = base.rsplit(".", 1)
        assert emb_base.endswith("ngram_embedding.shards"), emb_base
        ple_tabs.setdefault(emb_base, {}).setdefault(name, {})[int(si)] = meta
    for emb_base, by_name in ple_tabs.items():
        lay = int(emb_base.split(".layers.")[1].split(".")[0])
        emb = model.model.layers[lay].ple.ple_embedding
        for name, shard_map in by_name.items():
            i0 = sorted(shard_map)[0]
            shards = [shard_map[i][0] for i in sorted(shard_map)]
            cols = shard_map[i0][2]
            for h, tbl in enumerate(_np_split_rows(shards, emb.head_vocab_sizes)):
                t = emb._host_tables.setdefault(h, {})
                t[name] = tbl
                t.setdefault("_dtypes", {})[name] = shard_map[i0][1]
                t.setdefault("_cols", {})[name] = cols
        if emb._host_tables:
            emb.ngram_embedding.clear()
        if "scales" in emb._host_tables[0]:
            emb._host_gs = emb.head_dim // emb._host_tables[0]["_cols"]["scales"]
            emb._host_bits = emb._host_tables[0]["_cols"]["weight"] * 32 // emb.head_dim

    return out


def ple_host_weights(model) -> dict:
    """Re-materialize host-parked PLE tables for save/extract paths.

    sanitize() parks the PLE shards in host RAM, so model.parameters()
    does not contain them; callers that serialize weights must merge the
    dict returned here (keys match the per-head module layout).
    """
    out = {}
    for lay, layer in enumerate(model.model.layers):
        ple = getattr(layer, "ple", None)
        emb = getattr(ple, "ple_embedding", None)
        if emb is None or not getattr(emb, "_host_tables", None):
            continue
        base = f"model.layers.{lay}.ple.ple_embedding.ngram_embedding"
        for h, t in emb._host_tables.items():
            for name in ("weight", "scales", "biases"):
                if name in t:
                    out[f"{base}.{h}.{name}"] = mx.array(t[name]).view(
                        t["_dtypes"][name]
                    )
    return out
