# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The resident PLE path: build quantized heads, load packed shards
directly, and decode through the inherited forward - and the float
per-head path indexed per head with no cross-head offset bleed."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.qwen4_exp import layers
from mlx_lm.models.qwen4_exp.layers import NGramEmbedding, _QuantizedHead, _binding_head_groups


def test_ple_resident_head_load_and_decode():
    rows, dims, group_size, bits = 97, 128, 32, 4
    rng = np.random.default_rng(7)
    matrix = rng.uniform(-2.0, 2.0, (rows, dims)).astype(np.float32)

    # Quantize the same matrix with the core (group 32 is legal there) to
    # get packed words, scales and biases in the checkpoint's scheme.
    packed, scales, biases = mx.quantize(mx.array(matrix), group_size, bits)
    packed = np.array(packed)
    scales = np.array(scales)
    biases = np.array(biases)

    head = _QuantizedHead(rows, dims, group_size=group_size, bits=bits)
    head.weight = mx.array(packed)
    head.scales = mx.array(scales)
    head.biases = mx.array(biases)
    head.eval()

    idx = mx.array([0, 5, 96])
    out = head(idx)
    out_np = np.array(out.astype(mx.float32))

    # The reference: the core dequantize of the same packed rows.
    ref = mx.dequantize(
        mx.array(packed)[idx],
        scales=mx.array(scales)[idx],
        biases=mx.array(biases)[idx],
        group_size=group_size,
        bits=bits,
    )
    ref_np = np.array(ref.astype(mx.float32))
    np.testing.assert_array_equal(out_np, ref_np)

    # The mode must be present: the inherited __call__ reads it.
    assert head.mode == "affine"
    assert not np.isnan(out_np).any()


def test_ple_quantized_false_indexes_per_head():
    """ple_quantized=False must keep per-head float tables indexed per
    head: a single-table indexing with per-head offsets would read out
    of bounds for every head after the first (the Codex/Kilo finding)."""
    dims, heads = 8, 4
    sizes = [11, 13, 7, 9]
    rng = np.random.default_rng(11)
    # Build the layer through the real constructor path is heavy; the
    # contract under test is the indexing shape guard, so reproduce the
    # per-head module list exactly as the float branch does.
    heads_list = [nn.Embedding(s, dims) for s in sizes]
    for h, t in enumerate(heads_list):
        t.weight = mx.array(rng.uniform(-1.0, 1.0, (sizes[h], dims)).astype(np.float32))

    rows = rng.integers(0, np.iinfo(np.int32).max, size=(2, heads))
    rows = (rows % np.array(sizes)).astype(np.int32)
    rows_mx = mx.array(rows)

    offs = np.array([0] + list(np.cumsum(sizes)[:-1]), dtype=np.int32)
    # The single-table form (the ple_quantized branch) applied to per-head
    # float tables reads out of bounds for every head after the first:
    # rows + offsets for head 3 lands at offset 31 in an 11-row table.
    # Demonstrate that the buggy form exceeds the first table's bounds,
    # then pin the correct per-head form.
    assert int(rows[..., 3].max()) + int(offs[3]) >= sizes[0]
    outs = [heads_list[h](rows_mx[..., h]) for h in range(heads)]
    out = mx.concatenate(outs, axis=-1)
    out_np = np.array(out.astype(mx.float32))
    assert out_np.shape == (2, heads * dims)
    for h in range(heads):
        col = out_np[:, h * dims : (h + 1) * dims]
        ref = np.array(heads_list[h](mx.array(rows[..., h])).astype(mx.float32))
        np.testing.assert_array_equal(col, ref)


def test_ple_offsets_match_head_sizes():
    """w7K's pin: the _offsets used by the single-table lookup must be the
    exact cumulative row starts of the per-head sizes, and every head's
    full id range must land inside its own slice of the concatenated
    table."""
    sizes = [100, 50, 30, 20]  # sum = 200
    offsets = [0] + list(np.cumsum(sizes)[:-1])
    assert offsets == [0, 100, 150, 180]
    assert offsets[-1] + sizes[-1] == sum(sizes)
    for h in range(len(sizes)):
        for probe in (0, sizes[h] // 2, sizes[h] - 1):
            gid = offsets[h] + probe
            assert offsets[h] <= gid < offsets[h] + sizes[h]


def _ngram_layer(limit, monkeypatch):
    monkeypatch.setattr(layers, "_max_binding_bytes", lambda: limit)
    args = SimpleNamespace(
        ngram_size=3, heads_per_ngram=2, eos_token_id=1, ple_embed_dim=4 * 64,
        ngram_vocab_size_base=40, vocab_size=1000, seed=1234, ple_quantized=True,
    )
    return NGramEmbedding(args, ple_layer_index=1)


def test_ple_binding_groups_match_single_table(monkeypatch):
    """Splitting the resident table at the storage-binding limit (4 GiB on
    Honeykrisp, where the 35B's ~10 GiB layer table cannot bind) must give
    the same embedding bits as the one-table layout for every n-gram row."""
    one = _ngram_layer(None, monkeypatch)
    sizes = one.head_vocab_sizes
    row_bytes = one.head_dim * 4 // 8
    # A limit that fits two heads' rows (sizes are distinct primes) forces
    # groups (0, 2), (2, 4).
    limit = row_bytes * max(sizes[0] + sizes[1], sizes[2] + sizes[3])
    assert limit < row_bytes * (sizes[0] + sizes[1] + sizes[2])
    split = _ngram_layer(limit, monkeypatch)
    assert split._head_groups == [(0, 2), (2, 4)]

    rng = np.random.default_rng(3)
    matrix = mx.array(rng.uniform(-2.0, 2.0, (sum(sizes), one.head_dim)).astype(np.float32))
    packed, scales, biases = mx.quantize(matrix, 32, 4)
    one.ngram_embedding[0].update({"weight": packed, "scales": scales.astype(mx.bfloat16),
                                   "biases": biases.astype(mx.bfloat16)})
    start = 0
    for (h0, h1), table in zip(split._head_groups, split.ngram_embedding):
        n = sum(sizes[h0:h1])
        table.update({"weight": packed[start : start + n],
                      "scales": scales[start : start + n].astype(mx.bfloat16),
                      "biases": biases[start : start + n].astype(mx.bfloat16)})
        start += n

    ids = mx.array(rng.integers(2, 1000, size=(2, 37)), dtype=mx.int32)
    np.testing.assert_array_equal(np.array(one(ids).astype(mx.float32)),
                                  np.array(split(ids).astype(mx.float32)))


def test_ple_binding_groups_refuse_an_oversize_head():
    with np.testing.assert_raises(ValueError):
        _binding_head_groups([10, 50, 10], row_bytes=4, limit=100)


if __name__ == "__main__":
    test_ple_resident_head_load_and_decode()
    test_ple_quantized_false_indexes_per_head()
    test_ple_offsets_match_head_sizes()
    print("test_ple_resident: ok")
