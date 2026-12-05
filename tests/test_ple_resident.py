# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The resident PLE path: build quantized heads, load packed shards
directly, and decode through the inherited forward."""

import mlx.core as mx
import numpy as np

from mlx_lm.models.qwen4_exp.layers import _QuantizedHead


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


if __name__ == "__main__":
    test_ple_resident_head_load_and_decode()
    print("test_ple_resident: ok")
