# Copyright © 2026 Apple Inc.

import unittest
from types import SimpleNamespace
from unittest import mock

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model


def _tiny_args(num_layers: int = 4) -> ModelArgs:
    return ModelArgs.from_dict(
        {
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 32,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
                "eos_token_id": 1,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 8,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 16,
                "indexer_compress_ratio": 2,
                "ngram_size": 2,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 32,
                "ple_embed_dim": 8,
                "ple_layer_ids": [1],
                "full_attention_interval": 4,
            },
        }
    )


class _FakeGroup:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class TestQwen4Pipeline(unittest.TestCase):
    def test_asymmetric_two_stage_pipeline_matches_unsplit(self):
        mx.random.seed(0)
        args = _tiny_args(4)
        ref = Model(args)
        mx.eval(ref.parameters())

        # Clone exact weights into rank 1 (first stage: layers 0..2 incl. PLE)
        # and rank 0 (last stage: layer 3 only + mixer + lm_head, embed pruned).
        weights = dict(tree_flatten(ref.parameters()))
        r1 = Model(args)
        r1.update(tree_unflatten(list(weights.items())))
        r0 = Model(args)
        r0.update(tree_unflatten(list(weights.items())))

        r1.model.pipeline(_FakeGroup(1, 2), split=[1, 3])
        r0.model.pipeline(_FakeGroup(0, 2), split=[1, 3])
        r0.model.embed_tokens = None

        self.assertEqual(len(r1.layers), 3)
        self.assertEqual(len(r0.layers), 1)
        self.assertIsNone(r1.model.first_attention)
        self.assertEqual(r1.model.first_linear, 0)
        self.assertEqual(r0.model.first_attention, 0)
        self.assertIsNone(r0.model.first_linear)

        c_ref = ref.make_cache()
        c_r1 = r1.make_cache()
        c_r0 = r0.make_cache()
        self.assertEqual(len(c_r1), 3)
        self.assertEqual(len(c_r0), 1)

        def run_step(ids):
            wire = {}

            def fake_send(x, dst):
                self.assertEqual(dst, 0)
                wire["h"] = x
                return x

            def fake_recv(tpl, src):
                self.assertEqual(src, 1)
                self.assertEqual(tpl.shape, wire["h"].shape)
                self.assertEqual(tpl.dtype, wire["h"].dtype)
                return wire["h"]

            def fake_gather(x):
                return mx.concatenate([x, x], axis=0)

            with (
                mock.patch.object(mx.distributed, "send", fake_send),
                mock.patch.object(mx.distributed, "recv_like", fake_recv),
                mock.patch.object(mx.distributed, "all_gather", fake_gather),
            ):
                _ = r1(ids, cache=c_r1)
                out_r0 = r0(ids, cache=c_r0)
            out_ref = ref(ids, cache=c_ref)
            mx.eval(out_r0, out_ref)
            self.assertTrue(mx.allclose(out_r0, out_ref, atol=1e-5, rtol=1e-5).item())

        # Prefill 4 tokens, then 2 autoregressive decode steps
        run_step(mx.array([[2, 5, 7, 11]], mx.int32))
        run_step(mx.array([[13]], mx.int32))
        run_step(mx.array([[17]], mx.int32))


if __name__ == "__main__":
    unittest.main()
