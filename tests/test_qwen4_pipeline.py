# Copyright © 2026 Apple Inc.

import queue
import threading
import unittest
from unittest import mock

import mlx.core as mx
from mlx.utils import tree_flatten, tree_reduce, tree_unflatten

from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model
from mlx_lm.sample_utils import greedy_sampler


def _tiny_args(num_layers: int = 4, mtp_layers: int = 0) -> ModelArgs:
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
                "mtp_num_hidden_layers": mtp_layers,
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

    def test_asymmetric_two_stage_pipeline_mtp_matches_single_rank(self):
        mx.random.seed(0)
        args = _tiny_args(4, mtp_layers=1)
        ref = Model(args)
        mx.eval(ref.parameters())

        weights = dict(tree_flatten(ref.parameters()))
        r1 = Model(args)
        r1.update(tree_unflatten(list(weights.items())))
        r0 = Model(args)
        r0.update(tree_unflatten(list(weights.items())))

        r1.model.pipeline(_FakeGroup(1, 2), split=[1, 3])
        r0.model.pipeline(_FakeGroup(0, 2), split=[1, 3])
        # Follower stage does not need MTP weights; final stage keeps mtp + embed_tokens.
        r1.mtp = None

        self.assertIsNotNone(r0.mtp_draft)
        self.assertIsNotNone(r1.mtp_draft)
        self.assertTrue(r0.mtp_draft.supports_pipeline)
        # wired_limit walks model via tree_reduce on Metal; accessing mtp_draft
        # must not introduce a module-dict reference cycle.
        for m in (ref, r0, r1):
            _ = m.mtp_draft
            nbytes = tree_reduce(
                lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
                m,
                0,
            )
            self.assertGreater(nbytes, 0)
        self.assertEqual(len(r0.make_cache()), 2)  # 1 trunk layer + 1 MTP layer
        self.assertEqual(len(r1.make_cache()), 3)  # 3 trunk layers, no MTP cache
        self.assertEqual(len(r1.mtp_draft.layers), 0)

        def run_pp_mtp(prompt, num_draft_tokens, max_tokens, prefill_step_size=512):
            tls = threading.local()
            p2p = queue.Queue()
            barrier = threading.Barrier(2, timeout=15.0)
            gathered = [None, None]
            counts = {"send": 0, "recv": 0, "all_gather": 0}
            counts_lock = threading.Lock()
            out = {}
            errors = []

            def fake_send(x, dst):
                self.assertEqual(dst, 0)
                mx.eval(x)
                with counts_lock:
                    counts["send"] += 1
                p2p.put(mx.array(x.tolist(), dtype=x.dtype))
                return x

            def fake_recv(tpl, src):
                self.assertEqual(src, 1)
                with counts_lock:
                    counts["recv"] += 1
                got = p2p.get(timeout=15.0)
                self.assertEqual(tpl.shape, got.shape)
                self.assertEqual(tpl.dtype, got.dtype)
                return got

            def fake_gather(x):
                rank = tls.rank
                mx.eval(x)
                gathered[rank] = mx.array(x.tolist(), dtype=x.dtype)
                barrier.wait()
                res = mx.concatenate([gathered[0], gathered[1]], axis=0)
                barrier.wait()
                if rank == 0:
                    with counts_lock:
                        counts["all_gather"] += 1
                return res

            def worker(rank, model):
                tls.rank = rank
                try:
                    seq = []
                    for t, lp, fd in speculative_generate_step(
                        prompt,
                        model,
                        model.mtp_draft,
                        stream=mx.cpu,
                        num_draft_tokens=num_draft_tokens,
                        max_tokens=max_tokens,
                        sampler=greedy_sampler,
                        prefill_step_size=prefill_step_size,
                    ):
                        self.assertEqual(lp.shape, (args.text.vocab_size,))
                        seq.append((int(t), bool(fd)))
                    out[rank] = seq
                except Exception as exc:  # noqa: BLE001
                    errors.append((rank, exc))
                    barrier.abort()

            with (
                mock.patch.object(mx.distributed, "send", fake_send),
                mock.patch.object(mx.distributed, "recv_like", fake_recv),
                mock.patch.object(mx.distributed, "all_gather", fake_gather),
            ):
                t0 = threading.Thread(target=worker, args=(0, r0))
                t1 = threading.Thread(target=worker, args=(1, r1))
                t0.start()
                t1.start()
                t0.join(timeout=20.0)
                t1.join(timeout=20.0)

            self.assertEqual(errors, [])
            self.assertFalse(t0.is_alive() or t1.is_alive())
            return out[0], out[1], counts

        # Test nd=2 and nd=3, including multi-chunk prefill (prefill_step_size=4)
        # and back-to-back multi-request reuse (short request then longer prompt).
        cases = [
            (mx.array([2, 5, 7, 11], dtype=mx.uint32), 2, 5, 512),
            (
                mx.array([3, 6, 9, 12, 15, 18, 21, 24, 27, 30], dtype=mx.uint32),
                2,
                12,
                4,
            ),
            (mx.array([4, 8, 12, 16, 20, 24], dtype=mx.uint32), 3, 14, 512),
        ]
        for prompt, nd, max_toks, step_sz in cases:
            plain = [
                int(t)
                for t, _ in generate_step(
                    prompt,
                    ref,
                    stream=mx.cpu,
                    max_tokens=max_toks,
                    sampler=greedy_sampler,
                    prefill_step_size=step_sz,
                )
            ]
            spec_ref = [
                (int(t), bool(fd))
                for t, _, fd in speculative_generate_step(
                    prompt,
                    ref,
                    ref.mtp_draft,
                    stream=mx.cpu,
                    num_draft_tokens=nd,
                    max_tokens=max_toks,
                    sampler=greedy_sampler,
                    prefill_step_size=step_sz,
                )
            ]
            r0_seq, r1_seq, counts = run_pp_mtp(
                prompt, nd, max_toks, prefill_step_size=step_sz
            )
            self.assertEqual([t for t, _ in spec_ref], plain)
            self.assertEqual(r0_seq, spec_ref)
            self.assertEqual(r1_seq, spec_ref)
            self.assertGreater(counts["send"], 0)
            self.assertEqual(counts["send"], counts["recv"])
            # Zero-replay invariant: each verify step emits one target/bonus
            # token (unless max_tokens ends on a draft token), so total
            # pipeline sends equal prefill chunks + verify steps (no replays).
            prefill_chunks = (len(prompt) - 1 + step_sz - 1) // step_sz
            verify_steps = sum(1 for _, fd in r0_seq if not fd) + (
                1 if r0_seq and r0_seq[-1][1] else 0
            )
            self.assertEqual(counts["send"], prefill_chunks + verify_steps)

        # Early generator close (as on EOS mid-speculation) must unwind both
        # ranks through finally:_rewind_cache in lockstep without hanging.
        early_prompt = mx.array([2, 5, 7, 11, 13], dtype=mx.uint32)
        early_ref = []
        gen_ref = speculative_generate_step(
            early_prompt,
            ref,
            ref.mtp_draft,
            stream=mx.cpu,
            num_draft_tokens=3,
            max_tokens=10,
            sampler=greedy_sampler,
        )
        for t, _, fd in gen_ref:
            early_ref.append((int(t), bool(fd)))
            if len(early_ref) == 2:
                gen_ref.close()
                break

        tls = threading.local()
        p2p = queue.Queue()
        barrier = threading.Barrier(2, timeout=15.0)
        gathered = [None, None]
        early_out = {}
        early_err = []

        def _send(x, dst):
            mx.eval(x)
            p2p.put(mx.array(x.tolist(), dtype=x.dtype))
            return x

        def _recv(tpl, src):
            return p2p.get(timeout=15.0)

        def _gather(x):
            rank = tls.rank
            mx.eval(x)
            gathered[rank] = mx.array(x.tolist(), dtype=x.dtype)
            barrier.wait()
            res = mx.concatenate([gathered[0], gathered[1]], axis=0)
            barrier.wait()
            return res

        def _early_worker(rank, model):
            tls.rank = rank
            try:
                seq = []
                gen = speculative_generate_step(
                    early_prompt,
                    model,
                    model.mtp_draft,
                    stream=mx.cpu,
                    num_draft_tokens=3,
                    max_tokens=10,
                    sampler=greedy_sampler,
                )
                for t, _, fd in gen:
                    seq.append((int(t), bool(fd)))
                    if len(seq) == 2:
                        gen.close()
                        break
                early_out[rank] = seq
            except Exception as exc:  # noqa: BLE001
                early_err.append((rank, exc))
                barrier.abort()

        with (
            mock.patch.object(mx.distributed, "send", _send),
            mock.patch.object(mx.distributed, "recv_like", _recv),
            mock.patch.object(mx.distributed, "all_gather", _gather),
        ):
            t0 = threading.Thread(target=_early_worker, args=(0, r0))
            t1 = threading.Thread(target=_early_worker, args=(1, r1))
            t0.start()
            t1.start()
            t0.join(timeout=20.0)
            t1.join(timeout=20.0)

        self.assertEqual(early_err, [])
        self.assertEqual(early_out[0], early_ref)
        self.assertEqual(early_out[1], early_ref)

        # High-acceptance regime: restrict lm_head support so MTP drafts hit
        # both full-accept (n == num_draft, skipping replay and chaining 2
        # tokens into draft_y) and partial-accept paths, proving fewer pipeline
        # sends than tokens generated with exact single-rank parity.
        hi_ref = Model(args)
        mx.eval(hi_ref.parameters())
        w_hi = dict(tree_flatten(hi_ref.parameters()))
        lm_w = w_hi["lm_head.weight"]
        w_hi["lm_head.weight"] = mx.zeros_like(lm_w)
        hi_ref.update(tree_unflatten(list(w_hi.items())))
        hi_r1 = Model(args)
        hi_r1.update(tree_unflatten(list(w_hi.items())))
        hi_r0 = Model(args)
        hi_r0.update(tree_unflatten(list(w_hi.items())))
        hi_r1.model.pipeline(_FakeGroup(1, 2), split=[1, 3])
        hi_r0.model.pipeline(_FakeGroup(0, 2), split=[1, 3])
        hi_r1.mtp = None

        r0, r1 = hi_r0, hi_r1
        hi_prompt = mx.array([2, 5, 7, 9, 11], dtype=mx.uint32)
        hi_plain = [
            int(t)
            for t, _ in generate_step(
                hi_prompt, hi_ref, stream=mx.cpu, max_tokens=16, sampler=greedy_sampler
            )
        ]
        hi_spec = [
            (int(t), bool(fd))
            for t, _, fd in speculative_generate_step(
                hi_prompt,
                hi_ref,
                hi_ref.mtp_draft,
                stream=mx.cpu,
                num_draft_tokens=3,
                max_tokens=16,
                sampler=greedy_sampler,
            )
        ]
        hi_r0_seq, hi_r1_seq, hi_counts = run_pp_mtp(hi_prompt, 3, 16)
        self.assertEqual([t for t, _ in hi_spec], hi_plain)
        self.assertEqual(hi_r0_seq, hi_spec)
        self.assertEqual(hi_r1_seq, hi_spec)
        accepted = sum(1 for _, fd in hi_r0_seq if fd)
        self.assertGreater(accepted, 0)
        # Fewer pipeline forward passes than generated tokens proves multi-token
        # batching across the pipeline with zero extra hops during drafting.
        self.assertLess(hi_counts["send"], 16)

    def test_pipeline_mtp_disabled_when_rank0_lacks_attention_layer(self):
        # A 5-layer model with full_attention_interval=4 has full attention only
        # at layer 3; split=[1, 4] places only linear layer 4 on rank 0, so both
        # ranks must cleanly disable pipeline MTP instead of mis-tracking pos0.
        args = _tiny_args(5, mtp_layers=1)
        r0 = Model(args)
        r1 = Model(args)
        r0.model.pipeline(_FakeGroup(0, 2), split=[1, 4])
        r1.model.pipeline(_FakeGroup(1, 2), split=[1, 4])
        self.assertIsNone(r0.model.first_attention)
        self.assertIsNone(r0.mtp_draft)
        self.assertIsNone(r1.mtp_draft)
        self.assertEqual(len(r0.make_cache()), 1)

    def test_zero_replay_rewind_and_prompt_cache_reuse(self):
        # Single-rank Qwen4ExpModel with MTP (nd=3) exercising O(1) per-token
        # GDN+PLE checkpoint rewind across rejections AND resuming a second turn
        # on the rewound prompt_cache must match plain generate_step exactly
        # with zero _restore_state replays and zero leaked _spec_history.
        mx.random.seed(3)
        args = _tiny_args(4, mtp_layers=1)
        m = Model(args)
        mx.eval(m.parameters())

        turn1 = mx.array([2, 5, 7, 11, 13, 17], dtype=mx.uint32)
        turn2_suffix = mx.array([19, 23, 29], dtype=mx.uint32)

        cache = m.make_cache()
        calls = 0
        orig_call = Model.__call__

        def counting_call(self_m, *a, **kw):
            nonlocal calls
            calls += 1
            return orig_call(self_m, *a, **kw)

        with mock.patch.object(Model, "__call__", counting_call):
            out1 = [
                (int(t), bool(fd))
                for t, _, fd in speculative_generate_step(
                    turn1,
                    m,
                    m.mtp_draft,
                    stream=mx.cpu,
                    num_draft_tokens=3,
                    max_tokens=8,
                    sampler=greedy_sampler,
                    prompt_cache=cache,
                )
            ]
        # Zero replays: 1 prefill + verify_steps (never 2x on rejections).
        verify_steps = sum(1 for _, fd in out1 if not fd) + (1 if out1[-1][1] else 0)
        self.assertEqual(calls, 1 + verify_steps)
        # No leaked transient checkpoints after rewind/finally.
        for c in cache:
            self.assertIsNone(getattr(c, "_spec_history", None))

        # Verify turn1 matches plain unsplit decode exactly.
        plain1 = [
            int(t)
            for t, _ in generate_step(
                turn1, m, stream=mx.cpu, max_tokens=8, sampler=greedy_sampler
            )
        ]
        self.assertEqual([t for t, _ in out1], plain1)

        # Resume turn 2 on the rewound prompt_cache: first token of turn 2 is
        # the last generated token from turn 1 (unprocessed in cache) + suffix.
        cont_prompt = mx.concatenate(
            [mx.array([plain1[-1]], dtype=mx.uint32), turn2_suffix]
        )
        out2 = [
            int(t)
            for t, _, _ in speculative_generate_step(
                cont_prompt,
                m,
                m.mtp_draft,
                stream=mx.cpu,
                num_draft_tokens=3,
                max_tokens=6,
                sampler=greedy_sampler,
                prompt_cache=cache,
            )
        ]
        full_prompt = mx.concatenate(
            [turn1, mx.array(plain1, dtype=mx.uint32), turn2_suffix]
        )
        plain2 = [
            int(t)
            for t, _ in generate_step(
                full_prompt, m, stream=mx.cpu, max_tokens=6, sampler=greedy_sampler
            )
        ]
        self.assertEqual(out2, plain2)


if __name__ == "__main__":
    unittest.main()
