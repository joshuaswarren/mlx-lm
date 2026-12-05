# Copyright © 2026 Apple Inc.

import math
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.loop import LoopAdapter
from mlx_lm.models.qwen4_exp.model import Model

from test_qwen4_pipeline import _tiny_args


def _np_rms_norm_one_plus(x4, w, eps=1e-6):
    ms = (x4 * x4).mean(axis=-1, keepdims=True)
    return x4 * (1.0 / np.sqrt(ms + eps)) * (1.0 + w.astype(np.float32))


def _np_rms_match(src, ref, eps=1e-6):
    s_rms = np.sqrt((src * src).mean(axis=-1, keepdims=True) + eps)
    r_rms = np.sqrt((ref * ref).mean(axis=-1, keepdims=True) + eps)
    return src * (r_rms / s_rms)


def _np_workspace_entry(w, pass_idx, anchor, s_prev, hc, d, drm):
    prefix = anchor.shape[:-1]
    af = anchor.astype(np.float32).reshape(*prefix, hc, d)
    sf = s_prev.astype(np.float32).reshape(*prefix, hc, d)
    ns = _np_rms_norm_one_plus(sf, w["workspace_entry.norm_s.weight"])
    na = _np_rms_norm_one_plus(af, w["workspace_entry.norm_a.weight"])
    s_hat = _np_rms_match(ns, af)
    cat = np.concatenate(
        [ns.reshape(*prefix, hc * d), na.reshape(*prefix, hc * d)], axis=-1
    )
    delta = (cat @ w["workspace_entry.entry_a_t"]) @ w[
        "workspace_entry.entry_b_t"
    ]
    delta = delta.astype(np.float32).reshape(*prefix, hc, d)
    gs_tanh = w[f"pass.{pass_idx}.workspace_entry.gs_tanh"].astype(np.float32)
    gm = w[f"pass.{pass_idx}.workspace_entry.gm"].astype(np.float32)
    if drm:
        gm = np.tanh(gm)
        delta = _np_rms_match(delta, af)
    out = af + gs_tanh * (s_hat - af) + gm * delta
    return out.reshape(*prefix, hc * d)


def _np_mixer(w, pass_idx, layer_idx, h, m_prev, hc, d, drm):
    prefix = h.shape[:-1]
    m4 = m_prev.astype(np.float32).reshape(*prefix, hc, d)
    u = _np_rms_norm_one_plus(m4, w[f"mixer.{layer_idx}.norm.weight"]).reshape(
        *prefix, hc * d
    )
    delta = (u @ w[f"mixer.{layer_idx}.mix_a_t"]) @ w[
        f"mixer.{layer_idx}.mix_b_t"
    ]
    delta = delta.astype(np.float32).reshape(*prefix, hc, d)
    x4 = h.astype(np.float32).reshape(*prefix, hc, d)
    odk = w[f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa"].astype(
        np.float32
    )
    gamma = w[f"pass.{pass_idx}.mixer.{layer_idx}.gamma"].astype(np.float32)
    if drm:
        odk = 1.0 + np.tanh(odk - 1.0)
        gamma = np.tanh(gamma)
        delta = _np_rms_match(delta, x4)
    return (odk * x4 + gamma * delta).reshape(*prefix, hc * d)


def _sidecar_meta(num_layers=12, cs=4, ce=8, T=2, mixers=(7,), hc=4, d=32):
    return {
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "num_passes": T,
        "core_start": cs,
        "core_end": ce,
        "hc_count": hc,
        "hidden_size": d,
        "mixer_layers": list(mixers),
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "delta_rms_match": True,
        "loop_cd_omega": 0.0,
        "loop_cd_ref": "first",
        "loop_cd_rms_mode": "per_stream",
    }


def _sidecar_weights(rng, T, mixers, hc, d, rank=8, gate_scale=0.1):
    s = hc * d
    w = {
        "workspace_entry.norm_s.weight": rng.normal(size=(hc, d)).astype(np.float32)
        * 0.01,
        "workspace_entry.norm_a.weight": rng.normal(size=(hc, d)).astype(np.float32)
        * 0.01,
        "workspace_entry.entry_a_t": rng.normal(size=(2 * s, rank)).astype(
            np.float32
        )
        / math.sqrt(2 * s),
        "workspace_entry.entry_b_t": rng.normal(size=(rank, s)).astype(np.float32)
        / math.sqrt(rank),
    }
    for m in mixers:
        w[f"mixer.{m}.norm.weight"] = rng.normal(size=(hc, d)).astype(
            np.float32
        ) * 0.01
        w[f"mixer.{m}.mix_a_t"] = rng.normal(size=(s, rank)).astype(np.float32)
        w[f"mixer.{m}.mix_b_t"] = rng.normal(size=(rank, s)).astype(np.float32)
    for p in range(1, T):
        w[f"pass.{p}.workspace_entry.gs_tanh"] = rng.normal(
            size=(hc, d)
        ).astype(np.float32) * gate_scale
        w[f"pass.{p}.workspace_entry.gm"] = rng.normal(size=(hc, d)).astype(
            np.float32
        ) * gate_scale
        for m in mixers:
            w[f"pass.{p}.mixer.{m}.gamma"] = rng.normal(size=(hc, d)).astype(
                np.float32
            ) * gate_scale
            w[f"pass.{p}.mixer.{m}.one_plus_dkappa"] = (
                1.0 + rng.normal(size=(hc, d)) * gate_scale
            ).astype(np.float32)
    return w


def _write_sidecar(path, meta, weights):
    path = Path(path)
    import json

    (path / "loop_adapter_mlx.json").write_text(json.dumps(meta))
    mx.save_safetensors(
        str(path / "loop_adapter_mlx.safetensors"),
        {k: mx.array(v) for k, v in weights.items()},
    )


class TestLoopAdapter(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.meta = _sidecar_meta()
        self.weights = _sidecar_weights(self.rng, T=2, mixers=(7,), hc=4, d=32)
        self.adapter = LoopAdapter(
            {k: mx.array(v) for k, v in self.weights.items()}, dict(self.meta)
        )

    def test_workspace_entry_matches_reference(self):
        anchor = self.rng.normal(size=(1, 5, 128)).astype(np.float32)
        s_prev = self.rng.normal(size=(1, 5, 128)).astype(np.float32)
        want = _np_workspace_entry(
            self.weights, 1, anchor, s_prev, hc=4, d=32, drm=True
        )
        got = np.array(
            self.adapter.workspace_entry(1, mx.array(anchor), mx.array(s_prev))
        )
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)

    def test_mixer_matches_reference(self):
        h = self.rng.normal(size=(1, 5, 128)).astype(np.float32)
        m_prev = self.rng.normal(size=(1, 5, 128)).astype(np.float32)
        want = _np_mixer(
            self.weights, 1, 7, h, m_prev, hc=4, d=32, drm=True
        )
        got = np.array(self.adapter.mixer(1, 7, mx.array(h), mx.array(m_prev)))
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)

    def test_mixer_identity_on_unlisted_layer(self):
        h = mx.array(self.rng.normal(size=(1, 3, 128)).astype(np.float32))
        m = mx.array(self.rng.normal(size=(1, 3, 128)).astype(np.float32))
        out = self.adapter.mixer(1, 6, h, m)
        self.assertIs(out, h)

    def test_zero_centered_norm_is_used(self):
        # A +1 offset on the stored (zero-centered) norm weight must change
        # the output; a 1-centered read would silently absorb it.
        base = self.adapter.workspace_entry(
            1,
            mx.array(self.rng.normal(size=(1, 2, 128)).astype(np.float32)),
            mx.array(self.rng.normal(size=(1, 2, 128)).astype(np.float32)),
        )
        self.adapter.weights["workspace_entry.norm_s.weight"] += 1.0
        shifted = self.adapter.workspace_entry(
            1,
            mx.array(self.rng.normal(size=(1, 2, 128)).astype(np.float32)),
            mx.array(self.rng.normal(size=(1, 2, 128)).astype(np.float32)),
        )
        self.assertFalse(bool(np.allclose(np.array(base), np.array(shifted))))

    def test_lora_sidecar_rejected(self):
        w = dict(self.weights)
        w["pass.1.layers.5.self_attn.q_proj.a_t"] = mx.zeros((32, 4))
        w["pass.1.layers.5.self_attn.q_proj.b_eff_t"] = mx.zeros((4, 32))
        with self.assertRaises(ValueError):
            LoopAdapter(w, dict(self.meta))


class TestLoopedForward(unittest.TestCase):
    def _model(self, num_layers=12):
        args = _tiny_args(num_layers=num_layers)
        model = Model(args)
        model.eval()
        return model

    def test_make_cache_expands_core_per_pass(self):
        model = self._model()
        with tempfile.TemporaryDirectory() as d:
            _write_sidecar(d, _sidecar_meta(), _sidecar_weights(np.random.default_rng(1), 2, (7,), 4, 32))
            model.load_loop_adapter(d)
        # 4 prelude + 2*4 core + 4 coda = 16 trunk caches.
        self.assertEqual(len(model.layers), 16)
        self.assertEqual(len(model.make_cache()), 16)

    def test_zero_gate_loop_matches_single_pass(self):
        model = self._model()
        ids = mx.array([[3, 5, 7, 9, 11]])
        ref_out = model(ids, model.make_cache())
        with tempfile.TemporaryDirectory() as d:
            meta = _sidecar_meta()
            w = _sidecar_weights(np.random.default_rng(2), 2, (7,), 4, 32)
            for k in list(w):
                if ".weight" not in k:
                    w[k] = np.zeros_like(w[k])
            # Zero-centered norms must stay zero (scale = 1 + w = 1).
            w["pass.1.mixer.7.one_plus_dkappa"] = np.ones((4, 32), np.float32)
            _write_sidecar(d, meta, w)
            model.load_loop_adapter(d)
        loop_out = model(ids, model.make_cache())
        np.testing.assert_allclose(
            np.array(loop_out), np.array(ref_out), rtol=0, atol=0
        )

    def test_looped_forward_changes_output(self):
        model = self._model()
        ids = mx.array([[3, 5, 7, 9, 11]])
        ref_out = model(ids, model.make_cache())
        with tempfile.TemporaryDirectory() as d:
            _write_sidecar(
                d, _sidecar_meta(), _sidecar_weights(np.random.default_rng(3), 2, (7,), 4, 32)
            )
            model.load_loop_adapter(d)
        cache = model.make_cache()
        out = model(ids, cache)
        self.assertEqual(out.shape, ref_out.shape)
        self.assertFalse(
            bool(np.allclose(np.array(out), np.array(ref_out), atol=1e-5))
        )
        # Each pass keeps its own cache objects; the attention caches of both
        # passes advanced by the same token count.
        self.assertIsNot(cache[7], cache[11])
        self.assertEqual(cache[7][0].offset, ids.shape[1])
        self.assertEqual(cache[11][0].offset, ids.shape[1])

    def test_short_cache_rejected(self):
        model = self._model()
        with tempfile.TemporaryDirectory() as d:
            _write_sidecar(
                d, _sidecar_meta(), _sidecar_weights(np.random.default_rng(4), 2, (7,), 4, 32)
            )
            model.load_loop_adapter(d)
        with self.assertRaises(ValueError):
            model(mx.array([[1, 2, 3]]), model.make_cache()[:-1])


if __name__ == "__main__":
    unittest.main()
