# M1 Ultra (Mac Studio) A/B: baseline vs DFlash2 block-diffusion decode

Date: 2026-12-05. Host: a lab Mac Studio, M1 Ultra, Metal backend.

- source commit: the dflash2 port chain (f364800 on branch
  w9D/dflash2-port; same code as this PR head modulo the rebase onto the
  PLE-gate commits and the black reformat)
- stack: this tree, `PYTHONPATH=<checkout>`, stock mlx Metal build
- target: `mlx-community/Qwen4-35B-A3B-4bit` (HF cache, ~30 GB). The 4-bit
  conversion ships no MTP head weights while the config declares
  `text_config.mtp_num_hidden_layers: 1`, so the load passes
  `model_config={"text_config": {"mtp_num_hidden_layers": 0}}`.
- draft: `RadixArk/Qwen4-35B-A3B-Dflash2` (790 MB checkpoint)
- exact command: `python smoke_dflash.py` — `generate_step` vs
  `dflash_generate_step` on the same greedy prompt, 128 tokens each, one
  warm pass per arm before timing
- numerical result: coherent text on both arms; greedy ids diverge at
  index 4 (a near-tie argmax: top logits 20.375 vs 20.0/20.375). The
  multi-token verify forward takes different kernel paths than the S==1
  decode forward, so bf16 near-ties flip; upstream mlx-lm's MTP
  speculative path has the same drift. Bit-parity needs the row-exact
  quantized-matmul verify machinery (not ported).
- timing: baseline 15.7 tok/s; dflash 25.0 tok/s (+59%), adaptive block
  sizing from `dflash_initial_block_size=3`
- verification internals: `accept_lens`/`draft_lens` populated each
  round; GDN rollback uses the per-token `_spec_history` checkpoints
  (O(1) rewind, zero replay forwards)

## Divergence forensics

- `_spec_history` armed forwards are bit-identical to sequential decode
  at the same position for a 3-token block (probe: same prefix, per-row
  comparison).
- Post-rewind effective cache state matches sequential for layers 0-4 and
  drifts (up to ~2.0 abs) from layer ~9 down - numeric drift in the
  multi-token verify pass, not a state-restore bug; the causal mask and
  per-slot histories verify clean.
