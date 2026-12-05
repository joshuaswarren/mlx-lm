# Linux Vulkan A/B: baseline vs DFlash2 on M1 Max (asahi) and Arc Pro B60

Date: 2026-12-05. Host: a lab 16-inch M1 Max unit, G13C, 62 GB unified
memory, dual GPU (Apple M1 Max via the system asahi ICD; Intel Arc Pro
B60 via `intel_icd`).

- source commit: this PR head (verified at f0b35d4 + e5b4244-equivalent
  tree synced to the host)
- stack: `mlx_omarchy 0.32.4.dev...+8791288e2` wheel in a clone of the
  host omarchy venv; this tree via `PYTHONPATH`
- target: `Qwen4-35B-A3B-oQ4e-mtp` over the shared weights mount (33 GB
  file; ~22.4 GB device-resident after the PLE host park)
- draft: `Qwen4-35B-A3B-Dflash2` over the shared weights mount
- exact command: `python prof_dflash.py <bs>` / `python smoke3.py` —
  `generate_step` vs `dflash_generate_step`, same code prompt, 128
  tokens, one warm pass per arm
- numerical result: coherent text on both GPUs; greedy ids diverge from
  sequential (first diff index 19 on asahi) - the same bf16 verify-path
  drift documented in the M1 Ultra receipt, not a Linux-specific defect.

## M1 Max (asahi ICD) row

- baseline 20.8, dflash 18.4 tok/s (haiku prompt); code prompt 21.5 ->
  20.9; essay 21.6 -> 19.4. Break-even to slightly negative: draft block
  sits at the adaptive floor bs=3 (~40% accept), and the verify pass cost
  does not amortize at that accept rate on this backend.
- Memory note: the 33 GB oQ4e checkpoint is at the edge of the asahi
  heap (31.18 GiB advertised); `vkAllocateMemory` failures appear at
  ~26 GB committed. The aurora kernel `refused` counter does increment on
  these failures; `user_committed` under `client_limit` (33.4 GB) at the
  failure point, so the binding limit is inside the kernel driver's own
  accounting, not the published per-client cap. `client_mem_limit_pct`
  and `mem_limit_pct` exist in the module but are not exposed under
  `/sys/module/aurora/parameters/`, so they cannot be tuned at runtime.

## Arc Pro B60 row

- env: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`
  `MLX_OMARCHY_ALLOW_NON_APPLE=1`
  `MLX_OMARCHY_VRAM_WEIGHTS=<target dir>` `MLX_OMARCHY_PLE_PARK=1`
- weights stage into the 23.66 GiB device-local heap via the 4 MiB DMA
  path; PLE tables stay parked on the host (the resident path wants a
  single 10.7 GB table, which does not fit usable VRAM).
- baseline 8.5-8.7, dflash bs=8 8.9-9.1, bs=12 8.9-9.1 tok/s (+5%).
  `mean_accept=1.13` - the draft is near its accept floor on this prompt;
  the delta is small but reliably positive, and the full bench completes
  with no allocation failures.
- Absolute rate is ~2.4x below the asahi GPU on the same model; kernels
  on this device class are unoptimized. The run proves the >31 GiB-heap
  asahi path is not required for this checkpoint on this host.
