# kernels/: the Triton kernel behind each Triton kit

A "region" is a folder with `program.bin` and `manifest.json` (what `ATLAS_TRITON_REGION` points at). Sources are `@triton.jit` build scripts or tuners.
Scratch paths that were in the scripts and manifests (`loc` fields) were replaced by placeholders: `FULL_FLOW`, `WORK` and `PERF_MATMUL_EXPORT`
are environment variables the tuners read (see `../COMMANDS.md`). Replacing the `loc` text in `manifest.json` leaves the kit `chip.elf` byte-identical (checked on perf matmul).

| Folder | Source | Used by | triton-atlas commit |
|---|---|---|---|
| `perf-matmul-tuned/` | `kernel_source_tune.py` (case `perf-matmul`), `candidate.json`, `manifest.json`, `program.json`, `program.bin` (BM64 BN256 BK128, 2 programs, md5 ba6e1a1d...) | perf matmul Triton-both, fixes-only, rowpack | main d799bbd |
| `perf-matmul-default/` | same tuner, BM32 BN32 BK32 (32 programs) | perf matmul default-both | main d799bbd |
| `perf-matmul/sweep.json` | the 24-configuration sweep | tuned vs default choice | main d799bbd |
| `k256-tuned-d799/` | `kernel_source_tune.py`, `candidate.json` (256x128 block, bias on MXU1) | 256x256 bias-on-MXU1 kit | main d799bbd |
| `autotune-79fd101/` | `kernel_source_tune.py` (cases `k32`, `k32-256x256`, `vlm_k_proj-m65`), `kernel_source_tune_looped.py`, `sweep-fp8-*.json` (config lists), `<case>/<config>/candidate.json` | K32 fused, 256x256 default/tuned/rank check, k_proj default/tuned/rank check/looped | dev/fp8-load-fold 5d33aa8 (= main 53180ad + PR #27); looped candidate: main 8a1d535 |
| `k32/k32_region.py`, `k32/k32_mm.py` | hand-written fused (qlinear+bias+ReLU) and matmul-only K32 kernels | K32 route B (fused compiles to the same image as the autotune K32 default) | main 53180ad [inferred: worktree used for the 79 builds] |
| `k256/k256_mm.py` | 256x256x32 matmul-only, one program per 32-column tile | 256x256 matmul-only kits | main 53180ad [inferred] |
| `k2048/tri.py`, `k5632/tri2.py`, `k5632/es2.py` | 64-panel unseeded tile; seeded 63- and 49-panel tiles (`tri2.py OUT panels seeded`); `es2.py` checks the chained K=5632 tile on the model | K=2048, K=5632 | `tri.py`: main 53180ad [inferred]; `tri2.py` seeded tiles: after #30 (0d0bb17), worktree now at d799bbd [inferred] |
| `softmax/sm_32x64.py` | 32x64 BF16 row softmax, `add_rounding="truncate"` | softmax kit | main 53180ad [inferred] |
| `decoder/` | tuners for the decoder-layer shapes, sweeps, `candidates/*/candidate.json` | decoder Triton kits (not measured yet) | see each `candidate.json` |

How to run a tuner: `COMMANDS.md` section 4. `program.json` and `manifest.json` carry no scratch paths other than the replaced `loc` text.
