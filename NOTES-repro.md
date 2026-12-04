# Route B reproduction folder (2026-12-04)

**Outcome.** Triton kernels, inserted into atlascc's unchanged `deploy` through a local overlay of atlas-mlir's `atlas_mlir_native` package ("route B"),
pass atlascc's own gate on every kit (PACKAGED, positive EXACT, one-byte negative MISMATCH, same reference hash as native) and run on
**FireSim TL100 (FPGA, not silicon)**. The clearest win is atlascc's `perf_kernels:matmul` (x[1,64,256] @ W[256,512]): with the same host fixes on both sides, the
Triton kit runs the whole program **2.10x faster** (16,655,914 vs 34,967,127 cycles) and Atlas time **2.59x faster** (2,322,320 vs 6,006,046), with 2 launches instead of 32.
The 256x256x32 linear is 2.43x faster whole run (9,648,081 vs 23,478,913). Not every kit wins: SmolVLA k_proj (65x960x320) is faster on Atlas (1.48x) but was slower whole run
until the row-copy host packer (suite P: 44.7 M vs native-both 63.7 M, 1.43x faster).
Numbers below come from the F2 uartlogs in `logs/` (C_run = `ATLAS STATUS 0 CYCLES`, C_atlas = `ATLAS PMU core.run_cycles`). Spike or model numbers appear nowhere in the tables; model cycles are only in `kernels/*/candidate.json`.

## What route B is

`ATLAS_TRITON_REGION=<folder with program.bin + manifest.json>` makes the overlay replace the device program of an atlascc kernel with a Triton-compiled image.
Everything else is atlascc's deploy: export, reference evaluator (hash-bound), gate, link, kit. Three modes:
- fused: the qlinear + bias + ReLU group is one Triton program (K32);
- matmul-only: the Triton image replaces the matmul tile, atlascc's host epilogue stays;
- region: one Triton grid computes the whole linear (256x256, k_proj, perf matmul), so atlascc's per-32x32-tile launches become a few launches.
Credit: overlay base atlas-mlir 79fd101 (as installed by atlascc ac46752); exporters from atlascc feat/atlas-perf 8c7b151 `examples/perf/perf_kernels.py`; kernels built with triton-atlas d799bbd (perf matmul), 53180ad/5d33aa8/8a1d535 (earlier kits, see `kernels/README.md`); `overlays/trees/ov79v6` etc. carry `bias_route.py`, copied from triton-atlas d799bbd `python/triton_atlas_backend/boundary.py` lines 41-242.

## What each overlay does (details: `overlays/README.md`)

| Overlay | Change |
|---|---|
| `ov79` | route B itself (selection, grid, matmul-only mode, slot packer) |
| `ov79fix` | host fixes 1+2: memcpy fast path for plain-copy slots; row-replicated scale/bias tiles, constant bias tiles built at publish |
| `ov79both` | two fixes that help native as much as route B: IMEM image load moved to bind, table-driven FP8 quantize |
| `ov79v6`, `ov79both6` | manifest schema 6 (bias on MXU1 kernels) |
| `ov79dl` | reference-evaluator site-id lookup fix (decoder layer) |
| `ov79dlm` | row-copy packer ("rowpack") and several regions per application |
| `ov79k`, `ov79k2` | long K: Triton tile images keyed by K segment; seeded segments |
| `ov79sm` | device softmax region |

## What counts as the win

Only two things count: the **device program** (block size, DRAM traffic, an epilogue on the VPU) and the **launch count** (one Triton grid instead of atlascc's per-tile launches).
The host fixes (`ov79fix`, `ov79both`, `ov79dlm`) are parity: they remove route B's own packing overhead, and the shared ones also speed up native. So whole-run comparisons are
either route B unfixed vs stock native, or **both improved** pairs: route B and native both on the shared host fixes ("both" variants, suites M, N, P).
Block size is where the 256x256 and perf matmul wins come from (the 32x32x32 Triton kits on the same launch count are not faster: perf matmul default-both 43.2 M vs native-both 35.0 M).

Caveats: TL100 FireSim is an FPGA image with its own DRAM model, not silicon. Atlas time is about 99% DMA fence wait on these kits, so DRAM traffic sets it. A Triton program that is 11.8% faster on the model
is 3.5% faster on FireSim (K=2048). m65 and K=5632 are about parity or slower whole run. The softmax pair has different references by design (device policy vs host `expf`), each matched exactly.

## Results (every measured kit; chip.elf md5 is the first 8 hex digits, full values and paths in `kits.tsv`)

**K32**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| I | native stock | 316,495 | 52,185 | `b49a2ffb` |
| I | route B fused, unfixed | 614,028 | 101,685 | `34d43637` |
| L | route B fused, host fixes 1+2 | 384,730 | 106,793 | `fd590588` |
| L | route B matmul-only, fixes 1+2 | 332,596 | 51,964 | `04000bc8` |
| M | native + shared host fixes | 331,519 | 50,333 | `8fdde64d` |
| M | route B fused, both improved | 369,079 | 105,863 | `4f6a97a2` |
| M | route B matmul-only, both improved | 346,045 | 51,792 | `ac823294` |

**256x256x32 linear (+bias+ReLU)**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| I | native stock | 23,630,299 | 2,877,559 | `087d3879` |
| I | route B default 32^3, unfixed | 31,912,848 | 6,381,235 | `0f031bc2` |
| I | route B tuned 256x128x32, unfixed | 16,669,124 | 1,522,986 | `d7378889` |
| I | route B rank check 32x64x32, unfixed | 30,289,165 | 5,239,852 | `4abb69f4` |
| I | route B matmul-only, unfixed | 27,831,595 | 1,160,983 | `e33a985a` |
| L | route B default, fixes 1+2 | 17,960,500 | 6,490,411 | `1f845d30` |
| L | route B tuned, fixes 1+2 | 9,976,334 | 1,524,533 | `566cbe59` |
| M | route B tuned, fixes 1+2 (same kit rerun) | 9,976,334 | 1,524,533 | `566cbe59` |
| L | route B rank check, fixes 1+2 | 17,179,238 | 5,293,170 | `52222f41` |
| L | route B matmul-only, fixes 1+2 | 27,070,652 | 1,163,928 | `b4f8485e` |
| M | native + shared host fixes | 23,478,913 | 2,867,130 | `9e4a6a74` |
| M | route B default, both improved | 18,286,651 | 6,409,444 | `e5c1f43d` |
| M | route B tuned, both improved | 9,648,081 | 1,523,455 | `79b6647f` |
| M | route B rank check, both improved | 17,307,658 | 5,306,467 | `4d858dda` |
| M | route B matmul-only, both improved | 26,783,350 | 1,166,977 | `507d1c2e` |
| M | route B tuned 256x128, bias on MXU1, fixes 1+2 | 9,598,997 | 1,692,271 | `df2b3596` |

**perf: SmolVLA k_proj 65x960x320 (no bias)**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| I | native stock | 63,900,859 | 18,052,064 | `1ec5969a` |
| I | route B default 32^3, unfixed | 148,464,334 | 17,948,599 | `ecac1504` |
| I | route B tuned 64x64x64 (128 slots), unfixed | 93,895,541 | 12,175,154 | `d65f8e92` |
| K | route B looped k-loop, unfixed | 148,120,673 | 18,468,379 | `5814f83e` |
| L | route B default, fix 2 (fast path off at row stride 960) | 122,945,825 | 17,955,411 | `1e7f116f` |
| L | route B looped no-flag, fix 2 | 83,129,771 | 12,279,739 | `a7c8209a` |
| M | route B tuned, fix 2 | 80,291,426 | 12,179,364 | `d9b25ae6` |
| M | native + shared host fixes | 63,714,388 | 17,961,432 | `db984acc` |
| M | route B default, both improved | 124,869,440 | 17,973,154 | `1fabe32b` |
| M | route B tuned, both improved | 79,481,342 | 12,174,312 | `4dee1b25` |
| P | route B tuned, both improved, row-copy packer | 44,712,403 | 12,188,054 | `8c2656a0` |

**K=2048 linear**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| L | native stock | 47,184,624 | 9,887,418 | `e15be628` |
| L | route B Triton 64-panel tile, stock host | 46,570,609 | 9,541,768 | `521d6515` |

**K=5632 linear**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| M | native stock | 124,666,720 | 27,488,069 | `f3c8ce50` |
| M | route B Triton tiles 64/63s/49s, stock host | 123,108,655 | 26,567,955 | `a94abc48` |

**softmax 32x64**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| L | native: host softmax | 1,472,432 | 92,197 | `0c35cf9f` |
| L | route B Triton softmax on device | 950,764 | 179,608 | `42827b71` |

**perf_kernels:matmul 64x256->512**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| N | native stock | 34,929,309 | 6,045,494 | `8e358dbc` |
| N | native + shared host fixes | 34,967,127 | 6,006,046 | `7294b8bd` |
| N | route B tuned, both improved (2 launches) | 16,655,914 | 2,322,320 | `a01af1e8` |
| N | route B tuned, fixes 1+2 | 16,619,053 | 2,316,455 | `1f290d76` |
| N | route B default 32^3, both improved (32 launches) | 43,208,983 | 6,519,583 | `264b95dd` |
| P | route B tuned, both improved, row-copy packer | 10,982,584 | 2,323,737 | `2dacdf0b` |

**perf_kernels:decoder_layer (TinyLlama width, seq 32)**

| suite | variant | C_run | C_atlas | chip.elf md5 |
|---|---|---:|---:|---|
| O | native + shared host fixes | 4,256,768,629 | 837,647,759 | `41a5ee12` |

Pending (kits built, no FireSim run yet): decoder-layer s512 pair and k_proj rank check 32x32x64; see `kits.tsv` rows with uartlog `pending`.
The decoder layer (TinyLlama width, seq 32) has only the native-both run (4,256,768,629 cycles); its Triton kits are not built yet.

## Files map

| Path | Content |
|---|---|
| `COMMANDS.md` | tested commands to rebuild the perf matmul pair; placeholders defined at the top |
| `triton-atlas-env.sh` | environment for building kernels with triton-atlas d799bbd |
| `kits.tsv` | one row per kit: suite, workload, variant, kit path, chip.elf md5, expected.npz sha256, overlay, kernel script, triton-atlas commit, uartlog |
| `kits/` | each measured kit's `kit/` folder (chip.elf, window.bin, loader files, negative kit), `deploy-status.json`, `exact.log`, `kit-preflight.json` |
| `logs/` | FireSim uartlogs, file names unchanged |
| `overlays/` | diffs, `README.md`, `trees/*.tar.gz` (full overlay packages) |
| `kernels/` | Triton build scripts, tuners, candidate.json files, regions of the perf matmul kits |
| `exporters/` | export scripts and `README.md` (deviations from atlascc's perf_kernels) |
| `platform/` | staged FireSim TL100 PMU platform folder (from Merlin fb6ddf93c) |
| `plots/` | slide PNGs drawn from the logs, with their `README.md` |

## Reproduce

Follow `COMMANDS.md`. Verified by rebuilding with only this folder's files plus atlascc and triton-atlas: perf matmul native-both `chip.elf` md5 `7294b8bd218381dcfb75f66bd2cb1f5e`,
Triton-both with `ov79both6` `a01af1e8b452fa80519085dcbfe80fe2`, rowpack with `ov79dlm` `2dacdf0b6213c934f7c7578193ca582f`, and the tuned kernel image `program.bin` md5 `ba6e1a1d40ba9d527195230c47b874be`; all equal the measured kits.

## Known gaps

- `kits/` files are byte copies of the original kits. About 45 JSON files in them (`reference/reference.json`, `source-reference.json`, `application/tiles/*/triton-kernel.json`) record the build machine's temporary folders and
  triton-atlas worktree paths as provenance text. They were left unedited because `kit/SHA256SUMS` covers them; they are not inputs to anything here.
- Unmapped or inferred cells in `kits.tsv`: triton-atlas commits marked `[inferred]` (no `candidate.json` for those hand-written kernels); stock-native rows have no overlay or kernel (by design); the build scripts of `sm-32x64-native-tl100` do not say whether it ran with no overlay or with `ov79sm` (both give the host softmax).
- The uartlog to kit mapping is by kit name (the FireSim program names are `p26-...-<test>.elf`, which carry no md5); full md5 equality was only cross-checked against the md5 prefixes recorded for each kit.
- The 256x256x32 linear is exported by `exporters/export_k32_256.py` (found through the bundle's provenance); the exporter of the SmolVLA bundle is `exporters/export_smolvla_linear.py`.
