# COMMANDS: rebuild one kit pair from scratch

Pair rebuilt here: atlascc `perf_kernels:matmul` (x[1,64,256] @ W[256,512]), native-both and Triton-both
(`chip.elf` md5 `7294b8bd218381dcfb75f66bd2cb1f5e` and `a01af1e8b452fa80519085dcbfe80fe2`). The same steps build every
other row of `kits.tsv`: change the exporter, the region folder and the overlay tarball named in its row.

All commands are bash. Run them from this folder (the one holding `COMMANDS.md`).

## Placeholders

Paths inside this folder are relative. Only things outside it are placeholders:

| Placeholder | Meaning | Value on the machine these kits were built on |
|---|---|---|
| `<ATLASCC>` | atlascc checkout with its install done (`<ATLASCC>/activate`); stack: atlascc ac46752 install, atlas-mlir 79fd101, Merlin fb6ddf93c | `/bwrcq/C/jonathan.l/bringup/atlascc` |
| `<TRITON_ATLAS>` | triton-atlas checkout at commit d799bbd (main, PR #31), with `.venv` and `build/` made | `/bwrcq/C/jonathan.l/bringup/triton-atlas/.claude/worktrees/acc-seed-trial` |
| `<LLVM_INSTALL>` | the LLVM install `<TRITON_ATLAS>` was built against | `/bwrcq/B/jonathan.l/llvm/install-b010a18d` |
| `<PERFMODEL_BIN>` | penguin-perfmodel `npu-model-rs` at bb2d5cd, built with `--features rtl-numerics` | `/bwrcq/C/jonathan.l/bringup/triton-atlas/.claude/worktrees/launcher/build/perfmodel/release/npu-model-rs` |
| `<FULL_FLOW>` | folder holding the native kits (the kernel tuner reads the native kit's expected output) | `/bwrcq/C/jonathan.l/bringup/build/full-flow` |
| `<WORKDIR>` | a fresh empty folder for your outputs | any |

Set them once:

```bash
REPRO=$PWD
ATLASCC=/bwrcq/C/jonathan.l/bringup/atlascc
TRITON_ATLAS=/bwrcq/C/jonathan.l/bringup/triton-atlas/.claude/worktrees/acc-seed-trial
LLVM_INSTALL=/bwrcq/B/jonathan.l/llvm/install-b010a18d
PERFMODEL_BIN=/bwrcq/C/jonathan.l/bringup/triton-atlas/.claude/worktrees/launcher/build/perfmodel/release/npu-model-rs
FULL_FLOW=/bwrcq/C/jonathan.l/bringup/build/full-flow
WORKDIR=<a new empty folder>
mkdir -p "$WORKDIR"
```

## 1. Environment

atlascc (export, deploy, gate). Under bash:

```bash
source "$ATLASCC/activate"
unset PYTHONPATH ATLAS_TRITON_REGION
```

triton-atlas d799bbd (only to rebuild a kernel; `kernels/*/program.bin` is the result of this step). Use a separate shell,
because it activates another venv:

```bash
printf '#!/bin/sh\nexec %s "$@" --interlocked\n' "$PERFMODEL_BIN" > "$WORKDIR/npu-il"; chmod +x "$WORKDIR/npu-il"
export TRITON_ATLAS LLVM_INSTALL PERFMODEL="$WORKDIR/npu-il"
source "$REPRO/triton-atlas-env.sh"      # venv + build/bin on PATH, LLVM_INSTALL_DIR, PENGUIN_PERFMODEL, TRITON_ATLAS_TARGET=npu
```

## 2. Export the bundle

```bash
python "$REPRO/exporters/exp_perf_matmul.py" "$WORKDIR/export-root"      # the folder must not exist
```

Result: `$WORKDIR/export-root/{export,fx,bundle_manifest.json,verify_bundle.json}`. Deviations from atlascc's
`perf_kernels.py` are listed in `exporters/README.md`. Weights (`export/model.safetensors`) and `policy.json` came out
byte-equal to the original export when this was repeated; `export/manifest.json` and `bundle_manifest.json` differ (they carry run metadata);
the kit `chip.elf` is still byte-equal (section 7).

## 3. Platform folder (FireSim TL100 PMU profile)

The deploy refuses `f2_pmu=True` unless a staged `platform/` sits next to `export/` (atlas-mlir `deployment_pmu.py`
`export_profile`). `platform/` in this folder is that folder:

- `platform.json` is the `firesim-atlas-tl100` row of ucb-bar/merlin `examples/designs/atlas/sims/fpga-sim.json` at fb6ddf93c, unchanged
  (the deploy checks that it equals Merlin's own row);
- `sw/pmu_check-src/*.h` are the counter headers of the FireSim image; their sha256 must equal `build.bundle_sha256` in `platform.json`.

```bash
mkdir -p "$WORKDIR/export-root/platform"
cp -r "$REPRO/platform/." "$WORKDIR/export-root/platform/"
```

## 4. Build the kernel (Triton tuned image: BM64 BN256 BK128, 2 programs, program.bin md5 ba6e1a1d40ba9d527195230c47b874be)

Skip this step to use the shipped region folder `kernels/perf-matmul-tuned/` (`program.bin` + `manifest.json`).

**Build only the known winner (no sweep, no autotune; about 8 s).** `CONFIG` names one configuration; the script compiles it,
runs it once on penguin-perfmodel, byte-checks its output against atlascc's expected output, and writes its folder:

```bash
# in the triton-atlas shell of section 1
export FULL_FLOW PERF_MATMUL_EXPORT="$WORKDIR/export-root"
cd "$REPRO/kernels/perf-matmul-tuned"
CONFIG=bm64-bn256-bk128-mxu1 OPERANDS=fp8 INTERLOCKED="$WORKDIR/npu-il" \
  python kernel_source_tune.py perf-matmul "$WORKDIR/kbuild-winner"
md5sum "$WORKDIR/kbuild-winner/bm64-bn256-bk128-mxu1/program.bin"   # expect ba6e1a1d40ba9d527195230c47b874be
cd "$REPRO"
```

The printed line must say `"exact": true, "mismatched": 0`. The default image is the same command with
`CONFIG=bm32-bn32-bk32-mxu1` (md5 `91f35918bb0fc7bb58f2c0418d8b82ea`). `manifest.json` equals the shipped one except for the absolute
path prefix in its source-location (`loc`) fields. Then deploy with
`ATLAS_TRITON_REGION="$WORKDIR/kbuild-winner/bm64-bn256-bk128-mxu1"` (section 6).

**Or rerun the whole sweep and autotune** (how the winner was chosen):

```bash
# in the triton-atlas shell of section 1
export FULL_FLOW PERF_MATMUL_EXPORT="$WORKDIR/export-root"
cd "$REPRO/kernels/perf-matmul-tuned"
UNITS=mxu1 OPERANDS=fp8 INTERLOCKED="$WORKDIR/npu-il" \
  python kernel_source_tune.py perf-matmul "$WORKDIR/kbuild-out"
md5sum "$WORKDIR/kbuild-out/bm64-bn256-bk128-mxu1/program.bin"     # expect ba6e1a1d...
cd "$REPRO"
```

This sweeps every configuration (byte-checked against `$FULL_FLOW/perf-matmul-native-tl100`'s expected output) and writes one
folder per configuration; the region folder is the chosen one (`program.bin`, `manifest.json`). The default 32x32x32 image
is `kernels/perf-matmul-default/`.

## 5. Apply the overlay

Untar the tree and put its parent on `PYTHONPATH`. The tree is a complete `atlas_mlir_native` package that shadows the installed one:

```bash
mkdir -p "$WORKDIR/ov-both6"
tar -xzf "$REPRO/overlays/trees/ov79both6.tar.gz" -C "$WORKDIR/ov-both6"      # creates $WORKDIR/ov-both6/atlas_mlir_native
export PYTHONPATH="$WORKDIR/ov-both6"
```

To rebuild from the diffs instead of the tarball, see `overlays/README.md`.

## 6. Deploy

Native-both (no region; the overlay's host fixes apply to native too):

```bash
source "$ATLASCC/activate"
export PYTHONPATH="$WORKDIR/ov-both6"
export ATLAS_F2_PMU_PLATFORM="$WORKDIR/export-root/platform/platform.json"
unset ATLAS_TRITON_REGION
python -c "from atlas_mlir.deploy import deploy; from atlascc.runner import tools; print(deploy('$WORKDIR/export-root/export', out='$WORKDIR/native-both', f2_pmu=True, runner_tools=tools()))"
```

Triton-both (same, with the region folder):

```bash
export ATLAS_TRITON_REGION="$REPRO/kernels/perf-matmul-tuned"      # or $WORKDIR/kbuild-winner/bm64-bn256-bk128-mxu1 (section 4)
python -c "from atlas_mlir.deploy import deploy; from atlascc.runner import tools; print(deploy('$WORKDIR/export-root/export', out='$WORKDIR/triton-both', f2_pmu=True, runner_tools=tools()))"
```

Row-copy packer variant (rowpack, kit `2dacdf0b...`): same Triton-both command with `ov79dlm.tar.gz` untarred and on `PYTHONPATH`.

## 7. Gate check (for each output folder `OUT`)

```bash
OUT=$WORKDIR/triton-both
python -c "import json;print(json.load(open('$OUT/deploy-status.json'))['status'])"   # PACKAGED
tail -1 "$OUT/exact.log"                                    # PASS positive EXACT; negative executed output MISMATCH
sha256sum "$OUT/reference/expected.npz"                     # 403a31e2343b4978adee... (same for native and Triton)
strings "$OUT/kit/chip.elf" | grep -c '^ATLAS'              # 4 (STATUS, PMU, HASH, COMPLETE)
md5sum "$OUT/kit/chip.elf"                                  # 7294b8bd... native-both, a01af1e8... Triton-both
```

The full `expected.npz` sha256 is in `kits.tsv`. Shipped copies of each measured kit's `kit/` folder are under `kits/`.

## Other kits

| Kit family | Exporter | Overlay tarball | Region |
|---|---|---|---|
| K32, 256x256 (+bias, ReLU), SmolVLA k_proj | `exporters/README.md` (K32: atlascc `examples/export_k32.py`; 256x256: `exporters/export_k32_256.py`; k_proj: `exporters/export_smolvla_linear.py OUT vlm_k_proj 65`) | `ov79`, `ov79fix`, `ov79both` (see `kits.tsv`) | `kernels/autotune-79fd101/` scripts; regions rebuilt with `kernel_source_tune.py <case> <out>` |
| K=2048 / K=5632 | `exporters/exp2048.py OUT 2048 256` / `... 5632 256` | `ov79k` / `ov79k2` | `kernels/k2048/tri.py`, `kernels/k5632/tri2.py`; regions are keyed folders `p64-unseeded/`, `p63-seeded/`, `p49-seeded/` |
| softmax 32x64 | `exporters/export_softmax.py` | `ov79sm` | `kernels/softmax/sm_32x64.py` |
| decoder layer (native kits only so far) | `exporters/exp3.py`, `exp3s.py` | `ov79dl`, `ov79dlm` | `kernels/decoder/` |

Where a row of `kits.tsv` has an empty cell, that item could not be mapped (see `NOTES-repro.md`).
