# Atlas roofline baselines

This branch defines two bounded measurements. They answer different questions
and should be reported together.

## Baseline constants

The default hardware specification is the pinned `npu-model` timing provider:

| quantity | baseline |
| --- | ---: |
| tile | 32 × 32 |
| active MXUs | 1 (MXU0) |
| MXU work | 1,024 MACs/cycle = 2,048 FLOPs/cycle |
| clock | 500 MHz |
| DRAM read/write | 682 / 738 MB/s |

The one-MXU number is a saturation ceiling, not a prediction that every
kernel reaches it. The memory ceiling uses the provider's read/write rates and
the measured boundary traffic. Change the constants only when the model/RTL
revision changes, and record the override in the report.

## 1. FX arithmetic-intensity roofline

Run this before Atlas lowering, on a Torch module or an existing FX graph:

```sh
PYTHONPATH=python .venv/bin/python tools/roofline.py fx \
  --module /path/to/model.py:Model \
  --input-shape 1x3x224x224 \
  --output build/roofline/fx.json
```

The analyzer counts the FLOPs of matmul/linear/convolution, elementwise and
reduction nodes when their shape metadata is available. It reports unknown
nodes instead of silently dropping them; `--strict` turns that report into a
failure. Bytes are an operator-traffic estimate: every tensor operand is read
and every tensor result is written. This is intentionally conservative before
fusion and is the number to compare with the model-backed result after Atlas
lowering.

## 2. Emitted-stream FLOP utilization

After `atlas-emit --program-json`, analyze the actual stream:

```sh
PYTHONPATH=python .venv/bin/python tools/roofline.py program \
  --input build/autotune/program.json \
  --cycles 3342 \
  --output build/roofline/program.json
```

The program path counts MXU contractions and VPU floating work, uses the
kernel manifest for input/output slot bytes, and computes:

```text
achieved_flops_per_cycle = total_flops / measured_cycles
one_mxu_flop_utilization = achieved_flops_per_cycle / 2048
```

It also reports the compute-bound and DRAM-bound cycle estimates and the
roofline bound. A program without a manifest falls back to one tile per DMA;
use `--tile-bytes` only for an explicitly known boundary format.

These reports do not compare numerical outputs. Guard-region checks remain a
separate structural validation in the autotuning path.

## Scope and acceptance criteria

The initial roofline work is complete when:

1. an FX graph emits FLOPs, bytes, intensity, and unknown-op diagnostics;
2. an emitted Atlas stream emits FLOPs, boundary bytes, modeled roofline
   cycles, and one-MXU utilization when cycles are supplied; and
3. both reports preserve the hardware assumptions and can be rerun on BWRC
   against the same pinned model revision.

The reports are accounting baselines. They do not claim that FX operator bytes
equal post-fusion DRAM traffic; that gap is precisely what the second report
measures.

## atlascc perf for autotuning runs

With the reviewed `ucb-bar/atlascc` checkout at
`a720c6c9de360406139b8eebeb10b51030c70d10` on `PYTHONPATH`, use the matrix
report and provenance from the same simulator run. The optional plot uses
atlascc's matplotlib extra.

```sh
PYTHONPATH="$ATLASCC_ROOT/src" python tools/demo/atlascc_perf.py \
  build/roofline-alignment/representative-matrix.json \
  --provenance build/roofline-alignment/provenance.json \
  --atlas-mlir "$ATLAS_MLIR_ROOT" --npu-model "$ATLAS_MODEL_ROOT" \
  --model-macs attention_qk32=32768 --model-macs residual32=0 \
  --out build/roofline-alignment/atlascc --plot
```

Each attention variant has one logical 32 × 32 × 32 contraction. The residual
variants have no logical MXU work. Supply the logical MAC count independently
of the emitted instruction count. Without it, the adapter can still report
executed work and HFU.

For the full matrix, run the matrix without any `--only` filters. With the
verified toolchain paths configured, record its report and matching
provenance. Pass the full workload census to the same adapter:

```sh
PYTHONPATH="$ATLASCC_ROOT/src" python tools/demo/atlascc_perf.py \
  build/roofline-alignment/full/matrix.json \
  --provenance build/roofline-alignment/full/provenance.json \
  --atlas-mlir "$ATLAS_MLIR_ROOT" --npu-model "$ATLAS_MODEL_ROOT" \
  --model-macs add16=0 --model-macs mlp32=32768 --model-macs row_reduce32=0 \
  --model-macs softmax16=0 --model-macs softmax32=0 --model-macs exp16=0 \
  --model-macs recip16=0 --model-macs attention_qk32=32768 --model-macs residual32=0 \
  --model-macs layernorm_center32=0 --model-macs patch_projection32=32768 \
  --model-macs action_head32=32768 --out build/roofline-alignment/full/atlascc --plot
```

The four MXU workloads each contain one logical 32 × 32 × 32 contraction.
The other eight workloads contain no MXU MACs. The consolidated
`summary.csv` and `summary.json` keep one row per candidate, including failures
and unavailable metrics. Speedup versus baseline divides the first
candidate's cycles by the candidate's cycles. The autotuning plot compares
the selected candidate with the slowest accepted variant. A failed baseline
leaves its comparison unavailable. The roofline figure displays selected
MXU candidates, and its JSON retains every eligible point.

Each candidate directory contains an atlascc binary input, its ISA view and
compile receipt, normalized npu_model input, compiled accounting, and metrics
when the candidate passes validation and atlascc can account for it.
The adapter checks against the pinned decoder and recognizes the scalar,
DMA, and MXU modes needed by the matrix, plus the vector modes in atlascc's
catalog. It reports other modes as analysis failures. DMA bytes come from atlascc's decoded
program accounting. Simulator cycles come from the saved runs, whose statistics
do not include DMA byte counters. Roofline efficiency uses the
`program@dram_model` runtime bound, with the read and write mix for each
program. The plot's DRAM line uses the faster direction as an upper envelope.

The pinned simulator's DRAM curve matches the atlascc platform source digest.
Other platform facts can use atlascc's recorded values when their RTL sources
are absent. The output `inputs.json` records the facts used that way. The
result applies to the saved simulation windows and structural checks.

## Simulator revision comparison

The autotuning runner now pins npu_model
`b97b2f5a97e432141c4ef8504bec396651d77a8f`. The full matrix rerun used the
same Triton 3.9.0 compiler, atlas-mlir `8ee175c`, ISA inventory for Atlas RTL
`0079c054`, and `isa` compiler profile. The runner decodes the emitted words
with that inventory and checks each instruction by re-encoding it with the
pinned simulator before execution. All 24 programs, saved statistics, cycle
counts, selections, and atlascc summary rows matched the `337e9f2` run.
The compiler's atlas-mlir timing provider still uses its existing calibration.
Only the execution simulator pin changed.

## Taking attention_qk32 to hardware

The baseline program has 47 32-bit words, two FP8 input slots at
`0x90000000` and `0x90000800`, and one BF16 output slot at `0x90001000`.
Use the v4 manifest and the boundary packer for the staging image. Reserve
the full 2 KiB stride per slot plus guards, while keeping padding separate
from the DMA payload count. The device program needs a Shuttle host ELF to
load IMEM and start Atlas.

**Bench silicon.** The documented bring-up flow uses a scratchpad ELF and an
I/O window in bus-visible VMEM, staged by OpenOCD and checked over UART.
The hardware-integration branch has a matmul-ReLU example
(`scripts/package_matmul_relu.py`) and its existing bundle demonstrates the
host map and packaging pattern. Its fixed kernel signature and older
metadata assumptions need a v4-aware adaptation for attention.

1. Confirm the bench memory map and available DRAM path with the board
   operator. For the documented VMEM-only path, regenerate the program with
   I/O based at `0x200c0000`. The current Triton backend rejects this address
   as outside selected DRAM. Add a qualified VMEM target or adapt the
   existing packaging branch's layout-aware re-emission path, preserving
   the v4 slot layout. Independently audit the newly emitted words and check
   that VMEM staging does not overlap device scratch space.
2. Generate the input and guarded output window, then build a Penguin26
   Baremetal-IDE ELF linked into scratchpad at `0x08000000`. Use
   `atlas_host` to load IMEM at `0x20000`, start via the CSR block at
   `0x40000`, and wait for ECALL with a timeout. Keep the input window and
   ELF paired by digest.
3. Add expected output bytes from an independent reference for the emitted
   MXU1 contraction and BF16 scale, and test a deliberately wrong input.
   The cycle run only checked guards. Stage the ELF and window over JTAG,
   capture UART status and hashes, and read back the output and guards.

**FireSim F2.** The recorded direct-DRAM `penguin26_f2` workflow used
`agfi-00571ce591f12f12c` with single-ELF guests. Confirm that the intended
image, its memory map, and run configuration are available before using it.
An image with DRAM covering the saved slot window can consume the existing
DRAM program without rebasing.

1. Build a standalone Shuttle ELF that embeds the audited device words and
   packed inputs, reserves the DRAM slot window outside the ELF's code and
   stack, and initializes output and guards. Reuse the pinned atlas-mlir
   host runtime and Baremetal-IDE platform support. Apply the image's cache
   maintenance policy around DMA, with a timeout and UART status, hash, and
   completion records. Verify the ELF and payload offline before staging it.
2. Bind the ELF to the selected FireSim workload and hardware config. For
   a later run, preserve the ELF digest, UART log, and hardware summary.
   Use a separate Atlas-active counter where the image provides one, and
   label a host `rdcycle` delta as host launch time. The atlascc TL100 PMU
   harness and platform profile are specific to the tethered image. A
   direct-DRAM image needs its own verified counter map and DRAM roof for
   hardware roofline reporting.

The pinned atlas-mlir
[host runtime guide](https://github.com/ucb-bar/atlas-mlir/blob/8ee175c8614b517f80048886685a3e4029b98520/docs/host-launch.md)
documents the host ABI. The atlascc
[measurement guide](https://github.com/ucb-bar/atlascc/blob/a720c6c9de360406139b8eebeb10b51030c70d10/docs/perf/MEASURING.md)
documents the FireSim log and receipt inputs.
