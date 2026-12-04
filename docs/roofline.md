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

## atlascc perf for the representative runs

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

Each candidate directory contains an atlascc binary input, its ISA view and
compile receipt, normalized npu_model input, compiled accounting, and metrics.
The adapter checks the program against the pinned decoder and supports the
instruction modes in the representative streams. It refuses other modes until
their operand mapping is available. DMA bytes come from atlascc's decoded
program accounting. Simulator cycles come from the saved runs, whose statistics
do not include DMA byte counters. Roofline efficiency uses the
`program@dram_model` runtime bound, with the read and write mix for each
program. The plot's DRAM line uses the faster direction as an upper envelope.

The pinned simulator's DRAM curve matches the atlascc platform source digest.
Other platform facts can use atlascc's recorded values when their RTL sources
are absent. The output `inputs.json` records the facts used that way. The
result applies to the saved simulation windows and structural checks.
