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
