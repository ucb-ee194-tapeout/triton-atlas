# Atlas Triton demo

## Compile a user kernel

Write a Python spec containing a normal `@triton.jit` function and three
values: `KERNEL`, `SIGNATURE`, and optionally `CONSTEXPRS` and `OPTIONS`.
The signature uses Triton's ASTSource notation (for example, `"*bf16"` or
`"constexpr"`). Then run:

```bash
source env.sh
make demo.compile KERNEL_SPEC=tools/demo/example_kernel.py OUT=build/demo/add-16
```

`OUT` must be a new directory. The command runs the ordinary Triton frontend
and the complete Atlas virtual pass pipeline, then writes the compiler's
`ttir`, `ttgir`, and `atlas_virtual` output, finalized kernel metadata, and a
`compile-report.json`. If `build/bin/atlas-opt` and `build/bin/atlas-emit`
exist, it also writes machine IR and encoded `kernel.program.json`. Unsupported
Triton operations fail with the pass diagnostic and a nonzero exit code; the
compiler does not silently skip them.

The accepted language is the subset enforced by the pass validators. Today
that includes static tile loads/stores, BF16 elementwise work and row
reductions, and FP8 dot products with BF16 accumulation. Runtime control flow,
dynamic addresses, scalar memory accesses, and unsupported dtypes are rejected.
See `test/from-jit/test_from_jit.py` for representative accepted kernels and
explicit rejection boundaries.

To execute a kernel, add `INITIAL_IMAGE(program)` and optionally
`VALIDATE(program, memory)` to its spec, then use `DEMO_ARGS="--run-model"`.
The initializer returns the model's DRAM byte image. A validator is for
structural checks such as guard regions; numerical reference comparison is
intentionally outside this autotuning demo. The command runs the emitted
instructions on the pinned `npu_model` and writes `model-memory.bin` and the
measured cycle count into `compile-report.json`. The example spec implements
these hooks:

```bash
make demo.compile KERNEL_SPEC=tools/demo/example_kernel.py OUT=build/demo/add-16 DEMO_ARGS="--run-model"
```

This mode requires `NPU_MODEL_ROOT`, `NPU_MODEL_PYTHON`, and the full Atlas
tools as described below.

## Autotune on the execution model

```bash
source env.sh
make demo.autotune
```

This compiles three equivalent 32x32 FP8 matmul+ReLU Triton kernels, runs the
Atlas tiling/scheduling/delay/slot/spilling/emission pipeline for each, checks
model completion and memory guards, and selects the lowest `npu_model` cycle
count. It writes the report to `build/autotune/atlas-autotune.json`. This
requires the matching `npu_model` checkout and Python environment in
`NPU_MODEL_ROOT` and `NPU_MODEL_PYTHON`, plus Atlas's full tools. To autotune a
different computation, define `Candidate` entries and their host-memory
initializer and optional structural validator with `AtlasAutotuner`; see
`tools/demo/atlas_autotune_demo.py` and `python/triton_atlas_backend/autotune.py`.

The broader matrix covers the small families that show up in
vision-language-action policies: residual elementwise paths, FP8 MLP/action
heads, QKᵀ score formation, row-wise softmax/reduction, layer-normalization
centering, and patch projection. Focus one family while bringing up compiler
support with `--only`, or list the catalog without running the model:

```bash
python tools/demo/atlas_autotune_matrix.py --list
python tools/demo/atlas_autotune_matrix.py --only attention_qk32 --only residual32
```

All candidates are ranked by model cycles and structural guard checks only;
the matrix does not compare numerical outputs.
