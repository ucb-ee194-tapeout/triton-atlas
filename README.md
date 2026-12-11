# triton-atlas

A Triton backend for Atlas, the NPU in the Penguin SoC. It compiles `@triton.jit` kernels to Atlas virtual IR, the
input of [atlas-mlir](https://github.com/ucb-bar/atlas-mlir).

**Status:** the pipeline runs all seven passes, but they are still empty placeholders: `atlas_virtual` returns TTIR
unchanged, and launching a kernel stops at a stub.

```text
@triton.jit kernel
  → ttir           Triton's passes (compiler.py, make_ttir)
  → atlas_virtual  our passes (the plugin library)
  → atlas-mlir     verify, schedule, emit (not wired in yet)
```

It is a plugin for the stock Triton 3.9.0 wheel; Triton isn't patched or rebuilt.

## Using the backend

Needs Linux x86-64 and Python 3.12+. Build the wheel with `make build.wheel` (in `build/dist/`) or get one from the team.

```bash
python -m venv .venv
.venv/bin/pip install triton_atlas_backend-0.1.0-py3-none-linux_x86_64.whl
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
export TRITON_ATLAS_TARGET=virtual
```

Use the CPU torch: PyPI's torch pins an older Triton, which breaks the plugin. Without `TRITON_ATLAS_TARGET`, Triton
uses the GPU backends.

```python
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget


@triton.jit
def add_tile(x_ptr, y_ptr, BLOCK: tl.constexpr):
    r = tl.arange(0, BLOCK)
    tl.store(y_ptr + r, tl.load(x_ptr + r) + 1.0)


src = triton.compiler.ASTSource(fn=add_tile, signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "BLOCK": "constexpr"},
                                constexprs={"BLOCK": 32})
kernel = triton.compile(src, target=GPUTarget("atlas", "virtual", 1))
print(kernel.asm["atlas_virtual"].decode())
```

To dump each stage: `TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=$PWD/dump TRITON_ALWAYS_COMPILE=1`.

## Autotuning

Stock `@triton.autotune` works under `TRITON_ATLAS_TARGET=npu` and ranks configs by penguin-perfmodel cycles, one run
per config. A config can carry Atlas options next to block sizes, because `triton.Config` kwargs reach the compiler:

```python
@triton.autotune(
    configs=[triton.Config({"BM": bm, "matmul_unit": unit}) for bm in (32, 64) for unit in ("mxu0", "mxu1")],
    key=["N"])
@triton.jit
def matmul(A, B, C, N: tl.constexpr, BM: tl.constexpr): ...
```

- `key` names the arguments whose values trigger a new tuning, as in Triton.
- Do not pass `warmup`, `rep` or `use_cuda_graph`: they switch Triton to wall-clock timing.
- A config the compiler refuses, or that stops the model, ranks last with a warning that names the reason. If every
  config is refused, Triton reruns the first and raises its error. A plain call of a refused config still raises.
- To drop a config whose values are wrong, pass a `post_hook` that raises `AtlasValueMismatch` (from
  `triton_atlas_backend.driver`); that config ranks last with a warning. `full_nargs` holds the arguments and the
  config's constexprs. Return at once when `exception` is set (the config was refused or stopped), and add
  `reset_to_zero` for the output so a config that writes nothing cannot pass on the last config's values:

  ```python
  def check(full_nargs, exception=None):
      # expected: a reference output, e.g. torch's result; pick a tolerance that fits the output type
      if exception is None and not torch.allclose(full_nargs["C"].float(), expected.float(), rtol=0.05, atol=0.05):
          raise AtlasValueMismatch(f"BM={full_nargs['BM']}")

  @triton.autotune(configs=[...], key=[], reset_to_zero=["C"], post_hook=check)
  ```

  A hook that raises while `exception` is set replaces the real error. `restore_value` does not combine with a user
  `post_hook`. If every config fails the check, nothing raises: Triton runs the first config unchecked. Guard after
  tuning with `assert min(t[0] for t in kernel.configs_timings.values()) != float("inf")`. The check covers only
  the inputs seen while tuning, not the final run, and a later call with the same key reuses the tuned config.
- The model runs without `--interlocked` and stops a config whose DMA load writes a busy memory bank; the chip
  stalls there instead. Set `TRITON_ATLAS_PERFMODEL_INTERLOCKED=1` to stall too (cycles come out slightly above the
  chip's), for example to tune such configs or to compare with atlascc's tile images.
- Some options change values, not only cycles (`add_rounding`, `dot_fp8_scales`). Cycles do not say which is more exact.
- Triton's disk cache for tuning results (`cache_results=True`) keys on the code and the configs, not on the model
  binary or its flags, so cached cycles can go stale after a model change.

## Numerics: what an op computes

An op means what its Atlas instruction sequence computes. `exp` is a hardware lookup table, `max` orders raw bits (so
-0 < +0), and a BF16 add either truncates its FP32 sum, as the vector unit does, or rounds it to nearest even, as PyTorch
does. One option picks the add: `add_rounding`. It covers a BF16 `arith.addf` or `subf`, including the bias add after a
matmul, f32 adds retyped to BF16 and the adds across tiles of a `tl.sum` row reduction. Differences from PyTorch,
atlas-mlir and atlascc are written down per rule and reported in the kernel's manifest; nothing is approximated without
saying so. Here atlascc means what [atlascc](https://github.com/ucb-bar/atlascc) deploys for a model, at commit
[`113e38a6d`](https://github.com/ucb-bar/atlascc/tree/113e38a6dcb97bb55ade1502786b4f4a9a79ac42) with the atlas-mlir and
merlin commits it pins.

The compiler refuses only what it has no lowering for: either the chip cannot do it (for example a branch on runtime
data), or it could only do it slowly and we have not built that emulation (for example a precise `tanh`). It never
refuses an op because PyTorch, atlas-mlir or atlascc computes it differently. There is no host fallback: a refused
op is a compile error that names it.

The default, `add_rounding="rne"`, rounds each BF16 add or subtract once to the nearest BF16, ties to even, as PyTorch
does. The vector unit's add truncates, so each such add becomes a 59-instruction exact add (atlas-mlir's
`qualified_rne_add.py`, plus four instructions for infinity and NaN), about 1.7 times the cycles of a one-add kernel on
the performance model. It is exact when each input is a signed zero or has magnitude in [2^-32, 2^32], and gives the
IEEE result for an infinity or NaN; the manifest marks a finite constant outside that range.
`add_rounding="truncate"` keeps the one vector add. At the pinned atlas-mlir, a few kernels under `rne` (such as
a row sum plus a bias) stop in its register allocation with "needs MREG bank N twice in one cycle": its coloring can give
two operands of one instruction the same register bank.

The numerics spec, `include/triton-atlas/Target/Numerics/Numerics.td`, states each op's meaning as TableGen rule
records. A rule id names who decides it, the op site and what it fixes: `hw/math.exp:bf16.result@exp_clamp=false` is the
hardware's result for a BF16 `math.exp` when `exp_clamp` is off. A rule of role `meaning` is never selected: it states
what PyTorch, atlas-mlir, the atlas-torchao export or atlascc computes, so that another rule's difference text can
cite it. Each rule names its sources, which are records in `include/triton-atlas/Target/Numerics/NumericsSources.td`:
code or docs pinned to a commit (the taped-out RTL or penguin-perfmodel built with `rtl-numerics` for hardware facts,
PyTorch for `torch` rules), or the stated reason for one of our own choices.

The build runs our TableGen backend (`tools/numerics-tblgen`), which generates the rule selector the passes use and
the option tables, and fails when the spec is incomplete or unbacked: an op site without exactly one rule for each value
of the options its rules depend on, a duplicate rule, a difference text citing an id that is no meaning, a rule with no
source, a source no rule cites, or a rule whose sources don't include its own authority (a `torch/` rule must cite
PyTorch). Pass 1 records the rule of every op it accepts on the module, and pass 7 adds the matmul rule for the unit it
used; the kernel manifest lists each rule with its op site and count. Every rule and its sources can be read in
[`docs/numerics.md`](docs/numerics.md), a page generated from the spec; after changing the spec, run `make spec.md`
and commit the page with it (`make test` fails when it is stale). `make spec.refs` checks that every cited source line
exists; it is the only target that needs network.

**How this differs from upstream Triton.** Upstream chooses precision per `tl.dot`, with `input_precision` (on
NVIDIA the default is `"tf32"`, triton v3.9.0 `third_party/nvidia/backend/compiler.py:139`). Here the numerics options
cover the whole kernel: adds, `exp` and f32 arithmetic, not only the dots.

**Options.** Pass them per launch (`kernel[grid](..., add_rounding="truncate")`) or in `triton.compile`'s `options`.
Each option, and whether it was set or left at its default, goes into the kernel's manifest (version 5, `numerics`
block). The manifest also says, for each op's rule, its status, its authority, five flags and the bound on the
difference from torch. The flags are: differs from torch, differs from atlas-mlir, differs from atlascc,
approximation, and assumes an input domain. The approximation flag marks a table sequence that atlas-mlir declares as an
approximation of PyTorch's op: divide, `exp`, `sqrt`, `rsqrt` and `tanh`. A clear atlascc flag means no difference is
known: NaN, ±0 and atlascc's host math functions are not checked. The domain flag is also set where a compile-time
constant is outside the rule's domain; such a constant is reported, not refused, and data is not checked. Each time
Triton compiles a kernel (not on a cache hit) it raises one `AtlasNumericsWarning` for planned rules and type changes;
filter it with `warnings.simplefilter` or turn it into an error. The values below come from the spec; the build
generates the tables that the compiler checks options against.

| Option | Values (default first) | What it changes |
|---|---|---|
| `add_rounding` | `"rne"`, `"truncate"` | how a BF16 add or subtract rounds |
| `matmul_unit` | `"mxu1"`, `"mxu0"` | which MXU runs each K chain |
| `exp_clamp` | `True`, `False` | computes `exp(max(x, -200))`, because the table is wrong below -336 |
| `f32_arithmetic` | `"bf16"`, `"refuse"` | f32 element-wise work runs in BF16 and is reported, or is refused |
| `dot_bf16_operands` | `"refuse"`, `"quantize_fp8"` | BF16 `tl.dot` operands are refused, or packed to FP8 with the per-dot exponents in `dot_fp8_scales` |
| `dot_fp8_scales` | `()`, or one `(loc, s_x, s_w)` per `tt.dot` | the dot's source location (`file:line:col`, as the manifest writes it) and the power-of-two exponents of its operands; required with `"quantize_fp8"`, and used only with it |
| `fold_bias_into_dot` | `False`, `True` | folds a bias add after a matmul into the MXU's accumulator |
| `bias_on_mxu` | `True`, `False` | with `matmul_unit="mxu1"` and `add_rounding="rne"`, adds a per-column bias after a scaled matmul with one more MXU1 instruction instead of the 59-op exact add; same bits except `-0 + -0` gives `+0`; the host packer raises, and names this option, when a scale or bias is out of the exact range; no effect otherwise |
| `keep_k_loop` | `False`, `True` | keeps a K chain of tile loads as a run-time loop instead of unrolling it; same bits, a smaller program; a K chain whose operands are not input tiles (computed on the device, e.g. under `quantize_fp8`) or whose partial sum is used before the chain ends is refused by name |
| `panel_dram_base` | `None`, or an aligned DRAM address | with `keep_k_loop`, the loop's tiles come from a panel at this address (1 KiB per tile, in the manifest as version 7) instead of one input slot each, so a long K stays within the host packer's 128 slots; `None` keeps them in the slot window; the panel must not overlap the slot windows |

A conflicting combination, such as `dot_bf16_operands="quantize_fp8"` without `dot_fp8_scales`, is an error when the
kernel is compiled. An op the compiler refuses raises `AtlasUnsupportedError`, which carries the op, its source location
and the reason.

**Status:** the options are checked and recorded, and so is the rule every op follows. A rule is `implemented` when a
pass lowers the op that way and a test shows it; that now covers matmuls on either MXU, the element-wise ops, the row
reductions, softmax, the table ops (`exp`, `exp2`, divide, `sqrt`, `rsqrt`, `tanh`), `libdevice.exp` and
`libdevice.rsqrt`, BF16 dots under `dot_bf16_operands="quantize_fp8"`, `tl.dot_scaled` and the `rne` add. A `planned`
rule that gives an op its value is refused as not lowered yet.

**FP8 dots.** The MXU multiplies FP8 E4M3 codes and reads out BF16.
- `dot_bf16_operands="quantize_fp8"` packs each BF16 operand to FP8 with the exponent `dot_fp8_scales` gives its dot,
  then multiplies the result by `2^(s_x+s_w)`. A bias in the accumulator is refused, and Triton folds an f32 `acc +
  bias` there, so add the bias after a BF16 cast: `acc.to(tl.bfloat16) + bias`. atlas-mlir's machine lowering packs with
  exponents -5 to 1 only, so an exponent outside that range costs one exact power-of-two multiply before the pack.
- `x.to(tl.float8e4nv)` of a BF16 value (rounding `rtne`) is accepted when every use is a `tl.dot` operand, directly
  (not through a transpose). It is one PACK with scale code 127: round to nearest even, values below 2^-6 become +0,
  saturate at +-448. A static activation scale is the kernel's own multiply by a constant power of two before the cast.
  An FP8 store, an f32 source and e5m2 are refused.
- `tl.dot_scaled` takes e4m3 operands and uint8 E8M0 scales, one per row of `a` and one per column of `b` (constant along
  K). The scales must be loaded straight from a kernel argument: the host packer turns them into BF16 tiles, and the
  kernel multiplies the result by the row tile, then the column tile. Other formats, `fast_math`, a nonzero `acc`, a
  scale computed in the kernel and a scale that varies along K are refused.

**Porting a GPU Triton kernel.** These are refused, each with an error naming the op:
- a `tl.dot` with BF16 or f32 operands, unless `dot_bf16_operands="quantize_fp8"` (the MXU takes only FP8);
- a `tl.where` or comparison that depends on runtime data (the vector unit has no compare or select);
  `tl.where` with a compile-time mask is fine;
- `abs` (the vector unit has no bitwise instruction); `-x` compiles as `x * -1`;
- `log`, `log2`, `sin` and `cos`;
- casts other than BF16 and f32 (except BF16 to e4m3 for a `tl.dot` operand, above), and `libdevice` calls other than
  `exp` and `rsqrt`.

A clamp compiles as `max` then `min`, also with runtime bounds. `exp2` compiles as the hardware table, which is exact
only on integer inputs.

**Inductor.** `torch.compile(model, backend="atlas", dynamic=False, options={...})` compiles each Inductor kernel through
the passes and runs it under `TRITON_ATLAS_TARGET=npu` (needs torch 2.15, `make setup.perfmodel`). It is inference only:
run it under `torch.no_grad()`, with static shapes. The backend sets Inductor up for Atlas: fixed 32x32 blocks, matmuls as
`tl.dot`, whole rows in registers, and a refusal, naming the op, for anything Inductor leaves as a host call. `options`
are the options in the table above. The backend checks their names and applies them to every kernel, and the compiler
checks their values; it sets none itself, so BF16 dots need `dot_bf16_operands="quantize_fp8"` and a `dot_fp8_scales`
entry per dot. With `TRITON_ATLAS_DUMP=<dir>` the backend instead writes each kernel's TTIR (options are checked by name
only, none applied) and, per kernel, the `dot_fp8_scales` location of each dot; `examples/inductor_models.py` does this
for small models. A location is a file in Inductor's cache folder, so it changes with the machine and the cache folder:
regenerate the list with the dump mode. Inductor's f32 upcasts run in BF16 (the manifest records the f32 rule at each
such op), so its f32 adds are BF16 adds and take the exact add under `rne`. `libdevice.exp` and `libdevice.rsqrt` map to
the BF16 sequences (the backend returns Triton's CUDA `libdevice` module, so the calls resolve unchanged), and its -inf
mask values follow the hardware's stated behaviour.

## Developing the backend

Needs Linux x86-64, git and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo>
cd triton-atlas
make setup
source env.sh
```

`make setup` fetches Triton's prebuilt LLVM (2 GB) and builds everything. `env.sh` is per machine; see
`env.example.sh`.

```text
triton-atlas/
├── python/triton_atlas_backend/
│   ├── __init__.py                loads the plugin into Triton
│   ├── compiler.py                stages, passes, options
│   └── driver.py                  device hooks and the launcher (a stub)
├── plugin.cpp                     what the plugin registers
├── include/triton-atlas/          headers and TableGen; includes read "triton-atlas/..."
│   ├── Target/                    AtlasTarget.h, Numerics/ (the numerics spec)
│   ├── Dialect/TTAtlas/IR/        the ttatlas dialect (Dialect.h, TTAtlas*.td)
│   └── Conversion/TritonToAtlasVirtual/  pass declarations (Passes.td, Passes/)
├── lib/                           the same folders as include/triton-atlas
│   ├── Dialect/TTAtlas/           IR/ (dialect, numerics tags), Transforms/
│   └── Conversion/TritonToAtlasVirtual/  pass code; Pipeline.cpp sets the order
├── test/                          lit tests, in the same folders as the code they check
│   ├── Target/Numerics/  Dialect/TTAtlas/  Conversion/TritonToAtlasVirtual/<pass>/
│   └── plugin/ from-jit/ compiler/ numerical/ inputs/
├── tools/                         triton-atlas-opt/, triton-atlas-lsp/, numerics-tblgen/ (the spec backend)
├── third_party/                   atlas-mlir, triton, llvm-project (pinned)
├── scripts/                       what make runs
└── Makefile                       make help lists every command
```

`Target/`: what the Atlas chip does (hardware constants in `AtlasTarget.h` and the numerics spec in `Numerics/`), in
LLVM's sense of a target, not an MLIR translation. Dependencies run one way: Conversion uses Dialect and Target, Dialect
uses Target, and Target uses neither.

| Task | Command |
|---|---|
| Rebuild after a C++ change | `make` (Python changes need nothing) |
| Rebuild only the plugin | `make build.plugin` |
| Run the tests | `make test` |
| Run some tests | `make test T=<file or folder>`; `LIT_FILTER=<regex>` picks by name |
| Check numbers on penguin-perfmodel | `make test.numerical` (opt-in; needs `make setup.atlas.full` and `make setup.perfmodel`; writes `verification.json` and per-case artifacts under a new `build/numerical-*` folder) |
| Run passes on one file | `triton-atlas-opt kernel.ttir --ttatlas-pipeline` (all of them) or `--<pass-name>` (one) |
| Run pass 4 tiling, mask checks, and MXU tagging | `triton-atlas-opt input.mlir --ttatlas-legalize-shapes` |
| Write the kernel manifest as plain JSON | `triton-atlas-opt kernel.ttir --ttatlas-pipeline --ttatlas-export-manifest=out=kernel.json` (`out=-` is stdout) |
| Compile a kernel | `uv run python my_kernel.py` |
| Format and lint | `make format` (the git hooks run it on commit) |
| Build the wheel | `make build.wheel` |
| Build `triton-atlas-opt` | `make build.tools` |
| Language server for editors | `make build.lsp`; `.td` files: `make build.lsp.tblgen` |
| Also build atlas-mlir's own tools | `make setup.atlas.full` |
| Also build Triton (`triton-opt`, full server) | `make setup.triton` |
| Build LLVM from source (`mlir-opt`, all tools) | `make setup.llvm.source` (22 min, 9 GB) |
| Clean up | `make clean`; `make clean.<part>` for one part |
| List every command | `make help` |
| Check the setup | `make doctor` |

`make test.numerical` executes the emitted program in the Rust `third_party/penguin-perfmodel` with RTL numerics, then
compares all 1,024 BF16 outputs bit for bit with the independent MXU0 reference at two DRAM base addresses. It also
checks that execution leaves every byte outside
the output tile unchanged. Each run writes `verification.json`, per-case comparisons, inputs, emitted code and model
statistics to a new folder; earlier runs are kept. This verifies the compiler-to-model path. It does not claim a
FireSim or silicon run. The Python `npu_model` package is no longer needed for this check. Bringup-chip checks need the
atlascc deployment and output-hash gate described in the
`triton-atlas-autotune` reproduction's `COMMANDS.md`.

The UCB-Bar `atlas-npu` `npu-model` submodule points to the Python `ucb-ee194-tapeout/npu_model`; this repo's Rust
runner is the separate `ucb-ee194-tapeout/penguin-perfmodel` submodule.

To add a pass: declare it in its own file under `include/triton-atlas/Conversion/TritonToAtlasVirtual/Passes/` (included
from `Passes.td`), write it in its own folder under `lib/Conversion/TritonToAtlasVirtual/`, add it to `Pipeline.cpp`,
and add a test folder `test/Conversion/TritonToAtlasVirtual/<pass>/` (see `test/plugin/verify-atlas-virtual.mlir`).

Atlas hardware facts (tile size, slot size, MXU limits, scale codes, DRAM window) live in
`include/triton-atlas/Target/AtlasTarget.h`, each with its source; passes use those constants instead of spelling
numbers. Logic that depends on the hardware in a way a constant can't hold gets an `atlas-hw:` comment with its source.
`git grep -n "atlas-hw:\|target::"` lists every place the hardware reaches into the passes.

Pass 4 (`ttatlas-legalize-shapes`) is data tiling: it makes every linalg value one Atlas tile (32x32, or a 32-long
vector). It works on static rank-1 and rank-2 tensors, in steps with cleanup between them.
- Pack (`PackBlocks`): each block is packed into 32x32 tiles with upstream `linalg.pack` / `linalg.unpack`, so the
  memory boundary is one pack per `tt.load` and one unpack per stored value. A block smaller than a tile is padded by
  the pack with zero. Lanes that a padded row reduction reads get a clamp mask in front of it, `max(min(x, hi), lo)`
  with two constant tiles (a max or min reader needs only one); a contraction's K padding is the pack's zero.
- Fold (`FoldPackPairs`): every unpack-then-pack pair between compute ops is folded, so compute stays packed from load
  to store.
- Tile (`TileGrid`): the grid is tiled and fully unrolled, so a matmul's K becomes a chain of 32x32x32 matmuls.
- Masks: a `tt.load`/`tt.store` mask must be a compile-time rectangle (`tl.arange(0, 64) < 50`, row or column, any
  `expand_dims`/`broadcast` form); the shared evaluator in `Support/LaneValues.cpp` decides that. A mask that is not
  one rectangle or depends on a runtime value is rejected.

Pass 6 (`ttatlas-assign-slots`) puts a `#ttatlas.slot` on every tile of every pack and unpack (one slot per tile, as an
array), on a compute-free kernel's `tt.load` / `tt.store`, and on each clamp constant; pass 7 and the host packer read
only slots. The weight role names the host layout of the tile (see `Dialect/TTAtlas/IR/TTAtlasEnums.td`).

Focused Pass 4 lit coverage is in `test/Conversion/TritonToAtlasVirtual/legalize-shapes/`. Run it with
`make test T=test/Conversion/TritonToAtlasVirtual/legalize-shapes`; run the stage-contract fixtures separately with
`make test T=test/Conversion/TritonToAtlasVirtual/verify-contract`.

Versions: Triton exactly 3.9.0 and its LLVM commit (both checked at build time); atlas-mlir pinned at 79fd101, on atlas-mlir's
refactor/incremental-migration branch, not its default branch; atlascc main pins it. `make bump.atlas-mlir` moves it to the default
branch's head, which would leave this pin.
