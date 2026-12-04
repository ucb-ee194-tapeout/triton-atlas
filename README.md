# triton-atlas

A Triton backend for Atlas, the NPU in the Penguin SoC. It compiles `@triton.jit` kernels to Atlas virtual IR, the
input of [atlas-mlir](https://github.com/ucb-bar/atlas-mlir).

**Status:** Triton kernels run through Atlas validation, normalization, compute conversion, dtype and shape
legalization, slot assignment, and virtual emission. The backend emits Atlas virtual IR and has a model-backed autotuning
demo. Direct Triton launch is not implemented; cycle measurements use the pinned `npu_model` through the demo tools.

```text
@triton.jit kernel
  → ttir           Triton's passes (compiler.py, make_ttir)
  → atlas_virtual  our passes (the plugin library)
  → atlas-mlir     machine lowering and instruction emission (used by the model-backed demo)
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

### Model-backed autotuning demo

`tools/demo/atlas_autotune_demo.py` defines three ordinary `@triton.jit`
implementations of the same 32x32 FP8 matmul + ReLU. Each candidate runs
through Atlas's tiling, scheduling, delay insertion, slot assignment,
spilling, and emission passes, then executes on the pinned cycle-accurate
`npu_model`. Candidates are ranked by measured cycles after compilation,
clean model completion, and memory-guard checks; numerical reference checks
are intentionally outside this autotuning path.

To compile your own `@triton.jit` kernel through the same Atlas virtual passes and save its compiler output, create a
Python spec defining `KERNEL` and `SIGNATURE`, then run `make demo.compile KERNEL_SPEC=your_kernel.py
OUT=build/demo/your_kernel`. See [the demo guide](tools/demo/README.md) for the spec format, artifacts, supported subset,
and model-backed autotuning requirements.

### Roofline baselines

The roofline work is intentionally split into two reports: a pre-lowering
Torch FX arithmetic-intensity estimate, and a post-lowering emitted-stream
FLOP-utilization report using one saturated MXU0 as the compute ceiling. See
[docs/roofline.md](docs/roofline.md) for the assumptions and acceptance
criteria.

## Numerics: what an op computes

Each kernel compiles under one numerics profile (`numerics_profile`), which fixes what every op in it means:

- `isa` (the default): an op means what its Atlas instruction sequence computes. A BF16 add truncates its FP32 sum
  instead of rounding it, `exp` is a hardware lookup table, and `max` orders raw bits, so -0 < +0. Every such
  difference from PyTorch is written down; nothing is approximated without saying so.
- `torch`: an op means what PyTorch computes. Quantized matmuls follow the atlas-torchao export, which defines the
  model flow's bits. Where the hardware cannot give PyTorch's bits (`exp`, divide, `tanh`, `sqrt`), the compiler uses
  atlas-mlir's declared approximation on a stated input range. A constant outside that range is refused; a value that
  arrives as data is not checked, so the range is a promise the kernel makes. BF16 add and subtract are refused until
  the exact add lands, because the vector unit's add truncates.

Neither profile falls back to the host: an op the chip cannot run is a compile error that names it.

The numerics spec, `include/triton-atlas/Target/Numerics/Numerics.td`, states each op's meaning per profile as TableGen
rule records. A rule id names who decides it, the op site and what it fixes: `hw/math.exp:bf16.result@exp_clamp=false`
is the hardware's result for a BF16 `math.exp` when `exp_clamp` is off. Each rule names its sources, which are records
in `include/triton-atlas/Target/Numerics/NumericsSources.td`: code or docs pinned to a commit (the taped-out RTL or
penguin-perfmodel built with `rtl-numerics` for hardware facts, PyTorch for `torch` rules), or the decision behind one
of our own choices.

The build runs our TableGen backend (`tools/numerics-tblgen`), which generates the rule selector the passes use and
the option tables, and fails when the spec is incomplete or unbacked: an op site without exactly one rule per profile
and value of each option its rules depend on, a duplicate rule, a rule with no source, a source no rule cites, or a
rule whose sources don't include its own authority (a `torch/` rule must cite PyTorch). Pass 1 records the rule of
every op it accepts on the module, and pass 7 adds the matmul rule for the unit it used; the kernel manifest lists
each rule with its op site and count. Every rule and its sources can be read in
[`docs/numerics.md`](docs/numerics.md), a page generated from the spec; after changing the spec, run `make spec.md`
and commit the page with it (`make test` fails when it is stale). `make spec.refs` checks that every cited source line exists;
it is the only target that needs network.

**How this differs from upstream Triton.** Upstream chooses precision per `tl.dot`, with `input_precision` (on
NVIDIA the default is `"tf32"`, triton v3.9.0 `third_party/nvidia/backend/compiler.py:139`). Here the profile covers
the whole kernel: every add, `exp` and reduction, not only the dots.

**Options.** Pass them per launch (`kernel[grid](..., exp_clamp=True)`) or in `triton.compile`'s `options`. Each
option, and whether it was set or left at its default, goes into the kernel's manifest (version 4, `numerics` block).
The manifest also says, for each op's rule, its status, its authority, four flags (differs from torch, differs from
atlas-mlir, approximation, assumes an input domain) and the bound on the difference from torch. Each time Triton
compiles a kernel (not on a cache hit) it raises one `AtlasNumericsWarning` that sums them (under `isa` only for
planned rules and type changes); filter it with `warnings.simplefilter` or turn it into an error.
The values below come from the spec; the build generates the tables that the compiler checks options against.

| Option | Values (default first) | What it changes |
|---|---|---|
| `numerics_profile` | `"isa"`, `"torch"` | the meaning of every op |
| `matmul_unit` | `"mxu1"`, `"mxu0"` | which MXU runs each K chain; `"mxu0"` is `isa` only |
| `exp_clamp` | unset, `False`, `True` | computes `exp(max(x, -200))`, because the table is wrong below -336; unset means `True` under `isa` and `False` under `torch`, which allows only `False` |
| `f32_arithmetic` | unset, `"bf16"`, `"refuse"` | `isa` runs f32 element-wise work in BF16, or refuses it; unset means `"bf16"` under `isa` and `"refuse"` under `torch`, which allows only `"refuse"` |
| `dot_bf16_operands` | `"refuse"`, `"quantize_fp8"` | BF16 `tl.dot` operands are refused, or packed to FP8 with the per-dot exponents in `dot_fp8_scales` |
| `dot_fp8_scales` | `()`, or one `(loc, s_x, s_w)` per `tt.dot` | the dot's source location (`file:line:col`, as the manifest writes it) and the power-of-two exponents of its operands; required with `"quantize_fp8"`, and used only with it |
| `fold_bias_into_dot` | `False`, `True` | seeds the MXU with the bias; `isa` only |

A conflicting combination, such as `exp_clamp=True` with `numerics_profile="torch"`, is an error when the kernel is
compiled. An op the compiler refuses raises `AtlasUnsupportedError`, which carries the op, its source location and
the reason.

**Status:** the options are checked and recorded, and so is the rule every op follows. A rule is `implemented` when a
pass lowers the op that way and a test shows it; that now covers matmuls on either MXU, the element-wise ops, the row
reductions, softmax and the table ops (`exp`, `exp2`, divide, `sqrt`, `rsqrt`, `tanh`). Under `torch`, an op whose rule
is still `planned` is refused; under `isa` it compiles and the manifest flags it. `dot_bf16_operands="quantize_fp8"` is
recorded, but a BF16 `tl.dot` is still refused until a pass quantizes it. The `libdevice` behaviour below is what the
spec states, not yet what the passes do.

**Porting a GPU Triton kernel.** These are refused in both profiles (except the clamp, below), each with an error naming the op:
- a `tl.dot` with BF16 or f32 operands, unless `dot_bf16_operands="quantize_fp8"` (the MXU takes only FP8);
- a `tl.where` or comparison that depends on runtime data (the vector unit has no compare or select);
  `tl.where` with a compile-time mask is fine;
- a clamp, under `torch` only; under `isa` it compiles as `max` then `min`, also with runtime bounds;
- `abs` (the vector unit has no bitwise instruction); `-x` compiles as `x * -1`;
- `log`, `log2`, `sin` and `cos`, and `exp2` except on integer inputs under `isa`;
- casts other than BF16 and f32, and `libdevice` calls other than `exp` and `rsqrt`.

**Inductor.** Kernels generated by `torch.compile` compile under `isa`, the default. There, Inductor's f32 upcasts run
in BF16 (the manifest records the f32 rule at each such op), `libdevice.exp` and `libdevice.rsqrt` map to the `isa`
sequences, and its -inf mask values follow the hardware's stated behaviour. Under `torch`, the spec defines one f32 add,
subtract, multiply or divide on BF16 values rounded straight back to BF16 (it equals the BF16 op rounded to nearest
even), and refuses longer f32 chains. The multiply and divide forms compile; the add and subtract forms are refused
until the exact add lands.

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
| Check numbers on npu_model | `make test.numerical` (opt-in; needs `make setup.atlas.full` and the npu_model settings in `env.sh`) |
| Tune Triton candidates on npu_model | `make demo.autotune` (model-measure candidates and select the lowest-cycle valid program) |
| Tune multiple kernel families on npu_model | `make demo.autotune.matrix` (BF16 elementwise and FP8/BF16 MLP candidate families) |
| Estimate a Torch FX roofline | `make roofline.fx MODULE=/path/to/model.py:Model ROOFLINE_ARGS="--input-shape 1x3x224x224"` |
| Measure emitted Atlas roofline utilization | `make roofline.program PROGRAM=program.json ROOFLINE_ARGS="--cycles 3342"` |
| Run passes on one file | `triton-atlas-opt kernel.ttir --ttatlas-pipeline` (all of them) or `--<pass-name>` (one) |
| Run pass 4 tiling, mask checks, and MXU tagging | `triton-atlas-opt input.mlir --ttatlas-legalize-shapes` |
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

Versions: Triton exactly 3.9.0 and its LLVM commit (both checked at build time); atlas-mlir pinned on its default
branch.
