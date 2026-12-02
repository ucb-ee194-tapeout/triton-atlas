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
├── include/TritonToAtlasVirtual/  pass declarations (Passes.td)
├── lib/TritonToAtlasVirtual/      pass code; Pipeline.cpp sets the order
├── test/                          lit tests, one folder per pass
├── tools/                         triton-atlas-opt, language servers
├── third_party/                   atlas-mlir, triton, llvm-project (pinned)
├── scripts/                       what make runs
└── Makefile                       make help lists every command
```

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

To add a pass: declare it in its own file under `include/TritonToAtlasVirtual/Passes/` (included from `Passes.td`),
write it in its own folder under `lib/TritonToAtlasVirtual/`, add it to `Pipeline.cpp`, and add a test folder
`test/<pass>/` (see `test/plugin/verify-atlas-virtual.mlir`).

Atlas hardware facts (tile size, slot size, MXU limits, scale codes, DRAM window) live in
`include/TTAtlas/AtlasTarget.h`, each with its source; passes use those constants instead of spelling numbers. Logic
that depends on the hardware in a way a constant can't hold gets an `atlas-hw:` comment with its source.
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
only slots. The weight role names the host layout of the tile (see `TTAtlasEnums.td`).

Focused Pass 4 lit coverage is in `test/legalize-shapes/`. Run it with
`make test T=test/legalize-shapes`; run the stage-contract fixtures separately with
`make test T=test/verify-contract`.

Versions: Triton exactly 3.9.0 and its LLVM commit (both checked at build time); atlas-mlir pinned on its default
branch.
