#!/usr/bin/env bash
# The build.* targets: this repo's code. One function per target, named after the part behind the dot.
# shellcheck source=scripts/common.sh
source "$(dirname "$0")/common.sh"

# Install the tools and the pinned Triton, then our package. The second step configures build/plugin and builds it.
# The build reads Triton from the venv (pyproject.toml's [tool.uv]), so the first step has to come first. --inexact keeps
# what isn't in uv.lock, such as tools installed by hand for an editor.
package() {
    dev_tools
    uv sync --inexact --reinstall-package triton-atlas-backend
}

# Rebuild with Ninja and copy the plugin into the venv. The Python stays in the source tree, so it needs no copy.
plugin() {
    cmake --build build/plugin
    # A failed install can leave the package uninstalled. This lookup fails then, and Ninja wouldn't notice.
    local site
    site="$(python -c 'import importlib.metadata as m; print(m.distribution("triton-atlas-backend").locate_file(""))' 2>/dev/null)" ||
        die "triton-atlas-backend isn't installed; run make clean, then make"
    cmake --install build/plugin --component plugin --prefix "$site"
}

# The file to hand out. It compiles in build/plugin, like the rest.
wheel() {
    uv build --wheel --out-dir build/dist
}

# triton-opt appears only after a finished Triton build. build/triton-atlas-lsp --version reports which server it is.
lsp() {
    if [ -x build/triton/triton/bin/triton-opt ]; then lsp_full; else lsp_small; fi
    lsp_tblgen
}

lsp_small() {
    link_lsp build/plugin
}

lsp_full() {
    link_lsp build/triton
}

# The server for .td files, which not every LLVM has. Most LLVMs lack its library too, so compile its sources at our pin.
lsp_tblgen() {
    if ! fetch_files third_party/llvm-project build/fetched/llvm-project \
        /mlir/lib/Tools/tblgen-lsp-server/ /mlir/tools/tblgen-lsp-server/; then
        echo "warning: couldn't fetch the .td language server's sources; skipping it" >&2
        return 0
    fi
    [ -f build/tblgen-lsp/build.ninja ] || cmake -S tools/tblgen-lsp -B build/tblgen-lsp -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DMLIR_DIR="$LLVM_INSTALL_DIR/lib/cmake/mlir" \
        -DLLVM_PROJECT_DIR="$PWD/build/fetched/llvm-project"
    cmake --build build/tblgen-lsp
    ln -sf "$PWD/build/tblgen-lsp/bin/triton-atlas-tblgen-lsp" build/tblgen-lsp-server
}

# Build triton-atlas-opt, keep the full atlas-mlir build current, and link every tool that exists into build/bin, which
# env.sh puts on PATH.
tools() {
    [ ! -f build/atlas/build.ninja ] || cmake --build build/atlas
    cmake --build build/plugin --target triton-atlas-opt
    rm -rf build/bin
    mkdir -p build/bin
    local tool
    for tool in build/plugin/bin/triton-atlas-opt build/plugin/bin/numerics-tblgen build/atlas/bin/* build/triton/triton/bin/*; do
        case "$tool" in *-test) continue ;; esac
        if [ -f "$tool" ] && [ -x "$tool" ]; then ln -sf "$PWD/$tool" build/bin/; fi
    done
}

# The lit tests: all of test/, or the files and folders given. Named tests because test is a shell builtin.
tests() {
    lit -sv "${@:-test}"
}

# The opt-in check on npu_model. Its results go in build/numerical, which the script wants new each run.
numerical() {
    local problem
    problem="$(npu_model_check)" || die "$problem"
    [ -x build/bin/atlas-opt ] && [ -x build/bin/atlas-emit ] || die "no atlas-opt or atlas-emit; run make setup.atlas.full"
    rm -rf build/numerical
    python test/numerical/test_matmul_relu.py --out build/numerical \
        --model-python "$NPU_MODEL_PYTHON" --model-root "$NPU_MODEL_ROOT"
}

# Tune a few equivalent Triton kernels with the execution-driven model. The
# compiler venv owns Triton/plugin; the adapter uses ATLAS_MODEL_PYTHON for the
# model venv's Torch dependency without importing a second Triton.
autotune_demo() {
    local problem
    problem="$(npu_model_check)" || die "$problem"
    [ -x build/bin/atlas-opt ] && [ -x build/bin/atlas-emit ] ||
        die "no atlas-opt or atlas-emit; run make setup.atlas.full"
    [ -n "${NPU_MODEL_ROOT:-}" ] || die "NPU_MODEL_ROOT is required"
    [ -n "${NPU_MODEL_PYTHON:-}" ] || die "NPU_MODEL_PYTHON is required"
    mkdir -p build/autotune
    ATLAS_MODEL_ROOT="${ATLAS_MODEL_ROOT:-$NPU_MODEL_ROOT}" \
        ATLAS_MODEL_PYTHON="${ATLAS_MODEL_PYTHON:-$NPU_MODEL_PYTHON}" \
        ATLAS_MLIR_ROOT="${ATLAS_MLIR_ROOT:-$PWD/third_party/atlas-mlir}" \
        ATLAS_OOT_BIN_DIR="${ATLAS_OOT_BIN_DIR:-$PWD/build/bin}" \
        TRITON_ATLAS_OPT="${TRITON_ATLAS_OPT:-$PWD/build/bin/triton-atlas-opt}" \
        python tools/demo/atlas_autotune_demo.py --report build/autotune/atlas-autotune.json
}

# Compile one user's ordinary Triton function through the frontend and every Atlas virtual pass. The result directory
# contains Triton assembly stages and final Atlas virtual IR, plus machine IR/program JSON when Atlas tools are built.
compile_kernel() {
    local spec="${1:-}" out="${2:-}"
    [ -n "$spec" ] && [ -n "$out" ] || die "usage: make demo.compile KERNEL_SPEC=<python-file> OUT=<new-output-dir>"
    shift 2
    [ -f "$spec" ] || die "kernel spec not found: $spec"
    local arg problem
    for arg in "$@"; do
        if [ "$arg" = "--run-model" ]; then
            problem="$(npu_model_check)" || die "$problem"
            [ -x build/bin/atlas-opt ] && [ -x build/bin/atlas-emit ] ||
                die "no atlas-opt or atlas-emit; run make setup.atlas.full"
            ATLAS_MODEL_ROOT="${ATLAS_MODEL_ROOT:-$NPU_MODEL_ROOT}"
            ATLAS_MODEL_PYTHON="${ATLAS_MODEL_PYTHON:-$NPU_MODEL_PYTHON}"
            ATLAS_MLIR_ROOT="${ATLAS_MLIR_ROOT:-$PWD/third_party/atlas-mlir}"
            ATLAS_OOT_BIN_DIR="${ATLAS_OOT_BIN_DIR:-$PWD/build/bin}"
            TRITON_ATLAS_OPT="${TRITON_ATLAS_OPT:-$PWD/build/bin/triton-atlas-opt}"
            export ATLAS_MODEL_ROOT ATLAS_MODEL_PYTHON ATLAS_MLIR_ROOT ATLAS_OOT_BIN_DIR TRITON_ATLAS_OPT
            break
        fi
    done
    python tools/demo/compile_triton_kernel.py "$spec" --out "$out" "$@"
}

# Exercise autotuning on non-matmul-only kernels: a BF16 elementwise tile and
# an FP8-to-BF16 MLP tile.  The same emitted-program and npu_model checks are
# used by the single-kernel demo.
autotune_matrix() {
    local problem
    problem="$(npu_model_check)" || die "$problem"
    [ -x build/bin/atlas-opt ] && [ -x build/bin/atlas-emit ] ||
        die "no atlas-opt or atlas-emit; run make setup.atlas.full"
    [ -n "${NPU_MODEL_ROOT:-}" ] || die "NPU_MODEL_ROOT is required"
    [ -n "${NPU_MODEL_PYTHON:-}" ] || die "NPU_MODEL_PYTHON is required"
    mkdir -p build/autotune
    ATLAS_MODEL_ROOT="${ATLAS_MODEL_ROOT:-$NPU_MODEL_ROOT}" \
        ATLAS_MODEL_PYTHON="${ATLAS_MODEL_PYTHON:-$NPU_MODEL_PYTHON}" \
        ATLAS_MLIR_ROOT="${ATLAS_MLIR_ROOT:-$PWD/third_party/atlas-mlir}" \
        ATLAS_OOT_BIN_DIR="${ATLAS_OOT_BIN_DIR:-$PWD/build/bin}" \
        TRITON_ATLAS_OPT="${TRITON_ATLAS_OPT:-$PWD/build/bin/triton-atlas-opt}" \
        python tools/demo/atlas_autotune_matrix.py --report build/autotune/atlas-autotune-matrix.json
}

# Inspect a Torch FX graph before Atlas lowering.  ROOFLINE_ARGS carries
# optional hardware overrides or --output/--cycles flags from Make.
roofline_fx() {
    local module="${1:-}"
    [ -n "$module" ] || die "usage: make roofline.fx MODULE=/path/to/model.py:Model"
    shift
    python tools/roofline.py fx --module "$module" "$@"
}

# Inspect an atlas-emit --program-json stream after lowering.  This is an
# accounting report only; it never performs numerical output verification.
roofline_program() {
    local program="${1:-}"
    [ -n "$program" ] || die "usage: make roofline.program PROGRAM=program.json"
    shift
    [ -f "$program" ] || die "program JSON not found: $program"
    python tools/roofline.py program --input "$program" "$@"
}

# Build the server in folder $1 and link it where editors look.
link_lsp() {
    cmake --build "$1" --target triton-atlas-lsp
    ln -sf "$PWD/$1/bin/triton-atlas-lsp" build/triton-atlas-lsp
}

"$@"
