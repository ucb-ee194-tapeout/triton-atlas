# Source this under bash to build and run Triton kernels with triton-atlas at commit d799bbd.
# Set before sourcing:
#   TRITON_ATLAS  a triton-atlas checkout at d799bbd with its .venv and build/ already made (make setup)
#   LLVM_INSTALL  the LLVM install that checkout was built against
#   PERFMODEL     an executable that runs penguin-perfmodel (bb2d5cd, built with --features rtl-numerics) with --interlocked
#                 added, e.g. a one-line wrapper:  exec <npu-model-rs> "$@" --interlocked
# Rewritten from the env file used for these builds (venv, env.sh, build/bin on PATH, LLVM, perfmodel, npu target).
source "$TRITON_ATLAS/.venv/bin/activate"
(cd "$TRITON_ATLAS" && source env.sh >/dev/null 2>&1)
export PATH="$TRITON_ATLAS/build/bin:$PATH"
export LLVM_INSTALL_DIR="$LLVM_INSTALL"
export PENGUIN_PERFMODEL="$PERFMODEL"
export TRITON_ATLAS_TARGET=npu
export PYTHONWARNINGS=ignore
