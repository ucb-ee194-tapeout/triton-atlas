# Build the matmul-only perf-matmul kernel (one config, the fused tuner's winner blocks; no sweep).
# Run in the triton-atlas shell of COMMANDS.md section 1. FULL_FLOW, PERF_MATMUL_EXPORT and INTERLOCKED as in COMMANDS.md section 4.
CONFIG=bm64-bn256-bk128-mxu1 OPERANDS=fp8 python kernel_mm_tune.py perf-matmul "$WORK/kbuild-mm"
