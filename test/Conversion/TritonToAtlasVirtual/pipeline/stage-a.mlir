// RUN: triton-atlas-opt %S/../../../inputs/matmul_relu.ttir.mlir --ttatlas-pipeline | FileCheck %s --implicit-check-not='{{[ "]tt\.[a-z_.]+[ "(]}}'
// RUN: sed 's/^module {/module attributes {ttatlas.numerics_profile = "torch"} {/' %S/../../../inputs/mm32.ttir.mlir | triton-atlas-opt --ttatlas-pipeline | FileCheck %s --check-prefix=KLOOP

// The full pipeline (the order in lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp) turns the matmul + ReLU kernel into
// Atlas virtual IR with no TTIR left (--implicit-check-not). The weight arrives as the device's [n][k] tile (its slot
// says transposed), so there is no XLU transpose. The input stores f32; ttatlas-legalize-dtypes retypes the output to
// BF16.

// CHECK: func.func @matmul_relu_kernel() -> !atlas.virtual_state
// CHECK: atlas.virtual_start
// CHECK: atlas.virtual_input_fp8
// CHECK: atlas.virtual_input_fp8
// CHECK-NOT: atlas.virtual_xlu_transpose
// CHECK: atlas.virtual_mxu_load_weight
// CHECK: atlas.virtual_mxu_reset
// CHECK: atlas.virtual_mxu_readout_bf16
// CHECK: atlas.virtual_vpu_binary
// CHECK-SAME: kind = "max"
// CHECK: atlas.virtual_output_bf16
// CHECK-SAME: index = 0

// Under numerics_profile = "torch", mm32's K loop (zero start, one dot per iteration) goes through every pass, and its
// manifest lists the loop, the zero constant, the cast and the export's dot rule, sorted by id.
// KLOOP: func.func @mm32
// KLOOP-SAME: \22id\22:\22export/tt.dot:f8.result\22
// KLOOP-SAME: \22id\22:\22torch/arith.truncf:f32->bf16.result\22
// KLOOP-SAME: \22id\22:\22triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse\22
// KLOOP-SAME: \22id\22:\22triton-atlas/scf.for.result\22
