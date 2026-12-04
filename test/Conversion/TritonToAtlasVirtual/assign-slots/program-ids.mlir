// Pass 6 on kernels indexed by program IDs (TorchInductor's, test/inputs/grid): each slot's offset_pid gives how it moves
// per program ID, and a mask bound in the program IDs gives valid_pid (N = 48: the column bound 48 - 32 x). The inputs'
// BF16 adds compile with add_rounding = truncate: under the default, rne, the exact add makes these 64-wide kernels
// too large for the instruction memory.
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/grid/add_64x64.mlir | triton-atlas-opt - --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --ttatlas-verify-contract=stage=6 -o %t.add_64x64
// RUN: FileCheck %s --input-file=%t.add_64x64 --check-prefix=add_64x64
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/grid/layernorm_64x32.mlir | triton-atlas-opt - --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --ttatlas-verify-contract=stage=6 -o %t.layernorm_64x32
// RUN: FileCheck %s --input-file=%t.layernorm_64x32 --check-prefix=layernorm_64x32
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/grid/softmax_64x32.mlir | triton-atlas-opt - --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --ttatlas-verify-contract=stage=6 -o %t.softmax_64x32
// RUN: FileCheck %s --input-file=%t.softmax_64x32 --check-prefix=softmax_64x32
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/grid/mlp_64x64x64.mlir | triton-atlas-opt - --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --ttatlas-verify-contract=stage=6 -o %t.mlp_64x64x64
// RUN: FileCheck %s --input-file=%t.mlp_64x64x64 --check-prefix=mlp_64x64x64
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/grid/mlp_64x32x64.mlir | triton-atlas-opt - --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --ttatlas-verify-contract=stage=6 -o %t.mlp_64x32x64
// RUN: FileCheck %s --input-file=%t.mlp_64x32x64 --check-prefix=mlp_64x32x64
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/grid/mlp_64x48x64.mlir | triton-atlas-opt - --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --ttatlas-verify-contract=stage=6 -o %t.mlp_64x48x64
// RUN: FileCheck %s --input-file=%t.mlp_64x48x64 --check-prefix=mlp_64x48x64

// Flat 1024-element blocks: every slot moves 1024 elements per x.
// add_64x64: #ttatlas.slot<index = 0, kind = memory, arg = 0, role = bias_bf16, offset = 0, {{.*}}, offset_pid = [1024, 0, 0], vector_layout = rows
// add_64x64: #ttatlas.slot<index = 0, kind = memory, arg = 1, role = output_bf16, offset = 0, {{.*}}, offset_pid = [1024, 0, 0], vector_layout = rows

// Rows of 32: x and the output move 1024 per x; gamma and beta (args 1 and 2) don't move, so they have no offset_pid.
// layernorm_64x32: arg = 0, role = constant_bf16, offset = 0, {{.*}}, offset_pid = [1024, 0, 0], vector_layout
// layernorm_64x32: arg = 1, role = bias_bf16, offset = 0, row_stride = 1, col_stride = 1, block = [0, 0, 32, 1], valid = [0, 0, 32, 1], vector_layout
// layernorm_64x32: arg = 2, role = bias_bf16, offset = 0, row_stride = 1, col_stride = 1, block = [0, 0, 32, 1], valid = [0, 0, 32, 1], vector_layout
// layernorm_64x32: arg = 3, role = output_bf16, offset = 0, {{.*}}, offset_pid = [1024, 0, 0], vector_layout

// softmax_64x32: arg = 0, role = constant_bf16, offset = 0, {{.*}}, offset_pid = [1024, 0, 0], vector_layout
// softmax_64x32-DAG: arg = 1, role = output_bf16, offset = 0, {{.*}}, offset_pid = [1024, 0, 0], vector_layout
// softmax_64x32-DAG: arg = 2, role = output_bf16, offset = 0, {{.*}}, offset_pid = [1024, 0, 0], vector_layout

// x moves 32 rows (32 * K = 2048) per y, W 32 rows per x, the bias 32 per x; the output both: 32 per x, 32 * N per y.
// mlp_64x64x64-DAG: arg = 0, role = activation_fp8, offset = 0, {{.*}}, offset_pid = [0, 2048, 0], vector_layout
// mlp_64x64x64-DAG: arg = 1, role = weight_fp8_nk, offset = 0, {{.*}}, offset_pid = [2048, 0, 0], vector_layout
// mlp_64x64x64-DAG: arg = 2, role = bias_bf16, offset = 0, {{.*}}, offset_pid = [32, 0, 0], vector_layout
// mlp_64x64x64-DAG: arg = 3, role = output_bf16, offset = 0, row_stride = 64, {{.*}}, offset_pid = [32, 2048, 0], vector_layout

// mlp_64x32x64: arg = 3, role = output_bf16, offset = 0, row_stride = 32, {{.*}}, offset_pid = [32, 1024, 0], vector_layout

// N = 48: W's rows, the bias's lanes and the output's columns are bounded by 48 - 32 x (cell x = 1 keeps 16).
// mlp_64x48x64-DAG: arg = 1, role = weight_fp8_nk, offset = 0, row_stride = 64, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 48, 32], offset_pid = [2048, 0, 0], valid_pid = [0, 0, 0, 0, 0, 0, -32, 0, 0, 0, 0, 0], other
// mlp_64x48x64-DAG: arg = 2, role = bias_bf16, offset = 0, row_stride = 1, col_stride = 1, block = [0, 0, 32, 1], valid = [0, 0, 48, 1], offset_pid = [32, 0, 0], valid_pid = [0, 0, 0, 0, 0, 0, -32, 0, 0, 0, 0, 0], other
// mlp_64x48x64-DAG: arg = 3, role = output_bf16, offset = 0, row_stride = 48, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 48], offset_pid = [32, 1536, 0], valid_pid = [0, 0, 0, 0, 0, 0, 0, 0, 0, -32, 0, 0], vector_layout
