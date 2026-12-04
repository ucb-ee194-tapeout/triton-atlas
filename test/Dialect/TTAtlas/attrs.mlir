// RUN: triton-atlas-opt %s | triton-atlas-opt | FileCheck %s

// Every ttatlas tag parses, verifies and prints back unchanged.

// The numerics options the backend writes on the module.
// CHECK: module attributes {ttatlas.add_rounding = "truncate", ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:3:8\22, \22s_x\22: -2, \22s_w\22: 1}]", ttatlas.dram_base = 2415919104 : i64, ttatlas.exp_clamp = true, ttatlas.f32_arithmetic = "refuse", ttatlas.layout = #ttatlas<layout tile_major>, ttatlas.matmul_unit = "mxu0", ttatlas.numerics_explicit = "[\22matmul_unit\22]", ttatlas.numerics_rules = [{count = 2 : i64, domain = true, id = "hw/math.exp:bf16.result@exp_clamp=false", loc = "k.py:4:8", site = "math.exp:bf16"}], ttatlas.precision_policy = "fp8-bf16-v1"}
module attributes {ttatlas.add_rounding = "truncate", ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:3:8\22, \22s_x\22: -2, \22s_w\22: 1}]", ttatlas.dram_base = 2415919104 : i64, ttatlas.exp_clamp = true, ttatlas.f32_arithmetic = "refuse", ttatlas.layout = #ttatlas<layout tile_major>, ttatlas.matmul_unit = "mxu0", ttatlas.numerics_explicit = "[\22matmul_unit\22]", ttatlas.numerics_rules = [{count = 2 : i64, domain = true, id = "hw/math.exp:bf16.result@exp_clamp=false", loc = "k.py:4:8", site = "math.exp:bf16"}], ttatlas.precision_policy = "fp8-bf16-v1"} {
  // CHECK: func.func @tags() attributes {ttatlas.kernel = "{\22version\22: 5}"}
  func.func @tags() attributes {ttatlas.kernel = "{\22version\22: 5}"} {
    // CHECK: ttatlas.slot = #ttatlas.slot<index = 0, kind = memory, arg = 1, role = weight_fp8_kn, offset = 0, row_stride = 32, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 32], vector_layout = none, transposed = false, host_dtype = f8E4M3FN, tile_dtype = f8E4M3FN>
    %a = tt.get_program_id x {ttatlas.slot = #ttatlas.slot<index = 0, kind = memory, arg = 1, role = weight_fp8_kn, offset = 0, row_stride = 32, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 32], vector_layout = none, transposed = false, host_dtype = f8E4M3FN, tile_dtype = f8E4M3FN>} : i32
    // CHECK: ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 1, len = 4>
    %b = tt.get_program_id x {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 1, len = 4>} : i32
    // CHECK: ttatlas.fold_bias_into_dot = true
    %c = tt.get_program_id x {ttatlas.fold_bias_into_dot = true} : i32
    // The v2 slot: masked other (-inf spelled as a word), a vector, a transposed weight and a constant tile.
    // CHECK: #ttatlas.slot<index = 0, kind = memory, arg = 0, role = activation_fp8, offset = 0, row_stride = 32, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 20], other = -inf : bf16, vector_layout = none, transposed = false, host_dtype = bf16, tile_dtype = bf16>
    %f = tt.get_program_id x {ttatlas.slot = #ttatlas.slot<index = 0, kind = memory, arg = 0, role = activation_fp8, offset = 0, row_stride = 32, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 20], other = -inf : bf16, vector_layout = none, transposed = false, host_dtype = bf16, tile_dtype = bf16>} : i32
    // CHECK: #ttatlas.slot<index = 2, kind = memory, arg = 3, role = bias_bf16, offset = 7, row_stride = 1, col_stride = 1, block = [0, 0, 1, 32], valid = [0, 0, 1, 32], other = 1.000000e+00 : bf16, vector_layout = cols, transposed = false, host_dtype = bf16, tile_dtype = bf16>
    %g = tt.get_program_id x {ttatlas.slot = #ttatlas.slot<index = 2, kind = memory, arg = 3, role = bias_bf16, offset = 7, row_stride = 1, col_stride = 1, block = [0, 0, 1, 32], valid = [0, 0, 1, 32], other = 1.0 : bf16, vector_layout = cols, transposed = false, host_dtype = bf16, tile_dtype = bf16>} : i32
    // CHECK: #ttatlas.slot<index = 1, kind = memory, arg = 1, role = weight_fp8_nk, offset = 64, row_stride = 64, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 32], vector_layout = none, transposed = true, host_dtype = f8E4M3FN, tile_dtype = f8E4M3FN>
    %h = tt.get_program_id x {ttatlas.slot = #ttatlas.slot<index = 1, kind = memory, arg = 1, role = weight_fp8_nk, offset = 64, row_stride = 64, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 32], vector_layout = none, transposed = true, host_dtype = f8E4M3FN, tile_dtype = f8E4M3FN>} : i32
    // A slot that moves with the program IDs: offset and the column bound of valid (48 at cell 0, outside the tile).
    // CHECK: #ttatlas.slot<index = 4, kind = memory, arg = 2, role = output_bf16, offset = 0, row_stride = 48, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 48], offset_pid = [32, 1536, 0], valid_pid = [0, 0, 0, 0, 0, 0, 0, 0, 0, -32, 0, 0], vector_layout = none, transposed = false, host_dtype = bf16, tile_dtype = bf16>
    %j = tt.get_program_id x {ttatlas.slot = #ttatlas.slot<index = 4, kind = memory, arg = 2, role = output_bf16, offset = 0, row_stride = 48, col_stride = 1, block = [0, 0, 32, 32], valid = [0, 0, 32, 48], offset_pid = [32, 1536, 0], valid_pid = [0, 0, 0, 0, 0, 0, 0, 0, 0, -32, 0, 0], vector_layout = none, transposed = false, host_dtype = bf16, tile_dtype = bf16>} : i32
    // CHECK: #ttatlas.slot<index = 3, kind = constant, role = constant_bf16, block = [0, 0, 32, 32], valid = [0, 0, 32, 32], pattern = dense<32640> : tensor<32x32xi16>, vector_layout = none, transposed = false, host_dtype = bf16, tile_dtype = bf16>
    %i = tt.get_program_id x {ttatlas.slot = #ttatlas.slot<index = 3, kind = constant, role = constant_bf16, block = [0, 0, 32, 32], valid = [0, 0, 32, 32], pattern = dense<32640> : tensor<32x32xi16>, vector_layout = none, transposed = false, host_dtype = bf16, tile_dtype = bf16>} : i32
    return
  }
}
