// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-gluon --verify-diagnostics

#blocked = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.threads-per-warp" = 1 : i32} {
  tt.func @element_type_change(%x: tensor<16xi32, #blocked>) {
    // expected-error @+1 {{'ttg.convert_layout' op requires the same element type for all operands and results}}
    %0 = ttg.convert_layout %x : tensor<16xi32, #blocked> -> tensor<16xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.threads-per-warp" = 1 : i32} {
  tt.func @shape_change(%x: tensor<16xi32, #blocked>) {
    // expected-error @+1 {{'ttg.convert_layout' op requires the same shape for all operands and results}}
    %0 = ttg.convert_layout %x : tensor<16xi32, #blocked> -> tensor<32xi32, #blocked>
    tt.return
  }
}
