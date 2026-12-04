// RUN: triton-atlas-opt %s --ttatlas-validate-gluon --ttatlas-lower-gluon-layouts-to-ttir | FileCheck %s

#lhs = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#rhs = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "atlas:virtual", "ttg.threads-per-warp" = 1 : i32} {
  tt.func @layout_chain(%arg: tensor<16xi32, #gluon.auto_encoding>) -> tensor<16xi32, #lhs> {
    %a = gluon.set_auto_layout %arg : tensor<16xi32, #gluon.auto_encoding> -> tensor<16xi32, #lhs>
    %b = ttg.convert_layout %a : tensor<16xi32, #lhs> -> tensor<16xi32, #rhs>
    %c = ttg.convert_layout %b : tensor<16xi32, #rhs> -> tensor<16xi32, #lhs>
    tt.return %c : tensor<16xi32, #lhs>
  }
}

// CHECK: tt.func @layout_chain(%[[ARG:.*]]: tensor<16xi32>) -> tensor<16xi32> {
// CHECK-NEXT: tt.return %[[ARG]] : tensor<16xi32>
// CHECK-NEXT: }
