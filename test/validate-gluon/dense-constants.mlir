// RUN: triton-atlas-opt %s --ttatlas-validate-gluon --ttatlas-lower-gluon-layouts-to-ttir | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "atlas:virtual", "ttg.threads-per-warp" = 1 : i32} {
  tt.func @tensor_constants() -> (tensor<2xi32, #blocked>, tensor<2xf32, #blocked>) {
    %values = arith.constant dense<[3, 5]> : tensor<2xi32, #blocked>
    %splat = arith.constant dense<1.25> : tensor<2xf32, #blocked>
    tt.return %values, %splat : tensor<2xi32, #blocked>, tensor<2xf32, #blocked>
  }
}

// CHECK-LABEL: tt.func @tensor_constants() -> (tensor<2xi32>, tensor<2xf32>)
// CHECK: arith.constant dense<[3, 5]> : tensor<2xi32>
// CHECK: arith.constant dense<1.250000e+00> : tensor<2xf32>
// CHECK: tt.return {{.*}} : tensor<2xi32>, tensor<2xf32>
