// RUN: triton-atlas-opt %S/../../../inputs/mlp.ttir.mlir --ttatlas-normalize --ttatlas-verify-contract=stage=2 | FileCheck %s

// Triton's combine folded the MLP's bias into the dot's accumulator. Pass 2 keeps it there (pass 7 pushes it into the
// MXU), and the ReLU reads the dot. The stage-2 contract check runs after it.

// CHECK: tt.func public @mlp
// CHECK: %[[BIAS:.*]] = tt.broadcast %{{.*}} : tensor<1x32xf32> -> tensor<32x32xf32>
// CHECK: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[BIAS]]
// CHECK-NOT: arith.addf
// CHECK: arith.maxnumf %[[DOT]], %{{.*}} : tensor<32x32xf32>
// CHECK: tt.store
