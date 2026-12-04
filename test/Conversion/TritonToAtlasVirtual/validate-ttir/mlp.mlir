// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/mlp.ttir.mlir \
// RUN:   | triton-atlas-opt --ttatlas-validate-ttir --ttatlas-verify-contract=stage=1 | FileCheck %s

// Pass 1 accepts the 32x32 MLP (x and w FP8, the bias and the output BF16) and changes nothing. The stage-1 contract
// check runs after it. The MLP adds its bias, so it needs add_rounding = truncate: the default (rne) add is not
// lowered yet.

// CHECK: tt.func public @mlp
// CHECK: tt.load %{{.*}}
// CHECK: tt.load %{{.*}}
// CHECK: tt.load %{{.*}}
// CHECK: tt.trans
// CHECK: tt.dot
// CHECK: arith.maxnumf
// CHECK: tt.store %{{.*}}, %{{.*}}
