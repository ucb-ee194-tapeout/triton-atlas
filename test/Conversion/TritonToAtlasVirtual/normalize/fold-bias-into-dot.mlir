// RUN: triton-atlas-opt %s --split-input-file --ttatlas-normalize | FileCheck %s --check-prefixes=CHECK,FLAG-OFF
// RUN: triton-atlas-opt %s --split-input-file --ttatlas-normalize=fold-bias-into-dot=true | FileCheck %s --check-prefixes=CHECK,FLAG-ON

// Pass 2 folds a separate bias add after a dot into the dot's accumulator (which pass 7 pushes with VMATPUSH.ABF16)
// when either switch is on: the pass flag fold-bias-into-dot, or the module tag ttatlas.fold_bias_into_dot, which
// compiler.py sets from Triton's AtlasOptions.fold_bias_into_dot. Otherwise the add stays. The first three cases are
// one module-tag setting each; the RUN lines run every case with the flag off (as Triton runs it: tag only) and on.
//
//   flag \ tag | absent | false | true
//   off        | add    | add   | fold
//   on         | fold   | fold  | fold

// No module tag. The add reads the dot result through a cast to BF16 (`acc.to(bf16) + bias`, which Triton's combine
// does not fold); the fold widens the BF16 bias to the dot's f32 accumulator.
// CHECK-LABEL: tt.func @tag_absent
// FLAG-OFF: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %{{.*}} :
// FLAG-OFF-NEXT: %[[T:.*]] = arith.truncf %[[DOT]]
// FLAG-OFF-NEXT: arith.addf %[[T]], %arg2
// FLAG-ON: %[[WIDE:.*]] = arith.extf %arg2 : tensor<32x32xbf16> to tensor<32x32xf32>
// FLAG-ON-NEXT: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[WIDE]] :
// FLAG-ON-NEXT: %[[T:.*]] = arith.truncf %[[DOT]]
// FLAG-ON-NOT: arith.addf
// CHECK: tt.return
module {
  tt.func @tag_absent(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %t = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %y = arith.addf %t, %bias : tensor<32x32xbf16>
    tt.return %y : tensor<32x32xbf16>
  }
}

// -----

// Module tag false.
// CHECK-LABEL: tt.func @tag_false
// FLAG-OFF: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %{{.*}} :
// FLAG-OFF-NEXT: arith.addf %[[DOT]], %arg2
// FLAG-ON: tt.dot %{{.*}}, %{{.*}}, %arg2 :
// FLAG-ON-NOT: arith.addf
// CHECK: tt.return
module attributes {ttatlas.fold_bias_into_dot = false} {
  tt.func @tag_false(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.addf %d, %bias : tensor<32x32xf32>
    tt.return %y : tensor<32x32xf32>
  }
}

// -----

// Module tag true: folded whatever the flag says.
// CHECK-LABEL: tt.func @tag_true
// CHECK: tt.dot %{{.*}}, %{{.*}}, %arg2 :
// CHECK-NOT: arith.addf
// CHECK: tt.return
module attributes {ttatlas.fold_bias_into_dot = true} {
  tt.func @tag_true(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.addf %d, %bias : tensor<32x32xf32>
    tt.return %y : tensor<32x32xf32>
  }
}

// -----

// Never past another op: relu(acc) + bias is a different function from relu(acc + bias), so the add stays.
// CHECK-LABEL: tt.func @after_relu
// CHECK: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %{{.*}} :
// CHECK-NEXT: %[[R:.*]] = arith.maxnumf %[[DOT]]
// CHECK-NEXT: arith.addf %[[R]], %arg2
module attributes {ttatlas.fold_bias_into_dot = true} {
  tt.func @after_relu(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %r = arith.maxnumf %d, %zero : tensor<32x32xf32>
    %y = arith.addf %r, %bias : tensor<32x32xf32>
    tt.return %y : tensor<32x32xf32>
  }
}

// -----

// A bias already in the accumulator (Triton's combine folds an f32 `acc + bias`) stays there with either setting.
// CHECK-LABEL: tt.func @folded_by_triton
// CHECK: tt.dot %{{.*}}, %{{.*}}, %arg2 :
// CHECK-NOT: arith.addf
// CHECK: tt.return
module {
  tt.func @folded_by_triton(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %d = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return %d : tensor<32x32xf32>
  }
}
