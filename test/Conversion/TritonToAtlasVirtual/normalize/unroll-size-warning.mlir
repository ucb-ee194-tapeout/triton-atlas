// RUN: triton-atlas-opt %s --split-input-file --ttatlas-normalize --verify-diagnostics | FileCheck %s

// A K loop of 1500 steps unrolls to 1500 dots, about 1500 x 23 = 34500 program words, more than the 32768 one Atlas
// program may hold at our pin. Pass 2 still unrolls it and only warns: the real size is checked at the end. With the
// module tag ttatlas.keep_k_loop pass 7 keeps the chain as a loop that costs one K step, so the same kernel draws no
// warning (the second case).

// The loop is still fully unrolled: 1500 dots and no scf.for left.
// CHECK-LABEL: tt.func @long_k
// CHECK-NOT: scf.for
// CHECK-COUNT-1500: tt.dot
// CHECK-NOT: scf.for
// CHECK: tt.return

// expected-warning @below {{ttatlas-normalize: unrolled to 1500 dots, at least 34500 program words; Atlas runs at most 32768 words per program, so this kernel will likely fail the program-size check}}
tt.func @long_k(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) -> tensor<32x32xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %c0 = arith.constant 0 : i32
  %c1500 = arith.constant 1500 : i32
  %c1 = arith.constant 1 : i32
  %acc = scf.for %k = %c0 to %c1500 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
    %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    scf.yield %d : tensor<32x32xf32>
  }
  tt.return %acc : tensor<32x32xf32>
}

// -----

// CHECK-LABEL: tt.func @long_k_kept
// CHECK-COUNT-1500: tt.dot
// CHECK: tt.return
module attributes {ttatlas.keep_k_loop = true} {
  tt.func @long_k_kept(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) -> tensor<32x32xf32> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c1500 = arith.constant 1500 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c1500 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    tt.return %acc : tensor<32x32xf32>
  }
}
