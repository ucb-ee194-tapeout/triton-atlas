// RUN: triton-atlas-opt %s --split-input-file --verify-diagnostics --ttatlas-verify-contract=stage=2

// Pass 2's contract: a later step of a ttatlas.k_chain takes the previous step's result (a chain's first dot may
// start from any accumulator, which pass 7 pushes); no scf.for with a constant trip count; no tt.reshape; no tt.fp_to_fp
// from E4M3.

tt.func @ok(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %d0 = tt.dot %a, %b, %zero {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 0, len = 2>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  %d1 = tt.dot %a, %b, %d0 {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 1, len = 2>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.return
}

// -----

// A bias as the first dot's accumulator is accepted.
tt.func @bias_in_dot(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %c: tensor<32x32xf32>) {
  %d = tt.dot %a, %b, %c : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.return
}

// -----

tt.func @constant_loop() {
  %c0 = arith.constant 0 : i32
  %c4 = arith.constant 4 : i32
  %c1 = arith.constant 1 : i32
  // expected-error @below {{contract of pass 2 broken: scf.for with a constant trip count is left}}
  scf.for %i = %c0 to %c4 step %c1 : i32 {
  }
  tt.return
}

// -----

tt.func @wrong_chain(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %d0 = tt.dot %a, %b, %zero {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 0, len = 2>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  // expected-error @below {{contract of pass 2 broken: ttatlas.k_chain step does not take the previous step's result}}
  %d1 = tt.dot %a, %b, %d0 {ttatlas.k_chain = #ttatlas.k_chain<id = 1, pos = 1, len = 2>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.return
}

// -----

tt.func @skipped_pos(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %d0 = tt.dot %a, %b, %zero {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 0, len = 3>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  // expected-error @below {{contract of pass 2 broken: ttatlas.k_chain step does not take the previous step's result}}
  %d2 = tt.dot %a, %b, %d0 {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 2, len = 3>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.return
}

// -----

// A later step that starts again from zero breaks the chain.
tt.func @restart(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %d0 = tt.dot %a, %b, %zero {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 0, len = 2>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  // expected-error @below {{contract of pass 2 broken: ttatlas.k_chain step does not take the previous step's result}}
  %d1 = tt.dot %a, %b, %zero {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 1, len = 2>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.return
}

// -----

tt.func @wrong_len(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %d0 = tt.dot %a, %b, %zero {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 0, len = 3>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  // expected-error @below {{contract of pass 2 broken: ttatlas.k_chain step does not take the previous step's result}}
  %d1 = tt.dot %a, %b, %d0 {ttatlas.k_chain = #ttatlas.k_chain<id = 0, pos = 1, len = 2>} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.return
}

// -----

tt.func @reshape_left(%x: tensor<1x32x32xf32>) {
  // expected-error @below {{contract of pass 2 broken: tt.reshape is left}}
  %y = tt.reshape %x : tensor<1x32x32xf32> -> tensor<32x32xf32>
  tt.return
}

// -----

// Pass 1 accepts an E4M3 -> f32 cast only on its way to tt.dot operands, and pass 2 removes it.
tt.func @fp8_widen_left(%x: tensor<32x32xf8E4M3FN>) {
  // expected-error @below {{contract of pass 2 broken: tt.fp_to_fp from f8E4M3FN is left}}
  %y = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.return
}
