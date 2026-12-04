// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// tt.dot other than FP8 E4M3 x FP8 E4M3 into f32: Atlas's MXU takes FP8 tiles, and pass 5 expects Triton's f32 dot
// result (its type labels the MXU's BF16 accumulator). BF16 dot inputs, the common Inductor case, need an FP8
// conversion and a scale-code rule that don't exist yet. They are accepted only with dot_bf16_operands = quantize_fp8
// (convert/dot-quantize-fp8.mlir; the refusals under it are in reject-dot-quantize.mlir).

tt.func @bf16(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  // expected-error @below {{atlas: unsupported tt.dot: multiplies bf16; Atlas's MXU takes FP8 E4M3 only}}
  // expected-error @below {{failed to legalize operation 'tt.dot' that was explicitly marked illegal}}
  %d = tt.dot %a, %b, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
  tt.return
}

// -----

tt.func @bf16_acc(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
  // expected-error @below {{atlas: unsupported tt.dot: accumulates in bf16; pass 5 expects Triton's f32 dot result}}
  // expected-error @below {{failed to legalize operation 'tt.dot' that was explicitly marked illegal}}
  %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xbf16>
  tt.return
}

// -----

// A bias as the accumulator: pass 2 adds it after the chain, with the VPU add. The default add_rounding, rne, is not
// lowered yet, so pass 1 refuses it at the tt.dot.
module {
  tt.func @bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    // expected-error @below {{atlas: unsupported tt.dot: numerics rule torch/arith.addf:bf16.result@add_rounding=rne is not lowered yet}}
    %d = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// A K loop that starts from a bias is the same case.
module {
  tt.func @loop_with_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c4 step %c1 iter_args(%s = %bias) -> (tensor<32x32xf32>) : i32 {
      // expected-error @below {{atlas: unsupported tt.dot: numerics rule torch/arith.addf:bf16.result@add_rounding=rne is not lowered yet}}
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// With add_rounding = truncate a merged sum and a bias are accepted: one chain, per triton-atlas/tt.dot:f8.fusion
// (normalize/chains.mlir @dot_plus_dot shows pass 2 turning it into one chain).
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @sum_and_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %d0 = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}
