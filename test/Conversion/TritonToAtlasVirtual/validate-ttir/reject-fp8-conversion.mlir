// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// Conversions other than BF16 <-> f32 and BF16 -> E4M3 feeding a tt.dot (accepted: validate-ttir/numerics-rules.mlir).

tt.func @truncf_to_fp8(%x: tensor<32x32xf32>) {
  // expected-error @below {{atlas: unsupported arith.truncf: converts f32 to f8E4M3FN; only BF16 <-> f32 and BF16 -> FP8 E4M3 for a tt.dot operand are accepted}}
  // expected-error @below {{failed to legalize operation 'arith.truncf' that was explicitly marked illegal}}
  %r = arith.truncf %x : tensor<32x32xf32> to tensor<32x32xf8E4M3FN>
  tt.return
}

// -----

tt.func @fp_to_fp_to_e5m2(%x: tensor<32x32xbf16>) {
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: converts bf16 to f8E5M2; only BF16 <-> f32 and BF16 -> FP8 E4M3 for a tt.dot operand are accepted}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %r = tt.fp_to_fp %x, rounding = rtne : tensor<32x32xbf16> -> tensor<32x32xf8E5M2>
  tt.return
}

// -----

tt.func @fp_to_fp_fp8_stored(%x: tensor<32x32xbf16>, %p: tensor<32x32x!tt.ptr<f8E4M3FN>>) {
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: an FP8 value must feed tt.dot operands directly; an FP8 store or any other use has no lowering}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %r = tt.fp_to_fp %x, rounding = rtne : tensor<32x32xbf16> -> tensor<32x32xf8E4M3FN>
  tt.store %p, %r : tensor<32x32x!tt.ptr<f8E4M3FN>>
  tt.return
}

// -----

// One use that is not a tt.dot operand refuses the cast, even when another use is one.
tt.func @fp_to_fp_fp8_dot_and_store(%x: tensor<32x32xbf16>, %w: tensor<32x32xf8E4M3FN>, %p: tensor<32x32x!tt.ptr<f8E4M3FN>>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: an FP8 value must feed tt.dot operands directly; an FP8 store or any other use has no lowering}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %r = tt.fp_to_fp %x, rounding = rtne : tensor<32x32xbf16> -> tensor<32x32xf8E4M3FN>
  %d = tt.dot %r, %w, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.store %p, %r : tensor<32x32x!tt.ptr<f8E4M3FN>>
  tt.return
}
