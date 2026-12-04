// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// Conversions other than BF16 <-> f32, BF16 -> E4M3 feeding a tt.dot (accepted: validate-ttir/numerics-rules.mlir) and
// E4M3 -> f32 -> BF16 feeding tt.dot operands (accepted: normalize/fp8-load-fold.mlir).

tt.func @truncf_to_fp8(%x: tensor<32x32xf32>) {
  // expected-error @below {{atlas: unsupported arith.truncf: converts f32 to f8E4M3FN; only BF16 <-> f32, BF16 -> FP8 E4M3 for a tt.dot operand and FP8 E4M3 -> f32 -> BF16 for tt.dot operands are accepted}}
  // expected-error @below {{failed to legalize operation 'arith.truncf' that was explicitly marked illegal}}
  %r = arith.truncf %x : tensor<32x32xf32> to tensor<32x32xf8E4M3FN>
  tt.return
}

// -----

tt.func @fp_to_fp_to_e5m2(%x: tensor<32x32xbf16>) {
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: converts bf16 to f8E5M2; only BF16 <-> f32, BF16 -> FP8 E4M3 for a tt.dot operand and FP8 E4M3 -> f32 -> BF16 for tt.dot operands are accepted}}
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

// -----

// The BF16 value of an E4M3 -> f32 -> BF16 cast also stored: the casts can't go, so the widening is refused.
tt.func @fp8_up_dot_and_store(%x: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>, %p: tensor<32x32x!tt.ptr<bf16>>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: widens f8E4M3FN to f32 for something other than a cast to BF16 used only as tt.dot operands (through size-1 reshapes, then at most one transpose into the second operand); an FP8 value has no other lowering}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  %xb = arith.truncf %x32 : tensor<32x32xf32> to tensor<32x32xbf16>
  %d = tt.dot %xb, %xb, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
  tt.store %p, %xb : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// A transpose into the first operand: the XLU transposes FP8 only as a weight.
tt.func @fp8_up_trans_lhs(%x: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: widens f8E4M3FN to f32 for something other than a cast to BF16 used only as tt.dot operands (through size-1 reshapes, then at most one transpose into the second operand); an FP8 value has no other lowering}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  %xb = arith.truncf %x32 : tensor<32x32xf32> to tensor<32x32xbf16>
  %xt = tt.trans %xb {order = array<i32: 1, 0>} : tensor<32x32xbf16> -> tensor<32x32xbf16>
  %d = tt.dot %xt, %xt, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
  tt.return
}

// -----

// E5M2 has no lowering, cast up or not.
tt.func @e5m2_up(%x: tensor<32x32xf8E5M2>) {
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: converts f8E5M2 to f32; only BF16 <-> f32, BF16 -> FP8 E4M3 for a tt.dot operand and FP8 E4M3 -> f32 -> BF16 for tt.dot operands are accepted}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %x32 = tt.fp_to_fp %x : tensor<32x32xf8E5M2> -> tensor<32x32xf32>
  tt.return
}

// -----

// The f32 value itself stored: its one use has no result to cast to BF16.
tt.func @fp8_up_f32_stored(%x: tensor<32x32xf8E4M3FN>, %p: tensor<32x32x!tt.ptr<f32>>) {
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: widens f8E4M3FN to f32 for something other than a cast to BF16 used only as tt.dot operands (through size-1 reshapes, then at most one transpose into the second operand); an FP8 value has no other lowering}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  tt.store %p, %x32 : tensor<32x32x!tt.ptr<f32>>
  tt.return
}

// -----

// A reshape after the transpose: pass 2 moves no reshape past a tt.trans, so the casts can't go.
tt.func @fp8_up_reshape_after_trans(%w: tensor<32x32xf8E4M3FN>, %x: tensor<32x32xbf16>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: widens f8E4M3FN to f32 for something other than a cast to BF16 used only as tt.dot operands (through size-1 reshapes, then at most one transpose into the second operand); an FP8 value has no other lowering}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %w32 = tt.fp_to_fp %w : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  %wb = arith.truncf %w32 : tensor<32x32xf32> to tensor<32x32xbf16>
  %wt = tt.trans %wb {order = array<i32: 1, 0>} : tensor<32x32xbf16> -> tensor<32x32xbf16>
  %wr = tt.reshape %wt : tensor<32x32xbf16> -> tensor<32x32xbf16>
  %d = tt.dot %x, %wr, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
  tt.return
}
