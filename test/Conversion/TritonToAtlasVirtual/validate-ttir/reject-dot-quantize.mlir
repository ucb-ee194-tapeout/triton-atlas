// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-pipeline 2>&1 | FileCheck %s

// dot_bf16_operands = quantize_fp8 needs one dot_fp8_scales entry per BF16 tt.dot, keyed by the dot's loc: a dot
// with no entry is refused at the dot, an entry that names no dot at the module. (Under the default `refuse`, a BF16
// dot is refused outright: reject-dot.mlir.) Pass 5 refuses a K chain of quantized dots whose steps have different
// s_x + s_w, and a quantized dot that starts from a bias (Triton folds an f32 `acc + bias` into the dot), since only
// the chain's last step is rescaled; this holds whatever fold_bias_into_dot says.

// CHECK: k.py:5:5: error: atlas: unsupported tt.dot: has no dot_fp8_scales entry for loc k.py:5:5
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:9:9\22, \22s_x\22: 0, \22s_w\22: 0}]"} {
  tt.func @no_entry(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":5:5)
    tt.return
  }
}

// -----

// CHECK: error: atlas: unsupported builtin.module: dot_fp8_scales names loc k.py:7:7, which is no BF16 tt.dot
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:5:5\22, \22s_x\22: 0, \22s_w\22: 0}, {\22loc\22: \22k.py:7:7\22, \22s_x\22: 0, \22s_w\22: 0}]"} {
  tt.func @extra_entry(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":5:5)
    tt.return
  }
}

// -----

// CHECK: k.py:71:5: error: atlas: unsupported linalg.matmul: a quantized dot chained onto another with a different s_x + s_w; only the chain's last step is rescaled
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:70:5\22, \22s_x\22: -2, \22s_w\22: 1}, {\22loc\22: \22k.py:71:5\22, \22s_x\22: -1, \22s_w\22: 1}]"} {
  tt.func public @chain_sums_differ(%a0: !tt.ptr<bf16>, %b0: !tt.ptr<bf16>, %a1: !tt.ptr<bf16>, %b1: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %l0s = tt.splat %a0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %l0p = tt.addptr %l0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %l0p : tensor<32x32x!tt.ptr<bf16>>
    %m0s = tt.splat %b0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %m0p = tt.addptr %m0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %m0 = tt.load %m0p : tensor<32x32x!tt.ptr<bf16>>
    %l1s = tt.splat %a1 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %l1p = tt.addptr %l1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l1 = tt.load %l1p : tensor<32x32x!tt.ptr<bf16>>
    %m1s = tt.splat %b1 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %m1p = tt.addptr %m1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %m1 = tt.load %m1p : tensor<32x32x!tt.ptr<bf16>>
    %d0 = tt.dot %l0, %m0, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":70:5)
    %d1 = tt.dot %l1, %m1, %d0 : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":71:5)
    %o = arith.truncf %d1 : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// CHECK: k.py:90:5: error: atlas: unsupported linalg.matmul: a quantized dot's accumulator must be +0 or another quantized dot; only the chain's last step is rescaled, so a bias in the accumulator (Triton folds an f32 acc + bias there) would be added unscaled; add the bias after a BF16 cast of the dot instead
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:90:5\22, \22s_x\22: 0, \22s_w\22: 0}]"} {
  tt.func public @folded_bias(%a0: !tt.ptr<bf16>, %b0: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %l0s = tt.splat %a0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %l0p = tt.addptr %l0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %l0p : tensor<32x32x!tt.ptr<bf16>>
    %m0s = tt.splat %b0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %m0p = tt.addptr %m0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %m0 = tt.load %m0p : tensor<32x32x!tt.ptr<bf16>>
    %bls = tt.splat %bias : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %blp = tt.addptr %bls, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %bl = tt.load %blp : tensor<32x32x!tt.ptr<bf16>>
    %bv = arith.extf %bl : tensor<32x32xbf16> to tensor<32x32xf32>
    %d0 = tt.dot %l0, %m0, %bv : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":90:5)
    %o = arith.truncf %d0 : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// A dot whose operands are E4M3 values cast to BF16 is an FP8 dot (normalize/fp8-load-fold.mlir), so an entry naming
// it names no BF16 dot.
// CHECK: error: atlas: unsupported builtin.module: dot_fp8_scales names loc k.py:5:5, which is no BF16 tt.dot
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:5:5\22, \22s_x\22: 0, \22s_w\22: 0}]"} {
  tt.func @entry_for_fp8_up(%x: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %xb = arith.truncf %x32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %w32 = tt.fp_to_fp %w : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %wb = arith.truncf %w32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %d = tt.dot %xb, %wb, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":5:5)
    tt.return
  }
}

// -----

// An E4M3 operand cast up (an FP8 operand) beside a computed BF16 operand: one dot can't mix them.
// CHECK: k.py:6:6: error: atlas: unsupported tt.dot: multiplies FP8 and BF16 operands; dot_bf16_operands = quantize_fp8 needs both BF16
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:6:6\22, \22s_x\22: 0, \22s_w\22: 0}]"} {
  tt.func @fp8_up_beside_bf16(%x: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %xb = arith.truncf %x32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %d = tt.dot %xb, %w, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":6:6)
    tt.return
  }
}
