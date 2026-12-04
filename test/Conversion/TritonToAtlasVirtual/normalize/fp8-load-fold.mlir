// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --ttatlas-normalize --ttatlas-verify-contract=stage=2 | FileCheck %s

// An E4M3 value cast to f32 and then BF16 only to reach tt.dot operands (Inductor writes x_fp8.to(bf16) that way):
// pass 1 accepts it as an FP8 dot (rule triton-atlas/tt.fp_to_fp:f8->f32.result), and pass 2 removes both casts, so
// the dot reads the E4M3 values and needs no PACK. A transposed weight is transposed as FP8. Refusals:
// validate-ttir/reject-fp8-conversion.mlir; a cast left after pass 2: verify-contract/stage2.mlir.

// Inductor's linear: both operands cast up, the weight transposed. Under the default dot_bf16_operands (refuse) the
// dot is accepted, since it is an FP8 dot.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.seed"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:f8->f32.result"
// CHECK-LABEL: tt.func @linear
// CHECK-NOT: tt.fp_to_fp
// CHECK-NOT: arith.truncf
// CHECK: %[[T:.*]] = tt.trans %arg1 {order = array<i32: 1, 0>} : tensor<32x32xf8E4M3FN> -> tensor<32x32xf8E4M3FN>
// CHECK: tt.dot %arg0, %[[T]], %{{.*}} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
module {
  tt.func @linear(%x: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>, %p: tensor<32x32x!tt.ptr<f32>>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %xb = arith.truncf %x32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %w32 = tt.fp_to_fp %w : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %wb = arith.truncf %w32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %wt = tt.trans %wb {order = array<i32: 1, 0>} : tensor<32x32xbf16> -> tensor<32x32xbf16>
    %d = tt.dot %xb, %wt, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
    tt.store %p, %d : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// The narrowing as tt.fp_to_fp (rtne), and a size-1 reshape between the cast and the dot, which pass 2 moves into
// the load.
// CHECK-LABEL: tt.func @reshaped
// CHECK-NOT: tt.fp_to_fp
// CHECK-NOT: tt.reshape
// CHECK: %[[X:.*]] = tt.load %{{.*}} : tensor<32x32x!tt.ptr<f8E4M3FN>>
// CHECK: tt.dot %[[X]], %arg1, %{{.*}} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
module {
  tt.func @reshaped(%px: !tt.ptr<f8E4M3FN>, %w: tensor<32x32xf8E4M3FN>, %p: tensor<32x32x!tt.ptr<f32>>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %row = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %row3 = tt.expand_dims %row {axis = 2 : i32} : tensor<1x32xi32> -> tensor<1x32x1xi32>
    %c32 = arith.constant dense<32> : tensor<1x32x1xi32>
    %rw = arith.muli %row3, %c32 : tensor<1x32x1xi32>
    %col = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %col3 = tt.expand_dims %col {axis = 1 : i32} : tensor<1x32xi32> -> tensor<1x1x32xi32>
    %rb = tt.broadcast %rw : tensor<1x32x1xi32> -> tensor<1x32x32xi32>
    %cb = tt.broadcast %col3 : tensor<1x1x32xi32> -> tensor<1x32x32xi32>
    %off = arith.addi %rb, %cb : tensor<1x32x32xi32>
    %ps = tt.splat %px : !tt.ptr<f8E4M3FN> -> tensor<1x32x32x!tt.ptr<f8E4M3FN>>
    %pa = tt.addptr %ps, %off : tensor<1x32x32x!tt.ptr<f8E4M3FN>>, tensor<1x32x32xi32>
    %x = tt.load %pa : tensor<1x32x32x!tt.ptr<f8E4M3FN>>
    %x32 = tt.fp_to_fp %x : tensor<1x32x32xf8E4M3FN> -> tensor<1x32x32xf32>
    %xb = tt.fp_to_fp %x32, rounding = rtne : tensor<1x32x32xf32> -> tensor<1x32x32xbf16>
    %xr = tt.reshape %xb : tensor<1x32x32xbf16> -> tensor<32x32xbf16>
    %w32 = tt.fp_to_fp %w : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %wb = arith.truncf %w32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %d = tt.dot %xr, %wb, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
    tt.store %p, %d : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Under quantize_fp8 a folded dot takes no dot_fp8_scales entry (it is no BF16 dot); the entry names the BF16 dot,
// which pass 2 leaves for pass 5 to quantize.
// CHECK-LABEL: tt.func @beside_quantized
// CHECK: tt.dot %arg0, %arg1, %{{.*}} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
// CHECK: tt.dot %arg2, %arg3, %{{.*}} : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:5:5\22, \22s_x\22: 0, \22s_w\22: 0}]"} {
  tt.func @beside_quantized(%x: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>, %a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>, %p: tensor<32x32x!tt.ptr<f32>>, %q: tensor<32x32x!tt.ptr<f32>>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %xb = arith.truncf %x32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %w32 = tt.fp_to_fp %w : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %wb = arith.truncf %w32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %d = tt.dot %xb, %wb, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
    %e = tt.dot %a, %b, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":5:5)
    tt.store %p, %d : tensor<32x32x!tt.ptr<f32>>
    tt.store %q, %e : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// One cast-up value used as both operands, and by a second dot: every use is a dot operand, so all fold.
// CHECK-LABEL: tt.func @shared
// CHECK-NOT: tt.fp_to_fp
// CHECK: tt.dot %arg0, %arg0, %{{.*}} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
// CHECK: tt.dot %arg0, %arg1, %{{.*}} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
module {
  tt.func @shared(%x: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>, %p: tensor<32x32x!tt.ptr<f32>>, %q: tensor<32x32x!tt.ptr<f32>>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %x32 = tt.fp_to_fp %x : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %xb = arith.truncf %x32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %w32 = tt.fp_to_fp %w : tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %wb = arith.truncf %w32 : tensor<32x32xf32> to tensor<32x32xbf16>
    %d = tt.dot %xb, %xb, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
    %e = tt.dot %xb, %wb, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
    tt.store %p, %d : tensor<32x32x!tt.ptr<f32>>
    tt.store %q, %e : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}
