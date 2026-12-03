// RUN: triton-atlas-opt %s --split-input-file --ttatlas-normalize | FileCheck %s

// Pass 2 rewrites the two ops Atlas has no instruction for. tt.clampf(x, lo, hi) becomes min(max(x, lo), hi), so lo > hi
// gives hi (rule triton-atlas/tt.clampf:bf16.result); propagateNan = all keeps the NaN-propagating op, none the other.
// arith.negf becomes x * -1, one VPU multiply by 0xBF80 (triton-atlas/arith.negf:bf16.result).

// CHECK-LABEL: tt.func @clamp_none
// CHECK-NOT: tt.clampf
// CHECK: %[[ABOVE:.*]] = arith.maxnumf %arg0, %arg1
// CHECK-NEXT: %[[CLAMPED:.*]] = arith.minnumf %[[ABOVE]], %arg2
// CHECK-NEXT: tt.return %[[CLAMPED]]
tt.func @clamp_none(%x: tensor<32x32xbf16>, %lo: tensor<32x32xbf16>, %hi: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
  %r = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<32x32xbf16>
  tt.return %r : tensor<32x32xbf16>
}

// -----

// CHECK-LABEL: tt.func @clamp_all
// CHECK-NOT: tt.clampf
// CHECK: %[[ABOVE:.*]] = arith.maximumf %arg0, %arg1
// CHECK-NEXT: %[[CLAMPED:.*]] = arith.minimumf %[[ABOVE]], %arg2
// CHECK-NEXT: tt.return %[[CLAMPED]]
tt.func @clamp_all(%x: tensor<32x32xbf16>, %lo: tensor<32x32xbf16>, %hi: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
  %r = tt.clampf %x, %lo, %hi, propagateNan = all : tensor<32x32xbf16>
  tt.return %r : tensor<32x32xbf16>
}

// -----

// CHECK-LABEL: tt.func @neg
// CHECK-NOT: arith.negf
// CHECK: %[[MINUS_ONE:.*]] = arith.constant dense<-1.000000e+00> : tensor<32x32xbf16>
// CHECK-NEXT: %[[PRODUCT:.*]] = arith.mulf %arg0, %[[MINUS_ONE]] : tensor<32x32xbf16>
// CHECK-NEXT: tt.return %[[PRODUCT]]
tt.func @neg(%x: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
  %r = arith.negf %x : tensor<32x32xbf16>
  tt.return %r : tensor<32x32xbf16>
}

// -----

// A scalar negate gets a scalar -1.
// CHECK-LABEL: tt.func @neg_scalar
// CHECK-NOT: arith.negf
// CHECK: %[[MINUS_ONE:.*]] = arith.constant -1.000000e+00 : bf16
// CHECK-NEXT: %[[PRODUCT:.*]] = arith.mulf %arg0, %[[MINUS_ONE]] : bf16
// CHECK-NEXT: tt.return %[[PRODUCT]]
tt.func @neg_scalar(%x: bf16) -> bf16 {
  %r = arith.negf %x : bf16
  tt.return %r : bf16
}
