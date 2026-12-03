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

// -----

// Under the reference profile, an f32 add, sub, mul or div of widened BF16 values (or constants BF16 holds exactly)
// that a narrowing cast rounds right away becomes the BF16 op, and the casts go (rule
// triton-atlas/f32.arith.rounded_once; pass 1 checked the pattern).
// CHECK-LABEL: tt.func @rounded_once_mul
// CHECK-NOT: arith.extf
// CHECK-NOT: tt.fp_to_fp
// CHECK-NOT: arith.truncf
// CHECK: %[[PRODUCT:.*]] = arith.mulf %arg0, %arg1 : tensor<32x32xbf16>
// CHECK-NEXT: tt.return %[[PRODUCT]]
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @rounded_once_mul(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = tt.fp_to_fp %b : tensor<32x32xbf16> -> tensor<32x32xf32>
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %r = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return %r : tensor<32x32xbf16>
  }
}

// -----

// A scalar constant spread over the tile by tt.splat becomes a BF16 splat; a tile constant a BF16 tile constant.
// CHECK-LABEL: tt.func @rounded_once_div
// CHECK-NOT: f32
// CHECK: %[[TWO:.*]] = arith.constant 2.000000e+00 : bf16
// CHECK-NEXT: %[[SPLAT:.*]] = tt.splat %[[TWO]] : bf16 -> tensor<32x32xbf16>
// CHECK-NEXT: %[[QUOTIENT:.*]] = arith.divf %arg0, %[[SPLAT]] : tensor<32x32xbf16>
// CHECK: %[[HALF:.*]] = arith.constant dense<5.000000e-01> : tensor<32x32xbf16>
// CHECK-NEXT: arith.mulf %[[QUOTIENT]], %[[HALF]] : tensor<32x32xbf16>
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @rounded_once_div(%a: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
    %two = arith.constant 2.000000e+00 : f32
    %half = arith.constant dense<5.000000e-01> : tensor<32x32xf32>
    %splat = tt.splat %two : f32 -> tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %q = arith.divf %af, %splat : tensor<32x32xf32>
    %qb = tt.fp_to_fp %q, rounding = rtne : tensor<32x32xf32> -> tensor<32x32xbf16>
    %qf = arith.extf %qb : tensor<32x32xbf16> to tensor<32x32xf32>
    %h = arith.mulf %qf, %half : tensor<32x32xf32>
    %hb = arith.truncf %h : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return %hb : tensor<32x32xbf16>
  }
}

// -----

// The same widened value on both sides (x * x), and one widened value shared by a mul and a div: each widen cast goes
// once, and only when nothing else reads it.
// CHECK-LABEL: tt.func @shared_widen
// CHECK-NOT: f32
// CHECK: %[[SQUARE:.*]] = arith.mulf %arg0, %arg0 : tensor<32x32xbf16>
// CHECK-NEXT: %[[QUOTIENT:.*]] = arith.divf %arg0, %arg1 : tensor<32x32xbf16>
// CHECK-NEXT: tt.return %[[SQUARE]], %[[QUOTIENT]]
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @shared_widen(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) -> (tensor<32x32xbf16>, tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    %p = arith.mulf %af, %af : tensor<32x32xf32>
    %pb = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    %q = arith.divf %af, %bf : tensor<32x32xf32>
    %qb = arith.truncf %q : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return %pb, %qb : tensor<32x32xbf16>, tensor<32x32xbf16>
  }
}

// -----

// Under isa the f32 ops stay: pass 5 retypes them, so the casts matter to nothing here.
// CHECK-LABEL: tt.func @isa_keeps_f32
// CHECK: arith.extf
// CHECK: arith.mulf {{.*}} : tensor<32x32xf32>
// CHECK: arith.truncf
tt.func @isa_keeps_f32(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
  %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
  %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
  %p = arith.mulf %af, %bf : tensor<32x32xf32>
  %r = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.return %r : tensor<32x32xbf16>
}
