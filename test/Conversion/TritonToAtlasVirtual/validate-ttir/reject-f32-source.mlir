// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// An f32 source: Atlas has no f32 datapath, and no precision policy allows one yet. f32 outputs are allowed.

tt.func @f32_load(%p: !tt.ptr<f32>) {
  %ps = tt.splat %p : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
  // expected-error @below {{atlas: unsupported tt.load: an f32 source; Atlas has no f32 datapath and no precision policy allows one yet}}
  // expected-error @below {{failed to legalize operation 'tt.load' that was explicitly marked illegal}}
  %v = tt.load %ps : tensor<32x32x!tt.ptr<f32>>
  tt.return
}

// -----

// Under reference, an f32 add, sub, mul or div is defined only as one op on two BF16 values, rounded to BF16 right away
// (triton-atlas/f32.arith.rounded_once). An operand that is not a widened BF16 value makes it a chain, refused as
// triton-atlas/f32.chain.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @f32_add_reference(%x: tensor<32x32xf32>) {
    // expected-error @below {{atlas: unsupported arith.addf: refused by numerics rule triton-atlas/f32.chain}}
    %r = arith.addf %x, %x : tensor<32x32xf32>
    tt.return
  }
}

// -----

// A rounded-once op feeding another f32 op before the narrowing cast: a*b+c kept in f32.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @mul_then_add(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.mulf: refused by numerics rule triton-atlas/f32.chain}}
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %s = arith.addf %p, %af : tensor<32x32xf32>
    %r = arith.truncf %s : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An exact op between the f32 op and the cast is outside the pattern (a deliberately narrower subset).
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @mul_then_max(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.mulf: refused by numerics rule triton-atlas/f32.chain}}
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %m = arith.maximumf %p, %zero : tensor<32x32xf32>
    %r = arith.truncf %m : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A second user of the f32 result: another op reads the unrounded value.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @two_users(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.mulf: refused by numerics rule triton-atlas/f32.chain}}
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %r = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    %s = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An f32 constant BF16 can't hold exactly (0.1) is refused as a constant, before any op reads it.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @inexact_constant(%a: tensor<32x32xbf16>) {
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse: an f32 constant that BF16 can't hold exactly}}
    %c = arith.constant dense<1.000000e-01> : tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %p = arith.mulf %af, %c : tensor<32x32xf32>
    %r = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A rounded-once add or sub needs torch's exact BF16 add, which is not lowered yet (the VPU add truncates).
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @rounded_once_add(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.addf: numerics rule torch/arith.addf:bf16.result is planned}}
    %s = arith.addf %af, %bf : tensor<32x32xf32>
    %r = arith.truncf %s : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @rounded_once_sub(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.subf: numerics rule torch/arith.subf:bf16.result is planned}}
    %s = arith.subf %af, %bf : tensor<32x32xf32>
    %r = arith.truncf %s : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A plain BF16 add or sub under reference is refused the same way.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @bf16_add(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    // expected-error @below {{atlas: unsupported arith.addf: numerics rule torch/arith.addf:bf16.result is planned}}
    %s = arith.addf %a, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @bf16_sub(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    // expected-error @below {{atlas: unsupported arith.subf: numerics rule torch/arith.subf:bf16.result is planned}}
    %s = arith.subf %a, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The divide's declared domain applies to a constant divisor: 0 is outside it.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @divide_by_zero(%a: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.divf: numerics rule atlas-mlir/arith.divf:bf16.result: a denominator constant other than a positive normal value}}
    %q = arith.divf %af, %zero : tensor<32x32xf32>
    %r = arith.truncf %q : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}
