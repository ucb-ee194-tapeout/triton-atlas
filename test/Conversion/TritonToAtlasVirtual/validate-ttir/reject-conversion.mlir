// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// Conversions Atlas has no op for.

tt.func @sitofp(%x: tensor<32x32xf32>, %i: tensor<32x32xi32>, %c: i1, %p: !tt.ptr<f32>) {
  // expected-error @below {{atlas: unsupported arith.sitofp: no direct Atlas equivalent: a conversion between integer and float, to other float formats, scaled, or flushing denormals}}
  // expected-error @below {{failed to legalize operation 'arith.sitofp' that was explicitly marked illegal}}
  %r = arith.sitofp %i : tensor<32x32xi32> to tensor<32x32xf32>
  tt.return
}

// -----

// tt.fp_to_fp narrowing f32 to BF16 must round to nearest even, as Atlas does.
tt.func @fp_to_fp_rtz(%x: tensor<32x32xf32>) {
  // expected-error @below {{atlas: unsupported tt.fp_to_fp: narrows with rounding rtz; Atlas rounds to nearest even (rtne) only}}
  // expected-error @below {{failed to legalize operation 'tt.fp_to_fp' that was explicitly marked illegal}}
  %r = tt.fp_to_fp %x, rounding = rtz : tensor<32x32xf32> -> tensor<32x32xbf16>
  tt.return
}

// -----

// numerics_profile = reference accepts an f32 to BF16 cast only on a tl.dot result (the MXU's BF16 readout, so the cast
// changes nothing) or on one f32 add, sub, mul or div of BF16 values (reject-f32-source.mlir). Any other f32 value is
// refused: the cast would round it, which the VPU can't do for f32 values.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @truncf_of_input(%x: tensor<32x32xf32>) {
    // expected-error @below {{atlas: unsupported arith.truncf: numerics rule torch/arith.truncf:f32->bf16.result: rounds an f32 value that is not a tl.dot result}}
    %r = arith.truncf %x : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @fp_to_fp_of_input(%x: tensor<32x32xf32>) {
    // expected-error @below {{atlas: unsupported tt.fp_to_fp: numerics rule torch/tt.fp_to_fp:f32->bf16.result: rounds an f32 value that is not a tl.dot result}}
    %r = tt.fp_to_fp %x, rounding = rtne : tensor<32x32xf32> -> tensor<32x32xbf16>
    tt.return
  }
}
