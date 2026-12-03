// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// math.clampf: no pattern. Triton's own clamp is tt.clampf, which pass 2 rewrites (test/Conversion/TritonToAtlasVirtual/normalize/clamp-neg.mlir).

tt.func @clampf(%x: tensor<32x32xf32>) {
  // expected-error @below {{atlas: unsupported math.clampf: no direct Atlas equivalent: no clamp op (tt.clampf is accepted, as a max then a min)}}
  // expected-error @below {{failed to legalize operation 'math.clampf' that was explicitly marked illegal}}
  %r = math.clampf %x to [%x, %x] : tensor<32x32xf32>
  tt.return
}

// -----

// A clamp is refused under reference: the rule's text says atlas-mlir refuses the BF16 sign clamp at -0 and NaN.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @clamp(%a: tensor<32x32xbf16>, %lo: tensor<32x32xbf16>, %hi: tensor<32x32xbf16>) {
    // expected-error @below {{atlas: unsupported tt.clampf: refused by numerics rule triton-atlas/tt.clampf:bf16.support}}
    %c = tt.clampf %a, %lo, %hi, propagateNan = none : tensor<32x32xbf16>
    tt.return
  }
}
