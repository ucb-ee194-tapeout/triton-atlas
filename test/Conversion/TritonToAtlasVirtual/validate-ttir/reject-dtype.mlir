// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// Other dtypes the precision policy doesn't take: Atlas loads FP8 E4M3 or BF16 and writes BF16, which the driver
// converts to f32 if the output is f32.

tt.func @f16_load(%p: !tt.ptr<f16>) {
  %ps = tt.splat %p : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
  // expected-error @below {{atlas: unsupported tt.load: loads f16; Atlas loads FP8 E4M3 or BF16 only}}
  // expected-error @below {{failed to legalize operation 'tt.load' that was explicitly marked illegal}}
  %v = tt.load %ps : tensor<32x32x!tt.ptr<f16>>
  tt.return
}

// -----

tt.func @fp8_store(%p: !tt.ptr<f8E4M3FN>, %v: tensor<32x32xf8E4M3FN>) {
  %ps = tt.splat %p : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
  // expected-error @below {{atlas: unsupported tt.store: stores f8E4M3FN; Atlas writes BF16, which the driver converts to f32 only}}
  // expected-error @below {{failed to legalize operation 'tt.store' that was explicitly marked illegal}}
  tt.store %ps, %v : tensor<32x32x!tt.ptr<f8E4M3FN>>
  tt.return
}

// -----

// An f32 constant is accepted only when BF16 holds it exactly (zero, one), since Atlas has no f32 datapath and
// pass 5 would round it. Under torch, f32_arithmetic is refuse by default; under isa it takes
// f32_arithmetic = "refuse" to get the same check (the default there retypes the constant and reports it).
module attributes {ttatlas.numerics_profile = "torch"} {
  tt.func @constants_torch(%p: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %one = arith.constant 1.000000e+00 : f32
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse: an f32 constant that BF16 can't hold exactly}}
    %tenth = arith.constant dense<1.000000e-01> : tensor<32x32xf32>
    tt.return
  }
}

// -----

module attributes {ttatlas.f32_arithmetic = "refuse"} {
  tt.func @scalar_constant_isa(%p: !tt.ptr<bf16>) {
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse: an f32 constant that BF16 can't hold exactly}}
    %tenth = arith.constant 1.000000e-01 : f32
    tt.return
  }
}

// -----

// The isa default rounds the constant in pass 5 and reports it, so pass 1 accepts it.
module {
  tt.func @tenth_isa(%p: !tt.ptr<bf16>) {
    %tenth = arith.constant 1.000000e-01 : f32
    tt.return
  }
}
