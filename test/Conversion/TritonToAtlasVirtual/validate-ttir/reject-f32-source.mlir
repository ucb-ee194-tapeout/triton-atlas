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

// The default add_rounding, rne, is not lowered yet (the VPU add truncates), so it stops a kernel at an add or sub,
// whether BF16 or f32 (which the f32 policy retypes to BF16). add_rounding = truncate takes the VPU add
// (numerics-flags.mlir).
module {
  tt.func @f32_add(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.addf: numerics rule torch/arith.addf:bf16.result@add_rounding=rne is not lowered yet}}
    %s = arith.addf %af, %bf : tensor<32x32xf32>
    %r = arith.truncf %s : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

module {
  tt.func @f32_sub(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported arith.subf: numerics rule torch/arith.subf:bf16.result@add_rounding=rne is not lowered yet}}
    %s = arith.subf %af, %bf : tensor<32x32xf32>
    %r = arith.truncf %s : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A plain BF16 add or sub is refused the same way.
module {
  tt.func @bf16_add(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    // expected-error @below {{atlas: unsupported arith.addf: numerics rule torch/arith.addf:bf16.result@add_rounding=rne is not lowered yet}}
    %s = arith.addf %a, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

module {
  tt.func @bf16_sub(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    // expected-error @below {{atlas: unsupported arith.subf: numerics rule torch/arith.subf:bf16.result@add_rounding=rne is not lowered yet}}
    %s = arith.subf %a, %b : tensor<32x32xbf16>
    tt.return
  }
}
