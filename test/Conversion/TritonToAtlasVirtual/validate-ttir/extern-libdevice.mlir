// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics | FileCheck %s
// RUN: triton-atlas-opt %s --split-input-file --ttatlas-pipeline --verify-diagnostics | FileCheck %s --check-prefix=PIPE --implicit-check-not='{{[ "]tt\.[a-z_.]+[ "(]}}'

// Triton's CUDA libdevice module (what the backend's get_module_map returns) lowers libdevice.exp and libdevice.rsqrt
// to the externs __nv_expf and __nv_rsqrtf. Pass 1 accepts those two on f32 and refuses every other symbol by name.

// Default options: both compile. Pass 1 records the extern's own rule, then the rules of the math op it stands for:
// the f32 policy (f32_arithmetic=bf16) and the BF16 exp or rsqrt rule.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.extf:bf16->f32.result"
// CHECK-SAME: id = "triton-atlas/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16", loc = "{{.*}}", site = "math.exp:f32"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16", loc = "{{.*}}", site = "math.rsqrt:f32"
// CHECK-SAME: id = "triton-atlas/math.exp:bf16.result@exp_clamp=true", loc = "{{.*}}", site = "math.exp:bf16"
// CHECK-SAME: id = "triton-atlas/math.rsqrt:bf16.result", loc = "{{.*}}", site = "math.rsqrt:bf16"
// CHECK-SAME: id = "triton-atlas/tt.extern_elementwise:__nv_expf:f32.result", loc = "{{.*}}", site = "tt.extern_elementwise:__nv_expf:f32"
// CHECK-SAME: id = "triton-atlas/tt.extern_elementwise:__nv_rsqrtf:f32.result", loc = "{{.*}}", site = "tt.extern_elementwise:__nv_rsqrtf:f32"
// Through every pass the externs are the same exp and rsqrt table lookups as math.exp and math.rsqrt (pass 2 rewrites
// them), and no TTIR is left.
// PIPE-LABEL: func.func @both
// PIPE: kind = "exp"
// PIPE: kind = "sqrt"
// PIPE-NEXT: kind = "recip"
module {
  tt.func public @both(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %c = arith.constant dense<32> : tensor<32x1xi32>
    %2 = arith.muli %1, %c : tensor<32x1xi32>
    %3 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %4 = tt.addptr %3, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %5 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %6 = tt.broadcast %4 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %7 = tt.broadcast %5 : tensor<1x32xi32> -> tensor<32x32xi32>
    %8 = tt.addptr %6, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %x = tt.load %8 : tensor<32x32x!tt.ptr<bf16>>
    %xf = arith.extf %x : tensor<32x32xbf16> to tensor<32x32xf32>
    %e = tt.extern_elementwise %xf {libname = "", libpath = "", pure = true, symbol = "__nv_expf"} : (tensor<32x32xf32>) -> tensor<32x32xf32>
    %r = tt.extern_elementwise %e {libname = "", libpath = "", pure = true, symbol = "__nv_rsqrtf"} : (tensor<32x32xf32>) -> tensor<32x32xf32>
    %y = arith.truncf %r : tensor<32x32xf32> to tensor<32x32xbf16>
    %9 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %10 = tt.addptr %9, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %11 = tt.broadcast %10 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %12 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %12, %y : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// f32_arithmetic=refuse is the author's own choice to refuse f32 ops: it refuses the extern through the f32 policy rule.
module attributes {ttatlas.f32_arithmetic = "refuse"} {
  tt.func @refuse(%x: tensor<32x32xf32>) {
    // expected-error @below {{atlas: unsupported tt.extern_elementwise: refused by numerics rule triton-atlas/f32.support@f32_arithmetic=refuse}}
    %e = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__nv_expf"} : (tensor<32x32xf32>) -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// Any other symbol is refused by name, through the other.support rule.
module {
  tt.func @other(%x: tensor<32x32xf32>) {
    // expected-error @below {{atlas: unsupported tt.extern_elementwise: refused by numerics rule triton-atlas/tt.extern_elementwise:other.support (tt.extern_elementwise:__nv_sinf:f32)}}
    %e = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__nv_sinf"} : (tensor<32x32xf32>) -> tensor<32x32xf32>
    tt.return
  }
}
