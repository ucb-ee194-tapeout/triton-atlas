// RUN: triton-atlas-opt %S/../../../inputs/matmul_relu.ttir.mlir --ttatlas-pipeline | FileCheck %s --implicit-check-not='{{[ "]tt\.[a-z_.]+[ "(]}}'
// RUN: sed 's/^module {/module attributes {ttatlas.numerics_profile = "torch"} {/' %S/../../../inputs/mm32.ttir.mlir | triton-atlas-opt --ttatlas-pipeline | FileCheck %s --check-prefix=KLOOP
// RUN: triton-atlas-opt %s --ttatlas-pipeline | FileCheck %s --check-prefix=ELEMENTWISE

// The full pipeline (the order in lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp) turns the matmul + ReLU kernel into
// Atlas virtual IR with no TTIR left (--implicit-check-not). The weight arrives as the device's [n][k] tile (its slot
// says transposed), so there is no XLU transpose. The input stores f32; ttatlas-legalize-dtypes retypes the output to
// BF16.

// CHECK: func.func @matmul_relu_kernel() -> !atlas.virtual_state
// CHECK: atlas.virtual_start
// CHECK: atlas.virtual_input_fp8
// CHECK: atlas.virtual_input_fp8
// CHECK-NOT: atlas.virtual_xlu_transpose
// CHECK: atlas.virtual_mxu_load_weight
// CHECK: atlas.virtual_mxu_reset
// CHECK: atlas.virtual_mxu_readout_bf16
// CHECK: atlas.virtual_vpu_binary
// CHECK-SAME: kind = "max"
// CHECK: atlas.virtual_output_bf16
// CHECK-SAME: index = 0

// Under numerics_profile = "torch", mm32's K loop (zero start, one dot per iteration) goes through every pass, and its
// manifest lists the loop, the zero constant, the cast and the export's dot rule, sorted by id.
// KLOOP: func.func @mm32
// KLOOP-SAME: \22id\22:\22export/tt.dot:f8.result\22
// KLOOP-SAME: \22id\22:\22torch/arith.truncf:f32->bf16.result\22
// KLOOP-SAME: \22id\22:\22triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse\22
// KLOOP-SAME: \22id\22:\22triton-atlas/scf.for.result\22

// A softmax (a row max, a subtract, an exp, a row sum, a divide) and a negate then clamp (pass 2 shows the rewrite
// in normalize/clamp-neg.mlir), as TTIR, through every pass
// under isa. The manifest lists each op's own rule: the softmax has no rule of its own.
// ELEMENTWISE: module attributes
// ELEMENTWISE-SAME: id = "hw/arith.subf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/arith.divf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/arith.negf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/math.exp:bf16.result@exp_clamp=true"
// ELEMENTWISE-SAME: id = "triton-atlas/tt.clampf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/tt.reduce:addf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/tt.reduce:maxnumf:bf16.result"
// The row sum starts from a +0 seed tile, so the denominator is the reduction added to a zero splat.
// ELEMENTWISE-LABEL: func.func @softmax_kernel
// ELEMENTWISE: kind = "row_max"
// ELEMENTWISE: kind = "exp"
// ELEMENTWISE: [[ROWS:%.*]] = "atlas.virtual_vpu_reduce"({{.*}}) <{kind = "row_sum"}>
// ELEMENTWISE-NEXT: [[ZERO:%.*]] = "atlas.virtual_vpu_splat"() <{bits = 0 : i32}>
// ELEMENTWISE-NEXT: "atlas.virtual_vpu_binary"([[ROWS]], [[ZERO]]) <{kind = "add"}>
// ELEMENTWISE: kind = "recip"
// ELEMENTWISE-LABEL: func.func @neg_clamp_kernel
module {
  tt.func public @softmax_kernel(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = arith.muli %1, %cst_0 : tensor<32x1xi32>
    %3 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %4 = tt.addptr %3, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %5 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %6 = tt.broadcast %4 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %7 = tt.broadcast %5 : tensor<1x32xi32> -> tensor<32x32xi32>
    %8 = tt.addptr %6, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %x = tt.load %8 : tensor<32x32x!tt.ptr<bf16>>
    %mx = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: bf16, %b: bf16):
      %m = arith.maxnumf %a, %b : bf16
      tt.reduce.return %m : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    %mx1 = tt.expand_dims %mx {axis = 1 : i32} : tensor<32xbf16> -> tensor<32x1xbf16>
    %mxb = tt.broadcast %mx1 : tensor<32x1xbf16> -> tensor<32x32xbf16>
    %d = arith.subf %x, %mxb : tensor<32x32xbf16>
    %e = math.exp %d : tensor<32x32xbf16>
    %sm = "tt.reduce"(%e) <{axis = 1 : i32}> ({
    ^bb0(%a: bf16, %b: bf16):
      %m = arith.addf %a, %b : bf16
      tt.reduce.return %m : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    %sm1 = tt.expand_dims %sm {axis = 1 : i32} : tensor<32xbf16> -> tensor<32x1xbf16>
    %smb = tt.broadcast %sm1 : tensor<32x1xbf16> -> tensor<32x32xbf16>
    %y = arith.divf %e, %smb : tensor<32x32xbf16>
    %9 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %10 = tt.addptr %9, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %11 = tt.broadcast %10 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %12 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %12, %y : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
  tt.func public @neg_clamp_kernel(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32>
    %lo = arith.constant dense<-2.000000e+00> : tensor<32x32xbf16>
    %hi = arith.constant dense<4.000000e+00> : tensor<32x32xbf16>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = arith.muli %1, %cst_0 : tensor<32x1xi32>
    %3 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %4 = tt.addptr %3, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %5 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %6 = tt.broadcast %4 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %7 = tt.broadcast %5 : tensor<1x32xi32> -> tensor<32x32xi32>
    %8 = tt.addptr %6, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %x = tt.load %8 : tensor<32x32x!tt.ptr<bf16>>
    %n = arith.negf %x : tensor<32x32xbf16>
    %c = tt.clampf %n, %lo, %hi, propagateNan = none : tensor<32x32xbf16>
    %9 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %10 = tt.addptr %9, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %11 = tt.broadcast %10 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %12 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %12, %c : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
