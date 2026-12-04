// RUN: triton-atlas-opt %S/../../../inputs/matmul_relu.ttir.mlir --ttatlas-pipeline | FileCheck %s --implicit-check-not='{{[ "]tt\.[a-z_.]+[ "(]}}'
// RUN: triton-atlas-opt %S/../../../inputs/mm32.ttir.mlir --ttatlas-pipeline | FileCheck %s --check-prefix=KLOOP
// RUN: triton-atlas-opt %s --split-input-file --ttatlas-pipeline | FileCheck %s --check-prefix=ELEMENTWISE
// RUN: triton-atlas-opt %s --split-input-file --ttatlas-pipeline | FileCheck %s --check-prefix=ROUTE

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

// mm32's K loop (zero start, one dot per iteration) goes through every pass, and its manifest lists the dot's rule,
// the zero constant, the cast and the loop, sorted by id.
// KLOOP: func.func @mm32
// KLOOP-SAME: \22id\22:\22hw/tt.dot:f8.result@matmul_unit=mxu1\22
// KLOOP-SAME: \22id\22:\22triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16\22
// KLOOP-SAME: \22id\22:\22triton-atlas/arith.truncf:f32->bf16.result\22
// KLOOP-SAME: \22id\22:\22triton-atlas/scf.for.result\22

// A softmax (a row max, a subtract, an exp, a row sum, a divide), a negate then clamp (pass 2 shows the rewrite
// in normalize/clamp-neg.mlir), the table functions and three composites, as TTIR, through every pass
// with add_rounding = truncate (one VPU add per add; the exact add has its own test, convert/exact-add.mlir). The composites (sigmoid, the tanh form of GELU,
// RMSNorm) have no rule of their own: the manifest lists each of their ops' rules.
// ELEMENTWISE: module attributes
// ELEMENTWISE-SAME: id = "hw/arith.addf:bf16.result@add_rounding=truncate"
// ELEMENTWISE-SAME: id = "hw/arith.mulf:bf16.result"
// ELEMENTWISE-SAME: id = "hw/arith.subf:bf16.result@add_rounding=truncate"
// ELEMENTWISE-SAME: id = "hw/math.exp2:bf16.result"
// ELEMENTWISE-SAME: id = "hw/math.sqrt:bf16.result"
// ELEMENTWISE-SAME: id = "hw/math.tanh:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/arith.divf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/arith.negf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/math.exp:bf16.result@exp_clamp=true"
// ELEMENTWISE-SAME: id = "triton-atlas/math.rsqrt:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/tt.clampf:bf16.result"
// ELEMENTWISE-SAME: id = "triton-atlas/tt.reduce:addf:bf16.result@add_rounding=truncate"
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
// sqrt, then rsqrt (sqrt, then recip), then tanh, then exp2: one table instruction each, and no clamp before exp2.
// ELEMENTWISE-LABEL: func.func @tables_kernel
// ELEMENTWISE: kind = "sqrt"
// ELEMENTWISE-NEXT: kind = "sqrt"
// ELEMENTWISE-NEXT: kind = "recip"
// ELEMENTWISE-NEXT: kind = "tanh"
// ELEMENTWISE-NEXT: kind = "exp2"
// Sigmoid, 1 / (1 + exp(-x)): a multiply by -1, the clamped exp, an add, the reciprocal, and a multiply by the numerator 1.
// ELEMENTWISE-LABEL: func.func @sigmoid_kernel
// ELEMENTWISE: kind = "mul"
// ELEMENTWISE: kind = "max"
// ELEMENTWISE-NEXT: kind = "exp"
// ELEMENTWISE: kind = "add"
// ELEMENTWISE-NEXT: kind = "recip"
// ELEMENTWISE-NEXT: kind = "mul"
// GELU, tanh form: x + k0 * x^3, times k1, the tanh table, plus 1, then the products with x / 2.
// ELEMENTWISE-LABEL: func.func @gelu_kernel
// ELEMENTWISE: kind = "tanh"
// ELEMENTWISE: kind = "add"
// ELEMENTWISE: kind = "mul"
// ELEMENTWISE: kind = "mul"
// RMSNorm: the row sum of x * x, the mean, an epsilon, then x times 1 / sqrt.
// ELEMENTWISE-LABEL: func.func @rmsnorm_kernel
// ELEMENTWISE: kind = "row_sum"
// ELEMENTWISE: kind = "sqrt"
// ELEMENTWISE-NEXT: kind = "recip"
// ELEMENTWISE: kind = "mul"
module attributes {ttatlas.add_rounding = "truncate"} {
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
  tt.func public @tables_kernel(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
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
    %s = math.sqrt %x : tensor<32x32xbf16>
    %r = math.rsqrt %s : tensor<32x32xbf16>
    %t = math.tanh %r : tensor<32x32xbf16>
    %y = math.exp2 %t : tensor<32x32xbf16>
    %9 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %10 = tt.addptr %9, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %11 = tt.broadcast %10 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %12 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %12, %y : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
  tt.func public @sigmoid_kernel(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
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
    %one = arith.constant dense<1.000000e+00> : tensor<32x32xbf16>
    %n = arith.negf %x : tensor<32x32xbf16>
    %e = math.exp %n : tensor<32x32xbf16>
    %d = arith.addf %e, %one : tensor<32x32xbf16>
    %y = arith.divf %one, %d : tensor<32x32xbf16>
    %9 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %10 = tt.addptr %9, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %11 = tt.broadcast %10 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %12 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %12, %y : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
  tt.func public @gelu_kernel(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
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
    %one = arith.constant dense<1.000000e+00> : tensor<32x32xbf16>
    %half = arith.constant dense<5.000000e-01> : tensor<32x32xbf16>
    %k0 = arith.constant dense<4.468750e-02> : tensor<32x32xbf16>
    %k1 = arith.constant dense<7.968750e-01> : tensor<32x32xbf16>
    %x2 = arith.mulf %x, %x : tensor<32x32xbf16>
    %x3 = arith.mulf %x2, %x : tensor<32x32xbf16>
    %c = arith.mulf %x3, %k0 : tensor<32x32xbf16>
    %u = arith.addf %x, %c : tensor<32x32xbf16>
    %v = arith.mulf %u, %k1 : tensor<32x32xbf16>
    %t = math.tanh %v : tensor<32x32xbf16>
    %w = arith.addf %t, %one : tensor<32x32xbf16>
    %h = arith.mulf %x, %half : tensor<32x32xbf16>
    %y = arith.mulf %h, %w : tensor<32x32xbf16>
    %9 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %10 = tt.addptr %9, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %11 = tt.broadcast %10 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %12 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %12, %y : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
  tt.func public @rmsnorm_kernel(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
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
    %mean_k = arith.constant dense<3.125000e-02> : tensor<32xbf16>
    %eps = arith.constant dense<9.765625e-04> : tensor<32xbf16>
    %sq = arith.mulf %x, %x : tensor<32x32xbf16>
    %sum = "tt.reduce"(%sq) <{axis = 1 : i32}> ({
    ^bb0(%a: bf16, %b: bf16):
      %m = arith.addf %a, %b : bf16
      tt.reduce.return %m : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    %mean = arith.mulf %sum, %mean_k : tensor<32xbf16>
    %var = arith.addf %mean, %eps : tensor<32xbf16>
    %inv = math.rsqrt %var : tensor<32xbf16>
    %inv1 = tt.expand_dims %inv {axis = 1 : i32} : tensor<32xbf16> -> tensor<32x1xbf16>
    %invb = tt.broadcast %inv1 : tensor<32x1xbf16> -> tensor<32x32xbf16>
    %y = arith.mulf %x, %invb : tensor<32x32xbf16>
    %9 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %10 = tt.addptr %9, %2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %11 = tt.broadcast %10 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %12 = tt.addptr %11, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %12, %y : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// The bias on MXU1 (bias_on_mxu, on by default with matmul_unit = mxu1 and the exact add): a quantized linear layer,
// matmul then a per-column scale then a per-column bias, through every pass. The scale is loaded already multiplied by
// 2^t (scale_shifted_bf16, with the bias_pieces_fp8 slot as its companion and the contraction length k), the bias as FP8
// pieces, and the add is one MXU1 accumulate against the selector tile (constant_fp8) followed by a multiply by 2^-t
// (bias_unshift_bf16): no exact add (its sign takes a tanh).
// ROUTE-LABEL: func.func @qlinear_kernel
// ROUTE-SAME: \22companion\22:3
// ROUTE-SAME: \22k\22:32
// ROUTE-SAME: \22role\22:\22scale_shifted_bf16\22
// ROUTE-SAME: \22role\22:\22bias_pieces_fp8\22
// ROUTE-SAME: \22role\22:\22constant_fp8\22
// ROUTE-SAME: \22role\22:\22bias_unshift_bf16\22
// ROUTE-SAME: \22id\22:\22triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false\22
// ROUTE: atlas.virtual_mxu_readout_bf16
// ROUTE: kind = "mul"
// ROUTE: atlas.virtual_mxu_load_weight
// ROUTE: atlas.virtual_mxu_load_acc_bf16
// ROUTE: atlas.virtual_mxu_accumulate
// ROUTE: atlas.virtual_mxu_readout_bf16
// ROUTE: kind = "mul"
// ROUTE-NOT: kind = "tanh"
// ROUTE: atlas.virtual_output_bf16
module attributes {ttatlas.matmul_unit = "mxu1"} {
  tt.func public @qlinear_kernel(%X: !tt.ptr<f8E4M3FN>, %W: !tt.ptr<f8E4M3FN>, %Scale: !tt.ptr<bf16>, %Bias: !tt.ptr<bf16>, %Out: !tt.ptr<bf16>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %rows = arith.constant dense<32> : tensor<32x1xi32>
    %cols = arith.constant dense<32> : tensor<1x32xi32>
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r0 = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %r1 = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %xr = arith.muli %r0, %rows : tensor<32x1xi32>
    %xp = tt.splat %X : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %xq = tt.addptr %xp, %xr : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %xb = tt.broadcast %xq : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %cb = tt.broadcast %r1 : tensor<1x32xi32> -> tensor<32x32xi32>
    %xa = tt.addptr %xb, %cb : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %x = tt.load %xa : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %wc = arith.muli %r1, %cols : tensor<1x32xi32>
    %wp = tt.splat %W : !tt.ptr<f8E4M3FN> -> tensor<1x32x!tt.ptr<f8E4M3FN>>
    %wq = tt.addptr %wp, %wc : tensor<1x32x!tt.ptr<f8E4M3FN>>, tensor<1x32xi32>
    %wb = tt.broadcast %wq : tensor<1x32x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %rb = tt.broadcast %r0 : tensor<32x1xi32> -> tensor<32x32xi32>
    %wa = tt.addptr %wb, %rb : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %w = tt.load %wa : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %d = tt.dot %x, %w, %acc : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %sp = tt.splat %Scale : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %sq = tt.addptr %sp, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %sv = tt.load %sq : tensor<32x!tt.ptr<bf16>>
    %sr = tt.expand_dims %sv {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
    %sb = tt.broadcast %sr : tensor<1x32xbf16> -> tensor<32x32xbf16>
    %scaled = arith.mulf %y, %sb : tensor<32x32xbf16>
    %bp = tt.splat %Bias : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %bq = tt.addptr %bp, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %bv = tt.load %bq : tensor<32x!tt.ptr<bf16>>
    %br = tt.expand_dims %bv {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
    %bb = tt.broadcast %br : tensor<1x32xbf16> -> tensor<32x32xbf16>
    %sum = arith.addf %scaled, %bb : tensor<32x32xbf16>
    %op = tt.splat %Out : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %oq = tt.addptr %op, %xr : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %ob = tt.broadcast %oq : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %oa = tt.addptr %ob, %cb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %oa, %sum : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
