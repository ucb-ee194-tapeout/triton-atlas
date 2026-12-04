// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir | FileCheck %s
// RUN: triton-atlas-opt %S/../../../inputs/mlp.ttir.mlir --ttatlas-pipeline | FileCheck %s --check-prefix=SEED
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/mlp.ttir.mlir \
// RUN:   | triton-atlas-opt --ttatlas-pipeline | FileCheck %s --check-prefix=FLAGS
// RUN: triton-atlas-opt %S/../pipeline/stage-a.mlir --split-input-file --ttatlas-pipeline | FileCheck %s --check-prefix=APPROX

// An op whose rule differs from another definition, or whose site holds a constant outside the rule's domain, compiles
// and is reported: pass 1 records the rule, with domain = true when a constant is outside the domain, and the manifest
// lists the rule's flags. Only a refused rule stops a kernel (the reject-*.mlir files).

// Triton's combine folded the MLP's bias into the dot's accumulator. The chain starts from it: pass 7 pushes the
// bias into the MXU (VMATPUSH.ABF16) before the K32 instruction, and the seed rule reports the difference from torch,
// which adds the bias after an f32 matmul.
// SEED: func.func @mlp
// SEED-SAME: \22differs_atlas_mlir\22:true,\22differs_atlascc\22:true,\22differs_torch\22:true},\22id\22:\22triton-atlas/tt.dot:f8.seed\22
// SEED: atlas.virtual_mxu_load_weight
// SEED-NEXT: atlas.virtual_mxu_load_acc_bf16
// SEED-NEXT: atlas.virtual_mxu_accumulate
// SEED-NEXT: atlas.virtual_mxu_readout_bf16

// With add_rounding = truncate the manifest reports the dot's assumed domain and the option that differs from its
// default. The max and the MXU1 dot have no difference from atlascc to report.
// FLAGS: func.func @mlp
// FLAGS-SAME: \22options\22:{\22add_rounding\22:{\22explicit\22:false,\22value\22:\22truncate\22}
// FLAGS-SAME: \22options_changed\22:[{\22default\22:\22rne\22,\22name\22:\22add_rounding\22,\22value\22:\22truncate\22}]
// FLAGS-SAME: \22differs_atlascc\22:false,\22differs_torch\22:true},\22id\22:\22hw/arith.maxnumf:bf16.result\22
// FLAGS-SAME: \22assumes_domain\22:true,\22differs_atlas_mlir\22:{{[a-z]+}},\22differs_atlascc\22:false,\22differs_torch\22:{{[a-z]+}}},\22id\22:\22hw/tt.dot:f8.result@matmul_unit=mxu1\22

// The approx flag marks the table sequences atlas-mlir declares as approximations. The exp2 table, which it does not
// declare, the clamp and the row sum are not marked.
// APPROX: func.func @softmax_kernel
// APPROX-SAME: \22approx\22:false,{{[^}]*}}},\22id\22:\22hw/math.exp2:bf16.result\22
// APPROX-SAME: \22approx\22:true,{{[^}]*}}},\22id\22:\22hw/math.sqrt:bf16.result\22
// APPROX-SAME: \22approx\22:true,{{[^}]*}}},\22id\22:\22hw/math.tanh:bf16.result\22
// APPROX-SAME: \22approx\22:true,{{[^}]*}}},\22id\22:\22triton-atlas/arith.divf:bf16.result\22
// APPROX-SAME: \22approx\22:true,{{[^}]*}}},\22id\22:\22triton-atlas/math.exp:bf16.result@exp_clamp=true\22
// APPROX-SAME: \22approx\22:true,{{[^}]*}}},\22id\22:\22triton-atlas/math.rsqrt:bf16.result\22
// APPROX-SAME: \22approx\22:false,{{[^}]*}}},\22id\22:\22triton-atlas/tt.clampf:bf16.result\22
// APPROX-SAME: \22approx\22:false,{{[^}]*}}},\22id\22:\22triton-atlas/tt.reduce:addf:bf16.result@add_rounding=truncate\22

// An f32 constant BF16 can't hold exactly (0.1) compiles: pass 5 rounds it, and the rule reports the difference.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
module {
  tt.func @inexact_constants(%p: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %one = arith.constant 1.000000e+00 : f32
    %tenth = arith.constant dense<1.000000e-01> : tensor<32x32xf32>
    tt.return
  }
}

// -----

// An f32 to BF16 cast of a value that is not a tl.dot result rounds it: outside the domain of the cast rule.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/arith.truncf:f32->bf16.result"
module {
  tt.func @truncf_of_input(%x: tensor<32x32xf32>) {
    %r = arith.truncf %x : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The same through tt.fp_to_fp.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/tt.fp_to_fp:f32->bf16.result"
module {
  tt.func @fp_to_fp_of_input(%x: tensor<32x32xf32>) {
    %r = tt.fp_to_fp %x, rounding = rtne : tensor<32x32xf32> -> tensor<32x32xbf16>
    tt.return
  }
}

// -----

// exp2 of a runtime value compiles to the VPU table, with nothing to report as outside its domain.
// CHECK-LABEL: module attributes
// CHECK-SAME: i64, id = "hw/math.exp2:bf16.result"
module {
  tt.func @exp2(%x: tensor<32x32xbf16>) {
    %r = math.exp2 %x : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A clamp is one VPU max then one min.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.clampf:bf16.result"
module {
  tt.func @clamp(%a: tensor<32x32xbf16>, %lo: tensor<32x32xbf16>, %hi: tensor<32x32xbf16>) {
    %c = tt.clampf %a, %lo, %hi, propagateNan = none : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An f32 add is retyped to BF16 and rounded by the VPU add (the f32 policy).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result@add_rounding=truncate"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @f32_add(%x: tensor<32x32xf32>) {
    %r = arith.addf %x, %x : tensor<32x32xf32>
    tt.return
  }
}

// -----

// a*b+c kept in f32: each op is rounded to BF16 on its own.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result@add_rounding=truncate"
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @mul_then_add(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %s = arith.addf %p, %af : tensor<32x32xf32>
    %r = arith.truncf %s : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An exact op between the f32 op and the narrowing cast.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.maximumf:bf16.result"
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16"
module {
  tt.func @mul_then_max(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %m = arith.maximumf %p, %zero : tensor<32x32xf32>
    %r = arith.truncf %m : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An f32 result with two users.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16"
module {
  tt.func @two_users(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %r = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    %s = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An inexact f32 constant read by an f32 op.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
module {
  tt.func @inexact_constant(%a: tensor<32x32xbf16>) {
    %c = arith.constant dense<1.000000e-01> : tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %p = arith.mulf %af, %c : tensor<32x32xf32>
    %r = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A NaN constant is outside the other rules' domains: the NaN record carries domain = true.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/float.nan"
module {
  tt.func @nan(%a: tensor<32x32xbf16>) {
    %nan = arith.constant dense<0x7FC0> : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A -0 constant operand of a max: the VPU orders -0 below +0, unlike torch.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/arith.maximumf:bf16.result"
module {
  tt.func @max_minus_zero(%a: tensor<32x32xbf16>) {
    %minus_zero = arith.constant dense<-0.000000e+00> : tensor<32x32xbf16>
    %r = arith.maximumf %a, %minus_zero : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A -0 reaching a min through tt.splat.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/arith.minnumf:bf16.result"
module {
  tt.func @min_minus_zero_splat(%a: tensor<32x32xbf16>) {
    %minus_zero = arith.constant -0.000000e+00 : bf16
    %tile = tt.splat %minus_zero : bf16 -> tensor<32x32xbf16>
    %r = arith.minnumf %a, %tile : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A -0 pad of a masked load that reaches a max.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/arith.maximumf:bf16.result"
// CHECK-SAME: i64, id = "triton-atlas/tt.load:masked.result"
module {
  tt.func @max_minus_zero_pad(%p: !tt.ptr<bf16>, %a: tensor<32xbf16>) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c20 = arith.constant dense<20> : tensor<32xi32>
    %mask = arith.cmpi slt, %r, %c20 : tensor<32xi32>
    %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %pa = tt.addptr %ps, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %other = arith.constant dense<-0.000000e+00> : tensor<32xbf16>
    %x = tt.load %pa, %mask, %other : tensor<32x!tt.ptr<bf16>>
    %m = arith.maximumf %a, %x : tensor<32xbf16>
    tt.return
  }
}

// -----

// A -0 that feeds a max reduction (a -0 seed or pad).
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/tt.reduce:maximumf:bf16.result"
module {
  tt.func @reduce_max_minus_zero() {
    %minus_zero = arith.constant dense<-0.000000e+00> : tensor<32x32xbf16>
    %m = "tt.reduce"(%minus_zero) <{axis = 1 : i32}> ({
    ^bb0(%u: bf16, %v: bf16):
      %w = arith.maximumf %u, %v : bf16
      tt.reduce.return %w : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    tt.return
  }
}

// -----

// The same for a min reduction.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/tt.reduce:minimumf:bf16.result"
module {
  tt.func @reduce_min_minus_zero() {
    %minus_zero = arith.constant dense<-0.000000e+00> : tensor<32x32xbf16>
    %m = "tt.reduce"(%minus_zero) <{axis = 1 : i32}> ({
    ^bb0(%u: bf16, %v: bf16):
      %w = arith.minimumf %u, %v : bf16
      tt.reduce.return %w : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    tt.return
  }
}

// -----

// An infinity that a user other than a max or min reads.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/float.nan"
// CHECK-SAME: id = "triton-atlas/math.exp:bf16.result@exp_clamp=true"
module {
  tt.func @inf_into_exp() {
    %inf = arith.constant dense<0xFF80> : tensor<32x32xbf16>
    %e = math.exp %inf : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An infinity added to data: the exact add gives the IEEE result there, so the add's own record is inside its domain;
// hw/float.nan still reports the constant, whose user is not a max or min.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/float.nan"
// CHECK-SAME: {count = 1 : i64, id = "torch/arith.addf:bf16.result@add_rounding=rne"
module {
  tt.func @inf_plus_data(%a: tensor<32x32xbf16>) {
    %inf = arith.constant dense<0xFF80> : tensor<32x32xbf16>
    %s = arith.addf %a, %inf : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The same through a masked load: the pad reaches exp (a masked softmax).
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/float.nan"
// CHECK-SAME: id = "triton-atlas/math.exp:bf16.result@exp_clamp=true"
// CHECK-SAME: i64, id = "triton-atlas/tt.load:masked.result"
module {
  tt.func @inf_pad_into_exp(%p: !tt.ptr<bf16>) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c20 = arith.constant dense<20> : tensor<32xi32>
    %mask = arith.cmpi slt, %r, %c20 : tensor<32xi32>
    %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %pa = tt.addptr %ps, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %other = arith.constant dense<0xFF80> : tensor<32xbf16>
    %x = tt.load %pa, %mask, %other : tensor<32x!tt.ptr<bf16>>
    %e = math.exp %x : tensor<32xbf16>
    tt.return
  }
}

// -----

// A denominator constant of 0.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/arith.divf:bf16.result"
module {
  tt.func @divide_by_zero(%a: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %r = arith.divf %a, %zero : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A negative square root.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/math.sqrt:bf16.result"
module {
  tt.func @sqrt_negative() {
    %minus = arith.constant dense<-4.000000e+00> : tensor<32x32xbf16>
    %r = math.sqrt %minus : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An exp input beyond 80.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/math.exp:bf16.result@exp_clamp=true"
module {
  tt.func @exp_too_large() {
    %big = arith.constant dense<1.000000e+02> : tensor<32x32xbf16>
    %r = math.exp %big : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// exp2 is exact only on integers in [-133, 88].
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/math.exp2:bf16.result"
module {
  tt.func @exp2_fraction() {
    %half = arith.constant dense<5.000000e-01> : tensor<32x32xbf16>
    %r = math.exp2 %half : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A numerator outside the range of the divide: 2^100.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/arith.divf:bf16.result"
module {
  tt.func @divide_big_numerator(%b: tensor<32x32xbf16>) {
    %big = arith.constant dense<1.267650e+30> : tensor<32x32xbf16>
    %r = arith.divf %big, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A zero denominator that reaches the divide through tt.splat.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/arith.divf:bf16.result"
module {
  tt.func @divide_by_splat_zero(%a: tensor<32x32xbf16>) {
    %zero = arith.constant 0.000000e+00 : bf16
    %tile = tt.splat %zero : bf16 -> tensor<32x32xbf16>
    %r = arith.divf %a, %tile : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A negative reciprocal square root.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/math.rsqrt:bf16.result"
module {
  tt.func @rsqrt_negative() {
    %minus = arith.constant dense<-1.000000e+00> : tensor<32x32xbf16>
    %r = math.rsqrt %minus : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A reciprocal square root of 0.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/math.rsqrt:bf16.result"
module {
  tt.func @rsqrt_zero() {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %r = math.rsqrt %zero : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An f32 op that the f32 policy retypes to BF16 has the domain of its BF16 rule. The f32 record carries none.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/math.exp2:bf16.result"
// CHECK-SAME: i64, id = "triton-atlas/f32.result@f32_arithmetic=bf16"
module {
  tt.func @exp2_f32_fraction() {
    %half = arith.constant dense<5.000000e-01> : tensor<32x32xf32>
    %r = math.exp2 %half : tensor<32x32xf32>
    tt.return
  }
}

// -----

// The same for the f32 divide: a denominator of 0 through a widening cast.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "triton-atlas/arith.divf:bf16.result"
// CHECK-SAME: i64, id = "triton-atlas/f32.result@f32_arithmetic=bf16"
module {
  tt.func @divide_by_zero_f32(%a: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %q = arith.divf %af, %zero : tensor<32x32xf32>
    %r = arith.truncf %q : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A sum of two matmuls (Triton's combine merges x1 @ w1 + x2 @ w2 into one accumulator): one chain.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.fusion"
module {
  tt.func @merged_sum(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d0 = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// A K loop Triton unrolled by 2: two dots in one iteration.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.fusion"
module {
  tt.func @unrolled_loop(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      %d0 = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d1 : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// Two K loops in a row: the second starts from the first one's sum.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.fusion"
module {
  tt.func @two_loops(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %first = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    %second = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %first) -> (tensor<32x32xf32>) : i32 {
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// A K loop whose partial sum another op also reads, in an f32 add.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result@add_rounding=truncate"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @partial_sum_read(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %p: !tt.ptr<f32>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      %e = arith.addf %s, %d : tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    tt.return
  }
}
