// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir | FileCheck %s

// Pass 1 picks each op's numerics rule with the generated selectRule()
// (include/triton-atlas/Target/Numerics/Numerics.td) and records it on the module: one {id, site, count, loc} record
// per rule and site, sorted. The same op records a different rule when an option changes.

// exp_clamp unset (true by default): the clamped rule. Two exps at one site make one record with count 2 and the first
// op's loc.
// CHECK-LABEL: module attributes
// CHECK-SAME: ttatlas.numerics_rules = [{count = 2 : i64, id = "triton-atlas/math.exp:bf16.result@exp_clamp=true", loc = "{{.*}}numerics-rules.mlir:13:10", site = "math.exp:bf16"}]
module {
  tt.func @exp_default(%a: tensor<32x32xbf16>) {
    %r = math.exp %a : tensor<32x32xbf16>
    %s = math.exp %r : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// exp_clamp=false: the raw table rule, a different id for the same site.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/math.exp:bf16.result@exp_clamp=false", loc = "{{.*}}", site = "math.exp:bf16"
module attributes {ttatlas.exp_clamp = false} {
  tt.func @exp_raw(%a: tensor<32x32xbf16>) {
    %r = math.exp %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// arith.mulf is the VPU mul. add_rounding = truncate picks the VPU add.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result@add_rounding=truncate"
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @mul_add(%a: tensor<32x32xbf16>) {
    %r = arith.mulf %a, %a : tensor<32x32xbf16>
    %s = arith.addf %a, %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A multiply alone needs no option.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
module {
  tt.func @mul(%a: tensor<32x32xbf16>) {
    %r = arith.mulf %a, %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// f32 ops on widened BF16 values: pass 1 records the BF16 rules of the ops, both widening casts, the narrowing casts,
// the f32 constant and the f32 policy that retypes each f32 result. The operands may be a widening arith.extf, a
// tt.fp_to_fp, or a constant; the narrowing cast may be an arith.truncf or a tt.fp_to_fp.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/arith.divf:bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.extf:bf16->f32.result"
// CHECK-SAME: id = "triton-atlas/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16", {{.*}}site = "arith.divf:f32"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16", {{.*}}site = "arith.mulf:f32"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:bf16->f32.result"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:f32->bf16.result"
module {
  tt.func @f32_ops(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %two = arith.constant dense<2.000000e+00> : tensor<32x32xf32>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = tt.fp_to_fp %b : tensor<32x32xbf16> -> tensor<32x32xf32>
    %p = arith.mulf %af, %bf : tensor<32x32xf32>
    %pb = arith.truncf %p : tensor<32x32xf32> to tensor<32x32xbf16>
    %q = arith.divf %af, %two : tensor<32x32xf32>
    %qb = tt.fp_to_fp %q, rounding = rtne : tensor<32x32xf32> -> tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A row sum records the tt.reduce site only, not the arith.addf inside its combiner.
// CHECK-LABEL: module attributes
// CHECK-SAME: ttatlas.numerics_rules = [{count = 1 : i64, id = "triton-atlas/tt.reduce:addf:bf16.result@add_rounding=rne", loc = "{{.*}}", site = "tt.reduce:addf:bf16"}]
module {
  tt.func @row_sum(%a: tensor<32x32xbf16>) {
    %r = "tt.reduce"(%a) <{axis = 1 : i32}> ({
    ^bb0(%x: bf16, %y: bf16):
      %s = arith.addf %x, %y : bf16
      tt.reduce.return %s : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    tt.return
  }
}

// -----

// A K loop with both narrowing casts: pass 1 records the loop, the zero accumulator (an f32 constant), the casts of
// the loop's sum and the dot's seed. The tt.dot's own rule is recorded by pass 7 (pipeline/stage-a.mlir shows it).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/scf.for.result"
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.seed"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:f32->bf16.result"
module {
  tt.func @k_loop(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c4 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    %r = arith.truncf %acc : tensor<32x32xf32> to tensor<32x32xbf16>
    %q = tt.fp_to_fp %acc, rounding = rtne : tensor<32x32xf32> -> tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The same loop with one cast; pass 5 rounds the constant.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/scf.for.result"
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.seed"
module {
  tt.func @k_loop_one_cast(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c4 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    %r = arith.truncf %acc : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Element-wise ops: one VPU instruction each, one hw rule each, sorted by id. A ReLU is maximumf(x, 0), a square is
// x * x.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result@add_rounding=truncate"
// CHECK-SAME: id = "hw/arith.maximumf:bf16.result"
// CHECK-SAME: id = "hw/arith.maxnumf:bf16.result"
// CHECK-SAME: id = "hw/arith.minimumf:bf16.result"
// CHECK-SAME: id = "hw/arith.minnumf:bf16.result"
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
// CHECK-SAME: id = "hw/arith.subf:bf16.result@add_rounding=truncate"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @elementwise(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %relu = arith.maximumf %a, %zero : tensor<32x32xbf16>
    %n1 = arith.maxnumf %a, %b : tensor<32x32xbf16>
    %n2 = arith.minimumf %a, %b : tensor<32x32xbf16>
    %n3 = arith.minnumf %a, %b : tensor<32x32xbf16>
    %square = arith.mulf %a, %a : tensor<32x32xbf16>
    %sum = arith.addf %a, %b : tensor<32x32xbf16>
    %diff = arith.subf %a, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The table functions: one VPU table lookup each, except divide (reciprocal then multiply) and rsqrt (square root
// then reciprocal), which are the repo's own rules. exp2 is never clamped.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/math.exp2:bf16.result"
// CHECK-SAME: id = "hw/math.sqrt:bf16.result"
// CHECK-SAME: id = "hw/math.tanh:bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.divf:bf16.result"
// CHECK-SAME: id = "triton-atlas/math.rsqrt:bf16.result"
module {
  tt.func @tables(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %e = math.exp2 %a : tensor<32x32xbf16>
    %s = math.sqrt %a : tensor<32x32xbf16>
    %t = math.tanh %a : tensor<32x32xbf16>
    %d = arith.divf %a, %b : tensor<32x32xbf16>
    %r = math.rsqrt %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The same with exp, clamped by default.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/math.sqrt:bf16.result"
// CHECK-SAME: id = "hw/math.tanh:bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.divf:bf16.result"
// CHECK-SAME: id = "triton-atlas/math.exp:bf16.result@exp_clamp=true"
// CHECK-SAME: id = "triton-atlas/math.rsqrt:bf16.result"
module {
  tt.func @tables_exp(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %e = math.exp %a : tensor<32x32xbf16>
    %s = math.sqrt %a : tensor<32x32xbf16>
    %t = math.tanh %a : tensor<32x32xbf16>
    %d = arith.divf %a, %b : tensor<32x32xbf16>
    %r = math.rsqrt %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The max and min family without add or mul. A max with a +0 constant (the ReLU) is inside the domain.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.maximumf:bf16.result"
// CHECK-SAME: id = "hw/arith.maxnumf:bf16.result"
// CHECK-SAME: id = "hw/arith.minimumf:bf16.result"
// CHECK-SAME: id = "hw/arith.minnumf:bf16.result"
module {
  tt.func @minmax(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %relu = arith.maximumf %a, %zero : tensor<32x32xbf16>
    %n1 = arith.maxnumf %a, %b : tensor<32x32xbf16>
    %n2 = arith.minimumf %a, %b : tensor<32x32xbf16>
    %n3 = arith.minnumf %a, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Negation and clamp. Pass 2 rewrites both afterwards; pass 1 records their own rules.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.negf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.clampf:bf16.result"
module {
  tt.func @neg_clamp(%a: tensor<32x32xbf16>, %lo: tensor<32x32xbf16>, %hi: tensor<32x32xbf16>) {
    %n = arith.negf %a : tensor<32x32xbf16>
    %c = tt.clampf %a, %lo, %hi, propagateNan = none : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Negation alone.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.negf:bf16.result"
module {
  tt.func @neg(%a: tensor<32x32xbf16>) {
    %n = arith.negf %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The five row reductions, one rule per combiner.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.reduce:addf:bf16.result@add_rounding=rne"
// CHECK-SAME: id = "triton-atlas/tt.reduce:maximumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.reduce:maxnumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.reduce:minimumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.reduce:minnumf:bf16.result"
module {
  tt.func @reduce(%a: tensor<32x32xbf16>) {
    %s = "tt.reduce"(%a) <{axis = 1 : i32}> ({
    ^bb0(%x: bf16, %y: bf16):
      %r = arith.addf %x, %y : bf16
      tt.reduce.return %r : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    %m1 = "tt.reduce"(%a) <{axis = 1 : i32}> ({
    ^bb0(%x: bf16, %y: bf16):
      %r = arith.maximumf %x, %y : bf16
      tt.reduce.return %r : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    %m2 = "tt.reduce"(%a) <{axis = 1 : i32}> ({
    ^bb0(%x: bf16, %y: bf16):
      %r = arith.maxnumf %x, %y : bf16
      tt.reduce.return %r : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    %m3 = "tt.reduce"(%a) <{axis = 1 : i32}> ({
    ^bb0(%x: bf16, %y: bf16):
      %r = arith.minimumf %x, %y : bf16
      tt.reduce.return %r : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    %m4 = "tt.reduce"(%a) <{axis = 1 : i32}> ({
    ^bb0(%x: bf16, %y: bf16):
      %r = arith.minnumf %x, %y : bf16
      tt.reduce.return %r : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    tt.return
  }
}

// -----

// A NaN or infinite constant records the hardware's NaN rule. A NaN, or an infinity a user other than a max or min
// reads, is outside the other rules' domains, so the record carries domain = true.
// CHECK-LABEL: module attributes
// CHECK-SAME: domain = true, id = "hw/float.nan", loc = "{{.*}}", site = "arith.constant:bf16"
module {
  tt.func @nan_and_inf(%a: tensor<32x32xbf16>) {
    %nan = arith.constant 0x7FC0 : bf16
    %inf = arith.constant 0xFF80 : bf16
    tt.return
  }
}

// -----

// An infinity is inside the domain when every user is a max or min, here through a tt.splat (a -inf start or pad).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.maximumf:bf16.result"
// CHECK-SAME: {count = 1 : i64, id = "hw/float.nan", loc = "{{.*}}", site = "arith.constant:bf16"
module {
  tt.func @inf_start(%a: tensor<32x32xbf16>) {
    %inf = arith.constant 0xFF80 : bf16
    %tile = tt.splat %inf : bf16 -> tensor<32x32xbf16>
    %r = arith.maximumf %a, %tile : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A masked load's -inf pad is inside the domain when the loaded value meets only a max or min (a masked tl.max).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.maximumf:bf16.result"
// CHECK-SAME: {count = 1 : i64, id = "hw/float.nan", loc = "{{.*}}", site = "arith.constant:bf16"
module {
  tt.func @inf_pad(%p: !tt.ptr<bf16>, %b: tensor<32xbf16>) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c20 = arith.constant dense<20> : tensor<32xi32>
    %mask = arith.cmpi slt, %r, %c20 : tensor<32xi32>
    %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %pa = tt.addptr %ps, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %other = arith.constant dense<0xFF80> : tensor<32xbf16>
    %x = tt.load %pa, %mask, %other : tensor<32x!tt.ptr<bf16>>
    %m = arith.maximumf %x, %b : tensor<32xbf16>
    tt.return
  }
}

// -----

// The memory and cast rules: a masked load, an f32 store, the widening and narrowing casts and an f32 constant, and an
// f32 add retyped to BF16 (the f32 policy).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/arith.extf:bf16->f32.result"
// CHECK-SAME: id = "triton-atlas/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:bf16->f32.result"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.load:masked.result"
// CHECK-SAME: id = "triton-atlas/tt.store:f32.result"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @memory_and_casts(%p: !tt.ptr<bf16>, %q: !tt.ptr<f32>) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c20 = arith.constant dense<20> : tensor<32xi32>
    %mask = arith.cmpi slt, %r, %c20 : tensor<32xi32>
    %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %pa = tt.addptr %ps, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %other = arith.constant dense<0.000000e+00> : tensor<32xbf16>
    %x = tt.load %pa, %mask, %other : tensor<32x!tt.ptr<bf16>>
    %wide = arith.extf %x : tensor<32xbf16> to tensor<32xf32>
    %wide2 = tt.fp_to_fp %x : tensor<32xbf16> -> tensor<32xf32>
    %one = arith.constant dense<1.000000e+00> : tensor<32xf32>
    %sum = arith.addf %wide, %one : tensor<32xf32>
    %narrow = arith.truncf %sum : tensor<32xf32> to tensor<32xbf16>
    %narrow2 = tt.fp_to_fp %sum, rounding = rtne : tensor<32xf32> -> tensor<32xbf16>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %qa = tt.addptr %qs, %r : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    tt.store %qa, %sum : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// The rules that refine a tt.dot: seed on every dot (a bias in the accumulator, as Triton's combine leaves it, is
// pushed), fusion on a dot that adds into another dot's result, and bias on a chain from zero that ends in a separate
// bias add. The bias rule follows fold_bias_into_dot and bias_on_mxu: here fold_bias_into_dot is the default (false) and
// bias_on_mxu has no effect (add_rounding = truncate), with the add kept, which records its own rule.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result@add_rounding=truncate"
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.bias@bias_on_mxu=false,fold_bias_into_dot=false"
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.fusion"
// CHECK-SAME: count = 3 : i64, id = "triton-atlas/tt.dot:f8.seed"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @sum_and_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %d0 = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d2 = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.addf %d2, %bias : tensor<32x32xf32>
    tt.return
  }
}

// -----

// fold_bias_into_dot = true picks the other bias rule; a bias already in the accumulator records no bias rule.
// CHECK-LABEL: module attributes
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true"
module attributes {ttatlas.fold_bias_into_dot = true} {
  tt.func @folded_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %d = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d2 = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.addf %d2, %bias : tensor<32x32xf32>
    tt.return
  }
}

// -----

// The bias rule looks at a chain's last dot: here the add follows the second dot of a two-dot chain. Pass 2 folds the
// add, so it records no rule of its own (no rne add, no f32 rule).
// CHECK-LABEL: module attributes
// CHECK-NOT: arith.addf
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true"
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.fusion"
module attributes {ttatlas.fold_bias_into_dot = true} {
  tt.func @folded_chain_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d0 = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.addf %d1, %bias : tensor<32x32xf32>
    tt.return
  }
}

// -----

// Fusion is where pass 2 chains the dots (the previous dot's only user, in its block). When the first dot's result
// has another user, the second dot starts a new chain from it (a push): only the seed is recorded.
// CHECK-LABEL: module attributes
// CHECK-NOT: tt.dot:f8.bias
// CHECK-NOT: tt.dot:f8.fusion
// CHECK-SAME: count = 2 : i64, id = "triton-atlas/tt.dot:f8.seed"
module attributes {ttatlas.add_rounding = "truncate"} {
  tt.func @shared_partial(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d0 = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %t = arith.truncf %d0 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A nested K loop that starts from +0 through the loop around it is no bias: only the seed is recorded.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.seed"
// CHECK-NOT: tt.dot:f8.bias
module {
  tt.func @nested(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %outer = scf.for %i = %c0 to %c4 step %c1 iter_args(%o = %zero) -> (tensor<32x32xf32>) : i32 {
      %inner = scf.for %k = %c0 to %c4 step %c1 iter_args(%s = %o) -> (tensor<32x32xf32>) : i32 {
        %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
        scf.yield %d : tensor<32x32xf32>
      }
      scf.yield %inner : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// An in-kernel activation quantize: a BF16 value times a constant power of two (the static scale, an ordinary VPU
// multiply), cast to E4M3 with rtne, used only as a tt.dot operand.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:bf16->f8.result", {{.*}}site = "tt.fp_to_fp:bf16->f8"
module {
  tt.func @quantize_activation(%a: tensor<32x32xbf16>, %w: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %scale = arith.constant dense<1.250000e-01> : tensor<32x32xbf16>
    %scaled = arith.mulf %a, %scale : tensor<32x32xbf16>
    %q = tt.fp_to_fp %scaled, rounding = rtne : tensor<32x32xbf16> -> tensor<32x32xf8E4M3FN>
    %d = tt.dot %q, %w, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// bias_on_mxu (on by default; it needs matmul_unit = mxu1 and add_rounding = rne): a scale and a bias that are loaded
// column vectors, after a chain from zero, make the route. The route's bias rule replaces the add's rne rule, so the
// module records no arith.addf rule.
// CHECK-LABEL: module attributes
// CHECK-NOT: arith.addf
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false"
module attributes {ttatlas.matmul_unit = "mxu1"} {
  tt.func @route(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %scale: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %sp = tt.splat %scale : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %sv = tt.load %sp : tensor<32x!tt.ptr<bf16>>
    %sr = tt.expand_dims %sv {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
    %sb = tt.broadcast %sr : tensor<1x32xbf16> -> tensor<32x32xbf16>
    %scaled = arith.mulf %y, %sb : tensor<32x32xbf16>
    %bp = tt.splat %bias : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %bv = tt.load %bp : tensor<32x!tt.ptr<bf16>>
    %br = tt.expand_dims %bv {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
    %bb = tt.broadcast %br : tensor<1x32xbf16> -> tensor<32x32xbf16>
    %sum = arith.addf %scaled, %bb : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A bias that is a whole tile, not a loaded column vector, keeps the exact add: the bias rule is the one without the
// route, and the add records its own rne rule.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.addf:bf16.result@add_rounding=rne"
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.bias@bias_on_mxu=false,fold_bias_into_dot=false"
module attributes {ttatlas.matmul_unit = "mxu1"} {
  tt.func @tile_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %sum = arith.addf %y, %bias : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// bias_on_mxu = false keeps the exact add: it records its rne rule and the dot no bias rule (the add does not fold).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.addf:bf16.result@add_rounding=rne"
// CHECK-NOT: f8.bias
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.seed"
module attributes {ttatlas.matmul_unit = "mxu1", ttatlas.bias_on_mxu = false} {
  tt.func @route_off(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %y = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %bp = tt.splat %bias : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %bv = tt.load %bp : tensor<32x!tt.ptr<bf16>>
    %br = tt.expand_dims %bv {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
    %bb = tt.broadcast %br : tensor<1x32xbf16> -> tensor<32x32xbf16>
    %sum = arith.addf %y, %bb : tensor<32x32xbf16>
    tt.return
  }
}
