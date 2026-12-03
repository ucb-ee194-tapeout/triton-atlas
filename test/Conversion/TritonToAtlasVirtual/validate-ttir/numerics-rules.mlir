// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir | FileCheck %s

// Pass 1 picks each op's numerics rule with the generated selectRule()
// (include/triton-atlas/Target/Numerics/Numerics.td) and records it on the module: one {id, site, count, loc} record
// per rule and site, sorted. The same op records a different rule when an option or the profile changes.

// exp_clamp unset (true under isa): the clamped rule. Two exps at one site make one record with count 2 and the first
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

// The profile picks the authority: arith.mulf is the VPU mul under isa and torch's rounded mul under reference (the VPU
// rounds to nearest even too). A BF16 add is the hw add under isa; reference refuses it (reject-f32-source.mlir).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result"
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
module {
  tt.func @mul_add_isa(%a: tensor<32x32xbf16>) {
    %r = arith.mulf %a, %a : tensor<32x32xbf16>
    %s = arith.addf %a, %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.mulf:bf16.result"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @mul_reference(%a: tensor<32x32xbf16>) {
    %r = arith.mulf %a, %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Under reference an f32 op on two BF16 values, rounded to BF16 right away, is the BF16 op rounded once: pass 1 records
// the f32 rule, both widening casts, the narrowing casts, the f32 constant, and the BF16 op's own rule (the mul's
// torch rule, the divide's declared approximation). The operands may be a widening arith.extf, a tt.fp_to_fp, or a
// constant BF16 holds exactly; the narrowing cast may be an arith.truncf or a tt.fp_to_fp.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "atlas-mlir/arith.divf:bf16.result"
// CHECK-SAME: id = "torch/arith.extf:bf16->f32.result"
// CHECK-SAME: id = "torch/arith.mulf:bf16.result"
// CHECK-SAME: id = "torch/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "torch/tt.fp_to_fp:bf16->f32.result"
// CHECK-SAME: id = "torch/tt.fp_to_fp:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse"
// CHECK-SAME: id = "triton-atlas/f32.arith.rounded_once"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @rounded_once(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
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
// CHECK-SAME: ttatlas.numerics_rules = [{count = 1 : i64, id = "triton-atlas/tt.reduce:addf:bf16.result", loc = "{{.*}}", site = "tt.reduce:addf:bf16"}]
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

// A K loop under reference: pass 1 records the loop, the zero accumulator (an f32 constant BF16 holds exactly) and the
// cast of the loop's sum, one rule each. The tt.dot's own rule (export/tt.dot:f8.result) is recorded by pass 7
// (pipeline/stage-a.mlir shows it).
// CHECK-LABEL: module attributes
// Every reference dot also records the export's accumulate, encoding and unit rules.
// CHECK-SAME: count = 1 : i64, id = "export/tt.dot:f8.accumulate"
// CHECK-SAME: count = 1 : i64, id = "export/tt.dot:f8.encoding"
// CHECK-SAME: count = 1 : i64, id = "export/tt.dot:f8.unit"
// CHECK-SAME: id = "torch/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "torch/tt.fp_to_fp:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse"
// CHECK-SAME: id = "triton-atlas/scf.for.result"
module attributes {ttatlas.numerics_profile = "reference"} {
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

// Under isa the same loop records the loop and the isa casts; the constant's isa rule rounds in pass 5.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/scf.for.result"
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.seed"
module {
  tt.func @k_loop_isa(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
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

// Element-wise ops under isa: one VPU instruction each, one hw rule each, sorted by id. A ReLU is maximumf(x, 0), a
// square is x * x.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result"
// CHECK-SAME: id = "hw/arith.maximumf:bf16.result"
// CHECK-SAME: id = "hw/arith.maxnumf:bf16.result"
// CHECK-SAME: id = "hw/arith.minimumf:bf16.result"
// CHECK-SAME: id = "hw/arith.minnumf:bf16.result"
// CHECK-SAME: id = "hw/arith.mulf:bf16.result"
// CHECK-SAME: id = "hw/arith.subf:bf16.result"
module {
  tt.func @elementwise_isa(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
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

// The table functions under isa: one VPU table lookup each, except divide (reciprocal then multiply) and rsqrt (square
// root then reciprocal), which are the repo's own rules. exp2 is never clamped.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/math.exp2:bf16.result"
// CHECK-SAME: id = "hw/math.sqrt:bf16.result"
// CHECK-SAME: id = "hw/math.tanh:bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.divf:bf16.result"
// CHECK-SAME: id = "triton-atlas/math.rsqrt:bf16.result"
module {
  tt.func @tables_isa(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %e = math.exp2 %a : tensor<32x32xbf16>
    %s = math.sqrt %a : tensor<32x32xbf16>
    %t = math.tanh %a : tensor<32x32xbf16>
    %d = arith.divf %a, %b : tensor<32x32xbf16>
    %r = math.rsqrt %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The same under reference: atlas-mlir's declared approximations. exp2 is refused under reference (reject-math.mlir).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "atlas-mlir/arith.divf:bf16.result"
// CHECK-SAME: id = "atlas-mlir/math.exp:bf16.result"
// CHECK-SAME: id = "atlas-mlir/math.rsqrt:bf16.result"
// CHECK-SAME: id = "atlas-mlir/math.sqrt:bf16.result"
// CHECK-SAME: id = "atlas-mlir/math.tanh:bf16.result"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @tables_reference(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %e = math.exp %a : tensor<32x32xbf16>
    %s = math.sqrt %a : tensor<32x32xbf16>
    %t = math.tanh %a : tensor<32x32xbf16>
    %d = arith.divf %a, %b : tensor<32x32xbf16>
    %r = math.rsqrt %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Under reference the max and min are torch's rules. A max with a +0 constant (the ReLU) is inside their domain.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.maximumf:bf16.result"
// CHECK-SAME: id = "torch/arith.maxnumf:bf16.result"
// CHECK-SAME: id = "torch/arith.minimumf:bf16.result"
// CHECK-SAME: id = "torch/arith.minnumf:bf16.result"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @minmax_reference(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %relu = arith.maximumf %a, %zero : tensor<32x32xbf16>
    %n1 = arith.maxnumf %a, %b : tensor<32x32xbf16>
    %n2 = arith.minimumf %a, %b : tensor<32x32xbf16>
    %n3 = arith.minnumf %a, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Negation and clamp under isa. Pass 2 rewrites both afterwards; pass 1 records their own rules.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.negf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.clampf:bf16.result"
module {
  tt.func @neg_clamp_isa(%a: tensor<32x32xbf16>, %lo: tensor<32x32xbf16>, %hi: tensor<32x32xbf16>) {
    %n = arith.negf %a : tensor<32x32xbf16>
    %c = tt.clampf %a, %lo, %hi, propagateNan = none : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Negation under reference.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.negf:bf16.result"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @neg_reference(%a: tensor<32x32xbf16>) {
    %n = arith.negf %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The five row reductions under isa, one rule per combiner.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.reduce:addf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.reduce:maximumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.reduce:maxnumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.reduce:minimumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.reduce:minnumf:bf16.result"
module {
  tt.func @reduce_isa(%a: tensor<32x32xbf16>) {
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

// The same reductions under reference: atlas-mlir's rules for the sum and the max, torch's own for the min.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "atlas-mlir/tt.reduce:addf:bf16.result"
// CHECK-SAME: id = "atlas-mlir/tt.reduce:maximumf:bf16.result"
// CHECK-SAME: id = "atlas-mlir/tt.reduce:maxnumf:bf16.result"
// CHECK-SAME: id = "torch/tt.reduce:minimumf:bf16.result"
// CHECK-SAME: id = "torch/tt.reduce:minnumf:bf16.result"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @reduce_reference(%a: tensor<32x32xbf16>) {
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

// A NaN or infinite constant records the profile's NaN rule: hardware behaviour under isa, the entries' domains under
// reference (which refuses a NaN, see reject-dtype.mlir, and keeps an infinity such as a max's -inf start).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/float.nan", loc = "{{.*}}", site = "arith.constant:bf16"
module {
  tt.func @nan_isa(%a: tensor<32x32xbf16>) {
    %nan = arith.constant 0x7FC0 : bf16
    %inf = arith.constant 0xFF80 : bf16
    tt.return
  }
}

// -----

// An infinity is kept when every user is a max or min, here through a tt.splat (a -inf start or pad).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.maximumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/float.nan", loc = "{{.*}}", site = "arith.constant:bf16"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @inf_reference(%a: tensor<32x32xbf16>) {
    %inf = arith.constant 0xFF80 : bf16
    %tile = tt.splat %inf : bf16 -> tensor<32x32xbf16>
    %r = arith.maximumf %a, %tile : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A masked load's -inf pad is kept when the loaded value meets only a max or min (a masked tl.max).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.maximumf:bf16.result"
// CHECK-SAME: id = "triton-atlas/float.nan", loc = "{{.*}}", site = "arith.constant:bf16"
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @inf_pad_reference(%p: !tt.ptr<bf16>, %b: tensor<32xbf16>) {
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

// The memory and cast rules both profiles share, or isa has: a masked load, an f32 store, the widening and narrowing
// casts and an f32 constant, and an f32 add retyped to BF16 (the f32 policy).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/arith.extf:bf16->f32.result"
// CHECK-SAME: id = "triton-atlas/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/f32.result@f32_arithmetic=bf16"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:bf16->f32.result"
// CHECK-SAME: id = "triton-atlas/tt.fp_to_fp:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/tt.load:masked.result"
// CHECK-SAME: id = "triton-atlas/tt.store:f32.result"
module {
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

// The rules that refine a tt.dot (isa): seed on every dot, bias on a dot whose accumulator is a value other than zero,
// fusion on a dot that adds into another dot's result. The bias rule follows fold_bias_into_dot: here the default
// (false), with the bias added after the chain, and implemented.
// CHECK-LABEL: module attributes
// The bias is added after the chain, so the isa add's rule is recorded with it.
// CHECK-SAME: id = "hw/arith.addf:bf16.result"
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=false"
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.fusion"
// CHECK-SAME: count = 2 : i64, id = "triton-atlas/tt.dot:f8.seed"
module {
  tt.func @isa_sum_and_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %d0 = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// fold_bias_into_dot = true picks the planned bias rule: isa still compiles (the rule is recorded as planned for the
// manifest to report), where reference refuses a planned rule (reject-f32-source.mlir shows the BF16 add).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true"
module attributes {ttatlas.fold_bias_into_dot = true} {
  tt.func @folded_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %d = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// Fusion is where pass 2 chains the dots (the previous dot's only user, in its block). When the first dot's result
// has another user, pass 2 emits a separate add, so the second dot records the bias rule instead.
// CHECK-LABEL: module attributes
// CHECK-SAME: count = 1 : i64, id = "hw/arith.addf:bf16.result"
// CHECK-SAME: count = 1 : i64, id = "triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=false"
// CHECK-NOT: tt.dot:f8.fusion
module {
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
