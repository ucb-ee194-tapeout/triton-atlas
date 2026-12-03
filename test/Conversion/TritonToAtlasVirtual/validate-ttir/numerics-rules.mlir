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

// The profile picks the authority: arith.addf is the VPU add under isa and torch's rounded add under torch.
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "hw/arith.addf:bf16.result"
module {
  tt.func @add_isa(%a: tensor<32x32xbf16>) {
    %r = arith.addf %a, %a : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.addf:bf16.result"
module attributes {ttatlas.numerics_profile = "torch"} {
  tt.func @add_torch(%a: tensor<32x32xbf16>) {
    %r = arith.addf %a, %a : tensor<32x32xbf16>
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

// A K loop under torch: pass 1 records the loop, the zero accumulator (an f32 constant BF16 holds exactly) and the
// cast of the loop's sum, one rule each. The tt.dot's own rule (export/tt.dot:f8.result) is recorded by pass 7
// (pipeline/stage-a.mlir shows it).
// CHECK-LABEL: module attributes
// CHECK-SAME: id = "torch/arith.truncf:f32->bf16.result"
// CHECK-SAME: id = "torch/tt.fp_to_fp:f32->bf16.result"
// CHECK-SAME: id = "triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse"
// CHECK-SAME: id = "triton-atlas/scf.for.result"
module attributes {ttatlas.numerics_profile = "torch"} {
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
