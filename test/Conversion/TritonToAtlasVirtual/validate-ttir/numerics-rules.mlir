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
// CHECK-SAME: ttatlas.numerics_rules = [{count = 1 : i64, id = "hw/tt.reduce:addf:bf16.result", loc = "{{.*}}", site = "tt.reduce:addf:bf16"}]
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
