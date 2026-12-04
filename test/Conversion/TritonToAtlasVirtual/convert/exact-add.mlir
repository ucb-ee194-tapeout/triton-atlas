// RUN: triton-atlas-opt %s --ttatlas-validate-ttir | FileCheck %s --check-prefix=RULES
// RUN: triton-atlas-opt %S/../../../inputs/stage3/add_16.mlir --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual --verify-atlas-virtual-stream | FileCheck %s --check-prefix=RNE
// RUN: triton-atlas-opt %S/../../../inputs/stage3/add_16.mlir --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual \
// RUN:   | grep -o 'kind = "[a-z0-9_]*"' | sort | uniq -c | FileCheck %s --check-prefix=KINDS
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../../../inputs/stage3/add_16.mlir \
// RUN:   | triton-atlas-opt --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual --verify-atlas-virtual-stream | FileCheck %s --check-prefix=TRUNCATE

// The exact add: under add_rounding = rne (the default) a BF16 add or sub rounds once to the nearest BF16, ties to
// even, as torch does. The VPU add truncates, so pass 7 emits a 59-op VPU sequence for each add (a sub is a multiply
// by -1 first): atlas-mlir's 55 ops (integration/refactor@65c8d22c,
// python/atlas_mlir_native/qualified_rne_add.py:171-216), then 4 that keep an infinite or NaN sum.

// Pass 1 records the rne rules for the BF16 adds and for the f32 adds that f32_arithmetic = bf16 retypes to BF16.
// The sequence holds on a domain (each input a signed zero or |x| in [2^-32, 2^32]): the 1e20 constant is outside
// it, so the add's record carries domain = true; the subs' operands are data, which is not checked.
// RULES: module attributes {ttatlas.numerics_rules = [
// RULES-SAME: {count = 3 : i64, domain = true, id = "torch/arith.addf:bf16.result@add_rounding=rne"
// RULES-SAME: {count = 2 : i64, id = "torch/arith.subf:bf16.result@add_rounding=rne"
module {
  tt.func @adds(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
    %s = arith.addf %a, %b : tensor<32x32xbf16>
    %d = arith.subf %a, %b : tensor<32x32xbf16>
    %af = arith.extf %a : tensor<32x32xbf16> to tensor<32x32xf32>
    %bf = arith.extf %b : tensor<32x32xbf16> to tensor<32x32xf32>
    %fs = arith.addf %af, %bf : tensor<32x32xf32>
    %fd = arith.subf %af, %bf : tensor<32x32xf32>
    %big = arith.constant dense<1.0e+20> : tensor<32x32xbf16>
    %c = arith.addf %a, %big : tensor<32x32xbf16>
    tt.return
  }
}

// add_16's f32 add x + x becomes 59 VPU ops between the input and the output; its constants are splats.
// RNE: atlas.virtual_input_bf16
// RNE-COUNT-59: "atlas.virtual_vpu_{{binary|unary}}"
// RNE-NOT: "atlas.virtual_vpu_{{binary|unary}}"
// RNE: atlas.virtual_output_bf16

// The sequence's ops by kind: qualified_rne_add.py's 28 mul, 8 sub, 7 max, 6 add, 5 tanh and 1 recip, then the
// infinity and NaN ops' 2 min, 1 sub and 1 add.
// KINDS: {{^ *}}7 kind = "add"
// KINDS-NEXT: {{^ *}}7 kind = "max"
// KINDS-NEXT: {{^ *}}2 kind = "min"
// KINDS-NEXT: {{^ *}}28 kind = "mul"
// KINDS-NEXT: {{^ *}}1 kind = "recip"
// KINDS-NEXT: {{^ *}}9 kind = "sub"
// KINDS-NEXT: {{^ *}}5 kind = "tanh"
// KINDS-NOT: kind

// With add_rounding = truncate it is the one VPU add.
// TRUNCATE: atlas.virtual_input_bf16
// TRUNCATE-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "add"}>
// TRUNCATE-NEXT: atlas.virtual_output_bf16
