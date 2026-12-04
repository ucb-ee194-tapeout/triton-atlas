// RUN: triton-atlas-opt %s --split-input-file --ttatlas-pipeline | FileCheck %s --implicit-check-not='{{[ "]tt\.[a-z_.]+[ "(]}}'
// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --ttatlas-normalize --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes | FileCheck %s --check-prefix=PASS5
// RUN: triton-atlas-opt %s --split-input-file --ttatlas-pipeline --ttatlas-export-manifest=out=- -o /dev/null | FileCheck %s --check-prefix=MANIFEST

// dot_bf16_operands = quantize_fp8: a BF16 tl.dot is lowered by the rule triton-atlas/tt.dot:bf16.result@dot_bf16_operands=
// quantize_fp8. Pass 5 packs each operand to FP8 with the exponent dot_fp8_scales declares for the dot's loc and
// multiplies the result by 2^(s_x + s_w); pass 7 emits each PACK as atlas.virtual_pack_fp8 with scale code s + 127 (the
// hardware divides by 2^(code - 127): hw/vpack.bf16.fp8.result). The refusals (a dot with no entry, an entry naming no
// dot) are in validate-ttir/reject-dot.mlir.

// MANIFEST: "id":"hw/vpack.bf16.fp8.result"
// MANIFEST-SAME: "id":"triton-atlas/tt.dot:bf16.result@dot_bf16_operands=quantize_fp8"
// MANIFEST-SAME: "type_changes":[
// MANIFEST-SAME: {"change":"bf16->fp8","count":1,"loc":"k.py:10:5","site":"tt.dot:bf16"}

// PASS5-LABEL: tt.func public @trans
// PASS5: arith.truncf {{.*}} : bf16 to f8E4M3FN
// PASS5: linalg.transpose ins({{.*}} : tensor<32x32xf8E4M3FN>) outs({{.*}} : tensor<32x32xf8E4M3FN>)

// A loaded operand (a) and a computed one (relu(b + bias)) are packed alike: s_x = -2 gives scale code 125 and s_w = 1
// code 128. The computed weight is transposed on the XLU after its PACK (a [k, n] weight; the loaded weight in @trans
// needs none). The result is multiplied by 2^(s_x + s_w) = 0.5 (BF16 0x3F00) once, after the readout.
// CHECK-LABEL: func.func @computed
// CHECK: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "add"}>
// CHECK: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "max"}>
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 125 : i32}>
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 128 : i32}>
// CHECK: "atlas.virtual_xlu_transpose"
// CHECK: "atlas.virtual_mxu_load_weight"
// CHECK: "atlas.virtual_mxu_reset"
// CHECK: "atlas.virtual_mxu_readout_bf16"
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 16128 : i32}>
// CHECK-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NOT: "atlas.virtual_vpu_binary"
module attributes {ttatlas.add_rounding = "truncate", ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:10:5\22, \22s_x\22: -2, \22s_w\22: 1}]"} {
  tt.func public @computed(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %czero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %p0s = tt.splat %a : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p0 = tt.addptr %p0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %p0 : tensor<32x32x!tt.ptr<bf16>>
    %p1s = tt.splat %b : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p1 = tt.addptr %p1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l1 = tt.load %p1 : tensor<32x32x!tt.ptr<bf16>>
    %p2s = tt.splat %bias : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p2 = tt.addptr %p2s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l2 = tt.load %p2 : tensor<32x32x!tt.ptr<bf16>>
    %sum = arith.addf %l1, %l2 : tensor<32x32xbf16>
    %act = arith.maxnumf %sum, %czero : tensor<32x32xbf16>
    %d = tt.dot %l0, %act, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":10:5)
    %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
// -----

// A BF16 transpose in front of the weight: pass 5 packs before it, so the transpose is an FP8 one (the PASS5 lines).
// In the Atlas IR the two transposes cancel: the MXU takes the weight as [n, k], which is the loaded tile itself.
// CHECK-LABEL: func.func @trans
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 122 : i32}>
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 128 : i32}>
// CHECK-NOT: "atlas.virtual_xlu_transpose"
// CHECK: "atlas.virtual_mxu_load_weight"
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:20:5\22, \22s_x\22: -5, \22s_w\22: 1}]"} {
  tt.func public @trans(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %czero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %p0s = tt.splat %a : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p0 = tt.addptr %p0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %p0 : tensor<32x32x!tt.ptr<bf16>>
    %p1s = tt.splat %b : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p1 = tt.addptr %p1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l1 = tt.load %p1 : tensor<32x32x!tt.ptr<bf16>>
    %t = tt.trans %l1 {order = array<i32: 1, 0>} : tensor<32x32xbf16> -> tensor<32x32xbf16>
    %d = tt.dot %l0, %t, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":20:5)
    %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
// -----

// Exponents -6 and 2 are outside -5..1, the scale codes 122..128 that atlas-mlir's machine lowering admits. Each costs
// one exact multiply by 2^(c - s) before its PACK (x2 = 0x4000 for s_x, x0.5 = 0x3F00 for s_w), and the PACK takes the
// clamped exponent: codes 122 and 128. The rescale is 2^(-6 + 2) = 2^-4 (0x3D80).
// CHECK-LABEL: func.func @fold
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 16384 : i32}>
// CHECK-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NEXT: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 122 : i32}>
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 16128 : i32}>
// CHECK-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NEXT: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 128 : i32}>
// CHECK: "atlas.virtual_mxu_readout_bf16"
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 15744 : i32}>
// CHECK-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NOT: "atlas.virtual_vpu_binary"
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:30:5\22, \22s_x\22: -6, \22s_w\22: 2}]"} {
  tt.func public @fold(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %czero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %p0s = tt.splat %a : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p0 = tt.addptr %p0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %p0 : tensor<32x32x!tt.ptr<bf16>>
    %p1s = tt.splat %b : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p1 = tt.addptr %p1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l1 = tt.load %p1 : tensor<32x32x!tt.ptr<bf16>>
    %d = tt.dot %l0, %l1, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":30:5)
    %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
// -----

// s_x = 127 and s_w = 100: both fold (x2^-126 = 0x0080 the smallest normal, x2^-99 = 0x0E00), and the sum 227 is outside
// [-126, 127], so the rescale is two exact multiplies, 2^127 (0x7F00) then 2^100 (0x7180).
// CHECK-LABEL: func.func @wide
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 128 : i32}>
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 128 : i32}>
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 3584 : i32}>
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 128 : i32}>
// CHECK: "atlas.virtual_mxu_readout_bf16"
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 32512 : i32}>
// CHECK-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK: "atlas.virtual_vpu_splat"() <{bits = 29056 : i32}>
// CHECK-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NOT: "atlas.virtual_vpu_binary"
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:40:5\22, \22s_x\22: 127, \22s_w\22: 100}]"} {
  tt.func public @wide(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %czero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %p0s = tt.splat %a : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p0 = tt.addptr %p0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %p0 : tensor<32x32x!tt.ptr<bf16>>
    %p1s = tt.splat %b : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p1 = tt.addptr %p1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l1 = tt.load %p1 : tensor<32x32x!tt.ptr<bf16>>
    %d = tt.dot %l0, %l1, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":40:5)
    %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
// -----

// The edges of the range that needs no fold: -5 and 1 are scale codes 122 and 128, packed directly. No multiply stands
// between a load and its PACK, nor between the PACKs and the readout.
// CHECK-LABEL: func.func @edge
// CHECK-NOT: "atlas.virtual_vpu_binary"
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 122 : i32}>
// CHECK-NOT: "atlas.virtual_vpu_binary"
// CHECK: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 128 : i32}>
// CHECK-NOT: "atlas.virtual_vpu_binary"
// CHECK: "atlas.virtual_mxu_readout_bf16"
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:50:5\22, \22s_x\22: -5, \22s_w\22: 1}]"} {
  tt.func public @edge(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %czero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %p0s = tt.splat %a : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p0 = tt.addptr %p0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %p0 : tensor<32x32x!tt.ptr<bf16>>
    %p1s = tt.splat %b : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p1 = tt.addptr %p1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l1 = tt.load %p1 : tensor<32x32x!tt.ptr<bf16>>
    %d = tt.dot %l0, %l1, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":50:5)
    %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// K = 64 as two chained dots with the same s_x + s_w: both steps' operands are packed with the declared exponents (125
// and 128), the chain accumulates in the MXU, and the readout is rescaled once by 2^(s_x + s_w) = 2^-1 (BF16 0x3F00),
// after the last step. No multiply stands between the steps.
// CHECK-LABEL: func.func @k64_chain
// CHECK: "atlas.virtual_mxu_reset"
// CHECK-NEXT: "atlas.virtual_mxu_load_weight"
// CHECK-NEXT: "atlas.virtual_mxu_accumulate"
// CHECK-NEXT: "atlas.virtual_mxu_readout_bf16"
// CHECK-NEXT: "atlas.virtual_vpu_splat"() <{bits = 16128 : i32}>
// CHECK-NEXT: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NOT: "atlas.virtual_vpu_binary"
module attributes {ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:60:5\22, \22s_x\22: -2, \22s_w\22: 1}, {\22loc\22: \22k.py:61:5\22, \22s_x\22: -2, \22s_w\22: 1}]"} {
  tt.func public @k64_chain(%a0: !tt.ptr<bf16>, %b0: !tt.ptr<bf16>, %a1: !tt.ptr<bf16>, %b1: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %l0s = tt.splat %a0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %l0p = tt.addptr %l0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l0 = tt.load %l0p : tensor<32x32x!tt.ptr<bf16>>
    %m0s = tt.splat %b0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %m0p = tt.addptr %m0s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %m0 = tt.load %m0p : tensor<32x32x!tt.ptr<bf16>>
    %l1s = tt.splat %a1 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %l1p = tt.addptr %l1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %l1 = tt.load %l1p : tensor<32x32x!tt.ptr<bf16>>
    %m1s = tt.splat %b1 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %m1p = tt.addptr %m1s, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %m1 = tt.load %m1p : tensor<32x32x!tt.ptr<bf16>>
    %d0 = tt.dot %l0, %m0, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":60:5)
    %d1 = tt.dot %l1, %m1, %d0 : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":61:5)
    %o = arith.truncf %d1 : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// An in-kernel activation quantize (rule triton-atlas/tt.fp_to_fp:bf16->f8.result): the kernel's own multiply by a
// constant power of two (a VPU multiply, not folded into the PACK), then one PACK with scale code 127 (exponent 0).
// CHECK-LABEL: func.func @activation_cast
// CHECK: "atlas.virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NEXT: "atlas.virtual_pack_fp8"({{.*}}) <{scale_code = 127 : i32}>
module {
  tt.func public @activation_cast(%a: !tt.ptr<bf16>, %b: !tt.ptr<f8E4M3FN>, %c: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %scale = arith.constant dense<1.250000e-01> : tensor<32x32xbf16>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %pas = tt.splat %a : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pa = tt.addptr %pas, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %x = tt.load %pa : tensor<32x32x!tt.ptr<bf16>>
    %pbs = tt.splat %b : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pb = tt.addptr %pbs, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %wt = tt.load %pb : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %scaled = arith.mulf %x, %scale : tensor<32x32xbf16>
    %q = tt.fp_to_fp %scaled, rounding = rtne : tensor<32x32xbf16> -> tensor<32x32xf8E4M3FN>
    %d = tt.dot %q, %wt, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
