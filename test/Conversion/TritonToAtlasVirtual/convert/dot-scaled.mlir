// RUN: triton-atlas-opt %s --split-input-file --ttatlas-pipeline | FileCheck %s --implicit-check-not='{{[ "]tt\.[a-z_.]+[ "(]}}'
// RUN: triton-atlas-opt %s --split-input-file --ttatlas-pipeline --ttatlas-export-manifest=out=- -o /dev/null | FileCheck %s --check-prefix=MANIFEST

// tl.dot_scaled with E4M3 operands on MXU1: the K chain runs on the FP8 codes and reads out BF16, then two VPU
// multiplies apply the scales (rule triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1). A scale loaded from
// a uint8 kernel argument becomes a vector slot: the host packer converts the E8M0 codes (host dtype e8m0) to a BF16
// column of the lhs scale (layout rows) or row of the rhs scale (layout cols), and the multiply uses it as is. A
// uint8 operand arrives as tt.bitcast i8 -> f8E4M3FN, and a uint8 rhs may go through one tt.trans before the bitcast
// (the weight is then a weight_fp8_nk slot). A constant scale folds to a BF16 constant, and `None` (code 127, the
// value 1) needs no multiply; the other constant (code 130, the value 8) is one multiply by the splat. Refusals:
// validate-ttir/reject-dot-scaled.mlir.

// MANIFEST: "host_dtype":"e8m0","index":2,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"rows"
// MANIFEST-SAME: "host_dtype":"e8m0","index":3,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"cols"
// MANIFEST: "name":"runtime_scales"
// MANIFEST-SAME: "id":"triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1"
// MANIFEST-SAME: "id":"triton-atlas/tt.load:u8.result"
// MANIFEST: "name":"no_scales"
// MANIFEST-NOT: "id":"triton-atlas/tt.load:u8.result"
// MANIFEST: "host_dtype":"e8m0","index":2,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"rows"
// MANIFEST-SAME: "host_dtype":"e8m0","index":3,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"cols"
// MANIFEST: "name":"transposed_rhs"
// MANIFEST: "host_dtype":"e8m0","index":4,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"cols"
// MANIFEST: "name":"k64_scales_constant_along_k"
// MANIFEST: "host_dtype":"e8m0","index":2,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"cols"
// MANIFEST: "name":"constant_splat_scale"
// MANIFEST: "arg":1,"block":[0,0,32,32],"col_stride":1,"host_dtype":"f8E4M3FN","index":1,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"weight_fp8_nk"
// MANIFEST: "arg":2,"block":[0,0,32,1],"col_stride":1,"host_dtype":"e8m0","index":2,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"rows"
// MANIFEST-SAME: "arg":3,"block":[0,0,32,1],"col_stride":1,"host_dtype":"e8m0","index":3,"kind":"memory","offset":0,"offset_pid":[0,0,0],"other":null,"role":"scale_bf16","row_stride":1,"tile_dtype":"bf16","transposed":false,"valid":[0,0,32,1],"valid_pid":{{\[\[}}0,0,0],[0,0,0],[0,0,0],[0,0,0]],"vector_layout":"cols"
// MANIFEST: "name":"transposed_u8_rhs"

// CHECK-LABEL: func.func @runtime_scales
// CHECK: virtual_mxu_load_weight
// CHECK: virtual_mxu_reset
// CHECK-NEXT: virtual_mxu_readout_bf16
// CHECK-NEXT: virtual_input_bf16"(%{{.*}}) <{index = 2 : i32}>
// CHECK-NEXT: virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NEXT: virtual_input_bf16"(%{{.*}}) <{index = 3 : i32}>
// CHECK-NEXT: virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
tt.func @runtime_scales(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
  %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %c32 = arith.constant dense<32> : tensor<32x1xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %rowoff = arith.muli %row, %c32 : tensor<32x1xi32>
  %colb = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
  %a8s = tt.splat %A : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %a8r = tt.addptr %a8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %a8b = tt.broadcast %a8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %a8p = tt.addptr %a8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %a8 = tt.load %a8p : tensor<32x32x!tt.ptr<i8>>
  %b8s = tt.splat %B : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %b8r = tt.addptr %b8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %b8b = tt.broadcast %b8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %b8p = tt.addptr %b8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %b8 = tt.load %b8p : tensor<32x32x!tt.ptr<i8>>
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %a = tt.bitcast %a8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %b = tt.bitcast %b8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// No scales: the bare K chain, no multiply.
// CHECK-LABEL: func.func @no_scales
// CHECK: virtual_mxu_readout_bf16
// CHECK-NOT: virtual_vpu_binary
// CHECK: virtual_output_bf16
tt.func @no_scales(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %C: !tt.ptr<bf16>) {
  %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %c32 = arith.constant dense<32> : tensor<32x1xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %rowoff = arith.muli %row, %c32 : tensor<32x1xi32>
  %colb = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
  %as = tt.splat %A : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
  %ar = tt.addptr %as, %rowoff : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
  %ab = tt.broadcast %ar : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
  %ap = tt.addptr %ab, %colb : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
  %a = tt.load %ap : tensor<32x32x!tt.ptr<f8E4M3FN>>
  %bs = tt.splat %B : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
  %br = tt.addptr %bs, %rowoff : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
  %bb = tt.broadcast %br : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
  %bp = tt.addptr %bb, %colb : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
  %b = tt.load %bp : tensor<32x32x!tt.ptr<f8E4M3FN>>
  %d = tt.dot_scaled %a, %b, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// A transposed rhs (tt.trans) is a weight slot read in the other order.
// CHECK-LABEL: func.func @transposed_rhs
// CHECK: virtual_mxu_readout_bf16
// CHECK: virtual_vpu_binary
// CHECK: virtual_vpu_binary
tt.func @transposed_rhs(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
  %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %c32 = arith.constant dense<32> : tensor<32x1xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %rowoff = arith.muli %row, %c32 : tensor<32x1xi32>
  %colb = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
  %as = tt.splat %A : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
  %ar = tt.addptr %as, %rowoff : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
  %ab = tt.broadcast %ar : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
  %ap = tt.addptr %ab, %colb : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
  %a = tt.load %ap : tensor<32x32x!tt.ptr<f8E4M3FN>>
  %b0s = tt.splat %B : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
  %b0r = tt.addptr %b0s, %rowoff : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
  %b0b = tt.broadcast %b0r : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
  %b0p = tt.addptr %b0b, %colb : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
  %b0 = tt.load %b0p : tensor<32x32x!tt.ptr<f8E4M3FN>>
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %b = tt.trans %b0 {order = array<i32: 1, 0>} : tensor<32x32xf8E4M3FN> -> tensor<32x32xf8E4M3FN>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// K = 64: two chain steps. The lhs scale (code 128, the value 2) is a constant splat; the rhs scale is a [32,1]
// load repeated along K, so it is one slot.
// CHECK-LABEL: func.func @k64_scales_constant_along_k
// CHECK: virtual_mxu_accumulate
// CHECK-NEXT: virtual_mxu_readout_bf16
// CHECK-NEXT: virtual_vpu_splat"() <{bits = 16384 : i32}>
// CHECK-NEXT: virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NEXT: virtual_input_bf16"(%{{.*}}) <{index = 4 : i32}>
// CHECK-NEXT: virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
tt.func @k64_scales_constant_along_k(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
  %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %c32 = arith.constant dense<32> : tensor<32x1xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %rowoff = arith.muli %row, %c32 : tensor<32x1xi32>
  %colb = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
  %k = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %c64 = arith.constant dense<64> : tensor<32x1xi32>
  %c32k = arith.constant dense<32> : tensor<64x1xi32>
  %sa = arith.constant dense<128> : tensor<32x2xi8>
  %arow = arith.muli %row, %c64 : tensor<32x1xi32>
  %akc = tt.expand_dims %k {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %akb = tt.broadcast %akc : tensor<1x64xi32> -> tensor<32x64xi32>
  %as = tt.splat %A : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
  %ar = tt.addptr %as, %arow : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
  %ab = tt.broadcast %ar : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x64x!tt.ptr<f8E4M3FN>>
  %ap = tt.addptr %ab, %akb : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
  %a = tt.load %ap : tensor<32x64x!tt.ptr<f8E4M3FN>>
  %kr = tt.expand_dims %k {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %brow = arith.muli %kr, %c32k : tensor<64x1xi32>
  %bs = tt.splat %B : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
  %br = tt.addptr %bs, %brow : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
  %bb = tt.broadcast %br : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x32x!tt.ptr<f8E4M3FN>>
  %bcol = tt.broadcast %col : tensor<1x32xi32> -> tensor<64x32xi32>
  %bp = tt.addptr %bb, %bcol : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
  %b = tt.load %bp : tensor<64x32x!tt.ptr<f8E4M3FN>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbr = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sbb = tt.broadcast %sbr : tensor<32x1x!tt.ptr<i8>> -> tensor<32x2x!tt.ptr<i8>>
  %sb = tt.load %sbb : tensor<32x2x!tt.ptr<i8>>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x64xf8E4M3FN>, tensor<32x2xi8> * tensor<64x32xf8E4M3FN>, tensor<32x2xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// A constant splat scale other than 127 (code 130, the value 2^3 = 8, BF16 0x4100) takes no slot: the lhs multiply is
// by that splat, then by the rhs scale's slot.
// CHECK-LABEL: func.func @constant_splat_scale
// CHECK: virtual_mxu_readout_bf16
// CHECK-NEXT: virtual_vpu_splat"() <{bits = 16640 : i32}>
// CHECK-NEXT: virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
// CHECK-NEXT: virtual_input_bf16"(%{{.*}}) <{index = 2 : i32}>
// CHECK-NEXT: virtual_vpu_binary"({{.*}}) <{kind = "mul"}>
tt.func @constant_splat_scale(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
  %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %c32 = arith.constant dense<32> : tensor<32x1xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %rowoff = arith.muli %row, %c32 : tensor<32x1xi32>
  %colb = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
  %a8s = tt.splat %A : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %a8r = tt.addptr %a8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %a8b = tt.broadcast %a8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %a8p = tt.addptr %a8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %a8 = tt.load %a8p : tensor<32x32x!tt.ptr<i8>>
  %a = tt.bitcast %a8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %b8s = tt.splat %B : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %b8r = tt.addptr %b8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %b8b = tt.broadcast %b8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %b8p = tt.addptr %b8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %b8 = tt.load %b8p : tensor<32x32x!tt.ptr<i8>>
  %b = tt.bitcast %b8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %sa = arith.constant dense<130> : tensor<32x1xi8>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// A uint8 rhs read through tt.trans then tt.bitcast takes the same path as the f8 `transposed_rhs` above: the weight
// is one weight_fp8_nk slot (the host stores it as [N,K]), the chain is one MXU1 step, and the scales are two VPU
// multiplies.
// CHECK-LABEL: func.func @transposed_u8_rhs
// CHECK: virtual_mxu_load_weight
// CHECK: virtual_mxu_reset
// CHECK-NEXT: virtual_mxu_readout_bf16
// CHECK: virtual_vpu_binary
// CHECK: virtual_vpu_binary
tt.func @transposed_u8_rhs(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
  %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %c32 = arith.constant dense<32> : tensor<32x1xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %rowoff = arith.muli %row, %c32 : tensor<32x1xi32>
  %colb = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
  %a8s = tt.splat %A : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %a8r = tt.addptr %a8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %a8b = tt.broadcast %a8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %a8p = tt.addptr %a8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %a8 = tt.load %a8p : tensor<32x32x!tt.ptr<i8>>
  %b8s = tt.splat %B : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %b8r = tt.addptr %b8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %b8b = tt.broadcast %b8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %b8p = tt.addptr %b8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %b8 = tt.load %b8p : tensor<32x32x!tt.ptr<i8>>
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %a = tt.bitcast %a8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %b8t = tt.trans %b8 {order = array<i32: 1, 0>} : tensor<32x32xi8> -> tensor<32x32xi8>
  %b = tt.bitcast %b8t : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}
