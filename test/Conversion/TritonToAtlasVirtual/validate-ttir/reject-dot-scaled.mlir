// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir 2>&1 | FileCheck %s

// tl.dot_scaled refusals, each by name. Only E4M3 operands, a zero acc, exact scaling (fast_math off) and a scale
// that is constant along K or a uint8 load from a kernel argument have a lowering; a uint8 load is accepted only as
// a tl.dot_scaled operand or scale. The generic dot_scaled and its other formats are refused by the rule
// ...tt.dot_scaled:other.support; MXU0 has no scaled dot rule. (Positive cases: convert/dot-scaled.mlir.)

// CHECK: error: atlas: unsupported tt.dot_scaled: fast_math = true; only the exact scaling has a lowering
tt.func @fast_math(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = true} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// CHECK: error: atlas: unsupported tt.dot_scaled: the lhs scale is computed in the kernel
tt.func @computed_scale(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %one = arith.constant dense<1> : tensor<32x1xi8>
  %sc = arith.addi %one, %one : tensor<32x1xi8>
  %d = tt.dot_scaled %a scale %sc, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// CHECK: error: atlas: unsupported tt.dot_scaled: accumulates onto an acc
tt.func @nonzero_acc(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %acc = arith.addf %zero, %zero : tensor<32x32xf32>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %acc lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// CHECK: error: atlas: unsupported tt.dot_scaled: refused by numerics rule triton-atlas/tt.dot_scaled:other.support
tt.func @other_format(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<bf16>, %SA: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %bs = tt.splat %B : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %br = tt.addptr %bs, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %bb = tt.broadcast %br : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %bp = tt.addptr %bb, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %b = tt.load %bp : tensor<32x32x!tt.ptr<bf16>>
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %d = tt.dot_scaled %a scale %sa, %b, %zero lhs = e4m3 rhs = bf16 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xbf16> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// CHECK: error: atlas: unsupported tt.load: loads uint8 for something other than a tl.dot_scaled operand or scale
tt.func @u8_used_elsewhere(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %extra = arith.addi %sa, %sb : tensor<32x1xi8>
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

// CHECK: error: atlas: unsupported tt.dot_scaled: the rhs scale varies along K
tt.func @scale_varies_along_k(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %kk = arith.constant dense<1> : tensor<32x2xi32>
  %sbb0 = tt.broadcast %sbr : tensor<32x1x!tt.ptr<i8>> -> tensor<32x2x!tt.ptr<i8>>
  %sbb = tt.addptr %sbb0, %kk : tensor<32x2x!tt.ptr<i8>>, tensor<32x2xi32>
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

// CHECK: error: atlas: unsupported tt.dot_scaled: refused by numerics rule triton-atlas/tt.dot_scaled:e4m3:e4m3.support@matmul_unit=mxu0
module attributes {ttatlas.matmul_unit = "mxu0"} {
  tt.func @mxu0(%A: !tt.ptr<f8E4M3FN>, %B: !tt.ptr<f8E4M3FN>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
    %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
    %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
    %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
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
}

// -----

// CHECK: error: atlas: unsupported tt.load: a masked uint8 load; a tl.dot_scaled operand or scale is loaded whole
tt.func @masked_scale(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %c16 = arith.constant dense<16> : tensor<32x1xi32>
  %sam = arith.cmpi slt, %row, %c16 : tensor<32x1xi32>
  %sa = tt.load %sap, %sam : tensor<32x1x!tt.ptr<i8>>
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

// CHECK: error: atlas: unsupported tt.dot_scaled: the lhs scale is a constant that is not a splat
tt.func @non_splat_constant_scale(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sa = arith.constant dense<[[0], [1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11], [12], [13], [14], [15], [16], [17], [18], [19], [20], [21], [22], [23], [24], [25], [26], [27], [28], [29], [30], [31]]> : tensor<32x1xi8>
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

// CHECK: error: atlas: unsupported tt.bitcast: a bitcast other than a loaded uint8 tl.dot_scaled operand read as E4M3 codes has no Atlas meaning
tt.func @bitcast_of_computed_value(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
  %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %c32 = arith.constant dense<32> : tensor<32x1xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %rowoff = arith.muli %row, %c32 : tensor<32x1xi32>
  %colb = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
  %a8 = arith.constant dense<0> : tensor<32x32xi8>
  %a = tt.bitcast %a8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %b8s = tt.splat %B : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %b8r = tt.addptr %b8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %b8b = tt.broadcast %b8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %b8p = tt.addptr %b8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %b8 = tt.load %b8p : tensor<32x32x!tt.ptr<i8>>
  %b = tt.bitcast %b8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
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

// CHECK: error: atlas: unsupported tt.load: loads uint8 for something other than a tl.dot_scaled operand or scale; a uint8 load must reach tl.dot_scaled through a tt.bitcast to f8E4M3FN
// The error is the tt.load one, not a refusal of the arith.addf that also uses the cast.
// CHECK-NOT: arith.addf
tt.func @operand_cast_used_elsewhere(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %twice = arith.addf %a, %a : tensor<32x32xf8E4M3FN>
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

// CHECK: error: atlas: unsupported tt.trans: the uint8 transpose feeds the lhs of a tl.dot_scaled; Atlas transposes FP8 weights only
tt.func @transposed_lhs(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %a8t = tt.trans %a8 {order = array<i32: 1, 0>} : tensor<32x32xi8> -> tensor<32x32xi8>
  %a = tt.bitcast %a8t : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %b8s = tt.splat %B : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %b8r = tt.addptr %b8s, %rowoff : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %b8b = tt.broadcast %b8r : tensor<32x1x!tt.ptr<i8>> -> tensor<32x32x!tt.ptr<i8>>
  %b8p = tt.addptr %b8b, %colb : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
  %b8 = tt.load %b8p : tensor<32x32x!tt.ptr<i8>>
  %b = tt.bitcast %b8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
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

// CHECK: error: atlas: unsupported tt.dot_scaled: a batched tl.dot_scaled has no lowering
tt.func @batched(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<2x32x32xf32>
  %sa = arith.constant dense<127> : tensor<2x32x1xi8>
  %sb = arith.constant dense<127> : tensor<2x32x1xi8>
  %a = arith.constant dense<0.000000e+00> : tensor<2x32x32xf8E4M3FN>
  %b = arith.constant dense<0.000000e+00> : tensor<2x32x32xf8E4M3FN>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<2x32x32xf8E4M3FN>, tensor<2x32x1xi8> * tensor<2x32x32xf8E4M3FN>, tensor<2x32x1xi8> -> tensor<2x32x32xf32>
  tt.return
}

// -----

// A [32,1] uint8 load broadcast to 32x32 is not a whole operand load: the tt.load is refused.
// CHECK: error: atlas: unsupported tt.load: loads uint8 for something other than a tl.dot_scaled operand or scale; a uint8
// CHECK-SAME: load must reach tl.dot_scaled through a tt.bitcast to f8E4M3FN (an operand) or directly as a scale
tt.func @u8_operand_broadcast(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %a8x = tt.load %a8r : tensor<32x1x!tt.ptr<i8>>
  %a8 = tt.broadcast %a8x : tensor<32x1xi8> -> tensor<32x32xi8>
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

// -----

// A uint8 load used as an operand with no tt.bitcast to f8E4M3FN: the tt.load is refused.
// CHECK: error: atlas: unsupported tt.load: loads uint8 for something other than a tl.dot_scaled operand or scale; a uint8
// CHECK-SAME: load must reach tl.dot_scaled through a tt.bitcast to f8E4M3FN (an operand) or directly as a scale
tt.func @u8_operand_no_bitcast(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %d = tt.dot_scaled %a scale %sa, %b8 scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xi8>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// A uint8 scale reached through a tt.bitcast (an i8 to i8 one, the only type the scale verifier allows): the
// tt.load is refused, since a scale is loaded directly.
// CHECK: error: atlas: unsupported tt.load: loads uint8 for something other than a tl.dot_scaled operand or scale; a uint8
// CHECK-SAME: load must reach tl.dot_scaled through a tt.bitcast to f8E4M3FN (an operand) or directly as a scale
tt.func @u8_scale_through_bitcast(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sa0 = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sa = tt.bitcast %sa0 : tensor<32x1xi8> -> tensor<32x1xi8>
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

// A uint8 tt.trans that feeds a scale directly (here of a constant, so pass 1 reaches the tt.trans first): a scale
// is never transposed.
// CHECK: error: atlas: unsupported tt.trans: transposes uint8 for something other than a tl.dot_scaled operand (a
// CHECK-SAME: tt.bitcast to f8E4M3FN); Atlas transposes FP8 only
tt.func @u8_scale_transposed(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %sa0 = arith.constant dense<127> : tensor<1x32xi8>
  %sa = tt.trans %sa0 {order = array<i32: 1, 0>} : tensor<1x32xi8> -> tensor<32x1xi8>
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

// A uint8 tt.trans of a tt.trans, then the bitcast into the rhs (here of a constant, so pass 1 reaches the inner
// tt.trans first): only one transpose has a lowering.
// CHECK: error: atlas: unsupported tt.trans: transposes uint8 for something other than a tl.dot_scaled operand (a
// CHECK-SAME: tt.bitcast to f8E4M3FN); Atlas transposes FP8 only
tt.func @u8_transposed_twice(%A: !tt.ptr<i8>, %B: !tt.ptr<i8>, %SA: !tt.ptr<i8>, %SB: !tt.ptr<i8>, %C: !tt.ptr<bf16>) {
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
  %b8 = arith.constant dense<56> : tensor<32x32xi8>
  %sas = tt.splat %SA : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sap = tt.addptr %sas, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sa = tt.load %sap : tensor<32x1x!tt.ptr<i8>>
  %sbs = tt.splat %SB : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
  %sbp = tt.addptr %sbs, %row : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
  %sb = tt.load %sbp : tensor<32x1x!tt.ptr<i8>>
  %a = tt.bitcast %a8 : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %b8t = tt.trans %b8 {order = array<i32: 1, 0>} : tensor<32x32xi8> -> tensor<32x32xi8>
  %b8u = tt.trans %b8t {order = array<i32: 1, 0>} : tensor<32x32xi8> -> tensor<32x32xi8>
  %b = tt.bitcast %b8u : tensor<32x32xi8> -> tensor<32x32xf8E4M3FN>
  %d = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN>, tensor<32x1xi8> * tensor<32x32xf8E4M3FN>, tensor<32x1xi8> -> tensor<32x32xf32>
  %os = tt.splat %C : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %or = tt.addptr %os, %rowoff : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
  %ob = tt.broadcast %or : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %op = tt.addptr %ob, %colb : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
  tt.store %op, %o : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}
