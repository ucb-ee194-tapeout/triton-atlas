// RUN: triton-atlas-opt %S/../../../inputs/mm32.ttir.mlir --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual=keep-k-loop=true --verify-atlas-virtual-stream | FileCheck %s --check-prefix=SINGLE
// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-pipeline 2>/dev/null | FileCheck %s --check-prefix=BLOCK
// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-pipeline 2>&1 >/dev/null | FileCheck %s --check-prefix=REFUSE

// keep_k_loop keeps a K chain of input tiles as a run-time loop (cf blocks) instead of unrolled MXU ops. The loop
// carries the counter, one byte offset per distinct slot stride and one BF16 partial per output tile; each iteration
// is one K step of every tile (weight load, push of the partial, accumulate, readout) and DMA-loads its operand tiles
// from input base + slot * kSlotBytes. No MXU handle crosses a block edge. It computes the same bits as unrolling.
// Switches: the pass option (first run) and the module tag ttatlas.keep_k_loop (the other two, via the pipeline). The
// second run needs `not` because the last case fails, and the third reads only the errors.

// One output tile, K = 128 = 4 steps of 32. The A and W tiles of a step are slots 2k and 2k+1, so both streams move by the
// same stride and share one carried offset. The zero seed is a +0 splat pushed on the first iteration, so no reset.
// SINGLE-LABEL: func.func @mm32
// SINGLE: "atlas.virtual_vpu_splat"() <{bits = 0 : i32}>
// SINGLE: cf.br ^bb1({{.*}} : !atlas.virtual_state, i32, i32, !atlas.virtual_bf16)
// SINGLE: ^bb1(
// SINGLE: %[[COUNT:.*]] = arith.constant 4 : i32
// SINGLE: arith.cmpi ult, {{.*}}, %[[COUNT]] : i32
// SINGLE-NEXT: cf.cond_br
// SINGLE: ^bb2(
// The DMA addresses are input base (0x90000000) + slot * 2048, here slots 0 and 1, and the offset advances by 2 slots
// (4096 bytes) per step.
// SINGLE: arith.constant -1879048192 : i32
// SINGLE: "atlas.virtual_dma_load_fp8"
// SINGLE: arith.constant -1879046144 : i32
// SINGLE: "atlas.virtual_dma_load_fp8"
// SINGLE-NOT: "atlas.virtual_mxu_reset"
// SINGLE: "atlas.virtual_mxu_load_weight"
// SINGLE: "atlas.virtual_mxu_load_acc_bf16"
// SINGLE: "atlas.virtual_mxu_accumulate"
// SINGLE: "atlas.virtual_mxu_readout_bf16"
// SINGLE: arith.constant 4096 : i32
// SINGLE: cf.br ^bb1
// SINGLE: ^bb3(
// SINGLE: "atlas.virtual_output_bf16"

// A 64x64 block, K = 128 (Triton 3.9.0 TTIR, debug locations dropped):
//   @triton.jit
//   def mm_block(A, Bm, C, BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr):  # BM = BN = 64, K = 128
//       m = tl.arange(0, BM); n = tl.arange(0, BN); k = tl.arange(0, 32)
//       a = A + m[:, None] * K + k[None, :]
//       b = Bm + k[:, None] * BN + n[None, :]
//       acc = tl.zeros((BM, BN), tl.float32)
//       for _ in range(0, K // 32):
//           acc = tl.dot(tl.load(a), tl.load(b), acc)
//           a += 32
//           b += 32 * BN
//       tl.store(C + m[:, None] * BN + n[None, :], acc.to(tl.bfloat16))
// Pass 4 tiles it into 2x2 output tiles and 4 K steps. One loop carries the 4 tiles' partials, loads the 2 A and 2 W
// tiles of each step (4 DMA loads) and advances one offset, as every operand moves by 4 slots per step.
// BLOCK-LABEL: func.func @mm_block
// BLOCK: cf.br ^bb1({{.*}} : !atlas.virtual_state, i32, i32, !atlas.virtual_bf16, !atlas.virtual_bf16, !atlas.virtual_bf16, !atlas.virtual_bf16)
// BLOCK: ^bb1(%{{.*}}: !atlas.virtual_state, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: !atlas.virtual_bf16, %{{.*}}: !atlas.virtual_bf16, %{{.*}}: !atlas.virtual_bf16, %{{.*}}: !atlas.virtual_bf16):
// BLOCK: arith.cmpi ult
// BLOCK: cf.cond_br
// BLOCK: ^bb2(
// BLOCK-COUNT-4: "atlas.virtual_dma_load_fp8"
// BLOCK: "atlas.virtual_mxu_readout_bf16"
// BLOCK: cf.br ^bb1
// BLOCK: ^bb3(
// BLOCK-COUNT-4: "atlas.virtual_output_bf16"
// BLOCK-NOT: "atlas.virtual_mxu_reset"
// BLOCK-NOT: "atlas.virtual_dma_load_fp8"

module attributes {ttatlas.keep_k_loop = true} {
  tt.func public @mm_block(%A: !tt.ptr<f8E4M3FN>, %Bm: !tt.ptr<f8E4M3FN>, %C: !tt.ptr<bf16>) attributes {noinline = false} {
    %acc = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<64> : tensor<64x1xi32>
    %cst_0 = arith.constant dense<2048> : tensor<32x64xi32>
    %cst_1 = arith.constant dense<32> : tensor<64x32xi32>
    %b = arith.constant dense<64> : tensor<32x1xi32>
    %a = arith.constant dense<128> : tensor<64x1xi32>
    %m = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %k = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %a_2 = tt.expand_dims %m {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %a_3 = arith.muli %a_2, %a : tensor<64x1xi32>
    %a_4 = tt.splat %A : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
    %a_5 = tt.addptr %a_4, %a_3 : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
    %a_6 = tt.expand_dims %k {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %a_7 = tt.broadcast %a_5 : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x32x!tt.ptr<f8E4M3FN>>
    %a_8 = tt.broadcast %a_6 : tensor<1x32xi32> -> tensor<64x32xi32>
    %a_9 = tt.addptr %a_7, %a_8 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
    %b_10 = tt.expand_dims %k {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %b_11 = arith.muli %b_10, %b : tensor<32x1xi32>
    %b_12 = tt.splat %Bm : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %b_13 = tt.addptr %b_12, %b_11 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %b_14 = tt.expand_dims %m {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %b_15 = tt.broadcast %b_13 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x64x!tt.ptr<f8E4M3FN>>
    %b_16 = tt.broadcast %b_14 : tensor<1x64xi32> -> tensor<32x64xi32>
    %b_17 = tt.addptr %b_15, %b_16 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
    %acc_18:3 = scf.for %_ = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a_19 = %a_9, %b_20 = %b_17, %acc_21 = %acc) -> (tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x64xf32>)  : i32 {
      %acc_22 = tt.load %a_19 : tensor<64x32x!tt.ptr<f8E4M3FN>>
      %acc_23 = tt.load %b_20 : tensor<32x64x!tt.ptr<f8E4M3FN>>
      %acc_24 = tt.dot %acc_22, %acc_23, %acc_21 : tensor<64x32xf8E4M3FN> * tensor<32x64xf8E4M3FN> -> tensor<64x64xf32>
      %a_25 = tt.addptr %a_19, %cst_1 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
      %b_26 = tt.addptr %b_20, %cst_0 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
      scf.yield %a_25, %b_26, %acc_24 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x64xf32>
    }
    %0 = arith.muli %a_2, %cst : tensor<64x1xi32>
    %1 = tt.splat %C : !tt.ptr<bf16> -> tensor<64x1x!tt.ptr<bf16>>
    %2 = tt.addptr %1, %0 : tensor<64x1x!tt.ptr<bf16>>, tensor<64x1xi32>
    %3 = tt.broadcast %2 : tensor<64x1x!tt.ptr<bf16>> -> tensor<64x64x!tt.ptr<bf16>>
    %4 = tt.broadcast %b_14 : tensor<1x64xi32> -> tensor<64x64xi32>
    %5 = tt.addptr %3, %4 : tensor<64x64x!tt.ptr<bf16>>, tensor<64x64xi32>
    %6 = arith.truncf %acc_18#2 : tensor<64x64xf32> to tensor<64x64xbf16>
    tt.store %5, %6 : tensor<64x64x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// A K chain seeded by a -0.0 splat accumulator: unrolled, a zero splat seed lowers to virtual_mxu_reset, which starts from
// +0 whatever the sign, so the loop must seed its partial with a +0 splat (bits = 0), never a -0 one (bits = 0x8000).
// BLOCK-LABEL: func.func @neg_zero_seed
// BLOCK-NOT: bits = 32768
// BLOCK: "atlas.virtual_vpu_splat"() <{bits = 0 : i32}>
// BLOCK-NOT: bits = 32768
// BLOCK: cf.br ^bb1
module attributes {ttatlas.keep_k_loop = true} {
  tt.func public @neg_zero_seed(%a0: !tt.ptr<f8E4M3FN>, %w0: !tt.ptr<f8E4M3FN>, %a1: !tt.ptr<f8E4M3FN>, %w1: !tt.ptr<f8E4M3FN>, %c: !tt.ptr<bf16>) {
    %acc = arith.constant dense<-0.000000e+00> : tensor<32x32xf32>
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %w = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %w : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %pa0s = tt.splat %a0 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pa0 = tt.addptr %pa0s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %la0 = tt.load %pa0 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw0s = tt.splat %w0 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw0 = tt.addptr %pw0s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %lw0 = tt.load %pw0 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pa1s = tt.splat %a1 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pa1 = tt.addptr %pa1s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %la1 = tt.load %pa1 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw1s = tt.splat %w1 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw1 = tt.addptr %pw1s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %lw1 = tt.load %pw1 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %d0 = tt.dot %la0, %lw0, %acc : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %la1, %lw1, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %o = arith.truncf %d1 : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// A K chain of three steps seeded by a BF16 tile loaded from memory (a continuation of an earlier chain): the seed is an
// ordinary BF16 input numbered after the A and W tiles, so those keep one fixed step per K step. It is read once before the
// loop and carried into it as the partial: the loop body loads no input, and pushes the partial each step.
// BLOCK-LABEL: func.func @loaded_seed
// BLOCK: "atlas.virtual_input_bf16"
// BLOCK: cf.br ^bb1({{.*}} : !atlas.virtual_state, i32, i32, !atlas.virtual_bf16)
// BLOCK: ^bb2(
// BLOCK-NOT: "atlas.virtual_input_bf16"
// BLOCK: "atlas.virtual_mxu_load_acc_bf16"
// BLOCK: "atlas.virtual_mxu_readout_bf16"
// BLOCK: ^bb3(
// BLOCK: "atlas.virtual_output_bf16"
module attributes {ttatlas.keep_k_loop = true} {
  tt.func public @loaded_seed(%a: !tt.ptr<f8E4M3FN>, %w: !tt.ptr<f8E4M3FN>, %a1: !tt.ptr<f8E4M3FN>, %w1: !tt.ptr<f8E4M3FN>, %a2: !tt.ptr<f8E4M3FN>, %w2: !tt.ptr<f8E4M3FN>, %s: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
    %row = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %r = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %c32 = arith.constant dense<32> : tensor<32x1xi32>
    %rw = arith.muli %r, %c32 : tensor<32x1xi32>
    %rb = tt.broadcast %rw : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.expand_dims %row {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cb = tt.broadcast %cc : tensor<1x32xi32> -> tensor<32x32xi32>
    %off = arith.addi %rb, %cb : tensor<32x32xi32>
    %pas = tt.splat %a : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pa = tt.addptr %pas, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %la = tt.load %pa : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pws = tt.splat %w : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw = tt.addptr %pws, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %lw = tt.load %pw : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pss = tt.splat %s : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %ps = tt.addptr %pss, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %ls = tt.load %ps : tensor<32x32x!tt.ptr<bf16>>
    %seed = arith.extf %ls : tensor<32x32xbf16> to tensor<32x32xf32>
    %pa1s = tt.splat %a1 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pa1 = tt.addptr %pa1s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %la1 = tt.load %pa1 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw1s = tt.splat %w1 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw1 = tt.addptr %pw1s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %lw1 = tt.load %pw1 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pa2s = tt.splat %a2 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pa2 = tt.addptr %pa2s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %la2 = tt.load %pa2 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw2s = tt.splat %w2 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pw2 = tt.addptr %pw2s, %off : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %lw2 = tt.load %pw2 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %d0 = tt.dot %la, %lw, %seed : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %la1, %lw1, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d = tt.dot %la2, %lw2, %d1 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %o = arith.truncf %d : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// A K chain whose operand is computed on the device (a PACK of relu(b + bias) under dot_bf16_operands = quantize_fp8)
// has no input slot to load by address, so the loop is refused by name instead of emitting a wrong address.
// REFUSE: error: atlas: unsupported linalg.matmul: keep_k_loop: a K-chain operand is computed on the device, not an input tile, so the loop can't load it by address
module attributes {ttatlas.keep_k_loop = true, ttatlas.dot_bf16_operands = "quantize_fp8", ttatlas.dot_fp8_scales = "[{\22loc\22: \22k.py:10:5\22, \22s_x\22: 0, \22s_w\22: 0}, {\22loc\22: \22k.py:11:5\22, \22s_x\22: 0, \22s_w\22: 0}]"} {
  tt.func public @computed_chain(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %bias: !tt.ptr<bf16>, %c: !tt.ptr<bf16>) {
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
    %d0 = tt.dot %l0, %act, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":10:5)
    %d1 = tt.dot %l0, %act, %d0 : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32> loc("k.py":11:5)
    %o = arith.truncf %d1 : tensor<32x32xf32> to tensor<32x32xbf16>
    %pcs = tt.splat %c : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %pc = tt.addptr %pcs, %off : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %pc, %o : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
