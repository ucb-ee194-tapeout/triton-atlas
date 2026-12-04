// RUN: triton-atlas-opt %S/../../../inputs/mm32.ttir.mlir --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual=keep-k-loop=true --verify-atlas-virtual-stream | FileCheck %s --check-prefix=SINGLE
// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-pipeline 2>/dev/null | FileCheck %s --check-prefix=BLOCK
// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-pipeline 2>&1 >/dev/null | FileCheck %s --check-prefix=REFUSE
// RUN: sed 's/^module {/module attributes {ttatlas.panel_dram_base = 2684354560 : i64} {/' %S/../../../inputs/mm32.ttir.mlir | triton-atlas-opt --ttatlas-validate-ttir --ttatlas-normalize --canonicalize --cse --convert-triton-compute-to-linalg --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual=keep-k-loop=true --verify-atlas-virtual-stream | FileCheck %s --check-prefix=PANEL
// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-pipeline 2>/dev/null | FileCheck %s --check-prefix=SHARED
// RUN: sed 's/^module {/module attributes {ttatlas.keep_k_loop = true, ttatlas.panel_dram_base = 2415920128 : i64} {/' %S/../../../inputs/mm32.ttir.mlir | not triton-atlas-opt --ttatlas-pipeline 2>&1 >/dev/null | FileCheck %s --check-prefix=OVERLAP

// keep_k_loop keeps a K chain of input tiles as a run-time loop (cf blocks) instead of unrolled MXU ops. The loop
// carries the counter, one byte offset per distinct slot stride and one BF16 partial per output tile; each iteration
// is one K step of every tile (weight load, push of the partial, accumulate, readout) and DMA-loads its operand tiles
// from input base + slot * kSlotBytes. No MXU handle crosses a block edge. It computes the same bits as unrolling.
// Switches: the pass option (first run) and the module tag ttatlas.keep_k_loop (the other two, via the pipeline). The
// second run needs `not` because the last case fails, and the third reads only the errors.
//
// A panel (ttatlas.panel_dram_base, last cases): the loop reads its operand tiles from one DRAM panel instead of one
// input slot per tile, so the window keeps only the other slots. The fourth run is mm32 (below) with a panel base, the
// fifth the 64x64 block at the end of the file, the sixth a panel that overlaps the slot windows.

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

// The same mm32 with a panel at 0xA0000000: its A and W tiles (slots 0-7, 4 K steps) are two streams of four 1 KiB
// tiles, A at panel offset 0 and W at 4096 (the constants are 0xA0000000 and 0xA0001000), and the offset advances by
// 1024 per step. The window is empty: the output base is the input base plus one slot (0x90000800).
// PANEL-LABEL: func.func @mm32
// PANEL-SAME: atlas.output_dram_base = 2415921152 : i64
// PANEL-SAME: \22panel\22:2684354560,\22panel_bytes\22:8192},\22inputs\22:[]
// PANEL-SAME: \22panel\22:[{
// PANEL-SAME: \22panel_offset\22:0
// PANEL-SAME: \22version\22:7
// PANEL-NOT: "atlas.virtual_input_fp8"
// PANEL: arith.constant -1610612736 : i32
// PANEL: "atlas.virtual_dma_load_fp8"
// PANEL: arith.constant -1610608640 : i32
// PANEL: "atlas.virtual_dma_load_fp8"
// PANEL: arith.constant 1024 : i32
// PANEL: cf.br ^bb1

// A panel at 0x90000400 overlaps the output slot (0x90000800), so the kernel is refused.
// OVERLAP: error: atlas: unsupported {{.*}}: keep_k_loop: the panel overlaps the input or output slot windows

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

// -----

// The 64x64 block of mm_block with a panel at 0xA0000000: the two A and two W streams are each stored once in the panel
// (4 tiles per stream, 1 KiB apart: 16 KiB) and shared by the four output tiles, which load them once per step. One
// carried offset (1024 per step) serves all four streams. No slot is left for the window, so it keeps one slot's space
// and the output starts 2 KiB after the input base; the manifest is version 7 with the panel list.
// SHARED-LABEL: func.func @mm_block_panel
// SHARED-SAME: atlas.output_dram_base = 2415921152 : i64
// SHARED-SAME: \22panel\22:2684354560,\22panel_bytes\22:16384},\22inputs\22:[]
// SHARED-SAME: \22version\22:7
// SHARED: cf.br ^bb1({{.*}} : !atlas.virtual_state, i32, i32, !atlas.virtual_bf16, !atlas.virtual_bf16, !atlas.virtual_bf16, !atlas.virtual_bf16)
// SHARED: ^bb2(
// SHARED-NOT: "atlas.virtual_input_fp8"
// SHARED: arith.constant -1610612736 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610608640 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610604544 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610600448 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED-NOT: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant 1024 : i32
// SHARED: cf.br ^bb1
module attributes {ttatlas.keep_k_loop = true, ttatlas.panel_dram_base = 2684354560 : i64} {
  tt.func public @mm_block_panel(%A: !tt.ptr<f8E4M3FN>, %Bm: !tt.ptr<f8E4M3FN>, %C: !tt.ptr<bf16>) attributes {noinline = false} {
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

// A window and a panel together: the K chain starts from a bias (K = 128, 4 steps). The bias tile is read outside the
// loop, so it stays input slot 0 of the window (a BF16 input, role bias_bf16); the four A and four W tiles move to the
// panel (0xA0000000, 8 KiB). The window holds one slot, so the output starts 2 KiB after the input base.
// SHARED-LABEL: func.func @bias_seeded_k_loop
// SHARED-SAME: atlas.output_dram_base = 2415921152 : i64
// SHARED-SAME: \22panel_bytes\22:8192},\22inputs\22:[{
// SHARED-SAME: \22index\22:0
// SHARED-SAME: \22role\22:\22bias_bf16\22
// SHARED-SAME: \22version\22:7
// SHARED-NOT: \22index\22:1
// SHARED: "atlas.virtual_input_bf16"(%{{.*}}) <{index = 0 : i32}>
// SHARED-NOT: "atlas.virtual_input
// SHARED: arith.constant -1610612736 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610608640 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
module attributes {ttatlas.keep_k_loop = true, ttatlas.panel_dram_base = 2684354560 : i64} {
  tt.func public @bias_seeded_k_loop(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<1024> : tensor<32x32xi32>
    %cst_0 = arith.constant dense<32> : tensor<32x32xi32>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32>
    %cst_2 = arith.constant dense<128> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = arith.muli %1, %cst_2 : tensor<32x1xi32>
    %3 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %4 = tt.addptr %3, %2 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %5 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %6 = tt.broadcast %4 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %7 = tt.broadcast %5 : tensor<1x32xi32> -> tensor<32x32xi32>
    %8 = tt.addptr %6, %7 : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %9 = arith.muli %1, %cst_1 : tensor<32x1xi32>
    %10 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %11 = tt.addptr %10, %9 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %12 = tt.broadcast %11 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %13 = tt.addptr %12, %7 : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %14 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %15 = tt.addptr %14, %0 : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %16 = tt.load %15 : tensor<32x!tt.ptr<bf16>>
    %17 = arith.extf %16 : tensor<32xbf16> to tensor<32xf32>
    %18 = tt.expand_dims %17 {axis = 0 : i32} : tensor<32xf32> -> tensor<1x32xf32>
    %19 = tt.broadcast %18 : tensor<1x32xf32> -> tensor<32x32xf32>
    %20:3 = scf.for %arg4 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg5 = %8, %arg6 = %13, %arg7 = %19) -> (tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>)  : i32 {
      %26 = tt.load %arg5 : tensor<32x32x!tt.ptr<f8E4M3FN>>
      %27 = tt.load %arg6 : tensor<32x32x!tt.ptr<f8E4M3FN>>
      %28 = tt.dot %26, %27, %arg7 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      %29 = tt.addptr %arg5, %cst_0 : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
      %30 = tt.addptr %arg6, %cst : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
      scf.yield %29, %30, %28 : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>
    }
    %21 = tt.splat %arg3 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %22 = tt.addptr %21, %9 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %23 = tt.broadcast %22 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %24 = tt.addptr %23, %7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %25 = arith.truncf %20#2 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.store %24, %25 : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
