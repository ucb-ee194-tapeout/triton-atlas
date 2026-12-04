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
// Switches: the pass option (first run, mm32) and the module tag ttatlas.keep_k_loop (the cases in this file, run through
// the pipeline by the second, third and fifth runs; the fourth and sixth add the tag or a panel base with sed). The
// second and fifth runs need `not` because some cases are refused, the third reads only the errors.
//
// A panel (ttatlas.panel_dram_base): the loop reads its operand tiles from one DRAM panel instead of one input slot per
// tile, so the window keeps only the other slots. The fourth run is mm32 (below) with a panel base, the fifth the cases
// with a panel base in the file, the sixth mm32 with a panel that overlaps the slot windows. The refusals of the slot
// numbering are in rejections.mlir.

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

// -----

// A block with BK = 64 (Triton 3.9.0 TTIR, debug locations dropped; BM = BN = 32, K = 256):
//   @triton.jit
//   def mm_block(A, Bm, C, BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
//       m = tl.arange(0, BM); n = tl.arange(0, BN); k = tl.arange(0, BK)
//       a = A + m[:, None] * K + k[None, :]
//       b = Bm + k[:, None] * BN + n[None, :]
//       acc = tl.zeros((BM, BN), tl.float32)
//       for _ in range(0, K // BK):
//           acc = tl.dot(tl.load(a), tl.load(b), acc)
//           a += BK
//           b += BK * BN
//       tl.store(C + m[:, None] * BN + n[None, :], acc.to(tl.bfloat16))
// Pass 4 splits each BK block into BK / 32 = 2 K32 tiles and pass 6 numbers A's two tiles, then W's, so over the 8 K32 steps
// A reads slots 0, 1, 4, 5, ... and W 2, 3, 6, 7, ...: a period of 2 steps and a step of 4 slots. One loop of 4
// iterations runs 2 K32 steps each (two DMA loads per step), and one carried offset (4 slots = 8192 bytes) serves both.
// BLOCK-LABEL: func.func @mm_block_bk64
// BLOCK: %[[COUNT:.*]] = arith.constant 4 : i32
// BLOCK: arith.cmpi ult, {{.*}}, %[[COUNT]] : i32
// BLOCK: ^bb2(
// BLOCK: arith.constant -1879048192 : i32
// BLOCK: "atlas.virtual_dma_load_fp8"
// BLOCK: arith.constant -1879044096 : i32
// BLOCK: "atlas.virtual_dma_load_fp8"
// BLOCK: "atlas.virtual_mxu_readout_bf16"
// BLOCK: arith.constant -1879046144 : i32
// BLOCK: "atlas.virtual_dma_load_fp8"
// BLOCK: arith.constant -1879042048 : i32
// BLOCK: "atlas.virtual_dma_load_fp8"
// BLOCK: "atlas.virtual_mxu_readout_bf16"
// BLOCK-NOT: "atlas.virtual_dma_load_fp8"
// BLOCK: arith.constant 8192 : i32
// BLOCK: cf.br ^bb1
// BLOCK: ^bb3(
module attributes {ttatlas.keep_k_loop = true} {
  tt.func public @mm_block_bk64(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32>
    %cst_1 = arith.constant dense<2048> : tensor<64x32xi32>
    %cst_2 = arith.constant dense<64> : tensor<32x64xi32>
    %cst_3 = arith.constant dense<32> : tensor<64x1xi32>
    %cst_4 = arith.constant dense<256> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = arith.muli %2, %cst_4 : tensor<32x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %7 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x64x!tt.ptr<f8E4M3FN>>
    %8 = tt.broadcast %6 : tensor<1x64xi32> -> tensor<32x64xi32>
    %9 = tt.addptr %7, %8 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
    %10 = tt.expand_dims %1 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %11 = arith.muli %10, %cst_3 : tensor<64x1xi32>
    %12 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
    %13 = tt.addptr %12, %11 : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
    %14 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %15 = tt.broadcast %13 : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x32x!tt.ptr<f8E4M3FN>>
    %16 = tt.broadcast %14 : tensor<1x32xi32> -> tensor<64x32xi32>
    %17 = tt.addptr %15, %16 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
    %18:3 = scf.for %arg3 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg4 = %9, %arg5 = %17, %arg6 = %cst) -> (tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>)  : i32 {
      %26 = tt.load %arg4 : tensor<32x64x!tt.ptr<f8E4M3FN>>
      %27 = tt.load %arg5 : tensor<64x32x!tt.ptr<f8E4M3FN>>
      %28 = tt.dot %26, %27, %arg6 : tensor<32x64xf8E4M3FN> * tensor<64x32xf8E4M3FN> -> tensor<32x32xf32>
      %29 = tt.addptr %arg4, %cst_2 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
      %30 = tt.addptr %arg5, %cst_1 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
      scf.yield %29, %30, %28 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>
    }
    %19 = arith.muli %2, %cst_0 : tensor<32x1xi32>
    %20 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %21 = tt.addptr %20, %19 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %22 = tt.broadcast %21 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %23 = tt.broadcast %14 : tensor<1x32xi32> -> tensor<32x32xi32>
    %24 = tt.addptr %22, %23 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %25 = arith.truncf %18#2 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.store %24, %25 : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
// -----

// The same BK = 64 block with a panel: the panel stores tile k of each stream at start + k KiB whatever its slot was, so
// the loop needs no period: 8 iterations of one K32 step, one load per stream, and the offset advances 1 KiB.
// SHARED-LABEL: func.func @mm_block_bk64_panel
// SHARED-SAME: \22panel_bytes\22:16384},\22inputs\22:[]
// SHARED-NOT: "atlas.virtual_input_fp8"
// SHARED: arith.constant 8 : i32
// SHARED: arith.constant -1610612736 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610604544 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED-NOT: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant 1024 : i32
// SHARED: cf.br ^bb1
module attributes {ttatlas.keep_k_loop = true, ttatlas.panel_dram_base = 2684354560 : i64} {
  tt.func public @mm_block_bk64_panel(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32>
    %cst_1 = arith.constant dense<2048> : tensor<64x32xi32>
    %cst_2 = arith.constant dense<64> : tensor<32x64xi32>
    %cst_3 = arith.constant dense<32> : tensor<64x1xi32>
    %cst_4 = arith.constant dense<256> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = arith.muli %2, %cst_4 : tensor<32x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %7 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x64x!tt.ptr<f8E4M3FN>>
    %8 = tt.broadcast %6 : tensor<1x64xi32> -> tensor<32x64xi32>
    %9 = tt.addptr %7, %8 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
    %10 = tt.expand_dims %1 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %11 = arith.muli %10, %cst_3 : tensor<64x1xi32>
    %12 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
    %13 = tt.addptr %12, %11 : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
    %14 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %15 = tt.broadcast %13 : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x32x!tt.ptr<f8E4M3FN>>
    %16 = tt.broadcast %14 : tensor<1x32xi32> -> tensor<64x32xi32>
    %17 = tt.addptr %15, %16 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
    %18:3 = scf.for %arg3 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg4 = %9, %arg5 = %17, %arg6 = %cst) -> (tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>)  : i32 {
      %26 = tt.load %arg4 : tensor<32x64x!tt.ptr<f8E4M3FN>>
      %27 = tt.load %arg5 : tensor<64x32x!tt.ptr<f8E4M3FN>>
      %28 = tt.dot %26, %27, %arg6 : tensor<32x64xf8E4M3FN> * tensor<64x32xf8E4M3FN> -> tensor<32x32xf32>
      %29 = tt.addptr %arg4, %cst_2 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
      %30 = tt.addptr %arg5, %cst_1 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
      scf.yield %29, %30, %28 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>
    }
    %19 = arith.muli %2, %cst_0 : tensor<32x1xi32>
    %20 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %21 = tt.addptr %20, %19 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %22 = tt.broadcast %21 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %23 = tt.broadcast %14 : tensor<1x32xi32> -> tensor<32x32xi32>
    %24 = tt.addptr %22, %23 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %25 = arith.truncf %18#2 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.store %24, %25 : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
// -----

// A window and a panel with BK = 64: the K chain starts from a bias (K = 256), which stays input slot 0 of the window;
// the A and W tiles move to the panel (8 iterations of one K32 step).
//   @triton.jit
//   def bias_seeded(A, Bm, Bias, C, K: tl.constexpr, BK: tl.constexpr):
//       r = tl.arange(0, 32); k = tl.arange(0, BK)
//       a = A + r[:, None] * K + k[None, :]
//       b = Bm + k[:, None] * 32 + r[None, :]
//       acc = tl.broadcast_to(tl.load(Bias + r).to(tl.float32)[None, :], (32, 32))
//       for _ in range(0, K // BK):
//           acc = tl.dot(tl.load(a), tl.load(b), acc)
//           a += BK
//           b += BK * 32
//       tl.store(C + r[:, None] * 32 + r[None, :], acc.to(tl.bfloat16))
// SHARED-LABEL: func.func @bias_seeded_bk64
// SHARED-SAME: \22index\22:0
// SHARED-SAME: \22role\22:\22bias_bf16\22
// SHARED-NOT: \22index\22:1
// SHARED: "atlas.virtual_input_bf16"(%{{.*}}) <{index = 0 : i32}>
// SHARED-NOT: "atlas.virtual_input
// SHARED: arith.constant -1610612736 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610604544 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED-NOT: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant 1024 : i32
// SHARED: cf.br ^bb1
module attributes {ttatlas.keep_k_loop = true, ttatlas.panel_dram_base = 2684354560 : i64} {
  tt.func public @bias_seeded_bk64(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %cst_0 = arith.constant dense<2048> : tensor<64x32xi32>
    %cst_1 = arith.constant dense<64> : tensor<32x64xi32>
    %cst_2 = arith.constant dense<32> : tensor<64x1xi32>
    %cst_3 = arith.constant dense<256> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = arith.muli %2, %cst_3 : tensor<32x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %7 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x64x!tt.ptr<f8E4M3FN>>
    %8 = tt.broadcast %6 : tensor<1x64xi32> -> tensor<32x64xi32>
    %9 = tt.addptr %7, %8 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
    %10 = tt.expand_dims %1 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %11 = arith.muli %10, %cst_2 : tensor<64x1xi32>
    %12 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
    %13 = tt.addptr %12, %11 : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
    %14 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %15 = tt.broadcast %13 : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x32x!tt.ptr<f8E4M3FN>>
    %16 = tt.broadcast %14 : tensor<1x32xi32> -> tensor<64x32xi32>
    %17 = tt.addptr %15, %16 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
    %18 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %19 = tt.addptr %18, %0 : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %20 = tt.load %19 : tensor<32x!tt.ptr<bf16>>
    %21 = arith.extf %20 : tensor<32xbf16> to tensor<32xf32>
    %22 = tt.expand_dims %21 {axis = 0 : i32} : tensor<32xf32> -> tensor<1x32xf32>
    %23 = tt.broadcast %22 : tensor<1x32xf32> -> tensor<32x32xf32>
    %24:3 = scf.for %arg4 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg5 = %9, %arg6 = %17, %arg7 = %23) -> (tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>)  : i32 {
      %32 = tt.load %arg5 : tensor<32x64x!tt.ptr<f8E4M3FN>>
      %33 = tt.load %arg6 : tensor<64x32x!tt.ptr<f8E4M3FN>>
      %34 = tt.dot %32, %33, %arg7 : tensor<32x64xf8E4M3FN> * tensor<64x32xf8E4M3FN> -> tensor<32x32xf32>
      %35 = tt.addptr %arg5, %cst_1 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
      %36 = tt.addptr %arg6, %cst_0 : tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<64x32xi32>
      scf.yield %35, %36, %34 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xf32>
    }
    %25 = arith.muli %2, %cst : tensor<32x1xi32>
    %26 = tt.splat %arg3 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %27 = tt.addptr %26, %25 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %28 = tt.broadcast %27 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %29 = tt.broadcast %14 : tensor<1x32xi32> -> tensor<32x32xi32>
    %30 = tt.addptr %28, %29 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %31 = arith.truncf %24#2 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.store %30, %31 : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
// -----

// The most tiles one loop carries (kMaxLoopTiles = 28) with BK = 128 and a panel: a 128x256 block (BM = 128, BN = 256,
// K = 256) is 4 x 8 output tiles, so the first loop takes 28 and a second loop the other 4. The panel stores tile k of each
// stream at start + k KiB whatever its slot was, so the body is one K32 step as for BK = 32: one load per stream (4 A and
// 8 W) per iteration, 8 iterations. The kernel is mm_block above with BK = 128.
// SHARED-LABEL: func.func @mm_block_bk128_panel
// SHARED: cf.br ^bb1({{.*}} : !atlas.virtual_state, i32, i32, !atlas.virtual_bf16, {{.*}}!atlas.virtual_bf16)
// SHARED: %[[COUNT:.*]] = arith.constant 8 : i32
// SHARED: cf.cond_br
// SHARED: ^bb2(
// SHARED-COUNT-12: "atlas.virtual_dma_load_fp8"
// SHARED-NOT: "atlas.virtual_dma_load_fp8"
// SHARED: cf.br ^bb1
module attributes {ttatlas.keep_k_loop = true, ttatlas.panel_dram_base = 2684354560 : i64} {
  tt.func public @mm_block_bk128_panel(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32>
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<32768> : tensor<128x256xi32>
    %cst_1 = arith.constant dense<128> : tensor<128x128xi32>
    %cst_2 = arith.constant dense<256> : tensor<128x1xi32>
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %3 = arith.muli %2, %cst_2 : tensor<128x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<128x1x!tt.ptr<f8E4M3FN>>
    %5 = tt.addptr %4, %3 : tensor<128x1x!tt.ptr<f8E4M3FN>>, tensor<128x1xi32>
    %6 = tt.expand_dims %0 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %7 = tt.broadcast %5 : tensor<128x1x!tt.ptr<f8E4M3FN>> -> tensor<128x128x!tt.ptr<f8E4M3FN>>
    %8 = tt.broadcast %6 : tensor<1x128xi32> -> tensor<128x128xi32>
    %9 = tt.addptr %7, %8 : tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<128x128xi32>
    %10 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<128x1x!tt.ptr<f8E4M3FN>>
    %11 = tt.addptr %10, %3 : tensor<128x1x!tt.ptr<f8E4M3FN>>, tensor<128x1xi32>
    %12 = tt.expand_dims %1 {axis = 0 : i32} : tensor<256xi32> -> tensor<1x256xi32>
    %13 = tt.broadcast %11 : tensor<128x1x!tt.ptr<f8E4M3FN>> -> tensor<128x256x!tt.ptr<f8E4M3FN>>
    %14 = tt.broadcast %12 : tensor<1x256xi32> -> tensor<128x256xi32>
    %15 = tt.addptr %13, %14 : tensor<128x256x!tt.ptr<f8E4M3FN>>, tensor<128x256xi32>
    %16:3 = scf.for %arg3 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg4 = %9, %arg5 = %15, %arg6 = %cst) -> (tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<128x256x!tt.ptr<f8E4M3FN>>, tensor<128x256xf32>)  : i32 {
      %22 = tt.load %arg4 : tensor<128x128x!tt.ptr<f8E4M3FN>>
      %23 = tt.load %arg5 : tensor<128x256x!tt.ptr<f8E4M3FN>>
      %24 = tt.dot %22, %23, %arg6 : tensor<128x128xf8E4M3FN> * tensor<128x256xf8E4M3FN> -> tensor<128x256xf32>
      %25 = tt.addptr %arg4, %cst_1 : tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<128x128xi32>
      %26 = tt.addptr %arg5, %cst_0 : tensor<128x256x!tt.ptr<f8E4M3FN>>, tensor<128x256xi32>
      scf.yield %25, %26, %24 : tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<128x256x!tt.ptr<f8E4M3FN>>, tensor<128x256xf32>
    }
    %17 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<128x1x!tt.ptr<bf16>>
    %18 = tt.addptr %17, %3 : tensor<128x1x!tt.ptr<bf16>>, tensor<128x1xi32>
    %19 = tt.broadcast %18 : tensor<128x1x!tt.ptr<bf16>> -> tensor<128x256x!tt.ptr<bf16>>
    %20 = tt.addptr %19, %14 : tensor<128x256x!tt.ptr<bf16>>, tensor<128x256xi32>
    %21 = arith.truncf %16#2 : tensor<128x256xf32> to tensor<128x256xbf16>
    tt.store %20, %21 : tensor<128x256x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// A 64x128 block (BM = 64, BN = 128, K = 256) at BK = 128 without a panel: each iteration runs 4 K32 steps and loads 6
// streams (2 A and 4 W) in each, 24 addresses, more than atlas-mlir's 16 (kMaxLoopAddresses), so the loop is refused by
// name.
// REFUSE: error: atlas: unsupported linalg.matmul: keep_k_loop: the loop needs 24 address registers (K32 steps per iteration x operand tiles) and atlas-mlir has 16; set panel_dram_base, or use BK=32 or a smaller block
module attributes {ttatlas.keep_k_loop = true} {
  tt.func public @mm_block_bk128_window(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32>
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<128> : tensor<64x1xi32>
    %cst_1 = arith.constant dense<16384> : tensor<128x128xi32>
    %cst_2 = arith.constant dense<128> : tensor<64x128xi32>
    %cst_3 = arith.constant dense<128> : tensor<128x1xi32>
    %cst_4 = arith.constant dense<256> : tensor<64x1xi32>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %3 = arith.muli %2, %cst_4 : tensor<64x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
    %5 = tt.addptr %4, %3 : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %7 = tt.broadcast %5 : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x128x!tt.ptr<f8E4M3FN>>
    %8 = tt.broadcast %6 : tensor<1x128xi32> -> tensor<64x128xi32>
    %9 = tt.addptr %7, %8 : tensor<64x128x!tt.ptr<f8E4M3FN>>, tensor<64x128xi32>
    %10 = tt.expand_dims %1 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %11 = arith.muli %10, %cst_3 : tensor<128x1xi32>
    %12 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<128x1x!tt.ptr<f8E4M3FN>>
    %13 = tt.addptr %12, %11 : tensor<128x1x!tt.ptr<f8E4M3FN>>, tensor<128x1xi32>
    %14 = tt.broadcast %13 : tensor<128x1x!tt.ptr<f8E4M3FN>> -> tensor<128x128x!tt.ptr<f8E4M3FN>>
    %15 = tt.broadcast %6 : tensor<1x128xi32> -> tensor<128x128xi32>
    %16 = tt.addptr %14, %15 : tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<128x128xi32>
    %17:3 = scf.for %arg3 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg4 = %9, %arg5 = %16, %arg6 = %cst) -> (tensor<64x128x!tt.ptr<f8E4M3FN>>, tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<64x128xf32>)  : i32 {
      %24 = tt.load %arg4 : tensor<64x128x!tt.ptr<f8E4M3FN>>
      %25 = tt.load %arg5 : tensor<128x128x!tt.ptr<f8E4M3FN>>
      %26 = tt.dot %24, %25, %arg6 : tensor<64x128xf8E4M3FN> * tensor<128x128xf8E4M3FN> -> tensor<64x128xf32>
      %27 = tt.addptr %arg4, %cst_2 : tensor<64x128x!tt.ptr<f8E4M3FN>>, tensor<64x128xi32>
      %28 = tt.addptr %arg5, %cst_1 : tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<128x128xi32>
      scf.yield %27, %28, %26 : tensor<64x128x!tt.ptr<f8E4M3FN>>, tensor<128x128x!tt.ptr<f8E4M3FN>>, tensor<64x128xf32>
    }
    %18 = arith.muli %2, %cst_0 : tensor<64x1xi32>
    %19 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<64x1x!tt.ptr<bf16>>
    %20 = tt.addptr %19, %18 : tensor<64x1x!tt.ptr<bf16>>, tensor<64x1xi32>
    %21 = tt.broadcast %20 : tensor<64x1x!tt.ptr<bf16>> -> tensor<64x128x!tt.ptr<bf16>>
    %22 = tt.addptr %21, %8 : tensor<64x128x!tt.ptr<bf16>>, tensor<64x128xi32>
    %23 = arith.truncf %17#2 : tensor<64x128xf32> to tensor<64x128xbf16>
    tt.store %22, %23 : tensor<64x128x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// A window and a panel together with BK = 64, so the window stream has a period of 2 (32x64 block, K = 256; Triton 3.9.0
// TTIR, debug locations dropped; the from-jit kernel mm_pinned):
//   @triton.jit
//   def mm_pinned(A, Bm, C, K: tl.constexpr, BK: tl.constexpr):
//       r = tl.arange(0, 32)
//       n = tl.arange(0, 64)
//       k = tl.arange(0, BK)
//       a = A + r[:, None] * K + k[None, :]
//       b = Bm + k[:, None] * 64 + n[None, :]
//       acc = tl.zeros((32, 64), tl.float32)
//       for _ in range(0, K // BK):
//           acc = tl.dot(tl.load(a), tl.load(b), acc)
//           a += BK
//           b += BK * 64
//       tl.store(C + r[:, None] * 96 + n[None, :], acc.to(tl.bfloat16))
//       one = tl.dot(tl.load(A + r[:, None] * K + r[None, :]), tl.load(Bm + r[:, None] * 64 + 32 + r[None, :]))
//       tl.store(C + r[:, None] * 96 + 64 + r[None, :], one.to(tl.bfloat16))
// The extra dot (one K32 step, so not a loop) reads A's first tile and the second weight's first tile, which pins the A
// stream and the second weight's stream to the window. The first weight's stream goes to the panel. Pass 6 numbers a BK
// block's tiles A, A, W0, W0, W1, W1; with W0 gone the window holds A at 0, 1, 4, 5, ... and W1 at 2, 3, 6, 7, ...
// (renumbered), a period of 2 and a step of 4 slots (8192 bytes). The panel stream steps 2 tiles (2048 bytes). Step j of
// the period loads A at slot j, W1 at slot 2 + j and W0 at panel + j KiB.
// SHARED-LABEL: func.func @mm_pinned
// SHARED: %[[COUNT:.*]] = arith.constant 4 : i32
// SHARED: arith.cmpi ult, {{.*}}, %[[COUNT]] : i32
// SHARED: ^bb2(
// SHARED: arith.constant -1879048192 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610612736 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1879044096 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1879046144 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1610611712 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant -1879042048 : i32
// SHARED: "atlas.virtual_dma_load_fp8"
// SHARED-NOT: "atlas.virtual_dma_load_fp8"
// SHARED: arith.constant 8192 : i32
// SHARED: arith.constant 2048 : i32
// SHARED: cf.br ^bb1
module attributes {ttatlas.keep_k_loop = true, ttatlas.panel_dram_base = 2684354560 : i64} {
  tt.func public @mm_pinned(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %cst_1 = arith.constant dense<32> : tensor<32x1xi32>
    %cst_2 = arith.constant dense<64> : tensor<32x1xi32>
    %cst_3 = arith.constant dense<96> : tensor<32x1xi32>
    %cst_4 = arith.constant dense<4096> : tensor<64x64xi32>
    %cst_5 = arith.constant dense<64> : tensor<32x64xi32>
    %cst_6 = arith.constant dense<64> : tensor<64x1xi32>
    %cst_7 = arith.constant dense<256> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %3 = arith.muli %2, %cst_7 : tensor<32x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %5 = tt.addptr %4, %3 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %7 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x64x!tt.ptr<f8E4M3FN>>
    %8 = tt.broadcast %6 : tensor<1x64xi32> -> tensor<32x64xi32>
    %9 = tt.addptr %7, %8 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
    %10 = tt.expand_dims %1 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %11 = arith.muli %10, %cst_6 : tensor<64x1xi32>
    %12 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<64x1x!tt.ptr<f8E4M3FN>>
    %13 = tt.addptr %12, %11 : tensor<64x1x!tt.ptr<f8E4M3FN>>, tensor<64x1xi32>
    %14 = tt.broadcast %13 : tensor<64x1x!tt.ptr<f8E4M3FN>> -> tensor<64x64x!tt.ptr<f8E4M3FN>>
    %15 = tt.broadcast %6 : tensor<1x64xi32> -> tensor<64x64xi32>
    %16 = tt.addptr %14, %15 : tensor<64x64x!tt.ptr<f8E4M3FN>>, tensor<64x64xi32>
    %17:3 = scf.for %arg3 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg4 = %9, %arg5 = %16, %arg6 = %cst) -> (tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xf32>)  : i32 {
      %41 = tt.load %arg4 : tensor<32x64x!tt.ptr<f8E4M3FN>>
      %42 = tt.load %arg5 : tensor<64x64x!tt.ptr<f8E4M3FN>>
      %43 = tt.dot %41, %42, %arg6 : tensor<32x64xf8E4M3FN> * tensor<64x64xf8E4M3FN> -> tensor<32x64xf32>
      %44 = tt.addptr %arg4, %cst_5 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xi32>
      %45 = tt.addptr %arg5, %cst_4 : tensor<64x64x!tt.ptr<f8E4M3FN>>, tensor<64x64xi32>
      scf.yield %44, %45, %43 : tensor<32x64x!tt.ptr<f8E4M3FN>>, tensor<64x64x!tt.ptr<f8E4M3FN>>, tensor<32x64xf32>
    }
    %18 = arith.muli %2, %cst_3 : tensor<32x1xi32>
    %19 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %20 = tt.addptr %19, %18 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %21 = tt.broadcast %20 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x64x!tt.ptr<bf16>>
    %22 = tt.addptr %21, %8 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi32>
    %23 = arith.truncf %17#2 : tensor<32x64xf32> to tensor<32x64xbf16>
    tt.store %22, %23 : tensor<32x64x!tt.ptr<bf16>>
    %24 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %25 = tt.broadcast %5 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %26 = tt.broadcast %24 : tensor<1x32xi32> -> tensor<32x32xi32>
    %27 = tt.addptr %25, %26 : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %28 = tt.load %27 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %29 = arith.muli %2, %cst_2 : tensor<32x1xi32>
    %30 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<32x1x!tt.ptr<f8E4M3FN>>
    %31 = tt.addptr %30, %29 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %32 = tt.addptr %31, %cst_1 : tensor<32x1x!tt.ptr<f8E4M3FN>>, tensor<32x1xi32>
    %33 = tt.broadcast %32 : tensor<32x1x!tt.ptr<f8E4M3FN>> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %34 = tt.addptr %33, %26 : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
    %35 = tt.load %34 : tensor<32x32x!tt.ptr<f8E4M3FN>>
    %36 = tt.dot %28, %35, %cst_0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %37 = tt.addptr %20, %cst_2 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %38 = tt.broadcast %37 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
    %39 = tt.addptr %38, %26 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %40 = arith.truncf %36 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.store %39, %40 : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
