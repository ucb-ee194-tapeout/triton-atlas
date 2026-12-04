// Test input: TorchInductor's TTIR for softmax over rows of a 64x32 BF16 tensor (grid 2, one program ID). Edited where the
// pipeline lacks a form: exp as math.exp, the F32 scratch buffer as BF16, and its store-then-load round trip removed.
module {
  tt.func public @triton_unk_fused__softmax_0(%in_ptr0: !tt.ptr<bf16>, %out_ptr1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %out_ptr3: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %xnumel: i32 {tt.divisibility = 16 : i32}, %r0_numel: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %_tmp10 = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %xoffset = tt.get_program_id x : i32
    %xoffset_0 = arith.muli %xoffset, %c32_i32 : i32
    %xindex = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %xindex_1 = tt.expand_dims %xindex {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %xindex_2 = tt.splat %xoffset_0 : i32 -> tensor<32x1xi32>
    %xindex_3 = arith.addi %xindex_2, %xindex_1 : tensor<32x1xi32>
    %r0_base = tt.expand_dims %xindex {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %tmp0 = arith.muli %xindex_3, %cst : tensor<32x1xi32>
    %tmp0_4 = tt.broadcast %r0_base : tensor<1x32xi32> -> tensor<32x32xi32>
    %tmp0_5 = tt.broadcast %tmp0 : tensor<32x1xi32> -> tensor<32x32xi32>
    %tmp0_6 = arith.addi %tmp0_4, %tmp0_5 : tensor<32x32xi32>
    %tmp0_7 = tt.splat %in_ptr0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %tmp0_8 = tt.addptr %tmp0_7, %tmp0_6 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %tmp0_9 = tt.load %tmp0_8 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<32x32x!tt.ptr<bf16>>
    %tmp0_10 = arith.extf %tmp0_9 : tensor<32x32xbf16> to tensor<32x32xf32>
    %tmp3 = "tt.reduce"(%tmp0_10) <{axis = 1 : i32}> ({
    ^bb0(%tmp3_16: f32, %tmp3_17: f32):
      %tmp3_18 = arith.maximumf %tmp3_16, %tmp3_17 : f32
      tt.reduce.return %tmp3_18 : f32
    }) : (tensor<32x32xf32>) -> tensor<32xf32>
    %tmp3_11 = tt.expand_dims %tmp3 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %tmp5 = tt.load %tmp0_8 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<32x32x!tt.ptr<bf16>>
    %tmp5_12 = arith.extf %tmp5 : tensor<32x32xbf16> to tensor<32x32xf32>
    %tmp7 = tt.broadcast %tmp3_11 : tensor<32x1xf32> -> tensor<32x32xf32>
    %tmp7_13 = arith.subf %tmp5_12, %tmp7 : tensor<32x32xf32>
    %tmp8 = math.exp %tmp7_13 : tensor<32x32xf32>
    %tmp11 = arith.addf %tmp8, %_tmp10 : tensor<32x32xf32>
    %0 = tt.splat %out_ptr1 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %1 = tt.addptr %0, %tmp0_6 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %tmp8b = arith.truncf %tmp8 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.store %1, %tmp8b : tensor<32x32x!tt.ptr<bf16>>
    %tmp10 = "tt.reduce"(%tmp11) <{axis = 1 : i32}> ({
    ^bb0(%tmp10_16: f32, %tmp10_17: f32):
      %tmp10_18 = arith.addf %tmp10_16, %tmp10_17 : f32
      tt.reduce.return %tmp10_18 : f32
    }) : (tensor<32x32xf32>) -> tensor<32xf32>
    %tmp10_14 = tt.expand_dims %tmp10 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %tmp13 = tt.broadcast %tmp10_14 : tensor<32x1xf32> -> tensor<32x32xf32>
    %tmp13_15 = arith.divf %tmp8, %tmp13 : tensor<32x32xf32>
    %2 = tt.splat %out_ptr3 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %3 = tt.addptr %2, %tmp0_6 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %4 = arith.truncf %tmp13_15 : tensor<32x32xf32> to tensor<32x32xbf16>
    tt.store %3, %4 : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
