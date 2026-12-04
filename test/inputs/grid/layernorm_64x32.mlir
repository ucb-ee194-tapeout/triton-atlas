// Test input: a stand-in for TorchInductor's TTIR for layer_norm over rows of a 64x32 BF16 tensor (grid 2, one program
// ID): Inductor's addressing kept, rsqrt removed (no lowering yet) and the rest rewritten into forms the pipeline takes, so
// the arithmetic is not a real layer norm. Gamma and beta don't move with the program ID.
module {
  tt.func public @triton_unk_fused_native_layer_norm_0(%in_ptr0: !tt.ptr<bf16>, %in_ptr1: !tt.ptr<bf16>, %in_ptr2: !tt.ptr<bf16>, %out_ptr3: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %xnumel: i32 {tt.divisibility = 16 : i32}, %r0_numel: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %tmp14 = arith.constant dense<9.99999974E-6> : tensor<32x1xf32>
    %cst = arith.constant dense<3.200000e+01> : tensor<32x1xf32>
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %xoffset = tt.get_program_id x : i32
    %xoffset_1 = arith.muli %xoffset, %c32_i32 : i32
    %xindex = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %xindex_2 = tt.expand_dims %xindex {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %xindex_3 = tt.splat %xoffset_1 : i32 -> tensor<32x1xi32>
    %xindex_4 = arith.addi %xindex_3, %xindex_2 : tensor<32x1xi32>
    %r0_index = tt.expand_dims %xindex {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %tmp0 = arith.muli %xindex_4, %cst_0 : tensor<32x1xi32>
    %tmp0_5 = tt.broadcast %r0_index : tensor<1x32xi32> -> tensor<32x32xi32>
    %tmp0_6 = tt.broadcast %tmp0 : tensor<32x1xi32> -> tensor<32x32xi32>
    %tmp0_7 = arith.addi %tmp0_5, %tmp0_6 : tensor<32x32xi32>
    %tmp0_8 = tt.splat %in_ptr0 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %tmp0_9 = tt.addptr %tmp0_8, %tmp0_7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %tmp0_10 = tt.load %tmp0_9 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<32x32x!tt.ptr<bf16>>
    %tmp17 = tt.splat %in_ptr1 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %tmp17_11 = tt.addptr %tmp17, %xindex : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %tmp17_12a = tt.load %tmp17_11 : tensor<32x!tt.ptr<bf16>>
    %tmp17_12 = tt.expand_dims %tmp17_12a {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
    %tmp20 = tt.splat %in_ptr2 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %tmp20_13 = tt.addptr %tmp20, %xindex : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %tmp20_14a = tt.load %tmp20_13 : tensor<32x!tt.ptr<bf16>>
    %tmp20_14 = tt.expand_dims %tmp20_14a {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
    %tmp1 = arith.extf %tmp0_10 : tensor<32x32xbf16> to tensor<32x32xf32>
    %tmp4 = "tt.reduce"(%tmp1) <{axis = 1 : i32}> ({
    ^bb0(%tmp4_22: f32, %tmp4_23: f32):
      %tmp4_24 = arith.addf %tmp4_22, %tmp4_23 : f32
      tt.reduce.return %tmp4_24 : f32
    }) : (tensor<32x32xf32>) -> tensor<32xf32>
    %tmp4_15 = tt.expand_dims %tmp4 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %cst32 = arith.constant dense<3.200000e+01> : tensor<32x32xf32>
    %eps32 = arith.constant dense<9.99999974E-6> : tensor<32x32xf32>
    %tmp6b = tt.broadcast %tmp4_15 : tensor<32x1xf32> -> tensor<32x32xf32>
    %tmp7 = arith.divf %tmp6b, %cst32 : tensor<32x32xf32>
    %tmp7_16 = arith.subf %tmp1, %tmp7 : tensor<32x32xf32>
    %tmp8 = arith.mulf %tmp7_16, %tmp7_16 : tensor<32x32xf32>
    %tmp11 = "tt.reduce"(%tmp8) <{axis = 1 : i32}> ({
    ^bb0(%tmp11_22: f32, %tmp11_23: f32):
      %tmp11_24 = arith.addf %tmp11_22, %tmp11_23 : f32
      tt.reduce.return %tmp11_24 : f32
    }) : (tensor<32x32xf32>) -> tensor<32xf32>
    %tmp11_17 = tt.expand_dims %tmp11 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %tmp12b = tt.broadcast %tmp11_17 : tensor<32x1xf32> -> tensor<32x32xf32>
    %tmp12 = arith.divf %tmp12b, %cst32 : tensor<32x32xf32>
    %tmp16 = arith.addf %tmp12, %eps32 : tensor<32x32xf32>
    %tmp16_19 = arith.mulf %tmp7_16, %tmp16 : tensor<32x32xf32>
    %tmp18 = arith.extf %tmp17_12 : tensor<1x32xbf16> to tensor<1x32xf32>
    %tmp19 = tt.broadcast %tmp18 : tensor<1x32xf32> -> tensor<32x32xf32>
    %tmp19_20 = arith.mulf %tmp16_19, %tmp19 : tensor<32x32xf32>
    %tmp21 = arith.extf %tmp20_14 : tensor<1x32xbf16> to tensor<1x32xf32>
    %tmp22 = tt.broadcast %tmp21 : tensor<1x32xf32> -> tensor<32x32xf32>
    %tmp22_21 = arith.addf %tmp19_20, %tmp22 : tensor<32x32xf32>
    %tmp23 = arith.truncf %tmp22_21 : tensor<32x32xf32> to tensor<32x32xbf16>
    %0 = tt.splat %out_ptr3 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %1 = tt.addptr %0, %tmp0_7 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %1, %tmp23 : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
