// Test input: TorchInductor's TTIR for x + y on 64x64 BF16 tensors (torch.compile, XBLOCK = 1024), as Inductor emits it:
// grid 4, the program ID scales the flat offset by 1024.
module {
  tt.func public @triton_unk_fused_add_0(%in_ptr0: !tt.ptr<bf16>, %out_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %xnumel: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %xoffset = arith.constant 1024 : i32
    %xoffset_0 = tt.get_program_id x : i32
    %xoffset_1 = arith.muli %xoffset_0, %xoffset : i32
    %xindex = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %xindex_2 = tt.splat %xoffset_1 : i32 -> tensor<1024xi32>
    %xindex_3 = arith.addi %xindex_2, %xindex : tensor<1024xi32>
    %tmp0 = tt.splat %in_ptr0 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %tmp0_4 = tt.addptr %tmp0, %xindex_3 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %tmp0_5 = tt.load %tmp0_4 : tensor<1024x!tt.ptr<bf16>>
    %tmp0_6 = arith.extf %tmp0_5 : tensor<1024xbf16> to tensor<1024xf32>
    %tmp1 = arith.addf %tmp0_6, %tmp0_6 : tensor<1024xf32>
    %0 = tt.splat %out_ptr0 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %1 = tt.addptr %0, %xindex_3 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %2 = arith.truncf %tmp1 : tensor<1024xf32> to tensor<1024xbf16>
    tt.store %1, %2 : tensor<1024x!tt.ptr<bf16>>
    tt.return
  }
}
