// RUN: triton-atlas-opt %s --ttatlas-gluon-pipeline | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#row = #ttg.slice<{dim = 1, parent = #blocked}>
#col = #ttg.slice<{dim = 0, parent = #blocked}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "atlas:virtual", "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @row_sum(%input: !tt.ptr<bf16>, %output: !tt.ptr<bf16>) {
    %rows = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #row>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #col>
    %row_grid = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi32, #row> -> tensor<64x1xi32, #blocked>
    %col_grid = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #col> -> tensor<1x16xi32, #blocked>
    %stride = arith.constant dense<16> : tensor<64x1xi32, #blocked>
    %row_offset = arith.muli %row_grid, %stride : tensor<64x1xi32, #blocked>
    %row_tiles = tt.broadcast %row_offset : tensor<64x1xi32, #blocked> -> tensor<64x16xi32, #blocked>
    %col_tiles = tt.broadcast %col_grid : tensor<1x16xi32, #blocked> -> tensor<64x16xi32, #blocked>
    %offset = arith.addi %row_tiles, %col_tiles : tensor<64x16xi32, #blocked>
    %in_base = tt.splat %input : !tt.ptr<bf16> -> tensor<64x16x!tt.ptr<bf16>, #blocked>
    %in_ptrs = tt.addptr %in_base, %offset : tensor<64x16x!tt.ptr<bf16>, #blocked>, tensor<64x16xi32, #blocked>
    %loaded = tt.load %in_ptrs : tensor<64x16x!tt.ptr<bf16>, #blocked>
    %values = arith.extf %loaded : tensor<64x16xbf16, #blocked> to tensor<64x16xf32, #blocked>
    %sum = tt.call @sum_rows(%values) : (tensor<64x16xf32, #blocked>) -> tensor<64xf32, #row>
    %scale = arith.constant dense<2.0> : tensor<64xf32, #row>
    %scaled = arith.mulf %sum, %scale : tensor<64xf32, #row>
    %result = arith.truncf %scaled : tensor<64xf32, #row> to tensor<64xbf16, #row>
    %out_base = tt.splat %output : !tt.ptr<bf16> -> tensor<64x!tt.ptr<bf16>, #row>
    %out_ptrs = tt.addptr %out_base, %rows : tensor<64x!tt.ptr<bf16>, #row>, tensor<64xi32, #row>
    tt.store %out_ptrs, %result : tensor<64x!tt.ptr<bf16>, #row>
    tt.return
  }

  tt.func private @sum_rows(%values: tensor<64x16xf32, #blocked>) -> tensor<64xf32, #row> {
    %sum = "tt.reduce"(%values) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %added = arith.addf %a, %b : f32
      tt.reduce.return %added : f32
    }) : (tensor<64x16xf32, #blocked>) -> tensor<64xf32, #row>
    tt.return %sum : tensor<64xf32, #row>
  }
}

// CHECK-LABEL: func.func @row_sum()
// CHECK-SAME: ttatlas.kernel
// CHECK-COUNT-2: "atlas.virtual_vpu_reduce"{{.*}}kind = "row_sum"
