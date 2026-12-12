"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<14xf32>, tensor<14xf32>, tensor<1x50x32xf32>) -> (tensor<1x50x14xf32>, tensor<1x50x14xf32>), arg_attrs = [{prov.arg_name = "b_mean", prov.arg_kind = "buffer", prov.arg_target = "mean"}, {prov.arg_name = "b_std", prov.arg_kind = "buffer", prov.arg_target = "std"}, {prov.arg_name = "flow", prov.arg_kind = "input"}]}> ({
  ^bb0(%0: tensor<14xf32>, %1: tensor<14xf32>, %2: tensor<1x50x32xf32>):
    %3 = "tensor.extract_slice"(%2) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 50, 14>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_0", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.original_sites = ["slice_1"], prov.aten = "aten.slice.Tensor", prov.orig_dtype = "float32"} : (tensor<1x50x32xf32>) -> tensor<1x50x14xf32>
    %4 = "tensor.empty"() {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x50x14xf32>
    %5 = "linalg.generic"(%3, %1, %4) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%6: f32, %7: f32, %8: f32):
      %9 = "arith.mulf"(%6, %7) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%9) : (f32) -> ()
    }) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x50x14xf32>, tensor<14xf32>, tensor<1x50x14xf32>) -> tensor<1x50x14xf32>
    %10 = "tensor.empty"() {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x50x14xf32>
    %11 = "linalg.generic"(%5, %0, %10) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%12: f32, %13: f32, %14: f32):
      %15 = "arith.addf"(%12, %13) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%15) : (f32) -> ()
    }) {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x50x14xf32>, tensor<14xf32>, tensor<1x50x14xf32>) -> tensor<1x50x14xf32>
    "func.return"(%3, %11) : (tensor<1x50x14xf32>, tensor<1x50x14xf32>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()