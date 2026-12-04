// RUN: triton-atlas-opt %s --split-input-file --ttatlas-normalize --ttatlas-verify-contract=stage=2 | FileCheck %s

// Unit dimensions in the kernels Inductor writes: rank-3 pointer trees with a reshape after the load, a bias loaded
// as tensor<1x32x1>, a tile stored as tensor<32x32x1>, and element-wise ops on a 32x1 value before its broadcast.
// Pass 2 moves the unit dimensions out of the loads and stores, and the stage-2 contract check finds no tt.reshape
// left. Each rewrite only moves size-1 dimensions or an element-wise op past a broadcast, so the values are the same.

// A tile loaded as tensor<32x1x32> and reshaped to 32x32: the load is 32x32 and the reshape is gone.
// CHECK-LABEL: tt.func @reshape_after_load
// CHECK: tt.load %{{.*}} : tensor<32x32x!tt.ptr<bf16>>
// CHECK-NOT: tt.reshape
tt.func @reshape_after_load(%p: !tt.ptr<bf16>, %q: !tt.ptr<bf16>) {
  %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %row = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %row3 = tt.expand_dims %row {axis = 2 : i32} : tensor<32x1xi32> -> tensor<32x1x1xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %col3 = tt.expand_dims %col {axis = 1 : i32} : tensor<1x32xi32> -> tensor<1x1x32xi32>
  %w = arith.constant dense<32> : tensor<32x1x1xi32>
  %rw = arith.muli %row3, %w : tensor<32x1x1xi32>
  %rb = tt.broadcast %rw : tensor<32x1x1xi32> -> tensor<32x1x32xi32>
  %cb = tt.broadcast %col3 : tensor<1x1x32xi32> -> tensor<32x1x32xi32>
  %off = arith.addi %rb, %cb : tensor<32x1x32xi32>
  %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<32x1x32x!tt.ptr<bf16>>
  %pa = tt.addptr %ps, %off : tensor<32x1x32x!tt.ptr<bf16>>, tensor<32x1x32xi32>
  %x = tt.load %pa : tensor<32x1x32x!tt.ptr<bf16>>
  %y = tt.reshape %x : tensor<32x1x32xbf16> -> tensor<32x32xbf16>
  %qs = tt.splat %q : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
  %rb2 = tt.broadcast %row : tensor<32x1xi32> -> tensor<32x32xi32>
  %qa = tt.addptr %qs, %rb2 : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
  tt.store %qa, %y : tensor<32x32x!tt.ptr<bf16>>
  tt.return
}

// -----

// A bias loaded as tensor<1x32x1> becomes a 32-long load, then expand_dims, cast and broadcast; the epilogue on the
// 32x32x1 dot result and its store drop the last dimension.
// CHECK-LABEL: tt.func @bias_and_epilogue
// CHECK: %[[BIAS:.*]] = tt.load %{{.*}} : tensor<32x!tt.ptr<bf16>>
// CHECK: %[[ROW:.*]] = tt.expand_dims %[[BIAS]] {axis = 0 : i32} : tensor<32xbf16> -> tensor<1x32xbf16>
// CHECK-NEXT: %[[WIDE:.*]] = arith.extf %[[ROW]] : tensor<1x32xbf16> to tensor<1x32xf32>
// CHECK-NEXT: %[[FULL:.*]] = tt.broadcast %[[WIDE]] : tensor<1x32xf32> -> tensor<32x32xf32>
// CHECK-NEXT: %[[SUM:.*]] = arith.addf %[[FULL]], %arg2 : tensor<32x32xf32>
// CHECK: tt.store %{{.*}}, %{{.*}} : tensor<32x32x!tt.ptr<bf16>>
// CHECK-NOT: tt.reshape
// CHECK-NOT: x1x
tt.func @bias_and_epilogue(%b: !tt.ptr<bf16>, %o: !tt.ptr<bf16>, %acc: tensor<32x32xf32>) {
  %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %col3 = tt.expand_dims %col {axis = 2 : i32} : tensor<1x32xi32> -> tensor<1x32x1xi32>
  %bs = tt.splat %b : !tt.ptr<bf16> -> tensor<1x32x1x!tt.ptr<bf16>>
  %ba = tt.addptr %bs, %col3 : tensor<1x32x1x!tt.ptr<bf16>>, tensor<1x32x1xi32>
  %bias = tt.load %ba : tensor<1x32x1x!tt.ptr<bf16>>
  %wide = arith.extf %bias : tensor<1x32x1xbf16> to tensor<1x32x1xf32>
  %full = tt.broadcast %wide : tensor<1x32x1xf32> -> tensor<32x32x1xf32>
  %acc3 = tt.expand_dims %acc {axis = 2 : i32} : tensor<32x32xf32> -> tensor<32x32x1xf32>
  %sum = arith.addf %full, %acc3 : tensor<32x32x1xf32>
  %out = arith.truncf %sum : tensor<32x32x1xf32> to tensor<32x32x1xbf16>
  %row = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %row3 = tt.expand_dims %row {axis = 2 : i32} : tensor<32x1xi32> -> tensor<32x1x1xi32>
  %os = tt.splat %o : !tt.ptr<bf16> -> tensor<32x32x1x!tt.ptr<bf16>>
  %rb = tt.broadcast %row3 : tensor<32x1x1xi32> -> tensor<32x32x1xi32>
  %oa = tt.addptr %os, %rb : tensor<32x32x1x!tt.ptr<bf16>>, tensor<32x32x1xi32>
  tt.store %oa, %out : tensor<32x32x1x!tt.ptr<bf16>>
  tt.return
}

// -----

// Element-wise ops on a 32x1 row statistic move after its broadcast, onto 32x32.
// CHECK-LABEL: tt.func @scale_after_broadcast
// CHECK: %[[FULL:.*]] = tt.broadcast %arg0 : tensor<32x1xf32> -> tensor<32x32xf32>
// CHECK: %[[MEAN:.*]] = arith.divf %[[FULL]], %{{.*}} : tensor<32x32xf32>
// CHECK: arith.addf %[[MEAN]], %{{.*}} : tensor<32x32xf32>
// CHECK-NOT: x1xf32>
tt.func @scale_after_broadcast(%sum: tensor<32x1xf32>) -> tensor<32x32xf32> {
  %n = arith.constant dense<32.0> : tensor<32x1xf32>
  %eps = arith.constant dense<1.0e-5> : tensor<32x1xf32>
  %mean = arith.divf %sum, %n : tensor<32x1xf32>
  %shifted = arith.addf %mean, %eps : tensor<32x1xf32>
  %full = tt.broadcast %shifted : tensor<32x1xf32> -> tensor<32x32xf32>
  tt.return %full : tensor<32x32xf32>
}

// -----

// A masked load with `other` and a masked store keep their attributes and operands through the squeeze.
// CHECK-LABEL: tt.func @masked
// CHECK: %[[LOAD:.*]] = tt.load %{{.*}}, %{{.*}}, %{{.*}} {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_last>} : tensor<32x!tt.ptr<bf16>>
// CHECK: tt.store %{{.*}}, %{{.*}}, %{{.*}} {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_last>} : tensor<32x32x!tt.ptr<bf16>>
tt.func @masked(%p: !tt.ptr<bf16>, %q: !tt.ptr<bf16>, %n: tensor<32x32xbf16>) {
  %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %bound = arith.constant dense<20> : tensor<1x32xi32>
  %mask = arith.cmpi slt, %col, %bound : tensor<1x32xi32>
  %zero = arith.constant dense<0.000000e+00> : tensor<1x32xbf16>
  %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<1x32x!tt.ptr<bf16>>
  %pa = tt.addptr %ps, %col : tensor<1x32x!tt.ptr<bf16>>, tensor<1x32xi32>
  %x = tt.load %pa, %mask, %zero {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>>
  %xb = tt.broadcast %x : tensor<1x32xbf16> -> tensor<32x32xbf16>
  %sum = arith.addf %xb, %n : tensor<32x32xbf16>
  %row = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %rb = tt.broadcast %row : tensor<32x1xi32> -> tensor<32x32xi32>
  %b32 = arith.constant dense<20> : tensor<32x32xi32>
  %sm = arith.cmpi slt, %rb, %b32 : tensor<32x32xi32>
  %sm3 = tt.expand_dims %sm {axis = 2 : i32} : tensor<32x32xi1> -> tensor<32x32x1xi1>
  %sum3 = tt.expand_dims %sum {axis = 2 : i32} : tensor<32x32xbf16> -> tensor<32x32x1xbf16>
  %qs = tt.splat %q : !tt.ptr<bf16> -> tensor<32x32x1x!tt.ptr<bf16>>
  %rb3 = tt.expand_dims %rb {axis = 2 : i32} : tensor<32x32xi32> -> tensor<32x32x1xi32>
  %qa = tt.addptr %qs, %rb3 : tensor<32x32x1x!tt.ptr<bf16>>, tensor<32x32x1xi32>
  tt.store %qa, %sum3, %sm3 {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_last>} : tensor<32x32x1x!tt.ptr<bf16>>
  tt.return
}

// -----

// Left as written: a 1x1 load (nothing else to keep), a store whose squeezed shape would be 1-D, and an element-wise
// op that has another user, or that is a cast or a compare, so it does not move past its broadcast.
// CHECK-LABEL: tt.func @left_alone
// CHECK: tt.load %{{.*}} : tensor<1x1x!tt.ptr<bf16>>
// CHECK: tt.store %{{.*}}, %{{.*}} : tensor<32x1x!tt.ptr<bf16>>
// CHECK: %[[SHARED:.*]] = arith.addf %arg2, %arg2 : tensor<32x1xf32>
// CHECK: tt.broadcast %[[SHARED]] : tensor<32x1xf32> -> tensor<32x32xf32>
// CHECK: %[[WIDE:.*]] = arith.extf %arg3 : tensor<32x1xbf16> to tensor<32x1xf32>
// CHECK: tt.broadcast %[[WIDE]] : tensor<32x1xf32> -> tensor<32x32xf32>
// CHECK: %[[LT:.*]] = arith.cmpi slt, %arg4, %arg5 : tensor<32x1xi32>
// CHECK: tt.broadcast %[[LT]] : tensor<32x1xi1> -> tensor<32x32xi1>
tt.func @left_alone(%p: tensor<1x1x!tt.ptr<bf16>>, %q: tensor<32x1x!tt.ptr<bf16>>, %a: tensor<32x1xf32>,
                    %h: tensor<32x1xbf16>, %i: tensor<32x1xi32>, %j: tensor<32x1xi32>, %v: tensor<32x1xbf16>)
    -> (tensor<1x1xbf16>, tensor<32x32xf32>, tensor<32x1xf32>, tensor<32x32xf32>, tensor<32x32xi1>) {
  %one = tt.load %p : tensor<1x1x!tt.ptr<bf16>>
  tt.store %q, %v : tensor<32x1x!tt.ptr<bf16>>
  %twice = arith.addf %a, %a : tensor<32x1xf32>
  %big = tt.broadcast %twice : tensor<32x1xf32> -> tensor<32x32xf32>
  %wide = arith.extf %h : tensor<32x1xbf16> to tensor<32x1xf32>
  %wideb = tt.broadcast %wide : tensor<32x1xf32> -> tensor<32x32xf32>
  %lt = arith.cmpi slt, %i, %j : tensor<32x1xi32>
  %ltb = tt.broadcast %lt : tensor<32x1xi1> -> tensor<32x32xi1>
  tt.return %one, %big, %twice, %wideb, %ltb : tensor<1x1xbf16>, tensor<32x32xf32>, tensor<32x1xf32>, tensor<32x32xf32>, tensor<32x32xi1>
}
