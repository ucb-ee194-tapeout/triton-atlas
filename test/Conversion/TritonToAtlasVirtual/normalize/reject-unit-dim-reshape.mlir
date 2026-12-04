// RUN: triton-atlas-opt %s --split-input-file --ttatlas-normalize --verify-diagnostics

// A reshape pass 2 can't move to a load or store is refused by name: what it follows, and where it ends.

tt.func @block_argument(%x: tensor<1x32x32xf32>) -> tensor<32x32xf32> {
  // expected-error @below {{ttatlas-normalize: can't remove this tt.reshape of size-1 dimensions: it follows a block argument, which it can't move past}}
  %y = tt.reshape %x : tensor<1x32x32xf32> -> tensor<32x32xf32>
  tt.return %y : tensor<32x32xf32>
}

// -----

// The reshape ends in the mask of a load, and the error names that load.
tt.func @after_reduce(%x: tensor<1x32x32xi32>, %w: tensor<32xi32>, %p: tensor<32x!tt.ptr<bf16>>) -> tensor<32xbf16> {
  %s = "tt.reduce"(%x) <{axis = 2 : i32}> ({
  ^bb0(%a: i32, %b: i32):
    %m = arith.maxsi %a, %b : i32
    tt.reduce.return %m : i32
  }) : (tensor<1x32x32xi32>) -> tensor<1x32xi32>
  // expected-error @below {{ttatlas-normalize: can't remove this tt.reshape of size-1 dimensions: it follows tt.reduce, which it can't move past}}
  %r = tt.reshape %s : tensor<1x32xi32> -> tensor<32xi32>
  %m = arith.cmpi sgt, %r, %w : tensor<32xi32>
  // expected-note @below {{the reshape ends in the mask of this tt.load}}
  %v = tt.load %p, %m : tensor<32x!tt.ptr<bf16>>
  tt.return %v : tensor<32xbf16>
}

// -----

// A reshape that moves elements is refused by pass 2 too (pass 1 refuses it first in the pipeline).
tt.func @permuting(%x: tensor<32x32xf32>) -> tensor<1024xf32> {
  // expected-error @below {{ttatlas-normalize: tt.reshape moves elements, not only size-1 dimensions; it has no lowering}}
  %y = tt.reshape %x : tensor<32x32xf32> -> tensor<1024xf32>
  tt.return %y : tensor<1024xf32>
}
