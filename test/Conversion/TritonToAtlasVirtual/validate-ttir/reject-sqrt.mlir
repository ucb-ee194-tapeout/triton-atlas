// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// tt.precise_sqrt (a correctly rounded root) has no pattern; math.sqrt is accepted (numerics-rules.mlir).

tt.func @precise_sqrt(%x: tensor<32x32xf32>, %i: tensor<32x32xi32>, %c: i1, %p: !tt.ptr<f32>) {
  // expected-error @below {{atlas: unsupported tt.precise_sqrt: no lowering yet: only math.sqrt is accepted, through Atlas's square root table; a correctly rounded root has no pattern}}
  // expected-error @below {{failed to legalize operation 'tt.precise_sqrt' that was explicitly marked illegal}}
  %r = tt.precise_sqrt %x : tensor<32x32xf32>
  tt.return
}
