// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// arith.remf: no Atlas op.

tt.func @remf(%x: tensor<32x32xf32>) {
  // expected-error @below {{atlas: unsupported arith.remf: no direct Atlas equivalent: no op for this}}
  // expected-error @below {{failed to legalize operation 'arith.remf' that was explicitly marked illegal}}
  %r = arith.remf %x, %x : tensor<32x32xf32>
  tt.return
}
