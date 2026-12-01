// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-validate-gluon 2>&1 | FileCheck %s
// RUN: not triton-atlas-opt %s --split-input-file --ttatlas-gluon-pipeline 2>&1 | FileCheck %s

module {
  tt.func @barrier() {
    ttg.barrier local
    tt.return
  }
}

// CHECK: error: atlas: unsupported ttg.barrier: Gluon contains a TritonGPU operation before Atlas layout normalization

// -----

module {
  tt.func @async_wait() {
    %token = ttg.async_wait {num = 0 : i32}
    tt.return
  }
}

// CHECK: error: atlas: unsupported ttg.async_wait: Gluon contains a TritonGPU operation before Atlas layout normalization
