// RUN: triton-atlas-opt %S/../../inputs/matmul_relu.ttir.mlir --ttatlas-pipeline --ttatlas-export-manifest=out=%t.json -o /dev/null && FileCheck %s --input-file=%t.json
// RUN: triton-atlas-opt %S/../../inputs/matmul_relu.ttir.mlir --ttatlas-pipeline --ttatlas-export-manifest=out=- -o /dev/null | FileCheck %s
// RUN: triton-atlas-opt %s --split-input-file --verify-diagnostics --ttatlas-export-manifest=out=-

// --ttatlas-export-manifest writes the function's ttatlas.kernel manifest as plain JSON, the same text the Python
// compile path keeps in its metadata. out=- is standard output. The first two lines read the file and the stream.

// CHECK: {"dram_base":{
// CHECK-SAME: "name":"matmul_relu_kernel","numerics":{"options":{
// CHECK-SAME: "rules":[
// CHECK-SAME: "version":6}

// A module with no manifest, or with two kernels, is an error (Triton compiles one kernel per module).

// expected-error @below {{expected exactly one function with a ttatlas.kernel manifest, found 0}}
module {
  func.func @plain() {
    return
  }
}

// -----

// expected-error @below {{found 2}}
module {
  func.func @a() attributes {ttatlas.kernel = "{\"version\":6}"} {
    return
  }
  func.func @b() attributes {ttatlas.kernel = "{\"version\":6}"} {
    return
  }
}
