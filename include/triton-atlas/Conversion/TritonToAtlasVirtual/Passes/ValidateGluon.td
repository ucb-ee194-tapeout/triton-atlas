// Gluon frontend gate.  This intentionally runs before the shared TTIR passes:
// Gluon may carry layout anchors which are not part of TTIR's Atlas contract.
def ValidateGluon : Pass<"ttatlas-validate-gluon", "mlir::ModuleOp"> {
  let summary = "Accept only Gluon IR that the Atlas layout-normalization pass can erase safely";
  let description = [{
    Validates GLIR without rewriting it. Accepts ordinary TTIR,
    gluon.set_auto_layout anchors over static rank-1 or rank-2 tensors, and
    ttg.convert_layout operations with matching shapes and element types.
    Other Gluon and TritonGPU operations are rejected.
  }];
  let dependentDialects = [
    "mlir::triton::gluon::GluonDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect"
  ];
}
