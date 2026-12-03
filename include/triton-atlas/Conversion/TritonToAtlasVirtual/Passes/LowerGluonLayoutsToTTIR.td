// G1: erase layout-only Gluon types before the shared TTIR pipeline.
def LowerGluonLayoutsToTTIR : Pass<"ttatlas-lower-gluon-layouts-to-ttir", "mlir::ModuleOp"> {
  let summary = "Erase validated Gluon tensor layouts into layout-free TTIR";
  let description = [{
    Removes encodings from ranked tensor types in SSA values, function
    signatures, and attributes, including dense tensor constants. Regions and
    their block arguments are preserved. Validated gluon.set_auto_layout and
    ttg.convert_layout operations are replaced by their sources after the
    source and result types become equal.
  }];
  let dependentDialects = [
    "mlir::triton::gluon::GluonDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect"
  ];
}
