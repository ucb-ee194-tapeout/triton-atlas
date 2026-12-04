// Included from ../Passes.td, which includes mlir/Pass/PassBase.td first.
// Pass 2 of the TTIR -> Atlas pipeline. Puts TTIR into the forms later passes expect.
def Normalize : Pass<"ttatlas-normalize", "mlir::ModuleOp"> {
  let summary = "Put TTIR into the forms later passes expect";
  let description = [{
    Out: every tt.dot accumulator is as Triton wrote it (zero, a bias, or the previous dot of the same K chain); with
    fold_bias_into_dot a separate bias add after a chain moves into its accumulator; otherwise, with bias_on_mxu, the
    scale multiply and the bias add that findMxuBias (Support/BiasAdd.h) finds after a chain from zero carry
    ttatlas.bias_route = K (read by passes 6 and 7); unrolled K-loop dots carry
    ttatlas.k_chain; no scf.for with a constant trip count; no tt.clampf (a max then a min) and no arith.negf (a
    multiply by -1).
  }];

  // Off by default: folding changes the numerics (triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true). Pass 7 pushes
  // the accumulator into the MXU (VMATPUSH.ABF16, virtual_mxu_load_acc_bf16). Two switches, either of which turns the
  // fold on: this pass option (for lit tests and triton-atlas-opt) and the module tag ttatlas.fold_bias_into_dot,
  // which compiler.py sets from AtlasOptions.fold_bias_into_dot.
  let options = [Option<"foldBiasIntoDot", "fold-bias-into-dot", "bool", /*default=*/"false",
                        "fold a separate bias add after a K chain into the chain's accumulator (VMATPUSH.ABF16)">];

  // Loads the ttatlas dialect, so the tags this pass reads and writes can be built and are verified, and arith, whose
  // casts the bias fold creates.
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::ttatlas::TTAtlasDialect"];
}
