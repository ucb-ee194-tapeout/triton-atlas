// Included from ../Passes.td, which includes mlir/Pass/PassBase.td first.
// Pass 7 of the TTIR -> Atlas pipeline. Converts to Atlas virtual IR.
def ConvertTritonToAtlasVirtual : Pass<"convert-triton-to-atlas-virtual", "mlir::ModuleOp"> {
  let summary = "Convert to Atlas virtual IR: the linalg compute, the kernel boundary and its metadata";
  let description = [{
    Out: Atlas virtual IR that atlas-mlir accepts. 32x32 linalg compute becomes atlas.virtual_* ops, emitted by one ordered walk
    over the specialized linalg ops. tt.func becomes an argument-free func.func: virtual_start, one virtual_input_* /
    virtual_output_bf16 per slot threaded on the state token, func.return of the final token; casts, loads,
    stores and address math are removed. The function carries atlas.input_dram_base / output_dram_base and
    ttatlas.kernel (JSON, schema v6). An op with no pattern is an error naming it. With keep_k_loop, K chains of input
    tiles stay run-time loops (cf blocks that carry the BF16 partial sums); the function then has several blocks.
  }];

  // Off by default until the loop has run on the chip. Two switches, either of which turns it on, as for pass 2's
  // fold-bias-into-dot: this option (lit tests and triton-atlas-opt) and the module tag ttatlas.keep_k_loop, which
  // compiler.py sets from AtlasOptions.keep_k_loop.
  let options = [Option<"keepKLoop", "keep-k-loop", "bool", /*default=*/"false",
                        "emit a K chain of input tiles as a run-time loop instead of unrolled MXU ops">];

  // The ops this pass creates, and the ttatlas tags it reads; MLIR loads these dialects before the pass runs.
  let dependentDialects = ["mlir::atlas::AtlasDialect", "mlir::func::FuncDialect", "mlir::arith::ArithDialect",
                           "mlir::cf::ControlFlowDialect", "mlir::ttatlas::TTAtlasDialect"];
}
