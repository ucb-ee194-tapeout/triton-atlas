// Pass 4, step 4b: fold every unpack -> pack pair between compute ops.
// Compute stays packed from load to store, so the boundary is one pack per
// load and one unpack per store. A pair with padded lanes is not an identity
// in general, but pad lanes are don't-care: step 4a already clamped the ones a
// padded reader could carry into a valid lane.
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::triton {

#define GEN_PASS_DEF_FOLDPACKPAIRS
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

namespace {

// pack(unpack(x)) with the same layout is x. Unlike upstream's pattern, this
// one also folds a pack that pads.
struct FoldUnpackPack : OpRewritePattern<linalg::PackOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::PackOp pack,
                                PatternRewriter &rewriter) const override {
    auto unpack = pack.getSource().getDefiningOp<linalg::UnPackOp>();
    if (!unpack || unpack.getSource().getType() != pack.getDestType() ||
        unpack.getInnerDimsPos() != pack.getInnerDimsPos() ||
        unpack.getOuterDimsPerm() != pack.getOuterDimsPerm() ||
        unpack.getMixedTiles() != pack.getMixedTiles())
      return failure();
    rewriter.replaceOp(pack, unpack.getSource());
    return success();
  }
};

// pack(unpack(x)) where the pack turns each tile (inner_dims_pos [1, 0]) is x
// with each 32x32 tile transposed: a linalg.transpose of the two inner
// dimensions. A BF16 value that pass 5 packed to FP8 and that feeds a matmul
// as its weight arrives this way: the MXU wants the weight as [n, k], and the
// load-free operand has no host layout to absorb the turn. The transpose is
// the XLU's (pass 7).
struct FoldUnpackTransposedPack : OpRewritePattern<linalg::PackOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::PackOp pack,
                                PatternRewriter &rewriter) const override {
    auto unpack = pack.getSource().getDefiningOp<linalg::UnPackOp>();
    if (!unpack || unpack.getSource().getType() != pack.getDestType() ||
        unpack.getInnerDimsPos() != ArrayRef<int64_t>{0, 1} ||
        pack.getInnerDimsPos() != ArrayRef<int64_t>{1, 0} ||
        !unpack.getOuterDimsPerm().empty() ||
        !pack.getOuterDimsPerm().empty() ||
        unpack.getMixedTiles() != pack.getMixedTiles())
      return failure();
    Value empty = tensor::EmptyOp::create(rewriter, pack.getLoc(),
                                          pack.getDestType().getShape(),
                                          pack.getDestType().getElementType());
    rewriter.replaceOpWithNewOp<linalg::TransposeOp>(
        pack, unpack.getSource(), empty, ArrayRef<int64_t>{0, 1, 3, 2});
    return success();
  }
};

struct FoldPackPairs : impl::FoldPackPairsBase<FoldPackPairs> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldUnpackPack, FoldUnpackTransposedPack>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::triton
