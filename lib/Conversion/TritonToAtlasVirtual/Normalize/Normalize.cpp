// Pass 2, ttatlas-normalize. It unrolls every constant-trip scf.for, tags
// each chain's dots ttatlas.k_chain, folds a separate bias add into its
// chain's accumulator when fold_bias_into_dot is on (or tags it for MXU1 when
// bias_on_mxu is on), and rewrites tt.clampf
// and arith.negf into ops Atlas has (a max then a min, a multiply by -1), a
// libdevice extern into its math op, and a tl.dot_scaled into a tt.dot and
// two rescaling multiplies. It also removes the size-1 dimensions Inductor
// puts in its kernels (see "Unit dimensions" below).
#include "triton-atlas/Conversion/TritonToAtlasVirtual/BiasAdd.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/E4M3RoundTrip.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"

#include "triton-atlas/Conversion/TritonToAtlasVirtual/UnitDims.h"
#include "triton-atlas/Target/AtlasTarget.h"

#include "../ValidateTTIR/ValidateTTIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/ADT/DenseSet.h"

#include <array>

namespace mlir::triton {

#define GEN_PASS_DEF_NORMALIZE
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

namespace {

namespace tta = mlir::ttatlas;

// Unrolls every scf.for, innermost first, with MLIR's loopUnrollFull (as the
// page says: no hand-written unroller). Pass 1 lets through only loops with a
// constant trip count. Why unroll: each K step loads a different tile, and
// atlas-mlir 8ee175c accepted only DMA addresses built from constants
// (lib/AtlasOps.cpp:196-201), so a loop body can't name "the next tile"
// (atlas-hw: pass 2 page, "Why unroll constant-count loops"). 79fd101 adds
// guarded address induction (provenI32AddressSpan,
// lib/AtlasAddressAnalysis.cpp:263, used by verifyVirtualDMATransfer,
// lib/AtlasOps.cpp:224-230), which pass 7 uses under keep_k_loop to keep a K
// chain as a run-time loop. Unrolling here is the same either way. Inner loops
// go first, so a bound computed from an outer loop's counter fails here; pass 1
// rejects it as a runtime trip count. A loop that runs zero times (constant
// lower bound >= upper bound) is replaced by its initial values: loopUnrollFull
// succeeds on it without removing it, which would leave an scf.for behind.
LogicalResult unrollLoops(ModuleOp module) {
  SmallVector<scf::ForOp> loops;
  module.walk([&](scf::ForOp loop) { loops.push_back(loop); }); // inner first
  IRRewriter rewriter(module.getContext());
  for (scf::ForOp loop : loops) {
    std::optional<int64_t> lower = getConstantIntValue(loop.getLowerBound());
    std::optional<int64_t> upper = getConstantIntValue(loop.getUpperBound());
    // Signed comparison, as scf.for does unless it is marked unsignedCmp;
    // an unsigned loop is left to loopUnrollFull.
    if (lower && upper && !loop.getUnsignedCmp() && *lower >= *upper) {
      rewriter.replaceOp(loop, loop.getInitArgs());
      continue;
    }
    if (failed(loopUnrollFull(loop)))
      return loop.emitError(
          "ttatlas-normalize: can't unroll this loop: its trip count isn't a "
          "constant (ttatlas-validate-ttir rejects such loops)");
  }
  return success();
}

// Program words one K step adds once unrolled: 23.5, measured by lowering
// with atlas-mlir 9e204d4 and running on npu_model 74982e7, for one 32x32
// output tile (mxu_accumulate per step, plus its loads); rounded down so the
// estimate stays a lower bound.
constexpr int64_t kWordsPerKStep = 23;

// Warns, without failing, when the unrolled kernel likely exceeds Atlas's
// program size: its dots alone, at kWordsPerKStep words each, already need
// more than kProgramWords (32768 at our pin). Under keep_k_loop a tagged K
// chain counts once, since pass 7 keeps it as a loop that costs about one K
// step; so this runs after tagging. It reads only the module tag, not pass 7's
// `keep-k-loop` option. Only a warning, because this is an estimate before
// tiling (pass 4 multiplies the dots further) and pass 7 rejects a kernel over
// the limit; it tells the author early which loop made the program large.
void warnIfProgramTooLarge(ModuleOp module, bool keepLoops) {
  module.walk([&](FuncOp func) {
    int64_t dots = 0;
    llvm::SmallDenseSet<int32_t> loopChains;
    func.walk([&](DotOp dot) {
      auto chain = dot->getAttrOfType<tta::KChainAttr>(tta::kKChain);
      if (keepLoops && chain) {
        if (loopChains.insert(chain.getId()).second)
          ++dots;
      } else {
        ++dots;
      }
    });
    int64_t words = dots * kWordsPerKStep;
    if (words > tta::target::kProgramWords)
      func.emitWarning() << "ttatlas-normalize: unrolled to " << dots
                         << " dots, at least " << words
                         << " program words; Atlas runs at most "
                         << tta::target::kProgramWords
                         << " words per program, so this kernel will likely "
                            "fail the program-size check";
  });
}

// The dot that accumulates onto `dot` next: its only user, in the same block,
// taking `dot` as the accumulator (operand c). Null if there is none. A loop
// or branch boundary ends a chain.
// Known limit: a dot whose result is also used elsewhere (a partial sum that
// is returned or stored) ends its chain, and the next dot starts a new chain
// from that partial sum (a BF16 accumulator push). It costs one extra MXU
// readout and push where the MXU could have kept accumulating.
DotOp nextInChain(DotOp dot) {
  if (!dot->hasOneUse())
    return nullptr;
  OpOperand &use = *dot->getUses().begin();
  auto next = dyn_cast<DotOp>(use.getOwner());
  return next && use.getOperandNumber() == 2 &&
                 next->getBlock() == dot->getBlock()
             ? next
             : nullptr;
}

// Whether `dot` starts a chain: its accumulator isn't a dot that continues
// into it.
bool startsChain(DotOp dot) {
  auto previous = dot.getC().getDefiningOp<DotOp>();
  return !previous || nextInChain(previous) != dot;
}

// The dots of every chain, in order: each chain is a run of dots where each
// one's only user is the next, as its accumulator (a K contraction).
SmallVector<SmallVector<DotOp>> findChains(ModuleOp module) {
  SmallVector<SmallVector<DotOp>> chains;
  module.walk([&](DotOp dot) {
    if (!startsChain(dot))
      return;
    SmallVector<DotOp> &chain = chains.emplace_back();
    for (DotOp step = dot; step; step = nextInChain(step))
      chain.push_back(step);
  });
  return chains;
}

// With fold_bias_into_dot on, a bias add after a chain that starts from zero
// (BiasAdd.h) becomes the chain's accumulator: pass 7 pushes it into the MXU
// (VMATPUSH.ABF16) and the chain continues from it, so the VPU add goes away.
// It changes the numerics (triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=
// true): the bias joins before the per-instruction roundings. Pass 1 records
// that rule on the same adds (findBiasAdd).
void foldBiasAdd(ArrayRef<DotOp> chain, DominanceInfo &dominance) {
  DotOp first = chain.front(), last = chain.back();
  std::optional<BiasAdd> found =
      findBiasAdd(last.getResult(), first, dominance);
  if (!found || !matchPattern(first.getC(), m_AnyZeroFloat()))
    return;
  auto type = first.getC().getType();
  OpBuilder builder(first);
  Value bias = found->bias;
  if (bias.getType() != type)
    bias = arith::ExtFOp::create(builder, first.getLoc(), type, bias);
  first.getCMutable().assign(bias);
  found->add.replaceAllUsesWith(found->sum);
  found->add.erase();
}

// With bias_on_mxu on, a bias add after a chain that starts from zero
// (findMxuBias), and the scale multiply before it, get ttatlas.bias_route = K,
// the chain's contraction length. Pass 6 gives the bias and scale their packed
// slots and pass 7 emits the add on MXU1. Pass 1 recorded the bias rule for
// the same adds (numerics rule
// triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false).
// This runs before the unit dimensions go, as findMxuBias expects.
void tagMxuBias(MutableArrayRef<DotOp> chain) {
  if (!matchPattern(chain.front().getC(), m_AnyZeroFloat()))
    return;
  std::optional<MxuBias> found = findMxuBias(chain.back().getResult());
  if (!found)
    return;
  int64_t k = 0;
  for (DotOp dot : chain)
    k += cast<RankedTensorType>(dot.getA().getType()).getDimSize(1);
  Builder builder(found->add.getContext());
  for (Operation *op : {found->add.getOperation(),
                        found->scale ? found->scale.getOperation() : nullptr})
    if (op)
      op->setAttr(tta::kBiasRoute, builder.getI64IntegerAttr(k));
}

// tt.clampf(x, lo, hi) becomes min(max(x, lo), hi): the VPU has a max and a
// min but no clamp (atlas-hw: no clamp among the VPU ops, tapeout-chipyard
// generators/sp26-atlas-acc@2ae0bef src/main/scala/atlas/scalar/
// Instructions.scala:115-149), and numerics rule
// triton-atlas/tt.clampf:bf16.result defines the clamp that way (so lo > hi
// gives hi). Pass 1 records the rule on the tt.clampf, before this pass.
// propagateNan = all keeps the NaN propagating max and min, otherwise the
// number-preferring ones; the VPU runs both as one instruction.
void rewriteClamp(ClampFOp clamp) {
  OpBuilder builder(clamp);
  Location loc = clamp.getLoc();
  Value x = clamp.getX(), low = clamp.getMin(), high = clamp.getMax();
  Value result;
  if (clamp.getPropagateNan() == PropagateNan::ALL) {
    Value above = arith::MaximumFOp::create(builder, loc, x, low);
    result = arith::MinimumFOp::create(builder, loc, above, high);
  } else {
    Value above = arith::MaxNumFOp::create(builder, loc, x, low);
    result = arith::MinNumFOp::create(builder, loc, above, high);
  }
  clamp.replaceAllUsesWith(result);
  clamp.erase();
}

// -x becomes x * -1, one VPU multiply by 0xBF80 (numerics rules
// triton-atlas/arith.negf:bf16.result and torch/arith.negf:bf16.result): the
// VPU has no negate and no bitwise sign flip (atlas-hw: no such op among the
// VPU ops, tapeout-chipyard generators/sp26-atlas-acc@2ae0bef
// src/main/scala/atlas/scalar/Instructions.scala:115-149). Never 0 - x, which
// gives +0 for x = +0.
void rewriteNeg(arith::NegFOp neg) {
  OpBuilder builder(neg);
  Type type = neg.getType();
  auto element = cast<FloatType>(getElementTypeOrSelf(type));
  Attribute minusOne = builder.getFloatAttr(element, -1.0);
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    minusOne = DenseElementsAttr::get(tensor, minusOne);
  Value constant = arith::ConstantOp::create(builder, neg.getLoc(), type,
                                             cast<TypedAttr>(minusOne));
  auto product =
      arith::MulFOp::create(builder, neg.getLoc(), neg.getOperand(), constant);
  neg.replaceAllUsesWith(product.getResult());
  neg.erase();
}

// A libdevice extern pass 1 accepted (`__nv_expf`, `__nv_rsqrtf`, on f32)
// becomes the math.exp or math.rsqrt it stands for, so passes 3 to 7 need no
// extern path. It happens here because pass 1 only validates
// (foldingMode = Never). Pass 1 recorded the rules of both ops.
void rewriteExtern(ExternElementwiseOp ext) {
  StringRef math = validate::externMathOp(ext);
  OpBuilder builder(ext);
  Operation *op = builder.create(ext.getLoc(), builder.getStringAttr(math),
                                 ext->getOperands(), ext->getResultTypes());
  ext->replaceAllUsesWith(op);
  ext->erase();
}

// tl.dot_scaled (numerics rule triton-atlas/tt.dot_scaled:e4m3:e4m3.result@
// matmul_unit=mxu1) becomes a tt.dot of the E4M3 codes, so passes 3 to 7 need
// no dot_scaled path, then one multiply by each scale. A scale is one E8M0
// code per row of the lhs (or column of the rhs), constant along K (pass 1
// checked: classifyScale), so each multiply is a bias-shaped broadcast of a
// vector, which the packer and pass 7 already handle.
//
// The E8M0 code becomes a BF16 value by two host casts of the loaded code: an
// arith.bitcast of the uint8 to f8E8M0FNU, whose value is 2^(c-127) (NaN for
// c = 255), and an arith.extf of that. MLIR's own type states the format, so no
// hand-written bit trick can disagree with it, and the casts are the kind pass
// 6 and 7 fold into a slot (host dtype f8E8M0FNU, tile dtype BF16): the packer
// does the conversion, exactly for every code. Pass 3 leaves these two casts
// as they are (isHostCast there).
//
// Triton hands a uint8 operand over through tt.bitcast to E4M3 (after a
// tt.trans of a weight); here it is the same arith.bitcast on the loaded codes,
// moved in front of the transpose so the XLU still transposes FP8.
Value operandCodes(OpBuilder &builder, Value operand) {
  auto bitcast = operand.getDefiningOp<BitcastOp>();
  if (!bitcast)
    return operand; // an FP8 pointer: nothing to read differently
  Type fp8 = getElementTypeOrSelf(bitcast.getType());
  auto asFp8 = [&](Value codes) {
    auto type = cast<RankedTensorType>(codes.getType());
    return arith::BitcastOp::create(builder, bitcast.getLoc(), type.clone(fp8),
                                    codes);
  };
  Value codes = bitcast.getSrc();
  if (auto trans = codes.getDefiningOp<TransOp>())
    return TransOp::create(builder, trans.getLoc(), asFp8(trans.getSrc()),
                           trans.getOrder());
  return asFp8(codes);
}

// `d` times the BF16 value of `scale`, broadcast over the rows (the lhs scale)
// or the columns (the rhs scale) of `d`.
Value rescale(OpBuilder &builder, Location loc, Value d, Value scale,
              bool rows) {
  validate::ScaleOperand operand = validate::classifyScale(scale);
  auto type = cast<RankedTensorType>(d.getType());
  if (operand.kind == validate::ScaleOperand::Constant) {
    if (operand.code == 127)
      return d; // scale 1
    // 2^(code - 127), exact in f32 for every code; code 0 is the f32
    // subnormal 2^-127 and code 255 the E8M0 NaN. Pass 5 rounds the constant
    // to BF16, which holds each of them exactly.
    const llvm::fltSemantics &semantics = type.getElementType().isF32()
                                              ? APFloat::IEEEsingle()
                                              : APFloat::BFloat();
    APFloat value = operand.code == 255
                        ? APFloat::getNaN(semantics)
                        : scalbn(APFloat(semantics, 1), operand.code - 127,
                                 APFloat::rmNearestTiesToEven);
    Value constant = arith::ConstantOp::create(
        builder, loc, type, DenseElementsAttr::get(type, value));
    return arith::MulFOp::create(builder, loc, d, constant);
  }
  // A loaded scale: the [R, 1] pointers become [R], so the load is the vector
  // of codes a bias load is (pass 6 reads it as a vector slot).
  auto pointers = cast<RankedTensorType>(operand.pointers.getType());
  Value flat =
      ReshapeOp::create(builder, loc, ArrayRef<int64_t>{pointers.getDimSize(0)},
                        operand.pointers);
  Value codes =
      LoadOp::create(builder, loc, flat, operand.load.getIsVolatile());
  int64_t size = pointers.getDimSize(0);
  auto e8m0 =
      RankedTensorType::get({size}, builder.getType<Float8E8M0FNUType>());
  Value bits = arith::BitcastOp::create(builder, loc, e8m0, codes);
  Value value = arith::ExtFOp::create(
      builder, loc, RankedTensorType::get({size}, type.getElementType()), bits);
  Value expanded = ExpandDimsOp::create(builder, loc, value, rows ? 1 : 0);
  Value full = BroadcastOp::create(builder, loc, type, expanded);
  return arith::MulFOp::create(builder, loc, d, full);
}

void rewriteDotScaled(DotScaledOp dot) {
  OpBuilder builder(dot);
  Location loc = dot.getLoc();
  Value a = operandCodes(builder, dot.getA());
  Value b = operandCodes(builder, dot.getB());
  Value d = DotOp::create(builder, loc, dot.getType(), a, b, dot.getC());
  d = rescale(builder, loc, d, dot.getAScale(), /*rows=*/true);
  d = rescale(builder, loc, d, dot.getBScale(), /*rows=*/false);
  dot.replaceAllUsesWith(d);
  dot.erase();
}

// Unit dimensions. Inductor builds a kernel's pointer trees at rank 3
// (tensor<32x1x32>), loads at that rank and reshapes the tile to 2-D, loads a
// bias as tensor<1x32> or tensor<1x32x1>, and stores a tensor<32x32x1>. Atlas's
// packer takes a 2-D tile or a 1-D vector, so these patterns move the unit
// dimensions out of the loads and stores. Each one only moves size-1
// dimensions or an element-wise op past a broadcast, so no element changes.
// Applied together until none matches:
//   - a load or store with unit dimensions works at the shape without them (a
//     vector load for a bias), with a tt.reshape on its pointers, mask and
//     value;
//   - that tt.reshape moves up through element-wise ops, broadcasts, splats,
//     constants, tt.expand_dims and other reshapes, which cancels the
//     reshapes Inductor wrote, and ends as tt.expand_dims where it only adds
//     unit dimensions (a bias vector then goes through expand_dims and
//     broadcast, the form passes 3 to 7 take);
//   - an element-wise op on a broadcast's source moves after the broadcast,
//     onto the full tile, which is how a row statistic's scale and epsilon
//     reach passes 3 to 7.
// A tt.reshape left after this is an error (pass 1 let it through only because
// it moves unit dimensions).
SmallVector<int64_t> dropUnits(ArrayRef<int64_t> shape) {
  return llvm::to_vector(
      llvm::make_filter_range(shape, [](int64_t size) { return size != 1; }));
}

// `value` reshaped to `shape`; the value itself if it has that shape.
Value reshapeTo(PatternRewriter &rewriter, Location loc, Value value,
                ArrayRef<int64_t> shape) {
  if (cast<RankedTensorType>(value.getType()).getShape() == shape)
    return value;
  return ReshapeOp::create(rewriter, loc, shape, value);
}

// `op` with its operands and result type replaced: a copy, so attributes
// (flags, cache policy) carry over.
Operation *cloneWith(PatternRewriter &rewriter, Operation *op,
                     ArrayRef<Value> operands, ArrayRef<int64_t> shape) {
  Operation *copy = rewriter.clone(*op);
  rewriter.modifyOpInPlace(copy, [&] {
    copy->setOperands(operands);
    copy->getResult(0).setType(
        cast<RankedTensorType>(op->getResult(0).getType()).clone(shape));
  });
  return copy;
}

// Whether `op` is element-wise on tensors of one shape (one result, every
// operand a tensor of the result's shape).
bool isTensorElementwise(Operation *op) {
  if (!op->hasTrait<OpTrait::Elementwise>() || op->getNumResults() != 1)
    return false;
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return type && llvm::all_of(op->getOperandTypes(), [&](Type operand) {
           auto tensor = dyn_cast<RankedTensorType>(operand);
           return tensor && tensor.getShape() == type.getShape();
         });
}

// reshape(expand_dims(x)) = reshape(x): an expand_dims only adds a unit
// dimension. The other cases of a reshape that disappears or merges (an
// identity reshape, a reshape of a reshape, of a splat or of a constant) are
// Triton's own canonicalization patterns, added in removeUnitDims.
struct AbsorbExpandDims : OpRewritePattern<ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    auto expand = op.getSrc().getDefiningOp<ExpandDimsOp>();
    if (!expand || !onlyMovesUnitDims(op.getSrc().getType(), op.getType()))
      return failure();
    rewriter.replaceOp(op, reshapeTo(rewriter, op.getLoc(), expand.getSrc(),
                                     op.getType().getShape()));
    return success();
  }
};

// reshape(f(x, y)) = f(reshape(x), reshape(y)) for an element-wise f. A
// multi-use f is cloned per reshaped use (a pointer offset shared by a load
// and a store); the --cse after pass 2 merges identical clones.
struct ReshapeThroughElementwise : OpRewritePattern<ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    Operation *def = op.getSrc().getDefiningOp();
    if (!def || !isTensorElementwise(def) ||
        !onlyMovesUnitDims(op.getSrc().getType(), op.getType()))
      return failure();
    ArrayRef<int64_t> shape = op.getType().getShape();
    SmallVector<Value> operands;
    for (Value operand : def->getOperands())
      operands.push_back(reshapeTo(rewriter, op.getLoc(), operand, shape));
    rewriter.replaceOp(op, cloneWith(rewriter, def, operands, shape));
    return success();
  }
};

// reshape(broadcast(x)) = broadcast(reshape(x)): the broadcast source gets the
// unit dimensions of the new shape, and keeps its own sizes where the shape has
// a size other than 1.
struct ReshapeThroughBroadcast : OpRewritePattern<ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    auto broadcast = op.getSrc().getDefiningOp<BroadcastOp>();
    if (!broadcast || !onlyMovesUnitDims(op.getSrc().getType(), op.getType()))
      return failure();
    ArrayRef<int64_t> from = broadcast.getType().getShape();
    ArrayRef<int64_t> source = broadcast.getSrc().getType().getShape();
    SmallVector<int64_t> shape;
    unsigned next = 0;
    for (int64_t size : op.getType().getShape()) {
      if (size != 1) {
        while (from[next] == 1)
          ++next;
        shape.push_back(source[next++]);
      } else {
        shape.push_back(1);
      }
    }
    Value x = reshapeTo(rewriter, op.getLoc(), broadcast.getSrc(), shape);
    rewriter.replaceOpWithNewOp<BroadcastOp>(op, op.getType(), x);
    return success();
  }
};

// A reshape that only adds unit dimensions is a chain of tt.expand_dims.
struct ReshapeToExpandDims : OpRewritePattern<ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    ArrayRef<int64_t> shape = op.getType().getShape();
    if (!onlyMovesUnitDims(op.getSrc().getType(), op.getType()) ||
        dropUnits(op.getSrc().getType().getShape()).size() !=
            op.getSrc().getType().getRank() ||
        op.getSrc().getType().getRank() == op.getType().getRank())
      return failure();
    Value value = op.getSrc();
    for (auto [axis, size] : llvm::enumerate(shape))
      if (size == 1)
        value = ExpandDimsOp::create(rewriter, op.getLoc(), value, axis);
    rewriter.replaceOp(op, value);
    return success();
  }
};

// A load of a tile with unit dimensions loads it without them, and a reshape
// gives the users the old shape. A tile with nothing else (1x1) stays.
struct SqueezeLoad : OpRewritePattern<LoadOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(LoadOp load,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(load.getType());
    if (!type)
      return failure();
    SmallVector<int64_t> shape = dropUnits(type.getShape());
    if (shape.empty() || shape.size() == type.getRank())
      return failure();
    Location loc = load.getLoc();
    // The reshapes come first: the copy has to follow the values it reads.
    Value ptr = reshapeTo(rewriter, loc, load.getPtr(), shape);
    Value mask = load.getMask()
                     ? reshapeTo(rewriter, loc, load.getMask(), shape)
                     : nullptr;
    Value other = load.getOther()
                      ? reshapeTo(rewriter, loc, load.getOther(), shape)
                      : nullptr;
    auto squeezed = cast<LoadOp>(rewriter.clone(*load));
    rewriter.modifyOpInPlace(squeezed, [&] {
      squeezed->getResult(0).setType(type.clone(shape));
      squeezed.getPtrMutable().assign(ptr);
      if (mask)
        squeezed.getMaskMutable().assign(mask);
      if (other)
        squeezed.getOtherMutable().assign(other);
    });
    rewriter.replaceOp(
        load, ReshapeOp::create(rewriter, loc, type.getShape(), squeezed));
    return success();
  }
};

// A store of a tile with unit dimensions stores it at the shape without them,
// as long as that stays 2-D: a load can be a 1-D vector (a bias row), but a
// 1-D store (an output vector) has no tile form passes 3 to 7 take.
struct SqueezeStore : OpRewritePattern<StoreOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(StoreOp store,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(store.getValue().getType());
    if (!type)
      return failure();
    SmallVector<int64_t> shape = dropUnits(type.getShape());
    if (shape.size() < 2 || shape.size() == type.getRank())
      return failure();
    Location loc = store.getLoc();
    rewriter.modifyOpInPlace(store, [&] {
      store.getPtrMutable().assign(
          reshapeTo(rewriter, loc, store.getPtr(), shape));
      store.getValueMutable().assign(
          reshapeTo(rewriter, loc, store.getValue(), shape));
      if (store.getMask())
        store.getMaskMutable().assign(
            reshapeTo(rewriter, loc, store.getMask(), shape));
    });
    return success();
  }
};

// broadcast(f(x, c)) = f(broadcast(x), broadcast(c)) for an element-wise f that
// keeps the element type (not a cast or a compare) and has no other user. It
// is exact, but f then runs on the full 32x32 tile instead of a 32x1 or 1x32
// vector: up to 32 times the element-wise work. It is needed because pass 3
// makes a linalg op of each element-wise op, and the stage-4 contract takes a
// linalg value only as a 32-long or 32x32 tile, packed straight from a load and
// unpacked straight to a store; a 32x1 value that is neither fails it. A bias
// cast stays before its broadcast (a cast of a load packs with the load).
struct SinkBroadcast : OpRewritePattern<BroadcastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    Operation *def = op.getSrc().getDefiningOp();
    if (!def || !def->hasOneUse() || !isTensorElementwise(def) ||
        def->hasTrait<OpTrait::ConstantLike>() ||
        !llvm::all_of(def->getOperandTypes(), [&](Type operand) {
          return getElementTypeOrSelf(operand) ==
                 getElementTypeOrSelf(def->getResult(0));
        }))
      return failure();
    ArrayRef<int64_t> shape = op.getType().getShape();
    SmallVector<Value> operands;
    for (Value operand : def->getOperands()) {
      DenseElementsAttr constant;
      auto type = cast<RankedTensorType>(operand.getType()).clone(shape);
      if (matchPattern(operand, m_Constant(&constant)) && constant.isSplat())
        operands.push_back(arith::ConstantOp::create(
            rewriter, op.getLoc(), type, constant.resizeSplat(type)));
      else
        operands.push_back(
            BroadcastOp::create(rewriter, op.getLoc(), type, operand));
    }
    rewriter.replaceOp(op, cloneWith(rewriter, def, operands, shape));
    return success();
  }
};

// Bounds on the rewrites below, far above what Inductor's kernels need (a few
// iterations, a few hundred rewrites): reaching one means the patterns loop.
// The rewrite bound is the one that catches a loop; the greedy driver drains
// its worklist within one iteration.
constexpr int64_t kMaxIterations = 256;
constexpr int64_t kMaxRewrites = 100000;

// What a stuck reshape feeds: the load or store it ends in, through
// element-wise ops and broadcasts, and which operand of it (null if none).
std::pair<Operation *, StringRef> memoryUse(Value value, unsigned depth = 0) {
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (isa<LoadOp>(user))
      return {user, std::array<StringRef, 3>{"pointer", "mask",
                                             "other"}[use.getOperandNumber()]};
    // Operand order as declared: tt.load (ptr, mask, other), tt.store (ptr,
    // value, mask).
    if (isa<StoreOp>(user))
      return {user, std::array<StringRef, 3>{"pointer", "value",
                                             "mask"}[use.getOperandNumber()]};
    if (depth < 64 && user->getNumResults() == 1)
      if (auto found = memoryUse(user->getResult(0), depth + 1); found.first)
        return found;
  }
  return {nullptr, ""};
}

// Applies the patterns above, with Triton's own canonicalization of tt.reshape
// (identity, reshape of reshape, of a splat or of a constant), to the whole
// kernel, then refuses a reshape they could not remove, by name.
LogicalResult removeUnitDims(ModuleOp module) {
  RewritePatternSet patterns(module.getContext());
  ReshapeOp::getCanonicalizationPatterns(patterns, module.getContext());
  patterns
      .add<AbsorbExpandDims, ReshapeThroughElementwise, ReshapeThroughBroadcast,
           ReshapeToExpandDims, SqueezeLoad, SqueezeStore, SinkBroadcast>(
          module.getContext());
  GreedyRewriteConfig config;
  config.setMaxIterations(kMaxIterations);
  config.setMaxNumRewrites(kMaxRewrites);
  if (failed(applyPatternsGreedily(module, std::move(patterns), config)))
    return module.emitError("ttatlas-normalize: removing unit dimensions did "
                            "not finish within ")
           << kMaxIterations << " iterations and " << kMaxRewrites
           << " rewrites";
  WalkResult left = module.walk([](ReshapeOp reshape) {
    if (!onlyMovesUnitDims(reshape.getSrc().getType(), reshape.getType())) {
      reshape.emitError("ttatlas-normalize: tt.reshape moves elements, not "
                        "only size-1 dimensions; it has no lowering");
      return WalkResult::interrupt();
    }
    Operation *def = reshape.getSrc().getDefiningOp();
    InFlightDiagnostic error = reshape.emitError(
        "ttatlas-normalize: can't remove this tt.reshape of size-1 dimensions: "
        "it follows ");
    error << (def ? def->getName().getStringRef() : "a block argument")
          << ", which it can't move past";
    if (auto [user, operand] = memoryUse(reshape.getResult()); user)
      error.attachNote(user->getLoc())
          << "the reshape ends in the " << operand << " of this "
          << user->getName().getStringRef();
    return WalkResult::interrupt();
  });
  return failure(left.wasInterrupted());
}

// Removes an E4M3 value's casts to f32 and BF16 when they only feed tt.dot
// operands (E4M3RoundTrip.h; rule triton-atlas/tt.fp_to_fp:f8->f32.result):
// each dot reads the E4M3 value itself, and a transposed weight is transposed
// as FP8, as for a uint8 operand above. The value is the same (every E4M3 value
// is a BF16 value), and no BF16->FP8 PACK is needed. Runs after removeUnitDims,
// so no tt.reshape sits between the casts and the dot.
void foldE4M3RoundTrips(ModuleOp module) {
  SmallVector<std::pair<Operation *, Value>> trips;
  module.walk([&](Operation *op) {
    if (isa<arith::TruncFOp, FpToFpOp>(op) && op->getNumResults() == 1)
      if (Value source = e4m3RoundTripSource(op->getResult(0)))
        trips.push_back({op, source});
  });
  for (auto [narrow, source] : trips) {
    Operation *widen = narrow->getOperand(0).getDefiningOp();
    for (OpOperand &use : llvm::make_early_inc_range(narrow->getUses())) {
      auto trans = dyn_cast<TransOp>(use.getOwner());
      if (!trans) {
        use.set(source);
        continue;
      }
      OpBuilder builder(trans);
      Value fp8 =
          TransOp::create(builder, trans.getLoc(), source, trans.getOrder());
      trans.getResult().replaceAllUsesWith(fp8);
      trans.erase();
    }
    narrow->erase();
    widen->erase();
  }
}

// Tags the dots of a chain of two or more with their place in it. Tagged by
// structure, not by loop index, so chains with no loop left also get tagged
// and pass the stage-2 check: those Triton already unrolled
// (tl.range(..., loop_unroll_factor=2)) and combine's dot-on-dot folds. A lone
// dot needs no tag: it starts from zero.
// Who reads the tag (Dialect.h kKChain, "pass 2, read by pass 3"): the stage-2
// contract check (ttatlas-verify-contract) and pass 3, which links the chain
// into one linalg.fill -> linalg.matmul -> ... def-use chain; after pass 3 the
// chain is that structure, not the tag. Pass 2 finds chains by structure too,
// but the tag is the contract between passes 2 and 3, so keep both.
void tagChain(MutableArrayRef<DotOp> chain, int32_t id) {
  int32_t len = chain.size();
  for (auto [pos, dot] : llvm::enumerate(chain))
    dot->setAttr(tta::kKChain,
                 tta::KChainAttr::get(dot.getContext(), id, int32_t(pos), len));
}

// Whether to keep the bias folded: the pass option or the module tag
// ttatlas.fold_bias_into_dot (set from Triton's AtlasOptions) turns it on;
// both default to off.
bool foldBias(ModuleOp module, bool option) {
  auto tag = module->getAttrOfType<BoolAttr>(tta::kFoldBiasIntoDot);
  return option || (tag && tag.getValue());
}

struct Normalize : impl::NormalizeBase<Normalize> {
  // Takes NormalizeOptions (fold-bias-into-dot).
  using NormalizeBase::NormalizeBase;

  void runOnOperation() override {
    // Unroll first: a K loop's dots form a chain only once unrolled, and the
    // bias fold must see the whole chain.
    if (failed(unrollLoops(getOperation())))
      return signalPassFailure();
    bool fold = foldBias(getOperation(), foldBiasIntoDot);
    if (!fold && tta::moduleOptions(getOperation()).bias_on_mxu ==
                     tta::numerics::bias_on_mxu_v::v_true)
      for (SmallVector<DotOp> &chain : findChains(getOperation()))
        tagMxuBias(chain);
    getOperation().walk([](ClampFOp clamp) { rewriteClamp(clamp); });
    getOperation().walk([](arith::NegFOp neg) { rewriteNeg(neg); });
    getOperation().walk([](ExternElementwiseOp ext) { rewriteExtern(ext); });
    getOperation().walk([](DotScaledOp dot) { rewriteDotScaled(dot); });
    if (failed(removeUnitDims(getOperation())))
      return signalPassFailure();
    foldE4M3RoundTrips(getOperation());
    DominanceInfo dominance(getOperation());
    int32_t id = 0;
    for (SmallVector<DotOp> &chain : findChains(getOperation())) {
      // A nonzero accumulator, the author's or Triton's combine fold's, stays:
      // pass 7 pushes it. Off by default (Normalize.td).
      if (fold)
        foldBiasAdd(chain, dominance);
      if (chain.size() > 1)
        tagChain(chain, id++);
    }
    auto keep = getOperation()->getAttrOfType<BoolAttr>(tta::kKeepKLoop);
    warnIfProgramTooLarge(getOperation(), keep && keep.getValue());
  }
};

} // namespace

} // namespace mlir::triton
