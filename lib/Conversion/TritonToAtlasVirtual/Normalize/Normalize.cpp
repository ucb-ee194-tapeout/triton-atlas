// Pass 2, ttatlas-normalize. It unrolls every constant-trip scf.for, moves
// a dot's bias out to a separate add, so every dot starts from zero or from
// the previous dot of its chain, tags each chain's dots ttatlas.k_chain, and
// rewrites tt.clampf and arith.negf into ops Atlas has (a max then a min, a
// multiply by -1), a libdevice extern into its math op, and a tl.dot_scaled
// into a tt.dot and two rescaling multiplies.
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"

#include "triton-atlas/Target/AtlasTarget.h"

#include "../ValidateTTIR/ValidateTTIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton {

#define GEN_PASS_DEF_NORMALIZE
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

namespace {

namespace tta = mlir::ttatlas;

// Unrolls every scf.for, innermost first, with MLIR's loopUnrollFull (as the
// page says: no hand-written unroller). Pass 1 lets through only loops with a
// constant trip count. Why unroll: each K step loads a different tile, and
// atlas-mlir at our pin accepts only DMA addresses built from constants
// (lib/AtlasOps.cpp:196-201 @ 8ee175c), so a loop body can't name "the next
// tile" (atlas-hw: pass 2 page, "Why unroll constant-count loops"). Inner
// loops go first, so a bound computed from an outer loop's counter fails here;
// pass 1 rejects it as a runtime trip count.
// A loop that runs zero times (constant lower bound >= upper bound) is
// replaced by its initial values: loopUnrollFull succeeds on it without
// removing it, which would leave an scf.for behind.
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
// more than kProgramWords (2048 at our pin). Only a warning, because this is
// an estimate before tiling (pass 4 multiplies the dots further) and pass 7
// rejects a kernel over the limit; it tells the author early which loop
// made the program large.
void warnIfProgramTooLarge(ModuleOp module) {
  module.walk([](FuncOp func) {
    int64_t dots = 0;
    func.walk([&](DotOp) { ++dots; });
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
// is returned or stored) ends its chain, and the next dot starts a new chain.
// The result stays correct: the bias unfold moves the partial sum to an add
// after the new chain. It costs one extra MXU readout and VPU add where the
// MXU could have kept accumulating.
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

// Atlas starts each matmul from zero: a bias on the first dot of a chain
// moves to one add after its last dot. Seeding the accumulator with a bias
// (VMATPUSH.ABF16) is listed as Untested in atlas-mlir's
// docs/hardware-status.md:52 @ 8ee175c, while matmul then a VPU add is the
// tested path (atlas-hw: pass 2 page, "Why unfold the bias"). Moving it past
// the whole chain, not just off the first dot, keeps the chain intact when a
// bias seeds a K loop: unrolled, the bias lands on dot 0, and an add there
// would split the chain. It changes the order of the float adds.
void unfoldBias(ArrayRef<DotOp> chain) {
  DotOp first = chain.front(), last = chain.back();
  Value bias = first.getC();
  auto type = cast<RankedTensorType>(bias.getType());
  // Integer dots don't pass pass 1 (it takes FP8 and BF16 loads only).
  if (!isa<FloatType>(type.getElementType()) ||
      matchPattern(bias, m_AnyZeroFloat()))
    return;
  OpBuilder builder(first);
  Value zero = arith::ConstantOp::create(builder, first.getLoc(), type,
                                         builder.getZeroAttr(type));
  first.getCMutable().assign(zero);
  builder.setInsertionPointAfter(last);
  auto add = arith::AddFOp::create(builder, last.getLoc(), last, bias);
  last.getResult().replaceAllUsesExcept(add, add);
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
    // bias unfold must see the whole chain.
    if (failed(unrollLoops(getOperation())))
      return signalPassFailure();
    warnIfProgramTooLarge(getOperation());
    getOperation().walk([](ClampFOp clamp) { rewriteClamp(clamp); });
    getOperation().walk([](arith::NegFOp neg) { rewriteNeg(neg); });
    getOperation().walk([](ExternElementwiseOp ext) { rewriteExtern(ext); });
    getOperation().walk([](DotScaledOp dot) { rewriteDotScaled(dot); });
    bool fold = foldBias(getOperation(), foldBiasIntoDot);
    int32_t id = 0;
    for (SmallVector<DotOp> &chain : findChains(getOperation())) {
      // Folding keeps the bias as the first dot's accumulator: Atlas
      // then loads it into the MXU accumulator (VMATPUSH.ABF16, atlas-mlir's
      // virtual_mxu_load_acc_bf16) instead of adding it on the VPU after the
      // chain. Untested on hardware, so off by default (Normalize.td).
      if (!fold)
        unfoldBias(chain);
      if (chain.size() > 1)
        tagChain(chain, id++);
    }
  }
};

} // namespace

} // namespace mlir::triton
