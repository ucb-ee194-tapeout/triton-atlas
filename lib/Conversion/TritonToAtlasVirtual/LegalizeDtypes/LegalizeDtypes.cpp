// Pass 5, ttatlas-legalize-dtypes. Atlas has no f32 datapath: the MXUs take
// FP8 E4M3 inputs and the VPU computes in BF16 (docs/dialect-reference.md:42-43
// and docs/hardware-status.md:45 @ 8ee175c), while Triton returns f32 from
// every tl.dot. So every f32 value becomes BF16, retyped in place, matmul
// accumulators included. The retyping is a dialect conversion driven by a
// TypeConverter, the MLIR way.
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"

#include <algorithm>

namespace mlir::triton {

#define GEN_PASS_DEF_LEGALIZEDTYPES
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

namespace {

namespace tta = mlir::ttatlas;

// `type` with f32 replaced by BF16: a scalar or the elements of a tensor.
// Other types, pointers included, are returned as they are: loads and stores
// keep the host's pointer types.
Type toBf16(Type type) {
  if (type.isF32())
    return BFloat16Type::get(type.getContext());
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.clone(toBf16(tensor.getElementType()));
  return type;
}

// An f32 constant's value as BF16, rounded to nearest even; null if it isn't
// f32.
Attribute toBf16(Attribute value) {
  auto round = [](APFloat number) {
    bool lost;
    number.convert(APFloat::BFloat(), APFloat::rmNearestTiesToEven, &lost);
    return number;
  };
  if (auto number = dyn_cast<FloatAttr>(value);
      number && number.getType().isF32())
    return FloatAttr::get(toBf16(number.getType()), round(number.getValue()));
  if (auto dense = dyn_cast<DenseFPElementsAttr>(value);
      dense && dense.getElementType().isF32())
    return dense.mapValues(
        toBf16(dense.getElementType()),
        [&](const APFloat &number) { return round(number).bitcastToAPInt(); });
  return nullptr;
}

// A store keeps its host pointer type, so a value stored as f32 goes through an
// explicit cast: the value is rounded to BF16 (that truncf is erased once the
// value is BF16) and extended back by an extf, which keeps f32 and is added to
// `keep`.
void castStoredValues(ModuleOp module,
                      llvm::SmallPtrSet<Operation *, 16> &keep) {
  module.walk([&](StoreOp store) {
    Type type = store.getValue().getType();
    if (toBf16(type) == type)
      return;
    OpBuilder builder(store);
    Value narrow = arith::TruncFOp::create(builder, store.getLoc(),
                                           toBf16(type), store.getValue());
    auto wide = arith::ExtFOp::create(builder, store.getLoc(), type, narrow);
    store.getValueMutable().assign(wide);
    keep.insert(wide);
  });
}

// f32 -> BF16 for scalars and tensor elements (toBf16); every other type
// converts to itself.
struct Bf16TypeConverter : TypeConverter {
  Bf16TypeConverter() {
    addConversion([](Type type) { return toBf16(type); });
  }
};

// The kernel signature's conversion: like Bf16TypeConverter, except that a
// scalar float argument keeps its type. It is the host's value as the
// launcher passes it, and pass 1 accepts one only unused, so retyping it would
// change the kernel's interface for nothing.
struct SignatureTypeConverter : TypeConverter {
  SignatureTypeConverter() {
    addConversion(
        [](Type type) { return isa<FloatType>(type) ? type : toBf16(type); });
  }
};

// Whether `op` already has only Atlas types: no f32 in its results, operands,
// region arguments or, for a function, its signature.
bool hasAtlasTypes(Operation *op, const TypeConverter &converter) {
  if (auto func = dyn_cast<FuncOp>(op)) {
    SignatureTypeConverter signature;
    return signature.isSignatureLegal(func.getFunctionType()) &&
           signature.isLegal(&func.getBody());
  }
  return converter.isLegal(op) &&
         llvm::all_of(op->getRegions(), [&](Region &region) {
           return converter.isLegal(&region);
         });
}

// Any op with f32 types: rebuilt with converted result types and the
// converted operands, its regions moved over and their block arguments
// converted (the ops inside are converted in turn). Upstream's
// convertOpResultTypes does the same for ops without regions; linalg ops have
// regions, so this pattern covers both.
struct RetypeOp : ConversionPattern {
  RetypeOp(const TypeConverter &converter, MLIRContext *ctx)
      : ConversionPattern(converter, MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    // Functions go through the signature pattern, constants through
    // RetypeConstant: rebuilt here, an f32 constant would keep its f32 value
    // under a BF16 type, so one RetypeConstant can't round fails to legalize
    // instead.
    if (isa<FuncOp, ModuleOp, arith::ConstantOp>(op))
      return failure();
    SmallVector<Type> types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(), types)))
      return failure();
    OperationState state(op->getLoc(), op->getName().getStringRef(), operands,
                         types, op->getAttrs(), op->getSuccessors());
    state.propertiesAttr = op->getPropertiesAsAttribute();
    for (unsigned i = 0, e = op->getNumRegions(); i < e; ++i)
      state.addRegion();
    Operation *retyped = rewriter.create(state);
    for (auto [from, to] : llvm::zip(op->getRegions(), retyped->getRegions())) {
      rewriter.inlineRegionBefore(from, to, to.end());
      if (failed(rewriter.convertRegionTypes(&to, *getTypeConverter())))
        return failure();
    }
    rewriter.replaceOp(op, retyped->getResults());
    return success();
  }
};

// An f32 constant: the same value rounded to BF16 (nearest even).
struct RetypeConstant : OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Attribute value = toBf16(op.getValue());
    if (!value)
      return failure();
    auto retyped = rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        op, cast<TypedAttr>(value));
    for (NamedAttribute attr : op->getDiscardableAttrs())
      retyped->setAttr(attr.getName(), attr.getValue());
    return success();
  }
};

// An extf or truncf between BF16 and f32 becomes BF16 -> BF16, an identity:
// replaced by its input (the MLP's bias extf and its final truncf).
template <typename CastOp>
struct EraseIdentityCast : OpConversionPattern<CastOp> {
  using OpConversionPattern<CastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(CastOp op, typename CastOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = this->getTypeConverter()->convertType(op.getType());
    if (type != adaptor.getIn().getType())
      return failure();
    rewriter.replaceOp(op, adaptor.getIn());
    return success();
  }
};

// Retypes every f32 value to BF16, except the casts in `keep`: one partial
// conversion with a TypeConverter, MLIR's mechanism for type changes. tt.func's
// signature goes through upstream's FunctionOpInterface pattern. Upstream has
// no patterns that retype linalg bodies, tt ops or constants; RetypeOp and
// RetypeConstant are those.
LogicalResult retype(ModuleOp module,
                     const llvm::SmallPtrSet<Operation *, 16> &keep) {
  MLIRContext *ctx = module.getContext();
  Bf16TypeConverter converter;
  ConversionTarget target(*ctx);
  auto legal = [&](Operation *op) {
    return keep.contains(op) || hasAtlasTypes(op, converter);
  };
  target.markUnknownOpDynamicallyLegal(legal);
  // A store's value matches its host pointer type (castStoredValues).
  target.addLegalOp<StoreOp>();

  RewritePatternSet patterns(ctx);
  patterns.add<RetypeOp>(converter, ctx);
  patterns.add<RetypeConstant, EraseIdentityCast<arith::ExtFOp>,
               EraseIdentityCast<arith::TruncFOp>>(converter, ctx,
                                                   /*benefit=*/2);
  static const SignatureTypeConverter signature;
  populateFunctionOpInterfaceTypeConversionPattern<FuncOp>(patterns, signature);
  return applyPartialConversion(module, target, std::move(patterns));
}

// A linalg.generic whose body only yields its input is left where a cast was
// erased; linalg's own canonicalization patterns erase it. The greedy driver
// also folds and erases dead ops elsewhere in the module, which is harmless:
// the pipeline runs canonicalize right after this pass anyway.
void eraseIdentityGenerics(ModuleOp module) {
  RewritePatternSet patterns(module.getContext());
  linalg::GenericOp::getCanonicalizationPatterns(patterns, module.getContext());
  (void)applyPatternsGreedily(module, std::move(patterns));
}

// ---- BF16 dot operands quantized to FP8 (dot_bf16_operands = quantize_fp8)
// ---- Rule triton-atlas/tt.dot:bf16.result@dot_bf16_operands=quantize_fp8.
// Each BF16 linalg.matmul operand becomes the PACK of itself with the exponent
// the author declared for the dot (dot_fp8_scales, keyed by the dot's loc), and
// the result is multiplied by 2^(s_x+s_w) afterwards. The PACK is a
// linalg.generic whose body is `arith.truncf (x / 2^c)` to f8E4M3FN (just the
// truncf for c = 0), which is what the instruction computes; the exponent lives
// in the body, so passes 4 and the canonicalizers carry it without a tag. Pass
// 7 emits it as atlas.virtual_pack_fp8 with scale code c + 127.

// atlas-mlir 8ee175c lib/AtlasVirtualToMachine.cpp:566-569 lowered a PACK with
// scale codes 122..128 only (an atlas-mlir policy, not the hardware: the RTL
// takes any code, VectorEngine.scala:53-60 in sp26-atlas-acc@2ae0bef). We keep
// codes in that range: a PACK exponent s outside -5..1 is split, the PACK takes
// c = clamp(s, -5, 1) and a multiply by 2^(c-s) comes first. 79fd101 admits any
// proven code 0..255 (lib/AtlasOps.cpp:337-344,
// lib/AtlasVirtualToMachine.cpp:770-774), so a later change may drop the extra
// exact power-of-two multiply.
constexpr int64_t kPackMinExponent = -5, kPackMaxExponent = 1;
// atlas-hw: a normal BF16 power of two is 2^-126 .. 2^127.
constexpr int64_t kMinNormalExponent = -126, kMaxNormalExponent = 127;

// 2^exponent as a BF16 constant (exact for -126..127).
Attribute bf16PowerOfTwo(Builder &builder, int64_t exponent) {
  APFloat value(APFloat::BFloat(), 1);
  value = scalbn(value, exponent, APFloat::rmNearestTiesToEven);
  return builder.getFloatAttr(builder.getBF16Type(), value);
}

// An element-wise linalg.generic over `x` (identity maps) with the body `body`
// builds from the element; the result has `element` as its element type.
linalg::GenericOp
mapElements(OpBuilder &builder, Location loc, Value x, Type element,
            function_ref<Value(OpBuilder &, Location, Value)> body) {
  auto type = cast<RankedTensorType>(x.getType());
  Value empty = tensor::EmptyOp::create(builder, loc, type.getShape(), element);
  AffineMap identity = builder.getMultiDimIdentityMap(type.getRank());
  return linalg::GenericOp::create(
      builder, loc, TypeRange{type.clone(element)}, ValueRange{x},
      ValueRange{empty}, SmallVector<AffineMap>(2, identity),
      SmallVector<utils::IteratorType>(type.getRank(),
                                       utils::IteratorType::parallel),
      [&](OpBuilder &b, Location l, ValueRange args) {
        linalg::YieldOp::create(b, l, body(b, l, args[0]));
      });
}

// x * 2^exponent, exact while the result stays a normal BF16.
linalg::GenericOp scaleBy(OpBuilder &builder, Location loc, Value x,
                          int64_t exponent) {
  return mapElements(builder, loc, x, builder.getBF16Type(),
                     [&](OpBuilder &b, Location l, Value element) -> Value {
                       Value power = arith::ConstantOp::create(
                           b, l, cast<TypedAttr>(bf16PowerOfTwo(b, exponent)));
                       return arith::MulFOp::create(b, l, element, power);
                     });
}

// `x` packed to FP8 with exponent s: PACK divides by 2^c, so x * 2^(c-s) goes
// in first when c = clamp(s, -5, 1) differs from s. That multiply is exact
// (a power of two, normal for every s in the E8M0 range) and loses nothing
// PACK keeps: an overflow to infinity saturates in PACK to +-448 as the direct
// PACK would, and an underflow lands below 2^-6 after PACK, which gives +0
// either way (FP8Pack.scala:77-93 in sp26-atlas-acc@2ae0bef; penguin-perfmodel
// bb2d5cd rtl-math/src/lib.rs:111-134). The one difference is a BF16
// subnormal x: PACK alone flushes it, the multiply may lift it into range.
// A BF16 transpose is moved behind the PACK: the XLU transposes FP8 only.
Value packOperand(OpBuilder &builder, Location loc, Value x, int64_t s) {
  if (auto transpose = x.getDefiningOp<linalg::TransposeOp>()) {
    Value packed = packOperand(builder, loc, transpose.getInput(), s);
    auto type = cast<RankedTensorType>(transpose->getResult(0).getType());
    Type fp8 = builder.getType<Float8E4M3FNType>();
    Value empty = tensor::EmptyOp::create(builder, loc, type.getShape(), fp8);
    return linalg::TransposeOp::create(builder, loc, packed, empty,
                                       transpose.getPermutation())
        ->getResult(0);
  }
  int64_t code = std::clamp(s, kPackMinExponent, kPackMaxExponent);
  if (code != s)
    x = scaleBy(builder, loc, x, code - s).getResult(0);
  return mapElements(
             builder, loc, x, builder.getType<Float8E4M3FNType>(),
             [&](OpBuilder &b, Location l, Value element) -> Value {
               if (code != 0)
                 element = arith::DivFOp::create(
                     b, l, element,
                     arith::ConstantOp::create(
                         b, l, cast<TypedAttr>(bf16PowerOfTwo(b, code))));
               return arith::TruncFOp::create(
                   b, l, b.getType<Float8E4M3FNType>(), element);
             })
      .getResult(0);
}

// A matmul with BF16 operands (the quantized dots).
bool isBf16Matmul(linalg::MatmulOp matmul) {
  return getElementTypeOrSelf(matmul.getInputs()[0].getType()).isBF16();
}

// The matmul that produced `matmul`'s accumulator, if it is a quantized one
// (a K chain's previous step).
linalg::MatmulOp previousStep(linalg::MatmulOp matmul) {
  auto previous = matmul.getOutputs()[0].getDefiningOp<linalg::MatmulOp>();
  return previous && isBf16Matmul(previous) ? previous : nullptr;
}

LogicalResult quantizeDots(ModuleOp module) {
  if (tta::numericsOption(module, "dot_bf16_operands") != "quantize_fp8")
    return success();
  llvm::StringMap<std::pair<int64_t, int64_t>> scales =
      tta::dotFp8Scales(module);
  SmallVector<linalg::MatmulOp> matmuls;
  module.walk([&](linalg::MatmulOp matmul) {
    if (isBf16Matmul(matmul))
      matmuls.push_back(matmul);
  });
  // Checks first, while the chain's matmuls are still the BF16 ones.
  // exponents: s_x and s_w of each quantized matmul. The accumulator is a +0
  // fill or the previous step of a K chain, which must carry the same exponent
  // sum, since only the chain's last step is rescaled; a bias would be summed
  // unscaled.
  DenseMap<Operation *, std::pair<int64_t, int64_t>> exponents;
  for (linalg::MatmulOp matmul : matmuls) {
    std::string loc = tta::locationKey(matmul.getLoc());
    auto found = scales.find(loc);
    if (found == scales.end()) {
      tta::emitUnsupported(matmul,
                           "has no dot_fp8_scales entry for loc " + loc);
      return failure();
    }
    exponents[matmul] = found->second;
  }
  for (linalg::MatmulOp matmul : matmuls) {
    auto [sx, sw] = exponents[matmul];
    if (linalg::MatmulOp previous = previousStep(matmul)) {
      auto [px, pw] = exponents[previous];
      if (px + pw != sx + sw) {
        tta::emitUnsupported(matmul,
                             "a quantized dot chained onto another with a "
                             "different s_x + s_w; only the chain's last step "
                             "is rescaled, so every step needs the same sum");
        return failure();
      }
    } else if (auto fill =
                   matmul.getOutputs()[0].getDefiningOp<linalg::FillOp>();
               !fill || !matchPattern(fill.getInputs()[0], m_AnyZeroFloat())) {
      tta::emitUnsupported(
          matmul, "a quantized dot's accumulator must be +0 or another "
                  "quantized dot; only the chain's last step is rescaled, so a "
                  "bias in the accumulator (Triton folds an f32 acc + bias "
                  "there) would be added unscaled; add the bias after a BF16 "
                  "cast of the dot instead");
      return failure();
    }
  }
  llvm::SmallPtrSet<Operation *, 8> chained;
  for (linalg::MatmulOp matmul : matmuls)
    if (linalg::MatmulOp previous = previousStep(matmul))
      chained.insert(previous);

  for (linalg::MatmulOp matmul : matmuls) {
    auto [sx, sw] = exponents[matmul];
    OpBuilder builder(matmul);
    Location loc = matmul.getLoc();
    Value a = packOperand(builder, loc, matmul.getInputs()[0], sx);
    Value b = packOperand(builder, loc, matmul.getInputs()[1], sw);
    bool lastStep = !chained.contains(matmul);
    // The named op's body casts its operand type, so it is rebuilt on the FP8
    // operands rather than retyped in place.
    auto fp8 = linalg::MatmulOp::create(
        builder, loc, TypeRange{matmul.getResult(0).getType()},
        ValueRange{a, b}, ValueRange{matmul.getOutputs()[0]});
    for (NamedAttribute attr : matmul->getDiscardableAttrs())
      fp8->setAttr(attr.getName(), attr.getValue());
    matmul.getResult(0).replaceAllUsesWith(fp8.getResult(0));
    matmul.erase();

    // The last step of a chain multiplies the result by 2^(s_x+s_w): one
    // multiply, or two when the sum is outside the normal BF16 powers of two.
    // A sum of 0 needs none. A sum below -252 is clamped: that product is
    // below 2^-229 for any result a K chain of E4M3 products can reach, which
    // BF16 flushes anyway.
    int64_t sum = sx + sw;
    if (!lastStep || sum == 0)
      continue;
    builder.setInsertionPointAfter(fp8);
    int64_t first = std::clamp(sum, kMinNormalExponent, kMaxNormalExponent);
    int64_t second =
        std::clamp(sum - first, kMinNormalExponent, kMaxNormalExponent);
    linalg::GenericOp rescaled = scaleBy(builder, loc, fp8.getResult(0), first);
    Value last = rescaled.getResult(0);
    if (second != 0)
      last = scaleBy(builder, loc, last, second).getResult(0);
    fp8.getResult(0).replaceAllUsesExcept(last, rescaled);
  }
  return success();
}

// This pass retypes FP8 and BF16 sources only: converting an f32 kernel
// changes its results. Pass 1 rejects f32 sources too, with the kernel's source
// line; this is the check of the pass that would lower them, so the rule holds
// when pass 5 runs alone.
LogicalResult checkSources(ModuleOp module) {
  bool failed = false;
  module.walk([&](LoadOp load) {
    Type source =
        cast<PointerType>(getElementTypeOrSelf(load.getPtr().getType()))
            .getPointeeType();
    if (source.isF32()) {
      tta::emitUnsupported(load, "f32 inputs are not supported yet; use fp8 or "
                                 "bf16");
      failed = true;
    }
  });
  return ::mlir::failure(failed);
}

struct LegalizeDtypes : impl::LegalizeDtypesBase<LegalizeDtypes> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(checkSources(module)))
      return signalPassFailure();
    llvm::SmallPtrSet<Operation *, 16> keep;
    castStoredValues(module, keep);
    if (failed(retype(module, keep)) || failed(quantizeDots(module)))
      return signalPassFailure();
    eraseIdentityGenerics(module);
  }
};

} // namespace

} // namespace mlir::triton
