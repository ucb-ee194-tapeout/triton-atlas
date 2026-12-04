// Pass 1's conditions on legal ops (the "accepted only ..." rows of the op
// inventory). Each check reports its reason through `emit` when given one, the
// way MLIR verifiers do, so one function answers both "is it legal?" (the
// ConversionTarget's callback) and "why not?" (the error).
#include "ValidateTTIR.h"

#include "triton-atlas/Conversion/TritonToAtlasVirtual/E4M3RoundTrip.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/UnitDims.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::triton::validate {

// The symbol list here must match the `Site_tt_extern_elementwise_*` records in
// include/triton-atlas/Target/Numerics/Numerics.td, which name the same symbols
// (the site key is "<math op>:f32" below); add a symbol in both places.
StringRef externMathOp(ExternElementwiseOp ext) {
  if (!getElementTypeOrSelf(ext->getResult(0).getType()).isF32())
    return "";
  return llvm::StringSwitch<StringRef>(ext.getSymbol())
      .Case("__nv_expf", "math.exp")
      .Case("__nv_rsqrtf", "math.rsqrt")
      .Default("");
}

namespace {

LogicalResult fail(EmitFn emit, const Twine &reason) {
  if (emit)
    emit(reason);
  return failure();
}

std::string printed(Type type) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << type;
  return text;
}

// Whether a value only feeds tl.assume: llvm.intr.assume directly, or the
// arith.cmpi that builds its condition. The inventory drops the assume.
bool onlyFeedsAssumes(Operation *op) {
  return llvm::all_of(op->getUsers(), [](Operation *user) {
    if (isa<LLVM::AssumeOp>(user))
      return true;
    return isa<arith::CmpIOp>(user) && onlyFeedsAssumes(user);
  });
}

// Scalar arguments may be unused (Inductor passes sizes it doesn't read) or
// only feed a tl.assume.
// - atlas-hw: vpu_splat takes its value as constant bits, so a float has no
//   path into Atlas as data.
// - An integer (a size, a stride, a loop bound) needs specialization first:
//   the supported subset has constant sizes and strides only, and no pass
//   evaluates a runtime offset or trip count yet.
LogicalResult checkFunc(FuncOp func, EmitFn emit) {
  for (BlockArgument arg : func.getArguments()) {
    bool usedOutsideAssumes = llvm::any_of(arg.getUsers(), [](Operation *user) {
      return !isa<arith::CmpIOp>(user) || !onlyFeedsAssumes(user);
    });
    if (!usedOutsideAssumes)
      continue;
    std::string which = "uses the runtime scalar argument #" +
                        std::to_string(arg.getArgNumber());
    if (isa<FloatType>(arg.getType()))
      return fail(emit, which + " as data; vpu_splat needs constant bits");
    if (isa<IntegerType>(arg.getType()))
      return fail(emit, which + " (a size, stride or bound); only constant "
                                "sizes and strides until specialization "
                                "exists");
  }
  return success();
}

// Whether `use` is a tl.dot_scaled's lhs or rhs operand (not an acc or scale).
bool isDotScaledOperand(OpOperand &use) {
  auto dot = dyn_cast<DotScaledOp>(use.getOwner());
  return dot && (use.get() == dot.getA() || use.get() == dot.getB());
}

// Whether `use` is a tl.dot_scaled's lhs or rhs scale.
bool isDotScaledScale(OpOperand &use) {
  auto dot = dyn_cast<DotScaledOp>(use.getOwner());
  return dot && (use.get() == dot.getAScale() || use.get() == dot.getBScale());
}

// Whether `cast` is a tt.bitcast of uint8 codes to E4M3 that only feeds
// tl.dot_scaled operands.
bool isE4M3OperandCast(Operation *op) {
  auto cast = dyn_cast<BitcastOp>(op);
  return cast && isa<Float8E4M3FNType>(getElementTypeOrSelf(cast.getType())) &&
         !cast->use_empty() &&
         llvm::all_of(cast->getUses(), isDotScaledOperand);
}

// Whether a uint8 value reaches a tl.dot_scaled the only ways Atlas has a
// meaning for: as E4M3 codes (tt.bitcast, possibly after a tt.trans) of an
// operand, or as a scale, directly or through a tt.broadcast. What each op
// requires beyond that is checked on that op and on the tt.dot_scaled.
bool feedsOnlyDotScaled(Operation *op) {
  return !op->use_empty() && llvm::all_of(op->getUses(), [](OpOperand &use) {
    Operation *user = use.getOwner();
    if (isDotScaledScale(use) || isE4M3OperandCast(user))
      return true;
    if (auto trans = dyn_cast<TransOp>(user))
      return !trans->use_empty() &&
             llvm::all_of(trans->getUsers(), isE4M3OperandCast);
    if (auto broadcast = dyn_cast<BroadcastOp>(user))
      return !broadcast->use_empty() &&
             llvm::all_of(broadcast->getUses(), isDotScaledScale);
    return false;
  });
}

// A uint8 load is the E4M3 codes of a tl.dot_scaled operand (read through
// tt.bitcast) or its E8M0 scale codes (rule triton-atlas/tt.load:u8.result);
// the host packer converts them, so the load itself must be unmasked and read
// a kernel argument (pass 6 proves the pointer).
LogicalResult checkU8Load(LoadOp load, EmitFn emit) {
  if (load.getMask())
    return fail(emit, "a masked uint8 load; a tl.dot_scaled operand or scale "
                      "is loaded whole");
  if (!feedsOnlyDotScaled(load))
    return fail(emit, "loads uint8 for something other than a tl.dot_scaled "
                      "operand or scale; a uint8 load must reach tl.dot_scaled "
                      "through a tt.bitcast to f8E4M3FN (an operand) or "
                      "directly as a scale");
  return success();
}

LogicalResult checkLoad(LoadOp load, EmitFn emit) {
  if (!isa<RankedTensorType>(load.getType()))
    return fail(emit, "a scalar load; Atlas loads whole tiles");
  Type dtype = pointee(load.getPtr());
  if (dtype.isF32())
    return fail(emit, "an f32 source; Atlas has no f32 datapath and no "
                      "precision policy allows one yet");
  if (dtype.isInteger(8))
    return checkU8Load(load, emit);
  if (!isa<Float8E4M3FNType>(dtype) && !dtype.isBF16())
    return fail(emit, "loads " + printed(dtype) +
                          "; Atlas loads FP8 E4M3 or BF16 only");
  return success();
}

LogicalResult checkStore(StoreOp store, EmitFn emit) {
  if (!isa<RankedTensorType>(store.getValue().getType()))
    return fail(emit, "a scalar store; Atlas stores whole tiles");
  Type dtype = pointee(store.getPtr());
  if (!dtype.isBF16() && !dtype.isF32())
    return fail(emit, "stores " + printed(dtype) +
                          "; Atlas writes BF16, which the driver converts to "
                          "f32 only");
  return success();
}

// BF16 to f32 or back, and two FP8 cases. A tt.fp_to_fp from BF16 to E4M3 whose
// every use is a tt.dot operand, directly (rule
// triton-atlas/tt.fp_to_fp:bf16->f8.result: one PACK with scale code 127; a
// static scale is the kernel's own power-of-two multiply before the cast). And
// an E4M3 value widened to f32 and narrowed to BF16 only to reach tt.dot
// operands (E4M3RoundTrip.h; rule triton-atlas/tt.fp_to_fp:f8->f32.result):
// pass 2 removes the pair. Any other FP8 value (a store, arith.truncf, an f32
// source, E5M2) has no lowering.
// Narrowing must round to nearest even: that is what arith.truncf (pass 3) and
// Atlas do, so another tt.fp_to_fp rounding would change results silently.
LogicalResult checkConversion(Operation *op, EmitFn emit) {
  Type from = getElementTypeOrSelf(op->getOperand(0).getType());
  Type to = getElementTypeOrSelf(op->getResult(0).getType());
  if (auto fpToFp = dyn_cast<FpToFpOp>(op);
      fpToFp && from.isBF16() && isa<Float8E4M3FNType>(to)) {
    // Triton's verifier requires a rounding mode on a downcast.
    if (RoundingMode rounding = *fpToFp.getRounding();
        rounding != RoundingMode::RTNE)
      return fail(emit, "narrows with rounding " +
                            stringifyRoundingMode(rounding) +
                            "; Atlas rounds to nearest even (rtne) only");
    for (OpOperand &use : fpToFp->getUses())
      if (!isa<DotOp>(use.getOwner()) || use.getOperandNumber() > 1)
        return fail(emit, "an FP8 value must feed tt.dot operands directly; "
                          "an FP8 store or any other use has no lowering");
    return success();
  }
  if (isa<FpToFpOp>(op) && isa<Float8E4M3FNType>(from) && to.isF32()) {
    Operation *user = op->hasOneUse() ? *op->user_begin() : nullptr;
    if (!user || user->getNumResults() != 1 ||
        !e4m3RoundTripSource(user->getResult(0)))
      return fail(emit, "widens f8E4M3FN to f32 for something other than a "
                        "cast to BF16 used only as tt.dot operands (through "
                        "size-1 reshapes, then at most one transpose into the "
                        "second operand); an FP8 value has no other lowering");
    return success();
  }
  if (!(from.isBF16() && to.isF32()) && !(from.isF32() && to.isBF16()))
    return fail(emit, "converts " + printed(from) + " to " + printed(to) +
                          "; only BF16 <-> f32, BF16 -> FP8 E4M3 for a tt.dot "
                          "operand and FP8 E4M3 -> f32 -> BF16 for tt.dot "
                          "operands are accepted");
  bool narrowing = from.isF32() && to.isBF16();
  if (auto fpToFp = dyn_cast<FpToFpOp>(op); fpToFp && narrowing)
    if (std::optional<RoundingMode> rounding = fpToFp.getRounding();
        rounding && *rounding != RoundingMode::RTNE)
      return fail(emit, "narrows with rounding " +
                            stringifyRoundingMode(*rounding) +
                            "; Atlas rounds to nearest even (rtne) only");
  return success();
}

// Whether a tt.reduce's body is one combine Atlas's VPU reduces a row with:
// add, max or min of the two block arguments, returned as is (atlas-hw:
// virtual IR's row reductions, per the op inventory).
bool isRowCombine(ReduceOp reduce) {
  Block &body = reduce.getCombineOp().front();
  if (body.getOperations().size() != 2)
    return false;
  Operation *combine = &body.front();
  // unverified: maximumf/minimumf (NaN wins) and maxnumf/minnumf (number
  // wins) are both accepted; which one the VPU's max matches isn't checked.
  if (!isa<arith::AddFOp, arith::MaxNumFOp, arith::MinNumFOp, arith::MaximumFOp,
           arith::MinimumFOp>(combine))
    return false;
  auto args = body.getArguments();
  bool onArgs =
      (combine->getOperand(0) == args[0] &&
       combine->getOperand(1) == args[1]) ||
      (combine->getOperand(0) == args[1] && combine->getOperand(1) == args[0]);
  return onArgs && body.getTerminator()->getOperand(0) == combine->getResult(0);
}

LogicalResult checkReduce(ReduceOp reduce, EmitFn emit) {
  auto type = cast<RankedTensorType>(reduce.getSrcs()[0].getType());
  if (type.getRank() != 2 || reduce.getAxis() != 1)
    return fail(emit, "reduces axis " + Twine(reduce.getAxis()) + " of a " +
                          Twine(type.getRank()) +
                          "-D tensor; Atlas reduces rows of a 2-D tile only "
                          "(axis 1)");
  if (reduce.getNumOperands() != 1 || !isRowCombine(reduce))
    return fail(emit,
                "the combine is not one float add, max or min of one tensor");
  return success();
}

// Whether dot_bf16_operands = quantize_fp8 is in effect, which lets a BF16 dot
// operand through to pass 5.
bool quantizesBf16Dots(Operation *op) {
  return ttatlas::numericsOption(op->getParentOfType<ModuleOp>(),
                                 "dot_bf16_operands") == "quantize_fp8";
}

// atlas-hw: the MXU multiplies FP8 E4M3 tiles. An FP8 operand comes from a
// load, or is an E4M3 value cast to BF16 that pass 2 feeds as FP8
// (E4M3RoundTrip.h); any other BF16 operand is accepted only under
// dot_bf16_operands = quantize_fp8, where pass 5 packs both operands to FP8
// (rule triton-atlas/ tt.dot:bf16.result@dot_bf16_operands=quantize_fp8) and
// the dot needs a dot_fp8_scales entry for its loc. Triton's dot accumulates in
// f32; pass 5 keeps that type as a label for the MXU accumulator (BF16 in
// hardware, rounded after every step on MXU0) and reads it out as BF16.
LogicalResult checkDot(DotOp dot, EmitFn emit) {
  bool quantize = quantizesBf16Dots(dot);
  SmallVector<bool> bf16;
  for (Value operand : {dot.getA(), dot.getB()}) {
    Type element = getElementTypeOrSelf(operand.getType());
    // An E4M3 value cast to BF16 on its way here is read as FP8 (pass 2).
    bool e4m3 = isa<Float8E4M3FNType>(element) ||
                e4m3OperandSource(operand, operand == dot.getB());
    bf16.push_back(!e4m3 && element.isBF16() && quantize);
    if (!e4m3 && !bf16.back())
      return fail(emit, "multiplies " + printed(element) +
                            "; Atlas's MXU takes FP8 E4M3 only");
  }
  if (bf16[0] != bf16[1])
    return fail(emit, "multiplies FP8 and BF16 operands; "
                      "dot_bf16_operands = quantize_fp8 needs both BF16");
  bool bf16Operands = bf16[0];
  if (bf16Operands) {
    std::string loc = ttatlas::locationKey(dot.getLoc());
    if (!ttatlas::dotFp8Scales(dot->getParentOfType<ModuleOp>()).count(loc))
      return fail(emit, "has no dot_fp8_scales entry for loc " + loc);
  }
  Type result = getElementTypeOrSelf(dot.getType());
  if (!result.isF32())
    return fail(emit, "accumulates in " + printed(result) +
                          "; pass 5 expects Triton's f32 dot result");
  return success();
}

// atlas-hw: the XLU transposes FP8 only, and only as a matmul weight (the
// dot's second operand; slot role weight_fp8_kn). Under dot_bf16_operands =
// quantize_fp8 a BF16 transpose feeding a dot is accepted: pass 5 packs
// before the transpose, so the XLU still transposes FP8.
LogicalResult checkTrans(TransOp trans, EmitFn emit) {
  Type element = getElementTypeOrSelf(trans.getType());
  // A uint8 weight is transposed before tl.dot_scaled bitcasts it to FP8;
  // pass 2 moves the bitcast in front, so the XLU still transposes FP8.
  if (element.isInteger(8)) {
    if (trans->use_empty() ||
        !llvm::all_of(trans->getUsers(), isE4M3OperandCast))
      return fail(emit, "transposes uint8 for something other than a "
                        "tl.dot_scaled operand (a tt.bitcast to f8E4M3FN); "
                        "Atlas transposes FP8 only");
    // Like the FP8 rule below: only the rhs, which the XLU reads as a weight.
    for (Operation *user : trans->getUsers())
      if (!llvm::all_of(user->getUses(), [](OpOperand &use) {
            auto dot = dyn_cast<DotScaledOp>(use.getOwner());
            return dot && use.get() == dot.getB();
          }))
        return fail(emit, "the uint8 transpose feeds the lhs of a "
                          "tl.dot_scaled; Atlas transposes FP8 weights only "
                          "(the second operand)");
    return success();
  }
  // An E4M3 value cast to BF16 is transposed as FP8 once pass 2 removes the
  // casts (E4M3RoundTrip.h).
  if (!isa<Float8E4M3FNType>(element) &&
      !(element.isBF16() && quantizesBf16Dots(trans)) &&
      !(element.isBF16() && e4m3OperandSource(trans.getSrc(), false)))
    return fail(emit, "transposes " + printed(element) +
                          "; Atlas transposes FP8 only");
  for (OpOperand &use : trans->getUses())
    if (!isa<DotOp, DotScaledOp>(use.getOwner()) || use.getOperandNumber() != 1)
      return fail(emit, "the transpose feeds something other than a tt.dot's "
                        "or tt.dot_scaled's second operand; Atlas transposes "
                        "FP8 weights only");
  return success();
}

// A reshape that only adds or drops size-1 dimensions moves no element:
// Inductor builds its pointer trees at rank 3 and reshapes the loaded tile to
// 2-D. Pass 2 removes it by moving it to the loads and stores (Normalize.cpp),
// and refuses a reshape it can't remove. Any other reshape moves data and has
// no pattern.
LogicalResult checkReshape(ReshapeOp reshape, EmitFn emit) {
  if (!onlyMovesUnitDims(reshape.getSrc().getType(), reshape.getType()))
    return fail(emit, "no lowering yet: this reshape moves elements; only one "
                      "that adds or drops size-1 dimensions is accepted (pass "
                      "2 removes it)");
  return success();
}

// The one tt.bitcast Atlas has a meaning for: the uint8 codes of a
// tl.dot_scaled operand read as E4M3 (Triton emits it, semantic.py
// _bitcast_to_fp_type), from a uint8 load directly or through a uint8
// transpose of one. Any other bitcast, a pointer cast included, has none.
LogicalResult checkBitcast(BitcastOp cast, EmitFn emit) {
  Value source = cast.getSrc();
  if (auto trans = source.getDefiningOp<TransOp>())
    source = trans.getSrc();
  bool u8ToFp8 =
      getElementTypeOrSelf(cast.getSrc().getType()).isInteger(8) &&
      isa<Float8E4M3FNType>(getElementTypeOrSelf(cast.getType())) &&
      source.getDefiningOp<LoadOp>() &&
      llvm::all_of(cast->getUses(), [](OpOperand &use) {
        return isa<DotScaledOp>(use.getOwner()) && use.getOperandNumber() < 2;
      });
  if (!u8ToFp8)
    return fail(emit, "a bitcast other than a loaded uint8 tl.dot_scaled "
                      "operand read as E4M3 codes has no Atlas meaning");
  return success();
}

// tl.dot_scaled on e4m3 operands (rules triton-atlas/tt.dot_scaled:e4m3:e4m3.
// result@matmul_unit=mxu1 and its mxu0 refusal, chosen in recordRules; any
// other format is refused there by tt.dot_scaled:other.support). Accepted when
// fast_math is off, the acc is the zero splat Triton builds when the author
// passes none (semantic.py:1731-1733 in Triton 3.9.0), and each scale is
// constant along K. A scale that varies along K, or any other acc, has no
// lowering.
LogicalResult checkDotScaled(DotScaledOp dot, EmitFn emit) {
  if (dot.getAElemType() != ScaleDotElemType::E4M3 ||
      dot.getBElemType() != ScaleDotElemType::E4M3)
    return success();
  if (dot.getFastMath())
    return fail(emit, "fast_math = true; only the exact scaling has a "
                      "lowering");
  if (!matchPattern(dot.getC(), m_AnyZeroFloat()))
    return fail(emit, "accumulates onto an acc; only Triton's zero splat acc "
                      "has a lowering");
  if (cast<RankedTensorType>(dot.getType()).getRank() != 2)
    return fail(emit, "a batched tl.dot_scaled has no lowering");
  for (auto [scale, which] :
       {std::pair{dot.getAScale(), "lhs"}, std::pair{dot.getBScale(), "rhs"}})
    if (ScaleOperand operand = classifyScale(scale);
        operand.kind == ScaleOperand::Refused)
      return fail(emit, Twine("the ") + which + " scale " + operand.why);
  return success();
}

// Any symbol or type externMathOp does not know is legal here and refused in
// recordRules by the other.support rule, which names the symbol. What this
// checks is the shape of the two known calls: pure, one operand.
LogicalResult checkExtern(ExternElementwiseOp ext, EmitFn emit) {
  if (externMathOp(ext).empty())
    return success();
  if (!ext.getPure())
    return fail(emit, "the call of " + ext.getSymbol().str() +
                          " is not pure; Atlas has no side effects to give it");
  if (ext->getNumOperands() != 1)
    return fail(emit, ext.getSymbol().str() + " takes one operand");
  return success();
}

LogicalResult checkPoison(ub::PoisonOp poison, EmitFn emit) {
  if (poison->use_empty())
    return success();
  return fail(emit, "a used poison value has no Atlas meaning");
}

// Pass 2 unrolls the loop fully, which needs a constant trip count.
LogicalResult checkFor(scf::ForOp loop, EmitFn emit) {
  std::optional<int64_t> step = getConstantIntValue(loop.getStep());
  if (!getConstantIntValue(loop.getLowerBound()) ||
      !getConstantIntValue(loop.getUpperBound()) || !step)
    return fail(emit, "runtime trip count; pass 2 unrolls constant-trip loops "
                      "only (atlas-mlir accepts only constant DMA addresses)");
  if (*step <= 0)
    return fail(emit,
                "the step is not positive, so the loop can't be unrolled");
  return success();
}

// Whether every use of `op`'s results is address or mask math: integer
// arithmetic, splat, broadcast, expand_dims, addptr, compare and, an assume or
// a loop bound, ending in a load or store's pointer or mask. Pass 6 then says
// why it can't evaluate a program id there.
bool feedsAddressing(Operation *op) {
  return llvm::all_of(op->getUses(), [](OpOperand &use) {
    Operation *user = use.getOwner();
    Value operand = use.get();
    if (auto load = dyn_cast<LoadOp>(user))
      return operand == load.getPtr() || operand == load.getMask();
    if (auto store = dyn_cast<StoreOp>(user))
      return operand == store.getPtr() || operand == store.getMask();
    if (isa<LLVM::AssumeOp>(user))
      return true;
    // A loop bound is rejected by the loop's own condition.
    if (auto loop = dyn_cast<scf::ForOp>(user))
      return operand == loop.getLowerBound() ||
             operand == loop.getUpperBound() || operand == loop.getStep();
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::CmpIOp,
            arith::AndIOp, SplatOp, BroadcastOp, ExpandDimsOp, AddPtrOp>(user))
      return feedsAddressing(user);
    return false;
  });
}

// A program id is not an Atlas value, so it can only index memory (pass 6
// rejects that for now); in compute it would only fail late, in pass 7.
LogicalResult checkProgramId(GetProgramIdOp pid, EmitFn emit) {
  if (feedsAddressing(pid))
    return success();
  return fail(emit, "compute that uses a program ID is not supported yet");
}

} // namespace

// How a scale operand reaches the kernel; see ScaleOperand in ValidateTTIR.h.
// Every scale holds one code per row (or column) and is constant along K, the
// group of 32 that Triton's deduce_scale_factor gives an e4m3 operand.
ScaleOperand classifyScale(Value scale) {
  ScaleOperand out;
  if (!scale) {
    out.kind = ScaleOperand::Constant; // None: code 127, scale 1
    return out;
  }
  auto refuse = [&](const Twine &why) {
    out.kind = ScaleOperand::Refused;
    out.why = why.str();
    return out;
  };
  auto type = cast<RankedTensorType>(scale.getType());
  if (!type.getElementType().isInteger(8) || type.getRank() != 2)
    return refuse("is not a 2-D uint8 tensor");
  Operation *def = scale.getDefiningOp();
  if (auto constant = dyn_cast_or_null<arith::ConstantOp>(def)) {
    DenseIntElementsAttr dense;
    if (!matchPattern(constant.getResult(), m_Constant(&dense)) ||
        !dense.isSplat())
      return refuse("is a constant that is not a splat; a per-row or "
                    "per-column constant scale has no lowering (constant "
                    "slots hold BF16 tiles only)");
    out.kind = ScaleOperand::Constant;
    out.code =
        static_cast<uint8_t>(dense.getSplatValue<APInt>().getZExtValue());
    return out;
  }
  // K = 32 n with one code per row: the broadcast of an [R, 1] scale.
  if (auto broadcast = dyn_cast_or_null<BroadcastOp>(def)) {
    if (cast<RankedTensorType>(broadcast.getSrc().getType()).getDimSize(1) != 1)
      return refuse("varies along K; only a scale constant along K has a "
                    "lowering");
    return classifyScale(broadcast.getSrc());
  }
  if (auto load = dyn_cast_or_null<LoadOp>(def)) {
    Value pointers = load.getPtr();
    if (type.getDimSize(1) != 1) {
      auto broadcast = pointers.getDefiningOp<BroadcastOp>();
      if (!broadcast ||
          cast<RankedTensorType>(broadcast.getSrc().getType()).getDimSize(1) !=
              1)
        return refuse("varies along K; only a scale constant along K has a "
                      "lowering");
      pointers = broadcast.getSrc();
    }
    out.kind = ScaleOperand::Loaded;
    out.load = load;
    out.pointers = pointers;
    return out;
  }
  return refuse("is computed in the kernel; only a uint8 load from a kernel "
                "argument or a constant has a lowering");
}

LogicalResult checkConditions(Operation *op, EmitFn emit) {
  return TypeSwitch<Operation *, LogicalResult>(op)
      .Case([&](FuncOp func) { return checkFunc(func, emit); })
      .Case([&](LoadOp load) { return checkLoad(load, emit); })
      .Case([&](StoreOp store) { return checkStore(store, emit); })
      .Case<FpToFpOp, arith::ExtFOp, arith::TruncFOp>(
          [&](Operation *conversion) {
            return checkConversion(conversion, emit);
          })
      .Case([&](DotOp dot) { return checkDot(dot, emit); })
      .Case([&](ReduceOp reduce) { return checkReduce(reduce, emit); })
      .Case([&](ExternElementwiseOp ext) { return checkExtern(ext, emit); })
      .Case([&](TransOp trans) { return checkTrans(trans, emit); })
      .Case([&](ReshapeOp reshape) { return checkReshape(reshape, emit); })
      .Case([&](BitcastOp cast) { return checkBitcast(cast, emit); })
      .Case([&](DotScaledOp dot) { return checkDotScaled(dot, emit); })
      .Case([&](GetProgramIdOp pid) { return checkProgramId(pid, emit); })
      .Case([&](ub::PoisonOp poison) { return checkPoison(poison, emit); })
      .Case([&](scf::ForOp loop) { return checkFor(loop, emit); })
      .Default([](Operation *) { return success(); });
}

} // namespace mlir::triton::validate
