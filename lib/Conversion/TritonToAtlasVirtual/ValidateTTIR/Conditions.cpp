// Pass 1's conditions on legal ops (the "accepted only ..." rows of the op
// inventory). Each check reports its reason through `emit` when given one, the
// way MLIR verifiers do, so one function answers both "is it legal?" (the
// ConversionTarget's callback) and "why not?" (the error).
#include "ValidateTTIR.h"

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

LogicalResult checkLoad(LoadOp load, EmitFn emit) {
  if (!isa<RankedTensorType>(load.getType()))
    return fail(emit, "a scalar load; Atlas loads whole tiles");
  Type dtype = pointee(load.getPtr());
  if (dtype.isF32())
    return fail(emit, "an f32 source; Atlas has no f32 datapath and no "
                      "precision policy allows one yet");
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

// BF16 to f32 or back. FP8 is out until a rule picks the scale code (FP8
// E4M3 saturates above 448). Narrowing must round to nearest even: that is
// what arith.truncf (pass 3) and Atlas do, so another tt.fp_to_fp rounding
// would change results silently.
LogicalResult checkConversion(Operation *op, EmitFn emit) {
  Type from = getElementTypeOrSelf(op->getOperand(0).getType());
  Type to = getElementTypeOrSelf(op->getResult(0).getType());
  if (!(from.isBF16() && to.isF32()) && !(from.isF32() && to.isBF16()))
    return fail(emit, "converts " + printed(from) + " to " + printed(to) +
                          "; only BF16 <-> f32 is accepted (no FP8 "
                          "scale-code rule yet)");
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
// load; a BF16 operand is accepted only under dot_bf16_operands =
// quantize_fp8, where pass 5 packs both operands to FP8 (rule triton-atlas/
// tt.dot:bf16.result@dot_bf16_operands=quantize_fp8) and the dot needs a
// dot_fp8_scales entry for its loc. Triton's dot accumulates in f32; pass 5
// keeps that type as a label for the MXU accumulator (BF16 in hardware,
// rounded after every step on MXU0) and reads it out as BF16.
LogicalResult checkDot(DotOp dot, EmitFn emit) {
  bool quantize = quantizesBf16Dots(dot);
  SmallVector<bool> bf16;
  for (Value operand : {dot.getA(), dot.getB()}) {
    Type element = getElementTypeOrSelf(operand.getType());
    bf16.push_back(element.isBF16() && quantize);
    if (!isa<Float8E4M3FNType>(element) && !bf16.back())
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
  if (!isa<Float8E4M3FNType>(element) &&
      !(element.isBF16() && quantizesBf16Dots(trans)))
    return fail(emit, "transposes " + printed(element) +
                          "; Atlas transposes FP8 only");
  for (OpOperand &use : trans->getUses())
    if (!isa<DotOp>(use.getOwner()) || use.getOperandNumber() != 1)
      return fail(emit, "the transpose feeds something other than a tt.dot's "
                        "second operand; Atlas transposes FP8 weights only");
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
      .Case([&](GetProgramIdOp pid) { return checkProgramId(pid, emit); })
      .Case([&](ub::PoisonOp poison) { return checkPoison(poison, emit); })
      .Case([&](scf::ForOp loop) { return checkFor(loop, emit); })
      .Default([](Operation *) { return success(); });
}

} // namespace mlir::triton::validate
