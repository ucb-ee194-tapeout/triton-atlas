// Pass 1's checks that depend on the numerics profile or on the rule chosen
// for an op (ValidateTTIR.h). Conditions.cpp holds the ones that don't: its
// checks also answer "is this op legal?", which has no profile to ask.
#include "ValidateTTIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::validate {

namespace {

// Whether `value` is produced by a tt.dot: directly, or as the result of a
// loop whose yield is. The loop case is a K loop's final sum.
bool producedByDot(Value value) {
  if (value.getDefiningOp<DotOp>())
    return true;
  auto result = dyn_cast<OpResult>(value);
  auto loop = result ? dyn_cast<scf::ForOp>(result.getOwner()) : nullptr;
  return loop && producedByDot(loop.getTiedLoopYieldedValue(
                                       loop.getTiedLoopRegionIterArg(result))
                                   ->get());
}

// The loop and iteration argument if `value` is a loop's iter_arg.
std::optional<std::pair<scf::ForOp, BlockArgument>> asIterArg(Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg)
    return std::nullopt;
  auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
  if (!loop || arg == loop.getInductionVar())
    return std::nullopt;
  return std::make_pair(loop, arg);
}

// Whether a K loop's initial value is a +0 constant. A nested K loop may start
// from the iter_arg of the loop around it, when that iter_arg feeds only this
// loop, that loop yields this loop's only result, and it starts from +0 in
// turn: the sum still runs in order and no op reads a partial sum.
bool startsFromZero(Value init, scf::ForOp inner) {
  if (matchPattern(init, m_PosZeroFloat()))
    return true;
  auto outer = asIterArg(init);
  if (!outer || inner.getNumResults() != 1)
    return false;
  auto [loop, arg] = *outer;
  return arg.hasOneUse() &&
         loop.getTiedLoopYieldedValue(arg)->get().getDefiningOp() == inner &&
         startsFromZero(loop.getTiedLoopInit(arg)->get(), loop);
}

// The constant `value` is, looking through the tt.splat and tt.broadcast that
// spread a scalar over a tensor. Null if it is anything else.
arith::ConstantOp constantBehind(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (!isa<SplatOp, BroadcastOp>(op))
      return dyn_cast<arith::ConstantOp>(op);
    value = op->getOperand(0);
  }
  return nullptr;
}

} // namespace

bool anyFloat(Attribute constant, function_ref<bool(const APFloat &)> test) {
  if (auto number = dyn_cast<FloatAttr>(constant))
    return test(number.getValue());
  if (auto dense = dyn_cast<DenseFPElementsAttr>(constant))
    return llvm::any_of(dense.getValues<APFloat>(), test);
  return false;
}

// The max and min ops, and a reduction that combines with one: the rules of
// these admit an infinity (every BF16 code but -0 and NaN). A masked load's
// `other` lands in the load's result, so its users count, as for a splat.
bool onlyMaxMinUsers(Value value) {
  return llvm::all_of(value.getUsers(), [](Operation *user) {
    if (isa<SplatOp, BroadcastOp, LoadOp>(user))
      return onlyMaxMinUsers(user->getResult(0));
    if (auto reduce = dyn_cast<ReduceOp>(user))
      user = &reduce.getCombineOp().front().front();
    return isa<arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp,
               arith::MinNumFOp>(user);
  });
}

LogicalResult checkTorchDot(DotOp dot, RuleEmitFn emit) {
  Value acc = dot.getC();
  if (matchPattern(acc, m_PosZeroFloat()))
    return success();
  // The accumulator is a loop's iter_arg, or the result of another dot.
  Value previous = acc;
  if (auto iterArg = asIterArg(acc)) {
    auto [loop, arg] = *iterArg;
    Value yielded = loop.getTiedLoopYieldedValue(arg)->get();
    Value init = loop.getTiedLoopInit(arg)->get();
    // A K loop step: this dot, directly in the body, is what the loop yields.
    if (dot->getBlock() == arg.getOwner() && yielded == dot.getResult()) {
      // Another op reading the partial sum would see torch's f32 value, while
      // Atlas holds a BF16 partial per K step.
      if (!arg.hasOneUse()) {
        emit("another op reads the K loop's partial sum. numerics_profile = "
             "torch keeps that sum in f32; Atlas keeps a BF16 partial, so the "
             "other op would see a different value",
             "export/tt.dot:f8.fusion");
        return failure();
      }
      if (startsFromZero(init, loop))
        return success();
      previous = init;
    } else {
      previous = yielded;
    }
  }
  if (producedByDot(previous)) {
    emit("adds the result of another tt.dot into this accumulator (a sum of "
         "two matmuls, or a K loop that was unrolled by hand). "
         "numerics_profile = torch rounds each matmul separately and joins "
         "them with one add; that is not lowered yet. Only an scf.for K loop "
         "with one tt.dot per iteration is accepted",
         "export/tt.dot:f8.fusion");
    return failure();
  }
  emit("its accumulator is not a +0 constant or a K loop that starts from +0 "
       "(a bias or a residual). numerics_profile = torch needs the exact "
       "BF16 add for it, which is pending; the VPU add truncates, so it "
       "would give a different result",
       "torch/arith.addf:bf16.result");
  return failure();
}

LogicalResult checkRuleDomain(Operation *op, StringRef rule, RuleEmitFn emit) {
  // A cast to BF16 is exact only on the BF16 readout of a matmul.
  // The f32 values a BF16 op rounds once (add, mul, div of BF16-derived
  // operands) join this domain with the split's lowering.
  if (rule == "torch/arith.truncf:f32->bf16.result" ||
      rule == "torch/tt.fp_to_fp:f32->bf16.result") {
    if (producedByDot(op->getOperand(0)))
      return success();
    emit("rounds an f32 value that is not a tl.dot result; the MXU's BF16 "
         "readout is the only f32 value known to be exactly BF16",
         rule);
    return failure();
  }
  // An f32 constant is kept only when BF16 holds it exactly, so pass 5's
  // rounding changes nothing.
  if (rule == "triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse") {
    auto value = cast<arith::ConstantOp>(op).getValue();
    auto exact = [](const APFloat &number) {
      APFloat copy = number;
      bool lost;
      copy.convert(APFloat::BFloat(), APFloat::rmNearestTiesToEven, &lost);
      return !lost;
    };
    bool ok = true;
    if (auto number = dyn_cast<FloatAttr>(value))
      ok = exact(number.getValue());
    else if (auto dense = dyn_cast<DenseFPElementsAttr>(value))
      ok = llvm::all_of(dense.getValues<APFloat>(), exact);
    if (ok)
      return success();
    emit("an f32 constant that BF16 can't hold exactly; Atlas has no f32 "
         "datapath, so rounding it would change the value",
         rule);
    return failure();
  }
  // torch's max and min treat -0 and +0 as equal; the VPU orders -0 below +0
  // (hw/vmaximum.bf16.compare). A -0 constant operand is outside the domain.
  if (rule == "torch/arith.maximumf:bf16.result" ||
      rule == "torch/arith.maxnumf:bf16.result" ||
      rule == "torch/arith.minimumf:bf16.result" ||
      rule == "torch/arith.minnumf:bf16.result") {
    for (Value operand : op->getOperands()) {
      arith::ConstantOp constant = constantBehind(operand);
      if (constant && anyFloat(constant.getValue(), [](const APFloat &number) {
            return number.isNegZero();
          })) {
        emit("a -0 constant operand; torch's max and min treat -0 and +0 as "
             "equal, the VPU orders -0 below +0",
             rule);
        return failure();
      }
    }
  }
  return success();
}

} // namespace mlir::triton::validate
