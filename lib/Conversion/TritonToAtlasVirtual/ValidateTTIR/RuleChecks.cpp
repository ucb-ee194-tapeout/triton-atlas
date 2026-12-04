// Pass 1's checks that depend on the rule chosen for an op (ValidateTTIR.h).
// Conditions.cpp holds the ones that don't: its checks also answer "is this op
// legal?", which has no rule to ask.
#include "ValidateTTIR.h"

#include <cmath>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::validate {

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

namespace {

// The constant `value` is, looking through the tt.splat and tt.broadcast that
// spread a scalar over a tensor. With `throughLoad`, also through a masked
// tt.load to its `other`, the pad that lands in the load's result (the
// counterpart of onlyMaxMinUsers, which follows the constant's users the same
// way). Null if it is anything else.
arith::ConstantOp constantBehind(Value value, bool throughLoad = false) {
  while (Operation *op = value.getDefiningOp()) {
    if (auto load = dyn_cast<LoadOp>(op);
        load && throughLoad && load.getOther()) {
      value = load.getOther();
      continue;
    }
    if (!isa<SplatOp, BroadcastOp>(op))
      return dyn_cast<arith::ConstantOp>(op);
    value = op->getOperand(0);
  }
  return nullptr;
}

double toDouble(const APFloat &number) {
  APFloat copy = number;
  bool lost;
  copy.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &lost);
  return copy.convertToDouble();
}

// Whether a constant is inside the range a rule's Input states (Numerics.td);
// a value that arrives as data is not checked here.
bool inRange(const ttatlas::numerics::InputRange &range, const APFloat &x) {
  using Kind = ttatlas::numerics::InputKind;
  double value = toDouble(x), magnitude = std::abs(value);
  if (range.kind == Kind::integer)
    return x.isFinite() && value == std::floor(value) && value >= range.lo &&
           value <= range.hi;
  bool zeroOk = range.kind != Kind::pos_pow2;
  if (x.isZero())
    return zeroOk;
  if (!x.isFinite() || x.isDenormal())
    return false;
  if (range.kind == Kind::max_abs)
    return magnitude <= range.hi;
  return (range.kind == Kind::pos_pow2 ? value : magnitude) >=
             std::ldexp(1.0, range.lo) &&
         magnitude <= std::ldexp(1.0, range.hi);
}

} // namespace

bool anyFloat(Attribute constant, function_ref<bool(const APFloat &)> test) {
  if (auto number = dyn_cast<FloatAttr>(constant))
    return test(number.getValue());
  if (auto dense = dyn_cast<DenseFPElementsAttr>(constant))
    return llvm::any_of(dense.getValues<APFloat>(), test);
  return false;
}

// The max and min ops, and a reduction that combines with one: for these an
// infinity is inside the domain (triton-atlas/float.nan). A masked load's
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

FailureOr<bool> outsideRuleDomain(Operation *op, StringRef rule,
                                  RuleEmitFn emit) {
  // A cast to BF16 is exact on a value the f32 policy keeps in BF16. A function
  // argument or other block argument that no tt.dot produced is not one.
  if (rule == TTATLAS_RULE(triton_atlas_arith_truncf_f32_bf16_result) ||
      rule == TTATLAS_RULE(triton_atlas_tt_fp_to_fp_f32_bf16_result)) {
    Value operand = op->getOperand(0);
    return !producedByDot(operand) && isa<BlockArgument>(operand) &&
           !asIterArg(operand);
  }
  // torch's max and min treat -0 and +0 as equal; the VPU orders -0 below +0
  // (hw/vmaximum.bf16.compare). A -0 constant operand is outside the domain,
  // also one that reaches a max or min tt.reduce, or arrives as a masked
  // load's pad.
  if (rule == TTATLAS_RULE(hw_arith_maximumf_bf16_result) ||
      rule == TTATLAS_RULE(hw_arith_maxnumf_bf16_result) ||
      rule == TTATLAS_RULE(hw_arith_minimumf_bf16_result) ||
      rule == TTATLAS_RULE(hw_arith_minnumf_bf16_result) ||
      rule == TTATLAS_RULE(triton_atlas_tt_reduce_maximumf_bf16_result) ||
      rule == TTATLAS_RULE(triton_atlas_tt_reduce_maxnumf_bf16_result) ||
      rule == TTATLAS_RULE(triton_atlas_tt_reduce_minimumf_bf16_result) ||
      rule == TTATLAS_RULE(triton_atlas_tt_reduce_minnumf_bf16_result)) {
    for (Value operand : op->getOperands()) {
      arith::ConstantOp constant = constantBehind(operand, true);
      if (constant && anyFloat(constant.getValue(), [](const APFloat &number) {
            return number.isNegZero();
          }))
        return true;
    }
  }
  std::optional<ttatlas::numerics::Rule> id = ttatlas::numerics::findRule(rule);
  if (!id)
    return false;
  // The exact add gives IEEE's result for an infinite or NaN operand, as
  // torch does; its Inputs bound the finite values only. hw/float.nan still
  // reports such a constant.
  bool nonFiniteOk =
      rule == TTATLAS_RULE(torch_arith_addf_bf16_result_add_rounding_rne) ||
      rule == TTATLAS_RULE(torch_arith_subf_bf16_result_add_rounding_rne);
  for (const ttatlas::numerics::InputRange &range :
       ttatlas::numerics::kInputRanges) {
    if (range.rule != *id)
      continue;
    // An Input naming an operand the op lacks is a spec bug: report it
    // instead of reading past the operand list.
    if (range.operand >= op->getNumOperands()) {
      emit(Twine("spec error: an Input names operand ") + Twine(range.operand) +
               ", which this op does not have",
           rule);
      return failure();
    }
    arith::ConstantOp constant = constantBehind(op->getOperand(range.operand));
    if (constant && anyFloat(constant.getValue(), [&](const APFloat &x) {
          return !(nonFiniteOk && !x.isFinite()) && !inRange(range, x);
        }))
      return true;
  }
  return false;
}

} // namespace mlir::triton::validate
