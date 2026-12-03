// Pass 1's checks that depend on the numerics profile or on the rule chosen
// for an op (ValidateTTIR.h). Conditions.cpp holds the ones that don't: its
// checks also answer "is this op legal?", which has no profile to ask.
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

// The combiner of a tt.reduce that is a max or min (the one op of the region
// besides tt.reduce.return), else null.
Operation *maxMinCombiner(Operation *op) {
  auto reduce = dyn_cast<ReduceOp>(op);
  if (!reduce)
    return nullptr;
  Operation *combiner = &reduce.getCombineOp().front().front();
  return isa<arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp,
             arith::MinNumFOp>(combiner)
             ? combiner
             : nullptr;
}

// Whether BF16 holds the number exactly.
bool exactInBf16(const APFloat &number) {
  APFloat copy = number;
  bool lost;
  copy.convert(APFloat::BFloat(), APFloat::rmNearestTiesToEven, &lost);
  return !lost;
}

// An f32 operand that comes from BF16: the result of a widening arith.extf or
// tt.fp_to_fp, or a constant BF16 holds exactly.
bool derivedFromBf16(Value value) {
  Operation *op = value.getDefiningOp();
  if (isa_and_nonnull<arith::ExtFOp, FpToFpOp>(op))
    return getElementTypeOrSelf(op->getOperand(0).getType()).isBF16();
  arith::ConstantOp constant = constantBehind(value);
  return constant && !anyFloat(constant.getValue(), [](const APFloat &number) {
           return !exactInBf16(number);
         });
}

// A constant input that a table rule's Domain excludes. A value that arrives
// as data is not checked here; the rule states its domain.
struct TableDomain {
  StringRef rule;
  unsigned operand;
  bool (*holds)(const APFloat &);
  StringRef text;
};

double toDouble(const APFloat &number) {
  APFloat copy = number;
  bool lost;
  copy.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &lost);
  return copy.convertToDouble();
}

// Positive normal in [2^-63, 2^63]: the domain of atlas-mlir's reciprocal
// (as the denominator of a divide), square root and reciprocal square root.
bool positiveInPow2Range(const APFloat &x) {
  double value = toDouble(x);
  return value >= 0x1p-63 && value <= 0x1p63;
}

// A divide's numerator: a signed zero, or a normal magnitude in [2^-63, 2^63]
// (atlas-mlir pointwise_math.py:34-45 and pointwise.py:39-58 at 65c8d22c).
bool divideNumerator(const APFloat &x) {
  double value = std::abs(toDouble(x));
  return x.isZero() || (x.isFinite() && value >= 0x1p-63 && value <= 0x1p63);
}

// Normal in [-80, 80], or a signed zero (atlas-mlir's general exp lane).
bool inExpRange(const APFloat &x) {
  return x.isZero() ||
         (x.isFinite() && !x.isDenormal() && std::abs(toDouble(x)) <= 80);
}

// Integer in [-133, 88], where the exp2 table is exact (hw/math.exp2).
bool integerInExp2Range(const APFloat &x) {
  double value = toDouble(x);
  return x.isFinite() && value == std::floor(value) && value >= -133 &&
         value <= 88;
}

constexpr TableDomain kTableDomains[] = {
    // The denominator's declared ranges [1, 32] and [1, 65536] are not checked
    // separately: both lie inside the widest, [2^-63, 2^63].
    {"atlas-mlir/arith.divf:bf16.result", 0, divideNumerator,
     "a numerator constant that is not a zero or a normal value with "
     "magnitude in [2^-63, 2^63]"},
    {"atlas-mlir/arith.divf:bf16.result", 1, positiveInPow2Range,
     "a denominator constant that is not a positive normal value in "
     "[2^-63, 2^63]"},
    {"atlas-mlir/math.sqrt:bf16.result", 0, positiveInPow2Range,
     "a constant that is not a positive normal value in [2^-63, 2^63]"},
    {"atlas-mlir/math.rsqrt:bf16.result", 0, positiveInPow2Range,
     "a constant that is not a positive normal value in [2^-63, 2^63]"},
    {"atlas-mlir/math.exp:bf16.result", 0, inExpRange,
     "a constant outside [-80, 80] (or a subnormal)"},
    {"hw/math.exp2:bf16.result", 0, integerInExp2Range,
     "a constant that is not an integer in [-133, 88]"},
};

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

// An f32 add, sub, mul or div of two BF16-derived operands whose only user
// rounds the result to BF16 (to nearest even) is the BF16 op, rounded once:
// triton-atlas/f32.arith.rounded_once. A narrowing with another rounding mode
// is not the pattern: for tt.fp_to_fp Conditions.cpp refuses it; for
// arith.truncf this returns false, so the op is refused as
// triton-atlas/f32.chain. False for a null `op`.
bool isRoundedOnce(Operation *op) {
  if (!isa_and_nonnull<arith::AddFOp, arith::SubFOp, arith::MulFOp,
                       arith::DivFOp>(op) ||
      !op->hasOneUse() || !llvm::all_of(op->getOperands(), derivedFromBf16))
    return false;
  Operation *user = *op->user_begin();
  if (auto trunc = dyn_cast<arith::TruncFOp>(user);
      trunc && trunc.getRoundingmode() &&
      *trunc.getRoundingmode() != arith::RoundingMode::to_nearest_even)
    return false;
  return isa<arith::TruncFOp, FpToFpOp>(user) &&
         getElementTypeOrSelf(user->getResult(0).getType()).isBF16();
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
             TTATLAS_RULE(export_tt_dot_f8_fusion));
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
         TTATLAS_RULE(export_tt_dot_f8_fusion));
    return failure();
  }
  // The bias is one BF16 add after the chain (pass 2), so the add's rule
  // decides: under torch it is planned, and the gate refuses it until the exact
  // add lands.
  namespace num = ttatlas::numerics;
  auto module = dot->getParentOfType<ModuleOp>();
  num::Selection add =
      num::selectRule(*num::findSite("arith.addf:bf16"), num::Slot::value,
                      ttatlas::moduleOptions(module));
  if (add.kind == num::Selection::Selected &&
      ttatlas::ruleRefusal(module, *add.rule).empty())
    return success();
  emit("its accumulator is not a +0 constant or a K loop that starts from +0 "
       "(a bias or a residual). numerics_profile = torch needs the exact "
       "BF16 add for it, which is pending; the VPU add truncates, so it "
       "would give a different result",
       TTATLAS_RULE(torch_arith_addf_bf16_result));
  return failure();
}

LogicalResult checkRuleDomain(Operation *op, StringRef rule, RuleEmitFn emit) {
  // A cast to BF16 is exact on the BF16 readout of a matmul, and on the one
  // f32 add, sub, mul or div of BF16 values that the cast rounds
  // (isRoundedOnce): it is the BF16 op's own rounding.
  if (rule == TTATLAS_RULE(torch_arith_truncf_f32_bf16_result) ||
      rule == TTATLAS_RULE(torch_tt_fp_to_fp_f32_bf16_result)) {
    Value operand = op->getOperand(0);
    if (producedByDot(operand) || isRoundedOnce(operand.getDefiningOp()))
      return success();
    emit("rounds an f32 value that is not a tl.dot result or one f32 add, "
         "sub, mul or div of BF16 values; the MXU's BF16 readout and the "
         "BF16 op's own rounding are the only f32 values known to round to "
         "the BF16 result torch gives",
         rule);
    return failure();
  }
  // An f32 constant is kept only when BF16 holds it exactly, so pass 5's
  // rounding changes nothing.
  if (rule ==
      TTATLAS_RULE(
          triton_atlas_arith_constant_f32_result_f32_arithmetic_refuse)) {
    auto value = cast<arith::ConstantOp>(op).getValue();
    if (!anyFloat(value,
                  [](const APFloat &number) { return !exactInBf16(number); }))
      return success();
    emit("an f32 constant that BF16 can't hold exactly; Atlas has no f32 "
         "datapath, so rounding it would change the value",
         rule);
    return failure();
  }
  // torch's max and min treat -0 and +0 as equal; the VPU orders -0 below +0
  // (hw/vmaximum.bf16.compare). A -0 constant operand is outside the domain,
  // also one that reaches a max or min tt.reduce, or arrives as a masked
  // load's pad.
  if (rule == TTATLAS_RULE(torch_arith_maximumf_bf16_result) ||
      rule == TTATLAS_RULE(torch_arith_maxnumf_bf16_result) ||
      rule == TTATLAS_RULE(torch_arith_minimumf_bf16_result) ||
      rule == TTATLAS_RULE(torch_arith_minnumf_bf16_result) ||
      (maxMinCombiner(op) && rule.starts_with("atlas-mlir/tt.reduce:"))) {
    for (Value operand : op->getOperands()) {
      arith::ConstantOp constant = constantBehind(operand, true);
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
  for (const TableDomain &domain : kTableDomains) {
    if (rule != domain.rule)
      continue;
    arith::ConstantOp constant = constantBehind(op->getOperand(domain.operand));
    if (constant && anyFloat(constant.getValue(), [&](const APFloat &x) {
          return !domain.holds(x);
        })) {
      emit(Twine(domain.text) + "; the rule's domain excludes it", rule);
      return failure();
    }
  }
  return success();
}

} // namespace mlir::triton::validate
