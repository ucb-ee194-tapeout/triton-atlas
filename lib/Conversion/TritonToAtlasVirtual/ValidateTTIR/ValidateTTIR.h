// The pieces of pass 1 (ttatlas-validate-ttir), one file each. Private to this
// folder; ValidateTTIR.cpp runs them.
#ifndef TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_VALIDATETTIR_VALIDATETTIR_H
#define TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_VALIDATETTIR_VALIDATETTIR_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton-atlas/Target/Numerics/Numerics.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

namespace mlir::triton::validate {

// The id of a rule, named by its enumerator:
// TTATLAS_RULE(torch_arith_addf_bf16_result) is "torch/arith.addf:bf16.result".
// An id the spec lacks does not compile, where a string literal would never
// match.
inline StringRef ruleId(ttatlas::numerics::Rule rule) {
  return ttatlas::numerics::ruleInfo(rule).id;
}
#define TTATLAS_RULE(name)                                                     \
  ::mlir::triton::validate::ruleId(::mlir::ttatlas::numerics::Rule::R_##name)

// The error text of each illegal op in the inventory, "<kind>: <detail>".
using Reasons = DenseMap<OperationName, std::string>;

// Reports why an op breaks a condition, given the whole reason at once (so
// emitUnsupported records it complete). Null when the caller only asks whether
// the condition holds (a legality callback).
using EmitFn = function_ref<void(const Twine &)>;

// The op inventory as a ConversionTarget (OpInventory.cpp): every op TTIR can
// contain is legal, legal under a condition, illegal or dropped. Fills
// `reasons` with each illegal op's error text.
void buildOpInventory(ConversionTarget &target, Reasons &reasons);

// Erases the ops the inventory drops (OpInventory.cpp).
void populateDropPatterns(RewritePatternSet &patterns);

// The condition of a conditionally legal op, e.g. "tt.reduce on axis 1 only"
// (Conditions.cpp). Success for every other op.
LogicalResult checkConditions(Operation *op, EmitFn emit);

// Like EmitFn, with the id of the numerics rule the refusal is about.
using RuleEmitFn = function_ref<void(const Twine &reason, StringRef rule)>;

// Pass 1's checks that need the numerics profile (ProfileChecks.cpp).
// numerics_profile = reference accepts a tt.dot only when its accumulator is a
// +0 constant or the iter_arg of a K loop that starts from +0; a link from
// another dot, or a bias, is refused naming the rule that is not lowered yet.
LogicalResult checkReferenceDot(DotOp dot, RuleEmitFn emit);

// Whether `value` is produced by a tt.dot: directly, or as the result of a loop
// whose yield is (a K loop's final sum).
bool producedByDot(Value value);

// The loop and iteration argument if `value` is a loop's iter_arg.
std::optional<std::pair<scf::ForOp, BlockArgument>> asIterArg(Value value);

// Whether a K loop's initial value is a +0 constant, or the iter_arg of an
// outer K loop that starts from +0 (a nested K loop).
bool startsFromZero(Value init, scf::ForOp inner);

// Whether `op` is the one f32 add, sub, mul or div that numerics_profile =
// reference defines: both operands come from BF16 (a widening cast or a
// constant BF16 holds exactly) and its only user rounds the result to BF16.
// Pass 2 rewrites it to the BF16 op.
bool isRoundedOnce(Operation *op);

// Whether any element of a float constant (a number or a dense tensor of
// them) satisfies `test`.
bool anyFloat(Attribute constant, function_ref<bool(const APFloat &)> test);

// Whether every user of `value`, through tt.splat and tt.broadcast, is a max or
// min (arith.maximumf, minimumf, maxnumf, minnumf, or a tt.reduce combining
// with one): the ops whose reference rules admit an infinity.
bool onlyMaxMinUsers(Value value);

// Checks the domain of the rule chosen for `op`, when that rule has a check
// that Conditions.cpp can't make: an f32 to BF16 cast must read a matmul
// result or a rounded-once op, an f32 constant must be exactly a BF16 value, a
// max or min under the reference profile must not read a -0 constant. Success
// for every other rule.
LogicalResult checkRuleDomain(Operation *op, StringRef rule, RuleEmitFn emit);

// The element type a load or store moves in host memory: the pointee of its
// pointer operand (one pointer or a tensor of them). Triton's type verifier
// gives a tensor of pointers an integer or float pointee ("pointer types must
// point to integer or floating-point types"). Any other pointee is never
// reached: a pointer is reached only through a scalar pointer, rejected as a
// scalar load or store, and a tensor (a legacy pointer to a tensor) fails the
// load and store dtype checks.
inline Type pointee(Value ptr) {
  return cast<PointerType>(getElementTypeOrSelf(ptr.getType()))
      .getPointeeType();
}

} // namespace mlir::triton::validate

#endif // TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_VALIDATETTIR_VALIDATETTIR_H
