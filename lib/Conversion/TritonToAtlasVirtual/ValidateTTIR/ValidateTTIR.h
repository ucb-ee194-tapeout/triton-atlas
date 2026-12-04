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

// Pass 1's checks that depend on the chosen rule (RuleChecks.cpp).

// Whether `value` is produced by a tt.dot: directly, or as the result of a loop
// whose yield is (a K loop's final sum).
bool producedByDot(Value value);

// The loop and iteration argument if `value` is a loop's iter_arg.
std::optional<std::pair<scf::ForOp, BlockArgument>> asIterArg(Value value);

// Whether a K loop's initial value is a +0 constant, or the iter_arg of an
// outer K loop that starts from +0 (a nested K loop).
bool startsFromZero(Value init, scf::ForOp inner);

// The math op a libdevice extern stands for: "math.exp" for `__nv_expf` and
// "math.rsqrt" for `__nv_rsqrtf`, on f32 (Conditions.cpp). Empty for any other
// extern, which pass 1 refuses by the tt.extern_elementwise:other.support rule.
// Pass 2 rewrites the accepted extern to that op.
StringRef externMathOp(ExternElementwiseOp ext);

// How a tl.dot_scaled scale operand reaches the kernel, as pass 1 accepts it
// and pass 2 lowers it (Conditions.cpp). A scale is one E8M0 code per row of
// the lhs (or column of the rhs), constant along K:
//   Constant  a splat of one code; a None scale is code 127 (scale 1);
//   Loaded    a uint8 tt.load of an [R, 1] pointer tensor, or of [R, n] built
//             by broadcasting one (K = 32 n), straight from a kernel argument;
//             `pointers` is that [R, 1] tensor;
//   Refused   anything else, with the reason (a code that varies along K, a
//             scale computed in the kernel, a constant that is not a splat).
// A null `scale` is a None scale.
struct ScaleOperand {
  enum Kind { Constant, Loaded, Refused } kind = Refused;
  uint8_t code = 127;
  LoadOp load;
  Value pointers;
  std::string why;
};
ScaleOperand classifyScale(Value scale);

// Whether any element of a float constant (a number or a dense tensor of
// them) satisfies `test`.
bool anyFloat(Attribute constant, function_ref<bool(const APFloat &)> test);

// Whether every user of `value`, through tt.splat and tt.broadcast, is a max or
// min (arith.maximumf, minimumf, maxnumf, minnumf, or a tt.reduce combining
// with one): the ops for which an infinity is inside the domain.
bool onlyMaxMinUsers(Value value);

// Whether a compile-time constant at `op` is outside the domain of the rule
// chosen for it: a -0 at a max or min, a value outside the rule's Input ranges,
// or a cast to BF16 of an f32 value the f32 policy did not produce. Data is not
// checked. Failure: the spec is wrong about the op, and `emit` said so.
FailureOr<bool> outsideRuleDomain(Operation *op, StringRef rule,
                                  RuleEmitFn emit);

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
