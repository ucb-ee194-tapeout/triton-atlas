// The bias add that fold_bias_into_dot may fold into a K chain's accumulator.
// Pass 1 records the bias rule where one exists; pass 2 folds it when the
// option is on.
//
// It is an arith.addf with the dot result as one operand, directly or through
// exact casts (arith.truncf, arith.extf: the MXU result is BF16, so they change
// no value), each value on the way used only once. The other operand is the
// bias. Nothing else may sit between the dot and the add: relu(acc) + b is a
// different function from relu(acc + b). The bias must be defined before the
// chain's first dot and have the result's shape, with the result's type or a
// narrower element type (so pass 2 can extend it). Triton's own combine fold
// has already put an f32 `acc + bias` into the dot's accumulator, so the adds
// left are the ones it did not fold, such as `acc.to(bf16) + bias`.
#ifndef TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_BIASADD_H
#define TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_BIASADD_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Dominance.h"

#include <optional>

namespace mlir::triton {

struct BiasAdd {
  arith::AddFOp add;
  Value sum;  // the add's operand that carries the dot result
  Value bias; // the other operand
};

// The bias add fed by `result`, a K chain's result (its last dot, or the loop
// that yields it), if there is one and it can fold into the chain that starts
// at `first`.
std::optional<BiasAdd> findBiasAdd(Value result, Operation *first,
                                   DominanceInfo &dominance);

} // namespace mlir::triton

#endif // TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_BIASADD_H
