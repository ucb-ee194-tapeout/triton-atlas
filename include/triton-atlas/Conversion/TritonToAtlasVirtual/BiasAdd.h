// The bias add of a K chain: the one that fold_bias_into_dot may fold into the
// chain's accumulator (findBiasAdd), and the one that bias_on_mxu lowers on
// MXU1 (findMxuBias). Pass 1 records the bias rule where one exists; pass 2
// folds the first when the option is on and tags the second.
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

// The bias add that bias_on_mxu lowers on MXU1 (numerics rule
// triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false):
// `y + b` on BF16 tensors, where b is a loaded column vector (tt.load of a BF16
// vector, expand_dims, broadcast over the rows) and y is a K chain's result
// through exact casts, optionally multiplied by one loaded column vector, the
// scale. Each value on the way is used once. relu(acc) + b is not matched.
struct MxuBias {
  arith::AddFOp add;
  arith::MulFOp scale; // null when y has no scale multiply
};

// The bias add on MXU1 fed by `result`, a K chain's result (its last dot, or
// the loop that yields it), if there is one. Pass 1 calls it on a K loop's
// result (or a straight-line chain's last dot) and pass 2 on the unrolled
// chain's last dot: both have the same users, so both find the same add.
std::optional<MxuBias> findMxuBias(Value result);

} // namespace mlir::triton

#endif // TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_BIASADD_H
