// The casts of loaded uint8 codes that the host packer folds into a slot, which
// pass 2 makes for a tl.dot_scaled operand or scale: an arith.bitcast of the
// codes to FP8 (E4M3 or E8M0), and the arith.extf of an E8M0 result to the
// compute type. Pass 1 refuses every other arith.bitcast. Pass 3 leaves them
// as tensor casts of the load (a linalg.generic would put the codes in a
// tile), and the stage-6 contract accepts them where it refuses other casts.
#ifndef TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_HOSTCASTS_H
#define TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_HOSTCASTS_H

#include "mlir/IR/Operation.h"

namespace mlir::triton {

bool isHostCast(Operation *op);

} // namespace mlir::triton

#endif // TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_HOSTCASTS_H
