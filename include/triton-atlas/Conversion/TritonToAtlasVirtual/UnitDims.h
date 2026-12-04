// Size-1 dimensions, shared by pass 1 (which accepts a reshape that only moves
// them) and pass 2 (which removes that reshape).
#ifndef TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_UNITDIMS_H
#define TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_UNITDIMS_H

#include "mlir/IR/BuiltinTypeInterfaces.h"

namespace mlir::triton {

// Whether `to` is `from` with size-1 dimensions added or dropped: the other
// sizes keep their order, so the elements keep theirs too.
bool onlyMovesUnitDims(ShapedType from, ShapedType to);

} // namespace mlir::triton

#endif // TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_UNITDIMS_H
