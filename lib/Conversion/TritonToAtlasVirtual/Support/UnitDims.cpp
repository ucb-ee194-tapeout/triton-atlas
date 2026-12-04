#include "triton-atlas/Conversion/TritonToAtlasVirtual/UnitDims.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton {

bool onlyMovesUnitDims(ShapedType from, ShapedType to) {
  auto nonUnit = [](ShapedType type) {
    return llvm::to_vector(llvm::make_filter_range(
        type.getShape(), [](int64_t size) { return size != 1; }));
  };
  return from.hasStaticShape() && to.hasStaticShape() &&
         nonUnit(from) == nonUnit(to);
}

} // namespace mlir::triton
