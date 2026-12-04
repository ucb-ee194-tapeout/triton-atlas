#include "triton-atlas/Conversion/TritonToAtlasVirtual/HostCasts.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::triton {

bool isHostCast(Operation *op) {
  return isa<arith::BitcastOp>(op) ||
         (isa<arith::ExtFOp>(op) &&
          op->getOperand(0).getDefiningOp<arith::BitcastOp>());
}

} // namespace mlir::triton
