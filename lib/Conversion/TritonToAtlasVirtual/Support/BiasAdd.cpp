// The bias add of a K chain (see BiasAdd.h).
#include "triton-atlas/Conversion/TritonToAtlasVirtual/BiasAdd.h"

namespace mlir::triton {

std::optional<BiasAdd> findBiasAdd(Value result, Operation *first,
                                   DominanceInfo &dominance) {
  auto type = dyn_cast<RankedTensorType>(result.getType());
  Value value = result;
  while (value.hasOneUse()) {
    Operation *user = *value.getUsers().begin();
    if (isa<arith::TruncFOp, arith::ExtFOp>(user)) {
      value = user->getResult(0);
      continue;
    }
    auto add = dyn_cast<arith::AddFOp>(user);
    if (!add || add.getLhs() == add.getRhs())
      return std::nullopt;
    Value bias = add.getLhs() == value ? add.getRhs() : add.getLhs();
    auto biasType = dyn_cast<RankedTensorType>(bias.getType());
    if (!type || !biasType || biasType.getShape() != type.getShape() ||
        (biasType != type &&
         biasType.getElementTypeBitWidth() >= type.getElementTypeBitWidth()) ||
        !dominance.properlyDominates(bias, first))
      return std::nullopt;
    return BiasAdd{add, value, bias};
  }
  return std::nullopt;
}

} // namespace mlir::triton
