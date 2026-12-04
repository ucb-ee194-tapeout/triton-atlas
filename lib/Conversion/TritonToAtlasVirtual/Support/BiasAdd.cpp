// The bias add of a K chain (see BiasAdd.h).
#include "triton-atlas/Conversion/TritonToAtlasVirtual/BiasAdd.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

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

namespace {

// A BF16 [rows, cols] value that is a vector of `cols` BF16 elements loaded
// from memory, broadcast over the rows, and used only by its consumer.
bool isLoadedColumnVector(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  auto broadcast = value.getDefiningOp<BroadcastOp>();
  if (!type || type.getRank() != 2 || !type.getElementType().isBF16() ||
      !value.hasOneUse() || !broadcast)
    return false;
  Value source = broadcast.getSrc();
  auto row = cast<RankedTensorType>(source.getType());
  if (row.getRank() != 2 || row.getDimSize(0) != 1 ||
      row.getDimSize(1) != type.getDimSize(1))
    return false;
  while (source.hasOneUse()) {
    if (auto expand = source.getDefiningOp<ExpandDimsOp>())
      source = expand.getSrc();
    else if (auto reshape = source.getDefiningOp<ReshapeOp>())
      source = reshape.getSrc();
    else
      break;
  }
  auto load = source.getDefiningOp<LoadOp>();
  return load && source.hasOneUse() && !load.getIsVolatile() &&
         cast<RankedTensorType>(source.getType()).getElementType().isBF16();
}

} // namespace

std::optional<MxuBias> findMxuBias(Value result) {
  Value value = result;
  arith::MulFOp scale;
  while (value.hasOneUse()) {
    Operation *user = *value.getUsers().begin();
    // Only casts between f32 and BF16: MXU1 rounds the K chain's result to
    // BF16, so these change no value. A cast through a narrower type would.
    if (isa<arith::TruncFOp, arith::ExtFOp>(user) && !scale) {
      Type element = getElementTypeOrSelf(user->getResult(0));
      if (!element.isF32() && !element.isBF16())
        return std::nullopt;
      value = user->getResult(0);
      continue;
    }
    // A user with no result (a store, a yield) ends the search.
    auto type = user->getNumResults() == 1
                    ? dyn_cast<RankedTensorType>(user->getResultTypes().front())
                    : RankedTensorType();
    if (!type || !type.getElementType().isBF16())
      return std::nullopt;
    if (auto mul = dyn_cast<arith::MulFOp>(user); mul && !scale) {
      Value other = mul.getLhs() == value ? mul.getRhs() : mul.getLhs();
      if (mul.getLhs() == mul.getRhs() || !isLoadedColumnVector(other))
        return std::nullopt;
      scale = mul;
      value = mul.getResult();
      continue;
    }
    auto add = dyn_cast<arith::AddFOp>(user);
    if (!add || add.getLhs() == add.getRhs())
      return std::nullopt;
    Value bias = add.getLhs() == value ? add.getRhs() : add.getLhs();
    if (!isLoadedColumnVector(bias))
      return std::nullopt;
    return MxuBias{add, scale};
  }
  return std::nullopt;
}

} // namespace mlir::triton
