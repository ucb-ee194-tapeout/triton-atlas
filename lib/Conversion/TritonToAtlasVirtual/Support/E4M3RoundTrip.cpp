#include "triton-atlas/Conversion/TritonToAtlasVirtual/E4M3RoundTrip.h"

#include "triton-atlas/Conversion/TritonToAtlasVirtual/UnitDims.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton {

namespace {

// Whether `value` reaches only tt.dot operands: through size-1 reshapes, then
// at most one transpose into the second operand. No reshape after the
// transpose: pass 2 moves no reshape past a tt.trans.
bool feedsOnlyDotOperands(Value value, bool transposed) {
  if (value.use_empty())
    return false;
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (auto dot = dyn_cast<DotOp>(user)) {
      // The accumulator is no operand; a transposed value is the weight only
      // (atlas-hw: the XLU transposes FP8 as a matmul weight).
      if (use.getOperandNumber() > 1 ||
          (transposed && use.getOperandNumber() != 1))
        return false;
      continue;
    }
    if (auto reshape = dyn_cast<ReshapeOp>(user)) {
      if (transposed ||
          !onlyMovesUnitDims(reshape.getSrc().getType(), reshape.getType()) ||
          !feedsOnlyDotOperands(reshape.getResult(), transposed))
        return false;
      continue;
    }
    if (auto trans = dyn_cast<TransOp>(user)) {
      if (transposed || !feedsOnlyDotOperands(trans.getResult(), true))
        return false;
      continue;
    }
    return false;
  }
  return true;
}

} // namespace

Value e4m3RoundTripSource(Value value) {
  Operation *narrow = value.getDefiningOp();
  if (!narrow || !getElementTypeOrSelf(value.getType()).isBF16())
    return {};
  // The narrowing is exact here, so its rounding mode does not matter (pass 1
  // still refuses a non-rtne tt.fp_to_fp on its own).
  if (!isa<FpToFpOp, arith::TruncFOp>(narrow))
    return {};
  auto widen = narrow->getOperand(0).getDefiningOp<FpToFpOp>();
  if (!widen || !getElementTypeOrSelf(widen.getType()).isF32())
    return {};
  Value source = widen.getSrc();
  if (!isa<Float8E4M3FNType>(getElementTypeOrSelf(source.getType())))
    return {};
  // The f32 value has no other use, so removing the pair changes nothing else.
  if (!widen->hasOneUse() || !feedsOnlyDotOperands(value, false))
    return {};
  return source;
}

Value e4m3OperandSource(Value operand, bool throughTrans) {
  if (auto trans = operand.getDefiningOp<TransOp>(); trans && throughTrans)
    operand = trans.getSrc();
  while (auto reshape = operand.getDefiningOp<ReshapeOp>()) {
    if (!onlyMovesUnitDims(reshape.getSrc().getType(), reshape.getType()))
      return {};
    operand = reshape.getSrc();
  }
  return e4m3RoundTripSource(operand);
}

} // namespace mlir::triton
