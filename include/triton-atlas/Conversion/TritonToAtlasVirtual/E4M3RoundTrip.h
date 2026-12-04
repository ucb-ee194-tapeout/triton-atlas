// An E4M3 value cast to BF16 through f32, used only as tt.dot operands
// (rule triton-atlas/tt.fp_to_fp:f8->f32.result). Inductor writes
// `x_fp8.to(bf16)` that way. Pass 1 accepts the pair and treats the dot as an
// FP8 dot; pass 2 removes it, so the dot reads the E4M3 value itself and no
// PACK is emitted.
#ifndef TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_E4M3ROUNDTRIP_H
#define TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_E4M3ROUNDTRIP_H

#include "mlir/IR/Value.h"

namespace mlir::triton {

// The f8E4M3FN value v when `value` is v widened to f32 by tt.fp_to_fp, then
// narrowed to BF16 by arith.truncf or tt.fp_to_fp, and every use of the BF16
// value reaches a tt.dot operand through tt.reshape ops that only move size-1
// dimensions, then, for the second operand, at most one tt.trans.
// Null otherwise.
Value e4m3RoundTripSource(Value value);

// The same source for a tt.dot or tt.trans operand: `operand` itself or what
// it comes from through (if `throughTrans`) one tt.trans, then size-1
// tt.reshape ops.
Value e4m3OperandSource(Value operand, bool throughTrans);

} // namespace mlir::triton

#endif // TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_E4M3ROUNDTRIP_H
