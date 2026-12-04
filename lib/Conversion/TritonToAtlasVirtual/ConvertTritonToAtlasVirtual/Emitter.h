// Pass 7's emission walk: one ordered pass over a stage-6 tt.func that builds
// the argument-free Atlas function (Emitter.cpp), and what it learns about the
// boundary for the kernel metadata (KernelMetadata.cpp).
#ifndef TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_EMITTER_H
#define TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_EMITTER_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <map>
#include <optional>

namespace mlir::triton {

// The slot of every input and output the function reads or writes, by slot
// index.
struct SlotTables {
  std::map<int32_t, ttatlas::SlotAttr> inputs, outputs;
  // The bias on MXU1 (schema v6): the packer derives a scale_shifted_bf16 slot
  // from its bias_pieces_fp8 slot (`companion`, input index to input index),
  // and range-checks a scale_shifted_bf16 or bias_shift_bf16 slot against the
  // contraction length `k`.
  std::map<int32_t, int32_t> companion;
  std::map<int32_t, int64_t> k;
};

// Builds the Atlas function for `source` before `source` in its module, and
// fills `tables`. On a rejection it has emitted the named error and returns
// failure; `source` is specialized first, so it may change either way.
// With `keepKLoop`, K chains of input tiles become run-time loops.
FailureOr<func::FuncOp> emitAtlasFunction(FuncOp source, SlotTables &tables,
                                          bool keepKLoop);

// The DRAM address of input slot 0: the module's ttatlas.dram_base, or the
// default. Empty when the tag is not an i64. Slot i is at base + i *
// kSlotBytes.
std::optional<int64_t> inputDramBase(ModuleOp module);

// Adds the DRAM bases and ttatlas.kernel (JSON, schema v6) to `function`.
LogicalResult attachKernelMetadata(func::FuncOp function,
                                   const SlotTables &tables);

} // namespace mlir::triton

#endif // TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_EMITTER_H
