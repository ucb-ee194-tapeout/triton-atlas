// Pass 7's emission walk: one ordered pass over a stage-6 tt.func that builds
// the argument-free Atlas function (Emitter.cpp), and what it learns about the
// boundary for the kernel metadata (KernelMetadata.cpp).
#ifndef TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_EMITTER_H
#define TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_EMITTER_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"
#include "triton-atlas/Target/AtlasTarget.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <map>
#include <optional>

namespace mlir::triton {

// Under keep_k_loop with a panel base: the input slots whose tiles the K loops
// load from one DRAM panel instead of the slot window. The panel is a run of
// FP8 tiles, kPanelTileBytes apart; the window keeps the other slots,
// renumbered densely in their old order. Both maps are keyed by the slot's
// pass-6 index.
struct PanelPlan {
  int64_t base = 0, bytes = 0;
  std::map<int32_t, int64_t> offset; // panel slot -> byte offset from `base`
  std::map<int32_t, int32_t> window; // window slot -> its dense window index
};

// The bytes one FP8 tile takes in the panel: one tensor register (a slot is
// 2 KiB only so that a BF16 tile fits).
constexpr int64_t kPanelTileBytes = ttatlas::target::kDramAlignment;

// The slot of every input and output the function reads or writes, by slot
// index.
struct SlotTables {
  // Inputs by their pass-6 index; with a panel, `panel` says where each one is.
  std::map<int32_t, ttatlas::SlotAttr> inputs, outputs;
  std::optional<PanelPlan> panel;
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
// With `keepKLoop`, K chains of input tiles become run-time loops; and when the
// module has a ttatlas.panel_dram_base, the tiles only those loops read come
// from a panel (`tables.panel`).
FailureOr<func::FuncOp> emitAtlasFunction(FuncOp source, SlotTables &tables,
                                          bool keepKLoop);

// The DRAM address of input slot 0: the module's ttatlas.dram_base, or the
// default. Empty when the tag is not an i64. Window slot i is at base + i *
// kSlotBytes.
std::optional<int64_t> inputDramBase(ModuleOp module);

// The module's ttatlas.panel_dram_base (the verifier checks it); empty when
// absent.
std::optional<int64_t> panelDramBase(ModuleOp module);

// Adds the DRAM bases and ttatlas.kernel (JSON, schema v6, or v7 with a panel)
// to `function`.
LogicalResult attachKernelMetadata(func::FuncOp function,
                                   const SlotTables &tables);

} // namespace mlir::triton

#endif // TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_EMITTER_H
