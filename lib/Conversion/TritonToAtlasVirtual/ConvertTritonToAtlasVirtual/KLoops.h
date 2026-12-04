// Pass 7's plan for keep_k_loop: which matmuls form K chains that pass 7 emits
// as run-time loops, and where each loop is emitted. A structural analysis of
// the specialized stage-6 body only; it emits nothing (Emitter.cpp does).
#ifndef TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_KLOOPS_H
#define TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_KLOOPS_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton {

// Output tiles one loop carries; a larger group is split into several loops.
// atlas-hw: 28 carried BF16 tiles compiled (atlas-mlir@79fd101, measured with
// hand-written virtual-IR loops, not in this repo) and matched the unrolled
// form (penguin-perfmodel@bb2d5cd --features rtl-numerics); not tried
// beyond 28.
constexpr size_t kMaxLoopTiles = 28;

// Distinct DMA addresses (one constant each) one loop body can load when it
// holds several K32 steps. atlas-hw: atlas-mlir@79fd101, measured with
// virtual-IR loops from this lowering: 16 compiled (4 streams x 4 K32 steps,
// 8 x 2), 24 failed with "insufficient non-spillable working registers"
// (6 x 4, 12 x 2). Inferred: each step's address constant takes a register.
// A body of one K32 step (p = 1) is bounded by kMaxLoopTiles instead.
constexpr int64_t kMaxLoopAddresses = 16;

// One loop: chains of the same length, one K step of every chain per iteration.
struct KLoop {
  SmallVector<SmallVector<linalg::MatmulOp>> chains; // each in step order
};

struct KLoopPlan {
  SmallVector<KLoop> loops;
  // Every matmul that belongs to a loop chain.
  DenseSet<Operation *> steps;
  // The matmul after which loops are emitted (the latest matmul of their
  // component), and the loops emitted there.
  DenseMap<Operation *, SmallVector<unsigned>> emitAt;
};

// Plans the loops of `body`. Chains of two or more matmuls linked through their
// accumulator are loop chains, except a chain that a fork touches.
KLoopPlan planKLoops(Block &body);

} // namespace mlir::triton

#endif // TRITON_ATLAS_LIB_CONVERSION_TRITONTOATLASVIRTUAL_CONVERTTRITONTOATLASVIRTUAL_KLOOPS_H
