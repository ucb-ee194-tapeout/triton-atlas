// Declarations of the TTIR -> Atlas virtual ops passes, generated from
// Passes.td. Shape follows triton v3.9.0
// third_party/amd/include/TritonAMDGPUToLLVM/Passes.h.
#ifndef TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_PASSES_H
#define TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_PASSES_H

#include "Atlas/AtlasDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"

namespace mlir::triton {

// GEN_PASS_DECL declares each pass's options struct and its create function
// (createConvertTritonToAtlasVirtual()); GEN_PASS_REGISTRATION adds
// registerTritonToAtlasVirtualPasses().
#define GEN_PASS_DECL
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

// Pass 4's steps with cleanup between them (Pipeline.cpp); also registered as
// ttatlas-legalize-shapes.
void buildLegalizeShapesPipeline(OpPassManager &pm);

// Adds our passes, in order, to pm
// (lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp).
void buildTritonToAtlasVirtualPipeline(OpPassManager &pm);

// Triton and Gluon both use this cleanup before the Atlas pipeline.
void buildTTIRCleanupPipeline(OpPassManager &pm);

// Validate GLIR and erase layouts before running the shared TTIR cleanup.
void buildGluonPreparationPipeline(OpPassManager &pm);

// Full Gluon-to-Atlas pipeline for the CLI.
void buildGluonToAtlasVirtualPipeline(OpPassManager &pm);

} // namespace mlir::triton

#endif // TRITON_ATLAS_CONVERSION_TRITONTOATLASVIRTUAL_PASSES_H
