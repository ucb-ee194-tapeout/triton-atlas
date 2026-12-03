// The ttatlas dialect: tags the triton-atlas passes pass to each other, plus
// the shared rejection helper. Every pass includes this header (through
// TritonToAtlasVirtual/Passes.h) and names tags only through the constants
// below.
#ifndef TRITON_ATLAS_TTATLAS_TTATLAS_H
#define TRITON_ATLAS_TTATLAS_TTATLAS_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include "TTAtlas/TTAtlasEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "TTAtlas/TTAtlasAttrs.h.inc"

#include "TTAtlas/TTAtlasDialect.h.inc"

namespace mlir::ttatlas {

// Explicit post-Atlas-lowering handoff; not part of the TTIR passes 1-7.
void registerFinalizeMachineHandoffPass();

// Tag names. Plain tags hold built-in attributes; slot and k_chain hold
// the typed attributes above.
inline constexpr llvm::StringLiteral kKChain =
    "ttatlas.k_chain"; // #ttatlas.k_chain, on tt.dot (pass 2, read by pass 3)
inline constexpr llvm::StringLiteral kSlot =
    "ttatlas.slot"; // #ttatlas.slot, on direct tile loads/stores or boundary
                    // slices (pass 6)
inline constexpr llvm::StringLiteral kPrecisionPolicy =
    "ttatlas.precision_policy"; // string, on the module
inline constexpr llvm::StringLiteral kLayout =
    "ttatlas.layout"; // #ttatlas<layout ...>, on the module
inline constexpr llvm::StringLiteral kDramBase =
    "ttatlas.dram_base"; // i64 input base address, on the module
inline constexpr llvm::StringLiteral kFoldBiasIntoDot =
    "ttatlas.fold_bias_into_dot"; // bool, on the module (backend option; pass
                                  // 2)
// Numerics options (spec/numerics.yaml). The backend writes them on the module
// (compiler.py make_atlas_virtual); the passes that act on them read them, and
// pass 7 copies them into the kernel manifest's `numerics` block. Python's IR
// bindings build only bool, string and small int attributes, so the two list
// options arrive as JSON strings.
inline constexpr llvm::StringLiteral kNumericsProfile =
    "ttatlas.numerics_profile"; // string: "isa" | "torch", on the module
inline constexpr llvm::StringLiteral kMatmulUnit =
    "ttatlas.matmul_unit"; // string: "mxu1" | "mxu0", on the module
inline constexpr llvm::StringLiteral kExpClamp =
    "ttatlas.exp_clamp"; // bool, on the module
inline constexpr llvm::StringLiteral kF32Arithmetic =
    "ttatlas.f32_arithmetic"; // string: "bf16" | "refuse" (the effective value
                              // under the profile), on the module
inline constexpr llvm::StringLiteral kDotBf16Operands =
    "ttatlas.dot_bf16_operands"; // string: "refuse" | "quantize_fp8", on the
                                 // module
inline constexpr llvm::StringLiteral kDotFp8Scales =
    "ttatlas.dot_fp8_scales"; // JSON string [[s_x, s_w], ...], one pair per
                              // tt.dot in TTIR program order, on the module
// atlas-hw: an E8M0 scale code c has effective exponent min(c - 127, 127), so a
// power-of-two exponent lies in -127..127 (spec/numerics.yaml, scale.e8m0).
inline constexpr int kE8m0MinExponent = -127;
inline constexpr int kE8m0MaxExponent = 127;
inline constexpr llvm::StringLiteral kNumericsExplicit =
    "ttatlas.numerics_explicit"; // JSON string: the option names the user set
                                 // (the rest are defaults), on the module
// Written by the lowering passes as an ArrayAttr of StringAttr, on the module.
// Absent means empty. Pass 7 lists them in the manifest.
inline constexpr llvm::StringLiteral kNumericsDotScales =
    "ttatlas.numerics_dot_scales"; // JSON string [{"s_x", "s_w", "loc"}, ...]:
                                   // the scales matched to their tt.dot, in
                                   // program order; written by a lowering
                                   // pass, on the module
inline constexpr llvm::StringLiteral kNumericsRules =
    "ttatlas.numerics_rules"; // spec ids of rules used whose result is not
                              // exactly torch's
inline constexpr llvm::StringLiteral kNumericsF32Retyped =
    "ttatlas.numerics_f32_retyped"; // ops retyped from f32 to BF16
inline constexpr llvm::StringLiteral kKernel =
    "ttatlas.kernel"; // JSON string (schema v3), on the function (pass 7)
// Precision policies the passes know. Names are versioned, so changing what a
// policy does means a new name.
inline constexpr llvm::StringLiteral kPrecisionPolicies[] = {"fp8-bf16-v1"};

// Every rejection goes through this, so all passes report the same way and
// tests can match the text: "atlas: unsupported <op-name>: <reason>" at the
// op's source location (the kernel's Python line).
InFlightDiagnostic emitUnsupported(Operation *op, const llvm::Twine &reason);

} // namespace mlir::ttatlas

#endif // TRITON_ATLAS_TTATLAS_TTATLAS_H
