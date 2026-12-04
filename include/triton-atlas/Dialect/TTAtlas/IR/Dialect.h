// The ttatlas dialect: tags the triton-atlas passes pass to each other, plus
// the shared rejection helper. Every pass includes this header (through
// Conversion/TritonToAtlasVirtual/Passes.h) and names tags only through the
// constants below.
#ifndef TRITON_ATLAS_DIALECT_TTATLAS_IR_DIALECT_H
#define TRITON_ATLAS_DIALECT_TTATLAS_IR_DIALECT_H

#include "triton-atlas/Target/Numerics/Numerics.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <string>

#include "triton-atlas/Dialect/TTAtlas/IR/TTAtlasEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "triton-atlas/Dialect/TTAtlas/IR/TTAtlasAttrs.h.inc"

#include "triton-atlas/Dialect/TTAtlas/IR/TTAtlasDialect.h.inc"

namespace mlir::ttatlas {

// Explicit post-Atlas-lowering handoff; not part of the TTIR passes 1-7.
void registerFinalizeMachineHandoffPass();

// Writes the function's ttatlas.kernel manifest as plain JSON
// (--ttatlas-export-manifest=out=<file>).
void registerExportManifestPass();

// Tag names. Plain tags hold built-in attributes; slot and k_chain hold
// the typed attributes above.
inline constexpr llvm::StringLiteral kKChain =
    "ttatlas.k_chain"; // #ttatlas.k_chain, on tt.dot (pass 2, read by pass 3)
inline constexpr llvm::StringLiteral kBiasRoute =
    "ttatlas.bias_route"; // i64 K, on the bias add and its scale multiply that
                          // bias_on_mxu lowers on MXU1 (pass 2, read by passes
                          // 6 and 7); K is the chain's contraction length
inline constexpr llvm::StringLiteral kSlot =
    "ttatlas.slot"; // #ttatlas.slot, on direct tile loads/stores or boundary
                    // slices (pass 6)
inline constexpr llvm::StringLiteral kPrecisionPolicy =
    "ttatlas.precision_policy"; // string, on the module
inline constexpr llvm::StringLiteral kLayout =
    "ttatlas.layout"; // #ttatlas<layout ...>, on the module
inline constexpr llvm::StringLiteral kDramBase =
    "ttatlas.dram_base"; // i64 input base address, on the module
inline constexpr llvm::StringLiteral kPanelDramBase =
    "ttatlas.panel_dram_base"; // i64 address of the K-loop panel, on the module
                               // (backend option panel_dram_base; read by pass
                               // 7 under keep_k_loop)
inline constexpr llvm::StringLiteral kFoldBiasIntoDot =
    "ttatlas.fold_bias_into_dot"; // bool, on the module (backend option; pass
                                  // 2)
inline constexpr llvm::StringLiteral kKeepKLoop =
    "ttatlas.keep_k_loop"; // bool, on the module (backend option; read by
                           // passes 2 and 7)
// Numerics options (the Option records of Numerics.td). The backend
// writes each one the user can set on the module as ttatlas.<name> (compiler.py
// make_atlas_virtual): a string for a choice, a bool for a bool, and for
// dot_fp8_scales a JSON string [{"loc", "s_x", "s_w"}, ...], since Python's IR
// bindings build no arrays. The verifier checks values, requires and used_with
// from the generated table (numerics_options.inc), so this file lists only the
// names passes read.
inline constexpr llvm::StringLiteral kNumericsPrefix = "ttatlas.";
inline constexpr llvm::StringLiteral kDotFp8Scales =
    "ttatlas.dot_fp8_scales"; // JSON string, on the module
inline constexpr llvm::StringLiteral kNumericsExplicit =
    "ttatlas.numerics_explicit"; // JSON string: the option names the user set;
                                 // the rest are defaults. On the module
// atlas-hw: an E8M0 scale code c has effective exponent min(c - 127, 127), so
// a power-of-two scale exponent lies in -127..127 (NumericsSources.td,
// export/e8m0.encoding).
inline constexpr int kE8m0MinExponent = -127;
inline constexpr int kE8m0MaxExponent = 127;
// The numerics rules the lowering applied (recordRule below),
// which pass 7 copies into each function's manifest.
inline constexpr llvm::StringLiteral kNumericsRules =
    "ttatlas.numerics_rules"; // [{id, site, count, loc, domain?}] sorted by
                              // id, site; on the module
inline constexpr llvm::StringLiteral kKernel =
    "ttatlas.kernel"; // JSON string (schema v6 or v7), on the function (pass 7)
// Precision policies the passes know. Names are versioned, so changing what a
// policy does means a new name.
inline constexpr llvm::StringLiteral kPrecisionPolicies[] = {"fp8-bf16-v1"};

// Every rejection goes through this, so all passes report the same way and
// tests can match the text: "atlas: unsupported <op-name>: <reason>" at the
// op's source location (the kernel's Python line).
// Each call in a named compile (beginCompile) is also recorded, so the Python
// backend can raise an exception that names the op, location, reason and
// `rule`, the id of the numerics rule that refused the op, if one did
// (ttatlas_take_refusals in Diagnostics.cpp).
InFlightDiagnostic emitUnsupported(Operation *op, const llvm::Twine &reason,
                                   StringRef rule = {});

// Names the compile that runs in `context`, so emitUnsupported records its
// rejections under `compile`; the plugin's pipeline callback calls it.
void beginCompile(MLIRContext *context, StringRef compile);

// A location as the manifest and dot_fp8_scales write it: "file:line:col" of
// the first file location inside `loc`, else the printed location.
std::string locationKey(Location loc);

// The effective value of numerics option `name` (without the ttatlas. prefix)
// on `module`, as the spec writes it ("true"/"false" for a bool): the module's
// tag, else the option's default. Empty for an
// unknown name or for dot_fp8_scales.
llvm::StringRef numericsOption(Operation *module, llvm::StringRef name);

// Whether `tag` is ttatlas.<option> for a numerics option.
bool isNumericsOptionTag(llvm::StringRef tag);

// The dot_fp8_scales entries of `module` by loc: {s_x, s_w}. Empty when the
// option is absent (the dialect's verifier rejects a malformed value).
llvm::StringMap<std::pair<int64_t, int64_t>> dotFp8Scales(Operation *module);

// The options in effect for `module`: the option defaults, then the module's
// ttatlas.<option> tags (the kernel options compiler.py writes).
numerics::Options moduleOptions(ModuleOp module);

// Records that the op at `loc` follows rule `rule` at site `site`. The module
// keeps one {id, site, count, loc} record per rule and site (count: how many
// ops; loc: the first one), sorted, so the manifest doesn't depend on the order
// ops were visited. The manifest lists the value rules the kernel's lowering
// used (pass 1 for each op, pass 7 for the matmul unit), and the refines and
// modifies rules that apply to it (seed, bias, fusion, NaN). outsideDomain: a
// compile-time constant at this op is outside the rule's domain; the record
// then carries domain = true.
void recordRule(ModuleOp module, numerics::Rule rule, llvm::StringRef site,
                Location loc, bool outsideDomain = false);

// Why `rule` cannot be followed, or "" when it can: its status is refused, or
// it is a planned rule that gives its site a value (nothing lowers it yet).
// Pass 1 and pass 7 both ask this before they record a rule.
std::string ruleRefusal(numerics::Rule rule);

} // namespace mlir::ttatlas

#endif // TRITON_ATLAS_DIALECT_TTATLAS_IR_DIALECT_H
