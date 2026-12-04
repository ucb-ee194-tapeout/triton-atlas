// G1: normalize GLIR's representation-only tensor layouts into the ordinary
// TTIR type contract consumed by Atlas. A Gluon layout changes distribution,
// not logical shape, element type, or SSA value flow.
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"

#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton {

#define GEN_PASS_DEF_LOWERGLUONLAYOUTSTOTTIR
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

namespace {

Type eraseEncoding(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type); tensor && tensor.getEncoding())
    return tensor.cloneWithEncoding({});
  return type;
}

bool isLayoutFree(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return !tensor || !tensor.getEncoding();
}

bool isLayoutFreeOperation(Operation *op) {
  return llvm::all_of(op->getOperandTypes(), isLayoutFree) &&
         llvm::all_of(op->getResultTypes(), isLayoutFree);
}

// Layout removal is strictly one-to-one. Mutating result and block-argument
// types preserves regions, terminators, and SSA value flow. Rewrite type-bearing
// attributes along with SSA types, including function signatures and literals.
void eraseAllTensorEncodings(ModuleOp module) {
  AttrTypeReplacer replacer;
  replacer.addReplacement(eraseEncoding);
  replacer.addReplacement([](DenseElementsAttr elements) -> std::optional<Attribute> {
    auto tensor = dyn_cast<RankedTensorType>(elements.getType());
    if (!tensor || !tensor.getEncoding())
      return std::nullopt;
    return elements.reshape(tensor.cloneWithEncoding({}));
  });
  replacer.recursivelyReplaceElementsIn(module, /*replaceAttrs=*/true,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/true);
}

struct LowerGluonLayoutsToTTIR
    : impl::LowerGluonLayoutsToTTIRBase<LowerGluonLayoutsToTTIR> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Both layout-only operations become identities after type normalization.
    eraseAllTensorEncodings(module);
    WalkResult folded = module.walk([&](Operation *op) {
      if (!isa<gluon::SetAutoLayoutOp, gpu::ConvertLayoutOp>(op))
        return WalkResult::advance();

      Value source = op->getOperand(0);
      Value result = op->getResult(0);
      if (source.getType() != result.getType()) {
        op->emitError("Atlas Gluon layout normalization cannot erase a logical type change");
        return WalkResult::interrupt();
      }
      result.replaceAllUsesWith(source);
      op->erase();
      return WalkResult::advance();
    });
    if (folded.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    bool failed = false;
    module.walk([&](Operation *op) {
      StringRef dialect = op->getName().getDialectNamespace();
      if (dialect == "gluon" || dialect == "ttg" ||
          !isLayoutFreeOperation(op)) {
        op->emitError("Atlas Gluon layout normalization left an encoded value or layout operation");
        failed = true;
      }
    });
    if (failed)
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::triton
