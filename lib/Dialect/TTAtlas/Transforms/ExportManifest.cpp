// Writes the kernel's ttatlas.kernel manifest as plain JSON, so a person or a
// script can read it from the command line. On triton-atlas-opt the manifest
// prints as an escaped string inside the IR; this pass writes the string
// itself. It writes the same text compiler.py copies into the compile metadata,
// plus a final newline. It does not change the IR.
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/FileUtilities.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"
#include "llvm/Support/ToolOutputFile.h"

namespace mlir::ttatlas {
namespace {
struct ExportManifest : PassWrapper<ExportManifest, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExportManifest)

  ExportManifest() = default;
  ExportManifest(const ExportManifest &other) : PassWrapper(other) {}

  Option<std::string> out{*this, "out",
                          llvm::cl::desc("File to write the manifest JSON to; "
                                         "'-' is standard output"),
                          llvm::cl::init("-")};

  StringRef getArgument() const final { return "ttatlas-export-manifest"; }
  StringRef getDescription() const final {
    return "Write the kernel's ttatlas.kernel manifest as plain JSON";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<StringAttr> manifests;
    module.walk([&](func::FuncOp fn) {
      if (auto manifest = fn->getAttrOfType<StringAttr>(kKernel))
        manifests.push_back(manifest);
    });
    // Triton compiles one kernel per module.
    if (manifests.size() != 1) {
      module.emitError("expected exactly one function with a ")
          << kKernel << " manifest, found " << manifests.size();
      return signalPassFailure();
    }

    std::string error;
    auto file = openOutputFile(out, &error);
    if (!file) {
      module.emitError("cannot open manifest output: ") << error;
      return signalPassFailure();
    }
    file->os() << manifests.front().getValue() << "\n";
    file->keep();
  }
};
} // namespace

void registerExportManifestPass() {
  static PassRegistration<ExportManifest> registration;
}
} // namespace mlir::ttatlas
