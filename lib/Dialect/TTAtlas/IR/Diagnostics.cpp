// The one rejection format every pass uses: "atlas: unsupported <op>:
// <reason>". Each rejection is also kept in a list per compile that the
// Python backend takes after a failed pass run (ttatlas_take_refusals), so it
// can raise an exception that names the op, location, reason and rule instead
// of MLIR's "PassManager::run failed".
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace mlir::ttatlas {
namespace {
struct Refusal {
  std::string op, loc, reason, rule;
};
// Each compile runs in its own MLIRContext (Triton makes one per compile), and
// beginCompile names it, so compiles on different threads keep separate lists.
// The mutex covers both maps: a pass manager may run function passes on
// several threads.
std::mutex refusalsMutex;
std::map<MLIRContext *, std::string> compileOf;
std::map<std::string, std::vector<Refusal>> refusals;
} // namespace

void beginCompile(MLIRContext *context, StringRef compile) {
  std::lock_guard<std::mutex> lock(refusalsMutex);
  compileOf[context] = compile.str();
}

std::string locationKey(Location loc) {
  if (auto file = loc->findInstanceOf<FileLineColLoc>())
    return (file.getFilename().getValue() + ":" + Twine(file.getLine()) + ":" +
            Twine(file.getColumn()))
        .str();
  std::string text;
  llvm::raw_string_ostream os(text);
  loc.print(os);
  return text;
}

InFlightDiagnostic emitUnsupported(Operation *op, const llvm::Twine &reason,
                                   StringRef rule) {
  {
    std::lock_guard<std::mutex> lock(refusalsMutex);
    // A context no compile named (triton-atlas-opt, lit) records nothing.
    auto compile = compileOf.find(op->getContext());
    if (compile != compileOf.end())
      refusals[compile->second].push_back({op->getName().getStringRef().str(),
                                           locationKey(op->getLoc()),
                                           reason.str(), rule.str()});
  }
  return op->emitError() << "atlas: unsupported " << op->getName() << ": "
                         << reason;
}

} // namespace mlir::ttatlas

// Returns the rejections of compile `compile` as a JSON array of
// {"op", "loc", "reason", "rule"} ("rule" is null unless a numerics rule
// refused the op), sorted (function passes may run on several threads, so the
// record order is not fixed), and forgets the compile. The caller owns the
// string and frees it with ttatlas_free. Exported for compiler.py, which calls
// both through ctypes.
extern "C" __attribute__((visibility("default"))) char *
ttatlas_take_refusals(const char *compile) {
  using namespace mlir::ttatlas;
  std::vector<Refusal> taken;
  {
    std::lock_guard<std::mutex> lock(refusalsMutex);
    auto found = refusals.find(compile);
    if (found != refusals.end()) {
      taken.swap(found->second);
      refusals.erase(found);
    }
    for (auto it = compileOf.begin(); it != compileOf.end();)
      it = it->second == compile ? compileOf.erase(it) : std::next(it);
  }
  llvm::sort(taken, [](const Refusal &a, const Refusal &b) {
    return std::tie(a.loc, a.op, a.reason) < std::tie(b.loc, b.op, b.reason);
  });
  llvm::json::Array list;
  for (const Refusal &r : taken)
    list.push_back(llvm::json::Object{
        {"op", r.op},
        {"loc", r.loc},
        {"reason", r.reason},
        {"rule", r.rule.empty() ? llvm::json::Value(nullptr)
                                : llvm::json::Value(r.rule)}});
  std::string json;
  llvm::raw_string_ostream(json) << llvm::json::Value(std::move(list));
  return strdup(json.c_str());
}

extern "C" __attribute__((visibility("default"))) void
ttatlas_free(char *text) {
  free(text);
}
