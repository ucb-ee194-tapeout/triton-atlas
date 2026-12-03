// The one rejection format every pass uses: "atlas: unsupported <op>:
// <reason>". Each rejection is also kept in a list that the Python backend
// takes after a failed pass run (ttatlas_take_refusals), so it can raise an
// exception that names the op, location and reason instead of MLIR's
// "PassManager::run failed".
#include "TTAtlas/TTAtlas.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <tuple>
#include <vector>

namespace mlir::ttatlas {
namespace {
struct Refusal {
  std::string op, loc, reason;
};
// A pass manager may run function passes on several threads.
std::mutex refusalsMutex;
std::vector<Refusal> refusals;
} // namespace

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

InFlightDiagnostic emitUnsupported(Operation *op, const llvm::Twine &reason) {
  {
    std::lock_guard<std::mutex> lock(refusalsMutex);
    refusals.push_back({op->getName().getStringRef().str(),
                        locationKey(op->getLoc()), reason.str()});
  }
  return op->emitError() << "atlas: unsupported " << op->getName() << ": "
                         << reason;
}

} // namespace mlir::ttatlas

// Returns the rejections recorded since the last call as a JSON array of
// {"op", "loc", "reason"}, sorted (function passes may run on several threads,
// so the record order is not fixed), and clears the list. The caller owns the
// string and frees it with ttatlas_free. Exported for compiler.py, which calls
// both through ctypes. The list is process-wide: two compiles running at once
// in different threads would see each other's rejections.
extern "C" __attribute__((visibility("default"))) char *
ttatlas_take_refusals() {
  using namespace mlir::ttatlas;
  std::vector<Refusal> taken;
  {
    std::lock_guard<std::mutex> lock(refusalsMutex);
    taken.swap(refusals);
  }
  llvm::sort(taken, [](const Refusal &a, const Refusal &b) {
    return std::tie(a.loc, a.op, a.reason) < std::tie(b.loc, b.op, b.reason);
  });
  llvm::json::Array list;
  for (const Refusal &r : taken)
    list.push_back(
        llvm::json::Object{{"op", r.op}, {"loc", r.loc}, {"reason", r.reason}});
  std::string json;
  llvm::raw_string_ostream(json) << llvm::json::Value(std::move(list));
  return strdup(json.c_str());
}

extern "C" __attribute__((visibility("default"))) void
ttatlas_free(char *text) {
  free(text);
}
