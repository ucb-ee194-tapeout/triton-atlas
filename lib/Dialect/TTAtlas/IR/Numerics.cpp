// moduleOptions, recordRule and ruleRefusal (declared in
// triton-atlas/Dialect/TTAtlas/IR/Dialect.h).
#include "triton-atlas/Target/Numerics/Numerics.h"

#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::ttatlas {

numerics::Options moduleOptions(ModuleOp module) {
  numerics::Options options;
  numerics::setOption(options, "numerics_profile",
                      numericsOption(module, "numerics_profile"));
  options = numerics::defaultsFor(options.numerics_profile);
  // numericsOption already falls back to the profile's default, so every choice
  // option can be read the same way.
#define TTATLAS_NUMERICS_OPTION(name, kind, def, values)                       \
  if (StringRef(#kind) != "dot_scales")                                        \
    numerics::setOption(options, name, numericsOption(module, name));
#include "triton-atlas/Target/Numerics/numerics_options.inc"
  return options;
}

void recordRule(ModuleOp module, numerics::Rule rule, llvm::StringRef site,
                Location loc) {
  Builder b(module.getContext());
  StringRef id = numerics::ruleInfo(rule).id;
  SmallVector<Attribute> records;
  if (auto existing = module->getAttrOfType<ArrayAttr>(kNumericsRules))
    records.assign(existing.begin(), existing.end());
  using Key = std::pair<StringRef, StringRef>;
  auto key = [](Attribute a) -> Key {
    auto d = cast<DictionaryAttr>(a);
    return {cast<StringAttr>(d.get("id")).getValue(),
            cast<StringAttr>(d.get("site")).getValue()};
  };
  auto record = [&](int64_t count, StringRef where) {
    return b.getDictionaryAttr(
        {b.getNamedAttr("id", b.getStringAttr(id)),
         b.getNamedAttr("site", b.getStringAttr(site)),
         b.getNamedAttr("count", b.getI64IntegerAttr(count)),
         b.getNamedAttr("loc", b.getStringAttr(where))});
  };
  Key wanted{id, site};
  auto at = llvm::lower_bound(
      records, wanted, [&](Attribute a, const Key &k) { return key(a) < k; });
  if (at != records.end() && key(*at) == wanted) {
    auto old = cast<DictionaryAttr>(*at);
    *at = record(cast<IntegerAttr>(old.get("count")).getInt() + 1,
                 cast<StringAttr>(old.get("loc")).getValue());
  } else {
    records.insert(at, record(1, locationKey(loc)));
  }
  module->setAttr(kNumericsRules, b.getArrayAttr(records));
}

std::string ruleRefusal(ModuleOp module, numerics::Rule rule) {
  const numerics::RuleInfo &info = numerics::ruleInfo(rule);
  if (info.status == "refused")
    return (Twine("refused by numerics rule ") + info.id).str();
  if (info.status == "planned" &&
      numericsOption(module, "numerics_profile") == "reference")
    return (Twine("numerics rule ") + info.id +
            " is planned: numerics_profile = reference refuses an op whose "
            "rule has no lowering yet")
        .str();
  return "";
}

} // namespace mlir::ttatlas
