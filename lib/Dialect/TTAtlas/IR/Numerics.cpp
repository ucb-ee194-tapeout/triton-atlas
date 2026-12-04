// moduleOptions, recordRule and ruleRefusal (declared in
// triton-atlas/Dialect/TTAtlas/IR/Dialect.h).
#include "triton-atlas/Target/Numerics/Numerics.h"

#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::ttatlas {

numerics::Options moduleOptions(ModuleOp module) {
  numerics::Options options;
  // numericsOption falls back to the option's default, so every choice option
  // can be read the same way.
#define TTATLAS_NUMERICS_OPTION(name, kind, def, values)                       \
  if (StringRef(#kind) != "dot_scales")                                        \
    numerics::setOption(options, name, numericsOption(module, name));
#include "triton-atlas/Target/Numerics/numerics_options.inc"
  // bias_on_mxu has no effect off mxu1 or off rne (Numerics.td): the rules see
  // it off, so the bias add keeps its add rule.
  if (options.matmul_unit != numerics::matmul_unit_v::v_mxu1 ||
      options.add_rounding != numerics::add_rounding_v::v_rne)
    options.bias_on_mxu = numerics::bias_on_mxu_v::v_false;
  return options;
}

void recordRule(ModuleOp module, numerics::Rule rule, llvm::StringRef site,
                Location loc, bool outsideDomain) {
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
  auto record = [&](int64_t count, StringRef where, bool domain) {
    NamedAttrList fields;
    fields.append("id", b.getStringAttr(id));
    fields.append("site", b.getStringAttr(site));
    fields.append("count", b.getI64IntegerAttr(count));
    fields.append("loc", b.getStringAttr(where));
    if (domain)
      fields.append("domain", b.getBoolAttr(true));
    return b.getDictionaryAttr(fields);
  };
  Key wanted{id, site};
  auto at = llvm::lower_bound(
      records, wanted, [&](Attribute a, const Key &k) { return key(a) < k; });
  if (at != records.end() && key(*at) == wanted) {
    auto old = cast<DictionaryAttr>(*at);
    *at = record(cast<IntegerAttr>(old.get("count")).getInt() + 1,
                 cast<StringAttr>(old.get("loc")).getValue(),
                 outsideDomain || old.contains("domain"));
  } else {
    records.insert(at, record(1, locationKey(loc), outsideDomain));
  }
  module->setAttr(kNumericsRules, b.getArrayAttr(records));
}

std::string ruleRefusal(numerics::Rule rule) {
  const numerics::RuleInfo &info = numerics::ruleInfo(rule);
  if (info.status == "refused")
    return (Twine("refused by numerics rule ") + info.id).str();
  // A planned rule that gives a site its value has no lowering.
  if (info.status == "planned" && info.slot == numerics::Slot::value)
    return (Twine("numerics rule ") + info.id + " is not lowered yet").str();
  return "";
}

} // namespace mlir::ttatlas
