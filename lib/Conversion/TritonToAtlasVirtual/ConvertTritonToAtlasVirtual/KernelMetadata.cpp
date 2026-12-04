// Pass 7: the DRAM bases and ttatlas.kernel (schema v6; v7 with a panel), from
// the slots the emission walk read and the numerics tags on the module.
#include "Emitter.h"
#include "triton-atlas/Target/AtlasTarget.h"

#include "Atlas/AtlasBoundaryABI.h"
#include "llvm/Support/JSON.h"

#include <map>
#include <set>

namespace mlir::triton {
namespace {

std::string typeName(Type type) {
  // The packer's name for a uint8 scale it converts to BF16 (boundary.py).
  if (isa<Float8E8M0FNUType>(type))
    return "e8m0";
  std::string text;
  llvm::raw_string_ostream(text) << type;
  return text;
}

llvm::json::Array array(ArrayRef<int64_t> values) {
  llvm::json::Array out;
  for (int64_t value : values)
    out.push_back(value);
  return out;
}

llvm::json::Object slotJson(ttatlas::SlotAttr slot, const SlotTables &tables,
                            bool input) {
  llvm::json::Object out;
  bool constant = slot.getKind() == ttatlas::SlotKind::constant;
  // Slots keep their pass-6 index in the tables; with a panel the manifest
  // numbers the window densely, and a panel slot has an offset instead.
  int32_t index = slot.getIndex();
  const PanelPlan *panel = input && tables.panel ? &*tables.panel : nullptr;
  auto windowIndex = [&](int32_t i) { return panel ? panel->window.at(i) : i; };
  if (panel && panel->offset.count(index))
    out["panel_offset"] = panel->offset.at(index);
  else
    out["index"] = windowIndex(index);
  out["kind"] = ttatlas::stringifySlotKind(slot.getKind());
  out["role"] = ttatlas::stringifySlotRole(slot.getRole());
  out["vector_layout"] = ttatlas::stringifyVectorLayout(slot.getVectorLayout());
  out["transposed"] = slot.getTransposed();
  out["host_dtype"] = typeName(slot.getHostDtype());
  out["tile_dtype"] = typeName(slot.getTileDtype());
  out["block"] = array(slot.getBlock());
  out["valid"] = array(slot.getValid());
  if (constant) {
    llvm::json::Array pattern;
    for (const APInt &bits : slot.getPattern().getValues<APInt>())
      pattern.push_back(static_cast<int64_t>(bits.getZExtValue()));
    out["pattern"] = std::move(pattern);
    return out;
  }
  out["arg"] = slot.getArg();
  out["offset"] = slot.getOffset();
  // The program ID coefficients (SlotAttr), zeros when the slot has none:
  // offset_pid is [x, y, z], valid_pid one [x, y, z] per field of valid.
  ArrayRef<int64_t> offsetPid = slot.getOffsetPid(),
                    validPid = slot.getValidPid();
  out["offset_pid"] = offsetPid.empty() ? array({0, 0, 0}) : array(offsetPid);
  llvm::json::Array validCoefficients;
  for (int field = 0; field < 4; ++field)
    validCoefficients.push_back(validPid.empty()
                                    ? array({0, 0, 0})
                                    : array(validPid.slice(field * 3, 3)));
  out["valid_pid"] = std::move(validCoefficients);
  out["row_stride"] = slot.getRowStride();
  out["col_stride"] = slot.getColStride();
  if (auto it = tables.companion.find(index); it != tables.companion.end())
    out["companion"] = windowIndex(it->second);
  if (auto it = tables.k.find(index); it != tables.k.end())
    out["k"] = it->second;
  // The raw bits of `other` in the tile dtype (it may be written in the host
  // dtype); absent means 0. A bias-route slot keeps the host dtype: the packer
  // derives its tile from the host values.
  if (FloatAttr other = slot.getOther()) {
    APFloat value = other.getValue();
    bool lost;
    Type bitsType = slot.getTileDtype();
    switch (slot.getRole()) {
    case ttatlas::SlotRole::bias_pieces_fp8:
    case ttatlas::SlotRole::bias_shift_bf16:
    case ttatlas::SlotRole::bias_unshift_bf16:
    case ttatlas::SlotRole::scale_shifted_bf16:
      bitsType = slot.getHostDtype();
      break;
    default:
      break;
    }
    value.convert(cast<FloatType>(bitsType).getFloatSemantics(),
                  APFloat::rmNearestTiesToEven, &lost);
    out["other"] = static_cast<int64_t>(value.bitcastToAPInt().getZExtValue());
  } else {
    out["other"] = nullptr;
  }
  return out;
}

// A JSON list held in a string tag; empty when the tag is absent.
llvm::json::Array jsonListTag(ModuleOp module, const Twine &tag) {
  auto text = module->getAttrOfType<StringAttr>(tag.str());
  if (!text)
    return {};
  llvm::Expected<llvm::json::Value> parsed = llvm::json::parse(text.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return {};
  }
  const llvm::json::Array *list = parsed->getAsArray();
  return list ? *list : llvm::json::Array();
}

// The spec's entry for a rule id; the module records ids only.
const ttatlas::numerics::RuleInfo &ruleOf(StringRef id) {
  std::optional<ttatlas::numerics::Rule> rule = ttatlas::numerics::findRule(id);
  assert(rule && "the module records only ids of the spec's rules");
  return ttatlas::numerics::ruleInfo(*rule);
}

// The manifest's `numerics` block (schema: ttatlas.kernel.v6.schema.json):
// every option's effective value and whether the user set it, the options whose
// value differs from the option's default, the rules the lowering applied with
// what each reports (status, authority, flags, bound), and the type changes
// (recordRule in Numerics.h). The module's tags were verified when they were
// set.
llvm::json::Object numericsJson(ModuleOp module) {
  llvm::json::Array explicitNames =
      jsonListTag(module, ttatlas::kNumericsExplicit);
  auto isExplicit = [&](StringRef name) {
    return llvm::any_of(explicitNames, [&](const llvm::json::Value &value) {
      return value.getAsString() == name;
    });
  };

  llvm::json::Object options;
  llvm::json::Array changed;
  auto add = [&](StringRef name, StringRef kind, StringRef optionDefault) {
    auto typed = [&](StringRef text) -> llvm::json::Value {
      return kind == "bool" ? llvm::json::Value(text == "true")
                            : llvm::json::Value(text.str());
    };
    llvm::json::Value value = nullptr;
    llvm::json::Value dflt = nullptr;
    bool differs;
    if (kind == "dot_scales") {
      llvm::json::Array scales =
          jsonListTag(module, Twine(ttatlas::kNumericsPrefix) + name);
      differs = !scales.empty();
      value = std::move(scales);
      dflt = llvm::json::Array();
    } else {
      StringRef text = ttatlas::numericsOption(module, name);
      differs = text != optionDefault;
      value = typed(text);
      dflt = typed(optionDefault);
    }
    if (differs)
      changed.push_back(llvm::json::Object{{"name", name.str()},
                                           {"value", value},
                                           {"default", std::move(dflt)}});
    options[name] = llvm::json::Object{{"value", std::move(value)},
                                       {"explicit", isExplicit(name)}};
  };
#define TTATLAS_NUMERICS_OPTION(name, kind, def, values) add(name, #kind, def);
#include "triton-atlas/Target/Numerics/numerics_options.inc"

  llvm::json::Array rules, typeChanges;
  if (auto records = module->getAttrOfType<ArrayAttr>(ttatlas::kNumericsRules))
    for (auto record : records.getAsRange<DictionaryAttr>()) {
      StringRef id = cast<StringAttr>(record.get("id")).getValue();
      StringRef site = cast<StringAttr>(record.get("site")).getValue();
      StringRef loc = cast<StringAttr>(record.get("loc")).getValue();
      int64_t count = cast<IntegerAttr>(record.get("count")).getInt();
      const ttatlas::numerics::RuleInfo &rule = ruleOf(id);
      rules.push_back(llvm::json::Object{
          {"id", id},
          {"site", site},
          {"loc", loc},
          {"count", count},
          {"status", rule.status},
          {"authority", rule.authority},
          {"flags",
           llvm::json::Object{
               {"differs_torch", !rule.differsFromTorch.empty()},
               {"differs_atlas_mlir", !rule.differsFromAtlasMlir.empty()},
               {"differs_atlascc", !rule.differsFromAtlascc.empty()},
               {"approx", rule.approx},
               {"assumes_domain",
                rule.assumesDomain || record.contains("domain")}}},
          {"bound", rule.differsFromTorch}});
      if (!rule.retype.empty())
        typeChanges.push_back(llvm::json::Object{{"site", site},
                                                 {"loc", loc},
                                                 {"count", count},
                                                 {"change", rule.retype}});
    }
  return llvm::json::Object{{"options", std::move(options)},
                            {"options_changed", std::move(changed)},
                            {"type_changes", std::move(typeChanges)},
                            {"rules", std::move(rules)}};
}

} // namespace

std::optional<int64_t> inputDramBase(ModuleOp module) {
  Attribute attr = module->getAttr(ttatlas::kDramBase);
  if (!attr)
    return ttatlas::target::kDefaultDramBase;
  auto integer = dyn_cast<IntegerAttr>(attr);
  if (!integer || !integer.getType().isSignlessInteger(64))
    return std::nullopt;
  return integer.getInt();
}

std::optional<int64_t> panelDramBase(ModuleOp module) {
  if (auto base = module->getAttrOfType<IntegerAttr>(ttatlas::kPanelDramBase))
    return base.getInt();
  return std::nullopt;
}

LogicalResult attachKernelMetadata(func::FuncOp function,
                                   const SlotTables &tables) {
  auto fail = [&](const Twine &reason) {
    return ttatlas::emitUnsupported(function, reason);
  };
  for (const auto *table : {&tables.inputs, &tables.outputs}) {
    int32_t expected = 0;
    for (const auto &entry : *table)
      if (entry.first != expected++)
        return fail("slot indices must be dense from zero (a slot no tile "
                    "reads leaves a gap)");
  }
  if (tables.inputs.empty() || tables.outputs.empty())
    return fail("placement needs at least one input and one output slot");

  ModuleOp module = function->getParentOfType<ModuleOp>();
  std::optional<int64_t> inputBase = inputDramBase(module);
  if (!inputBase)
    return fail("ttatlas.dram_base must be i64");
  int64_t base = *inputBase;
  // The window holds the slots the panel did not take; an empty window still
  // leaves one slot, so the output base is never the input base.
  const PanelPlan *panel = tables.panel ? &*tables.panel : nullptr;
  size_t windowSlots = panel ? panel->window.size() : tables.inputs.size();
  size_t windowSpan = std::max<size_t>(windowSlots, 1);
  if (base < 0 || base > 0xffffffffLL ||
      windowSpan > (0x100000000ULL - base) / ttatlas::target::kSlotBytes)
    return fail("input slot window exceeds 32-bit Atlas DRAM");
  int64_t outputBase =
      base + static_cast<int64_t>(windowSpan) * ttatlas::target::kSlotBytes;
  if (panel) {
    int64_t outputEnd =
        outputBase + static_cast<int64_t>(tables.outputs.size()) *
                         ttatlas::target::kSlotBytes;
    if (panel->base % ttatlas::target::kDramAlignment != 0 ||
        panel->base + panel->bytes > 0x100000000LL)
      return fail("keep_k_loop: the panel must be 1024-aligned and end below "
                  "2^32");
    if (panel->base < outputEnd && base < panel->base + panel->bytes)
      return fail("keep_k_loop: the panel overlaps the input or output slot "
                  "windows");
  }
  Builder builder(function.getContext());
  function->setAttr("atlas.input_dram_base", builder.getI64IntegerAttr(base));
  function->setAttr("atlas.output_dram_base",
                    builder.getI64IntegerAttr(outputBase));
  auto abi = atlas::AtlasBoundaryABI::read(function);
  if (failed(abi) || failed(abi->verifySpans(function)))
    return failure();

  llvm::json::Object manifest;
  manifest["version"] = panel ? 7 : 6;
  manifest["name"] = function.getSymName();
  llvm::json::Object bases{{"input", base}, {"output", outputBase}};
  if (panel) {
    bases["panel"] = panel->base;
    bases["panel_bytes"] = panel->bytes;
  }
  manifest["dram_base"] = std::move(bases);
  llvm::json::Array windowJson, panelJson, outputJson;
  for (const auto &entry : tables.inputs)
    (panel && panel->offset.count(entry.first) ? panelJson : windowJson)
        .push_back(slotJson(entry.second, tables, true));
  for (const auto &entry : tables.outputs)
    outputJson.push_back(slotJson(entry.second, tables, false));
  manifest["inputs"] = std::move(windowJson);
  manifest["outputs"] = std::move(outputJson);
  if (panel)
    manifest["panel"] = std::move(panelJson);
  manifest["numerics"] = numericsJson(module);
  std::string text;
  llvm::raw_string_ostream(text) << llvm::json::Value(std::move(manifest));
  function->setAttr(ttatlas::kKernel, builder.getStringAttr(text));
  return success();
}

} // namespace mlir::triton
