// Pass 7: the DRAM bases and ttatlas.kernel (schema v3), from the slots the
// emission walk read.
#include "Emitter.h"
#include "TTAtlas/AtlasTarget.h"

#include "Atlas/AtlasBoundaryABI.h"
#include "llvm/Support/JSON.h"

namespace mlir::triton {
namespace {

std::string typeName(Type type) {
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

llvm::json::Object slotJson(ttatlas::SlotAttr slot) {
  llvm::json::Object out;
  bool constant = slot.getKind() == ttatlas::SlotKind::constant;
  out["index"] = slot.getIndex();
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
  out["row_stride"] = slot.getRowStride();
  out["col_stride"] = slot.getColStride();
  // The raw bits of `other` in the tile dtype (it may be written in the host
  // dtype); absent means 0.
  if (FloatAttr other = slot.getOther()) {
    APFloat value = other.getValue();
    bool lost;
    value.convert(cast<FloatType>(slot.getTileDtype()).getFloatSemantics(),
                  APFloat::rmNearestTiesToEven, &lost);
    out["other"] = static_cast<int64_t>(value.bitcastToAPInt().getZExtValue());
  } else {
    out["other"] = nullptr;
  }
  return out;
}

// The manifest's `numerics` block: the profile, each option's value and whether
// the user set it (ttatlas.numerics_explicit lists the names set; a module
// without the tag, as in a pass test, has only defaults), the spec ids of rules
// whose result is not exactly torch's, the ops retyped from f32 to BF16 and,
// with quantize_fp8, the per-dot FP8 scales. Defaults below are AtlasOptions'
// (compiler.py).
LogicalResult numericsJson(ModuleOp module, llvm::json::Object &out,
                           function_ref<LogicalResult(const Twine &)> fail) {
  // A list option written by Python as a JSON string.
  auto jsonArray = [&](StringRef tag, llvm::json::Array &result) {
    auto text = module->getAttrOfType<StringAttr>(tag);
    if (!text)
      return success();
    llvm::Expected<llvm::json::Value> parsed =
        llvm::json::parse(text.getValue());
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      return fail(Twine(tag) + " is not valid JSON");
    }
    const llvm::json::Array *list = parsed->getAsArray();
    if (!list)
      return fail(Twine(tag) + " must be a JSON array");
    result = *list;
    return success();
  };
  // A list a pass wrote as an ArrayAttr of StringAttr; absent means empty.
  auto stringList = [&](StringRef tag, llvm::json::Array &result) {
    Attribute attr = module->getAttr(tag);
    if (!attr)
      return success();
    auto list = dyn_cast<ArrayAttr>(attr);
    if (!list)
      return fail(Twine(tag) + " must be a list of strings");
    for (Attribute item : list) {
      auto text = dyn_cast<StringAttr>(item);
      if (!text)
        return fail(Twine(tag) + " must be a list of strings");
      result.push_back(text.getValue().str());
    }
    return success();
  };

  llvm::json::Array explicitNames;
  if (failed(jsonArray(ttatlas::kNumericsExplicit, explicitNames)))
    return failure();
  auto isExplicit = [&](StringRef name) {
    return llvm::any_of(explicitNames, [&](const llvm::json::Value &value) {
      return value.getAsString() == name;
    });
  };
  auto stringOption = [&](StringRef tag, StringRef fallback) {
    auto text = module->getAttrOfType<StringAttr>(tag);
    return text ? text.getValue().str() : fallback.str();
  };
  auto boolOption = [&](StringRef tag) {
    auto flag = module->getAttrOfType<BoolAttr>(tag);
    return flag && flag.getValue();
  };

  std::string profile = stringOption(ttatlas::kNumericsProfile, "isa");
  llvm::json::Object options;
  auto addOption = [&](StringRef name, llvm::json::Value value) {
    options[name] = llvm::json::Object{{"value", std::move(value)},
                                       {"explicit", isExplicit(name)}};
  };
  addOption("numerics_profile", profile);
  addOption("matmul_unit", stringOption(ttatlas::kMatmulUnit, "mxu1"));
  addOption("exp_clamp", boolOption(ttatlas::kExpClamp));
  // Under torch the effective f32 arithmetic is refuse, so that is the default.
  addOption("f32_arithmetic",
            stringOption(ttatlas::kF32Arithmetic,
                         profile == "torch" ? "refuse" : "bf16"));
  addOption("dot_bf16_operands",
            stringOption(ttatlas::kDotBf16Operands, "refuse"));
  addOption("fold_bias_into_dot", boolOption(ttatlas::kFoldBiasIntoDot));

  llvm::json::Array rules, retyped;
  if (failed(stringList(ttatlas::kNumericsRules, rules)) ||
      failed(stringList(ttatlas::kNumericsF32Retyped, retyped)))
    return failure();
  // The declared scales (ttatlas.dot_fp8_scales) carry no dot location. The
  // manifest lists only per-dot entries {s_x, s_w, loc}, which a lowering pass
  // writes as ttatlas.numerics_dot_scales once it has matched scales to dots.
  llvm::json::Array dotScales;
  bool quantize =
      stringOption(ttatlas::kDotBf16Operands, "refuse") == "quantize_fp8";
  if (quantize) {
    if (!module->hasAttr(ttatlas::kNumericsDotScales))
      return fail("dot_bf16_operands = quantize_fp8 is not supported yet: no "
                  "pass has matched the scales to their dots (no " +
                  Twine(ttatlas::kNumericsDotScales) + ")");
    if (failed(jsonArray(ttatlas::kNumericsDotScales, dotScales)))
      return failure();
  }

  out["profile"] = profile;
  out["options"] = std::move(options);
  out["rules_not_torch_exact"] = std::move(rules);
  out["f32_retyped"] = std::move(retyped);
  if (quantize)
    out["dot_fp8_scales"] = std::move(dotScales);
  return success();
}

} // namespace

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
  int64_t base = ttatlas::target::kDefaultDramBase;
  if (Attribute attr = module->getAttr(ttatlas::kDramBase)) {
    auto integer = dyn_cast<IntegerAttr>(attr);
    if (!integer || !integer.getType().isSignlessInteger(64))
      return fail("ttatlas.dram_base must be i64");
    base = integer.getInt();
  }
  if (base < 0 || base > 0xffffffffLL ||
      tables.inputs.size() >
          (0x100000000ULL - base) / ttatlas::target::kSlotBytes)
    return fail("input slot window exceeds 32-bit Atlas DRAM");
  int64_t outputBase = base + static_cast<int64_t>(tables.inputs.size()) *
                                  ttatlas::target::kSlotBytes;
  Builder builder(function.getContext());
  function->setAttr("atlas.input_dram_base", builder.getI64IntegerAttr(base));
  function->setAttr("atlas.output_dram_base",
                    builder.getI64IntegerAttr(outputBase));
  auto abi = atlas::AtlasBoundaryABI::read(function);
  if (failed(abi) || failed(abi->verifySpans(function)))
    return failure();

  llvm::json::Object manifest;
  manifest["version"] = 3;
  manifest["name"] = function.getSymName();
  manifest["dram_base"] =
      llvm::json::Object{{"input", base}, {"output", outputBase}};
  for (auto [name, table] :
       {std::pair<StringRef, const std::map<int32_t, ttatlas::SlotAttr> *>{
            "inputs", &tables.inputs},
        {"outputs", &tables.outputs}}) {
    llvm::json::Array slots;
    for (const auto &entry : *table)
      slots.push_back(slotJson(entry.second));
    manifest[name] = std::move(slots);
  }
  manifest["grid"] = llvm::json::Array{1, 1, 1};
  llvm::json::Object numerics;
  if (failed(numericsJson(module, numerics, fail)))
    return failure();
  manifest["numerics"] = std::move(numerics);
  std::string text;
  llvm::raw_string_ostream(text) << llvm::json::Value(std::move(manifest));
  function->setAttr(ttatlas::kKernel, builder.getStringAttr(text));
  return success();
}

} // namespace mlir::triton
