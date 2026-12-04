// The ttatlas dialect: registration, the typed attributes' verifiers, and the
// check of every ttatlas.* tag on every op. Shape follows triton v3.9.0
// lib/Dialect/TritonGPU/IR/Dialect.cpp.
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"
#include "triton-atlas/Target/AtlasTarget.h"

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/JSON.h"

#include "triton-atlas/Dialect/TTAtlas/IR/TTAtlasEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "triton-atlas/Dialect/TTAtlas/IR/TTAtlasAttrs.cpp.inc"

#include "triton-atlas/Dialect/TTAtlas/IR/TTAtlasDialect.cpp.inc"

namespace mlir::ttatlas {

void TTAtlasDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "triton-atlas/Dialect/TTAtlas/IR/TTAtlasAttrs.cpp.inc"
      >();
}

// A rectangle [lo_row, lo_col, hi_row, hi_col] inside the 32x32 tile.
static bool isTileBox(ArrayRef<int64_t> box, bool mayBeEmpty) {
  if (box.size() != 4)
    return false;
  for (int axis = 0; axis < 2; ++axis)
    if (box[axis] < 0 || box[axis + 2] > 32 ||
        (mayBeEmpty ? box[axis] > box[axis + 2] : box[axis] >= box[axis + 2]))
      return false;
  return true;
}

LogicalResult SlotAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                               int32_t index, SlotKind kind, int32_t arg,
                               SlotRole, int64_t offset, int64_t rowStride,
                               int64_t colStride, ArrayRef<int64_t> block,
                               ArrayRef<int64_t> valid,
                               ArrayRef<int64_t> offsetPid,
                               ArrayRef<int64_t> validPid, FloatAttr other,
                               DenseIntElementsAttr pattern, VectorLayout, bool,
                               Type hostDtype, Type tileDtype) {
  if (index < 0 || arg < 0 || offset < 0)
    return emitError() << "slot index, arg and offset must be non-negative";
  if (!isa<IntegerType, FloatType>(hostDtype) ||
      !isa<IntegerType, FloatType>(tileDtype))
    return emitError() << "slot host_dtype and tile_dtype must be scalar "
                          "integer or float types";
  // Coefficients of the program IDs: absent, or all three (four times three
  // for valid) with at least one not zero, so a slot has one spelling.
  auto coefficients = [](ArrayRef<int64_t> values, size_t size) {
    return values.empty() ||
           (values.size() == size &&
            llvm::any_of(values, [](int64_t c) { return c; }));
  };
  if (!coefficients(offsetPid, 3) || !coefficients(validPid, 12))
    return emitError() << "slot offset_pid needs 3 and valid_pid 12 "
                          "coefficients, not all zero";
  if (!isTileBox(block, false) ||
      (validPid.empty() ? !isTileBox(valid, true) : valid.size() != 4))
    return emitError() << "slot block must be a non-empty and valid a "
                          "possibly empty [lo_row, lo_col, hi_row, hi_col] "
                          "box inside the 32x32 tile";
  for (int axis = 0; axis < 2 && validPid.empty(); ++axis)
    if (valid[axis] < block[axis] || valid[axis + 2] > block[axis + 2])
      return emitError() << "slot valid box must lie inside its block";
  if (kind == SlotKind::memory) {
    if (other && other.getType() != tileDtype && other.getType() != hostDtype)
      return emitError() << "slot other must have the host or tile dtype";
    return success();
  }
  if (arg != 0 || offset != 0 || rowStride != 0 || colStride != 0 || other ||
      !offsetPid.empty() || !validPid.empty())
    return emitError() << "a constant slot has no arg, offset, strides, "
                          "program ID coefficients or other";
  auto type = pattern ? dyn_cast<RankedTensorType>(pattern.getType())
                      : RankedTensorType();
  if (!type || type.getShape() != ArrayRef<int64_t>{32, 32} ||
      !type.getElementType().isInteger(16))
    return emitError()
           << "a constant slot needs a pattern of type tensor<32x32xi16>";
  return success();
}

// Parses `name =`.
static ParseResult parseField(AsmParser &parser, StringRef name) {
  return failure(parser.parseKeyword(name) || parser.parseEqual());
}

template <typename Enum>
static ParseResult parseEnumField(AsmParser &parser, StringRef name,
                                  std::optional<Enum> (*symbolize)(StringRef),
                                  Enum &result) {
  StringRef keyword;
  SMLoc loc = parser.getCurrentLocation();
  if (parseField(parser, name) || parser.parseKeyword(&keyword))
    return failure();
  auto value = symbolize(keyword);
  if (!value)
    return parser.emitError(loc, "unknown ") << name << " '" << keyword << "'";
  result = *value;
  return success();
}

static ParseResult parseIntField(AsmParser &parser, StringRef name,
                                 int64_t &result) {
  return failure(parseField(parser, name) || parser.parseInteger(result));
}

static ParseResult parseBox(AsmParser &parser, StringRef name,
                            SmallVectorImpl<int64_t> &box) {
  return failure(
      parseField(parser, name) ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&] {
        box.emplace_back();
        return parser.parseInteger(box.back());
      }));
}

// `inf`, `-inf` and `nan` are words here; the generic float parser reads only
// hex for them.
static ParseResult parseOther(AsmParser &parser, FloatAttr &other) {
  bool negative = succeeded(parser.parseOptionalMinus());
  bool inf = succeeded(parser.parseOptionalKeyword("inf"));
  bool nan = !inf && !negative && succeeded(parser.parseOptionalKeyword("nan"));
  if (!inf && !nan) {
    if (negative)
      return parser.emitError(parser.getCurrentLocation(), "expected inf");
    return parser.parseAttribute(other);
  }
  FloatType type;
  if (parser.parseColon() || parser.parseType(type))
    return failure();
  const llvm::fltSemantics &semantics = type.getFloatSemantics();
  other = FloatAttr::get(type, inf ? APFloat::getInf(semantics, negative)
                                   : APFloat::getQNaN(semantics));
  return success();
}

Attribute SlotAttr::parse(AsmParser &parser, Type) {
  int64_t index = 0, arg = 0, offset = 0, rowStride = 0, colStride = 0;
  SlotKind kind;
  SlotRole role;
  VectorLayout layout;
  SmallVector<int64_t, 4> block, valid;
  SmallVector<int64_t, 12> offsetPid, validPid;
  FloatAttr other;
  DenseIntElementsAttr pattern;
  Type hostDtype, tileDtype;
  StringRef transposed;
  auto comma = [&] { return parser.parseComma(); };
  if (parser.parseLess() || parseIntField(parser, "index", index) || comma() ||
      parseEnumField(parser, "kind", symbolizeSlotKind, kind) || comma())
    return {};
  if (kind == SlotKind::memory &&
      (parseIntField(parser, "arg", arg) || comma()))
    return {};
  if (parseEnumField(parser, "role", symbolizeSlotRole, role) || comma())
    return {};
  if (kind == SlotKind::memory &&
      (parseIntField(parser, "offset", offset) || comma() ||
       parseIntField(parser, "row_stride", rowStride) || comma() ||
       parseIntField(parser, "col_stride", colStride) || comma()))
    return {};
  if (parseBox(parser, "block", block) || comma() ||
      parseBox(parser, "valid", valid) || comma())
    return {};
  for (auto [name, list] :
       {std::pair{"offset_pid", &offsetPid}, std::pair{"valid_pid", &validPid}})
    if (kind == SlotKind::memory &&
        succeeded(parser.parseOptionalKeyword(name)) &&
        (parser.parseEqual() ||
         parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                        [&] {
                                          list->emplace_back();
                                          return parser.parseInteger(
                                              list->back());
                                        }) ||
         comma()))
      return {};
  if (kind == SlotKind::constant) {
    if (parseField(parser, "pattern") || parser.parseAttribute(pattern) ||
        comma())
      return {};
  } else if (succeeded(parser.parseOptionalKeyword("other"))) {
    if (parser.parseEqual() || parseOther(parser, other) || comma())
      return {};
  }
  SMLoc transposedLoc;
  if (parseEnumField(parser, "vector_layout", symbolizeVectorLayout, layout) ||
      comma() || parseField(parser, "transposed") ||
      (transposedLoc = parser.getCurrentLocation(),
       parser.parseKeyword(&transposed)) ||
      comma() || parseField(parser, "host_dtype") ||
      parser.parseType(hostDtype) || comma() ||
      parseField(parser, "tile_dtype") || parser.parseType(tileDtype) ||
      parser.parseGreater())
    return {};
  if (transposed != "true" && transposed != "false") {
    parser.emitError(transposedLoc, "transposed must be true or false");
    return {};
  }
  return parser.getChecked<SlotAttr>(
      parser.getContext(), static_cast<int32_t>(index), kind,
      static_cast<int32_t>(arg), role, offset, rowStride, colStride, block,
      valid, offsetPid, validPid, other, pattern, layout, transposed == "true",
      hostDtype, tileDtype);
}

void SlotAttr::print(AsmPrinter &printer) const {
  bool memory = getKind() == SlotKind::memory;
  printer << "<index = " << getIndex()
          << ", kind = " << stringifySlotKind(getKind());
  if (memory)
    printer << ", arg = " << getArg();
  printer << ", role = " << stringifySlotRole(getRole());
  if (memory)
    printer << ", offset = " << getOffset()
            << ", row_stride = " << getRowStride()
            << ", col_stride = " << getColStride();
  printer << ", block = [" << getBlock() << "], valid = [" << getValid() << "]";
  if (!getOffsetPid().empty())
    printer << ", offset_pid = [" << getOffsetPid() << "]";
  if (!getValidPid().empty())
    printer << ", valid_pid = [" << getValidPid() << "]";
  if (FloatAttr other = getOther()) {
    APFloat value = other.getValue();
    printer << ", other = ";
    if (value.isNaN())
      printer << "nan : " << other.getType();
    else if (value.isInfinity())
      printer << (value.isNegative() ? "-inf" : "inf") << " : "
              << other.getType();
    else
      printer << other;
  }
  if (DenseIntElementsAttr pattern = getPattern())
    printer << ", pattern = " << pattern;
  printer << ", vector_layout = " << stringifyVectorLayout(getVectorLayout())
          << ", transposed = " << (getTransposed() ? "true" : "false")
          << ", host_dtype = " << getHostDtype()
          << ", tile_dtype = " << getTileDtype() << ">";
}

LogicalResult KChainAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                 int32_t id, int32_t pos, int32_t len) {
  if (id < 0 || len < 1 || pos < 0 || pos >= len)
    return emitError() << "k_chain needs id >= 0, len >= 1 and 0 <= pos < len";
  return success();
}

// The ttatlas.kernel JSON must parse and say which schema version it follows.
// JSON has one number type, so "version": 1.0 reads as 1 too; that is harmless.
static LogicalResult verifyKernelJson(Operation *op, Attribute value) {
  auto text = dyn_cast<StringAttr>(value);
  if (!text)
    return op->emitOpError() << kKernel << " must be a JSON string";
  llvm::Expected<llvm::json::Value> parsed = llvm::json::parse(text.getValue());
  if (!parsed)
    return op->emitOpError()
           << kKernel
           << " is not valid JSON: " << llvm::toString(parsed.takeError());
  const llvm::json::Object *object = parsed->getAsObject();
  std::optional<int64_t> version =
      object ? object->getInteger("version") : std::nullopt;
  if (version != 6 && version != 7)
    return op->emitOpError()
           << kKernel << " must be a JSON object with \"version\": 6 or 7";
  return success();
}

// The numerics option tables, generated from Numerics.td by
// numerics-tblgen.
namespace {
struct NumericsOption {
  StringRef name, kind, defaultValue, values; // values joined with '|'
};
struct NumericsLink {
  StringRef name, value, other; // REQUIRES: name=value needs other non-empty
};
struct NumericsUsedWith {
  StringRef name, other, value; // name non-empty only with other=value
};
constexpr NumericsOption kNumericsOptions[] = {
#define TTATLAS_NUMERICS_OPTION(name, kind, def, values)                       \
  {name, #kind, def, values},
#include "triton-atlas/Target/Numerics/numerics_options.inc"
};
constexpr NumericsLink kNumericsRequires[] = {
#define TTATLAS_NUMERICS_REQUIRES(name, value, other) {name, value, other},
#include "triton-atlas/Target/Numerics/numerics_options.inc"
};
constexpr NumericsUsedWith kNumericsUsedWith[] = {
#define TTATLAS_NUMERICS_USED_WITH(name, other, value) {name, other, value},
#include "triton-atlas/Target/Numerics/numerics_options.inc"
};
} // namespace

// The option a tag names (ttatlas.<option>), or null.
static const NumericsOption *findNumericsOption(StringRef tag) {
  if (!tag.consume_front(kNumericsPrefix))
    return nullptr;
  for (const NumericsOption &option : kNumericsOptions)
    if (option.name == tag)
      return &option;
  return nullptr;
}

// The spec's text for a tag value: the string, or "true"/"false"; empty if the
// attribute is neither.
static StringRef optionText(Attribute value) {
  if (auto text = dyn_cast_or_null<StringAttr>(value))
    return text.getValue();
  if (auto flag = dyn_cast_or_null<BoolAttr>(value))
    return flag.getValue() ? "true" : "false";
  return "";
}

bool isNumericsOptionTag(StringRef tag) {
  return findNumericsOption(tag) != nullptr;
}

StringRef numericsOption(Operation *module, StringRef name) {
  const NumericsOption *option =
      findNumericsOption((Twine(kNumericsPrefix) + name).str());
  if (!option || option->kind == "dot_scales")
    return "";
  if (Attribute tag = module->getAttr((Twine(kNumericsPrefix) + name).str()))
    return optionText(tag);
  return option->defaultValue;
}

// Parses a dot_fp8_scales value: a JSON string holding a list of
// {"loc", "s_x", "s_w"} with a non-empty loc, each loc once, and exponents in
// the E8M0 range. Returns the number of entries, or an error text.
static FailureOr<size_t> parseDotScales(Attribute value, std::string &error) {
  auto text = dyn_cast<StringAttr>(value);
  std::optional<llvm::json::Value> parsed;
  if (text) {
    llvm::Expected<llvm::json::Value> json = llvm::json::parse(text.getValue());
    if (json)
      parsed = std::move(*json);
    else
      llvm::consumeError(json.takeError());
  }
  const llvm::json::Array *list = parsed ? parsed->getAsArray() : nullptr;
  if (!list) {
    error = "a JSON list in a string";
    return failure();
  }
  llvm::StringSet<> locs;
  for (const llvm::json::Value &entry : *list) {
    const llvm::json::Object *object = entry.getAsObject();
    std::optional<StringRef> loc =
        object ? object->getString("loc") : std::nullopt;
    if (!object || object->size() != 3 || !loc || loc->empty() ||
        !object->getInteger("s_x") || !object->getInteger("s_w")) {
      error = "a list of {loc, s_x, s_w} entries with a loc and two integers";
      return failure();
    }
    if (!locs.insert(*loc).second) {
      error =
          ("a list naming each loc once; " + *loc + " is there twice").str();
      return failure();
    }
    for (StringRef key : {"s_x", "s_w"}) {
      int64_t exponent = *object->getInteger(key);
      if (exponent < kE8m0MinExponent || exponent > kE8m0MaxExponent) {
        error = ("exponents within [" + Twine(kE8m0MinExponent) + ", " +
                 Twine(kE8m0MaxExponent) + "] (E8M0 effective range)")
                    .str();
        return failure();
      }
    }
  }
  return list->size();
}

llvm::StringMap<std::pair<int64_t, int64_t>> dotFp8Scales(Operation *module) {
  llvm::StringMap<std::pair<int64_t, int64_t>> scales;
  auto text = module->getAttrOfType<StringAttr>(kDotFp8Scales);
  if (!text)
    return scales;
  llvm::Expected<llvm::json::Value> json = llvm::json::parse(text.getValue());
  if (!json) {
    llvm::consumeError(json.takeError());
    return scales;
  }
  if (const llvm::json::Array *list = json->getAsArray())
    for (const llvm::json::Value &entry : *list)
      if (const llvm::json::Object *object = entry.getAsObject())
        if (std::optional<StringRef> loc = object->getString("loc"))
          scales[*loc] = {object->getInteger("s_x").value_or(0),
                          object->getInteger("s_w").value_or(0)};
  return scales;
}

// Whether a dot_scales option is absent or empty on the module. False when
// its value is malformed: its own check reports that.
static bool lacksDotScales(Operation *module, StringRef name) {
  std::string error;
  Attribute value = module->getAttr((Twine(kNumericsPrefix) + name).str());
  if (!value)
    return true;
  FailureOr<size_t> count = parseDotScales(value, error);
  return succeeded(count) && *count == 0;
}

// The checks between module tags that the spec states: requires and used_with.
// Each is reported from the tag it names, so a conflict is reported once; an
// absent tag takes its effective default.
static LogicalResult verifyNumericsConflicts(ModuleOp module,
                                             const NumericsOption &option) {
  StringRef tag = option.name;
  auto conflict = [&](const Twine &what) {
    return module.emitOpError() << kNumericsPrefix << tag << " " << what;
  };
  StringRef value = numericsOption(module, tag);
  for (const NumericsLink &r : kNumericsRequires)
    if (r.name == tag && r.value == value && lacksDotScales(module, r.other))
      return conflict("= " + value + " needs a non-empty " + kNumericsPrefix +
                      r.other);
  for (const NumericsUsedWith &u : kNumericsUsedWith)
    if (u.name == tag && !lacksDotScales(module, tag) &&
        numericsOption(module, u.other) != u.value)
      return conflict("is used only with " + u.other + " = " + u.value);
  return success();
}

// A numerics option tag's own value.
static LogicalResult
verifyNumericsValue(const NumericsOption &option, Attribute value,
                    llvm::function_ref<LogicalResult(const Twine &)> fail) {
  if (option.kind == "bool")
    return isa<BoolAttr>(value) ? success() : fail("a bool");
  if (option.kind == "dot_scales") {
    std::string error;
    return succeeded(parseDotScales(value, error)) ? success() : fail(error);
  }
  SmallVector<StringRef> values;
  option.values.split(values, '|');
  auto text = dyn_cast<StringAttr>(value);
  if (text && llvm::is_contained(values, text.getValue()))
    return success();
  return fail("one of " + llvm::join(values, ", "));
}

// Checks one ttatlas.* tag's value. `op` is where errors are reported.
static LogicalResult verifyTag(Operation *op, NamedAttribute attr) {
  StringRef name = attr.getName().getValue();
  Attribute value = attr.getValue();
  auto fail = [&](const Twine &what) {
    return op->emitOpError() << name << " must be " << what;
  };

  if (name == kSlot) {
    auto isSlot = [](Attribute slot) { return isa<SlotAttr>(slot); };
    auto list = dyn_cast<ArrayAttr>(value);
    return isSlot(value) || (list && llvm::all_of(list, isSlot))
               ? success()
               : fail("a #ttatlas.slot or a list of them");
  }
  if (name == kBiasRoute) {
    auto k = dyn_cast<IntegerAttr>(value);
    return k && k.getType().isSignlessInteger(64) && k.getInt() >= 1
               ? success()
               : fail("a positive i64 contraction length");
  }
  if (name == kKChain)
    return isa<KChainAttr>(value) ? success() : fail("a #ttatlas.k_chain");
  if (name == kLayout)
    return isa<LayoutAttr>(value) ? success() : fail("a #ttatlas<layout ...>");
  if (name == kDramBase) {
    auto base = dyn_cast<IntegerAttr>(value);
    return base && base.getType().isSignlessInteger(64) && base.getInt() >= 0
               ? success()
               : fail("a non-negative i64 address");
  }
  if (name == kKeepKLoop)
    return isa<BoolAttr>(value) ? success() : fail("a bool");
  if (name == kPanelDramBase) {
    auto base = dyn_cast<IntegerAttr>(value);
    return base && base.getType().isSignlessInteger(64) &&
                   base.getInt() >= target::kDramWindowBegin &&
                   base.getInt() < target::kDramWindowEnd &&
                   base.getInt() % target::kDramAlignment == 0
               ? success()
               : fail("an i64 address in 0x80000000 to 0xffffffff, "
                      "1024-aligned");
  }
  if (name == kPrecisionPolicy) {
    auto policy = dyn_cast<StringAttr>(value);
    if (policy && llvm::is_contained(kPrecisionPolicies, policy.getValue()))
      return success();
    return fail("a known policy name (" +
                llvm::join(std::begin(kPrecisionPolicies),
                           std::end(kPrecisionPolicies), ", ") +
                ")");
  }
  if (const NumericsOption *option = findNumericsOption(name)) {
    if (failed(verifyNumericsValue(*option, value, fail)))
      return failure();
    if (auto module = dyn_cast<ModuleOp>(op))
      return verifyNumericsConflicts(module, *option);
    return success();
  }
  if (name == kNumericsRules) {
    auto list = dyn_cast<ArrayAttr>(value);
    auto isRecord = [](Attribute a) {
      auto d = dyn_cast<DictionaryAttr>(a);
      auto count = d ? dyn_cast_or_null<IntegerAttr>(d.get("count")) : nullptr;
      auto domain = d ? dyn_cast_or_null<BoolAttr>(d.get("domain")) : nullptr;
      return d && (d.size() == 4 || (d.size() == 5 && domain)) &&
             isa_and_nonnull<StringAttr>(d.get("id")) &&
             isa_and_nonnull<StringAttr>(d.get("site")) &&
             isa_and_nonnull<StringAttr>(d.get("loc")) && count &&
             count.getInt() >= 1 && (!domain || domain.getValue());
    };
    return list && llvm::all_of(list, isRecord)
               ? success()
               : fail("a list of {id, site, count, loc} records with an "
                      "optional "
                      "domain = true");
  }
  if (name == kNumericsExplicit) {
    auto isOption = [](const llvm::json::Value &v) {
      std::optional<StringRef> s = v.getAsString();
      return s && findNumericsOption((Twine(kNumericsPrefix) + *s).str());
    };
    auto text = dyn_cast<StringAttr>(value);
    if (text) {
      llvm::Expected<llvm::json::Value> parsed =
          llvm::json::parse(text.getValue());
      if (parsed) {
        const llvm::json::Array *list = parsed->getAsArray();
        if (list && llvm::all_of(*list, isOption))
          return success();
      } else {
        llvm::consumeError(parsed.takeError());
      }
    }
    return fail("a JSON list of option names in a string");
  }
  if (name == kKernel)
    return verifyKernelJson(op, value);
  return op->emitOpError() << "unknown tag " << name;
}

LogicalResult TTAtlasDialect::verifyOperationAttribute(Operation *op,
                                                       NamedAttribute attr) {
  if (failed(verifyTag(op, attr)))
    return failure();
  // Canonicalize folds and dedups constants by value and rebuilds them without
  // their attributes, so a tag on a constant would silently disappear.
  if (op->hasTrait<OpTrait::ConstantLike>() && attr.getName() != kSlot)
    return op->emitOpError()
           << attr.getName().getValue()
           << " is on a constant; canonicalize drops attributes of constants, "
              "so tag the op that uses it";
  return success();
}

LogicalResult TTAtlasDialect::verifyRegionArgAttribute(Operation *op, unsigned,
                                                       unsigned,
                                                       NamedAttribute attr) {
  return verifyTag(op, attr);
}

LogicalResult TTAtlasDialect::verifyRegionResultAttribute(Operation *op,
                                                          unsigned, unsigned,
                                                          NamedAttribute attr) {
  return verifyTag(op, attr);
}

} // namespace mlir::ttatlas
