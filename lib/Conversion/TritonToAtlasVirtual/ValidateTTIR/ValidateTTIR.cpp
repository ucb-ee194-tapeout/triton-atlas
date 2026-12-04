// Pass 1, ttatlas-validate-ttir. It stops what no later pass lowers yet.
//
// The op inventory is a ConversionTarget (OpInventory.cpp), with conditions on
// some legal ops (Conditions.cpp). applyPartialConversion checks it: the first
// illegal op stops the pass with our reason and MLIR's "failed to legalize"
// error. Shape follows triton v3.9.0 third_party/amd/lib/TritonAMDGPUToLLVM.
#include "ValidateTTIR.h"

#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/BiasAdd.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/E4M3RoundTrip.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"
#include "triton-atlas/Target/Numerics/Numerics.h"
#include "llvm/ADT/StringSet.h"
// The dialects ValidateTTIR.td's dependentDialects names.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton {

#define GEN_PASS_DEF_VALIDATETTIR
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

namespace {

namespace tta = mlir::ttatlas;
using namespace validate;

// Any illegal op: reports why, then fails, so the conversion stops on it.
// Benefit 0, so a dropped op's EraseDropped runs instead.
struct RejectUnsupported : ConversionPattern {
  RejectUnsupported(MLIRContext *ctx, std::shared_ptr<const Reasons> reasons)
      : ConversionPattern(MatchAnyOpTypeTag(), /*benefit=*/0, ctx),
        reasons(std::move(reasons)) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value>,
                                ConversionPatternRewriter &) const override {
    // Prints "atlas: unsupported <op>: <reason>".
    auto emit = [&](const Twine &reason) { tta::emitUnsupported(op, reason); };
    if (auto it = reasons->find(op->getName()); it != reasons->end())
      emit(it->second);
    else if (succeeded(checkConditions(op, emit))) // else it reported why
      emit("not an op TTIR contains (not in pass 1's op inventory)");
    return failure();
  }

  std::shared_ptr<const Reasons> reasons;
};

namespace num = tta::numerics;

// An element type as site keys write it: bf16, f32, f8 for any FP8 format.
std::string typeKey(Type type) {
  Type element = getElementTypeOrSelf(type);
  if (isa<FloatType>(element) && cast<FloatType>(element).getWidth() == 8)
    return "f8";
  std::string text;
  llvm::raw_string_ostream(text) << element;
  return text;
}

// The site key of an accepted op, as Numerics.td writes it (its header
// lists the qualifiers). An op whose key is no site is neutral or `other`.
std::string siteKey(Operation *op) {
  std::string name = op->getName().getStringRef().str();
  if (isa<arith::ExtFOp, arith::TruncFOp, FpToFpOp>(op))
    return name + ":" + typeKey(op->getOperand(0).getType()) + "->" +
           typeKey(op->getResult(0).getType());
  if (auto reduce = dyn_cast<ReduceOp>(op)) {
    // The combiner: the one op of the region besides tt.reduce.return.
    Block &body = reduce.getCombineOp().front();
    if (body.getOperations().size() == 2)
      return name + ":" + body.front().getName().stripDialect().str() + ":" +
             typeKey(op->getResult(0).getType());
    return name + ":other";
  }
  if (auto dot = dyn_cast<DotOp>(op))
    // An E4M3 operand cast to BF16 on its way here is an FP8 dot (pass 2
    // removes the casts; E4M3RoundTrip.h).
    return name + ":" +
           (e4m3OperandSource(dot.getA(), false)
                ? "f8"
                : typeKey(dot.getA().getType()));
  if (auto dot = dyn_cast<DotScaledOp>(op))
    return name + (dot.getAElemType() == ScaleDotElemType::E4M3 &&
                           dot.getBElemType() == ScaleDotElemType::E4M3
                       ? ":e4m3:e4m3"
                       : ":other");
  if (auto load = dyn_cast<LoadOp>(op))
    return load.getMask()                        ? name + ":masked"
           : pointee(load.getPtr()).isInteger(8) ? name + ":u8"
                                                 : name;
  if (auto store = dyn_cast<StoreOp>(op))
    return typeKey(store.getValue().getType()) == "f32" ? name + ":f32" : name;
  if (auto ext = dyn_cast<ExternElementwiseOp>(op))
    return name + ":" + ext.getSymbol().str() + ":" +
           typeKey(op->getResult(0).getType());
  if (isa<scf::ForOp>(op))
    return name;
  if (op->getNumResults() == 1)
    return name + ":" + typeKey(op->getResult(0).getType());
  return name;
}

// Whether BF16 holds the number exactly.
bool exactInBf16(const APFloat &number) {
  APFloat copy = number;
  bool lost;
  copy.convert(APFloat::BFloat(), APFloat::rmNearestTiesToEven, &lost);
  return !lost;
}

// A constant holding a NaN or an infinity follows the NaN rule, hw/float.nan,
// which applies to every float site. The check is the domain of
// triton-atlas/float.nan: a NaN, or an infinity with a user that is not a max
// or min, is outside it.
LogicalResult recordFloatNan(ModuleOp module, arith::ConstantOp constant,
                             StringRef site, num::Rule rule) {
  bool outside = anyFloat(constant.getValue(),
                          [](const APFloat &x) { return x.isNaN(); }) ||
                 !onlyMaxMinUsers(constant.getResult());
  if (std::string why = tta::ruleRefusal(rule); !why.empty()) {
    tta::emitUnsupported(constant, why, num::ruleInfo(rule).id);
    return failure();
  }
  tta::recordRule(module, rule, site, constant.getLoc(), outside);
  return success();
}

// The rules that refine a tt.dot, each recorded where it applies (the dot's own
// rule is pass 7's):
//   seed      every dot: its K chain starts from +0 or from its accumulator
//             (Triton's combine fold puts an f32 bias there);
//   fusion    a dot that pass 2 chains onto the previous one (nextInChain in
//             Normalize.cpp: the previous dot's only user, in the same block);
//   bias      a chain that starts from zero and ends in a bias add that can
//             fold (BiasAdd.h). fold_bias_into_dot keeps the add, which
//             records its own rule, or folds it: then the add goes into
//             `folded` and records none, since pass 2 removes it. With
//             bias_on_mxu the add that findMxuBias finds is lowered on MXU1
//             and goes into `folded` too: the bias rule replaces its add
//             rule.
// Every rule goes through the gate.
LogicalResult recordDotRules(ModuleOp module, DotOp dot, num::Site site,
                             const num::Options &options,
                             DominanceInfo &dominance,
                             llvm::SmallPtrSetImpl<Operation *> &folded) {
  Value acc = dot.getC();
  bool zero;
  if (auto iterArg = asIterArg(acc)) {
    acc = iterArg->first.getTiedLoopInit(iterArg->second)->get();
    zero = startsFromZero(acc, iterArg->first);
  } else {
    zero = matchPattern(acc, m_AnyZeroFloat());
  }
  Operation *previous = acc.getDefiningOp<DotOp>();
  bool chained = producedByDot(acc) && acc.hasOneUse() &&
                 (!previous || previous->getBlock() == dot->getBlock());
  // The chain's result: its last dot's (each next dot the only user, in the
  // same block, as nextInChain in Normalize.cpp), or the K loop's that yields
  // it.
  Value result = dot.getResult();
  while (result.hasOneUse()) {
    auto next = dyn_cast<DotOp>(*result.getUsers().begin());
    if (!next || next.getC() != result || next->getBlock() != dot->getBlock())
      break;
    result = next.getResult();
  }
  if (result.hasOneUse())
    if (auto yield = dyn_cast<scf::YieldOp>(*result.getUsers().begin()))
      if (auto loop = dyn_cast<scf::ForOp>(yield->getParentOp()))
        result = loop.getResult(result.getUses().begin()->getOperandNumber());
  std::optional<BiasAdd> biasAdd;
  if (!chained && zero)
    biasAdd = findBiasAdd(result, dot, dominance);
  bool bias = biasAdd.has_value();
  if (bias && options.fold_bias_into_dot == num::fold_bias_into_dot_v::v_true)
    folded.insert(biasAdd->add);
  // moduleOptions has bias_on_mxu off unless the unit is mxu1 and the adds are
  // exact. A bias add the route does not take keeps the add's rule.
  std::optional<MxuBias> route;
  if (!chained && zero &&
      options.fold_bias_into_dot == num::fold_bias_into_dot_v::v_false &&
      options.bias_on_mxu == num::bias_on_mxu_v::v_true)
    route = findMxuBias(result);
  if (route) {
    folded.insert(route->add);
    bias = true;
  }
  num::Options biasOptions = options;
  if (!route)
    biasOptions.bias_on_mxu = num::bias_on_mxu_v::v_false;
  const std::pair<num::Slot, bool> candidates[] = {
      {num::Slot::seed, true},
      {num::Slot::bias, bias},
      {num::Slot::fusion, chained}};
  auto record = [&](num::Rule rule, num::Site at) {
    if (std::string why = tta::ruleRefusal(rule); !why.empty()) {
      tta::emitUnsupported(dot, why, num::ruleInfo(rule).id);
      return failure();
    }
    tta::recordRule(module, rule, num::siteInfo(at).key, dot.getLoc());
    return success();
  };
  for (auto [slot, applies] : candidates) {
    num::Selection chosen = num::selectRule(
        site, slot, slot == num::Slot::bias ? biasOptions : options);
    if (!applies || chosen.kind != num::Selection::Selected)
      continue;
    if (failed(record(*chosen.rule, site)))
      return failure();
  }
  return success();
}

// Pass 1 picks the numerics rule of every accepted op with the generated
// selectRule() and records it on the module (ttatlas.numerics_rules). It
// decides here because pass 1 sees every TTIR op and the kernel options, and a
// refusal still points at the user's op. An op is refused when it has no rule,
// when its rule is refused or not lowered yet (ruleRefusal), or when it is an
// f32 constant that BF16 can't hold under f32_arithmetic = refuse. A constant
// outside a rule's domain (RuleChecks.cpp) is not refused: its record says so.
// Rules that depend on matmul_unit are recorded by pass 7, which emits the K
// chains on that unit.
LogicalResult recordRules(ModuleOp module) {
  num::Options options = tta::moduleOptions(module);
  DominanceInfo dominance(module);
  // Bias adds that pass 2 folds into a K chain (recordDotRules); the walk
  // reaches a chain's first dot before its bias add.
  llvm::SmallPtrSet<Operation *, 4> folded;
  // The NaN rule covers every site, so any site finds it.
  num::Selection nan = num::selectRule(*num::findSite("arith.constant:f32"),
                                       num::Slot::nan, options);
  WalkResult walked = module.walk([&](Operation *op) {
    auto emitRule = [&](const Twine &reason, StringRef rule) {
      // The id goes in the text too, so a message names its rule.
      tta::emitUnsupported(op, "numerics rule " + rule + ": " + reason, rule);
    };
    // A constant in a tt.reduce combiner counts too, so this comes before the
    // skip of the combiner below.
    if (auto constant = dyn_cast<arith::ConstantOp>(op);
        constant && nan.kind == num::Selection::Selected &&
        anyFloat(
            constant.getValue(),
            [](const APFloat &x) { return x.isNaN() || x.isInfinity(); }) &&
        failed(recordFloatNan(module, constant, siteKey(op), *nan.rule)))
      return WalkResult::interrupt();
    // The combiner of a tt.reduce belongs to the tt.reduce site.
    if (isa_and_nonnull<ReduceOp>(op->getParentOp()) || folded.contains(op))
      return WalkResult::advance();
    StringRef name = op->getName().getStringRef();
    // Records the rules of one site key; a libdevice extern has two: its own,
    // then those of the math op it stands for (below).
    auto recordSite = [&](const std::string &key,
                          num::Slot slot) -> WalkResult {
      std::optional<num::Site> site = num::findSite(key);
      if (!site && llvm::is_contained(num::kNeutralOps, name))
        return WalkResult::advance();
      if (!site)
        site = num::findSite((name + ":other").str());
      if (!site) {
        tta::emitUnsupported(op, "no numerics site for " + key +
                                     " (Numerics.td lists neither it "
                                     "nor the op as neutral)");
        return WalkResult::interrupt();
      }
      // A tt.dot_scaled's rule depends on the unit too, but it is recorded
      // here like any other: its mxu0 rule is a refusal, and its mxu1 rule
      // covers the matmul that pass 2 builds from it, whose own tt.dot rule
      // pass 7 records.
      if (num::variesWith(*site, num::Slot::value, "matmul_unit") &&
          !isa<DotScaledOp>(op)) {
        // The dot's own rule depends on the unit and is recorded by pass 7; the
        // rules that refine it are recorded here.
        if (auto dot = dyn_cast<DotOp>(op);
            dot && failed(recordDotRules(module, dot, *site, options, dominance,
                                         folded)))
          return WalkResult::interrupt();
        return WalkResult::advance();
      }
      num::Selection chosen = num::selectRule(*site, slot, options);
      StringRef siteName = num::siteInfo(*site).key;
      if (chosen.kind == num::Selection::NoRule) {
        tta::emitUnsupported(op, "no numerics rule for " + siteName);
        return WalkResult::interrupt();
      }
      // A refused rule says the op has no lowering; a planned one, none yet.
      if (std::string why = tta::ruleRefusal(*chosen.rule); !why.empty()) {
        // An extern or other op that fell to its `other` site: name what it
        // was.
        if (siteName != key)
          why += " (" + key + ")";
        tta::emitUnsupported(op, why, num::ruleInfo(*chosen.rule).id);
        return WalkResult::interrupt();
      }
      // An f32 op retyped to BF16 has the domain of the rule its BF16 site
      // selects: the f32 rule says "as each op's BF16 rule".
      StringRef domainRule = num::ruleInfo(*chosen.rule).id;
      std::optional<num::Site> bf16Site;
      std::optional<num::Rule> bf16Rule;
      if (domainRule ==
              TTATLAS_RULE(triton_atlas_f32_result_f32_arithmetic_bf16) &&
          siteName.ends_with(":f32")) {
        std::string bf16Key = siteName.drop_back(3).str() + "bf16";
        if ((bf16Site = num::findSite(bf16Key))) {
          num::Selection same =
              num::selectRule(*bf16Site, num::Slot::value, options);
          if (same.kind == num::Selection::Selected) {
            bf16Rule = *same.rule;
            domainRule = num::ruleInfo(*same.rule).id;
          }
        }
      }
      if (bf16Rule)
        if (std::string why = tta::ruleRefusal(*bf16Rule); !why.empty()) {
          tta::emitUnsupported(op, why, num::ruleInfo(*bf16Rule).id);
          return WalkResult::interrupt();
        }
      // An f32 constant that BF16 can't hold is refused under
      // f32_arithmetic = refuse: rounding it would be f32 work done in BF16.
      if (domainRule ==
              TTATLAS_RULE(
                  triton_atlas_arith_constant_f32_result_f32_arithmetic_refuse) &&
          anyFloat(cast<arith::ConstantOp>(op).getValue(),
                   [](const APFloat &x) { return !exactInBf16(x); })) {
        emitRule("an f32 constant that BF16 can't hold exactly; Atlas has no "
                 "f32 datapath, so rounding it would change the value",
                 TTATLAS_RULE(triton_atlas_f32_support_f32_arithmetic_refuse));
        return WalkResult::interrupt();
      }
      FailureOr<bool> outside = outsideRuleDomain(op, domainRule, emitRule);
      if (failed(outside))
        return WalkResult::interrupt();
      // The domain checked is the BF16 rule's when there is one.
      tta::recordRule(module, *chosen.rule, siteName, op->getLoc(),
                      !bf16Rule && *outside);
      // An f32 op retyped to BF16 is lowered by the BF16 rule, so the manifest
      // lists it too.
      if (bf16Rule)
        tta::recordRule(module, *bf16Rule, num::siteInfo(*bf16Site).key,
                        op->getLoc(), *outside);
      // A quantized dot is also lowered by the PACK of its operands.
      if (domainRule ==
          TTATLAS_RULE(
              triton_atlas_tt_dot_bf16_result_dot_bf16_operands_quantize_fp8)) {
        num::Site pack = *num::findSite("vpack.bf16.fp8");
        num::Selection packed =
            num::selectRule(pack, num::Slot::value, options);
        if (packed.kind != num::Selection::Selected) {
          tta::emitUnsupported(op, "no numerics rule for vpack.bf16.fp8");
          return WalkResult::interrupt();
        }
        if (std::string why = tta::ruleRefusal(*packed.rule); !why.empty()) {
          tta::emitUnsupported(op, why, num::ruleInfo(*packed.rule).id);
          return WalkResult::interrupt();
        }
        tta::recordRule(module, *packed.rule, num::siteInfo(pack).key,
                        op->getLoc());
      }
      return WalkResult::advance();
    };
    auto ext = dyn_cast<ExternElementwiseOp>(op);
    bool known = ext && !externMathOp(ext).empty();
    // A known libdevice extern records its own rule (the `result` slot); the
    // f32 policy and the BF16 rule come from the math.exp or math.rsqrt that
    // pass 2 rewrites it to, so f32_arithmetic = refuse refuses it and the
    // manifest lists every rule it is lowered by. Any other extern takes the
    // `other` site's refusal.
    WalkResult own =
        recordSite(siteKey(op), known ? num::Slot::result : num::Slot::value);
    if (known && !own.wasInterrupted())
      return recordSite((externMathOp(ext) + ":f32").str(), num::Slot::value);
    return own;
  });
  return failure(walked.wasInterrupted());
}

// Every dot_fp8_scales entry must name a BF16 tt.dot of the module (a dot
// without an entry is refused by checkDot). A dot whose BF16 operands are E4M3
// values cast up (E4M3RoundTrip.h) is an FP8 dot and takes no entry. The error
// goes on the module, since no op carries the entry's loc.
LogicalResult checkDotScaleEntries(ModuleOp module) {
  llvm::StringSet<> dots;
  module.walk([&](DotOp dot) {
    if (getElementTypeOrSelf(dot.getA().getType()).isBF16() &&
        !e4m3OperandSource(dot.getA(), false))
      dots.insert(tta::locationKey(dot.getLoc()));
  });
  for (const auto &entry : tta::dotFp8Scales(module))
    if (!dots.contains(entry.getKey())) {
      tta::emitUnsupported(module, "dot_fp8_scales names loc " +
                                       entry.getKey().str() +
                                       ", which is no BF16 tt.dot");
      return failure();
    }
  return success();
}

struct ValidateTTIR : impl::ValidateTTIRBase<ValidateTTIR> {
  // Builds the target and the patterns once per pass instance.
  LogicalResult initialize(MLIRContext *ctx) override {
    target = std::make_shared<ConversionTarget>(*ctx);
    auto reasons = std::make_shared<Reasons>();
    buildOpInventory(*target, *reasons);

    RewritePatternSet set(ctx);
    set.add<RejectUnsupported>(ctx, std::move(reasons));
    populateDropPatterns(set);
    patterns = std::move(set);
    return success();
  }

  void runOnOperation() override {
    ConversionConfig config;
    // Validation only: never fold an illegal op into something legal.
    config.foldingMode = DialectConversionFoldingMode::Never;
    if (failed(
            applyPartialConversion(getOperation(), *target, patterns, config)))
      return signalPassFailure();
    if (failed(checkDotScaleEntries(getOperation())) ||
        failed(recordRules(getOperation())))
      return signalPassFailure();
  }

  // Shared by the clones the pass manager makes for each thread; read only.
  std::shared_ptr<ConversionTarget> target;
  FrozenRewritePatternSet patterns;
};

} // namespace

} // namespace mlir::triton
