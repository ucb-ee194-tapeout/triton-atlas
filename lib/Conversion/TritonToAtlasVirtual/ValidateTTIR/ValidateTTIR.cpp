// Pass 1, ttatlas-validate-ttir. It stops what no later pass lowers yet.
//
// The op inventory is a ConversionTarget (OpInventory.cpp), with conditions on
// some legal ops (Conditions.cpp). applyPartialConversion checks it: the first
// illegal op stops the pass with our reason and MLIR's "failed to legalize"
// error. Shape follows triton v3.9.0 third_party/amd/lib/TritonAMDGPUToLLVM.
#include "ValidateTTIR.h"

#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"
#include "triton-atlas/Dialect/TTAtlas/IR/Dialect.h"
#include "triton-atlas/Target/Numerics/Numerics.h"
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
    return name + ":" + typeKey(dot.getA().getType());
  if (auto load = dyn_cast<LoadOp>(op))
    return load.getMask() ? name + ":masked" : name;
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

// A constant holding a NaN or an infinity follows the NaN rule of the profile
// (hw/float.nan or triton-atlas/float.nan), which applies to every float site.
// Under the reference profile a NaN is refused (its entries state NaN-free
// domains), and so is an infinity with a user that is not a max or min: only
// those rules admit one.
LogicalResult
recordFloatNan(ModuleOp module, arith::ConstantOp constant, StringRef site,
               num::Rule rule,
               function_ref<void(const Twine &, StringRef)> emit) {
  StringRef id = num::ruleInfo(rule).id;
  if (id == TTATLAS_RULE(triton_atlas_float_nan)) {
    Attribute value = constant.getValue();
    if (anyFloat(value, [](const APFloat &x) { return x.isNaN(); })) {
      emit("a NaN constant; numerics_profile = reference refuses a NaN outside "
           "an entry's stated domain, and none of them admits a NaN input",
           id);
      return failure();
    }
    if (!onlyMaxMinUsers(constant.getResult())) {
      emit("an infinite constant with a user that is not a max or min; that "
           "user's reference rule excludes an infinity",
           id);
      return failure();
    }
  }
  if (std::string why = tta::ruleRefusal(module, rule); !why.empty()) {
    tta::emitUnsupported(constant, why, id);
    return failure();
  }
  tta::recordRule(module, rule, site, constant.getLoc());
  return success();
}

// The rules that refine a tt.dot, each recorded where it applies (the dot's own
// rule is pass 7's):
//   seed      every dot (isa): its K chain starts from +0;
//   unit, accumulate, encoding   every dot (reference): the export's chain;
//   fusion    a dot that pass 2 chains onto the previous one (nextInChain in
//             Normalize.cpp: the previous dot's only user, in the same block);
//   bias      any other dot whose accumulator is not zero, or a K loop that
//             does not start from zero: pass 2 moves it to an add after the
//             chain, so with fold_bias_into_dot=false that add's rule is
//             recorded too.
// Under the reference profile a bias and a merged sum are refused before this
// runs, unless the rule they need is implemented (checkReferenceDot). Every
// rule goes through the gate.
LogicalResult recordDotRules(ModuleOp module, DotOp dot, num::Site site,
                             const num::Options &options) {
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
  bool bias = !chained && !zero;
  const std::pair<num::Slot, bool> candidates[] = {
      {num::Slot::seed, true},       {num::Slot::unit, true},
      {num::Slot::accumulate, true}, {num::Slot::encoding, true},
      {num::Slot::bias, bias},       {num::Slot::fusion, chained}};
  auto record = [&](num::Rule rule, num::Site at) {
    if (std::string why = tta::ruleRefusal(module, rule); !why.empty()) {
      tta::emitUnsupported(dot, why, num::ruleInfo(rule).id);
      return failure();
    }
    tta::recordRule(module, rule, num::siteInfo(at).key, dot.getLoc());
    return success();
  };
  for (auto [slot, applies] : candidates) {
    num::Selection chosen = num::selectRule(site, slot, options);
    if (!applies || chosen.kind != num::Selection::Selected)
      continue;
    if (failed(record(*chosen.rule, site)))
      return failure();
    if (slot == num::Slot::bias &&
        options.fold_bias_into_dot == num::fold_bias_into_dot_v::v_false) {
      std::optional<num::Site> add = num::findSite("arith.addf:bf16");
      num::Selection addRule = num::selectRule(*add, num::Slot::value, options);
      if (addRule.kind != num::Selection::Selected ||
          failed(record(*addRule.rule, *add)))
        return failure();
    }
  }
  return success();
}

// Pass 1 picks the numerics rule of every accepted op with the generated
// selectRule() and records it on the module (ttatlas.numerics_rules). It
// decides here because pass 1 sees every TTIR op and the kernel options, and a
// refusal still points at the user's op. An op is refused in four cases: it
// has no rule; the profile forbids a setting in effect; its rule's status is
// refused; or a check in ProfileChecks.cpp finds it outside the rule's domain.
// Rules that depend on matmul_unit are recorded by pass 7, which emits the K
// chains on that unit.
LogicalResult recordRules(ModuleOp module) {
  num::Options options = tta::moduleOptions(module);
  StringRef profile = tta::numericsOption(module, "numerics_profile");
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
        failed(
            recordFloatNan(module, constant, siteKey(op), *nan.rule, emitRule)))
      return WalkResult::interrupt();
    // The combiner of a tt.reduce belongs to the tt.reduce site.
    if (isa_and_nonnull<ReduceOp>(op->getParentOp()))
      return WalkResult::advance();
    // Before the unit check below skips every tt.dot: the reference profile
    // takes only the accumulators its rules cover.
    if (auto dot = dyn_cast<DotOp>(op);
        dot && profile == "reference" &&
        failed(checkReferenceDot(dot, emitRule)))
      return WalkResult::interrupt();
    StringRef name = op->getName().getStringRef();
    std::string key = siteKey(op);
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
    if (num::variesWith(*site, num::Slot::value, "matmul_unit")) {
      // The dot's own rule depends on the unit and is recorded by pass 7; the
      // rules that refine it are recorded here.
      if (auto dot = dyn_cast<DotOp>(op);
          dot && failed(recordDotRules(module, dot, *site, options)))
        return WalkResult::interrupt();
      return WalkResult::advance();
    }
    // Under the reference profile an f32 add, sub, mul or div is the one
    // rounded-once op, or a chain that is refused: f32.chain, from the same
    // refusal path below.
    num::Slot slot = num::Slot::value;
    if (profile == "reference" && key.ends_with(":f32") &&
        isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp>(op))
      slot = isRoundedOnce(op) ? num::Slot::rounded_once : num::Slot::chain;
    num::Selection chosen = num::selectRule(*site, slot, options);
    StringRef siteName = num::siteInfo(*site).key;
    if (chosen.kind == num::Selection::Forbidden) {
      tta::emitUnsupported(op, "numerics_profile = " + profile + " forbids " +
                                   chosen.forbid.option + " = " +
                                   chosen.forbid.value + " at " + siteName);
      return WalkResult::interrupt();
    }
    if (chosen.kind == num::Selection::NoRule) {
      tta::emitUnsupported(op, "no numerics rule for " + siteName +
                                   " under numerics_profile = " + profile);
      return WalkResult::interrupt();
    }
    // A rule whose status is refused says the op has no meaning we can meet;
    // under the reference profile, so does a planned one (ruleRefusal).
    if (std::string why = tta::ruleRefusal(module, *chosen.rule);
        !why.empty()) {
      tta::emitUnsupported(op, why, num::ruleInfo(*chosen.rule).id);
      return WalkResult::interrupt();
    }
    // An f32 op retyped to BF16, or rounded once under the reference profile,
    // has the domain of the rule its BF16 site selects: the f32 rule says "as
    // each op's isa entry" or "as the BF16 op".
    StringRef domainRule = num::ruleInfo(*chosen.rule).id;
    bool roundedOnce =
        domainRule == TTATLAS_RULE(triton_atlas_f32_arith_rounded_once);
    std::optional<num::Site> bf16Site;
    std::optional<num::Rule> bf16Rule;
    if ((roundedOnce ||
         domainRule ==
             TTATLAS_RULE(triton_atlas_f32_result_f32_arithmetic_bf16)) &&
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
      if (std::string why = tta::ruleRefusal(module, *bf16Rule); !why.empty()) {
        tta::emitUnsupported(op, why, num::ruleInfo(*bf16Rule).id);
        return WalkResult::interrupt();
      }
    if (failed(checkRuleDomain(op, domainRule, emitRule)))
      return WalkResult::interrupt();
    tta::recordRule(module, *chosen.rule, siteName, op->getLoc());
    // The BF16 op that pass 2 rewrites a rounded-once op to, or an f32 op
    // retyped to BF16, is lowered by its own rule, so the manifest lists it
    // too.
    if (bf16Rule)
      tta::recordRule(module, *bf16Rule, num::siteInfo(*bf16Site).key,
                      op->getLoc());
    return WalkResult::advance();
  });
  return failure(walked.wasInterrupted());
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
    if (failed(recordRules(getOperation())))
      return signalPassFailure();
  }

  // Shared by the clones the pass manager makes for each thread; read only.
  std::shared_ptr<ConversionTarget> target;
  FrozenRewritePatternSet patterns;
};

} // namespace

} // namespace mlir::triton
