// Pass 7's emission walk (linalg specialization first, then one
// ordered walk with a map from each value to its tiles). Nothing here rewrites:
// the Atlas function is built beside the tt.func, op by op in program order,
// with the state token threaded through each stateful op as it is emitted, so
// program order is a legal schedule (atlas-mlir reorders independent work
// later).
//
// A value's tiles are cells. A pack gives one pending input cell per slot; the
// virtual_input is emitted when a consumer first needs the tile and reused
// after. Slices and reshapes only move cells around. A K chain's matmuls are
// emitted together at its last matmul, so the MXU ops stay contiguous. With
// keep_k_loop, K chains of input tiles become run-time loops instead (KLoops.h
// plans them; emitLoop builds them). With a panel base the walk runs twice: the
// first walk shows which input slots only the loops read, planPanel moves those
// to a DRAM panel, and the second walk emits the loops against it.
#include "Emitter.h"
#include "KLoops.h"

#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "triton-atlas/Target/AtlasTarget.h"
#include "triton-atlas/Target/Numerics/Numerics.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton {
namespace {

using ttatlas::SlotAttr;
using ttatlas::VectorLayout;

constexpr unsigned kNone = ~0u;
// atlas-hw: the BF16 bits of -200 (the exp clamp's floor), of 1.0 (the
// numerator of linalg.reciprocal's 1 / x), and the identities of a row sum (+0
// or -0), max (-inf) and min (+inf).
constexpr uint16_t kMinusTwoHundred = 0xC348, kOne = 0x3F80, kZero = 0x0000,
                   kNegZero = 0x8000, kNegInf = 0xFF80, kPosInf = 0x7F80;
// The exact add's constants (qualified_rne_add.py:177-181 at atlas-mlir
// integration/refactor@65c8d22c): -1, 1/2, 2, 1/128, 128, 2^-40 and 2^50.
constexpr uint16_t kMinusOne = 0xBF80, kHalf = 0x3F00, kTwo = 0x4000,
                   kOneOver128 = 0x3C00, kOneTwentyEight = 0x4300,
                   kTwoToMinus40 = 0x2B80, kSignScale = 0x5880;
// The largest finite BF16, which bounds a finite magnitude.
constexpr uint16_t kMaxFinite = 0x7F7F;
// A lower bound of the words a virtual op lowers to, measured on atlas-mlir's
// lowering of small kernels: a BF16 input 16, an FP8 input 11 (half the bytes),
// an output 15, every other op at least one. Checked on four of the lit tests'
// kernels: the sum of these never exceeds the words atlas-mlir emits.
constexpr unsigned kBF16InputWords = 16, kFP8InputWords = 11, kOutputWords = 15;

// One tile (or one 32-vector). Pending: a slot not yet read. Splat: every
// element is `bits`. Ready: an Atlas value. ChainMid: a K chain's matmul that
// is not the last one yet. Looped: the matmul of a keep_k_loop chain, until its
// loop is emitted (the last step's cell then becomes Ready).
struct Cell {
  enum Kind { Pending, Splat, Ready, ChainMid, Looped } kind = Ready;
  SlotAttr slot;
  uint16_t bits = 0;
  Value value;
  Operation *matmul = nullptr;
  bool fp8 = false;
  // The layout of a 32-vector (none for a full tile); a splat fits either.
  VectorLayout layout = VectorLayout::none;
  bool anyLayout = false;
  // The row reduction that made a Ready cell (row_sum, ...), for the
  // reduction-init rule.
  StringRef reduction;
};

// The cells of one value, row-major over its grid of tiles (empty grid: one
// tile). tileRank is 2 for 32x32 tiles and 1 for 32-vectors.
struct Tiles {
  SmallVector<int64_t> grid;
  SmallVector<unsigned> cells;
  int64_t tileRank = 2;
};

// The tiles of a grid.
int64_t tileCount(ArrayRef<int64_t> grid) {
  int64_t count = 1;
  for (int64_t extent : grid)
    count *= extent;
  return count;
}

SmallVector<SlotAttr> slotsOf(Operation *op) {
  SmallVector<SlotAttr> slots;
  Attribute attr = op->getAttr(ttatlas::kSlot);
  if (auto slot = dyn_cast_if_present<SlotAttr>(attr))
    slots.push_back(slot);
  else if (auto array = dyn_cast_if_present<ArrayAttr>(attr))
    for (Attribute item : array)
      slots.push_back(mlir::cast<SlotAttr>(item));
  return slots;
}

uint16_t bf16Bits(const APFloat &value) {
  APFloat converted = value;
  bool lost;
  converted.convert(APFloat::BFloat(), APFloat::rmNearestTiesToEven, &lost);
  return converted.bitcastToAPInt().getZExtValue();
}

// Address math and masks: integer, index, pointer and boolean values.
bool isAddressValue(Operation *op) {
  return op->getNumResults() > 0 &&
         llvm::all_of(op->getResultTypes(), [](Type type) {
           return isa<IntegerType, IndexType, PointerType>(
               getElementTypeOrSelf(type));
         });
}

bool isMap(AffineMap map, ArrayRef<unsigned> dims) {
  if (map.getNumResults() != dims.size())
    return false;
  for (auto [result, dim] : llvm::zip(map.getResults(), dims)) {
    auto expr = dyn_cast<AffineDimExpr>(result);
    if (!expr || expr.getPosition() != dim)
      return false;
  }
  return true;
}

struct Emitter {
  FuncOp source;
  SlotTables &tables;
  OpBuilder builder;
  MLIRContext *context;
  Value state;
  unsigned words = 0;
  SmallVector<Cell> cells;
  DenseMap<Value, Tiles> tiles;
  // Host tensors: a tt.load's result and its casts; an unpack's result and its
  // casts. The packer converts them.
  DenseSet<Value> hostIn, hostOut;
  // A compute-free kernel's tile loads (slots on the tt.load) and their casts.
  DenseSet<Value> directTile;
  DenseMap<int32_t, Value> inputValues;
  DenseMap<uint16_t, Value> splatValues;
  // The bias on MXU1: the scale slot index each tagged multiply read, by the
  // cell of the multiply's result (slices share cells).
  DenseMap<unsigned, int32_t> routeScale;
  Type stateType, bf16Type, fp8Type;

  // keep_k_loop: the loops planned for the body, and the cell of each looped
  // matmul's result.
  bool keepKLoop;
  KLoopPlan plan;
  DenseMap<Operation *, unsigned> loopedCell;
  // The numerics rules the walk followed, recorded by commitRules.
  struct RuleUse {
    ttatlas::numerics::Rule rule;
    std::string site;
    Location loc;
  };
  SmallVector<RuleUse> rules;
  // The panel the second walk emits against; null in the first walk.
  const PanelPlan *panel;
  // The slot streams the loops load by address, in first-use order (the first
  // walk's record for planPanel): the slot indices of the first period of K
  // steps, the step per period and the count of K steps. Step k reads slot
  // base[k % period] + (k / period) * stride.
  struct LoopStream {
    SmallVector<int64_t> base;
    int64_t stride, steps;
    int64_t slot(int64_t k) const {
      int64_t period = base.size();
      return base[k % period] + (k / period) * stride;
    }
  };
  SmallVector<LoopStream> loopStreams;
  // The first loop whose body takes more address registers than atlas-mlir has
  // (its op and the count), found while emitting.
  std::optional<std::pair<Operation *, int64_t>> overBudget;

  Emitter(FuncOp source, SlotTables &tables, bool keepKLoop,
          const PanelPlan *panel)
      : source(source), tables(tables), builder(source),
        context(source.getContext()), keepKLoop(keepKLoop), panel(panel) {
    stateType = atlas::VirtualStateType::get(context);
    bf16Type = atlas::VirtualBF16Type::get(context);
    fp8Type = atlas::VirtualFP8Type::get(context);
  }

  LogicalResult reject(Operation *op, const Twine &reason,
                       StringRef rule = {}) {
    ttatlas::emitUnsupported(op, reason, rule);
    return failure();
  }

  template <typename Op>
  Op make(Location loc, TypeRange results, ValueRange operands,
          ArrayRef<NamedAttribute> attributes = {}) {
    ++words;
    return Op::create(builder, loc, results, operands, attributes);
  }
  NamedAttribute named(StringRef name, Attribute value) {
    return builder.getNamedAttr(name, value);
  }
  NamedAttribute named(StringRef name, int64_t value) {
    return named(name, builder.getI32IntegerAttr(value));
  }

  // -----------------------------------------------------------------------------------------------
  // cells
  unsigned addCell(Cell cell) {
    cells.push_back(cell);
    return cells.size() - 1;
  }
  Cell ready(Value value, bool fp8 = false) {
    Cell cell;
    cell.value = value;
    cell.fp8 = fp8;
    return cell;
  }
  Cell splat(uint16_t bits) {
    Cell cell;
    cell.kind = Cell::Splat;
    cell.bits = bits;
    cell.anyLayout = true;
    return cell;
  }
  Cell pending(SlotAttr slot) {
    Cell cell;
    cell.kind = Cell::Pending;
    cell.slot = slot;
    cell.fp8 = isa<Float8E4M3FNType>(slot.getTileDtype());
    cell.layout = slot.getVectorLayout();
    return cell;
  }
  Tiles single(unsigned cell, int64_t tileRank) {
    return {{}, {cell}, tileRank};
  }
  void setSingle(Value value, Cell cell) {
    int64_t rank = mlir::cast<RankedTensorType>(value.getType()).getRank();
    tiles[value] = single(addCell(cell), rank);
  }

  // The one cell of a single-tile value; a scalar constant stands for a splat
  // tile (in a generic's body, a fill).
  FailureOr<unsigned> tile(Operation *user, Value value) {
    auto found = tiles.find(value);
    if (found != tiles.end() && found->second.cells.size() == 1 &&
        found->second.cells.front() != kNone)
      return found->second.cells.front();
    if (auto constant = value.getDefiningOp<arith::ConstantOp>())
      if (auto scalar = dyn_cast<FloatAttr>(constant.getValue()))
        return addCell(splat(bf16Bits(scalar.getValue())));
    return reject(user, "an operand is not one defined tile (pass 4 leaves one "
                        "tile per compute value)");
  }

  // Records the slot of a pending cell as an input; two different slots may not
  // share an index.
  LogicalResult registerInput(Operation *user, const Cell &cell) {
    int32_t index = cell.slot.getIndex();
    auto [entry, inserted] = tables.inputs.emplace(index, cell.slot);
    if (!inserted && entry->second != cell.slot)
      return reject(user,
                    "two different slots share input index " + Twine(index));
    return success();
  }

  // Where a slot sits in a loop stream's index sequence: its dense window index
  // once a panel has taken some slots out of the window, else its pass-6 index.
  // A panel slot keeps its pass-6 index, which only the stream's `first` uses
  // (to look up its panel offset).
  int64_t windowPosition(int32_t index) {
    if (panel)
      if (auto it = panel->window.find(index); it != panel->window.end())
        return it->second;
    return index;
  }

  // The Atlas value of a cell, emitting its input or splat the first time.
  FailureOr<Value> materialize(Operation *user, unsigned id) {
    Cell cell = cells[id];
    switch (cell.kind) {
    case Cell::Ready:
      return cell.value;
    case Cell::ChainMid:
      return reject(
          user,
          "a K-chain value is used before the chain ends (mid-chain consumer)");
    case Cell::Looped:
      return reject(user, "keep_k_loop: this K-chain value is used before its "
                          "loop is emitted (a partial sum used mid-chain)");
    case Cell::Splat: {
      Value &known = splatValues[cell.bits];
      if (!known)
        known = make<atlas::VirtualVPUSplatOp>(user->getLoc(), {bf16Type}, {},
                                               {named("bits", cell.bits)})
                    .getResult();
      return known;
    }
    case Cell::Pending: {
      int32_t index = cell.slot.getIndex();
      if (failed(registerInput(user, cell)))
        return failure();
      Value &known = inputValues[index];
      if (!known) {
        int64_t windowIndex = windowPosition(index);
        Operation *input = cell.fp8
                               ? make<atlas::VirtualInputFP8Op>(
                                     user->getLoc(), {stateType, fp8Type},
                                     {state}, {named("index", windowIndex)})
                                     .getOperation()
                               : make<atlas::VirtualInputBF16Op>(
                                     user->getLoc(), {stateType, bf16Type},
                                     {state}, {named("index", windowIndex)})
                                     .getOperation();
        words += (cell.fp8 ? kFP8InputWords : kBF16InputWords) - 1;
        state = input->getResult(0);
        known = input->getResult(1);
      }
      return known;
    }
    }
    llvm_unreachable("every cell kind is handled");
  }

  // -----------------------------------------------------------------------------------------------
  // VPU The layout of an op over two cells: a vector's own, or none for tiles;
  // a splat takes the other's.
  LogicalResult unify(Operation *op, const Cell &a, const Cell &b, Cell &out) {
    out.anyLayout = a.anyLayout && b.anyLayout;
    if (a.anyLayout)
      out.layout = b.layout;
    else if (b.anyLayout || a.layout == b.layout)
      out.layout = a.layout;
    else
      return reject(op, "vector layouts conflict: one operand has a value per "
                        "row, the other per column");
    return success();
  }

  FailureOr<Value> bf16Value(Operation *op, unsigned id) {
    if (cells[id].fp8)
      return reject(op, "the VPU works on BF16 tiles; an FP8 tile can only "
                        "feed a matmul or a transpose");
    return materialize(op, id);
  }

  FailureOr<unsigned> binary(Operation *op, StringRef kind, unsigned a,
                             unsigned b) {
    FailureOr<Value> lhs = bf16Value(op, a), rhs = bf16Value(op, b);
    if (failed(lhs) || failed(rhs))
      return failure();
    Cell result;
    if (failed(unify(op, cells[a], cells[b], result)))
      return failure();
    result.value = make<atlas::VirtualVPUBinaryOp>(
                       op->getLoc(), {bf16Type}, {*lhs, *rhs},
                       {named("kind", builder.getStringAttr(kind))})
                       .getResult();
    return addCell(result);
  }

  FailureOr<unsigned> unary(Operation *op, StringRef kind, unsigned a) {
    FailureOr<Value> input = bf16Value(op, a);
    if (failed(input))
      return failure();
    Cell result;
    result.layout = cells[a].layout;
    result.anyLayout = cells[a].anyLayout;
    result.value = make<atlas::VirtualVPUUnaryOp>(
                       op->getLoc(), {bf16Type}, {*input},
                       {named("kind", builder.getStringAttr(kind))})
                       .getResult();
    return addCell(result);
  }

  // x / y is x * recip(y), as in atlas-mlir's divide (pointwise_math.py:
  // 139-154 at integration/refactor@65c8d22c). The multiply is always emitted,
  // also for a numerator of 1, because atlas-mlir always multiplies and this
  // pass follows its sequence per op. The multiply has no flush (atlas-hw:
  // penguin-perfmodel@bb2d5cd rtl-math/src/lib.rs:41-43).
  FailureOr<unsigned> divide(Operation *op, unsigned a, unsigned b) {
    // Read the numerator first, so inputs are read in the order the source
    // names them.
    if (failed(bf16Value(op, a)))
      return failure();
    FailureOr<unsigned> reciprocal = unary(op, "recip", b);
    if (failed(reciprocal))
      return failure();
    return binary(op, "mul", a, *reciprocal);
  }

  // a + b rounded once to nearest even, from VPU ops only (add_rounding=rne,
  // rule torch/arith.addf:bf16.result@add_rounding=rne). The VPU add
  // truncates its FP32 sum (atlas-hw: penguin-perfmodel@bb2d5cd
  // rtl-math/src/lib.rs:31-38); this sequence recovers the bits the
  // truncation dropped and adds one ulp when they pass half an ulp, ties to
  // even. 59 VPU ops. Exact when each input is +-0 or has magnitude in
  // [2^-32, 2^32]; the rule flags that domain (assumes_domain). An infinite
  // or NaN input gives the IEEE result, as torch does (see the end).
  //
  // Ported op for op, in the same order, from ucb-bar/atlas-mlir
  // python/atlas_mlir_native/qualified_rne_add.py:171-216 at
  // integration/refactor@65c8d22c, whose header comment proves it; the
  // comments name its nodes. atlas-mlir admits finite inputs only; the four
  // ops before the last multiply are ours.
  FailureOr<unsigned> exactAdd(Operation *op, unsigned a, unsigned b) {
    // The operands decide the layout and are the only ops that can fail;
    // every other operand below is one of their results or a splat.
    Cell layout;
    if (failed(bf16Value(op, a)) || failed(bf16Value(op, b)) ||
        failed(unify(op, cells[a], cells[b], layout)))
      return failure();
    auto vpu = [&](StringRef kind, unsigned x, unsigned y) {
      return *binary(op, kind, x, y);
    };
    auto constant = [&](uint16_t bits) { return addCell(splat(bits)); };
    // 2^50: every nonzero argument of sign() reaches magnitude 4 or more,
    // where tanh is exactly +-1; tanh keeps a signed zero.
    auto sign = [&](unsigned x) {
      return *unary(op, "tanh", vpu("mul", x, constant(kSignScale)));
    };
    auto absolute = [&](unsigned x) {
      return vpu("max", x, vpu("mul", x, constant(kMinusOne)));
    };
    unsigned left = vpu("mul", a, constant(kOne));
    unsigned right = vpu("mul", b, constant(kOne));
    unsigned sum = vpu("add", left, right); // truncated_sum
    unsigned sumSign = sign(sum);
    unsigned absLeft = absolute(left), absRight = absolute(right);
    unsigned larger = vpu("max", absLeft, absRight);
    unsigned negLeft = vpu("mul", absLeft, constant(kMinusOne));
    unsigned negRight = vpu("mul", absRight, constant(kMinusOne));
    unsigned smaller =
        vpu("mul", vpu("max", negLeft, negRight), constant(kMinusOne));
    unsigned largerOperand = vpu("mul", larger, sumSign);
    unsigned leftSign = sign(left);
    unsigned signProduct = vpu("mul", leftSign, sign(right));
    unsigned smallerOperand =
        vpu("mul", smaller, vpu("mul", sumSign, signProduct));
    // Sterbenz: s - larger is the smaller operand as the sum kept it, exactly.
    unsigned recovered = vpu("sub", sum, largerOperand);
    unsigned residual = vpu("sub", smallerOperand, recovered);
    unsigned remainder = vpu("mul", residual, sumSign);
    // The ulp of |s| (a positive proxy for zero), its integer significand in
    // [128, 255] and that significand's parity.
    unsigned magnitude = absolute(sum);
    unsigned proxy = vpu("max", magnitude, constant(kTwoToMinus40));
    unsigned next = vpu("add", proxy, vpu("mul", proxy, constant(kOneOver128)));
    unsigned ulp = vpu("sub", next, proxy);
    unsigned significand = vpu("mul", proxy, *unary(op, "recip", ulp));
    unsigned biased = vpu("add", constant(kOneTwentyEight),
                          vpu("mul", significand, constant(kHalf)));
    unsigned halfFloor = vpu("sub", biased, constant(kOneTwentyEight));
    unsigned parity =
        vpu("sub", significand, vpu("mul", halfFloor, constant(kTwo)));
    // Compare the residual with half an ulp; on a tie round to even, or
    // outward when the smaller magnitude is below half an ulp (the truncation
    // lost a bit of the residual).
    unsigned halfUlp = vpu("mul", ulp, constant(kHalf));
    unsigned comparison = sign(vpu("sub", remainder, halfUlp));
    unsigned nonzero = vpu("mul", comparison, comparison);
    unsigned above =
        vpu("mul", vpu("add", comparison, nonzero), constant(kHalf));
    unsigned equal = vpu("sub", constant(kOne), nonzero);
    unsigned tieDirection =
        vpu("max", parity, sign(vpu("sub", halfUlp, smaller)));
    unsigned increment = vpu("add", above, vpu("mul", equal, tieDirection));
    unsigned rounded = vpu("add", magnitude, vpu("mul", increment, ulp));
    // Infinities and NaN. The truncating add already gives IEEE's sum there
    // (inf + finite = inf, inf - inf = NaN), but the ops above turn any
    // non-finite input into +NaN (recovered is inf - inf). So keep |s| when
    // it is not finite: |s| - min(|s|, max finite) is +0 for a finite sum and
    // |s| (inf or NaN) otherwise, and min(rounded, that + max finite) returns
    // rounded, inf or NaN. min orders the bits with +NaN above +inf
    // (atlas-hw: tapeout-chipyard generators/sp26-atlas-acc@2ae0bef
    // src/main/scala/atlas/vector/laneBoxes/VectorParam.scala:98-103), and
    // every NaN the VPU computes is +NaN (penguin-perfmodel@bb2d5cd
    // rtl-math/src/lib.rs:12-13), so min(+NaN, inf) is inf. The sign of an
    // infinite sum is +-1, so the last multiply restores -inf.
    unsigned nonFinite =
        vpu("sub", magnitude, vpu("min", magnitude, constant(kMaxFinite)));
    rounded = vpu("min", rounded, vpu("add", nonFinite, constant(kMaxFinite)));
    return binary(op, "mul", rounded, sumSign);
  }

  // a - b under add_rounding=rne is a + (-b); the negation is exact.
  FailureOr<unsigned> exactSub(Operation *op, unsigned a, unsigned b) {
    if (failed(bf16Value(op, a)))
      return failure();
    FailureOr<unsigned> negated =
        binary(op, "mul", b, addCell(splat(kMinusOne)));
    if (failed(negated))
      return failure();
    return exactAdd(op, a, *negated);
  }

  bool exactAdds(Operation *op) {
    return ttatlas::numericsOption(op->getParentOfType<ModuleOp>(),
                                   "add_rounding") == "rne";
  }

  // One VPU exp or exp2 table lookup. With exp_clamp (on by default), exp first
  // takes max(x, -200): the table is wrong below -336 and gives +0 at -200
  // (NumericsSources.td, hw/vpu.tables.result; rule
  // triton-atlas/math.exp:bf16.result@exp_clamp=true). exp2 never clamps: its
  // rule is for integer inputs, where the table is exact. Pass 1
  // recorded which rule applies.
  FailureOr<unsigned> exponential(Operation *op, StringRef kind, unsigned a) {
    auto module = op->getParentOfType<ModuleOp>();
    bool clamp =
        kind == "exp" && ttatlas::numericsOption(module, "exp_clamp") == "true";
    if (clamp) {
      unsigned floor = addCell(splat(kMinusTwoHundred));
      FailureOr<unsigned> clamped = binary(op, "max", a, floor);
      if (failed(clamped))
        return failure();
      a = *clamped;
    }
    return unary(op, kind, a);
  }

  // rsqrt(x) is recip(sqrt(x)): the VPU has no reciprocal square root
  // (atlas-hw: the VPU ops are VADD..VSQRT, tapeout-chipyard
  // generators/sp26-atlas-acc@2ae0bef src/main/scala/atlas/scalar/
  // Instructions.scala:115-149; VRECIP_BF16 and VSQRT exist, no rsqrt). Same
  // order as atlas-mlir's rsqrt (python/atlas_mlir_native/pointwise_math.py:
  // 155-170 at integration/refactor@65c8d22c).
  FailureOr<unsigned> reciprocalRoot(Operation *op, unsigned a) {
    FailureOr<unsigned> root = unary(op, "sqrt", a);
    if (failed(root))
      return failure();
    return unary(op, "recip", *root);
  }

  // The MXU that runs the K chains: the module's matmul_unit option.
  int32_t mxuUnit(Operation *op) {
    auto module = op->getParentOfType<ModuleOp>();
    return ttatlas::numericsOption(module, "matmul_unit") == "mxu0" ? 0 : 1;
  }

  // Records the tt.dot rule for the module's options. Pass 1 skips tt.dot:f8,
  // whose rules vary with matmul_unit, so only this records it. Refuses when
  // there is no rule for the unit or the rule is refused (or not lowered yet).
  LogicalResult recordMatmulRule(Operation *op) {
    namespace num = ttatlas::numerics;
    auto module = op->getParentOfType<ModuleOp>();
    std::optional<num::Site> site = num::findSite("tt.dot:f8");
    if (!site)
      return reject(op, "the numerics spec has no tt.dot:f8 site");
    num::Selection chosen = num::selectRule(*site, num::Slot::value,
                                            ttatlas::moduleOptions(module));
    if (chosen.kind != num::Selection::Selected)
      return reject(op,
                    Twine("no numerics rule for tt.dot:f8 at matmul_unit = ") +
                        ttatlas::numericsOption(module, "matmul_unit"));
    if (std::string why = ttatlas::ruleRefusal(*chosen.rule); !why.empty())
      return reject(op, why, num::ruleInfo(*chosen.rule).id);
    rules.push_back(
        {*chosen.rule, num::siteInfo(*site).key.str(), op->getLoc()});
    return success();
  }

  // The rules of the walk that is kept go on the module (a discarded walk
  // would double the counts).
  void commitRules(ModuleOp module) {
    for (const RuleUse &use : rules)
      ttatlas::recordRule(module, use.rule, use.site, use.loc);
  }

  // -----------------------------------------------------------------------------------------------
  // boundary
  LogicalResult emitOutput(Operation *op, unsigned id, SlotAttr slot) {
    if (id == kNone)
      return reject(op, "a tile of the stored tensor is never computed");
    Cell cell = cells[id];
    if (cell.fp8)
      return reject(op, "an FP8 tile cannot be stored; outputs are BF16");
    if (!cell.anyLayout && cell.layout != slot.getVectorLayout())
      return reject(op, "the stored tile's layout (one value per row, per "
                        "column, or a full tile) disagrees with its "
                        "slot's vector_layout");
    if (slot.getKind() != ttatlas::SlotKind::memory ||
        !slot.getTileDtype().isBF16() || slot.getTransposed())
      return reject(op, "an output slot must be a memory slot with a bf16 tile "
                        "dtype, not transposed (the packer reads the tile as "
                        "stored)");
    if (!tables.outputs.emplace(slot.getIndex(), slot).second)
      return reject(op,
                    "two stores use output index " + Twine(slot.getIndex()));
    FailureOr<Value> value = materialize(op, id);
    if (failed(value))
      return failure();
    // A tile straight from an input goes through a move, which keeps an input's
    // register out of the DMA store.
    if (cell.kind == Cell::Pending)
      value = make<atlas::VirtualVPUUnaryOp>(
                  op->getLoc(), {bf16Type}, {*value},
                  {named("kind", builder.getStringAttr("mov"))})
                  .getResult();
    state = make<atlas::VirtualOutputBF16Op>(op->getLoc(), {stateType},
                                             {state, *value},
                                             {named("index", slot.getIndex())})
                .getResult();
    words += kOutputWords - 1;
    return success();
  }

  LogicalResult load(LoadOp op) {
    SmallVector<SlotAttr> slots = slotsOf(op);
    if (slots.empty()) {
      hostIn.insert(op.getResult());
      return success();
    }
    // A compute-free kernel: the slots sit on the load itself, one per tile.
    auto type = mlir::cast<RankedTensorType>(op.getType());
    Tiles result;
    result.tileRank = type.getRank();
    for (int64_t axis = 0; axis < type.getRank(); ++axis)
      result.grid.push_back(llvm::divideCeil(type.getDimSize(axis), 32));
    if (static_cast<int64_t>(slots.size()) != tileCount(result.grid))
      return reject(op, "the load carries " + Twine(slots.size()) +
                            " slots for " + Twine(tileCount(result.grid)) +
                            " tiles");
    for (SlotAttr slot : slots)
      result.cells.push_back(addCell(pending(slot)));
    tiles[op.getResult()] = result;
    directTile.insert(op.getResult());
    return success();
  }

  LogicalResult store(StoreOp op) {
    Value value = op.getValue();
    if (hostOut.contains(value))
      return success();
    SmallVector<SlotAttr> slots = slotsOf(op);
    auto found = tiles.find(value);
    if (found == tiles.end() || slots.empty() ||
        slots.size() != found->second.cells.size())
      return reject(op, "a store needs a linalg.unpack with slots, or one slot "
                        "per tile on a direct tile store");
    for (auto [id, slot] : llvm::zip(found->second.cells, slots))
      if (failed(emitOutput(op, id, slot)))
        return failure();
    return success();
  }

  // A cast between host dtypes belongs to the host packer; a cast between tiles
  // is pass 5's to avoid.
  LogicalResult cast(Operation *op, Value input, Value result) {
    if (hostIn.contains(input))
      hostIn.insert(result);
    else if (hostOut.contains(input))
      hostOut.insert(result);
    else if (directTile.contains(input)) {
      // Copy first: inserting the result may grow the map and move `input`'s
      // entry.
      Tiles copy = tiles.find(input)->second;
      tiles[result] = std::move(copy);
      directTile.insert(result);
    } else
      return reject(op, "a cast between compute tiles: pass 5 types every "
                        "compute value, so only the casts at the host "
                        "boundary remain");
    return success();
  }

  LogicalResult pack(linalg::PackOp op) {
    int64_t tileRank = op.getStaticInnerTiles().size();
    ArrayRef<int64_t> shape = op.getDest().getType().getShape();
    SmallVector<int64_t> grid(shape.begin(), shape.end() - tileRank);
    int64_t count = 1;
    for (int64_t extent : grid)
      count *= extent;
    Tiles result{grid, SmallVector<unsigned>(count, kNone), tileRank};
    if (!op.getSource().getDefiningOp<tensor::EmptyOp>()) {
      SmallVector<SlotAttr> slots = slotsOf(op);
      if (!hostIn.contains(op.getSource()))
        return reject(op, "a pack of anything but a load (pass 4 folds packs "
                          "of empty or constant tensors)");
      if (static_cast<int64_t>(slots.size()) != count)
        return reject(op, "the pack carries " + Twine(slots.size()) +
                              " slots for " + Twine(count) + " tiles");
      for (auto [cell, slot] : llvm::zip(result.cells, slots))
        cell = addCell(pending(slot));
    }
    tiles[op.getResult()] = result;
    return success();
  }

  LogicalResult unpack(linalg::UnPackOp op) {
    auto found = tiles.find(op.getSource());
    if (found == tiles.end())
      return reject(op, "an unpack of a value that has no tiles");
    SmallVector<SlotAttr> slots = slotsOf(op);
    if (slots.size() != found->second.cells.size())
      return reject(op, "the unpack carries " + Twine(slots.size()) +
                            " slots for " + Twine(found->second.cells.size()) +
                            " tiles");
    for (auto [id, slot] : llvm::zip(found->second.cells, slots))
      if (failed(emitOutput(op, id, slot)))
        return failure();
    hostOut.insert(op.getResult());
    return success();
  }

  // -----------------------------------------------------------------------------------------------
  // slices, reshapes The cells of a region of a grid, row-major. offsets and
  // sizes cover the grid dims; the tile dims must be whole.
  FailureOr<SmallVector<unsigned>> region(Operation *op, const Tiles &source,
                                          ArrayRef<int64_t> offsets,
                                          ArrayRef<int64_t> sizes,
                                          ArrayRef<int64_t> strides,
                                          ArrayRef<int64_t> tileShape) {
    size_t gridRank = source.grid.size();
    if (offsets.size() != gridRank + source.tileRank ||
        llvm::any_of(offsets, ShapedType::isDynamic) ||
        llvm::any_of(sizes, ShapedType::isDynamic) ||
        !llvm::all_of(strides, [](int64_t s) { return s == 1; }))
      return reject(op, "a slice of tiles must be static with unit strides");
    for (int64_t axis = 0; axis < source.tileRank; ++axis)
      if (offsets[gridRank + axis] != 0 ||
          sizes[gridRank + axis] != tileShape[gridRank + axis])
        return reject(op, "a slice that cuts into a tile");
    SmallVector<unsigned> out;
    SmallVector<int64_t> at(gridRank, 0);
    int64_t count = 1;
    for (size_t axis = 0; axis < gridRank; ++axis)
      count *= sizes[axis];
    for (int64_t n = 0; n < count; ++n) {
      int64_t flat = 0;
      for (size_t axis = 0; axis < gridRank; ++axis) {
        if (offsets[axis] + at[axis] >= source.grid[axis])
          return reject(op, "a slice outside its tile grid");
        flat = flat * source.grid[axis] + offsets[axis] + at[axis];
      }
      out.push_back(flat);
      for (size_t axis = gridRank; axis-- > 0;) {
        if (++at[axis] < sizes[axis])
          break;
        at[axis] = 0;
      }
    }
    return out;
  }

  Tiles regrid(const Tiles &source, SmallVector<unsigned> cellsOut,
               RankedTensorType type) {
    int64_t gridRank = std::max<int64_t>(0, type.getRank() - source.tileRank);
    return {SmallVector<int64_t>(type.getShape().begin(),
                                 type.getShape().begin() + gridRank),
            std::move(cellsOut), source.tileRank};
  }

  LogicalResult extractSlice(tensor::ExtractSliceOp op) {
    auto found = tiles.find(op.getSource());
    if (found == tiles.end())
      return reject(op, "a slice of a value that has no tiles");
    const Tiles &source = found->second;
    if (!op.getSourceType().hasStaticShape() || !op.getType().hasStaticShape())
      return reject(op, "a slice of tiles must be static");
    FailureOr<SmallVector<unsigned>> flat =
        region(op, source, op.getStaticOffsets(), op.getStaticSizes(),
               op.getStaticStrides(), op.getSourceType().getShape());
    if (failed(flat))
      return failure();
    SmallVector<unsigned> picked;
    for (unsigned index : *flat)
      picked.push_back(source.cells[index]);
    Tiles result = regrid(source, std::move(picked), op.getType());
    int64_t count = 1;
    for (int64_t extent : result.grid)
      count *= extent;
    if (count != static_cast<int64_t>(result.cells.size()))
      return reject(op, "a rank-reducing slice that drops a grid dimension of "
                        "more than one tile");
    tiles[op.getResult()] = result;
    return success();
  }

  LogicalResult insertSlice(tensor::InsertSliceOp op) {
    auto src = tiles.find(op.getSource());
    if (src == tiles.end())
      return reject(op, "an insert of a value that has no tiles");
    Tiles result;
    if (auto dest = tiles.find(op.getDest()); dest != tiles.end()) {
      result = dest->second;
    } else if (op.getDest().getDefiningOp<tensor::EmptyOp>() &&
               op.getDestType().hasStaticShape()) {
      ArrayRef<int64_t> shape = op.getDestType().getShape();
      result.tileRank = src->second.tileRank;
      result.grid.assign(shape.begin(), shape.end() - result.tileRank);
      int64_t count = 1;
      for (int64_t extent : result.grid)
        count *= extent;
      result.cells.assign(count, kNone);
    } else {
      return reject(op, "an insert into a value that has no tiles");
    }
    FailureOr<SmallVector<unsigned>> flat =
        region(op, result, op.getStaticOffsets(), op.getStaticSizes(),
               op.getStaticStrides(), op.getDestType().getShape());
    if (failed(flat) || flat->size() != src->second.cells.size())
      return failed(flat) ? failure()
                          : reject(op, "an insert whose region and source hold "
                                       "different numbers of tiles");
    for (auto [index, cell] : llvm::zip(*flat, src->second.cells))
      result.cells[index] = cell;
    tiles[op.getResult()] = result;
    return success();
  }

  // A reshape keeps the cells; it may only add or drop grid dims of extent 1.
  LogicalResult reshape(Operation *op, Value input, Value output) {
    auto found = tiles.find(input);
    if (found == tiles.end())
      return reject(op, "a reshape of a value that has no tiles");
    Tiles result = regrid(found->second, found->second.cells,
                          mlir::cast<RankedTensorType>(output.getType()));
    int64_t count = 1;
    for (int64_t extent : result.grid)
      count *= extent;
    if (count != static_cast<int64_t>(result.cells.size()))
      return reject(op, "a reshape that merges tiles; pass 4 only adds or "
                        "drops grid dimensions of extent 1");
    tiles[output] = result;
    return success();
  }

  // -----------------------------------------------------------------------------------------------
  // compute
  LogicalResult fill(linalg::FillOp op) {
    FailureOr<unsigned> value = tile(op, op.getInputs().front());
    if (failed(value) || cells[*value].kind != Cell::Splat)
      return failed(value)
                 ? failure()
                 : reject(op, "a fill with a value that is not a constant");
    auto type = mlir::cast<RankedTensorType>(op.getResult(0).getType());
    if (type.getRank() > 2)
      return reject(op, "a fill of several tiles");
    tiles[op.getResult(0)] = single(*value, type.getRank());
    return success();
  }

  // A constant tile, a grid of constant tiles (pass 4's clamp masks, shape
  // [rows, cols, 32, 32]) or a 32-vector. A non-splat one is read from DRAM:
  // its slots are one per tile.
  LogicalResult constant(arith::ConstantOp op) {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    if (!type || !isa<FloatType>(type.getElementType()))
      return success(); // scalars and address constants
    // A load's `other` is already in its slot; pass 4 leaves the constant
    // behind as that operand.
    if (llvm::all_of(op->getUses(), [](OpOperand &use) {
          auto load = dyn_cast<LoadOp>(use.getOwner());
          return load && load.getOther() == use.get();
        }))
      return success();
    int64_t tileRank = type.getRank() == 1 ? 1 : 2;
    bool tiled =
        (type.getRank() == 1 || type.getRank() == 2 || type.getRank() == 4) &&
        llvm::all_of(type.getShape().take_back(tileRank),
                     [](int64_t extent) { return extent == 32; }) &&
        (type.getRank() != 2 || type.getDimSize(0) == 32);
    if (!tiled)
      return reject(op, "a constant tensor that is not one 32x32 tile, one "
                        "32-vector or a grid of 32x32 tiles");
    Tiles result;
    result.tileRank = tileRank;
    if (type.getRank() == 4)
      result.grid.assign(type.getShape().begin(), type.getShape().begin() + 2);
    SmallVector<SlotAttr> slots = slotsOf(op);
    if (!slots.empty()) {
      if (slots.front().getKind() != ttatlas::SlotKind::constant ||
          !slots.front().getTileDtype().isBF16())
        return reject(op, "a constant tile's slot must be a constant slot with "
                          "a bf16 tile dtype");
      // Cleanup merges equal constants and keeps one slot, so a merged use
      // would silently read the wrong tile.
      if (type.getRank() != 4 && !op.getResult().hasOneUse())
        return reject(op, "a constant with a slot must have exactly one use; "
                          "run no cleanup after assign-slots");
      if (static_cast<int64_t>(slots.size()) != tileCount(result.grid))
        return reject(op, "the constant carries " + Twine(slots.size()) +
                              " slots for " + Twine(tileCount(result.grid)) +
                              " tiles");
      for (SlotAttr slot : slots)
        result.cells.push_back(addCell(pending(slot)));
      tiles[op.getResult()] = result;
      return success();
    }
    auto dense = dyn_cast<DenseFPElementsAttr>(op.getValue());
    if (!dense || !dense.isSplat())
      return reject(op, "a tile constant that is not a splat needs a slot (the "
                        "host writes it)");
    unsigned cell = addCell(splat(bf16Bits(dense.getSplatValue<APFloat>())));
    result.cells.assign(tileCount(result.grid), cell);
    tiles[op.getResult()] = result;
    return success();
  }

  LogicalResult reduction(Operation *op, StringRef kind, Value input,
                          Value init, Value result) {
    FailureOr<unsigned> in = tile(op, input), start = tile(op, init);
    if (failed(in) || failed(start))
      return failure();
    FailureOr<Value> row = bf16Value(op, *in);
    if (failed(row))
      return failure();
    Cell out;
    out.layout = VectorLayout::rows;
    out.reduction = kind;
    out.value = make<atlas::VirtualVPUReduceOp>(
                    op->getLoc(), {bf16Type}, {*row},
                    {named("kind", builder.getStringAttr(kind))})
                    .getResult();
    unsigned reduced = addCell(out);
    const Cell &seed = cells[*start];
    uint16_t identity = kind == "row_max"   ? kNegInf
                        : kind == "row_min" ? kPosInf
                                            : kZero;
    if (seed.kind == Cell::Splat &&
        (seed.bits == identity ||
         (kind == "row_sum" && seed.bits == kNegZero))) {
      // The virtual reduction takes no start, so an identity start is dropped
      // for a max and a min. A sum starts from a +0 seed tile, as atlas-mlir's
      // reduce_sum does (atlas-mlir@65c8d22c reduction.py:201-211): the first
      // tile's sum is added to +0, so an all -0 row gives +0. Rule
      // triton-atlas/tt.reduce:addf:bf16.result@add_rounding=*. Adding +0 is
      // exact, so this add is one VPU add under either add_rounding.
      if (kind == "row_sum") {
        FailureOr<unsigned> seeded =
            binary(op, "add", reduced, addCell(splat(kZero)));
        if (failed(seeded))
          return failure();
        cells[*seeded].reduction = kind;
        reduced = *seeded;
      }
    } else if (seed.kind == Cell::Ready && seed.reduction == kind) {
      // A row spanning several tiles: the partial result passes through the
      // init.
      StringRef combine = kind == "row_max"   ? "max"
                          : kind == "row_min" ? "min"
                                              : "add";
      // Under add_rounding = rne a sum's add across tiles is the exact add.
      FailureOr<unsigned> merged = combine == "add" && exactAdds(op)
                                       ? exactAdd(op, reduced, *start)
                                       : binary(op, combine, reduced, *start);
      if (failed(merged))
        return failure();
      cells[*merged].reduction = kind;
      reduced = *merged;
    } else {
      return reject(
          op, "a reduction must start from its identity (0 for a sum, -inf for "
              "a max, +inf for a min) or from a "
              "previous reduction of the same kind (a row over several tiles)");
    }
    tiles[result] = single(reduced, 1);
    return success();
  }

  enum class Fn {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Recip,
    Exp,
    Exp2,
    Sqrt,
    Rsqrt,
    Tanh,
    Cast,
    Unknown
  };
  static Fn functionOf(Operation *op) {
    if (isa<arith::AddFOp>(op))
      return Fn::Add;
    if (isa<arith::SubFOp>(op))
      return Fn::Sub;
    if (isa<arith::MulFOp>(op))
      return Fn::Mul;
    if (isa<arith::DivFOp>(op))
      return Fn::Div;
    if (isa<arith::MinNumFOp, arith::MinimumFOp>(op))
      return Fn::Min;
    if (isa<arith::MaxNumFOp, arith::MaximumFOp>(op))
      return Fn::Max;
    if (isa<math::ExpOp>(op))
      return Fn::Exp;
    if (isa<math::Exp2Op>(op))
      return Fn::Exp2;
    if (isa<math::SqrtOp>(op))
      return Fn::Sqrt;
    if (isa<math::RsqrtOp>(op))
      return Fn::Rsqrt;
    if (isa<math::TanhOp>(op))
      return Fn::Tanh;
    if (isa<arith::ExtFOp, arith::TruncFOp>(op))
      return Fn::Cast;
    return Fn::Unknown;
  }

  LogicalResult elementwise(Operation *op, Fn fn, ValueRange operands,
                            Value result) {
    SmallVector<unsigned> in;
    for (Value operand : operands) {
      FailureOr<unsigned> id = tile(op, operand);
      if (failed(id))
        return failure();
      in.push_back(*id);
    }
    FailureOr<unsigned> out = failure();
    switch (fn) {
    case Fn::Add:
    case Fn::Sub:
      // Also the f32 adds pass 5 retyped to BF16: by now every add is BF16.
      if (exactAdds(op)) {
        out = fn == Fn::Add ? exactAdd(op, in[0], in[1])
                            : exactSub(op, in[0], in[1]);
        break;
      }
      [[fallthrough]];
    case Fn::Mul:
    case Fn::Min:
    case Fn::Max:
      out = binary(op,
                   fn == Fn::Add   ? "add"
                   : fn == Fn::Sub ? "sub"
                   : fn == Fn::Mul ? "mul"
                   : fn == Fn::Min ? "min"
                                   : "max",
                   in[0], in[1]);
      break;
    case Fn::Div:
      out = divide(op, in[0], in[1]);
      break;
    case Fn::Recip:
      // linalg.reciprocal is 1 / x (what linalg specializes a divide with a
      // numerator of 1 to), so it takes the divide's lowering.
      out = divide(op, addCell(splat(kOne)), in[0]);
      break;
    case Fn::Exp:
    case Fn::Exp2:
      out = exponential(op, fn == Fn::Exp ? "exp" : "exp2", in[0]);
      break;
    case Fn::Sqrt:
      out = unary(op, "sqrt", in[0]);
      break;
    case Fn::Rsqrt:
      out = reciprocalRoot(op, in[0]);
      break;
    case Fn::Tanh:
      out = unary(op, "tanh", in[0]);
      break;
    default:
      return reject(op, "no Atlas VPU operation for this");
    }
    if (failed(out))
      return failure();
    tiles[result] =
        single(*out, mlir::cast<RankedTensorType>(result.getType()).getRank());
    return success();
  }

  // Pass 4's clamp mask: x' = max(min(x, hi), lo), a pointwise generic whose
  // body is one minnumf then one maxnumf over its three inputs.
  static bool isClamp(linalg::GenericOp op) {
    Block &body = *op.getBody();
    if (op.getNumDpsInputs() != 3 || op.getNumDpsInits() != 1 ||
        !llvm::all_of(op.getIteratorTypesArray(),
                      [](utils::IteratorType type) {
                        return type == utils::IteratorType::parallel;
                      }) ||
        !llvm::all_of(op.getIndexingMapsArray(),
                      [](AffineMap map) { return map.isIdentity(); }) ||
        llvm::range_size(body.without_terminator()) != 2)
      return false;
    auto min = dyn_cast<arith::MinNumFOp>(&body.front());
    auto max = dyn_cast<arith::MaxNumFOp>(body.front().getNextNode());
    auto yield = mlir::cast<linalg::YieldOp>(body.getTerminator());
    return min && max && max.getLhs() == min.getResult() &&
           yield.getNumOperands() == 1 &&
           yield.getOperand(0) == max.getResult() &&
           min.getLhs() == body.getArgument(0) &&
           min.getRhs() == body.getArgument(1) &&
           max.getRhs() == body.getArgument(2);
  }

  LogicalResult clamp(linalg::GenericOp op) {
    SmallVector<unsigned> in;
    for (Value operand : op.getDpsInputs()) {
      FailureOr<unsigned> id = tile(op, operand);
      if (failed(id))
        return failure();
      in.push_back(*id);
    }
    FailureOr<unsigned> low = binary(op, "min", in[0], in[1]);
    if (failed(low))
      return failure();
    FailureOr<unsigned> out = binary(op, "max", *low, in[2]);
    if (failed(out))
      return failure();
    tiles[op.getResult(0)] = single(
        *out, mlir::cast<RankedTensorType>(op.getResult(0).getType()).getRank());
    return success();
  }

  // The PACK pass 5 made: a generic that yields arith.truncf to FP8 of its
  // input, divided by a constant 2^c first unless c = 0. The exponent c, or
  // nothing for any other generic. Pass 1 refuses every other conversion to
  // FP8, so a truncf to FP8 is always this PACK.
  static std::optional<int64_t> packExponent(linalg::GenericOp op) {
    auto yield = mlir::cast<linalg::YieldOp>(op.getBody()->getTerminator());
    if (op.getNumDpsInputs() != 1 || yield.getNumOperands() != 1)
      return std::nullopt;
    auto trunc = yield.getOperand(0).getDefiningOp<arith::TruncFOp>();
    if (!trunc || !isa<Float8E4M3FNType>(getElementTypeOrSelf(trunc.getType())))
      return std::nullopt;
    Value input = trunc.getIn();
    if (input == op.getBody()->getArgument(0))
      return 0;
    auto divide = input.getDefiningOp<arith::DivFOp>();
    if (!divide || divide.getLhs() != op.getBody()->getArgument(0))
      return std::nullopt;
    FloatAttr power;
    if (!matchPattern(divide.getRhs(), m_Constant(&power)))
      return std::nullopt;
    APFloat value = power.getValue();
    int exponent = ilogb(value);
    if (value.isNegative() || scalbn(APFloat(value.getSemantics(), 1), exponent,
                                     APFloat::rmNearestTiesToEven) != value)
      return std::nullopt;
    return exponent;
  }

  // One virtual_pack_fp8 with scale code c + 127 (the PACK divides by
  // 2^(code-127)).
  LogicalResult packFp8(linalg::GenericOp op, int64_t exponent) {
    FailureOr<unsigned> input = tile(op, op.getDpsInputs()[0]);
    if (failed(input))
      return failure();
    FailureOr<Value> value = bf16Value(op, *input);
    if (failed(value))
      return failure();
    Value packed =
        make<atlas::VirtualPackFP8Op>(op->getLoc(), {fp8Type}, {*value},
                                      {named("scale_code", exponent + 127)})
            .getResult();
    tiles[op.getResult(0)] =
        single(addCell(ready(packed, true)),
               mlir::cast<RankedTensorType>(op.getResult(0).getType()).getRank());
    return success();
  }

  LogicalResult generic(linalg::GenericOp op) {
    if (std::optional<int64_t> exponent = packExponent(op))
      return packFp8(op, *exponent);
    Block &body = *op.getBody();
    if (isClamp(op))
      return clamp(op);
    Operation *compute = nullptr;
    for (Operation &inner : body.without_terminator()) {
      if (isa<arith::ConstantOp>(inner))
        continue;
      if (compute)
        return reject(op, "a linalg.generic with several operations in its "
                          "body has no Atlas lowering");
      compute = &inner;
    }
    auto yield = mlir::cast<linalg::YieldOp>(body.getTerminator());
    if (!compute || compute->getNumResults() != 1 ||
        yield.getNumOperands() != 1 ||
        yield.getOperand(0) != compute->getResult(0))
      return reject(op,
                    "a linalg.generic must yield the result of one operation");
    unsigned numInputs = op.getNumDpsInputs();
    SmallVector<utils::IteratorType> iterators = op.getIteratorTypesArray();
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    Fn fn = functionOf(compute);

    // The body's operands as tensors: block arguments are the generic's inputs,
    // constants are splats.
    SmallVector<Value> operands;
    BlockArgument outArgument =
        op.getNumDpsInits() ? body.getArgument(numInputs) : BlockArgument();
    for (Value operand : compute->getOperands()) {
      if (auto argument = dyn_cast<BlockArgument>(operand);
          argument && argument.getOwner() == &body) {
        if (argument.getArgNumber() >= numInputs)
          operands.push_back(
              op.getDpsInits()[0]); // only a reduction reads its own output
        else
          operands.push_back(op.getDpsInputs()[argument.getArgNumber()]);
      } else {
        operands.push_back(operand);
      }
    }
    if (compute->hasAttr(ttatlas::kBiasRoute) && numInputs == 2) {
      if (isa<arith::MulFOp>(compute))
        return routeScaleMultiply(op, operands, op.getResult(0));
      if (isa<arith::AddFOp>(compute))
        return routeAdd(op, compute, operands, op.getResult(0));
    }
    if (fn == Fn::Cast) {
      if (numInputs != 1)
        return reject(op, "a cast generic with several inputs");
      return cast(op, op.getDpsInputs()[0], op.getResult(0));
    }
    if (llvm::all_of(iterators, [](utils::IteratorType type) {
          return type == utils::IteratorType::parallel;
        })) {
      for (AffineMap map : maps)
        if (!map.isIdentity())
          return reject(op, "pass 7 lowers only pointwise generics: every "
                            "indexing map must be the identity (a "
                            "broadcast or transposed operand has no lowering)");
      if (llvm::is_contained(compute->getOperands(), outArgument) &&
          outArgument)
        return reject(op, "a pointwise generic that reads its own output");
      return elementwise(op, fn, operands, op.getResult(0));
    }
    // A row reduction: input (d0, d1) -> output (d0), body combines the
    // accumulator with the element.
    if (iterators.size() != 2 ||
        iterators[0] != utils::IteratorType::parallel ||
        iterators[1] != utils::IteratorType::reduction || numInputs != 1 ||
        !isMap(maps[0], {0, 1}) || !isMap(maps[1], {0}))
      return reject(op, "only a row reduction (reduce axis 1 of a 32x32 tile) "
                        "has an Atlas lowering: the VPU reduces "
                        "rows only");
    StringRef kind;
    if (isa<arith::AddFOp>(compute))
      kind = "row_sum";
    else if (isa<arith::MaxNumFOp, arith::MaximumFOp>(compute))
      kind = "row_max";
    else if (isa<arith::MinNumFOp, arith::MinimumFOp>(compute))
      kind = "row_min";
    else
      return reject(
          op, "the reduction's combiner is not an add, a maximum or a minimum");
    BlockArgument inArgument = body.getArgument(0);
    if (!((compute->getOperand(0) == outArgument &&
           compute->getOperand(1) == inArgument) ||
          (compute->getOperand(1) == outArgument &&
           compute->getOperand(0) == inArgument)))
      return reject(op, "the reduction must combine its accumulator with the "
                        "input element, nothing else");
    return reduction(op, kind, op.getDpsInputs()[0], op.getDpsInits()[0],
                     op.getResult(0));
  }

  LogicalResult broadcast(linalg::BroadcastOp op) {
    FailureOr<unsigned> input = tile(op, op.getInput());
    if (failed(input))
      return failure();
    ArrayRef<int64_t> dimensions = op.getDimensions();
    // Dimension 1 added: one value per row. Dimension 0 added: one value per
    // column.
    if (dimensions.size() != 1 ||
        tiles.find(op.getInput())->second.tileRank != 1)
      return reject(op, "only a 32-vector broadcast along one dimension has an "
                        "Atlas lowering");
    VectorLayout wanted =
        dimensions[0] == 1 ? VectorLayout::rows : VectorLayout::cols;
    Cell cell = cells[*input];
    if (!cell.anyLayout && cell.layout != wanted)
      return reject(
          op,
          "the broadcast needs the vector in the other layout (one value per " +
              Twine(wanted == VectorLayout::rows ? "row" : "column") +
              ") than the one it has; pass 6 records the layout of loaded "
              "vectors and a row reduction gives "
              "one value per row");
    cell.layout = VectorLayout::none;
    cell.anyLayout = false;
    cell.reduction = {};
    tiles[op->getResult(0)] = single(addCell(cell), 2);
    return success();
  }

  LogicalResult transpose(linalg::TransposeOp op) {
    FailureOr<unsigned> input = tile(op, op.getInput());
    if (failed(input))
      return failure();
    // A 2-D swap, or a swap of the two block dimensions of a one-tile grid
    // (pass 4b's transposed pack of a computed weight, [1, 1, 32, 32]).
    ArrayRef<int64_t> shape = op.getInput().getType().getShape();
    bool oneTileSwap = op.getPermutation() == ArrayRef<int64_t>{0, 1, 3, 2} &&
                       shape[0] == 1 && shape[1] == 1;
    if (op.getPermutation() != ArrayRef<int64_t>{1, 0} && !oneTileSwap)
      return reject(op, "a transpose that is not a 2-D swap");
    if (!cells[*input].fp8)
      return reject(op, "a transpose of a BF16 tile has no Atlas lowering "
                        "(only FP8 tiles go through the XLU)");
    FailureOr<Value> value = materialize(op, *input);
    if (failed(value))
      return failure();
    tiles[op->getResult(0)] =
        single(addCell(ready(make<atlas::VirtualXLUTransposeOp>(
                                 op->getLoc(), {fp8Type}, {*value})
                                 .getResult(),
                             true)),
               2);
    return success();
  }

  // Whether a matmul's weight is B[n,k] (true) or B[k,n] (false); any other
  // indexing map is a rejection.
  FailureOr<bool> weightIsNK(linalg::MatmulOp step) {
    SmallVector<AffineMap> maps = step.getIndexingMapsArray();
    bool weightNK = isMap(maps[1], {1, 2});
    if (!isMap(maps[0], {0, 2}) || !(weightNK || isMap(maps[1], {2, 1})) ||
        !isMap(maps[2], {0, 1}))
      return reject(
          step,
          "a matmul whose indexing maps are not A[m,k] x B[k,n] or B[n,k]");
    return weightNK;
  }

  // A K chain is its matmuls linked through their accumulator. Its matmuls are
  // emitted together at the last one.
  LogicalResult matmul(linalg::MatmulOp op) {
    if (auto planned = plan.steps.find(op); planned != plan.steps.end()) {
      Cell looped;
      looped.kind = Cell::Looped;
      setSingle(op.getResult(0), looped);
      loopedCell[op] = tiles[op.getResult(0)].cells.front();
      if (auto at = plan.emitAt.find(op); at != plan.emitAt.end())
        for (unsigned loop : at->second)
          if (failed(emitLoop(plan.loops[loop])))
            return failure();
      return success();
    }
    Value result = op.getResult(0);
    SmallVector<Operation *> successors;
    bool otherUse = false;
    for (OpOperand &use : result.getUses()) {
      if (isa<linalg::MatmulOp>(use.getOwner()) && use.getOperandNumber() == 2)
        successors.push_back(use.getOwner());
      else
        otherUse = true;
    }
    if (successors.size() > 1)
      return reject(op, "a matmul result seeds two matmuls (a forked K chain)");
    if (successors.size() == 1) {
      if (otherUse)
        return reject(op, "a K-chain value is used before the chain ends "
                          "(mid-chain consumer)");
      Cell mid;
      mid.kind = Cell::ChainMid;
      mid.matmul = op;
      setSingle(result, mid);
      return success();
    }

    // The chain starts from a zero fill (an MXU reset) or from any other BF16
    // tile, which is pushed into the accumulator first (VMATPUSH.ABF16;
    // numerics rule triton-atlas/tt.dot:f8.seed).
    SmallVector<linalg::MatmulOp> chain{op};
    Value accumulator = op.getOutputs()[0];
    std::optional<unsigned> seed;
    while (true) {
      FailureOr<unsigned> id = tile(op, accumulator);
      if (failed(id))
        return failure();
      if (cells[*id].kind != Cell::ChainMid) {
        if (cells[*id].kind != Cell::Splat ||
            (cells[*id].bits != kZero && cells[*id].bits != kNegZero))
          seed = *id;
        break;
      }
      chain.push_back(mlir::cast<linalg::MatmulOp>(cells[*id].matmul));
      accumulator = chain.back().getOutputs()[0];
    }
    if (seed && cells[*seed].fp8)
      return reject(op, "a matmul's accumulator must be a BF16 tile");
    std::reverse(chain.begin(), chain.end());
    // The rule first, so a refused unit stops before any MXU op.
    if (failed(recordMatmulRule(op)))
      return failure();

    // Materialize every operand first: an input is stateful, and the chain must
    // stay contiguous.
    SmallVector<Value> activations, weights;
    for (linalg::MatmulOp step : chain) {
      FailureOr<bool> weightNK = weightIsNK(step);
      if (failed(weightNK))
        return failure();
      FailureOr<unsigned> a = tile(step, step.getInputs()[0]),
                          b = tile(step, step.getInputs()[1]);
      if (failed(a) || failed(b))
        return failure();
      if (!cells[*a].fp8 || !cells[*b].fp8)
        return reject(step,
                      "matmul operands must be FP8 tiles (legalize-dtypes "
                      "casts them; a BF16 value cannot feed the MXU)");
      FailureOr<Value> activation = materialize(step, *a),
                       weight = materialize(step, *b);
      if (failed(activation) || failed(weight))
        return failure();
      // The MXU takes B as [n,k]; a [k,n] tile goes through the XLU first.
      Value tileValue = *weight;
      if (!*weightNK)
        tileValue = make<atlas::VirtualXLUTransposeOp>(step->getLoc(),
                                                       {fp8Type}, {tileValue})
                        .getResult();
      activations.push_back(*activation);
      weights.push_back(tileValue);
    }
    Value seedValue;
    if (seed) {
      FailureOr<Value> value = materialize(op, *seed);
      if (failed(value))
        return failure();
      seedValue = *value;
    }

    int32_t unit = mxuUnit(chain.front());
    Type weightType = atlas::VirtualMXUWeightType::get(context, unit),
         accType = atlas::VirtualMXUAccType::get(context, unit);
    Value acc;
    for (auto [index, step] : llvm::enumerate(chain)) {
      Location loc = step->getLoc();
      Operation *load = make<atlas::VirtualMXULoadWeightOp>(
                            loc, {stateType, weightType},
                            {state, weights[index]}, {named("unit", unit)})
                            .getOperation();
      state = load->getResult(0);
      if (index == 0 && seedValue) {
        Operation *push = make<atlas::VirtualMXULoadAccBF16Op>(
                              loc, {stateType, accType}, {state, seedValue},
                              {named("unit", unit)})
                              .getOperation();
        state = push->getResult(0);
        acc = push->getResult(1);
      }
      Operation *mxu =
          index == 0 && !seedValue
              ? make<atlas::VirtualMXUResetOp>(
                    loc, {stateType, accType},
                    {state, activations[index], load->getResult(1)})
                    .getOperation()
              : make<atlas::VirtualMXUAccumulateOp>(
                    loc, {stateType, accType},
                    {state, activations[index], load->getResult(1), acc})
                    .getOperation();
      state = mxu->getResult(0);
      acc = mxu->getResult(1);
    }
    Operation *readout = make<atlas::VirtualMXUReadoutBF16Op>(
                             op->getLoc(), {stateType, bf16Type}, {state, acc})
                             .getOperation();
    state = readout->getResult(0);
    setSingle(result, ready(readout->getResult(1)));
    return success();
  }

  // An operand's slot indices over the K steps: those of one period (every
  // step until analyzeLoop finds the period) and the step per period.
  // `panel`: the stream's tiles are panel slots (pass-6 indices; the panel
  // holds the tiles); `address` (of tile 0, panel streams only) and `step`
  // (bytes per period) are where emitLoop places a stream that moves.
  struct Stream {
    SmallVector<int64_t> slots;
    int64_t stride = 0;
    unsigned firstCell = 0;
    bool panel = false;
    int64_t address = 0, step = 0;
  };
  struct ChainInfo {
    bool weightNK = true;
    Stream a, w;
    Value seed;
  };

  // The analysis half of a loop: records each chain's rule and checks every
  // step (one weight layout, input-tile operands), then finds the loop's
  // period: the fewest K steps after which every stream's slot index has moved
  // by one fixed step. Pass 4 splits a BK block into BK / 32 K32 tiles and
  // pass 6 numbers A's tiles of a block, then W's, so at BK = 64 A reads slots
  // 0, 1, 4, 5, ... and W 2, 3, 6, 7, ...: a period of 2 with a step of 4. At
  // BK = 32 the period is 1. Emits no IR op; emitLoop fills in the seeds.
  FailureOr<SmallVector<ChainInfo>> analyzeLoop(const KLoop &loop,
                                                int64_t &period) {
    SmallVector<ChainInfo> info;
    for (ArrayRef<linalg::MatmulOp> chain : loop.chains) {
      // The rule first, so a refused unit stops before any op.
      if (failed(recordMatmulRule(chain.front())))
        return failure();
      ChainInfo &entry = info.emplace_back();
      for (auto [index, stepOp] : llvm::enumerate(chain)) {
        linalg::MatmulOp step = stepOp;
        FailureOr<bool> weightNK = weightIsNK(step);
        if (failed(weightNK))
          return failure();
        if (index == 0)
          entry.weightNK = *weightNK;
        else if (*weightNK != entry.weightNK)
          return reject(step, "keep_k_loop: a K chain whose steps lay out the "
                              "weight differently");
        for (auto [operand, stream] :
             {std::pair<Value, Stream *>{step.getInputs()[0], &entry.a},
              {step.getInputs()[1], &entry.w}}) {
          FailureOr<unsigned> id = tile(step, operand);
          if (failed(id))
            return failure();
          const Cell &cell = cells[*id];
          if (cell.kind != Cell::Pending || !cell.fp8)
            return reject(step, "keep_k_loop: a K-chain operand is computed on "
                                "the device, not an input tile, so the loop "
                                "can't load it by address");
          if (failed(registerInput(step, cell)))
            return failure();
          int64_t slot = windowPosition(cell.slot.getIndex());
          bool inPanel = panel && panel->offset.count(cell.slot.getIndex());
          if (index == 0) {
            stream->firstCell = *id;
            stream->panel = inPanel;
          } else if (inPanel != stream->panel) {
            return reject(step, "keep_k_loop: a K-chain operand mixes panel "
                                "and window slots");
          }
          stream->slots.push_back(slot);
        }
      }
    }
    // The smallest period p that divides the K steps, leaves at least two
    // periods and repeats for every window stream: slot(k) == slot(k - p) +
    // stride. A panel stream has no period of its own: its tile k is at start +
    // k * kPanelTileBytes whatever its slots were.
    int64_t steps = loop.chains.front().size();
    auto repeats = [&](int64_t p) {
      for (ChainInfo &entry : info)
        for (Stream *stream : {&entry.a, &entry.w}) {
          if (stream->panel)
            continue;
          stream->stride = stream->slots[p] - stream->slots[0];
          for (int64_t k = p; k < steps; ++k)
            if (stream->slots[k] != stream->slots[k - p] + stream->stride)
              return false;
        }
      return true;
    };
    for (period = 1; period * 2 <= steps; ++period)
      if (steps % period == 0 && repeats(period))
        break;
    if (period * 2 > steps)
      return reject(loop.chains.front().back(),
                    "keep_k_loop: a K-chain operand's slot index does not "
                    "repeat with a fixed step after a fixed number of K steps");
    for (ChainInfo &entry : info)
      for (Stream *stream : {&entry.a, &entry.w}) {
        if (stream->panel) {
          stream->stride = period; // tiles per period; never 0
          stream->slots.resize(period);
          continue;
        }
        // A stream that stays put is loaded once before the loop, by one slot.
        if (stream->stride == 0 &&
            llvm::any_of(
                ArrayRef<int64_t>(stream->slots).take_front(period),
                [&](int64_t slot) { return slot != stream->slots[0]; }))
          return reject(loop.chains.front().back(),
                        "keep_k_loop: a K-chain operand reads different slots "
                        "in a period but does not move between periods");
        stream->slots.resize(period);
      }
    return info;
  }

  // One keep_k_loop group as a loop over K: the T chains of `loop` (K steps
  // each) run one period of K steps per iteration (the period is 1 at BK = 32,
  // BK / 32 above; see analyzeLoop), each step as in unrolling: weight load,
  // push of the carried BF16 partial, accumulate, readout. The loop carries the
  // counter, one byte offset per distinct byte step and the T partials; no
  // MXU handle crosses a block edge. Each operand tile is DMA-loaded from its
  // slot (window slot i of the inputs is at input base + i * kSlotBytes), so an
  // operand must be an input tile whose slot index moves by a fixed step per
  // period: step j of the period loads from its own constant plus the carried
  // offset. A stream of panel slots (PanelPlan) is loaded from the panel
  // instead, kPanelTileBytes per K step, so every panel stream shares one
  // offset. kMaxLoopAddresses bounds the address constants of a body with
  // several K steps.
  //
  // Address form. atlas-hw: atlas-mlir@79fd101, measured with hand-written
  // virtual-IR loops (not in this repo). Carrying one i32 pointer per operand
  // stream failed at 12 streams ("insufficient non-spillable working
  // registers"; 10 streams plus the W stream compiled). One carried byte offset
  // per distinct slot stride, with each address rebuilt in the body as
  // constant + offset, compiled 16 streams x 16 carried tiles. 28 carried BF16
  // tiles per loop compiled (kMaxLoopTiles) and matched the unrolled form on
  // penguin-perfmodel@bb2d5cd --features rtl-numerics. The panel streams use
  // the same form with a constant inside the panel.
  LogicalResult emitLoop(const KLoop &loop) {
    const auto &chains = loop.chains;
    Operation *at = chains.front().back();
    Location loc = at->getLoc();
    int64_t steps = chains.front().size();
    std::optional<int64_t> base =
        inputDramBase(source->getParentOfType<ModuleOp>());
    if (!base)
      return reject(at, "ttatlas.dram_base must be i64");
    int64_t period;
    FailureOr<SmallVector<ChainInfo>> analyzed = analyzeLoop(loop, period);
    if (failed(analyzed))
      return failure();
    SmallVector<ChainInfo> info = std::move(*analyzed);
    for (ChainInfo &entry : info)
      for (Stream *stream : {&entry.a, &entry.w}) {
        if (stream->stride == 0)
          continue;
        if (!panel)
          loopStreams.push_back({stream->slots, stream->stride, steps});
        if (stream->panel) {
          stream->address = panel->base + panel->offset.at(stream->slots[0]);
          stream->step = period * kPanelTileBytes;
        } else {
          stream->step = stream->stride * ttatlas::target::kSlotBytes;
        }
      }

    // Everything stateful or shared that the loop reads is emitted before it:
    // loop-invariant operands (stride 0) and the seeds.
    DenseMap<int64_t, Value> invariant;
    for (auto [chain, entry] : llvm::zip(chains, info)) {
      for (Stream *stream : {&entry.a, &entry.w}) {
        if (stream->stride != 0 || invariant.count(stream->slots[0]))
          continue;
        FailureOr<Value> value = materialize(chain.front(), stream->firstCell);
        if (failed(value))
          return failure();
        invariant[stream->slots[0]] = *value;
      }
      linalg::MatmulOp first = chain.front();
      FailureOr<unsigned> seed = tile(first, first.getOutputs()[0]);
      if (failed(seed))
        return failure();
      Cell seedCell = cells[*seed];
      if (seedCell.fp8)
        return reject(first, "a matmul's accumulator must be a BF16 tile");
      // A +0 or -0 splat is a reset today; here it seeds a +0 tile. The
      // unrolled path lowers a zero-splat seed to virtual_mxu_reset, which
      // starts from +0 whatever the splat's sign, so the loop pushes +0 to get
      // the same bits.
      if (seedCell.kind == Cell::Splat &&
          (seedCell.bits == kZero || seedCell.bits == kNegZero))
        seed = addCell(splat(kZero));
      FailureOr<Value> value = materialize(first, *seed);
      if (failed(value))
        return failure();
      entry.seed = *value;
    }
    // The distinct byte steps, one carried offset each.
    SmallVector<int64_t> byteSteps;
    for (ChainInfo &entry : info)
      for (const Stream &stream : {entry.a, entry.w})
        if (stream.stride != 0 && !llvm::is_contained(byteSteps, stream.step))
          byteSteps.push_back(stream.step);

    // Blocks: entry -> header -> (body -> header | exit).
    Type i32 = builder.getI32Type();
    SmallVector<Type> carried{stateType, i32};
    carried.append(byteSteps.size(), i32);
    carried.append(chains.size(), bf16Type);
    SmallVector<Type> exitTypes{stateType};
    exitTypes.append(chains.size(), bf16Type);
    Block *entry = builder.getInsertionBlock();
    Region *region = entry->getParent();
    Block *header =
        builder.createBlock(region, region->end(), carried,
                            SmallVector<Location>(carried.size(), loc));
    Block *body =
        builder.createBlock(region, region->end(), {stateType}, {loc});
    Block *exit =
        builder.createBlock(region, region->end(), exitTypes,
                            SmallVector<Location>(exitTypes.size(), loc));

    auto constant = [&](int64_t value) {
      ++words;
      return arith::ConstantOp::create(
                 builder, loc,
                 builder.getI32IntegerAttr(static_cast<int32_t>(value)))
          .getResult();
    };
    auto branch = [&](Block *to, ValueRange args) {
      ++words;
      cf::BranchOp::create(builder, loc, to, args);
    };
    auto add = [&](Value lhs, Value rhs) {
      ++words;
      return arith::AddIOp::create(builder, loc, lhs, rhs).getResult();
    };

    builder.setInsertionPointToEnd(entry);
    SmallVector<Value> initial{state, constant(0)};
    for (size_t i = 0; i < byteSteps.size(); ++i)
      initial.push_back(constant(0));
    for (ChainInfo &entryInfo : info)
      initial.push_back(entryInfo.seed);
    branch(header, initial);

    builder.setInsertionPointToStart(header);
    Value headerState = header->getArgument(0),
          counter = header->getArgument(1);
    Value more = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ult,
                                       counter, constant(steps / period));
    ++words;
    SmallVector<Value> done{headerState};
    for (size_t i = 0; i < chains.size(); ++i)
      done.push_back(header->getArgument(2 + byteSteps.size() + i));
    ++words;
    cf::CondBranchOp::create(builder, loc, more, body, ValueRange{headerState},
                             exit, done);

    // The body: one period of K steps of every chain. A stream is loaded
    // before its first use in a step and shared by the chains that read it.
    builder.setInsertionPointToStart(body);
    state = body->getArgument(0);
    Value bytes = constant(mlir::atlas::kAtlasRegisterBytes);
    // Where step j of the period reads `s` in the first iteration.
    auto tileAt = [&](const Stream &s, int64_t j) {
      return s.panel ? s.address + j * kPanelTileBytes
                     : *base + s.slots[j] * ttatlas::target::kSlotBytes;
    };
    std::map<std::pair<int64_t, int64_t>, Value> loaded;
    auto stream = [&](const Stream &s, int64_t j) -> Value {
      if (s.stride == 0)
        return invariant[s.slots[0]];
      Value &known = loaded[{tileAt(s, j), s.step}];
      if (!known) {
        unsigned slot = llvm::find(byteSteps, s.step) - byteSteps.begin();
        Value where =
            add(constant(tileAt(s, j)), header->getArgument(2 + slot));
        Operation *load = make<atlas::VirtualDMALoadFP8Op>(
                              loc, {stateType, fp8Type}, {state, where, bytes})
                              .getOperation();
        words += kFP8InputWords - 1;
        state = load->getResult(0);
        known = load->getResult(1);
      }
      return known;
    };
    int32_t unit = mxuUnit(at);
    Type weightType = atlas::VirtualMXUWeightType::get(context, unit),
         accType = atlas::VirtualMXUAccType::get(context, unit);
    SmallVector<Value> partials;
    for (size_t i = 0; i < chains.size(); ++i)
      partials.push_back(header->getArgument(2 + byteSteps.size() + i));
    int64_t addresses = 0;
    for (int64_t j = 0; j < period; ++j) {
      loaded.clear();
      for (auto [index, entryInfo] : llvm::enumerate(info)) {
        Value activation = stream(entryInfo.a, j),
              weight = stream(entryInfo.w, j);
        if (!entryInfo.weightNK)
          weight = make<atlas::VirtualXLUTransposeOp>(loc, {fp8Type}, {weight})
                       .getResult();
        Operation *loadWeight = make<atlas::VirtualMXULoadWeightOp>(
                                    loc, {stateType, weightType},
                                    {state, weight}, {named("unit", unit)})
                                    .getOperation();
        Operation *push = make<atlas::VirtualMXULoadAccBF16Op>(
                              loc, {stateType, accType},
                              {loadWeight->getResult(0), partials[index]},
                              {named("unit", unit)})
                              .getOperation();
        Operation *mxu = make<atlas::VirtualMXUAccumulateOp>(
                             loc, {stateType, accType},
                             {push->getResult(0), activation,
                              loadWeight->getResult(1), push->getResult(1)})
                             .getOperation();
        Operation *readout = make<atlas::VirtualMXUReadoutBF16Op>(
                                 loc, {stateType, bf16Type},
                                 {mxu->getResult(0), mxu->getResult(1)})
                                 .getOperation();
        state = readout->getResult(0);
        partials[index] = readout->getResult(1);
      }
      addresses += loaded.size();
    }
    // Checked by enforceBudget once this walk is the one kept. Not for p = 1:
    // that shape (28 tiles, 16 streams) is the one measured to compile.
    if (period > 1 && addresses > kMaxLoopAddresses && !overBudget)
      overBudget = {at, addresses};
    SmallVector<Value> next{state, add(counter, constant(1))};
    for (auto [slot, step] : llvm::enumerate(byteSteps))
      next.push_back(add(header->getArgument(2 + slot), constant(step)));
    next.append(partials);
    branch(header, next);

    // After the loop: the state and each chain's result come from the exit
    // block. Cells are shared by id through slices, so the last step's cell is
    // updated in place.
    builder.setInsertionPointToStart(exit);
    state = exit->getArgument(0);
    for (auto [index, chain] : llvm::enumerate(chains))
      cells[loopedCell[chain.back()]] = ready(exit->getArgument(1 + index));
    return success();
  }

  // After a walk with no panel: moves to a panel at `base` the input slots that
  // only the loops read. A slot is a panel slot when no tile outside a loop
  // read it (it has no virtual_input) and every stream that loads it has only
  // such slots; a stream with a window slot stays in the window whole. Taking
  // slots out of the window renumbers it, and a window stream must keep a
  // fixed slot step: if panel slots between its slots break that, they go back
  // to the window (with their streams) and the plan is made again. So a kernel
  // the loops accept without a panel is never refused with one. Each distinct
  // panel stream gets a contiguous run, tile k at start + k * kPanelTileBytes,
  // in first-use order. Streams that share slots share their run; a slot at
  // different places in two streams is refused.
  FailureOr<PanelPlan> planPanel(int64_t base) {
    DenseSet<int32_t> windowSlots;
    for (auto &entry : inputValues)
      windowSlots.insert(entry.first);
    // A stream that reads a slot twice stays in the window: the panel holds
    // one tile per K step.
    auto anyWindow = [&](const LoopStream &stream) {
      DenseSet<int64_t> seen;
      return llvm::any_of(llvm::seq<int64_t>(0, stream.steps), [&](int64_t k) {
        return windowSlots.contains(stream.slot(k)) ||
               !seen.insert(stream.slot(k)).second;
      });
    };
    for (;;) {
      for (bool changed = true; changed;) {
        changed = false;
        for (const LoopStream &stream : loopStreams)
          if (anyWindow(stream))
            for (int64_t k = 0; k < stream.steps; ++k)
              changed |= windowSlots.insert(stream.slot(k)).second;
      }
      PanelPlan plan;
      plan.base = base;
      for (const LoopStream &stream : loopStreams) {
        if (anyWindow(stream))
          continue;
        int64_t placed =
            llvm::count_if(llvm::seq<int64_t>(0, stream.steps), [&](int64_t k) {
              return plan.offset.count(stream.slot(k));
            });
        if (placed == 0) {
          for (int64_t k = 0; k < stream.steps; ++k)
            plan.offset[stream.slot(k)] = plan.bytes + k * kPanelTileBytes;
          plan.bytes += stream.steps * kPanelTileBytes;
          continue;
        }
        int64_t start = plan.offset.count(stream.slot(0))
                            ? plan.offset[stream.slot(0)]
                            : -1;
        for (int64_t k = 0; k < stream.steps; ++k)
          if (placed != stream.steps ||
              plan.offset[stream.slot(k)] != start + k * kPanelTileBytes)
            return reject(source,
                          "keep_k_loop: a slot sits at different places in two "
                          "K-loop streams, so the panel cannot hold it once");
      }
      for (auto &entry : tables.inputs)
        if (!plan.offset.count(entry.first)) {
          int32_t next = plan.window.size();
          plan.window[entry.first] = next;
        }
      bool stable = true;
      for (const LoopStream &stream : loopStreams) {
        if (!anyWindow(stream))
          continue;
        auto position = [&](int64_t k) {
          return plan.window.at(stream.slot(k));
        };
        int64_t period = stream.base.size();
        int64_t step = position(period) - position(0);
        for (int64_t k = period; k < stream.steps && stable; ++k)
          stable = position(k) - position(k - period) == step;
        if (stable)
          continue;
        // Panel slots among the stream's slots break its step.
        int64_t lo = stream.slot(0), hi = lo;
        for (int64_t k = 1; k < stream.steps; ++k) {
          lo = std::min(lo, stream.slot(k));
          hi = std::max(hi, stream.slot(k));
        }
        size_t before = windowSlots.size();
        for (int64_t slot = lo; slot <= hi; ++slot)
          if (tables.inputs.count(slot))
            windowSlots.insert(slot);
        // Each retry moves at least one slot to the window, so this ends.
        if (windowSlots.size() == before)
          return reject(source, "keep_k_loop: the panel plan does not settle");
        break;
      }
      if (stable)
        return plan;
    }
  }

  // -----------------------------------------------------------------------------------------------
  // bias on MXU1 (rule triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,...; the
  // slots and the packer: boundary.py)

  // The scale multiply of the route: z = y * (s * 2^t), a plain VPU multiply
  // whose scale operand is the shifted-scale slot. Remembers that slot for the
  // add that reads the product.
  LogicalResult routeScaleMultiply(linalg::GenericOp op, ValueRange operands,
                                   Value result) {
    std::optional<int32_t> scale;
    for (Value operand : operands) {
      FailureOr<unsigned> id = tile(op, operand);
      if (failed(id))
        return failure();
      const Cell &cell = cells[*id];
      if (cell.kind == Cell::Pending &&
          cell.slot.getRole() == ttatlas::SlotRole::scale_shifted_bf16)
        scale = cell.slot.getIndex();
    }
    if (!scale)
      return reject(op, "the scale of a bias on MXU1 is not a shifted-scale "
                        "slot");
    if (failed(elementwise(op, Fn::Mul, operands, result)))
      return failure();
    routeScale[tiles.find(result)->second.cells.front()] = *scale;
    return success();
  }

  // The add of the route, on the MXU: out = (push(z) + pieces . selector) *
  // 2^-t, one accumulate whose single rounding is the exact add's.
  // `slots` are [selector, unshift] or [selector, unshift, shift]; without a
  // scale, z = y * 2^t first.
  LogicalResult routeAdd(linalg::GenericOp op, Operation *compute,
                         ValueRange operands, Value result) {
    namespace tta = ttatlas;
    SmallVector<SlotAttr> slots = slotsOf(op);
    FailureOr<unsigned> first = tile(op, operands[0]),
                        second = tile(op, operands[1]);
    if (failed(first) || failed(second))
      return failure();
    auto isPieces = [&](unsigned id) {
      return cells[id].kind == Cell::Pending &&
             cells[id].slot.getRole() == tta::SlotRole::bias_pieces_fp8;
    };
    bool piecesSecond = isPieces(*second);
    unsigned z = piecesSecond ? *first : *second,
             pieces = piecesSecond ? *second : *first;
    if (!isPieces(pieces) || slots.size() < 2 || slots.size() > 3 ||
        slots[0].getRole() != tta::SlotRole::constant_fp8 ||
        slots[1].getRole() != tta::SlotRole::bias_unshift_bf16)
      return reject(op, "a bias on MXU1 needs its bias-pieces operand and the "
                        "slots [selector, unshift(, shift)] from pass 6");
    auto scaleOf = routeScale.find(z);
    bool scaled = scaleOf != routeScale.end();
    if (scaled == (slots.size() == 3))
      return reject(op, "a bias on MXU1 has a shift slot exactly when it has "
                        "no scale");
    int64_t k = mlir::cast<IntegerAttr>(compute->getAttr(tta::kBiasRoute)).getInt();
    int32_t piecesIndex = cells[pieces].slot.getIndex();
    auto range = [&](int32_t index) {
      int64_t &known = tables.k[index];
      known = std::max(known, k);
    };
    if (scaled) {
      // scale_shifted = s * 2^t uses this bias's t, so one scale slot can
      // serve only one bias (findMxuBias wants each load used once).
      auto [entry, fresh] =
          tables.companion.try_emplace(scaleOf->second, piecesIndex);
      if (!fresh && entry->second != piecesIndex)
        return reject(op, "a bias on MXU1 shares its scale with another bias");
      range(scaleOf->second);
    } else {
      range(slots[2].getIndex());
    }

    auto vector = [&](SlotAttr slot) {
      Cell cell = pending(slot);
      cell.layout = VectorLayout::none; // a broadcast column vector, as a tile
      return addCell(cell);
    };
    if (!scaled) {
      FailureOr<unsigned> shifted = binary(op, "mul", z, vector(slots[2]));
      if (failed(shifted))
        return failure();
      z = *shifted;
    }
    FailureOr<Value> zBits = bf16Value(op, z);
    unsigned selector = addCell(pending(slots[0]));
    FailureOr<Value> weight = materialize(op, pieces),
                     activation = materialize(op, selector);
    if (failed(zBits) || failed(weight) || failed(activation))
      return failure();
    int32_t unit = mxuUnit(op);
    Type weightType = atlas::VirtualMXUWeightType::get(context, unit),
         accType = atlas::VirtualMXUAccType::get(context, unit);
    Location loc = op->getLoc();
    Operation *load = make<atlas::VirtualMXULoadWeightOp>(
                          loc, {stateType, weightType}, {state, *weight},
                          {named("unit", unit)})
                          .getOperation();
    Operation *push = make<atlas::VirtualMXULoadAccBF16Op>(
                          loc, {stateType, accType},
                          {load->getResult(0), *zBits}, {named("unit", unit)})
                          .getOperation();
    Operation *accumulate = make<atlas::VirtualMXUAccumulateOp>(
                                loc, {stateType, accType},
                                {push->getResult(0), *activation,
                                 load->getResult(1), push->getResult(1)})
                                .getOperation();
    Operation *readout =
        make<atlas::VirtualMXUReadoutBF16Op>(
            loc, {stateType, bf16Type},
            {accumulate->getResult(0), accumulate->getResult(1)})
            .getOperation();
    state = readout->getResult(0);
    unsigned sum = addCell(ready(readout->getResult(1)));
    FailureOr<unsigned> out = binary(op, "mul", sum, vector(slots[1]));
    if (failed(out))
      return failure();
    tiles[result] =
        single(*out, mlir::cast<RankedTensorType>(result.getType()).getRank());
    return success();
  }

  // -----------------------------------------------------------------------------------------------
  // the walk
  LogicalResult visit(Operation *op) {
    if (isa<ReturnOp, tensor::EmptyOp>(op))
      return success();
    // Every compute tile is BF16 (or an FP8 matmul operand); only the host
    // boundary keeps other float types.
    if (!isa<LoadOp, StoreOp, arith::ExtFOp, arith::TruncFOp, FpToFpOp,
             arith::BitcastOp>(op))
      for (Type type : op->getResultTypes())
        if (auto tensor = dyn_cast<RankedTensorType>(type))
          if (isa<FloatType>(tensor.getElementType()) &&
              !tensor.getElementType().isBF16() &&
              !isa<Float8E4M3FNType>(tensor.getElementType()))
            return reject(op, "compute must be BF16 or FP8 (legalize-dtypes "
                              "types every compute value)");
    if (auto constantOp = dyn_cast<arith::ConstantOp>(op))
      return constant(constantOp);
    if (auto loadOp = dyn_cast<LoadOp>(op))
      return load(loadOp);
    if (auto storeOp = dyn_cast<StoreOp>(op))
      return store(storeOp);
    if (isa<arith::ExtFOp, arith::TruncFOp, FpToFpOp, arith::BitcastOp>(op))
      return cast(op, op->getOperand(0), op->getResult(0));
    if (isAddressValue(op))
      return success();
    if (auto packOp = dyn_cast<linalg::PackOp>(op))
      return pack(packOp);
    if (auto unpackOp = dyn_cast<linalg::UnPackOp>(op))
      return unpack(unpackOp);
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op))
      return extractSlice(slice);
    if (auto slice = dyn_cast<tensor::InsertSliceOp>(op))
      return insertSlice(slice);
    if (auto reshapeOp = dyn_cast<tensor::CollapseShapeOp>(op))
      return reshape(op, reshapeOp.getSrc(), reshapeOp.getResult());
    if (auto reshapeOp = dyn_cast<tensor::ExpandShapeOp>(op))
      return reshape(op, reshapeOp.getSrc(), reshapeOp.getResult());
    if (auto fillOp = dyn_cast<linalg::FillOp>(op))
      return fill(fillOp);
    if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
      return generic(genericOp);
    if (auto matmulOp = dyn_cast<linalg::MatmulOp>(op))
      return matmul(matmulOp);
    if (auto broadcastOp = dyn_cast<linalg::BroadcastOp>(op))
      return broadcast(broadcastOp);
    if (auto transposeOp = dyn_cast<linalg::TransposeOp>(op))
      return transpose(transposeOp);
    if (isa<linalg::AddOp>(op))
      return elementwise(op, Fn::Add, mlir::cast<linalg::AddOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::SubOp>(op))
      return elementwise(op, Fn::Sub, mlir::cast<linalg::SubOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::MulOp>(op))
      return elementwise(op, Fn::Mul, mlir::cast<linalg::MulOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::DivOp>(op))
      return elementwise(op, Fn::Div, mlir::cast<linalg::DivOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::MaxOp>(op))
      return elementwise(op, Fn::Max, mlir::cast<linalg::MaxOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::MinOp>(op))
      return elementwise(op, Fn::Min, mlir::cast<linalg::MinOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::ReciprocalOp>(op))
      return elementwise(op, Fn::Recip,
                         mlir::cast<linalg::ReciprocalOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::ExpOp>(op))
      return elementwise(op, Fn::Exp, mlir::cast<linalg::ExpOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::SqrtOp>(op))
      return elementwise(op, Fn::Sqrt, mlir::cast<linalg::SqrtOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::RsqrtOp>(op))
      return elementwise(op, Fn::Rsqrt, mlir::cast<linalg::RsqrtOp>(op).getInputs(),
                         op->getResult(0));
    if (isa<linalg::TanhOp>(op))
      return elementwise(op, Fn::Tanh, mlir::cast<linalg::TanhOp>(op).getInputs(),
                         op->getResult(0));
    return reject(op, "pass 7 has no Atlas lowering for this operation");
  }

  // Refuses the kept walk's first loop that needs too many address registers.
  // A walk that planPanel then discards is not checked: the panel can take the
  // streams out of the window.
  LogicalResult enforceBudget() {
    if (!overBudget)
      return success();
    return reject(overBudget->first,
                  "keep_k_loop: the loop needs " + Twine(overBudget->second) +
                      " address registers (K32 steps per iteration x operand "
                      "tiles) and atlas-mlir has " +
                      Twine(kMaxLoopAddresses) +
                      "; set panel_dram_base, or use BK=32 or a smaller "
                      "block");
  }

  FailureOr<func::FuncOp> run() {
    if (source.isExternal() || !source.getBody().hasOneBlock() ||
        source.getFunctionType().getNumResults() != 0) {
      (void)reject(source,
                   "pass 7 needs one defined, single-block, void tt.func");
      return failure();
    }
    if (keepKLoop)
      plan = planKLoops(source.getBody().front());
    auto function =
        func::FuncOp::create(builder, source.getLoc(), source.getName(),
                             FunctionType::get(context, {}, {stateType}));
    builder.setInsertionPointToStart(function.addEntryBlock());
    state = make<atlas::VirtualStartOp>(source.getLoc(), {stateType}, {})
                .getResult();
    for (Operation &op : source.getBody().front()) {
      if (failed(visit(&op))) {
        function.erase();
        return failure();
      }
    }
    func::ReturnOp::create(builder, source.getLoc(), state);
    if (words > static_cast<unsigned>(ttatlas::target::kProgramWords)) {
      (void)reject(
          source,
          "kernel too large for the pinned instruction memory: at least " +
              Twine(words) + " words of " +
              Twine(ttatlas::target::kProgramWords) +
              "; fewer or smaller tiles");
      function.erase();
      return failure();
    }
    return function;
  }
};

} // namespace

FailureOr<func::FuncOp> emitAtlasFunction(FuncOp source, SlotTables &tables,
                                          bool keepKLoop) {
  ModuleOp module = source->getParentOfType<ModuleOp>();
  Emitter first(source, tables, keepKLoop, nullptr);
  FailureOr<func::FuncOp> function = first.run();
  std::optional<int64_t> base = panelDramBase(module);
  if (succeeded(function) && keepKLoop && base && !first.loopStreams.empty()) {
    FailureOr<PanelPlan> plan = first.planPanel(*base);
    if (failed(plan)) {
      function->erase();
      return failure();
    }
    if (!plan->offset.empty()) {
      function->erase();
      tables = SlotTables();
      Emitter second(source, tables, keepKLoop, &*plan);
      function = second.run();
      if (succeeded(function) && failed(second.enforceBudget())) {
        function->erase();
        return failure();
      }
      if (succeeded(function)) {
        second.commitRules(module);
        tables.panel = std::move(*plan);
      }
      return function;
    }
  }
  if (succeeded(function) && failed(first.enforceBudget())) {
    function->erase();
    return failure();
  }
  if (succeeded(function))
    first.commitRules(module);
  return function;
}

} // namespace mlir::triton
