// Pass 6: one slot per memory tile. After pass 4 the memory boundary is a
// linalg.pack of each tt.load and a linalg.unpack of each stored value, and
// each tile of them is one op (PackTiles.h). This pass reads the pointer
// math, mask and `other` of the tt.load / tt.store with the shared lane
// evaluator and puts a #ttatlas.slot on every tile op; clamp constants get
// constant slots; a kernel with no compute gets its slot on the tt.load and
// tt.store themselves.
//
// Bias on MXU1 (bias_on_mxu, tags ttatlas.bias_route from pass 2): the loaded
// bias and scale vectors that a tagged add and multiply read get the roles the
// packer derives their tiles for (bias_pieces_fp8, scale_shifted_bf16), and
// the tagged add carries its extra slots: the selector tile, the unshift
// vector and, with no scale, the shift vector.
//
// Program IDs: a kernel compiles once for every grid cell, and its slots move
// with the cell. Program IDs may reach only addresses and masks, through ops
// that keep them affine (checkProgramIdUses), so evaluating a pointer at cell
// (0, 0, 0) and at the three unit cells gives its offset's coefficients
// exactly. A mask with program IDs must be compares joined by and, each one
// bound along one axis; its bounds are the slot's valid fields, which the host
// clamps to the tile per cell.
#include "triton-atlas/Conversion/TritonToAtlasVirtual/LaneValues.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/PackTiles.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h"
#include "triton-atlas/Conversion/TritonToAtlasVirtual/VectorLayouts.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "triton-atlas/Target/AtlasTarget.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>

namespace mlir::triton {

#define GEN_PASS_DEF_ASSIGNSLOTS
#include "triton-atlas/Conversion/TritonToAtlasVirtual/Passes.h.inc"

namespace {

using ttatlas::SlotAttr;
using ttatlas::SlotKind;
using ttatlas::SlotRole;
using ttatlas::VectorLayout;
constexpr int64_t kTile = ttatlas::target::kTileSize;

// An integer that moves with the program IDs (x, y, z):
// c0 + pid[0] * x + pid[1] * y + pid[2] * z.
struct Affine {
  int64_t c0 = 0;
  std::array<int64_t, 3> pid{};
  bool moves() const {
    return llvm::any_of(pid, [](int64_t c) { return c != 0; });
  }
  Affine plus(int64_t k) const { return {c0 + k, pid}; }
  Affine negated() const { return {-c0, {-pid[0], -pid[1], -pid[2]}}; }
};

// Cell (0, 0, 0), and the cell where program ID `axis` is 1 and the others 0.
constexpr std::array<int64_t, 3> kCell0{0, 0, 0};
std::array<int64_t, 3> unitCell(int axis) {
  std::array<int64_t, 3> cell{};
  cell[axis] = 1;
  return cell;
}

// What one tt.load or tt.store says about memory.
struct Access {
  Operation *op;
  BlockArgument arg;
  SmallVector<int64_t> shape;   // the block: [rows, cols] or [lanes]
  int64_t offset;               // flat element offset of lane 0
  int64_t rowStride, colStride; // a vector's lane stride is rowStride
  LaneBox valid;                // the mask's box (the block when unmasked)
  FloatAttr other;              // the masked lanes' value, if the load has one
  Type hostDtype;
  std::array<int64_t, 3> offsetPid{}; // offset's program ID coefficients
  // With program IDs in the mask: its bound per axis, unclamped (valid is
  // their clamp at cell 0).
  SmallVector<Affine> validLo, validHi;
  bool vector() const { return shape.size() == 1; }
  bool validMoves() const {
    return llvm::any_of(validLo, [](const Affine &a) { return a.moves(); }) ||
           llvm::any_of(validHi, [](const Affine &a) { return a.moves(); });
  }
};

// One compare of a mask with program IDs, at the shape of the value that uses
// it: lane l is true when `pred` holds for diff[l] + pid . (x, y, z), where
// diff is lhs - rhs at cell (0, 0, 0).
struct Compare {
  arith::CmpIOp op;
  LaneValues diff;
  std::array<int64_t, 3> pid{};
};

int64_t laneCount(ArrayRef<int64_t> shape) {
  int64_t count = 1;
  for (int64_t dim : shape)
    count *= dim;
  return count;
}

// `lanes` carried through `op`, a tt.splat, tt.expand_dims or tt.broadcast of
// them, to `shape`: a broadcast repeats each source axis of size 1.
LaneValues follow(Operation *op, const LaneValues &lanes,
                  ArrayRef<int64_t> shape) {
  LaneValues out{SmallVector<int64_t>(shape), {}};
  int64_t count = laneCount(shape);
  if (isa<ExpandDimsOp>(op)) {
    out.values = lanes.values;
    return out;
  }
  if (lanes.values.size() == 1) {
    out.values.assign(count, lanes.values[0]);
    return out;
  }
  for (int64_t lane = 0; lane < count; ++lane) {
    int64_t source = 0, rest = lane, stride = 1;
    for (int d = shape.size() - 1; d >= 0; --d) {
      int64_t index = rest % shape[d];
      rest /= shape[d];
      if (lanes.shape[d] != 1)
        source += index * stride;
      stride *= lanes.shape[d];
    }
    out.values.push_back(lanes.values[source]);
  }
  return out;
}

// The splat value of a constant tensor (a dense splat, or tt.splat of a scalar
// constant), if it is one.
std::optional<APFloat> splatValue(Value value) {
  FloatAttr scalar;
  if (auto splat = value.getDefiningOp<SplatOp>())
    value = splat.getSrc();
  if (matchPattern(value, m_Constant(&scalar)))
    return scalar.getValue();
  DenseFPElementsAttr dense;
  if (matchPattern(value, m_Constant(&dense)) && dense.isSplat())
    return dense.getSplatValue<APFloat>();
  return std::nullopt;
}

bool dependsOnProgramId(Value value) {
  SetVector<Operation *> slice;
  (void)getBackwardSlice(value, &slice);
  if (Operation *def = value.getDefiningOp())
    slice.insert(def);
  return llvm::any_of(slice, [](Operation *op) {
    return isa<GetProgramIdOp, GetNumProgramsOp>(op);
  });
}

// The tt.load behind a value, looking through float casts and the bitcast of a
// uint8 tl.dot_scaled operand or scale.
Operation *sourceBehindCasts(Value value) {
  Operation *op = value.getDefiningOp();
  while (op && isa<arith::ExtFOp, arith::TruncFOp, arith::BitcastOp>(op))
    op = op->getOperand(0).getDefiningOp();
  return op;
}

// The type the host buffer holds, as the packer reads it: the pointee of the
// load's pointer, except behind an arith.bitcast, which gives the type the
// uint8 codes are read as (E4M3 for a tl.dot_scaled operand, E8M0 for a scale;
// both are one byte, so the offsets and strides need no change).
Type hostTypeBehind(Value value, Type pointee) {
  for (Operation *op = value.getDefiningOp(); op;
       op = op->getOperand(0).getDefiningOp())
    if (auto bitcast = dyn_cast<arith::BitcastOp>(op))
      return getElementTypeOrSelf(bitcast.getType());
    else if (!isa<arith::ExtFOp, arith::TruncFOp>(op))
      break;
  return pointee;
}

struct Assigner {
  explicit Assigner(FuncOp func) : func(func) {}
  FuncOp func;
  int32_t nextInput = 0, nextOutput = 0;
  DenseMap<Attribute, int32_t> inputIndex; // slot with index 0 -> its index
  DenseMap<Operation *, Access> accesses;
  VectorLayouts layouts;
  SmallVector<linalg::PackOp> extraPacks; // clones made by splitByLayout

  // The bias on MXU1: the role each loaded vector's pack takes, and the tagged
  // adds with the vector tile they read.
  struct RouteTile {
    linalg::PackOp pack;
    int64_t row;
  };
  struct RouteAdd {
    linalg::GenericOp op;
    RouteTile bias;
    bool scaled;
  };
  DenseMap<Operation *, SlotRole> routeRoles;
  SmallVector<RouteAdd> routeAdds;

  bool reject(Operation *op, const Twine &reason) {
    ttatlas::emitUnsupported(op, reason);
    return false;
  }

  // ---- program IDs -------------------------------------------------------

  // Program IDs reach only memory: a pointer through add, subtract, multiply
  // by a value free of program IDs, sign extension, splat, broadcast,
  // expand_dims and addptr; a mask also through compares joined by and. Every
  // address and compare operand is then affine in them, so pass 6 can evaluate
  // instead of reasoning symbolically. Pass 1 has already kept them out of
  // compute and out of divide and remainder.
  bool checkProgramIdUses(Operation *op, DenseSet<Operation *> &seen) {
    if (!seen.insert(op).second)
      return true;
    for (OpOperand &use : op->getUses()) {
      Operation *user = use.getOwner();
      Value operand = use.get();
      // A compare's result is a mask lane, not a number: widened and added to
      // an address it would be a step, not a line.
      if (getElementTypeOrSelf(operand.getType()).isInteger(1) &&
          !isa<arith::AndIOp, SplatOp, BroadcastOp, ExpandDimsOp, LoadOp,
               StoreOp>(user))
        return reject(user, "a compare of a program ID may reach only a load "
                            "or store mask");
      if (auto load = dyn_cast<LoadOp>(user)) {
        if (operand != load.getPtr() && operand != load.getMask())
          return reject(user, "a program ID reaches a load other than through "
                              "its pointer or mask");
        continue;
      }
      if (auto store = dyn_cast<StoreOp>(user)) {
        if (operand != store.getPtr() && operand != store.getMask())
          return reject(user, "a program ID reaches a store other than "
                              "through its pointer or mask");
        continue;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(user)) {
        Value other = mul.getLhs() == operand ? mul.getRhs() : mul.getLhs();
        if (mul.getLhs() == mul.getRhs() || dependsOnProgramId(other))
          return reject(user, "a product of program IDs is not affine in them");
      } else if (auto andi = dyn_cast<arith::AndIOp>(user)) {
        if (!getElementTypeOrSelf(andi.getType()).isInteger(1))
          return reject(user, "a bitwise and of a program ID is not affine "
                              "in it");
      } else if (!isa<arith::AddIOp, arith::SubIOp, arith::ExtSIOp,
                      arith::IndexCastOp, arith::CmpIOp, SplatOp, BroadcastOp,
                      ExpandDimsOp, AddPtrOp>(user)) {
        // Unsigned extension and truncation are left out: on a negative or
        // wide value they are not affine.
        return reject(user,
                      "a program ID reaches " + user->getName().getStringRef() +
                          ", which does not keep it affine (allowed: add, "
                          "subtract, multiply by a constant, sign extension, "
                          "splat, broadcast, expand_dims, addptr, and compares "
                          "joined by and in a mask)");
      }
      if (!checkProgramIdUses(user, seen))
        return false;
    }
    return true;
  }

  // The coefficients of the program IDs in a pointer's offsets, which must be
  // the same in every lane. `offsets` are the lanes at cell (0, 0, 0).
  bool offsetCoefficients(Operation *op, Value ptr, ArrayRef<int64_t> offsets,
                          std::array<int64_t, 3> &pid) {
    for (int axis = 0; axis < 3; ++axis) {
      std::optional<PointerLanes> moved = evaluatePointer(ptr, unitCell(axis));
      if (!moved)
        return reject(op, "cannot evaluate the pointer at another grid cell");
      ArrayRef<int64_t> lanes = moved->offsets.values;
      pid[axis] = lanes[0] - offsets[0];
      for (size_t lane = 0; lane < lanes.size(); ++lane)
        if (lanes[lane] - offsets[lane] != pid[axis])
          return reject(op, "the program ID term of the pointer differs "
                            "between lanes");
    }
    return true;
  }

  // The compares `value` joins with and, carried to `value`'s shape.
  bool collectCompares(Operation *at, Value value,
                       SmallVectorImpl<Compare> &out) {
    Operation *def = value.getDefiningOp();
    SmallVector<int64_t> shape;
    if (auto type = dyn_cast<RankedTensorType>(value.getType()))
      shape.assign(type.getShape().begin(), type.getShape().end());
    if (auto andi = dyn_cast_or_null<arith::AndIOp>(def))
      return collectCompares(at, andi.getLhs(), out) &&
             collectCompares(at, andi.getRhs(), out);
    if (isa_and_nonnull<SplatOp, ExpandDimsOp, BroadcastOp>(def)) {
      size_t first = out.size();
      if (!collectCompares(at, def->getOperand(0), out))
        return false;
      for (Compare &compare : llvm::drop_begin(out, first))
        compare.diff = follow(def, compare.diff, shape);
      return true;
    }
    auto cmp = dyn_cast_or_null<arith::CmpIOp>(def);
    if (!cmp)
      return reject(def ? def : at, "a mask with program IDs must be "
                                    "compares joined by and");
    auto diffAt = [&](std::array<int64_t, 3> cell)
        -> std::optional<SmallVector<int64_t>> {
      std::optional<LaneValues> lhs = evaluateLanes(cmp.getLhs(), cell);
      std::optional<LaneValues> rhs = evaluateLanes(cmp.getRhs(), cell);
      if (!lhs || !rhs || lhs->values.size() != rhs->values.size())
        return std::nullopt;
      SmallVector<int64_t> diff;
      for (auto [l, r] : llvm::zip(lhs->values, rhs->values))
        diff.push_back(l - r);
      return diff;
    };
    std::optional<SmallVector<int64_t>> diff = diffAt(kCell0);
    if (!diff)
      return reject(cmp, "a mask compare of values not known at compile "
                         "time");
    Compare compare{cmp, LaneValues{shape, *diff}, {}};
    for (int axis = 0; axis < 3; ++axis) {
      std::optional<SmallVector<int64_t>> moved = diffAt(unitCell(axis));
      if (!moved)
        return reject(cmp, "cannot evaluate a mask compare at another grid "
                           "cell");
      compare.pid[axis] = (*moved)[0] - (*diff)[0];
      for (size_t lane = 0; lane < diff->size(); ++lane)
        if ((*moved)[lane] - (*diff)[lane] != compare.pid[axis])
          return reject(cmp, "the program ID term of a mask compare differs "
                             "between lanes");
    }
    out.push_back(std::move(compare));
    return true;
  }

  // The bounds of a mask with program IDs, per axis of the block, into
  // access.validLo / validHi. Each compare must be `lane index + e < 0` (or
  // <=, >, >=, and with the index negated) along one axis, where e is affine
  // in the program IDs: a bound -e (+1) on that axis. One side of one axis
  // takes at most one moving bound (the host can't take a min of two).
  bool maskBounds(Operation *op, Value mask, Access &access) {
    SmallVector<Compare> compares;
    if (!collectCompares(op, mask, compares))
      return false;
    unsigned rank = access.shape.size();
    access.validLo.assign(rank, Affine{});
    access.validHi.clear();
    for (int64_t dim : access.shape)
      access.validHi.push_back(Affine{dim, {}});
    SmallVector<bool> loSet(rank, false), hiSet(rank, false);
    for (Compare &compare : compares) {
      ArrayRef<int64_t> diff = compare.diff.values;
      SmallVector<int64_t> slope(rank, 0), stride(rank, 1);
      for (int d = rank - 2; d >= 0; --d)
        stride[d] = stride[d + 1] * access.shape[d + 1];
      for (unsigned d = 0; d < rank; ++d)
        if (access.shape[d] > 1)
          slope[d] = diff[stride[d]] - diff[0];
      for (int64_t lane = 0; lane < int64_t(diff.size()); ++lane) {
        int64_t expected = diff[0];
        for (unsigned d = 0; d < rank; ++d)
          expected += slope[d] * (lane / stride[d] % access.shape[d]);
        if (diff[lane] != expected)
          return reject(compare.op, "a mask compare that is not one bound "
                                    "along one axis of the block");
      }
      SmallVector<unsigned> axes;
      for (unsigned d = 0; d < rank; ++d)
        if (slope[d] != 0)
          axes.push_back(d);
      if (axes.size() != 1 || std::abs(slope[axes[0]]) != 1)
        return reject(compare.op, "a mask compare that is not one bound "
                                  "along one axis of the block");
      unsigned axis = axes[0];
      Affine e{diff[0], compare.pid};
      bool up = slope[axis] == 1, lo;
      Affine bound;
      using P = arith::CmpIPredicate;
      switch (compare.op.getPredicate()) {
      case P::slt:
        lo = !up, bound = up ? e.negated() : e.plus(1);
        break;
      case P::sle:
        lo = !up, bound = up ? e.negated().plus(1) : e;
        break;
      case P::sgt:
        lo = up, bound = up ? e.negated().plus(1) : e;
        break;
      case P::sge:
        lo = up, bound = up ? e.negated() : e.plus(1);
        break;
      default:
        return reject(compare.op, "a mask with program IDs takes signed "
                                  "less or greater compares only");
      }
      Affine &side = lo ? access.validLo[axis] : access.validHi[axis];
      bool &set = lo ? loSet[axis] : hiSet[axis];
      if (set && (side.moves() || bound.moves()))
        return reject(compare.op, "two bounds on one side of an axis in a "
                                  "mask with program IDs");
      if (set)
        side.c0 =
            lo ? std::max(side.c0, bound.c0) : std::min(side.c0, bound.c0);
      else
        side = bound;
      set = true;
    }
    // At cell (0, 0, 0) the clamped bounds are the mask's box.
    bool empty = false;
    for (unsigned d = 0; d < rank; ++d)
      empty |= std::clamp<int64_t>(access.validLo[d].c0, 0, access.shape[d]) >=
               std::clamp<int64_t>(access.validHi[d].c0, 0, access.shape[d]);
    for (unsigned d = 0; d < rank && !empty; ++d)
      if (std::clamp<int64_t>(access.validLo[d].c0, 0, access.shape[d]) !=
              access.valid.lo[d] ||
          std::clamp<int64_t>(access.validHi[d].c0, 0, access.shape[d]) !=
              access.valid.hi[d])
        return reject(op, "a mask whose bounds disagree with its lanes");
    return true;
  }

  // ---- memory facts ------------------------------------------------------

  std::optional<Access> analyze(Operation *op) {
    auto load = dyn_cast<LoadOp>(op);
    auto store = dyn_cast<StoreOp>(op);
    Value ptr = load ? load.getPtr() : store.getPtr();
    Value mask = load ? load.getMask() : store.getMask();
    if (load && load.getIsVolatile())
      return reject(op, "volatile loads cannot be represented by an input "
                        "slot"),
             std::nullopt;
    auto type = dyn_cast<RankedTensorType>(ptr.getType());
    if (!type || type.getRank() < 1 || type.getRank() > 2 ||
        !type.hasStaticShape() || !isa<PointerType>(type.getElementType()))
      return reject(op, "expected a tensor of pointers of rank 1 or 2 "
                        "(tensor and block pointers are unsupported)"),
             std::nullopt;
    Access access{
        op, {}, SmallVector<int64_t>(type.getShape()),
        0,  0,  0,
        {}, {}, cast<PointerType>(type.getElementType()).getPointeeType()};
    int64_t lanes = type.getNumElements();
    if (lanes > kMaxEvaluatedLanes)
      return reject(op, "a block of more than 65536 lanes (256x256) is over "
                        "the evaluator's limit"),
             std::nullopt;
    std::optional<PointerLanes> pointer = evaluatePointer(ptr, kCell0);
    if (!pointer)
      return reject(op, "cannot prove a pointer that is a kernel argument "
                        "plus compile-time offsets"),
             std::nullopt;
    access.arg = pointer->base;
    ArrayRef<int64_t> offsets = pointer->offsets.values;
    access.offset = offsets[0];
    if (dependsOnProgramId(ptr) &&
        !offsetCoefficients(op, ptr, offsets, access.offsetPid))
      return std::nullopt;
    if (access.vector()) {
      access.colStride = 1;
      access.rowStride = lanes > 1 ? offsets[1] - offsets[0] : 1;
    } else {
      int64_t rows = type.getDimSize(0), cols = type.getDimSize(1);
      access.colStride = cols > 1 ? offsets[1] - offsets[0] : 1;
      access.rowStride =
          rows > 1 ? offsets[cols] - offsets[0] : access.colStride * cols;
    }
    for (int64_t lane = 0; lane < lanes; ++lane) {
      int64_t row = access.vector() ? 0 : lane / access.shape[1];
      int64_t col = access.vector() ? lane : lane % access.shape[1];
      int64_t stride = access.vector() ? access.rowStride : access.colStride;
      if (offsets[lane] !=
          access.offset + row * access.rowStride + col * stride)
        return reject(op, "a non-constant stride: the tile is not an affine "
                          "gather"),
               std::nullopt;
    }
    if (access.rowStride < 0 || access.colStride < 0)
      return reject(op, "a negative stride: the packer reads tiles forward "
                        "from the argument"),
             std::nullopt;
    if (mask) {
      std::optional<LaneBox> box = maskBox(mask, kCell0);
      if (!box)
        return reject(op, "a mask that is not one compile-time rectangle"),
               std::nullopt;
      access.valid = *box;
      if (dependsOnProgramId(mask) && !maskBounds(op, mask, access))
        return std::nullopt;
    } else {
      access.valid.lo.assign(access.shape.size(), 0);
      access.valid.hi.assign(access.shape.begin(), access.shape.end());
    }
    if (load && mask && load.getOther()) {
      std::optional<APFloat> other = splatValue(load.getOther());
      auto element = dyn_cast<FloatType>(access.hostDtype);
      if (!other || !element)
        return reject(op, "a masked load's other must be a constant"),
               std::nullopt;
      if (isa<Float8E4M3FNType>(element) &&
          (other->isInfinity() || other->isNaN()))
        return reject(op, "an FP8 slot cannot hold a non-finite other"),
               std::nullopt;
      bool lost;
      APFloat converted = *other;
      converted.convert(element.getFloatSemantics(),
                        APFloat::rmNearestTiesToEven, &lost);
      access.other = FloatAttr::get(element, converted);
    }
    return access;
  }

  // Memory dependences: stores must not overlap, and a load must not read what
  // an earlier store wrote. Footprints are the valid lanes' flat offsets.
  bool checkDependences(ArrayRef<Operation *> memoryOps) {
    DenseMap<unsigned, DenseSet<int64_t>> written;
    for (Operation *op : memoryOps) {
      const Access &access = accesses.at(op);
      auto ptr = isa<LoadOp>(op) ? cast<LoadOp>(op).getPtr()
                                 : cast<StoreOp>(op).getPtr();
      DenseSet<int64_t> footprint;
      int64_t lanes = cast<RankedTensorType>(ptr.getType()).getNumElements();
      int64_t cols = access.vector() ? lanes : access.shape[1];
      for (int64_t lane = 0; lane < lanes; ++lane) {
        int64_t row = access.vector() ? 0 : lane / cols,
                col = access.vector() ? lane : lane % cols;
        bool in = access.vector()
                      ? col >= access.valid.lo[0] && col < access.valid.hi[0]
                      : row >= access.valid.lo[0] && row < access.valid.hi[0] &&
                            col >= access.valid.lo[1] &&
                            col < access.valid.hi[1];
        if (!in)
          continue;
        int64_t stride = access.vector() ? access.rowStride : access.colStride;
        if (!footprint
                 .insert(access.offset + row * access.rowStride + col * stride)
                 .second &&
            isa<StoreOp>(op))
          return reject(op, "overlapping store footprints");
      }
      DenseSet<int64_t> &stored = written[access.arg.getArgNumber()];
      for (int64_t offset : footprint)
        if (stored.contains(offset))
          return reject(op, isa<StoreOp>(op)
                                ? "overlapping store footprints"
                                : "a load reads what an earlier store wrote");
      if (isa<StoreOp>(op))
        stored.insert(footprint.begin(), footprint.end());
    }
    return true;
  }

  // ---- slots -------------------------------------------------------------

  // The slot of tile (row, col) of a packed access. `tile` is the tile's own
  // dtype, `transposed` whether the pack turns the tile.
  SlotAttr memorySlot(Operation *at, const Access &access, int64_t row,
                      int64_t col, SlotRole role, VectorLayout layout,
                      bool transposed, Type tileDtype) {
    SmallVector<int64_t> block, valid, validPid;
    int64_t offset;
    auto clip = [&](int64_t lo, int64_t hi, int64_t origin, int64_t extent,
                    int64_t &outLo, int64_t &outHi) {
      outLo = std::max(lo, origin) - origin;
      outHi = std::min(hi, origin + extent) - origin;
      if (outHi <= outLo)
        outLo = outHi = 0;
    };
    if (access.vector()) {
      int64_t origin = row * kTile;
      int64_t extent = std::min(kTile, access.shape[0] - origin);
      int64_t lo, hi;
      clip(access.valid.lo[0], access.valid.hi[0], origin, extent, lo, hi);
      // A vector's lanes run along dim 0 of block and valid.
      block = {0, 0, extent, 1};
      valid = lo == hi ? SmallVector<int64_t>{0, 0, 0, 0}
                       : SmallVector<int64_t>{lo, 0, hi, 1};
      offset = access.offset + origin * access.rowStride;
      if (access.validMoves()) {
        // Unclamped and tile-local; the host clamps per cell.
        const Affine &lo = access.validLo[0], &hi = access.validHi[0];
        valid = {lo.c0 - origin, 0, hi.c0 - origin, 1};
        validPid = {lo.pid[0], lo.pid[1], lo.pid[2], 0, 0, 0,
                    hi.pid[0], hi.pid[1], hi.pid[2], 0, 0, 0};
      }
    } else {
      int64_t r0 = row * kTile, c0 = col * kTile;
      int64_t rows = std::min(kTile, access.shape[0] - r0);
      int64_t cols = std::min(kTile, access.shape[1] - c0);
      int64_t rlo, rhi, clo, chi;
      clip(access.valid.lo[0], access.valid.hi[0], r0, rows, rlo, rhi);
      clip(access.valid.lo[1], access.valid.hi[1], c0, cols, clo, chi);
      block = {0, 0, rows, cols};
      valid = (rlo == rhi || clo == chi)
                  ? SmallVector<int64_t>{0, 0, 0, 0}
                  : SmallVector<int64_t>{rlo, clo, rhi, chi};
      offset = access.offset + r0 * access.rowStride + c0 * access.colStride;
      if (access.validMoves()) {
        valid = {access.validLo[0].c0 - r0, access.validLo[1].c0 - c0,
                 access.validHi[0].c0 - r0, access.validHi[1].c0 - c0};
        for (const Affine *field : {&access.validLo[0], &access.validLo[1],
                                    &access.validHi[0], &access.validHi[1]})
          validPid.append(field->pid.begin(), field->pid.end());
      }
    }
    SmallVector<int64_t> offsetPid;
    if (llvm::any_of(access.offsetPid, [](int64_t c) { return c != 0; }))
      offsetPid.assign(access.offsetPid.begin(), access.offsetPid.end());
    if (offset < 0) {
      reject(at, "a tile whose first element is before the argument");
      return {};
    }
    auto emitError = [&]() { return at->emitError(); };
    return SlotAttr::getChecked(
        llvm::function_ref<InFlightDiagnostic()>(emitError), at->getContext(),
        int32_t(0), SlotKind::memory, int32_t(access.arg.getArgNumber()), role,
        offset, access.rowStride, access.colStride, ArrayRef<int64_t>(block),
        ArrayRef<int64_t>(valid), ArrayRef<int64_t>(offsetPid),
        ArrayRef<int64_t>(validPid), access.other, DenseIntElementsAttr(),
        layout, transposed, access.hostDtype, tileDtype);
  }

  // Numbers a slot: identical input slots (one tile read the same way twice)
  // share an index, an output is always new.
  SlotAttr number(SlotAttr slot, bool input) {
    auto withIndex = [&](int32_t index) {
      return SlotAttr::get(
          slot.getContext(), index, slot.getKind(), slot.getArg(),
          slot.getRole(), slot.getOffset(), slot.getRowStride(),
          slot.getColStride(), slot.getBlock(), slot.getValid(),
          slot.getOffsetPid(), slot.getValidPid(), slot.getOther(),
          slot.getPattern(), slot.getVectorLayout(), slot.getTransposed(),
          slot.getHostDtype(), slot.getTileDtype());
    };
    if (!input)
      return withIndex(nextOutput++);
    auto [it, inserted] = inputIndex.try_emplace(slot, nextInput);
    if (inserted)
      ++nextInput;
    return withIndex(it->second);
  }

  // ---- roles ---------------------------------------------------------------

  // Whether a pack or unpack turns each tile (inner_dims_pos [1, 0]).
  template <typename PackOrUnpack> static bool turnsTiles(PackOrUnpack op) {
    return op.getInnerDimsPos().size() == 2 && op.getInnerDimsPos()[0] == 1;
  }

  // The accumulator (DPS init) of a contraction is pushed as the BF16 seed of
  // the chain, so a loaded, plain (not vector, not transposed) BF16 tile read
  // that way is an ordinary BF16 tile input, with no activation or weight role.
  static bool isAccumulatorUse(OpOperand &use, bool vector, bool transposed,
                               Type tileDtype) {
    auto generic = dyn_cast<linalg::GenericOp>(use.getOwner());
    return generic && linalg::isaContractionOpInterface(generic) &&
           generic.isDpsInit(&use) && !vector && !transposed &&
           tileDtype.isBF16();
  }

  // What a tile that a pack yields is for, from the contraction that reads it
  // (operand 0 an activation, operand 1 a weight, host NK or KN from the maps
  // and the pack's transpose); any other FP8 reader is rejected.
  std::optional<SlotRole> inputRole(Operation *tileOp, bool vector,
                                    bool transposed, Type tileDtype,
                                    Type hostDtype) {
    std::optional<SlotRole> role;
    auto note = [&](SlotRole next) {
      if (role && *role != next)
        return false;
      role = next;
      return true;
    };
    for (OpOperand &use : tileOp->getResult(0).getUses()) {
      auto generic = dyn_cast<linalg::GenericOp>(use.getOwner());
      if (!generic || !linalg::isaContractionOpInterface(generic))
        continue;
      if (isAccumulatorUse(use, vector, transposed, tileDtype))
        continue;
      if (use.getOperandNumber() == 0) {
        if (!note(SlotRole::activation_fp8))
          return std::nullopt;
        continue;
      }
      // The device tile of B is [n][k] or [k][n]; the host tile is that or its
      // transpose.
      auto dims = linalg::inferContractionDims(generic);
      if (failed(dims) || use.getOperandNumber() != 1)
        return std::nullopt;
      AffineMap map = generic.getMatchingIndexingMap(&use);
      auto isK = [&](AffineExpr expr) {
        auto dim = dyn_cast<AffineDimExpr>(expr);
        return dim && llvm::is_contained(dims->k, dim.getPosition());
      };
      bool deviceNK = isK(map.getResult(map.getNumResults() - 1));
      if (!note(deviceNK != transposed ? SlotRole::weight_fp8_nk
                                       : SlotRole::weight_fp8_kn))
        return std::nullopt;
    }
    if (role)
      return role;
    if (isa<Float8E4M3FNType>(tileDtype))
      return std::nullopt;
    if (isa<Float8E8M0FNUType>(hostDtype))
      return SlotRole::scale_bf16;
    return vector ? SlotRole::bias_bf16 : SlotRole::constant_bf16;
  }

  // ---- the bias on MXU1 ----------------------------------------------------

  // The scalar op of a generic that pass 2 tagged with ttatlas.bias_route (the
  // tag stays on the body op: the unit-extent folding of pass 4 drops a
  // generic's own attributes).
  static Operation *routeOp(linalg::GenericOp generic) {
    for (Operation &op : generic.getBody()->without_terminator())
      if (op.hasAttr(ttatlas::kBiasRoute))
        return &op;
    return nullptr;
  }

  // What pass 4 left at grid position (i, j) of a tile grid built by
  // tensor.insert_slice, or null.
  static Value insertedAt(Value grid, int64_t i, int64_t j) {
    while (auto insert = grid.getDefiningOp<tensor::InsertSliceOp>()) {
      ArrayRef<int64_t> at = insert.getStaticOffsets();
      if (at.size() == 4 && at[0] == i && at[1] == j)
        return insert.getSource();
      grid = insert.getDest();
    }
    return {};
  }

  // The tile a value is, through the grid's extract_slice of its insert_slice.
  static Value gridTile(Value value) {
    auto slice = value.getDefiningOp<tensor::ExtractSliceOp>();
    if (!slice)
      return value;
    ArrayRef<int64_t> at = slice.getStaticOffsets();
    if (at.size() != 4 || ShapedType::isDynamic(at[0]) ||
        ShapedType::isDynamic(at[1]))
      return {};
    return insertedAt(slice.getSource(), at[0], at[1]);
  }

  // The tile of a loaded vector that `value` is a broadcast of.
  static std::optional<RouteTile> routeTileOf(Value value) {
    for (int hop = 0; value && hop < 8; ++hop) {
      Operation *def = value.getDefiningOp();
      if (auto slice = dyn_cast_or_null<tensor::ExtractSliceOp>(def)) {
        ArrayRef<int64_t> at = slice.getStaticOffsets();
        if (auto pack = slice.getSource().getDefiningOp<linalg::PackOp>())
          return at.size() == 2 && !ShapedType::isDynamic(at[0])
                     ? std::optional<RouteTile>(RouteTile{pack, at[0]})
                     : std::nullopt;
        value = gridTile(value);
      } else if (auto collapse =
                     dyn_cast_or_null<tensor::CollapseShapeOp>(def)) {
        // A one-tile grid: the pack's only row.
        auto pack = collapse.getSrc().getDefiningOp<linalg::PackOp>();
        return pack ? std::optional<RouteTile>(RouteTile{pack, 0})
                    : std::nullopt;
      } else if (auto generic = dyn_cast_or_null<linalg::GenericOp>(def)) {
        if (generic.getNumDpsInputs() != 1)
          return std::nullopt;
        value = generic.getDpsInputs()[0];
      } else if (auto broadcast = dyn_cast_or_null<linalg::BroadcastOp>(def)) {
        value = broadcast.getInput();
      } else {
        return std::nullopt;
      }
    }
    return std::nullopt;
  }

  // Finds the tagged adds and multiplies and the packs of the vectors they
  // read, and sets those packs' roles.
  bool collectRoutes() {
    DenseSet<Operation *> scaleGenerics;
    SmallVector<linalg::GenericOp> tagged;
    func.walk([&](linalg::GenericOp generic) {
      if (routeOp(generic))
        tagged.push_back(generic);
    });
    for (linalg::GenericOp generic : tagged) {
      bool add = isa<arith::AddFOp>(routeOp(generic));
      std::optional<RouteTile> tile;
      for (Value input : generic.getDpsInputs())
        if (std::optional<RouteTile> found = routeTileOf(input)) {
          if (tile)
            return reject(generic, "both operands of a bias on MXU1 are "
                                   "loaded vectors");
          tile = found;
        }
      if (!tile)
        return reject(generic, "the bias or scale of a bias on MXU1 is not a "
                               "loaded vector (pass the option "
                               "bias_on_mxu=False to keep the exact add)");
      SlotRole role =
          add ? SlotRole::bias_pieces_fp8 : SlotRole::scale_shifted_bf16;
      auto [it, inserted] = routeRoles.try_emplace(tile->pack, role);
      if (!inserted && it->second != role)
        return reject(generic, "one loaded vector is both the bias and the "
                               "scale of a bias on MXU1");
      if (add)
        routeAdds.push_back({generic, *tile, false});
      else
        scaleGenerics.insert(generic);
    }
    for (RouteAdd &route : routeAdds)
      for (Value input : route.op.getDpsInputs())
        if (Value tile = gridTile(input))
          if (auto producer = tile.getDefiningOp<linalg::GenericOp>())
            route.scaled |= scaleGenerics.contains(producer);
    return true;
  }

  // The selector tile of the bias on MXU1, a constant FP8 slot: the MXU
  // multiplies it with the bias pieces, so every row sums
  // piece[0] * 2^-6 + piece[1] * 2^8 + piece[2] * 2^-6 + piece[3] * 2^8.
  // atlas-hw: E4M3 code 8 is 2^-6 and code 120 is 2^8 (sign 0, exponent field
  // c >> 3, bias 7, no fraction).
  SlotAttr selectorSlot(Operation *at) {
    Builder builder(func.getContext());
    SmallVector<APInt> codes;
    for (int row = 0; row < kTile; ++row)
      for (int col = 0; col < kTile; ++col)
        codes.push_back(APInt(16, col > 3 ? 0 : (col % 2 == 0 ? 8 : 120)));
    auto pattern = DenseIntElementsAttr::get(
        RankedTensorType::get({kTile, kTile}, builder.getIntegerType(16)),
        codes);
    SmallVector<int64_t> box{0, 0, kTile, kTile};
    Type fp8 = Float8E4M3FNType::get(func.getContext());
    auto emitError = [&]() { return at->emitError(); };
    return SlotAttr::getChecked(
        llvm::function_ref<InFlightDiagnostic()>(emitError), func.getContext(),
        int32_t(0), SlotKind::constant, int32_t(0), SlotRole::constant_fp8,
        int64_t(0), int64_t(0), int64_t(0), ArrayRef<int64_t>(box),
        ArrayRef<int64_t>(box), ArrayRef<int64_t>(), ArrayRef<int64_t>(),
        FloatAttr(), pattern, VectorLayout::none, false, fp8, fp8);
  }

  // The tagged add's slots: [selector, unshift] with a scale, [selector,
  // unshift, shift] without.
  bool assignRoutes() {
    for (RouteAdd &route : routeAdds) {
      linalg::PackOp pack = route.bias.pack;
      auto load = dyn_cast_or_null<LoadOp>(sourceBehindCasts(pack.getSource()));
      if (!load)
        return reject(pack, "a pack of something other than a tt.load");
      const Access &access = accesses.at(load);
      Type bf16 = BFloat16Type::get(func.getContext());
      SlotAttr selector = selectorSlot(route.op);
      if (!selector)
        return false;
      SmallVector<Attribute> slots{number(selector, /*input=*/true)};
      SmallVector<SlotRole> roles{SlotRole::bias_unshift_bf16};
      if (!route.scaled)
        roles.push_back(SlotRole::bias_shift_bf16);
      for (SlotRole role : roles) {
        SlotAttr slot = memorySlot(pack, access, route.bias.row, 0, role,
                                   VectorLayout::cols, false, bf16);
        if (!slot)
          return false;
        slots.push_back(number(slot, /*input=*/true));
      }
      setSlots(route.op, slots);
    }
    return true;
  }

  // ---- the passes' walks -----------------------------------------------

  // Sets the slots of a boundary op: one slot per tile in row-major grid
  // order, as an ArrayAttr, or the bare slot for a single tile.
  static void setSlots(Operation *op, ArrayRef<Attribute> slots) {
    if (slots.size() == 1)
      op->setAttr(ttatlas::kSlot, slots.front());
    else
      op->setAttr(ttatlas::kSlot, ArrayAttr::get(op->getContext(), slots));
  }

  // A loaded vector read as rows by some readers and as columns by others
  // needs two slots (the host writes it once per layout). The pack and the
  // tile ops of the readers of each extra layout are cloned; the readers move
  // to the clones, which are returned to be assigned in their turn.
  SmallVector<linalg::PackOp> splitByLayout(linalg::PackOp pack,
                                            ArrayRef<PackTile> tiles) {
    SmallVector<linalg::PackOp> clones;
    std::optional<VectorLayout> first;
    DenseMap<unsigned, linalg::PackOp> cloneOf;
    OpBuilder builder(pack);
    builder.setInsertionPointAfter(pack);
    for (PackTile tile : tiles) {
      DenseMap<unsigned, SmallVector<OpOperand *>> moved;
      for (OpOperand &use : tile.op->getResult(0).getUses()) {
        VectorLayout wanted = layouts.ofUse(use);
        first = first.value_or(wanted);
        if (wanted != *first)
          moved[unsigned(wanted)].push_back(&use);
      }
      for (auto &[layout, uses] : moved) {
        linalg::PackOp &copy = cloneOf[layout];
        if (!copy) {
          copy = cast<linalg::PackOp>(builder.clone(*pack));
          clones.push_back(copy);
        }
        IRMapping mapping;
        mapping.map(pack.getResult(), copy.getResult());
        OpBuilder after(tile.op->getContext());
        after.setInsertionPointAfter(tile.op);
        Operation *tileCopy = after.clone(*tile.op, mapping);
        for (OpOperand *use : uses)
          use->set(tileCopy->getResult(0));
      }
    }
    return clones;
  }

  bool assignInputs(linalg::PackOp pack) {
    auto load = dyn_cast_or_null<LoadOp>(sourceBehindCasts(pack.getSource()));
    if (!load)
      return reject(pack, "a pack of something other than a tt.load");
    Access access = accesses.at(load);
    access.hostDtype = hostTypeBehind(pack.getSource(), access.hostDtype);
    Type tileDtype = pack.getDestType().getElementType();
    if (!tileDtype.isBF16() && !isa<Float8E4M3FNType>(tileDtype))
      return reject(load, "expected BF16 or FP8 E4M3FN tiles");
    bool transposed = turnsTiles(pack);
    std::optional<SmallVector<PackTile>> tiles = inputTiles(pack);
    if (!tiles)
      return false;
    if (access.vector())
      llvm::append_range(extraPacks, splitByLayout(pack, *tiles));
    // The role comes from the readers of the tiles that are read; an unread
    // tile (the grid is padded to the readers' needs) takes the same role.
    std::optional<SlotRole> role;
    VectorLayout layout =
        access.vector() ? VectorLayout::rows : VectorLayout::none;
    bool layoutSet = false;
    for (PackTile tile : *tiles) {
      std::optional<SlotRole> tileRole = inputRole(
          tile.op, access.vector(), transposed, tileDtype, access.hostDtype);
      if (!tileRole || (role && *role != *tileRole))
        return reject(tile.op, "cannot infer a unique activation or weight "
                               "role from the contractions that read this "
                               "tile");
      role = tileRole;
      if (access.vector())
        for (OpOperand &use : tile.op->getResult(0).getUses()) {
          if (!layoutSet)
            layout = layouts.ofUse(use);
          layoutSet = true;
        }
    }
    if (!role)
      role = inputRole(pack, access.vector(), transposed, tileDtype,
                       access.hostDtype);
    if (!role)
      return reject(pack, "cannot infer a role for this load");
    if (auto route = routeRoles.find(pack); route != routeRoles.end()) {
      role = route->second;
      if (*role == SlotRole::bias_pieces_fp8)
        tileDtype = Float8E4M3FNType::get(func.getContext());
    }
    ArrayRef<int64_t> grid = pack.getDestType().getShape();
    int64_t rows = grid[0], cols = access.vector() ? 1 : grid[1];
    SmallVector<Attribute> slots;
    for (int64_t row = 0; row < rows; ++row)
      for (int64_t col = 0; col < cols; ++col) {
        SlotAttr slot = memorySlot(pack, access, row, col, *role, layout,
                                   transposed, tileDtype);
        if (!slot)
          return false;
        slots.push_back(number(slot, /*input=*/true));
      }
    setSlots(pack, slots);
    return true;
  }

  bool assignOutputs(linalg::UnPackOp unpack) {
    // The stores the unpack feeds, through float casts. One slot array
    // describes one place in memory, so a second store is rejected.
    SmallVector<StoreOp> stores;
    SmallVector<Operation *> work(unpack->user_begin(), unpack->user_end());
    while (!work.empty()) {
      Operation *op = work.pop_back_val();
      if (isa<arith::ExtFOp, arith::TruncFOp>(op))
        work.append(op->user_begin(), op->user_end());
      else if (auto s = dyn_cast<StoreOp>(op))
        stores.push_back(s);
    }
    if (stores.empty())
      return reject(unpack, "a linalg.unpack that no tt.store writes");
    if (stores.size() > 1)
      return reject(unpack, "a stored tile written to two places");
    StoreOp store = stores.front();
    const Access &access = accesses.at(store);
    Type tileDtype = unpack.getSourceType().getElementType();
    if (!tileDtype.isBF16())
      return reject(store, "FP8 stores have no Atlas virtual output "
                           "boundary operation");
    bool transposed = turnsTiles(unpack);
    std::optional<SmallVector<PackTile>> tiles = outputTiles(unpack);
    if (!tiles)
      return false;
    SmallVector<Attribute> slots;
    for (PackTile tile : *tiles) {
      VectorLayout layout = VectorLayout::none;
      if (access.vector()) {
        Value value = isa<tensor::InsertSliceOp>(tile.op)
                          ? cast<tensor::InsertSliceOp>(tile.op).getSource()
                          : cast<tensor::ExpandShapeOp>(tile.op).getSrc();
        layout = layouts.of(value);
      }
      SlotAttr slot =
          memorySlot(unpack, access, tile.row, tile.col, SlotRole::output_bf16,
                     layout, transposed, tileDtype);
      if (!slot)
        return false;
      slots.push_back(number(slot, /*input=*/false));
    }
    setSlots(unpack, slots);
    return true;
  }

  // A kernel with no compute: the slots go on the tt.load / tt.store
  // themselves, one per tile of the block in row-major grid order.
  bool assignCopy(Operation *op, bool input) {
    const Access &access = accesses.at(op);
    Type tileDtype = access.hostDtype;
    if (!tileDtype.isBF16() && !isa<Float8E4M3FNType>(tileDtype))
      return reject(op, "a copy of a host type other than BF16 or FP8 "
                        "has no tile dtype");
    if (!input && !tileDtype.isBF16())
      return reject(op, "FP8 stores have no Atlas virtual output boundary "
                        "operation");
    SlotRole role = input ? (access.vector() ? SlotRole::bias_bf16
                                             : SlotRole::constant_bf16)
                          : SlotRole::output_bf16;
    int64_t rows = llvm::divideCeil(access.shape[0], kTile);
    int64_t cols =
        access.vector() ? 1 : llvm::divideCeil(access.shape[1], kTile);
    SmallVector<Attribute> slots;
    for (int64_t row = 0; row < rows; ++row)
      for (int64_t col = 0; col < cols; ++col) {
        SlotAttr slot = memorySlot(op, access, row, col, role,
                                   access.vector() ? VectorLayout::rows
                                                   : VectorLayout::none,
                                   /*transposed=*/false, tileDtype);
        if (!slot)
          return false;
        slots.push_back(number(slot, input));
      }
    setSlots(op, slots);
    return true;
  }

  // Constants that are not splats (the clamp masks) are read from DRAM: the
  // constant op carries one constant slot per tile (row-major grid order), each
  // holding the tile's raw BF16 bits; one tile is a bare slot.
  bool assignConstants() {
    SmallVector<arith::ConstantOp> constants;
    func.walk([&](linalg::GenericOp generic) {
      for (Value input : generic.getDpsInputs()) {
        auto slice = input.getDefiningOp<tensor::ExtractSliceOp>();
        Operation *source =
            slice ? slice.getSource().getDefiningOp() : input.getDefiningOp();
        if (auto constant = dyn_cast_or_null<arith::ConstantOp>(source))
          if (!llvm::is_contained(constants, constant))
            constants.push_back(constant);
      }
    });
    Builder builder(func.getContext());
    for (arith::ConstantOp constant : constants) {
      auto dense = dyn_cast<DenseFPElementsAttr>(constant.getValue());
      if (!dense || dense.isSplat() ||
          !cast<RankedTensorType>(dense.getType()).getElementType().isBF16())
        continue;
      auto type = cast<RankedTensorType>(dense.getType());
      bool grid = type.getRank() == 4 && type.getDimSize(2) == kTile &&
                  type.getDimSize(3) == kTile;
      if (!grid && type.getShape() != ArrayRef<int64_t>{kTile, kTile})
        return reject(constant, "a constant must be one tile or a grid of "
                                "tiles");
      SmallVector<APInt> bits;
      for (APFloat value : llvm::make_range(dense.value_begin<APFloat>(),
                                            dense.value_end<APFloat>()))
        bits.push_back(value.bitcastToAPInt());
      auto patternType =
          RankedTensorType::get({kTile, kTile}, builder.getIntegerType(16));
      int64_t tiles = grid ? type.getDimSize(0) * type.getDimSize(1) : 1;
      SmallVector<Attribute> slots;
      for (int64_t tile = 0; tile < tiles; ++tile) {
        auto pattern = DenseIntElementsAttr::get(
            patternType,
            ArrayRef<APInt>(bits).slice(tile * kTile * kTile, kTile * kTile));
        SmallVector<int64_t> box{0, 0, kTile, kTile};
        auto emitError = [&]() { return constant->emitError(); };
        SlotAttr slot = SlotAttr::getChecked(
            llvm::function_ref<InFlightDiagnostic()>(emitError),
            constant->getContext(), int32_t(0), SlotKind::constant, int32_t(0),
            SlotRole::mask_bf16, int64_t(0), int64_t(0), int64_t(0),
            ArrayRef<int64_t>(box), ArrayRef<int64_t>(box), ArrayRef<int64_t>(),
            ArrayRef<int64_t>(), FloatAttr(), pattern, VectorLayout::none,
            false, Type(builder.getBF16Type()), Type(builder.getBF16Type()));
        if (!slot)
          return false;
        slots.push_back(number(slot, /*input=*/true));
      }
      setSlots(constant, slots);
    }
    return true;
  }

  bool run() {
    if (!func.getBody().hasOneBlock())
      return reject(func, "slot assignment requires a single straight-line "
                          "entry block");
    DenseSet<Operation *> seen;
    WalkResult pids = func.walk([&](GetProgramIdOp pid) {
      return checkProgramIdUses(pid, seen) ? WalkResult::advance()
                                           : WalkResult::interrupt();
    });
    if (pids.wasInterrupted())
      return false;
    SmallVector<Operation *> memoryOps;
    bool ok = true;
    func.walk([&](Operation *op) {
      if (!isa<LoadOp, StoreOp>(op))
        return;
      memoryOps.push_back(op);
      if (std::optional<Access> access = analyze(op))
        accesses.try_emplace(op, *access);
      else
        ok = false;
    });
    if (!ok || !checkDependences(memoryOps))
      return false;

    // The tiles a pack yields, to tell loaded vectors from computed ones.
    DenseSet<Operation *> loadedTiles;
    SmallVector<linalg::PackOp> packs;
    SmallVector<linalg::UnPackOp> unpacks;
    func.walk([&](Operation *op) {
      if (auto pack = dyn_cast<linalg::PackOp>(op))
        packs.push_back(pack);
      else if (auto unpack = dyn_cast<linalg::UnPackOp>(op))
        unpacks.push_back(unpack);
    });
    for (linalg::PackOp pack : packs)
      for (Operation *user : pack->getUsers())
        loadedTiles.insert(user);
    // A loaded accumulator is numbered after the chain's operands, as atlascc
    // places its seed, so the operand slots keep one fixed step per K step
    // (keep_k_loop loads them by address from that step).
    auto isSeed = [&](linalg::PackOp pack) {
      auto load = dyn_cast_or_null<LoadOp>(sourceBehindCasts(pack.getSource()));
      if (!load || !accesses.contains(load) || pack->use_empty())
        return false;
      bool vector = accesses.at(load).vector();
      bool transposed = turnsTiles(pack);
      Type tileDtype = pack.getDestType().getElementType();
      // Every tile op is read, and only as an accumulator. A user that is no
      // tile op makes the pack no seed; assignInputs reports it.
      return llvm::all_of(pack->getUsers(), [&](Operation *tile) {
        return isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp>(tile) &&
               !tile->getResult(0).use_empty() &&
               llvm::all_of(tile->getResult(0).getUses(), [&](OpOperand &use) {
                 return isAccumulatorUse(use, vector, transposed, tileDtype);
               });
      });
    };
    std::stable_partition(packs.begin(), packs.end(),
                          [&](linalg::PackOp pack) { return !isSeed(pack); });
    layouts = computeVectorLayouts(func, [&](Value value) {
      return loadedTiles.contains(value.getDefiningOp());
    });
    // shortcut: a computed vector needed both as rows and as columns has one
    // value per lane, so it would need a transpose of a vector; upgrade when a
    // kernel needs it.
    if (!layouts.conflicts.empty())
      return reject(layouts.conflicts.front() ? layouts.conflicts.front()
                                              : func.getOperation(),
                    "a computed vector needed both as rows and as columns");

    if (!collectRoutes())
      return false;
    for (linalg::PackOp pack : packs)
      if (!assignInputs(pack))
        return false;
    for (size_t i = 0; i < extraPacks.size(); ++i)
      if (!assignInputs(extraPacks[i]))
        return false;
    if (!assignRoutes())
      return false;
    for (Operation *op : memoryOps) {
      auto load = dyn_cast<LoadOp>(op);
      bool packed = load && llvm::any_of(load->getUsers(), [](Operation *user) {
                      return isa<linalg::PackOp, arith::ExtFOp, arith::TruncFOp,
                                 arith::BitcastOp>(user);
                    });
      if (load && !packed && !load->use_empty() && !assignCopy(op, true))
        return false;
    }
    for (linalg::UnPackOp unpack : unpacks)
      if (!assignOutputs(unpack))
        return false;
    for (Operation *op : memoryOps)
      if (auto store = dyn_cast<StoreOp>(op)) {
        Operation *value = sourceBehindCasts(store.getValue());
        if (isa_and_nonnull<linalg::UnPackOp>(value))
          continue;
        if (!isa_and_nonnull<LoadOp>(value))
          return reject(op, "a stored value that is neither a linalg.unpack "
                            "nor a tt.load");
        if (!assignCopy(op, false))
          return false;
      }
    return assignConstants();
  }
};

struct AssignSlots : impl::AssignSlotsBase<AssignSlots> {
  void runOnOperation() override {
    for (FuncOp func : getOperation().getOps<FuncOp>()) {
      Assigner assigner(func);
      if (!assigner.run())
        return signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::triton
