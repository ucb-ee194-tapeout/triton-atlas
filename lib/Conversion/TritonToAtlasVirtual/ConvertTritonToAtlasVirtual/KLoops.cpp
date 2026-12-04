// Pass 7's keep_k_loop planning (KLoops.h). Pass 4 tiles an unrolled K chain
// K-step-major and links the steps through insert_slice / extract_slice of the
// output tile grid, so a step's accumulator is found by walking those slices
// back to the matmul that produced it.
#include "KLoops.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include <map>

namespace mlir::triton {
namespace {

// The last element of a static slice along one dimension.
int64_t lastIndex(int64_t offset, int64_t size, int64_t stride) {
  return offset + (size - 1) * stride;
}

// Whether two static slices of the same tensor share no element: they are
// apart along some dimension. Strided interleaving counts as overlap.
bool disjoint(tensor::ExtractSliceOp extract, tensor::InsertSliceOp insert) {
  ArrayRef<int64_t> offsets = extract.getStaticOffsets();
  ArrayRef<int64_t> sizes = extract.getStaticSizes();
  ArrayRef<int64_t> strides = extract.getStaticStrides();
  for (size_t dim = 0; dim < offsets.size(); ++dim) {
    int64_t lo = offsets[dim], hi = lastIndex(lo, sizes[dim], strides[dim]);
    int64_t otherLo = insert.getStaticOffsets()[dim],
            otherHi = lastIndex(otherLo, insert.getStaticSizes()[dim],
                                insert.getStaticStrides()[dim]);
    if (hi < otherLo || otherHi < lo)
      return true;
  }
  return false;
}

bool isStatic(ArrayRef<int64_t> values) {
  return llvm::none_of(values, ShapedType::isDynamic);
}

bool allStatic(ArrayRef<int64_t> offsets, ArrayRef<int64_t> sizes,
               ArrayRef<int64_t> strides) {
  return isStatic(offsets) && isStatic(sizes) && isStatic(strides);
}

// The matmul that produced `value`: directly, or through an extract_slice of a
// chain of insert_slices (walk the dests back; an insert of the same region
// gives its source, a provably disjoint one is skipped, anything else ends the
// search).
// The emitter has no such walk to reuse: it moves tile cells through slices as
// it visits ops in order, so it learns a chain only step by step, while the
// planner must know every chain before the first matmul is emitted.
Operation *producer(Value value) {
  if (auto matmul = value.getDefiningOp<linalg::MatmulOp>())
    return matmul;
  auto extract = value.getDefiningOp<tensor::ExtractSliceOp>();
  if (!extract ||
      !allStatic(extract.getStaticOffsets(), extract.getStaticSizes(),
                 extract.getStaticStrides()))
    return nullptr;
  Value source = extract.getSource();
  while (auto insert = source.getDefiningOp<tensor::InsertSliceOp>()) {
    if (!allStatic(insert.getStaticOffsets(), insert.getStaticSizes(),
                   insert.getStaticStrides()))
      return nullptr;
    if (insert.getStaticOffsets() == extract.getStaticOffsets() &&
        insert.getStaticSizes() == extract.getStaticSizes() &&
        insert.getStaticStrides() == extract.getStaticStrides())
      return producer(insert.getSource());
    if (!disjoint(extract, insert))
      return nullptr;
    source = insert.getDest();
  }
  return nullptr;
}

} // namespace

KLoopPlan planKLoops(Block &body) {
  KLoopPlan plan;
  DenseMap<Operation *, unsigned> position;
  DenseMap<Operation *, Operation *> previous;
  DenseMap<Operation *, SmallVector<Operation *>> successors;
  SmallVector<Operation *> matmuls;
  for (Operation &op : body) {
    unsigned index = position.size();
    position[&op] = index;
    if (auto matmul = dyn_cast<linalg::MatmulOp>(op)) {
      matmuls.push_back(matmul);
      if (Operation *before = producer(matmul.getOutputs()[0])) {
        previous[matmul] = before;
        successors[before].push_back(matmul);
      }
    }
  }

  // A chain starts at a matmul with no previous step and follows the single
  // successor. A fork (two successors) drops the whole chain; the chains after
  // it start at a matmul that has a previous step, so they are never started.
  SmallVector<SmallVector<Operation *>> chains;
  for (Operation *head : matmuls) {
    if (previous.count(head))
      continue;
    SmallVector<Operation *> chain{head};
    bool forked = false;
    for (Operation *step = head; successors.count(step);) {
      if (successors[step].size() > 1) {
        forked = true;
        break;
      }
      step = successors[step].front();
      chain.push_back(step);
    }
    if (!forked && chain.size() >= 2)
      chains.push_back(std::move(chain));
  }

  // Chains whose position intervals overlap form one component, emitted at its
  // latest matmul; inside it, chains of one length form a loop (split by
  // kMaxLoopTiles). `chains` is in order of first matmul.
  auto last = [&](const SmallVector<Operation *> &chain) {
    return position[chain.back()];
  };
  for (size_t begin = 0; begin < chains.size();) {
    size_t end = begin + 1;
    unsigned reach = last(chains[begin]);
    while (end < chains.size() && position[chains[end].front()] <= reach)
      reach = std::max(reach, last(chains[end++]));
    Operation *emitAt = nullptr;
    std::map<size_t, SmallVector<size_t>> byLength;
    for (size_t index = begin; index < end; ++index) {
      byLength[chains[index].size()].push_back(index);
      if (position[chains[index].back()] == reach)
        emitAt = chains[index].back();
    }
    for (auto &[length, members] : byLength)
      for (size_t from = 0; from < members.size(); from += kMaxLoopTiles) {
        unsigned loop = plan.loops.size();
        KLoop &entry = plan.loops.emplace_back();
        for (size_t at = from;
             at < std::min(members.size(), from + kMaxLoopTiles); ++at) {
          SmallVector<linalg::MatmulOp> &chain = entry.chains.emplace_back();
          for (Operation *step : chains[members[at]])
            chain.push_back(cast<linalg::MatmulOp>(step));
          plan.steps.insert(chain.begin(), chain.end());
        }
        plan.emitAt[emitAt].push_back(loop);
      }
    begin = end;
  }
  return plan;
}

} // namespace mlir::triton
