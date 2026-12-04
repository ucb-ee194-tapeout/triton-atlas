"""The @triton.jit kernels test_from_jit.py compiles. Each says where it comes from."""
import triton
import triton.language as tl


# The MLP input's kernel (test/inputs/mlp.ttir.mlir): relu(x @ w.T + b) on one 32x32 tile.
@triton.jit
def mlp(X, W, B, Y):
    r = tl.arange(0, 32)
    off = r[:, None] * 32 + r[None, :]
    x = tl.load(X + off)
    w = tl.load(W + off)
    b = tl.load(B + r).to(tl.float32)
    acc = tl.dot(x, tl.trans(w)) + b[None, :]
    tl.store(Y + off, tl.maximum(acc, 0.0).to(tl.bfloat16))


# The matmul_relu input's kernel (test/inputs/matmul_relu.ttir.mlir): relu(a @ b), f32 output.
@triton.jit
def matmul_relu(A, B, C):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * 32 + cols[None, :])
    b = tl.load(B + rows[:, None] * 32 + cols[None, :])
    result = tl.maximum(tl.dot(a, b, tl.full((32, 32), 0.0, tl.float32)), 0.0)
    tl.store(C + rows[:, None] * 32 + cols[None, :], result)


# The mm32 input's kernel (test/inputs/mm32.ttir.mlir): a K loop of 32x32 tiles, K = 128.
@triton.jit
def mm32(A, Bm, C, K: tl.constexpr):
    r = tl.arange(0, 32)
    a = A + r[:, None] * K + r[None, :]
    b = Bm + r[:, None] * 32 + r[None, :]
    acc = tl.zeros((32, 32), tl.float32)
    for _ in range(0, K // 32):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += 32
        b += 32 * 32
    tl.store(C + r[:, None] * 32 + r[None, :], acc.to(tl.bfloat16))


# Ours: a BM x BN block of C = A @ B, a K loop of BK-wide steps with the pointers advanced per step.
@triton.jit
def mm_block(A, Bm, C, BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr, BK: tl.constexpr = 32):
    m = tl.arange(0, BM)
    n = tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = A + m[:, None] * K + k[None, :]
    b = Bm + k[:, None] * BN + n[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(0, K // BK):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += BK
        b += BK * BN
    tl.store(C + m[:, None] * BN + n[None, :], acc.to(tl.bfloat16))


# Ours: a 32x64 block of C = A @ B (K loop, BK-wide steps) plus one more dot that reads A's first tile and B's second tile,
# so those two streams stay in the window while B's first tile column goes to the DRAM panel. Both results go to one
# output, 96 wide: the block, then the extra tile.
@triton.jit
def mm_pinned(A, Bm, C, K: tl.constexpr, BK: tl.constexpr):
    r = tl.arange(0, 32)
    n = tl.arange(0, 64)
    k = tl.arange(0, BK)
    a = A + r[:, None] * K + k[None, :]
    b = Bm + k[:, None] * 64 + n[None, :]
    acc = tl.zeros((32, 64), tl.float32)
    for _ in range(0, K // BK):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += BK
        b += BK * 64
    tl.store(C + r[:, None] * 96 + n[None, :], acc.to(tl.bfloat16))
    one = tl.dot(tl.load(A + r[:, None] * K + r[None, :]), tl.load(Bm + r[:, None] * 64 + 32 + r[None, :]))
    tl.store(C + r[:, None] * 96 + 64 + r[None, :], one.to(tl.bfloat16))


# Ours: a K loop whose accumulator starts from a bias, which pass 7 pushes into the MXU before the chain.
@triton.jit
def bias_seeded_k_loop(A, Bm, Bias, C, K: tl.constexpr):
    r = tl.arange(0, 32)
    a = A + r[:, None] * K + r[None, :]
    b = Bm + r[:, None] * 32 + r[None, :]
    acc = tl.broadcast_to(tl.load(Bias + r).to(tl.float32)[None, :], (32, 32))
    for _ in range(0, K // 32):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += 32
        b += 32 * 32
    tl.store(C + r[:, None] * 32 + r[None, :], acc.to(tl.bfloat16))


# Ours: a K loop whose accumulator starts from a BF16 tile loaded from memory, as a K-segment chain continues from the
# previous segment's BF16 partial.
@triton.jit
def acc_seeded_k_loop(A, Bm, Seed, C, K: tl.constexpr):
    r = tl.arange(0, 32)
    a = A + r[:, None] * K + r[None, :]
    b = Bm + r[:, None] * 32 + r[None, :]
    acc = tl.load(Seed + r[:, None] * 32 + r[None, :]).to(tl.float32)
    for _ in range(0, K // 32):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += 32
        b += 32 * 32
    tl.store(C + r[:, None] * 32 + r[None, :], acc.to(tl.bfloat16))


# Ours: dot(x, w) + loaded, which Triton's combine folds into a dot seeded with the loaded tile.
@triton.jit
def dot_plus_loaded(A, Bm, Seed, C):
    r = tl.arange(0, 32)
    off = r[:, None] * 32 + r[None, :]
    seed = tl.load(Seed + off).to(tl.float32)
    tl.store(C + off, (tl.dot(tl.load(A + off), tl.load(Bm + off)) + seed).to(tl.bfloat16))


# Ours: a K loop Triton unrolls itself (loop_unroll_factor=2), so its chain reaches pass 2 with no loop.
@triton.jit
def unrolled_by_triton(A, Bm, C, K: tl.constexpr):
    r = tl.arange(0, 32)
    a = A + r[:, None] * K + r[None, :]
    b = Bm + r[:, None] * 32 + r[None, :]
    acc = tl.zeros((32, 32), tl.float32)
    for _ in tl.range(0, K // 32, loop_unroll_factor=2):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += 32
        b += 32 * 32
    tl.store(C + r[:, None] * 32 + r[None, :], acc.to(tl.bfloat16))


# Ours: dot(x, w) + dot(w, x), which Triton's combine folds into one dot accumulating onto the other.
@triton.jit
def dot_plus_dot(A, Bm, C):
    r = tl.arange(0, 32)
    off = r[:, None] * 32 + r[None, :]
    x = tl.load(A + off)
    w = tl.load(Bm + off)
    tl.store(C + off, (tl.dot(x, w) + tl.dot(w, x)).to(tl.bfloat16))


# Ours: a row max, then a row sum of the shifted rows.
@triton.jit
def row_reduce(X, Y):
    r = tl.arange(0, 32)
    x = tl.load(X + r[:, None] * 32 + r[None, :]).to(tl.float32)
    m = tl.max(x, axis=1)
    s = tl.sum(x - m[:, None], axis=1)
    tl.store(Y + r, s.to(tl.bfloat16))


# From the team's ttir2linalg repo, kernels/atlas_jit_kernels.py lines 32-43 @ 3db3b518: two FP8 layers, packing
# the hidden layer back to FP8 in the kernel (an in-kernel activation quantize).
@triton.jit
def fp8_two_layer(X, W0, W1, Out):
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 32)[None, :]
    x = tl.load(X + r * 32 + c)
    w0 = tl.load(W0 + r * 32 + c)
    w1 = tl.load(W1 + r * 32 + c)
    hidden = tl.dot(x, w0, input_precision='ieee').to(tl.bfloat16)
    hidden = tl.maximum(hidden, 0.0).to(tl.bfloat16)
    packed = hidden.to(tl.float8e4nv, fp_downcast_rounding='rtne')
    output = tl.dot(packed, w1, input_precision='ieee').to(tl.bfloat16)
    tl.store(Out + r * 32 + c, output)


# From the team's ttir2linalg repo, kernels/atlas_jit_kernels.py lines 74-93 @ 3db3b518: static BF16 attention on
# one tile.
@triton.jit
def bf16_simple_attention(Q, K, V, Out):
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 32)[None, :]
    q = tl.load(Q + r * 32 + c)
    k = tl.load(K + r * 32 + c)
    v = tl.load(V + r * 32 + c)
    scores = (tl.dot(q, tl.trans(k), input_precision='ieee') * 0.1767766952966369).to(tl.bfloat16)
    maximum = tl.max(scores.to(tl.float32), 1).to(tl.bfloat16)
    shifted = (scores - maximum[:, None]).to(tl.bfloat16)
    exponential = tl.exp(shifted.to(tl.float32)).to(tl.bfloat16)
    denominator = tl.sum(exponential.to(tl.float32), 1).to(tl.bfloat16)
    probability = (exponential / denominator[:, None]).to(tl.bfloat16)
    result = tl.dot(probability, v, input_precision='ieee').to(tl.bfloat16)
    tl.store(Out + r * 32 + c, result)


# Ours: a 64xN FP8 matmul split over a grid, one 32x32 output tile per program (program IDs pick the tile). N = 48
# leaves the second column of programs a 32x16 edge, masked.
@triton.jit
def matmul_grid(A, Bm, C, N: tl.constexpr):
    m = tl.program_id(0) * 32 + tl.arange(0, 32)
    n = tl.program_id(1) * 32 + tl.arange(0, 32)
    k = tl.arange(0, 64)
    a = tl.load(A + m[:, None] * 64 + k[None, :])
    b = tl.load(Bm + k[:, None] * N + n[None, :], mask=(n < N)[None, :], other=0.0)
    tl.store(C + m[:, None] * N + n[None, :], tl.dot(a, b).to(tl.bfloat16), mask=(n < N)[None, :])


# Ours: kernels bigger or smaller than one 32x32 tile, for pass 4 (shape legalization).
# One 64x64x64 dot: 2x2 output tiles, each a K chain of 2.
@triton.jit
def matmul_64(A, Bm, C):
    r = tl.arange(0, 64)
    off = r[:, None] * 64 + r[None, :]
    tl.store(C + off, tl.dot(tl.load(A + off), tl.load(Bm + off)).to(tl.bfloat16))


# Inductor's linear on FP8 graph inputs: both operands cast to f32 and then BF16, the weight ([N][K]) transposed.
# Pass 2 removes the casts, so the dot reads the FP8 values and the XLU transposes the weight as FP8.
@triton.jit
def fp8_cast_up_linear(X, W, Y):
    r = tl.arange(0, 32)
    x = tl.load(X + r[:, None] * 32 + r[None, :]).to(tl.float32).to(tl.bfloat16)
    w = tl.load(W + r[:, None] * 32 + r[None, :]).to(tl.float32).to(tl.bfloat16)
    tl.store(Y + r[:, None] * 32 + r[None, :], tl.dot(x, tl.trans(w)).to(tl.bfloat16))


# A 64x32 @ 32x32 dot + ReLU: 2 row tiles, no K split.
@triton.jit
def matmul_relu_64x32(A, Bm, C):
    m = tl.arange(0, 64)
    n = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * 32 + n[None, :])
    b = tl.load(Bm + n[:, None] * 32 + n[None, :])
    tl.store(C + m[:, None] * 32 + n[None, :], tl.maximum(tl.dot(a, b), 0.0).to(tl.bfloat16))


# A row sum over 16 columns, scaled: the reduction (loops 64x16) needs padding and is fused into the 64-row scale's
# tiles. (Triton rejects a dot with K < 32, so the same shape of problem comes from a reduction here.)
@triton.jit
def row_sum_scaled_64x16(X, Y):
    m = tl.arange(0, 64)
    n = tl.arange(0, 16)
    x = tl.load(X + m[:, None] * 16 + n[None, :]).to(tl.float32)
    tl.store(Y + m, (tl.sum(x, axis=1) * 2.0).to(tl.bfloat16))


# A softmax over the rows of a 16x16 tile: one load read by a row max, the subtraction and (through exp) a row sum; the division is a reciprocal, which
# is all pass 1 accepts.
# The load is padded to 32x32 once, with one fill, and each reduction masks the lanes that fill does not suit.
@triton.jit
def softmax_16(X, Y):
    r = tl.arange(0, 16)
    x = tl.load(X + r[:, None] * 16 + r[None, :]).to(tl.float32)
    e = tl.exp(x - tl.max(x, axis=1)[:, None])
    tl.store(Y + r[:, None] * 16 + r[None, :], (e * (1.0 / tl.sum(e, axis=1))[:, None]).to(tl.bfloat16))


# A softmax over 20 of 32 columns: the load is masked (other = -inf), and the host writes -inf into the tile's 12 masked
# columns. The row max skips them, x - max keeps -inf there (under add_rounding="rne" too), and exp turns it into +0.
@triton.jit
def softmax_masked_20(X, Y):
    r = tl.arange(0, 32)
    m = (r < 20)[None, :]
    x = tl.load(X + r[:, None] * 32 + r[None, :], mask=m, other=float("-inf")).to(tl.float32)
    e = tl.exp(x - tl.max(x, axis=1)[:, None])
    tl.store(Y + r[:, None] * 32 + r[None, :], (e * (1.0 / tl.sum(e, axis=1))[:, None]).to(tl.bfloat16), mask=m)


# A row max of a 64x64 tile: 2 row tiles, each reducing 2 column tiles.
@triton.jit
def row_max_64(X, Y):
    r = tl.arange(0, 64)
    x = tl.load(X + r[:, None] * 64 + r[None, :]).to(tl.float32)
    tl.store(Y + r, tl.max(x, axis=1).to(tl.bfloat16))


# A 16x16 BF16 add: smaller than a tile, so pass 4 pads it, conversions included.
@triton.jit
def add_16(X, Y):
    r = tl.arange(0, 16)
    off = r[:, None] * 16 + r[None, :]
    x = tl.load(X + off).to(tl.float32)
    tl.store(Y + off, (x + x).to(tl.bfloat16))


# A 50-row BF16 add through a tail mask (rows < 50 of a 64-row block): pass 4 turns the mask into padding.
@triton.jit
def add_rows_50(X, Y):
    r = tl.arange(0, 64)
    c = tl.arange(0, 32)
    off = r[:, None] * 32 + c[None, :]
    mask = (r < 50)[:, None]
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + off, (x + x).to(tl.bfloat16), mask=mask)


# A 64x16 BF16 add: two row tiles, each padded from 16 to 32 columns, stored as a ragged tensor.
@triton.jit
def add_64x16(X, Y):
    r = tl.arange(0, 64)
    c = tl.arange(0, 16)
    off = r[:, None] * 16 + c[None, :]
    x = tl.load(X + off).to(tl.float32)
    tl.store(Y + off, (x + x).to(tl.bfloat16))


# A 16x16 BF16 copy, no compute: the load grows to a tile through a tagged pad, and the store crops it back.
@triton.jit
def copy_16(X, Y):
    r = tl.arange(0, 16)
    off = r[:, None] * 16 + r[None, :]
    tl.store(Y + off, tl.load(X + off))


# A masked BF16 copy of the first 50 rows of a 64x32 block: two row tiles, the second with 18 real rows, no compute.
@triton.jit
def copy_rows_50(X, Y):
    r = tl.arange(0, 64)
    c = tl.arange(0, 32)
    off = r[:, None] * 32 + c[None, :]
    mask = (r < 50)[:, None]
    tl.store(Y + off, tl.load(X + off, mask=mask, other=0.0), mask=mask)


# A K loop whose mask subtracts the loop counter (r < K - k), the usual tail-mask form, for pass 1's subtraction
# rule. Each step reads one contiguous 32x32 tile; with K a multiple of 32 the mask keeps every lane.
@triton.jit
def tail_mask_k_loop(X, Y, K: tl.constexpr):
    r = tl.arange(0, 32)
    acc = tl.zeros((32, 32), tl.float32)
    for k in range(0, K, 32):
        mask = r[None, :] < K - k
        acc += tl.load(X + k * 32 + r[:, None] * 32 + r[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + r[:, None] * 32 + r[None, :], acc.to(tl.bfloat16))


# One quantized linear layer's ops on a 32x32 tile: relu(bf16(x @ w.T) * scale + bias). x and w are FP8, scale is a BF16
# power of two per output column, bias is BF16. Written by hand after ucb-bar/atlas-mlir@59b2a93
# authored_application.py `_linear` (matmul, rescale, bias add), plus a ReLU. test_k32_group.py runs it.
@triton.jit
def k32_group(X, W, Scale, Bias, Out):
    r = tl.arange(0, 32)
    x = tl.load(X + r[:, None] * 32 + r[None, :])
    w = tl.load(W + r[None, :] * 32 + r[:, None])  # W is [N, K]; w is its [K, N] view
    acc = tl.dot(x, w, input_precision="ieee").to(tl.bfloat16)
    y = acc * tl.load(Scale + r)[None, :] + tl.load(Bias + r)[None, :]
    tl.store(Out + r[:, None] * 32 + r[None, :], tl.maximum(y, 0.0).to(tl.bfloat16))


# Ours: k32_group at 64x64 with K = 64, so the bias on MXU1 runs on a 2x2 grid of output tiles after a two-step K chain,
# each tile with its own scale and bias tile. test_from_jit.py compiles it.
@triton.jit
def qlinear_64(X, W, Scale, Bias, Out):
    r = tl.arange(0, 64)
    x = tl.load(X + r[:, None] * 64 + r[None, :])
    w = tl.load(W + r[None, :] * 64 + r[:, None])  # W is [N, K]; w is its [K, N] view
    acc = tl.dot(x, w, input_precision="ieee").to(tl.bfloat16)
    y = acc * tl.load(Scale + r)[None, :] + tl.load(Bias + r)[None, :]
    tl.store(Out + r[:, None] * 64 + r[None, :], tl.maximum(y, 0.0).to(tl.bfloat16))


# Ours: a 64x32 @ 32x32 FP8 matmul whose rows split over a grid, BM rows per program, with an f32 scale before the BF16
# result. The scale is what f32_arithmetic="refuse" refuses, so the autotune test has one config the compiler rejects.
@triton.jit
def matmul_scaled(A, Bm, C, BM: tl.constexpr, SCALE: tl.constexpr = 0.5):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    k = tl.arange(0, 32)
    n = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * 32 + k[None, :])
    b = tl.load(Bm + k[:, None] * 32 + n[None, :])
    tl.store(C + m[:, None] * 32 + n[None, :], (tl.dot(a, b) * SCALE).to(tl.bfloat16))
