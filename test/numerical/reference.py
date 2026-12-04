"""Two references that compute the expected Atlas MXU results, with no Torch or npu_model imports.

1. An independent exact-rational reference for bounded, normal FP8 MXU0 inputs (matmul_relu and its
   helpers). It is a finite-normal diagnostic, not an implementation of Atlas NaN, infinity,
   subnormal or overflow behavior.
2. A bit-exact port of the per-instruction arithmetic of the Atlas VPU and MXU (the rtl-math
   section below), plus the K chains the MXUs compute from it (mxu0_chain, mxu1_chain,
   mxu_matmul). It covers NaNs, infinities, subnormals and overflow as the RTL does.
"""
from fractions import Fraction
from functools import lru_cache, reduce
import os
from pathlib import Path
import struct


def power2(exponent):
    return Fraction(2)**exponent


def fp8(code):
    exponent, mantissa = (code >> 3) & 15, code & 7
    if code & 127 == 0:
        return Fraction(0)
    if exponent == 0 or (exponent == 15 and mantissa == 7):
        raise ValueError("reference requires zero or finite normal E4M3FN")
    return (-1 if code & 128 else 1) * Fraction(8 + mantissa, 8) * power2(exponent - 7)


def bf16(code):
    if code & 32767 == 0:
        return Fraction(0)
    exponent = (code >> 7) & 255
    if exponent in (0, 255):
        raise ValueError("reference requires zero or finite normal BF16")
    return (-1 if code & 32768 else 1) * Fraction(128 + (code & 127), 128) * power2(exponent - 127)


def round_bf16(value):
    """Round an exact rational to normal BF16, nearest with ties to even."""
    value = Fraction(value)
    if not value:
        return 0
    sign = 32768 if value < 0 else 0
    value = abs(value)
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < power2(exponent):
        exponent -= 1
    if not -126 <= exponent <= 127:
        raise ValueError("reference outside finite normal BF16 range")
    scaled = value / power2(exponent - 7)
    significand, remainder = divmod(scaled.numerator, scaled.denominator)
    twice = remainder * 2
    if twice > scaled.denominator or (twice == scaled.denominator and significand & 1):
        significand += 1
    if significand == 256:
        significand = 128
        exponent += 1
    if exponent > 127:
        raise ValueError("reference overflow")
    return sign | ((exponent + 127) << 7) | (significand - 128)


def deterministic_inputs():
    """Two distinct tiles, fixed LCG seed, zeros and signed normal [.5, 2]."""
    choices = (0, *range(0x30, 0x41), *range(0xB0, 0xC1))
    state = 0xA71A5
    tiles = []
    for _ in range(2):
        tile = bytearray()
        for _ in range(1024):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            tile.append(choices[(state >> 16) % len(choices)])
        tiles.append(bytes(tile))
    return tuple(tiles)


def matmul_relu(a, b):
    """A[M,K] @ B[K,N], K-ordered BF16 RNE after each exact product-add.

    The fixture stays far from exceptional values. Products of its normal
    E4M3 operands are exactly representable in BF16; there is no separately
    rounded multiply. ReLU follows the final BF16 accumulation.
    """
    if len(a) != 1024 or len(b) != 1024:
        raise ValueError("reference requires two 32x32 FP8 tiles")
    av, bv = list(map(fp8, a)), list(map(fp8, b))
    result = []
    for m in range(32):
        for n in range(32):
            accumulator = 0
            for k in range(32):
                accumulator = round_bf16(bf16(accumulator) + av[m * 32 + k] * bv[k * 32 + n])
            result.append(0 if accumulator & 32768 else accumulator)
    return b"".join(code.to_bytes(2, "little") for code in result)


def f32_values_from_bf16(tile):
    return [struct.unpack("<f", b"\0\0" + tile[i:i + 2])[0] for i in range(0, len(tile), 2)]


# ======================================================================================
# Bit-exact rtl-math port
#
# Per-instruction arithmetic of the Atlas VPU and MXU, bit for bit.
#
# This is the arithmetic penguin-perfmodel models with `--features rtl-numerics`: the VPU lane
# boxes and FP8 converters, and the MXU multiply-accumulates. Values are raw encodings: BF16 as
# u16 codes, E4M3 as u8 codes. A scale is a raw 8-bit ERF value, the power of two 2**(scale - 127).
#
# Derived from ucb-ee194-tapeout/penguin-perfmodel `rtl-math/src/lib.rs` and `src/mxu.rs` at
# commit bb2d5cd (the same team's model; the repo has no license, and the team allows deriving
# code from it). Names follow rtl-math's.
#
# Pure Python, no torch or numpy. The unary lookup tables (every BF16 input, little-endian u16
# outputs) are not copied here: they are read at run time from the penguin-perfmodel clone named
# by the PENGUIN_PERFMODEL environment variable (the path of its target/release/npu-model-rs).
# ======================================================================================
# HardFloat's default NaN: positive, quiet, no input payload
NAN = 0x7FC0

# unary op -> table file in rtl-math/src/tables (the table for log2 is log.bin)
UNARY_TABLES = {
    "rcp": "rcp.bin",
    "exp": "exp.bin",
    "exp2": "exp2.bin",
    "relu": "relu.bin",
    "sin": "sin.bin",
    "cos": "cos.bin",
    "tanh": "tanh.bin",
    "log2": "log.bin",
    "sqrt": "sqrt.bin",
    "square": "square.bin",
    "cube": "cube.bin",
}


def _clone_rtl_math():
    """The rtl-math folder of the penguin-perfmodel clone that PENGUIN_PERFMODEL points into."""
    env = os.environ.get("PENGUIN_PERFMODEL")
    if not env:
        raise RuntimeError(
            "PENGUIN_PERFMODEL is not set; it must name <penguin-perfmodel clone>/target/release/npu-model-rs "
            "so the unary tables and golden data can be read from <clone>/rtl-math")
    return Path(env).resolve().parents[2] / "rtl-math"


def golden_path():
    """rtl-math's golden cases (tests/data/golden.txt): the arithmetic checked against the model and the RTL."""
    return _clone_rtl_math() / "tests" / "data" / "golden.txt"


@lru_cache(maxsize=None)
def _table(op):
    path = _clone_rtl_math() / "src" / "tables" / UNARY_TABLES[op]
    try:
        data = path.read_bytes()
    except OSError as err:
        raise RuntimeError(f"rtl-math unary table not found: expected {path}") from err
    if len(data) != 2 << 16:
        raise RuntimeError(f"rtl-math unary table {path} has {len(data)} bytes, expected {2 << 16}")
    return data


# ---- FP32 helpers -------------------------------------------------------------------------


def _f32(x):
    """The FP32 value of BF16 code x."""
    return struct.unpack("<f", struct.pack("<I", x << 16))[0]


def _to_f32(v):
    """Round a Python float (double) to FP32, nearest even. Exact for one +, - or * of FP32 values
    (double rounding is harmless with 53 >= 2 * 24 + 2 bits)."""
    if v != v:
        return v
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return float("inf") if v > 0 else float("-inf")


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _truncate(v):
    """An FP32 result's top 16 bits; NaN is tested in FP32 (a payload in only the low bits would
    otherwise truncate to infinity)."""
    return NAN if v != v else _bits(v) >> 16


def _round(v):
    """An FP32 result rounded to BF16, nearest even."""
    if v != v:
        return NAN
    b = _bits(v)
    return ((b + 0x7FFF + (b >> 16 & 1)) & 0xFFFFFFFF) >> 16


def _sum(values):
    """In order, from the first value: no zero to start from, which would turn -0 into +0."""
    values = list(values)
    return reduce(lambda a, b: _to_f32(a + b), values) if values else 0.0


def _order(x):
    """The encodings in numeric order, NaNs at the ends."""
    return ~x & 0xFFFF if x & 0x8000 else x ^ 0x8000


# ---- VPU ----------------------------------------------------------------------------------


def add(a, b):
    """AddSubSumVec: an FP32 sum, truncated."""
    return _truncate(_to_f32(_f32(a) + _f32(b)))


def sub(a, b):
    return _truncate(_to_f32(_f32(a) - _f32(b)))


def mul(a, b):
    """MulRec: rounded to nearest even."""
    return _round(_to_f32(_f32(a) * _f32(b)))


def minimum(a, b):  # rtl-math's min (the instruction is vminimum.bf16)
    """The ordered-bit comparison: total, so it orders NaNs and signed zeros too."""
    return a if _order(a) < _order(b) else b


def maximum(a, b):  # rtl-math's max (the instruction is vmaximum.bf16)
    return a if _order(a) > _order(b) else b


def unary(op, x):
    """The RTL's output for x, from tables of every input. op is a lowercase name from UNARY_TABLES."""
    t = _table(op)
    return t[2 * x] | t[2 * x + 1] << 8


def row_sum(row):
    """SumRedu: a balanced FP32 tree over neighboring pairs, rounded to nearest even."""
    sums = [_f32(x) for x in row]
    while len(sums) > 1:
        sums = [_sum(sums[i:i + 2]) for i in range(0, len(sums), 2)]
    return _round(_sum(sums))


def column_sum(column):
    """ColAddVec: an FP32 sum in order, truncated."""
    return _truncate(_sum(_f32(x) for x in column))


# ---- FP8 converters -----------------------------------------------------------------------


def _exponent(scale):
    """The power of two a scale encodes, as the converters clamp it."""
    return min(max(scale - 127, -128), 127)


def to_fp8(x, scale):
    """FP8Pack (vpack): divides by the scale, saturates to 448 and flushes subnormal results to +0."""
    return _pack(x, -_exponent(scale), False)


def acc_to_fp8(x, scale):
    """BF16ScaleToE4M3 (vmatpop): multiplies by the scale; unlike FP8Pack, a value rounding to 480
    encodes 0x7f."""
    return _pack(x, _exponent(scale), True)


def from_fp8(x, scale):
    """FP8Unpack: multiplies by the scale, flushing subnormal and NaN inputs to signed zero."""
    sign, exp, mant = (x >> 7) << 15, (x >> 3) & 15, x & 7
    biased = exp - 7 + _exponent(scale) + 127
    if exp == 0 or (exp == 15 and mant == 7) or biased <= 0:
        return sign
    if biased >= 255:
        return sign | 0x7F7F
    return sign | biased << 7 | mant << 4


def _pack(x, shift, keep_480):
    sign, exp, mant = x >> 15, (x >> 7) & 0xFF, x & 0x7F
    saturated = sign << 7 | 0x7E
    if exp == 0 or (exp == 255 and mant != 0):
        return 0
    if exp == 255:
        return saturated
    # four significand bits, rounded to nearest even
    sig = 0x80 | mant
    up = sig & 8 != 0 and (sig & 7 != 0 or sig & 16 != 0)
    exp, rounded = exp - 127 + shift, (sig >> 4) + up
    if rounded == 16:
        exp, rounded = exp + 1, 8
    frac = (rounded - 8) & 7
    if exp > 8 or (not keep_480 and exp == 8 and frac == 7):
        return saturated
    if exp < -6:
        return 0
    return sign << 7 | (exp + 7) << 3 | frac


# ---- MXU ----------------------------------------------------------------------------------
# E4M3 products accumulated into BF16. mxu0, the systolic array, rounds every multiply-accumulate;
# mxu1, the inner-product trees, rounds each output once.


def systolic_dot(a, w, partial):
    """One systolic output: partial + a.w, a multiply-accumulate at a time in k order."""
    acc = partial
    for x, y in zip(a, w):
        acc = _fma(x, y, acc)
    return acc


def _product(a, b):
    """E4M3Mul: the product's sign, biased E5 exponent (0 for zero), and seven fraction bits."""
    sign = (a ^ b) >> 7
    ae, be = a >> 3 & 15, b >> 3 & 15
    if ae == 0 or be == 0:
        return sign, 0, 0
    sig = (8 | a & 7) * (8 | b & 7)
    carry = sig >> 7
    frac = (sig if carry else sig << 1) & 127
    return sign, ae + be - 1 + carry, frac


def _fma(a, b, addend):
    """The systolic array's custom FMA, with its shift-right-jam rounding."""
    ps, pe, pm = _product(a, b)
    if pe == 0:
        return addend
    pe += 114
    ae, am, az = addend >> 7 & 255, addend & 127, addend >> 15
    if ae == 0:
        return ps << 15 | pe << 7 | pm
    p, q = (128 | pm) << 3, (128 | am) << 3
    if (pe, p) >= (ae, q):
        e, diff, sign, other, big, small = pe, pe - ae, ps, az, p, q
    else:
        e, diff, sign, other, big, small = ae, ae - pe, az, ps, q, p
    shift = min(diff, 11)
    sticky = int(small & ((1 << shift) - 1) != 0)
    small = small >> shift | sticky
    sig = big + small if sign == other else big - small
    if sig == 0:
        return 0
    if sig & 2048:
        sticky |= sig & 1
        sig >>= 1
        e = (e + 1) & 255
    elif sig & 1024 == 0:
        shift = min(11 - sig.bit_length(), e)
        sig = (sig << shift) & 2047
        e -= shift
    up = sig & 4 != 0 and (sig & 3 != 0 or sticky != 0 or sig & 8 != 0)
    frac = (sig >> 3 & 127) + up
    if frac == 128:
        frac = 0
        e = (e + 1) & 255
    if e > 254:
        e, frac = 254, 127
    return sign << 15 | e << 7 | frac


def inner_product_dot(a, w, partial):
    """AnchorAccumulationTree: one inner-product output, partial + a.w. The products and partial
    sum align to an anchor as integers, are summed exactly in an accumulator sized for K = len(a)
    terms (and truncated to it), and round to BF16 once, to nearest even."""
    # headroom keeps K + 1 aligned terms from overflowing: 7 bits, a 32-bit accumulator, at K = 32
    headroom = (len(a) + 1).bit_length() + 1
    width = 8 + headroom + 17
    # where an 8-bit significand sits at the top of the accumulator
    top = width - 8
    products = [_product(x, y) for x, y in zip(a, w)]
    pe, pm = partial >> 7 & 255, partial & 127
    partial_exp = pe - 127 if partial & 0x7FFF else -1024
    anchor = max([partial_exp] + [e - 13 if e else -1024 for _, e, _ in products]) + headroom

    total = 0
    for s, e, m in products:
        if not e:
            continue
        magnitude = (128 | m) << top >> (anchor - (e - 13))
        total += -magnitude if s else magnitude
    shift = anchor - (pe - 127) - top
    sig = (128 if pe else 0) | pm
    if shift >= width or shift < -(width - 1):
        magnitude = 0
    elif shift >= 0:
        magnitude = sig >> shift
    else:
        magnitude = (sig << -shift) & ((1 << width) - 1)
    total += -magnitude if partial & 0x8000 else magnitude
    # the accumulator is "width" bits, two's complement
    half = 1 << (width - 1)
    total = ((total + half) & ((1 << width) - 1)) - half
    if total == 0:
        return 0

    sign, magnitude = int(total < 0), abs(total)
    lead = magnitude.bit_length() - 1
    shift = max(lead - 7, 0)
    sig, remainder = magnitude >> shift, magnitude & ((1 << shift) - 1)
    # the RTL's INToRecFN normalizes sums shorter than eight bits
    sig <<= max(7 - lead, 0)
    if shift > 0:
        half = 1 << (shift - 1)
        if remainder > half or (remainder == half and sig & 1):
            sig += 1
    if sig >= 256:
        sig >>= 1
        lead += 1
    exponent = lead + anchor - (width - 1) + 127
    if exponent <= 0:
        return 0
    if exponent >= 255:
        return sign << 15 | 0x7F7F
    return sign << 15 | exponent << 7 | (sig & 127)


# ---- K chains -----------------------------------------------------------------------------
# The spec's ascending-K32 rule: a K chain consumes K in ascending order, from a +0 partial, each
# instruction continuing from the previous BF16 partial. penguin-perfmodel runs each instruction as
# c + a @ b, one dot per output, with c the previous partial: inner_product_dot for MXU1 and
# systolic_dot for MXU0 (ucb-ee194-tapeout/penguin-perfmodel src/isa/numerics/rtl.rs:67-85 at
# commit bb2d5cd).


def mxu0_chain(a, w):
    """One MXU0 output: a row of A and a column of B (E4M3 codes, equal length), the systolic dot
    over all of K from +0."""
    return systolic_dot(a, w, 0)


def mxu1_chain(a, w, seed=0):
    """One MXU1 output: a row of A and a column of B (E4M3 codes, equal length, any K > 0). Each
    instruction consumes 32 values of K, so the chain pads with zero codes to a multiple of 32 (a
    short last instruction is zero-padded) and continues from the previous BF16 partial. seed is the
    BF16 partial the first instruction continues from: +0, or an accumulator pushed before the chain."""
    pad = [0] * (-len(a) % 32)
    a, w = [*a, *pad], [*w, *pad]
    partial = seed
    for k in range(0, len(a), 32):
        partial = inner_product_dot(a[k:k + 32], w[k:k + 32], partial)
    return partial


def mxu_matmul(a, b, m, k, n, chain, seed=None):
    """A[m,k] @ B[k,n] as m*n BF16 codes in row-major order. a and b are flat row-major E4M3 codes
    and chain is mxu0_chain or mxu1_chain. seed, if given, is m*n row-major BF16 codes each output's
    chain starts from (mxu1_chain only)."""
    if seed is None:
        return [chain(a[i * k:(i + 1) * k], b[j::n]) for i in range(m) for j in range(n)]
    return [chain(a[i * k:(i + 1) * k], b[j::n], seed[i * n + j]) for i in range(m) for j in range(n)]


# ---- The exact BF16 add (route 2) --------------------------------------------------------
# The VPU add truncates its FP32 sum to BF16; PyTorch rounds a BF16 add to nearest even. Route 2
# gets the RNE sum from VPU ops only: it recovers the bits the truncation dropped and adds one ulp
# when they reach past half an ulp (ties to even). It is exact only on its domain: each input
# +-0 or a finite normal with magnitude in [2**-32, 2**32].
#
# Ported op for op from ucb-bar/atlas-mlir `python/atlas_mlir_native/qualified_rne_add.py:171-216`
# at integration/refactor@65c8d22c (`RneAddTiling.body_request`), whose header comment proves the
# sequence; names follow its node names. The pass 7 lowering emits the same sequence.

# The domain's codes: +-0 and the magnitudes 2**-32 (0x2F80) to 2**32 (0x4F80)
# (qualified_rne_add.py:53-58 at the same commit).
RNE_ADD_DOMAIN = ((0x0000, 0x0000), (0x2F80, 0x4F80), (0x8000, 0x8000), (0xAF80, 0xCF80))


def in_rne_add_domain(x):
    return any(lo <= x <= hi for lo, hi in RNE_ADD_DOMAIN)


def rne_add(a, b):
    """The exact sum of two BF16 codes rounded once to nearest even, as IEEE 754 (and PyTorch) add.
    Zero or finite normal inputs only; an exact zero sum is -0 only when both inputs are -0."""
    total = bf16(a) + bf16(b)
    if total == 0:
        return 0x8000 if a == b == 0x8000 else 0
    return round_bf16(total)


def qualified_rne_add(a, b):
    """Route 2 on the rtl-math port: the RNE sum of a and b, exact on the domain (RNE_ADD_DOMAIN).
    Needs the tanh and reciprocal tables (PENGUIN_PERFMODEL)."""
    negative_one, half, one, one_over_128, integer_bias, two, small_positive, sign_scale = (0xBF80, 0x3F00, 0x3F80,
                                                                                            0x3C00, 0x4300, 0x4000,
                                                                                            0x2B80, 0x5880)

    def sign(v):  # tanh(v * 2**50): +-1, or a signed zero for a zero v
        return unary("tanh", mul(v, sign_scale))

    def absolute(v):
        return maximum(v, mul(v, negative_one))

    a, b = mul(a, one), mul(b, one)
    s = add(a, b)
    sum_sign = sign(s)
    abs_a, abs_b = absolute(a), absolute(b)
    larger = maximum(abs_a, abs_b)
    smaller = mul(maximum(mul(abs_a, negative_one), mul(abs_b, negative_one)), negative_one)
    larger_operand = mul(larger, sum_sign)
    smaller_sign = mul(sum_sign, mul(sign(a), sign(b)))
    smaller_operand = mul(smaller, smaller_sign)
    recovered_smaller = sub(s, larger_operand)
    remainder = mul(sub(smaller_operand, recovered_smaller), sum_sign)

    magnitude = absolute(s)
    proxy = maximum(magnitude, small_positive)
    ulp = sub(add(proxy, mul(proxy, one_over_128)), proxy)
    significand = mul(proxy, unary("rcp", ulp))
    half_floor = sub(add(integer_bias, mul(significand, half)), integer_bias)
    parity = sub(significand, mul(half_floor, two))
    half_ulp = mul(ulp, half)
    comparison = sign(sub(remainder, half_ulp))
    nonzero = mul(comparison, comparison)
    positive = mul(add(comparison, nonzero), half)
    equal = sub(one, nonzero)
    tie_direction = maximum(parity, sign(sub(half_ulp, smaller)))
    increment = add(positive, mul(equal, tie_direction))
    return mul(add(magnitude, mul(increment, ulp)), sum_sign)
