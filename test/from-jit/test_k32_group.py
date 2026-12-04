# RUN: %PYTHON %s
#
# Bit-for-bit launch of the k32_group kernel on penguin-perfmodel under TRITON_ATLAS_TARGET=npu. The kernel is one
# 32x32 FP8 qlinear group: matmul, a BF16 scale per column, a BF16 bias and ReLU. All 1024 BF16 outputs must equal the
# chain the hardware computes, which test/numerical/reference.py writes out:
# 1. the FP8 matmul on MXU1, one 32-wide slice of K, with its BF16 accumulator read out;
# 2. the multiply by the scale, a BF16 multiply;
# 3. the bias add, rounded once to nearest even (RNE), as reference.py's rne_add computes it; the kernel runs twice, with
#    the add on MXU1 (bias_on_mxu, the default) and with the exact VPU add (bias_on_mxu=False), both bit for bit;
# 4. ReLU.
# atlas-hw: steps 1 and 2 are reference.py's mxu1_chain and mul, ported from the arithmetic code (rtl-math) of
# penguin-perfmodel bb2d5cd. The hardware computes step 3 with the VPU sequence qualified_rne_add (reference.py, from
# atlas-mlir), which equals rne_add only when both operands are in RNE_ADD_DOMAIN; check_coverage() checks they are.
#
# The inputs cover scale exponents from -18 to 20, bias exponents from -9 to 3 (so the sum rounds), zero-bias columns, and
# negative sums that ReLU clears. check_coverage() fails if they stop covering these.
#
# Skipped, with a note, when torch or the penguin-perfmodel binary is missing (make setup.perfmodel provides both).
# Run it with lit (make test T=test/from-jit/test_k32_group.py) or alone, after source env.sh.
import atexit
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="ttatlas-k32-")
atexit.register(shutil.rmtree, os.environ["TRITON_CACHE_DIR"], ignore_errors=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "numerical"))
import reference  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernels  # noqa: E402

# Per column: the scale exponent, and the bias (a BF16 code is built from it below). A zero bias is None.
SCALE_EXPONENTS = [-18, -18, -18, -12, -12, -6, -6, 0, 0, 0, 3, 3, 6, 9, 12, 14, 16, 18, 20, 20]
BIAS_EXPONENTS = [None, -9, -9, -8, -6, -5, -4, -3, -2, -1, 0, 0, 1, 1, 2, 2, 3, 3, 3, None]


def make_inputs():
    """x, w (FP8 [32, 32], w as [N, K]), scale and bias (BF16 [32]). Columns 0-19 follow the lists above; columns
    20-31 follow the reversed lists' first 12 entries."""
    import torch
    torch.manual_seed(0)
    x = (torch.randn(32, 32) * 2).to(torch.float8_e4m3fn)
    w = (torch.randn(32, 32) * 2).to(torch.float8_e4m3fn)
    scale_exponents = (SCALE_EXPONENTS + SCALE_EXPONENTS[::-1])[:32]
    bias_exponents = (BIAS_EXPONENTS + BIAS_EXPONENTS[::-1])[:32]
    scale = torch.tensor([2.0**e for e in scale_exponents]).to(torch.bfloat16)
    sign = torch.where(torch.rand(32) < 0.5, -1.0, 1.0)
    magnitude = torch.tensor([0.0 if e is None else (1 + torch.rand(()).item()) * 2.0**e for e in bias_exponents])
    bias = (sign * magnitude).to(torch.bfloat16)
    return x, w, scale, bias


def codes(tensor):
    """The raw bits of an FP8 or BF16 tensor, as a flat list of unsigned ints."""
    import torch
    raw = tensor.contiguous().view(torch.uint8).flatten().tolist()
    width = tensor.element_size()
    return [int.from_bytes(raw[i:i + width], "little") for i in range(0, len(raw), width)]


def expected(x, w, scale, bias):
    """The 32x32 output codes (row-major) and a dict of the intermediate codes, for the coverage check."""
    a, b, s, c = codes(x), codes(w), codes(scale), codes(bias)
    # mxu_matmul takes B as [K, N]; w is [N, K], so pass its transpose.
    b_kn = [b[n * 32 + k] for k in range(32) for n in range(32)]
    acc = reference.mxu_matmul(a, b_kn, 32, 32, 32, reference.mxu1_chain)
    scaled = [reference.mul(acc[i], s[i % 32]) for i in range(1024)]
    summed = [reference.rne_add(scaled[i], c[i % 32]) for i in range(1024)]
    out = [reference.maximum(v, 0) for v in summed]
    return out, dict(scaled=scaled, summed=summed, bias=c)


def check_coverage(parts):
    """Returns failure messages when the inputs no longer exercise the cases the header lists."""
    scaled, summed, bias = parts["scaled"], parts["summed"], parts["bias"]
    failures = []
    if not all(reference.in_rne_add_domain(v) for v in (*scaled, *bias)):
        failures.append("coverage: an add operand is outside the exact RNE add's domain")
    if not any(summed[i] != reference.add(scaled[i], bias[i % 32]) for i in range(1024)):
        failures.append("coverage: no sum where RNE differs from truncation")
    if not any(v & 0x8000 and v != 0x8000 for v in summed):
        failures.append("coverage: no negative sum for ReLU to clear")
    if not any(v & 0x7FFF == 0 for v in bias):
        failures.append("coverage: no zero-bias column")
    return failures


def skipped():
    """Why the launch can't run here, or None."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return "no torch (make setup.perfmodel installs it)"
    from triton_atlas_backend import npu
    try:
        npu.perfmodel()
    except RuntimeError as error:
        return str(error)
    return None


def main():
    reason = skipped()
    if reason:
        print(f"skip k32_group: {reason}")
        return 0
    inputs = make_inputs()
    want, parts = expected(*inputs)
    failures = check_coverage(parts)

    import torch
    from triton.runtime import driver
    x, w, scale, bias = inputs
    # The driver reads the target when Triton first asks for it, which nothing above has done.
    os.environ["TRITON_ATLAS_TARGET"] = "npu"
    # Both ways to add the bias must give the same bits: on MXU1 (bias_on_mxu, the default) and the exact VPU add.
    for options in ({}, {"bias_on_mxu": False}):
        out = torch.zeros(32, 32, dtype=torch.bfloat16)
        cycles = driver.active.get_benchmarker()(lambda: kernels.k32_group[(1, )](x, w, scale, bias, out, **options))
        got = codes(out)
        wrong = [i for i in range(1024) if got[i] != want[i]]
        print(f"{options or 'default'}: {cycles} cycles, {1024 - len(wrong)}/1024 outputs match")
        if not cycles > 0:
            failures.append(f"get_benchmarker reported {cycles} cycles")
        failures += [
            f"{options or 'default'}: out[{i // 32}][{i % 32}] is {got[i]:#06x}, expected {want[i]:#06x}"
            for i in wrong[:5]
        ]
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
