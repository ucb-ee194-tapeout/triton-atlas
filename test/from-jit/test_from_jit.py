# RUN: %PYTHON %s
#
# Front-door test: real @triton.jit kernels go through Triton's own front end and our backend's ttir stage, then through
# our passes stage by stage. Each row says how far its kernel must get (the last passing stage) and, if it stops early,
# the error the next stage must give. A row that gets further or stops sooner than it says fails, so the table is the
# record of which kernels the pipeline takes today; flip a row when a pass learns something new.
#
# A row that passes every stage also runs a whole triton.compile, which must produce the "atlas_virtual" output.
#
# FILE_ROWS are the same table for kernels that arrive as TTIR text, not as a jit function: the Inductor kernels in
# test/inputs/inductor/, which examples/inductor_models.py writes (make test.inductor regenerates them). They run the
# same stages and skip triton.compile, which needs a jit function.
#
# LAUNCHES then run some of these kernels with kernel[grid](...) under TRITON_ATLAS_TARGET=npu, on penguin-perfmodel,
# and compare the outputs with torch. INDUCTOR_LAUNCHES do the same for whole models compiled with
# torch.compile(backend="atlas"). One @triton.autotune run picks a config by cycles. They are skipped, with a note,
# when torch or the perfmodel binary is missing
# (make setup.perfmodel provides both).
#
# Run it with lit (make test T=test/from-jit) or alone: python test/from-jit/test_from_jit.py, with triton-atlas-opt
# on PATH (source env.sh after a build).
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# A private Triton cache, so a run never reuses or leaves compiled kernels behind.
os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="ttatlas-from-jit-")

import triton  # noqa: E402
from triton._C.libtriton import ir  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler.compiler import ASTSource, make_backend  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernels  # noqa: E402

TARGET = GPUTarget("atlas", "virtual", 1)

# The passes each stage runs, with the cleanup Pipeline.cpp puts between them. Stage k ends with the stage-k contract
# check (--ttatlas-verify-contract=stage=k).
CLEANUP = ["--canonicalize", "--cse"]
STAGES = {
    1: ["--ttatlas-validate-ttir"],
    2: ["--ttatlas-validate-ttir", "--ttatlas-normalize", *CLEANUP],
    3: ["--ttatlas-validate-ttir", "--ttatlas-normalize", *CLEANUP, "--convert-triton-compute-to-linalg"],
    # Stage k is the passes up to pass k in ORDER, and ends with the stage-k contract check. Pass 5 (dtypes) runs before
    # pass 4 (shapes): the numbers are the passes', not the order.
    5: [
        "--ttatlas-validate-ttir", "--ttatlas-normalize", *CLEANUP, "--convert-triton-compute-to-linalg",
        "--ttatlas-legalize-dtypes", *CLEANUP
    ],
    4: [
        "--ttatlas-validate-ttir", "--ttatlas-normalize", *CLEANUP, "--convert-triton-compute-to-linalg",
        "--ttatlas-legalize-dtypes", *CLEANUP, "--ttatlas-legalize-shapes", *CLEANUP
    ],
    6: [
        "--ttatlas-validate-ttir", "--ttatlas-normalize", *CLEANUP, "--convert-triton-compute-to-linalg",
        "--ttatlas-legalize-dtypes", *CLEANUP, "--ttatlas-legalize-shapes", "--ttatlas-assign-slots"
    ],
    7: [
        "--ttatlas-validate-ttir", "--ttatlas-normalize", *CLEANUP, "--convert-triton-compute-to-linalg",
        "--ttatlas-legalize-dtypes", *CLEANUP, "--ttatlas-legalize-shapes", "--ttatlas-assign-slots",
        "--convert-triton-to-atlas-virtual"
    ],
}
ORDER = [1, 2, 3, 5, 4, 6, 7]
LAST = ORDER[-1]

FP8, BF16, FP32 = "*fp8e4nv", "*bf16", "*fp32"


def row(name, fn, signature, passes_ok=LAST, first_error=None, constexprs=None):
    return dict(name=name, fn=fn, signature=signature, constexprs=constexprs or {}, passes_ok=passes_ok,
                first_error=first_error)


# passes_ok: the last stage the kernel passes (0 = not even stage 1). first_error: a regex the next stage's first
# "error:" line must match; required when passes_ok < LAST.
ROWS = [
    row("mlp", kernels.mlp, {"X": FP8, "W": FP8, "B": BF16, "Y": BF16}),
    row("matmul_relu", kernels.matmul_relu, {"A": FP8, "B": FP8, "C": FP32}),
    row("mm32", kernels.mm32, {"A": FP8, "Bm": FP8, "C": BF16, "K": "constexpr"}, constexprs={"K": 128}),
    row("bias_seeded_k_loop", kernels.bias_seeded_k_loop,
        {"A": FP8, "Bm": FP8, "Bias": BF16, "C": BF16, "K": "constexpr"}, constexprs={"K": 128}),
    row("acc_seeded_k_loop", kernels.acc_seeded_k_loop,
        {"A": FP8, "Bm": FP8, "Seed": BF16, "C": BF16, "K": "constexpr"}, constexprs={"K": 128}),
    row("dot_plus_loaded", kernels.dot_plus_loaded, {"A": FP8, "Bm": FP8, "Seed": BF16, "C": BF16}),
    row("unrolled_by_triton", kernels.unrolled_by_triton, {"A": FP8, "Bm": FP8, "C": BF16, "K": "constexpr"},
        constexprs={"K": 128}),
    row("dot_plus_dot", kernels.dot_plus_dot, {"A": FP8, "Bm": FP8, "C": BF16}),
    row("row_reduce", kernels.row_reduce, {"X": BF16, "Y": BF16}),
    row("fp8_two_layer", kernels.fp8_two_layer, {"X": FP8, "W0": FP8, "W1": FP8, "Out": BF16}),
    # Pass 1 rejects the BF16 transpose of K (Atlas transposes FP8 only), before it reaches the BF16 dots.
    row("bf16_simple_attention", kernels.bf16_simple_attention, {"Q": BF16, "K": BF16, "V": BF16, "Out": BF16},
        passes_ok=0, first_error=r"unsupported tt\.trans: transposes bf16"),
    row("matmul_64", kernels.matmul_64, {"A": FP8, "Bm": FP8, "C": BF16}),
    row("matmul_relu_64x32", kernels.matmul_relu_64x32, {"A": FP8, "Bm": FP8, "C": BF16}),
    row("fp8_cast_up_linear", kernels.fp8_cast_up_linear, {"X": FP8, "W": FP8, "Y": BF16}),
    row("row_sum_scaled_64x16", kernels.row_sum_scaled_64x16, {"X": BF16, "Y": BF16}),
    row("softmax_16", kernels.softmax_16, {"X": BF16, "Y": BF16}),
    row("softmax_masked_20", kernels.softmax_masked_20, {"X": BF16, "Y": BF16}),
    row("row_max_64", kernels.row_max_64, {"X": BF16, "Y": BF16}),
    row("add_16", kernels.add_16, {"X": BF16, "Y": BF16}),
    row("add_rows_50", kernels.add_rows_50, {"X": BF16, "Y": BF16}),
    row("add_64x16", kernels.add_64x16, {"X": BF16, "Y": BF16}),
    row("tail_mask_k_loop", kernels.tail_mask_k_loop, {"X": BF16, "Y": BF16, "K": "constexpr"}, constexprs={"K": 64}),
    row("copy_16", kernels.copy_16, {"X": BF16, "Y": BF16}),
    row("copy_rows_50", kernels.copy_rows_50, {"X": BF16, "Y": BF16}),
    row("qlinear_64", kernels.qlinear_64, {"X": FP8, "W": FP8, "Scale": BF16, "Bias": BF16, "Out": BF16}),
    row("matmul_grid", kernels.matmul_grid, {"A": FP8, "Bm": FP8, "C": BF16, "N": "constexpr"}, constexprs={"N": 48}),
]

INDUCTOR_INPUTS = Path(__file__).resolve().parents[1] / "inputs" / "inductor"


def file_row(path, passes_ok=LAST, first_error=None):
    """A row for the TTIR file test/inputs/inductor/<path>.ttir.mlir; passes_ok and first_error as in row()."""
    return dict(name=f"inductor/{path}", file=INDUCTOR_INPUTS / f"{path}.ttir.mlir", passes_ok=passes_ok,
                first_error=first_error)


# The rows run with the default options plus add_rounding="truncate". A BF16 dot stops them in pass 1 (its operand
# transpose, and a dot with no dot_fp8_scales entry), since the files have no source locations to name a dot by; the
# launches below compile the same kernels with dot_bf16_operands="quantize_fp8".
TRANS = r"unsupported tt\.trans: transposes bf16"
F32_LOAD = r"unsupported tt\.load: an f32 source"
FILE_ROWS = [
    file_row("mlp1/triton_unk_fused_addmm_relu_t_0", passes_ok=0, first_error=TRANS),
    file_row("mlp2/triton_unk_fused_addmm_t_0", passes_ok=0, first_error=TRANS),
    file_row("mlp2/triton_unk_fused_addmm_relu_t_1", passes_ok=0, first_error=TRANS),
    file_row("mlp3/triton_unk_fused_addmm_t_0", passes_ok=0, first_error=TRANS),
    file_row("mlp3/triton_unk_fused_addmm_relu_t_1", passes_ok=0, first_error=TRANS),
    file_row("mlp3/triton_unk_fused_addmm_relu_t_2", passes_ok=0, first_error=TRANS),
    file_row("softmax/triton_unk_fused__softmax_0"),
    file_row("layernorm/triton_unk_fused_native_layer_norm_0"),
    file_row("attention_mlp/triton_unk_fused_addmm_t_0", passes_ok=0, first_error=TRANS),
    file_row("attention_mlp/triton_unk_fused_addmm_mm_permute_t_1", passes_ok=0, first_error=TRANS),
    file_row("attention_mlp/triton_unk_fused__softmax__to_copy_abs_all_amax_div_eq_mul_ne_sub_2", passes_ok=0,
             first_error=r"unsupported arith\.cmpf"),
    file_row("attention_mlp/triton_unk_fused__softmax_addmm_mm_t_3", passes_ok=0, first_error=F32_LOAD),
    file_row("attention_mlp/triton_unk_fused_addmm_t_4", passes_ok=0, first_error=TRANS),
    file_row("attention_mlp/triton_unk_fused_addmm_relu_t_5", passes_ok=0, first_error=TRANS),
    file_row("smolvla_layer/triton_unk_fused__to_copy_mean_pow_0", passes_ok=5,
             first_error=r"contract of pass 4 broken: linalg\.unpack read by something other than a tt\.store"),
    file_row("smolvla_layer/triton_unk_fused__to_copy_add_mean_mm_mul_pow_rsqrt_t_1", passes_ok=0,
             first_error=F32_LOAD),
    file_row("smolvla_layer/triton_unk_fused_add_t_2", passes_ok=0, first_error=TRANS),
]


def fp8(*shape):
    import torch
    return (torch.randn(*shape) * 0.5).to(torch.float8_e4m3fn)


def bf16(*shape):
    import torch
    return torch.randn(*shape).to(torch.bfloat16)


def launch(name, fn, grid, inputs, reference, out, tolerance=0.0, twin=False, loop_kw=None, interlocked=False,
           **constexprs):
    """A launch: run fn[grid](*inputs, output, **constexprs) and compare the output with reference(*inputs).
    `tolerance` is the largest error allowed, as a fraction of the reference's largest magnitude: the MXU rounds its
    BF16 accumulator after every multiply-add, so a dot differs from torch's f32 one by about 1-2% of that.
    A `twin` launch runs twice, with keep_k_loop off and on, and the two outputs must be bit-equal. `loop_kw` adds
    compile options to the run with keep_k_loop on (panel_dram_base, which moves the loop's tiles to a DRAM panel).
    An `interlocked` launch runs the model with --interlocked: two of the program's DMA loads meet in one VMEM bank,
    which the model stops on unless it stalls the second load's issue (see npu.py)."""
    return dict(name=name, fn=fn, grid=grid, inputs=inputs, reference=reference, out=out, tolerance=tolerance,
                twin=twin, loop_kw=loop_kw or {}, interlocked=interlocked, constexprs=constexprs)


def _dot(a, b):
    return a.float() @ b.float()


def _pinned(a, b):
    """mm_pinned's output: the 32x64 block, then the extra 32x32 tile."""
    import torch
    return torch.cat((_dot(a, b), _dot(a[:, :32], b[:32, 32:])), 1)


def _softmax_20(x):
    """softmax_masked_20's output: a softmax over each row's first 20 columns; the masked store leaves the rest 0."""
    import torch
    out = torch.zeros(32, 32)
    out[:, :20] = torch.softmax(x.float()[:, :20], 1)
    return out


LAUNCHES = [
    launch("matmul_relu", kernels.matmul_relu, (1, ), lambda: (fp8(32, 32), fp8(32, 32)),
           lambda a, b: _dot(a, b).relu(), lambda torch: torch.zeros(32, 32), tolerance=0.03, matmul_unit="mxu0"),
    # x + x is exact in BF16, so the default exact add (add_rounding="rne") must match torch bit for bit.
    launch("add_64x16", kernels.add_64x16, (1, ), lambda: (bf16(64, 16), ), lambda x: x.float() * 2,
           lambda torch: torch.zeros(64, 16, dtype=torch.bfloat16)),
    # The masked lanes load as -inf and meet the subtraction x - max: an exact add that dropped the infinity would give
    # NaN there and zeros everywhere. exp and the reciprocal are tables, hence the tolerance (measured 0.0021 under rne,
    # 0.0041 under truncate, of a largest value near 0.65).
    launch("softmax_masked_20", kernels.softmax_masked_20, (1, ), lambda: (bf16(32, 32), ), _softmax_20,
           lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03),
    launch("softmax_masked_20 truncate", kernels.softmax_masked_20, (1, ), lambda: (bf16(32, 32), ), _softmax_20,
           lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03, add_rounding="truncate"),
    launch("matmul_grid 64x64 on (2,2)", kernels.matmul_grid, (2, 2), lambda: (fp8(64, 64), fp8(64, 64)), _dot,
           lambda torch: torch.zeros(64, 64, dtype=torch.bfloat16), tolerance=0.03, N=64, matmul_unit="mxu0"),
    # FP8 operands cast up to BF16 (folded in pass 2): an FP8 dot, so no dot_bf16_operands option is needed.
    launch("fp8_cast_up_linear", kernels.fp8_cast_up_linear, (1, ), lambda: (fp8(32, 32), fp8(32, 32)),
           lambda x, w: _dot(x, w.T), lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03),
    launch("fp8_cast_up_linear truncate", kernels.fp8_cast_up_linear, (1, ), lambda: (fp8(32, 32), fp8(32, 32)),
           lambda x, w: _dot(x, w.T), lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03,
           add_rounding="truncate"),
    launch("matmul_grid 64x48 on (2,2)", kernels.matmul_grid, (2, 2), lambda: (fp8(64, 64), fp8(64, 48)), _dot,
           lambda torch: torch.zeros(64, 48, dtype=torch.bfloat16), tolerance=0.03, N=48, matmul_unit="mxu0"),
    # Twins: keep_k_loop (the K loop stays a run-time loop) must give the same bits as unrolling it.
    launch("mm32 K=224 twin on mxu1", kernels.mm32, (1, ), lambda: (fp8(32, 224), fp8(224, 32)), _dot,
           lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03, twin=True, K=224,
           matmul_unit="mxu1"),
    # MXU0's error vs torch was measured up to 5.7% on mm32 at 7-32 K steps, MXU1's up to 1.1% (penguin-perfmodel@bb2d5cd,
    # --features rtl-numerics), hence 0.06 here.
    launch("mm32 K=224 twin on mxu0", kernels.mm32, (1, ), lambda: (fp8(32, 224), fp8(224, 32)), _dot,
           lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.06, twin=True, K=224,
           matmul_unit="mxu0"),
    # A chain seeded with a loaded BF16 tile: the seed joins the chain before its roundings (triton-atlas/tt.dot:f8.seed),
    # so the error against torch's seed-plus-f32-product is the chain's, as for mm32.
    launch("acc_seeded_k_loop K=128 twin on mxu1", kernels.acc_seeded_k_loop, (1, ), lambda:
           (fp8(32, 128), fp8(128, 32), bf16(32, 32)), lambda a, b, s: _dot(a, b) + s.float(),
           lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03, twin=True, interlocked=True, K=128,
           matmul_unit="mxu1"),
    launch("dot_plus_loaded on mxu1", kernels.dot_plus_loaded, (1, ), lambda: (fp8(32, 32), fp8(32, 32), bf16(32, 32)),
           lambda a, b, s: _dot(a, b) + s.float(), lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16),
           tolerance=0.03, interlocked=True, matmul_unit="mxu1"),
    launch("mm_block 64x64 K=128 twin on mxu1", kernels.mm_block, (1, ), lambda: (fp8(64, 128), fp8(128, 64)), _dot,
           lambda torch: torch.zeros(64, 64, dtype=torch.bfloat16), tolerance=0.03, twin=True, BM=64, BN=64, K=128,
           matmul_unit="mxu1"),
    # The loop's tiles from a DRAM panel (panel_dram_base) instead of one input slot per tile: at K=2048 that is 128
    # slots unrolled, none in the window with the panel. 0xA0000000 is free DRAM of this launcher (the test image holds
    # only the slot windows), not an address of any real kit. The unrolled program compiles at both K (128 and 352
    # slots in the model), so the twin is the unrolled one. The error vs torch grows with K: 0.58 of 1.09 allowed at
    # K=2048 and 1.66 at K=5632, where 0.04 allows 2.32 (penguin-perfmodel, rtl-numerics).
    launch("mm32 K=2048 twin on mxu1, panel", kernels.mm32, (1, ), lambda: (fp8(32, 2048), fp8(2048, 32)), _dot,
           lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03, twin=True,
           loop_kw=dict(panel_dram_base=0xA0000000), K=2048, matmul_unit="mxu1"),
    launch("mm32 K=5632 twin on mxu1, panel", kernels.mm32, (1, ), lambda: (fp8(32, 5632), fp8(5632, 32)), _dot,
           lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.04, twin=True,
           loop_kw=dict(panel_dram_base=0xA0000000), K=5632, matmul_unit="mxu1"),
    # Four output tiles share two A and two W streams: each is stored once in the panel.
    launch("mm_block 64x64 K=128 twin on mxu1, panel", kernels.mm_block, (1, ), lambda: (fp8(64, 128), fp8(128, 64)),
           _dot, lambda torch: torch.zeros(64, 64, dtype=torch.bfloat16), tolerance=0.03, twin=True,
           loop_kw=dict(panel_dram_base=0xA0000000), BM=64, BN=64, K=128, matmul_unit="mxu1"),
    # A BK > 32 block is BK / 32 K32 tiles: each operand's slot index repeats every BK / 32 K32 steps.
    launch("mm_block 32x32 K=256 BK=64 twin on mxu1", kernels.mm_block, (1, ), lambda: (fp8(32, 256), fp8(256, 32)),
           _dot, lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03, twin=True, BM=32, BN=32,
           K=256, BK=64, matmul_unit="mxu1"),
    launch("mm_block 32x32 K=256 BK=128 twin on mxu1", kernels.mm_block, (1, ), lambda: (fp8(32, 256), fp8(256, 32)),
           _dot, lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03, twin=True, BM=32, BN=32,
           K=256, BK=128, matmul_unit="mxu1"),
    launch("mm_block 64x64 K=256 BK=64 twin on mxu1", kernels.mm_block, (1, ), lambda: (fp8(64, 256), fp8(256, 64)),
           _dot, lambda torch: torch.zeros(64, 64, dtype=torch.bfloat16), tolerance=0.03, twin=True, interlocked=True,
           BM=64, BN=64, K=256, BK=64, matmul_unit="mxu1"),
    # With a panel the body is one K32 step for any BK.
    launch("mm_block 32x32 K=256 BK=64 twin on mxu1, panel", kernels.mm_block, (1, ), lambda:
           (fp8(32, 256), fp8(256, 32)), _dot, lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03,
           twin=True, loop_kw=dict(panel_dram_base=0xA0000000), BM=32, BN=32, K=256, BK=64, matmul_unit="mxu1"),
    launch("mm_block 32x32 K=256 BK=128 twin on mxu1, panel", kernels.mm_block, (1, ), lambda:
           (fp8(32, 256), fp8(256, 32)), _dot, lambda torch: torch.zeros(32, 32, dtype=torch.bfloat16), tolerance=0.03,
           twin=True, loop_kw=dict(panel_dram_base=0xA0000000), BM=32, BN=32, K=256, BK=128, matmul_unit="mxu1"),
    # A window stream and a panel stream together at BK = 64 (the window stream's period is 2).
    launch("mm_pinned 32x64 K=256 BK=64 twin on mxu1, panel", kernels.mm_pinned, (1, ), lambda:
           (fp8(32, 256), fp8(256, 64)), _pinned, lambda torch: torch.zeros(32, 96, dtype=torch.bfloat16),
           tolerance=0.03, twin=True, loop_kw=dict(panel_dram_base=0xA0000000), K=256, BK=64, matmul_unit="mxu1"),
]


def launch_skipped():
    """Why LAUNCHES can't run here, or None."""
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


def compare(name, cycles, out, expected, tolerance):
    """Prints the cycles and the largest error; returns a list of failure messages."""
    error = (out.float() - expected.float()).abs().max().item()
    limit = tolerance * expected.float().abs().max().item()
    print(f"     {cycles} cycles, max error {error:.4g} (allowed {limit:.4g})")
    if not cycles > 0:
        return [f"{name}: get_benchmarker reported {cycles} cycles"]
    return [f"{name}: max error {error} exceeds {limit}"] if error > limit else []


def check_launch(r):
    """Returns a list of failure messages for the launch."""
    if r["interlocked"]:
        os.environ["TRITON_ATLAS_PERFMODEL_INTERLOCKED"] = "1"
        try:
            return check_launch_run(r)
        finally:
            del os.environ["TRITON_ATLAS_PERFMODEL_INTERLOCKED"]
    return check_launch_run(r)


def check_launch_run(r):
    """check_launch's body: the failure messages for the launch."""
    import torch
    from triton.runtime import driver
    torch.manual_seed(0)
    inputs = r["inputs"]()
    bench = driver.active.get_benchmarker()
    failures = []
    if r["twin"]:
        outs = {}
        for keep in (False, True):
            outs[keep] = r["out"](torch)
            options = dict(keep_k_loop=keep, **(r["loop_kw"] if keep else {}))
            cycles = bench(lambda: r["fn"][r["grid"]](*inputs, outs[keep], **options, **r["constexprs"]))
            print(f"     keep_k_loop={keep}: {cycles} cycles")
        out = outs[True]
        if not torch.equal(outs[False].view(torch.uint16), out.view(torch.uint16)):
            failures.append(f"{r['name']}: keep_k_loop=True output differs in bits from the unrolled program")
    else:
        out = r["out"](torch)
        cycles = bench(lambda: r["fn"][r["grid"]](*inputs, out, **r["constexprs"]))
    return failures + compare(r["name"], cycles, out, r["reference"](*inputs), r["tolerance"])


# Whole models from examples/inductor_models.py, compiled with torch.compile(backend="atlas", dynamic=False) and run on
# penguin-perfmodel. Each dot's operands are quantized to FP8 with exponents 0 (the models' values are of order 1).
# `tolerance` is a fraction of the eager output's largest magnitude. Measured max error against the eager BF16 model
# (seeded weights and input): mlp1 0.0938 (0.048 of the maximum), mlp2 0.0449 (0.052), mlp3 0.0291
# (0.064), all under 0.08. The error is FP8's 3-bit mantissa on each operand plus the MXU's BF16 accumulator; relative
# to the output it grows with depth. mlp1's pre-activations are negative for 48% of the elements (minimum -2.2), so a
# missing ReLU there would be an error of that size, far above the tolerance. The dots' site keys come from the
# backend's dump mode. add_rounding="truncate": under the default rne, the pinned penguin-perfmodel stops every mlp
# kernel at a VMEM bank conflict ("dma.load ... VmemBank(2) taken") in a schedule the pinned atlas-mlir made, a
# mismatch between the two pins; run with the model's --interlocked option, the rne kernels finish and match.
INDUCTOR_LAUNCHES = [
    dict(name="inductor mlp1", model="mlp1", tolerance=0.08),
    dict(name="inductor mlp2", model="mlp2", tolerance=0.08),
    dict(name="inductor mlp3", model="mlp3", tolerance=0.08),
]


def check_inductor_launch(r):
    """Returns a list of failure messages for the model launch."""
    import torch
    from triton.runtime import driver
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
    import inductor_models
    with tempfile.TemporaryDirectory() as dump:
        inductor_models.compile_to(r["model"], dump)
        sites = [line for f in sorted(Path(dump).glob("*.dot-sites.txt")) for line in f.read_text().split()]
    options = {
        "add_rounding": "truncate", "dot_bf16_operands": "quantize_fp8", "dot_fp8_scales":
        [(site, 0, 0) for site in sites]
    }
    model, x = inductor_models.build(r["model"])
    torch._dynamo.reset()
    with torch.no_grad():
        compiled = torch.compile(model, backend="atlas", dynamic=False, options=options)
        out = compiled(x)
        cycles = driver.active.get_benchmarker()(lambda: compiled(x))
        expected = model(x)
    return compare(r["name"], cycles, out, expected, r["tolerance"])


def check_overlap_refused():
    """A kernel without program IDs, launched on two programs, would have both write the same tile: refused."""
    import torch
    x = bf16(64, 16)
    try:
        kernels.add_64x16[(2, )](x, torch.zeros_like(x))
    except ValueError as error:
        return [] if "both write" in str(error) else [f"overlap: unexpected error {error}"]
    return ["overlap: add_64x16 on grid (2,) was not refused"]


def check_autotune():
    """@triton.autotune over a block size (BM) and matmul_unit, ranked by model cycles. One config sets
    f32_arithmetic="refuse", which the kernel's f32 scale makes the compiler refuse: it must rank last, not abort the
    tuning, while a plain call of that config still raises. One config (SCALE=0.25) computes wrong values with the
    cycles of a good one: a post_hook that checks the output must rank it last, and runs once per config."""
    import warnings
    import torch
    from triton.runtime import driver
    from triton_atlas_backend.compiler import AtlasUnsupportedError
    from triton_atlas_backend.driver import AtlasValueMismatch
    torch.manual_seed(0)
    a, b = fp8(64, 32), fp8(32, 32)
    refused = dict(BM=32, f32_arithmetic="refuse")
    good = [dict(BM=bm, matmul_unit=unit) for bm in (32, 64) for unit in ("mxu0", "mxu1")]
    wrong = dict(BM=64, matmul_unit="mxu0", SCALE=0.25)
    configs = [wrong, *good, refused]
    out = torch.zeros(64, 32, dtype=torch.bfloat16)

    # The expected output: a good config's plain run, itself checked once against torch.
    expected = torch.zeros_like(out)
    kernels.matmul_scaled[(2, )](a, b, expected, **good[0])
    failures = []
    torch_ref = (a.float() @ b.float()) * 0.5
    atol = 0.05 * torch_ref.abs().max().item()
    if (expected.float() - torch_ref).abs().max().item() > atol:
        failures.append("autotune: the good config's output is not within 5% of torch's")
    calls = [0]

    def check(nargs, exception=None):
        calls[0] += 1
        if exception is not None:  # a refused or stopped config: its own error is the answer
            return
        if not torch.allclose(nargs["C"].float(), expected.float(), rtol=0.05, atol=atol):
            raise AtlasValueMismatch(
                f"output differs from the expected values (BM={nargs['BM']}, SCALE={nargs.get('SCALE', 0.5)})")

    tuned = triton.autotune([triton.Config(kw) for kw in configs], key=[], reset_to_zero=["C"],
                            post_hook=check)(kernels.matmul_scaled)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tuned[lambda meta: (64 // meta["BM"], )](a, b, out)
    best = tuned.best_config.kwargs
    bench = driver.active.get_benchmarker()
    cycles = [
        bench(lambda kw=kw: kernels.matmul_scaled[(64 // kw["BM"], )](a, b, torch.zeros_like(out), **kw))
        for kw in [*good, wrong]
    ]
    good_cycles, wrong_cycles = cycles[:-1], cycles[-1]
    print(f"     cycles {dict(zip(map(str, good), good_cycles))}, wrong {wrong_cycles}, picked {best}")
    if best not in good or good_cycles[good.index(best)] != min(good_cycles):
        failures.append(f"autotune picked {best}, not the good config with the fewest cycles ({min(good_cycles)})")
    if len(set(good_cycles)) == 1:
        failures.append("autotune: every config has the same cycles, so the test shows nothing")
    if wrong_cycles > min(good_cycles):
        failures.append(f"autotune: the wrong config ({wrong_cycles} cycles) is slower than the best good one "
                        f"({min(good_cycles)}), so the check is not what keeps it from winning")
    if not any("AtlasValueMismatch" in str(w.message) for w in caught):
        failures.append("autotune: no warning for the config that fails the check")
    if not any("AtlasUnsupportedError" in str(w.message) for w in caught):
        failures.append("autotune: no warning for the refused config")
    if calls[0] != len(configs):
        failures.append(f"autotune: the post_hook ran {calls[0]} times for {len(configs)} configs")
    try:
        kernels.matmul_scaled[(2, )](a, b, out, **refused)
    except AtlasUnsupportedError:
        pass
    else:
        failures.append("autotune: a plain call of the refused config did not raise")
    return failures


def make_ttir(r):
    """Triton's front end plus our backend's ttir stage, as text; for a file row, the file's text."""
    if "file" in r:
        text = r["file"].read_text()
        return text.replace("module {", 'module attributes {ttatlas.add_rounding = "truncate"} {', 1)
    backend = make_backend(TARGET)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    src = ASTSource(fn=r["fn"], signature=r["signature"], constexprs=r["constexprs"])
    mod = src.make_ir(TARGET, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
    mod = backend.make_ttir(mod, {}, options)
    return mod.str_nodebug() if hasattr(mod, "str_nodebug") else str(mod)


def run_stage(opt, path, k):
    """Runs stages 1..k on the TTIR file; returns None on success, else the first error line."""
    p = subprocess.run([opt, path, *STAGES[k], f"--ttatlas-verify-contract=stage={k}", "-o", os.devnull],
                       capture_output=True, text=True)
    if p.returncode == 0:
        return None
    if p.returncode < 0:  # killed by a signal: a crash, whose first line is LLVM's bug-report banner
        return f"crashed (signal {-p.returncode})"
    return next((line for line in p.stderr.splitlines() if "error:" in line), p.stderr.strip() or "(no output)")


def check_row(opt, r, tmp):
    """Returns a list of failure messages for the row (empty when it behaves as the table says)."""
    if r["passes_ok"] < LAST and not r["first_error"]:
        return [f"{r['name']}: the table says it stops after stage {r['passes_ok']} but gives no first_error"]
    path = os.path.join(tmp, r["name"].replace("/", "_") + ".ttir.mlir")
    with open(path, "w") as f:
        f.write(make_ttir(r))
    failures = []
    passed = ORDER.index(r["passes_ok"]) + 1 if r["passes_ok"] else 0  # how many stages must pass
    for i, k in enumerate(ORDER):
        err = run_stage(opt, path, k)
        if i < passed and err is not None:
            failures.append(f"{r['name']}: stage {k} should pass but fails: {err}")
            break
        if i == passed:
            if err is None:
                failures.append(f"{r['name']}: stage {k} should fail (/{r['first_error']}/) but passes; "
                                f"raise passes_ok in the table")
            elif not re.search(r["first_error"], err):
                failures.append(f"{r['name']}: stage {k} fails with an unexpected error: {err}")
            break
    if r["passes_ok"] == LAST and "fn" in r:
        # MLIR prints its diagnostics to the process's stderr, not into the exception, so capture fd 2 to show it.
        with tempfile.TemporaryFile(mode="w+") as log:
            saved = os.dup(2)
            os.dup2(log.fileno(), 2)
            try:
                compiled = triton.compile(ASTSource(fn=r["fn"], signature=r["signature"], constexprs=r["constexprs"]),
                                          target=TARGET)
                error = None
            except Exception as e:  # noqa: BLE001 (any compile failure is a test failure)
                error = f"{type(e).__name__}: {str(e).splitlines()[0]}"
            finally:
                os.dup2(saved, 2)
                os.close(saved)
            log.seek(0)
            stderr = log.read()
        if error is not None:
            sys.stderr.write(stderr)
            failures.append(f"{r['name']}: triton.compile failed: {error}")
        elif not compiled.asm.get("atlas_virtual"):
            failures.append(f"{r['name']}: triton.compile gave no atlas_virtual output")
    return failures


def main():
    opt = shutil.which("triton-atlas-opt")
    if opt is None:
        sys.exit("triton-atlas-opt not on PATH (build it, then source env.sh)")
    tmp = tempfile.mkdtemp(prefix="ttatlas-from-jit-ttir-")
    failures = []
    # Every fixture has a row, and every row's file exists.
    files = {r["file"] for r in FILE_ROWS}
    for path in sorted(INDUCTOR_INPUTS.rglob("*.ttir.mlir")):
        if path not in files:
            failures.append(f"{path.relative_to(INDUCTOR_INPUTS)}: no row in FILE_ROWS")
    failures += [f"{r['name']}: file missing" for r in FILE_ROWS if not r["file"].is_file()]
    for r in [*ROWS, *(r for r in FILE_ROWS if r["file"].is_file())]:
        got = check_row(opt, r, tmp)
        print(("FAIL " if got else "ok   ") + r["name"])
        failures += got
    shutil.rmtree(tmp, ignore_errors=True)
    skipped = launch_skipped()
    if skipped:
        print(f"skip launches: {skipped}")
    else:
        # The driver reads the target when Triton first asks for it, which nothing above has done.
        os.environ["TRITON_ATLAS_TARGET"] = "npu"
        for r in LAUNCHES:
            got = check_launch(r)
            print(("FAIL " if got else "ok   ") + "launch " + r["name"])
            failures += got
        for r in INDUCTOR_LAUNCHES:
            try:
                got = check_inductor_launch(r)
            except Exception as e:  # noqa: BLE001 (a refusal or crash is the launch's result)
                # Dynamo wraps the cause; its message's first line that isn't Dynamo's own is the cause's.
                cause = e.__cause__ or e
                lines = [
                    line for line in str(cause).splitlines()
                    if line.strip() and not line.startswith(("Set TORCHDYNAMO", "backend="))
                ]
                got = [f"{r['name']}: {type(cause).__name__}: {lines[0] if lines else ''}"]
            print(("FAIL " if got else "ok   ") + "launch " + r["name"])
            failures += got
        got = check_overlap_refused()
        print(("FAIL " if got else "ok   ") + "launch refuses overlapping programs")
        failures += got
        got = check_autotune()
        print(("FAIL " if got else "ok   ") + "autotune over block sizes and compile options")
        failures += got
    shutil.rmtree(os.environ["TRITON_CACHE_DIR"], ignore_errors=True)
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
