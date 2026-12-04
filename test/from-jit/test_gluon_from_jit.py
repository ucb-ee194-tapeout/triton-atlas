# RUN: %PYTHON %s
# Compile real Gluon kernels through the Atlas frontend and shared pipeline.
import os
import subprocess
import tempfile

os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="ttatlas-gluon-")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.experimental import gluon  # noqa: E402
from triton.experimental.gluon import language as ttgl  # noqa: E402


@gluon.jit
def copy_16(X, Y, BLOCK: ttgl.constexpr, LAYOUT: ttgl.constexpr):
    offsets = ttgl.arange(0, BLOCK)
    ptrs = X + offsets
    value = ttgl.load(ttgl.set_auto_layout(ptrs, LAYOUT))
    ttgl.store(ttgl.set_auto_layout(Y + offsets, LAYOUT), value)


@gluon.jit
def add_16(X, Y, LAYOUT: ttgl.constexpr):
    rows = ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, LAYOUT))
    cols = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, LAYOUT))
    off = rows[:, None] * 16 + cols[None, :]
    value = ttgl.load(X + off).to(ttgl.float32)
    bias = ttgl.full((16, 16), 2.0, ttgl.float32, LAYOUT)
    ttgl.store(Y + off, (value + bias).to(ttgl.bfloat16))


@gluon.jit
def masked_add(X, Y, LAYOUT: ttgl.constexpr):
    rows = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, LAYOUT))
    cols = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, LAYOUT))
    off = rows[:, None] * 32 + cols[None, :]
    mask = (rows < 50)[:, None]
    value = ttgl.load(X + off, mask=mask, other=0.0).to(ttgl.float32)
    ttgl.store(Y + off, (value + value).to(ttgl.bfloat16), mask=mask)


@gluon.jit
def sum_rows(value):
    return ttgl.sum(value, axis=1)


@gluon.jit
def row_sum(X, Y, LAYOUT: ttgl.constexpr):
    rows = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, LAYOUT))
    cols = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, LAYOUT))
    value = ttgl.load(X + rows[:, None] * 16 + cols[None, :]).to(ttgl.float32)
    ttgl.store(Y + rows, (sum_rows(value) * 2.0).to(ttgl.bfloat16))


@gluon.jit
def row_max(X, Y, LAYOUT: ttgl.constexpr):
    rows = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, LAYOUT))
    cols = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, LAYOUT))
    value = ttgl.load(X + rows[:, None] * 64 + cols[None, :]).to(ttgl.float32)
    ttgl.store(Y + rows, ttgl.max(value, axis=1).to(ttgl.bfloat16))


@gluon.jit
def fp8_matmul(A, B, C, LAYOUT: ttgl.constexpr):
    rows = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, LAYOUT))
    cols = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, LAYOUT))
    off = rows[:, None] * 32 + cols[None, :]
    a = ttgl.convert_layout(ttgl.load(A + off), ttgl.DotOperandLayout(0, LAYOUT, 0))
    b = ttgl.convert_layout(ttgl.load(B + off), ttgl.DotOperandLayout(1, LAYOUT, 0))
    zero = ttgl.zeros((32, 32), ttgl.float32, LAYOUT)
    ttgl.store(C + off, ttgl.dot_fma(a, b, zero))


def compile_kernel(kernel, signature, **constexprs):
    source = gluon.GluonASTSource(kernel, signature={**signature, **dict.fromkeys(constexprs, "constexpr")},
                                  constexprs=constexprs)
    compiled = triton.compile(source, target=GPUTarget("atlas", "virtual", 1))
    assert b"ttatlas.kernel" in compiled.asm["atlas_virtual"], kernel.__name__
    return compiled


def check_helper_lowering(compiled, helper, atlas_op):
    glir = compiled.asm["glir"]
    assert f"tt.call @{helper}" in glir
    assert "tt.call" not in compiled.asm["ttir"]
    assert atlas_op.encode() in compiled.asm["atlas_virtual"]
    cli = subprocess.run(["triton-atlas-opt", "--ttatlas-gluon-pipeline"], input=glir, text=True, capture_output=True)
    assert cli.returncode == 0, cli.stderr
    assert "ttatlas.kernel" in cli.stdout
    assert atlas_op in cli.stdout


bf16_copy = {"X": "*bf16", "Y": "*bf16"}
matrix_layout = ttgl.BlockedLayout([1, 16], [1, 1], [1, 1], [1, 0])
compile_kernel(copy_16, bf16_copy, BLOCK=16, LAYOUT=ttgl.BlockedLayout([16], [1], [1], [0]))
addition = compile_kernel(add_16, bf16_copy, LAYOUT=matrix_layout)
assert "arith.constant dense<2.000000e+00>" in addition.asm["glir"]
assert "dense<2.000000e+00> : tensor<16x16xf32>" in addition.asm["ttir"]
compile_kernel(masked_add, bf16_copy, LAYOUT=matrix_layout)
reduction = compile_kernel(row_sum, bf16_copy, LAYOUT=matrix_layout)
check_helper_lowering(reduction, "triton.language.standard.sum", 'kind = "row_sum"')
assert "tt.reduce" in reduction.asm["ttir"]
maximum = compile_kernel(row_max, bf16_copy, LAYOUT=matrix_layout)
check_helper_lowering(maximum, "triton.language.standard.max", 'kind = "row_max"')
matmul = compile_kernel(fp8_matmul, {"A": "*fp8e4nv", "B": "*fp8e4nv", "C": "*fp32"}, LAYOUT=matrix_layout)
assert "ttg.convert_layout" in matmul.asm["glir"]
assert "ttg.convert_layout" not in matmul.asm["ttir"]
assert "tt.dot" in matmul.asm["ttir"]
check_helper_lowering(matmul, "triton.experimental.gluon.language._standard.zeros", "atlas.virtual_mxu_reset")

# One Gluon kernel also runs (TRITON_ATLAS_TARGET=npu, on penguin-perfmodel) when torch and the perfmodel binary are
# there (make setup.perfmodel); x + x is exact in BF16, so rows 0-49 must be exactly 2x and rows 50-63 untouched.
try:
    import torch
    from triton_atlas_backend import npu
    npu.perfmodel()
except (ImportError, RuntimeError) as error:
    print(f"skip launch: {error}")
else:
    # The driver reads the target when Triton first asks for it, which nothing above has done.
    os.environ["TRITON_ATLAS_TARGET"] = "npu"
    torch.manual_seed(0)
    x = torch.randn(64, 32).to(torch.bfloat16)
    y = torch.full((64, 32), 7.0, dtype=torch.bfloat16)
    masked_add[(1, )](x, y, LAYOUT=matrix_layout)
    assert torch.equal(y[:50], x[:50] * 2), (y[:50] - x[:50] * 2).abs().max()
    assert torch.equal(y[50:], torch.full((14, 32), 7.0, dtype=torch.bfloat16))
    print("ok   launch masked_add")
