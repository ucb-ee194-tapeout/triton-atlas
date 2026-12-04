#!/usr/bin/env python3
"""Run model-backed autotuning across small kernels used by larger models.

The matrix intentionally stays on static, single-tile kernels first.  This
lets us separate compiler support from model timing while exercising the same
boundary packing, guard checks, and candidate ranking as the demo.  It does
not compare model outputs against a numerical reference.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import triton
import triton.language as tl

from triton_atlas_backend.autotune import AtlasAutotuner, Candidate
from triton_atlas_backend.boundary import SLOT_BYTES, pack_inputs
from triton_atlas_backend.npu_model import MODEL_REVISION


def _deterministic_inputs():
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


@triton.jit
def add16(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    tl.store(Y + off, (tl.load(X + off).to(tl.float32) * 2.0).to(tl.bfloat16))


@triton.jit
def add16_reassociated(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    x = (x + 1.0) + (x - 1.0)
    tl.store(Y + off, x.to(tl.bfloat16))


@triton.jit
def mlp32(X, W, B, Y):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    x = tl.load(X + off)
    w = tl.load(W + off)
    bias = tl.load(B + rows).to(tl.float32)
    acc = tl.dot(x, tl.trans(w)) + bias[None, :]
    tl.store(Y + off, tl.maximum(acc, 0.0).to(tl.bfloat16))


@triton.jit
def mlp32_redundant_relu(X, W, B, Y):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    x = tl.load(X + off)
    w = tl.load(W + off)
    bias = tl.load(B + rows).to(tl.float32)
    acc = tl.dot(x, tl.trans(w)) + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    acc = tl.maximum(acc, 0.0)
    tl.store(Y + off, acc.to(tl.bfloat16))


@triton.jit
def row_reduce32(X, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    maximum = tl.max(x, axis=1)
    total = tl.sum(x - maximum[:, None], axis=1)
    tl.store(Y + rows, total.to(tl.bfloat16))


@triton.jit
def row_reduce32_reassociated(X, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    maximum = tl.max(x, axis=1)
    total = tl.sum(x - maximum[:, None], axis=1) + 0.0
    tl.store(Y + rows, total.to(tl.bfloat16))


@triton.jit
def softmax16(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    exponent = tl.exp(x - tl.max(x, axis=1)[:, None])
    probability = exponent * (1.0 / tl.sum(exponent, axis=1))[:, None]
    tl.store(Y + off, probability.to(tl.bfloat16))


@triton.jit
def softmax16_reassociated(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    exponent = tl.exp(x - tl.max(x, axis=1)[:, None])
    probability = exponent * (1.0 / tl.sum(exponent, axis=1))[:, None]
    tl.store(Y + off, (probability + 0.0).to(tl.bfloat16))


@triton.jit
def softmax32(X, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    exponent = tl.exp(x - tl.max(x, axis=1)[:, None])
    probability = exponent * (1.0 / tl.sum(exponent, axis=1))[:, None]
    tl.store(Y + off, probability.to(tl.bfloat16))


@triton.jit
def softmax32_reassociated(X, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    exponent = tl.exp(x - tl.max(x, axis=1)[:, None])
    probability = exponent * (1.0 / tl.sum(exponent, axis=1))[:, None]
    tl.store(Y + off, (probability + 0.0).to(tl.bfloat16))


@triton.jit
def exp16(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    tl.store(Y + off, tl.exp(tl.load(X + off).to(tl.float32)).to(tl.bfloat16))


@triton.jit
def exp16_reassociated(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    value = tl.exp(tl.load(X + off).to(tl.float32))
    tl.store(Y + off, (value + 0.0).to(tl.bfloat16))


@triton.jit
def recip16(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    tl.store(Y + off, (1.0 / tl.load(X + off).to(tl.float32)).to(tl.bfloat16))


@triton.jit
def recip16_reassociated(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    off = rows[:, None] * 16 + cols[None, :]
    value = 1.0 / tl.load(X + off).to(tl.float32)
    tl.store(Y + off, (value + 0.0).to(tl.bfloat16))


# The following families mirror the small dense kernels that dominate a
# vision-language-action policy: QK^T score formation, residual paths,
# normalization, patch projection, and the action MLP head.  They stay at one
# 32x32 tile so a failure identifies compiler coverage rather than a large
# model's launch/grid plumbing.
@triton.jit
def attention_qk32(Q, K, S):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    q = tl.load(Q + off)
    k = tl.load(K + off)
    scores = tl.dot(q, tl.trans(k)) * 0.1767766953
    tl.store(S + off, scores.to(tl.bfloat16))


@triton.jit
def attention_qk32_reassociated(Q, K, S):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    q = tl.load(Q + off)
    k = tl.load(K + off)
    scores = tl.dot(q, tl.trans(k))
    scores = (scores + 0.0) * 0.1767766953
    tl.store(S + off, scores.to(tl.bfloat16))


@triton.jit
def residual32(X, Skip, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    skip = tl.load(Skip + off).to(tl.float32)
    tl.store(Y + off, (x + skip).to(tl.bfloat16))


@triton.jit
def residual32_reassociated(X, Skip, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    skip = tl.load(Skip + off).to(tl.float32)
    value = (x + 0.0) + skip
    tl.store(Y + off, value.to(tl.bfloat16))


@triton.jit
def layernorm_center32(X, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    mean = tl.sum(x, axis=1) * (1.0 / 32.0)
    centered = x - mean[:, None]
    tl.store(Y + off, centered.to(tl.bfloat16))


@triton.jit
def layernorm_center32_reassociated(X, Y):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    off = rows[:, None] * 32 + cols[None, :]
    x = tl.load(X + off).to(tl.float32)
    mean = (tl.sum(x, axis=1) + 0.0) * (1.0 / 32.0)
    centered = (x + 0.0) - mean[:, None]
    tl.store(Y + off, centered.to(tl.bfloat16))


@triton.jit
def patch_projection32(X, W, Y):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    x = tl.load(X + off)
    w = tl.load(W + off)
    projected = tl.dot(x, tl.trans(w))
    tl.store(Y + off, tl.maximum(projected, 0.0).to(tl.bfloat16))


@triton.jit
def patch_projection32_redundant_relu(X, W, Y):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    x = tl.load(X + off)
    w = tl.load(W + off)
    projected = tl.dot(x, tl.trans(w))
    projected = tl.maximum(projected, 0.0)
    tl.store(Y + off, tl.maximum(projected, 0.0).to(tl.bfloat16))


@triton.jit
def action_head32(X, W, Bias, Y):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    x = tl.load(X + off)
    w = tl.load(W + off)
    bias = tl.load(Bias + rows).to(tl.float32)
    action = tl.dot(x, tl.trans(w)) + bias[None, :]
    tl.store(Y + off, action.to(tl.bfloat16))


@triton.jit
def action_head32_reassociated(X, W, Bias, Y):
    rows = tl.arange(0, 32)
    off = rows[:, None] * 32 + rows[None, :]
    x = tl.load(X + off)
    w = tl.load(W + off)
    bias = tl.load(Bias + rows).to(tl.float32)
    action = (tl.dot(x, tl.trans(w)) + 0.0) + bias[None, :]
    tl.store(Y + off, action.to(tl.bfloat16))


@dataclass(frozen=True)
class Workload:
    name: str
    candidates: tuple[Candidate, ...]
    inputs: Mapping[int, bytes]


def _add16_workload() -> Workload:
    values = [0x3F80, 0x3F00, 0xBF80, 0x3E80] * 64
    source = b"".join(value.to_bytes(2, "little") for value in values)
    signature = {"X": "*bf16", "Y": "*bf16"}
    return Workload(
        "add16",
        (Candidate("add16", add16, signature), Candidate("add16_reassociated", add16_reassociated, signature)),
        {0: source},
    )


def _mlp_workload() -> Workload:
    x, w = _deterministic_inputs()
    bias = b"".join(value.to_bytes(2, "little") for value in [0x3F80, 0xBF00, 0x3E80, 0x0000] * 8)
    signature = {"X": "*fp8e4nv", "W": "*fp8e4nv", "B": "*bf16", "Y": "*bf16"}
    return Workload(
        "mlp32",
        (Candidate("mlp32", mlp32, signature), Candidate("mlp32_redundant_relu", mlp32_redundant_relu, signature)),
        {0: x, 1: w, 2: bias},
    )


def _row_reduce_workload() -> Workload:
    values = [0x3F80, 0x3F00, 0xBF80, 0x3E80] * 256
    source = b"".join(value.to_bytes(2, "little") for value in values)
    signature = {"X": "*bf16", "Y": "*bf16"}
    return Workload(
        "row_reduce32",
        (
            Candidate("row_reduce32", row_reduce32, signature),
            Candidate("row_reduce32_reassociated", row_reduce32_reassociated, signature),
        ),
        {0: source},
    )


def _softmax_workload() -> Workload:
    values = [0x0000, 0x3D80, 0xBD80, 0x3E80] * 64
    source = b"".join(value.to_bytes(2, "little") for value in values)
    signature = {"X": "*bf16", "Y": "*bf16"}
    return Workload(
        "softmax16",
        (
            Candidate("softmax16", softmax16, signature),
            Candidate("softmax16_reassociated", softmax16_reassociated, signature),
        ),
        {0: source},
    )


def _softmax32_workload() -> Workload:
    values = [0x0000, 0x3D80, 0xBD80, 0x3E80] * 256
    source = b"".join(value.to_bytes(2, "little") for value in values)
    signature = {"X": "*bf16", "Y": "*bf16"}
    return Workload(
        "softmax32",
        (
            Candidate("softmax32", softmax32, signature),
            Candidate("softmax32_reassociated", softmax32_reassociated, signature),
        ),
        {0: source},
    )


def _exp_workload() -> Workload:
    values = [0x0000, 0x3D80, 0xBD80, 0x3E80] * 64
    source = b"".join(value.to_bytes(2, "little") for value in values)
    signature = {"X": "*bf16", "Y": "*bf16"}
    return Workload(
        "exp16",
        (Candidate("exp16", exp16, signature), Candidate("exp16_reassociated", exp16_reassociated, signature)),
        {0: source},
    )


def _recip_workload() -> Workload:
    values = [0x3F80, 0x3F00, 0x3E80, 0x4000] * 64
    source = b"".join(value.to_bytes(2, "little") for value in values)
    signature = {"X": "*bf16", "Y": "*bf16"}
    return Workload(
        "recip16",
        (Candidate("recip16", recip16, signature), Candidate("recip16_reassociated", recip16_reassociated, signature)),
        {0: source},
    )


def _bf16_matrix(seed: int = 0) -> bytes:
    values = [0x3F80, 0x3F00, 0xBF80, 0x3E80]
    return b"".join(value.to_bytes(2, "little") for value in (values[(i + seed) % len(values)] for i in range(1024)))


def _attention_qk_workload() -> Workload:
    q, k = _deterministic_inputs()
    signature = {"Q": "*fp8e4nv", "K": "*fp8e4nv", "S": "*bf16"}
    return Workload(
        "attention_qk32",
        (
            Candidate("attention_qk32", attention_qk32, signature),
            Candidate("attention_qk32_reassociated", attention_qk32_reassociated, signature),
        ),
        {0: q, 1: k},
    )


def _residual_workload() -> Workload:
    signature = {"X": "*bf16", "Skip": "*bf16", "Y": "*bf16"}
    return Workload(
        "residual32",
        (
            Candidate("residual32", residual32, signature),
            Candidate("residual32_reassociated", residual32_reassociated, signature),
        ),
        {0: _bf16_matrix(), 1: _bf16_matrix(1)},
    )


def _layernorm_workload() -> Workload:
    signature = {"X": "*bf16", "Y": "*bf16"}
    return Workload(
        "layernorm_center32",
        (
            Candidate("layernorm_center32", layernorm_center32, signature),
            Candidate("layernorm_center32_reassociated", layernorm_center32_reassociated, signature),
        ),
        {0: _bf16_matrix()},
    )


def _patch_projection_workload() -> Workload:
    x, w = _deterministic_inputs()
    signature = {"X": "*fp8e4nv", "W": "*fp8e4nv", "Y": "*bf16"}
    return Workload(
        "patch_projection32",
        (
            Candidate("patch_projection32", patch_projection32, signature),
            Candidate("patch_projection32_redundant_relu", patch_projection32_redundant_relu, signature),
        ),
        {0: x, 1: w},
    )


def _action_head_workload() -> Workload:
    x, w = _deterministic_inputs()
    bias = b"".join(value.to_bytes(2, "little") for value in [0x3F80, 0xBF00, 0x3E80, 0x0000] * 8)
    signature = {"X": "*fp8e4nv", "W": "*fp8e4nv", "Bias": "*bf16", "Y": "*bf16"}
    return Workload(
        "action_head32",
        (
            Candidate("action_head32", action_head32, signature),
            Candidate("action_head32_reassociated", action_head32_reassociated, signature),
        ),
        {0: x, 1: w, 2: bias},
    )


def all_workloads() -> tuple[Workload, ...]:
    """Return the catalog without compiling or running any candidate."""
    return (
        _add16_workload(),
        _mlp_workload(),
        _row_reduce_workload(),
        _softmax_workload(),
        _softmax32_workload(),
        _exp_workload(),
        _recip_workload(),
        _attention_qk_workload(),
        _residual_workload(),
        _layernorm_workload(),
        _patch_projection_workload(),
        _action_head_workload(),
    )


def _initial_image(workload: Workload, program: Mapping[str, Any]) -> bytes:
    manifest = json.loads(program["kernel_manifest"])
    input_base = manifest["dram_base"]["input"]
    output_base = manifest["dram_base"]["output"]
    model_base = input_base - 1024
    end = output_base + SLOT_BYTES * len(manifest["outputs"]) + 1024
    image = bytearray(b"\xa5" * (end - model_base))
    image[input_base - model_base:output_base - model_base] = pack_inputs(manifest, workload.inputs)
    output_bytes = SLOT_BYTES * len(manifest["outputs"])
    output_offset = output_base - model_base
    image[output_offset:output_offset + output_bytes] = b"\xcd" * output_bytes
    return bytes(image)


def _guard_validator(_workload: Workload):
    def validate(_candidate: Candidate, program: Mapping[str, Any], memory: bytes) -> None:
        manifest = json.loads(program["kernel_manifest"])
        input_base = manifest["dram_base"]["input"]
        output_base = manifest["dram_base"]["output"]
        model_base = input_base - 1024
        output_end = output_base - model_base + SLOT_BYTES * len(manifest["outputs"])
        if len(memory) != output_end + 1024:
            raise ValueError("returned memory image has the wrong length")
        if any(byte != 0xA5 for byte in memory[:input_base - model_base]):
            raise ValueError("pre-kernel guard changed")
        if any(byte != 0xA5 for byte in memory[output_end:]):
            raise ValueError("post-kernel guard changed")

    return validate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--atlas-bin", type=Path, default=os.environ.get("ATLAS_OOT_BIN_DIR"))
    parser.add_argument("--triton-atlas-opt", type=Path, default=os.environ.get("TRITON_ATLAS_OPT"))
    parser.add_argument("--only", action="append", metavar="WORKLOAD",
                        help="run only named workload(s); repeat for a focused family")
    parser.add_argument("--list", action="store_true", help="list workload names and exit")
    args = parser.parse_args()
    workloads = all_workloads()
    if args.list:
        print("\n".join(workload.name for workload in workloads))
        return 0
    if args.only:
        selected = set(args.only)
        unknown = selected - {workload.name for workload in workloads}
        if unknown:
            parser.error("unknown workload(s): " + ", ".join(sorted(unknown)))
        workloads = tuple(workload for workload in workloads if workload.name in selected)
    reports = []
    for workload in workloads:
        tuner = AtlasAutotuner(workload.candidates, atlas_bin=args.atlas_bin, triton_atlas_opt=args.triton_atlas_opt)
        measurements = []
        try:
            result = tuner.tune(
                lambda _candidate, program: _initial_image(workload, program),
                validator=_guard_validator(workload),
                on_measurement=measurements.append,
                collect_statistics=True,
            )
            reports.append({
                "workload": workload.name,
                "status": "ok",
                "selected": {"name": result.selected.name, "cycles": result.selected.cycles},
                "measurements": [item.as_dict() for item in result.measurements],
            })
        except RuntimeError as error:
            reports.append({
                "workload": workload.name,
                "status": "no_valid_candidate",
                "error": str(error),
                "measurements": [item.as_dict() for item in measurements],
            })
    report = {"model_revision": MODEL_REVISION, "workloads": reports}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
