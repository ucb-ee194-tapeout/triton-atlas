#!/usr/bin/env python3
"""Tune equivalent Triton kernels with Atlas's real model-backed cycle count.

This is intentionally small enough to show live.  Each candidate is ordinary
``@triton.jit`` code.  Atlas's existing lowering heuristics (tiling, stream
scheduling, delays, slot assignment, and spilling) run for every candidate;
the tuner ranks the resulting programs by execution-driven npu_model cycles.

Run on BWRC from the repository root, after building the backend and Atlas
tools, with ``ATLAS_MODEL_ROOT`` and ``ATLAS_MLIR_ROOT`` set to the documented
model/compiler checkouts.  ``ATLAS_OOT_BIN_DIR`` and ``TRITON_ATLAS_OPT`` may
select the tool directories explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

import triton
import triton.language as tl

from triton_atlas_backend.autotune import AtlasAutotuner, Candidate
from triton_atlas_backend.boundary import pack_input_tile
from triton_atlas_backend.npu_model import MODEL_REVISION


@triton.jit
def baseline(A, B, C):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * 32 + cols[None, :])
    b = tl.load(B + rows[:, None] * 32 + cols[None, :])
    acc = tl.dot(a, b, tl.full((32, 32), 0.0, tl.float32))
    tl.store(C + rows[:, None] * 32 + cols[None, :], tl.maximum(acc, 0.0))


@triton.jit
def redundant_relu(A, B, C):
    """A legal but deliberately redundant implementation for the tuner."""
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * 32 + cols[None, :])
    b = tl.load(B + rows[:, None] * 32 + cols[None, :])
    acc = tl.dot(a, b, tl.full((32, 32), 0.0, tl.float32))
    acc = tl.maximum(acc, 0.0)
    acc = tl.maximum(acc, 0.0)
    tl.store(C + rows[:, None] * 32 + cols[None, :], acc)


@triton.jit
def triple_relu(A, B, C):
    """Another legal implementation with two redundant ReLU stages."""
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * 32 + cols[None, :])
    b = tl.load(B + rows[:, None] * 32 + cols[None, :])
    acc = tl.dot(a, b, tl.full((32, 32), 0.0, tl.float32))
    acc = tl.maximum(acc, 0.0)
    acc = tl.maximum(acc, 0.0)
    acc = tl.maximum(acc, 0.0)
    tl.store(C + rows[:, None] * 32 + cols[None, :], acc)


SIGNATURE = {"A": "*fp8e4nv", "B": "*fp8e4nv", "C": "*fp32"}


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


INPUTS = _deterministic_inputs()


def _initial_image(_candidate: Candidate, program: Mapping[str, Any]) -> bytes:
    """Pack host FP8 inputs and guards for one candidate's manifest."""
    manifest = json.loads(program["kernel_manifest"])
    input_base = manifest["dram_base"]["input"]
    output_base = manifest["dram_base"]["output"]
    model_base = input_base - 1024
    end = output_base + 2048 * len(manifest["outputs"]) + 1024
    image = bytearray(b"\xa5" * (end - model_base))
    for slot in manifest["inputs"]:
        packed = pack_input_tile(slot, INPUTS[slot["arg"]])
        offset = input_base + slot["index"] * 2048 - model_base
        image[offset:offset + len(packed)] = packed
    for slot in manifest["outputs"]:
        offset = output_base + slot["index"] * 2048 - model_base
        image[offset:offset + 2048] = b"\xcd" * 2048
    return bytes(image)


def _validate_guards(candidate: Candidate, program: Mapping[str, Any], memory: bytes) -> None:
    """Reject writes outside the declared output region before ranking cycles."""
    manifest = json.loads(program["kernel_manifest"])
    if len(manifest["inputs"]) != 2 or len(manifest["outputs"]) != 1:
        raise ValueError("demo expects two input slots and one output slot")
    input_base = manifest["dram_base"]["input"]
    output_base = manifest["dram_base"]["output"]
    model_base = input_base - 1024
    input_start = input_base - model_base
    output_end = output_base - model_base + 2048
    if any(byte != 0xA5 for byte in memory[:input_start]):
        raise ValueError(f"{candidate.name} modified the pre-kernel guard")
    if any(byte != 0xA5 for byte in memory[output_end:]):
        raise ValueError(f"{candidate.name} modified the post-kernel guard")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write the JSON tuning report here")
    parser.add_argument("--atlas-bin", type=Path, default=os.environ.get("ATLAS_OOT_BIN_DIR"))
    parser.add_argument("--triton-atlas-opt", type=Path, default=os.environ.get("TRITON_ATLAS_OPT"))
    args = parser.parse_args()
    candidates = [
        Candidate("baseline", baseline, SIGNATURE),
        Candidate("redundant_relu", redundant_relu, SIGNATURE),
        Candidate("triple_relu", triple_relu, SIGNATURE),
    ]
    tuner = AtlasAutotuner(
        candidates,
        atlas_bin=args.atlas_bin,
        triton_atlas_opt=args.triton_atlas_opt,
    )
    result = tuner.tune(_initial_image, validator=_validate_guards)
    report = result.as_dict()
    report["model_revision"] = MODEL_REVISION
    report["heuristic_pipeline"] = [
        "atlas-compile",
        "virtual scheduling",
        "DMA wait insertion",
        "stream scheduling and delay insertion",
        "slot assignment and spilling",
    ]
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "selected": {
            "name": result.selected.name,
            "cycles": result.selected.cycles,
        },
        "measurements": [
            {"name": item.name, "status": item.status, "cycles": item.cycles, "error": item.error}
            for item in result.measurements
        ],
        "model_revision": report["model_revision"],
        "report": str(args.report) if args.report else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
