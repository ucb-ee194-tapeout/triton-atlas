"""Roofline accounting for Torch FX graphs and emitted Atlas programs.

The module deliberately exposes two separate baselines:

* ``analyze_fx`` estimates arithmetic intensity before lowering, from a Torch
  FX graph's tensor metadata.  Its byte count is an operator-traffic estimate:
  every tensor operand is read and every tensor result is written.  This is a
  conservative upper bound when a later compiler pass fuses or keeps values in
  registers.
* ``analyze_program`` counts floating-point work in the emitted Atlas stream
  and uses the kernel manifest for the actual DRAM slot bytes.  With a measured
  cycle count it reports one-MXU FLOP utilization.

The default peak is intentionally explicit and configurable.  It describes a
single saturated 32x32 MXU0: 1024 MACs/cycle, or 2048 FLOPs/cycle.  The DMA
rates and 500 MHz clock match atlas-mlir's pinned npu-model timing provider;
they are not a claim about a different RTL revision.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class RooflineSpec:
    """Hardware assumptions used by both roofline baselines."""

    tile_size: int = 32
    active_mxu_units: int = 1
    mxu_macs_per_cycle: int = 32 * 32
    clock_mhz: float = 500.0
    dram_read_mb_s: float = 682.0
    dram_write_mb_s: float = 738.0

    @property
    def mxu_flops_per_cycle(self) -> float:
        return float(self.active_mxu_units * self.mxu_macs_per_cycle * 2)

    @property
    def dram_read_bytes_per_cycle(self) -> float:
        return self.dram_read_mb_s / self.clock_mhz

    @property
    def dram_write_bytes_per_cycle(self) -> float:
        return self.dram_write_mb_s / self.clock_mhz

    @property
    def mxu_tile_flops(self) -> int:
        return 2 * self.tile_size**3


@dataclasses.dataclass(frozen=True)
class OpEstimate:
    name: str
    target: str
    flops: int
    bytes_read: int
    bytes_written: int
    supported: bool = True
    reason: str = ""

    @property
    def bytes_total(self) -> int:
        return self.bytes_read + self.bytes_written

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"bytes_total": self.bytes_total}


@dataclasses.dataclass
class RooflineReport:
    source: str
    baseline: str
    flops: int
    bytes_read: int
    bytes_written: int
    spec: RooflineSpec
    measured_cycles: float | None = None
    operations: list[OpEstimate] = dataclasses.field(default_factory=list)
    unknown_operations: list[str] = dataclasses.field(default_factory=list)

    @property
    def bytes_total(self) -> int:
        return self.bytes_read + self.bytes_written

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / self.bytes_total if self.bytes_total else math.inf

    @property
    def compute_bound_cycles(self) -> float:
        return self.flops / self.spec.mxu_flops_per_cycle if self.flops else 0.0

    @property
    def memory_bound_cycles(self) -> float:
        read = self.bytes_read / self.spec.dram_read_bytes_per_cycle
        write = self.bytes_written / self.spec.dram_write_bytes_per_cycle
        return max(read, write)

    @property
    def roofline_cycles(self) -> float:
        return max(self.compute_bound_cycles, self.memory_bound_cycles)

    @property
    def roofline_flops_per_cycle(self) -> float:
        return self.flops / self.roofline_cycles if self.roofline_cycles else 0.0

    @property
    def achieved_flops_per_cycle(self) -> float | None:
        if self.measured_cycles is None or self.measured_cycles <= 0:
            return None
        return self.flops / self.measured_cycles

    @property
    def flop_utilization(self) -> float | None:
        achieved = self.achieved_flops_per_cycle
        return achieved / self.spec.mxu_flops_per_cycle if achieved is not None else None

    @property
    def roofline_efficiency(self) -> float | None:
        achieved = self.achieved_flops_per_cycle
        return achieved / self.roofline_flops_per_cycle if achieved is not None and self.roofline_flops_per_cycle else None

    def as_dict(self) -> dict[str, Any]:
        def finite(value: float | None) -> float | None:
            if value is None or math.isfinite(value):
                return value
            return None

        return {
            "source": self.source,
            "baseline": self.baseline,
            "flops": self.flops,
            "bytes_read": self.bytes_read,
            "bytes_written": self.bytes_written,
            "bytes_total": self.bytes_total,
            "arithmetic_intensity_flops_per_byte": finite(self.arithmetic_intensity),
            "compute_bound_cycles": self.compute_bound_cycles,
            "memory_bound_cycles": self.memory_bound_cycles,
            "roofline_cycles": self.roofline_cycles,
            "roofline_flops_per_cycle": self.roofline_flops_per_cycle,
            "measured_cycles": self.measured_cycles,
            "achieved_flops_per_cycle": self.achieved_flops_per_cycle,
            "one_mxu_flop_utilization": self.flop_utilization,
            "roofline_efficiency": self.roofline_efficiency,
            "spec": dataclasses.asdict(self.spec),
            "operations": [operation.as_dict() for operation in self.operations],
            "unknown_operations": self.unknown_operations,
        }


def _summary(source: str, baseline: str, operations: Sequence[OpEstimate], spec: RooflineSpec,
             measured_cycles: float | None = None) -> RooflineReport:
    return RooflineReport(
        source=source,
        baseline=baseline,
        flops=sum(item.flops for item in operations),
        bytes_read=sum(item.bytes_read for item in operations),
        bytes_written=sum(item.bytes_written for item in operations),
        spec=spec,
        measured_cycles=measured_cycles,
        operations=list(operations),
        unknown_operations=[item.name for item in operations if not item.supported],
    )


def _flatten(value: Any) -> Iterable[Any]:
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _flatten(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _flatten(item)
    else:
        yield value


def _shape(meta: Any) -> tuple[int, ...] | None:
    if meta is None:
        return None
    shape = getattr(meta, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(dim) for dim in shape)
    except (TypeError, ValueError):
        return None


def _dtype_bytes(dtype: Any) -> int:
    text = str(dtype).lower()
    if "float8" in text or "fp8" in text or "int8" in text or "uint8" in text or text.endswith("bool"):
        return 1
    if "float16" in text or "bfloat16" in text or "bf16" in text or "int16" in text:
        return 2
    if "float64" in text or "int64" in text:
        return 8
    return 4


def _numel(meta: Any) -> int | None:
    shape = _shape(meta)
    if shape is None:
        value = getattr(meta, "numel", None)
        try:
            return int(value() if callable(value) else value)
        except (TypeError, ValueError):
            return None
    return math.prod(shape)


def _tensor_bytes(meta: Any) -> int:
    count = _numel(meta)
    return count * _dtype_bytes(getattr(meta, "dtype", None)) if count is not None else 0


def _meta_for_node(node: Any, graph_module: Any = None) -> Any:
    meta = getattr(node, "meta", {}) or {}
    tensor_meta = meta.get("tensor_meta")
    if tensor_meta is not None:
        return tensor_meta
    value = meta.get("val")
    if value is not None:
        return value
    if getattr(node, "op", None) == "get_attr" and graph_module is not None:
        value = graph_module
        try:
            for part in str(node.target).split("."):
                value = getattr(value, part)
            return value
        except AttributeError:
            return None
    return None


def _target_name(node: Any) -> str:
    target = getattr(node, "target", "")
    if isinstance(target, str):
        return target
    module = getattr(target, "__module__", "")
    name = getattr(target, "__qualname__", getattr(target, "__name__", str(target)))
    return f"{module}.{name}" if module else name


def _matmul_flops(lhs: tuple[int, ...] | None, rhs: tuple[int, ...] | None) -> int | None:
    if not lhs or not rhs or len(lhs) < 2 or len(rhs) < 2 or lhs[-1] != rhs[-2]:
        return None
    batch = math.prod(torch_broadcast_shape(lhs[:-2], rhs[:-2]))
    return 2 * batch * lhs[-2] * rhs[-1] * lhs[-1]


def torch_broadcast_shape(lhs: Sequence[int], rhs: Sequence[int]) -> tuple[int, ...]:
    result: list[int] = []
    for left, right in zip(reversed(lhs), reversed(rhs)):
        if left not in (1, right) and right != 1:
            raise ValueError(f"incompatible broadcast dimensions {left} and {right}")
        result.append(max(left, right))
    tail = lhs[:-len(result)] if len(lhs) > len(result) else lhs[:0]
    head = rhs[:-len(result)] if len(rhs) > len(result) else rhs[:0]
    return tuple((*tail, *head, *reversed(result)))


def _tensor_inputs(node: Any, graph_module: Any) -> list[Any]:
    return [item for item in _flatten((getattr(node, "args", ()), getattr(node, "kwargs", {})))
            if hasattr(item, "op") and _meta_for_node(item, graph_module) is not None]


def _module_for_node(graph_module: Any, node: Any) -> Any:
    if graph_module is None or getattr(node, "op", None) != "call_module":
        return None
    try:
        return graph_module.get_submodule(node.target)
    except (AttributeError, KeyError):
        return None


def _estimate_fx_node(node: Any, graph_module: Any) -> OpEstimate | None:
    op = getattr(node, "op", "")
    if op not in ("call_function", "call_method", "call_module"):
        return None
    target = _target_name(node)
    output_meta = _meta_for_node(node, graph_module)
    output_count = _numel(output_meta) or 0
    inputs = _tensor_inputs(node, graph_module)
    input_metas = [_meta_for_node(item, graph_module) for item in inputs]
    bytes_read = sum(_tensor_bytes(meta) for meta in input_metas)
    bytes_written = _tensor_bytes(output_meta)
    lower = target.lower()
    flops: int | None = None
    module = _module_for_node(graph_module, node)

    if module is not None:
        class_name = type(module).__name__.lower()
        if class_name == "linear":
            in_features = int(module.in_features)
            flops = 2 * output_count * in_features + (output_count if module.bias is not None else 0)
            for parameter in (getattr(module, "weight", None), getattr(module, "bias", None)):
                bytes_read += _tensor_bytes(parameter)
        elif class_name.startswith("conv"):
            weight = getattr(module, "weight", None)
            weight_shape = _shape(weight)
            if weight_shape and len(weight_shape) >= 3:
                kernel = math.prod(weight_shape[2:])
                flops = 2 * output_count * (weight_shape[1] * kernel)
                bytes_read += _tensor_bytes(weight) + _tensor_bytes(getattr(module, "bias", None))
        elif class_name in {"relu", "gelu", "silu", "sigmoid", "tanh", "softmax"}:
            flops = output_count

    if flops is None and any(token in lower for token in ("matmul", ".mm", ".bmm", "dot")):
        if len(input_metas) >= 2:
            flops = _matmul_flops(_shape(input_metas[0]), _shape(input_metas[1]))
    if flops is None and "addmm" in lower:
        if len(input_metas) >= 2:
            flops = _matmul_flops(_shape(input_metas[-2]), _shape(input_metas[-1]))
            if flops is not None:
                flops += output_count
    if flops is None and "linear" in lower:
        if len(input_metas) >= 2:
            flops = _matmul_flops(_shape(input_metas[0]), _shape(input_metas[1]))
            if flops is not None:
                flops += output_count if len(input_metas) > 2 else 0
    if flops is None and any(token in lower for token in ("convolution", "conv2d", "conv1d", "conv3d")):
        if len(input_metas) >= 2:
            weight_shape = _shape(input_metas[1])
            if weight_shape and len(weight_shape) >= 3:
                flops = 2 * output_count * (weight_shape[1] * math.prod(weight_shape[2:]))
    if flops is None and any(token in lower for token in ("sum", "mean", "amax", "amin", "max", "min")):
        input_count = _numel(input_metas[0]) if input_metas else 0
        flops = max(0, (input_count or 0) - output_count)
    if flops is None and "softmax" in lower:
        # A softmax is not a literal FLOP primitive, but counting its
        # exp/sub/add/reciprocal/mul work as five floating operations keeps
        # the estimate visible and consistent across FX and Atlas reports.
        flops = 5 * output_count
    if flops is None and any(token in lower for token in (
            "add", "sub", "mul", "div", "maximum", "minimum", "relu", "exp", "exp2", "sqrt", "reciprocal",
            "sigmoid", "tanh", "gelu", "where")):
        flops = output_count

    if flops is None:
        return OpEstimate(node.name, target, 0, bytes_read, bytes_written, False, "no FLOP rule for this FX node")
    return OpEstimate(node.name, target, flops, bytes_read, bytes_written)


def analyze_fx(graph_module: Any, *, spec: RooflineSpec = RooflineSpec(), measured_cycles: float | None = None,
               strict: bool = False) -> RooflineReport:
    """Estimate a Torch FX graph from ``tensor_meta``/FakeTensor metadata."""
    graph = getattr(graph_module, "graph", graph_module)
    operations: list[OpEstimate] = []
    for node in getattr(graph, "nodes", graph):
        estimate = _estimate_fx_node(node, graph_module)
        if estimate is not None:
            operations.append(estimate)
    report = _summary("torch.fx", "fx_operator_traffic", operations, spec, measured_cycles)
    if strict and report.unknown_operations:
        raise ValueError("unsupported FX nodes: " + ", ".join(report.unknown_operations))
    return report


def _slot_bytes(slot: Mapping[str, Any]) -> int:
    return 1024 if str(slot.get("tile_dtype", "")).lower() in {"f8e4m3fn", "fp8", "f8e4nv"} else 2048


def _program_payload(program: Mapping[str, Any]) -> Mapping[str, Any]:
    if "instructions" in program:
        return program
    selected = program.get("selected")
    if isinstance(selected, Mapping) and isinstance(selected.get("program"), Mapping):
        return selected["program"]
    raise ValueError("program JSON needs instructions or selected.program")


def analyze_program(program: Mapping[str, Any], *, spec: RooflineSpec = RooflineSpec(),
                    measured_cycles: float | None = None, tile_bytes: int = 2048) -> RooflineReport:
    """Count FLOPs and boundary bytes in an atlas-emit ``program-json``."""
    program = _program_payload(program)
    operations: list[OpEstimate] = []
    for index, row in enumerate(program.get("instructions", ())):
        operation = str(row.get("operation", ""))
        fields = row.get("fields", {}) or {}
        flops = 0
        reason = ""
        if operation == "atlas.mxu_matmul":
            flops = spec.mxu_tile_flops
        elif operation == "atlas.vpu_binary":
            flops = spec.tile_size * spec.tile_size
        elif operation == "atlas.vpu_unary":
            flops = 0 if fields.get("kind") == "mov" else spec.tile_size * spec.tile_size
        elif operation == "atlas.vpu_reduce":
            kind = str(fields.get("kind", ""))
            lanes = spec.tile_size * (2 if kind.startswith("col_") else 1)
            outputs = spec.tile_size if kind.startswith("row_") else spec.tile_size // 2
            flops = max(0, lanes - 1) * outputs
        elif operation in {"atlas.dma", "atlas.mxu_push", "atlas.mxu_pop", "atlas.vpu_pack", "atlas.vpu_unpack",
                           "atlas.xlu_transpose", "atlas.vli"}:
            reason = "data movement or format conversion"
        else:
            reason = "control or scalar instruction"
        operations.append(OpEstimate(f"instruction_{index}", operation, flops, 0, 0, True, reason))

    manifest = program.get("kernel_manifest") or program.get("manifest")
    if isinstance(manifest, str):
        import json
        manifest = json.loads(manifest)
    if isinstance(manifest, Mapping):
        bytes_read = sum(_slot_bytes(slot) for slot in manifest.get("inputs", ()))
        bytes_written = sum(_slot_bytes(slot) for slot in manifest.get("outputs", ()))
    else:
        dma_loads = sum(1 for row in program.get("instructions", ())
                        if row.get("operation") == "atlas.dma" and (row.get("fields", {}) or {}).get("direction") == "load")
        dma_stores = sum(1 for row in program.get("instructions", ())
                         if row.get("operation") == "atlas.dma" and (row.get("fields", {}) or {}).get("direction") == "store")
        bytes_read, bytes_written = dma_loads * tile_bytes, dma_stores * tile_bytes
    report = _summary("atlas.program", "one_mxu0_saturated", operations, spec, measured_cycles)
    report.bytes_read = bytes_read
    report.bytes_written = bytes_written
    return report


def load_python_object(spec: str) -> Any:
    """Load ``/path/to/file.py:object`` for the FX command."""
    path, separator, name = spec.partition(":")
    if not separator or not name:
        raise ValueError("module must be written as /path/to/file.py:object")
    module_spec = importlib.util.spec_from_file_location("atlas_roofline_input", path)
    if module_spec is None or module_spec.loader is None:
        raise ValueError(f"cannot import {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    value = module
    for part in name.split("."):
        value = getattr(value, part)
    return value() if isinstance(value, type) else value
