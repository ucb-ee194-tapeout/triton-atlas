#!/usr/bin/env python3
"""Run the two Atlas roofline baselines.

Examples:

  python tools/roofline.py program --input build/autotune/program.json --cycles 3342
  python tools/roofline.py fx --module examples/model.py:Model --input-shape 1x3x224x224
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from triton_atlas_backend.roofline import RooflineSpec, analyze_fx, analyze_program, load_python_object


def _spec(args: argparse.Namespace) -> RooflineSpec:
    return RooflineSpec(
        tile_size=args.tile_size,
        active_mxu_units=args.active_mxu_units,
        mxu_macs_per_cycle=args.mxu_macs_per_cycle,
        clock_mhz=args.clock_mhz,
        dram_read_mb_s=args.dram_read_mb_s,
        dram_write_mb_s=args.dram_write_mb_s,
    )


def _add_hardware_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--active-mxu-units", type=int, default=1,
                        help="roofline baseline; keep at 1 for the agreed one-MXU peak")
    parser.add_argument("--mxu-macs-per-cycle", type=int, default=32 * 32)
    parser.add_argument("--clock-mhz", type=float, default=500.0)
    parser.add_argument("--dram-read-mb-s", type=float, default=682.0)
    parser.add_argument("--dram-write-mb-s", type=float, default=738.0)
    parser.add_argument("--cycles", type=float, help="measured cycles for utilization")


def _write(report: dict, output: str | None) -> None:
    text = json.dumps(report, indent=2) + "\n"
    if output:
        Path(output).write_text(text)
    print(text, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="kind", required=True)

    program = subparsers.add_parser("program", help="analyze atlas-emit --program-json output")
    program.add_argument("--input", type=Path, required=True)
    program.add_argument("--output", type=Path)
    program.add_argument("--tile-bytes", type=int, default=2048,
                         help="fallback bytes per DMA tile when no kernel manifest is present")
    _add_hardware_options(program)

    fx = subparsers.add_parser("fx", help="symbolically trace a Torch module and analyze its FX graph")
    fx.add_argument("--module", required=True, help="/path/to/model.py:object")
    fx.add_argument("--input-shape", action="append", default=[], metavar="DIMxDIM...",
                    help="repeat once per model input; ShapeProp runs with float32 zeros")
    fx.add_argument("--output", type=Path)
    fx.add_argument("--strict", action="store_true", help="fail if any FX operation lacks a FLOP rule")
    _add_hardware_options(fx)

    args = parser.parse_args(argv)
    spec = _spec(args)
    if args.kind == "program":
        report = analyze_program(json.loads(args.input.read_text()), spec=spec, measured_cycles=args.cycles,
                                 tile_bytes=args.tile_bytes)
    else:
        try:
            import torch
            from torch.fx.passes.shape_prop import ShapeProp
        except ImportError as error:
            raise SystemExit("FX roofline requires PyTorch: " + str(error)) from error
        model = load_python_object(args.module)
        if hasattr(model, "graph"):
            graph_module = model
        else:
            graph_module = torch.fx.symbolic_trace(model)
        if args.input_shape:
            inputs = [torch.zeros(tuple(int(d) for d in shape.split("x")), dtype=torch.float32)
                      for shape in args.input_shape]
            ShapeProp(graph_module).propagate(*inputs)
        report = analyze_fx(graph_module, spec=spec, measured_cycles=args.cycles, strict=args.strict)
    _write(report.as_dict(), str(args.output) if args.output else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
