#!/usr/bin/env python3
"""Compile user supplied Triton kernels through the Atlas backend.

The input is a Python file defining ``KERNEL`` (a ``@triton.jit`` function),
``SIGNATURE`` (Triton ASTSource signature), and optional ``CONSTEXPRS`` and
``OPTIONS`` dictionaries. Every emitted Triton stage and the final Atlas
virtual IR are written to the output directory. When Atlas's out-of-tree
tools are available, the script also writes machine IR and program JSON.

This compiles kernels; running them on npu_model additionally requires a
model-specific memory initializer. An optional validator may check structural
properties such as guard regions; numerical output comparison is not part of
this tool.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_spec(path: Path) -> dict[str, Any]:
    sys.path.insert(0, str(path.resolve().parent))
    spec = importlib.util.spec_from_file_location("atlas_user_kernel", path.resolve())
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load kernel spec: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kernel = getattr(module, "KERNEL", None)
    signature = getattr(module, "SIGNATURE", None)
    if kernel is None or not isinstance(signature, dict) or not signature:
        raise ValueError("kernel spec must define KERNEL and a non-empty SIGNATURE dict")
    return {
        "name": getattr(kernel, "__name__", "kernel"),
        "kernel": kernel,
        "signature": signature,
        "constexprs": getattr(module, "CONSTEXPRS", {}),
        "options": getattr(module, "OPTIONS", {}),
        "initial_image": getattr(module, "INITIAL_IMAGE", None),
        "validate": getattr(module, "VALIDATE", None),
    }


def write_text(path: Path, value: Any) -> None:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    path.write_text(str(value))


def compile_spec(spec_path: Path, out_dir: Path, *, dram_base: int, atlas_bin: Path | None,
                 triton_atlas_opt: Path | None, run_model: bool, max_cycles: int) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource

    user = load_spec(spec_path)
    options = dict(user["options"])
    options.setdefault("dram_base", dram_base)
    compiled = triton.compile(
        ASTSource(fn=user["kernel"], signature=user["signature"], constexprs=user["constexprs"]),
        target=GPUTarget("atlas", "virtual", 1),
        options=options,
    )

    out_dir.mkdir(parents=True, exist_ok=False)
    artifacts: dict[str, str] = {}
    for stage, value in compiled.asm.items():
        filename = f"{stage}.mlir" if stage in ("ttir", "ttgir", "atlas_virtual") else f"{stage}.txt"
        write_text(out_dir / filename, value)
        artifacts[stage] = filename

    manifest = getattr(compiled.metadata, "ttatlas_kernel", None)
    if manifest is not None:
        (out_dir / "kernel.json").write_text(json.dumps(json.loads(manifest), indent=2) + "\n")

    report: dict[str, Any] = {
        "kernel": user["name"],
        "target": "atlas.virtual",
        "signature": user["signature"],
        "constexprs": user["constexprs"],
        "stages": artifacts,
        "metadata": "kernel.json" if manifest is not None else None,
        "machine_lowering": False,
        "instruction_emission": False,
    }
    virtual = compiled.asm.get("atlas_virtual")
    if virtual is None:
        raise RuntimeError("Atlas compiler did not produce atlas_virtual IR")

    if atlas_bin is not None:
        from triton_atlas_backend.npu_model import emit

        program = emit(virtual, atlas_bin=atlas_bin, triton_atlas_opt=triton_atlas_opt)
        program["kernel_manifest"] = manifest
        (out_dir / "kernel.program.json").write_text(json.dumps(program, indent=2) + "\n")
        report["machine_lowering"] = True
        report["instruction_emission"] = True
        report["program"] = "kernel.program.json"
        if run_model:
            if user["initial_image"] is None:
                raise ValueError("--run-model requires INITIAL_IMAGE(program) in the spec")
            from triton_atlas_backend import npu_model

            manifest = json.loads(manifest)
            model_dram_base = manifest["dram_base"]["input"] - 1024
            initial = user["initial_image"](program) if callable(user["initial_image"]) else user["initial_image"]
            cycles, memory = npu_model.run(program, bytes(initial), model_dram_base, max_cycles=max_cycles)
            if user["validate"] is not None:
                user["validate"](program, memory)
            (out_dir / "model-memory.bin").write_bytes(memory)
            report["model_run"] = {"status": "ok", "cycles": cycles, "memory": "model-memory.bin"}
    elif run_model:
        raise ValueError("--run-model requires --atlas-bin or built atlas-opt and atlas-emit tools")
    return report


def main() -> int:
    configured_atlas_bin = os.environ.get("ATLAS_OOT_BIN_DIR")
    if configured_atlas_bin is None and all((ROOT / "build/bin" / tool).is_file()
                                            for tool in ("atlas-opt", "atlas-emit")):
        configured_atlas_bin = str(ROOT / "build/bin")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_spec", type=Path, help="Python file defining KERNEL and SIGNATURE")
    parser.add_argument("--out", type=Path, required=True, help="new directory for compiler artifacts")
    parser.add_argument("--dram-base", type=lambda value: int(value, 0), default=0x90000000)
    parser.add_argument("--atlas-bin", type=Path, default=configured_atlas_bin,
                        help="if set, also lower and emit with atlas-opt and atlas-emit")
    parser.add_argument("--triton-atlas-opt", type=Path, default=os.environ.get("TRITON_ATLAS_OPT"))
    parser.add_argument("--run-model", action="store_true",
                        help="execute the emitted program with npu_model and save model-memory.bin")
    parser.add_argument("--max-cycles", type=int, default=500_000)
    args = parser.parse_args()
    atlas_bin = args.atlas_bin.resolve() if args.atlas_bin else None
    triton_opt = args.triton_atlas_opt.resolve() if args.triton_atlas_opt else None
    try:
        report = compile_spec(args.kernel_spec, args.out.resolve(), dram_base=args.dram_base,
                              atlas_bin=atlas_bin, triton_atlas_opt=triton_opt, run_model=args.run_model,
                              max_cycles=args.max_cycles)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    (args.out / "compile-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
