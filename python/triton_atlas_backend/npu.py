"""Run mode (TRITON_ATLAS_TARGET=npu): Atlas virtual IR to an Atlas program.

emit() runs atlas-mlir's machine steps on one Atlas virtual module: `atlas-opt --atlas-compile` (virtual to machine
IR), `triton-atlas-opt --ttatlas-finalize-machine-handoff` (drops our ttatlas tags, which atlas-mlir doesn't know)
and `atlas-emit --program-json` (the instruction words). The backend's "atlas_program" stage calls it, so Triton
caches the program with the kernel.

Tools: atlas-opt and atlas-emit come from this repo's atlas-mlir pin (make setup.atlas.full), triton-atlas-opt from
this repo's build; each is looked up in the repo's build folders, then on PATH.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import PACKAGE_DIR

# The repo root when the package is an editable install (python/triton_atlas_backend).
_ROOT = PACKAGE_DIR.parents[1]


def _tool(name, explicit=None, folder=None):
    """The executable `name`: `explicit` if given, else `folder`/name, else the repo's build/bin, else PATH."""
    candidates = [Path(explicit)
                  ] if explicit else [*([Path(folder) / name] if folder else []), _ROOT / "build/bin" / name]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    found = None if explicit else shutil.which(name)
    if found:
        return Path(found)
    raise RuntimeError(f"{name} not found (looked in {', '.join(map(str, candidates))} and PATH); "
                       "run make setup.atlas.full")


def _run(command):
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, command))}\n{result.stderr.strip()}")
    return result.stdout


def emit(virtual_ir, *, folder=None, debug=False, atlas_bin=None, triton_atlas_opt=None):
    """Lower one Atlas virtual module (text) to atlas-emit's program JSON, returned parsed.

    `folder` keeps the steps' files there (kernel.virtual.mlir, kernel.machine.mlir, kernel.emit.mlir,
    kernel.program.json); `debug` keeps source locations in them. `atlas_bin` names the folder of atlas-opt and
    atlas-emit, `triton_atlas_opt` the cleanup tool (default: TRITON_ATLAS_OPT, then the lookup above)."""
    atlas_opt = _tool("atlas-opt", folder=atlas_bin)
    atlas_emit = _tool("atlas-emit", folder=atlas_bin)
    finalize = _tool("triton-atlas-opt", triton_atlas_opt or os.environ.get("TRITON_ATLAS_OPT"))
    if isinstance(virtual_ir, bytes):
        virtual_ir = virtual_ir.decode()
    printing = ["--mlir-print-debuginfo"] if debug else []
    with tempfile.TemporaryDirectory(prefix="ttatlas-emit-") as scratch:
        out = Path(folder or scratch)
        (out / "kernel.virtual.mlir").write_text(virtual_ir)
        # atlas-opt doesn't register the ttatlas dialect, hence --allow-unregistered-dialect.
        _run([
            atlas_opt, out / "kernel.virtual.mlir", "--allow-unregistered-dialect", "--atlas-compile", *printing, "-o",
            out / "kernel.machine.mlir"
        ])
        _run([
            finalize, out / "kernel.machine.mlir", "--ttatlas-finalize-machine-handoff", *printing, "-o",
            out / "kernel.emit.mlir"
        ])
        program = _run([atlas_emit, "--program-json", out / "kernel.emit.mlir"])
        (out / "kernel.program.json").write_text(program)
    return json.loads(program)
