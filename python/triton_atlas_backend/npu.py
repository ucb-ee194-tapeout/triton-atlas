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


# ---- running a program on penguin-perfmodel ----------------------------------------------------------------------

# A program that hasn't halted by then is refused, not waited on.
MAX_CYCLES = 100_000_000
# Bytes of guard on both sides of the slot windows: the run must leave them, and every byte outside the output slots,
# as they went in. Derived from dev/verify-harness 880ac47 test/verify/run.py:58-148, like the rest of this section.
GUARD_BYTES = 1024


def perfmodel():
    """The penguin-perfmodel binary: PENGUIN_PERFMODEL, else the one make setup.perfmodel builds."""
    try:
        return _tool("npu-model-rs", os.environ.get("PENGUIN_PERFMODEL"))
    except RuntimeError:
        raise RuntimeError("no penguin-perfmodel binary: set PENGUIN_PERFMODEL to one built with --features "
                           "rtl-numerics, or run make setup.perfmodel") from None


def words(program):
    """The program's instruction words as program.bin bytes (little endian)."""
    return b"".join(row["word_u32"].to_bytes(4, "little") for row in program["instructions"])


def run(program, initial, dram_base, *, max_cycles=MAX_CYCLES):
    """Run `program` (atlas-emit's program JSON, parsed or text) on penguin-perfmodel with the bytes `initial` at DRAM
    address `dram_base`. Returns (cycles, the same DRAM range after the run). Refuses a run that doesn't halt cleanly
    or a binary built without RTL numerics."""
    if isinstance(program, (str, bytes)):
        program = json.loads(program)
    with tempfile.TemporaryDirectory(prefix="ttatlas-run-") as scratch:
        work = Path(scratch)
        (work / "program.bin").write_bytes(words(program))
        (work / "dram.bin").write_bytes(initial)
        result = subprocess.run([
            str(perfmodel()), work / "program.bin", "--dram", f"{work / 'dram.bin'}@{dram_base:#x}", "--dump-dram",
            f"{work / 'memory.bin'}@{dram_base:#x}:{len(initial)}", "--max-cycles",
            str(max_cycles), "--json", work / "stats.json"
        ], capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(f"penguin-perfmodel failed:\n{result.stderr.strip()}")
        stats = json.loads((work / "stats.json").read_text())
        if stats["numerics"] != "rtl":
            raise RuntimeError(f"{perfmodel()} computes with {stats['numerics']} numerics; build it with --features "
                               "rtl-numerics")
        if stats["stop"] != "halt" or stats["halt"] == "illegal" or stats["error"]:
            raise RuntimeError(f"the program did not halt cleanly: stop={stats['stop']}, halt={stats['halt']}, "
                               f"error={stats['error']}")
        memory = (work / "memory.bin").read_bytes()
    if len(memory) != len(initial):
        raise RuntimeError("penguin-perfmodel returned an incomplete DRAM image")
    return stats["cycles"], memory


# torch dtype -> the manifest's host_dtype spelling.
# tl.dot_scaled takes its E8M0 scales as uint8 codes; torch's own E8M0 dtype holds the same byte.
_HOST_DTYPES = {
    "torch.bfloat16": "bf16", "torch.float8_e4m3fn": "f8E4M3FN", "torch.float32": "f32", "torch.uint8": "e8m0",
    "torch.float8_e8m0fnu": "e8m0"
}


def _host_buffer(tensor, arg, slots):
    """The bytes of the CPU tensor passed as kernel argument `arg`, checked against the slots that read or write it."""
    if not hasattr(tensor, "data_ptr") or tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError(f"kernel argument {arg} must be a contiguous CPU tensor")
    dtype = _HOST_DTYPES.get(str(tensor.dtype))
    for slot in slots:
        if slot["host_dtype"] != dtype:
            raise ValueError(
                f"kernel argument {arg} is {tensor.dtype}; the kernel was compiled for {slot['host_dtype']}")
    return bytearray(_bytes_of(tensor).tolist())


def _bytes_of(tensor):
    """A uint8 view of a contiguous tensor's memory."""
    import torch
    return tensor.detach().reshape(-1).view(torch.uint8)


def launch(name, manifest, program, grid, args):
    """Run one compiled kernel: pack the inputs from the torch tensors `args` (the kernel's runtime arguments, in
    order) into a DRAM image, run it, write the outputs back into their tensors in place. Returns the cycles."""
    from . import boundary

    if tuple(grid) != (1, 1, 1):
        raise ValueError(f"kernel {name}: grid {tuple(grid)}; only a grid of one program runs")

    memory_slots = [slot for slot in manifest["inputs"] + manifest["outputs"] if slot["kind"] == "memory"]
    used = sorted({slot["arg"] for slot in memory_slots})
    host = {arg: _host_buffer(args[arg], arg, [s for s in memory_slots if s["arg"] == arg]) for arg in used}
    window = boundary.pack_inputs(manifest, host)
    input_base, output_base = manifest["dram_base"]["input"], manifest["dram_base"]["output"]
    out_bytes = boundary.SLOT_BYTES * len(manifest["outputs"])
    base = input_base - GUARD_BYTES
    initial = bytearray(b"\xa5" * (output_base + out_bytes + GUARD_BYTES - base))
    initial[input_base - base:input_base - base + len(window)] = window
    lo, hi = output_base - base, output_base - base + out_bytes
    initial[lo:hi] = b"\xcd" * out_bytes
    try:
        cycles, memory = run(program, bytes(initial), base)
    except RuntimeError as error:
        raise RuntimeError(f"kernel {name}: {error}") from None
    if memory[:lo] != initial[:lo] or memory[hi:] != initial[hi:]:
        raise RuntimeError(f"kernel {name} wrote DRAM outside its output slots")
    boundary.unpack_outputs(manifest, memory[lo:hi], host)
    import torch
    for arg in {slot["arg"] for slot in manifest["outputs"]}:
        _bytes_of(args[arg]).copy_(torch.frombuffer(host[arg], dtype=torch.uint8))
    return cycles
