# torch.compile(model, backend="atlas", dynamic=False): PyTorch Inductor with the settings that bring its Triton
# kernels closest to what Atlas accepts, a launch mode that runs them on the Atlas target, and a dump mode that writes
# each kernel's TTIR.
#
# Launch mode (the default) compiles each kernel through our backend and runs it through the driver
# (TRITON_ATLAS_TARGET=npu: penguin-perfmodel). Options given to torch.compile(..., options={...}) are the backend's own
# (add_rounding, dot_bf16_operands, dot_fp8_scales, ...): this module checks their names (and the shape of
# dot_fp8_scales) and merges them into every kernel's compile options, because Inductor forwards none of its own; the
# compiler's options check the values. Dump mode checks names only and applies no options.
#
# Inference only: a backward graph compiles at the first .backward(), outside the patches, so the backend refuses a
# graph that needs grad. It needs dynamic=False.
#
# Dump mode (TRITON_ATLAS_DUMP=<dir>) writes <dir>/<kernel>.ttir.mlir for every kernel Inductor generates, and
# <dir>/<kernel>.dot-sites.txt with one line per tt.dot: the source location that dot_fp8_scales names it by. Then it
# runs the graph eagerly on the host. A kernel Triton can't turn into TTIR is listed in <dir>/NO-TTIR.txt.
#
# Inductor has no hook for a new device, so a compile replaces a few of its internals, each named in _patches() and
# put back afterwards. PyTorch is optional for this package (the `npu` dependency group); only this module imports it.
# torch.compile finds the backend through our `torch_dynamo_backends` entry point (pyproject.toml).
#
# Derived from torch 2.15.0 torch/_inductor (the replaced functions, cited where each is replaced) and triton v3.9.0
# python/triton/compiler/compiler.py:280-330 (_ttir).
import contextlib
import logging
import os
import re
import sys
import types
from pathlib import Path

import torch
import triton
from torch._inductor import async_compile
from torch._inductor import config as inductor_config
from torch._inductor.choices import InductorChoices
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen.triton import FixedTritonConfig
from torch._inductor.compile_fx import compile_fx
from torch._inductor.kernel import bmm, mm
from torch._inductor.runtime import triton_heuristics
from torch._inductor.scheduler import ExternKernelSchedulerNode, Scheduler
from torch._inductor.virtualized import V
from triton._C.libtriton import ir
from triton.compiler import ASTSource, make_backend
from triton.runtime.driver import driver

from .compiler import _NUMERICS_OPTIONS, _check_dot_scales

log = logging.getLogger(__name__)

# Atlas's tile is 32x32 (include/triton-atlas/Target/AtlasTarget.h, kTileSize).
TILE = 32

# The options a caller may pass: the numerics options, which come from the spec (fold_bias_into_dot is one),
# keep_k_loop, which changes the program but not its bits, and its panel_dram_base, which moves the loop's tiles out of
# the slot window. Everything else in AtlasOptions is either Triton's own or something Inductor sets itself.
OPTIONS = tuple(_NUMERICS_OPTIONS) + ("keep_k_loop", "panel_dram_base")


class AtlasChoices(InductorChoices):
    """One fixed block configuration per kernel, shaped like Atlas's 32x32 tile, and no autotuning.

    Inductor drops a mask only when it can prove the size is a multiple of the largest block it might pick
    (torch 2.15.0 torch/_inductor/codegen/triton.py, _has_constant_mask). A fixed configuration makes that block 32, so
    sizes that are multiples of 32 lose their masks. Other sizes keep them, and padding has to handle those.
    """

    def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
        sizes = groups[0] if isinstance(groups, list) else groups
        x = int(sizes.get("x", 1))
        y = int(sizes.get("y", 0) or 0)
        z = int(sizes.get("z", 0) or 0)
        r = int(sizes.get("r0_", 1))
        config = {"num_warps": 1, "num_stages": 1}
        # Block sizes are powers of two (tl.arange needs it); a size that isn't one keeps its mask.
        if y > 1:  # 2-D tiling: one 32x32 tile per program
            config.update(YBLOCK=TILE, XBLOCK=TILE)
        elif r > 1:  # a row reduction: 32 rows per program
            config.update(XBLOCK=triton.next_power_of_2(min(TILE, x)))
        else:  # 1-D pointwise: up to 32x32 elements per program
            config.update(XBLOCK=triton.next_power_of_2(min(TILE * TILE, x)))
        # R0_BLOCK is a kernel argument only for a reduction that loops over its row. A persistent one (whole row in
        # one block, of any size) and one that fits a tile have none, and a config key that is no argument fails.
        if r > TILE and not self.should_use_persistent_reduction(features, False):
            config.update(R0_BLOCK=TILE)
        if z > 1:  # batched matmul (one batch per program)
            config.update(ZBLOCK=1)
        kernel_kwargs["fixed_config"] = FixedTritonConfig(config)
        return kernel_kwargs

    @staticmethod
    def should_use_persistent_reduction(features, cooperative_reduction):
        """Stay persistent (the whole row in one block) when the row fits one tile. A looping reduction would write
        softmax's exponentials to a scratch buffer and read them back, which pass 6 refuses (memory dependence).
        Past one tile Inductor's own rule decides (torch 2.15.0 torch/_inductor/choices.py:482-500)."""
        if V.graph.sizevars.statically_known_leq(features.reduction_numel, TILE):
            return True
        return InductorChoices.should_use_persistent_reduction(features, cooperative_reduction)


# Inductor config keys. The reason for each is in the comment beside it.
ATLAS_INDUCTOR_CONFIG = {
    # Atlas is reached as the host device; this makes Inductor generate Triton for it instead of C++.
    "cpu_backend": "triton",
    "inductor_choices_class": AtlasChoices,
    # Separate row and column indices, so 2-D kernels need no // or %.
    "triton.prefer_nd_tiling": True,
    "triton.max_tiles": 2,
    # Matmuls become tl.dot inside fused kernels (bias, ReLU) instead of library calls.
    "triton.native_matmul": True,
    # With native_matmul, a bf16 model without this fails to compile: the bf16 accumulator changes type in the loop.
    "triton.codegen_upcast_to_fp32": True,
    # A row stays in registers where it fits (AtlasChoices.should_use_persistent_reduction).
    "triton.persistent_reductions": True,
    # In-place buffers would give kernels pointers that are read and written; the passes don't check that yet.
    "inplace_buffers": False,
    # The mm template needs benchmarking (a launcher) and brings a program-ID swizzle and `% M` offsets.
    "max_autotune": False,
    # An op with no lowering falls back to an ATen call on the host, which Atlas can't run: refuse it, naming the op.
    "implicit_fallbacks": False,
    # A cache hit would hand back compiled code made without our patches (and without the options). Not
    # force_disable_caches: it also moves every compile into a fresh cache folder, so a kernel's file name (and with it
    # the location dot_fp8_scales names a dot by) would change on every run.
    "fx_graph_cache": False,
    "fx_graph_remote_cache": False,
}


def _use_native_matmul(mat1, mat2):
    """The replacement for Inductor's use_native_matmul, which allows only cuda and xpu (torch 2.15.0
    torch/_inductor/kernel/mm_common.py:176-179), so on the host device every matmul would become a library call. It
    keeps the config flag, a narrower dtype check (floats only; upstream also takes int8 and uint8) and the size check
    (a matmul with M, K or N of 1 stays a library call, which the host-call refusal then names: tl.dot can't take it)
    and skips upstream's others (mm_common.py:155-215): bf16x9, TMA, block pointers and unbacked sizes. Those don't
    apply with ATLAS_INDUCTOR_CONFIG and dynamic=False."""
    dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if not (inductor_config.triton.native_matmul and mat1.get_dtype() in dtypes and mat2.get_dtype() in dtypes):
        return False
    m, k, n = mat1.get_size()[-2], mat1.get_size()[-1], mat2.get_size()[-1]
    sizevars = V.graph.sizevars
    return not any(sizevars.statically_known_leq(size, 1) for size in (m, k, n))


def _patches(options, kernels, used_sites):
    """The replaced parts of Inductor for one compile, as (name, owner, attribute, replacement). `kernels` is None in
    launch mode and a list in dump mode, where each kernel's source is collected instead of compiled. `used_sites`
    collects the dot_fp8_scales entries that reached a kernel."""
    create_options = triton_heuristics.CachingAutotuner._create_compile_options

    def merged_options(self, cfg, compile_meta):
        """Inductor's options for one kernel plus the caller's. dot_fp8_scales names dots of the whole model, so a
        kernel gets the entries whose location is in its own file; a kernel with none (no dot) gets no dot options."""
        mine = dict(options)
        if "dot_fp8_scales" in mine:
            file = self.fn.fn.__code__.co_filename
            mine["dot_fp8_scales"] = [e for e in mine["dot_fp8_scales"] if e[0].rsplit(":", 2)[0] == file]
            used_sites.update(e[0] for e in mine["dot_fp8_scales"])
            if not mine["dot_fp8_scales"]:
                del mine["dot_fp8_scales"]
                mine.pop("dot_bf16_operands", None)
        return {**create_options(self, cfg, compile_meta), **mine}

    codegen = Scheduler.codegen

    def refuse_host_calls(self):
        """An op Inductor leaves as a call into ATen (an extern or fallback kernel) would run on the host, so it is
        refused here, naming the op, before any code is generated. implicit_fallbacks=False covers only ops with no
        fallback registered."""
        for node in self.nodes:
            if isinstance(node, ExternKernelSchedulerNode):
                op = node.node
                name = (getattr(op, "op_overload", None) or getattr(op, "python_kernel_name", None)
                        or f"{type(op).__name__} {op.get_name()}")
                raise NotImplementedError(f"atlas: unsupported {name}: Inductor runs it as a call on the host, which "
                                          "Atlas can't run")
        return codegen(self)

    patches = [("native-matmul gate", m, "use_native_matmul", _use_native_matmul) for m in (mm, bmm)]
    patches.append(("host-call refusal", Scheduler, "codegen", refuse_host_calls))
    if kernels is None:
        # Inductor compiles for the host device's target, GPUTarget("cpu", ...) (torch 2.15.0
        # torch/_inductor/runtime/triton_heuristics.py:1428-1434), so Triton finds no backend for it.
        target = lambda device_type, arch, warp_size: driver.active.get_current_target()  # noqa: E731
        patches += [
            ("compile options", triton_heuristics.CachingAutotuner, "_create_compile_options", merged_options),
            ("Atlas target", triton_heuristics, "GPUTarget", target),
        ]
    else:

        def collect(self, kernel_name, source_code, device_str="cuda"):
            kernels.append((kernel_name, source_code))
            return _Stub()

        patches.append(("kernel collection", async_compile.AsyncCompile, "triton", collect))
    return patches


class _Stub:
    """Stands in for a compiled kernel in dump mode: Inductor gets one back for each kernel source and never runs it."""

    def __getattr__(self, attr):
        return lambda *args, **kwargs: None


@contextlib.contextmanager
def _patched(options, kernels=None, used_sites=None):
    """Apply _patches for the duration of one compile and put every part back afterwards, also after a failure."""
    patches = _patches(options, kernels, used_sites if used_sites is not None else set())
    saved = []
    try:
        for name, owner, attr, new in patches:
            log.debug("atlas backend: replacing %s.%s (%s) while compiling", getattr(owner, "__name__", owner), attr,
                      name)
            saved.append((owner, attr, getattr(owner, attr)))
            setattr(owner, attr, new)
        yield
    finally:
        for owner, attr, old in reversed(saved):
            setattr(owner, attr, old)


def _ttir(kernel_name, source_code):
    """Compile one Inductor kernel to Triton's TTIR stage for the active Atlas target. Returns the text without
    locations and the source location of each tt.dot (the keys of dot_fp8_scales).

    Follows triton.compile (triton v3.9.0 python/triton/compiler/compiler.py:280-330) up to and including the ttir
    stage. The source goes through Inductor's own loader, so the dots' locations name the file a launch compiles."""
    module = PyCodeCache.load(source_code)
    kernel = getattr(module, kernel_name)
    meta, fn, config = kernel.triton_meta, kernel.fn, kernel.configs[0]
    constants = {**meta.get("constants", {}), **config.kwargs}
    constants = {k: v for k, v in constants.items() if k in fn.arg_names}
    signature = {**meta["signature"], **{k: "constexpr" for k in constants}}
    attrs = meta["configs"][0] if meta.get("configs") else {}
    src = ASTSource(fn=fn, signature=signature, attrs=attrs, constexprs={(fn.arg_names.index(k), ): v
                                                                         for k, v in constants.items()})

    target = driver.active.get_current_target()
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": config.num_warps})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
    stages = {}
    backend.add_stages(stages, options, src.language)
    mod = stages["ttir"](mod, {})
    return mod.str_nodebug(), _dot_sites(str(mod))


def _dot_sites(text):
    """The `file:line:col` of each tt.dot in TTIR printed with locations, in program order. A location is a file
    position, or a name that wraps one; the backend's own location key finds the file position the same way."""
    bodies = dict(re.findall(r"^(#loc\d*) = loc\((.*)\)$", text, re.M))

    def resolve(ref):
        body = bodies[ref]
        file = re.match(r'"([^"]*)":(\d+):(\d+)', body)
        if file:
            return f"{file[1]}:{file[2]}:{file[3]}"
        wrapped = re.match(r'"[^"]*"\((#loc\d*)\)$', body)
        if not wrapped:
            raise ValueError(f"a dot's location is neither a file position nor a name around one: {body}")
        return resolve(wrapped[1])

    refs = re.findall(r"tt\.dot .*loc\((#loc\d*)\)", text)
    if len(refs) != len(re.findall(r"= tt\.dot ", text)):
        raise ValueError("a tt.dot's location is not a #loc reference, so its dot_fp8_scales key can't be found")
    return [resolve(ref) for ref in refs]


_dumped = set()  # the folders this process has written a graph's kernels to


def _dump(gm, example_inputs, options, dump_dir):
    # Kernel names restart at _0 for each graph, so a second graph would overwrite the first one's files.
    dump_dir = os.path.realpath(dump_dir)
    if dump_dir in _dumped:
        raise RuntimeError(f"TRITON_ATLAS_DUMP={dump_dir} already holds a graph from this process (a graph break, or a "
                           "second model); give each graph its own folder")
    kernels = []
    with _patched(options, kernels):
        compile_fx(gm, example_inputs, config_patches={**ATLAS_INDUCTOR_CONFIG, "compile_threads": 1})
    _dumped.add(dump_dir)
    Path(dump_dir).mkdir(parents=True, exist_ok=True)
    # The folder holds one graph's files: remove what an earlier run left, so a kernel no longer generated is gone.
    for old in Path(dump_dir).iterdir():
        if old.name.endswith((".ttir.mlir", ".dot-sites.txt")) or old.name == "NO-TTIR.txt":
            old.unlink()
    failed = []
    for kernel_name, source_code in kernels:
        try:
            text, sites = _ttir(kernel_name, source_code)
        except Exception as e:  # record and go on: the other kernels are still useful
            reason = f"{type(e).__name__}: {str(e).strip().splitlines()[-1]}"
            print(f"atlas: {kernel_name}: no TTIR: {reason}", file=sys.stderr)
            failed.append(f"{kernel_name}: {reason}\n")
            continue
        (Path(dump_dir) / f"{kernel_name}.ttir.mlir").write_text(text)
        (Path(dump_dir) / f"{kernel_name}.dot-sites.txt").write_text("".join(f"{site}\n" for site in sites))
    # Kernels Inductor generated but Triton couldn't turn into TTIR, one line each, so a fix shows up as a change.
    if failed:
        (Path(dump_dir) / "NO-TTIR.txt").write_text("".join(failed))
    return gm.forward


def atlas_backend(gm, example_inputs, options=None, mode=None, **kw):
    """The `atlas` torch.compile backend (see the top of this file). Inference only for now: a backward graph is
    compiled later, at the first .backward(), outside the patches, and would fail on the host target."""
    if mode is not None or kw:
        raise ValueError(f"the atlas backend takes no mode or other arguments, got mode={mode!r} and {sorted(kw)}")
    options = dict(options or {})
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise ValueError(f"unknown atlas options {unknown}; choose from {list(OPTIONS)}")
    if "dot_fp8_scales" in options:  # the compiler's own check of the entries' shape, so a bad one fails here, named
        options["dot_fp8_scales"] = _check_dot_scales(types.SimpleNamespace(dot_fp8_scales=options["dot_fp8_scales"]))
    if any(
            isinstance(d, torch.SymInt)
            for i in example_inputs
            for d in (i.shape if isinstance(i, torch.Tensor) else (i, ))):
        raise ValueError("the atlas backend needs static shapes: use torch.compile(..., dynamic=False)")
    if torch.is_grad_enabled() and any(isinstance(i, torch.Tensor) and i.requires_grad for i in example_inputs):
        raise ValueError("the atlas backend is inference only: an input or parameter requires grad; run it under "
                         "torch.no_grad() (a backward graph would compile outside the backend's patches)")
    target = driver.active.get_current_target()
    if target.backend != "atlas":
        raise RuntimeError(f"the active Triton target is {target.backend!r}; set TRITON_ATLAS_TARGET=npu")
    # Inductor reuses a loaded module for the same kernel source, and with it the kernel as an earlier compile (with
    # other options) left it. Dropping the loaded modules makes every kernel compile afresh;
    # its file name stays the same.
    PyCodeCache.cache_clear()
    dump_dir = os.environ.get("TRITON_ATLAS_DUMP")
    if dump_dir:
        return _dump(gm, example_inputs, options, dump_dir)
    if target.arch != "npu":
        raise RuntimeError("the atlas backend launches kernels only under TRITON_ATLAS_TARGET=npu; with "
                           "TRITON_ATLAS_TARGET=virtual, set TRITON_ATLAS_DUMP=<dir> to write each kernel's TTIR")
    # One compile thread, so the patches (made in this process) reach every kernel's compile.
    used = set()
    with _patched(options, used_sites=used):
        compiled = compile_fx(gm, example_inputs, config_patches={**ATLAS_INDUCTOR_CONFIG, "compile_threads": 1})
    unused = sorted({e[0] for e in options.get("dot_fp8_scales", ())} - used)
    if unused:
        raise ValueError(f"dot_fp8_scales names locations that are in no kernel of this model: {unused}")
    return compiled
