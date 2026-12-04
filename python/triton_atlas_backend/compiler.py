# Compiler half of the Atlas backend for Triton.
#
# Triton finds this class through our `triton.backends` entry point (pyproject.toml; triton v3.9.0
# python/triton/backends/__init__.py:57-62). The hooks are BaseBackend's (python/triton/backends/compiler.py:23-75).
# make_ttir follows Triton's two backends, NVIDIA and AMD, pass for pass (see the comment there). A line marked
# "Atlas:" is where we differ from them; every other line is theirs.
#
# The "atlas_virtual" stage runs our C++ pipeline (lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp) and exports its
# validated kernel manifest. Under the npu target an "atlas_program" stage follows: atlas-mlir's machine steps
# (npu.py), whose program JSON the driver runs.
import ctypes
import dataclasses
import os
import hashlib
import json
import uuid
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Optional

from jsonschema import Draft202012Validator

from triton._C.libtriton import ir, passes
from triton.backends.compiler import BaseBackend, GPUTarget, Language

from . import PACKAGE_DIR, PLUGIN_LIBRARY, npu


def _kernel_schema(version):
    """The manifest schema: version 6 is the file; version 7 is version 6 plus the panel (an empty window is allowed,
    `panel` lists FP8 slots with a panel_offset in place of an index), derived here so the slot and numerics
    definitions have one copy."""
    schema = json.loads((Path(__file__).parent / "schemas/ttatlas.kernel.v6.schema.json").read_text())
    if version == 6:
        return schema
    schema["$id"], schema["title"] = schema["$id"].replace("v6", "v7"), "ttatlas.kernel v7"
    properties = schema["properties"]
    properties["version"]["const"] = 7
    schema["required"].append("panel")
    bases = properties["dram_base"]
    bases["required"] += ["panel", "panel_bytes"]
    bases["properties"]["panel"] = {**bases["properties"]["input"], "description": "The panel's DRAM address."}
    bases["properties"]["panel_bytes"] = {"type": "integer", "minimum": 1024, "multipleOf": 1024}
    properties["inputs"]["minItems"] = 0
    memory = json.loads(json.dumps(schema["$defs"]["slot"]["oneOf"][0]))
    memory["required"] = [name for name in memory["required"] if name != "index"] + ["panel_offset"]
    for name in ("index", "companion", "k"):
        del memory["properties"][name]
    memory["properties"]["panel_offset"] = {"type": "integer", "minimum": 0, "multipleOf": 1024}
    schema["$defs"]["panel_slot"] = memory
    properties["panel"] = {
        "type": "array", "minItems": 1, "items": {
            "allOf": [{"$ref": "#/$defs/panel_slot"}, {
                "properties": {
                    "role": {"enum": ["activation_fp8", "weight_fp8_nk", "weight_fp8_kn"]}, "tile_dtype":
                    {"const": "f8E4M3FN"}
                }
            }]
        }
    }
    return schema


@lru_cache(maxsize=None)
def _kernel_validator(version):
    schema = _kernel_schema(version)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _validate_kernel_metadata(manifest, name):
    parsed = json.loads(manifest)
    if not isinstance(parsed, dict) or parsed.get("version") not in (6, 7) or parsed.get("name") != name:
        raise ValueError("ttatlas.kernel must be a version-6 or version-7 manifest matching the Atlas function name")
    _kernel_validator(parsed["version"]).validate(parsed)
    for table in (parsed["inputs"], parsed["outputs"]):
        if [entry["index"] for entry in table] != list(range(len(table))):
            raise ValueError("ttatlas.kernel slot indices must be dense and sorted")
    bases = parsed["dram_base"]
    # An empty window (every input in the panel) still leaves one slot, so the output base never equals the input base.
    if bases["output"] != bases["input"] + max(len(parsed["inputs"]), 1) * 2048:
        raise ValueError("ttatlas.kernel output base must follow the input slot region")
    if any(slot["panel_offset"] + 1024 > bases["panel_bytes"] for slot in parsed.get("panel", [])):
        raise ValueError("ttatlas.kernel panel slots must lie inside the panel")
    if bases["output"] + len(parsed["outputs"]) * 2048 > 1 << 32:
        raise ValueError("ttatlas.kernel slot windows exceed 32-bit DRAM")
    return parsed


def _check_manifest_options(parsed, options):
    """The manifest records the options this compile used: every value as AtlasOptions resolved it, and as explicit
    exactly the names the user set. A mismatch means the module tags and the options disagree."""
    recorded = parsed["numerics"]["options"]
    for name, spec in _NUMERICS_OPTIONS.items():
        value = getattr(options, name)
        if spec["type"] == "dot_scales":
            value = [{"loc": loc, "s_x": s_x, "s_w": s_w} for loc, s_x, s_w in value]
        expected = {"value": value, "explicit": name in options.numerics_explicit}
        if recorded[name] != expected:
            raise ValueError(f"ttatlas.kernel records {name} as {recorded[name]}, but the options give {expected}")


def _export_kernel_metadata(mod, metadata, options=None):
    """Copy the finalized MLIR manifest verbatim; the driver owns its use. With `options`, check the manifest's
    numerics options against them. Returns the parsed manifest."""
    functions = []

    def collect(op):
        if op.get_name() == "func.func":
            functions.append((op.get_str_attr("sym_name"), op.get_str_attr("ttatlas.kernel")))

    mod.walk(collect)
    if len(functions) != 1:
        raise ValueError("Atlas metadata export requires exactly one converted func.func")
    name, manifest = functions[0]
    if manifest is None:
        raise ValueError("Converted Atlas function is missing finalized ttatlas.kernel metadata")
    parsed = _validate_kernel_metadata(manifest, name)
    if options is not None:
        _check_manifest_options(parsed, options)
    # Triton constructs a namedtuple from metadata keys, so a dotted key is
    # invalid. Keep the original JSON string under an identifier-safe key.
    metadata["ttatlas_kernel"] = manifest
    metadata["name"] = name
    metadata["shared"] = 0
    return parsed


# The numerics spec as JSON, generated at build time by numerics-tblgen from
# include/triton-atlas/Target/Numerics/Numerics.td and installed next to the plugin, so this file keeps no copy of the
# options' values or defaults.
_NUMERICS_FILE = PLUGIN_LIBRARY.parent / "numerics.json"
_NUMERICS = json.loads(_NUMERICS_FILE.read_text())
_NUMERICS_OPTIONS = _NUMERICS["options"]

# atlas-hw: the effective exponent of an E8M0 scale code is min(code - 127, 127), so -127..127 (source
# export/e8m0.encoding in NumericsSources.td; kE8m0MinExponent and kE8m0MaxExponent in
# include/triton-atlas/Dialect/TTAtlas/IR/Dialect.h).
_E8M0_EXPONENTS = range(-127, 128)


def _value_text(value):
    """An option value as the spec writes it: bools as false and true."""
    return str(value).lower() if isinstance(value, bool) else str(value)


def _check_numerics(options):
    """Checks the numerics options against the generated tables."""
    for name, spec in _NUMERICS_OPTIONS.items():
        if spec["type"] == "dot_scales":
            continue
        value = getattr(options, name)
        kind = bool if spec["type"] == "bool" else str
        if type(value) is not kind or value not in spec["values"]:
            choices = ", ".join(_value_text(v) for v in spec["values"])
            raise ValueError(f"unsupported {name}={value!r}; choose one of {choices}")


def _check_dot_scales(options):
    """dot_fp8_scales as a sorted tuple of (loc, s_x, s_w), one per dot, each loc once."""
    try:
        entries = list(options.dot_fp8_scales)
    except TypeError:
        raise ValueError(f"dot_fp8_scales must be a sequence of (loc, s_x, s_w), got {options.dot_fp8_scales!r}")
    scales = []
    for entry in entries:
        if (not isinstance(entry, (tuple, list)) or len(entry) != 3 or not isinstance(entry[0], str) or not entry[0]
                or any(type(e) is not int for e in entry[1:])):
            raise ValueError(f"dot_fp8_scales entries are (loc, s_x, s_w) with a loc string and integer exponents, "
                             f"got {entry!r}")
        if any(e not in _E8M0_EXPONENTS for e in entry[1:]):
            raise ValueError(f"dot_fp8_scales exponents must be in [{_E8M0_EXPONENTS.start}, "
                             f"{_E8M0_EXPONENTS.stop - 1}] (E8M0 effective exponents), got {entry!r}")
        scales.append(tuple(entry))
    locs = [loc for loc, _, _ in scales]
    dupes = sorted({loc for loc in locs if locs.count(loc) > 1})
    if dupes:
        raise ValueError(f"dot_fp8_scales names a loc twice: {', '.join(dupes)}")
    return tuple(sorted(scales))


def _check_links(options):
    """The spec's requires (name=value needs a non-empty list option) and used_with (a list option is non-empty only
    with name=value), for every option that states them."""
    for name, spec in _NUMERICS_OPTIONS.items():
        for value, needed in (spec.get("requires") or {}).items():
            if _value_text(getattr(options, name)) == value and not getattr(options, needed):
                raise ValueError(f"{name}={value!r} needs {needed}")
        if spec.get("used_with") and getattr(options, name):
            other, _, value = spec["used_with"].partition("=")
            if _value_text(getattr(options, other)) != value:
                raise ValueError(f"{name} is used only with {other}={value!r}")


class AtlasUnsupportedError(RuntimeError):
    """A pass rejected an op ("atlas: unsupported <op>: <reason>"). Carries the first rejection (sorted by location)
    as op, loc, reason and rule, and all of them in `refusals`. `rule` is the id of the numerics rule that refused the
    op (numerics.md), or None when the op was refused for another reason, such as no lowering yet."""

    def __init__(self, refusals):
        first = refusals[0]
        self.op, self.loc, self.reason, self.rule = first["op"], first["loc"], first["reason"], first["rule"]
        self.refusals = refusals
        super().__init__("\n".join(f"{r['loc']}: atlas: unsupported {r['op']}: {r['reason']}" for r in refusals))

    def __reduce__(self):  # rebuild from refusals when pickled, e.g. across a process pool
        return type(self), (self.refusals, )


class AtlasNumericsWarning(UserWarning):
    """What differs numerically in a compiled kernel, one warning per kernel, raised when Triton compiles the kernel (not on a cache hit), built from the manifest's numerics.rules
    flags (docs/numerics.md). It goes through `warnings`, so a caller can filter it or turn it into an error
    (warnings.simplefilter("error", AtlasNumericsWarning)). Reports planned rules and type changes; the per-rule flags
    (differs_torch, differs_atlas_mlir, differs_atlascc, approx, assumes_domain) are in the manifest's
    numerics.rules."""


def _ops(count):
    return f"{count} op" if count == 1 else f"{count} ops"


def _warn_numerics(parsed):
    """Warns once for the kernel `parsed` (its manifest) about its planned rules and type changes. Silent when there
    is nothing to report."""
    numerics = parsed["numerics"]
    planned = [r for r in numerics["rules"] if r["status"] == "planned"]

    parts = []
    if planned:
        sites = ", ".join(sorted({r["site"] for r in planned}))
        parts.append(f"{sum(r['count'] for r in planned)} planned: {sites}")
    changes = numerics["type_changes"]
    if changes:
        kinds = sorted({c["change"] for c in changes})
        parts.append(f"{_ops(sum(c['count'] for c in changes))} retyped {', '.join(kinds)}")
    if parts:
        warnings.warn(
            AtlasNumericsWarning(f"kernel {parsed['name']}: {'; '.join(parts)} (flags per rule: numerics.rules in "
                                 "the kernel's manifest)"), stacklevel=2)


@lru_cache(maxsize=1)
def _plugin():
    # RTLD_NOLOAD: use the copy Triton already loaded (__init__.py), whose records these are; fail if there is none.
    lib = ctypes.CDLL(str(PLUGIN_LIBRARY), mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
    lib.ttatlas_take_refusals.argtypes = [ctypes.c_char_p]
    lib.ttatlas_take_refusals.restype = ctypes.c_void_p
    lib.ttatlas_free.argtypes = [ctypes.c_void_p]
    return lib


def _take_refusals(compile_id):
    """The rejections the plugin recorded for compile `compile_id`, which it then forgets (Diagnostics.cpp)."""
    pointer = _plugin().ttatlas_take_refusals(compile_id.encode())
    try:
        return json.loads(ctypes.string_at(pointer).decode())
    finally:
        _plugin().ttatlas_free(pointer)


@lru_cache(maxsize=None)
def _backend_hash(arch):
    # Triton's cache key covers only Triton's own package (triton v3.9.0 python/triton/runtime/cache.py:284-315),
    # so without this an edited .py or a rebuilt plugin silently reuses the old cached kernel. Computed once per
    # process: a plugin rebuilt while Python runs is seen after a restart.
    digest = hashlib.sha256()
    for path in [
            *sorted(PACKAGE_DIR.glob("*.py")), *sorted((PACKAGE_DIR / "schemas").glob("*.json")), PLUGIN_LIBRARY,
            _NUMERICS_FILE
    ]:
        digest.update(path.read_bytes())
    return f"atlas-{arch}-{digest.hexdigest()}"


@dataclasses.dataclass(frozen=True)
class AtlasOptions:
    # Fields Triton's frontend and CompiledKernel read from every backend's options.
    num_warps: int = 1
    num_ctas: int = 1
    num_stages: int = 1
    warp_size: int = 1
    cluster_dims: tuple = (1, 1, 1)
    debug: bool = False
    sanitize_overflow: bool = False
    arch: str = "virtual"
    supported_fp8_dtypes: tuple = ("fp8e4nv", )
    deprecated_fp8_dot_operand_dtypes: tuple = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: tuple = ("ieee", )
    max_num_imprecise_acc_default: int = 0
    extern_libs: tuple = ()
    backend_name: str = "atlas"
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False  # JITFunction.run always passes it (triton v3.9.0 runtime/jit.py:734-736)
    enable_fp_fusion: bool = False
    launch_cooperative_grid: bool = False  # Triton's compile hooks read it (triton v3.9.0 runtime/jit.py:658, 672)
    # Atlas's own options; set per launch (kernel[grid](..., fold_bias_into_dot=True)) or in triton.compile's options.
    # fold_bias_into_dot: fold a separate bias add after a dot (`acc.to(bf16) + bias`) into the dot's accumulator, which
    # pass 7 pushes into the MXU (VMATPUSH.ABF16), instead of a VPU add after the chain. Off by default: it changes the
    # numerics (triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true). A bias Triton's combine already folded is pushed
    # either way. Set on the module as ttatlas.fold_bias_into_dot, which pass 2 reads.
    fold_bias_into_dot: bool = False
    # bias_on_mxu: add a column bias on MXU1, exactly: `acc.to(bf16) * scale + bias` (the scale optional) takes one more
    # MXU1 instruction per output tile instead of the 59-op VPU add, with the bits of the exact add. The host packer
    # derives the bias pieces and shifts from the scale and bias arguments and raises, naming the column, when a value
    # is outside the route's range (triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false). No effect
    # unless matmul_unit="mxu1" and add_rounding="rne", nor with fold_bias_into_dot. Set on the module as
    # ttatlas.bias_on_mxu, which passes 1 and 2 read.
    bias_on_mxu: bool = True
    # keep_k_loop: keep a K chain (`for k in range(...): acc = tl.dot(load(a), load(b), acc)`) as a run-time loop in the
    # Atlas program instead of unrolling it, so the program stays small. Same bits as unrolling: each K32 step still
    # reads out and pushes its BF16 partial. A K chain whose operands are not input tiles (computed on the device, e.g.
    # under quantize_fp8) or whose partial sum is used before the chain ends is refused by name. Off by default until
    # the loop has run on the chip. Set on the module as ttatlas.keep_k_loop, which passes 2 and 7 read.
    keep_k_loop: bool = False
    # panel_dram_base: with keep_k_loop, the DRAM address of a panel that holds the tiles only the K loops read (1 KiB
    # per K step of each loaded stream), so a long K needs no input slot per tile and fits the host packer's 128 slots.
    # Used only with keep_k_loop; ignored when no loop tile qualifies (the manifest then stays version 6). No default:
    # each kit's DRAM map differs, and the DRAM past the output window is the caller's data. The address must be
    # 1024-aligned and the panel must not overlap the slot windows. Set on the module as ttatlas.panel_dram_base.
    panel_dram_base: Optional[int] = None
    # Numerics options (the Option records of include/triton-atlas/Target/Numerics/Numerics.td, which say what each
    # value means; the README shows them in use). Each is written on the module as ttatlas.<name>. The defaults here
    # must equal the spec's (a test checks it); values, requires and used_with are read from the generated
    # numerics.json.
    add_rounding: str = "rne"
    matmul_unit: str = "mxu1"
    exp_clamp: bool = True
    f32_arithmetic: str = "bf16"  # f32 element-wise work runs in BF16 (and is reported) or is refused
    dot_bf16_operands: str = "refuse"
    # (loc, s_x, s_w) per tt.dot that quantize_fp8 quantizes; stored sorted, as a tuple so the options stay hashable.
    dot_fp8_scales: tuple = ()
    # The numerics option names the user passed; the manifest marks the rest as defaults. parse_options fills it, so
    # passing a default value explicitly changes the cache key.
    numerics_explicit: tuple = ()

    # Backend placement choices participate in Triton's option/cache hash.
    precision_policy: str = "fp8-bf16-v1"
    layout: str = "row_major"
    dram_base: int = 0x90000000

    def __post_init__(self):
        _check_numerics(self)
        object.__setattr__(self, "dot_fp8_scales", _check_dot_scales(self))
        _check_links(self)
        explicit = set(self.numerics_explicit)
        if not explicit <= set(_NUMERICS_OPTIONS):
            raise ValueError(f"numerics_explicit names unknown options: {sorted(explicit - set(_NUMERICS_OPTIONS))}")
        object.__setattr__(self, "numerics_explicit", tuple(sorted(explicit)))
        if self.precision_policy != "fp8-bf16-v1":
            raise ValueError("unsupported Atlas precision policy")
        if self.layout not in ("row_major", "tile_major"):
            raise ValueError("unsupported Atlas layout")
        if type(self.dram_base) is not int or not 0x80000000 <= self.dram_base < 1 << 32 or self.dram_base % 1024:
            raise ValueError("Atlas DRAM base must be an aligned address in selected 32-bit DRAM")
        if self.panel_dram_base is not None and (type(self.panel_dram_base) is not int
                                                 or not 0x80000000 <= self.panel_dram_base < 1 << 32
                                                 or self.panel_dram_base % 1024):
            raise ValueError("Atlas panel_dram_base must be an aligned address in selected 32-bit DRAM")

    def hash(self):
        return hashlib.sha256(str(self).encode()).hexdigest()


class AtlasBackend(BaseBackend):

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "atlas"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        # Triton's CompiledKernel loads the last stage's output, named by binary_ext.
        self.binary_ext = "atlas_program" if target.arch == "npu" else "atlas_virtual"

    def hash(self) -> str:
        return _backend_hash(self.target.arch)

    def parse_options(self, options: dict) -> object:
        # None means unset, so it is dropped here: it neither overrides a default nor counts as explicit.
        args = {k: v for k, v in options.items() if k in AtlasOptions.__dataclass_fields__ and v is not None}
        # Triton passes only what the user gave (kernel[grid](..., exp_clamp=True) or triton.compile's options;
        # triton v3.9.0 python/triton/runtime/jit.py:711, compiler/compiler.py:243), so those names are the explicit
        # ones. A kernel rebuilt from a saved specialization passes every field, numerics_explicit included
        # (jit.py:379-391, 873-876), and that saved list wins.
        if "numerics_explicit" not in args:
            args["numerics_explicit"] = tuple(sorted(k for k in args if k in _NUMERICS_OPTIONS))
        args["arch"] = self.target.arch
        return AtlasOptions(**args)

    def pack_metadata(self, metadata):
        return ()

    def get_codegen_implementation(self, options):
        # atlas-hw: the 32x32 tile (include/triton-atlas/Target/AtlasTarget.h, kTileSize; atlas-mlir
        # docs/compiler-pipeline.md:109). tl.dot asks the backend for its smallest (M, N, K) (triton v3.9.0
        # python/triton/language/semantic.py:1596-1601; NVIDIA's version: third_party/nvidia/backend/compiler.py:22-34).
        # Atlas's MXU works on whole 32x32 tiles, so ask for 32 in every dimension; a smaller dot fails in Triton's
        # frontend with Triton's own message.
        return {"min_dot_size": lambda lhs_type, rhs_type: (32, 32, 32)}

    def get_module_map(self):
        # Triton's frontend resolves `tl.extra.libdevice` through this map. The CUDA module's
        # `exp` and `rsqrt` emit the externs `__nv_expf` and `__nv_rsqrtf`, which pass 1 accepts by symbol.
        # Same form as NVIDIA's backend (triton v3.9.0 third_party/nvidia/backend/compiler.py,
        # `get_module_map`).
        from triton.language.extra.cuda import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def get_target_name(self, options) -> str:
        """Name the target while Gluon's AST frontend creates GLIR.

        Unlike ordinary TTIR creation, ``GluonASTSource.make_ir`` records the
        backend target eagerly in the module.  Keep this stable and independent
        of host hardware so offline Atlas compilation remains deterministic.
        """
        return f"atlas:{options.arch}"

    def load_dialects(self, context):
        # Nothing to do: Triton loads plugin dialects itself (extend_dialects_with in __init__.py;
        # triton v3.9.0 python/src/ir.cc:360-366).
        pass

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.plugin.add_atlas_ttir_cleanup_pipeline(pm)
        pm.run(mod, "make_ttir")
        return mod

    @staticmethod
    def make_gluon_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.plugin.add_atlas_gluon_preparation_pipeline(pm)
        pm.run(mod, "make_gluon_ttir")
        return mod

    @staticmethod
    def make_atlas_virtual(mod, metadata, options):
        metadata["name"] = mod.get_entry_func_name()
        metadata["shared"] = 0
        if options is not None:
            builder = ir.builder(mod.context)
            # The numerics options, fold_bias_into_dot among them, reach the passes as module tags
            # (include/triton-atlas/Dialect/TTAtlas/IR/Dialect.h), so every IR dump records them; the dialect verifies
            # them against the same generated tables.
            for name, spec in _NUMERICS_OPTIONS.items():
                value = getattr(options, name)
                if spec["type"] == "bool":
                    attr = builder.get_bool_attr(value)
                elif spec["type"] == "dot_scales":
                    # Python's IR bindings build no array attributes, so the list goes as a JSON string.
                    attr = builder.get_string_attr(
                        json.dumps([{"loc": loc, "s_x": s_x, "s_w": s_w} for loc, s_x, s_w in value]))
                else:
                    attr = builder.get_string_attr(value)
                mod.set_attr(f"ttatlas.{name}", attr)
            # Set only when on, so the IR with the option off is the same as before it existed.
            if options.keep_k_loop:
                mod.set_attr("ttatlas.keep_k_loop", builder.get_bool_attr(True))
            mod.set_attr("ttatlas.numerics_explicit",
                         builder.get_string_attr(json.dumps(list(options.numerics_explicit))))
            mod.set_attr("ttatlas.precision_policy", builder.get_string_attr(options.precision_policy))
            # Triton's Python IR bindings cannot build i64 or custom enum
            # attributes. This private handoff is normalized by our metadata
            # producer; shared typed encodings remain unchanged.
            placement = {"dram_base": options.dram_base, "layout": options.layout}
            if options.panel_dram_base is not None:  # only when set, so the IR with the option off is unchanged
                placement["panel_dram_base"] = options.panel_dram_base
            mod.set_attr("atlas_backend.options", builder.get_string_attr(json.dumps(placement, sort_keys=True)))
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        # The id keeps this compile's rejections apart from those of compiles running on other threads.
        compile_id = uuid.uuid4().hex
        try:  # covers the pipeline call too: it registers the id that the finally forgets
            passes.plugin.add_atlas_virtual_pipeline(pm, [compile_id])
            pm.run(mod, "make_atlas_virtual")
        except RuntimeError as err:
            refusals = _take_refusals(compile_id)
            if refusals:
                raise AtlasUnsupportedError(refusals) from err
            raise
        finally:
            _take_refusals(compile_id)  # forget the compile, whatever happened
        _warn_numerics(_export_kernel_metadata(mod, metadata, options))
        return str(mod)

    @staticmethod
    def make_atlas_program(src, metadata, options):
        # The program JSON as text: Triton caches a stage's output as str or bytes.
        return json.dumps(npu.emit(src))

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
        elif language == Language.GLUON:
            # Keep GLIR as an artifact and run G0/G1 before TTIR cleanup.
            stages["glir"] = lambda src, metadata: src
            stages["ttir"] = lambda src, metadata: self.make_gluon_ttir(src, metadata, options)
        else:
            raise NotImplementedError("the Atlas backend compiles Triton or Gluon kernels only")
        stages["atlas_virtual"] = lambda src, metadata: self.make_atlas_virtual(src, metadata, options)
        if self.target.arch == "npu":
            stages["atlas_program"] = lambda src, metadata: self.make_atlas_program(src, metadata, options)
