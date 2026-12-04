"""Tests for metadata transport, independently of unfinished compute passes."""
import importlib.util
import importlib.metadata
import json
import copy
import dataclasses
import pickle
import subprocess
import shutil
from pathlib import Path
import sys
import tempfile
import types
import unittest
import warnings
from unittest.mock import patch
from jsonschema import ValidationError

from triton._C.libtriton import ir
from triton._C import libtriton

ROOT = Path(__file__).resolve().parents[2]
# Use the installed library also loaded by Triton's backend discovery. Loading
# a second build copy registers different C++ dialect identities for ttatlas.
PLUGIN = Path(
    importlib.metadata.distribution("triton-atlas-backend").locate_file(
        "triton_atlas_backend/libtriton_atlas_backend.so"))
# Import only this lane's Python module without requiring package installation.
package = types.ModuleType("triton_atlas_backend")
package.PACKAGE_DIR = ROOT / "python/triton_atlas_backend"
package.PLUGIN_LIBRARY = PLUGIN
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location("triton_atlas_backend.compiler", package.PACKAGE_DIR / "compiler.py")
compiler = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = compiler
spec.loader.exec_module(compiler)

libtriton.passes.plugin.extend_with(str(PLUGIN))
libtriton.ir.extend_dialects_with(str(PLUGIN))

# One 32x32 BF16 tile copied from A to B: one input slot and one output slot.
COPY_BF16_TILE = """
module {
  tt.func @tile(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>) {
    %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %rows = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %cols = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %s = arith.constant dense<32> : tensor<32x1xi32>
    %scaled = arith.muli %rows, %s : tensor<32x1xi32>
    %rr = tt.broadcast %scaled : tensor<32x1xi32> -> tensor<32x32xi32>
    %cc = tt.broadcast %cols : tensor<1x32xi32> -> tensor<32x32xi32>
    %offsets = arith.addi %rr, %cc : tensor<32x32xi32>
    %pa = tt.splat %a : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %p = tt.addptr %pa, %offsets : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %x = tt.load %p : tensor<32x32x!tt.ptr<bf16>>
    %pb = tt.splat %b : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %q = tt.addptr %pb, %offsets : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    tt.store %q, %x : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
"""


class MetadataExportTest(unittest.TestCase):

    def manifest(self):
        golden = json.loads((ROOT / "docs/examples/ttatlas.kernel.v4.json").read_text())
        golden["name"] = "copy"
        return json.dumps(golden)

    def test_schema_and_semantic_rejections(self):
        original = json.loads(self.manifest())
        for mutate in (
                lambda m: m["inputs"][0].pop("host_dtype"),
                lambda m: m["inputs"][0].update(index=2),
                lambda m: m["inputs"][0].update(block=[0, 0, 33, 32]),
                lambda m: m.update(grid=[2, 1, 1]),
                lambda m: m["dram_base"].update(output=0x90002000),
                lambda m: m["outputs"][0].update(role="bias_bf16"),
        ):
            manifest = copy.deepcopy(original)
            mutate(manifest)
            with self.subTest(manifest=manifest), self.assertRaises((ValueError, ValidationError)):
                compiler._validate_kernel_metadata(json.dumps(manifest), "copy")

    def test_native_producer_and_determinism(self):
        command = [
            shutil.which("triton-atlas-opt"),
            str(ROOT / "test/Conversion/TritonToAtlasVirtual/convert/metadata.mlir"),
            "--convert-triton-to-atlas-virtual", "--verify-atlas-virtual-stream"
        ]
        first = subprocess.check_output(command, text=True)
        self.assertEqual(first, subprocess.check_output(command, text=True))
        context, module = self.parse(first)
        metadata = {}
        compiler._export_kernel_metadata(module, metadata)
        manifest = json.loads(metadata["ttatlas_kernel"])
        self.assertEqual([entry["kind"] for entry in manifest["inputs"]], ["constant", "memory"])
        self.assertEqual(manifest["inputs"][1]["offset"], 96)
        self.assertEqual(manifest["inputs"][1]["other"], 0xFF80)
        self.assertEqual(manifest["dram_base"], {"input": 0x91000000, "output": 0x91001000})

    def test_native_options_handoff(self):
        context, module = self.parse(COPY_BF16_TILE)
        module.context = context
        metadata = {"num_warps": 1}
        compiler.AtlasBackend.make_atlas_virtual(module, metadata, compiler.AtlasOptions(dram_base=0x90002000))
        manifest = json.loads(metadata["ttatlas_kernel"])
        self.assertEqual(manifest["dram_base"], {"input": 0x90002000, "output": 0x90002800})
        self.assertEqual(metadata["num_warps"], 1)

    def test_options_validation_and_cache(self):
        defaults = compiler.AtlasOptions()
        self.assertNotEqual(defaults.hash(), compiler.AtlasOptions(layout="tile_major").hash())
        self.assertNotEqual(defaults.hash(), compiler.AtlasOptions(dram_base=0x90002000).hash())
        for kwargs in ({"dram_base": -1}, {"dram_base": 0x90000001}, {"layout":
                                                                      "unknown"}, {"precision_policy": "unknown"}):
            with self.assertRaises(ValueError):
                compiler.AtlasOptions(**kwargs)

    def test_numerics_options_follow_the_spec(self):
        spec = json.loads((PLUGIN.parent / "numerics.json").read_text())
        defaults = compiler.AtlasOptions()
        for name, option in spec["options"].items():
            expected = tuple(option["default"]) if option["type"] == "dot_scales" else option["default"]
            self.assertEqual(getattr(defaults, name), expected, name)
        # The manifest schema writes the option values out; they must equal the spec's.
        schema = json.loads((Path(compiler.__file__).parent / "schemas/ttatlas.kernel.v4.schema.json").read_text())
        written = schema["properties"]["numerics"]["properties"]["options"]["properties"]
        self.assertEqual(set(written), set(spec["options"]))
        for name, option in spec["options"].items():
            if option["type"] != "dot_scales":
                self.assertEqual(written[name]["properties"]["value"]["enum"], option["values"], name)
        # An option left unset takes its default.
        self.assertEqual(defaults.add_rounding, "rne")
        self.assertIs(defaults.exp_clamp, True)
        self.assertEqual(defaults.f32_arithmetic, "bf16")
        for kwargs in (
            {"add_rounding": "nearest"},
            {"matmul_unit": "mxu2"},
            {"exp_clamp": 1},
            {"dot_bf16_operands": "quantize_fp8"},
            {"dot_fp8_scales": (("k.py:1:1", 0, 0), )},
            {"numerics_explicit": ("layout", )},
        ):
            with self.assertRaises(ValueError):
                compiler.AtlasOptions(**kwargs)
        quantize = compiler.AtlasOptions(dot_bf16_operands="quantize_fp8", dot_fp8_scales=[("k.py:9:1", 1, 2),
                                                                                           ("k.py:3:1", -127, 127)])
        self.assertEqual(quantize.dot_fp8_scales, (("k.py:3:1", -127, 127), ("k.py:9:1", 1, 2)))
        for scales in ([("k.py:1:1", 0, 0), ("k.py:1:1", 1, 1)], [("k.py:1:1", 128, 0)], [("", 0, 0)]):
            with self.assertRaises(ValueError):
                compiler.AtlasOptions(dot_bf16_operands="quantize_fp8", dot_fp8_scales=scales)

    def test_parse_options_records_explicit_names(self):
        backend = compiler.AtlasBackend.__new__(compiler.AtlasBackend)
        backend.target = types.SimpleNamespace(arch="virtual")
        options = backend.parse_options({"exp_clamp": True, "f32_arithmetic": None, "layout": "tile_major"})
        self.assertEqual(options.numerics_explicit, ("exp_clamp", ))
        self.assertEqual(options.f32_arithmetic, "bf16")
        # A kernel rebuilt from a saved specialization passes every field; its saved list wins.
        saved = backend.parse_options({**dataclasses.asdict(options), "numerics_explicit": ("matmul_unit", )})
        self.assertEqual(saved.numerics_explicit, ("matmul_unit", ))

    def test_module_map_resolves_libdevice_to_triton_cuda(self):
        from triton.language.extra.cuda import libdevice
        backend = compiler.AtlasBackend.__new__(compiler.AtlasBackend)
        self.assertEqual(backend.get_module_map(), {"triton.language.extra.libdevice": libdevice})

    def test_refusal_raises_with_op_and_location(self):
        context, module = self.parse(
            COPY_BF16_TILE.replace("tt.store %q, %x", "%y = math.sin %x : tensor<32x32xbf16>\n    tt.store %q, %y"))
        module.context = context
        with self.assertRaises(compiler.AtlasUnsupportedError) as caught:
            compiler.AtlasBackend.make_atlas_virtual(module, {}, compiler.AtlasOptions())
        self.assertEqual(caught.exception.op, "math.sin")
        self.assertTrue(caught.exception.reason.startswith("no lowering yet"), caught.exception.refusals)
        self.assertTrue(caught.exception.loc)
        self.assertIsNone(caught.exception.rule)
        copied = pickle.loads(pickle.dumps(caught.exception))
        self.assertEqual((copied.op, copied.refusals), (caught.exception.op, caught.exception.refusals))
        # A numerics rule that stops the kernel is named: f32_arithmetic = refuse refuses an f32 add.
        context, module = self.parse(
            COPY_BF16_TILE.replace(
                "tt.store %q, %x", "%f = arith.extf %x : tensor<32x32xbf16> to tensor<32x32xf32>\n"
                "    %fs = arith.addf %f, %f : tensor<32x32xf32>\n"
                "    %y = arith.truncf %fs : tensor<32x32xf32> to tensor<32x32xbf16>\n"
                "    tt.store %q, %y"))
        module.context = context
        with self.assertRaises(compiler.AtlasUnsupportedError) as caught:
            compiler.AtlasBackend.make_atlas_virtual(module, {}, compiler.AtlasOptions(f32_arithmetic="refuse"))
        self.assertEqual(caught.exception.rule, "triton-atlas/f32.support@f32_arithmetic=refuse")

    def test_reported_domain(self):
        # exp2 compiles; its manifest record says it assumes an input domain.
        context, module = self.parse(
            COPY_BF16_TILE.replace("tt.store %q, %x", "%y = math.exp2 %x : tensor<32x32xbf16>\n    tt.store %q, %y"))
        module.context = context
        metadata = {"num_warps": 1}
        compiler.AtlasBackend.make_atlas_virtual(module, metadata, compiler.AtlasOptions())
        (rule, ) = [
            r for r in json.loads(metadata["ttatlas_kernel"])["numerics"]["rules"] if r["site"] == "math.exp2:bf16"
        ]
        self.assertTrue(rule["flags"]["assumes_domain"])

    def test_one_numerics_warning_per_kernel(self):
        manifest = json.loads(self.manifest())
        planned = copy.deepcopy(manifest["numerics"]["rules"][0])
        planned.update(id="triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true", status="planned", count=2, bound="",
                       flags=dict.fromkeys(planned["flags"], False))
        retyped = {"site": "arith.addf:f32", "loc": "k.py:3:4", "count": 5, "change": "f32->bf16"}

        def report(rules, type_changes=()):
            parsed = copy.deepcopy(manifest)
            parsed["numerics"]["rules"] = copy.deepcopy(rules)
            parsed["numerics"]["type_changes"] = list(type_changes)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                compiler._warn_numerics(parsed)
            return [str(w.message) for w in caught if issubclass(w.category, compiler.AtlasNumericsWarning)]

        # Only planned rules and type changes are reported, in one warning; the dot's flags are in the manifest.
        self.assertEqual(report(manifest["numerics"]["rules"]), [])
        (text, ) = report(manifest["numerics"]["rules"] + [planned], [retyped])
        self.assertIn("2 planned: tt.dot:f8", text)
        self.assertIn("5 ops retyped f32->bf16", text)
        self.assertNotIn("differing from torch", text)
        self.assertTrue(text.endswith("(flags per rule: numerics.rules in the kernel's manifest)"), text)
        self.assertEqual(report([]), [])
        # A caller can turn the warning into an error.
        with warnings.catch_warnings():
            warnings.simplefilter("error", compiler.AtlasNumericsWarning)
            with self.assertRaises(compiler.AtlasNumericsWarning):
                compiler._warn_numerics({**manifest, "numerics": {**manifest["numerics"], "type_changes": [retyped]}})

    def parse(self, text):
        context = ir.context()
        ir.load_dialects(context)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".mlir") as source:
            source.write(text)
            source.flush()
            module = ir.parse_mlir_module(source.name, context)
        # Keep the native context alive for the module's lifetime.
        return context, module

    def function(self, manifest=None, name="copy"):
        attr = ""
        if manifest is not None:
            escaped = manifest.replace("\\", "\\\\").replace('"', '\\22')
            attr = f' attributes {{ttatlas.kernel = "{escaped}"}}'
        return f"func.func @{name}(){attr} {{return}}"

    def test_verbatim_native_attribute_and_cache_roundtrip(self):
        manifest = self.manifest()
        context, module = self.parse(self.function(manifest))
        metadata = {"name": "old", "shared": 8, "num_warps": 1}
        compiler._export_kernel_metadata(module, metadata)
        self.assertEqual(metadata["ttatlas_kernel"], manifest)
        self.assertEqual(metadata["name"], "copy")
        self.assertEqual(metadata["shared"], 0)
        cached = json.loads(json.dumps(metadata))
        self.assertEqual(cached, metadata)
        from collections import namedtuple
        self.assertEqual(namedtuple("KernelMetadata", cached)(**cached).ttatlas_kernel, manifest)

    def test_missing_manifest(self):
        context, module = self.parse(self.function())
        with self.assertRaisesRegex(ValueError, "missing finalized"):
            compiler._export_kernel_metadata(module, {})

    def test_mismatched_name(self):
        context, module = self.parse(self.function('{"version":4,"name":"other"}'))
        with self.assertRaisesRegex(ValueError, "matching the Atlas function name"):
            compiler._export_kernel_metadata(module, {})

    def test_multiple_functions(self):
        context, module = self.parse(self.function(name="a") + self.function(name="b"))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            compiler._export_kernel_metadata(module, {})

    def test_stage_exports_after_pipeline(self):
        manifest = self.manifest()

        class Module:
            context = object()
            converted = False

            def get_entry_func_name(self):
                return "copy"

            def walk(self, callback):
                if not self.converted:
                    raise AssertionError("export happened before conversion")
                callback(
                    types.SimpleNamespace(
                        get_name=lambda: "func.func",
                        get_str_attr=lambda key: {"sym_name": "copy", "ttatlas.kernel": manifest}.get(key)))

            def __str__(self):
                return "converted"

        class Manager:

            def enable_debug(self):
                pass

            def run(self, mod, stage):
                self.stage = stage
                mod.converted = True

        manager = Manager()
        module = Module()
        metadata = {}
        with patch.object(compiler, "ir", types.SimpleNamespace(pass_manager=lambda ctx: manager)), \
             patch.object(compiler, "passes", types.SimpleNamespace(
                 plugin=types.SimpleNamespace(add_atlas_virtual_pipeline=lambda pm, args: None))):
            self.assertEqual(compiler.AtlasBackend.make_atlas_virtual(module, metadata, None), "converted")
        self.assertEqual(metadata["ttatlas_kernel"], manifest)
        self.assertEqual(manager.stage, "make_atlas_virtual")


if __name__ == "__main__":
    unittest.main()
