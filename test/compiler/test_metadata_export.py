"""Tests for metadata transport, independently of unfinished compute passes."""
import importlib.util
import importlib.metadata
import json
import copy
import subprocess
import shutil
from pathlib import Path
import sys
import tempfile
import types
import unittest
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
        golden = json.loads((ROOT / "docs/examples/ttatlas.kernel.v3.json").read_text())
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
            shutil.which("triton-atlas-opt"), "-", "--convert-triton-to-atlas-virtual", "--verify-atlas-virtual-stream"
        ]
        # The lit file holds several cases split by "// -----"; the golden check uses the first (default options).
        source = (ROOT / "test/convert/metadata.mlir").read_text().split("// -----")[0]
        first = subprocess.check_output(command, input=source, text=True)
        self.assertEqual(first, subprocess.check_output(command, input=source, text=True))
        context, module = self.parse(first)
        metadata = {}
        compiler._export_kernel_metadata(module, metadata)
        manifest = json.loads(metadata["ttatlas_kernel"])
        self.assertEqual([entry["kind"] for entry in manifest["inputs"]], ["constant", "memory"])
        self.assertEqual(manifest["inputs"][1]["offset"], 96)
        self.assertEqual(manifest["inputs"][1]["other"], 0xFF80)
        self.assertEqual(manifest["dram_base"], {"input": 0x91000000, "output": 0x91001000})
        # The pass test's module has no numerics tags: every option reads as its default.
        self.assertEqual(manifest["numerics"]["profile"], "isa")
        self.assertEqual(manifest["numerics"]["options"]["matmul_unit"], {"value": "mxu1", "explicit": False})
        self.assertEqual(manifest["numerics"]["rules_not_torch_exact"], [])

    def test_native_options_handoff(self):
        context, module = self.parse(COPY_BF16_TILE)
        module.context = context
        metadata = {"num_warps": 1}
        compiler.AtlasBackend.make_atlas_virtual(module, metadata, compiler.AtlasOptions(dram_base=0x90002000))
        manifest = json.loads(metadata["ttatlas_kernel"])
        self.assertEqual(manifest["dram_base"], {"input": 0x90002000, "output": 0x90002800})
        self.assertEqual(metadata["num_warps"], 1)
        self.assertEqual(manifest["numerics"]["options"]["exp_clamp"], {"value": False, "explicit": False})

    def test_numerics_options_reach_manifest(self):
        backend = compiler.AtlasBackend(types.SimpleNamespace(backend="atlas", arch="virtual"))
        for kwargs, profile, option, expected in (
            ({"numerics_profile": "torch"}, "torch", "f32_arithmetic", {"value": "refuse", "explicit": False}),
            ({"exp_clamp": True}, "isa", "exp_clamp", {"value": True, "explicit": True}),
            ({"matmul_unit": "mxu1"}, "isa", "matmul_unit", {"value": "mxu1", "explicit": True}),
            ({"matmul_unit": "mxu0"}, "isa", "matmul_unit", {"value": "mxu0", "explicit": True}),
            ({"fold_bias_into_dot": True}, "isa", "fold_bias_into_dot", {"value": True, "explicit": True}),
            ({"f32_arithmetic": "refuse"}, "isa", "f32_arithmetic", {"value": "refuse", "explicit": True}),
        ):
            with self.subTest(kwargs=kwargs):
                context, module = self.parse(COPY_BF16_TILE)
                module.context = context
                metadata = {}
                compiler.AtlasBackend.make_atlas_virtual(module, metadata, backend.parse_options(kwargs))
                numerics = json.loads(metadata["ttatlas_kernel"])["numerics"]
                self.assertEqual(numerics["profile"], profile)
                self.assertEqual(numerics["options"][option], expected)
                self.assertNotIn("dot_fp8_scales", numerics)

    def test_quantize_fp8_needs_a_matching_pass(self):
        # No pass matches the declared scales to their dots yet, so pass 7 refuses the option.
        backend = compiler.AtlasBackend(types.SimpleNamespace(backend="atlas", arch="virtual"))
        context, module = self.parse(COPY_BF16_TILE)
        module.context = context
        options = backend.parse_options({"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": [[1, -2]]})
        # The pass names the reason in its diagnostic; the exception only says the pipeline failed.
        with self.assertRaisesRegex(RuntimeError, "PassManager::run failed"):
            compiler.AtlasBackend.make_atlas_virtual(module, {}, options)

    def test_options_validation_and_cache(self):
        defaults = compiler.AtlasOptions()
        self.assertNotEqual(defaults.hash(), compiler.AtlasOptions(layout="tile_major").hash())
        self.assertNotEqual(defaults.hash(), compiler.AtlasOptions(dram_base=0x90002000).hash())
        for kwargs in ({"dram_base": -1}, {"dram_base": 0x90000001}, {"layout":
                                                                      "unknown"}, {"precision_policy": "unknown"}):
            with self.assertRaises(ValueError):
                compiler.AtlasOptions(**kwargs)

    def test_numerics_options(self):
        defaults = compiler.AtlasOptions()
        self.assertEqual((defaults.numerics_profile, defaults.matmul_unit, defaults.exp_clamp, defaults.f32_arithmetic),
                         ("isa", "mxu1", False, "bf16"))
        self.assertEqual((defaults.dot_bf16_operands, defaults.dot_fp8_scales), ("refuse", ()))
        for kwargs in ({"exp_clamp": True}, {"matmul_unit": "mxu0"}, {"numerics_profile": "torch"},
                       {"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": ((1, 1), )}):
            self.assertNotEqual(defaults.hash(), compiler.AtlasOptions(**kwargs).hash())
        # JSON turns tuples into lists; the options stay hashable.
        listed = compiler.AtlasOptions(dot_bf16_operands="quantize_fp8", dot_fp8_scales=[[1, 2], [3, 4]])
        self.assertEqual(listed.dot_fp8_scales, ((1, 2), (3, 4)))
        hash(listed.dot_fp8_scales)
        # Torch's effective f32 arithmetic is refuse.
        self.assertEqual(compiler.AtlasOptions(numerics_profile="torch").f32_arithmetic, "refuse")
        for kwargs, message in (
            ({"numerics_profile": "fast"}, "numerics_profile"),
            ({"matmul_unit": "mxu2"}, "matmul_unit"),
            ({"f32_arithmetic": "f32"}, "f32_arithmetic"),
            ({"dot_bf16_operands": "fp8"}, "dot_bf16_operands"),
            ({"exp_clamp": 1}, "exp_clamp"),
            ({"numerics_profile": "torch", "matmul_unit": "mxu0"}, "matmul_unit"),
            ({"numerics_profile": "torch", "exp_clamp": True}, "exp_clamp"),
            ({"numerics_profile": "torch", "fold_bias_into_dot": True}, "fold_bias_into_dot"),
            ({"numerics_profile": "torch", "f32_arithmetic": "bf16", "numerics_explicit":
              ("f32_arithmetic", )}, "f32_arithmetic"),
            ({"dot_bf16_operands": "quantize_fp8"}, "dot_fp8_scales"),
            ({"dot_fp8_scales": ((1, 2), )}, "dot_fp8_scales"),
            ({"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": ((1, ), )}, "dot_fp8_scales"),
            ({"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": ((1.0, 2), )}, "dot_fp8_scales"),
            ({"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": 5}, "dot_fp8_scales"),
            ({"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": ((128, 0), )}, "dot_fp8_scales"),
            ({"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": ((0, -128), )}, "dot_fp8_scales"),
            ({"numerics_explicit": ("bogus", )}, "numerics_explicit"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                compiler.AtlasOptions(**kwargs)

    def test_explicit_options_are_recorded(self):
        backend = compiler.AtlasBackend(types.SimpleNamespace(backend="atlas", arch="virtual"))
        self.assertEqual(backend.parse_options({}).numerics_explicit, ())
        self.assertEqual(backend.parse_options({"exp_clamp": False, "num_warps": 1}).numerics_explicit, ("exp_clamp", ))
        # A saved specialization passes every field back, so its own list wins.
        saved = backend.parse_options({"matmul_unit": "mxu0"}).__dict__
        self.assertEqual(backend.parse_options(saved).numerics_explicit, ("matmul_unit", ))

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
        context, module = self.parse(self.function('{"version":3,"name":"other"}'))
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
                 plugin=types.SimpleNamespace(add_atlas_virtual_pipeline=lambda pm: None))):
            self.assertEqual(compiler.AtlasBackend.make_atlas_virtual(module, metadata, None), "converted")
        self.assertEqual(metadata["ttatlas_kernel"], manifest)
        self.assertEqual(manager.stage, "make_atlas_virtual")


if __name__ == "__main__":
    unittest.main()
