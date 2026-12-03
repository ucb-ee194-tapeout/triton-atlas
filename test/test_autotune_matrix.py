"""Catalog tests for the model-backed workload families."""

import importlib.util
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).parents[1]
TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None
if TRITON_AVAILABLE:
    SPEC = importlib.util.spec_from_file_location("atlas_autotune_matrix", ROOT / "tools/demo/atlas_autotune_matrix.py")
    MATRIX = importlib.util.module_from_spec(SPEC)
    sys.modules[SPEC.name] = MATRIX
    assert SPEC.loader is not None
    SPEC.loader.exec_module(MATRIX)
else:
    MATRIX = None


@unittest.skipUnless(TRITON_AVAILABLE, "Triton is installed on the BWRC validation environment")
class AutotuneMatrixCatalogTest(unittest.TestCase):
    def test_covers_vla_kernel_families(self):
        workloads = MATRIX.all_workloads()
        names = {workload.name for workload in workloads}
        self.assertTrue({
            "attention_qk32",
            "residual32",
            "layernorm_center32",
            "patch_projection32",
            "action_head32",
        } <= names)

    def test_candidates_are_unique_and_have_inputs(self):
        for workload in MATRIX.all_workloads():
            self.assertGreaterEqual(len(workload.candidates), 2, workload.name)
            self.assertEqual(len({candidate.name for candidate in workload.candidates}), len(workload.candidates))
            self.assertTrue(workload.inputs, workload.name)
            for candidate in workload.candidates:
                self.assertTrue(all(isinstance(key, str) for key in candidate.signature), workload.name)
                self.assertTrue(all(isinstance(value, str) for value in candidate.signature.values()), workload.name)


if __name__ == "__main__":
    unittest.main()
