import operator
import unittest

from triton_atlas_backend.roofline import RooflineSpec, analyze_fx, analyze_program


class Meta:
    def __init__(self, shape, dtype="torch.float16"):
        self.shape = shape
        self.dtype = dtype


class Node:
    def __init__(self, name, op, target, args=(), meta=None):
        self.name = name
        self.op = op
        self.target = target
        self.args = args
        self.kwargs = {}
        self.meta = {"tensor_meta": meta} if meta is not None else {}


class Graph:
    def __init__(self, nodes):
        self.nodes = nodes


class RooflineTest(unittest.TestCase):
    def test_fx_matmul_and_elementwise_accounting(self):
        lhs = Node("lhs", "placeholder", "lhs", meta=Meta((32, 64)))
        rhs = Node("rhs", "placeholder", "rhs", meta=Meta((64, 16)))
        product = Node("product", "call_function", operator.matmul, (lhs, rhs), Meta((32, 16)))
        output = Node("output", "call_function", operator.add, (product, product), Meta((32, 16)))
        report = analyze_fx(Graph([lhs, rhs, product, output]))
        self.assertEqual(report.flops, 2 * 32 * 16 * 64 + 32 * 16)
        self.assertEqual(report.bytes_read, 32 * 64 * 2 + 64 * 16 * 2 + 2 * 32 * 16 * 2)
        self.assertEqual(report.bytes_written, 32 * 16 * 2 + 32 * 16 * 2)
        self.assertGreater(report.arithmetic_intensity, 1.0)

    def test_program_uses_manifest_and_one_mxu_utilization(self):
        program = {
            "instructions": [{"operation": "atlas.mxu_matmul", "fields": {"unit": 0}}],
            "kernel_manifest": {
                "inputs": [{"tile_dtype": "f8E4M3FN"}, {"tile_dtype": "f8E4M3FN"}],
                "outputs": [{"tile_dtype": "bf16"}],
            },
        }
        report = analyze_program(program, spec=RooflineSpec(), measured_cycles=32)
        self.assertEqual(report.flops, 2 * 32**3)
        self.assertEqual(report.bytes_read, 2 * 1024)
        self.assertEqual(report.bytes_written, 2048)
        self.assertAlmostEqual(report.flop_utilization, 1.0)
        self.assertGreater(report.memory_bound_cycles, report.compute_bound_cycles)


if __name__ == "__main__":
    unittest.main()
