"""Portable oracle tests; run independently of instruction execution."""
from fractions import Fraction
import unittest

import random

from reference import (acc_to_fp8, add, bf16, column_sum, deterministic_inputs, fp8, from_fp8, golden_path,
                       in_rne_add_domain, inner_product_dot, matmul_relu, maximum, minimum, mul, mxu0_chain, mxu1_chain,
                       mxu_matmul, qualified_rne_add, rne_add, round_bf16, row_sum, sub, systolic_dot, to_fp8, unary)


class ReferenceTest(unittest.TestCase):

    def test_decoding(self):
        for code, value in ((0, 0), (0x80, 0), (0x30, Fraction(1, 2)), (0x38, 1), (0xBC, Fraction(-3, 2)), (0x7E, 448)):
            self.assertEqual(fp8(code), value)
        for code in (1, 0x7F, 0xFF):
            with self.assertRaises(ValueError):
                fp8(code)

    def test_rounding_ties_and_carry(self):
        self.assertEqual(round_bf16(1 + Fraction(1, 256)), 0x3F80)
        self.assertEqual(round_bf16(1 + Fraction(3, 256)), 0x3F82)
        self.assertEqual(round_bf16(-1 - Fraction(3, 256)), 0xBF82)
        self.assertEqual(round_bf16(2 - Fraction(1, 256)), 0x4000)
        self.assertEqual(round_bf16(0), 0)
        for code in (0x0080, 0x3F80, 0xBF81, 0x7F7F):
            self.assertEqual(round_bf16(bf16(code)), code)

    def test_k_order_rounding_is_not_one_final_cast(self):
        a, b = bytearray(1024), bytearray(1024)
        a[:3] = bytes((0x38, 0x18, 0x18))
        b[0], b[32], b[64] = 0x38, 0x18, 0x18
        result = matmul_relu(a, b)
        self.assertEqual(int.from_bytes(result[:2], "little"), 0x3F80)
        self.assertEqual(round_bf16(1 + Fraction(2, 256)), 0x3F81)
        self.assertEqual(result[2:], bytes(2046))

    def test_deterministic_inputs_and_relu(self):
        a, b = deterministic_inputs()
        self.assertEqual((a, b), deterministic_inputs())
        self.assertNotEqual(a, b)
        self.assertTrue(any(fp8(x) < 0 for x in a))
        # All-one A and negative-one B must be entirely zero after ReLU.
        self.assertEqual(matmul_relu(bytes([0x38]) * 1024, bytes([0xB8]) * 1024), bytes(2048))

    def test_row_major_orientation_with_identity(self):
        a, _ = deterministic_inputs()
        identity = bytearray(1024)
        for i in range(32):
            identity[i * 32 + i] = 0x38
        expected = b"".join(round_bf16(max(fp8(code), 0)).to_bytes(2, "little") for code in a)
        self.assertEqual(matmul_relu(a, identity), expected)

    def test_mxu0_chain_agrees_with_the_exact_rational_reference(self):
        # Two independent derivations of MXU0 on the fixture: the rtl-math port and the exact-rational reference.
        a, b = deterministic_inputs()
        codes = [maximum(x, 0) for x in mxu_matmul(a, b, 32, 32, 32, mxu0_chain)]
        self.assertEqual(b"".join(x.to_bytes(2, "little") for x in codes), matmul_relu(a, b))

    def test_mxu1_chain_is_ascending_k32_slices_zero_padded(self):
        a, w = (list(tile[:64]) for tile in deterministic_inputs())
        first = inner_product_dot(a[:32], w[:32], 0)
        self.assertEqual(mxu1_chain(a, w), inner_product_dot(a[32:], w[32:], first))
        # K = 40: the second instruction holds 8 values, then zero codes
        padded = inner_product_dot(a[32:40] + [0] * 24, w[32:40] + [0] * 24, first)
        self.assertEqual(mxu1_chain(a[:40], w[:40]), padded)
        # a seeded chain continues from the pushed accumulator instead of +0
        self.assertEqual(mxu1_chain(a, w, 0x3F80),
                         inner_product_dot(a[32:], w[32:], inner_product_dot(a[:32], w[:32], 0x3F80)))

    def test_rne_add_rounds_once_to_nearest_even(self):
        # 1 + 2**-8 is a tie: 1.0 is even, so it stays; (1 + 2**-7) + 2**-8 is a tie that rounds up to the even
        # 1 + 2**-6; 1 + 3 * 2**-9 rounds up, and the VPU add truncates it to 1.0
        self.assertEqual(rne_add(0x3F80, 0x3B80), 0x3F80)
        self.assertEqual(rne_add(0x3F81, 0x3B80), 0x3F82)
        self.assertEqual(rne_add(0x3F80, 0x3BC0), 0x3F81)
        self.assertEqual(add(0x3F80, 0x3BC0), 0x3F80)
        # signed zeros: x + -x is +0, -0 + -0 is -0
        self.assertEqual(rne_add(0x3F80, 0xBF80), 0)
        self.assertEqual(rne_add(0x8000, 0x8000), 0x8000)
        self.assertEqual(rne_add(0x0000, 0x8000), 0)
        self.assertTrue(in_rne_add_domain(0x2F80) and in_rne_add_domain(0xCF80) and in_rne_add_domain(0x8000))
        self.assertFalse(in_rne_add_domain(0x2F7F) or in_rne_add_domain(0x4F81) or in_rne_add_domain(0x7F80))


def _hex(field):
    return int(field, 16)


def _hexes(field):
    return [_hex(x) for x in field.split(",")]


# golden.txt tag -> the function that computes a case's result from its fields before the expected one,
# as rtl-math/tests/golden.rs pairs them
GOLDEN_CHECKS = {
    "fma": lambda x: systolic_dot([_hex(x[0])], [_hex(x[1])], _hex(x[2])),
    "sa": lambda x: systolic_dot(_hexes(x[0]), _hexes(x[1]), _hex(x[2])),
    "ipt": lambda x: inner_product_dot(_hexes(x[0]), _hexes(x[1]), _hex(x[2])),
    "pack": lambda x: to_fp8(_hex(x[0]), _hex(x[1])),
    "quant": lambda x: acc_to_fp8(_hex(x[0]), _hex(x[1])),
    "unpack": lambda x: from_fp8(_hex(x[0]), _hex(x[1])),
    "add": lambda x: add(_hex(x[0]), _hex(x[1])),
    "sub": lambda x: sub(_hex(x[0]), _hex(x[1])),
    "mul": lambda x: mul(_hex(x[0]), _hex(x[1])),
    "min": lambda x: minimum(_hex(x[0]), _hex(x[1])),
    "max": lambda x: maximum(_hex(x[0]), _hex(x[1])),
    "rowsum": lambda x: row_sum(_hexes(x[0])),
    "colsum": lambda x: column_sum(_hexes(x[0])),
    "unary": lambda x: unary(x[0], _hex(x[1])),
}


class RtlMathGoldenTest(unittest.TestCase):
    """reference.py's rtl-math port against penguin-perfmodel's golden cases. Needs PENGUIN_PERFMODEL."""

    def test_golden_cases(self):
        lines = golden_path().read_text().splitlines()
        self.assertTrue(lines, "golden.txt is empty")
        wrong = []
        for number, line in enumerate(lines, 1):
            tag, *fields = line.split()
            got = GOLDEN_CHECKS[tag](fields[:-1])
            if got != _hex(fields[-1]):
                wrong.append(f"line {number}: {line}: got {got:x}")
        self.assertEqual(wrong, [], f"{len(wrong)} of {len(lines)} golden cases wrong")

    def test_qualified_rne_add_is_rne_on_its_domain(self):
        # Route 2 against the exact RNE sum: random domain pairs, near-ties around 1.0 of both signs, x + -x and
        # the signed zeros. The full domain (16,388**2 pairs) is checked outside the tests.
        codes = [0, 0x8000, *range(0x2F80, 0x4F81), *range(0xAF80, 0xCF81)]
        generator = random.Random(1)
        pairs = [(generator.choice(codes), generator.choice(codes)) for _ in range(20000)]
        pairs += [(a, b) for a in range(0x3F80, 0x3F90) for b in (*range(0x3B00, 0x3C10), *range(0xBB00, 0xBC10))]
        pairs += [(x, x ^ 0x8000) for x in codes[:500]] + [(0x8000, 0x8000), (0, 0x8000), (0x8000, 0)]
        wrong = [(hex(a), hex(b)) for a, b in pairs if qualified_rne_add(a, b) != rne_add(a, b)]
        self.assertEqual(wrong, [], f"{len(wrong)} of {len(pairs)} pairs wrong")

    def test_inner_product_normalizes_short_sums(self):
        # Sums that cancel to fewer than eight bits, which INToRecFN normalizes: two 32-term passes of a
        # SmolVLA qk matmul seen on silicon and in RTL simulation. From penguin-perfmodel
        # rtl-math/tests/golden.rs `inner_product_normalizes_short_sums` at bb2d5cd.
        a46 = [
            219, 180, 224, 235, 100, 91, 110, 113, 241, 96, 200, 104, 68, 231, 240, 110, 225, 81, 234, 233, 103, 105,
            100, 222, 236, 229, 241, 109, 236, 97, 84, 104
        ]
        w46 = [
            93, 191, 104, 220, 112, 105, 219, 198, 236, 75, 95, 233, 222, 234, 236, 109, 105, 217, 91, 108, 233, 110,
            84, 227, 89, 241, 84, 49, 91, 81, 79, 178
        ]
        a47 = [
            213, 238, 234, 193, 228, 196, 218, 111, 230, 116, 109, 112, 233, 79, 102, 220, 101, 112, 233, 178, 74, 76,
            205, 233, 232, 91, 230, 104, 236, 220, 236, 102
        ]
        w47 = [
            93, 224, 225, 84, 234, 231, 240, 212, 229, 193, 114, 104, 218, 240, 96, 104, 223, 217, 82, 83, 100, 220,
            232, 106, 233, 227, 232, 225, 76, 234, 221, 235
        ]
        # -48 anchor units (six bits), and +64 (seven)
        self.assertEqual(inner_product_dot(a46, w46, 0xC717), 0xBDC0)
        self.assertEqual(inner_product_dot(a47, w47, 0xC702), 0x3E00)


if __name__ == "__main__":
    unittest.main()
