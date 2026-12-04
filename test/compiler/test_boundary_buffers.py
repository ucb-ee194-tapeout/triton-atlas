"""The host packer: slot tiles from host tensors, byte order, and outputs (kernel metadata v2)."""
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "third_party/atlas-mlir/python"))
# Import the module itself: the package's __init__ needs the Triton plugin, which the packer does not.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("boundary", ROOT / "python/triton_atlas_backend/boundary.py")
boundary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(boundary)
from atlas_mlir_native.layout import pack_bf16_pair_halves, unpack_bf16_pair_halves  # noqa: E402

NEG_INF = 0xFF80


def slot(**kw):
    base = dict(index=0, kind="memory", arg=0, role="activation_bf16", offset=0, row_stride=32, col_stride=1,
                block=[0, 0, 32, 32], valid=[0, 0, 32, 32], other=None, vector_layout="none", transposed=False,
                host_dtype="bf16", tile_dtype="bf16")
    base.update(kw)
    return base


def bf16_buffer(values):
    return b"".join(v.to_bytes(2, "little") for v in values)


def logical(data):
    """Row-major 32x32 values from a BF16 slot's bytes, through atlas-mlir's own helper."""
    row_major = unpack_bf16_pair_halves(data)
    return [int.from_bytes(row_major[i:i + 2], "little") for i in range(0, 2048, 2)]


class PackerTest(unittest.TestCase):

    def test_bf16_split_half_order_matches_atlas_mlir(self):
        host = bf16_buffer(range(1024))
        data = boundary.pack_input_tile(slot(), host)
        self.assertEqual(data, pack_bf16_pair_halves(host))
        self.assertEqual(logical(data), list(range(1024)))

    def test_fp8_stays_row_major(self):
        host = bytes(range(256)) * 4
        data = boundary.pack_input_tile(slot(host_dtype="f8E4M3FN", tile_dtype="f8E4M3FN"), host)
        self.assertEqual(data, host)

    def test_valid_other_and_zero_regions(self):
        # 32 rows x 20 cols valid (stride 20 in the host), a block of 24 columns whose last 4 hold `other`.
        host = bf16_buffer([7] * (32 * 20))
        tile = logical(
            boundary.pack_input_tile(slot(row_stride=20, block=[0, 0, 32, 24], valid=[0, 0, 32, 20], other=NEG_INF),
                                     host))
        for row in range(32):
            for col in range(32):
                expected = 7 if col < 20 else NEG_INF if col < 24 else 0
                self.assertEqual(tile[row * 32 + col], expected, (row, col))
        # No `other`: masked lanes are 0.
        tile = logical(boundary.pack_input_tile(slot(row_stride=20, block=[0, 0, 32, 24], valid=[0, 0, 32, 20]), host))
        self.assertEqual(tile[20], 0)

    def test_offset_and_both_strides(self):
        host = bf16_buffer(range(100 * 64))
        tile = logical(boundary.pack_input_tile(slot(offset=5 * 64 + 9, row_stride=64, col_stride=1), host))
        self.assertEqual(tile[0], 5 * 64 + 9)
        self.assertEqual(tile[33], 6 * 64 + 10)
        tile = logical(boundary.pack_input_tile(slot(offset=3, row_stride=1, col_stride=100), host))
        self.assertEqual(tile[1], 3 + 100)
        self.assertEqual(tile[32], 4)

    def test_transposed(self):
        host = bf16_buffer(range(1024))
        tile = logical(boundary.pack_input_tile(slot(transposed=True), host))
        self.assertEqual(tile[1 * 32 + 0], 1)
        self.assertEqual(tile[0 * 32 + 1], 32)

    def test_constant_slot_is_raw_bits(self):
        pattern = [0x7FFF if i % 2 else 0xFFFF for i in range(1024)]
        tile = logical(boundary.pack_input_tile(dict(slot(kind="constant", pattern=pattern), arg=None), None))
        self.assertEqual(tile, pattern)

    def test_vector_layouts(self):
        host = bf16_buffer(range(100, 120))
        rows = logical(
            boundary.pack_input_tile(slot(row_stride=1, vector_layout="rows", block=[0, 0, 20, 1], valid=[0, 0, 20, 1]),
                                     host))
        self.assertEqual([rows[r * 32 + c] for r in (0, 19) for c in (0, 31)], [100, 100, 119, 119])
        self.assertEqual(rows[20 * 32], 0)  # lane 20 is outside the block
        cols = logical(
            boundary.pack_input_tile(
                slot(row_stride=1, vector_layout="cols", block=[0, 0, 20, 1], valid=[0, 0, 20, 1], other=NEG_INF),
                host))
        self.assertEqual([cols[r * 32 + c] for r in (0, 31) for c in (0, 19)], [100, 119, 100, 119])
        self.assertEqual(cols[20], 0)

    def test_e8m0_scale_codes_become_bf16_values(self):
        # A tl.dot_scaled scale: one E8M0 code per row, read as 2^(c - 127) in BF16, exact for every code. Expected bits
        # come from the float32 value 2^(c - 127) (its top half is the BF16 value), except the NaN code.
        codes = [0, 1, 2, 126, 127, 128, 253, 254, 255] + list(range(23))
        host = bytes(codes)
        tile = logical(
            boundary.pack_input_tile(
                slot(host_dtype="e8m0", vector_layout="rows", row_stride=1, block=[0, 0, 32, 1], valid=[0, 0, 32, 1]),
                host))
        for row, code in enumerate(codes):
            expected = 0x7FC0 if code == 255 else struct.unpack("<I", struct.pack("<f", 2.0**(code - 127)))[0] >> 16
            self.assertEqual({tile[row * 32 + col] for col in range(32)}, {expected}, (row, code))

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, "outside its host buffer"):
            boundary.pack_input_tile(slot(), bf16_buffer(range(1000)))
        with self.assertRaisesRegex(ValueError, "unsupported cast"):
            boundary.pack_input_tile(slot(host_dtype="bf16", tile_dtype="f8E4M3FN"), bf16_buffer(range(1024)))
        with self.assertRaisesRegex(ValueError, "no host buffer for kernel argument 3"):
            boundary.pack_inputs(dict(version=6, inputs=[slot(arg=3)], outputs=[]), {0: bytes(2048)})
        with self.assertRaisesRegex(ValueError, "no host buffer for kernel argument 3"):
            boundary.unpack_outputs(dict(version=6, inputs=[], outputs=[slot(arg=3)]), bytes(2048), {})
        with self.assertRaisesRegex(ValueError, "version-6"):
            boundary.pack_inputs(dict(version=1, inputs=[]), {})

    def test_outputs_write_only_the_valid_rectangle(self):
        values = list(range(1024))
        data = pack_bf16_pair_halves(bf16_buffer(values))
        host = bytearray(b"\x55\x55" * (40 * 40))
        boundary.unpack_output_tile(slot(offset=4 * 40 + 9, row_stride=40, valid=[0, 0, 3, 7]), data, host)
        for row in range(40):
            for col in range(40):
                got = int.from_bytes(host[2 * (row * 40 + col):2 * (row * 40 + col) + 2], "little")
                inside = 4 <= row < 7 and 9 <= col < 16
                self.assertEqual(got, (row - 4) * 32 + (col - 9) if inside else 0x5555, (row, col))

    def test_outputs_widen_to_f32_and_read_vectors(self):
        data = pack_bf16_pair_halves(bf16_buffer([0x3F80] * 1024))
        host = bytearray(4 * 8)
        boundary.unpack_output_tile(slot(host_dtype="f32", row_stride=1, vector_layout="rows", valid=[0, 0, 5, 1]),
                                    data, host)
        self.assertEqual(struct.unpack("<8f", host), (1.0, ) * 5 + (0.0, ) * 3)

    def test_window_round_trip(self):
        manifest = dict(version=6,
                        inputs=[slot(index=0),
                                slot(index=1, arg=1, host_dtype="f8E4M3FN", tile_dtype="f8E4M3FN")], outputs=[])
        window = boundary.pack_inputs(manifest, {0: bf16_buffer(range(1024)), 1: bytes(range(256)) * 4})
        self.assertEqual(len(window), 2 * boundary.SLOT_BYTES)
        self.assertEqual(window[:2048], pack_bf16_pair_halves(bf16_buffer(range(1024))))
        self.assertEqual(window[2048:3072], bytes(range(256)) * 4)

    def test_panel_tiles_sit_at_their_offsets(self):
        fp8 = dict(host_dtype="f8E4M3FN", tile_dtype="f8E4M3FN", offset_pid=[0, 0, 0], valid_pid=[[0, 0, 0]] * 4)
        manifest = dict(version=7, dram_base=dict(input=0, output=2048, panel=0x1000, panel_bytes=3072), inputs=[],
                        panel=[slot(arg=1, panel_offset=2048, **fp8),
                               slot(arg=0, panel_offset=0, **fp8)], outputs=[])
        self.assertEqual(boundary.pack_inputs(manifest, {}), b"")
        panel = boundary.pack_panel(manifest, {0: bytes(range(256)) * 4, 1: bytes(reversed(range(256))) * 4})
        self.assertEqual(panel, bytes(range(256)) * 4 + bytes(1024) + bytes(reversed(range(256))) * 4)
        self.assertEqual(boundary.for_cell(manifest, (0, 0, 0))["panel"][0]["panel_offset"], 2048)
        self.assertEqual(boundary.pack_panel(dict(version=6, inputs=[], outputs=[]), {}), b"")

    def test_bias_route_slots(self):
        # The bias on MXU1: for a finite bias b, the pieces of its lane times the selector (2^-6, 2^8, 2^-6, 2^8) sum to
        # b * 2^t exactly; unshift is 2^-t, shift is 2^t and the shifted scale is s * 2^t, all as BF16 bits.
        from fractions import Fraction

        def bf16(bits):
            return Fraction(struct.unpack("<f", (bits << 16).to_bytes(4, "little"))[0])

        def e4m3(code):
            sign, exponent, fraction = -1 if code & 128 else 1, (code >> 3) & 15, code & 7
            return sign * (Fraction(fraction, 8) * Fraction(1, 64) if exponent == 0 else
                           (1 + Fraction(fraction, 8)) * Fraction(2)**(exponent - 7))

        selector = [Fraction(1, 64), Fraction(256), Fraction(1, 64), Fraction(256)]
        biases = [0x0000, 0x8000, 0x3F80, 0xBF80, 0x3FAB, 0x0F80, 0x2000, 0x5000, 0xD0FF, 0x1234, 0xABCD, 0x4049]
        scales = [0x3F80, 0x4000, 0x3E80, 0xC000, 0x3F80, 0x0000, 0x3F80, 0x3F80, 0x3F80, 0x3000, 0x2000, 0x3F80]
        biases += [0] * (32 - len(biases))
        scales += [0x3F80] * (32 - len(scales))
        bias_host, scale_host = bf16_buffer(biases), bf16_buffer(scales)
        vector = dict(row_stride=1, vector_layout="cols", block=[0, 0, 32, 1], valid=[0, 0, 32, 1])
        pieces = slot(index=3, role="bias_pieces_fp8", tile_dtype="f8E4M3FN", **vector)
        tile = boundary.pack_input_tile(pieces, bias_host)
        self.assertEqual(len(tile), 1024)
        unshift = logical(boundary.pack_input_tile(slot(role="bias_unshift_bf16", **vector), bias_host))
        shift = logical(boundary.pack_input_tile(slot(role="bias_shift_bf16", k=32, **vector), bias_host))
        shifted_scale = logical(
            boundary.pack_input_tile(slot(role="scale_shifted_bf16", arg=1, k=32, companion=3, **vector), scale_host,
                                     (pieces, bias_host)))
        for lane, bits in enumerate(biases):
            total = sum(e4m3(tile[lane * 32 + k]) * selector[k] for k in range(4))
            self.assertFalse(any(tile[lane * 32 + k] for k in range(4, 32)))
            t = int(bf16(shift[lane]).numerator).bit_length() - 1 if bf16(shift[lane]) >= 1 else \
                -(int(1 / bf16(shift[lane])).bit_length() - 1)
            self.assertEqual(total, bf16(bits) * Fraction(2)**t, (lane, hex(bits)))
            self.assertEqual(bf16(unshift[lane]) * bf16(shift[lane]), 1)
            self.assertEqual(bf16(shifted_scale[lane]), bf16(scales[lane]) * bf16(shift[lane]), lane)
            self.assertEqual({shift[row * 32 + lane] for row in range(32)}, {shift[lane]})  # a column vector, every row

        # A bias that is infinite or NaN, a bias so large or small that its shifted scale leaves the exact range, a scale
        # outside it, and a contraction too long for the scale: the packer raises and names the option that keeps the
        # exact add.
        for bad_bias in (0x7F80, 0xFF80, 0x7FC0):
            with self.assertRaisesRegex(ValueError, "bias_on_mxu=False"):
                boundary.pack_input_tile(pieces, bf16_buffer([bad_bias] * 32))
        for bad_bias in (0x7F7F, 0x0001):
            with self.assertRaisesRegex(ValueError, "bias_on_mxu=False"):
                boundary.pack_input_tile(slot(role="bias_shift_bf16", k=32, **vector), bf16_buffer([bad_bias] * 32))
        tiny, huge = 0x0080, 0x7F00  # 2^-126 (below 2^-107), 2^127
        for bad_scale in (tiny, huge, 0x7F80, 0x0001):
            with self.assertRaisesRegex(ValueError, "bias_on_mxu=False"):
                boundary.pack_input_tile(slot(role="scale_shifted_bf16", arg=1, k=32, companion=3, **vector),
                                         bf16_buffer([bad_scale] * 32), (pieces, bias_host))
        with self.assertRaisesRegex(ValueError, "bias_on_mxu=False"):
            boundary.pack_input_tile(slot(role="scale_shifted_bf16", arg=1, k=2**20, companion=3, **vector),
                                     bf16_buffer([0x5E80] * 32), (pieces, bias_host))  # 2^70 * 2^20 * 480^2 > 2^127

    def test_bias_route_in_a_window(self):
        # pack_inputs finds the companion slot's host buffer by its argument.
        vector = dict(row_stride=1, vector_layout="cols", block=[0, 0, 32, 1], valid=[0, 0, 32, 1])
        manifest = dict(
            version=6, inputs=[
                slot(index=0, arg=1, role="scale_shifted_bf16", k=32, companion=1, **vector),
                slot(index=1, arg=2, role="bias_pieces_fp8", tile_dtype="f8E4M3FN", **vector)
            ], outputs=[])
        window = boundary.pack_inputs(manifest, {1: bf16_buffer([0x4000] * 32), 2: bf16_buffer([0x3F80] * 32)})
        self.assertEqual(len(window), 2 * boundary.SLOT_BYTES)
        # Lane 0 holds 1.0: one piece, code 13 << 3 = 2^6 under the selector's 2^-6 (t = 0).
        self.assertEqual(window[boundary.SLOT_BYTES:boundary.SLOT_BYTES + 4], bytes([104, 0, 0, 0]))
        with self.assertRaisesRegex(ValueError, "no host buffer for kernel argument 2"):
            boundary.pack_inputs(manifest, {1: bf16_buffer([0x4000] * 32)})


if __name__ == "__main__":
    unittest.main()
