"""Host packer: moves tiles between host tensors and the device's DRAM slots, from the kernel metadata's slot list.

A slot is a 32x32 tile (a vector slot is one lane per row or column, repeated across the tile). Per slot:
memory inside `valid` is gathered from the host tensor with both strides, `other` (0 when there is none) fills the
rest of `block`, and everything outside `block` is 0, all in the slot's tile dtype. A constant slot is its raw
`pattern`. A transposed slot is written transposed. `block` and `valid` are [lo_row, lo_col, hi_row, hi_col] in
tile-local coordinates; a vector slot's lanes run from lo_row to hi_row of them (lane i at offset + i * row_stride).
On a grid, `offset_pid` and `valid_pid` make a memory slot's offset and valid fields affine in the program IDs;
for_cell() evaluates them for one program and clamps valid to block.

Bytes: FP8 tiles are row-major (1024 bytes); BF16 tiles use atlas-mlir's split-half order (2048 bytes): element
(row, col) at byte (col // 16) * 1024 + (row * 16 + col % 16) * 2. Slot i sits at base + i * SLOT_BYTES.

A version-7 manifest adds a panel: the FP8 tiles that only the kernel's K loops read are not window slots but listed in
`panel`, each with a `panel_offset` and the same fields as a window slot. They are packed like window slots and sit at
dram_base.panel + panel_offset (pack_panel). atlas-hw: an FP8 tile is one 1 KiB tensor register
(atlas::kAtlasRegisterBytes, atlas-mlir@79fd101:include/Atlas/AtlasTarget.h:49), the panel's tile size.

Host buffers hold encoded elements, little endian: bf16 and f8E4M3FN raw bits, f32, or e8m0 (one byte, the E8M0
code of a tl.dot_scaled scale). Only the casts the compiler folds into a slot exist: the same dtype on input (f32
inputs are rejected by the compiler), e8m0 to bf16 on input, BF16 to f32 on output.

An e8m0 code c is the value 2^(c - 127), so its BF16 bits are c << 7 for c in 1..254, which is exact; c = 0 is 2^-127,
a BF16 subnormal (0x0040), and c = 255 is the E8M0 NaN (0x7FC0). Every code converts exactly.

Bias on MXU1 (numerics rule triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false). The kernel adds a
bias vector b to the scaled dot result y with one more MXU1 instruction, which needs b as FP8 pieces, so the packer
derives these slots from the bias (and scale) arguments, one lane per output column:
- bias_pieces_fp8: row n of the FP8 tile is [hi, hi, lo, lo, 0, ...] for lane n, the codes `_pack_bias` returns. b * 2^t
  = hi * 2^-6 + hi' * 2^8 + lo * 2^-6 + lo' * 2^8 (one of each pair is 0), each piece exact in E4M3. The device multiplies
  this tile by a constant selector tile (2^-6, 2^8, 2^-6, 2^8 across k) and adds the result to y * 2^t in the MXU1
  accumulator: one rounding, so the sum is round-to-nearest-even of y + b.
- bias_unshift_bf16 (2^-t) and bias_shift_bf16 (2^t): per lane vectors; scale_shifted_bf16 is the scale times 2^t, read
  from its own argument with the bias lanes of its `companion` slot (the bias_pieces_fp8 slot of the same tile).
t is the power of two with the smallest |t| that puts both pieces of b * 2^t in the selector's range (exponents -12 to
15); the pieces split b's 8-bit significand into its top 4 bits and the rest.
Range check, per column, with s the scale (1 when the kernel has none) and s' = s * 2^t: b is finite, and s and s' are
zero or normal with magnitude at least 2^-107 and |s|, |s'| * K * 480^2 * (1 + 2^-8)^(K/32) < 2^127, K the kernel's
contraction length (the slot's `k`). Every nonzero MXU1 result is a multiple of 2^-19 below K * 480^2 * (1 + 2^-8)^(K/32)
(480 is the largest E4M3 magnitude the MXU multiplies; each K32 instruction rounds once), so inside the check y and
y * 2^t are never infinite, NaN or subnormal, and the sum is exact. Outside it the packer raises: the user can set
bias_on_mxu=False.
"""
import struct

SCHEMA_VERSIONS = (6, 7)
SLOT_BYTES = 2048
_SIZE = {"bf16": 2, "f8E4M3FN": 1, "f32": 4, "e8m0": 1}
_E8M0_ZERO_BF16, _E8M0_NAN_BF16 = 0x0040, 0x7FC0
_BIAS_ROUTE_ROLES = ("bias_pieces_fp8", "bias_unshift_bf16", "bias_shift_bf16", "scale_shifted_bf16")


def _check_version(manifest):
    if manifest.get("version") not in SCHEMA_VERSIONS:
        raise ValueError(f"packer needs a version-6 or version-7 kernel manifest, got {manifest.get('version')!r}")


def _host_size(dtype):
    if dtype not in _SIZE:
        raise ValueError(f"unsupported host dtype {dtype!r}")
    return _SIZE[dtype]


def _to_tile_bits(host, index, host_dtype, tile_dtype):
    """The raw element at `index` of a host buffer, as raw bits of the tile dtype."""
    size = _host_size(host_dtype)
    raw = int.from_bytes(host[index * size:(index + 1) * size], "little")
    if host_dtype == tile_dtype:
        return raw
    if host_dtype == "e8m0" and tile_dtype == "bf16":
        return {0: _E8M0_ZERO_BF16, 255: _E8M0_NAN_BF16}.get(raw, raw << 7)
    raise ValueError(f"unsupported cast from host {host_dtype} to tile {tile_dtype}")


def _lanes(slot, host):
    """The 32 lane values of a vector slot, as raw bits of the host dtype: the gathered elements inside valid, `other`
    (0 when there is none) in the rest of block, 0 outside block."""
    size = _host_size(slot["host_dtype"])
    if len(host) % size:
        raise ValueError("host buffer length disagrees with its dtype")
    count = len(host) // size
    block, valid = slot["block"], slot["valid"]
    lanes = [slot["other"] or 0 if block[0] <= i < block[2] else 0 for i in range(32)]
    for i in range(valid[0], valid[2]):
        index = slot["offset"] + i * slot["row_stride"]
        if not 0 <= index < count:
            raise ValueError(f"the slot of argument {slot['arg']} reads element {index}, outside its host buffer")
        lanes[i] = int.from_bytes(host[index * size:(index + 1) * size], "little")
    return lanes


def _fill(tile, lo_row, lo_col, hi_row, hi_col, value):
    for row in range(lo_row, hi_row):
        tile[row * 32 + lo_col:row * 32 + hi_col] = [value] * (hi_col - lo_col)


def _pack_bias(bits):
    """(t, codes) for one finite BF16 bias: b * 2^t = the sum of the four E4M3 codes times the selector's 2^-6, 2^8,
    2^-6, 2^8 (hi under the first pair, lo under the second; all 0 for a zero bias, with t = 0). Every finite BF16
    bias, packed this way, was run through the whole sequence against every BF16 y with penguin-perfmodel@bb2d5cd
    rtl-math (inner_product_dot, mul): all match RNE(y + b) when y * 2^t is zero or normal, except -0 + -0."""
    codes = [0] * 4
    if bits & 0x7FFF == 0:
        return 0, codes
    sign, exponent, fraction = bits >> 15, (bits >> 7) & 255, bits & 127
    if exponent == 0:  # a subnormal: normalise its significand to 8 bits
        lead = fraction.bit_length() - 1
        significand, p0 = fraction << (7 - lead), lead - 133
    else:
        significand, p0 = 128 | fraction, exponent - 127
    low_part = significand & 15
    floor = -5 if low_part else -12
    t = floor - p0 if p0 < floor else (15 - p0 if p0 > 15 else 0)

    def put(base, piece_exponent, piece_fraction):
        # a piece of exponent <= 1 goes under the selector's 2^-6, else under 2^8; either way its code's exponent is
        # in -6..7, which E4M3 holds
        row, anchor = (base, -6) if piece_exponent <= 1 else (base + 1, 8)
        codes[row] = sign << 7 | (piece_exponent - anchor + 7) << 3 | piece_fraction

    put(0, p0 + t, (significand >> 4) & 7)
    if low_part:
        lead = low_part.bit_length() - 1
        put(2, p0 + t - 7 + lead, (low_part << (3 - lead)) & 7)
    return t, codes


def _route_columns(slot, scales, biases):
    """(t, codes) per column, after the range check of the module docstring; raises ValueError naming the column.
    Only the slot that pass 6 gave `k` (the shifted scale, or the shift when there is no scale) gets the range check;
    the bias pieces get the finiteness check alone."""
    k = slot.get("k")
    bound = k * 480.0**2 * (1 + 2.0**-8)**(k / 32) if k else None
    packs = []
    for lane, (scale, bias) in enumerate(zip(scales, biases)):
        where = f"column {lane} of the tile at element {slot['offset']} of argument {slot['arg']}"
        advice = "; pass bias_on_mxu=False to keep the exact add"
        if (bias >> 7) & 255 == 255:
            raise ValueError(f"bias_on_mxu: the bias of {where} is infinite or NaN{advice}")
        t, codes = _pack_bias(bias)
        packs.append((t, codes))
        if bound is None:
            continue
        for name, bits in (("scale", scale), ("scale times 2^t", _shifted(scale, t))):
            ok = bits is not None and (bits & 0x7FFF == 0 or 2.0**-107 <= abs(_bf16_value(bits))
                                       and abs(_bf16_value(bits)) * bound < 2.0**127)
            if not ok:
                raise ValueError(f"bias_on_mxu: the {name} of {where} is outside the exact route's range (zero, or a "
                                 f"normal number with 2^-107 <= |x| and |x| * {bound:.4g} < 2^127, K = {k}){advice}")
    return packs


def _bf16_value(bits):
    return struct.unpack("<f", (bits << 16).to_bytes(4, "little"))[0]


def _shifted(bits, t):
    """The BF16 bits of `bits` * 2^t, or None when the result is not zero or normal (or `bits` is not finite)."""
    if bits & 0x7FFF == 0:
        return bits
    exponent = ((bits >> 7) & 255) + t
    if (bits >> 7) & 255 in (0, 255) or not 1 <= exponent <= 254:
        return None
    return bits & 0x807F | exponent << 7


def _bias_route_tile(slot, host, companion):
    """The 1024 values of a slot derived from the bias (and scale): see the module docstring."""
    lanes = _lanes(slot, host)
    role = slot["role"]
    if role == "scale_shifted_bf16":
        other, other_host = companion
        scales, biases = lanes, _lanes(other, other_host)
    else:
        scales, biases = [0x3F80] * 32, lanes  # no scale: s = 1
    packs = _route_columns(slot, scales, biases)
    tile = [0] * 1024
    if role == "bias_pieces_fp8":
        for n, (_, codes) in enumerate(packs):
            tile[n * 32:n * 32 + 4] = codes
        return tile
    if role == "bias_unshift_bf16":
        values = [(127 - t) << 7 for t, _ in packs]
    elif role == "bias_shift_bf16":
        values = [(127 + t) << 7 for t, _ in packs]
    else:
        values = [_shifted(scale, t) for scale, (t, _) in zip(scales, packs)]
    for row in range(32):
        for col in range(32):
            tile[row * 32 + col] = values[row if slot["vector_layout"] == "rows" else col]
    return tile


def build_tile(slot, host, companion=None):
    """The slot's logical 32x32 tile as 1024 raw values (row-major), before byte ordering. `companion` is for a
    scale_shifted_bf16 slot: its bias_pieces_fp8 slot and that slot's host buffer."""
    if slot["kind"] == "constant":
        return list(slot["pattern"])
    if slot["role"] in _BIAS_ROUTE_ROLES:
        return _bias_route_tile(slot, host, companion)
    size = _host_size(slot["host_dtype"])
    if len(host) % size:
        raise ValueError("host buffer length disagrees with its dtype")
    count = len(host) // size
    tile = [0] * 1024
    block, valid = slot["block"], slot["valid"]
    _fill(tile, *block, slot["other"] or 0)
    offset, row_stride, col_stride = slot["offset"], slot["row_stride"], slot["col_stride"]

    def read(index):
        if not 0 <= index < count:
            raise ValueError(f"the slot of argument {slot['arg']} reads element {index}, outside its host buffer")
        return _to_tile_bits(host, index, slot["host_dtype"], slot["tile_dtype"])

    layout = slot["vector_layout"]
    if layout == "none":
        for row in range(valid[0], valid[2]):
            for col in range(valid[1], valid[3]):
                tile[row * 32 + col] = read(offset + row * row_stride + col * col_stride)
    else:
        lanes = [slot["other"] or 0 if block[0] <= i < block[2] else 0 for i in range(32)]
        for i in range(valid[0], valid[2]):
            lanes[i] = read(offset + i * row_stride)
        for row in range(32):
            for col in range(32):
                tile[row * 32 + col] = lanes[row if layout == "rows" else col]
    if slot["transposed"]:
        tile = [tile[col * 32 + row] for row in range(32) for col in range(32)]
    return tile


def _bf16_position(row, col):
    return (col // 16) * 1024 + (row * 16 + col % 16) * 2


def pack_input_tile(slot, host, companion=None):
    """The bytes of one input slot: 1024 for an FP8 tile, 2048 for a BF16 tile."""
    tile = build_tile(slot, host, companion)
    if slot["tile_dtype"] == "f8E4M3FN":
        return bytes(tile)
    out = bytearray(2048)
    for row in range(32):
        for col in range(32):
            position = _bf16_position(row, col)
            out[position:position + 2] = tile[row * 32 + col].to_bytes(2, "little")
    return bytes(out)


def unpack_output_tile(slot, data, host):
    """Write the valid rectangle of one BF16 output slot's bytes into a mutable host buffer, widened to its dtype."""
    if slot["tile_dtype"] != "bf16" or slot["host_dtype"] not in ("bf16", "f32"):
        raise ValueError("outputs are BF16 tiles written to a bf16 or f32 host tensor")
    if len(data) < 2048:
        raise ValueError("output slot data must be 2048 bytes")
    size = _host_size(slot["host_dtype"])
    count = len(host) // size
    valid, layout = slot["valid"], slot["vector_layout"]

    def element(row, col):
        position = _bf16_position(row, col)
        bits = int.from_bytes(data[position:position + 2], "little")
        return bits if size == 2 else bits << 16

    def write(index, value):
        if not 0 <= index < count:
            raise ValueError(f"the slot of argument {slot['arg']} writes element {index}, outside its host buffer")
        host[index * size:(index + 1) * size] = value.to_bytes(size, "little")

    offset, row_stride, col_stride = slot["offset"], slot["row_stride"], slot["col_stride"]
    if layout == "none":
        for row in range(valid[0], valid[2]):
            for col in range(valid[1], valid[3]):
                write(offset + row * row_stride + col * col_stride, element(row, col))
    else:
        for i in range(valid[0], valid[2]):
            write(offset + i * row_stride, element(i, 0) if layout == "rows" else element(0, i))


def pack_inputs(manifest, host):
    """The DRAM window of all input slots; `host` maps a kernel argument index to its buffer."""
    _check_version(manifest)
    window = bytearray(len(manifest["inputs"]) * SLOT_BYTES)
    for slot in manifest["inputs"]:
        if slot["kind"] == "memory" and slot["arg"] not in host:
            raise ValueError(f"no host buffer for kernel argument {slot['arg']}")
        companion = None
        if slot["kind"] == "memory" and slot.get("companion") is not None:
            other = manifest["inputs"][slot["companion"]]
            if other["arg"] not in host:
                raise ValueError(f"no host buffer for kernel argument {other['arg']}")
            companion = (other, host[other["arg"]])
        data = pack_input_tile(slot, host.get(slot.get("arg")), companion)
        window[slot["index"] * SLOT_BYTES:slot["index"] * SLOT_BYTES + len(data)] = data
    return bytes(window)


def pack_panel(manifest, host):
    """The panel's bytes (dram_base.panel_bytes of them, 0 when the kernel has no panel): each panel slot's tile at its
    panel_offset, packed as a window slot's is."""
    _check_version(manifest)
    panel = bytearray(manifest.get("dram_base", {}).get("panel_bytes", 0))
    for slot in manifest.get("panel", []):
        if slot["arg"] not in host:
            raise ValueError(f"no host buffer for kernel argument {slot['arg']}")
        data = pack_input_tile(slot, host[slot["arg"]], None)
        panel[slot["panel_offset"]:slot["panel_offset"] + len(data)] = data
    return bytes(panel)


def unpack_outputs(manifest, window, host):
    """Write every output slot's valid rectangle from the output window into the host buffers (bytearrays)."""
    _check_version(manifest)
    for slot in manifest["outputs"]:
        if slot["arg"] not in host:
            raise ValueError(f"no host buffer for kernel argument {slot['arg']}")
        unpack_output_tile(slot, window[slot["index"] * SLOT_BYTES:(slot["index"] + 1) * SLOT_BYTES], host[slot["arg"]])


def _dot(coefficients, pid):
    return sum(c * p for c, p in zip(coefficients, pid))


def for_cell(manifest, pid):
    """The manifest as program `pid` (x, y, z) sees it: each memory slot's offset and valid evaluated there, valid
    clamped to block (an empty range becomes lo = hi)."""
    _check_version(manifest)
    cell = dict(manifest)
    for side in ("inputs", "panel", "outputs"):
        if side not in manifest:
            continue
        slots = []
        for slot in manifest[side]:
            if slot["kind"] == "memory":
                slot = dict(slot)
                slot["offset"] += _dot(slot["offset_pid"], pid)
                block = slot["block"]
                lo_row, lo_col, hi_row, hi_col = (v + _dot(c, pid) for v, c in zip(slot["valid"], slot["valid_pid"]))
                lo_row, hi_row = max(lo_row, block[0]), min(hi_row, block[2])
                lo_col, hi_col = max(lo_col, block[1]), min(hi_col, block[3])
                slot["valid"] = [lo_row, lo_col, max(lo_row, hi_row), max(lo_col, hi_col)]
            slots.append(slot)
        cell[side] = slots
    return cell


def elements(slot):
    """The host element indices a memory slot reads or writes (its valid rectangle, or its valid lanes)."""
    valid, offset = slot["valid"], slot["offset"]
    row_stride, col_stride = slot["row_stride"], slot["col_stride"]
    if slot["vector_layout"] != "none":
        return {offset + i * row_stride for i in range(valid[0], valid[2])}
    return {
        offset + row * row_stride + col * col_stride
        for row in range(valid[0], valid[2])
        for col in range(valid[1], valid[3])
    }
