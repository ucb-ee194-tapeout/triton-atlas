"""Small user-kernel spec for ``make demo.compile``."""

import json

import triton
import triton.language as tl

from triton_atlas_backend.boundary import pack_inputs, unpack_outputs


@triton.jit
def add_16(X, Y):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    offsets = rows[:, None] * 16 + cols[None, :]
    values = tl.load(X + offsets).to(tl.float32)
    tl.store(Y + offsets, (values + values).to(tl.bfloat16))


KERNEL = add_16
SIGNATURE = {"X": "*bf16", "Y": "*bf16"}
CONSTEXPRS = {}
OPTIONS = {}


def INITIAL_IMAGE(program):
    manifest = json.loads(program["kernel_manifest"])
    input_base = manifest["dram_base"]["input"]
    output_base = manifest["dram_base"]["output"]
    model_base = input_base - 1024
    end = output_base + 2048 * len(manifest["outputs"]) + 1024
    image = bytearray(b"\xa5" * (end - model_base))
    host = {manifest["inputs"][0]["arg"]: b"\x80\x3f" * 256}
    packed = pack_inputs(manifest, host)
    offset = input_base - model_base
    image[offset:offset + len(packed)] = packed
    offset = output_base - model_base
    image[offset:offset + 2048 * len(manifest["outputs"])] = b"\xcd" * (2048 * len(manifest["outputs"]))
    return bytes(image)


def VALIDATE(program, memory):
    manifest = json.loads(program["kernel_manifest"])
    input_base = manifest["dram_base"]["input"]
    output_base = manifest["dram_base"]["output"]
    model_base = input_base - 1024
    output = manifest["outputs"][0]
    host = bytearray(16 * 16 * 2)
    offset = output_base - model_base + output["index"] * 2048
    unpack_outputs(manifest, memory[offset:offset + 2048], {output["arg"]: host})
    if host != b"\x00\x40" * 256:
        raise ValueError("add_16 output did not contain 2.0 in every BF16 element")
    input_start = input_base - model_base
    output_end = output_base - model_base + 2048 * len(manifest["outputs"])
    if any(byte != 0xA5 for byte in memory[:input_start]):
        raise ValueError("kernel modified the pre-kernel guard")
    if any(byte != 0xA5 for byte in memory[output_end:]):
        raise ValueError("kernel modified the post-kernel guard")
