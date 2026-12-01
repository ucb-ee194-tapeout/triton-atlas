"""Build an offline-checked penguin26 launch bundle from the numerical matmul_relu test."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
VMEM_BASE = 0x200C0000
VMEM_END = 0x20180000
SCRATCHPAD = 0x08000000
SCRATCHPAD_END = SCRATCHPAD + 60 * 1024
SLOT_BYTES = 2048


def run(*command, env=None):
    return subprocess.run(command, env=env, check=True, stdout=subprocess.PIPE).stdout


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare_window(numerical, out):
    comparison = read_json(numerical / "comparison.json")
    if (comparison["kernel"] != "matmul_relu" or comparison["exact_matches"] != 1024 or comparison["mismatches"]
            or comparison["guard_mismatches"]):
        raise ValueError("a bit-exact matmul_relu numerical run is required")
    manifest = read_json(numerical / "kernel.json")
    bases = manifest["dram_base"]
    output_offset = bases["output"] - bases["input"]
    if (manifest["name"], manifest["version"], manifest["grid"], len(manifest["inputs"]), len(manifest["outputs"]),
            output_offset) != ("matmul_relu", 2, [1, 1, 1], 2, 1, 2 * SLOT_BYTES):
        raise ValueError("expected the three contiguous slots of the one-tile kernel")
    request = read_json(numerical / "model-request.json")
    prefix = bases["input"] - request["base"]
    before = bytes.fromhex(request["initial_hex"])[prefix:]
    after = (numerical / "memory.bin").read_bytes()[prefix:]
    output_end = output_offset + SLOT_BYTES
    if (prefix < 0 or not output_end <= len(before) <= VMEM_END - VMEM_BASE or len(before) != len(after)
            or before[:output_offset] != after[:output_offset] or before[output_end:] != after[output_end:]
            or before[output_offset:output_end] == after[output_offset:output_end]):
        raise ValueError("invalid numerical memory window or guard bytes")
    (out / "window.bin").write_bytes(before)
    (out / "expected-window.bin").write_bytes(after)
    write_json(
        out / "vmem-slots.json",
        dict(name=manifest["name"], source_manifest_version=manifest["version"], input_base=VMEM_BASE,
             output_base=VMEM_BASE + output_offset, inputs=manifest["inputs"], outputs=manifest["outputs"]))
    return bases, output_offset, before, after


def compile_vmem(args, old_bases, output_offset):
    source = (args.numerical / "kernel.virtual.mlir").read_text()
    # Match only this kernel's printed handoff. Keep its virtual operations,
    # types, slot indices and locations. Drop Triton metadata at the boundary.
    module, function, body = source.split("\n", 2)
    if not re.fullmatch(
            r'module attributes \{ttatlas\.dram_base = ' + str(old_bases["input"]) +
            r' : i64, ttatlas\.fold_bias_into_dot = false, ttatlas\.layout = #ttatlas<layout row_major>, ' +
            r'ttatlas\.precision_policy = "fp8-bf16-v1"\} \{', module):
        raise ValueError("unexpected Triton module header")
    signature = '  func.func @matmul_relu() -> !atlas.virtual_state attributes {'
    old_attributes = (
        f'atlas.input_dram_base = {old_bases["input"]} : i64, atlas.output_dram_base = {old_bases["output"]} : i64, ')
    tail = function.removeprefix(signature + old_attributes)
    if not re.fullmatch(r'ttatlas\.kernel = "[^"]*"\} \{', tail):
        raise ValueError("unexpected matmul_relu function header")
    virtual = args.out / "kernel.vmem.virtual.mlir"
    virtual.write_text(f"module {{\n{signature}atlas.input_dram_base = {VMEM_BASE} : i64, "
                       f"atlas.output_dram_base = {VMEM_BASE + output_offset} : i64}} {{\n{body}")
    machine = args.out / "kernel.vmem.machine.mlir"
    run(args.atlas_bin / "atlas-opt", virtual, "--atlas-compile", "-o", machine)
    emitter = args.atlas_bin / "atlas-emit"
    program = args.out / "program.json"
    program.write_bytes(run(emitter, "--program-json", machine))
    words = [int(word, 16) for word in run(emitter, machine).splitlines()]
    binary = struct.pack(f"<{len(words)}I", *words)
    (args.out / "program.bin").write_bytes(binary)
    audit = run(sys.executable, args.atlas_source / "tools/check_program_decode.py", "--program", program, "--binary",
                args.out / "program.bin", "--decoded-out", args.out / "decoded.json")
    (args.out / "decode-audit.json").write_bytes(audit)
    return binary, words


def replay(args, window, name):
    request = args.out / f"{name}.request.json"
    write_json(request, dict(base=VMEM_BASE, initial_hex=window.hex()))
    env = dict(os.environ, PYTHONPATH=str(args.model_root), PYTHONDONTWRITEBYTECODE="1")
    output = args.out / f"{name}.bin"
    run(args.model_python, ROOT / "test/numerical/run_model.py", "--map-request-window", "--program",
        args.out / "program.json", "--request", request, "--out", output, "--stats", args.out / f"{name}.stats.json",
        env=env)
    return output.read_bytes()


def check_elf(elf, program):
    if elf[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError("expected a little-endian ELF64")
    kind, machine, _, entry, phoff = struct.unpack_from("<HHIQQ", elf, 16)
    phsize, phnum = struct.unpack_from("<HH", elf, 54)
    if (kind, machine, entry, phsize) != (2, 243, SCRATCHPAD, 56):
        raise ValueError("expected a RISC-V executable at the scratchpad entry point")
    segments = []
    for i in range(phnum):
        segment_kind, flags, offset, vaddr, paddr, filesz, memsz, _ = struct.unpack_from(
            "<IIQQQQQQ", elf, phoff + i * phsize)
        if segment_kind != 1:
            continue
        if (vaddr != paddr or not SCRATCHPAD <= paddr < paddr + memsz <= SCRATCHPAD_END or not filesz <= memsz
                or offset + filesz > len(elf)):
            raise ValueError("host ELF load segment exceeds the scratchpad")
        segments.append((flags, offset, paddr, filesz, memsz))
    if not any(flags & 1 and address <= entry < address + filesz for flags, _, address, filesz, _ in segments):
        raise ValueError("host ELF entry is outside executable file data")
    if not any(program in elf[offset:offset + filesz] for _, offset, _, filesz, _ in segments):
        raise ValueError("emitted words do not occur in a loadable ELF segment")
    return dict(entry=hex(entry), load_end=hex(max(address + memsz for _, _, address, _, memsz in segments)))


def build_host(args, binary, words, before, after, output_offset):
    # Reuse atlas-elf's header, CMake and log machinery without its model-region intake.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.kit / "lib"))
    from atlas_elf import Steps, build, expected_lines, header

    name = "matmul_relu"
    label = f"{name}/chip"
    end = output_offset + SLOT_BYTES
    expected = dict(preload=sha(before), window=sha(after), output=sha(after[output_offset:end]))
    gen = args.out / "gen"
    gen.mkdir()
    host_map = read_json(args.atlas_source / "runtime/selected-host-map.json")
    emitted = read_json(args.out / "program.json")
    if (host_map["rtl_revision"] != emitted["selected_rtl_revision"]
            or (host_map["imem_base"], host_map["csr_base"], host_map["start_csr_offset"]) != (0x20000, 0x40000, 24)
            or len(binary) > host_map["imem_capacity_bytes"]):
        raise ValueError("Atlas emitter and penguin26 host map disagree")
    (gen / "ee290_host_map.h").write_text(f'#define EE290_IMEM_BASE {host_map["imem_base"]}u\n'
                                          f'#define EE290_CSR_BASE {host_map["csr_base"]}u\n'
                                          f'#define EE290_IMEM_CAPACITY_BYTES {host_map["imem_capacity_bytes"]}u\n')
    header(gen / f"{name}.h", label, VMEM_BASE, len(before), words, [(output_offset, end)], expected, copy=False,
           full=True)
    entries = f'if(PLATFORM STREQUAL "CHIP")\n  atlaskit_harness({name} {name}.h spad)\nendif()\n'
    if args.with_sim:
        sim_label = f"{name}/vmem-sims"
        header(gen / "vmem_sims.h", sim_label, VMEM_BASE, len(before), words, [(output_offset, end)], expected,
               copy=True, full=False)
        entries += ('if(PLATFORM STREQUAL "SIMS")\n'
                    f'  atlaskit_harness({name} vmem_sims.h dram 0x90000000 "{args.out / "window.bin"}")\n'
                    'endif()\n')
    (gen / "entries.cmake").write_text(entries)
    work = SimpleNamespace(bmide=args.baremetal, atlas=args.atlas_source, merlin=args.merlin, env=os.environ.copy)
    build_dir = build(work, args.out, "CHIP", [name], Steps(args.out, work, nice=0))
    elf_path = args.out / "chip.elf"
    shutil.copyfile(build_dir / f"{name}.elf", elf_path)
    elf = elf_path.read_bytes()
    write_json(args.out / "elf-audit.json", check_elf(elf, binary))
    variant = dict(elf="chip.elf", elf_sha256=sha(elf), window="window.bin", window_load_address=hex(VMEM_BASE),
                   resume_address=hex(SCRATCHPAD), expected_lines=expected_lines(label, expected, full=True))
    variants = {"chip": variant}
    if args.with_sim:
        build_dir = build(work, args.out, "SIMS", [name], Steps(args.out, work, nice=0))
        sim_elf = args.out / "vmem-sims.elf"
        shutil.copyfile(build_dir / f"{name}.elf", sim_elf)
        variants["vmem-sims"] = dict(elf=sim_elf.name, elf_sha256=sha(sim_elf.read_bytes()), label=sim_label,
                                     expected_lines=expected_lines(sim_label, expected, full=False))
    write_json(
        args.out / "manifest.json",
        dict(
            schema="atlaskit.region_elfs.v1", backend="npu_model_sparse_external_memory", program_sha256=sha(binary),
            expected=expected, entries=[
                dict(name=name, status="READY", window_bytes=len(before), window_sha256=sha(before), variants=variants)
            ]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("numerical", "out", "atlas-source", "atlas-bin", "model-python", "model-root"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    for option in ("kit", "baremetal", "merlin"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--with-sim", action="store_true", help="also link a VMEM ELF for VCS simulation")
    args = parser.parse_args()
    host_paths = (args.kit, args.baremetal, args.merlin)
    if any(host_paths) and not all(host_paths):
        parser.error("the host build requires --kit, --baremetal and --merlin together")
    if args.with_sim and not all(host_paths):
        parser.error("--with-sim requires the host build inputs")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            # Preserve the interpreter symlink to keep the venv active.
            setattr(args, key, value.absolute())
    args.out.mkdir(parents=True)
    bases, output_offset, before, after = prepare_window(args.numerical, args.out)
    binary, words = compile_vmem(args, bases, output_offset)
    actual = replay(args, before, "replay")
    if actual != after:
        raise ValueError("VMEM replay differs from the verified DRAM output or guard bytes")
    negative = bytes(1024) + before[1024:]
    (args.out / "negative-window.bin").write_bytes(negative)
    negative_after = replay(args, negative, "negative-replay")
    output_end = output_offset + SLOT_BYTES
    if negative_after[output_offset:output_end] == after[output_offset:output_end]:
        raise ValueError("negative FP8 input unexpectedly matches the reference output")
    write_json(
        args.out / "functional-check.json",
        dict(status="PASS", output_words=1024,
             memory_mapping="VMEM bus addresses backed by npu_model sparse external memory", replay_sha256=sha(actual),
             negative_output_sha256=sha(negative_after[output_offset:output_end])))
    if all(host_paths):
        build_host(args, binary, words, before, after, output_offset)
        print(f"Built and statically checked {args.out / 'chip.elf'}")
    else:
        print(f"Verified VMEM program and window in {args.out}. ELF build was omitted.")


if __name__ == "__main__":
    main()
