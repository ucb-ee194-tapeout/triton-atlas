#!/usr/bin/env python3
"""Analyze a verified autotune report with atlascc perf (on PYTHONPATH)."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from atlascc.perf import compiled, metrics, platform, pmu, roofline

# atlascc's straight-line interpreter needs operands for scalar and DMA
# instructions. These representative streams' other modes only need IDs.
OPERANDS = {
    "LUI": (("rd", 7, 5), ("upper_immediate", 12, 20)),
    "ADDI": (("rd", 7, 5), ("rs1", 15, 5), ("immediate", 20, 12)),
    "DMA_CONFIG_ANY": (("channel", 12, 3), ("host_base_register", 15, 5)),
    "DMA_LOAD_ANY": (("channel", 12, 3), ("host_address_register", 15, 5),
                     ("local_address_register", 7, 5), ("size_register", 20, 5)),
    "DMA_STORE_ANY": (("channel", 12, 3), ("host_address_register", 7, 5),
                      ("local_address_register", 15, 5), ("size_register", 20, 5)),
    "CSRRW": (("rd", 7, 5),),
}
ID_ONLY = {
    "VLI_ALL", "VLOAD", "VSTORE", "DELAY", "DMA_WAIT_ANY", "ECALL",
    "VADD_BF16", "VMUL_BF16", "VMATPUSH_W_MXU1", "VMATMUL_MXU1", "VMATPOP_BF16_MXU1",
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def isa_view(inventory, used):
    instructions = []
    for variant in inventory["variants"]:
        name = variant["id"]
        if name not in used:
            continue
        require(name in OPERANDS or name in ID_ONLY, f"unsupported adapter ISA mode: {name}")
        pattern = variant["rtl_bitpat"]
        instructions.append({
            "id": name,
            "mask": int("".join("0" if bit == "?" else "1" for bit in pattern), 2),
            "match": int(pattern.replace("?", "0"), 2),
            "operands": [{"name": field, "offset": offset, "width": width}
                         for field, offset, width in OPERANDS.get(name, ())],
            "operand_domains": [{"fields": ["immediate"], "signed": True}] if name == "ADDI" else [],
            "register_operands": [{"field": "rd", "register_file": "scalar_register", "access": "write"}]
            if name == "CSRRW" else [],
        })
    return {"target": "Atlas selected RTL", "isa": {"xlen": 32, "instructions": instructions}}


def adapt_candidate(row, out, inventory, decode, plat, model_revision, model_macs):
    name = row["name"]
    require(name.isidentifier(), f"invalid candidate name: {name}")
    stats = row["simulator_statistics"]
    require(row["status"] == "ok" and row["structural_validation"] == "passed"
            and stats["runtime_errors"] == 0 and row["cycles"] == stats["cycles"] > 0,
            f"{name}: expected a completed, guard-validated simulator run")
    program = row["program"]
    require((program["schema"], program["word_endianness"], program["entry_word_index"]) ==
            ("atlas.physical_program.v1", "little", 0), f"{name}: unsupported program format")
    require(program["selected_rtl_revision"] == inventory["selected_sources"]["rtl_revision"],
            f"{name}: program and inventory target different RTL revisions")
    binary = b"".join(word["word_u32"].to_bytes(4, "little") for word in program["instructions"])
    decode.audit_program(inventory, program, binary)
    modes = [word["mode_id"] for word in decode.decode_binary(inventory, binary)["instructions"]]
    view = isa_view(inventory, set(modes))
    require([mode for mode, _ in compiled.decode(binary, view)] == modes,
            f"{name}: atlascc ISA view disagrees with the pinned decoder")

    folder = out / name
    folder.mkdir(exist_ok=True)
    image = folder / "program.bin"
    image.write_bytes(binary)
    isa = folder / "isa.json"
    write(isa, view)
    write(folder / "compile.json", {"device_image": {
        "sha256": sha256(binary), "word_count": program["word_count"],
        "isa_sha256": compiled.isa_digest(view), "instruction_counts": dict(Counter(modes)),
    }})
    counts = compiled.analyze_program(image, isa=isa, platform=plat)
    require(counts["check"] == "pass", f"{name}: atlascc binary checks: {counts['problems']}")
    require(counts["issue"]["instructions_retired"] == stats["total_instructions"],
            f"{name}: saved instruction total disagrees with the straight-line program")
    write(folder / "compiled.json", counts)

    # The saved stats contain cycles and unit activity. DMA bytes and executed
    # MACs come from atlascc's static accounting, so no DMA counters are supplied.
    run = folder / "run.json"
    write(run, {
        "schema": "atlas.perf.npu_model", "program": name, "hardware_config": "DefaultHardwareConfig",
        "model_revision": model_revision, "cycles": stats["cycles"],
        "window": "one simulator execution of the emitted kernel",
        "simulator_statistics": stats,
    })
    measurement = pmu.from_npu_model(run)
    census = dict(counts["census"])
    if model_macs is not None:
        census.update(W_model_atlas=model_macs, W_model_host=0,
                      model_macs_source="input workload MAC count")
    result = metrics.evaluate(plat, traffic=counts["traffic"], census=census,
                              measurement=measurement, scope="kernel")
    require(not result["consistency"]["failed"], f"{name}: {result['problems']}")
    write(folder / "metrics.json", result)
    points = compiled.points(counts | {"census": census}, name, plat)
    if points:
        ratio = result["metrics"]["mfu_atlas" if model_macs is not None else "hfu_atlas"]["value"]
        for point in points:
            # Convert atlascc's normalized throughput back to FLOP/cycle.
            point.update(achieved_flop_per_cycle=ratio * result["inputs"]["P_mxu2"]["value"] * 2,
                         kind="simulated", window="C_atlas",
                         note="Counted program DMA bytes and simulated kernel cycles")
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--atlas-mlir", type=Path, required=True)
    parser.add_argument("--npu-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-macs", metavar="WORKLOAD=COUNT", action="append", default=[])
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    provenance = read(args.provenance)
    report = read(args.report)
    require(sha256(args.report.read_bytes()) == provenance["matrix_report_sha256"], "matrix report digest mismatch")
    require(revision(args.atlas_mlir) == provenance["atlas_mlir_revision"], "atlas-mlir revision mismatch")
    model_revision = report["model_revision"]
    require(revision(args.npu_model) == provenance["npu_model_revision"] == model_revision, "npu_model revision mismatch")
    inventory = args.atlas_mlir / "docs/selected-variant-inventory.json"
    require(sha256(inventory.read_bytes()) == provenance["isa_inventory_sha256"], "ISA inventory digest mismatch")
    inventory = read(inventory)
    sources = platform.sources_manifest()["files"]
    curve = next(source for source in sources if source["id"] == "npu_model/ee290sim_vcs_probe.json")
    require(sha256((args.npu_model / curve["path_in_repo"]).read_bytes()) == curve["sha256"],
            "pinned model DRAM curve differs from the atlascc platform")
    platform.configure(use_recorded=True, roots={curve["repo"]: args.npu_model})
    plat = platform.load("npu-model")

    sys.path.insert(0, str(args.atlas_mlir.resolve()))
    from tools import check_program_decode

    work = {}
    for option in args.model_macs:
        workload, _, count = option.partition("=")
        require(count.isdecimal() and workload not in work, f"invalid workload MAC count: {option}")
        work[workload] = int(count)
    require(work.keys() <= {row["workload"] for row in report["workloads"]}, "unknown workload in --model-macs")
    args.out.mkdir(parents=True, exist_ok=True)
    points = []
    unplotted = []
    for group in report["workloads"]:
        for row in group["measurements"]:
            candidate_points = adapt_candidate(row, args.out, inventory, check_program_decode, plat,
                                                  model_revision, work.get(group["workload"]))
            points.extend(candidate_points)
            if not candidate_points:
                unplotted.append(row["name"])
    write(args.out / "inputs.json", {
        "model_revision": model_revision, "atlascc_platform_sources": plat["sources"],
        "platform_recorded_facts": plat["recorded"], "dram_curve_sha256": curve["sha256"],
        "isa_inventory_sha256": provenance["isa_inventory_sha256"], "model_macs_by_workload": work,
        "unplotted": unplotted, "matrix_report_sha256": provenance["matrix_report_sha256"],
    })
    if args.plot and points:
        # Coincident points share one label on the figure; point data keeps both.
        grouped = {}
        for point in points:
            coordinates = (point["intensity"], point["achieved_flop_per_cycle"])
            if coordinates in grouped:
                grouped[coordinates]["label"] += " / " + point["label"]
            else:
                grouped[coordinates] = dict(point)
        roofline.plot(plat, list(grouped.values()), args.out / "roofline.png",
                      title="Atlas representative kernel roofline",
                      subtitle="Simulated Atlas-active cycles and statically counted program DMA traffic",
                      note="Coincident points share a label. VPU-only kernels have zero MXU work.",
                      simple=True)
        write(args.out / "roofline.json", roofline.data(plat, points))


if __name__ == "__main__":
    main()
