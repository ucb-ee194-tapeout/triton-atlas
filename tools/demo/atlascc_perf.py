#!/usr/bin/env python3
"""Analyze a verified autotune report with atlascc perf (on PYTHONPATH)."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from atlascc.perf import compiled, metrics, platform, pmu, roofline

# atlascc's straight-line interpreter needs operands for scalar and DMA
# instructions. Atlascc accounts for the supported vector modes by ID.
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
    "VMATPUSH_W_MXU1", "VMATMUL_MXU1", "VMATPOP_BF16_MXU1",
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
        require(name in OPERANDS or name in ID_ONLY or name in compiled.VPU_OPS or name in compiled.XLU_OPS,
                f"unsupported adapter ISA mode: {name}")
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
        for point in points:
            point.update(achieved_flop_per_cycle=atlas_flop_rate(
                             result, "mfu_atlas" if model_macs is not None else "hfu_atlas"),
                         kind="simulated", window="C_atlas",
                         note="Counted program DMA bytes and simulated kernel cycles")
    return result, points


def candidate_summary(group, row, model_macs, result=None, analysis_error=None):
    baseline = group["measurements"][0]
    selected = group.get("selected")
    accepted_cycles = [item["cycles"] for item in group["measurements"] if item["status"] == "ok"]
    baseline_cycles = baseline["cycles"] if baseline["status"] == "ok" else None
    usable_cycles = row["cycles"] if row["status"] == "ok" else None
    census = result["census"] if result else {}
    inputs = result["inputs"] if result else {}
    values = result["metrics"] if result else {}
    bound = (result or {}).get("attainable", {}).get("program@dram_model", {})
    roof = bound.get("roofline_efficiency", {})
    reason = (result or {}).get("attainable_unavailable", {}).get("program@dram_model")
    if not roof and not reason:
        reason = analysis_error or row["error"] or "needs the logical workload MAC count"
    failure_stage = None
    if row["status"] != "ok":
        if row["structural_validation"] == "failed":
            failure_stage = "structural_validation"
        else:
            failure_stage = "execution_or_input_setup" if row["program"] else "compilation_or_emission"
    metric = lambda name: values.get(name, {}).get("value")
    input_value = lambda name: inputs.get(name, {}).get("value")
    return {
        "workload": group["workload"], "candidate": row["name"],
        "status": row["status"], "failure_stage": failure_stage, "error": row["error"],
        "structural_validation": row["structural_validation"], "simulator_cycles": row["cycles"],
        "baseline_candidate": baseline["name"], "baseline_cycles": baseline_cycles,
        "selected_candidate": selected["name"] if selected else None,
        "selected_cycles": selected["cycles"] if selected else None,
        "is_selected": bool(selected and row["name"] == selected["name"]),
        "speedup_vs_baseline": baseline_cycles / usable_cycles if baseline_cycles and usable_cycles else None,
        "selected_speedup_vs_baseline": baseline_cycles / selected["cycles"] if baseline_cycles and selected else None,
        "selected_speedup_vs_slowest": (
            max(accepted_cycles) / selected["cycles"] if selected and len(accepted_cycles) > 1 else None
        ),
        "model_macs": model_macs, "executed_macs": census.get("W_executed"),
        "executed_macs_mxu0": census.get("W_executed.mxu0"), "executed_macs_mxu1": census.get("W_executed.mxu1"),
        "vpu_one_slot_ops": census.get("V_executed.1"), "vpu_binary_ops": census.get("V_executed.2"),
        "vpu_reduction_ops": census.get("V_executed.r"),
        "dma_counted_read_bytes": input_value("Q_program_read"),
        "dma_counted_write_bytes": input_value("Q_program_write"),
        "dma_dynamic_bytes": metric("dma.bytes"),
        "dma_dynamic_unavailable_reason": values.get("dma.bytes", {}).get("reason") or analysis_error or row["error"],
        "mfu_atlas": metric("mfu_atlas"), "hfu_atlas": metric("hfu_atlas"),
        "model_mxu_flops_per_cycle": atlas_flop_rate(result, "mfu_atlas") if result else None,
        "executed_mxu_flops_per_cycle": atlas_flop_rate(result, "hfu_atlas") if result else None,
        "executed_flops_per_counted_byte": metric("OI_program_executed"),
        "roofline_efficiency": roof.get("value"), "roofline_bound_resource": bound.get("bound"),
        "roofline_bound_cycles": bound["cycles"][bound["bound"]] if bound else None,
        "roofline_evidence": roof.get("kind"), "roofline_unavailable_reason": reason if not roof else None,
        "atlascc_error": analysis_error,
    }


def atlas_flop_rate(result, name):
    """Convert atlascc's normalized throughput back to FLOP/cycle."""
    ratio = result["metrics"][name]["value"]
    return ratio * result["inputs"]["P_mxu2"]["value"] * 2 if ratio is not None else None


def write_summary(out, rows):
    write(out / "summary.json", {
        "roofline_basis": "atlascc program@dram_model over the simulated kernel window",
        "dma_counted_basis": "atlascc static program accounting",
        "dma_dynamic_basis": "simulator DMA byte counters, absent in these run records",
        "candidates": rows,
    })
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_autotuning(out, rows):
    import matplotlib.pyplot as plt

    workloads = {}
    for row in rows:
        workloads.setdefault(row["workload"], []).append(row)
    with plt.rc_context(roofline.STYLE):
        fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
        fig.suptitle("Atlas autotuning matrix", x=0.02, ha="left", fontsize=19, fontweight="bold")
        ax.set_title("Simulator cycles by workload   ·   lower is better", loc="left", fontsize=11)
        for y, candidates in enumerate(workloads.values()):
            accepted = [row for row in candidates if row["status"] == "ok"]
            cycles = [row["simulator_cycles"] for row in accepted]
            if cycles:
                ax.hlines(y, min(cycles), max(cycles), color="#8493a5", linewidth=2, zorder=2)
            for row in sorted(accepted, key=lambda row: row["is_selected"]):
                ax.scatter(row["simulator_cycles"], y, s=68 if row["is_selected"] else 100,
                           marker="D" if row["is_selected"] else "o",
                           color="#1f66ad" if row["is_selected"] else "#8493a5", zorder=3)
            failures = len(candidates) - len(accepted)
            label = f"{failures} rejected" if failures else ""
            if len(accepted) > 1:
                speedup = accepted[0]["selected_speedup_vs_slowest"]
                label = "Tie" if speedup == 1 else f"{speedup:.3f}× vs slowest"
                if failures:
                    label += f"   ·   {failures} rejected"
            ax.text(1.02, y, label, transform=ax.get_yaxis_transform(), va="center", fontsize=9)
        ax.set_yticks(range(len(workloads)), workloads.keys())
        ax.invert_yaxis()
        ax.set_xlabel("Simulated Atlas-active cycles")
        ax.grid(axis="x", color="#e8e7e3")
        ax.spines[["top", "right"]].set_visible(False)
        ax.scatter([], [], marker="D", color="#1f66ad", label="Selected")
        ax.scatter([], [], marker="o", color="#8493a5", label="Other accepted candidate")
        ax.legend(loc="lower right", frameon=False)
        for extension in ("png", "pdf"):
            fig.savefig(out / f"autotuning.{extension}", dpi=220)
        plt.close(fig)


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
    rows = []
    for group in report["workloads"]:
        model_macs = work.get(group["workload"])
        for row in group["measurements"]:
            result, candidate_points, analysis_error = None, [], None
            if row["status"] == "ok":
                try:
                    result, candidate_points = adapt_candidate(
                        row, args.out, inventory, check_program_decode, plat, model_revision, model_macs)
                except ValueError as error:
                    analysis_error = str(error)
                    print(f"{row['name']}: {error}", file=sys.stderr)
            summary = candidate_summary(group, row, model_macs, result, analysis_error)
            model_intensity = None
            if model_macs is not None and candidate_points:
                model_intensity = candidate_points[0]["intensity"]
            elif model_macs == 0 and result and result["inputs"]["Q_program"]["value"]:
                model_intensity = 0.0
            summary["model_flops_per_counted_byte"] = model_intensity
            rows.append(summary)
            for point in candidate_points:
                point.update(workload=group["workload"], selected=summary["is_selected"])
            points.extend(candidate_points)
            if not candidate_points:
                unplotted.append(row["name"])
    write_summary(args.out, rows)
    write(args.out / "inputs.json", {
        "model_revision": model_revision, "atlascc_platform_sources": plat["sources"],
        "platform_recorded_facts": plat["recorded"], "dram_curve_sha256": curve["sha256"],
        "isa_inventory_sha256": provenance["isa_inventory_sha256"], "model_macs_by_workload": work,
        "unplotted": unplotted, "matrix_report_sha256": provenance["matrix_report_sha256"],
    })
    if args.plot:
        plot_autotuning(args.out, rows)
    if args.plot and points:
        # Plot winners for readability; the data retains all eligible variants.
        grouped = {}
        for point in points:
            if not point["selected"]:
                continue
            coordinates = (point["intensity"], point["achieved_flop_per_cycle"])
            if coordinates in grouped:
                grouped[coordinates]["label"] += " / " + point["workload"]
            else:
                grouped[coordinates] = dict(point, label=point["workload"])
        if grouped:
            for extension in ("png", "pdf"):
                roofline.plot(
                    plat, list(grouped.values()), args.out / f"roofline.{extension}",
                    title="Atlas autotuning roofline",
                    subtitle="Selected MXU candidates · simulated cycles and statically counted DMA traffic",
                    note="Points are guard-valid winners with MXU work. Coincident workloads share a label.",
                    simple=True)
        write(args.out / "roofline.json", roofline.data(plat, points))
    return int(any(row["atlascc_error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
