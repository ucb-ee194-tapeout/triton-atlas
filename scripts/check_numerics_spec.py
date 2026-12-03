#!/usr/bin/env python3
# Offline check of spec/numerics.yaml against the schema in its header comment, and of the `// numerics: <id>`
# comments under lib/ and include/: every cited id must exist, and every `implemented` entry must be cited at least
# once. Prints one line per problem as `<id>: <problem>` and exits 1 if there is any.
#
#   python scripts/check_numerics_spec.py [--spec spec/numerics.yaml] [--root <repo root>]
import argparse
import os
import re
import sys

import yaml

# Compile option values (AtlasOptions in python/triton_atlas_backend/compiler.py) that each need a spec entry carrying
# `option: <name>=<value>`, defaults included. The profiles (`numerics_profile`) are covered by the `profiles` field.
OPTIONS = {
    "matmul_unit": ["mxu1", "mxu0"],
    "exp_clamp": ["false", "true"],
    "f32_arithmetic": ["bf16", "refuse"],
    "dot_bf16_operands": ["refuse", "quantize_fp8"],
    "fold_bias_into_dot": ["false", "true"],
}
SOURCES = {"export", "export-default", "torch", "choice", "derived", "hardware"}
STATUSES = {"implemented", "planned", "open", "refused", "cited"}
PROFILES = {"isa", "torch"}
ROUTES = {"deploy", "device-code"}
CITATION = re.compile(r"//\s*numerics:\s*([A-Za-z0-9_.\-]+)")


def check_entry(e, repos, ids):
    """Yield the problems of one entry."""
    source, status, profiles = e.get("source"), e.get("status"), e.get("profiles")
    if source not in SOURCES:
        yield f"source {source!r} is not one of {sorted(SOURCES)}"
    if status not in STATUSES:
        yield f"status {status!r} is not one of {sorted(STATUSES)}"
    refs = e.get("refs") or []
    if not refs:
        yield "no refs"
    for r in refs:
        if r.get("repo") not in repos:
            yield f"ref repo {r.get('repo')!r} is not a key of repos"
        for k in ("path", "claim"):
            if not r.get(k):
                yield f"ref to {r.get('repo')!r} lacks {k}"
    required = {"planned": ("meaning", "lowering", "domain"), "implemented": ("meaning", "lowering", "domain"),
                "refused": ("meaning", "domain"), "open": ("meaning", "question"), "cited": ("meaning",)}
    for k in required.get(status, ()):
        if not e.get(k):
            yield f"status {status} needs {k}"
    placement = e.get("placement")
    if placement is not None and (not isinstance(placement, dict) or {"by", "where", "ref"} - set(placement)):
        yield "placement must be {by, where, ref}"
    if (source == "choice") != ("chosen_by" in e):
        yield "chosen_by must be present exactly when source is choice"
    elif source == "choice":
        c = e["chosen_by"] if isinstance(e["chosen_by"], dict) else {}
        for k in ("project", "branch") + (("route",) if c.get("project") == "atlas-mlir" else ()):
            if k not in c:
                yield f"chosen_by lacks {k}"
        if "route" in c and c.get("project") != "atlas-mlir":
            yield "chosen_by route is given for project atlas-mlir only"
        if c.get("route") and c["route"] not in ROUTES:
            yield f"chosen_by route {c['route']!r} is not one of {sorted(ROUTES)}"
    if (status == "open") != ("question" in e):
        yield "question must be present exactly when status is open"
    if "candidate_lowering" in e and status != "open":
        yield "candidate_lowering is only for status open"
    if status == "cited" and source not in ("hardware", "derived"):
        yield "status cited needs source hardware or derived"
    if status == "cited":
        if "profiles" in e:
            yield "profiles must be absent on status cited"
    elif not isinstance(profiles, list) or not profiles or not set(profiles) <= PROFILES:
        yield f"profiles must be a non-empty subset of {sorted(PROFILES)}"
        profiles = []
    chooser = e.get("chosen_by") if isinstance(e.get("chosen_by"), dict) else {}
    by_atlas_mlir = source == "choice" and chooser.get("project") == "atlas-mlir"
    if (source in ("export", "export-default") or by_atlas_mlir) and profiles and profiles != ["torch"]:
        yield "export and export-default entries, and choices made by atlas-mlir, bind [torch] only"
    if e.get("option"):
        name, _, value = str(e["option"]).partition("=")
        if source in ("export", "export-default"):
            yield "an option rule never applies to an export or export-default entry"
        if value not in OPTIONS.get(name, []):
            yield f"option {e['option']!r} is not <name>=<value> of a known option value"
    if "differs_from_torch" in e and "isa" not in (profiles or []):
        yield "differs_from_torch is only for entries whose profiles include isa"
    for s in e.get("see") or []:
        if s not in ids:
            yield f"see {s!r} is not an id"


def cited_ids(root):
    """{id: [file:line, ...]} for the `// numerics: <id>` comments under lib/ and include/."""
    found = {}
    for sub in ("lib", "include"):
        for dirpath, _, files in os.walk(os.path.join(root, sub)):
            for name in files:
                path = os.path.join(dirpath, name)
                with open(path, errors="replace") as f:
                    for n, line in enumerate(f, 1):
                        for m in CITATION.finditer(line):
                            found.setdefault(m.group(1), []).append(f"{os.path.relpath(path, root)}:{n}")
    return found


def check(spec, root):
    problems = []
    if not spec.get("spec_version"):
        problems.append("spec: no spec_version")
    repos = spec.get("repos") or {}
    entries = spec.get("entries") or []
    ids = set()
    for e in entries:
        if not e.get("id"):
            problems.append("?: entry without id")
        elif e["id"] in ids:
            problems.append(f"{e['id']}: duplicate id")
        ids.add(e.get("id"))
    for e in entries:
        problems += [f"{e.get('id')}: {p}" for p in check_entry(e, repos, ids)]
    options = {str(e["option"]) for e in entries if e.get("option")}
    for name, values in OPTIONS.items():
        for v in values:
            if f"{name}={v}" not in options:
                problems.append(f"option {name}: no entry carries option: {name}={v}")
    bound = {p for e in entries for p in (e.get("profiles") or [])}
    for p in sorted(PROFILES - bound):
        problems.append(f"profile {p}: no entry binds it")
    cites = cited_ids(root)
    for i, where in cites.items():
        if i not in ids:
            problems.append(f"{i}: cited at {where[0]} but not in the spec")
    for e in entries:
        if e.get("status") == "implemented" and e.get("id") not in cites:
            problems.append(f"{e.get('id')}: implemented but no `// numerics: {e.get('id')}` in lib/ or include/")
    return problems


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.path.join(here, ".."), help="repo root holding lib/ and include/")
    parser.add_argument("--spec", help="default: <root>/spec/numerics.yaml")
    args = parser.parse_args()
    with open(args.spec or os.path.join(args.root, "spec", "numerics.yaml")) as f:
        problems = check(yaml.safe_load(f), args.root)
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
