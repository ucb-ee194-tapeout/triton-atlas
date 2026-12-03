#!/usr/bin/env python3
# Turns spec/numerics.yaml into one Markdown table: a row per entry, with each ref as a GitHub link to the pinned
# commit (<url>/blob/<commit>/<path>#L<a>-L<b>), built from the `repos:` pins. The table is generated, never edited
# and never committed; make numerics-table writes it to build/numerics.md.
#
#   python scripts/numerics_table.py [--spec spec/numerics.yaml] [-o table.md]    (stdout without -o)
import argparse
import os
import sys

import yaml

COLUMNS = ["id", "profiles", "option", "source", "status", "meaning", "domain", "refs"]


def cell(value):
    """One table cell: folded YAML text on one line, with the characters that break a Markdown table escaped."""
    if value is None:
        return ""
    return " ".join(str(value).split()).replace("|", "\\|")


def ref_link(ref, repos):
    """[repo:path:lines](url) for one ref; plain text when the repo is not pinned (check_numerics_spec.py reports it)."""
    pin = repos.get(ref.get("repo"), {})
    label = f"{ref.get('repo')}:{os.path.basename(str(ref.get('path')))}"
    anchor = ""
    if ref.get("lines"):
        first, _, last = str(ref["lines"]).partition("-")
        anchor = f"#L{first}-L{last or first}"
        label += f":{ref['lines']}"
    if not pin.get("url") or not pin.get("commit"):
        return label
    return f"[{label}]({pin['url']}/blob/{pin['commit']}/{ref.get('path')}{anchor})"


def table(spec):
    repos = spec.get("repos") or {}
    rows = ["| " + " | ".join(COLUMNS) + " |", "|" + " --- |" * len(COLUMNS)]
    for entry in spec.get("entries") or []:
        refs = "<br>".join(ref_link(r, repos) for r in entry.get("refs") or [])
        profiles = ", ".join(entry.get("profiles") or [])
        values = [entry.get("id"), profiles, entry.get("option"), entry.get("source"), entry.get("status"),
                  entry.get("meaning"), entry.get("domain")]
        rows.append("| " + " | ".join([cell(v) for v in values] + [refs]) + " |")
    return "\n".join(rows) + "\n"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default=os.path.join(here, "..", "spec", "numerics.yaml"))
    parser.add_argument("-o", "--output", help="write the table here instead of stdout")
    args = parser.parse_args()
    with open(args.spec) as f:
        text = table(yaml.safe_load(f))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
