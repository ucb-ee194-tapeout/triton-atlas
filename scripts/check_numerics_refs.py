#!/usr/bin/env python3
# Checks every ref of the numerics sources (include/triton-atlas/Target/Numerics/NumericsSources.td, read from the
# generated numerics.json) against the pinned commit of its repo: the file exists there and has at least as many lines
# as `lines` ("a-b" or "a") reaches. Reads local clones, one per repo named after the URL's last part, with `git show
# <commit>:<path>`; make spec.refs clones or fetches them first. Prints one `<id>: <problem>` line per problem and exits
# 1 if there is any.
#
#   NUMERICS_REFS_DIR=<dir holding one clone per repo> python scripts/check_numerics_refs.py [--spec numerics.json]
#   python scripts/check_numerics_refs.py --fetch    clone or fetch the pins first (the only network use)
import argparse
import json
import os
import subprocess
import sys


def clone_dir(refs_dir, pin):
    return os.path.join(refs_dir, pin["url"].rstrip("/").rsplit("/", 1)[-1])


def git(clone, *args, text=True):
    return subprocess.run(["git", "-C", clone, *args], capture_output=True, text=text)


def fetch(repos, refs_dir):
    """Clone each repo without blobs if missing, then fetch the pinned commit if the clone lacks it."""
    for pin in repos.values():
        clone = clone_dir(refs_dir, pin)
        if not os.path.isdir(clone):
            os.makedirs(refs_dir, exist_ok=True)
            subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", pin["url"], clone], check=True)
        if git(clone, "cat-file", "-e", pin["commit"] + "^{commit}").returncode != 0:
            subprocess.run(["git", "-C", clone, "fetch", "origin", pin["commit"]], check=True)


def last_line(lines):
    """The last line a range reaches: "a-b", "a", or several joined by commas."""
    return max(int(part.split("-")[-1]) for part in str(lines).split(","))


def check(spec, refs_dir):
    problems, cache = [], {}
    repos = spec.get("repos") or {}
    for e in spec.get("sources") or []:
        for r in e.get("refs") or []:
            repo, path = r.get("repo"), r.get("path")
            if repo not in repos:
                problems.append(f"{e.get('id')}: ref repo {repo!r} is not a key of repos")
                continue
            key = (repo, path)
            if key not in cache:
                out = git(clone_dir(refs_dir, repos[repo]), "show", f"{repos[repo]['commit']}:{path}", text=False)
                # A line is one newline; a last line without one still counts.
                cache[key] = None if out.returncode else out.stdout.count(b"\n") + (not out.stdout.endswith(b"\n"))
            if cache[key] is None:
                problems.append(f"{e.get('id')}: {repo}:{path} not found at the pinned commit")
            elif r.get("lines") and last_line(r["lines"]) > cache[key]:
                problems.append(f"{e.get('id')}: {repo}:{path} has {cache[key]} lines, ref says {r['lines']}")
    return problems


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec", default=os.path.join(root, "build", "plugin", "include", "triton-atlas", "Target", "Numerics",
                                       "numerics.json"))
    parser.add_argument("--fetch", action="store_true", help="clone or fetch the pinned commits first")
    args = parser.parse_args()
    refs_dir = os.environ.get("NUMERICS_REFS_DIR") or os.path.join(root, "build", "spec-refs")
    with open(args.spec) as f:
        spec = json.load(f)
    if args.fetch:
        fetch(spec.get("repos") or {}, refs_dir)
    problems = check(spec, refs_dir)
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
