# Runs the .mlir and .test files under test/ (.test: the spec check in spec/): each file's RUN lines, checked by FileCheck
# (https://llvm.org/docs/CommandGuide/lit.html). The tools come from this build: build/bin (triton-atlas-opt) and the
# LLVM in env.sh (FileCheck, not). make test runs it; T=<file or folder> picks tests.
# lit defines config before running this file.
# ruff: noqa: F821
import os
import sys

import lit.formats

config.name = "triton-atlas"
config.test_format = lit.formats.ShTest()
# Only these suffixes are tests, so the .yaml fixture in test/spec/ is never picked up.
config.suffixes = [".mlir", ".test"]
config.test_source_root = os.path.dirname(__file__)
_repo = os.path.dirname(config.test_source_root)
config.test_exec_root = os.path.join(_repo, "build", "test")
config.environment["PATH"] = os.pathsep.join([
    os.path.join(_repo, "build", "bin"),
    os.path.join(os.environ["LLVM_INSTALL_DIR"], "bin"),
    os.environ["PATH"],
])
# %PYTHON: the Python running lit (the venv's), for the Python tests in from-jit/.
config.substitutions.append(("%PYTHON", sys.executable))
# atlas-tools: the full atlas-mlir build (make setup.atlas.full) is there, for tests that run atlas-opt and atlas-emit.
_atlas_bin = os.environ.get("ATLAS_OOT_BIN_DIR", os.path.join(_repo, "build", "atlas", "bin"))
if all(os.path.exists(os.path.join(_atlas_bin, tool)) for tool in ("atlas-opt", "atlas-emit")):
    config.available_features.add("atlas-tools")
