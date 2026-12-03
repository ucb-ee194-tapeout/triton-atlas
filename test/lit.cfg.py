# Runs the .mlir and .test files under test/ (.test: a check with no MLIR input, such as test/Target/Numerics/): each
# file's RUN lines, checked by FileCheck (https://llvm.org/docs/CommandGuide/lit.html). The tools come from this build:
# build/bin (triton-atlas-opt, numerics-tblgen) and the LLVM in env.sh (FileCheck, not). make test runs it;
# T=<file or folder> picks tests.
# lit defines config before running this file.
# ruff: noqa: F821
import os
import sys

import lit.formats

config.name = "triton-atlas"
config.test_format = lit.formats.ShTest()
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
# penguin-perfmodel: PENGUIN_PERFMODEL names the target/release/npu-model-rs of a penguin-perfmodel clone, for the tests
# that read its rtl-math tables and golden data. lit passes no environment variables on, so it is passed here.
_perfmodel = os.environ.get("PENGUIN_PERFMODEL", "")
if os.path.isfile(_perfmodel):
    config.available_features.add("penguin-perfmodel")
    config.environment["PENGUIN_PERFMODEL"] = _perfmodel
