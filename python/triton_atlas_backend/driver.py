# Driver half of the Atlas backend for Triton.
#
# Triton uses exactly one active driver (triton v3.9.0 python/triton/runtime/driver.py), so this one is active
# only when TRITON_ATLAS_TARGET is set; the NVIDIA and AMD drivers stay usable otherwise.
# TRITON_ATLAS_TARGET picks what the backend delivers:
#   virtual  compile only, the deliverable is Atlas virtual IR (CompiledKernel.asm["atlas_virtual"])
#   npu      compile to an Atlas program (CompiledKernel.asm["atlas_program"]) and run kernel[grid](...) on
#            penguin-perfmodel (npu.py); torch tensors on the CPU stand in for device memory
# The hooks are DriverBase's (triton v3.9.0 python/triton/backends/driver.py:114-157).
import json
import os
import warnings

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

TARGETS = ("virtual", "npu")


def _target():
    target = os.environ.get("TRITON_ATLAS_TARGET", "")
    if target and target not in TARGETS:
        raise ValueError(f"TRITON_ATLAS_TARGET={target!r}; expected one of {TARGETS}")
    return target


class AtlasUtils:

    @staticmethod
    def get_device_properties(device):
        return {"max_shared_mem": 0}

    @staticmethod
    def load_binary(name, kernel, shared, device):
        # (module, function, n_regs, n_spills, n_max_threads), as CompiledKernel expects. For a kernel compiled for
        # npu, `kernel` is the atlas_program stage's JSON and the function is that program, parsed; a virtual kernel's
        # IR has nothing to run. Module None means nothing to unload. num_warps means nothing on Atlas, so no limit
        # on threads: Triton's default num_warps=4 (an autotuner's triton.Config) compiles too.
        text = kernel.decode() if isinstance(kernel, bytes) else kernel
        program = json.loads(text) if text.lstrip().startswith("{") else name
        return (None, program, 0, 0, 1 << 30)


class AtlasDriver(DriverBase):

    def __init__(self):
        super().__init__()
        self.utils = AtlasUtils()

    @staticmethod
    def is_active():
        if _target():
            return True
        # Triton's error for no active driver doesn't name us, so say here what turns this one on. It imports us while
        # it fills `backends`, so that import has to wait until now.
        from triton.backends import backends
        if not any(backend.driver.is_active() for name, backend in backends.items() if name != "atlas"):
            warnings.warn(f"no Triton backend is active; to use Atlas, set TRITON_ATLAS_TARGET to one of {TARGETS}",
                          stacklevel=2)
        return False

    def map_python_to_cpp_type(self, ty: str) -> str:
        raise NotImplementedError("the Atlas backend has no C launcher")

    def get_current_target(self):
        return GPUTarget("atlas", _target(), 1)

    def get_active_torch_device(self):
        import torch
        return torch.device("cpu")

    def get_benchmarker(self):
        if _target() != "npu":
            raise NotImplementedError("benchmarking needs TRITON_ATLAS_TARGET=npu (virtual mode compiles only)")
        return do_bench

    def get_current_device(self):
        return 0

    def set_current_device(self, device):
        pass

    def get_current_stream(self, device=None):
        return 0

    def get_device_interface(self):
        import torch
        return torch.cpu

    @staticmethod
    def launcher_cls(src, metadata):
        # The kernel's own target, not TRITON_ATLAS_TARGET now: Triton keeps a kernel compiled under virtual.
        if metadata.target.arch != "npu":

            def refuse(gridX, gridY, gridZ, stream, function, *args):
                raise NotImplementedError(f"Atlas kernel {metadata.name}: compiled for {metadata.target.arch}, which "
                                          "compiles only; set TRITON_ATLAS_TARGET=npu before its first call to launch")

            return refuse

        from . import npu

        manifest = json.loads(metadata.ttatlas_kernel)
        # The kernel's runtime arguments are the signature's non-constexpr entries; the manifest's `arg` indexes them.
        runtime = [i for i, kind in enumerate(src.signature.values()) if kind != "constexpr"]

        def launch(gridX, gridY, gridZ, stream, function, packed_metadata, launch_metadata, enter_hook, exit_hook,
                   *args):
            if enter_hook is not None:
                enter_hook(launch_metadata)
            cycles = npu.launch(metadata.name, manifest, function, (gridX, gridY, gridZ), [args[i] for i in runtime])
            _cycles[0] += cycles
            if exit_hook is not None:
                exit_hook(launch_metadata)

        return launch


class AtlasValueMismatch(RuntimeError):
    """A kernel author's autotune post_hook raises this when a config's output fails their check."""


# The cycles of every launch so far, summed, for do_bench.
_cycles = [0]


def do_bench(fn, warmup=None, rep=None, grad_to_none=None, quantiles=None, return_mode="mean"):
    """triton.testing.do_bench's shape, but measured in penguin-perfmodel cycles, not milliseconds: runs `fn` once
    (the model is deterministic, so warmup and repetitions change nothing) and returns the cycles of every kernel it
    launched, summed (grid cells and kernels run one after another on the one Atlas). With `quantiles`, a list of
    that number per quantile, as Triton's autotuner expects.

    Triton's autotuner (triton v3.9.0 python/triton/runtime/autotuner.py:184) passes `quantiles` and stops on any
    error but its own few, so with `quantiles` a config the compiler refuses, the model stops on, or whose post_hook
    raises AtlasValueMismatch costs `inf` (ranked last, with a warning) instead of aborting the whole tuning. A plain
    call still raises. The idea is the earlier
    autotune branch's per-candidate try/except (ucb-ee194-tapeout/triton-atlas feature/atlas-autotune-cycle-only
    dffed62, python/triton_atlas_backend/autotune.py)."""
    from .compiler import AtlasUnsupportedError
    from .npu import AtlasModelStop
    start = _cycles[0]
    if quantiles is not None:
        try:
            fn()
        except (AtlasUnsupportedError, AtlasModelStop, AtlasValueMismatch) as error:
            warnings.warn(f"autotune: config ranked last, {type(error).__name__}: {error}", stacklevel=2)
            return [float("inf")] * len(quantiles)
    else:
        fn()
    cycles = _cycles[0] - start
    if quantiles is not None:
        return [cycles] * len(quantiles)
    return [cycles] if return_mode == "all" else cycles
