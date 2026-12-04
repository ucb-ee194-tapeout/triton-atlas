"""Compile small models with torch.compile(backend="atlas") and write their kernels' TTIR.

The demo and the generator of the Inductor test inputs in one program. Needs PyTorch (make setup.perfmodel installs it).

  python examples/inductor_models.py --dump <dir>    write <dir>/<model>/<kernel>.ttir.mlir
  python examples/inductor_models.py --check <dir>   regenerate into a temporary folder and compare with <dir>

Each model runs eagerly on the host after its TTIR is written, so the printed sums show the program ran and nothing
more. test/from-jit/test_from_jit.py runs them on penguin-perfmodel.
"""
import argparse
import difflib
import os
import sys
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("TRITON_ATLAS_TARGET", "virtual")  # Atlas's Triton driver is active only with this set

import torch  # noqa: E402
import triton  # noqa: E402
from torch import nn  # noqa: E402

# Inductor warns that no Triton backend runs kernels on the host. True: the dump mode only writes TTIR.
warnings.filterwarnings("ignore", message="Could not find an active CPU backend")

N = 32  # one 32x32 Atlas tile, so no masks: the closest Inductor gets to what Atlas accepts


class MLP1(nn.Module):
    """relu(x @ w.T + b): one kernel, a bf16 tl.dot with the bias and ReLU fused."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(N, N)

    def forward(self, x):
        return torch.relu(self.fc(x))


class MLP2(nn.Module):
    """Two layers, the second without ReLU: two kernels."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N, N)
        self.fc2 = nn.Linear(N, N)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class MLP3(nn.Module):
    """Three layers, ReLU between them: one kernel per layer."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N, N)
        self.fc2 = nn.Linear(N, N)
        self.fc3 = nn.Linear(N, N)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


class Softmax(nn.Module):
    """softmax over rows: one persistent reduction kernel."""

    def forward(self, x):
        return torch.softmax(x, dim=-1)


class LayerNorm(nn.Module):
    """layer norm over rows, with scale and shift."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(N)

    def forward(self, x):
        return self.norm(x)


class AttentionMLP(nn.Module):
    """one head of attention (q, k, v projections, scores, softmax, weighted sum) and an MLP after it."""

    def __init__(self):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(N, N), nn.Linear(N, N), nn.Linear(N, N)
        self.fc1, self.fc2 = nn.Linear(N, N), nn.Linear(N, N)

    def forward(self, x):
        scores = torch.softmax(self.q(x) @ self.k(x).T / N**0.5, dim=-1)
        h = scores @ self.v(x)
        return self.fc2(torch.relu(self.fc1(h)))


class SmolVLALayer(nn.Module):
    """RMSNorm into a projection, as in a SmolVLA transformer layer, then the projection back."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(N))
        self.up, self.down = nn.Linear(N, N, bias=False), nn.Linear(N, N, bias=False)

    def forward(self, x):
        normed = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.weight
        return x + self.down(self.up(normed))


MODELS = {
    "mlp1": MLP1,
    "mlp2": MLP2,
    "mlp3": MLP3,
    "softmax": Softmax,
    "layernorm": LayerNorm,
    "attention_mlp": AttentionMLP,
    "smolvla_layer": SmolVLALayer,
}


def build(name):
    """The model `name` with fixed weights, in BF16, and its input."""
    torch.manual_seed(0)
    return MODELS[name]().to(torch.bfloat16), torch.randn(N, N, dtype=torch.bfloat16)


def compile_to(name, out_dir, **options):
    """Compile model `name` with the backend in dump mode, writing its kernels to out_dir; returns its output."""
    model, x = build(name)
    saved = os.environ.get("TRITON_ATLAS_DUMP")
    os.environ["TRITON_ATLAS_DUMP"] = str(out_dir)
    try:
        torch._dynamo.reset()  # compile each model afresh, so each dumps its own kernels
        with torch.no_grad():
            return torch.compile(model, backend="atlas", dynamic=False, options=options)(x)
    finally:
        if saved is None:
            os.environ.pop("TRITON_ATLAS_DUMP")
        else:
            os.environ["TRITON_ATLAS_DUMP"] = saved


def dump(out_dir):
    """Write every model's fixtures to <out_dir>/<model>/; return how many files were written."""
    torch_version = torch.__version__.split("+")[0]  # 2.15.0+cpu -> 2.15.0
    for name, cls in MODELS.items():
        model_dir = Path(out_dir) / name
        for old in model_dir.glob("*.ttir.mlir"):  # start clean, so a kernel Inductor drops doesn't linger
            old.unlink()
        with tempfile.TemporaryDirectory() as raw:
            y = compile_to(name, raw)
            model_dir.mkdir(parents=True, exist_ok=True)
            for path in Path(raw).glob("*.ttir.mlir"):
                summary = cls.__doc__.split(":")[0].rstrip(".")
                header = (f"// Origin: examples/inductor_models.py, model {name} ({summary})\n"
                          f"// Generated by: torch {torch_version}, triton {triton.__version__}; Inductor through "
                          f'backend "atlas", then Triton\'s TTIR stage for target atlas/virtual\n'
                          f"// Command: make test.inductor UPDATE=1\n")
                (model_dir / path.name).write_text(header + path.read_text())
            no_ttir = Path(raw) / "NO-TTIR.txt"
            if no_ttir.exists():
                print(f"{name}: kernels with no TTIR:\n{no_ttir.read_text()}", file=sys.stderr)
        print(f"{name}: output sum {y.float().sum().item():.4f} (run on the host)")
    return len(list(Path(out_dir).rglob("*.ttir.mlir")))


def check(expected_dir):
    """Regenerate and compare with expected_dir; return 0 when every file matches."""
    with tempfile.TemporaryDirectory() as fresh:
        dump(fresh)

        def ours(root):  # this program's files: the kernels of its models
            return {p.relative_to(root) for model in MODELS for p in (Path(root) / model).glob("*.ttir.mlir")}

        names = sorted(ours(fresh) | ours(expected_dir))
        bad = 0
        for name in names:
            old, new = Path(expected_dir) / name, Path(fresh) / name
            if not new.exists() or not old.exists():
                print(f"{name}: {'no longer generated' if old.exists() else 'new, not committed'}")
                bad += 1
            elif old.read_text() != new.read_text():
                sys.stdout.writelines(
                    difflib.unified_diff(old.read_text().splitlines(True),
                                         new.read_text().splitlines(True), str(old), f"regenerated {name}"))
                bad += 1
        print(f"{len(names) - bad} of {len(names)} files match {expected_dir}")
        return 1 if bad else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dump", metavar="DIR", help="write <DIR>/<model>/<kernel>.ttir.mlir")
    mode.add_argument("--check", metavar="DIR", help="regenerate and compare with <DIR>; exit 1 on any difference")
    args = parser.parse_args()
    if args.dump:
        print(f"wrote {dump(args.dump)} files under {args.dump}")
        return 0
    return check(args.check)


if __name__ == "__main__":
    sys.exit(main())
