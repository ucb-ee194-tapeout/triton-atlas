"""Write an atlas-torchao bundle, Linear(32, 256) plus ReLU in BF16 with FP8 weights at batch 256
(M x N x K = 256 x 256 x 32), to OUT_DIR: an autotune workload whose block configs fit the 2048-word program.

Copied from atlascc main 113e38a examples/export_k32.py (the README's export_my_kernel.py template); changed only
the output width (32 -> 256), the batch (32 -> 256), the factory table, and a per-panel weight scale (see build32).

Usage: python export_k32_256.py OUT_DIR   (bash, after source <atlascc>/activate; OUT_DIR must not exist)
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch
from torch import nn

from atlas_mlir.torchao import activate

PINNED_TORCH = "2.11.0+cpu"


class LinearRelu(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 256, bias=True)

    def forward(self, x):
        return torch.relu(self.linear(x))


def build32():
    # Scale each 32-channel weight panel by 2^(p % 3 - 1), so the panels get different power-of-two exponents:
    # with random init at this width all 8 panels share one, and atlas-torchao's verify_bundle refuses that
    # (panel_not_collapsed_to_per_tensor, verify_bundle.py:274 at eea3fae).
    model = LinearRelu(32)
    with torch.no_grad():
        for p in range(256 // 32):
            model.linear.weight[32 * p:32 * (p + 1)] *= 2.0 ** (p % 3 - 1)
    return model.to(torch.bfloat16)


def main(root, width=32, batch=256):
    if torch.__version__ != PINNED_TORCH:
        raise SystemExit(f"export_k32_256: needs torch {PINNED_TORCH}, found {torch.__version__}; run ./setup.sh")
    activate()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    cases = [(torch.randn(batch, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    factory = build32
    result = export_module(factory, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
    manifest = json.loads((root / "export/manifest.json").read_text())
    fresh = json.loads((root / "fx/fresh_process_verification.json").read_text())
    fx_manifest = json.loads((root / "fx/fx_manifest.json").read_text())
    checks = {
        "bundle verification": result["ok"] and result == json.loads((root / "verify_bundle.json").read_text()),
        "fresh-process capture": fresh["status"] == "passed" and fresh["cases"] == len(cases),
        "FP8 codes and scales preserved": fresh["code_scale_bytes_preserved"] and fresh["all_outputs_byte_identical"],
        "capture names this export": fx_manifest["provenance"]["export_manifest_sha256"]
        == hashlib.sha256((root / "export/manifest.json").read_bytes()).hexdigest(),
        "factory source recorded": manifest["model"]["factory_source_sha256"]
        == hashlib.sha256(inspect.getsource(factory).encode()).hexdigest(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("export_k32_256: failed " + ", ".join(failed))
    make_bundle_manifest(root)
    print(f"export_k32_256: wrote {root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
