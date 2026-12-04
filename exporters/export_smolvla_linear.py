"""Export one real SmolVLA Linear (weights from lerobot/smolvla_base) as a small atlas-torchao bundle.

Derived from atlascc examples/export_k32.py (ucb-bar/atlascc main 113e38a6d): same exporter call, recipe and
checks; the module is one SmolVLA nn.Linear with its checkpoint weight and bias instead of a random Linear+ReLU.

Usage (after `source atlascc/activate`): python export_smolvla_linear.py OUT_DIR LAYER M
  LAYER: action_in_proj | state_proj | vision_q_proj | vlm_k_proj ; M: rows of the input (tokens)
"""
import glob
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

from atlas_mlir.torchao import activate

PINNED_TORCH = "2.11.0+cpu"
CKPT = glob.glob("/users/jonathan.l/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/*/model.safetensors")[0]
KEYS = {
    "action_in_proj": "model.action_in_proj",
    "state_proj": "model.state_proj",
    "vision_q_proj": "model.vlm_with_expert.vlm.model.vision_model.encoder.layers.0.self_attn.q_proj",
    "vlm_k_proj": "model.vlm_with_expert.vlm.model.text_model.layers.0.self_attn.k_proj",
}
LAYER = sys.argv[2] if len(sys.argv) > 2 else "action_in_proj"


class OneLinear(nn.Module):
    # A named child, as in export_k32.py's LinearRelu: a bare root Linear has the empty site name "" and gets no
    # calibration data (export warning "no calibration data ... ['']").
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, x):
        return self.linear(x)


def build():
    with safe_open(CKPT, "pt") as s:
        w = s.get_tensor(KEYS[LAYER] + ".weight")
        b = s.get_tensor(KEYS[LAYER] + ".bias") if KEYS[LAYER] + ".bias" in s.keys() else None
    linear = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
    with torch.no_grad():
        linear.weight.copy_(w)
        if b is not None:
            linear.bias.copy_(b)
    return OneLinear(linear).to(torch.bfloat16)


def main(root, m):
    if torch.__version__ != PINNED_TORCH:
        raise SystemExit(f"needs torch {PINNED_TORCH}, found {torch.__version__}")
    activate()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    k = build().linear.in_features
    cases = [(torch.randn(m, k, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    result = export_module(build, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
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
        == hashlib.sha256(inspect.getsource(build).encode()).hexdigest(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("failed " + ", ".join(failed))
    make_bundle_manifest(root)
    print(f"wrote {root} ({LAYER}, M={m}, K={k})")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), int(sys.argv[3]))
