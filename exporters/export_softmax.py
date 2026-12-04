"""Softmax export (BF16 scores [32,64] = Linear(32,64)(x), softmax over dim -1). The exporter refuses a graph with no
quantized weight, so one typed contraction feeds the softmax, modelled on atlascc/examples/export_k32.py
(atlascc, ucb-bar/atlascc examples/export_k32.py). Scores are clamped to |x|<=32 by the module's own input cases."""
import json, sys
from pathlib import Path
import torch
from torch import nn
from atlas_mlir.torchao import activate


class Softmax(nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = nn.Linear(32, 64, bias=False)

    def forward(self, x):
        return torch.softmax(self.scores(x), dim=-1)


def build():
    torch.manual_seed(17)
    model = Softmax()
    with torch.no_grad():
        # The bundle verifier wants two 32-row groups with different exponents; the 4x group keeps |scores| well below 32.
        model.scores.weight[32:] *= 4
    return model.to(torch.bfloat16)


def main(root):
    activate()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cases = [((torch.randn(32, 32, generator=torch.Generator().manual_seed(s)) * 3).clamp(-32, 32).to(torch.bfloat16),)
             for s in (41, 42)]
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    result = export_module(build, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
    print(json.dumps(result)[:1500])
    make_bundle_manifest(root)
    print("wrote", root)


main(Path(sys.argv[1]))
