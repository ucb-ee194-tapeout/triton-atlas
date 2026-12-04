import sys, json, hashlib
from pathlib import Path
import torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas_mlir.torchao import activate
activate()
import perf_kernels
torch.set_num_threads(1)
torch.manual_seed(17)
def factory():
    torch.manual_seed(17)
    m, _ = perf_kernels.decoder_layer()
    class L2(torch.nn.Module):
        def __init__(self, src):
            super().__init__()
            self.layer = src.layer
            pos = torch.arange(32).unsqueeze(0)
            c, s = src.rope(torch.zeros(1,32,2048), pos)
            self.register_buffer('cos', c.to(torch.bfloat16)); self.register_buffer('sin', s.to(torch.bfloat16))
        def forward(self, x):
            pos = torch.arange(x.shape[1]).unsqueeze(0)
            out = self.layer(x, position_embeddings=(self.cos, self.sin), position_ids=pos)
            return out[0] if isinstance(out, tuple) else out
    m = L2(m)
    m = m.to(torch.bfloat16).eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                for g in range(mod.out_features // 32):
                    mod.weight[g*32:(g+1)*32] *= 2.0 ** (g % 4 - 2)
    return m
cases = [(torch.randn(1,32,2048, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(s)),) for s in (41,42)]
from scripts.tile_flow.export_module import export_module
from scripts.tile_flow.make_bundle_manifest import main as mbm
root = Path(sys.argv[1])
r = export_module(factory, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
print("RESULT", json.dumps(r, default=str)[:3000])
mbm(root)
