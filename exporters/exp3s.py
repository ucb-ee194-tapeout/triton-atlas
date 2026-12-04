"""Small twin of atlascc perf_kernels:decoder_layer (atlascc feat/atlas-perf 8c7b151, examples/perf/perf_kernels.py).

Deviates from that source: scaled 4x narrower to fit F2's 2 G max-cycles cap. LlamaConfig hidden 512 (was 2048),
intermediate 1408 (was 5632), 8 heads (was 32), 1 KV head (was 4), head_dim 64 as in TinyLlama, 1 layer, seq 32,
batch 1, sdpa. RoPE cos/sin are constant buffers; weight row groups are scaled by powers of two (as k2048 export).
Credit: the layer definition is from ucb-bar/atlascc perf_kernels.py@8c7b151.
"""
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
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
    config = LlamaConfig(hidden_size=512, intermediate_size=1408, num_attention_heads=8, num_key_value_heads=1,
                         num_hidden_layers=1, vocab_size=32000)
    config._attn_implementation = 'sdpa'
    class _Src(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = LlamaDecoderLayer(config, 0)
            self.rope = LlamaRotaryEmbedding(config)
    m = _Src()
    class L2(torch.nn.Module):
        def __init__(self, src):
            super().__init__()
            self.layer = src.layer
            pos = torch.arange(32).unsqueeze(0)
            c, s = src.rope(torch.zeros(1,32,512), pos)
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
cases = [(torch.randn(1,32,512, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(s)),) for s in (41,42)]
from scripts.tile_flow.export_module import export_module
from scripts.tile_flow.make_bundle_manifest import main as mbm
root = Path(sys.argv[1])
r = export_module(factory, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
print("RESULT", json.dumps(r, default=str)[:3000])
mbm(root)
