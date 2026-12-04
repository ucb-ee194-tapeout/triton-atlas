"""Export atlascc's perf_kernels:matmul as an atlas-torchao bundle for atlascc deploy.

Origin: atlascc feat/atlas-perf 8c7b151, examples/perf/perf_kernels.py (MatMul/matmul: x[1,64,256] @ W[256,512],
W = randn, no bias, no activation). Export route and the row-group scaling follow the pinned atlas-torchao
examples/export_k32.py (same flow as exp2048.py).

Usage (bash): source atlascc/activate; python exp_perf_matmul.py OUT_DIR   (OUT_DIR must not exist)

Deviations from perf_kernels.py, with reasons:
 1. nn.Linear(256, 512, bias=False) instead of MatMul's bare Parameter: the exporter quantizes only nn.Linear
    weights; a bare Parameter gives 0 quantized sites ("no quantized weight buffers"). Same product x @ W.T.
 2. BF16 (model and inputs), not the float32 of perf_kernels: the exporter flow takes BF16 models.
 3. Weight rows in groups of 32 are scaled by 2**(g%4-2) after the randn draw (exact in BF16): without it the
    bundle verifier refuses with panel_not_collapsed_to_per_tensor (randn gives one exponent for all groups).
    This changes W's values by powers of two per 32 output channels; shapes and op count are unchanged.
 4. Weights are drawn with seed 17 and inputs with seeds 41, 42 (two calibration/test cases); perf_kernels draws
    unseeded.
 5. The weights are FP8-quantized by the exporter (algo atlas_v1_awq_tile_static), as for every bundle.
Shape, bias (none), activation (none) and 3-D input [1,64,256] are kept.
"""
import sys
from pathlib import Path

import torch
from torch import nn

from atlas_mlir.torchao import activate

M, K, N = 64, 256, 512


class MatMulLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(K, N, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.randn(N, K))  # as perf_kernels.MatMul
            for g in range(N // 32):
                self.linear.weight[g * 32:(g + 1) * 32] *= 2.0 ** (g % 4 - 2)

    def forward(self, x):
        return self.linear(x)


def main(root):
    activate()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = [(torch.randn(1, M, K, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(s)),)
             for s in (41, 42)]
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    def factory():
        torch.manual_seed(17)
        return MatMulLinear().to(torch.bfloat16)

    result = export_module(factory, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
    if not result["ok"]:
        raise SystemExit(f"export failed: {result['failed']}")
    make_bundle_manifest(root)
    print(f"exp_perf_matmul: wrote {root}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
