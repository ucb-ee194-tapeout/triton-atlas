# K32 matmul-only kernel: bf16(x_codes @ w_codes^T) for FP8 x [M,K] row-major and w [N,K] row-major (loaded as [K,N]).
import json, sys, torch, triton, triton.language as tl
from pathlib import Path

@triton.jit
def k32_mm(X, W, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    r = tl.arange(0, M)[:, None]
    k = tl.arange(0, K)
    c = tl.arange(0, N)
    x = tl.load(X + r * K + k[None, :])
    w = tl.load(W + c[None, :] * K + k[:, None])
    tl.store(Out + r * N + c[None, :], tl.dot(x, w, input_precision='ieee').to(tl.bfloat16))

M = N = K = 32
out_dir = Path(sys.argv[1]); out_dir.mkdir(exist_ok=True)
torch.manual_seed(0)
x = (torch.randn(M, K) * 2).to(torch.float8_e4m3fn); w = (torch.randn(N, K) * 2).to(torch.float8_e4m3fn)
o = torch.zeros(M, N, dtype=torch.bfloat16)
cyc = triton.runtime.driver.active.get_benchmarker()(lambda: k32_mm[(1,)](x, w, o, M, N, K))
ref = (x.float() @ w.float().T).to(torch.bfloat16)
print(f"cycles={cyc} vs_torch_mism={int((o != ref).sum())}/{o.numel()} maxdiff={(o.float()-ref.float()).abs().max()}")
kern = k32_mm.warmup(x, w, o, M, N, K, grid=(1,))
prog = kern.asm["atlas_program"]
prog = prog.decode() if isinstance(prog, bytes) else prog
(out_dir / "program.json").write_text(prog if isinstance(prog, str) else json.dumps(prog))
p = json.loads(prog) if isinstance(prog, str) else prog
(out_dir / "program.bin").write_bytes(b"".join(r["word_u32"].to_bytes(4, "little") for r in p["instructions"]))
(out_dir / "metadata.txt").write_text(repr(kern.metadata))
(out_dir / "manifest.json").write_text(json.dumps(json.loads(kern.metadata.ttatlas_kernel), indent=1, sort_keys=True))
torch.save({"x": x, "w": w, "out": o}, out_dir / "data.pt")
