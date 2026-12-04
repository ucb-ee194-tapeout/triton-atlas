# 256x256x32 matmul-only: bf16(x_codes @ w_codes^T), x [M,K] FP8 row-major, w [N,K] FP8 loaded as [K,N]. BN = columns per program.
import json, sys, torch, triton, triton.language as tl
from pathlib import Path

@triton.jit
def k_mm(X, W, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, M)[:, None]
    k = tl.arange(0, K)
    c = pid * BN + tl.arange(0, BN)
    x = tl.load(X + r * K + k[None, :])
    w = tl.load(W + c[None, :] * K + k[:, None])
    tl.store(Out + r * N + c[None, :], tl.dot(x, w, input_precision='ieee').to(tl.bfloat16))

M = N = 256; K = 32
BN = int(sys.argv[2]); G = N // BN
out_dir = Path(sys.argv[1]); out_dir.mkdir(exist_ok=True)
torch.manual_seed(0)
x = (torch.randn(M, K) * 2).to(torch.float8_e4m3fn); w = (torch.randn(N, K) * 2).to(torch.float8_e4m3fn)
o = torch.zeros(M, N, dtype=torch.bfloat16)
cyc = triton.runtime.driver.active.get_benchmarker()(lambda: k_mm[(G,)](x, w, o, M, N, K, BN))
ref = (x.float() @ w.float().T).to(torch.bfloat16)
print(f"cycles={cyc} vs_torch_mism={int((o != ref).sum())}/{o.numel()} maxdiff={(o.float()-ref.float()).abs().max()}")
kern = k_mm.warmup(x, w, o, M, N, K, BN, grid=(G,))
prog = kern.asm["atlas_program"]
prog = prog.decode() if isinstance(prog, bytes) else prog
(out_dir / "program.json").write_text(prog)
p = json.loads(prog)
(out_dir / "program.bin").write_bytes(b"".join(r["word_u32"].to_bytes(4, "little") for r in p["instructions"]))
(out_dir / "metadata.txt").write_text(repr(kern.metadata))
man = json.loads(kern.metadata.ttatlas_kernel); man["grid"] = [G, 1, 1]
(out_dir / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
torch.save({"a": x, "w": w.T.contiguous(), "out": o}, out_dir / "data.pt")
