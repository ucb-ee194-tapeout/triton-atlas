# K32 group kernel: relu(bf16(x_codes @ w_codes^T) * scale + bias), the atlascc K32 qlinear (rescale, bias) + ReLU.
# x_codes FP8 [M,K] row-major; w_codes FP8 [N,K] row-major (PyTorch Linear layout); scale BF16 [N] = 2^(s_x+s_w[n]);
# bias BF16 [N]; out BF16 [M,N]. Semantics: atlas-mlir 59b2a93 authored_application.py _linear (host epilogue).
import json, sys, torch, triton, triton.language as tl
from pathlib import Path

@triton.jit
def k32_group(X, W, Scale, Bias, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    r = tl.arange(0, M)[:, None]
    k = tl.arange(0, K)
    c = tl.arange(0, N)
    x = tl.load(X + r * K + k[None, :])
    w = tl.load(W + c[None, :] * K + k[:, None])          # [K, N] view of [N, K]
    s = tl.load(Scale + c)
    b = tl.load(Bias + c)
    y = tl.dot(x, w, input_precision='ieee').to(tl.bfloat16) * s[None, :] + b[None, :]
    tl.store(Out + r * N + c[None, :], tl.maximum(y, 0.0).to(tl.bfloat16))

M = N = K = 32
out_dir = Path(sys.argv[1])
torch.manual_seed(0)
x = (torch.randn(M, K) * 2).to(torch.float8_e4m3fn); w = (torch.randn(N, K) * 2).to(torch.float8_e4m3fn)
s = torch.full((N,), 2.0 ** -18).to(torch.bfloat16); b = torch.randn(N).to(torch.bfloat16)
o = torch.zeros(M, N, dtype=torch.bfloat16)
cyc = triton.runtime.driver.active.get_benchmarker()(lambda: k32_group[(1,)](x, w, s, b, o, M, N, K))
ref = torch.relu(((x.float() @ w.float().T).to(torch.bfloat16).float() * 2.0 ** -18).to(torch.bfloat16).float() + b.float()).to(torch.bfloat16)
print(f"cycles={cyc} vs_torch_mism={int((o != ref).sum())}/{o.numel()}")
kern = k32_group.warmup(x, w, s, b, o, M, N, K, grid=(1,))
print("asm keys", list(kern.asm.keys()))
prog = kern.asm["atlas_program"]
prog = prog.decode() if isinstance(prog, bytes) else prog; (out_dir / "program.json").write_text(prog if isinstance(prog, str) else json.dumps(prog))
p = json.loads(prog) if isinstance(prog, str) else prog
(out_dir / "program.bin").write_bytes(b"".join(r["word_u32"].to_bytes(4, "little") for r in p["instructions"]))
md = kern.metadata
man = getattr(md, "manifest", None) or (md._asdict().get("manifest") if hasattr(md, "_asdict") else None)
(out_dir / "metadata.txt").write_text(repr(md))
(out_dir / "manifest.json").write_text(json.dumps(json.loads(kern.metadata.ttatlas_kernel), indent=1, sort_keys=True))
torch.save({"x": x, "w": w, "s": s, "b": b, "out": o}, out_dir / "data.pt")
