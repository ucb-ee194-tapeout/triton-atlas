# 32x64 BF16 row softmax (BF16 loads, f32 compute, BF16 store), add_rounding="truncate" (E-d1: bit-equal to atlas-mlir's policy).
# Kernel body: $S/ed1/ed1.py `sm` (from triton-atlas test/from-jit/kernels.py softmax_16). Writer pattern: $S/perf/k256_mm.py.
import json, sys, torch, triton, triton.language as tl
from pathlib import Path

@triton.jit
def sm(X, Y, R: tl.constexpr, C: tl.constexpr):
    r = tl.arange(0, R); c = tl.arange(0, C)
    x = tl.load(X + r[:, None] * C + c[None, :]).to(tl.float32)
    e = tl.exp(x - tl.max(x, axis=1)[:, None])
    tl.store(Y + r[:, None] * C + c[None, :], (e * (1.0 / tl.sum(e, axis=1))[:, None]).to(tl.bfloat16))

R, C = 32, 64
out_dir = Path(sys.argv[1]); out_dir.mkdir(exist_ok=True)
x = (torch.randn(R, C, generator=torch.Generator().manual_seed(0)) * 3).clamp(-32, 32).to(torch.bfloat16)
y = torch.zeros(R, C, dtype=torch.bfloat16)
kern = sm.warmup(x, y, R, C, grid=(1,), add_rounding="truncate")
prog = kern.asm["atlas_program"]
prog = prog.decode() if isinstance(prog, bytes) else prog
(out_dir / "program.json").write_text(prog)
p = json.loads(prog)
(out_dir / "program.bin").write_bytes(b"".join(r["word_u32"].to_bytes(4, "little") for r in p["instructions"]))
(out_dir / "metadata.txt").write_text(repr(kern.metadata))
man = json.loads(kern.metadata.ttatlas_kernel); man["grid"] = [1, 1, 1]
(out_dir / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
print("words", len(p["instructions"]))
