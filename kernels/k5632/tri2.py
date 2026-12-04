import json, sys, torch, triton, triton.language as tl
from pathlib import Path

@triton.jit
def k_seed(X, W, A, Out, KS: tl.constexpr, SEED: tl.constexpr, P: tl.constexpr):
    r = tl.arange(0, 32)[:, None]
    k = tl.arange(0, 32)
    c = tl.arange(0, 32)
    if SEED:
        acc = tl.load(A + r * 32 + c[None, :]).to(tl.float32)
    else:
        acc = tl.zeros((32, 32), tl.float32)
    for p in tl.static_range(P):
        x = tl.load(X + r * KS + 32 * p + k[None, :])
        w = tl.load(W + c[None, :] * KS + 32 * p + k[:, None])
        acc = tl.dot(x, w, acc, input_precision='ieee')
    tl.store(Out + r * 32 + c[None, :], acc.to(tl.bfloat16))

def build(out_dir, panels, seeded, **opts):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True)
    KS = 32 * panels
    x = torch.zeros(32, KS, dtype=torch.float8_e4m3fn); w = torch.zeros(32, KS, dtype=torch.float8_e4m3fn)
    a = torch.zeros(32, 32, dtype=torch.bfloat16); o = torch.zeros(32, 32, dtype=torch.bfloat16)
    kern = k_seed.warmup(x, w, a, o, KS, seeded, panels, grid=(1,), **opts)
    prog = kern.asm["atlas_program"]; prog = prog.decode() if isinstance(prog, bytes) else prog
    p = json.loads(prog)
    (out_dir / "program.json").write_text(prog)
    (out_dir / "program.bin").write_bytes(b"".join(r["word_u32"].to_bytes(4, "little") for r in p["instructions"]))
    (out_dir / "manifest.json").write_text(json.dumps(json.loads(kern.metadata.ttatlas_kernel), indent=1, sort_keys=True))
    return len(p["instructions"])
if __name__ == "__main__":
    print("words", build(sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"))
