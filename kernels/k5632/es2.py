import os
import json, sys, tempfile, subprocess, torch
from pathlib import Path
sys.path.insert(0, os.environ["WORK"] + "/eb1")
from common import data, unphys, S, P, STRIDE
a, w = data(); K = 5632
def run(d, at, wt, seed):
    m = json.load(open(f"{S}/es1/{d}/manifest.json"))
    base = m["dram_base"]["input"]; out = m["dram_base"]["output"]
    n = len(m["inputs"]); buf = bytearray((n + 1) * STRIDE)
    for e in m["inputs"]:
        t = {"activation_fp8": at, "weight_fp8_kn": wt}.get(e["role"])
        if t is not None:
            b = bytes(t[:, e["offset"]:e["offset"] + 32].contiguous().view(torch.uint8).flatten().tolist())
        else:
            assert e["role"] == "constant_bf16"; b = seed
        buf[e["index"] * STRIDE:e["index"] * STRIDE + len(b)] = b
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); (td / "in.bin").write_bytes(bytes(buf))
        subprocess.run([P, f"{S}/es1/{d}/program.bin", "--interlocked", "--dram", f"{td}/in.bin@{base:#x}",
                        "--dump-dram", f"{td}/o.bin@{out:#x}:2048", "--json", f"{td}/s.json"], capture_output=True)
        s = json.loads((td / "s.json").read_text()); assert s["stop"] == "halt" and not s["error"], s
        return (td / "o.bin").read_bytes(), s["cycles"]
nat = torch.load(f"{S}/eb1/native_out.pt")["raw"]
natcyc = {0: 97824}
segs = [(0, "s2_64", 64, 0), (1, "s2_63", 63, 64), (2, "s2_49", 49, 127)]
seed = None
for i, d, n, lo in segs:
    raw, cyc = run(d, a[:, 32*lo:32*(lo+n)], w[:, 32*lo:32*(lo+n)], seed)
    ndiff = sum(x != y for x, y in zip(raw, nat[i]))
    print(f"seg{i} {d} triton cycles={cyc} bytes_equal_native={raw == nat[i]} differing_bytes={ndiff}")
    seed = raw
ref = (a.float() @ w.float().T).to(torch.bfloat16); fin = unphys(seed)
print("final vs fp32 torch ref mismatches", int((fin != ref).sum()), "native final equal:", seed == nat[2])
