# Autotune candidates for an atlascc full-flow linear (FP8 codes, power-of-two exponents, BF16 out): a hand-written
# @triton.jit kernel with the numerics of the byte-exact Inductor kernel (../../inductor-group-kernels/), swept over
# BM/BN/BK/matmul_unit on
# penguin-perfmodel, each config byte-checked against atlascc's executed output, then @triton.autotune over the
# exact configs. Every config's program, manifest and DRAM window are kept in <out>/<config>/.
#
# Run from the triton-atlas #23 worktree after `source env.sh`:
#   PENGUIN_PERFMODEL=<npu-model-rs, or a wrapper adding --interlocked> .venv/bin/python <this file> <case> <out_dir>
# Cases: vlm_k_proj-m65 (65x960x320, no bias), k32-256x256 (256x256x32, bias, ReLU), k32 (32x32x32, bias, ReLU).
# OPERANDS=fp8 (default) loads the FP8 codes directly (tl.dot on float8_e4m3fn); OPERANDS=bf16 loads them as BF16 and
# quantizes on the device (dot_bf16_operands="quantize_fp8"), whose PACK lowering at atlas-mlir 8ee175c pops FP8 from
# MXU0, which atlascc's link refuses (errata mask below).
# INTERLOCKED=<wrapper adding --interlocked>: a config the plain model stops on VmemBank is retried with it.
# Inputs (helpers copied from ../../inductor-group-kernels/group_kernel.py): the export's codes and exponents, the
# deploy's input_000.bin through atlascc's host quantizer (atlas_phase_0), and exact/positive/output_000.bin.
import json, os, struct, sys
from pathlib import Path

os.environ["TRITON_ATLAS_TARGET"] = "npu"
import warnings; warnings.simplefilter("ignore")  # noqa: E702
import torch, triton, triton.language as tl  # noqa: E401,E402
from triton.runtime import driver  # noqa: E402
from triton_atlas_backend import npu  # noqa: E402

FF = Path(os.environ["FULL_FLOW"])
CASES = {
    "vlm_k_proj-m65": dict(export="smolvla-linear/vlm_k_proj-m65-export", deploy="smolvla-linear/vlm_k_proj-m65",
                           M=65, K=960, N=320, bias=False, relu=False, blocks=(32, 64, 128), bn=(32, 64), bk=(32, 64)),
    "perf-matmul": dict(export=os.environ["WORK"] + "/pk/runs/final", deploy="perf-matmul-native-tl100", M=64, K=256, N=512, bias=False,
                        relu=False, blocks=(32, 64), bn=(32, 64, 128, 256), bk=(32, 64, 128)),
    "dl-q": dict(export=os.environ["WORK"] + "/dl/shp/q-exp", deploy="dl-shape-q-native-tl100", M=32, K=2048, N=2048, bias=False,
                   relu=False, blocks=(32,), bn=(64, 128, 256), bk=(32, 64, 128)),
    "dl-k": dict(export=os.environ["WORK"] + "/dl/shp/k-exp", deploy="dl-shape-k-native-tl100", M=32, K=2048, N=256, bias=False,
                   relu=False, blocks=(32,), bn=(64, 128, 256), bk=(32, 64, 128)),
    "dl-gate": dict(export=os.environ["WORK"] + "/dl/shp/gate-exp", deploy="dl-shape-gate-native-tl100", M=32, K=2048, N=5632, bias=False,
                   relu=False, blocks=(32,), bn=(64, 128, 256), bk=(32, 64, 128)),
    "s-sq": dict(export=os.environ["WORK"] + "/dl/shp/sq-exp", deploy="dl-shape-sq-native-tl100", M=32, K=512, N=512, bias=False,
                  relu=False, blocks=(32,), bn=(32, 64, 128), bk=(32, 64, 128)),
    "s-sk": dict(export=os.environ["WORK"] + "/dl/shp/sk-exp", deploy="dl-shape-sk-native-tl100", M=32, K=512, N=64, bias=False,
                  relu=False, blocks=(32,), bn=(32, 64), bk=(32, 64, 128)),
    "s-sg": dict(export=os.environ["WORK"] + "/dl/shp/sg-exp", deploy="dl-shape-sg-native-tl100", M=32, K=512, N=1408, bias=False,
                  relu=False, blocks=(32,), bn=(32, 64, 128), bk=(32, 64, 128)),
    "s-sd": dict(export=os.environ["WORK"] + "/dl/shp/sd-exp", deploy="dl-shape-sd-native-tl100", M=32, K=1408, N=512, bias=False,
                  relu=False, blocks=(32,), bn=(32,), bk=(32, 64, 128)),
    "k32": dict(export="k32-export", deploy="k32", M=32, K=32, N=32, bias=True, relu=True,
                blocks=(32,), bn=(32,), bk=(32,)),
    "k32-256x256": dict(export="k32-256x256-export", deploy="k32-256x256", M=256, K=32, N=256, bias=True, relu=True,
                        blocks=(256,), bn=(128,), bk=(32,)),
}
case = CASES[sys.argv[1]]; M, K, N = case["M"], case["K"], case["N"]
EXPORT, DEPLOY = FF / case["export"], FF / case["deploy"]
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)


def safetensors(path):
    b = path.read_bytes(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8 + n]); d = b[8 + n:]
    return {k: d[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in h.items() if k != "__metadata__"}


E4M3 = [0.0 if (c >> 3) & 15 == 0 else (-1.0 if c & 0x80 else 1.0) * (1 + (c & 7) / 8) * 2.0 ** (((c >> 3) & 15) - 7)
        for c in range(256)]


def quantize_act(bits, scale):  # atlas_phase_0, capsule_combined.c
    shift = max(-127, min(127, scale)); out = bytearray()
    for b in bits:
        sign = b >> 15; e = (b >> 7) & 255; mant = b & 127; sat = 254 if sign else 126
        trunc = (128 | mant) >> 4; tail = (128 | mant) & 15
        rounded = trunc + (tail > 8 or (tail == 8 and (trunc & 1))); carry = rounded == 16
        final = e - 127 - shift + carry
        code = (sign << 7) | (((final + 7) & 15) << 3) | (0 if carry else ((rounded - 8) & 7))
        if (code & 127) == 127: code = sat
        if final > 8: code = sat
        elif final < -6: code = 0
        if e == 255 and not mant: code = sat
        if not e or (e == 255 and mant): code = 0
        out.append(code)
    return bytes(out)


t = safetensors(EXPORT / "export/model.safetensors")
s_x = struct.unpack("<i", t["linear.input_scale_exp"])[0]
s_w = struct.unpack(f"<{N}i", t["linear.weight_scale_exp"])
x_codes = quantize_act(struct.unpack(f"<{M * K}H", (DEPLOY / "bundle/inputs/input_000.bin").read_bytes()), s_x)
w_codes = t["linear.weight_codes"]  # [N][K]
OPERANDS = os.environ.get("OPERANDS", "fp8")
if OPERANDS == "fp8":  # Atlas E4M3 codes are float8_e4m3fn bit patterns (no 0x7F/0xFF, no subnormals: policy.json)
    x = torch.frombuffer(bytearray(x_codes), dtype=torch.float8_e4m3fn).view(M, K)
    w = torch.frombuffer(bytearray(w_codes), dtype=torch.float8_e4m3fn).view(N, K)
else:
    x = torch.tensor([E4M3[c] for c in x_codes], dtype=torch.bfloat16).view(M, K)
    w = torch.tensor([E4M3[c] for c in w_codes], dtype=torch.bfloat16).view(N, K)
scale = torch.tensor([2.0 ** (s_x + s) for s in s_w], dtype=torch.bfloat16)
bias = (torch.frombuffer(bytearray(t["linear.bias"]), dtype=torch.bfloat16) if case["bias"]
        else torch.zeros(N, dtype=torch.bfloat16))
expected = (DEPLOY / "kit/reference/output_000.bin").read_bytes()  # atlascc's reference stage (no device program)


@triton.jit
def qlinear(X, W, S, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, HAS_BIAS: tl.constexpr,
            RELU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(X + m[:, None] * K + (k0 + k)[None, :], mask=m[:, None] < M, other=0.0)
        b = tl.load(W + n[:, None] * K + (k0 + k)[None, :])
        acc = tl.dot(a, tl.trans(b), acc)  # DOT-SITE
    y = acc.to(tl.bfloat16) * tl.load(S + n)[None, :]  # atlascc: bf16(bf16 readout * 2^e), then RNE bias add
    if HAS_BIAS:
        y = y + tl.load(B + n)[None, :]
    if RELU:
        y = tl.maximum(y, 0.0)
    tl.store(Y + m[:, None] * N + n[None, :], y, mask=m[:, None] < M)


src = Path(__file__).resolve(); lines = src.read_text().splitlines()
ln = next(i + 1 for i, l in enumerate(lines) if "# DOT-SITE" in l)
SITE = f"{src}:{ln}:{lines[ln - 1].index('tl.dot') + 1}"
NUMERICS = ({"add_rounding": "rne"} if OPERANDS == "fp8" else
            {"dot_bf16_operands": "quantize_fp8", "dot_fp8_scales": ((SITE, 0, 0),), "add_rounding": "rne"})


if os.environ.get("KEEP_K_LOOP"): NUMERICS = {**NUMERICS, "keep_k_loop": True}  # K chain kept as a run-time loop


def errata_ok(program_bin):  # atlas-mlir 79fd101 deployment_link.py:1027: no VMATPOP_FP8 (MXU0/1) word
    data = program_bin.read_bytes()
    return all(struct.unpack_from("<I", data, i)[0] & 0xFC00007F != 0x0C000077 for i in range(0, len(data), 4))

# Keep each launch's files in the directory `keep[0]`.
keep = [None]; runs = []
_launch, _run = npu.launch, npu.run
def keep_launch(name, manifest, program, grid, args):
    if keep[0]:
        # "grid" added for the bench launcher (the compiler's manifest has no grid); everything else as emitted.
        (keep[0] / "manifest.json").write_text(json.dumps({**manifest, "grid": list(grid)}, indent=1))
        (keep[0] / "program.json").write_text(program if isinstance(program, str) else json.dumps(program))
    return _launch(name, manifest, program, grid, args)
def keep_run(program, initial, dram_base, **kw):
    cycles, memory = _run(program, initial, dram_base, **kw)
    if keep[0] and not runs:
        prog = json.loads(program) if isinstance(program, (str, bytes)) else program
        (keep[0] / "program.bin").write_bytes(npu.words(prog))
        (keep[0] / f"dram_in@{dram_base:#x}.bin").write_bytes(initial)
        (keep[0] / f"dram_out@{dram_base:#x}.bin").write_bytes(memory)
    runs.append(cycles)
    return cycles, memory
npu.launch, npu.run = keep_launch, keep_run

bench = driver.active.get_benchmarker()
configs = [dict(BM=bm, BN=bn, BK=bk, matmul_unit=u) for u in os.environ.get("UNITS", "mxu1,mxu0").split(",") for bm in case["blocks"]
           for bn in case["bn"] for bk in case["bk"]]  # powers of two (tl.arange); BN | N, BK | K
results = []
for cfg in configs:
    name = f"bm{cfg['BM']}-bn{cfg['BN']}-bk{cfg['BK']}-{cfg['matmul_unit']}"
    d = OUT / name; d.mkdir(exist_ok=True); keep[0] = d; runs.clear()
    y = torch.zeros(M, N, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, cfg["BM"]), N // cfg["BN"])
    plain = os.environ["PENGUIN_PERFMODEL"]
    def attempt():
        cycles = bench(lambda: qlinear[grid](x, w, scale, bias, y, M=M, N=N, K=K, HAS_BIAS=case["bias"],
                                             RELU=case["relu"], **cfg, **NUMERICS))
        got = bytes(y.contiguous().view(torch.uint8).flatten().tolist())
        (d / "triton_output.bin").write_bytes(got)
        mism = sum(got[i:i + 2] != expected[i:i + 2] for i in range(0, len(got), 2))
        return dict(name=name, **cfg, grid=grid, programs=len(runs), cycles=cycles, exact=got == expected,
                    mismatched=mism, words=(d / "program.bin").stat().st_size // 4, slots=len(json.loads((d / "manifest.json").read_text())["inputs"]),
                    errata_ok=errata_ok(d / "program.bin"))
    try:
        r = dict(attempt(), needs_interlocked=False)
    except Exception as e:
        err = next((l for l in str(e).splitlines() if "error:" in l or "Error" in l or "taken" in l),
                   str(e).strip().splitlines()[-1])[:300]
        r = dict(name=name, **cfg, grid=grid, cycles=None, exact=False, error=err)
        if "VmemBank" in str(e) and os.environ.get("INTERLOCKED"):
            os.environ["PENGUIN_PERFMODEL"] = os.environ["INTERLOCKED"]; runs.clear(); y.zero_()
            try:
                r = dict(attempt(), needs_interlocked=True, plain_error=err)
            except Exception as e2:
                r["interlocked_error"] = str(e2).strip().splitlines()[-1][:200]
            finally:
                os.environ["PENGUIN_PERFMODEL"] = plain
    results.append(r); print(json.dumps(r)); sys.stdout.flush()
keep[0] = None
(OUT / "sweep.json").write_text(json.dumps(results, indent=1))

# Stock @triton.autotune over the exact, plain-model, errata-clean configs only (a refused or stopped config aborts a tune: REPORT §1). It wraps
# the same jit function, so the dot's site key is unchanged.
exact = [r for r in results if r["exact"] and not r.get("needs_interlocked") and r.get("errata_ok")]
if exact:
    tuned = triton.autotune(configs=[triton.Config({k: r[k] for k in ("BM", "BN", "BK", "matmul_unit")})
                                     for r in exact], key=["M", "N", "K"])(qlinear)
    y = torch.zeros(M, N, dtype=torch.bfloat16)
    tuned[lambda meta: (triton.cdiv(M, meta["BM"]), N // meta["BN"])](x, w, scale, bias, y, M=M, N=N, K=K,
                                                                         HAS_BIAS=case["bias"], RELU=case["relu"], **NUMERICS)
    print("autotune best:", tuned.best_config.kwargs, "exact:", bytes(y.view(torch.uint8).flatten().tolist()) == expected)
