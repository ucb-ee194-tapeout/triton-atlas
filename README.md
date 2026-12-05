# Hand-tuned Triton kernels inside the atlascc flow: FireSim results, roofline scorecard, autotuning (2026-12-04)

> **Final for the 2026-12-04 presentation.** Every number below is from a FireSim run with a checked output hash. Runs still in progress, added later and not part of these results: the full-width decoder layer with all 7 linears on Triton, matmul-only pairs for k_proj and the decoder layers, build-to-build spread with a second input, and the full 24-config autotune ranking on FireSim.

- A hand-written Triton kernel, compiled by triton-atlas and dropped into atlascc's own deploy, gives the same output hash as atlascc and uses fewer Atlas cycles. On atlascc's `perf_kernels:matmul` (suites N, P, R), with the same host fixes and host packing method on both sides: **3.00x fewer Atlas cycles at the same placement** (scale on the host on both sides; native `7294b8bd` vs Triton matmul-only `517d1739`; 2 launches instead of 32), **2.58x fewer with the scale also on Atlas ‡** (native `7294b8bd` vs Triton `2dacdf0b`), and **1.35x fewer whole-run cycles at the same placement** (3.18x ‡ with the scale on Atlas). ‡ = the ratio includes the scale moving from host to Atlas. In every one of these atlascc's default lowering uses untuned 32x32 tiles and the unscheduled pipeline; ours is autotuned and uses the scheduled pipeline. The same Triton kernel at default 32x32x32 blocks takes more Atlas cycles than atlascc's default lowering (0.92x ‡); tuned vs default blocks of that kernel (same packer, same suite) is 2.81x on Atlas time and 2.59x on the whole run, so the gain comes from the autotuned blocks.
- A roofline with the atlascc team's definitions is built. On the TL100 image every point sits far left of the ridge, so the roofline cannot tell two compilers apart. A lowering scorecard (roofline efficiency, traffic amplification, unit busy) from the same runs grades them.
- Stock `@triton.autotune` works on triton-atlas `main`. On FireSim the order matched penguin-perfmodel's for the 2–4 configs per workload run there; the full 24-config ranking is being checked on FireSim. All numbers are FireSim TL100 (an FPGA, not silicon), one run per row; a repeat of one kit matched to the cycle.

Date of all runs: 2026-12-04. Tags used below:
- **[measured on FireSim]**: a run on the TL100 FireSim image; the output hash matched the reference and the log ended with `ATLAS COMPLETE`.
- **(source: repo@commit path:line)**: the file we opened, at that commit.
- **[inferred]**: our reasoning from the data, not a direct measurement.
- **[not checked]**: not verified.

## How to reproduce

Everything needed is in the repro bundle, `repro-2026-12-04/`:
- `COMMANDS.md`: the commands, in order, from a kit build to a parsed FireSim log. ``COMMANDS.md``
- `kits.tsv`: one row per kit: kit folder, workload, variant, suite, expected hash, launches. ``kits.tsv``
- `overlays/`: the route B overlay on atlascc's installed `atlas_mlir_native` and its later fix overlays (see Setup A.5). ``overlays/``
- `kernels/`: the hand-written `@triton.jit` kernel sources and build scripts. ``kernels/``
- `exporters/`: the scripts that export each workload (for example the `perf_kernels:matmul` export). ``exporters/``
- `logs/`: the FireSim UART logs behind every number below. ``logs/``

Built kits are in the bundle's `kits/` folder (`kits/<kit-name>`; `kits.tsv` lists each kit's chip.elf md5). The ones behind the headline:

| Kit folder | What |
|---|---|
| `perf-matmul-native-both-tl100` | atlascc's generator output plus our two shared host fixes, `perf_kernels:matmul` (suite N; chip.elf md5 `7294b8bd`) |
| `perf-matmul-triton-b-both-tl100` | Triton autotuned, same fixes, route B's original packer (suite N; md5 `a01af1e8`) |
| `perf-matmul-triton-b-both-rowpack-tl100` | Triton autotuned, same fixes, row-copy packer (suite P; md5 `2dacdf0b`) |
| `perf-matmul-triton-b-matmulonly-both-rowpack-tl100` | Triton autotuned, scale left on atlascc's host (matmul only), row-copy packer (suite R; md5 `517d1739`) |
| `perf-matmul-triton-b-default-both-tl100` | Triton default 32x32x32 blocks, same fixes |
| `m65-native-ov79-both-tl100` | atlascc's generator output plus our two shared host fixes, SmolVLA k_proj 65x960x320 |
| `m65-triton-b-tuned128-both-rowpack-tl100` | Triton autotuned 64x64x64, row-copy packer (suite P) |
| `k256-native-ov79-both-tl100`, `k256-triton-b-*-ov79-*-tl100` | synthetic 256x256x32 linear, native and Triton variants |
| `k32-native-ov79-both-tl100`, `k32-triton-b-*-tl100` | 32x32x32 tile (`merlin-k32` class) |
| `k2048-native-tl100`, `k2048-triton-b-tl100`; `k5632-native-tl100`, `k5632-triton-b-tl100` | TinyLlama k/v projection (K=2048) and down projection (K=5632) |

Rules behind every number:
- **FireSim only.** Presented numbers come from the TL100 FireSim image on an FPGA, never from penguin-perfmodel. penguin-perfmodel numbers appear only as explanation, labelled "penguin-perfmodel only".
- **Values checked.** Each run prints a sha256 of its output. It must equal the sha256 of atlascc's own reference output for the same inputs. A wrong answer fails, however few cycles it takes.
- **atlascc workload names** are used wherever atlascc has a name, so rows line up with the atlascc team's slides.

## Terms

- **atlascc**: the team's model-to-chip flow. It takes a PyTorch model, runs it through Merlin (the compiler runtime), and produces one program (an ELF) that the chip's host core runs. Atlas matrix work goes to device programs; the rest runs on the host.
- **Atlas, MXU, VPU, DMA**: Atlas is the accelerator. It has two matrix units (MXU0, MXU1), one vector unit (VPU) for element-wise work, and a DMA engine that copies data between DRAM and on-chip memory.
- **FLOP, FLOP/B**: one arithmetic operation; operations per byte moved to or from DRAM (operational intensity).
- **Triton `@jit` kernel / triton-atlas**: a kernel written in Python with Triton; triton-atlas is our backend that compiles it to Atlas machine code.
- **Route B**: runs a Triton kernel inside atlascc's own deploy. atlascc compiles the PyTorch model as usual; for one group of operations, the device program is swapped for the Triton kernel's program. Host code, inputs and reference stay atlascc's, so the arms differ in the virtual IR of the device program, the atlas-mlir pipeline that compiles it (unscheduled for atlascc's deploy, scheduled for ours) and route B's host packing.
- **Native**: atlascc's generator output for the same workload. The `-both` native kits are atlascc's generator output plus our two shared host fixes (A.5), which move native's whole run by 0.11%.
- **FireSim TL100**: FireSim runs the hardware design on an AWS FPGA. Our image is `penguin26_rpmu_tethered_tl100_frfcfs_f2`. It has a 228-counter performance monitor (PMU) the taped-out chip lacks, and the FPGA platform's DRAM timing. It is not silicon.
- **C_run (whole run)**: cycles the host counts around the whole deployment call (quantize, copies, launcher, device). Lower is better.
- **C_atlas (Atlas time)**: cycles the Atlas core reports as running (`core.run_cycles`). Host work outside Atlas is not in it. **Atlas time is the grade.**
- **Launch**: one start of the device program. A big matmul can be one launch or 64 small ones; per-launch host overhead is large here.
- **Tile**: one block of the output computed in one go (32x32 or larger).
- **Ratio convention**: "Nx fewer cycles" is native cycles divided by Triton cycles. Above 1 means the Triton kernel took fewer cycles.
- **Host fixes**: see Setup A.5. Fixes 1+2 and the row-copy packer remove overhead that route B itself added. They are **parity** with native and are not counted as a gain.

## End to end, and the handoff: where triton-atlas stops and atlas-mlir starts
*Outcome: triton-atlas hands atlas-mlir one text file of **Atlas virtual IR** (the `atlas.virtual_*` dialect: no registers, no timing). atlascc's own path hands atlas-mlir the same kind of file, from Merlin, and both use atlas-mlir at the same commit (`79fd101`). So the two arms differ in the virtual IR, the atlas-mlir pipeline (unscheduled for atlascc's deploy, scheduled for ours) and route B's host packing; the atlas-mlir commit is the same.*

Every box and arrow below was checked against the code by three independent reviews. Diagram A is atlascc as it is; diagram B is the same picture with our additions.

### Diagram A: atlascc end to end, as it is

Boxes are repos, left to right in run order, each with its own colour: atlas-torchao orange, atlascc blue, model2MLIR teal, atlas-mlir grey, Merlin pink, FireSim cyan. Red is the expected answer; amber is where results are measured. This is the **plain deploy** (`perf-matmul-native-tl100`). It gives the expected answer and the tuning inputs. Arm A, the default-lowering arm of D1 and D2, is this flow plus our shared host fixes (diagram B).

```mermaid
flowchart LR
  subgraph TAO["`**atlas-torchao**`"]
    EXP["export the PyTorch model<br>FP8 weights + scales, test input"]
  end
  subgraph CC["`**atlascc**`"]
    DEP["deploy: atlascc deploy, which calls<br>atlas-mlir's deploy() with atlascc's runner tools"]
  end
  subgraph M2M["`**model2MLIR**`"]
    FX["graph capture"]
  end
  subgraph AM["`**atlas-mlir**`"]
    CAP["capture<br>FP8 adapter, host/device split"]
    REF["reference evaluator, no device program<br>EXPECTED ANSWER: output_000.bin<br>its SHA-256 = expected hash"]
    APP["application generator<br>host C, device work per tile"]
    PIPE["lower-atlas-tile-to-virtual<br>reuse-atlas-immutable-weights<br>--atlas-compile-unscheduled"]
    EMIT["atlas-emit<br>168 words per tile"]
    RT["runtime<br>atlas_host_start / atlas_host_wait"]
    LINK["exact check, then link<br>chip.elf: 32 launches"]
  end
  subgraph MER["`**Merlin**`"]
    TILE["per-tile placement,<br>out-of-tree compile driver"]
  end
  subgraph FS["`**FireSim** · TL100, AWS FPGA`"]
    RUN["run chip.elf: cycles, PMU counters,<br>output hash"]
  end

  EXP --> DEP --> CAP
  CAP -- "uses" --> FX
  CAP --> REF
  CAP --> APP
  APP -- "per tile" --> TILE --> PIPE --> EMIT --> LINK
  APP --> LINK
  RT -. "compiled in" .-> LINK
  REF -. "expected output" .-> LINK
  LINK --> RUN
  REF -. "expected hash" .-> RUN

  style TAO fill:#fff7ed,stroke:#ea580c,stroke-width:3px,color:#111,font-size:16px
  style CC fill:#eff6ff,stroke:#2563eb,stroke-width:3px,color:#111,font-size:16px
  style M2M fill:#f0fdfa,stroke:#0d9488,stroke-width:3px,color:#111,font-size:16px
  style AM fill:#f8fafc,stroke:#475569,stroke-width:3px,color:#111,font-size:16px
  style MER fill:#fdf2f8,stroke:#db2777,stroke-width:3px,color:#111,font-size:16px
  style FS fill:#ecfeff,stroke:#0891b2,stroke-width:3px,color:#111,font-size:16px
  classDef plain fill:#ffffff,stroke:#64748b,color:#111;
  classDef ref fill:#fee2e2,stroke:#b91c1c,stroke-width:3px,color:#111;
  classDef measure fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#111;
  class EXP,DEP,FX,CAP,APP,PIPE,EMIT,RT,LINK,TILE plain;
  class REF ref;
  class RUN measure;
```

How to read it:
- **The expected answer.** atlas-mlir's reference evaluator computes the output bytes that atlascc's FP8/BF16 arithmetic must give for the test input. It runs on the deploy computer, without any compiled program. The bytes are saved as `output_000.bin`, and their SHA-256 is the expected hash. Before linking, the deploy's `exact` step checks a simulated run against it. On FireSim the chip hashes its own output and prints `ATLAS HASH`. A run passes only if that hash equals the expected hash and the log ends with `ATLAS COMPLETE`.
- **Per tile.** For each matmul layer the application generator has Merlin's out-of-tree compile build the tile with atlas-mlir's unscheduled pipeline. The host C then calls the runtime once per 32×32 output tile; for this matmul that is 2 × 16 = 32 launches. The host C also applies the per-channel scale (the epilogue).

### Diagram B: the same flow with the Triton route added

Repo colours are the same as in diagram A, plus triton-atlas and our overlay (purple) and penguin-perfmodel (green). Purple boxes with a thick border mark our additions. Inside triton-atlas, the dashed white box is upstream Triton's own front end (a dependency, not our code); the two inner purple boxes are our compiler passes and our Python backend (launcher and autotuning). The pass numbers are names: pass 5 runs before pass 4. **Orange arrows are the D3 autotune loop** (① compile → ② run on penguin-perfmodel → ③ score → ④ next config), run once per block config, 24 times. ⑤ The config with the fewest cycles is the winner. Only the winner's blocks go on to the FireSim build (D1). The loop never touches FireSim. Grey with a dashed border marks atlascc's per-tile path: our layer no longer uses it, other layers still do. Everything else is unchanged from diagram A. Amber marks where each deliverable measures.

```mermaid
flowchart LR
  subgraph TAO["`**atlas-torchao**`"]
    EXP["export the PyTorch model<br>FP8 weights + scales, test input"]
  end
  subgraph CC["`**atlascc**`"]
    DEP["deploy, twice more:<br>arm A: overlay, no region<br>arm B: overlay + ATLAS_TRITON_REGION"]
    PERF["atlascc perf<br>D2: roofline, streamed utilization, scorecard"]
  end
  subgraph M2M["`**model2MLIR**`"]
    FX["graph capture"]
  end
  subgraph TA["`**triton-atlas**`"]
    KER["hand-written<br>@triton.jit kernel"]
    subgraph TFE["`**upstream Triton 3.9** · front end, not ours`"]
      TTIR["@triton.jit → TTIR<br>inline, combine, unroll"]
    end
    subgraph TP["`**our passes** · triton-atlas-opt pipeline, in run order`"]
      P12["1 validate TTIR<br>2 normalize"]
      P3["3 compute → linalg"]
      P5["5 legalize dtypes<br>FP8 / BF16"]
      P4["4 legalize shapes<br>pack, fold, tile the grid"]
      P6["6 assign DRAM slots<br>2 KiB each"]
      P7["7 convert to<br>Atlas virtual IR"]
    end
    FIN["ttatlas-finalize-machine-handoff<br>drop our tags"]
    subgraph TPY["`**our Python backend** · compiler.py, driver.py`"]
      LCH["launcher npu.launch<br>penguin-perfmodel only"]
      TUNE["D3 AUTOTUNE LOOP · @triton.autotune<br>24 block configs, one pass each<br>keep byte-exact, errata-clean ones<br>pick fewest cycles"]
      WIN["sweep winner: blocks BM64 BN256 BK128<br>picked for the fused kernel"]
      MMB["headline build: matmul-only kernel<br>at those blocks, no new sweep<br>program.bin 1,732 words + manifest.json"]
    end
  end
  subgraph PM["`**penguin-perfmodel** · bb2d5cd`"]
    SIM["simulate Atlas,<br>count cycles"]
  end
  subgraph AM["`**atlas-mlir** · commit 79fd101, used by triton-atlas and by atlascc deploy`"]
    ACOMP["atlas-opt --atlas-compile<br>DMA, scheduling, registers"]
    AEMIT["atlas-emit<br>instruction words"]
    CAP["capture<br>FP8 adapter, host/device split"]
    REF["reference evaluator<br>EXPECTED ANSWER, recomputed:<br>byte-identical to the plain deploy"]
    APP["application generator"]
    PIPE["per-tile pipeline + atlas-emit<br>arm A; in arm B other layers only"]
    RT["runtime<br>atlas_host_start / atlas_host_wait"]
    LINK["exact check, then link<br>chip.elf per arm"]
  end
  subgraph OV["`**our overlay** · of atlas_mlir_native, not upstream`"]
    FIX["shared host fixes<br>in both arms"]
    SEL["route B: swap our layer's<br>device tile for the winner;<br>host epilogue stays atlascc's"]
    RBG["packer + launch loop<br>2 launches"]
  end
  subgraph MER["`**Merlin**`"]
    TILE["per-tile placement<br>arm A; in arm B other layers only"]
  end
  subgraph FS["`**FireSim** · TL100, AWS FPGA`"]
    RUN["D1: arm A vs arm B<br>D3 check: 2-3 configs per workload,<br>same order as penguin-perfmodel<br>pass only if hash = expected"]
  end

  KER --> TTIR -- "D3 loop ① compile this config" --> P12 --> P3 --> P5 --> P4 --> P6 --> P7 == "HANDOFF: kernel.virtual.mlir" ==> ACOMP --> FIN --> AEMIT --> LCH -- "D3 loop ② run" --> SIM
  SIM -. "D3 loop ③ cycles + output, byte check" .-> TUNE
  TUNE -. "D3 loop ④ next config, 24 in all" .-> TTIR
  TUNE -- "⑤ fewest cycles of 24" --> WIN
  EXP -. "weights, scales" .-> TUNE
  CAP -. "test input, plain deploy" .-> TUNE
  REF -. "expected answer, plain deploy" .-> TUNE
  EXP --> DEP --> CAP
  CAP -- "uses" --> FX
  CAP --> REF
  CAP --> APP
  KER -. "same code minus the scale" .-> MMB
  WIN --> MMB -- "ATLAS_TRITON_REGION" --> SEL
  APP -- "our layer, arm B" --> SEL --> RBG --> LINK
  APP -- "other layers; our layer in arm A" --> TILE --> PIPE --> LINK
  FIX -. "both arms" .-> LINK
  RT -. "compiled in" .-> LINK
  REF -. "expected output" .-> LINK
  LINK --> RUN
  REF -. "expected hash" .-> RUN
  RUN -- "cycle + PMU counter lines" --> PERF

  style TAO fill:#fff7ed,stroke:#ea580c,stroke-width:3px,color:#111,font-size:16px
  style CC fill:#eff6ff,stroke:#2563eb,stroke-width:3px,color:#111,font-size:16px
  style M2M fill:#f0fdfa,stroke:#0d9488,stroke-width:3px,color:#111,font-size:16px
  style TA fill:#faf5ff,stroke:#7e22ce,stroke-width:3px,color:#111,font-size:16px
  style TFE fill:#ffffff,stroke:#64748b,stroke-width:2px,stroke-dasharray:4 3,color:#111
  style TP fill:#f5f3ff,stroke:#7e22ce,stroke-width:2px,color:#111
  style TPY fill:#f5f3ff,stroke:#7e22ce,stroke-width:2px,color:#111
  style PM fill:#f0fdf4,stroke:#16a34a,stroke-width:3px,color:#111,font-size:16px
  style AM fill:#f8fafc,stroke:#475569,stroke-width:3px,color:#111,font-size:16px
  style OV fill:#faf5ff,stroke:#7e22ce,stroke-width:3px,color:#111,font-size:16px
  style MER fill:#fdf2f8,stroke:#db2777,stroke-width:3px,color:#111,font-size:16px
  style FS fill:#ecfeff,stroke:#0891b2,stroke-width:3px,color:#111,font-size:16px
  classDef plain fill:#ffffff,stroke:#64748b,color:#111;
  classDef ours fill:#e9d5ff,stroke:#7e22ce,stroke-width:3px,color:#111;
  classDef replaced fill:#f1f5f9,stroke:#94a3b8,stroke-dasharray:5 5,color:#555;
  classDef ref fill:#fee2e2,stroke:#b91c1c,stroke-width:3px,color:#111;
  classDef measure fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#111;
  class EXP,DEP,FX,ACOMP,AEMIT,SIM,CAP,APP,RT,LINK plain;
  linkStyle 1,2,3,4,5,6,7,8,9,10,11,12,13 stroke:#ea580c,stroke-width:3px;
  class KER,P12,P3,P5,P4,P6,P7,FIN,LCH,TUNE,WIN,MMB,FIX,SEL,RBG ours;
  class TTIR plain;
  class TILE,PIPE replaced;
  class REF ref;
  class RUN,PERF measure;
```

How to read it:
- **Three deploys.** The plain deploy (diagram A) gives the expected answer and the tuning inputs. Arm A and arm B both run with our overlay on `PYTHONPATH`, so they share the same host fixes. Arm A used tree `ov79both6`. Arm B used `ov79mmo`, a later tree of the same line. It adds a reference-evaluator fix, a row-copy slot packer (fewer host cycles than the element loop) for our kernel, multi-region support and relaxed matmul-only checks. None of these changes atlascc's host epilogue, which stays the same in both arms. Arm A leaves `ATLAS_TRITON_REGION` unset, and its device work is atlascc's own. Arm B sets it to the winner's folder. All three compute the same reference, `cadde7b3…`. Arm A is called plain atlascc on the slides. It was built through our overlay, so it carries the same host fixes as arm B. Those fixes change the native side by 0.11 % in whole-run cycles (plain native 34,929,309 vs arm A 34,967,127) and by 0.65 % in Atlas cycles (6,045,494 vs 6,006,046), suite N.
- **Same placement.** In the headline pair, our kernel does only the matmul. Route B swaps the device tile; atlascc's host code still applies the scale, the same as in arm A. Its blocks (BM64 BN256 BK128, MXU1) were not swept again: they are the 24-config sweep's winner for the fused kernel, reused as they are. A second variant also moves the scale onto Atlas: it swaps the whole qlinear at capture, 2,094 words, 88 slots. That variant changes where work runs, so its ratios carry ‡.
- **One atlas-mlir, two copies.** Our kernel compile (`--atlas-compile`, then our finalize, then `atlas-emit`) uses triton-atlas's own pin of atlas-mlir (`third_party/atlas-mlir`); the deploy steps use the copy that comes with atlascc. Both are commit `79fd101`, so the diagram draws one atlas-mlir box.
- **The handoff** is one file, `kernel.virtual.mlir`: one argument-free function of `atlas.virtual_*` ops (inputs from numbered 2 KiB DRAM slots, tile compute, outputs to slots), with our kernel manifest as `ttatlas.*` attributes. It carries no registers and no schedule. atlas-mlir does the rest. Our only step after the handoff is finalize, which strips our tags before `atlas-emit`.
- **Two launchers.** `npu.launch` (ours) runs the program on penguin-perfmodel during autotuning only. On FireSim the chip runs the generated host C; route B's part of it packs the slots and calls atlas-mlir's runtime, the same `atlas_host_start` / `atlas_host_wait` arm A uses. That is 2 launches instead of 32.
- **Pipelines differ.** Both arms use atlas-mlir `79fd101`, but our kernel goes through `--atlas-compile` (scheduled) and atlascc's tile through `--atlas-compile-unscheduled`. On penguin-perfmodel the scheduled pipeline is worth about 1.1-1.2× on each side. atlascc's tile takes 15,255 cycles unscheduled vs 13,695 scheduled; our fused kernel takes 237,902 vs 200,990. The headline matmul-only kernel takes 173,750 scheduled; its unscheduled count was not measured. On FireSim the pipeline moves each side by about 3% (suite U: atlascc's tile −2.8% scheduled, ours +2.9% unscheduled); with both scheduled the headline pair is 2.92× instead of 3.00× (atlascc's tile from suite U vs our matmul-only kernel from suite R, so across two suites), and the fused pair is 2.51× ‡ (section 1.3.1).

**Where each deliverable measures**

| Deliverable | Uses | Result on FireSim TL100 |
|---|---|---|
| D1: our hand-written kernel vs atlascc's default lowering, inside atlascc's flow | arm A (`7294b8bd…`, 32 launches) vs arm B (`517d1739…`, 2 launches); same host fixes, same epilogue on the host, same expected hash | Atlas cycles 6,006,046 vs 2,001,159 (3.00× fewer); whole run 34,967,127 vs 25,908,525 (1.35× fewer) |
| D2: roofline, utilization, scorecard | the same FireSim runs' cycle and PMU counter lines, scored by atlascc `perf` | see section 2.5 |
| D3: autotuning | the loop ranks all 24 configs and picks on penguin-perfmodel only; FireSim then ran 2-3 configs per workload | FireSim agreed with penguin-perfmodel on the order of every config we ran there: 2 on this matmul (default 32³, tuned), 2-3 on k_proj (default, tuned, looped) and 3 on 256×256×32 (default, no-flag, tuned). The full 24-config sweep was ranked only on penguin-perfmodel. penguin-perfmodel put the configs run on FireSim in the same order, but it did not predict Triton vs atlascc's default lowering: it had the 256² tuned kernel at 1.33× more Atlas cycles, while FireSim, which is limited by DRAM, measured 1.88× fewer (suite M) |

**The handoff point.** The last step on our side is pass 7, `convert-triton-to-atlas-virtual`. Its output is the file atlas-mlir reads: `npu.emit()` writes it to `kernel.virtual.mlir` and runs `atlas-opt kernel.virtual.mlir --allow-unregistered-dialect --atlas-compile` on it (section A.2.6). Nothing else crosses into atlas-mlir: no linalg, no TTIR, no register numbers, no schedule.

**What is in the handed-off file** (perf_kernels tuned kernel, 64×256×128 on MXU1; Triton cache entry `qlinear.atlas_virtual`, 435 lines):
- one argument-free `func.func @qlinear() -> !atlas.virtual_state`, with `atlas.input_dram_base` / `atlas.output_dram_base`;
- **88 `atlas.virtual_input_*`** ops, one per 2 KiB DRAM slot: 80 FP8 and 8 BF16; the split 16 activation (2 row tiles × 8 K tiles) + 64 weight (8 K tiles × 8 column tiles) + 8 scale tiles follows from the blocks and **16 `atlas.virtual_output_bf16`** ops;
- the compute as tile ops in program order, e.g. `atlas.virtual_mxu_load_weight` → `virtual_mxu_reset` / accumulate → `virtual_mxu_readout_bf16`, then VPU ops for the scale, all threaded on one state token;
- our metadata as attributes atlas-mlir ignores: the kernel manifest `ttatlas.kernel` (slot table: which kernel argument, offset, strides, block, valid region, dtypes; numerics options and rules) and `ttatlas.*` option tags (`matmul_unit = "mxu1"`, `add_rounding = "rne"`, ...). This is why atlas-opt needs `--allow-unregistered-dialect`.

**What atlas-mlir does with it** (all atlascc's code; section A.2.6): turns slot inputs and outputs into DMA, schedules, spills to on-chip memory, allocates registers, inserts DMA waits and fills branch delay slots, and verifies. Then our one small pass `ttatlas-finalize-machine-handoff` deletes our `ttatlas.*` tags (it refuses if anything non-Atlas remains), and `atlas-emit --program-json` prints the instruction words. For this kernel: **2,094 words**.

**What comes back and goes into atlascc's deploy:**
- `program.bin`: the 2,094 words, little-endian;
- `manifest.json`: our kernel manifest plus `"grid": [1,2,1]` (2 launches). Route B's host code reads it to pack the 88 input slots and unpack the 16 output slots.

**Who launches the kernel? Two different launchers, for two different jobs.** Compile and run are separate handoffs.
- **Compile time (always):** we hand atlas-mlir the virtual IR file, as above, and take back `program.bin`. atlas-mlir never launches anything; it only compiles.
- **Run time on penguin-perfmodel (autotuning only):** triton-atlas has its own launcher. `kernel[grid](...)` under `TRITON_ATLAS_TARGET=npu` goes to `driver.py` `launcher_cls` → `npu.launch(name, manifest, program, grid, args)`, which packs torch CPU tensors into the slot window, runs each grid cell on penguin-perfmodel and unpacks the result. It refuses a grid whose result depends on run order. This is what `do_bench` and `@triton.autotune` time.
- **Run time on FireSim (every presented number):** our launcher is **not** used. The chip runs atlascc's generated host C. Route B (our overlay of atlas-mlir's application generator, `atlas_mlir_native` as vendored in atlascc: changed `authored_application.py`, `authored_capture.py`, `mixed_authored.py`, `model_import.py`, `source_ops.py`, `static_quantize.py`, `reference_eval/export_io.py`, new `triton_region.py`, `bias_route.py`) changes that host C for the marked layers (single-kernel mode: the first matching qlinear group; multi-region mode: every qlinear whose shape has a kernel): it emits a packer that copies the host buffers into the 88 slots following `manifest.json`, then calls atlas-mlir's runtime launch functions `atlas_host_start` / `atlas_host_wait` (from atlas-mlir `runtime/atlas_host.c`, compiled into the capsule), the same ones native uses, once per grid cell (2 launches), then unpacks the 16 output slots. What our overlay emits is the packer `atlas_region_pack` (line 646) and the loop that calls the launch functions, `atlas_phase_1` (lines 749-780, start at 778, wait at 779). Native's tile call uses the same two functions (`atlas_tile_0`, `atlas_phase_1`, lines 496-537, 565-598).

**atlascc's own path, same layer.** atlas-mlir lowers Merlin's tile input to virtual IR (`func.func @forward`, 16 `virtual_input_fp8`, 1 `virtual_output_bf16`, 55 lines: one 32×32 output tile, K=256) and atlas-mlir compiles it to a 168-word program run 32 times. **atlascc does not use the same atlas-mlir pipeline as we do.** atlascc's deploy compiles the tile (model_executor → Merlin out-of-tree compile → `tools/compile.py`) with `convert-merlin-input-to-atlas-tile`, `lower-atlas-tile-to-virtual`, `reuse-atlas-immutable-weights`, then **`--atlas-compile-unscheduled`**, then `convert-atlas-to-llvm` and atlas-emit. atlas-mlir's header calls `--atlas-compile-unscheduled` "the native binding's qualification lowering": the same spilling, lowering and verifiers, but no boundary DMA scheduling, no virtual or stream scheduling; delays go in source order. Our kernels go through `--atlas-compile`, which adds the virtual scheduler and the stream scheduler. Both are atlas-mlir `79fd101`, neither is ours, but **the two device programs differ in block size, launch count and which atlas-mlir pipeline compiled them.** A same-pipeline control ran on FireSim (suite U, section 1.3.1): the scheduler moves Atlas time by about 3% on each side (atlascc's tile −2.8% scheduled; our fused kernel +2.9% unscheduled), so with both sides on the same pipeline the ratios are 2.92× (same placement, across two suites) and 2.51× ‡. penguin-perfmodel `bb2d5cd` had predicted a larger effect (native tile 15,255 → 13,695 cycles, our tuned kernel 237,902 → 200,990).

**So, what is ours and what is atlascc's for the Triton arm:**

| Step | Whose |
|---|---|
| Kernel source, block sizes, options, autotuning | ours |
| TTIR (Triton front end) | Triton (upstream) |
| Passes 1-7 → Atlas virtual IR + manifest | **ours (triton-atlas)** |
| ↓ handoff: `kernel.virtual.mlir` | |
| DMA, scheduling, spilling, registers, timing, encoding | **atlas-mlir `79fd101`**, same commit as atlascc; we use its `--atlas-compile` pipeline, atlascc's deploy uses `--atlas-compile-unscheduled` |
| Stripping our tags before encoding | ours (one pass) |
| Packing host buffers into slots, launching the grid, on FireSim | route B: host C emitted by our overlay of atlas-mlir's application generator, calling atlas-mlir's runtime launch functions (`atlas_host.c`) |
| Launching on penguin-perfmodel for autotuning | ours (triton-atlas launcher, `npu.launch`) |
| Export, reference, host quantize, link, gate, harness | atlascc |

# Setup in detail: into, through and out of triton-atlas

## A.1 What differs between the two arms, and what does not

Every comparison has two arms. **Native** is atlascc's flow (the `-both` kits add our two shared host fixes, A.5): it quantizes a PyTorch model, splits it into host and device parts, and compiles each linear layer into many small 32x32 device programs. **Triton** is the same flow with one change: for the chosen layer, a hand-written Triton kernel compiled by triton-atlas replaces atlascc's device programs and its host launch code.

Different:
- the device program for the chosen layer: block size, DRAM reads, how the K sum is chained;
- the number of launches: Triton uses one launch per grid cell of a few big blocks; native uses one per 32x32 output tile;
- the host code that packs operands for the device (route B's packer vs atlascc's own; see A.5);
- the atlas-mlir pipeline that compiles the device program: atlascc's deploy uses `--atlas-compile-unscheduled`, ours `--atlas-compile`.

Identical:
- the PyTorch model, the export and the quantized weights (FP8 codes and exponents);
- the host-side activation quantize, the FP8 codes fed to the kernel, and the rest of atlascc's graph;
- the atlas-mlir commit, `79fd101`, but not the pipeline run from it (A.2.7);
- the check: the same EXACT gate against atlascc's reference, the same one-byte-flip negative, the same reference sha256;
- the board image and harness: TL100 FireSim, same UART, same PMU readout (A.6).

## A.2 The Triton kernel, step by step through triton-atlas

Version used: `ucb-ee194-tapeout/triton-atlas` `main` at `d799bbd`. Some kits were built at `b31fbf6` (A.2.8). The fused 256×256×32 tuned program (`l256-triton-tuned*`, 1,524,533 Atlas cycles) is older: built at `53180ad` (atlas-mlir `79fd101`) [relayed: G3 regenerated md5 `414449a9` there; G2].

### A.2.1 The input: a `@triton.jit` function

The kernels are plain Triton. Example, the K32 group kernel ``kernels/k32/k32_region.py``:

```python
@triton.jit
def k32_group(X, W, Scale, Bias, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    r = tl.arange(0, M)[:, None]; k = tl.arange(0, K); c = tl.arange(0, N)
    x = tl.load(X + r * K + k[None, :])            # FP8 codes, [M,K]
    w = tl.load(W + c[None, :] * K + k[:, None])   # FP8 codes, [N,K] read as [K,N]
    s = tl.load(Scale + c);  b = tl.load(Bias + c)
    y = tl.dot(x, w, input_precision='ieee').to(tl.bfloat16) * s[None, :] + b[None, :]
    tl.store(Out + r * N + c[None, :], tl.maximum(y, 0.0).to(tl.bfloat16))
```

- **What it computes:** `relu(bf16(x_codes @ w_codes^T) * scale + bias)`, the same as atlascc's "qlinear + bias + ReLU".
- **Operands are FP8 codes already.** x and w are `float8_e4m3fn` (E4M3, 8-bit float). The kernel does not quantize; the codes come from atlascc's host quantizer, so both arms see the same bytes. On-device quantize is not used because our `quantize_fp8` program (`dot_bf16_operands="quantize_fp8"`), compiled by atlas-mlir `8ee175c`, contains an MXU0 FP8 pop, and atlascc's link refuses such words (A.4 step 5).
- **Block sizes are `tl.constexpr`** (compile-time constants): `M, N, K` here, `BM, BN, BK` in the tuned kernels. The tuner sweeps powers of two that divide N and K.
- **Grid:** `tl.program_id(0)` picks the column block a program computes (`c = pid * BN + tl.arange(0, BN)`) ``kernels/k256/k256_mm.py``. The grid size is written into `manifest.json` by the build script (`man["grid"] = [G, 1, 1]`), not by the compiler.
- **Compile options** (`AtlasOptions`; source: triton-atlas@d799bbd python/triton_atlas_backend/compiler.py:238-296). Set per launch (`kernel[grid](..., option=value)`) or inside `triton.Config`:

| Option | Default | What it does |
|---|---|---|
| `matmul_unit` | `"mxu1"` | which matrix unit runs the dot. Our `mxu0` programs were never exact against atlascc's reference in the autotune report (19,625 of 20,800 elements differ on the 65-row k_proj; penguin-perfmodel only, our programs, not a hardware fact), so only `mxu1` rows are used |
| `add_rounding` | `"rne"` | rounding of the BF16 add after the dot: round-to-nearest-even or truncate. `rne` costs 1.3 to 1.7x more cycles |
| `bias_on_mxu` | `True` | add a column bias with one extra MXU1 instruction instead of a 59-op VPU add; same bits as the exact add; only with `mxu1` + `rne` (triton-atlas PR #31, `d799bbd`; compiler.py:265-271) |
| `fold_bias_into_dot` | `False` | fold a separate bias add into the dot accumulator; changes numerics, so off (compiler.py:259-264) |
| `keep_k_loop` | `False` | keep a K chain as a run-time loop in the Atlas program instead of unrolling it; same bits as unrolling (compiler.py:272-277) |
| `dot_bf16_operands` / `dot_fp8_scales` | `"refuse"` / `()` | quantize BF16 dot operands to FP8 on the device, with power-of-two scales per dot. Not used by the measured kits (compiler.py:286-288) |
| `exp_clamp`, `f32_arithmetic` | `True`, `"bf16"` | numerics switches for exp and f32 element-wise work |
| `dram_base`, `layout`, `precision_policy` | `0x90000000`, `"row_major"`, `"fp8-bf16-v1"` | where the slot windows sit in DRAM, layout and precision policy (compiler.py:293-296) |

- **How `triton.Config` passes them.** Triton hands extra launch keywords to the backend's `parse_options`. The backend keeps only names it knows, drops `None`, and records which names the user set (`numerics_explicit`) (compiler.py:331-341). So `triton.Config({"BM": 64, "BN": 64, "BK": 64, "matmul_unit": "mxu1"})` sets block sizes and the compile option with no backend change.
- The options reach the passes as module attributes named `ttatlas.<option>`, set in `make_atlas_virtual` (compiler.py:398-424).

### A.2.2 The TTIR stage (`make_ttir`)

TTIR is Triton's own IR, the form the Triton frontend produces from Python. `make_ttir` runs `add_atlas_ttir_cleanup_pipeline` (built in `lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp:53-62`) with these passes in order:
1. inliner;
2. `TritonRewriteTensorDescriptorToPointer` (Atlas has no tensor-descriptor hardware);
3. canonicalize;
4. `TritonCombineOps`;
5. `TritonReorderBroadcast`;
6. CSE;
7. `SymbolDCE`;
8. `TritonLoopUnroll` (only loops with an unroll attribute).

This follows the NVIDIA and AMD Triton backends pass for pass (compiler.py:5). The measured kernels are plain Triton, not Gluon [inferred from the kernel sources].

### A.2.3 Our passes 1 to 7 (`make_atlas_virtual`)

Runs the C++ pipeline `buildTritonToAtlasVirtualPipeline` (`Pipeline.cpp:35-49`). "linalg" is MLIR's tensor-algebra dialect. "Tile" means one 32x32 block.

**Actual run order:** 1, 2, cleanup, 3, **5**, cleanup, **4a**, cleanup, 4b, cleanup, 4c, cleanup, 4d, cleanup, 6, 7. Pass 5 runs before pass 4 (the numbers kept their old names) (`Pipeline.cpp:35-46`). "Cleanup" is canonicalize + CSE. None runs after pass 6, because cleanup would merge equal constants and keep one slot for them, and pass 7 needs its matmul and pack ops in order (`Pipeline.cpp:13-16`).

| # | Pass (flag) | What it does | IR in -> out | Source (under `lib/Conversion/TritonToAtlasVirtual/`) |
|---|---|---|---|---|
| 1 | `ttatlas-validate-ttir` | Gate. Refuses any op or dtype no later pass can lower, naming the op, reason and source line. Stops at the first refusal | TTIR -> same | `ValidateTTIR/ValidateTTIR.cpp` |
| 2 | `ttatlas-normalize` | Puts TTIR in the forms later passes expect. Each `tt.dot` accumulator is zero, a bias, or the previous dot of the same K chain. With `fold_bias_into_dot` folds a bias add into the accumulator; otherwise, with `bias_on_mxu`, tags the scale-multiply and bias-add after a chain with `ttatlas.bias_route`. Unrolled K-loop dots get `ttatlas.k_chain`. Removes constant-trip `scf.for` loops, `tt.clampf`, `arith.negf` | TTIR -> TTIR with tags | `Normalize/Normalize.cpp` |
| 3 | `convert-triton-compute-to-linalg` | `tt.dot` becomes `linalg.fill` zero + `linalg.matmul`; `tt.trans` becomes `linalg.transpose`; `tt.reduce` becomes `linalg.reduce`; element-wise ops go through MLIR's `convert-elementwise-to-linalg`; broadcasts become `linalg.broadcast`. Loads, stores, pointers stay TTIR. MLIR's tiling then produces the tiles in pass 4 | TTIR compute -> linalg | `ConvertTritonComputeToLinalg/ConvertTritonComputeToLinalg.cpp` |
| 5 | `ttatlas-legalize-dtypes` | Retypes to the dtypes Atlas has: matmul inputs FP8 E4M3, other compute and accumulators BF16. Loads and stores keep the host's pointer types. f32 sources are refused | linalg host dtypes -> FP8/BF16 | `LegalizeDtypes/LegalizeDtypes.cpp` |
| 4a | `ttatlas-pack-blocks` | Packs every linalg op into 32x32 blocks with upstream `linalg::pack` (matmul B comes out packed transposed). Clamps padding lanes before a BF16 row reduction. K padding of a contraction is zero | untiled -> packed linalg | `LegalizeShapes/PackBlocks.cpp` |
| 4b | `ttatlas-fold-pack-pairs` | Folds every `unpack -> pack` pair with the same layout; leaves one pack per load and one unpack per store | packed -> fewer packs | `LegalizeShapes/FoldPackPairs.cpp` |
| 4c | `ttatlas-tile-grid` | Tiles the block grid by 1 on every grid dimension above 1 (a contraction's K included, which chains the K steps through the accumulator), then fully unrolls every `scf.for`. Each op ends as one 32x32 tile | packed -> one op per tile | `LegalizeShapes/TileGrid.cpp` |
| 4d | `linalg-fold-unit-extent-dims` | Upstream MLIR; folds size-1 dimensions | tile ops -> tile ops | upstream MLIR, `Pipeline.cpp:31` |
| 6 | `ttatlas-assign-slots` | Gives each tile a load reads or a store writes its DRAM **slot** (`#ttatlas.slot`), one per tile in row-major grid order. Offset and strides come from pointer math, valid region from the mask, `other` from a masked load's constant. Refuses what one slot cannot describe (a pointer that is not a kernel argument plus constants, a non-constant or negative stride, a mask that is not one rectangle, overlapping stores, a load of an earlier store, FP8 stores). The only pass that numbers slots | tile ops -> with slot tags | `AssignSlots/AssignSlots.cpp` |
| 7 | `convert-triton-to-atlas-virtual` | Converts to **Atlas virtual IR**: each 32x32 linalg op becomes `atlas.virtual_*` ops. `tt.func` becomes an argument-free `func.func` with `virtual_start`, one `virtual_input_*` / `virtual_output_bf16` per slot, all threaded on a state token. Writes the kernel manifest (`ttatlas.kernel`, schema v6) and the DRAM bases. With `keep_k_loop`, a K chain of input tiles becomes a run-time loop of `cf` blocks | tile ops -> virtual IR | `ConvertTritonToAtlasVirtual/ConvertTritonToAtlasVirtual.cpp` (+ `Emitter.cpp`, `KLoops.cpp`, `KernelMetadata.cpp`) |

`ttatlas-verify-contract` is **not in the pipeline**: it is a checker the tests run after pass N so a hand-written fixture meets pass N's output rules. Pass 8 (`verify-atlas-virtual-stream`) belongs to atlas-mlir, which runs it later. On a pass refusal, `make_atlas_virtual` raises `AtlasUnsupportedError` carrying every refusal (op, location, reason, numerics rule id) (compiler.py:157-169, 429-436). (source: triton-atlas@d799bbd)

### A.2.4 What "Atlas virtual IR" is

atlas-mlir's `atlas.virtual_*` dialect: a program with no register numbers and no timing. Each value is a virtual tile (a 32x32 BF16 or FP8 block), each op is an MXU or VPU step, and order is carried by a state token. atlas-mlir then does scheduling, allocation and timing (A.2.6) (source: atlas-mlir@79fd101 docs/compiler-pipeline.md:124-125). Here the virtual module holds one `func.func` with no arguments; the host's buffers appear only as numbered slots.

### A.2.5 What the kernel manifest records (`ttatlas.kernel`, schema v6)

A JSON string on the function. `compiler.py` validates it against `python/triton_atlas_backend/schemas/ttatlas.kernel.v6.schema.json` (JSON Schema 2020-12, no extra keys), checks that slot indices are dense and sorted, that the output DRAM base equals `input base + number of inputs x 2048`, and that windows stay below 4 GiB (compiler.py:36-49). It copies the manifest into Triton's metadata key `ttatlas_kernel`, and checks that the manifest's numerics options equal the options the user gave (compiler.py:52-62, 83-88). (source: triton-atlas@d799bbd)

Top-level fields (all required):
- `version` (6), `name`;
- `dram_base`: `{input, output}`;
- `inputs`, `outputs`: arrays of slots (output role is always `output_bf16`);
- `numerics`: `options` (value and whether the user set it), `rules` (one record per numerics rule id and TTIR op site: `id`, `site`, `count`, `loc`, `status`, `authority`, `flags` such as `differs_torch` and `differs_atlascc`, `bound`), `options_changed`, `type_changes`.

A **memory slot** has: `index, kind="memory", arg, role, offset, row_stride, col_stride, block, valid, offset_pid, valid_pid, other, vector_layout, transposed, host_dtype, tile_dtype`; optional `companion` and `k`.
- `arg`: which kernel argument it reads or writes; `offset`, `row_stride`, `col_stride`: where the tile starts in the host buffer and how it steps;
- `block` and `valid`: `[lo_row, lo_col, hi_row, hi_col]` in tile-local coordinates; `valid` is the part inside the tensor;
- `offset_pid`, `valid_pid`: coefficients of program ids x, y, z in `offset` and `valid`. This is how one slot table covers a whole grid;
- `other`: fill value for masked-out lanes; `vector_layout` (`none`, `rows`, `cols`); `transposed`;
- `host_dtype` (`bf16, e8m0, f32, f8E4M3FN`), `tile_dtype` (`bf16, f8E4M3FN`);
- `role` for inputs is one of `activation_fp8, weight_fp8_nk, weight_fp8_kn, bias_bf16, mask_bf16, constant_bf16, scale_bf16, bias_pieces_fp8, scale_shifted_bf16, bias_shift_bf16, bias_unshift_bf16, constant_fp8`.

A **constant slot** (`kind="constant"`) has `index, role, block, valid, pattern` (1,024 values), `vector_layout, transposed, host_dtype, tile_dtype`, and no kernel argument.

Not in the manifest as the compiler emits it: the **expected hash** (it comes from atlascc's reference, A.6) and the **grid** (added to `manifest.json` by the build script). The schema has no output-hash property (source: the schema; we searched its property list).

Byte layout the host packer follows (source: triton-atlas@d799bbd python/triton_atlas_backend/boundary.py, lines 1-140): slots are 2,048 bytes apart (`SLOT_BYTES = 2048`); FP8 tiles are row-major (1,024 bytes); BF16 tiles use atlas-mlir's split-half order (2,048 bytes): element (row, col) at byte `(col // 16) * 1024 + (row * 16 + col % 16) * 2`. Slot i sits at `base + i * 2048`.

### A.2.6 The atlas-mlir steps (`npu.py`), then `program.bin` and `manifest.json`

Run under `TRITON_ATLAS_TARGET=npu`, as the `atlas_program` stage (compiler.py:447-458). `npu.emit()` runs three tools on the virtual IR text in a scratch folder (`kernel.virtual.mlir`, `kernel.machine.mlir`, `kernel.emit.mlir`, `kernel.program.json`) (source: triton-atlas@d799bbd python/triton_atlas_backend/npu.py:47-73):

1. **Virtual to machine IR.** `atlas-opt kernel.virtual.mlir --allow-unregistered-dialect --atlas-compile -o kernel.machine.mlir`. The first flag is needed because atlas-opt does not know the `ttatlas` dialect. `--atlas-compile` is one registered pipeline, `buildAtlasCompilePipeline` (source: atlas-mlir@79fd101 lib/AtlasPipeline.cpp; docs/compiler-pipeline.md:24-28):
   - **Verify:** spill live MXU state to tiles (`spill-atlas-mxu-state`), verify the virtual stream;
   - **Schedule:** turn boundary tiles into explicit DMA (`lower-atlas-virtual-boundary-to-dma`), reorder each block (`schedule-atlas-virtual`), verify;
   - **Spill:** recover register pressure through VMEM, the on-chip memory (`spill-atlas-virtual`), verify, lower pack relayout loops, reschedule, spill again, verify;
   - **Lower:** `lower-atlas-virtual-to-machine` allocates physical registers and produces untimed machine IR; branches have no delay slots yet;
   - **Time:** insert DMA waits (`atlas.dma_wait`) before each instruction that needs a transfer done, verify, then `schedule-atlas-stream` reorders each block, **fills branch delay slots** and adds `atlas.delay` ops; a mandatory finalizer re-verifies encoded words, timing and generated-schedule contracts.
   - Delay slots: the word after a branch or jump is its delay slot; the emitted program marks it with `delay_slot_for_word_index` (docs/compiler-pipeline.md:255-270). Which instructions may fill a slot is in the scheduler source [not checked].
2. **Finalize handoff.** `triton-atlas-opt kernel.machine.mlir --ttatlas-finalize-machine-handoff -o kernel.emit.mlir`. Requires a verified, timed Atlas program, then deletes our `ttatlas.*` module tags (layout, dram_base, keep_k_loop, precision_policy, numerics tags), because atlas-mlir does not know them. Errors if any non-Atlas op or other `ttatlas.` attribute remains (source: triton-atlas@d799bbd lib/Dialect/TTAtlas/Transforms/FinalizeMachineHandoff.cpp).
3. **Emit instruction words.** `atlas-emit --program-json kernel.emit.mlir` prints `atlas.physical_program.v1` JSON: `selected_rtl_revision`, `entry_word_index = 0`, `pc_unit = "instruction_word"`, `word_endianness = "little"`, `word_count`, timing fields, and per instruction `word_index`, `word_u32`, `word_hex`, `operation`, typed `fields`, `control`.

Then:
- `make_atlas_program` returns that JSON as text, so Triton caches it with the kernel (compiler.py:442-445).
- **`program.bin`** is the words concatenated little-endian: `b"".join(row["word_u32"].to_bytes(4, "little") for row in program["instructions"])` (`npu.words`, npu.py:99-101).
- **`manifest.json`** is `kern.metadata.ttatlas_kernel` written with `json.dumps(..., indent=1, sort_keys=True)`; for a grid it also gets `"grid": [G,1,1]`.
- The same program JSON runs on **penguin-perfmodel** (`ucb-ee194-tapeout/penguin-perfmodel@bb2d5cd`, `npu-model-rs`, built with `--features rtl-numerics`) for the cycle counts the autotuner uses: `program.bin` plus a `dram.bin` window, `--max-cycles 100000000`, a guard of 1,024 bytes on both sides of the slot windows, and a refusal if the run does not halt cleanly (npu.py:76-135). An optional `--interlocked` flag stalls a DMA load's issue instead of stopping on the VMEM bank hazard (npu.py:114-117).

### A.2.7 Which atlas-mlir commit does this, and is it atlascc's?

- triton-atlas `main` `d799bbd` pins `third_party/atlas-mlir` at **`79fd101890e4d47c1e5e4494817149d27b4e0f20`** (commit `53180ad` "pin atlas-mlir 79fd101") (source: `git ls-tree` and `git log`).
- atlascc `ac46752` pins `sources/atlas-mlir` at the same `79fd101890e4d47c1e5e4494817149d27b4e0f20` (source: `git submodule status`).
- **Same commit, distance 0.** Before `53180ad`, triton-atlas pinned `8ee175c8614b`, an ancestor of `79fd101`, 63 commits behind (command: `git log --oneline 8ee175c..79fd101 | wc -l`). Earlier autotune runs used the older pin; their programs were rebuilt on `79fd101` before the TL100 kits.
- Early runs on the `penguin26_f2` image used an older stack (atlascc `113e38a`, atlas-mlir `59b2a93`, 14 commits behind `79fd101`). All TL100 results use atlascc `ac46752` + atlas-mlir `79fd101`.
- **Would the gate catch a mismatch?** None exists now. If they differed [inferred]:
  - at publish, `checked_image` decodes and re-encodes every word against atlascc's own ISA description and checks forbidden instructions and instruction-memory size;
  - at link, `_device_errata_check` refuses any FP8 matrix-pop word (`word & 0xfc00007f == 0x0c000077`) with "MXU FP8 pop refused. It can emit NaN near the saturation limit" (source: atlas-mlir@79fd101 python/atlas_mlir/deployment_link.py:1024-1029);
  - the EXACT gate compares real output bytes, so a wrong program shows as MISMATCH.
  - Nothing compares the commit hashes of the two atlas-mlir builds [not checked beyond the route B overlay and `deployment_link.py`].

### A.2.8 Which triton-atlas commit built each program

- The perf-matmul autotuned image (BM 64, BN 256, BK 128, 2 programs): from a 24-config search on `d799bbd`.
- The `79fd101` candidate set (K32, k_proj, 256x256 default and tuned): built from a tree equal to `b31fbf6`; every program's md5 equals its `candidate.json`.
- Bias-on-MXU kernels: `d799bbd` (PR #31).
- Kernel build scripts: `k32_region.py`, `k32_mm.py`, `k256_mm.py` ``kernels/``. The perf-matmul autotuned kernel source ``kernels/perf-matmul-tuned/kernel_source_tune.py``; the sweep script ``kernels/autotune-79fd101/kernel_source_tune.py` (sweep configs: `kernels/autotune-79fd101/sweep-*.json`)`.

## A.3 atlascc's native path for the same op

Chain: atlas-torchao -> model2MLIR -> Merlin -> atlas-mlir -> Baremetal-IDE (source: ucb-bar/atlascc@ac46752 README.md). Commands: `atlascc deploy EXPORT -o OUT`, then `atlascc run OUT [--simulate]`.

1. **Quantize and export (atlas-torchao `eea3fae`).** Turns the PyTorch model into an FP8 export: weights as `uint8` E4M3 codes with one power-of-two exponent per 32 output channels over all K (`weight_codes`, `weight_scale_exp`); activations get a static per-tensor exponent; every file's sha256 is recorded and a changed file is refused. K32 recipe: `atlas_v1_awq_tile_static`. The deploy keeps the original archive for the independent reference.
2. **FX graph.** Each linear is `atlas.quantize_act` + `atlas.qlinear`; attention is `atlas.qk_matmul` / `atlas.pv_matmul`. Everything else is plain torch ops (ReLU stays `aten.relu`).
3. **model2MLIR capture (`2893209d5`).** Captures the FX graph into an MLIR bundle, keeping the `atlas.*` ops typed; an unknown op would become an opaque call and be refused.
4. **Merlin (`fb6ddf93c`) host/device split.** In `atlascc deploy` the split is fixed by atlas-mlir's authored route: device = `atlas.qlinear`, `qconv2d`, `qk_matmul`, `pv_matmul`; every other op (ReLU, softmax, norms, casts) runs on the host. Merlin's `lower` is called once per contraction chain inside atlas-mlir's `publish_application`. (source: atlas-mlir `65c8d22`, and the device-op set again at `79fd101` in the route B overlay; the `lower` call was not re-read at `79fd101`)
5. **atlas-mlir lowers `atlas::qlinear` into per-32x32-tile device programs.** For each contraction chain it builds a small bundle of FP8 tiles, runs Merlin's `lower` and the out-of-tree compile: `tile.mlir -> virtual.mlir -> optimized.mlir -> machine.mlir -> llvm.mlir`, `program.bin`, `abi.json` (address, size, order and layout of each operand). Before publishing, the driver decodes and re-encodes every word against the design's ISA, checks forbidden instructions and compares MXU reset and continuation counts with the input tile graph. These are the same back-end passes as A.2.6, run on a tile chain [inferred; `AtlasTileToVirtual.cpp` emits per tile `virtual_mxu_load_weight`, reset or `load_acc_bf16`+`accumulate`, then `readout_bf16`].
6. **Host C codegen.** atlas-mlir generates the host C: the activation quantize (`atlas_phase_0`), then `_linear` loops `for row in 0..M step 32`, `for col in 0..N step 32`, calls one `atlas_tile_<i>` per K segment, and on the host applies the epilogue in float: `scale = 2^(s_x + s_w[channel])`, `result = bf16(bf16(acc * scale) + bias)` (source: atlas-mlir@79fd101 python/atlas_mlir_native/authored_application.py:293-345). So native launches the device once per (row tile, column tile): 32 launches for the 64x512 perf matmul, 64 for the 256x256 linear, 30 for the 65-row k_proj. ReLU is a separate host phase (`atlas_phase_2`).
7. **Link and package (Baremetal-IDE `076e2db`).** Deploy stages: admit, build, measure, reference, objects, bind, **EXACT gate with its negative input**, link, package. The host C and device images link into one RISC-V ELF, `chip.elf`, placed in DDR at `0x80000000` by default. The final ELF is checked: it refuses `fence.i`, `vfmv.f.s`, and an FP-register write followed by an FP load of the same register (Shuttle core bugs) (source: atlas-mlir@79fd101 docs/deployment.md). The link also runs `_device_errata_check` (A.2.7). The kit holds `chip.elf`, `SHA256SUMS`, `memory-plan.json`, `loader-manifest.json`, `binding.json`.
8. **Run harness.** Prints `ATLAS STATUS <rc> CYCLES <n>` (host `rdcycle` span around `merlin_deployment_run()`), then (on counter builds) the PMU lines, then the output hashes, then `ATLAS COMPLETE` (source: ucb-bar/atlascc feat/atlas-perf@8c7b151 src/atlascc/perf/pmu.py:1-12).

## A.4 Route B: how a Triton kernel goes into atlascc's deploy

Route B is a local overlay on atlascc's installed `atlas_mlir_native` package (not pushed upstream). The base overlay `route-b-79.diff` (765 lines) adds `triton_region.py` and edits `authored_application.py`, `authored_capture.py`, `mixed_authored.py`, `model_import.py`, `source_ops.py` ``overlays/route-b-79.diff``. Opt-in: with the variable unset nothing runs, and the K32 `chip.elf` is byte-identical to atlascc's (md5 `dc6e9dc4...`).

1. **Select at capture.** `ATLAS_TRITON_REGION=<dir with program.bin + manifest.json>`. `triton_region.select()` rewrites the saved FX graph: it finds the first `atlas::qlinear` whose only user is `aten.relu` (four host arguments x, w, scale, bias) and replaces the pair with one `atlas::triton_region` op taking qlinear's five operands plus the kernel's sha256 as a literal, and rewrites the adapter receipt and output spec. If the manifest has only two inputs (x, w) it is "matmul-only" mode: `select` leaves the graph alone and only the typed qlinear's device tile is swapped. The new op's eager body is the group it replaces, so reference and gate still evaluate the original math.
2. **Typed op.** `TritonRegionOp` in `source_ops.py` reuses the contraction verifier; `mixed_authored.py` adds it to the device-operation set.
3. **Publish checks** (`authored_application.py`, `_triton_tile` / `_triton_check`):
   - manifest version 5 (the schema 6 overlay accepts 5 and 6 ``overlays/route-b-v6.diff``);
   - slots must be memory slots numbered 0..n-1, FP8 or BF16, host dtype equal to tile dtype, vector slots only for scale and bias, outputs BF16;
   - the kernel's `dram_base` must equal the deployment's `input_base`, output base = input base + inputs x 2,048;
   - slots must fit the tile ABI (128 input slots at this stack; kits needing 182 or 151 were refused) and the image must be whole words within instruction memory;
   - `checked_image` re-decodes and re-encodes the words (ISA, forbidden instructions, DMA ring, MXU counts);
   - the **grid**: from `manifest.json "grid"`, else `candidate.json`, else `(ceil(n/32), ceil(m/32), 1)`. The overlay evaluates every grid cell, then **verifies** that the output slots write every result element exactly once and every input slot reads inside its host buffer. DDR placement only.
4. **The launcher (generated C in `capsule_combined.c`).**
   - A **slot table** from the manifest (offset, row/col stride, `offset_pid[3]`, `valid_pid[4][3]`, `other`, block, valid, layout fields).
   - A generic **slot packer** `atlas_region_pack`: per slot, evaluate offset and valid for this program id, gather elements from the host buffer with both strides, fill the rest of `block` with `other` (0 if none), zero outside the block, then lay out bytes (FP8 row-major; BF16 split-half; transposed slots transposed; vector slots as repeated lanes).
   - The **grid loop**: for every cell `(px, py, pz)` (x fastest), pack the input slots into the DMA window, run the image, unpack the output slot. Cells run one after another.
   - The host builds the BF16 scale `2^(s_x + s_w[c])`, which becomes a slot input.
   - Matmul-only with a grid: on the first tile call the launcher runs the whole grid into a host cache, and atlascc's per-tile calls copy out of it, so atlascc's own epilogue stays.
5. **Link-time errata check.** The same `_device_errata_check` runs on the Triton image; an image with an FP8 pop is refused (the measured kits load FP8 codes and contain 0 FP8-pop words).
6. **Gate and ELF.** atlascc's EXACT gate, the negative, `SHA256SUMS` and the ELF checks all run unchanged; the output is `chip.elf`.

**What stays atlascc's:** the export, capture and reference; the host activation quantize; Merlin's placement and the host/device split; the deploy stages and the gate; the link, ELF checks and packaging; the harness and run.
**Known limits of the overlay:** only the first matching qlinear -> ReLU is selected (or the first no-bias qlinear in matmul-only mode); reads need an unchanged DDR placement; at most 128 input slots per tile program.

## A.5 Host-side variants

Every Triton row uses one of these. The device program is the same inside each pair; only host code differs (we checked "device programs identical to the unfixed twins" by md5).

| Variant | What it changes | Why |
|---|---|---|
| **Stock** | Nothing. Native is atlascc's host code; route B is the base overlay with its generic slot packer | Baseline |
| **Fixes 1+2 (route B parity)** | **Fix 1:** a full FP8 32x32 slot whose strides compose to a plain copy takes a `memcpy` path (a self-check compares it with the generic packer on random data); full output tiles copy back with 64 row `memcpy`s. **Fix 2:** scale and bias vector tiles are built by a row-replication loop, and constant bias tiles are prebuilt at publish into read-only data, outside the timed run ``overlays/route-b-79-fix.diff`` | Native packs each operand with one 1 KiB `memcpy`; route B's generic packer did a memset, a fill and a 1,024-iteration gather per slot (about 34k instructions per slot), and expanded scale and bias to 32x32 tiles on the host. At K32, pre-device packing was 3,979 instructions (native) vs 127,604 (matmul-only) and 180,525 (fused). This is route B's own overhead, so removing it only brings route B back to native's level: **parity, not counted as a gain** |
| **Shared host fixes ("both")** | On top of fixes 1+2, two fixes applied to **both** arms: (a) the instruction-memory image load moves to `merlin_deployment_bind`, outside the timed run (single-image kits); (b) the host FP8 quantize (`atlas_phase_0`) uses a 4,864-byte table over 19 exponents for BF16 input with a fixed exponent, with inf, NaN, saturation and zero handled separately; publish checks the table against the generic arithmetic for all 65,536 inputs ``overlays/route-b-79-both.diff`` | They help native as much as route B. K32 timed host instructions: native 110,780 -> 82,023; route B matmul-only 79,790; fused 46,686 [measured with Spike instruction counts, not FPGA]. These are candidate upstream changes for atlascc |
| **Row-copy packer (suite P)** | Route B's packer copies rows the way atlascc's own `atlas_panel` does (32 row `memcpy`s per panel) instead of the element loop, for slots whose row stride is not 32 ``overlays/route-b-dlm.diff`` | Fix 1's fast path needs a contiguous 1 KiB run, so it did not fire when the row stride is not 32 (perf matmul at 256, k_proj at 960). Native's `atlas_panel` (native kit `capsule_combined.c:461-468`) costs about 1.8k instructions per panel vs about 34k per slot for the generic packer. **Parity with native, not counted as a gain** |

## A.6 The gate and the measurement on FireSim TL100

**Gate (runs in `atlascc deploy`, before any board run):**
- **Positive: EXACT.** The generated host C runs natively on the build machine, each Atlas launch runs in npu_model (the functional model), and outputs must match, byte for byte, the exported model evaluated independently from its atlas-torchao archive.
- **Negative: one-byte MISMATCH.** The checker flips bit 7 of the first byte of a selected input whose low seven bits are nonzero. If that reaches no declared output, one retry flips the sign of the first nonzero element instead. The run must then report MISMATCH and the flip must influence an output ("negative byte flip did not influence a declared output" is an error) (source: atlas-mlir@79fd101 python/atlas_mlir/deployment_gate.py:441-460). This proves the gate can fail.
- **Reference sha256 equal to native's.** For each workload the Triton kit's reference hash equals the native TL100 kit's, which equals the candidate's `expected_sha256`. Examples: K32 `6a7ebc75...`, 65-row k_proj `b608c6e4...`, 256x256 `af671835...`, perf matmul `cadde7b3...`. So identical output is a gate result, not a claim.
- Also checked per kit: `chip.elf` md5, `SHA256SUMS`, `binding.json` names `firesim-atlas-tl100` and the AFI, status PACKAGED, and the Triton program md5 equals `candidate.json`.

**Board.** FireSim image `penguin26_rpmu_tethered_tl100_frfcfs_f2`, AFI `agfi-01801609946571cda`: Shuttle + Saturn + Atlas with a **228-counter tile PMU** the taped-out chip does not have; FPGA, not silicon, with the FPGA platform's DRAM timing (source: ucb-bar/atlascc feat/atlas-perf@8c7b151 docs/perf/PLATFORMS.md). UART 115200 baud, divisor 4339. Earlier suites used `+max-cycles=2000000000 +fesvr-step-size=128`; the atlascc team's runner sets no cycle cap. One F2 instance per suite, after a pre-flight check (no other users' jobs, names and limits).

**What the harness prints** (parsed by atlascc `perf` `parse_uart`, regexes at `pmu.py:26-33`):
- `ATLAS STATUS <rc> CYCLES <n>`: `<rc>` 0 is success; `<n>` is `C_run`;
- `ATLAS PMU <counter> <value>`: one line per counter; 228 on TL100;
- `ATLAS HASH <name> <role> <64 hex>`: sha256 of each output;
- `ATLAS COMPLETE`.
A run **passes** when status is 0, COMPLETE is seen, 228 counters are present, and the HASH equals the expected one. We re-parsed every UART log this way ``logs/``.

**Definitions.**
- **`C_run`**: the host `rdcycle` span around `merlin_deployment_run()`; whole run, host and device (`perf` calls it `cycles` / `C_run`, pmu.py:5-9).
- **`C_atlas`**: `core.run_cycles`, the PMU count of cycles Atlas execution is enabled. `C_run - C_atlas` is host time plus any gap (docs/perf/METRICS.md: `atlas_enabled = C_atlas / C_run`).
- The PMU is cleared and enabled just before that span and disabled just after. Some counters advance only while Atlas runs; all DMA and IMEM events advance whenever the PMU is enabled (pmu.py:5-12).
- Counters used: `core.run_cycles`, `core.dma_fence_stall`, `dma.*.bytes_completed` (DRAM bytes), `mxu1` compute cycles, MREG/VMEM bank counters.

**Checks on the numbers.**
- Our native K32 reproduces atlascc's published run within 0.6% (C_run 316,495 vs 314,635; Atlas enabled 16.49% vs 16.59%).
- Run-to-run noise was 0 cycles on this image: a repeat of one kit on a second F2 instance matched exactly (one kit only).
- What this cannot show: silicon timing. TL100's DRAM timing is the FPGA platform's, and penguin-perfmodel's DMA timing does not reproduce it (penguin-perfmodel's 11.8% gain for K=2048 shrank to 3.5% on FireSim).

## A.7 Where autotuning enters

Stock `@triton.autotune(configs=[triton.Config({...})], key=[...])` works on triton-atlas `main` through the driver's benchmarker, which runs the kernel once on penguin-perfmodel and returns its **cycles** (do not pass `warmup`, `rep` or `use_cuda_graph`; those switch to wall-clock) (source: triton-atlas@d799bbd python/triton_atlas_backend/driver.py:72-75, 123-133). It ranks configs by penguin-perfmodel cycles and picks the lowest. Tunable: constexpr block sizes (up to 3x spread) and the compile options in A.2.1.
- Limits at the time: a config the compiler refuses (`AtlasUnsupportedError`) or penguin-perfmodel stops (`VmemBank(2) taken`) aborted the whole tune (fixed by PR #24); configs over the 2,048-word instruction memory fail; penguin-perfmodel is stricter than the chip on the VMEM bank conflict, so interlocked cycles are an upper bound.
- "Autotuned" means the fastest config that is exact (byte-equal to atlascc's executed output) and passes the errata mask (no FP8 pop). Picks: 256x256x32 -> 256x128x32; 65-row k_proj -> 64x64x64 (122 input slots); perf matmul -> 64x256x128 (2 launches; 200,990 penguin-perfmodel cycles vs 488,576 for default 32x32x32) [penguin-perfmodel only].
- **The winner is fixed in the kit.** The tune runs offline on penguin-perfmodel. The chosen config's `program.bin` + `manifest.json` become the kit's device image. FireSim runs only that image; nothing is tuned on the board.

## A.8 The whole flow, both arms

```
                    SAME FOR BOTH ARMS
   PyTorch model --> atlas-torchao (FP8 codes + E8M0 exponents) --> FX graph (atlas.quantize_act, atlas.qlinear, aten.relu)
                                         |
                    model2MLIR capture --> Merlin (host/device split fixed by atlas-mlir's authored route)
                                         |
             +---------------------------+-----------------------------+
             | NATIVE arm                                              | TRITON arm (route B, ATLAS_TRITON_REGION)
 atlas.qlinear (+ host ReLU)                              @triton.jit kernel (FP8 codes in, BF16 out; BM/BN/BK constexpr;
   |                                                      compile options via triton.Config; tuned offline on penguin-perfmodel)
   | atlas-mlir _compile per K32 chain                       |  make_ttir (inline, desc->ptr, canon, combine, bcast, CSE, DCE, unroll)
   | (Merlin lower + out-of-tree compile)                    |  passes 1,2,3,5,4a-4d,6,7 (+ cleanup) -> Atlas virtual IR + manifest v6
   |                                                         |  atlas-opt --atlas-compile (schedule, spill, allocate, DMA waits, delays)
   |                                                         |  triton-atlas-opt --ttatlas-finalize-machine-handoff
   |                                                         |  atlas-emit --program-json -> program.bin + manifest.json (+ grid)
   |                                                         |  FX: first qlinear->relu replaced by atlas::triton_region(sha256)
   v                                                         v
 one 32x32 tile program per K segment                    one program, grid of big blocks; slot table from manifest
 host C: quantize, then per (32,32) tile:                host C: quantize, then per grid cell: slot packer -> DMA window
   launch, host scale/bias epilogue, host ReLU             -> launch -> unpack (host ReLU only in matmul-only mode)
             |                                                         |
             +---------------------------+-----------------------------+
                                         |
                    SAME FOR BOTH ARMS
   publish checks (checked_image, slots, grid) -> EXACT gate (npu_model) + one-byte negative MISMATCH
   -> link (_device_errata_check, ELF checks) -> chip.elf + SHA256SUMS
   -> FireSim TL100 (AFI agfi-01801609946571cda): ATLAS STATUS / PMU x228 / HASH / COMPLETE
   -> atlascc perf parse_uart: C_run, C_atlas, counters; HASH must equal native's reference sha256
```

# Deliverable 1: a hand-tuned Triton kernel inside atlascc's flow, same output

**Headline (suite R, 2026-12-04).** With the scale on the host like atlascc's default lowering (same placement), the autotuned Triton kernel takes **3.00× fewer Atlas cycles** on atlascc's `perf_kernels:matmul` (native `7294b8bd` 6,006,046 vs Triton matmul-only `517d1739` 2,001,159; 2 launches vs 32; identical output hash; suite R) and **1.35× fewer whole-run cycles** at the same placement (34,967,127 vs 25,908,525). Running the scale on Atlas as well costs 16 % more Atlas cycles, giving 2.58× ‡ (native `7294b8bd` vs Triton `2dacdf0b`, suite P). atlascc's default lowering uses untuned 32×32 tiles and the unscheduled pipeline; ours is autotuned and uses the scheduled pipeline. With both sides on the scheduled pipeline the same-placement ratio is **2.92×** (suite U: atlascc's tile 5,835,971 vs 2,001,159), so the pipeline explains about 3% of the 3.00× (section 1.3.1). Single run per kit; the suite R repeats (r1) of native-both and of the row-copy fused kit equal their originals to the cycle, and address-shifted builds for the spread are queued (suite T).

**Outcome.** On atlascc's own `perf_kernels:matmul` (x[1,64,256] @ W[256,512], `ucb-bar/atlascc feat/atlas-perf@8c7b151 examples/perf/perf_kernels.py`), with the same host fixes and the same host packing method on both sides, the autotuned Triton kernel uses **2.58x fewer Atlas cycles ‡ and 3.18x fewer whole-run cycles ‡, with 2 launches against 32 and an identical output hash** (native `7294b8bd` vs Triton `2dacdf0b`; both include the epilogue moving from host to Atlas; at the same placement, suite R, they are 3.00x and 1.35x) [measured on FireSim, suites N and P]. The same kernel at default 32x32x32 blocks takes more Atlas cycles than atlascc's default lowering (0.92x ‡, suite N); the tuned blocks take 2.81x fewer Atlas cycles and 2.59x fewer whole-run cycles than the default blocks of that kernel (same packer, same suite N), so the gain is the autotuned blocks. atlascc's default lowering uses untuned 32x32 tiles and the unscheduled pipeline. Atlas time is the grade; the whole-run gain comes from the launch count [inferred].

## 1.0 How a gain is counted
- **Grade 1: Atlas time, identical output.** The two sides differ in the compiled device program, in the atlas-mlir pipeline that compiled it (unscheduled for atlascc's deploy, scheduled for ours) and, for the whole run, in route B's host packing. The gain is explained by stack features: large blocks reload operands less (fewer DRAM bytes), the autotuner picks the block. Running the scale, bias and ReLU on the VPU is **not** a reason for the gain: it adds Atlas time.
- **Moving work between host and device is not a gain.** Our kernels run the epilogue (scale, and bias/ReLU where present) on Atlas; atlascc's partitioner put it on the host for these layers, although its stack can place such ops on the device. That is a placement choice, and it costs Atlas time: at K=32, same 32³ block, 1 launch each, same host, matmul-only (host epilogue) uses 51,792 Atlas cycles and fused (device epilogue) 105,863 (2.04×, suite M). The Atlas-time gain holds although our side carries this extra work; it comes from larger blocks and fewer launches, which these runs do not separate.
- **Whole-run ratios that include a placement difference are labelled.** perf_kernels 3.18x and k_proj 1.42x include blocking, launch count and the epilogue leaving the host; only the first two are Triton's. The same-placement run (matmul-only Triton, scale kept on atlascc's host) ran in suite R: 3.00x fewer Atlas cycles and 1.35x fewer whole-run cycles. Address-shifted builds of the headline kits, for the spread, are queued.
- **Grade 2: launch count.** One Triton program grid covers the layer (2 launches at 64x256x512); atlascc launches once per 32x32 tile (32). Paying per-launch host setup fewer times is ours.
- **Host fixes 1+2 and the row-copy packer are not counted as a gain.** They remove overhead that route B itself added, and are applied so that both arms pack operands the same way. A whole-run comparison is either "same host fixes on both sides" or route B without fixes against stock native (suite I; 256² 1.42x ‡).

## 1.0.1 Each gain, one by one
Rule: each claimed gain names one cause and a comparison that changes only that cause, on Atlas time (C_atlas), with an identical output hash. All numbers are FireSim TL100. One run per row; one repeat measured 0 cycles of spread (256² tuned, suites L and M); suite R's matmul-only kit ran once (r2/r3 cancelled), and the suite R r1 repeats of native-both and of the row-copy fused kit equal their originals to the cycle; spread will come from address-shifted builds (suite T, queued). Ratio = native (or default) cycles / Triton (or tuned) cycles. ‡ = the Triton kernel does work on Atlas (VPU busy > 0) that atlascc's default lowering does on the host.

| # | Gain | Cause | Isolating comparison | Result |
|---|---|---|---|---|
| W1 | Autotuned blocks | Larger blocks: each operand is loaded from DRAM fewer times, and the grid needs fewer launches (the two come together and are not separated in these runs) | Triton default 32³ blocks vs Triton autotuned blocks; same compiler, same placement (‡ in both), same host | perf_kernels:matmul 6,519,583 → 2,322,320 = **2.81×** (suite N; DRAM bytes read 589,824 → 196,608). 256×256×32: 6,490,411 → 1,524,533 = **4.26×** (suite L); 6,409,444 → 1,523,455 = 4.21× (suite M, same host). k_proj 65×960×320: 17,948,599 → 12,175,154 = **1.47×** (suite I) |
| W2 | The autotuner finds those blocks | `@triton.autotune` ranks 24 configs (MXU1) on penguin-perfmodel (penguin-perfmodel only), output byte-checked | penguin-perfmodel's pick deployed on FireSim | perf_kernels pick 64×256×128 on MXU1: 200,990 vs 488,576 penguin-perfmodel cycles for default blocks (2.43× on penguin-perfmodel); FireSim gives 2.81×, the same order. FireSim's order matched penguin-perfmodel's for the 2–4 configs per workload run on FireSim; the full 24-config ranking is being checked on FireSim (suite Y), so penguin-perfmodel's pick is not yet confirmed as FireSim's fastest of the 24 |
| W3 | Fewer Atlas cycles than atlascc's default lowering at the same placement | Triton's block choice plus 1 launch vs 64 | Triton matmul-only (epilogue stays on atlascc's host, VPU busy 0 both) vs atlascc native, same host fixes both sides | 256×256×32: 2,867,130 → 1,166,977 = **2.46×** (suite M). This matmul-only kernel is 1 launch, not the 2-launch autotuned 256×128×32. **perf_kernels:matmul, autotuned 64×256×128 blocks, scale on the host like atlascc: 6,006,046 → 2,001,159 = 3.00×** (native `7294b8bd` vs Triton matmul-only `517d1739`, suite R, 2 launches vs 32, DMA read 524,288 → 163,840 B, VPU 0 both, hash cadde7b3…); pipelines differ (unscheduled for atlascc's default lowering, scheduled for ours); with both scheduled it is 2.92× (suite U, section 1.3.1), so the pipeline explains about 3% and atlascc's default lowering uses untuned 32×32 tiles |
| W4 | Fewer Atlas cycles even while carrying extra device work ‡ | W1 + W5 outweigh the epilogue we added | Triton fused (scale, bias on Atlas) vs native (epilogue on host), same host | perf_kernels 6,006,046 → 2,323,737 = **2.58×** (native `7294b8bd` vs Triton `2dacdf0b`, suite P; same untuned-vs-autotuned and unscheduled-vs-scheduled differences as W3); 256² 2,867,130 → 1,523,455 = 1.88× (suite M); k_proj 1.48× (suite M); s512 decoder layer, 7 linears, 1.34× (suite Q) |
| W5 | Fewer launches | One program grid covers the layer | Launch counts in the same runs | perf_kernels 32 → 2 (device launches; the gate manifest's 32 counts host tile calls); 256² 64 → 2; k_proj 30 → 10; s512 layer 164 → 72. Not separated from W1 on Atlas time; on the whole run it is mixed with placement (see 1.0) |

Whole run, stated as measured with attribution. Host time = C_run − C_atlas.
- perf_kernels:matmul, same host fixes both sides (native `7294b8bd` from suite N, Triton `2dacdf0b` from suite P): whole run 34,967,127 → 10,982,584 = **3.18× ‡**; Atlas 6,006,046 → 2,323,737 = 2.58× (W1 + W5, net of the epilogue cost, ‡); host 28,961,081 → 8,658,847 = 3.34×: fewer launches, plus the epilogue moved off the host (‡), not separated. Suite R's matmul-only run (same placement) has a whole run of 25,908,525 cycles vs native 34,967,127 = 1.35× at the same placement (native `7294b8bd` vs Triton `517d1739`) (both run the epilogue on the host). Every op runs on the same side in both kits; the host sides differ only in how route B feeds the layer: 2 × (pack, launch, unpack into a cache), then 32 cached 2 KiB tile copies, vs native's 32 × (pack, launch, unpack); atlascc's epilogue runs 32 times on both sides. The extra cache copies are ours and count against us. So 1.35× is the whole-run effect of the Triton program plus route B's way of feeding it (host time 23.9 M vs native 29.0 M; fused 8.66 M). Of the fused kit's 3.18× whole run, the same-placement part is 1.35×; the rest is the epilogue leaving the host.
- Other same-host whole runs, all ‡: 256² 2.43× (suite M, 23,478,913 → 9,648,081); s512 decoder layer 1.29× (suite Q); k_proj 1.42× (native suite M, Triton suite P). 256² 1.42× ‡ (suite I) is stock atlascc vs route B without host fixes.
- penguin-perfmodel vs FireSim at equal tiling: penguin-perfmodel 3,150 vs 3,270 cycles per tile (1.04×, penguin-perfmodel only); FireSim 0.97× (suite M). Both within 4 %: a tie.
- Extra DRAM bytes: the tuned program reads 96 KiB per launch = 16 KiB x + 64 KiB w + 16 KiB of scale tiles (8 bf16 inputs in its IR); Triton default blocks read 2 KiB more per launch than native, one scale tile.

Measurement limits (from an independent audit of the methodology, each item re-checked against the run data):
- **Ties.** The same device program in a different host build moves C_atlas by up to 5 % (tuned kernels only 0.06–0.31 %: perf_kernels 0.31 %, k_proj 0.11 %, 256² 0.10 %). So K32 0.97×, TinyLlama k/v 1.04×, down 1.03× and k_proj default 1.00× are ties, not small gains or losses.
- **One-sided tuning.** atlascc's default lowering uses fixed 32×32 tiles and is not tuned; our kernel is hand-written and autotuned over 24 configs on MXU1 (BM {32,64} × BN {32,64,128,256} × BK {32,64,128}; the script can add MXU0 for 48, none of whose configs is exact in our penguin-perfmodel byte check (penguin-perfmodel only, our programs); the presented run used `UNITS=mxu1`, `COMMANDS.md:106`). Every tuned ratio says so. atlascc's deploy has no tile or launch option to tune: `atlascc deploy` takes only EXPORT, -o, --jtag and --allow-host-vector (`cli.py:33-36`); `TileABI.derive` raises unless (m,n,k) is 32³ (`atlas_mlir_native/tile_abi.py:53-66`); launches are one 32×32 output tile each (`authored_application.py:303-340`). Reuse and launch-grouping options exist only in internal provider/resident tools that deploy never selects (`options.py:23-25`); we found no Atlas FP8 tiling option in Merlin. So no atlascc-tuned baseline can be built from deploy.
- **Compiler pipeline differs.** Our kernels are compiled with atlas-mlir's `--atlas-compile` (with its schedulers); atlascc's deploy uses `--atlas-compile-unscheduled` (section 0.2). W1 (Triton default vs tuned) uses one pipeline on both sides and is clean on this axis; W3, W4 and the equal-tiling ties also differ in pipeline. **On FireSim (suite U, section 1.3.1) the pipeline moves each side by about 3%:** atlascc's tile takes 2.8% fewer Atlas cycles scheduled, and ours 2.9% more unscheduled. With both sides scheduled the same-placement ratio is 2.92×, and with both unscheduled the fused ratio is 2.51× ‡. penguin-perfmodel overestimated the effect; its numbers were: the scheduler saves 1.11× on native's tile (15,255 → 13,695 cycles per launch), 1.18× on our tuned kernel (237,902 → 200,990) and 1.12× on our default blocks (548,000 → 488,576). With the same pipeline on both sides penguin-perfmodel still gives ours 2.18× fewer cycles (scheduled) and 2.05× (unscheduled), so the scheduler is a small part of the gain; block size and launches carry the rest. FireSim kits for both directions (native tile scheduled `88edcc44…`, our kernel unscheduled `e7a60c7b…`) are gated and waiting for a run.
- **Same matrix unit on both sides.** Every native kit compared here uses MXU1, as do our Triton kernels: unit = 1 on every `atlas.mxu_push`/matmul/pop in the native kits' `compiled/oot/tile-*/compiled/machine.mlir` (perf_kernels matmul 17 ops, k_proj m65 61, s512 decoder layer 130, full-width decoder layer 365). The MXU is not a difference in any pair. atlascc's own resident runs (R1–R4) used MXU0, which matters only when comparing our resident utilization with their published numbers.
- **Workload names.** Our TinyLlama-named exports use bias=True (real TinyLlama linears have none); k/v 2048→256 is the real shape, "down 32×5632×256" is an N=256 slice of the real 5632→2048.
- **Values check.** One input vector per kit; the negative test (changed input gives MISMATCH) ran in the offline gate, not on F2. The second-input (`in2`) kits are built and queued in suite T; this label stays until they run.
- **Failed run.** The native `pmulaunch` run (kit `00bf27b7…`, per-launch PMU) FAILED: "simulation timed out after 2000000001 cycles", 1,049 of 7,296 log lines, because of printing over the UART; the runner's log (`suiteRa.log:34`) records rc=0 for it, which we have asked the FireSim AWS session about. Both Triton `pmulaunch` logs have STATUS 0 and hash `cadde7b3…`. No number here uses these runs. A no-cap rerun of the native one now exists (`notes/firesim/research/logs/2026-12-04-roofline-tl100-perfmatmul-native-both-pmulaunch-nocap-tl100.uartlog`: STATUS 0, COMPLETE;; hash exact, its 32 launches sum to 5,987,827, the whole-run Atlas time; section 1.3.1).
- **Host parity.** Native rebuilt under each later overlay (ov79dlm, ov79mmo, ov79pmu off) is `cmp`-identical to the native kit's chip.elf.
- **Roofline counts.** Fixed: the scorecard shows efficiency over both windows (kernel scope over C_atlas, application scope over C_run), busy over both C_run and C_atlas, and counts x as FP8 codes (212,992 compulsory bytes) for the perf_kernels rows (section 2.5).

Not gains (stated so nobody counts them):
- **Equal tiling ties.** When Triton uses atlascc's tile shape and placement, the device program costs about the same (the two still differ in pipeline, scheduled vs unscheduled, section 0.2): K=32 0.97× (suite M, 50,333 vs 51,792, VPU 0 both); TinyLlama K=2048 1.04× (suite L); K=5632 1.03× (suite M, 27,488,069 vs 26,567,955, VPU 0 both). So the gain is not "Triton code takes fewer cycles per tile"; it is the choice of block.
- **Placement costs us.** Putting the epilogue on Atlas adds Atlas time: K32, same block and launch count, matmul-only 51,792 vs fused 105,863 Atlas cycles (2.04×, suite M; suite L agrees, 51,964 vs 106,793). At the headline shape the cost is smaller: perf_kernels fused 2,323,737 vs matmul-only 2,001,159 Atlas cycles, +16.1 % (32 VPU commands, 2,080 VPU-active cycles, plus 32 KiB of scale tiles read; suite R). So the fused 2.58× is conservative; at the same placement it is 3.00×.
- **Host fixes 1 and 2** remove overhead route B added; parity only.
- **Default blocks take more Atlas cycles:** perf_kernels 0.92× ‡, 256² 0.45×, K=32 0.48× (suites M/N). These Triton kernels also carry the epilogue on Atlas (‡). At K=32 the same block without the epilogue is 0.97×, so most of that gap is placement. Triton without tuning is not a gain. k_proj default blocks tie at 1.00× (suite M, ‡).
- **Bias on MXU1** costs 11 % more Atlas time than bias on the VPU (1,692,271 vs 1,524,533, same 256×128×32 block, suite M). The 1,524,533 program is not a `d799bbd` build: it is the earlier autotune kernel bm256-bn128-bk32-mxu1 built at triton-atlas `53180ad` (same atlas-mlir pin `79fd101`; regenerated there to the same md5 `414449a9`), with the scale, exact BF16 bias add and ReLU on Atlas (1,672 vloads, 1,824 VPU ops vs 32 matmuls), so its Atlas time is mostly that epilogue (‡). The 11 % therefore spans two compiler builds as well as the bias placement.
- **Softmax** 0.51× Atlas time is against a different reference; not like-for-like, kept out of gains.
- **Whole-run ratios** (3.18×, 1.42×, 1.29×) mix W1, W5 and a placement difference; they are shown labelled, not as a gain. 256² matmul-only at the same placement is **0.88× whole run** (26,783,350 vs 23,478,913, suite M): both sides run the epilogue on the host; route B's matmul-only launcher stages the output through two extra 128 KiB copies, and their rows sit 4 bytes off 8-byte alignment, so `memcpy` copies byte by byte (about 1.31 M of the 1.36 M extra host instructions); the input packer is not the cause, since its fast path fires for all 16 input slots [ran: Spike trace of each kit's own host code, 2026-12-04, after the talk; this corrects an earlier inferred cause, the element-loop packer].

## 1.1 Question
What does a hand-tuned Triton kernel, compiled by triton-atlas and placed inside atlascc's own flow, give on the FPGA for one layer, with output identical to atlascc's?

## 1.2 Method
1. atlascc deploys the workload natively (the reference run). The `-both` native kits are atlascc's generator output plus our two shared host fixes (A.5).
2. Route B swaps the device program for the Triton kernel's program in the same deploy (atlascc `ac46752`, atlas-mlir `79fd101`, Merlin `fb6ddf93c`, plus the route B overlay).
3. Each kit passes the gate: positive EXACT, one-byte-corrupted run MISMATCH, reference sha256 equal to native's.
4. We run the kits on TL100 and re-parse each UART log with atlascc `perf` `parse_uart`: status 0, COMPLETE, 228 counters, hash equal.
5. Sanity check: native K32 reproduces atlascc's published run (316,495 vs 314,635 cycles, +0.6%).

## 1.2.1 The headline kernel: hand-written code, autotuned block sizes
**Outcome.** The Triton kernel behind the 2.58× ‡ result (3.00× at the same placement) is written by hand. Autotuning chose only its block sizes and matmul unit. The same kernel at the default 32×32×32 blocks takes more Atlas cycles than atlascc's default lowering (0.92× ‡), and the tuned blocks take 2.81× fewer Atlas cycles than the default blocks of the same kernel (same packer, same suite N), so the gain is the tuned blocks.

The code (from `kernels/perf-matmul-tuned/kernel_source_tune.py`, shown without the `HAS_BIAS`/`RELU` branches, which `perf_kernels:matmul` does not use):

```python
@triton.jit
def qlinear(X, W, S, Y, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)          # this program's output rows
    n = tl.program_id(1) * BN + tl.arange(0, BN)          # this program's output columns
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):                            # walk K one block at a time
        a = tl.load(X + m[:, None] * K + (k0 + k)[None, :])   # FP8 activation codes
        b = tl.load(W + n[:, None] * K + (k0 + k)[None, :])   # FP8 weight codes, [N][K]
        acc = tl.dot(a, tl.trans(b), acc)                 # Atlas MXU
    y = acc.to(tl.bfloat16) * tl.load(S + n)[None, :]     # per-column power-of-two scale, on the VPU
    tl.store(Y + m[:, None] * N + n[None, :], y)
```

**Who decided what.**

| Part | Decided by | What |
|---|---|---|
| Tiling into BM×BN output blocks, the loop over K, the FP8 dot | hand-written | the kernel above |
| The scale step on Atlas (`acc.to(bf16) * scale[n]`) | hand-written, written to match atlascc's rounding: bf16 readout times 2^e, then a round-to-nearest-even bias add | atlascc does this step on the host |
| BM, BN, BK and `matmul_unit` | autotuned | BM in (32, 64), BN in (32, 64, 128, 256), BK in (32, 64, 128), unit mxu1 in the presented run (`UNITS=mxu1`): 24 configs; the script's default also tries mxu0 (48 configs), but none of our MXU0 programs was exact in the penguin-perfmodel byte check (penguin-perfmodel only, our programs) |

**How the tuning ran**:
1. Each config is compiled through triton-atlas and run once on penguin-perfmodel. Its output is compared byte for byte with atlascc's reference output (`kit/reference/output_000.bin`). Each config's program is also checked against the errata rule atlascc's linker applies: no FP8 pop from an MXU.
2. Only configs that are exact, run on plain penguin-perfmodel and pass the errata check go to stock `@triton.autotune(configs=[...], key=["M", "N", "K"])`. It ranks them by penguin-perfmodel cycles.
3. Pick: **BM64 BN256 BK128**. That is 2 programs, 200,990 penguin-perfmodel cycles, against 488,576 for the default 32³ (one program per 32×32 output tile).
4. FireSim TL100 then measured, with the same host fixes on both sides: the tuned kernel with the row-copy packer (suite P) 2.58× Atlas time ‡ / 3.18× whole run ‡ against atlascc's default lowering (suite N), which uses untuned 32×32 tiles and the unscheduled pipeline; the default 32³ blocks (suite N) 0.92× Atlas time ‡. Tuned vs default blocks of the same Triton kernel (suite N, same packer): 2.81× Atlas time, 2.59× whole run.

**Why the tuned blocks help** (section 2.5): a 64×256 block reads each activation row once per 256 columns instead of once per 32, so fewer DRAM bytes move. Atlas spends about 99 % of its time waiting on DMA. Two launches instead of 32 also cut host setup.

**Reproduce.** `kernels/perf-matmul-tuned/kernel_source_tune.py`, commands in `COMMANDS.md` there. A rebuild from this folder gives tuned `program.bin` md5 `ba6e1a1d…` and the default to `91f35918…`. The chip ELFs match the ones that ran on F2, and each number names the ELF that backs it: native `7294b8bd…` (suite N, the baseline for every perf_kernels ratio); Triton fused with the row-copy packer `2dacdf0b…` (suite P: 2.58× Atlas time ‡, 3.18× whole run ‡); Triton fused with the original packer `a01af1e8…` (suite N: 2.59× Atlas time ‡, 2.10× whole run ‡); Triton matmul-only `517d1739…` (suite R: 3.00× fewer Atlas cycles, 1.35× fewer whole-run cycles, both at the same placement). The kits and their logs are in the bundle, with a `kits.tsv` row for each. To build just the winner without re-tuning: `CONFIG=bm64-bn256-bk128-mxu1 ... python kernel_source_tune.py perf-matmul OUT` (COMMANDS.md section 4); it reproduces `program.bin` md5 `ba6e1a1d…` in about 8 s (default `CONFIG=bm32-bn32-bk32-mxu1` gives `91f35918…`), output exact.

## 1.2.2 What was marked to use the kernel, and atlascc's own path for the same layer
**Outcome.** One environment variable marks the layer. In `perf_kernels:matmul` the only linear, one `atlas::qlinear` node in the exported graph, is swapped at capture for an `atlas::triton_region` node that names our kernel by its sha256. atlascc's default path runs that layer as 32 launches of one 168-word 32×32 tile program, with the scale applied on the host. Ours is 2 launches of one 2,094-word program that computes 64×256 outputs and applies the scale on Atlas. Everything else in the deploy is atlascc's.

**How the layer is marked.**
1. The workload: `perf_kernels:matmul`, `x[1,64,256] @ W[256,512]`, exported by atlascc's own exporter. Exporter deviation: `nn.Linear(bias=False)` with row-group scaling, because the bare Parameter did not export. The exported FX graph has one `atlas.quantize_act` + `atlas.qlinear` and nothing else on the device.
2. The deploy runs with `ATLAS_TRITON_REGION=<folder>`. The folder holds the kernel's `program.bin` and `manifest.json` (`kernels/perf-matmul-tuned/`). With the variable unset, the same overlay builds native, byte-identical: `chip.elf` md5 `7294b8bd…` both ways.
3. At capture, `triton_region.select()` (overlay `ov79both6`, `atlas_mlir_native/triton_region.py:62-104`) counts the kernel manifest's host arguments.
   - Three (x, w, scale) means "qlinear alone, no bias". Four means "qlinear + its ReLU".
   - It takes the **first** `atlas::qlinear` that fits and replaces it with `atlas::triton_region(x_codes, x_exp, w_codes, w_exp, bias=None, kernel=<sha256>, relu=False, "bfloat16", "atlas_e4m3")`.
   - It rewrites the graph's output spec and atlascc's adapter receipt in the same step.
   - The swapped node's eager body is still atlascc's qlinear, so atlascc's reference and its EXACT gate check the original math.
   - The kernel's sha256 is `498e994b…`. The same value is in the kit's `application/tiles/0/triton-kernel.json`.
4. Limit: the rule picks the first matching qlinear. Choosing a layer by name exists only in the decoder-layer overlays (`ov79dl`, `ov79dlm`), which select per site id.

**The two paths for this layer, from the shipped suite N kits**:

| | atlascc default lowering (native-both) | tuned Triton kernel (triton-b-both) |
|---|---|---|
| Device program | `tiles/0/program.bin`, 672 B = 168 words: one 32×32 output tile, all 8 K steps of 32 | 8,376 B = 2,094 words: one 64×256 output block, K in 2 steps of 128 |
| Launches per run | 32 (`deployment.json` `launches_per_invocation`) = 2 row tiles × 16 column tiles | 2 = grid (1, 2, 1) |
| Inputs per launch | 16 slots × 1 KiB = 16 KiB (8 activation + 8 weight panels) | 88 slots: 16 activation + 64 weight 32×32 panels + 8 scale vectors, 96 KiB |
| Output per launch | 2 KiB (one 32×32 BF16 tile) | 32 KiB (sixteen 32×32 BF16 tiles) |
| Scale `2^(s_x+s_w[c])` | on the host, per element, after each tile | on Atlas (VPU); the host builds the 512-entry scale table once |
| Generated host C | `handoff/capsule_combined.c:496-537` (`atlas_tile_0`), `:565-598` (`atlas_phase_1`) | `handoff/capsule_combined.c:646` (`atlas_region_pack`), `:738-780` (`atlas_phase_1`) |
| `chip.elf` md5 | `7294b8bd…` | `a01af1e8…` (this suite N kit has the original packer; the row-copy kit `perf-matmul-triton-b-both-rowpack-tl100` is `2dacdf0b…` and differs only in host packing) |

atlascc's generated host loop for this layer (native `capsule_combined.c:565-598`, shortened):

```c
for (row = 0; row < 64; row += 32)            // 2 row tiles
  for (col = 0; col < 512; col += 32) {       // 16 column tiles -> 32 launches
    atlas_tile_0(ctx, activation + row*256, weight + col*256, ...);  // copy 16 KiB, run, read 2 KiB
    for (j = 0; j < 32; ++j) {                 // host epilogue
      scale = 2^(sx + sw[col + j]);
      for (i = 0; i < 32; ++i)
        result[(row+i)*512 + col+j] = bf16(acc[i][j] * scale);
    }
  }
```

The route B launcher that replaces it (triton `capsule_combined.c:738-780`, shortened):

```c
for (c = 0; c < 512; ++c) scale[c] = bf16(2^(sx + sw[c]));   // once
for (py = 0; py < 2; ++py) {                                 // grid (1,2,1) -> 2 launches
  for (i = 0; i < 88; ++i)                                   // pack each slot from the manifest's slot table
    atlas_region_pack(window, &slots[i], cell, host[slots[i].arg], ...), write(0x90000000 + i*2048, window);
  run(tile_image_0);                                         // the 2,094-word Triton program
  for (o = 0; o < 16; ++o) read(...), atlas_region_unpack(result, &slots[88+o], cell, window);  // no host math
}
```

**What is the same on both sides:**
- atlascc's export, capture and reference;
- the host activation quantize (`atlas_phase_0`, with the shared table fix);
- the IMEM load at bind (shared fix);
- deploy stages, the EXACT gate and its negative;
- link, ELF checks and the harness.

Only the device program (compiled by a different atlas-mlir pipeline) and the host code for this one layer differ.

## 1.3 Headline: atlascc `perf_kernels:matmul` 64x256x512 (hash `cadde7b3...` for every row)

| Kit | Launches | C_run | C_atlas | Host cycles (C_run - C_atlas) | Suite |
|---|---:|---:|---:|---:|---|
| native, same host fixes (`perf-matmul-native-both-tl100`) | 32 | 34,967,127 | 6,006,046 | 28.96 M | N |
| **Triton autotuned, same host fixes, row-copy packer** (`perf-matmul-triton-b-both-rowpack-tl100`) | **2** | **10,982,584** | **2,323,737** | **8.66 M** | P |
| Triton autotuned, same host fixes, original packer (`perf-matmul-triton-b-both-tl100`) | 2 | 16,655,914 | 2,322,320 | 14.33 M | N |
| Triton default 32x32x32, same host fixes (`perf-matmul-triton-b-default-both-tl100`) | 32 | 43,208,983 | 6,519,583 | 36.69 M | N |
| native, stock host (`perf-matmul-native-tl100`) | 32 | 34,929,309 | 6,045,494 | 28.88 M | N |
| Triton autotuned, fixes 1+2 only (`perf-matmul-triton-b-fix-tl100`) | 2 | 16,619,053 | 2,316,455 | 14.30 M | N |

- **Autotuned (suite P, md5 `2dacdf0b`) vs native (suite N, md5 `7294b8bd`), same fixes: 3.18x whole run ‡ (includes a placement difference: the epilogue leaves the host), 2.58x Atlas time ‡** (34,967,127 / 10,982,584 and 6,006,046 / 2,323,737) [measured on FireSim]. The suite N run with the original packer gave 2.59x on Atlas time (2,322,320 cycles); Atlas time does not depend on the packer to within 0.1%.
- **Default blocks (suite N): 0.92x Atlas time ‡** (1.09x the Atlas cycles of atlascc's default lowering). Tuned vs default blocks of the same Triton kernel, same packer, same suite N: **2.81x Atlas time** (6,519,583 / 2,322,320) and **2.59x whole run** (43,208,983 / 16,655,914). So the gain comes from the block choice, not from "inserting Triton". (The default-block whole run is not compared with native: it uses route B's original packer and native uses atlas_panel.)
- **Why Atlas time drops [measured on FireSim]:** DRAM bytes read fall 2.67x (196,608 vs 524,288). Atlas is DMA-bound on both sides (DMA-fence stall about 99% of Atlas cycles), so traffic sets Atlas time.
- **At the same placement (suite R, matmul-only kit `517d1739`):** Atlas time 6,006,046 → 2,001,159 = **3.00x**; whole run 34,967,127 → 25,908,525 = **1.35x**. atlascc's default lowering here uses untuned 32x32 tiles and the unscheduled pipeline.
- **Why the whole run drops [inferred]:** two launches instead of 32 cut host time from 28.96 M to 8.66 M cycles. The row-copy packer only makes the packing method equal to native's; the host gain comes from the launch count.
- Same host fixes move each side by at most 0.2% here (native 34,929,309 stock vs 34,967,127 with fixes).

## 1.3.1 Suites S and U and the per-launch rerun (FireSim TL100, 2026-12-04)

All six runs: STATUS 0, the exact expected hash, no FAILED or timed-out line; MXU1 on both sides. Ratios are atlascc's default lowering / Triton ("× fewer cycles"). Each is a single run; the spread comes from suite T (pending).

**Same-pipeline control (suite U), perf_kernels:matmul.** It answers the pipeline caveat:

| Both sides on | atlascc's default lowering | Triton | Ratio | Placement |
|---|---|---|---|---|
| `--atlas-compile` (scheduled) | 5,835,971 (88edcc44) | matmul-only 2,001,159 (suite R; our kernels are always scheduled) | **2.92×** | same (VPU 0 both); across two suites, so a host-build band applies |
| `--atlas-compile` (scheduled) | 5,835,971 | fused rowpack 2,323,737 (suite P) | 2.51× | ‡ |
| `--atlas-compile-unscheduled` | 6,006,046 (native-both) | fused rowpack 2,390,683 (e7a60c7b) | 2.51× | ‡ |

- **What the pipeline moves on FireSim:** atlascc's tile takes 2.8% fewer Atlas cycles when scheduled; ours takes 2.9% more when unscheduled. So the pipeline difference explains about 3% of the 3.00× headline; the blocks and launch count explain the rest.
- **penguin-perfmodel overestimated the effect:** it predicted −10.2% / +18.4%. This is one more case where penguin-perfmodel's ratios don't carry over to FireSim.
- **Caveat:** the U ELFs are new builds that differ from the originals only in the image bytes, so a host-build band applies (suite T).
- **Slide wording:** "with both sides on the same atlas-mlir pipeline: 2.92× fewer Atlas cycles (scheduled, same placement) and 2.51× ‡ (fused)".

**Full-width decoder layer, 6 of 7 linears on Triton (suite S1, c44aa204 vs suite O 41a5ee12).** All results here are ‡: our side carries the scale (VPU 32,240 vs 0), so it is conservative.

| Metric | atlascc's default lowering | Triton | Ratio |
|---|---|---|---|
| Atlas time | 837,647,759 | 568,922,463 | **1.47× ‡** |
| Whole run | 4,256,768,629 | 2,959,217,616 | 1.44× ‡ |
| Launches | 784 | 350 | — |
| DMA read | 88.6 MB | 61.2 MB | — |

- **Tiles and pipeline:** ours are autotuned blocks compiled with `--atlas-compile`. atlascc's are default untuned 32×32 tiles compiled with `--atlas-compile-unscheduled`.
- **Deviation:** a window lift (up to 584 input slots) in our overlay.
- **Down projection:** it stays on atlascc's lowering on both sides.

**Full-width k shape alone, 32×2048×256 (S2 54a26a19 vs S3 f1b20ea0).**

| Metric | atlascc's default lowering | Triton | Ratio |
|---|---|---|---|
| Atlas time | 9,881,317 | 5,557,074 | **1.78× ‡** |
| Whole run | 47,169,866 | 28,943,902 | 1.63× ‡ |
| Launches | 8 | 1 | — |
| DMA read | 1,048,576 B | 606,208 B | — |

VPU is 520 vs 0. Tile and pipeline labels are the same as for S1.

**atlascc's per-launch rerun (00bf27b7, no cycle cap).** Its 32 launches sum to exactly 5,987,827, which equals the whole-run core.run_cycles. Each launch takes 184,870–189,541 cycles (2.5% range). Its Atlas time is 0.30% below r1 (6,006,046): a host-build effect of the per-launch-counter build.

## 1.4 Other workloads (all same output hash as native)

Native baselines (stock atlascc): synthetic 256x256x32 linear 23,630,299 / 2,877,559 (C_run / C_atlas); SmolVLA k_proj 63,900,859 / 18,052,064; K32 316,495 / 52,185; TinyLlama k/v projection 47,184,624 / 9,887,418. Where a "same fixes" native exists, the table compares with it. Ratios are native / Triton cycles ("N× fewer cycles"). "Fixes" means fixes 1+2. ‡ = the Triton kernel does work on Atlas (VPU busy > 0) that atlascc's default lowering does on the host, so both ratios of that row include a placement difference; rows without ‡ (matmul only, TinyLlama) have the same placement. [measured on FireSim, TL100, one run per row]

| Workload (atlascc / layer name) | Triton variant | Launches (Triton / native) | Triton C_run | Triton C_atlas | Whole run | Atlas time | Compared with |
|---|---|---|---:|---:|---:|---:|---|
| **SmolVLA VLM k_proj 65x960x320** | **autotuned 64x64x64, row-copy packer** (suite P) ‡ | 10 / 30 | 44,712,403 | 12,188,054 | **1.42x** | **1.47x** | native, same fixes: 63,714,388 / 17,961,432 |
| SmolVLA VLM k_proj | autotuned 64x64x64, original packer (suite M) ‡ | 10 / 30 | 79,481,342 | 12,174,312 | 0.80x | 1.48x | native, same fixes |
| SmolVLA VLM k_proj | default 32x32x32 + same fixes ‡ | 30 / 30 | 124,869,440 | 17,973,154 | 0.51x | 1.00x | native, same fixes |
| SmolVLA VLM k_proj | looped 64x64x32 (`keep_k_loop`) + fixes ‡ | 10 / 30 | 83,129,771 | 12,279,739 | n/a | 1.47x | native Atlas time 18,052,064 |
| TinyLlama k/v projection 32x2048x256 | default blocks | 8 / 8 | 46,570,609 | 9,541,768 | 1.01x | 1.04x | native, atlascc's own packing in both |
| TinyLlama down projection 32x5632x256 | default blocks (K chained in 3 segments) | 24 / 24 | 123,108,655 | 26,567,955 | 1.01x | 1.03x | native 124,666,720 / 27,488,069, same host |
| K32 tile (`merlin-k32` class) | matmul only | 1 / 1 | 346,045 | 51,792 | 0.96x | 0.97x | native, same fixes: 331,519 / 50,333 |
| K32 tile | default blocks (fused) ‡ | 1 / 1 | 369,079 | 105,863 | 0.90x | 0.48x | native, same fixes |
| Softmax 32x64 as its own kernel | Triton on the device ‡ | 3 / 2 | 950,764 | 179,608 | 1.55x vs host `expf` | 0.51x | **not identical output** (below) |
| *Synthetic* 256x256x32 linear (no atlascc counterpart) | autotuned 256x128x32 ‡ | 2 / 64 | 9,648,081 | 1,523,455 | 2.43x | 1.88x | native, same fixes: 23,478,913 / 2,867,130 |
| *Synthetic* 256x256x32 linear | default 32x32 ‡ | 64 / 64 | 18,286,651 | 6,409,444 | 1.28x | 0.45x | native, same fixes |
| *Synthetic* 256x256x32 linear | ranking check 32x64x32 ‡ | 32 / 64 | 17,307,658 | 5,306,467 | 1.36x | 0.54x | native, same fixes |
| *Synthetic* 256x256x32 linear | matmul only (atlascc's host epilogue kept) | 1 / 64 | 26,783,350 | 1,166,977 | 0.88x | 2.46x | native, same fixes |

- **The synthetic 256x256x32 linear is a shape we chose because configs differ there. It matches no atlascc workload.** Without any host fix, route B autotuned is 1.42x on the whole run and 1.89x on Atlas time against stock native (16,669,124 / 1,522,986 vs 23,630,299 / 2,877,559, suite I).
- **Softmax.** Native runs softmax on the host with `expf`; the Triton kit runs it on the device with atlas-mlir's device softmax policy. The two references differ on 1,756 of 2,048 values by design. Each kit matched its own reference, so this is a "fewer cycles for what each produces" row, not identical output.
- **k_proj with the row-copy packer** was 0.80x on the whole run before and is 1.42x after. The cause was the slow packer, not the device program (see 1.6).

**Whole decoder layer (suite Q, 2026-12-04).** An s512 decoder layer, a size change from atlascc's `perf_kernels:decoder_layer`, with all 7 linears as tuned Triton kernels inside atlascc. It uses **1.34× fewer Atlas cycles ‡** (57,456,482 → 42,860,183) and **1.29× fewer whole-run cycles ‡** (322,859,863 → 249,775,023), with 72 launches against 164. Host fixes are the same on both sides, both runs are COMPLETE with exact hash `7c4dc490…`, and host-only cycles are 265.4 M against 206.9 M. This is the closest result to a model-level number. The full-width layer waits on the 128-slot limit (section 1.7). Logs: `logs/` (decoder-layer-s512 rows in `kits.tsv`).

## 1.5 Suite P and the host-overhead story

**Outcome.** Route B's first kits spent far more host cycles than native, hiding the Atlas-side gains. Fixes 1+2 cut the whole run 37 to 46% on four kernels with Atlas time unchanged. The row-copy packer does the same for kernels whose row stride is not 32.

- **Symptom.** On the early K32 check (`penguin26_f2`, 2026-12-04) native ran 137,771 cycles and route B 256,228 (1.86x), all hash-correct.
- **Trace.** Spike instruction counts on each kit's own generated launcher code (Spike instruction-set simulator, not FPGA):

| timed region, host instructions | native | route B matmul-only | route B fused |
|---|---:|---:|---:|
| pre-device packing | 3,979 | 127,604 | 180,525 |
| total | 110,714 | 234,507 | 258,672 |
| FireSim cycles | 137,771 | 246,217 | 256,228 |

- **Cause 1.** Route B's generic slot packer handles each operand element by element (memset, fill, a 1,024-iteration gather with a function call per element). Native does one 1 KiB `memcpy` per operand.
- **Cause 2 (fused only).** Scale and bias vectors are expanded to 32x32 tiles on the host.
- **Cause 3 (every kit, atlascc's own).** The device image is written into instruction memory inside the timed region: `atlas_tile_0` calls `atlas_host_ensure_loaded` (`capsule_combined.c:530`), which writes the words with `write_word` (`:113-116, 151-166`) in the stock native kit. The shared-fix kits move this call to `merlin_deployment_bind`.
- **Fix 1, Fix 2:** see A.5. After: matmul-only 234,507 -> 108,575 instructions, fused 258,672 -> 77,361, native 110,780 (Spike).
- **On the FPGA (whole run).** Synthetic 256x256x32 autotuned 16,669,124 -> 9,976,334 (-40%); default 31,912,848 -> 17,960,500 (-44%); ranking check 30,289,165 -> 17,179,238 (-43%); K32 fused 614,028 -> 384,730 (-37%); Atlas time within 5%.
- **Fixes 1+2 do not help when the row stride is not 32.** The 65x960 k_proj got only fix 2, and the perf matmul (row stride 256) only partly. A Spike trace for k_proj gave host totals of 43.35 M instructions (route B) vs 5.56 M (native); on FireSim 67.31 M vs 45.75 M cycles. Launch count, quantize, dequant and M padding were not the cause.
- **Suite P (row-copy packer, 2026-12-04, 2 of 2 hashes exact).** perf matmul whole run 16,655,914 -> 10,982,584; k_proj 79,481,342 -> 44,712,403. Atlas time unchanged to within 0.1%. This is parity with native's packing, not counted as a gain.
- **A second, labelled pair.** The "both" fixes (image load at bind time; table-driven FP8 quantize) help native as much as route B. Stock native stays the headline baseline; "same host fixes" is the second pair.

## 1.6 Where tuning does not help yet, and why
- **K32 (one tile, one launch).** Matmul-only is 0.97x on Atlas time (a tie). The fused kit is 0.48x: the fused device phase takes twice the Atlas time (from PMU counters; reason not broken down).
- **256x256x32 matmul-only, whole run.** 0.88x: Atlas time is 2.46x fewer cycles. Both sides run the epilogue on the host, so that is not the cause; route B's matmul-only launcher stages the output through two extra 128 KiB copies, and their rows sit 4 bytes off 8-byte alignment, so `memcpy` copies byte by byte (about 1.31 M of the 1.36 M extra host instructions); the input packer is not the cause, since its fast path fires for all 16 input slots [ran: Spike trace of each kit's own host code, 2026-12-04, after the talk; this corrects an earlier inferred cause, the element-loop packer].
- **Default and ranking-check blocks** take more Atlas time (0.44x to 0.54x at 256x256x32; 0.92x on perf matmul): 32x32 tiles mean many launches and operands reloaded many times. Only the larger autotuned blocks help.
- **TinyLlama K=2048 and K=5632, a tie.** penguin-perfmodel predicted 11.8% fewer cycles per tile at K=2048 (97,824 vs 110,903, penguin-perfmodel only). On FireSim it is 3.5% on Atlas time and 1.3% on the whole run. The platform is DRAM-bound, so shared DMA and launch cost swamp the compute gain [inferred; not broken down]. K=5632 (24 launches per run) is the first chip run of chained-K images; it passed.
- **penguin-perfmodel's call flips at 256x256x32.** penguin-perfmodel only: the autotuned kernel looked to take 1.33x the device cycles of atlascc (277,530 vs 209,280). On FireSim it is 1.89x fewer Atlas cycles ‡: fewer launches move less data, and DRAM time dominates.

## 1.7 Which atlascc workloads have a Triton point

| atlascc workload | Our Triton point | Status |
|---|---|---|
| `perf_kernels:matmul` 64x256x512 | the same shape, whole layer | measured (headline) |
| TinyLlama decode step / prefill (perf IDs `tinyllama-tl100-*`) | k/v projection 32x2048x256 and down projection 32x5632x256 (layer shapes inside it) | two layers measured, ties |
| TinyLlama whole model | none | needs a checkpoint and the atlas-torchao setup; not started |
| Attention block | none | no Triton point built |
| SmolVLA prefix (`smolvla-*`) | k_proj 65x960x320 (one layer) | whole prefix is not buildable by atlascc's Merlin pipeline (atlascc `docs/perf/results/README.md:74-83`) |
| Softmax as its own kernel | softmax 32x64 | not an identical-output comparison |
| `merlin-k32` | K32 tile | native reproduces the published 314,635 cycles to 0.6% |
| `merlin-k64` | not run | |

# Deliverable 2: roofline with the atlascc team's definitions, plus a lowering scorecard

**Outcome.** The roofline is built and uses the atlascc team's definitions and roofs. On TL100 every workload sits far left of the ridge, so the roofline shows what limits a workload but barely separates two compilers. A lowering scorecard from the same runs does the grading. 44 FireSim runs (suites I, K, L, M, N) are scored with atlascc `perf` at `feat/atlas-perf@8c7b151`; all 44 pass the values check.

## 2.1 What a roofline is
One point per workload. The x-axis is operational intensity (FLOP per DRAM byte); the y-axis is achieved FLOP per cycle. Two limits bound every point:

attainable FLOP/cycle = min(peak FLOP/cycle, intensity x DRAM bytes/cycle)

- **Sloped part.** Left of the ridge, DRAM bandwidth is the limit (memory-bound).
- **Flat part.** Right of the ridge, the compute peak is the limit (compute-bound).
- **Ridge.** Peak / bandwidth: here about 4,096 / 0.113 = 36,000 FLOP/B.

## 2.2 The cross-team definitions
These are the atlascc team's slide definitions. They equal atlascc `perf` at `feat/atlas-perf@8c7b151` (`docs/perf/METRICS.md`, `METHODOLOGY.md`). We compute nothing `perf` defines.

| Slide metric | `perf` name | Formula (in words) |
|---|---|---|
| Operational intensity | `OI_*` | model FLOPs / DRAM bytes |
| MFU (model FLOPs utilization) | `mfu` | model FLOPs / (4,096 x run cycles) |
| HFU (hardware FLOPs utilization) | `hfu` | hardware FLOPs / (4,096 x run cycles) |
| MFU over Atlas time | `mfu_atlas` | Atlas model FLOPs / (4,096 x Atlas cycles) |
| Compute utilization | `kernel_utilization_resident` | model FLOPs / (4,096 x kernel cycles), only when no DRAM traffic is in the window |
| Unit utilization, busy | per unit | a unit's work / (its peak x cycles); busy cycles / cycles |
| Run-time lower bound | `T_sol_overlap` | max over units of (work / peak) |
| Best achievable MFU | `attainable_utilization` | model FLOPs / (4,096 x the lower bound) |
| Fraction of roofline | `roofline_efficiency` | lower bound / cycles of the same window |

"Model FLOPs" are what the PyTorch graph needs; "hardware FLOPs" are what the compiled program performs, which can be more (padding). Model FLOPs and bytes come from the exported graph; run cycles from the host counter in the UART log; Atlas, kernel and busy cycles from the PMU.

## 2.3 The TL100 roofs
- **Compute peaks.** 4,096 FLOP/cycle for both MXUs, 2,048 for one MXU, 1,024 for MXU0 with one accumulator. The VPU has its own roofline in element operations per byte: 31.5 per cycle (one-slot ops paired), 15.75 (two-slot ops such as add).
- **DRAM roofs:**

| Roof | Bytes per cycle |
|---|---:|
| Measured DMA read | 0.113 |
| Measured DMA write | 0.131 |
| Serial link after framing, one way | 0.213 |
| Raw link, per way | 0.8 |

- **Source.** The atlascc team's DMA probe on this same FireSim image; we cite it and did not re-run it. Ridges are about 2.6k, 11.5k and 31.4k FLOP/B for the three bandwidths `perf` draws.
- **penguin-perfmodel only, for contrast.** penguin-perfmodel's DRAM is about 1.36 B/cycle read; that is why penguin-perfmodel cycles run about 12x lower than FireSim.

## 2.4 Why the roofline does not grade compilers here
- **Every point is DRAM-bound.** Slide workloads: TinyLlama decode step 1.89 FLOP/B, attention block 8, TinyLlama prefill 56.7, SmolVLA prefix 993 on the MXU roofline; decode step 0.0137, prefill 0.0734 and softmax 1.25 element ops/B on the VPU roofline (atlascc team's slides, 2026-12-04). All are far left of 36,000.
- **Our runs.** 8 to 29.5 FLOP/B and 0.02% to 0.09% of the 4,096 peak in the first ten. Two compilers that move the same bytes land on the same sloped line.
- **Consequence.** Time here is mostly waiting on DRAM. atlascc's own TinyLlama run shows it (2.5). A roofline answers "what limits this workload", not "which lowering is better".

## 2.5 The lowering scorecard

Metrics that grade a compiler, not a workload, all from the same TL100 runs with no extra FireSim time:

| Scorecard metric | `perf` name | What it grades |
|---|---|---|
| Fraction of roofline over Atlas time | `roofline_efficiency` with C_atlas | how close the run is to the best time its own traffic allows |
| Traffic amplification vs compulsory | `traffic.amplification` | DRAM bytes moved / bytes the operation must move at minimum (1.0 is ideal; operands reloaded push it up) |
| Unit busy | per unit `busy` | how often MXU0, MXU1, VPU and DMA are active |
| Compute utilization | `kernel_utilization_streamed` | model FLOPs / (peak x Atlas cycles); "streamed" because our kits read from DRAM |
| Cycles vs atlascc | C_run and C_atlas ratios | same workload, same hash |

**Headline workload, `perf_kernels:matmul`** [measured on FireSim, `perf` values]:

| Run | Launches | Utilization streamed | Roofline efficiency (Atlas time) | Amplification | VPU busy | C_atlas, native / Triton |
|---|---:|---:|---:|---:|---:|---:|
| native (same host fixes) | 32 | 0.0682% | 30.0% § (perf printed 32.5%) | 2.769 § (2.571) | 0 | 1.00 |
| Triton autotuned (same host fixes, suite N) | 2 | 0.1764% | 77.7% § (perf printed 83.9%) | 1.231 § (1.143) | 0.0125% | 2.59 ‡ (2.59x fewer Atlas cycles) |
| Triton default 32x32x32 (suite N) | 32 | 0.0628% | 27.7% § (perf printed 29.9%) | 3.077 § (2.857) | 0.0048% | 0.92 ‡ (Triton takes 1.09x the Atlas cycles) |

**The first ten suite I runs.** Cells marked (c) carry the read-count correction of 2.6. Values are `perf`'s (`perf` output; the correction by us):

| Run | Launches | Util streamed | Roofline eff., Atlas time | Roofline eff., whole run | Amplification | MXU1 busy, C_run / C_atlas | VPU busy, C_run / C_atlas | DMA busy, C_run / C_atlas | C_atlas, native / Triton |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K32 native | 1 | 0.0307% | 68.0% | 14.1% | 0.954 | 0.0107% / 0.0652% | 0 / 0 | 16.4% / 99.6% | 1.00 |
| K32 Triton (c) | 1 | 0.0157% | 34.9% | 7.3% | 1.909 | 0.0055% / 0.0334% | 0.70% / 4.21% | 16.0% / 96.5% | 0.51 ‡ |
| k_proj native | 30 | 0.0540% | 19.9% | 6.5% | 4.617 | 0.0479% / 0.1695% | 0 / 0 | 28.1% / 99.3% | 1.00 |
| k_proj Triton default | 30 | 0.0543% | 20.0% | 2.8% | 4.766 | 0.0206% / 0.1705% | 0.0013% / 0.0109% | 12.1% / 100.0% | 1.01 ‡ |
| k_proj Triton autotuned | 10 | 0.0801% | 29.5% | 4.4% | 3.277 | 0.0435% / 0.3351% | 0.0028% / 0.0214% | 12.9% / 99.9% | 1.48 ‡ |
| 256x256x32 native | 64 | 0.0356% | 40.4% | 5.2% | 1.759 | 0.0092% / 0.0756% | 0 / 0 | 12.1% / 99.5% | 1.00 |
| 256x256x32 Triton default (c) | 64 | 0.0160% | 18.2% | 3.9% | 3.519 | 0.0068% / 0.0341% | 0.86% / 4.29% | 19.3% / 96.4% | 0.45 ‡ |
| 256x256x32 Triton autotuned (c) | 2 | 0.0672% | 76.3% | 7.4% | 1.265 | 0.0129% / 0.1417% | 1.43% / 15.65% | 9.1% / 99.6% | 1.89 ‡ |
| 256x256x32 Triton ranking check (c) | 32 | 0.0195% | 22.2% | 4.1% | 3.299 | 0.0072% / 0.0415% | 0.84% / 4.88% | 17.3% / 100.0% | 0.55 ‡ |
| 256x256x32 Triton matmul only | 1 | not corrected (0.0882%) | not corrected (100.1%) | not corrected (4.4%) | not corrected (0.990) | 0.0077% / not available | 0 / not available | 4.2% / not available | 2.48 |

Efficiency is shown over Atlas time (kernel scope, T_sol / C_atlas) and over the whole run (application scope, T_sol / C_run, the window of atlascc's TinyLlama 6.06%); the two are not on one scale. Busy is shown over C_run (perf's print) and over C_atlas (busy x C_run / C_atlas, equal to perf's own `busy_atlas`). The last column is native cycles / Triton cycles on Atlas time; ‡ = the Triton kernel does work on Atlas that atlascc's default lowering does on the host.

What the scorecard shows:
- **The autotuned kernel scores higher than the default lowering on every grade.** perf matmul: 77.7% roofline efficiency over Atlas time vs 30.0%, amplification 1.23 vs 2.77 (§). 256x256x32: 76.3% vs 40.4% (over the whole run 7.4% vs 5.2%), 1.27 vs 1.76. It loads each operand fewer times.
- **Default 32x32 is the worst.** Amplification 2.9 to 4.8; efficiency 18% to 30%.
- **Busy is tiny everywhere.** MXU1 is busy 0.005% to 0.05% of the whole run (0.03% to 0.34% of Atlas time), while the DMA engine is active 96% to 100% of Atlas time on every row: the chip waits on DRAM.
- **Triton uses the VPU, native does not.** Triton's epilogue (scale, bias, ReLU) runs on the VPU (0.7% to 1.4% busy); native does it on the host [inferred].
- **256x256x32 matmul-only reads as on the DRAM roof.** `perf` reports efficiency 100.1% and flags the window: the PMU span differs from the run by 1,121 cycles (allowed under 1,024). This is a different cause from 2.6; we do not correct or plot it.
- **Looped k_proj kits** (`keep_k_loop`) cannot get a census: `perf` refuses programs with control flow (`word 8: JAL`; `src/atlascc/perf/compiled.py:355, 371` at `feat/atlas-perf@8c7b151`). Only PMU-only values are scored (`mfu_atlas` 0.0794% for the 64x64x32 loop).
- **Compute utilization with data on chip** (`kernel_utilization_resident`) comes from separate resident runs of the perf_kernels matmul pair (below): every compute window has zero DMA commands, zero DMA beats and zero host writes to instruction memory, checked on all 32 + 2 windows.
- **Bias on MXU1** (triton-atlas `d799bbd`, 256x256x32 autotuned): Atlas time +11.0% (1,692,271 vs 1,524,533 cycles, same 256x128x32 block). The whole-run difference (9,598,997 vs 9,976,334 cycles) comes from different host builds, not from where the bias is added [measured on FireSim]. The 1,524,533 program is not a `d799bbd` build: it is the earlier autotune kernel bm256-bn128-bk32-mxu1 built at triton-atlas `53180ad` (same atlas-mlir pin `79fd101`; regenerated there to the same md5 `414449a9`), with the scale, exact BF16 bias add and ReLU on Atlas (1,672 vloads, 1,824 VPU ops vs 32 matmuls), so its Atlas time is mostly that epilogue (‡). The 11 % therefore spans two compiler builds as well as the bias placement.

atlascc's own measured TinyLlama run, for context (whole deployment window, TL100 PMU image) (source: ucb-bar/atlascc feat/atlas-perf@8c7b151 docs/perf/results/summary.md:174-182, 250-266):

| Metric | atlascc's value |
|---|---:|
| `mfu` | 0.00491% |
| `mfu_atlas` | 0.04242% |
| `roofline_efficiency` | 6.05682% |
| `core.dma_fence_stall` | 99.31331% |
| OI_pmu | 16.1477 FLOP/B |

The run spends 99.3% of Atlas time stalled on a DMA fence (waiting for data): the same regime as our points. We did not re-score it; its compiled files are not in our store, so only atlascc's recorded values are quoted. Our native K32 matches atlascc's `merlin-k32` Atlas time (52,185 = 0.165859 x 314,635) with the same design sha256 `fba7d5d7...` and the same DMA bytes (4,096 B).

**Roofline and utilization for the headline pair** (cross-team definitions, section 2.2; scorecard rows for suite P):

| Metric | atlascc default lowering | tuned Triton kernel |
|---|---:|---:|
| Operational intensity (model FLOPs ÷ DRAM bytes) | 28.4 FLOP/B | 64.0 FLOP/B |
| DRAM bytes ÷ compulsory bytes | 2.77 § | 1.23 § |
| Fraction of roofline, kernel scope (over Atlas time) | 30.0 % § | 77.7 % § |
| Fraction of roofline, application scope (over the whole run; the window atlascc's TinyLlama 6.06 % uses) | 5.2 % | 16.4 % § (suite P; 10.8 % § for the suite N original-packer kit) |
| Compute utilization, data on chip (`kernel_utilization_resident`; compute windows only, at atlascc's 4,096 FLOP/cycle peak) | 13.28 % (30,848 cycles, 32 launches × 964) | 11.38 % (35,986 cycles, 2 launches × 17,993) |
| Same, against one MXU's peak | 26.56 % | 22.76 % |
| Streamed utilization (`kernel_utilization_streamed`, data from DRAM; not the cross-team compute utilization) | 0.068 % | 0.176 % |

The roofline view accounts for memory: the tuned kernel reaches 78 % of the time its DRAM traffic allows (kernel scope).

§ Compulsory-byte correction: atlascc's perf tool counts the input x at BF16 (32,768 B), but Atlas reads its FP8 codes (16,384 B). With x as FP8 the compulsory bytes drop from 229,376 B to 212,992 B, so amplification and roofline efficiency are recomputed; perf's printed values are shown in parentheses. Both flows share the same bytes, so the comparison direction holds. Busy columns are over the whole run; over Atlas time the DMA engine is active 99.4 % (native) and 99.5 % (tuned). The compute-utilization view ignores memory: it counts only the compute windows of resident runs (data already on chip; loading and draining are excluded by definition). Both resident runs completed with the exact output hash `cadde7b3…` (the reference). Their `chip.elf` md5 sums are `489dceb3…` (atlascc's tile) and `799c44ed…` (ours); these identify the builds, not the output. With data on chip, atlascc's 32×32 tile keeps the matrix unit busier (26.6 % vs 22.8 % of the active MXU's peak; 13.3 % vs 11.4 % of both MXUs); our gain comes from moving fewer bytes and launching less. ‡ Our compute window also runs the scale step on Atlas (the fused kernel); atlascc's tile is the matmul only, with the scale on the host, so the extra vector work counts against our number. The presentation quotes perf's printed roofline values (the values in parentheses) and the active-MXU utilization, the definitions the compiler section uses. The two compute windows (30,848 vs 35,986 cycles) say nothing about end-to-end time, and the resident runs' whole-run cycles are dominated by printing PMU counters over UART, so they are not compared.

## 2.6 The `perf` census correction

**Outcome.** atlascc's `perf` over-counts matrix-register reads for two-input VPU operations whose operands are the same register. It charges 128 rows; the chip reads 64. We report corrected census values, labelled as corrected by us. We have not filed this upstream yet.

- **Tool side.** `VPU_OPS` charges every VADD, VSUB, VMUL, VMIN and VMAX 128 matrix-register rows read (source: ucb-bar/atlascc feat/atlas-perf@8c7b151 src/atlascc/perf/compiled.py:93-94).
- **RTL side.** When both operands hit the same bank and row, the second read is suppressed and port 0's response is reused: one read of 64 rows (source: tapeout-chipyard@48c3a7d1, generators/sp26-atlas-acc@2ae0bef src/main/scala/atlas/vector/VectorEngineTop.scala:94-103, and VectorFSM.scala:451).
- **Where it bites.** Triton's epilogue multiplies a tile by itself (`VMUL_BF16 dest 46, lhs 34, rhs 34`) once per matmul tile. Native programs have none.
- **The count matches exactly.** Aliased ops per launch x 64 equals `perf`'s gap per launch in all ten programs:

| Program | Aliased ops per launch | x 64 | Perf's gap per launch (predicted minus measured rows) |
|---|---:|---:|---:|
| K32 Triton; 256x256x32 default | 1 | 64 | 64 |
| 256x256x32 ranking check | 2 | 128 | 128 |
| 256x256x32 autotuned | 32 | 2,048 | 2,048 |
| the other six | 0 | 0 | 0 |

  Predicted vs measured totals: K32 Triton 7,296 vs 7,232; 256x256x32 default 466,944 vs 462,848; ranking check 464,896 vs 460,800; autotuned 456,192 vs 452,096.
- **How we apply it.** We lower the predicted `mreg.read_rows` by 64 per launch for each such op (counted with `perf`'s own decoder) in the census handed to `perf`. `perf` then computes every metric itself and prints them consistent. **Values do not change**; only the INCONSISTENT flag clears. After correction, 21 of 23 rows are consistent; the two left (K32 default with host fixes, 256x256x32 matmul-only) fail on a PMU span gap, not the census. Before and after values are equal because the over-count enters only the predicted `mreg.read_rows` counter that `perf` compares with the PMU [inferred; no printed rate metric depends on that counter].
- **Footnote for slides:** "corrected by us: matrix-register reads of x*x vector ops counted once per RTL".
- **VPU execution-utilization cells.** perf's printed 0.5716%, 0.7039%, 0.7417% and 1.3476% (K32, 256x256x32 default, ranking check, autotuned) are the values computed from the corrected census, and are final. The tables above use VPU busy (PMU-measured), which needs no correction.

## 2.7 Plots

All plots draw from `perf` outputs and use FLOP/cycle with the slides' 0.113 B/cycle read roof. Caption on each: "FireSim TL100 FPGA, not silicon" ``plots/``:
- `a-roofline.png`: the atlascc team's slide workloads (recorded) and our kernels;
- `b-tuning-gain-vs-default-lowering.png`: C_atlas ratio, native / Triton (the grade), grouped by workload, perf matmul first, launches under each bar;
- `c-host-overhead-before-after.png`: route B host overhead removed (fixes 1+2): C_run and C_atlas before and after. Overhead removal, not a speedup;
- `d-lowering-scorecard.png`: roofline efficiency, traffic amplification, unit busy;
- `e-autotune-model-vs-firesim.png`: FireSim Atlas cycles of the configs run on FireSim, in the autotuner's order (FireSim values only; the autotuner's penguin-perfmodel cycles are not drawn).

Perf's roofline command has no FLOP/cycle option and refuses INCONSISTENT files, so we draw from `perf`'s PMU-only numbers (`mfu_atlas` x 4,096, `OI_pmu`). The TinyLlama measured point is atlascc's recorded bound, not re-scored.

## 2.8 Limits
- FPGA, not silicon. The DRAM roof is the probe's measured rate on this image.
- C_run includes host work (launcher, quantize, ReLU, copies); only C_atlas is Atlas time.
- The Triton census uses the K32 design directory as ISA view, not a per-program record.
- Scored through `perf`: suites I, K, L, M, N, O, P, Q (49 runs). Not yet scored through `perf`: R, S, U (their cycle counts are in the tables above). Resident runs for compute utilization with data on chip: W, parsed separately (section 2.5). Still running after the presentation: T, V, X, Y.

# Deliverable 3: autotuning

**Outcome.** Stock `@triton.autotune` works on triton-atlas `main` with no code change. It ranks configurations by cycles. On the FPGA, autotuned kernels use fewer Atlas cycles than atlascc's deploy (‡, see below). FireSim's order matched penguin-perfmodel's for the 2–4 configs per workload run on FireSim; the full 24-config ranking is being checked on FireSim.

## 3.1 What autotuning means here
- **Autotuning.** Trying several settings of a kernel (block sizes, which matrix unit, rounding mode) and keeping the fastest. A block size sets how large an output tile one program computes. Larger blocks mean fewer launches and less reloading of operands.
- **Mechanism.** `@triton.autotune(configs=[triton.Config({...})], key=[...])`. The autotuner times each config through the backend's benchmarker, which runs the kernel once on penguin-perfmodel and returns its cycles (A.7). So penguin-perfmodel ranks configs; the FPGA then measures the picks.
- **What can be tuned.** Block sizes, `matmul_unit` (mxu0 or mxu1), `add_rounding` (truncate or rne), `dot_bf16_operands` with scales. `triton.Config` carries these compile options with no change to triton-atlas.
- **Merged support** (all in `ucb-ee194-tapeout/triton-atlas`):
  - PR #24 (`a33d51b`): refused or stopped configs rank last instead of aborting the tune.
  - PR #26 (`6e24809`): a config that fails the values check ranks last; only values-checked configs can be picked.
  - PR #29 (`8a1d535`): `keep_k_loop` configs are allowed on MXU1 after a FireSim run showed the looped kit gives the same hash.
- **Exactness filter.** A pick must be byte-exact against atlascc's executed output and free of an instruction the atlascc link refuses (the FP8 pop). None of our MXU0 programs was exact in the penguin-perfmodel byte check (penguin-perfmodel only, our programs), so picks are MXU1.
- **Input-slot limit.** Route B accepts at most 128 input slots per tile program, so k_proj's 128x64x64 pick (776,620 penguin-perfmodel cycles) was replaced by 64x64x64 (1,029,790 penguin-perfmodel cycles).

## 3.2 FireSim results
TL100, FPGA, one run per row, identical output hash on every row. Atlas time (C_atlas) is the grade; the ratios are native / Triton cycles ("N× fewer cycles"). Every Triton row carries ‡: these Triton kernels run the epilogue on Atlas, so ratios against native include a placement difference. Rows before suite P use route B's original packer; C_atlas does not depend on the packer to within 0.1%.

| Workload | Variant | Launches | C_atlas | Fewer Atlas cycles than native (×) | Fewer Atlas cycles than default (×) |
|---|---|---:|---:|---:|---:|
| perf_kernels:matmul 64x256x512 | native, same fixes | 32 | 6,006,046 | 1.00 | |
| perf_kernels:matmul | Triton default 32x32x32 | 32 | 6,519,583 | 0.92 | 1.00 |
| perf_kernels:matmul | Triton autotuned 64x256x128 | 2 | 2,322,320 | 2.59 | 2.81 |
| SmolVLA k_proj 65x960x320 | native | 30 | 18,052,064 | 1.00 | |
| SmolVLA k_proj | Triton default 32x32x32 | 30 | 17,948,599 | 1.01 | 1.00 |
| SmolVLA k_proj | Triton autotuned 64x64x64 | 10 | 12,175,154 | 1.48 | 1.47 |
| SmolVLA k_proj | looped 64x64x32 (`keep_k_loop`) | 10 | 12,279,739 | 1.47 | 1.46 |
| *Synthetic* 256x256x32 linear | native | 64 | 2,877,559 | 1.00 | |
| *Synthetic* 256x256x32 | Triton default 32x32 | 64 | 6,381,235 | 0.45 | 1.00 |
| *Synthetic* 256x256x32 | ranking check 32x64x32 | 32 | 5,239,852 | 0.55 | 1.22 |
| *Synthetic* 256x256x32 | Triton autotuned 256x128x32 | 2 | 1,522,986 | 1.89 | 4.19 |

- **FireSim's order matched penguin-perfmodel's for the 2–4 configs per workload run on FireSim; the full 24-config ranking is being checked on FireSim.** 256x256x32: autotuned takes fewer Atlas cycles than the ranking check, which takes fewer than default, as on penguin-perfmodel. k_proj and perf matmul: autotuned takes fewer than default. With the host fixes the 256x256x32 order is the same (1,524,533 < 5,293,170 < 6,490,411).
- **penguin-perfmodel vs FireSim ratio.** perf matmul default-to-autotuned: 2.81x on FireSim, 2.43x on penguin-perfmodel (penguin-perfmodel only: 488,576 vs 200,990 cycles).
- **Looped vs unrolled on k_proj.** Autotuned 64x64x64 takes 0.9% fewer Atlas cycles than the looped 64x64x32 pick (12,175,154 vs 12,279,739); penguin-perfmodel said 1.3% (1,029,790 vs 1,043,600). No flip.
- **penguin-perfmodel comparison (penguin-perfmodel only).** Default to autotuned penguin-perfmodel cycles: 256x256x32 610,176 -> 277,530 (2.2x), k_proj 1,449,570 -> 1,029,790 (1.41x). FireSim shows a larger gain at 256x256x32 (4.19x) and about the same at k_proj (1.47x).

## 3.3 The penguin-perfmodel-versus-FireSim gap
- **Absolute level.** FireSim cycles are about 12x penguin-perfmodel's. On FireSim the run is DMA-bound: for k_proj autotuned, `dma.active_cycles` 12,157,554 is about equal to the run's cycles, and 1,269,760 bytes in 12.16 million cycles is about 0.104 B/cycle, close to TL100's 0.113 roof. penguin-perfmodel's DRAM is about 1.36 B/cycle [inferred].
- **Consequence.** penguin-perfmodel cycles rank configs well but do not predict the comparison with atlascc. At 256x256x32 penguin-perfmodel put the autotuned kernel at 1.33x the device cycles of atlascc; FireSim gives 1.89x fewer Atlas cycles ‡.
- **In short:** penguin-perfmodel chooses, the FPGA measures.

## 3.4 Limits
- **One run per row.** One kit (256x256x32 autotuned with fixes) was repeated on a second F2 instance and matched to the cycle; the suite R r1 repeats of native-both and of the row-copy fused kit also equal their originals; other rows have no repeat. A different host build around the same device program moves C_atlas by up to 5.0% (K32 fused), 3.7% (K32 native), 1.7% (256x256x32 default), 0.66% (perf matmul native), but only 0.06–0.31% for the tuned kernels (perf matmul 0.31%, k_proj 0.11%, 256x256x32 0.10%); ratios within that range are ties.
- **Interlocked picks are upper bounds on penguin-perfmodel.** Several picks need `--interlocked` in penguin-perfmodel, which is stricter than the chip (the chip stalls a DMA write to a busy bank instead). This affects penguin-perfmodel cycles, not FireSim numbers.
- **Our 256x256 + RNE-bias program does not compile.** The compile stops at atlas-mlir's stream-timing work budget (100,000,000); this is a failure of our program at that block size, not a finding about atlas-mlir. 256x256 compiles for the matmul and matmul-plus-scale variants only; the RNE add costs most of the cycles (matmul + scale about 119 k, with bias 403 k, penguin-perfmodel only). Bias on MXU1 (PR #31, `d799bbd`) addresses it; its 256x256x32 kit ran on FireSim (above).
- **Whole-model autotuning is not done.** Autotuning is reported at kernel level only.

# What is not done yet

- **TinyLlama whole model and attention block.** No Triton point; the whole model needs a checkpoint and the atlas-torchao setup.
- **SmolVLA prefix.** Not buildable by atlascc's Merlin pipeline (atlascc's own README, `docs/perf/results/README.md:74-83`, see section 1.7); only k_proj is a Triton point.
- **Suite P is two kits.** The row-copy packer has not been run on K=2048, K=5632, or the 256x256x32 shapes. Suite P points are not yet scored through `perf`.
- **`merlin-k64`**, and runs with data resident on chip (`kernel_utilization_resident`).
- **More than one run per row.** Only a few kits have a repeat; address-shifted builds are queued.
- **Upstream items, deliberately not filed yet:** (1) the `perf` read-count over-count (2.6); (2) penguin-perfmodel's stricter VMEM bank behaviour; (3) three host items for atlascc: load the device image at bind time, a table-driven FP8 quantize, and a `memcpy`/row-copy path for slots already in tile layout.
- **Softmax** is not an identical-output comparison; keep it out of the identical-output results.

# Future work

- **Inductor input.** `torch.compile(backend="atlas")` input works for linear layers. Real-model norms, activations and RoPE need FP32 loads, program-ID compute and integer index math in our passes.
- Whole-model runs (TinyLlama, SmolVLA prefix) once the checkpoints and flow support them.
- Autotuning with more config axes and a run-to-run noise measurement across several kits.

# Merged triton-atlas changes behind these results

All in `ucb-ee194-tapeout/triton-atlas`, merged 2026-12-04:

| PR | Merge sha on `main` | One line |
|---|---|---|
| #24 | `a33d51b` | Autotune: refused or stopped configs rank last |
| #25 | `27ceca3` | Numerical test of the K32 group kernel (gate for route B kernels) |
| #26 | `6e24809` | Value-checked autotune: configs failing a values check rank last |
| #28 | `c1c5a87` | Infinity and NaN pass through the exact add (fixes masked softmax under `rne`) |
| #29 | `8a1d535` | `keep_k_loop`: keep a K chain as a run-time loop; FireSim-proven |
| #30 | `0d0bb17` | Accept a loaded BF16 tile as a dot accumulator (K=5632 chained kernels) |
| #31 | `d799bbd` | Cheap exact bias: add a column bias on MXU1 after the dot; `bias_on_mxu` default on |
| #32 | `741816d` | Load K-loop tiles from a DRAM panel under `keep_k_loop` (manifest v7); lifts the 128-slot window limit for long-K kernels; off by default, not yet run on FireSim |

Route B itself (the atlas-mlir overlay that puts a Triton program into atlascc's deploy) is local and not pushed; see ``overlays/``.

# Sources

| Source | What we took | Where |
|---|---|---|
| triton-atlas `main` `d799bbd` | compiler options, passes, manifest schema, boundary packer, `npu.py`, finalize handoff, merged PRs | `ucb-ee194-tapeout/triton-atlas`: `python/triton_atlas_backend/compiler.py`, `npu.py`, `boundary.py`, `driver.py`, `schemas/ttatlas.kernel.v6.schema.json`, `lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp`, `lib/Dialect/TTAtlas/Transforms/FinalizeMachineHandoff.cpp` |
| atlas-mlir `79fd101890e` | `--atlas-compile` pipeline, `atlas-emit` format, authored host C, gate, errata check, deployment doc | `ucb-bar/atlas-mlir`: `lib/AtlasPipeline.cpp`, `docs/compiler-pipeline.md`, `docs/deployment.md`, `python/atlas_mlir/deployment_gate.py:441-460`, `deployment_link.py:1024-1029`, `python/atlas_mlir_native/authored_application.py:293-345` |
| atlascc `ac46752` | deploy stack, pinned submodules | `ucb-bar/atlascc` `README.md`, `git submodule status` |
| atlascc `feat/atlas-perf@8c7b151` | `perf` metrics, UART parser, platforms, census code, atlascc's measured TinyLlama run, `perf_kernels:matmul` | `ucb-bar/atlascc`: `docs/perf/METRICS.md`, `METHODOLOGY.md`, `PLATFORMS.md`, `docs/perf/results/summary.md:174-182, 250-266`, `docs/perf/results/README.md:74-83`, `src/atlascc/perf/pmu.py`, `src/atlascc/perf/compiled.py:88-95, 613, 647`, `examples/perf/perf_kernels.py` |
| Merlin `fb6ddf93c`, model2MLIR `2893209d5`, atlas-torchao `eea3fae`, Baremetal-IDE `076e2db` | the native chain | `ucb-bar/merlin`, `ucb-bar/model2MLIR`, atlas-torchao, `ucb-ee194-tapeout/Baremetal-IDE` |
| penguin-perfmodel `bb2d5cd` | the team's Atlas simulator used by the autotuner (`--features rtl-numerics`) | `ucb-ee194-tapeout/penguin-perfmodel` |
| RTL | a two-input vector op on one register reads 64 rows | `tapeout-chipyard@48c3a7d1`, `generators/sp26-atlas-acc@2ae0bef`, `src/main/scala/atlas/vector/VectorEngineTop.scala:94-103`, `VectorFSM.scala:451` |
| atlascc team slides, 2026-12-04 | slide workloads and roofline points (MXU 1.89 / 8 / 56.7 / 993 FLOP/B; VPU 0.0137 / 0.0734 / 1.25) | shared with us by the atlascc team |
| Our FireSim runs, suites I, K, L, M, N, P, R (2026-12-04) | every FireSim number | ``kits.tsv``, ``logs/`` |
