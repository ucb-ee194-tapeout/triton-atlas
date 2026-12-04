# plots/: slide-ready PNGs (drawn from the FireSim TL100 uartlogs in ../logs)

Suite P (2 runs, row-copy host packer) is folded in: plot b shows the row-copy run as the dark "whole run, same host fixes on both sides" bar, the element-loop run hatched, and the group label "SmolVLA k_proj 65x960x320 (real model layer)"; plot c adds an "after row-copy packer" bar for k_proj autotuned. The whole-run lead in plot b follows from fewer launches.

Every image: FLOP/cycle where a roofline is drawn (slides' measured read roof 0.113 B/cycle on each), the caption "FireSim TL100 FPGA, not silicon", its data source on the image, aligned atlascc names. All are drawn by a plotting script (not shipped) from a points table (perf 8c7b151 outputs; suite M rows fold in through the same table).

| PNG | What | Caption on image | Data source |
|---|---|---|---|
| `a-roofline.png` | roofline: atlascc team slide workloads (recorded) and our kernels | FireSim TL100 FPGA, not silicon | perf PMU-only view per run (mfu_atlas x 4,096, OI_pmu); team points from atlascc `docs/perf/figures/figures.json`, `results/summary.md` |
| `b-speedup-vs-native.png` | C_atlas speedup vs native atlascc (the grade), grouped by workload and best first (atlascc perf_kernels matmul first), launches per invocation under each bar, identical-output rows; bars per variant: C_atlas speedup, same-host whole run (suite M both pairs), whole run unfixed route B vs stock native (suite I); second bar: whole run of route B without fixes (suite I) vs stock native; softmax in its own panel "different references" | same | the points table windows (perf) |
| `c-host-overhead-before-after.png` | Route B host overhead removed (fixes 1+2): before/after, C_run and C_atlas in cycles; overhead removal, not a speedup | same | the points table |
| `d-lowering-scorecard.png` | roofline efficiency, traffic.amplification, unit busy (mxu0, mxu1, VPU, DMA), compute utilization (data on chip: pending resident runs) | same | perf kernel-scope and PMU-only views; † = read-row corrected census |
| `e-autotune-model-vs-firesim.png` | autotune configs: model cycles vs FireSim C_atlas, and triton/native ratio in model vs FireSim | same | model: `../kernels/autotune-79fd101/*/*/candidate.json`; FireSim: the points table |
