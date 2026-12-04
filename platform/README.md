# TL100 PMU platform (staged for f2_pmu deploys)

- `platform.json`: the `firesim-atlas-tl100` row of ucb-bar/merlin `examples/designs/atlas/sims/fpga-sim.json` at `fb6ddf93c` (the Merlin that atlascc main `ac46752d1` pins), unchanged.
- `sw/pmu_check-src/`: `tile_pmu_platform.h`, `tile_pmu.h`, `pmu_mmio.h` from the FireSim manager `/scratch/penguin26/rpmu-check/`; their sha256 must equal `build.bundle_sha256` in `platform.json`.
- Use: `ATLAS_F2_PMU_PLATFORM=<this folder>/platform.json` with atlascc's `tools/f2-pmu/build_payload.py`.
