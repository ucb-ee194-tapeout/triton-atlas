# Penguin26 Triton matmul ReLU handoff

The bundle in `build/hardware/penguin26-matmul-relu-quick/` contains a scratchpad host ELF and a prepacked VMEM image for the numerically verified 32×32 FP8 Triton `matmul_relu`. It uses the existing ATLASKIT region harness to load Atlas IMEM, launch the program, wait for ECALL completion, and check the preload, post-launch window, and output SHA-256 digests. The host entry is `0x08000000`. The chip run is pending.

## Artifacts

| File | Use |
| --- | --- |
| `chip.elf` | RISC-V host executable linked with Baremetal-IDE penguin26 for CHIP. Its loadable bytes end at `0x08003580` and its reserved stack ends at `0x08007c10`, within the first 60 KiB of scratchpad. |
| `window.bin` | 7,168 bytes to load at `0x200C0000`. The FP8 activation and transposed FP8 weight occupy offsets `0x0000` and `0x0800`. The poisoned BF16 output is at `0x1000`, followed by a 1,024-byte guard. |
| `manifest.json` | Input and ELF hashes, load and entry addresses, and exact expected console lines for the kit runners. |
| `program.bin`, `program.json` | 47 compiler-emitted Atlas words, 188 bytes, with the typed instruction fields and selected RTL revision. The exact bytes occur in a loadable ELF segment. |
| `vmem-sims.elf` | SIMS harness with the same Atlas program bytes and window, staged from DRAM at `0x90000000` into VMEM. |
| `expected-window.bin`, `negative-window.bin` | Expected post-launch bytes and a negative input image with the activation tile zeroed. |
| `functional-check.json`, `rtl-decode-audit.json`, `elf-audit.json` | Functional replay, decoder audit, and host ELF placement receipts. |

The bench archive `build/hardware/penguin26-matmul-relu-chip.tar.gz` contains just the ELF, preload image, and launch manifest. The archived ELF and image were checked against the manifest.

The output SHA-256 is `dbeb6dcee5b6c26c6f631a4e99ea7f6da6fd79f427a822f0c410a14f5d71feb5`. The SHA-256 covers the 2,048-byte physical BF16 output slot. The numerical test independently compares the logical BF16 words and their f32 host representation.

## Compiler and harness compatibility

The repository pin `8ee175c8614b517f80048886685a3e4029b98520` rejects VMEM at `AtlasBoundaryABI::read`, with `DRAM bases must be aligned 32-bit selected-memory addresses`. The production Triton options and schema v2 also restrict boundary bases to DRAM. The deployment script takes the generated virtual IR and changes only its boundary address attributes, removing the Triton-only metadata from the compiler input. The original manifest remains in the numerical output and the new placement is recorded in `vmem-slots.json`. The virtual operation body and packed inputs are reused. The external compiler generates the VMEM machine words from that IR. [Repository atlas-mlir pin](https://github.com/ucb-bar/atlas-mlir/tree/8ee175c8614b517f80048886685a3e4029b98520)

The backend-kit pin `7e00f41d9794198c35dec01de565471d556b8be6` includes the VMEM DMA range checks. This bundle uses the separately built `0ef85dbc154868c3f72b155adfc9170ee52b4494`, which accepts DMA in `[0x200C0000, 0x20180000)` and reserves lower VMEM banks for the program. It was built against this workspace’s LLVM `b010a18d2b648cab83c83967ff26b8fde11acdc6`. Compared with the DRAM build, the emitted stream changes only three address-forming LUI words. The emitted code was audited against `Instructions.scala` and `IDecode.scala` at Atlas RTL `0079c0541111197741a231c002e3843fa6f545b2`. [VMEM target contract](https://github.com/ucb-bar/atlas-mlir/blob/0ef85dbc154868c3f72b155adfc9170ee52b4494/include/Atlas/AtlasTarget.h)

The kit and `chip19b-stress` sources are readable under `/bwrcq/C/reednicolas/work-nov10/`. The kit’s `/scratch2/reednicolas/atlas-backend-tools` staging directory is unavailable on bwrcix-3. The `atlas-elf` CLI consumes Merlin application replay data, so the script calls its header and build helpers directly with Triton’s files. It links the kit’s unmodified `share/harness/region_harness.c`, the selected Atlas backend’s `runtime/atlas_host.c`, and Baremetal-IDE at `076e2dbba16f1a0e1c252ca90e39d7a601cd3783`. The harness uses `output_sha256.h` from the kit’s neighboring Merlin checkout at `f9429636c4b659e288ec1b69ad48b3db8e86f7f0`. [Baremetal-IDE penguin26 pin](https://github.com/ucb-bar/Baremetal-IDE/tree/076e2dbba16f1a0e1c252ca90e39d7a601cd3783)

## Reproduce offline

Run from the triton-atlas root. Use fresh output directories. The commands below use the paths from the tested bwrcix-3 build. `riscv-alias` exposes xPack RISC-V GCC/newlib 13.2.0-2 under the `riscv64-unknown-elf-*` names required by Baremetal-IDE. A GCC/newlib toolchain with those names can be placed on `PATH` directly.

```sh
source env.sh
export PATH="$PWD/.venv/bin:$PATH"
ext=/tmp/triton-atlas-hw-deps.Y7a0N2
kit=/bwrcq/C/reednicolas/work-nov10/atlas-backend-kit
merlin=/bwrcq/C/reednicolas/work-nov10/merlin
model=/users/amy.yao/npu-model-eval
model_python=/users/amy.yao/atlas-eval-venv/bin/python

make -j8 build.tools
cmake -S "$ext/atlas-mlir" -B "$ext/atlas-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR="$LLVM_INSTALL_DIR/lib/cmake/mlir" \
  -DCMAKE_C_COMPILER="$LLVM_INSTALL_DIR/bin/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM_INSTALL_DIR/bin/clang++" \
  -DATLAS_NPU_MODEL_ROOT="$model" -DPython3_EXECUTABLE="$model_python"
cmake --build "$ext/atlas-build" -j12 --target atlas-opt atlas-emit

python test/numerical/test_matmul_relu.py --out build/hardware/repro-numerical \
  --model-python "$model_python" --model-root "$model"
export PATH="$ext/riscv-alias:$PATH"
python scripts/package_matmul_relu.py \
  --numerical build/hardware/repro-numerical/90000000 \
  --out build/hardware/repro-penguin26 \
  --atlas-source "$ext/atlas-mlir" --atlas-bin "$ext/atlas-build/bin" \
  --model-python "$model_python" --model-root "$model" \
  --kit "$kit" --baremetal "$ext/Baremetal-IDE" --merlin "$merlin" --with-sim
```

If the temporary dependency trees are gone, extract source archives at the exact commits above into a fresh directory and adjust `ext`. Install the cross toolchain separately. Omit `--with-sim` for a chip-only ELF, or omit all three host paths to stop after the audited machine program, window files, and model replay.

To rebuild the standalone tool and platform source directories on another machine, download the pinned archives into a scratch directory:

```sh
mkdir -p "$ext/atlas-mlir" "$ext/Baremetal-IDE"
curl -fsSL https://codeload.github.com/ucb-bar/atlas-mlir/tar.gz/0ef85dbc154868c3f72b155adfc9170ee52b4494 |
  tar -xz --strip-components=1 -C "$ext/atlas-mlir"
curl -fsSL https://codeload.github.com/ucb-bar/Baremetal-IDE/tar.gz/076e2dbba16f1a0e1c252ca90e39d7a601cd3783 |
  tar -xz --strip-components=1 -C "$ext/Baremetal-IDE"
```

## Offline results

The original numerical test passed 1,024/1,024 at both `0x90000000` and `0x91000000`, with zero guard changes, on npu_model `6eb3894032b4ac0c50a7fe4eef667015e9dfc73b`. The emitted VMEM program reproduced every byte of the 7,168-byte expected window, halted with zero model errors, and gave a different output with the negative input. The replay maps VMEM bus addresses to external sparse memory in npu_model. That checks the program and addresses functionally. The VCS run separately checks SoC VMEM routing. The repository lit suite passed 96/96.

The optional SIMS build uses the same program and window. It checks the output digest and launch status to limit simulator time. The CHIP build checks both full-window digests as well.

The first RTL attempt used the full-window SIMS harness and the kit's standard DRAMSim2 runner. It timed out after 210 seconds with repeated alignment warnings at the HTIF `tohost` address and no harness verdict. An attempt with the simulator's default memory model also timed out with no verdict. Baremetal-IDE's hello-world control passed with the default memory model and observed the Atlas cycle CSR advancing. Logs and receipts are under `build/hardware/rtl/`, `build/hardware/rtl-magic/`, and `build/hardware/rtl-hello/`.

The output-only retry passed with the simulator's default memory model. The harness reported launch return code 0 after 1,005 cycles, printed the expected output SHA-256 and final PASS, and the simulator exited 0. The receipt and console are in `build/hardware/rtl-quick/result.json` and `build/hardware/rtl-quick/vcs.log`. These results cover the SIMS ELF. The CHIP ELF's full-window digests and UART path await the bench run.

For reproduction, use the following command and compare its output against the `vmem-sims` expected lines in the manifest. A VCS runtime license is required.

```sh
elf="$(realpath build/hardware/penguin26-matmul-relu-quick/vmem-sims.elf)"
chipyard=/bwrcq/C/reednicolas/ee194-sp26-chipyard
export VCS_HOME=/tools/synopsys/vcs/W-2024.09-1 VCS_64=1
export LD_LIBRARY_PATH="/users/amy.yao/miniforge3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p build/hardware/repro-rtl
(
  cd build/hardware/repro-rtl
  timeout 210 "$chipyard/sims/vcs/simv-chipyard.harness-EE290GenericIOSimConfig" \
    +permissive +max-cycles=15000000 +ntb_random_seed=1 "+loadmem=$elf" \
    +permissive-off "$elf" > vcs.log 2>&1
)
```

## Bench steps for Nicolas

1. Copy `chip.elf`, `window.bin`, and `manifest.json` together. Use the existing ATLASKIT runner with its `bin/run-chip`, `lib/run_chip.py`, and `share/atlas-soc.cfg` in their original relative locations.
2. At nominal clock and voltage, select the FTDI UART channel and set its baud for the board clock. The harness uses divisor 260. Use `--baud 115200` at 30 MHz or `--baud 384615` at 100 MHz. The runner opens the console, checks both artifact hashes, loads and verifies the window at `0x200C0000`, loads and verifies the ELF, then resumes at `0x08000000`.
3. Run the command below on the bench when authorized. Keep the console and runner logs and record the clock and voltage. A pass requires the preload, launch, full-window, output, and result lines in `manifest.json`. Keep `negative-window.bin` separate. The runner rejects a substitution because it checks the window hash before connecting to the board.

```sh
"$kit/bin/run-chip" --elfs /path/to/penguin26-matmul-relu \
  --only matmul_relu --serial /dev/ttyUSB1 --baud 384615
```
