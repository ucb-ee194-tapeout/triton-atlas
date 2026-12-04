# Board DDR kit

`chip.elf` is the whole application: host code, the bound inputs, and the resident weights, placed in the
board's DDR by its linker script. `bench/soc.json` is the SoC declaration it was placed against.
`memory-plan.json` describes the measured host exclusion and device window. `loader-manifest.json` describes
ELF loads and weight chunks with their hashes. Loading over SPI on Puffin is assumed: the loader must write every
PT_LOAD segment at its physical address, verify the chunks, clear zero-fill tails, and jump to the ELF entry.
When the declared board host ends a run on tohost (`board_program` in `bench/soc.json`), `main` returning (0 after
`ATLAS COMPLETE`, 1 after a nonzero STATUS) waits for the UART to drain and writes `(code << 1) | 1` to `tohost`;
a 0 code does not mean the hashes match.
`negative/chip.elf` is the expected-fail mutation of one bound input. `reference/output_NNN.bin` and
`negative/negative-evidence/output_NNN.bin` are the bytes each must produce. `atlascc run OUT --simulate` loads
and runs both on the simulated board. `atlascc run OUT` refuses until the board's SPI loader exists, and the kit has
no bench runner.

Packaged simulator qualification requires an atlascc runner that passes the verified kit manifest digest.
Older DDR kits without packaged qualification use the legacy simulator arithmetic.
