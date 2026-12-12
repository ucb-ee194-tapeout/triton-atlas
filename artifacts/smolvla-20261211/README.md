# SmolVLA compiled graph artifacts

These are the small graph and verification artifacts from the BWRC SmolVLA run on 2026-12-11.

## Contents

- `graphs/prefix/model.mlir` and `graphs/denoise/model.mlir`: model2MLIR imports used by the Atlas compiler.
- `graphs/*/import.json`: import receipts for the prefix and denoiser graphs.
- `graphs/action_decode/model.mlir` and `receipt.json`: action decoder graph and its source receipt.
- `graphs/export/manifest.json`: exporter manifest binding the captured graphs to the selected model.
- `verification/comparison.json`: compiled replay and independent reference comparison report.

The checkpoint, exported weight tensors, fixtures, and full execution traces are not included. Their digests and the run's detailed artifacts remain in the BWRC scratch directory.

## Verification result

The compiled graph replay passed. Its output actions have shape `[1, 50, 14]` and dataset action SHA-256 `9f73c70cfe3922d126708a8a80fc587111d7b9f54140eec53d20aa9f3c35714c`. The comparison checked 1,723 full-tensor contraction outputs and all 700 action words against the independent reference. The compiled graph matched the eager functional-model trajectory exactly.

Execution used the Atlas functional instruction model on BWRC; it was not a run on physical NPU silicon.
