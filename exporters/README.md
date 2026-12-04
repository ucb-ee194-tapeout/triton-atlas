# exporters/: how each bundle was exported

All exporters run under atlascc's environment (`source <ATLASCC>/activate`) and use the pinned atlas-torchao exporter
(`export_module`, algo `atlas_v1_awq_tile_static`, FP8 weights). Output folder must not exist. Example: `python exp_perf_matmul.py OUT`.

Reference for the deviations below: atlascc feat/atlas-perf 8c7b151 `examples/perf/perf_kernels.py` (a copy is `perf_kernels.py` here, byte-equal) and
atlascc `examples/export_k32.py`.

| Script | Exports | Origin | Deviations |
|---|---|---|---|
| `exp_perf_matmul.py OUT` | `perf_kernels:matmul`, x[1,64,256] @ W[256,512], no bias | atlascc 8c7b151 `perf_kernels.py`; flow of `export_k32.py` | `nn.Linear(256,512,bias=False)` instead of a bare Parameter (the exporter quantizes only `nn.Linear`); BF16 model and inputs; row-group scaling `2**(g%4-2)` on each 32-row weight group (the bundle verifier refuses `panel_not_collapsed_to_per_tensor` otherwise); fixed seeds (weights 17, inputs 41 and 42; perf_kernels draws unseeded); FP8 weights from the exporter |
| `exp2048.py OUT 2048 256` / `OUT 5632 256` | linear 32 x K x 256 with bias and ReLU (K=2048 and K=5632) | atlascc `export_k32.py`, width and output size made arguments | not a perf_kernels workload; row-group scaling `2**(g%4-2)`; fixed seeds 17, 41, 42; BF16 |
| `exp3.py OUT` | `perf_kernels:decoder_layer` (TinyLlama width, seq 32, one layer) | atlascc 8c7b151 `perf_kernels.py` `decoder_layer()` | wrapper module with RoPE cos/sin as BF16 constant buffers (the host computes them in perf_kernels); BF16; row-group scaling `2**(g%4-2)` on every `nn.Linear`; fixed seeds (17, inputs 41 and 42); needs `perf_kernels.py` next to it |
| `exp3s.py OUT` | s512 twin of the decoder layer: hidden 512, intermediate 1408, 8 heads, 1 KV head, head_dim 64, seq 32 | same | four times narrower than TinyLlama so the run fits FireSim's 2 G-cycle cap; otherwise as `exp3.py`. This is the "s512 size" |
| `export_softmax.py OUT` | `softmax(Linear(32,64)(x), -1)` | atlascc `examples/export_k32.py` | the exporter refuses a graph with no quantized weight, so one `nn.Linear` feeds the softmax; weights of rows 32-63 scaled by 4 (two groups with different exponents); inputs clamped to |x| <= 32; BF16; seed 17 |
| `export_k32_256.py OUT` | linear 32 -> 256 at batch 256 (M256 K32 N256), bias, ReLU | atlascc 113e38a `examples/export_k32.py` (copied, changed only the width, batch, factory table and the per-panel scale) | per-panel weight scale `2**(p%3-1)`; batch 256 |
| (none shipped) K32 | linear 32 -> 32, bias, ReLU | atlascc `examples/export_k32.py`, used unchanged: `python <ATLASCC>/examples/export_k32.py OUT` | none |
| `export_smolvla_linear.py OUT vlm_k_proj 65` | SmolVLA `vlm_k_proj` Linear (960 -> 320, no bias) at 65 rows, real checkpoint weights (lerobot/smolvla_base) | atlascc 113e38a `export_k32.py` | checkpoint weights instead of random init; needs the SmolVLA checkpoint in the Hugging Face cache; not an atlascc perf workload (the k_proj rows are named `perf: SmolVLA k_proj` in `kits.tsv` for lack of an atlascc name) |

RoPE cos/sin constants, the s512 size, BF16, fixed seeds and row-group scaling are the deviations the task asked about; each is listed against its script above.
