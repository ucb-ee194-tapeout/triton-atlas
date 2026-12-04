# overlays/: local overlays of atlas-mlir's `atlas_mlir_native` package

Base for everything: the `atlas_mlir_native` package installed by atlascc (atlascc ac46752 install, atlas-mlir 79fd101):
`<ATLASCC>/.atlascc/install.*/venv/lib/python3.12/site-packages/atlas_mlir_native` (checked: it is file-for-file the base of `route-b-79.diff`). An overlay is a full copy of that package with our changes, put in front of it with
`PYTHONPATH=<folder that holds atlas_mlir_native>`; with `ATLAS_TRITON_REGION` unset the default path is unchanged.

Every diff here was regenerated with `diff -ruN --exclude=__pycache__ <base>/atlas_mlir_native <overlay>/atlas_mlir_native` from snapshots of the overlay trees
(2026-12-04); their changed lines equal the originally written diffs except `route-b-dlm.diff`, which is newer (the builder changed that overlay after the first diff was written).

Apply a diff to a copy of the base (`-p1` removes the leading `<base>/`):

```bash
mkdir -p work && cp -r <ATLASCC>/.atlascc/install.*/venv/lib/python3.12/site-packages/atlas_mlir_native work/   # base = installed package
cd work && patch -p1 < ../route-b-79.diff                      # then the next diff of the chain, see below
```

Or untar the finished tree: `tar -xzf trees/<name>.tar.gz -C <folder>` gives `<folder>/atlas_mlir_native`.

| Diff | Base (what to apply it to) | What it adds | Final tree | Kits using the tree (count in `kits.tsv`) |
|---|---|---|---|---|
| `route-b-79.diff` | the installed package | route B: `ATLAS_TRITON_REGION` selects a Triton image for the first qlinear (+bias+ReLU), grid support, matmul-only mode, manifest-driven slot packer | `trees/ov79.tar.gz` | route B kits without host fixes (suite I and K): 9 |
| `route-b-79-fix.diff` | `ov79` | host fixes 1+2: memcpy fast path for slots that are a plain copy, row-replicated scale and bias tiles, constant bias tiles prebuilt at publish | `ov79fix` | route B with fixes 1+2 (suite L, M): 10 |
| `route-b-79-both.diff` | `ov79fix` | shared host fixes for native and route B: image load moved to bind, table-driven FP8 quantize | `ov79both` | "both improved" pairs of K32, 256x256, k_proj (suite M): 11 |
| `route-b-v6.diff` | `ov79fix` | manifest schema 6 (bias on MXU1): builds bias, shift and selector slots at publish (`bias_route.py`, copied from triton-atlas d799bbd `python/triton_atlas_backend/boundary.py` lines 41-242) | `ov79v6` | 2 (256x256 bias-on-MXU1, perf matmul fixes-only) |
| `route-b-79-both6.diff` | `ov79both` | the same schema 6 change on top of the shared fixes | `ov79both6` | perf matmul native-both, Triton-both, default-both (suite N): 3 |
| `route-b-dl.diff` | `ov79both6` | reference-evaluator fix: site-id lookup (`reference_eval/export_io.py`), needed for the decoder layer | `ov79dl` | decoder layer native kits: 2 |
| `route-b-dlm.diff` | `ov79dl` | row-copy slot packer ("rowpack") and several Triton regions per application; per-tile kernel lookup fix and de-duplicated slot-table C | `ov79dlm` | rowpack kits (suite P) and the pending decoder Triton kit: 3 |
| `route-b-keyed.diff` | `ov79` | Triton tile images keyed by K segment `(panels, seeded)` (long K, unseeded) | `ov79k` | K=2048: 1 |
| `route-b-seeded.diff` | `ov79k` | seeded segments: native's trailing seed port mapped to the Triton manifest's last `constant_bf16` slot | `ov79k2` | K=5632: 1 |
| `route-b-softmax.diff` | `ov79` | device softmax region and its reference (`TritonSoftmaxRoute`, atlas-mlir's own softmax policy model) | `ov79sm` | softmax: 1 |

Chain: installed -> `ov79` -> {`ov79fix` -> {`ov79both` -> `ov79both6` -> `ov79dl` -> `ov79dlm`, `ov79v6`}, `ov79k` -> `ov79k2`, `ov79sm`}.
Stock native kits (7 rows) use no overlay. `ov79both6` equals `ov79both` plus the schema 6 diff and equals `ov79v6` plus the `route-b-79-both.diff` changes.

sha256 of the shipped trees and rebuilt diffs: `sha256sum trees/*.tar.gz *.diff`.
