# Gluon → Atlas integration contract

## Purpose and boundary

Gluon is Triton's experimental frontend for expressing layout-aware tensor
programs.  Its semantic operations are principally ordinary TTIR (`tt` and
`arith`) operations whose tensor types carry Gluon or TritonGPU layout
encodings; `gluon.set_auto_layout` is the explicit boundary where an
`#gluon.auto_encoding` value receives a concrete distributed layout.

Atlas must not run Triton's upstream `gluon_to_ttgir` pipeline.  That route
resolves Gluon layouts into GPU-specific TTGPU IR, which has thread/warp and
communication semantics Atlas does not implement.  Instead, Atlas accepts the
narrow, statically provable subset of GLIR below, removes frontend layout
metadata, and then runs the existing TTIR-to-Atlas implementation unchanged.

```text
Gluon AST
  → GLIR (`tt`, `arith`, `gluon.set_auto_layout`, encoded tensor types)
  → G0: ttatlas-validate-gluon
  → G1: ttatlas-lower-gluon-layouts-to-ttir
  → Shared Triton TTIR cleanup (including helper inlining)
  → P1 validate TTIR → P2 normalize → P3 TTIR compute to Linalg
  → P5 dtype legalization → P4a–P4d packed tiling
  → P6 slot assignment → P7 Atlas virtual IR
```

This is deliberately different from the retired proposal that introduced a
G2 direct GLIR-to-Linalg bridge.  G1 emits layout-free TTIR, not Linalg.  That
keeps exactly one owner for TTIR normalization, compute lowering, dtype policy,
packing, slots, and Atlas instruction emission.

## G0 — validation

`ttatlas-validate-gluon` is non-mutating.  It establishes that a GLIR module
can be normalized without pretending that GPU layout semantics are Atlas
semantics.

For every `gluon.set_auto_layout`, G0 requires:

* ranked source and result tensors;
* static rank one or two shapes;
* identical logical shape and element type;
* an `#gluon.auto_encoding` source; and
* a concrete result encoding.

G0 also accepts `ttg.convert_layout` with identical source and result shapes
and element types. It rejects other `ttg.*` operations and unknown `gluon.*`
operations.  Diagnostics use the common Atlas unsupported
form and identify both the source operation and Gluon-specific reason.  It
does not reject `#ttg.*` *type attributes*: concrete Gluon layout anchors use
those attributes and G1 removes them.

The initial accepted subset remains intentionally narrow: static layout
anchors and TTIR operations that P1 subsequently accepts.  Shared memory,
barriers, async copies, GPU communication, descriptor operations, dynamic
control flow, and unsupported memory semantics must fail rather than being
silently reinterpreted.  P1 is currently the authoritative inventory for
ordinary TTIR operations; extending G0 with duplicate operation rules is only
appropriate when it improves a Gluon-specific diagnostic.

## G1 — layout erasure

`ttatlas-lower-gluon-layouts-to-ttir` removes ranked tensor encodings from SSA
values, block arguments, function signatures, and type-bearing attributes. It
rebuilds dense tensor constants with their original contents and layout-free
types. G1 preserves regions, terminators, and SSA value flow, replacing
validated `gluon.set_auto_layout` and `ttg.convert_layout` operations with
their sources once their types match.

## Shared passes P1–P7

Once G1 succeeds, Gluon has no special path.  P1 validates supported TTIR; P2
normalizes dots and loops; P3 creates Linalg; P5 selects Atlas compute dtypes;
P4a–P4d pack and tile values; P6 assigns DRAM slots; and P7 emits the ordered
Atlas virtual stream and schema-v2 manifest.  No G0/G1 pass may create Atlas
operations, choose a dtype, pack data, number a slot, or invent a host ABI.

This separation is critical: a mismatch after G1 is a shared-pipeline issue
and must be reproducible with equivalent Triton TTIR.

## Python and CLI entry points

`AtlasBackend.add_stages` registers `Language.GLUON` as:

```text
glir (identity) → ttir (G0 + G1 + shared cleanup) → atlas_virtual (P1–P7)
```

`triton-atlas-opt --ttatlas-gluon-pipeline` starts from GLIR and uses the
same preparation and TTIR cleanup as the Python backend. The cleanup runs
MLIR's inliner with Triton's dialect support after layout erasure and before
Atlas validates TTIR.

Gluon's AST creator calls `backend.get_target_name(options)` before it emits
GLIR.  Atlas supplies the stable offline target name `atlas:<arch>`; without
this hook compilation fails before G0.  Only `Language.GLUON` runs the preparation pipeline before TTIR cleanup.

## Verification gates

1. `test/validate-gluon/anchors.mlir` checks a real AutoLayout anchor is
   accepted by G0 and erased by G1.
2. `test/validate-gluon/region-reduce.mlir` checks a region-bearing
   `tt.reduce`, its block arguments, and its terminator survive G1 with all
   tensor encodings removed.
3. `test/validate-gluon/reject-rank3-anchor.mlir` checks G0 rejects an
   out-of-scope rank-three anchor with an actionable diagnostic.
4. The dense constant and layout conversion fixtures check literal contents,
   SSA replacement, and diagnostics for unsupported GPU operations.
5. `test/from-jit/test_gluon_from_jit.py` compiles Gluon copy, add, masked add,
   row sum, row max, and FP8 matmul to Atlas schema-v2 manifests. It also feeds
   the GLIR for `sum`, `max`, and `zeros` helpers to the standalone CLI.
6. `test/validate-gluon/cli-row-sum.mlir` exercises the standalone pipeline
   with a GLIR reduction helper.
7. The complete repository lit suite exercises the shared pipeline.
