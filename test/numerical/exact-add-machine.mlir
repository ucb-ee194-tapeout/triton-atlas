// REQUIRES: atlas-tools
// RUN: triton-atlas-opt %S/../inputs/stage3/softmax_16.mlir --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual -o %t.softmax.mlir
// RUN: not atlas-opt %t.softmax.mlir --allow-unregistered-dialect --atlas-compile -o /dev/null 2>&1 | FileCheck %s
// RUN: triton-atlas-opt %S/../inputs/stage3/add_50x40_of_64.mlir --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual -o %t.add.mlir
// RUN: not atlas-opt %t.add.mlir --allow-unregistered-dialect --atlas-compile -o /dev/null 2>&1 | FileCheck %s
// RUN: sed 's/^module {/module attributes {ttatlas.add_rounding = "truncate"} {/' %S/../inputs/stage3/softmax_16.mlir \
// RUN:   | triton-atlas-opt --ttatlas-legalize-dtypes --canonicalize --cse --ttatlas-legalize-shapes --ttatlas-assign-slots --convert-triton-to-atlas-virtual \
// RUN:   | atlas-opt --allow-unregistered-dialect --atlas-compile -o /dev/null

// Kernels with the exact add (add_rounding = rne, the default) through atlas-mlir's compile step, which allocates
// registers and schedules. Known failure at the pinned atlas-mlir (still at 79fd101): its register coloring can give two BF16 operands of
// one instruction registers in the same MREG bank (register r is in bank r mod 32, a BF16 tile of color c sits at 2c),
// which the timing check then rejects (atlas-mlir@79fd101:lib/AtlasVirtualAllocation.cpp:699, `2 * colors[value]`
// in colorValues; lib/AtlasTiming.cpp portRequests). Long sequences like the exact add need more than 16 colors and hit it. When the
// pin carries a bank-aware coloring, these RUN lines fail: drop the `not` and the CHECK, so the kernels must compile.
// The same softmax with add_rounding = truncate compiles today.

// CHECK: can never issue: instruction needs MREG bank {{[0-9]+}} twice in one cycle
