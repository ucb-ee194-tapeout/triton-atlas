// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// tt.dot other than FP8 E4M3 x FP8 E4M3 into f32: Atlas's MXU takes FP8 tiles, and pass 5 expects Triton's f32 dot
// result (its type labels the MXU's BF16 accumulator). BF16 dot inputs, the common Inductor case, need an FP8
// conversion and a scale-code rule that don't exist yet.

tt.func @bf16(%a: tensor<32x32xbf16>, %b: tensor<32x32xbf16>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
  // expected-error @below {{atlas: unsupported tt.dot: multiplies bf16; Atlas's MXU takes FP8 E4M3 only}}
  // expected-error @below {{failed to legalize operation 'tt.dot' that was explicitly marked illegal}}
  %d = tt.dot %a, %b, %zero : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
  tt.return
}

// -----

tt.func @bf16_acc(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
  // expected-error @below {{atlas: unsupported tt.dot: accumulates in bf16; pass 5 expects Triton's f32 dot result}}
  // expected-error @below {{failed to legalize operation 'tt.dot' that was explicitly marked illegal}}
  %d = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xbf16>
  tt.return
}

// -----

// numerics_profile = reference takes a tt.dot only when its accumulator is a +0 constant or a K loop's iter_arg that
// starts from +0. A sum of two matmuls (Triton's combine merges x1 @ w1 + x2 @ w2 into one accumulator) is refused
// at the second dot: reference rounds each matmul and adds them, and that split is not lowered yet.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @merged_sum(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %d0 = tt.dot %a, %b, %zero : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported tt.dot: numerics rule export/tt.dot:f8.fusion: adds the result of another tt.dot into this accumulator}}
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// A K loop Triton unrolled by 2 has two dots in one iteration: the loop yields the second, not the first, so it is
// no K loop step; it is a merged sum too (refused at the first dot, the first one the check meets).
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @unrolled_loop(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      // expected-error @below {{atlas: unsupported tt.dot: numerics rule export/tt.dot:f8.fusion: adds the result of another tt.dot into this accumulator}}
      %d0 = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d1 : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// Two K loops in a row: the second starts from the first one's sum, which is a link between dots as well.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @two_loops(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %first = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    %second = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %first) -> (tensor<32x32xf32>) : i32 {
      // expected-error @below {{atlas: unsupported tt.dot: numerics rule export/tt.dot:f8.fusion: adds the result of another tt.dot into this accumulator}}
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// A bias as the accumulator: pass 2 would move it to a truncating VPU add after the rules were picked, so reference
// refuses it until the exact BF16 add exists.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    // expected-error @below {{atlas: unsupported tt.dot: numerics rule torch/arith.addf:bf16.result: its accumulator is not a +0 constant or a K loop that starts from +0}}
    %d = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}

// -----

// A K loop whose partial sum another op also reads: the source's partial is f32, Atlas's is BF16.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @partial_sum_read(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %p: !tt.ptr<f32>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %zero) -> (tensor<32x32xf32>) : i32 {
      // expected-error @below {{atlas: unsupported tt.dot: numerics rule export/tt.dot:f8.fusion: another op reads the K loop's partial sum}}
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      %e = arith.addf %s, %d : tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// A K loop that starts from a bias is the same case.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @loop_with_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %k = %c0 to %c4 step %c1 iter_args(%s = %bias) -> (tensor<32x32xf32>) : i32 {
      // expected-error @below {{atlas: unsupported tt.dot: numerics rule torch/arith.addf:bf16.result: its accumulator is not a +0 constant or a K loop that starts from +0}}
      %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// What reference accepts: a K loop that starts from +0, also nested in another loop that starts from +0.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @k_loops(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %acc = scf.for %i = %c0 to %c2 step %c1 iter_args(%o = %zero) -> (tensor<32x32xf32>) : i32 {
      %inner = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %o) -> (tensor<32x32xf32>) : i32 {
        %d = tt.dot %a, %b, %s : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
        scf.yield %d : tensor<32x32xf32>
      }
      scf.yield %inner : tensor<32x32xf32>
    }
    tt.return
  }
}

// -----

// Under isa (the default profile) a merged sum and a bias are accepted: one chain, per triton-atlas/tt.dot:f8.fusion
// (normalize/chains.mlir @dot_plus_dot shows pass 2 turning it into one chain).
module {
  tt.func @isa_sum_and_bias(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>, %bias: tensor<32x32xf32>) {
    %d0 = tt.dot %a, %b, %bias : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    %d1 = tt.dot %a, %b, %d0 : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
    tt.return
  }
}
