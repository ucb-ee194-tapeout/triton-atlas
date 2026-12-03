// RUN: triton-atlas-opt %s --split-input-file --ttatlas-validate-ttir --verify-diagnostics

// Other dtypes the precision policy doesn't take: Atlas loads FP8 E4M3 or BF16 and writes BF16, which the driver
// converts to f32 if the output is f32.

tt.func @f16_load(%p: !tt.ptr<f16>) {
  %ps = tt.splat %p : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
  // expected-error @below {{atlas: unsupported tt.load: loads f16; Atlas loads FP8 E4M3 or BF16 only}}
  // expected-error @below {{failed to legalize operation 'tt.load' that was explicitly marked illegal}}
  %v = tt.load %ps : tensor<32x32x!tt.ptr<f16>>
  tt.return
}

// -----

tt.func @fp8_store(%p: !tt.ptr<f8E4M3FN>, %v: tensor<32x32xf8E4M3FN>) {
  %ps = tt.splat %p : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
  // expected-error @below {{atlas: unsupported tt.store: stores f8E4M3FN; Atlas writes BF16, which the driver converts to f32 only}}
  // expected-error @below {{failed to legalize operation 'tt.store' that was explicitly marked illegal}}
  tt.store %ps, %v : tensor<32x32x!tt.ptr<f8E4M3FN>>
  tt.return
}

// -----

// An f32 constant is accepted only when BF16 holds it exactly (zero, one), since Atlas has no f32 datapath and
// pass 5 would round it. Under reference, f32_arithmetic is refuse by default; under isa it takes
// f32_arithmetic = "refuse" to get the same check (the default there retypes the constant and reports it).
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @constants_reference(%p: !tt.ptr<bf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %one = arith.constant 1.000000e+00 : f32
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse: an f32 constant that BF16 can't hold exactly}}
    %tenth = arith.constant dense<1.000000e-01> : tensor<32x32xf32>
    tt.return
  }
}

// -----

module attributes {ttatlas.f32_arithmetic = "refuse"} {
  tt.func @scalar_constant_isa(%p: !tt.ptr<bf16>) {
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse: an f32 constant that BF16 can't hold exactly}}
    %tenth = arith.constant 1.000000e-01 : f32
    tt.return
  }
}

// -----

// The isa default rounds the constant in pass 5 and reports it, so pass 1 accepts it.
module {
  tt.func @tenth_isa(%p: !tt.ptr<bf16>) {
    %tenth = arith.constant 1.000000e-01 : f32
    tt.return
  }
}

// -----

// numerics_profile = reference refuses a NaN constant, naming triton-atlas/float.nan: its entries state NaN-free
// domains. Under isa a NaN follows the hardware (hw/float.nan, numerics-rules.mlir).
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @nan(%a: tensor<32x32xbf16>) {
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/float.nan: a NaN constant}}
    %nan = arith.constant dense<0x7FC0> : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// torch's max and min treat -0 and +0 as equal, the VPU orders -0 below +0, so a -0 operand is outside the domain.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @max_minus_zero(%a: tensor<32x32xbf16>) {
    %minus_zero = arith.constant dense<-0.000000e+00> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported arith.maximumf: numerics rule torch/arith.maximumf:bf16.result: a -0 constant operand}}
    %r = arith.maximumf %a, %minus_zero : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A -0 reaching a max through tt.splat is outside the domain too.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @max_minus_zero_splat(%a: tensor<32x32xbf16>) {
    %minus_zero = arith.constant -0.000000e+00 : bf16
    %tile = tt.splat %minus_zero : bf16 -> tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported arith.minnumf: numerics rule torch/arith.minnumf:bf16.result: a -0 constant operand}}
    %r = arith.minnumf %a, %tile : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A -0 pad of a masked load that reaches a max is outside the domain too.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @max_minus_zero_pad(%p: !tt.ptr<bf16>, %a: tensor<32xbf16>) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c20 = arith.constant dense<20> : tensor<32xi32>
    %mask = arith.cmpi slt, %r, %c20 : tensor<32xi32>
    %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %pa = tt.addptr %ps, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %other = arith.constant dense<-0.000000e+00> : tensor<32xbf16>
    %x = tt.load %pa, %mask, %other : tensor<32x!tt.ptr<bf16>>
    // expected-error @below {{atlas: unsupported arith.maximumf: numerics rule torch/arith.maximumf:bf16.result: a -0 constant operand}}
    %m = arith.maximumf %a, %x : tensor<32xbf16>
    tt.return
  }
}

// -----

// A -0 that feeds a max reduction (a -0 seed or pad) is outside the domain.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @reduce_max_minus_zero() {
    %minus_zero = arith.constant dense<-0.000000e+00> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported tt.reduce: numerics rule atlas-mlir/tt.reduce:maximumf:bf16.result: a -0 constant operand}}
    %m = "tt.reduce"(%minus_zero) <{axis = 1 : i32}> ({
    ^bb0(%u: bf16, %v: bf16):
      %w = arith.maximumf %u, %v : bf16
      tt.reduce.return %w : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    tt.return
  }
}

// -----

// The same for a min reduction, whose reference rule has the torch authority.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @reduce_min_minus_zero() {
    %minus_zero = arith.constant dense<-0.000000e+00> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported tt.reduce: numerics rule torch/tt.reduce:minimumf:bf16.result: a -0 constant operand}}
    %m = "tt.reduce"(%minus_zero) <{axis = 1 : i32}> ({
    ^bb0(%u: bf16, %v: bf16):
      %w = arith.minimumf %u, %v : bf16
      tt.reduce.return %w : bf16
    }) : (tensor<32x32xbf16>) -> tensor<32xbf16>
    tt.return
  }
}

// -----

// An infinity is refused under reference when a user other than a max or min reads it: exp's rule excludes it.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @inf_into_exp() {
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/float.nan: an infinite constant with a user that is not a max or min}}
    %inf = arith.constant dense<0xFF80> : tensor<32x32xbf16>
    %e = math.exp %inf : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// The same through a masked load: the pad reaches exp (a masked softmax), so it is refused.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @inf_pad_into_exp(%p: !tt.ptr<bf16>) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c20 = arith.constant dense<20> : tensor<32xi32>
    %mask = arith.cmpi slt, %r, %c20 : tensor<32xi32>
    %ps = tt.splat %p : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %pa = tt.addptr %ps, %r : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    // expected-error @below {{atlas: unsupported arith.constant: numerics rule triton-atlas/float.nan: an infinite constant with a user that is not a max or min}}
    %other = arith.constant dense<0xFF80> : tensor<32xbf16>
    %x = tt.load %pa, %mask, %other : tensor<32x!tt.ptr<bf16>>
    %e = math.exp %x : tensor<32xbf16>
    tt.return
  }
}

// -----

// The atlas-mlir table rules state input domains; a constant outside one is refused (data arriving at run time is not
// checked). A denominator of 0, a negative square root, an exp input beyond 80.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @divide_by_zero(%a: tensor<32x32xbf16>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported arith.divf: numerics rule atlas-mlir/arith.divf:bf16.result: a denominator constant other than a positive normal value in [2^-63, 2^63]}}
    %r = arith.divf %a, %zero : tensor<32x32xbf16>
    tt.return
  }
}

// -----

module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @sqrt_negative() {
    %minus = arith.constant dense<-4.000000e+00> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported math.sqrt: numerics rule atlas-mlir/math.sqrt:bf16.result: a constant other than a positive normal value in [2^-63, 2^63]}}
    %r = math.sqrt %minus : tensor<32x32xbf16>
    tt.return
  }
}

// -----

module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @exp_too_large() {
    %big = arith.constant dense<1.000000e+02> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported math.exp: numerics rule atlas-mlir/math.exp:bf16.result: a constant other than a signed zero or a normal value with magnitude at most 80}}
    %r = math.exp %big : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// Under isa, exp2 is exact only on integers in [-133, 88] (hw/math.exp2:bf16.result).
module {
  tt.func @exp2_fraction() {
    %half = arith.constant dense<5.000000e-01> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported math.exp2: numerics rule hw/math.exp2:bf16.result: a constant other than an integer in [-133, 88]}}
    %r = math.exp2 %half : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// atlas-mlir restricts a divide's numerator too: zero or a normal magnitude in [2^-63, 2^63]. 2^100 is outside.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @divide_big_numerator(%b: tensor<32x32xbf16>) {
    %big = arith.constant dense<1.267650e+30> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported arith.divf: numerics rule atlas-mlir/arith.divf:bf16.result: a numerator constant other than a signed zero or a normal value with magnitude in [2^-63, 2^63]}}
    %r = arith.divf %big, %b : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// A zero denominator that reaches the divide through tt.splat.
module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @divide_by_splat_zero(%a: tensor<32x32xbf16>) {
    %zero = arith.constant 0.000000e+00 : bf16
    %tile = tt.splat %zero : bf16 -> tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported arith.divf: numerics rule atlas-mlir/arith.divf:bf16.result: a denominator constant other than a positive normal value in [2^-63, 2^63]}}
    %r = arith.divf %a, %tile : tensor<32x32xbf16>
    tt.return
  }
}

// -----

module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @rsqrt_negative() {
    %minus = arith.constant dense<-1.000000e+00> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported math.rsqrt: numerics rule atlas-mlir/math.rsqrt:bf16.result: a constant other than a positive normal value in [2^-63, 2^63]}}
    %r = math.rsqrt %minus : tensor<32x32xbf16>
    tt.return
  }
}

// -----

module attributes {ttatlas.numerics_profile = "reference"} {
  tt.func @rsqrt_zero() {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xbf16>
    // expected-error @below {{atlas: unsupported math.rsqrt: numerics rule atlas-mlir/math.rsqrt:bf16.result: a constant other than a positive normal value in [2^-63, 2^63]}}
    %r = math.rsqrt %zero : tensor<32x32xbf16>
    tt.return
  }
}

// -----

// An f32 op that the f32 policy retypes to BF16 has the domain of its BF16 isa rule: exp2 of 0.5 is outside it.
module {
  tt.func @exp2_f32_fraction() {
    %half = arith.constant dense<5.000000e-01> : tensor<32x32xf32>
    // expected-error @below {{atlas: unsupported math.exp2: numerics rule hw/math.exp2:bf16.result: a constant other than an integer in [-133, 88]}}
    %r = math.exp2 %half : tensor<32x32xf32>
    tt.return
  }
}
