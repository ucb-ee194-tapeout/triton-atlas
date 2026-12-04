// Test input: relu(x @ w.T + b) for M = 64, N = 48, K = 64 in TorchInductor's pointer arithmetic (grid y 2 by x 2):
// the program IDs scale the 32-row and 32-column offsets; at N = 48 a mask `col < 48` guards W, the bias and the store.
// Hand-written after Inductor's kernel, with 2-D FP8 loads and a 1-D bias where Inductor's forms don't lower yet.
module {
  tt.func public @mlp1(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>) {
    %c32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %cK = arith.constant 64 : i32
    %cstK = arith.constant dense<64> : tensor<32x1xi32>
    %cstN = arith.constant dense<48> : tensor<32x1xi32>
    %cstf = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
    %pidy = tt.get_program_id y : i32
    %pidx = tt.get_program_id x : i32
    %yoff = arith.muli %pidy, %c32 : i32
    %xoff = arith.muli %pidx, %c32 : i32
    %io = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %io_c = tt.expand_dims %io {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %io_r = tt.expand_dims %io {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %ysp = tt.splat %yoff : i32 -> tensor<32x1xi32>
    %yidx = arith.addi %ysp, %io_c : tensor<32x1xi32>
    %xsp = tt.splat %xoff : i32 -> tensor<32x1xi32>
    %xidx = arith.addi %xsp, %io_c : tensor<32x1xi32>
    %xrow = arith.muli %xidx, %cstK : tensor<32x1xi32>
    %yrow = arith.muli %yidx, %cstK : tensor<32x1xi32>
    %yrowb = tt.broadcast %yrow : tensor<32x1xi32> -> tensor<32x32xi32>
    %xrowb = tt.broadcast %xrow : tensor<32x1xi32> -> tensor<32x32xi32>
    %pxa = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %pwa = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<32x32x!tt.ptr<f8E4M3FN>>
    %nm = arith.cmpi slt, %xidx, %cstN : tensor<32x1xi32>
    %nmb = tt.broadcast %nm : tensor<32x1xi1> -> tensor<32x32xi1>
    %zf8 = arith.constant dense<0.000000e+00> : tensor<32x32xf8E4M3FN>
    %acc = scf.for %k0 = %c0 to %cK step %c32 iter_args(%a = %cstf) -> (tensor<32x32xf32>) : i32 {
      %ksp = tt.splat %k0 : i32 -> tensor<1x32xi32>
      %kidx = arith.addi %ksp, %io_r : tensor<1x32xi32>
      %kb = tt.broadcast %kidx : tensor<1x32xi32> -> tensor<32x32xi32>
      %xo = arith.addi %kb, %yrowb : tensor<32x32xi32>
      %xp = tt.addptr %pxa, %xo : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
      %xl = tt.load %xp : tensor<32x32x!tt.ptr<f8E4M3FN>>
      %wo = arith.addi %kb, %xrowb : tensor<32x32xi32>
      %wp = tt.addptr %pwa, %wo : tensor<32x32x!tt.ptr<f8E4M3FN>>, tensor<32x32xi32>
      %wl = tt.load %wp, %nmb, %zf8 : tensor<32x32x!tt.ptr<f8E4M3FN>>
      %wt = tt.trans %wl {order = array<i32: 1, 0>} : tensor<32x32xf8E4M3FN> -> tensor<32x32xf8E4M3FN>
      %d = tt.dot %xl, %wt, %a : tensor<32x32xf8E4M3FN> * tensor<32x32xf8E4M3FN> -> tensor<32x32xf32>
      scf.yield %d : tensor<32x32xf32>
    }
    %xsp1 = tt.splat %xoff : i32 -> tensor<32xi32>
    %bidx = arith.addi %xsp1, %io : tensor<32xi32>
    %bpa = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %bp = tt.addptr %bpa, %bidx : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %cstN1 = arith.constant dense<48> : tensor<32xi32>
    %bm = arith.cmpi slt, %bidx, %cstN1 : tensor<32xi32>
    %bz = arith.constant dense<0.000000e+00> : tensor<32xbf16>
    %bl = tt.load %bp, %bm, %bz : tensor<32x!tt.ptr<bf16>>
    %bf = arith.extf %bl : tensor<32xbf16> to tensor<32xf32>
    %be = tt.expand_dims %bf {axis = 0 : i32} : tensor<32xf32> -> tensor<1x32xf32>
    %bb = tt.broadcast %be : tensor<1x32xf32> -> tensor<32x32xf32>
    %s = arith.addf %bb, %acc : tensor<32x32xf32>
    %m = arith.maximumf %s, %cstf : tensor<32x32xf32>
    %cidx = tt.expand_dims %bidx {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cidxb = tt.broadcast %cidx : tensor<1x32xi32> -> tensor<32x32xi32>
    %cstN2 = arith.constant dense<48> : tensor<32x1xi32>
    %orow = arith.muli %yidx, %cstN2 : tensor<32x1xi32>
    %orowb = tt.broadcast %orow : tensor<32x1xi32> -> tensor<32x32xi32>
    %oo = arith.addi %cidxb, %orowb : tensor<32x32xi32>
    %opa = tt.splat %arg3 : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>>
    %op = tt.addptr %opa, %oo : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %ok = arith.truncf %m : tensor<32x32xf32> to tensor<32x32xbf16>
    %cstN3 = arith.constant dense<48> : tensor<1x32xi32>
    %om = arith.cmpi slt, %cidx, %cstN3 : tensor<1x32xi32>
    %omb = tt.broadcast %om : tensor<1x32xi1> -> tensor<32x32xi1>
    tt.store %op, %ok, %omb : tensor<32x32x!tt.ptr<bf16>>
    tt.return
  }
}
