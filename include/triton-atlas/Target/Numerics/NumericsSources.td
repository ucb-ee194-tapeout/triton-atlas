// The sources of the numerics spec (Numerics.td): the evidence and choices that decide each rule.
//
// A rule names its sources in Because, a list of the Source records below, so citing a source that does not exist is
// a TableGen error. Numerics.td includes this file after its Authority records; nothing else includes it.
// The build stops when (TableGen asserts in the classes, or tools/numerics-tblgen):
//   1. a rule cites no source;
//   2. a rule cites a source that is not here;
//   3. a source here is cited by no rule;
//   4. none of a rule's sources has the rule's authority (a torch rule cites a torch source, and so on);
//   5. a repo is not pinned to a full 40-character commit; a triton-atlas source (our own choice) instead states the
//      reason;
//   6. a hardware source (authority hw) cites anything but the taped-out RTL or a model built with the rtl-numerics
//      feature, never npu_model.
// The build cannot check that a rule's text says what its sources say. That is the reviewer's job: the generated
// rules table (numerics.md in the build tree) shows each rule next to its sources. make spec.refs checks that every
// ref's file and lines exist at the pinned commit.
//
// Hardware facts cite penguin-perfmodel built with rtl-numerics, which agrees with the Atlas team's RTL fixtures; the
// taped-out RTL wins wherever the two differ.
#ifndef TRITON_ATLAS_TTATLAS_NUMERICS_SOURCES
#define TRITON_ATLAS_TTATLAS_NUMERICS_SOURCES

// A repository that refs point into, pinned to one commit. Pin says which branch or tag the commit was taken from.
// Hardware: rtl (the taped-out RTL) or model (a model of it, which must name the rtl-numerics feature); empty for
// software.
class Repo<string url, string commit, string pin, string hardware = "", list<string> features = []> {
  string Url = url;
  string Commit = commit;
  string Pin = pin;
  string Hardware = hardware;
  list<string> Features = features;
  assert !or(!eq(hardware, ""), !eq(hardware, "rtl"), !eq(hardware, "model")), "Repo " # url # ": Hardware is rtl or model";
}

// A file and line range at the repo's pinned commit, and what it shows.
class Ref<Repo repo, string path, string lines, string claim> {
  Repo Repo = repo;
  string Path = path;
  string Lines = lines;
  string Claim = claim;
}

// One piece of evidence or one choice. Id is how the rules table and the manifest name it: facts keep the spec id
// they had (hw/vpu.tables.result); evidence split from one rule is <rule id>#<authority>. A triton-atlas source sets
// Reason (why, in one sentence); every other source has refs.
class Source<string id, Authority authority, string statement, list<Ref> refs = []> {
  string Id = id;
  Authority Authority = authority;
  string Statement = statement;
  list<Ref> Refs = refs;
  string Reason = "";
  assert !if(!eq(authority.Name, "triton-atlas"), !ne(Reason, ""), !not(!empty(refs))),
      "source " # id # ": a triton-atlas source names its Reason; any other source has refs";
}

// ---- Repos ----
def Repo_atlas_torchao : Repo<"https://github.com/ucb-ee290c/atlas-torchao", "eea3faeedf42bf48673a353e86424443fd7990f4", "branch main">;
def Repo_atlas_mlir : Repo<"https://github.com/ucb-bar/atlas-mlir", "65c8d22c25accea50b544cc5eda6f07b86608149", "branch refactor/incremental-migration">;
def Repo_atlascc : Repo<"https://github.com/ucb-bar/atlascc", "113e38a6dcb97bb55ade1502786b4f4a9a79ac42", "branch main">;
// The atlas-mlir and merlin commits that atlascc pins as submodules at the commit above.
def Repo_atlas_mlir_atlascc_pin : Repo<"https://github.com/ucb-bar/atlas-mlir", "59b2a9331e5488b6c14bc6fdae04b69730756ed3", "atlascc's pin">;
def Repo_merlin_atlascc_pin : Repo<"https://github.com/ucb-bar/merlin", "8d83ef0097afd2fca412ad3d8384b484fabb55cc", "atlascc's pin">;
def Repo_triton : Repo<"https://github.com/triton-lang/triton", "b7ddcf86c095de79527ba3098503e73158bb94bd", "">;
def Repo_penguin_perfmodel : Repo<"https://github.com/ucb-ee194-tapeout/penguin-perfmodel", "bb2d5cdfb085a46ea533e5635ebd7a55ce44b532", "branch main", "model", ["rtl-numerics"]>;
def Repo_sp26_fp_units : Repo<"https://github.com/ucb-ee194-tapeout/sp26-fp-units", "9a0cc09c41ab918a3548580185f39cca8d559e0d", "branch main, the taped-out FP units", "rtl">;
def Repo_pytorch : Repo<"https://github.com/pytorch/pytorch", "70d99e998b4955e0049d13a98d77ae1b14db1f45", "tag v2.11.0">;

// ---- Sources ----

def S_export_tt_dot_f8_encoding_by_export : Source<"export/tt.dot:f8.encoding#export", Auth_export,
    "weight format atlas_e4m3 and its decode rules.",
    [Ref<Repo_atlas_torchao, "src/exporter/atlas_fx_ops.py", "20-25",
         "weight format atlas_e4m3 and its decode rules">]>;

def S_hw_vmatmul_mxu1_result : Source<"hw/vmatmul.mxu1.result", Auth_hw,
    [{MXU1 sums a K32 tile's products and the incoming BF16 partial with 32-bit integer anchor arithmetic (truncating alignment, wrapping accumulation) and rounds to BF16 (nearest even) once per instruction.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/mxu.rs", "67-130",
         [{inner_product_dot: products and BF16 partial aligned to an integer anchor, summed in a wrapping accumulator, rounded once to BF16 (nearest even); 32-bit accumulator at K = 32}]>]>;

def S_hw_vmatmul_mxu1_bias : Source<"hw/vmatmul.mxu1.bias", Auth_hw,
    [{MXU1 truncates each aligned product to the accumulator's width (a 17-bit window below the result's last bit at K = 32), rounds the sum once to BF16 (nearest even), flushes a result with exponent 0 or below to +0 and saturates at 0x7F7F. The same anchor tree is in the RTL: tapeout-chipyard generators/sp26-atlas-acc@2ae0bef src/main/scala/atlas/mxu/ipt/AnchorAccumulationTree.scala:53-132 and src/main/scala/atlas/mxu/FPUtils.scala:184-300.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/mxu.rs", "67-140",
         [{inner_product_dot: truncating alignment (shr), one round-to-nearest-even to BF16, +0 for a result with exponent 0 or below (never -0), saturation at 0x7F7F}]>]>;

def S_hw_vmatmul_mxu1_result_by_atlas_mlir : Source<"hw/vmatmul.mxu1.result#atlas-mlir", Auth_atlas_mlir,
    "MXU1 anchor arithmetic, BF16 RNE readout per instruction.",
    [Ref<Repo_atlas_mlir, "docs/fp8-numerical-contract.md", "75-83",
         "MXU1 anchor arithmetic, BF16 RNE readout per instruction">]>;

def S_hw_mxu_e4m3_decode : Source<"hw/mxu.e4m3.decode", Auth_hw,
    [{The MXU multiplies E4M3 codes as normal numbers with exponent bias 7: a code with exponent field 0 gives a zero product, and exponent field 15 is finite, so 0x7F and 0xFF are +-480.}],
    [Ref<Repo_sp26_fp_units, "src/main/scala/sp26-fp-units/E4M3Mul.scala", "40-67",
         [{E4M3Mul, the multiplier of both MXUs: an exponent field of 0 in either operand gives a zero product; any other code is multiplied as 1.mantissa x 2^(e-7), so 0x7F/0xFF are +-480 (the file header says NaN and subnormal inputs give garbage, with its input asserts commented out; the code zeroes subnormal inputs)}]>,
     Ref<Repo_penguin_perfmodel, "rtl-math/src/mxu.rs", "9-20",
         [{product (E4M3Mul): a zero exponent field in either operand gives a zero product; otherwise the significand is 8 | mantissa, with no NaN case}]>]>;

def S_hw_vmatmul_mxu0_result : Source<"hw/vmatmul.mxu0.result", Auth_hw,
    [{MXU0 rounds after every multiply-add, where MXU1 (hw/vmatmul.mxu1.result) rounds once per instruction.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/mxu.rs", "4-65",
         [{systolic_dot: one custom FMA per K step in K order, each step rounded to BF16 (shift-right-jam)}]>]>;

def S_export_tt_dot_f8_unit_by_export : Source<"export/tt.dot:f8.unit#export", Auth_export,
    [{accumulate.assumed_on_chip is the MXU inner-product tree with BF16 readout; without allowed_mxu the export assumes mxu1 only; default MXU model is ipt.}],
    [Ref<Repo_atlas_torchao, "src/exporter/quant_export.py", "403-409",
         [{accumulate.assumed_on_chip is the MXU inner-product tree with BF16 readout}]>,
     Ref<Repo_atlas_torchao, "src/exporter/quant_export.py", "486-487",
         "without allowed_mxu the export assumes mxu1 only">,
     Ref<Repo_atlas_torchao, "src/mxu/accum_backends.py", "58",
         "default MXU model is ipt">]>;

def S_export_tt_dot_f8_unit_by_atlas_mlir : Source<"export/tt.dot:f8.unit#atlas-mlir", Auth_atlas_mlir,
    [{ipt maps to MXU1; MXU0 has no reviewed family; absent keys mean mxu1.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/policy_derivation.py", "24-38",
         [{ipt maps to MXU1; MXU0 has no reviewed family; absent keys mean mxu1}]>]>;

def S_export_tt_dot_f8_accumulate_by_export : Source<"export/tt.dot:f8.accumulate#export", Auth_export,
    [{K_ORDER text including conv2d and attention; K_ORDER is written only in the allowed_mxu block.}],
    [Ref<Repo_atlas_torchao, "src/exporter/quant_export.py", "432-441",
         "K_ORDER text including conv2d and attention">,
     Ref<Repo_atlas_torchao, "src/exporter/quant_export.py", "480-490",
         "K_ORDER is written only in the allowed_mxu block">]>;

def S_export_tt_dot_f8_accumulate_by_atlas_mlir : Source<"export/tt.dot:f8.accumulate#atlas-mlir", Auth_atlas_mlir,
    "same K order; keys follow an unmerged exporter proposal.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/policy_derivation.py", "28-34",
         "same K order; keys follow an unmerged exporter proposal">]>;

def S_export_tt_dot_f8_fusion_by_export : Source<"export/tt.dot:f8.fusion#export", Auth_export,
    "one exported node per quantized contraction.",
    [Ref<Repo_atlas_torchao, "src/exporter/atlas_fx_ops.py", "1-7",
         "one exported node per quantized contraction">]>;

def S_export_tt_dot_f8_fusion_by_atlas_mlir : Source<"export/tt.dot:f8.fusion#atlas-mlir", Auth_atlas_mlir,
    "an epilogue cannot be silently fused.",
    [Ref<Repo_atlas_mlir, "docs/fp8-numerical-contract.md", "128-129",
         "an epilogue cannot be silently fused">]>;

def S_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse_by_atlas_mlir : Source<"triton-atlas/tt.dot:bf16.support@dot_bf16_operands=refuse#atlas-mlir", Auth_atlas_mlir,
    [{host BF16 linear with ascending-K f32 accumulation; f32 matmul on MXU0 only after encoding to E4M3, a declared change.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/source_bf16_linear.py", "1-13",
         "host BF16 linear with ascending-K f32 accumulation">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/application_precision.py", "17",
         [{f32 matmul on MXU0 only after encoding to E4M3, a declared change}]>]>;

def S_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse_by_hw : Source<"triton-atlas/tt.dot:bf16.support@dot_bf16_operands=refuse#hw", Auth_hw,
    [{matmul takes FP8 (u8) operands and returns BF16; MXU instructions are FP8 weights and activations (E4M3 products, mxu.rs:1-2).}],
    [Ref<Repo_penguin_perfmodel, "src/isa/numerics/rtl.rs", "75-85",
         [{matmul takes FP8 (u8) operands and returns BF16; MXU instructions are FP8 weights and activations (E4M3 products, mxu.rs:1-2)}]>]>;

def S_torch_arith_truncf_f32_bf16_result_by_atlas_mlir : Source<"torch/arith.truncf:f32->bf16.result#atlas-mlir", Auth_atlas_mlir,
    "f32 activations first round to BF16 with RNE.",
    [Ref<Repo_atlas_mlir, "docs/fp8-numerical-contract.md", "53",
         "f32 activations first round to BF16 with RNE">]>;

def S_torch_arith_extf_bf16_f32_result_by_atlas_mlir : Source<"torch/arith.extf:bf16->f32.result#atlas-mlir", Auth_atlas_mlir,
    [{bf16-to-f32-exact-v1; widening shifts the bits; NaN admission check.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/exact_float_device.py", "18",
         "bf16-to-f32-exact-v1">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/float_virtual.py", "171-182",
         "widening shifts the bits; NaN admission check">]>;

def S_triton_atlas_cast_other_support_by_atlas_mlir : Source<"triton-atlas/cast.other.support#atlas-mlir", Auth_atlas_mlir,
    "declared dtypes i8, i32, i64, bf16, f32, fp8_e4m3.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/compiler_interface.py", "111-112",
         "declared dtypes i8, i32, i64, bf16, f32, fp8_e4m3">]>;

def S_hw_vadd_bf16_result : Source<"hw/vadd.bf16.result", Auth_hw,
    [{VPU add and subtract compute in FP32 and keep the upper 16 bits (truncation, not BF16 rounding).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "31-38,153-155",
         [{add and sub are an FP32 sum, truncated to the upper 16 bits; NaN becomes 0x7FC0}]>,
     Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "31-38,153-155",
         [{add and sub are an FP32 sum, truncated to the upper 16 bits; NaN becomes 0x7FC0}]>]>;

def S_torch_arith_addf_bf16_result_by_atlas_mlir : Source<"torch/arith.addf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{source add becomes one device add under an exact-FP32-sum domain; exact RNE add from the truncating add plus correction; the correction's VPU sequence; admitted domain; FP32 RNE then BF16 chop is a different operation.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/graph_precision.py", "375-390",
         [{source add becomes one device add under an exact-FP32-sum domain}]>,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/qualified_rne_add.py", "1-31",
         "exact RNE add from the truncating add plus correction">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/qualified_rne_add.py", "171-216",
         "the correction's VPU sequence">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/qualified_rne_add.py", "49-58",
         "admitted domain">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/numerical_contracts.py", "307",
         "FP32 RNE then BF16 chop is a different operation">]>;

def S_torch_arith_subf_bf16_result_by_atlas_mlir : Source<"torch/arith.subf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{exact RNE add from the truncating add plus correction; the correction's VPU sequence; admitted domain; FP32 RNE then BF16 chop is a different operation.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/qualified_rne_add.py", "1-31",
         "exact RNE add from the truncating add plus correction">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/qualified_rne_add.py", "171-216",
         "the correction's VPU sequence">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/qualified_rne_add.py", "49-58",
         "admitted domain">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/numerical_contracts.py", "307",
         "FP32 RNE then BF16 chop is a different operation">]>;

def S_hw_vmul_bf16_result : Source<"hw/vmul.bf16.result", Auth_hw,
    "VPU mul rounds to the nearest BF16, ties to even.",
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "40-43,157-163",
         [{mul is the FP32 product rounded to nearest even, NaN to 0x7FC0}]>,
     Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "40-43,157-163",
         [{mul is the FP32 product rounded to nearest even, NaN to 0x7FC0}]>]>;

def S_torch_arith_mulf_bf16_result_by_hw : Source<"torch/arith.mulf:bf16.result#hw", Auth_hw,
    [{mul is the FP32 product rounded to nearest even, NaN to 0x7FC0; canonical NaN 0x7FC0 (HardFloat default NaN).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "40-43,157-163",
         [{mul is the FP32 product rounded to nearest even, NaN to 0x7FC0}]>,
     Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "12-13,157-163",
         "canonical NaN 0x7FC0 (HardFloat default NaN)">]>;

def S_hw_vpu_tables_result : Source<"hw/vpu.tables.result", Auth_hw,
    [{exp, exp2, reciprocal, sqrt and the other unary ops are exhaustive RTL lookup tables, approximations of torch's functions. sqrt ignores the sign (sqrt(-4) = 2). exp is wrong far below its admitted range.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "15-71",
         [{unary lane boxes are exhaustive RTL tables (11 .bin files, 2 x 65,536 bytes each), indexed by the raw code}]>,
     Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/sqrt.bin", "",
         "RTL sqrt table maps 0xC080 (-4) to 0x4000 (2)">]>;

def S_hw_vpu_tables_result_by_atlas_mlir : Source<"hw/vpu.tables.result#atlas-mlir", Auth_atlas_mlir,
    "LUT approximations versus torch.",
    [Ref<Repo_atlas_mlir, "docs/hardware-status.md", "150",
         "LUT approximations versus torch">]>;

def S_atlas_mlir_arith_divf_bf16_result_by_atlas_mlir : Source<"atlas-mlir/arith.divf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{f32 division becomes a BF16 reciprocal LUT and multiply; policy name for LUT divide and rsqrt; the three reciprocal ranges.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/graph_precision.py", "472",
         "f32 division becomes a BF16 reciprocal LUT and multiply">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/pointwise_math.py", "23",
         "policy name for LUT divide and rsqrt">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/binding.py", "142-153",
         "the three reciprocal ranges">]>;

def S_atlas_mlir_math_rsqrt_bf16_result_by_atlas_mlir : Source<"atlas-mlir/math.rsqrt:bf16.result#atlas-mlir", Auth_atlas_mlir,
    "LUT divide and rsqrt policy; rsqrt as sqrt then reciprocal.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/pointwise_math.py", "23-30",
         "LUT divide and rsqrt policy">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/pointwise_math.py", "155-158",
         "rsqrt as sqrt then reciprocal">]>;

def S_derived_math_exp_bf16_result_by_torch : Source<"derived/math.exp:bf16.result#torch", Auth_derived,
    [{Measured over all 65,536 BF16 codes: the RTL exp table equals torch.exp on BF16 (torch 2.11.0+cpu, which equals the f32 exp rounded to BF16 to nearest even; 2.10.0+cpu gives the same counts) on 33,586 of the 33,860 codes of atlas-mlir's general exp lane (normal inputs in [-80, 80] and signed zero). The other 274 differ by exactly 1 ulp. atlas-mlir's port of the exp datapath equals the table on all 33,860 codes.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/exp.bin", "",
         [{the RTL exp table, 65,536 little-endian u16 entries indexed by the raw BF16 code}]>,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/exp_lane.py", "1-62",
         [{the exp lane: truncate to Q9.12, multiply by log2(e), 32-entry 2^(i/32) table with interpolation, round to BF16; refuses inputs outside the domain}]>]>;

def S_atlas_mlir_math_exp_bf16_result_by_atlas_mlir : Source<"atlas-mlir/math.exp:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{general lane domain; out-of-domain input raises; standalone source exp domain; declared a diagnostic precision change; non-positive variant.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/exp_lane.py", "7-9",
         "general lane domain">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/exp_lane.py", "59-62",
         "out-of-domain input raises">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/source_exp.py", "12-13",
         "standalone source exp domain">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/source_exp.py", "31",
         "declared a diagnostic precision change">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/bf16_domains.py", "83-96",
         "non-positive variant">]>;

def S_atlas_mlir_math_tanh_bf16_result_by_atlas_mlir : Source<"atlas-mlir/math.tanh:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{port of the RTL tanh, not tanh rounded once; exactly one at |x| >= 4; domain is every finite BF16 code; source f32 tanh not admitted automatically.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/tanh_lane.py", "5-7",
         "port of the RTL tanh, not tanh rounded once">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/tanh_lane.py", "25-26",
         "exactly one at |x| >= 4">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/binding.py", "158-160",
         "domain is every finite BF16 code">,
     Ref<Repo_atlas_mlir, "docs/native-merlin-binding.md", "338-339",
         "source f32 tanh not admitted automatically">]>;

def S_atlas_mlir_math_tanh_bf16_result_by_hw : Source<"atlas-mlir/math.tanh:bf16.result#hw", Auth_hw,
    [{exhaustive RTL tanh table (65,536 entries); 0x4080 (4) -> 0x3F80, 0x4040 (3) -> 0x3F7F.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/tanh.bin", "",
         [{exhaustive RTL tanh table (65,536 entries); 0x4080 (4) -> 0x3F80, 0x4040 (3) -> 0x3F7F}]>]>;

def S_torch_arith_negf_bf16_result_by_atlas_mlir : Source<"torch/arith.negf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    "bf16_neg is bf16-sign-bit-flip-v1.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/exact_float_device.py", "18-21",
         "bf16_neg is bf16-sign-bit-flip-v1">]>;

def S_torch_arith_negf_bf16_result_by_hw : Source<"torch/arith.negf:bf16.result#hw", Auth_hw,
    [{Vector (0x57) instructions are all `.bf16` or raw-bit moves; no compare, select, bitwise, negate or abs, and no FP32/f32 arithmetic; mul is the FP32 product rounded to nearest even, NaN to 0x7FC0 (neg as x times 0xBF80).}],
    [Ref<Repo_penguin_perfmodel, "src/isa/instructions.rs", "61-85",
         [{Vector (0x57) instructions are all `.bf16` or raw-bit moves; no compare, select, bitwise, negate or abs, and no FP32/f32 arithmetic}]>,
     Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "12-13,40-43,153-163",
         [{mul is the FP32 product rounded to nearest even; HardFloat's default NaN is the canonical 0x7FC0, so a NaN operand gives 0x7FC0 (neg as x times 0xBF80)}]>]>;

def S_triton_atlas_math_absf_bf16_support_by_hw : Source<"triton-atlas/math.absf:bf16.support#hw", Auth_hw,
    [{Vector (0x57) instructions are all `.bf16` or raw-bit moves; no compare, select, bitwise, negate or abs, and no FP32/f32 arithmetic.}],
    [Ref<Repo_penguin_perfmodel, "src/isa/instructions.rs", "61-85",
         [{Vector (0x57) instructions are all `.bf16` or raw-bit moves; no compare, select, bitwise, negate or abs, and no FP32/f32 arithmetic}]>]>;

def S_hw_vmaximum_bf16_compare : Source<"hw/vmaximum.bf16.compare", Auth_hw,
    [{min and max compare raw bits in a total order (NaN and signed zero included), not torch's numeric order.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "45-52,165-168",
         [{min/max on the ordered-bit total order (negative: all bits flipped; positive: sign flipped); a tie keeps the second operand}]>]>;

def S_torch_arith_maximumf_bf16_result_by_atlas_mlir : Source<"torch/arith.maximumf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{device max admits all codes with the raw-bit total order; total-order key; a tie keeps the right operand.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/binding.py", "170-172",
         "device max admits all codes with the raw-bit total order">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/reference.py", "616-636",
         "total-order key; a tie keeps the right operand">]>;

def S_torch_arith_minimumf_bf16_result_by_atlas_mlir : Source<"torch/arith.minimumf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    "total-order key; a tie keeps the right operand.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/reference.py", "616-636",
         "total-order key; a tie keeps the right operand">]>;

def S_atlas_mlir_math_sqrt_bf16_result_by_atlas_mlir : Source<"atlas-mlir/math.sqrt:bf16.result#atlas-mlir", Auth_atlas_mlir,
    "admitted codes 0x2000..0x5F00; sqrt used inside rsqrt.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/sqrt_lane.py", "17-25",
         "admitted codes 0x2000..0x5F00">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/pointwise_math.py", "155-158",
         "sqrt used inside rsqrt">]>;

def S_triton_atlas_math_exp2_bf16_support_by_atlas_mlir : Source<"triton-atlas/math.exp2:bf16.support#atlas-mlir", Auth_atlas_mlir,
    "VEXP2 checked on integer inputs only.",
    [Ref<Repo_atlas_mlir, "docs/hardware-status.md", "75",
         "VEXP2 checked on integer inputs only">]>;

def S_triton_atlas_math_log_bf16_support_by_atlas_mlir : Source<"triton-atlas/math.log:bf16.support#atlas-mlir", Auth_atlas_mlir,
    "VSIN, VCOS, VLOG2 untested.",
    [Ref<Repo_atlas_mlir, "docs/hardware-status.md", "78",
         "VSIN, VCOS, VLOG2 untested">]>;

def S_triton_atlas_tt_clampf_bf16_support_by_atlas_mlir : Source<"triton-atlas/tt.clampf:bf16.support#atlas-mlir", Auth_atlas_mlir,
    "the BF16 sign clamp is refused at -0 and NaN.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/graph_precision.py", "473-475",
         "the BF16 sign clamp is refused at -0 and NaN">]>;

def S_hw_vredsum_row_bf16_result : Source<"hw/vredsum.row.bf16.result", Auth_hw,
    [{row_sum is a pairwise FP32 tree with one final round to nearest.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "73-80",
         [{row sum: balanced FP32 tree over neighbouring pairs, one rounding to nearest even; NaN 0x7FC0}]>]>;

def S_atlas_mlir_tt_reduce_addf_bf16_result_by_atlas_mlir : Source<"atlas-mlir/tt.reduce:addf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{seeded tile sum, left to right, chop; standalone reduction needs a +0 initializer; softmax denominator is the first sum, then truncating adds left to right.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/reduction.py", "43",
         "seeded tile sum, left to right, chop">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/graph_precision.py", "274-279",
         "standalone reduction needs a +0 initializer">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/reference_eval/placed_device.py", "347-349",
         [{softmax denominator is the first sum, then truncating adds left to right}]>]>;

def S_atlas_mlir_tt_reduce_maximumf_bf16_result_by_atlas_mlir : Source<"atlas-mlir/tt.reduce:maximumf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    [{source row max becomes row_max_bf16 from a -inf initializer; device row max and element-wise combine max; element-wise max/min on the host in the reference; element-wise max/min on the host in the reference.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/graph_precision.py", "391-411",
         "source row max becomes row_max_bf16 from a -inf initializer">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/row_softmax.py", "69-70",
         "device row max and element-wise combine max">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/reference_eval/host.py", "27",
         "element-wise max/min on the host in the reference">,
     Ref<Repo_atlas_mlir, "python/atlas_mlir_native/reference_eval/host.py", "36",
         "element-wise max/min on the host in the reference">]>;

def S_torch_tt_reduce_minimumf_bf16_result_by_atlas_mlir : Source<"torch/tt.reduce:minimumf:bf16.result#atlas-mlir", Auth_atlas_mlir,
    "VREDMIN.ROW works; checked on finite values.",
    [Ref<Repo_atlas_mlir, "docs/hardware-status.md", "88",
         "VREDMIN.ROW works; checked on finite values">]>;

def S_derived_kchain_bound_by_atlas_mlir : Source<"derived/kchain.bound#atlas-mlir", Auth_atlas_mlir,
    "admitted readout domain and proof.",
    [Ref<Repo_atlas_mlir, "docs/already-quantized-k32-domain.md", "3-6",
         "admitted readout domain and proof">]>;

def S_hw_tt_dot_f8_seed_by_hw : Source<"triton-atlas/tt.dot:f8.seed#hw", Auth_hw,
    [{vmatmul starts from +0 (zeros, :351-355), vmatmul.acc from the accumulator, vmatpush.acc.bf16 writes the BF16 tile into the accumulator, vmatpush.acc.fp8 writes from_fp8 at scale 127.}],
    [Ref<Repo_penguin_perfmodel, "src/isa/isa_definition.rs", "329-338,346-355",
         [{vmatmul starts from +0 (zeros, :351-355), vmatmul.acc from the accumulator, vmatpush.acc.bf16 writes the BF16 tile into the accumulator, vmatpush.acc.fp8 writes from_fp8 at scale 127}]>]>;

def S_triton_atlas_tt_dot_f8_bias_fold_bias_into_dot_false_by_export : Source<"triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=false#export", Auth_export,
    "bias added after the output rescale, in the layer dtype.",
    [Ref<Repo_atlas_torchao, "src/exporter/quant_export.py", "563-566",
         "bias added after the output rescale, in the layer dtype">]>;

def S_hw_vpack_bf16_fp8_result : Source<"hw/vpack.bf16.fp8.result", Auth_hw,
    [{PACK divides by 2^s and rounds the significand to nearest even. Values below the minimum normal, BF16 zero, subnormals and NaN become +0. Values saturate at +-448, infinities included. Zero signs and NaN payloads are not preserved.}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "87-135",
         [{FP8 converters: to_fp8 (vpack) divides by scale, rounds to nearest even, saturates to +-448, flushes zero/subnormal/NaN/below 2^-6 to +0; acc_to_fp8 (vmatpop) and from_fp8 (unpack)}]>]>;

def S_hw_vpack_bf16_fp8_result_by_atlas_mlir : Source<"hw/vpack.bf16.fp8.result#atlas-mlir", Auth_atlas_mlir,
    "rounding, flush to +0, saturation.",
    [Ref<Repo_atlas_mlir, "docs/fp8-numerical-contract.md", "52-57",
         "rounding, flush to +0, saturation">]>;

def S_triton_atlas_tt_dot_bf16_result_dot_bf16_operands_quantize_fp8_by_hw : Source<"triton-atlas/tt.dot:bf16.result@dot_bf16_operands=quantize_fp8#hw", Auth_hw,
    [{vpack.bf16.fp8 / vunpack.fp8.bf16: FP8 row k holds BF16 rows 2k and 2k+1 of the pair, divided (pack) or multiplied (unpack) by the scale.}],
    [Ref<Repo_penguin_perfmodel, "src/isa/isa_definition.rs", "171-184",
         [{vpack.bf16.fp8 / vunpack.fp8.bf16: FP8 row k holds BF16 rows 2k and 2k+1 of the pair, divided (pack) or multiplied (unpack) by the scale}]>]>;

def S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton : Source<"triton-atlas/f32.result@f32_arithmetic=bf16#triton", Auth_triton,
    [{dot out_dtype=bfloat16 is unsupported; use float32 and cast.}],
    [Ref<Repo_triton, "python/triton/language/semantic.py", "1606-1608",
         "dot out_dtype=bfloat16 is unsupported; use float32 and cast">]>;

def S_hw_tt_reduce_maximumf_bf16_result_by_hw : Source<"triton-atlas/tt.reduce:maximumf:bf16.result#hw", Auth_hw,
    [{amin/amax reduce with the total-order min/max; the order is total, so the reduction order does not matter.}],
    [Ref<Repo_penguin_perfmodel, "src/isa/numerics/rtl.rs", "42-50",
         [{amin/amax reduce with the total-order min/max; the order is total, so the reduction order does not matter}]>]>;

def S_hw_math_exp_bf16_result_exp_clamp_false_by_hw : Source<"hw/math.exp:bf16.result@exp_clamp=false#hw", Auth_hw,
    [{RTL exp table: 0xC3A8 (-336) -> 0x7F80 (+inf), 0xC47A (-1000) -> 0x50C5, 0xFF80 (-inf) -> 0x0000 (read from the .bin).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/exp.bin", "",
         [{RTL exp table: 0xC3A8 (-336) -> 0x7F80 (+inf), 0xC47A (-1000) -> 0x50C5, 0xFF80 (-inf) -> 0x0000 (read from the .bin)}]>]>;

def S_triton_atlas_math_exp_bf16_result_exp_clamp_true_by_hw : Source<"triton-atlas/math.exp:bf16.result@exp_clamp=true#hw", Auth_hw,
    [{RTL exp table maps 0xC348 (-200) to 0x0000 (+0) (read from the .bin).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/exp.bin", "",
         [{RTL exp table maps 0xC348 (-200) to 0x0000 (+0) (read from the .bin)}]>]>;

def S_hw_math_exp2_bf16_result_by_hw : Source<"hw/math.exp2:bf16.result#hw", Auth_hw,
    [{RTL exp2 table: exact 2^n for integers n in [-133, 88] (re-checked on the 221 nonzero integer codes in range); +inf for n = 89 (0x42B2) and 127 (0x42FE).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/exp2.bin", "",
         [{RTL exp2 table: exact 2^n for integers n in [-133, 88] (re-checked on the 221 nonzero integer codes in range); +inf for n = 89 (0x42B2) and 127 (0x42FE)}]>]>;

def S_hw_arith_divf_bf16_result_by_hw : Source<"triton-atlas/arith.divf:bf16.result#hw", Auth_hw,
    "exhaustive RTL reciprocal table (rcp(+0) = 0x7F80).",
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/rcp.bin", "",
         "exhaustive RTL reciprocal table (rcp(+0) = 0x7F80)">]>;

def S_hw_math_sqrt_bf16_result_by_hw : Source<"hw/math.sqrt:bf16.result#hw", Auth_hw,
    "RTL sqrt table maps 0xC080 (-4) to 0x4000 (2).",
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/sqrt.bin", "",
         "RTL sqrt table maps 0xC080 (-4) to 0x4000 (2)">]>;

def S_hw_math_rsqrt_bf16_result_by_hw : Source<"triton-atlas/math.rsqrt:bf16.result#hw", Auth_hw,
    [{unary instructions: vmov, vrecip, vexp, vexp2, vsquare, vcube, vrelu, vsin, vcos, vtanh, vlog2, vsqrt (and vpack/vunpack); no reciprocal square root.}],
    [Ref<Repo_penguin_perfmodel, "src/isa/instructions.rs", "72-85",
         [{unary instructions: vmov, vrecip, vexp, vexp2, vsquare, vcube, vrelu, vsin, vcos, vtanh, vlog2, vsqrt (and vpack/vunpack); no reciprocal square root}]>]>;

def S_hw_math_tanh_bf16_result_by_hw : Source<"hw/math.tanh:bf16.result#hw", Auth_hw,
    "exhaustive RTL tanh table.",
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/tanh.bin", "",
         "exhaustive RTL tanh table">]>;

def S_hw_math_tanh_bf16_result_by_atlas_mlir : Source<"hw/math.tanh:bf16.result#atlas-mlir", Auth_atlas_mlir,
    "port of the RTL tanh, not tanh rounded once.",
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/tanh_lane.py", "5-7",
         "port of the RTL tanh, not tanh rounded once">]>;

def S_triton_atlas_tt_reduce_addf_bf16_result_seed : Source<"triton-atlas/tt.reduce:addf:bf16.result#seed", Auth_triton_atlas,
    [{A row sum starts from a +0 seed tile, as atlas-mlir's reduce_sum does; it costs one VPU add per row, and the only result that changes is an all -0 row, which becomes +0 instead of -0.}],
    [Ref<Repo_atlas_mlir, "python/atlas_mlir_native/reduction.py", "201-211",
         "reduce_sum takes a seed tile as its second input">]> {
  let Reason = "The row sum follows atlas-mlir's reduce_sum, which starts every row sum from a +0 seed.";
}

def S_hw_float_nan_by_hw : Source<"hw/float.nan#hw", Auth_hw,
    [{canonical NaN 0x7FC0 (add, sub, mul, sums); unary tables return stored outputs (lib.rs:54-71); pack flushes NaN to +0 and saturates infinities (lib.rs:111-135).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/lib.rs", "12-13,153-163",
         [{canonical NaN 0x7FC0 (add, sub, mul, sums); unary tables return stored outputs (lib.rs:54-71); pack flushes NaN to +0 and saturates infinities (lib.rs:111-135)}]>]>;

def S_triton_atlas_tt_extern_elementwise___nv_expf_f32_result_by_triton : Source<"triton-atlas/tt.extern_elementwise:__nv_expf:f32.result#triton", Auth_triton,
    "libdevice.exp on fp32 is the extern __nv_expf.",
    [Ref<Repo_triton, "third_party/nvidia/language/cuda/libdevice.py", "1156-1159",
         "libdevice.exp on fp32 is the extern __nv_expf">]>;

def S_triton_atlas_tt_extern_elementwise___nv_rsqrtf_f32_result_by_triton : Source<"triton-atlas/tt.extern_elementwise:__nv_rsqrtf:f32.result#triton", Auth_triton,
    "libdevice.rsqrt on fp32 is the extern __nv_rsqrtf.",
    [Ref<Repo_triton, "third_party/nvidia/language/cuda/libdevice.py", "95-98",
         "libdevice.rsqrt on fp32 is the extern __nv_rsqrtf">]>;

def S_triton_atlas_tt_extern_elementwise_other_support_by_triton : Source<"triton-atlas/tt.extern_elementwise:other.support#triton", Auth_triton,
    "libdevice functions lower to named __nv_* externs.",
    [Ref<Repo_triton, "third_party/nvidia/language/cuda/libdevice.py", "95-98",
         "libdevice functions lower to named __nv_* externs">]>;

def S_triton_atlas_float_nan_by_atlas_mlir : Source<"triton-atlas/float.nan#atlas-mlir", Auth_atlas_mlir,
    "NaN and infinity keep source-specific handling.",
    [Ref<Repo_atlas_mlir, "docs/fp8-numerical-contract.md", "131-133",
         "NaN and infinity keep source-specific handling">]>;

def S_export_tt_dot_f8_result_by_export : Source<"export/tt.dot:f8.result#export", Auth_export,
    [{a power-of-two scale commutes with the fp32 accumulation and the one BF16 output rounding.}],
    [Ref<Repo_atlas_torchao, "src/exporter/atlas_fx_ops.py", "27-32",
         [{a power-of-two scale commutes with the fp32 accumulation and the one BF16 output rounding}]>]>;

def S_triton_atlas_tt_load_masked_result_by_triton : Source<"triton-atlas/tt.load:masked.result#triton", Auth_triton,
    "a masked-off lane of tl.load returns `other`.",
    [Ref<Repo_triton, "python/triton/language/core.py", "2440",
         "a masked-off lane of tl.load returns `other`">]>;

def S_triton_atlas_tt_store_f32_result_by_triton : Source<"triton-atlas/tt.store:f32.result#triton", Auth_triton,
    "tl.store.",
    [Ref<Repo_triton, "python/triton/language/core.py", "2480",
         "tl.store">]>;

def S_triton_atlas_scf_for_result_by_triton : Source<"triton-atlas/scf.for.result#triton", Auth_triton,
    "tl.range, the loop Triton lowers to scf.for.",
    [Ref<Repo_triton, "python/triton/language/core.py", "3665",
         "tl.range, the loop Triton lowers to scf.for">]>;

def S_export_e8m0_encoding : Source<"export/e8m0.encoding", Auth_export,
    [{A power-of-two exponent e is carried as the E8M0 code 127 + e. A raw PACK code c has effective exponent min(c - 127, 127): code 0 means 2^-127, not zero, and codes 254 and 255 both mean 2^127.}],
    [Ref<Repo_atlas_torchao, "src/exporter/tile_native.py", "30-33",
         [{E8M0 code = 127 + exponent; the exporter's note that lowerPack admits codes 122..128}]>]>;

def S_export_e8m0_encoding_by_atlas_mlir : Source<"export/e8m0.encoding#atlas-mlir", Auth_atlas_mlir,
    [{the raw PACK interface admits all 256 codes; effective exponent min(c - 127, 127); code 0 and 254/255 aliasing.}],
    [Ref<Repo_atlas_mlir, "docs/pack-scale-domain.md", "3",
         [{the raw PACK interface admits all 256 codes; effective exponent min(c - 127, 127); code 0 and 254/255 aliasing}]>]>;

def S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_triton : Source<"triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1#triton", Auth_triton,
    [{tl.dot_scaled: E8M0 scales per 32 K elements, optional acc, fast_math, f32 output only.}],
    [Ref<Repo_triton, "python/triton/language/core.py", "2324-2367",
         [{tl.dot_scaled: E8M0 scales per 32 K elements, optional acc, fast_math, f32 output only}]>]>;

def S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_hw : Source<"triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1#hw", Auth_hw,
    [{inner_product_dot: products and BF16 partial aligned to an integer anchor, summed in a wrapping accumulator, rounded once to BF16 (nearest even); 32-bit accumulator at K = 32; vpack and vunpack take one scalar-register exponent (es1, read_erf).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/mxu.rs", "67-130",
         [{inner_product_dot: products and BF16 partial aligned to an integer anchor, summed in a wrapping accumulator, rounded once to BF16 (nearest even); 32-bit accumulator at K = 32}]>,
     Ref<Repo_penguin_perfmodel, "src/isa/isa_definition.rs", "171-184",
         [{vpack and vunpack take one scalar-register exponent (es1, read_erf)}]>]>;

def S_export_tt_dot_scaled_e4m3_e4m3_result_by_export : Source<"export/tt.dot_scaled:e4m3:e4m3.result#export", Auth_export,
    [{a power-of-two scale commutes with the fp32 accumulation and the one BF16 output rounding; qlinear takes x_exp [...,1] or [] and w_exp [out,1] or []; no per-block exponents.}],
    [Ref<Repo_atlas_torchao, "src/exporter/atlas_fx_ops.py", "27-32",
         [{a power-of-two scale commutes with the fp32 accumulation and the one BF16 output rounding}]>,
     Ref<Repo_atlas_torchao, "src/exporter/atlas_fx_ops.py", "114-127",
         [{qlinear takes x_exp [...,1] or [] and w_exp [out,1] or []; no per-block exponents}]>]>;

def S_triton_atlas_tt_load_u8_result_by_triton : Source<"triton-atlas/tt.load:u8.result#triton", Auth_triton,
    "a dot_scaled scale is E8M0 carried as a uint8 tensor.",
    [Ref<Repo_triton, "python/triton/language/core.py", "2342",
         "a dot_scaled scale is E8M0 carried as a uint8 tensor">]>;

def S_torch_bf16_f32_to_bf16_rne : Source<"torch/bf16.f32-to-bf16-rne", Auth_torch,
    [{Converting float32 to BFloat16 on CPU adds 0x7FFF plus the lowest kept bit to the f32 bits and drops the low 16 bits (round to nearest, ties to even); any NaN becomes the canonical 0x7FC0 (scalar) or 0xFFFF (AVX2 vector path). `.to(torch.bfloat16)` uses this conversion.}],
    [Ref<Repo_pytorch, "torch/headeronly/util/BFloat16.h", "100-114",
         [{round_to_nearest_even: NaN -> 0x7FC0, else (bits + 0x7FFF + lsb) >> 16}]>,
     Ref<Repo_pytorch, "torch/headeronly/util/BFloat16.h", "125-136",
         [{BFloat16(float) constructor uses round_to_nearest_even ("RNE by default") on CPU}]>,
     Ref<Repo_pytorch, "aten/src/ATen/cpu/vec/vec256/vec256_16bit_float.h", "48-97",
         [{AVX2 float->bf16: same bias-add RNE, NaN lanes replaced by 0xFFFF}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/CopyKernel.cpp", "163",
         [{contiguous float->bf16 copy (.to) goes through convert_from_float (the vector RNE above)}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/CopyKernel.cpp", "295-311",
         [{non-contiguous / generic copy uses at::vec::convert or c10::convert<dest_t>, i.e. the BFloat16(float) constructor}]>]>;

def S_torch_bf16_bf16_to_f32_exact : Source<"torch/bf16.bf16-to-f32-exact", Auth_torch,
    [{Converting BFloat16 to float32 on CPU is a 16-bit left shift of the raw bits, so it is exact for every code (a NaN keeps its bits). `.to(torch.float32)` uses this.}],
    [Ref<Repo_pytorch, "torch/headeronly/util/BFloat16.h", "66-83",
         "f32_from_bits: tmp = src; tmp <<= 16; memcpy to float">,
     Ref<Repo_pytorch, "torch/headeronly/util/BFloat16.h", "141-149",
         "BFloat16::operator float() calls f32_from_bits on CPU">,
     Ref<Repo_pytorch, "aten/src/ATen/cpu/vec/vec256/vec256_16bit_float.h", "37-39",
         "vector bf16->f32: zero-extend to 32 bits, shift left 16">,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/CopyKernel.cpp", "95",
         [{bf16 -> float copy goes through convert_to_float (the shift above)}]>]>;

def S_torch_bf16_binary_float_then_round : Source<"torch/bf16.binary-float-then-round", Auth_torch,
    [{BFloat16 +, - and * convert both operands to float32, do one float32 operation and round the result once to BFloat16 (nearest even). The AVX2 vector operators do the same via binary_op_as_fp32.}],
    [Ref<Repo_pytorch, "torch/headeronly/util/BFloat16.h", "185-198",
         [{operator+,-,* on BFloat16: static_cast<float>(a) op static_cast<float>(b), implicitly rounded back by BFloat16(float)}]>,
     Ref<Repo_pytorch, "aten/src/ATen/cpu/vec/vec256/vec256_bfloat16.h", "35-55",
         [{Vectorized<BFloat16> +,-,* run _mm256_add/sub/mul_ps on fp32 then convert back (RNE)}]>]>;

def S_torch_add_bf16 : Source<"torch/add.bf16", Auth_torch,
    [{torch.add on BFloat16 (CPU) is the ufunc `self + alpha*other` instantiated for BFloat16; with alpha=1 the product is exact and the sum is one float32 add rounded once to BFloat16 (vector path: fp32 fmadd(other, alpha, self) then RNE).}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/native_functions.yaml", "577-582",
         [{add.out ufunc_inner_loop lists BFloat16 among the Generic types}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/ufunc/add.h", "14-24",
         [{scalar self + alpha * other; vector vec::fmadd(other, alpha, self)}]>,
     Ref<Repo_pytorch, "aten/src/ATen/cpu/vec/vec256/vec256_bfloat16.h", "250-264",
         [{fmadd(BFloat16) converts to fp32, _mm256_fmadd_ps, rounds to bf16 once}]>]>;

def S_torch_sub_bf16 : Source<"torch/sub.bf16", Auth_torch,
    [{torch.sub is implemented as add with alpha negated, so a - b = a + (-1)*b: the negated product is exact and the add rounds once to BFloat16.}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/BinaryOps.cpp", "434-438",
         "sub_out calls add_stub(device_type(), *this, -alpha)">,
     Ref<Repo_pytorch, "aten/src/ATen/native/ufunc/add.h", "14-24",
         "the add kernel it dispatches to: self + alpha * other">]>;

def S_torch_mul_bf16 : Source<"torch/mul.bf16", Auth_torch,
    [{torch.mul on BFloat16 (CPU) is a * b in float32 rounded once to BFloat16; the scalar-operand case uses opmath (float) too.}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/cpu/BinaryOpsKernel.cpp", "156-164",
         [{mul_cpu: scalar a * b on scalar_t (BFloat16 operator*) and Vectorized a * b}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/BinaryOpsKernel.cpp", "138-155",
         [{reduced-float tensor*scalar: static_cast<opmath_t>(a) * b with opmath_t = float}]>]>;

def S_torch_neg_bf16 : Source<"torch/neg.bf16", Auth_torch,
    [{torch.neg on BFloat16 (CPU) negates every non-NaN value exactly (sign flip, so -(+0) = -0 and infinities flip). The vector path XORs bit 0x8000; the scalar path negates in float and rounds back, which gives the same bits for every non-NaN code but returns the canonical positive NaN 0x7FC0 for NaN.}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/cpu/UnaryOpsKernel.cpp", "285-291",
         [{neg_kernel: scalar `-a`, vector `a.neg()`, BFloat16 included}]>,
     Ref<Repo_pytorch, "torch/headeronly/util/BFloat16.h", "205-207",
         [{operator-(BFloat16) = -static_cast<float>(a), re-rounded (NaN -> 0x7FC0)}]>,
     Ref<Repo_pytorch, "aten/src/ATen/cpu/vec/vec256/vec256_16bit_float.h", "638-639",
         [{Vectorized 16-bit neg() = XOR with 0x8000 (flips sign bit only, NaN payload kept)}]>]>;

def S_torch_maximum_minimum_nan_propagating : Source<"torch/maximum-minimum.nan-propagating", Auth_torch,
    [{torch.maximum / torch.minimum on BFloat16 return NaN if either input is NaN, otherwise the numeric max/min (scalar std::max / std::min; AVX2 vector max_ps/min_ps OR-ed with the unordered mask). Equal-comparing operands (-0 vs +0) are not specified: scalar keeps the left operand, the x86 vector op returns the second.}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/cpu/BinaryOpsKernel.cpp", "662-695",
         [{maximum_kernel: BFloat16 scalar `if (a != a || b != b) return quiet_NaN(); else std::max(a, b)`, vector at::vec::maximum}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/BinaryOpsKernel.cpp", "697-730",
         "minimum_kernel: same with std::min / at::vec::minimum">,
     Ref<Repo_pytorch, "aten/src/ATen/cpu/vec/vec256/vec256_bfloat16.h", "109-146",
         [{AVX2 BFloat16 maximum/minimum "propagates NaN if either input is a NaN" (max_ps OR cmp UNORD)}]>]>;

def S_torch_fmax_fmin_nan_ignoring : Source<"torch/fmax-fmin.nan-ignoring", Auth_torch,
    [{torch.fmax / torch.fmin on BFloat16 call std::fmax / std::fmin, which return the non-NaN operand when exactly one input is NaN (NaN only if both are). On inputs with no NaN they equal torch.maximum / torch.minimum.}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/cpu/BinaryOpsKernel.cpp", "732-747",
         [{fmax_kernel: floating types incl. BFloat16 use std::fmax(a, b)}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/BinaryOpsKernel.cpp", "749-764",
         [{fmin_kernel: floating types incl. BFloat16 use std::fmin(a, b)}]>]>;

def S_torch_amin_bf16 : Source<"torch/amin.bf16", Auth_torch,
    [{torch.amin / torch.min (CPU, BFloat16) reduce with min_impl, which returns quiet NaN if either operand is NaN and otherwise std::min (so -0 and +0 compare equal and the result sign follows evaluation order); the vector combiner is NaN-propagating minimum. torch.min(x, dim) stops at the first NaN.}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/ReduceOps.cpp", "1737-1743",
         "amin_out calls min_values_stub">,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/ReduceOpsKernel.cpp", "349-368",
         [{min_values_kernel_impl: BFloat16 reduce with min_impl (scalar) and minimum (vector)}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/zmath.h", "229-236",
         [{min_impl: if either is NaN return quiet_NaN(), else std::min(a, b)}]>,
     Ref<Repo_pytorch, "aten/src/ATen/NumericUtils.h", "49-58",
         "_isnan for BFloat16 tests the float widening">,
     Ref<Repo_pytorch, "aten/src/ATen/cpu/vec/vec256/vec256_bfloat16.h", "129-146",
         "vector minimum propagates NaN">,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/ReduceAllOpsKernel.cpp", "81-86",
         [{torch.min(x) (all elements) uses the same min_impl / minimum for BFloat16}]>,
     Ref<Repo_pytorch, "aten/src/ATen/native/cpu/TensorCompareKernel.cpp", "102-133",
         [{torch.min(x, dim): NaN is kept (loop breaks at the first NaN)}]>]>;

def S_torch_no_nan_ignoring_min_reduction : Source<"torch/no-nan-ignoring-min-reduction", Auth_torch,
    [{torch has no NaN-ignoring min reduction: native_functions.yaml declares nanmean, nanmedian, nansum, nanquantile but no nanmin/nanmax (search: grep -ciE "nanmin|nanmax" over that file = 0 at this commit). The only NaN-ignoring min is the elementwise binary torch.fmin; a row reduction would be a chain of fmin. On NaN-free rows it equals torch.amin.}],
    [Ref<Repo_pytorch, "aten/src/ATen/native/native_functions.yaml", "4043",
         "nanmean (one of the nan* ops; no nanmin exists)">,
     Ref<Repo_pytorch, "aten/src/ATen/native/native_functions.yaml", "5996",
         "nansum">,
     Ref<Repo_pytorch, "aten/src/ATen/native/native_functions.yaml", "10255",
         "fmin is binary elementwise (Tensor self, Tensor other)">,
     Ref<Repo_pytorch, "aten/src/ATen/native/native_functions.yaml", "4125",
         [{amin(Tensor self, int[1] dim, bool keepdim): the reduction, NaN-propagating per torch/amin.bf16}]>]>;

def S_triton_atlas_refuse_no_exact_route : Source<"triton-atlas/refuse-no-exact-route", Auth_triton_atlas,
    [{Ops with no device route (BF16/f32 matmul, other casts, data-dependent select and compare, abs, log/log2/sin/cos tables) are refused with named errors; exp2 compiles as the table (exact on integer inputs), clamp as max then min, where with a compile-time mask, and f32 arithmetic as BF16.}]> {
  let Reason = "There is no host fallback, so an op with no device route is an error that names it, never a silent substitute.";
}

def S_triton_atlas_authorities_strict : Source<"triton-atlas/authorities-strict", Auth_triton_atlas,
    [{An hw rule states what one Atlas instruction computes. A triton-atlas rule states which instructions the compiler chooses and in what order, and cites the hardware sources of those instructions.}]> {
  let Reason = "an hw rule states what one instruction computes; the choice and order of instructions is the compiler's";
}

def S_triton_atlas_no_host_fallback : Source<"triton-atlas/no-host-fallback", Auth_triton_atlas,
    [{There is no host fallback: an op with no device route is a compile error naming the op; never-checked tables (log, log2, sin, cos), casts with no datapath, and data-dependent compare/select are refused, while tl.where with a compile-time mask stays legal.}]> {
  let Reason = "The kernel runs on bare-metal Atlas with no host to fall back to, so an op with no device route must fail at compile time.";
}

def S_triton_atlas_no_unreported_numerics : Source<"triton-atlas/no-unreported-numerics", Auth_triton_atlas,
    [{The compiler adds no arithmetic the author did not write (no reordering, no clamp unless an option asks for it); every result-changing lowering choice is an option, a stated spec entry or the author's code, reported in the metadata.}]> {
  let Reason = "A reader of the manifest must be able to tell every result-changing choice the compiler made.";
}

def S_triton_atlas_f32_rounded_once : Source<"triton-atlas/f32-rounded-once", Auth_triton_atlas,
    [{One f32 add, sub, mul or div on BF16-derived operands, rounded to BF16 before any other rounding op, equals the BF16 op rounded to nearest even.}]> {
  let Reason = "f32 then round-to-nearest-even to bf16 equals the correctly rounded bf16 result for add, mul and div on all 2^32 bf16 input pairs, subnormals and overflow included (0 mismatches in an exhaustive check), sub is add with a negated operand, and theory agrees: double rounding is innocuous when p' >= 2p+2, here 24 >= 18.";
}

def S_triton_atlas_f32_arithmetic_policy : Source<"triton-atlas/f32-arithmetic-policy", Auth_triton_atlas,
    [{f32 element-wise arithmetic runs as BF16 by default with every retyped op listed in the metadata, and the option f32_arithmetic=refuse makes it an error; casts at load/store and the tl.dot result with its zero-started K32 chain are always legal.}]> {
  let Reason = "Atlas has no f32 datapath, so f32 work runs in BF16 and the manifest reports it.";
}

def S_triton_atlas_exp_clamp_option : Source<"triton-atlas/exp-clamp-option", Auth_triton_atlas,
    [{The -200 exp clamp is a named compile option (exp_clamp), reported in the kernel metadata.}]> {
  let Reason = "The clamp changes results below -200, so it is a named option the manifest reports.";
}

def S_triton_atlas_exp_clamp_default_on : Source<"triton-atlas/exp-clamp-default-on", Auth_triton_atlas,
    [{exp_clamp defaults to true: atlas-mlir never clamps (it admits only [-80, 80]), and the clamp costs one VPU max and never makes a result worse.}]> {
  let Reason = "The clamp costs one VPU max and only removes the table's wrong results below -336, so it is on unless the author opts out.";
}

def S_triton_atlas_exp_clamp_wired_in_spec_pr : Source<"triton-atlas/exp-clamp-wired-in-spec-pr", Auth_triton_atlas,
    [{pass 7's exponential() clamps only when exp_clamp is true, and exp2 is never clamped; this lands in the numerics spec PR.}]> {
  let Reason = "The option must change the lowering it names, or the manifest would report a clamp that never ran.";
}

def S_triton_atlas_dot_bf16_operands_option : Source<"triton-atlas/dot-bf16-operands-option", Auth_triton_atlas,
    [{BF16 tl.dot operands are refused by default; the opt-in option dot_bf16_operands=quantize_fp8 packs them to FP8 with a declared static per-site power-of-two scale (dot_fp8_scales, supplied by the author, no runtime calibration), listed in the metadata.}]> {
  let Reason = "The MXU multiplies only FP8, so BF16 operands need a quantization the author states, with scales known at compile time.";
}

def S_triton_atlas_libdevice_extern_map : Source<"triton-atlas/libdevice-extern-map", Auth_triton_atlas,
    [{A small Atlas libdevice map by symbol name: __nv_expf goes to the active exp rule, __nv_rsqrtf to the rsqrt sequence; every other extern is refused with an error naming the symbol.}]> {
  let Reason = "Inductor and ported GPU kernels call libdevice by symbol, and only symbols with an exact Atlas meaning can be admitted.";
}

def S_triton_atlas_extern_rsqrt_torch_maps_atlas_mlir : Source<"triton-atlas/extern-rsqrt-torch-maps-atlas-mlir", Auth_triton_atlas,
    [{__nv_rsqrtf maps to the rsqrt rule of math.rsqrt, as __nv_expf maps to the exp rule of math.exp.}]> {
  let Reason = "An extern stands for its math op, so it takes the same rule as that op.";
}

def S_triton_atlas_extern_refines_math_op : Source<"triton-atlas/extern-refines-math-op", Auth_triton_atlas,
    [{Extern rules refine the math op they stand for, so the f32 policy applies first.}]> {
  let Reason = "An extern that stands for a math op must not escape the rules that op follows.";
}

def S_triton_atlas_nan_inf_policy : Source<"triton-atlas/nan-inf-policy", Auth_triton_atlas,
    [{A NaN or infinity follows the hardware's behaviour per instruction; a constant NaN, or a constant infinity with a user other than a max or min, is reported as outside the domain.}]> {
  let Reason = "The tables do not always give PyTorch's special values, so a constant that reaches one is reported.";
}

def S_triton_atlas_refuse_abs : Source<"triton-atlas/refuse-abs", Auth_triton_atlas,
    [{abs is refused because the vector ISA has no AND instruction; neg is x * -1.}]> {
  let Reason = "abs needs a bitwise AND to clear the sign, and the vector ISA has none.";
}

def S_triton_atlas_masked_load_other_values : Source<"triton-atlas/masked-load-other-values", Auth_triton_atlas,
    [{A masked-off lane holds exactly the kernel's other value.}]> {
  let Reason = "A masked lane's value feeds reductions, so the spec must say exactly what it holds.";
}

def S_triton_atlas_dot_scaled_form : Source<"triton-atlas/dot-scaled-form", Auth_triton_atlas,
    [{tl.dot_scaled is the authored form for per-dot FP8 scales: e4m3 on both operands, scales constant along K, MXU1 chain then one rescale, uint8 loads only as scale operands, anything else refused; its f32 result narrows to BF16 exactly.}]> {
  let Reason = "One authored form for per-dot scales keeps the scale handling in a single lowering.";
}

def S_triton_atlas_fp8_activation_cast_form : Source<"triton-atlas/fp8-activation-cast-form", Auth_triton_atlas,
    [{An in-kernel activation quantize is tt.fp_to_fp from BF16 to E4M3 (rounding rtne) used only as tt.dot operands, directly; it lowers to one PACK with scale code 127, and a static scale is the kernel's own multiply by a power of two before the cast. Any other FP8 value in the kernel is refused.}]> {
  let Reason = "The scale stays an ordinary VPU multiply the author can see, so the cast needs no scale-code rule of its own.";
}

def S_triton_atlas_fp8_load_fold : Source<"triton-atlas/fp8-load-fold", Auth_triton_atlas,
    [{An E4M3 value cast to f32 and then BF16 only to reach tt.dot operands (Inductor writes x_fp8.to(bf16) that way) is fed to the dot as E4M3: pass 2 removes both casts, and no BF16->FP8 PACK is emitted.}]> {
  let Reason = "The casts are exact, so the dot reads the same values without a device PACK, whose lowering pops FP8 from the MXU.";
}

def S_triton_atlas_bias_add_and_fold_option : Source<"triton-atlas/bias-add-and-fold-option", Auth_triton_atlas,
    [{A separate bias add after the K chain is rounded per add_rounding; folding it into the accumulator is the option fold_bias_into_dot, off by default; adding a per-column bias on MXU1 after the scaled dot is the option bias_on_mxu, on by default (rule triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false). A bias Triton already folded is lowered as given.}]> {
  let Reason = "Folding the bias into the accumulator changes rounding, so it is an option and the default keeps the separate add.";
}

def S_triton_atlas_tt_dot_f8_bias_on_mxu : Source<"triton-atlas/bias-on-mxu", Auth_triton_atlas,
    [{A bias add after a K chain, through one multiply by a loaded column scale, is one more MXU1 instruction per output tile (the bias as two FP8 pieces times a constant selector tile, on top of the pushed result), so its single BF16 rounding is the exact add's. It is exact inside the packer's range check, so the check raises instead of falling back.}]> {
  let Reason = "The 59-op VPU add per tile bounds the speed of the quantized-linear kernel; one MXU1 instruction gives the same bits, and data outside the check is refused at pack time instead of changing silently.";
}

def S_atlascc_matmul_fp8_device : Source<"atlascc/matmul.fp8.device", Auth_atlascc,
    [{atlascc deploys through atlas-mlir, where the authored qlinear and qconv2d calls run on the device and every other op on the host. A device tile uses the MXU1 mapping with a BF16 accumulator; its first segment starts unseeded and each later one from the previous BF16 partial.}],
    [Ref<Repo_atlascc, "src/atlascc/cli.py", "7",
         [{atlascc's deploy is atlas_mlir's}]>,
     Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/mixed_authored.py", "18",
         [{device_operations are the qlinear and qconv2d ops}]>,
     Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/mixed_linalg.py", "175-176",
         [{an op outside device_operations is a host command}]>,
     Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/tile_abi.py", "8",
         [{the tile mapping is mxu1_matmul}]>,
     Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/tile_abi.py", "27-39",
         [{segments: only a segment after the first is seeded with the preceding BF16 partial}]>,
     Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/tile_abi.py", "55-69",
         [{one instruction covers the tile's K, and the accumulator format is BF16}]>]>;

def S_atlascc_matmul_fp8_readout : Source<"atlascc/matmul.fp8.readout", Auth_atlascc,
    [{The host reads the BF16 accumulator, multiplies it by 2^(s_x+s_w) and rounds to BF16 (nearest even); with a bias it adds the bias in f32 and rounds to BF16 (nearest even) again.}],
    [Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/authored_application.py", "215-220",
         [{atlas_bf16 rounds an f32 value to BF16, ties to even}]>,
     Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/authored_application.py", "281-289",
         [{scaled = atlas_bf16(accumulator * scale), then atlas_bf16(scaled + bias) when there is a bias}]>]>;

def S_atlascc_float_host : Source<"atlascc/float.host", Auth_atlascc,
    [{A host phase is lowered with arith-emulate-unsupported-floats from BF16 to f32, so a BF16 arith op is computed in f32 and converted back with arith.truncf (nearest even by default); math ops go to LLVM intrinsics or libm.}],
    [Ref<Repo_atlas_mlir_atlascc_pin, "python/atlas_mlir_native/authored_host.py", "14-18",
         "static_host_ir appends arith-emulate-unsupported-floats{source-types=bf16 target-type=f32}">,
     Ref<Repo_merlin_atlascc_pin, "src/merlin/infra/mlir.py", "12",
         [{the host lowering runs convert-math-to-llvm and convert-math-to-libm}]>]>;

#endif // TRITON_ATLAS_TTATLAS_NUMERICS_SOURCES
