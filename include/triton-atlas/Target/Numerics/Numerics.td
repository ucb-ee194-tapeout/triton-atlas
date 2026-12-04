// The triton-atlas numerics spec: what each TTIR op that triton-atlas lowers means numerically, as TableGen records.
//
// The "why" of each rule is in NumericsSources.td, included below. tools/numerics-tblgen reads both files and
// writes, into the build tree:
//   Numerics.inc    the rule table, selectRule(), the sites (C++)
//   numerics_options.inc   the option tables as X-macros, for the ttatlas dialect's verifier
//   numerics.json          every record and source as JSON, for the Python package
//   numerics.md            the rules table: each rule next to its sources, for review
// The build fails when a site lacks a rule, a rule is ambiguous, or a rule is not backed by its sources (the backend's
// header lists every check). Never edit the generated files.
//
// A lowering rule states what the compiler's code for a site computes. Compile options choose among a site's lowering
// rules. An op means what its Atlas instruction sequence computes; the compiler adds nothing else. Hardware facts come
// from the taped-out RTL first, then penguin-perfmodel built with the rtl-numerics feature. The compiler refuses only a
// refused rule, or a planned rule that has no lowering yet: never because torch, atlas-mlir or atlascc computes the op
// differently, which the manifest reports as per-rule flags. There is no host fallback.
//
// Rule ids: <authority>/<subject>.<aspect>[@<option>=<value>,...], for example hw/math.exp:bf16.result@exp_clamp=false.
// The backend builds the id from the record, so it is never written by hand.
//   authority  who defines the meaning. Every refusal is triton-atlas's: the compiler refuses, whatever meaning it
//              can't meet.
//   subject    one TTIR op site (arith.addf:bf16, tt.dot:f8) or a group of sites (f32, float).
//   aspect     what the rule states: result (the value, rounding included), support (refused as a whole), unit,
//              accumulate (summation order), encoding, seed, bias, fusion, nan, and rounded_once (one f32 op rounded
//              once to BF16).
//   @...       the option values the rule is for (its When), sorted by name.
// A site is a TTIR op with the qualifiers that change its meaning: element type (arith.addf:bf16), cast pair
// (arith.extf:bf16->f32), reduce combiner then type (tt.reduce:addf:bf16), operand formats (tt.dot_scaled:e4m3:e4m3),
// a condition (tt.load:masked), an extern symbol, or other for every remaining case.
//
// Roles: defines gives a site its value (exactly one rule per site and option values); refines adds one property to it
// (unit, seed, bias), at most one per aspect; modifies is a cross-cutting override (NaN). A meaning is a rule no option
// selects: it states what torch, atlas-mlir, the export or atlascc computes, so a DiffersFrom* text can cite it.
// Selecting: a kernel's options override the option defaults.
//
// After this file reaches main, an id is permanent: a change of meaning or authority gets a new id. The test: could a
// lowering that met the old text produce bits the new text forbids? If yes, it is a new id.
//
// BF16 values are written as raw codes with the decimal value, e.g. 0xC200 (-32).
#ifndef TRITON_ATLAS_TTATLAS_NUMERICS
#define TRITON_ATLAS_TTATLAS_NUMERICS

// The spec's version; recorded in numerics.json.
class SpecVersion<string v> { string Version = v; }

// ---- Options ----

// A compile option with closed values. Kind is choice or bool (a bool's values are false and true).
class Option<string name, list<string> values, string dflt, string doc, string kind = "choice"> {
  string Name = name;
  list<string> Values = values;
  string Default = dflt;
  string Doc = doc;
  string Kind = kind;
  assert !not(!empty(!filter(v, values, !eq(v, dflt)))), "Option " # name # ": the default is not one of the values";
}
class BoolOption<string name, string dflt, string doc> : Option<name, ["false", "true"], dflt, doc, "bool">;

// One option=value setting. The assert checks the value at TableGen time.
class Setting<Option o, string v> {
  Option Option = o;
  string Value = v;
  assert !not(!empty(!filter(x, o.Values, !eq(x, v)))), "Setting: " # v # " is not a value of " # o.Name;
}

// An option whose value is a list of (loc, s_x, s_w) entries, one per tt.dot; no rule selects on it. UsedWith: the
// list may be non-empty only with that setting.
class DotScalesOption<string name, string doc, Setting usedWith> {
  string Name = name;
  string Doc = doc;
  Setting UsedWith = usedWith;
}
// Option=value needs a non-empty DotScalesOption (a record of its own, since the two options name each other).
class Requires<Option o, string value, DotScalesOption other> {
  Option Option = o;
  string Value = value;
  DotScalesOption Other = other;
}

// ---- Authorities ----

// Who may define a meaning. Lowers: its rules may be lowering rules; otherwise they are meanings only (derived and
// triton appear only in the sources: they back rules, they bind nothing).
class Authority<string name> {
  string Name = name;
  bit Lowers = 1;
}

// ---- Sites and groups ----

class Subject<string key> { string Key = key; }
// One TTIR op site. Op is the op's name; Accepted: pass 1 accepts it today (else a planned site, whose rules admit or
// refuse it once its lowering lands).
class Site<string key, string op, bit accepted> : Subject<key> {
  string Op = op;
  bit Accepted = accepted;
}
// Several sites under one rule. All: every site.
class Group<string key, list<Site> sites, bit all = 0> : Subject<key> {
  list<Site> Sites = sites;
  bit All = all;
}

// An op pass 1 accepts that carries no numerical meaning, with the reason. Pass 1 records no rule for it; an accepted
// op that is neither a site nor neutral is refused.
class NeutralOp<string op, string reason> {
  string Op = op;
  string Reason = reason;
}

// class Rule is defined after the sources are included (below), since its Because names Source records.

// ==== Records ====

def : SpecVersion<"0.4.0">;

// ---- Options ----
def add_rounding : Option<"add_rounding", ["truncate", "rne"], "rne",
    [{How a BF16 arith.addf or subf rounds its f32 sum, the bias add after a dot, f32 adds retyped to BF16 and the adds across tiles of a tl.sum row reduction included: truncate is the VPU add, which keeps the upper 16 bits; rne rounds to nearest even, as torch does, with a 59-op VPU sequence per add.}]>;
def matmul_unit : Option<"matmul_unit", ["mxu1", "mxu0"], "mxu1",
    "which MXU runs each K chain">;
def exp_clamp : BoolOption<"exp_clamp", "true",
    "insert max(x, -200) before the exp table">;
def f32_arithmetic : Option<"f32_arithmetic", ["bf16", "refuse"], "bf16",
    "whether f32 element-wise work runs in BF16 (and is reported) or is refused">;
def dot_bf16_operands : Option<"dot_bf16_operands", ["refuse", "quantize_fp8"], "refuse",
    "a BF16 tl.dot operand is refused, or quantized to FP8 with the scales in dot_fp8_scales">;
def fold_bias_into_dot : BoolOption<"fold_bias_into_dot", "false",
    "seed the MXU accumulator with the bias">;
def bias_on_mxu : BoolOption<"bias_on_mxu", "true",
    [{add a column bias on MXU1, exactly: a bias add that follows a K chain (through one multiply by a loaded column scale) is one more MXU1 instruction per output tile instead of the 59-op VPU add. It has no effect unless matmul_unit=mxu1 and add_rounding=rne, nor with fold_bias_into_dot on. Data outside the rule's domain makes the host packer raise; false keeps the exact add.}]>;
def dot_fp8_scales : DotScalesOption<"dot_fp8_scales",
    [{one (loc, s_x, s_w) entry per tt.dot that dot_bf16_operands=quantize_fp8 quantizes: the dot's source location as the manifest writes it, then the power-of-two exponents of its two operands. A missing, extra or duplicate loc is refused. Used only with dot_bf16_operands=quantize_fp8}],
    Setting<dot_bf16_operands, "quantize_fp8">>;
def : Requires<dot_bf16_operands, "quantize_fp8", dot_fp8_scales>;

// ---- Authorities ----
def Auth_export : Authority<"export"> { let Lowers = 0; }
def Auth_torch : Authority<"torch">;
def Auth_hw : Authority<"hw">;
def Auth_atlas_mlir : Authority<"atlas-mlir"> { let Lowers = 0; }
// atlascc: what it deploys for a model (atlas-mlir's device code and its host code), at the Repo_atlascc commit with
// the atlas-mlir and merlin commits it pins (NumericsSources.td).
def Auth_atlascc : Authority<"atlascc"> { let Lowers = 0; }
def Auth_triton_atlas : Authority<"triton-atlas">;
def Auth_derived : Authority<"derived"> { let Lowers = 0; }
// TTIR op definitions (Triton itself): a source authority only.
def Auth_triton : Authority<"triton"> { let Lowers = 0; }

include "triton-atlas/Target/Numerics/NumericsSources.td"

// ---- The Rule class ----

// A bound a rule's Domain puts on one operand. Pass 1 reports a constant outside it (data is not checked), and the
// generated rules page states it, so the Domain prose does not repeat the numbers. Kind:
//   pos_pow2  a positive normal value in [2^Lo, 2^Hi];
//   mag_pow2  a signed zero or a normal value with magnitude in [2^Lo, 2^Hi];
//   max_abs   a signed zero or a normal value with magnitude at most Hi (Lo unused);
//   integer   an integer in [Lo, Hi].
class Input<int op, string kind, int lo, int hi, string name = ""> {
  int Operand = op;
  string Kind = kind;              // an unknown kind fails to build: the generated InputKind has no such value
  int Lo = lo;
  int Hi = hi;
  string Name = name;              // what the operand is called in messages ("numerator")
}

class Rule {
  Subject Subject;
  string Role = "defines";         // defines, refines, modifies or meaning
  string Aspect = "result";
  // The option values this rule is for. The options named in the When of a site's rules are the options that site's
  // meaning depends on: the backend then needs exactly one rule for each of their values.
  list<Setting> When = [];
  Authority Authority;
  string Status = "planned";       // planned, implemented (a lowering records it and a lit test shows it) or refused;
                                   // a meaning's status is information only
  string Meaning;
  string Lowering = "";
  string Domain = "";
  list<Input> Inputs = [];         // the numeric bounds of the Domain, per operand
  // What the compiler reports about the rule (the manifest's numerics.rules entry, one per rule and site):
  //   DiffersFromTorch      how the result differs from torch's, with the bound on the difference when there is one;
  //                         the manifest's differs_torch flag is "this is non-empty" and its bound is this text.
  //   DiffersFromAtlasMlir  how the result differs from atlas-mlir's device code (the differs_atlas_mlir flag), cited.
  //   DiffersFromAtlascc    how the result differs from atlascc's (the differs_atlascc flag), citing the atlascc
  //                         meaning. Empty means no difference is known; the meaning's Note says what is not checked.
  //   Approx                set on a rule that computes an approximation atlas-mlir declares: the id of the atlas-mlir
  //                         meaning that declares it. The manifest's approx flag is "this is non-empty".
  //   AssumesDomain         the Domain limits inputs that the compiler cannot check when the kernel runs, so the
  //                         result is a promise by the kernel there (the assumes_domain flag). A rule whose Domain
  //                         is every code, or is checked at compile time, leaves it 0.
  //   Retype                the type change the rule makes ("f32->bf16"); the manifest lists it under type_changes.
  // assumes_domain is also set on a record whose site has a compile-time constant outside the Inputs ranges, a -0 at a
  // max or min, or a NaN or infinity outside triton-atlas/float.nan (pass 1).
  string DiffersFromTorch = "";
  string DiffersFromAtlasMlir = "";
  string DiffersFromAtlascc = "";
  string Approx = "";
  bit AssumesDomain = 0;
  string Retype = "";
  string Note = "";
  list<string> See = [];           // ids of related rules
  list<string> Replaces = [];      // ids of the old rules this one replaced (none may be a live rule)
  list<Source> Because;            // the sources (NumericsSources.td) that decide this rule
  assert !not(!empty(Meaning)), "a rule needs a Meaning";
  assert !or(!not(AssumesDomain), !not(!empty(Domain))), "AssumesDomain needs a Domain that limits the inputs";
  // Sources checks 1 and 4: a rule cites a source, and one of them has the rule's authority.
  assert !not(!empty(Because)), "a rule names no source in Because";
  assert !foldl(0, Because, found, s, !or(found, !eq(s.Authority.Name, Authority.Name))),
      "the rule's authority is " # Authority.Name # ", but none of its sources is: cite a " # Authority.Name # " source";
}

// ---- Sites ----
// Accepted: pass 1 accepts the op today (OpInventory.cpp and Conditions.cpp).
def Site_arith_addf_bf16 : Site<"arith.addf:bf16", "arith.addf", 1>;
def Site_arith_addf_f32 : Site<"arith.addf:f32", "arith.addf", 1>;
def Site_arith_subf_bf16 : Site<"arith.subf:bf16", "arith.subf", 1>;
def Site_arith_subf_f32 : Site<"arith.subf:f32", "arith.subf", 1>;
def Site_arith_mulf_bf16 : Site<"arith.mulf:bf16", "arith.mulf", 1>;
def Site_arith_mulf_f32 : Site<"arith.mulf:f32", "arith.mulf", 1>;
def Site_arith_divf_bf16 : Site<"arith.divf:bf16", "arith.divf", 1>;
def Site_arith_divf_f32 : Site<"arith.divf:f32", "arith.divf", 1>;
def Site_arith_maximumf_bf16 : Site<"arith.maximumf:bf16", "arith.maximumf", 1>;
def Site_arith_maximumf_f32 : Site<"arith.maximumf:f32", "arith.maximumf", 1>;
def Site_arith_minimumf_bf16 : Site<"arith.minimumf:bf16", "arith.minimumf", 1>;
def Site_arith_minimumf_f32 : Site<"arith.minimumf:f32", "arith.minimumf", 1>;
def Site_arith_maxnumf_bf16 : Site<"arith.maxnumf:bf16", "arith.maxnumf", 1>;
def Site_arith_maxnumf_f32 : Site<"arith.maxnumf:f32", "arith.maxnumf", 1>;
def Site_arith_minnumf_bf16 : Site<"arith.minnumf:bf16", "arith.minnumf", 1>;
def Site_arith_minnumf_f32 : Site<"arith.minnumf:f32", "arith.minnumf", 1>;
def Site_math_exp_bf16 : Site<"math.exp:bf16", "math.exp", 1>;
def Site_math_exp_f32 : Site<"math.exp:f32", "math.exp", 1>;
def Site_math_exp2_bf16 : Site<"math.exp2:bf16", "math.exp2", 1>;
def Site_math_exp2_f32 : Site<"math.exp2:f32", "math.exp2", 1>;
def Site_arith_extf_bf16_f32 : Site<"arith.extf:bf16->f32", "arith.extf", 1>;
def Site_arith_truncf_f32_bf16 : Site<"arith.truncf:f32->bf16", "arith.truncf", 1>;
def Site_tt_fp_to_fp_bf16_f32 : Site<"tt.fp_to_fp:bf16->f32", "tt.fp_to_fp", 1>;
def Site_tt_fp_to_fp_f32_bf16 : Site<"tt.fp_to_fp:f32->bf16", "tt.fp_to_fp", 1>;
def Site_tt_fp_to_fp_bf16_f8 : Site<"tt.fp_to_fp:bf16->f8", "tt.fp_to_fp", 1>;
def Site_tt_fp_to_fp_f8_f32 : Site<"tt.fp_to_fp:f8->f32", "tt.fp_to_fp", 1>;
def Site_tt_reduce_addf_bf16 : Site<"tt.reduce:addf:bf16", "tt.reduce", 1>;
def Site_tt_reduce_addf_f32 : Site<"tt.reduce:addf:f32", "tt.reduce", 1>;
def Site_tt_reduce_maximumf_bf16 : Site<"tt.reduce:maximumf:bf16", "tt.reduce", 1>;
def Site_tt_reduce_maximumf_f32 : Site<"tt.reduce:maximumf:f32", "tt.reduce", 1>;
def Site_tt_reduce_minimumf_bf16 : Site<"tt.reduce:minimumf:bf16", "tt.reduce", 1>;
def Site_tt_reduce_minimumf_f32 : Site<"tt.reduce:minimumf:f32", "tt.reduce", 1>;
def Site_tt_reduce_maxnumf_bf16 : Site<"tt.reduce:maxnumf:bf16", "tt.reduce", 1>;
def Site_tt_reduce_maxnumf_f32 : Site<"tt.reduce:maxnumf:f32", "tt.reduce", 1>;
def Site_tt_reduce_minnumf_bf16 : Site<"tt.reduce:minnumf:bf16", "tt.reduce", 1>;
def Site_tt_reduce_minnumf_f32 : Site<"tt.reduce:minnumf:f32", "tt.reduce", 1>;
def Site_tt_dot_f8 : Site<"tt.dot:f8", "tt.dot", 1>;
def Site_tt_load_masked : Site<"tt.load:masked", "tt.load", 1>;
def Site_tt_store_f32 : Site<"tt.store:f32", "tt.store", 1>;
def Site_arith_constant_f32 : Site<"arith.constant:f32", "arith.constant", 1>;
def Site_scf_for : Site<"scf.for", "scf.for", 1>;
def Site_math_sqrt_bf16 : Site<"math.sqrt:bf16", "math.sqrt", 1>;
def Site_math_sqrt_f32 : Site<"math.sqrt:f32", "math.sqrt", 1>;
def Site_math_rsqrt_bf16 : Site<"math.rsqrt:bf16", "math.rsqrt", 1>;
def Site_math_rsqrt_f32 : Site<"math.rsqrt:f32", "math.rsqrt", 1>;
def Site_math_tanh_bf16 : Site<"math.tanh:bf16", "math.tanh", 1>;
def Site_math_tanh_f32 : Site<"math.tanh:f32", "math.tanh", 1>;
def Site_arith_negf_bf16 : Site<"arith.negf:bf16", "arith.negf", 1>;
def Site_arith_negf_f32 : Site<"arith.negf:f32", "arith.negf", 1>;
def Site_tt_clampf_bf16 : Site<"tt.clampf:bf16", "tt.clampf", 1>;
def Site_tt_clampf_f32 : Site<"tt.clampf:f32", "tt.clampf", 1>;
def Site_math_absf_bf16 : Site<"math.absf:bf16", "math.absf", 0>;
def Site_arith_select_static : Site<"arith.select:static", "arith.select", 0>;
def Site_arith_select_dynamic : Site<"arith.select:dynamic", "arith.select", 0>;
def Site_arith_cmpf_bf16 : Site<"arith.cmpf:bf16", "arith.cmpf", 0>;
// The two symbols below are also listed in externMathOp (lib/Conversion/TritonToAtlasVirtual/ValidateTTIR/Conditions.cpp),
// which maps each to the math op it stands for; add a symbol in both places.
def Site_tt_extern_elementwise_nv_expf_f32 : Site<"tt.extern_elementwise:__nv_expf:f32", "tt.extern_elementwise", 1>;
def Site_tt_extern_elementwise_nv_rsqrtf_f32 : Site<"tt.extern_elementwise:__nv_rsqrtf:f32", "tt.extern_elementwise", 1>;
def Site_tt_extern_elementwise_other : Site<"tt.extern_elementwise:other", "tt.extern_elementwise", 0>;
def Site_tt_dot_bf16 : Site<"tt.dot:bf16", "tt.dot", 1>;
// One PACK instruction in front of a quantized tt.dot operand; not a TTIR op, recorded with the dot.
def Site_vpack_bf16_fp8 : Site<"vpack.bf16.fp8", "tt.dot", 1>;
def Site_tt_dot_f32 : Site<"tt.dot:f32", "tt.dot", 0>;
def Site_tt_dot_scaled_e4m3_e4m3 : Site<"tt.dot_scaled:e4m3:e4m3", "tt.dot_scaled", 1>;
def Site_tt_dot_scaled_other : Site<"tt.dot_scaled:other", "tt.dot_scaled", 0>;
def Site_tt_load_u8 : Site<"tt.load:u8", "tt.load", 1>;
def Site_math_log_bf16 : Site<"math.log:bf16", "math.log", 0>;
def Site_math_log2_bf16 : Site<"math.log2:bf16", "math.log2", 0>;
def Site_math_sin_bf16 : Site<"math.sin:bf16", "math.sin", 0>;
def Site_math_cos_bf16 : Site<"math.cos:bf16", "math.cos", 0>;
def Site_tt_fp_to_fp_other : Site<"tt.fp_to_fp:other", "tt.fp_to_fp", 0>;
def Site_arith_extf_other : Site<"arith.extf:other", "arith.extf", 0>;
def Site_arith_truncf_other : Site<"arith.truncf:other", "arith.truncf", 0>;

// ---- Groups ----
def Group_f32 : Group<"f32", [Site_arith_addf_f32, Site_arith_subf_f32, Site_arith_mulf_f32, Site_arith_divf_f32, Site_arith_maximumf_f32, Site_arith_minimumf_f32, Site_arith_maxnumf_f32, Site_arith_minnumf_f32, Site_math_exp_f32, Site_math_exp2_f32, Site_tt_reduce_addf_f32, Site_tt_reduce_maximumf_f32, Site_tt_reduce_minimumf_f32, Site_tt_reduce_maxnumf_f32, Site_tt_reduce_minnumf_f32, Site_math_sqrt_f32, Site_math_rsqrt_f32, Site_math_tanh_f32, Site_arith_negf_f32, Site_tt_clampf_f32, Site_tt_extern_elementwise_nv_expf_f32, Site_tt_extern_elementwise_nv_rsqrtf_f32]>;
// The f32 ops that round once (triton-atlas/f32.arith.rounded_once).
def Group_f32_arith : Group<"f32.arith", [Site_arith_addf_f32, Site_arith_subf_f32, Site_arith_mulf_f32, Site_arith_divf_f32]>;
def Group_float : Group<"float", [], 1>;
def Group_matmul_fp8 : Group<"matmul.fp8", [Site_tt_dot_f8, Site_tt_dot_scaled_e4m3_e4m3]>;
def Group_cast_other : Group<"cast.other", [Site_tt_fp_to_fp_other, Site_arith_extf_other, Site_arith_truncf_other]>;

// ---- Ops with no numerical meaning ----
def : NeutralOp<"builtin.module", "structure">;
def : NeutralOp<"tt.func", "structure">;
def : NeutralOp<"tt.return", "structure">;
def : NeutralOp<"scf.yield", "structure (loop-carried order is the scf.for site)">;
def : NeutralOp<"tt.make_range", "integer index">;
def : NeutralOp<"tt.splat", "data movement, exact">;
def : NeutralOp<"tt.broadcast", "data movement, exact">;
def : NeutralOp<"tt.expand_dims", "data movement, exact">;
def : NeutralOp<"tt.reshape", "data movement, exact (only a reshape that adds or drops size-1 dimensions passes pass 1; pass 2 removes it)">;
def : NeutralOp<"tt.trans", "data movement, exact (FP8 codes too, including a tt.dot second operand or a tt.dot_scaled rhs); the BF16 transpose in front of a quantized tt.dot is handled by moving the PACK in front of it, so the transpose stays FP8">;
def : NeutralOp<"tt.bitcast", "data movement, exact: a loaded uint8 tl.dot_scaled operand read as the E4M3 codes it holds (the u8 load is the tt.load:u8 site)">;
def : NeutralOp<"tt.addptr", "addressing">;
def : NeutralOp<"tt.reduce.return", "structure (the combiner is the tt.reduce site)">;
def : NeutralOp<"tt.get_num_programs", "integer index">;
def : NeutralOp<"tt.get_program_id", "integer index">;
def : NeutralOp<"arith.addi", "integer index math">;
def : NeutralOp<"arith.subi", "integer index math">;
def : NeutralOp<"arith.muli", "integer index math">;
def : NeutralOp<"arith.cmpi", "integer index math (static masks)">;
def : NeutralOp<"arith.andi", "integer index math (static masks)">;
def : NeutralOp<"ub.poison", "undefined lanes, never read">;
def : NeutralOp<"tt.load", "an unmasked BF16 or FP8 load is exact (the masked case is tt.load:masked, the u8 scale case tt.load:u8)">;
def : NeutralOp<"tt.store", "a BF16 store is exact (the f32 case is the tt.store:f32 site)">;
def : NeutralOp<"arith.constant", "a BF16 or integer constant is exact (the f32 case is arith.constant:f32)">;

// ---- Rules ----

def R_atlascc_matmul_fp8_result : Rule {  // atlascc/matmul.fp8.result
  let Subject = Group_matmul_fp8;
  let Role = "meaning";
  let Authority = Auth_atlascc;
  let Status = "implemented";
  let Meaning = [{FP8 matmul tiles run on device MXU1 as K32 chains with BF16 partials, each chain starting from +0. The host multiplies the readout by 2^(s_x+s_w) and rounds it to BF16 (nearest even). A bias is then added in f32 and the sum rounded to BF16 (nearest even).}];
  let Domain = [{the authored qlinear and qconv2d calls, the only ops atlascc runs on the device.}];
  let See = ["atlascc/float.result"];
  let Because = [S_atlascc_matmul_fp8_device, S_atlascc_matmul_fp8_readout];
}

def R_atlascc_float_result : Rule {  // atlascc/float.result
  let Subject = Group_float;
  let Role = "meaning";
  let Authority = Auth_atlascc;
  let Status = "implemented";
  let Meaning = [{a host op: each arithmetic op is computed in f32 from BF16 inputs and rounded once to BF16 (nearest even). Math functions are the host CPU's f32 math (libm or the FPU), not the VPU tables.}];
  let Domain = [{a model whose host ops are declared BF16.}];
  let Note = [{Matmul sites follow atlascc/matmul.fp8.result. The arithmetic rounding follows from the host lowering. How a math function is computed and rounded is not checked: the BF16 emulation pass covers arith ops, and libm was not read. NaN and ±0 not checked against atlascc's host.}];
  let See = ["atlascc/matmul.fp8.result"];
  let Because = [S_atlascc_float_host];
}

def R_export_tt_dot_f8_encoding : Rule {  // export/tt.dot:f8.encoding
  let Subject = Site_tt_dot_f8;
  let Role = "meaning";
  let Aspect = "encoding";
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{Weights are E4M3 codes with exponent field 15 finite (max 448). 0x7F and 0xFF are never produced, and exponent-field-0 codes decode as signed zero. Each weight carries a power-of-two exponent at the site's granularity; a plain tt.dot has none, so its exponent is 0.}];
  let Domain = [{codes the encoder can emit. FP8 codes that arrive as data are not checked: they are a promise by the producer.}];
  let AssumesDomain = 1;
  let Note = [{torch's float8_e4m3fn decodes the 14 exponent-0 nonzero codes as subnormals and 0x7F/0xFF as NaN. This format decodes them as zero and never emits them, so do not decode weights with torch's float8 type.}];
  let Because = [S_export_tt_dot_f8_encoding_by_export];
}

def R_export_tt_dot_f8_unit : Rule {  // export/tt.dot:f8.unit
  let Subject = Site_tt_dot_f8;
  let Role = "meaning";
  let Aspect = "unit";
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{FP8 x FP8 contractions run on MXU1 (the inner-product tree, "ipt") with a BF16 readout. policy.json records this as the assumed on-chip unit, and without an allowed-unit list the export assumes MXU1 only.}];
  let Domain = [{all admitted FP8 codes.}];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_export_tt_dot_f8_unit_by_export, S_export_tt_dot_f8_unit_by_atlas_mlir];
}

def R_export_tt_dot_f8_accumulate : Rule {  // export/tt.dot:f8.accumulate
  let Subject = Site_tt_dot_f8;
  let Role = "meaning";
  let Aspect = "accumulate";
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{K is consumed in ascending index of the stored operand layout, 32 per instruction. The first instruction starts from +0, and each later one continues from the previous BF16 partial. A short final instruction is zero-padded. For conv2d, K is the im2col column order; for attention, the head dimension (q.k^T) or the key position (p.v).}];
  let Domain = [{all admitted FP8 codes.}];
  let Note = [{The export writes this text only when an allowed-unit list is requested. atlas-mlir calls those keys an unmerged exporter proposal and assumes the same order when they are absent.}];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_export_tt_dot_f8_accumulate_by_export, S_export_tt_dot_f8_accumulate_by_atlas_mlir];
}

def R_export_tt_dot_f8_fusion : Rule {  // export/tt.dot:f8.fusion
  let Subject = Site_tt_dot_f8;
  let Role = "meaning";
  let Aspect = "fusion";
  let Authority = Auth_export;
  let Meaning = [{A sum of two matmul results is two separately rounded results joined by one add. The model graph has one node per contraction and a separate add node; contractions are never merged into one chain.}];
  let Domain = [{as the qlinear entries and torch/arith.addf:bf16.result@add_rounding=rne.}];
  let See = ["torch/arith.addf:bf16.result@add_rounding=rne", "torch/arith.subf:bf16.result@add_rounding=rne", "triton-atlas/tt.dot:f8.fusion"];
  let Because = [S_export_tt_dot_f8_fusion_by_export, S_export_tt_dot_f8_fusion_by_atlas_mlir];
}

def R_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse : Rule {  // triton-atlas/tt.dot:bf16.support@dot_bf16_operands=refuse
  let Subject = Site_tt_dot_bf16;
  let Aspect = "support";
  let When = [Setting<dot_bf16_operands, "refuse">];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{a BF16 matmul without FP8 operands computes as torch does.}];
  let Domain = [{none; a `tl.dot` with BF16 operands is refused with a named error.}];
  let Note = [{The MXU takes only FP8 operands, and triton-atlas has no host fallback. atlas-mlir runs this matmul on the host.}];
  let See = ["export/tt.dot:f8.unit"];
  let Because = [S_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse_by_atlas_mlir, S_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse_by_hw, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_dot_bf16_operands_option, S_triton_atlas_no_host_fallback];
}

def R_torch_arith_truncf_f32_bf16_result : Rule {  // torch/arith.truncf:f32->bf16.result
  let Subject = Site_arith_truncf_f32_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{arith.truncf rounds an f32 value once to the nearest BF16, ties to even.}];
  let Domain = [{every f32 value.}];
  let Note = [{Triton 3.9.0 makes a dot's output f32, so kernels cast it. The VPU has no f32 arithmetic, and the compiler rejects f32 input buffers, so a kernel's inputs arrive as BF16 that the caller rounded. The lowering rules keep f32 values in BF16 instead (triton-atlas/f32.result@f32_arithmetic=bf16).}];
  let See = ["export/tt.dot:f8.accumulate", "triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_torch_arith_truncf_f32_bf16_result_by_atlas_mlir, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_tt_fp_to_fp_f32_bf16_result : Rule {  // torch/tt.fp_to_fp:f32->bf16.result
  let Subject = Site_tt_fp_to_fp_f32_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{tt.fp_to_fp rounds an f32 value once to the nearest BF16, ties to even.}];
  let Domain = [{every f32 value.}];
  let Note = [{Triton 3.9.0 makes a dot's output f32, so kernels cast it. The VPU has no f32 arithmetic, and the compiler rejects f32 input buffers, so a kernel's inputs arrive as BF16 that the caller rounded. The lowering rules keep f32 values in BF16 instead (triton-atlas/f32.result@f32_arithmetic=bf16).}];
  let See = ["export/tt.dot:f8.accumulate", "triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_torch_arith_truncf_f32_bf16_result_by_atlas_mlir, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_arith_extf_bf16_f32_result : Rule {  // torch/arith.extf:bf16->f32.result
  let Subject = Site_arith_extf_bf16_f32;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{arith.extf widens BF16 to f32 exactly, for every code.}];
  let Domain = [{every BF16 code; atlas-mlir's vector route first refuses NaN.}];
  let Because = [S_torch_arith_extf_bf16_f32_result_by_atlas_mlir, S_torch_bf16_bf16_to_f32_exact];
}

def R_torch_tt_fp_to_fp_bf16_f32_result : Rule {  // torch/tt.fp_to_fp:bf16->f32.result
  let Subject = Site_tt_fp_to_fp_bf16_f32;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{tt.fp_to_fp widens BF16 to f32 exactly, for every code.}];
  let Domain = [{every BF16 code; atlas-mlir's vector route first refuses NaN.}];
  let Because = [S_torch_arith_extf_bf16_f32_result_by_atlas_mlir, S_torch_bf16_bf16_to_f32_exact];
}

def R_triton_atlas_cast_other_support : Rule {  // triton-atlas/cast.other.support
  let Subject = Group_cast_other;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{casts other than BF16 and f32 (f16, integers, bool) compute as torch does.}];
  let Domain = [{none; each such cast is refused with a named error.}];
  let Note = [{atlas-mlir declares no f16 and runs integer casts only on the host.}];
  let Because = [S_triton_atlas_cast_other_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_no_host_fallback];
}

def R_torch_arith_addf_bf16_result_add_rounding_rne : Rule {  // torch/arith.addf:bf16.result@add_rounding=rne
  let Subject = Site_arith_addf_bf16;
  let When = [Setting<add_rounding, "rne">];
  let Authority = Auth_torch;
  let Replaces = ["torch/arith.addf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a + b is rounded once to the nearest BF16, ties to even, as torch's BF16 add does. Every bias add, residual add and other source add follows this.}];
  let Lowering = [{59 VPU ops: qualified_rne_add.py's 55-op sequence (the truncating VPU add, the bits it dropped recovered exactly, then one ulp added when they pass half an ulp, ties to even), with 4 ops before its last multiply that keep the truncating add's magnitude when it is infinite or NaN.}];
  let Domain = [{the Inputs ranges (BF16 codes 0x2F80..0x4F80 and 0xAF80..0xCF80, and the signed zeros), plus infinity and NaN, which give the IEEE result as torch does: an infinity plus a finite value is that infinity, +inf plus -inf is NaN, and a NaN operand gives NaN. Subnormals and other finite values outside the ranges are outside. A finite compile-time constant outside them is reported as assumes_domain; data is not checked.}];
  let AssumesDomain = 1;
  let Note = [{The f32 adds that f32_arithmetic=bf16 retypes to BF16 use this lowering too. qualified_rne_add.py admits finite inputs only; the 4 ops for infinity and NaN are triton-atlas's. They keep the truncating add's result, which is IEEE's for those inputs (hw/arith.addf:bf16.result@add_rounding=truncate), and change no finite result. They rely on min's total order, where +NaN sorts above +inf, so min(+NaN, inf) is inf (hw/vmaximum.bf16.compare). A NaN result is the canonical 0x7FC0 (hw/float.nan); torch's BF16 NaN is 0x7FC0 or 0xFFFF by its conversion path (torch/bf16.f32-to-bf16-rne), and neither keeps an input's payload. Only the bits differ, so differs_torch stays off.}];
  let Inputs = [Input<0, "mag_pow2", -32, 32>, Input<1, "mag_pow2", -32, 32>];
  let Because = [S_hw_vadd_bf16_result, S_hw_vmaximum_bf16_compare, S_torch_arith_addf_bf16_result_by_atlas_mlir, S_torch_add_bf16, S_torch_bf16_binary_float_then_round, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_arith_subf_bf16_result_add_rounding_rne : Rule {  // torch/arith.subf:bf16.result@add_rounding=rne
  let Subject = Site_arith_subf_bf16;
  let When = [Setting<add_rounding, "rne">];
  let Authority = Auth_torch;
  let Replaces = ["torch/arith.subf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a - b is rounded once to the nearest BF16, ties to even, as torch's BF16 sub does.}];
  let Lowering = [{a multiply by -1, then the 59 VPU ops of torch/arith.addf:bf16.result@add_rounding=rne.}];
  let Domain = [{the Inputs ranges (BF16 codes 0x2F80..0x4F80 and 0xAF80..0xCF80, and the signed zeros), plus infinity and NaN, which give the IEEE result as torch does: an infinity plus a finite value is that infinity, +inf plus -inf is NaN, and a NaN operand gives NaN. Subnormals and other finite values outside the ranges are outside. A finite compile-time constant outside them is reported as assumes_domain; data is not checked.}];
  let AssumesDomain = 1;
  let Note = [{qualified_rne_add.py states the correction for the add; the subtraction a - b is the add a + (-b), whose negation is exact. The f32 subs that f32_arithmetic=bf16 retypes to BF16 use this lowering too. Infinity and NaN behave as for the add, NaN bits included.}];
  let Inputs = [Input<0, "mag_pow2", -32, 32>, Input<1, "mag_pow2", -32, 32>];
  let Because = [S_hw_vadd_bf16_result, S_hw_vmaximum_bf16_compare, S_torch_arith_subf_bf16_result_by_atlas_mlir, S_torch_sub_bf16, S_torch_add_bf16, S_torch_bf16_binary_float_then_round, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_arith_mulf_bf16_result : Rule {  // torch/arith.mulf:bf16.result
  let Subject = Site_arith_mulf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{a * b is rounded once to the nearest BF16, ties to even.}];
  let Domain = [{finite normal inputs and signed zero.}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmul_bf16_result, S_torch_arith_mulf_bf16_result_by_hw, S_torch_mul_bf16, S_torch_bf16_binary_float_then_round, S_torch_bf16_f32_to_bf16_rne];
}

def R_atlas_mlir_arith_divf_bf16_result : Rule {  // atlas-mlir/arith.divf:bf16.result
  let Subject = Site_arith_divf_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{a / b is computed as a * rcp(b) with the hardware reciprocal table. This is a declared approximation of torch's single-rounding divide.}];
  let Domain = [{a numerator and a positive normal denominator in the ranges listed under Inputs of triton-atlas/arith.divf:bf16.result. The denominator's declared reciprocal ranges [1, 32] and [1, 65536] lie inside the widest, so the compiler checks constants against the widest only.}];
  let DiffersFromTorch = [{two roundings (the reciprocal table, then the multiply) and the table's error, where torch rounds the quotient once (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py:139-154).}];
  let AssumesDomain = 1;
  let See = ["torch/arith.mulf:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_arith_divf_bf16_result_by_atlas_mlir];
}

def R_atlas_mlir_math_rsqrt_bf16_result : Rule {  // atlas-mlir/math.rsqrt:bf16.result
  let Subject = Site_math_rsqrt_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{rsqrt(x) is computed as rcp(sqrt(x)) with the hardware tables, a declared approximation of torch's rsqrt.}];
  let Domain = [{the domain of atlas-mlir/math.sqrt:bf16.result, listed under Inputs of triton-atlas/math.rsqrt:bf16.result.}];
  let DiffersFromTorch = [{two table approximations compound (sqrt, then reciprocal), where torch rounds rsqrt once (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py:155-170).}];
  let AssumesDomain = 1;
  let See = ["atlas-mlir/math.sqrt:bf16.result", "atlas-mlir/arith.divf:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_rsqrt_bf16_result_by_atlas_mlir];
}

def R_atlas_mlir_math_exp_bf16_result : Rule {  // atlas-mlir/math.exp:bf16.result
  let Subject = Site_math_exp_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{exp uses the hardware table, a declared approximation of torch's exp, only on a declared input range. An input outside it is never clamped.}];
  let Domain = [{atlas-mlir's general exp lane, the range listed under Inputs of hw/math.exp:bf16.result@exp_clamp=false.}];
  let DiffersFromTorch = [{on the domain, 274 of the 33,860 codes differ from torch's BF16 exp by 1 ulp, none by more (derived/math.exp:bf16.result#torch).}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir also declares two narrower variants, which triton-atlas does not use: a standalone source exp on |x| <= 32 (codes 0x0080..0x4200 and 0x8080..0xC200), and a non-positive lane on [-128, 0] or -inf.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_exp_bf16_result_by_atlas_mlir, S_derived_math_exp_bf16_result_by_torch];
}

def R_atlas_mlir_math_tanh_bf16_result : Rule {  // atlas-mlir/math.tanh:bf16.result
  let Subject = Site_math_tanh_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{tanh is the hardware tanh table (Q16 truncation, 32-entry interpolation, exactly 1 at |x| >= 4, BF16 rounding to nearest even), not torch's tanh rounded once. Only a BF16 tanh is admitted; a source f32 tanh is not admitted automatically.}];
  let Domain = [{every finite BF16 code. Infinity and NaN are outside it (triton-atlas/float.nan).}];
  let DiffersFromTorch = [{the table's tanh: Q16 truncation, 32-entry interpolation and exactly 1 at |x| >= 4, not torch's tanh rounded once.}];
  let AssumesDomain = 1;
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_tanh_bf16_result_by_atlas_mlir, S_atlas_mlir_math_tanh_bf16_result_by_hw];
}

def R_torch_arith_negf_bf16_result : Rule {  // torch/arith.negf:bf16.result
  let Subject = Site_arith_negf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{-x flips the sign bit only, as torch does, including signed zero and infinities.}];
  let Domain = [{every BF16 code except NaN; NaN is outside it (triton-atlas/float.nan).}];
  let AssumesDomain = 1;
  let Note = [{The VPU has no bitwise instruction, so the sign-bit flip atlas-mlir uses is not available. A NaN input would come back as the canonical 0x7FC0, not with its sign flipped. Never 0 - x, which gives +0 for x = +0.}];
  let See = ["torch/arith.mulf:bf16.result", "triton-atlas/float.nan"];
  let Because = [S_torch_arith_negf_bf16_result_by_atlas_mlir, S_torch_arith_negf_bf16_result_by_hw, S_torch_neg_bf16];
}

def R_triton_atlas_math_absf_bf16_support : Rule {  // triton-atlas/math.absf:bf16.support
  let Subject = Site_math_absf_bf16;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{abs(x) clears the sign bit, as torch does, for every code.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{Clearing the sign bit needs a bitwise AND, which the VPU lacks. A max(x, -x) form would differ at signed zero and NaN. atlas-mlir compiles no abs.}];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_refuse_abs];
}

def R_torch_arith_maximumf_bf16_result : Rule {  // torch/arith.maximumf:bf16.result
  let Subject = Site_arith_maximumf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{torch.maximum compares numerically and returns NaN when either input is NaN.}];
  let Domain = [{every BF16 code except -0 (0x8000) and NaN. There the raw-bit total order of hw/vmaximum.bf16.compare agrees with the numeric order.}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir uses the device max only inside its own sequences and admits no source maximum.}];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_maximumf_bf16_result_by_atlas_mlir, S_torch_maximum_minimum_nan_propagating];
}

def R_torch_arith_maxnumf_bf16_result : Rule {  // torch/arith.maxnumf:bf16.result
  let Subject = Site_arith_maxnumf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{as torch/arith.maximumf:bf16.result on its domain, where no input is NaN and maxnum and maximum agree.}];
  let Domain = [{as torch/arith.maximumf:bf16.result: NaN inputs are outside it (triton-atlas/float.nan).}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.maximum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.maximumf. The two differ only when an input is NaN.}];
  let See = ["torch/arith.maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_maximumf_bf16_result_by_atlas_mlir, S_torch_fmax_fmin_nan_ignoring, S_torch_maximum_minimum_nan_propagating];
}

def R_torch_arith_minimumf_bf16_result : Rule {  // torch/arith.minimumf:bf16.result
  let Subject = Site_arith_minimumf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{torch.minimum compares numerically and returns NaN when either input is NaN.}];
  let Domain = [{every BF16 code except -0 (0x8000) and NaN. There the raw-bit total order of hw/vmaximum.bf16.compare agrees with the numeric order.}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir admits no source minimum.}];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_minimumf_bf16_result_by_atlas_mlir, S_torch_maximum_minimum_nan_propagating];
}

def R_torch_arith_minnumf_bf16_result : Rule {  // torch/arith.minnumf:bf16.result
  let Subject = Site_arith_minnumf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{as torch/arith.minimumf:bf16.result on its domain, where no input is NaN and minnum and minimum agree.}];
  let Domain = [{as torch/arith.minimumf:bf16.result: NaN inputs are outside it (triton-atlas/float.nan).}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.minimum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.minimumf. The two differ only when an input is NaN.}];
  let See = ["torch/arith.minimumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_minimumf_bf16_result_by_atlas_mlir, S_torch_fmax_fmin_nan_ignoring, S_torch_maximum_minimum_nan_propagating];
}

def R_atlas_mlir_math_sqrt_bf16_result : Rule {  // atlas-mlir/math.sqrt:bf16.result
  let Subject = Site_math_sqrt_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{sqrt is the hardware table, a declared approximation of torch's correctly rounded square root. atlas-mlir uses it only inside rsqrt and RMSNorm; triton-atlas also admits a standalone sqrt on the same domain.}];
  let Domain = [{positive normal BF16 in the range listed under Inputs of hw/math.sqrt:bf16.result.}];
  let DiffersFromTorch = [{a table approximation of sqrt, where torch's square root is correctly rounded (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py).}];
  let AssumesDomain = 1;
  let See = ["atlas-mlir/math.rsqrt:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_sqrt_bf16_result_by_atlas_mlir];
}

def R_triton_atlas_math_log_bf16_support : Rule {  // triton-atlas/math.log:bf16.support
  let Subject = Site_math_log_bf16;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{log computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no log on the device. The VPU's tables (hw/vpu.tables.result) have VLOG2, which is untested, and no natural log.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_no_host_fallback];
}

def R_triton_atlas_math_log2_bf16_support : Rule {  // triton-atlas/math.log2:bf16.support
  let Subject = Site_math_log2_bf16;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{log2 computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no log2 on the device. VLOG2 is untested.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_no_host_fallback];
}

def R_triton_atlas_math_sin_bf16_support : Rule {  // triton-atlas/math.sin:bf16.support
  let Subject = Site_math_sin_bf16;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{sin computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no sin on the device. VSIN is untested.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_no_host_fallback];
}

def R_triton_atlas_math_cos_bf16_support : Rule {  // triton-atlas/math.cos:bf16.support
  let Subject = Site_math_cos_bf16;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{cos computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no cos on the device. VCOS is untested.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_no_host_fallback];
}

def R_triton_atlas_arith_select_dynamic_support : Rule {  // triton-atlas/arith.select:dynamic.support
  let Subject = Site_arith_select_dynamic;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{data-dependent where/select computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{The VPU has no select instruction, and atlas-mlir runs select predicates on the host. where with a compile-time mask is triton-atlas/arith.select:static.result.}];
  let See = ["torch/arith.maximumf:bf16.result", "torch/arith.minimumf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_no_host_fallback];
}

def R_triton_atlas_arith_cmpf_bf16_support : Rule {  // triton-atlas/arith.cmpf:bf16.support
  let Subject = Site_arith_cmpf_bf16;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{comparisons compute as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{The VPU has no compare instruction, and atlas-mlir runs mask predicates on the host.}];
  let See = ["torch/arith.maximumf:bf16.result", "torch/arith.minimumf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_no_host_fallback];
}

def R_atlas_mlir_tt_reduce_addf_bf16_result : Rule {  // atlas-mlir/tt.reduce:addf:bf16.result
  let Subject = Site_tt_reduce_addf_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{A row sum over several tiles takes one per-tile row_sum at a time, left to right, and combines them with the truncating VPU add, not torch/arith.addf:bf16.result. Every row sum, a softmax denominator included, starts from a +0 seed, as atlas-mlir's reduce_sum does.}];
  let Domain = [{finite inputs.}];
  let DiffersFromTorch = [{a pairwise FP32 tree rounded to BF16 per tile and a truncating add across tiles, instead of torch's f32 reduction order rounded once.}];
  let DiffersFromAtlasMlir = [{a softmax denominator here starts from the +0 seed, while atlas-mlir's softmax starts it at the first tile's sum (sums[0]); the values are equal (exp outputs are never -0) and this costs one extra VPU add per row (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/row_softmax.py).}];
  let AssumesDomain = 1;
  let Because = [S_hw_vredsum_row_bf16_result, S_hw_vadd_bf16_result, S_atlas_mlir_tt_reduce_addf_bf16_result_by_atlas_mlir, S_triton_atlas_tt_reduce_addf_bf16_result_seed];
}

def R_atlas_mlir_tt_reduce_maximumf_bf16_result : Rule {  // atlas-mlir/tt.reduce:maximumf:bf16.result
  let Subject = Site_tt_reduce_maximumf_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{A row maximum runs on the device with the hardware's total bit ordering, from a -inf initializer. Inside softmax, per-tile maxima combine with the element-wise device max.}];
  let Domain = [{all BF16 values except -0, ordered per hw/vmaximum.bf16.compare. The lowering rule triton-atlas/tt.reduce:maximumf:bf16.result reports a -0 constant.}];
  let AssumesDomain = 1;
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and a NaN is ordered by its bits instead of propagating.}];
  let Because = [S_hw_vmaximum_bf16_compare, S_atlas_mlir_tt_reduce_maximumf_bf16_result_by_atlas_mlir];
}

def R_atlas_mlir_tt_reduce_maxnumf_bf16_result : Rule {  // atlas-mlir/tt.reduce:maxnumf:bf16.result
  let Subject = Site_tt_reduce_maxnumf_bf16;
  let Role = "meaning";
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{as atlas-mlir/tt.reduce:maximumf:bf16.result on its domain, where no input is NaN and maxnum and maximum agree.}];
  let Domain = [{as atlas-mlir/tt.reduce:maximumf:bf16.result (no -0), and rows free of NaN (triton-atlas/float.nan).}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0 (torch treats them as equal); NaN rows are outside the domain.}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.max over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["atlas-mlir/tt.reduce:maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_atlas_mlir_tt_reduce_maximumf_bf16_result_by_atlas_mlir];
}

def R_torch_tt_reduce_minimumf_bf16_result : Rule {  // torch/tt.reduce:minimumf:bf16.result
  let Subject = Site_tt_reduce_minimumf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{a row min returns torch's amin, which propagates NaN and treats -0 and +0 as equal.}];
  let Domain = [{rows free of NaN and of mixed-sign zeros. There the raw-bit total order agrees with torch's amin. The lowering rule triton-atlas/tt.reduce:minimumf:bf16.result reports a -0 constant.}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir compiles no row min; this domain is triton-atlas's own.}];
  let See = ["atlas-mlir/tt.reduce:maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_tt_reduce_minimumf_bf16_result_by_atlas_mlir, S_torch_amin_bf16];
}

def R_torch_tt_reduce_minnumf_bf16_result : Rule {  // torch/tt.reduce:minnumf:bf16.result
  let Subject = Site_tt_reduce_minnumf_bf16;
  let Role = "meaning";
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{as torch/tt.reduce:minimumf:bf16.result on its domain, where no input is NaN and minnum and minimum agree.}];
  let Domain = [{as torch/tt.reduce:minimumf:bf16.result (no -0), and rows free of NaN (triton-atlas/float.nan).}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.min over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["torch/tt.reduce:minimumf:bf16.result", "atlas-mlir/tt.reduce:maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_tt_reduce_minimumf_bf16_result_by_atlas_mlir, S_torch_amin_bf16, S_torch_no_nan_ignoring_min_reduction, S_torch_fmax_fmin_nan_ignoring];
}

def R_hw_arith_addf_bf16_result_add_rounding_truncate : Rule {  // hw/arith.addf:bf16.result@add_rounding=truncate
  let Subject = Site_arith_addf_bf16;
  let When = [Setting<add_rounding, "truncate">];
  let Authority = Auth_hw;
  let Replaces = ["hw/arith.addf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a + b is one VPU add.}];
  let Lowering = [{one VPU add.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{the FP32 result is truncated to BF16 (upper 16 bits kept), where torch rounds to nearest even. NaN results are the canonical 0x7FC0.}];
  let DiffersFromAtlascc = [{the f32 sum is truncated to BF16, where atlascc's host rounds it to nearest even (atlascc/float.result).}];
  let See = ["torch/arith.addf:bf16.result@add_rounding=rne"];
  let Because = [S_hw_vadd_bf16_result];
}

def R_hw_arith_subf_bf16_result_add_rounding_truncate : Rule {  // hw/arith.subf:bf16.result@add_rounding=truncate
  let Subject = Site_arith_subf_bf16;
  let When = [Setting<add_rounding, "truncate">];
  let Authority = Auth_hw;
  let Replaces = ["hw/arith.subf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a - b is one VPU sub.}];
  let Lowering = [{one VPU sub.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{the FP32 result is truncated to BF16 (upper 16 bits kept), where torch rounds to nearest even. NaN results are the canonical 0x7FC0.}];
  let DiffersFromAtlascc = [{the f32 sum is truncated to BF16, where atlascc's host rounds it to nearest even (atlascc/float.result).}];
  let See = ["torch/arith.subf:bf16.result@add_rounding=rne"];
  let Because = [S_hw_vadd_bf16_result];
}

def R_hw_arith_mulf_bf16_result : Rule {  // hw/arith.mulf:bf16.result
  let Subject = Site_arith_mulf_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{a * b is one VPU mul, rounded to the nearest BF16, ties to even.}];
  let Lowering = [{one VPU mul.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{NaN results are the canonical 0x7FC0; torch's NaN bits depend on its CPU kernel (torch/arith.mulf:bf16.result).}];
  let Because = [S_hw_vmul_bf16_result];
}

def R_triton_atlas_arith_negf_bf16_result : Rule {  // triton-atlas/arith.negf:bf16.result
  let Subject = Site_arith_negf_bf16;
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/arith.negf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{-x is x * -1, one VPU mul by 0xBF80.}];
  let Lowering = [{one VPU mul by -1.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{a NaN input gives the canonical 0x7FC0 instead of the NaN with its sign bit flipped (torch/arith.negf:bf16.result).}];
  let Note = [{The VPU has no bitwise instruction, so a sign-bit flip is not available.}];
  let See = ["hw/arith.mulf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_tt_dot_f8_result_matmul_unit_mxu1 : Rule {  // hw/tt.dot:f8.result@matmul_unit=mxu1
  let Subject = Site_tt_dot_f8;
  let When = [Setting<matmul_unit, "mxu1">];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{each `tl.dot` K chain runs on MXU1: per K32 instruction, the products and the incoming BF16 partial are summed with 32-bit integer anchor arithmetic and rounded to BF16 once.}];
  let Lowering = [{every K chain on MXU1.}];
  let Domain = [{FP8 operand codes the encoder can emit.}];
  let DiffersFromTorch = [{torch accumulates in f32 and rounds once at the end; MXU1 rounds to BF16 after every K32 instruction, aligns by truncation and wraps outside derived/kchain.bound (export/tt.dot:f8.result).}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_derived_kchain_bound_by_atlas_mlir];
}

def R_hw_tt_dot_f8_result_matmul_unit_mxu0 : Rule {  // hw/tt.dot:f8.result@matmul_unit=mxu0
  let Subject = Site_tt_dot_f8;
  let When = [Setting<matmul_unit, "mxu0">];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{each `tl.dot` K chain runs on MXU0, which rounds to BF16 after every multiply-add.}];
  let Lowering = [{every K chain on MXU0.}];
  let Domain = [{FP8 operand codes the encoder can emit.}];
  let DiffersFromTorch = [{one BF16 rounding per multiply-add instead of f32 accumulation; also differs from MXU1 and the export's chain.}];
  let DiffersFromAtlascc = [{one BF16 rounding per multiply-add on MXU0, where atlascc runs K32 chains on MXU1 (atlascc/matmul.fp8.result).}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result];
}

def R_triton_atlas_tt_dot_f8_seed : Rule {  // triton-atlas/tt.dot:f8.seed
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "seed";
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.dot:f8.seed"];
  let Status = "implemented";
  let Meaning = [{a `tl.dot` accumulator chain over ascending K32 tiles starts from +0, or from the author's accumulator rounded to BF16, and each instruction continues from the previous BF16 partial.}];
  let Lowering = [{reset or BF16 accumulator push, then one MXU instruction per K32 tile.}];
  let Domain = [{as hw/tt.dot:f8.result@matmul_unit=mxu1.}];
  let DiffersFromAtlasMlir = [{only when an author's nonzero accumulator is pushed as BF16, which atlas-mlir refuses (atlas-mlir integration/refactor@65c8d22c docs/fp8-numerical-contract.md:78,111; python/atlas_mlir_native/graph_precision.py:274-281,311); atlas-mlir's own segment chaining in tile_abi seeds later segments the same way, and is equal (atlas-mlir@59b2a93 python/atlas_mlir_native/tile_abi.py:27-39).}];
  let DiffersFromAtlascc = [{only when a nonzero accumulator is pushed that is not the previous BF16 partial of a K-segment chain: atlascc's first segment starts from +0, and each later segment is seeded with the preceding BF16 partial, so our push of that partial gives the same bits (atlascc/matmul.fp8.result).}];
  let Note = [{A nonzero accumulator is lowered as given: Triton's combine fold puts an f32 `acc + bias` there before we see the kernel, and pass 2 cannot tell it from one the author wrote. The push matches reference.py's seeded chain on penguin-perfmodel@bb2d5cd (rtl-numerics, MXU0 and MXU1, K 32 to 128).}];
  let DiffersFromTorch = [{only when a nonzero accumulator is pushed: it joins the chain before its roundings, where torch adds it after an f32 matmul (export/tt.dot:f8.accumulate).}];
  let See = ["hw/tt.dot:f8.result@matmul_unit=mxu1", "export/tt.dot:f8.accumulate"];
  let Because = [S_hw_tt_dot_f8_seed_by_hw, S_atlascc_matmul_fp8_device, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_f8_bias_fold_bias_into_dot_true : Rule {  // triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "bias";
  let When = [Setting<fold_bias_into_dot, "true">];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.dot:f8.bias@fold_bias_into_dot=true"];
  let Status = "implemented";
  let Meaning = [{a separate bias add after a K chain that starts from zero, whose other operand is the chain's result directly or through exact casts (`acc.to(bf16) + bias`), is folded: the bias is pushed as the chain's initial BF16 accumulator. Nothing else may sit between the dot and the add: relu(acc) + b stays an add.}];
  let Lowering = [{BF16 accumulator push of the bias, then the K chain.}];
  let Domain = [{as hw/tt.dot:f8.result@matmul_unit=mxu1.}];
  let DiffersFromTorch = [{the bias is added inside the chain, before the per-instruction roundings, instead of once after the matmul.}];
  let DiffersFromAtlasMlir = [{folding the bias into the accumulator; atlas-mlir adds the bias after the readout as a separate round-to-nearest-even add and refuses folding (atlas-mlir integration/refactor@65c8d22c docs/fp8-numerical-contract.md:119-129).}];
  let DiffersFromAtlascc = [{the bias joins the chain before its roundings, where atlascc adds it after the scaled readout (atlascc/matmul.fp8.result).}];
  let See = ["hw/tt.dot:f8.result@matmul_unit=mxu1", "triton-atlas/tt.dot:f8.seed"];
  let Because = [S_hw_tt_dot_f8_seed_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_f8_bias_bias_on_mxu_false_fold_bias_into_dot_false : Rule {  // triton-atlas/tt.dot:f8.bias@bias_on_mxu=false,fold_bias_into_dot=false
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "bias";
  let When = [Setting<fold_bias_into_dot, "false">, Setting<bias_on_mxu, "false">];
  let Authority = Auth_triton_atlas;
  let Replaces = ["triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=false"];
  let Status = "implemented";
  let Meaning = [{a separate bias add after a K chain stays an add, lowered per the add rule of add_rounding. A bias that Triton's combine fold already put into the accumulator is pushed (triton-atlas/tt.dot:f8.seed).}];
  let Lowering = [{the K chain, then the BF16 add of the active add_rounding.}];
  let Domain = [{as that add entry.}];
  let See = ["hw/arith.addf:bf16.result@add_rounding=truncate", "hw/arith.subf:bf16.result@add_rounding=truncate", "torch/arith.addf:bf16.result@add_rounding=rne", "triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true", "triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false"];
  let Because = [S_triton_atlas_tt_dot_f8_bias_fold_bias_into_dot_false_by_export, S_triton_atlas_bias_add_and_fold_option];
}

def R_triton_atlas_tt_dot_f8_bias_bias_on_mxu_true_fold_bias_into_dot_false : Rule {  // triton-atlas/tt.dot:f8.bias@bias_on_mxu=true,fold_bias_into_dot=false
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "bias";
  let When = [Setting<fold_bias_into_dot, "false">, Setting<bias_on_mxu, "true">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{under matmul_unit=mxu1 and add_rounding=rne, a bias add after a K chain that starts from zero is rounded once to the nearest BF16, ties to even, as torch/arith.addf:bf16.result@add_rounding=rne does, with the add done on MXU1. The add is `y + b`. y is the chain's result through exact casts, optionally multiplied by one column scale `s` that is a loaded vector (`acc.to(bf16) * tl.load(S + n)[None, :]`). b is a loaded column vector (`tl.load(B + n)[None, :]`). Any other bias add keeps the add of add_rounding. With another matmul_unit or add_rounding the option has no effect.}];
  let Lowering = [{per 32x32 output tile, after the chain's readout: z = y * 2^t on the VPU (the host packs the scale as s * 2^t, or a loaded 2^t vector multiplies when there is no scale), z pushed into the MXU1 accumulator, one MXU1 instruction that adds the two pieces of b * 2^t (hi and lo, each one FP8 weight, times a constant selector tile), the readout, then a VPU multiply by 2^-t, a loaded vector. 2 or 3 VPU ops and one MXU1 instruction instead of the 59-op add. The host packer derives t, the pieces and the vectors from the scale and bias arguments.}];
  let Domain = [{every FP8 code the chain accepts, and per output column a finite bias b, a scale s that is zero or a normal number with s and s * 2^t in [2^-107, 2^127 / (K * 480^2 * (1 + 2^-8)^(K/32))] in magnitude (no scale: s = 1), where K is the kernel's contraction length. The packer checks this when it packs the kernel's inputs and raises a ValueError that names the column and bias_on_mxu=false. Inside it, y and z are never infinite, NaN or subnormal.}];
  let AssumesDomain = 1;
  let DiffersFromTorch = [{only the sum -0 + -0 gives +0: a -0 bias added to a -0 y (a negative scale on an all-zero dot) returns +0, because MXU1 never returns -0, where torch gives -0.}];
  let DiffersFromAtlascc = [{only -0 + -0 gives +0, where atlascc's host add keeps -0 (atlascc/float.result).}];
  let Note = [{Why one MXU1 rounding equals the exact add: the anchor tree truncates the aligned terms 17 bits below the result's last bit, and a BF16 bias spans 8 bits, so a truncated bit cannot turn a sum just above half an ulp into a tie. Every BF16 y (all 65,536 codes) with every finite BF16 b (65,280 codes) matches IEEE round-to-nearest-even except the -0 + -0 pair and the pairs whose y * 2^t is not zero or normal, which the domain's bounds keep out; the matches include sums that round to a subnormal and sums that overflow to infinity, since the unshift multiply rounds them as the IEEE add does: every nonzero MXU1 result is a multiple of 2^-19 and below K * 480^2 * (1 + 2^-8)^(K/32) (480 is the largest FP8 magnitude the MXU multiplies, and each K32 instruction rounds once). Checked on penguin-perfmodel@bb2d5cd with rtl-numerics, with the pieces and shifts of this packer. Infinity and NaN cannot reach y: the dot saturates.}];
  let See = ["torch/arith.addf:bf16.result@add_rounding=rne", "hw/tt.dot:f8.result@matmul_unit=mxu1", "triton-atlas/tt.dot:f8.bias@bias_on_mxu=false,fold_bias_into_dot=false"];
  let Because = [S_triton_atlas_tt_dot_f8_bias_on_mxu, S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_bias];
}

def R_triton_atlas_tt_dot_f8_fusion : Rule {  // triton-atlas/tt.dot:f8.fusion
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "fusion";
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.dot:f8.fusion"];
  let Status = "implemented";
  let Meaning = [{a sum of two dots that Triton's frontend already merged into one accumulator runs as that one K chain.}];
  let Note = [{Triton's combine pass makes this form from `tl.dot(a, b) + tl.dot(c, d)` (it folds an f32 add of a zero-accumulator dot into the other dot's accumulator) before we see the kernel, so the merged chain is lowered as given.}];
  let Lowering = [{one K chain over both contractions, in the order Triton emits them.}];
  let Domain = [{as hw/tt.dot:f8.result@matmul_unit=mxu1.}];
  let DiffersFromTorch = [{one chain rounded per K32 instruction, instead of two rounded results joined by an add (export/tt.dot:f8.fusion).}];
  let DiffersFromAtlasMlir = [{Triton's merged accumulator runs as one K chain; atlas-mlir's export keeps one graph node per contraction and joins them with a separate add (atlas-mlir integration/refactor@65c8d22c docs/fp8-numerical-contract.md:73-83,126-129).}];
  let DiffersFromAtlascc = [{one chain holds both products and rounds per K32 instruction, where atlascc rounds each matmul's readout and adds the two on the host (atlascc/matmul.fp8.result, atlascc/float.result).}];
  let See = ["hw/tt.dot:f8.result@matmul_unit=mxu1", "triton-atlas/tt.dot:f8.seed", "export/tt.dot:f8.fusion"];
  let Because = [S_hw_vmatmul_mxu1_result, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_bf16_result_dot_bf16_operands_quantize_fp8 : Rule {  // triton-atlas/tt.dot:bf16.result@dot_bf16_operands=quantize_fp8
  let Subject = Site_tt_dot_bf16;
  let When = [Setting<dot_bf16_operands, "quantize_fp8">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{each BF16 `tl.dot` operand is packed to FP8 with the static power-of-two exponent the author declares for that dot, then contracted as a quantized matmul. The exponents come from the `dot_fp8_scales` option: one (loc, s_x, s_w) entry per `tt.dot`, keyed by the dot's source location as the manifest writes it. The manifest records each entry next to its dot.}];
  let Lowering = [{hw/vpack.bf16.fp8.result with the declared exponent per operand: PACK with code clamp(s,-5,1)+127, and an exponent outside that range costs one exact power-of-two VPU multiply first (we keep codes in 122..128, which atlas-mlir 8ee175c admitted; 79fd101 admits 0..255, so a later change may drop this multiply). A BF16 transpose in front of the dot is moved behind the PACK, so the XLU transposes FP8. Then the dot entries, then the output rescale: the result times 2^(s_x+s_w), one VPU multiply, or two when the sum is outside [-126, 127].}];
  let Domain = [{as hw/vpack.bf16.fp8.result and the dot entries. A dot with no entry, an entry naming no dot, or two entries for one loc is a compile error naming the loc, and so is a quantized dot whose accumulator is a bias (only the chain's last step is rescaled; Triton's combine folds an f32 `acc + bias` there, so add the bias after a BF16 cast of the dot). A BF16 subnormal operand with an exponent below -5 is not flushed to +0 as PACK alone would: the pre-PACK multiply lifts it into range.}];
  let DiffersFromTorch = [{a precision change the author asked for; torch would multiply the BF16 operands.}];
  let Retype = "bf16->fp8";
  let Note = [{For computed BF16 operands only; an author with FP8 codes and scales writes tl.dot_scaled instead.}];
  let See = ["triton-atlas/tt.dot:bf16.support@dot_bf16_operands=refuse", "hw/vpack.bf16.fp8.result"];
  let Because = [S_hw_vpack_bf16_fp8_result, S_hw_vpack_bf16_fp8_result_by_atlas_mlir, S_triton_atlas_tt_dot_bf16_result_dot_bf16_operands_quantize_fp8_by_hw, S_triton_atlas_dot_bf16_operands_option];
}

def R_hw_vpack_bf16_fp8_result : Rule {  // hw/vpack.bf16.fp8.result
  let Subject = Site_vpack_bf16_fp8;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{one `vpack.bf16.fp8` with E8M0 scale code c: each BF16 element is divided by 2^(c-127) (the exponent clamped to [-128, 127]) and rounded to nearest even to a 4-bit significand, then written as E4M3. A result above 448 (480 included) or an infinity saturates to +-448 (0x7E, 0xFE); a result below 2^-6, a zero, a BF16 subnormal and a NaN become +0.}];
  let Lowering = [{one atlas.virtual_pack_fp8 with scale code c.}];
  let Domain = [{every BF16 code and every scale code 0..255 on the hardware. We keep c in 122..128, which atlas-mlir 8ee175c admitted; 79fd101 admits 0..255, so a later change may widen it.}];
  let Note = [{A negative result that rounds to zero is +0, not -0.}];
  let See = ["triton-atlas/tt.dot:bf16.result@dot_bf16_operands=quantize_fp8"];
  let Because = [S_hw_vpack_bf16_fp8_result, S_hw_vpack_bf16_fp8_result_by_atlas_mlir];
}

def R_triton_atlas_f32_result_f32_arithmetic_bf16 : Rule {  // triton-atlas/f32.result@f32_arithmetic=bf16
  let Subject = Group_f32;
  let When = [Setting<f32_arithmetic, "bf16">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{f32 element-wise arithmetic runs as the BF16 rule of the same op. The kernel's metadata lists every retyped op.}];
  let Lowering = [{retype each f32 element-wise op to BF16, then lower it per its BF16 rule.}];
  let Domain = [{as each op's BF16 rule.}];
  let DiffersFromTorch = [{BF16 rounding (truncation for adds under add_rounding=truncate) instead of f32 arithmetic.}];
  let DiffersFromAtlascc = [{an f32 op runs as the BF16 rule of the same op, so an add truncates under add_rounding=truncate, where atlascc's host rounds a BF16 add to nearest even; a host op typed f32 may stay f32 there, which is not checked (atlascc/float.result).}];
  let Retype = "f32->bf16";
  let Note = [{A `tl.dot` result and its zero-started K32 accumulator chain are always legal in f32, with either value of f32_arithmetic: Triton refuses `out_dtype=bfloat16` for a dot.}];
  let See = ["hw/arith.addf:bf16.result@add_rounding=truncate", "hw/arith.subf:bf16.result@add_rounding=truncate", "hw/arith.mulf:bf16.result", "triton-atlas/f32.arith.rounded_once"];
  let Replaces = ["triton-atlas/f32.chain"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_refuse_no_exact_route];
}

def R_triton_atlas_f32_support_f32_arithmetic_refuse : Rule {  // triton-atlas/f32.support@f32_arithmetic=refuse
  let Subject = Group_f32;
  let Aspect = "support";
  let When = [Setting<f32_arithmetic, "refuse">];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{f32 element-wise arithmetic is refused with a named error, except casts at load and store and a `tl.dot` result with its zero-started K32 accumulator chain. An f32 constant that BF16 cannot hold exactly is refused too.}];
  let Domain = [{none for the refused ops.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_refuse_no_exact_route];
}

def R_triton_atlas_f32_arith_rounded_once : Rule {  // triton-atlas/f32.arith.rounded_once
  let Subject = Group_f32_arith;
  let Role = "meaning";
  let Aspect = "rounded_once";
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{One f32 add, sub, mul or div whose two operands each come straight from a widening cast of a BF16 value (arith.extf or tt.fp_to_fp) or are a constant BF16 holds exactly, and whose only user rounds it to BF16 (to nearest even), equals the BF16 op rounded to nearest even on the same operands, bit for bit.}];
  let Domain = [{as that BF16 op.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "torch/arith.addf:bf16.result@add_rounding=rne"];
  let Note = [{The compiler does not rewrite the pattern: the op follows triton-atlas/f32.result@f32_arithmetic=bf16, and its differs_torch flag stays on a mul or div.}];
  let Because = [S_triton_atlas_f32_rounded_once];
}

def R_triton_atlas_tt_reduce_addf_bf16_result_add_rounding_truncate : Rule {  // triton-atlas/tt.reduce:addf:bf16.result@add_rounding=truncate
  let Subject = Site_tt_reduce_addf_bf16;
  let When = [Setting<add_rounding, "truncate">];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:addf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row sum is one VPU row sum per 32-lane tile, then the tile sums combined left to right with the VPU add, starting from a +0 seed tile.}];
  let Lowering = [{a +0 seed tile, then VREDSUM_ROW per tile, each added to the running sum with the VPU add, left to right, as atlas-mlir's reduce_sum starts (reduction.py:201-211 at the pinned commit). One extra VPU add per row.}];
  let DiffersFromAtlasMlir = [{a softmax denominator here starts from the +0 seed, while atlas-mlir's softmax starts it at the first tile's sum (sums[0]); the values are equal (exp outputs are never -0) and this costs one extra VPU add per row (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/row_softmax.py) (atlas-mlir/tt.reduce:addf:bf16.result).}];
  let DiffersFromAtlascc = [{an f32 tree per tile rounded to BF16 and truncating adds across tiles, where atlascc sums on the host and rounds to nearest even; its summation order and accumulator are not checked (atlascc/float.result).}];
  let Note = [{The seed changes one result: a row of all -0 sums to +0, where a sum started from the first tile would give -0. The same lowering serves every row sum, including a softmax denominator, where exp outputs are never -0, so the seed changes no value there.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{a pairwise FP32 tree rounded to BF16 per tile and a truncating add across tiles, instead of torch's f32 reduction order rounded once.}];
  let See = ["hw/arith.addf:bf16.result@add_rounding=truncate", "triton-atlas/tt.reduce:addf:bf16.result@add_rounding=rne"];
  let Because = [S_hw_vredsum_row_bf16_result, S_triton_atlas_authorities_strict, S_triton_atlas_tt_reduce_addf_bf16_result_seed];
}

def R_triton_atlas_tt_reduce_addf_bf16_result_add_rounding_rne : Rule {  // triton-atlas/tt.reduce:addf:bf16.result@add_rounding=rne
  let Subject = Site_tt_reduce_addf_bf16;
  let When = [Setting<add_rounding, "rne">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{a row sum is one VPU row sum per 32-lane tile, then the tile sums combined left to right with the exact BF16 add (rounded once to nearest even), starting from a +0 seed tile.}];
  let Lowering = [{as triton-atlas/tt.reduce:addf:bf16.result@add_rounding=truncate, with each add across tiles lowered as torch/arith.addf:bf16.result@add_rounding=rne (59 VPU ops). The add to the +0 seed stays one VPU add: adding +0 to a BF16 value is exact, so it already rounds to nearest even.}];
  let Domain = [{every BF16 code within a tile; the tile sums added across tiles must lie in the exact add's domain (each a signed zero or |x| in [2^-32, 2^32]). Data is not checked.}];
  let AssumesDomain = 1;
  let DiffersFromAtlasMlir = [{as triton-atlas/tt.reduce:addf:bf16.result@add_rounding=truncate (atlas-mlir/tt.reduce:addf:bf16.result).}];
  let DiffersFromAtlascc = [{an f32 tree per tile rounded to BF16, then nearest-even adds across tiles, where atlascc sums on the host and rounds once; its summation order and accumulator are not checked (atlascc/float.result).}];
  let DiffersFromTorch = [{a pairwise FP32 tree rounded to BF16 per tile and a rounded add across tiles, instead of torch's f32 reduction order rounded once.}];
  let Note = [{An author who picks add_rounding=rne gets no truncating add inside a row sum. A row of one tile has no add across tiles, so it costs nothing extra.}];
  let See = ["torch/arith.addf:bf16.result@add_rounding=rne", "triton-atlas/tt.reduce:addf:bf16.result@add_rounding=truncate"];
  let Because = [S_hw_vredsum_row_bf16_result, S_torch_arith_addf_bf16_result_by_atlas_mlir, S_triton_atlas_authorities_strict, S_triton_atlas_tt_reduce_addf_bf16_result_seed];
}

def R_triton_atlas_tt_reduce_maximumf_bf16_result : Rule {  // triton-atlas/tt.reduce:maximumf:bf16.result
  let Subject = Site_tt_reduce_maximumf_bf16;
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:maximumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row max is one VPU row max per tile, then the tile results combined left to right with the element-wise VPU max.}];
  let Lowering = [{VREDMAX_ROW per tile, then VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating.}];
  let See = ["hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result", "atlas-mlir/tt.reduce:maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_reduce_maxnumf_bf16_result : Rule {  // triton-atlas/tt.reduce:maxnumf:bf16.result
  let Subject = Site_tt_reduce_maxnumf_bf16;
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:maxnumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row max is one VPU row max per tile, then the tile results combined left to right with the element-wise VPU max. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{VREDMAX_ROW per tile, then VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins.}];
  let Note = [{Triton's default tl.max over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["triton-atlas/tt.reduce:maximumf:bf16.result", "hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result", "atlas-mlir/tt.reduce:maxnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_reduce_minimumf_bf16_result : Rule {  // triton-atlas/tt.reduce:minimumf:bf16.result
  let Subject = Site_tt_reduce_minimumf_bf16;
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:minimumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row min is one VPU row min per tile, then the tile results combined left to right with the element-wise VPU min.}];
  let Lowering = [{VREDMIN_ROW per tile, then VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating (torch/tt.reduce:minimumf:bf16.result).}];
  let See = ["hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_reduce_minnumf_bf16_result : Rule {  // triton-atlas/tt.reduce:minnumf:bf16.result
  let Subject = Site_tt_reduce_minnumf_bf16;
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:minnumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row min is one VPU row min per tile, then the tile results combined left to right with the element-wise VPU min. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{VREDMIN_ROW per tile, then VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins (torch/tt.reduce:minnumf:bf16.result).}];
  let Note = [{Triton's default tl.min over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["triton-atlas/tt.reduce:minimumf:bf16.result", "hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_arith_maximumf_bf16_result : Rule {  // hw/arith.maximumf:bf16.result
  let Subject = Site_arith_maximumf_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{maximum(a, b) is one VPU max on the raw-bit total order; on a tie the right operand is kept.}];
  let Lowering = [{one VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:maximumf:bf16.result, at signed zero and NaN (torch/arith.maximumf:bf16.result).}];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_hw_arith_maxnumf_bf16_result : Rule {  // hw/arith.maxnumf:bf16.result
  let Subject = Site_arith_maxnumf_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{maximum(a, b) is one VPU max on the raw-bit total order; on a tie the right operand is kept. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{one VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:maximumf:bf16.result, at signed zero and NaN. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins (torch/arith.maxnumf:bf16.result).}];
  let Note = [{Triton's default tl.maximum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.maximumf. The two differ only when an input is NaN.}];
  let See = ["hw/arith.maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_hw_arith_minimumf_bf16_result : Rule {  // hw/arith.minimumf:bf16.result
  let Subject = Site_arith_minimumf_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{minimum(a, b) is one VPU min on the raw-bit total order; on a tie the right operand is kept.}];
  let Lowering = [{one VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:minimumf:bf16.result, at signed zero and NaN (torch/arith.minimumf:bf16.result).}];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_hw_arith_minnumf_bf16_result : Rule {  // hw/arith.minnumf:bf16.result
  let Subject = Site_arith_minnumf_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{minimum(a, b) is one VPU min on the raw-bit total order; on a tie the right operand is kept. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{one VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:minimumf:bf16.result, at signed zero and NaN. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins (torch/arith.minnumf:bf16.result).}];
  let Note = [{Triton's default tl.minimum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.minimumf. The two differ only when an input is NaN.}];
  let See = ["hw/arith.minimumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_triton_atlas_tt_clampf_bf16_result : Rule {  // triton-atlas/tt.clampf:bf16.result
  let Subject = Site_tt_clampf_bf16;
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.clampf:bf16.result", "triton-atlas/tt.clampf:bf16.support"];
  let Status = "implemented";
  let Meaning = [{clamp(x, lo, hi) is min(max(x, lo), hi), each per hw/arith.maximumf:bf16.result and hw/arith.minimumf:bf16.result.}];
  let Lowering = [{one VPU max, then one VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as hw/arith.maximumf:bf16.result and hw/arith.minimumf:bf16.result at signed zero and NaN; when lo > hi the result is hi.}];
  let See = ["hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_triton_atlas_authorities_strict,
                 S_triton_atlas_tt_clampf_bf16_support_by_atlas_mlir];
}

def R_triton_atlas_arith_select_static_result : Rule {  // triton-atlas/arith.select:static.result
  let Subject = Site_arith_select_static;
  let Authority = Auth_triton_atlas;
  let Meaning = [{`tl.where` with a mask known at compile time (from index ranges and shapes) selects lanes during lowering; no arithmetic is added.}];
  let Lowering = [{lane selection fixed at compile time.}];
  let Domain = [{compile-time masks only; a data-dependent mask is refused per triton-atlas/arith.select:dynamic.support.}];
  let See = ["triton-atlas/arith.select:dynamic.support", "triton-atlas/arith.cmpf:bf16.support", "triton-atlas/tt.clampf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_no_host_fallback, S_triton_atlas_refuse_no_exact_route];
}

def R_hw_math_exp_bf16_result_exp_clamp_false : Rule {  // hw/math.exp:bf16.result@exp_clamp=false
  let Subject = Site_math_exp_bf16;
  let When = [Setting<exp_clamp, "false">];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{exp(x) is one VPU exp table lookup over the full input range.}];
  let Lowering = [{one VPU exp; no clamp is inserted.}];
  let Domain = [{every BF16 code compiles; the comparison with atlas-mlir/math.exp:bf16.result holds on the Inputs ranges. A compile-time constant outside them is reported as assumes_domain; data is not checked.}];
  let DiffersFromTorch = [{a table approximation of exp. For finite x <= -336 the result is not exp(x): +inf at -336 and 2.6e10 at -1000 (read from the RTL table at the penguin-perfmodel pin); -inf gives +0.}];
  let DiffersFromAtlascc = [{a VPU table approximation, where atlascc computes the function on the host CPU (atlascc/float.result).}];
  let Approx = "atlas-mlir/math.exp:bf16.result";
  let See = ["triton-atlas/math.exp:bf16.result@exp_clamp=true", "atlas-mlir/math.exp:bf16.result"];
  let Inputs = [Input<0, "max_abs", 0, 80>];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_math_exp_bf16_result_exp_clamp_false_by_hw];
}

def R_triton_atlas_math_exp_bf16_result_exp_clamp_true : Rule {  // triton-atlas/math.exp:bf16.result@exp_clamp=true
  let Subject = Site_math_exp_bf16;
  let When = [Setting<exp_clamp, "true">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{exp(x) is computed as exp(max(x, -200)), avoiding the table's defect below -336.}];
  let Lowering = [{one VPU max with -200 (0xC348), then one VPU exp.}];
  let Domain = [{every BF16 code compiles; the comparison with atlas-mlir/math.exp:bf16.result holds on the Inputs ranges. A compile-time constant outside them is reported as assumes_domain; data is not checked.}];
  let DiffersFromTorch = [{as hw/math.exp:bf16.result@exp_clamp=false on [-200, +inf); below -200 the result is the table's value at -200, which is +0.}];
  let DiffersFromAtlascc = [{a VPU table approximation, where atlascc computes the function on the host CPU (atlascc/float.result).}];
  let Approx = "atlas-mlir/math.exp:bf16.result";
  let Note = [{The clamp applies to math.exp only; math.exp2 is never clamped (hw/math.exp2:bf16.result). On |x| <= 80 (the Inputs range) the clamp returns x unchanged, so the result equals hw/math.exp:bf16.result@exp_clamp=false there.}];
  let See = ["hw/math.exp:bf16.result@exp_clamp=false", "hw/arith.maximumf:bf16.result", "hw/math.exp2:bf16.result", "atlas-mlir/math.exp:bf16.result"];
  let Inputs = [Input<0, "max_abs", 0, 80>];
  let Because = [S_triton_atlas_math_exp_bf16_result_exp_clamp_true_by_hw, S_triton_atlas_exp_clamp_option, S_triton_atlas_exp_clamp_default_on, S_triton_atlas_exp_clamp_wired_in_spec_pr];
}

def R_hw_math_exp2_bf16_result : Rule {  // hw/math.exp2:bf16.result
  let Subject = Site_math_exp2_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{exp2(x) is one VPU exp2 table lookup.}];
  let Lowering = [{one VPU exp2.}];
  let Domain = [{integer-valued inputs in the range listed under Inputs, where the table gives exactly 2^x. A compile-time constant outside it is reported as assumes_domain; data is not checked.}];
  let Inputs = [Input<0, "integer", -133, 88>];
  let DiffersFromTorch = [{integer inputs from 89 to 127 give +inf, although 2^x is finite in BF16 (read from the RTL table at the penguin-perfmodel pin). Non-integer inputs are outside the domain.}];
  let DiffersFromAtlascc = [{a VPU table approximation, where atlascc computes the function on the host CPU (atlascc/float.result).}];
  let AssumesDomain = 1;
  let See = ["triton-atlas/math.log:bf16.support", "triton-atlas/math.log2:bf16.support", "triton-atlas/math.sin:bf16.support", "triton-atlas/math.cos:bf16.support"];
  let Replaces = ["triton-atlas/math.exp2:bf16.support"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_math_exp2_bf16_result_by_hw, S_triton_atlas_math_exp2_bf16_support_by_atlas_mlir];
}

def R_triton_atlas_arith_divf_bf16_result : Rule {  // triton-atlas/arith.divf:bf16.result
  let Subject = Site_arith_divf_bf16;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Replaces = ["hw/arith.divf:bf16.result"];
  let Meaning = [{a / b is a * rcp(b), the VPU reciprocal table followed by one VPU mul.}];
  let Lowering = [{one VPU rcp, then one VPU mul.}];
  let Domain = [{every BF16 code compiles; the comparison with atlas-mlir/arith.divf:bf16.result holds on the Inputs ranges. A compile-time constant outside them is reported as assumes_domain; data is not checked.}];
  let DiffersFromTorch = [{two roundings and the table's error, where torch rounds the quotient once.}];
  let DiffersFromAtlasMlir = [{every BF16 code compiles, a wider domain than atlas-mlir's bounded reciprocal (a positive normal denominator in 2^-63..2^63) (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py:23-31,139-154) (atlas-mlir/arith.divf:bf16.result).}];
  let DiffersFromAtlascc = [{two roundings and the reciprocal table's error, where atlascc divides in f32 and rounds once (atlascc/float.result).}];
  let Approx = "atlas-mlir/arith.divf:bf16.result";
  let See = ["hw/arith.mulf:bf16.result"];
  let Inputs = [Input<0, "mag_pow2", -63, 63, "numerator">, Input<1, "pos_pow2", -63, 63, "denominator">];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_arith_divf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_math_sqrt_bf16_result : Rule {  // hw/math.sqrt:bf16.result
  let Subject = Site_math_sqrt_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{sqrt(x) is one VPU sqrt table lookup over the full input range.}];
  let Lowering = [{one VPU sqrt.}];
  let Domain = [{every BF16 code compiles; the comparison with atlas-mlir/math.sqrt:bf16.result holds on the Inputs ranges. A compile-time constant outside them is reported as assumes_domain; data is not checked.}];
  let DiffersFromTorch = [{a table approximation; the sign is ignored, so sqrt(-4) = 2 where torch gives NaN.}];
  let DiffersFromAtlascc = [{a VPU table approximation, where atlascc computes the function on the host CPU (atlascc/float.result).}];
  let Approx = "atlas-mlir/math.sqrt:bf16.result";
  let Inputs = [Input<0, "pos_pow2", -63, 63>];
  let See = ["atlas-mlir/math.sqrt:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_math_sqrt_bf16_result_by_hw];
}

def R_triton_atlas_math_rsqrt_bf16_result : Rule {  // triton-atlas/math.rsqrt:bf16.result
  let Subject = Site_math_rsqrt_bf16;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Replaces = ["hw/math.rsqrt:bf16.result"];
  let Meaning = [{rsqrt(x) is rcp(sqrt(x)), the VPU sqrt table followed by the reciprocal table.}];
  let Lowering = [{one VPU sqrt, then one VPU rcp.}];
  let Domain = [{every BF16 code compiles; the comparison with atlas-mlir/math.rsqrt:bf16.result holds on the Inputs ranges. A compile-time constant outside them is reported as assumes_domain; data is not checked.}];
  let DiffersFromTorch = [{two table approximations compound; negative inputs give rcp(sqrt(|x|)) where torch gives NaN.}];
  let DiffersFromAtlascc = [{two VPU table approximations, where atlascc computes the function on the host CPU (atlascc/float.result).}];
  let Approx = "atlas-mlir/math.rsqrt:bf16.result";
  let Note = [{The VPU has no reciprocal square root instruction.}];
  let See = ["hw/math.sqrt:bf16.result", "triton-atlas/arith.divf:bf16.result", "atlas-mlir/math.rsqrt:bf16.result"];
  let Inputs = [Input<0, "pos_pow2", -63, 63>];
  let Because = [S_hw_math_rsqrt_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_math_tanh_bf16_result : Rule {  // hw/math.tanh:bf16.result
  let Subject = Site_math_tanh_bf16;
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{tanh(x) is one VPU tanh table lookup.}];
  let Lowering = [{one VPU tanh.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{Q16 truncation, 32-entry interpolation and exactly 1 at |x| >= 4, not torch's tanh rounded once.}];
  let DiffersFromAtlascc = [{a VPU table approximation, where atlascc computes the function on the host CPU (atlascc/float.result).}];
  let Approx = "atlas-mlir/math.tanh:bf16.result";
  let See = ["atlas-mlir/math.tanh:bf16.result"];
  let Because = [S_hw_math_tanh_bf16_result_by_hw, S_hw_math_tanh_bf16_result_by_atlas_mlir];
}

def R_hw_float_nan : Rule {  // hw/float.nan
  let Subject = Group_float;
  let Role = "modifies";
  let Aspect = "nan";
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{NaN and infinity follow each instruction's hardware behaviour, as its rule states: arithmetic NaN results are the canonical 0x7FC0, the unary tables return their stored outputs, and PACK flushes NaN to +0 and saturates infinities to +-448.}];
  let Lowering = [{none of its own; each op's rule applies.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{NaN payloads and signs are not kept; PACK never produces NaN or infinity.}];
  let See = ["hw/arith.addf:bf16.result@add_rounding=truncate", "hw/arith.subf:bf16.result@add_rounding=truncate", "hw/arith.mulf:bf16.result", "triton-atlas/float.nan"];
  let Because = [S_hw_vpack_bf16_fp8_result, S_hw_vpack_bf16_fp8_result_by_atlas_mlir, S_hw_float_nan_by_hw];
}

def R_triton_atlas_tt_extern_elementwise_nv_expf_f32_result : Rule {  // triton-atlas/tt.extern_elementwise:__nv_expf:f32.result
  let Subject = Site_tt_extern_elementwise_nv_expf_f32;
  let Role = "refines";
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{Triton's `libdevice.exp` (the extern symbol `__nv_expf`, an f32 function) stands for math.exp. The f32 policy applies first: with f32_arithmetic=bf16 it runs as the BF16 exp of the active exp_clamp value; with f32_arithmetic=refuse it is refused.}];
  let Lowering = [{the f32 policy's retype, then the exp rule of the active options.}];
  let Domain = [{as the exp rule it runs as.}];
  let DiffersFromTorch = [{the BF16 table exp (and the exp_clamp choice) where torch runs libdevice exp in f32; the difference is the exp rule's.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "triton-atlas/f32.support@f32_arithmetic=refuse", "hw/math.exp:bf16.result@exp_clamp=false", "triton-atlas/math.exp:bf16.result@exp_clamp=true", "atlas-mlir/math.exp:bf16.result"];
  let Because = [S_triton_atlas_tt_extern_elementwise___nv_expf_f32_result_by_triton, S_triton_atlas_libdevice_extern_map, S_triton_atlas_extern_refines_math_op, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_tt_extern_elementwise_nv_rsqrtf_f32_result : Rule {  // triton-atlas/tt.extern_elementwise:__nv_rsqrtf:f32.result
  let Subject = Site_tt_extern_elementwise_nv_rsqrtf_f32;
  let Role = "refines";
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{Triton's `libdevice.rsqrt` (the extern symbol `__nv_rsqrtf`, an f32 function) stands for math.rsqrt: triton-atlas/math.rsqrt:bf16.result. The f32 policy applies first: with f32_arithmetic=bf16 it runs as the BF16 rsqrt; with f32_arithmetic=refuse it is refused.}];
  let Lowering = [{the f32 policy's retype, then the BF16 rsqrt rule.}];
  let Domain = [{as the rsqrt rule it runs as.}];
  let DiffersFromTorch = [{the BF16 table rsqrt (sqrt, then reciprocal) where torch runs libdevice rsqrt in f32; the difference is the rsqrt rule's.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "triton-atlas/f32.support@f32_arithmetic=refuse", "triton-atlas/math.rsqrt:bf16.result", "atlas-mlir/math.rsqrt:bf16.result"];
  let Because = [S_triton_atlas_tt_extern_elementwise___nv_rsqrtf_f32_result_by_triton, S_triton_atlas_libdevice_extern_map, S_triton_atlas_extern_rsqrt_torch_maps_atlas_mlir, S_triton_atlas_extern_refines_math_op, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_tt_extern_elementwise_other_support : Rule {  // triton-atlas/tt.extern_elementwise:other.support
  let Subject = Site_tt_extern_elementwise_other;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{every other extern call is refused with an error naming its symbol.}];
  let Domain = [{none.}];
  let Note = [{Every libdevice function takes and returns f32 or f64; a BF16 argument fails in Triton's frontend before pass 1.}];
  let Because = [S_triton_atlas_tt_extern_elementwise_other_support_by_triton, S_triton_atlas_libdevice_extern_map];
}

def R_triton_atlas_float_nan : Rule {  // triton-atlas/float.nan
  let Subject = Group_float;
  let Role = "meaning";
  let Aspect = "nan";
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{NaN and infinity follow the source op, never the quantizer's behaviour.}];
  let Domain = [{NaN-free inputs, and an infinity only as the operand of a max or min. A NaN constant, or an infinite constant with another user, is reported as assumes_domain on hw/float.nan; data is not checked.}];
  let See = ["hw/float.nan"];
  let Because = [S_hw_vadd_bf16_result, S_triton_atlas_float_nan_by_atlas_mlir, S_hw_float_nan_by_hw, S_triton_atlas_nan_inf_policy];
}

def R_export_tt_dot_f8_result : Rule {  // export/tt.dot:f8.result
  let Subject = Site_tt_dot_f8;
  let Role = "meaning";
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{an FP8 x FP8 tt.dot with an f32 result is the export's contraction: its unit, K order and encoding (the other export entries on tt.dot:f8); the f32 result is the BF16 chain readout widened exactly.}];
  let Domain = [{codes the encoder emits, with every partial and the result inside derived/kchain.bound.}];
  let AssumesDomain = 1;
  let See = ["export/tt.dot:f8.unit", "export/tt.dot:f8.accumulate", "export/tt.dot:f8.encoding"];
  let Because = [S_derived_kchain_bound_by_atlas_mlir, S_export_tt_dot_f8_result_by_export, S_hw_vmatmul_mxu1_result];
}

def R_triton_atlas_tt_load_masked_result : Rule {  // triton-atlas/tt.load:masked.result
  let Subject = Site_tt_load_masked;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{masked-off lanes hold exactly the kernel's `other` value}];
  let Lowering = [{the load fills masked-off lanes with `other` before any arithmetic reads them.}];
  let Domain = [{masks pass 4 can resolve at compile time; `other` a constant. Any other mask is refused.}];
  let Note = [{atlas-mlir's softmax pads with -32 inside its own sequence (atlas-mlir/aten.softmax.mask); a TTIR kernel gets exactly the `other` it wrote.}];
  let Because = [S_triton_atlas_tt_load_masked_result_by_triton, S_triton_atlas_masked_load_other_values];
}

def R_triton_atlas_tt_store_f32_result : Rule {  // triton-atlas/tt.store:f32.result
  let Subject = Site_tt_store_f32;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{an f32 store writes the value exactly; under the f32 policy the value is BF16-representable, so the store is an exact widening}];
  let Lowering = [{the BF16 value widened exactly into the f32 output buffer.}];
  let Domain = [{values the f32 policy produced; every BF16 value widens exactly.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_tt_store_f32_result_by_triton, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_scf_for_result : Rule {  // triton-atlas/scf.for.result
  let Subject = Site_scf_for;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{iterations run in program order; loop-carried float values are never reassociated across iterations}];
  let Lowering = [{the loop body unrolled or iterated in program order; with `keep_k_loop` a `tl.dot` K chain is iterated at run time, reading out and pushing its BF16 partial each K32 step (the bits unrolling gives).}];
  let Domain = [{loops with compile-time trip counts; runtime control flow is refused by pass 1.}];
  let Because = [S_triton_atlas_scf_for_result_by_triton, S_triton_atlas_no_unreported_numerics];
}

def R_triton_atlas_arith_constant_f32_result_f32_arithmetic_bf16 : Rule {  // triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16
  let Subject = Site_arith_constant_f32;
  let When = [Setting<f32_arithmetic, "bf16">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{an f32 constant is rounded once to the nearest BF16 (ties to even) and listed as retyped}];
  let Lowering = [{the constant rounded once to BF16 at compile time.}];
  let Domain = [{every finite f32 constant.}];
  let DiffersFromTorch = [{an f32 constant that BF16 cannot hold exactly is rounded to BF16, so it changes by up to half a BF16 ulp where torch keeps f32.}];
  let Retype = "f32->bf16";
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_arith_constant_f32_result_f32_arithmetic_refuse : Rule {  // triton-atlas/arith.constant:f32.result@f32_arithmetic=refuse
  let Subject = Site_arith_constant_f32;
  let When = [Setting<f32_arithmetic, "refuse">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{an f32 constant is accepted when it is exactly a BF16 value, else refused (triton-atlas/f32.support@f32_arithmetic=refuse)}];
  let Lowering = [{the constant used as its BF16 value.}];
  let Domain = [{f32 constants that are exactly BF16 values.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "triton-atlas/f32.support@f32_arithmetic=refuse"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_arith_extf_bf16_f32_result : Rule {  // triton-atlas/arith.extf:bf16->f32.result
  let Subject = Site_arith_extf_bf16_f32;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{widening is exact}];
  let Lowering = [{no instruction: the BF16 value is kept.}];
  let Domain = [{every BF16 code.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_tt_fp_to_fp_bf16_f32_result : Rule {  // triton-atlas/tt.fp_to_fp:bf16->f32.result
  let Subject = Site_tt_fp_to_fp_bf16_f32;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{widening is exact}];
  let Lowering = [{no instruction: the BF16 value is kept.}];
  let Domain = [{every BF16 code.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_tt_fp_to_fp_bf16_f8_result : Rule {  // triton-atlas/tt.fp_to_fp:bf16->f8.result
  let Subject = Site_tt_fp_to_fp_bf16_f8;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{the cast is one PACK with scale code 127 (as hw/vpack.bf16.fp8.result): round to nearest even to a 4-bit significand; a value below 2^-6, a zero, a subnormal and a NaN become +0; a larger value saturates at +-448. A static activation scale is the kernel's own multiply by a constant power of two in front of the cast, an ordinary VPU multiply.}];
  let Lowering = [{pass 3 makes it an arith.truncf; pass 7 emits one atlas.virtual_pack_fp8 with scale code 127.}];
  let Domain = [{a BF16 operand and an E4M3 result with rounding rtne, every use of the result an operand of a tt.dot, directly (a transpose in between is refused). An FP8 store, an f32 source and E5M2 are refused.}];
  let DiffersFromTorch = [{torch's float8_e4m3fn cast keeps subnormals (down to 2^-9) and does not saturate: e4m3fn has no infinity, so above 448 it gives NaN (inferred, not stated by a Source); PACK flushes a value below 2^-6 to +0 and saturates at +-448.}];
  let Note = [{How atlascc quantizes activations (host or device PACK) is not checked, so no atlascc difference is stated.}];
  let See = ["hw/vpack.bf16.fp8.result"];
  let Because = [S_hw_vpack_bf16_fp8_result, S_hw_vpack_bf16_fp8_result_by_atlas_mlir, S_triton_atlas_fp8_activation_cast_form];
}

def R_triton_atlas_tt_fp_to_fp_f8_f32_result : Rule {  // triton-atlas/tt.fp_to_fp:f8->f32.result
  let Subject = Site_tt_fp_to_fp_f8_f32;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{widening is exact, and the BF16 cast that follows is exact too (every E4M3 value is a BF16 value), so the tt.dot reads the E4M3 code itself: an FP8 dot, with no PACK. The MXU reads a code with exponent field 0 as zero and 0x7F/0xFF as +-480 (hw/mxu.e4m3.decode). On codes other than 0x7F and 0xFF this equals a BF16 operand quantized by PACK with scale code 127 (hw/vpack.bf16.fp8.result), which also flushes subnormals to +0.}];
  let Lowering = [{pass 2 removes the cast and the BF16 cast after it; the dot, or a transpose of its second operand, reads the E4M3 value.}];
  let Domain = [{an E4M3 value widened to f32, narrowed to BF16 by arith.truncf or tt.fp_to_fp (rtne), every use of the BF16 value a tt.dot operand, through size-1 reshapes and then at most one tt.trans into the second operand. Codes other than 0x7F and 0xFF: codes that arrive as data are not checked. Other uses, E5M2 and an f32 dot are refused.}];
  let AssumesDomain = 1;
  let DiffersFromTorch = [{torch decodes the 14 nonzero codes with exponent field 0 as subnormals (down to 2^-9) and 0x7F/0xFF as NaN; the MXU reads the first as zero and the second as +-480.}];
  let Note = [{No difference from atlascc on the domain: atlascc also hands E4M3 codes to the MXU (atlascc/matmul.fp8.result), and its encoder never emits 0x7F, 0xFF or subnormal codes (export/tt.dot:f8.encoding). None from atlas-mlir either: its FP8 dot reads the same codes. Reading subnormals as zero matches the BF16 path under dot_bf16_operands = quantize_fp8, whose PACK flushes values below 2^-6 to +0, so the fold changes nothing there.}];
  let See = ["hw/vpack.bf16.fp8.result", "export/tt.dot:f8.encoding", "atlascc/matmul.fp8.result"];
  let Because = [S_hw_mxu_e4m3_decode, S_triton_atlas_fp8_load_fold];
}

def R_triton_atlas_arith_truncf_f32_bf16_result : Rule {  // triton-atlas/arith.truncf:f32->bf16.result
  let Subject = Site_arith_truncf_f32_bf16;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{the operand is already a BF16 value under the f32 policy, so narrowing is exact (and equals round-to-nearest- even)}];
  let Lowering = [{no instruction: the value is already BF16.}];
  let Domain = [{values the f32 policy keeps BF16-representable, and a tt.dot_scaled result.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_dot_scaled_form];
}

def R_triton_atlas_tt_fp_to_fp_f32_bf16_result : Rule {  // triton-atlas/tt.fp_to_fp:f32->bf16.result
  let Subject = Site_tt_fp_to_fp_f32_bf16;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{as arith.truncf:f32->bf16}];
  let Lowering = [{no instruction: the value is already BF16.}];
  let Domain = [{values the f32 policy keeps BF16-representable, and a tt.dot_scaled result.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_dot_scaled_form];
}

def R_triton_atlas_tt_dot_f32_support : Rule {  // triton-atlas/tt.dot:f32.support
  let Subject = Site_tt_dot_f32;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{an f32 matmul computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{The MXU takes only FP8 operands, so a `tl.dot` with f32 operands has no lowering.}];
  let Because = [S_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse_by_hw, S_triton_atlas_refuse_no_exact_route];
}

def R_triton_atlas_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1 : Rule {  // triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1
  let Subject = Site_tt_dot_scaled_e4m3_e4m3;
  let When = [Setting<matmul_unit, "mxu1">];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Replaces = ["hw/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1"];
  let Meaning = [{tl.dot_scaled on e4m3 codes is the MXU1 chain on the codes, BF16 readout once per K32 instruction, then two exact power-of-two multiplies in BF16: by the row scale 2^(s_x[i] - 127), then by the column scale 2^(s_w[j] - 127). The result is BF16, so a following arith.truncf to bf16 is exact.}];
  let Lowering = [{the host packer converts the u8 E8M0 scale codes to a BF16 row or column vector slot (c << 7 for 1..254, 2^-127 for 0, NaN for 255; the VPU multiply keeps the subnormal 2^-127 scale exactly, atlas-hw: penguin-perfmodel bb2d5cd rtl-math, and a run on it matched `chain x 2^-127` exactly on the code 0 lanes); pass 7 emits the K chain on MXU1 on the FP8 codes, the BF16 readout, then two VPU multiplies, by the row-scale tile and then by the column-scale tile. A constant scale folds to an exact BF16 splat; code 127 (a None scale) needs no multiply.}];
  let Domain = [{both formats e4m3 with codes the encoder emits; scale codes any E8M0 value, loaded from a kernel argument or a constant splat, constant along K for each row of the lhs and each column of the rhs (for K = 32 the scale shapes [M,1] and [N,1]; for K = 32 n a splat or a broadcast of an [M,1] or [N,1] load); fast_math false; the acc is Triton's zero splat; every partial and the result inside derived/kchain.bound, and both the row-rescaled intermediate and the rescaled result normal BF16 values (one that overflows or underflows is the assumed domain). Anything else is refused.}];
  let DiffersFromTorch = [{Triton's generic tl.dot_scaled upcasts each operand to BF16, scales it, and accumulates in f32; this result rounds to BF16 once per K32 instruction instead. A power-of-two scale commutes with that rounding, so the two differ only in the accumulation.}];
  let DiffersFromAtlasMlir = [{the rescale is per row and column, from Triton's [M,1] and [N,1] scales; atlas-mlir's graph path uses one constant exponent per node (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/graph_precision.py:265-271,331-339; exponent_restoration.py:1-8,160-170).}];
  let DiffersFromAtlascc = [{none inside the domain; outside it the two-step rescale can overflow or underflow where atlascc's single f32 rescale does not (atlascc/matmul.fp8.result).}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_derived_kchain_bound_by_atlas_mlir, S_export_e8m0_encoding, S_export_e8m0_encoding_by_atlas_mlir, S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_triton, S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_scaled_e4m3_e4m3_support_matmul_unit_mxu0 : Rule {  // triton-atlas/tt.dot_scaled:e4m3:e4m3.support@matmul_unit=mxu0
  let Subject = Site_tt_dot_scaled_e4m3_e4m3;
  let Aspect = "support";
  let When = [Setting<matmul_unit, "mxu0">];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{tl.dot_scaled with matmul_unit=mxu0 is refused: its meaning is the MXU1 chain.}];
  let Domain = [{none; refused with a named error.}];
  let See = ["triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1"];
  let Because = [S_hw_vmatmul_mxu0_result, S_hw_vmatmul_mxu1_result, S_triton_atlas_dot_scaled_form];
}

def R_export_tt_dot_scaled_e4m3_e4m3_result : Rule {  // export/tt.dot_scaled:e4m3:e4m3.result
  let Subject = Site_tt_dot_scaled_e4m3_e4m3;
  let Role = "meaning";
  let Authority = Auth_export;
  let Meaning = [{tl.dot_scaled on e4m3 codes is the export's qlinear contraction: the MXU1 chain on the codes, BF16 readout once per K32 instruction, then the output rescale y * 2^(s_x + s_w) in float32. The result is f32 and BF16-representable, so a following arith.truncf to bf16 is exact. A bias add after it follows the add rules.}];
  let Domain = [{both formats e4m3 with codes the encoder emits; scale codes any E8M0 value and constant along K for each row of the lhs and each column of the rhs (for K = 32 the scale shapes [M,1] and [N,1]); fast_math false; the acc is Triton's zero splat; every partial and the result inside derived/kchain.bound, and the rescaled result a normal BF16. Anything else is refused.}];
  let AssumesDomain = 1;
  let Note = [{The activation scale comes as a constant splat and the weight scales as a loaded [N,1] uint8 tensor (tt.load:u8). Scales that vary along K have no export meaning (qlinear takes no per-block exponents).}];
  let See = ["export/tt.dot:f8.result", "triton-atlas/tt.load:u8.result"];
  let Because = [S_export_e8m0_encoding, S_export_e8m0_encoding_by_atlas_mlir, S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_triton, S_export_tt_dot_scaled_e4m3_e4m3_result_by_export];
}

def R_triton_atlas_tt_dot_scaled_other_support : Rule {  // triton-atlas/tt.dot_scaled:other.support
  let Subject = Site_tt_dot_scaled_other;
  let Aspect = "support";
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{tl.dot_scaled with any format other than e4m3 for both operands is refused.}];
  let Domain = [{none; refused with a named error.}];
  let See = ["triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1", "export/tt.dot_scaled:e4m3:e4m3.result"];
  let Because = [S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_triton, S_triton_atlas_dot_scaled_form];
}

def R_triton_atlas_tt_load_u8_result : Rule {  // triton-atlas/tt.load:u8.result
  let Subject = Site_tt_load_u8;
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{a uint8 load is admitted only as a tl.dot_scaled operand (E4M3 codes, read through tt.bitcast) or scale operand (E8M0 codes), and moves the codes unchanged.}];
  let Lowering = [{the host packer converts u8 E8M0 codes to a BF16 row/column vector slot; pass 7 emits two VPU multiplies. A uint8 operand is packed as the FP8 codes it holds.}];
  let Domain = [{unmasked loads straight from a kernel argument whose only users are tl.dot_scaled operands (through tt.bitcast and tt.trans) and scale operands (through tt.broadcast); anything else, a masked load included, is refused.}];
  let See = ["triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1", "export/tt.dot_scaled:e4m3:e4m3.result"];
  let Because = [S_export_e8m0_encoding, S_export_e8m0_encoding_by_atlas_mlir, S_triton_atlas_tt_load_u8_result_by_triton, S_triton_atlas_dot_scaled_form];
}

#endif // TRITON_ATLAS_TTATLAS_NUMERICS
