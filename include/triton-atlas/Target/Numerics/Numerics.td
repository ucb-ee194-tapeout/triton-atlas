// The triton-atlas numerics spec: what each TTIR op that triton-atlas lowers means numerically, as TableGen records.
//
// The "why" of each rule is in NumericsSources.td, included below. tools/numerics-tblgen reads both files and
// writes, into the build tree:
//   Numerics.inc    the rule table, selectRule(), profile defaults and forbids, the sites (C++)
//   numerics_options.inc   the option tables as X-macros, for the ttatlas dialect's verifier
//   numerics.json          every record and source as JSON, for the Python package
//   numerics.md            the rules table: each rule next to its sources, for review
// The build fails when a site lacks a rule, a rule is ambiguous, or a rule is not backed by its sources (the backend's
// header lists every check). Never edit the generated files.
//
// Profiles: each kernel is compiled under one profile, the compile option numerics_profile.
//   isa        (default) an op means what its Atlas instruction sequence computes. Each op maps to one sequence stated
//              here; the compiler adds nothing else; an op with no stated sequence is refused. Hardware facts come from
//              the taped-out RTL first, then penguin-perfmodel built with the rtl-numerics feature.
//   reference  the exported model computed by atlas-mlir's declared semantics (reference_eval). Matmuls are K32 chains
//              with BF16 partials; quantized contractions follow the atlas-torchao export. Host-style ops take
//              PyTorch's rounding (torch eager at the version in the sources file), exact or refused. Table functions
//              are atlas-mlir's declared approximations (flagged): where the hardware can't give torch's bits, one
//              applies on its domain and the op is refused outside it.
// Both profiles are exact or refuse: never a silent approximation, never a host fallback.
//
// Rule ids: <authority>/<subject>.<aspect>[@<option>=<value>,...], for example hw/math.exp:bf16.result@exp_clamp=false.
// The backend builds the id from the record, so it is never written by hand.
//   authority  who defines the meaning (an Authority record says which profiles it may bind). Every refusal is
//              triton-atlas's: the compiler refuses, whatever meaning it can't meet.
//   subject    one TTIR op site (arith.addf:bf16, tt.dot:f8) or a group of sites (f32, float).
//   aspect     what the rule states: result (the value, rounding included), support (refused as a whole), unit,
//              accumulate (summation order), encoding, seed, bias, fusion, nan; and, for an f32 pattern under the
//              reference profile, rounded_once (one op rounded once to BF16) and chain (more than one rounding
//              before BF16).
//   @...       the option values the rule is for (its When), sorted by name; numerics_profile is never written,
//              since the authority already implies the profile.
// A site is a TTIR op with the qualifiers that change its meaning: element type (arith.addf:bf16), cast pair
// (arith.extf:bf16->f32), reduce combiner then type (tt.reduce:addf:bf16), operand formats (tt.dot_scaled:e4m3:e4m3),
// a condition (tt.load:masked), an extern symbol, or other for every remaining case.
//
// Roles: defines gives a site its value under a profile (exactly one rule per site, profile and option values);
// refines adds one property to it (unit, seed, bias), at most one per aspect; modifies is a cross-cutting override
// (NaN). Selecting: profile defaults < kernel options < a rule's own Sets (a per-op choice); profile Forbids apply last.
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

// A compile option with closed values. Values list the choices, default first. Kind is choice or bool (a bool's values
// are false and true).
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

// ---- Profiles and authorities ----

// A preset of option values: Defaults change an option's default under this profile; Forbids are settings it refuses.
// Every profile is a value of numerics_profile (the backend checks they agree).
class Profile<string name, list<Setting> defaults, list<Setting> forbids> {
  string Name = name;
  list<Setting> Defaults = defaults;
  list<Setting> Forbids = forbids;
}

// Who may define a meaning, and the profiles its rules may bind. An authority with no profiles appears only in the
// sources (it backs rules, it binds nothing).
class Authority<string name, list<Profile> profiles> {
  string Name = name;
  list<Profile> Profiles = profiles;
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
def numerics_profile : Option<"numerics_profile", ["isa", "reference"], "isa",
    "the meaning of every op; sets the defaults of the options below">;
def matmul_unit : Option<"matmul_unit", ["mxu1", "mxu0"], "mxu1",
    "which MXU runs each K chain">;
def exp_clamp : BoolOption<"exp_clamp", "false",
    "insert max(x, -200) before the exp table">;
def f32_arithmetic : Option<"f32_arithmetic", ["bf16", "refuse"], "bf16",
    "whether f32 element-wise work runs in BF16 (and is reported) or is refused">;
def dot_bf16_operands : Option<"dot_bf16_operands", ["refuse", "quantize_fp8"], "refuse",
    "a BF16 tl.dot operand is refused, or quantized to FP8 with the scales in dot_fp8_scales">;
def fold_bias_into_dot : BoolOption<"fold_bias_into_dot", "false",
    "seed the MXU accumulator with the bias">;
def dot_fp8_scales : DotScalesOption<"dot_fp8_scales",
    [{one (loc, s_x, s_w) entry per tt.dot that dot_bf16_operands=quantize_fp8 quantizes: the dot's source location as the manifest writes it, then the power-of-two exponents of its two operands. A missing, extra or duplicate loc is refused. Used only with dot_bf16_operands=quantize_fp8}],
    Setting<dot_bf16_operands, "quantize_fp8">>;
def : Requires<dot_bf16_operands, "quantize_fp8", dot_fp8_scales>;

// ---- Profiles and authorities ----
def Profile_isa : Profile<"isa",
    [Setting<exp_clamp, "true">],
    []>;
def Profile_reference : Profile<"reference",
    [Setting<f32_arithmetic, "refuse">],
    [Setting<matmul_unit, "mxu0">, Setting<exp_clamp, "true">, Setting<fold_bias_into_dot, "true">, Setting<f32_arithmetic, "bf16">]>;
def Auth_export : Authority<"export", [Profile_reference]>;
def Auth_torch : Authority<"torch", [Profile_reference]>;
def Auth_hw : Authority<"hw", [Profile_isa]>;
def Auth_atlas_mlir : Authority<"atlas-mlir", [Profile_reference]>;
def Auth_triton_atlas : Authority<"triton-atlas", [Profile_isa, Profile_reference]>;
def Auth_derived : Authority<"derived", []>;
// TTIR op definitions (Triton itself): a source authority only, it binds no profile.
def Auth_triton : Authority<"triton", []>;

include "triton-atlas/Target/Numerics/NumericsSources.td"

// ---- The Rule class ----

// A bound a rule's Domain puts on one operand. Pass 1 refuses a constant outside it (data is not checked), and the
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
  string Role = "defines";         // defines, refines or modifies
  string Aspect = "result";
  // The option values this rule is for. The options named in the When of a site's rules are the options that site's
  // meaning depends on: the backend then needs exactly one rule for each of their allowed values, under each profile.
  list<Setting> When = [];
  list<Setting> Sets = [];         // settings choosing this rule implies (a per-op choice); Forbids check them too
  list<Profile> Profiles;          // profiles the rule binds; each must be allowed by its Authority
  Authority Authority;
  string Status = "planned";       // planned, implemented (a lowering records it and a lit test shows it) or refused
  string Meaning;
  string Lowering = "";
  string Domain = "";
  list<Input> Inputs = [];         // the numeric bounds of the Domain, per operand
  // What the compiler reports about the rule (the manifest's numerics.rules entry, one per rule and site):
  //   DiffersFromTorch      how the result differs from torch's, with the bound on the difference when there is one;
  //                         the manifest's differs_torch flag is "this is non-empty" and its bound is this text.
  //   DiffersFromAtlasMlir  how the result differs from atlas-mlir's device code (the differs_atlas_mlir flag), cited.
  //   AssumesDomain         the Domain limits inputs that the compiler cannot check when the kernel runs, so the
  //                         result is a promise by the kernel there (the assumes_domain flag). A rule whose Domain
  //                         is every code, or is checked at compile time, leaves it 0.
  //   Retype                the type change the rule makes ("f32->bf16"); the manifest lists it under type_changes.
  // The approx flag needs no field: it is "the rule's authority is atlas-mlir".
  string DiffersFromTorch = "";
  string DiffersFromAtlasMlir = "";
  bit AssumesDomain = 0;
  string Retype = "";
  string Note = "";
  list<string> See = [];           // ids of related rules
  list<string> Replaces = [];      // ids of the old rules this one replaced (none may be a live rule)
  list<Source> Because;            // the sources (NumericsSources.td) that decide this rule
  assert !not(!empty(Profiles)), "a rule needs at least one profile";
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
def Site_tt_extern_elementwise_nv_expf_f32 : Site<"tt.extern_elementwise:__nv_expf:f32", "tt.extern_elementwise", 0>;
def Site_tt_extern_elementwise_nv_rsqrtf_f32 : Site<"tt.extern_elementwise:__nv_rsqrtf:f32", "tt.extern_elementwise", 0>;
def Site_tt_extern_elementwise_other : Site<"tt.extern_elementwise:other", "tt.extern_elementwise", 0>;
def Site_tt_dot_bf16 : Site<"tt.dot:bf16", "tt.dot", 0>;
def Site_tt_dot_f32 : Site<"tt.dot:f32", "tt.dot", 0>;
def Site_tt_dot_scaled_e4m3_e4m3 : Site<"tt.dot_scaled:e4m3:e4m3", "tt.dot_scaled", 0>;
def Site_tt_dot_scaled_other : Site<"tt.dot_scaled:other", "tt.dot_scaled", 0>;
def Site_tt_load_u8 : Site<"tt.load:u8", "tt.load", 0>;
def Site_math_log_bf16 : Site<"math.log:bf16", "math.log", 0>;
def Site_math_log2_bf16 : Site<"math.log2:bf16", "math.log2", 0>;
def Site_math_sin_bf16 : Site<"math.sin:bf16", "math.sin", 0>;
def Site_math_cos_bf16 : Site<"math.cos:bf16", "math.cos", 0>;
def Site_tt_fp_to_fp_other : Site<"tt.fp_to_fp:other", "tt.fp_to_fp", 0>;
def Site_arith_extf_other : Site<"arith.extf:other", "arith.extf", 0>;
def Site_arith_truncf_other : Site<"arith.truncf:other", "arith.truncf", 0>;

// ---- Groups ----
def Group_f32 : Group<"f32", [Site_arith_addf_f32, Site_arith_subf_f32, Site_arith_mulf_f32, Site_arith_divf_f32, Site_arith_maximumf_f32, Site_arith_minimumf_f32, Site_arith_maxnumf_f32, Site_arith_minnumf_f32, Site_math_exp_f32, Site_math_exp2_f32, Site_tt_reduce_addf_f32, Site_tt_reduce_maximumf_f32, Site_tt_reduce_minimumf_f32, Site_tt_reduce_maxnumf_f32, Site_tt_reduce_minnumf_f32, Site_math_sqrt_f32, Site_math_rsqrt_f32, Site_math_tanh_f32, Site_arith_negf_f32, Site_tt_clampf_f32, Site_tt_extern_elementwise_nv_expf_f32, Site_tt_extern_elementwise_nv_rsqrtf_f32]>;
// The f32 ops that round once: under the reference profile, one of them rounded to BF16 right away is defined.
def Group_f32_arith : Group<"f32.arith", [Site_arith_addf_f32, Site_arith_subf_f32, Site_arith_mulf_f32, Site_arith_divf_f32]>;
def Group_float : Group<"float", [], 1>;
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
def : NeutralOp<"tt.trans", "data movement, exact (FP8 codes too, including a tt.dot second operand or a tt.dot_scaled rhs)">;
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

def R_export_tt_dot_f8_encoding : Rule {  // export/tt.dot:f8.encoding
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "encoding";
  let Profiles = [Profile_reference];
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{Weights are E4M3 codes with exponent field 15 finite (max 448). 0x7F and 0xFF are never produced, and exponent-field-0 codes decode as signed zero. Each weight carries a power-of-two exponent at the site's granularity; a plain tt.dot has none, so its exponent is 0.}];
  let Lowering = [{weight codes and exponents are used unchanged; no re-encoding.}];
  let Domain = [{codes the encoder can emit. FP8 codes that arrive as data are not checked: they are a promise by the producer.}];
  let AssumesDomain = 1;
  let Note = [{torch's float8_e4m3fn decodes the 14 exponent-0 nonzero codes as subnormals and 0x7F/0xFF as NaN. This format decodes them as zero and never emits them, so do not decode weights with torch's float8 type.}];
  let Because = [S_export_tt_dot_f8_encoding_by_export];
}

def R_export_tt_dot_f8_unit : Rule {  // export/tt.dot:f8.unit
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "unit";
  let Profiles = [Profile_reference];
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{FP8 x FP8 contractions run on MXU1 (the inner-product tree, "ipt") with a BF16 readout. policy.json records this as the assumed on-chip unit, and without an allowed-unit list the export assumes MXU1 only.}];
  let Lowering = [{every K chain on MXU1.}];
  let Domain = [{all admitted FP8 codes.}];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_export_tt_dot_f8_unit_by_export, S_export_tt_dot_f8_unit_by_atlas_mlir];
}

def R_export_tt_dot_f8_accumulate : Rule {  // export/tt.dot:f8.accumulate
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "accumulate";
  let Profiles = [Profile_reference];
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{K is consumed in ascending index of the stored operand layout, 32 per instruction. The first instruction starts from +0, and each later one continues from the previous BF16 partial. A short final instruction is zero-padded. For conv2d, K is the im2col column order; for attention, the head dimension (q.k^T) or the key position (p.v).}];
  let Lowering = [{ascending K32 chain, reset then BF16-seeded continuation, +0 tail padding.}];
  let Domain = [{all admitted FP8 codes.}];
  let Note = [{The export writes this text only when an allowed-unit list is requested. atlas-mlir calls those keys an unmerged exporter proposal and assumes the same order when they are absent.}];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_export_tt_dot_f8_accumulate_by_export, S_export_tt_dot_f8_accumulate_by_atlas_mlir];
}

def R_export_tt_dot_f8_fusion : Rule {  // export/tt.dot:f8.fusion
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "fusion";
  let Profiles = [Profile_reference];
  let Authority = Auth_export;
  let Meaning = [{A sum of two matmul results is two separately rounded results joined by one add. The model graph has one node per contraction and a separate add node; contractions are never merged into one chain.}];
  let Lowering = [{two K chains, two readouts, one torch/arith.addf:bf16.result.}];
  let Domain = [{as the qlinear entries and torch/arith.addf:bf16.result.}];
  let Note = [{Triton's canonicalization can merge such a sum into one accumulator; the lowering must undo or refuse that form.}];
  let See = ["torch/arith.addf:bf16.result", "torch/arith.subf:bf16.result"];
  let Because = [S_export_tt_dot_f8_fusion_by_export, S_export_tt_dot_f8_fusion_by_atlas_mlir];
}

def R_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse : Rule {  // triton-atlas/tt.dot:bf16.support@dot_bf16_operands=refuse
  let Subject = Site_tt_dot_bf16;
  let Aspect = "support";
  let When = [Setting<dot_bf16_operands, "refuse">];
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{a BF16 matmul without FP8 operands computes as torch does.}];
  let Domain = [{none; a `tl.dot` with BF16 operands is refused with a named error.}];
  let Note = [{The MXU takes only FP8 operands, and triton-atlas has no host fallback. atlas-mlir runs this matmul on the host.}];
  let See = ["export/tt.dot:f8.unit"];
  let Because = [S_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse_by_atlas_mlir, S_triton_atlas_tt_dot_bf16_support_dot_bf16_operands_refuse_by_hw, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_dot_bf16_operands_option, S_triton_atlas_both_profiles_refusals];
}

def R_torch_arith_truncf_f32_bf16_result : Rule {  // torch/arith.truncf:f32->bf16.result
  let Subject = Site_arith_truncf_f32_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{arith.truncf rounds an f32 value once to the nearest BF16, ties to even.}];
  let Lowering = [{no instruction. On a `tl.dot` result or its zero-started K32 accumulator chain the MXU already reads out BF16, so the cast is exact. On a rounded-once f32 op (triton-atlas/f32.arith.rounded_once) the cast is the BF16 op's own rounding: pass 2 drops it with the op.}];
  let Domain = [{`tl.dot` results, zero-started K32 chains, and the one f32 add, sub, mul or div of BF16 values that this cast alone reads. Every other f32 to BF16 cast is refused with a named error.}];
  let Note = [{Triton 3.9.0 makes a dot's output f32, so kernels cast it. The VPU has no f32 arithmetic, and the compiler rejects f32 input buffers, so a kernel's inputs arrive as BF16 that the caller rounded. Under isa, triton-atlas/f32.result@f32_arithmetic=bf16 covers f32 values instead.}];
  let See = ["export/tt.dot:f8.accumulate", "triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_torch_arith_truncf_f32_bf16_result_by_atlas_mlir, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_tt_fp_to_fp_f32_bf16_result : Rule {  // torch/tt.fp_to_fp:f32->bf16.result
  let Subject = Site_tt_fp_to_fp_f32_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{tt.fp_to_fp rounds an f32 value once to the nearest BF16, ties to even.}];
  let Lowering = [{no instruction. On a `tl.dot` result or its zero-started K32 accumulator chain the MXU already reads out BF16, so the cast is exact. On a rounded-once f32 op (triton-atlas/f32.arith.rounded_once) the cast is the BF16 op's own rounding: pass 2 drops it with the op.}];
  let Domain = [{`tl.dot` results, zero-started K32 chains, and the one f32 add, sub, mul or div of BF16 values that this cast alone reads. Every other f32 to BF16 cast is refused with a named error.}];
  let Note = [{Triton 3.9.0 makes a dot's output f32, so kernels cast it. The VPU has no f32 arithmetic, and the compiler rejects f32 input buffers, so a kernel's inputs arrive as BF16 that the caller rounded. Under isa, triton-atlas/f32.result@f32_arithmetic=bf16 covers f32 values instead.}];
  let See = ["export/tt.dot:f8.accumulate", "triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_torch_arith_truncf_f32_bf16_result_by_atlas_mlir, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_arith_extf_bf16_f32_result : Rule {  // torch/arith.extf:bf16->f32.result
  let Subject = Site_arith_extf_bf16_f32;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{arith.extf widens BF16 to f32 exactly, for every code.}];
  let Lowering = [{a 16-bit left shift of the raw bits.}];
  let Domain = [{every BF16 code; atlas-mlir's vector route first refuses NaN.}];
  let Because = [S_torch_arith_extf_bf16_f32_result_by_atlas_mlir, S_torch_bf16_bf16_to_f32_exact];
}

def R_torch_tt_fp_to_fp_bf16_f32_result : Rule {  // torch/tt.fp_to_fp:bf16->f32.result
  let Subject = Site_tt_fp_to_fp_bf16_f32;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{tt.fp_to_fp widens BF16 to f32 exactly, for every code.}];
  let Lowering = [{a 16-bit left shift of the raw bits.}];
  let Domain = [{every BF16 code; atlas-mlir's vector route first refuses NaN.}];
  let Because = [S_torch_arith_extf_bf16_f32_result_by_atlas_mlir, S_torch_bf16_bf16_to_f32_exact];
}

def R_triton_atlas_cast_other_support : Rule {  // triton-atlas/cast.other.support
  let Subject = Group_cast_other;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{casts other than BF16 and f32 (f16, integers, bool) compute as torch does.}];
  let Domain = [{none; each such cast is refused with a named error.}];
  let Note = [{atlas-mlir declares no f16 and runs integer casts only on the host.}];
  let Because = [S_triton_atlas_cast_other_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_both_profiles_refusals];
}

def R_torch_arith_addf_bf16_result : Rule {  // torch/arith.addf:bf16.result
  let Subject = Site_arith_addf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Meaning = [{a + b is rounded once to the nearest BF16, ties to even, as torch's BF16 add does. Every bias add, residual add and other source add follows this.}];
  let Lowering = [{one of two exact routes: (1) a single VPU add where the inputs are proven to make the FP32 sum exactly representable in BF16, so the hardware's truncation changes nothing; (2) the qualified round-to-nearest sequence: the truncating VPU add plus a residual correction.}];
  let Domain = [{route 1: as proven per use. Route 2: signed zero or |x| in [2^-32, 2^32], BF16 codes 0x2F80..0x4F80 and 0xAF80..0xCF80.}];
  let AssumesDomain = 1;
  let Note = [{Pass 1 refuses every BF16 add and sub under the reference profile, naming this rule, until the exact add lands: the VPU add truncates (hw/arith.addf:bf16.result), so one VPU add would give other bits. A rounded-once f32 add is refused the same way.}];
  let Because = [S_hw_vadd_bf16_result, S_torch_arith_addf_bf16_result_by_atlas_mlir, S_torch_add_bf16, S_torch_bf16_binary_float_then_round, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_arith_subf_bf16_result : Rule {  // torch/arith.subf:bf16.result
  let Subject = Site_arith_subf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Meaning = [{a - b is rounded once to the nearest BF16, ties to even, as torch's BF16 sub does.}];
  let Lowering = [{one of two exact routes: (1) a single VPU add or sub where the inputs are proven to make the FP32 result exactly representable in BF16, so the hardware's truncation changes nothing; (2) the qualified round-to-nearest sequence: the truncating VPU op plus a residual correction.}];
  let Domain = [{route 1: as proven per use. Route 2: signed zero or |x| in [2^-32, 2^32], BF16 codes 0x2F80..0x4F80 and 0xAF80..0xCF80.}];
  let AssumesDomain = 1;
  let Note = [{qualified_rne_add.py states the correction for the add; the subtraction a - b is the add a + (-b), whose negation is exact. Pass 1 refuses every BF16 sub under the reference profile, naming this rule, until the exact add lands: the VPU sub truncates (hw/arith.subf:bf16.result), so one VPU sub would give other bits. A rounded-once f32 sub is refused the same way.}];
  let Because = [S_hw_vadd_bf16_result, S_torch_arith_subf_bf16_result_by_atlas_mlir, S_torch_sub_bf16, S_torch_add_bf16, S_torch_bf16_binary_float_then_round, S_torch_bf16_f32_to_bf16_rne];
}

def R_torch_arith_mulf_bf16_result : Rule {  // torch/arith.mulf:bf16.result
  let Subject = Site_arith_mulf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{a * b is rounded once to the nearest BF16, ties to even.}];
  let Lowering = [{one VPU mul.}];
  let Domain = [{finite normal inputs and signed zero.}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmul_bf16_result, S_torch_arith_mulf_bf16_result_by_hw, S_torch_mul_bf16, S_torch_bf16_binary_float_then_round, S_torch_bf16_f32_to_bf16_rne];
}

def R_atlas_mlir_arith_divf_bf16_result : Rule {  // atlas-mlir/arith.divf:bf16.result
  let Subject = Site_arith_divf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{a / b is computed as a * rcp(b) with the hardware reciprocal table. This is a declared approximation of torch's single-rounding divide.}];
  let Lowering = [{VPU rcp, then VPU mul.}];
  let Domain = [{a numerator and a positive normal denominator in the ranges listed under Inputs. The denominator's declared reciprocal ranges [1, 32] and [1, 65536] lie inside the widest, so the compiler checks constants against the widest only. A constant outside it is refused at compile time; a value that arrives as data is not checked, and the domain is a promise by the kernel.}];
  let Inputs = [Input<0, "mag_pow2", -63, 63, "numerator">, Input<1, "pos_pow2", -63, 63, "denominator">];
  let DiffersFromTorch = [{two roundings (the reciprocal table, then the multiply) and the table's error, where torch rounds the quotient once (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py:139-154).}];
  let AssumesDomain = 1;
  let See = ["torch/arith.mulf:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_arith_divf_bf16_result_by_atlas_mlir];
}

def R_atlas_mlir_math_rsqrt_bf16_result : Rule {  // atlas-mlir/math.rsqrt:bf16.result
  let Subject = Site_math_rsqrt_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{rsqrt(x) is computed as rcp(sqrt(x)) with the hardware tables, a declared approximation of torch's rsqrt.}];
  let Lowering = [{VPU sqrt, then VPU rcp.}];
  let Domain = [{the domain of atlas-mlir/math.sqrt:bf16.result, listed under Inputs. A constant outside it is refused at compile time; a value that arrives as data is not checked, and the domain is a promise by the kernel.}];
  let Inputs = [Input<0, "pos_pow2", -63, 63>];
  let DiffersFromTorch = [{two table approximations compound (sqrt, then reciprocal), where torch rounds rsqrt once (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py:155-170).}];
  let AssumesDomain = 1;
  let See = ["atlas-mlir/math.sqrt:bf16.result", "atlas-mlir/arith.divf:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_rsqrt_bf16_result_by_atlas_mlir];
}

def R_atlas_mlir_math_exp_bf16_result : Rule {  // atlas-mlir/math.exp:bf16.result
  let Subject = Site_math_exp_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{exp uses the hardware table, a declared approximation of torch's exp, only on a declared input range. An input outside it is never clamped.}];
  let Lowering = [{one VPU exp; a constant outside the domain is refused at compile time.}];
  let Domain = [{atlas-mlir's general exp lane, the range listed under Inputs. A constant outside it is refused at compile time; a value that arrives as data is not checked, and the domain is a promise by the kernel.}];
  let Inputs = [Input<0, "max_abs", 0, 80>];
  let DiffersFromTorch = [{on the domain, 274 of the 33,860 codes differ from torch's BF16 exp by 1 ulp, none by more (derived/math.exp:bf16.result#torch).}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir also declares two narrower variants, which triton-atlas does not use: a standalone source exp on |x| <= 32 (codes 0x0080..0x4200 and 0x8080..0xC200), and a non-positive lane on [-128, 0] or -inf.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_exp_bf16_result_by_atlas_mlir, S_derived_math_exp_bf16_result_by_torch];
}

def R_atlas_mlir_math_tanh_bf16_result : Rule {  // atlas-mlir/math.tanh:bf16.result
  let Subject = Site_math_tanh_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{tanh is the hardware tanh table (Q16 truncation, 32-entry interpolation, exactly 1 at |x| >= 4, BF16 rounding to nearest even), not torch's tanh rounded once. Only a BF16 tanh is admitted; a source f32 tanh is not admitted automatically.}];
  let Lowering = [{VPU tanh.}];
  let Domain = [{every finite BF16 code. An infinity or NaN constant is refused at compile time (triton-atlas/float.nan); a value that arrives as data is not checked.}];
  let DiffersFromTorch = [{the table's tanh: Q16 truncation, 32-entry interpolation and exactly 1 at |x| >= 4, not torch's tanh rounded once.}];
  let AssumesDomain = 1;
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_tanh_bf16_result_by_atlas_mlir, S_atlas_mlir_math_tanh_bf16_result_by_hw];
}

def R_torch_arith_negf_bf16_result : Rule {  // torch/arith.negf:bf16.result
  let Subject = Site_arith_negf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{-x flips the sign bit only, as torch does, including signed zero and infinities.}];
  let Lowering = [{one VPU mul by -1 (0xBF80). The product is exact, so rounding changes nothing.}];
  let Domain = [{every BF16 code except NaN; NaN is refused per triton-atlas/float.nan.}];
  let AssumesDomain = 1;
  let Note = [{The VPU has no bitwise instruction, so the sign-bit flip atlas-mlir uses is not available. A NaN input would come back as the canonical 0x7FC0, not with its sign flipped. Never 0 - x, which gives +0 for x = +0.}];
  let See = ["torch/arith.mulf:bf16.result", "triton-atlas/float.nan"];
  let Because = [S_torch_arith_negf_bf16_result_by_atlas_mlir, S_torch_arith_negf_bf16_result_by_hw, S_torch_neg_bf16];
}

def R_triton_atlas_math_absf_bf16_support : Rule {  // triton-atlas/math.absf:bf16.support
  let Subject = Site_math_absf_bf16;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{abs(x) clears the sign bit, as torch does, for every code.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{Clearing the sign bit needs a bitwise AND, which the VPU lacks. A max(x, -x) form would differ at signed zero and NaN. atlas-mlir compiles no abs.}];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_refuse_abs];
}

def R_torch_arith_maximumf_bf16_result : Rule {  // torch/arith.maximumf:bf16.result
  let Subject = Site_arith_maximumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{torch.maximum compares numerically and returns NaN when either input is NaN.}];
  let Lowering = [{one VPU max.}];
  let Domain = [{every BF16 code except -0 (0x8000) and NaN. There the raw-bit total order of hw/vmaximum.bf16.compare agrees with the numeric order.}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir uses the device max only inside its own sequences and admits no source maximum.}];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_maximumf_bf16_result_by_atlas_mlir, S_torch_maximum_minimum_nan_propagating];
}

def R_torch_arith_maxnumf_bf16_result : Rule {  // torch/arith.maxnumf:bf16.result
  let Subject = Site_arith_maxnumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{as torch/arith.maximumf:bf16.result on its domain, where no input is NaN and maxnum and maximum agree.}];
  let Lowering = [{one VPU max.}];
  let Domain = [{as torch/arith.maximumf:bf16.result: NaN inputs are outside it and refused (triton-atlas/float.nan).}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.maximum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.maximumf. The two differ only when an input is NaN.}];
  let See = ["torch/arith.maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_maximumf_bf16_result_by_atlas_mlir, S_torch_fmax_fmin_nan_ignoring, S_torch_maximum_minimum_nan_propagating];
}

def R_torch_arith_minimumf_bf16_result : Rule {  // torch/arith.minimumf:bf16.result
  let Subject = Site_arith_minimumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{torch.minimum compares numerically and returns NaN when either input is NaN.}];
  let Lowering = [{one VPU min.}];
  let Domain = [{every BF16 code except -0 (0x8000) and NaN. There the raw-bit total order of hw/vmaximum.bf16.compare agrees with the numeric order.}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir admits no source minimum.}];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_minimumf_bf16_result_by_atlas_mlir, S_torch_maximum_minimum_nan_propagating];
}

def R_torch_arith_minnumf_bf16_result : Rule {  // torch/arith.minnumf:bf16.result
  let Subject = Site_arith_minnumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{as torch/arith.minimumf:bf16.result on its domain, where no input is NaN and minnum and minimum agree.}];
  let Lowering = [{one VPU min.}];
  let Domain = [{as torch/arith.minimumf:bf16.result: NaN inputs are outside it and refused (triton-atlas/float.nan).}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.minimum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.minimumf. The two differ only when an input is NaN.}];
  let See = ["torch/arith.minimumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_arith_minimumf_bf16_result_by_atlas_mlir, S_torch_fmax_fmin_nan_ignoring, S_torch_maximum_minimum_nan_propagating];
}

def R_atlas_mlir_math_sqrt_bf16_result : Rule {  // atlas-mlir/math.sqrt:bf16.result
  let Subject = Site_math_sqrt_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{sqrt is the hardware table, a declared approximation of torch's correctly rounded square root. atlas-mlir uses it only inside rsqrt and RMSNorm; triton-atlas also admits a standalone sqrt on the same domain.}];
  let Lowering = [{VPU sqrt.}];
  let Domain = [{positive normal BF16 in the range listed under Inputs. A constant outside it is refused at compile time; a value that arrives as data is not checked, and the domain is a promise by the kernel.}];
  let Inputs = [Input<0, "pos_pow2", -63, 63>];
  let DiffersFromTorch = [{a table approximation of sqrt, where torch's square root is correctly rounded (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py).}];
  let AssumesDomain = 1;
  let See = ["atlas-mlir/math.rsqrt:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_sqrt_bf16_result_by_atlas_mlir];
}

def R_triton_atlas_math_exp2_bf16_support : Rule {  // triton-atlas/math.exp2:bf16.support
  let Subject = Site_math_exp2_bf16;
  let Aspect = "support";
  let Profiles = [Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{exp2 computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no exp2 on the device. VEXP2 is checked only on integer inputs. The isa rule for exp2 on integer inputs is hw/math.exp2:bf16.result.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_exp2_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route];
}

def R_triton_atlas_math_log_bf16_support : Rule {  // triton-atlas/math.log:bf16.support
  let Subject = Site_math_log_bf16;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{log computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no log on the device. The VPU's tables (hw/vpu.tables.result) have VLOG2, which is untested, and no natural log.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_both_profiles_refusals];
}

def R_triton_atlas_math_log2_bf16_support : Rule {  // triton-atlas/math.log2:bf16.support
  let Subject = Site_math_log2_bf16;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{log2 computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no log2 on the device. VLOG2 is untested.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_both_profiles_refusals];
}

def R_triton_atlas_math_sin_bf16_support : Rule {  // triton-atlas/math.sin:bf16.support
  let Subject = Site_math_sin_bf16;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{sin computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no sin on the device. VSIN is untested.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_both_profiles_refusals];
}

def R_triton_atlas_math_cos_bf16_support : Rule {  // triton-atlas/math.cos:bf16.support
  let Subject = Site_math_cos_bf16;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{cos computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir compiles no cos on the device. VCOS is untested.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_triton_atlas_math_log_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_both_profiles_refusals];
}

def R_triton_atlas_arith_select_dynamic_support : Rule {  // triton-atlas/arith.select:dynamic.support
  let Subject = Site_arith_select_dynamic;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{data-dependent where/select computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{The VPU has no select instruction, and atlas-mlir runs select predicates on the host. Under isa, where with a compile-time mask is triton-atlas/arith.select:static.result.}];
  let See = ["torch/arith.maximumf:bf16.result", "torch/arith.minimumf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_both_profiles_refusals];
}

def R_triton_atlas_arith_cmpf_bf16_support : Rule {  // triton-atlas/arith.cmpf:bf16.support
  let Subject = Site_arith_cmpf_bf16;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{comparisons compute as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{The VPU has no compare instruction, and atlas-mlir runs mask predicates on the host.}];
  let See = ["torch/arith.maximumf:bf16.result", "torch/arith.minimumf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_refuse_no_exact_route, S_triton_atlas_both_profiles_refusals];
}

def R_triton_atlas_tt_clampf_bf16_support : Rule {  // triton-atlas/tt.clampf:bf16.support
  let Subject = Site_tt_clampf_bf16;
  let Aspect = "support";
  let Profiles = [Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{clamp computes as torch does.}];
  let Domain = [{none; refused with a named error.}];
  let Note = [{atlas-mlir refuses the BF16 sign clamp at -0 and NaN. Under isa, clamp as max then min is triton-atlas/tt.clampf:bf16.result.}];
  let See = ["torch/arith.maximumf:bf16.result", "torch/arith.minimumf:bf16.result"];
  let Because = [S_triton_atlas_tt_clampf_bf16_support_by_atlas_mlir, S_triton_atlas_refuse_no_exact_route];
}

def R_atlas_mlir_tt_reduce_addf_bf16_result : Rule {  // atlas-mlir/tt.reduce:addf:bf16.result
  let Subject = Site_tt_reduce_addf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{A row sum over several tiles takes one per-tile row_sum at a time, left to right, and combines them with the truncating VPU add, not torch/arith.addf:bf16.result. Every row sum, a softmax denominator included, starts from a +0 seed, as atlas-mlir's reduce_sum does.}];
  let Lowering = [{a +0 seed tile, then each per-tile row_sum added to the running sum with the truncating VPU add, left to right.}];
  let Domain = [{finite inputs.}];
  let DiffersFromTorch = [{a pairwise FP32 tree rounded to BF16 per tile and a truncating add across tiles, instead of torch's f32 reduction order rounded once.}];
  let DiffersFromAtlasMlir = [{a softmax denominator here starts from the +0 seed, while atlas-mlir's softmax starts it at the first tile's sum (sums[0]); the values are equal (exp outputs are never -0) and this costs one extra VPU add per row (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/row_softmax.py).}];
  let AssumesDomain = 1;
  let Because = [S_hw_vredsum_row_bf16_result, S_hw_vadd_bf16_result, S_atlas_mlir_tt_reduce_addf_bf16_result_by_atlas_mlir, S_triton_atlas_tt_reduce_addf_bf16_result_seed];
}

def R_atlas_mlir_tt_reduce_maximumf_bf16_result : Rule {  // atlas-mlir/tt.reduce:maximumf:bf16.result
  let Subject = Site_tt_reduce_maximumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{A row maximum runs on the device with the hardware's total bit ordering, from a -inf initializer. Inside softmax, per-tile maxima combine with the element-wise device max.}];
  let Lowering = [{VPU row max; element-wise VPU max for combining tiles.}];
  let Domain = [{all BF16 values except -0, ordered per hw/vmaximum.bf16.compare. A -0 constant is refused at compile time; a -0 that arrives as data is not checked.}];
  let AssumesDomain = 1;
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and a NaN is ordered by its bits instead of propagating.}];
  let Because = [S_hw_vmaximum_bf16_compare, S_atlas_mlir_tt_reduce_maximumf_bf16_result_by_atlas_mlir];
}

def R_atlas_mlir_tt_reduce_maxnumf_bf16_result : Rule {  // atlas-mlir/tt.reduce:maxnumf:bf16.result
  let Subject = Site_tt_reduce_maxnumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_atlas_mlir;
  let Status = "implemented";
  let Meaning = [{as atlas-mlir/tt.reduce:maximumf:bf16.result on its domain, where no input is NaN and maxnum and maximum agree.}];
  let Lowering = [{VPU row max; element-wise VPU max for combining tiles.}];
  let Domain = [{as atlas-mlir/tt.reduce:maximumf:bf16.result (no -0), and rows free of NaN; a NaN input is refused (triton-atlas/float.nan).}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0 (torch treats them as equal); NaN rows are refused.}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.max over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["atlas-mlir/tt.reduce:maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_atlas_mlir_tt_reduce_maximumf_bf16_result_by_atlas_mlir];
}

def R_torch_tt_reduce_minimumf_bf16_result : Rule {  // torch/tt.reduce:minimumf:bf16.result
  let Subject = Site_tt_reduce_minimumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{a row min returns torch's amin, which propagates NaN and treats -0 and +0 as equal.}];
  let Lowering = [{VPU row min.}];
  let Domain = [{rows free of NaN and of mixed-sign zeros. There the raw-bit total order agrees with torch's amin. A -0 constant is refused at compile time; a -0 that arrives as data is not checked.}];
  let AssumesDomain = 1;
  let Note = [{atlas-mlir compiles no row min; this domain is triton-atlas's own.}];
  let See = ["atlas-mlir/tt.reduce:maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_tt_reduce_minimumf_bf16_result_by_atlas_mlir, S_torch_amin_bf16];
}

def R_torch_tt_reduce_minnumf_bf16_result : Rule {  // torch/tt.reduce:minnumf:bf16.result
  let Subject = Site_tt_reduce_minnumf_bf16;
  let Profiles = [Profile_reference];
  let Authority = Auth_torch;
  let Status = "implemented";
  let Meaning = [{as torch/tt.reduce:minimumf:bf16.result on its domain, where no input is NaN and minnum and minimum agree.}];
  let Lowering = [{VPU row min.}];
  let Domain = [{as torch/tt.reduce:minimumf:bf16.result (no -0 constant), and rows free of NaN; a NaN input is refused (triton-atlas/float.nan).}];
  let AssumesDomain = 1;
  let Note = [{Triton's default tl.min over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["torch/tt.reduce:minimumf:bf16.result", "atlas-mlir/tt.reduce:maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_torch_tt_reduce_minimumf_bf16_result_by_atlas_mlir, S_torch_amin_bf16, S_torch_no_nan_ignoring_min_reduction, S_torch_fmax_fmin_nan_ignoring];
}

def R_hw_arith_addf_bf16_result : Rule {  // hw/arith.addf:bf16.result
  let Subject = Site_arith_addf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{a + b is one VPU add.}];
  let Lowering = [{one VPU add.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{the FP32 result is truncated to BF16 (upper 16 bits kept), where torch rounds to nearest even. NaN results are the canonical 0x7FC0.}];
  let Because = [S_hw_vadd_bf16_result];
}

def R_hw_arith_subf_bf16_result : Rule {  // hw/arith.subf:bf16.result
  let Subject = Site_arith_subf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{a - b is one VPU sub.}];
  let Lowering = [{one VPU sub.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{the FP32 result is truncated to BF16 (upper 16 bits kept), where torch rounds to nearest even. NaN results are the canonical 0x7FC0.}];
  let Because = [S_hw_vadd_bf16_result];
}

def R_hw_arith_mulf_bf16_result : Rule {  // hw/arith.mulf:bf16.result
  let Subject = Site_arith_mulf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{a * b is one VPU mul, rounded to the nearest BF16, ties to even.}];
  let Lowering = [{one VPU mul.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{NaN results are the canonical 0x7FC0; torch's NaN bits depend on its CPU kernel.}];
  let Because = [S_hw_vmul_bf16_result];
}

def R_triton_atlas_arith_negf_bf16_result : Rule {  // triton-atlas/arith.negf:bf16.result
  let Subject = Site_arith_negf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/arith.negf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{-x is x * -1, one VPU mul by 0xBF80.}];
  let Lowering = [{one VPU mul by -1.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{a NaN input gives the canonical 0x7FC0 instead of the NaN with its sign bit flipped.}];
  let Note = [{The VPU has no bitwise instruction, so a sign-bit flip is not available.}];
  let See = ["hw/arith.mulf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_tt_dot_f8_result_matmul_unit_mxu1 : Rule {  // hw/tt.dot:f8.result@matmul_unit=mxu1
  let Subject = Site_tt_dot_f8;
  let When = [Setting<matmul_unit, "mxu1">];
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{each `tl.dot` K chain runs on MXU1: per K32 instruction, the products and the incoming BF16 partial are summed with 32-bit integer anchor arithmetic and rounded to BF16 once.}];
  let Lowering = [{every K chain on MXU1.}];
  let Domain = [{FP8 operand codes the encoder can emit.}];
  let DiffersFromTorch = [{torch accumulates in f32 and rounds once at the end; MXU1 rounds to BF16 after every K32 instruction, aligns by truncation and wraps outside derived/kchain.bound.}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result, S_derived_kchain_bound_by_atlas_mlir];
}

def R_hw_tt_dot_f8_result_matmul_unit_mxu0 : Rule {  // hw/tt.dot:f8.result@matmul_unit=mxu0
  let Subject = Site_tt_dot_f8;
  let When = [Setting<matmul_unit, "mxu0">];
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{each `tl.dot` K chain runs on MXU0, which rounds to BF16 after every multiply-add.}];
  let Lowering = [{every K chain on MXU0.}];
  let Domain = [{FP8 operand codes the encoder can emit.}];
  let DiffersFromTorch = [{one BF16 rounding per multiply-add instead of f32 accumulation; also differs from MXU1 and the export's chain.}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_hw_vmatmul_mxu0_result];
}

def R_triton_atlas_tt_dot_f8_seed : Rule {  // triton-atlas/tt.dot:f8.seed
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "seed";
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.dot:f8.seed"];
  let Status = "implemented";
  let Meaning = [{a `tl.dot` accumulator chain over ascending K32 tiles starts from +0, or from the author's accumulator rounded to BF16, and each instruction continues from the previous BF16 partial.}];
  let Lowering = [{reset or BF16 accumulator push, then one MXU instruction per K32 tile.}];
  let Domain = [{as hw/tt.dot:f8.result@matmul_unit=mxu1.}];
  let DiffersFromAtlasMlir = [{only when an author's nonzero accumulator is pushed as BF16, which atlas-mlir refuses (atlas-mlir integration/refactor@65c8d22c docs/fp8-numerical-contract.md:78,111; python/atlas_mlir_native/graph_precision.py:274-281,311).}];
  let Note = [{A nonzero accumulator is never pushed today: with fold_bias_into_dot=false pass 2 moves it to an add after the chain, and with true pass 7 refuses it. So every chain that compiles starts from +0.}];
  let DiffersFromTorch = [{only when an author's nonzero accumulator is pushed (fold_bias_into_dot=true, which pass 7 refuses today): it joins the chain before its roundings, where torch adds it after an f32 matmul.}];
  let See = ["hw/tt.dot:f8.result@matmul_unit=mxu1", "export/tt.dot:f8.accumulate"];
  let Because = [S_hw_tt_dot_f8_seed_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_f8_bias_fold_bias_into_dot_true : Rule {  // triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "bias";
  let When = [Setting<fold_bias_into_dot, "true">];
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.dot:f8.bias@fold_bias_into_dot=true"];
  let Meaning = [{the bias of a dot followed by a bias add is pushed as the chain's initial BF16 accumulator.}];
  let Lowering = [{BF16 accumulator push of the bias, then the K chain.}];
  let Domain = [{as hw/tt.dot:f8.result@matmul_unit=mxu1.}];
  let DiffersFromTorch = [{the bias is added inside the chain, before the per-instruction roundings, instead of once after the matmul.}];
  let DiffersFromAtlasMlir = [{folding the bias into the accumulator; atlas-mlir adds the bias after the readout as a separate round-to-nearest-even add and refuses folding (atlas-mlir integration/refactor@65c8d22c docs/fp8-numerical-contract.md:119-129).}];
  let See = ["hw/tt.dot:f8.result@matmul_unit=mxu1", "triton-atlas/tt.dot:f8.seed"];
  let Because = [S_hw_tt_dot_f8_seed_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_f8_bias_fold_bias_into_dot_false : Rule {  // triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=false
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "bias";
  let When = [Setting<fold_bias_into_dot, "false">];
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{a bias added to a dot result stays a separate add after the K chain, lowered per the active profile's add entry.}];
  let Lowering = [{the K chain, then hw/arith.addf:bf16.result under isa or torch/arith.addf:bf16.result under the reference profile.}];
  let Domain = [{as that add entry.}];
  let See = ["hw/arith.addf:bf16.result", "hw/arith.subf:bf16.result", "triton-atlas/tt.dot:f8.bias@fold_bias_into_dot=true"];
  let Because = [S_triton_atlas_tt_dot_f8_bias_fold_bias_into_dot_false_by_export, S_triton_atlas_bias_add_and_fold_option];
}

def R_triton_atlas_tt_dot_f8_fusion : Rule {  // triton-atlas/tt.dot:f8.fusion
  let Subject = Site_tt_dot_f8;
  let Role = "refines";
  let Aspect = "fusion";
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.dot:f8.fusion"];
  let Status = "implemented";
  let Meaning = [{a sum of two dots that Triton's frontend already merged into one accumulator runs as that one K chain.}];
  let Lowering = [{one K chain over both contractions, in the order Triton emits them.}];
  let Domain = [{as hw/tt.dot:f8.result@matmul_unit=mxu1.}];
  let DiffersFromTorch = [{one chain rounded per K32 instruction, instead of two rounded results joined by an add (export/tt.dot:f8.fusion).}];
  let DiffersFromAtlasMlir = [{Triton's merged accumulator runs as one K chain; atlas-mlir's export keeps one graph node per contraction and joins them with a separate add (atlas-mlir integration/refactor@65c8d22c docs/fp8-numerical-contract.md:73-83,126-129).}];
  let See = ["hw/tt.dot:f8.result@matmul_unit=mxu1", "triton-atlas/tt.dot:f8.seed", "export/tt.dot:f8.fusion"];
  let Because = [S_hw_vmatmul_mxu1_result, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_bf16_result_dot_bf16_operands_quantize_fp8 : Rule {  // triton-atlas/tt.dot:bf16.result@dot_bf16_operands=quantize_fp8
  let Subject = Site_tt_dot_bf16;
  let When = [Setting<dot_bf16_operands, "quantize_fp8">];
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Meaning = [{each BF16 `tl.dot` operand is packed to FP8 with the static power-of-two exponent the author declares for that dot, then contracted as a quantized matmul. The exponents come from the `dot_fp8_scales` option: one (loc, s_x, s_w) entry per `tt.dot`, keyed by the dot's source location as the manifest writes it. The manifest records each entry next to its dot.}];
  let Lowering = [{hw/vpack.bf16.fp8.result with the declared exponent per operand, then the active profile's dot entries, then the output rescale.}];
  let Domain = [{as hw/vpack.bf16.fp8.result and the dot entries. A dot with no entry, an entry naming no dot, or two entries for one loc is a compile error naming the loc.}];
  let DiffersFromTorch = [{a precision change the author asked for; torch would multiply the BF16 operands.}];
  let Note = [{For computed BF16 operands only; an author with FP8 codes and scales writes tl.dot_scaled instead.}];
  let See = ["triton-atlas/tt.dot:bf16.support@dot_bf16_operands=refuse"];
  let Because = [S_hw_vpack_bf16_fp8_result, S_hw_vpack_bf16_fp8_result_by_atlas_mlir, S_triton_atlas_tt_dot_bf16_result_dot_bf16_operands_quantize_fp8_by_hw, S_triton_atlas_dot_bf16_operands_option];
}

def R_triton_atlas_f32_result_f32_arithmetic_bf16 : Rule {  // triton-atlas/f32.result@f32_arithmetic=bf16
  let Subject = Group_f32;
  let When = [Setting<f32_arithmetic, "bf16">];
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{f32 element-wise arithmetic runs as the BF16 isa entry for the same op. The kernel's metadata lists every retyped op.}];
  let Lowering = [{retype each f32 element-wise op to BF16, then lower it per its isa entry.}];
  let Domain = [{as each op's isa entry.}];
  let DiffersFromTorch = [{BF16 rounding (truncation for adds) instead of f32 arithmetic.}];
  let Retype = "f32->bf16";
  let Note = [{A `tl.dot` result and its zero-started K32 accumulator chain are always legal in f32, in both profiles: Triton refuses `out_dtype=bfloat16` for a dot.}];
  let See = ["hw/arith.addf:bf16.result", "hw/arith.subf:bf16.result", "hw/arith.mulf:bf16.result"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_refuse_no_exact_route];
}

def R_triton_atlas_f32_support_f32_arithmetic_refuse : Rule {  // triton-atlas/f32.support@f32_arithmetic=refuse
  let Subject = Group_f32;
  let Aspect = "support";
  let When = [Setting<f32_arithmetic, "refuse">];
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{f32 element-wise arithmetic is refused with a named error, except casts at load and store and a `tl.dot` result with its zero-started K32 accumulator chain. Under the reference profile this rule applies to every f32 op except an add, sub, mul or div: the profile defines only a single f32 op rounded once to BF16 (triton-atlas/f32.arith.rounded_once), and any other f32 add, sub, mul or div is triton-atlas/f32.chain.}];
  let Domain = [{none for the refused ops.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "triton-atlas/f32.arith.rounded_once", "triton-atlas/f32.chain"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_refuse_no_exact_route];
}

def R_triton_atlas_f32_arith_rounded_once : Rule {  // triton-atlas/f32.arith.rounded_once
  let Subject = Group_f32_arith;
  let Role = "refines";
  let Aspect = "rounded_once";
  let Profiles = [Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{One f32 add, sub, mul or div whose two operands each come straight from a widening cast of a BF16 value (arith.extf or tt.fp_to_fp) or are a constant BF16 holds exactly, and whose only user is the arith.truncf or tt.fp_to_fp that rounds it to BF16 (to nearest even), equals the BF16 op rounded to nearest even on the same operands, bit for bit. Deliberately narrower than the equality: no other op may sit between the op and the cast, not even an exact one such as a max.}];
  let Lowering = [{pass 2 rewrites the f32 op and its cast to the BF16 op on the BF16 values; that op is lowered by its own rule (torch/arith.mulf:bf16.result, atlas-mlir/arith.divf:bf16.result; add and sub are refused, see their rules), and pass 1 records both rules.}];
  let Domain = [{the domain of the BF16 op's rule, checked on constants the same way.}];
  let See = ["triton-atlas/f32.chain", "torch/arith.addf:bf16.result"];
  let Because = [S_triton_atlas_f32_rounded_once];
}

def R_triton_atlas_f32_chain : Rule {  // triton-atlas/f32.chain
  let Subject = Group_f32;
  let Role = "refines";
  let Aspect = "chain";
  let Profiles = [Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{An f32 add, sub, mul or div that is not the single rounded-once op (triton-atlas/f32.arith.rounded_once): a*b+c kept in f32, an operand that is not a widened BF16 value or an exact constant, a result with more than one user or one that no BF16 cast rounds right away. It is refused with an error naming the op: torch rounds each step in f32, which BF16 arithmetic cannot reproduce.}];
  let Domain = [{none; refused with a named error.}];
  let See = ["triton-atlas/f32.arith.rounded_once"];
  let Because = [S_triton_atlas_f32_rounded_once, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_tt_reduce_addf_bf16_result : Rule {  // triton-atlas/tt.reduce:addf:bf16.result
  let Subject = Site_tt_reduce_addf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:addf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row sum is one VPU row sum per 32-lane tile, then the tile sums combined left to right with the VPU add, starting from a +0 seed tile.}];
  let Lowering = [{a +0 seed tile, then VREDSUM_ROW per tile, each added to the running sum with the VPU add, left to right, as atlas-mlir's reduce_sum starts (reduction.py:201-211 at the pinned commit). One extra VPU add per row.}];
  let DiffersFromAtlasMlir = [{a softmax denominator here starts from the +0 seed, while atlas-mlir's softmax starts it at the first tile's sum (sums[0]); the values are equal (exp outputs are never -0) and this costs one extra VPU add per row (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/row_softmax.py).}];
  let Note = [{The seed changes one result: a row of all -0 sums to +0, where a sum started from the first tile would give -0. The same lowering serves every row sum, including a softmax denominator, where exp outputs are never -0, so the seed changes no value there.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{a pairwise FP32 tree rounded to BF16 per tile and a truncating add across tiles, instead of torch's f32 reduction order rounded once.}];
  let See = ["hw/arith.addf:bf16.result", "hw/arith.subf:bf16.result"];
  let Because = [S_hw_vredsum_row_bf16_result, S_triton_atlas_authorities_strict, S_triton_atlas_tt_reduce_addf_bf16_result_seed];
}

def R_triton_atlas_tt_reduce_maximumf_bf16_result : Rule {  // triton-atlas/tt.reduce:maximumf:bf16.result
  let Subject = Site_tt_reduce_maximumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:maximumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row max is one VPU row max per tile, then the tile results combined left to right with the element-wise VPU max.}];
  let Lowering = [{VREDMAX_ROW per tile, then VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating.}];
  let See = ["hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_reduce_maxnumf_bf16_result : Rule {  // triton-atlas/tt.reduce:maxnumf:bf16.result
  let Subject = Site_tt_reduce_maxnumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:maxnumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row max is one VPU row max per tile, then the tile results combined left to right with the element-wise VPU max. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{VREDMAX_ROW per tile, then VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins.}];
  let Note = [{Triton's default tl.max over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["triton-atlas/tt.reduce:maximumf:bf16.result", "hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_reduce_minimumf_bf16_result : Rule {  // triton-atlas/tt.reduce:minimumf:bf16.result
  let Subject = Site_tt_reduce_minimumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:minimumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row min is one VPU row min per tile, then the tile results combined left to right with the element-wise VPU min.}];
  let Lowering = [{VREDMIN_ROW per tile, then VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating.}];
  let See = ["hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_reduce_minnumf_bf16_result : Rule {  // triton-atlas/tt.reduce:minnumf:bf16.result
  let Subject = Site_tt_reduce_minnumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.reduce:minnumf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{a row min is one VPU row min per tile, then the tile results combined left to right with the element-wise VPU min. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{VREDMIN_ROW per tile, then VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{raw-bit total order: -0 is below +0, and NaN is ordered by its bits (a positive NaN is the largest value, a negative NaN the smallest) instead of propagating. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins.}];
  let Note = [{Triton's default tl.min over a BF16 row (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits the maximumf combiner. The two differ only when an input is NaN.}];
  let See = ["triton-atlas/tt.reduce:minimumf:bf16.result", "hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_hw_tt_reduce_maximumf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_arith_maximumf_bf16_result : Rule {  // hw/arith.maximumf:bf16.result
  let Subject = Site_arith_maximumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{maximum(a, b) is one VPU max on the raw-bit total order; on a tie the right operand is kept.}];
  let Lowering = [{one VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:maximumf:bf16.result, at signed zero and NaN.}];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_hw_arith_maxnumf_bf16_result : Rule {  // hw/arith.maxnumf:bf16.result
  let Subject = Site_arith_maxnumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{maximum(a, b) is one VPU max on the raw-bit total order; on a tie the right operand is kept. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{one VPU max.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:maximumf:bf16.result, at signed zero and NaN. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins.}];
  let Note = [{Triton's default tl.maximum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.maximumf. The two differ only when an input is NaN.}];
  let See = ["hw/arith.maximumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_hw_arith_minimumf_bf16_result : Rule {  // hw/arith.minimumf:bf16.result
  let Subject = Site_arith_minimumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{minimum(a, b) is one VPU min on the raw-bit total order; on a tie the right operand is kept.}];
  let Lowering = [{one VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:minimumf:bf16.result, at signed zero and NaN.}];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_hw_arith_minnumf_bf16_result : Rule {  // hw/arith.minnumf:bf16.result
  let Subject = Site_arith_minnumf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{minimum(a, b) is one VPU min on the raw-bit total order; on a tie the right operand is kept. The same instruction serves the NaN-propagating op.}];
  let Lowering = [{one VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as triton-atlas/tt.reduce:minimumf:bf16.result, at signed zero and NaN. For a NaN operand, maxnum and minnum return the other operand, while the VPU orders a positive NaN above +inf and a negative NaN below -inf, and returns the NaN when it wins.}];
  let Note = [{Triton's default tl.minimum (propagate_nan=NONE) emits this op, while propagate_nan=ALL emits arith.minimumf. The two differ only when an input is NaN.}];
  let See = ["hw/arith.minimumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare];
}

def R_triton_atlas_tt_clampf_bf16_result : Rule {  // triton-atlas/tt.clampf:bf16.result
  let Subject = Site_tt_clampf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.clampf:bf16.result"];
  let Status = "implemented";
  let Meaning = [{clamp(x, lo, hi) is min(max(x, lo), hi), each per hw/arith.maximumf:bf16.result and hw/arith.minimumf:bf16.result.}];
  let Lowering = [{one VPU max, then one VPU min.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as hw/arith.maximumf:bf16.result and hw/arith.minimumf:bf16.result at signed zero and NaN; when lo > hi the result is hi.}];
  let See = ["hw/arith.maximumf:bf16.result", "hw/arith.maxnumf:bf16.result", "hw/arith.minimumf:bf16.result", "hw/arith.minnumf:bf16.result"];
  let Because = [S_hw_vmaximum_bf16_compare, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_arith_select_static_result : Rule {  // triton-atlas/arith.select:static.result
  let Subject = Site_arith_select_static;
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Meaning = [{`tl.where` with a mask known at compile time (from index ranges and shapes) selects lanes during lowering; no arithmetic is added.}];
  let Lowering = [{lane selection fixed at compile time.}];
  let Domain = [{compile-time masks only; a data-dependent mask is refused per triton-atlas/arith.select:dynamic.support.}];
  let See = ["triton-atlas/arith.select:dynamic.support", "triton-atlas/arith.cmpf:bf16.support", "triton-atlas/tt.clampf:bf16.support"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_both_profiles_refusals, S_triton_atlas_refuse_no_exact_route];
}

def R_hw_math_exp_bf16_result_exp_clamp_false : Rule {  // hw/math.exp:bf16.result@exp_clamp=false
  let Subject = Site_math_exp_bf16;
  let When = [Setting<exp_clamp, "false">];
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{exp(x) is one VPU exp table lookup over the full input range.}];
  let Lowering = [{one VPU exp; no clamp is inserted.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{a table approximation of exp. For finite x <= -336 the result is not exp(x): +inf at -336 and 2.6e10 at -1000 (read from the RTL table at the penguin-perfmodel pin); -inf gives +0.}];
  let See = ["triton-atlas/math.exp:bf16.result@exp_clamp=true"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_math_exp_bf16_result_exp_clamp_false_by_hw];
}

def R_triton_atlas_math_exp_bf16_result_exp_clamp_true : Rule {  // triton-atlas/math.exp:bf16.result@exp_clamp=true
  let Subject = Site_math_exp_bf16;
  let When = [Setting<exp_clamp, "true">];
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{exp(x) is computed as exp(max(x, -200)), avoiding the table's defect below -336.}];
  let Lowering = [{one VPU max with -200 (0xC348), then one VPU exp.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{as hw/math.exp:bf16.result@exp_clamp=false on [-200, +inf); below -200 the result is the table's value at -200, which is +0.}];
  let Note = [{The clamp applies to math.exp only; math.exp2 is never clamped (hw/math.exp2:bf16.result).}];
  let See = ["hw/math.exp:bf16.result@exp_clamp=false", "hw/arith.maximumf:bf16.result", "hw/math.exp2:bf16.result"];
  let Because = [S_triton_atlas_math_exp_bf16_result_exp_clamp_true_by_hw, S_triton_atlas_exp_clamp_option, S_triton_atlas_exp_clamp_default_on, S_triton_atlas_exp_clamp_wired_in_spec_pr];
}

def R_hw_math_exp2_bf16_result : Rule {  // hw/math.exp2:bf16.result
  let Subject = Site_math_exp2_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{exp2(x) is one VPU exp2 table lookup.}];
  let Lowering = [{one VPU exp2.}];
  let Domain = [{integer-valued inputs in the range listed under Inputs, where the table gives exactly 2^x. A constant outside it is refused at compile time; a value that arrives as data is not checked.}];
  let Inputs = [Input<0, "integer", -133, 88>];
  let DiffersFromTorch = [{integer inputs from 89 to 127 give +inf, although 2^x is finite in BF16 (read from the RTL table at the penguin-perfmodel pin). Non-integer inputs are outside the domain.}];
  let AssumesDomain = 1;
  let See = ["triton-atlas/math.exp2:bf16.support", "triton-atlas/math.log:bf16.support", "triton-atlas/math.log2:bf16.support", "triton-atlas/math.sin:bf16.support", "triton-atlas/math.cos:bf16.support"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_math_exp2_bf16_result_by_hw, S_triton_atlas_math_exp2_bf16_support_by_atlas_mlir];
}

def R_triton_atlas_arith_divf_bf16_result : Rule {  // triton-atlas/arith.divf:bf16.result
  let Subject = Site_arith_divf_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Replaces = ["hw/arith.divf:bf16.result"];
  let Meaning = [{a / b is a * rcp(b), the VPU reciprocal table followed by one VPU mul.}];
  let Lowering = [{one VPU rcp, then one VPU mul.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{two roundings and the table's error, where torch rounds the quotient once.}];
  let DiffersFromAtlasMlir = [{isa accepts every BF16 code, a wider domain than atlas-mlir's bounded reciprocal (a positive normal denominator in 2^-63..2^63) (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/pointwise_math.py:23-31,139-154).}];
  let See = ["hw/arith.mulf:bf16.result"];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_arith_divf_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_math_sqrt_bf16_result : Rule {  // hw/math.sqrt:bf16.result
  let Subject = Site_math_sqrt_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{sqrt(x) is one VPU sqrt table lookup over the full input range.}];
  let Lowering = [{one VPU sqrt.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{a table approximation; the sign is ignored, so sqrt(-4) = 2 where torch gives NaN.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_hw_math_sqrt_bf16_result_by_hw];
}

def R_triton_atlas_math_rsqrt_bf16_result : Rule {  // triton-atlas/math.rsqrt:bf16.result
  let Subject = Site_math_rsqrt_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Replaces = ["hw/math.rsqrt:bf16.result"];
  let Meaning = [{rsqrt(x) is rcp(sqrt(x)), the VPU sqrt table followed by the reciprocal table.}];
  let Lowering = [{one VPU sqrt, then one VPU rcp.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{two table approximations compound; negative inputs give rcp(sqrt(|x|)) where torch gives NaN.}];
  let Note = [{The VPU has no reciprocal square root instruction.}];
  let See = ["hw/math.sqrt:bf16.result", "triton-atlas/arith.divf:bf16.result"];
  let Because = [S_hw_math_rsqrt_bf16_result_by_hw, S_triton_atlas_authorities_strict];
}

def R_hw_math_tanh_bf16_result : Rule {  // hw/math.tanh:bf16.result
  let Subject = Site_math_tanh_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{tanh(x) is one VPU tanh table lookup.}];
  let Lowering = [{one VPU tanh.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{Q16 truncation, 32-entry interpolation and exactly 1 at |x| >= 4, not torch's tanh rounded once.}];
  let See = ["atlas-mlir/math.tanh:bf16.result"];
  let Because = [S_hw_math_tanh_bf16_result_by_hw, S_hw_math_tanh_bf16_result_by_atlas_mlir];
}

def R_hw_float_nan : Rule {  // hw/float.nan
  let Subject = Group_float;
  let Role = "modifies";
  let Aspect = "nan";
  let Profiles = [Profile_isa];
  let Authority = Auth_hw;
  let Status = "implemented";
  let Meaning = [{NaN and infinity follow each instruction's hardware behaviour, as its isa entry states: arithmetic NaN results are the canonical 0x7FC0, the unary tables return their stored outputs, and PACK flushes NaN to +0 and saturates infinities to +-448.}];
  let Lowering = [{none of its own; each op's entry applies.}];
  let Domain = [{every BF16 code.}];
  let DiffersFromTorch = [{NaN payloads and signs are not kept; PACK never produces NaN or infinity.}];
  let See = ["hw/arith.addf:bf16.result", "hw/arith.subf:bf16.result", "hw/arith.mulf:bf16.result"];
  let Because = [S_hw_vpack_bf16_fp8_result, S_hw_vpack_bf16_fp8_result_by_atlas_mlir, S_hw_float_nan_by_hw];
}

def R_triton_atlas_tt_extern_elementwise_nv_expf_f32_result : Rule {  // triton-atlas/tt.extern_elementwise:__nv_expf:f32.result
  let Subject = Site_tt_extern_elementwise_nv_expf_f32;
  let Role = "refines";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Meaning = [{Triton's `libdevice.exp` (the extern symbol `__nv_expf`, an f32 function) stands for math.exp. The f32 policy applies first: with f32_arithmetic=bf16 under isa it runs as the BF16 exp of the active exp_clamp value; with f32_arithmetic=refuse, and always under the reference profile, it is refused.}];
  let Lowering = [{the f32 policy's retype, then the exp rule of the active options.}];
  let Domain = [{as the exp rule it runs as.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "triton-atlas/f32.support@f32_arithmetic=refuse", "hw/math.exp:bf16.result@exp_clamp=false", "triton-atlas/math.exp:bf16.result@exp_clamp=true", "atlas-mlir/math.exp:bf16.result"];
  let Because = [S_triton_atlas_tt_extern_elementwise___nv_expf_f32_result_by_triton, S_triton_atlas_libdevice_extern_map, S_triton_atlas_extern_refines_math_op, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_tt_extern_elementwise_nv_rsqrtf_f32_result : Rule {  // triton-atlas/tt.extern_elementwise:__nv_rsqrtf:f32.result
  let Subject = Site_tt_extern_elementwise_nv_rsqrtf_f32;
  let Role = "refines";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Meaning = [{Triton's `libdevice.rsqrt` (the extern symbol `__nv_rsqrtf`, an f32 function) stands for math.rsqrt: triton-atlas/math.rsqrt:bf16.result under isa, atlas-mlir/math.rsqrt:bf16.result under the reference profile. The f32 policy applies first: with f32_arithmetic=bf16 under isa it runs as the BF16 rsqrt; with f32_arithmetic=refuse, and always under the reference profile, it is refused.}];
  let Lowering = [{the f32 policy's retype, then the rsqrt rule of the active profile.}];
  let Domain = [{as the rsqrt rule it runs as.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16", "triton-atlas/f32.support@f32_arithmetic=refuse", "triton-atlas/math.rsqrt:bf16.result", "atlas-mlir/math.rsqrt:bf16.result"];
  let Because = [S_triton_atlas_tt_extern_elementwise___nv_rsqrtf_f32_result_by_triton, S_triton_atlas_libdevice_extern_map, S_triton_atlas_extern_rsqrt_torch_maps_atlas_mlir, S_triton_atlas_extern_refines_math_op, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_tt_extern_elementwise_other_support : Rule {  // triton-atlas/tt.extern_elementwise:other.support
  let Subject = Site_tt_extern_elementwise_other;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{every other extern call is refused with an error naming its symbol.}];
  let Domain = [{none.}];
  let Note = [{Every libdevice function takes and returns f32 or f64; a BF16 argument fails in Triton's frontend before pass 1.}];
  let Because = [S_triton_atlas_tt_extern_elementwise_other_support_by_triton, S_triton_atlas_libdevice_extern_map];
}

def R_triton_atlas_float_nan : Rule {  // triton-atlas/float.nan
  let Subject = Group_float;
  let Role = "modifies";
  let Aspect = "nan";
  let Profiles = [Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{NaN and infinity follow the source op, never the quantizer's behaviour. A NaN or infinite input outside an entry's stated domain is refused.}];
  let Lowering = [{each entry's domain states which special values it admits.}];
  let Domain = [{as each entry states.}];
  let Because = [S_hw_vadd_bf16_result, S_triton_atlas_float_nan_by_atlas_mlir, S_hw_float_nan_by_hw, S_triton_atlas_nan_inf_policy];
}

def R_export_tt_dot_f8_result : Rule {  // export/tt.dot:f8.result
  let Subject = Site_tt_dot_f8;
  let Profiles = [Profile_reference];
  let Authority = Auth_export;
  let Status = "implemented";
  let Meaning = [{an FP8 x FP8 tt.dot with an f32 result is the export's contraction: its unit, K order and encoding (the refines entries on tt.dot:f8); the f32 result is the BF16 chain readout widened exactly.}];
  let Lowering = [{the export's K chain: every K32 step on MXU1, BF16 readout once per instruction, widened to f32.}];
  let Domain = [{codes the encoder emits, with every partial and the result inside derived/kchain.bound.}];
  let AssumesDomain = 1;
  let See = ["export/tt.dot:f8.unit", "export/tt.dot:f8.accumulate", "export/tt.dot:f8.encoding"];
  let Because = [S_derived_kchain_bound_by_atlas_mlir, S_export_tt_dot_f8_result_by_export, S_hw_vmatmul_mxu1_result];
}

def R_triton_atlas_tt_load_masked_result : Rule {  // triton-atlas/tt.load:masked.result
  let Subject = Site_tt_load_masked;
  let Profiles = [Profile_isa, Profile_reference];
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
  let Profiles = [Profile_isa, Profile_reference];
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
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{iterations run in program order; loop-carried float values are never reassociated across iterations}];
  let Lowering = [{the loop body unrolled or iterated in program order.}];
  let Domain = [{loops with compile-time trip counts; runtime control flow is refused by pass 1.}];
  let Because = [S_triton_atlas_scf_for_result_by_triton, S_triton_atlas_no_unreported_numerics];
}

def R_triton_atlas_arith_constant_f32_result_f32_arithmetic_bf16 : Rule {  // triton-atlas/arith.constant:f32.result@f32_arithmetic=bf16
  let Subject = Site_arith_constant_f32;
  let When = [Setting<f32_arithmetic, "bf16">];
  let Profiles = [Profile_isa];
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
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{an f32 constant is accepted when it is exactly a BF16 value, else refused}];
  let Lowering = [{the constant used as its BF16 value.}];
  let Domain = [{f32 constants that are exactly BF16 values.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_arith_extf_bf16_f32_result : Rule {  // triton-atlas/arith.extf:bf16->f32.result
  let Subject = Site_arith_extf_bf16_f32;
  let Profiles = [Profile_isa];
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
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{widening is exact}];
  let Lowering = [{no instruction: the BF16 value is kept.}];
  let Domain = [{every BF16 code.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy];
}

def R_triton_atlas_arith_truncf_f32_bf16_result : Rule {  // triton-atlas/arith.truncf:f32->bf16.result
  let Subject = Site_arith_truncf_f32_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{the operand is already a BF16 value under the f32 policy, so narrowing is exact (and equals round-to-nearest- even)}];
  let Lowering = [{no instruction: the value is already BF16.}];
  let Domain = [{values the f32 policy keeps BF16-representable, and a tt.dot_scaled result.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_dot_scaled_both_profiles];
}

def R_triton_atlas_tt_fp_to_fp_f32_bf16_result : Rule {  // triton-atlas/tt.fp_to_fp:f32->bf16.result
  let Subject = Site_tt_fp_to_fp_f32_bf16;
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "implemented";
  let Meaning = [{as arith.truncf:f32->bf16}];
  let Lowering = [{no instruction: the value is already BF16.}];
  let Domain = [{values the f32 policy keeps BF16-representable, and a tt.dot_scaled result.}];
  let See = ["triton-atlas/f32.result@f32_arithmetic=bf16"];
  let Because = [S_triton_atlas_math_absf_bf16_support_by_hw, S_triton_atlas_f32_result_f32_arithmetic_bf16_by_triton, S_triton_atlas_f32_arithmetic_policy, S_triton_atlas_dot_scaled_both_profiles];
}

def R_triton_atlas_tt_dot_f32_support : Rule {  // triton-atlas/tt.dot:f32.support
  let Subject = Site_tt_dot_f32;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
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
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Replaces = ["hw/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1"];
  let Meaning = [{tl.dot_scaled on e4m3 codes is the MXU1 chain on the codes, BF16 readout once per K32 instruction, then one rescale by 2^(s_x + s_w) in float32. The result is f32 and BF16-representable, so a following arith.truncf to bf16 is exact.}];
  let Lowering = [{scale codes into PACK, the K chain on MXU1, the BF16 readout, then one VPU multiply by 2^(s_x + s_w), broadcast per row and column.}];
  let Domain = [{both formats e4m3 with codes the encoder emits; every scale code in 1..254 and constant along K for each row of the lhs and each column of the rhs (for K = 32 the scale shapes [M,1] and [N,1]); fast_math false; no acc; every partial and the result inside derived/kchain.bound. Anything else is refused.}];
  let DiffersFromTorch = [{Triton's generic tl.dot_scaled upcasts each operand to BF16, scales it, and accumulates in f32; this result rounds to BF16 once per K32 instruction instead. A power-of-two scale commutes with that rounding, so the two differ only in the accumulation.}];
  let DiffersFromAtlasMlir = [{the rescale is per row and column, from Triton's [M,1] and [N,1] scales; atlas-mlir's graph path uses one constant exponent per node (atlas-mlir integration/refactor@65c8d22c python/atlas_mlir_native/graph_precision.py:265-271,331-339; exponent_restoration.py:1-8,160-170).}];
  let AssumesDomain = 1;
  let Because = [S_hw_vmatmul_mxu1_result, S_hw_vmatmul_mxu1_result_by_atlas_mlir, S_derived_kchain_bound_by_atlas_mlir, S_export_e8m0_encoding, S_export_e8m0_encoding_by_atlas_mlir, S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_triton, S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_hw, S_triton_atlas_authorities_strict];
}

def R_triton_atlas_tt_dot_scaled_e4m3_e4m3_support_matmul_unit_mxu0 : Rule {  // triton-atlas/tt.dot_scaled:e4m3:e4m3.support@matmul_unit=mxu0
  let Subject = Site_tt_dot_scaled_e4m3_e4m3;
  let Aspect = "support";
  let When = [Setting<matmul_unit, "mxu0">];
  let Profiles = [Profile_isa];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{tl.dot_scaled with matmul_unit=mxu0 is refused: its meaning is the MXU1 chain.}];
  let Domain = [{none; refused with a named error.}];
  let See = ["triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1"];
  let Because = [S_hw_vmatmul_mxu0_result, S_hw_vmatmul_mxu1_result, S_triton_atlas_dot_scaled_both_profiles];
}

def R_export_tt_dot_scaled_e4m3_e4m3_result : Rule {  // export/tt.dot_scaled:e4m3:e4m3.result
  let Subject = Site_tt_dot_scaled_e4m3_e4m3;
  let Profiles = [Profile_reference];
  let Authority = Auth_export;
  let Meaning = [{tl.dot_scaled on e4m3 codes is the export's qlinear contraction: the MXU1 chain on the codes, BF16 readout once per K32 instruction, then the output rescale y * 2^(s_x + s_w) in float32. The result is f32 and BF16-representable, so a following arith.truncf to bf16 is exact. A bias add after it follows the add rules.}];
  let Lowering = [{as triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1.}];
  let Domain = [{both formats e4m3 with codes the encoder emits; every scale code in 1..254 and constant along K for each row of the lhs and each column of the rhs (for K = 32 the scale shapes [M,1] and [N,1]); fast_math false; no acc; every partial and the result inside derived/kchain.bound. Anything else is refused.}];
  let AssumesDomain = 1;
  let Note = [{The activation scale comes as a constant splat and the weight scales as a loaded [N,1] uint8 tensor (tt.load:u8). Scales that vary along K have no export meaning (qlinear takes no per-block exponents).}];
  let See = ["export/tt.dot:f8.result", "triton-atlas/tt.load:u8.result"];
  let Because = [S_export_e8m0_encoding, S_export_e8m0_encoding_by_atlas_mlir, S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_triton, S_export_tt_dot_scaled_e4m3_e4m3_result_by_export];
}

def R_triton_atlas_tt_dot_scaled_other_support : Rule {  // triton-atlas/tt.dot_scaled:other.support
  let Subject = Site_tt_dot_scaled_other;
  let Aspect = "support";
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Status = "refused";
  let Meaning = [{tl.dot_scaled with any format other than e4m3 for both operands is refused.}];
  let Domain = [{none; refused with a named error.}];
  let See = ["triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1", "export/tt.dot_scaled:e4m3:e4m3.result"];
  let Because = [S_hw_tt_dot_scaled_e4m3_e4m3_result_matmul_unit_mxu1_by_triton, S_triton_atlas_dot_scaled_both_profiles];
}

def R_triton_atlas_tt_load_u8_result : Rule {  // triton-atlas/tt.load:u8.result
  let Subject = Site_tt_load_u8;
  let Profiles = [Profile_isa, Profile_reference];
  let Authority = Auth_triton_atlas;
  let Meaning = [{a uint8 load is admitted only as a tl.dot_scaled scale operand, and moves the E8M0 codes unchanged.}];
  let Lowering = [{the codes loaded as integers and passed to PACK.}];
  let Domain = [{loads whose only users are tl.dot_scaled scale operands; any other uint8 load is refused.}];
  let See = ["triton-atlas/tt.dot_scaled:e4m3:e4m3.result@matmul_unit=mxu1", "export/tt.dot_scaled:e4m3:e4m3.result"];
  let Because = [S_export_e8m0_encoding, S_export_e8m0_encoding_by_atlas_mlir, S_triton_atlas_tt_load_u8_result_by_triton, S_triton_atlas_dot_scaled_both_profiles];
}

#endif // TRITON_ATLAS_TTATLAS_NUMERICS
