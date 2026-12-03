// The triton-atlas numerics spec: what each TTIR op that triton-atlas lowers means numerically, as TableGen records.
//
// The "why" of each rule is in TTAtlasNumericsSources.td, included below. tools/numerics-tblgen reads both files and
// writes, into the build tree:
//   TTAtlasNumerics.inc    the rule table, selectRule(), profile defaults and forbids, the sites (C++)
//   numerics_options.inc   the option tables as X-macros, for the ttatlas dialect's verifier
//   numerics.json          every record and source as JSON, for the Python package
//   numerics.md            the rules table: each rule next to its sources, for review
// The build fails when a site lacks a rule, a rule is ambiguous, or a rule is not backed by its sources (the backend's
// header lists every check). Never edit the generated files.
//
// Profiles: each kernel is compiled under one profile, the compile option numerics_profile.
//   isa    (default) an op means what its Atlas instruction sequence computes. Each op maps to one sequence stated
//          here; the compiler adds nothing else; an op with no stated sequence is refused. Hardware facts come from
//          the taped-out RTL first, then penguin-perfmodel built with the rtl-numerics feature.
//   torch  an op means what the PyTorch reference computes: torch eager at the version in the sources file, or the
//          atlas-torchao export for quantized contractions. Where the hardware can't give torch's bits, a declared
//          approximation taken from atlas-mlir's device code applies on its domain and the op is refused outside it.
// Both profiles are exact or refuse: never a silent approximation, never a host fallback.
//
// Rule ids: <authority>/<subject>.<aspect>[@<option>=<value>,...], for example hw/math.exp:bf16.result@exp_clamp=false.
// The backend builds the id from the record, so it is never written by hand.
//   authority  who defines the meaning (an Authority record says which profiles it may bind). Every refusal is
//              triton-atlas's: the compiler refuses, whatever meaning it can't meet.
//   subject    one TTIR op site (arith.addf:bf16, tt.dot:f8) or a group of sites (f32, float).
//   aspect     what the rule states: result (the value, rounding included), support (refused as a whole), unit,
//              accumulate (summation order), encoding, seed, bias, fusion, nan; and, for an f32 pattern under torch,
//              rounded_once (one op rounded once to BF16) and chain (more than one rounding before BF16).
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
def numerics_profile : Option<"numerics_profile", ["isa", "torch"], "isa",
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
def Profile_torch : Profile<"torch",
    [Setting<f32_arithmetic, "refuse">],
    [Setting<matmul_unit, "mxu0">, Setting<exp_clamp, "true">, Setting<fold_bias_into_dot, "true">, Setting<f32_arithmetic, "bf16">]>;
def Auth_export : Authority<"export", [Profile_torch]>;
def Auth_torch : Authority<"torch", [Profile_torch]>;
def Auth_hw : Authority<"hw", [Profile_isa]>;
def Auth_atlas_mlir : Authority<"atlas-mlir", [Profile_torch]>;
def Auth_triton_atlas : Authority<"triton-atlas", [Profile_isa, Profile_torch]>;
def Auth_derived : Authority<"derived", []>;
// TTIR op definitions (Triton itself): a source authority only, it binds no profile.
def Auth_triton : Authority<"triton", []>;

include "TTAtlas/TTAtlasNumericsSources.td"

// ---- The Rule class ----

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
  string DiffersFromTorch = "";
  string Note = "";
  list<string> See = [];           // ids of related rules
  list<Source> Because;            // the sources (TTAtlasNumericsSources.td) that decide this rule
  assert !not(!empty(Profiles)), "a rule needs at least one profile";
  assert !not(!empty(Meaning)), "a rule needs a Meaning";
  // Sources checks 1 and 4: a rule cites a source, and one of them has the rule's authority.
  assert !not(!empty(Because)), "a rule names no source in Because";
  assert !foldl(0, Because, found, s, !or(found, !eq(s.Authority.Name, Authority.Name))),
      "the rule's authority is " # Authority.Name # ", but none of its sources is: cite a " # Authority.Name # " source";
}

def Site_math_exp_bf16 : Site<"math.exp:bf16", "math.exp", 1>;

// ---- Rules ----

def R_atlas_mlir_math_exp_bf16_result : Rule {  // atlas-mlir/math.exp:bf16.result
  let Subject = Site_math_exp_bf16;
  let Profiles = [Profile_torch];
  let Authority = Auth_atlas_mlir;
  let Meaning = [{exp uses the hardware table, a declared approximation of torch's exp, only on a declared input range. Inputs outside it are refused, not clamped.}];
  let Lowering = [{VPU exp, with inputs outside the domain refused.}];
  let Domain = [{normal inputs in [-80, 80] and signed zero (atlas-mlir's general exp lane).}];
  let DiffersFromTorch = [{on the domain, 274 of the 33,860 codes differ from torch's BF16 exp by 1 ulp, none by more (derived/math.exp:bf16.result#torch).}];
  let Note = [{atlas-mlir also declares two narrower variants, which triton-atlas does not use: a standalone source exp on |x| <= 32 (codes 0x0080..0x4200 and 0x8080..0xC200), and a non-positive lane on [-128, 0] or -inf.}];
  let Because = [S_hw_vpu_tables_result, S_hw_vpu_tables_result_by_atlas_mlir, S_atlas_mlir_math_exp_bf16_result_by_atlas_mlir, S_derived_math_exp_bf16_result_by_torch];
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
  let Because = [S_triton_atlas_math_exp_bf16_result_exp_clamp_true_by_hw, S_triton_atlas_exp_clamp_option, S_triton_atlas_exp_clamp_default_on, S_triton_atlas_exp_clamp_wired_in_spec_pr];
}

#endif // TRITON_ATLAS_TTATLAS_NUMERICS
