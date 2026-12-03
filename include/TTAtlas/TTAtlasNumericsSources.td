// The sources of the numerics spec (TTAtlasNumerics.td): the evidence and choices that decide each rule.
//
// A rule names its sources in Because, a list of the Source records below, so citing a source that does not exist is
// a TableGen error. TTAtlasNumerics.td includes this file after its Authority records; nothing else includes it.
// The build stops when (TableGen asserts in the classes, or tools/numerics-tblgen):
//   1. a rule cites no source;
//   2. a rule cites a source that is not here;
//   3. a source here is cited by no rule;
//   4. none of a rule's sources has the rule's authority (a torch rule cites a torch source, and so on);
//   5. a repo is not pinned to a full 40-character commit; a triton-atlas source (our own choice) instead names the
//      decision that made it and the reason;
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
// Decision (the title of the decision that made the choice) and Reason (why, in one sentence); every other source has
// refs.
class Source<string id, Authority authority, string statement, list<Ref> refs = []> {
  string Id = id;
  Authority Authority = authority;
  string Statement = statement;
  list<Ref> Refs = refs;
  string Decision = "";
  string Reason = "";
  assert !if(!eq(authority.Name, "triton-atlas"), !and(!ne(Decision, ""), !ne(Reason, "")), !not(!empty(refs))),
      "source " # id # ": a triton-atlas source names its Decision and Reason; any other source has refs";
}

// ---- Repos ----
def Repo_atlas_mlir : Repo<"https://github.com/ucb-bar/atlas-mlir", "65c8d22c25accea50b544cc5eda6f07b86608149", "branch refactor/incremental-migration">;
def Repo_penguin_perfmodel : Repo<"https://github.com/ucb-ee194-tapeout/penguin-perfmodel", "bb2d5cdfb085a46ea533e5635ebd7a55ce44b532", "branch main", "model", ["rtl-numerics"]>;

// ---- Sources ----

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

def S_hw_math_exp_bf16_result_exp_clamp_false_by_hw : Source<"hw/math.exp:bf16.result@exp_clamp=false#hw", Auth_hw,
    [{RTL exp table: 0xC3A8 (-336) -> 0x7F80 (+inf), 0xC47A (-1000) -> 0x50C5, 0xFF80 (-inf) -> 0x0000 (read from the .bin).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/exp.bin", "",
         [{RTL exp table: 0xC3A8 (-336) -> 0x7F80 (+inf), 0xC47A (-1000) -> 0x50C5, 0xFF80 (-inf) -> 0x0000 (read from the .bin)}]>]>;

def S_triton_atlas_math_exp_bf16_result_exp_clamp_true_by_hw : Source<"triton-atlas/math.exp:bf16.result@exp_clamp=true#hw", Auth_hw,
    [{RTL exp table maps 0xC348 (-200) to 0x0000 (+0) (read from the .bin).}],
    [Ref<Repo_penguin_perfmodel, "rtl-math/src/tables/exp.bin", "",
         [{RTL exp table maps 0xC348 (-200) to 0x0000 (+0) (read from the .bin)}]>]>;

def S_triton_atlas_exp_clamp_option : Source<"triton-atlas/exp-clamp-option", Auth_triton_atlas,
    [{The -200 exp clamp is a named compile option (exp_clamp), for isa only, reported in the kernel metadata.}]> {
  let Decision = [{Numerics profiles: `torch` follows the PyTorch reference, `isa` follows the Atlas instructions}];
  let Reason = "The clamp changes results below -200, so it is a named option the manifest reports, and torch, which must match PyTorch, cannot use it.";
}

def S_triton_atlas_exp_clamp_default_on : Source<"triton-atlas/exp-clamp-default-on", Auth_triton_atlas,
    [{exp_clamp defaults to true under isa: atlas-mlir never clamps (it admits only [-80, 80]), and the clamp costs one VPU max and never makes a result worse. torch keeps exp_clamp=false and forbids true.}]> {
  let Decision = [{Numerics: adopt atlas-mlir's declared table approximations}];
  let Reason = "The clamp costs one VPU max and only removes the table's wrong results below -336, so isa turns it on unless the author opts out.";
}

def S_triton_atlas_exp_clamp_wired_in_spec_pr : Source<"triton-atlas/exp-clamp-wired-in-spec-pr", Auth_triton_atlas,
    [{pass 7's exponential() clamps only when exp_clamp is true, and exp2 is never clamped; this lands in the numerics spec PR.}]> {
  let Decision = "The numerics spec PR's plan: exp_clamp wired in this PR";
  let Reason = "The option must change the lowering it names, or the manifest would report a clamp that never ran.";
}

#endif // TRITON_ATLAS_TTATLAS_NUMERICS_SOURCES
