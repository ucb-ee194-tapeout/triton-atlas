// numerics-tblgen: the TableGen backend for
// include/triton-atlas/Target/Numerics/Numerics.td and the sources it includes
// (NumericsSources.td).
//
// Reads the spec's records (Option, Profile, Authority, Site, Group, NeutralOp,
// Rule, Repo, Source) and writes:
//   -o FILE               C++: options, sites, the rule table, selectRule()
//   (included by Numerics.h)
//   --options-inc=FILE    the option tables as X-macros (the ttatlas dialect's
//   verifier)
//   --json=FILE           every record and source as JSON (the Python package)
//   --table=FILE          the rules page in Markdown (committed as
//   docs/numerics.md): options, rules by op, sources linked at their commits
// Every output is rewritten only when its content changed, so a prose edit
// rebuilds nothing that includes them.
//
// The options a site's meaning depends on are the options named in the When of
// its rules (per slot: "value" for defines rules, else the aspect). The build
// fails (exit 1, each error at its record's file:line) when:
//   - a site lacks a defines rule under some profile and allowed values of
//   those options, or has two (a missing or
//     duplicate rule); a refines or modifies slot has two rules for one case,
//     or, once one of its rules names an option, misses one for some value
//     under a profile it covers;
//   - a rule binds a profile its authority may not, names numerics_profile in
//   When, sets or selects a setting its
//     profile forbids, or two rules get the same id;
//   - a profile or forbid disagrees with the options (numerics_profile's values
//   are exactly the profiles);
// and when the sources don't decide the spec (checks 1, 2 and 4 are asserts and
// types in the .td files):
//   3. a source is cited by no rule;
//   5. a repo is not pinned to a full commit (a triton-atlas source names its
//   decision instead, a .td assert);
//   6. a hardware source cites something other than the RTL or a model built
//   with rtl-numerics (never npu_model).
// What it cannot check: that a rule's prose says what its sources say. That is
// the reviewer's job. Shape follows llvm-tblgen's backends
// (llvm/TableGen/Main.h, Record.h, Error.h); nothing is copied from them.
#include <functional>
#include <map>
#include <set>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Main.h"
#include "llvm/TableGen/Record.h"

using namespace llvm;

static cl::opt<std::string>
    JsonOut("json", cl::desc("write the records and sources as JSON"),
            cl::value_desc("file"));
static cl::opt<std::string> OptionsIncOut("options-inc",
                                          cl::desc("write the option X-macros"),
                                          cl::value_desc("file"));
static cl::opt<std::string>
    TableOut("table", cl::desc("write the rules table (Markdown)"),
             cl::value_desc("file"));

namespace {

using Recs = std::vector<const Record *>;
using Setting = std::pair<const Record *, std::string>; // option record, value
using Combo = std::vector<Setting>;

bool Failed = false;
void err(const Record *r, const Twine &msg) {
  PrintError(r, msg);
  Failed = true;
}

Recs all(const RecordKeeper &rk, StringRef cls) {
  ArrayRef<const Record *> r = rk.getAllDerivedDefinitions(cls);
  return Recs(r.begin(), r.end());
}
StringRef name(const Record *r) { return r->getValueAsString("Name"); }
std::vector<Setting> settings(const Record *r, StringRef field) {
  std::vector<Setting> out;
  for (const Record *s : r->getValueAsListOfDefs(field))
    out.push_back(
        {s->getValueAsDef("Option"), s->getValueAsString("Value").str()});
  return out;
}
std::string show(const Setting &s) {
  return (name(s.first) + "=" + s.second).str();
}
std::string valueName(StringRef v) { return ("v_" + v).str(); }
std::string enumName(const Record *opt) { return (name(opt) + "_v").str(); }

// ---- Sources ----

bool isCommit(StringRef s) { return s.size() == 40 && all_of(s, isHexDigit); }

// Checks 5 and 6 (checks 1, 2 and 4 are TableGen asserts and types in the .td
// files; check 3 is in checkCited).
void checkSources(const Recs &repos, const Recs &sources) {
  for (const Record *repo : repos) {
    StringRef url = repo->getValueAsString("Url");
    if (!isCommit(repo->getValueAsString("Commit")))
      err(repo,
          "repo " + url + " must be pinned to a full 40-character commit");
    if (repo->getValueAsString("Hardware") == "model" &&
        !is_contained(repo->getValueAsListOfStrings("Features"),
                      "rtl-numerics"))
      err(repo,
          "repo " + url +
              " is a hardware model, so it must name the rtl-numerics feature");
  }
  std::map<StringRef, const Record *> ids;
  for (const Record *s : sources)
    if (auto [it, fresh] = ids.insert({s->getValueAsString("Id"), s}); !fresh)
      err(s, "duplicate source id " + it->first + " (also " +
                 it->second->getName() + ")");
  for (const Record *s : sources)
    if (name(s->getValueAsDef("Authority")) == "hw")
      for (const Record *ref : s->getValueAsListOfDefs("Refs")) {
        const Record *repo = ref->getValueAsDef("Repo");
        StringRef url = repo->getValueAsString("Url");
        if (repo->getValueAsString("Hardware").empty() ||
            url.contains("npu_model"))
          err(s, "hardware source " + s->getValueAsString("Id") + " cites " +
                     url +
                     ": hardware facts come from the taped-out RTL or "
                     "penguin-perfmodel (rtl-numerics), never npu_model");
      }
}

// ---- Spec ----

struct Spec {
  Recs options, scalesOptions, requireRecs, profiles, authorities, sites,
      groups, neutral, rules, repos, sources;
  const Record *profileOption = nullptr;
  std::string version;
  std::map<const Record *, std::string> ids;
};

std::string subjectKey(const Record *rule) {
  return rule->getValueAsDef("Subject")->getValueAsString("Key").str();
}
// An Input's range as prose, for the generated rules page and pass 1's message.
std::string inputText(const Record *in) {
  StringRef kind = in->getValueAsString("Kind");
  int64_t lo = in->getValueAsInt("Lo"), hi = in->getValueAsInt("Hi");
  if (kind == "pos_pow2")
    return formatv("a positive normal value in [2^{0}, 2^{1}]", lo, hi);
  if (kind == "mag_pow2")
    return formatv("a signed zero or a normal value with magnitude in "
                   "[2^{0}, 2^{1}]",
                   lo, hi);
  if (kind == "max_abs")
    return formatv("a signed zero or a normal value with magnitude at most {0}",
                   hi);
  return formatv("an integer in [{0}, {1}]", lo, hi);
}

std::string slotOf(const Record *rule) {
  return rule->getValueAsString("Role") == "defines"
             ? "value"
             : rule->getValueAsString("Aspect").str();
}
std::string ruleId(const Record *rule) {
  std::string id =
      (rule->getValueAsDef("Authority")->getValueAsString("Name") + "/" +
       subjectKey(rule) + "." + rule->getValueAsString("Aspect"))
          .str();
  std::vector<std::string> when;
  for (const Setting &s : settings(rule, "When"))
    when.push_back(show(s));
  sort(when);
  return when.empty() ? id : id + "@" + join(when, ",");
}

// The sites a subject covers.
Recs sitesOf(const Spec &spec, const Record *subject) {
  if (subject->isSubClassOf("Site"))
    return {subject};
  if (subject->getValueAsBit("All"))
    return spec.sites;
  return subject->getValueAsListOfDefs("Sites");
}
bool covers(const Spec &spec, const Record *subject, const Record *site) {
  return is_contained(sitesOf(spec, subject), site);
}

// A profile's default for an option (the option's own unless the profile
// changes it).
std::string defaultFor(const Record *profile, const Record *option) {
  for (const Setting &s : settings(profile, "Defaults"))
    if (s.first == option)
      return s.second;
  return option->getValueAsString("Default").str();
}
bool forbids(const Record *profile, const Setting &s) {
  return any_of(settings(profile, "Forbids"),
                [&](const Setting &f) { return f == s; });
}

// What the selector needs for one (site, slot): the options it varies with and,
// per profile and combination of their values, the matching rules.
struct Case {
  const Record *profile;
  Combo combo;
  Recs rules;
  bool forbidden;
};
struct Point {
  const Record *site;
  std::string slot;
  Recs options;
  std::vector<Case> cases;
};

bool matches(const Record *rule, const Record *profile, const Combo &combo) {
  if (!is_contained(rule->getValueAsListOfDefs("Profiles"), profile))
    return false;
  for (const Setting &w : settings(rule, "When"))
    for (const Setting &c : combo)
      if (c.first == w.first && c.second != w.second)
        return false;
  return true;
}

void forEachCombo(const Recs &opts, function_ref<void(const Combo &)> f) {
  std::vector<size_t> at(opts.size(), 0);
  while (true) {
    Combo combo;
    for (size_t i = 0; i < opts.size(); ++i)
      combo.push_back(
          {opts[i], opts[i]->getValueAsListOfStrings("Values")[at[i]].str()});
    f(combo);
    size_t i = 0;
    for (; i < opts.size(); ++i) {
      if (++at[i] < opts[i]->getValueAsListOfStrings("Values").size())
        break;
      at[i] = 0;
    }
    if (i == opts.size())
      return;
  }
}

std::vector<Point> buildPoints(const Spec &spec) {
  std::vector<Point> points;
  for (const Record *site : spec.sites) {
    std::set<std::string> slots = {"value"};
    for (const Record *r : spec.rules)
      if (covers(spec, r->getValueAsDef("Subject"), site))
        slots.insert(slotOf(r));
    for (const std::string &slot : slots) {
      Point p{site, slot, {}};
      Recs rules;
      for (const Record *r : spec.rules)
        if (slotOf(r) == slot &&
            covers(spec, r->getValueAsDef("Subject"), site)) {
          rules.push_back(r);
          for (const Setting &w : settings(r, "When"))
            if (!is_contained(p.options, w.first))
              p.options.push_back(w.first);
        }
      sort(p.options,
           [](const Record *a, const Record *b) { return name(a) < name(b); });
      for (const Record *profile : spec.profiles)
        forEachCombo(p.options, [&](const Combo &combo) {
          Case c{profile, combo, {}, any_of(combo, [&](const Setting &s) {
                   return forbids(profile, s);
                 })};
          for (const Record *r : rules)
            if (matches(r, profile, combo))
              c.rules.push_back(r);
          p.cases.push_back(c);
        });
      points.push_back(p);
    }
  }
  return points;
}

void checkSpec(const Spec &spec, const std::vector<Point> &points) {
  // Profiles are exactly numerics_profile's values; settings name real values.
  std::vector<StringRef> profileValues =
      spec.profileOption->getValueAsListOfStrings("Values");
  for (StringRef v : profileValues)
    if (none_of(spec.profiles, [&](const Record *p) { return name(p) == v; }))
      err(spec.profileOption,
          "numerics_profile has the value '" + v + "' but no Profile record");
  for (const Record *p : spec.profiles)
    if (!is_contained(profileValues, name(p)))
      err(p, "profile '" + name(p) + "' is not a value of numerics_profile");
  // Each Rule's authority may bind its profiles; When and Sets are allowed
  // under its profiles; ids are unique.
  std::map<std::string, const Record *> byId;
  for (const Record *r : spec.rules) {
    const std::string &id = spec.ids.at(r);
    if (auto [it, fresh] = byId.insert({id, r}); !fresh)
      err(r, "duplicate rule: " + id + " is also " + it->second->getName());
    StringRef role = r->getValueAsString("Role");
    if (role != "defines" && role != "refines" && role != "modifies")
      err(r, "rule " + id + ": Role must be defines, refines or modifies");
    StringRef status = r->getValueAsString("Status");
    if (status != "planned" && status != "implemented" && status != "refused")
      err(r, "rule " + id + ": Status must be planned, implemented or refused");
    const Record *auth = r->getValueAsDef("Authority");
    for (const Record *p : r->getValueAsListOfDefs("Profiles"))
      if (!is_contained(auth->getValueAsListOfDefs("Profiles"), p))
        err(r, "rule " + id + ": authority " + name(auth) +
                   " may not bind profile " + name(p));
    for (const Setting &s : settings(r, "When")) {
      for (const Record *p : r->getValueAsListOfDefs("Profiles"))
        if (forbids(p, s))
          err(r, "rule " + id + " binds profile " + name(p) + " for " +
                     show(s) + ", which that profile forbids");
      if (s.first == spec.profileOption)
        err(r,
            "rule " + id + ": When never names numerics_profile; use Profiles");
    }
    for (const Setting &s : settings(r, "Sets"))
      for (const Record *p : r->getValueAsListOfDefs("Profiles"))
        if (forbids(p, s))
          err(r, "rule " + id + " sets " + show(s) + ", which its profile " +
                     name(p) + " forbids");
    for (StringRef see : r->getValueAsListOfStrings("See"))
      if (none_of(spec.rules,
                  [&](const Record *o) { return spec.ids.at(o) == see; }))
        err(r, "rule " + id + ": See names '" + see + "', which is no rule");
    // The spec does not know an op's operand count, so pass 1 checks the
    // upper bound; here an operand index must be non-negative and unique.
    std::set<int64_t> operands;
    for (const Record *in : r->getValueAsListOfDefs("Inputs"))
      if (int64_t op = in->getValueAsInt("Operand");
          op < 0 || !operands.insert(op).second)
        err(r, "rule " + id + ": Input operand " + Twine(op) +
                   " is negative or listed twice");
  }
  // A replaced id is retired: no live rule may use it again.
  for (const Record *r : spec.rules)
    for (StringRef old : r->getValueAsListOfStrings("Replaces"))
      if (auto it = byId.find(old.str()); it != byId.end())
        err(r, "rule " + spec.ids.at(r) + ": Replaces names '" + old +
                   "', which is a live rule (" + it->second->getName() + ")");
  // Coverage.
  for (const Point &p : points)
    for (const Case &c : p.cases) {
      if (c.forbidden)
        continue;
      std::string which =
          name(c.profile).str() +
          (c.combo.empty() ? "" : ", " + join(map_range(c.combo, show), ", "));
      std::string where =
          (p.site->getValueAsString("Key") + " (" + p.slot + ")").str();
      bool needOne =
          p.slot == "value" ||
          (!p.options.empty() && any_of(spec.rules, [&](const Record *r) {
            return slotOf(r) == p.slot &&
                   covers(spec, r->getValueAsDef("Subject"), p.site) &&
                   is_contained(r->getValueAsListOfDefs("Profiles"), c.profile);
          }));
      if (c.rules.empty() && needOne)
        err(p.site, "missing rule: " + where + " has no rule under " + which);
      if (c.rules.size() > 1)
        err(p.site,
            "duplicate rule: " + where + " has " + Twine(c.rules.size()) +
                " rules under " + which + ": " +
                join(map_range(c.rules,
                               [&](const Record *r) { return spec.ids.at(r); }),
                     ", "));
    }
}

// Check 3: every source is cited by some rule.
void checkCited(const Spec &spec) {
  std::set<const Record *> cited;
  for (const Record *r : spec.rules)
    for (const Record *s : r->getValueAsListOfDefs("Because"))
      cited.insert(s);
  for (const Record *s : spec.sources)
    if (!cited.count(s))
      err(s, "source " + s->getValueAsString("Id") + " is cited by no rule");
}

// ---- Outputs ----

bool writeIfChanged(StringRef path, StringRef content) {
  if (path.empty())
    return true;
  if (ErrorOr<std::unique_ptr<MemoryBuffer>> old = MemoryBuffer::getFile(path);
      old && (*old)->getBuffer() == content)
    return true;
  std::error_code ec;
  raw_fd_ostream os(path, ec);
  if (ec) {
    errs() << "numerics-tblgen: cannot write " << path << ": " << ec.message()
           << "\n";
    return false;
  }
  os << content;
  return true;
}

// A value as JSON: bool options' values are JSON booleans, as the Python side
// expects. A string is copied: a json::Value made from a StringRef only refers
// to it, and callers pass strings that die before the JSON is written.
json::Value jsonValue(const Record *option, StringRef v) {
  if (option->getValueAsString("Kind") == "bool")
    return v == "true";
  return v.str();
}

void emitCpp(raw_ostream &os, const Spec &spec,
             const std::vector<Point> &points) {
  os << "// Generated by numerics-tblgen from Numerics.td. Do not "
        "edit.\n// clang-format off\n\n";
  for (const Record *o : spec.options) {
    os << "enum class " << enumName(o) << " : uint8_t {";
    for (StringRef v : o->getValueAsListOfStrings("Values"))
      os << " " << valueName(v) << ",";
    os << " };\n";
  }
  os << "\n// The choice options in effect for one op. Members start at the "
        "option's own default.\nstruct Options {\n";
  for (const Record *o : spec.options)
    os << "  " << enumName(o) << " " << name(o) << " = " << enumName(o)
       << "::" << valueName(o->getValueAsString("Default")) << ";\n";
  os << "};\n\n// Sets the named option from its text; false for an unknown "
        "name or value.\n"
        "inline bool setOption(Options &o, llvm::StringRef name, "
        "llvm::StringRef value) {\n";
  for (const Record *o : spec.options) {
    os << "  if (name == \"" << name(o) << "\") {\n";
    for (StringRef v : o->getValueAsListOfStrings("Values"))
      os << "    if (value == \"" << v << "\") { o." << name(o) << " = "
         << enumName(o) << "::" << valueName(v) << "; return true; }\n";
    os << "    return false;\n  }\n";
  }
  os << "  return false;\n}\n\n";

  os << "// The option defaults under a profile.\ninline Options defaultsFor("
     << enumName(spec.profileOption) << " profile) {\n  Options o;\n  o."
     << name(spec.profileOption) << " = profile;\n  switch (profile) {\n";
  for (const Record *p : spec.profiles) {
    os << "  case " << enumName(spec.profileOption)
       << "::" << valueName(name(p)) << ":\n";
    for (const Setting &s : settings(p, "Defaults"))
      os << "    o." << name(s.first) << " = " << enumName(s.first)
         << "::" << valueName(s.second) << ";\n";
    os << "    break;\n";
  }
  os << "  }\n  return o;\n}\n\n";

  os << "// A setting the profile refuses.\nstruct Forbid { llvm::StringRef "
        "option, value; };\n"
        "inline std::optional<Forbid> forbidden(const Options &o) {\n  switch "
        "(o."
     << name(spec.profileOption) << ") {\n";
  for (const Record *p : spec.profiles) {
    os << "  case " << enumName(spec.profileOption)
       << "::" << valueName(name(p)) << ":\n";
    for (const Setting &s : settings(p, "Forbids"))
      os << "    if (o." << name(s.first) << " == " << enumName(s.first)
         << "::" << valueName(s.second) << ") return Forbid{\"" << name(s.first)
         << "\", \"" << s.second << "\"};\n";
    os << "    break;\n";
  }
  os << "  }\n  return std::nullopt;\n}\n\n";

  os << "enum class Site : uint8_t {";
  for (const Record *s : spec.sites)
    os << " " << s->getName() << ",";
  os << " };\n";
  std::set<std::string> slots;
  for (const Point &p : points)
    slots.insert(p.slot);
  os << "enum class Slot : uint8_t {";
  for (const std::string &s : slots)
    os << " " << s << ",";
  os << " };\nenum class Rule : uint16_t {";
  for (const Record *r : spec.rules)
    os << " " << r->getName() << ",";
  os << " };\n\n";

  os << "struct SiteInfo { llvm::StringRef key, op; bool accepted; };\ninline "
        "constexpr SiteInfo kSites[] = {\n";
  for (const Record *s : spec.sites)
    os << formatv("    {{\"{0}\", \"{1}\", {2}},\n", s->getValueAsString("Key"),
                  s->getValueAsString("Op"),
                  s->getValueAsBit("Accepted") ? "true" : "false");
  os << "};\ninline std::optional<Site> findSite(llvm::StringRef key) {\n"
        "  for (size_t i = 0; i < std::size(kSites); ++i)\n"
        "    if (kSites[i].key == key)\n      return static_cast<Site>(i);\n  "
        "return std::nullopt;\n}\n"
        "inline const SiteInfo &siteInfo(Site s) { return "
        "kSites[static_cast<size_t>(s)]; }\n\n";
  os << "// Ops with no numerical meaning: pass 1 records nothing for "
        "them.\ninline constexpr llvm::StringLiteral "
        "kNeutralOps[] = {\n";
  for (const Record *n : spec.neutral)
    os << "    \"" << n->getValueAsString("Op") << "\",\n";
  os << "};\n\n";

  // What the manifest says about a rule: its status and authority, the texts
  // behind its flags (differsFromTorch is also the bound), and the type change
  // it makes.
  os << "struct RuleInfo { llvm::StringRef id, subject, authority, status; "
        "Slot slot; llvm::StringRef differsFromTorch, differsFromAtlasMlir, "
        "retype; bool assumesDomain; };\n"
        "inline constexpr RuleInfo kRules[] = {\n";
  auto quoted = [](StringRef text) {
    std::string out;
    raw_string_ostream os(out);
    os << '"';
    os.write_escaped(text);
    os << '"';
    return out;
  };
  for (const Record *r : spec.rules)
    os << formatv(
        "    {{\"{0}\", \"{1}\", \"{2}\", \"{3}\", Slot::{4}, {5}, {6}, "
        "{7}, {8}},\n",
        spec.ids.at(r), subjectKey(r), name(r->getValueAsDef("Authority")),
        r->getValueAsString("Status"), slotOf(r),
        quoted(r->getValueAsString("DiffersFromTorch")),
        quoted(r->getValueAsString("DiffersFromAtlasMlir")),
        quoted(r->getValueAsString("Retype")),
        r->getValueAsBit("AssumesDomain") ? "true" : "false");
  os << "};\n";

  // The numeric bounds of the rules' domains, which pass 1 checks constants
  // against (Input in Numerics.td).
  os << "enum class InputKind : uint8_t { pos_pow2, mag_pow2, max_abs, "
        "integer };\n"
        "struct InputRange { Rule rule; unsigned operand; InputKind kind; int "
        "lo, hi; llvm::StringRef message; };\n"
        "inline constexpr InputRange kInputRanges[] = {\n";
  for (const Record *r : spec.rules)
    for (const Record *in : r->getValueAsListOfDefs("Inputs"))
      os << formatv("    {{Rule::{0}, {1}, InputKind::{2}, {3}, {4}, "
                    "\"a {5}constant other than {6}\"},\n",
                    r->getName(), in->getValueAsInt("Operand"),
                    in->getValueAsString("Kind"), in->getValueAsInt("Lo"),
                    in->getValueAsInt("Hi"),
                    in->getValueAsString("Name").empty()
                        ? ""
                        : in->getValueAsString("Name").str() + " ",
                    inputText(in));
  os << "};\n";
  os << "inline const RuleInfo &ruleInfo(Rule r) { return "
        "kRules[static_cast<size_t>(r)]; }\n"
        "// The rule with this id (a module records ids only), as findSite "
        "does "
        "for sites.\n"
        "inline std::optional<Rule> findRule(llvm::StringRef id) {\n"
        "  for (size_t i = 0; i < std::size(kRules); ++i)\n"
        "    if (kRules[i].id == id)\n      return static_cast<Rule>(i);\n  "
        "return std::nullopt;\n}\n\n";

  os << "// What choosing a rule implies for the options: its Sets (a per-op "
        "choice).\n"
        "inline void applySets(Rule r, Options &o) {\n  switch (r) {\n";
  for (const Record *r : spec.rules)
    for (const Setting &s : settings(r, "Sets"))
      os << "  case Rule::" << r->getName() << ": o." << name(s.first) << " = "
         << enumName(s.first) << "::" << valueName(s.second) << "; break;\n";
  os << "  default: break;\n  }\n}\n\n";

  os << "// The outcome of selecting a rule. Forbidden: the profile refuses a "
        "setting in effect. NoRule: no rule for\n"
        "// this case (the build guarantees one for every allowed case of a "
        "defines slot).\nstruct Selection {\n"
        "  enum Kind : uint8_t { Selected, NoRule, Forbidden } kind;\n  "
        "std::optional<Rule> rule;\n  Forbid forbid{};\n"
        "};\ninline Selection finishSelection(std::optional<Rule> rule, const "
        "Options &o) {\n"
        "  Options effective = o;\n  if (rule)\n    applySets(*rule, "
        "effective);\n"
        "  if (auto f = forbidden(effective))\n    return "
        "{Selection::Forbidden, rule, *f};\n"
        "  if (!rule)\n    return {Selection::NoRule, std::nullopt};\n  return "
        "{Selection::Selected, rule};\n}\n\n";

  os << "// Whether the rule of (site, slot) depends on the named option.\n"
        "inline bool variesWith(Site site, Slot slot, llvm::StringRef option) "
        "{\n";
  for (const Point &p : points)
    for (const Record *o : p.options)
      os << "  if (site == Site::" << p.site->getName()
         << " && slot == Slot::" << p.slot << " && option == \"" << name(o)
         << "\") return true;\n";
  os << "  return false;\n}\n\n";

  os << "// The rule of (site, slot) under these options.\n"
        "inline Selection selectRule(Site site, Slot slot, const Options &o) "
        "{\n  switch (site) {\n";
  for (const Record *s : spec.sites) {
    os << "  case Site::" << s->getName() << ":\n";
    for (const Point &p : points) {
      if (p.site != s)
        continue;
      for (const Case &c : p.cases) {
        if (c.forbidden || c.rules.size() != 1)
          continue;
        os << "    if (slot == Slot::" << p.slot << " && o."
           << name(spec.profileOption) << " == " << enumName(spec.profileOption)
           << "::" << valueName(name(c.profile));
        for (const Setting &x : c.combo)
          os << " && o." << name(x.first) << " == " << enumName(x.first)
             << "::" << valueName(x.second);
        os << ")\n      return finishSelection(Rule::"
           << c.rules.front()->getName() << ", o);\n";
      }
    }
    os << "    break;\n";
  }
  os << "  }\n  return finishSelection(std::nullopt, o);\n}\n// clang-format "
        "on\n";
}

std::string optionsInc(const Spec &spec) {
  std::string out;
  raw_string_ostream os(out);
  static const std::pair<const char *, const char *> macros[] = {
      {"TTATLAS_NUMERICS_OPTION",
       "name, kind, default, values (kind: choice, bool or dot_scales)"},
      {"TTATLAS_NUMERICS_FORBID",
       "profile, name, value: the profile doesn't allow name=value"},
      {"TTATLAS_NUMERICS_PROFILE_DEFAULT",
       "profile, name, value: name's default under the profile"},
      {"TTATLAS_NUMERICS_REQUIRES", "name, value, other: name=value needs the "
                                    "dot_scales option other non-empty"},
      {"TTATLAS_NUMERICS_USED_WITH",
       "name, other, value: the dot_scales option name is non-empty only with "
       "other=value"},
  };
  os << "// Generated by numerics-tblgen from Numerics.td. Do not "
        "edit.\n"
        "// Define the macros you need before including this file; the rest "
        "expand to nothing.\n";
  for (auto [m, doc] : macros)
    os << "//   " << m << "(" << doc << ")\n#ifndef " << m << "\n#define " << m
       << "(...)\n#endif\n";
  os << "// clang-format off\n";
  std::map<std::string, std::string>
      lines; // sorted by option name, as the verifier's tables expect
  for (const Record *o : spec.options)
    lines[name(o).str()] = formatv(
        "TTATLAS_NUMERICS_OPTION(\"{0}\", {1}, \"{2}\", \"{3}\")\n", name(o),
        o->getValueAsString("Kind"), o->getValueAsString("Default"),
        join(o->getValueAsListOfStrings("Values"), "|"));
  for (const Record *o : spec.scalesOptions)
    lines[name(o).str()] = formatv(
        "TTATLAS_NUMERICS_OPTION(\"{0}\", dot_scales, \"\", \"\")\n", name(o));
  for (auto &[_, line] : lines)
    os << line;
  for (const Record *p : spec.profiles)
    for (const Setting &s : settings(p, "Forbids"))
      os << formatv("TTATLAS_NUMERICS_FORBID(\"{0}\", \"{1}\", \"{2}\")\n",
                    name(p), name(s.first), s.second);
  for (const Record *p : spec.profiles)
    for (const Setting &s : settings(p, "Defaults"))
      os << formatv(
          "TTATLAS_NUMERICS_PROFILE_DEFAULT(\"{0}\", \"{1}\", \"{2}\")\n",
          name(p), name(s.first), s.second);
  for (const Record *req : spec.requireRecs)
    os << formatv("TTATLAS_NUMERICS_REQUIRES(\"{0}\", \"{1}\", \"{2}\")\n",
                  name(req->getValueAsDef("Option")),
                  req->getValueAsString("Value"),
                  name(req->getValueAsDef("Other")));
  for (const Record *o : spec.scalesOptions) {
    const Record *with = o->getValueAsDef("UsedWith");
    os << formatv("TTATLAS_NUMERICS_USED_WITH(\"{0}\", \"{1}\", \"{2}\")\n",
                  name(o), name(with->getValueAsDef("Option")),
                  with->getValueAsString("Value"));
  }
  os << "// clang-format on\n";
  for (auto [m, _] : macros)
    os << "#undef " << m << "\n";
  return out;
}

json::Object optionsJson(const Spec &spec) {
  json::Object opts;
  for (const Record *o : spec.options) {
    json::Array values;
    for (StringRef v : o->getValueAsListOfStrings("Values"))
      values.push_back(jsonValue(o, v));
    json::Object entry{
        {"type", o->getValueAsString("Kind")},
        {"values", std::move(values)},
        {"default", jsonValue(o, o->getValueAsString("Default"))},
        {"doc", o->getValueAsString("Doc")}};
    json::Object needs;
    for (const Record *req : spec.requireRecs)
      if (req->getValueAsDef("Option") == o)
        needs[req->getValueAsString("Value")] =
            name(req->getValueAsDef("Other"));
    if (!needs.empty())
      entry["requires"] = std::move(needs);
    opts[name(o)] = std::move(entry);
  }
  for (const Record *o : spec.scalesOptions) {
    const Record *with = o->getValueAsDef("UsedWith");
    opts[name(o)] = json::Object{
        {"type", "dot_scales"},
        {"default", json::Array{}},
        {"doc", o->getValueAsString("Doc")},
        {"used_with", show({with->getValueAsDef("Option"),
                            with->getValueAsString("Value").str()})}};
  }
  return opts;
}

std::string specJson(const Spec &spec) {
  json::Object forbidsJ, defaultsJ;
  for (const Record *p : spec.profiles) {
    json::Array f;
    for (const Setting &s : settings(p, "Forbids"))
      f.push_back(show(s));
    if (!f.empty())
      forbidsJ[name(p)] = std::move(f);
    json::Object d;
    for (const Setting &s : settings(p, "Defaults"))
      d[name(s.first)] = jsonValue(s.first, s.second);
    if (!d.empty())
      defaultsJ[name(p)] = std::move(d);
  }
  json::Object authorities;
  for (const Record *a : spec.authorities) {
    json::Array profiles;
    for (const Record *p : a->getValueAsListOfDefs("Profiles"))
      profiles.push_back(name(p));
    authorities[name(a)] = std::move(profiles);
  }
  json::Array sites;
  for (const Record *s : spec.sites)
    sites.push_back(json::Object{{"key", s->getValueAsString("Key")},
                                 {"op", s->getValueAsString("Op")},
                                 {"accepted", s->getValueAsBit("Accepted")}});
  json::Object groups;
  for (const Record *g : spec.groups) {
    json::Array members;
    for (const Record *s : sitesOf(spec, g))
      members.push_back(s->getValueAsString("Key"));
    groups[g->getValueAsString("Key")] = std::move(members);
  }
  json::Object neutral;
  for (const Record *n : spec.neutral)
    neutral[n->getValueAsString("Op")] = n->getValueAsString("Reason");
  json::Array rules;
  for (const Record *r : spec.rules) {
    json::Array profiles, see, because;
    for (const Record *p : r->getValueAsListOfDefs("Profiles"))
      profiles.push_back(name(p));
    for (StringRef s : r->getValueAsListOfStrings("See"))
      see.push_back(s);
    for (const Record *b : r->getValueAsListOfDefs("Because"))
      because.push_back(b->getValueAsString("Id"));
    json::Object when, sets;
    for (const Setting &s : settings(r, "When"))
      when[name(s.first)] = jsonValue(s.first, s.second);
    for (const Setting &s : settings(r, "Sets"))
      sets[name(s.first)] = jsonValue(s.first, s.second);
    rules.push_back(json::Object{
        {"id", spec.ids.at(r)},
        {"record", r->getName()},
        {"subject", subjectKey(r)},
        {"role", r->getValueAsString("Role")},
        {"aspect", r->getValueAsString("Aspect")},
        {"when", std::move(when)},
        {"sets", std::move(sets)},
        {"profiles", std::move(profiles)},
        {"authority", name(r->getValueAsDef("Authority"))},
        {"status", r->getValueAsString("Status")},
        {"meaning", r->getValueAsString("Meaning")},
        {"lowering", r->getValueAsString("Lowering")},
        {"domain", r->getValueAsString("Domain")},
        {"differs_from_torch", r->getValueAsString("DiffersFromTorch")},
        {"differs_from_atlas_mlir",
         r->getValueAsString("DiffersFromAtlasMlir")},
        {"assumes_domain", r->getValueAsBit("AssumesDomain")},
        {"retype", r->getValueAsString("Retype")},
        {"note", r->getValueAsString("Note")},
        {"see", std::move(see)},
        {"because", std::move(because)}});
  }
  json::Object repos;
  for (const Record *r : spec.repos) {
    json::Object o{{"url", r->getValueAsString("Url")},
                   {"commit", r->getValueAsString("Commit")}};
    if (!r->getValueAsString("Pin").empty())
      o["pin"] = r->getValueAsString("Pin");
    if (!r->getValueAsString("Hardware").empty())
      o["hardware"] = r->getValueAsString("Hardware");
    repos[r->getName()] = std::move(o);
  }
  json::Array sources;
  for (const Record *s : spec.sources) {
    json::Array refs;
    for (const Record *r : s->getValueAsListOfDefs("Refs"))
      refs.push_back(json::Object{{"repo", r->getValueAsDef("Repo")->getName()},
                                  {"path", r->getValueAsString("Path")},
                                  {"lines", r->getValueAsString("Lines")},
                                  {"claim", r->getValueAsString("Claim")}});
    json::Object o{{"id", s->getValueAsString("Id")},
                   {"authority", name(s->getValueAsDef("Authority"))},
                   {"statement", s->getValueAsString("Statement")},
                   {"refs", std::move(refs)}};
    if (!s->getValueAsString("Decision").empty()) {
      o["decision"] = s->getValueAsString("Decision");
      o["reason"] = s->getValueAsString("Reason");
    }
    sources.push_back(std::move(o));
  }
  json::Object doc{{"spec_version", spec.version},
                   {"options", optionsJson(spec)},
                   {"profile_forbids", std::move(forbidsJ)},
                   {"profile_defaults", std::move(defaultsJ)},
                   {"authorities", std::move(authorities)},
                   {"sites", std::move(sites)},
                   {"groups", std::move(groups)},
                   {"neutral_ops", std::move(neutral)},
                   {"rules", std::move(rules)},
                   {"repos", std::move(repos)},
                   {"sources", std::move(sources)}};
  return formatv("{0:2}\n", json::Value(std::move(doc)));
}

// Markdown cell text: one line, with | escaped.
std::string cell(StringRef s) {
  std::string out;
  for (char c : s)
    out +=
        c == '|' ? "\\|" : (c == '\n' ? std::string(" ") : std::string(1, c));
  return out;
}

// The anchor GitHub gives a heading: lower case; letters, digits, '-' and '_'
// kept; spaces become '-'; everything else dropped.
std::string anchor(StringRef heading) {
  std::string out;
  for (char c : heading)
    if (isAlnum(c) || c == '-' || c == '_')
      out += toLower(c);
    else if (c == ' ')
      out += '-';
  return out;
}
std::string link(StringRef text, StringRef heading) {
  return ("[" + text + "](#" + anchor(heading) + ")").str();
}
std::string ruleHeading(const Spec &spec, const Record *r) {
  return "`" + spec.ids.at(r) + "`";
}
std::string sourceHeading(const Record *s) {
  return ("Source `" + s->getValueAsString("Id") + "`").str();
}
// The op a rule's section is under: its site's op, or its group.
std::string sectionOf(const Record *r) {
  const Record *subject = r->getValueAsDef("Subject");
  return subject->isSubClassOf("Site")
             ? ("`" + subject->getValueAsString("Op") + "`").str()
             : ("Group `" + subject->getValueAsString("Key") + "`").str();
}

// A ref as links to its file at the repo's pinned commit, one link per line
// range ("12-13,153-163"), after the repo's name and short commit.
std::string refLinks(const Record *ref) {
  const Record *repo = ref->getValueAsDef("Repo");
  StringRef url = repo->getValueAsString("Url");
  StringRef commit = repo->getValueAsString("Commit");
  StringRef path = ref->getValueAsString("Path");
  std::string file = (url + "/blob/" + commit + "/" + path).str();
  // GitHub renders Markdown, so line anchors need the plain view.
  std::string view = path.ends_with(".md") ? "?plain=1" : "";
  std::string out =
      (url.rsplit('/').second + "@" + commit.take_front(7) + " ").str();
  SmallVector<StringRef> ranges;
  SplitString(ref->getValueAsString("Lines"), ranges, ",");
  if (ranges.empty())
    return out + "[`" + path.str() + "`](" + file + ")";
  std::vector<std::string> links;
  for (StringRef range : ranges) {
    auto [first, last] = range.split('-');
    links.push_back(("[`" + path + ":" + range + "`](" + file + view + "#L" +
                     first + (last.empty() ? "" : "-L" + last) + ")")
                        .str());
  }
  return out + join(links, ", ");
}

// The rules page (docs/numerics.md): contents, the options and their value
// under each profile, the rules grouped by op (a summary table, then each
// rule's fields and links to its sources), then each source once, with its
// refs linked at their pinned commits and the rules that cite it.
std::string rulesTable(const Spec &spec) {
  std::map<std::string, Recs> sections, groups;
  std::map<const Record *, Recs> citedBy;
  for (const Record *r : spec.rules) {
    std::string section = sectionOf(r);
    (StringRef(section).starts_with("Group") ? groups : sections)[section]
        .push_back(r);
    for (const Record *s : r->getValueAsListOfDefs("Because"))
      citedBy[s].push_back(r);
  }
  // Ops first, then groups, each in name order.
  std::vector<std::pair<std::string, Recs>> ordered(sections.begin(),
                                                    sections.end());
  ordered.insert(ordered.end(), groups.begin(), groups.end());

  std::string out;
  raw_string_ostream os(out);
  os << "<!-- Generated by numerics-tblgen from Numerics.td and "
        "NumericsSources.td. Do not edit. -->\n"
     << "# Numerics rules (spec " << spec.version << ")\n\n"
     << spec.rules.size() << " rules, " << spec.sources.size()
     << " sources. A rule says what an op means under a profile and cites "
        "its sources. Its id reads `<authority>/<site or group>.<aspect>`, "
        "then `@<option>=<value>` when it holds only for that value.\n\n"
     << "## Contents\n\n- "
     << link("Options and profiles", "Options and profiles") << "\n- "
     << link("Rules by op", "Rules by op") << ": ";
  std::vector<std::string> toc;
  for (const auto &entry : ordered)
    toc.push_back(link(entry.first, entry.first));
  os << join(toc, " · ") << "\n- " << link("Sources", "Sources") << "\n";

  os << "\n## Options and profiles\n\nEach profile column gives the option's "
        "default under that profile and the values it forbids.\n\n| Option "
        "| Values | Default |";
  for (const Record *p : spec.profiles)
    os << " `" << name(p) << "` |";
  os << " Meaning |\n|---|---|---|";
  for (size_t i = 0; i < spec.profiles.size(); ++i)
    os << "---|";
  os << "---|\n";
  for (const Record *o : spec.options) {
    os << "| `" << name(o) << "` | "
       << join(o->getValueAsListOfStrings("Values"), ", ") << " | "
       << o->getValueAsString("Default") << " |";
    for (const Record *p : spec.profiles) {
      if (o == spec.profileOption) {
        os << " |";
        continue;
      }
      std::vector<std::string> forbidden;
      for (StringRef v : o->getValueAsListOfStrings("Values"))
        if (forbids(p, {o, v.str()}))
          forbidden.push_back(v.str());
      os << " " << defaultFor(p, o)
         << (forbidden.empty() ? "" : "; forbids " + join(forbidden, ", "))
         << " |";
    }
    os << " " << cell(o->getValueAsString("Doc")) << " |\n";
  }

  os << "\n## Rules by op\n";
  for (const auto &[section, rules] : ordered) {
    os << "\n### " << section << "\n\n";
    const Record *subject = rules.front()->getValueAsDef("Subject");
    if (subject->isSubClassOf("Group") && subject->getValueAsBit("All"))
      os << "Sites: every site.\n\n";
    else if (subject->isSubClassOf("Group"))
      os << "Sites: "
         << join(map_range(
                     subject->getValueAsListOfDefs("Sites"),
                     [](const Record *s) {
                       return ("`" + s->getValueAsString("Key") + "`").str();
                     }),
                 ", ")
         << ".\n\n";
    os << "| Rule | Profiles | Status | Replaces |\n|---|---|---|---|\n";
    auto profiles = [](const Record *r) {
      return join(map_range(r->getValueAsListOfDefs("Profiles"),
                            [](const Record *p) { return name(p); }),
                  ", ");
    };
    for (const Record *r : rules)
      os << "| " << link(ruleHeading(spec, r), ruleHeading(spec, r)) << " | "
         << profiles(r) << " | " << r->getValueAsString("Status") << " | "
         << cell(join(r->getValueAsListOfStrings("Replaces"), ", ")) << " |\n";
    for (const Record *r : rules) {
      os << "\n#### " << ruleHeading(spec, r)
         << "\n\n| Field | Value |\n|---|---|\n";
      auto row = [&](StringRef field, StringRef value) {
        if (!value.empty())
          os << "| " << field << " | " << cell(value) << " |\n";
      };
      row("Status", r->getValueAsString("Status"));
      row("Profiles", profiles(r));
      row("Meaning", r->getValueAsString("Meaning"));
      row("Lowering", r->getValueAsString("Lowering"));
      row("Domain", r->getValueAsString("Domain"));
      std::string inputs;
      for (const Record *in : r->getValueAsListOfDefs("Inputs"))
        inputs += (inputs.empty() ? "" : "; ") +
                  formatv("operand {0}{1}: {2}", in->getValueAsInt("Operand"),
                          in->getValueAsString("Name").empty()
                              ? ""
                              : " (" + in->getValueAsString("Name").str() + ")",
                          inputText(in))
                      .str();
      row("Inputs", inputs);
      row("Replaces", join(r->getValueAsListOfStrings("Replaces"), ", "));
      row("Differs from torch", r->getValueAsString("DiffersFromTorch"));
      row("Differs from atlas-mlir",
          r->getValueAsString("DiffersFromAtlasMlir"));
      if (r->getValueAsBit("AssumesDomain"))
        row("Assumes domain", "yes: the Domain limits inputs that the "
                              "compiler cannot check at run time");
      row("Retype", r->getValueAsString("Retype"));
      row("Note", r->getValueAsString("Note"));
      std::vector<std::string> because;
      for (const Record *s : r->getValueAsListOfDefs("Because"))
        because.push_back(link(("`" + s->getValueAsString("Id") + "`").str(),
                               sourceHeading(s)) +
                          " (" + name(s->getValueAsDef("Authority")).str() +
                          ")");
      os << "\nSources: " << join(because, " · ") << "\n";
    }
  }

  os << "\n## Sources\n";
  for (const Record *s : spec.sources) {
    os << "\n### " << sourceHeading(s) << "\n\nAuthority: `"
       << name(s->getValueAsDef("Authority")) << "`. "
       << cell(s->getValueAsString("Statement")) << "\n\n";
    if (!s->getValueAsString("Decision").empty())
      os << "- Decision: " << cell(s->getValueAsString("Decision")) << ". "
         << cell(s->getValueAsString("Reason")) << "\n";
    for (const Record *ref : s->getValueAsListOfDefs("Refs"))
      os << "- " << refLinks(ref) << ": "
         << cell(ref->getValueAsString("Claim")) << "\n";
    std::vector<std::string> rules;
    for (const Record *r : citedBy[s])
      rules.push_back(link(ruleHeading(spec, r), ruleHeading(spec, r)));
    os << "\nCited by " << join(rules, ", ") << ".\n";
  }
  return out;
}

bool generate(raw_ostream &os, const RecordKeeper &rk) {
  Spec spec;
  spec.options = all(rk, "Option");
  spec.scalesOptions = all(rk, "DotScalesOption");
  spec.requireRecs = all(rk, "Requires");
  spec.profiles = all(rk, "Profile");
  spec.authorities = all(rk, "Authority");
  spec.sites = all(rk, "Site");
  spec.groups = all(rk, "Group");
  spec.neutral = all(rk, "NeutralOp");
  spec.rules = all(rk, "Rule");
  spec.repos = all(rk, "Repo");
  spec.sources = all(rk, "Source");
  spec.profileOption = rk.getDef("numerics_profile");
  if (!spec.profileOption || !spec.profileOption->isSubClassOf("Option"))
    PrintFatalError("numerics_profile must be an Option record");
  for (const Record *r : spec.rules)
    spec.ids[r] = ruleId(r);
  Recs versions = all(rk, "SpecVersion");
  if (versions.size() != 1)
    PrintFatalError("the spec needs exactly one SpecVersion record");
  spec.version = versions.front()->getValueAsString("Version").str();

  checkSources(spec.repos, spec.sources);
  std::vector<Point> points = buildPoints(spec);
  checkSpec(spec, points);
  checkCited(spec);
  if (Failed)
    return true;

  emitCpp(os, spec, points);
  if (!writeIfChanged(OptionsIncOut, optionsInc(spec)) ||
      !writeIfChanged(JsonOut, specJson(spec)) ||
      !writeIfChanged(TableOut, rulesTable(spec)))
    return true;
  return false;
}

} // namespace

int main(int argc, char **argv) {
  InitLLVM x(argc, argv);
  cl::ParseCommandLineOptions(argc, argv);
  return TableGenMain(argv[0], generate);
}
