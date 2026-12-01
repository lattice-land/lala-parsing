// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/flatzinc_parser.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;
using Arena = FormulaArena<standard_allocator>;
using Output = SolverOutput<standard_allocator>;

/* The old API (`TFormula`) and the new one (`FormulaArena`) are overloads of the same functions: check that each call resolves to the expected one. */
static_assert(std::is_same_v<decltype(parse_flatzinc_str<standard_allocator>(std::declval<std::string>())), shared_ptr<F, standard_allocator>>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str<standard_allocator>(std::declval<std::string>(), std::declval<AbstractTypes&>())), shared_ptr<F, standard_allocator>>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str<standard_allocator>(std::declval<std::string>(), std::declval<Output&>())), shared_ptr<F, standard_allocator>>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str(std::declval<std::string>(), std::declval<Output&>(), std::declval<AbstractTypes&>())), shared_ptr<F, standard_allocator>>);
static_assert(std::is_same_v<decltype(parse_flatzinc<standard_allocator>(std::declval<std::string>())), shared_ptr<F, standard_allocator>>);
static_assert(std::is_same_v<decltype(parse_flatzinc(std::declval<std::string>(), std::declval<Output&>())), shared_ptr<F, standard_allocator>>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str(std::declval<std::string>(), std::declval<Arena&>())), bool>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str<standard_allocator>(std::declval<std::string>(), std::declval<Arena&>())), bool>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str(std::declval<std::string>(), std::declval<Arena&>(), std::declval<AbstractTypes&>())), bool>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str(std::declval<std::string>(), std::declval<Arena&>(), std::declval<Output&>())), bool>);
static_assert(std::is_same_v<decltype(parse_flatzinc_str(std::declval<std::string>(), std::declval<Arena&>(), std::declval<Output&>(), std::declval<AbstractTypes&>())), bool>);
static_assert(std::is_same_v<decltype(parse_flatzinc(std::declval<std::string>(), std::declval<Arena&>())), bool>);
static_assert(std::is_same_v<decltype(parse_flatzinc(std::declval<std::string>(), std::declval<Arena&>(), std::declval<Output&>())), bool>);
static_assert(std::is_same_v<decltype(parse_flatzinc(std::declval<std::string>(), std::declval<Arena&>(), std::declval<Output&>(), std::declval<AbstractTypes&>())), bool>);

/** The formula of `FlatZincParser` as the conjunction of the roots of an arena: `true` and the singleton conjunctions are unwrapped.
 * It returns a reference to avoid copying large formulas. */
const F& as_roots(const F& f) {
  static const F true_formula = F::make_true();
  if(f.is(F::Seq) && f.sig() == AND) {
    if(f.seq().size() == 1) {
      return f.seq(0);
    }
    if(f.seq().size() == 0) {
      return true_formula;
    }
  }
  return f;
}

std::string to_string(const F& f) {
  testing::internal::CaptureStdout();
  f.print();
  fflush(stdout);
  return testing::internal::GetCapturedStdout();
}

/** A description of the first conjunct on which `actual` and `expected` differ. */
std::string first_difference(const F& actual, const F& expected) {
  auto conjuncts = [](const F& f) {
    std::vector<F> cs;
    if(f.is(F::Seq) && f.sig() == AND) {
      for(int i = 0; i < f.seq().size(); ++i) {
        cs.push_back(f.seq(i));
      }
    }
    else {
      cs.push_back(f);
    }
    return cs;
  };
  auto as = conjuncts(actual);
  auto es = conjuncts(expected);
  for(size_t i = 0; i < std::min(as.size(), es.size()); ++i) {
    if(as[i] != es[i]) {
      return "conjunct " + std::to_string(i) + ":\n  arena: " + to_string(as[i]) + "\n  old:   " + to_string(es[i]);
    }
  }
  return "the arena has " + std::to_string(as.size()) + " conjuncts, the old parser " + std::to_string(es.size());
}

/** The variables printed by `SolverOutput` are replaced by their names, so that two outputs can be compared. */
struct PrintNames {
  template <class Env, class A>
  void print_variable(SymID x, const Env&, const A&) const {
    x.print();
  }
};

std::string to_string(const Output& output) {
  int unused = 0;
  testing::internal::CaptureStdout();
  output.print_solution(unused, unused, PrintNames{});
  fflush(stdout);
  return testing::internal::GetCapturedStdout();
}

/** Parse the model with `FlatZincParser` and with `FlatZincArenaParser` and check that they give the same result: success, error messages and warnings, formula, output and abstract types.
 * If `filename` is not empty, the model is read from this file, otherwise from `input`.
 * \return `true` if the model was parsed successfully. */
bool check_same(const std::string& input, const std::string& filename = "") {
  bool from_file = !filename.empty();
  Output out_old(standard_allocator{});
  AbstractTypes types_old;
  testing::internal::CaptureStderr();
  auto old = from_file
    ? parse_flatzinc(filename, out_old, types_old)
    : parse_flatzinc_str(input, out_old, types_old);
  std::string err_old = testing::internal::GetCapturedStderr();

  Arena arena;
  Output out_new(standard_allocator{});
  AbstractTypes types_new;
  testing::internal::CaptureStderr();
  bool ok = from_file
    ? parse_flatzinc(filename, arena, out_new, types_new)
    : parse_flatzinc_str(input, arena, out_new, types_new);
  std::string err_new = testing::internal::GetCapturedStderr();

  EXPECT_EQ(static_cast<bool>(old), ok) << err_old;
  EXPECT_EQ(err_old, err_new);
  if(old && ok) {
    const F& expected = as_roots(*old);
    F actual = to_tformula(arena);
    EXPECT_TRUE(actual == expected) << first_difference(actual, expected);
    EXPECT_EQ(to_string(out_old), to_string(out_new));
    EXPECT_EQ(types_old, types_new);
  }
  return ok;
}

std::vector<std::filesystem::path> fzn_files(const std::filesystem::path& dir) {
  std::vector<std::filesystem::path> files;
  for(const auto& entry : std::filesystem::directory_iterator(dir)) {
    if(entry.is_regular_file() && entry.path().extension() == ".fzn") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

/** Compare the two parsers on every FlatZinc file of `dirs`. */
void check_same_on_files(const std::vector<std::filesystem::path>& dirs) {
  size_t num_files = 0;
  size_t num_parsed = 0;
  for(const auto& dir : dirs) {
    if(!std::filesystem::is_directory(dir)) {
      continue;
    }
    for(const auto& file : fzn_files(dir)) {
      SCOPED_TRACE(file.string());
      num_parsed += check_same("", file.string()) ? 1 : 0;
      ++num_files;
    }
  }
  if(num_files == 0) {
    GTEST_SKIP() << "No FlatZinc file found.";
  }
  std::cout << "Compared the two parsers on " << num_files << " files (" << num_parsed << " parsed successfully)." << std::endl;
}

/** The tests of turbo, relative to the build directory `lala-parsing/build/<preset>/`. */
TEST(FlatZincArenaParser, SameAsTFormulaParserOnTurboTests) {
  auto benchmarks = std::filesystem::current_path() / ".." / ".." / ".." / "turbo" / "benchmarks";
  std::vector<std::filesystem::path> dirs = {benchmarks / "test-must-pass" / "fzn", benchmarks / "test-must-fail" / "fzn"};
  if(!std::filesystem::is_directory(dirs[0]) && !std::filesystem::is_directory(dirs[1])) {
    GTEST_SKIP() << "The directory " << benchmarks << " of the turbo tests was not found.";
  }
  check_same_on_files(dirs);
}

/** The FlatZinc files of the directory given by the environment variable `LALA_FZN_DIFF_DIR` (skipped if it is not set), e.g. larger benchmarks. */
TEST(FlatZincArenaParser, SameAsTFormulaParserOnDirectory) {
  const char* dir = std::getenv("LALA_FZN_DIFF_DIR");
  if(dir == nullptr) {
    GTEST_SKIP() << "LALA_FZN_DIFF_DIR is not set.";
  }
  check_same_on_files({std::filesystem::path(dir)});
}

struct Model {
  std::string name;
  std::string input;
  bool success;
};

const std::string decls = R"(
var int: x;
var int: y;
var int: z;
var bool: a;
var bool: b;
var bool: c;
var float: f;
var float: g;
var float: h;
var set of int: s;
var set of int: t;
var set of int: u;
)";

/** Each model is prefixed with `decls`, unless its name starts with `raw:`. */
const std::vector<Model> models = {
  // Declarations, parameters and annotations.
  {"raw:var_range", "var 1..10: x;", true},
  {"raw:set_var", "var set of 1..5: s;", true},
  {"raw:set_var_literal", "var set of {1,3,4}: s;", true},
  {"raw:set_of_int", "var set of int: s; var set of set of int: ss;", true},
  {"raw:var_set_literal", "var {1,3,5,6,7}: x; var {1..3, 4, 6}: y; var {-2, -1, 0}: z;", true},
  {"raw:var_float_range", "var 1.0..5.5: f; var -inf..inf: g; var 1e3..2E+4: h;", true},
  {"raw:var_big_ints", "var 0..2147483647: x; var -10000000000..10000000000: y; constraint int_le(x, 3000000000);", true},
  {"raw:var_init", "var bool: b = true; var int: x = 5; var 1..3: y = 2; var float: f = 1.5; var set of int: s = {1,2};", true},
  {"raw:var_init_var", "var int: x; var int: y = x; var 0..1: z = x;", true},
  {"raw:single_param", "int: n = 5;", true},
  {"raw:single_var_init", "var int: x = 5;", true},
  {"raw:single_array_1", "array [1..1] of var int: a;", true},
  {"raw:single_array_0", "array [1..0] of var int: a;", true},
  {"raw:single_constraint_true", "constraint true;", true},
  {"raw:single_constraint_false", "constraint false;", true},
  {"raw:comments", "% A comment.\nvar int: x; % Another comment.\n% The end.\n", true},
  {"raw:predicate_decl", "predicate my_pred(var int: x, array [int] of var int: y);\nvar int: x;", true},
  {"raw:arrays", R"(
    array [1..3] of var int: a;
    array [1..3] of var 1..5: b :: output_array([1..3]);
    array [1..2] of var bool: c = [true, false];
    var int: x; var int: y;
    array [1..3] of var int: d = [x, 5, y];
    array [1..2] of var set of 1..3: e;
    array [1..2] of var 0..2147483647: f = [x, 3000000000];
  )", true},
  {"raw:output", R"(
    var 1..3: x :: output_var;
    var bool: b :: output_var :: is_defined_var;
    array [1..6] of var int: m :: output_array([1..2, 1..3]);
    array [1..2] of var set of 1..3: ss :: output_array([1..2]);
    array [1..0] of var int: empty :: output_array([1..0]);
    constraint int_le(x, 2) :: output_var;
  )", true},
  {"raw:abstract", R"(
    var int: x :: abstract(0);
    var 1..10: y :: abstract(3);
    var int: z;
    array [1..3] of var int: a :: abstract(2) :: output_array([1..3]);
    constraint int_le(x, y) :: abstract(1);
    constraint int_le(y, z) :: abstract(1);
  )", true},
  {"raw:annotations", R"(
    var int: x :: var_is_introduced :: is_defined_var;
    var int: y :: domain :: foo(1, [2, 3]);
    constraint int_eq(x, y) :: defines_var(x) :: domain;
    constraint int_le(x, y) :: bar;
  )", true},
  {"raw:params", R"(
    int: n = 5;
    bool: t = true;
    float: c = 1.5;
    set of int: S = {1,3};
    set of int: R = 1..5;
    array [1..3] of int: cs = [1, 2, 3];
    array [1..2] of set of int: ss = [{1,2}, 3..5];
    array [1..2] of bool: bs = [true, false];
    array [1..2] of float: fs = [1.5, 2.5];
    array [1..3] of int: big = [1000000000, 2000000000, 3000000000];
    var int: x; var int: y; var int: z; var bool: b; var float: f; var float: g; var set of int: s;
    constraint int_lin_le(cs, [x, y, z], n);
    constraint int_lin_eq(cs, [x, y, z], n);
    constraint int_lin_le(big, [x, y, z], n);
    constraint int_lin_le(big, [z, y, x], n);
    constraint int_le(x, cs[2]);
    constraint int_le(x, big[n]);
    constraint set_in(x, S);
    constraint set_in(y, R);
    constraint set_eq(s, ss[1]);
    constraint bool_eq(b, t);
    constraint bool_eq(b, bs[2]);
    constraint float_lin_le(fs, [f, g], c);
    constraint float_le(f, fs[1]);
    constraint set_in(z, {n, 7});
    constraint array_int_element(x, cs, y);
    constraint array_int_maximum(x, cs);
  )", true},
  {"raw:array_access_param_index", R"(
    int: i = 2;
    array [1..3] of var int: a;
    var int: x;
    constraint int_le(x, a[i]);
    constraint int_le(a[1], a[3]);
  )", true},
  {"raw:search", R"(
    var int: x; var int: y; var bool: b;
    array [1..2] of var int: a;
    solve :: int_search([x, 5, y], input_order, indomain_min, complete) satisfy;
  )", true},
  {"raw:seq_search", R"(
    var int: x; var int: y; var bool: b;
    array [1..2] of var int: a;
    solve :: seq_search([int_search(a, first_fail, indomain_max, complete), bool_search([b], input_order, indomain_min, complete), seq_search([int_search([x], smallest, indomain_split, complete), int_search([y], largest, indomain_median, complete)])]) minimize x;
  )", true},
  {"raw:several_search", R"(
    var int: x; var int: y;
    solve :: int_search([x], input_order, indomain_min, complete) :: int_search([y], input_order, indomain_max, complete) maximize y;
  )", true},
  {"raw:solve_items", "var int: x; var int: y; solve minimize x; solve maximize y; solve satisfy; solve minimize 5;", true},
  {"raw:only_solve", "solve satisfy;", true},
  // Integer constraints.
  {"int_cmp", "constraint int_le(x, y); constraint int_lt(x, 5); constraint int_ge(x, -3); constraint int_gt(5, x); constraint int_eq(x, y); constraint int_ne(x, y);", true},
  {"int_fun", R"(
    constraint int_abs(x, y); constraint int_neg(x, y);
    constraint int_div(x, y, z); constraint int_ediv(x, y, z); constraint int_tdiv(x, y, z); constraint int_cdiv(x, y, z); constraint int_fdiv(x, y, z);
    constraint int_mod(x, y, z); constraint int_emod(x, y, z); constraint int_tmod(x, y, z); constraint int_cmod(x, y, z); constraint int_fmod(x, y, z);
    constraint int_plus(x, y, z); constraint int_minus(x, y, z); constraint int_pow(x, y, z); constraint int_times(x, y, z);
    constraint int_max(x, y, z); constraint int_min(x, y, z);
  )", true},
  {"int_reif", R"(
    constraint int_eq_reif(x, y, a); constraint int_le_reif(x, 5, a); constraint int_lt_reif(x, y, b); constraint int_ne_reif(x, y, c);
    constraint int_eq_reif(x, y, true); constraint int_le_reif(x, y, 1); constraint int_ne_reif(x, y, false);
  )", true},
  {"int_fun_calls", R"(
    constraint int_le(int_plus(x, y), 5);
    constraint int_eq(int_abs(x), int_neg(y));
    constraint int_le(int_plus(int_plus(x, y), int_times(y, z)), int_max(x, int_min(y, z)));
    constraint int_eq(int_div(x, y), int_mod(x, z));
    constraint int_eq(int_ediv(x, y), int_fdiv(x, z));
    constraint int_eq(int_cdiv(x, y), int_tdiv(x, z));
    constraint int_eq(int_minus(x, y), int_pow(x, 2));
    constraint int_le(bool2int(a), int_plus(x, 1));
    constraint int_eq_reif(int_plus(x, y), z, a);
    constraint int_lin_le([1, 2], [x, int_plus(y, z)], 5);
  )", false},
  {"int_fun_calls_flat", R"(
    constraint int_le(int_plus(x, y), 5);
    constraint int_eq(int_abs(x), int_neg(y));
    constraint int_le(int_plus(int_plus(x, y), int_times(y, z)), int_max(x, int_min(y, z)));
    constraint int_eq(int_div(x, y), int_mod(x, z));
    constraint int_eq(int_ediv(x, y), int_fdiv(x, z));
    constraint int_eq(int_cdiv(x, y), int_tdiv(x, z));
    constraint int_eq(int_minus(x, y), int_pow(x, 2));
    constraint int_le(bool2int(a), int_plus(x, 1));
    constraint int_eq_reif(int_plus(x, y), z, a);
    constraint bool_eq(int_le(x, y), int_lt(y, z));
  )", true},
  {"int_lin", R"(
    constraint int_lin_eq([1, 2, 3], [x, y, z], 6);
    constraint int_lin_le([2, 3], [x, y], 5);
    constraint int_lin_ne([-1], [x], 0);
    constraint int_lin_eq_reif([1, 1], [x, y], 2, a);
    constraint int_lin_le_reif([1, -1], [x, y], 0, b);
    constraint int_lin_ne_reif([1, 1], [x, y], 0, true);
    constraint int_lin_le([], [], 0);
    constraint int_lin_le([3000000000, 1], [x, y], 4000000000);
  )", true},
  {"bool_lin", R"(
    constraint bool_lin_eq([1, 2], [a, b], 2);
    constraint bool_lin_le([1, 1, 1], [a, b, c], 1);
    constraint bool_lin_ne([1], [a], 0);
    constraint bool_lin_eq_reif([1, 1], [a, b], 1, c);
    constraint bool_lin_le_reif([1, 1], [a, b], 1, c);
    constraint bool_lin_ne_reif([1, 1], [a, b], 1, c);
  )", true},
  {"float_lin", R"(
    constraint float_lin_eq([1.0, 2.5], [f, g], 6.0);
    constraint float_lin_le([0.1], [f], 0.3);
    constraint float_lin_ne([1.0, -1.0], [f, g], 0.0);
    constraint float_lin_eq_reif([1.0, 1.0], [f, g], 2.0, a);
    constraint float_lin_le_reif([1.0, 1.0], [f, g], 2.0, b);
    constraint float_lin_ne_reif([1.0, 1.0], [f, g], 2.0, c);
  )", true},
  // Elements, minimum and maximum.
  {"element", R"(
    array [1..3] of int: cs = [4, 5, 6];
    array [1..3] of var int: vs;
    array [1..2] of var bool: bvs;
    array [1..2] of var float: fvs;
    array [1..2] of var set of 1..3: svs;
    constraint array_int_element(x, [1, 2, 3], y);
    constraint array_int_element(x, cs, y);
    constraint array_var_int_element(x, vs, y);
    constraint array_var_int_element(x, [y, z, 3], y);
    constraint array_bool_element(x, [true, false], a);
    constraint array_var_bool_element(x, bvs, a);
    constraint array_float_element(x, [1.5, 2.5], f);
    constraint array_var_float_element(x, fvs, f);
    constraint array_set_element(x, [{1,2}, 3..5], s);
    constraint array_var_set_element(x, svs, s);
    constraint array_int_element(x, [], y);
  )", true},
  {"min_max", R"(
    array [1..3] of var int: vs;
    array [1..2] of var float: fvs;
    constraint array_int_minimum(x, [y, z, 4]);
    constraint array_int_maximum(x, vs);
    constraint array_float_minimum(f, [g, h]);
    constraint array_float_maximum(f, fvs);
  )", true},
  // Boolean constraints.
  {"bool", R"(
    constraint bool2int(a, x);
    constraint bool_eq(a, b); constraint bool_le(a, b); constraint bool_lt(a, b); constraint bool_imply(a, b);
    constraint bool_eq_reif(a, b, c); constraint bool_le_reif(a, b, c); constraint bool_lt_reif(a, b, c);
    constraint bool_and(a, b, c); constraint bool_and(a, b, true); constraint bool_or(a, b, c); constraint bool_or(a, b, false);
    constraint bool_not(a, b); constraint bool_not(a);
    constraint bool_xor(a, b); constraint bool_xor(a, b, c);
    constraint nbool_and(a, b, c); constraint nbool_or(a, b); constraint nbool_equiv(a, b, c);
    constraint bool_eq(bool_and(a, b), c);
    constraint bool_eq(bool_eq(a, b), c);
    constraint bool_eq_reif(bool_or(a, b), bool_not(c), true);
    constraint bool_and(bool_and(a, b), c, true);
    constraint bool_lt(a, bool_and(b, c));
    constraint bool_eq(bool_xor(a, b), c);
  )", true},
  {"array_bool", R"(
    array [1..3] of var bool: bs;
    constraint array_bool_and([a, b, c]); constraint array_bool_and([a, b], c); constraint array_bool_and(bs, a);
    constraint array_bool_or([a, b, c]); constraint array_bool_or([a, b], c); constraint array_bool_or(bs);
    constraint array_bool_xor([a, b, c]); constraint array_bool_xor([a, b], c);
    constraint array_bool_and([]);
  )", true},
  {"bool_clause", R"(
    array [1..2] of var bool: bs;
    constraint bool_clause([a, b], [c]);
    constraint bool_clause([], [a, b]);
    constraint bool_clause([a], []);
    constraint bool_clause(bs, [a]);
    constraint bool_clause_reif([a, b], [c], a);
    constraint bool_clause_reif([a], [b, c], true);
  )", true},
  // Set constraints.
  {"set", R"(
    constraint set_card(s, x);
    constraint set_diff(s, t, u); constraint set_intersect(s, t, u); constraint set_union(s, t, u); constraint set_symdiff(s, t, u);
    constraint set_eq(s, t); constraint set_eq_reif(s, t, a);
    constraint set_in(x, s); constraint set_in(x, {1, 3, 4}); constraint set_in(x, 1..5); constraint set_in_reif(x, s, a); constraint set_in_reif(x, {}, true);
    constraint set_ne(s, t); constraint set_ne_reif(s, t, a);
    constraint set_subset(s, t); constraint set_subset_reif(s, t, a); constraint set_superset(s, t);
    constraint set_le(s, t); constraint set_le_reif(s, t, a); constraint set_lt(s, t); constraint set_lt_reif(s, t, a);
    constraint set_eq(s, set_union(t, set_intersect(u, {1, 2})));
    constraint set_eq(set_diff(s, t), set_symdiff(t, u));
    constraint int_eq(set_card(s), x);
  )", true},
  // Float constraints.
  {"float_fun", R"(
    constraint float_abs(f, g); constraint float_neg(f, g);
    constraint float_plus(f, g, h); constraint float_minus(f, g, h); constraint float_times(f, g, h); constraint float_div(f, g, h);
    constraint float_acos(f, g); constraint float_acosh(f, g); constraint float_asin(f, g); constraint float_asinh(f, g);
    constraint float_atan(f, g); constraint float_atanh(f, g); constraint float_cos(f, g); constraint float_cosh(f, g);
    constraint float_sin(f, g); constraint float_sinh(f, g); constraint float_tan(f, g); constraint float_tanh(f, g);
    constraint float_exp(f, g); constraint float_ln(f, g); constraint float_log10(f, g); constraint float_log2(f, g);
    constraint float_sqrt(f, g); constraint float_pow(f, g, h); constraint float_min(f, g, h); constraint float_max(f, g, h);
    constraint int2float(x, f);
  )", true},
  {"float_cmp", R"(
    constraint float_eq(f, g); constraint float_le(f, 1.5); constraint float_ne(f, g); constraint float_lt(f, -2e-3);
    constraint float_eq_reif(f, g, a); constraint float_le_reif(f, g, a); constraint float_ne_reif(f, g, a); constraint float_lt_reif(f, g, true);
    constraint float_in(f, 0.5, 1.5); constraint float_in_reif(f, 0.5, 1.5, a);
    constraint float_le(f, inf); constraint float_le(-inf, f); constraint float_eq(f, 0.1);
  )", true},
  {"float_fun_calls", R"(
    constraint float_le(float_plus(f, g), 1.5);
    constraint float_eq(float_abs(f), float_neg(g));
    constraint float_eq(float_minus(f, float_times(g, h)), float_div(f, g));
    constraint float_eq(float_sin(f), float_cos(g)); constraint float_eq(float_tan(f), float_atan(g));
    constraint float_eq(float_asin(f), float_acos(g)); constraint float_eq(float_sinh(f), float_cosh(g));
    constraint float_eq(float_tanh(f), float_atanh(g)); constraint float_eq(float_asinh(f), float_acosh(g));
    constraint float_eq(float_exp(f), float_ln(g)); constraint float_eq(float_log10(f), float_log2(g));
    constraint float_eq(float_sqrt(f), float_pow(g, 2.0)); constraint float_eq(float_min(f, g), float_max(g, h));
    constraint float_eq(int2float(x), f);
  )", true},
  // Tables.
  {"table_int", R"(
    bool: pos = true;
    array [1..4] of int: tbl = [1, 2, 3, 4];
    constraint turbo_fzn_table_int(true, [x, y], [1, 2, 3, 4]);
    constraint turbo_fzn_table_int(false, [x, y], [1, 2, 3, 4]);
    constraint turbo_fzn_table_int(pos, [x, y], tbl);
    constraint turbo_fzn_table_int(true, [x, y], [1, {2, 3}, true, 4]);
    constraint turbo_fzn_table_int(true, [x], [7]);
    constraint turbo_fzn_table_int(true, [x], []);
  )", true},
  {"short_table", R"(
    constraint turbo_fzn_short_table_int(true, [x, y], [1, 2147483647, 3, 4, {}, 5]);
    constraint turbo_fzn_short_table_int(true, [x, y], [2147483647, 2147483647, 3, 4]);
    constraint turbo_fzn_short_table_set_of_int(true, [s, t], [{1,2}, {2147483647}, {3}, {4,5}]);
  )", true},
  {"compressed_table", R"(
    constraint turbo_fzn_compressed_table_int(true, [x, y], [{1,2}, {}, 3..5, {7}]);
    constraint turbo_fzn_compressed_table_int(true, [x, y], [{}, {}]);
  )", true},
  // Errors (both parsers must fail with the same messages).
  {"err:undeclared_param_in_set", "constraint set_in(x, {p, 7});", false},
  {"err:undeclared_bool_param", "constraint turbo_fzn_table_int(q, [x], [1]);", false},
  {"err:not_a_bool_param", "constraint turbo_fzn_table_int(1, [x], [1]);", false},
  {"err:table_bool", "constraint turbo_fzn_table_bool(true, [a, b], [true, false]);", false},
  {"err:table_arity", "constraint turbo_fzn_table_int([x], [1]);", false},
  {"err:table_size", "constraint turbo_fzn_table_int(true, [x, y], [1, 2, 3]);", false},
  {"err:table_cell", "constraint turbo_fzn_table_int(true, [x], [z]);", false},
  {"err:compressed_table_cell", "constraint turbo_fzn_compressed_table_int(true, [x], [1]);", false},
  {"err:arity_binary", "constraint int_le(x);", false},
  {"err:arity_binary_fun_eq", "constraint int_plus(x, y);", false},
  {"err:arity_unary_fun_eq", "constraint int_abs(x);", false},
  {"err:arity_unary_fun", "constraint bool_not(a, b, c, a);", false},
  {"err:arity_bool2int", "constraint bool2int(a);", false},
  {"err:arity_int2float", "constraint int2float(x, f, g);", false},
  {"err:arity_bool_lt", "constraint bool_lt(a);", false},
  {"err:arity_bool_lt_reif", "constraint bool_lt_reif(a, b);", false},
  {"err:arity_log", "constraint float_log10(f);", false},
  {"err:arity_min", "constraint array_int_minimum(x);", false},
  {"err:arity_element", "constraint array_int_element(x, [1, 2]);", false},
  {"err:arity_lin", "constraint int_lin_le([1], [x]);", false},
  {"err:arity_array_bool", "constraint array_bool_and([a], b, c);", false},
  {"err:arity_clause", "constraint bool_clause([a]);", false},
  {"err:lin_sizes", "constraint int_lin_le([1, 2], [x], 5);", false},
  {"err:unknown_array", "constraint int_lin_le(cs, [x], 5);", false},
  {"err:not_an_array", "constraint int_lin_le(5, [x], 5);", false},
  {"err:unknown_array_min", "constraint array_int_minimum(x, vs);", false},
  {"err:unknown_array_element", "constraint array_int_element(x, vs, y);", false},
  {"err:unknown_array_bool", "constraint array_bool_or(bs);", false},
  {"err:unknown_array_clause", "constraint bool_clause([a], bs);", false},
  {"err:fun_call_array", "constraint array_bool_or(bool_and(a, b));", false},
  {"err:unknown_predicate", "constraint foo(x, y);", false},
  {"err:unknown_function", "constraint int_le(foo(x), 5);", false},
  {"err:unknown_nested_function", "constraint int_le(int_plus(x, foo(y)), 5);", false},
  {"err:duplicate_param", "int: n = 1; int: n = 2;", false},
  {"err:duplicate_param_array", "int: n = 1; array [1..2] of int: n = [1, 2];", false},
  {"err:access_index", "array [1..2] of var int: v; constraint int_le(v[x], 5);", false},
  {"err:access_index_param", "bool: p = true; array [1..2] of var int: v; constraint int_le(v[p], 5);", false},
  {"err:set_mixed", "var {1.5, 2}: w;", false},
  {"err:var_type_value", "var x..y: w;", false},
  {"err:var_type_value_int", "array [1..2] of var x..y: w;", false},
  {"err:syntax_missing_semicolon", "constraint int_le(x, y)", false},
  {"err:syntax_garbage", "constraint int_le(x, y); @", false},
  {"err:after_success", "constraint int_le(x, y); constraint foo(x);", false},
  {"err:silent_then_error", "constraint int_le(int_plus(x, y), z); constraint int_le(x);", false},
};

/** Every predicate and function of `FlatZincParser`, and the errors, give the same result with `FlatZincArenaParser`. */
TEST(FlatZincArenaParser, SameAsTFormulaParserOnModels) {
  for(const auto& model : models) {
    SCOPED_TRACE(model.name);
    std::string input = model.name.starts_with("raw:") ? model.input : decls + model.input;
    EXPECT_EQ(check_same(input), model.success);
  }
}

/** The roots of an arena, as a vector. */
std::vector<Ref> roots_of(const Arena& arena) {
  auto rs = arena.roots();
  return std::vector<Ref>(rs.begin(), rs.end());
}

TEST(FlatZincArenaParser, LinearConstraint) {
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var int: x; var int: y; constraint int_lin_le([2,3],[x,y],5);", arena));
  auto roots = roots_of(arena);
  ASSERT_EQ(roots.size(), 3);
  Ref x = Ref::var(SymID("x"));
  Ref y = Ref::var(SymID("y"));
  EXPECT_TRUE(arena.is_exists(roots[0]));
  EXPECT_EQ(arena.exists_var(roots[0]), SymID("x"));
  EXPECT_TRUE(arena.exists_sort(roots[0]).is_int());
  EXPECT_EQ(arena.exists_var(roots[1]), SymID("y"));
  Arena expected_arena;
  Ref sum = expected_arena.make(ZADD, {
    expected_arena.make(ZMUL, {expected_arena.make_int(2), x}),
    expected_arena.make(ZMUL, {expected_arena.make_int(3), y})});
  Ref expected = expected_arena.make(ZLEQ, {sum, expected_arena.make_int(5)});
  EXPECT_TRUE(arena.equal(roots[2], expected_arena, expected));
}

TEST(FlatZincArenaParser, VariableWithDomain) {
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var 1..10: x; var set of 1..5: s;", arena));
  auto roots = roots_of(arena);
  ASSERT_EQ(roots.size(), 4);
  Arena e;
  Ref x = Ref::var(SymID("x"));
  Ref s = Ref::var(SymID("s"));
  EXPECT_TRUE(arena.equal(roots[0], e, e.make_exists(SymID("x"), Sort<standard_allocator>(Sort<standard_allocator>::Int))));
  EXPECT_TRUE(arena.equal(roots[1], e, e.make(IN, {x, e.make_set({e.make_int(1), e.make_int(10)})})));
  EXPECT_TRUE(arena.equal(roots[2], e, e.make_exists(SymID("s"), Sort<standard_allocator>(Sort<standard_allocator>::Set, Sort<standard_allocator>(Sort<standard_allocator>::Int)))));
  Ref empty = e.make_set(battery::span<const Ref>());
  Ref sub = e.make_set({e.make_int(1), e.make_int(5)});
  EXPECT_TRUE(arena.equal(roots[3], e, e.make(IN, {s, e.make_set({empty, sub})})));
}

TEST(FlatZincArenaParser, SearchAnnotation) {
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var int: x; var int: y; solve :: int_search([x, 3, y], first_fail, indomain_min, complete) minimize x;", arena));
  auto roots = roots_of(arena);
  ASSERT_EQ(roots.size(), 4);
  Arena e;
  Ref x = Ref::var(SymID("x"));
  Ref y = Ref::var(SymID("y"));
  Ref none = e.make(SymID("first_fail"), battery::span<const Ref>(), false);
  Ref val = e.make(SymID("indomain_min"), battery::span<const Ref>(), false);
  EXPECT_TRUE(arena.equal(roots[2], e, e.make(SymID("search"), {none, val, x, y}, false)));
  EXPECT_TRUE(arena.equal(roots[3], e, e.make(MINIMIZE, {x})));
}

/** `FlatZincParser` reads past the end of the table on basic tables, so they are only checked here. */
TEST(FlatZincArenaParser, BasicTable) {
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var int: x; var int: y; constraint turbo_fzn_basic_table_int(true, [x, y], [1, 5, 2147483647, 3, 4, 4, 0, 2147483647]);", arena));
  auto roots = roots_of(arena);
  ASSERT_EQ(roots.size(), 3);
  Arena e;
  Ref x = Ref::var(SymID("x"));
  Ref y = Ref::var(SymID("y"));
  Ref row1 = e.make(AND, {e.make(ZGEQ, {x, e.make_int(1)}), e.make(ZLEQ, {x, e.make_int(5)}), e.make(ZLEQ, {y, e.make_int(3)})});
  Ref row2 = e.make(AND, {e.make(ZGEQ, {x, e.make_int(4)}), e.make(ZLEQ, {x, e.make_int(4)}), e.make(ZGEQ, {y, e.make_int(0)})});
  EXPECT_TRUE(arena.equal(roots[2], e, e.make(OR, {row1, row2})));

  Arena arena2;
  ASSERT_TRUE(parse_flatzinc_str("var set of int: s; constraint turbo_fzn_basic_table_set_of_int(true, [s], [{1}, {1,2,3}, {2147483647}, {5}]);", arena2));
  roots = roots_of(arena2);
  ASSERT_EQ(roots.size(), 2);
  Arena e2;
  Ref s = Ref::var(SymID("s"));
  Ref one = e2.make_set({e2.make_int(1), e2.make_int(1)});
  Ref upto3 = e2.make_set({e2.make_int(1), e2.make_int(3)});
  Ref five = e2.make_set({e2.make_int(5), e2.make_int(5)});
  Ref r1 = e2.make(AND, {e2.make(SUPSETEQ, {s, one}), e2.make(SUBSETEQ, {s, upto3})});
  Ref r2 = e2.make(SUBSETEQ, {s, five});
  EXPECT_TRUE(arena2.equal(roots[1], e2, e2.make(OR, {r1, r2})));
}

/** A parameter is a single term of the arena, shared by all the constraints using it. */
TEST(FlatZincArenaParser, ParametersAreShared) {
  std::string model = R"(
    array [1..3] of int: c = [1000000000, 2000000000, 3000000000];
    var int: x; var int: y; var int: z;
    constraint int_lin_le(c, [x, y, z], 5);
  )";
  std::string second = "constraint int_lin_le(c, [z, y, x], 5);";
  Arena once;
  ASSERT_TRUE(parse_flatzinc_str(model, once));
  Arena twice;
  ASSERT_TRUE(parse_flatzinc_str(model + second, twice));
  auto roots = roots_of(twice);
  ASSERT_EQ(roots.size(), 5);
  // The coefficients are the same nodes in both constraints.
  Ref sum1 = twice.child(roots[3], 0);
  Ref sum2 = twice.child(roots[4], 0);
  for(int i = 0; i < 3; ++i) {
    Ref coef = twice.child(twice.child(sum1, i), 0);
    EXPECT_TRUE(coef.is_node());
    EXPECT_EQ(coef, twice.child(twice.child(sum2, i), 0));
  }
  // The second constraint only adds its own nodes: ZLEQ (2+2 words), ZADD (2+3 words) and three ZMUL (3 * (2+2) words); a copy of the coefficients would add 3 * 4 words.
  size_t constraint_bytes = (4 + 5 + 3 * 4) * sizeof(Ref);
  EXPECT_EQ(twice.bytes() - once.bytes(), constraint_bytes);
  // The formula is the same as with copies of the coefficients.
  auto old = parse_flatzinc_str<standard_allocator>(model + second);
  ASSERT_TRUE(old);
  EXPECT_TRUE(to_tformula(twice) == as_roots(*old));
}

/** A parameter array of floats used by a linear and an element constraint is shared too. */
TEST(FlatZincArenaParser, ParameterArrayShared) {
  std::string model = R"(
    array [1..2] of float: fs = [1.5, 2.5];
    var float: f; var float: g; var int: i;
    constraint float_lin_le(fs, [f, g], 3.0);
    constraint array_float_element(i, fs, f);
  )";
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str(model, arena));
  auto roots = roots_of(arena);
  ASSERT_EQ(roots.size(), 6);
  // RLEQ(RADD(RMUL(1.5, f), RMUL(2.5, g)), 3.0)
  Ref coef1 = arena.child(arena.child(arena.child(roots[3], 0), 0), 0);
  EXPECT_TRUE(arena.is_real(coef1));
  // AND(IMPLY(ZEQ(i, 1), REQ(1.5, f)), IMPLY(ZEQ(i, 2), REQ(2.5, f))), split into two roots.
  ASSERT_TRUE(arena.is_app_of(roots[4], IMPLY));
  EXPECT_EQ(arena.child(arena.child(roots[4], 1), 0), coef1);
}

TEST(FlatZincArenaParser, OutputAndAbstractTypes) {
  Arena arena;
  Output output(standard_allocator{});
  AbstractTypes types;
  ASSERT_TRUE(parse_flatzinc_str("var 1..3: x :: output_var :: abstract(1); array [1..4] of var int: a :: output_array([1..2, 1..2]);", arena, output, types));
  EXPECT_EQ(to_string(output), "x=x;\na=array2d(1..2,1..2,[a[1],a[2],a[3],a[4]]);\n");
  EXPECT_EQ(types.size(), 1);
  EXPECT_EQ(types.at(SymID("x")), 1);
}

TEST(FlatZincArenaParser, Errors) {
  Arena arena;
  testing::internal::CaptureStderr();
  EXPECT_FALSE(parse_flatzinc_str("var int: x; constraint int_le(x);", arena));
  EXPECT_FALSE(parse_flatzinc_str("constraint set_in(x, {p});", arena));
  EXPECT_FALSE(parse_flatzinc_str("constraint foo(x);", arena));
  EXPECT_FALSE(parse_flatzinc("this-file-does-not-exist.fzn", arena));
  std::string err = testing::internal::GetCapturedStderr();
  EXPECT_NE(err.find("expects `2` parameters"), std::string::npos);
  EXPECT_NE(err.find("Undeclared parameter `p`"), std::string::npos);
  EXPECT_NE(err.find("Unknown predicate `foo`"), std::string::npos);
  EXPECT_NE(err.find("does not exists"), std::string::npos);
}

/** The statements are added to the roots already in the arena. */
TEST(FlatZincArenaParser, AppendToRoots) {
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var int: x;", arena));
  ASSERT_TRUE(parse_flatzinc_str("constraint int_le(x, 5); constraint true;", arena));
  auto roots = roots_of(arena);
  ASSERT_EQ(roots.size(), 2);
  EXPECT_TRUE(arena.is_exists(roots[0]));
  EXPECT_TRUE(arena.is_app_of(roots[1], ZLEQ));
}
