// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include "battery/allocator.hpp"
#include "lala/XCSP3_parser.hpp"
#include "golden.hpp"

using namespace lala;
namespace fs = std::filesystem;

using Alloc = battery::standard_allocator;
using Arena = FormulaArena<Alloc>;
using Output = SolverOutput<Alloc>;
using SortT = Sort<Alloc>;

namespace {
  fs::path lattice_land() {
    return fs::current_path() / ".." / ".." / "..";
  }

  std::string write_tmp(const std::string& name, const std::string& content) {
    fs::path p = fs::temp_directory_path() / name;
    std::ofstream(p) << content;
    return p.string();
  }

  /** `SolverOutput` has no accessor: we record the output variables through `print_solution`, and its printing. */
  struct OutputRecorder {
    std::vector<std::string>* names;
    template <class B, class Env>
    void print_variable(SymID x, const Env&, const B&) const {
      names->push_back(x.str());
      printf("<%s>", x.data());
    }
  };

  std::string describe(const Output& output) {
    std::vector<std::string> names;
    testing::internal::CaptureStdout();
    output.print_solution(0, 0, OutputRecorder{&names});
    std::string printed = testing::internal::GetCapturedStdout();
    std::string res;
    for(const auto& n : names) {
      res += n + ";";
    }
    return res + "|" + printed;
  }

  struct Outcome {
    bool threw = false;
    std::string error;
  };

  template <class Parse>
  Outcome run(Parse&& parse) {
    Outcome o;
    try {
      parse();
    }
    catch(const std::exception& e) {
      o.threw = true;
      o.error = e.what();
    }
    catch(...) {
      o.threw = true;
      o.error = "<unknown exception>";
    }
    return o;
  }

  /** The result of the parser on `file` with the decomposition `d`.
   * In full, it is a text giving the error (if any), the formula and the output.
   * Otherwise, it is a line where the texts are replaced by their digest, with the number of roots and the size of the arena. */
  std::string parse_result(const std::string& file, TableDecomposition d, bool full) {
    Arena arena;
    Output output(Alloc{}, OutputType::XCSP);
    bool ok = false;
    Outcome o = run([&]() { ok = parse_xcsp3(file, arena, output, d); });
    bool parsed = !o.threw && ok;
    std::string formula = parsed ? golden::captured_stdout([&]{ arena.print(); }) : "";
    std::string out = parsed ? describe(output) : "";
    if(full) {
      return std::string("parsed: ") + (parsed ? "yes" : "no")
        + "\nerror: " + o.error
        + "\nformula:\n" + formula
        + "\noutput: " + out;
    }
    return std::string("parsed=") + (parsed ? "yes" : "no")
      + " roots=" + std::to_string(parsed ? arena.roots().size() : 0)
      + " bytes=" + std::to_string(parsed ? arena.bytes() : 0)
      + " formula=" + golden::digest(formula)
      + " output=" + golden::digest(out)
      + " error=" + golden::digest(o.error);
  }

  /** The results of the inline instances of the tests below, in full. */
  golden::Golden& models_golden() {
    static golden::Golden g("xcsp3_models.txt");
    return g;
  }

  /** Check the results of the files against `golden_file`, as digests (keyed by their path relative to the directory `lattice-land`).
   * The files that are not in the golden file are only parsed (unless the golden file is regenerated). */
  void check_files_golden(const std::string& golden_file, const std::vector<std::string>& files) {
    golden::Golden expected(golden_file);
    bool update = std::getenv("LALA_UPDATE_GOLDEN") != nullptr;
    size_t checked = 0;
    for(const auto& file : files) {
      std::string key = fs::path(file).lexically_relative(lattice_land()).string();
      SCOPED_TRACE(key);
      std::string result = parse_result(file, TableDecomposition::ELEMENTS, false);
      if(update || expected.contains(key)) {
        expected.check(key, result);
        ++checked;
      }
    }
    printf("[ INFO     ] %zu files checked against %s, %zu not in it.\n", checked, golden_file.c_str(), files.size() - checked);
  }

  /** The name of the decomposition `d`, in the keys of the golden files. */
  std::string name_of(TableDecomposition d) {
    switch(d) {
      case TableDecomposition::ELEMENTS: return "elements";
      case TableDecomposition::TABLE_PREDICATE: return "table_predicate";
      case TableDecomposition::DISJUNCTIVE: return "disjunctive";
    }
    return "?";
  }

  /** The results of the instance `xml`, with the three decompositions of tables, are the ones pinned in `tests/golden/xcsp3_models.txt`.
   * `parses` tells whether the instance is supported, so that a test does not silently become a test of an error. */
  void expect_same_str(const std::string& name, const std::string& xml, bool parses = true) {
    std::string file = write_tmp("lala_xcsp3_arena_" + name + ".xml", xml);
    for(auto d : {TableDecomposition::ELEMENTS, TableDecomposition::TABLE_PREDICATE, TableDecomposition::DISJUNCTIVE}) {
      models_golden().check(name + " / " + name_of(d), parse_result(file, d, true));
    }
    // The string variant gives the same formula as the file variant.
    Arena a1, a2;
    Outcome o1 = run([&]() { parse_xcsp3(file, a1); });
    Outcome o2 = run([&]() { parse_xcsp3_str(xml, a2); });
    EXPECT_EQ(o1.threw, o2.threw) << name;
    EXPECT_EQ(o1.error, o2.error) << name;
    if(!o1.threw && !o2.threw) {
      ASSERT_EQ(a1.roots().size(), a2.roots().size()) << name;
      for(size_t i = 0; i < a1.roots().size(); ++i) {
        EXPECT_TRUE(a1.equal(a1.roots()[i], a2, a2.roots()[i])) << name << ": root " << i;
      }
    }
    EXPECT_EQ(o2.threw, !parses) << name << ": " << o2.error;
  }

  /** The error of the arena parser on `xml` (empty if it succeeds). */
  std::string error_of(const std::string& xml) {
    Arena a;
    return run([&]() { parse_xcsp3_str(xml, a); }).error;
  }

  std::string instance(const std::string& variables, const std::string& constraints, const std::string& objectives = "") {
    return "<instance format=\"XCSP3\" type=\"" + std::string(objectives.empty() ? "CSP" : "COP") + "\">\n"
      "<variables>\n" + variables + "\n</variables>\n"
      "<constraints>\n" + constraints + "\n</constraints>\n"
      + (objectives.empty() ? "" : "<objectives>\n" + objectives + "\n</objectives>\n")
      + "</instance>\n";
  }

  const std::string XYZ =
    "<var id=\"x\"> 0..10 </var>\n"
    "<var id=\"y\"> -5..5 </var>\n"
    "<var id=\"z\"> 1 3 4 5 9 </var>\n"
    "<array id=\"a\" size=\"[4]\"> 0..6 </array>\n";

  /** The XCSP3 files of `dir` (recursively if `recursive`) with at most `max_bytes` bytes, sorted. */
  std::vector<std::string> xml_files(const fs::path& dir, bool recursive, uintmax_t max_bytes = UINTMAX_MAX) {
    std::vector<std::string> files;
    if(!fs::exists(dir)) {
      return files;
    }
    auto add = [&](const fs::directory_entry& entry) {
      if(entry.is_regular_file() && entry.path().extension() == ".xml" && entry.file_size() <= max_bytes) {
        files.push_back(entry.path().string());
      }
    };
    if(recursive) {
      for(const auto& entry : fs::recursive_directory_iterator(dir)) { add(entry); }
    }
    else {
      for(const auto& entry : fs::directory_iterator(dir)) { add(entry); }
    }
    std::sort(files.begin(), files.end());
    return files;
  }
}

/* --- Golden tests on the instances of turbo, XCSP3-CPP-Parser and the competitions --- */

/** The results on the instances of turbo and XCSP3-CPP-Parser are pinned in `tests/golden/xcsp3_instances.txt`. */
TEST(XCSP3ArenaParser, GoldenInstances) {
  fs::path must_pass = lattice_land() / "turbo" / "benchmarks" / "test-must-pass" / "xcsp3";
  if(!fs::exists(must_pass)) {
    GTEST_SKIP() << "turbo's instances not found";
  }
  std::vector<std::string> files = xml_files(must_pass, false);
  EXPECT_GT(files.size(), 50);
  for(const auto& f : xml_files(lattice_land() / "turbo", false)) { files.push_back(f); }
  for(const auto& f : xml_files(lattice_land() / "XCSP3-CPP-Parser" / "instances", false)) { files.push_back(f); }
  for(const auto& f : xml_files(lattice_land() / "XCSP3-CPP-Parser" / "samples", false)) { files.push_back(f); }
  check_files_golden("xcsp3_instances.txt", files);
}

/** The results on the instances of the XCSP3 competitions in turbo (`benchmarks/xcsp3-challenge`, the uncompressed `.xml` files) up to 8KB are pinned in `tests/golden/xcsp3_competition.txt`.
 * The size of a file is a poor estimate of the size of its formula (e.g., a 80KB instance with a group of large tables takes several GB), so the limit is small. */
TEST(XCSP3ArenaParser, GoldenCompetitionInstances) {
  fs::path dir = lattice_land() / "turbo" / "benchmarks" / "xcsp3-challenge";
  if(!fs::exists(dir)) {
    GTEST_SKIP() << "turbo's competition instances not found";
  }
  check_files_golden("xcsp3_competition.txt", xml_files(dir, true, 8000));
}

/* --- Small instances, one per family of callbacks --- */

TEST(XCSP3ArenaParser, Variables) {
  expect_same_str("variables", instance(
    "<var id=\"x\"> 0..10 </var>\n"
    "<var id=\"y\"> -3 -1 0 1 2 7 8 10 </var>\n"
    "<var id=\"z\"> 5 </var>\n"
    "<var id=\"w\"> -2000000000..2000000000 </var>\n"
    "<array id=\"m\" size=\"[2][3]\"> 0..4 </array>\n"
    "<array id=\"b\" size=\"[3]\"> 0 1 </array>\n"
    "<var id=\"v\" as=\"x\"/>\n",
    "<intension> le(x,y) </intension>"));
}

TEST(XCSP3ArenaParser, IntensionArithmetic) {
  expect_same_str("intension_arith", instance(XYZ,
    "<intension> eq(add(x,mul(y,2)),z) </intension>\n"
    "<intension> le(sub(x,y),abs(z)) </intension>\n"
    "<intension> ne(neg(x),sqr(y)) </intension>\n"
    "<intension> eq(pow(x,2),add(y,z,a[0],add(a[1],a[2]))) </intension>\n"
    "<intension> eq(div(x,3),mod(y,4)) </intension>\n"
    "<intension> lt(min(x,y,z),max(a[0],mul(a[1],mul(a[2],3)))) </intension>\n"
    "<intension> gt(add(x,1000000000),5) </intension>\n"
    "<intension> ge(x,-700000000) </intension>"));
}

TEST(XCSP3ArenaParser, IntensionLogical) {
  expect_same_str("intension_logic", instance(XYZ,
    "<intension> or(eq(x,y),lt(z,3)) </intension>\n"
    "<intension> and(or(eq(x,1),eq(y,2)),and(ne(z,4),and(ge(x,0),le(y,9)))) </intension>\n"
    "<intension> not(eq(x,y)) </intension>\n"
    "<intension> xor(eq(x,1),xor(eq(y,2),eq(z,3))) </intension>\n"
    "<intension> iff(eq(x,1),iff(eq(y,2),eq(z,3))) </intension>\n"
    "<intension> imp(eq(x,1),eq(y,2)) </intension>\n"
    "<intension> eq(if(lt(x,y),x,y),z) </intension>\n"
    "<intension> eq(if(lt(x,y),eq(x,1),z),1) </intension>\n"
    "<intension> eq(add(eq(x,y),lt(y,z),a[0]),2) </intension>\n"
    "<intension> or(x,a[1]) </intension>\n"
    "<intension> eq(eq(x,y),lt(y,z)) </intension>\n"
    "<intension> in(x,set(1,3,5)) </intension>\n"
    "<intension> and(eq(x,1),eq(y,2)) </intension>"));
}

TEST(XCSP3ArenaParser, IntensionComparisonsAndPrimitives) {
  // The library recognizes the primitives `x op k` and `x + k op y`.
  expect_same_str("intension_prim", instance(XYZ,
    "<intension> lt(x,5) </intension>\n"
    "<intension> le(3,y) </intension>\n"
    "<intension> gt(x,y) </intension>\n"
    "<intension> ge(add(x,3),y) </intension>\n"
    "<intension> eq(x,add(y,-4)) </intension>\n"
    "<intension> ne(sub(x,2),z) </intension>\n"
    "<intension> eq(x,y) </intension>\n"
    "<intension> ne(x,7) </intension>"));
}

TEST(XCSP3ArenaParser, IntensionGroup) {
  expect_same_str("intension_group", instance(XYZ,
    "<group>\n"
    "  <intension> le(add(%0,%1),%2) </intension>\n"
    "  <args> x y z </args>\n"
    "  <args> a[0] a[1] a[2] </args>\n"
    "</group>\n"
    "<block>\n"
    "  <intension> ne(x,a[3]) </intension>\n"
    "</block>"));
}

TEST(XCSP3ArenaParser, Extension) {
  std::string vars = "<var id=\"x\"> 0..3 </var>\n<var id=\"y\"> 0..3 </var>\n<var id=\"z\"> -2..3 </var>\n<array id=\"a\" size=\"[3]\"> 0..2 </array>\n";
  expect_same_str("ext_support", instance(vars,
    "<extension> <list> x y z </list> <supports> (0,1,2)(1,0,-2)(3,3,3) </supports> </extension>"));
  expect_same_str("ext_conflict", instance(vars,
    "<extension> <list> x y z </list> <conflicts> (0,1,2)(1,0,-2) </conflicts> </extension>"));
  expect_same_str("ext_short", instance(vars,
    "<extension> <list> x y z </list> <supports> (0,*,2)(*,*,1)(3,3,*) </supports> </extension>\n"
    "<extension> <list> a[0] a[1] </list> <conflicts> (0,*)(*,2) </conflicts> </extension>"));
  expect_same_str("ext_single", instance(vars,
    "<extension> <list> x y </list> <supports> (1,2) </supports> </extension>\n"
    "<extension> <list> x z </list> <conflicts> (1,2) </conflicts> </extension>\n"
    "<extension> <list> x y </list> <conflicts> (*,*) </conflicts> </extension>"));
  expect_same_str("ext_empty", instance(vars,
    "<extension> <list> x y </list> <supports> </supports> </extension>\n"
    "<extension> <list> x z </list> <conflicts> </conflicts> </extension>"));
  expect_same_str("ext_unary", instance(vars,
    "<extension> <list> x </list> <supports> 0 2 3 </supports> </extension>\n"
    "<extension> <list> y </list> <conflicts> 1 2 </conflicts> </extension>\n"
    "<extension> <list> z </list> <supports> 1 </supports> </extension>\n"
    "<extension> <list> a[0] </list> <conflicts> 1 </conflicts> </extension>"));
  expect_same_str("ext_group", instance(vars,
    "<group>\n"
    "  <extension> <list> %0 %1 </list> <supports> (0,1)(1,0)(2,*) </supports> </extension>\n"
    "  <args> x y </args> <args> y z </args> <args> a[0] a[1] </args>\n"
    "</group>\n"
    "<group>\n"
    "  <extension> <list> %0 </list> <conflicts> 0 2 </conflicts> </extension>\n"
    "  <args> x </args> <args> a[2] </args>\n"
    "</group>"));
  // When the variables have the same domains, the library gives the table once, then calls `buildConstraintExtensionAs`.
  expect_same_str("ext_group_as", instance(vars,
    "<group>\n"
    "  <extension> <list> %0 %1 </list> <supports> (0,1)(1,0)(2,*) </supports> </extension>\n"
    "  <args> x y </args> <args> y x </args>\n"
    "</group>\n"
    "<group>\n"
    "  <extension> <list> %0 </list> <conflicts> 0 2 </conflicts> </extension>\n"
    "  <args> x </args> <args> y </args>\n"
    "</group>\n"
    "<group>\n"
    "  <extension> <list> %0 %1 </list> <conflicts> (0,1)(2,2) </conflicts> </extension>\n"
    "  <args> a[0] a[1] </args> <args> a[1] a[2] </args>\n"
    "</group>"));
}

TEST(XCSP3ArenaParser, Sum) {
  std::string vars = "<var id=\"x\"> 0..3 </var>\n<var id=\"y\"> 0..3 </var>\n<var id=\"z\"> -2..3 </var>\n<var id=\"c\"> 1..2 </var>\n<var id=\"d\"> 1..2 </var>\n";
  expect_same_str("sum", instance(vars,
    "<sum> <list> x y z </list> <condition> (le,5) </condition> </sum>\n"
    "<sum> <list> x y z </list> <coeffs> 2 -3 4 </coeffs> <condition> (ge,-1) </condition> </sum>\n"
    "<sum> <list> x y </list> <coeffs> c d </coeffs> <condition> (eq,z) </condition> </sum>\n"
    "<sum> <list> x z </list> <condition> (ne,y) </condition> </sum>\n"
    "<sum> <list> x y </list> <coeffs> 1 1 </coeffs> <condition> (lt,7) </condition> </sum>\n"
    "<sum> <list> x y z </list> <coeffs> 1 2 3 </coeffs> <condition> (gt,0) </condition> </sum>"));
  expect_same_str("sum_interval", instance(vars,
    "<sum> <list> x y z </list> <condition> (in,1..5) </condition> </sum>"), false);
  expect_same_str("sum_notin", instance(vars,
    "<sum> <list> x y z </list> <coeffs> 1 2 3 </coeffs> <condition> (notin,1..5) </condition> </sum>"), false);
  expect_same_str("sum_expr", instance(vars,
    "<sum> <list> mul(x,y) z </list> <condition> (le,5) </condition> </sum>"), false);
}

TEST(XCSP3ArenaParser, Element) {
  std::string vars = "<array id=\"x\" size=\"[4]\"> 0..9 </array>\n<var id=\"i\"> 0..6 </var>\n<var id=\"j\"> 0..3 </var>\n<var id=\"v\"> 0..9 </var>\n";
  expect_same_str("element_member", instance(vars,
    "<element> <list> x[] </list> <value> 4 </value> </element>\n"
    "<element> <list> x[0] x[2] </list> <value> v </value> </element>"));
  expect_same_str("element_index", instance(vars,
    "<element> <list> x[] </list> <index> i </index> <value> v </value> </element>\n"
    "<element> <list startIndex=\"1\"> x[] </list> <index> i </index> <value> 3 </value> </element>\n"
    "<element> <list> x[] </list> <index rank=\"first\"> i </index> <value> v </value> </element>\n"
    "<element> <list startIndex=\"2\"> x[] </list> <index rank=\"last\"> j </index> <value> 5 </value> </element>"));
  expect_same_str("element_constants", instance(vars,
    "<element> <list> 4 8 1 3 </list> <index> i </index> <value> v </value> </element>\n"
    "<element> <list startIndex=\"1\"> 4 8 1 3 </list> <index rank=\"last\"> j </index> <value> v </value> </element>"));
  expect_same_str("element_condition", instance(vars,
    "<element> <list startIndex=\"1\"> x[] </list> <index> i </index> <condition> (gt,6) </condition> </element>\n"
    "<element> <list> x[] </list> <index> j </index> <condition> (ne,v) </condition> </element>"));
  expect_same_str("element_condition_in", instance(vars,
    "<element> <list> x[] </list> <index> j </index> <condition> (in,2..4) </condition> </element>"), false);
  expect_same_str("element_condition_notin", instance(vars,
    "<element> <list> x[] </list> <index> j </index> <condition> (notin,2..4) </condition> </element>"), false);
  // The operator and the operand are both unsupported: the error is the one of the operand, as in `XCSP3_turbo_callbacks`.
  expect_same_str("element_condition_notin_set", instance(vars,
    "<element> <list> x[] </list> <index> j </index> <condition> (notin,{2,4}) </condition> </element>"), false);
  expect_same_str("element_condition_in_set", instance(vars,
    "<element> <list> x[] </list> <index> j </index> <condition> (in,{2,4}) </condition> </element>"), false);
  expect_same_str("element_matrix", instance(vars,
    "<element> <matrix> (1,2,3)(4,5,6) </matrix> <index> i j </index> <value> v </value> </element>\n"
    "<element> <matrix startRowIndex=\"1\" startColIndex=\"2\"> (1,2)(3,4)(5,6) </matrix> <index> j i </index> <value> v </value> </element>"));
}

TEST(XCSP3ArenaParser, AllDifferent) {
  expect_same_str("alldiff", instance(XYZ,
    "<allDifferent> x y z </allDifferent>\n"
    "<allDifferent> <list> a[] </list> </allDifferent>\n"
    "<allDifferent> x a[0] </allDifferent>"));
  expect_same_str("alldiff_except", instance(XYZ,
    "<allDifferent> <list> a[] </list> <except> 0 </except> </allDifferent>"), false);
}

TEST(XCSP3ArenaParser, Cumulative) {
  std::string vars = "<var id=\"s0\"> 0..3 </var>\n<var id=\"s1\"> 0..3 </var>\n<var id=\"s2\"> 0..3 </var>\n<var id=\"cap\"> 0..5 </var>\n";
  expect_same_str("cumulative", instance(vars,
    "<cumulative> <origins> s0 s1 s2 </origins> <lengths> 2 0 1 </lengths> <heights> 2 1 2 </heights> <condition> (le,cap) </condition> </cumulative>\n"
    "<cumulative> <origins> s0 s1 s2 </origins> <lengths> 2 2 1 </lengths> <heights> 2 1 2 </heights> <condition> (lt,4) </condition> </cumulative>"));
  expect_same_str("cumulative_ge", instance(vars,
    "<cumulative> <origins> s0 s1 s2 </origins> <lengths> 2 2 1 </lengths> <heights> 2 1 2 </heights> <condition> (ge,1) </condition> </cumulative>"), false);
}

TEST(XCSP3ArenaParser, MinimumMaximum) {
  expect_same_str("minimum", instance(XYZ,
    "<minimum> <list> x y z </list> <condition> (eq,a[0]) </condition> </minimum>"), false);
  expect_same_str("maximum", instance(XYZ,
    "<maximum> <list> x y z </list> <condition> (le,5) </condition> </maximum>"), false);
  expect_same_str("min_max_intension", instance(XYZ,
    "<intension> eq(max(x,y,z),a[0]) </intension>\n<intension> eq(min(x,y),a[1]) </intension>"));
}

TEST(XCSP3ArenaParser, Objectives) {
  std::string vars = "<var id=\"x\"> 0..4 </var>\n<var id=\"y\"> -4..4 </var>\n<array id=\"a\" size=\"[3]\"> 0..2 </array>\n";
  std::string cons = "<intension> ge(add(x,y),3) </intension>";
  expect_same_str("obj_min_var", instance(vars, cons, "<minimize> x </minimize>"));
  expect_same_str("obj_max_var", instance(vars, cons, "<maximize> y </maximize>"));
  expect_same_str("obj_min_sum", instance(vars, cons, "<minimize type=\"sum\"> <list> x y a[] </list> <coeffs> 2 -1 3 1 1 </coeffs> </minimize>"));
  expect_same_str("obj_max_sum", instance(vars, cons, "<maximize type=\"sum\"> <list> x y </list> </maximize>"));
  expect_same_str("obj_max_sum_coeffs", instance(vars, cons, "<maximize type=\"sum\"> <list> x a[1] </list> <coeffs> 4 5 </coeffs> </maximize>"));
  expect_same_str("obj_min_sum_bare", instance(vars, cons, "<minimize type=\"sum\"> x y </minimize>"));
  expect_same_str("obj_aux", instance(vars,
    "<extension> <list> x y </list> <supports> (0,1)(1,0) </supports> </extension>", "<minimize type=\"sum\"> x y </minimize>"));
  expect_same_str("obj_product", instance(vars, cons, "<minimize type=\"product\"> <list> x y </list> </minimize>"), false);
  expect_same_str("obj_maximum", instance(vars, cons, "<maximize type=\"maximum\"> <list> x y </list> </maximize>"), false);
  expect_same_str("obj_expr", instance(vars, cons, "<minimize> add(x,mul(y,2)) </minimize>"), false);
}

TEST(XCSP3ArenaParser, UnsupportedConstraints) {
  std::string vars = "<array id=\"x\" size=\"[3]\"> 0..2 </array>\n<var id=\"k\"> 0..3 </var>\n";
  std::vector<std::pair<std::string, std::string>> cases = {
    {"count", "<count> <list> x[] </list> <values> 1 </values> <condition> (eq,k) </condition> </count>"},
    {"nvalues", "<nValues> <list> x[] </list> <condition> (eq,k) </condition> </nValues>"},
    {"ordered", "<ordered> <list> x[] </list> <operator> lt </operator> </ordered>"},
    {"lex", "<lex> <list> x[0] x[1] </list> <list> x[2] k </list> <operator> le </operator> </lex>"},
    {"regular", "<regular> <list> x[] </list> <transitions> (a,0,b)(b,1,a) </transitions> <start> a </start> <final> b </final> </regular>"},
    {"channel", "<channel> x[] </channel>"},
    {"circuit", "<circuit> x[] </circuit>"},
    {"noOverlap", "<noOverlap> <origins> x[] </origins> <lengths> 1 1 1 </lengths> </noOverlap>"},
    {"instantiation", "<instantiation> <list> x[] </list> <values> 0 1 2 </values> </instantiation>"},
    {"allEqual", "<allEqual> x[] </allEqual>"},
    {"dist", "<intension> eq(dist(x[0],x[1]),k) </intension>"},
    {"union", "<intension> eq(card(union(set(1,2),set(3))),k) </intension>"},
    {"sqrt", "<intension> eq(sqrt(x[0]),k) </intension>"},
    {"cardinality", "<cardinality> <list> x[] </list> <values> 0 1 </values> <occurs> 1 2 </occurs> </cardinality>"},
    {"slide", "<slide> <list> x[] </list> <intension> lt(%0,%1) </intension> </slide>"}
  };
  for(const auto& [name, cons] : cases) {
    expect_same_str(name, instance(vars, cons), false);
  }
  std::string with_annotations = instance(vars, "<intension> lt(x[0],x[1]) </intension>") ;
  with_annotations.insert(with_annotations.find("</instance>"), "<annotations> <decision> x[] </decision> </annotations>\n");
  expect_same_str("annotations", with_annotations, false);
  EXPECT_EQ(error_of(with_annotations), "annotations unsupported");
}

TEST(XCSP3ArenaParser, MissingFile) {
  Arena a;
  Outcome o = run([&]() { parse_xcsp3("/nonexistent/file.xml", a); });
  EXPECT_TRUE(o.threw);
  EXPECT_EQ(o.error, "Path filename does not exist");
}

/* --- The structure of the arena --- */

namespace {
  Term v(const char* name) { return Term::var(SymID(name)); }

  void expect_roots(const Arena& a, const std::vector<Term>& expected) {
    ASSERT_EQ(a.roots().size(), expected.size());
    for(size_t i = 0; i < expected.size(); ++i) {
      EXPECT_TRUE(a.equal(a.roots()[i], expected[i])) << "root " << i;
    }
  }
}

/** The variables, then the domains, then the constraints; a set of values gives a set of intervals. */
TEST(XCSP3ArenaParser, StructureVariablesAndIntension) {
  Arena a;
  Output out(Alloc{}, OutputType::XCSP);
  ASSERT_TRUE(parse_xcsp3_str(instance(
    "<var id=\"x\"> 0..10 </var>\n<var id=\"y\"> 1 3 4 7 </var>\n",
    "<intension> le(add(x,add(y,2)),5) </intension>"), a, out));
  expect_roots(a, {
    a.make_exists(SymID("x"), SortT(SortT::Int)),
    a.make_exists(SymID("y"), SortT(SortT::Int)),
    a.make(sig::ZLEQ, {v("x"), a.make_int(10)}),
    a.make(sig::ZGEQ, {v("x"), a.make_int(0)}),
    a.make(sig::IN, {v("y"), a.make_set({a.make_int(1), a.make_int(1), a.make_int(3), a.make_int(4), a.make_int(7), a.make_int(7)})}),
    // The nested additions are flattened.
    a.make(sig::ZLEQ, {a.make(sig::ZADD, {v("x"), v("y"), a.make_int(2)}, false), a.make_int(5)})
  });
  EXPECT_EQ(describe(out), "x;y;|v <instantiation> <list>x y</list> <values><x> <y></values> </instantiation>\n");
}

/** A conjunction is split into several roots; Booleans and integers are converted where needed.
 * The library canonizes the expressions: `or(x, ne(y,0))` becomes `or(ne(y,0), x)`, and `notin(x, set(1,2))` becomes `and(ne(x,1), ne(x,2))`. */
TEST(XCSP3ArenaParser, StructureConjunctionAndConversions) {
  Arena a;
  ASSERT_TRUE(parse_xcsp3_str(instance(
    "<var id=\"x\"> 0..1 </var>\n<var id=\"y\"> 0..1 </var>\n",
    "<intension> and(eq(x,y),or(x,ne(y,0))) </intension>\n"
    "<intension> eq(add(eq(x,1),y),1) </intension>\n"
    "<intension> notin(x,set(1,2)) </intension>\n"
    "<extension> <list> x </list> <conflicts> 0 1 </conflicts> </extension>"), a));
  ASSERT_EQ(a.roots().size(), 2 + 4 + 2 + 1 + 2 + 2);
  auto roots = a.roots();
  EXPECT_TRUE(a.equal(roots[6], a.make(sig::ZEQ, {v("x"), v("y")})));
  EXPECT_TRUE(a.equal(roots[7], a.make(sig::OR, {a.make(sig::ZNEQ, {v("y"), a.make_int(0)}), a.make(sig::INT2BOOL, {v("x")})})));
  EXPECT_TRUE(a.equal(roots[8], a.make(sig::ZEQ, {a.make(sig::ZADD, {a.make(sig::BOOL2INT, {a.make(sig::ZEQ, {v("x"), a.make_int(1)})}), v("y")}), a.make_int(1)})));
  EXPECT_TRUE(a.equal(roots[9], a.make(sig::ZNEQ, {v("x"), a.make_int(1)})));
  EXPECT_TRUE(a.equal(roots[10], a.make(sig::ZNEQ, {v("x"), a.make_int(2)})));
  EXPECT_TRUE(a.equal(roots[11], a.make(sig::ZNEQ, {v("x"), a.make_int(0)})));
  EXPECT_TRUE(a.equal(roots[12], a.make(sig::ZNEQ, {v("x"), a.make_int(1)})));
}

/** A sum objective introduces an auxiliary variable (declared with the variables, not in the output) equal to the sum. */
TEST(XCSP3ArenaParser, StructureObjectiveSum) {
  Arena a;
  Output out(Alloc{}, OutputType::XCSP);
  ASSERT_TRUE(parse_xcsp3_str(instance(
    "<var id=\"x\"> 0..4 </var>\n<var id=\"y\"> 0..4 </var>\n",
    "<intension> ge(x,y) </intension>",
    "<minimize type=\"sum\"> <list> x y </list> <coeffs> 2 3 </coeffs> </minimize>"), a, out));
  auto roots = a.roots();
  ASSERT_EQ(roots.size(), 3 + 4 + 1 + 2);
  EXPECT_TRUE(a.equal(roots[2], a.make_exists(SymID("aux_0"), SortT(SortT::Int))));
  EXPECT_TRUE(a.equal(roots[8], a.make(sig::ZEQ, {v("aux_0"), a.make(sig::ZADD, {a.make(sig::ZMUL, {v("x"), a.make_int(2)}), a.make(sig::ZMUL, {v("y"), a.make_int(3)})})})));
  EXPECT_TRUE(a.equal(roots[9], a.make(sig::MINIMIZE, {v("aux_0")})));
  EXPECT_EQ(describe(out).substr(0, 5), "x;y;|");
}

/** The three decompositions of a table of supports. */
TEST(XCSP3ArenaParser, StructureTables) {
  std::string xml = instance(
    "<var id=\"x\"> 0..2 </var>\n<var id=\"y\"> 0..2 </var>\n",
    "<extension> <list> x y </list> <supports> (0,1)(2,*) </supports> </extension>");
  {
    Arena a;
    ASSERT_TRUE(parse_xcsp3_str(xml, a, TableDecomposition::ELEMENTS));
    auto roots = a.roots();
    // x, y, aux_0, the domains of x and y, the domain of aux_0, and 3 implications (the star is skipped).
    ASSERT_EQ(roots.size(), 3 + 4 + 2 + 3);
    EXPECT_TRUE(a.equal(roots[2], a.make_exists(SymID("aux_0"), SortT(SortT::Int))));
    EXPECT_TRUE(a.equal(roots[7], a.make(sig::ZLEQ, {v("aux_0"), a.make_int(1)})));
    EXPECT_TRUE(a.equal(roots[9], a.make(sig::IMPLY, {a.make(sig::ZEQ, {v("aux_0"), a.make_int(0)}), a.make(sig::ZEQ, {v("x"), a.make_int(0)})})));
    EXPECT_TRUE(a.equal(roots[11], a.make(sig::IMPLY, {a.make(sig::ZEQ, {v("aux_0"), a.make_int(0)}), a.make(sig::ZEQ, {v("y"), a.make_int(1)})})));
  }
  {
    Arena a;
    ASSERT_TRUE(parse_xcsp3_str(xml, a, TableDecomposition::TABLE_PREDICATE));
    auto roots = a.roots();
    ASSERT_EQ(roots.size(), 2 + 4 + 1);
    EXPECT_TRUE(a.equal(roots[6], a.make(SymID("tables"), {a.make_int(2), a.make_int(2), a.make_int(0), a.make_int(1), a.make_int(2), v("*"), v("x"), v("y")}, false)));
  }
  {
    Arena a;
    ASSERT_TRUE(parse_xcsp3_str(xml, a, TableDecomposition::DISJUNCTIVE));
    auto roots = a.roots();
    ASSERT_EQ(roots.size(), 2 + 4 + 1);
    EXPECT_TRUE(a.equal(roots[6], a.make(sig::OR, {
      a.make(sig::AND, {a.make(sig::ZEQ, {v("x"), a.make_int(0)}), a.make(sig::ZEQ, {v("y"), a.make_int(1)})}),
      a.make(sig::ZEQ, {v("x"), a.make_int(2)})})));
  }
}

/** `element` with an index and the rank `first`: the property of a position is shared by its two implications. */
TEST(XCSP3ArenaParser, StructureElementRankFirst) {
  Arena a;
  ASSERT_TRUE(parse_xcsp3_str(instance(
    "<array id=\"x\" size=\"[2]\"> 0..2 </array>\n<var id=\"i\"> 0..1 </var>\n",
    "<element> <list> x[] </list> <index rank=\"first\"> i </index> <value> 2 </value> </element>"), a));
  auto roots = a.roots();
  ASSERT_EQ(roots.size(), 3 + 6 + 2 + 4);
  Term m0 = a.make(sig::ZEQ, {v("x[0]"), a.make_int(2)});
  EXPECT_TRUE(a.equal(roots[9], a.make(sig::ZGEQ, {v("i"), a.make_int(0)})));
  EXPECT_TRUE(a.equal(roots[10], a.make(sig::ZLEQ, {v("i"), a.make_int(1)})));
  EXPECT_TRUE(a.equal(roots[11], a.make(sig::IMPLY, {a.make(sig::ZEQ, {v("i"), a.make_int(0)}), m0})));
  EXPECT_TRUE(a.equal(roots[12], a.make(sig::IMPLY, {m0, a.make(sig::ZLEQ, {v("i"), a.make_int(0)})})));
  EXPECT_EQ(a.child(roots[11], 1), a.child(roots[12], 0));
}

/** The formula is added to the roots already in the arena. */
TEST(XCSP3ArenaParser, AppendsToRoots) {
  Arena a;
  a.push_root(Term::boolean(true));
  ASSERT_TRUE(parse_xcsp3_str(instance("<var id=\"x\"> 0..1 </var>\n", "<intension> eq(x,1) </intension>"), a));
  ASSERT_EQ(a.roots().size(), 1 + 3 + 1);
  EXPECT_EQ(a.roots()[0], Term::boolean(true));
}
