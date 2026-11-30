// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include "battery/allocator.hpp"
#include "lala/tcn_parser.hpp"

using namespace lala;
using namespace battery;
namespace fs = std::filesystem;

using F = TFormula<standard_allocator>;
using Arena = FormulaArena<standard_allocator>;

namespace {
  /** The roots of an arena do not distinguish a conjunction of one conjunct from the conjunct. */
  F as_roots(const F& f) {
    if(f.is(F::Seq) && f.sig() == AND && f.seq().size() == 1) { return f.seq(0); }
    if(f.is(F::Seq) && f.sig() == AND && f.seq().size() == 0) { return F::make_true(); }
    return f;
  }

  std::string write_tmp(const std::string& name, const std::string& content) {
    fs::path p = fs::temp_directory_path() / name;
    std::ofstream(p) << content;
    return p.string();
  }

  /** Both parsers agree on `file`: same success, and the same formula. */
  void expect_same(const std::string& file) {
    SolverOutput<standard_allocator> out1{standard_allocator{}}, out2{standard_allocator{}};
    auto old = parse_tcn<standard_allocator>(file, out1);
    Arena arena;
    bool ok = parse_tcn(file, arena, out2);
    ASSERT_EQ(ok, static_cast<bool>(old)) << file;
    if(ok) {
      EXPECT_EQ(to_tformula(arena), as_roots(*old)) << file;
    }
  }
}

TEST(TCNParser, SameAsTFormulaOnInstances) {
  fs::path dir = fs::current_path() / ".." / ".." / ".." / "turbo" / "benchmarks" / "test-must-pass" / "tcn";
  if(!fs::exists(dir)) {
    GTEST_SKIP() << "turbo's instances not found";
  }
  int n = 0;
  for(const auto& entry : fs::directory_iterator(dir)) {
    if(entry.path().extension() == ".tcn") {
      expect_same(entry.path().string());
      ++n;
    }
  }
  EXPECT_GT(n, 10);
}

TEST(TCNParser, Structure) {
  std::string file = write_tmp("lala_tcn_structure.tcn",
    "minimize 2\n3\n0 10\n-inf 5\n-3 inf\n2\n2 0 + 1\n0 1 fdiv 2\nsearch first_fail min 2 0 1\n");
  expect_same(file);
  Arena a;
  SolverOutput<standard_allocator> out{standard_allocator{}};
  ASSERT_TRUE(parse_tcn(file, a, out));
  auto x = [](int i) { return Ref::var(SymID("x" + std::to_string(i))); };
  std::vector<Ref> expected = {
    a.make_exists(SymID("x0"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
    a.make(ZGEQ, {x(0), a.make_int(0)}),
    a.make(ZLEQ, {x(0), a.make_int(10)}),
    a.make_exists(SymID("x1"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
    a.make(ZLEQ, {x(1), a.make_int(5)}),
    a.make_exists(SymID("x2"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
    a.make(ZGEQ, {x(2), a.make_int(-3)}),
    a.make(ZEQ, {x(2), a.make(ZADD, {x(0), x(1)})}),
    a.make(ZEQ, {x(0), a.make(ZFDIV, {x(1), x(2)})}),
    a.make(SymID("search"), {a.make(SymID("first_fail"), {}, false), a.make(SymID("indomain_min"), {}, false), x(0), x(1)}, false),
    a.make(MINIMIZE, {x(2)})
  };
  ASSERT_EQ(a.roots().size(), expected.size());
  for(size_t i = 0; i < expected.size(); ++i) {
    EXPECT_TRUE(a.equal(a.roots()[i], expected[i])) << "root " << i;
  }
}

TEST(TCNParser, Errors) {
  for(const char* content : {"", "-1\n", "minimize 3\n2\n0 1\n0 1\n0\n", "1\n0 1\n1\n0 0 + 5\n", "1\nzero 1\n0\n", "1\n0 1\n0\nsearch first_fail\n"}) {
    std::string file = write_tmp("lala_tcn_error.tcn", content);
    testing::internal::CaptureStderr();
    expect_same(file);
    Arena a;
    SolverOutput<standard_allocator> out{standard_allocator{}};
    EXPECT_FALSE(parse_tcn(file, a, out)) << content;
    testing::internal::GetCapturedStderr();
  }
  Arena a;
  SolverOutput<standard_allocator> out{standard_allocator{}};
  testing::internal::CaptureStderr();
  EXPECT_FALSE(parse_tcn("/nonexistent/file.tcn", a, out));
  testing::internal::GetCapturedStderr();
}
