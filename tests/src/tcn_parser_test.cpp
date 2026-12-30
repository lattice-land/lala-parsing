// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cstdlib>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/tcn_parser.hpp"
#include "golden.hpp"

using namespace lala;
using namespace battery;
namespace fs = std::filesystem;

using Arena = FormulaArena<standard_allocator>;

namespace {
  std::string write_tmp(const std::string& name, const std::string& content) {
    fs::path p = fs::temp_directory_path() / name;
    std::ofstream(p) << content;
    return p.string();
  }

  /** The result of the parser on `file`, as a line: the success, the number of roots, the size of the arena and the digest of the formula. */
  std::string parse_result(const std::string& file) {
    Arena arena;
    SolverOutput<standard_allocator> out{standard_allocator{}};
    testing::internal::CaptureStderr();
    bool ok = parse_tcn(file, arena, out);
    std::string err = testing::internal::GetCapturedStderr();
    std::string formula = ok ? golden::captured_stdout([&]{ arena.print(); }) : "";
    return std::string("parsed=") + (ok ? "yes" : "no")
      + " roots=" + std::to_string(ok ? arena.roots().size() : 0)
      + " bytes=" + std::to_string(ok ? arena.bytes() : 0)
      + " formula=" + golden::digest(formula)
      + " messages=" + golden::digest(err);
  }
}

/** The TCN instances of turbo give the results pinned (as digests) in `tests/golden/tcn_turbo_tests.txt`.
 * The files of turbo that are not in the golden file are only parsed. */
TEST(TCNParser, GoldenTurboTests) {
  fs::path dir = fs::current_path() / ".." / ".." / ".." / "turbo" / "benchmarks" / "test-must-pass" / "tcn";
  if(!fs::exists(dir)) {
    GTEST_SKIP() << "turbo's instances not found";
  }
  std::vector<fs::path> files;
  for(const auto& entry : fs::directory_iterator(dir)) {
    if(entry.path().extension() == ".tcn") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  golden::Golden expected("tcn_turbo_tests.txt");
  int checked = 0;
  for(const auto& file : files) {
    std::string key = "test-must-pass/tcn/" + file.filename().string();
    std::string result = parse_result(file.string());
    EXPECT_TRUE(result.starts_with("parsed=yes")) << key;
    if(std::getenv("LALA_UPDATE_GOLDEN") != nullptr || expected.contains(key)) {
      expected.check(key, result);
      ++checked;
    }
  }
  EXPECT_GT(checked, 10);
}

TEST(TCNParser, Structure) {
  std::string file = write_tmp("lala_tcn_structure.tcn",
    "minimize 2\n3\n0 10\n-inf 5\n-3 inf\n2\n2 0 + 1\n0 1 fdiv 2\nsearch first_fail min 2 0 1\n");
  Arena a;
  SolverOutput<standard_allocator> out{standard_allocator{}};
  ASSERT_TRUE(parse_tcn(file, a, out));
  auto x = [](int i) { return Term::var(SymID("x" + std::to_string(i))); };
  std::vector<Term> expected = {
    a.make_exists(SymID("x0"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
    a.make(sig::ZGEQ, {x(0), a.make_int(0)}),
    a.make(sig::ZLEQ, {x(0), a.make_int(10)}),
    a.make_exists(SymID("x1"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
    a.make(sig::ZLEQ, {x(1), a.make_int(5)}),
    a.make_exists(SymID("x2"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
    a.make(sig::ZGEQ, {x(2), a.make_int(-3)}),
    a.make(sig::ZEQ, {x(2), a.make(sig::ZADD, {x(0), x(1)})}),
    a.make(sig::ZEQ, {x(0), a.make(sig::ZFDIV, {x(1), x(2)})}),
    a.make(SymID("search"), {a.make(SymID("first_fail"), {}, false), a.make(SymID("indomain_min"), {}, false), x(0), x(1)}, false),
    a.make(sig::MINIMIZE, {x(2)})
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

/** A bound that is not representable in 64 bits is infinite. */
TEST(TCNParser, DomainLargerThan64Bits) {
  std::string huge = "1000000000000000000000000000000"; // 10^30
  auto parse = [](const std::string& bounds) {
    Arena a;
    SolverOutput<standard_allocator> out{standard_allocator{}};
    std::string file = write_tmp("lala_tcn_bounds.tcn", "1\n" + bounds + "\n0\n");
    testing::internal::CaptureStderr();
    bool ok = parse_tcn(file, a, out);
    testing::internal::GetCapturedStderr();
    return ok ? golden::captured_stdout([&]{ a.print(); }) : std::string("error");
  };
  EXPECT_NE(parse("-inf inf"), "error");
  EXPECT_EQ(parse("-" + huge + " " + huge), parse("-inf inf"));
  EXPECT_EQ(parse("-9223372036854775808 9223372036854775807"), parse("-inf inf"));
  EXPECT_EQ(parse("-" + huge + " 3"), parse("-inf 3"));
  EXPECT_EQ(parse("+3 " + huge), parse("3 inf"));
  // The largest finite domain is preserved.
  EXPECT_NE(parse("-9223372036854775806 9223372036854775806"), parse("-inf inf"));
  EXPECT_NE(parse("-9223372036854775806 9223372036854775806"), "error");
  // The variable has no value that is representable.
  EXPECT_EQ(parse(huge + " inf"), "error");
  EXPECT_EQ(parse("-inf -" + huge), "error");
  EXPECT_EQ(parse("0 5x"), "error");
}
