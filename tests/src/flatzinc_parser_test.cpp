// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/flatzinc_parser.hpp"

using namespace lala;
using namespace battery;

using Arena = FormulaArena<standard_allocator>;

/** The annotation `abstract(n)` on a variable declaration records the abstract type `n` of the variable. */
TEST(FlatZincParser, AbstractOnScalarVariable) {
  AbstractTypes types;
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var int: x :: abstract(0); var int: y :: abstract(3); var int: z;", arena, types));
  EXPECT_EQ(types.size(), 2);
  EXPECT_EQ(types.at(SymID("x")), 0);
  EXPECT_EQ(types.at(SymID("y")), 3);
  EXPECT_FALSE(types.contains(SymID("z")));
}

/** Every element of an annotated array of variables gets the abstract type. */
TEST(FlatZincParser, AbstractOnArrayOfVariables) {
  AbstractTypes types;
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("array [1..3] of var int: a :: abstract(2);", arena, types));
  EXPECT_EQ(types.size(), 3);
  EXPECT_EQ(types.at(SymID("a[1]")), 2);
  EXPECT_EQ(types.at(SymID("a[2]")), 2);
  EXPECT_EQ(types.at(SymID("a[3]")), 2);
}

/** A variable declared with a set of values is also typed (its declaration is an existential plus a membership constraint). */
TEST(FlatZincParser, AbstractOnVariableWithDomain) {
  AbstractTypes types;
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var 1..10: x :: abstract(1);", arena, types));
  EXPECT_EQ(types.at(SymID("x")), 1);
}

/** On a constraint, the annotation is ignored with a warning, and the constraint is still parsed. */
TEST(FlatZincParser, AbstractOnConstraintIsIgnored) {
  AbstractTypes types;
  testing::internal::CaptureStderr();
  Arena arena;
  bool ok = parse_flatzinc_str("var int: x; constraint int_le(x, 5) :: abstract(1);", arena, types);
  std::string err = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(ok);
  EXPECT_TRUE(types.empty());
  EXPECT_NE(err.find("abstract"), std::string::npos);
  ASSERT_EQ(arena.roots().size(), 2);
  EXPECT_TRUE(arena.is_app_of(arena.roots()[1], sig::ZLEQ));
}

/** Without a table, `abstract(n)` is accepted and has no effect on the formula. */
TEST(FlatZincParser, AbstractWithoutTable) {
  Arena a1, a2;
  ASSERT_TRUE(parse_flatzinc_str("var int: x :: abstract(0); constraint int_le(x, 5);", a1));
  ASSERT_TRUE(parse_flatzinc_str("var int: x; constraint int_le(x, 5);", a2));
  ASSERT_EQ(a1.roots().size(), a2.roots().size());
  for(size_t i = 0; i < a1.roots().size(); ++i) {
    EXPECT_TRUE(a1.equal(a1.roots()[i], a2, a2.roots()[i]));
  }
}

namespace {
  /** The formula of `model`, with all its statements; empty if the model is rejected. */
  std::string formula_of(const std::string& model) {
    Arena arena;
    testing::internal::CaptureStderr();
    bool ok = parse_flatzinc_str(model, arena);
    std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(ok, err.empty()) << model << "\n" << err;
    if(!ok) {
      EXPECT_NE(err.find("not representable in 64 bits"), std::string::npos) << err;
      return "";
    }
    testing::internal::CaptureStdout();
    arena.print();
    fflush(stdout);
    return testing::internal::GetCapturedStdout();
  }

  const std::string huge = "1000000000000000000000000000000"; // 10^30
}

/** The finite 64-bit integers are read exactly, including with a sign `+`. */
TEST(FlatZincParser, IntegerLiterals) {
  const logic_int max = battery::limits<logic_int>::inf() - 1;
  const std::vector<std::pair<std::string, logic_int>> literals = {
    {"0", 0}, {"-0", 0}, {"+5", 5}, {"-5", -5}, {"007", 7},
    {"2147483647", 2147483647LL}, {"2147483648", 2147483648LL}, {"-2147483649", -2147483649LL},
    {"9223372036854775806", max}, {"-9223372036854775806", -max}, {"-9223372036854775807", -max - 1}};
  for(const auto& [literal, value] : literals) {
    Arena arena;
    ASSERT_TRUE(parse_flatzinc_str("var int: x; constraint int_eq(x, " + literal + ");", arena)) << literal;
    ASSERT_EQ(arena.roots().size(), 2);
    EXPECT_EQ(arena.int_value(arena.child(arena.roots()[1], 1)), value) << literal;
  }
}

/** A bound that is not representable in 64 bits is infinite: the variable is not constrained in this direction. */
TEST(FlatZincParser, DomainLargerThan64Bits) {
  const std::string unbounded = formula_of("var int: x;");
  ASSERT_FALSE(unbounded.empty());
  // 2^63 - 1 and -2^63 are the first integers without a finite representation.
  for(const std::string ub : {std::string("9223372036854775807"), std::string("9223372036854775808"), std::string("18446744073709551616"), huge, "+" + huge}) {
    for(const std::string lb : {std::string("-9223372036854775808"), std::string("-9223372036854775809"), "-" + huge}) {
      EXPECT_EQ(formula_of("var " + lb + ".." + ub + ": x;"), unbounded) << lb << ".." << ub;
    }
    EXPECT_EQ(formula_of("var 3.." + ub + ": x;"), formula_of("var int: x; constraint int_ge(x, 3);")) << ub;
  }
  EXPECT_EQ(formula_of("var -" + huge + "..3: x;"), formula_of("var int: x; constraint int_le(x, 3);"));
  EXPECT_EQ(formula_of("array [1..2] of var -" + huge + ".." + huge + ": x;"), formula_of("array [1..2] of var int: x;"));
  // The other bounds of a set are preserved.
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str("var {1, 5..7, 9.." + huge + "}: x;", arena));
  ASSERT_EQ(arena.roots().size(), 2);
  Term x = Term::var(SymID("x"));
  auto z = [&](logic_int k) { return arena.make_int(k); };
  EXPECT_TRUE(arena.equal(arena.roots()[1], arena.make(sig::OR, {
    arena.make(sig::ZEQ, {x, z(1)}),
    arena.make(sig::AND, {arena.make(sig::ZGEQ, {x, z(5)}), arena.make(sig::ZLEQ, {x, z(7)})}),
    arena.make(sig::ZGEQ, {x, z(9)})})));
}

/** The same bounds given by a constraint that must be satisfied. */
TEST(FlatZincParser, BoundConstraintLargerThan64Bits) {
  const std::string unbounded = formula_of("var int: x;");
  for(const std::string c : {
    "int_le(x, " + huge + ")", "int_ge(x, -" + huge + ")", "int_le(-" + huge + ", x)", "int_ge(" + huge + ", x)",
    "set_in(x, -" + huge + ".." + huge + ")"})
  {
    EXPECT_EQ(formula_of("var int: x; constraint " + c + ";"), unbounded) << c;
  }
  EXPECT_EQ(formula_of("array [1..2] of int: M = [1, " + huge + "]; var int: x; constraint int_le(x, M[2]);"), unbounded);
}

/** Replacing the integer by an infinity would change the solutions: the model is rejected, instead of being solved with a wrong constant. */
TEST(FlatZincParser, UnsupportedIntegerLargerThan64Bits) {
  for(const std::string decl : {
    "var " + huge + "..5: x;", "var " + huge + ".." + huge + huge + ": x;", "var 1..-" + huge + ": x;", "var {1, " + huge + "}: x;",
    "var int: x = " + huge + ";", "array [1.." + huge + "] of var int: x;", "array [1..2] of var int: x = [1, " + huge + "];",
    "var set of 1.." + huge + ": s;"})
  {
    EXPECT_EQ(formula_of(decl), "") << decl;
  }
  for(const std::string c : {
    "int_eq(x, " + huge + ")", "int_ne(x, " + huge + ")", "int_ge(x, " + huge + ")", "int_le(x, -" + huge + ")", "int_lt(x, -" + huge + ")",
    "int_le_reif(x, " + huge + ", b)", "int_plus(x, " + huge + ", y)", "int_lin_le([" + huge + ", 1], [x, y], 0)",
    "int_lin_eq([1, 1], [x, y], " + huge + ")", "int_le(" + huge + ", " + huge + huge + ")", "set_in_reif(x, 1.." + huge + ", b)"})
  {
    EXPECT_EQ(formula_of("var int: x; var int: y; var bool: b; constraint " + c + ";"), "") << c;
  }
}
