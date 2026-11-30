// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/flatzinc_parser.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;

/** The annotation `abstract(n)` on a variable declaration records the abstract type `n` of the variable. */
TEST(FlatZincParser, AbstractOnScalarVariable) {
  AbstractTypes types;
  auto f = parse_flatzinc_str<standard_allocator>("var int: x :: abstract(0); var int: y :: abstract(3); var int: z;", types);
  ASSERT_TRUE(f);
  EXPECT_EQ(types.size(), 2);
  EXPECT_EQ(types.at(SymID("x")), 0);
  EXPECT_EQ(types.at(SymID("y")), 3);
  EXPECT_FALSE(types.contains(SymID("z")));
}

/** Every element of an annotated array of variables gets the abstract type. */
TEST(FlatZincParser, AbstractOnArrayOfVariables) {
  AbstractTypes types;
  auto f = parse_flatzinc_str<standard_allocator>("array [1..3] of var int: a :: abstract(2);", types);
  ASSERT_TRUE(f);
  EXPECT_EQ(types.size(), 3);
  EXPECT_EQ(types.at(SymID("a[1]")), 2);
  EXPECT_EQ(types.at(SymID("a[2]")), 2);
  EXPECT_EQ(types.at(SymID("a[3]")), 2);
}

/** A variable declared with a set of values is also typed (its declaration is an existential plus a membership constraint). */
TEST(FlatZincParser, AbstractOnVariableWithDomain) {
  AbstractTypes types;
  auto f = parse_flatzinc_str<standard_allocator>("var 1..10: x :: abstract(1);", types);
  ASSERT_TRUE(f);
  EXPECT_EQ(types.at(SymID("x")), 1);
}

/** On a constraint, the annotation is ignored with a warning, and the constraint is still parsed. */
TEST(FlatZincParser, AbstractOnConstraintIsIgnored) {
  AbstractTypes types;
  testing::internal::CaptureStderr();
  auto f = parse_flatzinc_str<standard_allocator>("var int: x; constraint int_le(x, 5) :: abstract(1);", types);
  std::string err = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(f);
  EXPECT_TRUE(types.empty());
  EXPECT_NE(err.find("abstract"), std::string::npos);
  ASSERT_TRUE(f->is(F::Seq));
  EXPECT_EQ(f->sig(), AND);
  EXPECT_EQ(f->seq().size(), 2);
}

/** Without a table, `abstract(n)` is accepted and has no effect on the formula. */
TEST(FlatZincParser, AbstractWithoutTable) {
  auto f1 = parse_flatzinc_str<standard_allocator>("var int: x :: abstract(0); constraint int_le(x, 5);");
  auto f2 = parse_flatzinc_str<standard_allocator>("var int: x; constraint int_le(x, 5);");
  ASSERT_TRUE(f1);
  ASSERT_TRUE(f2);
  EXPECT_EQ(*f1, *f2);
}
