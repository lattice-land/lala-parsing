// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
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
