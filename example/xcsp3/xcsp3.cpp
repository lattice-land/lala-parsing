// Copyright 2022 Pierre Talbot

#include "battery/allocator.hpp"
#include "lala/XCSP3_parser.hpp"

using namespace lala;

int main(int argc, char *argv[]) {
  if(argc < 2) {
    printf("usage: %s <XCSP3-filename.xml>\n", argv[0]);
    return 1;
  }
  FormulaArena<battery::standard_allocator> arena;
  parse_xcsp3(argv[1], arena, TableDecomposition::TABLE_PREDICATE);
  arena.print();
  printf("\n");
  return 0;
}
