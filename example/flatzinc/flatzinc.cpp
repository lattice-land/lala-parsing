// Copyright 2022 Pierre Talbot

#include "battery/allocator.hpp"
#include "lala/flatzinc_parser.hpp"

using namespace lala;

int main(int argc, char *argv[]) {
  if(argc < 2) {
    printf("usage: %s <flatzinc-filename.fzn>\n", argv[0]);
    return 1;
  }
  FormulaArena<battery::standard_allocator> arena;
  if(!parse_flatzinc(argv[1], arena)) {
    std::cerr << "Could not parse the FlatZinc file " << argv[1] << std::endl;
    return 1;
  }
  else {
    std::cout << "Successful parsing of the file " << argv[1] << ": "
      << arena.roots().size() << " conjuncts, " << arena.bytes() << " bytes." << std::endl;
  }
  return 0;
}
