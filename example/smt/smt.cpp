// Copyright 2025 Yi-Nung Tsao, Ching-Yao Tang

#include <cstring>
#include "battery/allocator.hpp"
#include "lala/smt_parser.hpp"
#include "lala/logic/wellformed.hpp"

using namespace lala;
using allocator_type = battery::standard_allocator;

/** Parses an SMT-LIB file, prints the formula and checks that it is well-formed (see `lala/logic/wellformed.hpp`).
 * With `--ignore-declarations`, the declarations of variables are not part of the formula (e.g., they come from an ONNX file in NNV), so the formula is not checked. */
int main(int argc, char *argv[]) {
  const bool ignore_declarations = argc == 3 && std::strcmp(argv[1], "--ignore-declarations") == 0;
  if(argc != 2 && !ignore_declarations) {
    printf("usage: %s [--ignore-declarations] <filename.smt2>\n", argv[0]);
    return 1;
  }
  const char* filename = argv[argc - 1];
  SolverOutput<allocator_type> output(allocator_type{}, OutputType::SMT);
  auto f = parse_smt<allocator_type>(filename, output, ignore_declarations);
  f.print(false);
  printf("\n");
  // The parser returns `false` when the parsing fails (the error is printed on the standard error).
  if(f.is(decltype(f)::B) && !f.b()) {
    printf("%% The parsing failed (or the formula is `false`).\n");
    return 1;
  }
  if(ignore_declarations) {
    printf("%% Well-formedness not checked: the variables are declared elsewhere.\n");
    return 0;
  }
  WFDiagnostic<allocator_type> diagnostic;
  if(!is_wellformed(f, VarEnv<allocator_type>{}, diagnostic)) {
    diagnostic.print();
    return 1;
  }
  printf("%% The formula is well-formed.\n");
  return 0;
}
