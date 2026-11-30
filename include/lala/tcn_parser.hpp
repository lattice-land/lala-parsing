// Copyright 2026 Wei Huang

#ifndef LALA_PARSING_TCN_PARSER_HPP
#define LALA_PARSING_TCN_PARSER_HPP

#include <fstream>
#include <string>
#include <iostream>
#include "battery/shared_ptr.hpp"
#include <vector>
#include "lala/logic/ast.hpp"
#include "lala/logic/formula_arena.hpp"
#include "solver_output.hpp"

namespace lala {

namespace impl {

/** Map a TCN operator symbol to its Sig.
 *  Divisions and moduli use their lala names (tdiv, fdiv, cdiv, ediv, tmod, fmod, cmod, emod).
 */
inline Sig tcn_symbol_to_sig(const std::string& sym) {
  if(sym == "+") return ZADD;
  if(sym == "*") return ZMUL;
  for(Sig sig : {ZTDIV, ZFDIV, ZCDIV, ZEDIV, ZTMOD, ZFMOD, ZCMOD, ZEMOD}) {
    if(sym == string_of_sig(sig)) return sig;
  }
  if(sym == "A") return ZMAX;
  if(sym == "I") return ZMIN;
  if(sym == "L") return ZLEQ;
  if(sym == "=") return ZEQ;
  std::cerr << "TCN parser: unknown operator '" << sym << "'" << std::endl;
  exit(EXIT_FAILURE);
}

} // namespace impl

namespace impl {

/** Read a Ternary Constraint Network (.tcn) file, and give each conjunct to `sink`:
 *    `sink.exists(name)`, `sink.bound(name, sig, k)` (`x >= k` or `x <= k`), `sink.ternary(x, y, op, z)` (`x = y op z`),
 *    `sink.search(var_order, val_order, vars)` and `sink.minimize(x)`, in the order of the file (the objective last).
 *  \return `false` if the file cannot be read.
 *
 *  Format (see doc/tcn_parsing.md):
 *    [minimize K]   <- optional objective line (K is a variable index)
 *    N
 *    lb_0 ub_0
 *    ...
 *    lb_{N-1} ub_{N-1}
 *    M
 *    x_0 y_0 op_0 z_0
 *    ...
 *    [search var_order val_order K v_1 ... v_K]*   <- optional search strategies
 *
 *  Variables are identified by their index in the file, and named x0, x1, ..., x{N-1} in the formula.
 *  Bounds: finite integer, "-inf" (no lower bound), or "inf" (no upper bound).
 *  Each constraint encodes: x_x = x_y op x_z.
 */
template <class Sink>
bool read_tcn(const std::string& filename, Sink& sink) {
  std::ifstream in(filename);
  if(!in) {
    std::cerr << "TCN parser: cannot open file '" << filename << "'" << std::endl;
    return false;
  }

  auto var_name = [](int i) -> std::string {
    return std::string("x") + std::to_string(i);
  };

  // Peek at the first token to detect an optional objective line.
  std::string first;
  if(!(in >> first)) {
    std::cerr << "TCN parser: empty file" << std::endl;
    return false;
  }

  const bool has_objective = first == "minimize";
  int obj_var = 0;
  // The objective is followed by the variable count.
  if(has_objective && !(in >> obj_var >> first)) {
    std::cerr << "TCN parser: expected a variable index after the objective" << std::endl;
    return false;
  }

  int n = 0;
  try { n = std::stoi(first); }
  catch(...) {
    std::cerr << "TCN parser: expected number of variables, got '" << first << "'" << std::endl;
    return false;
  }
  if(n < 0) {
    std::cerr << "TCN parser: negative number of variables" << std::endl;
    return false;
  }
  if(has_objective && (obj_var < 0 || obj_var >= n)) {
    std::cerr << "TCN parser: objective variable index out of range" << std::endl;
    return false;
  }

  for(int i = 0; i < n; ++i) {
    std::string lb_str, ub_str;
    if(!(in >> lb_str >> ub_str)) {
      std::cerr << "TCN parser: failed to read domain for variable x" << i << std::endl;
      return false;
    }
    std::string name = var_name(i);
    // Declare variable as integer
    sink.exists(name);
    // Lower bound constraint (skip when "-inf")
    if(lb_str != "-inf") {
      logic_int lb;
      try { lb = std::stoll(lb_str); }
      catch(...) {
        std::cerr << "TCN parser: invalid lower bound '" << lb_str
                  << "' for variable x" << i << std::endl;
        return false;
      }
      sink.bound(name, ZGEQ, lb);
    }
    // Upper bound constraint (skip when "inf")
    if(ub_str != "inf") {
      logic_int ub;
      try { ub = std::stoll(ub_str); }
      catch(...) {
        std::cerr << "TCN parser: invalid upper bound '" << ub_str
                  << "' for variable x" << i << std::endl;
        return false;
      }
      sink.bound(name, ZLEQ, ub);
    }
  }

  int m = 0;
  if(!(in >> m) || m < 0) {
    std::cerr << "TCN parser: failed to read number of constraints" << std::endl;
    return false;
  }

  for(int i = 0; i < m; ++i) {
    int x, y, z;
    std::string op_str;
    if(!(in >> x >> y >> op_str >> z)) {
      std::cerr << "TCN parser: failed to read constraint " << i << std::endl;
      return false;
    }
    if(x < 0 || x >= n || y < 0 || y >= n || z < 0 || z >= n) {
      std::cerr << "TCN parser: variable index out of range in constraint " << i << std::endl;
      return false;
    }
    // Encode: x_x = x_y op x_z
    sink.ternary(var_name(x), var_name(y), impl::tcn_symbol_to_sig(op_str), var_name(z));
  }

  // Optional search strategies, same encoding as the FlatZinc parser: search(var_order, indomain_<val_order>, vars...).
  std::string keyword;
  while(in >> keyword) {
    std::string var_order, val_order;
    int k;
    if(keyword != "search" || !(in >> var_order >> val_order >> k) || k < 0) {
      std::cerr << "TCN parser: expected 'search <var_order> <val_order> <k> <vars>...', got '" << keyword << "'" << std::endl;
      return false;
    }
    std::vector<std::string> vars;
    for(int i = 0; i < k; ++i) {
      int v;
      if(!(in >> v) || v < 0 || v >= n) {
        std::cerr << "TCN parser: invalid variable index in search strategy" << std::endl;
        return false;
      }
      vars.push_back(var_name(v));
    }
    sink.search(var_order, "indomain_" + val_order, vars);
  }

  // Objective goes last so all variables are declared before BAB interprets it.
  if(has_objective) {
    sink.minimize(var_name(obj_var));
  }
  return true;
}

/** Build the conjuncts of a TCN as `TFormula`s. */
template <class Allocator>
struct TCNTFormulaSink {
  using F = TFormula<Allocator>;
  using FSeq = typename F::Sequence;
  FSeq conjuncts{Allocator{}};

  void exists(const std::string& x) {
    conjuncts.push_back(F::make_exists(SymID(x), Sort<Allocator>(Sort<Allocator>::Int)));
  }
  void bound(const std::string& x, Sig sig, logic_int k) {
    conjuncts.push_back(F::make_binary(F::make_lvar(SymID(x)), sig, F::make_z(k)));
  }
  void ternary(const std::string& x, const std::string& y, Sig op, const std::string& z) {
    conjuncts.push_back(F::make_binary(F::make_lvar(SymID(x)), ZEQ,
      F::make_binary(F::make_lvar(SymID(y)), op, F::make_lvar(SymID(z)))));
  }
  void search(const std::string& var_order, const std::string& val_order, const std::vector<std::string>& vars) {
    FSeq search{Allocator{}};
    search.push_back(F::make_nary(battery::string<Allocator>(var_order.data()), FSeq{Allocator{}}));
    search.push_back(F::make_nary(battery::string<Allocator>(val_order.data()), FSeq{Allocator{}}));
    for(const auto& v : vars) {
      search.push_back(F::make_lvar(SymID(v)));
    }
    conjuncts.push_back(F::make_nary(battery::string<Allocator>("search"), std::move(search)));
  }
  void minimize(const std::string& x) {
    conjuncts.push_back(F::make_unary(MINIMIZE, F::make_lvar(SymID(x))));
  }
};

/** Build the conjuncts of a TCN as the roots of a `FormulaArena`. */
template <class Allocator>
struct TCNArenaSink {
  FormulaArena<Allocator>& arena;

  void exists(const std::string& x) {
    arena.push_root(arena.make_exists(SymID(x), Sort<Allocator>(Sort<Allocator>::Int)));
  }
  void bound(const std::string& x, Sig sig, logic_int k) {
    arena.push_root(arena.make(sig, {Ref::var(SymID(x)), arena.make_int(k)}));
  }
  void ternary(const std::string& x, const std::string& y, Sig op, const std::string& z) {
    Ref rhs = arena.make(op, {Ref::var(SymID(y)), Ref::var(SymID(z))});
    arena.push_root(arena.make(ZEQ, {Ref::var(SymID(x)), rhs}));
  }
  void search(const std::string& var_order, const std::string& val_order, const std::vector<std::string>& vars) {
    battery::vector<Ref, Allocator> args(arena.get_allocator());
    args.push_back(arena.make(SymID(var_order), {}, false));
    args.push_back(arena.make(SymID(val_order), {}, false));
    for(const auto& v : vars) {
      args.push_back(Ref::var(SymID(v)));
    }
    arena.push_root(arena.make(SymID("search"), battery::span<const Ref>(args.data(), args.size()), false));
  }
  void minimize(const std::string& x) {
    arena.push_root(arena.make(MINIMIZE, {Ref::var(SymID(x))}));
  }
};

} // namespace impl

/** Parse a Ternary Constraint Network (.tcn) file into a TFormula (see `impl::read_tcn` for the format). */
template <class Allocator>
battery::shared_ptr<TFormula<Allocator>, Allocator>
parse_tcn(const std::string& filename, SolverOutput<Allocator>& output)
{
  using F = TFormula<Allocator>;
  impl::TCNTFormulaSink<Allocator> sink;
  if(!impl::read_tcn(filename, sink)) {
    return nullptr;
  }
  F formula = F::make_nary(AND, std::move(sink.conjuncts));
  return battery::make_shared<F, Allocator>(std::move(formula));
}

/** Parse a Ternary Constraint Network (.tcn) file into the roots of `arena` (see `impl::read_tcn` for the format).
 * \return `false` if the file cannot be read. */
template <class Allocator>
bool parse_tcn(const std::string& filename, FormulaArena<Allocator>& arena, SolverOutput<Allocator>& output) {
  impl::TCNArenaSink<Allocator> sink{arena};
  return impl::read_tcn(filename, sink);
}

} // namespace lala

#endif
