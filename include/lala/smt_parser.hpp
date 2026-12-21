// Copyright 2025 Yi-Nung Tsao, Ching-Yao Tang

#ifndef LALA_PARSING_SMT_PARSER_HPP
#define LALA_PARSING_SMT_PARSER_HPP

#include "peglib.h"
#include <any>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "battery/shared_ptr.hpp"
#include "lala/logic/ast.hpp"
#include "flatzinc_parser.hpp"

namespace lala {

namespace impl {

template <class Allocator>
class SMTParser {
  using allocator_type = Allocator;
  using F = TFormula<allocator_type>;
  using SV = peg::SemanticValues;
  using So = Sort<allocator_type>;
  using FSeq = typename F::Sequence;

  struct DefinedFunction {
    std::vector<std::pair<std::string, So>> params;
    So return_sort;
    F body;
  };

  std::map<std::string, So> ignore_symbol_declaration;                // Symbol name -> sort.
  std::map<std::string, DefinedFunction> ignore_function_declaration; // Function name -> signature and body.
  std::map<std::string, So> ignore_active_func_params;                // Parameters currently in scope while parsing a function body.
  // A name bound by a `let`.
  struct LetBound {
    // The sort is optional: a bound name whose term has no known sort must still hide an outer variable with the same name.
    std::optional<So> sort;
    // Whether the term of the binding is built only from integer literals (see `is_int_literal`): the name then takes the sort of its context, as its term would.
    bool int_literal;
  };
  // Names bound by the `let` expressions whose body is being parsed, innermost `let` last (see `make_let_bindings`).
  std::vector<std::map<std::string, LetBound>> let_scopes;
  using Bindings = std::map<std::string, F>;
 
  bool ignore_variable_declaration;
  bool error;   // If an error was found during parsing.
  bool silent;  // If we do not want to output error messages.

  SolverOutput<Allocator>& output;

 public:
  SMTParser(SolverOutput<Allocator>& output, bool ignore_variable_declaration) : ignore_variable_declaration(ignore_variable_declaration), error(false), silent(false), output(output) {}

  F parse(const std::string& input) {
      peg::parser parser(R"(
        Statements     <- (DeclareConst / DeclareFun / DefineFun / Assertion / Comment)+

        Integer        <- < [+-]?[0-9]+ >
        Real           <- < ('inf' / '-inf' /
                    [+-]?[0-9]+ ('.' [0-9]* ([Ee][+-]?[0-9]+)? / [Ee][+-]?[0-9]+) ) >
        Boolean        <- < 'true' / 'false' >
        Literal        <- Real / Boolean / Integer

        SimpleSymbol   <- < [a-zA-Z_?~!$%^&*+=<>/-][a-zA-Z0-9_?~!$%^&*+=<>/-@.]* >
        QuotedSymbol   <- < '|' (!'|' .)* '|' >
        Symbol         <- QuotedSymbol / SimpleSymbol
        Identifier     <- Symbol
        
        Sort           <- < 'Real' / 'Bool' / 'Int' >
        SortedVars     <- '(' ( '(' Symbol Sort ')' )* ')'

        DeclareConst   <- '(' 'declare-const' Symbol Sort ')'
        DeclareFun     <- '(' 'declare-fun' Symbol '(' ')' Sort ')'
        DefineFun      <- '(' 'define-fun' Symbol SortedVars Sort Term ')'

        BinaryOp       <- < '<=' / '>=' / '=' / '>' / '<' >
        LogicOp        <- < 'and' / 'or' / 'not' / '=>' / 'xor' >
        ArithOp        <- < '+' / '-' / '*' / '/' >

        Arith          <- '(' ArithOp Term+ ')'
        Ite            <- '(' 'ite' Term Term Term ')'
        FunApplication <- '(' Symbol Term+ ')' 
        
        LetBinding     <- '(' Symbol Term ')'
        LetBindings    <- '(' LetBinding+ ')'
        Let            <- '(' 'let' LetBindings Term ')'
        Distinct       <- '(' 'distinct' Term Term+ ')'
        Bound          <- '(' BinaryOp Term Term ')'
        Constraint     <- '(' LogicOp Term+ ')'
        Term           <- Let / Distinct / Constraint / Bound / Ite / Arith / Literal / FunApplication / Identifier
        Assertion      <- '(' 'assert' Term ')'
        
        IgnoredAtom    <- < [^() \n\r\t]+ >
        IgnoredQuoted  <- '"' ( '""' / !'"' . )* '"'
        IgnoredBar     <- '|' (!'|' .)* '|'
        IgnoredSExpr   <- IgnoredQuoted / IgnoredBar / IgnoredAtom / '(' IgnoredSExpr* ')'
        IgnoredCmd     <- '(' ('set-info' / 'set-logic' / 'check-sat' / 'exit') IgnoredSExpr* ')'
        
        ~Comment       <- ';' [^\n\r]* [ \n\r\t]* / IgnoredCmd
        %whitespace    <- [ \n\r\t]*
      )");
    assert(static_cast<bool>(parser) == true);

    parser["Statements"] = [this](const SV& sv) { return make_statements(sv); };
    parser["Integer"] = [](const SV& sv) { return F::make_z(sv.token_to_number<logic_int>()); };
    parser["Real"] = [](const SV& sv) { return F::make_real(impl::string_to_real(sv.token_to_string())); };
    parser["Boolean"] = [](const SV& sv) { return sv.token_to_string() == "true" ? F::make_true() : F::make_false(); };
    parser["SimpleSymbol"] = [](const SV& sv) { return sv.token_to_string(); };
    parser["QuotedSymbol"] = [](const SV& sv) { return sv.token_to_string(); };
    parser["Identifier"] = [this](const SV& sv) { return make_identifier(sv); };
    parser["BinaryOp"] = [](const SV& sv) { return sv.token_to_string(); };
    parser["LogicOp"] = [](const SV& sv) { return sv.token_to_string(); };
    parser["ArithOp"] = [](const SV& sv) { return sv.token_to_string(); };
    parser["Sort"] = [](const SV& sv) { return sv.token_to_string(); };
    parser["DeclareConst"] = [this](const SV& sv) { return make_variable_decl(sv); };
    parser["DeclareFun"] = [this](const SV& sv) { return make_variable_decl(sv); };
    parser["SortedVars"] = [this](const SV& sv) { return make_sorted_vars(sv); };
    parser["DefineFun"] = [this](const SV& sv) { return make_define_fun(sv); };
    parser["LetBinding"] = [this](const SV& sv) { return make_let_binding(sv); };
    parser["LetBindings"] = [this](const SV& sv) { return make_let_bindings(sv); };
    parser["Let"] = [this](const SV& sv) { return make_let(sv); };
    parser["Distinct"] = [this](const SV& sv) { return make_distinct(sv); };
    parser["Ite"] = [this](const SV& sv) { return make_ite(sv); };
    parser["Arith"] = [this](const SV& sv) { return make_arith(sv); };
    parser["FunApplication"] = [this](const SV& sv) { return make_fun_application(sv); };
    parser["Bound"] = [this](const SV& sv) { return make_bound(sv); };
    parser["Constraint"] = [this](const SV& sv) { return make_constraint(sv); };

    F smt_formulas;
    let_scopes.clear();
    bool parsed = parser.parse(input.c_str(), smt_formulas);
    // Every scope opened by `LetBindings` is closed by `Let`, unless the parsing failed inside the body of a `let`.
    assert(!parsed || let_scopes.empty());
    if (parsed && !error) {
      return smt_formulas;
    }
    else {
      std::cerr << "SMT parsing is failed." << std::endl;
      return F::make_false();
    }
  }

 private:
  static F f(const std::any& any) { return std::any_cast<F>(any); }

  F make_error(const SV& sv, const std::string& msg) {
    if (!silent) {
      std::cerr << sv.line_info().first << ":" << sv.line_info().second << ":"
                << msg << std::endl;
    }
    error = true;

    return F::make_false();
  }

  So get_sort_type(const std::string& sort_name) const {
    if (sort_name == "Int") {
      return So(So::Int);
    }
    if (sort_name == "Real") {
      return So(So::Real);
    }
    assert(sort_name == "Bool");
    return So(So::Bool);
  }

  F make_variable_decl(const SV& sv) {
    // Expected semantic values: [Symbol, Sort].
    std::string name = std::any_cast<std::string>(sv[0]);
    // Check if the variable name is already used by a declared symbol or a defined function.
    if (ignore_symbol_declaration.contains(name) || ignore_function_declaration.contains(name)) {
      return make_error(sv, "Symbol `" + name + "` already declared.");
    }

    std::string sort_name = std::any_cast<std::string>(sv[1]);
    // Get the corresponding sort type object
    So var_sort = get_sort_type(sort_name);

    // The sort is recorded even when the declaration is ignored, so the terms over this variable use the symbols of its sort (e.g., `RLEQ` or `ZLEQ`).
    ignore_symbol_declaration.emplace(name, var_sort);
    if (ignore_variable_declaration) {
      return F::make_true();
    }
    output.add_var(name);
    return F::make_exists(UNTYPED, SymID(name), std::move(var_sort));
  }

  std::vector<std::pair<std::string, So>> make_sorted_vars(const SV& sv) {
    // Expected semantic values: [Symbol, Sort, Symbol, Sort, ...].
    // Each adjacent pair describes one function parameter from the SMT sorted-var list.
    std::vector<std::pair<std::string, So>> params;
    ignore_active_func_params.clear();

    for (size_t i = 0; i < sv.size(); i += 2) {
      auto var_name = std::any_cast<std::string>(sv[i]);
      auto sort_name = std::any_cast<std::string>(sv[i + 1]);

      if (ignore_active_func_params.contains(var_name)) {
        // SMT-LIB does not explicitly require define-fun parameters to be distinct.
        // This parser rejects duplicates because its substitution map is keyed by parameter name and cannot represent shadowed parameters correctly.
        make_error(sv, "Duplicate function parameter `" + var_name + "`.");
        return {};
      }

      So var_sort = get_sort_type(sort_name);
      ignore_active_func_params.emplace(var_name, var_sort);
      params.emplace_back(std::move(var_name), std::move(var_sort));
    }
    return params;
  }

  F make_define_fun(const SV& sv) {
    // Expected semantic values: [Symbol(function name), SortedVarList(params), Sort(return sort), Term(body)].
    // The grammar has already parsed the parameter list before the body, so ignore_active_func_params was available while the body was being built.
    auto fun_name = std::any_cast<std::string>(sv[0]);
    auto params = std::any_cast<std::vector<std::pair<std::string, So>>>(sv[1]);
    auto return_sort = get_sort_type(std::any_cast<std::string>(sv[2]));
    F body = f(sv[3]);
    // The integer literals of a body of sort Real are converted to real numbers, e.g., (define-fun one () Real 1).
    if (return_sort.is_real()) {
      body = to_real(std::move(body));
    }

    // The parameter scope is only needed while parsing the body.
    ignore_active_func_params.clear();

    if (ignore_symbol_declaration.contains(fun_name) || ignore_function_declaration.contains(fun_name)) {
      return make_error(sv, "Symbol `" + fun_name + "` already declared.");
    }

    // A define-fun command does not add an assertion directly in this parser.
    // It is stored as a named macro-like definition and expand applications in make_apply_fun().
    ignore_function_declaration.emplace(fun_name, DefinedFunction{
      std::move(params),
      std::move(return_sort),
      std::move(body)
    });
    return F::make_true();
  }

  F make_identifier(const SV& sv) {
    auto name = std::any_cast<std::string>(sv[0]);

    // Function parameters are scoped only while parsing the function body.
    if (ignore_active_func_params.contains(name)) {
      return F::make_lvar(UNTYPED, SymID(name));
    }

    auto fun_it = ignore_function_declaration.find(name);
    // A bare symbol that is not a defined function is treated as a logical variable.
    if (fun_it == ignore_function_declaration.end()) {
      return F::make_lvar(UNTYPED, SymID(name));
    }
    // Identifier only handles bare symbols. 
    // A defined function with parameters must be parsed through FunApplication, where its arguments are available.
    if (!fun_it->second.params.empty()) {
      return make_error(sv, "Function `" + name + "` expects arguments.");
    }
    return fun_it->second.body;
  }

  // Substitute a map of symbolic bindings inside a formula body.
  F substitute_bindings(F body, const std::map<std::string, F>& bindings) {
    if (bindings.empty()) {
      return body;
    }
    // Modify body in-place: body is owned by this function (taken by value), inplace_map visits only leaf nodes and replaces them directly
    body.inplace_map(
      [&bindings](F& leaf, const F&) {
        if (leaf.is(F::LV)) {
          auto it = bindings.find(std::string(leaf.lv().data()));
          if (it != bindings.end()) {
            leaf = it->second;
          }
        }
      }
    );
    return body;
  }

  F make_fun_application(const SV& sv) {
    // Expected semantic values: [Symbol(function name), Term(arg1), Term(arg2), ...].
    auto callee = std::any_cast<std::string>(sv[0]);
    auto fun_it = ignore_function_declaration.find(callee);
    if (fun_it == ignore_function_declaration.end()) {
      return make_error(sv, "Undefined function `" + callee + "`.");
    }

    const DefinedFunction& fun = fun_it->second;
    const size_t actual_arity = sv.size() - 1;
    if (actual_arity != fun.params.size()) {
      return make_error(
        sv,
        "Function `" + callee + "` expects " + std::to_string(fun.params.size()) +
        " arguments but got " + std::to_string(actual_arity) + "."
      );
    }

    std::map<std::string, F> bindings;
    for (size_t i = 0; i < fun.params.size(); ++i) {
      // fun.params[i].first is the param name, and sv[i + 1] is the corresponding argument formula.
      // The integer literals passed to a parameter of sort Real are converted to real numbers.
      bindings.emplace(fun.params[i].first, operand(sv, i + 1, fun.params[i].second.is_real()));
    }
    return substitute_bindings(fun.body, bindings);
  }

  // The scope of a `let` is its body. Actions run when their rule completes, so:
  //  - `LetBindings` completes after the bindings and before the body: `make_let_bindings` opens the scope.
  //  - `Let` completes after the body: `make_let` closes the scope.
  // An inner `let` completes before the outer one, so the scopes form a stack and the innermost `let` is on top.

  std::pair<std::string, F> make_let_binding(const SV& sv) {
    // Expected semantic values: [Symbol, Term].
    return {std::any_cast<std::string>(sv[0]), f(sv[1])};
  }

  Bindings make_let_bindings(const SV& sv) {
    // Expected semantic values: [LetBinding, LetBinding, ...].
    Bindings bindings;
    std::map<std::string, LetBound> scope;
    for (size_t i = 0; i < sv.size(); ++i) {
      auto [name, term] = std::any_cast<std::pair<std::string, F>>(sv[i]);
      if (bindings.contains(name)) {
        make_error(sv, "Duplicate `let` binding `" + name + "`.");
        continue;
      }
      // The bindings are analysed before the scope is opened: the term of a binding does not see the other bindings of the same `let`, since SMT-LIB's `let` is parallel.
      LetBound bound{sort_of(term), is_int_literal(term)};
      scope.emplace(name, std::move(bound));
      bindings.emplace(std::move(name), std::move(term));
    }
    let_scopes.push_back(std::move(scope));
    return bindings;
  }

  F make_let(const SV& sv) {
    // Expected semantic values: [LetBindings, Term(body)].
    auto bindings = std::any_cast<Bindings>(sv[0]);
    // The body is built, so the scope of the bindings is closed.
    assert(!let_scopes.empty());
    bool has_int_literal = false;
    for (const auto& [name, bound] : let_scopes.back()) {
      has_int_literal = has_int_literal || bound.int_literal;
    }
    let_scopes.pop_back();
    // The let bindings are substituted in the body.
    F body = substitute_bindings(f(sv[1]), bindings);
    // The names bound to integer literals were not converted to real numbers in the body (see `to_real`): their terms are converted now that they are substituted.
    if (has_int_literal) {
      convert_int_literals(body);
    }
    return body;
  }

  F make_ite(const SV& sv) {
    // Expected semantic values: [Term(condition), Term(then), Term(else)].
    FSeq seq;
    seq.push_back(f(sv[0]));
    seq.push_back(f(sv[1]));
    seq.push_back(f(sv[2]));
    // The integer literals of a branch take the sort of the other branch, e.g., (ite c 1 2.5) is over real numbers.
    // If the sort of the branches is not known yet, the integer literals are converted later, when the `ite` is the operand of a real operation (see `operand`).
    auto sort = common_sort(seq, 1);
    if (sort.has_value() && sort->is_real()) {
      seq[1] = to_real(std::move(seq[1]));
      seq[2] = to_real(std::move(seq[2]));
    }
    return F::make_nary(ITE, std::move(seq));
  }

  // SMT-LIB n-ary `distinct` means every pair of operands is different.
  // The disequality symbols are binary, so n-ary `distinct` must be expanded into an AND of pairwise binary disequalities.
  F make_distinct(const SV& sv) {
    // Expected semantic values: [Term1, Term2, ...].
    const So sort = operands_sort(sv, 0);
    const bool real = sort.is_real();
    auto neq = comparison_of(NEQ, sort);
    assert(neq.has_value()); // A disequality exists for every sort.

    if (sv.size() == 2) {
      return F::make_binary(operand(sv, 0, real), *neq, operand(sv, 1, real));
    }

    // To prevent repeatedly calling f(sv[i]) when building pairwise disequalities, a list of terms for all operands is built first.
    FSeq seq;
    for (size_t i = 0; i < sv.size(); ++i) {
      seq.push_back(operand(sv, i, real));
    }

    FSeq pairwise;
    for (size_t i = 0; i < seq.size(); ++i) {
      for (size_t j = i + 1; j < seq.size(); ++j) {
        pairwise.push_back(F::make_binary(seq[i], *neq, seq[j]));
      }
    }

    return F::make_nary(AND, std::move(pairwise));
  }

  /** The innermost `let` binding of `name` whose body is being parsed, or `nullptr` if `name` is not bound by a `let`.
   * An inner `let` hides an outer one. */
  const LetBound* find_let_bound(const std::string& name) const {
    for (auto scope = let_scopes.rbegin(); scope != let_scopes.rend(); ++scope) {
      auto bound_it = scope->find(name);
      if (bound_it != scope->end()) {
        return &bound_it->second;
      }
    }
    return nullptr;
  }

  /** The sort of the term `t` if it can be recovered: from the term itself (constants, symbols with a fixed result sort), or from the sort of a `let` binding, a function parameter or a declared variable in scope. */
  std::optional<So> sort_of(const F& t) const {
    if (t.is(F::LV)) {
      const std::string& name = t.lv().str();
      // A name bound by a `let` hides the function parameters and the declared variables with the same name.
      if (const LetBound* bound = find_let_bound(name)) {
        return bound->sort; // May be `{}`: the name is bound, but the sort of its term is unknown.
      }
      auto param_it = ignore_active_func_params.find(name);
      if (param_it != ignore_active_func_params.end()) {
        return param_it->second;
      }
      auto var_it = ignore_symbol_declaration.find(name);
      if (var_it != ignore_symbol_declaration.end()) {
        return var_it->second;
      }
      return {};
    }
    if (t.is(F::Seq)) {
      auto res = result_sort_of<allocator_type>(t.sig());
      if (res.has_value()) {
        return res;
      }
      // The sort of `ITE(c, a, b)` is the sort of `a` and `b`.
      if (t.sig() == ITE) {
        return common_sort(t.seq(), 1);
      }
      for (size_t i = 0; i < t.seq().size(); ++i) {
        auto sub = sort_of(t.seq(i));
        if (sub.has_value()) {
          return sub;
        }
      }
      return {};
    }
    return t.sort();
  }

  /** The real arithmetic symbol corresponding to the integer arithmetic symbol `sig` produced by this parser (`{}` otherwise). */
  static std::optional<Sig> real_arith_of(Sig sig) {
    switch (sig) {
      case ZNEG: return RNEG;
      case ZADD: return RADD;
      case ZSUB: return RSUB;
      case ZMUL: return RMUL;
      default: return {};
    }
  }

  /** A term built only from integer literals: an integer literal, a name bound by a `let` to such a term, an `ite` whose two branches are such terms, or `+`, `-`, `*` over such terms, e.g., `(- (ite c 1 2))`.
   * Integer literals take the sort of the terms they are combined with (see `common_sort`). */
  bool is_int_literal(const F& t) const {
    if (t.is(F::Z)) {
      return true;
    }
    if (t.is(F::LV)) {
      const LetBound* bound = find_let_bound(t.lv().str());
      return bound != nullptr && bound->int_literal;
    }
    if (!t.is(F::Seq)) {
      return false;
    }
    if (t.sig() == ITE) {
      return t.seq().size() == 3 && is_int_literal(t.seq(1)) && is_int_literal(t.seq(2));
    }
    if (!real_arith_of(t.sig()).has_value()) {
      return false;
    }
    for (size_t i = 0; i < t.seq().size(); ++i) {
      if (!is_int_literal(t.seq(i))) {
        return false;
      }
    }
    return true;
  }

  /** The sort shared by the terms `ts[from..]` (the operands of an arithmetic operation or a comparison, or the branches of an `ite`).
   * Integer literals take the sort of the other terms, as numerals do in the SMT-LIB logics of real arithmetic (see `to_real`).
   * Hence the first term with a known sort, other than an integer literal, decides.
   * If the terms are all integer literals, their sort is `Int`; otherwise, if no term has a known sort, it is `{}`. */
  template <class Terms>
  std::optional<So> common_sort(const Terms& ts, size_t from) const {
    bool only_int_literals = true;
    for (size_t i = from; i < ts.size(); ++i) {
      if (is_int_literal(ts[i])) {
        continue;
      }
      only_int_literals = false;
      auto sort = sort_of(ts[i]);
      if (sort.has_value()) {
        return sort;
      }
    }
    if (only_int_literals && from < ts.size()) {
      return So(So::Int);
    }
    return {};
  }

  /** The sort of the operands `sv[from..]` of an arithmetic operation or a comparison (see `common_sort`).
   * If no operand has a known sort, we default to real numbers. */
  So operands_sort(const SV& sv, size_t from) const {
    FSeq operands;
    for (size_t i = from; i < sv.size(); ++i) {
      operands.push_back(f(sv[i]));
    }
    auto sort = common_sort(operands, 0);
    return sort.has_value() ? std::move(*sort) : So(So::Real);
  }

  /** Converts a term built only from integer literals (see `is_int_literal`) to real numbers; other terms are returned unchanged.
   * A real constant is the smallest interval of floating-point numbers containing the integer (exact up to 2^53). */
  F to_real(F t) const {
    if (!is_int_literal(t)) {
      return t;
    }
    if (t.is(F::Z)) {
      return F::make_real(impl::string_to_real(std::to_string(t.z())));
    }
    if (t.is(F::LV)) {
      // A name bound by a `let` to integer literals: its term is converted by `convert_int_literals` once it is substituted by `make_let`.
      // Copying the term here instead would be wrong if the term contains a name bound again by a `let` between the binding and here.
      return t;
    }
    const size_t from = (t.sig() == ITE ? 1 : 0); // The condition of `ite` is not converted.
    for (size_t i = from; i < t.seq().size(); ++i) {
      t.seq(i) = to_real(std::move(t.seq(i)));
    }
    if (t.sig() != ITE) {
      t.sig() = *real_arith_of(t.sig());
    }
    return t;
  }

  /** Converts to real numbers the terms built only from integer literals (see `is_int_literal`) that are operands of a real operation or branches of a real `ite` in `t`.
   * It is applied to the body of a `let` once its bindings are substituted, since the names bound to integer literals are not converted while parsing the body (see `to_real`). */
  void convert_int_literals(F& t) const {
    if (!t.is(F::Seq)) {
      return;
    }
    const Sig sig = t.sig();
    bool real = is_r_arith(sig) || is_r_comparison(sig);
    size_t from = 0;
    if (sig == ITE && t.seq().size() == 3) {
      from = 1; // The condition of `ite` is not converted.
      auto sort = common_sort(t.seq(), 1);
      real = sort.has_value() && sort->is_real();
    }
    for (size_t i = 0; i < t.seq().size(); ++i) {
      if (real && i >= from) {
        t.seq(i) = to_real(std::move(t.seq(i)));
      }
      convert_int_literals(t.seq(i));
    }
  }

  /** The operand `sv[i]`, whose integer literals are converted to real constants when `real` holds. */
  F operand(const SV& sv, size_t i, bool real) const {
    return real ? to_real(f(sv[i])) : f(sv[i]);
  }

  /** Instantiates the comparison `op` (`EQ`, `NEQ`, `LEQ`, `GEQ`, `LT` or `GT`) at the sort of its operands.
   * Over Booleans, only the equality (`EQUIV`) and the disequality (`XOR`) exist; the other comparisons return `{}`.
   * Over integers and real numbers, it is the `Z*` or `R*` comparison. */
  static std::optional<Sig> comparison_of(Sig op, const So& sort) {
    if (sort.is_bool()) {
      if (op == EQ) { return EQUIV; }
      if (op == NEQ) { return XOR; }
      return {};
    }
    const bool real = !sort.is_int();
    switch (op) {
      case EQ: return real ? REQ : ZEQ;
      case NEQ: return real ? RNEQ : ZNEQ;
      case LEQ: return real ? RLEQ : ZLEQ;
      case GEQ: return real ? RGEQ : ZGEQ;
      case LT: return real ? RLT : ZLT;
      case GT: return real ? RGT : ZGT;
      default: assert(false); return {};
    }
  }

  F make_arith(const SV& sv) {
    auto arith_operator = std::any_cast<std::string>(sv[0]);
    const bool real = !operands_sort(sv, 1).is_int();

    Sig sig;
    if (arith_operator == "+") {
      // for unary add
      if (sv.size() == 2) {
        return operand(sv, 1, real);
      }
      sig = real ? RADD : ZADD;
    }
    else if (arith_operator == "-") {
      // Negative is represented as a unary operator in AST.
      if (sv.size() == 2) {
        F x = operand(sv, 1, real);
        // SMT-LIB numerals are non-negative, so negative constants are written `(- 5)` or `(- 2.5)`: we fold them into a constant.
        if (x.is(F::Z)) {
          return F::make_z(-x.z());
        }
        if (x.is(F::R)) {
          return F::make_real(-battery::get<1>(x.r()), -battery::get<0>(x.r()));
        }
        return F::make_unary(real ? RNEG : ZNEG, std::move(x));
      }
      // `ZSUB` and `RSUB` are binary, and SMT-LIB subtraction is left-associative: (- a b c) == (- (- a b) c).
      const Sig sub = real ? RSUB : ZSUB;
      F difference = operand(sv, 1, real);
      for (size_t i = 2; i < sv.size(); ++i) {
        difference = F::make_binary(std::move(difference), sub, operand(sv, i, real));
      }
      return difference;
    }
    else if (arith_operator == "*") {
      sig = real ? RMUL : ZMUL;
    }
    else if (arith_operator == "/") {
      // In SMT-LIB, `/` is the division over real numbers (integer division is `div`).
      if (sv.size() != 3) {
        return make_error(sv, "`/` expects exactly two operands.");
      }
      return F::make_binary(operand(sv, 1, true), RDIV, operand(sv, 2, true));
    }

    if (sv.size() < 3) {
      return make_error(sv, "`" + arith_operator + "` expects at least two operands.");
    }

    FSeq seq;
    for (size_t i = 1; i < sv.size(); ++i) {
      seq.push_back(operand(sv, i, real));
    }

    return F::make_nary(sig, std::move(seq));
  }

  F make_bound(const SV& sv) {
    auto binary_operator = std::any_cast<std::string>(sv[0]);
    Sig op;
    if (binary_operator == "=") op = EQ;
    else if (binary_operator == "<=") op = LEQ;
    else if (binary_operator == ">=") op = GEQ;
    else if (binary_operator == ">") op = GT;
    else op = LT;

    const So sort = operands_sort(sv, 1);
    auto sig = comparison_of(op, sort);
    if (!sig.has_value()) {
      return make_error(sv, "`" + binary_operator + "` expects operands of sort Int or Real.");
    }
    const bool real = sort.is_real();
    return F::make_binary(operand(sv, 1, real), *sig, operand(sv, 2, real));
  }

  F make_constraint(const SV& sv) {
    auto logic_operator = std::any_cast<std::string>(sv[0]);

    Sig sig;
    if (logic_operator == "not") {
      if (sv.size() != 2) {
        return make_error(sv, "`not` expects exactly one argument.");
      }
      return F::make_unary(NOT, f(sv[1]));
    }
    else if (logic_operator == "and") sig = AND;
    else if (logic_operator == "or") sig = OR;
    else if (logic_operator == "xor") sig = XOR;
    else if (logic_operator == "=>") {
      // Implication is right-associative and SMT allows n-ary syntax for right-associative op (=> a b c) == (=> a (=> b c))
      F implication = f(sv[sv.size() - 1]);
      for (size_t i = sv.size() - 2; i >= 1; --i) {
        implication = F::make_binary(f(sv[i]), IMPLY, std::move(implication));
      }
      return implication;
    }

    FSeq seq;
    for (size_t i = 1; i < sv.size(); ++i) {
      seq.push_back(f(sv[i]));
    }

    return F::make_nary(sig, std::move(seq));
  }

  F make_statements(const SV& sv) {
    if (sv.size() == 1) {
      return f(sv[0]);
    }
    else {
      FSeq children;
      for (size_t i = 0; i < sv.size(); ++i) {
        F formula = f(sv[i]);
        if (!formula.is_true()) {
          children.push_back(formula);
        }
      }
      return F::make_nary(AND, std::move(children));
    }
  }
};
}  // namespace impl

template <class Allocator>
TFormula<Allocator> parse_smt_str(const std::string& input, SolverOutput<Allocator>& output, bool ignore_variable_declaration = false) {
  impl::SMTParser<Allocator> parser(output, ignore_variable_declaration);
  return parser.parse(input);
}

template <class Allocator>
TFormula<Allocator> parse_smt(const std::string& filename, SolverOutput<Allocator>& output, bool ignore_variable_declaration) {
  std::ifstream t(filename);
  if (t.is_open()) {
    std::string input((std::istreambuf_iterator<char>(t)),
                      std::istreambuf_iterator<char>());
    return parse_smt_str<Allocator>(input, output, ignore_variable_declaration);
  }
  else {
    std::cerr << "File `" << filename << "` does not exists." << std::endl;
  }
  return TFormula<Allocator>::make_false();
}

}  // namespace lala

#endif