// Copyright 2022 Pierre Talbot

#ifndef LALA_PARSING_FLATZINC_PARSER_HPP
#define LALA_PARSING_FLATZINC_PARSER_HPP

#include "peglib.h"
#include <cassert>
#include <cstdlib>
#include <string>
#include <istream>
#include <fstream>
#include <streambuf>
#include <iostream>
#include <cfenv>
#include <set>
#include <unordered_map>
#include <cinttypes>
#include "battery/shared_ptr.hpp"
#include "lala/logic/ast.hpp"
#include "lala/logic/algorithm.hpp"
#include "solver_output.hpp"
#include "integer_literal.hpp"

namespace lala {

/** The abstract types given explicitly to variables with the annotation `abstract(n)`.
 * A variable that is not in the table is untyped: the interpretation decides where it is declared. */
using AbstractTypes = std::unordered_map<SymID, AType>;

namespace impl {

/** Unfortunately, I'm really not sure this function works in all cases due to compiler bugs with rounding modes... */
inline logic_real string_to_real(const std::string& s) {
  #if !defined(__GNUC__) && !defined(_MSC_VER)
    #pragma STDC FENV_ACCESS ON
  #endif
  int old = std::fegetround();
  int r = std::fesetround(FE_DOWNWARD);
  assert(r == 0);
  double lb = std::strtod(s.c_str(), nullptr);
  r = std::fesetround(FE_UPWARD);
  assert(r == 0);
  double ub = std::strtod(s.c_str(), nullptr);
  std::fesetround(old);
  return battery::make_tuple(lb, ub);
}

/** The PEG grammar of FlatZinc. */
inline const char* flatzinc_grammar() {
  return R"(
      Statements  <- (PredicateDecl / VariableDecl / VarArrayDecl / ParameterDecl / ConstraintDecl / SolveItem / Comment)+

      Literal      <- Boolean / Real / Integer / ArrayAccess / VariableLit / Set
      RangeLiteral <- SetRange / Literal
      InnerRangeLiteral <- InnerSetRange / Literal

      VariableLit <- Identifier
      Identifier  <- < [a-zA-Z_][a-zA-Z0-9_]* >
      Boolean     <- < 'true' / 'false' >
      Real        <- < (
           'inf'
         / '-inf'
         / [+-]? [0-9]+ (('.' (&'..' / !'.') [0-9]*) / ([Ee][+-]?[0-9]+)) ) >
      Integer     <- < [+-]? [0-9]+ >
      Set         <- '{' '}' / '{' InnerRangeLiteral (',' InnerRangeLiteral)* '}'
      InnerSetRange    <- Literal '..' Literal
      SetRange <- InnerSetRange
      ArrayAccess <- Identifier '[' (VariableLit / Integer) ']'

      VariableDecl <- 'var' ValueType ':' Identifier Annotations ('=' Literal)? ';'
      VarArrayDecl <- 'array' '[' IndexSet ']' 'of' 'var' ValueType ':' Identifier Annotations ('=' LiteralArray)? ';'

      SetValue <- 'set' 'of' (SetRange / Set)

      ValueType <- Type
                / SetValue
                / SetRange
                / Set

      IntType <- 'int'
      RealType <- 'float' / 'real'
      BoolType <- 'bool'
      SetType <- 'set' 'of' Type
      Type <- IntType / RealType / BoolType / SetType

      Annotation <- Identifier ('(' Parameter (',' Parameter)* ')')?
      Annotations <- ('::'  Annotation)*

      ConstraintDecl <- 'constraint' (PredicateCall / Boolean) Annotations ';'

      LiteralInExpression <- RangeLiteral !'('
      FunctionCall <-  Identifier '(' Parameter (',' Parameter )* ')'
      Parameter <- LiteralInExpression / FunctionCall / LiteralArray
      PredicateCall <- Identifier '(' Parameter (',' Parameter)* ')'

      PredicateDecl <- 'predicate' Identifier '(' (!')' .)* ')' ';'

      MinimizeItem <- 'minimize' RangeLiteral
      MaximizeItem <- 'maximize' RangeLiteral
      SatisfyItem <- 'satisfy'
      SolveItem <- 'solve' SearchAnnotations (MinimizeItem / MaximizeItem / SatisfyItem) ';'

      SearchAnnotations <- ('::' SearchAnnotation)*
      SearchAnnotation <- SeqSearch / BaseSearch
      SeqSearch <- 'seq_search' '(' '[' SearchAnnotation (',' SearchAnnotation)* ']' ')'
      BaseSearch <- ('int_search' / 'bool_search' / 'set_search') '(' (VariableLit / LiteralArray) ',' Identifier ',' Identifier ',' Identifier ')'

      LiteralArray <- '[]' / '[' RangeLiteral (',' RangeLiteral)* ']'
      ParameterExpr <- RangeLiteral / LiteralArray
      IndexSet <- '1' '..' Integer
      ArrayType <- 'array' '[' IndexSet ']' 'of' Type
      ParameterType <- Type / ArrayType
      ParameterDecl <- ParameterType ':' Identifier '=' ParameterExpr ';'

      ~Comment    <- '%' [^\n\r]* [ \n\r\t]*
      %whitespace <- [ \n\r\t]*
    )";
}

/** A FlatZinc parser building the formula directly in a `FormulaArena`: the statements of the model are added to the roots of the arena.
 * A parameter is a single term shared by all the constraints using it. */
template <class Allocator>
class FlatZincArenaParser {
  using allocator_type = Allocator;
  using arena_type = FormulaArena<allocator_type>;
  using SV = peg::SemanticValues;
  using So = Sort<allocator_type>;
  using Itv = battery::tuple<Term, Term>;
  using Terms = battery::vector<Term, allocator_type>;

  arena_type& arena;
  std::map<std::string, Term> params; // Name and value of the parameters occuring in the model.
  std::map<std::string, int> arrays; // Size of all named arrays (parameters and variables).
  bool error; // If an error was found during parsing.
  bool has_infinite_literal; // If an integer literal of the model is not representable in 64 bits (see `make_integer`).
  bool silent; // If we do not want to output error messages.
  SolverOutput<Allocator>& output;
  AbstractTypes& abstract_types;

  // Contains all the annotations ignored.
  // It is used to avoid printing an error message more than once per annotation.
  std::set<std::string> ignored_annotations;

  enum class TableKind {
    PLAIN,
    SHORT,
    COMPRESSED,
    BASIC
  };

public:
  FlatZincArenaParser(arena_type& arena, SolverOutput<Allocator>& output, AbstractTypes& abstract_types):
    arena(arena), error(false), has_infinite_literal(false), silent(false), output(output), abstract_types(abstract_types) {}

  /** Parse `input` and add its statements to the roots of the arena (the statements `true` are omitted).
   * \return `false` if the input could not be parsed; the content of the arena is then unspecified. */
  bool parse(const std::string& input) {
    peg::parser parser(flatzinc_grammar());

    assert(static_cast<bool>(parser) == true);

    parser["Integer"] = [this](const SV &sv) { return make_integer(sv); };
    parser["Real"] = [this](const SV &sv) {
      auto r = string_to_real(sv.token_to_string());
      return arena.make_real(battery::get<0>(r), battery::get<1>(r));
    };
    parser["Boolean"] = [](const SV &sv) { return Term::boolean(sv.token_to_string() == "true"); };
    parser["Identifier"] = [](const SV &sv) { return sv.token_to_string(); };
    parser["Set"] = [this](const SV &sv) { return make_set_literal(sv); };
    parser["InnerSetRange"] = [](const SV &sv) { return battery::make_tuple(term(sv[0]), term(sv[1])); };
    parser["SetRange"] = [this](const SV &sv) {
      auto range = itv(sv[0]);
      return arena.make_set({battery::get<0>(range), battery::get<1>(range)});
    };
    parser["ArrayAccess"] = [this](const SV &sv) { return make_access_literal(sv); };
    parser["LiteralArray"] = [](const SV &sv) { return sv; };
    parser["ParameterDecl"] = [this] (const SV &sv) { return make_parameter_decl(sv); };
    parser["PredicateDecl"] = [] (const SV &sv) { return Term::boolean(true); };
    parser["VariableLit"] = [](const SV &sv) { return Term::var(SymID(std::any_cast<std::string>(sv[0]))); };
    parser["IntType"] = [](const SV &sv) { return So(So::Int); };
    parser["RealType"] = [](const SV &sv) { return So(So::Real); };
    parser["BoolType"] = [](const SV &sv) { return So(So::Bool); };
    parser["SetType"] = [](const SV &sv) { return So(So::Set, std::any_cast<So>(sv[0])); };
    parser["Annotations"] = [](const SV &sv) { return sv; };
    parser["Annotation"] = [](const SV &sv) { return sv; };
    // When we have `var set of 1..5: s;`, what it means is that `s in {}..{1..5}`, i.e., a set between {} and {1..5}.
    parser["SetValue"] = [this](const SV &sv) { return arena.make_set({make_empty_set(), term(sv[0])}); };
    parser["VariableDecl"] = [this](const SV &sv) { return make_variable_init_decl(sv); };
    parser["VarArrayDecl"] = [this](const SV &sv) { return make_variable_array_decl(sv); };
    parser["ConstraintDecl"] = [this](const SV &sv) { return update_with_annotations(sv, relax_infinite_bounds(sv, term(sv[0])), std::any_cast<SV>(sv[1])); };
    parser["FunctionCall"] = [this](const SV &sv) { return function_call(sv); };
    parser["PredicateCall"] = [this](const SV &sv) { return predicate_call(sv); };
    parser["Statements"] = [this](const SV &sv) { make_statements(sv); };
    parser["MinimizeItem"] = [this](const SV &sv) { return arena.make(sig::MINIMIZE, {check_finite(sv, term(sv[0]))}); };
    parser["MaximizeItem"] = [this](const SV &sv) { return arena.make(sig::MAXIMIZE, {check_finite(sv, term(sv[0]))}); };
    parser["SatisfyItem"] = [](const SV &sv) { return Term::boolean(true); };
    parser["SolveItem"] = [this](const SV &sv) { return make_solve_item(sv);};
    parser["SearchAnnotations"] = [this](const SV &sv) { return make_search_annotations(sv);};
    parser["BaseSearch"] = [this](const SV &sv) { return make_base_search(sv);};
    parser["SeqSearch"] = [this](const SV &sv) { return make_seq_search(sv);};
    parser.set_logger([](size_t line, size_t col, const std::string& msg, const std::string &rule) {
      std::cerr << line << ":" << col << ": " << msg << "\n";
    });

    return parser.parse(input.c_str()) && !error;
  }

  private:
    static Term term(const std::any& any) {
      return std::any_cast<Term>(any);
    }

    static Itv itv(const std::any& any) {
      return std::any_cast<Itv>(any);
    }

    Terms make_terms() const {
      return Terms(arena.get_allocator());
    }

    /** `op(children...)`, the children `op(...)` are merged into the new term if `op` is a built-in associative symbol (an extended symbol, e.g. `SymID("search")`, is never flattened). */
    Term make(SymID op, const Terms& children) {
      return arena.make(op, battery::span<const Term>(children.data(), children.size()));
    }

    Term make_empty_set() {
      return arena.make_set(battery::span<const Term>());
    }

    Term make_error(const SV& sv, const std::string& msg) {
      if(!silent) {
        std::cerr << sv.line_info().first << ":" << sv.line_info().second << ":" << msg << std::endl;
      }
      error = true;
      return Term::boolean(false);
    }

    Term make_arity_error(const SV& sv, SymID sig, int expected, int obtained) {
      return make_error(sv, "The symbol `" + std::string(string_of_sig(sig)) +
        "` expects `" + std::to_string(expected) + "` parameters" +
        ", but we got `" + std::to_string(obtained) + "` parameters.");
    }

    /** An integer that is not representable in 64 bits is mapped to an infinity.
     * It is only supported as a bound that does not constrain the variable, see `relax_infinite_bounds`. */
    Term make_integer(const SV& sv) {
      logic_int k = 0;
      if(!impl::parse_integer(sv.token(), k)) {
        return make_error(sv, "Invalid integer `" + sv.token_to_string() + "`.");
      }
      has_infinite_literal |= impl::is_infinite(k);
      return arena.make_int(k);
    }

    bool is_infinite(Term t, logic_int infinity) const {
      return arena.is_int(t) && arena.int_value(t) == infinity;
    }

    bool contains_infinity(Term t) const {
      if(is_infinite(t, impl::minus_infinity) || is_infinite(t, impl::plus_infinity)) {
        return true;
      }
      if(arena.is_app(t) || arena.is_set(t)) {
        for(Term child : arena.children(t)) {
          if(contains_infinity(child)) { return true; }
        }
      }
      return false;
    }

    /** Replacing an integer by an infinity is not sound in general (e.g., `x = 10^30`), hence we reject the formula. */
    Term check_finite(const SV& sv, Term t) {
      if(has_infinite_literal && contains_infinity(t)) {
        return make_error(sv, "An integer that is not representable in 64 bits is only supported as a lower bound (if negative) or an upper bound (if positive) of a variable.");
      }
      return t;
    }

    /** Remove the infinite bounds of a constraint `x in {[l1..u1], ..., [lN..uN]}`, `x <= u` or `l <= x` that must be satisfied.
     * A 64-bit integer is always smaller than plus infinity, and greater than minus infinity: no representable solution is added or removed. */
    Term relax_infinite_bounds(const SV& sv, Term t) {
      if(!has_infinite_literal || !contains_infinity(t)) {
        return t;
      }
      if(arena.is_app_of(t, sig::IN) && arena.is_set(arena.child(t, 1))) {
        Term x = arena.child(t, 0);
        Term set = arena.child(t, 1);
        if(contains_infinity(x)) {
          return check_finite(sv, t);
        }
        Terms intervals = make_terms();
        for(size_t i = 0; i < arena.arity(set); ++i) {
          Term l = arena.child(set, 2*i);
          Term u = arena.child(set, 2*i + 1);
          bool no_lb = is_infinite(l, impl::minus_infinity);
          bool no_ub = is_infinite(u, impl::plus_infinity);
          if(no_lb && no_ub) {
            return Term::boolean(true);
          }
          if(arena.equal(l, u)) {
            intervals.push_back(arena.make(sig::ZEQ, {x, l}));
            continue;
          }
          Term geq = arena.make(sig::ZGEQ, {x, l});
          Term leq = arena.make(sig::ZLEQ, {x, u});
          intervals.push_back(no_lb ? leq : (no_ub ? geq : arena.make(sig::AND, {geq, leq})));
        }
        return check_finite(sv, intervals.size() == 1 ? intervals[0] : make(sig::OR, intervals));
      }
      if((arena.is_app_of(t, sig::ZLEQ) || arena.is_app_of(t, sig::ZGEQ)) && arena.arity(t) == 2) {
        bool leq = arena.is_app_of(t, sig::ZLEQ);
        Term smaller = arena.child(t, leq ? 0 : 1);
        Term larger = arena.child(t, leq ? 1 : 0);
        if((is_infinite(larger, impl::plus_infinity) && !contains_infinity(smaller))
         || (is_infinite(smaller, impl::minus_infinity) && !contains_infinity(larger)))
        {
          return Term::boolean(true);
        }
      }
      return check_finite(sv, t);
    }

    /** The bounds `l1, u1, ..., ln, un` of the set are accumulated in `bounds`, consecutive integers are merged in a single interval. */
    Term make_set_literal(const SV& sv) {
      Terms bounds = make_terms();
      for(int i = 0; i < sv.size(); ++i) {
        try {
          auto range = std::any_cast<Itv>(sv[i]);
          bounds.push_back(battery::get<0>(range));
          bounds.push_back(battery::get<1>(range));
        }
        catch(const std::bad_any_cast&) {
          bool element_added = false;
          Term element = term(sv[i]);
          if(arena.is_int(element) && bounds.size() > 0) {
            Term& ub = bounds.back();
            if(!arena.is_int(ub)) {
              return make_error(sv, "Elements in a set are expected to be all of the same type.");
            }
            else if(!impl::is_infinite(arena.int_value(ub)) && !impl::is_infinite(arena.int_value(element))
             && arena.int_value(ub) + 1 == arena.int_value(element)) {
              ub = element;
              element_added = true;
            }
          }
          else if(element.is_var()) {
            std::string name(element.var().data());
            if(params.contains(name)) {
              bounds.push_back(params[name]);
              bounds.push_back(params[name]);
              element_added = true;
            }
            else {
              return make_error(sv, "Undeclared parameter `" + name + "`.");
            }
          }
          if(!element_added) {
            bounds.push_back(element);
            bounds.push_back(element);
          }
        }
      }
      return arena.make_set(battery::span<const Term>(bounds.data(), bounds.size()));
    }

    Term make_access_literal(const SV& sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      Term index = term(sv[1]);
      int idx = -1;
      if(arena.is_int(index)) {
        idx = static_cast<int>(arena.int_value(index));
      }
      else if(index.is_var()) {
        if(params.contains(index.var().data())) {
          Term pindex = params[index.var().data()];
          if(arena.is_int(pindex)) {
            idx = static_cast<int>(arena.int_value(pindex));
          }
        }
      }
      if(idx == -1) {
        return make_error(sv, "Given `a[b]`, `b` must be an integer or an integer parameter.");
      }
      auto access_var = make_array_access(name, idx-1);
      if(params.contains(access_var)) {
        return params[access_var];
      }
      else {
        return Term::var(SymID(access_var));
      }
    }

    Term make_parameter_decl(const SV& sv) {
      std::string identifier(std::any_cast<std::string>(sv[1]));
      try {
        if(params.contains(identifier)) {
          return make_error(sv, ("Parameter `" + identifier + "` already declared.").c_str());
        }
        else {
          Term value = term(sv[2]);
          params[identifier] = value;
        }
      } catch(const std::bad_any_cast&) {
        auto array = std::any_cast<SV>(sv[2]);
        arrays[identifier] = static_cast<int>(array.size());
        for(int i = 0; i < static_cast<int>(array.size()); ++i) {
          auto id = make_array_access(identifier, i);
          params[id] = term(array[i]);
        }
      }
      return Term::boolean(true);
    }

    Term make_variable_array_decl(const SV& sv) {
      if(contains_infinity(term(sv[0]))) {
        return check_finite(sv, term(sv[0]));
      }
      int arraySize = static_cast<int>(arena.int_value(term(sv[0])));
      auto name = std::any_cast<std::string>(sv[2]);
      arrays[name] = arraySize;
      Terms decl = make_terms();
      for(int i = 0; i < arraySize; ++i) {
        decl.push_back(make_variable_decl(sv, make_array_access(name, i), sv[1], sv[3]));
      }
      if(sv.size() == 5) {
        Terms array = make_terms();
        if(!resolve_array(sv, sv[4], array)) {
          return Term::boolean(false);
        }
        for(int i = 0; i < array.size(); ++i) {
          SymID eq = eq_of_decl(arena, decl[i]);
          decl.push_back(check_finite(sv, arena.make(eq, {Term::var(SymID(make_array_access(name, i))), array[i]})));
        }
      }
      return make(sig::AND, decl);
    }

    Term update_with_annotations(const SV& sv, Term formula, const SV& annots) {
      for(int i = 0; i < annots.size(); ++i) {
        auto annot = std::any_cast<SV>(annots[i]);
        auto name = std::any_cast<std::string>(annot[0]);
        if(name == "abstract") {
          if(arena.is_exists(formula)) {
            abstract_types[arena.exists_var(formula)] = static_cast<AType>(arena.int_value(term(annot[1])));
          }
          else if(!ignored_annotations.contains("abstract-on-constraint")) {
            ignored_annotations.insert("abstract-on-constraint");
            std::cerr << "% WARNING: Annotation abstract is only supported on variable declarations, it was ignored on a constraint." << std::endl;
          }
        }
        else if(name == "is_defined_var") {}
        else if(name == "defines_var") {}
        else if(name == "var_is_introduced") {}
        else if(name == "output_var" && arena.is_exists(formula)) {
          output.add_var(arena.exists_var(formula));
        }
        else if(name == "output_array" && arena.is_exists(formula)) {
          auto array_name = std::any_cast<std::string>(sv[2]);
          auto dims = std::any_cast<SV>(annot[1]);
          output.add_array_var(array_name, arena.exists_var(formula), dims, arena);
        }
        else {
          if(!ignored_annotations.contains(name)) {
            ignored_annotations.insert(name);
            std::cerr << "% WARNING: Annotation " + name + " is unknown and was ignored." << std::endl;
          }
        }
      }
      return formula;
    }

    Term make_binary(SymID sig, const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()/*size_t*/) - 1);
      }
      return arena.make(sig, {term(sv[1]), term(sv[2])});
    }

    Term make_unary_fun_eq(SymID sig, const SV &sv) {
      return make_unary_fun_eq(sig, sv, eq_of_result(sig));
    }

    Term make_unary_fun_eq(SymID sig, const SV &sv, SymID eq_kind) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 1, static_cast<int>(sv.size()) - 2);
      }
      Term fun = arena.make(sig, {term(sv[1])});
      return arena.make(eq_kind, {fun, term(sv[2])});
    }

    Term make_unary_fun(SymID sig, const SV &sv) {
      if(sv.size() != 2) {
        return make_arity_error(sv, sig, 1, static_cast<int>(sv.size()) - 1);
      }
      return arena.make(sig, {term(sv[1])});
    }

    Term make_binary_fun_eq(SymID sig, const SV &sv) {
      return make_binary_fun_eq(sig, sv, eq_of_result(sig));
    }

    Term make_binary_fun_eq(SymID sig, const SV &sv, SymID eq_kind) {
      if(sv.size() != 4) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 2);
      }
      Term left = arena.make(sig, {term(sv[1]), term(sv[2])});
      Term right = term(sv[3]);
      if(eq_kind == sig::EQUIV && arena.is_true(right)) {
        return left;
      }
      return arena.make(eq_kind, {left, right});
    }

    Term make_binary_fun(SymID sig, const SV& sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 1);
      }
      return arena.make(sig, {term(sv[1]), term(sv[2])});
    }

    Term make_nary_fun(SymID sig, const SV &sv) {
      Terms children = make_terms();
      for(int i = 1; i < sv.size(); ++i) {
        children.push_back(term(sv[i]));
      }
      return make(sig, children);
    }

    Term make_nary_fun_eq(SymID sig, const SV &sv) {
      if(sv.size() < 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 1);
      }
      Term left = term(sv[1]);
      Terms right = make_terms();
      if(!resolve_array(sv, sv[2], right)) { return Term::boolean(false); }
      return arena.make(eq_of_result(sig), {left, make(sig, right)});
    }

    Term make_float_in(const SV &sv) {
      Term x = term(sv[1]);
      Term lb = arena.make(sig::RGEQ, {x, term(sv[2])});
      Term ub = arena.make(sig::RLEQ, {x, term(sv[3])});
      return arena.make(sig::AND, {lb, ub});
    }

    Term make_log(int base, const SV &sv) {
      return arena.make(sig::RLOG, {term(sv[1]), arena.make_real(base, base)});
    }

    Term make_log_eq(int base, const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig::RLOG, 1, static_cast<int>(sv.size()) - 2);
      }
      return arena.make(sig::REQ, {make_log(base, sv), term(sv[2])});
    }

    /** `bool2int(a, b)`: b = bool2int(a). */
    Term make_bool2int(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig::BOOL2INT, 1, static_cast<int>(sv.size()) - 2);
      }
      return arena.make(sig::ZEQ, {arena.make(sig::BOOL2INT, {term(sv[1])}), term(sv[2])});
    }

    /** `int2float(a, b)`: b = int2real(a). */
    Term make_int2float(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig::INT2REAL, 1, static_cast<int>(sv.size()) - 2);
      }
      return arena.make(sig::REQ, {arena.make(sig::INT2REAL, {term(sv[1])}), term(sv[2])});
    }

    /** `bool_lt(a, b)`: a < b, that is, `not a /\ b`. */
    Term make_bool_lt(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig::AND, 2, static_cast<int>(sv.size()) - 1);
      }
      return arena.make(sig::AND, {arena.make(sig::NOT, {term(sv[1])}), term(sv[2])});
    }

    Term predicate_call(const SV &sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      if (name == "int_le") { return make_binary(sig::ZLEQ, sv); }
      if (name == "int_lt") { return make_binary(sig::ZLT, sv); }
      if (name == "int_ge") { return make_binary(sig::ZGEQ, sv); }
      if (name == "int_gt") { return make_binary(sig::ZGT, sv); }
      if (name == "int_eq") { return make_binary(sig::ZEQ, sv); }
      if (name == "int_ne") { return make_binary(sig::ZNEQ, sv); }
      if (name == "int_abs") { return make_unary_fun_eq(sig::ZABS, sv); }
      if (name == "int_neg") { return make_unary_fun_eq(sig::ZNEG, sv); }
      if (name == "int_div") { return make_binary_fun_eq(sig::ZTDIV, sv); }
      if (name == "int_ediv") { return make_binary_fun_eq(sig::ZEDIV, sv); }
      if (name == "int_tdiv") { return make_binary_fun_eq(sig::ZTDIV, sv); }
      if (name == "int_cdiv") { return make_binary_fun_eq(sig::ZCDIV, sv); }
      if (name == "int_fdiv") { return make_binary_fun_eq(sig::ZFDIV, sv); }
      if (name == "int_mod") { return make_binary_fun_eq(sig::ZTMOD, sv); }
      if (name == "int_emod") { return make_binary_fun_eq(sig::ZEMOD, sv); }
      if (name == "int_tmod") { return make_binary_fun_eq(sig::ZTMOD, sv); }
      if (name == "int_cmod") { return make_binary_fun_eq(sig::ZCMOD, sv); }
      if (name == "int_fmod") { return make_binary_fun_eq(sig::ZFMOD, sv); }
      if (name == "int_plus") { return make_binary_fun_eq(sig::ZADD, sv); }
      if (name == "int_minus") { return make_binary_fun_eq(sig::ZSUB, sv); }
      if (name == "int_pow") { return make_binary_fun_eq(sig::ZPOW, sv); }
      if (name == "int_times") { return make_binary_fun_eq(sig::ZMUL, sv); }
      if (name == "int_max") { return make_binary_fun_eq(sig::ZMAX, sv); }
      if (name == "int_min") { return make_binary_fun_eq(sig::ZMIN, sv); }
      if (name == "int_eq_reif") { return make_binary_fun_eq(sig::ZEQ, sv, sig::EQUIV); }
      if (name == "int_le_reif") { return make_binary_fun_eq(sig::ZLEQ, sv, sig::EQUIV); }
      if (name == "int_lt_reif") { return make_binary_fun_eq(sig::ZLT, sv, sig::EQUIV); }
      if (name == "int_ne_reif") { return make_binary_fun_eq(sig::ZNEQ, sv, sig::EQUIV); }
      if (name == "bool2int") { return make_bool2int(sv); }
      if (name == "bool_eq") { return make_binary(sig::EQUIV, sv); }
      if (name == "bool_le") { return make_binary(sig::IMPLY, sv); }
      if (name == "bool_lt") { return make_bool_lt(sv); }
      if (name == "bool_imply") { return make_binary(sig::IMPLY, sv); }
      if (name == "bool_eq_reif") { return make_binary_fun_eq(sig::EQUIV, sv, sig::EQUIV); }
      if (name == "bool_le_reif") { return make_binary_fun_eq(sig::IMPLY, sv, sig::EQUIV); }
      if (name == "bool_lt_reif") {
        if(sv.size() != 4) {
          return make_arity_error(sv, sig::AND, 3, static_cast<int>(sv.size()) - 1);
        }
        Term lt = arena.make(sig::AND, {arena.make(sig::NOT, {term(sv[1])}), term(sv[2])});
        return arena.make(sig::EQUIV, {lt, term(sv[3])});
      }
      if (name == "bool_and") { return make_binary_fun_eq(sig::AND, sv, sig::EQUIV); }
      if (name == "bool_not") {
        if(sv.size() == 3) { return make_binary(sig::XOR, sv); }
        else { return make_unary_fun(sig::NOT, sv); }
      }
      if (name == "bool_or") { return make_binary_fun_eq(sig::OR, sv, sig::EQUIV); }
      if (name == "nbool_and") { return make_nary_fun(sig::AND, sv); }
      if (name == "nbool_or") { return make_nary_fun(sig::OR, sv); }
      if (name == "nbool_equiv") { return make_nary_fun(sig::EQUIV, sv); }
      if (name == "bool_xor") {
        if(sv.size() == 3) { return make_binary(sig::XOR, sv); }
        else { return make_binary_fun_eq(sig::XOR, sv, sig::EQUIV); }
      }
      if (name == "set_card") { return make_unary_fun_eq(sig::CARD, sv); }
      if (name == "set_diff") { return make_binary_fun_eq(sig::DIFFERENCE, sv); }
      if (name == "set_eq") { return make_binary(sig::EQ, sv); }
      if (name == "set_eq_reif") { return make_binary_fun_eq(sig::EQ, sv, sig::EQUIV); }
      if (name == "set_in") { return make_binary(sig::IN, sv); }
      if (name == "set_in_reif") { return make_binary_fun_eq(sig::IN, sv, sig::EQUIV); }
      if (name == "set_intersect") { return make_binary_fun_eq(sig::INTERSECTION, sv); }
      if (name == "set_union") { return make_binary_fun_eq(sig::UNION, sv); }
      if (name == "set_ne") { return make_binary(sig::NEQ, sv); }
      if (name == "set_ne_reif") { return make_binary_fun_eq(sig::NEQ, sv, sig::EQUIV); }
      if (name == "set_subset") { return make_binary(sig::SUBSETEQ, sv); }
      if (name == "set_subset_reif") { return make_binary_fun_eq(sig::SUBSETEQ, sv, sig::EQUIV); }
      if (name == "set_superset") { return make_binary(sig::SUPSETEQ, sv); }
      if (name == "set_symdiff") { return make_binary_fun_eq(sig::SYMMETRIC_DIFFERENCE, sv); }
      if (name == "set_le") { return make_binary(sig::LEQ, sv); }
      if (name == "set_le_reif") { return make_binary_fun_eq(sig::LEQ, sv, sig::EQUIV); }
      if (name == "set_lt") { return make_binary(sig::LT, sv); }
      if (name == "set_lt_reif") { return make_binary_fun_eq(sig::LT, sv, sig::EQUIV); }
      if (name == "float_abs") { return make_unary_fun_eq(sig::RABS, sv); }
      if (name == "float_neg") { return make_unary_fun_eq(sig::RNEG, sv); }
      if (name == "float_plus") { return make_binary_fun_eq(sig::RADD, sv); }
      if (name == "float_minus") { return make_binary_fun_eq(sig::RSUB, sv); }
      if (name == "float_times") { return make_binary_fun_eq(sig::RMUL, sv); }
      if (name == "float_acos") { return make_unary_fun_eq(sig::RACOS, sv); }
      if (name == "float_acosh") { return make_unary_fun_eq(sig::RACOSH, sv); }
      if (name == "float_asin") { return make_unary_fun_eq(sig::RASIN, sv); }
      if (name == "float_asinh") { return make_unary_fun_eq(sig::RASINH, sv); }
      if (name == "float_atan") { return make_unary_fun_eq(sig::RATAN, sv); }
      if (name == "float_atanh") { return make_unary_fun_eq(sig::RATANH, sv); }
      if (name == "float_cos") { return make_unary_fun_eq(sig::RCOS, sv); }
      if (name == "float_cosh") { return make_unary_fun_eq(sig::RCOSH, sv); }
      if (name == "float_sin") { return make_unary_fun_eq(sig::RSIN, sv); }
      if (name == "float_sinh") { return make_unary_fun_eq(sig::RSINH, sv); }
      if (name == "float_tan") { return make_unary_fun_eq(sig::RTAN, sv); }
      if (name == "float_tanh") { return make_unary_fun_eq(sig::RTANH, sv); }
      if (name == "float_div") { return make_binary_fun_eq(sig::RDIV, sv); }
      if (name == "float_eq") { return make_binary(sig::REQ, sv); }
      if (name == "float_eq_reif") { return make_binary_fun_eq(sig::REQ, sv, sig::EQUIV); }
      if (name == "float_le") { return make_binary(sig::RLEQ, sv); }
      if (name == "float_le_reif") { return make_binary_fun_eq(sig::RLEQ, sv, sig::EQUIV); }
      if (name == "float_ne") { return make_binary(sig::RNEQ, sv); }
      if (name == "float_ne_reif") { return make_binary_fun_eq(sig::RNEQ, sv, sig::EQUIV); }
      if (name == "float_lt") { return make_binary(sig::RLT, sv); }
      if (name == "float_lt_reif") { return make_binary_fun_eq(sig::RLT, sv, sig::EQUIV); }
      if (name == "float_in") { return make_float_in(sv); }
      if (name == "float_in_reif") {
        return arena.make(sig::EQUIV, {make_float_in(sv), term(sv[4])});
      }
      if (name == "float_log10") { return make_log_eq(10, sv); }
      if (name == "float_log2") { return make_log_eq(2, sv); }
      if (name == "float_min") { return make_binary_fun_eq(sig::RMIN, sv); }
      if (name == "float_max") { return make_binary_fun_eq(sig::RMAX, sv); }
      if (name == "float_exp") { return make_unary_fun_eq(sig::REXP, sv); }
      if (name == "float_ln") { return make_unary_fun_eq(sig::RLN, sv); }
      if (name == "float_pow") { return make_binary_fun_eq(sig::RPOW, sv); }
      if (name == "float_sqrt") { return make_unary_fun_eq(sig::RSQRT, sv); }
      if (name == "int2float") { return make_int2float(sv); }
      if (name == "array_int_element" || name == "array_var_int_element"
        || name == "array_bool_element" || name == "array_var_bool_element"
        || name == "array_set_element" || name == "array_var_set_element"
        || name == "array_float_element" || name == "array_var_float_element")
      {
        return make_element_constraint(name, sv);
      }
      if (name == "array_int_minimum") { return make_nary_fun_eq(sig::ZMIN, sv); }
      if (name == "array_float_minimum") { return make_nary_fun_eq(sig::RMIN, sv); }
      if (name == "array_int_maximum") { return make_nary_fun_eq(sig::ZMAX, sv); }
      if (name == "array_float_maximum") { return make_nary_fun_eq(sig::RMAX, sv); }
      if (name == "int_lin_eq" || name == "bool_lin_eq" || name == "float_lin_eq" ||
              name == "int_lin_eq_reif" || name == "bool_lin_eq_reif" || name == "float_lin_eq_reif")
      {
        return make_linear_constraint(name, sig::ZEQ, sv);
      }
      if (name == "int_lin_le" || name == "bool_lin_le" || name == "float_lin_le" ||
              name == "int_lin_le_reif" || name == "bool_lin_le_reif" || name == "float_lin_le_reif")
      {
        return make_linear_constraint(name, sig::ZLEQ, sv);
      }
      if (name == "int_lin_ne" || name == "bool_lin_ne" || name == "float_lin_ne" ||
              name == "int_lin_ne_reif" || name == "bool_lin_ne_reif" || name == "float_lin_ne_reif")
      {
        return make_linear_constraint(name, sig::ZNEQ, sv);
      }
      if (name == "array_bool_and") { return make_boolean_constraint(name, sig::AND, sv); }
      if (name == "array_bool_or") { return make_boolean_constraint(name, sig::OR, sv); }
      if (name == "array_bool_xor") { return make_boolean_constraint(name, sig::XOR, sv); }
      if (name == "bool_clause" || name == "bool_clause_reif") {
        return make_boolean_clause(name, sv);
      }
      if(name == "turbo_fzn_table_bool" || name == "turbo_fzn_table_int") {
        return make_table_constraint(name, sv, TableKind::PLAIN);
      }
      if(name == "turbo_fzn_short_table_int" || name == "turbo_fzn_short_table_set_of_int") {
        return make_table_constraint(name, sv, TableKind::SHORT);
      }
      if(name == "turbo_fzn_basic_table_int" || name == "turbo_fzn_basic_table_set_of_int") {
        return make_table_constraint(name, sv, TableKind::BASIC);
      }
      if(name == "turbo_fzn_compressed_table_int") {
        return make_table_constraint(name, sv, TableKind::COMPRESSED);
      }
      return make_error(sv, "Unknown predicate `" + name + "`");
    }

    Term function_call(const SV &sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      silent = true;
      bool err = error;
      error = false;
      Term p = predicate_call(sv);
      silent = false;
      if(!error) {
        return p;
      }
      else {
        error = err;
        if (name == "int_abs") { return make_unary_fun(sig::ZABS, sv); }
        if (name == "int_neg") { return make_unary_fun(sig::ZNEG, sv); }
        if (name == "int_div") { return make_binary_fun(sig::ZTDIV, sv); }
        if (name == "int_ediv") { return make_binary_fun(sig::ZEDIV, sv); }
        if (name == "int_fdiv") { return make_binary_fun(sig::ZFDIV, sv); }
        if (name == "int_cdiv") { return make_binary_fun(sig::ZCDIV, sv); }
        if (name == "int_tdiv") { return make_binary_fun(sig::ZTDIV, sv); }
        if (name == "int_mod") { return make_binary_fun(sig::ZTMOD, sv); }
        if (name == "int_plus") { return make_binary_fun(sig::ZADD, sv); }
        if (name == "int_minus") { return make_binary_fun(sig::ZSUB, sv); }
        if (name == "int_pow") { return make_binary_fun(sig::ZPOW, sv); }
        if (name == "int_times") { return make_binary_fun(sig::ZMUL, sv); }
        if (name == "int_max") { return make_binary_fun(sig::ZMAX, sv); }
        if (name == "int_min") { return make_binary_fun(sig::ZMIN, sv); }
        if (name == "bool2int") { return make_unary_fun(sig::BOOL2INT, sv); }
        if (name == "int2float") { return make_unary_fun(sig::INT2REAL, sv); }
        if (name == "bool_and") { return make_binary_fun(sig::AND, sv); }
        if (name == "bool_not") { return make_unary_fun(sig::NOT, sv); }
        if (name == "bool_or") { return make_binary_fun(sig::OR, sv); }
        if (name == "bool_xor") { return make_binary_fun(sig::XOR, sv); }
        if (name == "set_card") { return make_unary_fun(sig::CARD, sv); }
        if (name == "set_diff") { return make_binary_fun(sig::DIFFERENCE, sv); }
        if (name == "set_intersect") { return make_binary_fun(sig::INTERSECTION, sv); }
        if (name == "set_union") { return make_binary_fun(sig::UNION, sv); }
        if (name == "set_symdiff") { return make_binary_fun(sig::SYMMETRIC_DIFFERENCE, sv); }
        if (name == "float_abs") { return make_unary_fun(sig::RABS, sv); }
        if (name == "float_neg") { return make_unary_fun(sig::RNEG, sv); }
        if (name == "float_plus") { return make_binary_fun(sig::RADD, sv); }
        if (name == "float_minus") { return make_binary_fun(sig::RSUB, sv); }
        if (name == "float_times") { return make_binary_fun(sig::RMUL, sv); }
        if (name == "float_acos") { return make_unary_fun(sig::RACOS, sv); }
        if (name == "float_acosh") { return make_unary_fun(sig::RACOSH, sv); }
        if (name == "float_asin") { return make_unary_fun(sig::RASIN, sv); }
        if (name == "float_asinh") { return make_unary_fun(sig::RASINH, sv); }
        if (name == "float_atan") { return make_unary_fun(sig::RATAN, sv); }
        if (name == "float_atanh") { return make_unary_fun(sig::RATANH, sv); }
        if (name == "float_cos") { return make_unary_fun(sig::RCOS, sv); }
        if (name == "float_cosh") { return make_unary_fun(sig::RCOSH, sv); }
        if (name == "float_sin") { return make_unary_fun(sig::RSIN, sv); }
        if (name == "float_sinh") { return make_unary_fun(sig::RSINH, sv); }
        if (name == "float_tan") { return make_unary_fun(sig::RTAN, sv); }
        if (name == "float_tanh") { return make_unary_fun(sig::RTANH, sv); }
        if (name == "float_div") { return make_binary_fun(sig::RDIV, sv); }
        if (name == "float_log10") { return make_log(10, sv); }
        if (name == "float_log2") { return make_log(2, sv); }
        if (name == "float_min") { return make_binary_fun(sig::RMIN, sv); }
        if (name == "float_max") { return make_binary_fun(sig::RMAX, sv); }
        if (name == "float_exp") { return make_unary_fun(sig::REXP, sv); }
        if (name == "float_ln") { return make_unary_fun(sig::RLN, sv); }
        if (name == "float_pow") { return make_binary_fun(sig::RPOW, sv); }
        if (name == "float_sqrt") { return make_unary_fun(sig::RSQRT, sv); }
        return make_error(sv, "Unknown function or predicate symbol `" + name + "`");
      }
    }

    /** Each statement is a root of the arena, a conjunction is split into several roots. */
    void make_statements(const SV& sv) {
      for(int i = 0; i < sv.size(); ++i) {
        Term statement = term(sv[i]);
        if(!arena.is_true(statement)) {
          arena.push_root(statement);
        }
      }
    }

    Term make_existential(const SV& sv, const So& ty, const std::string& name, const std::any& sv_annots) {
      Term exists = arena.make_exists(SymID(name.data()), ty);
      auto annots = std::any_cast<SV>(sv_annots);
      return update_with_annotations(sv, exists, annots);
    }

    template<class S>
    std::string make_array_access(const S& name, int i) {
      return std::string(name.data()) + "[" + std::to_string(i+1) + "]"; // FlatZinc array starts at 1.
    }

    Term make_variable_init_decl(const SV& sv) {
      auto name = std::any_cast<std::string>(sv[1]);
      Term var_decl = make_variable_decl(sv, name, sv[0], sv[2]);
      if(sv.size() == 4) {
        SymID eq = eq_of_decl(arena, var_decl);
        Term init = arena.make(eq, {Term::var(SymID(name.data())), term(sv[3])});
        return arena.make(sig::AND, {var_decl, check_finite(sv, init)});
      }
      else {
        return var_decl;
      }
    }

    Term make_variable_decl(const SV& sv, const std::string& name, const std::any& typeVar, const std::any& annots) {
      try {
        auto ty = std::any_cast<So>(typeVar);
        return make_existential(sv, ty, name, annots);
      }
      catch(const std::bad_any_cast&) {
        Term typeValue = term(typeVar);
        Term inConstraint = arena.make(sig::IN, {Term::var(SymID(name.data())), typeValue});
        auto sort = arena.sort(typeValue);
        if(!sort.has_value() || !sort->is_set()) {
          return make_error(sv, "We only allow type-value of variables to be of type Set.");
        }
        Term exists = make_existential(sv, *(sort->sub), name, annots);
        Term domain = relax_infinite_bounds(sv, inConstraint);
        return arena.is_true(domain) ? exists : arena.make(sig::AND, {exists, domain});
      }
    }

    Term make_element_constraint(const std::string& name, const SV& sv) {
      if(sv.size() < 4) {
        return make_error(sv, "`" + name + "` expects 3 parameters, but we got `" + std::to_string(sv.size()-1) + "` parameters");
      }
      Term index = term(sv[1]);
      Terms array = make_terms();
      if(!resolve_array(sv, sv[2], array)) {
        return Term::boolean(false);
      }
      Term value = term(sv[3]);
      SymID eq = name.find("bool") != std::string::npos ? sig::EQUIV
        : (name.find("float") != std::string::npos ? sig::REQ
        : (name.find("set") != std::string::npos ? sig::EQ : sig::ZEQ));
      // `index in 1..n /\ as[index] = value` is decomposed into:
      //   1 <= index /\ index <= n /\ [min(as) <= value /\ value <= max(as)] /\ (index = k ==> as[k] = value) for all k.
      // The range of `index` is part of the semantics (with an empty array, the constraint is unsatisfiable).
      // The bounds of `value` are redundant: they are only added when all the elements are integer constants.
      int n = static_cast<int>(array.size());
      Terms children = make_terms();
      children.push_back(arena.make(sig::ZGEQ, {index, arena.make_int(1)}));
      children.push_back(arena.make(sig::ZLEQ, {index, arena.make_int(n)}));
      bool all_int_constants = n > 0;
      for(int i = 0; i < n && all_int_constants; ++i) {
        all_int_constants = arena.is_int(array[i]);
      }
      if(all_int_constants) {
        logic_int lb = arena.int_value(array[0]);
        logic_int ub = lb;
        for(int i = 1; i < n; ++i) {
          lb = battery::min(lb, arena.int_value(array[i]));
          ub = battery::max(ub, arena.int_value(array[i]));
        }
        children.push_back(arena.make(sig::ZGEQ, {value, arena.make_int(lb)}));
        children.push_back(arena.make(sig::ZLEQ, {value, arena.make_int(ub)}));
      }
      for(int i = 0; i < n; ++i) {
        // index = (i+1) ==> varName = value
        Term premise = arena.make(sig::ZEQ, {index, arena.make_int(i+1)});
        Term conclusion = arena.make(eq, {array[i], value});
        children.push_back(arena.make(sig::IMPLY, {premise, conclusion}));
      }
      return make(sig::AND, children);
    }

    Term resolve_bool(const SV& sv, const std::any& any) {
      try {
        Term boolParam = term(any);
        if(boolParam.is_var()) {
          std::string paramName(boolParam.var().data());
          if(params.contains(paramName)) {
            boolParam = params[paramName];
          }
          else {
            return make_error(sv, "Undeclared parameter `" + paramName + "`.");
          }
        }
        if(boolParam.is_bool()) {
          return boolParam;
        }
        else {
          return make_error(sv, "Expects a Boolean parameter.");
        }
      }
      catch(const std::bad_any_cast&) {
        return make_error(sv, "Expects a Boolean parameter.");
      }
    }

    /** Add the elements of the array to `children`.
     * The array can either be a literal array directly, or the name of an array.
     * \return `false` if `any` is not an array (an error is reported). */
    bool resolve_array(const SV& sv, const std::any& any, Terms& children) {
      try {
        Term arrayVar = term(any);
        if(arrayVar.is_var()) {
          std::string arrayName(arrayVar.var().data());
          if(arrays.contains(arrayName)) {
            int size = arrays[arrayName];
            for(int i = 0; i < size; ++i) {
              auto varName = make_array_access(arrayName, i);
              if(params.contains(varName)) {
                children.push_back(params[varName]);
              }
              else {
                children.push_back(Term::var(SymID(varName.data())));
              }
            }
          }
          else {
            make_error(sv, "Unknown array parameter `" + arrayName + "`");
            return false;
          }
        }
        else {
          make_error(sv, "Expects an array or the name of an array.");
          return false;
        }
      }
      catch(const std::bad_any_cast&) {
        try {
          auto array = std::any_cast<SV>(any);
          for(int i = 0; i < array.size(); ++i) {
            children.push_back(term(array[i]));
          }
        }
        catch(const std::bad_any_cast&) {
          make_error(sv, "Expects an array of valid elements.");
          return false;
        }
      }
      return true;
    }

    /** `sig` is the integer comparison (`sig::ZEQ`, `sig::ZLEQ` or `sig::ZNEQ`), it is mapped to the real comparison for `float_lin_*` constraints. */
    Term make_linear_constraint(const std::string& name, SymID sig, const SV& sv) {
      if(sv.size() != 4 && sv.size() != 5) {
        return make_error(sv, "`" + name + "` expects 3 (or 4 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      Terms as = make_terms();
      if(!resolve_array(sv, sv[1], as)) { return Term::boolean(false); }
      Terms bs = make_terms();
      if(!resolve_array(sv, sv[2], bs)) { return Term::boolean(false); }
      Term c = term(sv[3]);
      if(as.size() != bs.size()) {
        return make_error(sv, "`" + name + "` expects arrays of the same size.");
      }
      bool is_float = name.starts_with("float_");
      bool is_bool = name.starts_with("bool_");
      SymID mul = is_float ? sig::RMUL : sig::ZMUL;
      SymID add = is_float ? sig::RADD : sig::ZADD;
      if(is_float) {
        sig = sig == sig::ZEQ ? sig::REQ : (sig == sig::ZLEQ ? sig::RLEQ : sig::RNEQ);
      }
      Terms sum = make_terms();
      for(int i = 0; i < as.size(); ++i) {
        Term b = is_bool ? arena.make(sig::BOOL2INT, {bs[i]}) : bs[i];
        sum.push_back(arena.make(mul, {as[i], b}));
      }
      Term linearCons =
          sum.size() == 1
        ? arena.make(sig, {sum[0], c})
        : arena.make(sig, {make(add, sum), c});
      if(sv.size() == 5) { // reified version.
        return arena.make(sig::EQUIV, {term(sv[4]), linearCons});
      }
      else {
        return linearCons;
      }
    }

    Term make_boolean_constraint(const std::string& name, SymID sig, const SV& sv) {
      if(sv.size() != 2 && sv.size() != 3) {
        return make_error(sv, "`" + name + "` expects 1 (or 2 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      Terms array = make_terms();
      if(!resolve_array(sv, sv[1], array)) { return Term::boolean(false); }
      if(sv.size() == 3) { // reified
        Term b = term(sv[2]);
        return arena.make(sig::EQUIV, {b, make(sig, array)});
      }
      else {
        return make(sig, array);
      }
    }

    Term make_boolean_clause(const std::string& name, const SV& sv) {
      if(sv.size() != 3 && sv.size() != 4) {
        return make_error(sv, "`" + name + "` expects 2 (or 3 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      Terms as = make_terms();
      if(!resolve_array(sv, sv[1], as)) { return Term::boolean(false); }
      Terms bs = make_terms();
      if(!resolve_array(sv, sv[2], bs)) { return Term::boolean(false); }
      Terms negs = make_terms();
      for(int i = 0; i < bs.size(); ++i) {
        negs.push_back(arena.make(sig::NOT, {bs[i]}));
      }
      Term pos_clause = make(sig::OR, as);
      Term neg_clause = make(sig::OR, negs);
      Term clause = arena.make(sig::OR, {pos_clause, neg_clause});
      if(sv.size() == 4) {
        return arena.make(sig::EQUIV, {term(sv[3]), clause});
      }
      else {
        return clause;
      }
    }

    /** Given `term`, a cell in the context of a table constraint, and `sort` the type of the variable.
     * If `term` represents the values taken by an integer variable, then 2147483647 and {} are the wildcards.
     * If `term` represents the values taken by a set of integer variable, then {2147483647} is the wildcard.
     */
    bool is_wildcard(Term term, const So& sort) {
      if(sort.is_int()) {
        return (arena.is_int(term) && arena.int_value(term) == 2147483647)
            || (arena.is_set(term) && arena.set_intervals(term).size() == 0);
      }
      else if(sort.is_set() && arena.is_set(term) && arena.set_intervals(term).size() == 1) {
        auto range = arena.set_intervals(term)[0];
        Term l = battery::get<0>(range);
        Term u = battery::get<1>(range);
        return arena.is_int(l) && arena.is_int(u) && arena.int_value(l) == 2147483647 && arena.int_value(u) == 2147483647;
      }
      return false;
    }

    So sort_of_table_constraint(const std::string& name) {
      if(name == "turbo_fzn_table_bool") { return So(So::Bool); }
      else if(name == "turbo_fzn_table_int") { return So(So::Int); }
      else if(name == "turbo_fzn_short_table_int") { return So(So::Int); }
      else if(name == "turbo_fzn_short_table_set_of_int") { return So(So::Set, So(So::Int)); }
      else if(name == "turbo_fzn_basic_table_int") { return So(So::Int); }
      else if(name == "turbo_fzn_basic_table_set_of_int") { return So(So::Set, So(So::Int)); }
      else if(name == "turbo_fzn_compressed_table_int") { return So(So::Int); }
      else { printf("missing table constraint."); assert(false); return So(So::Bool); }
    }

    /** The number of rows of a basic table is the number of cells divided by the number of columns of the table (twice the number of variables).
     * (The former `TFormula` parser divided by the number of variables, and thus read past the end of the table.) */
    Term make_table_constraint(const std::string& name, const SV& sv, TableKind kind) {
      bool positive = true;
      int header_idx = 1;
      int table_idx = 2;
      if(sv.size() != 3 && (name == "turbo_fzn_table_bool" || name == "turbo_fzn_table_bool")) {
        return make_error(sv, "`" + name + "` expects 2 parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      else {
        if(sv.size() != 4) {
          return make_error(sv, "`" + name + "` expects 3 parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
        }
        Term boolParam = resolve_bool(sv, sv[1]);
        if(!boolParam.is_bool()) { return boolParam; }
        positive = boolParam.boolean();
        ++header_idx;
        ++table_idx;
      }
      Terms header = make_terms();
      if(!resolve_array(sv, sv[header_idx], header)) { return Term::boolean(false); }
      Terms table = make_terms();
      if(!resolve_array(sv, sv[table_idx], table)) { return Term::boolean(false); }
      size_t num_t_cols = (kind == TableKind::BASIC) ? header.size() * 2 : header.size();
      if(table.size() % num_t_cols != 0) {
        return make_error(sv, "`" + name + "` expects the number of variables is equal to the number of columns of the table (or twice for basic tables).");
      }
      size_t num_cols = header.size();
      size_t num_rows = table.size() / num_t_cols;
      So sort = sort_of_table_constraint(name);
      Terms disjuncts = make_terms();
      for(int i = 0; i < num_rows; ++i) {
        Terms conjuncts = make_terms();
        for(int z = 0; z < num_cols; ++z) {
          int j = z * (kind == TableKind::BASIC ? 2 : 1);
          Term cell = table[i*num_t_cols + j];
          Term var = header[z];
          switch(kind) {
            case TableKind::SHORT: {
              if(is_wildcard(cell, sort)) { continue; }
              [[fallthrough]];
            }
            case TableKind::PLAIN: { // x[j] == t[i][j]
              if(!arena.is_set(cell) && !arena.is_int(cell) && !cell.is_bool()) {
                return make_error(sv, "`" + name + "` expects each cell to be an integer, a set or a Boolean.");
              }
              conjuncts.push_back(arena.make(eq_of_value(arena, cell), {var, cell}));
              break;
            }
            case TableKind::COMPRESSED: {
              if(!arena.is_set(cell)) {
                return make_error(sv, "`" + name + "` expects each cell to be a set.");
              }
              if(is_wildcard(cell, sort)) { continue; }
              conjuncts.push_back(arena.make(sig::IN, {var, cell}));
              break;
            }
            case TableKind::BASIC: {
              Term l = cell;
              Term u = table[i*num_t_cols + j + 1];
              if(!arena.is_set(l) && !arena.is_int(l) && !arena.is_set(u) && !arena.is_int(u)) {
                return make_error(sv, "`" + name + "` expects each cell to be an integer or a set.");
              }
              if(!is_wildcard(l, sort)) {
                if(arena.is_int(l)) {
                  conjuncts.push_back(arena.make(sig::ZGEQ, {var, l}));
                }
                else {
                  conjuncts.push_back(arena.make(sig::SUPSETEQ, {var, l}));
                }
              }
              if(!is_wildcard(u, sort)) {
                if(arena.is_int(u)) {
                  conjuncts.push_back(arena.make(sig::ZLEQ, {var, u}));
                }
                else {
                  conjuncts.push_back(arena.make(sig::SUBSETEQ, {var, u}));
                }
              }
              break;
            }
          }
        }
        if(conjuncts.size() == 0) {
          return Term::boolean(true);
        }
        else if(conjuncts.size() == 1) {
          disjuncts.push_back(conjuncts[0]);
        }
        else {
          disjuncts.push_back(make(sig::AND, conjuncts));
        }
      }
      if(disjuncts.size() == 0) {
        return Term::boolean(false);
      }
      else if(disjuncts.size() == 1) {
        return disjuncts[0];
      }
      else {
        return make(sig::OR, disjuncts);
      }
    }

    Term make_solve_item(const SV& sv) {
      if(sv.size() == 1) {
        return term(sv[0]);
      }
      else {
        if(arena.is_true(term(sv[1]))) {
          return term(sv[0]);
        }
        else {
          return arena.make(sig::AND, {term(sv[0]), term(sv[1])});
        }
      }
    }

    void make_seq_search(const SV& sv, Terms& children) {
      for(int i = 0; i < sv.size(); ++i) {
        Term sub_search = term(sv[i]);
        if(arena.is_app_of(sub_search, sig::AND)) {
          for(int j = 0; j < arena.arity(sub_search); ++j) {
            children.push_back(arena.child(sub_search, j));
          }
        }
        else {
          children.push_back(sub_search);
        }
      }
    }

    Term make_seq_search(const SV& sv) {
      Terms children = make_terms();
      make_seq_search(sv, children);
      return make(sig::AND, children);
    }

    /** If the search annotation is not given an array of variables, the error is reported (the former `TFormula` parser read its elements anyway, which is undefined behavior). */
    Term make_base_search(const SV& sv) {
      Terms children = make_terms();
      children.push_back(make(std::any_cast<std::string>(sv[1]), make_terms()));
      children.push_back(make(std::any_cast<std::string>(sv[2]), make_terms()));
      Terms array = make_terms();
      resolve_array(sv, sv[0], array);
      for(int i = 0; i < array.size(); ++i) {
        if(array[i].is_var()) {
          children.push_back(array[i]);
        }
      }
      return make("search", children);
    }

    Term make_search_annotations(const SV& sv) {
      if(sv.size() == 1) {
        return term(sv[0]);
      }
      else {
        return make_seq_search(sv);
      }
    }
  };
}

  /** We parse the constraint language FlatZinc as described in the documentation: https://www.minizinc.org/doc-2.4.1/en/fzn-spec.html#specification-of-flatzinc.
   * We also extend FlatZinc conservatively for the purposes of our framework:

      - Add the type alias `real` (same as `float`).
      - Add the predicates `int_ge`, `int_gt` mainly to simplify testing in lala_core.
      - Add the functions `int_minus`, `float_minus`, `int_neg`, `float_neg`.
      - Add the ability to have `true` and `false` in the `constraint` statement.
      - Parameters of predicates are not required to be flat, every constraint comes with a functional flavor, e.g., `int_le(int_plus(a,b), 5)` stands for `a+b <= 5`.
      - Several solve items are allowed, which is useful for multi-objectives optimization.
  */
  /** Parse the FlatZinc model `input` in `arena`: its statements are added to the roots of `arena` (the statements `true` are dropped).
   * A parameter is a single term shared by all the constraints using it.
   * The output variables are added to `output`, and the abstract types given by the annotations `abstract(n)` to `abstract_types`.
   * \return `false` if the model could not be parsed (the content of `arena` is then unspecified). */
  template<class Allocator>
  bool parse_flatzinc_str(const std::string& input, FormulaArena<Allocator>& arena, SolverOutput<Allocator>& output, AbstractTypes& abstract_types) {
    impl::FlatZincArenaParser<Allocator> parser(arena, output, abstract_types);
    return parser.parse(input);
  }

  template<class Allocator>
  bool parse_flatzinc_str(const std::string& input, FormulaArena<Allocator>& arena, SolverOutput<Allocator>& output) {
    AbstractTypes abstract_types;
    return parse_flatzinc_str<Allocator>(input, arena, output, abstract_types);
  }

  template<class Allocator>
  bool parse_flatzinc_str(const std::string& input, FormulaArena<Allocator>& arena, AbstractTypes& abstract_types) {
    SolverOutput<Allocator> output(arena.get_allocator());
    return parse_flatzinc_str<Allocator>(input, arena, output, abstract_types);
  }

  template<class Allocator>
  bool parse_flatzinc_str(const std::string& input, FormulaArena<Allocator>& arena) {
    AbstractTypes abstract_types;
    return parse_flatzinc_str<Allocator>(input, arena, abstract_types);
  }

  /** Parse the FlatZinc file `filename` in `arena`, see `parse_flatzinc_str`. */
  template<class Allocator>
  bool parse_flatzinc(const std::string& filename, FormulaArena<Allocator>& arena, SolverOutput<Allocator>& output, AbstractTypes& abstract_types) {
    std::ifstream t(filename);
    if(t.is_open()) {
      std::string input((std::istreambuf_iterator<char>(t)), std::istreambuf_iterator<char>());
      return parse_flatzinc_str<Allocator>(input, arena, output, abstract_types);
    }
    else {
      std::cerr << "File `" << filename << "` does not exists:." << std::endl;
    }
    return false;
  }

  template<class Allocator>
  bool parse_flatzinc(const std::string& filename, FormulaArena<Allocator>& arena, SolverOutput<Allocator>& output) {
    AbstractTypes abstract_types;
    return parse_flatzinc<Allocator>(filename, arena, output, abstract_types);
  }

  template<class Allocator>
  bool parse_flatzinc(const std::string& filename, FormulaArena<Allocator>& arena) {
    SolverOutput<Allocator> output(arena.get_allocator());
    return parse_flatzinc<Allocator>(filename, arena, output);
  }
}

#endif
