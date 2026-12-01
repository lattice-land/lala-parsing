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
#include "lala/logic/formula_arena.hpp"
#include "lala/logic/algorithm.hpp"
#include "solver_output.hpp"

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

/** The PEG grammar of FlatZinc, shared by `FlatZincParser` and `FlatZincArenaParser`. */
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

template <class Allocator>
class FlatZincParser {
  using allocator_type = Allocator;
  using F = TFormula<allocator_type>;
  using SV = peg::SemanticValues;
  using Set = logic_set<F>;
  using So = Sort<allocator_type>;
  using bstring = battery::string<Allocator>;
  using FSeq = typename F::Sequence;

  std::map<std::string, F> params; // Name and value of the parameters occuring in the model.
  std::map<std::string, int> arrays; // Size of all named arrays (parameters and variables).
  bool error; // If an error was found during parsing.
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
  FlatZincParser(SolverOutput<Allocator>& output, AbstractTypes& abstract_types):
    error(false), silent(false), output(output), abstract_types(abstract_types) {}

  battery::shared_ptr<F, allocator_type> parse(const std::string& input) {
    peg::parser parser(flatzinc_grammar());

    assert(static_cast<bool>(parser) == true);

    parser["Integer"] = [](const SV &sv) { return F::make_z(sv.token_to_number<logic_int>()); };
    parser["Real"] = [](const SV &sv) { return F::make_real(string_to_real(sv.token_to_string())); };
    parser["Boolean"] = [](const SV &sv) { return sv.token_to_string() == "true" ? F::make_true() : F::make_false(); };
    parser["Identifier"] = [](const SV &sv) { return sv.token_to_string(); };
    parser["Set"] = [this](const SV &sv) { return make_set_literal(sv); };
    parser["InnerSetRange"] = [this](const SV &sv) { return battery::make_tuple(f(sv[0]), f(sv[1])); };
    parser["SetRange"] = [this](const SV &sv) { return F::make_set(Set({itv(sv[0])})); };
    parser["ArrayAccess"] = [this](const SV &sv) { return make_access_literal(sv); };
    parser["LiteralArray"] = [](const SV &sv) { return sv; };
    parser["ParameterDecl"] = [this] (const SV &sv) { return make_parameter_decl(sv); };
    parser["PredicateDecl"] = [this] (const SV &sv) { return F(); };
    parser["VariableLit"] = [](const SV &sv) { return F::make_lvar(SymID(std::any_cast<std::string>(sv[0]))); };
    parser["IntType"] = [](const SV &sv) { return So(So::Int); };
    parser["RealType"] = [](const SV &sv) { return So(So::Real); };
    parser["BoolType"] = [](const SV &sv) { return So(So::Bool); };
    parser["SetType"] = [](const SV &sv) { return So(So::Set, std::any_cast<Sort<Allocator>>(sv[0])); };
    parser["Annotations"] = [](const SV &sv) { return sv; };
    parser["Annotation"] = [](const SV &sv) { return sv; };
    // When we have `var set of 1..5: s;`, what it means is that `s in {}..{1..5}`, i.e., a set between {} and {1..5}.
    parser["SetValue"] = [](const SV &sv) { return F::make_set(Set({battery::make_tuple(F::make_set(Set{}), f(sv[0]))})); };
    parser["VariableDecl"] = [this](const SV &sv) { return make_variable_init_decl(sv); };
    parser["VarArrayDecl"] = [this](const SV &sv) { return make_variable_array_decl(sv); };
    parser["ConstraintDecl"] = [this](const SV &sv) { return update_with_annotations(sv, f(sv[0]), std::any_cast<SV>(sv[1])); };
    parser["FunctionCall"] = [this](const SV &sv) { return function_call(sv); };
    parser["PredicateCall"] = [this](const SV &sv) { return predicate_call(sv); };
    parser["Statements"] = [this](const SV &sv) { return make_statements(sv); };
    parser["MinimizeItem"] = [](const SV &sv) { return F::make_unary(MINIMIZE, f(sv[0])); };
    parser["MaximizeItem"] = [](const SV &sv) { return F::make_unary(MAXIMIZE, f(sv[0])); };
    parser["SatisfyItem"] = [](const SV &sv) { return F(); };
    parser["SolveItem"] = [this](const SV &sv) { return make_solve_item(sv);};
    parser["SearchAnnotations"] = [this](const SV &sv) { return make_search_annotations(sv);};
    parser["BaseSearch"] = [this](const SV &sv) { return make_base_search(sv);};
    parser["SeqSearch"] = [this](const SV &sv) { return make_seq_search(sv);};
    parser.set_logger([](size_t line, size_t col, const std::string& msg, const std::string &rule) {
      std::cerr << line << ":" << col << ": " << msg << "\n";
    });

    F f;
    if(parser.parse(input.c_str(), f) && !error) {
      return battery::make_shared<TFormula<Allocator>, Allocator>(std::move(f));
    }
    else {
      return nullptr;
    }
  }

  private:
    static F f(const std::any& any) {
      return std::any_cast<F>(any);
    }

    static battery::tuple<F, F> itv(const std::any& any) {
      return std::any_cast<battery::tuple<F, F>>(any);
    }

    F make_error(const SV& sv, const std::string& msg) {
      if(!silent) {
        std::cerr << sv.line_info().first << ":" << sv.line_info().second << ":" << msg << std::endl;
      }
      error = true;
      return F::make_false();
    }

    F make_arity_error(const SV& sv, Sig sig, int expected, int obtained) {
      return make_error(sv, "The symbol `" + std::string(string_of_sig(sig)) +
        "` expects `" + std::to_string(expected) + "` parameters" +
        ", but we got `" + std::to_string(obtained) + "` parameters.");
    }

    F make_set_literal(const SV& sv) {
      logic_set<F> set;
      for(int i = 0; i < sv.size(); ++i) {
        try {
          auto range = std::any_cast<battery::tuple<F,F>>(sv[i]);
          set.push_back(range);
        }
        catch(std::bad_any_cast) {
          bool element_added = false;
          auto element = f(sv[i]);
          if(element.is(F::Z) && set.size() > 0) {
            auto& ub = battery::get<1>(set.back());
            if(!ub.is(F::Z)) {
              return make_error(sv, "Elements in a set are expected to be all of the same type.");
            }
            else if(ub.z() == element.z() - 1) {
              ub.z() = element.z();
              element_added = true;
            }
          }
          else if(element.is(F::LV)) {
            std::string name(element.lv().data());
            if(params.contains(name)) {
              set.push_back(battery::make_tuple(params[name], params[name]));
              element_added = true;
            }
            else {
              return make_error(sv, "Undeclared parameter `" + name + "`.");
            }
          }
          if(!element_added) {
            set.push_back(battery::make_tuple(element, element));
          }
        }
      }
      return F::make_set(set);
    }

    F make_access_literal(const SV& sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      auto index = f(sv[1]);
      int idx = -1;
      if(index.is(F::Z)) {
        idx = static_cast<int>(index.z());
      }
      else if(index.is(F::LV)) {
        if(params.contains(index.lv().data())) {
          auto pindex = params[index.lv().data()];
          if(pindex.is(F::Z)) {
            idx = static_cast<int>(pindex.z());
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
        return F::make_lvar(access_var);
      }
    }

    F make_parameter_decl(const SV& sv) {
      std::string identifier(std::any_cast<std::string>(sv[1]));
      try {
        if(params.contains(identifier)) {
          return make_error(sv, ("Parameter `" + identifier + "` already declared.").c_str());
        }
        else {
          params[identifier] = f(sv[2]);
        }
      } catch(std::bad_any_cast) {
        auto array = std::any_cast<SV>(sv[2]);
        arrays[identifier] = static_cast<int>(array.size());
        for(int i = 0; i < static_cast<int>(array.size()); ++i) {
          auto id = make_array_access(identifier, i);
          params[id] = f(array[i]);
        }
      }
      return F::make_true();
    }

    F make_variable_array_decl(const SV& sv) {
      int arraySize = static_cast<int>(f(sv[0]).z());
      auto name = std::any_cast<std::string>(sv[2]);
      arrays[name] = arraySize;
      battery::vector<F, Allocator> decl;
      for(int i = 0; i < arraySize; ++i) {
        decl.push_back(make_variable_decl(sv, make_array_access(name, i), sv[1], sv[3]));
      }
      if(sv.size() == 5) {
        auto array = resolve_array(sv, sv[4]);
        if(!array.is(F::Seq)) {
          return array;
        }
        for(int i = 0; i < array.seq().size(); ++i) {
          decl.push_back(F::make_binary(
            F::make_lvar(SymID(make_array_access(name, i))),
            eq_of_decl(decl[i]),
            array.seq(i)));
        }
      }
      return F::make_nary(AND, std::move(decl));
    }

    F update_with_annotations(const SV& sv, F formula, const SV& annots) {
      for(int i = 0; i < annots.size(); ++i) {
        auto annot = std::any_cast<SV>(annots[i]);
        auto name = std::any_cast<std::string>(annot[0]);
        if(name == "abstract") {
          if(formula.is(F::E)) {
            abstract_types[battery::get<0>(formula.exists())] = static_cast<AType>(f(annot[1]).z());
          }
          else if(!ignored_annotations.contains("abstract-on-constraint")) {
            ignored_annotations.insert("abstract-on-constraint");
            std::cerr << "% WARNING: Annotation abstract is only supported on variable declarations, it was ignored on a constraint." << std::endl;
          }
        }
        else if(name == "is_defined_var") {}
        else if(name == "defines_var") {}
        else if(name == "var_is_introduced") {}
        else if(name == "output_var" && formula.is(F::E)) {
          output.add_var(battery::get<0>(formula.exists()));
        }
        else if(name == "output_array" && formula.is(F::E)) {
          auto array_name = std::any_cast<std::string>(sv[2]);
          auto dims = std::any_cast<SV>(annot[1]);
          output.add_array_var(array_name, battery::get<0>(formula.exists()), dims);
        }
        else {
          if(!ignored_annotations.contains(name)) {
            ignored_annotations.insert(name);
            std::cerr << "% WARNING: Annotation " + name + " is unknown and was ignored." << std::endl;
          }
        }
      }
      return std::move(formula);
    }

    F make_binary(Sig sig, const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()/*size_t*/) - 1);
      }
      return F::make_binary(f(sv[1]), sig, f(sv[2]));
    }

    F make_unary_fun_eq(Sig sig, const SV &sv) {
      return make_unary_fun_eq(sig, sv, eq_of_result(sig));
    }

    F make_unary_fun_eq(Sig sig, const SV &sv, Sig eq_kind) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 1, static_cast<int>(sv.size()) - 2);
      }
      auto fun = F::make_unary(sig, f(sv[1]));
      return F::make_binary(fun, eq_kind, f(sv[2]));
    }

    F make_unary_fun(Sig sig, const SV &sv) {
      if(sv.size() != 2) {
        return make_arity_error(sv, sig, 1, static_cast<int>(sv.size()) - 1);
      }
      return F::make_unary(sig, f(sv[1]));
    }

    F make_binary_fun_eq(Sig sig, const SV &sv) {
      return make_binary_fun_eq(sig, sv, eq_of_result(sig));
    }

    F make_binary_fun_eq(Sig sig, const SV &sv, Sig eq_kind) {
      if(sv.size() != 4) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 2);
      }
      auto left = F::make_binary(f(sv[1]), sig, f(sv[2]));
      auto right = f(sv[3]);
      if(eq_kind == EQUIV && right.is_true()) {
        return left;
      }
      return F::make_binary(left, eq_kind, right);
    }

    F make_binary_fun(Sig sig, const SV& sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 1);
      }
      return F::make_binary(f(sv[1]), sig, f(sv[2]));
    }

    F make_nary_fun(Sig sig, const SV &sv) {
      FSeq seq;
      for(int i = 1; i < sv.size(); ++i) {
        seq.push_back(f(sv[i]));
      }
      return F::make_nary(sig, std::move(seq));
    }

    F make_nary_fun_eq(Sig sig, const SV &sv) {
      if(sv.size() < 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 1);
      }
      auto left = f(sv[1]);
      auto right = resolve_array(sv, sv[2]);
      if(!right.is(F::Seq)) { return right; }
      return F::make_binary(left, eq_of_result(sig), F::make_nary(sig, right.seq()));
    }

    F make_float_in(const SV &sv) {
      return F::make_binary(
          F::make_binary(f(sv[1]), RGEQ, f(sv[2])),
          AND,
          F::make_binary(f(sv[1]), RLEQ, f(sv[3])));
    }

    F make_log(int base, const SV &sv) {
      return F::make_binary(f(sv[1]), RLOG, F::make_real(base, base));
    }

    F make_log_eq(int base, const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, RLOG, 1, static_cast<int>(sv.size()) - 2);
      }
      return F::make_binary(make_log(base, sv), REQ, f(sv[2]));
    }

    /** `bool2int(a, b)`: b = bool2int(a). */
    F make_bool2int(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, BOOL2INT, 1, static_cast<int>(sv.size()) - 2);
      }
      return F::make_binary(F::make_unary(BOOL2INT, f(sv[1])), ZEQ, f(sv[2]));
    }

    /** `int2float(a, b)`: b = int2real(a). */
    F make_int2float(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, INT2REAL, 1, static_cast<int>(sv.size()) - 2);
      }
      return F::make_binary(F::make_unary(INT2REAL, f(sv[1])), REQ, f(sv[2]));
    }

    /** `bool_lt(a, b)`: a < b, that is, `not a /\ b`. */
    F make_bool_lt(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, AND, 2, static_cast<int>(sv.size()) - 1);
      }
      return F::make_binary(F::make_unary(NOT, f(sv[1])), AND, f(sv[2]));
    }

    F predicate_call(const SV &sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      if (name == "int_le") { return make_binary(ZLEQ, sv); }
      if (name == "int_lt") { return make_binary(ZLT, sv); }
      if (name == "int_ge") { return make_binary(ZGEQ, sv); }
      if (name == "int_gt") { return make_binary(ZGT, sv); }
      if (name == "int_eq") { return make_binary(ZEQ, sv); }
      if (name == "int_ne") { return make_binary(ZNEQ, sv); }
      if (name == "int_abs") { return make_unary_fun_eq(ZABS, sv); }
      if (name == "int_neg") { return make_unary_fun_eq(ZNEG, sv); }
      if (name == "int_div") { return make_binary_fun_eq(ZTDIV, sv); }
      if (name == "int_ediv") { return make_binary_fun_eq(ZEDIV, sv); }
      if (name == "int_tdiv") { return make_binary_fun_eq(ZTDIV, sv); }
      if (name == "int_cdiv") { return make_binary_fun_eq(ZCDIV, sv); }
      if (name == "int_fdiv") { return make_binary_fun_eq(ZFDIV, sv); }
      if (name == "int_mod") { return make_binary_fun_eq(ZTMOD, sv); }
      if (name == "int_emod") { return make_binary_fun_eq(ZEMOD, sv); }
      if (name == "int_tmod") { return make_binary_fun_eq(ZTMOD, sv); }
      if (name == "int_cmod") { return make_binary_fun_eq(ZCMOD, sv); }
      if (name == "int_fmod") { return make_binary_fun_eq(ZFMOD, sv); }
      if (name == "int_plus") { return make_binary_fun_eq(ZADD, sv); }
      if (name == "int_minus") { return make_binary_fun_eq(ZSUB, sv); }
      if (name == "int_pow") { return make_binary_fun_eq(ZPOW, sv); }
      if (name == "int_times") { return make_binary_fun_eq(ZMUL, sv); }
      if (name == "int_max") { return make_binary_fun_eq(ZMAX, sv); }
      if (name == "int_min") { return make_binary_fun_eq(ZMIN, sv); }
      if (name == "int_eq_reif") { return make_binary_fun_eq(ZEQ, sv, EQUIV); }
      if (name == "int_le_reif") { return make_binary_fun_eq(ZLEQ, sv, EQUIV); }
      if (name == "int_lt_reif") { return make_binary_fun_eq(ZLT, sv, EQUIV); }
      if (name == "int_ne_reif") { return make_binary_fun_eq(ZNEQ, sv, EQUIV); }
      if (name == "bool2int") { return make_bool2int(sv); }
      if (name == "bool_eq") { return make_binary(EQUIV, sv); }
      if (name == "bool_le") { return make_binary(IMPLY, sv); }
      if (name == "bool_lt") { return make_bool_lt(sv); }
      if (name == "bool_imply") { return make_binary(IMPLY, sv); }
      if (name == "bool_eq_reif") { return make_binary_fun_eq(EQUIV, sv, EQUIV); }
      if (name == "bool_le_reif") { return make_binary_fun_eq(IMPLY, sv, EQUIV); }
      if (name == "bool_lt_reif") {
        if(sv.size() != 4) {
          return make_arity_error(sv, AND, 3, static_cast<int>(sv.size()) - 1);
        }
        return F::make_binary(F::make_binary(F::make_unary(NOT, f(sv[1])), AND, f(sv[2])), EQUIV, f(sv[3]));
      }
      if (name == "bool_and") { return make_binary_fun_eq(AND, sv, EQUIV); }
      if (name == "bool_not") {
        if(sv.size() == 3) { return make_binary(XOR, sv); }
        else { return make_unary_fun(NOT, sv); }
      }
      if (name == "bool_or") { return make_binary_fun_eq(OR, sv, EQUIV); }
      if (name == "nbool_and") { return make_nary_fun(AND, sv); }
      if (name == "nbool_or") { return make_nary_fun(OR, sv); }
      if (name == "nbool_equiv") { return make_nary_fun(EQUIV, sv); }
      if (name == "bool_xor") {
        if(sv.size() == 3) { return make_binary(XOR, sv); }
        else { return make_binary_fun_eq(XOR, sv, EQUIV); }
      }
      if (name == "set_card") { return make_unary_fun_eq(CARD, sv); }
      if (name == "set_diff") { return make_binary_fun_eq(DIFFERENCE, sv); }
      if (name == "set_eq") { return make_binary(EQ, sv); }
      if (name == "set_eq_reif") { return make_binary_fun_eq(EQ, sv, EQUIV); }
      if (name == "set_in") { return make_binary(IN, sv); }
      if (name == "set_in_reif") { return make_binary_fun_eq(IN, sv, EQUIV); }
      if (name == "set_intersect") { return make_binary_fun_eq(INTERSECTION, sv); }
      if (name == "set_union") { return make_binary_fun_eq(UNION, sv); }
      if (name == "set_ne") { return make_binary(NEQ, sv); }
      if (name == "set_ne_reif") { return make_binary_fun_eq(NEQ, sv, EQUIV); }
      if (name == "set_subset") { return make_binary(SUBSETEQ, sv); }
      if (name == "set_subset_reif") { return make_binary_fun_eq(SUBSETEQ, sv, EQUIV); }
      if (name == "set_superset") { return make_binary(SUPSETEQ, sv); }
      if (name == "set_symdiff") { return make_binary_fun_eq(SYMMETRIC_DIFFERENCE, sv); }
      if (name == "set_le") { return make_binary(LEQ, sv); }
      if (name == "set_le_reif") { return make_binary_fun_eq(LEQ, sv, EQUIV); }
      if (name == "set_lt") { return make_binary(LT, sv); }
      if (name == "set_lt_reif") { return make_binary_fun_eq(LT, sv, EQUIV); }
      if (name == "float_abs") { return make_unary_fun_eq(RABS, sv); }
      if (name == "float_neg") { return make_unary_fun_eq(RNEG, sv); }
      if (name == "float_plus") { return make_binary_fun_eq(RADD, sv); }
      if (name == "float_minus") { return make_binary_fun_eq(RSUB, sv); }
      if (name == "float_times") { return make_binary_fun_eq(RMUL, sv); }
      if (name == "float_acos") { return make_unary_fun_eq(RACOS, sv); }
      if (name == "float_acosh") { return make_unary_fun_eq(RACOSH, sv); }
      if (name == "float_asin") { return make_unary_fun_eq(RASIN, sv); }
      if (name == "float_asinh") { return make_unary_fun_eq(RASINH, sv); }
      if (name == "float_atan") { return make_unary_fun_eq(RATAN, sv); }
      if (name == "float_atanh") { return make_unary_fun_eq(RATANH, sv); }
      if (name == "float_cos") { return make_unary_fun_eq(RCOS, sv); }
      if (name == "float_cosh") { return make_unary_fun_eq(RCOSH, sv); }
      if (name == "float_sin") { return make_unary_fun_eq(RSIN, sv); }
      if (name == "float_sinh") { return make_unary_fun_eq(RSINH, sv); }
      if (name == "float_tan") { return make_unary_fun_eq(RTAN, sv); }
      if (name == "float_tanh") { return make_unary_fun_eq(RTANH, sv); }
      if (name == "float_div") { return make_binary_fun_eq(RDIV, sv); }
      if (name == "float_eq") { return make_binary(REQ, sv); }
      if (name == "float_eq_reif") { return make_binary_fun_eq(REQ, sv, EQUIV); }
      if (name == "float_le") { return make_binary(RLEQ, sv); }
      if (name == "float_le_reif") { return make_binary_fun_eq(RLEQ, sv, EQUIV); }
      if (name == "float_ne") { return make_binary(RNEQ, sv); }
      if (name == "float_ne_reif") { return make_binary_fun_eq(RNEQ, sv, EQUIV); }
      if (name == "float_lt") { return make_binary(RLT, sv); }
      if (name == "float_lt_reif") { return make_binary_fun_eq(RLT, sv, EQUIV); }
      if (name == "float_in") { return make_float_in(sv); }
      if (name == "float_in_reif") {
        return F::make_binary(make_float_in(sv), EQUIV, f(sv[4]));
      }
      if (name == "float_log10") { return make_log_eq(10, sv); }
      if (name == "float_log2") { return make_log_eq(2, sv); }
      if (name == "float_min") { return make_binary_fun_eq(RMIN, sv); }
      if (name == "float_max") { return make_binary_fun_eq(RMAX, sv); }
      if (name == "float_exp") { return make_unary_fun_eq(REXP, sv); }
      if (name == "float_ln") { return make_unary_fun_eq(RLN, sv); }
      if (name == "float_pow") { return make_binary_fun_eq(RPOW, sv); }
      if (name == "float_sqrt") { return make_unary_fun_eq(RSQRT, sv); }
      if (name == "int2float") { return make_int2float(sv); }
      if (name == "array_int_element" || name == "array_var_int_element"
        || name == "array_bool_element" || name == "array_var_bool_element"
        || name == "array_set_element" || name == "array_var_set_element"
        || name == "array_float_element" || name == "array_var_float_element")
      {
        return make_element_constraint(name, sv);
      }
      if (name == "array_int_minimum") { return make_nary_fun_eq(ZMIN, sv); }
      if (name == "array_float_minimum") { return make_nary_fun_eq(RMIN, sv); }
      if (name == "array_int_maximum") { return make_nary_fun_eq(ZMAX, sv); }
      if (name == "array_float_maximum") { return make_nary_fun_eq(RMAX, sv); }
      if (name == "int_lin_eq" || name == "bool_lin_eq" || name == "float_lin_eq" ||
              name == "int_lin_eq_reif" || name == "bool_lin_eq_reif" || name == "float_lin_eq_reif")
      {
        return make_linear_constraint(name, ZEQ, sv);
      }
      if (name == "int_lin_le" || name == "bool_lin_le" || name == "float_lin_le" ||
              name == "int_lin_le_reif" || name == "bool_lin_le_reif" || name == "float_lin_le_reif")
      {
        return make_linear_constraint(name, ZLEQ, sv);
      }
      if (name == "int_lin_ne" || name == "bool_lin_ne" || name == "float_lin_ne" ||
              name == "int_lin_ne_reif" || name == "bool_lin_ne_reif" || name == "float_lin_ne_reif")
      {
        return make_linear_constraint(name, ZNEQ, sv);
      }
      if (name == "array_bool_and") { return make_boolean_constraint(name, AND, sv); }
      if (name == "array_bool_or") { return make_boolean_constraint(name, OR, sv); }
      if (name == "array_bool_xor") { return make_boolean_constraint(name, XOR, sv); }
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

    F function_call(const SV &sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      silent = true;
      bool err = error;
      error = false;
      auto p = predicate_call(sv);
      silent = false;
      if(!error) {
        return f(p);
      }
      else {
        error = err;
        if (name == "int_abs") { return make_unary_fun(ZABS, sv); }
        if (name == "int_neg") { return make_unary_fun(ZNEG, sv); }
        if (name == "int_div") { return make_binary_fun(ZTDIV, sv); }
        if (name == "int_ediv") { return make_binary_fun(ZEDIV, sv); }
        if (name == "int_fdiv") { return make_binary_fun(ZFDIV, sv); }
        if (name == "int_cdiv") { return make_binary_fun(ZCDIV, sv); }
        if (name == "int_tdiv") { return make_binary_fun(ZTDIV, sv); }
        if (name == "int_mod") { return make_binary_fun(ZTMOD, sv); }
        if (name == "int_plus") { return make_binary_fun(ZADD, sv); }
        if (name == "int_minus") { return make_binary_fun(ZSUB, sv); }
        if (name == "int_pow") { return make_binary_fun(ZPOW, sv); }
        if (name == "int_times") { return make_binary_fun(ZMUL, sv); }
        if (name == "int_max") { return make_binary_fun(ZMAX, sv); }
        if (name == "int_min") { return make_binary_fun(ZMIN, sv); }
        if (name == "bool2int") { return make_unary_fun(BOOL2INT, sv); }
        if (name == "int2float") { return make_unary_fun(INT2REAL, sv); }
        if (name == "bool_and") { return make_binary_fun(AND, sv); }
        if (name == "bool_not") { return make_unary_fun(NOT, sv); }
        if (name == "bool_or") { return make_binary_fun(OR, sv); }
        if (name == "bool_xor") { return make_binary_fun(XOR, sv); }
        if (name == "set_card") { return make_unary_fun(CARD, sv); }
        if (name == "set_diff") { return make_binary_fun(DIFFERENCE, sv); }
        if (name == "set_intersect") { return make_binary_fun(INTERSECTION, sv); }
        if (name == "set_union") { return make_binary_fun(UNION, sv); }
        if (name == "set_symdiff") { return make_binary_fun(SYMMETRIC_DIFFERENCE, sv); }
        if (name == "float_abs") { return make_unary_fun(RABS, sv); }
        if (name == "float_neg") { return make_unary_fun(RNEG, sv); }
        if (name == "float_plus") { return make_binary_fun(RADD, sv); }
        if (name == "float_minus") { return make_binary_fun(RSUB, sv); }
        if (name == "float_times") { return make_binary_fun(RMUL, sv); }
        if (name == "float_acos") { return make_unary_fun(RACOS, sv); }
        if (name == "float_acosh") { return make_unary_fun(RACOSH, sv); }
        if (name == "float_asin") { return make_unary_fun(RASIN, sv); }
        if (name == "float_asinh") { return make_unary_fun(RASINH, sv); }
        if (name == "float_atan") { return make_unary_fun(RATAN, sv); }
        if (name == "float_atanh") { return make_unary_fun(RATANH, sv); }
        if (name == "float_cos") { return make_unary_fun(RCOS, sv); }
        if (name == "float_cosh") { return make_unary_fun(RCOSH, sv); }
        if (name == "float_sin") { return make_unary_fun(RSIN, sv); }
        if (name == "float_sinh") { return make_unary_fun(RSINH, sv); }
        if (name == "float_tan") { return make_unary_fun(RTAN, sv); }
        if (name == "float_tanh") { return make_unary_fun(RTANH, sv); }
        if (name == "float_div") { return make_binary_fun(RDIV, sv); }
        if (name == "float_log10") { return make_log(10, sv); }
        if (name == "float_log2") { return make_log(2, sv); }
        if (name == "float_min") { return make_binary_fun(RMIN, sv); }
        if (name == "float_max") { return make_binary_fun(RMAX, sv); }
        if (name == "float_exp") { return make_unary_fun(REXP, sv); }
        if (name == "float_ln") { return make_unary_fun(RLN, sv); }
        if (name == "float_pow") { return make_binary_fun(RPOW, sv); }
        if (name == "float_sqrt") { return make_unary_fun(RSQRT, sv); }
        return make_error(sv, "Unknown function or predicate symbol `" + name + "`");
      }
    }

    F make_statements(const SV& sv) {
      if(sv.size() == 1) {
        return f(sv[0]);
      }
      else {
        FSeq children;
        for(int i = 0; i < sv.size(); ++i) {
          F formula = f(sv[i]);
          if(!formula.is_true()) {
            children.push_back(formula);
          }
        }
        return F::make_nary(AND, std::move(children));
      }
    }

    F make_existential(const SV& sv, const So& ty, const std::string& name, const std::any& sv_annots) {
      auto f = F::make_exists(SymID(name.data()),
        ty);
      auto annots = std::any_cast<SV>(sv_annots);
      return update_with_annotations(sv, f, annots);
    }

    template<class S>
    std::string make_array_access(const S& name, int i) {
      return std::string(name.data()) + "[" + std::to_string(i+1) + "]"; // FlatZinc array starts at 1.
    }

    F make_variable_init_decl(const SV& sv) {
      auto name = std::any_cast<std::string>(sv[1]);
      auto var_decl = make_variable_decl(sv, name, sv[0], sv[2]);
      if(sv.size() == 4) {
        Sig eq = eq_of_decl(var_decl);
        return F::make_binary(std::move(var_decl), AND,
          F::make_binary(
            F::make_lvar(SymID(name.data())),
            eq,
            f(sv[3])));
      }
      else {
        return std::move(var_decl);
      }
    }

    F make_variable_decl(const SV& sv, const std::string& name, const std::any& typeVar, const std::any& annots) {
      try {
        auto ty = std::any_cast<So>(typeVar);
        return make_existential(sv, ty, name, annots);
      }
      catch(std::bad_any_cast) {
        auto typeValue = f(typeVar);
        auto inConstraint = F::make_binary(F::make_lvar(SymID(name.data())), IN, typeValue);
        auto sort = typeValue.sort();
        if(!sort.has_value() || !sort->is_set()) {
          return make_error(sv, "We only allow type-value of variables to be of type Set.");
        }
        auto exists = make_existential(sv, *(sort->sub), name, annots);
        return F::make_binary(std::move(exists), AND, std::move(inConstraint));
      }
    }

    F make_element_constraint(const std::string& name, const SV& sv) {
      if(sv.size() < 4) {
        return make_error(sv, "`" + name + "` expects 3 parameters, but we got `" + std::to_string(sv.size()-1) + "` parameters");
      }
      auto index = f(sv[1]);
      auto array = resolve_array(sv, sv[2]);
      if(!array.is(F::Seq)) {
        return array;
      }
      auto value = f(sv[3]);
      Sig eq = name.find("bool") != std::string::npos ? EQUIV
        : (name.find("float") != std::string::npos ? REQ
        : (name.find("set") != std::string::npos ? EQ : ZEQ));
      FSeq seq;
      for(int i = 0; i < array.seq().size(); ++i) {
        // index = (i+1) ==> varName = value
        seq.push_back(F::make_binary(
          F::make_binary(index, ZEQ, F::make_z(i+1)),
          IMPLY,
          F::make_binary(array.seq(i), eq, value)));
      }
      return F::make_nary(AND, std::move(seq));
    }

    F resolve_bool(const SV& sv, const std::any& any) {
      try {
        auto boolParam = f(any);
        if(boolParam.is(F::LV)) {
          std::string paramName(boolParam.lv().data());
          if(params.contains(paramName)) {
            boolParam = params[paramName];
          }
          else {
            return make_error(sv, "Undeclared parameter `" + paramName + "`.");
          }
        }
        if(boolParam.is(F::B)) {
          return boolParam;
        }
        else {
          return make_error(sv, "Expects a Boolean parameter.");
        }
      }
      catch(std::bad_any_cast) {
        return make_error(sv, "Expects a Boolean parameter.");
      }
    }

    // We return the elements inside the array in the form `arr[1] /\ arr[2] /\ ... /\ arr[N]`.
    // The array can either be a literal array directly, or the name of an array.
    F resolve_array(const SV& sv, const std::any& any) {
      FSeq seq;
      try {
        auto arrayVar = f(any);
        if(arrayVar.is(F::LV)) {
          std::string arrayName(arrayVar.lv().data());
          if(arrays.contains(arrayName)) {
            int size = arrays[arrayName];
            for(int i = 0; i < size; ++i) {
              auto varName = make_array_access(arrayName, i);
              if(params.contains(varName)) {
                seq.push_back(params[varName]);
              }
              else {
                seq.push_back(F::make_lvar(SymID(varName.data())));
              }
            }
          }
          else {
            return make_error(sv, "Unknown array parameter `" + arrayName + "`");
          }
        }
        else {
          return make_error(sv, "Expects an array or the name of an array.");
        }
      }
      catch(std::bad_any_cast) {
        try {
          auto array = std::any_cast<SV>(any);
          for(int i = 0; i < array.size(); ++i) {
            seq.push_back(f(array[i]));
          }
        }
        catch(std::bad_any_cast) {
          return make_error(sv, "Expects an array of valid elements.");
        }
      }
      return F::make_nary(AND, std::move(seq));
    }

    /** `sig` is the integer comparison (`ZEQ`, `ZLEQ` or `ZNEQ`), it is mapped to the real comparison for `float_lin_*` constraints. */
    F make_linear_constraint(const std::string& name, Sig sig, const SV& sv) {
      if(sv.size() != 4 && sv.size() != 5) {
        return make_error(sv, "`" + name + "` expects 3 (or 4 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      auto as = resolve_array(sv, sv[1]);
      if(!as.is(F::Seq)) { return as; }
      auto bs = resolve_array(sv, sv[2]);
      if(!bs.is(F::Seq)) { return bs; }
      auto c = f(sv[3]);
      if(as.seq().size() != bs.seq().size()) {
        return make_error(sv, "`" + name + "` expects arrays of the same size.");
      }
      bool is_float = name.starts_with("float_");
      bool is_bool = name.starts_with("bool_");
      Sig mul = is_float ? RMUL : ZMUL;
      Sig add = is_float ? RADD : ZADD;
      if(is_float) {
        sig = sig == ZEQ ? REQ : (sig == ZLEQ ? RLEQ : RNEQ);
      }
      FSeq sum;
      for(int i = 0; i < as.seq().size(); ++i) {
        sum.push_back(F::make_binary(as.seq(i), mul, is_bool ? F::make_unary(BOOL2INT, bs.seq(i)) : bs.seq(i)));
      }
      F linearCons =
          sum.size() == 1
        ? F::make_binary(std::move(sum[0]), sig, c)
        : F::make_binary(F::make_nary(add, std::move(sum)), sig, c);
      if(sv.size() == 5) { // reified version.
        return F::make_binary(f(sv[4]), EQUIV, std::move(linearCons));
      }
      else {
        return std::move(linearCons);
      }
    }

    F make_boolean_constraint(const std::string& name, Sig sig, const SV& sv) {
      if(sv.size() != 2 && sv.size() != 3) {
        return make_error(sv, "`" + name + "` expects 1 (or 2 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      auto array = resolve_array(sv, sv[1]);
      if(!array.is(F::Seq)) { return array; }
      if(sv.size() == 3) { // reified
        return F::make_binary(f(sv[2]), EQUIV, F::make_nary(sig, array.seq()));
      }
      else {
        return F::make_nary(sig, array.seq());
      }
    }

    F make_boolean_clause(const std::string& name, const SV& sv) {
      if(sv.size() != 3 && sv.size() != 4) {
        return make_error(sv, "`" + name + "` expects 2 (or 3 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      auto as = resolve_array(sv, sv[1]);
      if(!as.is(F::Seq)) { return as; }
      auto bs = resolve_array(sv, sv[2]);
      if(!bs.is(F::Seq)) { return bs; }
      FSeq negs;
      for(int i = 0; i < bs.seq().size(); ++i) {
        negs.push_back(F::make_unary(NOT, bs.seq(i)));
      }
      F clause = F::make_binary(F::make_nary(OR, as.seq()), OR, F::make_nary(OR, negs));
      if(sv.size() == 4) {
        return F::make_binary(f(sv[3]), EQUIV, std::move(clause));
      }
      else {
        return std::move(clause);
      }
    }

    /** Given a cell `f` in the context of a table constraint, and `sort` the type of the variable.
     * If `f` represents the values taken by an integer variable, then 2147483647 and {} are the wildcards.
     * If `f` represents the values taken by a set of integer variable, then {2147483647} is the wildcard.
     */
    bool is_wildcard(const F& f, So sort) {
      if(sort.is_int()) {
        return (f.is(F::Z) && f.z() == 2147483647)
            || (f.is(F::S) && f.s().size() == 0);
      }
      else if(sort.is_set() && f.is(F::S) && f.s().size() == 1) {
        auto l = battery::get<0>(f.s()[0]);
        auto u = battery::get<1>(f.s()[0]);
        return l.is(F::Z) && u.is(F::Z) && l.z() == 2147483647 && u.z() == 2147483647;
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

    F make_table_constraint(const std::string& name, const SV& sv, TableKind kind) {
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
        auto boolParam = resolve_bool(sv, sv[1]);
        if(!boolParam.is(F::B)) { return boolParam; }
        positive = boolParam.b();
        ++header_idx;
        ++table_idx;
      }
      auto header = resolve_array(sv, sv[header_idx]);
      if(!header.is(F::Seq)) { return header; }
      auto table = resolve_array(sv, sv[table_idx]);
      if(!table.is(F::Seq)) { return table; }
      size_t num_t_cols = (kind == TableKind::BASIC) ? header.seq().size() * 2 : header.seq().size();
      if(table.seq().size() % num_t_cols != 0) {
        return make_error(sv, "`" + name + "` expects the number of variables is equal to the number of columns of the table (or twice for basic tables).");
      }
      size_t num_cols = header.seq().size();
      size_t num_rows = table.seq().size() / header.seq().size();
      So sort = sort_of_table_constraint(name);
      FSeq disjuncts;
      for(int i = 0; i < num_rows; ++i) {
        FSeq conjuncts;
        for(int z = 0; z < num_cols; ++z) {
          int j = z * (kind == TableKind::BASIC ? 2 : 1);
          auto cell = table.seq(i*num_t_cols + j);
          auto var = header.seq(z);
          switch(kind) {
            case TableKind::SHORT: {
              if(is_wildcard(cell, sort)) { continue; }
            }
            case TableKind::PLAIN: { // x[j] == t[i][j]
              if(!cell.is(F::S) && !cell.is(F::Z) && !cell.is(F::B)) {
                return make_error(sv, "`" + name + "` expects each cell to be an integer, a set or a Boolean.");
              }
              conjuncts.push_back(F::make_binary(var, eq_of_value(cell), cell));
              break;
            }
            case TableKind::COMPRESSED: {
              if(!cell.is(F::S)) {
                return make_error(sv, "`" + name + "` expects each cell to be a set.");
              }
              if(is_wildcard(cell, sort)) { continue; }
              conjuncts.push_back(F::make_binary(var, IN, cell));
              break;
            }
            case TableKind::BASIC: {
              auto l = cell;
              auto u = table.seq(i*num_t_cols + j + 1);
              if(!l.is(F::S) && !l.is(F::Z) && !u.is(F::S) && !u.is(F::Z)) {
                return make_error(sv, "`" + name + "` expects each cell to be an integer or a set.");
              }
              if(!is_wildcard(l, sort)) {
                if(l.is(F::Z)) {
                  conjuncts.push_back(F::make_binary(var, ZGEQ, l));
                }
                else {
                  conjuncts.push_back(F::make_binary(var, SUPSETEQ, l));
                }
              }
              if(!is_wildcard(u, sort)) {
                if(u.is(F::Z)) {
                  conjuncts.push_back(F::make_binary(var, ZLEQ, u));
                }
                else {
                  conjuncts.push_back(F::make_binary(var, SUBSETEQ, u));
                }
              }
              break;
            }
          }
        }
        if(conjuncts.size() == 0) {
          return F::make_true();
        }
        else if(conjuncts.size() == 1) {
          disjuncts.push_back(std::move(conjuncts[0]));
        }
        else {
          disjuncts.push_back(F::make_nary(AND, std::move(conjuncts)));
        }
      }
      if(disjuncts.size() == 0) {
        return F::make_false();
      }
      else if(disjuncts.size() == 1) {
        return std::move(disjuncts[0]);
      }
      else {
        return F::make_nary(OR, std::move(disjuncts));
      }
    }

    F make_solve_item(const SV& sv) {
      if(sv.size() == 1) {
        return f(sv[0]);
      }
      else {
        if(f(sv[1]).is_true()) {
          return f(sv[0]);
        }
        else {
          return F::make_binary(f(sv[0]), AND, f(sv[1]));
        }
      }
    }

    void make_seq_search(const SV& sv, FSeq& seq) {
      for(int i = 0; i < sv.size(); ++i) {
        const auto& sub_search = f(sv[i]);
        if(sub_search.is(F::Seq) && sub_search.sig() == AND) {
          for(int j = 0; j < sub_search.seq().size(); ++j) {
            seq.push_back(sub_search.seq(j));
          }
        }
        else {
          seq.push_back(sub_search);
        }
      }
    }

    F make_seq_search(const SV& sv) {
      FSeq seq;
      make_seq_search(sv, seq);
      return F::make_nary(AND, seq);
    }

    F make_base_search(const SV& sv) {
      FSeq seq;
      seq.push_back(F::make_nary(bstring(std::any_cast<std::string>(sv[1]).data()), FSeq{}));
      seq.push_back(F::make_nary(bstring(std::any_cast<std::string>(sv[2]).data()), FSeq{}));
      auto array = resolve_array(sv, sv[0]);
      for(int i = 0; i < array.seq().size(); ++i) {
        if(array.seq(i).is_variable()) {
          seq.push_back(array.seq(i));
        }
      }
      return F::make_nary("search", seq);
    }

    F make_search_annotations(const SV& sv) {
      if(sv.size() == 1) {
        return f(sv[0]);
      }
      else {
        return make_seq_search(sv);
      }
    }
  };

/** A FlatZinc parser building the formula directly in a `FormulaArena`: the statements of the model are added to the roots of the arena.
 * It produces the same formula as `FlatZincParser` (as given by `to_tformula`), but a parameter is a single term shared by all the constraints using it. */
template <class Allocator>
class FlatZincArenaParser {
  using allocator_type = Allocator;
  using arena_type = FormulaArena<allocator_type>;
  using T = Term<allocator_type>;
  using SV = peg::SemanticValues;
  using So = Sort<allocator_type>;
  using Itv = battery::tuple<Ref, Ref>;
  using Refs = battery::vector<Ref, allocator_type>;

  arena_type& arena;
  std::map<std::string, Ref> params; // Name and value of the parameters occuring in the model.
  std::map<std::string, int> arrays; // Size of all named arrays (parameters and variables).
  bool error; // If an error was found during parsing.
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
    arena(arena), error(false), silent(false), output(output), abstract_types(abstract_types) {}

  /** Parse `input` and add its statements to the roots of the arena (the statements `true` are omitted).
   * \return `false` if the input could not be parsed; the content of the arena is then unspecified. */
  bool parse(const std::string& input) {
    peg::parser parser(flatzinc_grammar());

    assert(static_cast<bool>(parser) == true);

    parser["Integer"] = [this](const SV &sv) { return arena.make_int(sv.token_to_number<logic_int>()); };
    parser["Real"] = [this](const SV &sv) {
      auto r = string_to_real(sv.token_to_string());
      return arena.make_real(battery::get<0>(r), battery::get<1>(r));
    };
    parser["Boolean"] = [](const SV &sv) { return Ref::boolean(sv.token_to_string() == "true"); };
    parser["Identifier"] = [](const SV &sv) { return sv.token_to_string(); };
    parser["Set"] = [this](const SV &sv) { return make_set_literal(sv); };
    parser["InnerSetRange"] = [](const SV &sv) { return battery::make_tuple(ref(sv[0]), ref(sv[1])); };
    parser["SetRange"] = [this](const SV &sv) {
      auto range = itv(sv[0]);
      return arena.make_set({battery::get<0>(range), battery::get<1>(range)});
    };
    parser["ArrayAccess"] = [this](const SV &sv) { return make_access_literal(sv); };
    parser["LiteralArray"] = [](const SV &sv) { return sv; };
    parser["ParameterDecl"] = [this] (const SV &sv) { return make_parameter_decl(sv); };
    parser["PredicateDecl"] = [] (const SV &sv) { return Ref::boolean(true); };
    parser["VariableLit"] = [](const SV &sv) { return Ref::var(SymID(std::any_cast<std::string>(sv[0]))); };
    parser["IntType"] = [](const SV &sv) { return So(So::Int); };
    parser["RealType"] = [](const SV &sv) { return So(So::Real); };
    parser["BoolType"] = [](const SV &sv) { return So(So::Bool); };
    parser["SetType"] = [](const SV &sv) { return So(So::Set, std::any_cast<So>(sv[0])); };
    parser["Annotations"] = [](const SV &sv) { return sv; };
    parser["Annotation"] = [](const SV &sv) { return sv; };
    // When we have `var set of 1..5: s;`, what it means is that `s in {}..{1..5}`, i.e., a set between {} and {1..5}.
    parser["SetValue"] = [this](const SV &sv) { return arena.make_set({make_empty_set(), ref(sv[0])}); };
    parser["VariableDecl"] = [this](const SV &sv) { return make_variable_init_decl(sv); };
    parser["VarArrayDecl"] = [this](const SV &sv) { return make_variable_array_decl(sv); };
    parser["ConstraintDecl"] = [this](const SV &sv) { return update_with_annotations(sv, ref(sv[0]), std::any_cast<SV>(sv[1])); };
    parser["FunctionCall"] = [this](const SV &sv) { return function_call(sv); };
    parser["PredicateCall"] = [this](const SV &sv) { return predicate_call(sv); };
    parser["Statements"] = [this](const SV &sv) { make_statements(sv); };
    parser["MinimizeItem"] = [this](const SV &sv) { return arena.make(MINIMIZE, {ref(sv[0])}); };
    parser["MaximizeItem"] = [this](const SV &sv) { return arena.make(MAXIMIZE, {ref(sv[0])}); };
    parser["SatisfyItem"] = [](const SV &sv) { return Ref::boolean(true); };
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
    static Ref ref(const std::any& any) {
      return std::any_cast<Ref>(any);
    }

    static Itv itv(const std::any& any) {
      return std::any_cast<Itv>(any);
    }

    T term(Ref r) const {
      return T(arena, r);
    }

    Refs make_refs() const {
      return Refs(arena.get_allocator());
    }

    /** `sig(children...)`, the children `sig(...)` are merged into the new term if `sig` is associative (as `TFormula::make_nary`). */
    Ref make(Sig sig, const Refs& children) {
      return arena.make(sig, battery::span<const Ref>(children.data(), children.size()));
    }

    /** An application of the extended symbol `name` (never flattened). */
    Ref make(const std::string& name, const Refs& children) {
      return arena.make(SymID(name), battery::span<const Ref>(children.data(), children.size()), false);
    }

    Ref make_empty_set() {
      return arena.make_set(battery::span<const Ref>());
    }

    Ref make_error(const SV& sv, const std::string& msg) {
      if(!silent) {
        std::cerr << sv.line_info().first << ":" << sv.line_info().second << ":" << msg << std::endl;
      }
      error = true;
      return Ref::boolean(false);
    }

    Ref make_arity_error(const SV& sv, Sig sig, int expected, int obtained) {
      return make_error(sv, "The symbol `" + std::string(string_of_sig(sig)) +
        "` expects `" + std::to_string(expected) + "` parameters" +
        ", but we got `" + std::to_string(obtained) + "` parameters.");
    }

    /** The bounds `l1, u1, ..., ln, un` of the set are accumulated in `bounds`, consecutive integers are merged in a single interval. */
    Ref make_set_literal(const SV& sv) {
      Refs bounds = make_refs();
      for(int i = 0; i < sv.size(); ++i) {
        try {
          auto range = std::any_cast<Itv>(sv[i]);
          bounds.push_back(battery::get<0>(range));
          bounds.push_back(battery::get<1>(range));
        }
        catch(const std::bad_any_cast&) {
          bool element_added = false;
          Ref element = ref(sv[i]);
          if(arena.is_int(element) && bounds.size() > 0) {
            Ref& ub = bounds.back();
            if(!arena.is_int(ub)) {
              return make_error(sv, "Elements in a set are expected to be all of the same type.");
            }
            else if(arena.int_value(ub) == arena.int_value(element) - 1) {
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
      return arena.make_set(battery::span<const Ref>(bounds.data(), bounds.size()));
    }

    Ref make_access_literal(const SV& sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      Ref index = ref(sv[1]);
      int idx = -1;
      if(arena.is_int(index)) {
        idx = static_cast<int>(arena.int_value(index));
      }
      else if(index.is_var()) {
        if(params.contains(index.var().data())) {
          Ref pindex = params[index.var().data()];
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
        return Ref::var(SymID(access_var));
      }
    }

    Ref make_parameter_decl(const SV& sv) {
      std::string identifier(std::any_cast<std::string>(sv[1]));
      try {
        if(params.contains(identifier)) {
          return make_error(sv, ("Parameter `" + identifier + "` already declared.").c_str());
        }
        else {
          Ref value = ref(sv[2]);
          params[identifier] = value;
        }
      } catch(const std::bad_any_cast&) {
        auto array = std::any_cast<SV>(sv[2]);
        arrays[identifier] = static_cast<int>(array.size());
        for(int i = 0; i < static_cast<int>(array.size()); ++i) {
          auto id = make_array_access(identifier, i);
          params[id] = ref(array[i]);
        }
      }
      return Ref::boolean(true);
    }

    Ref make_variable_array_decl(const SV& sv) {
      int arraySize = static_cast<int>(term(ref(sv[0])).z());
      auto name = std::any_cast<std::string>(sv[2]);
      arrays[name] = arraySize;
      Refs decl = make_refs();
      for(int i = 0; i < arraySize; ++i) {
        decl.push_back(make_variable_decl(sv, make_array_access(name, i), sv[1], sv[3]));
      }
      if(sv.size() == 5) {
        Refs array = make_refs();
        if(!resolve_array(sv, sv[4], array)) {
          return Ref::boolean(false);
        }
        for(int i = 0; i < array.size(); ++i) {
          Sig eq = eq_of_decl(term(decl[i]));
          decl.push_back(arena.make(eq, {Ref::var(SymID(make_array_access(name, i))), array[i]}));
        }
      }
      return make(AND, decl);
    }

    Ref update_with_annotations(const SV& sv, Ref formula, const SV& annots) {
      for(int i = 0; i < annots.size(); ++i) {
        auto annot = std::any_cast<SV>(annots[i]);
        auto name = std::any_cast<std::string>(annot[0]);
        if(name == "abstract") {
          if(arena.is_exists(formula)) {
            abstract_types[arena.exists_var(formula)] = static_cast<AType>(term(ref(annot[1])).z());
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

    Ref make_binary(Sig sig, const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()/*size_t*/) - 1);
      }
      return arena.make(sig, {ref(sv[1]), ref(sv[2])});
    }

    Ref make_unary_fun_eq(Sig sig, const SV &sv) {
      return make_unary_fun_eq(sig, sv, eq_of_result(sig));
    }

    Ref make_unary_fun_eq(Sig sig, const SV &sv, Sig eq_kind) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 1, static_cast<int>(sv.size()) - 2);
      }
      Ref fun = arena.make(sig, {ref(sv[1])});
      return arena.make(eq_kind, {fun, ref(sv[2])});
    }

    Ref make_unary_fun(Sig sig, const SV &sv) {
      if(sv.size() != 2) {
        return make_arity_error(sv, sig, 1, static_cast<int>(sv.size()) - 1);
      }
      return arena.make(sig, {ref(sv[1])});
    }

    Ref make_binary_fun_eq(Sig sig, const SV &sv) {
      return make_binary_fun_eq(sig, sv, eq_of_result(sig));
    }

    Ref make_binary_fun_eq(Sig sig, const SV &sv, Sig eq_kind) {
      if(sv.size() != 4) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 2);
      }
      Ref left = arena.make(sig, {ref(sv[1]), ref(sv[2])});
      Ref right = ref(sv[3]);
      if(eq_kind == EQUIV && term(right).is_true()) {
        return left;
      }
      return arena.make(eq_kind, {left, right});
    }

    Ref make_binary_fun(Sig sig, const SV& sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 1);
      }
      return arena.make(sig, {ref(sv[1]), ref(sv[2])});
    }

    Ref make_nary_fun(Sig sig, const SV &sv) {
      Refs seq = make_refs();
      for(int i = 1; i < sv.size(); ++i) {
        seq.push_back(ref(sv[i]));
      }
      return make(sig, seq);
    }

    Ref make_nary_fun_eq(Sig sig, const SV &sv) {
      if(sv.size() < 3) {
        return make_arity_error(sv, sig, 2, static_cast<int>(sv.size()) - 1);
      }
      Ref left = ref(sv[1]);
      Refs right = make_refs();
      if(!resolve_array(sv, sv[2], right)) { return Ref::boolean(false); }
      return arena.make(eq_of_result(sig), {left, make(sig, right)});
    }

    Ref make_float_in(const SV &sv) {
      Ref x = ref(sv[1]);
      Ref lb = arena.make(RGEQ, {x, ref(sv[2])});
      Ref ub = arena.make(RLEQ, {x, ref(sv[3])});
      return arena.make(AND, {lb, ub});
    }

    Ref make_log(int base, const SV &sv) {
      return arena.make(RLOG, {ref(sv[1]), arena.make_real(base, base)});
    }

    Ref make_log_eq(int base, const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, RLOG, 1, static_cast<int>(sv.size()) - 2);
      }
      return arena.make(REQ, {make_log(base, sv), ref(sv[2])});
    }

    /** `bool2int(a, b)`: b = bool2int(a). */
    Ref make_bool2int(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, BOOL2INT, 1, static_cast<int>(sv.size()) - 2);
      }
      return arena.make(ZEQ, {arena.make(BOOL2INT, {ref(sv[1])}), ref(sv[2])});
    }

    /** `int2float(a, b)`: b = int2real(a). */
    Ref make_int2float(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, INT2REAL, 1, static_cast<int>(sv.size()) - 2);
      }
      return arena.make(REQ, {arena.make(INT2REAL, {ref(sv[1])}), ref(sv[2])});
    }

    /** `bool_lt(a, b)`: a < b, that is, `not a /\ b`. */
    Ref make_bool_lt(const SV &sv) {
      if(sv.size() != 3) {
        return make_arity_error(sv, AND, 2, static_cast<int>(sv.size()) - 1);
      }
      return arena.make(AND, {arena.make(NOT, {ref(sv[1])}), ref(sv[2])});
    }

    Ref predicate_call(const SV &sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      if (name == "int_le") { return make_binary(ZLEQ, sv); }
      if (name == "int_lt") { return make_binary(ZLT, sv); }
      if (name == "int_ge") { return make_binary(ZGEQ, sv); }
      if (name == "int_gt") { return make_binary(ZGT, sv); }
      if (name == "int_eq") { return make_binary(ZEQ, sv); }
      if (name == "int_ne") { return make_binary(ZNEQ, sv); }
      if (name == "int_abs") { return make_unary_fun_eq(ZABS, sv); }
      if (name == "int_neg") { return make_unary_fun_eq(ZNEG, sv); }
      if (name == "int_div") { return make_binary_fun_eq(ZTDIV, sv); }
      if (name == "int_ediv") { return make_binary_fun_eq(ZEDIV, sv); }
      if (name == "int_tdiv") { return make_binary_fun_eq(ZTDIV, sv); }
      if (name == "int_cdiv") { return make_binary_fun_eq(ZCDIV, sv); }
      if (name == "int_fdiv") { return make_binary_fun_eq(ZFDIV, sv); }
      if (name == "int_mod") { return make_binary_fun_eq(ZTMOD, sv); }
      if (name == "int_emod") { return make_binary_fun_eq(ZEMOD, sv); }
      if (name == "int_tmod") { return make_binary_fun_eq(ZTMOD, sv); }
      if (name == "int_cmod") { return make_binary_fun_eq(ZCMOD, sv); }
      if (name == "int_fmod") { return make_binary_fun_eq(ZFMOD, sv); }
      if (name == "int_plus") { return make_binary_fun_eq(ZADD, sv); }
      if (name == "int_minus") { return make_binary_fun_eq(ZSUB, sv); }
      if (name == "int_pow") { return make_binary_fun_eq(ZPOW, sv); }
      if (name == "int_times") { return make_binary_fun_eq(ZMUL, sv); }
      if (name == "int_max") { return make_binary_fun_eq(ZMAX, sv); }
      if (name == "int_min") { return make_binary_fun_eq(ZMIN, sv); }
      if (name == "int_eq_reif") { return make_binary_fun_eq(ZEQ, sv, EQUIV); }
      if (name == "int_le_reif") { return make_binary_fun_eq(ZLEQ, sv, EQUIV); }
      if (name == "int_lt_reif") { return make_binary_fun_eq(ZLT, sv, EQUIV); }
      if (name == "int_ne_reif") { return make_binary_fun_eq(ZNEQ, sv, EQUIV); }
      if (name == "bool2int") { return make_bool2int(sv); }
      if (name == "bool_eq") { return make_binary(EQUIV, sv); }
      if (name == "bool_le") { return make_binary(IMPLY, sv); }
      if (name == "bool_lt") { return make_bool_lt(sv); }
      if (name == "bool_imply") { return make_binary(IMPLY, sv); }
      if (name == "bool_eq_reif") { return make_binary_fun_eq(EQUIV, sv, EQUIV); }
      if (name == "bool_le_reif") { return make_binary_fun_eq(IMPLY, sv, EQUIV); }
      if (name == "bool_lt_reif") {
        if(sv.size() != 4) {
          return make_arity_error(sv, AND, 3, static_cast<int>(sv.size()) - 1);
        }
        Ref lt = arena.make(AND, {arena.make(NOT, {ref(sv[1])}), ref(sv[2])});
        return arena.make(EQUIV, {lt, ref(sv[3])});
      }
      if (name == "bool_and") { return make_binary_fun_eq(AND, sv, EQUIV); }
      if (name == "bool_not") {
        if(sv.size() == 3) { return make_binary(XOR, sv); }
        else { return make_unary_fun(NOT, sv); }
      }
      if (name == "bool_or") { return make_binary_fun_eq(OR, sv, EQUIV); }
      if (name == "nbool_and") { return make_nary_fun(AND, sv); }
      if (name == "nbool_or") { return make_nary_fun(OR, sv); }
      if (name == "nbool_equiv") { return make_nary_fun(EQUIV, sv); }
      if (name == "bool_xor") {
        if(sv.size() == 3) { return make_binary(XOR, sv); }
        else { return make_binary_fun_eq(XOR, sv, EQUIV); }
      }
      if (name == "set_card") { return make_unary_fun_eq(CARD, sv); }
      if (name == "set_diff") { return make_binary_fun_eq(DIFFERENCE, sv); }
      if (name == "set_eq") { return make_binary(EQ, sv); }
      if (name == "set_eq_reif") { return make_binary_fun_eq(EQ, sv, EQUIV); }
      if (name == "set_in") { return make_binary(IN, sv); }
      if (name == "set_in_reif") { return make_binary_fun_eq(IN, sv, EQUIV); }
      if (name == "set_intersect") { return make_binary_fun_eq(INTERSECTION, sv); }
      if (name == "set_union") { return make_binary_fun_eq(UNION, sv); }
      if (name == "set_ne") { return make_binary(NEQ, sv); }
      if (name == "set_ne_reif") { return make_binary_fun_eq(NEQ, sv, EQUIV); }
      if (name == "set_subset") { return make_binary(SUBSETEQ, sv); }
      if (name == "set_subset_reif") { return make_binary_fun_eq(SUBSETEQ, sv, EQUIV); }
      if (name == "set_superset") { return make_binary(SUPSETEQ, sv); }
      if (name == "set_symdiff") { return make_binary_fun_eq(SYMMETRIC_DIFFERENCE, sv); }
      if (name == "set_le") { return make_binary(LEQ, sv); }
      if (name == "set_le_reif") { return make_binary_fun_eq(LEQ, sv, EQUIV); }
      if (name == "set_lt") { return make_binary(LT, sv); }
      if (name == "set_lt_reif") { return make_binary_fun_eq(LT, sv, EQUIV); }
      if (name == "float_abs") { return make_unary_fun_eq(RABS, sv); }
      if (name == "float_neg") { return make_unary_fun_eq(RNEG, sv); }
      if (name == "float_plus") { return make_binary_fun_eq(RADD, sv); }
      if (name == "float_minus") { return make_binary_fun_eq(RSUB, sv); }
      if (name == "float_times") { return make_binary_fun_eq(RMUL, sv); }
      if (name == "float_acos") { return make_unary_fun_eq(RACOS, sv); }
      if (name == "float_acosh") { return make_unary_fun_eq(RACOSH, sv); }
      if (name == "float_asin") { return make_unary_fun_eq(RASIN, sv); }
      if (name == "float_asinh") { return make_unary_fun_eq(RASINH, sv); }
      if (name == "float_atan") { return make_unary_fun_eq(RATAN, sv); }
      if (name == "float_atanh") { return make_unary_fun_eq(RATANH, sv); }
      if (name == "float_cos") { return make_unary_fun_eq(RCOS, sv); }
      if (name == "float_cosh") { return make_unary_fun_eq(RCOSH, sv); }
      if (name == "float_sin") { return make_unary_fun_eq(RSIN, sv); }
      if (name == "float_sinh") { return make_unary_fun_eq(RSINH, sv); }
      if (name == "float_tan") { return make_unary_fun_eq(RTAN, sv); }
      if (name == "float_tanh") { return make_unary_fun_eq(RTANH, sv); }
      if (name == "float_div") { return make_binary_fun_eq(RDIV, sv); }
      if (name == "float_eq") { return make_binary(REQ, sv); }
      if (name == "float_eq_reif") { return make_binary_fun_eq(REQ, sv, EQUIV); }
      if (name == "float_le") { return make_binary(RLEQ, sv); }
      if (name == "float_le_reif") { return make_binary_fun_eq(RLEQ, sv, EQUIV); }
      if (name == "float_ne") { return make_binary(RNEQ, sv); }
      if (name == "float_ne_reif") { return make_binary_fun_eq(RNEQ, sv, EQUIV); }
      if (name == "float_lt") { return make_binary(RLT, sv); }
      if (name == "float_lt_reif") { return make_binary_fun_eq(RLT, sv, EQUIV); }
      if (name == "float_in") { return make_float_in(sv); }
      if (name == "float_in_reif") {
        return arena.make(EQUIV, {make_float_in(sv), ref(sv[4])});
      }
      if (name == "float_log10") { return make_log_eq(10, sv); }
      if (name == "float_log2") { return make_log_eq(2, sv); }
      if (name == "float_min") { return make_binary_fun_eq(RMIN, sv); }
      if (name == "float_max") { return make_binary_fun_eq(RMAX, sv); }
      if (name == "float_exp") { return make_unary_fun_eq(REXP, sv); }
      if (name == "float_ln") { return make_unary_fun_eq(RLN, sv); }
      if (name == "float_pow") { return make_binary_fun_eq(RPOW, sv); }
      if (name == "float_sqrt") { return make_unary_fun_eq(RSQRT, sv); }
      if (name == "int2float") { return make_int2float(sv); }
      if (name == "array_int_element" || name == "array_var_int_element"
        || name == "array_bool_element" || name == "array_var_bool_element"
        || name == "array_set_element" || name == "array_var_set_element"
        || name == "array_float_element" || name == "array_var_float_element")
      {
        return make_element_constraint(name, sv);
      }
      if (name == "array_int_minimum") { return make_nary_fun_eq(ZMIN, sv); }
      if (name == "array_float_minimum") { return make_nary_fun_eq(RMIN, sv); }
      if (name == "array_int_maximum") { return make_nary_fun_eq(ZMAX, sv); }
      if (name == "array_float_maximum") { return make_nary_fun_eq(RMAX, sv); }
      if (name == "int_lin_eq" || name == "bool_lin_eq" || name == "float_lin_eq" ||
              name == "int_lin_eq_reif" || name == "bool_lin_eq_reif" || name == "float_lin_eq_reif")
      {
        return make_linear_constraint(name, ZEQ, sv);
      }
      if (name == "int_lin_le" || name == "bool_lin_le" || name == "float_lin_le" ||
              name == "int_lin_le_reif" || name == "bool_lin_le_reif" || name == "float_lin_le_reif")
      {
        return make_linear_constraint(name, ZLEQ, sv);
      }
      if (name == "int_lin_ne" || name == "bool_lin_ne" || name == "float_lin_ne" ||
              name == "int_lin_ne_reif" || name == "bool_lin_ne_reif" || name == "float_lin_ne_reif")
      {
        return make_linear_constraint(name, ZNEQ, sv);
      }
      if (name == "array_bool_and") { return make_boolean_constraint(name, AND, sv); }
      if (name == "array_bool_or") { return make_boolean_constraint(name, OR, sv); }
      if (name == "array_bool_xor") { return make_boolean_constraint(name, XOR, sv); }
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

    Ref function_call(const SV &sv) {
      auto name = std::any_cast<std::string>(sv[0]);
      silent = true;
      bool err = error;
      error = false;
      Ref p = predicate_call(sv);
      silent = false;
      if(!error) {
        return p;
      }
      else {
        error = err;
        if (name == "int_abs") { return make_unary_fun(ZABS, sv); }
        if (name == "int_neg") { return make_unary_fun(ZNEG, sv); }
        if (name == "int_div") { return make_binary_fun(ZTDIV, sv); }
        if (name == "int_ediv") { return make_binary_fun(ZEDIV, sv); }
        if (name == "int_fdiv") { return make_binary_fun(ZFDIV, sv); }
        if (name == "int_cdiv") { return make_binary_fun(ZCDIV, sv); }
        if (name == "int_tdiv") { return make_binary_fun(ZTDIV, sv); }
        if (name == "int_mod") { return make_binary_fun(ZTMOD, sv); }
        if (name == "int_plus") { return make_binary_fun(ZADD, sv); }
        if (name == "int_minus") { return make_binary_fun(ZSUB, sv); }
        if (name == "int_pow") { return make_binary_fun(ZPOW, sv); }
        if (name == "int_times") { return make_binary_fun(ZMUL, sv); }
        if (name == "int_max") { return make_binary_fun(ZMAX, sv); }
        if (name == "int_min") { return make_binary_fun(ZMIN, sv); }
        if (name == "bool2int") { return make_unary_fun(BOOL2INT, sv); }
        if (name == "int2float") { return make_unary_fun(INT2REAL, sv); }
        if (name == "bool_and") { return make_binary_fun(AND, sv); }
        if (name == "bool_not") { return make_unary_fun(NOT, sv); }
        if (name == "bool_or") { return make_binary_fun(OR, sv); }
        if (name == "bool_xor") { return make_binary_fun(XOR, sv); }
        if (name == "set_card") { return make_unary_fun(CARD, sv); }
        if (name == "set_diff") { return make_binary_fun(DIFFERENCE, sv); }
        if (name == "set_intersect") { return make_binary_fun(INTERSECTION, sv); }
        if (name == "set_union") { return make_binary_fun(UNION, sv); }
        if (name == "set_symdiff") { return make_binary_fun(SYMMETRIC_DIFFERENCE, sv); }
        if (name == "float_abs") { return make_unary_fun(RABS, sv); }
        if (name == "float_neg") { return make_unary_fun(RNEG, sv); }
        if (name == "float_plus") { return make_binary_fun(RADD, sv); }
        if (name == "float_minus") { return make_binary_fun(RSUB, sv); }
        if (name == "float_times") { return make_binary_fun(RMUL, sv); }
        if (name == "float_acos") { return make_unary_fun(RACOS, sv); }
        if (name == "float_acosh") { return make_unary_fun(RACOSH, sv); }
        if (name == "float_asin") { return make_unary_fun(RASIN, sv); }
        if (name == "float_asinh") { return make_unary_fun(RASINH, sv); }
        if (name == "float_atan") { return make_unary_fun(RATAN, sv); }
        if (name == "float_atanh") { return make_unary_fun(RATANH, sv); }
        if (name == "float_cos") { return make_unary_fun(RCOS, sv); }
        if (name == "float_cosh") { return make_unary_fun(RCOSH, sv); }
        if (name == "float_sin") { return make_unary_fun(RSIN, sv); }
        if (name == "float_sinh") { return make_unary_fun(RSINH, sv); }
        if (name == "float_tan") { return make_unary_fun(RTAN, sv); }
        if (name == "float_tanh") { return make_unary_fun(RTANH, sv); }
        if (name == "float_div") { return make_binary_fun(RDIV, sv); }
        if (name == "float_log10") { return make_log(10, sv); }
        if (name == "float_log2") { return make_log(2, sv); }
        if (name == "float_min") { return make_binary_fun(RMIN, sv); }
        if (name == "float_max") { return make_binary_fun(RMAX, sv); }
        if (name == "float_exp") { return make_unary_fun(REXP, sv); }
        if (name == "float_ln") { return make_unary_fun(RLN, sv); }
        if (name == "float_pow") { return make_binary_fun(RPOW, sv); }
        if (name == "float_sqrt") { return make_unary_fun(RSQRT, sv); }
        return make_error(sv, "Unknown function or predicate symbol `" + name + "`");
      }
    }

    /** Each statement is a root of the arena, a conjunction is split into several roots. */
    void make_statements(const SV& sv) {
      for(int i = 0; i < sv.size(); ++i) {
        Ref statement = ref(sv[i]);
        if(!term(statement).is_true()) {
          arena.push_root(statement);
        }
      }
    }

    Ref make_existential(const SV& sv, const So& ty, const std::string& name, const std::any& sv_annots) {
      Ref exists = arena.make_exists(SymID(name.data()), ty);
      auto annots = std::any_cast<SV>(sv_annots);
      return update_with_annotations(sv, exists, annots);
    }

    template<class S>
    std::string make_array_access(const S& name, int i) {
      return std::string(name.data()) + "[" + std::to_string(i+1) + "]"; // FlatZinc array starts at 1.
    }

    Ref make_variable_init_decl(const SV& sv) {
      auto name = std::any_cast<std::string>(sv[1]);
      Ref var_decl = make_variable_decl(sv, name, sv[0], sv[2]);
      if(sv.size() == 4) {
        Sig eq = eq_of_decl(term(var_decl));
        Ref init = arena.make(eq, {Ref::var(SymID(name.data())), ref(sv[3])});
        return arena.make(AND, {var_decl, init});
      }
      else {
        return var_decl;
      }
    }

    Ref make_variable_decl(const SV& sv, const std::string& name, const std::any& typeVar, const std::any& annots) {
      try {
        auto ty = std::any_cast<So>(typeVar);
        return make_existential(sv, ty, name, annots);
      }
      catch(const std::bad_any_cast&) {
        Ref typeValue = ref(typeVar);
        Ref inConstraint = arena.make(IN, {Ref::var(SymID(name.data())), typeValue});
        auto sort = term(typeValue).sort();
        if(!sort.has_value() || !sort->is_set()) {
          return make_error(sv, "We only allow type-value of variables to be of type Set.");
        }
        Ref exists = make_existential(sv, *(sort->sub), name, annots);
        return arena.make(AND, {exists, inConstraint});
      }
    }

    Ref make_element_constraint(const std::string& name, const SV& sv) {
      if(sv.size() < 4) {
        return make_error(sv, "`" + name + "` expects 3 parameters, but we got `" + std::to_string(sv.size()-1) + "` parameters");
      }
      Ref index = ref(sv[1]);
      Refs array = make_refs();
      if(!resolve_array(sv, sv[2], array)) {
        return Ref::boolean(false);
      }
      Ref value = ref(sv[3]);
      Sig eq = name.find("bool") != std::string::npos ? EQUIV
        : (name.find("float") != std::string::npos ? REQ
        : (name.find("set") != std::string::npos ? EQ : ZEQ));
      Refs seq = make_refs();
      for(int i = 0; i < array.size(); ++i) {
        // index = (i+1) ==> varName = value
        Ref premise = arena.make(ZEQ, {index, arena.make_int(i+1)});
        Ref conclusion = arena.make(eq, {array[i], value});
        seq.push_back(arena.make(IMPLY, {premise, conclusion}));
      }
      return make(AND, seq);
    }

    Ref resolve_bool(const SV& sv, const std::any& any) {
      try {
        Ref boolParam = ref(any);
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

    /** Add the elements of the array to `seq`.
     * The array can either be a literal array directly, or the name of an array.
     * \return `false` if `any` is not an array (an error is reported). */
    bool resolve_array(const SV& sv, const std::any& any, Refs& seq) {
      try {
        Ref arrayVar = ref(any);
        if(arrayVar.is_var()) {
          std::string arrayName(arrayVar.var().data());
          if(arrays.contains(arrayName)) {
            int size = arrays[arrayName];
            for(int i = 0; i < size; ++i) {
              auto varName = make_array_access(arrayName, i);
              if(params.contains(varName)) {
                seq.push_back(params[varName]);
              }
              else {
                seq.push_back(Ref::var(SymID(varName.data())));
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
            seq.push_back(ref(array[i]));
          }
        }
        catch(const std::bad_any_cast&) {
          make_error(sv, "Expects an array of valid elements.");
          return false;
        }
      }
      return true;
    }

    /** `sig` is the integer comparison (`ZEQ`, `ZLEQ` or `ZNEQ`), it is mapped to the real comparison for `float_lin_*` constraints. */
    Ref make_linear_constraint(const std::string& name, Sig sig, const SV& sv) {
      if(sv.size() != 4 && sv.size() != 5) {
        return make_error(sv, "`" + name + "` expects 3 (or 4 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      Refs as = make_refs();
      if(!resolve_array(sv, sv[1], as)) { return Ref::boolean(false); }
      Refs bs = make_refs();
      if(!resolve_array(sv, sv[2], bs)) { return Ref::boolean(false); }
      Ref c = ref(sv[3]);
      if(as.size() != bs.size()) {
        return make_error(sv, "`" + name + "` expects arrays of the same size.");
      }
      bool is_float = name.starts_with("float_");
      bool is_bool = name.starts_with("bool_");
      Sig mul = is_float ? RMUL : ZMUL;
      Sig add = is_float ? RADD : ZADD;
      if(is_float) {
        sig = sig == ZEQ ? REQ : (sig == ZLEQ ? RLEQ : RNEQ);
      }
      Refs sum = make_refs();
      for(int i = 0; i < as.size(); ++i) {
        Ref b = is_bool ? arena.make(BOOL2INT, {bs[i]}) : bs[i];
        sum.push_back(arena.make(mul, {as[i], b}));
      }
      Ref linearCons =
          sum.size() == 1
        ? arena.make(sig, {sum[0], c})
        : arena.make(sig, {make(add, sum), c});
      if(sv.size() == 5) { // reified version.
        return arena.make(EQUIV, {ref(sv[4]), linearCons});
      }
      else {
        return linearCons;
      }
    }

    Ref make_boolean_constraint(const std::string& name, Sig sig, const SV& sv) {
      if(sv.size() != 2 && sv.size() != 3) {
        return make_error(sv, "`" + name + "` expects 1 (or 2 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      Refs array = make_refs();
      if(!resolve_array(sv, sv[1], array)) { return Ref::boolean(false); }
      if(sv.size() == 3) { // reified
        Ref b = ref(sv[2]);
        return arena.make(EQUIV, {b, make(sig, array)});
      }
      else {
        return make(sig, array);
      }
    }

    Ref make_boolean_clause(const std::string& name, const SV& sv) {
      if(sv.size() != 3 && sv.size() != 4) {
        return make_error(sv, "`" + name + "` expects 2 (or 3 if reified) parameters, but we got `" + std::to_string(sv.size() - 1) + "` parameters");
      }
      Refs as = make_refs();
      if(!resolve_array(sv, sv[1], as)) { return Ref::boolean(false); }
      Refs bs = make_refs();
      if(!resolve_array(sv, sv[2], bs)) { return Ref::boolean(false); }
      Refs negs = make_refs();
      for(int i = 0; i < bs.size(); ++i) {
        negs.push_back(arena.make(NOT, {bs[i]}));
      }
      Ref pos_clause = make(OR, as);
      Ref neg_clause = make(OR, negs);
      Ref clause = arena.make(OR, {pos_clause, neg_clause});
      if(sv.size() == 4) {
        return arena.make(EQUIV, {ref(sv[3]), clause});
      }
      else {
        return clause;
      }
    }

    /** Given a cell `f` in the context of a table constraint, and `sort` the type of the variable.
     * If `f` represents the values taken by an integer variable, then 2147483647 and {} are the wildcards.
     * If `f` represents the values taken by a set of integer variable, then {2147483647} is the wildcard.
     */
    bool is_wildcard(Ref r, const So& sort) {
      T f = term(r);
      if(sort.is_int()) {
        return (f.is(T::Z) && f.z() == 2147483647)
            || (f.is(T::S) && f.s().size() == 0);
      }
      else if(sort.is_set() && f.is(T::S) && f.s().size() == 1) {
        auto range = f.s()[0];
        const T& l = battery::get<0>(range);
        const T& u = battery::get<1>(range);
        return l.is(T::Z) && u.is(T::Z) && l.z() == 2147483647 && u.z() == 2147483647;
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

    /** As in `FlatZincParser`, except that the number of rows of a basic table is the number of cells divided by the number of columns of the table (twice the number of variables).
     * `FlatZincParser` divides by the number of variables, and thus reads past the end of the table. */
    Ref make_table_constraint(const std::string& name, const SV& sv, TableKind kind) {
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
        Ref boolParam = resolve_bool(sv, sv[1]);
        if(!boolParam.is_bool()) { return boolParam; }
        positive = boolParam.boolean();
        ++header_idx;
        ++table_idx;
      }
      Refs header = make_refs();
      if(!resolve_array(sv, sv[header_idx], header)) { return Ref::boolean(false); }
      Refs table = make_refs();
      if(!resolve_array(sv, sv[table_idx], table)) { return Ref::boolean(false); }
      size_t num_t_cols = (kind == TableKind::BASIC) ? header.size() * 2 : header.size();
      if(table.size() % num_t_cols != 0) {
        return make_error(sv, "`" + name + "` expects the number of variables is equal to the number of columns of the table (or twice for basic tables).");
      }
      size_t num_cols = header.size();
      size_t num_rows = table.size() / num_t_cols;
      So sort = sort_of_table_constraint(name);
      Refs disjuncts = make_refs();
      for(int i = 0; i < num_rows; ++i) {
        Refs conjuncts = make_refs();
        for(int z = 0; z < num_cols; ++z) {
          int j = z * (kind == TableKind::BASIC ? 2 : 1);
          Ref cell = table[i*num_t_cols + j];
          Ref var = header[z];
          switch(kind) {
            case TableKind::SHORT: {
              if(is_wildcard(cell, sort)) { continue; }
              [[fallthrough]];
            }
            case TableKind::PLAIN: { // x[j] == t[i][j]
              if(!arena.is_set(cell) && !arena.is_int(cell) && !cell.is_bool()) {
                return make_error(sv, "`" + name + "` expects each cell to be an integer, a set or a Boolean.");
              }
              conjuncts.push_back(arena.make(eq_of_value(term(cell)), {var, cell}));
              break;
            }
            case TableKind::COMPRESSED: {
              if(!arena.is_set(cell)) {
                return make_error(sv, "`" + name + "` expects each cell to be a set.");
              }
              if(is_wildcard(cell, sort)) { continue; }
              conjuncts.push_back(arena.make(IN, {var, cell}));
              break;
            }
            case TableKind::BASIC: {
              Ref l = cell;
              Ref u = table[i*num_t_cols + j + 1];
              if(!arena.is_set(l) && !arena.is_int(l) && !arena.is_set(u) && !arena.is_int(u)) {
                return make_error(sv, "`" + name + "` expects each cell to be an integer or a set.");
              }
              if(!is_wildcard(l, sort)) {
                if(arena.is_int(l)) {
                  conjuncts.push_back(arena.make(ZGEQ, {var, l}));
                }
                else {
                  conjuncts.push_back(arena.make(SUPSETEQ, {var, l}));
                }
              }
              if(!is_wildcard(u, sort)) {
                if(arena.is_int(u)) {
                  conjuncts.push_back(arena.make(ZLEQ, {var, u}));
                }
                else {
                  conjuncts.push_back(arena.make(SUBSETEQ, {var, u}));
                }
              }
              break;
            }
          }
        }
        if(conjuncts.size() == 0) {
          return Ref::boolean(true);
        }
        else if(conjuncts.size() == 1) {
          disjuncts.push_back(conjuncts[0]);
        }
        else {
          disjuncts.push_back(make(AND, conjuncts));
        }
      }
      if(disjuncts.size() == 0) {
        return Ref::boolean(false);
      }
      else if(disjuncts.size() == 1) {
        return disjuncts[0];
      }
      else {
        return make(OR, disjuncts);
      }
    }

    Ref make_solve_item(const SV& sv) {
      if(sv.size() == 1) {
        return ref(sv[0]);
      }
      else {
        if(term(ref(sv[1])).is_true()) {
          return ref(sv[0]);
        }
        else {
          return arena.make(AND, {ref(sv[0]), ref(sv[1])});
        }
      }
    }

    void make_seq_search(const SV& sv, Refs& seq) {
      for(int i = 0; i < sv.size(); ++i) {
        Ref sub_search = ref(sv[i]);
        if(arena.is_app_of(sub_search, AND)) {
          for(int j = 0; j < arena.arity(sub_search); ++j) {
            seq.push_back(arena.child(sub_search, j));
          }
        }
        else {
          seq.push_back(sub_search);
        }
      }
    }

    Ref make_seq_search(const SV& sv) {
      Refs seq = make_refs();
      make_seq_search(sv, seq);
      return make(AND, seq);
    }

    /** `FlatZincParser` reads the elements of the array even if it is not an array (undefined behavior), here they are ignored (the error is reported). */
    Ref make_base_search(const SV& sv) {
      Refs seq = make_refs();
      seq.push_back(make(std::any_cast<std::string>(sv[1]), make_refs()));
      seq.push_back(make(std::any_cast<std::string>(sv[2]), make_refs()));
      Refs array = make_refs();
      resolve_array(sv, sv[0], array);
      for(int i = 0; i < array.size(); ++i) {
        if(array[i].is_var()) {
          seq.push_back(array[i]);
        }
      }
      return make("search", seq);
    }

    Ref make_search_annotations(const SV& sv) {
      if(sv.size() == 1) {
        return ref(sv[0]);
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
  /** The abstract types given by the annotations `abstract(n)` are added to `abstract_types`. */
  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_flatzinc_str(const std::string& input, SolverOutput<Allocator>& output, AbstractTypes& abstract_types) {
    impl::FlatZincParser<Allocator> parser(output, abstract_types);
    return parser.parse(input);
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_flatzinc_str(const std::string& input, SolverOutput<Allocator>& output) {
    AbstractTypes abstract_types;
    return parse_flatzinc_str(input, output, abstract_types);
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_flatzinc(const std::string& filename, SolverOutput<Allocator>& output, AbstractTypes& abstract_types) {
    std::ifstream t(filename);
    if(t.is_open()) {
      std::string input((std::istreambuf_iterator<char>(t)), std::istreambuf_iterator<char>());
      return parse_flatzinc_str<Allocator>(input, output, abstract_types);
    }
    else {
      std::cerr << "File `" << filename << "` does not exists:." << std::endl;
    }
    return nullptr;
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_flatzinc(const std::string& filename, SolverOutput<Allocator>& output) {
    AbstractTypes abstract_types;
    return parse_flatzinc(filename, output, abstract_types);
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_flatzinc_str(const std::string& input, AbstractTypes& abstract_types, const Allocator& allocator = Allocator()) {
    SolverOutput<Allocator> output(allocator);
    return parse_flatzinc_str(input, output, abstract_types);
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_flatzinc_str(const std::string& input, const Allocator& allocator = Allocator()) {
    SolverOutput<Allocator> output(allocator);
    return parse_flatzinc_str(input, output);
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_flatzinc(const std::string& filename, const Allocator& allocator = Allocator()) {
    SolverOutput<Allocator> output(allocator);
    return parse_flatzinc(filename, output);
  }

  /** Parse the FlatZinc model `input` (see `parse_flatzinc_str` above) directly in `arena`: its statements are added to the roots of `arena`.
   * The formula is the same as the one given by `parse_flatzinc_str` (without the statements `true`), but a parameter is shared by all the constraints using it.
   * The abstract types given by the annotations `abstract(n)` are added to `abstract_types`.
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
