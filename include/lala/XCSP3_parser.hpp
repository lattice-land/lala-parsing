// Copyright 2022 Pierre Talbot

#ifndef LALA_PARSING_XCSP3_PARSER_HPP
#define LALA_PARSING_XCSP3_PARSER_HPP

#include <climits>
#include <iostream>
#include <optional>
#include <sstream>
#include <vector>

#include "XCSP3Tree.h"
#include "XCSP3CoreCallbacks.h"
#include "XCSP3Variable.h"
#include "XCSP3CoreParser.h"

#include "lala/logic/ast.hpp"
#include "lala/logic/formula_arena.hpp"

#include "solver_output.hpp"

namespace lala {

enum class TableDecomposition {
  DISJUNCTIVE,
  TABLE_PREDICATE,
  ELEMENTS
};

namespace impl {

/** Print the elements of `list` (the first and the last ones if it is long), for debugging. */
template<class T>
void displayList(const std::vector<T>& list, const std::string& separator = " ") {
  if(list.size() > 8) {
    for(int i = 0; i < 3; i++) {
      std::cout << list[i] << separator;
    }
    std::cout << " ... ";
    for(size_t i = list.size() - 4; i < list.size(); i++) {
      std::cout << list[i] << separator;
    }
    std::cout << std::endl;
    return;
  }
  for(size_t i = 0; i < list.size(); i++) {
    std::cout << list[i] << separator;
  }
  std::cout << std::endl;
}

inline void displayList(const std::vector<XCSP3Core::XVariable*>& list, const std::string& separator = " ") {
  if(list.size() > 8) {
    for(int i = 0; i < 3; i++) {
      std::cout << list[i]->id << separator;
    }
    std::cout << " ... ";
    for(size_t i = list.size() - 4; i < list.size(); i++) {
      std::cout << list[i]->id << separator;
    }
    std::cout << std::endl;
    return;
  }
  for(size_t i = 0; i < list.size(); i++) {
    std::cout << list[i]->id << separator;
  }
  std::cout << std::endl;
}

/** The callbacks of the XCSP3 parser building the formula in a `FormulaArena`:
 * the existential quantifiers of the variables (in their order of declaration, the auxiliary variables included), followed by the constraints.
 * `build_formula` adds them to the roots of the arena.
 * The unsupported constraints throw a `std::runtime_error`.
 * The XCSP3 names that clash with the symbols of `lala` (e.g., the `OrderType` `sig::LT` and the `SymID` `sig::LT`) are qualified. */
template <class Allocator>
class XCSP3ArenaCallbacks : public XCSP3Core::XCSP3CoreCallbacks {
public:
  using allocator_type = Allocator;
  using arena_type = FormulaArena<Allocator>;
  using sort_type = Sort<Allocator>;

  using InstanceType = XCSP3Core::InstanceType;
  using XVariable = XCSP3Core::XVariable;
  using XTransition = XCSP3Core::XTransition;
  using XInterval = XCSP3Core::XInterval;
  using XCondition = XCSP3Core::XCondition;
  using Tree = XCSP3Core::Tree;
  using Node = XCSP3Core::Node;
  using OrderType = XCSP3Core::OrderType;
  using RankType = XCSP3Core::RankType;
  using ExpressionObjective = XCSP3Core::ExpressionObjective;

  using XCSP3CoreCallbacks::buildConstraintMinimum;
  using XCSP3CoreCallbacks::buildConstraintMaximum;
  using XCSP3CoreCallbacks::buildConstraintElement;
  using XCSP3CoreCallbacks::buildObjectiveMinimize;
  using XCSP3CoreCallbacks::buildObjectiveMaximize;

  bool canonize;
  bool debug = false;
  SolverOutput<Allocator>& output;
  arena_type& arena;

private:
  /** The existential quantifiers, and the constraints, added to the roots of `arena` by `build_formula`. */
  std::vector<Term> variables;
  std::vector<Term> constraints;
  // The tuples of the last extension constraint (unary or n-ary), reused by `buildConstraintExtensionAs`.
  std::vector<int> lastUnaryTuples;
  std::vector<std::vector<int>> lastTuples;
  unsigned int auxiliaryVariables = 0;
  TableDecomposition table_decomposition;

public:
  XCSP3ArenaCallbacks(arena_type& arena, SolverOutput<Allocator>& output, TableDecomposition d = TableDecomposition::ELEMENTS):
    XCSP3CoreCallbacks(), canonize(true), output(output), arena(arena), table_decomposition(d) {}

  size_t num_variables() const {
    return variables.size();
  }

  size_t num_constraints() const {
    return constraints.size();
  }

  /** Add the formula to the roots of `arena`: the existential quantifiers, then the constraints.
   * A conjunction is split into its conjuncts. */
  void build_formula() {
    for(size_t i = 0; i < variables.size(); ++i) {
      arena.push_root(variables[i]);
    }
    for(size_t i = 0; i < constraints.size(); ++i) {
      arena.push_root(constraints[i]);
    }
  }

private:
  /* The constructors of the formulas (`make_nary` flattens the associative symbols). */

  Term make_z(logic_int v) {
    return arena.make_int(v);
  }

  Term make_lvar(const std::string& name) {
    return Term::var(SymID(name.c_str()));
  }

  Term make_unary(SymID sig, Term child) {
    return arena.make(sig, {child});
  }

  Term make_binary(Term lhs, SymID sig, Term rhs) {
    return arena.make(sig, {lhs, rhs});
  }

  Term make_nary(SymID sig, const std::vector<Term>& children) {
    return arena.make(sig, battery::span<const Term>(children.data(), children.size()));
  }

  /** An application of the extended symbol `name` (never flattened). */
  Term make_nary(const char* name, const std::vector<Term>& children) {
    return arena.make(SymID(name), battery::span<const Term>(children.data(), children.size()), false);
  }

  Term to_lala_logical_variable(XVariable* variable) {
    return make_lvar(variable->id);
  }

  Term to_lala_logical_variable(const std::string& variable) {
    return make_lvar(variable);
  }

  bool is_bool(Term g) const {
    auto sort = arena.sort(g);
    return sort.has_value() && sort->is_bool();
  }

  static SymID convert(OrderType op) {
    switch(op) {
      case XCSP3Core::LT: return sig::ZLT;
      case XCSP3Core::LE: return sig::ZLEQ;
      case XCSP3Core::GT: return sig::ZGT;
      case XCSP3Core::GE: return sig::ZGEQ;
      case XCSP3Core::EQ: return sig::ZEQ;
      case XCSP3Core::NE: return sig::ZNEQ;
      case XCSP3Core::IN: return sig::IN;
      default:
        throw std::runtime_error("convert: unsupported operator");
    }
  }

  static SymID to_lala_operator(OrderType op) {
    switch(op) {
      case XCSP3Core::LE: return sig::ZLEQ;
      case XCSP3Core::LT: return sig::ZLT;
      case XCSP3Core::GE: return sig::ZGEQ;
      case XCSP3Core::GT: return sig::ZGT;
      case XCSP3Core::IN: return sig::IN;
      case XCSP3Core::NE: return sig::ZNEQ;
      case XCSP3Core::EQ: return sig::ZEQ;
      default:
        throw std::runtime_error("the operator " + std::to_string(static_cast<int>(op)) + " is not supported.");
    }
  }

  Term to_lala_formula(const XCondition& cond) {
    switch(cond.operandType) {
      case XCSP3Core::INTEGER: return make_z(cond.val);
      case XCSP3Core::VARIABLE: return to_lala_logical_variable(cond.var);
      default:
        throw std::runtime_error("the operand type " + std::to_string(static_cast<int>(cond.operandType)) + " is not supported.");
    }
  }

  /** An auxiliary integer variable in `[0..maxValue]`. */
  SymID buildAuxVariableInteger(size_t maxValue) {
    SymID auxVar("aux_" + std::to_string(auxiliaryVariables));
    auxiliaryVariables++;
    variables.push_back(arena.make_exists(auxVar, sort_type(sort_type::Int)));
    constraints.push_back(make_binary(Term::var(auxVar), sig::ZLEQ, make_z(maxValue)));
    constraints.push_back(make_binary(Term::var(auxVar), sig::ZGEQ, make_z(0)));
    return auxVar;
  }

  SymID buildAuxVariableInteger() {
    SymID auxVar("aux_" + std::to_string(auxiliaryVariables));
    auxiliaryVariables++;
    variables.push_back(arena.make_exists(auxVar, sort_type(sort_type::Int)));
    return auxVar;
  }

  SymID buildAuxVariableBoolean() {
    SymID auxVar("aux_" + std::to_string(auxiliaryVariables));
    auxiliaryVariables++;
    variables.push_back(arena.make_exists(auxVar, sort_type(sort_type::Bool)));
    return auxVar;
  }

  Term make_formula(Node* node) {
    SymID sig;
    switch(node->type) {
      case XCSP3Core::OUNDEF:
        throw std::runtime_error("found an undefined symbol (`OUNDEF`) which seems to indicate a bug in the XCSP3 model.");
      case XCSP3Core::ONEG: sig = sig::ZNEG; break;
      case XCSP3Core::OABS: sig = sig::ZABS; break;
      case XCSP3Core::OSQR: sig = sig::ZPOW; break;
      case XCSP3Core::OADD: sig = sig::ZADD; break;
      case XCSP3Core::OSUB: sig = sig::ZSUB; break;
      case XCSP3Core::OMUL: sig = sig::ZMUL; break;
      // XCSP3 follows the semantics of C++ (`/` and `%`), i.e., truncated division.
      case XCSP3Core::ODIV: sig = sig::ZTDIV; break;
      case XCSP3Core::OMOD: sig = sig::ZTMOD; break;
      case XCSP3Core::OPOW: sig = sig::ZPOW; break;
      case XCSP3Core::ODIST: throw std::runtime_error("unsupported DIST");
      case XCSP3Core::OMIN: sig = sig::ZMIN; break;
      case XCSP3Core::OMAX: sig = sig::ZMAX; break;
      case XCSP3Core::OLT: sig = sig::ZLT; break;
      case XCSP3Core::OLE: sig = sig::ZLEQ; break;
      case XCSP3Core::OGE: sig = sig::ZGEQ; break;
      case XCSP3Core::OGT: sig = sig::ZGT; break;
      case XCSP3Core::ONE: sig = sig::ZNEQ; break;
      case XCSP3Core::OEQ: sig = sig::ZEQ; break;
      case XCSP3Core::OSET: throw std::runtime_error("unsupported set");
      case XCSP3Core::OIN: sig = sig::IN; break;
      case XCSP3Core::ONOTIN: throw std::runtime_error("unsupported notin");
      case XCSP3Core::ONOT: sig = sig::NOT; break;
      case XCSP3Core::OAND: sig = sig::AND; break;
      case XCSP3Core::OOR: sig = sig::OR; break;
      case XCSP3Core::OXOR: sig = sig::XOR; break;
      case XCSP3Core::OIFF: sig = sig::EQUIV; break;
      case XCSP3Core::OIMP: sig = sig::IMPLY; break;
      case XCSP3Core::OIF: sig = sig::ITE; break;
      case XCSP3Core::OCARD: sig = sig::CARD; break;
      case XCSP3Core::OUNION: sig = sig::UNION; break;
      case XCSP3Core::OINTER: sig = sig::INTERSECTION; break;
      case XCSP3Core::ODIFF:
      case XCSP3Core::OSDIFF:
      case XCSP3Core::OHULL:
      case XCSP3Core::ODJOINT:
        throw std::runtime_error("unsupported set operation");
      case XCSP3Core::OSUBSET: sig = sig::SUBSET; break;
      case XCSP3Core::OSUBSEQ: sig = sig::SUBSETEQ; break;
      case XCSP3Core::OSUPSEQ: sig = sig::SUPSETEQ; break;
      case XCSP3Core::OSUPSET: sig = sig::SUPSET; break;
      case XCSP3Core::OCONVEX:
      case XCSP3Core::OFDIV:
      case XCSP3Core::OFMOD:
      case XCSP3Core::OSQRT:
      case XCSP3Core::ONROOT:
      case XCSP3Core::OEXP:
      case XCSP3Core::OLN:
      case XCSP3Core::OLOG:
      case XCSP3Core::OSIN:
      case XCSP3Core::OCOS:
      case XCSP3Core::OTAN:
      case XCSP3Core::OASIN:
      case XCSP3Core::OACOS:
      case XCSP3Core::OATAN:
      case XCSP3Core::OSINH:
      case XCSP3Core::OCOSH:
      case XCSP3Core::OTANH: throw std::runtime_error("unsupported arithmetic operation");
      case XCSP3Core::OVAR: return make_lvar(static_cast<XCSP3Core::NodeVariable*>(node)->var);
      case XCSP3Core::OPAR:
      case XCSP3Core::OLONG:
      case XCSP3Core::ORATIONAL: throw std::runtime_error("unsupported constant");
      case XCSP3Core::ODECIMAL: return make_z(static_cast<XCSP3Core::NodeConstant*>(node)->val);
      case XCSP3Core::OSYMBOL: throw std::runtime_error("OSYMBOL should not occur in intension constraint");
      default: break; // `OFAKEOP` is only used by the library to match primitive constraints.
    }
    std::vector<Term> children;
    children.reserve(node->parameters.size());
    for(size_t i = 0; i < node->parameters.size(); ++i) {
      children.push_back(make_formula(node->parameters[i]));
    }
    if(node->type == XCSP3Core::OSQR) {
      children.push_back(make_z(2)); // we represent `x SQR` by `x POW 2`.
    }
    /** XCSP3 freely mixes Booleans and integers (variables are integers); we insert the conversions `sig::BOOL2INT` and `sig::INT2BOOL` where needed. */
    auto to_int = [&](Term& g) { if(is_bool(g)) { g = make_unary(sig::BOOL2INT, g); } };
    auto to_bool = [&](Term& g) { if(!is_bool(g)) { g = make_unary(sig::INT2BOOL, g); } };
    if(is_z_arith(sig) || is_z_comparison(sig)) {
      for(size_t i = 0; i < children.size(); ++i) { to_int(children[i]); }
    }
    else if(sig == sig::IN) {
      to_int(children[0]);
    }
    else if(is_logical(sig)) {
      for(size_t i = 0; i < children.size(); ++i) { to_bool(children[i]); }
    }
    else if(sig == sig::ITE && children.size() == 3) {
      to_bool(children[0]);
      if(is_bool(children[1]) != is_bool(children[2])) {
        to_int(children[1]);
        to_int(children[2]);
      }
    }
    return make_nary(sig, children);
  }

  /** Decomposition of `element` with an index, where `matches[k]` is the property of the list at position `startIndex + k` (e.g., `list[k] = value`).
   * - `index` is a position of the list: `startIndex <= index <= startIndex + n - 1`, with `n` the size of the list.
   * - The property holds at this position: `index = startIndex + k ==> matches[k]`.
   * - With the rank `first` (resp. `last`), `index` is the smallest (resp. largest) such position: `matches[k] ==> index <= startIndex + k` (resp. `>=`).
   * The term `matches[k]` is shared by the two implications. */
  void buildElementWithIndex(XVariable *index, int startIndex, RankType rank, const std::vector<Term>& matches) {
    Term idx = to_lala_logical_variable(index);
    int n = static_cast<int>(matches.size());
    constraints.push_back(make_binary(idx, sig::ZGEQ, make_z(startIndex)));
    constraints.push_back(make_binary(idx, sig::ZLEQ, make_z(startIndex + n - 1)));
    for(int k = 0; k < n; ++k) {
      constraints.push_back(make_binary(make_binary(idx, sig::ZEQ, make_z(startIndex + k)), sig::IMPLY, matches[k]));
      if(rank == XCSP3Core::FIRST || rank == XCSP3Core::LAST) {
        constraints.push_back(make_binary(matches[k], sig::IMPLY,
          make_binary(idx, rank == XCSP3Core::FIRST ? sig::ZLEQ : sig::ZGEQ, make_z(startIndex + k))));
      }
    }
  }

  void buildObjective(SymID optimization_kind, ExpressionObjective, std::vector<XVariable *> &list, std::vector<int> &coefs) {
    std::vector<Term> sequences;
    Term optVariable = Term::var(buildAuxVariableInteger());
    for(size_t i = 0; i < list.size(); i++) {
      sequences.push_back(make_binary(make_lvar(list[i]->id), sig::ZMUL, make_z(coefs[i])));
    }
    constraints.push_back(make_binary(optVariable, sig::ZEQ, make_nary(sig::ZADD, sequences)));
    constraints.push_back(make_unary(optimization_kind, optVariable));
  }

  void buildObjective(SymID optimization_kind, ExpressionObjective, std::vector<XVariable *> &list) {
    std::vector<Term> sequences;
    Term optVariable = Term::var(buildAuxVariableInteger());
    for(size_t i = 0; i < list.size(); i++) {
      sequences.push_back(make_lvar(list[i]->id));
    }
    constraints.push_back(make_binary(optVariable, sig::ZEQ, make_nary(sig::ZADD, sequences)));
    constraints.push_back(make_unary(optimization_kind, optVariable));
  }

  static const char* order_separator(OrderType order) {
    switch(order) {
      case XCSP3Core::LT: return " < ";
      case XCSP3Core::LE: return " <= ";
      case XCSP3Core::GT: return " > ";
      case XCSP3Core::GE: return " >= ";
      default: return "";
    }
  }

public:
  void beginInstance(InstanceType type) override {
    if(debug) {
      std::cout << "Start Instance - type=" << type << std::endl;
    }
  }

  void endInstance() override {
    if(debug) {
      std::cout << "End SAX parsing " << std::endl;
    }
  }

  void beginVariables() override {
    if(debug) {
      std::cout << " start variables declaration" << std::endl;
    }
  }

  void endVariables() override {
    if(debug) {
      std::cout << " end variables declaration" << std::endl << std::endl;
    }
  }

  void beginVariableArray(std::string id) override {
    if(debug) {
      std::cout << "    array: " << id << std::endl;
    }
  }

  void endVariableArray() override {}

  void beginConstraints() override {
    if(debug) {
      std::cout << " start constraints declaration" << std::endl;
    }
  }

  void endConstraints() override {
    if(debug) {
      std::cout << "\n end constraints declaration" << std::endl << std::endl;
    }
  }

  void beginGroup(std::string id) override {
    if(debug) {
      std::cout << "   start group of constraint " << id << std::endl;
    }
  }

  void endGroup() override {
    if(debug) {
      std::cout << "   end group of constraint" << std::endl;
    }
  }

  void beginBlock(std::string classes) override {
    if(debug) {
      std::cout << "   start block of constraint classes = " << classes << std::endl;
    }
  }

  void endBlock() override {
    if(debug) {
      std::cout << "   end block of constraint" << std::endl;
    }
  }

  void beginSlide(std::string id, bool) override {
    if(debug) {
      std::cout << "   start slide " << id << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void endSlide() override {
    if(debug) {
      std::cout << "   end slide" << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void beginObjectives() override {
    if(debug) {
      std::cout << "   start Objective " << std::endl;
    }
  }

  void endObjectives() override {
    if(debug) {
      std::cout << "   end Objective " << std::endl;
    }
  }

  void beginAnnotations() override {
    if(debug) {
      std::cout << "   begin Annotations " << std::endl;
    }
    throw std::runtime_error("annotations unsupported");
  }

  void endAnnotations() override {
    if(debug) {
      std::cout << "   end Annotations " << std::endl;
    }
  }

  void buildVariableInteger(std::string id, int minValue, int maxValue) override {
    if(debug) {
      std::cout << "    var " << id << " : " << minValue << "..." << maxValue << std::endl;
    }
    SymID lvar(id.c_str());
    output.add_var(id.c_str());
    variables.push_back(arena.make_exists(lvar, sort_type(sort_type::Int)));
    constraints.push_back(make_binary(Term::var(lvar), sig::ZLEQ, make_z(maxValue)));
    constraints.push_back(make_binary(Term::var(lvar), sig::ZGEQ, make_z(minValue)));
  }

  void buildVariableInteger(std::string id, std::vector<int> &values) override {
    if(debug) {
      std::cout << "    var " << id << " : ";
      std::cout << "        ";
      displayList(values);
    }
    SymID lvar(id.c_str());
    output.add_var(id.c_str());
    variables.push_back(arena.make_exists(lvar, sort_type(sort_type::Int)));
    // The bounds of the intervals of the domain: l1, u1, l2, u2, ...
    std::vector<Term> bounds;
    int start = values[0];
    int end = values[0];
    for(size_t i = 1; i < values.size(); ++i) {
      if(values[i] == end + 1) {
        end = values[i];
      }
      else {
        bounds.push_back(make_z(start));
        bounds.push_back(make_z(end));
        start = values[i];
        end = values[i];
      }
    }
    bounds.push_back(make_z(start));
    bounds.push_back(make_z(end));
    Term set = arena.make_set(battery::span<const Term>(bounds.data(), bounds.size()));
    constraints.push_back(make_binary(Term::var(lvar), sig::IN, set));
  }

  void buildConstraintExtension(std::string id, XVariable *variable, std::vector<int> &tuples, bool support, bool hasStar) override {
    if(debug) {
      std::cout << "\n    extension constraint with one variable: " << id << std::endl;
      std::cout << "        " <<(*variable) << " "<< (support ? "support" : "conflict") << " nb tuples: " << tuples.size() << " star: " << hasStar << std::endl;
      std::cout << std::endl;
    }
    lastUnaryTuples = tuples;
    std::vector<Term> children;
    // Supports: `x` is equal to one of the values. Conflicts: `x` is different from all of them.
    SymID sig = support ? sig::ZEQ : sig::ZNEQ;
    SymID connective = support ? sig::OR : sig::AND;
    for(size_t i = 0; i < tuples.size(); ++i) {
      if(tuples[i] == INT_MAX && hasStar) {
        // A star matches every value: a table of supports is always satisfied, and a table of conflicts never is.
        if(!support) {
          constraints.push_back(Term::boolean(false));
        }
        return;
      }
      children.push_back(make_binary(make_lvar(variable->id), sig, make_z(tuples[i])));
    }
    if(children.size() == 0) {
      // No support: the constraint is unsatisfiable. No conflict: it is always satisfied.
      if(support) {
        constraints.push_back(Term::boolean(false));
      }
    }
    else if(children.size() == 1) {
      constraints.push_back(children[0]);
    }
    else {
      constraints.push_back(make_nary(connective, children));
    }
  }

  void buildConstraintExtension(std::string id, std::vector<XVariable *> list, std::vector<std::vector<int>> &tuples, bool support, bool hasStar) override {
    if(debug) {
      std::cout << "\n    extension constraint : " << id << std::endl;
      std::cout << "        " << (support ? "support" : "conflict") << " arity: " << list.size() << " nb tuples: " << tuples.size() << " star: " << hasStar << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    lastTuples = tuples;
    if(tuples.size() == 0) {
      // No support: the constraint is unsatisfiable. No conflict: it is always satisfied.
      if(support) {
        constraints.push_back(Term::boolean(false));
      }
      return;
    }
    SymID sig = support ? sig::ZEQ : sig::ZNEQ;
    if(table_decomposition == TableDecomposition::ELEMENTS && support) {
      size_t numVars = tuples[0].size();
      Term auxVar = Term::var(buildAuxVariableInteger(tuples.size() - 1));
      for(size_t i = 0; i < numVars; ++i) {
        for(size_t j = 0; j < tuples.size(); ++j) {
          // index = j ==> varName = value
          if(!hasStar || tuples[j][i] != INT_MAX) {
            constraints.push_back(make_binary(
              make_binary(auxVar, sig::ZEQ, make_z(j)),
              sig::IMPLY,
              make_binary(to_lala_logical_variable(list[i]), sig::ZEQ, make_z(tuples[j][i]))));
          }
        }
      }
    }
    else if(table_decomposition == TableDecomposition::TABLE_PREDICATE) {
      std::vector<Term> t_seq;
      t_seq.push_back(make_z(tuples.size()));
      t_seq.push_back(make_z(list.size()));
      for(size_t i = 0; i < tuples.size(); ++i) {
        for(size_t j = 0; j < tuples[i].size(); ++j) {
          if(hasStar && tuples[i][j] == INT_MAX) {
            t_seq.push_back(Term::var(SymID("*")));
          }
          else {
            t_seq.push_back(make_z(tuples[i][j]));
          }
        }
      }
      for(size_t i = 0; i < list.size(); ++i) {
        t_seq.push_back(make_lvar(list[i]->id));
      }
      constraints.push_back(make_nary("tables", t_seq));
    }
    else {
      // Disjunctive decomposition.
      SymID internal_sig = support ? sig::AND : sig::OR;
      SymID external_sig = support ? sig::OR : sig::AND;
      std::vector<Term> external_seq;
      for(size_t i = 0; i < tuples.size(); ++i) {
        std::vector<Term> internal_seq;
        for(size_t j = 0; j < tuples[i].size(); ++j) {
          // Stars are not added in the conjunction.
          if(!hasStar || tuples[i][j] != INT_MAX) {
            internal_seq.push_back(make_binary(make_lvar(list[j]->id), sig, make_z(tuples[i][j])));
          }
        }
        if(internal_seq.size() == 1) {
          external_seq.push_back(internal_seq[0]);
        }
        else if(internal_seq.size() > 1) {
          external_seq.push_back(make_nary(internal_sig, internal_seq));
        }
      }
      if(external_seq.size() == 1) {
        constraints.push_back(external_seq[0]);
      }
      else if(external_seq.size() > 1) {
        constraints.push_back(make_nary(external_sig, external_seq));
      }
    }
  }

  // The tuples are those of the previous extension constraint (inside a group), which has the same arity.
  // The library sends a unary scope here too, although the first constraint of the group went to the unary callback.
  void buildConstraintExtensionAs(std::string id, std::vector<XVariable *> list, bool support, bool hasStar) override {
    if(debug) {
      std::cout << "\n    extension constraint similar as previous one: " << id << std::endl;
    }
    if(list.size() == 1) {
      buildConstraintExtension(id, list[0], lastUnaryTuples, support, hasStar);
    }
    else {
      buildConstraintExtension(id, list, lastTuples, support, hasStar);
    }
  }

  void buildConstraintIntension(std::string id, std::string expr) override {
    if(debug) {
      std::cout << "\n    intension constraint (using string) : " << id << " : " << expr << std::endl;
    }
    throw std::runtime_error("constraint unsupported (intensions as string)");
  }

  void buildConstraintIntension(std::string id, Tree *tree) override {
    if(debug) {
      std::cout << "\n    intension constraint using canonized tree: " << id << " : ";
      tree->prefixe();
      std::cout << "\n";
    }
    constraints.push_back(make_formula(tree->root));
  }

  void buildConstraintPrimitive(std::string id, OrderType op, XVariable *x, int k, XVariable *y) override {
    if(debug) {
      std::cout << "\n   intension constraint " << id << ": " << x->id << (k >= 0 ? "+" : "") << k << " op " << y->id << std::endl;
    }
    // x - y <op> -k
    constraints.push_back(
      make_binary(
        make_binary(make_lvar(x->id), sig::ZSUB, make_lvar(y->id)),
        convert(op),
        make_z(-k)));
  }

  void buildConstraintPrimitive(std::string id, OrderType op, XVariable *x, int k) override {
    if(debug) {
      std::cout << "\n   constraint  " << id << ":" << x->id << " op " << k << "\n";
    }
    constraints.push_back(make_binary(make_lvar(x->id), convert(op), make_z(k)));
  }

  void buildConstraintPrimitive(std::string id, XVariable *x, bool in, int min, int max) override {
    if(debug) {
      std::cout << "\n   constraint  " << id << ":"<< x->id << (in ? " in " : " not in ") << min << ".." << max <<"\n";
    }
    throw std::runtime_error("constraint unsupported (IN set primitive)");
  }

  void buildConstraintRegular(std::string, std::vector<XVariable *> &list, std::string start, std::vector<std::string> &final, std::vector<XTransition> &transitions) override {
    if(debug) {
      std::cout << "\n    regular constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        start: " << start << std::endl;
      std::cout << "        final: ";
      displayList(final, ",");
      std::cout << std::endl;
      std::cout << "        transitions: ";
      for(unsigned int i = 0; i < (transitions.size() > 4 ? 4 : transitions.size()); i++) {
        std::cout << "(" << transitions[i].from << "," << transitions[i].val << "," << transitions[i].to << ") ";
      }
      if(transitions.size() > 4) std::cout << "...";
      std::cout << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMDD(std::string, std::vector<XVariable *> &list, std::vector<XTransition> &transitions) override {
    if(debug) {
      std::cout << "\n    mdd constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        transitions: ";
      for(unsigned int i = 0; i < (transitions.size() > 4 ? 4 : transitions.size()); i++) {
        std::cout << "(" << transitions[i].from << "," << transitions[i].val << "," << transitions[i].to << ") ";
      }
      if(transitions.size() > 4) std::cout << "...";
      std::cout << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAlldifferent(std::string id, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout << "\n    allDiff constraint" << id << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    for(size_t i = 0; i + 1 < list.size(); ++i) {
      for(size_t j = i+1; j < list.size(); ++j) {
        constraints.push_back(make_binary(make_lvar(list[i]->id), sig::ZNEQ, make_lvar(list[j]->id)));
      }
    }
  }

  void buildConstraintAlldifferentExcept(std::string id, std::vector<XVariable *> &list, std::vector<int> &except) override {
    if(debug) {
      std::cout << "\n    allDiff constraint with exceptions" << id << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        Exceptions:";
      displayList(except);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAlldifferent(std::string id, std::vector<Tree *> &list) override {
    if(debug) {
      std::cout << "\n    allDiff constraint with expresions" << id << std::endl;
      std::cout << "        ";
      for(Tree *t : list) {
        t->prefixe();std::cout << " ";
      }
      std::cout << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAlldifferentList(std::string id, std::vector<std::vector<XVariable *>> &lists) override {
    if(debug) {
      std::cout << "\n    allDiff list constraint" << id << std::endl;
      for(unsigned int i = 0; i < (lists.size() < 4 ? lists.size() : 3); i++) {
        std::cout << "        ";
        displayList(lists[i]);
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAlldifferentMatrix(std::string id, std::vector<std::vector<XVariable *>> &matrix) override {
    if(debug) {
      std::cout << "\n    allDiff matrix constraint" << id << std::endl;
      for(unsigned int i = 0; i < matrix.size(); i++) {
        std::cout << "        ";
        displayList(matrix[i]);
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAllEqual(std::string id, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout << "\n    allEqual constraint" << id << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNotAllEqual(std::string id, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout << "\n    not allEqual constraint" << id << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintOrdered(std::string, std::vector<XVariable *> &list, OrderType order) override {
    if(debug) {
      std::cout << "\n    ordered constraint" << std::endl;
      std::cout << "        ";
      displayList(list, order_separator(order));
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintOrdered(std::string, std::vector<XVariable *> &list, std::vector<int> &lengths, OrderType order) override {
    if(debug) {
      std::cout << "\n    ordered constraint with lengths" << std::endl;
      std::cout << "        ";
      displayList(lengths); std::cout << "      ";
      displayList(list, order_separator(order));
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintLex(std::string, std::vector<std::vector<XVariable *>> &lists, OrderType order) override {
    if(debug) {
      std::cout << "\n    lex constraint   nb lists: " << lists.size() << std::endl;
      std::cout << "        operator: " << order_separator(order) << std::endl;
      for(unsigned int i = 0; i < lists.size(); i++) {
        std::cout << "        list " << i << ": ";
        std::cout << "        ";
        displayList(lists[i], " ");
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintLexMatrix(std::string, std::vector<std::vector<XVariable *>> &matrix, OrderType order) override {
    if(debug) {
      std::cout << "\n    lex matrix constraint   matrix  " << std::endl;
      for(unsigned int i = 0; i < (matrix.size() < 4 ? matrix.size() : 3); i++) {
        std::cout << "        ";
        displayList(matrix[i]);
      }
      std::cout << "        Order " << order_separator(order) << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintSum(std::string, std::vector<XVariable *> &list, std::vector<int> &coeffs, XCondition &cond) override {
    if(debug) {
      std::cout << "\n        sum constraint:";
      if(list.size() > 8) {
        for(int i = 0; i < 3; i++)
          std::cout << (coeffs.size() == 0 ? 1 : coeffs[i]) << "*" << *(list[i]) << " ";
        std::cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++)
          std::cout << (coeffs.size() == 0 ? 1 : coeffs[i]) << "*" << *(list[i]) << " ";
      } else {
        for(unsigned int i = 0; i < list.size(); i++)
          std::cout << (coeffs.size() == 0 ? 1 : coeffs[i]) << "*" << *(list[i]) << " ";
      }
      std::cout << cond << std::endl;
    }
    SymID sig = to_lala_operator(cond.op);
    Term right = to_lala_formula(cond);
    std::vector<Term> children;
    for(size_t i = 0; i < list.size(); i++) {
      children.push_back(make_binary(to_lala_logical_variable(list[i]), sig::ZMUL, make_z(coeffs[i])));
    }
    Term add = make_nary(sig::ZADD, children);
    constraints.push_back(make_binary(add, sig, right));
  }

  void buildConstraintSum(std::string, std::vector<XVariable *> &list, XCondition &cond) override {
    if(debug) {
      std::cout << "\n        unweighted sum constraint:";
      std::cout << "        ";
      displayList(list, "+");
      std::cout << cond << std::endl;
    }
    SymID sig = to_lala_operator(cond.op);
    Term right = to_lala_formula(cond);
    std::vector<Term> children;
    for(auto var : list) {
      children.push_back(to_lala_logical_variable(var));
    }
    Term add = make_nary(sig::ZADD, children);
    constraints.push_back(make_binary(add, sig, right));
  }

  void buildConstraintSum(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> &coeffs, XCondition &cond) override {
    if(debug) {
      std::cout << "\n        scalar sum constraint:";
      if(list.size() > 8) {
        for(int i = 0; i < 3; i++)
          std::cout << coeffs[i]->id << "*" << *(list[i]) << " ";
        std::cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++)
          std::cout << coeffs[i]->id << "*" << *(list[i]) << " ";
      } else {
        for(unsigned int i = 0; i < list.size(); i++)
          std::cout << coeffs[i]->id << "*" << *(list[i]) << " ";
      }
      std::cout << cond << std::endl;
    }
    SymID sig = to_lala_operator(cond.op);
    Term right = to_lala_formula(cond);
    std::vector<Term> children;
    for(size_t i = 0; i < list.size(); i++) {
      children.push_back(make_binary(to_lala_logical_variable(list[i]), sig::ZMUL, to_lala_logical_variable(coeffs[i])));
    }
    Term add = make_nary(sig::ZADD, children);
    constraints.push_back(make_binary(add, sig, right));
  }

  void buildConstraintSum(std::string, std::vector<Tree *> &list, std::vector<int> &coeffs, XCondition &cond) override {
    if(debug) {
      std::cout << "\n        sum with expression constraint;";
      if(list.size() > 8) {
        for(int i = 0; i < 3; i++) {
          std::cout << coeffs[i];
          list[i]->prefixe();
        }
        std::cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++) {
          std::cout << coeffs[i];
          list[i]->prefixe();
        }
      } else {
        for(unsigned int i = 0; i < list.size(); i++) {
          std::cout << coeffs[i];
          list[i]->prefixe();
        }
      }
      std::cout << cond << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintSum(std::string, std::vector<Tree *> &list, XCondition &cond) override {
    if(debug) {
      if(list.size() > 8) {
        for(int i = 0; i < 3; i++) {
          list[i]->prefixe();
        }
        std::cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++) {
          list[i]->prefixe();
        }
      } else {
        for(unsigned int i = 0; i < list.size(); i++) {
          list[i]->prefixe();
        }
      }
      std::cout << cond << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAtMost(std::string, std::vector<XVariable *> &list, int value, int k) override {
    if(debug) {
      std::cout << "\n    AtMost constraint: val=" << value << " k=" << k << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAtLeast(std::string, std::vector<XVariable *> &list, int value, int k) override {
    if(debug) {
      std::cout << "\n    Atleast constraint: val=" << value << " k=" << k << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintExactlyK(std::string, std::vector<XVariable *> &list, int value, int k) override {
    if(debug) {
      std::cout << "\n    Exactly constraint: val=" << value << " k=" << k << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAmong(std::string, std::vector<XVariable *> &list, std::vector<int> &values, int k) override {
    if(debug) {
      std::cout << "\n    Among constraint: k=" << k << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintExactlyVariable(std::string, std::vector<XVariable *> &list, int value, XVariable *x) override {
    if(debug) {
      std::cout << "\n    Exactly Variable constraint: val=" << value << " variable=" << *x << std::endl;
      std::cout << "        ";
      displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCount(std::string, std::vector<XVariable *> &list, std::vector<int> &values, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    count constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values: ";
      std::cout << "        ";
      displayList(values);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCount(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> &values, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    count constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values: ";
      displayList(values);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNValues(std::string, std::vector<XVariable *> &list, std::vector<int> &except, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    NValues with exceptions constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        exceptions: ";
      displayList(except);
      std::cout << "        condition:" << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNValues(std::string, std::vector<XVariable *> &list, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    NValues  constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        condition:" << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<int> values, std::vector<int> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (int values, int occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
      std::cout << "        occurs:";
      displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<int> values, std::vector<XVariable *> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (int values, var occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
      std::cout << "        occurs:";
      displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<int> values, std::vector<XInterval> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (int values, interval occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
      std::cout << "        occurs:";
      displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> values, std::vector<int> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (var values, int occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
      std::cout << "        occurs:";
      displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> values, std::vector<XVariable *> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (var values, var occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
      std::cout << "        occurs:";
      displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> values, std::vector<XInterval> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (var values, interval occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
      std::cout << "        occurs:";
      displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMinimum(std::string, std::vector<XVariable *> &list, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    minimum  constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMinimum(std::string, std::vector<XVariable *> &list, XVariable *index, int startIndex, RankType, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    arg_minimum  constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        index:" << *index << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMaximum(std::string, std::vector<XVariable *> &list, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    maximum  constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMaximum(std::string, std::vector<XVariable *> &list, XVariable *index, int startIndex, RankType, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    arg_maximum  constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        index:" << *index << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintElement(std::string, std::vector<XVariable *> &list, int value) override {
    if(debug) {
      std::cout << "\n    element constant constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        value: " << value << std::endl;
    }
    Term v = make_z(value);
    std::vector<Term> children;
    for(auto& variable : list) {
      children.push_back(make_binary(to_lala_logical_variable(variable), sig::ZEQ, v));
    }
    constraints.push_back(make_nary(sig::OR, children));
  }

  void buildConstraintElement(std::string, std::vector<XVariable *> &list, XVariable *value) override {
    if(debug) {
      std::cout << "\n    element variable constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        value: " << *value << std::endl;
    }
    Term v = to_lala_logical_variable(value);
    std::vector<Term> children;
    for(auto& variable : list) {
      children.push_back(make_binary(to_lala_logical_variable(variable), sig::ZEQ, v));
    }
    constraints.push_back(make_nary(sig::OR, children));
  }

  // `list[index - startIndex] op k`, where `(op, k)` is the condition.
  void buildConstraintElement(std::string, std::vector<XVariable *> &list, XVariable *index, int startIndex, XCondition &xc) override {
    if(index == nullptr) {
      throw std::runtime_error("constraint unsupported (element with a condition and without index)");
    }
    std::vector<Term> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      // The right operand is built before the operator: when both are unsupported, the error is the one of the operand.
      Term right = to_lala_formula(xc);
      SymID sig = to_lala_operator(xc.op);
      matches.push_back(make_binary(to_lala_logical_variable(list[i]), sig, right));
    }
    buildElementWithIndex(index, startIndex, XCSP3Core::ANY, matches);
  }

  void buildConstraintElement(std::string, std::vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, int value) override {
    if(debug) {
      std::cout << "\n    element constant (with index) constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        value: " << value << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        index : " << *index << std::endl;
    }
    std::vector<Term> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      matches.push_back(make_binary(to_lala_logical_variable(list[i]), sig::ZEQ, make_z(value)));
    }
    buildElementWithIndex(index, startIndex, rank, matches);
  }

  // `matrix[rowIndex - startRowIndex][colIndex - startColIndex] = value`.
  void buildConstraintElement(std::string, std::vector<std::vector<int>> &matrix, int startRowIndex, XVariable *rowIndex, int startColIndex, XVariable* colIndex, XVariable *value) override {
    if(debug) {
      std::cout << "\n    element matrix with rowIndex, colIndex and Value variables\n";
      for(unsigned int i = 0; i < matrix.size(); i++) {
        for(size_t j = 0; j < matrix[i].size(); j++)
          std::cout << matrix[i][j] << " ";
        std::cout << std::endl;
      }
      std::cout << "        row index : " << *rowIndex << std::endl;
      std::cout << "        col index : " << *colIndex << std::endl;
      std::cout << "        value     : " << *value << std::endl;
    }
    int rows = static_cast<int>(matrix.size());
    int cols = rows == 0 ? 0 : static_cast<int>(matrix[0].size());
    for(const auto& row : matrix) {
      if(static_cast<int>(row.size()) != cols) {
        throw std::runtime_error("constraint unsupported (element on a matrix whose rows have different sizes)");
      }
    }
    Term r = to_lala_logical_variable(rowIndex);
    Term c = to_lala_logical_variable(colIndex);
    // The indices are positions of the matrix.
    constraints.push_back(make_binary(r, sig::ZGEQ, make_z(startRowIndex)));
    constraints.push_back(make_binary(r, sig::ZLEQ, make_z(startRowIndex + rows - 1)));
    constraints.push_back(make_binary(c, sig::ZGEQ, make_z(startColIndex)));
    constraints.push_back(make_binary(c, sig::ZLEQ, make_z(startColIndex + cols - 1)));
    for(int i = 0; i < rows; ++i) {
      for(int j = 0; j < cols; ++j) {
        // rowIndex = startRowIndex + i /\ colIndex = startColIndex + j ==> value = matrix[i][j]
        Term at = make_binary(
          make_binary(r, sig::ZEQ, make_z(startRowIndex + i)),
          sig::AND,
          make_binary(c, sig::ZEQ, make_z(startColIndex + j)));
        constraints.push_back(make_binary(
          at,
          sig::IMPLY,
          make_binary(make_z(matrix[i][j]), sig::ZEQ, to_lala_logical_variable(value))));
      }
    }
  }

  void buildConstraintElement(std::string, std::vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) override {
    if(debug) {
      std::cout << "\n    element variable (with index) constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        value: " << *value << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        index : " << *index << std::endl;
    }
    std::vector<Term> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      matches.push_back(make_binary(to_lala_logical_variable(list[i]), sig::ZEQ, to_lala_logical_variable(value)));
    }
    buildElementWithIndex(index, startIndex, rank, matches);
  }

  void buildConstraintElement(std::string, std::vector<int> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) override {
    if(debug) {
      std::cout << "\n    element variable with list of integers (with index) constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        value: " << *value << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        index : " << *index << std::endl;
    }
    std::vector<Term> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      matches.push_back(make_binary(make_z(list[i]), sig::ZEQ, to_lala_logical_variable(value)));
    }
    buildElementWithIndex(index, startIndex, rank, matches);
  }

  void buildConstraintChannel(std::string, std::vector<XVariable *> &list, int startIndex) override {
    if(debug) {
      std::cout << "\n    channel constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        Start index : " << startIndex << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintChannel(std::string, std::vector<XVariable *> &list1, int, std::vector<XVariable *> &list2, int) override {
    if(debug) {
      std::cout << "\n    channel constraint" << std::endl;
      std::cout << "        list1 ";
      displayList(list1);
      std::cout << "        list2 ";
      displayList(list2);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintChannel(std::string, std::vector<XVariable *> &list, int, XVariable *value) override {
    if(debug) {
      std::cout << "\n    channel constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        value: " << *value << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintStretch(std::string, std::vector<XVariable *> &list, std::vector<int> &values, std::vector<XInterval> &widths) override {
    if(debug) {
      std::cout << "\n    stretch constraint" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values :";
      displayList(values);
      std::cout << "        widths:";
      displayList(widths);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintStretch(std::string, std::vector<XVariable *> &list, std::vector<int> &values, std::vector<XInterval> &widths, std::vector<std::vector<int>> &patterns) override {
    if(debug) {
      std::cout << "\n    stretch constraint (with patterns)" << std::endl;
      std::cout << "        ";
      displayList(list);
      std::cout << "        values :";
      displayList(values);
      std::cout << "        widths:";
      displayList(widths);
      std::cout << "        patterns";
      for(unsigned int i = 0; i < patterns.size(); i++)
        std::cout << "(" << patterns[i][0] << "," << patterns[i][1] << ") ";
      std::cout << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNoOverlap(std::string, std::vector<XVariable *> &origins, std::vector<int> &lengths, bool) override {
    if(debug) {
      std::cout << "\n    nooverlap constraint" << std::endl;
      std::cout << "        origins";
      displayList(origins);
      std::cout << "        lengths";
      displayList(lengths);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNoOverlap(std::string, std::vector<XVariable *> &origins, std::vector<XVariable *> &lengths, bool) override {
    if(debug) {
      std::cout << "\n    nooverlap constraint" << std::endl;
      std::cout << "        origins:";
      displayList(origins);
      std::cout << "        lengths";
      displayList(lengths);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNoOverlap(std::string, std::vector<std::vector<XVariable *>> &origins, std::vector<std::vector<int>> &lengths, bool) override {
    if(debug) {
      std::cout << "\n    kdim (int lengths) nooverlap constraint" << std::endl;
      std::cout << "origins: " << std::endl;
      for(unsigned int i = 0; i < origins.size(); i++) {
        std::cout << "        ";
        displayList(origins[i]);
      }
      std::cout << "lengths: " << std::endl;
      for(unsigned int i = 0; i < origins.size(); i++) {
        std::cout << "        ";
        displayList(lengths[i]);
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNoOverlap(std::string, std::vector<std::vector<XVariable *>> &origins, std::vector<std::vector<XVariable *>> &lengths, bool) override {
    if(debug) {
      std::cout << "\n    kdim (lenghts vars nooverlap constraint" << std::endl;
      std::cout << "origins: " << std::endl;
      for(unsigned int i = 0; i < origins.size(); i++) {
        std::cout << "        ";
        displayList(origins[i]);
      }
      std::cout << "lengths: " << std::endl;
      for(unsigned int i = 0; i < origins.size(); i++) {
        std::cout << "        ";
        displayList(lengths[i]);
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  /** Cumulative with variable origins, int lengths and int heights (see http://xcsp.org/specifications/cumulative).
   * Time-point decomposition: the load only increases at the start of a task, so it is enough to check it at the start of each task.
   * The condition must be an upper bound (`le` or `lt`), and a task of length 0 does not use the resource. */
  void buildConstraintCumulative(std::string, std::vector<XVariable *> &origins, std::vector<int> &lengths, std::vector<int> &heights, XCondition &xc) override {
    if(xc.op != XCSP3Core::LE && xc.op != XCSP3Core::LT) {
      throw std::runtime_error("constraint unsupported (cumulative with a condition other than le or lt)");
    }
    for(size_t j = 0; j < origins.size(); j++) {
      if(lengths[j] == 0) {
        continue;
      }
      // The load at the start of task `j`: its height plus the heights of the tasks `i` running at this time.
      std::vector<Term> sum;
      sum.push_back(make_z(heights[j]));
      for(size_t i = 0; i < origins.size(); i++) {
        if(i == j || lengths[i] == 0) {
          continue;
        }
        // b_ij <=> s_i <= s_j < s_i + l_i
        Term left = make_binary(to_lala_logical_variable(origins[i]), sig::ZLEQ, to_lala_logical_variable(origins[j]));
        Term right = make_binary(to_lala_logical_variable(origins[j]), sig::ZLT, make_binary(to_lala_logical_variable(origins[i]), sig::ZADD, make_z(lengths[i])));
        Term bij = Term::var(buildAuxVariableBoolean());
        constraints.push_back(make_binary(bij, sig::EQUIV, make_binary(left, sig::AND, right)));
        sum.push_back(make_binary(make_z(heights[i]), sig::ZMUL, make_unary(sig::BOOL2INT, bij)));
      }
      Term load = make_nary(sig::ZADD, sum);
      constraints.push_back(make_binary(load, to_lala_operator(xc.op), to_lala_formula(xc)));
    }
  }

  void buildConstraintInstantiation(std::string, std::vector<XVariable *> &list, std::vector<int> &values) override {
    if(debug) {
      std::cout << "\n    instantiation constraint" << std::endl;
      std::cout << "        list:";
      displayList(list);
      std::cout << "        values:";
      displayList(values);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintClause(std::string, std::vector<XVariable *> &positive, std::vector<XVariable *> &negative) override {
    if(debug) {
      std::cout << "\n    Clause constraint" << std::endl;
      std::cout << "        positive lits size:" << positive.size() <<" ";
      displayList(positive);
      std::cout << "        negative lits size:" << negative.size() <<" ";
      displayList(negative);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCircuit(std::string, std::vector<XVariable *> &list, int startIndex) override {
    if(debug) {
      std::cout << "\n    circuit constraint" << std::endl;
      std::cout << "        list:";
      displayList(list);
      std::cout << "        startIndex:" << startIndex << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCircuit(std::string, std::vector<XVariable *> &list, int startIndex, int size) override {
    if(debug) {
      std::cout << "\n    circuit constraint" << std::endl;
      std::cout << "        list:";
      displayList(list);
      std::cout << "        startIndex:" << startIndex << std::endl;
      std::cout << "        size: " << size << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCircuit(std::string, std::vector<XVariable *> &list, int startIndex, XVariable *size) override {
    if(debug) {
      std::cout << "\n    circuit constraint" << std::endl;
      std::cout << "        list:";
      displayList(list);
      std::cout << "        startIndex:" << startIndex << std::endl;
      std::cout << "        size: " << size->id << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildObjectiveMinimizeExpression(std::string expr) override {
    if(debug) {
      std::cout << "\n    objective: minimize" << expr << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildObjectiveMaximizeExpression(std::string expr) override {
    if(debug) {
      std::cout << "\n    objective: maximize" << expr << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildObjectiveMinimizeVariable(XVariable *x) override {
    if(debug) {
      std::cout << "\n    objective: minimize variable " << x << std::endl;
    }
    constraints.push_back(make_unary(sig::MINIMIZE, make_lvar(x->id)));
  }

  void buildObjectiveMaximizeVariable(XVariable *x) override {
    if(debug) {
      std::cout << "\n    objective: maximize variable " << x << std::endl;
    }
    constraints.push_back(make_unary(sig::MAXIMIZE, make_lvar(x->id)));
  }

  void buildObjectiveMinimize(ExpressionObjective type, std::vector<XVariable *> &list, std::vector<int> &coefs) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      displayList(list);
      displayList(coefs);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("minimization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(sig::MINIMIZE, type, list, coefs);
  }

  void buildObjectiveMaximize(ExpressionObjective type, std::vector<XVariable *> &list, std::vector<int> &coefs) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      displayList(list);
      displayList(coefs);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("maximization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(sig::MAXIMIZE, type, list, coefs);
  }

  void buildObjectiveMinimize(ExpressionObjective type, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      displayList(list);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("minimization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(sig::MINIMIZE, type, list);
  }

  void buildObjectiveMaximize(ExpressionObjective type, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      displayList(list);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("maximization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(sig::MAXIMIZE, type, list);
  }

  void buildAnnotationDecision(std::vector<XVariable*> &list) override {
    if(debug) {
      std::cout << "       decision variables" << std::endl<< "       ";
      displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }
};

} // namespace impl

/** Parse the XCSP3 instance `filename` into `arena`: the conjuncts of the formula are added to the roots of `arena`, and the variables of the instance are registered in `output`.
 * The tables are decomposed according to `d`.
 * An unreadable file or an unsupported constraint throws a `std::runtime_error`; the roots of `arena` are then unchanged (but blocks may have been added to it).
 * \return `true` when the formula is built (the failures are the exceptions above). */
template<class Allocator>
bool parse_xcsp3(const std::string& filename, FormulaArena<Allocator>& arena, SolverOutput<Allocator>& output, TableDecomposition d = TableDecomposition::ELEMENTS) {
  impl::XCSP3ArenaCallbacks<Allocator> cb(arena, output, d);
  ::XCSP3Core::XCSP3CoreParser parser(&cb);
  parser.parse(filename.c_str());
  cb.build_formula();
  return true;
}

/** Same as `parse_xcsp3(filename, arena, output, d)`, without the output of the solutions. */
template<class Allocator>
bool parse_xcsp3(const std::string& filename, FormulaArena<Allocator>& arena, TableDecomposition d = TableDecomposition::ELEMENTS) {
  SolverOutput<Allocator> output(arena.get_allocator(), OutputType::XCSP);
  return parse_xcsp3(filename, arena, output, d);
}

/** Same as `parse_xcsp3(filename, arena, output, d)`, but the XCSP3 instance is the string `input`. */
template<class Allocator>
bool parse_xcsp3_str(const std::string& input, FormulaArena<Allocator>& arena, SolverOutput<Allocator>& output, TableDecomposition d = TableDecomposition::ELEMENTS) {
  impl::XCSP3ArenaCallbacks<Allocator> cb(arena, output, d);
  ::XCSP3Core::XCSP3CoreParser parser(&cb);
  std::istringstream in(input);
  parser.parse(in);
  cb.build_formula();
  return true;
}

/** Same as `parse_xcsp3_str(input, arena, output, d)`, without the output of the solutions. */
template<class Allocator>
bool parse_xcsp3_str(const std::string& input, FormulaArena<Allocator>& arena, TableDecomposition d = TableDecomposition::ELEMENTS) {
  SolverOutput<Allocator> output(arena.get_allocator(), OutputType::XCSP);
  return parse_xcsp3_str(input, arena, output, d);
}

} // namespace lala

#endif // XCSP3_PARSER_HPP
