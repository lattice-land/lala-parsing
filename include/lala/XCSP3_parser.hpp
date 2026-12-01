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
#include "battery/shared_ptr.hpp"

#include "flatzinc_parser.hpp"
#include "solver_output.hpp"

namespace XCSP3Core {
  template <class Allocator>
  class XCSP3_turbo_callbacks;
}

namespace lala {
  enum class TableDecomposition {
    DISJUNCTIVE,
    TABLE_PREDICATE,
    ELEMENTS
  };


 template<class Allocator>
  void parse_xcsp3(const std::string& filename, XCSP3Core::XCSP3_turbo_callbacks<Allocator> &cb) {
    ::XCSP3Core::XCSP3CoreParser parser(&cb);
    parser.parse(filename.c_str());
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_xcsp3(const std::string& filename, SolverOutput<Allocator>& output, TableDecomposition d = TableDecomposition::ELEMENTS) {
    ::XCSP3Core::XCSP3_turbo_callbacks<Allocator> cb(output, d);
    parse_xcsp3(filename, cb);
    return cb.build_formula();
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_xcsp3_str(const std::string& input, TableDecomposition d = TableDecomposition::ELEMENTS, const Allocator& allocator = Allocator()) {
    SolverOutput<Allocator> output(allocator, OutputType::XCSP);
    return parse_xcsp3_str(input, output, d);
  }

  template<class Allocator>
  battery::shared_ptr<TFormula<Allocator>, Allocator> parse_xcsp3(const std::string& filename, TableDecomposition d = TableDecomposition::ELEMENTS, const Allocator& allocator = Allocator()) {
    SolverOutput<Allocator> output(allocator, OutputType::XCSP);
    return parse_xcsp3(filename, output, d);
  }
}

/**
 * This is an example that prints useful informations of a XCSP3 instance.
 * You need to create your own class and to override functions of the callback.
 * We suggest to make a map between XVariable and your own variables in order to
 * facilitate the constructions of constraints.
 *
 * see main.cc to show declaration of the parser
 *
 */

namespace XCSP3Core {
    using namespace std;

    template <class Allocator>
    class XCSP3_turbo_callbacks : public XCSP3CoreCallbacks {
      using allocator_type = Allocator;
      using F = lala::TFormula<allocator_type>;
      using FSeq = typename F::Sequence;

    public:
      using XCSP3CoreCallbacks::buildConstraintMinimum;
      using XCSP3CoreCallbacks::buildConstraintMaximum;
      using XCSP3CoreCallbacks::buildConstraintElement;
      using XCSP3CoreCallbacks::buildObjectiveMinimize;
      using XCSP3CoreCallbacks::buildObjectiveMaximize;

      XCSP3_turbo_callbacks(::lala::SolverOutput<Allocator>& output, lala::TableDecomposition d = lala::TableDecomposition::ELEMENTS):
        XCSP3CoreCallbacks(), canonize(true), output(output), table_decomposition(d) {}

      virtual void beginInstance(InstanceType type) override;
      virtual void endInstance() override;
      virtual void beginVariables() override;
      virtual void endVariables() override;
      virtual void beginVariableArray(string id) override;
      virtual void endVariableArray() override;
      virtual void beginConstraints() override;
      virtual void endConstraints() override;
      virtual void beginGroup(string id) override;
      virtual void endGroup() override;
      virtual void beginBlock(string classes) override;
      virtual void endBlock() override;
      virtual void beginSlide(string id, bool circular) override;
      virtual void endSlide() override;
      virtual void beginObjectives() override;
      virtual void endObjectives() override;
      virtual void beginAnnotations() override;
      virtual void endAnnotations() override;
      virtual void buildVariableInteger(string id, int minValue, int maxValue) override;
      virtual void buildVariableInteger(string id, vector<int> &values) override;
      virtual void buildConstraintExtension(string id, vector<XVariable *> list, vector<vector<int>> &tuples, bool support, bool hasStar) override;
      virtual void buildConstraintExtension(string id, XVariable *variable, vector<int> &tuples, bool support, bool hasStar) override;

      virtual void buildConstraintExtensionAs(string id, vector<XVariable *> list, bool support, bool hasStar) override;
      virtual void buildConstraintIntension(string id, string expr) override;
      virtual void buildConstraintIntension(string id, Tree *tree) override;
      virtual void buildConstraintPrimitive(string id, OrderType op, XVariable *x, int k, XVariable *y) override;
      virtual void buildConstraintPrimitive(string id, OrderType op, XVariable *x, int k) override;
      virtual void buildConstraintPrimitive(string id, XVariable *x,  bool in, int min, int max) override;
      virtual void buildConstraintRegular(string id, vector<XVariable *> &list, string st, vector<string> &final, vector<XTransition> &transitions) override;
      virtual void buildConstraintMDD(string id, vector<XVariable *> &list, vector<XTransition> &transitions) override;
      virtual void buildConstraintAlldifferent(string id, vector<XVariable *> &list) override;
      virtual void buildConstraintAlldifferentExcept(string id, vector<XVariable *> &list, vector<int> &except) override;
      virtual void buildConstraintAlldifferent(string id, vector<Tree *> &list) override;
      virtual void buildConstraintAlldifferentList(string id, vector<vector<XVariable *>> &lists) override;
      virtual void buildConstraintAlldifferentMatrix(string id, vector<vector<XVariable *>> &matrix) override;
      virtual void buildConstraintAllEqual(string id, vector<XVariable *> &list) override;
      virtual void buildConstraintNotAllEqual(string id, vector<XVariable *> &list) override;
      virtual void buildConstraintOrdered(string id, vector<XVariable *> &list, OrderType order) override;
      virtual void buildConstraintOrdered(string id, vector<XVariable *> &list, vector<int> &lengths, OrderType order) override;
      virtual void buildConstraintLex(string id, vector<vector<XVariable *>> &lists, OrderType order) override;
      virtual void buildConstraintLexMatrix(string id, vector<vector<XVariable *>> &matrix, OrderType order) override;

      virtual void buildConstraintSum(string id, vector<XVariable *> &list, vector<int> &coeffs, XCondition &cond) override;
      virtual void buildConstraintSum(string id, vector<XVariable *> &list, XCondition &cond) override;
      virtual void buildConstraintSum(string id, vector<XVariable *> &list, vector<XVariable *> &coeffs, XCondition &cond) override;
      virtual void buildConstraintSum(string id, vector<Tree *> &list, vector<int> &coeffs, XCondition &cond) override;
      virtual void buildConstraintSum(string id, vector<Tree *> &list, XCondition &cond) override;
      virtual void buildConstraintAtMost(string id, vector<XVariable *> &list, int value, int k) override;
      virtual void buildConstraintAtLeast(string id, vector<XVariable *> &list, int value, int k) override;
      virtual void buildConstraintExactlyK(string id, vector<XVariable *> &list, int value, int k) override;
      virtual void buildConstraintAmong(string id, vector<XVariable *> &list, vector<int> &values, int k) override;
      virtual void buildConstraintExactlyVariable(string id, vector<XVariable *> &list, int value, XVariable *x) override;
      virtual void buildConstraintCount(string id, vector<XVariable *> &list, vector<int> &values, XCondition &xc) override;
      virtual void buildConstraintCount(string id, vector<XVariable *> &list, vector<XVariable *> &values, XCondition &xc) override;
      virtual void buildConstraintNValues(string id, vector<XVariable *> &list, vector<int> &except, XCondition &xc) override;
      virtual void buildConstraintNValues(string id, vector<XVariable *> &list, XCondition &xc) override;
      virtual void buildConstraintCardinality(string id, vector<XVariable *> &list, vector<int> values, vector<int> &occurs, bool closed) override;
      virtual void buildConstraintCardinality(string id, vector<XVariable *> &list, vector<int> values, vector<XVariable *> &occurs,
                                              bool closed) override;
      virtual void buildConstraintCardinality(string id, vector<XVariable *> &list, vector<int> values, vector<XInterval> &occurs,
                                              bool closed) override;
      virtual void buildConstraintCardinality(string id, vector<XVariable *> &list, vector<XVariable *> values, vector<int> &occurs,
                                              bool closed) override;
      virtual void buildConstraintCardinality(string id, vector<XVariable *> &list, vector<XVariable *> values, vector<XVariable *> &occurs,
                                              bool closed) override;
      virtual void buildConstraintCardinality(string id, vector<XVariable *> &list, vector<XVariable *> values, vector<XInterval> &occurs,
                                              bool closed) override;
      virtual void buildConstraintMinimum(string id, vector<XVariable *> &list, XCondition &xc) override;
      virtual void buildConstraintMinimum(string id, vector<XVariable *> &list, XVariable *index, int startIndex, RankType rank,
                                          XCondition &xc) override;
      virtual void buildConstraintMaximum(string id, vector<XVariable *> &list, XCondition &xc) override;
      virtual void buildConstraintMaximum(string id, vector<XVariable *> &list, XVariable *index, int startIndex, RankType rank,
                                          XCondition &xc) override;

      virtual void buildConstraintElement(string id, vector<XVariable *> &list, int value) override;
      virtual void buildConstraintElement(string id, vector<XVariable *> &list, XVariable *value) override;
      virtual void buildConstraintElement(string id, vector<XVariable *> &list, XVariable *index, int startIndex, XCondition &xc) override;
      virtual void buildConstraintElement(string id, vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, int value) override;
      virtual void buildConstraintElement(string id, vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) override;
      virtual void buildConstraintElement(string id, vector<int> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) override;
      virtual void buildConstraintElement(string id, vector<vector<int> > &matrix, int startRowIndex, XVariable *rowIndex, int startColIndex, XVariable* colIndex, XVariable *value) override;
      virtual void buildConstraintChannel(string id, vector<XVariable *> &list, int startIndex) override;
      virtual void buildConstraintChannel(string id, vector<XVariable *> &list1, int startIndex1, vector<XVariable *> &list2, int startIndex2) override;
      virtual void buildConstraintChannel(string id, vector<XVariable *> &list, int startIndex, XVariable *value) override;
      virtual void buildConstraintStretch(string id, vector<XVariable *> &list, vector<int> &values, vector<XInterval> &widths) override;
      virtual void buildConstraintStretch(string id, vector<XVariable *> &list, vector<int> &values, vector<XInterval> &widths, vector<vector<int>> &patterns) override;
      virtual void buildConstraintNoOverlap(string id, vector<XVariable *> &origins, vector<int> &lengths, bool zeroIgnored) override;
      virtual void buildConstraintNoOverlap(string id, vector<XVariable *> &origins, vector<XVariable *> &lengths, bool zeroIgnored) override;
      virtual void buildConstraintNoOverlap(string id, vector<vector<XVariable *>> &origins, vector<vector<int>> &lengths, bool zeroIgnored) override;
      virtual void buildConstraintNoOverlap(string id, vector<vector<XVariable *>> &origins, vector<vector<XVariable *>> &lengths, bool zeroIgnored) override;
      virtual void buildConstraintCumulative(string id, vector<XVariable *> &origins, vector<int> &lengths, vector<int> &heights, XCondition &xc) override;
      virtual void buildConstraintInstantiation(string id, vector<XVariable *> &list, vector<int> &values) override;
      virtual void buildConstraintClause(string id, vector<XVariable *> &positive, vector<XVariable *> &negative) override ;
      virtual void buildConstraintCircuit(string id, vector<XVariable *> &list, int startIndex) override;
      virtual void buildConstraintCircuit(string id, vector<XVariable *> &list, int startIndex, int size) override;
      virtual void buildConstraintCircuit(string id, vector<XVariable *> &list, int startIndex, XVariable *size) override;
      virtual void buildObjectiveMinimizeExpression(string expr) override;
      virtual void buildObjectiveMaximizeExpression(string expr) override;
      virtual void buildObjectiveMinimizeVariable(XVariable *x) override;
      virtual void buildObjectiveMaximizeVariable(XVariable *x) override;
      void buildObjective(lala::Sig optimization_kind, ExpressionObjective type, vector<XVariable *> &list, vector<int> &coefs);
      virtual void buildObjectiveMinimize(ExpressionObjective type, vector<XVariable *> &list, vector<int> &coefs) override;
      virtual void buildObjectiveMaximize(ExpressionObjective type, vector<XVariable *> &list, vector<int> &coefs) override;
      void buildObjective(lala::Sig optimization_kind, ExpressionObjective type, vector<XVariable *> &list);
      virtual void buildObjectiveMinimize(ExpressionObjective type, vector<XVariable *> &list) override;
      virtual void buildObjectiveMaximize(ExpressionObjective type, vector<XVariable *> &list) override;
      virtual void buildAnnotationDecision(vector<XVariable*> &list) override;

      bool canonize;
      bool debug = false;
      ::lala::SolverOutput<Allocator>& output;

    private:
      std::vector<F> variables;
      std::vector<F> constraints;
      // The tuples of the last extension constraint (unary or n-ary), reused by `buildConstraintExtensionAs`.
      std::vector<int> lastUnaryTuples;
      std::vector<std::vector<int>> lastTuples;
      unsigned int auxiliaryVariables = 0;
      lala::TableDecomposition table_decomposition;

      F make_formula(Node* node);
      lala::Sig to_lala_operator(OrderType operand);
      F to_lala_formula(const XCondition & cond);
      F to_lala_logical_variable(XVariable *&variable);
      F to_lala_logical_variable(const string &variable);
      lala::SymID buildAuxVariableInteger(size_t maxValue);
      lala::SymID buildAuxVariableInteger();
      lala::SymID buildAuxVariableBoolean();
      void buildElementWithIndex(XVariable *index, int startIndex, RankType rank, const std::vector<F>& matches);

      public:
        size_t num_variables() const {
          return variables.size();
        }

        size_t num_constraints() const {
          return constraints.size();
        }

        battery::shared_ptr<F, Allocator> build_formula() {
          typename F::Sequence seq;
          seq.reserve(variables.size() + constraints.size());
          for(int i = 0; i < variables.size(); ++i) {
            seq.push_back(std::move(variables[i]));
          }
          for(int i = 0; i < constraints.size(); ++i) {
            seq.push_back(std::move(constraints[i]));
          }
          auto f = F::make_nary(lala::AND, std::move(seq));
          return battery::make_shared<F, Allocator>(std::move(f));
        }
    };
}

using namespace XCSP3Core;

template<class T>
void displayList(vector<T> &list, string separator = " ") {
    if(list.size() > 8) {
        for(int i = 0; i < 3; i++)
            cout << list[i] << separator;
        cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++)
            cout << list[i] << separator;
        cout << endl;
        return;
    }
    for(unsigned int i = 0; i < list.size(); i++)
        cout << list[i] << separator;
    cout << endl;
}

void displayList(vector<XVariable *> &list, string separator = " ") {
    if(list.size() > 8) {
        for(int i = 0; i < 3; i++)
            cout << list[i]->id << separator;
        cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++)
            cout << list[i]->id << separator;
        cout << endl;
        return;
    }
    for(unsigned int i = 0; i < list.size(); i++)
        cout << list[i]->id << separator;
    cout << endl;
}



template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginInstance(InstanceType type) {
  if(debug) {
    cout << "Start Instance - type=" << type << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endInstance() {
  if(debug) {
    cout << "End SAX parsing " << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginVariables() {
  if(debug) {
    cout << " start variables declaration" << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endVariables() {
  if(debug) {
    cout << " end variables declaration" << endl << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginVariableArray(string id) {
  if(debug) {
    cout << "    array: " << id << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endVariableArray() {}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginConstraints() {
  if(debug) {
    cout << " start constraints declaration" << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endConstraints() {
  if(debug) {
    cout << "\n end constraints declaration" << endl << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginGroup(string id) {
  if(debug) {
    cout << "   start group of constraint " << id << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endGroup() {
  if(debug) {
    cout << "   end group of constraint" << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginBlock(string classes) {
  if(debug) {
    cout << "   start block of constraint classes = " << classes << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endBlock() {
  if(debug) {
    cout << "   end block of constraint" << endl;
  }
}

// string id, bool circular
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginSlide(string id, bool) {
  if(debug) {
    cout << "   start slide " << id << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endSlide() {
  if(debug) {
    cout << "   end slide" << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginObjectives() {
  if(debug) {
    cout << "   start Objective " << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endObjectives() {
  if(debug) {
    cout << "   end Objective " << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::beginAnnotations() {
  if(debug) {
    cout << "   begin Annotations " << endl;
  }
  throw std::runtime_error("annotations unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::endAnnotations() {
  if(debug) {
    cout << "   end Annotations " << endl;
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildVariableInteger(string id, int minValue, int maxValue) {
  if(debug) {
    cout << "    var " << id << " : " << minValue << "..." << maxValue << endl;
  }
  lala::SymID lvar(id.c_str());
  output.add_var(id.c_str());
  variables.push_back(F::make_exists(lvar, lala::Sort<Allocator>::Int));
  constraints.push_back(F::make_binary(F::make_lvar(lvar), lala::ZLEQ, F::make_z(maxValue)));
  constraints.push_back(F::make_binary(F::make_lvar(lvar), lala::ZGEQ, F::make_z(minValue)));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildVariableInteger(string id, vector<int> &values) {
  if(debug) {
    cout << "    var " << id << " : ";
    cout << "        ";
    displayList(values);
  }
  lala::SymID lvar(id.c_str());
  output.add_var(id.c_str());
  variables.push_back(F::make_exists(lvar, lala::Sort<Allocator>::Int));

  lala::logic_set<F> intervals;
  int start = values[0];
  int end = values[0];

  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] == end + 1) {
      end = values[i];
    }
    else {
      auto t = battery::make_tuple(F::make_z(start),F::make_z(end));
      intervals.push_back(t);
      start = values[i];
      end = values[i];
    }
  }
  auto t = battery::make_tuple(F::make_z(start), F::make_z(end));
  intervals.push_back(t);
  constraints.push_back(F::make_binary(F::make_lvar(lvar), lala::IN, F::make_set(intervals)));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintExtension(string id, XVariable *variable, vector<int> &tuples, bool support, bool hasStar) {
  if(debug) {
    cout << "\n    extension constraint with one variable: " << id << endl;
    cout << "        " <<(*variable) << " "<< (support ? "support" : "conflict") << " nb tuples: " << tuples.size() << " star: " << hasStar << endl;
    cout << endl;
  }
  lastUnaryTuples = tuples;
  typename F::Sequence seq;
  // Supports: `x` is equal to one of the values. Conflicts: `x` is different from all of them.
  lala::Sig sig = support ? lala::ZEQ : lala::ZNEQ;
  lala::Sig connective = support ? lala::OR : lala::AND;
  for(int i = 0; i < tuples.size(); ++i) {
    if(tuples[i] == INT_MAX && hasStar) {
      // A star matches every value: a table of supports is always satisfied, and a table of conflicts never is.
      if(!support) {
        constraints.push_back(F::make_false());
      }
      return;
    }
    seq.push_back(
      F::make_binary(F::make_lvar(lala::SymID(variable->id.c_str())), sig, F::make_z(tuples[i])));
  }
  if(seq.size() == 0) {
    // No support: the constraint is unsatisfiable. No conflict: it is always satisfied.
    if(support) {
      constraints.push_back(F::make_false());
    }
  }
  else if(seq.size() == 1) {
    constraints.push_back(seq[0]);
  }
  else if(seq.size() > 1){
    constraints.push_back(F::make_nary(connective, std::move(seq)));
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintExtension(string id, vector<XVariable *> list,
                                                                vector<vector<int> >& tuples, bool support,
                                                                bool hasStar) {
  if (debug) {
    cout << "\n    extension constraint : " << id << endl;
    cout << "        " << (support ? "support" : "conflict") << " arity: " << list.size() << " nb tuples: " << tuples.
        size() << " star: " << hasStar << endl;
    cout << "        ";
    displayList(list);
  }
  lastTuples = tuples;
  if(tuples.size() == 0) {
    // No support: the constraint is unsatisfiable. No conflict: it is always satisfied.
    if(support) {
      constraints.push_back(F::make_false());
    }
    return;
  }
  lala::Sig sig = support ? lala::ZEQ : lala::ZNEQ;
  if (table_decomposition == lala::TableDecomposition::ELEMENTS && support) {
    size_t numVars = tuples[0].size();
    auto auxVar = F::make_lvar(buildAuxVariableInteger(tuples.size() -1));
    for (int i = 0; i < numVars; ++i) {
      for (int j = 0; j < tuples.size(); ++j) {
        // index = j ==> varName = value
        if (!hasStar || tuples[j][i] != INT_MAX) {
          constraints.push_back(F::make_binary(
            F::make_binary(auxVar, lala::ZEQ, F::make_z(j)),
            lala::IMPLY,
            F::make_binary(to_lala_logical_variable(list[i]), lala::ZEQ, F::make_z(tuples[j][i]))));
        }
      }
    }
  }
  else if (table_decomposition == lala::TableDecomposition::TABLE_PREDICATE) {
    FSeq t_seq;
    t_seq.push_back(F::make_z(tuples.size()));
    t_seq.push_back(F::make_z(list.size()));
    for (int i = 0; i < tuples.size(); ++i) {
      for (int j = 0; j < tuples[i].size(); ++j) {
        if (hasStar && tuples[i][j] == INT_MAX) {
          t_seq.push_back(F::make_lvar(lala::SymID("*")));
        }
        else {
          t_seq.push_back(F::make_z(tuples[i][j]));
        }
      }
    }
    for (int i = 0; i < list.size(); ++i) {
      t_seq.push_back(F::make_lvar(lala::SymID(list[i]->id.c_str())));
    }
    constraints.push_back(F::make_nary("tables", std::move(t_seq)));
  }else {
    //disjunctive case
    lala::Sig internal_sig = support ? lala::AND : lala::OR;
    lala::Sig external_sig = support ? lala::OR : lala::AND;
    FSeq external_seq;
    for (int i = 0; i < tuples.size(); ++i) {
      FSeq internal_seq;
      for (int j = 0; j < tuples[i].size(); ++j) {
        // Stars are not added in the conjunction.
        if (!hasStar || tuples[i][j] != INT_MAX) {
          internal_seq.push_back(
            F::make_binary(F::make_lvar(lala::SymID(list[j]->id.c_str())), sig,
                           F::make_z(tuples[i][j])));
        }
      }
      if (internal_seq.size() == 1) {
        external_seq.push_back(internal_seq[0]);
      }
      else if (internal_seq.size() > 1) {
        external_seq.push_back(F::make_nary(internal_sig, std::move(internal_seq)));
      }
    }
    if (external_seq.size() == 1) {
      constraints.push_back(external_seq[0]);
    }
    else if (external_seq.size() > 1) {
      constraints.push_back(F::make_nary(external_sig, std::move(external_seq)));
    }
  }
}

// The tuples are those of the previous extension constraint (inside a group), which has the same arity.
// The library sends a unary scope here too, although the first constraint of the group went to the unary callback.
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintExtensionAs(string id, vector<XVariable *> list, bool support, bool hasStar) {
  if(debug) {
    cout << "\n    extension constraint similar as previous one: " << id << endl;
  }
  if(list.size() == 1) {
    buildConstraintExtension(id, list[0], lastUnaryTuples, support, hasStar);
  }
  else {
    buildConstraintExtension(id, list, lastTuples, support, hasStar);
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintIntension(string id, string expr) {
  if(debug) {
    cout << "\n    intension constraint (using string) : " << id << " : " << expr << endl;
  }
  throw std::runtime_error("constraint unsupported (intensions as string)");
}

template<class Allocator>
XCSP3_turbo_callbacks<Allocator>::F XCSP3_turbo_callbacks<Allocator>::make_formula(Node* node) {
  using namespace lala;
  Sig sig;
  switch(node->type) {
    case OUNDEF:
      throw std::runtime_error("found an undefined symbol (`OUNDEF`) which seems to indicate a bug in the XCSP3 model.");
    case ONEG: sig = ZNEG; break;
    case OABS: sig = ZABS; break;
    case OSQR: sig = ZPOW; break;
    case OADD: sig = ZADD; break;
    case OSUB: sig = ZSUB; break;
    case OMUL: sig = ZMUL; break;
    // XCSP3 follows the semantics of C++ (`/` and `%`), i.e., truncated division.
    case ODIV: sig = ZTDIV; break;
    case OMOD: sig = ZTMOD; break;
    case OPOW: sig = ZPOW; break;
    case ODIST: throw std::runtime_error("unsupported DIST"); // return make_dist(node);
    case OMIN: sig = ZMIN; break;
    case OMAX: sig = ZMAX; break;
    case OLT: sig = lala::ZLT; break;
    case OLE: sig = ZLEQ; break;
    case OGE: sig = ZGEQ; break;
    case OGT: sig = lala::ZGT; break;
    case ONE: sig = ZNEQ; break;
    case OEQ: sig = lala::ZEQ; break;
    case OSET: throw std::runtime_error("unsupported set"); // return make_set(node);
    case OIN: sig = lala::IN; break;
    case ONOTIN: throw std::runtime_error("unsupported notin");  // return make_notin(node);
    case ONOT: sig = NOT; break;
    case OAND: sig = AND; break;
    case OOR: sig = OR; break;
    case OXOR: sig = XOR; break;
    case OIFF: sig = EQUIV; break;
    case OIMP: sig = IMPLY; break;
    case OIF: sig = ITE; break;
    case OCARD: sig = CARD; break;
    case OUNION: sig = UNION; break;
    case OINTER: sig = INTERSECTION; break;
    case ODIFF:
    case OSDIFF:
    case OHULL:
    case ODJOINT:
      throw std::runtime_error("unsupported set operation");
    case OSUBSET: sig = SUBSET; break;
    case OSUBSEQ: sig = SUBSETEQ; break;
    case OSUPSEQ: sig = SUPSETEQ; break;
    case OSUPSET: sig = SUPSET; break;
    case OCONVEX:
    case OFDIV:
    case OFMOD:
    case OSQRT:
    case ONROOT:
    case OEXP:
    case OLN:
    case OLOG:
    case OSIN:
    case OCOS:
    case OTAN:
    case OASIN:
    case OACOS:
    case OATAN:
    case OSINH:
    case OCOSH:
    case OTANH: throw std::runtime_error("unsupported arithmetic operation");
    case OVAR: return F::make_lvar(SymID(static_cast<NodeVariable*>(node)->var.c_str()));
    case OPAR:
    case OLONG:
    case ORATIONAL: throw std::runtime_error("unsupported constant");
    case ODECIMAL: return F::make_z(static_cast<NodeConstant*>(node)->val);
    case OSYMBOL: throw std::runtime_error("OSYMBOL should not occur in intension constraint");
  }
  FSeq seq;
  seq.reserve(node->parameters.size());
  for(int i = 0; i < node->parameters.size(); ++i) {
    seq.push_back(make_formula(node->parameters[i]));
  }
  if(node->type == OSQR) {
    seq.push_back(F::make_z(2)); // we represent `x SQR` by `x POW 2`.
  }
  /** XCSP3 freely mixes Booleans and integers (variables are integers); we insert the conversions `BOOL2INT` and `INT2BOOL` where needed. */
  auto is_bool = [](const F& g) { auto sort = g.sort(); return sort.has_value() && sort->is_bool(); };
  auto to_int = [&](F& g) { if(is_bool(g)) { g = F::make_unary(BOOL2INT, std::move(g)); } };
  auto to_bool = [&](F& g) { if(!is_bool(g)) { g = F::make_unary(INT2BOOL, std::move(g)); } };
  if(is_z_arith(sig) || is_z_comparison(sig)) {
    for(int i = 0; i < seq.size(); ++i) { to_int(seq[i]); }
  }
  else if(sig == lala::IN) {
    to_int(seq[0]);
  }
  else if(is_logical(sig)) {
    for(int i = 0; i < seq.size(); ++i) { to_bool(seq[i]); }
  }
  else if(sig == ITE && seq.size() == 3) {
    to_bool(seq[0]);
    if(is_bool(seq[1]) != is_bool(seq[2])) {
      to_int(seq[1]);
      to_int(seq[2]);
    }
  }
  return F::make_nary(sig, std::move(seq));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintIntension(string id, Tree *tree) {
  if(debug) {
    cout << "\n    intension constraint using canonized tree: " << id << " : ";
    tree->prefixe();
    std::cout << "\n";
  }
  constraints.push_back(make_formula(tree->root));
}

lala::Sig convert(OrderType op) {
  switch(op) {
    case LT: return lala::ZLT;
    case LE: return lala::ZLEQ;
    case GT: return lala::ZGT;
    case GE: return lala::ZGEQ;
    case EQ: return lala::ZEQ;
    case NE: return lala::ZNEQ;
    case IN: return lala::IN;
    default:
      throw std::runtime_error("convert: unsupported operator");
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintPrimitive(string id, OrderType op, XVariable *x, int k, XVariable *y) {
  if(debug) {
    cout << "\n   intension constraint " << id << ": " << x->id << (k >= 0 ? "+" : "") << k << " op " << y->id << endl;
  }
  // push x - y <op> -k
  constraints.push_back(
    F::make_binary(
      F::make_binary(
        F::make_lvar(lala::SymID(x->id.c_str())),
        lala::ZSUB,
        F::make_lvar(lala::SymID(y->id.c_str()))),
      convert(op),
      F::make_z(-k)));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintPrimitive(string id, OrderType op, XVariable *x, int k) {
  if(debug) {
    cout << "\n   constraint  " << id << ":" << x->id << " op " << k << "\n";
  }
  lala::SymID lvar(x->id.c_str());
  constraints.push_back(F::make_binary(F::make_lvar(lvar), convert(op), F::make_z(k)));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintPrimitive(string id, XVariable *x, bool in, int min, int max) {
  if(debug) {
    cout << "\n   constraint  " << id << ":"<< x->id << (in ? " in " : " not in ") << min << ".." << max <<"\n";
  }
  throw std::runtime_error("constraint unsupported (IN set primitive)");
}

// string id, vector<XVariable *> &list, string start, vector<string> &final, vector<XTransition> &transitions
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintRegular(string, vector<XVariable *> &list, string start, vector<string> &final, vector<XTransition> &transitions) {
  if(debug) {
    cout << "\n    regular constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        start: " << start << endl;
    cout << "        final: ";
    displayList(final, ",");
    cout << endl;
    cout << "        transitions: ";
    for(unsigned int i = 0; i < (transitions.size() > 4 ? 4 : transitions.size()); i++) {
        cout << "(" << transitions[i].from << "," << transitions[i].val << "," << transitions[i].to << ") ";
    }
    if(transitions.size() > 4) cout << "...";
    cout << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<XTransition> &transitions
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintMDD(string, vector<XVariable *> &list, vector<XTransition> &transitions) {
  if(debug) {
    cout << "\n    mdd constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        transitions: ";
    for(unsigned int i = 0; i < (transitions.size() > 4 ? 4 : transitions.size()); i++) {
        cout << "(" << transitions[i].from << "," << transitions[i].val << "," << transitions[i].to << ") ";
    }
    if(transitions.size() > 4) cout << "...";
    cout << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAlldifferent(string id, vector<XVariable *> &list) {
  if(debug) {
    cout << "\n    allDiff constraint" << id << endl;
    cout << "        ";
    displayList(list);
  }

  for(int i = 0; i < list.size() - 1; ++i) {
    for(int j = i+1; j < list.size(); ++j) {
      constraints.push_back(F::make_binary(
        F::make_lvar(lala::SymID(list[i]->id.c_str())),
        lala::ZNEQ,
        F::make_lvar(lala::SymID(list[j]->id.c_str()))
      ));
    }
  }
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAlldifferentExcept(string id, vector<XVariable *> &list, vector<int> &except) {
  if(debug) {
    cout << "\n    allDiff constraint with exceptions" << id << endl;
    cout << "        ";
    displayList(list);
    cout << "        Exceptions:";
    displayList(except);
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAlldifferent(string id, vector<Tree *> &list) {
  if(debug) {
    cout << "\n    allDiff constraint with expresions" << id << endl;
    cout << "        ";
    for(Tree *t : list) {
        t->prefixe();std::cout << " ";
    }
    std::cout << std::endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAlldifferentList(string id, vector<vector<XVariable *>> &lists) {
  if(debug) {
    cout << "\n    allDiff list constraint" << id << endl;
    for(unsigned int i = 0; i < (lists.size() < 4 ? lists.size() : 3); i++) {
        cout << "        ";
        displayList(lists[i]);

    }
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAlldifferentMatrix(string id, vector<vector<XVariable *>> &matrix) {
  if(debug) {
    cout << "\n    allDiff matrix constraint" << id << endl;
    for(unsigned int i = 0; i < matrix.size(); i++) {
        cout << "        ";
        displayList(matrix[i]);
    }
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAllEqual(string id, vector<XVariable *> &list) {
  if(debug) {
    cout << "\n    allEqual constraint" << id << endl;
    cout << "        ";
    displayList(list);
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintNotAllEqual(string id, vector<XVariable *> &list) {
  if(debug) {
    cout << "\n    not allEqual constraint" << id << endl;
    cout << "        ";
    displayList(list);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, OrderType order
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintOrdered(string, vector<XVariable *> &list, OrderType order) {
  if(debug) {
    cout << "\n    ordered constraint" << endl;
    string sep;
    if(order == LT) sep = " < ";
    if(order == LE) sep = " <= ";
    if(order == GT) sep = " > ";
    if(order == GE) sep = " >= ";
    cout << "        ";
    displayList(list, sep);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &lengths, OrderType order
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintOrdered(string, vector<XVariable *> &list, vector<int> &lengths, OrderType order) {
  if(debug) {
    cout << "\n    ordered constraint with lengths" << endl;
    string sep;
    if(order == LT) sep = " < ";
    if(order == LE) sep = " <= ";
    if(order == GT) sep = " > ";
    if(order == GE) sep = " >= ";
    cout << "        ";
    displayList(lengths); cout << "      ";
    displayList(list, sep);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<vector<XVariable *>> &lists, OrderType order
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintLex(string, vector<vector<XVariable *>> &lists, OrderType order) {
  if(debug) {
    cout << "\n    lex constraint   nb lists: " << lists.size() << endl;
    string sep;
    if(order == LT) sep = " < ";
    if(order == LE) sep = " <= ";
    if(order == GT) sep = " > ";
    if(order == GE) sep = " >= ";
    cout << "        operator: " << sep << endl;
    for(unsigned int i = 0; i < lists.size(); i++) {
        cout << "        list " << i << ": ";
        cout << "        ";
        displayList(lists[i], " ");
    }
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<vector<XVariable *>> &matrix, OrderType order
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintLexMatrix(string, vector<vector<XVariable *>> &matrix, OrderType order) {
  if(debug) {
    cout << "\n    lex matrix constraint   matrix  " << endl;
    string sep;
    if(order == LT) sep = " < ";
    if(order == LE) sep = " <= ";
    if(order == GT) sep = " > ";
    if(order == GE) sep = " >= ";

    for(unsigned int i = 0; i < (matrix.size() < 4 ? matrix.size() : 3); i++) {
        cout << "        ";
        displayList(matrix[i]);
    }
    cout << "        Order " << sep << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &coeffs, XCondition &cond
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintSum(string, vector<XVariable *> &list, vector<int> &coeffs, XCondition &cond) {
  if(debug) {
    cout << "\n        sum constraint:";
    if(list.size() > 8) {
        for(int i = 0; i < 3; i++)
            cout << (coeffs.size() == 0 ? 1 : coeffs[i]) << "*" << *(list[i]) << " ";
        cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++)
            cout << (coeffs.size() == 0 ? 1 : coeffs[i]) << "*" << *(list[i]) << " ";
    } else {
        for(unsigned int i = 0; i < list.size(); i++)
            cout << (coeffs.size() == 0 ? 1 : coeffs[i]) << "*" << *(list[i]) << " ";
    }
    cout << cond << endl;
  }

  lala::Sig sig = to_lala_operator(cond.op);
  auto right = to_lala_formula(cond);
  FSeq seq;
  for(int i=0;i<list.size();i++) {
    auto var = list[i];
    auto coeff = coeffs[i];
    seq.push_back(F::make_binary(to_lala_logical_variable(var),lala::Sig::ZMUL,F::make_z(coeff)));
  }
  auto add = F::make_nary(lala::ZADD,seq);
  constraints.push_back(F::make_binary(std::move(add),sig,right));

}

// string id, vector<XVariable *> &list, XCondition &cond
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintSum(string, vector<XVariable *> &list, XCondition &cond) {
  if(debug) {
    cout << "\n        unweighted sum constraint:";
    cout << "        ";
    displayList(list, "+");
    cout << cond << endl;
  }
  lala::Sig sig = to_lala_operator(cond.op);
  auto right = to_lala_formula(cond);
  FSeq seq;
  for(auto var : list) {
    seq.push_back(to_lala_logical_variable(var));
  }
  auto add = F::make_nary(lala::ZADD,seq);
  constraints.push_back(F::make_binary(std::move(add),sig,right));
}

// string id, vector<XVariable *> &list, vector<XVariable *> &coeffs, XCondition &cond
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintSum(string, vector<XVariable *> &list, vector<XVariable *> &coeffs, XCondition &cond) {
  if(debug) {
    cout << "\n        scalar sum constraint:";
    if(list.size() > 8) {
        for(int i = 0; i < 3; i++)
            cout << coeffs[i]->id << "*" << *(list[i]) << " ";
        cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++)
            cout << coeffs[i]->id << "*" << *(list[i]) << " ";
    } else {
        for(unsigned int i = 0; i < list.size(); i++)
            cout << coeffs[i]->id << "*" << *(list[i]) << " ";
    }
    cout << cond << endl;
  }
  lala::Sig sig = to_lala_operator(cond.op);
  auto right = to_lala_formula(cond);
  FSeq seq;
  for(int i=0;i<list.size();i++) {
    auto var = list[i];
    auto coeff = coeffs[i];
    seq.push_back(F::make_binary(to_lala_logical_variable(var), lala::Sig::ZMUL, to_lala_logical_variable(coeff)));
  }
  auto add = F::make_nary(lala::ZADD,seq);
  constraints.push_back(F::make_binary(std::move(add),sig,right));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintSum(string id, vector<Tree *> &list, vector<int> &coeffs, XCondition &cond) {
  if(debug) {
    std::cout << "\n        sum with expression constraint;";
    if(list.size() > 8) {
        for(int i = 0; i < 3; i++) {
            cout << coeffs[i];
            list[i]->prefixe();
        }
        cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++) {
            cout << coeffs[i];
            list[i]->prefixe();
        }
    } else {
        for(unsigned int i = 0; i < list.size(); i++) {
            cout << coeffs[i];
            list[i]->prefixe();
        }
    }
    cout << cond << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintSum(string id, vector<Tree *> &list, XCondition &cond) {
  if(debug) {
    if(list.size() > 8) {
        for(int i = 0; i < 3; i++) {
            list[i]->prefixe();
        }
        cout << " ... ";
        for(unsigned int i = list.size() - 4; i < list.size(); i++) {
            list[i]->prefixe();
        }
    } else {
        for(unsigned int i = 0; i < list.size(); i++) {
            list[i]->prefixe();
        }
    }
    cout << cond << endl;
  }
  throw std::runtime_error("constraint unsupported");
}


// string id, vector<XVariable *> &list, int value, int k
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAtMost(string, vector<XVariable *> &list, int value, int k) {
  if(debug) {
    cout << "\n    AtMost constraint: val=" << value << " k=" << k << endl;
    cout << "        ";
    displayList(list);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, int value, int k
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAtLeast(string, vector<XVariable *> &list, int value, int k) {
  if(debug) {
    cout << "\n    Atleast constraint: val=" << value << " k=" << k << endl;
    cout << "        ";
    displayList(list);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, int value, int k
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintExactlyK(string, vector<XVariable *> &list, int value, int k) {
  if(debug) {
    cout << "\n    Exactly constraint: val=" << value << " k=" << k << endl;
    cout << "        ";
    displayList(list);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &values, int k
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintAmong(string, vector<XVariable *> &list, vector<int> &values, int k) {
  if(debug) {
    cout << "\n    Among constraint: k=" << k << endl;
    cout << "        ";
    displayList(list);
    cout << "        values:";
    displayList(values);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, int value, XVariable *x
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintExactlyVariable(string, vector<XVariable *> &list, int value, XVariable *x) {
  if(debug) {
    cout << "\n    Exactly Variable constraint: val=" << value << " variable=" << *x << endl;
    cout << "        ";
    displayList(list);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &values, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCount(string, vector<XVariable *> &list, vector<int> &values, XCondition &xc) {
  if(debug) {
    cout << "\n    count constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        values: ";
    cout << "        ";
    displayList(values);
    cout << "        condition: " << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<XVariable *> &values, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCount(string, vector<XVariable *> &list, vector<XVariable *> &values, XCondition &xc) {
  if(debug) {
    cout << "\n    count constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        values: ";
    displayList(values);
    cout << "        condition: " << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &except, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintNValues(string, vector<XVariable *> &list, vector<int> &except, XCondition &xc) {
  if(debug) {
    cout << "\n    NValues with exceptions constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        exceptions: ";
    displayList(except);
    cout << "        condition:" << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintNValues(string, vector<XVariable *> &list, XCondition &xc) {
  if(debug) {
    cout << "\n    NValues  constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        condition:" << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> values, vector<int> &occurs, bool closed
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCardinality(string, vector<XVariable *> &list, vector<int> values, vector<int> &occurs, bool closed) {
  if(debug) {
    cout << "\n    Cardinality constraint (int values, int occurs)  constraint closed: " << closed << endl;
    cout << "        ";
    displayList(list);
    cout << "        values:";
    displayList(values);
    cout << "        occurs:";
    displayList(occurs);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> values, vector<XVariable *> &occurs, bool closed
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCardinality(string, vector<XVariable *> &list, vector<int> values, vector<XVariable *> &occurs, bool closed) {
  if(debug) {
    cout << "\n    Cardinality constraint (int values, var occurs)  constraint closed: " << closed << endl;
    cout << "        ";
    displayList(list);
    cout << "        values:";
    displayList(values);
    cout << "        occurs:";
    displayList(occurs);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> values, vector<XInterval> &occurs, bool closed
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCardinality(string, vector<XVariable *> &list, vector<int> values, vector<XInterval> &occurs, bool closed) {
  if(debug) {
    cout << "\n    Cardinality constraint (int values, interval occurs)  constraint closed: " << closed << endl;
    cout << "        ";
    displayList(list);
    cout << "        values:";
    displayList(values);
    cout << "        occurs:";
    displayList(occurs);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<XVariable *> values, vector<int> &occurs, bool closed
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCardinality(string, vector<XVariable *> &list, vector<XVariable *> values, vector<int> &occurs, bool closed) {
  if(debug) {
    cout << "\n    Cardinality constraint (var values, int occurs)  constraint closed: " << closed << endl;
    cout << "        ";
    displayList(list);
    cout << "        values:";
    displayList(values);
    cout << "        occurs:";
    displayList(occurs);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<XVariable *> values, vector<XVariable *> &occurs, bool closed
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCardinality(string, vector<XVariable *> &list, vector<XVariable *> values, vector<XVariable *> &occurs, bool closed) {
  if(debug) {
    cout << "\n    Cardinality constraint (var values, var occurs)  constraint closed: " << closed << endl;
    cout << "        ";
    displayList(list);
    cout << "        values:";
    displayList(values);
    cout << "        occurs:";
    displayList(occurs);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<XVariable *> values, vector<XInterval> &occurs, bool closed
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCardinality(string, vector<XVariable *> &list, vector<XVariable *> values, vector<XInterval> &occurs, bool closed) {
  if(debug) {
    cout << "\n    Cardinality constraint (var values, interval occurs)  constraint closed: " << closed << endl;
    cout << "        ";
    displayList(list);
    cout << "        values:";
    displayList(values);
    cout << "        occurs:";
    displayList(occurs);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintMinimum(string, vector<XVariable *> &list, XCondition &xc) {
  if(debug) {
    cout << "\n    minimum  constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        condition: " << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, XVariable *index, int startIndex, RankType rank, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintMinimum(string, vector<XVariable *> &list, XVariable *index, int startIndex, RankType, XCondition &xc) {
  if(debug) {
    cout << "\n    arg_minimum  constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        index:" << *index << endl;
    cout << "        Start index : " << startIndex << endl;
    cout << "        condition: " << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintMaximum(string, vector<XVariable *> &list, XCondition &xc) {
  if(debug) {
    cout << "\n    maximum  constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        condition: " << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, XVariable *index, int startIndex, RankType rank, XCondition &xc
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintMaximum(string, vector<XVariable *> &list, XVariable *index, int startIndex, RankType, XCondition &xc) {
  if(debug) {
    cout << "\n    arg_maximum  constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        index:" << *index << endl;
    cout << "        Start index : " << startIndex << endl;
    cout << "        condition: " << xc << endl;
  }
  throw std::runtime_error("constraint unsupported");
}


// string id, vector<XVariable *> &list, int value
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintElement(string, vector<XVariable *> &list, int value) {
  if(debug) {
    cout << "\n    element constant constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        value: " << value << endl;
  }
  auto v = F::make_z(value);
  FSeq seq;
  for(auto & variable : list) {
    seq.push_back(F::make_binary(to_lala_logical_variable(variable), lala::ZEQ, v));
  }
  constraints.push_back(F::make_nary(lala::OR, std::move(seq)));

}

// string id, vector<XVariable *> &list, XVariable *value
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintElement(string, vector<XVariable *> &list, XVariable *value) {
  if(debug) {
    cout << "\n    element variable constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        value: " << *value << endl;
  }
  auto v = to_lala_logical_variable(value);
  FSeq seq;
  for(auto & variable : list) {
    seq.push_back(F::make_binary(to_lala_logical_variable(variable), lala::ZEQ,  v));
  }
  constraints.push_back(F::make_nary(lala::OR, std::move(seq)));
}

/** Decomposition of `element` with an index, where `matches[k]` is the property of the list at position `startIndex + k` (e.g., `list[k] = value`).
 * - `index` is a position of the list: `startIndex <= index <= startIndex + n - 1`, with `n` the size of the list.
 * - The property holds at this position: `index = startIndex + k ==> matches[k]`.
 * - With the rank `first` (resp. `last`), `index` is the smallest (resp. largest) such position: `matches[k] ==> index <= startIndex + k` (resp. `>=`).
 */
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildElementWithIndex(XVariable *index, int startIndex, RankType rank, const std::vector<F>& matches) {
  auto idx = to_lala_logical_variable(index);
  int n = static_cast<int>(matches.size());
  constraints.push_back(F::make_binary(idx, lala::ZGEQ, F::make_z(startIndex)));
  constraints.push_back(F::make_binary(idx, lala::ZLEQ, F::make_z(startIndex + n - 1)));
  for(int k = 0; k < n; ++k) {
    constraints.push_back(F::make_binary(F::make_binary(idx, lala::ZEQ, F::make_z(startIndex + k)), lala::IMPLY, matches[k]));
    if(rank == FIRST || rank == LAST) {
      constraints.push_back(F::make_binary(matches[k], lala::IMPLY,
        F::make_binary(idx, rank == FIRST ? lala::ZLEQ : lala::ZGEQ, F::make_z(startIndex + k))));
    }
  }
}

// `list[index - startIndex] op k`, where `(op, k)` is the condition.
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintElement(string id, vector<XVariable *> &list, XVariable *index, int startIndex, XCondition &xc) {
  if(index == nullptr) {
    throw std::runtime_error("constraint unsupported (element with a condition and without index)");
  }
  std::vector<F> matches;
  for(int i = 0; i < list.size(); ++i) {
    matches.push_back(F::make_binary(to_lala_logical_variable(list[i]), to_lala_operator(xc.op), to_lala_formula(xc)));
  }
  buildElementWithIndex(index, startIndex, ANY, matches);
}

// string id, vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, int value
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintElement(string id, vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, int value) {
  if(debug) {
    cout << "\n    element constant (with index) constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        value: " << value << endl;
    cout << "        Start index : " << startIndex << endl;
    cout << "        index : " << *index << endl;
  }
  std::vector<F> matches;
  for(int i = 0; i < list.size(); ++i) {
    matches.push_back(F::make_binary(to_lala_logical_variable(list[i]), lala::ZEQ, F::make_z(value)));
  }
  buildElementWithIndex(index, startIndex, rank, matches);
}

// `matrix[rowIndex - startRowIndex][colIndex - startColIndex] = value`.
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintElement(string id, vector<vector<int> > &matrix, int startRowIndex, XVariable *rowIndex, int startColIndex, XVariable* colIndex, XVariable *value) {
  if(debug) {
    cout << "\n    element matrix with rowIndex, colIndex and Value variables\n";
    for(unsigned int i = 0; i < matrix.size(); i++) {
        for(int j = 0; j < matrix[i].size(); j++)
            cout << matrix[i][j] << " ";
        cout << endl;
    }
    cout << "        row index : " << *rowIndex << endl;
    cout << "        col index : " << *colIndex << endl;
    cout << "        value     : " << *value << endl;
  }
  int rows = static_cast<int>(matrix.size());
  int cols = rows == 0 ? 0 : static_cast<int>(matrix[0].size());
  for(const auto& row : matrix) {
    if(static_cast<int>(row.size()) != cols) {
      throw std::runtime_error("constraint unsupported (element on a matrix whose rows have different sizes)");
    }
  }
  auto r = to_lala_logical_variable(rowIndex);
  auto c = to_lala_logical_variable(colIndex);
  // The indices are positions of the matrix.
  constraints.push_back(F::make_binary(r, lala::ZGEQ, F::make_z(startRowIndex)));
  constraints.push_back(F::make_binary(r, lala::ZLEQ, F::make_z(startRowIndex + rows - 1)));
  constraints.push_back(F::make_binary(c, lala::ZGEQ, F::make_z(startColIndex)));
  constraints.push_back(F::make_binary(c, lala::ZLEQ, F::make_z(startColIndex + cols - 1)));
  for(int i = 0; i < rows; ++i) {
    for(int j = 0; j < cols; ++j) {
      // rowIndex = startRowIndex + i /\ colIndex = startColIndex + j ==> value = matrix[i][j]
      auto at = F::make_binary(
        F::make_binary(r, lala::ZEQ, F::make_z(startRowIndex + i)),
        lala::AND,
        F::make_binary(c, lala::ZEQ, F::make_z(startColIndex + j)));
      constraints.push_back(F::make_binary(
        at,
        lala::IMPLY,
        F::make_binary(F::make_z(matrix[i][j]), lala::ZEQ,  to_lala_logical_variable(value))));
    }
  }
}

// string id, vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, XVariable *value
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintElement(string, vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) {
  if(debug) {
    cout << "\n    element variable (with index) constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        value: " << *value << endl;
    cout << "        Start index : " << startIndex << endl;
    cout << "        index : " << *index << endl;
  }
  std::vector<F> matches;
  for(int i = 0; i < list.size(); ++i) {
    matches.push_back(F::make_binary(to_lala_logical_variable(list[i]), lala::ZEQ, to_lala_logical_variable(value)));
  }
  buildElementWithIndex(index, startIndex, rank, matches);
}

// string, vector<int> &list, int startIndex, XVariable *index, RankType rank, XVariable *value
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintElement(string, vector<int> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) {
  if(debug) {
    cout << "\n    element variable with list of integers (with index) constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        value: " << *value << endl;
    cout << "        Start index : " << startIndex << endl;
    cout << "        index : " << *index << endl;
  }
  std::vector<F> matches;
  for(int i = 0; i < list.size(); ++i) {
    matches.push_back(F::make_binary(F::make_z(list[i]), lala::ZEQ, to_lala_logical_variable(value)));
  }
  buildElementWithIndex(index, startIndex, rank, matches);
}

// string id, vector<XVariable *> &list, int startIndex
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintChannel(string, vector<XVariable *> &list, int startIndex) {
  if(debug) {
    cout << "\n    channel constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        Start index : " << startIndex << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list1, int startIndex1, vector<XVariable *> &list2, int startIndex2
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintChannel(string, vector<XVariable *> &list1, int, vector<XVariable *> &list2, int) {
  if(debug) {
    cout << "\n    channel constraint" << endl;
    cout << "        list1 ";
    displayList(list1);
    cout << "        list2 ";
    displayList(list2);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, int startIndex, XVariable *value
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintChannel(string, vector<XVariable *> &list, int, XVariable *value) {
  if(debug) {
    cout << "\n    channel constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        value: " << *value << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &values, vector<XInterval> &widths
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintStretch(string, vector<XVariable *> &list, vector<int> &values, vector<XInterval> &widths) {
  if(debug) {
    cout << "\n    stretch constraint" << endl;
    cout << "        ";
    displayList(list);
    cout << "        values :";
    displayList(values);
    cout << "        widths:";
    displayList(widths);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &values, vector<XInterval> &widths, vector<vector<int>> &patterns
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintStretch(string, vector<XVariable *> &list, vector<int> &values, vector<XInterval> &widths, vector<vector<int>> &patterns) {
  if(debug) {
    cout << "\n    stretch constraint (with patterns)" << endl;
    cout << "        ";
    displayList(list);
    cout << "        values :";
    displayList(values);
    cout << "        widths:";
    displayList(widths);
    cout << "        patterns";
    for(unsigned int i = 0; i < patterns.size(); i++)
        cout << "(" << patterns[i][0] << "," << patterns[i][1] << ") ";
    cout << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &origins, vector<int> &lengths, bool zeroIgnored
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintNoOverlap(string, vector<XVariable *> &origins, vector<int> &lengths, bool) {
  if(debug) {
    cout << "\n    nooverlap constraint" << endl;
    cout << "        origins";
    displayList(origins);
    cout << "        lengths";
    displayList(lengths);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &origins, vector<XVariable *> &lengths, bool zeroIgnored
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintNoOverlap(string, vector<XVariable *> &origins, vector<XVariable *> &lengths, bool) {
  if(debug) {
    cout << "\n    nooverlap constraint" << endl;
    cout << "        origins:";
    displayList(origins);
    cout << "        lengths";
    displayList(lengths);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<vector<XVariable *>> &origins, vector<vector<int>> &lengths, bool zeroIgnored
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintNoOverlap(string, vector<vector<XVariable *>> &origins, vector<vector<int>> &lengths, bool) {
  if(debug) {
    cout << "\n    kdim (int lengths) nooverlap constraint" << endl;
    cout << "origins: " << endl;
    for(unsigned int i = 0; i < origins.size(); i++) {
        cout << "        ";
        displayList(origins[i]);
    }
    cout << "lengths: " << endl;
    for(unsigned int i = 0; i < origins.size(); i++) {
        cout << "        ";
        displayList(lengths[i]);
    }
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<vector<XVariable *>> &origins, vector<vector<XVariable *>> &lengths, bool zeroIgnored
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintNoOverlap(string, vector<vector<XVariable *>> &origins, vector<vector<XVariable *>> &lengths, bool) {
  if(debug) {
    cout << "\n    kdim (lenghts vars nooverlap constraint" << endl;
    cout << "origins: " << endl;
    for(unsigned int i = 0; i < origins.size(); i++) {
        cout << "        ";
        displayList(origins[i]);
    }
    cout << "lengths: " << endl;
    for(unsigned int i = 0; i < origins.size(); i++) {
        cout << "        ";
        displayList(lengths[i]);
    }
  }
  throw std::runtime_error("constraint unsupported");
}

/**
  * The callback function related to a cumulative constraint with variable origins, int lengths and int heights
  * See http://xcsp.org/specifications/cumulative
  *
  * Example:
  * <cumulative>
  *     <origins> s1 s2 s3 s4 </origins>
  *     <lengths> 1 2 3 4 </lengths>
  *     <heights> 3 4 5 6 </heights>
  *     <condition> (le,4) </condition>
  * </cumulative>
  *
  * @param id the id (name) of the constraint
  * @param origins the vector of origins
  * @param lengths the vector of lenghts (here ints)
  * @param heights the vector of heights (here ints)
  * @param xc the condition (see XCondition)
  */
// Time-point decomposition: the load only increases at the start of a task, so it is enough to check it at the start of each task.
// The condition must be an upper bound (`le` or `lt`), and a task of length 0 does not use the resource.
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCumulative(string id, vector<XVariable *> &origins, vector<int> &lengths, vector<int> &heights, XCondition &xc) {
  if(xc.op != LE && xc.op != LT) {
    throw std::runtime_error("constraint unsupported (cumulative with a condition other than le or lt)");
  }
  for(int j = 0; j < origins.size(); j++) {
    if(lengths[j] == 0) {
      continue;
    }
    // The load at the start of task `j`: its height plus the heights of the tasks `i` running at this time.
    FSeq sum;
    sum.push_back(F::make_z(heights[j]));
    for(int i = 0; i < origins.size(); i++) {
      if(i == j || lengths[i] == 0) {
        continue;
      }
      // b_ij <=> s_i <= s_j < s_i + l_i
      auto left = F::make_binary(to_lala_logical_variable(origins[i]), lala::ZLEQ, to_lala_logical_variable(origins[j]));
      auto right = F::make_binary(to_lala_logical_variable(origins[j]), lala::ZLT, F::make_binary(to_lala_logical_variable(origins[i]), lala::ZADD, F::make_z(lengths[i])));
      auto bij = F::make_lvar(buildAuxVariableBoolean());
      constraints.push_back(F::make_binary(bij, lala::EQUIV, F::make_binary(left, lala::AND, right)));
      sum.push_back(F::make_binary(F::make_z(heights[i]), lala::ZMUL, F::make_unary(lala::BOOL2INT, bij)));
    }
    auto load = F::make_nary(lala::ZADD, std::move(sum));
    constraints.push_back(F::make_binary(load, to_lala_operator(xc.op), to_lala_formula(xc)));
  }
}

// string id, vector<XVariable *> &list, vector<int> &values
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintInstantiation(string, vector<XVariable *> &list, vector<int> &values) {
  if(debug) {
    cout << "\n    instantiation constraint" << endl;
    cout << "        list:";
    displayList(list);
    cout << "        values:";
    displayList(values);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, vector<int> &values
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintClause(string, vector<XVariable *> &positive, vector<XVariable *> &negative) {
  if(debug) {
    cout << "\n    Clause constraint" << endl;
    cout << "        positive lits size:" << positive.size() <<" ";
    displayList(positive);
    cout << "        negative lits size:" << negative.size() <<" ";
    displayList(negative);
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, int startIndex
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCircuit(string, vector<XVariable *> &list, int startIndex) {
  if(debug) {
    cout << "\n    circuit constraint" << endl;
    cout << "        list:";
    displayList(list);
    cout << "        startIndex:" << startIndex << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, int startIndex, int size
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCircuit(string, vector<XVariable *> &list, int startIndex, int size) {
  if(debug) {
    cout << "\n    circuit constraint" << endl;
    cout << "        list:";
    displayList(list);
    cout << "        startIndex:" << startIndex << endl;
    cout << "        size: " << size << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

// string id, vector<XVariable *> &list, int startIndex, XVariable *size
template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildConstraintCircuit(string, vector<XVariable *> &list, int startIndex, XVariable *size) {
  if(debug) {
    cout << "\n    circuit constraint" << endl;
    cout << "        list:";
    displayList(list);
    cout << "        startIndex:" << startIndex << endl;
    cout << "        size: " << size->id << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMinimizeExpression(string expr) {
  if(debug) {
    cout << "\n    objective: minimize" << expr << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMaximizeExpression(string expr) {
  if(debug) {
    cout << "\n    objective: maximize" << expr << endl;
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMinimizeVariable(XVariable *x) {
  if(debug) {
    cout << "\n    objective: minimize variable " << x << endl;
  }
  constraints.push_back(F::make_unary(lala::MINIMIZE, F::make_lvar(x->id.c_str())));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMaximizeVariable(XVariable *x) {
  if(debug) {
    cout << "\n    objective: maximize variable " << x << endl;
  }
  constraints.push_back(F::make_unary(lala::MAXIMIZE, F::make_lvar(x->id.c_str())));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjective(lala::Sig optimization_kind, ExpressionObjective type, vector<XVariable *> &list, vector<int> &coefs) {
  battery::vector<F> sequences;
  auto optVariable = F::make_lvar(buildAuxVariableInteger());
  for(int i = 0; i < list.size(); i++) {
    sequences.push_back(F::make_binary(F::make_lvar(list[i]->id), lala::ZMUL, F::make_z(coefs[i])));
  }
  constraints.push_back(F::make_binary(optVariable, lala::ZEQ, F::make_nary(lala::ZADD, sequences)));
  constraints.push_back(F::make_unary(optimization_kind, optVariable));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMinimize(ExpressionObjective type, vector<XVariable *> &list, vector<int> &coefs) {
  if(debug) {
    cout<<"objective of type " << type << " " << endl;
    displayList(list);
    displayList(coefs);
  }
  if(type != SUM_O) {
    throw std::runtime_error("minimization of type " + to_string(type) + " unsupported");
  }
  buildObjective(lala::MINIMIZE, type, list, coefs);
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMaximize(ExpressionObjective type, vector<XVariable *> &list, vector<int> &coefs) {
  if(debug) {
    cout<<"objective of type " << type << " " << endl;
    displayList(list);
    displayList(coefs);
  }
  if(type != SUM_O) {
    throw std::runtime_error("maximization of type " + to_string(type) + " unsupported");
  }
  buildObjective(lala::MAXIMIZE, type, list, coefs);
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjective(lala::Sig optimization_kind, ExpressionObjective type, vector<XVariable *> &list) {
  battery::vector<F> sequences;
  auto optVariable = F::make_lvar(buildAuxVariableInteger());
  for(int i = 0; i < list.size(); i++) {
    sequences.push_back(F::make_lvar(list[i]->id));
  }
  constraints.push_back(F::make_binary(optVariable, lala::ZEQ, F::make_nary(lala::ZADD, sequences)));
  constraints.push_back(F::make_unary(optimization_kind, optVariable));
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMinimize(ExpressionObjective type, vector<XVariable *> &list) {
  if(debug) {
    cout<<"objective of type " << type << " " << endl;
    displayList(list);
  }
  if(type!=SUM_O) {
    throw std::runtime_error("minimization of type "+to_string(type)+" unsupported");
  }
  buildObjective(lala::MINIMIZE, type, list);
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildObjectiveMaximize(ExpressionObjective type, vector<XVariable *> &list) {
  if(debug) {
    cout<<"objective of type " << type << " " << endl;
    displayList(list);
  }
  if(type!=SUM_O) {
    throw std::runtime_error("maximization of type "+to_string(type)+" unsupported");
  }
  buildObjective(lala::MAXIMIZE, type, list);
}

template<class Allocator>
void XCSP3_turbo_callbacks<Allocator>::buildAnnotationDecision(vector<XVariable*> &list) {
  if(debug) {
    std::cout << "       decision variables" << std::endl<< "       ";
    displayList(list);
  }
  throw std::runtime_error("constraint unsupported");
}

template<class Allocator>
lala::Sig XCSP3_turbo_callbacks<Allocator>::to_lala_operator(OrderType op) {
  switch (op) {
    case LE: return lala::Sig::ZLEQ;
    case LT: return lala::Sig::ZLT;
    case GE: return lala::Sig::ZGEQ;
    case GT: return lala::Sig::ZGT;
    case IN: return lala::Sig::IN;
    case NE: return lala::Sig::ZNEQ;
    case EQ: return lala::Sig::ZEQ;
    default:
      throw std::runtime_error(op+" is not a supported operator type.");
  }
}

template<class Allocator>
XCSP3_turbo_callbacks<Allocator>::F XCSP3_turbo_callbacks<Allocator>::to_lala_formula(const XCondition & cond) {
  switch (cond.operandType) {
    case INTEGER: return F::make_z(cond.val);
    case VARIABLE: return to_lala_logical_variable(cond.var);
    default:
      throw std::runtime_error(cond.operandType+" is not a supported operand type.");
  }
}

template<class Allocator>
XCSP3_turbo_callbacks<Allocator>::F XCSP3_turbo_callbacks<Allocator>::to_lala_logical_variable(XVariable *&variable) {
  return F::make_lvar(lala::SymID(variable->id.c_str()));
}

template<class Allocator>
XCSP3_turbo_callbacks<Allocator>::F XCSP3_turbo_callbacks<Allocator>::to_lala_logical_variable(const string &variable) {
  return F::make_lvar(lala::SymID(variable.c_str()));
}

template <class Allocator>
lala::SymID XCSP3_turbo_callbacks<Allocator>::buildAuxVariableInteger(size_t maxValue) {
  lala::SymID auxVar("aux_"+::std::to_string(auxiliaryVariables));
  auxiliaryVariables++;
  variables.push_back(F::make_exists(auxVar, lala::Sort<Allocator>::Int));
  constraints.push_back(F::make_binary(F::make_lvar(auxVar), lala::ZLEQ, F::make_z(maxValue)));
  constraints.push_back(F::make_binary(F::make_lvar(auxVar), lala::ZGEQ, F::make_z(0)));
  return auxVar;
}

template <class Allocator>
lala::SymID XCSP3_turbo_callbacks<Allocator>::buildAuxVariableInteger() {
  lala::SymID auxVar("aux_"+::std::to_string(auxiliaryVariables));
  auxiliaryVariables++;
  variables.push_back(F::make_exists(auxVar, lala::Sort<Allocator>::Int));
  return auxVar;
}

template <class Allocator>
lala::SymID XCSP3_turbo_callbacks<Allocator>::buildAuxVariableBoolean() {
  lala::SymID auxVar("aux_"+::std::to_string(auxiliaryVariables));
  auxiliaryVariables++;
  variables.push_back(F::make_exists(auxVar, lala::Sort<Allocator>::Bool));
  return auxVar;
}

namespace lala {
namespace impl {

/** The callbacks of the XCSP3 parser building the formula in a `FormulaArena`.
 * The formula is the same as the one built by `XCSP3Core::XCSP3_turbo_callbacks`: the existential quantifiers of the variables (in their order of declaration, the auxiliary variables included), followed by the constraints.
 * `build_formula` adds them to the roots of the arena.
 * The unsupported constraints throw a `std::runtime_error`, with the same messages as `XCSP3_turbo_callbacks`.
 * The XCSP3 names that clash with the symbols of `lala` (e.g., the `OrderType` `LT` and the `Sig` `LT`) are qualified. */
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
  std::vector<Ref> variables;
  std::vector<Ref> constraints;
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
   * A conjunction is split into its conjuncts, as `TFormula::make_nary(AND, ...)` does in `XCSP3_turbo_callbacks::build_formula`. */
  void build_formula() {
    for(size_t i = 0; i < variables.size(); ++i) {
      arena.push_root(variables[i]);
    }
    for(size_t i = 0; i < constraints.size(); ++i) {
      arena.push_root(constraints[i]);
    }
  }

private:
  /* The constructors of `TFormula` used by `XCSP3_turbo_callbacks`, with the same flattening (`make_nary` flattens the associative symbols by default). */

  Ref make_z(logic_int v) {
    return arena.make_int(v);
  }

  Ref make_lvar(const std::string& name) {
    return Ref::var(SymID(name.c_str()));
  }

  Ref make_unary(Sig sig, Ref child) {
    return arena.make(sig, {child});
  }

  Ref make_binary(Ref lhs, Sig sig, Ref rhs) {
    return arena.make(sig, {lhs, rhs});
  }

  Ref make_nary(Sig sig, const std::vector<Ref>& children) {
    return arena.make(sig, battery::span<const Ref>(children.data(), children.size()));
  }

  /** An application of an extended symbol (never flattened). */
  Ref make_nary(const char* esig, const std::vector<Ref>& children) {
    return arena.make(SymID(esig), battery::span<const Ref>(children.data(), children.size()), false);
  }

  Ref to_lala_logical_variable(XVariable* variable) {
    return make_lvar(variable->id);
  }

  Ref to_lala_logical_variable(const std::string& variable) {
    return make_lvar(variable);
  }

  bool is_bool(Ref g) const {
    auto sort = Term<Allocator>(arena, g).sort();
    return sort.has_value() && sort->is_bool();
  }

  static Sig convert(OrderType op) {
    switch(op) {
      case XCSP3Core::LT: return ZLT;
      case XCSP3Core::LE: return ZLEQ;
      case XCSP3Core::GT: return ZGT;
      case XCSP3Core::GE: return ZGEQ;
      case XCSP3Core::EQ: return ZEQ;
      case XCSP3Core::NE: return ZNEQ;
      case XCSP3Core::IN: return lala::IN;
      default:
        throw std::runtime_error("convert: unsupported operator");
    }
  }

  static Sig to_lala_operator(OrderType op) {
    switch(op) {
      case XCSP3Core::LE: return ZLEQ;
      case XCSP3Core::LT: return ZLT;
      case XCSP3Core::GE: return ZGEQ;
      case XCSP3Core::GT: return ZGT;
      case XCSP3Core::IN: return lala::IN;
      case XCSP3Core::NE: return ZNEQ;
      case XCSP3Core::EQ: return ZEQ;
      default:
        // Same message as `XCSP3_turbo_callbacks` (the operator is an offset in the string literal).
        throw std::runtime_error(op+" is not a supported operator type.");
    }
  }

  Ref to_lala_formula(const XCondition& cond) {
    switch(cond.operandType) {
      case XCSP3Core::INTEGER: return make_z(cond.val);
      case XCSP3Core::VARIABLE: return to_lala_logical_variable(cond.var);
      default:
        // Same message as `XCSP3_turbo_callbacks` (the operand type is an offset in the string literal).
        throw std::runtime_error(cond.operandType+" is not a supported operand type.");
    }
  }

  /** An auxiliary integer variable in `[0..maxValue]`. */
  SymID buildAuxVariableInteger(size_t maxValue) {
    SymID auxVar("aux_" + std::to_string(auxiliaryVariables));
    auxiliaryVariables++;
    variables.push_back(arena.make_exists(auxVar, sort_type(sort_type::Int)));
    constraints.push_back(make_binary(Ref::var(auxVar), ZLEQ, make_z(maxValue)));
    constraints.push_back(make_binary(Ref::var(auxVar), ZGEQ, make_z(0)));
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

  Ref make_formula(Node* node) {
    Sig sig;
    switch(node->type) {
      case XCSP3Core::OUNDEF:
        throw std::runtime_error("found an undefined symbol (`OUNDEF`) which seems to indicate a bug in the XCSP3 model.");
      case XCSP3Core::ONEG: sig = ZNEG; break;
      case XCSP3Core::OABS: sig = ZABS; break;
      case XCSP3Core::OSQR: sig = ZPOW; break;
      case XCSP3Core::OADD: sig = ZADD; break;
      case XCSP3Core::OSUB: sig = ZSUB; break;
      case XCSP3Core::OMUL: sig = ZMUL; break;
      // XCSP3 follows the semantics of C++ (`/` and `%`), i.e., truncated division.
      case XCSP3Core::ODIV: sig = ZTDIV; break;
      case XCSP3Core::OMOD: sig = ZTMOD; break;
      case XCSP3Core::OPOW: sig = ZPOW; break;
      case XCSP3Core::ODIST: throw std::runtime_error("unsupported DIST");
      case XCSP3Core::OMIN: sig = ZMIN; break;
      case XCSP3Core::OMAX: sig = ZMAX; break;
      case XCSP3Core::OLT: sig = ZLT; break;
      case XCSP3Core::OLE: sig = ZLEQ; break;
      case XCSP3Core::OGE: sig = ZGEQ; break;
      case XCSP3Core::OGT: sig = ZGT; break;
      case XCSP3Core::ONE: sig = ZNEQ; break;
      case XCSP3Core::OEQ: sig = ZEQ; break;
      case XCSP3Core::OSET: throw std::runtime_error("unsupported set");
      case XCSP3Core::OIN: sig = lala::IN; break;
      case XCSP3Core::ONOTIN: throw std::runtime_error("unsupported notin");
      case XCSP3Core::ONOT: sig = NOT; break;
      case XCSP3Core::OAND: sig = AND; break;
      case XCSP3Core::OOR: sig = OR; break;
      case XCSP3Core::OXOR: sig = XOR; break;
      case XCSP3Core::OIFF: sig = EQUIV; break;
      case XCSP3Core::OIMP: sig = IMPLY; break;
      case XCSP3Core::OIF: sig = ITE; break;
      case XCSP3Core::OCARD: sig = CARD; break;
      case XCSP3Core::OUNION: sig = UNION; break;
      case XCSP3Core::OINTER: sig = INTERSECTION; break;
      case XCSP3Core::ODIFF:
      case XCSP3Core::OSDIFF:
      case XCSP3Core::OHULL:
      case XCSP3Core::ODJOINT:
        throw std::runtime_error("unsupported set operation");
      case XCSP3Core::OSUBSET: sig = SUBSET; break;
      case XCSP3Core::OSUBSEQ: sig = SUBSETEQ; break;
      case XCSP3Core::OSUPSEQ: sig = SUPSETEQ; break;
      case XCSP3Core::OSUPSET: sig = SUPSET; break;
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
    std::vector<Ref> seq;
    seq.reserve(node->parameters.size());
    for(size_t i = 0; i < node->parameters.size(); ++i) {
      seq.push_back(make_formula(node->parameters[i]));
    }
    if(node->type == XCSP3Core::OSQR) {
      seq.push_back(make_z(2)); // we represent `x SQR` by `x POW 2`.
    }
    /** XCSP3 freely mixes Booleans and integers (variables are integers); we insert the conversions `BOOL2INT` and `INT2BOOL` where needed. */
    auto to_int = [&](Ref& g) { if(is_bool(g)) { g = make_unary(BOOL2INT, g); } };
    auto to_bool = [&](Ref& g) { if(!is_bool(g)) { g = make_unary(INT2BOOL, g); } };
    if(is_z_arith(sig) || is_z_comparison(sig)) {
      for(size_t i = 0; i < seq.size(); ++i) { to_int(seq[i]); }
    }
    else if(sig == lala::IN) {
      to_int(seq[0]);
    }
    else if(is_logical(sig)) {
      for(size_t i = 0; i < seq.size(); ++i) { to_bool(seq[i]); }
    }
    else if(sig == ITE && seq.size() == 3) {
      to_bool(seq[0]);
      if(is_bool(seq[1]) != is_bool(seq[2])) {
        to_int(seq[1]);
        to_int(seq[2]);
      }
    }
    return make_nary(sig, seq);
  }

  /** Decomposition of `element` with an index, where `matches[k]` is the property of the list at position `startIndex + k` (e.g., `list[k] = value`).
   * - `index` is a position of the list: `startIndex <= index <= startIndex + n - 1`, with `n` the size of the list.
   * - The property holds at this position: `index = startIndex + k ==> matches[k]`.
   * - With the rank `first` (resp. `last`), `index` is the smallest (resp. largest) such position: `matches[k] ==> index <= startIndex + k` (resp. `>=`).
   * The node `matches[k]` is shared by the two implications. */
  void buildElementWithIndex(XVariable *index, int startIndex, RankType rank, const std::vector<Ref>& matches) {
    Ref idx = to_lala_logical_variable(index);
    int n = static_cast<int>(matches.size());
    constraints.push_back(make_binary(idx, ZGEQ, make_z(startIndex)));
    constraints.push_back(make_binary(idx, ZLEQ, make_z(startIndex + n - 1)));
    for(int k = 0; k < n; ++k) {
      constraints.push_back(make_binary(make_binary(idx, ZEQ, make_z(startIndex + k)), IMPLY, matches[k]));
      if(rank == XCSP3Core::FIRST || rank == XCSP3Core::LAST) {
        constraints.push_back(make_binary(matches[k], IMPLY,
          make_binary(idx, rank == XCSP3Core::FIRST ? ZLEQ : ZGEQ, make_z(startIndex + k))));
      }
    }
  }

  void buildObjective(Sig optimization_kind, ExpressionObjective, std::vector<XVariable *> &list, std::vector<int> &coefs) {
    std::vector<Ref> sequences;
    Ref optVariable = Ref::var(buildAuxVariableInteger());
    for(size_t i = 0; i < list.size(); i++) {
      sequences.push_back(make_binary(make_lvar(list[i]->id), ZMUL, make_z(coefs[i])));
    }
    constraints.push_back(make_binary(optVariable, ZEQ, make_nary(ZADD, sequences)));
    constraints.push_back(make_unary(optimization_kind, optVariable));
  }

  void buildObjective(Sig optimization_kind, ExpressionObjective, std::vector<XVariable *> &list) {
    std::vector<Ref> sequences;
    Ref optVariable = Ref::var(buildAuxVariableInteger());
    for(size_t i = 0; i < list.size(); i++) {
      sequences.push_back(make_lvar(list[i]->id));
    }
    constraints.push_back(make_binary(optVariable, ZEQ, make_nary(ZADD, sequences)));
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
    constraints.push_back(make_binary(Ref::var(lvar), ZLEQ, make_z(maxValue)));
    constraints.push_back(make_binary(Ref::var(lvar), ZGEQ, make_z(minValue)));
  }

  void buildVariableInteger(std::string id, std::vector<int> &values) override {
    if(debug) {
      std::cout << "    var " << id << " : ";
      std::cout << "        ";
      ::displayList(values);
    }
    SymID lvar(id.c_str());
    output.add_var(id.c_str());
    variables.push_back(arena.make_exists(lvar, sort_type(sort_type::Int)));
    // The bounds of the intervals of the domain: l1, u1, l2, u2, ...
    std::vector<Ref> bounds;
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
    Ref set = arena.make_set(battery::span<const Ref>(bounds.data(), bounds.size()));
    constraints.push_back(make_binary(Ref::var(lvar), lala::IN, set));
  }

  void buildConstraintExtension(std::string id, XVariable *variable, std::vector<int> &tuples, bool support, bool hasStar) override {
    if(debug) {
      std::cout << "\n    extension constraint with one variable: " << id << std::endl;
      std::cout << "        " <<(*variable) << " "<< (support ? "support" : "conflict") << " nb tuples: " << tuples.size() << " star: " << hasStar << std::endl;
      std::cout << std::endl;
    }
    lastUnaryTuples = tuples;
    std::vector<Ref> seq;
    // Supports: `x` is equal to one of the values. Conflicts: `x` is different from all of them.
    Sig sig = support ? ZEQ : ZNEQ;
    Sig connective = support ? OR : AND;
    for(size_t i = 0; i < tuples.size(); ++i) {
      if(tuples[i] == INT_MAX && hasStar) {
        // A star matches every value: a table of supports is always satisfied, and a table of conflicts never is.
        if(!support) {
          constraints.push_back(Ref::boolean(false));
        }
        return;
      }
      seq.push_back(make_binary(make_lvar(variable->id), sig, make_z(tuples[i])));
    }
    if(seq.size() == 0) {
      // No support: the constraint is unsatisfiable. No conflict: it is always satisfied.
      if(support) {
        constraints.push_back(Ref::boolean(false));
      }
    }
    else if(seq.size() == 1) {
      constraints.push_back(seq[0]);
    }
    else {
      constraints.push_back(make_nary(connective, seq));
    }
  }

  void buildConstraintExtension(std::string id, std::vector<XVariable *> list, std::vector<std::vector<int>> &tuples, bool support, bool hasStar) override {
    if(debug) {
      std::cout << "\n    extension constraint : " << id << std::endl;
      std::cout << "        " << (support ? "support" : "conflict") << " arity: " << list.size() << " nb tuples: " << tuples.size() << " star: " << hasStar << std::endl;
      std::cout << "        ";
      ::displayList(list);
    }
    lastTuples = tuples;
    if(tuples.size() == 0) {
      // No support: the constraint is unsatisfiable. No conflict: it is always satisfied.
      if(support) {
        constraints.push_back(Ref::boolean(false));
      }
      return;
    }
    Sig sig = support ? ZEQ : ZNEQ;
    if(table_decomposition == TableDecomposition::ELEMENTS && support) {
      size_t numVars = tuples[0].size();
      Ref auxVar = Ref::var(buildAuxVariableInteger(tuples.size() - 1));
      for(size_t i = 0; i < numVars; ++i) {
        for(size_t j = 0; j < tuples.size(); ++j) {
          // index = j ==> varName = value
          if(!hasStar || tuples[j][i] != INT_MAX) {
            constraints.push_back(make_binary(
              make_binary(auxVar, ZEQ, make_z(j)),
              IMPLY,
              make_binary(to_lala_logical_variable(list[i]), ZEQ, make_z(tuples[j][i]))));
          }
        }
      }
    }
    else if(table_decomposition == TableDecomposition::TABLE_PREDICATE) {
      std::vector<Ref> t_seq;
      t_seq.push_back(make_z(tuples.size()));
      t_seq.push_back(make_z(list.size()));
      for(size_t i = 0; i < tuples.size(); ++i) {
        for(size_t j = 0; j < tuples[i].size(); ++j) {
          if(hasStar && tuples[i][j] == INT_MAX) {
            t_seq.push_back(Ref::var(SymID("*")));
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
      Sig internal_sig = support ? AND : OR;
      Sig external_sig = support ? OR : AND;
      std::vector<Ref> external_seq;
      for(size_t i = 0; i < tuples.size(); ++i) {
        std::vector<Ref> internal_seq;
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
        make_binary(make_lvar(x->id), ZSUB, make_lvar(y->id)),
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
      ::displayList(list);
      std::cout << "        start: " << start << std::endl;
      std::cout << "        final: ";
      ::displayList(final, ",");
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
      ::displayList(list);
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
      ::displayList(list);
    }
    // As in `XCSP3_turbo_callbacks`, the list is assumed to be non-empty.
    for(size_t i = 0; i < list.size() - 1; ++i) {
      for(size_t j = i+1; j < list.size(); ++j) {
        constraints.push_back(make_binary(make_lvar(list[i]->id), ZNEQ, make_lvar(list[j]->id)));
      }
    }
  }

  void buildConstraintAlldifferentExcept(std::string id, std::vector<XVariable *> &list, std::vector<int> &except) override {
    if(debug) {
      std::cout << "\n    allDiff constraint with exceptions" << id << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        Exceptions:";
      ::displayList(except);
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
        ::displayList(lists[i]);
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAlldifferentMatrix(std::string id, std::vector<std::vector<XVariable *>> &matrix) override {
    if(debug) {
      std::cout << "\n    allDiff matrix constraint" << id << std::endl;
      for(unsigned int i = 0; i < matrix.size(); i++) {
        std::cout << "        ";
        ::displayList(matrix[i]);
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAllEqual(std::string id, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout << "\n    allEqual constraint" << id << std::endl;
      std::cout << "        ";
      ::displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNotAllEqual(std::string id, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout << "\n    not allEqual constraint" << id << std::endl;
      std::cout << "        ";
      ::displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintOrdered(std::string, std::vector<XVariable *> &list, OrderType order) override {
    if(debug) {
      std::cout << "\n    ordered constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list, order_separator(order));
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintOrdered(std::string, std::vector<XVariable *> &list, std::vector<int> &lengths, OrderType order) override {
    if(debug) {
      std::cout << "\n    ordered constraint with lengths" << std::endl;
      std::cout << "        ";
      ::displayList(lengths); std::cout << "      ";
      ::displayList(list, order_separator(order));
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
        ::displayList(lists[i], " ");
      }
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintLexMatrix(std::string, std::vector<std::vector<XVariable *>> &matrix, OrderType order) override {
    if(debug) {
      std::cout << "\n    lex matrix constraint   matrix  " << std::endl;
      for(unsigned int i = 0; i < (matrix.size() < 4 ? matrix.size() : 3); i++) {
        std::cout << "        ";
        ::displayList(matrix[i]);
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
    Sig sig = to_lala_operator(cond.op);
    Ref right = to_lala_formula(cond);
    std::vector<Ref> seq;
    for(size_t i = 0; i < list.size(); i++) {
      seq.push_back(make_binary(to_lala_logical_variable(list[i]), ZMUL, make_z(coeffs[i])));
    }
    Ref add = make_nary(ZADD, seq);
    constraints.push_back(make_binary(add, sig, right));
  }

  void buildConstraintSum(std::string, std::vector<XVariable *> &list, XCondition &cond) override {
    if(debug) {
      std::cout << "\n        unweighted sum constraint:";
      std::cout << "        ";
      ::displayList(list, "+");
      std::cout << cond << std::endl;
    }
    Sig sig = to_lala_operator(cond.op);
    Ref right = to_lala_formula(cond);
    std::vector<Ref> seq;
    for(auto var : list) {
      seq.push_back(to_lala_logical_variable(var));
    }
    Ref add = make_nary(ZADD, seq);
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
    Sig sig = to_lala_operator(cond.op);
    Ref right = to_lala_formula(cond);
    std::vector<Ref> seq;
    for(size_t i = 0; i < list.size(); i++) {
      seq.push_back(make_binary(to_lala_logical_variable(list[i]), ZMUL, to_lala_logical_variable(coeffs[i])));
    }
    Ref add = make_nary(ZADD, seq);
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
      ::displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAtLeast(std::string, std::vector<XVariable *> &list, int value, int k) override {
    if(debug) {
      std::cout << "\n    Atleast constraint: val=" << value << " k=" << k << std::endl;
      std::cout << "        ";
      ::displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintExactlyK(std::string, std::vector<XVariable *> &list, int value, int k) override {
    if(debug) {
      std::cout << "\n    Exactly constraint: val=" << value << " k=" << k << std::endl;
      std::cout << "        ";
      ::displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintAmong(std::string, std::vector<XVariable *> &list, std::vector<int> &values, int k) override {
    if(debug) {
      std::cout << "\n    Among constraint: k=" << k << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintExactlyVariable(std::string, std::vector<XVariable *> &list, int value, XVariable *x) override {
    if(debug) {
      std::cout << "\n    Exactly Variable constraint: val=" << value << " variable=" << *x << std::endl;
      std::cout << "        ";
      ::displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCount(std::string, std::vector<XVariable *> &list, std::vector<int> &values, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    count constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values: ";
      std::cout << "        ";
      ::displayList(values);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCount(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> &values, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    count constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values: ";
      ::displayList(values);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNValues(std::string, std::vector<XVariable *> &list, std::vector<int> &except, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    NValues with exceptions constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        exceptions: ";
      ::displayList(except);
      std::cout << "        condition:" << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNValues(std::string, std::vector<XVariable *> &list, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    NValues  constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        condition:" << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<int> values, std::vector<int> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (int values, int occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
      std::cout << "        occurs:";
      ::displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<int> values, std::vector<XVariable *> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (int values, var occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
      std::cout << "        occurs:";
      ::displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<int> values, std::vector<XInterval> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (int values, interval occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
      std::cout << "        occurs:";
      ::displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> values, std::vector<int> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (var values, int occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
      std::cout << "        occurs:";
      ::displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> values, std::vector<XVariable *> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (var values, var occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
      std::cout << "        occurs:";
      ::displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCardinality(std::string, std::vector<XVariable *> &list, std::vector<XVariable *> values, std::vector<XInterval> &occurs, bool closed) override {
    if(debug) {
      std::cout << "\n    Cardinality constraint (var values, interval occurs)  constraint closed: " << closed << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
      std::cout << "        occurs:";
      ::displayList(occurs);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMinimum(std::string, std::vector<XVariable *> &list, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    minimum  constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMinimum(std::string, std::vector<XVariable *> &list, XVariable *index, int startIndex, RankType, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    arg_minimum  constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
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
      ::displayList(list);
      std::cout << "        condition: " << xc << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintMaximum(std::string, std::vector<XVariable *> &list, XVariable *index, int startIndex, RankType, XCondition &xc) override {
    if(debug) {
      std::cout << "\n    arg_maximum  constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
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
      ::displayList(list);
      std::cout << "        value: " << value << std::endl;
    }
    Ref v = make_z(value);
    std::vector<Ref> seq;
    for(auto& variable : list) {
      seq.push_back(make_binary(to_lala_logical_variable(variable), ZEQ, v));
    }
    constraints.push_back(make_nary(OR, seq));
  }

  void buildConstraintElement(std::string, std::vector<XVariable *> &list, XVariable *value) override {
    if(debug) {
      std::cout << "\n    element variable constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        value: " << *value << std::endl;
    }
    Ref v = to_lala_logical_variable(value);
    std::vector<Ref> seq;
    for(auto& variable : list) {
      seq.push_back(make_binary(to_lala_logical_variable(variable), ZEQ, v));
    }
    constraints.push_back(make_nary(OR, seq));
  }

  // `list[index - startIndex] op k`, where `(op, k)` is the condition.
  void buildConstraintElement(std::string, std::vector<XVariable *> &list, XVariable *index, int startIndex, XCondition &xc) override {
    if(index == nullptr) {
      throw std::runtime_error("constraint unsupported (element with a condition and without index)");
    }
    std::vector<Ref> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      // The right operand is built before the operator, as the arguments of `TFormula::make_binary` in `XCSP3_turbo_callbacks` (when both throw, it gives the same error).
      Ref right = to_lala_formula(xc);
      Sig sig = to_lala_operator(xc.op);
      matches.push_back(make_binary(to_lala_logical_variable(list[i]), sig, right));
    }
    buildElementWithIndex(index, startIndex, XCSP3Core::ANY, matches);
  }

  void buildConstraintElement(std::string, std::vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, int value) override {
    if(debug) {
      std::cout << "\n    element constant (with index) constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        value: " << value << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        index : " << *index << std::endl;
    }
    std::vector<Ref> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      matches.push_back(make_binary(to_lala_logical_variable(list[i]), ZEQ, make_z(value)));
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
    Ref r = to_lala_logical_variable(rowIndex);
    Ref c = to_lala_logical_variable(colIndex);
    // The indices are positions of the matrix.
    constraints.push_back(make_binary(r, ZGEQ, make_z(startRowIndex)));
    constraints.push_back(make_binary(r, ZLEQ, make_z(startRowIndex + rows - 1)));
    constraints.push_back(make_binary(c, ZGEQ, make_z(startColIndex)));
    constraints.push_back(make_binary(c, ZLEQ, make_z(startColIndex + cols - 1)));
    for(int i = 0; i < rows; ++i) {
      for(int j = 0; j < cols; ++j) {
        // rowIndex = startRowIndex + i /\ colIndex = startColIndex + j ==> value = matrix[i][j]
        Ref at = make_binary(
          make_binary(r, ZEQ, make_z(startRowIndex + i)),
          AND,
          make_binary(c, ZEQ, make_z(startColIndex + j)));
        constraints.push_back(make_binary(
          at,
          IMPLY,
          make_binary(make_z(matrix[i][j]), ZEQ, to_lala_logical_variable(value))));
      }
    }
  }

  void buildConstraintElement(std::string, std::vector<XVariable *> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) override {
    if(debug) {
      std::cout << "\n    element variable (with index) constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        value: " << *value << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        index : " << *index << std::endl;
    }
    std::vector<Ref> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      matches.push_back(make_binary(to_lala_logical_variable(list[i]), ZEQ, to_lala_logical_variable(value)));
    }
    buildElementWithIndex(index, startIndex, rank, matches);
  }

  void buildConstraintElement(std::string, std::vector<int> &list, int startIndex, XVariable *index, RankType rank, XVariable *value) override {
    if(debug) {
      std::cout << "\n    element variable with list of integers (with index) constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        value: " << *value << std::endl;
      std::cout << "        Start index : " << startIndex << std::endl;
      std::cout << "        index : " << *index << std::endl;
    }
    std::vector<Ref> matches;
    for(size_t i = 0; i < list.size(); ++i) {
      matches.push_back(make_binary(make_z(list[i]), ZEQ, to_lala_logical_variable(value)));
    }
    buildElementWithIndex(index, startIndex, rank, matches);
  }

  void buildConstraintChannel(std::string, std::vector<XVariable *> &list, int startIndex) override {
    if(debug) {
      std::cout << "\n    channel constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        Start index : " << startIndex << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintChannel(std::string, std::vector<XVariable *> &list1, int, std::vector<XVariable *> &list2, int) override {
    if(debug) {
      std::cout << "\n    channel constraint" << std::endl;
      std::cout << "        list1 ";
      ::displayList(list1);
      std::cout << "        list2 ";
      ::displayList(list2);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintChannel(std::string, std::vector<XVariable *> &list, int, XVariable *value) override {
    if(debug) {
      std::cout << "\n    channel constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        value: " << *value << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintStretch(std::string, std::vector<XVariable *> &list, std::vector<int> &values, std::vector<XInterval> &widths) override {
    if(debug) {
      std::cout << "\n    stretch constraint" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values :";
      ::displayList(values);
      std::cout << "        widths:";
      ::displayList(widths);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintStretch(std::string, std::vector<XVariable *> &list, std::vector<int> &values, std::vector<XInterval> &widths, std::vector<std::vector<int>> &patterns) override {
    if(debug) {
      std::cout << "\n    stretch constraint (with patterns)" << std::endl;
      std::cout << "        ";
      ::displayList(list);
      std::cout << "        values :";
      ::displayList(values);
      std::cout << "        widths:";
      ::displayList(widths);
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
      ::displayList(origins);
      std::cout << "        lengths";
      ::displayList(lengths);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNoOverlap(std::string, std::vector<XVariable *> &origins, std::vector<XVariable *> &lengths, bool) override {
    if(debug) {
      std::cout << "\n    nooverlap constraint" << std::endl;
      std::cout << "        origins:";
      ::displayList(origins);
      std::cout << "        lengths";
      ::displayList(lengths);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintNoOverlap(std::string, std::vector<std::vector<XVariable *>> &origins, std::vector<std::vector<int>> &lengths, bool) override {
    if(debug) {
      std::cout << "\n    kdim (int lengths) nooverlap constraint" << std::endl;
      std::cout << "origins: " << std::endl;
      for(unsigned int i = 0; i < origins.size(); i++) {
        std::cout << "        ";
        ::displayList(origins[i]);
      }
      std::cout << "lengths: " << std::endl;
      for(unsigned int i = 0; i < origins.size(); i++) {
        std::cout << "        ";
        ::displayList(lengths[i]);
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
        ::displayList(origins[i]);
      }
      std::cout << "lengths: " << std::endl;
      for(unsigned int i = 0; i < origins.size(); i++) {
        std::cout << "        ";
        ::displayList(lengths[i]);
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
      std::vector<Ref> sum;
      sum.push_back(make_z(heights[j]));
      for(size_t i = 0; i < origins.size(); i++) {
        if(i == j || lengths[i] == 0) {
          continue;
        }
        // b_ij <=> s_i <= s_j < s_i + l_i
        Ref left = make_binary(to_lala_logical_variable(origins[i]), ZLEQ, to_lala_logical_variable(origins[j]));
        Ref right = make_binary(to_lala_logical_variable(origins[j]), ZLT, make_binary(to_lala_logical_variable(origins[i]), ZADD, make_z(lengths[i])));
        Ref bij = Ref::var(buildAuxVariableBoolean());
        constraints.push_back(make_binary(bij, EQUIV, make_binary(left, AND, right)));
        sum.push_back(make_binary(make_z(heights[i]), ZMUL, make_unary(BOOL2INT, bij)));
      }
      Ref load = make_nary(ZADD, sum);
      constraints.push_back(make_binary(load, to_lala_operator(xc.op), to_lala_formula(xc)));
    }
  }

  void buildConstraintInstantiation(std::string, std::vector<XVariable *> &list, std::vector<int> &values) override {
    if(debug) {
      std::cout << "\n    instantiation constraint" << std::endl;
      std::cout << "        list:";
      ::displayList(list);
      std::cout << "        values:";
      ::displayList(values);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintClause(std::string, std::vector<XVariable *> &positive, std::vector<XVariable *> &negative) override {
    if(debug) {
      std::cout << "\n    Clause constraint" << std::endl;
      std::cout << "        positive lits size:" << positive.size() <<" ";
      ::displayList(positive);
      std::cout << "        negative lits size:" << negative.size() <<" ";
      ::displayList(negative);
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCircuit(std::string, std::vector<XVariable *> &list, int startIndex) override {
    if(debug) {
      std::cout << "\n    circuit constraint" << std::endl;
      std::cout << "        list:";
      ::displayList(list);
      std::cout << "        startIndex:" << startIndex << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCircuit(std::string, std::vector<XVariable *> &list, int startIndex, int size) override {
    if(debug) {
      std::cout << "\n    circuit constraint" << std::endl;
      std::cout << "        list:";
      ::displayList(list);
      std::cout << "        startIndex:" << startIndex << std::endl;
      std::cout << "        size: " << size << std::endl;
    }
    throw std::runtime_error("constraint unsupported");
  }

  void buildConstraintCircuit(std::string, std::vector<XVariable *> &list, int startIndex, XVariable *size) override {
    if(debug) {
      std::cout << "\n    circuit constraint" << std::endl;
      std::cout << "        list:";
      ::displayList(list);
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
    constraints.push_back(make_unary(lala::MINIMIZE, make_lvar(x->id)));
  }

  void buildObjectiveMaximizeVariable(XVariable *x) override {
    if(debug) {
      std::cout << "\n    objective: maximize variable " << x << std::endl;
    }
    constraints.push_back(make_unary(lala::MAXIMIZE, make_lvar(x->id)));
  }

  void buildObjectiveMinimize(ExpressionObjective type, std::vector<XVariable *> &list, std::vector<int> &coefs) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      ::displayList(list);
      ::displayList(coefs);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("minimization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(lala::MINIMIZE, type, list, coefs);
  }

  void buildObjectiveMaximize(ExpressionObjective type, std::vector<XVariable *> &list, std::vector<int> &coefs) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      ::displayList(list);
      ::displayList(coefs);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("maximization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(lala::MAXIMIZE, type, list, coefs);
  }

  void buildObjectiveMinimize(ExpressionObjective type, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      ::displayList(list);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("minimization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(lala::MINIMIZE, type, list);
  }

  void buildObjectiveMaximize(ExpressionObjective type, std::vector<XVariable *> &list) override {
    if(debug) {
      std::cout<<"objective of type " << type << " " << std::endl;
      ::displayList(list);
    }
    if(type != XCSP3Core::SUM_O) {
      throw std::runtime_error("maximization of type " + std::to_string(type) + " unsupported");
    }
    buildObjective(lala::MAXIMIZE, type, list);
  }

  void buildAnnotationDecision(std::vector<XVariable*> &list) override {
    if(debug) {
      std::cout << "       decision variables" << std::endl<< "       ";
      ::displayList(list);
    }
    throw std::runtime_error("constraint unsupported");
  }
};

} // namespace impl

/** Parse the XCSP3 instance `filename` into `arena`: the conjuncts of the formula are added to the roots of `arena`, and the variables of the instance are registered in `output`.
 * The formula is the same as the one of `parse_xcsp3(filename, output, d)` (the `TFormula` version).
 * As in the `TFormula` version, an unreadable file or an unsupported constraint throws a `std::runtime_error`; the roots of `arena` are then unchanged (but nodes may have been added to it).
 * \return `true` when the formula is built (the `TFormula` version never returns a null pointer: its failures are the exceptions above). */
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
