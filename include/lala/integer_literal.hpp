// Copyright 2026 Pierre Talbot

#ifndef LALA_PARSING_INTEGER_LITERAL_HPP
#define LALA_PARSING_INTEGER_LITERAL_HPP

#include <charconv>
#include <string_view>
#include <system_error>
#include "battery/utility.hpp"
#include "lala/logic/ast.hpp"

namespace lala {

namespace impl {

/** `logic_int` has no infinity: its smallest and largest values stand for minus and plus infinity. */
inline constexpr logic_int minus_infinity = battery::limits<logic_int>::neg_inf();
inline constexpr logic_int plus_infinity = battery::limits<logic_int>::inf();

inline constexpr bool is_infinite(logic_int k) {
  return k == minus_infinity || k == plus_infinity;
}

/** Read the integer `[+-]?[0-9]+` in `k`.
 * An integer that is not representable by a finite `logic_int` is mapped to the infinity of the same sign.
 * \return `false` if `token` is not an integer. */
inline bool parse_integer(std::string_view token, logic_int& k) {
  bool negative = token.starts_with('-');
  if(token.starts_with('+')) { // not accepted by `from_chars`.
    token.remove_prefix(1);
    if(token.starts_with('-')) { return false; }
  }
  auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), k);
  if(error == std::errc::invalid_argument || end != token.data() + token.size()) {
    return false;
  }
  if(error == std::errc::result_out_of_range) {
    k = negative ? minus_infinity : plus_infinity;
  }
  return true;
}

} // namespace impl
} // namespace lala

#endif
