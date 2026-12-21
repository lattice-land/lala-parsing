; Parsed, but rejected by the well-formedness check: SMT-LIB has no implicit conversion from Int to Real,
; so an integer variable cannot be compared to a decimal.
(declare-const n Int)
(assert (<= n 1.5))
