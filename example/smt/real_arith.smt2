; Real arithmetic: the operations and comparisons use the real symbols (RADD, RLEQ, ...), printed with a dot (`+.`, `≤.`).
; Numerals such as `1` are integers, but they take the sort of the terms they are combined with,
; as in the SMT-LIB logics of real arithmetic: here they become real constants.
(set-logic QF_LRA)
(declare-const x Real)
(declare-const y Real)

; rleq(radd(x, 1.0), 2.5)
(assert (<= (+ x 1) 2.5))
; Negative constants are written with a unary minus: rgeq(x, -1.0), rgeq(y, -0.5)
(assert (>= x (- 1)))
(assert (>= y (- 0.5)))
; `/` is the real division RDIV, its integer operands are converted: req(rdiv(x, 3.0), y)
(assert (= (/ x 3) y))
; Exponents: rleq(x, 1000.0), rgeq(y, [0.01499..0.015]) (1.5E-2 is not a floating-point number)
(assert (<= x 1e3))
(assert (>= y 1.5E-2))
; A decimal that is not a floating-point number is the smallest interval containing it: rneq(x, [0.0999..0.1000])
(assert (distinct x 0.1))
; N-ary subtraction and multiplication: rlt(rsub(rsub(x, y), 1.0), rmul(2.0, x, y))
(assert (< (- x y 1) (* 2 x y)))
; Arithmetic built only from numerals is converted as well: rleq(radd(1.0, 2.0), x)
(assert (<= (+ 1 2) x))
; A numeral larger than 2^53 is the smallest interval of floating-point numbers containing it:
; rleq(x, [9007199254740992..9007199254740994])
(assert (<= x 9007199254740993))
(check-sat)
(exit)
