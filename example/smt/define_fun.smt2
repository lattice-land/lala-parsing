; `define-fun`: the functions are expanded where they are applied, with their parameters replaced by the arguments.
(set-logic QF_LIRA)
(declare-const n Int)
(declare-const x Real)

; The parameters have their declared sorts in the body.
(define-fun inc ((a Int)) Int (+ a 1))
(define-fun below ((a Real) (b Real)) Bool (<= a b))
; The numerals of a body of sort Real are real numbers.
(define-fun one () Real 1)
; A `let` in the body.
(define-fun small ((a Int)) Bool (let ((b (+ a 1))) (<= b 0)))

; zeq(zadd(n, 1), n)
(assert (= (inc n) n))
; The numerals passed to a real parameter are real numbers: rleq(x, 2.0)
(assert (below x 2))
; A function without parameters is its body: rleq(1.0, x)
(assert (<= one x))
; zleq(zadd(n, 1), 0)
(assert (small n))
(check-sat)
(exit)
