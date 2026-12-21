; Rejected by the parser: `inc` expects one argument but gets two.
(declare-const n Int)
(define-fun inc ((a Int)) Int (+ a 1))
(assert (= (inc n n) n))
