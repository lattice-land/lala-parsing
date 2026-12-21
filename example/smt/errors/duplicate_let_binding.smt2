; Rejected by the parser: `z` is bound twice by the same `let`.
(declare-const x Int)
(assert (let ((z 1) (z 2)) (<= z x)))
