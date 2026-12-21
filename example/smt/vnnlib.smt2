; A VNN-LIB property, to parse with `--ignore-declarations`: the variables are declared by the ONNX file of the network,
; so the declarations below only give their sorts, and are not part of the formula.
; The formula is the conjunction of the assertions only.

; Inputs of the network.
(declare-const X_0 Real)
(declare-const X_1 Real)
; Outputs of the network.
(declare-const Y_0 Real)
(declare-const Y_1 Real)
; An integer variable: its constraints use the integer symbols, even if its declaration is ignored.
(declare-const N Int)

; Input region; the numerals are real numbers: rleq(X_0, 1.0), rgeq(X_0, -1.0), ...
(assert (<= X_0 1))
(assert (>= X_0 (- 1)))
(assert (<= X_1 0.5))
(assert (>= X_1 (- 0.5)))
; Unsafe outputs: Y_0 is not the largest output.
(assert (or (and (>= Y_1 Y_0))
            (and (<= (- Y_0 Y_1) 0.01))))
; zleq(N, 3)
(assert (<= N 3))
