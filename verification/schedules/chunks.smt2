; Row j belongs to the unique chunk i whose floor bounds straddle j.
; m = number of rows for this phase, including the antipodal half-pass.
(set-logic QF_LIA)
(declare-const m Int)
(declare-const j Int)
(assert (and (<= 1 j) (<= j m) (<= m 2147483647)))
