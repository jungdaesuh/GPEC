---------------------------- MODULE Vacuum ----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Rows, Chunks, Overlap
ASSUME /\ Rows >= 5 /\ Chunks \in 1..Rows
\* Self-block in Kernel2D.jl. Count pair contributions separately from
\* singular stencils. One singular event represents all quadrature taps
\* for a row. "reduce" is the serial fold of the private diagonal buffers.
VARIABLES phase, pending, hits, singular
vars == <<phase, pending, hits, singular>>
Half == Rows \div 2
Regular == (Rows - 1) \div 2
Cells == (1..Rows) \X (1..Rows)
Distance(p) == LET d == (p[1]+Rows-p[2]) % Rows IN IF d <= Half THEN d ELSE Rows-d
N == IF phase = "regular" THEN Rows ELSE Half
T == IF Chunks < N THEN Chunks ELSE N
RowSet(c) == (1 + (((c-1)*N) \div T) - (IF Overlap /\ c = 2 THEN 1 ELSE 0))..((c*N) \div T)
Distances == IF phase = "regular" THEN 2..Regular ELSE {Half}
Orders(c) == {<<j, 1+((j+d-1) % Rows)>> : j \in RowSet(c), d \in Distances}
Writes(c) == Orders(c) \cup {<<p[2],p[1]>> : p \in Orders(c)}
Stencil(j) == {<<j,1+((j+Rows-3+d) % Rows)>> : d \in 0..4}
Init == /\ phase = "regular" /\ pending = 1..Chunks
        /\ hits = [p \in Cells |-> 0] /\ singular = [p \in Cells |-> 0]
Chunk == /\ phase \in {"regular","half"} /\ \E c \in pending:
             /\ pending' = pending \ {c}
             /\ hits' = [p \in Cells |-> hits[p] + (IF p \in Writes(c) THEN 1 ELSE 0)]
             /\ UNCHANGED <<phase, singular>>
Barrier == /\ pending = {} /\ phase \in {"regular","half"}
           /\ IF phase = "regular" /\ Rows % 2 = 0
                 THEN /\ phase' = "half" /\ pending' = 1..(IF Chunks < Half THEN Chunks ELSE Half)
                 ELSE /\ phase' = "reduce" /\ pending' = {}
           /\ UNCHANGED <<hits, singular>>
Reduce == /\ phase = "reduce" /\ phase' = "singular"
          /\ pending' = 1..Rows /\ UNCHANGED <<hits, singular>>
Row == /\ phase = "singular" /\ \E j \in pending :
          /\ pending' = pending \ {j}
          /\ singular' = [p \in Cells |-> singular[p] + (IF p \in Stencil(j) THEN 1 ELSE 0)]
          /\ UNCHANGED <<phase, hits>>
Done == phase = "singular" /\ pending = {}
Next == Chunk \/ Barrier \/ Reduce \/ Row \/ (Done /\ UNCHANGED vars)
Ownership == \A p \in Cells : hits[p] <= 1 /\ singular[p] <= 1
Coverage == \A p \in Cells :
    /\ phase \in {"reduce","singular"} => hits[p] = (IF Distance(p) >= 2 THEN 1 ELSE 0)
    /\ singular[p] = (IF phase = "singular" /\ p[1] \notin pending /\ Distance(p) <= 2 THEN 1 ELSE 0)
WithinChunk == phase \in {"regular","half"} => \A c \in pending :
   Cardinality(Writes(c)) = 2 * Cardinality(RowSet(c)) * Cardinality(Distances)
Spec == Init /\ [][Next]_vars /\ WF_vars(Chunk) /\ WF_vars(Barrier) /\ WF_vars(Reduce) /\ WF_vars(Row)
Finished == <>Done
======================================================================
