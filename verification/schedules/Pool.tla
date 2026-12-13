---------------------------- MODULE Pool ----------------------------
EXTENDS Naturals
CONSTANT ErroneousFailedReturn
VARIABLES phase, lease, want, loc, failed
vars == <<phase, lease, want, loc, failed>>
Workers == {"w1", "w2"}
Keys == 1..2
Buffers == Keys \X (1..2)
None == <<0,0>>
Cached(k) == {b \in Buffers : loc[b] = "pool" /\ b[1] = k}
\* Two workers and two identities per key fit below the real retention cap.
\* This model permits either cached item to be checked out. Lock-held
\* pop, push and reset are atomic. Success allows reuse (no promise of
\* zero-filled values). A failed lease must never be returned to a caller.
Init == /\ phase = [w \in Workers |-> "idle"]
        /\ lease = [w \in Workers |-> None]
        /\ want = [w \in Workers |-> 0]
        /\ loc = [b \in Buffers |-> "free"]
        /\ failed = {}
Checkout(w) ==
    /\ phase[w] = "idle"
    /\ \E k \in Keys, b \in Buffers :
        /\ b[1] = k
        /\ IF Cached(k) = {} THEN loc[b] = "free" ELSE loc[b] = "pool"
        /\ phase' = [phase EXCEPT ![w] = "leased"]
        /\ lease' = [lease EXCEPT ![w] = b]
        /\ want' = [want EXCEPT ![w] = k]
        /\ loc' = [loc EXCEPT ![b] = w]
        /\ UNCHANGED failed
Use(w) ==
    /\ phase[w] = "leased"
    /\ \E outcome \in {"ok", "fail", "discard"} :
        /\ phase' = [phase EXCEPT ![w] = outcome]
        /\ failed' = IF outcome = "fail" THEN failed \cup {lease[w]} ELSE failed
    /\ UNCHANGED <<lease, want, loc>>
\* discard covers oversized or cancelled work. A freed identity stands
\* for a fresh allocation at its next checkout.
Release(w) ==
    /\ phase[w] \in {"ok", "fail", "discard"}
    /\ LET keep == phase[w] = "ok" \/ (ErroneousFailedReturn /\ phase[w] = "fail")
       IN /\ loc' = [loc EXCEPT ![lease[w]] = IF keep THEN "pool" ELSE "free"]
          /\ failed' = IF keep THEN failed ELSE failed \ {lease[w]}
    /\ phase' = [phase EXCEPT ![w] = "idle"]
    /\ lease' = [lease EXCEPT ![w] = None]
    /\ want' = [want EXCEPT ![w] = 0]
Reset ==
    /\ loc' = [b \in Buffers |-> IF loc[b] = "pool" THEN "free" ELSE loc[b]]
    /\ failed' = {b \in failed : loc[b] # "pool"}
    /\ UNCHANGED <<phase, lease, want>>
Next == (\E w \in Workers : Checkout(w) \/ Use(w) \/ Release(w)) \/ Reset
Spec == Init /\ [][Next]_vars /\ \A w \in Workers : WF_vars(Use(w)) /\ WF_vars(Release(w))
NoAlias == \A u,v \in Workers : u # v => (lease[u] = None \/ lease[u] # lease[v])
Consistent == \A w \in Workers :
    /\ (phase[w] = "idle") <=> (lease[w] = None)
    /\ \A b \in Buffers : (loc[b] = w) <=> (lease[w] = b)
    /\ lease[w] # None => lease[w][1] = want[w]
NoFailedReuse == \A w \in Workers : phase[w] = "leased" => lease[w] \notin failed
Returns == \A w \in Workers : (phase[w] = "leased") ~> (phase[w] = "idle")
======================================================================
