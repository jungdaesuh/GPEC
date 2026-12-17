# Bound either component of the rank-one update on a normalized box.
# The imaginary component is the same identity after exchanging c,d and negating y.
@rnd = float<ieee_64, ne>;
ideal = a + c*x - d*y;
fused = rnd(rnd(a+c*x) - rnd(d*y));
split = rnd(rnd(a+rnd(c*x)) - rnd(d*y));
{ a in [-1,1] /\ c in [-1,1] /\ d in [-1,1] /\ x in [-1,1] /\ y in [-1,1] ->
  |fused - ideal| <= 1b-49 /\ |split - ideal| <= 1b-49 }
