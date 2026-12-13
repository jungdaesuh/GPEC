import Lean

/-!
# Finite-index masked column pivot equivalence

This file isolates the algebraic core of `transform_u!` in
`src/ForceFreeStates/EulerLagrange.jl` (the `fixfac` rank-one sweep, lines
1675-1749).  It proves that the masked, in-place column updates compute the
same matrix as right multiplication by the independent rank-one matrix
`I + e_k rᵀ`, for a finite index `Fin n`.

Scope and exact limits:
* Scalars are an abstract commutative semiring (`PivotScalar`) instantiated at
  `Nat` and `Int`; no floating-point, BLAS, conjugation, or platform arithmetic
  is modeled.  The Julia code uses `ComplexF64`; the same algebraic identity
  holds for any commutative semiring (including complex values once their
  instance is supplied), but that runtime instance is not proved here.
* `fsum` is the finite sum over `Fin n`, in index order `0, successor, ...`.
  Commutativity makes the value independent of that order.
* The sweep is modeled for one pivot row: `k` is the pivot (masked) column and
  `js` is the `Nodup` list of still-active columns.  A column outside `js`
  represents a previously masked column and is proved unchanged.
* The ideal-crossing `zeroed_idx` step is modeled by `zeroCol`; the empty
  fixup/fold step is `applyUpdates_nil`.  Composition across whole fixups
  (`G_ifix · … · G_last`), thread scheduling, and `ComplexF64` rounding are
  outside this model and therefore not claimed.
-/

namespace GpecVerification.Multimode

/-- The scalar laws used by the rank-one update.  This is a commutative
semiring interface (core Lean has no `Semiring` class available here). -/
class PivotScalar (R : Type) extends Add R, Mul R, Zero R, One R where
  add_assoc : ∀ a b c : R, a + b + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  add_zero : ∀ a : R, a + 0 = a
  zero_add : ∀ a : R, 0 + a = a
  mul_assoc : ∀ a b c : R, a * b * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  mul_one : ∀ a : R, a * 1 = a
  one_mul : ∀ a : R, 1 * a = a
  zero_mul : ∀ a : R, 0 * a = 0
  mul_zero : ∀ a : R, a * 0 = 0
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  right_distrib : ∀ a b c : R, (a + b) * c = a * c + b * c

instance : PivotScalar Nat where
  add_assoc := by intros; omega
  add_comm := by intros; omega
  add_zero := by intros; omega
  zero_add := by intros; omega
  mul_assoc := by intros; rw [Nat.mul_assoc]
  mul_comm := by intros; rw [Nat.mul_comm]
  mul_one := by intros; rw [Nat.mul_one]
  one_mul := by intros; rw [Nat.one_mul]
  zero_mul := by intros; rw [Nat.zero_mul]
  mul_zero := by intros; rw [Nat.mul_zero]
  left_distrib := by intros; rw [Nat.mul_add]
  right_distrib := by intros; rw [Nat.add_mul]

instance : PivotScalar Int where
  add_assoc := by intros; omega
  add_comm := by intros; omega
  add_zero := by intros; omega
  zero_add := by intros; omega
  mul_assoc := by intros; rw [Int.mul_assoc]
  mul_comm := by intros; rw [Int.mul_comm]
  mul_one := by intros; rw [Int.mul_one]
  one_mul := by intros; rw [Int.one_mul]
  zero_mul := by intros; rw [Int.zero_mul]
  mul_zero := by intros; rw [Int.mul_zero]
  left_distrib := by intros; rw [Int.mul_add]
  right_distrib := by intros; rw [Int.add_mul]

variable {R : Type} [PivotScalar R]

theorem add_left_comm (a b c : R) : a + (b + c) = b + (a + c) := by
  rw [← PivotScalar.add_assoc, PivotScalar.add_comm a b, PivotScalar.add_assoc]

/-! ## Finite sums and the independent rank-one product -/

/-- Finite sum over `Fin n`, unfolded from the last index: `f 0 + Σ f ∘ succ`.
The index order is immaterial under `add_comm`; it mirrors the inner index of
the dense product in `transform_u!`. -/
def fsum : {n : Nat} → (Fin n → R) → R
  | 0, _ => 0
  | _n + 1, f => f 0 + fsum (fun i => f i.succ)

theorem fsum_zero (n : Nat) : fsum (fun _ : Fin n => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [fsum]
      change (0 : R) + fsum (fun _ : Fin n => 0) = 0
      rw [ih, PivotScalar.add_zero]

theorem fsum_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    fsum f = fsum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [fsum]
      rw [h 0]
      have htail := ih (f := fun i => f i.succ) (g := fun i => g i.succ)
        (fun i => h i.succ)
      rw [htail]

theorem fsum_add {n : Nat} (f g : Fin n → R) :
    fsum (fun i => f i + g i) = fsum f + fsum g := by
  induction n with
  | zero => exact (PivotScalar.zero_add 0).symm
  | succ n ih =>
      simp only [fsum]
      rw [ih (f := fun i => f i.succ) (g := fun i => g i.succ)]
      simp [PivotScalar.add_assoc, add_left_comm]

theorem fsum_ite {n : Nat} (k : Fin n) (g : Fin n → R) :
    fsum (fun i => if i = k then g i else 0) = g k := by
  revert k g
  induction n with
  | zero =>
      intro k g
      have h : (k.val : Nat) < 0 := k.isLt
      omega
  | succ n ih =>
      intro k g
      cases k using Fin.cases with
      | zero =>
          simp only [fsum]
          simp only [if_true]
          have htail : fsum (fun i : Fin n =>
              if i.succ = (0 : Fin (n + 1)) then g i.succ else 0) = 0 := by
            rw [fsum_congr (fun i => by rw [if_neg (Fin.succ_ne_zero i)])]
            exact fsum_zero n
          rw [htail, PivotScalar.add_zero]
      | succ i =>
          simp only [fsum]
          rw [if_neg (Ne.symm (Fin.succ_ne_zero i))]
          have htail : fsum (fun j : Fin n =>
              if j.succ = i.succ then g j.succ else 0) =
              fsum (fun j => if j = i then g j.succ else 0) := by
            apply fsum_congr
            intro j
            simp [Fin.succ_inj]
          rw [htail, ih i (fun j => g j.succ)]
          exact PivotScalar.zero_add (g i.succ)

abbrev Mat (n : Nat) (R : Type) := Fin n → Fin n → R

/-- Right multiplication by the rank-one matrix `I + e_k rᵀ`, using the
independent finite-sum definition of the matrix product. -/
def matMul (G B : Mat n R) : Mat n R :=
  fun i j => fsum (fun l => G i l * B l j)

def rankOne (k : Fin n) (r : Fin n → R) : Mat n R :=
  fun i j => (if i = k then r j else 0) + (if i = j then 1 else 0)

/-- Scalar entry identity for `I + e_k rᵀ`, with the two indicator columns
kept as propositions so no ordering assumption between `k` and `j` is built
in. -/
theorem mul_rankOne_entry (a b : R) (p q : Prop) [Decidable p] [Decidable q] :
    a * ((if p then b else 0) + (if q then 1 else 0)) =
      (if p then a * b else 0) + (if q then a else 0) := by
  by_cases hp : p <;> by_cases hq : q <;>
    simp [hp, hq, PivotScalar.left_distrib, PivotScalar.mul_one,
      PivotScalar.mul_zero, PivotScalar.zero_add, PivotScalar.add_zero]

/-- The independent product formula: with `r k = 0`, the pivot row leaves the
pivot column untouched and adds `r j` times that column to every other
column. -/
theorem matMul_rankOne (G : Mat n R) (k : Fin n) (r : Fin n → R)
    (hrk : r k = 0) (i j : Fin n) :
    matMul G (rankOne k r) i j = G i j + G i k * r j := by
  calc
    matMul G (rankOne k r) i j
        = fsum (fun l =>
            (if l = k then G i l * r j else 0) +
            (if l = j then G i l else 0)) := by
          apply fsum_congr
          intro l
          exact mul_rankOne_entry (G i l) (r j) (l = k) (l = j)
    _ = fsum (fun l => if l = k then G i l * r j else 0) +
        fsum (fun l => if l = j then G i l else 0) := by
          rw [fsum_add]
    _ = G i k * r j + G i j := by
          rw [fsum_ite (k := k) (g := fun l => G i l * r j),
              fsum_ite (k := j) (g := fun l => G i l)]
    _ = G i j + G i k * r j := by
          by_cases hjk : j = k
          · subst hjk
            simp [hrk, PivotScalar.mul_zero, PivotScalar.add_zero,
              PivotScalar.zero_add]
          · rw [PivotScalar.add_comm]

/-! ## Masked in-place column updates -/

/-- One rank-one column update: column `j` becomes `col j + a • col k`. -/
def updateCol (G : Mat n R) (k j : Fin n) (a : R) : Mat n R :=
  fun i l => if l = j then G i j + G i k * a else G i l

/-- Fold the column updates in the order given by `js`. -/
def applyUpdates (G : Mat n R) (k : Fin n) (js : List (Fin n)) (f : Fin n → R) :
    Mat n R :=
  js.foldl (fun G j => updateCol G k j (f j)) G

@[simp] theorem updateCol_self (G : Mat n R) (k j : Fin n) (a : R) (i : Fin n) :
    updateCol G k j a i j = G i j + G i k * a := by
  simp [updateCol]

theorem updateCol_other (G : Mat n R) (k j : Fin n) (a : R) (i l : Fin n)
    (h : l ≠ j) : updateCol G k j a i l = G i l := by
  simp [updateCol, h]

/-- The pivot column is never updated, because `j ≠ k` masks it. -/
theorem updateCol_pivot (G : Mat n R) (k j : Fin n) (a : R) (i : Fin n)
    (h : j ≠ k) : updateCol G k j a i k = G i k := by
  have hk : k ≠ j := fun hh => h hh.symm
  simp [updateCol, hk]

/-- A zero multiplier is a no-op, matching the `iszero(f) && continue` branch. -/
theorem updateCol_zero (G : Mat n R) (k j : Fin n) :
    updateCol G k j (0 : R) = G := by
  funext i l
  by_cases h : l = j
  · subst h
    simp [updateCol, PivotScalar.mul_zero, PivotScalar.add_zero]
  · simp [updateCol, h]

/-- Sequential masked updates, entrywise spec.  Columns outside `js`
(including the pivot `k` and every previously masked column) are unchanged. -/
theorem applyUpdates_spec (G : Mat n R) (k : Fin n) (js : List (Fin n))
    (f : Fin n → R) (i j : Fin n) (hnd : js.Nodup) (hk : k ∉ js) :
    applyUpdates G k js f i j =
      if j ∈ js then G i j + G i k * f j else G i j := by
  induction js generalizing G with
  | nil => simp [applyUpdates]
  | cons a rest ih =>
      have hnd' := List.nodup_cons.mp hnd
      have ha : a ∉ rest := hnd'.1
      have hndr : rest.Nodup := hnd'.2
      have hka : a ≠ k := fun h => hk (by simp [h])
      have hkr : k ∉ rest := fun h => hk (List.mem_cons_of_mem a h)
      simp only [applyUpdates, List.foldl_cons]
      change applyUpdates (updateCol G k a (f a)) k rest f i j =
        if j ∈ a :: rest then G i j + G i k * f j else G i j
      rw [ih (updateCol G k a (f a)) hndr hkr]
      rw [updateCol_pivot (G := G) (k := k) (j := a) (a := f a) (i := i) hka]
      by_cases hja : j = a
      · subst hja
        simp [updateCol, ha]
      · by_cases hjr : j ∈ rest
        · have hmem : j ∈ a :: rest := List.mem_cons_of_mem a hjr
          simp [updateCol, hja, hjr, hmem]
        · have hmem : ¬ j ∈ a :: rest := by
            rw [List.mem_cons]
            exact fun h => h.elim (fun h' => hja h') hjr
          simp [updateCol, hja, hjr, hmem]

theorem applyUpdates_pivot (G : Mat n R) (k : Fin n) (js : List (Fin n))
    (f : Fin n → R) (i : Fin n) (hnd : js.Nodup) (hk : k ∉ js) :
    applyUpdates G k js f i k = G i k := by
  rw [applyUpdates_spec G k js f i k hnd hk]
  simp [hk]

theorem applyUpdates_outside (G : Mat n R) (k : Fin n) (js : List (Fin n))
    (f : Fin n → R) (i j : Fin n) (hnd : js.Nodup) (hk : k ∉ js)
    (hj : j ∉ js) : applyUpdates G k js f i j = G i j := by
  rw [applyUpdates_spec G k js f i j hnd hk]
  simp [hj]

/-- Any two `Nodup` active lists with the same members give the same result,
so the updates may be performed in any order. -/
theorem applyUpdates_order_independent (G : Mat n R) (k : Fin n)
    (js₁ js₂ : List (Fin n)) (f : Fin n → R) (i j : Fin n)
    (h₁ : js₁.Nodup) (h₂ : js₂.Nodup)
    (hk₁ : k ∉ js₁) (hk₂ : k ∉ js₂)
    (hmem : ∀ j, j ∈ js₁ ↔ j ∈ js₂) :
    applyUpdates G k js₁ f i j = applyUpdates G k js₂ f i j := by
  rw [applyUpdates_spec G k js₁ f i j h₁ hk₁,
      applyUpdates_spec G k js₂ f i j h₂ hk₂]
  by_cases h : j ∈ js₁
  · have h' : j ∈ js₂ := (hmem j).mp h
    simp [h, h']
  · have h' : j ∉ js₂ := fun hh => h ((hmem j).mpr hh)
    simp [h, h']

theorem applyUpdates_order_independent_mat (G : Mat n R) (k : Fin n)
    (js₁ js₂ : List (Fin n)) (f : Fin n → R)
    (h₁ : js₁.Nodup) (h₂ : js₂.Nodup)
    (hk₁ : k ∉ js₁) (hk₂ : k ∉ js₂)
    (hmem : ∀ j, j ∈ js₁ ↔ j ∈ js₂) :
    applyUpdates G k js₁ f = applyUpdates G k js₂ f := by
  funext i j
  exact applyUpdates_order_independent G k js₁ js₂ f i j h₁ h₂ hk₁ hk₂ hmem

/-- The rank-one row restricted to active columns; masked columns multiply by
zero, exactly as skipping them does. -/
def activeRow (js : List (Fin n)) (f : Fin n → R) : Fin n → R :=
  fun j => if j ∈ js then f j else 0

/-- Main equivalence: the sequential masked column updates equal the
independent finite-sum right product by `I + e_k (activeRow js f)ᵀ`. -/
theorem applyUpdates_eq_matMul (G : Mat n R) (k : Fin n) (js : List (Fin n))
    (f : Fin n → R) (hnd : js.Nodup) (hk : k ∉ js) :
    applyUpdates G k js f = matMul G (rankOne k (activeRow js f)) := by
  funext i j
  rw [applyUpdates_spec G k js f i j hnd hk]
  have hrk : activeRow js f k = 0 := by simp [activeRow, hk]
  rw [matMul_rankOne G k (activeRow js f) hrk i j]
  by_cases h : j ∈ js
  · simp [activeRow, h]
  · simp [activeRow, h, PivotScalar.mul_zero, PivotScalar.add_zero]

/-! ## Zeroed columns and the empty fixup -/

/-- Ideal-crossing mask: column `j` is set to zero. -/
def zeroCol (G : Mat n R) (j : Fin n) : Mat n R :=
  fun i l => if l = j then 0 else G i l

@[simp] theorem zeroCol_self (G : Mat n R) (j : Fin n) (i : Fin n) :
    zeroCol G j i j = 0 := by
  simp [zeroCol]

theorem zeroCol_other (G : Mat n R) (j : Fin n) (i l : Fin n) (h : l ≠ j) :
    zeroCol G j i l = G i l := by
  simp [zeroCol, h]

theorem zeroCol_pivot (G : Mat n R) (j k : Fin n) (i : Fin n) (h : j ≠ k) :
    zeroCol G j i k = G i k := by
  have hk : k ≠ j := fun hh => h hh.symm
  simp [zeroCol, hk]

theorem zeroCol_idempotent (G : Mat n R) (j : Fin n) :
    zeroCol (zeroCol G j) j = zeroCol G j := by
  funext i l
  by_cases h : l = j <;> simp [zeroCol, h]

/-- No fixups: the empty masked sweep is the identity. -/
theorem applyUpdates_nil (G : Mat n R) (k : Fin n) (f : Fin n → R) :
    applyUpdates G k [] f = G := by
  funext i j
  simp [applyUpdates]

/-! ## Instantiations and axiom audit -/

example (G : Mat 3 Nat) (k : Fin 3) (js : List (Fin 3)) (f : Fin 3 → Nat)
    (hnd : js.Nodup) (hk : k ∉ js) :
    applyUpdates G k js f = matMul G (rankOne k (activeRow js f)) :=
  applyUpdates_eq_matMul G k js f hnd hk

example (G : Mat 3 Int) (k : Fin 3) (js : List (Fin 3)) (f : Fin 3 → Int)
    (hnd : js.Nodup) (hk : k ∉ js) :
    applyUpdates G k js f = matMul G (rankOne k (activeRow js f)) :=
  applyUpdates_eq_matMul G k js f hnd hk

#print axioms matMul_rankOne
#print axioms applyUpdates_spec
#print axioms applyUpdates_order_independent_mat
#print axioms applyUpdates_eq_matMul
#print axioms zeroCol_idempotent

end GpecVerification.Multimode
