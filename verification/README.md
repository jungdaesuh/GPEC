# Offline checks for Julia GPEC

These checks investigate numerical discrepancies in an optimized checkout. They add no production imports, change no defaults and grant no exemption from the two frozen comparisons. Treat the inputs, comparator and Julia serialized data as trusted local artifacts. Use a fresh working directory for generated files.

## Reproduction

The tested configuration uses Julia 1.13.4, four Julia threads and one OpenBLAS thread. The second configuration uses the isolated Julia 1.11.9 project with its corresponding CI dependency pins. Record the tree including local patches, the active manifest, the executable and the thread counts before comparing runs. The extraction and replay scripts use internal APIs of the optimized checkout. The tested patch on cd4b15cb5 has SHA-256 `7d98cb95f342215398621c1aad1fb3a82fff7c9aba384e6d4cb31266f187b784` for the original binary git diff, excluding these new files. The archived baseline/working.diff reconstructs it. The production replay intentionally fails on bare cd4b15cb5. That version splits both update orders and fails the contour reversal checks. To test just the unmodified pivot as a negative control, run `verification/multimode/replay.jl --split-control` in that project. Only the original EulerLagrange.jl digest permits this control.

Run from the repository root. Set `J` to the selected binary, `OUT` to a new output directory, `ARCHIVE` to the original comparator and lockdown directory, and `CASES` to a completed campaign containing cases.txt, comparison.toml and one subdirectory per case. SHA-256 pins the comparator and a sorted list of case names, input hashes and reference hashes. Replay checks the recorded failure reasons as well as the path sets. A candidate hash binds a file to its supplied record and does not authenticate its producer. Use separate outputs for each runtime. The inventory verifies the supplied results including failures. Its successful exit alone says nothing about scientific acceptance.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
"$J" --project=. -t4 verification/baseline/inventory.jl "$ARCHIVE" "$CASES" "$OUT/inventory.toml"
"$J" --project=. -t4 verification/baseline/compare.jl "$ARCHIVE/parity_h5_diff.jl" "$CASES/Solovev_ideal_example/gpec.h5"
python3 -B verification/algebra.py
python3 -B verification/check.py
lean verification/multimode/Pivot.lean
python3 -B verification/schedules/traces.py > "$OUT/traces.txt"
"$J" --project=. -t4 --check-bounds=yes verification/production.jl "$OUT/traces.txt"
"$J" --project=. -t1 --check-bounds=yes verification/production.jl "$OUT/traces.txt"
"$J" --project=. -t4 --check-bounds=yes verification/coils/sampling.jl "$CASES"
```

Use Python 3.14.4, SymPy 1.14.0, Hypothesis 6.170.33, Lean 4.33.1, Z3 4.13.3 and Gappa 1.6.0. Set `Z3` and `GAPPA` to override executable paths. Run TLC on each of Pool.tla and Vacuum.tla with its matching configuration. In isolated copies also try 7 rows and 1 chunk separately. Enabling the injected error in either configuration must give a counterexample.

For extraction, `INPUTS` contains clean copies of the TJ kinetic calculated and DIIID-like SLAYER example directories with their original decks. Keep the proof environment separate. Set `MATH` to an external Julia environment containing IntervalArithmetic 1.0.12 and GenericLinearAlgebra 0.4.2. Reuse the matching Julia executable for serialization and reading.

```sh
"$J" --project=. -t4 verification/kinetic/extract.jl "$INPUTS" "$OUT"
for check in peak certify band
do
    "$J" --project="$MATH" -t1 "verification/kinetic/$check.jl" "$OUT/peak.bin"
done
"$J" --project="$MATH" -t1 verification/tearing/isolate.jl "$OUT/layer.bin"
```

For the historical kinetic extraction, use the absolute script path with the historical project active and append `historical` after a separate output directory. That revision writes a file in the example directory. Give it a fresh copy of the kinetic input. Run the three kinetic checks on the resulting peak.bin.

## What the checks establish

- Lean proves one masked right multiplication and the validity of in-place column updates under the stated finite-index hypotheses. SymPy tests exact examples of composition, projection, right solves and the layer algebra. The binary64 counterexample is intentional. Replay checks that the compiler preserves the separate rounding in the split branch. A fused update can keep a residual that a split update rounds to zero. Gappa covers two explicit scalar expressions on the unit box. There is no end-to-end matrix error bound.
- The schedules model lock transitions and phase-specific output ownership under bounded configurations and fairness assumptions. For the self-block in Kernel2D.jl, the vacuum model starts pairs at distance two, handles the half-turn separately, reduces private diagonal buffers after the pair barrier and then schedules singular rows. A singular event represents the full five-column stencil for one row. At six rows, (1,2) receives only the singular contribution and (1,3) receives both. The model covers the row and cell partition for grids of at least five points. It abstracts arithmetic, stencil multiplicities within a row, vectorization and memory layout. It excludes the non-self path. TLC permits either of two buffered objects per key to be reused. The Julia test separately exercises the real per-key cap and last-in-first-out order. Hypothesis generates 200 nonempty histories in addition to a fixed two-worker sequence covering failure, oversize discard, hit and reset. The caller pins their combined digest. Regeneration with another tool version may require revalidation. Replaying a discard simulates a caller failing before check-in. TLC cannot guarantee scheduler fairness, library behavior or that every caller initializes every field. The contour fixtures compare orientation and in-circle signs with rational determinants, then test chain assembly and threshold selection. The offset fixtures check zero, rank-one, full-rank and projected inputs. The coil experiments test sensitivity to the two sampling counts, shift and tilt steps, projection, and a current perturbation. They provide no positive lower bound on rank under measurement error.
- The kinetic objective is the condition number of the 32-mode block reconstructed from the saved binary64 spline values and moments, treated as exact inputs. The precision sweep proposes a witness. At that point, interval Schur complements bound both extreme eigenvalues of the Hermitian Gram matrix. Over the entire historical tolerance band, a quadratic polynomial with an interval cubic remainder encloses each elimination step. For a lower witness bound K, positive pivots for both uI − H and H − (u/K²)I imply a condition number strictly below K. The linear trial bound u comes from an untrusted numerical estimate. Each spline interval must contain the entire test band within one cell. The same script requires a widened band containing the witness to fail on an inconclusive pivot. No global optimum, upstream errors or torque bounds follow.
- The uncoupled 5/1 calculation assumes the stored parameters, small-D boundary prescription and endpoints 6 and binary64 1e-6. Substituting V = (W + 1)/p removes the singular cancellation at the endpoint. On each reversed step, the interval residual of a trial polynomial bounds its defect. A scalar error radius satisfies r′ ≤ μr + h r² + defect, with μ bounding the real part of the linearized coefficient. A strict tube bound controls the quadratic term. The regular solution depends holomorphically on Q throughout the checked square. Cauchy bounds the tail and the error of a secant derivative. A positive Rouché margin counts one simple zero of the designated factor inside the small disc while the other factor stays nonzero. A margin that includes zero is inconclusive. This local result alone cannot predict the selected root, bound the asymptotic boundary error, or count all roots and poles in the scan.

A production change still requires the original per-dataset comparisons, full caller coverage and controlled performance and memory measurements. Keep unresolved scientific questions separate from the individual proof results.
