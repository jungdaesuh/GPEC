# Utilities

`Utilities` holds the helpers shared by the physics modules: Fourier transforms and adaptive sampling, physical constants, the neoclassical resistivity closures, the HDF5 annotation layer of `gpec.h5`, the Hermite finite-element basis, and the IMAS export.

## BLAS backend selection

GPEC uses Julia's `libblastrampoline` layer, so an optimized BLAS vendor can be selected
without adding a GPEC dependency. `blas_backend_info()` reports the loaded libraries and
current thread count, while `verify_blas_abi()` runs a small, deterministic complex
BLAS/LAPACK self-check (including `zdotc`, complex `gemm`, dense/banded Hermitian Cholesky,
and `syevr`) before trusting a new backend. `configure_blas!` forwards a library, optionally
sets its thread count, verifies the ABI, and restores the previous backend if verification
fails.

```julia
using GeneralizedPerturbedEquilibrium.Utilities
using AOCL                     # or: using MKL

info = blas_backend_info()      # loaded libs + BLAS.get_num_threads()
verify_blas_abi()               # true for a sound BLAS/LAPACK ABI
configure_blas!("libaocl64.so"; threads=1)   # explicit path or Libdl-resolvable name
```

Keep BLAS single-threaded when running GPEC's own threaded scans: set
`OPENBLAS_NUM_THREADS=1`, or wrap solver work in `with_blas_threads(1) do ... end`.
`configure_blas!` refuses to swap libraries inside an active `with_blas_threads` scope.
Avoid ABI-mismatched combinations such as `BLISBLAS.jl` with `LAPACK_jll`: they may load
cleanly but silently corrupt complex LAPACK results. The verification above exists to catch
that case before it reaches a physics run.

## Fourier transforms and sampling

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities, GeneralizedPerturbedEquilibrium.Utilities.FourierTransforms, GeneralizedPerturbedEquilibrium.Utilities.AdaptiveSampling]
```

## Physical constants

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.PhysicalConstants]
```

## Neoclassical resistivity

Parallel-resistivity closures (Spitzer, Spitzer-Härm, and the Sauter and Redl
neoclassical models) used to set the Lundquist number in the tearing stack.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.NeoclassicalResistivity]
```

## HDF5 annotations

Self-describing metadata for `gpec.h5` (long_name/units/dims attributes and HDF5
Dimension Scales); see the metadata contract in `docs/development/hdf5-conventions.md`.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.HDF5Annotations]
```

## Hermite FEM

The Hermite-cubic basis and packed grid shared by the outer-region and inner-layer Galerkin solvers.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.HermiteFEM]
```

## IMAS output

```@docs
GeneralizedPerturbedEquilibrium.write_imas
```
