"""
    Utilities

Shared mathematical and computational utilities for GPEC modules.

This module provides common functionality used across multiple GPEC modules,
including efficient Fourier transforms, numerical integration, and other
mathematical utilities.

# Submodules

  - `FourierTransforms`: Efficient Fourier transforms with pre-computed basis functions
  - `PhysicalConstants`: SI physical constants matching Fortran GPEC/SLAYER values
  - `NeoclassicalResistivity`: Spitzer/Sauter/Redl resistivity closures shared by
    the GGJ and SLAYER inner-layer models
  - `HDF5Annotations`: self-describing metadata (long_name/units/dims attributes and
    HDF5 Dimension Scales) for the gpec.h5 output
  - `HermiteFEM`: the Hermite-cubic basis and packed grid shared by the Galerkin solvers
"""
module Utilities

using LinearAlgebra: BLAS

# Process-wide BLAS thread guard: `_BLAS_ACTIVE_CAPS` is the multiset of the caps of every
# active `with_blas_threads` call, and `_BLAS_SAVED_ORIG` the count to restore when it drains.
const _BLAS_THREAD_LOCK = ReentrantLock()
const _BLAS_ACTIVE_CAPS = Int[]
const _BLAS_SAVED_ORIG = Ref{Int}(0)

"""
    with_blas_threads(f, n::Int=1)

Execute `f()` with `LinearAlgebra.BLAS` configured to at most `n` threads, restoring the
previous BLAS thread count on normal return or exception. Skips calling
`BLAS.set_num_threads` when the current thread count already equals the target.

Nested and concurrent calls share one process-wide guard: the active caps form a multiset and
the BLAS thread count is the minimum of them, so every task sees at most its own `n` threads
(`NoOversubscription`) and the count returns to the entry value when the last call leaves
(`ExactRestore`). `f()` always runs outside the lock.
"""
function with_blas_threads(f::F, n::Int=1) where {F}
    n >= 1 || throw(ArgumentError("BLAS thread count must be >= 1, got $n"))
    Base.cconvert(Cint, n) # throws InexactError (e.g. typemax(Int)) before mutating state
    lock(_BLAS_THREAD_LOCK)
    try
        # First active request records the count to restore; nested/concurrent entries only add a cap.
        was_empty = isempty(_BLAS_ACTIVE_CAPS)
        orig = was_empty ? BLAS.get_num_threads() : _BLAS_SAVED_ORIG[]
        target = was_empty ? n : min(minimum(_BLAS_ACTIVE_CAPS), n)
        # Apply the thread count first: a failed set leaves the guard state untouched.
        BLAS.get_num_threads() != target && BLAS.set_num_threads(target)
        was_empty && (_BLAS_SAVED_ORIG[] = orig)
        push!(_BLAS_ACTIVE_CAPS, n)
    finally
        unlock(_BLAS_THREAD_LOCK)
    end
    try
        return f()
    finally
        lock(_BLAS_THREAD_LOCK)
        try
            # Remove exactly one matching cap (the last, keeping the vector small and in place).
            idx = 0
            @inbounds for i in length(_BLAS_ACTIVE_CAPS):-1:1
                if _BLAS_ACTIVE_CAPS[i] == n
                    idx = i
                    break
                end
            end
            idx != 0 && deleteat!(_BLAS_ACTIVE_CAPS, idx)
            target = isempty(_BLAS_ACTIVE_CAPS) ? _BLAS_SAVED_ORIG[] : minimum(_BLAS_ACTIVE_CAPS)
            BLAS.get_num_threads() != target && BLAS.set_num_threads(target)
        finally
            unlock(_BLAS_THREAD_LOCK)
        end
    end
end
export with_blas_threads

include("FourierTransforms.jl")
include("FourierCoefficients.jl")
include("PhysicalConstants.jl")
include("KineticProfiles.jl")
include("NeoclassicalResistivity.jl")
include("HDF5Annotations.jl")
include("Output.jl")
include("HDF5Schema.jl")
include("AdaptiveSampling.jl")
include("HermiteFEM.jl")

using .FourierTransforms
export FourierTransform, inverse, compute_fourier_coefficients

export FourierCoefficients, empty_FourierCoefficients, get_complex_coeff, get_complex_coeffs!

using .PhysicalConstants
export PhysicalConstants
export MU_0, M_E, M_P, E_CHG, K_B, EPS_0

export KineticProfiles

using .HDF5Annotations
export HDF5Annotations
export save_to_hdf5, deck_sections, record_inputs!

# Adaptive one-dimensional sampling for expensive scans
using .AdaptiveSampling
export AdaptiveSampling, adaptive_sample

using .NeoclassicalResistivity
export NeoclassicalResistivity
export NeoResistivityModel, SpitzerModel, SpitzerHarmModel, SauterNeoModel, RedlNeoModel
export coulomb_log_e, eta_spitzer, tau_ee_spitzer_harm, eta_spitzer_harm
export trapped_fraction, trapped_fraction_eps
export nu_star_e, eta_neoclassical

end # module Utilities
