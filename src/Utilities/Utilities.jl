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

# Active pinned fallback thread setters `(get_ptr, set_ptr)` synchronized by `with_blas_threads`.
const _HYBRID_FALLBACK_THREAD_SETTERS = Tuple{Ptr{Cvoid},Ptr{Cvoid}}[]

function _set_all_blas_threads!(target::Int)
    BLAS.get_num_threads() != target && BLAS.set_num_threads(target)
    for (get_ptr, set_ptr) in _HYBRID_FALLBACK_THREAD_SETTERS
        cur = Int(ccall(get_ptr, Cint, ()))
        cur != target && ccall(set_ptr, Cvoid, (Cint,), Cint(target))
    end
    return nothing
end

# Task-scoped switch controlling whether intra-solve `Threads.@threads` loops fan out.
# Multi-slot batch workers bind this to `false` per slot so concurrent solves avoid nested
# oversubscription while standalone multi-threaded runs keep full intra-solve speed.
const _ALLOW_INNER_THREADS = Base.ScopedValues.ScopedValue(true)

"""
    _use_threads() -> Bool

Return `true` when intra-solve `Threads.@threads` loops should fan out in the current dynamic
scope (`_ALLOW_INNER_THREADS[] && Threads.nthreads() > 1`).
"""
@inline _use_threads()::Bool = _ALLOW_INNER_THREADS[] && Threads.nthreads() > 1

"""
    _with_inner_threads(f, allow::Bool)

Execute `f()` with `_ALLOW_INNER_THREADS` dynamically bound to `allow` for the current task
and any child tasks it spawns, restoring the previous binding on normal exit or exception.
"""
_with_inner_threads(f::F, allow::Bool) where {F} = Base.ScopedValues.with(f, _ALLOW_INNER_THREADS => allow)

"""
    with_blas_threads(f, n::Int=1)

Execute `f()` with `LinearAlgebra.BLAS` set to `n` threads on the first active call, or capped at
the minimum of all active `n` values while nested or concurrent calls overlap, restoring the entry
BLAS thread count when the last active call exits (normally or on exception). Skips calling
`BLAS.set_num_threads` when the current thread count already equals the target.

Nested and concurrent calls share one process-wide guard: the active caps form a multiset and
the active BLAS thread count is `minimum(active_caps)`, so every task sees at most its own `n`
threads (`NoOversubscription`) and the count returns to the entry value when the last call leaves
(`ExactRestore`). `f()` always runs outside the lock.
"""
function with_blas_threads(f::F, n::Int=1) where {F}
    n >= 1 || throw(ArgumentError("BLAS thread count must be >= 1, got $n"))
    Base.cconvert(Cint, n) # throws InexactError (e.g. typemax(Int)) before mutating state
    lock(_BLAS_THREAD_LOCK)
    try
        # First active request records the count to restore; nested/concurrent entries only add a cap.
        was_empty = isempty(_BLAS_ACTIVE_CAPS)
        # Some unusual LBT backends can report a non-positive thread count; never feed such a
        # value back to `set_num_threads` on restore (that would throw instead of restoring).
        orig = was_empty ? max(BLAS.get_num_threads(), 1) : max(_BLAS_SAVED_ORIG[], 1)
        target = was_empty ? n : min(minimum(_BLAS_ACTIVE_CAPS), n)
        # Apply the thread count first: a failed set leaves the guard state untouched.
        _set_all_blas_threads!(target)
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
            target = isempty(_BLAS_ACTIVE_CAPS) ? max(_BLAS_SAVED_ORIG[], 1) : minimum(_BLAS_ACTIVE_CAPS)
            _set_all_blas_threads!(target)
        finally
            unlock(_BLAS_THREAD_LOCK)
        end
    end
end
export with_blas_threads

# FastPower 1.5.1 `fastlog2`/`fastpower` equivalents used by OrdinaryDiffEq PI controllers.
# Explicit `fma` vs unfused arithmetic matches runtime-JIT vs `-Cgeneric` pkgimage contraction.
@inline function _fastlog2_unpack(x::Float32)::Tuple{Float32,Int32}
    ux1i = reinterpret(UInt32, x)
    expo = Int32((ux1i & 0x7F800000) >> 23)
    if iszero(ux1i & 0x00400000)
        ux2i = (ux1i & 0x007FFFFF) | 0x3f800000
        expo -= 0x7f
    else
        ux2i = (ux1i & 0x007FFFFF) | 0x3f000000
        expo -= 0x7e
    end
    return reinterpret(Float32, ux2i), expo
end

@inline function _fastlog2(x::Float32, ::Union{Val{0},Val{false}})::Float32
    a, b, c = 0.338953f0, 1.8596461f0, 0.523692f0
    signif, expo = _fastlog2_unpack(x)
    quot = (signif * a + b) / (signif + c)
    return (signif - 1.0f0) * quot + Float32(expo)
end

@inline function _fastlog2(x::Float32, ::Val)::Float32
    a, b, c = 0.338953f0, 1.8596461f0, 0.523692f0
    signif, expo = _fastlog2_unpack(x)
    quot = fma(signif, a, b) / (signif + c)
    return fma(signif - 1.0f0, quot, Float32(expo))
end

@inline function _fastpower(x::Float64, y::Float64, fma_mode::Val, ::Val{GUARD_SUBNORMAL}=Val(false))::Float64 where {GUARD_SUBNORMAL}
    if iszero(x)
        return 0.0
    elseif x < 0.0 || !isfinite(x) || !isfinite(y)
        return x^y
    else
        xf = convert(Float32, x)
        if GUARD_SUBNORMAL && (!isfinite(xf) || xf < floatmin(Float32))
            return x^y
        end
        lg = _fastlog2(xf, fma_mode)
        return convert(Float64, @fastmath exp2(convert(Float32, y) * lg))
    end
end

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
