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

import LinearAlgebra
using LinearAlgebra: BLAS, LAPACK, Hermitian, Symmetric, Diagonal, cholesky, eigen, eigvals, dot, norm

# Process-wide BLAS thread guard: `_BLAS_ACTIVE_CAPS` is the multiset of the caps of every
# active `with_blas_threads` call, and `_BLAS_SAVED_ORIG` the count to restore when it drains.
const _BLAS_THREAD_LOCK = ReentrantLock()
const _BLAS_ACTIVE_CAPS = Int[]
const _BLAS_SAVED_ORIG = Ref{Int}(0)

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
            target = isempty(_BLAS_ACTIVE_CAPS) ? max(_BLAS_SAVED_ORIG[], 1) : minimum(_BLAS_ACTIVE_CAPS)
            BLAS.get_num_threads() != target && BLAS.set_num_threads(target)
        finally
            unlock(_BLAS_THREAD_LOCK)
        end
    end
end
export with_blas_threads

"""
    blas_backend_info()

Return the currently active BLAS backend as a typed `NamedTuple`
`(; libraries, num_threads)`. `libraries` is a `Vector` of `(; libname::String,
interface::Symbol)` entries extracted from `BLAS.get_config().loaded_libs`, and `num_threads`
is the current `BLAS.get_num_threads()` value.

This is a read-only introspection helper: it never changes the loaded backend or the BLAS
thread count.
"""
function blas_backend_info()
    cfg = BLAS.get_config()
    libraries = NamedTuple{(:libname, :interface),Tuple{String,Symbol}}[]
    for lib in cfg.loaded_libs
        push!(libraries, (; libname=String(lib.libname), interface=Symbol(lib.interface)))
    end
    return (; libraries=libraries, num_threads=BLAS.get_num_threads())
end

# Deterministic reference multiplication, written as scalar loops so it cannot itself be
# serviced by the BLAS backend under test.
function _blas_verify_matmul(A::AbstractMatrix, B::AbstractMatrix)
    size(A, 2) == size(B, 1) || throw(DimensionMismatch("incompatible verification matrices"))
    C = Matrix{eltype(A)}(undef, size(A, 1), size(B, 2))
    for j in axes(C, 2), i in axes(C, 1)
        s = zero(eltype(C))
        for k in axes(A, 2)
            s += A[i, k] * B[k, j]
        end
        C[i, j] = s
    end
    return C
end

_blas_verify_close(a, b, rtol::Float64) = norm(a - b) <= rtol * max(norm(b), 1.0)

# `LinearAlgebra.LAPACK` does not expose pbtrf!/pbtrs! wrappers on every supported Julia
# version, so call the same LAPACK symbols directly, exactly as the Galerkin solver does.
function _blas_verify_zpbtrf!(AB::Matrix{ComplexF64}, kd::Int)
    info = Ref{LinearAlgebra.BlasInt}()
    ccall((LinearAlgebra.BLAS.@blasfunc(zpbtrf_), LinearAlgebra.libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt},
         Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Clong),
        'L', size(AB, 2), kd, AB, max(1, stride(AB, 2)), info, 1)
    return info[] == 0
end

function _blas_verify_zpbtrs!(AB::Matrix{ComplexF64}, kd::Int, B::Matrix{ComplexF64})
    info = Ref{LinearAlgebra.BlasInt}()
    ccall((LinearAlgebra.BLAS.@blasfunc(zpbtrs_), LinearAlgebra.libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt},
         Ref{LinearAlgebra.BlasInt}, Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt},
         Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Clong),
        'L', size(AB, 2), kd, size(B, 2), AB, max(1, stride(AB, 2)),
        pointer(B), max(1, stride(B, 2)), info, 1)
    return info[] == 0
end

function _restore_blas_libraries!(cfg)
    isempty(cfg.loaded_libs) && return false
    restored = true
    for (i, lib) in enumerate(cfg.loaded_libs)
        suffix = isempty(lib.suffix) ? nothing : lib.suffix
        try
            ret = BLAS.lbt_forward(String(lib.libname); clear=(i == 1), suffix_hint=suffix)
            restored &= ret >= 0
        catch
            restored = false
        end
    end
    return restored
end

"""
    verify_blas_abi(; rtol::Real=1e-12, throw_on_fail::Bool=false) -> Bool

Run a fast, deterministic self-check of the BLAS/LAPACK routines GPEC depends on: complex
dot products (including the Fortran `zdotc` complex-return ABI), complex `gemm`, Hermitian
positive-definite Cholesky (dense `potrf`/`potrs` and banded `zpbtrf`/`zpbtrs`), real
symmetric eigensolver (`syevr`), and blocked complex Hermitian (`zheevr`), Hermitian
generalized (`zhegvd`), and non-Hermitian generalized (`zggev3`) eigensolvers.

Return `true` when every check passes. On an ABI-related mismatch return `false`, or throw an
`ErrorException` when `throw_on_fail=true`. A non-finite or negative `rtol` throws
`ArgumentError`.

The check is read-only: it does not change the loaded backend or the BLAS thread count, so it
may also be called from inside `with_blas_threads(1)`.
"""
function verify_blas_abi(; rtol::Real=1e-12, throw_on_fail::Bool=false)::Bool
    tolerance = Float64(rtol)
    (isfinite(tolerance) && tolerance >= 0) ||
        throw(ArgumentError("verify_blas_abi: rtol must be finite and non-negative, got $rtol"))

    failures = String[]
    check(ok, what) = ok || push!(failures, what)
    try
        # 1. Complex dot product: exercises the Fortran complex-return ABI of zdotc.
        x = ComplexF64[1 + 2im, -3 + 0.5im, 0.25 - 1.5im, 2 - 0.75im]
        y = ComplexF64[-0.5 + im, 2.5 - im, 1.25 + 0.5im, -1 + 2im]
        dot_ref = zero(ComplexF64)
        for i in eachindex(x)
            dot_ref += conj(x[i]) * y[i]
        end
        check(_blas_verify_close(BLAS.dotc(x, y), dot_ref, tolerance),
              "complex dotc mismatch")
        check(_blas_verify_close(dot(x, y), dot_ref, tolerance),
              "complex dot(x, y) mismatch")

        # 2. Complex GEMM on a deterministic 4x4 pair.
        A = ComplexF64[1+im 2-im 0.5im 1; -1+0.5im 3-2im 1+im -0.5;
                       2im 1-3im 2+0im 1.5-0.5im; 0.5 -1+im 2im 3+im]
        B = ComplexF64[-1+2im 0.5im 1-im 2; 1-0.5im 2+im -1+0im 0.25;
                       2im -1+1.5im 1.5 0.5-im; -0.5+im 1 2im -2+0.5im]
        gemm_ref = _blas_verify_matmul(A, B)
        check(_blas_verify_close(A * B, gemm_ref, tolerance), "complex gemm (A * B) mismatch")
        check(_blas_verify_close(BLAS.gemm('N', 'N', A, B), gemm_ref, tolerance),
              "complex BLAS.gemm mismatch")

        # 3. Dense Hermitian positive-definite Cholesky (potrf/potrs), as used by
        # EulerLagrange and Riccati.
        n = 4
        H = zeros(ComplexF64, n, n)
        for i in 1:n
            H[i, i] = 5 + 0im
        end
        for j in 1:n, i in (j + 1):n
            v = ComplexF64(0.2 * (i - j), -0.1 * (i + j))
            H[i, j] = v
            H[j, i] = conj(v)
        end
        rhs = ComplexF64[1 + im -2im; 2 - im 0.5 + 0im; -1 + 0.5im 1.5im; 0.25 + 0im -1 + im]
        factored, info = LAPACK.potrf!('U', copy(H))
        check(info == 0, "complex potrf failed (info=$info)")
        if info == 0
            solved = LAPACK.potrs!('U', factored, copy(rhs))
            residual = norm(_blas_verify_matmul(H, solved) - rhs) / norm(rhs)
            check(residual <= tolerance, "complex potrs residual $residual exceeds rtol")
        end
        C = cholesky(Hermitian(H))
        solved_c = C \ rhs
        residual_c = norm(_blas_verify_matmul(H, solved_c) - rhs) / norm(rhs)
        check(residual_c <= tolerance,
              "complex cholesky(Hermitian(H)) residual $residual_c exceeds rtol")

        # 4. Hermitian positive-definite banded Cholesky (zpbtrf/zpbtrs), used by Galerkin.
        nb, kd = 6, 2
        Hb = zeros(ComplexF64, nb, nb)
        for j in 1:nb
            Hb[j, j] = 6 + 0im
            for d in 1:min(kd, nb - j)
                v = ComplexF64(0.4 - 0.1d, 0.15 + 0.05d)
                Hb[j + d, j] = v
                Hb[j, j + d] = conj(v)
            end
        end
        AB = zeros(ComplexF64, kd + 1, nb)
        for j in 1:nb, i in j:min(nb, j + kd)
            AB[1 + i - j, j] = Hb[i, j]
        end
        rhsb = ComplexF64[1 + im -2im; 2 - im 0.5 + 0im; -1 + 0.5im 1.5im;
                          0.25 + 0im -1 + im; 1.5 - 0.5im 2im; -0.5 + 0.25im 1 - im]
        zpbtrf_ok = _blas_verify_zpbtrf!(AB, kd)
        check(zpbtrf_ok, "complex zpbtrf failed (matrix not positive definite)")
        if zpbtrf_ok
            solved_b = copy(rhsb)
            if _blas_verify_zpbtrs!(AB, kd, solved_b)
                residual_b = norm(_blas_verify_matmul(Hb, solved_b) - rhsb) / norm(rhsb)
                check(residual_b <= tolerance,
                      "complex zpbtrs residual $residual_b exceeds rtol")
            else
                push!(failures, "complex zpbtrs failed (info != 0)")
            end
        end

        # 5. Real symmetric eigensolver (syevr), as used by FixedBoundaryStability.
        S = fill(1.0, 4, 4)
        for i in 1:4
            S[i, i] += 1.0
        end
        W, _ = LAPACK.syevr!('N', copy(S))
        known = [1.0, 1.0, 1.0, 5.0]
        check(_blas_verify_close(sort(W), known, tolerance), "real syevr eigenvalues mismatch")
        check(_blas_verify_close(sort(eigvals(Symmetric(S))), known, tolerance),
              "eigvals(Symmetric(S)) mismatch")

        # 6. Blocked complex Hermitian and generalized eigensolvers (zheevr / zggev3) at N = 16.
        # Matrices below LAPACK's blocking threshold (e.g. N = 4) stay on unblocked paths and can
        # miss Fortran complex-return ABI mismatches between split BLAS/LAPACK JLLs (such as
        # BLISBLAS.jl + LAPACK_jll, which fails here with O(0.1) residuals).
        ne = 16
        H16 = zeros(ComplexF64, ne, ne)
        B16 = zeros(ComplexF64, ne, ne)
        for j in 1:ne
            H16[j, j] = ComplexF64(10.0 + 0.3 * j, 0.0)
            B16[j, j] = ComplexF64(12.0 + 0.2 * j, 0.0)
            for i in (j + 1):ne
                hval = ComplexF64(0.15 * cos(0.7 * i + 0.4 * j), 0.12 * sin(0.5 * i - 0.9 * j))
                bval = ComplexF64(0.08 * sin(0.3 * i + 0.8 * j), 0.07 * cos(0.6 * i - 0.5 * j))
                H16[i, j] = hval
                H16[j, i] = conj(hval)
                B16[i, j] = bval
                B16[j, i] = conj(bval)
            end
        end
        eh = eigen(Hermitian(H16))
        herm_res = norm(_blas_verify_matmul(H16, eh.vectors) - eh.vectors * Diagonal(eh.values)) /
                   max(norm(H16), 1.0)
        check(herm_res <= tolerance,
              "blocked complex Hermitian eigensolve residual $herm_res exceeds rtol")

        eg = eigen(H16, B16)
        ggev_res = norm(_blas_verify_matmul(H16, eg.vectors) -
                        _blas_verify_matmul(B16, eg.vectors) * Diagonal(eg.values)) /
                   max(norm(H16), 1.0)
        check(ggev_res <= tolerance,
              "blocked complex Hermitian generalized eigensolve residual $ggev_res exceeds rtol")

        # Non-Hermitian pair forces LAPACK's general complex eigensolver (zggev3),
        # which FreeBoundaryStability can dispatch to when W is slightly non-Hermitian.
        A16 = copy(H16)
        for j in 1:(ne - 1)
            A16[j, j + 1] += ComplexF64(0.35, 0.25)
        end
        eg_gen = eigen(A16, B16)
        zggev_res = norm(_blas_verify_matmul(A16, eg_gen.vectors) -
                         _blas_verify_matmul(B16, eg_gen.vectors) * Diagonal(eg_gen.values)) /
                    max(norm(A16), 1.0)
        check(zggev_res <= tolerance,
              "blocked general complex eigensolve (zggev3) residual $zggev_res exceeds rtol")
    catch err
        push!(failures, "unexpected BLAS/LAPACK error: $(sprint(showerror, err))")
    end

    isempty(failures) && return true
    message = "BLAS/LAPACK ABI self-check failed: " * join(failures, "; ")
    throw_on_fail && throw(ErrorException(message))
    return false
end

"""
    configure_blas!(libpath::AbstractString; clear::Bool=true,
                    suffix_hint::Union{Nothing,AbstractString}=nothing,
                    threads::Union{Nothing,Int}=nothing, verify::Bool=true)

Forward BLAS/LAPACK symbols to `libpath` through libblastrampoline, optionally set the BLAS
thread count, and (by default) run `verify_blas_abi()`. `libpath` may be an absolute path, a
relative path to an existing file, or a library name resolvable by `Libdl.find_library`.

The arguments are validated before any libblastrampoline state is changed. Switching
backends is refused while a `with_blas_threads` scope is active, because concurrent solvers
must never observe a mid-flight swap. If ABI verification fails, the previously loaded
library list is restored on a best-effort basis and an `ErrorException` is thrown.

Returns `blas_backend_info()` for the newly configured backend.
"""
function configure_blas!(libpath::AbstractString; clear::Bool=true,
                         suffix_hint::Union{Nothing,AbstractString}=nothing,
                         threads::Union{Nothing,Int}=nothing, verify::Bool=true)
    path = String(libpath)
    isempty(path) && throw(ArgumentError("configure_blas!: libpath must not be empty"))
    (isfile(path) || !isempty(Base.Libc.Libdl.find_library([path]))) ||
        throw(ArgumentError("configure_blas!: BLAS library not found: $(repr(path))"))
    if threads !== nothing
        (threads >= 1 && threads <= typemax(Cint)) ||
            throw(ArgumentError("configure_blas!: threads must be in 1:$(typemax(Cint)), got $threads"))
    end
    suffix = suffix_hint === nothing ? nothing : String(suffix_hint)

    lock(_BLAS_THREAD_LOCK)
    try
        isempty(_BLAS_ACTIVE_CAPS) ||
            throw(ErrorException("configure_blas!: cannot switch BLAS backend while inside an active with_blas_threads scope"))
        prev_cfg = BLAS.get_config()
        prev_threads = max(BLAS.get_num_threads(), 1)

        nfwd = BLAS.lbt_forward(path; clear=clear, suffix_hint=suffix)
        if nfwd < 0
            restored = _restore_blas_libraries!(prev_cfg)
            try
                BLAS.set_num_threads(prev_threads)
            catch
            end
            rollback_msg = restored ? "restored the previous backend" :
                           "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
            throw(ErrorException("configure_blas!: libblastrampoline could not forward symbols from $(repr(path)) (return code $nfwd); $rollback_msg"))
        end

        if threads !== nothing
            BLAS.set_num_threads(threads)
        end

        if verify
            # Safe while holding `_BLAS_THREAD_LOCK` (reentrant lock; `verify_blas_abi` takes no lock).
            ok = false
            verification_error = nothing
            try
                ok = verify_blas_abi()
            catch err
                verification_error = err
            end
            if !ok
                restored = _restore_blas_libraries!(prev_cfg)
                try
                    BLAS.set_num_threads(prev_threads)
                catch
                end
                detail = verification_error === nothing ? "" :
                         " ($(sprint(showerror, verification_error)))"
                rollback_msg = restored ? "restored the previous backend" :
                               "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
                throw(ErrorException("configure_blas!: BLAS/LAPACK ABI verification failed for $(repr(path))$(detail); $(rollback_msg). This library is ABI-incompatible with GPEC; do not use mismatched backend/JLL combinations such as BLISBLAS.jl with LAPACK_jll."))
            end
        end

        return blas_backend_info()
    finally
        unlock(_BLAS_THREAD_LOCK)
    end
end

export blas_backend_info, verify_blas_abi, configure_blas!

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
