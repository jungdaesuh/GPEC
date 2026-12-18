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

"""
    blas_backend_info()

Return the currently active BLAS backend as a typed `NamedTuple`
`(; libraries, num_threads)`. `libraries` is a `Vector` of `(; libname::String, interface::Symbol)` entries extracted from `BLAS.get_config().loaded_libs`, and `num_threads`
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
# Seed the upper 32 bits of `info` on ILP64 builds so an LP64 library writing only 4 bytes
# of zero leaves `info[] != 0` and is caught deterministically.
function _blas_verify_zpbtrf!(AB::Matrix{ComplexF64}, kd::Int)
    info = Ref{LinearAlgebra.BlasInt}(Base.USE_BLAS64 ? (Int64(1) << 33) : Int32(-1))
    ccall((LinearAlgebra.BLAS.@blasfunc(zpbtrf_), LinearAlgebra.libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt},
            Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Clong),
        'L', size(AB, 2), kd, AB, max(1, stride(AB, 2)), info, 1)
    return info[] == 0
end

function _blas_verify_zpbtrs!(AB::Matrix{ComplexF64}, kd::Int, B::Matrix{ComplexF64})
    info = Ref{LinearAlgebra.BlasInt}(Base.USE_BLAS64 ? (Int64(1) << 33) : Int32(-1))
    ccall((LinearAlgebra.BLAS.@blasfunc(zpbtrs_), LinearAlgebra.libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt},
            Ref{LinearAlgebra.BlasInt}, Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt},
            Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Clong),
        'L', size(AB, 2), kd, size(B, 2), AB, max(1, stride(AB, 2)),
        pointer(B), max(1, stride(B, 2)), info, 1)
    return info[] == 0
end

const _DEFAULT_HYBRID_FALLBACK_SYMBOLS = ("zpbtrf_", "zpbtrs_")

# Retained dlopen handles and currently pinned LBT overrides for `configure_hybrid_blas!`.
# Both structures are mutated exclusively under `_BLAS_THREAD_LOCK`. Retaining handles ensures
# function pointers installed via `BLAS.lbt_set_forward` never dangle.
const _HYBRID_FALLBACK_HANDLES = Dict{String,Ptr{Cvoid}}()
const _HYBRID_PINNED_SYMBOLS = Dict{Tuple{String,Symbol,Symbol},Ptr{Cvoid}}()

_active_blas_interface()::Symbol = Base.USE_BLAS64 ? :ilp64 : :lp64

function _resolve_library_path(libpath::AbstractString)::Union{Nothing,String}
    path = String(libpath)
    isempty(path) && return nothing
    isfile(path) && return path
    found = Base.Libc.Libdl.find_library([path])
    return isempty(found) ? nothing : found
end

function _open_retained_library(libpath::String)::Ptr{Cvoid}
    key = isfile(libpath) ? realpath(libpath) : libpath
    existing = get(_HYBRID_FALLBACK_HANDLES, key, C_NULL)
    existing != C_NULL && return existing
    flags = Base.Libc.Libdl.RTLD_LAZY | Base.Libc.Libdl.RTLD_LOCAL
    handle = Base.Libc.Libdl.dlopen_e(libpath, flags)
    handle != C_NULL && (_HYBRID_FALLBACK_HANDLES[key] = handle)
    return handle
end

# Safely probe whether an unsuffixed BLAS library uses LP64 (Int32) or ILP64 (Int64) ints.
# On little-endian systems `0xffffffff_00000002` is negative in Int64 (ILP64 returns 0 without
# touching `x`) and +2 in Int32 (LP64 returns 2 from the 2-element array `x`).
function _probe_unsuffixed_blas_interface(handle::Ptr{Cvoid})::Symbol
    ENDIAN_BOM == 0x04030201 || return :unknown
    ptr = Base.Libc.Libdl.dlsym_e(handle, :isamax_)
    ptr == C_NULL && return :unknown
    n = Ref{Int64}(reinterpret(Int64, UInt64(0xffffffff_00000002)))
    incx = Ref{Int64}(1)
    x = Float32[1.0f0, 2.0f0]
    res = ccall(ptr, Int32, (Ref{Int64}, Ptr{Float32}, Ref{Int64}), n, x, incx)
    return res == 0 ? :ilp64 : (res == 2 ? :lp64 : :unknown)
end

function _normalize_lbt_symbols(symbols, exported_symbols::AbstractVector{<:AbstractString})::Vector{String}
    exported = Set{String}(String.(exported_symbols))
    out = String[]
    seen = Set{String}()
    for raw in symbols
        (raw isa AbstractString || raw isa Symbol) ||
            throw(ArgumentError("configure_hybrid_blas!: fallback symbol must be a String or Symbol, got $(typeof(raw))"))
        s = strip(String(raw))
        isempty(s) && throw(ArgumentError("configure_hybrid_blas!: fallback_symbols entries must not be empty"))
        canon = if s in exported
            s
        elseif Base.USE_BLAS64 && endswith(s, "_64_") && s[1:(end-3)] in exported
            s[1:(end-3)]
        elseif Base.USE_BLAS64 && endswith(s, "64_") && (s[1:(end-3)] * "_") in exported
            s[1:(end-3)] * "_"
        else
            throw(ArgumentError("configure_hybrid_blas!: unknown LBT BLAS/LAPACK symbol $(repr(raw)); pass canonical Fortran names such as \"zpbtrf_\" or \"zpbtrs_\""))
        end
        if !(canon in seen)
            push!(seen, canon)
            push!(out, canon)
        end
    end
    isempty(out) && throw(ArgumentError("configure_hybrid_blas!: fallback_symbols must not be empty"))
    return out
end

function _discover_default_fallback_lib(prev_cfg, iface::Symbol)
    idx = findlast(l -> Symbol(l.interface) == iface && occursin("openblas", lowercase(String(l.libname))),
        prev_cfg.loaded_libs)
    if idx !== nothing
        lib = prev_cfg.loaded_libs[idx]
        return (; libname=String(lib.libname), suffix=String(lib.suffix), f2c=Symbol(lib.f2c))
    end
    stem = iface === :ilp64 ? "libopenblas64_" : "libopenblas"
    default_suffix = iface === :ilp64 ? "64_" : ""
    bundled = joinpath(Sys.BINDIR, "..", "lib", "julia", stem * "." * Base.Libc.Libdl.dlext)
    if isfile(bundled)
        return (; libname=bundled, suffix=default_suffix, f2c=:plain)
    end
    found = Base.Libc.Libdl.find_library([stem, stem * "." * Base.Libc.Libdl.dlext])
    if !isempty(found)
        return (; libname=found, suffix=default_suffix, f2c=:plain)
    end
    idx_any = findlast(l -> Symbol(l.interface) == iface, prev_cfg.loaded_libs)
    if idx_any !== nothing
        lib = prev_cfg.loaded_libs[idx_any]
        return (; libname=String(lib.libname), suffix=String(lib.suffix), f2c=Symbol(lib.f2c))
    end
    return nothing
end

function _resolve_fallback_symbol_ptr(
    handle::Ptr{Cvoid},
    sym::String,
    iface::Symbol,
    suffix_hint::Union{Nothing,String},
    known_interface::Symbol
)::Tuple{Ptr{Cvoid},String}
    candidates = String[]
    if suffix_hint !== nothing
        if isempty(suffix_hint)
            push!(candidates, sym)
        else
            push!(candidates, sym * suffix_hint)
            if endswith(sym, "_") && !endswith(suffix_hint, "_")
                push!(candidates, sym * suffix_hint * "_")
            end
        end
    elseif iface === :ilp64
        push!(candidates, sym * "64_")
        push!(candidates, sym * "64")
        push!(candidates, sym)
    else
        push!(candidates, sym)
    end
    for cand in candidates
        ptr = Base.Libc.Libdl.dlsym_e(handle, cand)
        ptr == C_NULL && continue
        # Guard against resolving an unsuffixed LP64 symbol into an ILP64 trampoline slot.
        if iface === :ilp64 && cand == sym && suffix_hint === nothing && known_interface !== :ilp64
            detected = _probe_unsuffixed_blas_interface(handle)
            detected === :lp64 && continue
        end
        return (ptr, cand)
    end
    return (C_NULL, "")
end

function _set_openblas_handle_threads!(handle::Ptr{Cvoid}, iface::Symbol, threads::Int)
    get_sym = iface === :ilp64 ? :openblas_get_num_threads64_ : :openblas_get_num_threads
    set_sym = iface === :ilp64 ? :openblas_set_num_threads64_ : :openblas_set_num_threads
    get_ptr = Base.Libc.Libdl.dlsym_e(handle, get_sym)
    set_ptr = Base.Libc.Libdl.dlsym_e(handle, set_sym)
    (get_ptr == C_NULL || set_ptr == C_NULL) && return nothing
    prev = max(Int(ccall(get_ptr, Cint, ())), 1)
    ccall(set_ptr, Cvoid, (Cint,), Cint(threads))
    return (; get_ptr, set_ptr, prev)
end

function _restore_blas_libraries!(cfg)
    isempty(cfg.loaded_libs) && return false
    restored = true
    for (i, lib) in enumerate(cfg.loaded_libs)
        suffix = isempty(lib.suffix) ? nothing : lib.suffix
        try
            ret = BLAS.lbt_forward(String(lib.libname); clear=(i == 1), suffix_hint=suffix)
            restored &= ret > 0
        catch
            restored = false
        end
    end
    return restored
end

function _restore_blas_state!(prev_cfg, prev_pinned::Dict{Tuple{String,Symbol,Symbol},Ptr{Cvoid}},
    prev_threads::Int; fb_thread_restore=nothing,
    prev_setters::Vector{Tuple{Ptr{Cvoid},Ptr{Cvoid}}}=copy(_HYBRID_FALLBACK_THREAD_SETTERS))::Bool
    restored = _restore_blas_libraries!(prev_cfg)
    for ((sym, iface, f2c), ptr) in prev_pinned
        try
            rc = BLAS.lbt_set_forward(sym, ptr, iface, :normal, f2c)
            restored &= (rc == 0)
        catch
            restored = false
        end
    end
    empty!(_HYBRID_PINNED_SYMBOLS)
    merge!(_HYBRID_PINNED_SYMBOLS, prev_pinned)
    empty!(_HYBRID_FALLBACK_THREAD_SETTERS)
    append!(_HYBRID_FALLBACK_THREAD_SETTERS, prev_setters)
    if fb_thread_restore !== nothing
        try
            ccall(fb_thread_restore.set_ptr, Cvoid, (Cint,), Cint(fb_thread_restore.prev))
        catch
        end
    end
    try
        _set_all_blas_threads!(prev_threads)
    catch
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
        # Complex dot product: exercises the Fortran complex-return ABI of zdotc.
        x = ComplexF64[1+2im, -3+0.5im, 0.25-1.5im, 2-0.75im]
        y = ComplexF64[-0.5+im, 2.5-im, 1.25+0.5im, -1+2im]
        dot_ref = zero(ComplexF64)
        for i in eachindex(x)
            dot_ref += conj(x[i]) * y[i]
        end
        check(_blas_verify_close(BLAS.dotc(x, y), dot_ref, tolerance),
            "complex dotc mismatch")
        check(_blas_verify_close(dot(x, y), dot_ref, tolerance),
            "complex dot(x, y) mismatch")

        # Complex GEMM on a deterministic 4x4 pair.
        A = ComplexF64[1+im 2-im 0.5im 1; -1+0.5im 3-2im 1+im -0.5;
            2im 1-3im 2+0im 1.5-0.5im; 0.5 -1+im 2im 3+im]
        B = ComplexF64[-1+2im 0.5im 1-im 2; 1-0.5im 2+im -1+0im 0.25;
            2im -1+1.5im 1.5 0.5-im; -0.5+im 1 2im -2+0.5im]
        gemm_ref = _blas_verify_matmul(A, B)
        check(_blas_verify_close(A * B, gemm_ref, tolerance), "complex gemm (A * B) mismatch")
        check(_blas_verify_close(BLAS.gemm('N', 'N', A, B), gemm_ref, tolerance),
            "complex BLAS.gemm mismatch")

        # Dense Hermitian positive-definite Cholesky (potrf/potrs), as used by
        # EulerLagrange and Riccati.
        n = 4
        H = zeros(ComplexF64, n, n)
        for i in 1:n
            H[i, i] = 5 + 0im
        end
        for j in 1:n, i in (j+1):n
            v = ComplexF64(0.2 * (i - j), -0.1 * (i + j))
            H[i, j] = v
            H[j, i] = conj(v)
        end
        rhs = ComplexF64[1+im -2im; 2-im 0.5+0im; -1+0.5im 1.5im; 0.25+0im -1+im]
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

        # Hermitian positive-definite banded Cholesky (zpbtrf/zpbtrs), used by Galerkin.
        nb, kd = 6, 2
        Hb = zeros(ComplexF64, nb, nb)
        for j in 1:nb
            Hb[j, j] = 6 + 0im
            for d in 1:min(kd, nb - j)
                v = ComplexF64(0.4 - 0.1d, 0.15 + 0.05d)
                Hb[j+d, j] = v
                Hb[j, j+d] = conj(v)
            end
        end
        AB = zeros(ComplexF64, kd + 1, nb)
        for j in 1:nb, i in j:min(nb, j + kd)
            AB[1+i-j, j] = Hb[i, j]
        end
        rhsb = ComplexF64[1+im -2im; 2-im 0.5+0im; -1+0.5im 1.5im;
            0.25+0im -1+im; 1.5-0.5im 2im; -0.5+0.25im 1-im]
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

        # Real symmetric eigensolver (syevr), as used by FixedBoundaryStability.
        S = fill(1.0, 4, 4)
        for i in 1:4
            S[i, i] += 1.0
        end
        W, _ = LAPACK.syevr!('N', copy(S))
        known = [1.0, 1.0, 1.0, 5.0]
        check(_blas_verify_close(sort(W), known, tolerance), "real syevr eigenvalues mismatch")
        check(_blas_verify_close(sort(eigvals(Symmetric(S))), known, tolerance),
            "eigvals(Symmetric(S)) mismatch")

        # Blocked complex Hermitian and generalized eigensolvers (zheevr / zggev3) at N = 16.
        # Matrices below LAPACK's blocking threshold (e.g. N = 4) stay on unblocked paths and can
        # miss Fortran complex-return ABI mismatches between split BLAS/LAPACK JLLs (such as
        # BLISBLAS.jl + LAPACK_jll, which fails here with O(0.1) residuals).
        ne = 16
        H16 = zeros(ComplexF64, ne, ne)
        B16 = zeros(ComplexF64, ne, ne)
        for j in 1:ne
            H16[j, j] = ComplexF64(10.0 + 0.3 * j, 0.0)
            B16[j, j] = ComplexF64(12.0 + 0.2 * j, 0.0)
            for i in (j+1):ne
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
        for j in 1:(ne-1)
            A16[j, j+1] += ComplexF64(0.35, 0.25)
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

# Workload guidance on Zen 5

On AMD Zen 5 systems, switching to `AOCL` (e.g. `using AOCL` or `blas_pkg="AOCL"` in
`BatchRunner.run_batch`) speeds up ideal, Riccati, and Vacuum sweeps, whereas `AOCL`
`libFLAME` regresses Galerkin banded Cholesky (`zpbtrf`) by ~29%. For Galerkin workloads,
keep OpenBLAS or call [`configure_hybrid_blas!`](@ref) to forward general BLAS/LAPACK to
`AOCL` while pinning `zpbtrf_`/`zpbtrs_` to OpenBLAS.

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
        prev_pinned = copy(_HYBRID_PINNED_SYMBOLS)
        prev_setters = copy(_HYBRID_FALLBACK_THREAD_SETTERS)
        prev_threads = max(BLAS.get_num_threads(), 1)

        nfwd = try
            BLAS.lbt_forward(path; clear=clear, suffix_hint=suffix)
        catch err
            restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads; prev_setters=prev_setters)
            rollback_msg = restored ? "restored the previous backend" :
                           "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
            throw(ErrorException("configure_blas!: libblastrampoline threw while forwarding $(repr(path)) ($(sprint(showerror, err))); $rollback_msg"))
        end
        if nfwd <= 0
            restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads; prev_setters=prev_setters)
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
                restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads; prev_setters=prev_setters)
                detail = verification_error === nothing ? "" :
                         " ($(sprint(showerror, verification_error)))"
                rollback_msg = restored ? "restored the previous backend" :
                               "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
                throw(
                    ErrorException(
                        "configure_blas!: BLAS/LAPACK ABI verification failed for $(repr(path))$(detail); $(rollback_msg). This library is ABI-incompatible with GPEC; do not use mismatched backend/JLL combinations such as BLISBLAS.jl with LAPACK_jll."
                    )
                )
            end
        end

        if clear
            empty!(_HYBRID_PINNED_SYMBOLS)
            empty!(_HYBRID_FALLBACK_THREAD_SETTERS)
        else
            for ((sym, s_iface, s_f2c), ptr) in collect(_HYBRID_PINNED_SYMBOLS)
                cur_ptr = try
                    BLAS.lbt_get_forward(sym, s_iface, s_f2c)
                catch
                    C_NULL
                end
                if cur_ptr != ptr
                    delete!(_HYBRID_PINNED_SYMBOLS, (sym, s_iface, s_f2c))
                end
            end
            isempty(_HYBRID_PINNED_SYMBOLS) && empty!(_HYBRID_FALLBACK_THREAD_SETTERS)
            if threads !== nothing
                for (get_ptr, set_ptr) in _HYBRID_FALLBACK_THREAD_SETTERS
                    ccall(set_ptr, Cvoid, (Cint,), Cint(threads))
                end
            end
        end
        return blas_backend_info()
    finally
        unlock(_BLAS_THREAD_LOCK)
    end
end

"""
    configure_hybrid_blas!(primary_lib::AbstractString;
                           fallback_symbols=("zpbtrf_", "zpbtrs_"),
                           fallback_lib::Union{Nothing,AbstractString}=nothing,
                           suffix_hint::Union{Nothing,AbstractString}=nothing,
                           fallback_suffix_hint::Union{Nothing,AbstractString}=nothing,
                           threads::Union{Nothing,Int}=nothing,
                           verify::Bool=true)

Forward BLAS/LAPACK symbols to `primary_lib` through libblastrampoline (`clear=true`), then
selectively pin `fallback_symbols` back to `fallback_lib` via `BLAS.lbt_set_forward`.

This supports workload-matched BLAS routing on AMD Zen 5: forwarding general BLAS/LAPACK to
`AOCL` (`libaocl64.so`) accelerates ideal, Riccati, and Vacuum sweeps, while pinning
Galerkin's banded Cholesky routines `("zpbtrf_", "zpbtrs_")` back to OpenBLAS avoids
`AOCL` `libFLAME`'s ~29% regression on Galerkin `zpbtrf`.

When `fallback_lib` is `nothing` (the default), the OpenBLAS library matching Julia's active
interface (`:ilp64` or `:lp64`) is resolved dynamically from the pre-swap `BLAS.get_config()`
or Julia's bundled `libopenblas64_`, along with its exact `64_` / unsuffixed ELF symbol name.
All arguments and fallback symbol pointers are validated before mutating libblastrampoline.
Switching is refused inside an active [`with_blas_threads`](@ref) scope, and any forwarding,
symbol-pinning, or `verify_blas_abi()` failure atomically rolls back the previous LBT library
list, prior manual overrides, and thread count.

Returns `(; libraries, num_threads, primary_lib, fallback_lib, fallback_symbols)`.
"""
function configure_hybrid_blas!(
    primary_lib::AbstractString;
    fallback_symbols=_DEFAULT_HYBRID_FALLBACK_SYMBOLS,
    fallback_lib::Union{Nothing,AbstractString}=nothing,
    suffix_hint::Union{Nothing,AbstractString}=nothing,
    fallback_suffix_hint::Union{Nothing,AbstractString}=nothing,
    threads::Union{Nothing,Int}=nothing,
    verify::Bool=true
)
    primary_path = String(primary_lib)
    isempty(primary_path) &&
        throw(ArgumentError("configure_hybrid_blas!: primary_lib must not be empty"))
    _resolve_library_path(primary_path) !== nothing ||
        throw(ArgumentError("configure_hybrid_blas!: primary BLAS library not found: $(repr(primary_path))"))
    if fallback_lib !== nothing
        fb_raw = String(fallback_lib)
        isempty(fb_raw) &&
            throw(ArgumentError("configure_hybrid_blas!: fallback_lib must not be empty when specified"))
        _resolve_library_path(fb_raw) !== nothing ||
            throw(ArgumentError("configure_hybrid_blas!: fallback BLAS library not found: $(repr(fb_raw))"))
    end
    if threads !== nothing
        (threads >= 1 && threads <= typemax(Cint)) ||
            throw(ArgumentError("configure_hybrid_blas!: threads must be in 1:$(typemax(Cint)), got $threads"))
    end

    primary_suffix = suffix_hint === nothing ? nothing : String(suffix_hint)
    fb_suffix_override = fallback_suffix_hint === nothing ? nothing : String(fallback_suffix_hint)
    iface = _active_blas_interface()

    lock(_BLAS_THREAD_LOCK)
    try
        isempty(_BLAS_ACTIVE_CAPS) ||
            throw(ErrorException("configure_hybrid_blas!: cannot switch BLAS backend while inside an active with_blas_threads scope"))
        prev_cfg = BLAS.get_config()
        norm_symbols = _normalize_lbt_symbols(fallback_symbols, prev_cfg.exported_symbols)
        prev_pinned = copy(_HYBRID_PINNED_SYMBOLS)
        prev_setters = copy(_HYBRID_FALLBACK_THREAD_SETTERS)
        prev_threads = max(BLAS.get_num_threads(), 1)

        fb_path = ""
        fb_suffix = fb_suffix_override
        fb_f2c = :plain
        fb_known_iface = :unknown
        if fallback_lib === nothing
            discovered = _discover_default_fallback_lib(prev_cfg, iface)
            discovered === nothing &&
                throw(ErrorException("configure_hybrid_blas!: could not determine a default fallback BLAS library for interface $(iface); pass fallback_lib explicitly"))
            fb_path = discovered.libname
            fb_suffix === nothing && (fb_suffix = discovered.suffix)
            fb_f2c = discovered.f2c
            fb_known_iface = iface
        else
            fb_path = something(_resolve_library_path(fallback_lib), String(fallback_lib))
            fb_real = isfile(fb_path) ? realpath(fb_path) : fb_path
            for lib in prev_cfg.loaded_libs
                lib_real = isfile(lib.libname) ? realpath(lib.libname) : String(lib.libname)
                if lib_real == fb_real && Symbol(lib.interface) == iface
                    fb_suffix === nothing && (fb_suffix = String(lib.suffix))
                    fb_f2c = Symbol(lib.f2c)
                    fb_known_iface = iface
                    break
                end
            end
        end

        fb_handle = _open_retained_library(fb_path)
        fb_handle == C_NULL &&
            throw(ErrorException("configure_hybrid_blas!: failed to dlopen fallback library $(repr(fb_path))"))

        resolved_ptrs = Tuple{String,Ptr{Cvoid}}[]
        for sym in norm_symbols
            ptr, _ = _resolve_fallback_symbol_ptr(fb_handle, sym, iface, fb_suffix, fb_known_iface)
            ptr == C_NULL &&
                throw(ErrorException("configure_hybrid_blas!: symbol $(repr(sym)) (interface $(iface)) not found in fallback library $(repr(fb_path))"))
            push!(resolved_ptrs, (sym, ptr))
        end

        nfwd = try
            BLAS.lbt_forward(primary_path; clear=true, suffix_hint=primary_suffix)
        catch err
            restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads; prev_setters=prev_setters)
            rollback_msg = restored ? "restored the previous backend" :
                           "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
            throw(ErrorException("configure_hybrid_blas!: libblastrampoline threw while forwarding $(repr(primary_path)) ($(sprint(showerror, err))); $rollback_msg"))
        end
        if nfwd <= 0
            restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads; prev_setters=prev_setters)
            rollback_msg = restored ? "restored the previous backend" :
                           "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
            throw(ErrorException("configure_hybrid_blas!: libblastrampoline could not forward symbols from $(repr(primary_path)) (return code $nfwd); $rollback_msg"))
        end

        post_cfg = BLAS.get_config()
        if !any(l -> Symbol(l.interface) == iface, post_cfg.loaded_libs)
            restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads; prev_setters=prev_setters)
            rollback_msg = restored ? "restored the previous backend" :
                           "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
            throw(ErrorException("configure_hybrid_blas!: primary library $(repr(primary_path)) provides no $(iface) BLAS/LAPACK symbols; $rollback_msg"))
        end

        new_pinned = Dict{Tuple{String,Symbol,Symbol},Ptr{Cvoid}}()
        for (sym, ptr) in resolved_ptrs
            rc = BLAS.lbt_set_forward(sym, ptr, iface, :normal, fb_f2c)
            if rc != 0
                restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads; prev_setters=prev_setters)
                rollback_msg = restored ? "restored the previous backend" :
                               "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
                throw(ErrorException("configure_hybrid_blas!: BLAS.lbt_set_forward failed for $(repr(sym)) on $(iface) (return code $rc); $rollback_msg"))
            end
            new_pinned[(sym, iface, fb_f2c)] = ptr
        end

        if threads !== nothing
            BLAS.set_num_threads(threads)
        end
        effective_threads = threads === nothing ? max(BLAS.get_num_threads(), 1) : threads
        fb_thread_restore = _set_openblas_handle_threads!(fb_handle, iface, effective_threads)

        if verify
            ok = false
            verification_error = nothing
            try
                ok = verify_blas_abi()
            catch err
                verification_error = err
            end
            if !ok
                restored = _restore_blas_state!(prev_cfg, prev_pinned, prev_threads;
                    fb_thread_restore=fb_thread_restore,
                    prev_setters=prev_setters)
                detail = verification_error === nothing ? "" :
                         " ($(sprint(showerror, verification_error)))"
                rollback_msg = restored ? "restored the previous backend" :
                               "WARNING: failed to restore the previous backend; BLAS state may be inconsistent"
                throw(
                    ErrorException(
                        "configure_hybrid_blas!: BLAS/LAPACK ABI verification failed for " *
                        "primary=$(repr(primary_path)) fallback=$(repr(fb_path))$(detail); $rollback_msg"
                    )
                )
            end
        end

        empty!(_HYBRID_PINNED_SYMBOLS)
        merge!(_HYBRID_PINNED_SYMBOLS, new_pinned)
        empty!(_HYBRID_FALLBACK_THREAD_SETTERS)
        if !isempty(new_pinned) && fb_thread_restore !== nothing
            push!(_HYBRID_FALLBACK_THREAD_SETTERS, (fb_thread_restore.get_ptr, fb_thread_restore.set_ptr))
        end
        info = blas_backend_info()
        return (; libraries=info.libraries, num_threads=info.num_threads,
            primary_lib=primary_path, fallback_lib=fb_path,
            fallback_symbols=copy(norm_symbols))
    finally
        unlock(_BLAS_THREAD_LOCK)
    end
end

export blas_backend_info, verify_blas_abi, configure_blas!, configure_hybrid_blas!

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
