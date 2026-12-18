"""
    PitchIntegration

Pitch-angle (λ) integration for the kinetic resonance operator using
adaptive Gauss-Kronrod quadrature (QuadGK).

The pitch integral is the outer loop over pitch angle λ = μB₀/E.
At each λ, the inner loop calls `integrate_energy()` for the
energy-space integration over x = E/T.

The full resonance operator integral is:
    T(ψ) = normalization × ∫₀^λmax f(λ) × [∫₀^xmax R(x,λ) dx] dλ

For circulating particles (λ ≤ B₀/Bmax): both co- and counter-passing contribute
For trapped particles (λ > B₀/Bmax): single bounce contribution
"""

"""
    _SharedHarmonicFbnce{F}

Lightweight view of one bounce harmonic `col` inside a surface-shared `(nlmda, 2 + nharm)`
`CubicSeriesInterpolant` whose columns `1:2` hold `(wbbar, wdbar)` and columns `3:end` hold
median-normalized `dJdJ` across all `ℓ ∈ -nl:nl`. Scales `(wb, wd)` by `(bhat, dhat)` on
evaluation and reads column-major `(y, z)` directly without triggering `FastInterpolations`'s
lazy `permutedims` transpose.
"""
struct _SharedHarmonicFbnce{F}
    base::F
    col::Int
    bhat::Float64
    dhat::Float64
end

@inline _fbnce_lambda_bounds(fb::_SharedHarmonicFbnce) =
    (Float64(first(fb.base.cache.x)), Float64(last(fb.base.cache.x)))
@inline _fbnce_lambda_bounds(fb) =
    (Float64(first(fb.cache.x)), Float64(last(fb.cache.x)))

# Sticky-hint cell search on a strictly ascending non-uniform λ knot vector.
@inline function _locate_nonuniform_cell(x::Vector{Float64}, xq::Float64, hint::Base.RefValue{Int})::Int
    n = length(x)
    n_cells = n - 1
    idx = clamp(hint[], 1, n_cells)
    @inbounds begin
        if xq >= x[idx]
            if xq < x[idx+1]
                return idx
            elseif idx < n_cells && xq < x[idx+2]
                idx += 1
                hint[] = idx
                return idx
            end
        elseif idx > 1 && xq >= x[idx-1]
            idx -= 1
            hint[] = idx
            return idx
        end
        if xq <= x[1]
            hint[] = 1
            return 1
        elseif xq >= x[n]
            hint[] = n_cells
            return n_cells
        end
        lo = 1
        hi = n_cells
        while hi - lo > 1
            mid = (lo + hi) >>> 1
            if x[mid] <= xq
                lo = mid
            else
                hi = mid
            end
        end
        idx = xq >= x[hi] ? hi : lo
        hint[] = idx
        return idx
    end
end

@inline function _series_weights(h::Float64, inv_h::Float64, dL::Float64)
    t = dL * inv_h
    scale = h * h * (1.0 / 6.0)
    @static if VERSION < v"1.12" && Base.JLOptions().check_bounds == 1
        c = scale * fma(-t, t, t)
        return 1.0 - t, t, fma(c, t, -2.0 * c), fma(-c, t, -c)
    else
        c = scale * ((-t) * t + t)
        return 1.0 - t, t, fma(c, t, -2.0 * c), (-c) * t + (-c)
    end
end

@inline function _series_value(weights, yL, yR, zL, zR)
    wyL, wyR, wzL, wzR = weights
    @static if Base.JLOptions().check_bounds == 1
        return fma(wyR, yR, fma(wyL, yL, fma(wzR, zR, wzL * zL)))
    elseif VERSION < v"1.12"
        return fma(wyR, yR, wyL * yL + fma(wzL, zL, wzR * zR))
    else
        return fma(wyR, yR, wyL * yL + (wzR * zR + wzL * zL))
    end
end

@inline function _eval_fbnce_3ch(
    base::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    col::Int, bhat::Float64, dhat::Float64,
    lambda::Float64, hint::Base.RefValue{Int}
)
    cx = base.cache.x
    if cx isa FastInterpolations._CachedVector{Float64,Float64}
        idxL = _locate_nonuniform_cell(cx.inner, lambda, hint)
        idxR = idxL + 1
        @inbounds begin
            h = cx.h[idxL]
            inv_h = cx.inv_h[idxL]
            dL = lambda - cx.inner[idxL]
            weights = _series_weights(h, inv_h, dL)
            y = base.y
            z = base.z
            wb = bhat * _series_value(weights, y[idxL, 1], y[idxR, 1], z[idxL, 1], z[idxR, 1])
            wd = dhat * _series_value(weights, y[idxL, 2], y[idxR, 2], z[idxL, 2], z[idxR, 2])
            fl = _series_value(weights, y[idxL, col], y[idxR, col], z[idxL, col], z[idxR, col])
        end
        return wb, wd, ComplexF64(fl, 0.0)
    end
    vals = base(lambda; hint=hint)
    @inbounds return bhat * vals[1], dhat * vals[2], ComplexF64(vals[col], 0.0)
end

@inline _eval_fbnce_scalar(
    fb::_SharedHarmonicFbnce{<:FastInterpolations.CubicSeriesInterpolant{Float64,Float64}},
    ::Vector{ComplexF64}, lambda::Float64, hint::Base.RefValue{Int}
) = _eval_fbnce_3ch(fb.base, fb.col, fb.bhat, fb.dhat, lambda, hint)

@inline _eval_fbnce_scalar(
    fb::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    ::Vector{ComplexF64}, lambda::Float64, hint::Base.RefValue{Int}
) = _eval_fbnce_3ch(fb, 3, 1.0, 1.0, lambda, hint)

@inline function _eval_fbnce_scalar(fb, fvals::Vector{ComplexF64}, lambda::Float64, hint::Base.RefValue{Int})
    fb(fvals, lambda; hint=hint)
    @inbounds return real(fvals[1]), real(fvals[2]), fvals[3]
end

# Bounded, lock-guarded pools for pitch- and energy-quadrature scratch workspaces.
struct _PitchScalarScratch
    fbnce_hint::Base.RefValue{Int}
    fvals::Vector{ComplexF64}
    esegbuf::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}
    pts_buf::Vector{Float64}
    psegbuf::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}
end

_PitchScalarScratch() = _PitchScalarScratch(
    Ref(1),
    Vector{ComplexF64}(undef, 3),
    _alloc_energy_segbuf(),
    Vector{Float64}(undef, MAX_ENERGY_BREAKS),
    sizehint!(QuadGK.alloc_segbuf(Float64, ComplexF64, Float64), 64)
)

struct _PitchVectorScratch
    fbnce_hint::Base.RefValue{Int}
    fvals::Vector{ComplexF64}
    esegbuf::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}
    pts_buf::Vector{Float64}
    psegbuf::Vector{QuadGK.Segment{Float64,Vector{ComplexF64},Float64}}
    out_buf::Vector{ComplexF64}
end

_PitchVectorScratch(fvals_len::Int, out_len::Int) = _PitchVectorScratch(
    Ref(1),
    Vector{ComplexF64}(undef, fvals_len),
    _alloc_energy_segbuf(),
    Vector{Float64}(undef, MAX_ENERGY_BREAKS),
    sizehint!(QuadGK.alloc_segbuf(Float64, Vector{ComplexF64}, Float64), 64),
    Vector{ComplexF64}(undef, out_len)
)

const _PITCH_SCALAR_SCRATCH_POOL = _PitchScalarScratch[]
const _PITCH_VECTOR_SCRATCH_POOL = Dict{Tuple{Int,Int},Vector{_PitchVectorScratch}}()
const _PITCH_SCRATCH_LOCK = ReentrantLock()
const _PITCH_SCRATCH_MAX_SEGS = 2048
const _PITCH_VECTOR_MAX_KEYS = 16
const _PITCH_SCRATCH_HITS = Threads.Atomic{Int}(0)

_reset_pitch_scratch_hits!() = (_PITCH_SCRATCH_HITS[] = 0)

function _reset_pitch_caches!()
    lock(_PITCH_SCRATCH_LOCK) do
        empty!(_PITCH_SCALAR_SCRATCH_POOL)
        empty!(_PITCH_VECTOR_SCRATCH_POOL)
    end
    _reset_pitch_scratch_hits!()
    return nothing
end

function _checkout_pitch_scalar_scratch!()::_PitchScalarScratch
    scr = lock(_PITCH_SCRATCH_LOCK) do
        if !isempty(_PITCH_SCALAR_SCRATCH_POOL)
            Threads.atomic_add!(_PITCH_SCRATCH_HITS, 1)
            return pop!(_PITCH_SCALAR_SCRATCH_POOL)
        end
        return nothing
    end
    if scr === nothing
        return _PitchScalarScratch()
    end
    scr.fbnce_hint[] = 1
    return scr
end

function _checkin_pitch_scalar_scratch!(scr::_PitchScalarScratch)
    if length(scr.esegbuf) > _PITCH_SCRATCH_MAX_SEGS || length(scr.psegbuf) > _PITCH_SCRATCH_MAX_SEGS
        return nothing
    end
    lock(_PITCH_SCRATCH_LOCK) do
        length(_PITCH_SCALAR_SCRATCH_POOL) < max(8, 2 * Threads.nthreads()) &&
            push!(_PITCH_SCALAR_SCRATCH_POOL, scr)
    end
    return nothing
end

function _checkout_pitch_vector_scratch!(fvals_len::Int, out_len::Int)::_PitchVectorScratch
    key = (fvals_len, out_len)
    scr = lock(_PITCH_SCRATCH_LOCK) do
        bucket = get(_PITCH_VECTOR_SCRATCH_POOL, key, nothing)
        if bucket !== nothing && !isempty(bucket)
            Threads.atomic_add!(_PITCH_SCRATCH_HITS, 1)
            return pop!(bucket)
        end
        return nothing
    end
    if scr === nothing
        scr = _PitchVectorScratch(fvals_len, out_len)
    end
    scr.fbnce_hint[] = 1
    fill!(scr.out_buf, zero(ComplexF64))
    return scr
end

function _checkin_pitch_vector_scratch!(fvals_len::Int, out_len::Int, scr::_PitchVectorScratch)
    if length(scr.esegbuf) > _PITCH_SCRATCH_MAX_SEGS || length(scr.psegbuf) > _PITCH_SCRATCH_MAX_SEGS
        return nothing
    end
    # Drop vector-valued segment payloads so large matrix-path segments do not stay pinned.
    empty!(scr.psegbuf)
    key = (fvals_len, out_len)
    lock(_PITCH_SCRATCH_LOCK) do
        bucket = get(_PITCH_VECTOR_SCRATCH_POOL, key, nothing)
        if bucket === nothing
            length(_PITCH_VECTOR_SCRATCH_POOL) >= _PITCH_VECTOR_MAX_KEYS && return nothing
            bucket = _PitchVectorScratch[]
            _PITCH_VECTOR_SCRATCH_POOL[key] = bucket
        end
        length(bucket) < max(4, Threads.nthreads()) && push!(bucket, scr)
    end
    return nothing
end

"""
    PitchGARParams

Parameters for the GAR pitch-angle integrand; `fbnce(λ)` returns [ωb, ωd, f₁, f₂, ...].
`nutype_id`/`f0type_id` are resolved once per pitch integration, and `esegbuf`/`pts_buf` are
per-call reusable energy-integral workspaces checked out from the bounded pitch scratch pool.
"""
struct PitchGARParams{F}
    wn::Float64        # density gradient diamagnetic drift frequency
    wt::Float64        # temperature gradient diamagnetic drift frequency
    we::Float64        # electric precession frequency
    nuk::Float64       # effective collision frequency
    bobmax::Float64    # trapped-passing boundary (B₀/Bmax)
    epsr::Float64      # inverse aspect ratio
    q::Float64         # safety factor
    ell::Int           # bounce harmonic
    n::Int             # toroidal mode number
    psi::Float64       # normalized flux
    method::String     # method label
    nutype_id::Int     # collision operator type code (see `_NUTYPE_IDS`)
    f0type_id::Int     # distribution function type code (see `_F0TYPE_IDS`)
    nufac::Float64     # collisionality scaling factor
    qt::Bool           # heat flux flag
    fuse_passing_energy::Bool  # opt-in fused co+counter passing GK15 single-heap energy integral
    energy_atol::Float64
    energy_rtol::Float64
    rex::Float64       # real part multiplier for resonance operator
    imx::Float64       # imaginary part multiplier for resonance operator
    nqty::Int          # number of flux quantities to integrate
    fbnce::F           # CubicSeriesInterpolant: fbnce(λ) → [wb, wd, f₁, ...] (typed for stability)
    fbnce_hint::Base.RefValue{Int}  # sticky bracket-search hint for fbnce(λ)
    fvals::Vector{ComplexF64}    # reusable buffer for the in-place fbnce(fvals, λ) evaluation; must be complex — the wt-path fbnce carries complex op_wmats data
    esegbuf::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}  # reusable energy-integral QuadGK segment buffer
    pts_buf::Vector{Float64}     # reusable energy breakpoint buffer (length MAX_ENERGY_BREAKS)
end

# Callable structs keep the QuadGK kernels free of capturing boxes / allocations.
struct PitchKernelScalar{P}
    p::P
end

struct PitchKernelVector{P}
    p::P
end

struct PitchKernelWT{P}
    p::P
end

function _pitch_energy_integral(lambda::Float64, wb::Float64, wd::Float64,
    p::PitchGARParams)::ComplexF64
    is_circulating = lambda <= p.bobmax
    leff = is_circulating ? Float64(p.ell) + p.n * p.q : Float64(p.ell)
    nueff = is_circulating ? p.nuk : p.nuk / (2 * p.epsr)

    if is_circulating
        pk_co = EnergyKernelParams(p.wn, p.wt, p.we, wd, wb, nueff, leff, p.n,
            p.nufac, p.qt, p.nutype_id, p.f0type_id)
        if p.fuse_passing_energy
            return _integrate_energy_co_counter_fast(pk_co, p.energy_atol, p.energy_rtol, p.esegbuf, p.pts_buf)
        end
        pk_counter = EnergyKernelParams(p.wn, p.wt, p.we, wd, -wb, nueff, leff, p.n,
            p.nufac, p.qt, p.nutype_id, p.f0type_id)
        return _integrate_energy_fast(pk_co, p.energy_atol, p.energy_rtol, p.esegbuf, p.pts_buf) +
               _integrate_energy_fast(pk_counter, p.energy_atol, p.energy_rtol, p.esegbuf, p.pts_buf)
    end

    pk = EnergyKernelParams(p.wn, p.wt, p.we, wd, wb, nueff, leff, p.n,
        p.nufac, p.qt, p.nutype_id, p.f0type_id)
    return _integrate_energy_fast(pk, p.energy_atol, p.energy_rtol, p.esegbuf, p.pts_buf)
end

function _pitch_gar_scalar_value(lambda::Float64, p::PitchGARParams)::ComplexF64
    wb, wd, fl = _eval_fbnce_scalar(p.fbnce, p.fvals, lambda, p.fbnce_hint)
    xint = _pitch_energy_integral(lambda, wb, wd, p)
    xint_decomposed = complex(p.rex * real(xint), p.imx * imag(xint))
    return fl * xint_decomposed
end

@noinline (f::PitchKernelScalar)(lambda::Float64)::ComplexF64 =
    _pitch_gar_scalar_value(lambda, f.p)

@noinline (f::PitchKernelVector)(out::Vector{ComplexF64}, lambda::Float64) =
    _pitch_gar_kernel_quadgk!(out, lambda, f.p)

@noinline (f::PitchKernelWT)(out::Vector{ComplexF64}, lambda::Float64) =
    _pitch_gar_kernel_quadgk_wt!(out, lambda, f.p)

@noinline function _run_pitch_quadgk_scalar(params::PitchGARParams, lambda_min::Float64,
    bobmax_clip::Float64, lambda_max::Float64, pitch_atol::Float64, pitch_rtol::Float64,
    psegbuf::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}})::ComplexF64
    kernel = PitchKernelScalar(params)
    I, E = if lambda_min < bobmax_clip < lambda_max
        quadgk(kernel, lambda_min, bobmax_clip, lambda_max;
            atol=pitch_atol, rtol=pitch_rtol, segbuf=psegbuf)
    else
        quadgk(kernel, lambda_min, lambda_max;
            atol=pitch_atol, rtol=pitch_rtol, segbuf=psegbuf)
    end
    check_inner_quadrature(I, E, pitch_atol, pitch_rtol, "pitch")
    return I
end

@noinline function _run_pitch_quadgk_vector(params::PitchGARParams,
    buf::Vector{ComplexF64}, psegbuf::Vector{QuadGK.Segment{Float64,Vector{ComplexF64},Float64}},
    lambda_min::Float64, bobmax_clip::Float64, lambda_max::Float64,
    pitch_atol::Float64, pitch_rtol::Float64)
    kernel! = PitchKernelVector(params)
    I, E = if lambda_min < bobmax_clip < lambda_max
        quadgk!(kernel!, buf, lambda_min, bobmax_clip, lambda_max;
            atol=pitch_atol, rtol=pitch_rtol, segbuf=psegbuf)
    else
        quadgk!(kernel!, buf, lambda_min, lambda_max;
            atol=pitch_atol, rtol=pitch_rtol, segbuf=psegbuf)
    end
    check_inner_quadrature(I, E, pitch_atol, pitch_rtol, "pitch")
    return copy(I)
end

# Scalar-return pitch integration reusing pooled `_PitchScalarScratch` (zero per-call buffer allocs).
function _integrate_pitch_gar_scalar(
    wn::Float64, wt::Float64, we::Float64, nuk::Float64,
    bobmax::Float64, epsr::Float64, q::Float64,
    fbnce, ell::Int, n::Int,
    rex::Float64, imx::Float64, psi::Float64, method::String;
    nutype::String="harmonic", f0type::String="maxwellian",
    nufac::Float64=1.0, qt::Bool=false,
    energy_atol::Float64=1e-9, energy_rtol::Float64=1e-6,
    pitch_atol::Float64=1e-9, pitch_rtol::Float64=1e-6,
    fuse_passing_energy::Bool=false
)::ComplexF64
    scr = _checkout_pitch_scalar_scratch!()
    ok = false
    try
        params = PitchGARParams(
            wn, wt, we, nuk, bobmax, epsr, q, ell, n, psi, method,
            _nutype_id(nutype), _f0type_id(f0type), nufac, qt, fuse_passing_energy,
            energy_atol, energy_rtol,
            rex, imx, 1, fbnce, scr.fbnce_hint,
            scr.fvals, scr.esegbuf, scr.pts_buf)
        lambda_min, lambda_max = _fbnce_lambda_bounds(fbnce)
        bobmax_clip = clamp(bobmax, lambda_min, lambda_max)
        I = _run_pitch_quadgk_scalar(params, lambda_min, bobmax_clip, lambda_max,
            pitch_atol, pitch_rtol, scr.psegbuf)
        ok = true
        return I
    finally
        ok && _checkin_pitch_scalar_scratch!(scr)
    end
end


"""
    integrate_pitch_gar_quadgk(wn, wt, we, nuk, bobmax, epsr, q, fbnce, fbnce_norm,
                                nqty, ell, n, rex, imx, psi, method; ...) → Vector{ComplexF64}

Integrate the kinetic resonance operator over pitch angle λ using adaptive
Gauss-Kronrod quadrature. Uses `QuadGK.quadgk!` with an in-place ComplexF64
kernel buffer; for `nqty == 1` it uses scalar `quadgk` with a pooled scalar
segment buffer instead.

The fbnce interpolant returns [ωb, ωd, f₁, f₂, ...] at each λ, where:

  - f₁ = ωb|δJ|²/ro² (scalar torque)
  - f₂:end = ωb·W_outer_products/ro² (kinetic matrix elements, if present)

Splits the domain at the trapped/passing boundary so Gauss-Kronrod resolves
the kink in leff = ell + n*q (circulating) → ell (trapped). One `quadgk!`
call writes all `nqty` complex quantities per λ-evaluation.

# Returns

  - `Vector{ComplexF64}` of length nqty: integrated pitch-angle results
"""
function integrate_pitch_gar_quadgk(
    wn::Float64, wt::Float64, we::Float64, nuk::Float64,
    bobmax::Float64, epsr::Float64, q::Float64,
    fbnce, fbnce_norm::Vector{Float64},
    nqty::Int, ell::Int, n::Int,
    rex::Float64, imx::Float64, psi::Float64, method::String;
    nutype::String="harmonic", f0type::String="maxwellian",
    nufac::Float64=1.0, qt::Bool=false,
    energy_atol::Float64=1e-9, energy_rtol::Float64=1e-6,
    pitch_atol::Float64=1e-9, pitch_rtol::Float64=1e-6,
    fuse_passing_energy::Bool=false
)
    if nqty == 1
        I = _integrate_pitch_gar_scalar(
            wn, wt, we, nuk, bobmax, epsr, q, fbnce, ell, n, rex, imx, psi, method;
            nutype, f0type, nufac, qt, energy_atol, energy_rtol, pitch_atol, pitch_rtol,
            fuse_passing_energy)
        return ComplexF64[I]
    end

    fvals_len = 2 + nqty
    scr = _checkout_pitch_vector_scratch!(fvals_len, nqty)
    ok = false
    try
        params = PitchGARParams(
            wn, wt, we, nuk, bobmax, epsr, q, ell, n, psi, method,
            _nutype_id(nutype), _f0type_id(f0type), nufac, qt, fuse_passing_energy,
            energy_atol, energy_rtol,
            rex, imx, nqty, fbnce, scr.fbnce_hint,
            scr.fvals, scr.esegbuf, scr.pts_buf)
        lambda_min, lambda_max = _fbnce_lambda_bounds(fbnce)
        bobmax_clip = clamp(bobmax, lambda_min, lambda_max)
        res = _run_pitch_quadgk_vector(params, scr.out_buf, scr.psegbuf,
            lambda_min, bobmax_clip, lambda_max, pitch_atol, pitch_rtol)
        ok = true
        return res
    finally
        ok && _checkin_pitch_vector_scratch!(fvals_len, nqty, scr)
    end
end


"""
    _pitch_gar_kernel_quadgk!(out::Vector{ComplexF64}, lambda, p::PitchGARParams)

In-place complex-valued kernel for `quadgk!`. Writes `out[i] = fvals[i+2] * xint_decomposed`
for i in 1..nqty. QuadGK natively handles ComplexF64.
"""
function _pitch_gar_kernel_quadgk!(out::Vector{ComplexF64}, lambda, p::PitchGARParams)
    p.fbnce(p.fvals, lambda; hint=p.fbnce_hint)
    wb = real(p.fvals[1])
    wd = real(p.fvals[2])
    xint = _pitch_energy_integral(lambda, wb, wd, p)
    xint_decomposed = complex(p.rex * real(xint), p.imx * imag(xint))

    @inbounds for i in 1:p.nqty
        out[i] = p.fvals[i+2] * xint_decomposed
    end
    return nothing
end


"""
    integrate_pitch_gar_quadgk_wt(wn, wt, we, nuk, bobmax, epsr, q, fbnce, fbnce_norm,
                                   nqty, ell, n, psi, method; ...) → Vector{ComplexF64}

Dual-output variant for the kinetic-matrix path: one pitch integration, sharing each energy integral, yields
both the wmm half (rex=0, imx=1; Fortran kwmat) and the tmm half (rex=1, imx=0; Fortran ktmat).

Returns a length-`2*nqty` packed buffer `[wmm | tmm]`.
"""
function integrate_pitch_gar_quadgk_wt(
    wn::Float64, wt::Float64, we::Float64, nuk::Float64,
    bobmax::Float64, epsr::Float64, q::Float64,
    fbnce, fbnce_norm::Vector{Float64},
    nqty::Int, ell::Int, n::Int,
    psi::Float64, method::String;
    nutype::String="harmonic", f0type::String="maxwellian",
    nufac::Float64=1.0, qt::Bool=false,
    energy_atol::Float64=1e-9, energy_rtol::Float64=1e-6,
    pitch_atol::Float64=1e-9, pitch_rtol::Float64=1e-6,
    fuse_passing_energy::Bool=false
)
    fvals_len = 2 + nqty
    out_len = 2 * nqty
    scr = _checkout_pitch_vector_scratch!(fvals_len, out_len)
    ok = false
    try
        # rex/imx unused in the dual kernel; carry 1.0 placeholders for the struct.
        params = PitchGARParams(
            wn, wt, we, nuk, bobmax, epsr, q, ell, n, psi, method,
            _nutype_id(nutype), _f0type_id(f0type), nufac, qt, fuse_passing_energy,
            energy_atol, energy_rtol,
            1.0, 1.0, nqty, fbnce, scr.fbnce_hint,
            scr.fvals, scr.esegbuf, scr.pts_buf)

        lambda_min, lambda_max = _fbnce_lambda_bounds(fbnce)
        bobmax_clip = clamp(bobmax, lambda_min, lambda_max)
        kernel! = PitchKernelWT(params)
        I, E = if lambda_min < bobmax_clip < lambda_max
            quadgk!(kernel!, scr.out_buf, lambda_min, bobmax_clip, lambda_max;
                atol=pitch_atol, rtol=pitch_rtol, segbuf=scr.psegbuf)
        else
            quadgk!(kernel!, scr.out_buf, lambda_min, lambda_max;
                atol=pitch_atol, rtol=pitch_rtol, segbuf=scr.psegbuf)
        end
        check_inner_quadrature(I, E, pitch_atol, pitch_rtol, "pitch")
        res = copy(I)
        ok = true
        return res
    finally
        ok && _checkin_pitch_vector_scratch!(fvals_len, out_len, scr)
    end
end


"""
    _pitch_gar_kernel_quadgk_wt!(out::Vector{ComplexF64}, lambda, p::PitchGARParams)

Dual-output pitch kernel. Fills a length-`2*nqty` buffer:
out[1:nqty]          — fwmm half: `fvals * complex(0, imag(xint))`
out[nqty+1:2*nqty]   — ftmm half: `fvals * complex(real(xint), 0)`

One energy integration per λ; both halves share it.
"""
function _pitch_gar_kernel_quadgk_wt!(out::Vector{ComplexF64}, lambda, p::PitchGARParams)
    p.fbnce(p.fvals, lambda; hint=p.fbnce_hint)
    wb = real(p.fvals[1])
    wd = real(p.fvals[2])
    xint = _pitch_energy_integral(lambda, wb, wd, p)

    xint_w = complex(0.0, imag(xint))   # fwmm: rex=0, imx=1
    xint_t = complex(real(xint), 0.0)   # ftmm: rex=1, imx=0

    nq = p.nqty
    @inbounds for i in 1:nq
        f = p.fvals[i+2]
        out[i] = f * xint_w
        out[i+nq] = f * xint_t
    end
    return nothing
end
