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
    PitchGARParams

Parameters for the GAR pitch-angle integrand; `fbnce(λ)` returns [ωb, ωd, f₁, f₂, ...].
`nutype_id`/`f0type_id` are resolved once per pitch integration, and `esegbuf`/`pts_buf` are
per-call reusable energy-integral workspaces (never shared across threads).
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
    p.fbnce(p.fvals, lambda; hint=p.fbnce_hint)
    wb = real(p.fvals[1])
    wd = real(p.fvals[2])
    xint = _pitch_energy_integral(lambda, wb, wd, p)
    xint_decomposed = complex(p.rex * real(xint), p.imx * imag(xint))
    return p.fvals[3] * xint_decomposed
end

@noinline (f::PitchKernelScalar)(lambda::Float64)::ComplexF64 =
    _pitch_gar_scalar_value(lambda, f.p)

@noinline (f::PitchKernelVector)(out::Vector{ComplexF64}, lambda::Float64) =
    _pitch_gar_kernel_quadgk!(out, lambda, f.p)

@noinline (f::PitchKernelWT)(out::Vector{ComplexF64}, lambda::Float64) =
    _pitch_gar_kernel_quadgk_wt!(out, lambda, f.p)

@noinline function _run_pitch_quadgk_scalar(params::PitchGARParams, lambda_min::Float64,
    bobmax_clip::Float64, lambda_max::Float64, pitch_atol::Float64, pitch_rtol::Float64)
    kernel = PitchKernelScalar(params)
    psegbuf = QuadGK.alloc_segbuf(Float64, ComplexF64, Float64)
    I, E = if lambda_min < bobmax_clip < lambda_max
        quadgk(kernel, lambda_min, bobmax_clip, lambda_max;
            atol=pitch_atol, rtol=pitch_rtol, segbuf=psegbuf)
    else
        quadgk(kernel, lambda_min, lambda_max;
            atol=pitch_atol, rtol=pitch_rtol, segbuf=psegbuf)
    end
    check_inner_quadrature(I, E, pitch_atol, pitch_rtol, "pitch")
    return ComplexF64[I]
end

@noinline function _run_pitch_quadgk_vector(params::PitchGARParams, nqty::Int, lambda_min::Float64,
    bobmax_clip::Float64, lambda_max::Float64, pitch_atol::Float64, pitch_rtol::Float64)
    buf = zeros(ComplexF64, nqty)
    kernel! = PitchKernelVector(params)
    psegbuf = QuadGK.alloc_segbuf(Float64, Vector{ComplexF64}, Float64)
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


"""
    integrate_pitch_gar_quadgk(wn, wt, we, nuk, bobmax, epsr, q, fbnce, fbnce_norm,
                                nqty, ell, n, rex, imx, psi, method; ...) → Vector{ComplexF64}

Integrate the kinetic resonance operator over pitch angle λ using adaptive
Gauss-Kronrod quadrature. Uses `QuadGK.quadgk!` with an in-place ComplexF64
kernel buffer; for `nqty == 1` it uses scalar `quadgk` with a reusable scalar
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
    pitch_atol::Float64=1e-9, pitch_rtol::Float64=1e-6
)
    params = PitchGARParams(
        wn, wt, we, nuk, bobmax, epsr, q, ell, n, psi, method,
        _nutype_id(nutype), _f0type_id(f0type), nufac, qt,
        energy_atol, energy_rtol,
        rex, imx, nqty, fbnce, Ref(1),
        Vector{ComplexF64}(undef, 2 + nqty),
        QuadGK.alloc_segbuf(Float64, ComplexF64, Float64),
        Vector{Float64}(undef, MAX_ENERGY_BREAKS))

    lambda_min = first(fbnce.cache.x)
    lambda_max = last(fbnce.cache.x)

    # Split domain at trapped/passing boundary so Gauss-Kronrod resolves
    # the kink in leff = ell + n*q (circulating) → ell (trapped).
    bobmax_clip = clamp(bobmax, lambda_min, lambda_max)
    if nqty == 1
        return _run_pitch_quadgk_scalar(params, lambda_min, bobmax_clip, lambda_max, pitch_atol, pitch_rtol)
    end
    return _run_pitch_quadgk_vector(params, nqty, lambda_min, bobmax_clip, lambda_max, pitch_atol, pitch_rtol)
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
    pitch_atol::Float64=1e-9, pitch_rtol::Float64=1e-6
)
    # rex/imx unused in the dual kernel; carry 1.0 placeholders for the struct.
    params = PitchGARParams(
        wn, wt, we, nuk, bobmax, epsr, q, ell, n, psi, method,
        _nutype_id(nutype), _f0type_id(f0type), nufac, qt,
        energy_atol, energy_rtol,
        1.0, 1.0, nqty, fbnce, Ref(1),
        Vector{ComplexF64}(undef, 2 + nqty),
        QuadGK.alloc_segbuf(Float64, ComplexF64, Float64),
        Vector{Float64}(undef, MAX_ENERGY_BREAKS))

    lambda_min = first(fbnce.cache.x)
    lambda_max = last(fbnce.cache.x)

    bobmax_clip = clamp(bobmax, lambda_min, lambda_max)
    buf = zeros(ComplexF64, 2 * nqty)
    kernel! = PitchKernelWT(params)
    psegbuf = QuadGK.alloc_segbuf(Float64, Vector{ComplexF64}, Float64)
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
