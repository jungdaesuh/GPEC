using StaticArrays: SVector

"""
    EnergyIntegration

Energy-space integration for the kinetic resonance operator; the integrand is
[Logan, Park, et al., Phys. Plasmas, 2013] Eq. (8). The integral over x = E/T runs over
`[0, X_ENERGY_MAX]`: resonance poles are removed analytically (Sokhotski-Plemelj) and the smooth
remainder is integrated with QuadGK in u = √x. The collisionless case is the exact ν→0 limit.
"""

"""
    EnergyParams

Parameters for the energy integrand evaluation.
"""
struct EnergyParams
    wn::Float64       # density gradient diamagnetic drift frequency
    wt::Float64       # temperature gradient diamagnetic drift frequency
    we::Float64       # electric precession frequency
    wd::Float64       # magnetic precession frequency
    wb::Float64       # bounce frequency / sqrt(x)
    nuk::Float64      # effective Krook collision frequency
    leff::Float64     # effective bounce harmonic
    n::Int            # toroidal mode number
    nutype::String    # collision operator type
    f0type::String    # distribution function type
    nufac::Float64    # collisionality scaling factor
    qt::Bool          # heat flux calculation flag
    nutype_id::Int    # `nutype` as an integer code (see `_NUTYPE_IDS`), for the hot loop
    f0type_id::Int    # `f0type` as an integer code (see `_F0TYPE_IDS`)
end

const _NUTYPE_IDS = Dict("zero" => 1, "small" => 2, "krook" => 3, "harmonic" => 4)
const _F0TYPE_IDS = Dict("maxwellian" => 1, "park" => 2, "cgl" => 3)

@inline function _nutype_id(s::String)::Int
    id = get(_NUTYPE_IDS, s, 0)
    id == 0 && error("nutype must be zero, small, krook, or harmonic")
    return id
end

@inline function _f0type_id(s::String)::Int
    id = get(_F0TYPE_IDS, s, 0)
    id == 0 && error("f0type must be maxwellian, park, or cgl")
    return id
end

function EnergyParams(wn, wt, we, wd, wb, nuk, leff, n, nutype::String, f0type::String, nufac, qt)
    return EnergyParams(wn, wt, we, wd, wb, nuk, leff, n, nutype, f0type, nufac, qt,
        _nutype_id(nutype), _f0type_id(f0type))
end

"""
    EnergyKernelParams

Internal `isbits` mirror of [`EnergyParams`] carrying only primitive fields.  It is constructed
once per pitch integration (not per λ), so the hot energy integral performs no `String` dispatch
or `Dict` lookup and allocates nothing.
"""
struct EnergyKernelParams
    wn::Float64
    wt::Float64
    we::Float64
    wd::Float64
    wb::Float64
    nuk::Float64
    leff::Float64
    n::Int
    nufac::Float64
    qt::Bool
    nutype_id::Int
    f0type_id::Int
end

@inline EnergyKernelParams(p::EnergyKernelParams) = p
@inline EnergyKernelParams(p::EnergyParams) = EnergyKernelParams(
    p.wn, p.wt, p.we, p.wd, p.wb, p.nuk, p.leff, p.n, p.nufac, p.qt,
    p.nutype_id, p.f0type_id)

const _AnyEnergyParams = Union{EnergyParams,EnergyKernelParams}

@assert isbitstype(EnergyKernelParams)

"""
    _energy_collision_frequency(x::Float64, p::_AnyEnergyParams) → Float64

Collision frequency ν(x) at normalized energy x = E/T.

  - `"zero"`: collisionless (ν = 0)
  - `"small"`: 1e-5 * |we|, a positive Krook width for either rotation direction
  - `"krook"`: unmodified Krook operator
  - `"harmonic"`: (1 + (l/2)²) * krook * x^(-3/2)
"""
@inline function _energy_collision_frequency(x::Float64, p::_AnyEnergyParams)::Float64
    id = p.nutype_id
    nux = if id == 1
        0.0
    elseif id == 2
        1e-5 * abs(p.we)
    elseif id == 3
        p.nuk
    else
        x <= 0.0 ? floatmax(Float64) : p.nuk * (1 + 0.25 * p.leff^2) / (x * sqrt(x))
    end
    return p.nufac * nux
end

# Same as `_energy_collision_frequency`, but in u = √x so the harmonic operator needs no sqrt.
@inline function _energy_collision_frequency_u(u::Float64, x::Float64, p::_AnyEnergyParams)::Float64
    id = p.nutype_id
    nux = if id == 1
        0.0
    elseif id == 2
        1e-5 * abs(p.we)
    elseif id == 3
        p.nuk
    else
        u <= 0.0 ? floatmax(Float64) : p.nuk * (1 + 0.25 * p.leff^2) / (x * u)
    end
    return p.nufac * nux
end

"""
    _energy_numerator(x::Float64, p::_AnyEnergyParams) → ComplexF64

Numerator N(x) of the energy integrand, **without** the resonance denominator
and **without** the Maxwellian weight exp(-x). The physical x-space integrand is
N(x)·exp(-x)/denom(x); the residue at a pole uses N(x_res)·exp(-x_res).

For CGL there is no resonance denominator: N_cgl = x^2.5 / (i·n).
"""
@inline function _energy_numerator(x::Float64, p::_AnyEnergyParams)::ComplexF64
    x25 = x * x * sqrt(x)   # x^2.5
    id = p.f0type_id
    fx = if id == 1
        ComplexF64((p.we + p.wn + p.wt * (x - 1.5)) * x25)
    elseif id == 2
        ComplexF64((p.we + p.wn + p.wt * 2) * x25)
    else
        complex(0.0, -x25 / p.n)   # x^2.5 / (i*n)
    end
    if p.qt
        fx *= (x - 2.5)
    end
    return fx
end

"""
    _energy_numerator_deriv(x::Float64, p::_AnyEnergyParams) → ComplexF64

x-derivative dN/dx of `_energy_numerator`, used for the analytic regular-part
limit at a real-axis (ν=0) resonance pole. CGL is excluded — the real-pole path
never carries a CGL numerator (CGL has no pole).
"""
@inline function _energy_numerator_deriv(x::Float64, p::_AnyEnergyParams)::ComplexF64
    sx = sqrt(x)
    x15 = x * sx            # x^1.5
    x25 = x * x15           # x^2.5
    if p.f0type_id == 1
        a = p.we + p.wn + p.wt * (x - 1.5)
        nn = ComplexF64(a * x25)
        dn = ComplexF64(p.wt * x25 + a * 2.5 * x15)   # d/dx[(…)·x^2.5]
    elseif p.f0type_id == 2
        a = p.we + p.wn + p.wt * 2
        nn = ComplexF64(a * x25)
        dn = ComplexF64(a * 2.5 * x15)
    else
        error("_energy_numerator_deriv supports maxwellian and park")
    end
    return p.qt ? dn * (x - 2.5) + nn : dn   # d/dx[N·(x-2.5)] = N′·(x-2.5) + N
end

# Fast division by real denominator components (a + i b) uses a single reciprocal of
# `a² + b²`, provably exact whenever every nonzero operand lies in `[1e-70, 1e70]`:
# then `d2 ∈ [1e-140, 2e140]` and all products stay strictly normal, so no component can
# overflow, underflow or go subnormal. Anything outside that band (worst cases included)
# falls straight through to Julia's native complex division. An exact zero denominator
# returns a non-finite value so the caller's regular-part limit branch fires.
const _FAST_DIV_LO = 1e-70
const _FAST_DIV_HI = 1e70
@inline function _in_safe_div_range(x::Float64)::Bool
    ax = abs(x)
    return (ax == 0.0) | ((_FAST_DIV_LO <= ax) & (ax <= _FAST_DIV_HI))
end

@inline function _fast_real_div_complex(num_re::Float64, a::Float64, b::Float64)::ComplexF64
    if (a == 0.0) & (b == 0.0)
        return ComplexF64(num_re / 0.0, 0.0)
    end
    if _in_safe_div_range(a) & _in_safe_div_range(b) & _in_safe_div_range(num_re)
        inv_d2 = num_re / (a * a + b * b)
        return ComplexF64(a * inv_d2, -b * inv_d2)
    end
    return ComplexF64(num_re, 0.0) / complex(a, b)
end

@inline function _fast_complex_div(c::ComplexF64, a::Float64, b::Float64)::ComplexF64
    if (a == 0.0) & (b == 0.0)
        return ComplexF64(NaN, NaN)
    end
    cr = real(c)
    ci = imag(c)
    if _in_safe_div_range(a) & _in_safe_div_range(b) & _in_safe_div_range(cr) & _in_safe_div_range(ci)
        inv_d2 = 1.0 / (a * a + b * b)
        return ComplexF64((cr * a + ci * b) * inv_d2, (ci * a - cr * b) * inv_d2)
    end
    return c / complex(a, b)
end

"""
    _energy_integrand_real(x::Float64, p::_AnyEnergyParams) → ComplexF64

Physical energy integrand in x-space, N(x)·exp(-x)/denom(x), evaluated on the
real axis. Used both by the production integral (`integrate_energy` via
`_integrate_energy_resonant`) and for diagnostics (`evaluate_energy_integrand`).
"""
@inline function _energy_integrand_real(x::Float64, p::_AnyEnergyParams)::ComplexF64
    sqx = sqrt(x)
    nux = _energy_collision_frequency(x, p)
    # Resonance denominator: i*(l_eff*wb*sqrt(x) + n*(we + wd*x)) - nu
    denom = complex(-nux, p.leff * p.wb * sqx + p.n * (p.we + p.wd * x))
    emx = exp(-x)
    if p.f0type_id == 3
        # CGL has no resonance denominator.
        fx = complex(0.0, -x * x * sqx * emx / p.n)
        return p.qt ? (x - 2.5) * fx : fx
    end
    return _energy_numerator(x, p) * emx / denom
end

# Direct evaluation in u = √x: x = u² and sqx = u, so the QuadGK hot loop has no sqrt(x)
# calls.  The maxwellian/park resonance denominator is divided with `_fast_real_div_complex`.
@inline function _energy_integrand_real_u(u::Float64, p::_AnyEnergyParams)::ComplexF64
    x = u * u
    emx = exp(-x)
    x25 = x * x * u
    if p.f0type_id == 3
        fx = complex(0.0, -x25 * emx / p.n)
        return p.qt ? (x - 2.5) * fx : fx
    end
    num_re = if p.f0type_id == 1
        (p.we + p.wn + p.wt * (x - 1.5)) * x25
    else
        (p.we + p.wn + p.wt * 2) * x25
    end
    if p.qt
        num_re *= (x - 2.5)
    end
    num_re *= emx
    nux = _energy_collision_frequency_u(u, x, p)
    omega = p.leff * p.wb * u + p.n * (p.we + p.wd * x)
    return _fast_real_div_complex(num_re, -nux, omega)
end

"""
    energy_integrand_scalar(x::Float64, p::EnergyParams) → ComplexF64

Evaluate the physical energy integrand N(x)·exp(-x)/denom(x) at normalized
energy x = E/T. Implements [Logan, Park, et al., Phys. Plasmas, 2013] Eq. (8).
"""
energy_integrand_scalar(x::Float64, p::EnergyParams)::ComplexF64 = _energy_integrand_real(x, p)

"""
    _find_resonance_energies_2(leff, wb, n, we, wd) → (nroots, r1, r2)

Zero-allocation core of [`find_resonance_energies`](@ref): the positive real roots
x = s² of the quadratic n·wd·s² + leff·wb·s + n·we = 0, with unused roots set to 0.0.
"""
@inline function _find_resonance_energies_2(leff::Float64, wb::Float64, n::Int,
    we::Float64, wd::Float64)::Tuple{Int,Float64,Float64}
    a = n * wd
    b = leff * wb
    c = n * we
    if abs(a) < SINGULAR_EPS
        # Linear case: b·s + c = 0
        abs(b) < SINGULAR_EPS && return (0, 0.0, 0.0)
        s = -c / b
        s > 0.0 && return (1, s^2, 0.0)
        return (0, 0.0, 0.0)
    end
    disc = b^2 - 4 * a * c
    disc < 0.0 && return (0, 0.0, 0.0)
    sd = sqrt(disc)
    s1 = (-b + sd) / (2 * a)
    s2 = (-b - sd) / (2 * a)
    if s1 > 0.0
        if s2 > 0.0
            return (2, s1^2, s2^2)
        end
        return (1, s1^2, 0.0)
    elseif s2 > 0.0
        return (1, s2^2, 0.0)
    end
    return (0, 0.0, 0.0)
end

"""
    find_resonance_energies(leff, wb, n, we, wd) → Vector{Float64}

Real positive energies x_res where the resonance condition vanishes:

    Ω(x) = leff·wb·√x + n·(we + wd·x) = 0

With s = √x this is the quadratic n·wd·s² + leff·wb·s + n·we = 0. Returns the
x = s² values for the positive real roots (the locations of the resonance
poles of the energy integrand).
"""
function find_resonance_energies(leff::Float64, wb::Float64, n::Int, we::Float64, wd::Float64)::Vector{Float64}
    nroots, r1, r2 = _find_resonance_energies_2(leff, wb, n, we, wd)
    roots = Float64[]
    nroots >= 1 && push!(roots, r1)
    nroots >= 2 && push!(roots, r2)
    return roots
end

# Upper limit of the real-x energy integral. Integrand and poles decay as x^p·exp(-x)
# (p ≤ 3.5); at x=100 the tail is ~1e-37, far below any quadrature tolerance.
const X_ENERGY_MAX = 100.0
# A pole whose collisional width ν/Ω′ is below this fraction of its position gets width-scaled
# breakpoints (±2, ±10 widths) so the quadrature's first pass already resolves it; poles beyond
# NARROW_POLE_XMAX sit under the Maxwellian tail (x^3.5·e^-x < 1e-6) and are not worth the panels.
const NARROW_POLE_FRACTION = 0.05
const NARROW_POLE_XMAX = 25.0
# Most breakpoints one energy integral can carry: two ends, two poles, four width points per pole.
const MAX_ENERGY_BREAKS = 12

"""
    _alloc_energy_segbuf(cap::Int=128) -> Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}

Allocate a reusable QuadGK segment buffer with capacity for at least `cap` segments.  A smooth
pitch point starts from a couple of segments while a narrow-pole point breaks the integral into
up to `MAX_ENERGY_BREAKS − 1` initial segments and then refines further; reserving the capacity up
front keeps that smooth → narrow transition from growing (and thus allocating) the backing array on
the hot path.  `QuadGK.alloc_segbuf` returns a length-1 vector, which
[`_gk15_integrate_u`](@ref) resizes in place.
"""
_alloc_energy_segbuf(cap::Int=128) =
    sizehint!(QuadGK.alloc_segbuf(Float64, ComplexF64, Float64), cap)

"""
    _real_pole_regular_part(xr, p, leff, wb, n, wd) → ComplexF64

Laurent regular part (finite limit at `x → x_res`) of the pole-subtracted
real-axis (ν=0) integrand `N(x)·exp(-x)/(i·Ω(x)) − R/(x − x_res)`, with
`Ω(x) = leff·wb·√x + n·(we+wd·x)` and `R = N(x_res)·exp(-x_res)/(i·Ω′)`.

Writing `h(x) = N(x)·exp(-x)`, the limit is
`[h′(x_res) − h(x_res)·Ω″/(2Ω′)] / (i·Ω′)`, with `h′ = (N′ − N)·exp(-x)`,
`Ω′ = leff·wb/(2√x) + n·wd`, `Ω″ = −leff·wb/(4·x^{3/2})`.
"""
@inline function _real_pole_regular_part(xr::Float64, p::_AnyEnergyParams, leff::Float64,
    wb::Float64, n::Int, wd::Float64)::ComplexF64
    sx = sqrt(xr)
    op = leff * wb / (2.0 * sx) + n * wd          # Ω′(x_res)
    opp = -leff * wb / (4.0 * xr * sx)            # Ω″(x_res)
    nn = _energy_numerator(xr, p)                 # N(x_res)
    dn = _energy_numerator_deriv(xr, p)           # N′(x_res)
    return exp(-xr) * ((dn - nn) - nn * opp / (2.0 * op)) / (im * op)
end

"""
    ResonantIntegrandU

`isbits` callable for the pole-subtracted energy integrand in u = √x.  Keeping the poles and
residues in fixed fields (rather than vectors) makes the QuadGK hot loop allocation-free.
"""
struct ResonantIntegrandU
    p::EnergyKernelParams
    npole::Int
    xp1::ComplexF64
    xp2::ComplexF64
    r1::ComplexF64
    r2::ComplexF64
end

@assert isbitstype(ResonantIntegrandU)

"""
    ResonantCoCounterIntegrandU

`isbits` callable summing the pole-subtracted co-passing (`+wb`) and counter-passing (`-wb`)
energy integrands in `u = √x`. Used as the exact scalar fallback for fused circulating-orbit
GK15 segments.
"""
struct ResonantCoCounterIntegrandU
    f_co::ResonantIntegrandU
    f_ctr::ResonantIntegrandU
end

@assert isbitstype(ResonantCoCounterIntegrandU)

@inline (f::ResonantCoCounterIntegrandU)(u::Float64)::ComplexF64 = f.f_co(u) + f.f_ctr(u)

@inline function (f::ResonantIntegrandU)(u::Float64)::ComplexF64
    x = u * u
    val = _energy_integrand_real_u(u, f.p)
    if f.npole >= 1
        val -= _fast_complex_div(f.r1, x - real(f.xp1), -imag(f.xp1))
    end
    if f.npole == 2
        val -= _fast_complex_div(f.r2, x - real(f.xp2), -imag(f.xp2))
    end
    # At a ν=0 pole Ω rounds to 0 and the physical term is 0/0; substitute the nearest
    # pole's analytic regular-part limit, keeping the other (finite) pole subtraction.
    if !isfinite(val)
        if f.npole == 2 && abs(x - real(f.xp2)) < abs(x - real(f.xp1))
            val = _real_pole_regular_part(real(f.xp2), f.p, f.p.leff, f.p.wb, f.p.n, f.p.wd)
            val -= _fast_complex_div(f.r1, x - real(f.xp1), -imag(f.xp1))
        else
            val = _real_pole_regular_part(real(f.xp1), f.p, f.p.leff, f.p.wb, f.p.n, f.p.wd)
            if f.npole == 2
                val -= _fast_complex_div(f.r2, x - real(f.xp2), -imag(f.xp2))
            end
        end
    end
    return 2.0 * u * val
end

# Exact 15-point Gauss–Kronrod rule on [-1, 1], computed once at module load.  `_GK15_X` holds
# the 7 negative nodes plus the midpoint, `_GK15_W` the 8 Kronrod weights on that half, and
# `_GK15_WG` the 4 embedded Gauss weights (nodes x[2], x[4], x[6], x[8]).
const _GK15_X, _GK15_W, _GK15_WG = let (x, w, wg) = QuadGK.cachedrule(Float64, 7)
    (NTuple{8,Float64}(x), NTuple{8,Float64}(w), NTuple{4,Float64}(wg))
end

"""
    _gk15_segment_scalar(f, a, b) → QuadGK.Segment

Exact scalar G7-K15 evaluation on `(a, b)` using 15 scalar calls to `f` in `QuadGK.evalrule`'s
node and accumulation order, reproducing `QuadGK` roundoff bit-for-bit.  Serves as the exact
fallback for [`_gk15_segment`](@ref) outside the SIMD path's proven-safe domain.
"""
@inline function _gk15_segment_scalar(f::Union{ResonantIntegrandU,ResonantCoCounterIntegrandU}, a::Float64, b::Float64)
    @inbounds begin
        s = 0.5 * (b - a)
        f0 = f(a + s)
        Ig = f0 * _GK15_WG[4]
        Ik = f0 * _GK15_W[8] +
             (f(a + (1 + _GK15_X[7]) * s) + f(a + (1 - _GK15_X[7]) * s)) * _GK15_W[7]
        for i in 1:3
            fg = f(a + (1 + _GK15_X[2i]) * s) + f(a + (1 - _GK15_X[2i]) * s)
            fk = f(a + (1 + _GK15_X[2i-1]) * s) + f(a + (1 - _GK15_X[2i-1]) * s)
            Ig += fg * _GK15_WG[i]
            Ik += fg * _GK15_W[2i] + fk * _GK15_W[2i-1]
        end
        Ik_s = Ik * s
        Ig_s = Ig * s
        E = abs(Ik_s - Ig_s)
        if isnan(E) || isinf(E)
            throw(DomainError(a + s, "integrand produced $E in the interval ($a, $b)"))
        end
        return QuadGK.Segment(a, b, Ik_s, E)
    end
end

"""
    _fast_exp_neg(x::Float64) → Float64

Cody–Waite degree-13 polynomial approximation of `exp(-x)` on `[0, 700]`, evaluated with a
4-level Estrin tree of `muladd` (FMA) instructions so the critical path is 4 FMA latencies
instead of 13 while preserving exact `_fast_exp_neg(0.0) === 1.0` and `< 4e-16` (< 2 ulp)
relative error against 50-digit `exp(-x)`.  The caller guarantees `0 ≤ x = u² ≤ 26² = 676`,
hence `k ≤ 976` and the power-of-two `scale` exponent stays in `[47, 1023]`: never subnormal
and never overflowing.
"""
@inline function _fast_exp_neg(x::Float64)::Float64
    inv_ln2 = 1.4426950408889634
    ln2_hi = 0.6931471803691238
    ln2_lo = 1.9082149292705877e-10
    kf = round(x * inv_ln2)
    r = muladd(kf, ln2_lo, muladd(kf, ln2_hi, -x))
    r2 = r * r
    r4 = r2 * r2
    r8 = r4 * r4
    p01 = muladd(r, 1.0, 1.0)
    p23 = muladd(r, 1.0 / 6.0, 0.5)
    p45 = muladd(r, 1.0 / 120.0, 1.0 / 24.0)
    p67 = muladd(r, 1.0 / 5040.0, 1.0 / 720.0)
    p89 = muladd(r, 1.0 / 362880.0, 1.0 / 40320.0)
    p1011 = muladd(r, 1.0 / 39916800.0, 1.0 / 3628800.0)
    p1213 = muladd(r, 1.0 / 6227020800.0, 1.0 / 479001600.0)
    q0 = muladd(r2, p23, p01)
    q1 = muladd(r2, p67, p45)
    q2 = muladd(r2, p1011, p89)
    s0 = muladd(r4, q1, q0)
    s1 = muladd(r4, p1213, q2)
    p = muladd(r8, s1, s0)
    ki = unsafe_trunc(Int64, kf)
    scale = reinterpret(Float64, (Int64(1023) - ki) << 52)
    return p * scale
end

# 16-lane padded G7-K15 tables: `_GK15_1PX16` holds `1 + x_k` so `u = a + _GK15_1PX16[k] * s`
# matches the scalar rule's `a + (1 ± x_k) * s` node positions bit-for-bit (critical near narrow
# poles where a 1-ulp node shift scales as 1/width).  Lanes 1..7 are the negative nodes, lane 8
# the midpoint, lanes 9..15 the mirrored positive nodes and lane 16 a zero-weight padding duplicate
# of the midpoint.  The padding lets the compiler emit two clean 8-lane AVX-512 chains; the final
# lane contributes exactly `0.0 * finite = 0.0`.
const _GK15_1PX16 = SVector{16,Float64}(
    1.0 + _GK15_X[1], 1.0 + _GK15_X[2], 1.0 + _GK15_X[3], 1.0 + _GK15_X[4],
    1.0 + _GK15_X[5], 1.0 + _GK15_X[6], 1.0 + _GK15_X[7], 1.0,
    1.0 - _GK15_X[7], 1.0 - _GK15_X[6], 1.0 - _GK15_X[5], 1.0 - _GK15_X[4],
    1.0 - _GK15_X[3], 1.0 - _GK15_X[2], 1.0 - _GK15_X[1], 1.0)
const _GK15_WK16 = SVector{16,Float64}(
    _GK15_W[1], _GK15_W[2], _GK15_W[3], _GK15_W[4], _GK15_W[5], _GK15_W[6], _GK15_W[7], _GK15_W[8],
    _GK15_W[7], _GK15_W[6], _GK15_W[5], _GK15_W[4], _GK15_W[3], _GK15_W[2], _GK15_W[1], 0.0)
const _GK15_WG16 = SVector{16,Float64}(
    0.0, _GK15_WG[1], 0.0, _GK15_WG[2], 0.0, _GK15_WG[3], 0.0, _GK15_WG[4],
    0.0, _GK15_WG[3], 0.0, _GK15_WG[2], 0.0, _GK15_WG[1], 0.0, 0.0)

# SIMD path domain: `u ∈ [0, 26]` keeps `x = u² ≤ 676 < 700` and `k ≤ 976` in `_fast_exp_neg`.
const _SIMD_UMAX = 26.0
const _SIMD_D_LO = 1e-140
const _SIMD_D_HI = 1e140

# Fast ComplexF64 modulus for SIMD error/norm checks: uses a single `sqrt(re² + im²)` when
# `re² + im² ∈ [_SIMD_D_LO, _SIMD_D_HI]` (or exact zero), falling back to `hypot` otherwise.
@inline function _fast_abs_complex(z::ComplexF64)::Float64
    zr = real(z)
    zi = imag(z)
    z2 = zr * zr + zi * zi
    return ((_SIMD_D_LO <= z2 <= _SIMD_D_HI) | ((zr == 0.0) & (zi == 0.0))) ? sqrt(z2) : hypot(zr, zi)
end

# Panel-invariant precomputed scalars for `_gk15_segment_simd`, validated once per energy integral.
struct _GK15SimdPrecomp
    ok::Bool
    is_maxw::Bool
    qt::Bool
    wn_we::Float64
    wt::Float64
    wn_we2::Float64
    we::Float64
    wd::Float64
    n_f::Float64
    leff_wb::Float64
    a_d::Float64
    a_d2::Float64
    xp1_r::Float64
    dy1::Float64
    dy1_sq::Float64
    r1_r::Float64
    r1_i::Float64
    r1i_dy1::Float64
    r1r_dy1::Float64
    xp2_r::Float64
    dy2::Float64
    dy2_sq::Float64
    r2_r::Float64
    r2_i::Float64
    r2i_dy2::Float64
    r2r_dy2::Float64
end

@assert isbitstype(_GK15SimdPrecomp)

@inline function _prep_gk15_simd(f::ResonantIntegrandU, ::Val{NP}, ::Val{HARM})::_GK15SimdPrecomp where {NP,HARM}
    bad_ret = _GK15SimdPrecomp(false, false, false,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    p = f.p
    (p.f0type_id == 1 || p.f0type_id == 2) || return bad_ret
    nuid = p.nutype_id
    (1 <= nuid <= 4) || return bad_ret
    wn = p.wn
    wt = p.wt
    we = p.we
    wd = p.wd
    leff = p.leff
    wb = p.wb
    nuk = p.nuk
    nufac = p.nufac
    n = p.n
    (isfinite(wn) && isfinite(wt) && isfinite(we) && isfinite(wd) && isfinite(leff) &&
     isfinite(wb) && isfinite(nuk) && isfinite(nufac)) || return bad_ret
    n_f = Float64(n)
    leff_wb = leff * wb
    wn_we = we + wn
    wn_we2 = wn_we + 2.0 * wt
    (isfinite(leff_wb) && isfinite(wn_we) && isfinite(wn_we2) &&
     isfinite(n_f * we) && isfinite(n_f * wd)) || return bad_ret
    a_d = if HARM
        -(nufac * nuk * (1 + 0.25 * leff * leff))
    elseif nuid == 1
        -(nufac * 0.0)
    elseif nuid == 2
        -(nufac * (1e-5 * abs(we)))
    else
        -(nufac * nuk)
    end
    (isfinite(a_d) && _in_safe_div_range(a_d)) || return bad_ret
    a_d2 = a_d * a_d
    xp1_r = 0.0; dy1 = 0.0; dy1_sq = 0.0; r1_r = 0.0; r1_i = 0.0; r1i_dy1 = 0.0; r1r_dy1 = 0.0
    if NP >= 1
        xp1_r = real(f.xp1)
        xp1_i = imag(f.xp1)
        r1_r = real(f.r1)
        r1_i = imag(f.r1)
        (isfinite(xp1_r) && _in_safe_div_range(xp1_r) && isfinite(xp1_i) &&
         _in_safe_div_range(xp1_i) && isfinite(r1_r) && _in_safe_div_range(r1_r) &&
         isfinite(r1_i) && _in_safe_div_range(r1_i)) || return bad_ret
        dy1 = -xp1_i
        dy1_sq = dy1 * dy1
        r1i_dy1 = r1_i * dy1
        r1r_dy1 = r1_r * dy1
    end
    xp2_r = 0.0; dy2 = 0.0; dy2_sq = 0.0; r2_r = 0.0; r2_i = 0.0; r2i_dy2 = 0.0; r2r_dy2 = 0.0
    if NP >= 2
        xp2_r = real(f.xp2)
        xp2_i = imag(f.xp2)
        r2_r = real(f.r2)
        r2_i = imag(f.r2)
        (isfinite(xp2_r) && _in_safe_div_range(xp2_r) && isfinite(xp2_i) &&
         _in_safe_div_range(xp2_i) && isfinite(r2_r) && _in_safe_div_range(r2_r) &&
         isfinite(r2_i) && _in_safe_div_range(r2_i)) || return bad_ret
        dy2 = -xp2_i
        dy2_sq = dy2 * dy2
        r2i_dy2 = r2_i * dy2
        r2r_dy2 = r2_r * dy2
    end
    return _GK15SimdPrecomp(true, p.f0type_id == 1, p.qt,
        wn_we, wt, wn_we2, we, wd, n_f, leff_wb, a_d, a_d2,
        xp1_r, dy1, dy1_sq, r1_r, r1_i, r1i_dy1, r1r_dy1,
        xp2_r, dy2, dy2_sq, r2_r, r2_i, r2i_dy2, r2r_dy2)
end

"""
    _gk15_segment_simd(f, a, b) → (ok, seg)

16-lane SIMD evaluation of the fixed-order G7-K15 rule on `(a, b)`.  Returns `ok = false`
(and a dummy segment) whenever the panel leaves the fast path's proven-safe domain: CGL,
non-finite parameters/residues, `u > 26`, a vanishing harmonic denominator, or any quantity
outside the `_FAST_DIV_*` / `_SIMD_D_*` bands.  The caller then falls back to the exact
scalar [`_gk15_segment_scalar`](@ref).  Nodes, weights and accumulation order are those of
the padded 16-lane tables; per-panel results agree with the scalar rule within `rtol < 1e-13`,
not bit-for-bit.
"""
@inline function _gk15_segment_simd(f::ResonantIntegrandU, a::Float64, b::Float64)
    np = f.npole
    if f.p.nutype_id == 4
        np == 0 && return _gk15_segment_simd(f, a, b, Val(0), Val(true))
        np == 1 && return _gk15_segment_simd(f, a, b, Val(1), Val(true))
        np == 2 && return _gk15_segment_simd(f, a, b, Val(2), Val(true))
    else
        np == 0 && return _gk15_segment_simd(f, a, b, Val(0), Val(false))
        np == 1 && return _gk15_segment_simd(f, a, b, Val(1), Val(false))
        np == 2 && return _gk15_segment_simd(f, a, b, Val(2), Val(false))
    end
    return false, QuadGK.Segment{Float64,ComplexF64,Float64}(a, b, zero(ComplexF64), 0.0)
end

@inline function _gk15_segment_simd(f::ResonantIntegrandU, a::Float64, b::Float64,
    ::Val{NP}, ::Val{HARM})::Tuple{Bool,QuadGK.Segment{Float64,ComplexF64,Float64}} where {NP,HARM}
    pre = _prep_gk15_simd(f, Val(NP), Val(HARM))
    return _gk15_segment_simd_pre(pre, a, b, Val(NP), Val(HARM))
end

@inline function _gk15_segment_simd_pre(pre::_GK15SimdPrecomp, a::Float64, b::Float64,
    ::Val{NP}, ::Val{HARM})::Tuple{Bool,QuadGK.Segment{Float64,ComplexF64,Float64}} where {NP,HARM}
    dummy = QuadGK.Segment{Float64,ComplexF64,Float64}(a, b, zero(ComplexF64), 0.0)
    pre.ok || return false, dummy
    (0.0 <= a && a < b && b <= _SIMD_UMAX) || return false, dummy
    s = 0.5 * (b - a)
    # For harmonic ν = ν_c / u³, keep u³ >= _FAST_DIV_LO on the leftmost node so clearing u³
    # together with `_in_safe_div_range(num_re)` / `_in_safe_div_range(b_d)` guarantees no
    # nonzero product (`num_re * u³`, `b_d * u³`) can underflow to 0.0 (since 1e-140 >> floatmin).
    if HARM
        u_lo = a + (1.0 + _GK15_X[1]) * s
        (u_lo * u_lo * u_lo >= _FAST_DIV_LO) || return false, dummy
    end
    is_maxw = pre.is_maxw
    qt = pre.qt
    wn_we = pre.wn_we
    wt = pre.wt
    wn_we2 = pre.wn_we2
    we = pre.we
    wd = pre.wd
    n_f = pre.n_f
    leff_wb = pre.leff_wb
    a_d = pre.a_d
    a_d2 = pre.a_d2
    xp1_r = pre.xp1_r; dy1_sq = pre.dy1_sq; r1_r = pre.r1_r; r1_i = pre.r1_i; r1i_dy1 = pre.r1i_dy1; r1r_dy1 = pre.r1r_dy1
    xp2_r = pre.xp2_r; dy2_sq = pre.dy2_sq; r2_r = pre.r2_r; r2_i = pre.r2_i; r2i_dy2 = pre.r2i_dy2; r2r_dy2 = pre.r2r_dy2

    ik_re = 0.0
    ik_im = 0.0
    ig_re = 0.0
    ig_im = 0.0
    term_norm = 0.0
    unsafe = false
    @inbounds @simd ivdep for k in 1:16
        u = a + _GK15_1PX16[k] * s
        x = u * u
        emx = _fast_exp_neg(x)
        x25 = x * x * u
        num_re = (ifelse(is_maxw, wn_we + wt * (x - 1.5), wn_we2)) * x25
        num_re = ifelse(qt, num_re * (x - 2.5), num_re) * emx
        b_d = leff_wb * u + n_f * (we + wd * x)
        if HARM
            # Multiply numerator and denominator by u³ = x·u: eliminates ν_c / u³ division.
            u3 = x * u
            b_eff = b_d * u3
            num_eff = num_re * u3
        else
            b_eff = b_d
            num_eff = num_re
        end
        d2 = a_d2 + b_eff * b_eff
        bad = !(d2 >= _SIMD_D_LO) | !(d2 <= _SIMD_D_HI) | !_in_safe_div_range(num_eff) |
              !_in_safe_div_range(b_eff) |
              (HARM & (!_in_safe_div_range(num_re) | !_in_safe_div_range(b_d)))
        inv_d2 = num_eff / ifelse(d2 >= _SIMD_D_LO, d2, 1.0)
        vr = a_d * inv_d2
        vi = -b_eff * inv_d2
        w2 = 2.0 * u
        wk = _GK15_WK16[k]
        if NP >= 1
            lane_norm = abs(vr) + abs(vi)
            dx1 = x - xp1_r
            d1 = dx1 * dx1 + dy1_sq
            bad |= !(d1 >= _SIMD_D_LO) | !(d1 <= _SIMD_D_HI) | !_in_safe_div_range(dx1)
            id1 = 1.0 / ifelse(d1 >= _SIMD_D_LO, d1, 1.0)
            p1_r = (r1_r * dx1 + r1i_dy1) * id1
            p1_i = (r1_i * dx1 - r1r_dy1) * id1
            lane_norm += abs(p1_r) + abs(p1_i)
            vr -= p1_r
            vi -= p1_i
            if NP >= 2
                dx2 = x - xp2_r
                d2p = dx2 * dx2 + dy2_sq
                bad |= !(d2p >= _SIMD_D_LO) | !(d2p <= _SIMD_D_HI) | !_in_safe_div_range(dx2)
                id2 = 1.0 / ifelse(d2p >= _SIMD_D_LO, d2p, 1.0)
                p2_r = (r2_r * dx2 + r2i_dy2) * id2
                p2_i = (r2_i * dx2 - r2r_dy2) * id2
                lane_norm += abs(p2_r) + abs(p2_i)
                vr -= p2_r
                vi -= p2_i
            end
            term_norm = muladd(lane_norm * w2, wk, term_norm)
        end
        v_re = vr * w2
        v_im = vi * w2
        ik_re = muladd(v_re, wk, ik_re)
        ik_im = muladd(v_im, wk, ik_im)
        ig_re = muladd(v_re, _GK15_WG16[k], ig_re)
        ig_im = muladd(v_im, _GK15_WG16[k], ig_im)
        unsafe |= bad
    end
    unsafe && return false, dummy
    # Panel-level cancellation check across physical and pole terms (`|phys| + |p1| + |p2|` is ~2x
    # `|phys|` when a pole cancels the physical term, so 400x corresponds to ~200x cancellation,
    # keeping 1-ulp `_fast_exp_neg`/FMA rounding < 1e-13 without tripping on node zeros).
    if NP >= 1 && term_norm > 400.0 * (abs(ik_re) + abs(ik_im))
        return false, dummy
    end
    Ik_s = ComplexF64(ik_re * s, ik_im * s)
    Ig_s = ComplexF64(ig_re * s, ig_im * s)
    E = _fast_abs_complex(Ik_s - Ig_s)
    (isfinite(E) && isfinite(real(Ik_s)) && isfinite(imag(Ik_s))) || return false, dummy
    return true, QuadGK.Segment(a, b, Ik_s, E)
end

# 16-lane fused SIMD G7-K15 segment for circulating co-passing (+wb) + counter-passing (-wb).
# Evaluates shared u, x, _fast_exp_neg(x), x25, num_re, u³, n_f*(we + wd*x) once per lane and
# computes both resonance denominators simultaneously; falls back cleanly to exact scalar
# `_gk15_segment_scalar` whenever either branch leaves the proven-safe SIMD domain.
@inline function _gk15_segment_simd_co_counter_pre(pre::_GK15SimdPrecomp, a::Float64, b::Float64,
    ::Val{NP}, ::Val{HARM})::Tuple{Bool,QuadGK.Segment{Float64,ComplexF64,Float64}} where {NP,HARM}
    dummy = QuadGK.Segment{Float64,ComplexF64,Float64}(a, b, zero(ComplexF64), 0.0)
    pre.ok || return false, dummy
    (0.0 <= a && a < b && b <= _SIMD_UMAX) || return false, dummy
    s = 0.5 * (b - a)
    if HARM
        u_lo = a + (1.0 + _GK15_X[1]) * s
        (u_lo * u_lo * u_lo >= _FAST_DIV_LO) || return false, dummy
    end
    is_maxw = pre.is_maxw
    qt = pre.qt
    wn_we = pre.wn_we
    wt = pre.wt
    wn_we2 = pre.wn_we2
    we = pre.we
    wd = pre.wd
    n_f = pre.n_f
    leff_wb = pre.leff_wb
    a_d = pre.a_d
    a_d2 = pre.a_d2
    xp1_r = pre.xp1_r; dy1_sq = pre.dy1_sq; r1_r = pre.r1_r; r1_i = pre.r1_i; r1i_dy1 = pre.r1i_dy1; r1r_dy1 = pre.r1r_dy1
    xp2_r = pre.xp2_r; dy2_sq = pre.dy2_sq; r2_r = pre.r2_r; r2_i = pre.r2_i; r2i_dy2 = pre.r2i_dy2; r2r_dy2 = pre.r2r_dy2

    ik_re = 0.0
    ik_im = 0.0
    ig_re = 0.0
    ig_im = 0.0
    term_norm = 0.0
    unsafe = false
    @inbounds @simd ivdep for k in 1:16
        u = a + _GK15_1PX16[k] * s
        x = u * u
        emx = _fast_exp_neg(x)
        x25 = x * x * u
        num_re = (ifelse(is_maxw, wn_we + wt * (x - 1.5), wn_we2)) * x25
        num_re = ifelse(qt, num_re * (x - 2.5), num_re) * emx
        n_we_wd = n_f * (we + wd * x)
        lw_u = leff_wb * u
        b_co = n_we_wd + lw_u
        b_ctr = n_we_wd - lw_u
        if HARM
            u3 = x * u
            b_co_eff = b_co * u3
            b_ctr_eff = b_ctr * u3
            num_eff = num_re * u3
        else
            b_co_eff = b_co
            b_ctr_eff = b_ctr
            num_eff = num_re
        end
        d2_co = a_d2 + b_co_eff * b_co_eff
        d2_ctr = a_d2 + b_ctr_eff * b_ctr_eff
        bad = !(d2_co >= _SIMD_D_LO) | !(d2_co <= _SIMD_D_HI) |
              !(d2_ctr >= _SIMD_D_LO) | !(d2_ctr <= _SIMD_D_HI) |
              !_in_safe_div_range(num_eff) |
              !_in_safe_div_range(b_co_eff) | !_in_safe_div_range(b_ctr_eff) |
              (HARM & (!_in_safe_div_range(num_re) | !_in_safe_div_range(b_co) | !_in_safe_div_range(b_ctr)))
        inv_co = num_eff / ifelse(d2_co >= _SIMD_D_LO, d2_co, 1.0)
        inv_ctr = num_eff / ifelse(d2_ctr >= _SIMD_D_LO, d2_ctr, 1.0)
        vr_co = a_d * inv_co
        vi_co = -b_co_eff * inv_co
        vr_ctr = a_d * inv_ctr
        vi_ctr = -b_ctr_eff * inv_ctr
        vr = vr_co + vr_ctr
        vi = vi_co + vi_ctr
        w2 = 2.0 * u
        wk = _GK15_WK16[k]
        if NP >= 1
            lane_norm = abs(vr_co) + abs(vi_co) + abs(vr_ctr) + abs(vi_ctr)
            dx1 = x - xp1_r
            d1 = dx1 * dx1 + dy1_sq
            bad |= !(d1 >= _SIMD_D_LO) | !(d1 <= _SIMD_D_HI) | !_in_safe_div_range(dx1)
            id1 = 1.0 / ifelse(d1 >= _SIMD_D_LO, d1, 1.0)
            p1_r = (r1_r * dx1 + r1i_dy1) * id1
            p1_i = (r1_i * dx1 - r1r_dy1) * id1
            lane_norm += abs(p1_r) + abs(p1_i)
            vr -= p1_r
            vi -= p1_i
            if NP >= 2
                dx2 = x - xp2_r
                d2p = dx2 * dx2 + dy2_sq
                bad |= !(d2p >= _SIMD_D_LO) | !(d2p <= _SIMD_D_HI) | !_in_safe_div_range(dx2)
                id2 = 1.0 / ifelse(d2p >= _SIMD_D_LO, d2p, 1.0)
                p2_r = (r2_r * dx2 + r2i_dy2) * id2
                p2_i = (r2_i * dx2 - r2r_dy2) * id2
                lane_norm += abs(p2_r) + abs(p2_i)
                vr -= p2_r
                vi -= p2_i
            end
            term_norm = muladd(lane_norm * w2, wk, term_norm)
        end
        v_re = vr * w2
        v_im = vi * w2
        ik_re = muladd(v_re, wk, ik_re)
        ik_im = muladd(v_im, wk, ik_im)
        ig_re = muladd(v_re, _GK15_WG16[k], ig_re)
        ig_im = muladd(v_im, _GK15_WG16[k], ig_im)
        unsafe |= bad
    end
    unsafe && return false, dummy
    if NP >= 1 && term_norm > 400.0 * (abs(ik_re) + abs(ik_im))
        return false, dummy
    end
    Ik_s = ComplexF64(ik_re * s, ik_im * s)
    Ig_s = ComplexF64(ig_re * s, ig_im * s)
    E = _fast_abs_complex(Ik_s - Ig_s)
    (isfinite(E) && isfinite(real(Ik_s)) && isfinite(imag(Ik_s))) || return false, dummy
    return true, QuadGK.Segment(a, b, Ik_s, E)
end

@inline function _gk15_segment_co_counter_pre(f::ResonantCoCounterIntegrandU, pre::_GK15SimdPrecomp,
    a::Float64, b::Float64, ::Val{NP}, ::Val{HARM},
    simd_hits::Union{Nothing,Base.RefValue{Int}}=nothing) where {NP,HARM}
    ok, seg = _gk15_segment_simd_co_counter_pre(pre, a, b, Val(NP), Val(HARM))
    if ok
        simd_hits === nothing || (simd_hits[] += 1)
        return seg
    end
    return _gk15_segment_scalar(f, a, b)
end

"""
    _gk15_segment(f, a, b, simd_hits=nothing) → QuadGK.Segment

Fast fixed-order G7-K15 segment evaluation: the 16-lane SIMD path when the panel is inside
its proven-safe domain, otherwise the exact scalar [`_gk15_segment_scalar`](@ref) fallback.
When `simd_hits` is a `RefValue{Int}` it is incremented once per SIMD-evaluated segment
(used by the positive-activation tests); passing `nothing` compiles the counter away.
"""
@inline function _gk15_segment(f::ResonantIntegrandU, a::Float64, b::Float64,
    simd_hits::Union{Nothing,Base.RefValue{Int}}=nothing)
    ok, seg = _gk15_segment_simd(f, a, b)
    if ok
        simd_hits === nothing || (simd_hits[] += 1)
        return seg
    end
    return _gk15_segment_scalar(f, a, b)
end

@inline function _gk15_endpoint_roundoff(a::Float64, b::Float64)
    c = 0.5 * (b - a)
    x1 = _GK15_X[1]
    return a == a + (1 + x1) * c || b == a + (1 - x1) * c
end

# Max-heap on `seg.E`, stored directly in the caller's reusable segment vector.  These are exact
# ports of DataStructures.percolate_down!/percolate_up! with Base.Order.Reverse, which QuadGK
# uses: ties pick the right child (`isless(segs[r], segs[l])` is false), and both directions move
# the hole before writing `x` rather than swapping pairwise.  Matching those details makes equal-
# error ties refine the same segment as QuadGK and keeps panel counts and warnings identical.
@inline function _gk15_percolate_down!(segs::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}},
    i::Int, x::QuadGK.Segment{Float64,ComplexF64,Float64}, len::Int)
    @inbounds while (l = i << 1) <= len
        r = l + 1
        j = r > len || isless(segs[r], segs[l]) ? l : r
        isless(x, segs[j]) || break
        segs[i] = segs[j]
        i = j
    end
    @inbounds segs[i] = x
    return nothing
end

@inline _gk15_percolate_down!(segs::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}},
    i::Int, len::Int=length(segs)) = _gk15_percolate_down!(segs, i, segs[i], len)

@inline function _gk15_percolate_up!(segs::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}},
    i::Int, x::QuadGK.Segment{Float64,ComplexF64,Float64})
    @inbounds while (j = i >>> 1) >= 1
        isless(segs[j], x) || break
        segs[i] = segs[j]
        i = j
    end
    @inbounds segs[i] = x
    return nothing
end

@inline _gk15_percolate_up!(segs::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}, i::Int) =
    _gk15_percolate_up!(segs, i, segs[i])

@inline function _gk15_heapify!(segs::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}})
    @inbounds for i in (length(segs) >>> 1):-1:1
        _gk15_percolate_down!(segs, i)
    end
    return nothing
end

@inline function _gk15_heappop!(segs::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}})
    @inbounds begin
        top = segs[1]
        last = segs[end]
        resize!(segs, length(segs) - 1)
        isempty(segs) || _gk15_percolate_down!(segs, 1, last, length(segs))
        return top
    end
end

@inline function _gk15_heappush!(segs::Vector{QuadGK.Segment{Float64,ComplexF64,Float64}},
    seg::QuadGK.Segment{Float64,ComplexF64,Float64})
    push!(segs, seg)
    _gk15_percolate_up!(segs, length(segs), seg)
    return nothing
end

@inline function _gk15_segment_pre(f::ResonantIntegrandU, pre::_GK15SimdPrecomp,
    a::Float64, b::Float64, ::Val{NP}, ::Val{HARM},
    simd_hits::Union{Nothing,Base.RefValue{Int}}=nothing) where {NP,HARM}
    ok, seg = _gk15_segment_simd_pre(pre, a, b, Val(NP), Val(HARM))
    if ok
        simd_hits === nothing || (simd_hits[] += 1)
        return seg
    end
    return _gk15_segment_scalar(f, a, b)
end

@inline _gk15_eval_segment(::Val{true}, f::ResonantIntegrandU, a::Float64, b::Float64,
    simd_hits) = _gk15_segment(f, a, b, simd_hits)

@inline _gk15_eval_segment(::Val{false}, f::ResonantIntegrandU, a::Float64, b::Float64,
    simd_hits) = _gk15_segment_scalar(f, a, b)

"""
    _gk15_integrate_u(f, pts, npts, atol, rtol, segbuf, simd_hits=nothing) → (I, E)

Zero-allocation adaptive integration of the pole-subtracted energy integrand over the sorted
breakpoints `pts[1:npts]`, using the fixed-order G7-K15 rule of [`_gk15_segment`](@ref) (the
16-lane SIMD path with an exact scalar fallback).  Segments live in the caller-owned `segbuf`,
reusing its capacity across λ evaluations; when `segbuf === nothing` a one-shot buffer sized
for the initial segments is allocated instead.

The control flow mirrors `QuadGK.do_quadgk` + `QuadGK.adapt` + `QuadGK.resum` exactly: `I, E` are
summed once from the initial panels, an early return handles the already-converged case, and the
refinement loop tracks the rolling `I, E` (popped error subtracted, children added) without any
internal re-sum.  Only after the loop exits (converged, out of evaluations, or an unresolvable
segment) is the exact panel sum recomputed.  `_gk15_segment_scalar` reproduces QuadGK's panels
bit-for-bit; the SIMD path agrees per panel within `rtol < 1e-13` (end-to-end adaptive results
remain bounded by the requested quadrature tolerance).  A non-`nothing`
`simd_hits` ref counts SIMD-evaluated segments without touching any global state.
"""
@inline function _gk15_integrate_u(f::ResonantIntegrandU, pts::Vector{Float64}, npts::Int,
    atol::Float64, rtol::Float64, segbuf,
    simd_hits::Union{Nothing,Base.RefValue{Int}}=nothing)::Tuple{ComplexF64,Float64}
    np = f.npole
    if f.p.nutype_id == 4
        np == 0 && return _gk15_integrate_u_simd(f, pts, npts, atol, rtol, segbuf, Val(0), Val(true), simd_hits)
        np == 1 && return _gk15_integrate_u_simd(f, pts, npts, atol, rtol, segbuf, Val(1), Val(true), simd_hits)
        np == 2 && return _gk15_integrate_u_simd(f, pts, npts, atol, rtol, segbuf, Val(2), Val(true), simd_hits)
    else
        np == 0 && return _gk15_integrate_u_simd(f, pts, npts, atol, rtol, segbuf, Val(0), Val(false), simd_hits)
        np == 1 && return _gk15_integrate_u_simd(f, pts, npts, atol, rtol, segbuf, Val(1), Val(false), simd_hits)
        np == 2 && return _gk15_integrate_u_simd(f, pts, npts, atol, rtol, segbuf, Val(2), Val(false), simd_hits)
    end
    return _gk15_integrate_u_impl(f, pts, npts, atol, rtol, segbuf, Val(false), nothing)
end

@inline function _gk15_integrate_u_scalar(f::ResonantIntegrandU, pts::Vector{Float64}, npts::Int,
    atol::Float64, rtol::Float64, segbuf)::Tuple{ComplexF64,Float64}
    return _gk15_integrate_u_impl(f, pts, npts, atol, rtol, segbuf, Val(false), nothing)
end

function _gk15_integrate_u_simd(f::ResonantIntegrandU, pts::Vector{Float64}, npts::Int,
    atol::Float64, rtol::Float64, segbuf, ::Val{NP}, ::Val{HARM},
    simd_hits::Union{Nothing,Base.RefValue{Int}})::Tuple{ComplexF64,Float64} where {NP,HARM}
    pre = _prep_gk15_simd(f, Val(NP), Val(HARM))
    pre.ok || return _gk15_integrate_u_impl(f, pts, npts, atol, rtol, segbuf, Val(false), nothing)
    segs = segbuf === nothing ?
        Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}(undef, max(npts - 1, 1)) : segbuf
    nseg = npts - 1
    nseg >= 1 || return zero(ComplexF64), 0.0
    resize!(segs, nseg)
    @inbounds for i in 1:nseg
        segs[i] = _gk15_segment_pre(f, pre, pts[i], pts[i+1], Val(NP), Val(HARM), simd_hits)
    end
    I = segs[1].I
    E = segs[1].E
    @inbounds for i in 2:nseg
        I += segs[i].I
        E += segs[i].E
    end

    maxevals = 10^7
    numevals = 15 * nseg
    if numevals >= maxevals || E <= atol || E <= rtol * _fast_abs_complex(I)
        return I, E
    end

    _gk15_heapify!(segs)
    while E > atol && E > rtol * _fast_abs_complex(I) && numevals < maxevals
        s = _gk15_heappop!(segs)
        mid = (s.a + s.b) / 2
        if _gk15_endpoint_roundoff(s.a, mid) || _gk15_endpoint_roundoff(mid, s.b)
            _gk15_heappush!(segs, s)
            break
        end
        s1 = _gk15_segment_pre(f, pre, s.a, mid, Val(NP), Val(HARM), simd_hits)
        s2 = _gk15_segment_pre(f, pre, mid, s.b, Val(NP), Val(HARM), simd_hits)
        I = (I - s.I) + s1.I + s2.I
        E = (E - s.E) + s1.E + s2.E
        numevals += 30
        _gk15_heappush!(segs, s1)
        _gk15_heappush!(segs, s2)
    end
    I = segs[1].I
    E = segs[1].E
    @inbounds for i in 2:length(segs)
        I += segs[i].I
        E += segs[i].E
    end
    return I, E
end

function _gk15_integrate_u_co_counter_simd(f::ResonantCoCounterIntegrandU,
    f_union::ResonantIntegrandU, pts::Vector{Float64}, npts::Int,
    atol::Float64, rtol::Float64, segbuf, ::Val{NP}, ::Val{HARM},
    simd_hits::Union{Nothing,Base.RefValue{Int}})::Tuple{ComplexF64,Float64} where {NP,HARM}
    pre = _prep_gk15_simd(f_union, Val(NP), Val(HARM))
    pre.ok || return _gk15_integrate_u_impl(f, pts, npts, atol, rtol, segbuf, Val(false), nothing)
    segs = segbuf === nothing ?
        Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}(undef, max(npts - 1, 1)) : segbuf
    nseg = npts - 1
    nseg >= 1 || return zero(ComplexF64), 0.0
    resize!(segs, nseg)
    @inbounds for i in 1:nseg
        segs[i] = _gk15_segment_co_counter_pre(f, pre, pts[i], pts[i+1], Val(NP), Val(HARM), simd_hits)
    end
    I = segs[1].I
    E = segs[1].E
    @inbounds for i in 2:nseg
        I += segs[i].I
        E += segs[i].E
    end

    maxevals = 10^7
    numevals = 15 * nseg
    if numevals >= maxevals || E <= atol || E <= rtol * _fast_abs_complex(I)
        return I, E
    end

    _gk15_heapify!(segs)
    while E > atol && E > rtol * _fast_abs_complex(I) && numevals < maxevals
        s = _gk15_heappop!(segs)
        mid = (s.a + s.b) / 2
        if _gk15_endpoint_roundoff(s.a, mid) || _gk15_endpoint_roundoff(mid, s.b)
            _gk15_heappush!(segs, s)
            break
        end
        s1 = _gk15_segment_co_counter_pre(f, pre, s.a, mid, Val(NP), Val(HARM), simd_hits)
        s2 = _gk15_segment_co_counter_pre(f, pre, mid, s.b, Val(NP), Val(HARM), simd_hits)
        I = (I - s.I) + s1.I + s2.I
        E = (E - s.E) + s1.E + s2.E
        numevals += 30
        _gk15_heappush!(segs, s1)
        _gk15_heappush!(segs, s2)
    end
    I = segs[1].I
    E = segs[1].E
    @inbounds for i in 2:length(segs)
        I += segs[i].I
        E += segs[i].E
    end
    return I, E
end

@inline _gk15_eval_segment(::Val{false}, f::ResonantCoCounterIntegrandU, a::Float64, b::Float64,
    simd_hits) = _gk15_segment_scalar(f, a, b)

function _gk15_integrate_u_impl(f::Union{ResonantIntegrandU,ResonantCoCounterIntegrandU}, pts::Vector{Float64}, npts::Int,
    atol::Float64, rtol::Float64, segbuf, use_simd::Val{SIMD},
    simd_hits::Union{Nothing,Base.RefValue{Int}})::Tuple{ComplexF64,Float64} where {SIMD}
    segs = segbuf === nothing ?
        Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}(undef, max(npts - 1, 1)) : segbuf
    nseg = npts - 1
    nseg >= 1 || return zero(ComplexF64), 0.0
    resize!(segs, nseg)
    @inbounds for i in 1:nseg
        segs[i] = _gk15_eval_segment(use_simd, f, pts[i], pts[i+1], simd_hits)
    end
    # QuadGK.do_quadgk: resum(f, segs) over the initial panels, in panel order.
    I = segs[1].I
    E = segs[1].E
    @inbounds for i in 2:nseg
        I += segs[i].I
        E += segs[i].E
    end

    maxevals = 10^7
    numevals = 15 * nseg

    # QuadGK.do_quadgk's fast return before heapifying or subdividing.
    if numevals >= maxevals || E <= atol || E <= rtol * abs(I)
        return I, E
    end

    _gk15_heapify!(segs)
    # QuadGK.adapt: no re-sum inside the loop; the rolling (I, E) drives termination.
    while E > atol && E > rtol * abs(I) && numevals < maxevals
        s = _gk15_heappop!(segs)
        mid = (s.a + s.b) / 2
        if _gk15_endpoint_roundoff(s.a, mid) || _gk15_endpoint_roundoff(mid, s.b)
            _gk15_heappush!(segs, s)
            break
        end
        s1 = _gk15_eval_segment(use_simd, f, s.a, mid, simd_hits)
        s2 = _gk15_eval_segment(use_simd, f, mid, s.b, simd_hits)
        I = (I - s.I) + s1.I + s2.I
        E = (E - s.E) + s1.E + s2.E
        numevals += 30
        _gk15_heappush!(segs, s1)
        _gk15_heappush!(segs, s2)
    end
    # QuadGK.resum after adapt returns: the exact sum of the final panels, in heap order.
    I = segs[1].I
    E = segs[1].E
    @inbounds for i in 2:length(segs)
        I += segs[i].I
        E += segs[i].E
    end
    return I, E
end

"""
    CGLIntegrandX

`isbits` callable for the direct x-space CGL integrand (no resonance denominator or pole).
"""
struct CGLIntegrandX
    p::EnergyKernelParams
end

@assert isbitstype(CGLIntegrandX)

@inline (f::CGLIntegrandX)(x::Float64)::ComplexF64 = _energy_integrand_real(x, f.p)

"""
    _energy_poles(p::EnergyKernelParams) → (npole, xp1, xp2, r1, r2, pole_contribution)

Resonance poles `x_pole = x_res − i·ν/Ω′` and residues `R` of the maxwellian/park energy
integrand, plus the analytic add-back `∫₀^xmax R/(x − x_pole) dx`.  Shared by the production
integral and the parity/activation tests so both see identical panels and residues.
"""
@inline function _energy_poles(p::EnergyKernelParams)
    leff = p.leff
    wb = p.wb
    n = p.n
    we = p.we
    wd = p.wd
    nroots, rx1, rx2 = _find_resonance_energies_2(leff, wb, n, we, wd)
    pole_contribution = ComplexF64(0.0)
    npole = 0
    xp1 = ComplexF64(0.0)
    xp2 = ComplexF64(0.0)
    r1 = ComplexF64(0.0)
    r2 = ComplexF64(0.0)

    for k in 1:nroots
        xr = k == 1 ? rx1 : rx2
        # Poles beyond X_ENERGY_MAX (exp(-xr) negligible) lie outside the domain — drop them.
        (xr <= 0.0 || xr >= X_ENERGY_MAX) && continue
        # Ω′(x_res) = d/dx[leff·wb·√x + n·(we + wd·x)]
        omega_prime = leff * wb / (2.0 * sqrt(xr)) + n * wd
        abs(omega_prime) < SINGULAR_EPS && continue
        # Collisions shift the pole off-axis: x_pole = x_res - i·ν/Ω′. Skip if ν overflows
        # (harmonic ν at tiny x_res): pole infinitely broadened, integrand stays smooth.
        pole_offset = _energy_collision_frequency(xr, p) / omega_prime
        isfinite(pole_offset) || continue
        x_pole = complex(xr, -pole_offset)   # signed-zero imag part for ν=0 carries the causal branch
        # Residue of N(x)·exp(-x)/(i·Ω(x)) at x_res, where Ω ≈ Ω′·(x - x_res) near the pole.
        R = _energy_numerator(xr, p) * exp(-xr) / (im * omega_prime)
        # Add-back ∫₀^xmax R/(x - x_pole) dx = R·[log(xmax - x_pole) - log(-x_pole)].
        pole_contribution += R * (log(X_ENERGY_MAX - x_pole) - log(-x_pole))
        if npole == 0
            npole = 1
            xp1 = x_pole
            r1 = R
        else
            npole = 2
            xp2 = x_pole
            r2 = R
        end
    end
    return npole, xp1, xp2, r1, r2, pole_contribution
end

"""
    _energy_breakpoints!(pts, npole, xp1, xp2) → npts

Fill `pts` with the sorted, de-duplicated `u = √x` panel breakpoints: the domain ends, each
pole's real part, and ±2/±10 widths around a narrow pole.  Allocation-free.
"""
@inline function _energy_breakpoints!(pts::Vector{Float64}, npole::Int,
    xp1::ComplexF64, xp2::ComplexF64)::Int
    u_max = sqrt(X_ENERGY_MAX)
    npts = 0
    @inbounds begin
        npts += 1; pts[npts] = 0.0
        npts += 1; pts[npts] = u_max
        for k in 1:npole
            xp = k == 1 ? xp1 : xp2
            xr = real(xp)
            npts += 1; pts[npts] = sqrt(xr)
            w = abs(imag(xp))
            if 0 < w < NARROW_POLE_FRACTION * xr && xr < NARROW_POLE_XMAX
                for d in (-10w, -2w, 2w, 10w)
                    xb = xr + d
                    if 0.0 < xb < X_ENERGY_MAX
                        npts += 1; pts[npts] = sqrt(xb)
                    end
                end
            end
        end
        # Inline insertion sort (npts ≤ MAX_ENERGY_BREAKS) and in-place dedup: no allocations.
        for i in 2:npts
            v = pts[i]
            j = i - 1
            while j >= 1 && pts[j] > v
                pts[j+1] = pts[j]
                j -= 1
            end
            pts[j+1] = v
        end
        m = 0
        for i in 1:npts
            if m == 0 || pts[i] != pts[m]
                m += 1
                pts[m] = pts[i]
            end
        end
        npts = m
    end
    return npts
end

@inline function _gk15_integrate_u_co_counter(f::ResonantCoCounterIntegrandU,
    f_union::ResonantIntegrandU, pts::Vector{Float64}, npts::Int,
    atol::Float64, rtol::Float64, segbuf,
    simd_hits::Union{Nothing,Base.RefValue{Int}}=nothing)::Tuple{ComplexF64,Float64}
    np = f_union.npole
    if f_union.p.nutype_id == 4
        np == 0 && return _gk15_integrate_u_co_counter_simd(f, f_union, pts, npts, atol, rtol, segbuf, Val(0), Val(true), simd_hits)
        np == 1 && return _gk15_integrate_u_co_counter_simd(f, f_union, pts, npts, atol, rtol, segbuf, Val(1), Val(true), simd_hits)
        np == 2 && return _gk15_integrate_u_co_counter_simd(f, f_union, pts, npts, atol, rtol, segbuf, Val(2), Val(true), simd_hits)
    else
        np == 0 && return _gk15_integrate_u_co_counter_simd(f, f_union, pts, npts, atol, rtol, segbuf, Val(0), Val(false), simd_hits)
        np == 1 && return _gk15_integrate_u_co_counter_simd(f, f_union, pts, npts, atol, rtol, segbuf, Val(1), Val(false), simd_hits)
        np == 2 && return _gk15_integrate_u_co_counter_simd(f, f_union, pts, npts, atol, rtol, segbuf, Val(2), Val(false), simd_hits)
    end
    return _gk15_integrate_u_impl(f, pts, npts, atol, rtol, segbuf, Val(false), nothing)
end

"""
    _energy_breakpoints_union!(pts, npole, xp1, xp2) → npts

Sorted, tolerance-deduplicated `u = √x` breakpoints for the fused co+counter passing integral.
Merges adjacent breakpoints whose panel width collapses under G7-K15 endpoint roundoff while
always preserving the exact domain bounds `[0.0, sqrt(X_ENERGY_MAX)]`.
"""
@inline function _energy_breakpoints_union!(pts::Vector{Float64}, npole::Int,
    xp1::ComplexF64, xp2::ComplexF64)::Int
    npts = _energy_breakpoints!(pts, npole, xp1, xp2)
    npts <= 2 && return npts
    u_max = pts[npts]
    m = 1
    @inbounds for i in 2:npts
        if pts[i] != pts[m] && !_gk15_endpoint_roundoff(pts[m], pts[i])
            m += 1
            pts[m] = pts[i]
        end
    end
    @inbounds if m >= 2
        pts[m] = u_max
    else
        m = 2
        pts[2] = u_max
    end
    return m
end

"""
    _integrate_energy_co_counter_fast(pk_co::EnergyKernelParams, atol, rtol, segbuf, pts_buf, simd_hits=nothing) → ComplexF64

Fused circulating-orbit energy integral summing the co-passing (`+wb`) and counter-passing
(`-wb`) branches over a single adaptive G7-K15 heap. Computes union resonance breakpoints from
both branches, subtracts residues from both poles, and evaluates shared `u`, `x`, `exp(-x)`,
numerator, and precession terms once per 16-lane AVX-512 SIMD panel.
"""
@noinline function _integrate_energy_co_counter_fast(pk_co::EnergyKernelParams, atol::Float64, rtol::Float64,
    segbuf=nothing, pts_buf=nothing,
    simd_hits::Union{Nothing,Base.RefValue{Int}}=nothing)::ComplexF64
    if pk_co.f0type_id == 3
        # CGL has no wb dependence: co and counter branches are identical.
        val = _integrate_energy_fast(pk_co, atol, rtol, segbuf, pts_buf, simd_hits)
        return val + val
    end

    pk_ctr = EnergyKernelParams(pk_co.wn, pk_co.wt, pk_co.we, pk_co.wd, -pk_co.wb, pk_co.nuk,
        pk_co.leff, pk_co.n, pk_co.nufac, pk_co.qt, pk_co.nutype_id, pk_co.f0type_id)

    np_co, xp1_co, xp2_co, r1_co, r2_co, contrib_co = _energy_poles(pk_co)
    np_ctr, xp1_ctr, xp2_ctr, r1_ctr, r2_ctr, contrib_ctr = _energy_poles(pk_ctr)

    # Combine poles across +wb and -wb (algebraically np_co + np_ctr <= 2; guard overflow safely).
    np_tot = np_co
    xp1 = xp1_co
    xp2 = xp2_co
    r1 = r1_co
    r2 = r2_co
    overflow = false
    for k in 1:np_ctr
        xp = k == 1 ? xp1_ctr : xp2_ctr
        rk = k == 1 ? r1_ctr : r2_ctr
        if np_tot == 1 && xp == xp1
            r1 += rk
        elseif np_tot == 0
            np_tot = 1
            xp1 = xp
            r1 = rk
        elseif np_tot == 1
            np_tot = 2
            xp2 = xp
            r2 = rk
        else
            overflow = true
            break
        end
    end
    if overflow
        return _integrate_energy_fast(pk_co, atol, rtol, segbuf, pts_buf, simd_hits) +
               _integrate_energy_fast(pk_ctr, atol, rtol, segbuf, pts_buf, simd_hits)
    end

    f_co = ResonantIntegrandU(pk_co, np_co, xp1_co, xp2_co, r1_co, r2_co)
    f_ctr = ResonantIntegrandU(pk_ctr, np_ctr, xp1_ctr, xp2_ctr, r1_ctr, r2_ctr)
    f_cc = ResonantCoCounterIntegrandU(f_co, f_ctr)
    f_union = ResonantIntegrandU(pk_co, np_tot, xp1, xp2, r1, r2)
    pts = pts_buf === nothing ? Vector{Float64}(undef, MAX_ENERGY_BREAKS) : pts_buf
    npts = _energy_breakpoints_union!(pts, np_tot, xp1, xp2)
    smooth_val, err = _gk15_integrate_u_co_counter(f_cc, f_union, pts, npts, atol, rtol, segbuf, simd_hits)
    check_inner_quadrature(smooth_val, err, atol, rtol, "energy")
    return smooth_val + contrib_co + contrib_ctr
end

"""
    _integrate_energy_fast(p::EnergyKernelParams, atol, rtol, segbuf, pts_buf) → ComplexF64

Zero-allocation energy integral used by the pitch kernel.  All parameters are primitive
(`isbits`), `pts_buf` is a caller-owned length-`MAX_ENERGY_BREAKS` breakpoint workspace, and
`segbuf` should come from [`_alloc_energy_segbuf`](@ref) so the smooth → narrow-pole transition
does not grow the segment array; repeated λ evaluations then allocate nothing.  An optional
`simd_hits` ref forwards to [`_gk15_integrate_u`](@ref) for activation testing; `nothing` costs
nothing.
"""
@noinline function _integrate_energy_fast(p::EnergyKernelParams, atol::Float64, rtol::Float64,
    segbuf=nothing, pts_buf=nothing,
    simd_hits::Union{Nothing,Base.RefValue{Int}}=nothing)::ComplexF64
    # CGL has no resonance denominator and no pole — integrate the physical
    # x-space integrand directly over the half line (QuadGK maps [0,∞) itself).
    if p.f0type_id == 3
        val, err = quadgk(CGLIntegrandX(p), 0.0, Inf; atol=atol, rtol=rtol, segbuf=segbuf)
        check_inner_quadrature(val, err, atol, rtol, "CGL energy")
        return val
    end

    npole, xp1, xp2, r1, r2, pole_contribution = _energy_poles(p)
    # Physical integrand N(x)·exp(-x)/(i·Ω) minus the subtracted pole parts, in u = √x.
    f = ResonantIntegrandU(p, npole, xp1, xp2, r1, r2)
    pts = pts_buf === nothing ? Vector{Float64}(undef, MAX_ENERGY_BREAKS) : pts_buf
    npts = _energy_breakpoints!(pts, npole, xp1, xp2)
    smooth_val, err = _gk15_integrate_u(f, pts, npts, atol, rtol, segbuf, simd_hits)
    check_inner_quadrature(smooth_val, err, atol, rtol, "energy")
    return smooth_val + pole_contribution
end

"""
    _integrate_energy_resonant(p, leff, wb, n, we, wd, atol, rtol, segbuf=nothing, pts_buf=nothing) → ComplexF64

Energy integral over real `x ∈ [0, X_ENERGY_MAX]`, as in Fortran PENTRC (energy.f90). Each resonance pole
`x_pole = x_res − i·ν/Ω′` is removed by principal value + residue (Sokhotski-Plemelj) and the smooth remainder is
integrated in `u = √x`. The collisionless case is the exact ν→0⁺ limit: the signed zero of `−pole_offset` carries its
causal branch and the analytic regular-part limit its on-axis `0/0`. Poles narrower than `NARROW_POLE_FRACTION` of
their position get extra breakpoints at ±2 and ±10 widths.
"""
function _integrate_energy_resonant(p::_AnyEnergyParams, leff::Float64, wb::Float64,
    n::Int, we::Float64, wd::Float64,
    atol::Float64, rtol::Float64, segbuf=nothing, pts_buf=nothing)::ComplexF64
    pk = EnergyKernelParams(p.wn, p.wt, we, wd, wb, p.nuk, leff, n,
        p.nufac, p.qt, p.nutype_id, p.f0type_id)
    return _integrate_energy_fast(pk, atol, rtol, segbuf, pts_buf)
end

"""
    integrate_energy(wn, wt, we, wd, wb, nuk, ell, leff, n, psi, lambda, method;
                     nutype="harmonic", f0type="maxwellian", nufac=1.0,
                     qt=false, atol=1e-7, rtol=1e-5) → ComplexF64

Integrate the kinetic resonance operator ∫₀^∞ N(x)·exp(-x)/denom(x) dx over normalized energy x = E/T,
with resonance poles handled by `_integrate_energy_resonant`; CGL has no pole and is integrated directly.

Collision operator types (`nutype`): `"zero"`, `"small"`, `"krook"`, `"harmonic"`.
Distribution function types (`f0type`): `"maxwellian"`, `"park"`, `"cgl"`.
"""
function integrate_energy(wn::Float64, wt::Float64, we::Float64, wd::Float64,
    wb::Float64, nuk::Float64, ell::Int, leff::Float64,
    n::Int, psi::Float64, lambda::Float64, method::String;
    nutype::String="harmonic", f0type::String="maxwellian",
    nufac::Float64=1.0, qt::Bool=false,
    atol::Float64=1e-7, rtol::Float64=1e-5, segbuf=nothing)::ComplexF64

    p = EnergyParams(wn, wt, we, wd, wb, nuk, leff, n,
        nutype, f0type, nufac, qt)

    # One resonant path for any collisionality: pole x_pole = x_res - i·ν/Ω′ (real for ν≡0).
    return _integrate_energy_fast(EnergyKernelParams(p), atol, rtol, segbuf, nothing)
end

"""
    evaluate_energy_integrand(x_grid; wn, wt, we, wd, wb, nuk, leff, n,
                               nutype="harmonic", f0type="maxwellian",
                               nufac=1.0, qt=false) → Vector{ComplexF64}

Diagnostic: evaluate the energy integrand N(x)·exp(-x)/denom(x) (not the integral) at each x = E/T in `x_grid`.

# Example

```julia
x = 10 .^ range(-2; stop=2, length=500)
f = KineticForces.evaluate_energy_integrand(x; wn=1e3, wt=2e3, we=5e4,
    wd=1e2, wb=3e4, nuk=1e3, leff=1.0, n=1)
plot(x, real.(f); xscale=:log10, xlabel="x = E/T", ylabel="Re(integrand)")
```
"""
function evaluate_energy_integrand(x_grid::AbstractVector{Float64};
    wn::Float64, wt::Float64, we::Float64,
    wd::Float64, wb::Float64, nuk::Float64,
    leff::Float64, n::Int,
    nutype::String="harmonic", f0type::String="maxwellian",
    nufac::Float64=1.0, qt::Bool=false)
    p = EnergyParams(wn, wt, we, wd, wb, nuk, leff, n, nutype, f0type, nufac, qt)
    return [energy_integrand_scalar(x, p) for x in x_grid]
end

# Pre-infer the inner scalar QuadGK energy kernel before outer scalar pitch QuadGK compiles,
# preventing nested-QuadGK inference-cycle blowup in Julia 1.13's `append_edges!`.  The buffer
# argument type is the one `_alloc_energy_segbuf()` returns; precompiling the helper too keeps the
# hot-path scratch construction off the first-call compile.
precompile(_alloc_energy_segbuf, (Int,))
precompile(_integrate_energy_fast, (
    EnergyKernelParams, Float64, Float64,
    Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}, Vector{Float64}))
precompile(_integrate_energy_co_counter_fast, (
    EnergyKernelParams, Float64, Float64,
    Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}, Vector{Float64}))
