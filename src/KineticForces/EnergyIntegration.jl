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

# One fixed-order (G7-K15) segment evaluation on (a, b): 15 scalar calls to the caller's `f`, no
# SIMD or vector `exp`, and no heap use beyond the caller-owned result.  The node order and
# accumulation order match QuadGK's `evalrule`, so the adaptive path visits identical points and
# reproduces its roundoff.
@inline function _gk15_segment(f::ResonantIntegrandU, a::Float64, b::Float64)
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

"""
    _gk15_integrate_u(f, pts, npts, atol, rtol, segbuf) → (I, E)

Zero-allocation adaptive integration of the pole-subtracted energy integrand over the sorted
breakpoints `pts[1:npts]`, using the fixed-order scalar G7-K15 rule of `_gk15_segment`
(evaluated exactly as `QuadGK.evalrule` does, with no SIMD or vector `exp`).  Segments live in the
caller-owned `segbuf`, reusing its capacity across λ evaluations; when `segbuf === nothing` a
one-shot buffer sized for the initial segments is allocated instead.

The control flow mirrors `QuadGK.do_quadgk` + `QuadGK.adapt` + `QuadGK.resum` exactly: `I, E` are
summed once from the initial panels, an early return handles the already-converged case, and the
refinement loop tracks the rolling `I, E` (popped error subtracted, children added) without any
internal re-sum.  Only after the loop exits (converged, out of evaluations, or an unresolvable
segment) is the exact panel sum recomputed, so both the panel count and `(I, E)` match QuadGK's.
"""
function _gk15_integrate_u(f::ResonantIntegrandU, pts::Vector{Float64}, npts::Int,
    atol::Float64, rtol::Float64, segbuf)
    segs = segbuf === nothing ?
        Vector{QuadGK.Segment{Float64,ComplexF64,Float64}}(undef, max(npts - 1, 1)) : segbuf
    nseg = npts - 1
    nseg >= 1 || return zero(ComplexF64), 0.0
    resize!(segs, nseg)
    @inbounds for i in 1:nseg
        segs[i] = _gk15_segment(f, pts[i], pts[i+1])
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
        s1 = _gk15_segment(f, s.a, mid)
        s2 = _gk15_segment(f, mid, s.b)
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
    _integrate_energy_fast(p::EnergyKernelParams, atol, rtol, segbuf, pts_buf) → ComplexF64

Zero-allocation energy integral used by the pitch kernel.  All parameters are primitive
(`isbits`), `pts_buf` is a caller-owned length-`MAX_ENERGY_BREAKS` breakpoint workspace, and
`segbuf` should come from [`_alloc_energy_segbuf`](@ref) so the smooth → narrow-pole transition
does not grow the segment array; repeated λ evaluations then allocate nothing.
"""
@noinline function _integrate_energy_fast(p::EnergyKernelParams, atol::Float64, rtol::Float64,
    segbuf=nothing, pts_buf=nothing)::ComplexF64
    # CGL has no resonance denominator and no pole — integrate the physical
    # x-space integrand directly over the half line (QuadGK maps [0,∞) itself).
    if p.f0type_id == 3
        val, err = quadgk(CGLIntegrandX(p), 0.0, Inf; atol=atol, rtol=rtol, segbuf=segbuf)
        check_inner_quadrature(val, err, atol, rtol, "CGL energy")
        return val
    end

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

    # Physical integrand N(x)·exp(-x)/(i·Ω) minus the subtracted pole parts, in u = √x.
    f = ResonantIntegrandU(p, npole, xp1, xp2, r1, r2)
    u_max = sqrt(X_ENERGY_MAX)

    # Breakpoints: each pole's real part, plus ±2 and ±10 widths around a narrow pole, in u.
    pts = pts_buf === nothing ? Vector{Float64}(undef, MAX_ENERGY_BREAKS) : pts_buf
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
    smooth_val, err = _gk15_integrate_u(f, pts, npts, atol, rtol, segbuf)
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
