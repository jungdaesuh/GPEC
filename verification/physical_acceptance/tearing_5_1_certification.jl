# Physical acceptance: full search-region audit of the 5/1 SLAYER tearing response.
#
# The 5/1 surface of `DIIID-like_SLAYER_example` is rebuilt from the per-surface parameters
# stored in the frozen `gpec.h5` (read-only). The audit scans the deck's full Q box at several
# AMR depths and inner-layer ODE tolerances, inventories roots and poles under both the
# production `:threshold` classifier and the `:winding` classifier, and evaluates adaptive
# argument-principle boundary integrals whose phase step is checked to be below π/4 (an
# empirical sampled check for the ODE-evaluated SLAYER residual unless a segmentwise derivative
# bound `deriv_bound` is supplied to certify non-crossing between samples). A synthetic rational
# function with an extra pole above the root is the negative control for the box-winding counter.

using LinearAlgebra
using Statistics
using HDF5

import GeneralizedPerturbedEquilibrium

const _TEAR_EPS = eps(Float64)
const _FROZEN_ROOT = complex(-1.022315329199046, -0.28948151756256324)
const _FROZEN_POLE = complex(-1.361708181611813, -0.34727005143815065)

"""
    slayer_5_1_parameters(h5path) -> NamedTuple

Read the 5/1 `SLAYERParameters` and its already rₛ-referenced Δ′ from the frozen run file.
The stored arrays are treated as exact inputs; nothing in the archive is modified.
"""
function slayer_5_1_parameters(h5path::AbstractString)
    isfile(h5path) || error("tearing: missing $h5path")
    return h5open(h5path, "r") do f
        haskey(f, "Tearing/PerSurface") || error("tearing: $h5path has no Tearing/PerSurface group")
        g = f["Tearing/PerSurface"]
        vals = Dict(String(k) => read(g, k) for k in keys(g))
        n = length(vals["m"])
        params = Vector{GeneralizedPerturbedEquilibrium.Tearing.InnerLayer.SLAYERParameters}(undef, n)
        for i in 1:n
            params[i] = GeneralizedPerturbedEquilibrium.Tearing.InnerLayer.SLAYERParameters(;
                ising=Int(vals["rational_index"][i]), m=Int(vals["m"][i]), n=Int(vals["n"][i]),
                tau=Float64(vals["tau"][i]), lu=Float64(vals["S"][i]),
                c_beta=Float64(vals["c_beta"][i]), D_norm=Float64(vals["D_norm"][i]),
                P_perp=Float64(vals["P_perp"][i]), P_tor=Float64(vals["P_tor"][i]),
                Q_e=Float64(vals["Q_e"][i]), Q_i=Float64(vals["Q_i"][i]),
                iota_e=Float64(vals["iota_e"][i]), tauk=Float64(vals["tau_k"][i]),
                tau_r=Float64(vals["tau_R"][i]), delta_n=Float64(vals["Delta_prime_norm"][i]),
                rs=Float64(vals["rs"][i]), R0=Float64(vals["R0"][i]),
                bt=Float64(vals["bt"][i]), sval_r=Float64(vals["sval_r"][i]),
                dr_val=Float64(vals["D_R"][i]), dgeo_val=Float64(vals["D_geo"][i]),
                eta=Float64(vals["eta"][i]), d_beta=Float64(vals["d_beta"][i]),
                dc_tmp=Float64(vals["D_c_offset"][i]), dc_type=Symbol(vals["D_c_type"][i]),
                k_ref=Float64(vals["k_ref"][i]), alpha_mercier=Float64(vals["alpha_mercier"][i]))
        end
        dp = Matrix{ComplexF64}(read(g, "Delta_prime_matrix_rs"))
        k = findfirst(p -> p.m == 5 && p.n == 1, params)
        k === nothing && error("tearing: no 5/1 surface in $h5path")
        return (; params, dp, k, h5path)
    end
end

"""
    slayer_residual(model, p, sc, tol) -> Function

The uncoupled SLAYER dispersion residual `Δ′ - S^(1/3)·Δ(Q) - Δ_crit` at the requested
inner-layer ODE relative/absolute tolerance.
"""
function slayer_residual(model, p, sc, tol::Real)
    return Q -> sc.dp_diag - sc.scale *
                GeneralizedPerturbedEquilibrium.Tearing.InnerLayer.layer_response(
        model, p, Q + sc.q_shift; reltol=tol, abstol=tol).tearing - sc.dc
end

mutable struct _WindingState
    total::Float64
    max_step::Float64
    max_segment_length::Float64
    segments::Int
    valid::Bool
    reason::Symbol
end

function _segment_point_dist(z0::ComplexF64, z1::ComplexF64, p::ComplexF64)
    d = z1 - z0
    l2 = abs2(d)
    l2 == 0.0 && return abs(p - z0)
    t = clamp((real(p - z0) * real(d) + imag(p - z0) * imag(d)) / l2, 0.0, 1.0)
    return abs(p - (z0 + t * d))
end

function _segment_phase!(f, z0::ComplexF64, f0::ComplexF64, z1::ComplexF64, f1::ComplexF64,
    depth::Int, state::_WindingState; phase_step::Float64=π / 4, max_depth::Int=40,
    max_segments::Int=200_000, deriv_bound=nothing)
    if state.segments >= max_segments
        state.valid = false
        state.reason = :segment_budget
        return 0.0
    end
    state.segments += 1
    if !isfinite(real(f0)) || !isfinite(imag(f0)) || !isfinite(real(f1)) || !isfinite(imag(f1))
        state.valid = false
        state.reason = :nonfinite_residual
        return 0.0
    end
    if iszero(f0) || iszero(f1)
        state.valid = false
        state.reason = :zero_on_boundary
        return 0.0
    end
    δ = angle(f1 / f0)
    seg_len = abs(z1 - z0)
    need_subdiv = abs(δ) > phase_step
    subdiv_reason = :phase_step_unresolved
    if deriv_bound !== nothing
        # Sufficient inter-sample non-winding criterion: if M >= sup_{z in [z0,z1]} |f'(z)| satisfies
        # M * (L / 2) < 0.5 * min(|f0|, |f1|), each half-segment stays inside an open disk around its
        # endpoint of radius < 0.5*|f_end|, excluding 0 and bounding total continuous phase change to
        # (-π/3, π/3) so principal `angle(f1 / f0)` is exact with no missed zero or pole crossings.
        M = Float64(deriv_bound(z0, z1))
        if !(isfinite(M) && M >= 0.0 && M * (0.5 * seg_len) < 0.5 * min(abs(f0), abs(f1)))
            need_subdiv = true
            subdiv_reason = :deriv_bound_unresolved
        end
    end
    if need_subdiv
        if depth >= max_depth
            state.valid = false
            state.reason = subdiv_reason
            return δ
        end
        if max_segments - state.segments < 2
            state.valid = false
            state.reason = :segment_budget
            return 0.0
        end
        zm = (z0 + z1) / 2
        fm = ComplexF64(f(zm))
        left = _segment_phase!(f, z0, f0, zm, fm, depth + 1, state; phase_step, max_depth, max_segments, deriv_bound)
        state.valid || return left
        return left + _segment_phase!(f, zm, fm, z1, f1, depth + 1, state; phase_step, max_depth, max_segments, deriv_bound)
    end
    state.max_step = max(state.max_step, abs(δ))
    state.max_segment_length = max(state.max_segment_length, seg_len)
    state.total += δ
    return δ
end

function _winding_box_once(f, lo::Float64, hi::Float64, ylo::Float64, yhi::Float64,
    n_edge::Int, phase_step::Float64, max_depth::Int, max_segments::Int, deriv_bound)
    init_seg_len = max((hi - lo) / n_edge, (yhi - ylo) / n_edge)
    if n_edge > max_segments ÷ 4
        return (; winding=nothing, total_phase=0.0, max_step=0.0,
            max_segment_length=init_seg_len, segments=0, valid=false,
            reason=:segment_budget, certified_between_samples=false)
    end
    n_init = 4 * n_edge
    pts = Vector{ComplexF64}(undef, n_init + 1)
    idx = 1
    for k in 0:(n_edge - 1)
        pts[idx] = complex(lo + (hi - lo) * k / n_edge, ylo); idx += 1
    end
    for k in 0:(n_edge - 1)
        pts[idx] = complex(hi, ylo + (yhi - ylo) * k / n_edge); idx += 1
    end
    for k in 0:(n_edge - 1)
        pts[idx] = complex(hi - (hi - lo) * k / n_edge, yhi); idx += 1
    end
    for k in 0:(n_edge - 1)
        pts[idx] = complex(lo, yhi - (yhi - ylo) * k / n_edge); idx += 1
    end
    pts[end] = pts[1]
    fvals = Vector{ComplexF64}(undef, length(pts))
    for i in 1:n_init
        fvals[i] = ComplexF64(f(pts[i]))
    end
    fvals[end] = fvals[1]
    state = _WindingState(0.0, 0.0, 0.0, 0, true, :ok)
    for i in 1:n_init
        _segment_phase!(f, pts[i], fvals[i], pts[i + 1], fvals[i + 1], 0, state;
            phase_step, max_depth, max_segments, deriv_bound)
        state.valid || break
    end
    winding = state.valid ? round(Int, state.total / (2π)) : nothing
    return (; winding, total_phase=state.total, max_step=state.max_step,
        max_segment_length=state.max_segment_length, segments=state.segments,
        valid=state.valid, reason=state.reason,
        certified_between_samples=(state.valid && deriv_bound !== nothing))
end

"""
    winding_number_box(f, re_range, im_range; phase_step=π/4, min_samples_per_edge=33,
                       max_depth=40, max_segments=200_000, verify_refinement=true,
                       deriv_bound=nothing) -> NamedTuple

Adaptive argument-principle count `N - P = (1/2π) ∮ arg f` along the counter-clockwise
rectangle boundary. Each edge starts with `min_samples_per_edge` uniform segments (odd by default
to prevent 4-fold symmetry aliasing), subdivides until every segment's phase step is below
`phase_step`, and when `verify_refinement=true` checks empirical consistency at
`2 * min_samples_per_edge` within the shared `max_segments` cap on visited contour segments
(checked without integer overflow before seeding; once the initial perimeter fits within
`max_segments`, its `4 * n_edge` perimeter seeds are evaluated up front, plus one midpoint
evaluation per subdivision). When `deriv_bound === nothing`, `certified_between_samples` is
`false` because sampled grids alone cannot rule out sub-grid boundary dipoles without an
inter-sample bound; passing a valid upper bound `deriv_bound(z0, z1) >= sup_{z in [z0, z1]} |f'(z)|`
enables certified non-crossing subdivision (`certified_between_samples == true` on success).
"""
function winding_number_box(f, re_range::Tuple{<:Real,<:Real},
    im_range::Tuple{<:Real,<:Real}; phase_step::Real=π / 4, min_samples_per_edge::Int=33,
    max_depth::Int=40, max_segments::Int=200_000, verify_refinement::Bool=true,
    deriv_bound=nothing)
    lo, hi = Float64(re_range[1]), Float64(re_range[2])
    ylo, yhi = Float64(im_range[1]), Float64(im_range[2])
    (lo < hi && ylo < yhi) || error("winding_number_box: degenerate box")
    min_samples_per_edge >= 1 || error("winding_number_box: min_samples_per_edge must be >= 1")
    max_depth >= 0 || error("winding_number_box: max_depth must be >= 0")
    max_segments >= 1 || error("winding_number_box: max_segments must be >= 1")
    ps = Float64(phase_step)
    (isfinite(ps) && 0.0 < ps < π) || error("winding_number_box: phase_step must lie in (0, π)")
    min_per_edge_divisor = verify_refinement ? 12 : 4
    if min_samples_per_edge > max_segments ÷ min_per_edge_divisor
        init_seg_len = max((hi - lo) / min_samples_per_edge, (yhi - ylo) / min_samples_per_edge)
        return (; winding=nothing, total_phase=0.0, max_step=0.0,
            max_segment_length=init_seg_len, segments=0, valid=false,
            reason=:segment_budget, certified_between_samples=false,
            phase_step=ps, re_range=(lo, hi), im_range=(ylo, yhi))
    end
    coarse = _winding_box_once(f, lo, hi, ylo, yhi, min_samples_per_edge, ps, max_depth, max_segments, deriv_bound)
    if !verify_refinement || !coarse.valid
        return (; winding=coarse.winding, total_phase=coarse.total_phase, max_step=coarse.max_step,
            max_segment_length=coarse.max_segment_length, segments=coarse.segments,
            valid=coarse.valid, reason=coarse.reason,
            certified_between_samples=coarse.certified_between_samples,
            phase_step=ps, re_range=(lo, hi), im_range=(ylo, yhi))
    end
    remaining = max_segments - coarse.segments
    fine = _winding_box_once(f, lo, hi, ylo, yhi, 2 * min_samples_per_edge, ps, max_depth, remaining, deriv_bound)
    if !fine.valid
        return (; winding=nothing, total_phase=fine.total_phase, max_step=fine.max_step,
            max_segment_length=fine.max_segment_length, segments=coarse.segments + fine.segments,
            valid=false, reason=fine.reason, certified_between_samples=false,
            phase_step=ps, re_range=(lo, hi), im_range=(ylo, yhi))
    end
    if coarse.winding != fine.winding
        return (; winding=nothing, total_phase=fine.total_phase, max_step=max(coarse.max_step, fine.max_step),
            max_segment_length=fine.max_segment_length, segments=coarse.segments + fine.segments,
            valid=false, reason=:refinement_mismatch, certified_between_samples=false,
            phase_step=ps, re_range=(lo, hi), im_range=(ylo, yhi))
    end
    return (; winding=fine.winding, total_phase=fine.total_phase, max_step=fine.max_step,
        max_segment_length=fine.max_segment_length, segments=coarse.segments + fine.segments,
        valid=true, reason=:ok, certified_between_samples=fine.certified_between_samples,
        phase_step=ps, re_range=(lo, hi), im_range=(ylo, yhi))
end

_is_exact_pole_value(z::ComplexF64) =
    !isnan(real(z)) && !isnan(imag(z)) && (isinf(real(z)) || isinf(imag(z)))

"""
    newton_polish(f, q0; radius=0.05, tol=1e-9, maxit=30, pole=false, fd_step=1e-7, scale=1.0) -> NamedTuple

Bounded finite-difference Newton polish of a complex zero (or pole via `inv ∘ f`). Enforces total
displacement `|q - q0| <= radius` around `q0` and sets `converged` only when the residual reaches
`tol * max(scale, |g(q0)|)` (or exact non-NaN `Inf` for a pole).
"""
function newton_polish(f, q0::ComplexF64; radius::Real=0.05, tol::Real=1e-9,
    maxit::Int=30, pole::Bool=false, fd_step::Real=1e-7, scale::Real=1.0)
    (isfinite(real(q0)) && isfinite(imag(q0))) ||
        return (; q=q0, residual=NaN, converged=false, improved=false)
    rad = Float64(radius)
    rtol = Float64(tol)
    fscale = max(Float64(scale), zero(Float64))
    to_g(v::ComplexF64) = (isnan(real(v)) || isnan(imag(v))) ? ComplexF64(NaN, NaN) :
                          pole ? (iszero(v) ? ComplexF64(NaN, NaN) : inv(v)) : v
    g(Q) = to_g(ComplexF64(f(Q)))
    q = q0
    best = q
    fq0 = ComplexF64(f(q))
    if pole && _is_exact_pole_value(fq0)
        return (; q, residual=0.0, converged=true, improved=true)
    end
    fq = to_g(fq0)
    init_abs = abs(fq)
    (isfinite(real(fq)) && isfinite(imag(fq)) && isfinite(init_abs)) ||
        return (; q=q0, residual=init_abs, converged=false, improved=false)
    best_abs = init_abs
    target_abs = rtol * max(fscale, init_abs)
    best_abs <= target_abs && return (; q=best, residual=best_abs, converged=true, improved=false)
    for _ in 1:maxit
        if pole
            _is_exact_pole_value(fq0) && return (; q, residual=0.0, converged=true, improved=true)
            (iszero(fq0) || !isfinite(real(fq0)) || !isfinite(imag(fq0))) && break
        end
        (isfinite(real(fq)) && isfinite(imag(fq))) || break
        h = max(Float64(fd_step), 1e-6 * abs(q))
        fx = g(q + h)
        fy = g(q + im * h)
        (isfinite(real(fx)) && isfinite(imag(fx)) && isfinite(real(fy)) && isfinite(imag(fy))) || break
        J = [(real(fx) - real(fq)) / h (real(fy) - real(fq)) / h;
             (imag(fx) - imag(fq)) / h (imag(fy) - imag(fq)) / h]
        abs(det(J)) > _TEAR_EPS || break
        step = J \ [-real(fq), -imag(fq)]
        step_norm = norm(step)
        step_norm <= rad || (step .*= rad / step_norm)
        qt = q + complex(step[1], step[2])
        # Enforce total trust-region containment |qt - q0| <= rad around q0.
        if abs(qt - q0) > rad
            qt = q0 + rad * (qt - q0) / abs(qt - q0)
        end
        ft0 = ComplexF64(f(qt))
        if pole && _is_exact_pole_value(ft0)
            return (; q=qt, residual=0.0, converged=true, improved=true)
        end
        ft_val = to_g(ft0)
        ft = (isfinite(real(ft_val)) && isfinite(imag(ft_val))) ? abs(ft_val) : NaN
        bt = 0
        while (!isfinite(ft) || ft >= best_abs) && bt < 4
            qt = q + 0.5 * (qt - q)
            if abs(qt - q0) > rad
                qt = q0 + rad * (qt - q0) / abs(qt - q0)
            end
            ft0 = ComplexF64(f(qt))
            if pole && _is_exact_pole_value(ft0)
                return (; q=qt, residual=0.0, converged=true, improved=true)
            end
            ft_val = to_g(ft0)
            ft = (isfinite(real(ft_val)) && isfinite(imag(ft_val))) ? abs(ft_val) : NaN
            bt += 1
        end
        (!isfinite(ft) || ft >= best_abs) && break
        delta_q = abs(qt - q)
        q, best, best_abs, fq0, fq = qt, qt, ft, ft0, ft_val
        best_abs <= target_abs && break
        delta_q <= rtol * (abs(q) + rtol) && break
    end
    return (; q=best, residual=best_abs,
        converged=(best_abs <= target_abs),
        improved=(best_abs < init_abs))
end

function _nearest_candidate(values, target)
    isempty(values) && return nothing
    i = argmin(abs.(values .- target))
    return values[i], abs(values[i] - target)
end

function _pole_threshold(scan)
    finite = filter(z -> isfinite(z) && abs(z) < 1e30, scan.Δ)
    return isempty(finite) ? 10.0 : 10.0 * median(abs.(finite))
end

function _scan_for(f, re_range, im_range, passes::Int, tol::Real; quick::Bool)
    # At 1e-6 the Riccati layer fails over much of the box and AMR refines without bound.
    # A fixed nested grid still inventories the rejected candidates and is labelled as such.
    if tol == 1e-6
        nre = quick ? 17 : (passes == 3 ? 17 : passes == 4 ? 25 : 33)
        nim = quick ? 13 : (passes == 3 ? 13 : passes == 4 ? 19 : 25)
        scan = GeneralizedPerturbedEquilibrium.Tearing.Dispersion.brute_force_scan(
            f, re_range, im_range; nre, nim, threaded=false)
        return scan, :brute_force_low_tolerance
    end
    scan = GeneralizedPerturbedEquilibrium.Tearing.Dispersion.amr_scan(
        f, re_range, im_range; nre0=21, nim0=16,
        passes, max_cells=20_000, max_cells_action=:warn_truncate, parallel=false)
    return scan, :amr
end

function _unique_points(pts; tol::Float64=1e-4)
    out = ComplexF64[]
    for z in pts
        zf = ComplexF64(z)
        any(w -> abs(w - zf) <= tol, out) || push!(out, zf)
    end
    return out
end

function _inventory(scan, sc, f)
    pthr = _pole_threshold(scan)
    D = GeneralizedPerturbedEquilibrium.Tearing.Dispersion
    threshold = D.find_growth_rates(scan, sc.tauk; pole_threshold=pthr,
        filter_above_poles=true, filter_outside_re=true, residual=f,
        polish=true, polish_poles=false, classification=:threshold)
    threshold_polished = D.find_growth_rates(scan, sc.tauk; pole_threshold=pthr,
        filter_above_poles=true, filter_outside_re=true, residual=f,
        polish=true, polish_poles=true, classification=:threshold)
    winding = D.find_growth_rates(scan, sc.tauk; pole_threshold=pthr,
        filter_above_poles=true, filter_outside_re=true, residual=f,
        polish=false, polish_poles=false, classification=:winding)
    winding_polished = D.find_growth_rates(scan, sc.tauk; pole_threshold=pthr,
        filter_above_poles=true, filter_outside_re=true, residual=f,
        polish=true, polish_poles=true, classification=:winding)
    return threshold, threshold_polished, winding, winding_polished, pthr
end

"""
    tearing_negative_control() -> NamedTuple

A synthetic rational dispersion with one zero and two poles, the upper pole above the
zero. The box-winding audit must return `N - P = -1` and therefore two poles; a classifier
that only inventories the lower pole is wrong.
"""
function tearing_negative_control()
    z = complex(-0.2, -0.1)
    p1 = complex(-0.5, -0.4)
    p2 = complex(0.3, 0.6)
    f(Q) = (ComplexF64(Q) - z) / ((ComplexF64(Q) - p1) * (ComplexF64(Q) - p2))
    # Exact partial-fraction derivative bound |f'(Q)| <= |A|/|Q - p1|^2 + |B|/|Q - p2|^2.
    A = (p1 - z) / (p1 - p2)
    B = (p2 - z) / (p2 - p1)
    dbound(z0, z1) = begin
        d1 = _segment_point_dist(z0, z1, p1)
        d2 = _segment_point_dist(z0, z1, p2)
        (d1 > 0.0 && d2 > 0.0) ? (abs(A) / d1^2 + abs(B) / d2^2) : Inf
    end
    outer = winding_number_box(f, (-1.0, 1.0), (-1.0, 1.0); deriv_bound=dbound)
    zero_box = winding_number_box(f, (-0.45, 0.05), (-0.35, 0.15); deriv_bound=dbound)
    pole_upper = winding_number_box(f, (0.05, 0.55), (0.35, 0.85); deriv_bound=dbound)
    n_poles = outer.valid ? (1 - outer.winding) : nothing
    return (; z, p1, p2, outer, zero_box, pole_upper,
        inferred_poles=n_poles,
        detected_extra_pole=outer.valid && outer.certified_between_samples && outer.winding == -1 && n_poles == 2,
        certified_between_samples=outer.certified_between_samples && zero_box.certified_between_samples && pole_upper.certified_between_samples,
        max_step_ok=outer.max_step < π / 4)
end

"""
    run_tearing_certification(case_root; quick=false) -> NamedTuple

Audit the 5/1 `Q_re_range × Q_im_range` box over `passes × tol`, refine the root and pole,
count winding inside their sub-boxes and the upper half-plane, and record the threshold
classifier's above-pole rejection.
"""
function run_tearing_certification(case_root::AbstractString; quick::Bool=false)
    h5 = joinpath(case_root, "DIIID-like_SLAYER_example", "gpec.h5")
    data = slayer_5_1_parameters(h5)
    p = data.params[data.k]
    dp_diag = data.dp[data.k, data.k]
    model = GeneralizedPerturbedEquilibrium.Tearing.InnerLayer.SLAYERModel()
    sc = GeneralizedPerturbedEquilibrium.Tearing.Dispersion.surface_coupling(
        model, p, dp_diag; dc=p.dc_tmp, q_shift=0.0)

    re_range = (-2.0, 2.0)
    im_range = (-0.5, 3.0)
    # y_cut separates the damped 5/1 pole (Im ≈ -0.347) from the 5/1 root (Im ≈ -0.2895) with
    # ample margin at all ODE tolerances; y_cut_tight also audits Im(Q) > -0.2895 at tol <= 1e-10.
    y_cut = -0.31
    y_cut_tight = -0.2895

    tols = quick ? (1e-10, 1e-12) : (1e-6, 1e-8, 1e-10, 1e-12)
    passes_list = quick ? (4, 5) : (3, 4, 5)
    rows = Any[]
    for tol in tols, passes in passes_list
        f = slayer_residual(model, p, sc, tol)
        scan, kind = _scan_for(f, re_range, im_range, passes, tol; quick)
        threshold, threshold_polished, winding, winding_polished, pthr = _inventory(scan, sc, f)
        outer = winding_number_box(f, re_range, im_range)
        unique_roots = _unique_points(vcat(threshold.valid_roots, threshold.filtered_roots))
        root_hit = _nearest_candidate(unique_roots, _FROZEN_ROOT)
        pole_hit = _nearest_candidate(threshold.poles, _FROZEN_POLE)
        pol_pole_hit = _nearest_candidate(threshold_polished.poles, _FROZEN_POLE)
        wpol_pole_hit = _nearest_candidate(winding_polished.poles, _FROZEN_POLE)
        root_candidate = root_hit === nothing ? nothing : root_hit[1]
        root_distance = root_hit === nothing ? Inf : root_hit[2]
        pole_candidate = pole_hit === nothing ? nothing : pole_hit[1]
        pole_distance = pole_hit === nothing ? Inf : pole_hit[2]
        polished_pole = pol_pole_hit === nothing ? nothing : ComplexF64(pol_pole_hit[1])
        winding_polished_pole = wpol_pole_hit === nothing ? nothing : ComplexF64(wpol_pole_hit[1])
        fd_h = max(1e-6, sqrt(Float64(tol)))
        root_scale = max(abs(sc.dp_diag), 1.0)
        root_tol = max(1e-8, 1e4 * Float64(tol))
        pole_tol = max(1e-9, 1e3 * Float64(tol))
        root_q = root_candidate === nothing ? nothing :
                 newton_polish(f, ComplexF64(root_candidate); radius=0.05, tol=root_tol, scale=root_scale, fd_step=fd_h)
        pole_q = pole_candidate === nothing ? nothing :
                 newton_polish(f, ComplexF64(pole_candidate); radius=0.05, tol=pole_tol, pole=true, fd_step=fd_h)
        root_box = root_q === nothing ? nothing :
                   winding_number_box(f, (real(root_q.q) - 0.02, real(root_q.q) + 0.02),
                       (imag(root_q.q) - 0.02, imag(root_q.q) + 0.02); min_samples_per_edge=17)
        root_upper = (root_q === nothing || imag(root_q.q) <= y_cut) ? nothing :
                     winding_number_box(f, (real(root_q.q) - 0.02, real(root_q.q) + 0.02),
                         (y_cut, imag(root_q.q) + 0.02); min_samples_per_edge=17)
        pole_box = pole_q === nothing ? nothing :
                   winding_number_box(f, (real(pole_q.q) - 0.02, real(pole_q.q) + 0.02),
                       (imag(pole_q.q) - 0.02, imag(pole_q.q) + 0.02); min_samples_per_edge=17)
        upper = winding_number_box(f, re_range, (y_cut, im_range[2]))
        upper_tight = tol <= 1e-10 ? winding_number_box(f, re_range, (y_cut_tight, im_range[2])) : nothing
        max_pole_gamma = isempty(threshold.poles) ? -Inf : maximum(imag, threshold.poles)
        upper_n_roots = count(z -> imag(z) > y_cut, unique_roots)
        upper_n_poles = count(z -> imag(z) > y_cut, threshold.poles)
        threshold_rejected = root_q !== nothing && imag(root_q.q) > max_pole_gamma &&
                             (any(z -> abs(z - root_q.q) < 1e-4, threshold.filtered_roots) ||
                              :no_root in threshold.warning_flags)
        push!(rows, (; tol, passes, scan_kind=kind,
            truncated=hasproperty(scan, :truncated) ? scan.truncated : false,
            n_cells=hasproperty(scan, :cells) ? length(scan.cells) : length(scan.Q),
            n_roots=length(threshold.valid_roots), n_poles=length(threshold.poles),
            n_filtered=length(threshold.filtered_roots),
            n_unique_roots=length(unique_roots),
            n_winding_roots=length(winding.valid_roots),
            n_winding_poles=length(winding.poles),
            root=root_q === nothing ? nothing : root_q.q,
            root_converged=root_q === nothing ? false : root_q.converged,
            root_distance=root_distance, pole=pole_q === nothing ? nothing : pole_q.q,
            pole_converged=pole_q === nothing ? false : pole_q.converged,
            pole_distance=pole_distance,
            polished_pole, winding_polished_pole,
            root_residual=root_q === nothing ? nothing : root_q.residual,
            root_residual_relative=root_q === nothing ? nothing : root_q.residual / max(abs(sc.dp_diag), 1.0),
            pole_residual=pole_q === nothing ? nothing : pole_q.residual,
            outer_winding=outer.winding, outer_valid=outer.valid,
            outer_max_step=outer.max_step, outer_max_segment_length=outer.max_segment_length,
            outer_certified_between_samples=outer.certified_between_samples,
            upper_winding=upper.winding, upper_valid=upper.valid,
            upper_max_step=upper.max_step, upper_max_segment_length=upper.max_segment_length,
            upper_certified_between_samples=upper.certified_between_samples,
            upper_tight_winding=upper_tight === nothing ? nothing : upper_tight.winding,
            upper_tight_valid=upper_tight === nothing ? nothing : upper_tight.valid,
            upper_n_roots, upper_n_poles,
            root_box_winding=root_box === nothing ? nothing : root_box.winding,
            pole_box_winding=pole_box === nothing ? nothing : pole_box.winding,
            root_above_cut_winding=root_upper === nothing ? nothing : root_upper.winding,
            threshold_rejected))
    end

    # Gate every AMR sweep row (tol <= 1e-8) on non-truncated scan, refinement-consistent sampled
    # argument-principle contours, local zero/pole/above-cut sub-boxes, and production pole polish.
    amr_rows = [r for r in rows if r.scan_kind === :amr]
    isempty(amr_rows) && error("tearing: no AMR rows were evaluated")
    for r in amr_rows
        !r.truncated ||
            error("tearing: AMR scan was truncated at tol=$(r.tol), passes=$(r.passes)")
        (r.outer_valid && r.outer_max_step < π / 4) ||
            error("tearing: outer box winding invalid or phase step >= π/4 at tol=$(r.tol), passes=$(r.passes)")
        (r.upper_valid && r.upper_max_step < π / 4) ||
            error("tearing: upper box winding invalid or phase step >= π/4 at tol=$(r.tol), passes=$(r.passes)")
        (r.root !== nothing && r.pole !== nothing) ||
            error("tearing: missing 5/1 root or pole at tol=$(r.tol), passes=$(r.passes)")
        r.outer_winding == r.n_unique_roots - r.n_poles ||
            error("tearing: outer winding $(r.outer_winding) disagrees with inventory ($(r.n_unique_roots) roots - $(r.n_poles) poles) at tol=$(r.tol), passes=$(r.passes)")
        r.upper_winding == r.upper_n_roots - r.upper_n_poles ||
            error("tearing: upper winding $(r.upper_winding) disagrees with upper inventory ($(r.upper_n_roots) roots - $(r.upper_n_poles) poles) at tol=$(r.tol), passes=$(r.passes)")
        (r.root_box_winding == 1 && r.pole_box_winding == -1 && r.root_above_cut_winding == 1) ||
            error("tearing: sub-box windings failed at tol=$(r.tol), passes=$(r.passes) (root=$(r.root_box_winding), pole=$(r.pole_box_winding), above_cut=$(r.root_above_cut_winding))")
        if r.tol <= 1e-10
            (r.upper_tight_valid === true && r.upper_tight_winding == 1) ||
                error("tearing: tight upper-cut (Im > $y_cut_tight) winding failed at tol=$(r.tol), passes=$(r.passes) ($(r.upper_tight_winding))")
        end
        (r.polished_pole !== nothing && isfinite(r.polished_pole) &&
         r.winding_polished_pole !== nothing && isfinite(r.winding_polished_pole)) ||
            error("tearing: production polish_poles=true returned missing or non-finite pole at tol=$(r.tol), passes=$(r.passes)")
        if r.tol <= 1e-12
            (abs(r.polished_pole - r.pole) < 1e-5 && abs(r.winding_polished_pole - r.pole) < 1e-5) ||
                error("tearing: production polish_poles=true disagreed with newton_polish at tol=$(r.tol), passes=$(r.passes)")
            (r.root_converged && r.pole_converged && r.root_residual_relative < 1e-6) ||
                error("tearing: Newton polish did not converge to tolerance at tol=$(r.tol), passes=$(r.passes) (root_conv=$(r.root_converged), pole_conv=$(r.pole_converged), rel=$(r.root_residual_relative))")
        end
    end

    candidates = [r for r in amr_rows if r.root !== nothing && r.pole !== nothing]
    target_tol = 1e-12
    certified = candidates[argmin([abs(r.tol - target_tol) + abs(r.passes - maximum(passes_list)) for r in candidates])]
    root = certified.root
    pole = certified.pole

    # Cross-row convergence gates: AMR-depth stability at target_tol and ODE-tol convergence.
    target_rows = [r for r in amr_rows if r.tol == target_tol]
    length(target_rows) == length(passes_list) ||
        error("tearing: missing AMR depth rows at tol=$target_tol")
    for r in target_rows
        abs(r.root - root) < 1e-4 ||
            error("tearing: 5/1 root did not converge across AMR depth at tol=$target_tol (passes=$(r.passes), diff=$(abs(r.root - root)))")
        abs(r.pole - pole) < 1e-2 ||
            error("tearing: 5/1 pole did not converge across AMR depth at tol=$target_tol (passes=$(r.passes), diff=$(abs(r.pole - pole)))")
    end
    r10 = only([r for r in amr_rows if r.tol == 1e-10 && r.passes == maximum(passes_list)])
    abs(r10.root - root) < 5e-4 ||
        error("tearing: 5/1 root shifted too far between tol=1e-10 and 1e-12 ($(abs(r10.root - root)))")
    abs(r10.pole - pole) < 5e-3 ||
        error("tearing: 5/1 pole shifted too far between tol=1e-10 and 1e-12 ($(abs(r10.pole - pole)))")

    abs(root - _FROZEN_ROOT) < 5e-3 ||
        error("tearing: refined root $root is not near the frozen 5/1 zero $_FROZEN_ROOT")
    abs(pole - _FROZEN_POLE) < 5e-3 ||
        error("tearing: refined pole $pole is not near the frozen 5/1 pole $_FROZEN_POLE")
    (certified.polished_pole !== nothing && abs(certified.polished_pole - pole) < 1e-5) ||
        error("tearing: certified threshold polish_poles=true disagreed with newton_polish ($(certified.polished_pole) vs $pole)")
    (certified.winding_polished_pole !== nothing && abs(certified.winding_polished_pole - pole) < 1e-5) ||
        error("tearing: certified winding polish_poles=true disagreed with newton_polish ($(certified.winding_polished_pole) vs $pole)")

    negative = tearing_negative_control()
    negative.detected_extra_pole ||
        error("tearing: synthetic extra-pole negative control was not detected")
    negative.max_step_ok ||
        error("tearing: synthetic winding phase step exceeded π/4")

    max_upper_seg = maximum(r.upper_max_segment_length for r in amr_rows)
    caveat = "Uncoupled finite-domain SLAYER model with frozen stored layer parameters. " *
             "The audited object is the simple damped mathematical zero of this residual; " *
             "for the ODE-evaluated SLAYER residual, contour winding counts are empirical adaptive " *
             "sampled checks (certified_between_samples=false) rather than a formal proof against " *
             "sub-grid zero/pole dipoles without an inter-sample derivative or interval enclosure. " *
             "A root of the uncoupled slab dispersion does not establish physical nonlinear or " *
             "coupled tearing stability; no nonlinear saturation, coupling, rotation or profile " *
             "uncertainty is tested here."
    upper_note = "On AMR rows (tol <= 1e-8; excluding low-tolerance 1e-6 brute-force rows), " *
                 "upper_winding is an empirical adaptive sampled argument-principle check on Im(Q) > $y_cut " *
                 "(consistent +1 at 33 and 66 initial samples/edge, max_segment_length <= $(round(max_upper_seg, RoundUp; sigdigits=3)), " *
                 "certified_between_samples=false — not an inter-sample proof without a derivative/interval bound); " *
                 "upper_tight_winding similarly checks Im(Q) > $y_cut_tight at tol <= 1e-10."

    return (; h5, surface=(p.m, p.n), dp_diag, scale=sc.scale, dc=sc.dc,
        rows, certified, root, pole, frozen_root=_FROZEN_ROOT, frozen_pole=_FROZEN_POLE,
        negative_control=negative, caveat, upper_note)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("usage: julia tearing_5_1_certification.jl CASE_ROOT")
    r = run_tearing_certification(ARGS[1])
    println("5/1 root ", r.root, " pole ", r.pole)
    for row in r.rows
        println("tol ", row.tol, " passes ", row.passes, " ", row.scan_kind,
            " roots ", row.n_roots, " poles ", row.n_poles,
            " outer ", row.outer_winding, " rootbox ", row.root_box_winding,
            " polebox ", row.pole_box_winding, " rejected ", row.threshold_rejected)
    end
    println(r.caveat)
end
