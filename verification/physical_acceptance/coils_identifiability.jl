# Physical acceptance: coil symmetry and offset identifiability.
#
# Read-only diagnostics for the frozen DIII-D-like decks. The module measures the actual
# conductor geometry and currents (no symmetry assumption), then sweeps the finite-difference
# step and angular resolution of the public ErrorFields linearization. On the frozen decks this
# diagnostic checks one projected dominant-mode overlap (`δ = V₁ᴴ b̃ / B_T0`, as distinct from
# the full `(m, n)` control-surface resonant spectrum `b̃` in `CoilSensitivities`). A coil set
# is called identifiable only when that nominal projected overlap is nonzero, its in-plane
# sensitivity matrix has a rank above the subtraction-roundoff floor, and that matrix converges
# as the step is reduced. The synthetic controls use the same detector on an analytic `n = 1`
# toroidal Fourier moment, so the positive and negative branches are exercised without a solver.

using LinearAlgebra
using Printf

import GeneralizedPerturbedEquilibrium

const _COIL_EPS = eps(Float64)
const _DEFAULT_RANK_TOL = 1e-8

"""
    toroidal_moment(cs, n=1) -> ComplexF64

Current- and arc-length-weighted toroidal Fourier moment
`Σ_j I_j ∮ exp(-i n φ) dl / Σ_j |I_j| ∮ dl` of a `CoilSet`. An exactly axisymmetric
current distribution has zero moment for every `n != 0`; a finite value is a direct
geometry-plus-current asymmetry residual in units of the peak current.
"""
function toroidal_moment(cs, n::Int=1)
    num = zero(ComplexF64)
    den = 0.0
    for j in 1:cs.ncoil, k in 1:cs.s, l in 1:(cs.nsec - 1)
        dx = cs.x[j, k, l + 1] - cs.x[j, k, l]
        dy = cs.y[j, k, l + 1] - cs.y[j, k, l]
        dz = cs.z[j, k, l + 1] - cs.z[j, k, l]
        dl = hypot(dx, dy, dz)
        φ = atan((cs.y[j, k, l + 1] + cs.y[j, k, l]) / 2,
            (cs.x[j, k, l + 1] + cs.x[j, k, l]) / 2)
        num += cs.currents[j] * dl * cis(-n * φ)
        den += abs(cs.currents[j]) * dl
    end
    return den > 0 ? num / den : zero(ComplexF64)
end

"""
    geometry_metrics(cs) -> NamedTuple

Exact numerical residuals read from the stored arrays: the largest per-conductor radial
deviation from a constant-R circle, the poloidal `z` span, the closure gap, and the
`n = 1` toroidal moment. No field evaluation and no solver are involved.
"""
function geometry_metrics(cs)
    radial = 0.0
    zspan = 0.0
    closure = 0.0
    for j in 1:cs.ncoil, k in 1:cs.s
        R = hypot.(view(cs.x, j, k, :), view(cs.y, j, k, :))
        Rbar = sum(R) / length(R)
        radial = max(radial, maximum(abs.(R .- Rbar)) / max(abs(Rbar), _COIL_EPS))
        zspan = max(zspan, maximum(view(cs.z, j, k, :)) - minimum(view(cs.z, j, k, :)))
        closure = max(closure, hypot(cs.x[j, k, end] - cs.x[j, k, 1],
            cs.y[j, k, end] - cs.y[j, k, 1], cs.z[j, k, end] - cs.z[j, k, 1]))
    end
    return (; name=cs.name, ncoil=cs.ncoil, nsec=cs.nsec,
        radial_deviation=radial, z_span=zspan, closure_gap=closure,
        current_n1_moment=toroidal_moment(cs, 1),
        current_sum=sum(cs.currents), peak_current=maximum(abs, cs.currents))
end

"""
    inplane_matrix(Sx, Sy) -> (A, σ, condition_number)

The 2×2 real in-plane sensitivity matrix `A = [Re Sx Re Sy; Im Sx Im Sy]` and its singular
values. `Sx`, `Sy` are complex projections of the spectrum derivative onto one resonant
mode; their units set the units of `A`.
"""
function inplane_matrix(Sx::Number, Sy::Number)
    A = [real(Sx) real(Sy); imag(Sx) imag(Sy)]
    σ = svdvals(A)
    return (; A, σ, condition_number=σ[2] > 0 ? σ[1] / σ[2] : Inf)
end

"""
    fd_record(h, b0, Sx, Sy, linearity; kind=:shift) -> NamedTuple

One finite-difference evaluation of one projected dominant-mode overlap `δ = V₁ᴴ b̃ / B_T0`
(as distinct from the full `(m, n)` control-surface resonant spectrum `b̃` in
`CoilSensitivities`), or of an analytic `n = 1` toroidal Fourier moment in the synthetic
controls. `rel_sv` is the singular-value scale `σ * h / |b0|` measuring the undivided change
relative to `|b0|`: for a smooth `O(1)` derivative `rel_sv` scales as `O(h)`, whereas
subtraction noise grows as `σ ~ O(ε |b0| / h)` so `rel_sv` stays near `O(ε)` even though `σ`
grows as `1/h`.
"""
function fd_record(h::Real, b0::Number, Sx::Number, Sy::Number, linearity::Real;
    kind::Symbol=:shift, mtheta::Int=0, nzeta::Int=0)
    # Magnitude of one projected dominant-mode overlap (or synthetic n = 1 moment), not the full spectrum.
    nominal = abs(b0)
    M = inplane_matrix(Sx, Sy)
    rel_sv = nominal > 0 ? M.σ .* Float64(h) ./ nominal : fill(Inf, 2)
    return (; kind, h=Float64(h), mtheta, nzeta, nominal=Float64(nominal),
        b0=ComplexF64(b0), Sx=ComplexF64(Sx), Sy=ComplexF64(Sy),
        sigma=M.σ, condition_number=M.condition_number,
        rel_sv=rel_sv, linearity=Float64(linearity),
        noise_floor=64 * _COIL_EPS * nominal / Float64(h))
end

# Equal sample counts do not order grids with different aspect ratios.
_fd_order(r) = (-r.h, r.mtheta * r.nzeta)

# A step sweep holds the grid fixed, and a grid sweep holds the step fixed.
function _valid_fd_records(records)
    first_record = first(records)
    first_record.kind in (:shift, :tilt, :grid) || return false
    for r in records
        r.kind === first_record.kind || return false
        isfinite(r.h) && r.h > 0 || return false
        isfinite(r.b0) && isfinite(r.nominal) && r.nominal >= 0 || return false
        isfinite(r.Sx) && isfinite(r.Sy) || return false
        isfinite(r.linearity) && r.linearity >= 0 || return false
        !isempty(r.rel_sv) || return false
        if r.kind === :grid
            r.h == first_record.h || return false
            r.mtheta isa Int && r.nzeta isa Int && r.mtheta > 0 && r.nzeta > 0 || return false
        else
            r.mtheta == first_record.mtheta && r.nzeta == first_record.nzeta || return false
        end
    end
    return allunique(_fd_order(r) for r in records)
end

"""
    classify_identifiability(records; rank_tol=1e-8, convergence_tol=2e-2,
                             linearity_tol=2e-2) -> NamedTuple

Require finite, consistent evidence at two distinct settings of one sweep. Reject a
vanishing nominal projected overlap (or synthetic moment), unresolved rank, lack of
convergence between the finest two settings, or excessive nonlinearity on either in-plane
axis. Both matrices must resolve both directions. For a rank failure, `rel_sv_min` reports
the finest failing sample and `fine_rel_sv_min` reports the finest sample in the sweep.
"""
function classify_identifiability(records; rank_tol::Real=_DEFAULT_RANK_TOL,
    convergence_tol::Real=2e-2, linearity_tol::Real=2e-2)
    isempty(records) && return (; identifiable=false, reason=:no_records,
        convergence=NaN, worst_linearity=NaN, rel_sv_min=NaN, fine_rel_sv_min=NaN)
    # Collapse exact repeats so conflicting measurements at one setting cannot mask a change.
    ordered = unique(records)
    _valid_fd_records(ordered) || return (; identifiable=false,
        reason=:invalid_evidence, convergence=NaN, worst_linearity=NaN,
        rel_sv_min=NaN, fine_rel_sv_min=NaN)
    worst_linearity = maximum(r.linearity for r in ordered)
    any(r -> r.nominal <= 1e-12, ordered) && return (; identifiable=false,
        reason=:vanishing_nominal_projected_overlap, convergence=NaN,
        worst_linearity, rel_sv_min=NaN, fine_rel_sv_min=NaN)

    # Order coarsest -> finest by (smaller h, then larger angular resolution mtheta*nzeta).
    sort!(ordered; by=_fd_order)
    fine = ordered[end]
    fine_rel_sv_min = all(isfinite, fine.rel_sv) ? minimum(fine.rel_sv) : NaN

    # Compare both complex columns even when rank fails. Two zero matrices have no relative scale.
    convergence = NaN
    if length(ordered) >= 2
        coarse = ordered[end-1]
        diff_norm = hypot(fine.Sx - coarse.Sx, fine.Sy - coarse.Sy)
        scale_norm = max(hypot(fine.Sx, fine.Sy), hypot(coarse.Sx, coarse.Sy))
        convergence = scale_norm > 0 ? diff_norm / scale_norm : NaN
    end

    # Small matrix differences alone cannot establish rank along a weak direction.
    for i in length(ordered):-1:max(1, length(ordered) - 1)
        r = ordered[i]
        r_rel_sv_min = all(isfinite, r.rel_sv) ? minimum(r.rel_sv) : NaN
        if !isfinite(r_rel_sv_min) || r_rel_sv_min <= rank_tol || !isfinite(r.condition_number)
            return (; identifiable=false, reason=:roundoff_dominated_rank,
                convergence, worst_linearity, rel_sv_min=r_rel_sv_min, fine_rel_sv_min)
        end
    end
    rel_sv_min = fine_rel_sv_min
    length(ordered) >= 2 || return (; identifiable=false, reason=:insufficient_evidence,
        convergence, worst_linearity, rel_sv_min, fine_rel_sv_min)
    if !isfinite(convergence) || convergence > convergence_tol
        return (; identifiable=false, reason=:nonconvergent_step_size,
            convergence, worst_linearity, rel_sv_min, fine_rel_sv_min)
    end
    if worst_linearity > linearity_tol
        return (; identifiable=false, reason=:nonlinear_finite_difference,
            convergence, worst_linearity, rel_sv_min, fine_rel_sv_min)
    end
    return (; identifiable=true, reason=:converged_full_rank, convergence,
        worst_linearity, rel_sv_min, fine_rel_sv_min)
end

function _loglog_step_slope(records)
    length(records) >= 2 || return NaN
    all(r -> isfinite(r.h) && r.h > 0, records) || return NaN
    norms = [hypot(r.Sx, r.Sy) for r in records]
    all(n -> isfinite(n) && n > 0, norms) || return NaN
    x = [log(r.h) for r in records]
    all(==(first(x)), x) && return NaN
    y = log.(norms)
    xb = sum(x) / length(x)
    yb = sum(y) / length(y)
    den = sum((x .- xb) .^ 2)
    return den > 0 ? sum((x .- xb) .* (y .- yb)) / den : NaN
end

# ---------------------------------------------------------------------------
# Synthetic controls: an analytic loop's toroidal Fourier moment.
# ---------------------------------------------------------------------------

"""
    loop_points(; radius, center=(0.0, 0.0, 0.0), n=256, shape=(t -> 1.0))

Closed circular (or shaped) loop sampled in the laboratory frame. `shape(t)` multiplies the
radius so a fixed asymmetric shape can exercise the positive branch.
"""
function loop_points(; radius::Real, center=(0.0, 0.0, 0.0), n::Int=256, shape=(t -> 1.0))
    pts = Vector{NTuple{3,Float64}}(undef, n + 1)
    for i in 0:n
        t = 2π * i / n
        r = Float64(radius) * Float64(shape(t))
        pts[i + 1] = (Float64(center[1]) + r * cos(t),
            Float64(center[2]) + r * sin(t), Float64(center[3]))
    end
    return pts
end

"""
    points_moment(pts, current=1.0, n=1) -> ComplexF64

Arc-length-weighted toroidal Fourier moment of a closed polyline. This is the same
functional as [`toroidal_moment`](@ref) for a synthetic loop.
"""
function points_moment(pts, current::Real=1.0, n::Int=1)
    num = zero(ComplexF64)
    den = 0.0
    for i in 1:(length(pts) - 1)
        x1, y1, z1 = pts[i]
        x2, y2, z2 = pts[i + 1]
        dl = hypot(x2 - x1, y2 - y1, z2 - z1)
        φ = atan((y1 + y2) / 2, (x1 + x2) / 2)
        num += current * dl * cis(-n * φ)
        den += abs(current) * dl
    end
    return den > 0 ? num / den : zero(ComplexF64)
end

function synthetic_fd(center; radius::Real, h::Real, shape=(t -> 1.0))
    f(dx, dy) = points_moment(loop_points(; radius, center=(center[1] + dx, center[2] + dy, center[3]), n=512, shape))
    b0 = f(0.0, 0.0)
    Sx = (f(h, 0.0) - f(-h, 0.0)) / (2h)
    Sy = (f(0.0, h) - f(0.0, -h)) / (2h)
    return b0, Sx, Sy
end

"""
    synthetic_control(kind) -> NamedTuple

Seeded positive and negative controls. `:positive` is an asymmetric shaped loop with a
finite `n = 1` moment; `:negative` is an exact axisymmetric centered circular hoop whose
nominal resonant moment is zero. Both are evaluated with the same `classify_identifiability`
used on the frozen decks.
"""
function synthetic_control(kind::Symbol)
    hsteps = (1e-2, 1e-3, 1e-4, 1e-5)
    if kind === :positive
        center = (0.25, -0.10, 0.0)
        shape = t -> 1.0 + 0.08 * cos(2t + 0.3)
        recs = map(hsteps) do h
            b0, Sx, Sy = synthetic_fd(center; radius=1.0, h, shape)
            fd_record(h, b0, Sx, Sy, 0.0)
        end
        verdict = classify_identifiability(recs)
        # Offset accuracy: compare the exact moment at a known displacement with the
        # first-order prediction from the same derivatives.
        δ = (2e-3, -1e-3)
        exact = points_moment(loop_points(; radius=1.0, center=(center[1] + δ[1], center[2] + δ[2], center[3]), n=512, shape))
        b0, Sx, Sy = synthetic_fd(center; radius=1.0, h=1e-4, shape)
        predicted = b0 + Sx * δ[1] + Sy * δ[2]
        offset_error = abs(exact - predicted) / max(abs(exact), _COIL_EPS)
        return (; kind, verdict, records=recs, offset_error)
    elseif kind === :negative
        center = (0.0, 0.0, 0.0)
        recs = map(hsteps) do h
            b0, Sx, Sy = synthetic_fd(center; radius=1.0, h)
            fd_record(h, b0, Sx, Sy, 0.0)
        end
        return (; kind, verdict=classify_identifiability(recs), records=recs,
            offset_error=NaN)
    else
        error("synthetic_control: unknown kind $kind (expected :positive or :negative)")
    end
end

# ---------------------------------------------------------------------------
# Real-deck sweep.
# ---------------------------------------------------------------------------

function _projected_derivatives(ctx, coil, cfg, ctrl)
    sens = GeneralizedPerturbedEquilibrium.ErrorFields.compute_coil_sensitivities(
        [coil], ctx.rc, ctx.equil, cfg, ctrl; psi=ctx.psilim, b_t0=ctx.b_t0)
    table = GeneralizedPerturbedEquilibrium.ErrorFields.sensitivity_table(sens, ctx.dom)
    # Single projected dominant-mode overlap δ = V₁ᴴ b̃ / B_T0, not the full (m, n) spectrum b̃ in sens.
    return (; b0=table.delta_as_designed[1],
        Sx=table.shift_sensitivity_per_m[1, 1], Sy=table.shift_sensitivity_per_m[2, 1],
        Tx=table.tilt_sensitivity_per_deg[1, 1], Ty=table.tilt_sensitivity_per_deg[2, 1],
        shift_linearity=max(sens.shift_linearity_residual[1, 1], sens.shift_linearity_residual[2, 1]),
        tilt_linearity=max(sens.tilt_linearity_residual[1, 1], sens.tilt_linearity_residual[2, 1]), sens)
end

function _coil_from_sets(sets, name)
    idx = findfirst(s -> lowercase(s.name) == lowercase(name), sets)
    idx === nothing && error("coil set \"$name\" not found in the deck (available: $(join([s.name for s in sets], ", ")))")
    return sets[idx]
end

function _sweep_coil(ctx, coil, name; quick::Bool)
    base = ctx.cfg
    ctrl0 = GeneralizedPerturbedEquilibrium.ErrorFields.ErrorFieldsControl()
    shift_steps = quick ? (1e-2, 1e-3, 1e-4) : (1e-2, 1e-3, 1e-4, 1e-5)
    tilt_steps = quick ? (1e-1, 1e-2) : (1e-1, 1e-2, 1e-3, 1e-4)
    shift_records = map(shift_steps) do h
        cfg = base
        ctrl = GeneralizedPerturbedEquilibrium.ErrorFields.ErrorFieldsControl(
            fd_step_shift_m=h, fd_step_tilt_deg=ctrl0.fd_step_tilt_deg,
            rotation_center=ctrl0.rotation_center)
        p = _projected_derivatives(ctx, coil, cfg, ctrl)
        fd_record(h, p.b0, p.Sx, p.Sy, p.shift_linearity; kind=:shift,
            mtheta=cfg.mtheta_coil, nzeta=cfg.nzeta_coil)
    end
    tilt_records = map(tilt_steps) do h
        cfg = base
        ctrl = GeneralizedPerturbedEquilibrium.ErrorFields.ErrorFieldsControl(
            fd_step_shift_m=ctrl0.fd_step_shift_m, fd_step_tilt_deg=h,
            rotation_center=ctrl0.rotation_center)
        p = _projected_derivatives(ctx, coil, cfg, ctrl)
        fd_record(h, p.b0, p.Tx, p.Ty, p.tilt_linearity; kind=:tilt,
            mtheta=cfg.mtheta_coil, nzeta=cfg.nzeta_coil)
    end
    grid_trials = quick ? ((base.mtheta_coil, base.nzeta_coil),) :
                  ((max(16, base.mtheta_coil ÷ 2), max(8, base.nzeta_coil ÷ 2)),
                   (base.mtheta_coil, base.nzeta_coil),
                   (2 * base.mtheta_coil, 2 * base.nzeta_coil))
    grid_records = map(grid_trials) do (mt, nz)
        cfg = GeneralizedPerturbedEquilibrium.ForcingTerms.CoilConfig(;
            base.machine, base.dat_dir, base.coil_sets, mtheta_coil=mt, nzeta_coil=nz)
        p = _projected_derivatives(ctx, coil, cfg, ctrl0)
        fd_record(ctrl0.fd_step_shift_m, p.b0, p.Sx, p.Sy, p.shift_linearity;
            kind=:grid, mtheta=mt, nzeta=nz)
    end
    shift_verdict = classify_identifiability(shift_records)
    tilt_verdict = classify_identifiability(tilt_records)
    grid_verdict = classify_identifiability(grid_records)
    return (; name, shift_records, tilt_records, grid_records,
        shift_verdict, tilt_verdict, grid_verdict,
        shift_scaling=_loglog_step_slope(shift_records),
        tilt_scaling=_loglog_step_slope(tilt_records),
        grid_scaling=_loglog_step_slope(grid_records))
end

# Verify both the sweep verdict and the finest record in `records` remain roundoff-dominated
# (`<= rank_tol`), so a failing coarser sample cannot mask a resolved finest sample. Throws
# `ErrorException` on verdict/record mismatch, invalid/nonfinite evidence, or missing convergence.
function _check_unresolved_d3d_c_sweep(deck, lbl, records, verdict; require_convergence::Bool, rank_tol::Real=_DEFAULT_RANK_TOL)
    ordered = unique(records)
    (!isempty(ordered) && _valid_fd_records(ordered)) ||
        error("coils: d3d_c $lbl in $deck has empty or invalid records (verdict=$verdict)")
    sort!(ordered; by=_fd_order)
    fine = ordered[end]
    all(r -> !isempty(r.rel_sv) && all(isfinite, r.rel_sv), ordered) ||
        error("coils: d3d_c $lbl in $deck has nonfinite rel_sv in sweep records (verdict=$verdict, fine_rel_sv=$(fine.rel_sv))")
    expected = classify_identifiability(ordered; rank_tol)
    isequal(verdict, expected) ||
        error("coils: d3d_c $lbl verdict in $deck does not match sweep records (verdict=$verdict, expected=$expected)")

    fine_min = minimum(fine.rel_sv)
    (
        !verdict.identifiable && verdict.reason === :roundoff_dominated_rank &&
        isfinite(verdict.rel_sv_min) && verdict.rel_sv_min <= rank_tol &&
        isfinite(verdict.fine_rel_sv_min) && verdict.fine_rel_sv_min <= rank_tol
    ) ||
        error("coils: d3d_c $lbl verdict in $deck changed from expected roundoff_dominated_rank (verdict=$verdict, fine_rel_sv=$(fine.rel_sv))")
    if require_convergence
        (length(ordered) >= 2 && isfinite(verdict.convergence)) ||
            error("coils: d3d_c $lbl convergence was not evaluated in $deck (verdict=$verdict, fine_rel_sv=$(fine.rel_sv))")
    end
    (fine_min <= rank_tol && verdict.fine_rel_sv_min == fine_min) ||
        error("coils: d3d_c $lbl finest sample in $deck failed unresolved-rank gate (verdict=$verdict, fine_rel_sv=$(fine.rel_sv))")
    return nothing
end

"""
    run_coils_identifiability(case_root; quick=false) -> NamedTuple

Read `gpec.h5` and coil geometry from both frozen decks and measure every coil set. The
`d3d_c` set is swept over shift, tilt and angular resolution in both decks; `F1A` in the
error-field deck is included as an axisymmetric-hoop comparison.
"""
function run_coils_identifiability(case_root::AbstractString; quick::Bool=false)
    deck_names = ("DIIID-like_ideal_example", "DIIID-like_error_field_example")
    decks = Dict{String,Any}()
    for deck in deck_names
        h5 = joinpath(case_root, deck, "gpec.h5")
        isfile(h5) || error("coils: missing $h5; the physical acceptance suite reads the frozen run file")
        ctx = GeneralizedPerturbedEquilibrium.ErrorFields.ResonantDriveContext(h5)
        sets = GeneralizedPerturbedEquilibrium.ForcingTerms.load_coil_sets(ctx.cfg, 1; equil=ctx.equil)
        metrics = [geometry_metrics(cs) for cs in sets]
        sweeps = Any[]
        for name in (deck == "DIIID-like_error_field_example" && !quick ? ("d3d_c", "F1A") : ("d3d_c",))
            coil = _coil_from_sets(sets, name)
            push!(sweeps, _sweep_coil(ctx, coil, name; quick))
        end
        decks[deck] = (; h5, metrics, sweeps,
            psilim=ctx.psilim, b_t0=ctx.b_t0,
            mtheta_coil=ctx.cfg.mtheta_coil, nzeta_coil=ctx.cfg.nzeta_coil)
    end
    positive = synthetic_control(:positive)
    negative = synthetic_control(:negative)
    (positive.verdict.identifiable && positive.verdict.reason === :converged_full_rank &&
     positive.offset_error < 1e-2) ||
        error("coils: synthetic positive control failed identifiability gate ($(positive.verdict))")
    (!negative.verdict.identifiable &&
     negative.verdict.reason === :vanishing_nominal_projected_overlap) ||
        error("coils: synthetic negative control failed axisymmetric rejection gate ($(negative.verdict))")

    for deck in deck_names
        data = decks[deck]
        d3d_m_idx = findfirst(m -> lowercase(m.name) == "d3d_c", data.metrics)
        d3d_m_idx === nothing && error("coils: missing geometry metrics for d3d_c in $deck")
        d3d_m = data.metrics[d3d_m_idx]
        # Verify non-axisymmetry is directly measured from stored conductor coordinates/currents.
        (d3d_m.radial_deviation > 0.0 && abs(d3d_m.current_n1_moment) > 0.1 &&
         d3d_m.closure_gap < 1e-12) ||
            error("coils: unexpected d3d_c geometry metrics in $deck ($d3d_m)")

        d3d_s_idx = findfirst(s -> lowercase(s.name) == "d3d_c", data.sweeps)
        d3d_s_idx === nothing && error("coils: missing sweep for d3d_c in $deck")
        d3d_s = data.sweeps[d3d_s_idx]
        all(r -> isfinite(r.nominal) && r.nominal > 1e-6, d3d_s.shift_records) ||
            error("coils: d3d_c nominal projected dominant-mode overlap vanished or became non-finite in $deck")
        for (lbl, records, verdict) in (("shift", d3d_s.shift_records, d3d_s.shift_verdict),
            ("tilt", d3d_s.tilt_records, d3d_s.tilt_verdict),
            ("grid", d3d_s.grid_records, d3d_s.grid_verdict))
            _check_unresolved_d3d_c_sweep(deck, lbl, records, verdict; require_convergence=(lbl != "grid" || !quick))
        end

        f1a_s_idx = findfirst(s -> lowercase(s.name) == "f1a", data.sweeps)
        if f1a_s_idx !== nothing
            f1a_m_idx = findfirst(m -> lowercase(m.name) == "f1a", data.metrics)
            f1a_m_idx === nothing && error("coils: missing geometry metrics for F1A in $deck")
            f1a_m = data.metrics[f1a_m_idx]
            (f1a_m.radial_deviation < 1e-12 && abs(f1a_m.current_n1_moment) < 1e-12) ||
                error("coils: F1A axisymmetric comparison coil is not axisymmetric in $deck ($f1a_m)")
            f1a_s = data.sweeps[f1a_s_idx]
            (!f1a_s.shift_verdict.identifiable &&
             f1a_s.shift_verdict.reason === :vanishing_nominal_projected_overlap) ||
                error("coils: F1A shift verdict failed axisymmetric vanishing-projected-overlap gate ($f1a_s)")
        end
    end

    return (; decks, positive, negative)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("usage: julia coils_identifiability.jl CASE_ROOT")
    result = run_coils_identifiability(ARGS[1])
    for (deck, data) in result.decks
        println("== ", deck)
        for m in data.metrics
            @printf("  %-6s ncoil=%d radial=%.3e zspan=%.3e closure=%.3e |n1|=%.3e sumI=%.3e\n",
                m.name, m.ncoil, m.radial_deviation, m.z_span, m.closure_gap,
                abs(m.current_n1_moment), m.current_sum)
        end
        for s in data.sweeps
            @printf("  sweep %-6s shift: %s relsv_min=%.3e conv=%.3e | tilt: %s | grid: %s\n",
                s.name, s.shift_verdict.reason, get(s.shift_verdict, :rel_sv_min, NaN),
                get(s.shift_verdict, :convergence, NaN), s.tilt_verdict.reason, s.grid_verdict.reason)
        end
    end
    @printf("synthetic positive: %s relsv_min=%.3e offset_error=%.3e\n",
        result.positive.verdict.reason, result.positive.verdict.rel_sv_min,
        result.positive.offset_error)
    @printf("synthetic negative: %s\n", result.negative.verdict.reason)
end
