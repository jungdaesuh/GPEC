# Physical acceptance: kinetic-resonance conditioning and physical observables.
#
# The 32-mode kinetic block is rebuilt from the stored cubic spline values and moments of
# `TJ_kinetic_calculated_example`. Condition numbers are evaluated on a dense Float64 grid and
# on a higher-precision BigFloat grid; the BigFloat Hermitian eigenproblem is solved by a
# pure-Julia cyclic Jacobi routine so the check needs no package beyond the stdlib. The
# physical observables (torque, kinetic energy, low free-boundary energies) come from the real
# solve, and a seeded matrix-entry perturbation exercises the observable gate negatively.

using LinearAlgebra
using Random

import GeneralizedPerturbedEquilibrium

const _KIN_EPS = eps(Float64)
# Serialize process-global MPFR default precision scopes on Julia 1.11 so concurrent callers cannot
# interleave `setprecision` and leak modified BigFloat precision.
const _BIGFLOAT_PREC_LOCK = ReentrantLock()
_with_bigfloat_precision(f, bits::Int) = lock(_BIGFLOAT_PREC_LOCK) do
    setprecision(f, BigFloat, bits)
end

"""
    jacobi_eig_herm!(H; tol=sqrt(eps(real(eltype(H)))), maxsweeps=50) -> Vector

Cyclic Jacobi eigenvalues of a Hermitian matrix, in place. Works for `Float64` and
`BigFloat`; the returned vector is real. No external eigensolver is required.
"""
function jacobi_eig_herm!(H::AbstractMatrix{T}; tol=sqrt(eps(real(T))), maxsweeps::Int=50) where {T<:Number}
    n = size(H, 1)
    n == size(H, 2) || error("jacobi_eig_herm!: matrix must be square")
    R = real(T)
    n == 0 && return R[]
    for _ in 1:maxsweeps
        offmax = zero(R)
        for p in 1:(n - 1), q in (p + 1):n
            offmax = max(offmax, abs(H[p, q]))
        end
        scale = max(one(R), maximum(abs(H[i, i]) for i in 1:n))
        offmax <= tol * scale && break
        for p in 1:(n - 1), q in (p + 1):n
            apq = H[p, q]
            abs(apq) <= tol * max(one(R), abs(H[p, p]), abs(H[q, q])) && continue
            b = abs(apq)
            φ = apq / b
            app, aqq = real(H[p, p]), real(H[q, q])
            τ = (aqq - app) / (2b)
            t = τ >= 0 ? inv(τ + sqrt(1 + τ^2)) : -inv(-τ + sqrt(1 + τ^2))
            c = inv(sqrt(1 + t^2))
            s = t * c
            for k in 1:n
                (k == p || k == q) && continue
                hkp, hkq = H[k, p], H[k, q]
                H[k, p] = c * hkp - s * conj(φ) * hkq
                H[p, k] = conj(H[k, p])
                H[k, q] = s * φ * hkp + c * hkq
                H[q, k] = conj(H[k, q])
            end
            H[p, p] = c^2 * app - 2 * c * s * b + s^2 * aqq
            H[q, q] = s^2 * app + 2 * c * s * b + c^2 * aqq
            H[p, q] = zero(T)
            H[q, p] = zero(T)
        end
    end
    return [real(H[i, i]) for i in 1:n]
end

"""
    cubic_spline_value(data, x)

Cubic Hermite evaluation from the stored knot values `y` and second-derivative moments
`z`. `x` may be `Float64` or `BigFloat`; the knot lookup is done in `Float64` and the
polynomial arithmetic follows the type of `x`.
"""
function cubic_spline_value(data, x)
    knots, y, z = data
    xf = Float64(x)
    (first(knots) <= xf <= last(knots)) || error("cubic_spline_value: x=$x is outside the knot grid [$(first(knots)), $(last(knots))]")
    i = min(searchsortedlast(knots, xf), length(knots) - 1)
    T = typeof(x)
    a, b = T(knots[i]), T(knots[i + 1])
    h = b - a
    l, r = (b - x) / h, (x - a) / h
    return l .* view(y, i, :) .+ r .* view(y, i + 1, :) .+
           ((l^3 - l) * h^2 / 6) .* view(z, i, :) .+ ((r^3 - r) * h^2 / 6) .* view(z, i + 1, :)
end

"""
    kinetic_spline_data(ffs) -> NamedTuple

The five splines and mode metadata needed to rebuild the 32-mode kinetic block:
`q`, `F0`, `P`, `P_adj`, `R1`, with `mpert`, `mlow`, `nlow`, and the frozen kinetic peak.
"""
function kinetic_spline_data(ffs)
    mats = ffs.mats.kinetic
    mats === nothing && error("kinetic_spline_data: the run has no kinetic matrix splines")
    raw = (ffs.equil.profiles.q_spline, mats.F0_spline, mats.P_spline,
        mats.P_spline_adj, mats.R1_spline)
    pl = map(raw) do s
        (collect(s.cache.x), copy(s.y), copy(s.z))
    end
    peak = ffs.kinetic.kinsing
    isempty(peak) && error("kinetic_spline_data: the run has no kinetic singular surface")
    return (; pl, mlow=ffs.mlow, n=ffs.nlow, m=ffs.mpert,
        peak=Float64(peak[1].psifac))
end

"""
    kinetic_block(data, x) -> Matrix

The 32-mode kinetic matrix at normalized flux `x`, reconstructed from the spline moments.
`data` is the output of [`kinetic_spline_data`](@ref).
"""
function kinetic_block(data, x)
    q, F0, P, Padj, R1 = map(s -> cubic_spline_value(s, x), data.pl)
    m = data.m
    modes = data.mlow .+ (0:(m - 1))
    d = modes .- data.n * only(q)
    mat(s) = reshape(s, m, m)
    return d .* mat(F0) .* transpose(d) .- d .* mat(P) .-
           mat(Padj)' .* transpose(d) .+ mat(R1)
end

"""
    kinetic_condition(data, x; precision=Float64) -> NamedTuple

Smallest and largest singular values and the condition number of the kinetic block at `x`.
`precision = Float64` uses LAPACK; `precision = BigFloat` (with the ambient `setprecision`)
builds `A' * A` and diagonalizes it with [`jacobi_eig_herm!`](@ref).
"""
function kinetic_condition(data, x; precision::Type=Float64)
    if precision === Float64
        K = kinetic_block(data, Float64(x))
        σ = svdvals(K)
        σmin = minimum(σ)
        σmax = maximum(σ)
        σmin > 0 || error("kinetic_condition: singular kinetic block at x=$x")
        return (; x=Float64(x), sigma_min=σmin, sigma_max=σmax, cond=σmax / σmin)
    elseif precision === BigFloat
        K = kinetic_block(data, BigFloat(x))
        e = sort(jacobi_eig_herm!(K' * K))
        e[1] > 0 || error("kinetic_condition: singular BigFloat block at x=$x")
        σmin = sqrt(e[1])
        σmax = sqrt(e[end])
        return (; x=BigFloat(x), sigma_min=σmin, sigma_max=σmax, cond=σmax / σmin)
    else
        error("kinetic_condition: unsupported precision $precision")
    end
end

function _grid_scan(data, lo, hi, n; precision::Type=Float64, bits::Int=128)
    xs = range(Float64(lo), Float64(hi); length=n)
    if precision === Float64
        return [kinetic_condition(data, x) for x in xs]
    end
    return _with_bigfloat_precision(bits) do
        [kinetic_condition(data, BigFloat(x); precision=BigFloat) for x in xs]
    end
end

function _golden_max(f, a, b, ::Type{T}; iters::Int=45) where {T<:Real}
    ratio = (sqrt(T(5)) - 1) / 2
    c = b - ratio * (b - a)
    d = a + ratio * (b - a)
    uc, ud = f(c), f(d)
    for _ in 1:iters
        b - a < eps(T) * max(abs(a), abs(b), one(T)) && break
        if uc > ud
            b, d, ud = d, c, uc
            c = b - ratio * (b - a)
            uc = f(c)
        else
            a, c, uc = c, d, ud
            d = a + ratio * (b - a)
            ud = f(d)
        end
    end
    return (a + b) / 2
end

"""
    davis_kahan(data, x1, x2, mode) -> NamedTuple

Right-singular-vector movement of `mode` between `x1` and `x2`, the Jordan–Wielandt spectral gap
`δ = min(σ_m(K1) + σ_min(K2), min_{j ≠ m} |σ_m(K1) - σ_j(K2)|)` (reducing to `σ_1(K1) + σ_1(K2)`
for a 1-mode matrix), and the exact non-asymptotic bound `2‖ΔA‖ / δ` (valid for any interior or
exterior singular mode). `mode` is 1-based in descending singular-value order. The actual movement
is computed without near-1 cancellation via orthogonal projection:
`sin θ = ‖v2 - (⟨v1, v2⟩ / ‖v1‖²) v1‖ / ‖v2‖`.
"""
function davis_kahan(data, x1, x2, mode::Int)
    K1 = kinetic_block(data, Float64(x1))
    K2 = kinetic_block(data, Float64(x2))
    F1 = svd(K1)
    F2 = svd(K2)
    S1 = F1.S
    S2 = F2.S
    nmodes = min(length(S1), length(S2))
    (1 <= mode <= nmodes) || error("davis_kahan: mode $mode out of bounds 1:$nmodes")
    v1 = @view F1.V[:, mode]
    v2 = @view F2.V[:, mode]
    n1sq = real(dot(v1, v1))
    n2 = norm(v2)
    actual = if n1sq > 0 && n2 > 0
        proj = dot(v1, v2) / n1sq
        min(one(Float64), norm(v2 .- proj .* v1) / n2)
    else
        NaN
    end
    other_gap = length(S2) > 1 ?
                minimum(abs(S1[mode] - S2[j]) for j in eachindex(S2) if j != mode) : Inf
    gap = min(S1[mode] + minimum(S2), other_gap)
    ΔA = opnorm(K2 - K1)
    bound = gap > 0 ? 2 * ΔA / gap : Inf
    return (; mode, x1=Float64(x1), x2=Float64(x2),
        sigma=Float64(S1[mode]), gap=Float64(gap),
        delta_W_norm=Float64(ΔA), actual_sin_theta=actual,
        davis_kahan_bound=Float64(bound))
end

"""
    physical_observables(ffs, kinetic) -> NamedTuple

Integrated total torque, total kinetic energy and the five lowest free-boundary energies of
a completed kinetic solve.
"""
function physical_observables(ffs, kinetic)
    kinetic === nothing && error("physical_observables: the run produced no KineticForces result")
    methods = kinetic.total.method_results
    isempty(methods) && error("physical_observables: KineticForces produced no method result")
    method_key = haskey(methods, "fgar") ? "fgar" : first(sort!(collect(keys(methods))))
    method = methods[method_key]
    et = ffs.free_boundary === nothing ? Float64[] : sort(real.(ffs.free_boundary.et))
    n_res = isempty(kinetic.species) ?
        length(method.resonance_psis) :
        sum(haskey(st.method_results, method_key) ? length(st.method_results[method_key].resonance_psis) : 0
            for (_, st) in kinetic.species; init=0)
    return (; method=method_key,
        total_torque=real(method.total_torque),
        total_torque_imag=imag(method.total_torque),
        total_energy=method.total_energy,
        free_boundary_energies=et[1:min(5, length(et))],
        n_resonances=n_res)
end

"""
    negative_control(data, x; relative_step=1e-4, gate_tolerance=1e-3) -> NamedTuple

Seed the center diagonal entry of the kinetic block and require the conditioning gate to
reject it. A `1e-4` relative entry change must move the condition number by more than
`gate_tolerance`; a `1e-12` change is the quiet control.
"""
function negative_control(data, x; relative_step::Real=1e-4, gate_tolerance::Real=1e-3)
    K = kinetic_block(data, Float64(x))
    base = kinetic_condition(data, x).cond
    idx = (size(K, 1) ÷ 2, size(K, 2) ÷ 2)
    scale = maximum(abs, K)
    Kp = copy(K)
    Kp[idx...] += relative_step * scale
    σp = svdvals(Kp)
    cp = maximum(σp) / minimum(σp)
    relative_change = abs(cp / base - 1)
    Kt = copy(K)
    Kt[idx...] += 1e-12 * scale
    σt = svdvals(Kt)
    tiny_change = abs((maximum(σt) / minimum(σt)) / base - 1)
    gate_status = relative_change > gate_tolerance ? :detected_failure : :unexpected_pass
    return (; entry=idx, relative_step=Float64(relative_step),
        matrix_scale=scale, baseline_cond=base, perturbed_cond=cp,
        relative_change=relative_change, gate_tolerance=Float64(gate_tolerance),
        gate_status, tiny_relative_change=tiny_change)
end

"""
    run_kinetic_convergence(case_root; quick=false) -> NamedTuple

Run `TJ_kinetic_calculated_example`, rebuild the kinetic block, scan the resonance in
Float64 and BigFloat, optimize the peak, evaluate the Davis–Kahan bound for modes 1 and 26,
and read the physical observables from the completed solve.
"""
function run_kinetic_convergence(case_root::AbstractString; quick::Bool=false)
    case_dir = joinpath(case_root, "TJ_kinetic_calculated_example")
    isfile(joinpath(case_dir, "gpec.toml")) || error("kinetic: missing $(joinpath(case_dir, "gpec.toml"))")
    run = GeneralizedPerturbedEquilibrium.main([case_dir]; write_output=false)
    ffs = run.ffs
    data = kinetic_spline_data(ffs)
    frozen_peak = 0.9550109949029135
    # Stage 1: wide discovery scan (±5e-4, 500x wider than the 1e-6 peak-location gate) so the
    # search is genuinely falsifiable and cannot succeed by pinning the window near frozen_peak.
    wide_lo, wide_hi = frozen_peak - 5e-4, frozen_peak + 5e-4
    wide_scan = _grid_scan(data, wide_lo, wide_hi, quick ? 101 : 201)
    wide_idx = argmax([r.cond for r in wide_scan])
    (1 < wide_idx < length(wide_scan) &&
     wide_scan[wide_idx].cond > max(wide_scan[1].cond, wide_scan[end].cond)) ||
        error("kinetic: wide-window condition peak is not strictly interior to [$wide_lo, $wide_hi]")
    lo, hi = wide_scan[wide_idx - 1].x, wide_scan[wide_idx + 1].x

    frozen = kinetic_condition(data, frozen_peak)
    fscan = _grid_scan(data, lo, hi, quick ? 101 : 401)
    fpeak_grid = fscan[argmax([r.cond for r in fscan])]

    f64_peak = _golden_max(x -> kinetic_condition(data, x).cond, lo, hi, Float64;
        iters=quick ? 35 : 55)
    f64_peak_cond = kinetic_condition(data, f64_peak).cond

    bits = 128
    bscan = _grid_scan(data, lo, hi, quick ? 21 : 81; precision=BigFloat, bits)
    big_peak = _with_bigfloat_precision(bits) do
        _golden_max(x -> kinetic_condition(data, x; precision=BigFloat).cond,
            BigFloat(lo), BigFloat(hi), BigFloat; iters=quick ? 24 : 42)
    end
    big_peak_cond = _with_bigfloat_precision(bits) do
        kinetic_condition(data, big_peak; precision=BigFloat).cond
    end
    big_peak_cond_256 = _with_bigfloat_precision(256) do
        kinetic_condition(data, BigFloat(big_peak); precision=BigFloat).cond
    end
    big_precision_rel_diff = Float64(abs(big_peak_cond_256 - big_peak_cond) / big_peak_cond_256)

    margin = 1e-9
    (lo + margin < f64_peak < hi - margin) ||
        error("kinetic: Float64 peak $f64_peak hit the discovered bracket boundary [$lo, $hi]")
    (lo + margin < Float64(big_peak) < hi - margin) ||
        error("kinetic: BigFloat peak $(Float64(big_peak)) hit the discovered bracket boundary [$lo, $hi]")

    dk = [davis_kahan(data, f64_peak - 1e-7, f64_peak + 1e-7, k) for k in (1, 26)]
    for d in dk
        (isfinite(d.actual_sin_theta) && isfinite(d.davis_kahan_bound) &&
         d.actual_sin_theta <= d.davis_kahan_bound) ||
            error("kinetic: Davis-Kahan/Wedin bound violated for mode $(d.mode) ($d)")
    end
    obs = physical_observables(ffs, run.kinetic)
    (isfinite(obs.total_torque) && isfinite(obs.total_torque_imag) &&
     isfinite(obs.total_energy) && !isempty(obs.free_boundary_energies) &&
     all(isfinite, obs.free_boundary_energies)) ||
        error("kinetic: physical observables are missing or non-finite ($obs)")

    neg = negative_control(data, frozen_peak)
    neg.gate_status === :unexpected_pass &&
        error("kinetic: the seeded 1e-4 matrix perturbation did not trip the conditioning gate")
    neg.tiny_relative_change < neg.gate_tolerance ||
        error("kinetic: quiet 1e-12 control unexpectedly tripped the conditioning gate ($(neg.tiny_relative_change))")

    isapprox(Float64(big_peak_cond), 2.66e8; rtol=0.05) ||
        error("kinetic: peak condition number $(Float64(big_peak_cond)) is not near the frozen 2.66e8")
    isapprox(f64_peak_cond, Float64(big_peak_cond); rtol=1e-2) ||
        error("kinetic: Float64 peak cond $f64_peak_cond disagrees with 128-bit BigFloat $(Float64(big_peak_cond))")
    big_precision_rel_diff < 1e-12 ||
        error("kinetic: 128-bit vs 256-bit BigFloat peak cond did not converge (rel diff $big_precision_rel_diff)")
    abs(Float64(big_peak) - frozen_peak) <= 1e-6 ||
        error("kinetic: BigFloat peak $(Float64(big_peak)) is not within 1e-6 of the frozen peak $frozen_peak")
    abs(f64_peak - Float64(big_peak)) <= 1e-7 ||
        error("kinetic: Float64 peak $f64_peak disagrees with BigFloat peak $(Float64(big_peak))")

    return (; case_dir, wide_window=(wide_lo, wide_hi), discovered_bracket=(lo, hi),
        frozen_peak, frozen_cond=frozen.cond,
        f64_peak, f64_peak_cond, big_peak=Float64(big_peak),
        big_peak_cond=Float64(big_peak_cond),
        big_precision_rel_diff,
        fscan_n=length(fscan), bscan_n=length(bscan),
        fscan_min_cond=minimum(r.cond for r in fscan),
        fscan_max_cond=maximum(r.cond for r in fscan),
        bscan_min_cond=minimum(r.cond for r in bscan),
        bscan_max_cond=maximum(r.cond for r in bscan),
        fpeak_grid=fpeak_grid.cond, davis_kahan=dk,
        observables=obs, negative_control=neg,
        peak_shift_big_minus_frozen=Float64(big_peak) - frozen_peak,
        peak_shift_f64_minus_frozen=f64_peak - frozen_peak)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("usage: julia kinetic_convergence.jl CASE_ROOT")
    r = run_kinetic_convergence(ARGS[1])
    println("frozen peak ", r.frozen_peak, " cond ", r.frozen_cond)
    println("Float64 peak ", r.f64_peak, " cond ", r.f64_peak_cond)
    println("BigFloat peak ", r.big_peak, " cond ", r.big_peak_cond,
        " shift ", r.peak_shift_big_minus_frozen)
    println("torque ", r.observables.total_torque, " energy ", r.observables.total_energy,
        " energies ", r.observables.free_boundary_energies)
    for d in r.davis_kahan
        println("mode ", d.mode, " gap ", d.gap, " actual ", d.actual_sin_theta,
            " bound ", d.davis_kahan_bound)
    end
    println("negative control ", r.negative_control.gate_status,
        " relative change ", r.negative_control.relative_change)
end
