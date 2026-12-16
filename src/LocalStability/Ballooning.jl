# Ballooning stability driver
import ..Utilities

const BALLOONING_THETA_MAX_CAP = 16.5
const BALLOONING_THETA_SCALE_MULTIPLIER = 10.0
const MATCHING_POINT = 1e-3
# Positive fast-path activation counters: number of Δ' trials reusing a pre-built spline
# (in-place refit or 10-basis Δp' combination) and the dedicated 10-basis Δp' subset.
const _BALLOONING_SPLINE_HITS = Threads.Atomic{Int}(0)
_reset_ballooning_spline_hits!() = (_BALLOONING_SPLINE_HITS[] = 0)
const _BALLOONING_PPRIME_BASIS_HITS = Threads.Atomic{Int}(0)
_reset_ballooning_pprime_basis_hits!() = (_BALLOONING_PPRIME_BASIS_HITS[] = 0)
const _BALLOONING_DIRECT_CUBIC_HITS = Threads.Atomic{Int}(0)
_reset_ballooning_direct_cubic_hits!() = (_BALLOONING_DIRECT_CUBIC_HITS[] = 0)
const _BALLOONING_FAST_EVAL_HITS = Threads.Atomic{Int}(0)
_reset_ballooning_fast_eval_hits!() = (_BALLOONING_FAST_EVAL_HITS[] = 0)
# Default ψ_N window of the α-boundary scans: mid-radius and pedestal, skipping the costly packed axis and far edge.
const BALLOONING_SCAN_PSI_WINDOW = (0.1, 0.99)

# Effective window [lo, min(hi, ψ_edge)]; the grid never extends past psihigh/psi_edge.
_in_ballooning_scan_window(psi::Float64, psi_edge::Float64, window=BALLOONING_SCAN_PSI_WINDOW) =
    window[1] <= psi <= min(window[2], psi_edge)

"""
    compute_ballooning_stability!(locstab_fs, plasma_eq; theta_k=0.0, compute_delta_prime=true, ode_tol=1e-8, verbose=false)

Local high-n stability on every flux surface, threaded over surfaces. Fills `locstab_fs` in place:

  - Column 1: `det(d0bar) * ψ` (Mercier interchange `D_I`)
  - Column 2: `D_R * ψ`, resistive interchange with `H` from [`resistive_interchange_h`](@ref)
  - Column 4: ballooning Δ' (only for ψ ≤ 1 and `compute_delta_prime=true`)

`ode_tol` is the relative and absolute tolerance of the ballooning ODE integration.
"""
function compute_ballooning_stability!(
    locstab_fs::Matrix{Float64},
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    compute_delta_prime::Bool=true,
    ode_tol::Float64=1e-8,
    verbose::Bool=false,
    fast_eval::Bool=false,
    _surface_bases=nothing,
    _perturb_psi_window::Union{Nothing,Tuple{Float64,Float64}}=nothing
)

    if verbose
        println("Evaluating local high-n ballooning stability...")
    end

    xs = plasma_eq.profiles.xs
    num_psi = length(xs)
    psi_edge = xs[end]
    # Shared read-only poloidal grid across all surfaces so task-local spline workspaces
    # reuse their periodic LU cache and transpose buffers with zero per-surface rebuilds.
    shared_theta_grid = Vector{Float64}(plasma_eq.rzphi_ys)
    n_theta = length(shared_theta_grid)

    function _eval_ballooning_surface!(flux_surface_index::Int, bf_fs_buf::Matrix{Float64},
                                       n0_fs_buf::Matrix{Float64}, spline_ws,
                                       y8_buf::Union{Nothing,Vector{SVector{8,Float64}}},
                                       z8_buf::Union{Nothing,Vector{SVector{8,Float64}}})
        psi = xs[flux_surface_index]
        in_win = _surface_bases !== nothing && _perturb_psi_window !== nothing &&
                 _in_ballooning_scan_window(psi, psi_edge, _perturb_psi_window)
        base = _build_ballooning_surface_base(
            flux_surface_index, plasma_eq, theta_k;
            need_perturb_basis=in_win,
            need_q_basis=false,
            theta_grid=shared_theta_grid
        )
        in_win && (_surface_bases[flux_surface_index] = base)
        coeff_data = _prepare_ballooning_coefficients(
            base;
            corr_qprime=0.0,
            corr_pprime=0.0,
            compute_di=true,
            bf_fs_buf=bf_fs_buf,
            n0_fs_buf=n0_fs_buf,
            spline_ws=spline_ws,
            count_hit=false
        )
        h = resistive_interchange_h(flux_surface_index, plasma_eq)
        locstab_fs[flux_surface_index, 1] = coeff_data.di * psi
        # D_R uses the reported D_I; only H comes from surface averages.
        locstab_fs[flux_surface_index, 2] = (coeff_data.di + (h - 0.5)^2) * psi

        if compute_delta_prime && psi <= 1.0
            result = integrate_ballooning_ode(
                coeff_data.ode_coefficient_spline;
                theta_k=theta_k,
                tol=ode_tol,
                fast_eval=fast_eval,
                _y8_buf=y8_buf,
                _z8_buf=z8_buf
            )
            locstab_fs[flux_surface_index, 4] = result.value
        end
        return nothing
    end

    if Utilities._use_threads() && num_psi >= 2
        # Checked-out per-task scratch pool (safe under `:greedy` task migration).
        n_slots = max(1, min(num_psi, Threads.nthreads()))
        ws_pool = Channel{Tuple{Matrix{Float64},Matrix{Float64},_BallooningSplineWorkspace,
            Union{Nothing,Vector{SVector{8,Float64}}},Union{Nothing,Vector{SVector{8,Float64}}}}}(n_slots)
        for _ in 1:n_slots
            y8_b = fast_eval ? Vector{SVector{8,Float64}}(undef, n_theta) : nothing
            z8_b = fast_eval ? Vector{SVector{8,Float64}}(undef, n_theta) : nothing
            put!(ws_pool, (Matrix{Float64}(undef, n_theta, 7), Matrix{Float64}(undef, n_theta, 4),
                _BallooningSplineWorkspace(), y8_b, z8_b))
        end

        # All data is thread-local; `:greedy` scheduling measured fastest for this workload.
        Threads.@threads :greedy for flux_surface_index in 1:num_psi
            local bf_fs_buf, n0_fs_buf, spline_ws, y8_b, z8_b = take!(ws_pool)
            try
                _eval_ballooning_surface!(flux_surface_index, bf_fs_buf, n0_fs_buf, spline_ws, y8_b, z8_b)
            finally
                put!(ws_pool, (bf_fs_buf, n0_fs_buf, spline_ws, y8_b, z8_b))
            end
        end
    else
        let bf_fs_buf = Matrix{Float64}(undef, n_theta, 7),
            n0_fs_buf = Matrix{Float64}(undef, n_theta, 4),
            spline_ws = _BallooningSplineWorkspace(),
            y8_b = fast_eval ? Vector{SVector{8,Float64}}(undef, n_theta) : nothing,
            z8_b = fast_eval ? Vector{SVector{8,Float64}}(undef, n_theta) : nothing
            for flux_surface_index in 1:num_psi
                _eval_ballooning_surface!(flux_surface_index, bf_fs_buf, n0_fs_buf, spline_ws, y8_b, z8_b)
            end
        end
    end

    if verbose
        println("Ballooning analysis complete.")
    end

end

"""
    resistive_interchange_h(flux_surface_index, plasma_eq)

The `H` of the resistive interchange criterion `D_R = D_I + (H - 1/2)²` at one flux surface,
from flux-surface averages of field and metric quantities [Glasser-Greene-Johnson; Glasser
Phys. Plasmas 23, 112506 (2016)].
"""
function resistive_interchange_h(flux_surface_index::Int, plasma_eq::Equilibrium.PlasmaEquilibrium)
    profiles = plasma_eq.profiles
    ntheta = length(plasma_eq.rzphi_ys)
    ff_fs = zeros(ntheta, 3)

    psi = profiles.xs[flux_surface_index]
    twopif = profiles.F_spline.y[flux_surface_index]
    p1 = profiles.P_deriv(psi)
    v1 = profiles.dVdpsi_spline.y[flux_surface_index]
    q = profiles.q_spline.y[flux_surface_index]
    q1 = profiles.q_deriv(psi)
    chi1 = 2π * plasma_eq.psio

    for itheta in 1:ntheta
        theta = plasma_eq.rzphi_ys[itheta]

        f1 = plasma_eq.rzphi_rsquared.nodal_derivs.partials[1, flux_surface_index, itheta]
        f2 = plasma_eq.rzphi_offset.nodal_derivs.partials[1, flux_surface_index, itheta]
        jac = plasma_eq.rzphi_jac.nodal_derivs.partials[1, flux_surface_index, itheta]
        fy1 = plasma_eq.rzphi_rsquared.nodal_derivs.partials[3, flux_surface_index, itheta]
        fy2 = plasma_eq.rzphi_offset.nodal_derivs.partials[3, flux_surface_index, itheta]
        fy3 = plasma_eq.rzphi_nu.nodal_derivs.partials[3, flux_surface_index, itheta]

        rfac = sqrt(f1)
        eta = 2π * (theta + f2)
        r = plasma_eq.ro + rfac * cos(eta)

        v21 = fy1 / (2.0 * rfac * jac)
        v22 = (1.0 + fy2) * 2π * rfac / jac
        v23 = fy3 * r / jac
        v33 = 2π * r / jac
        bsq = chi1^2 * (v21^2 + v22^2 + (v23 + q * v33)^2)
        dpsisq = (2π * r)^2 * (v21^2 + v22^2)

        ff_fs[itheta, 1] = bsq / dpsisq
        ff_fs[itheta, 2] = 1.0 / dpsisq
        ff_fs[itheta, 3] = bsq
        @views ff_fs[itheta, :] .*= jac / v1
    end

    avg = FastInterpolations.integrate(cubic_interp(plasma_eq.rzphi_ys, Series(ff_fs); bc=PeriodicBC()))

    return twopif * p1 * v1 / (q1 * chi1^3) * (avg[2] - avg[1] / avg[3])
end





# Three-vector dot product in the FMA accumulation order of x86_64 OpenBLAS `BLAS.ddot`
# (the path taken by `LinearAlgebra.dot` on the small `Vector`s used before this loop was
# scalarized). StaticArrays' `dot` evaluates `x₁y₁ + x₂y₂ + x₃y₃` without FMA, which perturbs
# near-axis cancellation in the surface background at the 1e-9 level.
@inline _ballooning_dot3(a::SVector{3,Float64}, b::SVector{3,Float64}) =
    fma(a[3], b[3], fma(a[2], b[2], a[1] * b[1]))

# Determinant of a 2×2 matrix in the exact operation order of `LinearAlgebra.det`
# (triangular short-circuit, otherwise generic LU with row-maximum pivoting).
@inline function _ballooning_det2x2(a::Float64, b::Float64, c::Float64, d::Float64)
    (iszero(b) || iszero(c)) && return a * d
    if abs(c) > abs(a)
        l21 = a * inv(c)
        u22 = b - l21 * d
        return -(c * u22)
    end
    iszero(a) && return 0.0
    l21 = c * inv(a)
    u22 = d - l21 * b
    return a * u22
end

function _collect_surface_response_background(
    flux_surface_index::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium,
    theta_grid::AbstractVector{<:Real}
)::NamedTuple
    profiles = plasma_eq.profiles

    theta_vals = Float64.(theta_grid)
    ntheta = length(theta_vals)

    psi0 = profiles.xs[flux_surface_index]
    q0 = Float64(profiles.q_spline.y[flux_surface_index])
    q0prime = Float64(profiles.q_deriv(psi0))
    p0prime = Float64(profiles.P_deriv(psi0))
    two_pi_f0 = Float64(profiles.F_spline.y[flux_surface_index])
    chi_prime0 = Float64(2pi * plasma_eq.psio)

    f0 = zeros(ntheta, 4)
    fx0 = zeros(ntheta, 4)
    fy0 = zeros(ntheta, 4)
    fxy0 = zeros(ntheta, 4)
    rho0 = zeros(ntheta)
    eta0 = zeros(ntheta)
    r0 = zeros(ntheta)
    gradpsi_sq0 = zeros(ntheta)
    h_theta0 = zeros(ntheta)
    C_theta = zeros(ntheta)
    Iper0 = zeros(ntheta)
    kappas0 = zeros(ntheta)
    bsq0 = zeros(ntheta)
    jac0 = zeros(ntheta)
    bdot_theta_phi0 = zeros(ntheta)
    v0 = zeros(ntheta, 3, 3)
    v_zeta_psi0 = zeros(ntheta, 3)
    v_psi_theta0 = zeros(ntheta, 3)
    rz = (
        plasma_eq.rzphi_rsquared,
        plasma_eq.rzphi_offset,
        plasma_eq.rzphi_nu,
        plasma_eq.rzphi_jac
    )

    for i in eachindex(theta_vals)
        theta = theta_vals[i]
        f1 = rz[1].nodal_derivs.partials[1, flux_surface_index, i]
        f2 = rz[2].nodal_derivs.partials[1, flux_surface_index, i]
        f3 = rz[3].nodal_derivs.partials[1, flux_surface_index, i]
        f4 = rz[4].nodal_derivs.partials[1, flux_surface_index, i]
        fx1 = rz[1].nodal_derivs.partials[2, flux_surface_index, i]
        fx2 = rz[2].nodal_derivs.partials[2, flux_surface_index, i]
        fx3 = rz[3].nodal_derivs.partials[2, flux_surface_index, i]
        fx4 = rz[4].nodal_derivs.partials[2, flux_surface_index, i]
        fy1 = rz[1].nodal_derivs.partials[3, flux_surface_index, i]
        fy2 = rz[2].nodal_derivs.partials[3, flux_surface_index, i]
        fy3 = rz[3].nodal_derivs.partials[3, flux_surface_index, i]
        fy4 = rz[4].nodal_derivs.partials[3, flux_surface_index, i]
        fxy1 = rz[1].nodal_derivs.partials[4, flux_surface_index, i]
        fxy2 = rz[2].nodal_derivs.partials[4, flux_surface_index, i]
        fxy3 = rz[3].nodal_derivs.partials[4, flux_surface_index, i]
        fxy4 = rz[4].nodal_derivs.partials[4, flux_surface_index, i]

        rho = sqrt(f1)
        eta = 2pi * (theta + f2)
        ceta = cos(eta)
        seta = sin(eta)
        r = plasma_eq.ro + rho * ceta
        jac = f4

        rho_psi = fx1 / (2 * rho)
        rho_theta = fy1 / (2 * rho)
        rho_psitheta = fxy1 / (2 * rho) - fx1 * fy1 / (4 * f1 * rho)

        eta_psi = 2pi * fx2
        eta_theta = 2pi * (1 + fy2)
        eta_psitheta = 2pi * fxy2

        Rpsi = rho_psi * ceta - rho * seta * eta_psi
        Rtheta = rho_theta * ceta - rho * seta * eta_theta
        Zpsi = rho_psi * seta + rho * ceta * eta_psi
        Ztheta = rho_theta * seta + rho * ceta * eta_theta

        Rpsitheta =
            rho_psitheta * ceta -
            rho_psi * seta * eta_theta -
            rho_theta * seta * eta_psi -
            rho * ceta * eta_psi * eta_theta -
            rho * seta * eta_psitheta

        Zpsitheta =
            rho_psitheta * seta +
            rho_psi * ceta * eta_theta +
            rho_theta * ceta * eta_psi -
            rho * seta * eta_psi * eta_theta +
            rho * ceta * eta_psitheta

        v11 = fx1 / (2 * rho * jac)
        v12 = fx2 * 2pi * rho / jac
        v13 = fx3 * r / jac
        v21 = fy1 / (2 * rho * jac)
        v22 = (1 + fy2) * 2pi * rho / jac
        v23 = fy3 * r / jac
        v33 = 2pi * r / jac

        w11 = (1 + fy2) * (2pi)^2 * rho * r / jac
        w12 = -fy1 * pi * r / (rho * jac)
        w21 = -fx2 * (2pi)^2 * r * rho / jac
        w22 = fx1 * pi * r / (rho * jac)
        w31 = (fx2 * fy3 - fx3 * (1 + fy2)) * 2pi * r * rho / jac
        w32 = (fx3 * fy1 - fx1 * fy3) * r / (2 * rho * jac)
        w33 = 1 / (2pi * r)

        grad_psi = SVector(w11, w12, 0.0)
        grad_theta = SVector(w21, w22, 0.0)
        grad_zeta = SVector(w31, w32, w33)

        v_theta_zeta = SVector(v11, v12, v13)
        v_zeta_psi = SVector(v21, v22, v23)
        v_psi_theta = SVector(0.0, 0.0, v33)

        B_vec = (v_zeta_psi + q0 * v_psi_theta) * chi_prime0
        bsq = _ballooning_dot3(B_vec, B_vec)
        gradpsi_sq = _ballooning_dot3(grad_psi, grad_psi)

        f0[i, 1] = f1
        f0[i, 2] = f2
        f0[i, 3] = f3
        f0[i, 4] = f4
        fx0[i, 1] = fx1
        fx0[i, 2] = fx2
        fx0[i, 3] = fx3
        fx0[i, 4] = fx4
        fy0[i, 1] = fy1
        fy0[i, 2] = fy2
        fy0[i, 3] = fy3
        fy0[i, 4] = fy4
        fxy0[i, 1] = fxy1
        fxy0[i, 2] = fxy2
        fxy0[i, 3] = fxy3
        fxy0[i, 4] = fxy4
        rho0[i] = rho
        eta0[i] = eta
        r0[i] = r
        gradpsi_sq0[i] = gradpsi_sq
        h_theta0[i] = fy3 / (2pi)
        C_theta[i] = (Rpsitheta * Ztheta - Rtheta * Zpsitheta) / (Rpsi * Ztheta - Rtheta * Zpsi)
        Iper0[i] = _ballooning_dot3(q0 * grad_theta - grad_zeta, grad_psi) / gradpsi_sq
        bsq0[i] = bsq
        jac0[i] = jac
        bdot_theta_phi0[i] = _ballooning_dot3(B_vec, v_theta_zeta)
        v0[i, 1, 1] = v11
        v0[i, 1, 2] = v12
        v0[i, 1, 3] = v13
        v0[i, 2, 1] = v21
        v0[i, 2, 2] = v22
        v0[i, 2, 3] = v23
        v0[i, 3, 1] = 0.0
        v0[i, 3, 2] = 0.0
        v0[i, 3, 3] = v33
        v_zeta_psi0[i, 1] = v21
        v_zeta_psi0[i, 2] = v22
        v_zeta_psi0[i, 3] = v23
        v_psi_theta0[i, 1] = 0.0
        v_psi_theta0[i, 2] = 0.0
        v_psi_theta0[i, 3] = v33
    end

    dbsq_dtheta = _periodic_fft_lowpass_derivative(bsq0, theta_vals; nkeep=16)
    dinvbsq_dtheta = .-dbsq_dtheta ./ (bsq0 .^ 2)

    kappas0 .= -dinvbsq_dtheta .* two_pi_f0 ./ (2 .* jac0)

    int_fs = hcat(1 ./ gradpsi_sq0, r0 .* r0 ./ gradpsi_sq0)
    @views int_fs[end, :] .= int_fs[1, :]
    int_vals = FastInterpolations.integrate(cubic_interp(theta_vals, Series(int_fs); bc=PeriodicBC()))
    I0 = Float64(int_vals[1])
    IR = Float64(int_vals[2])
    Delta_tilde = Float64(I0 * two_pi_f0^2 + chi_prime0^2)

    return (
        theta_grid=theta_vals,
        q0=q0,
        q0prime=q0prime,
        p0prime=p0prime,
        two_pi_f0=two_pi_f0,
        chi_prime0=chi_prime0,
        r0=r0,
        rho0=rho0,
        eta0=eta0,
        f0=f0,
        fx0=fx0,
        fy0=fy0,
        fxy0=fxy0,
        gradpsi_sq0=gradpsi_sq0,
        h_theta0=h_theta0,
        C_theta=C_theta,
        Iper0=Iper0,
        bsq0=bsq0,
        jac0=jac0,
        bdot_theta_phi0=bdot_theta_phi0,
        v0=v0,
        v_zeta_psi0=v_zeta_psi0,
        v_psi_theta0=v_psi_theta0,
        kappas0=kappas0,
        I0=I0,
        IR=IR,
        Delta_tilde=Delta_tilde
    )
end

# FFTW plan creation is not thread-safe, so cache one complex FFT/IFFT plan pair per transform
# length under a lock (matching the original complex-FFT derivative bit-for-bit). Executing a
# cached plan via `mul!` with per-call buffers is thread-safe.
# The cache is FIFO-bounded: `_BALLOONING_FFT_PLAN_ORDER` tracks insertion order and the
# oldest plans are evicted once `MAX_FFT_PLAN_CACHE` is reached (bounded memory under the
# arbitrary transform sizes of a scan). `empty!`/`clear!` on the cache stay safe: the order
# vector is only consulted under the lock and stale keys are skipped while evicting.
const MAX_FFT_PLAN_CACHE = 32
const _BALLOONING_FFT_PLAN_LOCK = ReentrantLock()
const _BALLOONING_FFT_PLAN_CACHE = Dict{Int, Any}()
const _BALLOONING_FFT_PLAN_ORDER = Int[]

function _ballooning_fft_plans(n::Int)
    lock(_BALLOONING_FFT_PLAN_LOCK)
    try
        cached = get(_BALLOONING_FFT_PLAN_CACHE, n, nothing)
        if cached !== nothing
            if cached[1].plan != C_NULL && cached[2].p.plan != C_NULL
                return cached
            end
            delete!(_BALLOONING_FFT_PLAN_CACHE, n)
        end

        plans = (
            FFTW.plan_fft(Vector{ComplexF64}(undef, n)),
            FFTW.plan_ifft(Vector{ComplexF64}(undef, n))
        )
        # An external `empty!` leaves stale keys in the order queue: prune them before appending.
        filter!(k -> haskey(_BALLOONING_FFT_PLAN_CACHE, k), _BALLOONING_FFT_PLAN_ORDER)
        _BALLOONING_FFT_PLAN_CACHE[n] = plans
        push!(_BALLOONING_FFT_PLAN_ORDER, n)

        # FIFO eviction of the oldest entries; drop order entries whose cache key is gone.
        while length(_BALLOONING_FFT_PLAN_CACHE) > MAX_FFT_PLAN_CACHE
            if isempty(_BALLOONING_FFT_PLAN_ORDER)
                delete!(_BALLOONING_FFT_PLAN_CACHE, first(keys(_BALLOONING_FFT_PLAN_CACHE)))
            else
                delete!(_BALLOONING_FFT_PLAN_CACHE, popfirst!(_BALLOONING_FFT_PLAN_ORDER))
            end
        end
        return plans
    finally
        unlock(_BALLOONING_FFT_PLAN_LOCK)
    end
end

"""
    reset_caches!()

Clear cached FFTW plans (which carry raw C pointers invalid across pkgimage/sysimage
deserialization) and reset LocalStability diagnostic hit counters.
"""
function reset_caches!()
    lock(_BALLOONING_FFT_PLAN_LOCK)
    try
        empty!(_BALLOONING_FFT_PLAN_CACHE)
        empty!(_BALLOONING_FFT_PLAN_ORDER)
    finally
        unlock(_BALLOONING_FFT_PLAN_LOCK)
    end
    _reset_ballooning_spline_hits!()
    _reset_ballooning_pprime_basis_hits!()
    _reset_ballooning_direct_cubic_hits!()
    _reset_ballooning_fast_eval_hits!()
    _DP5_PAIR2_MODE[] = Int8(-1)
    _BALLOONING_INTERP_VEC_MODE[] = Int8(-1)
    _BALLOONING_INTERP_RANGE_MODE[] = Int8(-1)
    return nothing
end

function _periodic_fft_lowpass_derivative(
    vals::AbstractVector{<:Real},
    xs::AbstractVector{<:Real};
    nkeep::Int=32
)
    nfull = length(vals)
    n = nfull - 1
    if n < 2
        throw(ArgumentError("Need at least 3 periodic samples for FFT derivative"))
    end

    period = Float64(xs[end] - xs[1])
    if !(period > 0.0)
        throw(ArgumentError("Periodic grid must span a positive interval"))
    end

    maxmode = min(nkeep, fld(n, 2))
    fplan, ifplan = _ballooning_fft_plans(n)

    in_buf = Vector{ComplexF64}(undef, n)
    coeffs = Vector{ComplexF64}(undef, n)
    deriv_coeffs = zeros(ComplexF64, n)
    out_buf = Vector{ComplexF64}(undef, n)

    @inbounds for j in 1:n
        in_buf[j] = ComplexF64(vals[j])
    end
    mul!(coeffs, fplan, in_buf)

    half = div(n, 2) + 1
    @inbounds for j in 1:n
        mode = j <= half ? j - 1 : j - 1 - n
        if abs(mode) <= maxmode
            deriv_coeffs[j] = (im * 2pi * mode / period) * coeffs[j]
        end
    end

    mul!(out_buf, ifplan, deriv_coeffs)
    deriv = Vector{Float64}(undef, n + 1)
    @inbounds for j in 1:n
        deriv[j] = real(out_buf[j])
    end
    deriv[n + 1] = deriv[1]
    return deriv
end

function _calculate_i_per_perturbed(
    bg::NamedTuple,
    theta_grid::AbstractVector,
    corr_qprime::Float64,
    corr_pprime::Float64;
    theta_k::Float64=0.0
)
    H = bg.q0 .+ bg.h_theta0
    A = 4pi^2 .* bg.r0 .* bg.r0 ./ (bg.chi_prime0^2 .* bg.gradpsi_sq0)
    B = bg.two_pi_f0^2 ./ (bg.chi_prime0^2 .* bg.gradpsi_sq0)

    weight_fs = hcat(H .* A, H .* B)
    @views weight_fs[end, :] .= weight_fs[1, :]
    weight_int = FastInterpolations.integrate(cubic_interp(theta_grid, Series(weight_fs); bc=PeriodicBC()))
    Abar_w = weight_int[1] / bg.q0
    Bbar_w = weight_int[2] / bg.q0

    denom = 1.0 + Bbar_w

    AperP = H .* ((A .- Abar_w) .- (Abar_w / denom) .* (B .- Bbar_w))
    Aperq = bg.h_theta0 ./ bg.q0 .+ (H ./ bg.q0) .* ((B .- Bbar_w) ./ denom)

    dI_dtheta = AperP .* corr_pprime .+ Aperq .* corr_qprime

    dI_dtheta_periodic = Vector{Float64}(dI_dtheta)
    dI_dtheta_periodic[end] = dI_dtheta_periodic[1]
    i_per_primitive = vec(FastInterpolations.cumulative_integrate(cubic_interp(theta_grid, dI_dtheta_periodic; bc=PeriodicBC())))
    i_per_spl = cubic_interp(Float64.(theta_grid), i_per_primitive; bc=CubicFit())

    theta_min = theta_grid[1]
    theta_period = theta_grid[end] - theta_min
    theta_k_wrapped = mod(theta_k - theta_min, theta_period) + theta_min
    i_per_theta_k = i_per_spl(theta_k_wrapped)
    i_per_perturbed = copy(i_per_primitive .- i_per_theta_k)


    return i_per_perturbed
end

function _ballooning_theta_scale(
    periodic::AbstractVector,
    peculiar_1st::AbstractVector,
    peculiar_2nd::AbstractVector;
    fallback::Float64=BALLOONING_THETA_MAX_CAP
)
    theta_scale = 0.0
    for idx in eachindex(periodic, peculiar_1st, peculiar_2nd)
        a0 = periodic[idx]
        a1 = peculiar_1st[idx]
        a2 = peculiar_2nd[idx]
        if Base.isfinite(a0) && Base.isfinite(a1) && Base.isfinite(a2) && Base.abs(a2) > Base.eps(Float64)
            c = a0 - a1^2 / (4.0 * a2)
            local_scale = Base.sqrt(Base.abs(c / a2))
            Base.isfinite(local_scale) && (theta_scale = Base.max(theta_scale, local_scale))
        end
    end
    return theta_scale > 0.0 ? theta_scale : fallback
end

struct BallooningSurfaceBase
    theta_grid::Vector{Float64}
    theta_min::Float64
    theta_period::Float64
    theta_k_wrapped::Float64
    theta_k_reference::Float64
    q0::Float64
    q0prime::Float64
    p0prime::Float64
    two_pi_f0::Float64
    chi_prime0::Float64
    bsq::Vector{Float64}
    gradpsi_sq0::Vector{Float64}
    jac_arr::Vector{Float64}
    jac_chiprime::Vector{Float64}
    jac_psi::Vector{Float64}
    bsq_psi::Vector{Float64}
    kappas::Vector{Float64}
    i_per0_shifted::Vector{Float64}
    i_per0_thetak_shift::Float64
    kappaw_periodic_base::Vector{Float64}
    i_per_P_shifted::Vector{Float64}
    i_per_q_shifted::Vector{Float64}
end

function _build_ballooning_surface_base(
    flux_surface_index::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium,
    theta_k::Float64;
    need_perturb_basis::Bool=true,
    need_q_basis::Bool=need_perturb_basis,
    theta_grid::Vector{Float64}=Vector{Float64}(plasma_eq.rzphi_ys)
)
    bg = _collect_surface_response_background(flux_surface_index, plasma_eq, theta_grid)

    theta_min = theta_grid[1]
    theta_period = theta_grid[end] - theta_min
    theta_k_wrapped = mod(theta_k - theta_min, theta_period) + theta_min
    theta_k_reference = Float64(theta_k)

    i_per0_periodic = Vector{Float64}(bg.Iper0)
    i_per0_periodic[end] = i_per0_periodic[1]
    i_per0_spl = cubic_interp(theta_grid, i_per0_periodic; bc=PeriodicBC())
    i_per0_theta_k = i_per0_spl(theta_k_wrapped)
    i_per0_theta_ref = i_per0_spl(theta_min)
    i_per0_thetak_shift = i_per0_theta_k - i_per0_theta_ref
    i_per0_shifted = bg.Iper0 .- i_per0_theta_k

    two_pi_f = bg.two_pi_f0
    q = bg.q0
    q_derivative = bg.q0prime
    chi_prime = bg.chi_prime0
    bsq = bg.bsq0
    jac_arr = bg.jac0
    mtheta = length(theta_grid) - 1

    jac_psi = Vector{Float64}(undef, mtheta + 1)
    bsq_psi = Vector{Float64}(undef, mtheta + 1)

    @inbounds for itheta in 0:mtheta
        idx = itheta + 1
        jp = bg.fx0[idx, 4]
        jac_psi[idx] = jp
        jac0 = bg.jac0[idx]
        rho0 = bg.rho0[idx]
        drfac_dp = bg.fx0[idx, 1] / (2 * rho0)
        eta_dp = 2pi * bg.fx0[idx, 2]
        dr_dp = drfac_dp * cos(bg.eta0[idx]) - rho0 * sin(bg.eta0[idx]) * eta_dp

        dv21_dp =
            (bg.fxy0[idx, 1] / (2 * rho0) - bg.fx0[idx, 1] * bg.fy0[idx, 1] / (4 * bg.f0[idx, 1] * rho0)) / jac0 -
            bg.v0[idx, 2, 1] * jp / jac0
        dv22_dp = (bg.fxy0[idx, 2] * 2pi * rho0 + (1 + bg.fy0[idx, 2]) * 2pi * drfac_dp) / jac0 - bg.v0[idx, 2, 2] * jp / jac0
        dv23_dp = (bg.fxy0[idx, 3] * bg.r0[idx] + bg.fy0[idx, 3] * dr_dp) / jac0 - bg.v0[idx, 2, 3] * jp / jac0
        dv33_dp = (2pi * dr_dp) / jac0 - bg.v0[idx, 3, 3] * jp / jac0

        dbase_dp = SVector(
            dv21_dp + q_derivative * bg.v0[idx, 3, 1],
            dv22_dp + q_derivative * bg.v0[idx, 3, 2],
            dv23_dp + q * dv33_dp + q_derivative * bg.v0[idx, 3, 3]
        )
        dB_dp = dbase_dp * chi_prime
        v_zeta_psi = SVector(bg.v_zeta_psi0[idx, 1], bg.v_zeta_psi0[idx, 2], bg.v_zeta_psi0[idx, 3])
        v_psi_theta = SVector(bg.v_psi_theta0[idx, 1], bg.v_psi_theta0[idx, 2], bg.v_psi_theta0[idx, 3])
        bsq_psi[idx] = 2 * _ballooning_dot3(v_zeta_psi + q * v_psi_theta, dB_dp) * chi_prime
    end

    bmag = sqrt.(bsq)
    spl1_vals = jac_arr .* bg.bdot_theta_phi0 ./ bmag
    spl1_deriv = _periodic_fft_lowpass_derivative(spl1_vals, theta_grid; nkeep=32)

    cell1 = -(jac_psi ./ jac_arr .+ 0.5 .* bsq_psi ./ bsq) ./ chi_prime
    cell2 = spl1_deriv ./ (jac_arr .* bmag)
    cell3 = two_pi_f .* q_derivative ./ (bsq .* jac_arr)
    kappaw_periodic_base = cell1 .+ cell2 .+ cell3
    jac_chiprime = jac_arr ./ chi_prime

    if need_perturb_basis
        i_per_P_shifted = _calculate_i_per_perturbed(bg, theta_grid, 0.0, 1.0; theta_k=theta_k_wrapped)
        i_per_q_shifted = need_q_basis ? _calculate_i_per_perturbed(bg, theta_grid, 1.0, 0.0; theta_k=theta_k_wrapped) : Float64[]
    else
        i_per_P_shifted = Float64[]
        i_per_q_shifted = Float64[]
    end

    return BallooningSurfaceBase(
        theta_grid,
        theta_min,
        theta_period,
        theta_k_wrapped,
        theta_k_reference,
        bg.q0,
        bg.q0prime,
        bg.p0prime,
        bg.two_pi_f0,
        bg.chi_prime0,
        bg.bsq0,
        bg.gradpsi_sq0,
        bg.jac0,
        jac_chiprime,
        jac_psi,
        bsq_psi,
        bg.kappas0,
        i_per0_shifted,
        i_per0_thetak_shift,
        kappaw_periodic_base,
        i_per_P_shifted,
        i_per_q_shifted
    )
end

# Reusable 10-column periodic cubic spline basis for fixed-shear (`corr_qprime == 0`)
# pressure-gradient scans: columns 3, 5, 6 are constant in Δp', columns 2 and 4 are affine,
# column 1 is quadratic, and column 7 is a constant scalar with zero second-derivative moments.
# Both the 10-column `basis_itp` and 7-column `itp` are reused across surfaces sharing the
# same `theta_grid`, avoiding per-surface `CubicSeriesInterpolant` allocations and redundant
# tridiagonal solves while combining nodal values & spline moments linearly per Δp' trial.
mutable struct _BallooningPPrimeBasis{IB,IW}
    base::BallooningSurfaceBase
    theta_grid::Vector{Float64}
    basis_itp::IB
    by::Matrix{Float64}
    bz::Matrix{Float64}
    itp::IW
    yp::Matrix{Float64}
    zp::Matrix{Float64}
    coeffs::Vector{Float64}
    hint::Base.RefValue{Int}
    is_uniform::Bool
    is_strictly_uniform::Bool
    h2_over_6::Float64
    y8::Vector{SVector{8,Float64}}
    z8_sc::Vector{SVector{8,Float64}}
end

# Reusable periodic cubic spline workspace bound to one surface's `theta_grid` and `(n_theta, 7)`
# layout: preserves the exact nodal `bf_fs` evaluation and tridiagonal solve order (bit-exact with
# fresh `cubic_interp`) while reusing `y`, `z`, the LU cache, and point-contiguous transpose buffers
# with zero per-trial heap allocations. When `use_pprime_basis=true` and `corr_qprime == 0`,
# caches and reuses a 10-column `_BallooningPPrimeBasis` across surfaces sharing `theta_grid`.
# If a caller passes a different `theta_grid` object or shape, the workspace safely rebuilds.
mutable struct _BallooningSplineWorkspace
    itp::Any
    theta_grid::Any
    use_pprime_basis::Bool
    pprime_basis::Any
end
_BallooningSplineWorkspace(use_pprime_basis::Bool=false) =
    _BallooningSplineWorkspace(nothing, nothing, use_pprime_basis, nothing)

function _can_refit_series_spline(itp)
    return itp isa FastInterpolations.CubicSeriesInterpolant &&
           hasproperty(itp, :y) && hasproperty(itp, :z) &&
           hasproperty(itp, :cache) && hasproperty(itp, :bc_for_solve) &&
           isdefined(FastInterpolations, :_solve_series_coefficients!) &&
           isdefined(FastInterpolations, :_ensure_point_layout!) &&
           isdefined(FastInterpolations, :precompute_transpose!) &&
           hasmethod(FastInterpolations._solve_series_coefficients!,
               Tuple{typeof(itp.z),typeof(itp.y),typeof(itp.cache),typeof(itp.bc_for_solve)}) &&
           hasmethod(FastInterpolations._ensure_point_layout!, Tuple{typeof(itp)}) &&
           hasmethod(FastInterpolations.precompute_transpose!, Tuple{typeof(itp)})
end

function _fill_pprime_basis_nodes!(B_y::Matrix{Float64}, base::BallooningSurfaceBase)
    n_pts = size(B_y, 1)
    chi_prime = base.chi_prime0
    q_deriv = base.q0prime
    q_deriv2 = q_deriv * q_deriv
    tk = base.theta_k_reference
    tk_q = tk * q_deriv
    tk_q2 = tk_q * tk_q
    tk_q_shift = tk_q + base.i_per0_thetak_shift

    bsq = base.bsq
    gradpsi_sq0 = base.gradpsi_sq0
    jac_chiprime = base.jac_chiprime
    kappas = base.kappas
    i_per0_shifted = base.i_per0_shifted
    kappaw_base = base.kappaw_periodic_base
    i_per_P = base.i_per_P_shifted

    @inbounds for idx in 1:n_pts
        grad_psi_sq = gradpsi_sq0[idx]
        t1 = 1.0 / (chi_prime^2 * grad_psi_sq)
        t2 = grad_psi_sq / bsq[idx]
        i0 = i_per0_shifted[idx]
        ip = i_per_P[idx]
        ks = kappas[idx]

        # Col 1 = B_y[:, 1] + Δp' * B_y[:, 2] + (Δp')^2 * B_y[:, 3]
        B_y[idx, 1] = t1 + t2 * (i0^2 - 2.0 * tk_q * i0 + tk_q2)
        B_y[idx, 2] = t2 * (2.0 * ip * (i0 - tk_q))
        B_y[idx, 3] = t2 * (ip^2)
        # Col 2 = B_y[:, 4] + Δp' * B_y[:, 5]
        B_y[idx, 4] = t2 * (2.0 * q_deriv * i0 - 2.0 * tk * q_deriv2)
        B_y[idx, 5] = t2 * (2.0 * q_deriv * ip)
        # Col 3 (constant in Δp')
        B_y[idx, 6] = t2 * q_deriv2
        # Col 4 = B_y[:, 7] + Δp' * B_y[:, 8]
        B_y[idx, 7] = kappaw_base[idx] + tk_q_shift * ks
        B_y[idx, 8] = -ks * ip
        # Col 5, Col 6 (constant in Δp')
        B_y[idx, 9] = q_deriv * ks
        B_y[idx, 10] = jac_chiprime[idx]
    end
    @views B_y[n_pts, :] .= B_y[1, :]
    return nothing
end

function _sync_pprime_constant_cols!(pb::_BallooningPPrimeBasis)
    by = pb.by
    bz = pb.bz
    y = pb.itp.y
    z = pb.itp.z
    yp = pb.yp
    zp = pb.zp
    n_pts = size(by, 1)
    @inbounds for idx in 1:n_pts
        y[idx, 3] = by[idx, 6];  yp[3, idx] = by[idx, 6]
        z[idx, 3] = bz[idx, 6];  zp[3, idx] = bz[idx, 6]
        y[idx, 5] = by[idx, 9];  yp[5, idx] = by[idx, 9]
        z[idx, 5] = bz[idx, 9];  zp[5, idx] = bz[idx, 9]
        y[idx, 6] = by[idx, 10]; yp[6, idx] = by[idx, 10]
        z[idx, 6] = bz[idx, 10]; zp[6, idx] = bz[idx, 10]
        z[idx, 7] = 0.0;         zp[7, idx] = 0.0
    end
    return nothing
end

function _build_ballooning_pprime_basis(base::BallooningSurfaceBase)
    isempty(base.i_per_P_shifted) && return nothing
    theta_grid = base.theta_grid
    n_pts = length(theta_grid)

    B_y = Matrix{Float64}(undef, n_pts, 10)
    _fill_pprime_basis_nodes!(B_y, base)

    basis_itp = cubic_interp(theta_grid, Series(B_y); bc=PeriodicBC())
    _can_refit_series_spline(basis_itp) || return nothing

    # Build a reusable 7-column interpolant once; constant columns (3, 5, 6) and zero moments
    # on column 7 are synchronized from `basis_itp` without re-solving them per Δp' trial.
    y_work = Matrix{Float64}(undef, n_pts, 7)
    p0_chiprime = base.p0prime / base.chi_prime0
    @inbounds for idx in 1:n_pts
        y_work[idx, 1] = B_y[idx, 1]
        y_work[idx, 2] = B_y[idx, 4]
        y_work[idx, 3] = B_y[idx, 6]
        y_work[idx, 4] = B_y[idx, 7]
        y_work[idx, 5] = B_y[idx, 9]
        y_work[idx, 6] = B_y[idx, 10]
        y_work[idx, 7] = p0_chiprime
    end
    work_itp = cubic_interp(theta_grid, Series(y_work); bc=PeriodicBC())
    _can_refit_series_spline(work_itp) || return nothing
    FastInterpolations.precompute_transpose!(work_itp)
    yp, zp = FastInterpolations._ensure_point_layout!(work_itp)

    theta_min = first(theta_grid)
    theta_period = last(theta_grid) - theta_min
    is_uniform = _check_uniform_ballooning_vec(work_itp.cache.x, theta_min, theta_period, n_pts)
    is_strictly_uniform = _check_strictly_uniform_ballooning_vec(work_itp.cache.x, theta_min, theta_period, n_pts)
    h_nom = theta_period / (n_pts - 1)
    h2_over_6 = (h_nom * h_nom) * (1.0 / 6.0)
    pb = _BallooningPPrimeBasis(
        base, theta_grid, basis_itp, basis_itp.y, basis_itp.z,
        work_itp, yp, zp, Vector{Float64}(undef, 7), Ref(1), is_uniform,
        is_strictly_uniform, h2_over_6,
        Vector{SVector{8,Float64}}(undef, n_pts),
        Vector{SVector{8,Float64}}(undef, n_pts)
    )
    _sync_pprime_constant_cols!(pb)
    return pb
end

function _refit_ballooning_pprime_basis!(pb::_BallooningPPrimeBasis, base::BallooningSurfaceBase)
    _fill_pprime_basis_nodes!(pb.by, base)
    FastInterpolations._solve_series_coefficients!(pb.bz, pb.by, pb.basis_itp.cache, pb.basis_itp.bc_for_solve)
    pb.base = base
    _sync_pprime_constant_cols!(pb)
    return pb
end

function _ensure_ballooning_pprime_basis!(ws::_BallooningSplineWorkspace, base::BallooningSurfaceBase)
    pb = ws.pprime_basis
    if pb isa _BallooningPPrimeBasis
        pb.base === base && return pb
        if pb.theta_grid === base.theta_grid && size(pb.by, 1) == length(base.theta_grid)
            return _refit_ballooning_pprime_basis!(pb, base)
        end
    end
    pb_new = _build_ballooning_pprime_basis(base)
    ws.pprime_basis = pb_new
    return pb_new
end

function _combine_ballooning_pprime_basis!(
    pb::_BallooningPPrimeBasis,
    corr_pprime::Float64;
    count_hit::Bool=true
)
    by = pb.by
    bz = pb.bz
    y = pb.itp.y
    z = pb.itp.z
    yp = pb.yp
    zp = pb.zp
    n_pts = size(by, 1)
    dp = corr_pprime
    dp2 = dp * dp
    pprime_chiprime = (pb.base.p0prime + dp) / pb.base.chi_prime0

    @inbounds for idx in 1:n_pts
        y1 = muladd(dp2, by[idx, 3], muladd(dp, by[idx, 2], by[idx, 1]))
        z1 = muladd(dp2, bz[idx, 3], muladd(dp, bz[idx, 2], bz[idx, 1]))
        y2 = muladd(dp, by[idx, 5], by[idx, 4])
        z2 = muladd(dp, bz[idx, 5], bz[idx, 4])
        y4 = muladd(dp, by[idx, 8], by[idx, 7])
        z4 = muladd(dp, bz[idx, 8], bz[idx, 7])

        y[idx, 1] = y1; yp[1, idx] = y1
        z[idx, 1] = z1; zp[1, idx] = z1
        y[idx, 2] = y2; yp[2, idx] = y2
        z[idx, 2] = z2; zp[2, idx] = z2
        y[idx, 4] = y4; yp[4, idx] = y4
        z[idx, 4] = z4; zp[4, idx] = z4
        y[idx, 7] = pprime_chiprime; yp[7, idx] = pprime_chiprime
    end
    @inbounds for k in (1, 2, 4)
        y[n_pts, k] = y[1, k]; yp[k, n_pts] = y[1, k]
        z[n_pts, k] = z[1, k]; zp[k, n_pts] = z[1, k]
    end
    if count_hit
        Threads.atomic_add!(_BALLOONING_PPRIME_BASIS_HITS, 1)
        Threads.atomic_add!(_BALLOONING_SPLINE_HITS, 1)
    end
    return pb.itp
end

# Opt-in L2b padded 8-lane combiner: packs channels 1:6 and pre-scaled (h²/6)*z into aligned
# SVector{8,Float64} tables directly per Δp' trial with zero allocations.
function _combine_ballooning_pprime_basis_padded!(
    pb::_BallooningPPrimeBasis,
    corr_pprime::Float64;
    count_hit::Bool=true
)
    by = pb.by
    bz = pb.bz
    y = pb.itp.y
    y8 = pb.y8
    z8_sc = pb.z8_sc
    n_pts = size(by, 1)
    dp = corr_pprime
    dp2 = dp * dp
    h2_6 = pb.h2_over_6

    @inbounds for idx in 1:n_pts
        y1 = muladd(dp2, by[idx, 3], muladd(dp, by[idx, 2], by[idx, 1]))
        z1 = muladd(dp2, bz[idx, 3], muladd(dp, bz[idx, 2], bz[idx, 1]))
        y2 = muladd(dp, by[idx, 5], by[idx, 4])
        z2 = muladd(dp, bz[idx, 5], bz[idx, 4])
        y3 = by[idx, 6]
        z3 = bz[idx, 6]
        y4 = muladd(dp, by[idx, 8], by[idx, 7])
        z4 = muladd(dp, bz[idx, 8], bz[idx, 7])
        y5 = by[idx, 9]
        z5 = bz[idx, 9]
        y6 = by[idx, 10]
        z6 = bz[idx, 10]

        y[idx, 1] = y1
        y[idx, 2] = y2
        y8[idx] = SVector{8,Float64}(y1, y2, y3, y4, y5, y6, 0.0, 0.0)
        z8_sc[idx] = SVector{8,Float64}(h2_6 * z1, h2_6 * z2, h2_6 * z3, h2_6 * z4, h2_6 * z5, h2_6 * z6, 0.0, 0.0)
    end
    @inbounds begin
        y[n_pts, 1] = y[1, 1]
        y[n_pts, 2] = y[1, 2]
        y8[n_pts] = y8[1]
        z8_sc[n_pts] = z8_sc[1]
    end
    if count_hit
        Threads.atomic_add!(_BALLOONING_PPRIME_BASIS_HITS, 1)
        Threads.atomic_add!(_BALLOONING_SPLINE_HITS, 1)
    end
    return pb.itp
end

function _fit_or_refit_ballooning_spline!(
    ws::_BallooningSplineWorkspace,
    theta_grid,
    bf_fs::Matrix{Float64};
    count_hit::Bool=true
)
    itp = ws.itp
    if itp === nothing || ws.theta_grid !== theta_grid || size(itp.y) != size(bf_fs)
        itp = cubic_interp(theta_grid, Series(bf_fs); bc=PeriodicBC())
        if _can_refit_series_spline(itp)
            FastInterpolations.precompute_transpose!(itp)
            ws.itp = itp
            ws.theta_grid = theta_grid
        end
        return itp
    end
    itp.y === bf_fs || copyto!(itp.y, bf_fs)
    FastInterpolations._solve_series_coefficients!(itp.z, itp.y, itp.cache, itp.bc_for_solve)
    yp, zp = FastInterpolations._ensure_point_layout!(itp)
    transpose!(yp, itp.y)
    transpose!(zp, itp.z)
    count_hit && Threads.atomic_add!(_BALLOONING_SPLINE_HITS, 1)
    return itp
end

function _compute_ballooning_di(
    bf_fs::Matrix{Float64},
    theta_grid::Vector{Float64},
    bsq::Vector{Float64},
    two_pi_f::Float64,
    pressure_gradient::Float64,
    q_derivative::Float64,
    chi_prime::Float64,
    n0_fs_buf
)
    mtheta = length(theta_grid) - 1
    n0_fs = n0_fs_buf === nothing ? Matrix{Float64}(undef, mtheta + 1, 4) : n0_fs_buf
    @inbounds for itheta in 0:mtheta
        idx = itheta + 1
        nb2 = bf_fs[idx, 3]
        jc = bf_fs[idx, 6]
        pp = bf_fs[idx, 7]
        kp = bf_fs[idx, 4]
        sigma = -(two_pi_f * pressure_gradient * q_derivative) / (chi_prime^2 * bsq[idx])
        m0_12 = jc / nb2
        m0_21 = -2.0 * jc * pp * kp
        n0_fs[idx, 1] = 0.5 + m0_12 * sigma
        n0_fs[idx, 2] = m0_12
        n0_fs[idx, 3] = m0_21 - sigma - m0_12 * sigma^2
        n0_fs[idx, 4] = -0.5 - m0_12 * sigma
    end

    @views n0_fs[end, :] .= n0_fs[1, :]
    n0_int = FastInterpolations.integrate(cubic_interp(theta_grid, Series(n0_fs); bc=PeriodicBC()))
    return _ballooning_det2x2(n0_int[1], n0_int[2], n0_int[3], n0_int[4])
end

function _prepare_ballooning_coefficients(
    base::BallooningSurfaceBase;
    corr_qprime::Float64=0.0,
    corr_pprime::Float64=0.0,
    compute_di::Bool=true,
    bf_fs_buf=nothing,
    n0_fs_buf=nothing,
    spline_ws::Union{Nothing,_BallooningSplineWorkspace}=nothing,
    count_hit::Bool=true
)
    theta_grid = base.theta_grid
    mtheta = length(theta_grid) - 1
    chi_prime = base.chi_prime0
    two_pi_f = base.two_pi_f0
    q_derivative = base.q0prime + corr_qprime
    pressure_gradient = base.p0prime + corr_pprime
    theta_k_reference = base.theta_k_reference
    theta_k_shift = base.i_per0_thetak_shift

    bsq = base.bsq
    jac_chiprime = base.jac_chiprime
    kappas = base.kappas
    i_per0_shifted = base.i_per0_shifted
    kappaw_base = base.kappaw_periodic_base
    i_per_P = base.i_per_P_shifted
    i_per_q = base.i_per_q_shifted

    # Fixed-shear Δp' scan fast path: precompute 10 linear/quadratic basis splines once per surface
    # and combine nodal values & spline moments linearly without re-running the tridiagonal solver.
    if spline_ws !== nothing && spline_ws.use_pprime_basis && corr_qprime == 0.0 && !isempty(i_per_P)
        pb = _ensure_ballooning_pprime_basis!(spline_ws, base)
        if pb isa _BallooningPPrimeBasis
            itp = _combine_ballooning_pprime_basis!(pb, corr_pprime; count_hit=count_hit)
            y_mat = itp.y
            theta_scale = _ballooning_theta_scale(
                @view(y_mat[:, 1]),
                @view(y_mat[:, 2]),
                @view(y_mat[:, 3])
            )
            theta_max = min(BALLOONING_THETA_MAX_CAP, BALLOONING_THETA_SCALE_MULTIPLIER * theta_scale)
            di = compute_di ?
                _compute_ballooning_di(y_mat, theta_grid, bsq, two_pi_f, pressure_gradient, q_derivative, chi_prime, n0_fs_buf) :
                NaN
            return (
                ode_coefficient_spline=(xs=theta_grid, itp=itp, theta_max=theta_max),
                di=di,
                theta_grid=theta_grid
            )
        end
    end

    use_perturb_basis = (!isempty(i_per_P) && corr_pprime != 0.0) || (!isempty(i_per_q) && corr_qprime != 0.0)
    pprime_chiprime = pressure_gradient / chi_prime

    bf_fs = bf_fs_buf === nothing ? Matrix{Float64}(undef, mtheta + 1, 7) : bf_fs_buf

    @inbounds for itheta in 0:mtheta
        idx = itheta + 1
        grad_psi_sq = base.gradpsi_sq0[idx]
        i_per_val = i_per0_shifted[idx]
        i_per_perturbed = if use_perturb_basis
            p_term = (corr_pprime != 0.0 && !isempty(i_per_P)) ? corr_pprime * i_per_P[idx] : 0.0
            q_term = (corr_qprime != 0.0 && !isempty(i_per_q)) ? corr_qprime * i_per_q[idx] : 0.0
            p_term + q_term
        else
            0.0
        end
        i_per_total = i_per_val + i_per_perturbed

        term1 = 1.0 / (chi_prime^2 * grad_psi_sq)
        term2_factor = grad_psi_sq / bsq[idx]

        bf_fs[idx, 1] = term1 + term2_factor * (i_per_total^2 - 2.0 * theta_k_reference * q_derivative * i_per_total + (theta_k_reference * q_derivative)^2)
        bf_fs[idx, 2] = term2_factor * (2.0 * q_derivative * i_per_total - 2.0 * theta_k_reference * q_derivative^2)
        bf_fs[idx, 3] = term2_factor * (q_derivative^2)
        bf_fs[idx, 4] = kappaw_base[idx] - kappas[idx] * i_per_perturbed + (theta_k_reference * q_derivative + theta_k_shift) * kappas[idx]
        bf_fs[idx, 5] = q_derivative * kappas[idx]
        bf_fs[idx, 6] = jac_chiprime[idx]
        bf_fs[idx, 7] = pprime_chiprime
    end

    theta_scale = _ballooning_theta_scale(
        @view(bf_fs[:, 1]),
        @view(bf_fs[:, 2]),
        @view(bf_fs[:, 3])
    )
    theta_max = min(BALLOONING_THETA_MAX_CAP, BALLOONING_THETA_SCALE_MULTIPLIER * theta_scale)

    di = compute_di ?
        _compute_ballooning_di(bf_fs, theta_grid, bsq, two_pi_f, pressure_gradient, q_derivative, chi_prime, n0_fs_buf) :
        NaN

    @views bf_fs[end, :] .= bf_fs[1, :]
    itp = spline_ws === nothing ?
        cubic_interp(theta_grid, Series(bf_fs); bc=PeriodicBC()) :
        _fit_or_refit_ballooning_spline!(spline_ws, theta_grid, bf_fs; count_hit=count_hit)
    ode_coefficient_spline = (
        xs=theta_grid,
        itp=itp,
        theta_max=theta_max
    )

    return (
        ode_coefficient_spline=ode_coefficient_spline,
        di=di,
        theta_grid=theta_grid
    )
end

# Typed barrier for fixed-shear Δp' trials: zero dynamic dispatch and zero per-trial allocations.
function _ballooning_delta_prime_from_basis(
    pb::_BallooningPPrimeBasis,
    corr_pprime::Float64;
    tol::Float64=1e-8,
    fast_eval::Bool=false
)::Float64
    theta_min = first(pb.theta_grid)
    theta_period = last(pb.theta_grid) - theta_min
    if fast_eval && pb.is_strictly_uniform
        itp = _combine_ballooning_pprime_basis_padded!(pb, corr_pprime; count_hit=true)
        y_mat = itp.y
        theta_scale = _ballooning_theta_scale(
            @view(y_mat[:, 1]),
            @view(y_mat[:, 2]),
            @view(y_mat[:, 3])
        )
        theta_max = max(min(BALLOONING_THETA_MAX_CAP, BALLOONING_THETA_SCALE_MULTIPLIER * theta_scale), 10.0 * MATCHING_POINT)
        n_cells = length(pb.theta_grid) - 1
        pprime_chiprime = (pb.base.p0prime + corr_pprime) / pb.base.chi_prime0
        Threads.atomic_add!(_BALLOONING_FAST_EVAL_HITS, 1)
        if theta_min == 0.0 && theta_period == 1.0
            fast_ctx = _FastBallooningCubic6Padded{true}(
                pb.y8, pb.z8_sc, 0.0, 1.0, Float64(n_cells), n_cells, pprime_chiprime
            )
            ok_left, y_left = _dp5_integrate_ballooning_core(
                fast_ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
            )
            ok_left || return NaN
            ok_right, y_right = _dp5_integrate_ballooning_core(
                fast_ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
            )
            ok_right || return NaN
            return (y_right[2] / y_right[1]) - (y_left[2] / y_left[1])
        else
            fast_ctx = _FastBallooningCubic6Padded{false}(
                pb.y8, pb.z8_sc, theta_min, inv(theta_period), Float64(n_cells), n_cells, pprime_chiprime
            )
            ok_left, y_left = _dp5_integrate_ballooning_core(
                fast_ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
            )
            ok_left || return NaN
            ok_right, y_right = _dp5_integrate_ballooning_core(
                fast_ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
            )
            ok_right || return NaN
            return (y_right[2] / y_right[1]) - (y_left[2] / y_left[1])
        end
    end

    itp = _combine_ballooning_pprime_basis!(pb, corr_pprime; count_hit=true)
    y_mat = itp.y
    theta_scale = _ballooning_theta_scale(
        @view(y_mat[:, 1]),
        @view(y_mat[:, 2]),
        @view(y_mat[:, 3])
    )
    theta_max = max(min(BALLOONING_THETA_MAX_CAP, BALLOONING_THETA_SCALE_MULTIPLIER * theta_scale), 10.0 * MATCHING_POINT)
    if pb.is_uniform
        cx = itp.cache.x
        if cx isa FastInterpolations._CachedVector{Float64,Float64}
            n_cells = length(cx.inner) - 1
            pprime_chiprime = (pb.base.p0prime + corr_pprime) / pb.base.chi_prime0
            fast_ctx = _FastBallooningCubic6Vec(
                pb.yp, pb.zp, cx.inner, cx.h, cx.inv_h,
                theta_min, theta_period, n_cells / theta_period, n_cells, pprime_chiprime
            )
            Threads.atomic_add!(_BALLOONING_DIRECT_CUBIC_HITS, 1)
            ok_left, y_left = _dp5_integrate_ballooning_core(
                fast_ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
            )
            ok_left || return NaN
            ok_right, y_right = _dp5_integrate_ballooning_core(
                fast_ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
            )
            ok_right || return NaN
            return (y_right[2] / y_right[1]) - (y_left[2] / y_left[1])
        end
    end

    coeffs = pb.coeffs
    hint = pb.hint
    hint[] = 1
    ctx = _GenericBallooningEval(itp, coeffs, theta_min, theta_period, hint)
    ok_left, y_left = _dp5_integrate_ballooning_core(
        ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
    )
    ok_left || return NaN
    ok_right, y_right = _dp5_integrate_ballooning_core(
        ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
    )
    ok_right || return NaN
    return (y_right[2] / y_right[1]) - (y_left[2] / y_left[1])
end

function _ballooning_delta_prime(
    base::BallooningSurfaceBase;
    corr_qprime::Float64=0.0,
    corr_pprime::Float64=0.0,
    theta_k::Float64=0.0,
    compute_di::Bool=true,
    bf_fs_buf=nothing,
    n0_fs_buf=nothing,
    spline_ws::Union{Nothing,_BallooningSplineWorkspace}=nothing,
    ode_tol::Float64=1e-8,
    fast_eval::Bool=false
)
    if !compute_di && spline_ws !== nothing && spline_ws.use_pprime_basis && corr_qprime == 0.0 && !isempty(base.i_per_P_shifted)
        pb = _ensure_ballooning_pprime_basis!(spline_ws, base)
        if pb isa _BallooningPPrimeBasis
            return (delta_prime=_ballooning_delta_prime_from_basis(pb, corr_pprime; tol=ode_tol, fast_eval=fast_eval), di=NaN)
        end
    end
    coeff_data = _prepare_ballooning_coefficients(
        base;
        corr_qprime=corr_qprime,
        corr_pprime=corr_pprime,
        compute_di=compute_di,
        bf_fs_buf=bf_fs_buf,
        n0_fs_buf=n0_fs_buf,
        spline_ws=spline_ws
    )
    delta_prime = integrate_ballooning_ode(
        coeff_data.ode_coefficient_spline;
        theta_k=theta_k,
        tol=ode_tol,
        fast_eval=fast_eval
    ).value

    return (delta_prime=delta_prime, di=coeff_data.di)
end

function prepare_ballooning_coefficients(
    flux_surface_index::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    corr_qprime::Float64=0.0,
    corr_pprime::Float64=0.0,
    theta_k::Float64=0.0
)
    base = _build_ballooning_surface_base(
        flux_surface_index,
        plasma_eq,
        theta_k;
        need_perturb_basis=(corr_pprime != 0.0 || corr_qprime != 0.0)
    )
    return _prepare_ballooning_coefficients(
        base;
        corr_qprime=corr_qprime,
        corr_pprime=corr_pprime,
        compute_di=true
    )
end


"""
    salpha_reference(psi_idx, plasma_eq)

Compute local s-alpha reference values and physical profile derivatives at one flux surface.
"""
function salpha_reference(
    psi_idx::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    _dVdpsi_int=nothing
)
    profiles = plasma_eq.profiles
    psio = plasma_eq.psio
    mu0 = Equilibrium.mu0

    npsi = length(profiles.xs)
    if psi_idx < 1 || psi_idx > npsi
        throw(ArgumentError("psi_idx=$psi_idx is out of bounds for npsi=$npsi"))
    end
    if abs(psio) <= Base.eps(Float64)
        throw(ArgumentError("plasma_eq.psio is too small to compute physical derivatives"))
    end

    dVdpsi_int = _dVdpsi_int === nothing ? FastInterpolations.cumulative_integrate(profiles.dVdpsi_spline) : _dVdpsi_int
    volume = max(Float64(dVdpsi_int[psi_idx]), 0.0)
    psi = profiles.xs[psi_idx]
    vprime_phys = profiles.dVdpsi_spline.y[psi_idx] / psio
    q_ref = profiles.q_spline.y[psi_idx]
    qprime_norm_ref = profiles.q_deriv(psi)
    pprime_norm_ref = profiles.P_deriv(psi)
    qprime_ref = qprime_norm_ref / psio
    pprime_ref = (pprime_norm_ref / mu0) / psio

    denom = q_ref * vprime_phys
    s_ref = abs(denom) > Base.eps(Float64) ? (2.0 * volume * qprime_ref / denom) : NaN

    major_radius = max(plasma_eq.ro, Base.eps(Float64))
    alpha_geom = max(volume / (2π * major_radius), 0.0)
    alpha_ref = -2.0 * mu0 * pprime_ref * vprime_phys * sqrt(alpha_geom)

    return (
        s_ref=s_ref,
        alpha_ref=alpha_ref,
        volume_ref=volume,
        vprime_ref=vprime_phys,
        q_ref=q_ref,
        qprime_ref=qprime_ref,
        pprime_ref=pprime_ref,
        qprime_norm_ref=qprime_norm_ref,
        pprime_norm_ref=pprime_norm_ref
    )
end

"""
    ballooning_delta_prime(psi_idx, plasma_eq; corr_qprime=0.0, corr_pprime=0.0, theta_k=0.0)

Ballooning Δ' and `di = det(d0bar)` at one flux surface with corrected profile gradients:
`corr_qprime` is added to `dq/dpsi_norm` and `corr_pprime` to `d(mu0*p)/dpsi_norm`.
Returns `(delta_prime, di)`.
"""
function ballooning_delta_prime(
    psi_idx::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    corr_qprime::Float64=0.0,
    corr_pprime::Float64=0.0,
    theta_k::Float64=0.0
)
    base = _build_ballooning_surface_base(
        psi_idx,
        plasma_eq,
        theta_k;
        need_perturb_basis=(corr_pprime != 0.0 || corr_qprime != 0.0)
    )
    return _ballooning_delta_prime(
        base;
        corr_qprime=corr_qprime,
        corr_pprime=corr_pprime,
        theta_k=theta_k,
        compute_di=true
    )
end

"""
    scan_delta_prime_map(psi_idx, plasma_eq; s_scales, alpha_scales, ...)

s-α scan at one flux surface: scales `dq/dpsi` by `s_scales` and `dp/dpsi` by `alpha_scales`
and returns the Δ' and `det(d0bar)` maps over the `[s, α]` grid, `NaN` where a point fails.
"""
function scan_delta_prime_map(
    psi_idx::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    s_scales::AbstractVector{<:Real},
    alpha_scales::AbstractVector{<:Real},
    verbose::Bool=false
)
    ref = salpha_reference(psi_idx, plasma_eq)

    s_scales_f = Float64.(s_scales)
    alpha_scales_f = Float64.(alpha_scales)
    isempty(s_scales_f) && throw(ArgumentError("s_scales must not be empty"))
    isempty(alpha_scales_f) && throw(ArgumentError("alpha_scales must not be empty"))

    delta_prime_map = fill(NaN, length(s_scales_f), length(alpha_scales_f))
    di_map = fill(NaN, length(s_scales_f), length(alpha_scales_f))

    base = try
        _build_ballooning_surface_base(psi_idx, plasma_eq, theta_k; need_perturb_basis=true)
    catch err
        verbose && @warn "s-alpha scan base failed" psi_idx exception=err
        nothing
    end
    bf_fs_buf = base === nothing ? nothing : Matrix{Float64}(undef, length(base.theta_grid), 7)
    n0_fs_buf = base === nothing ? nothing : Matrix{Float64}(undef, length(base.theta_grid), 4)
    spline_ws = base === nothing ? nothing : _BallooningSplineWorkspace(length(alpha_scales_f) > 1)

    for is in eachindex(s_scales_f), ia in eachindex(alpha_scales_f)
        corr_qprime = ref.qprime_norm_ref * (s_scales_f[is] - 1.0)
        corr_pprime = ref.pprime_norm_ref * (alpha_scales_f[ia] - 1.0)

        result = if base === nothing
            nothing
        else
            try
                _ballooning_delta_prime(
                    base;
                    corr_qprime=corr_qprime,
                    corr_pprime=corr_pprime,
                    theta_k=theta_k,
                    compute_di=true,
                    bf_fs_buf=bf_fs_buf,
                    n0_fs_buf=n0_fs_buf,
                    spline_ws=spline_ws
                )
            catch err
                if verbose
                    @warn "s-alpha scan point failed" psi_idx is ia err
                end
                nothing
            end
        end

        if result !== nothing
            delta_prime_map[is, ia] = result.delta_prime
            di_map[is, ia] = result.di
        end
    end

    s_values = ref.s_ref .* s_scales_f
    alpha_values = ref.alpha_ref .* alpha_scales_f

    return (
        values=delta_prime_map,
        delta_prime=delta_prime_map,
        di=di_map,
        di_values=di_map,
        s_values=s_values,
        alpha_values=alpha_values,
        s_scales=s_scales_f,
        alpha_scales=alpha_scales_f,
        dqdpsi_ref=ref.qprime_ref,
        pprime_ref=ref.pprime_ref,
        theta_k=theta_k,
        reference=ref
    )
end

# A caller-supplied surface base is reused only when it carries the Δp' basis and was built at the
# requested θ_k; otherwise the scan rebuilds its own.
_reusable_alpha_base(base, theta_k::Real) =
    (base !== nothing && !isempty(base.i_per_P_shifted) && base.theta_k_reference == Float64(theta_k)) ? base : nothing

"""
    ballooning_alpha_crossings(psi_idx, plasma_eq; theta_k=0.0, max_alpha_scale=8.0, n_scan=24, tol=1e-3, max_crossings=0)

Locate the marginal-stability crossings of the ballooning Δ' along the pressure-gradient
scaling `α/α_exp ∈ [0, max_alpha_scale]` at fixed magnetic shear. Marching up from the
ballooning-stable `α = 0` anchor, every sign change between scan samples is bisected to
`tol`; sign changes with endpoint `|Δ'|` far above the anchor magnitude are Δ' pole
crossings (not marginal points) and are skipped. The first crossing is the first
stability boundary, the second the second-stability boundary, and so on.

Returns `(scales, alphas, reference)` with `alphas = alpha_ref * scales`, ordered in
increasing α; empty vectors if Δ' never crosses. With `max_crossings > 0` the scan stops
after that many crossings.
"""
function ballooning_alpha_crossings(
    psi_idx::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    max_alpha_scale::Float64=8.0,
    n_scan::Int=24,
    tol::Float64=1e-3,
    max_crossings::Int=0,
    ode_tol::Float64=1e-8,
    fast_eval::Bool=false,
    fast_alpha_scan::Bool=false,
    _base::Union{Nothing,BallooningSurfaceBase}=nothing,
    _delta_prime_at_1::Union{Nothing,Float64}=nothing,
    _spline_ws::Union{Nothing,_BallooningSplineWorkspace}=nothing,
    _dVdpsi_int=nothing,
    _theta_grid::Union{Nothing,Vector{Float64}}=nothing
)
    ref = salpha_reference(psi_idx, plasma_eq; _dVdpsi_int=_dVdpsi_int)

    reusable = _reusable_alpha_base(_base, theta_k)
    base = if reusable !== nothing
        reusable
    else
        try
            if _theta_grid === nothing
                _build_ballooning_surface_base(psi_idx, plasma_eq, theta_k; need_perturb_basis=true, need_q_basis=false)
            else
                _build_ballooning_surface_base(psi_idx, plasma_eq, theta_k; need_perturb_basis=true, need_q_basis=false, theta_grid=_theta_grid)
            end
        catch
            nothing
        end
    end
    spline_ws = if base === nothing
        nothing
    elseif _spline_ws !== nothing
        _spline_ws
    else
        _BallooningSplineWorkspace(true)
    end
    # Pre-bind the 10-column Δp' basis once per surface so the hot closure dispatches concretely.
    pprime_basis = (base !== nothing && spline_ws !== nothing && spline_ws.use_pprime_basis && !isempty(base.i_per_P_shifted)) ?
        _ensure_ballooning_pprime_basis!(spline_ws, base) : nothing
    bf_fs_buf = (base === nothing || pprime_basis isa _BallooningPPrimeBasis) ? nothing : Matrix{Float64}(undef, length(base.theta_grid), 7)

    scan_tol = fast_alpha_scan ? max(ode_tol, 1e-6) : ode_tol
    refine_tol = fast_alpha_scan ? max(ode_tol, min(1e-6, 0.01 * tol)) : ode_tol

    # Δ' vs α scaling at fixed shear; a failed evaluation (extreme corrections) returns NaN and is not a crossing.
    eval_delta(scale, eval_tol) =
        if base === nothing
            NaN
        elseif _delta_prime_at_1 !== nothing && scale == 1.0 && isfinite(ref.pprime_norm_ref)
            _delta_prime_at_1
        elseif pprime_basis isa _BallooningPPrimeBasis
            try
                _ballooning_delta_prime_from_basis(pprime_basis, ref.pprime_norm_ref * (scale - 1.0);
                    tol=eval_tol, fast_eval=fast_eval)
            catch
                NaN
            end
        else
            try
                _ballooning_delta_prime(
                    base;
                    corr_qprime=0.0,
                    corr_pprime=ref.pprime_norm_ref * (scale - 1.0),
                    theta_k=theta_k,
                    compute_di=false,
                    bf_fs_buf=bf_fs_buf,
                    spline_ws=spline_ws,
                    ode_tol=eval_tol,
                    fast_eval=fast_eval
                ).delta_prime
            catch
                NaN
            end
        end

    delta_scan(scale) = eval_delta(scale, scan_tol)
    delta_refine(scale) = eval_delta(scale, refine_tol)

    samples = collect(range(0.0, max_alpha_scale; length=n_scan + 1))
    scales = _ballooning_marginal_crossings(delta_scan, samples, tol;
        max_crossings=max_crossings, fast_root=fast_alpha_scan,
        refine_delta_at=delta_refine, reeval_bracket=(fast_alpha_scan && refine_tol < scan_tol))

    return (scales=scales, alphas=ref.alpha_ref .* scales, reference=ref)
end

# Safeguarded bracketed Brent root refinement on `[lo, hi]` with `sign(f_lo) != sign(f_hi)`.
# Works for either bracket orientation (`lo < hi` or `lo > hi`), guarantees final bracket width `<= tol`,
# and falls back to bisection on any non-finite interior evaluation.
function _ballooning_brent_root(delta_at, lo::Float64, hi::Float64, f_lo::Float64, f_hi::Float64, tol::Float64)::Float64
    a = lo; fa = f_lo
    b = hi; fb = f_hi
    c = a; fc = fa
    d = b - a
    e = d
    for _ in 1:64
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)
            c = a; fc = fa
            d = b - a; e = d
        end
        if abs(fc) < abs(fb)
            a = b; b = c; c = a
            fa = fb; fb = fc; fc = fa
        end
        fb == 0.0 && return b
        tol1 = 0.5 * tol
        xm = 0.5 * (c - b)
        abs(xm) <= tol1 && return 0.5 * (b + c)
        if abs(e) >= tol1 && abs(fa) > abs(fb)
            s = fb / fa
            if a == c
                p = 2.0 * xm * s
                q = 1.0 - s
            else
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            end
            if p > 0.0
                q = -q
            else
                p = -p
            end
            s_old = e
            e = d
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(s_old * q))
                d = p / q
            else
                d = xm
                e = d
            end
        else
            d = xm
            e = d
        end
        a = b; fa = fb
        if abs(d) > tol1
            b += d
        else
            b += copysign(tol1, xm)
        end
        fb = delta_at(b)
        if !isfinite(fb)
            sign_orig = sign(f_lo)
            blo, bhi = (sign(fa) == sign_orig) ? (a, c) : (c, a)
            while abs(bhi - blo) > tol
                mid = 0.5 * (blo + bhi)
                dm = delta_at(mid)
                (isfinite(dm) && sign(dm) == sign_orig) ? (blo = mid) : (bhi = mid)
            end
            return 0.5 * (blo + bhi)
        end
    end
    return 0.5 * (b + c)
end

# Bisect (or, with `fast_root=true`, Brent-refine) every sign change of `delta_at` along monotone `samples`,
# marching from the first finite nonzero (stable anchor) sample; changes with endpoint |Δ'| above
# `pole_cap*|Δ'_anchor|` are poles and skipped. Samples are evaluated lazily, so `max_crossings > 0` stops early.
function _ballooning_marginal_crossings(delta_at, samples, tol;
    pole_cap=3.0, max_crossings=0, fast_root::Bool=false,
    refine_delta_at=delta_at, reeval_bracket::Bool=false)
    n = length(samples)
    k0 = 0
    d_prev = NaN
    for k in 1:n
        d = delta_at(samples[k])
        if isfinite(d) && d != 0.0
            k0 = k
            d_prev = d
            break
        end
    end
    k0 == 0 && return Float64[]
    d_anchor = abs(d_prev)
    locs = Float64[]
    for k in k0+1:n
        d = delta_at(samples[k])
        if isfinite(d_prev) && isfinite(d) && sign(d) != sign(d_prev) && max(abs(d_prev), abs(d)) <= pole_cap * d_anchor
            lo, hi = samples[k-1], samples[k]
            if fast_root
                f_lo, f_hi = d_prev, d
                if reeval_bracket
                    r_lo = refine_delta_at(lo)
                    r_hi = refine_delta_at(hi)
                    if !(isfinite(r_lo) && isfinite(r_hi) && sign(r_lo) != sign(r_hi) &&
                         max(abs(r_lo), abs(r_hi)) <= pole_cap * d_anchor)
                        d_prev = d
                        continue
                    end
                    f_lo, f_hi = r_lo, r_hi
                end
                push!(locs, _ballooning_brent_root(refine_delta_at, lo, hi, f_lo, f_hi, tol))
            else
                sign_lo = sign(d_prev)
                while abs(hi - lo) > tol
                    mid = 0.5 * (lo + hi)
                    dm = delta_at(mid)
                    (isfinite(dm) && sign(dm) == sign_lo) ? (lo = mid) : (hi = mid)
                end
                push!(locs, 0.5 * (lo + hi))
            end
            (max_crossings > 0 && length(locs) >= max_crossings) && break
        end
        d_prev = d
    end
    return locs
end

"""
    critical_ballooning_alpha(psi_idx, plasma_eq; theta_k=0.0, max_alpha_scale=8.0, n_scan=24, tol=1e-3)

First infinite-n ballooning stability boundary at one flux surface: the lowest Δ' zero
from [`ballooning_alpha_crossings`](@ref). `α` is linear in `dp/dψ`, so the boundary
maps directly to `α_crit = α_ref * scale_crit`.

Returns `(alpha_crit, alpha_scale_crit, found)`. When no crossing exists within
`max_alpha_scale` (always stable, or second-stability access) `alpha_crit = NaN` and
`found = false`.
"""
function critical_ballooning_alpha(
    psi_idx::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    max_alpha_scale::Float64=8.0,
    n_scan::Int=24,
    tol::Float64=1e-3
)
    cr = ballooning_alpha_crossings(psi_idx, plasma_eq; theta_k=theta_k, max_alpha_scale=max_alpha_scale, n_scan=n_scan, tol=tol, max_crossings=1)
    isempty(cr.scales) && return (alpha_crit=NaN, alpha_scale_crit=NaN, found=false)
    return (alpha_crit=cr.alphas[1], alpha_scale_crit=cr.scales[1], found=true)
end

"""
    ballooning_alpha_boundary(plasma_eq; theta_k=0.0, n_scan=24, max_alpha_scale=8.0, tol=1e-3,
                              psi_window=BALLOONING_SCAN_PSI_WINDOW, verbose=false)

Profile driver for the BALOO-style ballooning stability diagram: the experimental pressure
gradient `alpha` (from [`salpha_reference`](@ref)) and the first stability boundary
`alpha_critical` (from [`critical_ballooning_alpha`](@ref)) versus normalized flux `psi`.
Surfaces with `alpha > alpha_critical` are ballooning-unstable.

Faster than [`ballooning_alpha_boundaries`](@ref) when only the first boundary is needed, since
each surface stops at its first crossing. Raise `n_scan` (e.g. 64) on edge surfaces where Δ'
poles can shift a coarse first crossing. Only surfaces inside `psi_window` are scanned;
skipped surfaces, failures, and surfaces with no boundary in range are `NaN`.
"""
function ballooning_alpha_boundary(
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    n_scan::Int=24,
    max_alpha_scale::Float64=8.0,
    tol::Float64=1e-3,
    psi_window::Tuple{Float64,Float64}=BALLOONING_SCAN_PSI_WINDOW,
    verbose::Bool=false,
    ode_tol::Float64=1e-8,
    fast_eval::Bool=false,
    fast_alpha_scan::Bool=false,
    _surface_bases::Union{Nothing,Vector{Union{Nothing,BallooningSurfaceBase}}}=nothing,
    _delta_prime_at_1::Union{Nothing,Vector{Union{Nothing,Float64}}}=nothing
)
    xs = plasma_eq.profiles.xs
    npsi = length(xs)
    psi = Vector{Float64}(xs)
    alpha = fill(NaN, npsi)
    alpha_critical = fill(NaN, npsi)

    # Compute cumulative volume once and pool one 10-basis Δp' workspace per worker task
    # (safe under `:greedy` task migration) so surfaces sharing `theta_grid` reuse their
    # 10-column and 7-column periodic cubic spline buffers with zero per-surface rebuilds.
    dVdpsi_int = FastInterpolations.cumulative_integrate(plasma_eq.profiles.dVdpsi_spline)
    shared_theta_grid = Vector{Float64}(plasma_eq.rzphi_ys)
    function _eval_alpha_boundary_surface!(i::Int, spline_ws::_BallooningSplineWorkspace)
        _in_ballooning_scan_window(xs[i], xs[end], psi_window) || return nothing
        try
            cached_base = _surface_bases === nothing ? nothing : _surface_bases[i]
            cached_dp1 = _delta_prime_at_1 === nothing ? nothing : _delta_prime_at_1[i]
            cr = ballooning_alpha_crossings(i, plasma_eq;
                theta_k=theta_k, n_scan=n_scan, max_alpha_scale=max_alpha_scale, tol=tol,
                max_crossings=1, ode_tol=ode_tol, fast_eval=fast_eval, fast_alpha_scan=fast_alpha_scan,
                _base=cached_base, _delta_prime_at_1=cached_dp1,
                _spline_ws=spline_ws, _dVdpsi_int=dVdpsi_int, _theta_grid=shared_theta_grid)
            alpha[i] = cr.reference.alpha_ref
            isempty(cr.alphas) || (alpha_critical[i] = cr.alphas[1])
        catch err
            if verbose
                @warn "ballooning alpha boundary failed" psi_idx = i exception = err
            end
        end
        return nothing
    end

    if Utilities._use_threads() && npsi >= 2
        n_slots = max(1, min(npsi, Threads.nthreads()))
        ws_pool = Channel{_BallooningSplineWorkspace}(n_slots)
        for _ in 1:n_slots
            put!(ws_pool, _BallooningSplineWorkspace(true))
        end
        Threads.@threads :greedy for i in 1:npsi
            _in_ballooning_scan_window(xs[i], xs[end], psi_window) || continue
            local spline_ws = take!(ws_pool)
            try
                _eval_alpha_boundary_surface!(i, spline_ws)
            finally
                put!(ws_pool, spline_ws)
            end
        end
    else
        let spline_ws = _BallooningSplineWorkspace(true)
            for i in 1:npsi
                _eval_alpha_boundary_surface!(i, spline_ws)
            end
        end
    end

    return (psi=psi, alpha=alpha, alpha_critical=alpha_critical)
end

"""
    second_critical_ballooning_alpha(psi_idx, plasma_eq, alpha_scale_crit1; max_alpha_scale=8.0, n_scan=24, tol=1e-3)

Second (upper) ballooning stability boundary at one flux surface: the first Δ' zero
above `alpha_scale_crit1` (as returned by [`critical_ballooning_alpha`](@ref)), from
[`ballooning_alpha_crossings`](@ref). Returns the physical critical α, or `NaN` if no
such crossing exists within `max_alpha_scale`.
"""
function second_critical_ballooning_alpha(
    psi_idx::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium,
    alpha_scale_crit1::Float64;
    max_alpha_scale::Float64=8.0,
    n_scan::Int=24,
    tol::Float64=1e-3
)
    alpha_scale_crit1 >= max_alpha_scale && return NaN
    cr = ballooning_alpha_crossings(psi_idx, plasma_eq; max_alpha_scale=max_alpha_scale, n_scan=n_scan, tol=tol)
    k2 = findfirst(>(alpha_scale_crit1), cr.scales)
    return isnothing(k2) ? NaN : cr.alphas[k2]
end

"""
    ballooning_alpha_boundaries(plasma_eq; theta_k=0.0, max_alpha_scale=8.0, n_scan=24, verbose=false)

Profile driver returning the experimental pressure gradient `alpha`, the first stability
boundary `alpha_critical1` (lowest Δ' zero), and the second stability boundary
`alpha_critical2` (next zero above it) versus normalized flux `psi`, from
[`ballooning_alpha_crossings`](@ref) at each surface. Arrays contain `NaN` where no
boundary exists.

Crossings closer together than the `n_scan` step can be missed, showing up as isolated
outliers on the boundary curves. Surfaces outside `BALLOONING_SCAN_PSI_WINDOW` and failed
surfaces are `NaN`.
"""
function ballooning_alpha_boundaries(
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    max_alpha_scale::Float64=8.0,
    n_scan::Int=24,
    verbose::Bool=false
)
    xs = plasma_eq.profiles.xs
    npsi = length(xs)
    psi = Vector{Float64}(xs)
    alpha = fill(NaN, npsi)
    alpha_critical1 = fill(NaN, npsi)
    alpha_critical2 = fill(NaN, npsi)

    function _eval_alpha_boundaries_surface!(i::Int)
        _in_ballooning_scan_window(xs[i], xs[end]) || return nothing
        try
            cr = ballooning_alpha_crossings(i, plasma_eq; theta_k=theta_k, max_alpha_scale=max_alpha_scale, n_scan=n_scan)
            alpha[i] = cr.reference.alpha_ref
            isempty(cr.alphas) && return nothing
            alpha_critical1[i] = cr.alphas[1]
            length(cr.alphas) >= 2 && (alpha_critical2[i] = cr.alphas[2])
        catch err
            if verbose
                @warn "ballooning alpha boundaries failed" psi_idx = i exception = err
            end
        end
        return nothing
    end

    if Utilities._use_threads() && npsi >= 2
        Threads.@threads :greedy for i in 1:npsi
            _eval_alpha_boundaries_surface!(i)
        end
    else
        for i in 1:npsi
            _eval_alpha_boundaries_surface!(i)
        end
    end

    return (psi=psi, alpha=alpha, alpha_critical1=alpha_critical1, alpha_critical2=alpha_critical2)
end

"""
    ballooning_qprime_crossings(psi_idx, plasma_eq; theta_k=0.0, min_qprime_scale=-2.0, max_qprime_scale=4.0, n_scan=24, tol=1e-3)

Locate the marginal-stability crossings of the ballooning Δ' along the magnetic shear
scaling `q'/q'_exp ∈ [min_qprime_scale, max_qprime_scale]` at the fixed experimental
pressure gradient — the q'-channel counterpart of [`ballooning_alpha_crossings`](@ref).
The march starts from the first-regime-stable high shear end (`max_qprime_scale`) and
proceeds downward; sign changes are bisected and Δ' pole crossings skipped exactly as
in the α scan, so the first crossing is the critical q' and the second the re-entry to
stability at lower (or reversed) shear.

Returns `(scales, qprimes, reference)` where `qprimes = qprime_norm_ref * scales` is in
`dq/dpsi_norm` units, ordered in decreasing q'.
"""
function ballooning_qprime_crossings(
    psi_idx::Int,
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    min_qprime_scale::Float64=-2.0,
    max_qprime_scale::Float64=4.0,
    n_scan::Int=24,
    tol::Float64=1e-3
)
    ref = salpha_reference(psi_idx, plasma_eq)

    base = try
        _build_ballooning_surface_base(psi_idx, plasma_eq, theta_k; need_perturb_basis=true)
    catch
        nothing
    end
    bf_fs_buf = base === nothing ? nothing : Matrix{Float64}(undef, length(base.theta_grid), 7)
    spline_ws = base === nothing ? nothing : _BallooningSplineWorkspace()

    # Δ' vs q' scaling at the experimental pressure gradient; a failed evaluation returns NaN and is not a crossing.
    delta_at(scale) =
        if base === nothing
            NaN
        else
            try
                _ballooning_delta_prime(
                    base;
                    corr_qprime=ref.qprime_norm_ref * (scale - 1.0),
                    corr_pprime=0.0,
                    theta_k=theta_k,
                    compute_di=false,
                    bf_fs_buf=bf_fs_buf,
                    spline_ws=spline_ws
                ).delta_prime
            catch
                NaN
            end
        end

    samples = collect(range(max_qprime_scale, min_qprime_scale; length=n_scan + 1))
    scales = _ballooning_marginal_crossings(delta_at, samples, tol)

    return (scales=scales, qprimes=ref.qprime_norm_ref .* scales, reference=ref)
end

"""
    ballooning_qprime_boundaries(plasma_eq; theta_k=0.0, min_qprime_scale=-2.0, max_qprime_scale=4.0, n_scan=24, verbose=false)

Profile driver returning the experimental shear profile `qprime` (`dq/dpsi_norm`), the
critical shear `qprime_critical1` below which the surface is ballooning unstable at the
experimental pressure gradient (first crossing marching down from `max_qprime_scale`),
and `qprime_critical2`, the next crossing at lower (or reversed) shear, versus
normalized flux `psi`, from [`ballooning_qprime_crossings`](@ref) at each surface.
Arrays contain `NaN` where no boundary exists.
"""
function ballooning_qprime_boundaries(
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    min_qprime_scale::Float64=-2.0,
    max_qprime_scale::Float64=4.0,
    n_scan::Int=24,
    verbose::Bool=false
)
    xs = plasma_eq.profiles.xs
    npsi = length(xs)
    psi = Vector{Float64}(xs)
    qprime = fill(NaN, npsi)
    qprime_critical1 = fill(NaN, npsi)
    qprime_critical2 = fill(NaN, npsi)

    function _eval_qprime_boundaries_surface!(i::Int)
        xs[i] > 1.0 && return nothing
        try
            cr = ballooning_qprime_crossings(
                i, plasma_eq; theta_k=theta_k, min_qprime_scale=min_qprime_scale, max_qprime_scale=max_qprime_scale, n_scan=n_scan
            )
            qprime[i] = cr.reference.qprime_norm_ref
            isempty(cr.qprimes) && return nothing
            qprime_critical1[i] = cr.qprimes[1]
            length(cr.qprimes) >= 2 && (qprime_critical2[i] = cr.qprimes[2])
        catch err
            if verbose
                @warn "ballooning qprime boundaries failed" psi_idx = i exception = err
            end
        end
        return nothing
    end

    if Utilities._use_threads() && npsi >= 2
        Threads.@threads :greedy for i in 1:npsi
            _eval_qprime_boundaries_surface!(i)
        end
    else
        for i in 1:npsi
            _eval_qprime_boundaries_surface!(i)
        end
    end

    return (psi=psi, qprime=qprime, qprime_critical1=qprime_critical1, qprime_critical2=qprime_critical2)
end

"""
    ballooning_delta_prime_map(plasma_eq; theta_k=0.0, max_alpha_scale=8.0, n_alpha=61, max_surfaces=40, verbose=false)

Map the ballooning Δ' over the (ψ_N, α) plane at fixed magnetic shear: at each flux
surface, scan the pressure-gradient scaling from 0 to `max_alpha_scale` times the
experimental α. The flux grid is thinned to at most `max_surfaces` surfaces to bound
the cost (each point is one ballooning ODE solve).

Returns a NamedTuple `(psi, alpha_scales, alpha_ref, delta_prime)` where `delta_prime`
is `[n_surf × n_alpha]` with `NaN` on failed surfaces; physical `α = alpha_ref * scale`.
"""
function ballooning_delta_prime_map(
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    max_alpha_scale::Float64=8.0,
    n_alpha::Int=61,
    max_surfaces::Int=40,
    verbose::Bool=false
)
    xs = plasma_eq.profiles.xs
    idx_all = [i for i in eachindex(xs) if xs[i] <= 1.0]
    stride = max(1, length(idx_all) ÷ max_surfaces)
    idx = idx_all[1:stride:end]

    alpha_scales = collect(range(0.0, max_alpha_scale; length=n_alpha))
    psi = Float64[xs[i] for i in idx]
    alpha_ref = fill(NaN, length(idx))
    delta_prime = fill(NaN, length(idx), n_alpha)

    for (k, i) in enumerate(idx)
        try
            res = scan_delta_prime_map(i, plasma_eq; theta_k=theta_k, s_scales=[1.0], alpha_scales=alpha_scales, verbose=verbose)
            alpha_ref[k] = res.reference.alpha_ref
            delta_prime[k, :] .= vec(res.delta_prime)
        catch err
            if verbose
                @warn "ballooning delta-prime map failed" psi_idx = i exception = err
            end
        end
    end

    return (psi=psi, alpha_scales=alpha_scales, alpha_ref=alpha_ref, delta_prime=delta_prime)
end

"""
    ballooning_qprime_delta_prime_map(plasma_eq; theta_k=0.0, min_qprime_scale=-2.0, max_qprime_scale=4.0, n_qprime=61, max_surfaces=40, verbose=false)

Map the ballooning Δ' over the (ψ_N, q') plane at the fixed experimental pressure
gradient: at each flux surface, scan the magnetic shear scaling from `min_qprime_scale`
to `max_qprime_scale` times the experimental q' — the q'-channel counterpart of
[`ballooning_delta_prime_map`](@ref). The flux grid is thinned to at most
`max_surfaces` surfaces to bound the cost.

Returns a NamedTuple `(psi, qprime_scales, qprime_ref, delta_prime)` where
`delta_prime` is `[n_surf × n_qprime]` with `NaN` on failed surfaces; physical
`q' = qprime_ref * scale` in `dq/dpsi_norm` units.
"""
function ballooning_qprime_delta_prime_map(
    plasma_eq::Equilibrium.PlasmaEquilibrium;
    theta_k::Float64=0.0,
    min_qprime_scale::Float64=-2.0,
    max_qprime_scale::Float64=4.0,
    n_qprime::Int=61,
    max_surfaces::Int=40,
    verbose::Bool=false
)
    xs = plasma_eq.profiles.xs
    idx_all = [i for i in eachindex(xs) if xs[i] <= 1.0]
    stride = max(1, length(idx_all) ÷ max_surfaces)
    idx = idx_all[1:stride:end]

    qprime_scales = collect(range(min_qprime_scale, max_qprime_scale; length=n_qprime))
    psi = Float64[xs[i] for i in idx]
    qprime_ref = fill(NaN, length(idx))
    delta_prime = fill(NaN, length(idx), n_qprime)

    for (k, i) in enumerate(idx)
        try
            res = scan_delta_prime_map(i, plasma_eq; theta_k=theta_k, s_scales=qprime_scales, alpha_scales=[1.0], verbose=verbose)
            qprime_ref[k] = res.reference.qprime_norm_ref
            delta_prime[k, :] .= vec(res.delta_prime)
        catch err
            if verbose
                @warn "ballooning qprime delta-prime map failed" psi_idx = i exception = err
            end
        end
    end

    return (psi=psi, qprime_scales=qprime_scales, qprime_ref=qprime_ref, delta_prime=delta_prime)
end

# Ideal marginal ballooning ODE
"""
    integrate_ballooning_ode(ode_coefficient_spline; theta_k=0.0, tol=1e-8)

Integrates the ballooning ODE inward from `∓theta_max` to `∓MATCHING_POINT` and returns
`(value=Δ',)` with `Δ' = (y'/y)_right - (y'/y)_left`, or `(value=NaN,)` if either solve fails.
`tol` is the relative and absolute ODE tolerance.
"""
function integrate_ballooning_ode(ode_coefficient_spline; theta_k::Float64=0.0, tol::Float64=1e-8,
    fast_eval::Bool=false,
    _y8_buf::Union{Nothing,Vector{SVector{8,Float64}}}=nothing,
    _z8_buf::Union{Nothing,Vector{SVector{8,Float64}}}=nothing)
    theta_max = max(ode_coefficient_spline.theta_max, 10.0 * MATCHING_POINT)

    # Periodic-wrap constants; dispatch to the direct 6-channel periodic cubic evaluator when
    # `itp` is a qualifying uniform `CubicSeriesInterpolant`, avoiding per-call scratch allocations.
    itp = ode_coefficient_spline.itp
    theta_min = Float64(first(ode_coefficient_spline.xs))
    theta_period = Float64(last(ode_coefficient_spline.xs)) - theta_min

    if fast_eval
        pad_ctx = _try_fast_ballooning_cubic6_padded(itp, theta_min, theta_period;
            y8_buf=_y8_buf, z8_buf=_z8_buf)
        if pad_ctx isa _FastBallooningCubic6Padded{true}
            Threads.atomic_add!(_BALLOONING_FAST_EVAL_HITS, 1)
            ok_left, y_left = _dp5_integrate_ballooning_core(
                pad_ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
            )
            ok_left || return (value=NaN,)
            ok_right, y_right = _dp5_integrate_ballooning_core(
                pad_ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
            )
            ok_right || return (value=NaN,)
            return (value=(y_right[2] / y_right[1]) - (y_left[2] / y_left[1]),)
        elseif pad_ctx isa _FastBallooningCubic6Padded{false}
            Threads.atomic_add!(_BALLOONING_FAST_EVAL_HITS, 1)
            ok_left, y_left = _dp5_integrate_ballooning_core(
                pad_ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
            )
            ok_left || return (value=NaN,)
            ok_right, y_right = _dp5_integrate_ballooning_core(
                pad_ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
            )
            ok_right || return (value=NaN,)
            return (value=(y_right[2] / y_right[1]) - (y_left[2] / y_left[1]),)
        end
    end

    fast_ctx = _try_fast_ballooning_cubic6(itp, theta_min, theta_period)

    # Only the endpoint log-derivative is used, so the trajectory is never stored.
    if fast_ctx isa _FastBallooningCubic6Vec
        Threads.atomic_add!(_BALLOONING_DIRECT_CUBIC_HITS, 1)
        ok_left, y_left = _dp5_integrate_ballooning_core(
            fast_ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
        )
        ok_left || return (value=NaN,)
        ok_right, y_right = _dp5_integrate_ballooning_core(
            fast_ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
        )
        ok_right || return (value=NaN,)
    elseif fast_ctx isa _FastBallooningCubic6Range
        Threads.atomic_add!(_BALLOONING_DIRECT_CUBIC_HITS, 1)
        ok_left, y_left = _dp5_integrate_ballooning_core(
            fast_ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
        )
        ok_left || return (value=NaN,)
        ok_right, y_right = _dp5_integrate_ballooning_core(
            fast_ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
        )
        ok_right || return (value=NaN,)
    else
        coeffs = Vector{Float64}(undef, 7)
        hint = Ref(1)
        ctx = _GenericBallooningEval(itp, coeffs, theta_min, theta_period, hint)
        ok_left, y_left = _dp5_integrate_ballooning_core(
            ctx, SVector(0.0, 1.0), -theta_max, -MATCHING_POINT, tol
        )
        ok_left || return (value=NaN,)
        ok_right, y_right = _dp5_integrate_ballooning_core(
            ctx, SVector(0.0, -1.0), theta_max, MATCHING_POINT, tol
        )
        ok_right || return (value=NaN,)
    end

    log_deriv_left = y_left[2] / y_left[1]
    log_deriv_right = y_right[2] / y_right[1]

    return (value=log_deriv_right - log_deriv_left,)
end

# ---- Direct 6-channel uniform periodic cubic evaluator for Ballooning ODE --------
# Evaluates channels 1:6 of a 7-channel periodic `FastInterpolations.CubicSeriesInterpolant`
# (constant channel 7 hoisted as `pprime_chiprime`) directly from the point-contiguous `(yp, zp)`
# arrays and `itp.cache.x.{h, inv_h}`, reproducing `FastInterpolations._compute_anchor_weights`
# and `_cubic_payload_kernel!` without per-stage atomic checks, interval search, or scratch writes.

struct _FastBallooningCubic6Vec
    yp::Matrix{Float64}
    zp::Matrix{Float64}
    x::Vector{Float64}
    h::Vector{Float64}
    inv_h::Vector{Float64}
    theta_min::Float64
    theta_period::Float64
    inv_h_nom::Float64
    n_cells::Int
    pprime_chiprime::Float64
end

struct _FastBallooningCubic6Range
    yp::Matrix{Float64}
    zp::Matrix{Float64}
    theta_min::Float64
    theta_period::Float64
    h::Float64
    inv_h::Float64
    n_cells::Int
    pprime_chiprime::Float64
end

# Opt-in L2b branchless periodic cubic evaluator with pre-scaled `(h²/6)z` padded 8-lane tables.
# `UNIT == true` specializes unit-period `[0, 1]` grids directly to `θ - floor(θ)`.
struct _FastBallooningCubic6Padded{UNIT}
    y8::Vector{SVector{8,Float64}}
    z8_sc::Vector{SVector{8,Float64}}
    theta_min::Float64
    inv_period::Float64
    n_cells_f::Float64
    n_cells::Int
    pprime_chiprime::Float64
end

struct _GenericBallooningEval{F,C}
    itp::F
    coeffs::C
    theta_min::Float64
    theta_period::Float64
    hint::Base.RefValue{Int}
end

# Generic fallback returns `nothing` for duck-typed callables / test mocks.
@inline _try_fast_ballooning_cubic6(itp, theta_min::Float64, theta_period::Float64) = nothing

@inline _check_uniform_ballooning_vec(cx, theta_min::Float64, theta_period::Float64, n_pts::Int) = false
@inline _check_strictly_uniform_ballooning_vec(cx, theta_min::Float64, theta_period::Float64, n_pts::Int) = false

function _check_strictly_uniform_ballooning_vec(
    cx::FastInterpolations._CachedVector{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64,
    n_pts::Int
)::Bool
    (isfinite(theta_min) && isfinite(theta_period) && theta_period > 0.0 && n_pts >= 2) || return false
    n_cells = n_pts - 1
    x = cx.inner
    length(x) == n_pts || return false
    (@inbounds(x[1]) == theta_min && (@inbounds(x[n_pts]) - @inbounds(x[1])) == theta_period) || return false
    h_nom = theta_period / n_cells
    (isfinite(h_nom) && h_nom > 0.0) || return false
    tol_u = 32.0 * eps(max(1.0, abs(theta_min) + theta_period))
    @inbounds for k in 1:n_pts
        abs(x[k] - (theta_min + (k - 1) * h_nom)) <= tol_u || return false
    end
    return true
end

function _fill_padded_cubic6!(
    y8::Vector{SVector{8,Float64}},
    z8_sc::Vector{SVector{8,Float64}},
    yp::Matrix{Float64},
    zp::Matrix{Float64},
    h2_over_6::Float64
)
    n_pts = size(yp, 2)
    @inbounds for j in 1:n_pts
        y8[j] = SVector{8,Float64}(yp[1, j], yp[2, j], yp[3, j], yp[4, j], yp[5, j], yp[6, j], 0.0, 0.0)
        z8_sc[j] = SVector{8,Float64}(
            h2_over_6 * zp[1, j], h2_over_6 * zp[2, j], h2_over_6 * zp[3, j],
            h2_over_6 * zp[4, j], h2_over_6 * zp[5, j], h2_over_6 * zp[6, j], 0.0, 0.0
        )
    end
    return nothing
end

@inline _try_fast_ballooning_cubic6_padded(itp, theta_min::Float64, theta_period::Float64;
    y8_buf=nothing, z8_buf=nothing) = nothing

function _try_fast_ballooning_cubic6_padded(
    itp::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64;
    y8_buf::Union{Nothing,Vector{SVector{8,Float64}}}=nothing,
    z8_buf::Union{Nothing,Vector{SVector{8,Float64}}}=nothing
)
    cx = itp.cache.x
    ok = if cx isa FastInterpolations._CachedVector{Float64,Float64}
        _can_fast_ballooning_cubic6_vec(itp, cx, theta_min, theta_period) &&
            _check_strictly_uniform_ballooning_vec(cx, theta_min, theta_period, size(itp.y, 1))
    elseif cx isa FastInterpolations._CachedRange{Float64,Float64}
        _can_fast_ballooning_cubic6_range(itp, cx, theta_min, theta_period)
    else
        false
    end
    ok || return nothing
    n_pts = size(itp.y, 1)
    p7 = @inbounds itp.y[1, 7]
    yp, zp = FastInterpolations._ensure_point_layout!(itp)
    (size(yp) == (7, n_pts) && size(zp) == (7, n_pts)) || return nothing
    n_cells = n_pts - 1
    h = theta_period / n_cells
    h2_over_6 = (h * h) * (1.0 / 6.0)
    y8 = y8_buf === nothing ? Vector{SVector{8,Float64}}(undef, n_pts) : (length(y8_buf) == n_pts ? y8_buf : resize!(y8_buf, n_pts))
    z8_sc = z8_buf === nothing ? Vector{SVector{8,Float64}}(undef, n_pts) : (length(z8_buf) == n_pts ? z8_buf : resize!(z8_buf, n_pts))
    _fill_padded_cubic6!(y8, z8_sc, yp, zp, h2_over_6)
    if theta_min == 0.0 && theta_period == 1.0
        return _FastBallooningCubic6Padded{true}(y8, z8_sc, 0.0, 1.0, Float64(n_cells), n_cells, p7)
    end
    return _FastBallooningCubic6Padded{false}(y8, z8_sc, theta_min, inv(theta_period), Float64(n_cells), n_cells, p7)
end

function _check_uniform_ballooning_vec(
    cx::FastInterpolations._CachedVector{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64,
    n_pts::Int
)::Bool
    (isfinite(theta_min) && isfinite(theta_period) && theta_period > 0.0 && n_pts >= 2) || return false
    n_cells = n_pts - 1
    x = cx.inner
    h = cx.h
    inv_h = cx.inv_h
    (length(x) == n_pts && length(h) == n_cells && length(inv_h) == n_cells) || return false
    (@inbounds(x[1]) == theta_min && (@inbounds(x[n_pts]) - @inbounds(x[1])) == theta_period) || return false
    h_nom = theta_period / n_cells
    (isfinite(h_nom) && h_nom > 0.0) || return false
    tol_u = 0.25 * h_nom
    # Uniformity within 0.25*h_nom guarantees O(1) index prediction lands within ±1 cell.
    @inbounds for k in 1:n_pts
        abs(x[k] - (theta_min + (k - 1) * h_nom)) <= tol_u || return false
    end
    @inbounds for k in 1:n_cells
        (h[k] > 0.0 && isfinite(inv_h[k])) || return false
    end
    return true
end

# Dispatch on `itp.cache.x` so each method returns `Union{Nothing, ConcreteType}` (never a 3-way Union).
@inline function _try_fast_ballooning_cubic6(
    itp::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64
)
    return _try_fast_ballooning_cubic6_axis(itp, itp.cache.x, theta_min, theta_period)
end

@inline _try_fast_ballooning_cubic6_axis(itp, cx, theta_min::Float64, theta_period::Float64) = nothing

@noinline function _can_fast_ballooning_cubic6_vec(
    itp::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    cx::FastInterpolations._CachedVector{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64
)::Bool
    itp.bc_for_solve isa FastInterpolations.PeriodicBC || return false
    n_pts = size(itp.y, 1)
    (n_pts >= 2 && size(itp.y, 2) == 7 && size(itp.z) == (n_pts, 7)) || return false
    _check_uniform_ballooning_vec(cx, theta_min, theta_period, n_pts) || return false
    # Channel 7 must be constant with zero second-derivative moments so hoisting it is exact.
    p7 = @inbounds itp.y[1, 7]
    @inbounds for j in 1:n_pts
        (itp.y[j, 7] == p7 && itp.z[j, 7] == 0.0) || return false
    end
    return true
end

@inline function _try_fast_ballooning_cubic6_axis(
    itp::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    cx::FastInterpolations._CachedVector{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64
)::Union{Nothing,_FastBallooningCubic6Vec}
    _can_fast_ballooning_cubic6_vec(itp, cx, theta_min, theta_period) || return nothing
    n_pts = size(itp.y, 1)
    p7 = @inbounds itp.y[1, 7]
    yp, zp = FastInterpolations._ensure_point_layout!(itp)
    (size(yp) == (7, n_pts) && size(zp) == (7, n_pts)) || return nothing
    n_cells = n_pts - 1
    return _FastBallooningCubic6Vec(
        yp, zp, cx.inner, cx.h, cx.inv_h, theta_min, theta_period, n_cells / theta_period, n_cells, p7
    )
end

@noinline function _can_fast_ballooning_cubic6_range(
    itp::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    cx::FastInterpolations._CachedRange{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64
)::Bool
    (isfinite(theta_min) && isfinite(theta_period) && theta_period > 0.0) || return false
    itp.bc_for_solve isa FastInterpolations.PeriodicBC || return false
    n_pts = size(itp.y, 1)
    (n_pts >= 2 && size(itp.y, 2) == 7 && size(itp.z) == (n_pts, 7)) || return false
    (cx.len == n_pts && cx.lo == theta_min && (cx.hi - cx.lo) == theta_period && cx.h > 0.0 && isfinite(cx.inv_h)) ||
        return false
    p7 = @inbounds itp.y[1, 7]
    @inbounds for j in 1:n_pts
        (itp.y[j, 7] == p7 && itp.z[j, 7] == 0.0) || return false
    end
    return true
end

@inline function _try_fast_ballooning_cubic6_axis(
    itp::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    cx::FastInterpolations._CachedRange{Float64,Float64},
    theta_min::Float64,
    theta_period::Float64
)::Union{Nothing,_FastBallooningCubic6Range}
    _can_fast_ballooning_cubic6_range(itp, cx, theta_min, theta_period) || return nothing
    n_pts = size(itp.y, 1)
    p7 = @inbounds itp.y[1, 7]
    yp, zp = FastInterpolations._ensure_point_layout!(itp)
    (size(yp) == (7, n_pts) && size(zp) == (7, n_pts)) || return nothing
    return _FastBallooningCubic6Range(
        yp, zp, theta_min, theta_period, cx.h, cx.inv_h, n_pts - 1, p7
    )
end

# Compile-time flag (included in Julia's pkgimage cache key): `true` under `--check-bounds=yes`
# where `@inbounds` is disabled inside `FastInterpolations._cubic_payload_kernel!`, disabling
# SLP packing and switching its nested `muladd` loop to 3 contracted FMAs on FMA targets; `false`
# under default `--check-bounds=auto`/`no`. Constant-folding before inlining keeps
# `_dp5_integrate_ballooning_loop` single-branch and avoids IR/compile-time blowup across the 7
# inlined DP5 stages. Non-FMA targets (`Val(0)`) always use pure unfused arithmetic matching
# `FastInterpolations` regardless of bounds mode.
const _BALLOONING_BOUNDS_CHECKED = Base.JLOptions().check_bounds == 1

@inline function _ballooning_eval_6ch(
    yp::Matrix{Float64}, zp::Matrix{Float64},
    idxL::Int, h::Float64, inv_h::Float64, dL::Float64,
    ::Val{0}
)
    idxR = idxL + 1
    t = dL * inv_h
    wyL = 1.0 - t
    wyR = t
    # Pure unfused evaluation matching `FastInterpolations._compute_anchor_weights` and
    # `_cubic_payload_kernel!` on targets without hardware FMA (e.g. `-Cgeneric`).
    c = (h * h * (1.0 / 6.0)) * ((-t) * t + t)
    wzL = c * t + (-2.0 * c)
    wzR = (-c) * t + (-c)
    @inbounds begin
        c1 = wyR * yp[1, idxR] + (wyL * yp[1, idxL] + (wzR * zp[1, idxR] + wzL * zp[1, idxL]))
        c2 = wyR * yp[2, idxR] + (wyL * yp[2, idxL] + (wzR * zp[2, idxR] + wzL * zp[2, idxL]))
        c3 = wyR * yp[3, idxR] + (wyL * yp[3, idxL] + (wzR * zp[3, idxR] + wzL * zp[3, idxL]))
        c4 = wyR * yp[4, idxR] + (wyL * yp[4, idxL] + (wzR * zp[4, idxR] + wzL * zp[4, idxL]))
        c5 = wyR * yp[5, idxR] + (wyL * yp[5, idxL] + (wzR * zp[5, idxR] + wzL * zp[5, idxL]))
        c6 = wyR * yp[6, idxR] + (wyL * yp[6, idxL] + (wzR * zp[6, idxR] + wzL * zp[6, idxL]))
    end
    return c1, c2, c3, c4, c5, c6
end

@inline function _ballooning_eval_6ch(
    yp::Matrix{Float64}, zp::Matrix{Float64},
    idxL::Int, h::Float64, inv_h::Float64, dL::Float64,
    ::Val
)
    idxR = idxL + 1
    t = dL * inv_h
    wyL = 1.0 - t
    wyR = t
    if _BALLOONING_BOUNDS_CHECKED
        c = h * h * (1.0 / 6.0) * fma(-t, t, t)
        wzL = fma(c, t, -2.0 * c)
        wzR = fma(-c, t, -c)
        @inbounds begin
            c1 = fma(wyR, yp[1, idxR], fma(wyL, yp[1, idxL], fma(wzR, zp[1, idxR], wzL * zp[1, idxL])))
            c2 = fma(wyR, yp[2, idxR], fma(wyL, yp[2, idxL], fma(wzR, zp[2, idxR], wzL * zp[2, idxL])))
            c3 = fma(wyR, yp[3, idxR], fma(wyL, yp[3, idxL], fma(wzR, zp[3, idxR], wzL * zp[3, idxL])))
            c4 = fma(wyR, yp[4, idxR], fma(wyL, yp[4, idxL], fma(wzR, zp[4, idxR], wzL * zp[4, idxL])))
            c5 = fma(wyR, yp[5, idxR], fma(wyL, yp[5, idxL], fma(wzR, zp[5, idxR], wzL * zp[5, idxL])))
            c6 = fma(wyR, yp[6, idxR], fma(wyL, yp[6, idxL], fma(wzR, zp[6, idxR], wzL * zp[6, idxL])))
        end
        return c1, c2, c3, c4, c5, c6
    end
    # Exact contraction order matching FastInterpolations' compiled CubicSeriesInterpolant kernel
    # under `--check-bounds=auto`/`no` on FMA targets (register-only, zero scratch-array I/O).
    c = (h * h * (1.0 / 6.0)) * ((-t) * t + t)
    wzL = fma(c, t, -2.0 * c)
    wzR = (-c) * t + (-c)
    @inbounds begin
        c1 = fma(wyR, yp[1, idxR], wyL * yp[1, idxL] + (wzR * zp[1, idxR] + wzL * zp[1, idxL]))
        c2 = fma(wyR, yp[2, idxR], wyL * yp[2, idxL] + (wzR * zp[2, idxR] + wzL * zp[2, idxL]))
        c3 = fma(wyR, yp[3, idxR], wyL * yp[3, idxL] + (wzR * zp[3, idxR] + wzL * zp[3, idxL]))
        c4 = fma(wyR, yp[4, idxR], wyL * yp[4, idxL] + (wzR * zp[4, idxR] + wzL * zp[4, idxL]))
        c5 = fma(wyR, yp[5, idxR], wyL * yp[5, idxL] + (wzR * zp[5, idxR] + wzL * zp[5, idxL]))
        c6 = fma(wyR, yp[6, idxR], wyL * yp[6, idxL] + (wzR * zp[6, idxR] + wzL * zp[6, idxL]))
    end
    return c1, c2, c3, c4, c5, c6
end

@inline function _ballooning_eval_6ch_t(
    ctx::_FastBallooningCubic6Vec, poloidal_angle::Float64, pair_mode::Val{M}
) where {M}
    isfinite(poloidal_angle) || return (NaN, NaN, NaN, NaN, NaN, NaN, NaN)
    theta_min = ctx.theta_min
    theta_period = ctx.theta_period
    # For finite Float64, `x - floor(x) === mod(x, 1.0)` bit-for-bit (exact power-of-two period,
    # Sterbenz's Lemma), replacing a non-inlined `fmod` call with a single `vroundsd` + `vsubsd`.
    theta_wrapped = (theta_min == 0.0 && theta_period == 1.0) ? (poloidal_angle - floor(poloidal_angle)) :
        mod(poloidal_angle - theta_min, theta_period) + theta_min
    u = theta_wrapped - theta_min
    isfinite(u) || return (NaN, NaN, NaN, NaN, NaN, NaN, NaN)
    n_cells = ctx.n_cells
    idx = clamp(unsafe_trunc(Int, u * ctx.inv_h_nom) + 1, 1, n_cells)
    x = ctx.x
    @inbounds begin
        xL = x[idx]
        if theta_wrapped < xL && idx > 1
            idx -= 1
            xL = x[idx]
        elseif idx < n_cells
            xR = x[idx + 1]
            if theta_wrapped >= xR
                idx += 1
                xL = xR
            end
        end
        h = ctx.h[idx]
        inv_h = ctx.inv_h[idx]
    end
    dL = theta_wrapped - xL
    c1, c2, c3, c4, c5, c6 = _ballooning_eval_6ch(ctx.yp, ctx.zp, idx, h, inv_h, dL, pair_mode)
    return (c1, c2, c3, c4, c5, c6, dL * inv_h)
end

@inline function _ballooning_eval_6ch_t(
    ctx::_FastBallooningCubic6Range, poloidal_angle::Float64, pair_mode::Val{M}
) where {M}
    isfinite(poloidal_angle) || return (NaN, NaN, NaN, NaN, NaN, NaN, NaN)
    theta_min = ctx.theta_min
    theta_period = ctx.theta_period
    theta_wrapped = (theta_min == 0.0 && theta_period == 1.0) ? (poloidal_angle - floor(poloidal_angle)) :
        mod(poloidal_angle - theta_min, theta_period) + theta_min
    u = theta_wrapped - theta_min
    isfinite(u) || return (NaN, NaN, NaN, NaN, NaN, NaN, NaN)
    n_cells = ctx.n_cells
    h = ctx.h
    inv_h = ctx.inv_h
    idx = clamp(unsafe_trunc(Int, u * inv_h) + 1, 1, n_cells)
    xL = idx == 1 ? theta_min : _dp5_scalar_muladd(pair_mode, Float64(idx - 1), h, theta_min)
    if theta_wrapped < xL && idx > 1
        idx -= 1
        xL = idx == 1 ? theta_min : _dp5_scalar_muladd(pair_mode, Float64(idx - 1), h, theta_min)
    elseif idx < n_cells
        xR = _dp5_scalar_muladd(pair_mode, Float64(idx), h, theta_min)
        if theta_wrapped >= xR
            idx += 1
            xL = xR
        end
    end
    dL = theta_wrapped - xL
    c1, c2, c3, c4, c5, c6 = _ballooning_eval_6ch(ctx.yp, ctx.zp, idx, h, inv_h, dL, pair_mode)
    return (c1, c2, c3, c4, c5, c6, dL * inv_h)
end

@inline function _ballooning_eval_6ch_t(
    ctx::_FastBallooningCubic6Padded{UNIT}, poloidal_angle::Float64, pair_mode::Val{M}
) where {UNIT,M}
    isfinite(poloidal_angle) || return (NaN, NaN, NaN, NaN, NaN, NaN, NaN)
    u = if UNIT
        poloidal_angle - floor(poloidal_angle)
    else
        q = (poloidal_angle - ctx.theta_min) * ctx.inv_period
        isfinite(q) || return (NaN, NaN, NaN, NaN, NaN, NaN, NaN)
        q - floor(q)
    end
    s = u * ctx.n_cells_f
    n_cells = ctx.n_cells
    idxL = clamp(unsafe_trunc(Int, s) + 1, 1, n_cells)
    t = s - Float64(idxL - 1)
    c = t * (1.0 - t)
    wyL = 1.0 - t
    wyR = t
    @inbounds begin
        yL = ctx.y8[idxL]
        yR = ctx.y8[idxL + 1]
        zL = ctx.z8_sc[idxL]
        zR = ctx.z8_sc[idxL + 1]
    end
    if pair_mode === Val(0)
        wzL = c * t + (-2.0 * c)
        wzR = (-c) * t + (-c)
        v = wyR * yR + (wyL * yL + (wzR * zR + wzL * zL))
    else
        wzL = fma(c, t, -2.0 * c)
        wzR = fma(-c, t, -c)
        v = fma.(wyR, yR, fma.(wyL, yL, fma.(wzR, zR, wzL * zL)))
    end
    return @inbounds (v[1], v[2], v[3], v[4], v[5], v[6], t)
end

@inline function _ballooning_eval_6ch_at_inline(
    ctx::Union{_FastBallooningCubic6Vec,_FastBallooningCubic6Range,_FastBallooningCubic6Padded},
    poloidal_angle::Float64,
    pair_mode::Val{M}
) where {M}
    c1, c2, c3, c4, c5, c6, _ = _ballooning_eval_6ch_t(ctx, poloidal_angle, pair_mode)
    return (c1, c2, c3, c4, c5, c6)
end

# Non-inlined entry points so callers compiled at `@optlevel 0` (e.g. test suites) execute the
# package's `-O2` target contraction (or explicit `pair_mode`) rather than recompiling at `-O0`.
@noinline function _ballooning_eval_6ch_at(
    ctx::Union{_FastBallooningCubic6Vec,_FastBallooningCubic6Range,_FastBallooningCubic6Padded},
    poloidal_angle::Float64,
    pair_mode::Val{M}
) where {M}
    return _ballooning_eval_6ch_at_inline(ctx, poloidal_angle, pair_mode)
end

@noinline function _ballooning_eval_6ch_at(
    ctx::Union{_FastBallooningCubic6Vec,_FastBallooningCubic6Range,_FastBallooningCubic6Padded},
    poloidal_angle::Float64
)
    if _ballooning_interp_mode(ctx) == Int8(0)
        return _ballooning_eval_6ch_at_inline(ctx, poloidal_angle, Val(0))
    else
        return _ballooning_eval_6ch_at_inline(ctx, poloidal_angle, Val(1))
    end
end

@inline function _ballooning_fg(
    ctx::Union{_FastBallooningCubic6Vec,_FastBallooningCubic6Range,_FastBallooningCubic6Padded},
    poloidal_angle::Float64,
    interp_mode::Val{I}
) where {I}
    periodic, peculiar_1st, peculiar_2nd, kappaw_periodic, kappaw_secular, jac_chiprime, t =
        _ballooning_eval_6ch_t(ctx, poloidal_angle, interp_mode)
    f = (periodic + poloidal_angle * peculiar_1st + poloidal_angle^2 * peculiar_2nd) / jac_chiprime
    kappaw = kappaw_periodic - poloidal_angle * kappaw_secular
    # On unfused `FastInterpolations` (`Val(0)`), constant channel 7 evaluates `t * c + (1 - t) * c`
    # which can differ from `c` by 1 ULP; mirroring that on `Val(0)` preserves bit-exact parity
    # while native FMA (`Val(1)`) folds away to `ctx.pprime_chiprime` at compile time.
    pprime = interp_mode === Val(0) ? (t * ctx.pprime_chiprime + (1.0 - t) * ctx.pprime_chiprime) : ctx.pprime_chiprime
    g = -2.0 * jac_chiprime * pprime * kappaw
    return f, g
end

@inline function _ballooning_fg(
    ctx::Union{_FastBallooningCubic6Vec,_FastBallooningCubic6Range,_FastBallooningCubic6Padded},
    poloidal_angle::Float64
)
    if _ballooning_interp_mode(ctx) == Int8(0)
        return _ballooning_fg(ctx, poloidal_angle, Val(0))
    else
        return _ballooning_fg(ctx, poloidal_angle, Val(1))
    end
end

# ---- Self-contained Dormand-Prince 5(4) FSAL adaptive stepper --------------------
# Same tableau as `OrdinaryDiffEq.DP5()`, but with no trajectory storage and no
# per-step allocations. All state is local to the call; the only shared objects are
# the caller-provided `coeffs` scratch vector and search `hint`, so the loop is safe
# to run from `Threads.@threads`.

# Evaluate ballooning ODE coefficients `(f(θ), g(θ))` for `d/dθ(f·dy/dθ) = g·y`.
# Because the equation is linear in `y`, stages sharing the same `θ` (notably DP5 `k6` and
# FSAL `k7` at `t + h`) reuse `(f, g)` bit-for-bit without re-evaluating the spline.
@inline function _ballooning_fg(
    itp,
    coeffs,
    theta_min::Float64,
    theta_period::Float64,
    hint::Base.RefValue{Int},
    poloidal_angle::Float64
)
    theta_wrapped = mod(poloidal_angle - theta_min, theta_period) + theta_min
    itp(coeffs, theta_wrapped; hint=hint)

    periodic = coeffs[1]
    peculiar_1st = coeffs[2]
    peculiar_2nd = coeffs[3]
    kappaw_periodic = coeffs[4]
    kappaw_secular = coeffs[5]
    jac_chiprime = coeffs[6]
    pprime_chiprime = coeffs[7]

    f = (periodic + poloidal_angle * peculiar_1st + poloidal_angle^2 * peculiar_2nd) / jac_chiprime
    kappaw = kappaw_periodic - poloidal_angle * kappaw_secular
    g = -2.0 * jac_chiprime * pprime_chiprime * kappaw

    return f, g
end

@inline _ballooning_fg(ctx::_GenericBallooningEval, poloidal_angle::Float64) =
    _ballooning_fg(ctx.itp, ctx.coeffs, ctx.theta_min, ctx.theta_period, ctx.hint, poloidal_angle)

@inline _ballooning_fg(ctx::_GenericBallooningEval, poloidal_angle::Float64, ::Val) =
    _ballooning_fg(ctx, poloidal_angle)

# Out-of-place RHS `dy/dθ` of the ideal ballooning equation, mirroring
# `compute_ballooning_ode`. Interpolation pieces are passed separately so the hot
# stage loop never builds a parameter NamedTuple.
@inline function _ballooning_rhs(
    y::SVector{2,Float64},
    itp,
    coeffs,
    theta_min::Float64,
    theta_period::Float64,
    hint::Base.RefValue{Int},
    poloidal_angle::Float64
)
    f, g = _ballooning_fg(itp, coeffs, theta_min, theta_period, hint, poloidal_angle)
    return SVector(y[2] / f, g * y[1])
end

@inline function _ballooning_rhs(y::SVector{2,Float64}, ctx, poloidal_angle::Float64)
    f, g = _ballooning_fg(ctx, poloidal_angle)
    return SVector(y[2] / f, g * y[1])
end

@inline function _ballooning_rhs(
    y::SVector{2,Float64}, ctx, poloidal_angle::Float64, pair_mode::Val{M}
) where {M}
    f, g = _ballooning_fg(ctx, poloidal_angle, pair_mode)
    return SVector(y[2] / f, g * y[1])
end

# FastPower.fastpower-equivalent approximate `x^y` (same Float32 log2 polynomial) used by
# OrdinaryDiffEq's PI controller, avoiding a direct FastPower dependency. Falls back to exact
# `x^y` for Float32 subnormals/overflow (`< floatmin(Float32)` or non-finite).
@inline function _ballooning_fastlog2(x::Float32, ::Val{0})::Float32
    a = 0.338953f0
    b = 1.8596461f0
    c = 0.523692f0
    ux1i = reinterpret(UInt32, x)
    expo = Int32((ux1i & 0x7F800000) >> 23)
    if iszero(ux1i & 0x00400000)
        ux2i = (ux1i & 0x007FFFFF) | 0x3f800000
        expo -= 0x7f
    else
        ux2i = (ux1i & 0x007FFFFF) | 0x3f000000
        expo -= 0x7e
    end
    signif = reinterpret(Float32, ux2i)
    quot = (signif * a + b) / (signif + c)
    return (signif - 1.0f0) * quot + Float32(expo)
end

@inline function _ballooning_fastlog2(x::Float32, ::Val)::Float32
    a = 0.338953f0
    b = 1.8596461f0
    c = 0.523692f0
    ux1i = reinterpret(UInt32, x)
    expo = Int32((ux1i & 0x7F800000) >> 23)
    if iszero(ux1i & 0x00400000)
        ux2i = (ux1i & 0x007FFFFF) | 0x3f800000
        expo -= 0x7f
    else
        ux2i = (ux1i & 0x007FFFFF) | 0x3f000000
        expo -= 0x7e
    end
    signif = reinterpret(Float32, ux2i)
    quot = fma(signif, a, b) / (signif + c)
    return fma(signif - 1.0f0, quot, Float32(expo))
end

@inline _ballooning_fastlog2(x::Float32)::Float32 =
    _dp5_pair2_mode() == Int8(0) ? _ballooning_fastlog2(x, Val(0)) : _ballooning_fastlog2(x, Val(1))

@inline function _ballooning_fastpower(x::Float64, y::Float64, pair_mode::Val)
    if iszero(x)
        return 0.0
    elseif x < 0.0 || !isfinite(x) || !isfinite(y)
        return x^y
    else
        xf = convert(Float32, x)
        # Guard Float32 subnormal/underflow or overflow before bit-level log2 exponent unpack.
        if !isfinite(xf) || xf < floatmin(Float32)
            return x^y
        end
        lg = _ballooning_fastlog2(xf, pair_mode)
        return convert(Float64, @fastmath exp2(convert(Float32, y) * lg))
    end
end

@inline _ballooning_fastpower(x::Float64, y::Float64) =
    _dp5_pair2_mode() == Int8(0) ? _ballooning_fastpower(x, y, Val(0)) : _ballooning_fastpower(x, y, Val(1))

# OrdinaryDiffEq's `ODE_DEFAULT_NORM` for an `SVector{2}`: RMS norm.
@inline _ballooning_norm2(y::SVector{2,Float64}) =
    sqrt((y[1] * y[1] + y[2] * y[2]) / 2)

"""
    _dp5_integrate_ballooning(itp, theta_min, theta_period, y0, t_start, t_end, tol, coeffs, hint)

Integrate the ballooning ODE from `t_start` to `t_end` (either direction) with a
self-contained Dormand-Prince 5(4) FSAL adaptive stepper. Returns `(ok, y_end)`; on
failure `ok == false` and `y_end == (NaN, NaN)`.

The tableau, `@muladd`-style FMA evaluation order, initial-step heuristic, tstop
handling, residual norm, and FastPower PI controller mirror
`OrdinaryDiffEqLowOrderRK.DP5()` while storing no trajectory (with an exact `x^y`
fallback for Float32 subnormals/overflow in the controller).
"""
function _dp5_integrate_ballooning(
    itp,
    theta_min::Float64,
    theta_period::Float64,
    y0::SVector{2,Float64},
    t_start::Float64,
    t_end::Float64,
    tol::Float64,
    coeffs,
    hint::Base.RefValue{Int};
    maxiters::Int=100_000
)
    fast_ctx = _try_fast_ballooning_cubic6(itp, theta_min, theta_period)
    if fast_ctx isa _FastBallooningCubic6Vec
        Threads.atomic_add!(_BALLOONING_DIRECT_CUBIC_HITS, 1)
        return _dp5_integrate_ballooning_core(fast_ctx, y0, t_start, t_end, tol; maxiters=maxiters)
    elseif fast_ctx isa _FastBallooningCubic6Range
        Threads.atomic_add!(_BALLOONING_DIRECT_CUBIC_HITS, 1)
        return _dp5_integrate_ballooning_core(fast_ctx, y0, t_start, t_end, tol; maxiters=maxiters)
    end
    return _dp5_integrate_ballooning_core(
        _GenericBallooningEval(itp, coeffs, theta_min, theta_period, hint),
        y0, t_start, t_end, tol; maxiters=maxiters
    )
end

@inline function _sv2_fma(
    a::Float64, k::SVector{2,Float64}, acc::SVector{2,Float64}
)::SVector{2,Float64}
    return SVector{2,Float64}(fma(a, k[1], acc[1]), fma(a, k[2], acc[2]))
end

@inline _sv2_acc(::Val{0}, a::Float64, k::SVector{2,Float64}, acc::SVector{2,Float64})::SVector{2,Float64} =
    a * k + acc
@inline _sv2_acc(::Val, a::Float64, k::SVector{2,Float64}, acc::SVector{2,Float64})::SVector{2,Float64} =
    _sv2_fma(a, k, acc)

@inline _dp5_scalar_fma(::Val{0}, a::Float64, b::Float64, c::Float64)::Float64 = a * b + c
@inline _dp5_scalar_fma(::Val, a::Float64, b::Float64, c::Float64)::Float64 = fma(a, b, c)

@inline _dp5_scalar_muladd(::Val{0}, a::Float64, b::Float64, c::Float64)::Float64 = a * b + c
@inline _dp5_scalar_muladd(::Val, a::Float64, b::Float64, c::Float64)::Float64 = fma(a, b, c)

# Probe the active runtime LLVM backend's compiled `muladd(a2, x2, a1 * x1)` contraction order
# once at runtime (reading probe inputs from a `Ref` prevents `:consistent` constant-folding to
# interpreter `Base.muladd`, and tagging by `(cpu_target, Sys.CPU_NAME)` prevents a portable
# `-Cgeneric` pkgimage loaded on an FMA host from reusing its AOT non-FMA probe specialization):
# 1 = `fma(a1, x1, a2 * x2)`, 2 = `fma(a2, x2, a1 * x1)`, 0 = unfused.
# Reset to `-1` in `reset_caches!()` (called by `LocalStability.__init__()`).
const _DP5_PAIR2_PROBE_ARGS = Ref((1.0 + 2.0^-27, 1.0 + 2.0^-26, -(1.0 + 2.0^-28), 1.0 + 2.0^-25))
@noinline _probe_dp5_pair2(::Val, a1::Float64, x1::Float64, a2::Float64, x2::Float64) =
    muladd(a2, x2, a1 * x1)
const _DP5_PAIR2_MODE = Threads.Atomic{Int8}(Int8(-1))
const _BALLOONING_INTERP_VEC_MODE = Threads.Atomic{Int8}(Int8(-1))
const _BALLOONING_INTERP_RANGE_MODE = Threads.Atomic{Int8}(Int8(-1))
const _BALLOONING_PROBE_LOCK = ReentrantLock()

@noinline function _detect_dp5_pair2_mode()::Int8
    lock(_BALLOONING_PROBE_LOCK)
    try
        m = _DP5_PAIR2_MODE[]
        m >= Int8(0) && return m
        p = Base.JLOptions().cpu_target
        tgt = p == C_NULL ? "" : unsafe_string(p)
        tag = Val(Symbol(tgt, ":", Sys.CPU_NAME))
        a1, x1, a2, x2 = _DP5_PAIR2_PROBE_ARGS[]
        v = _probe_dp5_pair2(tag, a1, x1, a2, x2)
        m = v === fma(a1, x1, a2 * x2) ? Int8(1) :
            v === fma(a2, x2, a1 * x1) ? Int8(2) : Int8(0)
        _DP5_PAIR2_MODE[] = m
        return m
    finally
        unlock(_BALLOONING_PROBE_LOCK)
    end
end

@inline function _dp5_pair2_mode()::Int8
    m = _DP5_PAIR2_MODE[]
    return m >= Int8(0) ? m : _detect_dp5_pair2_mode()
end

# One-time runtime probes of `FastInterpolations`' actual contraction mode per axis type
# (`Vector{Float64}` vs `StepRangeLen`): `0` = unfused (AOT `-Cgeneric` `.so`), `1` = FMA.
# Probing each axis type independently handles mixed `-Cgeneric` pkgimages loaded on a native
# FMA host, where `Vector{Float64}` can execute precompiled unfused `.so` code while
# `StepRangeLen` JIT-compiles with FMA on the native host. Both reset to `-1` in `reset_caches!()`.
@noinline function _detect_ballooning_interp_mode_for(grid, atom::Threads.Atomic{Int8})::Int8
    lock(_BALLOONING_PROBE_LOCK)
    try
        m = atom[]
        m >= Int8(0) && return m
        bf = Matrix{Float64}(undef, 9, 7)
        for j in 1:6, i in 1:9
            th = grid[i]
            bf[i, j] = sin(2π * j * (th + 0.25) / 1.5) + 0.2 * j * cos(4π * (th + 0.25) / 1.5)
        end
        for i in 1:9
            bf[i, 7] = 0.37
        end
        for j in 1:7
            bf[9, j] = bf[1, j]
        end
        itp = cubic_interp(grid, Series(bf); bc=PeriodicBC())
        ctx = _try_fast_ballooning_cubic6(itp, -0.25, 1.5)
        if ctx === nothing
            m = _dp5_pair2_mode() == Int8(0) ? Int8(0) : Int8(1)
        else
            ref_buf = zeros(Float64, 7)
            hint = Ref(1)
            m0 = 0
            m1 = 0
            for th in (-26.873708001008936, 0.3141592653589793, 0.7712345678901234, -1.123456789)
                itp(ref_buf, mod(th + 0.25, 1.5) - 0.25; hint=hint)
                g0 = _ballooning_eval_6ch_at_inline(ctx, th, Val(0))
                g1 = _ballooning_eval_6ch_at_inline(ctx, th, Val(1))
                for k in 1:6
                    g0[k] !== ref_buf[k] && (m0 += 1)
                    g1[k] !== ref_buf[k] && (m1 += 1)
                end
            end
            m = m0 < m1 ? Int8(0) : Int8(1)
        end
        atom[] = m
        return m
    finally
        unlock(_BALLOONING_PROBE_LOCK)
    end
end

@inline function _ballooning_interp_mode_vec()::Int8
    m = _BALLOONING_INTERP_VEC_MODE[]
    return m >= Int8(0) ? m : _detect_ballooning_interp_mode_for(collect(range(-0.25, 1.25; length=9)), _BALLOONING_INTERP_VEC_MODE)
end

@inline function _ballooning_interp_mode_range()::Int8
    m = _BALLOONING_INTERP_RANGE_MODE[]
    return m >= Int8(0) ? m : _detect_ballooning_interp_mode_for(range(-0.25, 1.25; length=9), _BALLOONING_INTERP_RANGE_MODE)
end

@inline _ballooning_interp_mode()::Int8 = _ballooning_interp_mode_vec()
@inline _ballooning_interp_mode(::_FastBallooningCubic6Vec)::Int8 = _ballooning_interp_mode_vec()
@inline _ballooning_interp_mode(::_FastBallooningCubic6Range)::Int8 = _ballooning_interp_mode_range()
@inline _ballooning_interp_mode(::_FastBallooningCubic6Padded)::Int8 = _ballooning_interp_mode_vec()

@inline _dp5_pair2(::Val{1}, a1::Float64, k1::SVector{2,Float64}, a2::Float64, k2::SVector{2,Float64})::SVector{2,Float64} =
    _sv2_fma(a1, k1, a2 * k2)
@inline _dp5_pair2(::Val{2}, a1::Float64, k1::SVector{2,Float64}, a2::Float64, k2::SVector{2,Float64})::SVector{2,Float64} =
    _sv2_fma(a2, k2, a1 * k1)
@inline _dp5_pair2(::Val{0}, a1::Float64, k1::SVector{2,Float64}, a2::Float64, k2::SVector{2,Float64})::SVector{2,Float64} =
    a1 * k1 + a2 * k2

function _dp5_integrate_ballooning_core(
    ctx,
    y0::SVector{2,Float64},
    t_start::Float64,
    t_end::Float64,
    tol::Float64;
    maxiters::Int=100_000
)
    pair_mode = _dp5_pair2_mode()
    interp_mode = ctx isa _GenericBallooningEval ? Int8(1) : _ballooning_interp_mode(ctx)
    if interp_mode == Int8(0)
        if pair_mode == Int8(1)
            return _dp5_integrate_ballooning_loop(ctx, y0, t_start, t_end, tol, maxiters, Val(1), Val(0))
        elseif pair_mode == Int8(2)
            return _dp5_integrate_ballooning_loop(ctx, y0, t_start, t_end, tol, maxiters, Val(2), Val(0))
        else
            return _dp5_integrate_ballooning_loop(ctx, y0, t_start, t_end, tol, maxiters, Val(0), Val(0))
        end
    else
        if pair_mode == Int8(1)
            return _dp5_integrate_ballooning_loop(ctx, y0, t_start, t_end, tol, maxiters, Val(1), Val(1))
        elseif pair_mode == Int8(2)
            return _dp5_integrate_ballooning_loop(ctx, y0, t_start, t_end, tol, maxiters, Val(2), Val(1))
        else
            return _dp5_integrate_ballooning_loop(ctx, y0, t_start, t_end, tol, maxiters, Val(0), Val(1))
        end
    end
end

function _dp5_integrate_ballooning_loop(
    ctx,
    y0::SVector{2,Float64},
    t_start::Float64,
    t_end::Float64,
    tol::Float64,
    maxiters::Int,
    pair_mode::Val{M}
) where {M}
    interp_mode = pair_mode === Val(0) ? Val(0) : Val(1)
    return _dp5_integrate_ballooning_loop(ctx, y0, t_start, t_end, tol, maxiters, pair_mode, interp_mode)
end

function _dp5_integrate_ballooning_loop(
    ctx,
    y0::SVector{2,Float64},
    t_start::Float64,
    t_end::Float64,
    tol::Float64,
    maxiters::Int,
    pair_mode::Val{M},
    interp_mode::Val{I}
) where {M,I}
    dtmin = 1e-10

    t_span = abs(t_end - t_start)
    t_span == 0.0 && return (true, y0)
    dir = t_end >= t_start ? 1.0 : -1.0
    dtmin_eff = nextfloat(max(dtmin, eps(t_start)))
    smalldt = max(dtmin_eff, 1e-6)

    k1 = _ballooning_rhs(y0, ctx, t_start, interp_mode)
    if !isfinite(k1[1]) || !isfinite(k1[2])
        return (false, SVector(NaN, NaN))
    end

    # OrdinaryDiffEq `ode_determine_initdt` (order 5). The `@..` broadcast inside its
    # `sk` assignment applies the scalar norm elementwise, so `sk` is componentwise.
    sk1 = _dp5_scalar_fma(pair_mode, abs(y0[1]), tol, tol)
    sk2 = _dp5_scalar_fma(pair_mode, abs(y0[2]), tol, tol)
    d0 = _ballooning_norm2(SVector(y0[1] / sk1, y0[2] / sk2))
    d1 = _ballooning_norm2(SVector(k1[1] / sk1, k1[2] / sk2))
    dt0 = (d0 < 1e-5 || d1 < 1e-5) ? smalldt : (d0 / d1) / 100
    dt0 = min(dt0, t_span)
    dt0_tdir = dir * dt0

    y_trial = _sv2_acc(pair_mode, dt0_tdir, k1, y0)
    k_trial = _ballooning_rhs(y_trial, ctx, t_start + dt0_tdir, interp_mode)
    if !isfinite(k_trial[1]) || !isfinite(k_trial[2])
        # Robustness beyond OrdinaryDiffEq: a non-finite trial stage only shrinks the start.
        dt = dir * clamp(min(dt0, 1e-4), dtmin_eff, t_span)
    elseif k_trial == k1
        dt = dir * min(t_span, max(dtmin_eff, 100 * dt0))
    else
        d2 = _ballooning_norm2(SVector((k_trial[1] - k1[1]) / sk1, (k_trial[2] - k1[2]) / sk2)) / dt0
        dmax = max(d1, d2)
        dt1 = dmax <= 1e-15 ? max(smalldt, dt0 * 1e-3) : 10.0^(-(2.0 + log10(dmax)) / 5.0)
        dt = dir * max(dtmin_eff, min(100 * dt0, dt1, t_span))
    end

    t = t_start
    y = y0
    qold = 1e-4
    success_iter = 0
    iters = 0

    while iters < maxiters
        iters += 1

        # OrdinaryDiffEq tstop handling: land on `t_end` without overshooting.
        tstop_tol = 100.0 * eps(max(abs(t), abs(t_end)))
        distance = abs(t_end - t)
        last_step = abs(dt) + tstop_tol >= distance
        h = last_step ? dir * min(abs(dt), distance) : dt

        # `handle_tstop_step!` skips a step below the time resolution.
        if last_step && abs(h) < eps(abs(t))
            return (true, y)
        end

        # Match `OrdinaryDiffEqLowOrderRK.DP5()` (`@muladd` contraction) across LLVM versions
        # and non-FMA targets (`Val(0)`): delegate each stage's initial two-product pair to
        # `_dp5_pair2` and fold remaining terms and outer `y + h * u` updates via `_sv2_acc`.
        # Upstream computes `a = dt * a21` (`a21 === c1 === 0.2`) before `@muladd t + c1 * dt`,
        # so LLVM CSEs `c1 * dt` with `a` and evaluates stage-2 time as `t + a` (unfused) across
        # LLVM 16/20, native, `-Cgeneric`, and mixed runs; stages `k3..k5` contract via `_dp5_scalar_muladd`.
        a = h * 0.2
        k2 = _ballooning_rhs(_sv2_acc(pair_mode, a, k1, y), ctx, t + a, interp_mode)
        u31 = _dp5_pair2(pair_mode, 0.075, k1, 0.225, k2)
        k3 = _ballooning_rhs(_sv2_acc(pair_mode, h, u31, y), ctx, _dp5_scalar_muladd(pair_mode, 0.3, h, t), interp_mode)
        u41 = _sv2_acc(pair_mode, 3.5555555555555554, k3, _dp5_pair2(pair_mode, 0.9777777777777777, k1, -3.7333333333333334, k2))
        k4 = _ballooning_rhs(_sv2_acc(pair_mode, h, u41, y), ctx, _dp5_scalar_muladd(pair_mode, 0.8, h, t), interp_mode)
        u51 = _sv2_acc(
            pair_mode,
            -0.2908093278463649,
            k4,
            _sv2_acc(pair_mode, 9.822892851699436, k3, _dp5_pair2(pair_mode, 2.9525986892242035, k1, -11.595793324188385, k2))
        )
        k5 = _ballooning_rhs(_sv2_acc(pair_mode, h, u51, y), ctx, _dp5_scalar_muladd(pair_mode, 0.8888888888888888, h, t), interp_mode)
        u61 = _sv2_acc(
            pair_mode,
            -0.2735313036020583,
            k5,
            _sv2_acc(
                pair_mode,
                0.2784090909090909,
                k4,
                _sv2_acc(pair_mode, 8.906422717743473, k3, _dp5_pair2(pair_mode, 2.8462752525252526, k1, -10.757575757575758, k2))
            )
        )
        g6 = _sv2_acc(pair_mode, h, u61, y)
        f6, g6_coeff = _ballooning_fg(ctx, t + h, interp_mode)
        k6 = SVector(g6[2] / f6, g6_coeff * g6[1])

        update = _sv2_acc(
            pair_mode,
            0.13095238095238096,
            k6,
            _sv2_acc(
                pair_mode,
                -0.322376179245283,
                k5,
                _sv2_acc(pair_mode, 0.6510416666666666, k4, _dp5_pair2(pair_mode, 0.09114583333333333, k1, 0.44923629829290207, k3))
            )
        )
        y_new = _sv2_acc(pair_mode, h, update, y)
        # Stage 7 (FSAL) evaluates at the exact same `t + h` as stage 6; reuse `(f6, g6_coeff)`.
        k7 = SVector(y_new[2] / f6, g6_coeff * y_new[1])

        # Error estimate sits in its own `if adaptive` block in `OrdinaryDiffEqLowOrderRK.perform_step!`,
        # where both LLVM 16 and LLVM 20 contract `btilde1*k1 + btilde3*k3` as `fma(btilde3, k3, btilde1*k1)`
        # on FMA targets and leave it unfused on `Val(0)`.
        etmp = _sv2_acc(
            pair_mode,
            0.025,
            k7,
            _sv2_acc(
                pair_mode,
                -0.0419047619047619,
                k6,
                _sv2_acc(
                    pair_mode,
                    0.05086379716981132,
                    k5,
                    _sv2_acc(pair_mode, -0.03697916666666667, k4, _sv2_acc(pair_mode, 0.0042527702905061394, k3, -0.0012326388888888888 * k1))
                )
            )
        )
        er = SVector(h * etmp[1], h * etmp[2])

        sc1 = _dp5_scalar_fma(pair_mode, max(abs(y[1]), abs(y_new[1])), tol, tol)
        sc2 = _dp5_scalar_fma(pair_mode, max(abs(y[2]), abs(y_new[2])), tol, tol)
        err = _ballooning_norm2(SVector(er[1] / sc1, er[2] / sc2))

        if !isfinite(err) || !isfinite(y_new[1]) || !isfinite(y_new[2])
            dt = h * 0.25
            abs(dt) < dtmin_eff && return (false, SVector(NaN, NaN))
        elseif err <= 1.0
            last_step && return (true, y_new)
            t += h
            y = y_new
            k1 = k7
            # PI controller: dt_new = dt / q, q = EEst^0.17 / (qold^0.04 * 0.9)
            # (matches OrdinaryDiffEqCore.PIController's `q11 / (q2 * gamma)` division without `@fastmath`).
            inv_qmax = success_iter == 0 ? 1e-4 : 0.1
            q = if iszero(err)
                inv_qmax
            else
                q11 = _ballooning_fastpower(err, 0.17, pair_mode)
                q2 = _ballooning_fastpower(qold, 0.04, pair_mode)
                max(inv_qmax, min(5.0, q11 / (q2 * 0.9)))
            end
            qold = max(err, 1e-4)
            success_iter += 1
            dt = h / q
            abs(dt) < dtmin_eff && return (false, SVector(NaN, NaN))
            abs(dt) > t_span && (dt = dir * t_span)
        else
            # Rejected step: `step_reject_controller!`.
            q11 = _ballooning_fastpower(err, 0.17, pair_mode)
            dt = h / min(5.0, q11 / 0.9)
            abs(dt) < dtmin_eff && return (false, SVector(NaN, NaN))
            abs(dt) > t_span && (dt = dir * t_span)
        end
    end

    return (false, SVector(NaN, NaN))
end



"""
    compute_ballooning_ode(solution, parameters, poloidal_angle) -> SVector{2,Float64}

Reference out-of-place RHS of the ideal marginal ballooning equation `d/dθ(f·dy/dθ) = g·y`,
delegating directly to `_ballooning_rhs` so `OrdinaryDiffEq.DP5()` parity checks share one
single physics formula.

## Arguments

  - `solution`: State `[y₁, y₂]` as an `SVector{2}` (or 2-element vector).
  - `parameters`: NamedTuple `(itp, coeffs, theta_min, theta_period, hint)`.
  - `poloidal_angle`: Extended poloidal angle θ.
"""
function compute_ballooning_ode(solution, parameters, poloidal_angle)
    return _ballooning_rhs(
        SVector{2,Float64}(solution[1], solution[2]),
        parameters.itp,
        parameters.coeffs,
        parameters.theta_min,
        parameters.theta_period,
        parameters.hint,
        Float64(poloidal_angle)
    )
end
