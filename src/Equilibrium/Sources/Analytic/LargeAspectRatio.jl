"""
    LargeAspectRatioConfig(...)

A struct holding parameters for the Large Aspect Ratio (LAR) plasma equilibrium model.

## Fields:

  - `r0`: The major radius of the plasma [m].
  - `a`: The minor radius of the plasma [m].
  - `beta0`: The beta value on axis (normalized pressure).
  - `q0`: The safety factor on axis.
  - `qa`: Edge safety factor; not used by any current `sigma_type`.
  - `B0`: On-axis toroidal field in T (scales F and P).
  - `p_pres`: The exponent for the pressure profile, defined as `p00 * (1 - (r / a)^2)^p_pres`.
  - `p_sig`: The exponent that determines the shape of the current-related function profile.
  - `sigma_type`: The sigma profile, "default", "wesson" (`sigma0 * (1 - (r / a)^2)^p_sig`) or "hollow"
    (`sigma0 * (1 + hollow * (r / a)^2) * (1 - (r / a)^2)^p_sig`, reversed shear when `hollow` is large enough).
  - `hollow`: The off-axis current enhancement of the "hollow" sigma profile (unused by the other profiles).
  - `mtheta`: The number of grid points in the poloidal direction.
  - `ma`: The number of grid points in the radial direction.
  - `zeroth`: If set to true, it neglects the Shafranov shift
"""
@kwdef struct LargeAspectRatioConfig <: AnalyticEquilibriumConfig
    r0::Float64 = 10.0
    a::Float64 = 1.0
    beta0::Float64 = 1e-3
    q0::Float64 = 1.5
    qa::Float64 = 3.6        # Edge safety factor (legacy field; not consumed by current sigma_type options)
    B0::Float64 = 1.0        # On-axis toroidal field [T] (scales F and P)
    p_pres::Float64 = 2.0
    p_sig::Float64 = 1.0
    sigma_type::String = "default"
    hollow::Float64 = 0.0
    mtheta::Int = 128
    ma::Int = 128
    zeroth::Bool = false
end

"""
    lar_init_conditions(rmin, lar_input) -> (r, y)

Initializes the starting radius and state vector for solving the LAR ODE system.

## Arguments:

  - `rmin`: Normalized starting radius (as a fraction of `lar_a`).
  - `lar_input`: A `LargeAspectRatioConfig` object containing equilibrium parameters.

## Returns:

  - `r`: Physical radius corresponding to `rmin * lar_a`.
  - `y`: Initial state vector of length 5.
"""
function lar_init_conditions(rmin::Float64, lar_input::LargeAspectRatioConfig)
    lar_a = lar_input.a
    lar_r0 = lar_input.r0
    q0 = lar_input.q0

    # Keep rmin away from the r = 0 singularity of the LAR equations.
    if rmin < 1e-6
        @warn "Setting rmin to at least 1e-6 to avoid singularities in LAR equations."
        rmin_safe = 1e-6
    else
        rmin_safe = rmin
    end

    r = rmin_safe * lar_a
    y = zeros(5)

    y[1] = r^2 / (lar_r0 * q0)
    y[2] = 1.0
    y[3] = y[1] * lar_r0 / 2

    dy = zeros(5)
    lar_der(dy, r, y, lar_input)

    y[5] = dy[5] * r / 4

    q = r^2 * y[2] / (lar_r0 * y[1])
    y[4] = (q / r)^2 * y[5] / 2

    return r, y
end

# Current profile σ(x), x = r/a, with σ(0) = sigma0 for every `sigma_type`.
function _lar_sigma(x::Float64, sigma0::Float64, lar_input::LargeAspectRatioConfig)
    p_sig = lar_input.p_sig
    lar_input.sigma_type == "wesson" && return sigma0 * (1 - x^2)^p_sig
    lar_input.sigma_type == "hollow" && return sigma0 * (1 + lar_input.hollow * x^2) * (1 - x^2)^p_sig
    return sigma0 / (1 + x^(2 * p_sig))^(1 + 1 / p_sig)
end

"""
    lar_der(dy, r, y, lar_input)

Evaluates the spatial derivatives of the LAR (Large Aspect Ratio) equilibrium ODE system
at a given radius `r`, using the current state vector `y` and equilibrium parameters.

## Arguments:
- `dy`: A preallocated vector where the computed derivatives will be stored (in-place).
- `r`: The radial position at which the derivative is evaluated.
- `y`: The current state vector.
- `lar_input`: A `LargeAspectRatioConfig` object containing equilibrium shaping parameters.

## Returns:
- 0; the derivatives are written to `dy` in place.
"""

import StaticArrays: SMatrix

@inline function _lar_rhs(u::SVector{5,Float64}, lar_input::LargeAspectRatioConfig, r::Float64)::SVector{5,Float64}
    lar_a = lar_input.a
    lar_r0 = lar_input.r0
    q0 = lar_input.q0
    p00 = lar_input.beta0 / 2.0
    p_pres = lar_input.p_pres

    x = r / lar_a
    xfac = 1.0 - x * x
    pp = -2.0 * p_pres * p00 * x * xfac^(p_pres - 1.0)
    sigma0 = 2.0 / (q0 * lar_r0)
    sigma = _lar_sigma(x, sigma0, lar_input)

    # LAR equations have singularities at r=0; ensure we never evaluate there
    @assert r > 0.0 "LAR equations require r > 0 (called with r=$r)"

    u1, u2, _, _, u5 = u
    bsq = (u1 / r)^2 + u2^2
    q = r^2 * u2 / (lar_r0 * u1)

    dy1 = -pp / bsq * u1 + sigma * u2 * r
    dy2 = -pp / bsq * u2 - sigma * u1 / r
    dy3 = u1 * lar_r0 / r
    dy4 = (q / r)^2 * u5 / r
    dy5 = u2 * (r / q)^2 * (r / lar_r0) * (1.0 - 2.0 * (lar_r0 * q / u2)^2 * pp)
    return SVector{5,Float64}(dy1, dy2, dy3, dy4, dy5)
end

function lar_der(dy::Vector{Float64}, r::Float64, y::Vector{Float64}, lar_input::LargeAspectRatioConfig)
    u = SVector{5,Float64}(y[1], y[2], y[3], y[4], y[5])
    du = _lar_rhs(u, lar_input, r)
    @inbounds for i in 1:5
        dy[i] = du[i]
    end
    return 0
end

# ---------------------------------------------------------------------
# Self-contained 5-variable adaptive Rosenbrock23 (Shampine 2(3) W-method)
# ---------------------------------------------------------------------

const _R23_D = 1.0 / (2.0 + sqrt(2.0))
const _R23_C32 = 6.0 + sqrt(2.0)
const _R23_BETA1 = 7.0 / 20.0
const _R23_BETA2 = 2.0 / 10.0
const _R23_GAMMA = 0.9
const _R23_INV_QMIN = 5.0
const _R23_INV_QMAX = 0.1
const _R23_INV_QMAX_FIRST = 1e-4
const _R23_QSTEADY_MIN = 1.0
const _R23_QSTEADY_MAX = 1.2
const _R23_QOLDINIT = 1e-4
const _R23_FD_STEP = sqrt(eps(Float64))
const _R23_JAC_REUSE_GAMMA_TOL = 0.03

@inline _r23_rms(v::SVector{5,Float64}) = sqrt(sum(abs2, v) * 0.2)

@inline function _r23_fastpower(x::Float64, y::Float64)::Float64
    iszero(x) && return 0.0
    (isinf(x) && isinf(y)) && return Inf
    xf = Float32(x)
    ux1i = reinterpret(UInt32, xf)
    e = Int32((ux1i & 0x7F800000) >> 23)
    if iszero(ux1i & 0x00400000)
        ux2i = (ux1i & 0x007FFFFF) | 0x3f800000
        e -= Int32(0x7f)
    else
        ux2i = (ux1i & 0x007FFFFF) | 0x3f000000
        e -= Int32(0x7e)
    end
    signif = reinterpret(Float32, ux2i)
    quot = muladd(signif, 0.338953f0, 1.8596461f0) / (signif + 0.523692f0)
    fl2 = muladd(signif - 1.0f0, quot, e)
    return Float64(@fastmath exp2(Float32(y) * fl2))
end

@inline function _r23_fd_jac_tgrad(
    rhs::F, u::SVector{5,Float64}, f0::SVector{5,Float64}, p, t::Float64, tf::Float64
) where {F}
    # Forward finite-difference Jacobian matching AutoFiniteDiff (Val(:forward)).
    e1 = max(_R23_FD_STEP * abs(u[1]), _R23_FD_STEP)
    c1 = (rhs(SVector{5,Float64}(u[1] + e1, u[2], u[3], u[4], u[5]), p, t) - f0) / e1
    e2 = max(_R23_FD_STEP * abs(u[2]), _R23_FD_STEP)
    c2 = (rhs(SVector{5,Float64}(u[1], u[2] + e2, u[3], u[4], u[5]), p, t) - f0) / e2
    e3 = max(_R23_FD_STEP * abs(u[3]), _R23_FD_STEP)
    c3 = (rhs(SVector{5,Float64}(u[1], u[2], u[3] + e3, u[4], u[5]), p, t) - f0) / e3
    e4 = max(_R23_FD_STEP * abs(u[4]), _R23_FD_STEP)
    c4 = (rhs(SVector{5,Float64}(u[1], u[2], u[3], u[4] + e4, u[5]), p, t) - f0) / e4
    e5 = max(_R23_FD_STEP * abs(u[5]), _R23_FD_STEP)
    c5 = (rhs(SVector{5,Float64}(u[1], u[2], u[3], u[4], u[5] + e5), p, t) - f0) / e5
    J = hcat(c1, c2, c3, c4, c5)

    # Keep perturbed radius strictly within (0, tf] so (1 - (r/a)^2)^(p_pres - 1) never leaves its domain.
    et_mag = max(_R23_FD_STEP * abs(t), _R23_FD_STEP)
    et = (t + et_mag <= tf) ? et_mag : -et_mag
    dT = (rhs(u, p, t + et) - f0) / et
    return J, dT
end

function _r23_initdt(
    rhs::F, u0::SVector{5,Float64}, f0::SVector{5,Float64}, p,
    t0::Float64, tf::Float64, reltol::Float64, abstol::Float64, dtmin::Float64
)::Float64 where {F}
    dtmax = tf - t0
    dtmin_eff = nextfloat(max(dtmin, eps(t0)))
    smalldt = max(dtmin_eff, 1e-6)
    sk = abstol .+ abs.(u0) .* reltol
    d0 = _r23_rms(u0 ./ sk)
    d1 = _r23_rms(f0 ./ sk)
    dt0 = (d0 < 1e-5 || d1 < 1e-5) ? smalldt : (d0 / d1) / 100.0
    dt0 = min(dt0, dtmax)

    u1 = u0 + dt0 * f0
    f1 = rhs(u1, p, t0 + dt0)
    if !all(isfinite, f1)
        return max(dtmin_eff, dt0)
    end
    f1 == f0 && return max(dtmin_eff, min(100.0 * dt0, dtmax))
    d2 = _r23_rms((f1 - f0) ./ sk) / dt0
    max_d = max(d1, d2)
    dt1 = max_d <= 1e-15 ? max(smalldt, dt0 * 1e-3) : 10.0^(-(2.0 + log10(max_d)) / 2.0)
    return max(dtmin_eff, min(100.0 * dt0, dt1, dtmax))
end

"""
    _lar_rosenbrock23_solve(rhs, u0, tspan, p; reltol, abstol, dt=nothing, dtmin=0.0, maxiters=1_000_000)

Integrate a 5-variable ODE system forward across `tspan = (t0, tf)` using Shampine's L-stable
Rosenbrock-W 2(3) method with finite-difference Jacobians and PI step-size control, returning
`(; t, u, retcode)` compatible with [`check_equil_solve`](@ref).
"""
function _lar_rosenbrock23_solve(
    rhs::F,
    u0::SVector{5,Float64},
    tspan::Tuple{Float64,Float64},
    p;
    reltol::Float64,
    abstol::Float64,
    dt::Union{Nothing,Float64}=nothing,
    dtmin::Float64=0.0,
    maxiters::Int=1_000_000
) where {F}
    t0, tf = tspan
    ts = Float64[t0]
    us = SVector{5,Float64}[u0]

    if !all(isfinite, u0)
        return (; t=ts, u=us, retcode=ReturnCode.Unstable)
    end
    if !isfinite(reltol) || !isfinite(abstol) || reltol < 0.0 || abstol < 0.0 || (reltol == 0.0 && abstol == 0.0)
        return (; t=ts, u=us, retcode=ReturnCode.DtNaN)
    end
    if !isfinite(t0) || !isfinite(tf)
        return (; t=ts, u=us, retcode=ReturnCode.DtNaN)
    end
    if t0 >= tf
        return (; t=ts, u=us, retcode=ReturnCode.Success)
    end

    f0 = rhs(u0, p, t0)
    if !all(isfinite, f0)
        return (; t=ts, u=us, retcode=ReturnCode.Unstable)
    end

    dtmax = tf - t0
    cur_dt = if dt === nothing
        _r23_initdt(rhs, u0, f0, p, t0, tf, reltol, abstol, dtmin)
    else
        dt
    end
    if !isfinite(cur_dt) || cur_dt <= 0.0
        code = isnan(cur_dt) ? ReturnCode.DtNaN : ReturnCode.DtLessThanMin
        return (; t=ts, u=us, retcode=code)
    end

    I5 = SMatrix{5,5,Float64,25}(
        1, 0, 0, 0, 0,
        0, 1, 0, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 0, 1, 0,
        0, 0, 0, 0, 1
    )
    J = zero(SMatrix{5,5,Float64,25})
    dT = zero(SVector{5,Float64})
    last_dtγ = 0.0
    pending_dtγ = 0.0
    t = t0
    u = u0
    qold = _R23_QOLDINIT
    iter = 0
    success_iter = 0
    accept_step = true
    last_EEst = 0.0

    while t < tf
        iter += 1
        if !isfinite(cur_dt)
            return (; t=ts, u=us, retcode=ReturnCode.DtNaN)
        end
        if iter > maxiters
            return (; t=ts, u=us, retcode=ReturnCode.MaxIters)
        end

        cur_dt = min(dtmax, cur_dt)
        cur_dt = max(cur_dt, max(eps(t), dtmin))
        distance = tf - t
        tstop_tol = 100.0 * eps(max(abs(t), abs(tf)))
        dtpropose = cur_dt
        next_step_tstop = !(cur_dt + tstop_tol < distance)
        h = next_step_tstop ? distance : min(cur_dt, distance)

        if dtmin > 0.0 && h <= dtmin && (!accept_step || t + h < tf)
            return (; t=ts, u=us, retcode=ReturnCode.DtLessThanMin)
        elseif !accept_step && h <= eps(t)
            return (; t=ts, u=us, retcode=ReturnCode.DtLessThanMin)
        end
        if next_step_tstop && abs(h) < eps(abs(t))
            return (; t=ts, u=us, retcode=ReturnCode.Success)
        end

        dtγ = h * _R23_D
        neginvdtγ = -inv(dtγ)
        # Match OrdinaryDiffEqRosenbrock.Rosenbrock23 W-method Jacobian reuse policy.
        need_jac = (iter == 1) || !accept_step || iszero(last_dtγ) || last_EEst > 1.0 ||
                   abs(dtγ / last_dtγ - 1.0) > _R23_JAC_REUSE_GAMMA_TOL
        if need_jac
            J, dT = _r23_fd_jac_tgrad(rhs, u, f0, p, t, tf)
            if !all(isfinite, J) || !all(isfinite, dT)
                accept_step = false
                last_EEst = 2.0
                cur_dt = h * 0.2
                continue
            end
            pending_dtγ = dtγ
        end

        luW = lu(J + neginvdtγ * I5; check=false)
        if !issuccess(luW)
            accept_step = false
            last_EEst = 2.0
            cur_dt = h * 0.2
            continue
        end

        k1 = (luW \ (f0 + dtγ * dT)) * neginvdtγ
        t_mid = t + h / 2.0
        f1 = rhs(u + (h / 2.0) * k1, p, t_mid)
        # Match the two fused Rosenbrock23 updates before interpolation of the radial profiles.
        k2 = fma.(luW \ (f1 - k1), neginvdtγ, k1)
        u_new = fma.(h, k2, u)
        t_end = next_step_tstop ? tf : t + h
        f2 = rhs(u_new, p, t_end)
        k3 = (luW \ (f2 - _R23_C32 * (k2 - f1) - 2.0 * (k1 - f0) + h * dT)) * neginvdtγ
        err = (h / 6.0) * (k1 - 2.0 * k2 + k3)

        scale = abstol .+ reltol .* max.(abs.(u), abs.(u_new))
        EEst = _r23_rms(err ./ scale)

        if !all(isfinite, u_new) || !all(isfinite, f2) || !isfinite(EEst)
            accept_step = false
            last_EEst = 2.0
            cur_dt = h * 0.2
            continue
        end

        last_EEst = EEst
        if EEst <= 1.0
            accept_step = true
            inv_qmax = success_iter == 0 ? _R23_INV_QMAX_FIRST : _R23_INV_QMAX
            q = if iszero(EEst)
                inv_qmax
            else
                q11 = _r23_fastpower(EEst, _R23_BETA1)
                q_div = q11 / (_r23_fastpower(qold, _R23_BETA2) * _R23_GAMMA)
                max(inv_qmax, min(_R23_INV_QMIN, q_div))
            end
            if _R23_QSTEADY_MIN <= q <= _R23_QSTEADY_MAX
                q = 1.0
            end
            qold = max(EEst, _R23_QOLDINIT)
            dt_base = next_step_tstop ? dtpropose : h
            cur_dt = clamp(dt_base / q, max(eps(t_end), dtmin), dtmax)
            last_dtγ = pending_dtγ
            success_iter += 1
            t = t_end
            u = u_new
            f0 = f2
            push!(ts, t)
            push!(us, u)
            next_step_tstop && break
        else
            accept_step = false
            q11 = _r23_fastpower(EEst, _R23_BETA1)
            cur_dt = h / min(_R23_INV_QMIN, q11 / _R23_GAMMA)
        end
    end

    return (; t=ts, u=us, retcode=ReturnCode.Success)
end

"""
    lar_run(equil_input, lar_config) -> InverseRunInput

Solve the LAR radial ODE system for the profiles of `lar_config` and return the profiles and
Shafranov-shifted circular flux surfaces as inverse-solver input.
"""

function lar_run(equil_input::EquilibriumConfig, lar_config::LargeAspectRatioConfig)
    # The profile ODEs need a pressure exponent above 1.
    fields = (f => getfield(lar_config, f) for f in fieldnames(LargeAspectRatioConfig))
    lar_input = LargeAspectRatioConfig(; fields..., p_pres=max(lar_config.p_pres, 1.001))
    rmin = 1e-4
    lar_a = lar_input.a
    lar_r0 = lar_input.r0
    q0 = lar_input.q0
    beta0 = lar_input.beta0

    p00 = beta0 / 2.0

    sigma0 = 2.0 / (q0 * lar_r0)

    ma = lar_input.ma
    mtau = lar_input.mtheta

    r0, y0 = lar_init_conditions(rmin, lar_input)
    u0 = SVector{5,Float64}(y0[1], y0[2], y0[3], y0[4], y0[5])
    tspan = (r0, lar_a)
    rtol = Float64(equil_input.flux_surface_rtol)
    atol = Float64(equil_abstol(rtol))

    sol = _lar_rosenbrock23_solve(_lar_rhs, u0, tspan, lar_input; reltol=rtol, abstol=atol)
    check_equil_solve(sol, "large-aspect-ratio radial profiles")

    r_arr = sol.t
    u_arr = sol.u
    steps = length(r_arr)

    temp = zeros(steps, 9)
    for i in 1:steps
        r = r_arr[i]
        y = u_arr[i]
        x = r / lar_a
        xfac = 1 - x^2
        pval = p00 * xfac^lar_input.p_pres
        sigma = _lar_sigma(x, sigma0, lar_input)
        q = r^2 * y[2] / (lar_r0 * y[1])
        temp[i, 1] = r
        temp[i, 2] = y[1]
        temp[i, 3] = y[2]
        temp[i, 4] = y[3]
        temp[i, 5] = y[4]
        temp[i, 6] = y[5]
        temp[i, 7] = pval
        temp[i, 8] = sigma
        temp[i, 9] = q
    end

    xs_r = temp[:, 1]
    fs_r = temp[:, 2:9]
    spl = cubic_interp(xs_r, Series(fs_r); extrap=ExtendExtrap())
    spl_deriv = deriv1(spl)

    dr = lar_a / (ma + 1)
    r = 0.0
    psio = temp[end, 4]  # ψ_edge

    sq_xs = zeros(ma + 1)
    sq_fs = zeros(ma + 1, 3)
    r_nodes = zeros(ma + 1)
    rzphi_y_nodes = range(0.0, 1.0; length=mtau + 1)
    rzphi_fs_nodes = zeros(ma + 1, mtau + 1, 2)

    hint = Ref(1)
    for ia in 1:(ma+1)
        r += dr
        r_nodes[ia] = r
        f = spl(r; hint=hint)
        f1 = spl_deriv(r; hint=hint)
        dψdr = f1[3]

        # Fill spline data for sq_in
        sq_xs[ia] = f[3] / psio  # ψ / psio
        sq_fs[ia, 1] = lar_r0 * f[2]  # F = R0 * Bphi
        sq_fs[ia, 2] = f[6]  # P
        sq_fs[ia, 3] = f[8]  # q

        # Compute Shafranov shift and fill rzphi grid
        r2 = -(f[4] * r / f[8]) / dψdr
        if lar_input.zeroth
            r2 = 0.0
        end
        for itau in 1:(mtau+1)
            θ = 2π * (itau - 1) / mtau
            cosθ, sinθ = cos(θ), sin(θ)
            rfac = r + r2 * cosθ
            rzphi_fs_nodes[ia, itau, 1] = lar_r0 + rfac * cosθ
            rzphi_fs_nodes[ia, itau, 2] = rfac * sinθ
        end
    end

    sq_in = cubic_interp(sq_xs, Series(sq_fs); extrap=ExtendExtrap())
    # rz_in_xs is ψ_N (see InverseRunInput), not physical r; the two only coincide when lar_a ≈ 1.
    rz_in_xs = sq_xs
    rz_in_ys = collect(rzphi_y_nodes)

    @views rzphi_fs_nodes[:, end, :] .= rzphi_fs_nodes[:, 1, :]

    itp_2d_opts = (bc=(CubicFit(), PeriodicBC()), extrap=(ExtendExtrap(), WrapExtrap()))
    rz_in_R = cubic_interp((rz_in_xs, rz_in_ys), rzphi_fs_nodes[:, :, 1]; itp_2d_opts...)
    rz_in_Z = cubic_interp((rz_in_xs, rz_in_ys), rzphi_fs_nodes[:, :, 2]; itp_2d_opts...)

    # LAR equilibrium has midplane symmetry, so magnetic axis is at Z = 0.
    # Analytic: ingest=nothing — replay regenerates from the [LargeAspectRatio] deck section.
    return InverseRunInput(equil_input, sq_in, rz_in_xs, rz_in_ys, rz_in_R, rz_in_Z, lar_r0, 0.0, psio, nothing)
end
