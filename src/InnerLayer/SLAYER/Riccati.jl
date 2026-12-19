# Riccati.jl
#
# Inner-layer Δ from the Fitzpatrick two-fluid drift-MHD layer Riccati ODE (Fitzpatrick, Tearing Mode Dynamics in
# Tokamak Plasmas, IOP 2023; Park 2022, Phys. Plasmas 29, 072506; Burgess et al. 2026) for the pressureless tearing
# channel (no parallel flow, pe = 0), keeping the full C(p) form in every regime.
#
# The layer is evaluated at Fitzpatrick's normalized eigenvalue ĝ = (γ − iω)·τ_k: `solve_inner` takes the
# growth rate s = γ − iω (ĝ = s·τ_k) and `layer_response` the dispersion scans' Q = (ω + iγ)·τ_k (ĝ = −i·Q).
# Only the `tearing` channel of the returned `InnerLayerResponse` is populated; the interchange channel is zero.

using OrdinaryDiffEqTsit5: ODEFunction, ODEProblem, solve, ReturnCode

# ---------------------------------------------------------------------
# Self-contained zero-allocation scalar ComplexF64 adaptive Rodas5P
# (Steinebach 2023, BIT Numer. Math. 63, 27: 8-stage 5(4) L-stable).
# Shared by `_slayer_delta` and `riccati_del_s` when `solver === nothing`.
# ---------------------------------------------------------------------

const _RODAS5P_GAMMA = 0.21193756319429014
const _RODAS5P_A = (
    (),
    (3.0,),
    (2.849394379747939, 0.45842242204463923),
    (-6.954028509809101, 2.489845061869568, -10.358996098473584),
    (2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641),
    (-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946),
    (-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0),
    (-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 1.0)
)
const _RODAS5P_B = (-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 1.0, 1.0)
const _RODAS5P_C = (
    (),
    (-14.155112264123755,),
    (-17.97296035885952, -2.859693295451294),
    (147.12150275711716, -1.41221402718213, 71.68940251302358),
    (165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306),
    (24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125, -0.6610691825249471),
    (30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783, -19.097331116725623, -28.087943162872662),
    (37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047, -40.06618937091002, -54.66780262877968, -9.48861652309627)
)
const _RODAS5P_TC = (0.0, 0.6358126895828704, 0.4095798393397535, 0.9769306725060716, 0.4288403609558664, 1.0, 1.0, 1.0)
const _RODAS5P_D = (0.21193756319429014, -0.42387512638858027, -0.3384627126235924, 1.8046452872882734, 2.325825639765069, 0.0, 0.0, 0.0)

const _RODAS5P_BETA1 = 0.14
const _RODAS5P_BETA2 = 0.08
const _RODAS5P_CTRL_GAMMA = 0.9
const _RODAS5P_INV_QMIN = 5.0
const _RODAS5P_INV_QMAX = 0.1
const _RODAS5P_INV_QMAX_FIRST = 1e-4
const _RODAS5P_QSTEADY_MIN = 1.0
const _RODAS5P_QSTEADY_MAX = 1.2
const _RODAS5P_QOLDINIT = 1e-4
const _RODAS5P_FD_STEP = sqrt(eps(Float64))

# Probe whether the active CPU target contracts `muladd` to hardware FMA.
@noinline _rodas5p_probe_muladd(a::Float64, b::Float64, c::Float64)::Float64 = muladd(a, b, c)
@inline function _rodas5p_use_fma()::Bool
    a = Base.inferencebarrier(1.0 + 2.0^-52)::Float64
    return _rodas5p_probe_muladd(a, a, -(1.0 + 2.0^-51)) != 0.0
end

@inline _rodas5p_rmuladd(::Val{true}, a::Float64, b::Float64, c::Float64)::Float64 = fma(a, b, c)
@inline _rodas5p_rmuladd(::Val{false}, a::Float64, b::Float64, c::Float64)::Float64 = a * b + c

@inline _rodas5p_cmuladd(use_fma::Val, a::Float64, b::ComplexF64, c::ComplexF64)::ComplexF64 =
    ComplexF64(_rodas5p_rmuladd(use_fma, a, real(b), real(c)), _rodas5p_rmuladd(use_fma, a, imag(b), imag(c)))

# Matches DiffEqBase.ODE_DEFAULT_NORM for ComplexF64 scalars.
@inline _rodas5p_norm(z::ComplexF64)::Float64 = @fastmath abs(z)

# Julia 1.11's scalar SciML stage and solution updates round the first product
# separately. The remaining terms match OrdinaryDiffEq's @muladd contraction.
@inline function _rodas5p_first_accum(use_fma::Val, a::Float64, b::ComplexF64, c::ComplexF64)::ComplexF64
    @static if VERSION < v"1.12"
        return c + a * b
    else
        return _rodas5p_cmuladd(use_fma, a, b, c)
    end
end

@inline function _rodas5p_fastpower(x::Float64, y::Float64)::Float64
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

@inline function _rodas5p_initdt(
    use_fma::Val, f::F, u0::ComplexF64, p::P, t0::Float64, tf::Float64,
    reltol::Float64, abstol::Float64, dtmin::Float64
)::Float64 where {F,P}
    tdir = tf > t0 ? 1.0 : -1.0
    dtmax = abs(tf - t0)
    dtmin_eff = nextfloat(max(dtmin, eps(t0)))
    smalldt = max(dtmin_eff, 1e-6)
    sk = _rodas5p_rmuladd(use_fma, _rodas5p_norm(u0), reltol, abstol)
    d0 = _rodas5p_norm(u0 / sk)
    f0 = ComplexF64(f(u0, p, t0))
    isfinite(f0) || return NaN
    d1 = _rodas5p_norm(f0 / sk)
    dt0 = (d0 < 1e-5 || d1 < 1e-5) ? smalldt : (d0 / d1) / 100
    dt0 = min(dt0, dtmax)
    dt0_tdir = tdir * dt0
    u1 = _rodas5p_cmuladd(use_fma, dt0_tdir, f0, u0)
    f1 = ComplexF64(f(u1, p, t0 + dt0_tdir))
    isfinite(f1) || return max(dtmin_eff, dt0)
    f0 == f1 && return max(dtmin_eff, min(100 * dt0, dtmax))
    d2 = _rodas5p_norm((f1 - f0) / sk) / dt0
    max_d = max(d1, d2)
    dt1 = max_d <= 1e-15 ? max(smalldt, dt0 * 1e-3) : 10^(-(2 + log10(max_d)) / 5)
    return max(dtmin_eff, min(100 * dt0, dt1, dtmax))
end

"""
    _rodas5p_scalar_solve(f, jac, u0, t0, tf, p; reltol, abstol, maxiters=50_000, dt=nothing, dtmin=0.0) -> (u_end, retcode)

Integrate a scalar `ComplexF64` stiff ODE from `t0` to `tf` (forward or backward) using
Steinebach's 8-stage L-stable `Rodas5P` tableau with analytic Jacobian `jac` and PI step control.
Returns `(u_end, :Success)` on completion or `(NaN + NaN*im, retcode)` on failure.
"""
function _rodas5p_scalar_solve(
    f::F, jac::J, u0::ComplexF64, t0::Float64, tf::Float64, p::P;
    reltol::Float64, abstol::Float64, maxiters::Int=50_000,
    dt::Union{Nothing,Float64}=nothing, dtmin::Float64=0.0
)::Tuple{ComplexF64,Symbol} where {F,J,P}
    if _rodas5p_use_fma()
        return _rodas5p_scalar_solve_impl(Val(true), f, jac, u0, t0, tf, p, reltol, abstol, maxiters, dt, dtmin)
    else
        return _rodas5p_scalar_solve_impl(Val(false), f, jac, u0, t0, tf, p, reltol, abstol, maxiters, dt, dtmin)
    end
end

function _rodas5p_scalar_solve_impl(
    use_fma::Val, f::F, jac::J, u0::ComplexF64, t0::Float64, tf::Float64, p::P,
    reltol::Float64, abstol::Float64, maxiters::Int,
    dt::Union{Nothing,Float64}, dtmin::Float64
)::Tuple{ComplexF64,Symbol} where {F,J,P}
    isfinite(u0) || return (ComplexF64(NaN, NaN), :Unstable)
    (isfinite(t0) && isfinite(tf)) || return (ComplexF64(NaN, NaN), :DtNaN)
    if !isfinite(reltol) || !isfinite(abstol) || reltol < 0.0 || abstol < 0.0 || (reltol == 0.0 && abstol == 0.0)
        return (ComplexF64(NaN, NaN), :DtNaN)
    end
    t0 == tf && return (u0, :Success)

    tdir = tf > t0 ? 1.0 : -1.0
    dtmax = abs(tf - t0)
    cur_dt = if dt === nothing
        init_mag = _rodas5p_initdt(use_fma, f, u0, p, t0, tf, reltol, abstol, dtmin)
        isfinite(init_mag) || return (ComplexF64(NaN, NaN), isnan(init_mag) ? :Unstable : :DtNaN)
        init_mag > 0.0 || return (ComplexF64(NaN, NaN), :DtLessThanMin)
        tdir * init_mag
    else
        isfinite(dt) || return (ComplexF64(NaN, NaN), :DtNaN)
        (dt * tdir > 0.0) || return (ComplexF64(NaN, NaN), :DtLessThanMin)
        dt
    end

    t = t0
    u = u0
    qold = _RODAS5P_QOLDINIT
    iter = 0
    success_iter = 0
    accept_step = true

    while tdir * (tf - t) > 0.0
        iter += 1
        isfinite(cur_dt) || return (ComplexF64(NaN, NaN), :DtNaN)
        iter > maxiters && return (ComplexF64(NaN, NaN), :MaxIters)

        h_mag = clamp(abs(cur_dt), max(eps(t), dtmin), dtmax)
        distance = tdir * (tf - t)
        tstop_tol = 100.0 * eps(max(abs(t), abs(tf)))
        dtpropose = tdir * h_mag
        next_step_tstop = !(h_mag + tstop_tol < distance)
        h = next_step_tstop ? (tf - t) : dtpropose
        h_step_mag = abs(h)

        if dtmin > 0.0 && h_step_mag <= dtmin && (!accept_step || distance > h_step_mag)
            return (ComplexF64(NaN, NaN), :DtLessThanMin)
        elseif !accept_step && h_step_mag <= eps(t)
            return (ComplexF64(NaN, NaN), :DtLessThanMin)
        end
        if next_step_tstop && h_step_mag < eps(abs(t))
            return (u, :Success)
        end

        t_end = next_step_tstop ? tf : t + h
        du1 = ComplexF64(f(u, p, t))
        isfinite(du1) || return (ComplexF64(NaN, NaN), :Unstable)
        W = ComplexF64(jac(u, p, t)) - inv(h * _RODAS5P_GAMMA)
        if !isfinite(W) || iszero(W)
            accept_step = false
            cur_dt = tdir * (h_step_mag * 0.2)
            continue
        end

        et = max(_RODAS5P_FD_STEP * abs(t), _RODAS5P_FD_STEP)
        dT = (ComplexF64(f(u, p, t + et)) - du1) / et
        if !isfinite(dT)
            dT = (ComplexF64(f(u, p, t - et)) - du1) / (-et)
        end
        if !isfinite(dT)
            accept_step = false
            cur_dt = tdir * (h_step_mag * 0.2)
            continue
        end

        # Dispatch explicit `fma` on FMA targets (preventing cross-stage contraction) and unfused
        # arithmetic on non-FMA targets (e.g. -Cgeneric) to match OrdinaryDiffEq's `@muladd`.
        A = _RODAS5P_A
        C = _RODAS5P_C
        B = _RODAS5P_B
        TC = _RODAS5P_TC
        D = _RODAS5P_D

        k1 = W \ -_rodas5p_cmuladd(use_fma, h * D[1], dT, du1)

        u2 = _rodas5p_first_accum(use_fma, A[2][1], k1, u)
        du2 = ComplexF64(f(u2, p, _rodas5p_rmuladd(use_fma, TC[2], h, t)))
        lt2 = _rodas5p_cmuladd(use_fma, C[2][1] / h, k1, zero(ComplexF64))
        k2 = W \ -_rodas5p_cmuladd(use_fma, h * D[2], dT, du2 + lt2)

        u3 = _rodas5p_cmuladd(use_fma, A[3][2], k2, _rodas5p_first_accum(use_fma, A[3][1], k1, u))
        du3 = ComplexF64(f(u3, p, _rodas5p_rmuladd(use_fma, TC[3], h, t)))
        lt3 = _rodas5p_cmuladd(use_fma, C[3][2] / h, k2, _rodas5p_cmuladd(use_fma, C[3][1] / h, k1, zero(ComplexF64)))
        k3 = W \ -_rodas5p_cmuladd(use_fma, h * D[3], dT, du3 + lt3)

        u4 = _rodas5p_cmuladd(use_fma, A[4][3], k3, _rodas5p_cmuladd(use_fma, A[4][2], k2, _rodas5p_first_accum(use_fma, A[4][1], k1, u)))
        du4 = ComplexF64(f(u4, p, _rodas5p_rmuladd(use_fma, TC[4], h, t)))
        lt4 = _rodas5p_cmuladd(use_fma, C[4][3] / h, k3, _rodas5p_cmuladd(use_fma, C[4][2] / h, k2, _rodas5p_cmuladd(use_fma, C[4][1] / h, k1, zero(ComplexF64))))
        k4 = W \ -_rodas5p_cmuladd(use_fma, h * D[4], dT, du4 + lt4)

        u5 = _rodas5p_cmuladd(use_fma, A[5][4], k4, _rodas5p_cmuladd(use_fma, A[5][3], k3, _rodas5p_cmuladd(use_fma, A[5][2], k2, _rodas5p_first_accum(use_fma, A[5][1], k1, u))))
        du5 = ComplexF64(f(u5, p, _rodas5p_rmuladd(use_fma, TC[5], h, t)))
        lt5 = _rodas5p_cmuladd(use_fma, C[5][2] / h, k2, _rodas5p_cmuladd(use_fma, C[5][1] / h, k1, zero(ComplexF64)))
        lt5 = _rodas5p_cmuladd(use_fma, C[5][4] / h, k4, _rodas5p_cmuladd(use_fma, C[5][3] / h, k3, lt5))
        k5 = W \ -_rodas5p_cmuladd(use_fma, h * D[5], dT, du5 + lt5)

        u6 = _rodas5p_cmuladd(use_fma, A[6][3], k3, _rodas5p_cmuladd(use_fma, A[6][2], k2, _rodas5p_first_accum(use_fma, A[6][1], k1, u)))
        u6 = _rodas5p_cmuladd(use_fma, A[6][5], k5, _rodas5p_cmuladd(use_fma, A[6][4], k4, u6))
        du6 = ComplexF64(f(u6, p, _rodas5p_rmuladd(use_fma, TC[6], h, t)))
        lt6 = _rodas5p_cmuladd(use_fma, C[6][3] / h, k3, _rodas5p_cmuladd(use_fma, C[6][2] / h, k2, _rodas5p_cmuladd(use_fma, C[6][1] / h, k1, zero(ComplexF64))))
        lt6 = _rodas5p_cmuladd(use_fma, C[6][5] / h, k5, _rodas5p_cmuladd(use_fma, C[6][4] / h, k4, lt6))
        k6 = W \ -(du6 + lt6)

        u7 = _rodas5p_cmuladd(use_fma, A[7][3], k3, _rodas5p_cmuladd(use_fma, A[7][2], k2, _rodas5p_first_accum(use_fma, A[7][1], k1, u)))
        u7 = _rodas5p_cmuladd(use_fma, A[7][6], k6, _rodas5p_cmuladd(use_fma, A[7][5], k5, _rodas5p_cmuladd(use_fma, A[7][4], k4, u7)))
        du7 = ComplexF64(f(u7, p, _rodas5p_rmuladd(use_fma, TC[7], h, t)))
        lt7 = _rodas5p_cmuladd(use_fma, C[7][3] / h, k3, _rodas5p_cmuladd(use_fma, C[7][2] / h, k2, _rodas5p_cmuladd(use_fma, C[7][1] / h, k1, zero(ComplexF64))))
        lt7 = _rodas5p_cmuladd(use_fma, C[7][6] / h, k6, _rodas5p_cmuladd(use_fma, C[7][5] / h, k5, _rodas5p_cmuladd(use_fma, C[7][4] / h, k4, lt7)))
        k7 = W \ -(du7 + lt7)

        u8 = _rodas5p_cmuladd(use_fma, A[8][4], k4, _rodas5p_cmuladd(use_fma, A[8][3], k3, _rodas5p_cmuladd(use_fma, A[8][2], k2, _rodas5p_first_accum(use_fma, A[8][1], k1, u))))
        u8 = _rodas5p_cmuladd(use_fma, A[8][7], k7, _rodas5p_cmuladd(use_fma, A[8][6], k6, _rodas5p_cmuladd(use_fma, A[8][5], k5, u8)))
        du8 = ComplexF64(f(u8, p, _rodas5p_rmuladd(use_fma, TC[8], h, t)))
        lt8 = _rodas5p_cmuladd(
            use_fma,
            C[8][4] / h,
            k4,
            _rodas5p_cmuladd(use_fma, C[8][3] / h, k3, _rodas5p_cmuladd(use_fma, C[8][2] / h, k2, _rodas5p_cmuladd(use_fma, C[8][1] / h, k1, zero(ComplexF64))))
        )
        lt8 = _rodas5p_cmuladd(use_fma, C[8][7] / h, k7, _rodas5p_cmuladd(use_fma, C[8][6] / h, k6, _rodas5p_cmuladd(use_fma, C[8][5] / h, k5, lt8)))
        k8 = W \ -(du8 + lt8)

        u_new = _rodas5p_cmuladd(use_fma, B[4], k4, _rodas5p_cmuladd(use_fma, B[3], k3, _rodas5p_cmuladd(use_fma, B[2], k2, _rodas5p_first_accum(use_fma, B[1], k1, u))))
        u_new = _rodas5p_cmuladd(use_fma, B[8], k8, _rodas5p_cmuladd(use_fma, B[7], k7, _rodas5p_cmuladd(use_fma, B[6], k6, _rodas5p_cmuladd(use_fma, B[5], k5, u_new))))
        sc = _rodas5p_rmuladd(use_fma, max(_rodas5p_norm(u), _rodas5p_norm(u_new)), reltol, abstol)
        EEst = _rodas5p_norm(@fastmath k8 / sc)

        if !isfinite(u_new) || !isfinite(EEst)
            accept_step = false
            cur_dt = tdir * (h_step_mag * 0.2)
            continue
        end

        if EEst <= 1.0
            accept_step = true
            inv_qmax = success_iter == 0 ? _RODAS5P_INV_QMAX_FIRST : _RODAS5P_INV_QMAX
            q = if iszero(EEst)
                inv_qmax
            else
                q11 = _rodas5p_fastpower(EEst, _RODAS5P_BETA1)
                max(inv_qmax, min(_RODAS5P_INV_QMIN, q11 / (_rodas5p_fastpower(qold, _RODAS5P_BETA2) * _RODAS5P_CTRL_GAMMA)))
            end
            if _RODAS5P_QSTEADY_MIN <= q <= _RODAS5P_QSTEADY_MAX
                q = 1.0
            end
            qold = max(EEst, _RODAS5P_QOLDINIT)
            cur_dt = (next_step_tstop ? dtpropose : h) / q
            success_iter += 1
            t = t_end
            u = u_new
            next_step_tstop && break
        else
            accept_step = false
            q11 = _rodas5p_fastpower(EEst, _RODAS5P_BETA1)
            cur_dt = h / min(_RODAS5P_INV_QMIN, q11 / _RODAS5P_CTRL_GAMMA)
        end
    end

    return (u, :Success)
end

# ---------------------------------------------------------------------
# Coefficients of the two-fluid layer A, B, C terms (Fitzpatrick 2023).
# ---------------------------------------------------------------------

# x-independent constants of the Riccati ODE, built once per solve from (p, ĝ) and passed as the integrator `params`.
struct _RiccatiConsts
    g_minus_iQe::ComplexF64   # constant part of denom = g − iQe + x²
    A::ComplexF64             # g·(g − iQi)               — fB constant term
    B::ComplexF64             # (g − iQi)·(P_perp + P_tor) — fB · x² coefficient
    C::Float64                # P_perp · P_tor            — fB · x⁴ coefficient
    E::ComplexF64             # (g − iQi) · D² + P_perp   — fC · x² coefficient
    G::Float64                # P_tor · D² / iota_e       — fC · x⁴ coefficient
end

@inline function _build_riccati_consts(p::SLAYERParameters, g::ComplexF64)
    g_minus_iQe = g - im * p.Q_e
    g_minus_iQi = g - im * p.Q_i
    D2 = p.D_norm * p.D_norm
    return _RiccatiConsts(
        g_minus_iQe,
        g * g_minus_iQi,                                  # A
        g_minus_iQi * (p.P_perp + p.P_tor),               # B
        p.P_perp * p.P_tor,                               # C
        p.P_perp + g_minus_iQi * D2,                      # E
        p.P_tor * D2 / p.iota_e                          # G
    )
end

# Riccati RHS coefficients fA, fA', fB, fC at x.
@inline function _riccati_f_coeffs(c::_RiccatiConsts, x::Real)
    p2 = x * x
    p4 = p2 * p2
    denom = c.g_minus_iQe + p2

    fA = p2 / denom
    # (denom − 2p²)/denom, not the equal 1 − 2·fA: the identity drifts ~3e-3 relative near marginal stability.
    fA_prime = (denom - 2 * p2) / denom

    fB = c.A + c.B * p2 + c.C * p4
    fC = c.g_minus_iQe + c.E * p2 + c.G * p4

    return fA, fA_prime, fB, fC
end

# Scalar ODE right-hand side dW/dp; a scalar `ComplexF64` state keeps the integrator allocation-free.
@inline function _riccati_f_rhs(W::Number, consts::_RiccatiConsts, x::Real)
    fA, fA_prime, fB, fC = _riccati_f_coeffs(consts, x)
    return -(fA_prime / x) * W - W * W / x + (fB / (fA * fC)) * (x * x * x)
end

# Analytic 1×1 Jacobian of the Riccati RHS (only the W-dependent terms survive).
@inline function _riccati_f_jac(W::Number, consts::_RiccatiConsts, x::Real)
    p2 = x * x
    denom = consts.g_minus_iQe + p2
    fA_prime = (denom - 2 * p2) / denom
    return -(fA_prime / x) - 2 * W / x
end

# ---------------------------------------------------------------------
# Boundary-condition selection (large-p asymptotics, Fitzpatrick 2023): regime set by D_norm² vs iota_e·P_perp/P_tor^(2/3).
# ---------------------------------------------------------------------

# Returns (p_start, W_at_p_start, branch) where `branch ∈ (:large_D, :small_D)`.
function _riccati_f_initial(p::SLAYERParameters, g::ComplexF64;
    p_floor::Real=6.0)
    D2 = p.D_norm * p.D_norm
    Pperp_over_Ptor23 = p.P_perp / p.P_tor^(2 / 3)

    if D2 > p.iota_e * Pperp_over_Ptor23
        # Large-D_norm branch. In ((P_tor·D²)/(iota_e·P_tor·P_perp))^(1/4)
        # the P_tor factor cancels — written out for traceability.
        p_start = max(((p.P_tor * D2) / (p.iota_e * p.P_tor * p.P_perp))^0.25,
            p_floor)

        ak = -(g - im * p.Q_e)
        bk = (p.iota_e * p.P_perp * p.P_tor) / (p.P_tor * D2)
        ck = bk * (1 + (g - im * p.Q_i) * ((p.P_tor + p.P_perp) /
                                           (p.P_tor * p.P_perp))
                   -
                   (p.P_perp + (g - im * p.Q_i) * D2) *
                   (p.iota_e / (p.P_tor * D2)))
        sqrt_bk = sqrt(bk)
        xk = (ck - sqrt_bk * (1 - sqrt_bk * ak)) / (2 * sqrt_bk)

        W_bound = xk - sqrt_bk * p_start
        return p_start, W_bound, :large_D
    else
        # Small-D_norm branch.
        p_start = max(1.0 / p.P_tor^(1 / 6), p_floor)

        ak = -(g - im * p.Q_e)
        bk = ComplexF64(p.P_tor)        # promoted to ComplexF64 for sqrt below
        ck = im * (p.Q_e - p.Q_i) * (p.P_tor / p.P_perp) + (g - im * p.Q_i)
        sqrt_bk = sqrt(bk)
        xk = (ak * bk - ck) / (2 * sqrt_bk)

        W_bound = -1.0 + xk * p_start - sqrt_bk * p_start^3
        return p_start, W_bound, :small_D
    end
end

# ---------------------------------------------------------------------
# solve_inner dispatch for SLAYERModel{:fitzpatrick}.
# ---------------------------------------------------------------------

"""
    solve_inner(::SLAYERModel{:fitzpatrick}, p::SLAYERParameters, s::Number;
                pmin=1e-6, p_floor=6.0, reltol=1e-10, abstol=1e-10, maxiters=50_000,
                solver=nothing) -> InnerLayerResponse

Solve the Fitzpatrick SLAYER inner-layer Riccati ODE at the complex growth rate `s = γ − iω` in 1/s, in the
surface's E×B frame. The layer is evaluated at Fitzpatrick's normalized eigenvalue ĝ = s·τ_k (Fitzpatrick 2023:
γ = Re(ĝ)/τ_k, ω = −Im(ĝ)/τ_k), and the diamagnetic drifts enter as ĝ − i·Q_e and ĝ − i·Q_i, so the layer co-rotates
with the electron fluid at ω = ω_*e. Returns an `InnerLayerResponse` with `tearing = Δ` and `interchange = 0`: SLAYER's
pressureless layer produces only the tearing channel.

Integrates `dW/dp = -(fA'/p)·W − W²/p + (fB/(fA·fC))·p³` (Fitzpatrick 2023; Park 2022) from a large `p_start`
inward to `pmin` and returns `Δ = π / W'(pmin)`.

**Solver swaps:** tiny differences between ODE solvers change the outer AMR's cell flagging and hence the
classified root/pole inventory, so validate a new `solver` against `n_valid_roots` and `n_poles`, not just γ.

# Keyword arguments

  - `pmin`     -- inner-layer cutoff (default 1e-6)
  - `p_floor`  -- floor on `p_start` (default 6.0)
  - `reltol`,`abstol`,`maxiters` -- stiff-solver tolerance/iteration limits
  - `solver`   -- `nothing` (default) runs the built-in zero-allocation scalar `Rodas5P` stepper with analytic Jacobian;
    pass any SciML/OrdinaryDiffEq algorithm (e.g. `Tsit5()`) to delegate to `SciMLBase.solve`
"""
solve_inner(::SLAYERModel{:fitzpatrick}, p::SLAYERParameters, s::Number; kwargs...) = _slayer_delta(p, ComplexF64(s) * p.tauk; kwargs...)

# The dispersion scans run in the plane Q = (ω + iγ)·τ_k (Park et al. 2022), a −90° rotation of ĝ: ĝ = −i·Q.
layer_response(::SLAYERModel{:fitzpatrick}, p::SLAYERParameters, Q::Number; kwargs...) =
    _slayer_delta(p, ComplexF64(imag(Q), -real(Q)); kwargs...)

# Δ of the layer at the normalized eigenvalue ĝ.
function _slayer_delta(p::SLAYERParameters, g::ComplexF64;
    pmin::Real=1e-6,
    p_floor::Real=6.0,
    reltol::Real=1e-10,
    abstol::Real=1e-10,
    maxiters::Integer=50_000,
    solver=nothing)

    p_start, W_bound, _ = _riccati_f_initial(p, g; p_floor=p_floor)

    rhs_params = _build_riccati_consts(p, g)
    u0 = ComplexF64(W_bound)

    if solver === nothing
        W_end, retcode = _rodas5p_scalar_solve(
            _riccati_f_rhs, _riccati_f_jac, u0, Float64(p_start), Float64(pmin), rhs_params;
            reltol=Float64(reltol), abstol=Float64(abstol), maxiters=Int(maxiters)
        )
        if retcode !== :Success
            # NaN sentinel so the scan/AMR isfinite checks flag this cell; @debug since failures cluster near poles.
            @debug "SLAYER Riccati integration did not return Success" retcode
            return InnerLayerResponse(ComplexF64(NaN, NaN), zero(ComplexF64))
        end
    else
        # Explicit SciML algorithm requested by caller: route through SciMLBase.solve.
        f = ODEFunction{false}(_riccati_f_rhs; jac=_riccati_f_jac)
        prob = ODEProblem(f, u0, (p_start, pmin), rhs_params)
        sol = solve(prob, solver;
            reltol=reltol, abstol=abstol, maxiters=maxiters,
            save_everystep=false, dense=false)

        if sol.retcode != ReturnCode.Success
            @debug "SLAYER Riccati integration did not return Success" sol.retcode
            return InnerLayerResponse(ComplexF64(NaN, NaN), zero(ComplexF64))
        end
        W_end = sol.u[end]
    end

    # Δ = π / W'(pmin) from one RHS evaluation at the inner endpoint.
    dW_end = _riccati_f_rhs(W_end, rhs_params, pmin)
    Δ::ComplexF64 = π / dW_end

    # The pressureless layer has no interchange (Δ₊) channel.
    return InnerLayerResponse(Δ, zero(ComplexF64))
end
