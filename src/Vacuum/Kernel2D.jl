"""
    GaussLegendreRule{N,T}

Allocation-free Gauss–Legendre nodes/weights on the canonical interval [-1, 1].
Stored as `SVector`s so tight loops can index them efficiently.
"""
struct GaussLegendreRule{N,T}
    x::SVector{N,T}
    w::SVector{N,T}
end

@inline function gausslegendre_rule(::Val{N}) where {N}
    x, w = gausslegendre(N) # canonical [-1, 1]
    return GaussLegendreRule{N,Float64}(
        SVector{N,Float64}(ntuple(i -> Float64(x[i]), N)),
        SVector{N,Float64}(ntuple(i -> Float64(w[i]), N))
    )
end

# Precomputed Gauss-Legendre rule
const GL8 = gausslegendre_rule(Val(8))

# Direct axisymmetric construction from coordinates (ν = 0).
PlasmaGeometry(x::Vector{Float64}, z::Vector{Float64}) =
    PlasmaGeometry(x, z, zeros(Float64, length(x)))

"""
    precompute_lagrange_stencils(gaussian_points)

Precompute 5-point Lagrange interpolation stencils for Gaussian quadrature points.

Returns a tuple `(left, right)` where each entry is a Vector of SVector{5,Float64}
containing the stencil weights for points on the left/right panel.
"""
function precompute_lagrange_stencils(gaussian_points::AbstractVector{<:Real})
    stencil_points = SVector(-2, -1, 0, 1, 2)
    npts = length(gaussian_points)
    left = Vector{SVector{5,Float64}}(undef, npts)
    right = Vector{SVector{5,Float64}}(undef, npts)

    for ig in 1:npts
        p_left = -1.0 + gaussian_points[ig]
        p_right = 1.0 + gaussian_points[ig]

        left[ig] = ntuple(5) do i
            xi = stencil_points[i]
            prod(j -> j == i ? 1.0 : (p_left - stencil_points[j]) / (xi - stencil_points[j]), 1:5)
        end |> SVector

        right[ig] = ntuple(5) do i
            xi = stencil_points[i]
            prod(j -> j == i ? 1.0 : (p_right - stencil_points[j]) / (xi - stencil_points[j]), 1:5)
        end |> SVector
    end

    return left, right
end

# Precomputed 5-point Lagrange stencils for the 8-point Gaussian nodes.
const GL8_LAGRANGE_STENCILS = precompute_lagrange_stencils(GL8.x)

# Pre-computed Gauss quadrature constants (_PN_TG02, _PN_WANUMR, _PN_AGAUS, _PN_BGAUS)
# and per-n sinh/cosh cache are defined in PnQuadCache.jl.

"""
    compute_2D_kernel_matrices!(grad_greenfunction, greenfunction, observer, source, n)

Compute kernels of integral equation for Laplace's equation in a torus.
**WARNING: This kernel only supports closed toroidal walls currently.
The residue calculation needs to be updated for open walls.**

# Arguments

  - `grad_greenfunction`: Gradient Green's function matrix (output)
  - `greenfunction`: Green's function matrix (output)
  - `observer`: Observer geometry struct (PlasmaGeometry or WallGeometry)
  - `source`: Source geometry struct (PlasmaGeometry or WallGeometry)
  - `n`: Toroidal mode number

# Returns

Modifies `grad_greenfunction` and `greenfunction` in place.
Note that greenfunction is zeroed only when the source is plasma;
grad_greenfunction is not zeroed since it fills a different block of the
(2 * mtheta, 2 * mtheta) depending on the source/observer.

# Notes

  - Uses Simpson's rule for integration away from singular points
  - Uses Gaussian quadrature near singular points for improved accuracy
  - Implements analytical singularity removal [Chance Phys. Plasmas 1997 2161]
"""
function compute_2D_kernel_matrices!(
    grad_greenfunction::AbstractMatrix{Float64},
    greenfunction::AbstractMatrix{Float64},
    observer::Union{PlasmaGeometry,WallGeometry},
    source::Union{PlasmaGeometry,WallGeometry},
    n::Int;
    threaded::Bool=true
)

    mtheta = length(observer.x)
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    # Take a view of the corresponding block of the grad_greenfunction
    col_index = (source isa PlasmaGeometry ? 1 : 2)
    row_index = (observer isa PlasmaGeometry ? 1 : 2)
    grad_greenfunction_block = view(
        grad_greenfunction,
        ((row_index-1)*mtheta+1):(row_index*mtheta),
        ((col_index-1)*mtheta+1):(col_index*mtheta)
    )

    # 𝒢ⁿ only needed for plasma as source term (RHS of eqs. 26/27 in Chance 1997)
    populate_greenfunction = source isa PlasmaGeometry
    populate_greenfunction && fill!(greenfunction, 0.0)

    # S₁ᵢ logarithmic correction factors [Chance Phys. Plasmas 1997 2161 eq. 78]
    log_correction_0 = 16.0 * dtheta * (log(2 * dtheta) - 68.0 / 15.0) / 15.0
    log_correction_1 = 128.0 * dtheta * (log(2 * dtheta) - 8.0 / 15.0) / 45.0
    log_correction_2 = 4.0 * dtheta * (7.0 * log(2 * dtheta) - 11.0 / 15.0) / 45.0
    log_correction_array = SVector(log_correction_2, log_correction_1, log_correction_0, log_correction_1, log_correction_2)

    # Precompute the n-dependent prefactor 2√π·Γ(1/2-n) [Chance Phys. Plasmas 1997 2161 eq. 40]
    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    # Set up periodic splines used for off-grid Gaussian quadrature points
    spline_x = cubic_interp(theta_grid, source.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_z = cubic_interp(theta_grid, source.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_x = deriv1(spline_x)
    d1_spline_z = deriv1(spline_z)

    # Precompute 5-point Lagrange stencils for the 8-point Gaussian nodes.
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    # Source derivatives on the grid for the Simpson sum; the off-grid Gaussian points use the splines directly
    dx_dtheta_grid = Vector{Float64}(undef, mtheta)
    dz_dtheta_grid = Vector{Float64}(undef, mtheta)
    d1_spline_x(dx_dtheta_grid, theta_grid)
    d1_spline_z(dz_dtheta_grid, theta_grid)

    x_obs_all, z_obs_all = observer.x, observer.z
    x_src_all, z_src_all = source.x, source.z
    self_block = observer === source
    use_threads = threaded && Threads.nthreads() > 1

    # Singular 8-point Gaussian quadrature on row j; rows are disjoint.
    @inline function singular_row!(j::Int)
        x_obs, z_obs, theta_obs = x_obs_all[j], z_obs_all[j], theta_grid[j]
        sing_idx = (
            mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
            mod1(j + 1, mtheta), mod1(j + 2, mtheta)
        )
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_x(theta_gauss0)
                dx_dtheta_gauss = d1_spline_x(theta_gauss0)
                z_gauss = spline_z(theta_gauss0)
                dz_dtheta_gauss = d1_spline_z(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_dtheta_gauss, dz_dtheta_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta

                if populate_greenfunction
                    if observer isa PlasmaGeometry
                        G_n += log((theta_obs - theta_gauss)^2) / x_obs
                    end
                    @inbounds for stencil_idx in 1:5
                        greenfunction[j, sing_idx[stencil_idx]] += G_n * stencil[stencil_idx] * (wgauss * inv_2pi)
                    end
                end

                @inbounds for stencil_idx in 1:5
                    grad_greenfunction_block[j, sing_idx[stencil_idx]] += gradG_n * stencil[stencil_idx] * wgauss
                end
                grad_greenfunction_block[j, j] -= gradG_0 * wgauss
            end
        end

        if populate_greenfunction && observer isa PlasmaGeometry
            @inbounds for stencil_idx in 1:5
                greenfunction[j, sing_idx[stencil_idx]] -= log_correction_array[stencil_idx] * inv_2pi / x_obs
            end
        end
        return nothing
    end

    @inline function simpson_nonself_row!(j::Int)
        x_obs, z_obs = x_obs_all[j], z_obs_all[j]
        @inbounds for k in 1:(mtheta-3)
            isrc = mod1(j + 1 + k, mtheta)
            G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_src_all[isrc], z_src_all[isrc], dx_dtheta_grid[isrc], dz_dtheta_grid[isrc], n; gamma_prefactor, pn_cache)
            wsimpson = dtheta / 3 * ((k == 1 || k == mtheta - 3) ? 1 : (iseven(k) ? 4 : 2))
            populate_greenfunction && (greenfunction[j, isrc] += G_n * (wsimpson * inv_2pi))
            grad_greenfunction_block[j, isrc] += gradG_n * wsimpson
            grad_greenfunction_block[j, j] -= gradG_0 * wsimpson
        end
        return nothing
    end

    if !self_block
        # Each row owns its output, so the nonsingular and singular phases thread together.
        # Dynamic scheduling (no :static, no threadid()) remains safe when nested inside outer @threads.
        if use_threads
            Threads.@threads for j in 1:mtheta
                simpson_nonself_row!(j)
                singular_row!(j)
            end
        else
            for j in 1:mtheta
                simpson_nonself_row!(j)
                singular_row!(j)
            end
        end
    else
        # Phase 1: every unordered pair is evaluated once, producing both ordered contributions.
        # The diagonal depends on both directions, so accumulate into per-chunk buffers (indexed by
        # chunk ID, not threadid(), and using default :dynamic scheduling so nested @threads is safe).
        nt = use_threads ? min(Threads.nthreads(), mtheta) : 1
        diag_bufs = [zeros(Float64, mtheta) for _ in 1:nt]
        half = fld(mtheta, 2)
        maxd = iseven(mtheta) ? half - 1 : half

        @inline function self_pair!(j::Int, d::Int, diag::Vector{Float64})
            isrc = mod1(j + d, mtheta)
            k = d - 1
            krev = mtheta - d - 1
            w = dtheta / 3 * ((k == 1 || k == mtheta - 3) ? 1 : (iseven(k) ? 4 : 2))
            wrev = dtheta / 3 * ((krev == 1 || krev == mtheta - 3) ? 1 : (iseven(krev) ? 4 : 2))
            G_n, cn, c0, cn_rev, c0_rev = _green_self_pair(
                x_obs_all[j], z_obs_all[j], x_src_all[isrc], z_src_all[isrc],
                dx_dtheta_grid[isrc], dz_dtheta_grid[isrc], dx_dtheta_grid[j], dz_dtheta_grid[j],
                n, gamma_prefactor, pn_cache
            )
            if populate_greenfunction
                greenfunction[j, isrc] += G_n * (w * inv_2pi)
                greenfunction[isrc, j] += G_n * (wrev * inv_2pi)
            end
            grad_greenfunction_block[j, isrc] += cn * w
            grad_greenfunction_block[isrc, j] += cn_rev * wrev
            diag[j] -= c0 * w
            diag[isrc] -= c0_rev * wrev
            return nothing
        end

        if use_threads
            Threads.@threads for tid in 1:nt
                local diag_t = diag_bufs[tid]
                local j_start = fld((tid - 1) * mtheta, nt) + 1
                local j_end = fld(tid * mtheta, nt)
                for j in j_start:j_end
                    for d in 2:maxd
                        self_pair!(j, d, diag_t)
                    end
                end
            end
        else
            local diag_s = diag_bufs[1]
            for j in 1:mtheta
                for d in 2:maxd
                    self_pair!(j, d, diag_s)
                end
            end
        end

        # Antipodal pairs for even mtheta: one unordered pair covers both ordered cells.
        if iseven(mtheta) && half >= 2
            if use_threads
                nt_half = min(nt, half)
                Threads.@threads for tid in 1:nt_half
                    local diag_t = diag_bufs[tid]
                    local j_start = fld((tid - 1) * half, nt_half) + 1
                    local j_end = fld(tid * half, nt_half)
                    for j in j_start:j_end
                        self_pair!(j, half, diag_t)
                    end
                end
            else
                for j in 1:half
                    self_pair!(j, half, diag_bufs[1])
                end
            end
        end

        @inbounds for j in 1:mtheta
            diag_sum = 0.0
            for buf in diag_bufs
                diag_sum += buf[j]
            end
            grad_greenfunction_block[j, j] += diag_sum
        end

        # Phase 2: singular quadrature, one independent row per observer.
        if use_threads
            Threads.@threads for j in 1:mtheta
                singular_row!(j)
            end
        else
            for j in 1:mtheta
                singular_row!(j)
            end
        end
    end

    # Normals need to point outward from the vacuum region. With counter-clockwise θ the normal used in `green`
    # points into the enclosed region: out of the vacuum for the plasma but into it for the wall, so wall sources flip.
    if source isa WallGeometry
        grad_greenfunction_block .*= -1
    end

    # Add analytic singular integral (second type) to block diagonal [Chance Phys. Plasmas 1997 2161 Table I, eq. 69, 89]
    residue = (observer isa WallGeometry) ? 0.0 : (source isa PlasmaGeometry ? 2.0 : -2.0)
    @inbounds for i in 1:mtheta
        grad_greenfunction_block[i, i] += residue
    end
end

# Legendre functions of the first kind P^n_{-1/2} [Chance 1997 eqs. 47-50]

"""
    elliptic_integral_k(m1) -> Float64

Polynomial approximation of the complete elliptic integral of the first kind at parameter `1 - m1`.
Takes the complementary parameter `m1`, not the modulus k.
"""
function elliptic_integral_k(m1)

    (m1 < 0.0 || m1 > 1.0) && throw(DomainError(m1, "Input `m1` must be in the range (0, 1]."))
    log_m1 = log(m1)

    ak0 = 1.38629436112
    ak1 = 0.09666344259
    ak2 = 0.03590092383
    ak3 = 0.03742563713
    ak4 = 0.01451196212
    bk0 = 0.5
    bk1 = 0.12498593597
    bk2 = 0.06880248576
    bk3 = 0.03328355346
    bk4 = 0.00441787012

    p = @evalpoly(m1, ak0, ak1, ak2, ak3, ak4)
    q = @evalpoly(m1, bk0, bk1, bk2, bk3, bk4)

    ellipk = p - q * log_m1
    return ellipk
end


"""
    elliptic_integral_e(m1) -> Float64

Polynomial approximation of the complete elliptic integral of the second kind at parameter `1 - m1`.
Takes the complementary parameter `m1`, not the modulus k.
"""
function elliptic_integral_e(m1)

    (m1 < 0.0 || m1 > 1.0) && throw(DomainError(m1, "Input `x1` must be in the range (0, 1]."))
    log_x1 = log(m1)

    ae1 = 0.44325141463
    ae2 = 0.0626060122
    ae3 = 0.04757383546
    ae4 = 0.01736506451
    be1 = 0.2499836831
    be2 = 0.09200180037
    be3 = 0.04069697526
    be4 = 0.00526449639

    p = @evalpoly(m1, 1.0, ae1, ae2, ae3, ae4)
    q = @evalpoly(m1, 0.0, be1, be2, be3, be4)

    ellipe = p - q * log_x1
    return ellipe

end


# Chance 1997 eq.(49) (original)
function P0_minus_half(s)
    m1 = 2 / (s + 1)
    return 2 / π * sqrt(m1) * elliptic_integral_k(m1)
end

# Chance 1997 eq.(50) (original)
# The paper's eq. 50 has a typo: the exponent is -1/4, not +1/2
function P0_plus_half(s)
    m1 = (s + sqrt(s^2 - 1))^(-2)
    return 2 / π * m1^(-1 / 4) * elliptic_integral_e(m1) # This is correct
end


# Chance 1997 eq.(48) (original)
function P1_minus_half(s)
    return 0.5 / ((s^2 - 1)^0.5) * (P0_plus_half(s) - s * P0_minus_half(s))
end

"""
    Pn_minus_half_1997(s, n) -> Vector{Float64}

Legendre functions of the first kind P^n_{-1/2}(s) by upward recurrence (Chance 1997 eq. 47) from the
elliptic-integral base cases (eqs. 48-50, with the eq. 50 exponent typo corrected).

# Arguments

  - `s::Real`: Legendre function parameter (s > 1)
  - `n::Int`: Maximum order n (n ≥ 0)

# Returns

  - `P::Vector{Float64}`: Array of values P^0_{-1/2}(s) through P^{n+1}_{-1/2}(s)
"""
function Pn_minus_half_1997(s::Real, n::Int)
    P = Vector{Float64}(undef, n + 2)
    return Pn_minus_half_1997!(P, s, n)
end

function Pn_minus_half_1997!(P::AbstractVector{Float64}, s::Real, n::Int)
    P .= 0.0

    # n = 0
    P[1] = P0_minus_half(s)
    P[2] = P1_minus_half(s)
    if n == 0
        return P
    end

    # n ≥ 1: populate all intermediate orders P^0..P^{n+1}
    for i in 1:n
        # Chance 1997 eq.(47)
        P[i+2] = -2 * i * s / sqrt(s^2 - 1) * P[i+1] - (i - 0.5)^2 * P[i]
    end
    return P
end

@inline function _pn_pair_1997(s::Float64, n::Int)
    y = sqrt(s^2 - 1)
    p0 = P0_minus_half(s)
    p1 = P1_minus_half(s)
    n == 0 && return (p0, p1, p0, p1)
    pn = p0
    pp = p1
    for i in 1:n
        pm = pn
        pn = pp
        pp = -2 * i * s / y * pn - (i - 0.5)^2 * pm
    end
    return (p0, p1, pn, pp)
end

"""
    elliptic_integrals_bulirsch(m1; error=1e-8, maxit=10)

Complete elliptic integrals K and E at complementary parameter `m1` by Bulirsch's algorithm.
Port of Fortran `ek3`.

# Arguments

  - `m1::Float64`: Complementary parameter (1 - k²), where k is the elliptic modulus
  - `error::Float64`: Convergence tolerance (default 1e-8)
  - `maxit::Int`: Maximum iterations (default 10)

# Returns

  - `K::Float64`: Complete elliptic integral of the first kind K(m1)
  - `E::Float64`: Complete elliptic integral of the second kind E(m1)
  - `convergence::Float64`: Convergence metric
  - `iterations::Int`: Number of iterations performed

Precision is approximately `error²`. See Chance, J. Comput. Phys. 221 (2007) 330-348.
"""
function elliptic_integrals_bulirsch(m1::Float64; error::Float64=1e-8, maxit::Int=10)

    # Check valid input
    if m1 <= 0.0 || m1 > 1.0
        throw(DomainError(m1, "Input m1 must be in range (0, 1]"))
    end

    # Initialize for K and E calculation
    pp = 1.0
    aa = 1.0
    bb1 = 1.0      # for K
    bb2 = abs(m1)  # for E

    qcval = sqrt(abs(m1))
    aval0 = aa
    bval1 = bb1
    bval2 = bb2
    pval0 = pp

    eval = qcval
    emval = 1.0

    # Initialize based on pval0 > 0
    if pval0 > 0.0
        pval = sqrt(pval0)
        aval1 = aval0
        aval2 = aval0
        bval1 = bval1 / pval
        bval2 = bval2 / pval
    else
        fval = qcval * qcval
        tval = 1.0 - fval
        gval = 1.0 - pval0
        fval = fval - pval0
        qval1 = tval * (bval1 - aval0 * pval0)
        qval2 = tval * (bval2 - aval0 * pval0)

        pval = sqrt(fval / gval)
        aval1 = (aval0 - bval1) / gval
        aval2 = (aval0 - bval2) / gval
        bval1 = aval1 * pval - qval1 / (gval * gval * pval)
        bval2 = aval2 * pval - qval2 / (gval * gval * pval)
    end

    # Iterate until convergence
    kounter = 0
    sval = 0.0

    while kounter < maxit
        kounter += 1

        hval1 = aval1
        hval2 = aval2
        aval1 = aval1 + bval1 / pval
        aval2 = aval2 + bval2 / pval
        rval = eval / pval
        bval1 = bval1 + hval1 * rval
        bval1 = bval1 + bval1
        bval2 = bval2 + hval2 * rval
        bval2 = bval2 + bval2
        pval = rval + pval

        sval = emval
        emval = qcval + emval

        if abs(sval - qcval) <= sval * error
            break
        end

        qcval = sqrt(eval)
        qcval = qcval + qcval
        eval = qcval * emval
    end

    # Calculate convergence metric
    snorm = (sval != 0.0) ? sval * sval : 1.0
    convergence = (sval - qcval)^2 / snorm
    convergence = max(convergence, 1.0e-100)

    # Calculate final K and E values
    K = π / 2 * (bval1 + aval1 * emval) / (emval * (emval + pval))
    E = π / 2 * (bval2 + aval2 * emval) / (emval * (emval + pval))

    return K, E, convergence, kounter
end

# ── Chebyshev-minimax K/E approximation on m1 ∈ (0, 1] ──────────────────────
# Certified against 50-digit mpmath over m1 ∈ [1e-15, 1.0]: max relative errors
# K = 3.04e-16, E = 1.33e-15. The two branches use t = 4m1 - 1 and t = 4(1-m1) - 1,
# both in [-1, 1]; log(m1) supplies the endpoint singularity of K and E at m1 = 0.
const _EK_PK_LO = (
    1.4126425650163983, 0.028876927342018157, 0.002912281267787142, 0.000455710154702866,
    8.751988228730054e-5, 1.8914877084804682e-5, 4.41351868291305e-6, 1.0866471335949723e-6,
    2.783758616932732e-7, 7.35255334280095e-8, 1.9895149831527237e-8, 5.4872260559402055e-9,
    1.5390159477746117e-9, 4.4220623748881844e-10, 1.2728208054265487e-10, 3.279881432666331e-11,
    9.582282826277144e-12, 4.92567524005793e-12, 1.4728135967145132e-12,
)
const _EK_QK_LO = (
    0.5365910035746821, 0.04310965076855779, 0.007988074892759713, 0.0018384508381255377,
    0.00046759313866627647, 0.0001259673730575926, 3.5226583063117195e-5, 1.0112683754082124e-5,
    2.959994283792628e-6, 8.794716690133227e-7, 2.644180838486858e-7, 8.019006946311868e-8,
    2.4537852260596373e-8, 7.681324952915424e-9, 2.380958786533798e-9, 6.300847567618157e-10,
    1.965936354622785e-10, 1.1738081186176252e-10, 3.708042241442609e-11,
)
const _EK_PE_LO = (
    1.1147317556030956, 0.11913507630971892, 0.004937794546575264, 0.000625668176451532,
    0.00010959592320553377, 2.2506890040019087e-5, 5.084569902288187e-6, 1.224299027838302e-6,
    3.08584327378989e-7, 8.050213193862826e-8, 2.1572028387606563e-8, 5.903306256566378e-9,
    1.6450422308286347e-9, 4.700106705056821e-10, 1.3466584127834008e-10, 3.4622724268534196e-11,
    1.0079164741936146e-11, 5.147054480110218e-12, 1.535218956820211e-12,
)
const _EK_QE_LO = (
    0.06948327474083513, 0.07785128813897538, 0.010080078242294564, 0.0021237949788170322,
    0.0005190594055052412, 0.0001367003001557168, 3.7674168771428635e-5, 1.0705765047871704e-5,
    3.110158757280491e-6, 9.187794176109633e-7, 2.7497924084949775e-7, 8.308630310947556e-8,
    2.534632960538127e-8, 7.912665050097198e-9, 2.4473222220201808e-9, 6.471572100848597e-10,
    2.0156833035473887e-10, 1.1992557900759205e-10, 3.7839942175501645e-11,
)
const _EK_K_HI = (
    1.685750354812596, 0.13543296215332276, 0.02509527739941899, 0.0057756636470411874,
    0.0014689871693029676, 0.0003957381737897378, 0.00011066757456215963, 3.176993298990125e-5,
    9.299096296630702e-6, 2.7629417344126086e-6, 8.306939096953212e-7, 2.5192453311618886e-7,
    7.708793639676127e-8, 2.4131594041915065e-8, 7.480002632274648e-9, 1.979469642981832e-9,
    6.17617120910804e-10, 3.687626962173188e-10, 1.164915826491673e-10,
)
const _EK_E_HI = (
    1.4674622093394272, -0.1091440727365845, -0.006572222354183925, -0.0008964350561412915,
    -0.000161686045808984, -3.3718484922981827e-5, -7.68931728026259e-6, -1.8632198355508745e-6,
    -4.717556067396483e-7, -1.2348893422350222e-7, -3.3178853247159335e-8, -9.098786346474338e-9,
    -2.539906486970008e-9, -7.267763497870071e-10, -2.0848688139100096e-10,
    -5.3634693938429853e-11, -1.5628464928004162e-11, -7.994621770434732e-12,
    -2.3861017016512333e-12,
)

"""
    _elliptic_ke_fast(m1) -> (K, E)

Branchless complete elliptic integrals at complementary parameter `m1 = 1 - k²`, using the
Chebyshev-minimax coefficients above. Domain `(0, 1]`; about an order of magnitude faster than
the iterative Bulirsch algorithm and accurate to a few ulp. `elliptic_integrals_bulirsch` remains
available as the reference implementation.
"""
@inline function _elliptic_ke_fast(m1::Float64)::Tuple{Float64,Float64}
    !(0.0 < m1 <= 1.0) && throw(DomainError(m1, "Input m1 must be in range (0, 1]"))
    m1 == 1.0 && return (Float64(π / 2), Float64(π / 2))
    if m1 < 1e-15
        lm = -log(m1)
        c = lm + log(16.0)
        return (
            0.5 * c * (1.0 + 0.25 * m1) - 0.25 * m1,
            1.0 + 0.25 * m1 * (c - 1.0),
        )
    elseif m1 <= 0.5
        t = 4.0 * m1 - 1.0
        lm = -log(m1)
        return (
            evalpoly(t, _EK_PK_LO) + evalpoly(t, _EK_QK_LO) * lm,
            evalpoly(t, _EK_PE_LO) + evalpoly(t, _EK_QE_LO) * lm,
        )
    else
        t = 4.0 * (1.0 - m1) - 1.0
        return (evalpoly(t, _EK_K_HI), evalpoly(t, _EK_E_HI))
    end
end

"""
    Pn_minus_half_2007(s, n) -> Vector{Float64}

Legendre functions of the first kind P^n_{-1/2}(s) by the method of Chance, J. Comput. Phys. 221 (2007) 330-348:
Bulirsch elliptic integrals for the base cases, then Gaussian integration when `n * rhohat >= 0.1`
(`rhohat = 1/√(2yw)`) and upward recurrence otherwise. More accurate than `Pn_minus_half_1997` at large n.

# Arguments

  - `s::Real`: Legendre function parameter (s > 1)
  - `n::Int`: Maximum order n (n ≥ 0)

# Returns

  - `P::Vector{Float64}`: P^0_{-1/2}(s), P^1_{-1/2}(s), then P^n_{-1/2}(s) and P^{n+1}_{-1/2}(s) in the last two slots (rest zero)
"""
function Pn_minus_half_2007(s::Real, n::Int)
    P = Vector{Float64}(undef, n + 2)
    return Pn_minus_half_2007!(P, s, n; pn_cache=get_pn_quad_cache(n))
end

function Pn_minus_half_2007!(P::AbstractVector{Float64}, s::Real, n::Int; pn_cache::PnQuadEntry)
    p0, p1, pn, pnp1 = _pn_pair_2007(Float64(s), n, pn_cache)
    P .= 0.0
    P[1] = p0
    P[2] = p1
    n == 0 || (P[end-1] = pn; P[end] = pnp1)
    return P
end

@inline function _pn_pair_2007(s::Float64, n::Int, pn_cache::PnQuadEntry)
    # Constants
    pii = 2.0 / π

    # Preliminary computations
    xxq = s * s
    ysq = xxq - 1.0
    y = sqrt(ysq)
    w = s + y

    # rhohat parameter for determining integration method
    rhohatsq = 1.0 / (2.0 * y * w)
    rhohat = sqrt(rhohatsq)

    # Compute m1 = 1/w (complementary parameter for elliptic integrals)
    m1 = 1.0 / w
    m1sq = m1 * m1
    m1sqrt = sqrt(m1)      # m1^(1/4)
    m1sqrti = sqrt(w)      # m1^(-1/4)

    # Compute elliptic integrals with the certified branchless minimax approximation
    K, E = _elliptic_ke_fast(m1sq)

    # Base cases: P^0 and P^1
    pn = pii * m1sqrt * K
    pnp = pii * m1sqrti * E
    p0 = pn
    pp = (pnp - s * pn) / (2.0 * y)
    p1 = pp

    # Use Gaussian integration if n*rhohat >= 0.1
    if n * rhohat >= 0.1

        gint = 0.0
        gintp = 0.0

        sh2 = pn_cache.sh2
        shch = pn_cache.shch
        shp2 = pn_cache.shp2
        shchp = pn_cache.shchp
        @inbounds @simd for ig in 1:32
            # dnom² = s·sinh²(x) + sinh(x)·cosh(x), x = tg0²/(2n)
            # Half the denominator of [Chance JCP 2007 eq. A.18]; factor √2 absorbed in sqtwo prefactor
            dnom = sqrt(muladd(s, sh2[ig], shch[ig]))
            dnomp = sqrt(muladd(s, shp2[ig], shchp[ig]))

            wanumr = _PN_WANUMR[ig]
            gint = muladd(wanumr, inv(dnom), gint)
            gintp = muladd(wanumr, inv(dnomp), gintp)
        end

        gint *= _PN_BGAUS
        gintp *= _PN_BGAUS

        # pcoef = √((s-1)/(s+1)) is the only s-dependent factor; the n-only factors are cached in pn_cache (PnQuadCache.jl)
        pcoef = sqrt((s - 1.0) / (s + 1.0))
        pcoef_n = pcoef^n  # pcoef^(n+1) = pcoef_n · pcoef; reuse to avoid a second pow call

        pn = pcoef_n * gint * pn_cache.gauss_norm_n    # P^n_{-1/2}
        pnp1 = pcoef_n * pcoef * gintp * pn_cache.gauss_norm_np1  # P^{n+1}_{-1/2}
        # Preserve original P[end-1] = pn aliasing P[2] when n == 1 (avoids cancellation in elliptic P1 near s=1)
        n == 1 && (p1 = pn)

    else
        # Use upward recurrence for small n*rhohat < 0.1
        n == 0 && return (p0, p1, p0, p1)

        for i in 1:n
            ak02 = 0.5 - i
            pm = pn
            pn = pp
            pp = -2.0 * i * s * pn / y - ak02 * ak02 * pm
        end

        pnp1 = pp     # P^{n+1}_{-1/2}
    end

    return (p0, p1, pn, pnp1)
end

"""
    green(x_obs, z_obs, x_source, z_source, dx_dtheta, dz_dtheta, n; gamma_prefactor, pn_cache, uselegacygreenfunction=false)

Axisymmetric Green's function and its normal-derivative coupling terms, Chance 1997 eqs. 36-42.
Port of Fortran `green`.

# Arguments

  - `x_obs`: Observation point R-coordinate (Float64)
  - `z_obs`: Observation point Z-coordinate (Float64)
  - `x_source`: Source point R-coordinate (Float64)
  - `z_source`: Source point Z-coordinate (Float64)
  - `dx_dtheta`: Derivative ∂R'/∂θ at source point (Float64)
  - `dz_dtheta`: Derivative ∂Z'/∂θ at source point (Float64)
  - `n`: Toroidal mode number (Int)
  - `gamma_prefactor`: `2√π · Γ(1/2 - n)` (Chance 1997 eq. 40); tight-loop callers compute it once and pass it in.
  - `pn_cache`: `get_pn_quad_cache(n)`; takes a lock, so tight-loop callers look it up once and pass it in.
  - `uselegacygreenfunction::Bool`: Flag to use the 1997 version of the Legendre function (default false, uses 2007 version)

# Returns

  - `G_n`: 2π𝒢ⁿ(θ,θ′) — Green's function value
  - `coupling_n`: 𝒥 ∇'𝒢ⁿ∇'ℒ — Coupling term for mode n
  - `coupling_0`: 1/(2π) 𝒥 ∇'𝒢⁰∇'ℒ — Coupling term for mode 0
"""
@inline function green(
    x_obs::Float64,
    z_obs::Float64,
    x_source::Float64,
    z_source::Float64,
    dx_dtheta::Float64,
    dz_dtheta::Float64,
    n::Int;
    gamma_prefactor::Float64=2 * sqrt(π) * gamma(0.5 - n),
    pn_cache::PnQuadEntry,
    uselegacygreenfunction::Bool=false
)
    x_obs2 = x_obs^2
    x_source2 = x_source^2
    x_minus2 = (x_obs - x_source)^2
    x_multiple = x_obs * x_source
    ζ = z_obs - z_source
    ζ2 = ζ^2

    ρ2 = x_minus2 + ζ2

    # Distance parameter ℛ [Chance Phys. Plasmas 1997 2161 eq. 41]
    R4 = ρ2 * (ρ2 + 4 * x_multiple)
    R2 = sqrt(R4)
    R = sqrt(R2)
    R5 = R4 * R

    S = x_obs2 + x_source2 + ζ2
    a = x_obs2 - x_source2
    D = a + ζ2            # x_obs2 - x_source2 + ζ2
    E = ζ2 - a             # x_source2 - x_obs2 + ζ2
    fourXmult = 4 * x_multiple
    twoXobsD = 2 * x_obs * D
    xSourceE = x_source * E

    s = S / R2

    p0, p1, pn, pnp1 = uselegacygreenfunction ? _pn_pair_1997(s, n) : _pn_pair_2007(s, n, pn_cache)

    gg = gamma_prefactor / R
    G_n = gg * pn
    grad_gg = gg / (2π * R4)

    dG_dX = grad_gg * ((n * S * D - x_source * xSourceE) * pn / x_source + twoXobsD * pnp1)
    dG_dZ = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * ζ

    coupling_n = -x_source * (dz_dtheta * dG_dX - dx_dtheta * dG_dZ)

    dG_dX0_R5 = twoXobsD * p1 - xSourceE * p0
    dG_dZ0_R5 = ζ * (S * p0 + fourXmult * p1)
    coupling_0 = -x_source * (dz_dtheta * dG_dX0_R5 - dx_dtheta * dG_dZ0_R5) / R5
    return G_n, coupling_n, coupling_0
end

"""
    _green_self_pair(...) -> (G_n, cn_fwd, c0_fwd, cn_rev, c0_rev)

Evaluate both directions of one unordered plasma-plasma pair from a single set of symmetric
geometric quantities. The scene swaps `D ↔ E`, flips `ζ`, and uses the other point's tangents.
"""
@inline function _green_self_pair(
    x_obs::Float64, z_obs::Float64, x_source::Float64, z_source::Float64,
    dx_fwd::Float64, dz_fwd::Float64, dx_rev::Float64, dz_rev::Float64,
    n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry
)
    x_obs2 = x_obs^2
    x_source2 = x_source^2
    x_minus2 = (x_obs - x_source)^2
    x_multiple = x_obs * x_source
    ζ = z_obs - z_source
    ζ2 = ζ^2

    ρ2 = x_minus2 + ζ2
    R4 = ρ2 * (ρ2 + 4 * x_multiple)
    R2 = sqrt(R4)
    R = sqrt(R2)
    R5 = R4 * R

    S = x_obs2 + x_source2 + ζ2
    a = x_obs2 - x_source2
    D = a + ζ2
    E = ζ2 - a
    fourXmult = 4 * x_multiple
    twoXobsD = 2 * x_obs * D
    xSourceE = x_source * E
    twoXsourceE = 2 * x_source * E
    xObsD = x_obs * D

    s = S / R2
    p0, p1, pn, pnp1 = _pn_pair_2007(s, n, pn_cache)

    gg = gamma_prefactor / R
    G_n = gg * pn
    grad_gg = gg / (2π * R4)

    # Forward: observer at x_obs, source at x_source
    dG_dX = grad_gg * ((n * S * D - x_source * xSourceE) * pn / x_source + twoXobsD * pnp1)
    dG_dZ = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * ζ
    coupling_n = -x_source * (dz_fwd * dG_dX - dx_fwd * dG_dZ)

    dG_dX0_R5 = twoXobsD * p1 - xSourceE * p0
    dG_dZ0_R5 = ζ * (S * p0 + fourXmult * p1)
    coupling_0 = -x_source * (dz_fwd * dG_dX0_R5 - dx_fwd * dG_dZ0_R5) / R5

    # Reverse: observer at x_source, source at x_obs; D↔E and ζ→-ζ
    dG_dX_r = grad_gg * ((n * S * E - x_obs * xObsD) * pn / x_obs + twoXsourceE * pnp1)
    dG_dZ_r = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * (-ζ)
    coupling_n_r = -x_obs * (dz_rev * dG_dX_r - dx_rev * dG_dZ_r)

    dG_dX0_R5_r = twoXsourceE * p1 - xObsD * p0
    dG_dZ0_R5_r = (-ζ) * (S * p0 + fourXmult * p1)
    coupling_0_r = -x_obs * (dz_rev * dG_dX0_R5_r - dx_rev * dG_dZ0_R5_r) / R5

    return G_n, coupling_n, coupling_0, coupling_n_r, coupling_0_r
end

"""
    _green_cross_pair(...) -> (G_n, cn_pw, c0_pw, cn_wp, c0_wp)

Evaluate the Plasma–Wall and Wall–Plasma directions of one geometric pair from a single set of
symmetric quantities and a single `_pn_pair_2007` call. `cn_pw`/`c0_pw` are for observer on the
plasma point and source on the wall point; `cn_wp`/`c0_wp` are the swapped roles (`D ↔ E`, `ζ → -ζ`).
"""
@inline function _green_cross_pair(
    x_plasma::Float64, z_plasma::Float64, x_wall::Float64, z_wall::Float64,
    dx_plasma::Float64, dz_plasma::Float64, dx_wall::Float64, dz_wall::Float64,
    n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry
)
    x_plasma2 = x_plasma^2
    x_wall2 = x_wall^2
    x_minus2 = (x_plasma - x_wall)^2
    x_multiple = x_plasma * x_wall
    ζ = z_plasma - z_wall
    ζ2 = ζ^2

    ρ2 = x_minus2 + ζ2
    R4 = ρ2 * (ρ2 + 4 * x_multiple)
    R2 = sqrt(R4)
    R = sqrt(R2)
    R5 = R4 * R

    S = x_plasma2 + x_wall2 + ζ2
    a = x_plasma2 - x_wall2
    D = a + ζ2
    E = ζ2 - a
    fourXmult = 4 * x_multiple
    twoXplasmaD = 2 * x_plasma * D
    xWallE = x_wall * E
    twoXwallE = 2 * x_wall * E
    xPlasmaD = x_plasma * D

    s = S / R2
    p0, p1, pn, pnp1 = _pn_pair_2007(s, n, pn_cache)

    gg = gamma_prefactor / R
    G_n = gg * pn
    grad_gg = gg / (2π * R4)

    # Plasma observer, wall source
    dG_dX_pw = grad_gg * ((n * S * D - x_wall * xWallE) * pn / x_wall + twoXplasmaD * pnp1)
    dG_dZ_pw = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * ζ
    cn_pw = -x_wall * (dz_wall * dG_dX_pw - dx_wall * dG_dZ_pw)

    dG_dX0_R5_pw = twoXplasmaD * p1 - xWallE * p0
    dG_dZ0_R5_pw = ζ * (S * p0 + fourXmult * p1)
    c0_pw = -x_wall * (dz_wall * dG_dX0_R5_pw - dx_wall * dG_dZ0_R5_pw) / R5

    # Wall observer, plasma source: D ↔ E and ζ → -ζ
    dG_dX_wp = grad_gg * ((n * S * E - x_plasma * xPlasmaD) * pn / x_plasma + twoXwallE * pnp1)
    dG_dZ_wp = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * (-ζ)
    cn_wp = -x_plasma * (dz_plasma * dG_dX_wp - dx_plasma * dG_dZ_wp)

    dG_dX0_R5_wp = twoXwallE * p1 - xPlasmaD * p0
    dG_dZ0_R5_wp = (-ζ) * (S * p0 + fourXmult * p1)
    c0_wp = -x_plasma * (dz_plasma * dG_dX0_R5_wp - dx_plasma * dG_dZ0_R5_wp) / R5

    return G_n, cn_pw, c0_pw, cn_wp, c0_wp
end

"""
    _compute_2D_cross_blocks!(grad_greenfunction, greenfunction, plasma, wall, n; threaded=true)

Fill the Plasma–Wall and Wall–Plasma blocks of the 2D kernel from one shared pair evaluator.
Each `(j_plasma, k_wall)` pair calls `_pn_pair_2007` once and feeds both directions; the singular
5-point stencil is still evaluated independently on each contour. Matches separate
`compute_2D_kernel_matrices!` calls for `(plasma, wall)` and `(wall, plasma)`.
"""
@with_pool pool function _compute_2D_cross_blocks!(
    grad_greenfunction::AbstractMatrix{Float64},
    greenfunction::AbstractMatrix{Float64},
    plasma::PlasmaGeometry,
    wall::WallGeometry,
    n::Int;
    threaded::Bool=true
)
    mtheta = length(plasma.x)
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    # Source splines for the off-grid singular quadrature (wall for P–W, plasma for W–P)
    spline_xp = cubic_interp(theta_grid, plasma.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_zp = cubic_interp(theta_grid, plasma.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_xp = deriv1(spline_xp)
    d1_spline_zp = deriv1(spline_zp)

    spline_xw = cubic_interp(theta_grid, wall.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_zw = cubic_interp(theta_grid, wall.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_xw = deriv1(spline_xw)
    d1_spline_zw = deriv1(spline_zw)

    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    dxp_grid = Vector{Float64}(undef, mtheta)
    dzp_grid = Vector{Float64}(undef, mtheta)
    d1_spline_xp(dxp_grid, theta_grid)
    d1_spline_zp(dzp_grid, theta_grid)

    dxw_grid = Vector{Float64}(undef, mtheta)
    dzw_grid = Vector{Float64}(undef, mtheta)
    d1_spline_xw(dxw_grid, theta_grid)
    d1_spline_zw(dzw_grid, theta_grid)

    x_plasma_all, z_plasma_all = plasma.x, plasma.z
    x_wall_all, z_wall_all = wall.x, wall.z
    use_threads = threaded && Threads.nthreads() > 1

    # W–P is the only greenfunction block produced by these two calls (source = plasma).
    fill!(greenfunction, 0.0)

    # ── Simpson part: every directed pair with cyclic distance 2 … mtheta-2 ──
    # Row j owns P–W[j, ·] and the P–W diagonal, so each thread subtracts its own diagonal entries
    # directly in exact unfused (d = 2:dmax) order. The W–P diagonal entry [mtheta+k, k] is shared
    # by many j, so every unique (dwp, k) contribution is stored once in a pooled scratch matrix
    # and reduced below in the same increasing-dwp order as the unfused `simpson_nonself_row!`.
    dmax = mtheta - 2
    c0_wp_buf = acquire!(pool, Float64, dmax, mtheta)

    @inline function simpson_cross!(j::Int, d::Int)
        k = mod1(j + d, mtheta)
        dwp = mtheta - d
        kpw = d - 1
        kwp = dwp - 1
        w_pw = dtheta / 3 * ((kpw == 1 || kpw == mtheta - 3) ? 1 : (iseven(kpw) ? 4 : 2))
        w_wp = dtheta / 3 * ((kwp == 1 || kwp == mtheta - 3) ? 1 : (iseven(kwp) ? 4 : 2))
        G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_cross_pair(
            x_plasma_all[j], z_plasma_all[j], x_wall_all[k], z_wall_all[k],
            dxp_grid[j], dzp_grid[j], dxw_grid[k], dzw_grid[k],
            n, gamma_prefactor, pn_cache
        )
        grad_greenfunction[j, mtheta+k] += cn_pw * w_pw
        grad_greenfunction[j, mtheta+j] -= c0_pw * w_pw
        grad_greenfunction[mtheta+k, j] += cn_wp * w_wp
        @inbounds c0_wp_buf[dwp, k] = c0_wp * w_wp
        greenfunction[k, j] += G_n * (w_wp * inv_2pi)
        return nothing
    end

    if use_threads
        Threads.@threads for j in 1:mtheta
            for d in 2:dmax
                simpson_cross!(j, d)
            end
        end
    else
        for j in 1:mtheta
            for d in 2:dmax
                simpson_cross!(j, d)
            end
        end
    end

    @inbounds for k in 1:mtheta
        for dwp in 2:dmax
            grad_greenfunction[mtheta+k, k] -= c0_wp_buf[dwp, k]
        end
    end

    # ── Singular 8-point Gauss quadrature, one independent row per surface ──
    @inline function singular_pw_row!(j::Int)
        x_obs, z_obs, theta_obs = x_plasma_all[j], z_plasma_all[j], theta_grid[j]
        sing_idx = (
            mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
            mod1(j + 1, mtheta), mod1(j + 2, mtheta)
        )
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_xw(theta_gauss0)
                dx_dtheta_gauss = d1_spline_xw(theta_gauss0)
                z_gauss = spline_zw(theta_gauss0)
                dz_dtheta_gauss = d1_spline_zw(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_dtheta_gauss, dz_dtheta_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta
                @inbounds for stencil_idx in 1:5
                    grad_greenfunction[j, mtheta+sing_idx[stencil_idx]] += gradG_n * stencil[stencil_idx] * wgauss
                end
                grad_greenfunction[j, mtheta+j] -= gradG_0 * wgauss
            end
        end
        return nothing
    end

    @inline function singular_wp_row!(k::Int)
        x_obs, z_obs, theta_obs = x_wall_all[k], z_wall_all[k], theta_grid[k]
        sing_idx = (
            mod1(k - 2, mtheta), mod1(k - 1, mtheta), k,
            mod1(k + 1, mtheta), mod1(k + 2, mtheta)
        )
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_xp(theta_gauss0)
                dx_dtheta_gauss = d1_spline_xp(theta_gauss0)
                z_gauss = spline_zp(theta_gauss0)
                dz_dtheta_gauss = d1_spline_zp(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_dtheta_gauss, dz_dtheta_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta
                @inbounds for stencil_idx in 1:5
                    grad_greenfunction[mtheta+k, sing_idx[stencil_idx]] += gradG_n * stencil[stencil_idx] * wgauss
                    greenfunction[k, sing_idx[stencil_idx]] += G_n * stencil[stencil_idx] * (wgauss * inv_2pi)
                end
                grad_greenfunction[mtheta+k, k] -= gradG_0 * wgauss
            end
        end
        return nothing
    end

    if use_threads
        Threads.@threads for j in 1:mtheta
            singular_pw_row!(j)
            singular_wp_row!(j)
        end
    else
        for j in 1:mtheta
            singular_pw_row!(j)
            singular_wp_row!(j)
        end
    end

    # Wall is the source of the P–W block, so its normals flip; the double-layer residue is -2.
    @views grad_greenfunction[1:mtheta, (mtheta+1):(2mtheta)] .*= -1.0
    @inbounds for j in 1:mtheta
        grad_greenfunction[j, mtheta+j] -= 2.0
    end
    return nothing
end
