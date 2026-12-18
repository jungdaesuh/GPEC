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

struct _PortableBackend end

# ── Compensated diagonal accumulation ────────────────────────────────────────
# A self-surface or cross-surface diagonal subtracts mtheta-3 smooth-kernel terms of magnitude
# O(1..100) that cancel to O(1), so the diagonal is the one matrix entry where naive summation
# loses 4–6e-15. Two-sum (Knuth) keeps the exact rounding residual separately: contiguous
# vector/scalar sweeps accumulate into per-row (sum, compensation) buffers and the final merge
# folds the residuals back in. In the self-surface hot AVX lane loops, the scattered reverse
# `diag[isrc]` contribution is left direct because compensating it inside that inner loop cost
# ~15% of kernel time for no measurable accuracy gain; the cross-parity lane loops compensate
# their `diag_wp` updates directly via `_diag_add!`.

@inline function _two_sum(a::Float64, b::Float64)::Tuple{Float64,Float64}
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)
end

# Neumaier-style accumulation of a running (sum, compensation) pair.
@inline function _compensated_add(sum::Float64, comp::Float64, x::Float64)::Tuple{Float64,Float64}
    s, e = _two_sum(sum, x)
    return s, comp + e
end

# Accumulate one diagonal subtraction into a per-row (sum, compensation) buffer pair.
@inline function _diag_add!(diag::Vector{Float64}, diag_comp::Vector{Float64}, i::Int, x::Float64)
    @inbounds begin
        s, e = _two_sum(diag[i], x)
        diag[i] = s
        diag_comp[i] += e
    end
    return nothing
end

# Fold one (sum, compensation) buffer into the running (sum, compensation) total.
@inline function _diag_merge!(s::Float64, c::Float64, diag::Vector{Float64}, diag_comp::Vector{Float64}, i::Int)::Tuple{Float64,Float64}
    @inbounds begin
        s, c = _compensated_add(s, c, diag[i])
        s, c = _compensated_add(s, c, diag_comp[i])
    end
    return s, c
end

@inline function _simpson_weight(d::Int, mtheta::Int, dtheta::Float64)
    k = d - 1
    return (dtheta / 3.0) * ((k == 1 || k == mtheta - 3) ? 1.0 : (iseven(k) ? 4.0 : 2.0))
end

# S₁ᵢ logarithmic correction factors [Chance Phys. Plasmas 1997 2161 eq. 78]
@inline function _log_correction_weights(dtheta::Float64)
    log_correction_0 = 16.0 * dtheta * (log(2 * dtheta) - 68.0 / 15.0) / 15.0
    log_correction_1 = 128.0 * dtheta * (log(2 * dtheta) - 8.0 / 15.0) / 45.0
    log_correction_2 = 4.0 * dtheta * (7.0 * log(2 * dtheta) - 11.0 / 15.0) / 45.0
    return SVector(log_correction_2, log_correction_1, log_correction_0, log_correction_1, log_correction_2)
end

function _source_contour_splines(x::AbstractVector{Float64}, z::AbstractVector{Float64}, theta_grid)
    spline_x = cubic_interp(theta_grid, x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_z = cubic_interp(theta_grid, z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_x = deriv1(spline_x)
    d1_spline_z = deriv1(spline_z)
    mtheta = length(x)
    dx_grid = Vector{Float64}(undef, mtheta)
    dz_grid = Vector{Float64}(undef, mtheta)
    d1_spline_x(dx_grid, theta_grid)
    d1_spline_z(dz_grid, theta_grid)
    return spline_x, spline_z, d1_spline_x, d1_spline_z, dx_grid, dz_grid
end

# Keep singular quadrature spline + Green's-function evaluation in one shared non-inlined callee so
# direct and parity assembly execute the identical compiled code under mixed-target (-Cgeneric vs
# native) or mixed-optimization (-O2 pkgimage vs -O1 test JIT) execution.
@noinline function _eval_singular_green(
    x_obs::Float64, z_obs::Float64,
    spline_x, spline_z, d1_spline_x, d1_spline_z,
    theta::Float64, n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry
)
    x_gauss = spline_x(theta)
    dx_gauss = d1_spline_x(theta)
    z_gauss = spline_z(theta)
    dz_gauss = d1_spline_z(theta)
    return green(x_obs, z_obs, x_gauss, z_gauss, dx_gauss, dz_gauss, n; gamma_prefactor, pn_cache)
end

# Singular 8-point Gauss quadrature on row `j` for direct (non-parity) 2D kernel blocks.
@inline function _singular_gauss_row_direct!(
    grad_mat::AbstractMatrix{Float64}, green_mat, j::Int, row_g::Int, col_off::Int,
    x_obs::Float64, z_obs::Float64, theta_obs::Float64, mtheta::Int, dtheta::Float64, inv_2pi::Float64,
    n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry,
    spline_x, spline_z, d1_spline_x, d1_spline_z, stencils_left, stencils_right,
    log_correction_array, populate_green::Bool, plasma_log::Bool
)
    sing_idx = (
        mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
        mod1(j + 1, mtheta), mod1(j + 2, mtheta)
    )
    do_green = populate_green && green_mat !== nothing
    do_log = do_green && plasma_log && log_correction_array !== nothing
    for leftpanel in (true, false)
        gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
        @inbounds for ig in 1:8
            theta_gauss = gauss_mid + GL8.x[ig] * dtheta
            theta_gauss0 = mod(theta_gauss, 2π)
            G_n, gradG_n, gradG_0 = _eval_singular_green(
                x_obs, z_obs, spline_x, spline_z, d1_spline_x, d1_spline_z,
                theta_gauss0, n, gamma_prefactor, pn_cache
            )

            stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
            wgauss = GL8.w[ig] * dtheta

            if do_green
                if do_log
                    G_n += log((theta_obs - theta_gauss)^2) / x_obs
                end
                @inbounds for stencil_idx in 1:5
                    green_mat[j, sing_idx[stencil_idx]] += G_n * stencil[stencil_idx] * (wgauss * inv_2pi)
                end
            end

            @inbounds for stencil_idx in 1:5
                grad_mat[row_g, col_off+sing_idx[stencil_idx]] += gradG_n * stencil[stencil_idx] * wgauss
            end
            grad_mat[row_g, col_off+j] -= gradG_0 * wgauss
        end
    end

    if do_log
        @inbounds for stencil_idx in 1:5
            green_mat[j, sing_idx[stencil_idx]] -= log_correction_array[stencil_idx] * inv_2pi / x_obs
        end
    end
    return nothing
end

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

    log_correction_array = _log_correction_weights(dtheta)

    # Precompute the n-dependent prefactor 2√π·Γ(1/2-n) [Chance Phys. Plasmas 1997 2161 eq. 40]
    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    spline_x, spline_z, d1_spline_x, d1_spline_z, dx_dtheta_grid, dz_dtheta_grid =
        _source_contour_splines(source.x, source.z, theta_grid)
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    x_obs_all, z_obs_all = observer.x, observer.z
    x_src_all, z_src_all = source.x, source.z
    self_block = observer === source
    use_threads = threaded && Utilities._use_threads()
    plasma_obs = observer isa PlasmaGeometry

    # Singular 8-point Gaussian quadrature on row j; rows are disjoint.
    @inline function singular_row!(j::Int)
        return _singular_gauss_row_direct!(
            grad_greenfunction_block, greenfunction, j, j, 0,
            x_obs_all[j], z_obs_all[j], theta_grid[j],
            mtheta, dtheta, inv_2pi, n, gamma_prefactor, pn_cache,
            spline_x, spline_z, d1_spline_x, d1_spline_z,
            stencils_left, stencils_right, log_correction_array,
            populate_greenfunction, plasma_obs
        )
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
        # Dynamic scheduling without threadid()-indexed scratch remains safe when nested inside outer @threads.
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
        diag_comp_bufs = [zeros(Float64, mtheta) for _ in 1:nt]
        half = fld(mtheta, 2)
        maxd = iseven(mtheta) ? half - 1 : half

        @inline function self_pair!(j::Int, d::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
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
            _diag_add!(diag, diag_comp, j, -c0 * w)
            _diag_add!(diag, diag_comp, isrc, -c0_rev * wrev)
            return nothing
        end

        @inline function self_pair_range!(j::Int, d1::Int, d2::Int, isrc_off::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
            d = d1
            while d <= d2
                self_pair!(j, d, diag, diag_comp)
                d += 1
            end
            return nothing
        end

        @inline function self_row!(j::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
            maxd >= 2 && self_pair!(j, 2, diag, diag_comp)
            if maxd >= 3
                d_split = mtheta - j
                d_a2 = min(maxd, d_split)
                d_a2 >= 3 && self_pair_range!(j, 3, d_a2, j, diag, diag_comp)
                d_b1 = max(3, d_split + 1)
                d_b1 <= maxd && self_pair_range!(j, d_b1, maxd, j - mtheta, diag, diag_comp)
            end
            return nothing
        end

        if use_threads
            Threads.@threads for tid in 1:nt
                local diag_t = diag_bufs[tid]
                local diag_comp_t = diag_comp_bufs[tid]
                local j_start = fld((tid - 1) * mtheta, nt) + 1
                local j_end = fld(tid * mtheta, nt)
                for j in j_start:j_end
                    self_row!(j, diag_t, diag_comp_t)
                end
            end
        else
            local diag_s = diag_bufs[1]
            local diag_comp_s = diag_comp_bufs[1]
            for j in 1:mtheta
                self_row!(j, diag_s, diag_comp_s)
            end
        end

        # Antipodal pairs for even mtheta: one unordered pair covers both ordered cells.
        if iseven(mtheta) && half >= 2
            if use_threads
                nt_half = min(nt, half)
                Threads.@threads for tid in 1:nt_half
                    local diag_t = diag_bufs[tid]
                    local diag_comp_t = diag_comp_bufs[tid]
                    local j_start = fld((tid - 1) * half, nt_half) + 1
                    local j_end = fld(tid * half, nt_half)
                    for j in j_start:j_end
                        self_pair!(j, half, diag_t, diag_comp_t)
                    end
                end
            else
                for j in 1:half
                    self_pair!(j, half, diag_bufs[1], diag_comp_bufs[1])
                end
            end
        end

        @inbounds for j in 1:mtheta
            diag_sum = 0.0
            diag_comp = 0.0
            for i in eachindex(diag_bufs)
                diag_sum, diag_comp = _diag_merge!(diag_sum, diag_comp, diag_bufs[i], diag_comp_bufs[i], j)
            end
            grad_greenfunction_block[j, j] += diag_sum + diag_comp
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
    9.582282826277144e-12, 4.92567524005793e-12, 1.4728135967145132e-12
)
const _EK_QK_LO = (
    0.5365910035746821, 0.04310965076855779, 0.007988074892759713, 0.0018384508381255377,
    0.00046759313866627647, 0.0001259673730575926, 3.5226583063117195e-5, 1.0112683754082124e-5,
    2.959994283792628e-6, 8.794716690133227e-7, 2.644180838486858e-7, 8.019006946311868e-8,
    2.4537852260596373e-8, 7.681324952915424e-9, 2.380958786533798e-9, 6.300847567618157e-10,
    1.965936354622785e-10, 1.1738081186176252e-10, 3.708042241442609e-11
)
const _EK_PE_LO = (
    1.1147317556030956, 0.11913507630971892, 0.004937794546575264, 0.000625668176451532,
    0.00010959592320553377, 2.2506890040019087e-5, 5.084569902288187e-6, 1.224299027838302e-6,
    3.08584327378989e-7, 8.050213193862826e-8, 2.1572028387606563e-8, 5.903306256566378e-9,
    1.6450422308286347e-9, 4.700106705056821e-10, 1.3466584127834008e-10, 3.4622724268534196e-11,
    1.0079164741936146e-11, 5.147054480110218e-12, 1.535218956820211e-12
)
const _EK_QE_LO = (
    0.06948327474083513, 0.07785128813897538, 0.010080078242294564, 0.0021237949788170322,
    0.0005190594055052412, 0.0001367003001557168, 3.7674168771428635e-5, 1.0705765047871704e-5,
    3.110158757280491e-6, 9.187794176109633e-7, 2.7497924084949775e-7, 8.308630310947556e-8,
    2.534632960538127e-8, 7.912665050097198e-9, 2.4473222220201808e-9, 6.471572100848597e-10,
    2.0156833035473887e-10, 1.1992557900759205e-10, 3.7839942175501645e-11
)
const _EK_K_HI = (
    1.685750354812596, 0.13543296215332276, 0.02509527739941899, 0.0057756636470411874,
    0.0014689871693029676, 0.0003957381737897378, 0.00011066757456215963, 3.176993298990125e-5,
    9.299096296630702e-6, 2.7629417344126086e-6, 8.306939096953212e-7, 2.5192453311618886e-7,
    7.708793639676127e-8, 2.4131594041915065e-8, 7.480002632274648e-9, 1.979469642981832e-9,
    6.17617120910804e-10, 3.687626962173188e-10, 1.164915826491673e-10
)
const _EK_E_HI = (
    1.4674622093394272, -0.1091440727365845, -0.006572222354183925, -0.0008964350561412915,
    -0.000161686045808984, -3.3718484922981827e-5, -7.68931728026259e-6, -1.8632198355508745e-6,
    -4.717556067396483e-7, -1.2348893422350222e-7, -3.3178853247159335e-8, -9.098786346474338e-9,
    -2.539906486970008e-9, -7.267763497870071e-10, -2.0848688139100096e-10,
    -5.3634693938429853e-11, -1.5628464928004162e-11, -7.994621770434732e-12,
    -2.3861017016512333e-12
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
            1.0 + 0.25 * m1 * (c - 1.0)
        )
    elseif m1 <= 0.5
        t = 4.0 * m1 - 1.0
        lm = -log(m1)
        return (
            evalpoly(t, _EK_PK_LO) + evalpoly(t, _EK_QK_LO) * lm,
            evalpoly(t, _EK_PE_LO) + evalpoly(t, _EK_QE_LO) * lm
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

# Portable 4-wide unrolled Gauss-32 quadrature (auto-vectorizes to AVX2 / NEON / SSE2 without x86 intrinsics).
@inline function _pn_quad_sum(s::Float64, pn_cache::PnQuadEntry, ::_PortableBackend)
    sh2 = pn_cache.sh2
    shch = pn_cache.shch
    shp2 = pn_cache.shp2
    shchp = pn_cache.shchp
    g1 = 0.0
    g2 = 0.0
    g3 = 0.0
    g4 = 0.0
    gp1 = 0.0
    gp2 = 0.0
    gp3 = 0.0
    gp4 = 0.0
    @inbounds for b in 0:4:28
        i1 = b + 1
        i2 = b + 2
        i3 = b + 3
        i4 = b + 4
        w1 = _PN_WANUMR[i1]
        w2 = _PN_WANUMR[i2]
        w3 = _PN_WANUMR[i3]
        w4 = _PN_WANUMR[i4]
        g1 = muladd(w1, inv(sqrt(muladd(s, sh2[i1], shch[i1]))), g1)
        g2 = muladd(w2, inv(sqrt(muladd(s, sh2[i2], shch[i2]))), g2)
        g3 = muladd(w3, inv(sqrt(muladd(s, sh2[i3], shch[i3]))), g3)
        g4 = muladd(w4, inv(sqrt(muladd(s, sh2[i4], shch[i4]))), g4)
        gp1 = muladd(w1, inv(sqrt(muladd(s, shp2[i1], shchp[i1]))), gp1)
        gp2 = muladd(w2, inv(sqrt(muladd(s, shp2[i2], shchp[i2]))), gp2)
        gp3 = muladd(w3, inv(sqrt(muladd(s, shp2[i3], shchp[i3]))), gp3)
        gp4 = muladd(w4, inv(sqrt(muladd(s, shp2[i4], shchp[i4]))), gp4)
    end
    return (((g1 + g2) + (g3 + g4)) * _PN_BGAUS, ((gp1 + gp2) + (gp3 + gp4)) * _PN_BGAUS)
end

@inline function _pn_pair_2007(s::Float64, n::Int, pn_cache::PnQuadEntry, backend::_PortableBackend)
    pii = 2.0 / π

    # Factored (s - 1)(s + 1) avoids catastrophic cancellation near s = 1 (e.g. s = 1 + 1e-12).
    ysq = (s - 1.0) * (s + 1.0)
    y = sqrt(ysq)
    w = s + y

    # Complementary parameter m1 = 1/w; reuse sqrt(w) to avoid a redundant sqrt.
    m1 = inv(w)
    m1sq = m1 * m1
    m1sqrti = sqrt(w)
    m1sqrt = inv(m1sqrti)

    K, E = _elliptic_ke_fast(m1sq)

    p0 = pii * m1sqrt * K
    pnp = pii * m1sqrti * E
    p1 = muladd(-s, p0, pnp) / (2.0 * y)

    # n * rhohat >= 0.1 with rhohat = 1 / sqrt(2*y*w) is equivalent to 50*n^2 >= y*w.
    if 50.0 * (n * n) >= y * w
        gint, gintp = _pn_quad_sum(s, pn_cache, backend)

        # pcoef = sqrt((s - 1)/(s + 1)) stays <= 0.5 ULP across s > 1, preserving < 1e-15 accuracy even at pcoef^50.
        pcoef = sqrt((s - 1.0) / (s + 1.0))
        pcoef_n = n == 1 ? pcoef : (n == 2 ? pcoef * pcoef : pcoef^n)

        pn = pcoef_n * gint * pn_cache.gauss_norm_n
        pnp1 = pcoef_n * pcoef * gintp * pn_cache.gauss_norm_np1
        # Preserve original P[end-1] = pn aliasing P[2] when n == 1 (avoids cancellation in elliptic P1 near s=1)
        n == 1 && (p1 = pn)
        return (p0, p1, pn, pnp1)
    else
        n == 0 && return (p0, p1, p0, p1)
        pn = p0
        pp = p1
        invy = inv(y)
        s_invy = s * invy
        for i in 1:n
            ak02 = 0.5 - i
            pm = pn
            pn = pp
            pp = muladd(-2.0 * i * s_invy, pn, -(ak02 * ak02) * pm)
        end
        return (p0, p1, pn, pp)
    end
end

@inline _pn_pair_2007(s::Float64, n::Int, pn_cache::PnQuadEntry) = _pn_pair_2007(s, n, pn_cache, _PortableBackend())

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
    spline_xp, spline_zp, d1_spline_xp, d1_spline_zp, dxp_grid, dzp_grid =
        _source_contour_splines(plasma.x, plasma.z, theta_grid)
    spline_xw, spline_zw, d1_spline_xw, d1_spline_zw, dxw_grid, dzw_grid =
        _source_contour_splines(wall.x, wall.z, theta_grid)
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    x_plasma_all, z_plasma_all = plasma.x, plasma.z
    x_wall_all, z_wall_all = wall.x, wall.z
    use_threads = threaded && Utilities._use_threads()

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

    @inline function simpson_cross_range!(j::Int, d1::Int, d2::Int, k_off::Int)
        d = d1
        while d <= d2
            simpson_cross!(j, d)
            d += 1
        end
        return nothing
    end

    @inline function simpson_cross_row!(j::Int)
        dmax >= 2 && simpson_cross!(j, 2)
        if dmax >= 4
            d_end = dmax - 1
            d_split = mtheta - j
            d_a2 = min(d_end, d_split)
            d_a2 >= 3 && simpson_cross_range!(j, 3, d_a2, j)
            d_b1 = max(3, d_split + 1)
            d_b1 <= d_end && simpson_cross_range!(j, d_b1, d_end, j - mtheta)
        end
        dmax >= 3 && simpson_cross!(j, dmax)
        return nothing
    end

    if use_threads
        Threads.@threads for j in 1:mtheta
            simpson_cross_row!(j)
        end
    else
        for j in 1:mtheta
            simpson_cross_row!(j)
        end
    end

    @inbounds for k in 1:mtheta
        diag_sum = 0.0
        diag_comp = 0.0
        for dwp in 2:dmax
            diag_sum, diag_comp = _compensated_add(diag_sum, diag_comp, -c0_wp_buf[dwp, k])
        end
        grad_greenfunction[mtheta+k, k] += diag_sum + diag_comp
    end

    # ── Singular 8-point Gauss quadrature, one independent row per surface ──
    @inline function singular_pw_row!(j::Int)
        return _singular_gauss_row_direct!(
            grad_greenfunction, nothing, j, j, mtheta,
            x_plasma_all[j], z_plasma_all[j], theta_grid[j],
            mtheta, dtheta, inv_2pi, n, gamma_prefactor, pn_cache,
            spline_xw, spline_zw, d1_spline_xw, d1_spline_zw,
            stencils_left, stencils_right, nothing, false, false
        )
    end

    @inline function singular_wp_row!(k::Int)
        return _singular_gauss_row_direct!(
            grad_greenfunction, greenfunction, k, mtheta + k, 0,
            x_wall_all[k], z_wall_all[k], theta_grid[k],
            mtheta, dtheta, inv_2pi, n, gamma_prefactor, pn_cache,
            spline_xp, spline_zp, d1_spline_xp, d1_spline_zp,
            stencils_left, stencils_right, nothing, true, false
        )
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

# ── Up-Down Parity-Reduced 2D Kernel Assembly ────────────────────────────────
# Under θ -> -θ (mod 2π) on an even mtheta grid with θ_1 = 0, h = mtheta ÷ 2, fixed points
# are {1, h+1} and paired points are (i, mtheta + 2 - i) for i in 2:h. The orthogonal parity
# basis U = [U_+ | U_-] has n_plus = h + 1 even columns and n_minus = h - 1 odd columns.

const _PARITY_SQRT2 = sqrt(2.0)
const _PARITY_INV_SQRT2 = 1.0 / _PARITY_SQRT2

@inline function _scatter_parity_row!(
    M_plus::AbstractMatrix{Float64},
    M_minus::AbstractMatrix{Float64},
    j::Int,
    c::Int,
    val::Float64,
    mtheta::Int,
    h::Int
)
    @inbounds if j == 1 || j == h + 1
        if c == 1 || c == h + 1
            M_plus[j, c] += val
        elseif c <= h
            M_plus[j, c] += _PARITY_INV_SQRT2 * val
        else
            M_plus[j, mtheta+2-c] += _PARITY_INV_SQRT2 * val
        end
    else
        if c == 1 || c == h + 1
            M_plus[j, c] += _PARITY_SQRT2 * val
        elseif c <= h
            M_plus[j, c] += val
            M_minus[j-1, c-1] += val
        else
            cp = mtheta + 2 - c
            M_plus[j, cp] += val
            M_minus[j-1, cp-1] -= val
        end
    end
    return nothing
end

# Singular 8-point Gauss quadrature on representative parity row `j` in `1:(h+1)`.
@inline function _singular_gauss_row_parity!(
    D_plus::AbstractMatrix{Float64}, D_minus::AbstractMatrix{Float64}, S_plus, S_minus, j::Int,
    x_obs::Float64, z_obs::Float64, theta_obs::Float64, mtheta::Int, h::Int, dtheta::Float64, inv_2pi::Float64,
    n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry,
    spline_x, spline_z, d1_spline_x, d1_spline_z, stencils_left, stencils_right,
    log_correction_array, populate_green::Bool, plasma_log::Bool
)
    sing_idx = (
        mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
        mod1(j + 1, mtheta), mod1(j + 2, mtheta)
    )
    do_green = populate_green && S_plus !== nothing && S_minus !== nothing
    do_log = do_green && plasma_log && log_correction_array !== nothing
    diag_s = 0.0
    for leftpanel in (true, false)
        gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
        @inbounds for ig in 1:8
            theta_gauss = gauss_mid + GL8.x[ig] * dtheta
            theta_gauss0 = mod(theta_gauss, 2π)
            G_n, gradG_n, gradG_0 = _eval_singular_green(
                x_obs, z_obs, spline_x, spline_z, d1_spline_x, d1_spline_z,
                theta_gauss0, n, gamma_prefactor, pn_cache
            )

            stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
            wgauss = GL8.w[ig] * dtheta

            if do_green
                if do_log
                    G_n += log((theta_obs - theta_gauss)^2) / x_obs
                end
                g_scale = G_n * (wgauss * inv_2pi)
                for stencil_idx in 1:5
                    _scatter_parity_row!(S_plus, S_minus, j, sing_idx[stencil_idx], g_scale * stencil[stencil_idx], mtheta, h)
                end
            end

            d_scale = gradG_n * wgauss
            for stencil_idx in 1:5
                _scatter_parity_row!(D_plus, D_minus, j, sing_idx[stencil_idx], d_scale * stencil[stencil_idx], mtheta, h)
            end
            diag_s -= gradG_0 * wgauss
        end
    end
    @inbounds begin
        D_plus[j, j] += diag_s
        if 2 <= j <= h
            D_minus[j-1, j-1] += diag_s
        end
    end
    if do_log
        @inbounds for stencil_idx in 1:5
            val = -log_correction_array[stencil_idx] * inv_2pi / x_obs
            _scatter_parity_row!(S_plus, S_minus, j, sing_idx[stencil_idx], val, mtheta, h)
        end
    end
    return nothing
end

function _reduce_parity_diag!(
    D_plus::AbstractMatrix{Float64}, D_minus::AbstractMatrix{Float64},
    diag_bufs::Vector{Vector{Float64}}, diag_comp_bufs::Vector{Vector{Float64}}, h::Int
)
    n_plus = h + 1
    @inbounds for j in 1:n_plus
        diag_sum = 0.0
        diag_comp = 0.0
        for i in eachindex(diag_bufs)
            diag_sum, diag_comp = _diag_merge!(diag_sum, diag_comp, diag_bufs[i], diag_comp_bufs[i], j)
        end
        diag_sum += diag_comp
        D_plus[j, j] += diag_sum
        if 2 <= j <= h
            D_minus[j-1, j-1] += diag_sum
        end
    end
    return nothing
end

"""
    _compute_2D_kernel_matrices_parity!(D_plus_block, D_minus_block, S_plus, S_minus, surface, n; populate_greenfunction, is_wall, residue, threaded=true)

Assemble a self-surface 2D kernel block (`P-P` or `W-W`) directly in the up-down even/odd parity
basis, evaluating half as many geometric pairs and half as many singular rows as the general path.
"""
function _compute_2D_kernel_matrices_parity!(
    D_plus_block::AbstractMatrix{Float64},
    D_minus_block::AbstractMatrix{Float64},
    S_plus::AbstractMatrix{Float64},
    S_minus::AbstractMatrix{Float64},
    surface::Union{PlasmaGeometry,WallGeometry},
    n::Int;
    populate_greenfunction::Bool,
    is_wall::Bool,
    residue::Float64,
    threaded::Bool=true
)
    mtheta = length(surface.x)
    h = mtheta ÷ 2
    n_plus = h + 1
    n_minus = h - 1
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    if populate_greenfunction
        fill!(S_plus, 0.0)
        fill!(S_minus, 0.0)
    end

    log_correction_array = _log_correction_weights(dtheta)

    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    spline_x, spline_z, d1_spline_x, d1_spline_z, dx_grid, dz_grid =
        _source_contour_splines(surface.x, surface.z, theta_grid)
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    x_all, z_all = surface.x, surface.z
    use_threads = threaded && Utilities._use_threads()
    nt = use_threads ? min(Threads.nthreads(), n_plus) : 1
    diag_bufs = [zeros(Float64, n_plus) for _ in 1:nt]
    diag_comp_bufs = [zeros(Float64, n_plus) for _ in 1:nt]

    @inline function upper_pair_scalar!(j::Int, k::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
        w = _simpson_weight(k - j, mtheta, dtheta)
        G_n, cn, c0, cn_rev, c0_rev = _green_self_pair(
            x_all[j], z_all[j], x_all[k], z_all[k],
            dx_grid[k], dz_grid[k], dx_grid[j], dz_grid[j],
            n, gamma_prefactor, pn_cache
        )
        @inbounds if j == 1
            if k == n_plus
                D_plus_block[1, n_plus] += cn * w
                D_plus_block[n_plus, 1] += cn_rev * w
                if populate_greenfunction
                    g = G_n * (w * inv_2pi)
                    S_plus[1, n_plus] += g
                    S_plus[n_plus, 1] += g
                end
                _diag_add!(diag, diag_comp, 1, -c0 * w)
                _diag_add!(diag, diag_comp, n_plus, -c0_rev * w)
            else
                D_plus_block[1, k] += _PARITY_SQRT2 * cn * w
                D_plus_block[k, 1] += _PARITY_SQRT2 * cn_rev * w
                if populate_greenfunction
                    g = _PARITY_SQRT2 * G_n * (w * inv_2pi)
                    S_plus[1, k] += g
                    S_plus[k, 1] += g
                end
                _diag_add!(diag, diag_comp, 1, -2.0 * c0 * w)
                _diag_add!(diag, diag_comp, k, -c0_rev * w)
            end
        elseif k == n_plus
            D_plus_block[j, n_plus] += _PARITY_SQRT2 * cn * w
            D_plus_block[n_plus, j] += _PARITY_SQRT2 * cn_rev * w
            if populate_greenfunction
                g = _PARITY_SQRT2 * G_n * (w * inv_2pi)
                S_plus[j, n_plus] += g
                S_plus[n_plus, j] += g
            end
            _diag_add!(diag, diag_comp, j, -c0 * w)
            _diag_add!(diag, diag_comp, n_plus, -2.0 * c0_rev * w)
        else
            cw = cn * w
            crw = cn_rev * w
            D_plus_block[j, k] += cw
            D_minus_block[j-1, k-1] += cw
            D_plus_block[k, j] += crw
            D_minus_block[k-1, j-1] += crw
            if populate_greenfunction
                g = G_n * (w * inv_2pi)
                S_plus[j, k] += g
                S_minus[j-1, k-1] += g
                S_plus[k, j] += g
                S_minus[k-1, j-1] += g
            end
            _diag_add!(diag, diag_comp, j, -c0 * w)
            _diag_add!(diag, diag_comp, k, -c0_rev * w)
        end
        return nothing
    end

    @inline function upper_row!(j::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
        k_first = j + 2
        k_first <= n_plus && upper_pair_scalar!(j, k_first, diag, diag_comp)
        k = j + 3
        while k <= h
            upper_pair_scalar!(j, k, diag, diag_comp)
            k += 1
        end
        k_first < n_plus && upper_pair_scalar!(j, n_plus, diag, diag_comp)
        return nothing
    end

    # Upper-upper pairs (1 <= j < k <= h+1, k >= j+2); round-robin row assignment balances triangular work.
    if use_threads
        Threads.@threads for tid in 1:nt
            local diag_t = diag_bufs[tid]
            local diag_comp_t = diag_comp_bufs[tid]
            for j in tid:nt:(h-1)
                upper_row!(j, diag_t, diag_comp_t)
            end
        end
    else
        for j in 1:(h-1)
            upper_row!(j, diag_bufs[1], diag_comp_bufs[1])
        end
    end

    @inline function lower_row!(j::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
        # Self-reflected pair (j, σ(j))
        k_self = mtheta + 2 - j
        w_self = _simpson_weight(k_self - j, mtheta, dtheta)
        G_n0, cn0, c00 = green(x_all[j], z_all[j], x_all[k_self], z_all[k_self], dx_grid[k_self], dz_grid[k_self], n; gamma_prefactor, pn_cache)
        @inbounds begin
            D_plus_block[j, j] += cn0 * w_self
            D_minus_block[j-1, j-1] -= cn0 * w_self
            if populate_greenfunction
                g0 = G_n0 * (w_self * inv_2pi)
                S_plus[j, j] += g0
                S_minus[j-1, j-1] -= g0
            end
            _diag_add!(diag, diag_comp, j, -c00 * w_self)
        end

        # Off-diagonal upper-lower pairs: k_low in (h+2):(mtheta+1-j) maps to k' = mtheta + 2 - k_low in (j+1):h.
        k_lo = h + 2
        k_hi = mtheta + 1 - j
        k = k_lo
        @inbounds while k <= k_hi
            kp = mtheta + 2 - k
            w = _simpson_weight(k - j, mtheta, dtheta)
            G_n, cn, c0, cn_rev, c0_rev = _green_self_pair(
                x_all[j], z_all[j], x_all[k], z_all[k],
                dx_grid[k], dz_grid[k], dx_grid[j], dz_grid[j],
                n, gamma_prefactor, pn_cache
            )
            cw = cn * w
            crw = cn_rev * w
            D_plus_block[j, kp] += cw
            D_minus_block[j-1, kp-1] -= cw
            D_plus_block[kp, j] += crw
            D_minus_block[kp-1, j-1] -= crw
            if populate_greenfunction
                g = G_n * (w * inv_2pi)
                S_plus[j, kp] += g
                S_minus[j-1, kp-1] -= g
                S_plus[kp, j] += g
                S_minus[kp-1, j-1] -= g
            end
            _diag_add!(diag, diag_comp, j, -c0 * w)
            _diag_add!(diag, diag_comp, kp, -c0_rev * w)
            k += 1
        end
        return nothing
    end

    # Upper-lower pairs (2 <= j <= k' <= h), separated from upper-upper pass for race-free updates.
    if use_threads
        Threads.@threads for tid in 1:nt
            local diag_t = diag_bufs[tid]
            local diag_comp_t = diag_comp_bufs[tid]
            for j in (1+tid):nt:h
                lower_row!(j, diag_t, diag_comp_t)
            end
        end
    else
        for j in 2:h
            lower_row!(j, diag_bufs[1], diag_comp_bufs[1])
        end
    end

    _reduce_parity_diag!(D_plus_block, D_minus_block, diag_bufs, diag_comp_bufs, h)

    # Singular 8-point Gauss quadrature on representative rows j in 1:(h+1).
    @inline function singular_parity_row!(j::Int)
        return _singular_gauss_row_parity!(
            D_plus_block, D_minus_block, S_plus, S_minus, j,
            x_all[j], z_all[j], theta_grid[j],
            mtheta, h, dtheta, inv_2pi, n, gamma_prefactor, pn_cache,
            spline_x, spline_z, d1_spline_x, d1_spline_z,
            stencils_left, stencils_right, log_correction_array,
            populate_greenfunction, !is_wall
        )
    end

    if use_threads
        Threads.@threads for j in 1:n_plus
            singular_parity_row!(j)
        end
    else
        for j in 1:n_plus
            singular_parity_row!(j)
        end
    end

    if is_wall
        D_plus_block .*= -1.0
        D_minus_block .*= -1.0
    end
    if residue != 0.0
        @inbounds for i in 1:n_plus
            D_plus_block[i, i] += residue
        end
        @inbounds for i in 1:n_minus
            D_minus_block[i, i] += residue
        end
    end
    return nothing
end

"""
    _compute_2D_cross_blocks_parity!(D_plus, D_minus, S_plus, S_minus, plasma, wall, n; threaded=true)

Assemble the Plasma–Wall and Wall–Plasma 2D kernel blocks directly into the even/odd parity
operators `D_plus`, `D_minus`, `S_plus`, `S_minus`, evaluating half as many cross pairs and singular
rows as `_compute_2D_cross_blocks!`.
"""
function _compute_2D_cross_blocks_parity!(
    D_plus::AbstractMatrix{Float64},
    D_minus::AbstractMatrix{Float64},
    S_plus::AbstractMatrix{Float64},
    S_minus::AbstractMatrix{Float64},
    plasma::PlasmaGeometry,
    wall::WallGeometry,
    n::Int;
    threaded::Bool=true
)
    mtheta = length(plasma.x)
    h = mtheta ÷ 2
    n_plus = h + 1
    n_minus = h - 1
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    spline_xp, spline_zp, d1_spline_xp, d1_spline_zp, dxp_grid, dzp_grid =
        _source_contour_splines(plasma.x, plasma.z, theta_grid)
    spline_xw, spline_zw, d1_spline_xw, d1_spline_zw, dxw_grid, dzw_grid =
        _source_contour_splines(wall.x, wall.z, theta_grid)
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    xp_all, zp_all = plasma.x, plasma.z
    xw_all, zw_all = wall.x, wall.z

    D_pw_p = view(D_plus, 1:n_plus, (n_plus+1):(2n_plus))
    D_wp_p = view(D_plus, (n_plus+1):(2n_plus), 1:n_plus)
    D_pw_m = view(D_minus, 1:n_minus, (n_minus+1):(2n_minus))
    D_wp_m = view(D_minus, (n_minus+1):(2n_minus), 1:n_minus)

    fill!(S_plus, 0.0)
    fill!(S_minus, 0.0)

    use_threads = threaded && Utilities._use_threads()
    nt = use_threads ? min(Threads.nthreads(), n_plus) : 1
    diag_wp_bufs = [zeros(Float64, n_plus) for _ in 1:nt]
    diag_wp_comp_bufs = [zeros(Float64, n_plus) for _ in 1:nt]

    @inline function cross_fixed_scalar!(j::Int, k::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        d = mod(k - j, mtheta)
        w = _simpson_weight(d, mtheta, dtheta)
        G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_cross_pair(
            xp_all[j], zp_all[j], xw_all[k], zw_all[k],
            dxp_grid[j], dzp_grid[j], dxw_grid[k], dzw_grid[k],
            n, gamma_prefactor, pn_cache
        )
        @inbounds if k == 1 || k == n_plus
            D_pw_p[j, k] += cn_pw * w
            D_pw_p[j, j] -= c0_pw * w
            D_wp_p[k, j] += cn_wp * w
            S_plus[k, j] += G_n * (w * inv_2pi)
            _diag_add!(diag_wp, diag_wp_comp, k, -c0_wp * w)
        else
            D_pw_p[j, k] += _PARITY_SQRT2 * cn_pw * w
            D_pw_p[j, j] -= 2.0 * c0_pw * w
            D_wp_p[k, j] += _PARITY_SQRT2 * cn_wp * w
            S_plus[k, j] += _PARITY_SQRT2 * G_n * (w * inv_2pi)
            _diag_add!(diag_wp, diag_wp_comp, k, -c0_wp * w)
        end
        return nothing
    end

    @inline function cross_fixed_range!(j::Int, k1::Int, k2::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        k = k1
        while k <= k2
            cross_fixed_scalar!(j, k, diag_wp, diag_wp_comp)
            k += 1
        end
        return nothing
    end

    @inline function cross_paired_scalar!(j::Int, k::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        d = mod(k - j, mtheta)
        w = _simpson_weight(d, mtheta, dtheta)
        G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_cross_pair(
            xp_all[j], zp_all[j], xw_all[k], zw_all[k],
            dxp_grid[j], dzp_grid[j], dxw_grid[k], dzw_grid[k],
            n, gamma_prefactor, pn_cache
        )
        @inbounds begin
            c0_pw_w = c0_pw * w
            D_pw_p[j, j] -= c0_pw_w
            D_pw_m[j-1, j-1] -= c0_pw_w
            if k == 1 || k == n_plus
                D_pw_p[j, k] += _PARITY_SQRT2 * cn_pw * w
                D_wp_p[k, j] += _PARITY_SQRT2 * cn_wp * w
                S_plus[k, j] += _PARITY_SQRT2 * G_n * (w * inv_2pi)
                _diag_add!(diag_wp, diag_wp_comp, k, -2.0 * c0_wp * w)
            elseif k <= h
                pw_v = cn_pw * w
                wp_v = cn_wp * w
                g_v = G_n * (w * inv_2pi)
                D_pw_p[j, k] += pw_v
                D_pw_m[j-1, k-1] += pw_v
                D_wp_p[k, j] += wp_v
                D_wp_m[k-1, j-1] += wp_v
                S_plus[k, j] += g_v
                S_minus[k-1, j-1] += g_v
                _diag_add!(diag_wp, diag_wp_comp, k, -c0_wp * w)
            else
                kp = mtheta + 2 - k
                pw_v = cn_pw * w
                wp_v = cn_wp * w
                g_v = G_n * (w * inv_2pi)
                D_pw_p[j, kp] += pw_v
                D_pw_m[j-1, kp-1] -= pw_v
                D_wp_p[kp, j] += wp_v
                D_wp_m[kp-1, j-1] -= wp_v
                S_plus[kp, j] += g_v
                S_minus[kp-1, j-1] -= g_v
                _diag_add!(diag_wp, diag_wp_comp, kp, -c0_wp * w)
            end
        end
        return nothing
    end

    @inline function cross_paired_range!(j::Int, k1::Int, k2::Int, is_lower::Bool, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        k = k1
        while k <= k2
            cross_paired_scalar!(j, k, diag_wp, diag_wp_comp)
            k += 1
        end
        return nothing
    end

    @inline function cross_parity_row!(j::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        if j == 1
            3 <= n_plus && cross_fixed_scalar!(1, 3, diag_wp, diag_wp_comp)
            4 <= h && cross_fixed_range!(1, 4, h, diag_wp, diag_wp_comp)
            n_plus > 3 && cross_fixed_scalar!(1, n_plus, diag_wp, diag_wp_comp)
        elseif j == n_plus
            cross_fixed_scalar!(n_plus, 1, diag_wp, diag_wp_comp)
            2 <= h - 2 && cross_fixed_range!(n_plus, 2, h - 2, diag_wp, diag_wp_comp)
            h - 1 >= 2 && cross_fixed_scalar!(n_plus, h - 1, diag_wp, diag_wp_comp)
        else
            j >= 3 && cross_paired_scalar!(j, 1, diag_wp, diag_wp_comp)
            2 <= j - 3 && cross_paired_range!(j, 2, j - 3, false, diag_wp, diag_wp_comp)
            j - 2 >= 2 && cross_paired_scalar!(j, j - 2, diag_wp, diag_wp_comp)

            j + 2 <= h && cross_paired_scalar!(j, j + 2, diag_wp, diag_wp_comp)
            j + 3 <= h && cross_paired_range!(j, j + 3, h, false, diag_wp, diag_wp_comp)
            j <= h - 1 && cross_paired_scalar!(j, n_plus, diag_wp, diag_wp_comp)

            k_lo = h + 2
            k_hi = mtheta
            if k_lo <= k_hi
                if j == h
                    cross_paired_scalar!(j, k_lo, diag_wp, diag_wp_comp)
                    k_lo += 1
                end
                if j == 2 && k_lo <= k_hi
                    cross_paired_scalar!(j, k_hi, diag_wp, diag_wp_comp)
                    k_hi -= 1
                end
                k_lo <= k_hi && cross_paired_range!(j, k_lo, k_hi, true, diag_wp, diag_wp_comp)
            end
        end
        return nothing
    end

    if use_threads
        Threads.@threads for tid in 1:nt
            local diag_t = diag_wp_bufs[tid]
            local diag_comp_t = diag_wp_comp_bufs[tid]
            for j in tid:nt:n_plus
                cross_parity_row!(j, diag_t, diag_comp_t)
            end
        end
    else
        for j in 1:n_plus
            cross_parity_row!(j, diag_wp_bufs[1], diag_wp_comp_bufs[1])
        end
    end

    _reduce_parity_diag!(D_wp_p, D_wp_m, diag_wp_bufs, diag_wp_comp_bufs, h)

    @inline function singular_pw_parity_row!(j::Int)
        return _singular_gauss_row_parity!(
            D_pw_p, D_pw_m, nothing, nothing, j,
            xp_all[j], zp_all[j], theta_grid[j],
            mtheta, h, dtheta, inv_2pi, n, gamma_prefactor, pn_cache,
            spline_xw, spline_zw, d1_spline_xw, d1_spline_zw,
            stencils_left, stencils_right, nothing, false, false
        )
    end

    @inline function singular_wp_parity_row!(k::Int)
        return _singular_gauss_row_parity!(
            D_wp_p, D_wp_m, S_plus, S_minus, k,
            xw_all[k], zw_all[k], theta_grid[k],
            mtheta, h, dtheta, inv_2pi, n, gamma_prefactor, pn_cache,
            spline_xp, spline_zp, d1_spline_xp, d1_spline_zp,
            stencils_left, stencils_right, nothing, true, false
        )
    end

    if use_threads
        Threads.@threads for j in 1:n_plus
            singular_pw_parity_row!(j)
            singular_wp_parity_row!(j)
        end
    else
        for j in 1:n_plus
            singular_pw_parity_row!(j)
            singular_wp_parity_row!(j)
        end
    end

    D_pw_p .*= -1.0
    D_pw_m .*= -1.0
    @inbounds for i in 1:n_plus
        D_pw_p[i, i] -= 2.0
    end
    @inbounds for i in 1:n_minus
        D_pw_m[i, i] -= 2.0
    end
    return nothing
end
