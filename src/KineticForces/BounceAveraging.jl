"""
    BounceAveraging

Bounce-averaging infrastructure for GAR NTV calculations.
Computes bounce-averaged frequencies (ωb, ωd) and perturbation action (|δJ|²)
as functions of pitch angle λ. For kinetic matrix methods, also computes
bounce-averaged W_μ, W_E vectors and their outer products.

Reference: Logan et al., Phys. Plasmas 20, 122507 (2013). Follows the GAR bounce loop of Fortran torque.F90.
"""

# Guard against a non-terminating spline cell walk; θ grids are O(10²) cells.
const MAX_SPLINE_CELLS = 100_000
# Stationary points closer than this in θ are the same root seen from both sides
# of a cell boundary.
const EXTREMUM_MERGE_TOL = 1e-12
# Cells a hinted cell search may step before falling back to bisection.
const HINT_STEP_BUDGET = 8
# Slack on the root-count tests below. Generous by design: a wrongly admitted repeated
# root is a near-touch at a stationary point, which the monotone-window filter rejects.
const ROOT_COUNT_TOL = 64 * eps(Float64)
# Re-anchor the contiguous-mfac cis recurrence this often (matrix path).
const _CIS_REANCHOR_STRIDE = 16
# Tile width for SIMD real-split Clenshaw Fourier evaluation (two AVX-512 registers).
const _CLENSHAW_TILE = 16
# Above this mode count, switch from standard 2*cos Clenshaw to branchless Reinsch Clenshaw
# so O(mpert^2 * eps) cancellation near θ ≈ 0, 0.5, 1 stays < 2e-14 even at mpert >= 129.
const _CLENSHAW_STANDARD_MAX_MPERT = 48
# Positive fast-path activation counter for direct 4-channel uniform periodic `tspl` eval.
const _TSPL_4CH_HITS = Threads.Atomic{Int}(0)
_reset_tspl_4ch_hits!() = (_TSPL_4CH_HITS[] = 0)

# ============================================================================
# BounceData struct
# ============================================================================

"""
    BounceData

Bounce-averaged quantities as functions of pitch angle λ, produced by `bounce_harmonic` and
consumed by the pitch integration.

## Fields

  - `nlmda`, `lambda`: number of pitch-angle points and the λ grid
  - `sigma`: 0 trapped, 1 passing, per λ
  - `wb`, `wd`: bounce frequency ωb(λ) and precession drift ωd(λ), in rad/s
  - `dJdJ`: ωb|δJ|²/ro² per λ (real; scalar torque path)
  - `wmats_vs_lambda`: packed W outer products, `(nlmda, nqty_matrix(mpert))`, in the 3-Hermitian-triangle +
    3-full-block layout of `nqty_matrix` (Logan 2015 Eqs 7.30–7.35); `nothing` on the scalar path
"""
struct BounceData
    nlmda::Int
    lambda::Vector{Float64}
    sigma::Vector{Int}
    wb::Vector{Float64}
    wd::Vector{Float64}
    dJdJ::Vector{Float64}
    wmats_vs_lambda::Union{Nothing,Matrix{ComplexF64}}
end

"""
    BounceGeometry

The bounce-harmonic-independent part of the bounce averaging at one (ψ, n): per λ, the orbit's θ
sub-grid samples that every ℓ reuses. Produced by `compute_bounce_geometry`, consumed by
`bounce_harmonic`, which adds the ℓ-dependent phase and reduces to a `BounceData`.

## Fields

  - `nlmda`, `lambda`, `sigma`: the λ grid, as in `BounceData`
  - `wb`, `wd`: bounce and precession frequencies, in rad/s
  - `wbbar::Vector{Float64}`: normalized bounce frequency per λ (`wb = wbbar·bhat`)
  - `wdbar::Vector{Float64}`: normalized precession frequency per λ (`wd = wdbar·dhat`)
  - `total_wb::Vector{Float64}`: full bounce-action integral per λ, the phase normalization
  - `fsi_wb::Matrix{Float64}`: `ntheta × nlmda` cumulative bounce action along the orbit
  - `jvtheta::Matrix{ComplexF64}`: `ntheta × nlmda` action integrand samples
  - `wmu_mt`, `wen_mt`: `mpert × ntheta × nlmda` W_μ, W_E samples (matrix path, else `nothing`)
  - `valid::Vector{Bool}`: false where the bounce integral degenerated; every output of that λ is zero
"""
struct BounceGeometry
    nlmda::Int
    lambda::Vector{Float64}
    sigma::Vector{Int}
    wb::Vector{Float64}
    wd::Vector{Float64}
    wbbar::Vector{Float64}
    wdbar::Vector{Float64}
    total_wb::Vector{Float64}
    fsi_wb::Matrix{Float64}
    jvtheta::Matrix{ComplexF64}
    wmu_mt::Union{Nothing,Array{ComplexF64,3}}
    wen_mt::Union{Nothing,Array{ComplexF64,3}}
    valid::Vector{Bool}
end


# ============================================================================
# Packed layout for kinetic matrix per-λ storage
# ============================================================================
# Of the six Logan-2015 matrices (Eqs 7.30–7.35), A = W_Z†W_Z, D = W_X†W_X,
# and H = W_Y†W_Y are Hermitian; B = W_Z†W_X, C = W_Z†W_Y, E = W_X†W_Y are not.
# We store only the upper triangle (i ≤ j) for the three Hermitian blocks and
# the full mpert² for the three non-Hermitian blocks. Block packing order:
# A-tri, D-tri, H-tri, B-full, C-full, E-full.

"""
Number of packed complex entries per λ for the 6 kinetic matrices.
"""
@inline nqty_matrix(mpert::Int) = 3 * (mpert * (mpert + 1)) ÷ 2 + 3 * mpert^2

"""
Upper-triangle index (1 ≤ i ≤ j ≤ mpert) within a triangular block.
"""
@inline _tri_idx(i::Int, j::Int) = (j * (j - 1)) ÷ 2 + i

"""
Full-block index (column-major) within a non-Hermitian block.
"""
@inline _full_idx(i::Int, j::Int, mpert::Int) = (j - 1) * mpert + i


# ============================================================================
# Grid generation
# ============================================================================

"""
    powspace(xmin, xmax, pow, num, endpoints) → (points, weights)

Generate a grid with power-law concentration near endpoints.
Port of Fortran `powspace_sub` from equil/grid.f90.

# Arguments

  - `xmin, xmax`: Grid bounds
  - `pow::Int`: Power of grid concentration (higher = more refined near edges)
  - `num::Int`: Number of grid points
  - `endpoints::String`: Where to concentrate: "lower", "upper", or "both"

# Returns

  - `points::Vector{Float64}`: Grid point locations
  - `weights::Vector{Float64}`: Derivatives dx/dnorm (integration weights)
"""
function powspace(xmin::Float64, xmax::Float64, pow::Int, num::Int, endpoints::String)
    if xmax <= xmin
        error("powspace: xmax ($xmax) must be greater than xmin ($xmin)")
    end
    if !(endpoints in ("lower", "upper", "both"))
        error("powspace: invalid endpoints '$endpoints' — use lower, upper, or both")
    end

    # The unit-interval grid depends only on (pow, num, endpoints); map it onto the request.
    u_pts, u_wts = _powspace_unit(pow, num, endpoints)
    span = xmax - xmin
    points = Vector{Float64}(undef, num)
    weights = Vector{Float64}(undef, num)
    @inbounds for i in 1:num
        points[i] = xmin + span * u_pts[i]
        weights[i] = span * u_wts[i]
    end
    return points, weights
end

# Unit-interval [0,1] grids, immutable once built and shared read-only by every caller.
const _POWSPACE_UNIT_CACHE = Dict{Tuple{Int,Int,String},Tuple{Vector{Float64},Vector{Float64}}}()
const _POWSPACE_CACHE_LOCK = ReentrantLock()

"""
    _powspace_unit(pow, num, endpoints) → (u_pts, u_wts)

Cached `powspace(0, 1, pow, num, endpoints)`. The returned arrays must never be mutated.
"""
function _powspace_unit(pow::Int, num::Int, endpoints::String)
    lock(_POWSPACE_CACHE_LOCK) do
        get!(_POWSPACE_UNIT_CACHE, (pow, num, endpoints)) do
            # Linear base grid in [-1,1], [0,1], or [-1,0]
            x = if endpoints == "lower"
                collect(range(-1.0, 0.0; length=num))
            elseif endpoints == "upper"
                collect(range(0.0, 1.0; length=num))
            elseif endpoints == "both"
                collect(range(-1.0, 1.0; length=num))
            else
                error("powspace: invalid endpoints '$endpoints' — use lower, upper, or both")
            end

            # Concentration weight: |(x-1)(x+1)|^pow
            weights = abs.((x .- 1.0) .* (x .+ 1.0)) .^ pow

            # Antiderivative of |(1-x²)|^pow — analytic for pow ≤ 9
            points = _powspace_antideriv(x, pow)

            # Stretch to the unit range [0, 1].
            deltay = points[end] - points[1]
            scale = 1.0 / deltay
            points .= points .* scale
            weights .= weights .* scale
            points .= points .- points[1]
            weights .= weights .* (x[end] - x[1])
            (points, weights)
        end
    end
end

"""
    _fill_powspace!(points, weights, xmin, xmax, pow, endpoints)

Fill pre-allocated grid buffers from the cached unit grid, avoiding per-λ allocation.
"""
function _fill_powspace!(points::Vector{Float64}, weights::Vector{Float64},
    xmin::Float64, xmax::Float64, pow::Int, endpoints::String)
    u_pts, u_wts = _powspace_unit(pow, length(points), endpoints)
    span = xmax - xmin
    @inbounds for i in eachindex(points)
        points[i] = xmin + span * u_pts[i]
        weights[i] = span * u_wts[i]
    end
    return nothing
end

"""
    _powspace_antideriv(x, pow)

Analytic antiderivative of |(1-x²)|^pow for pow 1-9.
Matches Fortran powspace_sub cases exactly.
"""
function _powspace_antideriv(x::Vector{Float64}, pow::Int)
    if pow == 1
        return @. -x + x^3 / 3
    elseif pow == 2
        return @. x - (2x^3) / 3 + x^5 / 5
    elseif pow == 3
        return @. -x + x^3 - (3x^5) / 5 + x^7 / 7
    elseif pow == 4
        return @. x - (4x^3) / 3 + (6x^5) / 5 - (4x^7) / 7 + x^9 / 9
    elseif pow == 5
        return @. -x + (5x^3) / 3 - 2x^5 + (10x^7) / 7 - (5x^9) / 9 + x^11 / 11
    elseif pow == 6
        return @. x - 2x^3 + 3x^5 - (20x^7) / 7 + (5x^9) / 3 - (6x^11) / 11 + x^13 / 13
    elseif pow == 7
        return @. -x + (7x^3) / 3 - (21x^5) / 5 + 5x^7 - (35x^9) / 9 + (21x^11) / 11 - (7x^13) / 13 + x^15 / 15
    elseif pow == 8
        return @. x - (8x^3) / 3 + (28x^5) / 5 - 8x^7 + (70x^9) / 9 - (56x^11) / 11 + (28x^13) / 13 - (8x^15) / 15 + x^17 / 17
    elseif pow == 9
        return @. -x + 3x^3 - (36x^5) / 5 + 12x^7 - 14x^9 + (126x^11) / 11 - (84x^13) / 13 + (12x^15) / 5 - (9x^17) / 17 + x^19 / 19
    else
        error("powspace: pow=$pow not in analytic database (1-9)")
    end
end


# ============================================================================
# Core bounce averaging
# ============================================================================

"""
    _EquilOrbitGeometry

Perturbation- and species-independent bounce orbit geometry at one `(ψ, n, method_char, wdfac)`,
reusable across multiple perturbations (e.g. `kf_full` and `kf_res` at the same `Δω` in
`NTVLimits.efc_couplings`). Captures `lambda`, `sigma`, `(wbbar, wdbar)`, `total_wb`, `valid`,
cumulative bounce action `fsi_wb`, trapped orbit turning points `(orbit_t1, orbit_t2)`, and the
passing-orbit invariant arrays so a second perturbation at the same `(ψ, n)` skips surface setup,
bounce-point root finding, `g_wb`/`g_wd` sampling, and cumulative action integration bit-for-bit.
"""
struct _EquilOrbitGeometry
    surf_geom::Any
    nlmda::Int
    ntheta::Int
    lambda::Vector{Float64}
    sigma::Vector{Int}
    wbbar::Vector{Float64}
    wdbar::Vector{Float64}
    total_wb::Vector{Float64}
    valid::Vector{Bool}
    fsi_wb::Matrix{Float64}
    orbit_t1::Vector{Float64}
    orbit_t2::Vector{Float64}
    has_passing::Bool
    pass_tdt_pts::Vector{Float64}
    pass_tdt_wts::Vector{Float64}
    pass_B::Vector{Float64}
    pass_Bvpar::Vector{Float64}
    pass_jac::Vector{Float64}
    pass_phase::Vector{ComplexF64}
end

"""
    compute_bounce_data(psi, n, l, q, bo, bmax, bmin, theta_bmax,
                        tspl, B_vpar, mfac, chi1, ro, dbob_m_f, divx_m_f,
                        divxfac, wdfac, mass, chrg, T_s, method;
                        nlmda=128, ntheta=128,
                        smat=nothing, tmat=nothing, xmat=nothing,
                        ymat=nothing, zmat=nothing) → BounceData

Compute bounce-averaged quantities as functions of pitch angle λ for bounce harmonic `l`:
`compute_bounce_geometry` followed by `bounce_harmonic`. A caller looping over harmonics should build the
geometry once and call `bounce_harmonic` per ℓ.

# Arguments

  - `psi`: Normalized poloidal flux
  - `n`: Toroidal mode number
  - `l`: Bounce harmonic number
  - `q`: Safety factor at this ψ
  - `bo`: On-axis toroidal field [T]
  - `bmax, bmin`: Max/min of B(θ) at this ψ
  - `theta_bmax`: θ location of Bmax (nodal knot; the passing-transit start)
  - `tspl`: Periodic poloidal interpolant: tspl(θ) → [B, dB/dψ, dB/dθ, J, dJ/dψ]
  - `B_vpar`: Periodic cubic of B(θ) used for v_par and the bounce-point roots
  - `mfac`: Poloidal mode numbers `mlow:mhigh`
  - `chi1`: 2π·ψ₀ flux normalization
  - `ro`: Major radius [m]
  - `dbob_m_f`: δB/B Fourier modes at this ψ (ComplexF64 vector, length mpert)
  - `divx_m_f`: ∇·ξ⊥ Fourier modes at this ψ (ComplexF64 vector, length mpert)
  - `divxfac, wdfac`: Scaling factors
  - `mass`: Particle mass [kg]
  - `chrg`: Particle charge [C]
  - `T_s`: Species temperature at this ψ [J]
  - `method`: Method string (first char: f/t/p determines λ range)

# Keyword Arguments

  - `nlmda`: Number of pitch angle grid points (default 128)
  - `ntheta`: Number of poloidal grid points per bounce (default 128)
  - `smat, tmat, xmat, ymat, zmat`: Geometric matrices (mpert×mpert) for kinetic matrix path
  - `surface_field`: Prebuilt `_surface_b_field(B_vpar)`, shared across the harmonics of a surface
"""
function compute_bounce_data(
    psi::Float64, n::Int, l::Int, q::Float64,
    bo::Float64, bmax::Float64, bmin::Float64,
    theta_bmax::Float64,
    tspl, B_vpar, mfac::Vector{Int}, chi1::Float64, ro::Float64,
    dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, wdfac::Float64,
    mass::Float64, chrg::Float64,
    T_s::Float64, method::String;
    nlmda::Int=128, ntheta::Int=128,
    smat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    tmat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    xmat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    ymat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    zmat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    surface_field=nothing
)
    if isnothing(smat)
        mpert = length(mfac)
        scr = _checkout_bounce_scratch!(ntheta, mpert, false)
        ok = false
        try
            fsi_view, jv_view = _ensure_scratch_orbit_mats!(scr, ntheta, nlmda)
            lambda, sigma_arr, wb_arr, wd_arr, wbbar_arr, wdbar_arr, total_wb_arr, valid =
                _compute_bounce_geometry_into!(
                    fsi_view, jv_view, nothing, nothing,
                    psi, n, q, bo, bmax, bmin, theta_bmax,
                    tspl, B_vpar, mfac, chi1, ro, dbob_m_f, divx_m_f, divxfac, wdfac,
                    mass, chrg, T_s, method, nlmda, ntheta, false, surface_field, scr,
                    nothing, nothing)
            dJdJ_arr = zeros(Float64, nlmda)
            for ilmda in 1:nlmda
                valid[ilmda] || continue
                sigma = sigma_arr[ilmda]
                lnq = l + sigma * n * q
                dJdJ_val, _ = _bounce_harmonic_tail(
                    view(fsi_view, :, ilmda), view(jv_view, :, ilmda),
                    nothing, nothing,
                    total_wb_arr[ilmda], wbbar_arr[ilmda], lnq, sigma, ro,
                    mpert, nothing, nothing, nothing, nothing, nothing, scr)
                dJdJ_arr[ilmda] = dJdJ_val
            end
            ok = true
            return BounceData(nlmda, lambda, sigma_arr, wb_arr, wd_arr, dJdJ_arr, nothing)
        finally
            ok && _checkin_bounce_scratch!(ntheta, mpert, false, scr)
        end
    end
    geometry = compute_bounce_geometry(
        psi, n, q, bo, bmax, bmin, theta_bmax,
        tspl, B_vpar, mfac, chi1, ro, dbob_m_f, divx_m_f, divxfac, wdfac,
        mass, chrg, T_s, method;
        nlmda, ntheta, do_matrices=true, surface_field)
    return bounce_harmonic(geometry, l, n, q, ro, length(mfac); smat, tmat, xmat, ymat, zmat)
end

function _compute_bounce_geometry_into!(
    fsi_wb::AbstractMatrix{Float64},
    jvtheta::AbstractMatrix{ComplexF64},
    wmu_mt::Union{Nothing,Array{ComplexF64,3}},
    wen_mt::Union{Nothing,Array{ComplexF64,3}},
    psi::Float64, n::Int, q::Float64,
    bo::Float64, bmax::Float64, bmin::Float64,
    theta_bmax::Float64,
    tspl, B_vpar, mfac::Vector{Int}, chi1::Float64, ro::Float64,
    dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, wdfac::Float64,
    mass::Float64, chrg::Float64,
    T_s::Float64, method::String,
    nlmda::Int, ntheta::Int, do_matrices::Bool,
    surface_field, scr,
    orbit_t1_out::Union{Nothing,Vector{Float64}},
    orbit_t2_out::Union{Nothing,Vector{Float64}}
)
    mpert = length(mfac)
    has_perturbation = any(!iszero, dbob_m_f) || any(!iszero, divx_m_f)
    is_contig_mfac = !isempty(mfac) &&
                     all(i -> mfac[i] == mfac[1] + i - 1, eachindex(mfac))
    vpar_source = _tspl_matches_bvpar(tspl, B_vpar) ? nothing : B_vpar
    tspl_fast = _prepare_tspl_4ch!(scr, tspl)

    bf = surface_field === nothing ? _surface_b_field(B_vpar) : surface_field
    bpts_buf = scr.bpts_buf
    empty!(bpts_buf)
    nhints = length(bf.theta) + 1
    hints = scr.hints_buf
    length(hints) < nhints && resize!(hints, nhints)
    @inbounds for k in 1:nhints
        hints[k] = 1
    end

    lmdatpb = bo / bmax
    lmdamax = bo / bmin
    method_char = method[1]
    lambda = _build_lambda_grid(method_char, lmdatpb, lmdamax, nlmda)

    wb_arr = zeros(Float64, nlmda)
    wd_arr = zeros(Float64, nlmda)
    wbbar_arr = zeros(Float64, nlmda)
    wdbar_arr = zeros(Float64, nlmda)
    total_wb_arr = zeros(Float64, nlmda)
    sigma_arr = zeros(Int, nlmda)
    valid = falses(nlmda)

    bhat = sqrt(2 * T_s / mass) / ro
    dhat = (T_s / chrg) / (bo * ro^2)
    passing_cached = false

    for ilmda in 1:nlmda
        lmda = lambda[ilmda]
        sigma = lmda > lmdatpb ? 0 : 1
        sigma_arr[ilmda] = sigma

        if sigma == 1
            if !passing_cached
                _fill_powspace!(scr.pass_tdt_pts, scr.pass_tdt_wts, theta_bmax, theta_bmax + 1.0, 2, "both")
                _prepare_passing_cache!(scr, n, q, tspl, mfac, dbob_m_f, divx_m_f, divxfac,
                    has_perturbation, is_contig_mfac, mpert, do_matrices, vpar_source, tspl_fast)
                passing_cached = true
            end
            if orbit_t1_out !== nothing
                @inbounds orbit_t1_out[ilmda] = theta_bmax
                @inbounds orbit_t2_out[ilmda] = theta_bmax + 1.0
            end
            total_wb, total_wd = _bounce_samples_passing!(
                view(fsi_wb, :, ilmda), view(jvtheta, :, ilmda),
                do_matrices ? view(wmu_mt, :, :, ilmda) : nothing,
                do_matrices ? view(wen_mt, :, :, ilmda) : nothing,
                lmda, bo, chi1, has_perturbation, mpert, scr)
        else
            t1, t2 = _find_bounce_points_and_grid(
                lmda, bo, sigma, B_vpar, theta_bmax, psi, ntheta, bf, bpts_buf, hints)
            if orbit_t1_out !== nothing
                @inbounds orbit_t1_out[ilmda] = t1
                @inbounds orbit_t2_out[ilmda] = t2
            end
            _fill_powspace!(scr.tdt_pts, scr.tdt_wts, t1, t2, 4, "both")
            total_wb, total_wd = _bounce_samples!(
                view(fsi_wb, :, ilmda), view(jvtheta, :, ilmda),
                do_matrices ? view(wmu_mt, :, :, ilmda) : nothing,
                do_matrices ? view(wen_mt, :, :, ilmda) : nothing,
                scr.tdt_pts, scr.tdt_wts, lmda, n, q, bo,
                tspl, chi1, mfac, dbob_m_f, divx_m_f, divxfac,
                has_perturbation, is_contig_mfac, mpert, scr, vpar_source, tspl_fast)
        end

        total_wb ≈ 0.0 && continue
        valid[ilmda] = true
        total_wb_arr[ilmda] = total_wb

        wbbar = ro * twopi / ((2 - sigma) * total_wb)
        wdbar = ro * bo * wdfac * wbbar * 2 * (2 - sigma) * total_wd
        wbbar_arr[ilmda] = wbbar
        wdbar_arr[ilmda] = wdbar
        wb_arr[ilmda] = wbbar * bhat
        wd_arr[ilmda] = wdbar * dhat
    end

    return lambda, sigma_arr, wb_arr, wd_arr, wbbar_arr, wdbar_arr, total_wb_arr, valid
end

"""
    compute_bounce_harmonics_scalar(psi, n, nl, q, bo, bmax, bmin, theta_bmax, tspl, B_vpar,
        mfac, chi1, ro, dbob_m_f, divx_m_f, divxfac, wdfac, mass, chrg, T_s, method;
        nlmda=128, ntheta=128, surface_field=nothing, orbit_geom=nothing, capture_orbit=false,
        surf_geom=nothing)

Fused scalar-path bounce geometry and multi-harmonic (`ℓ ∈ -nl:nl`) reduction reusing pooled
`fsi_wb`/`jvtheta` matrices on `BounceScratch` (eliminating per-surface 384 KiB allocations).
When `orbit_geom` is supplied, reuses its perturbation-independent orbit arrays bit-for-bit;
when `capture_orbit=true`, returns a freshly captured `_EquilOrbitGeometry` for peer reuse.
"""
function compute_bounce_harmonics_scalar(
    psi::Float64, n::Int, nl::Int, q::Float64,
    bo::Float64, bmax::Float64, bmin::Float64,
    theta_bmax::Float64,
    tspl, B_vpar, mfac::Vector{Int}, chi1::Float64, ro::Float64,
    dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, wdfac::Float64,
    mass::Float64, chrg::Float64,
    T_s::Float64, method::String;
    nlmda::Int=128, ntheta::Int=128,
    surface_field=nothing,
    orbit_geom::Union{Nothing,_EquilOrbitGeometry}=nothing,
    capture_orbit::Bool=false,
    surf_geom=nothing,
    need_wb_wd::Bool=true
)
    nl >= 0 || throw(ArgumentError("nl must be >= 0, got $nl"))
    mpert = length(mfac)
    nharm = 2 * nl + 1
    scr = _checkout_bounce_scratch!(ntheta, mpert, false)
    ok = false
    try
        fsi_view, jv_view = _ensure_scratch_orbit_mats!(scr, ntheta, nlmda)
        captured_orbit = nothing

        dJdJ_mat = zeros(Float64, nlmda, nharm)
        if orbit_geom !== nothing && orbit_geom.nlmda == nlmda && orbit_geom.ntheta == ntheta
            lambda = orbit_geom.lambda
            sigma_arr = orbit_geom.sigma
            wbbar_arr = orbit_geom.wbbar
            wdbar_arr = orbit_geom.wdbar
            total_wb_arr = orbit_geom.total_wb
            valid = orbit_geom.valid
            if need_wb_wd
                bhat = sqrt(2 * T_s / mass) / ro
                dhat = (T_s / chrg) / (bo * ro^2)
                wb_arr = wbbar_arr .* bhat
                wd_arr = wdbar_arr .* dhat
            else
                wb_arr = wbbar_arr
                wd_arr = wdbar_arr
            end
            _compute_jvtheta_from_orbit!(
                jv_view, orbit_geom, n, q, bo, tspl, B_vpar, mfac,
                dbob_m_f, divx_m_f, divxfac, scr)
            _bounce_harmonics_scalar_from_arrays!(
                dJdJ_mat, orbit_geom.fsi_wb, jv_view, valid, sigma_arr, total_wb_arr, wbbar_arr,
                nl, n, q, ro, ntheta, scr)
        else
            orbit_t1 = capture_orbit ? Vector{Float64}(undef, nlmda) : nothing
            orbit_t2 = capture_orbit ? Vector{Float64}(undef, nlmda) : nothing
            lambda, sigma_arr, wb_arr, wd_arr, wbbar_arr, wdbar_arr, total_wb_arr, valid =
                _compute_bounce_geometry_into!(
                    fsi_view, jv_view, nothing, nothing,
                    psi, n, q, bo, bmax, bmin, theta_bmax,
                    tspl, B_vpar, mfac, chi1, ro, dbob_m_f, divx_m_f, divxfac, wdfac,
                    mass, chrg, T_s, method, nlmda, ntheta, false, surface_field, scr,
                    orbit_t1, orbit_t2)
            if capture_orbit
                has_pass = any(==(1), sigma_arr)
                captured_orbit = _EquilOrbitGeometry(
                    surf_geom, nlmda, ntheta, lambda, sigma_arr, wbbar_arr, wdbar_arr,
                    total_wb_arr, valid, Matrix{Float64}(fsi_view), orbit_t1, orbit_t2,
                    has_pass,
                    has_pass ? copy(scr.pass_tdt_pts) : Float64[],
                    has_pass ? copy(scr.pass_tdt_wts) : Float64[],
                    has_pass ? copy(scr.pass_B) : Float64[],
                    has_pass ? copy(scr.pass_Bvpar) : Float64[],
                    has_pass ? copy(scr.pass_jac) : Float64[],
                    has_pass ? copy(scr.pass_phase) : ComplexF64[]
                )
            end
            _bounce_harmonics_scalar_from_arrays!(
                dJdJ_mat, fsi_view, jv_view, valid, sigma_arr, total_wb_arr, wbbar_arr,
                nl, n, q, ro, ntheta, scr)
        end
        ok = true
        return (; nlmda, lambda, sigma=sigma_arr, wb=wb_arr, wd=wd_arr,
            wbbar=wbbar_arr, wdbar=wdbar_arr, dJdJ_mat, captured_orbit)
    finally
        ok && _checkin_bounce_scratch!(ntheta, mpert, false, scr)
    end
end

"""
    compute_bounce_geometry(psi, n, q, bo, bmax, bmin, theta_bmax, tspl, B_vpar, mfac, chi1, ro,
                            dbob_m_f, divx_m_f, divxfac, wdfac, mass, chrg, T_s, method;
                            nlmda=128, ntheta=128, do_matrices=false, surface_field=nothing) → BounceGeometry

The bounce-harmonic-independent half of `compute_bounce_data`: for every λ of the grid, locate the
orbit, sample the bounce integrands on its θ sub-grid and integrate them. The harmonic enters only
through the phase `exp(−2πi·lnq·∫J B/v_∥)`, applied by `bounce_harmonic`. Arguments as for
`compute_bounce_data`; `do_matrices` stores the W_μ, W_E samples the kinetic matrix path needs.
"""
function compute_bounce_geometry(
    psi::Float64, n::Int, q::Float64,
    bo::Float64, bmax::Float64, bmin::Float64,
    theta_bmax::Float64,
    tspl, B_vpar, mfac::Vector{Int}, chi1::Float64, ro::Float64,
    dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, wdfac::Float64,
    mass::Float64, chrg::Float64,
    T_s::Float64, method::String;
    nlmda::Int=128, ntheta::Int=128,
    do_matrices::Bool=false,
    surface_field=nothing
)
    mpert = length(mfac)
    scr = _checkout_bounce_scratch!(ntheta, mpert, do_matrices)
    ok = false
    try
        fsi_wb = zeros(Float64, ntheta, nlmda)
        jvtheta = zeros(ComplexF64, ntheta, nlmda)
        wmu_mt = do_matrices ? zeros(ComplexF64, mpert, ntheta, nlmda) : nothing
        wen_mt = do_matrices ? zeros(ComplexF64, mpert, ntheta, nlmda) : nothing
        lambda, sigma_arr, wb_arr, wd_arr, wbbar_arr, wdbar_arr, total_wb_arr, valid =
            _compute_bounce_geometry_into!(
                fsi_wb, jvtheta, wmu_mt, wen_mt,
                psi, n, q, bo, bmax, bmin, theta_bmax,
                tspl, B_vpar, mfac, chi1, ro, dbob_m_f, divx_m_f, divxfac, wdfac,
                mass, chrg, T_s, method, nlmda, ntheta, do_matrices, surface_field, scr,
                nothing, nothing)
        ok = true
        return BounceGeometry(nlmda, lambda, sigma_arr, wb_arr, wd_arr, wbbar_arr, wdbar_arr, total_wb_arr,
            fsi_wb, jvtheta, wmu_mt, wen_mt, valid)
    finally
        ok && _checkin_bounce_scratch!(ntheta, mpert, do_matrices, scr)
    end
end

"""
    bounce_harmonic(geometry::BounceGeometry, l, n, q, ro, mpert;
                    smat=nothing, tmat=nothing, xmat=nothing, ymat=nothing, zmat=nothing) → BounceData

Apply bounce harmonic `l` to a `BounceGeometry`: per λ the phase factor with
`lnq = l + σ·n·q`, the action bounce integral |δJ|², and (matrix path, when the geometric
matrices are given and the geometry carries the W samples) the packed W outer products.
"""
function bounce_harmonic(geometry::BounceGeometry, l::Int, n::Int, q::Float64, ro::Float64, mpert::Int;
    smat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    tmat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    xmat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    ymat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    zmat::Union{Nothing,Matrix{ComplexF64}}=nothing)
    nlmda = geometry.nlmda
    ntheta = size(geometry.fsi_wb, 1)
    do_matrices = !isnothing(smat) && !isnothing(geometry.wmu_mt)
    scr = _checkout_bounce_scratch!(ntheta, mpert, do_matrices)
    ok = false
    try
        dJdJ_arr = zeros(Float64, nlmda)
        wmats_arr = do_matrices ? zeros(ComplexF64, nlmda, nqty_matrix(mpert)) : nothing

        # Harmonic-independent matrix combinations, built once for every λ of this call.
        symat = do_matrices ? 3 * smat + ymat : nothing
        tzmat = do_matrices ? 3 * tmat + zmat : nothing

        for ilmda in 1:nlmda
            geometry.valid[ilmda] || continue
            sigma = geometry.sigma[ilmda]
            lnq = l + sigma * n * q  # effective resonance number

            dJdJ_val, wmats_lmda = _bounce_harmonic_tail(
                view(geometry.fsi_wb, :, ilmda), view(geometry.jvtheta, :, ilmda),
                do_matrices ? view(geometry.wmu_mt, :, :, ilmda) : nothing,
                do_matrices ? view(geometry.wen_mt, :, :, ilmda) : nothing,
                geometry.total_wb[ilmda], geometry.wbbar[ilmda], lnq, sigma, ro,
                mpert, smat, tmat, xmat, symat, tzmat, scr)
            dJdJ_arr[ilmda] = dJdJ_val

            if do_matrices && !isnothing(wmats_lmda)
                @inbounds for iq in eachindex(wmats_lmda)
                    wmats_arr[ilmda, iq] = wmats_lmda[iq]
                end
            end
        end

        ok = true
        return BounceData(nlmda, geometry.lambda, geometry.sigma,
            geometry.wb, geometry.wd, dJdJ_arr, wmats_arr)
    finally
        ok && _checkin_bounce_scratch!(ntheta, mpert, do_matrices, scr)
    end
end

# Re-anchor Chebyshev / outward-cis harmonic recurrences every 12 steps so high-nl drift stays < 5e-14.
const _HARMONIC_REANCHOR_STRIDE = 12

"""
    bounce_harmonics(geometry::BounceGeometry, nl, n, q, ro, mpert;
                     smat=nothing, tmat=nothing, xmat=nothing, ymat=nothing, zmat=nothing) → Vector{BounceData}

Compute all `2*nl + 1` bounce harmonics `ℓ ∈ -nl:nl` (ordered `idx = ℓ + nl + 1`) from one
`BounceGeometry` in a single pass: exploits trapped even symmetry `cos((-ℓ)ϕ) === cos(ℓϕ)` with a
3-term Chebyshev recurrence and passing outward `cis(nq·ϕ)·cis(ϕ)^ℓ` recurrence (re-anchored every
12 harmonics), matching `bounce_harmonic` to `< 1e-13`.
"""
function bounce_harmonics(geometry::BounceGeometry, nl::Int, n::Int, q::Float64, ro::Float64, mpert::Int;
    smat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    tmat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    xmat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    ymat::Union{Nothing,Matrix{ComplexF64}}=nothing,
    zmat::Union{Nothing,Matrix{ComplexF64}}=nothing)::Vector{BounceData}
    nl >= 0 || throw(ArgumentError("nl must be >= 0, got $nl"))
    nlmda = geometry.nlmda
    ntheta = size(geometry.fsi_wb, 1)
    nharm = 2 * nl + 1
    do_matrices = !isnothing(smat) && !isnothing(geometry.wmu_mt)
    scr = _checkout_bounce_scratch!(ntheta, mpert, do_matrices)
    ok = false
    try
        dJdJ_arrs = [zeros(Float64, nlmda) for _ in 1:nharm]
        nqty = do_matrices ? nqty_matrix(mpert) : 0
        wmats_arrs = do_matrices ? [zeros(ComplexF64, nlmda, nqty) for _ in 1:nharm] : nothing
        symat = do_matrices ? 3 * smat + ymat : nothing
        tzmat = do_matrices ? 3 * tmat + zmat : nothing

        int_w = scr.int_w
        wjv_re = scr.bh_wjv_re
        wjv_im = scr.bh_wjv_im
        bh_phi = scr.bh_phi
        bh_c = scr.bh_c
        bh_s = scr.bh_s
        bh_t0 = scr.bh_t0
        bh_t1 = scr.bh_t1
        bh_n0 = scr.bh_n0
        bh_n1 = scr.bh_n1
        nq = Float64(n) * q
        inv_2ro2 = 1.0 / (2.0 * ro * ro)
        center = nl + 1

        for ilmda in 1:nlmda
            geometry.valid[ilmda] || continue
            sigma = geometry.sigma[ilmda]
            total_wb = geometry.total_wb[ilmda]
            wbbar = geometry.wbbar[ilmda]
            fsi = view(geometry.fsi_wb, :, ilmda)
            jv = view(geometry.jvtheta, :, ilmda)

            @inbounds @simd for i in 1:ntheta
                w_i = int_w[i]
                jv_i = jv[i]
                wjv_re[i] = w_i * real(jv_i)
                wjv_im[i] = -w_i * imag(jv_i)
            end

            if !do_matrices
                if sigma == 0
                    # Trapped: lnq = ℓ, cos((-ℓ)ϕ) === cos(ℓϕ), 3-term Chebyshev recurrence.
                    re0 = 0.0
                    im0 = 0.0
                    @inbounds @simd for i in 1:ntheta
                        re0 += wjv_re[i]
                        im0 += wjv_im[i]
                    end
                    dJdJ_arrs[center][ilmda] = wbbar * (4.0 * (re0 * re0 + im0 * im0)) * inv_2ro2

                    if nl >= 1
                        phi_scale = -twopi / (2.0 * total_wb)
                        re1 = 0.0
                        im1 = 0.0
                        @inbounds for i in 1:ntheta
                            phi_i = phi_scale * fsi[i]
                            c_i = cos(phi_i)
                            bh_phi[i] = phi_i
                            bh_c[i] = c_i
                            bh_t0[i] = 1.0
                            bh_t1[i] = c_i
                            re1 = muladd(c_i, wjv_re[i], re1)
                            im1 = muladd(c_i, wjv_im[i], im1)
                        end
                        v1 = wbbar * (4.0 * (re1 * re1 + im1 * im1)) * inv_2ro2
                        dJdJ_arrs[center + 1][ilmda] = v1
                        dJdJ_arrs[center - 1][ilmda] = v1

                        for k in 2:nl
                            rek = 0.0
                            imk = 0.0
                            if k % _HARMONIC_REANCHOR_STRIDE == 0
                                @inbounds for i in 1:ntheta
                                    phi_i = bh_phi[i]
                                    tp = cos((k - 1) * phi_i)
                                    tc = cos(k * phi_i)
                                    bh_t0[i] = tp
                                    bh_t1[i] = tc
                                    rek = muladd(tc, wjv_re[i], rek)
                                    imk = muladd(tc, wjv_im[i], imk)
                                end
                            else
                                @inbounds @simd for i in 1:ntheta
                                    t_next = muladd(2.0 * bh_c[i], bh_t1[i], -bh_t0[i])
                                    bh_t0[i] = bh_t1[i]
                                    bh_t1[i] = t_next
                                    rek = muladd(t_next, wjv_re[i], rek)
                                    imk = muladd(t_next, wjv_im[i], imk)
                                end
                            end
                            vk = wbbar * (4.0 * (rek * rek + imk * imk)) * inv_2ro2
                            dJdJ_arrs[center + k][ilmda] = vk
                            dJdJ_arrs[center - k][ilmda] = vk
                        end
                    end
                elseif sigma == 1
                    # Passing: cis((nq ± k)ϕ) stepped outward from cis(nq·ϕ) by cis(±ϕ).
                    phi_scale = -twopi / total_wb
                    re0 = 0.0
                    im0 = 0.0
                    if nl == 0
                        @inbounds for i in 1:ntheta
                            s0, c0 = sincos(nq * phi_scale * fsi[i])
                            wr = wjv_re[i]
                            wi = wjv_im[i]
                            re0 += wr * c0 - wi * s0
                            im0 += wr * s0 + wi * c0
                        end
                        dJdJ_arrs[1][ilmda] = wbbar * (re0 * re0 + im0 * im0) * inv_2ro2
                    else
                        @inbounds for i in 1:ntheta
                            phi_i = phi_scale * fsi[i]
                            bh_phi[i] = phi_i
                            si, ci = sincos(phi_i)
                            bh_c[i] = ci
                            bh_s[i] = si
                            s0, c0 = sincos(nq * phi_i)
                            bh_t0[i] = c0
                            bh_t1[i] = s0
                            bh_n0[i] = c0
                            bh_n1[i] = s0
                            wr = wjv_re[i]
                            wi = wjv_im[i]
                            re0 += wr * c0 - wi * s0
                            im0 += wr * s0 + wi * c0
                        end
                        dJdJ_arrs[center][ilmda] = wbbar * (re0 * re0 + im0 * im0) * inv_2ro2

                        for k in 1:nl
                            rep = 0.0
                            imp = 0.0
                            ren = 0.0
                            imn = 0.0
                            if k % _HARMONIC_REANCHOR_STRIDE == 0
                                nqp = nq + k
                                nqn = nq - k
                                @inbounds for i in 1:ntheta
                                    phi_i = bh_phi[i]
                                    sp, cp = sincos(nqp * phi_i)
                                    sn, cn = sincos(nqn * phi_i)
                                    bh_t0[i] = cp
                                    bh_t1[i] = sp
                                    bh_n0[i] = cn
                                    bh_n1[i] = sn
                                    wr = wjv_re[i]
                                    wi = wjv_im[i]
                                    rep += wr * cp - wi * sp
                                    imp += wr * sp + wi * cp
                                    ren += wr * cn - wi * sn
                                    imn += wr * sn + wi * cn
                                end
                            else
                                @inbounds @simd for i in 1:ntheta
                                    cr = bh_c[i]
                                    si = bh_s[i]
                                    pr = bh_t0[i]
                                    pi_ = bh_t1[i]
                                    nr = bh_n0[i]
                                    ni = bh_n1[i]
                                    pr_new = muladd(pr, cr, -pi_ * si)
                                    pi_new = muladd(pr, si, pi_ * cr)
                                    nr_new = muladd(nr, cr, ni * si)
                                    ni_new = muladd(ni, cr, -nr * si)
                                    bh_t0[i] = pr_new
                                    bh_t1[i] = pi_new
                                    bh_n0[i] = nr_new
                                    bh_n1[i] = ni_new
                                    wr = wjv_re[i]
                                    wi = wjv_im[i]
                                    rep += wr * pr_new - wi * pi_new
                                    imp += wr * pi_new + wi * pr_new
                                    ren += wr * nr_new - wi * ni_new
                                    imn += wr * ni_new + wi * nr_new
                                end
                            end
                            dJdJ_arrs[center + k][ilmda] = wbbar * (rep * rep + imp * imp) * inv_2ro2
                            dJdJ_arrs[center - k][ilmda] = wbbar * (ren * ren + imn * imn) * inv_2ro2
                        end
                    end
                else
                    for l in -nl:nl
                        dJdJ_val, _ = _bounce_harmonic_tail(
                            fsi, jv, nothing, nothing, total_wb, wbbar,
                            l + sigma * nq, sigma, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                        dJdJ_arrs[l + center][ilmda] = dJdJ_val
                    end
                end
            else
                # Matrix path
                wmu_slice = view(geometry.wmu_mt, :, :, ilmda)
                wen_slice = view(geometry.wen_mt, :, :, ilmda)
                pl = scr.pl
                if sigma == 0
                    # k = 0: pl[i] = 2.0
                    @inbounds @simd for i in 1:ntheta
                        pl[i] = ComplexF64(2.0, 0.0)
                    end
                    d0, w0 = _matrix_harmonic_from_pl!(wmu_slice, wen_slice, wjv_re, wjv_im, pl,
                        wbbar, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                    dJdJ_arrs[center][ilmda] = d0
                    @inbounds for iq in 1:nqty
                        wmats_arrs[center][ilmda, iq] = w0[iq]
                    end

                    if nl >= 1
                        phi_scale = -twopi / (2.0 * total_wb)
                        @inbounds for i in 1:ntheta
                            phi_i = phi_scale * fsi[i]
                            c_i = cos(phi_i)
                            bh_phi[i] = phi_i
                            bh_c[i] = c_i
                            bh_t0[i] = 1.0
                            bh_t1[i] = c_i
                            pl[i] = ComplexF64(2.0 * c_i, 0.0)
                        end
                        d1, w1 = _matrix_harmonic_from_pl!(wmu_slice, wen_slice, wjv_re, wjv_im, pl,
                            wbbar, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                        dJdJ_arrs[center + 1][ilmda] = d1
                        dJdJ_arrs[center - 1][ilmda] = d1
                        wpos = wmats_arrs[center + 1]
                        wneg = wmats_arrs[center - 1]
                        @inbounds for iq in 1:nqty
                            val = w1[iq]
                            wpos[ilmda, iq] = val
                            wneg[ilmda, iq] = val
                        end

                        for k in 2:nl
                            if k % _HARMONIC_REANCHOR_STRIDE == 0
                                @inbounds for i in 1:ntheta
                                    phi_i = bh_phi[i]
                                    tp = cos((k - 1) * phi_i)
                                    tc = cos(k * phi_i)
                                    bh_t0[i] = tp
                                    bh_t1[i] = tc
                                    pl[i] = ComplexF64(2.0 * tc, 0.0)
                                end
                            else
                                @inbounds @simd for i in 1:ntheta
                                    t_next = muladd(2.0 * bh_c[i], bh_t1[i], -bh_t0[i])
                                    bh_t0[i] = bh_t1[i]
                                    bh_t1[i] = t_next
                                    pl[i] = ComplexF64(2.0 * t_next, 0.0)
                                end
                            end
                            dk, wk = _matrix_harmonic_from_pl!(wmu_slice, wen_slice, wjv_re, wjv_im, pl,
                                wbbar, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                            dJdJ_arrs[center + k][ilmda] = dk
                            dJdJ_arrs[center - k][ilmda] = dk
                            wpos = wmats_arrs[center + k]
                            wneg = wmats_arrs[center - k]
                            @inbounds for iq in 1:nqty
                                val = wk[iq]
                                wpos[ilmda, iq] = val
                                wneg[ilmda, iq] = val
                            end
                        end
                    end
                elseif sigma == 1
                    phi_scale = -twopi / total_wb
                    @inbounds for i in 1:ntheta
                        phi_i = phi_scale * fsi[i]
                        bh_phi[i] = phi_i
                        if nl >= 1
                            si, ci = sincos(phi_i)
                            bh_c[i] = ci
                            bh_s[i] = si
                        end
                        s0, c0 = sincos(nq * phi_i)
                        bh_t0[i] = c0
                        bh_t1[i] = s0
                        bh_n0[i] = c0
                        bh_n1[i] = s0
                        pl[i] = ComplexF64(c0, s0)
                    end
                    d0, w0 = _matrix_harmonic_from_pl!(wmu_slice, wen_slice, wjv_re, wjv_im, pl,
                        wbbar, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                    dJdJ_arrs[center][ilmda] = d0
                    @inbounds for iq in 1:nqty
                        wmats_arrs[center][ilmda, iq] = w0[iq]
                    end

                    for k in 1:nl
                        if k % _HARMONIC_REANCHOR_STRIDE == 0
                            nqp = nq + k
                            nqn = nq - k
                            @inbounds for i in 1:ntheta
                                phi_i = bh_phi[i]
                                sp, cp = sincos(nqp * phi_i)
                                sn, cn = sincos(nqn * phi_i)
                                bh_t0[i] = cp
                                bh_t1[i] = sp
                                bh_n0[i] = cn
                                bh_n1[i] = sn
                            end
                        else
                            @inbounds @simd for i in 1:ntheta
                                cr = bh_c[i]
                                si = bh_s[i]
                                pr = bh_t0[i]
                                pi_ = bh_t1[i]
                                nr = bh_n0[i]
                                ni = bh_n1[i]
                                bh_t0[i] = muladd(pr, cr, -pi_ * si)
                                bh_t1[i] = muladd(pr, si, pi_ * cr)
                                bh_n0[i] = muladd(nr, cr, ni * si)
                                bh_n1[i] = muladd(ni, cr, -nr * si)
                            end
                        end
                        @inbounds @simd for i in 1:ntheta
                            pl[i] = ComplexF64(bh_t0[i], bh_t1[i])
                        end
                        dp, wp = _matrix_harmonic_from_pl!(wmu_slice, wen_slice, wjv_re, wjv_im, pl,
                            wbbar, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                        dJdJ_arrs[center + k][ilmda] = dp
                        wpos = wmats_arrs[center + k]
                        @inbounds for iq in 1:nqty
                            wpos[ilmda, iq] = wp[iq]
                        end

                        @inbounds @simd for i in 1:ntheta
                            pl[i] = ComplexF64(bh_n0[i], bh_n1[i])
                        end
                        dn, wn = _matrix_harmonic_from_pl!(wmu_slice, wen_slice, wjv_re, wjv_im, pl,
                            wbbar, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                        dJdJ_arrs[center - k][ilmda] = dn
                        wneg = wmats_arrs[center - k]
                        @inbounds for iq in 1:nqty
                            wneg[ilmda, iq] = wn[iq]
                        end
                    end
                else
                    for l in -nl:nl
                        dJdJ_val, wmats_lmda = _bounce_harmonic_tail(
                            fsi, jv, wmu_slice, wen_slice, total_wb, wbbar,
                            l + sigma * nq, sigma, ro, mpert, smat, tmat, xmat, symat, tzmat, scr)
                        ell_idx = l + center
                        dJdJ_arrs[ell_idx][ilmda] = dJdJ_val
                        @inbounds for iq in 1:nqty
                            wmats_arrs[ell_idx][ilmda, iq] = wmats_lmda[iq]
                        end
                    end
                end
            end
        end

        ok = true
        return BounceData[
            BounceData(nlmda, geometry.lambda, geometry.sigma, geometry.wb, geometry.wd,
                dJdJ_arrs[ell_idx], do_matrices ? wmats_arrs[ell_idx] : nothing)
            for ell_idx in 1:nharm
        ]
    finally
        ok && _checkin_bounce_scratch!(ntheta, mpert, do_matrices, scr)
    end
end


# Scalar-path multi-harmonic reduction directly into `dJdJ_mat[ilmda, ell + nl + 1]`.
function _bounce_harmonics_scalar_from_arrays!(
    dJdJ_mat::Matrix{Float64},
    fsi_wb::AbstractMatrix{Float64},
    jvtheta::AbstractMatrix{ComplexF64},
    valid::AbstractVector{Bool},
    sigma_arr::Vector{Int},
    total_wb_arr::Vector{Float64},
    wbbar_arr::Vector{Float64},
    nl::Int, n::Int, q::Float64, ro::Float64, ntheta::Int, scr
)
    nlmda = length(valid)
    int_w = scr.int_w
    wjv_re = scr.bh_wjv_re
    wjv_im = scr.bh_wjv_im
    bh_phi = scr.bh_phi
    bh_c = scr.bh_c
    bh_s = scr.bh_s
    bh_t0 = scr.bh_t0
    bh_t1 = scr.bh_t1
    bh_n0 = scr.bh_n0
    bh_n1 = scr.bh_n1
    nq = Float64(n) * q
    inv_2ro2 = 1.0 / (2.0 * ro * ro)
    center = nl + 1

    for ilmda in 1:nlmda
        valid[ilmda] || continue
        sigma = sigma_arr[ilmda]
        total_wb = total_wb_arr[ilmda]
        wbbar = wbbar_arr[ilmda]
        fsi = view(fsi_wb, :, ilmda)
        jv = view(jvtheta, :, ilmda)

        @inbounds @simd for i in 1:ntheta
            w_i = int_w[i]
            jv_i = jv[i]
            wjv_re[i] = w_i * real(jv_i)
            wjv_im[i] = -w_i * imag(jv_i)
        end

        if sigma == 0
            re0 = 0.0
            im0 = 0.0
            @inbounds @simd for i in 1:ntheta
                re0 += wjv_re[i]
                im0 += wjv_im[i]
            end
            @inbounds dJdJ_mat[ilmda, center] = wbbar * (4.0 * (re0 * re0 + im0 * im0)) * inv_2ro2

            if nl >= 1
                phi_scale = -twopi / (2.0 * total_wb)
                re1 = 0.0
                im1 = 0.0
                @inbounds for i in 1:ntheta
                    phi_i = phi_scale * fsi[i]
                    c_i = cos(phi_i)
                    bh_phi[i] = phi_i
                    bh_c[i] = c_i
                    bh_t0[i] = 1.0
                    bh_t1[i] = c_i
                    re1 = muladd(c_i, wjv_re[i], re1)
                    im1 = muladd(c_i, wjv_im[i], im1)
                end
                v1 = wbbar * (4.0 * (re1 * re1 + im1 * im1)) * inv_2ro2
                @inbounds dJdJ_mat[ilmda, center + 1] = v1
                @inbounds dJdJ_mat[ilmda, center - 1] = v1

                for k in 2:nl
                    rek = 0.0
                    imk = 0.0
                    if k % _HARMONIC_REANCHOR_STRIDE == 0
                        @inbounds for i in 1:ntheta
                            phi_i = bh_phi[i]
                            tp = cos((k - 1) * phi_i)
                            tc = cos(k * phi_i)
                            bh_t0[i] = tp
                            bh_t1[i] = tc
                            rek = muladd(tc, wjv_re[i], rek)
                            imk = muladd(tc, wjv_im[i], imk)
                        end
                    else
                        @inbounds @simd for i in 1:ntheta
                            t_next = muladd(2.0 * bh_c[i], bh_t1[i], -bh_t0[i])
                            bh_t0[i] = bh_t1[i]
                            bh_t1[i] = t_next
                            rek = muladd(t_next, wjv_re[i], rek)
                            imk = muladd(t_next, wjv_im[i], imk)
                        end
                    end
                    vk = wbbar * (4.0 * (rek * rek + imk * imk)) * inv_2ro2
                    @inbounds dJdJ_mat[ilmda, center + k] = vk
                    @inbounds dJdJ_mat[ilmda, center - k] = vk
                end
            end
        elseif sigma == 1
            phi_scale = -twopi / total_wb
            re0 = 0.0
            im0 = 0.0
            if nl == 0
                @inbounds for i in 1:ntheta
                    s0, c0 = sincos(nq * phi_scale * fsi[i])
                    wr = wjv_re[i]
                    wi = wjv_im[i]
                    re0 += wr * c0 - wi * s0
                    im0 += wr * s0 + wi * c0
                end
                @inbounds dJdJ_mat[ilmda, 1] = wbbar * (re0 * re0 + im0 * im0) * inv_2ro2
            else
                @inbounds for i in 1:ntheta
                    phi_i = phi_scale * fsi[i]
                    bh_phi[i] = phi_i
                    si, ci = sincos(phi_i)
                    bh_c[i] = ci
                    bh_s[i] = si
                    s0, c0 = sincos(nq * phi_i)
                    bh_t0[i] = c0
                    bh_t1[i] = s0
                    bh_n0[i] = c0
                    bh_n1[i] = s0
                    wr = wjv_re[i]
                    wi = wjv_im[i]
                    re0 += wr * c0 - wi * s0
                    im0 += wr * s0 + wi * c0
                end
                @inbounds dJdJ_mat[ilmda, center] = wbbar * (re0 * re0 + im0 * im0) * inv_2ro2

                for k in 1:nl
                    rep = 0.0
                    imp = 0.0
                    ren = 0.0
                    imn = 0.0
                    if k % _HARMONIC_REANCHOR_STRIDE == 0
                        nqp = nq + k
                        nqn = nq - k
                        @inbounds for i in 1:ntheta
                            phi_i = bh_phi[i]
                            sp, cp = sincos(nqp * phi_i)
                            sn, cn = sincos(nqn * phi_i)
                            bh_t0[i] = cp
                            bh_t1[i] = sp
                            bh_n0[i] = cn
                            bh_n1[i] = sn
                            wr = wjv_re[i]
                            wi = wjv_im[i]
                            rep += wr * cp - wi * sp
                            imp += wr * sp + wi * cp
                            ren += wr * cn - wi * sn
                            imn += wr * sn + wi * cn
                        end
                    else
                        @inbounds @simd for i in 1:ntheta
                            cr = bh_c[i]
                            si = bh_s[i]
                            pr = bh_t0[i]
                            pi_ = bh_t1[i]
                            nr = bh_n0[i]
                            ni = bh_n1[i]
                            pr_new = muladd(pr, cr, -pi_ * si)
                            pi_new = muladd(pr, si, pi_ * cr)
                            nr_new = muladd(nr, cr, ni * si)
                            ni_new = muladd(ni, cr, -nr * si)
                            bh_t0[i] = pr_new
                            bh_t1[i] = pi_new
                            bh_n0[i] = nr_new
                            bh_n1[i] = ni_new
                            wr = wjv_re[i]
                            wi = wjv_im[i]
                            rep += wr * pr_new - wi * pi_new
                            imp += wr * pi_new + wi * pr_new
                            ren += wr * nr_new - wi * ni_new
                            imn += wr * ni_new + wi * nr_new
                        end
                    end
                    @inbounds dJdJ_mat[ilmda, center + k] = wbbar * (rep * rep + imp * imp) * inv_2ro2
                    @inbounds dJdJ_mat[ilmda, center - k] = wbbar * (ren * ren + imn * imn) * inv_2ro2
                end
            end
        else
            for l in -nl:nl
                dJdJ_val, _ = _bounce_harmonic_tail(
                    fsi, jv, nothing, nothing, total_wb, wbbar,
                    l + sigma * nq, sigma, ro, 0, nothing, nothing, nothing, nothing, nothing, scr)
                @inbounds dJdJ_mat[ilmda, l + center] = dJdJ_val
            end
        end
    end
    return dJdJ_mat
end

"""
    BounceScratch(ntheta, mpert)

Per-surface scratch for the bounce-averaging inner loops, allocated once per surface in
`compute_bounce_geometry` and `bounce_harmonic` and reused across every λ. Sizes are fixed for a flux surface
(`ntheta` sub-grid points, `mpert` Fourier modes). Buffers the loops populate only
partially are `fill!`-reset per λ.

## Fields

  - `g_wb::Vector{Float64}`: length `ntheta` — bounce-action integrand samples
  - `g_wd::Vector{Float64}`: length `ntheta` — drift integrand samples
  - `cum_wb_arr::Vector{Float64}`: length `ntheta` — cumulative bounce-action integral
  - `jvtheta::Vector{ComplexF64}`: length `ntheta` — action integrand
  - `bj_samples::Vector{ComplexF64}`: length `ntheta` — action bounce-integral samples
  - `wsamp::Vector{ComplexF64}`: length `ntheta` — per-mode W bounce-integral samples
  - `expm::Vector{ComplexF64}`: length `mpert` — Fourier basis at a θ
  - `pl::Vector{ComplexF64}`: length `ntheta` — bounce phase factor
  - `wmu_ba::Vector{ComplexF64}`: length `mpert` — bounce-averaged W_μ
  - `wen_ba::Vector{ComplexF64}`: length `mpert` — bounce-averaged W_E
  - `wmats_lmda::Vector{ComplexF64}`: length `nqty_matrix(mpert)` — packed W outer products
  - `wx`, `wy`, `wz`, `wtmp::Vector{ComplexF64}`: length `mpert` — in-place matrix-path products
  - `tspl_f::Vector{Float64}`: length 5 — in-place tspl(θ) evaluation
  - `tdt_pts`, `tdt_wts::Vector{Float64}`: length `ntheta` — per-λ powspace θ grid
  - `int_w::Vector{Float64}`, `cumint_W::Matrix{Float64}`: precomputed exact-cubic
    quadrature weights on the fixed unit θ-grid (`∫ = int_w·y`, `cumulative = cumint_W·y`);
    shared read-only across surfaces, see `_quadrature_weights`
  - `bpts_buf::Vector{Float64}`, `hints_buf::Vector{Int}`: pooled bounce-point root buffers
  - `tspl_y4`, `tspl_z4::Matrix{Float64}`: `4 × n_pts` packed `(B, dB/dψ, J, dJ/dψ)` spline data
  - `fsi_wb_mat::Matrix{Float64}`, `jvtheta_mat::Matrix{ComplexF64}`: pooled `ntheta × nlmda`
    orbit action arrays for fused scalar harmonic reduction
  - `tr_B`, `tr_jac`, `tr_sv`, `tr_inv_sv`, `tr_dbob`, `tr_divx`, `tr_backfill`: trapped two-pass buffers
  - `cl_*`: 16-lane tile scratch vectors for AVX-512 real-split Clenshaw Fourier evaluation
"""
mutable struct BounceScratch
    g_wb::Vector{Float64}
    g_wd::Vector{Float64}
    cum_wb_arr::Vector{Float64}
    jvtheta::Vector{ComplexF64}
    bj_samples::Vector{ComplexF64}
    wsamp::Vector{ComplexF64}
    expm::Vector{ComplexF64}
    pl::Vector{ComplexF64}
    wmu_ba::Vector{ComplexF64}
    wen_ba::Vector{ComplexF64}
    wmats_lmda::Vector{ComplexF64}
    wx::Vector{ComplexF64}
    wy::Vector{ComplexF64}
    wz::Vector{ComplexF64}
    wtmp::Vector{ComplexF64}
    tspl_f::Vector{Float64}
    tdt_pts::Vector{Float64}
    tdt_wts::Vector{Float64}
    int_w::Vector{Float64}
    cumint_W::Matrix{Float64}
    # Passing-orbit (σ == 1) invariant cache, built once per surface
    pass_tdt_pts::Vector{Float64}
    pass_tdt_wts::Vector{Float64}
    pass_B::Vector{Float64}
    pass_Bvpar::Vector{Float64}
    pass_dBdpsi::Vector{Float64}
    pass_jac::Vector{Float64}
    pass_djdpsi::Vector{Float64}
    pass_dbob::Vector{ComplexF64}
    pass_divx::Vector{ComplexF64}
    pass_phase::Vector{ComplexF64}
    pass_expm::Matrix{ComplexF64}
    # Batched bounce_harmonics scratch
    bh_wjv_re::Vector{Float64}
    bh_wjv_im::Vector{Float64}
    bh_phi::Vector{Float64}
    bh_c::Vector{Float64}
    bh_s::Vector{Float64}
    bh_t0::Vector{Float64}
    bh_t1::Vector{Float64}
    bh_n0::Vector{Float64}
    bh_n1::Vector{Float64}
    bh_wpl::Vector{ComplexF64}
    # Pooled bounce-point buffers, packed 4-ch tspl data, orbit matrices, trapped & Clenshaw scratch
    bpts_buf::Vector{Float64}
    hints_buf::Vector{Int}
    tspl_y4::Matrix{Float64}
    tspl_z4::Matrix{Float64}
    fsi_wb_mat::Matrix{Float64}
    jvtheta_mat::Matrix{ComplexF64}
    tr_B::Vector{Float64}
    tr_jac::Vector{Float64}
    tr_sv::Vector{Float64}
    tr_inv_sv::Vector{Float64}
    tr_dbob::Vector{ComplexF64}
    tr_divx::Vector{ComplexF64}
    tr_backfill::Vector{Bool}
    cl_w::Vector{Float64}
    cl_lam::Vector{Float64}
    cl_sg::Vector{Float64}
    cl_c::Vector{Float64}
    cl_s::Vector{Float64}
    cl_c0::Vector{Float64}
    cl_s0::Vector{Float64}
    cl_udr::Vector{Float64}
    cl_udi::Vector{Float64}
    cl_uvr::Vector{Float64}
    cl_uvi::Vector{Float64}
    cl_ddr::Vector{Float64}
    cl_ddi::Vector{Float64}
    cl_dvr::Vector{Float64}
    cl_dvi::Vector{Float64}
end

function BounceScratch(ntheta::Int, mpert::Int; do_matrices::Bool=true)
    int_w, cumint_W = _quadrature_weights(ntheta)
    if do_matrices
        wmu_ba = Vector{ComplexF64}(undef, mpert)
        wen_ba = Vector{ComplexF64}(undef, mpert)
        wmats_lmda = Vector{ComplexF64}(undef, nqty_matrix(mpert))
        wx = Vector{ComplexF64}(undef, mpert)
        wy = Vector{ComplexF64}(undef, mpert)
        wz = Vector{ComplexF64}(undef, mpert)
        wtmp = Vector{ComplexF64}(undef, mpert)
        pass_expm = Matrix{ComplexF64}(undef, mpert, ntheta)
    else
        wmu_ba = ComplexF64[]
        wen_ba = ComplexF64[]
        wmats_lmda = ComplexF64[]
        wx = ComplexF64[]
        wy = ComplexF64[]
        wz = ComplexF64[]
        wtmp = ComplexF64[]
        pass_expm = Matrix{ComplexF64}(undef, 0, 0)
    end
    return BounceScratch(
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        Vector{ComplexF64}(undef, mpert),
        Vector{ComplexF64}(undef, ntheta),
        wmu_ba,
        wen_ba,
        wmats_lmda,
        wx,
        wy,
        wz,
        wtmp,
        Vector{Float64}(undef, 5),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        int_w,
        cumint_W,
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        pass_expm,
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        sizehint!(Float64[], 16),
        Vector{Int}(undef, 16),
        Matrix{Float64}(undef, 4, 0),
        Matrix{Float64}(undef, 4, 0),
        Matrix{Float64}(undef, ntheta, 0),
        Matrix{ComplexF64}(undef, ntheta, 0),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{Float64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        Vector{ComplexF64}(undef, ntheta),
        Vector{Bool}(undef, ntheta),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE),
        Vector{Float64}(undef, _CLENSHAW_TILE)
    )
end

function _ensure_scratch_orbit_mats!(scr::BounceScratch, ntheta::Int, nlmda::Int)
    if size(scr.fsi_wb_mat, 1) != ntheta || size(scr.fsi_wb_mat, 2) < nlmda
        scr.fsi_wb_mat = Matrix{Float64}(undef, ntheta, nlmda)
        scr.jvtheta_mat = Matrix{ComplexF64}(undef, ntheta, nlmda)
    end
    fsi_view = view(scr.fsi_wb_mat, :, 1:nlmda)
    jv_view = view(scr.jvtheta_mat, :, 1:nlmda)
    fill!(fsi_view, 0.0)
    fill!(jv_view, ComplexF64(0.0))
    return fsi_view, jv_view
end

# Bounded, lock-guarded pool of per-surface scratch. Keys are (ntheta, mpert, do_matrices);
# buckets hold at most 2×threads entries and the key count is capped so a pathological mix
# of grid sizes cannot grow memory without bound.
const _BOUNCE_SCRATCH_POOL = Dict{Tuple{Int,Int,Bool}, Vector{BounceScratch}}()
const _BOUNCE_SCRATCH_LOCK = ReentrantLock()
const _BOUNCE_SCRATCH_MAX_KEYS = 32
const _BOUNCE_SCRATCH_MAX_TSPL_PTS = 4096
const _BOUNCE_SCRATCH_MAX_NLMDA = 1024
const _BOUNCE_SCRATCH_HITS = Threads.Atomic{Int}(0)

_reset_bounce_scratch_hits!() = (_BOUNCE_SCRATCH_HITS[] = 0)

function _checkout_bounce_scratch!(ntheta::Int, mpert::Int, do_matrices::Bool)::BounceScratch
    key = (ntheta, mpert, do_matrices)
    scr = lock(_BOUNCE_SCRATCH_LOCK) do
        bucket = get(_BOUNCE_SCRATCH_POOL, key, nothing)
        if bucket !== nothing && !isempty(bucket)
            Threads.atomic_add!(_BOUNCE_SCRATCH_HITS, 1)
            return pop!(bucket)
        end
        return nothing
    end
    return scr === nothing ? BounceScratch(ntheta, mpert; do_matrices) : scr
end

function _checkin_bounce_scratch!(ntheta::Int, mpert::Int, do_matrices::Bool, scr::BounceScratch)
    # Refuse to retain oversized lazily-grown buffers so pathological calls never leak pool memory.
    if size(scr.tspl_y4, 2) > _BOUNCE_SCRATCH_MAX_TSPL_PTS ||
       size(scr.fsi_wb_mat, 2) > _BOUNCE_SCRATCH_MAX_NLMDA ||
       length(scr.bpts_buf) > 256 || length(scr.hints_buf) > 256
        return nothing
    end
    key = (ntheta, mpert, do_matrices)
    lock(_BOUNCE_SCRATCH_LOCK) do
        bucket = get(_BOUNCE_SCRATCH_POOL, key, nothing)
        if bucket === nothing
            length(_BOUNCE_SCRATCH_POOL) >= _BOUNCE_SCRATCH_MAX_KEYS && return nothing
            bucket = BounceScratch[]
            _BOUNCE_SCRATCH_POOL[key] = bucket
        end
        length(bucket) < max(8, 2 * Threads.nthreads()) && push!(bucket, scr)
    end
    return nothing
end

# Exact-cubic θ-quadrature weights on the fixed unit grid, cached by ntheta.
const _QUAD_WEIGHTS = Dict{Int,Tuple{Vector{Float64},Matrix{Float64}}}()
const _QUAD_WEIGHTS_LOCK = ReentrantLock()

"""
    reset_caches!()

Empty KineticForces' run-filled module-level caches (the θ-quadrature weights by ntheta,
unit-interval powspace grids, bounce scratch pool, and pitch scratch pools) and reset
internal fast-path counters. Called after the precompile workload so no run state is
serialized into the package image.
"""
function reset_caches!()
    @lock _QUAD_WEIGHTS_LOCK empty!(_QUAD_WEIGHTS)
    @lock _POWSPACE_CACHE_LOCK empty!(_POWSPACE_UNIT_CACHE)
    @lock _BOUNCE_SCRATCH_LOCK empty!(_BOUNCE_SCRATCH_POOL)
    _reset_bounce_scratch_hits!()
    _reset_tspl_4ch_hits!()
    _reset_pitch_caches!()
    return nothing
end

"""
    _quadrature_weights(ntheta) → (int_w, cumint_W)

Exact integral of the `CubicFit`-endpoint spline on the fixed grid `range(0,1,ntheta)`
is a constant linear functional of the node samples, so `∫ = int_w·y` and the cumulative
integral is `cumint_W·y`. The weights are obtained once per `ntheta` by evaluating the
public `integrate` / `cumulative_integrate!` on the unit basis vectors — bit-faithful to
fitting and integrating each sample vector directly, but reducing the per-λ hot loop to a
`dot`/`mul!`. Cached (build guarded by a lock); the returned arrays are read-only.
"""
function _quadrature_weights(ntheta::Int)
    lock(_QUAD_WEIGHTS_LOCK) do
        get!(_QUAD_WEIGHTS, ntheta) do
            xs = collect(range(0.0, 1.0; length=ntheta))
            int_w = zeros(Float64, ntheta)
            cumint_W = zeros(Float64, ntheta, ntheta)
            ej = zeros(Float64, ntheta)
            cbuf = zeros(Float64, ntheta)
            for j in 1:ntheta
                ej[j] = 1.0
                itp = cubic_interp(xs, ej; bc=CubicFit())
                int_w[j] = FastInterpolations.integrate(itp)
                FastInterpolations.cumulative_integrate!(cbuf, itp)
                @views cumint_W[:, j] .= cbuf
                ej[j] = 0.0
            end
            (int_w, cumint_W)
        end
    end
end


# ============================================================================
# Internal helpers
# ============================================================================

"""
Build λ grid based on method character (f/t/p), with endpoints excluded.
"""
function _build_lambda_grid(method_char::Char, lmdatpb::Float64, lmdamax::Float64, nlmda::Int)
    lmdamin = 0.0

    if method_char == 't'
        # Trapped only: λ ∈ (lmdatpb, lmdamax), exclude endpoints
        pts_inc, _ = powspace(lmdatpb, lmdamax, 1, 2 + nlmda, "both")
        return pts_inc[2:end-1]

    elseif method_char == 'p'
        # Passing only: λ ∈ (lmdamin, lmdatpb), exclude endpoints
        pts_inc, _ = powspace(lmdamin, lmdatpb, 1, 2 + nlmda, "both")
        return pts_inc[2:end-1]

    else  # 'f' = full
        if lmdatpb ≈ lmdamax
            @warn "bmax ≈ bmin at this flux surface" maxlog = 1
        end
        # Passing half with refinement near upper boundary
        nhalf_p = nlmda ÷ 2
        nhalf_t = nlmda - nhalf_p
        pts_p, _ = powspace(lmdamin, lmdatpb, 2, 2 + nhalf_p, "upper")
        pts_t, _ = powspace(lmdatpb, lmdamax, 2, 2 + nhalf_t, "lower")
        # Exclude boundary points
        return vcat(pts_p[2:end-1], pts_t[2:end-1])
    end
end


"""
Parallel-velocity factor `v_par = 1 − (λ/bo)·B(θ)` from the periodic cubic of B
(`B_vpar`, built where the surface interpolants are constructed), keeping v_par
consistent with the bounce-point roots as in Fortran's `vspl`.
"""
@inline _vpar_from_spline(B_vpar, lmda::Float64, bo::Float64, θ::Float64) =
    1.0 - (lmda / bo) * B_vpar(mod(θ, 1.0))


"""
    SurfaceBField

The periodic cubic B(θ) of one flux surface, decomposed once and reused for every λ.
Holds the per-cell polynomial coefficients, B at every knot, and the stationary points
of B. Consecutive stationary points bound intervals on which B is monotone, so each
holds at most one bounce point; within such an interval the cached knot values locate
the cell by bisection and the cell's cubic is then solved in closed form.

## Fields

  - `knot::Vector{Float64}`: cell boundaries, ascending, `knot[1] = 0`, `knot[end] = 1`
  - `bknot::Vector{Float64}`: B at each knot
  - `poly::Vector{NTuple{4,Float64}}`: per-cell `(d, c, b, a)` of `S(u) = d + cu + bu² + au³`,
    in the cell-local coordinate `u = θ − knot[i]`
  - `theta::Vector{Float64}`: stationary points of B, ascending, in [0,1)
  - `bval::Vector{Float64}`: B at each stationary point
"""
struct SurfaceBField
    knot::Vector{Float64}
    bknot::Vector{Float64}
    poly::Vector{NTuple{4,Float64}}
    theta::Vector{Float64}
    bval::Vector{Float64}
end

"""
Decompose the cubic `B_vpar` by walking its cells once, recording each cell's
polynomial and endpoint value and solving the quadratic dS/dθ = 0 on each to get the
exact stationary points. Uses only the public `coeffs`/`CellPoly` interface, so it
holds for whatever θ grid the surface interpolant was built on.
"""
function _surface_b_field(B_vpar)
    knot = Float64[0.0]
    bknot = Float64[]
    poly = NTuple{4,Float64}[]
    theta = Float64[]

    x = 0.0
    while true
        cell = coeffs(B_vpar, x)
        h = cell.xR - cell.xL
        d, c, b, a = cell.p
        push!(poly, (d, c, b, a))
        push!(bknot, d)                      # S(0) = B at the cell's left knot
        push!(knot, cell.xR)

        # S'(u) = c + 2b·u + 3a·u² on [0, h); a double stationary point returns twice and dedupes below.
        n, u1, u2, _ = _quadratic_real_roots(3a, 2b, c)
        for (k, u) in ((1, u1), (2, u2))
            k <= n || break
            (0.0 <= u < h) && push!(theta, cell.xL + u)
        end

        cell.xR >= 1.0 && break
        x = cell.xR
        length(poly) > MAX_SPLINE_CELLS && error("ERROR: _surface_b_field - cell walk did not reach θ=1")
    end
    push!(bknot, evalpoly(knot[end] - knot[end-1], poly[end]))   # B at θ = 1

    sort!(theta)
    # A stationary point on a cell boundary is reported by both neighbouring cells.
    if length(theta) > 1
        keep = 1
        for i in 2:length(theta)
            if theta[i] - theta[keep] > EXTREMUM_MERGE_TOL
                keep += 1
                theta[keep] = theta[i]
            end
        end
        resize!(theta, keep)
    end

    bval = [_b_at(knot, poly, t) for t in theta]
    return SurfaceBField(knot, bknot, poly, theta, bval)
end

"""
Cell index holding θ ∈ [0,1], from the ascending knot vector.
"""
@inline _cell_index(knot::Vector{Float64}, θ::Float64) =
    clamp(searchsortedlast(knot, θ), 1, length(knot) - 1)

"""
Evaluate B at θ from the cached cell polynomials.
"""
@inline function _b_at(knot::Vector{Float64}, poly::Vector{NTuple{4,Float64}}, θ::Float64)
    i = _cell_index(knot, θ)
    return evalpoly(θ - knot[i], poly[i])
end

"""
Real roots of `a·u³ + b·u² + c·u + d = 0` as `(count, r1, r2, r3)`, unused slots `NaN`.
The count comes from a conditioned ratio test rather than the sign of the discriminant,
which cancels to rounding noise when two roots nearly coincide; three real roots use the
trigonometric form. A degenerate leading coefficient falls through to `_quadratic_real_roots`.
"""
function _real_cubic_roots(a::Float64, b::Float64, c::Float64, d::Float64)
    abs(a) <= eps(Float64) * max(abs(b), abs(c), abs(d), 1.0) && return _quadratic_real_roots(b, c, d)

    B, C, D = b / a, c / a, d / a
    shift = B / 3
    p = C - B * B / 3
    q = 2 * B^3 / 27 - B * C / 3 + D

    if p < 0
        # Three real roots iff |q/2| ≤ r³, r = √(−p/3): the ratio test stays conditioned where
        # the discriminant cancels. A ratio a rounding step past 1 is a repeated root; clamp.
        r = sqrt(-p / 3)
        arg = -q / (2 * r^3)
        if abs(arg) <= 1 + ROOT_COUNT_TOL
            φ = acos(clamp(arg, -1.0, 1.0)) / 3
            return (3, 2r * cos(φ) - shift, 2r * cos(φ - 2π / 3) - shift, 2r * cos(φ - 4π / 3) - shift)
        end
    end

    # One real root (p ≥ 0: monotone; p < 0: |arg| > 1). The max guards sqrt against rounding.
    s = sqrt(max(0.0, (q / 2)^2 + (p / 3)^3))
    t = cbrt(-q / 2 + s) + cbrt(-q / 2 - s)
    return (1, t - shift, NaN, NaN)
end

"""
Real roots of `a·u² + b·u + c = 0` in the `(count, r1, r2, r3)` shape of `_real_cubic_roots`,
`r3` always `NaN`. A discriminant within rounding of zero is a double root rather than none;
a degenerate leading coefficient falls through to the linear case.
"""
function _quadratic_real_roots(a::Float64, b::Float64, c::Float64)
    if abs(a) <= eps(Float64) * max(abs(b), abs(c), 1.0)
        b == 0 && return (0, NaN, NaN, NaN)
        return (1, -c / b, NaN, NaN)
    end
    disc = b * b - 4 * a * c
    if abs(disc) <= ROOT_COUNT_TOL * max(b * b, abs(4 * a * c))
        r = -b / (2a)
        return (2, r, r, NaN)
    end
    disc < 0 && return (0, NaN, NaN, NaN)
    sq = sqrt(disc)
    # Cancellation-free form (Numerical Recipes §5.6).
    q = b == 0 ? -0.5 * sq : -0.5 * (b + copysign(sq, b))
    r1 = q / a
    r2 = q == 0 ? r1 : c / q
    return (2, r1, r2, NaN)
end

"""
Solve `B(θ) = btarget` inside cell `ic`, restricted to `θ ∈ [θlo, θhi]`. The cubic is
solved in closed form and polished with one Newton step, which recovers the digits the
closed form loses when two of its roots are nearly coincident. Returns `NaN` if no root
lies in the restricted range.
"""
function _cell_level_root(bf::SurfaceBField, ic::Int, btarget::Float64, θlo::Float64, θhi::Float64)
    d, c, b, a = bf.poly[ic]
    x0 = bf.knot[ic]
    ulo, uhi = θlo - x0, θhi - x0
    # Admit roots a rounding step outside the cell: θlo/θhi are stationary points and
    # cell edges, and the root can sit exactly on one.
    pad = 8 * eps(Float64) * max(abs(ulo), abs(uhi), bf.knot[ic+1] - x0)

    n, r1, r2, r3 = _real_cubic_roots(a, b, c, d - btarget)
    best, bestres = NaN, Inf
    for k in 1:n
        u = k == 1 ? r1 : (k == 2 ? r2 : r3)
        (isfinite(u) && ulo - pad <= u <= uhi + pad) || continue
        u = clamp(u, ulo, uhi)
        # One Newton step on S(u) − btarget, skipped at a stationary point.
        deriv = c + u * (2b + u * 3a)
        if deriv != 0
            un = u - (evalpoly(u, (d - btarget, c, b, a))) / deriv
            (ulo - pad <= un <= uhi + pad) && (u = clamp(un, ulo, uhi))
        end
        res = abs(evalpoly(u, (d - btarget, c, b, a)))
        if res < bestres
            best, bestres = u, res
        end
    end
    return isnan(best) ? NaN : x0 + best
end

"""
Where `btarget` sits relative to cell `ic` of a monotone span: `-1` before it, `0`
inside, `+1` past it. `s` carries the span's direction so one comparison serves both.
The span's first and last cells are entered part-way, at the stationary points bounding
it, so their outer edge value comes from `ba`/`bb` rather than from a knot.
"""
@inline function _cell_position(
    bf::SurfaceBField, ic::Int, ia::Int, ib::Int,
    ba::Float64, bb::Float64, btarget::Float64, s::Float64
)
    left = ic == ia ? ba : bf.bknot[ic]
    right = ic == ib ? bb : bf.bknot[ic+1]
    s * btarget < s * left && return -1
    s * btarget > s * right && return 1
    return 0
end

"""
Cell holding the `B = btarget` crossing on a monotone span running from cell `ia` to
cell `ib`. λ ascends, so resuming from the previous λ's cell (`hint`) usually costs a step
or two; bisection is the fallback when the hint is more than `HINT_STEP_BUDGET` cells off.
"""
function _locate_cell(
    bf::SurfaceBField, ia::Int, ib::Int, ba::Float64, bb::Float64,
    btarget::Float64, hint::Int
)
    s = bb >= ba ? 1.0 : -1.0
    ic = clamp(hint, ia, ib)
    pos = _cell_position(bf, ic, ia, ib, ba, bb, btarget, s)
    steps = 0
    while pos != 0 && steps < HINT_STEP_BUDGET
        ic += pos
        (ia <= ic <= ib) || return _bisect_cell(bf, ia, ib, btarget, s)
        pos = _cell_position(bf, ic, ia, ib, ba, bb, btarget, s)
        steps += 1
    end
    return pos == 0 ? ic : _bisect_cell(bf, ia, ib, btarget, s)
end

"""
Bisection on the span's monotone knot values, for when the hint does not pay off.
"""
function _bisect_cell(bf::SurfaceBField, ia::Int, ib::Int, btarget::Float64, s::Float64)
    ia >= ib && return ia
    s * bf.bknot[ia+1] > s * btarget && return ia
    s * bf.bknot[ib] <= s * btarget && return ib
    lo, hi = ia + 1, ib
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        s * bf.bknot[mid] <= s * btarget ? (lo = mid) : (hi = mid)
    end
    return lo
end

"""
Solve the single `B = btarget` crossing on `[θa, θb]`, a span on which B is monotone and
which does not cross the θ = 0/1 seam. Returns `(θ, cell)`; the cell feeds back as the
next λ's hint. `θ` is `NaN` when no root lies in the span.
"""
function _monotone_segment_root(
    bf::SurfaceBField, θa::Float64, θb::Float64,
    btarget::Float64, hint::Int
)
    ia = _cell_index(bf.knot, θa)
    ib = max(_cell_index(bf.knot, θb), ia)
    ba = _b_at(bf.knot, bf.poly, θa)
    bb = _b_at(bf.knot, bf.poly, θb)

    ic = ia == ib ? ia : _locate_cell(bf, ia, ib, ba, bb, btarget, hint)
    root = _cell_level_root(bf, ic, btarget, max(θa, bf.knot[ic]), min(θb, bf.knot[ic+1]))
    # A target landing within rounding of a knot can select the neighbouring cell.
    isnan(root) && ic > ia && (root = _cell_level_root(bf, ic - 1, btarget, max(θa, bf.knot[ic-1]), min(θb, bf.knot[ic])))
    isnan(root) && ic < ib && (root = _cell_level_root(bf, ic + 1, btarget, max(θa, bf.knot[ic+1]), min(θb, bf.knot[ic+2])))
    return root, ic
end

"""
Bounce points of `v_par(θ) = 1 − (λ/bo)·B(θ)` for a trapped particle. `B = bo/λ` at a
bounce point, so a monotone interval between stationary points of B contains one iff
`bo/λ` lies strictly between its endpoint B values; the crossing is then solved from the
cell's cubic, with `hints` carrying each interval's cell over from the previous λ.

Returns roots sorted ascending, as Fortran `spline_roots`, so the deepest-well search pairs neighbouring
roots; fewer than two roots signals a degenerate λ and sends the caller to
the fallback. `hints` is sized `length(bf.theta) + 1`, the extra slot being the far half
of the interval that wraps through the seam.
"""
function _bounce_points_at_lambda!(
    bpts::Vector{Float64}, hints::Vector{Int},
    bf::SurfaceBField, lmda::Float64, bo::Float64
)
    empty!(bpts)
    k = length(bf.theta)
    k < 2 && return bpts

    btarget = bo / lmda
    for i in 1:k
        j = i == k ? 1 : i + 1
        (bf.bval[i] - btarget) * (bf.bval[j] - btarget) < 0 || continue
        θa, θb = bf.theta[i], bf.theta[j]

        root = NaN
        if i < k
            root, hints[i] = _monotone_segment_root(bf, θa, θb, btarget, hints[i])
        else
            # The last interval wraps through θ = 0/1. Split it at the seam, where B is
            # continuous for the periodic fit, and solve whichever half spans btarget.
            if (bf.bval[i] - btarget) * (bf.bknot[end] - btarget) <= 0
                root, hints[k] = _monotone_segment_root(bf, θa, 1.0, btarget, hints[k])
            else
                root, hints[k+1] = _monotone_segment_root(bf, 0.0, θb, btarget, hints[k+1])
            end
        end

        isnan(root) && return empty!(bpts)
        push!(bpts, mod(root, 1.0))
    end

    sort!(bpts)
    return bpts
end


"""
Find bounce points for trapped/passing particles; returns the orbit interval `(t1, t2)`.
The θ sub-grid itself is filled in place from the cached unit powspace by the caller.
"""
function _find_bounce_points_and_grid(
    lmda::Float64, bo::Float64, sigma::Int,
    B_vpar, theta_bmax::Float64, psi::Float64,
    ntheta::Int, bf::SurfaceBField, bpts_buf::Vector{Float64}, hints::Vector{Int}
)
    if sigma == 0  # trapped
        # Bounce points: roots of v_par(θ) in (0,1), sorted ascending so neighbours bound one well or barrier.
        bpts = _bounce_points_at_lambda!(bpts_buf, hints, bf, lmda, bo)

        if length(bpts) < 2
            # Degenerate λ (v_par tangent to zero at an extremum, or < 2 stationary points of B): rare,
            # so fall back to an adaptive whole-interval root scan.
            vpar_fn = θ -> _vpar_from_spline(B_vpar, lmda, bo, θ)
            bpts = sort!(Roots.find_zeros(vpar_fn, 0.0, 1.0))
        end

        nbpts = length(bpts)
        if nbpts < 1
            @warn "No bounce points found at psi=$psi, λ=$lmda — using full transit" maxlog = 3
            t1 = theta_bmax
            t2 = theta_bmax + 1.0
        elseif nbpts < 2
            # Marginally trapped
            t1 = bpts[1]
            t2 = bpts[1] + 1.0
        else
            t1, t2 = _find_deepest_well(bpts, B_vpar, lmda, bo)
        end

    else  # passing — full transit
        t1 = theta_bmax
        t2 = theta_bmax + 1.0
    end

    return t1, t2
end


"""
Find the deepest potential well (largest midpoint v_par) among bounce-point pairs,
handling pairs that wrap through θ = 0/1.
"""
function _find_deepest_well(bpts::Vector{Float64}, B_vpar, lmda::Float64, bo::Float64)
    nbpts = length(bpts)
    best_vpar = 0.0
    best_t1 = 0.0
    best_t2 = 1.0

    for i in 1:nbpts
        j = (i % nbpts) + 1  # next bounce point, wrapping
        if bpts[i] > bpts[j]
            # Wrapping case: midpoint crosses θ=0/1 boundary
            θmid = mod(0.5 * (bpts[i] + bpts[j] + 1.0), 1.0)
        else
            θmid = 0.5 * (bpts[i] + bpts[j])
        end
        vpar_mid = _vpar_from_spline(B_vpar, lmda, bo, θmid)
        if vpar_mid > best_vpar
            best_t1 = bpts[i]
            best_t2 = bpts[j]
            if best_t2 < best_t1
                best_t2 += 1.0
            end
            best_vpar = vpar_mid
        end
    end

    if best_vpar ≈ 0.0
        @warn "Could not find potential well with positive v_par" maxlog = 1
    end

    return best_t1, best_t2
end


"""
Evaluate a `tspl` callback into `out`. Native `CubicSeriesInterpolant`s take the resumable
cell `hint`; any other custom callback keeps its `(out, θ) -> ...` signature (no `hint`).
"""
@inline _eval_tspl!(out::Vector{Float64}, tspl::FastInterpolations.CubicSeriesInterpolant, θmod::Float64, hint::Ref{Int}) =
    tspl(out, θmod; hint=hint)
@inline _eval_tspl!(out::Vector{Float64}, tspl, θmod::Float64, ::Ref{Int}) =
    tspl(out, θmod)

# Direct 4-channel uniform periodic cubic evaluator for `tspl` columns (1=B, 2=dB/dψ, 4=J, 5=dJ/dψ),
# skipping unused column 3 (`dB/dθ`) and avoiding `FastInterpolations`'s per-surface lazy transpose.
struct _Tspl4ChFastVec
    y4::Matrix{Float64}
    z4::Matrix{Float64}
    x::Vector{Float64}
    h::Vector{Float64}
    inv_h::Vector{Float64}
    n_cells::Int
end

struct _Tspl4ChFastRange
    y4::Matrix{Float64}
    z4::Matrix{Float64}
    h::Float64
    inv_h::Float64
    n_cells::Int
end

@inline _prepare_tspl_4ch!(::BounceScratch, tspl) = nothing

@inline function _prepare_tspl_4ch!(
    scr::BounceScratch,
    tspl::FastInterpolations.CubicSeriesInterpolant{Float64,Float64}
)
    return _prepare_tspl_4ch_axis!(scr, tspl, tspl.cache.x)
end

@inline _prepare_tspl_4ch_axis!(::BounceScratch, tspl, cx) = nothing

function _pack_tspl_4ch!(scr::BounceScratch, y::Matrix{Float64}, z::Matrix{Float64}, n_pts::Int)
    if size(scr.tspl_y4, 2) != n_pts
        scr.tspl_y4 = Matrix{Float64}(undef, 4, n_pts)
        scr.tspl_z4 = Matrix{Float64}(undef, 4, n_pts)
    end
    y4 = scr.tspl_y4
    z4 = scr.tspl_z4
    @inbounds for j in 1:n_pts
        y4[1, j] = y[j, 1]; z4[1, j] = z[j, 1]
        y4[2, j] = y[j, 2]; z4[2, j] = z[j, 2]
        y4[3, j] = y[j, 4]; z4[3, j] = z[j, 4]
        y4[4, j] = y[j, 5]; z4[4, j] = z[j, 5]
    end
    return y4, z4
end

function _prepare_tspl_4ch_axis!(
    scr::BounceScratch,
    tspl::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    cx::FastInterpolations._CachedVector{Float64,Float64}
)::Union{Nothing,_Tspl4ChFastVec}
    tspl.bc_for_solve isa FastInterpolations.PeriodicBC || return nothing
    n_pts = size(tspl.y, 1)
    (n_pts >= 2 && size(tspl.y, 2) >= 5 && size(tspl.z) == size(tspl.y)) || return nothing
    n_cells = n_pts - 1
    x = cx.inner
    h = cx.h
    inv_h = cx.inv_h
    (length(x) == n_pts && length(h) == n_cells && length(inv_h) == n_cells) || return nothing
    (@inbounds(x[1]) == 0.0 && @inbounds(x[n_pts]) == 1.0) || return nothing
    h_nom = 1.0 / n_cells
    tol_u = 0.25 * h_nom
    @inbounds for k in 1:n_pts
        abs(x[k] - (k - 1) * h_nom) <= tol_u || return nothing
    end
    @inbounds for k in 1:n_cells
        (h[k] > 0.0 && isfinite(inv_h[k])) || return nothing
    end
    y4, z4 = _pack_tspl_4ch!(scr, tspl.y, tspl.z, n_pts)
    Threads.atomic_add!(_TSPL_4CH_HITS, 1)
    return _Tspl4ChFastVec(y4, z4, x, h, inv_h, n_cells)
end

function _prepare_tspl_4ch_axis!(
    scr::BounceScratch,
    tspl::FastInterpolations.CubicSeriesInterpolant{Float64,Float64},
    cx::FastInterpolations._CachedRange{Float64,Float64}
)::Union{Nothing,_Tspl4ChFastRange}
    tspl.bc_for_solve isa FastInterpolations.PeriodicBC || return nothing
    n_pts = size(tspl.y, 1)
    (n_pts >= 2 && size(tspl.y, 2) >= 5 && size(tspl.z) == size(tspl.y)) || return nothing
    (cx.len == n_pts && cx.lo == 0.0 && cx.hi == 1.0 && cx.h > 0.0 && isfinite(cx.inv_h)) || return nothing
    y4, z4 = _pack_tspl_4ch!(scr, tspl.y, tspl.z, n_pts)
    Threads.atomic_add!(_TSPL_4CH_HITS, 1)
    return _Tspl4ChFastRange(y4, z4, cx.h, cx.inv_h, n_pts - 1)
end

@inline function _eval_cubic_4ch(
    y4::Matrix{Float64}, z4::Matrix{Float64},
    idxL::Int, h::Float64, inv_h::Float64, dL::Float64
)
    idxR = idxL + 1
    t = dL * inv_h
    # Exact contraction order matching FastInterpolations' compiled CubicSeriesInterpolant kernel.
    c = (h * h * (1.0 / 6.0)) * ((-t) * t + t)
    wyL = 1.0 - t
    wyR = t
    wzL = fma(c, t, -2.0 * c)
    wzR = (-c) * t + (-c)
    @inbounds begin
        b_val = fma(wyR, y4[1, idxR], wyL * y4[1, idxL] + (wzR * z4[1, idxR] + wzL * z4[1, idxL]))
        db_dp = fma(wyR, y4[2, idxR], wyL * y4[2, idxL] + (wzR * z4[2, idxR] + wzL * z4[2, idxL]))
        jac = fma(wyR, y4[3, idxR], wyL * y4[3, idxL] + (wzR * z4[3, idxR] + wzL * z4[3, idxL]))
        dj_dp = fma(wyR, y4[4, idxR], wyL * y4[4, idxL] + (wzR * z4[4, idxR] + wzL * z4[4, idxL]))
    end
    return b_val, db_dp, jac, dj_dp
end

@inline function _eval_tspl_4ch(tf::_Tspl4ChFastVec, θmod::Float64)
    isfinite(θmod) || return (NaN, NaN, NaN, NaN)
    n_cells = tf.n_cells
    idx = clamp(unsafe_trunc(Int, θmod * n_cells) + 1, 1, n_cells)
    x = tf.x
    @inbounds begin
        xL = x[idx]
        if θmod < xL && idx > 1
            idx -= 1
            xL = x[idx]
        elseif idx < n_cells
            xR = x[idx + 1]
            if θmod >= xR
                idx += 1
                xL = xR
            end
        end
        h = tf.h[idx]
        inv_h = tf.inv_h[idx]
    end
    return _eval_cubic_4ch(tf.y4, tf.z4, idx, h, inv_h, θmod - xL)
end

@inline function _eval_tspl_4ch(tf::_Tspl4ChFastRange, θmod::Float64)
    isfinite(θmod) || return (NaN, NaN, NaN, NaN)
    n_cells = tf.n_cells
    h = tf.h
    inv_h = tf.inv_h
    idx = clamp(unsafe_trunc(Int, θmod * inv_h) + 1, 1, n_cells)
    xL = idx == 1 ? 0.0 : muladd(Float64(idx - 1), h, 0.0)
    if θmod < xL && idx > 1
        idx -= 1
        xL = idx == 1 ? 0.0 : muladd(Float64(idx - 1), h, 0.0)
    elseif idx < n_cells
        xR = muladd(Float64(idx), h, 0.0)
        if θmod >= xR
            idx += 1
            xL = xR
        end
    end
    return _eval_cubic_4ch(tf.y4, tf.z4, idx, h, inv_h, θmod - xL)
end

@inline function _eval_cubic_2ch(
    y4::Matrix{Float64}, z4::Matrix{Float64},
    idxL::Int, h::Float64, inv_h::Float64, dL::Float64
)
    idxR = idxL + 1
    t = dL * inv_h
    c = (h * h * (1.0 / 6.0)) * ((-t) * t + t)
    wyL = 1.0 - t
    wyR = t
    wzL = fma(c, t, -2.0 * c)
    wzR = (-c) * t + (-c)
    @inbounds begin
        b_val = fma(wyR, y4[1, idxR], wyL * y4[1, idxL] + (wzR * z4[1, idxR] + wzL * z4[1, idxL]))
        jac = fma(wyR, y4[3, idxR], wyL * y4[3, idxL] + (wzR * z4[3, idxR] + wzL * z4[3, idxL]))
    end
    return b_val, jac
end

@inline function _eval_tspl_2ch(tf::_Tspl4ChFastVec, θmod::Float64)
    isfinite(θmod) || return (NaN, NaN)
    n_cells = tf.n_cells
    idx = clamp(unsafe_trunc(Int, θmod * n_cells) + 1, 1, n_cells)
    x = tf.x
    @inbounds begin
        xL = x[idx]
        if θmod < xL && idx > 1
            idx -= 1
            xL = x[idx]
        elseif idx < n_cells
            xR = x[idx + 1]
            if θmod >= xR
                idx += 1
                xL = xR
            end
        end
        h = tf.h[idx]
        inv_h = tf.inv_h[idx]
    end
    return _eval_cubic_2ch(tf.y4, tf.z4, idx, h, inv_h, θmod - xL)
end

@inline function _eval_tspl_2ch(tf::_Tspl4ChFastRange, θmod::Float64)
    isfinite(θmod) || return (NaN, NaN)
    n_cells = tf.n_cells
    h = tf.h
    inv_h = tf.inv_h
    idx = clamp(unsafe_trunc(Int, θmod * inv_h) + 1, 1, n_cells)
    xL = idx == 1 ? 0.0 : muladd(Float64(idx - 1), h, 0.0)
    if θmod < xL && idx > 1
        idx -= 1
        xL = idx == 1 ? 0.0 : muladd(Float64(idx - 1), h, 0.0)
    elseif idx < n_cells
        xR = muladd(Float64(idx), h, 0.0)
        if θmod >= xR
            idx += 1
            xL = xR
        end
    end
    return _eval_cubic_2ch(tf.y4, tf.z4, idx, h, inv_h, θmod - xL)
end

@inline _eval_tspl_2ch_or_fallback(tf::_Tspl4ChFastVec, tspl, tspl_f::Vector{Float64}, θmod::Float64, ::Ref{Int}) =
    _eval_tspl_2ch(tf, θmod)
@inline _eval_tspl_2ch_or_fallback(tf::_Tspl4ChFastRange, tspl, tspl_f::Vector{Float64}, θmod::Float64, ::Ref{Int}) =
    _eval_tspl_2ch(tf, θmod)
@inline function _eval_tspl_2ch_or_fallback(::Nothing, tspl, tspl_f::Vector{Float64}, θmod::Float64, hint::Ref{Int})
    _eval_tspl!(tspl_f, tspl, θmod, hint)
    @inbounds return tspl_f[1], tspl_f[4]
end

@inline _eval_tspl_4ch_or_fallback(tf::_Tspl4ChFastVec, tspl, tspl_f::Vector{Float64}, θmod::Float64, ::Ref{Int}) =
    _eval_tspl_4ch(tf, θmod)
@inline _eval_tspl_4ch_or_fallback(tf::_Tspl4ChFastRange, tspl, tspl_f::Vector{Float64}, θmod::Float64, ::Ref{Int}) =
    _eval_tspl_4ch(tf, θmod)
@inline function _eval_tspl_4ch_or_fallback(::Nothing, tspl, tspl_f::Vector{Float64}, θmod::Float64, hint::Ref{Int})
    _eval_tspl!(tspl_f, tspl, θmod, hint)
    @inbounds return tspl_f[1], tspl_f[2], tspl_f[4], tspl_f[5]
end

# AVX-512-friendly 16-lane tiled real-split Clenshaw evaluation of Σ c_k exp(2πi(m0+k)θ) for
# both `dbob_m_f` and `divx_m_f` (with `divxfac` applied to `out_divx`). Uses standard 2*cos
# Clenshaw for mpert <= _CLENSHAW_STANDARD_MAX_MPERT and branchless Reinsch Clenshaw for larger
# mpert (keeping worst-case relative error < 3e-14 even near θ ≈ 0, 0.5, 1 at mpert >= 129).
function _eval_fourier_batch!(
    out_dbob::Vector{ComplexF64}, out_divx::Vector{ComplexF64},
    tdt_pts::Vector{Float64}, i_lo::Int, i_hi::Int,
    mfac::Vector{Int}, dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, contig_mfac::Bool, mpert::Int, scr::BounceScratch
)
    i_lo > i_hi && return nothing
    if mpert == 0
        @inbounds for i in i_lo:i_hi
            out_dbob[i] = ComplexF64(0.0)
            out_divx[i] = ComplexF64(0.0)
        end
        return nothing
    end

    if !contig_mfac
        @inbounds for i in i_lo:i_hi
            θ = tdt_pts[i]
            dbob = ComplexF64(0.0)
            divx = ComplexF64(0.0)
            for mi in 1:mpert
                e = cispi(2.0 * mfac[mi] * θ)
                dbob += dbob_m_f[mi] * e
                divx += divx_m_f[mi] * e
            end
            out_dbob[i] = dbob
            out_divx[i] = divx * divxfac
        end
        return nothing
    end

    m0 = @inbounds mfac[1]
    if mpert == 1
        d0 = @inbounds dbob_m_f[1]
        v0 = @inbounds divx_m_f[1] * divxfac
        @inbounds for i in i_lo:i_hi
            s0, c0 = sincospi(2.0 * m0 * tdt_pts[i])
            e0 = ComplexF64(c0, s0)
            out_dbob[i] = d0 * e0
            out_divx[i] = v0 * e0
        end
        return nothing
    end

    cl_w = scr.cl_w
    cl_lam = scr.cl_lam
    cl_sg = scr.cl_sg
    cl_c = scr.cl_c
    cl_s = scr.cl_s
    cl_c0 = scr.cl_c0
    cl_s0 = scr.cl_s0
    cl_udr = scr.cl_udr
    cl_udi = scr.cl_udi
    cl_uvr = scr.cl_uvr
    cl_uvi = scr.cl_uvi
    cl_ddr = scr.cl_ddr
    cl_ddi = scr.cl_ddi
    cl_dvr = scr.cl_dvr
    cl_dvi = scr.cl_dvi

    a0r = @inbounds real(dbob_m_f[1])
    a0i = @inbounds imag(dbob_m_f[1])
    b0r = @inbounds real(divx_m_f[1])
    b0i = @inbounds imag(divx_m_f[1])

    if mpert <= _CLENSHAW_STANDARD_MAX_MPERT
        for t0 in i_lo:_CLENSHAW_TILE:i_hi
            ntile = min(_CLENSHAW_TILE, i_hi - t0 + 1)
            @inbounds for j in 1:ntile
                θ = tdt_pts[t0 + j - 1]
                sj, cj = sincospi(2.0 * θ)
                s0j, c0j = sincospi(2.0 * m0 * θ)
                cl_c[j] = cj
                cl_s[j] = sj
                cl_w[j] = 2.0 * cj
                cl_c0[j] = c0j
                cl_s0[j] = s0j
                cl_udr[j] = 0.0; cl_ddr[j] = 0.0
                cl_udi[j] = 0.0; cl_ddi[j] = 0.0
                cl_uvr[j] = 0.0; cl_dvr[j] = 0.0
                cl_uvi[j] = 0.0; cl_dvi[j] = 0.0
            end
            for k in mpert:-1:2
                ar = @inbounds real(dbob_m_f[k])
                ai = @inbounds imag(dbob_m_f[k])
                br = @inbounds real(divx_m_f[k])
                bi = @inbounds imag(divx_m_f[k])
                @inbounds @simd for j in 1:ntile
                    wj = cl_w[j]
                    u1 = cl_udr[j]; cl_udr[j] = muladd(wj, u1, ar - cl_ddr[j]); cl_ddr[j] = u1
                    u1 = cl_udi[j]; cl_udi[j] = muladd(wj, u1, ai - cl_ddi[j]); cl_ddi[j] = u1
                    u1 = cl_uvr[j]; cl_uvr[j] = muladd(wj, u1, br - cl_dvr[j]); cl_dvr[j] = u1
                    u1 = cl_uvi[j]; cl_uvi[j] = muladd(wj, u1, bi - cl_dvi[j]); cl_dvi[j] = u1
                end
            end
            @inbounds @simd for j in 1:ntile
                cj = cl_c[j]
                sj = cl_s[j]
                c0j = cl_c0[j]
                s0j = cl_s0[j]
                dr = muladd(cj, cl_udr[j], a0r - cl_ddr[j]) - sj * cl_udi[j]
                di = muladd(cj, cl_udi[j], a0i - cl_ddi[j]) + sj * cl_udr[j]
                vr = muladd(cj, cl_uvr[j], b0r - cl_dvr[j]) - sj * cl_uvi[j]
                vi = muladd(cj, cl_uvi[j], b0i - cl_dvi[j]) + sj * cl_uvr[j]
                idx = t0 + j - 1
                out_dbob[idx] = ComplexF64(muladd(dr, c0j, -di * s0j), muladd(dr, s0j, di * c0j))
                out_divx[idx] = ComplexF64(muladd(vr, c0j, -vi * s0j) * divxfac, muladd(vr, s0j, vi * c0j) * divxfac)
            end
        end
    else
        # Branchless Reinsch stabilized Clenshaw for large mpert (> 48).
        for t0 in i_lo:_CLENSHAW_TILE:i_hi
            ntile = min(_CLENSHAW_TILE, i_hi - t0 + 1)
            @inbounds for j in 1:ntile
                θ = tdt_pts[t0 + j - 1]
                sp, cp = sincospi(θ)
                s0j, c0j = sincospi(2.0 * m0 * θ)
                pos = abs(cp) >= abs(sp)
                cl_sg[j] = pos ? 1.0 : -1.0
                cl_lam[j] = pos ? -4.0 * sp * sp : 4.0 * cp * cp
                cl_s[j] = 2.0 * sp * cp
                cl_c0[j] = c0j
                cl_s0[j] = s0j
                cl_udr[j] = 0.0; cl_ddr[j] = 0.0
                cl_udi[j] = 0.0; cl_ddi[j] = 0.0
                cl_uvr[j] = 0.0; cl_dvr[j] = 0.0
                cl_uvi[j] = 0.0; cl_dvi[j] = 0.0
            end
            for k in mpert:-1:2
                ar = @inbounds real(dbob_m_f[k])
                ai = @inbounds imag(dbob_m_f[k])
                br = @inbounds real(divx_m_f[k])
                bi = @inbounds imag(divx_m_f[k])
                @inbounds @simd for j in 1:ntile
                    sgj = cl_sg[j]
                    lamj = cl_lam[j]
                    d = muladd(lamj, cl_udr[j], muladd(sgj, cl_ddr[j], ar))
                    cl_ddr[j] = d
                    cl_udr[j] = muladd(sgj, cl_udr[j], d)
                    d = muladd(lamj, cl_udi[j], muladd(sgj, cl_ddi[j], ai))
                    cl_ddi[j] = d
                    cl_udi[j] = muladd(sgj, cl_udi[j], d)
                    d = muladd(lamj, cl_uvr[j], muladd(sgj, cl_dvr[j], br))
                    cl_dvr[j] = d
                    cl_uvr[j] = muladd(sgj, cl_uvr[j], d)
                    d = muladd(lamj, cl_uvi[j], muladd(sgj, cl_dvi[j], bi))
                    cl_dvi[j] = d
                    cl_uvi[j] = muladd(sgj, cl_uvi[j], d)
                end
            end
            @inbounds @simd for j in 1:ntile
                sgj = cl_sg[j]
                hlamj = 0.5 * cl_lam[j]
                sj = cl_s[j]
                c0j = cl_c0[j]
                s0j = cl_s0[j]
                dr = muladd(hlamj, cl_udr[j], muladd(sgj, cl_ddr[j], a0r)) - sj * cl_udi[j]
                di = muladd(hlamj, cl_udi[j], muladd(sgj, cl_ddi[j], a0i)) + sj * cl_udr[j]
                vr = muladd(hlamj, cl_uvr[j], muladd(sgj, cl_dvr[j], b0r)) - sj * cl_uvi[j]
                vi = muladd(hlamj, cl_uvi[j], muladd(sgj, cl_dvi[j], b0i)) + sj * cl_uvr[j]
                idx = t0 + j - 1
                out_dbob[idx] = ComplexF64(muladd(dr, c0j, -di * s0j), muladd(dr, s0j, di * c0j))
                out_divx[idx] = ComplexF64(muladd(vr, c0j, -vi * s0j) * divxfac, muladd(vr, s0j, vi * c0j) * divxfac)
            end
        end
    end
    return nothing
end

"""
`B(θ)` used for the parallel-velocity factor: `nothing` reuses the already-sampled `B_val`
(the native fast path, where `tspl` column 1 is the `B_vpar` spline), otherwise evaluate
the supplied callback/spline.
"""
@inline _vpar_B(::Nothing, B_val::Float64, ::Float64) = B_val
@inline _vpar_B(B_vpar, ::Float64, θmod::Float64) = B_vpar(θmod)

"""
Whether `tspl` column 1 is exactly the native `B_vpar` spline, so `v_par` can reuse the
already-evaluated `B_val` instead of evaluating a duplicate spline.
"""
function _tspl_matches_bvpar(tspl, B_vpar)
    tspl isa FastInterpolations.CubicSeriesInterpolant || return false
    B_vpar isa FastInterpolations.CubicInterpolant || return false
    tspl.cache.x == B_vpar.cache.x || return false
    tspl.bc_for_solve == B_vpar.bc || return false
    size(tspl.y, 1) == length(B_vpar.y) || return false
    return @view(tspl.y[:, 1]) == B_vpar.y
end


"""
    _bounce_samples!(...old signature with B_vpar and do_matrices...)

Backward-compatible entry point used by unit tests: derives the perturbation/contiguity flags
and keeps the old v_par-from-`B_vpar` convention for custom test splines.
"""
function _bounce_samples!(
    fsi_wb::AbstractVector{Float64}, jvtheta::AbstractVector{ComplexF64}, wmu_mt, wen_mt,
    tdt_pts::Vector{Float64}, tdt_wts::Vector{Float64},
    lmda::Float64, n::Int, q::Float64, bo::Float64,
    tspl, B_vpar, chi1::Float64,
    mfac::Vector{Int}, dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, do_matrices::Bool, mpert::Int, scr::BounceScratch
)
    has_perturbation = any(!iszero, dbob_m_f) || any(!iszero, divx_m_f)
    contig_mfac = !isempty(mfac) &&
                  all(i -> mfac[i] == mfac[1] + i - 1, eachindex(mfac))
    # The numerator B_val stays tspl_f[1]; only v_par may come from B_vpar.
    vpar_source = _tspl_matches_bvpar(tspl, B_vpar) ? nothing : B_vpar
    return _bounce_samples!(fsi_wb, jvtheta, wmu_mt, wen_mt,
        tdt_pts, tdt_wts, lmda, n, q, bo, tspl, chi1,
        mfac, dbob_m_f, divx_m_f, divxfac, has_perturbation, contig_mfac, mpert, scr,
        vpar_source)
end

"""
    _bounce_samples!(fsi_wb, jvtheta, wmu_mt, wen_mt, tdt_pts, tdt_wts, lmda, n, q, bo, tspl,
                     chi1, mfac, dbob_m_f, divx_m_f, divxfac, has_perturbation, contig_mfac,
                     mpert, scr) → (total_wb, total_wd)

Sample the bounce integrands of one orbit on its θ sub-grid and integrate them: writes the cumulative
bounce action into `fsi_wb`, the action integrand into `jvtheta` and, on the matrix path, the W_μ/W_E
samples into `wmu_mt`/`wen_mt`; returns the total bounce-action and drift integrals. Nothing here depends
on the bounce harmonic. Dispatches on `wmu_mt`/`wen_mt` so the scalar path carries no matrix work.
"""
function _bounce_samples!(
    fsi_wb::AbstractVector{Float64}, jvtheta::AbstractVector{ComplexF64},
    wmu_mt::Nothing, wen_mt::Nothing,
    tdt_pts::Vector{Float64}, tdt_wts::Vector{Float64},
    lmda::Float64, n::Int, q::Float64, bo::Float64,
    tspl, chi1::Float64,
    mfac::Vector{Int}, dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, has_perturbation::Bool, contig_mfac::Bool, mpert::Int, scr::BounceScratch,
    vpar_source=nothing, tspl_fast=_prepare_tspl_4ch!(scr, tspl)
)
    ntheta = length(tdt_pts)
    theta0 = tdt_pts[1]

    # θ-sample integrands (zero-reset per λ: the loop populates 2:ntheta-1 with
    # continue/break paths that rely on unwritten entries staying 0)
    g_wb = scr.g_wb    # J·B/√v_par · dθ/dx
    g_wd = scr.g_wd    # drift integrand · dθ/dx
    fill!(g_wb, 0.0)
    fill!(g_wd, 0.0)

    # Action integrand
    fill!(jvtheta, ComplexF64(0.0))

    # Scratch for hot-loop tspl evaluation and two-pass Clenshaw assembly.
    tspl_f = scr.tspl_f
    tspl_hint = Ref(1)
    tr_B = scr.tr_B
    tr_jac = scr.tr_jac
    tr_sv = scr.tr_sv
    tr_inv_sv = scr.tr_inv_sv
    tr_backfill = scr.tr_backfill

    lmda_over_bo = lmda / bo
    half_n = ntheta ÷ 2
    last_restart_i = 1
    hold_after_mid = false
    i_break = 0

    for i in 2:ntheta-1  # Edge weights are 0 from powspace
        θ = tdt_pts[i]
        dt = tdt_wts[i]
        θmod = θ - floor(θ)

        B_val, dBdpsi, jac, djdpsi = _eval_tspl_4ch_or_fallback(tspl_fast, tspl, tspl_f, θmod, tspl_hint)

        # v_par from B_vpar (the bounce-point spline), unless this tspl is that same spline,
        # in which case the sampled B_val already is B_vpar(θmod). B_val itself is untouched.
        vpar = 1.0 - lmda_over_bo * _vpar_B(vpar_source, B_val, θmod)

        if vpar <= 0
            # Negative v_par near a bounce point: same fill rules as the Fortran bounce loop.
            if i < half_n
                fill!(view(g_wb, 1:i), 0.0)
                fill!(view(g_wd, 1:i), 0.0)
                last_restart_i = i
                continue
            else
                fill!(view(g_wb, i:ntheta), g_wb[i-1])
                fill!(view(g_wd, i:ntheta), g_wd[i-1])
                hold_after_mid = true
                i_break = i
                break
            end
        end

        sv = sqrt(vpar)
        inv_sqrt_vpar = 1.0 / sv

        # Record whether g_wb[i-1] == 0.0 before backfilling g_wb, so Pass 2 reproduces
        # jvtheta backfilling bit-for-bit.
        need_bf = (i >= 3 && @inbounds(g_wb[i-1]) == 0.0)
        @inbounds begin
            g_wb[i] = dt * jac * B_val * inv_sqrt_vpar
            g_wd[i] = dt * jac * dBdpsi * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sqrt_vpar +
                      dt * djdpsi * B_val * sv
            if has_perturbation
                tr_B[i] = B_val
                tr_jac[i] = jac
                tr_sv[i] = sv
                tr_inv_sv[i] = inv_sqrt_vpar
                tr_backfill[i] = need_bf
            end
        end

        if need_bf
            fill!(view(g_wb, 3:i-1), g_wb[i])
            fill!(view(g_wd, 3:i-1), g_wd[i])
        end
    end

    if has_perturbation
        i_start = last_restart_i + 1
        i_end = hold_after_mid ? (i_break - 1) : (ntheta - 1)
        if i_start <= i_end
            tr_dbob = scr.tr_dbob
            tr_divx = scr.tr_divx
            _eval_fourier_batch!(
                tr_dbob, tr_divx, tdt_pts, i_start, i_end,
                mfac, dbob_m_f, divx_m_f, divxfac, contig_mfac, mpert, scr)
            nq_scale = -twopi * n * q
            @inbounds for i in i_start:i_end
                dt = tdt_wts[i]
                B_val = tr_B[i]
                jac = tr_jac[i]
                sv = tr_sv[i]
                inv_sv = tr_inv_sv[i]
                phase = cis(nq_scale * (tdt_pts[i] - theta0))
                jvtheta[i] = dt * jac * B_val *
                             (tr_divx[i] * sv + tr_dbob[i] * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sv) *
                             phase
                if tr_backfill[i]
                    fill!(view(jvtheta, 2:i-1), jvtheta[i])
                end
            end
            if hold_after_mid
                fill!(view(jvtheta, i_break:ntheta), jvtheta[i_break-1])
            end
        end
    end

    # Total bounce integrals by exact-cubic quadrature on the unit x-grid (see `_quadrature_weights`);
    # with the 1/√v_par endpoint singularities the scheme matters at leading order, so not a trapezoid sum.
    cum_wb = scr.cum_wb_arr  # per-surface scratch; fully overwritten
    mul!(cum_wb, scr.cumint_W, g_wb)
    copyto!(fsi_wb, cum_wb)
    total_wb = cum_wb[ntheta]
    total_wd = dot(scr.int_w, g_wd)
    return total_wb, total_wd
end

# Perturbation-only bounce sampling reusing a cached `_EquilOrbitGeometry` (bit-exact with
# `_bounce_samples!` / `_bounce_samples_passing!`, skipping bounce-point roots and `g_wb`/`g_wd`/`fsi_wb`).
function _compute_jvtheta_from_orbit!(
    jvtheta::AbstractMatrix{ComplexF64},
    orbit::_EquilOrbitGeometry,
    n::Int, q::Float64, bo::Float64,
    tspl, B_vpar, mfac::Vector{Int},
    dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, scr::BounceScratch
)
    mpert = length(mfac)
    has_perturbation = any(!iszero, dbob_m_f) || any(!iszero, divx_m_f)
    has_perturbation || return nothing
    is_contig_mfac = !isempty(mfac) &&
                     all(i -> mfac[i] == mfac[1] + i - 1, eachindex(mfac))
    vpar_source = _tspl_matches_bvpar(tspl, B_vpar) ? nothing : B_vpar
    tspl_fast = _prepare_tspl_4ch!(scr, tspl)
    return _compute_jvtheta_from_orbit_core!(
        jvtheta, orbit, n, q, bo, tspl, vpar_source, tspl_fast,
        mfac, dbob_m_f, divx_m_f, divxfac, is_contig_mfac, mpert, scr)
end

function _compute_jvtheta_from_orbit_core!(
    jvtheta::AbstractMatrix{ComplexF64},
    orbit::_EquilOrbitGeometry,
    n::Int, q::Float64, bo::Float64,
    tspl, vpar_source, tspl_fast,
    mfac::Vector{Int}, dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, is_contig_mfac::Bool, mpert::Int, scr::BounceScratch
)
    nlmda = orbit.nlmda
    ntheta = orbit.ntheta
    half_n = ntheta ÷ 2
    nq_scale = -twopi * n * q
    tspl_f = scr.tspl_f
    tspl_hint = Ref(1)
    tr_B = scr.tr_B
    tr_jac = scr.tr_jac
    tr_sv = scr.tr_sv
    tr_inv_sv = scr.tr_inv_sv
    tr_backfill = scr.tr_backfill
    tr_dbob = scr.tr_dbob
    tr_divx = scr.tr_divx

    passing_prepared = false
    pass_dbob = scr.pass_dbob
    pass_divx = scr.pass_divx

    for ilmda in 1:nlmda
        orbit.valid[ilmda] || continue
        lmda = orbit.lambda[ilmda]
        lmda_over_bo = lmda / bo
        sigma = orbit.sigma[ilmda]
        jv_col = view(jvtheta, :, ilmda)

        if sigma == 1
            if !passing_prepared
                _eval_fourier_batch!(
                    pass_dbob, pass_divx, orbit.pass_tdt_pts, 2, ntheta - 1,
                    mfac, dbob_m_f, divx_m_f, divxfac, is_contig_mfac, mpert, scr)
                passing_prepared = true
            end
            tdt_wts = orbit.pass_tdt_wts
            pass_B = orbit.pass_B
            pass_Bvpar = orbit.pass_Bvpar
            pass_jac = orbit.pass_jac
            pass_phase = orbit.pass_phase
            prev_gwb_zero = true
            @inbounds for i in 2:(ntheta - 1)
                vpar = 1.0 - lmda_over_bo * pass_Bvpar[i]
                if vpar <= 0
                    if i < half_n
                        fill!(view(jv_col, 1:i), ComplexF64(0.0))
                        prev_gwb_zero = true
                        continue
                    else
                        fill!(view(jv_col, i:ntheta), jv_col[i-1])
                        break
                    end
                end
                dt = tdt_wts[i]
                B_val = pass_B[i]
                jac = pass_jac[i]
                sv = sqrt(vpar)
                inv_sv = 1.0 / sv
                gwb_i = dt * jac * B_val * inv_sv
                jv_col[i] = dt * jac * B_val *
                            (pass_divx[i] * sv + pass_dbob[i] * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sv) *
                            pass_phase[i]
                if i >= 3 && prev_gwb_zero
                    fill!(view(jv_col, 2:i-1), jv_col[i])
                end
                prev_gwb_zero = (gwb_i == 0.0)
            end
        else
            t1 = @inbounds orbit.orbit_t1[ilmda]
            t2 = @inbounds orbit.orbit_t2[ilmda]
            _fill_powspace!(scr.tdt_pts, scr.tdt_wts, t1, t2, 4, "both")
            tdt_pts = scr.tdt_pts
            tdt_wts = scr.tdt_wts
            theta0 = tdt_pts[1]
            last_restart_i = 1
            hold_after_mid = false
            i_break = 0
            prev_gwb_zero = true
            for i in 2:(ntheta - 1)
                θ = tdt_pts[i]
                dt = tdt_wts[i]
                θmod = θ - floor(θ)
                B_val, jac = _eval_tspl_2ch_or_fallback(tspl_fast, tspl, tspl_f, θmod, tspl_hint)
                vpar = 1.0 - lmda_over_bo * _vpar_B(vpar_source, B_val, θmod)
                if vpar <= 0
                    if i < half_n
                        last_restart_i = i
                        prev_gwb_zero = true
                        continue
                    else
                        hold_after_mid = true
                        i_break = i
                        break
                    end
                end
                sv = sqrt(vpar)
                inv_sv = 1.0 / sv
                gwb_i = dt * jac * B_val * inv_sv
                need_bf = (i >= 3 && prev_gwb_zero)
                @inbounds begin
                    tr_B[i] = B_val
                    tr_jac[i] = jac
                    tr_sv[i] = sv
                    tr_inv_sv[i] = inv_sv
                    tr_backfill[i] = need_bf
                end
                prev_gwb_zero = (gwb_i == 0.0)
            end
            i_start = last_restart_i + 1
            i_end = hold_after_mid ? (i_break - 1) : (ntheta - 1)
            if i_start <= i_end
                _eval_fourier_batch!(
                    tr_dbob, tr_divx, tdt_pts, i_start, i_end,
                    mfac, dbob_m_f, divx_m_f, divxfac, is_contig_mfac, mpert, scr)
                @inbounds for i in i_start:i_end
                    dt = tdt_wts[i]
                    B_val = tr_B[i]
                    jac = tr_jac[i]
                    sv = tr_sv[i]
                    inv_sv = tr_inv_sv[i]
                    phase = cis(nq_scale * (tdt_pts[i] - theta0))
                    jv_col[i] = dt * jac * B_val *
                                (tr_divx[i] * sv + tr_dbob[i] * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sv) *
                                phase
                    if tr_backfill[i]
                        fill!(view(jv_col, 2:i-1), jv_col[i])
                    end
                end
                if hold_after_mid
                    fill!(view(jv_col, i_break:ntheta), jv_col[i_break-1])
                end
            end
        end
    end
    return nothing
end

function _bounce_samples!(
    fsi_wb::AbstractVector{Float64}, jvtheta::AbstractVector{ComplexF64},
    wmu_mt::AbstractMatrix{ComplexF64}, wen_mt::AbstractMatrix{ComplexF64},
    tdt_pts::Vector{Float64}, tdt_wts::Vector{Float64},
    lmda::Float64, n::Int, q::Float64, bo::Float64,
    tspl, chi1::Float64,
    mfac::Vector{Int}, dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, has_perturbation::Bool, contig_mfac::Bool, mpert::Int, scr::BounceScratch,
    vpar_source=nothing, tspl_fast=_prepare_tspl_4ch!(scr, tspl)
)
    ntheta = length(tdt_pts)
    theta0 = tdt_pts[1]

    # θ-sample integrands (zero-reset per λ: the loop populates 2:ntheta-1 with
    # continue/break paths that rely on unwritten entries staying 0)
    g_wb = scr.g_wb    # J·B/√v_par · dθ/dx
    g_wd = scr.g_wd    # drift integrand · dθ/dx
    fill!(g_wb, 0.0)
    fill!(g_wd, 0.0)

    # Action integrand
    fill!(jvtheta, ComplexF64(0.0))

    # W vectors for matrix path
    fill!(wmu_mt, ComplexF64(0.0))
    fill!(wen_mt, ComplexF64(0.0))

    # Scratch for hot-loop tspl evaluation + Fourier-basis buffer (fully written per use).
    tspl_f = scr.tspl_f
    expm = scr.expm
    tspl_hint = Ref(1)

    # Hot-loop invariants.
    lmda_over_bo = lmda / bo
    inv2chi1 = 0.5 / chi1

    for i in 2:ntheta-1  # Edge weights are 0 from powspace
        θ = tdt_pts[i]
        dt = tdt_wts[i]
        θmod = θ - floor(θ)

        B_val, dBdpsi, jac, djdpsi = _eval_tspl_4ch_or_fallback(tspl_fast, tspl, tspl_f, θmod, tspl_hint)

        # v_par from B_vpar (the bounce-point spline), unless this tspl is that same spline,
        # in which case the sampled B_val already is B_vpar(θmod). B_val itself is untouched.
        vpar = 1.0 - lmda_over_bo * _vpar_B(vpar_source, B_val, θmod)

        if vpar <= 0
            # Negative v_par near a bounce point: same fill rules as the Fortran bounce loop.
            if i < ntheta ÷ 2
                # Before midpoint: restart — zero everything up to this sample.
                fill!(view(g_wb, 1:i), 0.0)
                fill!(view(g_wd, 1:i), 0.0)
                fill!(view(jvtheta, 1:i), ComplexF64(0.0))
                continue
            else
                # After midpoint: hold the previous sample to the end of the grid.
                fill!(view(g_wb, i:ntheta), g_wb[i-1])
                fill!(view(g_wd, i:ntheta), g_wd[i-1])
                fill!(view(jvtheta, i:ntheta), jvtheta[i-1])
                break
            end
        end

        sv = sqrt(vpar)
        inv_sqrt_vpar = 1.0 / sv

        # Bounce integrands
        g_wb[i] = dt * jac * B_val * inv_sqrt_vpar
        g_wd[i] = dt * jac * dBdpsi * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sqrt_vpar +
                  dt * djdpsi * B_val * sv

        # Fourier modes at this θ, fused with the perturbation sums when present.
        dbob = ComplexF64(0.0)
        divx = ComplexF64(0.0)
        if contig_mfac
            m0 = mfac[1]
            step = cispi(2.0 * θ)
            if has_perturbation
                @inbounds for b in 1:16:mpert
                    e = cispi(2.0 * (m0 + b - 1) * θ)
                    hi = min(b + 15, mpert)
                    for mi in b:hi
                        expm[mi] = e
                        dbob += dbob_m_f[mi] * e
                        divx += divx_m_f[mi] * e
                        e *= step
                    end
                end
            else
                @inbounds for b in 1:16:mpert
                    e = cispi(2.0 * (m0 + b - 1) * θ)
                    hi = min(b + 15, mpert)
                    for mi in b:hi
                        expm[mi] = e
                        e *= step
                    end
                end
            end
        else
            if has_perturbation
                @inbounds for mi in 1:mpert
                    e = cispi(2.0 * mfac[mi] * θ)
                    expm[mi] = e
                    dbob += dbob_m_f[mi] * e
                    divx += divx_m_f[mi] * e
                end
            else
                @inbounds for mi in 1:mpert
                    expm[mi] = cispi(2.0 * mfac[mi] * θ)
                end
            end
        end

        phase = cis(-twopi * n * q * (θ - theta0))

        if has_perturbation
            divx *= divxfac
            # Action integrand
            jvtheta[i] = dt * jac * B_val *
                         (divx * sv + dbob * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sqrt_vpar) *
                         phase
        end

        # W vectors for matrix path
        wmu_pre = dt * lmda_over_bo
        wen_pre = dt
        @inbounds for mi in 1:mpert
            wmu_mt[mi, i] = wmu_pre * expm[mi] * inv_sqrt_vpar * phase * inv2chi1
            wen_mt[mi, i] = wen_pre * expm[mi] / B_val * inv_sqrt_vpar * phase * inv2chi1
        end

        # Smooth backfill for points zeroed before a restart. Exact equality with
        # 0.0 is safe: the restart branch set these entries with fill!(…, 0.0).
        if i >= 3 && g_wb[i-1] == 0.0
            fill!(view(g_wb, 3:i-1), g_wb[i])
            fill!(view(g_wd, 3:i-1), g_wd[i])
            fill!(view(jvtheta, 2:i-1), jvtheta[i])
        end
    end

    # Total bounce integrals by exact-cubic quadrature on the unit x-grid (see `_quadrature_weights`);
    # with the 1/√v_par endpoint singularities the scheme matters at leading order, so not a trapezoid sum.
    cum_wb = scr.cum_wb_arr  # per-surface scratch; fully overwritten
    mul!(cum_wb, scr.cumint_W, g_wb)
    copyto!(fsi_wb, cum_wb)
    total_wb = cum_wb[ntheta]
    total_wd = dot(scr.int_w, g_wd)
    return total_wb, total_wd
end

"""
    _bounce_harmonic_tail(fsi_wb, jvtheta, wmu_mt, wen_mt, total_wb, wbbar, lnq, sigma, ro,
                          mpert, smat, tmat, xmat, symat, tzmat, scr) → (dJdJ, wmats_lmda)

The bounce-harmonic-dependent end of the bounce integral for one λ: the phase factor
`exp(−2πi·lnq·fsi_wb/((2−σ)·total_wb))`, the action bounce integral |δJ|² and, on the matrix path,
the bounce-averaged W vectors and their packed outer products. Dispatches on `wmu_mt`/`wen_mt`.
"""
function _bounce_harmonic_tail(
    fsi_wb::AbstractVector{Float64}, jvtheta::AbstractVector{ComplexF64},
    wmu_mt::Nothing, wen_mt::Nothing,
    total_wb::Float64, wbbar::Float64, lnq::Float64, sigma::Int, ro::Float64,
    mpert::Int, smat, tmat, xmat, symat, tzmat, scr::BounceScratch
)
    ntheta = length(fsi_wb)

    # ptot_i = pl_i + (1-σ)/pl_i with |pl_i| = 1, so 1/pl_i = conj(pl_i).
    arg_scale = -twopi * lnq / ((2 - sigma) * total_wb)
    bj_integral = ComplexF64(0.0)
    if sigma == 0
        re = 0.0
        im_acc = 0.0
        @inbounds for i in 1:ntheta
            w_c = scr.int_w[i] * cos(arg_scale * fsi_wb[i])
            jv = jvtheta[i]
            re += w_c * real(jv)
            im_acc -= w_c * imag(jv)
        end
        bj_integral = ComplexF64(2.0 * re, 2.0 * im_acc)
    elseif sigma == 1
        @inbounds for i in 1:ntheta
            bj_integral += scr.int_w[i] * (conj(jvtheta[i]) * cis(arg_scale * fsi_wb[i]))
        end
    else
        @inbounds for i in 1:ntheta
            p = cis(arg_scale * fsi_wb[i])
            bj_integral += scr.int_w[i] * (conj(jvtheta[i]) * (p + (1 - sigma) * conj(p)))
        end
    end

    # |δJ|² — division by 2 corrects the quadratic form
    dJdJ_val = wbbar * abs(bj_integral)^2 / 2.0 / ro^2
    return dJdJ_val, nothing
end

function _bounce_harmonic_tail(
    fsi_wb::AbstractVector{Float64}, jvtheta::AbstractVector{ComplexF64},
    wmu_mt::AbstractMatrix{ComplexF64}, wen_mt::AbstractMatrix{ComplexF64},
    total_wb::Float64, wbbar::Float64, lnq::Float64, sigma::Int, ro::Float64,
    mpert::Int,
    smat::Matrix{ComplexF64}, tmat::Matrix{ComplexF64}, xmat::Matrix{ComplexF64},
    symat::Matrix{ComplexF64}, tzmat::Matrix{ComplexF64}, scr::BounceScratch
)
    ntheta = length(fsi_wb)

    # ptot_i = pl_i + (1-σ)/pl_i with |pl_i| = 1, so 1/pl_i = conj(pl_i).
    # Overwrite pl in place: it is not needed in its raw form again.
    pl_denom = (2 - sigma) * total_wb
    arg_scale = -twopi * lnq / pl_denom
    pl = scr.pl  # per-surface scratch; fully overwritten
    if sigma == 0
        @inbounds for i in 1:ntheta
            pl[i] = ComplexF64(2.0 * cos(arg_scale * fsi_wb[i]), 0.0)
        end
    elseif sigma == 1
        @inbounds for i in 1:ntheta
            pl[i] = cis(arg_scale * fsi_wb[i])
        end
    else
        @inbounds for i in 1:ntheta
            p = cis(arg_scale * fsi_wb[i])
            pl[i] = p + (1 - sigma) * conj(p)
        end
    end

    # Action bounce integral (exact-cubic quadrature, as for the totals above).
    bj_samples = scr.bj_samples
    @inbounds for i in 1:ntheta
        bj_samples[i] = conj(jvtheta[i]) * pl[i]
    end
    bj_integral = dot(scr.int_w, bj_samples)

    # |δJ|² — division by 2 corrects the quadratic form
    dJdJ_val = wbbar * abs(bj_integral)^2 / 2.0 / ro^2

    # Per mode, exact-cubic quadrature of conj(W_m(θ))·ptot(θ).
    wmu_ba = scr.wmu_ba
    wen_ba = scr.wen_ba
    wsamp = scr.wsamp
    @inbounds for mi in 1:mpert
        for i in 1:ntheta
            wsamp[i] = conj(wmu_mt[mi, i]) * pl[i]
        end
        wmu_ba[mi] = conj(dot(scr.int_w, wsamp))
        for i in 1:ntheta
            wsamp[i] = conj(wen_mt[mi, i]) * pl[i]
        end
        wen_ba[mi] = conj(dot(scr.int_w, wsamp))
    end

    # W_X = W_μ⋅X; W_Y = W_μ⋅(3S+Y) − 2W_E⋅S; W_Z = W_μ⋅(3T+Z) − 2W_E⋅T.
    # These are row-vector products, so transpose (NOT adjoint: no conjugation).
    wx = scr.wx
    wy = scr.wy
    wz = scr.wz
    wtmp = scr.wtmp
    mul!(wx, transpose(xmat), wmu_ba)
    mul!(wy, transpose(symat), wmu_ba)
    mul!(wtmp, transpose(smat), wen_ba)
    @. wy -= 2.0 * wtmp
    mul!(wz, transpose(tzmat), wmu_ba)
    mul!(wtmp, transpose(tmat), wen_ba)
    @. wz -= 2.0 * wtmp

    # Scale by wbbar/ro²
    scale = wbbar / ro^2
    Mu = (mpert * (mpert + 1)) ÷ 2
    wmats_lmda = scr.wmats_lmda  # fully overwritten below

    # A (Hermitian): upper triangle of W_Z†W_Z, rank-1 → conj(wz[i])·wz[j].
    off = 0
    @inbounds for j in 1:mpert, i in 1:j
        wmats_lmda[off+_tri_idx(i, j)] = conj(wz[i]) * wz[j] * scale
    end
    off += Mu
    # D (Hermitian): upper triangle of W_X†W_X.
    @inbounds for j in 1:mpert, i in 1:j
        wmats_lmda[off+_tri_idx(i, j)] = conj(wx[i]) * wx[j] * scale
    end
    off += Mu
    # H (Hermitian): upper triangle of W_Y†W_Y.
    @inbounds for j in 1:mpert, i in 1:j
        wmats_lmda[off+_tri_idx(i, j)] = conj(wy[i]) * wy[j] * scale
    end
    off += Mu
    # B (full): W_Z†W_X.
    @inbounds for j in 1:mpert, i in 1:mpert
        wmats_lmda[off+_full_idx(i, j, mpert)] = conj(wz[i]) * wx[j] * scale
    end
    off += mpert^2
    # C (full): W_Z†W_Y.
    @inbounds for j in 1:mpert, i in 1:mpert
        wmats_lmda[off+_full_idx(i, j, mpert)] = conj(wz[i]) * wy[j] * scale
    end
    off += mpert^2
    # E (full): W_X†W_Y.
    @inbounds for j in 1:mpert, i in 1:mpert
        wmats_lmda[off+_full_idx(i, j, mpert)] = conj(wx[i]) * wy[j] * scale
    end

    return dJdJ_val, wmats_lmda
end

"""
    _prepare_passing_cache!(scr, n, q, tspl, mfac, dbob_m_f, divx_m_f, divxfac,
                            has_perturbation, contig_mfac, mpert, do_matrices, vpar_source)

Populate the λ-independent passing-orbit (`σ == 1`) fields on `scr` once per surface: spline
evaluations `(B, B_vpar, dB/dψ, J, dJ/dψ)`, perturbation Fourier sums `(dbob, divx)`,
`phase = cis(-2πnq(θ - θ0))`, and (on the matrix path) `pass_expm[1:mpert, i]`.
"""
function _prepare_passing_cache!(
    scr::BounceScratch, n::Int, q::Float64,
    tspl, mfac::Vector{Int},
    dbob_m_f::Vector{ComplexF64}, divx_m_f::Vector{ComplexF64},
    divxfac::Float64, has_perturbation::Bool, contig_mfac::Bool,
    mpert::Int, do_matrices::Bool, vpar_source,
    tspl_fast=_prepare_tspl_4ch!(scr, tspl)
)
    tdt_pts = scr.pass_tdt_pts
    ntheta = length(tdt_pts)
    theta0 = tdt_pts[1]
    tspl_f = scr.tspl_f
    tspl_hint = Ref(1)
    pass_B = scr.pass_B
    pass_Bvpar = scr.pass_Bvpar
    pass_dBdpsi = scr.pass_dBdpsi
    pass_jac = scr.pass_jac
    pass_djdpsi = scr.pass_djdpsi
    pass_dbob = scr.pass_dbob
    pass_divx = scr.pass_divx
    pass_phase = scr.pass_phase
    pass_expm = scr.pass_expm
    nq_scale = -twopi * n * q

    for i in 2:(ntheta-1)
        θ = tdt_pts[i]
        θmod = θ - floor(θ)
        B_val, dBdpsi, jac, djdpsi = _eval_tspl_4ch_or_fallback(tspl_fast, tspl, tspl_f, θmod, tspl_hint)
        @inbounds begin
            pass_B[i] = B_val
            pass_Bvpar[i] = _vpar_B(vpar_source, B_val, θmod)
            pass_dBdpsi[i] = dBdpsi
            pass_jac[i] = jac
            pass_djdpsi[i] = djdpsi
        end

        if do_matrices
            dbob = ComplexF64(0.0)
            divx = ComplexF64(0.0)
            if contig_mfac
                m0 = mfac[1]
                step = cispi(2.0 * θ)
                if has_perturbation
                    @inbounds for b in 1:16:mpert
                        e = cispi(2.0 * (m0 + b - 1) * θ)
                        hi = min(b + 15, mpert)
                        for mi in b:hi
                            pass_expm[mi, i] = e
                            dbob += dbob_m_f[mi] * e
                            divx += divx_m_f[mi] * e
                            e *= step
                        end
                    end
                else
                    @inbounds for b in 1:16:mpert
                        e = cispi(2.0 * (m0 + b - 1) * θ)
                        hi = min(b + 15, mpert)
                        for mi in b:hi
                            pass_expm[mi, i] = e
                            e *= step
                        end
                    end
                end
            else
                if has_perturbation
                    @inbounds for mi in 1:mpert
                        e = cispi(2.0 * mfac[mi] * θ)
                        pass_expm[mi, i] = e
                        dbob += dbob_m_f[mi] * e
                        divx += divx_m_f[mi] * e
                    end
                else
                    @inbounds for mi in 1:mpert
                        pass_expm[mi, i] = cispi(2.0 * mfac[mi] * θ)
                    end
                end
            end
            @inbounds begin
                pass_phase[i] = cis(nq_scale * (θ - theta0))
                if has_perturbation
                    pass_dbob[i] = dbob
                    pass_divx[i] = divx * divxfac
                end
            end
        else
            @inbounds pass_phase[i] = cis(nq_scale * (θ - theta0))
        end
    end

    if !do_matrices && has_perturbation
        # Use the exact same tiled Clenshaw Fourier kernel as `_bounce_samples!` so passing
        # cache stays bit-for-bit `==` to direct `_bounce_samples!`.
        _eval_fourier_batch!(
            pass_dbob, pass_divx, tdt_pts, 2, ntheta - 1,
            mfac, dbob_m_f, divx_m_f, divxfac, contig_mfac, mpert, scr)
    end
    return nothing
end

"""
    _bounce_samples_passing!(fsi_wb, jvtheta, wmu_mt, wen_mt, lmda, bo, chi1,
                             has_perturbation, mpert, scr) → (total_wb, total_wd)

Passing-orbit (`σ == 1`) bounce sampling using the surface-invariant cache prepared by
[`_prepare_passing_cache!`](@ref). Bit-exact (0.0 ULP) with `_bounce_samples!`.
"""
function _bounce_samples_passing!(
    fsi_wb::AbstractVector{Float64}, jvtheta::AbstractVector{ComplexF64},
    ::Nothing, ::Nothing,
    lmda::Float64, bo::Float64, ::Float64,
    has_perturbation::Bool, ::Int, scr::BounceScratch
)
    tdt_wts = scr.pass_tdt_wts
    ntheta = length(tdt_wts)
    g_wb = scr.g_wb
    g_wd = scr.g_wd
    fill!(g_wb, 0.0)
    fill!(g_wd, 0.0)
    fill!(jvtheta, ComplexF64(0.0))

    pass_B = scr.pass_B
    pass_Bvpar = scr.pass_Bvpar
    pass_dBdpsi = scr.pass_dBdpsi
    pass_jac = scr.pass_jac
    pass_djdpsi = scr.pass_djdpsi
    pass_dbob = scr.pass_dbob
    pass_divx = scr.pass_divx
    pass_phase = scr.pass_phase
    lmda_over_bo = lmda / bo

    @inbounds for i in 2:(ntheta-1)
        vpar = 1.0 - lmda_over_bo * pass_Bvpar[i]
        if vpar <= 0
            if i < ntheta ÷ 2
                fill!(view(g_wb, 1:i), 0.0)
                fill!(view(g_wd, 1:i), 0.0)
                fill!(view(jvtheta, 1:i), ComplexF64(0.0))
                continue
            else
                fill!(view(g_wb, i:ntheta), g_wb[i-1])
                fill!(view(g_wd, i:ntheta), g_wd[i-1])
                fill!(view(jvtheta, i:ntheta), jvtheta[i-1])
                break
            end
        end

        dt = tdt_wts[i]
        B_val = pass_B[i]
        dBdpsi = pass_dBdpsi[i]
        jac = pass_jac[i]
        djdpsi = pass_djdpsi[i]
        sv = sqrt(vpar)
        inv_sqrt_vpar = 1.0 / sv

        g_wb[i] = dt * jac * B_val * inv_sqrt_vpar
        g_wd[i] = dt * jac * dBdpsi * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sqrt_vpar +
                  dt * djdpsi * B_val * sv

        if has_perturbation
            jvtheta[i] = dt * jac * B_val *
                         (pass_divx[i] * sv + pass_dbob[i] * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sqrt_vpar) *
                         pass_phase[i]
        end

        if i >= 3 && g_wb[i-1] == 0.0
            fill!(view(g_wb, 3:i-1), g_wb[i])
            fill!(view(g_wd, 3:i-1), g_wd[i])
            fill!(view(jvtheta, 2:i-1), jvtheta[i])
        end
    end

    cum_wb = scr.cum_wb_arr
    mul!(cum_wb, scr.cumint_W, g_wb)
    copyto!(fsi_wb, cum_wb)
    total_wb = cum_wb[ntheta]
    total_wd = dot(scr.int_w, g_wd)
    return total_wb, total_wd
end

function _bounce_samples_passing!(
    fsi_wb::AbstractVector{Float64}, jvtheta::AbstractVector{ComplexF64},
    wmu_mt::AbstractMatrix{ComplexF64}, wen_mt::AbstractMatrix{ComplexF64},
    lmda::Float64, bo::Float64, chi1::Float64,
    has_perturbation::Bool, mpert::Int, scr::BounceScratch
)
    tdt_wts = scr.pass_tdt_wts
    ntheta = length(tdt_wts)
    g_wb = scr.g_wb
    g_wd = scr.g_wd
    fill!(g_wb, 0.0)
    fill!(g_wd, 0.0)
    fill!(jvtheta, ComplexF64(0.0))
    fill!(wmu_mt, ComplexF64(0.0))
    fill!(wen_mt, ComplexF64(0.0))

    pass_B = scr.pass_B
    pass_Bvpar = scr.pass_Bvpar
    pass_dBdpsi = scr.pass_dBdpsi
    pass_jac = scr.pass_jac
    pass_djdpsi = scr.pass_djdpsi
    pass_dbob = scr.pass_dbob
    pass_divx = scr.pass_divx
    pass_phase = scr.pass_phase
    pass_expm = scr.pass_expm
    lmda_over_bo = lmda / bo
    inv2chi1 = 0.5 / chi1

    @inbounds for i in 2:(ntheta-1)
        vpar = 1.0 - lmda_over_bo * pass_Bvpar[i]
        if vpar <= 0
            if i < ntheta ÷ 2
                fill!(view(g_wb, 1:i), 0.0)
                fill!(view(g_wd, 1:i), 0.0)
                fill!(view(jvtheta, 1:i), ComplexF64(0.0))
                continue
            else
                fill!(view(g_wb, i:ntheta), g_wb[i-1])
                fill!(view(g_wd, i:ntheta), g_wd[i-1])
                fill!(view(jvtheta, i:ntheta), jvtheta[i-1])
                break
            end
        end

        dt = tdt_wts[i]
        B_val = pass_B[i]
        dBdpsi = pass_dBdpsi[i]
        jac = pass_jac[i]
        djdpsi = pass_djdpsi[i]
        sv = sqrt(vpar)
        inv_sqrt_vpar = 1.0 / sv

        g_wb[i] = dt * jac * B_val * inv_sqrt_vpar
        g_wd[i] = dt * jac * dBdpsi * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sqrt_vpar +
                  dt * djdpsi * B_val * sv

        phase = pass_phase[i]
        if has_perturbation
            jvtheta[i] = dt * jac * B_val *
                         (pass_divx[i] * sv + pass_dbob[i] * (1.0 - 1.5 * lmda_over_bo * B_val) * inv_sqrt_vpar) *
                         phase
        end

        wmu_pre = dt * lmda_over_bo
        wen_pre = dt
        for mi in 1:mpert
            ex = pass_expm[mi, i]
            wmu_mt[mi, i] = wmu_pre * ex * inv_sqrt_vpar * phase * inv2chi1
            wen_mt[mi, i] = wen_pre * ex / B_val * inv_sqrt_vpar * phase * inv2chi1
        end

        if i >= 3 && g_wb[i-1] == 0.0
            fill!(view(g_wb, 3:i-1), g_wb[i])
            fill!(view(g_wd, 3:i-1), g_wd[i])
            fill!(view(jvtheta, 2:i-1), jvtheta[i])
        end
    end

    cum_wb = scr.cum_wb_arr
    mul!(cum_wb, scr.cumint_W, g_wb)
    copyto!(fsi_wb, cum_wb)
    total_wb = cum_wb[ntheta]
    total_wd = dot(scr.int_w, g_wd)
    return total_wb, total_wd
end

"""
    _matrix_harmonic_from_pl!(wmu_mt, wen_mt, wjv_re, wjv_im, pl, wbbar, ro, mpert,
                              smat, tmat, xmat, symat, tzmat, scr) → (dJdJ_val, wmats_lmda)

Matrix-path reduction for one `(λ, ℓ)` given precomputed phase vector `pl[1:ntheta]`: computes
`dJdJ`, contracts `wmu_mt`/`wen_mt` via stride-1 `mul!`, forms `W_X, W_Y, W_Z`, and packs the
6 outer products into `scr.wmats_lmda`.
"""
function _matrix_harmonic_from_pl!(
    wmu_mt::AbstractMatrix{ComplexF64}, wen_mt::AbstractMatrix{ComplexF64},
    wjv_re::Vector{Float64}, wjv_im::Vector{Float64},
    pl::Vector{ComplexF64},
    wbbar::Float64, ro::Float64, mpert::Int,
    smat::Matrix{ComplexF64}, tmat::Matrix{ComplexF64}, xmat::Matrix{ComplexF64},
    symat::Matrix{ComplexF64}, tzmat::Matrix{ComplexF64}, scr::BounceScratch
)
    ntheta = length(pl)
    int_w = scr.int_w
    wpl = scr.bh_wpl

    bj_re = 0.0
    bj_im = 0.0
    @inbounds @simd for i in 1:ntheta
        p = pl[i]
        pr = real(p)
        pi_ = imag(p)
        wr = wjv_re[i]
        wi = wjv_im[i]
        bj_re += wr * pr - wi * pi_
        bj_im += wr * pi_ + wi * pr
        wpl[i] = int_w[i] * conj(p)
    end
    dJdJ_val = wbbar * (bj_re * bj_re + bj_im * bj_im) / 2.0 / ro^2

    # conj(dot(int_w, conj(W) .* pl)) == W * (int_w .* conj(pl))
    wmu_ba = scr.wmu_ba
    wen_ba = scr.wen_ba
    mul!(wmu_ba, wmu_mt, wpl)
    mul!(wen_ba, wen_mt, wpl)

    wx = scr.wx
    wy = scr.wy
    wz = scr.wz
    wtmp = scr.wtmp
    mul!(wx, transpose(xmat), wmu_ba)
    mul!(wy, transpose(symat), wmu_ba)
    mul!(wtmp, transpose(smat), wen_ba)
    @. wy -= 2.0 * wtmp
    mul!(wz, transpose(tzmat), wmu_ba)
    mul!(wtmp, transpose(tmat), wen_ba)
    @. wz -= 2.0 * wtmp

    scale = wbbar / ro^2
    Mu = (mpert * (mpert + 1)) ÷ 2
    wmats_lmda = scr.wmats_lmda

    off = 0
    @inbounds for j in 1:mpert, i in 1:j
        wmats_lmda[off+_tri_idx(i, j)] = conj(wz[i]) * wz[j] * scale
    end
    off += Mu
    @inbounds for j in 1:mpert, i in 1:j
        wmats_lmda[off+_tri_idx(i, j)] = conj(wx[i]) * wx[j] * scale
    end
    off += Mu
    @inbounds for j in 1:mpert, i in 1:j
        wmats_lmda[off+_tri_idx(i, j)] = conj(wy[i]) * wy[j] * scale
    end
    off += Mu
    @inbounds for j in 1:mpert, i in 1:mpert
        wmats_lmda[off+_full_idx(i, j, mpert)] = conj(wz[i]) * wx[j] * scale
    end
    off += mpert^2
    @inbounds for j in 1:mpert, i in 1:mpert
        wmats_lmda[off+_full_idx(i, j, mpert)] = conj(wz[i]) * wy[j] * scale
    end
    off += mpert^2
    @inbounds for j in 1:mpert, i in 1:mpert
        wmats_lmda[off+_full_idx(i, j, mpert)] = conj(wx[i]) * wy[j] * scale
    end

    return dJdJ_val, wmats_lmda
end
