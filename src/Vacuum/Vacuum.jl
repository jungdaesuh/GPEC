module Vacuum

using TOML, SpecialFunctions, LinearAlgebra, Printf
using FastInterpolations
using FastGaussQuadrature: gausslegendre
using StaticArrays: SVector
using SparseArrays
using AdaptiveArrayPools

import ..Equilibrium
import ..Utilities
using ..Utilities.FourierTransforms: FourierTransform, compute_fourier_coefficients

include("Utilities.jl")
include("DataTypes.jl")
include("Symmetry3D.jl")
include("PnQuadCache.jl")
include("Kernel2D.jl")
include("Kernel3D.jl")

export VacuumInput, VacuumResponse, WallSettings
export compute_vacuum_response, compute_vacuum_response!
export extract_plasma_surface_at_psi
export PlasmaGeometry

__init__() = (_RUNTIME_AVX512F[] = _detect_avx512f())

# Relative anti-Hermitian residual above which we warn that the vacuum grid should be refined.
const _HERMITICITY_WARN_TOL = 1e-4

# Activation counters for the optimized branches. The vacuum tests reset and read them to prove the
# parity reducer and the wall-matrix cache actually ran instead of silently falling back.
const _PARITY_PATH_ACTIVATIONS = Threads.Atomic{Int}(0)
const _WALL_CACHE_HITS = Threads.Atomic{Int}(0)

"""
    _warn_and_symmetrize!(mat, name)

Replace `mat` by its Hermitian part in place, warning first if the anti-Hermitian residual exceeds
`_HERMITICITY_WARN_TOL`.

The matrices passed here are Hermitian in exact arithmetic — δW_v = ξ†Wᵛξ is a real energy, and Iᵛ
is the inverse of the Hermitian surface inductance up to a real scalar — so any anti-Hermitian part
is a discretization artifact that vanishes as the vacuum grid is refined.
"""
function _warn_and_symmetrize!(mat::AbstractMatrix, name::String)
    herm_norm = norm(mat + mat')
    if herm_norm > 0
        # Relative anti-Hermitian residual ‖½(M−M†)‖/‖½(M+M†)‖
        rel_residual = norm(mat - mat') / herm_norm
        if rel_residual > _HERMITICITY_WARN_TOL
            @warn "$name is non-Hermitian above tolerance $(rel_residual) > $(_HERMITICITY_WARN_TOL) before " *
                  "symmetrization. Increase vacuum grid resolution to reduce it."
        end
    end
    hermitianpart!(mat)
end

"""
    _WallMatrixCache

Per-call cache of the wall–wall kernel block keyed by toroidal mode. Reuse is allowed only for a
non-conformal wall whose coordinates exactly match the cached contour; conformal walls scale with
the plasma surface and are never cached. Full-matrix and parity-reduced blocks live in separate
dictionaries so alternating symmetric and asymmetric solves never cross-contaminate.

## Fields

  - `lock::Threads.SpinLock`: Guard for concurrent cache lookups and updates
  - `valid::Bool`: Whether cached coordinates and blocks are populated
  - `x::Vector{Float64}`: Cached wall R-coordinates
  - `z::Vector{Float64}`: Cached wall Z-coordinates
  - `blocks::Dict{Int,Matrix{Float64}}`: Full `mtheta × mtheta` wall–wall blocks keyed by toroidal mode `n`
  - `order::Vector{Int}`: FIFO eviction queue for `blocks`
  - `parity_blocks::Dict{Int,Tuple{Matrix{Float64},Matrix{Float64}}}`: Even/odd parity wall–wall block pairs keyed by `n`
  - `parity_order::Vector{Int}`: FIFO eviction queue for `parity_blocks`
"""
mutable struct _WallMatrixCache
    lock::Threads.SpinLock
    valid::Bool
    x::Vector{Float64}
    z::Vector{Float64}
    blocks::Dict{Int,Matrix{Float64}}
    order::Vector{Int}
    parity_blocks::Dict{Int,Tuple{Matrix{Float64},Matrix{Float64}}}
    parity_order::Vector{Int}
end

_WallMatrixCache() = _WallMatrixCache(
    Threads.SpinLock(), false, Float64[], Float64[],
    Dict{Int,Matrix{Float64}}(), Int[],
    Dict{Int,Tuple{Matrix{Float64},Matrix{Float64}}}(), Int[]
)

function _wall_wall_block!(
    grad_green::AbstractMatrix{Float64},
    green_temp::AbstractMatrix{Float64},
    wall::WallGeometry,
    wall_settings::Union{Nothing,WallSettings},
    n::Int,
    mtheta::Int,
    cache::Union{Nothing,_WallMatrixCache},
    threaded::Bool
)
    rows = (mtheta+1):(2mtheta)
    if cache === nothing || wall_settings isa ConformalWall
        compute_2D_kernel_matrices!(grad_green, green_temp, wall, wall, n; threaded)
        return nothing
    end

    cached = nothing
    @lock cache.lock begin
        if cache.valid && cache.x == wall.x && cache.z == wall.z
            cached = get(cache.blocks, n, nothing)
        end
    end
    if cached !== nothing
        Threads.atomic_add!(_WALL_CACHE_HITS, 1)
        @views grad_green[rows, rows] .= cached
        return nothing
    end

    compute_2D_kernel_matrices!(grad_green, green_temp, wall, wall, n; threaded)
    block = copy(@view grad_green[rows, rows])
    @lock cache.lock begin
        if !cache.valid || cache.x != wall.x || cache.z != wall.z
            cache.x = copy(wall.x)
            cache.z = copy(wall.z)
            empty!(cache.blocks)
            empty!(cache.order)
            empty!(cache.parity_blocks)
            empty!(cache.parity_order)
            cache.valid = true
        end
        if !haskey(cache.blocks, n)
            while length(cache.blocks) >= MAX_CACHE_ENTRIES && !isempty(cache.order)
                old = popfirst!(cache.order)
                delete!(cache.blocks, old)
            end
            push!(cache.order, n)
        end
        cache.blocks[n] = block
    end
    return nothing
end

function _wall_wall_block_parity!(
    D_plus::AbstractMatrix{Float64},
    D_minus::AbstractMatrix{Float64},
    S_plus::AbstractMatrix{Float64},
    S_minus::AbstractMatrix{Float64},
    wall::WallGeometry,
    wall_settings::Union{Nothing,WallSettings},
    n::Int,
    n_plus::Int,
    n_minus::Int,
    cache::Union{Nothing,_WallMatrixCache},
    threaded::Bool
)
    D_ww_p = view(D_plus, (n_plus+1):(2n_plus), (n_plus+1):(2n_plus))
    D_ww_m = view(D_minus, (n_minus+1):(2n_minus), (n_minus+1):(2n_minus))
    if cache === nothing || wall_settings isa ConformalWall
        _compute_2D_kernel_matrices_parity!(D_ww_p, D_ww_m, S_plus, S_minus, wall, n; populate_greenfunction=false, is_wall=true, residue=0.0, threaded)
        return nothing
    end

    cached = nothing
    @lock cache.lock begin
        if cache.valid && cache.x == wall.x && cache.z == wall.z
            cached = get(cache.parity_blocks, n, nothing)
        end
    end
    if cached !== nothing
        Threads.atomic_add!(_WALL_CACHE_HITS, 1)
        copyto!(D_ww_p, cached[1])
        copyto!(D_ww_m, cached[2])
        return nothing
    end

    _compute_2D_kernel_matrices_parity!(D_ww_p, D_ww_m, S_plus, S_minus, wall, n; populate_greenfunction=false, is_wall=true, residue=0.0, threaded)
    pair = (copy(D_ww_p), copy(D_ww_m))
    @lock cache.lock begin
        if !cache.valid || cache.x != wall.x || cache.z != wall.z
            cache.x = copy(wall.x)
            cache.z = copy(wall.z)
            empty!(cache.blocks)
            empty!(cache.order)
            empty!(cache.parity_blocks)
            empty!(cache.parity_order)
            cache.valid = true
        end
        if !haskey(cache.parity_blocks, n)
            while length(cache.parity_blocks) >= MAX_CACHE_ENTRIES && !isempty(cache.parity_order)
                old = popfirst!(cache.parity_order)
                delete!(cache.parity_blocks, old)
            end
            push!(cache.parity_order, n)
        end
        cache.parity_blocks[n] = pair
    end
    return nothing
end

const _UPDOWN_SYM_RTOL = 1e-12

# Verify exact up-down symmetry of a closed contour on θ_i = (i-1)*2π/mtheta (θ_0 == 0, even mtheta):
# R even, Z odd, dR/dθ odd, dZ/dθ even within <= 1e-12 * R_scale.
function _is_updown_symmetric_contour(x::AbstractVector{Float64}, z::AbstractVector{Float64})::Bool
    mtheta = length(x)
    (mtheta >= 4 && iseven(mtheta) && length(z) == mtheta) || return false
    theta_grid = range(; start=0, length=mtheta, step=2π / mtheta)
    first(theta_grid) == 0.0 || return false

    R_scale = 0.0
    @inbounds for i in 1:mtheta
        xi = x[i]
        zi = z[i]
        (isfinite(xi) && isfinite(zi)) || return false
        R_scale = max(R_scale, abs(xi), abs(zi))
    end
    R_scale > 0.0 || return false

    tol = _UPDOWN_SYM_RTOL * R_scale
    h = mtheta ÷ 2
    @inbounds (abs(z[1]) <= tol && abs(z[h+1]) <= tol) || return false
    @inbounds for i in 2:h
        ir = mtheta + 2 - i
        (abs(x[ir] - x[i]) <= tol && abs(z[ir] + z[i]) <= tol) || return false
    end

    spline_x = cubic_interp(theta_grid, x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_z = cubic_interp(theta_grid, z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    dx = Vector{Float64}(undef, mtheta)
    dz = Vector{Float64}(undef, mtheta)
    deriv1(spline_x)(dx, theta_grid)
    deriv1(spline_z)(dz, theta_grid)

    @inbounds (abs(dx[1]) <= tol && abs(dx[h+1]) <= tol) || return false
    @inbounds for i in 2:h
        ir = mtheta + 2 - i
        (abs(dx[ir] + dx[i]) <= tol && abs(dz[ir] - dz[i]) <= tol) || return false
    end
    return true
end

function _is_updown_symmetric_2d(plasma::PlasmaGeometry, wall::WallGeometry)::Bool
    _is_updown_symmetric_contour(plasma.x, plasma.z) || return false
    wall.nowall && return true
    length(wall.x) == length(plasma.x) || return false
    return _is_updown_symmetric_contour(wall.x, wall.z)
end

function _project_basis_parity!(
    basis_plus::AbstractMatrix{Float64},
    basis_minus::AbstractMatrix{Float64},
    ft_basis::AbstractMatrix{ComplexF64},
    mtheta::Int,
    h::Int
)
    mpert = size(ft_basis, 1)
    n_plus = h + 1
    @inbounds for m in 1:mpert
        c1 = conj(ft_basis[m, 1])
        basis_plus[1, m] = real(c1)
        basis_plus[1, mpert+m] = imag(c1)
        ch = conj(ft_basis[m, n_plus])
        basis_plus[n_plus, m] = real(ch)
        basis_plus[n_plus, mpert+m] = imag(ch)
        for i in 2:h
            ir = mtheta + 2 - i
            ci = conj(ft_basis[m, i])
            cir = conj(ft_basis[m, ir])
            basis_plus[i, m] = _PARITY_INV_SQRT2 * (real(ci) + real(cir))
            basis_plus[i, mpert+m] = _PARITY_INV_SQRT2 * (imag(ci) + imag(cir))
            basis_minus[i-1, m] = _PARITY_INV_SQRT2 * (real(ci) - real(cir))
            basis_minus[i-1, mpert+m] = _PARITY_INV_SQRT2 * (imag(ci) - imag(cir))
        end
    end
    return nothing
end

function _unsplit_parity!(
    dest::AbstractMatrix{ComplexF64},
    sol_plus::AbstractMatrix{Float64},
    sol_minus::AbstractMatrix{Float64},
    mtheta::Int,
    h::Int
)
    mpert = size(dest, 2)
    n_plus = h + 1
    @inbounds for m in 1:mpert
        dest[1, m] = complex(sol_plus[1, m], sol_plus[1, mpert+m])
        dest[n_plus, m] = complex(sol_plus[n_plus, m], sol_plus[n_plus, mpert+m])
        for i in 2:h
            ir = mtheta + 2 - i
            re_p = sol_plus[i, m]
            re_m = sol_minus[i-1, m]
            im_p = sol_plus[i, mpert+m]
            im_m = sol_minus[i-1, mpert+m]
            dest[i, m] = complex(_PARITY_INV_SQRT2 * (re_p + re_m), _PARITY_INV_SQRT2 * (im_p + im_m))
            dest[ir, m] = complex(_PARITY_INV_SQRT2 * (re_p - re_m), _PARITY_INV_SQRT2 * (im_p - im_m))
        end
    end
    return dest
end

@with_pool pool function _compute_vacuum_response_2d_parity!(
    vac_data::VacuumResponse,
    inputs::VacuumInput,
    plasma_surf::PlasmaGeometry,
    wall::WallGeometry,
    wall_settings::Union{Nothing,WallSettings},
    mpert::Int,
    mlow::Int;
    compute_Iv::Bool=false,
    threaded::Bool=true,
    wall_cache::Union{Nothing,_WallMatrixCache}=nothing
)
    Threads.atomic_add!(_PARITY_PATH_ACTIVATIONS, 1)
    num_points_surf = inputs.mtheta
    h = num_points_surf ÷ 2
    n_plus = h + 1
    n_minus = h - 1
    nb = wall.nowall ? 1 : 2
    n_tot_p = nb * n_plus
    n_tot_m = nb * n_minus

    for (idx_n, n) in enumerate(inputs.n_modes)
        checkpoint!(pool)
        ft = FourierTransform(num_points_surf, mpert, mlow; n=n, ζ=(-plasma_surf.ν))
        block_idx = ((idx_n-1)*mpert+1):(idx_n*mpert)
        wv_block = @view vac_data.wv[block_idx, block_idx]

        D_plus = zeros!(pool, Float64, n_tot_p, n_tot_p)
        D_minus = zeros!(pool, Float64, n_tot_m, n_tot_m)
        S_plus = zeros!(pool, Float64, n_plus, n_plus)
        S_minus = zeros!(pool, Float64, n_minus, n_minus)
        basis_plus = zeros!(pool, Float64, n_plus, 2 * mpert)
        basis_minus = zeros!(pool, Float64, n_minus, 2 * mpert)
        rhs_plus = zeros!(pool, Float64, n_tot_p, 2 * mpert)
        rhs_minus = zeros!(pool, Float64, n_tot_m, 2 * mpert)
        grre_plasma = zeros!(pool, ComplexF64, num_points_surf, mpert)

        _project_basis_parity!(basis_plus, basis_minus, ft.basis, num_points_surf, h)

        # Plasma–Plasma block
        _compute_2D_kernel_matrices_parity!(
            view(D_plus, 1:n_plus, 1:n_plus), view(D_minus, 1:n_minus, 1:n_minus),
            S_plus, S_minus, plasma_surf, n;
            populate_greenfunction=true, is_wall=false, residue=2.0, threaded
        )
        mul!(view(rhs_plus, 1:n_plus, :), S_plus, basis_plus)
        mul!(view(rhs_minus, 1:n_minus, :), S_minus, basis_minus)

        if !wall.nowall
            # Plasma–Wall and Wall–Plasma blocks
            _compute_2D_cross_blocks_parity!(D_plus, D_minus, S_plus, S_minus, plasma_surf, wall, n; threaded)
            mul!(view(rhs_plus, (n_plus+1):n_tot_p, :), S_plus, basis_plus)
            mul!(view(rhs_minus, (n_minus+1):n_tot_m, :), S_minus, basis_minus)
            # Wall–Wall block with parity-isolated cache
            _wall_wall_block_parity!(D_plus, D_minus, S_plus, S_minus, wall, wall_settings, n, n_plus, n_minus, wall_cache, threaded)
        end

        if compute_Iv
            rhs_plus_int = similar!(pool, rhs_plus)
            copyto!(rhs_plus_int, rhs_plus)
            rhs_minus_int = similar!(pool, rhs_minus)
            copyto!(rhs_minus_int, rhs_minus)

            # Solve even and odd interior blocks sequentially so only one half-size copy lives at a time.
            checkpoint!(pool)
            D_plus_int = similar!(pool, D_plus)
            copyto!(D_plus_int, D_plus)
            @inbounds for i in 1:n_tot_p
                D_plus_int[i, i] -= 2.0
            end
            ldiv!(lu!(D_plus), rhs_plus)
            ldiv!(lu!(D_plus_int), rhs_plus_int)
            rewind!(pool)

            checkpoint!(pool)
            D_minus_int = similar!(pool, D_minus)
            copyto!(D_minus_int, D_minus)
            @inbounds for i in 1:n_tot_m
                D_minus_int[i, i] -= 2.0
            end
            ldiv!(lu!(D_minus), rhs_minus)
            ldiv!(lu!(D_minus_int), rhs_minus_int)
            rewind!(pool)

            _unsplit_parity!(grre_plasma, view(rhs_plus, 1:n_plus, :), view(rhs_minus, 1:n_minus, :), num_points_surf, h)
            grri_plasma = similar!(pool, grre_plasma)
            _unsplit_parity!(grri_plasma, view(rhs_plus_int, 1:n_plus, :), view(rhs_minus_int, 1:n_minus, :), num_points_surf, h)
            grri_plasma .= grre_plasma .- grri_plasma

            I_v_block = @view vac_data.I_v[block_idx, block_idx]
            mul!(I_v_block, ft.basis, grri_plasma)
            I_v_block ./= num_points_surf
        else
            ldiv!(lu!(D_plus), rhs_plus)
            ldiv!(lu!(D_minus), rhs_minus)
            _unsplit_parity!(grre_plasma, view(rhs_plus, 1:n_plus, :), view(rhs_minus, 1:n_minus, :), num_points_surf, h)
        end

        mul!(wv_block, ft.basis, grre_plasma)
        wv_block .*= 4π^2 / num_points_surf
        rewind!(pool)
    end
    return nothing
end

"""
    _compute_vacuum_response_2d!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv=false)

2D (axisymmetric) vacuum response. Each toroidal mode `n` decouples, so each is one exterior solve for its
`wv` block, plus an interior solve for `I_v` when `compute_Iv=true`.
"""
@with_pool pool function _compute_vacuum_response_2d!(
    vac_data::VacuumResponse,
    inputs::VacuumInput,
    wall_settings::Union{Nothing,WallSettings};
    compute_Iv::Bool=false,
    threaded::Bool=true,
    wall_cache::Union{Nothing,_WallMatrixCache}=nothing,
    _allow_parity::Bool=true
)

    mpert = length(inputs.m_modes)
    mlow = inputs.m_modes[1]
    inputs.m_modes == mlow:(mlow+mpert-1) ||
        throw(ArgumentError("2D vacuum response needs contiguous ascending poloidal modes, got $(inputs.m_modes)"))
    num_points_surf = inputs.mtheta

    fill!(vac_data.wv, 0)
    fill!(vac_data.I_v, 0)

    # Form the plasma and wall geometries
    plasma_surf = PlasmaGeometry(inputs)
    wall = WallGeometry(inputs, plasma_surf, wall_settings)

    if _allow_parity && _is_updown_symmetric_2d(plasma_surf, wall)
        _compute_vacuum_response_2d_parity!(vac_data, inputs, plasma_surf, wall, wall_settings, mpert, mlow; compute_Iv, threaded, wall_cache)
    else
        # Loop over all decoupled toroidal modes
        for (idx_n, n) in enumerate(inputs.n_modes)
            # On the ϕ = 0 plane, each point sits at ζ = ϕ - ν = -ν
            ft = FourierTransform(inputs.mtheta, mpert, mlow; n=n, ζ=(-plasma_surf.ν))

            # Diagonal block of wv (and I_v when requested)
            block_idx = ((idx_n-1)*mpert+1):(idx_n*mpert)
            wv_block = @view vac_data.wv[block_idx, block_idx]

            # Active rows for computation (plasma only if no wall, plasma+wall if wall present)
            num_points_total = wall.nowall ? num_points_surf : 2 * num_points_surf

            grad_green = zeros!(pool, num_points_total, num_points_total)
            green_temp = zeros!(pool, num_points_surf, num_points_surf)
            grre = zeros!(pool, ComplexF64, num_points_total, mpert)
            basis_real = zeros!(pool, Float64, num_points_surf, 2 * mpert)
            rhs_real = zeros!(pool, Float64, num_points_total, 2 * mpert)
            @views begin
                basis_real[:, 1:mpert] .= real.(ft.basis')
                basis_real[:, (mpert+1):(2mpert)] .= imag.(ft.basis')
            end

            # Plasma–Plasma block
            compute_2D_kernel_matrices!(grad_green, green_temp, plasma_surf, plasma_surf, n; threaded)

            # Project plasma observer onto source basis exp(i*(mθ - nζ)) with a real BLAS product
            mul!(view(rhs_real, 1:num_points_surf, :), green_temp, basis_real)

            if !wall.nowall
                # Plasma–Wall and Wall–Plasma blocks, fused so each geometric pair is evaluated once
                _compute_2D_cross_blocks!(grad_green, green_temp, plasma_surf, wall, n; threaded)
                # Wall–Wall block; reuse it when the contour is unchanged and not a conformal wall
                _wall_wall_block!(grad_green, green_temp, wall, wall_settings, n, num_points_surf, wall_cache, threaded)
                # Project wall observer onto source basis exp(i*(mθ - nζ))
                mul!(view(rhs_real, (num_points_surf+1):num_points_total, :), green_temp, basis_real)
            end

            if compute_Iv
                # Copy RHS before exterior solve overwrites it; keep a kernel copy for interior
                rhs_real_int = similar!(pool, rhs_real)
                rhs_real_int .= rhs_real
                grad_green_interior = similar!(pool, grad_green)
                grad_green_interior .= grad_green

                # Exterior operator D_ext = 2I + 𝒦 (Chance 1997 eq. 89), normals out of the vacuum so δB·n = -b. Green's identity has
                # -𝒢·b on the right and the solve uses +𝒢·b, so grre = -(2π)²χ^(vo); (2π)² from GPEC's Jacobian in turns. Overwrites the block.
                ldiv!(lu!(grad_green), rhs_real)

                # Interior: same 𝒦 and right-hand side, diagonal lowered by the double-layer jump 2I, so grri = -(2π)²χ^(vi).
                for i in 1:num_points_total
                    grad_green_interior[i, i] -= 2.0
                end
                ldiv!(lu!(grad_green_interior), rhs_real_int)

                _unsplit!(grre, rhs_real)
                grri = similar!(pool, grre)
                _unsplit!(grri, rhs_real_int)

                # Surface-current matrix, Park 2007 eq. 21b: μ₀I^v = χ^(vi) - χ^(vo), so grre - grri = (2π)²μ₀I^v
                g_diff = @view grri[1:num_points_surf, :]
                g_diff .= @view(grre[1:num_points_surf, :]) .- g_diff
                I_v_block = @view vac_data.I_v[block_idx, block_idx]
                mul!(I_v_block, ft.basis, g_diff)
                I_v_block ./= num_points_surf
            else
                ldiv!(lu!(grad_green), rhs_real)
                _unsplit!(grre, rhs_real)
            end

            # Project exterior kernel onto observer basis exp(-i*(mθ - nζ)) and scale to get the response matrix
            mul!(wv_block, ft.basis, @view(grre[1:num_points_surf, :]))
            wv_block .*= 4π^2 / num_points_surf
        end
    end

    # Remove any non-Hermitian residual from Hermitian matrices due to discretization
    _warn_and_symmetrize!(vac_data.wv, "Wᵛ")
    compute_Iv && _warn_and_symmetrize!(vac_data.I_v, "Iᵛ")

    # Populate coordinate arrays
    @views begin
        vac_data.plasma_pts[:, 1] .= plasma_surf.x
        vac_data.plasma_pts[:, 2] .= 0.0
        vac_data.plasma_pts[:, 3] .= plasma_surf.z
        vac_data.wall_pts[:, 1] .= wall.x
        vac_data.wall_pts[:, 2] .= 0.0
        vac_data.wall_pts[:, 3] .= wall.z
    end
end

"""
    compute_surface_points(inputs, wall_settings) -> (plasma_pts, wall_pts)

Build only the plasma and wall point clouds (no kernel assembly or factorization), so callers
that already have a vacuum response can recover the exact coordinates.
"""
function compute_surface_points(inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings})
    if inputs.nzeta == 1
        plasma_surf = PlasmaGeometry(inputs)
        wall = WallGeometry(inputs, plasma_surf, wall_settings)
        n = length(plasma_surf.x)
        plasma_pts = zeros(n, 3)
        wall_pts = zeros(n, 3)
        @views begin
            plasma_pts[:, 1] .= plasma_surf.x
            plasma_pts[:, 3] .= plasma_surf.z
            wall_pts[:, 1] .= wall.x
            wall_pts[:, 3] .= wall.z
        end
        return plasma_pts, wall_pts
    else
        full = expand_field_periods(inputs)
        plasma_surf = PlasmaGeometry3D(full)
        wall = WallGeometry3D(full, plasma_surf, wall_settings)
        return plasma_surf.r, wall.r
    end
end

"""
    _unsplit!(dest, split)

Recombine a real `[Re Im]` column pair into the complex `dest`.
"""
function _unsplit!(dest::AbstractMatrix{<:Complex}, split::AbstractMatrix{Float64})
    mc = size(split, 2) ÷ 2
    @views dest .= complex.(split[:, 1:mc], split[:, (mc+1):(2mc)])
    return dest
end

"""
    _solve_projected_rhs!(grre, grri, Ẽ, op, scratch)

Form `S Ẽᴴ` and solve `D \\ ·` into `grre` (exterior) and optionally `grri` (interior).
`op = (; green, lu_ext, lu_int)` with `lu_int === nothing` when `I_v` is not needed.
`scratch = (; basis_real, rhs_real, rhs_real_int)` holds the `[Re Im]` workspace for a real operator.
A real `green` uses that split because BLAS has no mixed real/complex product.
"""
function _solve_projected_rhs!(
    grre::AbstractMatrix{<:Complex},
    grri::AbstractMatrix{<:Complex},
    Ẽ::AbstractMatrix{<:Complex},
    op::NamedTuple,
    scratch::NamedTuple
)
    (; green, lu_ext, lu_int) = op
    ncols, sz = size(Ẽ)
    nrow = size(grre, 1)
    compute_Iv = lu_int !== nothing

    if eltype(green) === Float64
        (; basis_real, rhs_real, rhs_real_int) = scratch
        Er = @view basis_real[1:sz, 1:(2ncols)]
        @views Er[:, 1:ncols] .= real.(Ẽ')
        @views Er[:, (ncols+1):(2ncols)] .= imag.(Ẽ')
        grre_real = @view rhs_real[1:nrow, 1:(2ncols)]
        mul!(grre_real, green, Er)
        grri_real = @view rhs_real_int[1:nrow, 1:(2ncols)]
        compute_Iv && (grri_real .= grre_real)
        ldiv!(lu_ext, grre_real)
        _unsplit!(grre, grre_real)
        if compute_Iv
            ldiv!(lu_int, grri_real)
            _unsplit!(grri, grri_real)
        end
    else
        mul!(grre, green, Ẽ')
        compute_Iv && (grri .= grre)
        ldiv!(lu_ext, grre)
        compute_Iv && ldiv!(lu_int, grri)
    end
end

"""
    _compute_vacuum_response_3d!(vac_data, inputs, wall_settings; compute_Iv=false)

3D (`inputs.nzeta > 1`) vacuum response via block-circulant field-period reduction.

The `nfp`-periodic boundary makes the layer operators block-circulant in the field-period index, so
the problem block-diagonalizes by toroidal residue class `k = mod(n, nfp)`:

    D̂ₖ = Σ_d D_d ω^{k d},   Ŝₖ = Σ_d S_d ω^{k d},   ω = exp(-2πi/nfp),

with `D_d`, `S_d` coupling observers in field period 0 to sources in period `d`. Each class is one
solve `wv[k] = (4π²/M)·Ẽᴴ·(D̂ₖ \\ Ŝₖ)|_plasma·Ẽ`, the 3D analogue of the 2D loop over decoupled `n`.
The phase sum is folded into the kernel write, so only the reduced operator is stored.

Real `D_d`, `S_d` give `D̂₋ₖ = conj(D̂ₖ)`, so class `mod(nfp - k, nfp)` reuses this factorization with
a conjugated mode basis. A stellarator-symmetric boundary gets a [`StellSymBasis`](@ref), making the
class operator real and splitting a self-conjugate class into two half-size blocks.
"""
@with_pool pool function _compute_vacuum_response_3d!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv::Bool=false)

    (; mtheta, nzeta, nfp, m_modes, n_modes) = inputs
    fill!(vac_data.wv, 0)
    fill!(vac_data.I_v, 0)

    # Full-torus geometry for sources; observers are one field period
    full = expand_field_periods(inputs)
    plasma_surf = PlasmaGeometry3D(full)
    wall = WallGeometry3D(full, plasma_surf, wall_settings)

    num_points_per_fp = mtheta * nzeta
    mpert = length(m_modes)
    nb = wall.nowall ? 1 : 2  # plasma, or [plasma; wall]
    n_obs = nb * num_points_per_fp
    num_modes = mpert * length(n_modes)

    # exp(-i(mθ − nζ)) on one field period
    exp_mn_basis = compute_fourier_coefficients(mtheta, m_modes, nzeta * nfp, n_modes; nfp=nfp)

    # 23×23 patch, 20 radial / 40 angular polar nodes, 5-point Lagrange. Malhotra JCP 397 (2019) 108791 sec 3.2.2
    # grows these as N^(1/4); over our grids that spans M = 19..35 with no measured accuracy gain, so they are fixed.
    PATCH_RAD = 11
    RAD_DIM = 20
    INTERP_ORDER = 5

    # Shared within-period reflection when both surfaces allow it; `nothing` leaves the operator untransformed
    σ_map = stell_sym_map(plasma_surf, wall, nfp)

    # Find all mode families that share one vacuum operator D̂ₖ, and group them by conjugate pairs
    classes = unique(mod.(n_modes, nfp))
    groups = get_conjugate_groups(classes, nfp)

    # A class operator is real under stellarator symmetry, or when the class is self-conjugate (ω^k = ±1)
    real_class(k) = σ_map !== nothing || is_self_conjugate(k, nfp)
    any_real = any(real_class, classes)

    # grre/grri are O(n_obs · num_modes), small beside the O(n_obs²) operator, so both are allocated unconditionally
    grre = zeros!(pool, ComplexF64, n_obs, num_modes)
    grri = zeros!(pool, ComplexF64, n_obs, num_modes)
    # Holds this class's mode basis, symmetry-transformed and/or conjugated as the class requires
    basis_buffer = zeros!(pool, ComplexF64, num_modes, num_points_per_fp)
    # Dense per-class accumulators for the wv / I_v projections
    wv_acc = zeros!(pool, ComplexF64, num_modes, num_modes)
    Iv_acc = zeros!(pool, ComplexF64, num_modes, num_modes)
    # Split [Re Im] scratch; zero-sized (unallocated) when no class operator is real
    rhs_real = zeros!(pool, Float64, any_real ? n_obs : 0, 2 * num_modes)
    rhs_real_int = zeros!(pool, Float64, any_real ? n_obs : 0, 2 * num_modes)
    basis_real = zeros!(pool, Float64, any_real ? num_points_per_fp : 0, 2 * num_modes)
    real_scratch = (; basis_real, rhs_real, rhs_real_int)

    for group in groups
        # This class's operator is the only large allocation; rewind so peak memory stays at one class
        checkpoint!(pool)
        k = classes[group[1]]
        T = real_class(k) ? Float64 : ComplexF64
        sym_basis = σ_map === nothing ? nothing : StellSymBasis(σ_map, mtheta, k, nfp)
        sizes = sym_basis === nothing ? [num_points_per_fp] : sym_basis.block_sizes
        offsets = cumsum([0; sizes])
        block_cols = [(offsets[i]+1):offsets[i+1] for i in eachindex(sizes)]

        # Field-period phases ω^{k d}. Real ±1 for a self-conjugate class, which keeps it off the complex path.
        ωkd = ComplexF64[cis(-2π * (k * d) / nfp) for d in 0:(nfp-1)]
        phases = is_self_conjugate(k, nfp) ? round.(real.(ωkd)) : ωkd

        # `sym_basis` makes each reduced block real even when `phases` are complex
        grad_blocks = [zeros!(pool, T, nb * sz, nb * sz) for sz in sizes]
        green_blocks = [zeros!(pool, T, nb * sz, sz) for sz in sizes]

        # Plasma–Plasma block
        compute_3D_kernel_matrices!(grad_blocks, green_blocks, plasma_surf, plasma_surf, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)

        if !wall.nowall
            # Plasma–Wall block
            compute_3D_kernel_matrices!(grad_blocks, green_blocks, plasma_surf, wall, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)
            # Wall–Wall block
            compute_3D_kernel_matrices!(grad_blocks, green_blocks, wall, wall, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)
            # Wall–Plasma block
            compute_3D_kernel_matrices!(grad_blocks, green_blocks, wall, plasma_surf, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)
        end

        # Factor once per group (conjugate partner reuses it)
        # D_ext = 2I + 𝒦 (Chance 1997 eq. 89); lu! overwrites, so copy D_int = D_ext - 2I first
        lu_int = if compute_Iv
            map(grad_blocks) do g
                interior = similar!(pool, g)
                interior .= g
                for i in axes(interior, 1)
                    interior[i, i] -= 2
                end
                lu!(interior)
            end
        else
            LU{T,Matrix{T},Vector{Int}}[]
        end
        lu_ext = [lu!(g) for g in grad_blocks]

        for (member, idx_class) in enumerate(group)
            # Conjugate class: conj(D̂ₖ)x = conj(Ŝₖ)Eᴴ ⇔ D̂ₖ acts on conj(E); conjugate the result back.
            partner = member > 1
            # Columns of wv for this class; collapse to a range when contiguous for cheaper indexing
            n_idxs = findall(n -> mod(n, nfp) == classes[idx_class], n_modes)
            cols = [idx_m + (idx_n - 1) * mpert for idx_n in n_idxs for idx_m in 1:mpert]
            mode_cols = length(cols) == cols[end] - cols[1] + 1 ? (cols[1]:cols[end]) : cols
            E = @view exp_mn_basis[mode_cols, :]

            # E_out = conj?(E)·U carries the change of basis through the solve. U is unitary, so the
            # right-hand side, the wv projection and I_v are all unchanged by it.
            E_out = [view(basis_buffer, 1:length(mode_cols), r) for r in block_cols]
            transform_mode_basis!(E_out, E, sym_basis; conjugate=partner)

            # Dense scratch: a non-contiguous class would make the vac_data view non-strided and drop these projections off BLAS.
            ncols = length(mode_cols)
            wv_block = @view wv_acc[1:ncols, 1:ncols]
            Iv_block = @view Iv_acc[1:ncols, 1:ncols]
            fill!(wv_block, 0)
            compute_Iv && fill!(Iv_block, 0)

            row_offset = 0
            for (b, sz) in enumerate(sizes)
                nrow = nb * sz
                rows = (row_offset+1):(row_offset+nrow)
                row_offset += nrow
                Ẽ = E_out[b]
                grre_k = @view grre[rows, 1:ncols]
                grri_k = @view grri[rows, 1:ncols]

                # Project S onto Ẽ before the solve: (D⁻¹S)Ẽᴴ = D⁻¹(SẼᴴ), so the RHS is this class's modes, not one column per point
                op = (; green=green_blocks[b], lu_ext=lu_ext[b], lu_int=compute_Iv ? lu_int[b] : nothing)
                _solve_projected_rhs!(grre_k, grri_k, Ẽ, op, real_scratch)

                if compute_Iv
                    # μ₀Iᵛ = χ^(vi) - χ^(vo) (Park 2007 eq. 21b), so grre - grri = (2π)²μ₀Iᵛ as in the 2D path; accumulated over the blocks
                    g_diff = @view grri_k[1:sz, :]
                    g_diff .= @view(grre_k[1:sz, :]) .- g_diff
                    mul!(Iv_block, Ẽ, g_diff, 1, 1)
                end

                # Project the exterior kernel onto the observer basis exp(-i(mθ-nζ)), summed over the blocks
                mul!(wv_block, Ẽ, @view(grre_k[1:sz, :]), 1, 1)
            end

            wv_block .*= 4π^2 / num_points_per_fp
            # Partner solved the conjugated system: conjugate wv and I_v back
            partner && conj!(wv_block)
            @views vac_data.wv[mode_cols, mode_cols] .= wv_block

            if compute_Iv
                partner && conj!(Iv_block)
                Iv_block ./= num_points_per_fp
                @views vac_data.I_v[mode_cols, mode_cols] .= Iv_block
            end
        end
        rewind!(pool)
    end

    # Remove any non-Hermitian residual from Hermitian matrices due to discretization
    _warn_and_symmetrize!(vac_data.wv, "Wᵛ")
    compute_Iv && _warn_and_symmetrize!(vac_data.I_v, "Iᵛ")

    # Populate coordinate arrays
    vac_data.plasma_pts .= plasma_surf.r
    vac_data.wall_pts .= wall.r
end

"""
    compute_vacuum_response(inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv=false) -> VacuumResponse

Allocating version of [`compute_vacuum_response!`](@ref).
"""
function compute_vacuum_response(
    inputs::VacuumInput,
    wall_settings::Union{Nothing,WallSettings};
    compute_Iv::Bool=false,
    threaded::Bool=true,
    wall_cache::Union{Nothing,_WallMatrixCache}=nothing
)
    vac = VacuumResponse(inputs)
    compute_vacuum_response!(vac, inputs, wall_settings; compute_Iv, threaded, wall_cache)
    return vac
end

"""
    compute_vacuum_response!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv=false)

Compute the vacuum response into `vac_data`. 2D (`inputs.nzeta == 1`) and 3D otherwise. Pass
`compute_Iv=true` to also fill the surface-current matrix `I_v`.
"""
function compute_vacuum_response!(
    vac_data::VacuumResponse,
    inputs::VacuumInput,
    wall_settings::Union{Nothing,WallSettings};
    compute_Iv::Bool=false,
    threaded::Bool=true,
    wall_cache::Union{Nothing,_WallMatrixCache}=nothing
)
    Utilities.with_blas_threads(1) do
        if inputs.nzeta == 1
            _compute_vacuum_response_2d!(vac_data, inputs, wall_settings; compute_Iv, threaded, wall_cache)
        else
            _compute_vacuum_response_3d!(vac_data, inputs, wall_settings; compute_Iv)
        end
    end
end
end
