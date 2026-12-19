"""
    FreeBoundaryResult

Result of the free-boundary calculation, returned by `free_run`. All matrices are in the ξ Fourier
basis and are `numpert_total × numpert_total`; the energies are generalized (W, N) pencil values,
power-normalized and invariant to the working (Jacobian) coordinate.

## Fields

  - `wt::Matrix{ComplexF64}` - Eigenvector matrix of W·v = λ·N·v. Columns are eigenmodes sorted most-unstable first, normalized to unit power norm v†·N·v = 1.
  - `wt0::Matrix{ComplexF64}` - Total-energy matrix W = wp + wv before diagonalisation
  - `wp::Matrix{ComplexF64}` - Plasma energy matrix
  - `wv::Matrix{ComplexF64}` - Vacuum energy matrix, singfac-scaled at `qlim`
  - `ep::Vector{ComplexF64}` - Plasma energy per eigenmode (power quotient v†·wp·v with v†·N·v = 1)
  - `ev::Vector{ComplexF64}` - Vacuum energy per eigenmode (power quotient v†·wv·v with v†·N·v = 1)
  - `et::Vector{ComplexF64}` - Total energy eigenvalues of the pencil (W, N); et = ep + ev per mode
  - `n_tor_idx::Vector{Int}` - 0-based toroidal mode number index of each sorted eigenvalue
  - `vacuum_eigenvalue::Float64` - Least stable (minimum) eigenvalue of the pencil (wv, N), clamped to zero
  - `plasma_pts`, `wall_pts::Matrix{Float64}` - Cartesian (x, y, z) surface coordinates, `numpoints × 3`, retained for HDF5 output
"""
struct FreeBoundaryResult
    wt::Matrix{ComplexF64}
    wt0::Matrix{ComplexF64}
    wp::Matrix{ComplexF64}
    wv::Matrix{ComplexF64}
    ep::Vector{ComplexF64}
    ev::Vector{ComplexF64}
    et::Vector{ComplexF64}
    n_tor_idx::Vector{Int}
    vacuum_eigenvalue::Float64
    plasma_pts::Matrix{Float64}
    wall_pts::Matrix{Float64}
end

"""
    power_norm_matrix!(Nmat, jmat, mpert, npert, dV_dpsi) -> Nmat

Assemble the power-normalization (surface-norm) matrix N from the conjugate-symmetric Jacobian
Fourier band `jmat` (length 2·mpert−1, evaluated from the `mats.ideal.J_spline` spline), such that

    ξ†·N·ξ = ∮ J |ξ(θ)|² dθ / (dV/dψ) = ⟨|ξ|²⟩

is the flux-surface average of the squared boundary displacement. N is Hermitian Toeplitz within each
n-block, block-diagonal over n, and positive definite. It is the metric of the pencil W·v = λ·N·v in
`free_run` and `free_compute_total`, whose eigenvalues are therefore invariant to the working (Jacobian)
coordinate.
"""
function power_norm_matrix!(Nmat::AbstractMatrix{ComplexF64}, jmat::AbstractVector{ComplexF64}, mpert::Int, npert::Int, dV_dpsi::Float64)
    fill!(Nmat, 0.0 + 0.0im)
    for ipert_n in 1:npert
        off = (ipert_n - 1) * mpert
        # N[m, m'] = J_{m−m'}; jmat stores J_d at index mpert − d, so J_0 sits at mpert
        for ipert_m in 1:mpert, jpert_m in 1:mpert
            Nmat[off+jpert_m, off+ipert_m] = jmat[ipert_m-jpert_m+mpert] / dV_dpsi
        end
    end
    return Nmat
end

"""
    normalize_eigenfunctions!(odet::OdeState, wt::AbstractMatrix{ComplexF64}, psio::Float64) -> OdeState

Rescale the stored EL solution vectors in `odet.u_store` (and `du_store`/`xi_s_store` when a
path has already filled them) so the edge displacement matches the free-boundary eigenvectors
`wt` (scaled by `2π·psio·1e-3`). Modifies `odet` in place. Call after `free_run` when
downstream code consumes the stored ξ profiles.
"""
@with_pool pool function normalize_eigenfunctions!(odet::OdeState, wt::AbstractMatrix{ComplexF64}, psio::Float64)
    N = size(wt, 1)
    tmp_mat = zeros!(pool, ComplexF64, N, N)
    coeffs = odet.u[:, :, 1, end] \ (wt .* (2π * psio * 1e-3))
    @views for istep in 1:odet.step
        mul!(tmp_mat, odet.u_store[:, :, 1, istep], coeffs)
        odet.u_store[:, :, 1, istep] .= tmp_mat
        mul!(tmp_mat, odet.u_store[:, :, 2, istep], coeffs)
        odet.u_store[:, :, 2, istep] .= tmp_mat
        # Only the galerkin path carries derivative stores this early; materialized ones
        # are built from the normalized u_store afterwards.
        if !isempty(odet.du_store)
            mul!(tmp_mat, odet.du_store[:, :, istep], coeffs)
            odet.du_store[:, :, istep] .= tmp_mat
            mul!(tmp_mat, odet.xi_s_store[:, :, istep], coeffs)
            odet.xi_s_store[:, :, istep] .= tmp_mat
        end
    end
    return odet
end

"""
    compute_scaled_wv(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal) -> (wv, vac)

Vacuum response matrix at the control surface `intr.psilim`, scaled by the singular factors
`(m - n·q)(m' - n'·q)` [Chance Phys. Plasmas 1997 2161 eq. 126]. Handles 2D single-n, 2D
multi-n block-diagonal and 3D vacuum problems through `Vacuum.compute_vacuum_response`.

Needs no ODE state, so both the free-boundary calculation and the standalone Galerkin solve
share it. Returns the scaled `wv` alongside the full vacuum response `vac`, whose surface
point clouds the free-boundary result carries to HDF5. `wv` aliases `vac.wv`, which is
scaled in place.
"""
function compute_scaled_wv(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal)
    return Utilities.with_blas_threads(1) do
        (; mlow, mhigh, nlow, nhigh, psilim, qlim, wall_settings) = intr
        vac_inputs = Vacuum.VacuumInput(equil, psilim, ctrl.mtheta_vacuum, ctrl.nzeta_vacuum, mlow:mhigh, nlow:nhigh)
        vac = Vacuum.compute_vacuum_response(vac_inputs, wall_settings)
        wv = vac.wv
        singfac = vec((mlow:mhigh) .- qlim .* (nlow:nhigh)')
        wv .*= singfac .* singfac'
        return wv, vac
    end
end

"""
    free_run(odet::OdeState, ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal) -> FreeBoundaryResult

Free-boundary energies at `intr.psilim`: the plasma response from the ODE edge state plus the
singfac-scaled vacuum matrix, diagonalized as the pencil (W, N). Returns the eigenmodes and their
plasma/vacuum/total energies as a [`FreeBoundaryResult`](@ref).
"""
@with_pool pool function free_run(odet::OdeState, ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal)
    return Utilities.with_blas_threads(1) do
        # Initializations and allocations
        (; mpert, numpert_total, psilim, npert) = intr
        wpt = zeros!(pool, ComplexF64, numpert_total, numpert_total)
        wvt = zeros!(pool, ComplexF64, numpert_total, numpert_total)
        tmp_mat = zeros!(pool, ComplexF64, numpert_total, numpert_total)

        # Evaluate dV/dpsi at the plasma edge
        dV_dpsi = equil.profiles.dVdpsi_spline(psilim)

        # Compute plasma response matrix W = U₂ * U₁⁻¹
        wp = zeros(ComplexF64, numpert_total, numpert_total)
        @views wp .= (odet.u[:, :, 2] / odet.u[:, :, 1]) ./ equil.psio^2

        # Reuse the edge scan's raw vacuum matrix when it was sampled at exactly this edge.
        es = odet.edge_scan
        wv, vac = if !isempty(es.psi) && es.numpert_total == intr.numpert_total &&
           es.wvmat !== nothing && !isempty(es.wvmat.cache.x) && es.wvmat.cache.x[end] == psilim
            wv_cached = Matrix{ComplexF64}(undef, numpert_total, numpert_total)
            es.wvmat(vec(wv_cached), psilim)
            singfac = vec((intr.mlow:intr.mhigh) .- intr.qlim .* (intr.nlow:intr.nhigh)')
            wv_cached .*= singfac .* singfac'
            plasma_pts, wall_pts = Vacuum.compute_surface_points(
                Vacuum.VacuumInput(equil, psilim, ctrl.mtheta_vacuum, ctrl.nzeta_vacuum, intr.mlow:intr.mhigh, intr.nlow:intr.nhigh),
                intr.wall_settings
            )
            (wv_cached, (; plasma_pts, wall_pts))
        else
            compute_scaled_wv(ctrl, equil, intr)
        end

        # Power-normalization matrix N at the plasma edge: ξ†·N·ξ = ⟨|ξ|²⟩ (see power_norm_matrix!).
        # The Jacobian band is evaluated at psilim (same surface as W), not at the last grid surface.
        Nmat = zeros!(pool, ComplexF64, numpert_total, numpert_total)
        jmat_edge = zeros!(pool, ComplexF64, 2 * mpert - 1)
        mats.ideal.J_spline(jmat_edge, psilim; hint=mats._hint)
        power_norm_matrix!(Nmat, jmat_edge, mpert, npert, dV_dpsi)

        # Least stable eigenvalue of the vacuum matrix alone, power-normalized via the pencil
        # (wv, N) so it shares the units of the mode energies (should be PSD; clamp noise to zero)
        vacuum_eigenvalue = max(0.0, minimum(real.(eigvals(Hermitian(wv), Hermitian(Nmat)))))

        # Generalized eigenproblem W·v = λ·N·v: eigenvalues are power-normalized, Jacobian-invariant mode energies
        wt = wp .+ wv
        wt0 = copy(wt)
        Ev = eigen(wt, Nmat)
        et = Ev.values
        eindex = sortperm(real.(et); rev=true)

        # Rearrange wt columns for ascending real eigenvalues (most unstable first)
        etemp = copy(et)
        n_tor_idx = zeros(Int, numpert_total)
        for ipert in 1:numpert_total
            orig = eindex[numpert_total+1-ipert]
            wt[:, ipert] .= Ev.vectors[:, orig]
            et[ipert] = etemp[orig]
            # n index of each eigenvector from its dominant entry (relies on n-block-diagonal W)
            imax = argmax(abs.(Ev.vectors[:, orig]))
            n_tor_idx[ipert] = (imax - 1) ÷ mpert
        end

        # Normalize eigenvectors to unit power norm v†·N·v = 1. The generalized eigenvalues are
        # already the power-normalized energies, so et is not rescaled here.
        for isol in 1:numpert_total
            v = @view wt[:, isol]
            v ./= sqrt(real(dot(v, Nmat, v)))
        end

        # Normalize phase
        imax = 0
        for isol in 1:numpert_total
            imax = argmax(abs.(wt[:, isol]))
            phase = abs(wt[imax, isol]) / wt[imax, isol]
            wt[:, isol] .*= phase
        end

        # Project W_p and W_v into the eigenmode basis. Diagonal entries give
        # the plasma/vacuum energy split for each mode: et[i] = ep[i] + ev[i]
        mul!(tmp_mat, wp, wt)
        mul!(wpt, wt', tmp_mat)
        mul!(tmp_mat, wv, wt)
        mul!(wvt, wt', tmp_mat)
        ep = diag(wpt)
        ev = diag(wvt)

        # Write energies to screen
        if intr.verbose
            @info "Least Stable Eigenmode Energies:\n" *
                  "  Plasma = $((@sprintf "%+.3e %+.3ei" real(ep[1]) imag(ep[1])))\n" *
                  "  Vacuum = $((@sprintf "%+.3e %+.3ei" real(ev[1]) imag(ev[1])))\n" *
                  "  Total  = $((@sprintf "%+.3e %+.3ei" real(et[1]) imag(et[1])))"
        end

        return FreeBoundaryResult(wt, wt0, wp, wv, ep, ev, et, n_tor_idx, vacuum_eigenvalue, vac.plasma_pts, vac.wall_pts)
    end
end

"""
    free_compute_wv_spline(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal)

Cubic ψ-spline of the raw (not singfac-scaled) vacuum response matrices from
`ctrl.dW_edge_scan_start` to `intr.psilim`, sampled evenly in q with at least 4 points per q-window,
for fast evaluation in `free_compute_total` during the edge dW scan.
"""
@with_pool pool function free_compute_wv_spline(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal)
    return Utilities.with_blas_threads(1) do
        profiles = equil.profiles

        # Number of psi grid points for the spline: 4 per q-window minimum
        qedge = profiles.q_spline(ctrl.dW_edge_scan_start)
        npsi = max(4, ceil(Int, (intr.qlim - qedge) * intr.nhigh * 4))
        psi_array = zeros!(pool, Float64, npsi + 1)
        wv_array = zeros!(pool, ComplexF64, npsi + 1, intr.numpert_total, intr.numpert_total)

        # Points evenly spaced in q over [qedge, qlim]; q is monotonic over the scan band, which brackets each root
        psi_array[1], psi_array[npsi+1] = ctrl.dW_edge_scan_start, intr.psilim
        for i in 2:npsi
            qi = qedge + (intr.qlim - qedge) * ((i - 1) / npsi)
            psi_array[i] = find_zero(psi -> profiles.q_spline(psi) - qi, (ctrl.dW_edge_scan_start, intr.psilim), Roots.Brent())
        end

        # Conformal walls follow the plasma surface, so they must be rebuilt at every psi. Other wall
        # shapes are only reused by the vacuum kernel when their coordinates exactly match.
        wall_cache = intr.wall_settings isa Vacuum.ConformalWall ? nothing : Vacuum._WallMatrixCache()

        # Raw vacuum matrix at each scan psi (singfac NOT applied; free_compute_total applies it analytically)
        function vacuum_matrix!(i)
            vac_inputs = Vacuum.VacuumInput(equil, psi_array[i], ctrl.mtheta_vacuum, ctrl.nzeta_vacuum, intr.mlow:intr.mhigh, intr.nlow:intr.nhigh)
            @views wv_array[i, :, :] .= Vacuum.compute_vacuum_response(vac_inputs, intr.wall_settings; threaded=false, wall_cache).wv
        end
        if ctrl.nzeta_vacuum == 1 && Utilities._use_threads()
            # The matrices are independent, so each is its own task; inner kernels stay single-threaded here.
            Threads.@threads :greedy for i in 1:(npsi+1)
                vacuum_matrix!(i)
            end
        else
            foreach(vacuum_matrix!, 1:(npsi+1))
        end

        # Flatten 3D array to (npsi+1 × numpert_total^2) for series interpolant
        wv_flat = reshape(wv_array, npsi + 1, intr.numpert_total^2)

        # Complex series interpolant; the default CubicFit handles the endpoints
        wvmat = cubic_interp(psi_array, Series(wv_flat); extrap=ExtendExtrap())

        return wvmat
    end
end

# True iff `A` is finite, nonzero, and satisfies ||A - A'||_F / ||A||_F <= rtol (zero allocations,
# rescaled by max|A_ij| to avoid overflow/underflow).
function _is_nearly_hermitian(A::AbstractMatrix{ComplexF64}, rtol::Float64=1e-12)
    n = size(A, 1)
    size(A, 2) == n || return false
    scale = 0.0
    @inbounds for idx in eachindex(A)
        x = A[idx]
        isfinite(x) || return false
        ax = abs(x)
        ax > scale && (scale = ax)
    end
    scale == 0.0 && return false
    inv_scale = inv(scale)
    norm_sq = 0.0
    skew_sq = 0.0
    @inbounds for j in 1:n
        d = A[j, j] * inv_scale
        norm_sq += abs2(d)
        im_d = imag(d)
        skew_sq += 4.0 * im_d * im_d
        for i in (j+1):n
            a = A[i, j] * inv_scale
            b = A[j, i] * inv_scale
            norm_sq += abs2(a) + abs2(b)
            skew_sq += 2.0 * abs2(a - conj(b))
        end
    end
    return norm_sq > 0.0 && sqrt(skew_sq / norm_sq) <= rtol
end

# Minimum eigenvalue of the Hermitian vacuum pencil (Hermitian(wv), L*L'), clamped to >= 0,
# overwriting `work` (N×N) in place. Mirrors the upper triangle of `wv` to match `Hermitian(wv)`.
function _vacuum_min_eigenvalue!(work::Matrix{ComplexF64}, wv::AbstractMatrix{ComplexF64}, L)
    n = size(work, 1)
    @inbounds for j in 1:n
        work[j, j] = ComplexF64(real(wv[j, j]), 0.0)
        for i in 1:(j-1)
            u = wv[i, j]
            work[i, j] = u
            work[j, i] = conj(u)
        end
    end
    ldiv!(L, work)
    rdiv!(work, L')
    return max(0.0, minimum(eigvals!(Hermitian(work))))
end

# Solve the generalized total-energy pencil (wp + wv, Nmat) and vacuum pencil (wv, Nmat) for
# the least-stable mode energies. Reuses one Cholesky factor of `Nmat` and Hermitian `eigen!`
# when `wt = wp + wv` is Hermitian within 1e-12 relative Frobenius norm and `Nmat` is positive
# definite; falls back cleanly to general `eigen(wt, Nmat)` otherwise.
@with_pool pool function _solve_free_total_pencils(
    wp::AbstractMatrix{ComplexF64},
    wv::AbstractMatrix{ComplexF64},
    Nmat::AbstractMatrix{ComplexF64}
)
    Npert = size(wp, 1)
    wt = acquire!(pool, ComplexF64, Npert, Npert)
    tmp_v = acquire!(pool, ComplexF64, Npert)
    wt .= wp .+ wv

    nmat_finite = true
    @inbounds for idx in eachindex(Nmat)
        if !isfinite(Nmat[idx])
            nmat_finite = false
            break
        end
    end

    N_chol = acquire!(pool, ComplexF64, Npert, Npert)
    F_N = if nmat_finite
        copyto!(N_chol, Nmat)
        cholesky!(Hermitian(N_chol); check=false)
    else
        nothing
    end
    nmat_pd = F_N !== nothing && issuccess(F_N)

    if nmat_pd && _is_nearly_hermitian(wt, 1e-12)
        # Hermitian fast path: reuse L = F_N.L for both 0.5*(wt + wt') and wv.
        @inbounds for j in 1:Npert
            wt[j, j] = ComplexF64(real(wt[j, j]), 0.0)
            for i in (j+1):Npert
                h = 0.5 * (wt[i, j] + conj(wt[j, i]))
                wt[i, j] = h
                wt[j, i] = conj(h)
            end
        end
        L = F_N.L
        ldiv!(L, wt)
        rdiv!(wt, L')
        E1 = eigen!(Hermitian(wt))
        total_eigenvalue = ComplexF64(E1.values[1])

        v = acquire!(pool, ComplexF64, Npert)
        copyto!(v, @view(E1.vectors[:, 1]))
        ldiv!(L', v)
        vnorm = real(dot(v, Nmat, v))
        mul!(tmp_v, wp, v)
        plasma_energy = ComplexF64(dot(v, tmp_v)) / vnorm
        mul!(tmp_v, wv, v)
        vacuum_energy = ComplexF64(dot(v, tmp_v)) / vnorm

        vacuum_eigenvalue = _vacuum_min_eigenvalue!(wt, wv, L)
        return (
            total_eigenvalue=total_eigenvalue,
            plasma_energy=plasma_energy,
            vacuum_energy=vacuum_energy,
            vacuum_eigenvalue=vacuum_eigenvalue
        )
    end

    # Fallback: skewed (> 1e-12) or non-PD Nmat — general QZ eigensolve.
    Ev = eigen(wt, Nmat)
    evals_real = acquire!(pool, Float64, Npert)
    eindex = acquire!(pool, Int, Npert)
    @inbounds for i in 1:Npert
        evals_real[i] = real(Ev.values[i])
    end
    sortperm!(eindex, evals_real; rev=true)
    imin = eindex[Npert]
    total_eigenvalue = ComplexF64(Ev.values[imin])

    # Plasma and vacuum energy components for the leading eigenvector via power quotients:
    # plasma_energy + vacuum_energy = total_eigenvalue (wt = wp + wv; λ = v'*wt*v / v'*N*v).
    v = @view Ev.vectors[:, imin]
    vnorm = real(dot(v, Nmat, v))
    mul!(tmp_v, wp, v)
    plasma_energy = ComplexF64(dot(v, tmp_v)) / vnorm
    mul!(tmp_v, wv, v)
    vacuum_energy = ComplexF64(dot(v, tmp_v)) / vnorm

    # Smallest eigenvalue of the vacuum matrix alone via the pencil (wv, N), clamped to zero.
    vacuum_eigenvalue = if nmat_pd
        _vacuum_min_eigenvalue!(wt, wv, F_N.L)
    else
        max(0.0, minimum(real.(eigvals(Matrix(Hermitian(wv)), Matrix(Hermitian(Nmat))))))
    end

    return (
        total_eigenvalue=total_eigenvalue,
        plasma_energy=plasma_energy,
        vacuum_energy=vacuum_energy,
        vacuum_eigenvalue=vacuum_eigenvalue
    )
end

"""
    free_compute_total(equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal, odet::OdeState) -> NamedTuple

Energies of the least stable mode at `odet.psifac`: a trimmed `free_run` called by `findmax_dW_edge!` at
each step of the edge dW scan. The raw vacuum matrix comes from `odet.edge_scan.wvmat`
(see `free_compute_wv_spline`) and is singfac-scaled here.

## Returns

NamedTuple `(total_eigenvalue, plasma_energy, vacuum_energy, vacuum_eigenvalue)`.
"""
@with_pool pool function free_compute_total(equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal, odet::OdeState)
    return Utilities.with_blas_threads(1) do
        Npert = intr.numpert_total
        wp = zeros!(pool, ComplexF64, Npert, Npert)
        wv = zeros!(pool, ComplexF64, Npert, Npert)
        Nmat = zeros!(pool, ComplexF64, Npert, Npert)
        jmat_local = zeros!(pool, ComplexF64, 2 * intr.mpert - 1)

        dV_dpsi = equil.profiles.dVdpsi_spline(odet.psifac)

        # Compute plasma response matrix
        @views wp .= (odet.u[:, :, 2] / odet.u[:, :, 1]) ./ equil.psio^2

        # Retrieve raw vacuum matrix from spline and apply singfac analytically at the local q.
        # Singfac is not pre-applied in the spline (see free_compute_wv_spline) to avoid interpolating
        # a zero-crossing function near rational surfaces, which would distort the peaks.
        es = odet.edge_scan
        es.wvmat(vec(wv), odet.psifac; hint=es.wv_hint)
        q_at_psifac = equil.profiles.q_spline(odet.psifac)
        # Scale by (m - n*q)(m' - n'*q) [Chance Phys. Plasmas 1997 2161 eq. 126]
        singfac = vec((intr.mlow:intr.mhigh) .- q_at_psifac .* (intr.nlow:intr.nhigh)')
        wv .*= singfac .* singfac'

        # Local power-normalization matrix N(ψ) from the Jacobian Fourier band spline, so the
        # power quotient uses the same surface as W (see power_norm_matrix!)
        mats.ideal.J_spline(jmat_local, odet.psifac; hint=mats._hint)
        power_norm_matrix!(Nmat, jmat_local, intr.mpert, intr.npert, dV_dpsi)

        return _solve_free_total_pencils(wp, wv, Nmat)
    end
end
