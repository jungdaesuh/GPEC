"""
Field reconstruction from eigenmode response.

Converts eigenmode response coefficients to physical displacement and magnetic
field perturbations in mode space, following the GPEC gpeq module approach.

Displacement components from ODE integration (u_store/du_store/xi_s_store):
- ξ_ψ: radial displacement (u_store[:,:,1,:])
- dξ_ψ/dψ: radial derivative (du_store)
- ξ_s: surface displacement ξ_s = J(ξ×B)·(∇θ×∇ζ) = χ₁(q ξ^θ - ξ^ζ), the in-surface
  displacement across B (binormal Clebsch component); it is not a toroidal displacement
  (xi_s_store; Glasser 2016 Phys. Plasmas 23, 072505, eqs. 9 and 18)

Contravariant perturbed field from ideal MHD (matches Fortran gpeq_sol):
    J·b^ψ =  χ₁·(m - n·q)·2πi·ξ_ψ
    b^θ = -(χ₁·dξ_ψ/dψ + 2πi·n·ξ_s)
    b^ζ = -(χ₁·(q'·ξ_ψ + q·dξ_ψ/dψ) + 2πi·m·ξ_s)

where χ₁ = 2π·Ψ₀ [Park Phys. Plasmas 14, 052110 (2007) eq. 8-10].

Contravariant displacement from Jacobian convolution (matches Fortran gpeq_contra):
    ξ^ψ·J(m) = Σ_dm jmat(dm) · xsp(m+dm)
    ξ^θ(m)   = -Σ_dm [jmat(dm)·xsp1(m+dm) + jmat1(dm)·xsp(m+dm)
                + 2πi·n/χ₁·jmat(dm)·xms(m+dm)] / (2πi·(m - n·q))
    ξ^ζ(m)   = -Σ_dm [q·jmat(dm)·xsp1(m+dm) + q·jmat1(dm)·xsp(m+dm)
                + 2πi·m/χ₁·jmat(dm)·xms(m+dm)] / (2πi·(m - n·q))

Mode-space arrays are [npsi, numpert_total] in the ForceFreeStates ordering (m fastest, one
block of mpert columns per n). The equilibrium is axisymmetric, so every poloidal convolution
and θ transform acts within one n block.
"""

# (m, n) of column `j` in the numpert_total ordering.
_mode_mn(ffs::ForceFreeStatesResult, j::Int) = (ffs.mlow + (j - 1) % ffs.mpert, ffs.nlow + (j - 1) ÷ ffs.mpert)

"""
    reconstruct_physical_fields(
        response_vector, flux_matrix, solution,
        equil, ffs, metric, mats, regularization_width
    ) -> (xi_modes, b_modes)

Reconstruct the displacement and perturbed magnetic field of the control-surface response
`response_vector` (Φ_tot) in mode space `[npsi, numpert_total]`, following Fortran gpeq_sol → gpeq_contra → gpeq_cova.

# Returns

Tuple of (xi_modes, b_modes) NamedTuples:

  - `xi_modes.psi`: ξ_ψ [npsi, numpert_total]
  - `xi_modes.psi_J`: J·ξ^ψ (Jacobian-weighted, from gpeq_contra; used by gpeq_normal for b_n/xi_n)
  - `xi_modes.theta`: ξ^θ contravariant (from gpeq_contra Jacobian convolution)
  - `xi_modes.zeta`: ξ^ζ contravariant (from gpeq_contra Jacobian convolution)
  - `xi_modes.clebsch_psi`: ξ^ψ for PENTRC (= xi_psi, unregularized)
  - `xi_modes.clebsch_psi1`: ∂ξ^ψ/∂ψ regularized for PENTRC
  - `xi_modes.clebsch_alpha`: ξ^α/χ₁ regularized for PENTRC (divided by χ₁ per gpout_xclebsch)
  - `xi_modes.theta_reg`: ξ^θ regularized (= xmt, from gpeq_contra with reg_spot smoothing)
  - `xi_modes.zeta_reg`: ξ^ζ regularized (= xmz, from gpeq_contra with reg_spot smoothing)
  - `xi_modes.cova_psi/theta/zeta`: covariant displacement (from gpeq_cova)
  - `b_modes.psi`: J·b^ψ [npsi, numpert_total]; b^ψ itself would need the jmat convolution
  - `b_modes.b_psi_area_weighted`: J·b^ψ / ⟨J·|∇ψ|⟩_θ (area-normalized, for b_n computation)
  - `b_modes.theta`: b^θ [npsi, numpert_total]
  - `b_modes.zeta`: b^ζ [npsi, numpert_total]
  - `b_modes.theta_reg/zeta_reg`: regularized b^θ, b^ζ (from gpeq_sol with reg_spot smoothing)
  - `b_modes.cova_psi/theta/zeta`: covariant field (from gpeq_cova)
  - `xi_modes.R/Z/phi`, `b_modes.R/Z/phi`: cylindrical components (from gpeq_rzphi)
"""
function reconstruct_physical_fields(
    response_vector::Vector{ComplexF64},
    flux_matrix::Matrix{ComplexF64},
    solution::SolutionProfiles,
    equil::Equilibrium.PlasmaEquilibrium,
    ffs::ForceFreeStatesResult,
    metric::MetricData,
    mats::MatrixSplines,
    regularization_width::Float64
)
    npsi = size(solution.u_store, 4)
    psi_grid = solution.psi_store[1:npsi]

    # Pin BLAS to one thread: the ψ loops are already threaded and call only small BLAS kernels,
    # so a threaded BLAS oversubscribes the cores (restored on normal return or exception).
    return Utilities.with_blas_threads(1) do
        # Sum weighted eigenmode contributions to get ξ_ψ, dξ_ψ/dψ, and ξ_s in mode space
        xi_psi_modes, xi_psi1_modes, xi_s_modes = sum_eigenmode_contributions(
            response_vector,
            flux_matrix,
            solution,
            ffs
        )

        # Compute perturbed field in mode space using ideal MHD relations
        # [Park Phys. Plasmas 14, 052110 (2007) eq. 8-10]
        b_psi_modes, b_theta_modes, b_zeta_modes = compute_perturbed_field_modes(
            xi_psi_modes, xi_psi1_modes, xi_s_modes,
            psi_grid, equil, ffs
        )

        # Compute Clebsch displacements with regularization (matches Fortran gpeq_sol + gpout_xclebsch)
        clebsch_psi, clebsch_psi1, clebsch_alpha = compute_clebsch_displacements(
            xi_psi_modes, xi_psi1_modes, xi_s_modes,
            psi_grid, equil, ffs, mats, regularization_width
        )

        # Compute regularized (modified) b-field components (matches Fortran gpeq_sol bmt/bmz)
        b_theta_reg, b_zeta_reg = compute_modified_field_modes(
            xi_psi_modes, clebsch_psi1, clebsch_alpha,
            psi_grid, equil, ffs
        )

        # Compute contravariant displacement via Jacobian convolution (matches Fortran gpeq_contra)
        xwp_modes, xwt_modes, xwz_modes, xmt_modes, xmz_modes = compute_contra_displacements(
            xi_psi_modes, clebsch_psi1, clebsch_alpha,
            psi_grid, equil, ffs, metric, regularization_width
        )

        # Compute covariant components via metric tensor contraction (matches Fortran gpeq_cova)
        xvp_modes, xvt_modes, xvz_modes,
        bvp_modes, bvt_modes, bvz_modes = compute_cova_components(
            xwp_modes, xmt_modes, xmz_modes,
            b_psi_modes, b_theta_reg, b_zeta_reg,
            psi_grid, ffs, metric
        )

        # J·b^ψ / area for HDF5 output — matches Fortran gpout_xbnormal fast path; area = <J·|∇ψ|>_θ
        mthsurf = length(equil.rzphi_ys) - 1
        Jb_psi_modes = similar(b_psi_modes)
        nmodes_b = size(b_psi_modes, 2)
        @inline function _area_weight_surface!(ipsi::Int)
            inv_area = inv(Equilibrium.flux_surface_area(equil, psi_grid[ipsi], mthsurf))
            @inbounds for j in 1:nmodes_b
                Jb_psi_modes[ipsi, j] = b_psi_modes[ipsi, j] * inv_area
            end
            return nothing
        end
        if Utilities._use_threads() && npsi >= 2
            Threads.@threads :greedy for ipsi in 1:npsi
                _area_weight_surface!(ipsi)
            end
        else
            for ipsi in 1:npsi
                _area_weight_surface!(ipsi)
            end
        end

        # R,Z,φ cylindrical components (Fortran gpeq_rzphi): ξ uses J·ξ^ψ (xwp) and regularized ξ^θ (xmt),
        # b uses J·b^ψ (bwp, no Jacobian convolution) and regularized b^θ (bmt). The geometry is shared by both.
        mlow = ffs.mlow
        mpert_rz = ffs.mpert
        mtheta_rz = max(2 * (abs(mlow) + mpert_rz), 512)
        ft_rz = Utilities.FourierTransforms.FourierTransform(mtheta_rz, mpert_rz, mlow)
        rzphi_geom = _build_rzphi_geometry(equil, psi_grid, mtheta_rz)
        xi_R, xi_Z, xi_phi = _apply_rzphi_transform(rzphi_geom, ft_rz, mtheta_rz, xwp_modes, xmt_modes, xvz_modes)
        b_R, b_Z, b_phi = _apply_rzphi_transform(rzphi_geom, ft_rz, mtheta_rz, b_psi_modes, b_theta_reg, bvz_modes)

        xi_modes = (
            psi=xi_psi_modes,
            psi_J=xwp_modes,     # J·ξ^ψ (Jacobian-weighted, from gpeq_contra)
            theta=xwt_modes,     # ξ^θ contravariant (from gpeq_contra)
            zeta=xwz_modes,     # ξ^ζ contravariant (from gpeq_contra)
            theta_reg=xmt_modes, # ξ^θ regularized (from gpeq_contra, smoothed by reg_spot)
            zeta_reg=xmz_modes, # ξ^ζ regularized (from gpeq_contra, smoothed by reg_spot)
            clebsch_psi=clebsch_psi,    # ξ^ψ for PENTRC
            clebsch_psi1=clebsch_psi1,   # ∂ξ^ψ/∂ψ regularized for PENTRC
            clebsch_alpha=clebsch_alpha,  # ξ^α/χ₁ regularized for PENTRC
            cova_psi=xvp_modes,   # covariant ξ_ψ (from gpeq_cova)
            cova_theta=xvt_modes,   # covariant ξ_θ (from gpeq_cova)
            cova_zeta=xvz_modes,   # covariant ξ_ζ (from gpeq_cova)
            R=xi_R, Z=xi_Z, phi=xi_phi
        )
        b_modes = (
            psi=b_psi_modes,      # J·b^ψ — used for b_n normal projection
            b_psi_area_weighted=Jb_psi_modes,     # J·b^ψ / ⟨J·|∇ψ|⟩_θ (area-normalized, for b_n)
            theta=b_theta_modes,    # b^θ unregularized
            zeta=b_zeta_modes,     # b^ζ unregularized
            theta_reg=b_theta_reg,      # b^θ regularized (from gpeq_sol with reg_spot)
            zeta_reg=b_zeta_reg,       # b^ζ regularized
            cova_psi=bvp_modes,       # covariant b_ψ (from gpeq_cova)
            cova_theta=bvt_modes,       # covariant b_θ (from gpeq_cova)
            cova_zeta=bvz_modes,       # covariant b_ζ (from gpeq_cova)
            R=b_R, Z=b_Z, phi=b_phi
        )

        return xi_modes, b_modes
    end
end

"""
    sum_eigenmode_contributions(
        response_vector, flux_matrix, solution, ffs
    ) -> (xi_psi_modes, xi_psi1_modes, xi_s_modes)

Project the mode-basis response `response_vector` (Φ_tot = P·Φ_x) onto eigenmode amplitudes
`α = flux_matrix \\ response_vector` and sum the stored eigenmode profiles `u_store`, `du_store` and
`xi_s_store` weighted by α on every surface (Fortran gpeq_sol).

# Returns

  - `xi_psi_modes`: Radial displacement ξ_ψ(ψ, m) [npsi, numpert_total]
  - `xi_psi1_modes`: Radial derivative dξ_ψ/dψ(ψ, m) [npsi, numpert_total]
  - `xi_s_modes`: Surface displacement ξ_s(ψ, m) = χ₁(q ξ^θ - ξ^ζ) = -A⁻¹(B·dξ_ψ/dψ + C·ξ_ψ) [npsi, numpert_total]
"""
function sum_eigenmode_contributions(
    response_vector::Vector{ComplexF64},
    flux_matrix::Matrix{ComplexF64},
    solution::SolutionProfiles,
    ffs::ForceFreeStatesResult
)
    numpert_total = ffs.numpert_total
    npsi = size(solution.u_store, 4)

    # Convert mode-basis response (Phi_tot) to eigenmode amplitudes alpha
    # flux_matrix[mode, eigenmode], so: flux_matrix * alpha = response_vector
    alpha = flux_matrix \ response_vector   # [numpert_total]

    xi_psi_modes = zeros(ComplexF64, npsi, numpert_total)
    xi_psi1_modes = zeros(ComplexF64, npsi, numpert_total)
    xi_s_modes = zeros(ComplexF64, npsi, numpert_total)
    @inline function _sum_eigenmode_surface!(ipsi::Int)
        # u_store[:,:,1] = Ξ_ψ (radial displacement). @view avoids copying the numpert_total²
        # eigenmode-matrix slice on every surface (mul! takes the view directly).
        mul!(view(xi_psi_modes, ipsi, :),
            @view(solution.u_store[:, :, 1, ipsi]),
            alpha)
        # du_store = dΞ_ψ/dψ (radial derivative)
        mul!(view(xi_psi1_modes, ipsi, :),
            @view(solution.du_store[:, :, ipsi]),
            alpha)
        # xi_s_store = Ξ_s = -A⁻¹(B·Ξ'_ψ + C·Ξ_ψ) (surface displacement, Glasser 2016 eqs. 9, 18)
        mul!(view(xi_s_modes, ipsi, :),
            @view(solution.xi_s_store[:, :, ipsi]),
            alpha)
        return nothing
    end
    # Surfaces are independent; threaded over ψ (run with `julia -t N` or JULIA_NUM_THREADS).
    if Utilities._use_threads() && npsi >= 2
        Threads.@threads :greedy for ipsi in 1:npsi
            _sum_eigenmode_surface!(ipsi)
        end
    else
        for ipsi in 1:npsi
            _sum_eigenmode_surface!(ipsi)
        end
    end

    return xi_psi_modes, xi_psi1_modes, xi_s_modes
end

"""
    compute_perturbed_field_modes(
        xi_psi_modes, xi_psi1_modes, xi_s_modes, psi_grid, equil, ffs
    ) -> (b_psi_modes, b_theta_modes, b_zeta_modes)

Compute contravariant perturbed B-field from displacement using ideal MHD relations.

Matches Fortran `gpeq_sol` bwp/bwt/bwz (unregularized) [Park 2007 eq. 8-10]:

    J·b^ψ =  χ₁·(m - n·q)·2πi·ξ_ψ
    b^θ = -(χ₁·∂ξ_ψ/∂ψ + 2πi·n·ξ_s)
    b^ζ = -(χ₁·(q'·ξ_ψ + q·∂ξ_ψ/∂ψ) + 2πi·m·ξ_s)
"""
function compute_perturbed_field_modes(
    xi_psi_modes::Matrix{ComplexF64},
    xi_psi1_modes::Matrix{ComplexF64},
    xi_s_modes::Matrix{ComplexF64},
    psi_grid::Vector{Float64},
    equil::Equilibrium.PlasmaEquilibrium,
    ffs::ForceFreeStatesResult
)
    npsi, mpert = size(xi_psi_modes)

    b_psi_modes = zeros(ComplexF64, npsi, mpert)
    b_theta_modes = zeros(ComplexF64, npsi, mpert)
    b_zeta_modes = zeros(ComplexF64, npsi, mpert)

    chi1 = 2π * equil.psio

    @inline function _perturbed_field_surface!(ipsi::Int)
        psi_norm = psi_grid[ipsi]
        q = equil.profiles.q_spline(psi_norm)
        q1 = equil.profiles.q_deriv(psi_norm)

        for ipert in 1:mpert
            m, nn = _mode_mn(ffs, ipert)
            singfac = m - nn * q

            xsp = xi_psi_modes[ipsi, ipert]
            xsp1 = xi_psi1_modes[ipsi, ipert]
            xss = xi_s_modes[ipsi, ipert]

            # Matches Fortran gpeq_sol [Park 2007 eq. 8-10]
            b_psi_modes[ipsi, ipert] = chi1 * singfac * 2π * im * xsp
            b_theta_modes[ipsi, ipert] = -(chi1 * xsp1 + 2π * im * nn * xss)
            b_zeta_modes[ipsi, ipert] = -(chi1 * (q1 * xsp + q * xsp1) + 2π * im * m * xss)
        end
        return nothing
    end

    if Utilities._use_threads() && npsi >= 2
        Threads.@threads :greedy for ipsi in 1:npsi
            _perturbed_field_surface!(ipsi)
        end
    else
        for ipsi in 1:npsi
            _perturbed_field_surface!(ipsi)
        end
    end

    return b_psi_modes, b_theta_modes, b_zeta_modes
end

"""
    compute_clebsch_displacements(
        xi_psi_modes, xi_psi1_modes, xi_s_modes,
        psi_grid, equil, ffs, mats, regularization_width
    ) -> (clebsch_psi, clebsch_psi1, clebsch_alpha)

Compute Clebsch displacement components for PENTRC output.

Matches Fortran gpeq_sol regularization + gpout_xclebsch output convention:

  - `clebsch_psi` = ξ^ψ (unregularized, same as xi_psi_modes)
  - `clebsch_psi1` = xmp1 = ∂ξ^ψ/∂ψ × singfac²/(singfac² + reg_spot²)
  - `clebsch_alpha` = xms/χ₁ (regularized ξ^α divided by χ₁ per gpout_xclebsch convention)

When regularization_width = 0, clebsch_psi1 = xi_psi1 and clebsch_alpha = xi_s/χ₁ (no regularization).

Ideal runs re-solve the regularized xms = -A⁻¹(B·xmp1 + C·xsp) from `mats.ideal`.
Kinetic runs scale the stored ξ_s by the same singfac factor (Fortran gpeq.f), since the kinetic A is non-Hermitian.
"""
function compute_clebsch_displacements(
    xi_psi_modes::Matrix{ComplexF64},
    xi_psi1_modes::Matrix{ComplexF64},
    xi_s_modes::Matrix{ComplexF64},
    psi_grid::Vector{Float64},
    equil::Equilibrium.PlasmaEquilibrium,
    ffs::ForceFreeStatesResult,
    mats::MatrixSplines,
    regularization_width::Float64
)
    npsi, mpert = size(xi_psi_modes)
    chi1 = 2π * equil.psio
    numpert_total = ffs.numpert_total

    clebsch_psi = copy(xi_psi_modes)        # ξ^ψ (unregularized)
    clebsch_psi1 = copy(xi_psi1_modes)        # will be regularized below
    clebsch_alpha = xi_s_modes ./ chi1         # ξ^α/χ₁ (will be regularized below)

    reg_spot = regularization_width  # Fortran gpec reg_spot
    @assert reg_spot >= 0 "regularization_width must be non-negative (got $reg_spot)"

    if reg_spot == 0
        return clebsch_psi, clebsch_psi1, clebsch_alpha
    end

    # Kinetic runs regularize the stored ξ_s directly
    if mats.kinetic !== nothing
        kin_hint = Ref(1)
        for ipsi in 1:npsi
            q = equil.profiles.q_spline(psi_grid[ipsi]; hint=kin_hint)
            for ipert in 1:mpert
                m, nn = _mode_mn(ffs, ipert)
                singfac = m - nn * q
                reg_factor = singfac^2 / (singfac^2 + reg_spot^2)
                clebsch_psi1[ipsi, ipert] = xi_psi1_modes[ipsi, ipert] * reg_factor
                clebsch_alpha[ipsi, ipert] = xi_s_modes[ipsi, ipert] * reg_factor / chi1
            end
        end
        return clebsch_psi, clebsch_psi1, clebsch_alpha
    end

    # Chunk-local workspaces: matrix ops and spline hints stay private per chunk task.
    function _clebsch_range!(irange::UnitRange{Int})
        amat = Matrix{ComplexF64}(undef, numpert_total, numpert_total)
        bmat = Matrix{ComplexF64}(undef, numpert_total, numpert_total)
        cmat_buf = Matrix{ComplexF64}(undef, numpert_total, numpert_total)
        xmp1_vec = Vector{ComplexF64}(undef, mpert)
        xms_vec = Vector{ComplexF64}(undef, mpert)
        thint = Ref(1)

        for ipsi in irange
            psi_norm = psi_grid[ipsi]
            q = equil.profiles.q_spline(psi_norm)

            # Apply diagonal regularization to xsp1 → xmp1
            for ipert in 1:mpert
                m, nn = _mode_mn(ffs, ipert)
                singfac = m - nn * q
                reg_factor = singfac^2 / (singfac^2 + reg_spot^2)
                clebsch_psi1[ipsi, ipert] = xi_psi1_modes[ipsi, ipert] * reg_factor
                xmp1_vec[ipert] = clebsch_psi1[ipsi, ipert]
            end

            # Compute regularized xms = -A⁻¹(B·xmp1 + C·xsp)
            mats.ideal.A_spline(view(amat, :), psi_norm; hint=thint)
            mats.ideal.B_spline(view(bmat, :), psi_norm; hint=thint)
            mats.ideal.C_spline(view(cmat_buf, :), psi_norm; hint=thint)

            xsp_vec = view(xi_psi_modes, ipsi, :)
            mul!(xms_vec, bmat, xmp1_vec)                     # xms = B*xmp1
            mul!(xms_vec, cmat_buf, xsp_vec, 1.0 + 0.0im, 1.0 + 0.0im)  # xms += C*xsp
            # ideal A only; the kinetic A is non-Hermitian and is treated separately above
            amat_fact = cholesky!(Hermitian(amat, :L))
            ldiv!(amat_fact, xms_vec)                          # xms = A\(B*xmp1 + C*xsp)
            xms_vec .*= -1                                     # xms = -A\(B*xmp1 + C*xsp)

            clebsch_alpha[ipsi, :] .= xms_vec ./ chi1         # ξ^α/χ₁
        end
        return nothing
    end

    if npsi > 0
        if Utilities._use_threads() && npsi >= 2
            # Warm surface 1 serially so lazy spline transposes initialize once before spawning tasks.
            _clebsch_range!(1:1)
            rem = npsi - 1
            nchunk = min(Threads.nthreads(), rem)
            Threads.@threads :greedy for t in 1:nchunk
                i1 = 2 + div((t - 1) * rem, nchunk)
                i2 = 1 + div(t * rem, nchunk)
                _clebsch_range!(i1:i2)
            end
        else
            _clebsch_range!(1:npsi)
        end
    end

    return clebsch_psi, clebsch_psi1, clebsch_alpha
end

"""
    compute_modified_field_modes(
        xi_psi_modes, clebsch_psi1, clebsch_alpha, psi_grid, equil, ffs
    ) -> (b_theta_reg, b_zeta_reg)

Compute regularized (modified) contravariant B-field components.

Matches Fortran gpeq_sol bmt/bmz using regularized xmp1 and xms:
b^θ_m = -(χ₁·xmp1 + 2πi·n·xms)
b^ζ_m = -(χ₁·(q'·xsp + q·xmp1) + 2πi·m·xms)

Note: clebsch_alpha = xms/χ₁, so xms = clebsch_alpha * χ₁.
"""
function compute_modified_field_modes(
    xi_psi_modes::Matrix{ComplexF64},
    clebsch_psi1::Matrix{ComplexF64},
    clebsch_alpha::Matrix{ComplexF64},
    psi_grid::Vector{Float64},
    equil::Equilibrium.PlasmaEquilibrium,
    ffs::ForceFreeStatesResult
)
    npsi, mpert = size(xi_psi_modes)
    chi1 = 2π * equil.psio

    b_theta_reg = zeros(ComplexF64, npsi, mpert)
    b_zeta_reg = zeros(ComplexF64, npsi, mpert)

    @inline function _modified_field_surface!(ipsi::Int)
        psi_norm = psi_grid[ipsi]
        q = equil.profiles.q_spline(psi_norm)
        q1 = equil.profiles.q_deriv(psi_norm)

        for ipert in 1:mpert
            m, nn = _mode_mn(ffs, ipert)
            xsp = xi_psi_modes[ipsi, ipert]
            xmp1 = clebsch_psi1[ipsi, ipert]
            xms = clebsch_alpha[ipsi, ipert] * chi1  # undo χ₁ division

            b_theta_reg[ipsi, ipert] = -(chi1 * xmp1 + 2π * im * nn * xms)
            b_zeta_reg[ipsi, ipert] = -(chi1 * (q1 * xsp + q * xmp1) + 2π * im * m * xms)
        end
        return nothing
    end

    if Utilities._use_threads() && npsi >= 2
        Threads.@threads :greedy for ipsi in 1:npsi
            _modified_field_surface!(ipsi)
        end
    else
        for ipsi in 1:npsi
            _modified_field_surface!(ipsi)
        end
    end

    return b_theta_reg, b_zeta_reg
end

"""
    compute_contra_displacements(
        xi_psi_modes, clebsch_psi1, clebsch_alpha,
        psi_grid, equil, ffs, metric, regularization_width
    ) -> (xwp_modes, xwt_modes, xwz_modes, xmt_modes, xmz_modes)

Contravariant displacement by Jacobian poloidal-mode convolution (Fortran `gpeq_contra`; formulas in
the file header), using the regularized xmp1 and xms. Returns J·ξ^ψ (xwp), ξ^θ and ξ^ζ (xwt, xwz),
and their `regularization_width`-regularized forms (xmt, xmz).
"""
function compute_contra_displacements(
    xi_psi_modes::Matrix{ComplexF64},
    clebsch_psi1::Matrix{ComplexF64},
    clebsch_alpha::Matrix{ComplexF64},
    psi_grid::Vector{Float64},
    equil::Equilibrium.PlasmaEquilibrium,
    ffs::ForceFreeStatesResult,
    metric::MetricData,
    regularization_width::Float64
)
    npsi, numpert_total = size(xi_psi_modes)
    (; mpert, mlow, nlow, npert) = ffs
    chi1 = 2π * equil.psio
    reg_spot = regularization_width  # Fortran gpec reg_spot
    fc = metric.fourier_coeffs

    xwp_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    xwt_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    xwz_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)

    # Build cubic spline interpolants for Jacobian Fourier coefficients (quantities 7, 8).
    # Matches Fortran cspline_eval(metric%cs, psi, 0) which interpolates smoothly.
    jmat_interp = _build_metric_interp(fc, 7)
    jmat1_interp = _build_metric_interp(fc, 8)
    vlen = 2 * mpert - 1

    function _contra_range!(irange::UnitRange{Int})
        jmat = Vector{ComplexF64}(undef, vlen)
        jmat1 = Vector{ComplexF64}(undef, vlen)
        jtmp = Vector{ComplexF64}(undef, mpert)
        jtmp1 = Vector{ComplexF64}(undef, mpert)
        xsp_row = Vector{ComplexF64}(undef, mpert)
        xmp1_row = Vector{ComplexF64}(undef, mpert)
        xms_row = Vector{ComplexF64}(undef, mpert)
        jmat_hint = Ref(1)
        jmat1_hint = Ref(1)
        q_hint = Ref(1)
        inv_chi1 = inv(chi1)

        @inbounds for ipsi in irange
            psi_norm = psi_grid[ipsi]
            q = equil.profiles.q_spline(psi_norm; hint=q_hint)

            # Interpolate Jacobian Fourier coefficients in place at this psi
            jmat_interp(jtmp, psi_norm; hint=jmat_hint)
            jmat1_interp(jtmp1, psi_norm; hint=jmat1_hint)
            for m in 0:(mpert-1)
                jmat[mpert-m] = jtmp[m+1]
                jmat1[mpert-m] = jtmp1[m+1]
            end
            for k in 1:(mpert-1)
                jmat[k+mpert] = conj(jmat[mpert-k])
                jmat1[k+mpert] = conj(jmat1[mpert-k])
            end

            # Matches Fortran gpeq_contra: uses regularized xmp1/xms for theta/zeta components
            for in_idx in 1:npert
                nn = nlow + in_idx - 1
                off = (in_idx - 1) * mpert
                # Gather stride-npsi row slice once into contiguous L1 scratch before O(mpert^2) convolution.
                for j in 1:mpert
                    jpert = off + j
                    xsp_row[j] = xi_psi_modes[ipsi, jpert]
                    xmp1_row[j] = clebsch_psi1[ipsi, jpert]
                    xms_row[j] = clebsch_alpha[ipsi, jpert] * chi1
                end
                c_t = 2π * im * nn * inv_chi1
                for ipert in 1:mpert
                    m = mlow + ipert - 1
                    singfac = m - nn * q
                    twopi_i_singfac = 2π * im * singfac
                    c_z = 2π * im * m * inv_chi1

                    xwp_acc = zero(ComplexF64)
                    xwt_acc = zero(ComplexF64)
                    xwz_acc = zero(ComplexF64)

                    for dm in (1-ipert):(mpert-ipert)
                        j = ipert + dm
                        dmidx = dm + mpert
                        jm = jmat[dmidx]
                        jm1 = jmat1[dmidx]
                        xsp_j = xsp_row[j]
                        xmp1_j = xmp1_row[j]
                        xms_j = xms_row[j]

                        # ξ^ψ·J: Jacobian-weighted psi displacement
                        xwp_acc += jm * xsp_j

                        # theta and zeta numerators (matches Fortran gpeq_contra)
                        jm_xmp1_plus_jm1_xsp = jm * xmp1_j + jm1 * xsp_j
                        jm_xms = jm * xms_j
                        xwt_acc += jm_xmp1_plus_jm1_xsp + c_t * jm_xms
                        xwz_acc += q * jm_xmp1_plus_jm1_xsp + c_z * jm_xms
                    end

                    xwp_modes[ipsi, off+ipert] = xwp_acc

                    # Divide by 2πi·singfac (avoid division by zero near rational surfaces)
                    if abs(twopi_i_singfac) > 1e-30
                        xwt_modes[ipsi, off+ipert] = -xwt_acc / twopi_i_singfac
                        xwz_modes[ipsi, off+ipert] = -xwz_acc / twopi_i_singfac
                    else
                        xwt_modes[ipsi, off+ipert] = zero(ComplexF64)
                        xwz_modes[ipsi, off+ipert] = zero(ComplexF64)
                    end
                end
            end
        end
        return nothing
    end

    if npsi > 0
        if Utilities._use_threads() && npsi >= 2
            _contra_range!(1:1)
            rem = npsi - 1
            nchunk = min(Threads.nthreads(), rem)
            Threads.@threads :greedy for t in 1:nchunk
                i1 = 2 + div((t - 1) * rem, nchunk)
                i2 = 1 + div(t * rem, nchunk)
                _contra_range!(i1:i2)
            end
        else
            _contra_range!(1:npsi)
        end
    end

    # Regularize xwt/xwz → xmt/xmz (matches Fortran gpeq_contra)
    xmt_modes = copy(xwt_modes)
    xmz_modes = copy(xwz_modes)
    if reg_spot > 0
        @inline function _reg_contra_surface!(ipsi::Int)
            psi_norm = psi_grid[ipsi]
            q = equil.profiles.q_spline(psi_norm)
            @inbounds for ipert in 1:numpert_total
                m, nn = _mode_mn(ffs, ipert)
                singfac = m - nn * q
                reg_factor = singfac^2 / (singfac^2 + reg_spot^2)
                xmt_modes[ipsi, ipert] = xwt_modes[ipsi, ipert] * reg_factor
                xmz_modes[ipsi, ipert] = xwz_modes[ipsi, ipert] * reg_factor
            end
            return nothing
        end
        if Utilities._use_threads() && npsi >= 2
            Threads.@threads :greedy for ipsi in 1:npsi
                _reg_contra_surface!(ipsi)
            end
        else
            for ipsi in 1:npsi
                _reg_contra_surface!(ipsi)
            end
        end
    end

    return xwp_modes, xwt_modes, xwz_modes, xmt_modes, xmz_modes
end

"""
    compute_cova_components(
        xwp_modes, xmt_modes, xmz_modes,
        bwp_modes, bmt_modes, bmz_modes,
        psi_grid, ffs, metric
    ) -> (xvp, xvt, xvz, bvp, bvt, bvz)

Compute covariant displacement and B-field via metric tensor contraction.

Matches Fortran `gpeq_cova`: contracts contravariant components with metric tensor
Fourier coefficients (g_ij/J, quantities 1-6 in metric.fourier_coeffs) via poloidal
mode coupling convolution.

Uses regularized (modified) xmt/xmz and bmt/bmz for the theta/zeta contravariant inputs.
"""
function compute_cova_components(
    xwp_modes::Matrix{ComplexF64},
    xmt_modes::Matrix{ComplexF64},
    xmz_modes::Matrix{ComplexF64},
    bwp_modes::Matrix{ComplexF64},
    bmt_modes::Matrix{ComplexF64},
    bmz_modes::Matrix{ComplexF64},
    psi_grid::Vector{Float64},
    ffs::ForceFreeStatesResult,
    metric::MetricData
)
    npsi, numpert_total = size(xwp_modes)
    (; mpert, npert) = ffs
    fc = metric.fourier_coeffs

    xvp_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    xvt_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    xvz_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    bvp_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    bvt_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    bvz_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)

    # Build cubic spline interpolants for metric tensor Fourier coefficients (quantities 1-6).
    # Matches Fortran cspline_eval(metric%cs, psi, 0) which interpolates smoothly.
    g_interps = ntuple(qty -> _build_metric_interp(fc, qty), 6)
    vlen = 2 * mpert - 1

    function _cova_range!(irange::UnitRange{Int})
        g11 = Vector{ComplexF64}(undef, vlen)
        g22 = Vector{ComplexF64}(undef, vlen)
        g33 = Vector{ComplexF64}(undef, vlen)
        g23 = Vector{ComplexF64}(undef, vlen)
        g31 = Vector{ComplexF64}(undef, vlen)
        g12 = Vector{ComplexF64}(undef, vlen)
        g_hints = ntuple(_ -> Ref(1), 6)
        g_tmp = Vector{ComplexF64}(undef, mpert)
        xwp_row = Vector{ComplexF64}(undef, mpert)
        xmt_row = Vector{ComplexF64}(undef, mpert)
        xmz_row = Vector{ComplexF64}(undef, mpert)
        bwp_row = Vector{ComplexF64}(undef, mpert)
        bmt_row = Vector{ComplexF64}(undef, mpert)
        bmz_row = Vector{ComplexF64}(undef, mpert)

        @inbounds for ipsi in irange
            psi_norm = psi_grid[ipsi]

            # Interpolate metric tensor Fourier coefficients at this psi (in-place, one scratch vector)
            for (qty, gq) in enumerate((g11, g22, g33, g23, g31, g12))
                g_interps[qty](g_tmp, psi_norm; hint=g_hints[qty])
                for m in 0:(mpert-1)
                    gq[mpert-m] = g_tmp[m+1]
                end
            end
            for k in 1:(mpert-1)
                g11[k+mpert] = conj(g11[mpert-k])
                g22[k+mpert] = conj(g22[mpert-k])
                g33[k+mpert] = conj(g33[mpert-k])
                g23[k+mpert] = conj(g23[mpert-k])
                g31[k+mpert] = conj(g31[mpert-k])
                g12[k+mpert] = conj(g12[mpert-k])
            end

            # Tensor contraction with poloidal mode coupling within each n block (matches Fortran gpeq_cova)
            for in_idx in 1:npert
                off = (in_idx - 1) * mpert
                # Gather stride-npsi row slices once into contiguous L1 scratch before O(mpert^2) loop.
                for j in 1:mpert
                    jpert = off + j
                    xwp_row[j] = xwp_modes[ipsi, jpert]
                    xmt_row[j] = xmt_modes[ipsi, jpert]
                    xmz_row[j] = xmz_modes[ipsi, jpert]
                    bwp_row[j] = bwp_modes[ipsi, jpert]
                    bmt_row[j] = bmt_modes[ipsi, jpert]
                    bmz_row[j] = bmz_modes[ipsi, jpert]
                end
                for ipert in 1:mpert
                    xvp_acc = zero(ComplexF64)
                    xvt_acc = zero(ComplexF64)
                    xvz_acc = zero(ComplexF64)
                    bvp_acc = zero(ComplexF64)
                    bvt_acc = zero(ComplexF64)
                    bvz_acc = zero(ComplexF64)

                    for dm in (1-ipert):(mpert-ipert)
                        j = ipert + dm
                        dmidx = dm + mpert
                        c11 = g11[dmidx]
                        c22 = g22[dmidx]
                        c33 = g33[dmidx]
                        c23 = g23[dmidx]
                        c31 = g31[dmidx]
                        c12 = g12[dmidx]
                        xw = xwp_row[j]
                        xt = xmt_row[j]
                        xz = xmz_row[j]
                        bw = bwp_row[j]
                        bt = bmt_row[j]
                        bz = bmz_row[j]

                        # Displacement covariant: ξ_i = g_ij · ξ^j (tensor contraction)
                        xvp_acc += c11 * xw + c12 * xt + c31 * xz
                        xvt_acc += c12 * xw + c22 * xt + c23 * xz
                        xvz_acc += c31 * xw + c23 * xt + c33 * xz

                        # B-field covariant: b_i = g_ij · b^j
                        bvp_acc += c11 * bw + c12 * bt + c31 * bz
                        bvt_acc += c12 * bw + c22 * bt + c23 * bz
                        bvz_acc += c31 * bw + c23 * bt + c33 * bz
                    end

                    xvp_modes[ipsi, off+ipert] = xvp_acc
                    xvt_modes[ipsi, off+ipert] = xvt_acc
                    xvz_modes[ipsi, off+ipert] = xvz_acc
                    bvp_modes[ipsi, off+ipert] = bvp_acc
                    bvt_modes[ipsi, off+ipert] = bvt_acc
                    bvz_modes[ipsi, off+ipert] = bvz_acc
                end
            end
        end
        return nothing
    end

    if npsi > 0
        if Utilities._use_threads() && npsi >= 2
            _cova_range!(1:1)
            rem = npsi - 1
            nchunk = min(Threads.nthreads(), rem)
            Threads.@threads :greedy for t in 1:nchunk
                i1 = 2 + div((t - 1) * rem, nchunk)
                i2 = 1 + div(t * rem, nchunk)
                _cova_range!(i1:i2)
            end
        else
            _cova_range!(1:npsi)
        end
    end

    return xvp_modes, xvt_modes, xvz_modes, bvp_modes, bvt_modes, bvz_modes
end

"""
    _build_metric_interp(fc, qty) -> CubicSeriesInterpolant

Build a cubic spline interpolant for all Fourier modes of a metric quantity as
a function of ψ. Returns a callable that evaluates all mpert complex
coefficients at arbitrary ψ: `interp(psi) -> Vector{ComplexF64}`.

Matches Fortran behaviour where `cspline_eval(metric%cs, psi, 0)` interpolates
the coefficients smoothly, rather than snapping to the nearest grid point.
"""
function _build_metric_interp(fc::Utilities.FourierCoefficients, qty::Int)
    npsi = length(fc.xs)
    nmodes = fc.mmax + 1
    coeffs = Matrix{ComplexF64}(undef, npsi, nmodes)
    for ipsi in 1:npsi
        for m in 0:fc.mmax
            coeffs[ipsi, m+1] = Utilities.get_complex_coeff(fc, ipsi, m, qty)
        end
    end
    return cubic_interp(collect(fc.xs), Series(coeffs); bc=CubicFit(), extrap=ExtendExtrap())
end

"""
    compute_b_n_xi_n_modes(
        xwp_modes, b_psi_modes, solution, equil, ffs
    ) -> (b_n_modes, xi_n_modes)

Physical normal field b_n and displacement ξ_n in mode space (Fortran `gpeq_normal`): the
Jacobian-weighted `xwp_modes` (J·ξ^ψ) and `b_psi_modes` (J·b^ψ) are taken to θ space, divided by
J·|∇ψ|, and transformed back, so ξ_n = ξ^ψ/|∇ψ| and b_n = b^ψ/|∇ψ| [Park Phys. Plasmas 14, 052110 (2007)].
The θ grid is `mthsurf = length(equil.rzphi_ys) - 1` points.

# Returns

Tuple (b_n_modes, xi_n_modes), each [npsi, numpert_total] ComplexF64.
"""
function compute_b_n_xi_n_modes(
    xwp_modes::Matrix{ComplexF64},
    b_psi_modes::Matrix{ComplexF64},
    solution::SolutionProfiles,
    equil::Equilibrium.PlasmaEquilibrium,
    ffs::ForceFreeStatesResult
)
    npsi, numpert_total = size(b_psi_modes)
    (; mpert, mlow, npert) = ffs
    mthsurf = length(equil.rzphi_ys) - 1
    twopi = 2π

    b_n_modes = zeros(ComplexF64, npsi, numpert_total)
    xi_n_modes = zeros(ComplexF64, npsi, numpert_total)

    # Pre-compute mode indices and DFT phase table
    m_vals = [mlow + ipert - 1 for ipert in 1:mpert]
    thetas = [(k - 1) / mthsurf for k in 1:mthsurf]   # [0, 1/mthsurf, ..., (mthsurf-1)/mthsurf]
    # exp(+2πi*m*θ) for IDFT; exp(-2πi*m*θ) for forward DFT
    phase_fwd = [exp(twopi * im * m_vals[ipert] * thetas[k]) for k in 1:mthsurf, ipert in 1:mpert]
    phase_back = [exp(-twopi * im * m_vals[ipert] * thetas[k]) for k in 1:mthsurf, ipert in 1:mpert]
    phase_back_t = Matrix(transpose(phase_back))   # (mpert × mthsurf), contiguous; NOT adjoint

    # Chunk-local scratch (task-migration safe; avoids threadid() indexing).
    function _normal_range!(irange::UnitRange{Int})
        jd = Vector{Float64}(undef, mthsurf)
        bwp = Vector{ComplexF64}(undef, mthsurf)
        xwp = Vector{ComplexF64}(undef, mthsurf)
        bno = Vector{ComplexF64}(undef, mthsurf)
        xno = Vector{ComplexF64}(undef, mthsurf)
        mode_out = Vector{ComplexF64}(undef, mpert)
        hint2d_psi = (Ref(1), Ref(1))

        for ipsi in irange
            psi = solution.psi_store[ipsi]

            @inbounds for k in 1:mthsurf
                m = Equilibrium.flux_surface_metric(equil, psi, thetas[k]; hint=hint2d_psi)
                jd[k] = m.jac * m.delpsi
            end

            for in in 1:npert
                blk = ((in-1)*mpert+1):(in*mpert)
                # IDFT: mode space → theta space
                mul!(bwp, phase_fwd, @view b_psi_modes[ipsi, blk])   # [mthsurf] — J·b^ψ
                mul!(xwp, phase_fwd, @view xwp_modes[ipsi, blk])     # [mthsurf] — J·ξ^ψ (J-weighted from gpeq_contra)

                # Divide by J·|∇ψ| → physical normal components in theta space (matches Fortran gpeq_normal)
                @inbounds for k in 1:mthsurf
                    bno[k] = bwp[k] / jd[k]
                    xno[k] = xwp[k] / jd[k]
                end

                # Forward DFT: theta space → mode space (1/mthsurf normalization matches Fortran iscdftf).
                # phase_back_t holds exp(-2πi·m·θ) (transpose, not adjoint).
                mul!(mode_out, phase_back_t, bno)
                @inbounds for ipert in 1:mpert
                    b_n_modes[ipsi, blk[ipert]] = mode_out[ipert] / mthsurf
                end
                mul!(mode_out, phase_back_t, xno)
                @inbounds for ipert in 1:mpert
                    xi_n_modes[ipsi, blk[ipert]] = mode_out[ipert] / mthsurf
                end
            end
        end
        return nothing
    end

    return Utilities.with_blas_threads(1) do
        if npsi > 0
            if Utilities._use_threads() && npsi >= 2
                nchunk = min(Threads.nthreads(), npsi)
                Threads.@threads :greedy for t in 1:nchunk
                    i1 = 1 + div((t - 1) * npsi, nchunk)
                    i2 = div(t * npsi, nchunk)
                    _normal_range!(i1:i2)
                end
            else
                _normal_range!(1:npsi)
            end
        end

        return b_n_modes, xi_n_modes
    end
end

"""
    _build_rzphi_geometry(equil, psi_grid, mtheta) -> NamedTuple of [mtheta, npsi] arrays

Build the (ψ,θ) flux→cylindrical transformation geometry on the DFT θ grid: the
transformation matrix entries t11/t12/t21/t22/t33 and the Jacobian J_theta, as
`[mtheta, npsi]` arrays (one column per flux surface), shared by the ξ and b reconstructions.

The smooth rzphi primitives are sampled at the equilibrium ψ-knots and cubic-resampled onto
`psi_grid`. Their ψ-derivatives come from differentiating that resample spline, not from
resampling the bicubic's own ψ-derivatives, which are only C¹ and ring near the axis and edge.
"""
function _build_rzphi_geometry(
    equil::Equilibrium.PlasmaEquilibrium,
    psi_grid::Vector{Float64},
    mtheta::Int
)
    npsi = length(psi_grid)
    R0 = equil.ro

    knot_psi = collect(equil.rzphi_xs)   # coarse equilibrium ψ-knots
    nknot = length(knot_psi)

    # Sample the smooth rzphi primitives at the coarse ψ-knots × DFT θ grid, split into
    # the 2 channels that need ψ-derivatives (r2, deta) and the 3 value-only channels
    # (jac, dr2_dtheta, doff_dtheta) so differentiation never computes 3 unused channels.
    knot_rd = Matrix{Float64}(undef, nknot, 2 * mtheta)
    knot_other = Matrix{Float64}(undef, nknot, 3 * mtheta)

    function _sample_knots!(krange::UnitRange{Int})
        hint = (Ref(1), Ref(1))
        @inbounds for ik in krange
            psi = knot_psi[ik]
            for itheta in 1:mtheta
                theta = (itheta - 1) / mtheta  # SFL theta ∈ [0, 1)
                g = Equilibrium.rzphi_primitives(equil, psi, theta; hint=hint)

                knot_rd[ik, itheta] = g.r2
                knot_rd[ik, mtheta+itheta] = g.deta
                knot_other[ik, itheta] = g.jac
                knot_other[ik, mtheta+itheta] = g.r2_y
                knot_other[ik, 2*mtheta+itheta] = g.deta_y
            end
        end
        return nothing
    end

    use_threads = Utilities._use_threads()
    if use_threads && nknot >= 2
        nchunk_knots = min(Threads.nthreads(), nknot)
        Threads.@threads :greedy for t in 1:nchunk_knots
            k1 = 1 + div((t - 1) * nknot, nchunk_knots)
            k2 = div(t * nknot, nchunk_knots)
            _sample_knots!(k1:k2)
        end
    else
        _sample_knots!(1:nknot)
    end

    # Cubic-in-ψ interpolants matching `_build_metric_interp`.
    rd_interp = cubic_interp(knot_psi, Series(knot_rd); bc=CubicFit(), extrap=ExtendExtrap())
    other_interp = cubic_interp(knot_psi, Series(knot_other); bc=CubicFit(), extrap=ExtendExtrap())

    t11 = Matrix{Float64}(undef, mtheta, npsi)
    t12 = Matrix{Float64}(undef, mtheta, npsi)
    t21 = Matrix{Float64}(undef, mtheta, npsi)
    t22 = Matrix{Float64}(undef, mtheta, npsi)
    t33 = Matrix{Float64}(undef, mtheta, npsi)
    J_theta = Matrix{Float64}(undef, mtheta, npsi)

    function _eval_geom_range!(irange::UnitRange{Int})
        rd_val = Vector{Float64}(undef, 2 * mtheta)
        rd_dpsi = Vector{Float64}(undef, 2 * mtheta)
        other_val = Vector{Float64}(undef, 3 * mtheta)
        h_rd = Ref(1)
        h_ot = Ref(1)
        inv_mtheta = inv(Float64(mtheta))

        @inbounds for ipsi in irange
            psi = psi_grid[ipsi]
            rd_interp(rd_val, psi; hint=h_rd)
            rd_interp(rd_dpsi, psi; deriv=DerivOp(1), hint=h_rd)
            other_interp(other_val, psi; hint=h_ot)

            # Assemble the transform matrices at the fine grid (Fortran gpeq.f:458-475). The trig
            # is evaluated here, not resampled, because deta(ψ) makes c/s oscillate in ψ.
            for itheta in 1:mtheta
                theta = (itheta - 1) * inv_mtheta
                r2 = rd_val[itheta]
                deta = rd_val[mtheta+itheta]
                dr2_dpsi = rd_dpsi[itheta]
                doff_dpsi = rd_dpsi[mtheta+itheta]
                jac = other_val[itheta]
                dr2_dtheta = other_val[mtheta+itheta]
                doff_dtheta = other_val[2*mtheta+itheta]

                rfac = sqrt(max(0.0, r2))
                eta = 2π * (theta + deta)
                s, c = sincos(eta)
                R_here = R0 + rfac * c

                if rfac > 1e-30
                    inv_2rfac = 0.5 / rfac
                    twopi_rfac = 2π * rfac
                    v11 = dr2_dpsi * inv_2rfac
                    v12 = doff_dpsi * twopi_rfac
                    v21 = dr2_dtheta * inv_2rfac
                    v22 = (1 + doff_dtheta) * twopi_rfac
                else
                    v11 = 0.0
                    v12 = 0.0
                    v21 = 0.0
                    v22 = 0.0
                end

                t11[itheta, ipsi] = c * v11 - s * v12
                t12[itheta, ipsi] = c * v21 - s * v22
                t21[itheta, ipsi] = s * v11 + c * v12
                t22[itheta, ipsi] = s * v21 + c * v22
                t33[itheta, ipsi] = -1.0 / (2π * R_here)
                J_theta[itheta, ipsi] = jac
            end
        end
        return nothing
    end

    if npsi > 0
        if use_threads && npsi >= 2
            _eval_geom_range!(1:1)
            rem = npsi - 1
            nchunk_psi = min(Threads.nthreads(), rem)
            Threads.@threads :greedy for t in 1:nchunk_psi
                i1 = 2 + div((t - 1) * rem, nchunk_psi)
                i2 = 1 + div(t * rem, nchunk_psi)
                _eval_geom_range!(i1:i2)
            end
        else
            _eval_geom_range!(1:npsi)
        end
    end

    return (; t11, t12, t21, t22, t33, J_theta)
end

"""
    _apply_rzphi_transform(geom, ft, mtheta, psi_input, theta_input, cova_zeta_input)
        -> (R_modes, Z_modes, phi_modes)

Apply a prebuilt `_build_rzphi_geometry` cache to one perturbed field, converting it from
flux coordinates (ψ,θ,ζ) to cylindrical (R,Z,φ) in mode space (Fortran `gpeq_rzphi`):

    R(θ) = (t11·ξ^ψ + t12·ξ^θ) / J,  Z(θ) = (t21·ξ^ψ + t22·ξ^θ) / J,  φ(θ) = t33·ξ_ζ

Returns mode-space arrays (npsi × numpert_total) in SFL coordinates, transformed per n block. The pointwise product with
geometry generates harmonics beyond mpert; users needing fuller resolution should increase
the mode count or use `Analysis.PerturbedEquilibriumModes.modes_to_theta` post-hoc.

The caller passes different inputs for ξ vs b (see `reconstruct_physical_fields`).
"""
function _apply_rzphi_transform(
    geom,
    ft::Utilities.FourierTransforms.FourierTransform,
    mtheta::Int,
    psi_input::Matrix{ComplexF64},
    theta_input::Matrix{ComplexF64},
    cova_zeta_input::Matrix{ComplexF64}
)
    npsi, numpert_total = size(psi_input)
    mpert = ft.mpert
    npert = numpert_total ÷ mpert

    R_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    Z_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    phi_modes = Matrix{ComplexF64}(undef, npsi, numpert_total)
    npsi == 0 && return R_modes, Z_modes, phi_modes

    # Precompute contiguous adjoint basis once and run L2-resident batched BLAS-3 zgemm tiles.
    basis_fwd = ft.basis
    basis_adj = Matrix{ComplexF64}(adjoint(basis_fwd))
    inv_mtheta = inv(Float64(mtheta))
    tile_max = min(64, npsi)
    t11 = geom.t11
    t12 = geom.t12
    t21 = geom.t21
    t22 = geom.t22
    t33 = geom.t33
    J_theta = geom.J_theta

    function _transform_range!(irange::UnitRange{Int})
        m_tile = Matrix{ComplexF64}(undef, mpert, tile_max)
        psi_th = Matrix{ComplexF64}(undef, mtheta, tile_max)
        th_th = Matrix{ComplexF64}(undef, mtheta, tile_max)
        ze_th = Matrix{ComplexF64}(undef, mtheta, tile_max)

        i_start = first(irange)
        i_end = last(irange)
        for i1 in i_start:tile_max:i_end
            i2 = min(i1 + tile_max - 1, i_end)
            B = i2 - i1 + 1
            m_v = @view m_tile[:, 1:B]
            psi_v = @view psi_th[:, 1:B]
            th_v = @view th_th[:, 1:B]
            ze_v = @view ze_th[:, 1:B]

            for in_idx in 1:npert
                off = (in_idx - 1) * mpert
                # Inverse DFT: modes -> theta space via batched BLAS-3 zgemm.
                @inbounds for k in 1:B
                    ipsi = i1 + k - 1
                    for j in 1:mpert
                        m_v[j, k] = psi_input[ipsi, off+j]
                    end
                end
                mul!(psi_v, basis_adj, m_v)

                @inbounds for k in 1:B
                    ipsi = i1 + k - 1
                    for j in 1:mpert
                        m_v[j, k] = theta_input[ipsi, off+j]
                    end
                end
                mul!(th_v, basis_adj, m_v)

                @inbounds for k in 1:B
                    ipsi = i1 + k - 1
                    for j in 1:mpert
                        m_v[j, k] = cova_zeta_input[ipsi, off+j]
                    end
                end
                mul!(ze_v, basis_adj, m_v)

                # Pointwise transformation in place (R -> psi_v, Z -> th_v, phi -> ze_v).
                @inbounds for k in 1:B
                    ipsi = i1 + k - 1
                    for itheta in 1:mtheta
                        J = J_theta[itheta, ipsi]
                        xwp = psi_v[itheta, k]
                        xwt = th_v[itheta, k]
                        xvz = ze_v[itheta, k]
                        if abs(J) > 1e-30
                            invJ = inv(J)
                            psi_v[itheta, k] = (t11[itheta, ipsi] * xwp + t12[itheta, ipsi] * xwt) * invJ
                            th_v[itheta, k] = (t21[itheta, ipsi] * xwp + t22[itheta, ipsi] * xwt) * invJ
                        else
                            psi_v[itheta, k] = zero(ComplexF64)
                            th_v[itheta, k] = zero(ComplexF64)
                        end
                        ze_v[itheta, k] = t33[itheta, ipsi] * xvz
                    end
                end

                # Forward DFT: theta space -> modes via batched BLAS-3 zgemm.
                mul!(m_v, basis_fwd, psi_v)
                @inbounds for k in 1:B
                    ipsi = i1 + k - 1
                    for j in 1:mpert
                        R_modes[ipsi, off+j] = m_v[j, k] * inv_mtheta
                    end
                end

                mul!(m_v, basis_fwd, th_v)
                @inbounds for k in 1:B
                    ipsi = i1 + k - 1
                    for j in 1:mpert
                        Z_modes[ipsi, off+j] = m_v[j, k] * inv_mtheta
                    end
                end

                mul!(m_v, basis_fwd, ze_v)
                @inbounds for k in 1:B
                    ipsi = i1 + k - 1
                    for j in 1:mpert
                        phi_modes[ipsi, off+j] = m_v[j, k] * inv_mtheta
                    end
                end
            end
        end
        return nothing
    end

    if Utilities._use_threads() && npsi >= 2
        nchunk = min(Threads.nthreads(), cld(npsi, tile_max))
        if nchunk > 1
            Threads.@threads :greedy for t in 1:nchunk
                i1 = 1 + div((t - 1) * npsi, nchunk)
                i2 = div(t * npsi, nchunk)
                _transform_range!(i1:i2)
            end
        else
            _transform_range!(1:npsi)
        end
    else
        _transform_range!(1:npsi)
    end

    return R_modes, Z_modes, phi_modes
end
