"""
    CalculatedKineticMatrices

Bridge from KineticForces' bounce-averaged matrix kernels into the kinetic-MHD
stability path in ForceFreeStates. Used by `evaluate_kinetic_matrices` when
the force-balance problem's `kinetic` source is a `KineticForcesControl` (via the
`calculated_source` callback injected by the force-balance solve).
"""

struct _CKMTaskScratch
    full_w::Array{ComplexF64,3}
    full_t::Array{ComplexF64,3}
    block_w::Array{ComplexF64,3}
    block_t::Array{ComplexF64,3}
end

_CKMTaskScratch(mpert::Int) = _CKMTaskScratch(
    zeros(ComplexF64, mpert, mpert, 6),
    zeros(ComplexF64, mpert, mpert, 6),
    zeros(ComplexF64, mpert, mpert, 6),
    zeros(ComplexF64, mpert, mpert, 6)
)

"""
    compute_calculated_kinetic_matrices(ffs_ctrl, equil, ffs_intr, metric, mats;
                                        kf_ctrl=KineticForcesControl(), kinetic_profiles,
                                        species=nothing, psis=Float64[], axis_psi_c=0.0)
        → (kw_flat, kt_flat)

Drive the KineticForces matrix kernel over the ψ grid (`metric.xs` unless `psis` is given) and
return `(kw_flat, kt_flat)` arrays of shape `(mpsi, np^2, 6)` matching the
contract that `ForceFreeStates._compute_fkg_matrices` consumes.

The arrays carry the six bounce-averaged kinetic energy / torque matrices
(Logan 2015 Eqs 7.30–7.35) for every ψ on the equilibrium grid, packed as
block-diagonal matrices over toroidal mode number n ∈ [nlow, nhigh] and
flattened to `(np = mpert·npert)²`. The species contributions are summed.

# Arguments

  - `ffs_ctrl`: ForceFreeStatesControl (unused; kept for the callback signature)
  - `equil`: PlasmaEquilibrium with 2D interpolants and named profile/geometry splines
  - `ffs_intr`: ForceFreeStatesInternal (mode indexing)
  - `metric`: MetricData (default ψ grid `metric.xs`, Fourier fit for the geometric matrices)
  - `mats`: MatrixSplines (unused)

# Keyword arguments

  - `kf_ctrl`: KineticForcesControl with the kinetic model settings ForceFreeStatesControl does not expose
  - `kinetic_profiles::Equilibrium.KineticProfileSplines`: Required. Named kinetic-profile splines
    built by `Equilibrium.kinetic_profile_splines`.
  - `species`: resolved species set to sum; `nothing` uses the equilibrium's main ion alone
  - `psis`: ψ grid for the kernel; empty (default) evaluates on `metric.xs`
  - `axis_psi_c`: near-axis validity boundary; used when `kf_ctrl.axis_validity_suppression` is set

# Returns

  - `kw_flat::Array{ComplexF64,3}`: Energy matrices, shape `(mpsi, np^2, 6)`
  - `kt_flat::Array{ComplexF64,3}`: Torque matrices, shape `(mpsi, np^2, 6)`
"""
function compute_calculated_kinetic_matrices(
    _ffs_ctrl,
    equil,
    ffs_intr,
    metric,
    mats;
    kf_ctrl::KineticForcesControl=KineticForcesControl(),
    kinetic_profiles::Equilibrium.KineticProfileSplines,
    species::Union{Nothing,AbstractVector{<:Equilibrium.ResolvedNTVSpecies}}=nothing,
    psis::Vector{Float64}=Float64[],
    axis_psi_c::Float64=0.0
)
    # The kernel is a pure function of psi (it evaluates equilibrium splines), so it can be
    # driven over any knot list; default is the full equilibrium grid.
    xs = isempty(psis) ? metric.xs : psis
    mpsi = length(xs)
    mpert = ffs_intr.mpert
    npert = ffs_intr.npert
    np = ffs_intr.numpert_total

    kw_flat = zeros(ComplexF64, mpsi, np^2, 6)
    kt_flat = zeros(ComplexF64, mpsi, np^2, 6)

    # Build the KineticForces internal state from equilibrium + ForceFreeStates mode indexing.
    kf_intr = KineticForcesInternal(equil; verbose=ffs_intr.verbose)
    kf_intr.mlow = ffs_intr.mlow
    kf_intr.mhigh = ffs_intr.mhigh
    kf_intr.mpert = mpert
    kf_intr.nlow = ffs_intr.nlow
    kf_intr.nhigh = ffs_intr.nhigh
    kf_intr.npert = npert
    kf_intr.numpert_total = np
    kf_intr.mfac = collect(ffs_intr.mlow:ffs_intr.mhigh)

    # Geometric matrices for the kinetic W kernel come from ForceFreeStates' Fourier fit.
    geom_mats = ForceFreeStates.build_kinetic_metric_matrices(equil, ffs_intr, metric)
    kf_intr.smats = geom_mats.smats
    kf_intr.tmats = geom_mats.tmats
    kf_intr.xmats = geom_mats.xmats
    kf_intr.ymats = geom_mats.ymats
    kf_intr.zmats = geom_mats.zmats

    # Loop over flux surfaces, n-blocks, and bounce harmonics, sharing the species-independent
    # surface geometry, geometric-matrix blocks, bounce geometry, harmonic outer products, and
    # fbnce spline across all species. The ψ-loop is embarrassingly parallel: each iteration
    # writes its own ipsi row of kw_flat/kt_flat using a checked-out task scratch buffer.
    nl = kf_ctrl.bounce_harmonic_max
    nharm = 2 * nl + 1
    rtol_pitch = matrix_pitch_rtol(kf_ctrl)
    atol_energy = isnan(kf_ctrl.atol_x) ? kf_ctrl.nested_tolerance_margin * kf_ctrl.atol_pitch : kf_ctrl.atol_x
    rtol_energy = isnan(kf_ctrl.rtol_x) ? kf_ctrl.nested_tolerance_margin * rtol_pitch : kf_ctrl.rtol_x

    # Concrete vector of species summed into the matrices (additive over species).
    splist = species === nothing ?
             Equilibrium.ResolvedNTVSpecies[Equilibrium.ResolvedNTVSpecies(main_ion(equil)..., kf_ctrl.electron, "single", kinetic_profiles)] :
             collect(Equilibrium.ResolvedNTVSpecies, species)
    isempty(splist) && return kw_flat, kt_flat
    multi_sp = length(splist) > 1

    # Near-axis validity envelope: suppresses the drift-kinetic increments where the zero-orbit-width
    # ordering fails (kernel evaluation skipped where it is 0). The same real scalar must scale kw and
    # kt at the same ψ — that is what keeps the blocks Hermitian and the energy/torque relation intact.
    env = ones(Float64, mpsi)
    if kf_ctrl.axis_validity_suppression
        psi_c = axis_psi_c
        if psi_c > 0
            env .= kinetic_axis_validity_envelope.(xs, psi_c)
            @info "Kinetic axis-validity suppression: psi_c=$(round(psi_c; sigdigits=3)), envelope reaches 1 at " *
                  "psi=$(round(2 * psi_c; sigdigits=3)) (kernel evaluation skipped below psi_c)" maxlog = 1
        end
    end

    use_threads = Utilities._use_threads() && mpsi >= 2

    function _eval_ckm_surface!(ipsi::Int, scr::_CKMTaskScratch)
        psi = xs[ipsi]
        (env[ipsi] == 0.0 || psi > 1.0) && return nothing   # outside plasma or inside near-axis validity band
        full_w = scr.full_w
        full_t = scr.full_t
        block_w = scr.block_w
        block_t = scr.block_t

        # Species-independent surface geometry built once per ψ; lightweight scalar profiles per species.
        surf_geom = _setup_surface_geometry(psi, equil, kf_intr)
        sp_states = SurfaceState[
            _species_surface_state(surf_geom, psi, sp.z, sp.m, sp.electron, kf_intr, sp.profiles)
            for sp in splist
        ]

        for in_idx in 1:npert
            n = ffs_intr.nlow + in_idx - 1
            fill!(full_w, 0)
            fill!(full_t, 0)

            # Hoist the geometric metric blocks, bounce geometry, and batched ±ℓ harmonics
            # out of both the harmonic and species loops (all are species-independent).
            smat_f = ForceFreeStates.kinetic_metric_block(kf_intr.smats, psi, mpert, in_idx)
            tmat_f = ForceFreeStates.kinetic_metric_block(kf_intr.tmats, psi, mpert, in_idx)
            xmat_f = ForceFreeStates.kinetic_metric_block(kf_intr.xmats, psi, mpert, in_idx)
            ymat_f = ForceFreeStates.kinetic_metric_block(kf_intr.ymats, psi, mpert, in_idx)
            zmat_f = ForceFreeStates.kinetic_metric_block(kf_intr.zmats, psi, mpert, in_idx)

            geometry = _matrix_bounce_geometry(sp_states[1], psi, n, kf_ctrl.magnetic_drift_factor, kf_intr)
            harmonics = bounce_harmonics(geometry, nl, n, surf_geom.q, kf_intr.ro, mpert;
                smat=smat_f, tmat=tmat_f, xmat=xmat_f, ymat=ymat_f, zmat=zmat_f)

            for ell_idx in 1:nharm
                ell = ell_idx - 1 - nl
                bd = harmonics[ell_idx]
                bd.nlmda == 0 && continue
                fbnce_base, fbnce_norm = _build_matrix_fbnce(bd, mpert;
                    use_bar=multi_sp, wbbar=geometry.wbbar, wdbar=geometry.wdbar)

                for sp_idx in eachindex(sp_states)
                    st = sp_states[sp_idx]
                    fbnce_sp = if multi_sp
                        bhat_s = sqrt(2 * st.T_s / st.mass) / kf_intr.ro
                        dhat_s = (st.T_s / st.chrg) / (kf_intr.bo * kf_intr.ro^2)
                        _ScaledSpeciesFbnce(fbnce_base, bhat_s, dhat_s)
                    else
                        fbnce_base
                    end
                    fill!(block_w, 0)
                    fill!(block_t, 0)
                    _kinetic_matrices_from_fbnce!(
                        block_w, block_t, fbnce_sp, fbnce_norm,
                        st, psi, n, ell, kf_intr;
                        nutype=kf_ctrl.nutype, f0type=kf_ctrl.f0type,
                        nufac=kf_ctrl.collisionality_factor,
                        energy_atol=atol_energy, energy_rtol=rtol_energy,
                        pitch_atol=kf_ctrl.atol_pitch, pitch_rtol=rtol_pitch,
                        fuse_passing_energy=kf_ctrl.fuse_passing_energy
                    )
                    full_w .+= block_w
                    full_t .+= block_t
                end
            end

            # Place the n-block on the diagonal of the full np×np matrix and accumulate.
            row_offset = (in_idx - 1) * mpert
            ev = env[ipsi]
            @inbounds for k in 1:6, j in 1:mpert, i in 1:mpert
                idx = (row_offset + j - 1) * np + (row_offset + i)
                kw_flat[ipsi, idx, k] += ev * full_w[i, j, k]
                kt_flat[ipsi, idx, k] += ev * full_t[i, j, k]
            end
        end
        return nothing
    end

    # BLAS is pinned to one thread for the whole batch so the small per-ψ products do
    # not oversubscribe when OPENBLAS_NUM_THREADS is unset.
    Utilities.with_blas_threads(1) do
        if use_threads
            nthreads = Threads.nthreads()
            scratch_lock = ReentrantLock()
            scratch_pool = [_CKMTaskScratch(mpert) for _ in 1:nthreads]
            Threads.@threads :greedy for ipsi in 1:mpsi
                local psi = xs[ipsi]
                (env[ipsi] == 0.0 || psi > 1.0) && continue
                local scr = @lock scratch_lock (isempty(scratch_pool) ? _CKMTaskScratch(mpert) : pop!(scratch_pool))
                try
                    _eval_ckm_surface!(ipsi, scr)
                finally
                    @lock scratch_lock push!(scratch_pool, scr)
                end
            end
        else
            let scr = _CKMTaskScratch(mpert)
                for ipsi in 1:mpsi
                    _eval_ckm_surface!(ipsi, scr)
                end
            end
        end
    end

    return kw_flat, kt_flat
end

# The force-balance solve's two-pass grid inputs: the kinetic profiles as the KineticForces model views them (its
# control when the source is one, else the default control) and the kinetic-resonance surfaces to pin. The model
# needs the NTV view, so an unusable profile errors; otherwise profiles read for another consumer (e.g. SLAYER without
# omega_E, or with a zero edge density) are left out and the grid follows the equilibrium alone.
function ForceFreeStates.kinetic_grid_inputs(source, ctrl, equil, intr; rationals)
    kf_ctrl = source isa KineticForcesControl ? source : KineticForcesControl()
    data = equil.kinetic
    ntv = source isa KineticForcesControl || (data !== nothing && Equilibrium.ntv_profiles_usable(data))
    data !== nothing && !ntv &&
        @info "Two-pass psi grid: the kinetic profiles lack an NTV field (n_e, T_i, T_e, omega_E) or have a non-positive density " *
              "or negative temperature, so the grid follows the equilibrium alone"
    kinetic_profiles = ntv ? ntv_profiles(kf_ctrl, equil) : nothing
    species = ntv ? ntv_species(kf_ctrl, equil) : nothing
    pinned = resonance_grid_nodes(ctrl, kf_ctrl, kinetic_profiles, species, equil, intr; rationals)
    return kinetic_profiles, pinned
end

# The force-balance solve's kinetic matrices from the KineticForces model: the evaluation callback and the axis-validity
# boundary, one for the whole run (the widest-orbit species, moved clear of any rational surface whose window the
# transition band would otherwise cut through).
function ForceFreeStates.kinetic_model_source(kf_ctrl::KineticForcesControl, equil, intr)
    kinetic_profiles = ntv_profiles(kf_ctrl, equil)
    species = ntv_species(kf_ctrl, equil)
    axis_psi_c = axis_validity_boundary(kf_ctrl, species, kinetic_profiles, equil, Float64[sng.psifac for sng in intr.sing])
    calculated_source = (c, e, i, m, f; psis::Vector{Float64}=Float64[]) ->
        compute_calculated_kinetic_matrices(c, e, i, m, f; kf_ctrl, kinetic_profiles, species, psis, axis_psi_c)
    return calculated_source, axis_psi_c
end
