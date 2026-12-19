using HDF5
using Random
using TOML

# Run GeneralizedPerturbedEquilibrium.main on the provided example directories and assert it completes without throwing.
@testset "Full ForceFreeStates runs" begin
    ex1 = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
    # A renorm_threshold reduction landing just before an ideal crossing must not change which solution the crossing removes.
    @info "Running Solovev ideal example with frequent Gaussian reductions"
    @testset "et[1] is independent of the reduction frequency" begin
        deck = TOML.parsefile(joinpath(ex1, "gpec.toml"))
        function total_energy(renorm_threshold)
            deck["Forward"]["renorm_threshold"] = renorm_threshold
            return mktempdir() do workdir
                open(io -> TOML.print(io, deck), joinpath(workdir, "gpec.toml"), "w")
                GeneralizedPerturbedEquilibrium.main([workdir])
                return h5open(h5 -> read(h5["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"])[1], joinpath(workdir, "gpec.h5"), "r")
            end
        end
        et_ref = total_energy(1e3)
        for renorm_threshold in (2.0, 3.0, 5.0, 10.0)
            @test total_energy(renorm_threshold) ≈ et_ref rtol = 1e-6
        end
    end

    ex2 = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example_multi_n")
    @info "Running Solovev ideal multi-n example"
    @test begin
        GeneralizedPerturbedEquilibrium.main([ex2])
        true
    end

    # A fixture deck solved through the API with synthetic test kinetic matrices, which no deck can select; saved to `dir`.
    function test_kinetic_run(dir, fixture)
        GPEC = GeneralizedPerturbedEquilibrium
        inputs, config, analytic = GPEC.build_inputs_from_toml(joinpath(@__DIR__, "test_data", fixture))
        kwargs = merge(GPEC.force_balance_keywords(inputs, joinpath(@__DIR__, "test_data", fixture)), Dict(:kinetic => TestKineticMatrices(; scale=1e-9)))
        prob = ForceBalanceProblem(PlasmaEquilibrium(config, analytic); kwargs...)
        path = joinpath(dir, "gpec.h5")
        save_to_hdf5(path, solve(prob, GPEC.force_balance_algorithm(inputs)))
        return path
    end

    @info "Running Solovev with synthetic test kinetic matrices (scale 1e-9)"
    @test mktempdir() do dir
        h5open(test_kinetic_run(dir, "regression_solovev_ideal_example"), "r") do h5
            # Smoke test: this nerfed deck (mpsi=16, delta_m=0) is for "does it run / no NaN",
            # not numeric regression — the mode-converged physical value is pinned in the
            # regression harness (examples/TJ_kinetic_calculated_example). Assert only
            # nerfed-grid-robust facts: finite and positive (Solovev is stable).
            et = read(h5["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"])
            @test isfinite(real(et[1]))
            @test real(et[1]) > 0
            # Kinetic runs never populate the asymptotic ca coefficients; the writer must
            # emit deterministic zero-extent sentinels, not uninitialized memory.
            @test isempty(read(h5["SingularSurfaces/ca_left"]))
            @test isempty(read(h5["SingularSurfaces/ca_right"]))
            # The Euler-Lagrange matrices are opt-in; a default run writes no group.
            @test !haskey(h5, "ForceFreeStates/EulerLagrangeMatrices")
        end
        true
    end

    @info "Running Solovev multi-n with synthetic test kinetic matrices (scale 1e-9, n = 1:2)"
    @test mktempdir() do dir
        h5open(test_kinetic_run(dir, "regression_solovev_ideal_example_multi_n"), "r") do h5
            # Smoke test only (nerfed mpsi=16, delta_m=0 deck): runs without faulting and
            # produces a finite leading eigenvalue. Numeric regression tracking lives in the
            # harness on the mode-converged deck, not here — et[1] is a near-marginal,
            # ill-conditioned, FP-reassociation-sensitive quantity on this grid (sign not even
            # robust across platforms), so no value is pinned.
            et = read(h5["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"])
            @test isfinite(real(et[1]))
        end
        true
    end

    ex5 = joinpath(@__DIR__, "test_data", "regression_solovev_kinetic_calculated")
    @info "Running Solovev self-consistent kinetic-MHD example (kinetic = KineticForces)"
    @test begin
        GeneralizedPerturbedEquilibrium.main([ex5])
        h5open(joinpath(ex5, "gpec.h5"), "r") do h5
            et = read(h5["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"])
            # Smoke test (nerfed mpsi=16, delta_m=0 deck): exercises the full self-consistent
            # KF→FFS kinetic-MHD path end-to-end. NO numeric value is pinned here — the prior
            # imag(et[1]) ≈ -0.711 rtol=0.08 pin was platform-fragile (failed on macOS aarch64
            # at -0.856; issue #273). Physical regression is tracked in the harness on the
            # mode-converged deck (examples/TJ_kinetic_calculated_example, mpert=32).
            # Assert only nerfed-grid-robust physics: finite, positive total energy,
            # negative kinetic damping (imag sign is robust across configs; only its
            # magnitude is FP-sensitive).
            @test isfinite(real(et[1]))
            @test isfinite(imag(et[1]))
            @test real(et[1]) > 0
            @test imag(et[1]) < 0
        end
        rm(joinpath(ex5, "gpec.h5"); force=true)
        true
    end

    ex6 = joinpath(@__DIR__, "test_data", "regression_solovev_kinetic_nuzero")
    @info "Running Solovev self-consistent kinetic-MHD example (kinetic = KineticForces, nutype=zero)"
    @test begin
        GeneralizedPerturbedEquilibrium.main([ex6])
        h5open(joinpath(ex6, "gpec.h5"), "r") do h5
            et = read(h5["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"])
            # Smoke test (nerfed mpsi=16, delta_m=0 deck): exercises the collisionless
            # (nutype="zero") real-x-space energy-integral path end-to-end — the #281 fix —
            # without faulting/NaN (the bug this guards against). The precise collisionless
            # physics is locked down by the deterministic runtests_kinetic.jl unit tests
            # (tail-pole, ν→0⁺ limit, Ω′<0); the mode-converged eigenvalue is pinned in the
            # harness (calculated example deck run collisionless via override). No value pinned here — only
            # finite, positive total energy, negative resonant (Landau) damping.
            @test isfinite(real(et[1]))
            @test isfinite(imag(et[1]))
            @test real(et[1]) > 0
            @test imag(et[1]) < 0
        end
        rm(joinpath(ex6, "gpec.h5"); force=true)
        true
    end

    @testset "PerturbedEquilibrium response and singular-coupling workspaces" begin
        GPEC = GeneralizedPerturbedEquilibrium
        PE = GPEC.PerturbedEquilibrium
        UT = GPEC.Utilities
        tj_dir = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
        inputs, eq_cfg, an_cfg = GPEC.build_inputs_from_toml(tj_dir)
        equil = PlasmaEquilibrium(eq_cfg, an_cfg)
        ffs_kw = GPEC.force_balance_keywords(inputs, tj_dir)
        alg = GPEC.force_balance_algorithm(inputs)

        # Multi-n (n = 1:2) TJ ideal solve has multiple resonant surfaces and n-blocks.
        ffs_mn = solve(ForceBalanceProblem(equil; merge(ffs_kw, Dict(:nn => 1:2, :delta_mlow => 1, :delta_mhigh => 1))...), alg)
        @test length(ffs_mn.surfaces) >= 2

        blas_before = BLAS.get_num_threads()
        resp_serial = UT._with_inner_threads(false) do
            plasma_response(ffs_mn; compute_singular_coupling=true, verbose=false)
        end
        resp_threaded = UT._with_inner_threads(true) do
            plasma_response(ffs_mn; compute_singular_coupling=true, verbose=false)
        end
        @test BLAS.get_num_threads() == blas_before
        @test UT._ALLOW_INNER_THREADS[] == true
        @test size(resp_serial.C_delta_prime, 1) >= 2

        # LU-based reluctance and field-space congruence match explicit inverses.
        L_flux = resp_serial.surface_inductance_flux
        Λ_flux = resp_serial.plasma_inductance_flux
        P_flux = resp_serial.permeability_flux
        R = resp_serial.rootarea_to_area_weight .* resp_serial.surface_area
        L_inv_ref = inv(L_flux)
        reluct_flux_ref = L_inv_ref * (Λ_flux' - L_flux) * L_inv_ref
        R_inv_ref = inv(R)
        @test resp_serial.plasma_inductance ≈ R_inv_ref * Λ_flux * R_inv_ref' rtol = 1e-12
        @test resp_serial.surface_inductance ≈ R_inv_ref * L_flux * R_inv_ref' rtol = 1e-12
        @test resp_serial.permeability ≈ R_inv_ref * P_flux * R rtol = 1e-12
        @test resp_serial.reluctance ≈ R' * reluct_flux_ref * R rtol = 1e-12

        # Serial vs threaded build_coupling_operators! parity across multi-surface / multi-n pairs.
        @test resp_threaded.C_coeffs == resp_serial.C_coeffs
        @test resp_threaded.C_delta_prime ≈ resp_serial.C_delta_prime rtol = 1e-13
        @test resp_threaded.C_resonant_current ≈ resp_serial.C_resonant_current rtol = 1e-13
        @test resp_threaded.C_resonant_area_weighted_field ≈ resp_serial.C_resonant_area_weighted_field rtol = 1e-13
        @test resp_threaded.C_island_width_sq ≈ resp_serial.C_island_width_sq rtol = 1e-13

        # Multi-n apply_response!: field representations, diagonal n-block energies, and BLAS restore.
        forcing_modes = [ForcingMode(; n=nn, m=m, amplitude=complex(1e-4 / (1 + abs(m - 2 * nn)), 2e-5 * nn)) for nn in 1:2 for m in (ffs_mn.mlow+1):(ffs_mn.mlow+3)]
        pe = perturbed_equilibrium(resp_serial, RMPField(forcing_modes); verbose=false)
        @test BLAS.get_num_threads() == blas_before
        Φ_x = PE.map_forcing_to_eigenmodes(pe.forcing_modes, ffs_mn)
        Φ_tot = P_flux * Φ_x
        Σ = resp_serial.rootarea_to_area_weight .* sqrt(resp_serial.surface_area)
        @test R * pe.forcing_b_rootarea ≈ Φ_x rtol = 1e-12
        @test R * pe.response_b_rootarea ≈ Φ_tot rtol = 1e-12
        @test Σ * pe.forcing_b ≈ pe.forcing_b_rootarea rtol = 1e-12
        @test Σ * pe.response_b ≈ pe.response_b_rootarea rtol = 1e-12
        @test resp_serial.rootarea_to_area_weight * pe.response_b_rootarea ≈ pe.response_b_area rtol = 1e-12
        @test pe.vacuum_energy ≈ real(dot(Φ_x, L_inv_ref * Φ_x) / 4) rtol = 1e-12
        @test pe.surface_energy ≈ real(dot(Φ_tot, L_inv_ref * Φ_tot) / 4) rtol = 1e-12
        py_ref = zero(ComplexF64)
        torque_ref = 0.0
        for (in_idx, nn) in enumerate(ffs_mn.nlow:ffs_mn.nhigh)
            blk = ((in_idx-1)*ffs_mn.mpert+1):(in_idx*ffs_mn.mpert)
            Φ_n = Φ_tot[blk]
            py_n = dot(Φ_n, inv(Λ_flux[blk, blk]) * Φ_n) / 4
            py_ref += py_n
            torque_ref += -2 * nn * imag(py_n)
        end
        @test pe.plasma_energy ≈ real(py_ref) rtol = 1e-12
        @test pe.toroidal_torque ≈ torque_ref atol = 1e-14 rtol = 1e-12

        # _hermite_cubic_val! exactness on a cubic polynomial and parity with allocating helper.
        p(x) = (1.5 - 0.4im) * x^3 - (0.7 + 0.2im) * x^2 + (0.3 + 1.1im) * x + (2.0 - 0.5im)
        dp(x) = 3 * (1.5 - 0.4im) * x^2 - 2 * (0.7 + 0.2im) * x + (0.3 + 1.1im)
        psi_a, psi_b, psi_q = 0.2, 0.55, 0.37
        ua = fill(p(psi_a), 2, 2)
        ub = fill(p(psi_b), 2, 2)
        dua = fill(dp(psi_a), 2, 2)
        dub = fill(dp(psi_b), 2, 2)
        h_out = Matrix{ComplexF64}(undef, 2, 2)
        PE._hermite_cubic_val!(h_out, ua, ub, dua, dub, psi_a, psi_b, psi_q)
        @test all(isapprox.(h_out, p(psi_q); rtol=1e-14, atol=1e-14))
        @test h_out == PE._hermite_cubic_val(ua, ub, dua, dub, psi_a, psi_b, psi_q)

        # _el_solution_at! workspace reuse across multiple surfaces/sides matches fresh calls with zero stale state.
        sol = ffs_mn.solution
        npert = ffs_mn.numpert_total
        scr = PE._ElSolScratch(npert)
        u_buf = Vector{ComplexF64}(undef, npert)
        du_buf = Vector{ComplexF64}(undef, npert)
        checked_el = 0
        for row in 1:min(3, length(resp_serial.rational_psi))
            surf = ffs_mn.surfaces[resp_serial.rational_surface_idx[row]]
            m_res = resp_serial.rational_m_res[row]
            nn_res = resp_serial.rational_n[row]
            resnum = findfirst(j -> resp_serial.m_modes[j] == m_res && resp_serial.n_modes[j] == nn_res, 1:npert)
            resnum === nothing && continue
            spot = 5e-4 / (abs(nn_res) * abs(surf.q1))
            for psi_eval in (surf.psifac - spot, surf.psifac + spot)
                PE._el_solution_at!(u_buf, du_buf, psi_eval, resnum, sol, ffs_mn.mats, equil, ffs_mn, sol.step, scr)
                u_ref, du_ref = PE._el_solution_at(psi_eval, resnum, sol, ffs_mn.mats, equil, ffs_mn, sol.step)
                @test u_buf ≈ u_ref rtol = 1e-13
                @test du_buf ≈ du_ref rtol = 1e-13
                checked_el += 1
            end
        end
        @test checked_el >= 4

        # Kinetic coupling path (mats.kinetic !== nothing) completes with finite coupling matrices.
        ffs_kin = solve(ForceBalanceProblem(equil; merge(ffs_kw, Dict(:kinetic => TestKineticMatrices(; scale=1e-9)))...), alg)
        resp_kin = plasma_response(ffs_kin; compute_singular_coupling=true, verbose=false)
        @test !isempty(resp_kin.C_delta_prime)
        @test all(isfinite, resp_kin.C_delta_prime)
        @test all(isfinite, resp_kin.C_resonant_area_weighted_field)
    end

    @testset "PerturbedEquilibrium threaded field reconstruction" begin
        GPEC = GeneralizedPerturbedEquilibrium
        PE = GPEC.PerturbedEquilibrium
        UT = GPEC.Utilities
        FT = UT.FourierTransforms
        tj_dir = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
        inputs, eq_cfg, an_cfg = GPEC.build_inputs_from_toml(tj_dir)
        equil = PlasmaEquilibrium(eq_cfg, an_cfg)
        ffs_kw = GPEC.force_balance_keywords(inputs, tj_dir)
        alg = GPEC.force_balance_algorithm(inputs)

        # Multi-n ideal solve with >64 radial steps so multi-tile (tile_max=64) and threaded chunk paths execute.
        ffs_mn = solve(ForceBalanceProblem(equil; merge(ffs_kw, Dict(:nn => 1:2, :delta_mlow => 1, :delta_mhigh => 1))...), alg)
        @test size(ffs_mn.solution.u_store, 4) > 64
        resp_mn = plasma_response(ffs_mn; compute_singular_coupling=false, verbose=false)
        forcing_mn = RMPField([ForcingMode(; n=nn, m=m, amplitude=complex(1e-4 / (1 + abs(m - 2 * nn)), 2e-5 * nn)) for nn in 1:2 for m in (ffs_mn.mlow+1):(ffs_mn.mlow+3)])

        blas_before = BLAS.get_num_threads()
        for reg_w in (0.0, 0.05)
            pe_ser = UT._with_inner_threads(false) do
                perturbed_equilibrium(resp_mn, forcing_mn; regularization_width=reg_w, verbose=false)
            end
            pe_thr = UT._with_inner_threads(true) do
                perturbed_equilibrium(resp_mn, forcing_mn; regularization_width=reg_w, verbose=false)
            end
            @test BLAS.get_num_threads() == blas_before
            for k in keys(pe_ser.xi_modes)
                a, b = getfield(pe_thr.xi_modes, k), getfield(pe_ser.xi_modes, k)
                @test all(isfinite, a)
                if k in (:R, :Z, :phi)
                    @test a ≈ b rtol = 1e-13 atol = 1e-14
                else
                    @test a == b
                end
            end
            for k in keys(pe_ser.b_modes)
                a, b = getfield(pe_thr.b_modes, k), getfield(pe_ser.b_modes, k)
                @test all(isfinite, a)
                if k in (:R, :Z, :phi)
                    @test a ≈ b rtol = 1e-13 atol = 1e-14
                else
                    @test a == b
                end
            end
            @test pe_thr.b_n_modes == pe_ser.b_n_modes
            @test pe_thr.xi_n_modes == pe_ser.xi_n_modes
        end

        # Kinetic field reconstruction (mats.kinetic !== nothing Clebsch branch): serial vs threaded parity.
        ffs_kin = solve(ForceBalanceProblem(equil; merge(ffs_kw, Dict(:kinetic => TestKineticMatrices(; scale=1e-9)))...), alg)
        resp_kin = plasma_response(ffs_kin; compute_singular_coupling=false, verbose=false)
        forcing_kin = RMPField([ForcingMode(; n=1, m=m, amplitude=complex(1e-4, -3e-5)) for m in (ffs_kin.mlow+1):(ffs_kin.mlow+3)])
        pe_k_ser = UT._with_inner_threads(false) do
            perturbed_equilibrium(resp_kin, forcing_kin; regularization_width=0.05, verbose=false)
        end
        pe_k_thr = UT._with_inner_threads(true) do
            perturbed_equilibrium(resp_kin, forcing_kin; regularization_width=0.05, verbose=false)
        end
        @test pe_k_thr.xi_modes.clebsch_alpha == pe_k_ser.xi_modes.clebsch_alpha
        @test pe_k_thr.xi_modes.R ≈ pe_k_ser.xi_modes.R rtol = 1e-13 atol = 1e-14
        @test pe_k_thr.b_n_modes == pe_k_ser.b_n_modes

        # Direct reference check of batched BLAS-3 _apply_rzphi_transform across npsi = 0, 1, and 70 (> tile_max=64).
        mtheta = 32
        mpert = 7
        npert = 2
        ft = FT.FourierTransform(mtheta, mpert, -3)
        for npsi_case in (0, 1, 70)
            numpert = mpert * npert
            t11 = [1.0 + 0.1 * sin(2π * it / mtheta) + 0.01 * ip for it in 1:mtheta, ip in 1:npsi_case]
            t12 = [0.2 * cos(2π * it / mtheta) for it in 1:mtheta, ip in 1:npsi_case]
            t21 = [-0.15 * sin(2π * it / mtheta) for it in 1:mtheta, ip in 1:npsi_case]
            t22 = [0.9 + 0.05 * cos(2π * it / mtheta) for it in 1:mtheta, ip in 1:npsi_case]
            t33 = [-0.2 + 0.01 * sin(2π * it / mtheta) for it in 1:mtheta, ip in 1:npsi_case]
            J_theta = [1.5 + 0.2 * cos(2π * it / mtheta) for it in 1:mtheta, ip in 1:npsi_case]
            if npsi_case >= 1
                J_theta[1, 1] = 0.0  # exercise abs(J) <= 1e-30 zero-guard branch
            end
            geom = (; t11, t12, t21, t22, t33, J_theta)
            psi_in = [complex(sin(0.3 * ip + j), cos(0.2 * ip - j)) for ip in 1:npsi_case, j in 1:numpert]
            th_in = [complex(cos(0.4 * ip + j), -sin(0.1 * ip + j)) for ip in 1:npsi_case, j in 1:numpert]
            ze_in = [complex(0.5 * sin(0.2 * ip + 2 * j), 0.3 * cos(0.3 * ip - j)) for ip in 1:npsi_case, j in 1:numpert]

            R_ser, Z_ser, P_ser = UT._with_inner_threads(false) do
                PE._apply_rzphi_transform(geom, ft, mtheta, psi_in, th_in, ze_in)
            end
            R_thr, Z_thr, P_thr = UT._with_inner_threads(true) do
                PE._apply_rzphi_transform(geom, ft, mtheta, psi_in, th_in, ze_in)
            end
            @test size(R_ser) == (npsi_case, numpert)
            @test R_thr ≈ R_ser rtol = 1e-13 atol = 1e-14
            @test Z_thr ≈ Z_ser rtol = 1e-13 atol = 1e-14
            @test P_thr ≈ P_ser rtol = 1e-13 atol = 1e-14

            # Independent per-surface DFT oracle (using inverse_transform!/transform!).
            if npsi_case > 0
                R_ref = zeros(ComplexF64, npsi_case, numpert)
                Z_ref = zeros(ComplexF64, npsi_case, numpert)
                P_ref = zeros(ComplexF64, npsi_case, numpert)
                psi_f = zeros(ComplexF64, mtheta)
                th_f = zeros(ComplexF64, mtheta)
                ze_f = zeros(ComplexF64, mtheta)
                Rf = zeros(ComplexF64, mtheta)
                Zf = zeros(ComplexF64, mtheta)
                Pf = zeros(ComplexF64, mtheta)
                out_m = zeros(ComplexF64, mpert)
                for ip in 1:npsi_case, in_idx in 1:npert
                    blk = ((in_idx-1)*mpert+1):(in_idx*mpert)
                    FT.inverse_transform!(psi_f, ft, view(psi_in, ip, blk))
                    FT.inverse_transform!(th_f, ft, view(th_in, ip, blk))
                    FT.inverse_transform!(ze_f, ft, view(ze_in, ip, blk))
                    for it in 1:mtheta
                        J = J_theta[it, ip]
                        if abs(J) > 1e-30
                            Rf[it] = (t11[it, ip] * psi_f[it] + t12[it, ip] * th_f[it]) / J
                            Zf[it] = (t21[it, ip] * psi_f[it] + t22[it, ip] * th_f[it]) / J
                        else
                            Rf[it] = zero(ComplexF64)
                            Zf[it] = zero(ComplexF64)
                        end
                        Pf[it] = t33[it, ip] * ze_f[it]
                    end
                    FT.transform!(out_m, ft, Rf)
                    R_ref[ip, blk] .= out_m
                    FT.transform!(out_m, ft, Zf)
                    Z_ref[ip, blk] .= out_m
                    FT.transform!(out_m, ft, Pf)
                    P_ref[ip, blk] .= out_m
                end
                @test R_thr ≈ R_ref rtol = 1e-13 atol = 1e-14
                @test Z_thr ≈ Z_ref rtol = 1e-13 atol = 1e-14
                @test P_thr ≈ P_ref rtol = 1e-13 atol = 1e-14
            end
        end
    end

    @testset "two-pass re-form recomputes a supplied local_stability" begin
        mktempdir() do dir
            deck = TOML.parsefile(joinpath(ex1, "gpec.toml"))
            eq = deck["Equilibrium"]
            eq["grid_type"] = "auto"
            eq["mpsi"] = 0
            eq["psi_accuracy"] = 0.05
            eq["mtheta"] = 64
            for key in ("mr", "mz", "ma")
                deck["Solovev"][key] = 32
            end
            deck["LocalStability"]["alpha_boundary_scan"] = false
            deck["Ballooning"]["n_scan"] = 4
            open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")
            first = redirect_stdio(; stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false)
            end
            stale = first.local_stability
            @test stale !== nothing
            # Request an uncovered toroidal mode so the two-pass solve must re-form.
            deck["ForceFreeStates"]["nn"] = 2
            open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")
            second = redirect_stdio(; stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false,
                    equil=first.equil, local_stability=stale)
            end
            # The two-pass solve re-forms onto a new equilibrium object, so the supplied result is stale.
            @test second.ffs.equil !== first.equil
            @test second.local_stability !== stale
            @test second.local_stability.psi == second.equil.profiles.xs
        end
    end

    @testset "auto-grid equilibrium reuse across toroidal modes" begin
        GPEC = GeneralizedPerturbedEquilibrium

        @testset "identical nn reuses equilibrium and local stability" begin
            mktempdir() do dir
                deck = TOML.parsefile(joinpath(ex1, "gpec.toml"))
                eq = deck["Equilibrium"]
                eq["grid_type"] = "auto"
                eq["mpsi"] = 0
                eq["psi_accuracy"] = 0.05
                eq["mtheta"] = 64
                for key in ("mr", "mz", "ma")
                    deck["Solovev"][key] = 32
                end
                deck["LocalStability"]["alpha_boundary_scan"] = false
                deck["Ballooning"]["n_scan"] = 4
                open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")
                first = redirect_stdio(; stdout=devnull, stderr=devnull) do
                    GPEC.main([dir]; write_output=false)
                end
                @test first.equil.auto_refinement !== nothing
                GPEC.ForceFreeStates._reset_auto_equil_reuse_hits!()
                again = redirect_stdio(; stdout=devnull, stderr=devnull) do
                    GPEC.main([dir]; write_output=false,
                        equil=first.equil, local_stability=first.local_stability)
                end
                @test again.equil === first.equil
                @test again.local_stability === first.local_stability
                @test GPEC.ForceFreeStates._AUTO_EQUIL_REUSE_HITS[] >= 1
            end
        end

        fixture = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        inputs = TOML.parsefile(joinpath(fixture, "gpec.toml"))
        # Keep the fixture's auto grid, but leave out stages this test does not inspect.
        for section in ("PerturbedEquilibrium", "ForcingTerms", "ErrorFields", "KineticForces")
            delete!(inputs, section)
        end
        eq_config = GPEC.equilibrium_config(inputs, fixture)
        pass1 = GPEC.Equilibrium.PlasmaEquilibrium(eq_config, nothing)
        shared_eq = GPEC.refine_equilibrium(pass1, 1:3)
        @test shared_eq.auto_refinement !== nothing
        @test shared_eq.auto_refinement.nlow == 1 && shared_eq.auto_refinement.nhigh == 3
        @test shared_eq.kinetic !== nothing
        @test shared_eq.auto_refinement.kinetic_data === shared_eq.kinetic

        mktempdir() do workdir
            function write_deck!(nn; singfac_min=5e-4)
                deck = TOML.parsefile(joinpath(fixture, "gpec.toml"))
                for section in ("PerturbedEquilibrium", "ForcingTerms", "ErrorFields", "KineticForces")
                    delete!(deck, section)
                end
                deck["ForceFreeStates"]["nn"] = nn
                deck["ForceFreeStates"]["singfac_min"] = singfac_min
                deck["LocalStability"]["alpha_boundary_scan"] = false
                deck["Ballooning"]["n_scan"] = 4
                open(io -> TOML.print(io, deck), joinpath(workdir, "gpec.toml"), "w")
                for key in ("eq_filename", "kinetic_file")
                    file = get(deck["Equilibrium"], key, nothing)
                    file === nothing || cp(joinpath(fixture, file), joinpath(workdir, file); force=true)
                end
                return deck
            end
            run_main(; kwargs...) =
                redirect_stdio(; stdout=devnull, stderr=devnull) do
                    GPEC.main([workdir]; write_output=false, kwargs...)
                end

            write_deck!(1)
            GPEC.ForceFreeStates._reset_auto_equil_reuse_hits!()
            r1 = run_main(; equil=shared_eq)
            @test r1.equil === shared_eq
            @test r1.local_stability !== nothing
            write_deck!(2)
            r2 = run_main(; equil=shared_eq, local_stability=r1.local_stability)
            write_deck!(3)
            r3 = run_main(; equil=shared_eq, local_stability=r1.local_stability)
            @test r2.equil === shared_eq && r3.equil === shared_eq
            @test r2.local_stability === r1.local_stability
            @test r3.local_stability === r1.local_stability
            @test GPEC.ForceFreeStates._AUTO_EQUIL_REUSE_HITS[] >= 3

            # An uncovered mode range re-forms and invalidates the supplied local stability.
            write_deck!(4)
            r4 = run_main(; equil=shared_eq, local_stability=r1.local_stability)
            @test r4.equil !== shared_eq
            @test r4.local_stability !== r1.local_stability
            @test r4.equil.auto_refinement.nlow == 4 && r4.equil.auto_refinement.nhigh == 4

            intr = GPEC.ForceFreeStates.ForceFreeStatesInternal()
            ctrl = GPEC.ForceFreeStates.ForceFreeStatesControl(; nn_low=1, nn_high=1, singfac_min=5e-4)
            GPEC.ForceFreeStates.resolve_mode_space!(intr, ctrl)
            @test GPEC.ForceFreeStates._auto_refinement_covers(shared_eq, intr, ctrl)
            # A different singfac_min invalidates reuse.
            changed = GPEC.ForceFreeStates.ForceFreeStatesControl(; nn_low=1, nn_high=1, singfac_min=2e-4)
            @test !GPEC.ForceFreeStates._auto_refinement_covers(shared_eq, intr, changed)
            write_deck!(1; singfac_min=2e-4)
            resingfac = run_main(; equil=shared_eq)
            @test resingfac.equil !== shared_eq
            @test resingfac.equil.auto_refinement.singfac_min == 2e-4

            # A reassigned kinetic profile object no longer matches the recorded identity.
            shared_eq.kinetic = GPEC.KineticProfileData(shared_eq.kinetic)
            @test !GPEC.ForceFreeStates._auto_refinement_covers(shared_eq, intr, ctrl)
            write_deck!(1)
            rekinetic = run_main(; equil=shared_eq)
            @test rekinetic.equil !== shared_eq
            @test rekinetic.equil.auto_refinement.kinetic_data === rekinetic.equil.kinetic

            # Kinetic refine_equilibrium defaults to the kinetic singfac_min (1e-5), matching ForceFreeStatesControl.
            kf_ctrl = GPEC.KineticForcesControl()
            kin_eq = GPEC.refine_equilibrium(pass1, 1; kinetic=kf_ctrl)
            kin_default = GPEC.ForceFreeStates.ForceFreeStatesControl(; nn_low=1, nn_high=1, kinetic=kf_ctrl)
            @test kin_eq.auto_refinement.singfac_min == kin_default.singfac_min
            @test GPEC.ForceFreeStates._auto_refinement_covers(kin_eq, intr, kin_default)

            # Clearing kinetic before refining records `nothing` (not the file reform reloads), so a
            # later refine with the reloaded profiles rebuilds on the profile-informed grid.
            cleared_eq = GPEC.refine_equilibrium(pass1, 1:3)
            cleared_eq.kinetic = nothing
            rebuilt_no_kin = GPEC.refine_equilibrium(cleared_eq, 1)
            @test rebuilt_no_kin.auto_refinement.kinetic_data === nothing
            @test rebuilt_no_kin.kinetic !== nothing
            @test !GPEC.ForceFreeStates._auto_refinement_covers(rebuilt_no_kin, intr, ctrl)
            rebuilt_with_kin = GPEC.refine_equilibrium(rebuilt_no_kin, 1)
            @test rebuilt_with_kin !== rebuilt_no_kin
            @test rebuilt_with_kin.auto_refinement.kinetic_data === rebuilt_with_kin.kinetic

            # A wide superset range whose neighbor-capped brackets crowd a subset mode's crossing
            # stencil must not be reused for that mode.
            wide_eq = GPEC.refine_equilibrium(pass1, 1:32; singfac_min=0.02)
            wide_ctrl = GPEC.ForceFreeStates.ForceFreeStatesControl(; nn_low=1, nn_high=1, singfac_min=0.02)
            @test !GPEC.ForceFreeStates._auto_refinement_covers(wide_eq, intr, wide_ctrl)
            reformed_n1 = GPEC.refine_equilibrium(wide_eq, 1; singfac_min=0.02)
            @test reformed_n1 !== wide_eq
            @test GPEC.ForceFreeStates._auto_grid_clears_stencils(reformed_n1, 1, 1, 0.02)
        end
    end

    @testset "Free.jl shared-Cholesky eigensolve guards and fallback" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        rng = Random.MersenneTwister(20261206)
        N = 14

        function make_herm_pd(rng, n; shift=5.0)
            A = randn(rng, ComplexF64, n, n)
            return 0.5 * (A' * A + (A' * A)') + shift * I
        end
        function ref_pencils(wp, wv, Nmat)
            wt = wp + wv
            Ev = eigen(wt, Nmat)
            idx = sortperm(real.(Ev.values); rev=true)[end]
            v = Ev.vectors[:, idx]
            vn = real(dot(v, Nmat, v))
            vac_ev = try
                minimum(real.(eigvals(Hermitian(wv), Hermitian(Nmat))))
            catch
                minimum(real.(eigvals(Matrix(Hermitian(wv)), Matrix(Hermitian(Nmat)))))
            end
            return (
                total_eigenvalue=ComplexF64(Ev.values[idx]),
                plasma_energy=ComplexF64(dot(v, wp * v)) / vn,
                vacuum_energy=ComplexF64(dot(v, wv * v)) / vn,
                vacuum_eigenvalue=max(0.0, vac_ev)
            )
        end

        A = randn(rng, ComplexF64, N, N)
        wp_herm = 0.5 * (A + A')
        wv = make_herm_pd(rng, N; shift=1.0)
        Nmat = make_herm_pd(rng, N; shift=5.0)
        S_skew = 1.0im * make_herm_pd(rng, N; shift=2.0)

        wt_scale = norm(wp_herm + wv)
        skew_norm = norm(S_skew - S_skew')
        wp_noisy = wp_herm + (1e-13 * wt_scale / skew_norm) * S_skew
        @test FFS._is_nearly_hermitian(wp_noisy + wv, 1e-12)
        res_fast = FFS._solve_free_total_pencils(wp_noisy, wv, Nmat)
        ref_fast = ref_pencils(wp_noisy, wv, Nmat)
        @test imag(res_fast.total_eigenvalue) === 0.0
        @test abs(real(res_fast.total_eigenvalue) - real(ref_fast.total_eigenvalue)) / abs(ref_fast.total_eigenvalue) < 1e-14
        @test abs(res_fast.plasma_energy - ref_fast.plasma_energy) / max(abs(ref_fast.plasma_energy), 1.0) < 1e-12
        @test abs(res_fast.vacuum_energy - ref_fast.vacuum_energy) / max(abs(ref_fast.vacuum_energy), 1.0) < 1e-12
        @test abs(res_fast.vacuum_eigenvalue - ref_fast.vacuum_eigenvalue) / max(abs(ref_fast.vacuum_eigenvalue), 1.0) < 1e-13

        wp_skew = wp_herm + (1e-11 * wt_scale / skew_norm) * S_skew
        @test !FFS._is_nearly_hermitian(wp_skew + wv, 1e-12)
        res_skew = FFS._solve_free_total_pencils(wp_skew, wv, Nmat)
        ref_skew = ref_pencils(wp_skew, wv, Nmat)
        @test abs(imag(ref_skew.total_eigenvalue)) > 1e-12
        @test abs(imag(res_skew.total_eigenvalue)) > 1e-12
        @test abs(res_skew.total_eigenvalue - ref_skew.total_eigenvalue) / abs(ref_skew.total_eigenvalue) < 1e-14
        @test abs(res_skew.plasma_energy + res_skew.vacuum_energy - res_skew.total_eigenvalue) / abs(res_skew.total_eigenvalue) < 1e-13

        Nmat_indef = Matrix{ComplexF64}(Diagonal([isodd(i) ? -2.0 - 0.1 * i : 3.0 + 0.2 * i for i in 1:N]))
        @test !issuccess(cholesky(Hermitian(Nmat_indef); check=false))
        res_nonpd = FFS._solve_free_total_pencils(wp_herm, wv, Nmat_indef)
        ref_nonpd = ref_pencils(wp_herm, wv, Nmat_indef)
        @test abs(res_nonpd.total_eigenvalue - ref_nonpd.total_eigenvalue) / max(abs(ref_nonpd.total_eigenvalue), 1.0) < 1e-13
        @test abs(res_nonpd.vacuum_eigenvalue - ref_nonpd.vacuum_eigenvalue) / max(abs(ref_nonpd.vacuum_eigenvalue), 1.0) < 1e-13

        @test !FFS._is_nearly_hermitian(zeros(ComplexF64, 4, 4), 1e-12)
        bad_nan = copy(wp_herm)
        bad_nan[2, 3] = ComplexF64(NaN, 0.0)
        @test !FFS._is_nearly_hermitian(bad_nan, 1e-12)
        @test FFS._is_nearly_hermitian(1e200 .* wp_herm, 1e-12)
        @test FFS._is_nearly_hermitian(1e-200 .* wp_herm, 1e-12)
    end

    @testset "FixedBoundaryStability block-diagonal zheevr, zero-alloc, and non-finite guards" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        rng = Random.MersenneTwister(20261209)
        M = 5
        N = 2 * M

        u_blk = zeros(ComplexF64, N, N, 2)
        for ib in 1:2
            r = ((ib-1)*M+1):(ib*M)
            A = randn(rng, ComplexF64, M, M)
            H = 0.5 * (A + A') + (ib == 1 ? 0.25 : 2.5) * I
            B = randn(rng, ComplexF64, M, M) + 3.0 * I
            u_blk[r, r, 1] .= H * B
            u_blk[r, r, 2] .= B
        end
        val_ref, nh_ref = FFS.compute_smallest_eigenvalue(u_blk; npert=1)
        val_blk, nh_blk = FFS.compute_smallest_eigenvalue(u_blk; npert=2)
        @test abs(val_blk - val_ref) / max(abs(val_ref), 1.0) < 1e-13
        @test nh_blk == nh_ref

        u_red = zeros(ComplexF64, N, N, 2)
        u_red[:, :, 1] .= u_blk[:, :, 1] / u_blk[:, :, 2]
        u_red[:, :, 2] .= Matrix{ComplexF64}(I, N, N)
        val_r0, _ = FFS.compute_smallest_eigenvalue(u_red; npert=2, reduced=false)
        val_r1, _ = FFS.compute_smallest_eigenvalue(u_red; npert=2, reduced=true)
        @test abs(val_r1 - val_r0) / max(abs(val_r0), 1.0) < 1e-14

        u_coupled = zeros(ComplexF64, N, N, 2)
        for i in 1:N
            u_coupled[i, i, 1] = 2.0
            u_coupled[i, i, 2] = 1.0
        end
        u_coupled[1, M+1, 1] = 1.5
        u_coupled[M+1, 1, 1] = 1.5
        val_c_ref, _ = FFS.compute_smallest_eigenvalue(u_coupled; npert=1)
        val_c_got, _ = FFS.compute_smallest_eigenvalue(u_coupled; npert=2)
        @test abs(val_c_ref - 0.5) < 1e-13
        @test abs(val_c_got - val_c_ref) < 1e-13

        ws = FFS._SyevrWorkspace(M)
        H_mat = randn(rng, ComplexF64, M, M)
        H_mat = 0.5 * (H_mat + H_mat')
        H_tmp = copy(H_mat)
        function _measure_zheevr_alloc(A, A0, w)
            copyto!(A, A0)
            ev0 = GeneralizedPerturbedEquilibrium.ForceFreeStates._zheevr_min_abs_eigval!(A, w)
            copyto!(A, A0)
            return ev0, (@allocated GeneralizedPerturbedEquilibrium.ForceFreeStates._zheevr_min_abs_eigval!(A, w))
        end
        ev, zheevr_bytes = _measure_zheevr_alloc(H_tmp, H_mat, ws)
        @test isfinite(ev)
        @test zheevr_bytes == 0

        for bad_u1 in (ComplexF64[1.0 0.0; Inf 1.0], ComplexF64[0.0 0.0; NaN 0.0],
            ComplexF64[1.0 0.0; -Inf 1.0], ComplexF64[1.0 0.0; ComplexF64(0.0, NaN) 1.0])
            u_bad = zeros(ComplexF64, 2, 2, 2)
            u_bad[:, :, 1] .= bad_u1
            u_bad[1, 1, 2] = 1.0
            u_bad[2, 2, 2] = 1.0
            @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad; npert=1, reduced=true)
            @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad; npert=1, reduced=false)
        end
        u_bad_blk = zeros(ComplexF64, 4, 4, 2)
        for i in 1:4
            u_bad_blk[i, i, 1] = 1.0
            u_bad_blk[i, i, 2] = 1.0
        end
        u_bad_blk[4, 3, 1] = Inf
        @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad_blk; npert=2, reduced=true)
        @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad_blk; npert=2, reduced=false)
    end
end
