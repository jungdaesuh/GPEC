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
