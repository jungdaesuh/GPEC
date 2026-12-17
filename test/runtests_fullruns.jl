using HDF5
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

    # Surrogate-campaign API: in-memory runs (write_output=false) and reuse of the equilibrium and
    # local-stability results across toroidal-mode sweeps, with the two-pass grid freshness guard.
    @testset "write_output=false is zero-disk and matches the written run" begin
        mktempdir() do dir
            cp(joinpath(ex1, "gpec.toml"), joinpath(dir, "gpec.toml"))
            @test !isfile(joinpath(dir, "gpec.h5"))
            quiet = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false)
            end
            @test !isfile(joinpath(dir, "gpec.h5"))
            @test quiet.ffs !== nothing
            @test quiet.local_stability !== nothing
            GeneralizedPerturbedEquilibrium.main([dir])
            @test isfile(joinpath(dir, "gpec.h5"))
            et = h5open(h -> read(h["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"])[1],
                joinpath(dir, "gpec.h5"), "r")
            @test et == quiet.ffs.free_boundary.et[1]
        end
    end

    @testset "fixed-grid equil + local_stability reuse is exact" begin
        mktempdir() do dir
            cp(joinpath(ex1, "gpec.toml"), joinpath(dir, "gpec.toml"))
            first = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false)
            end
            second = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false,
                    equil=first.equil, local_stability=first.local_stability)
            end
            # A fixed grid keeps the supplied equilibrium object, so the supplied local stability is valid.
            @test second.equil === first.equil
            @test second.local_stability === first.local_stability
            @test second.ffs.free_boundary.et[1] == first.ffs.free_boundary.et[1]
            @test !isfile(joinpath(dir, "gpec.h5"))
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
            first = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false)
            end
            stale = first.local_stability
            @test stale !== nothing
            # Request an uncovered toroidal mode so the two-pass solve must re-form.
            deck["ForceFreeStates"]["nn"] = 2
            open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")
            second = redirect_stdio(stdout=devnull, stderr=devnull) do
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
                first = redirect_stdio(stdout=devnull, stderr=devnull) do
                    GPEC.main([dir]; write_output=false)
                end
                @test first.equil.auto_refinement !== nothing
                GPEC.ForceFreeStates._reset_auto_equil_reuse_hits!()
                again = redirect_stdio(stdout=devnull, stderr=devnull) do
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
            run_main(; kwargs...) = redirect_stdio(stdout=devnull, stderr=devnull) do
                GPEC.main([workdir]; write_output=false, kwargs...)
            end

            write_deck!(1)
            GPEC.ForceFreeStates._reset_auto_equil_reuse_hits!()
            r1 = run_main(equil=shared_eq)
            @test r1.equil === shared_eq
            @test r1.local_stability !== nothing
            write_deck!(2)
            r2 = run_main(equil=shared_eq, local_stability=r1.local_stability)
            write_deck!(3)
            r3 = run_main(equil=shared_eq, local_stability=r1.local_stability)
            @test r2.equil === shared_eq && r3.equil === shared_eq
            @test r2.local_stability === r1.local_stability
            @test r3.local_stability === r1.local_stability
            @test GPEC.ForceFreeStates._AUTO_EQUIL_REUSE_HITS[] >= 3

            # An uncovered mode range re-forms and invalidates the supplied local stability.
            write_deck!(4)
            r4 = run_main(equil=shared_eq, local_stability=r1.local_stability)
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
            resingfac = run_main(equil=shared_eq)
            @test resingfac.equil !== shared_eq
            @test resingfac.equil.auto_refinement.singfac_min == 2e-4

            # A reassigned kinetic profile object no longer matches the recorded identity.
            shared_eq.kinetic = GPEC.KineticProfileData(shared_eq.kinetic)
            @test !GPEC.ForceFreeStates._auto_refinement_covers(shared_eq, intr, ctrl)
            write_deck!(1)
            rekinetic = run_main(equil=shared_eq)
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

    # A supplied local-stability result is reused only when it was solved on this exact equilibrium
    # with this deck's problem/algorithm settings.
    @testset "local_stability reuse requires a matching equilibrium and settings" begin
        mktempdir() do base_dir
            cp(joinpath(ex1, "gpec.toml"), joinpath(base_dir, "gpec.toml"))
            base = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([base_dir]; write_output=false)
            end
            stale = base.local_stability
            @test stale !== nothing

            # A different equilibrium with the same fixed grid: old checks only asked `ffs.equil === equil`.
            mktempdir() do other_dir
                deck = TOML.parsefile(joinpath(ex1, "gpec.toml"))
                deck["Solovev"]["q0"] = 2.1
                open(io -> TOML.print(io, deck), joinpath(other_dir, "gpec.toml"), "w")
                other = redirect_stdio(stdout=devnull, stderr=devnull) do
                    GeneralizedPerturbedEquilibrium.main([other_dir]; write_output=false, local_stability=stale)
                end
                @test other.ffs.equil === other.equil
                @test other.local_stability !== stale
                @test other.local_stability.problem.equil === other.equil
                @test other.local_stability.psi == other.equil.profiles.xs
                @test !isfile(joinpath(other_dir, "gpec.h5"))
            end

            # The same equilibrium but a changed alpha_boundary_scan must recompute for the new deck.
            changed = TOML.parsefile(joinpath(base_dir, "gpec.toml"))
            changed["LocalStability"]["alpha_boundary_scan"] = false
            open(io -> TOML.print(io, changed), joinpath(base_dir, "gpec.toml"), "w")
            recomputed = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([base_dir]; write_output=false,
                    equil=base.equil, local_stability=stale)
            end
            @test recomputed.equil === base.equil
            @test recomputed.local_stability !== stale
            @test recomputed.local_stability.problem.alpha_boundary_scan == false
            @test isempty(recomputed.local_stability.ballooning_psi)
            @test recomputed.ffs.free_boundary.et[1] == base.ffs.free_boundary.et[1]
            @test !isfile(joinpath(base_dir, "gpec.h5"))
        end
    end

    @testset "a deck without [LocalStability] never returns a supplied result" begin
        mktempdir() do dir
            deck = TOML.parsefile(joinpath(ex1, "gpec.toml"))
            open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")
            with_ls = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false)
            end
            stale = with_ls.local_stability
            @test stale !== nothing

            delete!(deck, "LocalStability")
            delete!(deck, "Ballooning")
            open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")
            without_ls = redirect_stdio(stdout=devnull, stderr=devnull) do
                GeneralizedPerturbedEquilibrium.main([dir]; write_output=false,
                    equil=with_ls.equil, local_stability=stale)
            end
            @test without_ls.local_stability === nothing
            @test without_ls.ffs !== nothing
            @test !isfile(joinpath(dir, "gpec.h5"))
        end
    end

    @testset "h5 replay with write_output=false leaves --output-dir empty" begin
        template_dir = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
        mktempdir() do source_dir
            cp(joinpath(template_dir, "gpec.toml"), joinpath(source_dir, "gpec.toml"))
            cp(joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat"), joinpath(source_dir, "forcing.dat"))
            cp(joinpath(@__DIR__, "..", "examples", "TJ_kinetic_NTV_example", "kinetic.dat"), joinpath(source_dir, "kinetic.dat"))
            deck = TOML.parsefile(joinpath(source_dir, "gpec.toml"))
            deck["Equilibrium"]["kinetic_file"] = "kinetic.dat"
            deck["ForcingTerms"] = Dict{String,Any}("forcing_data_file" => "forcing.dat", "forcing_data_format" => "ascii")
            deck["PerturbedEquilibrium"] = Dict{String,Any}("compute_singular_coupling" => true)
            open(io -> TOML.print(io, deck), joinpath(source_dir, "gpec.toml"), "w")

            @info "Generating a gpec.h5 snapshot with forcing and kinetic side files"
            GeneralizedPerturbedEquilibrium.main([source_dir])
            source_h5 = joinpath(source_dir, "gpec.h5")
            @test isfile(source_h5)
            h5open(source_h5, "r") do h5
                @test haskey(h5, "Input/RawInputs/ForcingTerms")
                @test haskey(h5, "Input/RawInputs/Kinetic")
            end

            mktempdir() do empty_dir
                replay = redirect_stdio(stdout=devnull, stderr=devnull) do
                    GeneralizedPerturbedEquilibrium.main([source_h5, "--output-dir", empty_dir]; write_output=false)
                end
                @test replay.ffs !== nothing
                @test replay.pe !== nothing
                @test isempty(readdir(empty_dir))
            end

            # An absolute --output-name must not let a side file escape into that directory either.
            mktempdir() do empty_dir
                replay = redirect_stdio(stdout=devnull, stderr=devnull) do
                    GeneralizedPerturbedEquilibrium.main([source_h5, "--output-dir", empty_dir,
                        "--output-name", joinpath(empty_dir, "replay.h5")]; write_output=false)
                end
                @test replay.ffs !== nothing
                @test replay.pe !== nothing
                @test isempty(readdir(empty_dir))
            end

            # A relative override resolves against --output-dir, not the temporary side-file directory.
            mktempdir() do root
                out_dir = joinpath(root, "out")
                mkpath(out_dir)
                cp(joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat"),
                    joinpath(root, "forcing_relative.dat"))
                replay = redirect_stdio(stdout=devnull, stderr=devnull) do
                    GeneralizedPerturbedEquilibrium.main([source_h5, "--output-dir", out_dir,
                        "--override", "ForcingTerms.forcing_data_file=\"../forcing_relative.dat\"",
                        "--override", "ForcingTerms.forcing_data_format=\"ascii\""]; write_output=false)
                end
                @test replay.ffs !== nothing
                @test replay.pe !== nothing
                @test isempty(readdir(out_dir))
            end

            # All four side-file suffixes, including tolerance and wall, stay inside side_file_dir
            # even for an absolute output name; without it they stay relative to output_dir.
            @testset "_replay_side_target scopes side files correctly" begin
                mktempdir() do side_dir
                    out_dir = joinpath(side_dir, "out")
                    output_name = joinpath(out_dir, "nested", "replay.h5")
                    for suffix in values(GeneralizedPerturbedEquilibrium._RERUN_SIDE_FILES)
                        dest, deck_val = GeneralizedPerturbedEquilibrium._replay_side_target(
                            out_dir, side_dir, output_name, suffix)
                        @test dirname(dest) == side_dir
                        @test deck_val == dest
                        @test isabspath(deck_val)
                        @test basename(dest) == "replay" * suffix

                        dest, deck_val = GeneralizedPerturbedEquilibrium._replay_side_target(
                            out_dir, nothing, "replay.h5", suffix)
                        @test dest == joinpath(out_dir, "replay" * suffix)
                        @test deck_val == "replay" * suffix
                    end
                end
            end
        end
    end
end
