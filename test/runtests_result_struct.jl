using TOML
using HDF5
using Logging
include("h5_metadata_check.jl")
include("display_check.jl")

# ForceFreeStatesResult: what each formalism publishes, and how consumers gate on it.
# The Solovev fixture deck (mpsi=16, delta_m=0) is coarse but has two rational surfaces,
# which is all these interface assertions need.
@testset "ForceFreeStatesResult" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")

    # Copy a deck into `dir` and apply `[ForceFreeStates]` overrides / extra sections. An `integrator`
    # override carries the old integrator's ODE numerics over to the new one's section.
    function _stage_deck(dir, source; ffs_overrides=Dict{String,Any}(), extra_sections=Dict{String,Any}())
        for name in readdir(source)
            cp(joinpath(source, name), joinpath(dir, name))
        end
        toml_path = joinpath(dir, "gpec.toml")
        inputs = TOML.parsefile(toml_path)
        old = get(inputs["ForceFreeStates"], "integrator", "Riccati")
        merge!(inputs["ForceFreeStates"], ffs_overrides)
        new = get(inputs["ForceFreeStates"], "integrator", "Riccati")
        old == new || haskey(inputs, old) && (new == "Galerkin" ? delete!(inputs, old) : (inputs[new] = pop!(inputs, old)))
        haskey(inputs, "Riccati") && delete!(inputs["Riccati"], "renorm_threshold")
        for (name, section) in extra_sections
            haskey(inputs, name) ? merge!(inputs[name], section) : (inputs[name] = section)
        end
        if haskey(inputs, "TJAnalytic")
            # Interface checks need two rational surfaces, not a converged production grid.
            merge!(inputs["Equilibrium"], Dict("mpsi" => 32, "mtheta" => 64))
            merge!(inputs["TJAnalytic"], Dict("ma" => 32, "mtheta" => 32))
            merge!(inputs["ForceFreeStates"], Dict("delta_mlow" => 2, "delta_mhigh" => 2, "mtheta_vacuum" => 64))
            haskey(inputs, "Galerkin") && (inputs["Galerkin"]["nx"] = 32)
        end
        open(io -> TOML.print(io, inputs), toml_path, "w")
        return dir
    end

    forward_result = Ref{FFS.ForceFreeStatesResult}()
    riccati_result = Ref{FFS.ForceFreeStatesResult}()

    @testset "forward run publishes a dense axis-basis solution" begin
        mktempdir() do dir
            _stage_deck(dir, template)
            ret = GeneralizedPerturbedEquilibrium.main([dir])

            # One field per stage, nothing for the sections the deck does not hold.
            @test keys(ret) == (:equil, :local_stability, :ffs, :match, :resp, :pe, :kinetic, :error_fields, :tearing)
            @test ret.equil === ret.ffs.equil && all(isnothing, (ret.match, ret.resp, ret.pe, ret.kinetic, ret.error_fields, ret.tearing))
            ffs = ret.ffs
            forward_result[] = ffs
            @test ffs isa FFS.ForceFreeStatesResult
            @test ffs.integrator === :forward

            # The solve's ξ solution, with its derivative stores populated by construction.
            sol = ffs.solution
            @test sol isa FFS.SolutionProfiles
            @test sol.basis === :el_axis
            @test sol.step == size(sol.u_store, 4)
            @test size(sol.du_store) == (ffs.numpert_total, ffs.numpert_total, sol.step)
            @test size(sol.xi_s_store) == (ffs.numpert_total, ffs.numpert_total, sol.step)
            @test !iszero(sol.du_store)
            @test !iszero(sol.xi_s_store)
            @test length(sol.psi_store) == sol.step
            @test length(sol.q_store) == sol.step

            # The raw ODE state rides along for the writer, distinct from the solution.
            @test ffs.diagnostics !== nothing
            @test ffs.diagnostics.crit_store !== nothing

            # Ideal closure: no inner layer was matched in.
            @test ffs.closure === :ideal
            @test size(ffs.bpen) == (length(ffs.surfaces), ffs.numpert_total)
            @test iszero(ffs.bpen)

            # Forward integration produces no STRIDE propagators, hence no Δ′ matrix.
            @test ffs.delta_prime === nothing
            @test ffs.galerkin === nothing
            @test ffs.free_boundary !== nothing            # vac_flag = true in the fixture

            # Mode space and domain are copied verbatim out of the solve-time scratch.
            @test ffs.mpert == ffs.mhigh - ffs.mlow + 1
            @test ffs.npert == ffs.nhigh - ffs.nlow + 1
            @test ffs.numpert_total == ffs.mpert * ffs.npert
            @test 0 < ffs.psilim <= 1
            @test !isempty(ffs.surfaces)
            @test ffs.integrator === :forward

            # Each result prints a short summary, and the returned named tuple stays on one line.
            _check_main_display(ret)
            # A default surface has no mode numbers yet; displaying it must not throw.
            @test repr(FFS.SingType()) isa String
            foreach(_check_display, (ffs.solution, ffs.free_boundary, ffs.diagnostics, first(ffs.surfaces)))
        end
    end

    @testset "riccati run publishes Δ′, diagnostics and a ξ solution" begin
        mktempdir() do dir
            _stage_deck(dir, template; ffs_overrides=Dict{String,Any}("integrator" => "Riccati"))
            ret = GeneralizedPerturbedEquilibrium.main([dir])

            ffs = ret.ffs
            riccati_result[] = ffs
            @test ffs.integrator === :riccati
            @test ffs.solution !== nothing && ffs.solution.basis === :el_axis
            @test ffs.solution.step == length(ffs.solution.psi_store) == size(ffs.solution.du_store, 3)
            @test ffs.diagnostics !== nothing
            @test ffs.closure === :ideal
            @test iszero(ffs.bpen)

            @test ffs.delta_prime !== nothing
            @test size(ffs.delta_prime.matrix) == (length(ffs.surfaces), length(ffs.surfaces))
            @test size(ffs.delta_prime.raw) == (2 * length(ffs.surfaces), 2 * length(ffs.surfaces))
            # Riccati persists only the raw D′ and recovers the parity blocks on demand.
            @test ffs.delta_prime.A === nothing
            @test ffs.delta_prime.B === nothing
            @test ffs.delta_prime.Gamma === nothing
            @test ffs.delta_prime.matrix ≈ FFS.pest3_decompose(ffs.delta_prime.raw).Δ
            @test ffs.free_boundary !== nothing

            foreach(_check_display, (ffs, ffs.delta_prime))
        end
    end

    @testset "require / require_solution gates" begin
        let ffs = riccati_result[]
            # `require` passes silently on a populated field and warns once on an absent one.
            @test @test_logs FFS.require(ffs, :free_boundary, "a calculation")
            @test !(@test_logs (:warn,) FFS.require(ffs, :galerkin, "a calculation"))

            # `require_solution` is the ξ-specific presence gate.
            @test @test_logs FFS.require_solution(ffs, "a calculation")
        end
    end

    @testset "PerturbedEquilibrium warn-skips on a riccati result" begin
        mktempdir() do dir
            _stage_deck(dir, joinpath(@__DIR__, "test_data", "regression_tj_ideal_example");
                ffs_overrides=Dict{String,Any}("integrator" => "Riccati"),
                extra_sections=Dict{String,Any}(
                    "ForcingTerms" => Dict{String,Any}(
                        "forcing_data_file" => "forcing.dat",
                        "forcing_data_format" => "ascii"),
                    "PerturbedEquilibrium" => Dict{String,Any}(
                        "compute_singular_coupling" => true)))
            cp(joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat"),
                joinpath(dir, "forcing.dat"))

            local ret
            @test_logs (:warn,) match_mode = :any (ret = GeneralizedPerturbedEquilibrium.main([dir]))
            # The stage runs to completion; both sub-calculations are simply not populated.
            @test ret.pe !== nothing
            @test isempty(ret.pe.response.permeability)
            @test isempty(ret.pe.response.C_delta_prime)
            @test ret.ffs.free_boundary !== nothing && ret.ffs.solution !== nothing
            @test ret.resp.compute_singular_coupling
            for result in (ret.resp, ret.pe)
                plain = _check_display(result)
                @test occursin("a Riccati result is not accepted yet", plain)
                @test !occursin("needs a free-boundary result", plain)
                @test !occursin("singular coupling off", plain)
                @test !occursin(" 0 J", plain)
            end
        end
    end

    @testset "display distinguishes disabled coupling from no resonances" begin
        PE = GeneralizedPerturbedEquilibrium.PerturbedEquilibrium
        ffs = forward_result[]
        for enabled in (false, true)
            resp = PlasmaResponse(; ffs, compute_singular_coupling=enabled,
                permeability_flux=zeros(ComplexF64, ffs.numpert_total, ffs.numpert_total))
            pe = PE.PerturbedEquilibriumState(; response=resp)
            expected = enabled ? "none (no resonant surfaces)" : "not computed (singular coupling off)"
            for result in (resp, pe)
                @test occursin(expected, _check_display(result))
            end
        end
    end

    # Standalone Galerkin with the RPEC inner-layer match: the matched outer solution becomes
    # the result's ξ solution, and the closure records whether an inner layer was matched in.
    @testset "matched Galerkin publishes a gal-native solution" begin
        for (deck, ideal) in (("LAR_ideal_match_test", true), ("LAR_resistive_match_test", false))
            @testset "$deck" begin
                mktempdir() do dir
                    _stage_deck(dir, joinpath(@__DIR__, "..", "examples", deck))
                    ret = GeneralizedPerturbedEquilibrium.main([dir])
                    ffs = ret.ffs

                    @test ffs.integrator === :galerkin
                    @test ffs.galerkin !== nothing
                    @test ffs.match !== nothing

                    sol = ffs.solution
                    @test sol isa FFS.SolutionProfiles
                    @test sol.basis === :unit_edge
                    @test ffs.basis !== nothing && sol.psi_store == ffs.basis.psi[.!ffs.basis.issing]
                    @test sol.step == length(sol.psi_store) == size(sol.u_store, 4)
                    @test !iszero(sol.du_store)      # analytic galerkin Ξ′
                    @test !iszero(sol.xi_s_store)

                    # Galerkin runs no Euler-Lagrange sweep and computes no free-boundary energies.
                    @test ffs.diagnostics === nothing
                    @test ffs.free_boundary === nothing
                    @test ffs.wp === nothing

                    # Galerkin publishes its Δ′ through the same unified field the Riccati BVP
                    # uses, in the same PEST-3 convention and the same shared layout.
                    dp = ffs.delta_prime
                    @test dp !== nothing
                    msing = ffs.galerkin.msing
                    @test size(dp.matrix) == (msing, msing)
                    @test size(dp.raw) == (2msing, 2msing)
                    @test dp.matrix ≈ FFS.pest3_decompose(dp.raw).Δ

                    # Unlike Riccati, the Galerkin solve persists the remaining parity blocks.
                    for (blk, ref) in ((dp.A, :A), (dp.B, :B), (dp.Gamma, :Γ))
                        @test blk !== nothing
                        @test size(blk) == (msing, msing)
                        @test blk ≈ getfield(FFS.pest3_decompose(dp.raw), ref)
                    end

                    # The rpec coil block is normalized to the Riccati orientation at pack time.
                    @test size(dp.coil) == (2msing, ffs.numpert_total)
                    @test !iszero(dp.coil)

                    _check_main_display(ret)
                    foreach(_check_display, (ffs, ffs.galerkin, ffs.solution))

                    # The ideal-flag match skips the inner layer, so its basis is ideal-closed.
                    if ideal
                        @test ffs.closure === :ideal
                        @test iszero(ffs.bpen)
                    else
                        @test ffs.closure === :matched
                        @test ffs.bpen == ffs.match.bpen
                        @test !iszero(ffs.bpen)
                        # The ideal δW does not describe the matched plasma.
                        @test ffs.wp === nothing && ffs.free_boundary === nothing
                    end

                    # The closed profiles land in the shared Solutions layout: same names and
                    # (mode, solution, psi) axis order as ForwardIntegration, on the gal grid.
                    gal = "ForceFreeStates/Solutions/GalerkinIntegration"
                    matched = "ForceFreeStates/Solutions/Match"
                    HDF5.h5open(GeneralizedPerturbedEquilibrium.run_settings(TOML.parsefile(joinpath(dir, "gpec.toml")), dir).output_file, "r") do f
                        @test ffs.galerkin.solver in ("cholesky", "LU")
                        @test read(f["$gal/solver"]) == ffs.galerkin.solver
                        @test haskey(attrs(f["$gal/solver"]), "long_name")
                        @test read(f["$matched/psi"]) == sol.psi_store
                        @test read(f["$matched/xi_psi"]) == sol.u_store[:, :, 1, :]
                        @test read(f["$matched/dxi_psidpsi"]) == sol.du_store
                        @test read(f["$matched/xi_s"]) == sol.xi_s_store
                        @test isempty(_collect_metadata_violations(f["ForceFreeStates/Solutions/Match"]))
                        @test !haskey(f, "$gal/psi")
                        # Matching diagnostics sit with the other per-surface results, and the
                        # raw outer basis is debug-gated off by default.
                        @test haskey(f, "SingularSurfaces/Match/cout")
                        @test !haskey(f, "$gal/Match")
                        # Match/ is self-describing: rows follow SingularSurfaces/rational_psi, and it names the model that ran.
                        mg = f["SingularSurfaces/Match"]
                        @test size(read(mg["bpen"]), 1) == length(read(f["SingularSurfaces/rational_psi"]))
                        @test read(mg["reconnected_flux"]) == ffs.match.reconnected_flux
                        @test attrs(mg)["inner_model"] == GeneralizedPerturbedEquilibrium.InnerLayer.model_name(ffs.match.model)
                        @test isempty(_collect_metadata_violations(mg))
                        @test !haskey(f, "$gal/Basis")
                        @test !haskey(f, "$gal/Solution")
                    end
                end
            end
        end
    end
    @testset "Galerkin basis_output dumps the raw outer basis" begin
        mktempdir() do dir
            _stage_deck(dir, joinpath(@__DIR__, "..", "examples", "LAR_ideal_match_test");
                extra_sections=Dict{String,Any}("Galerkin" => Dict{String,Any}("basis_output" => true)))
            ffs = GeneralizedPerturbedEquilibrium.main([dir]).ffs
            gal = "ForceFreeStates/Solutions/GalerkinIntegration"
            HDF5.h5open(GeneralizedPerturbedEquilibrium.run_settings(TOML.parsefile(joinpath(dir, "gpec.toml")), dir).output_file, "r") do f
                @test haskey(f, "$gal/Basis/xi_psi")
                basis = read(f["$gal/Basis/xi_psi"])
                # (mode, solution, psi) on the FULL gal grid, on-surface nodes included; the
                # columns are the 2·msing resonant basis solutions plus the coil-drive columns.
                @test size(basis, 2) == 2 * ffs.galerkin.msing + ffs.numpert_total
                @test size(basis, 3) == length(read(f["$gal/Basis/psi"]))
            end
        end
    end

    @testset "fixed-boundary run still publishes the plasma energy matrix" begin
        mktempdir() do dir
            _stage_deck(dir, template; ffs_overrides=Dict{String,Any}("vac_flag" => false))
            ffs = GeneralizedPerturbedEquilibrium.main([dir]).ffs

            # No vacuum stage, so no free-boundary product — but W_p needs only the edge state.
            @test ffs.free_boundary === nothing
            @test ffs.wp !== nothing
            @test size(ffs.wp) == (ffs.numpert_total, ffs.numpert_total)
            @test all(isfinite, ffs.wp)
            resp = PlasmaResponse(; ffs)
            pe = GeneralizedPerturbedEquilibrium.PerturbedEquilibrium.PerturbedEquilibriumState(; response=resp)
            for result in (resp, pe)
                @test occursin("needs a free-boundary result", _check_display(result))
            end
        end
    end

    @testset "free-boundary run aliases free_run's W_p" begin
        let ffs = forward_result[]
            @test ffs.free_boundary !== nothing
            @test ffs.wp === ffs.free_boundary.wp
        end
    end

    @testset "auto-grid solve attaches reformed equilibrium to result.problem" begin
        GPEC = GeneralizedPerturbedEquilibrium
        inputs = TOML.parsefile(joinpath(template, "gpec.toml"))
        inputs["Equilibrium"]["grid_type"] = "auto"
        inputs["Equilibrium"]["mpsi"] = 0
        inputs["Equilibrium"]["psi_accuracy"] = 0.01
        eq_cfg = GPEC.equilibrium_config(inputs, template)
        sol_cfg = GPEC.analytic_config(inputs)
        eq_pass1 = PlasmaEquilibrium(eq_cfg, sol_cfg)
        ffs_kw = GPEC.force_balance_keywords(inputs, template)
        alg = GPEC.force_balance_algorithm(inputs)

        prob = ForceBalanceProblem(eq_pass1; ffs_kw...)
        ffs_auto = solve(prob, alg)
        @test ffs_auto.equil !== eq_pass1
        @test ffs_auto.problem.equil === ffs_auto.equil
        @test ffs_auto.problem.equil !== eq_pass1
        @test ffs_auto.problem.wall === prob.wall
        @test ffs_auto.problem.ctrl_kwargs == prob.ctrl_kwargs

        # Fixed-grid solve does not re-form the equilibrium and retains the original problem object.
        inputs_fixed = TOML.parsefile(joinpath(template, "gpec.toml"))
        eq_fixed = PlasmaEquilibrium(GPEC.equilibrium_config(inputs_fixed, template), GPEC.analytic_config(inputs_fixed))
        prob_fixed = ForceBalanceProblem(eq_fixed; GPEC.force_balance_keywords(inputs_fixed, template)...)
        ffs_fixed = solve(prob_fixed, GPEC.force_balance_algorithm(inputs_fixed))
        @test ffs_fixed.equil === eq_fixed
        @test ffs_fixed.problem === prob_fixed
    end

    @testset "atomic single-handle HDF5 output in main_from_inputs" begin
        GPEC = GeneralizedPerturbedEquilibrium

        @testset "directory destinations and failed renames preserve existing data" begin
            mktempdir() do dir
                _stage_deck(dir, template; extra_sections=Dict("Run" => Dict("output_file" => "results")))
                destination = mkdir(joinpath(dir, "results"))
                marker = joinpath(destination, "marker")
                write(marker, "preserve me")
                @test_throws ArgumentError GPEC.main([dir])
                @test read(marker, String) == "preserve me"
                @test isempty(filter(f -> occursin(".tmp.", f), readdir(dir)))

                # A directory could appear after validation, while the calculation is running.
                staged = joinpath(dir, "staged")
                write(staged, "new output")
                @test_throws Base.IOError GPEC._publish_file(staged, destination)
                @test read(marker, String) == "preserve me"
                @test_throws Base.IOError GPEC._publish_file(joinpath(dir, "missing"), marker)
                @test read(marker, String) == "preserve me"
                GPEC._publish_file(staged, marker)
                @test read(marker, String) == "new output"
                @test !ispath(staged)
            end
        end

        @testset "ffs === nothing writes no file and preserves existing output" begin
            mktempdir() do dir
                inputs = TOML.parsefile(joinpath(template, "gpec.toml"))
                for sec in ("ForceFreeStates", "Wall", "LocalStability", "Ballooning", "Forward")
                    delete!(inputs, sec)
                end
                open(io -> TOML.print(io, inputs), joinpath(dir, "gpec.toml"), "w")

                out_path = joinpath(dir, "gpec.h5")
                ret = GPEC.main([dir])
                @test ret.equil !== nothing
                @test ret.ffs === nothing
                @test !isfile(out_path)
                @test isempty(filter(f -> occursin(".tmp.", f), readdir(dir)))

                # Pre-existing output_file must remain untouched when no force-balance solve runs.
                sentinel = "PRIOR_EQUIL_ONLY_SENTINEL"
                write(out_path, sentinel)
                ret2 = GPEC.main([dir])
                @test ret2.ffs === nothing
                @test read(out_path, String) == sentinel
                @test isempty(filter(f -> occursin(".tmp.", f), readdir(dir)))
            end
        end

        @testset "mid-pipeline exception leaves prior output_file intact and cleans temp file" begin
            mktempdir() do dir
                _stage_deck(dir, joinpath(@__DIR__, "test_data", "regression_tj_ideal_example");
                    extra_sections=Dict{String,Any}(
                        "ForcingTerms" => Dict{String,Any}(
                            "forcing_data_file" => "missing_forcing.dat",
                            "forcing_data_format" => "ascii"),
                        "PerturbedEquilibrium" => Dict{String,Any}(
                            "compute_singular_coupling" => false)))
                out_path = joinpath(dir, "gpec.h5")
                sentinel = "PRIOR_GPEC_H5_SENTINEL_BYTES"
                write(out_path, sentinel)

                logger = Test.TestLogger()
                caught_err = nothing
                Logging.with_logger(logger) do
                    try
                        GPEC.main([dir])
                    catch err
                        caught_err = err
                    end
                end
                @test caught_err !== nothing
                @test isfile(out_path)
                @test read(out_path, String) == sentinel
                @test isempty(filter(f -> occursin(".tmp.", f), readdir(dir)))
                @test !any(rec -> occursin("Results written to", string(rec.message)), logger.logs)
            end
        end

        @testset "normal multi-stage run publishes complete HDF5 schema atomically" begin
            mktempdir() do dir
                _stage_deck(dir, joinpath(@__DIR__, "test_data", "regression_tj_ideal_example");
                    extra_sections=Dict{String,Any}(
                        "ForcingTerms" => Dict{String,Any}(
                            "forcing_data_file" => "forcing.dat",
                            "forcing_data_format" => "ascii"),
                        "PerturbedEquilibrium" => Dict{String,Any}(
                            "compute_singular_coupling" => true)))
                cp(joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat"),
                    joinpath(dir, "forcing.dat"))

                out_path = joinpath(dir, "gpec.h5")
                write(out_path, "old output")
                logger = Test.TestLogger()
                ret = Logging.with_logger(logger) do
                    GPEC.main([dir])
                end
                @test isfile(out_path)
                @test isempty(filter(f -> occursin(".tmp.", f), readdir(dir)))
                @test any(rec -> occursin("Results written to", string(rec.message)), logger.logs)

                HDF5.h5open(out_path, "r") do f
                    @test haskey(f, "Equilibrium")
                    @test haskey(f, "ForceFreeStates/FreeBoundaryStability/eigenmode_energies")
                    @test haskey(f, "PerturbedEquilibrium/forcing_b")
                    @test haskey(f, "PerturbedEquilibrium/response_b")
                    @test read(f["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"]) == ret.ffs.free_boundary.et
                    @test read(f["PerturbedEquilibrium/forcing_b"]) == ret.pe.forcing_b
                    @test read(f["PerturbedEquilibrium/response_b"]) == ret.pe.response_b
                    for stage in ("equilibrium", "force_free_states", "local_stability", "perturbed_equilibrium", "total")
                        @test haskey(f, "Info/Runtimes/$stage")
                        @test isfinite(read(f["Info/Runtimes/$stage"]))
                    end
                    @test isempty(_collect_metadata_violations(f["Info/Runtimes"]))
                end

                # String-path overload of _write_runtimes! continues to update an existing file.
                GPEC._write_runtimes!(out_path, ["equilibrium" => 0.25, "total" => 0.5])
                HDF5.h5open(out_path, "r") do f
                    @test read(f["Info/Runtimes/equilibrium"]) == 0.25
                    @test read(f["Info/Runtimes/total"]) == 0.5
                    @test !haskey(f, "Info/Runtimes/perturbed_equilibrium")
                    @test isempty(_collect_metadata_violations(f["Info/Runtimes"]))
                end
            end
        end
    end

    @testset "internal slimming kwargs preserve types, scalar parity, and downstream gating" begin
        GPEC = GeneralizedPerturbedEquilibrium

        # Forward solve: slimming skips solution materialization and spline retention while keeping
        # concrete ForceFreeStatesResult{...,MatrixSplines} types and exact scalar energies.
        inputs = TOML.parsefile(joinpath(template, "gpec.toml"))
        eq = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(inputs, template), GPEC.analytic_config(inputs))
        prob = ForceBalanceProblem(eq; GPEC.force_balance_keywords(inputs, template)...)
        alg_fwd = GPEC.force_balance_algorithm(inputs)

        full_fwd = solve(prob, alg_fwd; verbose=false)
        slim_fwd = solve(prob, alg_fwd; verbose=false, _store_solution=false, _retain_mats=false)
        @test full_fwd.solution !== nothing
        @test slim_fwd isa FFS.ForceFreeStatesResult
        @test typeof(slim_fwd) === typeof(full_fwd)
        @test slim_fwd.mats isa FFS.MatrixSplines
        @test slim_fwd.solution === nothing
        @test slim_fwd.free_boundary.et == full_fwd.free_boundary.et
        @test slim_fwd.wp == full_fwd.wp
        @test slim_fwd.diagnostics.nzero == full_fwd.diagnostics.nzero

        # Riccati solve: slimming skips solution & outer_solution_basis while keeping exact Δ′ and energies.
        ric_inputs = deepcopy(inputs)
        ric_inputs["ForceFreeStates"]["integrator"] = "Riccati"
        ric_inputs["Riccati"] = delete!(pop!(ric_inputs, "Forward"), "renorm_threshold")
        alg_ric = GPEC.force_balance_algorithm(ric_inputs)
        full_ric = solve(prob, alg_ric; verbose=false)
        slim_ric = solve(prob, alg_ric; verbose=false, _store_solution=false, _retain_mats=false)
        @test full_ric.solution !== nothing && full_ric.basis !== nothing
        @test typeof(slim_ric) === typeof(full_ric)
        @test slim_ric.solution === nothing && slim_ric.basis === nothing
        @test slim_ric.free_boundary.et == full_ric.free_boundary.et
        @test slim_ric.delta_prime.matrix == full_ric.delta_prime.matrix

        # main_from_inputs gating: slimming applies ONLY when write_output=false and no downstream stage runs.
        mktempdir() do dir
            _stage_deck(dir, template)
            inp_plain, eq_plain, add_plain = GPEC.build_inputs_from_toml(dir)
            ret_slim = GPEC.main_from_inputs(inp_plain, eq_plain, add_plain, dir, "test";
                write_output=false, _store_solution=false, _retain_mats=false)
            @test ret_slim.ffs.solution === nothing
            @test ret_slim.ffs.free_boundary.et == full_fwd.free_boundary.et

            # write_output=true overrides slimming so HDF5 writers always receive complete state.
            ret_out = GPEC.main_from_inputs(inp_plain, eq_plain, add_plain, dir, "test";
                write_output=true, _store_solution=false, _retain_mats=false)
            @test ret_out.ffs.solution !== nothing
            @test !iszero(ret_out.ffs.solution.du_store)
        end

        # Downstream [PerturbedEquilibrium] forces full solution + mats even when write_output=false
        # and slimming kwargs are passed.
        mktempdir() do dir
            _stage_deck(dir, joinpath(@__DIR__, "test_data", "regression_tj_ideal_example");
                extra_sections=Dict{String,Any}(
                    "ForcingTerms" => Dict{String,Any}(
                        "forcing_data_file" => "forcing.dat",
                        "forcing_data_format" => "ascii"),
                    "PerturbedEquilibrium" => Dict{String,Any}(
                        "compute_singular_coupling" => true)))
            cp(joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat"),
                joinpath(dir, "forcing.dat"))
            inp_pe, eq_pe, add_pe = GPEC.build_inputs_from_toml(dir)
            deck_pe = GPEC.parse_deck(inp_pe, dir)
            @test GPEC._deck_requires_ffs_state(deck_pe, false)
            ret_pe = GPEC.main_from_inputs(inp_pe, eq_pe, add_pe, dir, "test";
                write_output=false, _store_solution=false, _retain_mats=false)
            @test ret_pe.ffs.solution !== nothing
            @test ret_pe.pe !== nothing
            @test !isempty(ret_pe.pe.response.permeability)
            @test !isempty(ret_pe.pe.resonant_area_weighted_field)
        end

        # Downstream [Match] also forces full solution + mats when write_output=false.
        mktempdir() do dir
            _stage_deck(dir, joinpath(@__DIR__, "..", "examples", "LAR_ideal_match_test"))
            inp_match, eq_match, add_match = GPEC.build_inputs_from_toml(dir)
            deck_match = GPEC.parse_deck(inp_match, dir)
            @test GPEC._deck_requires_ffs_state(deck_match, false)
            ret_match = GPEC.main_from_inputs(inp_match, eq_match, add_match, dir, "test";
                write_output=false, _store_solution=false, _retain_mats=false)
            @test ret_match.match !== nothing
            @test ret_match.ffs.solution !== nothing
        end

        # Unit check for every downstream stage flag in _deck_requires_ffs_state.
        plain_deck = GPEC.parse_deck(inputs, template)
        @test !GPEC._deck_requires_ffs_state(plain_deck, false)
        @test GPEC._deck_requires_ffs_state(plain_deck, true)
        for field in (:match, :perturbed_equilibrium, :kinetic_forces, :error_fields, :tearing)
            fake_deck = merge(
                (; match=nothing, perturbed_equilibrium=nothing, kinetic_forces=nothing,
                    error_fields=nothing, tearing=nothing),
                NamedTuple{(field,)}((:present,))
            )
            @test GPEC._deck_requires_ffs_state(fake_deck, false)
        end
    end
end
