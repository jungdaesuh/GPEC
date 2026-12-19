using Statistics
using TOML

const _HAS_ODE_ROSENBROCK_EQUIL = Base.find_package("OrdinaryDiffEqRosenbrock") !== nothing
if _HAS_ODE_ROSENBROCK_EQUIL
    import OrdinaryDiffEqRosenbrock
end

@testset "Equilibrium Unit Tests" begin

    # --- Directory Configuration ---
    # Define the data directory for easy maintenance
    data_dir = joinpath(@__DIR__, "test_data", "CHEASE_test_data")

    @testset "Load EFIT Data" begin
        efit_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994
        )
        # A healthy g-file takes the plain Newton path to the magnetic axis, without the bisection restart.
        logger = Test.TestLogger(; min_level=Base.CoreLogging.Warn)
        global plasma_eq_efit = Base.CoreLogging.with_logger(logger) do
            GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(efit_config)
        end
        @test !any(occursin("bisection", log.message) for log in logger.logs)

        @test plasma_eq_efit isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
        @test 6.5 < plasma_eq_efit.ro < 7.5 # Physical sanity check
    end

    @testset "Single-precision g-file FPOL is detected" begin
        single_precision = GeneralizedPerturbedEquilibrium.Equilibrium.gfile_fpol_single_precision
        @test single_precision(joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk"))
        @test !single_precision(joinpath(@__DIR__, "test_data", "TokaMaker_ifile", "g65.geqdsk"))
        @test !single_precision(joinpath(data_dir, "EQDSK_COCOS_02"))
    end

    @testset "Load EFIT Data (arclength)" begin
        arclength_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit_arclength",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994
        )
        global plasma_eq_arclength = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(arclength_config)

        @test plasma_eq_arclength isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
        @test 6.5 < plasma_eq_arclength.ro < 7.5

        # Magnetic axis should agree with the standard efit solver within 1 mm
        @test isapprox(plasma_eq_arclength.ro, plasma_eq_efit.ro, atol=1e-3)
        @test isapprox(plasma_eq_arclength.zo, plasma_eq_efit.zo, atol=1e-3)

        # B field must be finite and positive
        B_nodes = plasma_eq_arclength.eqfun_B.nodal_derivs.partials[1, :, :]
        @test all(isfinite, B_nodes)
        @test all(>(0), B_nodes)
    end

    @testset "Load EFIT Data (by_inversion)" begin
        inversion_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit_by_inversion",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994
        )
        global plasma_eq_inversion = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(inversion_config)

        @test plasma_eq_inversion isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
        @test 6.5 < plasma_eq_inversion.ro < 7.5

        # Magnetic axis should agree with the standard efit solver within 1 mm
        @test isapprox(plasma_eq_inversion.ro, plasma_eq_efit.ro, atol=1e-3)
        @test isapprox(plasma_eq_inversion.zo, plasma_eq_efit.zo, atol=1e-3)

        # B field must be finite and positive
        B_nodes = plasma_eq_inversion.eqfun_B.nodal_derivs.partials[1, :, :]
        @test all(isfinite, B_nodes)
        @test all(>(0), B_nodes)
    end

    @testset "DirectByInversion near-axis zoom" begin
        # psilow below the zoom threshold exercises the dedicated axis-centered zoom grid
        # (n_near_axis_fill > 0), including the β_r/β_z grid-sizing branch. A coarser global
        # grid than the default resolution_factor=4 keeps psilow inside that threshold.
        zoom_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit_by_inversion",
            jac_type="boozer",
            grid_type="core_edge_packed",
            mpsi=32,
            mtheta=64,
            psilow=1e-4,
            psihigh=0.99
        )
        zoom_input = GeneralizedPerturbedEquilibrium.Equilibrium.run_input(zoom_config, nothing)
        logger = Test.TestLogger(; min_level=Base.CoreLogging.Info)
        eq_zoom = Base.CoreLogging.with_logger(logger) do
            GeneralizedPerturbedEquilibrium.Equilibrium.equilibrium_solver_by_inversion(
                zoom_input; resolution_factor=0.5)
        end
        @test any(log -> log.message isa AbstractString && occursin("zoomed core grid", log.message), logger.logs)
        @test any(log -> log.message isa AbstractString && occursin("by zoomed core grid", log.message), logger.logs)
        @test eq_zoom isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
        @test isapprox(eq_zoom.ro, plasma_eq_efit.ro, atol=1e-3)
        @test isapprox(eq_zoom.zo, plasma_eq_efit.zo, atol=1e-3)
        @test all(isfinite, eq_zoom.profiles.q_spline.y)
        @test all(isfinite, eq_zoom.profiles.F_spline.y)
        @test all(isfinite, eq_zoom.profiles.P_spline.y)
        @test all(isfinite, eq_zoom.rzphi_rsquared.nodal_derivs.partials)
        @test all(isfinite, eq_zoom.rzphi_offset.nodal_derivs.partials)
        @test all(isfinite, eq_zoom.rzphi_jac.nodal_derivs.partials)
        B_nodes_zoom = eq_zoom.eqfun_B.nodal_derivs.partials[1, :, :]
        @test all(isfinite, B_nodes_zoom)
        @test all(>(0), B_nodes_zoom)
    end

    @testset "Round-trip check sees inter-knot ringing" begin
        flagged(k, m) = GeneralizedPerturbedEquilibrium.Equilibrium._roundtrip_verdict(k, m) !== :ok
        @test !flagged(4.10e-6, 5.02e-6) && !flagged(3.57e-6, 4.19e-6)  # clean psihigh 0.995, 0.999
        @test flagged(1.14e-5, 1.29e-3)    # 0.9999 ringing: under the tolerance, only the ratio catches it
        @test !flagged(1.61e-4, 1.58e-4)   # smooth but coarse: ratio ~1, must not be called ringing
    end

    @testset "Resolved psihigh" begin
        # The config holds the user's request and is never written to; the value the
        # equilibrium is actually formed on rides on params.psihigh_resolved.
        for eq in (plasma_eq_efit, plasma_eq_arclength, plasma_eq_inversion)
            @test eq.params.psihigh_resolved == eq.rzphi_xs[end]
            @test eq.params.psihigh_resolved <= eq.config.psihigh
        end
        # 0.994 sits inside the closed-flux region, so nothing is clamped
        @test plasma_eq_efit.params.psihigh_resolved == 0.994

        # Requesting the separatrix itself must leave the request intact on the config
        edge_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=1.0
        )
        plasma_eq_edge = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(edge_config)
        @test edge_config.psihigh == 1.0
        @test plasma_eq_edge.params.psihigh_resolved <= 1.0
        @test plasma_eq_edge.params.psihigh_resolved == plasma_eq_edge.rzphi_xs[end]
    end

    @testset "newq0 q-profile revision" begin
        # newq0 is a target q(0), not an index: non-integer requests must survive the config,
        # and q is positive, so a negative target is rejected.
        newq0_config(newq0) = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit",
            jac_type="boozer",
            grid_type="core_edge_packed",
            mpsi=32,
            psilow=0.01,
            psihigh=0.994,
            newq0=newq0
        )

        @test_throws ErrorException newq0_config(-1)

        # A non-integer target used to throw InexactError at construction (newq0 was ::Int)
        target_config = newq0_config(1.05)
        @test target_config.newq0 == 1.05
        eq_target = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(target_config)
        @test all(isfinite, eq_target.profiles.q_spline.y)
        # Extrapolated q(0) meets the target; not exact because ffac uses the first node's F
        # rather than the extrapolated axis value.
        xs = eq_target.profiles.xs
        q_axis = eq_target.profiles.q_spline.y[1] - eq_target.profiles.q_deriv(xs[1]; hint=Ref(1)) * xs[1]
        @test isapprox(q_axis, 1.05; rtol=0.02)

        # The inverse path rescales F to meet the target too.
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        eq_inv = Eq.PlasmaEquilibrium(
            Eq.EquilibriumConfig(; eq_type="chease_binary", eq_filename=joinpath(data_dir, "INP1_binary"),
                jac_type="boozer", mpsi=16, psilow=0.01, psihigh=0.99, r0_norm=6.8, b0_norm=7.4, newq0=1.5)
        )
        xs = eq_inv.profiles.xs
        @test isapprox(eq_inv.profiles.q_spline.y[1] - eq_inv.profiles.q_deriv(xs[1]; hint=Ref(1)) * xs[1], 1.5; rtol=0.02)
        # CHEASE supplies q directly, so a non-positive q stops the read.
        @test_throws r"GPEC requires q > 0" Eq._chease_q([1.2, -0.1], (; eq_filename="INP1"))
    end

    @testset "flux_surface_rtol must be positive and finite" begin
        for rtol in (0.0, -1e-8, NaN, Inf)
            @test_throws ErrorException GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(; flux_surface_rtol=rtol)
        end
        @test GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(; flux_surface_rtol=1e-8).flux_surface_rtol == 1e-8
    end

    @testset "an equilibrium ODE solve that stops early is an error" begin
        using OrdinaryDiffEqVerner
        check = GeneralizedPerturbedEquilibrium.Equilibrium.check_equil_solve
        prob = ODEProblem((u, p, t) -> u, 1.0, (0.0, 10.0))
        sol = solve(prob, Vern9())
        @test check(sol, "test") === sol
        stopped = @test_logs (:warn, r"maxiters") match_mode = :any solve(prob, Vern9(); maxiters=1)
        @test_throws r"stopped early at t = .* with retcode MaxIters" check(stopped, "test")
        terminated = solve(prob, Vern9(); callback=ContinuousCallback((u, t, integrator) -> t - 0.5, terminate!))
        @test check(terminated, "test") === terminated
        # Only Success and Terminated count as finished; other "successful" codes are nonlinear-solver exits.
        stalled = OrdinaryDiffEqVerner.SciMLBase.solution_new_retcode(sol, ReturnCode.StalledSuccess)
        @test_throws r"retcode StalledSuccess" check(stalled, "test")

        # A trial shaping solve that stops early must come out of the ν root-find, not become its ν = qa/qc fallback.
        Equil = GeneralizedPerturbedEquilibrium.Equilibrium
        tj = Equil.TJAnalyticConfig(; r0=4.0, a=1.0, q0=1.5, qa=3.6, p0=0.001, pressure_peaking=2.0, B0=12.0, ma=64, mtheta=64)
        @test_throws r"stopped early at t = .* with retcode DtNaN" Equil.tj_analytic_find_nu(Equil.TJAnalyticShapeParams(tj), tj.qa; abstol=NaN)
    end

    @testset "Deprecated TOML keys stop the run" begin
        # A listed key no longer exists, so the run stops and names it instead of ignoring it.
        GPEC = GeneralizedPerturbedEquilibrium
        @test_throws r"\[ForceFreeStates\] sets `reform_eq_with_psilim`" GPEC._stop_on_deprecated_keys(
            Dict{String,Any}("reform_eq_with_psilim" => false, "nn_low" => 1), GPEC._DEPRECATED_FFS_KEYS, "ForceFreeStates")
        @test_throws r"`moment`, `save_records`, which are no longer keys" GPEC._stop_on_deprecated_keys(
            Dict{String,Any}("moment" => "pressure", "save_records" => false, "fgar_flag" => true), GPEC._DEPRECATED_KF_KEYS, "KineticForces")
        @test_throws r"\[PerturbedEquilibrium\] sets `fixed_boundary`, which is no longer a key" GPEC._stop_on_deprecated_keys(
            Dict{String,Any}("fixed_boundary" => false, "compute_singular_coupling" => false), GPEC._DEPRECATED_PE_KEYS, "PerturbedEquilibrium")
        @test GPEC._stop_on_deprecated_keys(Dict{String,Any}("nn_low" => 1), GPEC._DEPRECATED_FFS_KEYS, "ForceFreeStates") === nothing
        # The stop runs through main, before any equilibrium work.
        mktempdir() do deck_dir
            template_dir = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
            foreach(name -> cp(joinpath(template_dir, name), joinpath(deck_dir, name)), readdir(template_dir))
            inputs = TOML.parsefile(joinpath(deck_dir, "gpec.toml"))
            inputs["KineticForces"] = Dict{String,Any}("moment" => 1)
            open(io -> TOML.print(io, inputs), joinpath(deck_dir, "gpec.toml"), "w")
            @test_throws r"\[KineticForces\] sets `moment`, which is no longer a key; remove from gpec.toml" GPEC.main([deck_dir])
        end
        # A listed deck key must not still be a control field, or listing it would stop runs that set a live key.
        @test !any(k -> hasfield(GPEC.ForceFreeStates.ForceFreeStatesControl, Symbol(k)), GPEC._DEPRECATED_FFS_KEYS)
        @test !any(k -> hasfield(GPEC.KineticForces.KineticForcesControl, Symbol(k)), GPEC._DEPRECATED_KF_KEYS)
        # The kinetic-profile file moved to [Equilibrium]; the stop names the new home instead of "remove".
        mktempdir() do deck_dir
            template_dir = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
            foreach(name -> cp(joinpath(template_dir, name), joinpath(deck_dir, name)), readdir(template_dir))
            inputs = TOML.parsefile(joinpath(deck_dir, "gpec.toml"))
            inputs["SLAYER"] = Dict{String,Any}("profile_file" => "kinetic.h5")
            open(io -> TOML.print(io, inputs), joinpath(deck_dir, "gpec.toml"), "w")
            @test_throws r"\[SLAYER\] sets keys that moved: `profile_file` \(name the kinetic-profile file once, as kinetic_file" GPEC.main([deck_dir])
            delete!(inputs, "SLAYER")
            inputs["KineticForces"] = Dict{String,Any}("kinetic_file" => "kinetic.dat")
            open(io -> TOML.print(io, inputs), joinpath(deck_dir, "gpec.toml"), "w")
            @test_throws r"\[KineticForces\] sets keys that moved: `kinetic_file` \(name the kinetic-profile file once" GPEC.main([deck_dir])
        end
        pe_keywords = union((Base.kwarg_decl(m) for f in (GPEC.plasma_response, GPEC.perturbed_equilibrium) for m in methods(f))...)
        @test !any(k -> Symbol(k) in pe_keywords, GPEC._DEPRECATED_PE_KEYS)
    end

    @testset "Deck sections parse into constructor keywords" begin
        GPEC = GeneralizedPerturbedEquilibrium
        template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
        deck = TOML.parsefile(joinpath(template, "gpec.toml"))
        with(f) = (d = deepcopy(deck); f(d); d)
        @test GPEC.parse_deck(deck, template).force_balance.algorithm isa Forward
        # Unknown keys and sections, keys that moved, and sections nothing reads all stop the run.
        @test_throws r"unknown key \"qlw\" in \[ForceFreeStates\]" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["qlw"] = 1.0), template)
        @test_throws r"unknown section \[Galerkn\]" GPEC.parse_deck(with(d -> d["Galerkn"] = Dict{String,Any}()), template)
        @test_throws r"`nn_low` \(set nn = n" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["nn_low"] = 1), template)
        @test_throws r"`gal_nx` \(moved to \[Galerkin\] as nx\)" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["gal_nx"] = 32), template)
        @test_throws r"\[DEBUG\] is retired" GPEC.parse_deck(with(d -> d["DEBUG"] = Dict{String,Any}()), template)
        @test_throws r"\[Riccati\] is set but \[ForceFreeStates\] integrator = \"Forward\"" GPEC.parse_deck(with(d -> d["Riccati"] = Dict{String,Any}()), template)
        @test_throws r"\[GGJ\] is set but neither" GPEC.parse_deck(with(d -> d["GGJ"] = Dict{String,Any}()), template)
        @test_throws r"consecutive" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["nn"] = [1, 3]), template)
        no_ffs = with(d -> foreach(k -> delete!(d, k), ("ForceFreeStates", "Wall", "Forward")))
        @test_throws r"\[LocalStability\] is set but there is no \[ForceFreeStates\]" GPEC.parse_deck(no_ffs, template)
        @test_throws r"\[ForcingTerms\] is set but there is no \[PerturbedEquilibrium\]" GPEC.parse_deck(with(d -> d["ForcingTerms"] = Dict{String,Any}()), template)
        @test_throws r"\[KineticForces\] is set but neither" GPEC.parse_deck(with(d -> d["KineticForces"] = Dict{String,Any}()), template)
        @test_throws r"set kinetic_file in \[Equilibrium\]" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["kinetic"] = "KineticForces"), template)
        # Values take their field types: an array becomes a range or a tuple, a string a Symbol.
        @test GPEC.parse_deck(with(d -> d["ForceFreeStates"]["nn"] = [1, 2]), template).force_balance.keywords[:nn] == 1:2
        tearing = GPEC.tearing_from_deck(
            Dict{String,Any}(
                "Tearing" => Dict{String,Any}("inner_model" => "SLAYER", "coupling_mode" => "coupled",
                    "search" => Dict{String,Any}("Q_re_range" => [-2, 2]), "CriticalResonantField" => Dict{String,Any}("n" => 500))
            )
        )
        @test tearing.problem[:coupling_mode] === :coupled
        @test tearing.config.Q_re_range === (-2.0, 2.0)
        @test tearing.problem[:critical_resonant_field].n == 500
        @test tearing.model isa SLAYERModel
        # The kinetic composition rides on [Equilibrium] and needs the kinetic file it describes.
        species = Dict{String,Any}("ion_species" => [Dict{String,Any}("z" => 1, "m" => 2, "fraction" => 1.0)], "impurity_charge" => 6)
        @test_throws r"set kinetic_file" GPEC.equilibrium_config(with(d -> merge!(d["Equilibrium"], species)), template)
        config = GPEC.equilibrium_config(with(d -> merge!(d["Equilibrium"], species, Dict{String,Any}("kinetic_file" => "k.h5"))), template)
        @test config.ion_species == [IonSpecies(; z=1, m=2, fraction=1.0)]
        @test GPEC.Equilibrium.kinetic_composition(config) == (; ion_species=config.ion_species, impurity_charge=6)
    end

    @testset "Inverse grid types (original, rho)" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        cfg(grid) = Eq.EquilibriumConfig(; eq_type="chease_binary", eq_filename=joinpath(data_dir, "INP1_binary"), jac_type="boozer",
            grid_type=grid, mpsi=16, psilow=0.01, psihigh=0.99, r0_norm=6.8, b0_norm=7.4)
        splines(eq) = (eq.rzphi_rsquared, eq.rzphi_offset, eq.rzphi_nu, eq.rzphi_jac, eq.eqfun_B, eq.eqfun_metric1, eq.eqfun_metric2)
        finite(eq) = all(isfinite, eq.profiles.dVdpsi_spline.y) && all(all(isfinite, s.nodal_derivs.partials) for s in splines(eq))

        # original: the file's own ψ nodes between psilow and psihigh, whatever mpsi
        eq_o = Eq.PlasmaEquilibrium(cfg("original"))
        xs_in = Eq.read_chease_binary(cfg("original")).rz_in_xs
        @test eq_o.rzphi_xs == [0.01; filter(x -> 0.01 < x < 0.99, xs_in); 0.99]
        @test finite(eq_o)

        # rho: starts at psilow (Fortran's rho starts at psihigh/(mpsi+1)²)
        eq_r = Eq.PlasmaEquilibrium(cfg("rho"))
        @test eq_r.rzphi_xs[[1, end]] ≈ [0.01, 0.99]
        @test finite(eq_r)
    end

    @testset "Load TokaMaker i-file" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        # One TokaMaker solve written by save_eqdsk (g65) and save_ifile (i33x65, real*8 and real*4)
        tk_dir = joinpath(@__DIR__, "test_data", "TokaMaker_ifile")
        cfg(type, file; kw...) = Eq.EquilibriumConfig(; eq_type=type, eq_filename=joinpath(tk_dir, file), jac_type="hamada",
            grid_type="core_edge_packed", mpsi=64, psilow=0.01, psihigh=0.99, kw...)
        eq_i = Eq.PlasmaEquilibrium(cfg("ifile", "i33x65.ifile"))
        eq_g = Eq.PlasmaEquilibrium(cfg("efit", "g65.geqdsk"))
        eq_s = Eq.PlasmaEquilibrium(cfg("ifile", "i33x65_single.ifile"))

        # Same equilibrium as the g-file of the same solve
        @test isapprox(eq_i.ro, eq_g.ro; atol=1e-4) && isapprox(eq_i.zo, eq_g.zo; atol=1e-4)
        @test isapprox(eq_i.psio, eq_g.psio; rtol=1e-6)
        @test all(isapprox(eq_i.profiles.q_spline(x), eq_g.profiles.q_spline(x); rtol=1e-3) for x in (0.2, 0.5, 0.8))

        # Grad-Shafranov residual on interior surfaces
        g = Eq.equilibrium_gse!(eq_i)
        @test median(vec(maximum(g.error; dims=2))[0.05 .< g.xs .< 0.7]) < 5e-4

        # A real*4 file reads to single-precision agreement
        @test isapprox(eq_s.psio, eq_i.psio; rtol=1e-6)
        @test all(isapprox(eq_s.profiles.q_spline(x), eq_i.profiles.q_spline(x); rtol=1e-6) for x in (0.2, 0.5, 0.8))
        @test maximum(abs.(eq_s.ingest.R_nodes .- eq_i.ingest.R_nodes)) < 1e-6

        # Re-forming from the captured ingest matches re-reading the file on the same nodes
        @test eq_i.ingest isa Eq.InverseIngest
        nodes = collect(range(0.01, 0.99; length=33))
        reformed = Eq.reform(eq_i, nodes)
        fresh = Eq.PlasmaEquilibrium(cfg("ifile", "i33x65.ifile"); override_psi_nodes=nodes)
        @test reformed.rzphi_xs == fresh.rzphi_xs == nodes
        @test map(reformed.profiles.q_spline, nodes) == map(fresh.profiles.q_spline, nodes)
        for pt in ((0.1, 0.0), (0.5, 0.3), (0.9, 0.7))
            @test reformed.rzphi_rsquared(pt) == fresh.rzphi_rsquared(pt)
            @test reformed.rzphi_jac(pt) == fresh.rzphi_jac(pt)
        end

        # The trailing FF′ and p′ records are ignored: a file without them reads the same
        table(file) = Eq.read_ifile(cfg("ifile", file)).ingest.sq_fs
        tabulated = table("i33x65.ifile")
        raw = read(joinpath(tk_dir, "i33x65.ifile"))
        mx = Int(reinterpret(Int32, raw[5:8])[1])
        stripped = joinpath(mktempdir(), "no_derivatives.ifile")
        write(stripped, raw[1:end-2*(8mx+8)])
        @test table(stripped) == tabulated

        # q is the field-line q of the file's geometry (Fortran inverse_run), not its tabulated q record
        qrec = 16 + 3 * (8mx + 8) + 4
        bumped = copy(raw)
        bumped[(qrec+1):(qrec+8mx)] = reinterpret(UInt8, 1.1 .* reinterpret(Float64, raw[(qrec+1):(qrec+8mx)]))
        bumped_file = joinpath(mktempdir(), "bumped_q.ifile")
        write(bumped_file, bumped)
        @test Eq.read_ifile(cfg("ifile", bumped_file)).ingest.sq_fs[:, 3] ≈ 1.1 .* tabulated[:, 3]
        @test Eq.PlasmaEquilibrium(cfg("ifile", bumped_file)).profiles.q_spline.y == eq_i.profiles.q_spline.y
    end

    @testset "TokaMaker i-file ψ bounds record" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        tk_dir = joinpath(@__DIR__, "test_data", "TokaMaker_ifile")
        cfg(file; kw...) = Eq.EquilibriumConfig(; eq_type="ifile", eq_filename=file, jac_type="hamada", grid_type="core_edge_packed", mpsi=32,
            psilow=0.01, psihigh=0.99, kw...)
        raw = read(joinpath(tk_dir, "i33x65.ifile"))  # carries the FF′ and p′ records
        mx = Int(reinterpret(Int32, raw[5:8])[1])
        psi = reinterpret(Float64, raw[21:(20+8mx)])
        stripped = raw[1:(end-2*(8mx+8))]
        record(v) = vcat(reinterpret(UInt8, [Int32(8length(v))]), reinterpret(UInt8, Float64.(v)), reinterpret(UInt8, [Int32(8length(v))]))
        dir = mktempdir()
        variant(name, bytes) = (path = joinpath(dir, name); write(path, bytes); path)
        ingest(path) = Eq.read_ifile(cfg(path)).ingest

        base_s = ingest(variant("s.ifile", stripped))

        # The true LCFS beyond the padded last surface: ψ_N shrinks by (1 - pad), psio grows by 1/(1 - pad).
        # The record is read both after r, z (sb) and after FF′, p′ (db).
        pad = 0.01
        bounds = [psi[1], psi[1] + (psi[end] - psi[1]) / (1 - pad)]
        sb = variant("sb.ifile", vcat(stripped, record(bounds)))
        db = variant("db.ifile", vcat(raw, record(bounds)))
        ing_sb = @test_logs (:info, r"ψ bounds") match_mode = :any ingest(sb)
        ing_db = ingest(db)
        for ing in (ing_sb, ing_db)
            @test ing.sq_xs ≈ base_s.sq_xs .* (1 - pad)
            @test ing.psio ≈ base_s.psio / (1 - pad)
        end
        @test ing_sb.sq_fs[:, 1:3] == ing_db.sq_fs[:, 1:3] == base_s.sq_fs[:, 1:3]

        # psihigh beyond the last surface is clamped to it; a rerun from the ingest keeps the normalisation
        eq = @test_logs (:warn, r"clamped") match_mode = :any Eq.PlasmaEquilibrium(cfg(db; psihigh=0.995))
        @test eq.params.psihigh_resolved == ing_db.sq_xs[end] ≈ eq.rzphi_xs[end]
        @test all(isfinite, eq.profiles.q_spline.y) && all(isfinite, eq.eqfun_B.nodal_derivs.partials)
        rerun = Eq.PlasmaEquilibrium(cfg(db; psihigh=0.995), Eq.build_inverse_from_ingest(cfg(db), eq.ingest))
        @test rerun.rzphi_xs == eq.rzphi_xs && rerun.psio == eq.psio
        @test rerun.profiles.q_spline.y == eq.profiles.q_spline.y
    end

    @testset "EFIT Method Consistency" begin
        # All three methods solve the same equilibrium — q-profiles should broadly agree.
        # Tolerance is 10% to allow for method-specific discretisation differences.
        q_efit = plasma_eq_efit.profiles.q_spline.y
        q_arclength = plasma_eq_arclength.profiles.q_spline.y
        q_inversion = plasma_eq_inversion.profiles.q_spline.y

        @test all(isfinite, q_arclength)
        @test all(>(0), q_arclength)
        @test all(isfinite, q_inversion)
        @test all(>(0), q_inversion)

        # Edge q values should agree to within 10%
        @test isapprox(q_arclength[end], q_efit[end], rtol=0.10)
        @test isapprox(q_inversion[end], q_efit[end], rtol=0.10)
    end

    @testset "Load CHEASE Binary" begin
        binary_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "INP1_binary"),
            eq_type="chease_binary",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994,
            r0_norm=6.8,
            b0_norm=7.4
        )
        global plasma_eq_binary = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(binary_config)

        @test plasma_eq_binary isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
    end

    @testset "Load CHEASE ASCII" begin
        ascii_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "INP1_ascii"),
            eq_type="chease_ascii",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994,
            r0_norm=6.8,
            b0_norm=7.4
        )
        global plasma_eq_ascii = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(ascii_config)

        @test plasma_eq_ascii isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
    end

    @testset "CHEASE Consistency (ASCII vs Binary)" begin
        # Both formats encode the same physical data; differences arise only from
        # floating-point text serialization in the ASCII format vs exact binary storage.
        # We use rtol=1e-6 throughout as a conservative lower bound on ASCII precision.
        rtol = 1e-6

        @testset "Magnetic axis" begin
            @test isapprox(plasma_eq_ascii.ro, plasma_eq_binary.ro; rtol)
            @test isapprox(plasma_eq_ascii.zo, plasma_eq_binary.zo; rtol)
            @test isapprox(plasma_eq_ascii.psio, plasma_eq_binary.psio; rtol)
        end

        @testset "Global parameters" begin
            @test isapprox(plasma_eq_ascii.params.q0, plasma_eq_binary.params.q0; rtol)
            @test isapprox(plasma_eq_ascii.params.qmin, plasma_eq_binary.params.qmin; rtol)
            @test isapprox(plasma_eq_ascii.params.qmax, plasma_eq_binary.params.qmax; rtol)
            @test isapprox(plasma_eq_ascii.params.qa, plasma_eq_binary.params.qa; rtol)
            @test isapprox(plasma_eq_ascii.params.bt0, plasma_eq_binary.params.bt0; rtol)
            @test isapprox(plasma_eq_ascii.params.crnt, plasma_eq_binary.params.crnt; rtol)
        end

        @testset "1D profiles" begin
            @test isapprox(plasma_eq_ascii.profiles.q_spline.y, plasma_eq_binary.profiles.q_spline.y; rtol)
            @test isapprox(plasma_eq_ascii.profiles.F_spline.y, plasma_eq_binary.profiles.F_spline.y; rtol)
            @test isapprox(plasma_eq_ascii.profiles.P_spline.y, plasma_eq_binary.profiles.P_spline.y; rtol)
            @test isapprox(plasma_eq_ascii.profiles.dVdpsi_spline.y, plasma_eq_binary.profiles.dVdpsi_spline.y; rtol)
        end

        @testset "Flux surface geometry" begin
            ascii_rfac2 = plasma_eq_ascii.rzphi_rsquared.nodal_derivs.partials[1, :, :]
            binary_rfac2 = plasma_eq_binary.rzphi_rsquared.nodal_derivs.partials[1, :, :]
            ascii_offset = plasma_eq_ascii.rzphi_offset.nodal_derivs.partials[1, :, :]
            binary_offset = plasma_eq_binary.rzphi_offset.nodal_derivs.partials[1, :, :]
            @test isapprox(ascii_rfac2, binary_rfac2; rtol)
            @test isapprox(ascii_offset, binary_offset; rtol)
        end
    end

    @testset "Data Source Comparison (EFIT vs CHEASE)" begin
        # Verify consistency between different code outputs (EFIT vs CHEASE)
        # Higher tolerance (0.05m) allowed for different physics kernels
        @test isapprox(plasma_eq_efit.ro, plasma_eq_ascii.ro, atol=0.05)
        @test isapprox(plasma_eq_efit.zo, plasma_eq_ascii.zo, atol=1e-3)
    end

    # These tests are specifically designed to catch the theta radians/turns unit bug:
    # if rz_in_ys is passed in radians instead of turns, deta is corrupted (subtracting
    # values up to 2π from values in [0,0.5]), causing physically impossible B fields
    # and wildly non-constant r² on what should be closed flux surfaces.
    @testset "CHEASE Physical Validation" begin
        b0_norm = 7.4  # CHEASE normalization field [T]

        B_nodes_binary = plasma_eq_binary.eqfun_B.nodal_derivs.partials[1, :, :]
        B_nodes_ascii = plasma_eq_ascii.eqfun_B.nodal_derivs.partials[1, :, :]

        # B field must be finite and positive everywhere
        @test all(isfinite, B_nodes_binary)
        @test all(isfinite, B_nodes_ascii)
        @test all(>(0), B_nodes_binary)
        @test all(>(0), B_nodes_ascii)

        # B field must be within a factor of 3 of the normalization field
        @test all(B_nodes_binary .> b0_norm / 3)
        @test all(B_nodes_binary .< b0_norm * 3)
        @test all(B_nodes_ascii .> b0_norm / 3)
        @test all(B_nodes_ascii .< b0_norm * 3)

        # q must be finite, positive, and in a physically reasonable range
        q_binary = plasma_eq_binary.profiles.q_spline.y
        q_ascii = plasma_eq_ascii.profiles.q_spline.y
        @test all(isfinite, q_binary)
        @test all(isfinite, q_ascii)
        @test all(>(0), q_binary)
        @test all(>(0), q_ascii)
        @test all(q_binary .< 20)
        @test all(q_ascii .< 20)
    end

    @testset "LAR Equilibrium" begin
        # Build a zeroth-order (no Shafranov shift) LAR equilibrium. With zeroth=true,
        # surfaces are exactly circular: (R - R0)² + Z² = r² for each flux surface.
        lar_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_type="lar",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.99
        )
        lar_input = GeneralizedPerturbedEquilibrium.Equilibrium.LargeAspectRatioConfig(;
            r0=10.0, a=1.0, q0=1.5, beta0=1e-4,
            mtheta=64, ma=64, zeroth=true
        )
        plasma_eq_lar = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(lar_config, lar_input)

        @test plasma_eq_lar isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium

        # B field must be finite, positive, and near F/R ≈ 1 T (LAR default b0fac=1, R0=10)
        B_nodes = plasma_eq_lar.eqfun_B.nodal_derivs.partials[1, :, :]
        @test all(isfinite, B_nodes)
        @test all(>(0), B_nodes)
        @test all(B_nodes .> 0.3)   # at least 0.3 T everywhere
        @test all(B_nodes .< 5.0)   # no more than 5 T (far from axis, F/R grows modestly)

        # For zeroth-order LAR, flux surfaces are exactly circular, so rzphi_rsquared
        # must be nearly constant over theta on each surface. The radians/turns bug
        # causes O(1) fractional errors here since deta is corrupted by subtracting
        # values up to 2π from values in [0,0.5].
        r2_nodes = plasma_eq_lar.rzphi_rsquared.nodal_derivs.partials[1, :, :]
        for ipsi in axes(r2_nodes, 1)
            r2_row = r2_nodes[ipsi, :]
            r2_mean = sum(r2_row) / length(r2_row)
            r2_mean > 0 || continue  # skip axis region
            relative_variation = (maximum(r2_row) - minimum(r2_row)) / r2_mean
            @test relative_variation < 1e-3
        end

        # q-profile must be positive and monotone
        q_lar = plasma_eq_lar.profiles.q_spline.y
        @test all(>(0), q_lar)
        @test issorted(q_lar)

        # The "hollow" current profile keeps q(0) = q0 but drives an off-axis current peak, giving reversed shear:
        # q falls to an interior minimum and rises again, crossing q = 2 on both legs.
        hollow_input = GeneralizedPerturbedEquilibrium.Equilibrium.LargeAspectRatioConfig(;
            r0=10.0, a=1.0, q0=2.4, beta0=1e-3, p_sig=2.0, sigma_type="hollow", hollow=6.0, mtheta=64, ma=64
        )
        q_rs = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(lar_config, hollow_input).profiles.q_spline.y
        jmin = argmin(q_rs)
        @test 1 < jmin < length(q_rs)
        @test q_rs[jmin] < 2 < min(q_rs[1], q_rs[end])
        @test isapprox(q_rs[1], 2.4; rtol=0.05)

        @testset "Self-contained 5-variable Rosenbrock23: guards, accuracy, and oracle parity" begin
            Eq = GeneralizedPerturbedEquilibrium.Equilibrium
            SV5 = Eq.SVector{5,Float64}

            # The accepted 1e-12 caller tolerance needs the former OrdinaryDiffEq attempt budget to reach the edge.
            tight_tol_result = Eq.lar_run(Eq.EquilibriumConfig(; flux_surface_rtol=1e-12), Eq.LargeAspectRatioConfig())
            @test tight_tol_result isa Eq.InverseRunInput
            @test isapprox(tight_tol_result.rz_in_xs[end], 1.0; atol=1e-12)

            # All 5 state variables and save_everystep trajectory are preserved.
            r0_c, y0_c = Eq.lar_init_conditions(1e-4, hollow_input)
            sol_c = Eq._lar_rosenbrock23_solve(Eq._lar_rhs, SV5(y0_c...), (r0_c, hollow_input.a), hollow_input;
                reltol=1e-7, abstol=1e-8)
            @test sol_c.retcode == Eq.ReturnCode.Success
            @test length(sol_c.t) == length(sol_c.u) && length(sol_c.t) > 20
            @test length(sol_c.u[1]) == 5
            @test Eq.check_equil_solve(sol_c, "lar-test") === sol_c

            # Guard coverage: maxiters, dtmin, dt NaN/non-positive, non-finite u0, invalid tol, zero span.
            lin_rhs(u, _, t) = SV5(-50.0 * (u[1] - cos(t)) - sin(t), -u[2], u[3] * 0.5, -2.0 * u[4] + t, 1.0)
            u0_lin = SV5(1.0, 1.0, 1.0, 0.0, 0.0)
            sol_maxit = Eq._lar_rosenbrock23_solve(lin_rhs, u0_lin, (0.0, 1.0), nothing;
                reltol=1e-9, abstol=1e-10, maxiters=1)
            @test sol_maxit.retcode == Eq.ReturnCode.MaxIters
            @test_throws r"retcode MaxIters" Eq.check_equil_solve(sol_maxit, "lar-maxiters")

            @test Eq._lar_rosenbrock23_solve(lin_rhs, SV5(NaN, 0.0, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
                reltol=1e-8, abstol=1e-9).retcode == Eq.ReturnCode.Unstable
            @test Eq._lar_rosenbrock23_solve(lin_rhs, u0_lin, (0.0, 1.0), nothing;
                reltol=1e-8, abstol=1e-9, dt=NaN).retcode == Eq.ReturnCode.DtNaN
            @test Eq._lar_rosenbrock23_solve(lin_rhs, u0_lin, (0.0, 1.0), nothing;
                reltol=1e-8, abstol=1e-9, dt=0.0).retcode == Eq.ReturnCode.DtLessThanMin
            @test Eq._lar_rosenbrock23_solve(lin_rhs, u0_lin, (0.0, 1.0), nothing;
                reltol=1e-8, abstol=1e-9, dt=0.5, dtmin=0.5).retcode == Eq.ReturnCode.DtLessThanMin
            @test Eq._lar_rosenbrock23_solve(lin_rhs, u0_lin, (0.0, 1.0), nothing;
                reltol=NaN, abstol=1e-9).retcode == Eq.ReturnCode.DtNaN
            @test Eq._lar_rosenbrock23_solve(lin_rhs, u0_lin, (1.0, 1.0), nothing;
                reltol=1e-8, abstol=1e-9).retcode == Eq.ReturnCode.Success

            # Analytic 5D stiff non-autonomous ODE convergence.
            sol_lin = Eq._lar_rosenbrock23_solve(lin_rhs, u0_lin, (0.0, 1.0), nothing; reltol=1e-9, abstol=1e-10)
            @test sol_lin.retcode == Eq.ReturnCode.Success
            exact_lin = SV5(cos(1.0), exp(-1.0), exp(0.5), 0.25 * (1.0 + exp(-2.0)), 1.0)
            @test maximum(abs.(sol_lin.u[end] .- exact_lin)) < 1e-6

            # Differential parity vs OrdinaryDiffEqRosenbrock.Rosenbrock23(; autodiff=false) when test extra is available.
            if _HAS_ODE_ROSENBROCK_EQUIL
                for (rtol, lcfg) in (
                    (1e-7, lar_input),
                    (1e-10, Eq.LargeAspectRatioConfig(; r0=10.0, a=1.0, q0=1.5, beta0=1e-3, p_pres=1.001, p_sig=1.5, sigma_type="default", mtheta=64, ma=64)),
                    (1e-10, Eq.LargeAspectRatioConfig(; r0=5.0, a=1.0, q0=1.2, beta0=5e-3, p_pres=2.5, p_sig=2.0, sigma_type="wesson", mtheta=64, ma=64)),
                    (1e-10, hollow_input),
                    (1e-12, Eq.LargeAspectRatioConfig())
                )
                    r0_t, y0_t = Eq.lar_init_conditions(1e-4, lcfg)
                    atol_t = Eq.equil_abstol(rtol)
                    prob_ref = Eq.ODEProblem((du, u, p, r) -> Eq.lar_der(du, r, u, p), y0_t, (r0_t, lcfg.a), lcfg)
                    sol_ref = Eq.solve(prob_ref, OrdinaryDiffEqRosenbrock.Rosenbrock23(; autodiff=false);
                        reltol=rtol, abstol=atol_t, dense=false)
                    sol_own = Eq._lar_rosenbrock23_solve(Eq._lar_rhs, SV5(y0_t...), (r0_t, lcfg.a), lcfg;
                        reltol=rtol, abstol=atol_t)
                    @test sol_own.retcode == Eq.ReturnCode.Success
                    @test length(sol_own.t) == length(sol_ref.t)
                    @test maximum(abs.(sol_own.u[end] .- sol_ref.u[end])) < 1e-11
                end
            else
                loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
                @test !("OrdinaryDiffEqRosenbrock" in loaded)
            end
        end
    end

    @testset "Solovev Equilibrium" begin
        function make_inputs(; mr=4, mz=4, ma=4, e=1.7, a=0.3, r0=1.7, q0=1.0,
            p0fac=1.2, b0fac=1.0, f0fac=1.0)
            equil_inputs = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig()  # or mock/minimal constructor
            sol_inputs = GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig(mr, mz, ma, e, a, r0, q0, p0fac, b0fac, f0fac)
            return equil_inputs, sol_inputs
        end

        @testset "sol_run basic functionality" begin
            equil_inputs, sol_inputs = make_inputs()
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)

            @test isa(dri, GeneralizedPerturbedEquilibrium.Equilibrium.DirectRunInput)
            @test hasproperty(dri, :sq_in)
            @test hasproperty(dri, :psi_in)
            @test hasproperty(dri, :rmin)
            @test hasproperty(dri, :zmax)
        end

        @testset "sol_run clamps p0fac to ≥ 1" begin
            equil_inputs, sol_inputs = make_inputs(; p0fac=0.5)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            @test all(dri.sq_in.y[:, 2] .>= 0)  # no negative pressures
        end

        @testset "sol_run scalar relationships" begin
            equil_inputs, sol_inputs = make_inputs()
            mr, mz, ma = sol_inputs.mr, sol_inputs.mz, sol_inputs.ma
            e, a, r0, q0 = sol_inputs.elongation, sol_inputs.a, sol_inputs.r0, sol_inputs.q0
            p0fac, b0fac, f0fac = sol_inputs.p0fac, sol_inputs.b0fac, sol_inputs.f0fac

            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)

            # Derived quantities consistency
            f0_expected = r0 * b0fac
            psio_expected = e * f0_expected * a * a / (2 * q0 * r0)

            @test isapprox(dri.psio, psio_expected; rtol=1e-10)

            # Range symmetry
            @test isapprox(dri.zmax, -dri.zmin)
            @test dri.rmax > dri.rmin

            # Proper grid size consistency (coordinates stored in DirectRunInput, not in interpolant)
            @test length(dri.psi_in_xs) == mr + 1
            @test length(dri.psi_in_ys) == mz + 1
        end

        @testset "sol_run spline integrity" begin
            equil_inputs, sol_inputs = make_inputs(; mr=6, mz=5, ma=3)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            sq = dri.sq_in
            psi = dri.psi_in

            # Spline types (using native FastInterpolations)
            @test sq isa GeneralizedPerturbedEquilibrium.FastInterpolations.CubicSeriesInterpolant
            @test psi isa GeneralizedPerturbedEquilibrium.FastInterpolations.CubicInterpolantND

            # Domain monotonicity (coordinates are accessed via different paths)
            @test issorted(sq.cache.x)
            @test issorted(dri.psi_in_xs)  # R coordinates
            @test issorted(dri.psi_in_ys)  # Z coordinates
            # Alternatively via the grids tuple: psi.grids[1] and psi.grids[2]
            @test psi.grids[1] == dri.psi_in_xs
            @test psi.grids[2] == dri.psi_in_ys

            # Check that psi values are finite (stored in nodal_derivs.partials)
            @test all(isfinite, psi.nodal_derivs.partials)
        end

        @testset "sol_run 2D psi field properties" begin
            equil_inputs, sol_inputs = make_inputs(; mr=3, mz=3)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            psi = dri.psi_in

            # Check psi symmetry in z (Solovev equilibrium should be up-down symmetric)
            # nodal_derivs.partials[1, :, :] contains function values on the (R,Z) grid
            # partials[deriv_idx, r_idx, z_idx] where deriv_idx=1 is the function value
            partials = psi.nodal_derivs.partials
            vals_top = partials[1, :, end]      # z = zmax
            vals_bottom = partials[1, :, 1]     # z = zmin
            @test all(abs.(vals_top .- vals_bottom) .< 1e-12)  # nearly symmetric about z=0
        end

        @testset "sol_run parameter sensitivity" begin
            equil_inputs, sol_inputs = make_inputs()
            dri1 = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            dri2 = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(
                equil_inputs,
                GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig(sol_inputs.mr, sol_inputs.mz, sol_inputs.ma,
                    sol_inputs.elongation * 1.1, sol_inputs.a, sol_inputs.r0,
                    sol_inputs.q0, sol_inputs.p0fac, sol_inputs.b0fac,
                    sol_inputs.f0fac)
            )
            @test dri1.psio != dri2.psio  # psio should depend on elongation e
        end

        @testset "sol_run extreme inputs" begin
            # minimal grid (CubicInterpolant requires at least 4 points for extrap BC)
            # mr=3, mz=3 creates 4-point grids (mr+1 points)
            equil_inputs, sol_inputs = make_inputs(; mr=3, mz=3, ma=3)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            @test length(dri.psi_in_xs) == 4
            @test length(dri.psi_in_ys) == 4

            # very high aspect ratio
            equil_inputs, sol_inputs = make_inputs(; e=0.8, a=0.1, r0=10.0)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            @test isfinite(dri.psio)
        end
    end

    @testset "Separatrix geometry and kappa" begin
        # Build a full Solovev equilibrium at sufficient resolution for the
        # separatrix finder (equilibrium_separatrix_find!) to run.
        #
        # Index convention matches Fortran (equil_out.f::equil_out_sep_find):
        #   rsep[1] = outboard midplane R,  rsep[2] = inboard midplane R
        #   zsep[1] = top extremum Z (>0),  zsep[2] = bottom extremum Z (<0)
        #   rext    = R at top/bottom extrema,  zext = zsep (identical)
        #   kappa   = (zsep[1] - zsep[2]) / (rsep[1] - rsep[2])  (elongation)

        Eq = GeneralizedPerturbedEquilibrium.Equilibrium

        function build_solovev_equilibrium(; e=1.6, a=0.33, r0=1.0, q0=1.9,
            mpsi=64, mtheta=128)
            eq_config = Eq.EquilibriumConfig(;
                eq_type="sol", eq_filename="unused",
                jac_type="pest", grid_type="core_edge_packed",
                psilow=1e-4, psihigh=0.99999, mpsi=mpsi, mtheta=mtheta)
            sol_config = Eq.SolovevConfig(64, 64, 64, e, a, r0, q0, 1.0, 1.0, 1.0)
            dri = Eq.sol_run(eq_config, sol_config)
            return Eq.equilibrium_solver(dri)
        end

        @testset "Elongated Solovev (e=1.6)" begin
            pe = build_solovev_equilibrium(; e=1.6)
            rsep, zsep, rext, zext = Eq.equilibrium_separatrix_find!(pe)

            # rsep[1] = outboard (R > R₀), rsep[2] = inboard (R < R₀)
            @test rsep[1] > pe.ro
            @test rsep[2] < pe.ro
            @test rsep[1] > rsep[2]

            # rsep values consistent with r0=1.0, a=0.33 (Shafranov shift makes it approximate)
            amean = (rsep[1] - rsep[2]) / 2
            rmean = (rsep[1] + rsep[2]) / 2
            @test amean ≈ 0.33 rtol = 0.15
            @test rmean ≈ 1.0 rtol = 0.15

            # rsep should be on the midplane (Z ≈ 0)
            # (verified indirectly: R at η=0 and η=0.5 are midplane by definition)

            # zsep[1] = top (positive Z), zsep[2] = bottom (negative Z)
            @test zsep[1] > 0.0
            @test zsep[2] < 0.0
            @test zsep[1] > zsep[2]

            # zext identical to zsep
            @test zext ≈ zsep

            # Up-down symmetry of Solovev: |zsep_top| ≈ |zsep_bottom|
            @test abs(zsep[1]) ≈ abs(zsep[2]) rtol = 0.01

            # Extremum R should be near the magnetic axis
            @test abs(rext[1] - pe.ro) < 0.2 * (rsep[1] - rsep[2])
            @test abs(rext[2] - pe.ro) < 0.2 * (rsep[1] - rsep[2])

            # kappa ≈ elongation
            kappa = (zsep[1] - zsep[2]) / (rsep[1] - rsep[2])
            @test kappa > 0
            @test kappa ≈ 1.6 rtol = 0.02
        end

        @testset "Circular Solovev (e=1.0)" begin
            pe = build_solovev_equilibrium(; e=1.0)
            rsep, zsep, rext, zext = Eq.equilibrium_separatrix_find!(pe)

            @test rsep[1] > pe.ro
            @test rsep[2] < pe.ro
            @test rsep[1] > rsep[2]

            @test zsep[1] > 0.0
            @test zsep[2] < 0.0
            @test zsep[1] > zsep[2]

            # For circular cross-section, rext[1] ≈ rext[2] (top/bottom at same R)
            @test rext[1] ≈ rext[2] rtol = 0.01

            kappa = (zsep[1] - zsep[2]) / (rsep[1] - rsep[2])
            @test kappa > 0
            @test kappa ≈ 1.0 rtol = 0.02
        end

        @testset "Global scalars via equilibrium_global_parameters!" begin
            pe = build_solovev_equilibrium(; e=1.6)
            Eq.equilibrium_global_parameters!(pe)

            # Separatrix convention: rsep[1]=outboard, rsep[2]=inboard,
            # zsep[1]=top, zsep[2]=bottom (matches Fortran equil_out_sep_find).
            @test pe.params.rsep[1] > pe.params.rsep[2]
            @test pe.params.zsep[1] > pe.params.zsep[2]

            # Shape parameters — all physically positive quantities.
            @test pe.params.amean > 0
            @test pe.params.rmean > 0
            @test pe.params.aratio > 0
            @test pe.params.kappa > 0
            @test pe.params.kappa ≈ 1.6 rtol = 0.02

            # For Solovev (e=1.6, a=0.33, r0=1.0) the shape is approximately
            # recovered (Shafranov shift loosens the match).
            @test pe.params.amean ≈ 0.33 rtol = 0.15
            @test pe.params.rmean ≈ 1.0 rtol = 0.15

            # Consistency with separatrix formulae.
            @test pe.params.rmean ≈ (pe.params.rsep[1] + pe.params.rsep[2]) / 2
            @test pe.params.amean ≈ (pe.params.rsep[1] - pe.params.rsep[2]) / 2

            # Beta and field quantities — all physically positive.
            @test pe.params.bt0 > 0
            @test pe.params.crnt > 0
            @test pe.params.bwall > 0
            @test pe.params.betat > 0
            @test pe.params.betan > 0
            @test pe.params.betaj > 0
            @test pe.params.betap1 > 0
            @test pe.params.betap2 > 0
            @test pe.params.betap3 > 0
            @test pe.params.volume > 0

            # Normalized beta consistency: betan = 100 * amean * bt0 * betat / crnt
            @test pe.params.betan ≈ 100 * pe.params.amean * pe.params.bt0 *
                                    pe.params.betat / pe.params.crnt

            # Internal inductance definitions — all physically positive.
            @test pe.params.li1 > 0
            @test pe.params.li2 > 0
            @test pe.params.li3 > 0
        end
    end

    @testset "pooled direct field-line integration is bit-exact" begin
        # The pooled tracer reuses one ODE integrator per worker across surfaces; the reference path
        # traces each surface with the standalone (unpooled) `direct_fieldline_int`.
        GPEC = GeneralizedPerturbedEquilibrium
        Eq = GPEC.Equilibrium
        ex = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
        inputs["Equilibrium"]["mtheta"] = 64
        config = GPEC.equilibrium_config(inputs, ex)
        raw_pooled = Eq.run_input(config, nothing)
        raw_ref = Eq.run_input(config, nothing)
        nodes = collect(range(raw_pooled.config.psilow, raw_pooled.psihigh_resolved; length=9))

        Eq._reset_direct_reinit_hits!()
        pooled = Eq.equilibrium_solver(raw_pooled; override_psi_nodes=nodes)
        hits = Eq._DIRECT_REINIT_HITS[]

        unpooled(args...) = Eq.direct_fieldline_int(args...)
        reference = Eq.equilibrium_solver(raw_ref, unpooled; override_psi_nodes=nodes)

        @test pooled.ro == reference.ro && pooled.zo == reference.zo
        @test pooled.profiles.q_spline.y == reference.profiles.q_spline.y
        @test pooled.profiles.F_spline.y == reference.profiles.F_spline.y
        @test pooled.profiles.P_spline.y == reference.profiles.P_spline.y
        @test pooled.profiles.dVdpsi_spline.y == reference.profiles.dVdpsi_spline.y
        @test pooled.rzphi_rsquared.nodal_derivs.partials == reference.rzphi_rsquared.nodal_derivs.partials
        @test pooled.rzphi_offset.nodal_derivs.partials == reference.rzphi_offset.nodal_derivs.partials
        @test pooled.rzphi_nu.nodal_derivs.partials == reference.rzphi_nu.nodal_derivs.partials
        @test pooled.rzphi_jac.nodal_derivs.partials == reference.rzphi_jac.nodal_derivs.partials
        @test pooled.eqfun_B.nodal_derivs.partials == reference.eqfun_B.nodal_derivs.partials
        @test pooled.eqfun_metric1.nodal_derivs.partials == reference.eqfun_metric1.nodal_derivs.partials
        @test pooled.eqfun_metric2.nodal_derivs.partials == reference.eqfun_metric2.nodal_derivs.partials

        # All but the first surface on each worker took the reinit! fast path.
        @test hits > 0
        @test hits >= length(pooled.profiles.xs) - Threads.nthreads()

        # Directly trace two distinct surfaces on ONE pooled worker and verify bit-exact match
        # against fresh unpooled `direct_fieldline_int`.
        ro, zo, _, rs2 = Eq.direct_position!(raw_pooled)
        mtheta = raw_pooled.config.mtheta
        theta_nodes = range(0.0, 1.0; length=mtheta + 1)
        worker = Eq._direct_trace_worker(raw_pooled, ro, zo, mtheta)
        Eq._reset_direct_reinit_hits!()
        for psi_val in (0.50, 0.85)
            s_pooled, bf_pooled = Eq._direct_trace_surface!(worker, psi_val, raw_pooled, ro, zo, rs2, theta_nodes)
            s_pooled_copy = copy(s_pooled)
            s_fresh, bf_fresh = Eq.direct_fieldline_int(psi_val, raw_pooled, ro, zo, rs2, theta_nodes)
            @test s_pooled_copy == s_fresh
            @test bf_pooled.f == bf_fresh.f && bf_pooled.p == bf_fresh.p
        end
        @test Eq._DIRECT_REINIT_HITS[] == 1

        # A trace that throws discards its worker and does not poison the next solve.
        bad_tracer(args...) = error("synthetic mid-trace failure")
        @test_throws ErrorException Eq.equilibrium_solver(Eq.run_input(config, nothing), bad_tracer; override_psi_nodes=nodes)
        Eq._reset_direct_reinit_hits!()
        again = Eq.equilibrium_solver(Eq.run_input(config, nothing); override_psi_nodes=nodes)
        @test again.profiles.q_spline.y == pooled.profiles.q_spline.y
        @test Eq._DIRECT_REINIT_HITS[] > 0
    end

    @testset "Inline _direct_brent matches Roots.Brent with zero allocations" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium

        brent_cubic(x) = x^3 - 2.0 * x - 5.0
        brent_sin(x) = sin(x) - 0.5
        brent_steep(x) = exp(10.0 * (x - 0.3)) - 1.0
        brent_lo(x) = x - 0.5
        brent_hi(x) = x - 1.0

        for (fn, br) in (
            (brent_cubic, (2.0, 3.0)),
            (brent_sin, (0.0, 1.5)),
            (brent_steep, (0.0, 1.0)),
            (brent_lo, (0.5, 1.0)),
            (brent_hi, (0.5, 1.0))
        )
            @test Eq._direct_brent(fn, br[1], br[2]) === Eq.find_zero(fn, br, Eq.Roots.Brent())
        end
        @test_throws ArgumentError Eq._direct_brent(x -> x^2 + 1.0, 0.0, 1.0)
        @test_throws ArgumentError Eq._direct_brent(x -> x, 1.0, 1.0)

        # Specialize on callee types so @optlevel 0 in test/runtests.jl does not allocate wrappers.
        function measure_brent_alloc(brent_fn::B, fn::F, a::Float64, b::Float64) where {B,F}
            brent_fn(fn, a, b)
            return @allocated brent_fn(fn, a, b)
        end
        @test measure_brent_alloc(Eq._direct_brent, brent_cubic, 2.0, 3.0) == 0
        @test measure_brent_alloc(Eq._direct_brent, brent_sin, 0.0, 1.5) == 0
        @test measure_brent_alloc(Eq._direct_brent, brent_steep, 0.0, 1.0) == 0
    end

    @testset "_store_surface! dcol4 matches FastInterpolations CubicSeriesInterpolant deriv1 bit-for-bit" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium

        # Exact Feynman Solovev (ipsi=10, itheta=245, h=1/256) knot inputs where over-fused
        # `muladd` diverges from stock FastInterpolations CubicSeriesInterpolant deriv1 by 1e-16.
        ff_x = collect(range(0.0, 1.0; length=257))
        ff_mat = zeros(Float64, 257, 4)
        ff_series = cubic_interp(ff_x, Series(ff_mat); bc=PeriodicBC())
        ff_series.y[245, 4] = -0.003563587063546203
        ff_series.y[246, 4] = -0.003275573572326995
        ff_series.z[245, 4] = 0.16509081193996109
        ff_series.z[246, 4] = 0.15194567338866813

        out4 = zeros(4)
        ff_series(out4, ff_x[245]; deriv=DerivOp(1))
        ref_series = out4[4]

        h = ff_x[246] - ff_x[245]
        inv_h = inv(h)
        wyL = -inv_h
        wyR = inv_h
        inv_2h = inv_h * 0.5
        h_div6 = h * (1.0 / 6.0)
        wzL = -(h * h) * inv_2h + h_div6
        wzR = -h_div6
        yL, yR = ff_series.y[245, 4], ff_series.y[246, 4]
        zL, zR = ff_series.z[245, 4], ff_series.z[246, 4]

        expected_unfused = 0.07341756879295791
        old_fma = fma(wyR, yR, fma(wyL, yL, fma(wzR, zR, wzL * zL)))
        new_unfused = wyR * yR + (wyL * yL + (wzR * zR + wzL * zL))
        @test old_fma !== expected_unfused
        @test new_unfused === expected_unfused

        # Under production --check-bounds=auto (or CI -Cgeneric), FastInterpolations matches expected_unfused
        # bit-for-bit; under native --check-bounds=yes, FastInterpolations disables SIMD and falls back to scalar muladd.
        cpu_ptr = Base.JLOptions().cpu_target
        cpu_tgt = cpu_ptr == C_NULL ? "" : unsafe_string(cpu_ptr)
        if Base.JLOptions().check_bounds != 1 || cpu_tgt == "generic"
            @test new_unfused === ref_series
        else
            @test abs(new_unfused - ref_series) <= 2e-16
        end

        # End-to-end Solovev equilibrium_solver check: compare `Direct.jl`'s stored `rzphi_jac`
        # against stock 4-column `Series` `deriv1` across all (ipsi, itheta) knots.
        sol_cfg = Eq.EquilibriumConfig(;
            eq_type="sol", mpsi=16, mtheta=256, psilow=1e-4, psihigh=0.9995,
            grid_type="core_edge_packed", jac_type="pest", flux_surface_rtol=1e-7
        )
        raw_sol = Eq.run_input(sol_cfg, Eq.SolovevConfig(; mr=64, mz=64, ma=64, elongation=1.6, a=0.33, r0=1.0, q0=1.9))
        raw_sol_ref = Eq.run_input(sol_cfg, Eq.SolovevConfig(; mr=64, mz=64, ma=64, elongation=1.6, a=0.33, r0=1.0, q0=1.9))
        eq_sol = Eq.equilibrium_solver(raw_sol)
        ro_s, zo_s, _, rs2_s = Eq.direct_position!(raw_sol_ref)
        theta_nodes = range(0.0, 1.0; length=257)
        ff_x_nodes = collect(theta_nodes)
        ff_fs_ref = Matrix{Float64}(undef, 257, 4)
        for (ipsi, pf) in enumerate(eq_sol.rzphi_xs)
            y_out, bfield = Eq.direct_fieldline_int(pf, raw_sol_ref, ro_s, zo_s, rs2_s, theta_nodes)
            @. ff_fs_ref[:, 1] = @view(y_out[:, 3])^2
            @. ff_fs_ref[:, 2] = @view(y_out[:, 1]) / (2π) - ff_x_nodes
            @. ff_fs_ref[:, 3] = bfield.f * (@view(y_out[:, 4]) - ff_x_nodes * y_out[end, 4])
            @. ff_fs_ref[:, 4] = @view(y_out[:, 2]) / y_out[end, 2] - ff_x_nodes
            ff_fs_ref[end, :] .= ff_fs_ref[1, :]
            ff_deriv = deriv1(cubic_interp(ff_x_nodes, Series(ff_fs_ref); bc=PeriodicBC()))
            d_ref = zeros(4)
            for itheta in 1:257
                ff_deriv(d_ref, theta_nodes[itheta])
                jac_ref = (1.0 + d_ref[4]) * y_out[end, 2] * 2π * raw_sol.psio
                @test eq_sol.rzphi_jac.nodal_derivs.partials[1, ipsi, itheta] === jac_ref
            end
        end
    end

    @testset "field-line ODE failure is an error, not silent truncation" begin
        GPEC = GeneralizedPerturbedEquilibrium
        Eq = GPEC.Equilibrium

        # Direct `_direct_check_solution` guard checks: every non-`:Success` retcode (even if
        # `t_end == 2π`, isolating the retcode guard from the endpoint guard) and any truncated
        # `:Success` trace (`t_end < 2π`) must throw rather than return partial data.
        tr_bad = Eq._DirectVern9Trace(4)
        for code in (:MaxIters, :DtLessThanMin, :DtNaN, :Unstable)
            tr_bad.retcode = code
            tr_bad.nsteps = 1
            tr_bad.ts[1] = 0.0
            tr_bad.ts[2] = 2π
            err = try
                Eq._direct_check_solution(tr_bad, 0.95)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            msg = sprint(showerror, err)
            @test occursin("did not close", msg)
            @test occursin("retcode $code", msg)
        end

        tr_trunc = Eq._DirectVern9Trace(4)
        tr_trunc.retcode = :Success
        tr_trunc.nsteps = 1
        tr_trunc.ts[1] = 0.0
        tr_trunc.ts[2] = 3.0
        err_trunc = try
            Eq._direct_check_solution(tr_trunc, 0.95)
            nothing
        catch e
            e
        end
        @test err_trunc isa ErrorException
        @test occursin("instead of 2*pi", sprint(showerror, err_trunc))

        tr_ok = Eq._DirectVern9Trace(4)
        tr_ok.retcode = :Success
        tr_ok.nsteps = 1
        tr_ok.ts[1] = 0.0
        tr_ok.ts[2] = 2π
        @test Eq._direct_check_solution(tr_ok, 0.5) === nothing

        # Analytic tokamak-like X-point flux function ψ(R,Z) = 1 - (R - 2)² - Z² + 3(R - 2)Z²:
        # magnetic axis at (2, 0) with ψ = 1, X-points at R = 7/3, Z = ±√2/3 with ψ_norm = 1/9.
        # Surfaces inside the separatrix (psifac < 1/9) close cleanly, whereas open surfaces
        # outside the separatrix (psifac = 0.5 > 1/9) escape and must error through BOTH
        # standalone `direct_fieldline_int` and pooled `_direct_trace_surface!`.
        ex = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
        inputs["Equilibrium"]["mtheta"] = 32
        cfg = GPEC.equilibrium_config(inputs, ex)
        raw_base = Eq.run_input(cfg, nothing)

        xs_x = collect(range(1.0, 3.0; length=33))
        ys_x = collect(range(-1.0, 1.0; length=33))
        psi_x = [1.0 - (r - 2.0)^2 - z^2 + 3.0 * (r - 2.0) * z^2 for r in xs_x, z in ys_x]
        psi_itp = cubic_interp((xs_x, ys_x), psi_x; bc=CubicFit(), extrap=ExtendExtrap())
        raw_x = Eq.DirectRunInput(
            raw_base.config, raw_base.sq_in, psi_itp, xs_x, ys_x,
            1.0, 3.0, -1.0, 1.0, 1.0, 1, 1, raw_base.ingest, 0.99
        )
        theta_nodes = range(0.0, 1.0; length=33)

        # Control: closed surface inside the X-point separatrix succeeds on both entry points.
        s_closed, _ = Eq.direct_fieldline_int(0.05, raw_x, 2.0, 0.0, 3.0, theta_nodes)
        @test isapprox(s_closed[end, 1], 2π; atol=1e-12)
        worker_x = Eq._direct_trace_worker(raw_x, 2.0, 0.0, 32)
        s_closed_p, _ = Eq._direct_trace_surface!(worker_x, 0.05, raw_x, 2.0, 0.0, 3.0, theta_nodes)
        @test s_closed_p == s_closed

        # Fault: open surface outside the separatrix errors loudly instead of silently truncating.
        err_standalone = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            try
                Eq.direct_fieldline_int(0.5, raw_x, 2.0, 0.0, 3.0, theta_nodes)
                nothing
            catch e
                e
            end
        end
        @test err_standalone isa ErrorException
        @test occursin("did not close", sprint(showerror, err_standalone))

        err_pooled = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            try
                Eq._direct_trace_surface!(worker_x, 0.5, raw_x, 2.0, 0.0, 3.0, theta_nodes)
                nothing
            catch e
                e
            end
        end
        @test err_pooled isa ErrorException
        @test occursin("did not close", sprint(showerror, err_pooled))
    end

    @testset "Self-contained Vern9 stepper: tableau, guards, accuracy, zero-alloc, and parity" begin
        GPEC = GeneralizedPerturbedEquilibrium
        Eq = GPEC.Equilibrium
        SV4 = Eq.SVector{4,Float64}

        # All 396 embedded Verner-9(8) constants match OrdinaryDiffEqVerner bit-for-bit.
        ode_mod = parentmodule(typeof(Eq.Vern9()))
        tab_main = ode_mod.Vern9Tableau(Float64, Float64)
        tab_extra = ode_mod.Vern9ExtraStages(Float64, Float64)
        tab_interp = ode_mod.Vern9InterpolationCoefficients(Float64)

        checked = 0
        for (k, val) in enumerate(Eq._VERN9_C)
            @test val === getfield(tab_main, Symbol(:c, k))
            checked += 1
        end
        for (s, val) in zip((1, 8, 9, 10, 11, 12, 13, 14, 15), Eq._VERN9_B)
            @test val === getfield(tab_main, Symbol(:b, s))
            checked += 1
        end
        for (s, val) in zip((1, 8, 9, 10, 11, 12, 13, 14, 15, 16), Eq._VERN9_BTILDE)
            @test val === getfield(tab_main, Symbol(:btilde, s))
            checked += 1
        end
        @test Eq._VERN9_A0201 === tab_main.a0201
        checked += 1
        main_rows = (
            (3, (1, 2), Eq._VERN9_A03),
            (4, (1, 3), Eq._VERN9_A04),
            (5, (1, 3, 4), Eq._VERN9_A05),
            (6, (1, 4, 5), Eq._VERN9_A06),
            (7, (1, 4, 5, 6), Eq._VERN9_A07),
            (8, (1, 6, 7), Eq._VERN9_A08),
            (9, (1, 6, 7, 8), Eq._VERN9_A09),
            (10, (1, 6, 7, 8, 9), Eq._VERN9_A10),
            (11, (1, 6, 7, 8, 9, 10), Eq._VERN9_A11),
            (12, (1, 6, 7, 8, 9, 10, 11), Eq._VERN9_A12),
            (13, (1, 6, 7, 8, 9, 10, 11, 12), Eq._VERN9_A13),
            (14, (1, 6, 7, 8, 9, 10, 11, 12, 13), Eq._VERN9_A14),
            (15, (1, 6, 7, 8, 9, 10, 11, 12, 13, 14), Eq._VERN9_A15),
            (16, (1, 6, 7, 8, 9, 10, 11, 12, 13), Eq._VERN9_A16)
        )
        for (i, js, row) in main_rows
            @test length(row) == length(js)
            for (j, val) in zip(js, row)
                sym = Symbol(:a, lpad(i, 2, '0'), lpad(j, 2, '0'))
                @test val === getfield(tab_main, sym)
                checked += 1
            end
        end
        for (s, val) in zip(17:26, Eq._VERN9_C_EXTRA)
            @test val === getfield(tab_extra, Symbol(:c, s))
            checked += 1
        end
        extra_rows = (
            (17, (1, 8, 9, 10, 11, 12, 13, 14, 15), Eq._VERN9_A17),
            (18, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17), Eq._VERN9_A18),
            (19, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18), Eq._VERN9_A19),
            (20, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19), Eq._VERN9_A20),
            (21, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20), Eq._VERN9_A21),
            (22, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21), Eq._VERN9_A22),
            (23, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21), Eq._VERN9_A23),
            (24, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21), Eq._VERN9_A24),
            (25, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21), Eq._VERN9_A25),
            (26, (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21), Eq._VERN9_A26)
        )
        for (i, js, row) in extra_rows
            @test length(row) == length(js)
            for (j, val) in zip(js, row)
                sym = Symbol(:a, lpad(i, 2, '0'), lpad(j, 2, '0'))
                @test val === getfield(tab_extra, sym)
                checked += 1
            end
        end
        @test Eq._VERN9_R011 === tab_interp.r011
        checked += 1
        interp_stages = (1, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26)
        for (col, s) in enumerate(interp_stages)
            for (row_idx, deg) in enumerate(2:9)
                sym = Symbol(:r, lpad(s, 2, '0'), deg)
                @test Eq._VERN9_R[row_idx, col] === getfield(tab_interp, sym)
                checked += 1
            end
        end
        @test checked == 396
        @test Eq._VERN9_HAS_ODE_INTERP isa Bool
        @test Eq._VERN9_HAS_ODE_INTERP === true

        # Step-guard behavioral tests (maxiters, dtmin, NaN/Inf state/dt/RHS/refine).
        tr = Eq._DirectVern9Trace(16)
        osc_rhs(u, p, t) = SV4(u[2], -u[1], 0.0, 1.0)
        fast_rhs(u, p, t) = SV4(50.0 * u[2], -50.0 * u[1], 0.0, 1.0)
        nan_k1_rhs(u, p, t) = SV4(NaN, 0.0, 0.0, 0.0)
        nan_late_rhs(u, p, t) = t > 0.05 ? SV4(NaN, 0.0, 0.0, 0.0) : SV4(u[2], -u[1], 0.0, 1.0)
        blowup_rhs(u, p, t) = SV4(u[1]^2, 0.0, 0.0, 0.0)
        nan_refine(u, t, p) = SV4(u[1], NaN, u[3], u[4])

        Eq._direct_vern9_solve!(tr, osc_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 20π), nothing;
            reltol=1e-12, abstol=1e-14, dt=0.1, maxiters=2)
        @test tr.retcode === :MaxIters
        @test tr.nsteps <= 2

        Eq._direct_vern9_solve!(tr, fast_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 2.0), nothing;
            reltol=1e-12, abstol=1e-14, dt=0.5, dtmin=0.5)
        @test tr.retcode === :DtLessThanMin

        Eq._direct_vern9_solve!(tr, osc_rhs, SV4(NaN, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=0.1)
        @test tr.retcode === :Unstable

        Eq._direct_vern9_solve!(tr, osc_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=NaN)
        @test tr.retcode === :DtNaN

        Eq._direct_vern9_solve!(tr, osc_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=0.0)
        @test tr.retcode === :DtLessThanMin

        Eq._direct_vern9_solve!(tr, osc_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=-0.1)
        @test tr.retcode === :DtLessThanMin

        Eq._direct_vern9_solve!(tr, nan_k1_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=0.1)
        @test tr.retcode === :Unstable

        Eq._direct_vern9_solve!(tr, nan_late_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=0.1, maxiters=200)
        @test tr.retcode !== :Success

        Eq._direct_vern9_solve!(tr, blowup_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 2.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=0.1, maxiters=500)
        @test tr.retcode !== :Success

        Eq._direct_vern9_solve!(tr, osc_rhs, SV4(1.0, 0.0, 0.0, 0.0), (0.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=0.1, refine=nan_refine)
        @test tr.retcode === :Unstable

        Eq._direct_vern9_solve!(tr, osc_rhs, SV4(1.0, 0.0, 0.0, 0.0), (1.0, 1.0), nothing;
            reltol=1e-10, abstol=1e-12, dt=0.1)
        @test tr.retcode === :Success
        @test tr.nsteps == 0

        # 4D coupled nonlinear ODE accuracy + self-contained FMA dense interpolant + geometric growth.
        nl_rhs(u, p, t) = SV4(u[2], -u[1], u[3] * (1.0 - u[3]), 1.0 / (1.0 + t * t))
        nl_exact(t) = SV4(cos(t), -sin(t), 1.0 / (1.0 + exp(-t)), atan(t))
        u0_nl = SV4(1.0, 0.0, 0.5, 0.0)

        tr_small = Eq._DirectVern9Trace(2)
        tr_large = Eq._DirectVern9Trace(256)
        Eq._direct_vern9_solve!(tr_small, nl_rhs, u0_nl, (0.0, 2.0), nothing;
            reltol=1e-13, abstol=1e-15, dt=0.2)
        Eq._direct_vern9_solve!(tr_large, nl_rhs, u0_nl, (0.0, 2.0), nothing;
            reltol=1e-13, abstol=1e-15, dt=0.2)
        @test tr_small.retcode === :Success
        @test tr_small.nsteps == tr_large.nsteps
        @test tr_small.cap >= tr_small.nsteps > 2
        n_nl = tr_small.nsteps
        @test tr_small.ts[1:(n_nl+1)] == tr_large.ts[1:(n_nl+1)]
        @test tr_small.u_saved[:, 1:(n_nl+1)] == tr_large.u_saved[:, 1:(n_nl+1)]
        @test tr_small.k_main[:, :, 1:n_nl] == tr_large.k_main[:, :, 1:n_nl]

        u_end_nl = SV4(tr_large.u_saved[1, n_nl+1], tr_large.u_saved[2, n_nl+1],
            tr_large.u_saved[3, n_nl+1], tr_large.u_saved[4, n_nl+1])
        @test maximum(abs.(u_end_nl .- nl_exact(2.0))) < 1e-13

        max_dense_err = 0.0
        ts_nl = @view tr_large.ts[1:(n_nl+1)]
        for tq in range(0.0, 2.0; length=41)
            lo = clamp(searchsortedlast(ts_nl, tq), 1, n_nl)
            Eq._vern9_materialize_extra!(tr_large, lo, nl_rhs, nothing)
            u_q = Eq._vern9_interp_all(tr_large, lo, tq)
            for c in 1:4
                @test Eq._vern9_interp_comp(tr_large, lo, tq, c) === u_q[c]
            end
            max_dense_err = max(max_dense_err, maximum(abs.(u_q .- nl_exact(tq))))
        end
        @test max_dense_err < 1e-12

        # The Vern9 single-step kernel is the single-ULP-sensitive seam: one fixed step must match
        # OrdinaryDiffEqVerner.perform_step! bit-for-bit, including explicit t-dependent stages.
        let t0 = 0.123, hstep = 0.037
            kstep_rhs(u, p, t) = SV4(u[2] + sin(t), -u[1] + cos(3t), u[3] * (1.0 - u[3]), 1.0 / (1.0 + t * t))
            u0_step = SV4(0.4, -0.2, 0.7, 0.1)
            k1_step = kstep_rhs(u0_step, nothing, t0)
            tr_step = Eq._DirectVern9Trace(2)
            u_step, utilde_step = Eq._direct_vern9_step!(
                tr_step.k_main, 1, kstep_rhs, u0_step, t0, hstep, nothing, k1_step)
            @test all(isfinite, u_step) && all(isfinite, utilde_step)
            @test all(isfinite, @view tr_step.k_main[:, :, 1])
            prob_step = Eq.ODEProblem(
                (du, u, p, t) -> (d = kstep_rhs(SV4(u[1], u[2], u[3], u[4]), p, t); du .= d),
                collect(u0_step), (t0, t0 + hstep))
            sol_step = Eq.solve(prob_step, Eq.Vern9(); dt=hstep, adaptive=false,
                save_everystep=false, dense=false)
            @test sol_step.retcode == Eq.ReturnCode.Success
            @test collect(u_step) == sol_step.u[end]
        end

        # Differential parity vs OrdinaryDiffEqVerner.Vern9() (including near-separatrix psifac = 0.9999),
        # covering both `_ode_interpolant!` dispatch and the self-contained FMA fallback, plus zero-alloc.
        ex = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
        inputs["Equilibrium"]["mtheta"] = 64
        cfg = GPEC.equilibrium_config(inputs, ex)
        raw = Eq.run_input(cfg, nothing)
        ro, zo, _, rs2 = Eq.direct_position!(raw)
        mtheta = raw.config.mtheta
        theta_nodes = range(0.0, 1.0; length=mtheta + 1)
        sq_in_deriv = deriv1(raw.sq_in)
        rtol = raw.config.flux_surface_rtol

        function ode_vern9_surface_oracle(pf::Float64)
            bf = Eq.DirectBField()
            r, z = Eq._direct_start_point!(bf, sq_in_deriv, pf, raw, ro, zo, rs2)
            u0 = [0.0, sqrt((r - ro)^2 + (z - zo)^2), 0.0, 0.0]
            params = Eq.FieldLineDerivParams(
                ro, zo, raw.psi_in, raw.sq_in, sq_in_deriv, raw.psio,
                cfg.power_bp, cfg.power_b, cfg.power_r, cfg.power_rc,
                Eq.DirectBField(), (Ref(1), Ref(1)), Ref(1), Ref(bf.psi)
            )
            refine_cb!(integrator) = (integrator.u[2] = Eq.direct_refine(
                integrator.u[2], integrator.t, integrator.p.psi0[], integrator.p))
            cb = Eq.DiscreteCallback((u, t, integrator) -> true, refine_cb!; save_positions=(true, false))
            prob = Eq.ODEProblem(Eq.direct_fieldline_der!, u0, (0.0, 2π), params)
            sol = Eq.solve(prob, Eq.Vern9(); callback=cb, reltol=rtol, abstol=Eq.equil_abstol(rtol),
                dt=2π / 200, adaptive=true, dense=true)
            @test sol.retcode == Eq.ReturnCode.Success
            n = length(sol.t)
            y_out = Matrix{Float64}(undef, n, 5)
            for k in 1:n
                y_out[k, 1] = sol.t[k]
                y_out[k, 2] = sol.u[k][1]
                y_out[k, 3] = sol.u[k][2]
                y_out[k, 4] = sol.u[k][3]
                y_out[k, 5] = sol.u[k][4]
            end
            state_row(u, t, lo) = (t, u[1], u[2], u[3], u[4])
            return Eq.sample_trace_at_sfl_angles(sol, y_out, 4, theta_nodes, state_row)
        end

        worker = Eq._direct_trace_worker(raw, ro, zo, mtheta)
        samples_self = Matrix{Float64}(undef, length(theta_nodes), 5)
        @test Eq._vern9_pair2_mode() in (Int8(0), Int8(1), Int8(2))
        @test Eq._vern9_step_t_fma() isa Bool
        @test Eq._vern9_extra_pair2_mode() in (Int8(0), Int8(1), Int8(2))
        @test Eq._vern9_extra_t_fma() isa Bool
        for pf in (0.15, 0.85, 0.9999)
            s_oracle = ode_vern9_surface_oracle(pf)
            s_ode, _ = Eq._direct_trace_surface!(worker, pf, raw, ro, zo, rs2, theta_nodes)
            @test s_ode == s_oracle
            Eq._direct_sample_sfl!(samples_self, worker.trace, Eq._direct_fieldline_rhs,
                worker.params, theta_nodes; use_ode_interp=false)
            scale = max(maximum(abs, s_ode), 1.0)
            @test maximum(abs.(samples_self .- s_ode)) / scale < 1e-12
            @test samples_self[end, :] == s_ode[end, :]
        end
        # Verify the default production fallback emits a warning when `_ode_interpolant!` is unavailable.
        samples_warn = similar(samples_self)
        @test_logs (:warn, r"_ode_interpolant!") Eq._direct_sample_sfl!(
            samples_warn, worker.trace, Eq._direct_fieldline_rhs, worker.params, theta_nodes;
            has_ode_interp=false)
        @test samples_warn == samples_self

        # Regression check on Solovev (`pf = 0.0001` catches stage-2 `t + a` CSE parity against
        # `Vern9()` where `fma(c1, h, t) != c1 * h + t`, and `pf = 0.0535` catches extra dense
        # stages `k17..k26` parity): verify bit-exact SFL surface and extra-stage parity.
        let
            # Direct stage-2 `t + a` CSE parity check at a (t, h) where `fma(c1, h, t) !== c1 * h + t`.
            t1_k2 = 0.031415926535897934
            h2_k2 = 0.052463689103465015
            c1_k2 = Eq._VERN9_C[1]
            @test fma(c1_k2, h2_k2, t1_k2) !== (c1_k2 * h2_k2 + t1_k2)
            t_k2_seen = Ref(NaN)
            let ncalls = Ref(0)
                rhs_k2(u, p, t) = (ncalls[] += 1; ncalls[] == 1 && (t_k2_seen[] = t); SV4(0.1, -0.2, 0.3, -0.4))
                Eq._direct_vern9_step_stages(rhs_k2, SV4(0.1, 0.2, 0.3, 0.4), t1_k2, h2_k2, nothing,
                    SV4(0.1, -0.2, 0.3, -0.4), Val(Int(Eq._vern9_pair2_mode())), Val(Eq._vern9_step_t_fma()))
            end
            @test t_k2_seen[] === (t1_k2 + h2_k2 * Eq._VERN9_A0201)

            sol_eq_cfg = Eq.EquilibriumConfig(;
                eq_type="sol", mpsi=32, mtheta=64, psilow=0.0001, psihigh=0.9995,
                grid_type="core_edge_packed", jac_type="pest", flux_surface_rtol=1e-7
            )
            sol_raw = Eq.run_input(sol_eq_cfg, Eq.SolovevConfig(; mr=64, mz=64, ma=64, elongation=1.6, a=0.33, r0=1.0, q0=1.9))
            ro_s, zo_s, _, rs2_s = Eq.direct_position!(sol_raw)
            sq_ds = deriv1(sol_raw.sq_in)
            w_sol = Eq._direct_trace_worker(sol_raw, ro_s, zo_s, mtheta)
            for pf_s in (0.0001, 0.053455816692601)
                bf_s = Eq.DirectBField()
                r_s, z_s = Eq._direct_start_point!(bf_s, sq_ds, pf_s, sol_raw, ro_s, zo_s, rs2_s)
                u0_s = [0.0, sqrt((r_s - ro_s)^2 + (z_s - zo_s)^2), 0.0, 0.0]
                p_so = Eq.FieldLineDerivParams(
                    ro_s, zo_s, sol_raw.psi_in, sol_raw.sq_in, sq_ds, sol_raw.psio,
                    sol_eq_cfg.power_bp, sol_eq_cfg.power_b, sol_eq_cfg.power_r, sol_eq_cfg.power_rc,
                    Eq.DirectBField(), (Ref(1), Ref(1)), Ref(1), Ref(bf_s.psi)
                )
                cb_s = Eq.DiscreteCallback(
                    (u, t, integrator) -> true,
                    integrator -> (integrator.u[2] = Eq.direct_refine(integrator.u[2], integrator.t, integrator.p.psi0[], integrator.p));
                    save_positions=(true, false)
                )
                sol_s = Eq.solve(Eq.ODEProblem(Eq.direct_fieldline_der!, u0_s, (0.0, 2π), p_so), Eq.Vern9();
                    callback=cb_s, reltol=1e-7, abstol=Eq.equil_abstol(1e-7), dt=2π / 200, adaptive=true, dense=true)
                @test sol_s.retcode == Eq.ReturnCode.Success
                n_s = length(sol_s.t)
                y_out_s = Matrix{Float64}(undef, n_s, 5)
                for k in 1:n_s
                    y_out_s[k, 1] = sol_s.t[k]
                    y_out_s[k, 2] = sol_s.u[k][1]
                    y_out_s[k, 3] = sol_s.u[k][2]
                    y_out_s[k, 4] = sol_s.u[k][3]
                    y_out_s[k, 5] = sol_s.u[k][4]
                end
                s_sol_oracle = Eq.sample_trace_at_sfl_angles(sol_s, y_out_s, 4, theta_nodes, (u, t, lo) -> (t, u[1], u[2], u[3], u[4]))
                s_sol_ode, _ = Eq._direct_trace_surface!(w_sol, pf_s, sol_raw, ro_s, zo_s, rs2_s, theta_nodes)
                @test s_sol_ode == s_sol_oracle
                # Verify k17..k26 extra stages match Vern9()'s lazy dense stages bit-for-bit on every step.
                tr_s = w_sol.trace
                @test tr_s.nsteps > 0
                @test tr_s.nsteps == n_s - 1
                tr_s.ode_ws.loaded_step = 0
                checked_steps = 0
                for step in 1:tr_s.nsteps
                    t0_s = tr_s.ts[step]
                    h_s = tr_s.ts[step+1] - t0_s
                    _ = sol_s(t0_s + 0.37 * h_s)
                    @test length(sol_s.k[step+1]) == 20
                    Eq._vern9_load_ode_ws_extra!(tr_s.ode_ws, tr_s, step, Eq._direct_fieldline_rhs, w_sol.params)
                    for j in 1:10
                        @test tr_s.ode_ws.k_vec[10+j] == sol_s.k[step+1][10+j]
                    end
                    checked_steps += 1
                end
                @test checked_steps == tr_s.nsteps
            end
        end

        # Pass callees as specialized `::F` positional arguments (no captured closure, no kwarg tuple,
        # no unspecialized `Function` dynamic dispatch) so `@optlevel 0` in `test/runtests.jl` does
        # not allocate wrapper/closure/dispatch boxes on Julia 1.11 or 1.13.
        function measure_trace_and_sample_alloc(fn::F, tr_buf, s_buf, u0, p, pf::Float64, tol::Float64, tnodes) where {F}
            fn(tr_buf, s_buf, u0, p, pf, tol, tnodes)
            return @allocated fn(tr_buf, s_buf, u0, p, pf, tol, tnodes)
        end
        function measure_sample_alloc(sample_fn::F1, s_buf, tr_buf, rhs_fn::F2, p, tnodes) where {F1,F2}
            sample_fn(s_buf, tr_buf, rhs_fn, p, tnodes)
            return @allocated sample_fn(s_buf, tr_buf, rhs_fn, p, tnodes)
        end
        function measure_extra_alloc(extra_fn::F1, ws_buf, tr_buf, lo::Int, rhs_fn::F2, p) where {F1,F2}
            ws_buf.loaded_step = 0
            extra_fn(ws_buf, tr_buf, lo, rhs_fn, p)
            ws_buf.loaded_step = 0
            return @allocated extra_fn(ws_buf, tr_buf, lo, rhs_fn, p)
        end

        r85, z85 = Eq._direct_start_point!(worker.bfield, worker.params.sq_in_deriv, 0.85, raw, ro, zo, rs2)
        worker.params.psi0[] = worker.bfield.psi
        u0_85 = SV4(0.0, sqrt((r85 - ro)^2 + (z85 - zo)^2), 0.0, 0.0)
        # Warm up capacity & JIT before measuring steady-state zero allocations.
        measure_trace_and_sample_alloc(Eq._direct_vern9_trace_and_sample!, worker.trace, worker.samples,
            u0_85, worker.params, 0.85, rtol, theta_nodes)
        @test measure_trace_and_sample_alloc(Eq._direct_vern9_trace_and_sample!, worker.trace, worker.samples,
            u0_85, worker.params, 0.85, rtol, theta_nodes) == 0
        @test measure_extra_alloc(Eq._vern9_load_ode_ws_extra!, worker.trace.ode_ws, worker.trace, 1,
            Eq._direct_fieldline_rhs, worker.params) == 0
        @test measure_sample_alloc(Eq._direct_sample_sfl_ode!, worker.samples, worker.trace,
            Eq._direct_fieldline_rhs, worker.params, theta_nodes) == 0
        @test measure_sample_alloc(Eq._direct_sample_sfl_self!, samples_self, worker.trace,
            Eq._direct_fieldline_rhs, worker.params, theta_nodes) == 0

        # Explicit mode-0 (unfused non-FMA) path coverage: finite, accurate, and 0 B allocated.
        let
            tr_m0 = worker.trace
            tr_m0.extra_step = 0
            tr_m0.ode_ws.loaded_step = 0
            tr_m0.ode_ws.end_sfl_step = 0
            tr_m0.nsteps = 0
            tr_m0.ts[1] = 0.0
            tr_m0.sfl[1] = u0_85[4]
            Eq._vern9_store_sv4!(tr_m0.u_saved, 1, u0_85)
            Eq._direct_vern9_solve_loop!(
                tr_m0, Eq._direct_fieldline_rhs, u0_85, 0.0, 2π, worker.params,
                rtol, Eq.equil_abstol(rtol), 2π / 200, 0.0, Eq._VERN9_MAXITERS,
                Eq._direct_vern9_refine_rfac, Val(0)
            )
            @test tr_m0.retcode == :Success && tr_m0.nsteps > 0
            Eq._vern9_materialize_extra_mode!(tr_m0, 1, Eq._direct_fieldline_rhs, worker.params, Val(0))
            @test tr_m0.extra_step == 1
            @test all(isfinite, tr_m0.k_extra)
            s_ref_85 = ode_vern9_surface_oracle(0.85)
            @test isapprox(tr_m0.u_saved[2, tr_m0.nsteps+1], s_ref_85[end, 3]; rtol=1e-7)
            @test isapprox(tr_m0.u_saved[4, tr_m0.nsteps+1], s_ref_85[end, 5]; rtol=1e-7)
            u_st0, ut_st0 = Eq._direct_vern9_step!(
                tr_m0.k_main, 1, Eq._direct_fieldline_rhs, u0_85, 0.0, 2π / 200,
                worker.params, Eq._direct_fieldline_rhs(u0_85, worker.params, 0.0), Val(0)
            )
            @test all(isfinite, u_st0) && all(isfinite, ut_st0)
            function measure_vern9_m0_alloc(
                fn::F1, tr_buf, rhs_fn::F2, u0, p, tol::Float64, ab::Float64, ref_fn::F3
            ) where {F1,F2,F3}
                fn(tr_buf, rhs_fn, u0, 0.0, 2π, p, tol, ab, 2π / 200, 0.0, Eq._VERN9_MAXITERS, ref_fn, Val(0))
                return @allocated fn(tr_buf, rhs_fn, u0, 0.0, 2π, p, tol, ab, 2π / 200, 0.0, Eq._VERN9_MAXITERS, ref_fn, Val(0))
            end
            @test measure_vern9_m0_alloc(
                Eq._direct_vern9_solve_loop!, tr_m0, Eq._direct_fieldline_rhs, u0_85,
                worker.params, rtol, Eq.equil_abstol(rtol), Eq._direct_vern9_refine_rfac
            ) == 0
        end

    end

    @testset "Inline direct_refine is bit-exact vs Roots.Newton with zero allocations" begin
        GPEC = GeneralizedPerturbedEquilibrium
        Eq = GPEC.Equilibrium
        ex = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        cfg = Eq.EquilibriumConfig(;
            eq_filename=joinpath(ex, "TkMkr_D3Dlike_Hmode.geqdsk"),
            eq_type="efit", jac_type="hamada", grid_type="core_edge_packed",
            psilow=1e-4, psihigh=0.995, mpsi=64, mtheta=64
        )
        rp = Eq.run_input(cfg, nothing)
        eq = Eq.equilibrium_solver(rp)
        ro, zo, psio = eq.ro, eq.zo, eq.psio
        params_ref = Eq.FieldLineDerivParams(
            ro, zo, rp.psi_in, rp.sq_in, deriv1(rp.sq_in),
            psio, 0, 0, 0, 0, Eq.DirectBField(), (Ref(1), Ref(1)), Ref(1)
        )
        params_inline = Eq.FieldLineDerivParams(
            ro, zo, rp.psi_in, rp.sq_in, deriv1(rp.sq_in),
            psio, 0, 0, 0, 0, Eq.DirectBField(), (Ref(1), Ref(1)), Ref(1)
        )

        # Reference Roots.Newton using value_gradient (isolates inline Newton loop parity to 0 ULP)
        # and reference Roots.Newton using direct_get_bfield! (checks FMA-vs-SSE2 bound).
        function ref_direct_refine_vg(rfac::Float64, eta::Float64, psi0::Float64, p::Eq.FieldLineDerivParams)::Float64
            sin_eta, cos_eta = sincos(eta)
            function fg(rfac_inner)
                r = p.ro + rfac_inner * cos_eta
                z = p.zo + rfac_inner * sin_eta
                val, (psir, psiz) = FastInterpolations.value_gradient(p.psi_in, (r, z); hint=p.psi_hint)
                fx = val - psi0
                return (fx, fx / (psir * cos_eta + psiz * sin_eta))
            end
            return Eq.find_zero(fg, rfac, Eq.Roots.Newton();
                atol=1e-12 * abs(psi0), rtol=1e-12, maxevals=50)
        end

        function ref_direct_refine_bf(rfac::Float64, eta::Float64, psi0::Float64, p::Eq.FieldLineDerivParams)::Float64
            sin_eta, cos_eta = sincos(eta)
            function f(rfac_inner)
                r = p.ro + rfac_inner * cos_eta
                z = p.zo + rfac_inner * sin_eta
                Eq.direct_get_bfield!(p.bfield, r, z, p.psi_in, p.sq_in,
                    p.sq_in_deriv, p.psio; derivs=0, hint=p.psi_hint,
                    sq_hint=p.sq_hint, need_profiles=false)
                return p.bfield.psi - psi0
            end
            function fp(rfac_inner)
                r = p.ro + rfac_inner * cos_eta
                z = p.zo + rfac_inner * sin_eta
                Eq.direct_get_bfield!(p.bfield, r, z, p.psi_in, p.sq_in,
                    p.sq_in_deriv, p.psio; derivs=1, hint=p.psi_hint,
                    sq_hint=p.sq_hint, need_profiles=false)
                return p.bfield.psir * cos_eta + p.bfield.psiz * sin_eta
            end
            return Eq.find_zero((f, fp), rfac, Eq.Roots.Newton();
                atol=1e-12 * abs(psi0), rtol=1e-12, maxevals=50)
        end

        # Pass refine_fn as a concrete argument (no captured closure) so @optlevel 0 in test/runtests.jl
        # does not box the callee or params.
        function measure_refine_alloc(refine_fn, rf::Float64, eta::Float64, psi0::Float64, p)
            refine_fn(rf, eta, psi0, p)
            return @allocated refine_fn(rf, eta, psi0, p)
        end

        # 144 real off-surface points across near-axis, mid-radius, and near-separatrix surfaces,
        # covering both tiny Vern9-scale perturbations (0, 1e-13, 1e-12) and large (±1e-4) offsets.
        pts = NTuple{3,Float64}[]
        perts = (0.0, 1e-13, 1e-12, -1e-11, 1e-4, -1e-4)
        for ipsi in (2, 16, 32, 48, 60, 65)
            pf = eq.rzphi_xs[ipsi]
            psi0 = psio * (1.0 - pf)
            for k in 1:4
                th = (k - 1) / 4 + 0.03 * ipsi / 65
                r2 = eq.rzphi_rsquared((pf, th))
                off = eq.rzphi_offset((pf, th))
                eta = 2π * (th + off)
                r_base = sqrt(r2)
                for pert in perts
                    push!(pts, (r_base * (1.0 + pert), eta, psi0))
                end
            end
        end
        @test length(pts) == 144

        # Warm up helper specialization before allocation check
        measure_refine_alloc(Eq.direct_refine, pts[1]..., params_inline)
        max_dr = 0.0
        max_dr_bf = 0.0
        max_alloc = 0
        for (rf, eta, psi0) in pts
            r_ref = ref_direct_refine_vg(rf, eta, psi0, params_ref)
            r_ref_bf = ref_direct_refine_bf(rf, eta, psi0, params_ref)
            r_new = Eq.direct_refine(rf, eta, psi0, params_inline)
            max_dr = max(max_dr, abs(r_new - r_ref))
            max_dr_bf = max(max_dr_bf, abs(r_new - r_ref_bf))
            max_alloc = max(max_alloc, measure_refine_alloc(Eq.direct_refine, rf, eta, psi0, params_inline))
        end
        @test max_dr == 0.0
        @test max_dr_bf <= 4 * eps(Float64)
        @test max_alloc == 0

        # Edge cases matching Roots.Newton semantics:
        # 1. Non-finite inputs fail loudly with Roots.ConvergenceFailed.
        @test_throws Eq.Roots.ConvergenceFailed Eq.direct_refine(NaN, 0.0, psio * 0.5, params_inline)
        @test_throws Eq.Roots.ConvergenceFailed Eq.direct_refine(Inf, 0.0, psio * 0.5, params_inline)

        # 2. Zero derivative on a flat cubic spline: non-zero residual fails loudly, exact zero returns rfac.
        flat_xs = collect(range(0.0, 4.0; length=6))
        flat_ys = collect(range(-2.0, 2.0; length=6))
        flat_psi = cubic_interp((flat_xs, flat_ys), fill(1.5, 6, 6); extrap=ExtendExtrap())
        flat_params = Eq.FieldLineDerivParams(
            2.0, 0.0, flat_psi, rp.sq_in, deriv1(rp.sq_in),
            1.5, 0, 0, 0, 0, Eq.DirectBField(), (Ref(1), Ref(1)), Ref(1)
        )
        @test_throws Eq.Roots.ConvergenceFailed Eq.direct_refine(0.3, 0.5, 1.0, flat_params)
        @test Eq.direct_refine(0.3, 0.5, 1.5, flat_params) == 0.3

        # 3. Unreachable root on a positive convex quadratic (always >= 1.0, target 0.0): max-iter fails loudly.
        quad_psi = cubic_interp((flat_xs, flat_ys), [1.0 + (x - 2.0)^2 + y^2 for x in flat_xs, y in flat_ys]; extrap=ExtendExtrap())
        quad_params = Eq.FieldLineDerivParams(
            2.0, 0.0, quad_psi, rp.sq_in, deriv1(rp.sq_in),
            1.0, 0, 0, 0, 0, Eq.DirectBField(), (Ref(1), Ref(1)), Ref(1)
        )
        @test_throws Eq.Roots.ConvergenceFailed Eq.direct_refine(0.5, 0.0, 0.0, quad_params)
    end

    @testset "Construction guards dead equilibrium_gse! on diagnose flags" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        g65_src = joinpath(@__DIR__, "test_data", "TokaMaker_ifile", "g65.geqdsk")

        mktempdir() do tmpdir
            g65_copy = joinpath(tmpdir, "g65.geqdsk")
            cp(g65_src, g65_copy)
            cfg = Eq.EquilibriumConfig(;
                eq_filename=g65_copy, eq_type="efit", jac_type="hamada",
                grid_type="core_edge_packed", mpsi=16, mtheta=32, psilow=0.01, psihigh=0.99
            )
            eq = Eq.PlasmaEquilibrium(cfg)

            # Default flags are false/false: no GSE HDF5 files should be written during construction.
            @test !eq.params.diagnose_src
            @test !eq.params.diagnose_maxima
            for fname in ("gsec.h5", "gse.h5", "gsei.h5")
                @test !isfile(joinpath(tmpdir, fname))
            end

            # Helper spy verifying exact invocation condition for all 4 flag combinations.
            function run_guard_spy(diagnose_src::Bool, diagnose_maxima::Bool)
                eq.params.diagnose_src = diagnose_src
                eq.params.diagnose_maxima = diagnose_maxima
                calls = Ref(0)
                seen_eq = Ref{Any}(nothing)
                ret = Eq._maybe_run_equilibrium_gse!(eq, e -> (calls[] += 1; seen_eq[] = e; :ran))
                return calls[], seen_eq[], ret
            end

            # (c) false/false skips equilibrium_gse!
            c_ff, s_ff, r_ff = run_guard_spy(false, false)
            @test c_ff == 0
            @test s_ff === nothing
            @test r_ff === nothing

            # (a) diagnose_src=true invokes equilibrium_gse!
            c_tf, s_tf, r_tf = run_guard_spy(true, false)
            @test c_tf == 1
            @test s_tf === eq
            @test r_tf === :ran

            # (b) diagnose_maxima=true independently invokes equilibrium_gse!
            c_ft, s_ft, r_ft = run_guard_spy(false, true)
            @test c_ft == 1
            @test s_ft === eq
            @test r_ft === :ran

            # Both true also invokes once
            c_tt, s_tt, r_tt = run_guard_spy(true, true)
            @test c_tt == 1
            @test s_tt === eq
            @test r_tt === :ran

            # Bit-identical PlasmaEquilibrium proof: calling equilibrium_gse!(eq) directly with
            # false/false mutates ZERO fields of `eq` or `eq.params`.
            eq.params.diagnose_src = false
            eq.params.diagnose_maxima = false
            snap_params = [deepcopy(getfield(eq.params, f)) for f in fieldnames(Eq.EquilibriumParameters)]
            snap_q = copy(eq.profiles.q_spline.y)
            snap_F = copy(eq.profiles.F_spline.y)
            snap_P = copy(eq.profiles.P_spline.y)
            snap_dV = copy(eq.profiles.dVdpsi_spline.y)
            snap_r2 = copy(eq.rzphi_rsquared.nodal_derivs.partials)
            snap_off = copy(eq.rzphi_offset.nodal_derivs.partials)
            snap_nu = copy(eq.rzphi_nu.nodal_derivs.partials)
            snap_jac = copy(eq.rzphi_jac.nodal_derivs.partials)
            snap_B = copy(eq.eqfun_B.nodal_derivs.partials)
            snap_m1 = copy(eq.eqfun_metric1.nodal_derivs.partials)
            snap_m2 = copy(eq.eqfun_metric2.nodal_derivs.partials)
            snap_axis = (eq.ro, eq.zo, eq.psio)

            gse_res = Eq.equilibrium_gse!(eq)
            @test all(isfinite, gse_res.error)
            @test [getfield(eq.params, f) for f in fieldnames(Eq.EquilibriumParameters)] == snap_params
            @test eq.profiles.q_spline.y == snap_q
            @test eq.profiles.F_spline.y == snap_F
            @test eq.profiles.P_spline.y == snap_P
            @test eq.profiles.dVdpsi_spline.y == snap_dV
            @test eq.rzphi_rsquared.nodal_derivs.partials == snap_r2
            @test eq.rzphi_offset.nodal_derivs.partials == snap_off
            @test eq.rzphi_nu.nodal_derivs.partials == snap_nu
            @test eq.rzphi_jac.nodal_derivs.partials == snap_jac
            @test eq.eqfun_B.nodal_derivs.partials == snap_B
            @test eq.eqfun_metric1.nodal_derivs.partials == snap_m1
            @test eq.eqfun_metric2.nodal_derivs.partials == snap_m2
            @test (eq.ro, eq.zo, eq.psio) == snap_axis

            # Real E2E diagnostic write when diagnose_src=true (no mock): writes gsec/gse/gsei.h5.
            eq.params.diagnose_src = true
            eq.params.diagnose_maxima = false
            gse_written = Eq._maybe_run_equilibrium_gse!(eq)
            @test gse_written !== nothing
            @test all(isfinite, gse_written.error)
            for fname in ("gsec.h5", "gse.h5", "gsei.h5")
                @test isfile(joinpath(tmpdir, fname))
            end
        end
    end

    @testset "DirectByInversion nodal classify_topology and pooled contour resample" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium

        # Reference classify_topology via full grid interpolation.
        function ref_classify_topology(rp::Eq.DirectRunInput, psio::Float64; xpt_threshold::Float64=0.05)
            R_grid, Z_grid = rp.psi_in_xs, rp.psi_in_ys
            nZ = length(Z_grid)
            mid_Z = nZ ÷ 2
            min_lo = minimum(rp.psi_in((R, Z_grid[j])) for j in 1:mid_Z, R in R_grid)
            min_hi = minimum(rp.psi_in((R, Z_grid[j])) for j in (mid_Z+1):nZ, R in R_grid)
            lo = min_lo / psio < xpt_threshold
            hi = min_hi / psio < xpt_threshold
            return lo && hi ? :double_null : lo ? :sn_lower : hi ? :sn_upper : :limited
        end

        shipped = (
            joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk"),
            joinpath(@__DIR__, "test_data", "CHEASE_test_data", "EQDSK_COCOS_02"),
            joinpath(@__DIR__, "test_data", "TokaMaker_ifile", "g65.geqdsk")
        )
        for gf in shipped
            rp = Eq.run_input(Eq.EquilibriumConfig(; eq_filename=gf, eq_type="efit"), nothing)
            Eq.direct_position!(rp)
            @test Eq.classify_topology(rp, rp.psio) == ref_classify_topology(rp, rp.psio)
        end

        # Mismatched grid fallback (psi_in_xs/ys narrower than psi_in.grids) still matches oracle.
        rp_g65 = Eq.run_input(Eq.EquilibriumConfig(; eq_filename=shipped[3], eq_type="efit"), nothing)
        Eq.direct_position!(rp_g65)
        rp_sub = Eq.DirectRunInput(
            rp_g65.config, rp_g65.sq_in, rp_g65.psi_in,
            rp_g65.psi_in_xs[2:end-1], rp_g65.psi_in_ys[2:end-1],
            rp_g65.rmin, rp_g65.rmax, rp_g65.zmin, rp_g65.zmax,
            rp_g65.psio, rp_g65.bt_sign, rp_g65.ip_sign, nothing
        )
        @test Eq.classify_topology(rp_sub, rp_sub.psio) == ref_classify_topology(rp_sub, rp_sub.psio)

        # Pooled _ContourResampleScratch across surfaces with non-monotone vertex counts
        # (small -> large -> small) must be bit-exact vs fresh unpooled calls with zero aliasing.
        rp_d = Eq.run_input(Eq.EquilibriumConfig(; eq_filename=shipped[2], eq_type="efit"), nothing)
        ro, zo, _, _ = Eq.direct_position!(rp_d)
        ψ_grid = rp_d.psi_in.nodal_derivs.partials[1, :, :]
        theta_grid = collect(range(0.0, 1.0; length=65))
        scratch = Eq._ContourResampleScratch()
        R_pool = Matrix{Float64}(undef, 3, length(theta_grid))
        Z_pool = Matrix{Float64}(undef, 3, length(theta_grid))
        R_fresh = Matrix{Float64}(undef, 3, length(theta_grid))
        Z_fresh = Matrix{Float64}(undef, 3, length(theta_grid))
        nv_seen = Int[]
        for (row, pf) in enumerate((0.15, 0.90, 0.20))
            cl = Eq.Ctr.contour(rp_d.psi_in_xs, rp_d.psi_in_ys, ψ_grid, rp_d.psio * (1.0 - pf))
            curve = Eq.select_plasma_contour(Eq.Ctr.lines(cl), ro, zo)
            @test curve !== nothing
            push!(nv_seen, length(Eq.Ctr.vertices(curve)))
            Eq.resample_contour_to_theta_grid!(@view(R_pool[row, :]), @view(Z_pool[row, :]), curve, ro, zo, theta_grid, scratch)
            Eq.resample_contour_to_theta_grid!(@view(R_fresh[row, :]), @view(Z_fresh[row, :]), curve, ro, zo, theta_grid)
        end
        @test nv_seen[1] < nv_seen[2] && nv_seen[2] > nv_seen[3]
        @test R_pool == R_fresh
        @test Z_pool == Z_fresh
    end

    @testset "GFile _read_1d_gfile_format parity and edge-case fuzzing" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium

        # Baseline join-based parser for bit-exact differential verification on shipped g-files.
        function baseline_read_1d(lines_block::AbstractVector{<:AbstractString}, num_values::Int)
            data_str = join(lines_block)
            field_width = 16
            parsed = Float64[]
            num_read = 0
            safe_len = (length(data_str) ÷ field_width) * field_width
            for i in 1:field_width:safe_len
                num_read >= num_values && break
                val_str = strip(@view(data_str[i:(i+field_width-1)]))
                if !isempty(val_str)
                    push!(parsed, parse(Float64, val_str))
                    num_read += 1
                end
            end
            return parsed
        end

        shipped_gfiles = (
            joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk"),
            joinpath(@__DIR__, "..", "examples", "efit_fixedbdy_separatrix_example", "eq_eps0.0500000_k1.000_d0.000.geqdsk"),
            joinpath(@__DIR__, "test_data", "TokaMaker_ifile", "g65.geqdsk"),
            joinpath(@__DIR__, "test_data", "CHEASE_test_data", "EQDSK_COCOS_02")
        )
        for gf in shipped_gfiles
            lines = readlines(gf)
            parts = split(lines[1])
            nw = parse(Int, parts[end-1])
            nh = parse(Int, parts[end])
            @test Eq._read_1d_gfile_format(@view(lines[2:5]), 20) == baseline_read_1d(lines[2:5], 20)
            idx = 6
            for npts in (nw, nw, nw, nw, nw * nh, nw)
                nlines = cld(npts, 5)
                blk = @view lines[idx:(idx+nlines-1)]
                @test Eq._read_1d_gfile_format(blk, npts) == baseline_read_1d(blk, npts)
                idx += nlines
            end
        end

        # Dense Fortran 5e16.9 scientific notation with abutting negative values and zero separating spaces.
        dense_lines = [
            " 1.234567890E-01-2.345678900E-02 3.456789010E+00-4.567890120E-03-5.678901230E-12",
            "-1.234567890E-01-2.345678900E-02  1.23456789E-01 -2.34567890E-02 0.000000000E+00"
        ]
        dense_vals = @test_logs Eq._read_1d_gfile_format(dense_lines, 10)
        @test dense_vals == [
            1.234567890e-01, -2.345678900e-02, 3.456789010e+00, -4.567890120e-03, -5.678901230e-12,
            -1.234567890e-01, -2.345678900e-02, 1.23456789e-01, -2.34567890e-02, 0.0
        ]
        @test Eq._read_1d_gfile_format(dense_lines, 7) == dense_vals[1:7]

        # Blank 16-char fields are silently skipped; malformed non-blank fields warn and skip.
        blank_line = ["                " * " 2.500000000E+00" * "                "]
        @test (@test_logs Eq._read_1d_gfile_format(blank_line, 1)) == [2.5]
        bad_line = [" 1.000000000E+00   not_a_float  -3.000000000E+00"]
        bad_vals = @test_logs (:warn, r"Parsing error for substring: 'not_a_float'") Eq._read_1d_gfile_format(bad_line, 2)
        @test bad_vals == [1.0, -3.0]

        # Non-ASCII line does not throw StringIndexError; skips malformed UTF-8 field and parses valid neighbor.
        utf8_line = ["   αβγδεζηθικλμ -4.250000000E+00"]
        utf8_vals = @test_logs (:warn, r"Parsing error") Eq._read_1d_gfile_format(utf8_line, 1)
        @test utf8_vals == [-4.25]

        # Truncated lines / short reads warn and return exact trimmed length (zero undef tail).
        trunc_vals = @test_logs (:warn, r"Expected 3 values, but only read 1") Eq._read_1d_gfile_format(
            [" 1.500000000E+00-2.34567"], 3
        )
        @test length(trunc_vals) == 1 && trunc_vals[1] == 1.5

        empty_vals = @test_logs (:warn, r"Expected 2 values, but only read 0") Eq._read_1d_gfile_format(String[], 2)
        @test isempty(empty_vals)
        @test isempty(@test_logs Eq._read_1d_gfile_format(dense_lines, 0))

        # Missing trailing newline on a real g-file parses bit-identically; truncated g-file errors loudly.
        g65_path = shipped_gfiles[3]
        ref_ingest = Eq.read_efit(Eq.EquilibriumConfig(; eq_filename=g65_path, eq_type="efit")).ingest
        mktempdir() do tmpdir
            raw_bytes = read(g65_path)
            no_nl_path = joinpath(tmpdir, "g65_no_trailing_nl.geqdsk")
            write(no_nl_path, rstrip(String(raw_bytes), ('\n', '\r')))
            no_nl_ingest = Eq.read_efit(Eq.EquilibriumConfig(; eq_filename=no_nl_path, eq_type="efit")).ingest
            @test no_nl_ingest.sq_fs == ref_ingest.sq_fs
            @test no_nl_ingest.psi_rz == ref_ingest.psi_rz
            @test no_nl_ingest.psio == ref_ingest.psio
            @test no_nl_ingest.bt_sign == ref_ingest.bt_sign
            @test no_nl_ingest.ip_sign == ref_ingest.ip_sign

            # Truncated g-file (chopped mid-psi block) must fail loudly rather than return garbage.
            trunc_path = joinpath(tmpdir, "g65_truncated.geqdsk")
            write(trunc_path, join(readlines(g65_path)[1:40], "\n"))
            @test_throws Exception Eq.read_efit(Eq.EquilibriumConfig(; eq_filename=trunc_path, eq_type="efit"))
        end
    end
end
