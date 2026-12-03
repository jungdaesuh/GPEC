@testset "optional package extensions" begin
    using Test

    # The package's own project has IMASdd and DelaunayTriangulation as weak dependencies, so a fresh
    # process that only does `using GeneralizedPerturbedEquilibrium` must not load either of them.
    project = pkgdir(GeneralizedPerturbedEquilibrium)
    script = """
    using Test
    using GeneralizedPerturbedEquilibrium

    function caught(f)
        try
            f()
        catch e
            return e
        end
        error("expected an exception")
    end

    @testset "GPEC loads without its weak dependencies" begin
        loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
        @test !("IMASdd" in loaded)
        @test !("DelaunayTriangulation" in loaded)

        D = GeneralizedPerturbedEquilibrium.Tearing.Dispersion
        @test !D.has_amr_triangulation()
        amr = D.amr_scan(Q -> ComplexF64(Q) - (0.3 + 0.4im), (-1.0, 1.0), (-1.0, 1.0); nre0=4, nim0=4, passes=1)
        err = caught(() -> D.find_growth_rates(amr, 1.0))
        @test err isa ArgumentError
        @test occursin("using DelaunayTriangulation", sprint(showerror, err))

        # Default [Tearing] (scan_mode = "amr") must fail fast before loading the equilibrium.
        mktempdir() do tmp
            open(joinpath(tmp, "gpec.toml"), "w") do io
                write(io, "[Equilibrium]\\neq_type = \\"efit\\"\\neq_filename = \\"does_not_exist.geqdsk\\"\\n\\n[ForceFreeStates]\\nnn = 1\\n\\n[Tearing]\\ninner_model = \\"SLAYER\\"\\n")
            end
            err = caught(() -> GeneralizedPerturbedEquilibrium.main([tmp]; write_output=false))
            @test err isa ArgumentError
            @test occursin("using DelaunayTriangulation", sprint(showerror, err))
            @test occursin("scan_mode = \\"brute_force\\"", sprint(showerror, err))
        end

        # Toroidal-layer [Tearing] (GGJ) fails fast without suggesting brute_force, and rejects brute_force early.
        mktempdir() do tmp
            open(joinpath(tmp, "gpec.toml"), "w") do io
                write(io, "[Equilibrium]\\neq_type = \\"efit\\"\\neq_filename = \\"does_not_exist.geqdsk\\"\\n\\n[ForceFreeStates]\\nnn = 1\\n\\n[Tearing]\\ninner_model = \\"GGJ\\"\\n")
            end
            err = caught(() -> GeneralizedPerturbedEquilibrium.main([tmp]; write_output=false))
            @test err isa ArgumentError
            @test occursin("using DelaunayTriangulation", sprint(showerror, err))
            @test !occursin("brute_force", sprint(showerror, err))

            open(joinpath(tmp, "gpec.toml"), "w") do io
                write(io, "[Equilibrium]\\neq_type = \\"efit\\"\\neq_filename = \\"does_not_exist.geqdsk\\"\\n\\n[ForceFreeStates]\\nnn = 1\\n\\n[Tearing]\\ninner_model = \\"GGJ\\"\\n\\n[Tearing.search]\\nscan_mode = \\"brute_force\\"\\n")
            end
            err2 = caught(() -> GeneralizedPerturbedEquilibrium.main([tmp]; write_output=false))
            @test err2 isa ArgumentError
            @test occursin("Toroidal-layer tearing", sprint(showerror, err2))
        end

        # Direct solve() fails fast before layer setup, with model-appropriate messages.
        err = caught(() -> GeneralizedPerturbedEquilibrium.solve(
            GeneralizedPerturbedEquilibrium.TearingProblem(nothing),
            GeneralizedPerturbedEquilibrium.SLAYERModel()))
        @test err isa ArgumentError
        @test occursin("using DelaunayTriangulation", sprint(showerror, err))
        @test occursin("brute_force", sprint(showerror, err))

        tor_cfg = GeneralizedPerturbedEquilibrium.TearingConfig(; gamma_range=(1.0, 10.0), omega_range=(-10.0, 10.0))
        for model in (GeneralizedPerturbedEquilibrium.GGJModel(), GeneralizedPerturbedEquilibrium.CCCModel())
            err_tor = caught(() -> GeneralizedPerturbedEquilibrium.solve(
                GeneralizedPerturbedEquilibrium.TearingProblem(nothing), model; config=tor_cfg))
            @test err_tor isa ArgumentError
            @test occursin("using DelaunayTriangulation", sprint(showerror, err_tor))
            @test !occursin("brute_force", sprint(showerror, err_tor))
        end

        err = caught(() -> GeneralizedPerturbedEquilibrium.main(["."]; dd="not_a_dd"))
        @test err isa ArgumentError
        @test occursin("using IMASdd", sprint(showerror, err))

        err = caught(() -> GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(
            GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(; eq_type="imas", eq_filename="mock")))
        @test err isa ErrorException
        @test occursin("IMASdd", sprint(showerror, err))
    end

    println("EXTENSION_SUBPROCESS_PASS")
    """

    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project -e $script`
    output = IOBuffer()
    ok = success(pipeline(cmd; stdout=output, stderr=output))
    log = String(take!(output))
    ok || @error "extension subprocess failed" log
    @test ok
    @test occursin("EXTENSION_SUBPROCESS_PASS", log)
end
