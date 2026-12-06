@testset "optional package extensions" begin
    using Test

    # IMASdd stays a weak dependency, while DelaunayTriangulation and OrdinaryDiffEqRosenbrock
    # are test-only extras; default AMR tearing and LAR/SLAYER ODEs run on built-in kernels.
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

    @testset "GPEC loads without optional extensions or pruned extras while AMR tearing works eagerly" begin
        loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
        @test !("IMASdd" in loaded)
        @test !("DelaunayTriangulation" in loaded)
        @test !("OrdinaryDiffEqRosenbrock" in loaded)

        # AMR contour extraction works out of the box without loading DelaunayTriangulation.
        D = GeneralizedPerturbedEquilibrium.Tearing.Dispersion
        amr = D.amr_scan(Q -> ComplexF64(Q) - (0.3 + 0.4im), (-1.0, 1.0), (-1.0, 1.0); nre0=4, nim0=4, passes=1)
        gr = D.find_growth_rates(amr, 1.0)
        @test isfinite(gr.gamma)
        @test abs(gr.Q_root - (0.3 + 0.4im)) < 1e-2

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
