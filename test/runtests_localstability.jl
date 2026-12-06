using HDF5
using TOML

const _HAS_LOW_ORDER_RK = Base.find_package("OrdinaryDiffEqLowOrderRK") !== nothing
if _HAS_LOW_ORDER_RK
    import OrdinaryDiffEqLowOrderRK
end

# The LocalStability stage on the coarse Solovev fixture deck (mpsi=16): the named profiles of
# solve(LocalStabilityProblem, Ballooning()) against their kernels.
@testset "LocalStability" begin
    GPEC = GeneralizedPerturbedEquilibrium
    LS = GPEC.LocalStability
    template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
    deck = TOML.parsefile(joinpath(template, "gpec.toml"))
    equil = GPEC.Equilibrium.PlasmaEquilibrium(
        GPEC.equilibrium_config(deck, template),
        GPEC.analytic_config(deck)
    )
    xs = equil.profiles.xs
    res = solve(LocalStabilityProblem(equil), Ballooning())

    @testset "problem settings reach the kernels" begin
        problem = LocalStabilityProblem(equil; theta_k=0.25, alpha_boundary_scan=false)
        shifted = solve(problem, Ballooning(); verbose=false)
        expected = zeros(Float64, length(xs), 5)
        LS.compute_ballooning_stability!(expected, equil; theta_k=problem.theta_k, ode_tol=1e-8, verbose=false)
        @test shifted.ballooning_Delta_prime == expected[:, 4]
        @test isempty(shifted.alpha_critical)
        @test_throws MethodError Ballooning(; theta_k=0.25)
        @test_throws MethodError Ballooning(; alpha_boundary_scan=false)
        @test_throws MethodError Ballooning(; verbose=true)
    end

    @testset "profiles match their kernels" begin
        @test res isa LocalStabilityResult
        @test res.psi == xs
        for i in eachindex(xs)
            di = LS.prepare_ballooning_coefficients(i, equil).di
            h = LS.resistive_interchange_h(i, equil)
            @test res.D_I[i] ≈ di rtol = 1e-14
            @test res.D_R[i] ≈ di + (h - 0.5)^2 rtol = 1e-12
            @test LS.mercier_D_I(res, xs[i]) ≈ res.D_I[i] rtol = 1e-12
        end
        @test all(isfinite, res.ballooning_Delta_prime)
    end

    @testset "α boundary is NaN outside its scan window" begin
        @test res.ballooning_psi == xs
        inside = [LS._in_ballooning_scan_window(p, xs[end]) for p in xs]
        @test any(inside) && !all(inside)
        @test all(isfinite, res.alpha[inside])
        @test all(isnan, res.alpha[.!inside])
        @test all(isnan, res.alpha_critical[.!inside])
    end

    @testset "the α scan can be switched off" begin
        quick = solve(LocalStabilityProblem(equil; alpha_boundary_scan=false), Ballooning())
        @test isempty(quick.ballooning_psi) && isempty(quick.alpha) && isempty(quick.alpha_critical)
        @test quick.D_I == res.D_I
        @test quick.ballooning_Delta_prime == res.ballooning_Delta_prime
    end

    @testset "numerical knobs reach the kernels" begin
        narrow = solve(LocalStabilityProblem(equil), Ballooning(; psi_window=(0.3, 0.7)); verbose=false)
        inside = [0.3 <= p <= 0.7 for p in xs]
        @test all(isfinite, narrow.alpha[inside])
        @test all(isnan, narrow.alpha[.!inside])
        @test narrow.alpha[inside] == res.alpha[inside]

        loose = solve(LocalStabilityProblem(equil; alpha_boundary_scan=false), Ballooning(; ode_tol=1e-6))
        @test loose.D_I == res.D_I
        @test loose.ballooning_Delta_prime ≈ res.ballooning_Delta_prime rtol = 1e-3
        @test loose.ballooning_Delta_prime != res.ballooning_Delta_prime
    end

    @testset "solve writes no file" begin
        mktempdir() do dir
            cd(dir) do
                solve(LocalStabilityProblem(equil; alpha_boundary_scan=false), Ballooning())
            end
            @test isempty(readdir(dir))
        end
    end

    # Copy the fixture deck into `dir` with HDF5 output on, no [LocalStability] section, and the
    # given `[ForceFreeStates]` keys and extra sections.
    function _deck(dir; ffs_extra=Dict{String,Any}(), sections=Dict{String,Any}())
        for name in readdir(template)
            cp(joinpath(template, name), joinpath(dir, name))
        end
        toml_path = joinpath(dir, "gpec.toml")
        inputs = TOML.parsefile(toml_path)
        foreach(section -> delete!(inputs, section), ("LocalStability", "Ballooning"))
        merge!(inputs["ForceFreeStates"], ffs_extra)
        merge!(inputs, sections)
        open(io -> TOML.print(io, inputs), toml_path, "w")
        return dir
    end
    _h5_local_stability(dir) =
        h5open(joinpath(dir, "gpec.h5"), "r") do f
            Dict(k => read(f, "LocalStability/$k") for k in keys(f["LocalStability"]))
        end
    ls_section = Dict{String,Any}("LocalStability" => Dict{String,Any}())

    @testset "deck section and solve give identical results" begin
        mktempdir() do dir
            run = GPEC.main([_deck(dir; sections=ls_section)])
            for name in fieldnames(LocalStabilityResult)
                name in (:di_psi, :problem) && continue
                @test isequal(getfield(run.local_stability, name), getfield(res, name))
            end
            # Each run solves its own equilibrium, so the problems compare by their settings.
            @test run.local_stability.problem.theta_k == res.problem.theta_k
            @test run.local_stability.problem.alpha_boundary_scan == res.problem.alpha_boundary_scan
            h5 = _h5_local_stability(dir)
            @test h5["D_I"] == res.D_I
            @test isequal(h5["alpha_critical"], res.alpha_critical)
            sing_di = h5open(f -> read(f, "SingularSurfaces/D_I"), joinpath(dir, "gpec.h5"))
            @test !isempty(sing_di)
            @test sing_di == [LS.mercier_D_I(res, s.psifac) for s in run.ffs.surfaces]
        end
    end

    @testset "deck preserves problem settings" begin
        section = Dict{String,Any}("theta_k" => 0.25, "alpha_boundary_scan" => false)
        expected = solve(LocalStabilityProblem(equil; theta_k=0.25, alpha_boundary_scan=false), Ballooning())
        mktempdir() do dir
            run = GPEC.main([_deck(dir; sections=Dict("LocalStability" => section))])
            @test run.local_stability.ballooning_Delta_prime == expected.ballooning_Delta_prime
            @test isempty(run.local_stability.alpha_critical)
        end
    end

    @testset "no section, no stage" begin
        mktempdir() do dir
            run = GPEC.main([_deck(dir)])
            @test run.local_stability === nothing
            @test all(isempty, values(_h5_local_stability(dir)))
        end
    end

    @testset "deck section parsing" begin
        parse(sections...) = GPEC.local_stability_from_deck(Dict{String,Any}(sections...))
        @test_throws ArgumentError parse("LocalStability" => Dict{String,Any}(), "Ballooning" => Dict{String,Any}("n_scna" => 32))
        @test_throws ArgumentError parse("LocalStability" => Dict{String,Any}("n_scan" => 32))
        @test_throws ErrorException parse("Ballooning" => Dict{String,Any}("n_scan" => 32))
        alg = parse("LocalStability" => Dict{String,Any}(), "Ballooning" => Dict{String,Any}("psi_window" => [0.2, 0.8], "n_scan" => 32)).algorithm
        @test alg.psi_window === (0.2, 0.8)
        @test alg.n_scan == 32
        @test parse() === nothing
        ls = parse("LocalStability" => Dict{String,Any}("theta_k" => 0.25, "alpha_boundary_scan" => false))
        @test ls.algorithm == Ballooning()
        @test ls.problem == Dict{Symbol,Any}(:theta_k => 0.25, :alpha_boundary_scan => false)
    end

    @testset "ballooning parity primitives and spline fast-path activation" begin
        # Positive fast-path activation check: 10-basis Δp' spline path must fire on α-boundary scans.
        LS._reset_ballooning_spline_hits!()
        LS._reset_ballooning_pprime_basis_hits!()
        res_fp = solve(LocalStabilityProblem(equil; theta_k=0.0, alpha_boundary_scan=true), Ballooning())
        @test LS._BALLOONING_SPLINE_HITS[] > 0
        @test LS._BALLOONING_PPRIME_BASIS_HITS[] > 0
        @test isequal(res_fp.D_I, res.D_I)
        @test isequal(res_fp.alpha_critical, res.alpha_critical)

        # L4: 10-basis Δp' combination matches fresh `_prepare_ballooning_coefficients` across Δp' and θ_k.
        for tk in (0.0, 0.25)
            base_l4 = LS._build_ballooning_surface_base(8, equil, tk; need_perturb_basis=true)
            ws_l4 = LS._BallooningSplineWorkspace(true)
            for dp in (0.0, -0.35, 0.42, 2.5)
                cd_fast = LS._prepare_ballooning_coefficients(base_l4; corr_qprime=0.0, corr_pprime=dp, compute_di=true, spline_ws=ws_l4)
                cd_ref = LS._prepare_ballooning_coefficients(base_l4; corr_qprime=0.0, corr_pprime=dp, compute_di=true, spline_ws=nothing)
                @test isapprox(cd_fast.ode_coefficient_spline.itp.y, cd_ref.ode_coefficient_spline.itp.y; rtol=1e-14, atol=1e-14)
                # Second-derivative moments z scale as O(1/h²), so 1-ULP nodal differences amplify by ~1/h² before
                # multiplying back by h²/6 in spline evaluation (verified to 1e-14 below).
                @test isapprox(cd_fast.ode_coefficient_spline.itp.z, cd_ref.ode_coefficient_spline.itp.z; rtol=1e-11, atol=1e-11)
                for th_q in (0.13, 0.37, 0.71, 0.94)
                    @test isapprox(cd_fast.ode_coefficient_spline.itp(th_q), cd_ref.ode_coefficient_spline.itp(th_q); rtol=1e-14, atol=1e-14)
                end
                # `_ballooning_theta_scale` computes `a0 - a1^2/(4*a2)`, canceling O(1e4) dp^2 terms
                # down to O(1) at dp=2.5 (amplifying ~2 ULP in a0 to ~1e-13..4e-13 across LLVM versions).
                @test isapprox(cd_fast.ode_coefficient_spline.theta_max, cd_ref.ode_coefficient_spline.theta_max; rtol=1e-12)
                @test isapprox(cd_fast.di, cd_ref.di; rtol=1e-13, atol=1e-13)
            end
        end

        # L3: zero mutation/aliasing of shared BallooningSurfaceBase, θ_k mismatch guard, and ode_tol guard.
        base_l3 = LS._build_ballooning_surface_base(8, equil, 0.0; need_perturb_basis=true)
        base_snap = deepcopy(base_l3)
        cr_cached = LS.ballooning_alpha_crossings(8, equil; theta_k=0.0, max_crossings=1, _base=base_l3)
        cr_fresh = LS.ballooning_alpha_crossings(8, equil; theta_k=0.0, max_crossings=1)
        @test isequal(cr_cached.scales, cr_fresh.scales)
        for fname in fieldnames(LS.BallooningSurfaceBase)
            @test isequal(getfield(base_l3, fname), getfield(base_snap, fname))
        end
        # Mismatched θ_k cached base must be ignored rather than silently reused.
        cr_tk_mismatch = LS.ballooning_alpha_crossings(8, equil; theta_k=0.25, max_crossings=1, _base=base_l3)
        cr_tk_ref = LS.ballooning_alpha_crossings(8, equil; theta_k=0.25, max_crossings=1)
        @test isequal(cr_tk_mismatch.scales, cr_tk_ref.scales)
        # Non-default ode_tol must not leak a coarse Δ'(1.0) into the 1e-8 α-boundary scan.
        res_coarse_scan = solve(LocalStabilityProblem(equil; theta_k=0.0, alpha_boundary_scan=true), Ballooning(; ode_tol=1e-6))
        @test isequal(res_coarse_scan.alpha_critical, res.alpha_critical)
        fs_probe = reshape(collect(1.0:20.0), 4, 5)
        xs_probe = [0.25, 0.5, 1.0, 1.1]
        @test LS._alpha_scan_delta_prime_at_1(fs_probe, xs_probe, 1e-6) === nothing
        @test LS._alpha_scan_delta_prime_at_1(fs_probe, xs_probe, 1e-10) === nothing
        dp1_probe = LS._alpha_scan_delta_prime_at_1(fs_probe, xs_probe, 1e-8)
        @test isequal(dp1_probe, Union{Nothing,Float64}[13.0, 14.0, 15.0, nothing])
        # Cached-base reuse requires the Δp' basis and the requested θ_k.
        @test LS._reusable_alpha_base(base_l3, 0.0) === base_l3
        @test LS._reusable_alpha_base(base_l3, 0.25) === nothing
        @test LS._reusable_alpha_base(nothing, 0.0) === nothing
        base_no_p = LS._build_ballooning_surface_base(8, equil, 0.0; need_perturb_basis=false)
        @test isempty(base_no_p.i_per_P_shifted)
        @test LS._reusable_alpha_base(base_no_p, 0.0) === nothing

        # L1: 5-eval DP5 reuses (f6, g6) for FSAL k7 at t + h (no duplicate consecutive eval at same θ).
        last_th = Ref(NaN)
        dup_evals = Ref(0)
        counting_itp = (out, th; hint=nothing) -> begin
            if th === last_th[]
                dup_evals[] += 1
            end
            last_th[] = th
            out[1] = 1.0; out[2] = 0.0; out[3] = 0.0
            out[4] = 0.05; out[5] = 0.0; out[6] = 1.0; out[7] = 0.1
            out
        end
        ok_cnt, _ = LS._dp5_integrate_ballooning(counting_itp, 0.0, 1.0, LS.SVector(0.0, 1.0), -0.8, -1e-3, 1e-8, zeros(7), Ref(1))
        @test ok_cnt && dup_evals[] == 0

        # Bit-exact spline refit check against fresh `cubic_interp`, plus grid-change rebuild safety.
        theta_grid = collect(range(0.0, 1.0; length=65))
        bf1 = [sin(2pi * k * th) + 0.3 * k for th in theta_grid, k in 1:7]
        bf1[end, :] .= bf1[1, :]
        bf2 = [cos(2pi * k * th) + 0.5 * k for th in theta_grid, k in 1:7]
        bf2[end, :] .= bf2[1, :]
        ws = LS._BallooningSplineWorkspace()
        itp1 = LS._fit_or_refit_ballooning_spline!(ws, theta_grid, copy(bf1))
        itp2 = LS._fit_or_refit_ballooning_spline!(ws, theta_grid, copy(bf2))
        fresh2 = LS.cubic_interp(theta_grid, LS.Series(bf2); bc=LS.PeriodicBC())
        @test itp2.z == fresh2.z
        @test itp2(0.37) == fresh2(0.37)
        theta_grid_alt = collect(range(0.0, 1.0; length=33))
        bf3 = [sin(2pi * k * th) - 0.2 * k for th in theta_grid_alt, k in 1:7]
        bf3[end, :] .= bf3[1, :]
        itp3 = LS._fit_or_refit_ballooning_spline!(ws, theta_grid_alt, copy(bf3))
        fresh3 = LS.cubic_interp(theta_grid_alt, LS.Series(bf3); bc=LS.PeriodicBC())
        @test itp3.z == fresh3.z

        # Near-axis dot3 and 2x2 determinant (including triangular short-circuit) match references.
        for (a, b, c, d) in ((1.0, 2.0, 3.0, 4.0), (1e-8, 3.0, 5.0, 7.0), (0.0, 2.0, 0.0, 4.0),
                             (1.0, 0.0, 3.0, 4.0), (2.0, 5.0, 0.0, 3.0), (-2.5, 1.3, 4.1, -0.7))
            @test LS._ballooning_det2x2(a, b, c, d) == det([a b; c d])
        end
        v1 = LS.SVector(1.2345678901234567, -2.3456789012345678, 3.4567890123456789)
        v2 = LS.SVector(-0.9876543210987654, 4.567890123456789, -1.1111111111111112)
        @test LS._ballooning_dot3(v1, v2) == muladd(v1[3], v2[3], muladd(v1[2], v2[2], v1[1] * v2[1]))
        @test isapprox(LS._ballooning_dot3(v1, v2), dot(collect(v1), collect(v2)); rtol=4 * eps(Float64))

        # Fast-power domain/edge guards (0, subnormal Float32, normal, Inf).
        @test LS._ballooning_fastpower(0.0, 0.17) == 0.0
        @test isapprox(LS._ballooning_fastpower(1e-42, 0.17), (1e-42)^0.17; rtol=1e-12)
        @test isapprox(LS._ballooning_fastpower(0.5, 0.17), 0.5^0.17; rtol=1e-3)
        @test isinf(LS._ballooning_fastpower(Inf, 0.17))

        # Direct parity against OrdinaryDiffEqLowOrderRK.DP5() via compute_ballooning_ode
        # (executed under Pkg.test() where OrdinaryDiffEqLowOrderRK is in [targets].test;
        # cleanly skipped when running direct `--project=. test/runtests.jl` without test extras).
        cd = LS.prepare_ballooning_coefficients(8, equil; theta_k=0.0)
        ode_spec = cd.ode_coefficient_spline
        if _HAS_LOW_ORDER_RK
            got_dp = LS.integrate_ballooning_ode(ode_spec; theta_k=0.0, tol=1e-8).value
            params_ref = (
                itp=ode_spec.itp, coeffs=zeros(Float64, 7),
                theta_min=first(ode_spec.xs), theta_period=last(ode_spec.xs) - first(ode_spec.xs),
                hint=Ref(1)
            )
            prob_l = OrdinaryDiffEqLowOrderRK.ODEProblem(LS.compute_ballooning_ode, LS.SVector(0.0, 1.0), (-ode_spec.theta_max, -LS.MATCHING_POINT), params_ref)
            prob_r = OrdinaryDiffEqLowOrderRK.ODEProblem(LS.compute_ballooning_ode, LS.SVector(0.0, -1.0), (ode_spec.theta_max, LS.MATCHING_POINT), params_ref)
            sol_l = OrdinaryDiffEqLowOrderRK.solve(
                prob_l, OrdinaryDiffEqLowOrderRK.DP5();
                reltol=1e-8, abstol=1e-8, dtmin=1e-10, adaptive=true, save_everystep=false, dense=false, verbose=false)
            sol_r = OrdinaryDiffEqLowOrderRK.solve(
                prob_r, OrdinaryDiffEqLowOrderRK.DP5();
                reltol=1e-8, abstol=1e-8, dtmin=1e-10, adaptive=true, save_everystep=false, dense=false, verbose=false)
            ref_dp = (sol_r.u[end][2] / sol_r.u[end][1]) - (sol_l.u[end][2] / sol_l.u[end][1])
            @test isapprox(got_dp, ref_dp; atol=1e-12, rtol=1e-12)
        else
            loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
            @test !("OrdinaryDiffEqLowOrderRK" in loaded)
        end

        # Direct failure-path tests: initial NaN, late mid-trajectory NaN, minimum-step abort, and maxiters cap.
        bad_init_itp = (out, th; hint=nothing) -> (fill!(out, NaN); out)
        ok_init, y_init = LS._dp5_integrate_ballooning(bad_init_itp, 0.0, 1.0, LS.SVector(0.0, 1.0), -1.0, -1e-3, 1e-8, zeros(7), Ref(1))
        @test !ok_init && all(isnan, y_init)
        @test isnan(LS.integrate_ballooning_ode((xs=theta_grid, itp=bad_init_itp, theta_max=1.0); theta_k=0.0, tol=1e-8).value)

        late_nan_itp = (out, th; hint=nothing) -> begin
            if abs(th - 0.5) < 0.1
                fill!(out, NaN)
            else
                out[1] = 1.0; out[2] = 0.0; out[3] = 0.0
                out[4] = 0.1; out[5] = 0.0; out[6] = 1.0; out[7] = 0.1
            end
            out
        end
        ok_late, y_late = LS._dp5_integrate_ballooning(late_nan_itp, 0.0, 1.0, LS.SVector(0.0, 1.0), -1.0, -1e-3, 1e-8, zeros(7), Ref(1))
        @test !ok_late && all(isnan, y_late)

        sing_dtmin_itp = (out, th; hint=nothing) -> begin
            # Sharp 1/(th - 0.5)^4 pole inside the interval forces step shrinking below dtmin_eff.
            d = th - 0.5
            out[1] = 1.0; out[2] = 0.0; out[3] = 0.0
            out[4] = inv(d * d + 1e-30); out[5] = 0.0; out[6] = 1.0; out[7] = 1e6
            out
        end
        ok_dtmin, y_dtmin = LS._dp5_integrate_ballooning(sing_dtmin_itp, 0.0, 1.0, LS.SVector(0.0, 1.0), -1.0, -1e-3, 1e-8, zeros(7), Ref(1))
        @test !ok_dtmin && all(isnan, y_dtmin)

        ok_maxit, y_maxit = LS._dp5_integrate_ballooning(
            ode_spec.itp, first(ode_spec.xs), last(ode_spec.xs) - first(ode_spec.xs),
            LS.SVector(0.0, 1.0), -ode_spec.theta_max, -LS.MATCHING_POINT, 1e-8, zeros(7), Ref(1);
            maxiters=2
        )
        @test !ok_maxit && all(isnan, y_maxit)
    end

    @testset "fresh-process precompiled FFTW cache safety (mtheta=64)" begin
        # Precompile.jl runs LocalStability at mtheta=64; FFTW plans must never survive
        # pkgimage serialization as C_NULL pointers, and diagnostic counters must start at 0.
        project = pkgdir(GeneralizedPerturbedEquilibrium)
        script = """
        using Test
        using GeneralizedPerturbedEquilibrium
        G = GeneralizedPerturbedEquilibrium
        LS = G.LocalStability
        @test isempty(LS._BALLOONING_FFT_PLAN_CACHE)
        @test LS._BALLOONING_SPLINE_HITS[] == 0
        @test LS._BALLOONING_PPRIME_BASIS_HITS[] == 0
        @test G.Equilibrium._DIRECT_REINIT_HITS[] == 0
        @test G.ForceFreeStates._RICCATI_REINIT_HITS[] == 0
        @test G.KineticForces._BOUNCE_SCRATCH_HITS[] == 0
        eq = G.Equilibrium.PlasmaEquilibrium(
            G.Equilibrium.EquilibriumConfig(; eq_type="sol", jac_type="pest",
                grid_type="core_edge_packed", psilow=1e-4, psihigh=0.9995,
                mpsi=16, mtheta=64, flux_surface_rtol=1e-7),
            G.Equilibrium.SolovevConfig(; mr=64, mz=64, ma=64, elongation=1.6, a=0.33, r0=1.0, q0=1.9)
        )
        res = G.solve(G.LocalStabilityProblem(eq; theta_k=0.0, alpha_boundary_scan=false), G.Ballooning())
        @test all(isfinite, res.D_I)
        @test all(isfinite, res.ballooning_Delta_prime)
        println("FRESH_MTHETA64_PASS")
        """
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project -t 1 -e $script`
        out = IOBuffer()
        ok = success(pipeline(cmd; stdout=out, stderr=out))
        log = String(take!(out))
        ok || @error "fresh mtheta=64 subprocess failed" log
        @test ok
        @test occursin("FRESH_MTHETA64_PASS", log)
    end
end
