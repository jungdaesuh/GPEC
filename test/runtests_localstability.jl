using HDF5
using TOML
import OrdinaryDiffEqLowOrderRK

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
            out[1] = 1.0
            out[2] = 0.0
            out[3] = 0.0
            out[4] = 0.05
            out[5] = 0.0
            out[6] = 1.0
            out[7] = 0.1
            out
        end
        ok_cnt, _ = LS._dp5_integrate_ballooning(counting_itp, 0.0, 1.0, LS.SVector(0.0, 1.0), -0.8, -1e-3, 1e-8, zeros(7), Ref(1))
        @test ok_cnt && dup_evals[] == 0

        # Stage-2 `t + a` CSE parity check: `OrdinaryDiffEqLowOrderRK.DP5` computes `a = dt * a21`
        # before `@muladd t + c1 * dt` (`a21 === c1 === 0.2`), so LLVM CSEs `c1 * dt` with `a`
        # and evaluates stage-2 time as `t + a` (unfused) across LLVM 16/20, native, and mixed runs.
        let t_s2 = 1.0e-5, h_s2 = 1.0e-5 + 8 * 1.0e-7
            @test fma(0.2, h_s2, t_s2) !== (0.2 * h_s2 + t_s2)
            evals_s2 = Float64[]
            const_itp_s2 = (out, th; hint=nothing) -> begin
                push!(evals_s2, th)
                out[1] = 1.0
                out[2] = 0.0
                out[3] = 0.0
                out[4] = 0.0
                out[5] = 0.0
                out[6] = 0.0
                out[7] = 0.0
                out
            end
            ok_s2, _ = LS._dp5_integrate_ballooning(const_itp_s2, 0.0, 1.0, LS.SVector(0.0, 1.0), t_s2, t_s2 + h_s2, 1e-8, zeros(7), Ref(1))
            @test ok_s2 && length(evals_s2) >= 3
            @test evals_s2[3] === (t_s2 + h_s2 * 0.2)
        end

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
        @test LS._ballooning_dot3(v1, v2) == fma(v1[3], v2[3], fma(v1[2], v2[2], v1[1] * v2[1]))
        # The near-cancellation residual is lost if the second product is rounded first.
        @test LS._ballooning_dot3(LS.SVector(-1.0, 1.0 + eps(), 0.0), LS.SVector(1.0, 1.0 - eps(), 0.0)) == -eps()^2
        @test isapprox(LS._ballooning_dot3(v1, v2), dot(collect(v1), collect(v2)); rtol=4 * eps(Float64))

        # Fast-power domain/edge guards (0, subnormal Float32, normal, Inf).
        @test LS._ballooning_fastpower(0.0, 0.17) == 0.0
        @test isapprox(LS._ballooning_fastpower(1e-42, 0.17), (1e-42)^0.17; rtol=1e-12)
        @test isapprox(LS._ballooning_fastpower(0.5, 0.17), 0.5^0.17; rtol=1e-3)
        @test isinf(LS._ballooning_fastpower(Inf, 0.17))

        # Direct parity against OrdinaryDiffEqLowOrderRK.DP5() via compute_ballooning_ode.
        cd = LS.prepare_ballooning_coefficients(8, equil; theta_k=0.0)
        ode_spec = cd.ode_coefficient_spline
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
        # Cross-LLVM & non-FMA DP5 contraction parity: with the same `itp` evaluator,
        # `_dp5_integrate_ballooning_core` must match `OrdinaryDiffEqLowOrderRK.DP5()` bit-for-bit
        # across FMA targets (LLVM 16/20) and non-FMA (`-Cgeneric`) targets, and allocate zero
        # bytes on the direct 6-channel fast path (including explicit mode-0 unfused execution).
        gen_ctx = LS._GenericBallooningEval(
            ode_spec.itp, zeros(Float64, 7),
            first(ode_spec.xs), last(ode_spec.xs) - first(ode_spec.xs), Ref(1)
        )
        ok_gl, y_gl = LS._dp5_integrate_ballooning_core(gen_ctx, LS.SVector(0.0, 1.0), -ode_spec.theta_max, -LS.MATCHING_POINT, 1e-8)
        ok_gr, y_gr = LS._dp5_integrate_ballooning_core(gen_ctx, LS.SVector(0.0, -1.0), ode_spec.theta_max, LS.MATCHING_POINT, 1e-8)
        @test ok_gl && ok_gr
        @test LS._dp5_pair2_mode() in (Int8(0), Int8(1), Int8(2))
        @test y_gl === sol_l.u[end]
        @test y_gr === sol_r.u[end]
        fast_ctx_alloc = LS._try_fast_ballooning_cubic6(
            ode_spec.itp, first(ode_spec.xs), last(ode_spec.xs) - first(ode_spec.xs)
        )
        @test fast_ctx_alloc !== nothing
        function measure_dp5_alloc(fn::F, ctx, y0, t0::Float64, t1::Float64, tol::Float64) where {F}
            fn(ctx, y0, t0, t1, tol)
            return @allocated fn(ctx, y0, t0, t1, tol)
        end
        @test measure_dp5_alloc(
            LS._dp5_integrate_ballooning_core, fast_ctx_alloc,
            LS.SVector(0.0, 1.0), -ode_spec.theta_max, -LS.MATCHING_POINT, 1e-8
        ) == 0
        ok_m0, y_m0 = LS._dp5_integrate_ballooning_loop(
            fast_ctx_alloc, LS.SVector(0.0, 1.0), -ode_spec.theta_max, -LS.MATCHING_POINT, 1e-8, 100_000, Val(0)
        )
        @test ok_m0 && isapprox(y_m0, sol_l.u[end]; atol=1e-12, rtol=1e-12)
        function measure_dp5_m0_alloc(fn::F, ctx, y0, t0::Float64, t1::Float64, tol::Float64) where {F}
            fn(ctx, y0, t0, t1, tol, 100_000, Val(0))
            return @allocated fn(ctx, y0, t0, t1, tol, 100_000, Val(0))
        end
        @test measure_dp5_m0_alloc(
            LS._dp5_integrate_ballooning_loop, fast_ctx_alloc,
            LS.SVector(0.0, 1.0), -ode_spec.theta_max, -LS.MATCHING_POINT, 1e-8
        ) == 0

        # Direct failure-path tests: initial NaN, late mid-trajectory NaN, minimum-step abort, and maxiters cap.
        bad_init_itp = (out, th; hint=nothing) -> (fill!(out, NaN); out)
        ok_init, y_init = LS._dp5_integrate_ballooning(bad_init_itp, 0.0, 1.0, LS.SVector(0.0, 1.0), -1.0, -1e-3, 1e-8, zeros(7), Ref(1))
        @test !ok_init && all(isnan, y_init)
        @test isnan(LS.integrate_ballooning_ode((xs=theta_grid, itp=bad_init_itp, theta_max=1.0); theta_k=0.0, tol=1e-8).value)

        late_nan_itp = (out, th; hint=nothing) -> begin
            if abs(th - 0.5) < 0.1
                fill!(out, NaN)
            else
                out[1] = 1.0
                out[2] = 0.0
                out[3] = 0.0
                out[4] = 0.1
                out[5] = 0.0
                out[6] = 1.0
                out[7] = 0.1
            end
            out
        end
        ok_late, y_late = LS._dp5_integrate_ballooning(late_nan_itp, 0.0, 1.0, LS.SVector(0.0, 1.0), -1.0, -1e-3, 1e-8, zeros(7), Ref(1))
        @test !ok_late && all(isnan, y_late)

        sing_dtmin_itp = (out, th; hint=nothing) -> begin
            # Sharp 1/(th - 0.5)^4 pole inside the interval forces step shrinking below dtmin_eff.
            d = th - 0.5
            out[1] = 1.0
            out[2] = 0.0
            out[3] = 0.0
            out[4] = inv(d * d + 1e-30)
            out[5] = 0.0
            out[6] = 1.0
            out[7] = 1e6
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

    @testset "direct 6-ch periodic cubic evaluator (L2a)" begin
        # Positive activation & reset_caches! check on full LocalStability solve.
        LS._reset_ballooning_direct_cubic_hits!()
        res_l2a = solve(LocalStabilityProblem(equil; theta_k=0.0, alpha_boundary_scan=true), Ballooning())
        @test LS._BALLOONING_DIRECT_CUBIC_HITS[] > 0
        @test isequal(res_l2a.ballooning_Delta_prime, res.ballooning_Delta_prime)
        @test isequal(res_l2a.alpha_critical, res.alpha_critical)
        LS.reset_caches!()
        @test LS._BALLOONING_DIRECT_CUBIC_HITS[] == 0

        # Differential fuzzing (<= 2 ULP) vs FastInterpolations across adversarial θ values,
        # real surface splines, uniform Vector/Range grids, and shifted non-unit periodic domains.
        function _ulp_dist(a::Float64, b::Float64)
            a === b && return 0
            (isnan(a) || isnan(b) || isinf(a) || isinf(b)) && return typemax(Int)
            ia = reinterpret(Int64, a)
            ib = reinterpret(Int64, b)
            ia = ia < 0 ? Int64(typemin(Int64)) - ia : ia
            ib = ib < 0 ? Int64(typemin(Int64)) - ib : ib
            return Int(abs(ia - ib))
        end

        edge_thetas = Float64[-1e-16, -0.0, 0.0, 1e-16, 1.0-1e-16, 1.0, 1.0+1e-16, -3.5, 100.3, -100.3]
        fuzz_thetas = vcat(edge_thetas, [((k * 0.6180339887498949) % 1.0 - 0.5) * 80.0 for k in 1:120])

        # Exactness of x - floor(x) === mod(x, 1.0) on adversarial finite edge values.
        for th in vcat(edge_thetas, Float64[-1e-300, -1e-17, -0.25*eps(1.0), -0.5*eps(1.0), prevfloat(0.0), prevfloat(1.0), nextfloat(1.0)])
            @test (th - floor(th)) === mod(th, 1.0)
        end

        cd_real = LS.prepare_ballooning_coefficients(8, equil; theta_k=0.0)
        ode_real = cd_real.ode_coefficient_spline
        ctx_real = LS._try_fast_ballooning_cubic6(ode_real.itp, first(ode_real.xs), last(ode_real.xs) - first(ode_real.xs))
        @test ctx_real isa LS._FastBallooningCubic6Vec
        ref_buf = zeros(Float64, 7)
        ref_hint = Ref(1)
        tmin_r = first(ode_real.xs)
        tper_r = last(ode_real.xs) - tmin_r
        max_ulp = 0
        max_rel_m0 = 0.0
        for th in fuzz_thetas
            tw = mod(th - tmin_r, tper_r) + tmin_r
            ode_real.itp(ref_buf, tw; hint=ref_hint)
            got = LS._ballooning_eval_6ch_at(ctx_real, th)
            got_m0 = LS._ballooning_eval_6ch_at(ctx_real, th, Val(0))
            for k in 1:6
                max_ulp = max(max_ulp, _ulp_dist(got[k], ref_buf[k]))
                max_rel_m0 = max(max_rel_m0, abs(got_m0[k] - ref_buf[k]) / max(abs(ref_buf[k]), 1.0))
            end
        end
        @test max_ulp <= 2
        @test max_rel_m0 < 1e-14
        @test all(isnan, LS._ballooning_eval_6ch_at(ctx_real, NaN, Val(0)))

        # Uniform StepRangeLen and shifted non-unit periodic domain [theta_min, theta_min + theta_period].
        for (grid, tmin, tper, expected_type) in (
            (range(0.0, 1.0; length=65), 0.0, 1.0, LS._FastBallooningCubic6Range),
            (collect(range(-0.25, 1.25; length=49)), -0.25, 1.5, LS._FastBallooningCubic6Vec),
            (range(-0.25, 1.25; length=49), -0.25, 1.5, LS._FastBallooningCubic6Range)
        )
            bf = [sin(2pi * k * (th - tmin) / tper) + 0.2 * k * cos(4pi * (th - tmin) / tper) for th in grid, k in 1:7]
            bf[:, 7] .= 0.37
            bf[end, :] .= bf[1, :]
            itp_g = LS.cubic_interp(grid, LS.Series(bf); bc=LS.PeriodicBC())
            ctx_g = LS._try_fast_ballooning_cubic6(itp_g, tmin, tper)
            @test ctx_g isa expected_type
            @test ctx_g.pprime_chiprime == 0.37
            h_g = Ref(1)
            mu = 0
            for th in fuzz_thetas
                tw = mod(th - tmin, tper) + tmin
                itp_g(ref_buf, tw; hint=h_g)
                got = LS._ballooning_eval_6ch_at(ctx_g, th)
                for k in 1:6
                    mu = max(mu, _ulp_dist(got[k], ref_buf[k]))
                end
            end
            # Allow up to 4 ULPs (~9e-16) for cross-LLVM FMA contraction on shifted periodic ranges (Julia 1.11).
            @test mu <= 4
            @test all(isnan, LS._ballooning_eval_6ch_at(ctx_g, NaN))
            @test all(isnan, LS._ballooning_eval_6ch_at(ctx_g, Inf))
            @test all(isnan, LS._ballooning_eval_6ch_at(ctx_g, -Inf))
        end

        # Bit-exact integrate_ballooning_ode parity vs wrapped duck-typed generic fallback.
        wrapped_spec = (
            xs=ode_real.xs,
            itp=(out, th; hint=nothing) -> ode_real.itp(out, th; hint=hint),
            theta_max=ode_real.theta_max
        )
        @test LS._try_fast_ballooning_cubic6(wrapped_spec.itp, tmin_r, tper_r) === nothing
        @test LS.integrate_ballooning_ode(ode_real; theta_k=0.0, tol=1e-8).value ==
              LS.integrate_ballooning_ode(wrapped_spec; theta_k=0.0, tol=1e-8).value

        # Guard rejection checks: non-uniform grid, non-constant col 7, and non-periodic BC must fall back.
        u_grid = collect(range(0.0, 1.0; length=33))
        nu_grid = @. u_grid^1.5
        nu_grid[end] = 1.0
        bf_g = [1.0 + 0.1 * sin(2pi * k * th) for th in u_grid, k in 1:7]
        bf_g[:, 7] .= 0.2
        bf_g[end, :] .= bf_g[1, :]
        itp_nu = LS.cubic_interp(nu_grid, LS.Series(copy(bf_g)); bc=LS.PeriodicBC())
        @test LS._try_fast_ballooning_cubic6(itp_nu, 0.0, 1.0) === nothing
        @test isfinite(LS.integrate_ballooning_ode((xs=nu_grid, itp=itp_nu, theta_max=1.5); theta_k=0.0, tol=1e-8).value)

        bf_var7 = copy(bf_g)
        bf_var7[:, 7] .= @. 0.2 + 0.05 * sin(2pi * u_grid)
        bf_var7[end, 7] = bf_var7[1, 7]
        itp_var7 = LS.cubic_interp(u_grid, LS.Series(bf_var7); bc=LS.PeriodicBC())
        @test LS._try_fast_ballooning_cubic6(itp_var7, 0.0, 1.0) === nothing

        itp_np = LS.cubic_interp(u_grid, LS.Series(copy(bf_g)); bc=LS.CubicFit())
        @test LS._try_fast_ballooning_cubic6(itp_np, 0.0, 1.0) === nothing
    end

    @testset "opt-in Ballooning fast_eval (L2b) and fast_alpha_scan (L5)" begin
        # Defaults and 5-arg positional constructor compatibility.
        b_def = Ballooning()
        @test b_def.fast_eval == false
        @test b_def.fast_alpha_scan == false
        b_pos = Ballooning(1e-7, 16, 6.0, 2e-3, (0.2, 0.8))
        @test b_pos.ode_tol == 1e-7 && b_pos.n_scan == 16 && b_pos.max_alpha_scale == 6.0
        @test b_pos.alpha_tol == 2e-3 && b_pos.psi_window == (0.2, 0.8)
        @test b_pos.fast_eval == false && b_pos.fast_alpha_scan == false

        # L2b padded evaluator differential parity vs FastInterpolations on unit & shifted domains.
        edge_thetas = Float64[-1e-16, -0.0, 0.0, 1e-16, 1.0-1e-16, 1.0, 1.0+1e-16, -3.5, 42.3, -42.3]
        fuzz_thetas = vcat(edge_thetas, [((k * 0.6180339887498949) % 1.0 - 0.5) * 40.0 for k in 1:80])
        ref_buf = zeros(Float64, 7)
        for (grid, tmin, tper, expected_unit) in (
            (collect(range(0.0, 1.0; length=65)), 0.0, 1.0, true),
            (range(0.0, 1.0; length=65), 0.0, 1.0, true),
            (collect(range(-0.25, 1.25; length=49)), -0.25, 1.5, false),
            (range(-0.25, 1.25; length=49), -0.25, 1.5, false)
        )
            bf = [sin(2pi * k * (th - tmin) / tper) + 0.2 * k * cos(4pi * (th - tmin) / tper) for th in grid, k in 1:7]
            bf[:, 7] .= 0.37
            bf[end, :] .= bf[1, :]
            itp_g = LS.cubic_interp(grid, LS.Series(bf); bc=LS.PeriodicBC())
            ctx_p = LS._try_fast_ballooning_cubic6_padded(itp_g, tmin, tper)
            @test ctx_p isa LS._FastBallooningCubic6Padded{expected_unit}
            h_g = Ref(1)
            max_err = 0.0
            for th in fuzz_thetas
                tw = mod(th - tmin, tper) + tmin
                itp_g(ref_buf, tw; hint=h_g)
                got = LS._ballooning_eval_6ch_at(ctx_p, th)
                for k in 1:6
                    max_err = max(max_err, abs(got[k] - ref_buf[k]) / max(abs(ref_buf[k]), 1.0))
                end
            end
            @test max_err < 1e-13
            max_err_m0 = 0.0
            for th in fuzz_thetas
                tw = mod(th - tmin, tper) + tmin
                itp_g(ref_buf, tw; hint=h_g)
                got_m0 = LS._ballooning_eval_6ch_at(ctx_p, th, Val(0))
                for k in 1:6
                    max_err_m0 = max(max_err_m0, abs(got_m0[k] - ref_buf[k]) / max(abs(ref_buf[k]), 1.0))
                end
            end
            @test max_err_m0 < 1e-13
            @test all(isnan, LS._ballooning_eval_6ch_at(ctx_p, NaN))
            @test all(isnan, LS._ballooning_eval_6ch_at(ctx_p, Inf))
            @test all(isnan, LS._ballooning_eval_6ch_at(ctx_p, -Inf))
        end

        # L2b guard rejections: non-uniform grid, non-constant col 7, non-periodic BC, duck-typed callable.
        u_grid = collect(range(0.0, 1.0; length=33))
        nu_grid = @. u_grid^1.5
        nu_grid[end] = 1.0
        bf_g = [1.0 + 0.1 * sin(2pi * k * th) for th in u_grid, k in 1:7]
        bf_g[:, 7] .= 0.2
        bf_g[end, :] .= bf_g[1, :]
        @test LS._try_fast_ballooning_cubic6_padded(LS.cubic_interp(nu_grid, LS.Series(copy(bf_g)); bc=LS.PeriodicBC()), 0.0, 1.0) === nothing
        @test LS._try_fast_ballooning_cubic6_padded(LS.cubic_interp(u_grid, LS.Series(copy(bf_g)); bc=LS.CubicFit()), 0.0, 1.0) === nothing
        @test LS._try_fast_ballooning_cubic6_padded((out, th; hint=nothing) -> out, 0.0, 1.0) === nothing

        # Positive activation & parity on Solovev fixture (fast_eval, fast_alpha_scan, and both).
        LS._reset_ballooning_fast_eval_hits!()
        res_fe = solve(LocalStabilityProblem(equil), Ballooning(; fast_eval=true))
        @test LS._BALLOONING_FAST_EVAL_HITS[] > 0
        @test res_fe.D_I == res.D_I
        @test res_fe.D_R == res.D_R
        @test maximum(abs.(res_fe.ballooning_Delta_prime .- res.ballooning_Delta_prime) ./
                      max.(abs.(res.ballooning_Delta_prime), 1e-12)) < 1e-6
        LS.reset_caches!()
        @test LS._BALLOONING_FAST_EVAL_HITS[] == 0

        res_fa = solve(LocalStabilityProblem(equil), Ballooning(; fast_alpha_scan=true))
        @test res_fa.ballooning_Delta_prime == res.ballooning_Delta_prime
        @test isequal(res_fa.alpha_critical, res.alpha_critical)

        LS._reset_ballooning_fast_eval_hits!()
        res_both = solve(LocalStabilityProblem(equil), Ballooning(; fast_eval=true, fast_alpha_scan=true))
        @test LS._BALLOONING_FAST_EVAL_HITS[] > 0
        @test maximum(abs.(res_both.ballooning_Delta_prime .- res.ballooning_Delta_prime) ./
                      max.(abs.(res.ballooning_Delta_prime), 1e-12)) < 1e-6

        # Real-equilibrium α crossings parity (DIII-D-like EFIT coarsened to mpsi=24, mtheta=64).
        d3_geq = joinpath(pkgdir(GPEC), "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk")
        if isfile(d3_geq)
            eq_d3 = GPEC.Equilibrium.PlasmaEquilibrium(
                GPEC.Equilibrium.EquilibriumConfig(; eq_filename=d3_geq, eq_type="efit",
                    jac_type="hamada", grid_type="core_edge_packed", psilow=1e-4, psihigh=0.95,
                    mpsi=24, mtheta=64, flux_surface_rtol=1e-8)
            )
            r_ref = solve(LocalStabilityProblem(eq_d3), Ballooning())
            r_fe = solve(LocalStabilityProblem(eq_d3), Ballooning(; fast_eval=true))
            r_fa = solve(LocalStabilityProblem(eq_d3), Ballooning(; fast_alpha_scan=true))
            r_both = solve(LocalStabilityProblem(eq_d3), Ballooning(; fast_eval=true, fast_alpha_scan=true))
            @test count(isfinite, r_ref.alpha_critical) > 0
            for r_opt in (r_fe, r_fa, r_both)
                @test findall(isfinite, r_opt.alpha_critical) == findall(isfinite, r_ref.alpha_critical)
                idx_f = findall(isfinite, r_ref.alpha_critical)
                @test maximum(abs.(r_opt.alpha_critical[idx_f] .- r_ref.alpha_critical[idx_f]) ./
                              max.(abs.(r_ref.alpha_critical[idx_f]), 1e-12)) < 5e-3
                @test maximum(abs.(r_opt.ballooning_Delta_prime .- r_ref.ballooning_Delta_prime) ./
                              max.(abs.(r_ref.ballooning_Delta_prime), 1e-12)) < 1e-5
            end
        end

        # L5 _ballooning_marginal_crossings unit checks: pole_cap preservation, max_crossings early exit,
        # reversed monotonicity, NaN interior fallback, and strictly fewer evaluations than bisection.
        samples = collect(range(0.0, 6.0; length=25))
        # Smooth function with two roots (1.7, 4.9) and a pole jump at x=2.875 between samples 2.75 and 3.0.
        f_pole(x) = (2.6 <= x <= 3.1) ? (x < 2.875 ? 10.0 : -10.0) : -cos(pi * (x - 0.1) / 3.2)
        evals_bis = Ref(0)
        evals_fast = Ref(0)
        r_bis = LS._ballooning_marginal_crossings(x -> (evals_bis[] += 1; f_pole(x)), samples, 1e-4; pole_cap=3.0)
        r_fast = LS._ballooning_marginal_crossings(x -> (evals_fast[] += 1; f_pole(x)), samples, 1e-4; pole_cap=3.0, fast_root=true)
        @test length(r_fast) == length(r_bis) == 2
        @test issorted(r_fast)
        @test all(abs.(r_fast .- r_bis) .<= 2e-4)
        @test evals_fast[] < evals_bis[]
        # max_crossings=1 early exit
        r_one = LS._ballooning_marginal_crossings(f_pole, samples, 1e-4; pole_cap=3.0, max_crossings=1, fast_root=true)
        @test length(r_one) == 1 && abs(r_one[1] - r_bis[1]) <= 2e-4
        # Reversed sample order (like q'-scan) and NaN interior fallback inside Brent bracket [1.5, 1.25].
        # First Brent secant step from (1.5, 1.25) lands near 1.4116 on the hi-side of the root 1.42.
        nan_hits = Ref(0)
        f_nan_mid(x) =
            if abs(x - 1.4116) < 0.002
                nan_hits[] += 1
                NaN
            else
                (x - 1.42) * exp(0.6 * (x - 1.42))
            end
        rev_samples = reverse(collect(range(0.0, 3.0; length=13)))
        r_rev_bis = LS._ballooning_marginal_crossings(f_nan_mid, rev_samples, 1e-4; fast_root=false)
        nan_hits[] = 0
        r_rev_fast = LS._ballooning_marginal_crossings(f_nan_mid, rev_samples, 1e-4; fast_root=true)
        @test nan_hits[] >= 1
        @test length(r_rev_fast) == 1 && abs(r_rev_fast[1] - 1.42) <= 2e-4 && abs(r_rev_fast[1] - r_rev_bis[1]) <= 2e-4

        # Coarse-only sign change must not emit a phantom root when reeval_bracket=true fine endpoints
        # fail to bracket zero (same sign, NaN, or pole jump).
        let f_coarse(x) = x < 0.75 ? -1e-7 : 1e-7,
            f_fine_pos(x) = 0.5,
            f_fine_nan(x) = NaN,
            xs_r = collect(range(0.0, 1.5; length=4))

            @test isempty(LS._ballooning_marginal_crossings(f_coarse, xs_r, 1e-5;
                fast_root=true, refine_delta_at=f_fine_pos, reeval_bracket=true))
            @test isempty(LS._ballooning_marginal_crossings(f_coarse, xs_r, 1e-5;
                fast_root=true, refine_delta_at=f_fine_nan, reeval_bracket=true))
        end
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
        @test LS._BALLOONING_DIRECT_CUBIC_HITS[] == 0
        @test G.Equilibrium._DIRECT_REINIT_HITS[] == 0
        @test G.ForceFreeStates._RICCATI_REINIT_HITS[] == 0
        @test G.ForceFreeStates._FORWARD_REINIT_HITS[] == 0
        @test G.ForceFreeStates._AUTO_EQUIL_REUSE_HITS[] == 0
        @test G.KineticForces._BOUNCE_SCRATCH_HITS[] == 0
        @test G.KineticForces._TSPL_4CH_HITS[] == 0
        @test G.KineticForces._PITCH_SCRATCH_HITS[] == 0
        @test LS._BALLOONING_FAST_EVAL_HITS[] == 0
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
