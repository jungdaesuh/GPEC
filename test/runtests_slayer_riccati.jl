const _HAS_ODE_ROSENBROCK_SLAYER = Base.find_package("OrdinaryDiffEqRosenbrock") !== nothing
if _HAS_ODE_ROSENBROCK_SLAYER
    import OrdinaryDiffEqRosenbrock
end

@testset "SLAYER Riccati Δ" begin
    using GeneralizedPerturbedEquilibrium.InnerLayer
    using StaticArrays
    using Statistics: median
    using OrdinaryDiffEqTsit5: Tsit5

    # Reach into the SLAYER submodule to test the BC selector helper
    # without exporting it (it's an internal of the Riccati port).
    _SLAYER_MOD = GeneralizedPerturbedEquilibrium.InnerLayer.SLAYER

    # A reference deuterium case in the *large-D_norm* regime.
    # T_e = T_i = 3 keV (vs 1 keV) lifts D_norm² above the iota_e·P_perp/P_tor^(2/3) threshold:
    # D_norm² ∝ T_e² but threshold ∝ T_e^0.5, so D_norm² / threshold ∝ T_e^(3/2). At 3 keV the
    # ratio is ~2.4 (vs ~0.5 at 1 keV), placing the fixture solidly on the large_D side of the
    # branch boundary. All other inputs unchanged.
    function _ref_params_large_D()
        return slayer_parameters(; P_perp_model=:chi_perp_e,
            n_e=5.0e19, t_e=3000.0, t_i=3000.0,
            omega_e=-1.0e4, omega_i=5.0e3,
            qval=2.0, sval_r=1.0, bt=2.0,
            rs=0.5, R0=1.7, mu_i=2.0, zeff=1.0,
            chi_perp_e=1.0, chi_tor=1.0,
            m=2, n=1)
    end

    # A directly-built parameter set in the *small-D_norm* regime
    function _ref_params_small_D()
        return SLAYERParameters(;
            tau=1.0, lu=1.0e7, c_beta=0.05, D_norm=0.05,
            P_perp=20.0, P_tor=10.0,
            Q_e=-1.0, Q_i=0.5, iota_e=2.0 / 3.0,
            tauk=1.0e-4, tau_r=10.0, delta_n=400.0,
            rs=0.5, R0=1.7, bt=2.0, sval_r=1.0,
            eta=2.5e-8, d_beta=2.0e-4)
    end

    @testset "Interface compliance" begin
        p = _ref_params_large_D()
        # solve_inner takes s = γ − iω in 1/s; this s is Q = 0.5 + 0.2i, the point the tests below use.
        Δ = solve_inner(SLAYERModel(), p, (0.2 - 0.5im) / p.tauk)
        @test Δ isa InnerLayerResponse
        @test Δ.tearing ≈ layer_response(SLAYERModel(), p, 0.5 + 0.2im).tearing
        @test Δ.interchange == zero(ComplexF64)    # pressureless SLAYER has no interchange channel
        @test isfinite(real(Δ.tearing))
        @test isfinite(imag(Δ.tearing))
    end

    @testset "Boundary-condition branch selection" begin
        p_large = _ref_params_large_D()
        p_small = _ref_params_small_D()

        # Sanity-check the regime ordering used by _riccati_f_initial:
        # Branch 1 (large_D) iff D_norm² > iota_e·P_perp/P_tor^(2/3).
        threshold(p) = p.iota_e * p.P_perp / p.P_tor^(2 / 3)
        @test p_large.D_norm^2 > threshold(p_large)
        @test p_small.D_norm^2 < threshold(p_small)

        _, _, branch_large = _SLAYER_MOD._riccati_f_initial(p_large, 0.5 + 0.0im)
        _, _, branch_small = _SLAYER_MOD._riccati_f_initial(p_small, 0.5 + 0.0im)
        @test branch_large === :large_D
        @test branch_small === :small_D

        # Both branches should yield finite Δ values
        Δl = layer_response(SLAYERModel(), p_large, 0.5 + 0.1im)
        Δs = layer_response(SLAYERModel(), p_small, 0.5 + 0.1im)
        @test isfinite(Δl.tearing) && isfinite(Δs.tearing)

        # p_floor (=6 by default) is honored even when the branch
        # formula would produce a smaller value.
        p_start_default, _, _ = _SLAYER_MOD._riccati_f_initial(p_small, 0.5 + 0.0im)
        @test p_start_default >= 6.0
        # …and bumping the floor up bumps p_start up.
        p_start_high, _, _ = _SLAYER_MOD._riccati_f_initial(p_small, 0.5 + 0.0im;
            p_floor=12.0)
        @test p_start_high >= 12.0
    end

    @testset "Smoothness across Q sweep" begin
        p = _ref_params_large_D()
        m = SLAYERModel()
        γ = 0.2

        # Full diamagnetic-band sweep. Δ(ω) is continuous and bounded across
        # the whole band, but in the large-D_norm regime it rotates rapidly
        # through the complex plane near the upper edge (ω ≳ 0.7 here), so a
        # 0.2-spaced grid under-resolves that turn — adjacent samples there are
        # legitimately far apart. We therefore test scale-invariant invariants
        # (no NaN, bounded |Δ|, no isolated discontinuity) rather than an
        # absolute step size, which would only measure sampling resolution and
        # drift with the resistivity model.
        ωs_full = collect(range(-1.5; stop=1.5, length=16))
        Δ_full = [layer_response(m, p, ω + γ * im).tearing for ω in ωs_full]
        @test all(isfinite.(real.(Δ_full)))
        @test all(isfinite.(imag.(Δ_full)))
        # Bounded magnitude over the full band — no blow-up / pole crossing.
        @test all(0.1 .< abs.(Δ_full) .< 10.0)

        # Discontinuity check on the smooth central window. A solver glitch
        # would show up as one step far larger than the local median; a smooth
        # curve keeps that ratio small regardless of overall scale.
        ωs = collect(range(-1.5; stop=0.5, length=11))
        Δs = [layer_response(m, p, ω + γ * im).tearing for ω in ωs]
        diffs = abs.(diff(Δs))
        @test maximum(diffs) < 6.0 * median(diffs)

        # Δ is genuinely Q-dependent (not silently constant).
        @test maximum(diffs) > 1e-6
    end

    @testset "Tolerance self-consistency" begin
        p = _ref_params_large_D()
        m = SLAYERModel()
        Q = 0.5 + 0.2im
        # The default reltol=1e-10 matches the Fortran SLAYER LSODE
        # setting. Tightening to 1e-13 typically agrees to ~4 digits;
        # the long inward integration span amplifies local tolerances
        # by roughly 5 orders of magnitude, so 1e-3 relative is the
        # realistic self-consistency threshold here.
        Δ_default = layer_response(m, p, Q).tearing
        Δ_tight = layer_response(m, p, Q; reltol=1e-13, abstol=1e-13).tearing
        @test abs(Δ_default - Δ_tight) < 1e-3 * abs(Δ_tight)
    end

    @testset "p_min reduction stability" begin
        # Pulling p_min closer to 0 (from the default 1e-6 down to 1e-7)
        # changes Δ only marginally — the solution has well-developed
        # asymptotic structure deep in the inner layer.
        p = _ref_params_large_D()
        m = SLAYERModel()
        Q = 0.5 + 0.2im
        Δ_default = layer_response(m, p, Q; pmin=1e-6).tearing
        Δ_deeper = layer_response(m, p, Q; pmin=1e-7).tearing
        @test abs(Δ_default - Δ_deeper) < 0.05 * abs(Δ_default)
    end

    @testset "Resistive layer thickness (del_s)" begin
        p = _ref_params_large_D()

        # riccati_del_s returns the dimensionless δ_s/d_β; must be finite.
        dels_db = riccati_del_s(p)
        @test dels_db isa ComplexF64
        @test isfinite(dels_db)

        lw = slayer_layer_thickness(p)
        @test lw isa LayerWidths
        @test lw.ising == p.ising && lw.m == p.m && lw.n == p.n

        # Meters scaling and the magnitude field are self-consistent.
        @test lw.dels_db == dels_db
        @test lw.delta_s ≈ dels_db * p.d_beta
        @test lw.delta_s_m ≈ abs(dels_db * p.d_beta)
        @test lw.delta_s_m > 0

        # Drift-scale reference is carried through unchanged.
        @test lw.d_beta == p.d_beta

        # The Riccati width should sit within a few orders of magnitude of
        # the β-weighted ion scale it is built from (dels_db is O(1)).
        @test 1e-3 * p.d_beta < lw.delta_s_m < 1e3 * p.d_beta

        # Degenerate integration span (q_start ≤ q_min) returns a NaN
        # sentinel rather than throwing.
        @test isnan(riccati_del_s(p; q_start=1e-6, q_min=1e-5))
    end

    @testset "Self-contained Rodas5P stepper: guards, zero-alloc, solver API passthrough, and oracle parity" begin
        p_large = _ref_params_large_D()
        p_small = _ref_params_small_D()
        m = SLAYERModel()

        # Explicit SciML solver passthrough (solver=Tsit5()) works on both solve_inner and riccati_del_s.
        Q_test = 0.5 + 0.2im
        Δ_default = layer_response(m, p_large, Q_test).tearing
        Δ_tsit5 = layer_response(m, p_large, Q_test; solver=Tsit5(), maxiters=200_000).tearing
        @test isfinite(Δ_tsit5)
        @test abs(Δ_tsit5 - Δ_default) < 1e-3 * abs(Δ_default)

        dels_default = riccati_del_s(p_large)
        dels_tsit5 = riccati_del_s(p_large; solver=Tsit5(), maxiters=200_000)
        @test isfinite(dels_tsit5)
        @test abs(dels_tsit5 - dels_default) < 1e-3 * abs(dels_default)

        # Passing an invalid solver object reaches SciMLBase.solve rather than silently taking the built-in path.
        @test_throws Exception layer_response(m, p_large, Q_test; solver=:not_a_solver)
        @test_throws Exception riccati_del_s(p_large; solver=:not_a_solver)

        # Failure sentinel parity: maxiters=1 returns NaN cleanly on both paths.
        @test isnan(layer_response(m, p_large, Q_test; maxiters=1).tearing)
        @test isnan(riccati_del_s(p_large; maxiters=1))

        # Direct _rodas5p_scalar_solve guard tests (forward/backward analytic ODE, maxiters, dtmin, NaN, zero span).
        f_bwd(u, _, t) = 1000.0 * (u - exp(-im * t)) - im * exp(-im * t)
        j_bwd(_, _, _) = ComplexF64(1000.0)
        u_bwd, rc_bwd = _SLAYER_MOD._rodas5p_scalar_solve(f_bwd, j_bwd, ComplexF64(3.0, 1.0), 5.0, 1e-6, nothing;
            reltol=1e-11, abstol=1e-12)
        @test rc_bwd === :Success
        @test abs(u_bwd - exp(-1e-6im)) < 1e-11

        _, rc_maxit = _SLAYER_MOD._rodas5p_scalar_solve(f_bwd, j_bwd, ComplexF64(3.0, 1.0), 5.0, 1e-6, nothing;
            reltol=1e-11, abstol=1e-12, maxiters=1)
        @test rc_maxit === :MaxIters
        @test _SLAYER_MOD._rodas5p_scalar_solve(f_bwd, j_bwd, ComplexF64(NaN, 0.0), 5.0, 1e-6, nothing;
            reltol=1e-10, abstol=1e-10)[2] === :Unstable
        @test _SLAYER_MOD._rodas5p_scalar_solve(f_bwd, j_bwd, ComplexF64(1.0, 0.0), 5.0, 1e-6, nothing;
            reltol=1e-10, abstol=1e-10, dt=NaN)[2] === :DtNaN
        @test _SLAYER_MOD._rodas5p_scalar_solve(f_bwd, j_bwd, ComplexF64(1.0, 0.0), 5.0, 1e-6, nothing;
            reltol=1e-10, abstol=1e-10, dt=0.1)[2] === :DtLessThanMin
        @test _SLAYER_MOD._rodas5p_scalar_solve(f_bwd, j_bwd, ComplexF64(1.0, 0.0), 5.0, 1e-6, nothing;
            reltol=1e-10, abstol=1e-10, dt=-0.5, dtmin=0.5)[2] === :DtLessThanMin
        @test _SLAYER_MOD._rodas5p_scalar_solve(f_bwd, j_bwd, ComplexF64(1.0, 0.0), 2.0, 2.0, nothing;
            reltol=1e-10, abstol=1e-10) == (ComplexF64(1.0, 0.0), :Success)
        @test _SLAYER_MOD._rodas5p_scalar_solve((u, _, t) -> ComplexF64(NaN, NaN), j_bwd, ComplexF64(1.0, 0.0), 5.0, 1e-6, nothing;
            reltol=1e-10, abstol=1e-10)[2] === :Unstable

        # Zero-allocation check on the scalar Rodas5P kernel.
        function _measure_rodas5p_alloc(solve_fn::F1, rhs_fn::F2, jac_fn::F3,
            u0::ComplexF64, t0::Float64, tf::Float64, c) where {F1,F2,F3}
            solve_fn(rhs_fn, jac_fn, u0, t0, tf, c; reltol=1e-10, abstol=1e-10, maxiters=50_000)
            return @allocated solve_fn(rhs_fn, jac_fn, u0, t0, tf, c; reltol=1e-10, abstol=1e-10, maxiters=50_000)
        end
        g_alloc = ComplexF64(imag(Q_test), -real(Q_test))
        p_st, W_b, _ = _SLAYER_MOD._riccati_f_initial(p_large, g_alloc; p_floor=6.0)
        rc_alloc = _SLAYER_MOD._build_riccati_consts(p_large, g_alloc)
        @test _measure_rodas5p_alloc(_SLAYER_MOD._rodas5p_scalar_solve, _SLAYER_MOD._riccati_f_rhs,
            _SLAYER_MOD._riccati_f_jac, ComplexF64(W_b), Float64(p_st), 1e-6, rc_alloc) == 0

        # Differential parity vs OrdinaryDiffEqRosenbrock.Rodas5P(; autodiff=false) when test extra is available.
        if _HAS_ODE_ROSENBROCK_SLAYER
            alg_ref = OrdinaryDiffEqRosenbrock.Rodas5P(; autodiff=false)
            for p_cur in (p_large, p_small)
                d_got = riccati_del_s(p_cur)
                d_ref = riccati_del_s(p_cur; solver=alg_ref)
                @test abs(d_got - d_ref) / max(abs(d_ref), 1e-15) < 1e-11
                for Q in (-1.0 + 0.2im, 0.0 + 0.1im, 0.5 + 0.2im, 1.2 - 0.15im)
                    r_got = layer_response(m, p_cur, Q).tearing
                    r_ref = layer_response(m, p_cur, Q; solver=alg_ref).tearing
                    @test isfinite(r_got) == isfinite(r_ref)
                    if isfinite(r_ref)
                        @test abs(r_got - r_ref) / max(abs(r_ref), 1e-15) < 1e-11
                    end
                end
            end
        else
            loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
            @test !("OrdinaryDiffEqRosenbrock" in loaded)
        end
    end
end
