using TOML

function _d3_check_energy_segbuf_alloc(pk_s, pk_n)
    kf = GeneralizedPerturbedEquilibrium.KineticForces
    _integ = kf._integrate_energy_fast
    function _run(integ, pk_s_, pk_n_)
        eseg = GeneralizedPerturbedEquilibrium.KineticForces._alloc_energy_segbuf()
        pts = Vector{Float64}(undef, GeneralizedPerturbedEquilibrium.KineticForces.MAX_ENERGY_BREAKS)
        integ(pk_s_, 1e-10, 1e-8, eseg, pts)
        a_smooth = @allocated integ(pk_s_, 1e-10, 1e-8, eseg, pts)
        a_narrow_first = @allocated integ(pk_n_, 1e-10, 1e-8, eseg, pts)
        nsegs = length(eseg)
        val_narrow = integ(pk_n_, 1e-10, 1e-8, eseg, pts)
        a_narrow_repeat = @allocated integ(pk_n_, 1e-10, 1e-8, eseg, pts)
        return a_smooth, a_narrow_first, a_narrow_repeat, nsegs, val_narrow
    end
    _run(_integ, pk_s, pk_n)
    return _run(_integ, pk_s, pk_n)
end

# Zero-allocation check: a type-specialized SIMD call with the preallocated `segbuf` and the hit
# counter created outside the measured expression (so `@allocated` sees only the integral).
function _d3_check_gk15_simd_alloc(f, pts, atol, rtol)
    integ = GeneralizedPerturbedEquilibrium.KineticForces._gk15_integrate_u
    make_segbuf = GeneralizedPerturbedEquilibrium.KineticForces._alloc_energy_segbuf
    function _run(f_, pts_, segs, hits)
        integ(f_, pts_, length(pts_), atol, rtol, segs, hits)
        a = @allocated integ(f_, pts_, length(pts_), atol, rtol, segs, hits)
        I, _ = integ(f_, pts_, length(pts_), atol, rtol, segs, hits)
        return a, hits[], length(segs), I
    end
    segs = make_segbuf()
    hits = Ref(0)
    _run(f, pts, segs, hits)
    return _run(f, pts, segs, hits)
end

# Production-path activation probe: run the energy integral with a SIMD hit counter, then recover
# the exact number of segment evaluations (initial panels + 2 per refinement) from an `atol = Inf`
# dry run that stops right after the initial panels.  Returns (val, hits, total_evals, nfinal, alloc).
function _d3_check_energy_simd_activation(pk, atol, rtol)
    integ = GeneralizedPerturbedEquilibrium.KineticForces._integrate_energy_fast
    make_segbuf = GeneralizedPerturbedEquilibrium.KineticForces._alloc_energy_segbuf
    maxbreaks = GeneralizedPerturbedEquilibrium.KineticForces.MAX_ENERGY_BREAKS
    segs = make_segbuf()
    pts = Vector{Float64}(undef, maxbreaks)
    hits = Ref(0)
    val = integ(pk, atol, rtol, segs, pts, hits)
    nfinal = length(segs)
    segs0 = make_segbuf()
    pts0 = Vector{Float64}(undef, maxbreaks)
    integ(pk, Inf, 0.0, segs0, pts0)
    ninit = length(segs0)
    total = ninit + 2 * (nfinal - ninit)
    alloc = @allocated integ(pk, atol, rtol, segs, pts)
    return val, hits[], total, nfinal, alloc
end

# Sum of the fixed G7-K15 rule over the *same* panel partition with no adaptivity: a deterministic
# per-segment parity reference for the SIMD path (the scalar path is bit-identical to QuadGK).
function _d3_gk15_fixed_sum(f, pts, npts, segbuf, scalar::Bool)
    seg_scalar = GeneralizedPerturbedEquilibrium.KineticForces._gk15_segment_scalar
    seg_simd = GeneralizedPerturbedEquilibrium.KineticForces._gk15_segment
    resize!(segbuf, npts - 1)
    I = zero(ComplexF64)
    @inbounds for i in 1:npts-1
        seg = scalar ? seg_scalar(f, pts[i], pts[i+1]) : seg_simd(f, pts[i], pts[i+1])
        segbuf[i] = seg
        I += seg.I
    end
    return I
end

function _k4b_alloc_and_val(pk_co, atol, rtol)
    integ = GeneralizedPerturbedEquilibrium.KineticForces._integrate_energy_co_counter_fast
    seg = GeneralizedPerturbedEquilibrium.KineticForces._alloc_energy_segbuf()
    pts = Vector{Float64}(undef, GeneralizedPerturbedEquilibrium.KineticForces.MAX_ENERGY_BREAKS)
    hits = Ref(0)
    integ(pk_co, atol, rtol, seg, pts, hits)
    hits[] = 0
    alloc = @allocated integ(pk_co, atol, rtol, seg, pts, hits)
    val = integ(pk_co, atol, rtol, seg, pts, hits)
    return val, hits[], alloc
end

function _d9_check_locate_alloc(tf, th)
    loc = GeneralizedPerturbedEquilibrium.KineticForces._locate_tspl_cell
    loc(tf, th)
    return @allocated loc(tf, th)
end

@testset "KineticForces Unit Tests" begin

    KF = GeneralizedPerturbedEquilibrium.KineticForces

    # =========================================================================
    # powspace grid generation
    # =========================================================================
    @testset "powspace" begin
        @testset "scale before translating the orbit grid" begin
            for pow in (2, 4), n in (16, 128), (lo, hi) in ((-0.167, 0.399), (0.875, 1.025))
                x = collect(range(-1.0, 1.0; length=n))
                raw = KF._powspace_antideriv(x, pow)
                scale = (hi - lo) / (raw[end] - raw[1])
                scaled = raw .* scale
                pts, wts = KF.powspace(lo, hi, pow, n, "both")
                @test pts == (scaled .- scaled[1]) .+ lo
                @test wts == (abs.((x .- 1) .* (x .+ 1)) .^ pow .* scale) .* 2
            end
        end

        @testset "basic properties" begin
            for pow in 1:9
                pts, wts = KF.powspace(0.0, 1.0, pow, 100, "both")
                @test length(pts) == 100
                @test length(wts) == 100
                @test pts[1] ≈ 0.0 atol = 1e-14
                @test pts[end] ≈ 1.0 atol = 1e-14
                # Monotonicity with tolerance for floating-point rounding.
                # Tolerance scales with polynomial degree because higher-pow
                # antiderivatives evaluate ~2*pow+1 terms near |x|=1 and
                # accumulate FMA/non-FMA ordering noise across Julia minor
                # versions (1.11 → 1.12 reorders fused-multiply-add chains).
                @test all(diff(pts) .> -100 * eps(1.0))
            end
        end

        @testset "endpoint modes" begin
            pts_lower, _ = KF.powspace(0.0, 1.0, 2, 50, "lower")
            pts_upper, _ = KF.powspace(0.0, 1.0, 2, 50, "upper")
            pts_both, _ = KF.powspace(0.0, 1.0, 2, 50, "both")

            # All modes should span the full range
            for pts in [pts_lower, pts_upper, pts_both]
                @test pts[1] ≈ 0.0 atol = 1e-14
                @test pts[end] ≈ 1.0 atol = 1e-14
            end

            # "lower" concentrates near xmin, "upper" near xmax
            mid = 0.5
            lower_below_mid = count(x -> x < mid, pts_lower)
            upper_below_mid = count(x -> x < mid, pts_upper)
            @test lower_below_mid > upper_below_mid
        end

        @testset "scaling" begin
            pts1, wts1 = KF.powspace(0.0, 1.0, 3, 50, "both")
            pts2, wts2 = KF.powspace(2.0, 5.0, 3, 50, "both")
            @test pts2[1] ≈ 2.0 atol = 1e-14
            @test pts2[end] ≈ 5.0 atol = 1e-14
        end

        @testset "error cases" begin
            @test_throws ErrorException KF.powspace(1.0, 0.0, 2, 50, "both")
            @test_throws ErrorException KF.powspace(0.0, 1.0, 2, 50, "invalid")
        end
    end

    # =========================================================================
    # _powspace_antideriv
    # =========================================================================
    @testset "_powspace_antideriv" begin
        x = collect(range(-1.0, 1.0; length=101))

        @testset "antisymmetry (all pow)" begin
            for pow in 1:9
                ad = KF._powspace_antideriv(x, pow)
                # |(1-x²)|^pow is symmetric (even), so its antiderivative is odd: f(-x) = -f(x)
                @test ad[1] ≈ -ad[end] atol = 1e-12
            end
        end

        @testset "monotonicity near origin" begin
            # The integrand |(1-x²)|^pow is positive near x=0
            # so the antiderivative should be increasing there
            x_near_zero = collect(range(-0.5, 0.5; length=21))
            for pow in 1:9
                ad = KF._powspace_antideriv(x_near_zero, pow)
                if isodd(pow)
                    # Odd pow: antiderivative has negative leading term, so decreasing near 0
                    @test ad[1] > ad[11] || ad[11] < ad[end]
                end
            end
        end

        @testset "unsupported pow" begin
            @test_throws ErrorException KF._powspace_antideriv(x, 10)
        end
    end

    # =========================================================================
    # Energy integrand analytical limits
    # =========================================================================
    @testset "energy_integrand_scalar" begin
        @testset "CGL limit" begin
            # In CGL mode, fx = cx^2.5 * exp(-cx) / (i*n) — no resonance denominator
            p = KF.EnergyParams(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1,
                "zero", "cgl", 1.0, false
            )
            x = 1.0
            val = KF.energy_integrand_scalar(x, p)
            # Expected: x^2.5 * exp(-x) / (i*1) = exp(-1) / i = -i*exp(-1)
            @test real(val) ≈ 0.0 atol = 1e-14
            @test imag(val) ≈ -exp(-1.0) atol = 1e-12
        end

        @testset "collisionless Maxwellian at large x" begin
            # At large x, the integrand should decay exponentially
            p = KF.EnergyParams(
                1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1,
                "zero", "maxwellian", 1.0, false
            )
            val_large = KF.energy_integrand_scalar(50.0, p)
            # At x=50, exp(-50) ≈ 1.9e-22, so integrand should be negligible
            @test abs(val_large) < 1e-15
        end

        @testset "heat flux mode" begin
            # With qt=true, integrand is multiplied by (x - 2.5)
            p_no_qt = KF.EnergyParams(
                1.0, 0.0, 1.0, 0.5, 0.5, 0.0, 1.0, 1,
                "zero", "maxwellian", 1.0, false
            )
            p_qt = KF.EnergyParams(
                1.0, 0.0, 1.0, 0.5, 0.5, 0.0, 1.0, 1,
                "zero", "maxwellian", 1.0, true
            )
            x = 3.0
            val_no = KF.energy_integrand_scalar(x, p_no_qt)
            val_qt = KF.energy_integrand_scalar(x, p_qt)
            # qt multiplies by (x - 2.5) = 0.5
            @test val_qt ≈ (x - 2.5) * val_no atol = 1e-14
        end

        @testset "small collisions damp for either rotation sign" begin
            # Match a positive Krook width for either rotation direction.
            for we in (2.0, -2.0)
                p_small = KF.EnergyParams(
                    1.0, 0.5, we, 0.5, 1.0, 0.0, 1.0, 1,
                    "small", "maxwellian", 1.0, false
                )
                p_krook = KF.EnergyParams(
                    1.0, 0.5, we, 0.5, 1.0, 1e-5 * abs(we), 1.0, 1,
                    "krook", "maxwellian", 1.0, false
                )
                for x in (0.3, 1.0, 3.0)
                    @test KF.energy_integrand_scalar(x, p_small) ≈
                          KF.energy_integrand_scalar(x, p_krook) rtol = 1e-14
                end
            end
        end
    end

    # =========================================================================
    # Bounce-point root finding
    # =========================================================================
    @testset "bounce-point enumeration" begin
        # Multi-well periodic B(θ): three distinct wells of unequal depth, so the
        # deepest-well selection and the wrap through θ = 0/1 are both exercised.
        xs = collect(range(0.0, 1.0; length=257))
        B_vals = @. 2.0 + 0.4 * cos(2pi * xs) + 0.12 * cos(4pi * xs + 0.7) + 0.05 * sin(6pi * xs)
        B_vals[end] = B_vals[1]
        B_vpar = cubic_interp(xs, B_vals; bc=PeriodicBC())
        bo = 2.0

        bf = KF._surface_b_field(B_vpar)

        @testset "stationary points are exact" begin
            # A periodic function has an even number of stationary points per period.
            @test iseven(length(bf.theta))
            @test length(bf.theta) >= 2
            @test issorted(bf.theta)
            @test all(0.0 .<= bf.theta .< 1.0)
            # dB/dθ vanishes at each, and the cached B values match the spline.
            dB = deriv1(B_vpar)
            scale = maximum(abs, B_vals)
            for (θ, b) in zip(bf.theta, bf.bval)
                @test abs(dB(θ)) < 1e-8 * scale
                @test b ≈ B_vpar(θ) rtol = 1e-14
            end
            # Every stationary point of a dense derivative sign scan is accounted for.
            dense = range(0.0, 1.0; length=20001)
            dv = [dB(x) for x in dense]
            nsign = count(i -> dv[i] * dv[i+1] < 0, 1:length(dv)-1)
            @test length(bf.theta) == nsign
        end

        bmax = maximum(bf.bval)
        bmin = minimum(bf.bval)
        lmdatpb = bo / bmax
        lmdamax = bo / bmin

        @testset "closed-form cubic roots" begin
            # Polynomials with known roots, including the repeated-root case where the
            # discriminant cancels to zero and a naive branch reports only the simple root.
            for (a, b, c, d, expect) in ((1.0, -6.0, 11.0, -6.0, [1.0, 2.0, 3.0]),   # (u-1)(u-2)(u-3)
                (1.0, 0.0, -1.0, 0.0, [-1.0, 0.0, 1.0]),     # u³ - u
                (2.0, -4.0, 2.0, 0.0, [0.0, 1.0]),           # 2u(u-1)², double root
                (1.0, 0.0, 0.0, -8.0, [2.0]),                # u³ - 8, one real root
                (0.0, 1.0, -3.0, 2.0, [1.0, 2.0]),           # degenerates to a quadratic
                (0.0, 0.0, 2.0, -4.0, [2.0]))                # degenerates to a linear
                n, r1, r2, r3 = KF._real_cubic_roots(a, b, c, d)
                got = filter(isfinite, [r1, r2, r3][1:min(n, 3)])
                for e in expect
                    @test any(abs.(got .- e) .< 1e-9)
                end
                # Every returned root satisfies the polynomial.
                for u in got
                    @test abs(evalpoly(u, (d, c, b, a))) < 1e-9 * max(1.0, abs(u)^3)
                end
            end

            # Three real roots, two nearly coincident: the discriminant cancels to rounding noise
            # and a branch trusting its sign drops two roots. Built from the roots, so exact.
            for (x1, x2, x3) in ((0.37, 0.37000001, 0.91), (0.2, 0.8, 0.80000001), (-1.5, 0.5, 0.5 + 1e-7))
                a = 1.0
                b = -(x1 + x2 + x3)
                c = x1 * x2 + x1 * x3 + x2 * x3
                d = -x1 * x2 * x3
                n, r1, r2, r3 = KF._real_cubic_roots(a, b, c, d)
                @test n == 3
                got = filter(isfinite, [r1, r2, r3][1:min(n, 3)])
                # A near-double root is only determined to about its own separation, so the
                # match tolerance is loose; what matters is that nothing was dropped.
                for x in (x1, x2, x3)
                    @test any(abs.(got .- x) .< 1e-6)
                end
                for u in got
                    @test abs(evalpoly(u, (d, c, b, a))) < 1e-12
                end
            end
        end

        @testset "near-double quadratic roots" begin
            # b² − 4ac cancels to rounding noise for a near-double root; a branch trusting its
            # sign returns no roots at all. Built from the roots, so exact.
            for (x1, x2) in ((0.5, 0.5 + 1e-9), (0.5, 0.5), (-0.3, -0.3 + 1e-10), (2.0, 2.0 + 1e-8))
                a = 1.0
                b = -(x1 + x2)
                c = x1 * x2
                n, r1, r2, _ = KF._quadratic_real_roots(a, b, c)
                @test n == 2
                for x in (x1, x2)
                    @test min(abs(r1 - x), abs(r2 - x)) < 1e-6
                end
                for u in (r1, r2)
                    @test abs(evalpoly(u, (c, b, a))) < 1e-12
                end
            end
            # Well-separated roots and the degenerate forms are unaffected.
            sep = KF._quadratic_real_roots(1.0, -3.0, 2.0)
            @test sep[1] == 2 && sort([sep[2], sep[3]]) == [1.0, 2.0]
            @test KF._quadratic_real_roots(0.0, 2.0, -4.0)[1:2] == (1, 2.0)
            @test KF._quadratic_real_roots(1.0, 0.0, 1.0)[1] == 0
        end

        @testset "two stationary points in one cell" begin
            # A coarse grid puts both stationary points of an interval inside one cell, so the
            # crossing is solved between them, not between knots. Checked to occur before asserting.
            xs2 = collect(range(0.0, 1.0; length=11))
            B2 = @. 2.0 + 0.45 * cos(2pi * xs2) + 0.20 * cos(6pi * xs2)
            B2[end] = B2[1]
            Bv2 = cubic_interp(xs2, B2; bc=PeriodicBC())
            bf2 = KF._surface_b_field(Bv2)
            cells = [KF._cell_index(bf2.knot, t) for t in bf2.theta]
            shared = findfirst(i -> cells[i] == cells[i+1], 1:length(cells)-1)
            @test shared !== nothing
            if shared !== nothing
                i = shared
                blo, bhi = minmax(bf2.bval[i], bf2.bval[i+1])
                buf = Float64[]
                hints = ones(Int, length(bf2.theta) + 1)
                for btarget in range(blo, bhi; length=400)[2:end-1]
                    lmda = bo / btarget
                    roots = copy(KF._bounce_points_at_lambda!(buf, hints, bf2, lmda, bo))
                    ref = sort!(KF.Roots.find_zeros(θ -> KF._vpar_from_spline(Bv2, lmda, bo, θ), 0.0, 1.0))
                    @test length(roots) == length(ref)
                    # The crossing inside the shared cell lies strictly between the two
                    # stationary points that bound it.
                    @test any(bf2.theta[i] < r < bf2.theta[i+1] for r in roots)
                    for r in roots
                        @test abs(KF._vpar_from_spline(Bv2, lmda, bo, r)) < 1e-14
                    end
                end
            end
        end

        @testset "agrees with the adaptive scan across λ" begin
            # Over the bulk of the trapped range the bracketed solver must reproduce
            # Roots.find_zeros exactly. λ crowded against the boundaries is asserted
            # separately below: there the two roots straddling an extremum become so
            # close that whether the adaptive scan still resolves them depends on its
            # own step heuristics, which is not a contract worth pinning a test to.
            buf = Float64[]
            hints = ones(Int, length(bf.theta) + 1)
            for lmda in range(lmdatpb * (1 + 1e-6), lmdamax * (1 - 1e-6); length=200)
                new_roots = copy(KF._bounce_points_at_lambda!(buf, hints, bf, lmda, bo))
                ref_roots = sort!(KF.Roots.find_zeros(θ -> KF._vpar_from_spline(B_vpar, lmda, bo, θ), 0.0, 1.0))
                @test length(new_roots) == length(ref_roots)
                if length(new_roots) == length(ref_roots)
                    @test all(abs.(new_roots .- ref_roots) .< 1e-9)
                end
                # Roots are returned ascending, as Fortran spline_roots, so the well search pairs neighbours.
                @test issorted(new_roots)
                # v_par vanishes at each root.
                for θ in new_roots
                    # Solved directly from the cell's cubic, so v_par vanishes to
                    # machine precision rather than to a solver tolerance.
                    @test abs(KF._vpar_from_spline(B_vpar, lmda, bo, θ)) < 1e-13
                end
            end
        end

        @testset "deepest well of a four-root surface lies between neighbouring roots" begin
            # Two B minima give four bounce points at λ between the minima's B values; every well must be a
            # neighbouring pair, so the chosen window holds no other root and v_par > 0 at its midpoint.
            xs4 = collect(range(0.0, 1.0; length=257))
            B4 = @. (1 + 0.1cos(4pi * xs4 + 1.1)) / (1 + 0.05cos(2pi * xs4))
            B4[end] = B4[1]
            Bv4 = cubic_interp(xs4, B4; bc=PeriodicBC())
            bf4 = KF._surface_b_field(Bv4)
            buf = Float64[]
            hints = ones(Int, length(bf4.theta) + 1)
            nfour = 0
            for lmda in range(1 / maximum(B4), 1 / minimum(B4); length=200)[2:end-1]
                roots = copy(KF._bounce_points_at_lambda!(buf, hints, bf4, lmda, 1.0))
                length(roots) == 4 || continue
                nfour += 1
                t1, t2 = KF._find_deepest_well(roots, Bv4, lmda, 1.0)
                @test !any(r -> t1 < r < t2 || t1 < r + 1 < t2, roots)
                @test KF._vpar_from_spline(Bv4, lmda, 1.0, mod(0.5 * (t1 + t2), 1.0)) > 0
            end
            @test nfour > 0
        end

        @testset "past the midpoint the drift integrand holds its own last value" begin
            # v_par turns negative at θ = 0.75: the bounce and drift integrands each hold their own previous sample.
            ntheta = 32
            pts = collect(range(0.0, 1.0; length=ntheta))
            wts = fill(1 / (ntheta - 1), ntheta)
            tspl = (out, θ) -> (out[1] = 1.0; out[2] = 0.5; out[4] = 1.0; out[5] = 0.3; out)
            Bstep = θ -> θ < 0.75 ? 1.0 : 3.0
            scr = KF.BounceScratch(ntheta, 1)
            KF._bounce_samples!(zeros(ntheta), zeros(ComplexF64, ntheta), nothing, nothing, pts, wts, 0.5, 1, 1.0, 1.0, tspl, Bstep, 1.0,
                [1], [0.0im], [0.0im], 1.0, false, 1, scr)
            k = findfirst(>=(0.75), pts)
            @test scr.g_wd[end] == scr.g_wd[k-1] != 0
            @test scr.g_wb[end] == scr.g_wb[k-1]
            @test scr.g_wd[end] != scr.g_wb[end]
        end

        @testset "resolves the pair straddling an extremum" begin
            # Approaching a boundary, the two bounce points collapse onto the extremum
            # of B from either side. Assert that directly rather than against another
            # solver: exactly two roots, one on each side of the extremum, both closing
            # on it as λ tightens, with v_par vanishing at each.
            buf = Float64[]
            hints = ones(Int, length(bf.theta) + 1)
            θmax = bf.theta[argmax(bf.bval)]
            θmin = bf.theta[argmin(bf.bval)]

            # Width of the arc between the two roots that encloses θx. θ is periodic,
            # so the enclosing arc may run through the θ = 0/1 seam — the B maximum of
            # this fixture sits at θ ≈ 0.999, which exercises exactly that.
            function enclosing_arc(roots, θx)
                lo, hi = minimum(roots), maximum(roots)
                return lo <= θx <= hi ? hi - lo : 1.0 - (hi - lo)
            end

            prev = Dict(:max => Inf, :min => Inf)
            for eps in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
                for (key, lmda, θx) in ((:max, lmdatpb * (1 + eps), θmax), (:min, lmdamax * (1 - eps), θmin))
                    roots = copy(KF._bounce_points_at_lambda!(buf, hints, bf, lmda, bo))
                    @test length(roots) == 2
                    length(roots) == 2 || continue
                    for θ in roots
                        @test abs(KF._vpar_from_spline(B_vpar, lmda, bo, θ)) < 1e-10
                    end
                    # The pair hugs the extremum and closes on it as λ tightens.
                    arc = enclosing_arc(roots, θx)
                    @test arc < prev[key]
                    prev[key] = arc
                end
            end
            # Having closed monotonically from 1e-4 to 1e-12, the pair is now far
            # tighter than the θ-grid spacing that a node-by-node scan would resolve.
            @test prev[:max] < 0.5 * (xs[2] - xs[1])
            @test prev[:min] < 0.5 * (xs[2] - xs[1])
        end

        @testset "cell hints never change the answer" begin
            # The hint only says where to start looking. A stale or absurd one must cost
            # a few extra steps, or a fall back to bisection, and nothing else.
            buf = Float64[]
            nh = length(bf.theta) + 1
            swept = ones(Int, nh)
            for lmda in range(lmdatpb * (1 + 1e-6), lmdamax * (1 - 1e-6); length=120)
                want = copy(KF._bounce_points_at_lambda!(buf, swept, bf, lmda, bo))
                for bogus in (ones(Int, nh), fill(length(bf.poly), nh), fill(-5, nh), fill(10^6, nh))
                    got = copy(KF._bounce_points_at_lambda!(buf, copy(bogus), bf, lmda, bo))
                    @test got == want
                end
            end
        end

        @testset "degenerate λ signals the fallback" begin
            # λ below the trapped-passing boundary puts bo/λ above every B, so no
            # interval brackets and the caller is told to fall back.
            buf = Float64[]
            hints = ones(Int, length(bf.theta) + 1)
            bmax = maximum(bf.bval)
            @test length(KF._bounce_points_at_lambda!(buf, hints, bf, 0.5 * bo / bmax, bo)) < 2
        end
    end

    # =========================================================================
    # Resonance root solver
    # =========================================================================
    @testset "bounce geometry is harmonic-free" begin
        # Synthetic surface: periodic B(θ) with one well, unit-ish Jacobian, a few perturbation modes.
        xs = collect(range(0.0, 1.0; length=65))
        B = @. 1.0 + 0.3 * cos(2pi * xs)
        dBdth = @. -0.3 * 2pi * sin(2pi * xs)
        dBdth[end] = dBdth[1]   # periodic fit requires exact repetition of the first sample
        tspl = cubic_interp(xs, Series(hcat(B, 0.1 .* B, dBdth, 1.0 .+ 0.1 .* B, 0.05 .* B)); bc=PeriodicBC())
        B_vpar = cubic_interp(xs, B; bc=PeriodicBC())
        mfac = collect(-2:2)
        dbob = ComplexF64[0.1, 0.2im, 0.5, -0.3im, 0.05]
        divx = ComplexF64[0.02, -0.1, 0.3im, 0.1, 0.0]
        bo = 1.0
        args = (0.5, 1, 2.0, bo, maximum(B), minimum(B), xs[argmax(B)], tspl, B_vpar, mfac, 1.0, 1.7,
            dbob, divx, 1.0, 1.0, 3.3e-27, 1.6e-19, 1.6e-16, "fgar")
        geom = KF.compute_bounce_geometry(args...; nlmda=32, ntheta=48)
        @test all(geom.valid)
        b0 = KF.bounce_harmonic(geom, 0, 1, 2.0, 1.7, 5)
        b1 = KF.bounce_harmonic(geom, 1, 1, 2.0, 1.7, 5)
        # The harmonic enters only through the action phase: frequencies and grid are shared exactly.
        @test b0.wb === geom.wb && b1.wd === geom.wd && b0.lambda === b1.lambda
        @test all(isfinite, b0.dJdJ) && all(>=(0), b0.dJdJ) && b0.dJdJ != b1.dJdJ
        # The one-shot entry point is the same two steps.
        b1_direct = KF.compute_bounce_data(args[1], args[2], 1, args[3:end]...; nlmda=32, ntheta=48)
        @test b1_direct.dJdJ == b1.dJdJ && b1_direct.wb == b1.wb && b1_direct.wd == b1.wd
        # Matrix path: packed outer products present and the Hermitian diagonals real.
        I5 = ComplexF64[i == j ? 1 : 0 for i in 1:5, j in 1:5]
        gm = KF.compute_bounce_geometry(args...; nlmda=16, ntheta=48, do_matrices=true)
        bm = KF.bounce_harmonic(gm, -1, 1, 2.0, 1.7, 5; smat=I5, tmat=0.5I5, xmat=I5, ymat=0.2I5, zmat=0.1I5)
        @test size(bm.wmats_vs_lambda) == (16, KF.nqty_matrix(5))
        @test all(isfinite, bm.wmats_vs_lambda)
        @test all(abs(imag(bm.wmats_vs_lambda[k, KF._tri_idx(i, i)])) <= 1e-12 * abs(bm.wmats_vs_lambda[k, KF._tri_idx(i, i)]) + 1e-300 for k in 1:16, i in 1:5)
    end

    @testset "find_resonance_energies" begin
        # Roots of Ω(x) = leff·wb·√x + n·(we + wd·x); quadratic n·wd·s² + leff·wb·s + n·we = 0.
        @testset "no real root (negative discriminant)" begin
            roots = KF.find_resonance_energies(1.0, 0.3, 1, 1.0, 0.5)
            @test isempty(roots)
        end

        @testset "linear case (wd = 0)" begin
            # b·s + c = 0 with b = leff·wb = 2, c = n·we = -3 ⟹ s = 1.5, x = 2.25.
            roots = KF.find_resonance_energies(1.0, 2.0, 1, -3.0, 0.0)
            @test length(roots) == 1
            @test roots[1] ≈ 2.25 rtol = 1e-12
            # Same but positive we ⟹ s = -1.5 < 0 ⟹ no positive root.
            @test isempty(KF.find_resonance_energies(1.0, 2.0, 1, 3.0, 0.0))
        end

        @testset "two positive roots" begin
            # a = 0.5, b = -3, c = 1 ⟹ s = (3 ± √7)/1, both positive.
            roots = KF.find_resonance_energies(1.0, -3.0, 1, 1.0, 0.5)
            @test length(roots) == 2
            for x in roots
                s = sqrt(x)
                # Ω(x) must vanish at each root.
                @test 1.0 * (-3.0) * s + 1 * (1.0 + 0.5 * x) ≈ 0.0 atol = 1e-10
            end
        end
    end

    # =========================================================================
    # Energy integration (u-substitution + Sokhotski-Plemelj pole extraction)
    # =========================================================================
    @testset "integrate_energy" begin
        @testset "CGL integration" begin
            # CGL mode: ∫₀^∞ x^2.5·exp(-x)/(i·n) dx = Γ(3.5)/(i·1) = -i·(15/8)√π.
            result = KF.integrate_energy(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 1, 0.5, 0.5, "fcgl";
                nutype="zero", f0type="cgl", nufac=1.0, qt=false,
                atol=1e-12, rtol=1e-10
            )
            gamma_3_5 = 15 / 8 * sqrt(π)
            @test real(result) ≈ 0.0 atol = 1e-6
            @test imag(result) ≈ -gamma_3_5 atol = 1e-6
        end

        @testset "collisionless returns finite" begin
            result = KF.integrate_energy(
                1.0, 1.0, 1.0, 0.5, 0.3, 0.0, 0, 1.0, 1, 0.5, 0.5, "fgar";
                nutype="zero", f0type="maxwellian"
            )
            @test isfinite(real(result))
            @test isfinite(imag(result))
        end

        @testset "collisional matches direct x-space quadrature" begin
            # For ν > 0 the physical integrand N(x)·exp(-x)/denom is finite on the
            # real axis, so a high-accuracy direct integral over [0,∞) is an
            # independent reference for the u-substitution + pole-extraction result.
            wn, wt, we, wd, wb, nuk, leff, n = 0.5, 0.8, -2.0, 0.5, 1.0, 0.3, 1.0, 1
            p = KF.EnergyParams(wn, wt, we, wd, wb, nuk, leff, n,
                "harmonic", "maxwellian", 1.0, false)
            x_res = KF.find_resonance_energies(leff, wb, n, we, wd)
            @test length(x_res) == 1   # this case has exactly one resonance
            reference, _ = KF.quadgk(x -> KF.energy_integrand_scalar(x, p),
                0.0, x_res[1], Inf; rtol=1e-12, atol=1e-14)
            result = KF.integrate_energy(
                wn, wt, we, wd, wb, nuk, 0, leff, n, 0.5, 0.5, "fgar";
                nutype="harmonic", f0type="maxwellian", atol=1e-12, rtol=1e-10
            )
            @test result ≈ reference rtol = 1e-6
        end

        @testset "collisionless is the ν → 0⁺ limit" begin
            # The collisionless result must be continuous with vanishing collisionality.
            args = (0.5, 0.8, -2.0, 0.5, 1.0)
            tail = (0, 1.0, 1, 0.5, 0.5, "fgar")
            collisionless = KF.integrate_energy(args..., 0.0, tail...;
                nutype="zero", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            small_nu = KF.integrate_energy(args..., 1e-6, tail...;
                nutype="krook", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            @test collisionless ≈ small_nu rtol = 1e-3
        end

        @testset "collisionless tail-pole resonance (regression: was NaN)" begin
            # Resonance deep in the Maxwellian tail (x_res ≈ 56): n·wd·s² + leff·wb·s + n·we = 0
            # with wb=1e3, wd=5e2, we=-3.5483e4 ⟹ s=√56, x_res≈56. Under the old u-space pole
            # handling u_res = 1-exp(-56) rounds to 1.0, tripping 0·(-Inf)=NaN. The real-x-space
            # branch keeps x_res a well-conditioned O(1) number, and the resonance contribution
            # (∝ exp(-56)) is negligible so the result equals the ν→0⁺ limit (issue #281).
            args = (0.0, 2.0e3, -3.5483e4, 5.0e2, 1.0e3)
            tail = (0, 1.0, 1, 0.5, 0.5, "fgar")
            @test KF.find_resonance_energies(1.0, 1.0e3, 1, -3.5483e4, 5.0e2)[1] ≈ 56.0 rtol = 1e-2
            collisionless = KF.integrate_energy(args..., 0.0, tail...;
                nutype="zero", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            small_nu = KF.integrate_energy(args..., 1e-6, tail...;
                nutype="krook", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            @test isfinite(real(collisionless))
            @test isfinite(imag(collisionless))
            @test collisionless ≈ small_nu rtol = 1e-3
        end

        @testset "Ω′ < 0 collisionless causal branch" begin
            # The unified add-back R·[log(xmax-x_pole) - log(-x_pole)] gets the causal
            # ∓iπ·sign(Ω′) branch from the SIGNED ZERO of pole_offset = ν/Ω′ at ν=0.
            # Pick n·wd < 0 so Ω′ = leff·wb/(2√x) + n·wd flips sign in the tail; the
            # collisionless result must still equal the ν→0⁺ (small-ν krook) limit, which
            # carries the sign naturally through its off-axis pole.
            args = (0.0, 2.0e3, 3.5e4, -5.0e2, 1.0e3)   # we>0, wd<0 ⟹ tail root with Ω′<0
            tail = (0, 1.0, 1, 0.5, 0.5, "fgar")
            collisionless = KF.integrate_energy(args..., 0.0, tail...;
                nutype="zero", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            small_nu = KF.integrate_energy(args..., 1e-6, tail...;
                nutype="krook", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            @test isfinite(collisionless)
            @test collisionless ≈ small_nu rtol = 1e-3
        end

        @testset "tail pole beyond X_ENERGY_MAX dropped" begin
            # Linear case (wd = 0): s = -c/b = -(n·we)/(leff·wb) = 30 ⟹ x_res = 900,
            # well past X_ENERGY_MAX. The pole sits where exp(-x_res) underflows; the
            # `xr >= X_ENERGY_MAX` check in _integrate_energy_resonant drops it cleanly.
            @test KF.find_resonance_energies(1.0, 1.0, 1, -30.0, 0.0)[1] ≈ 900.0
            result = KF.integrate_energy(
                0.5, 0.0, -30.0, 0.0, 1.0, 0.3, 0, 1.0, 1, 0.5, 0.5, "fgar";
                nutype="harmonic", f0type="maxwellian"
            )
            @test isfinite(real(result))
            @test isfinite(imag(result))
        end

        @testset "pole at and within 1e-13 of X_ENERGY_MAX (boundary robustness)" begin
            # Direct analog of the original u→1 bug, relocated to x→X_ENERGY_MAX: a
            # resonance pole sitting exactly at, just below, and just above the upper
            # integration limit. Linear case (wd=0) with leff=wb=n=1 gives
            # x_res = (n·we/(leff·wb))² = we², so we = -√x_target places the pole.
            xmax = KF.X_ENERGY_MAX
            run_xres(x_target) = KF.integrate_energy(
                0.5, 0.3, -sqrt(x_target), 0.0, 1.0, 0.3, 0, 1.0, 1, 0.5, 0.5, "fgar";
                nutype="zero", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            below = run_xres(xmax - 1e-13)   # pole kept, subtracted analytically
            at = run_xres(xmax)              # find_resonance rounds to ≤ xmax; >= guard drops at endpoint
            above = run_xres(xmax + 1e-13)   # pole dropped (outside domain)
            @test isfinite(below) && isfinite(at) && isfinite(above)
            # Continuous across the boundary: the only term that changes is the pole's
            # contribution ∝ exp(-xmax) ~ exp(-100) ~ 4e-44, negligible on the O(1) bulk
            # integral. No NaN from log(xmax - x_pole) at the exact endpoint.
            @test below ≈ at rtol = 1e-9
            @test at ≈ above rtol = 1e-9
            # Collisionless result equals the ν→0⁺ (small-ν krook) limit.
            small_nu = KF.integrate_energy(
                0.5, 0.3, -sqrt(xmax - 1e-13), 0.0, 1.0, 1e-6, 0, 1.0, 1, 0.5, 0.5, "fgar";
                nutype="krook", f0type="maxwellian", atol=1e-12, rtol=1e-10)
            @test below ≈ small_nu rtol = 1e-3
        end

        @testset "pole_offset overflow guard" begin
            # Tiny wb gives small omega_prime = leff·wb/(2√x_res) = 5e-16 at x_res=1, while
            # nuk = 1e300 forces pole_offset = ν/omega_prime = 2e315 → Inf. The
            # `isfinite(pole_offset) || continue` guard in _integrate_energy_resonant must skip
            # this pole. Parameters keep abs(wb) > 1e-30 so find_resonance_energies still returns x_res.
            @test KF.find_resonance_energies(1.0, 1e-15, 1, -1e-15, 0.0)[1] ≈ 1.0
            result = KF.integrate_energy(
                0.5, 0.0, -1e-15, 0.0, 1e-15, 1e300, 0, 1.0, 1, 0.5, 0.5, "fgar";
                nutype="krook", f0type="maxwellian"
            )
            @test isfinite(real(result))
            @test isfinite(imag(result))
        end
    end

    # =========================================================================
    # evaluate_energy_integrand (exported diagnostic vector form)
    # =========================================================================
    @testset "evaluate_energy_integrand" begin
        x_grid = collect(range(0.1, 5.0; length=32))
        vals = KF.evaluate_energy_integrand(x_grid;
            wn=0.5, wt=0.8, we=-2.0, wd=0.5, wb=1.0, nuk=0.3, leff=1.0, n=1,
            nutype="harmonic", f0type="maxwellian")
        @test vals isa Vector{ComplexF64}
        @test length(vals) == length(x_grid)
        @test all(isfinite, vals)
        # Element-wise match against the scalar form documented in the docstring.
        p = KF.EnergyParams(0.5, 0.8, -2.0, 0.5, 1.0, 0.3, 1.0, 1,
            "harmonic", "maxwellian", 1.0, false)
        @test vals ≈ [KF.energy_integrand_scalar(x, p) for x in x_grid]
    end

    # =========================================================================
    # Struct construction and defaults
    # =========================================================================
    @testset "fluid CGL energy" begin
        # Single-mode drives on a θ-varying Jacobian with ∫J dθ = 1. With δB/B = A·e^{2πimθ} alone,
        # κ·ξ⊥ = -δB/B and T = 2n·i·n_s·T_s·(1/6)(9/2)|A|²; with ∇·ξ⊥ alone the two terms give the same 3/2.
        jac = (pt; hint = nothing) -> 1.0 + 0.3 * cos(2π * pt[2])
        equil = (eqfun_B=(pt; hint = nothing) -> 2.0, rzphi_jac=jac)
        intr = KF.KineticForcesInternal(; mthsurf=128, mfac=collect(-2:2))
        n, n_s, T_s = 1, 3.0e19, 1.6e-16
        A = 0.02 + 0.01im
        dbob = [0.0im, 0.0im, 0.0im, A, 0.0im]   # m = +1
        zero_m = zeros(ComplexF64, 5)
        T_dbob = KF.calculate_fcgl(0.5, n, 0, nothing, dbob, zero_m, 1.0, n_s, T_s, equil, intr)
        @test T_dbob ≈ 1.5 * n * im * n_s * T_s * abs2(A) rtol = 1e-10
        D = 0.05 - 0.02im
        divx = [0.0im, D, 0.0im, 0.0im, 0.0im]   # m = -1, scaled by divxfac = 2
        T_divx = KF.calculate_fcgl(0.5, n, 0, nothing, zero_m, divx, 2.0, n_s, T_s, equil, intr)
        @test T_divx ≈ 1.5 * n * im * n_s * T_s * abs2(2.0 * D) rtol = 1e-10
        @test KF.calculate_fcgl(0.5, n, 1, nothing, dbob, divx, 1.0, n_s, T_s, equil, intr) == 0
    end

    @testset "KineticForcesControl defaults" begin
        ctrl = KF.KineticForcesControl()
        @test ctrl.fgar_flag == true
        @test ctrl.tgar_flag == false
        @test ctrl.bounce_harmonic_max == 1
        @test ctrl.nutype == "harmonic"
        @test ctrl.f0type == "maxwellian"
        @test ctrl.psilims == [0.0, 1.0]
        # ψ quadrature is rtol-primary: atol_psi is amplitude-sensitive (NTV ∝ δB²)
        @test ctrl.atol_psi == 0.0
        @test ctrl.rtol_psi == 1e-2
        @test ctrl.maxevals_psi == 2000
        # Tolerance ladder: pitch derives from ψ by its margin unless set explicitly; the matrix build has its own default.
        @test isnan(ctrl.rtol_pitch)
        @test KF.torque_pitch_rtol(ctrl) ≈ 1e-3
        @test KF.torque_pitch_rtol(KF.KineticForcesControl(; rtol_psi=1e-3)) ≈ 1e-4
        @test KF.torque_pitch_rtol(KF.KineticForcesControl(; rtol_pitch=1e-5)) == 1e-5
        @test KF.matrix_pitch_rtol(ctrl) == KF.MATRIX_RTOL_PITCH == 1e-3
        @test KF.matrix_pitch_rtol(KF.KineticForcesControl(; rtol_pitch=1e-5, rtol_psi=1e-1)) == 1e-5
    end

    @testset "KineticForcesInternal defaults" begin
        intr = KF.KineticForcesInternal()
        @test intr.ro == 0.0
        @test intr.bo == 0.0
        @test intr.mpert == 0
        @test intr.chi1 == 0.0
        @test isempty(intr.sing_psis)
    end

    @testset "psi_panel_points" begin
        sing_psis = [0.2, 0.5, 0.8]
        # Interior surfaces become panel boundaries, in order
        @test KF.psi_panel_points(sing_psis, 0.1, 0.9) == [0.1, 0.2, 0.5, 0.8, 0.9]
        # Surfaces outside the integration bounds are dropped
        @test KF.psi_panel_points(sing_psis, 0.3, 0.7) == [0.3, 0.5, 0.7]
        # Surfaces at (or within 1e-8 of) a bound would create a degenerate panel — dropped
        @test KF.psi_panel_points(sing_psis, 0.2, 0.8) == [0.2, 0.5, 0.8]
        @test KF.psi_panel_points([0.2 + 5e-9], 0.2, 0.9) == [0.2, 0.9]
        # No surfaces: plain two-point interval
        @test KF.psi_panel_points(Float64[], 0.0, 1.0) == [0.0, 1.0]
        # Unsorted union input (rationals ∪ kinetic resonances) is sorted
        @test KF.psi_panel_points([0.8, 0.2, 0.5], 0.1, 0.9) == [0.1, 0.2, 0.5, 0.8, 0.9]
        # Near-coincident points (kinetic resonance on a rational) collapse to one
        @test KF.psi_panel_points([0.5, 0.5 + 5e-9, 0.2], 0.1, 0.9) == [0.1, 0.2, 0.5, 0.9]
    end

    @testset "find_sign_change_roots" begin
        xs = collect(range(0.0, 1.0; length=101))
        # Two known zeros of a smooth profile
        spl = KF.cubic_interp(xs, @. sin(2π * xs) + 0.5)
        roots = KF.find_sign_change_roots(spl, xs)
        @test length(roots) == 2
        expected = [(π - asin(-0.5)) / (2π), (2π + asin(-0.5)) / (2π)]
        @test isapprox(roots, expected; atol=1e-6)
        # Monotone positive profile: no crossings
        @test isempty(KF.find_sign_change_roots(KF.cubic_interp(xs, 1.0 .+ xs), xs))
        # Exact zero at a node is not a strict sign change — no crash, no root from that pair
        vals = collect(1.0 .- 2 .* xs)
        vals[51] = 0.0  # xs[51] = 0.5 is the true zero
        spl0 = KF.cubic_interp(xs, vals)
        @test length(KF.find_sign_change_roots(spl0, xs)) <= 1
    end

    @testset "kinetic resonance node scan" begin
        # Synthetic frequency closures with analytically known Ω_ℓ(x=1) = 0 locations (evaluated
        # at xeval=1 to keep the closed form): constant ω_b, ω_d and linear ω_E(ψ) = a − b·ψ give
        # ψ_ℓ = (a + ω_d + ℓ·ω_b/n)/b. Constants chosen so no zero falls exactly on a grid node.
        grid = collect(range(0.0, 1.0; length=101))
        wb0, wd0, a, b = 0.1, 0.05, 0.5037, 1.0
        wbhat_f = _ -> wb0
        wdhat_f = _ -> wd0
        welec_f = psi -> a - b * psi
        nodes = sort(KF._resonance_nodes_from_frequencies(wbhat_f, welec_f, wdhat_f, grid; n=1, nl=2, xeval=1.0))
        @test length(nodes) == 5
        @test isapprox(nodes, [0.3537, 0.4537, 0.5537, 0.6537, 0.7537]; atol=1e-10)
        # nl = 0 reduces to the ω_d-shifted ExB resonance alone
        nodes0 = KF._resonance_nodes_from_frequencies(wbhat_f, welec_f, wdhat_f, grid; n=1, nl=0, xeval=1.0)
        @test isapprox(nodes0, [0.5537]; atol=1e-10)
        # No crossings when ω_E never approaches the resonance condition
        @test isempty(KF._resonance_nodes_from_frequencies(wbhat_f, _ -> 10.0, wdhat_f, grid; n=1, nl=2, xeval=1.0))
    end

    @testset "check_psi_quadrature_convergence" begin
        ctrl = KF.KineticForcesControl()  # atol_psi=0, rtol_psi=1e-2
        total = 1.0 + 0.0im
        # Converged: error below rtol*|T|, no warning
        @test_logs KF.check_psi_quadrature_convergence(total, 1e-3, ctrl, "fgar")
        # Hit maxevals: error above tolerance
        @test_logs (:warn, r"maxevals_psi") KF.check_psi_quadrature_convergence(total, 0.5, ctrl, "fgar")
        # Nonzero atol_psi dominating a small torque: the silent-garbage scenario
        ctrl_atol = KF.KineticForcesControl(; atol_psi=1e-2)
        @test_logs (:warn, r"atol_psi") KF.check_psi_quadrature_convergence(1e-3 + 0.0im, 1e-3, ctrl_atol, "fgar")
        # A NaN torque fails every tolerance comparison, so it must error instead of passing silently
        @test_throws ErrorException KF.check_psi_quadrature_convergence(complex(NaN), NaN, ctrl, "fgar")
        @test_throws ErrorException KF.check_psi_quadrature_convergence(total, NaN, ctrl, "fgar")
    end

    @testset "check_inner_quadrature" begin
        # An error estimate above tolerance (QuadGK stopped short) or a NaN must not pass silently
        @test_logs KF.check_inner_quadrature(1.0 + 0im, 1e-6, 0.0, 1e-5, "test converged")
        @test_logs (:warn, r"did not converge") KF.check_inner_quadrature(1.0 + 0im, 1e-3, 0.0, 1e-5, "test capped")
        @test_logs (:warn, r"did not converge") KF.check_inner_quadrature([1.0 + 0im, NaN], 0.0, 0.0, 1e-5, "test nan")
    end

    @testset "METHOD_REGISTRY" begin
        # The registry is the single source of truth for NTV methods. Every entry's
        # flag must be a real KineticForcesControl field (the TOML kwargs splat relies
        # on it) and carry a recognized dispatch kind. No fixed count is asserted —
        # adding a method should not require editing a magic number here.
        for entry in KF.METHOD_REGISTRY
            @test entry.flag in fieldnames(KF.KineticForcesControl)
            @test endswith(string(entry.flag), "_flag")
            @test entry.kind in (:gar, :fcgl)
            @test KF.method_kind(entry.name) == entry.kind
        end
    end

    @testset "KineticForcesState" begin
        state = KF.KineticForcesState()
        @test isempty(state.method_results)
        @test isempty(state.kinetic_matrices)
    end

    @testset "MethodResult defaults" begin
        mr = KF.MethodResult(; method="fgar", nn=1)
        @test mr.total_torque == 0.0 + 0.0im
        @test mr.total_energy == 0.0
        @test isempty(mr.dtdpsi_ell) && isempty(mr.ell)
    end

    # =========================================================================
    # Kinetic profile I/O: HDF5 schema, ASCII back-compat, writer round-trip
    # =========================================================================
    @testset "kinetic profile I/O" begin
        E = GeneralizedPerturbedEquilibrium.Equilibrium
        exdir = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        gpeckf = joinpath(exdir, "TkMkr_D3Dlike_Hmode_kinetic.gpeckf")
        h5 = joinpath(exdir, "TkMkr_D3Dlike_Hmode_kinetic.h5")

        @testset "extension dispatch + raw read" begin
            da = E.read_kinetic_file(gpeckf)
            db = E.read_kinetic_file(h5)
            # legacy ASCII carries no optional fields; the example .h5 carries chi
            @test da.chi_e === nothing && da.chi_i === nothing && da.chi_phi === nothing
            @test db.chi_e !== nothing && db.chi_i !== nothing && db.chi_phi !== nothing
            @test all(>(0), db.chi_i)
            # core columns identical (the .h5 was generated from the .gpeckf)
            @test da.psi == db.psi
            @test da.n_e == db.n_e
            @test da.T_i == db.T_i
            @test da.omega_E == db.omega_E
        end

        @testset "NTV splines identical: ASCII vs HDF5" begin
            ka = E.kinetic_profile_splines(E.read_kinetic_file(gpeckf))
            kb = E.kinetic_profile_splines(E.read_kinetic_file(h5))
            for p in 0.0:0.1:1.0
                @test ka.ne_spline(p) == kb.ne_spline(p)
                @test ka.Ti_spline(p) == kb.Ti_spline(p)
                @test ka.omegaE_spline(p) == kb.omegaE_spline(p)
                @test ka.zeff_spline(p) == kb.zeff_spline(p)
            end
        end

        @testset "writer round-trip" begin
            db = E.read_kinetic_file(h5)
            tmp = tempname() * ".h5"
            E.write_kinetic_h5(tmp, db; provenance="roundtrip")
            dc = E.read_kinetic_file(tmp)
            @test dc.chi_e ≈ db.chi_e
            @test dc.chi_phi ≈ db.chi_phi
            @test dc.n_e ≈ db.n_e
            @test dc.provenance == "roundtrip"
            @test dc.chi_i ≈ db.chi_i
            E.write_kinetic_h5(tmp, E.KineticProfileData(; psi=db.psi, chi_e=db.chi_e))
            @test E.read_kinetic_file(tmp).chi_i === nothing
            rm(tmp; force=true)
        end

        @testset "schema table matches the data fields" begin
            # Every profile dataset the reader and writer iterate is an optional profile field of KineticProfileData, and vice versa.
            table = Set(Symbol(first(p)) for p in E._KINETIC_H5_PROFILES)
            profiles = Set(f for (f, T) in zip(fieldnames(E.KineticProfileData), fieldtypes(E.KineticProfileData)) if T == Union{Nothing,Vector{Float64}})
            @test table == profiles
        end

        @testset "missing required field errors" begin
            # Only psi + n_e: the NTV view must error on the missing T_i
            d = E.KineticProfileData(; psi=[0.0, 0.5, 1.0], n_e=[1e19, 9e18, 8e18])
            @test_throws "missing required 'T_i'" E.kinetic_profile_splines(d)
        end

        @testset "attached to the equilibrium" begin
            template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
            deck = TOML.parsefile(joinpath(template, "gpec.toml"))
            sol = GeneralizedPerturbedEquilibrium.analytic_config(deck)
            # A relative kinetic_file resolves against the deck directory, like eq_filename.
            config = GeneralizedPerturbedEquilibrium.equilibrium_config(
                merge(deck, Dict{String,Any}("Equilibrium" => merge(deck["Equilibrium"], Dict{String,Any}("kinetic_file" => relpath(h5, template))))),
                template
            )
            @test config.kinetic_file == normpath(h5)
            raw = E.read_kinetic_file(h5)
            equil = E.PlasmaEquilibrium(config, sol)
            @test equil.kinetic.psi == raw.psi
            @test equil.kinetic.T_i == raw.T_i
            @test equil.kinetic.chi_e == raw.chi_e
            # A re-form passes the data through instead of reading the file again.
            @test E.PlasmaEquilibrium(config, sol; kinetic=equil.kinetic).kinetic === equil.kinetic

            bare = E.PlasmaEquilibrium(GeneralizedPerturbedEquilibrium.equilibrium_config(deck, template), sol)
            @test bare.kinetic === nothing
            E.attach_kinetic_profiles!(bare, gpeckf)
            @test bare.kinetic.n_e == E.read_kinetic_file(gpeckf).n_e
            @test E.attach_kinetic_profiles!(bare, raw).kinetic === raw
        end

        @testset "NTV views of the attached profiles" begin
            GPEC = GeneralizedPerturbedEquilibrium
            KF = GPEC.KineticForces
            template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
            deck = TOML.parsefile(joinpath(template, "gpec.toml"))
            equil = E.PlasmaEquilibrium(GeneralizedPerturbedEquilibrium.equilibrium_config(deck, template), GeneralizedPerturbedEquilibrium.analytic_config(deck))
            kf = KF.KineticForcesControl()
            @test KF.ntv_profiles(kf, equil) === nothing

            raw = E.read_kinetic_file(h5)
            E.attach_kinetic_profiles!(equil, raw)
            view = KF.ntv_profiles(kf, equil)
            zi, mi = KF.main_ion(equil)
            ref = E.kinetic_profile_splines(raw; zi, zimp=raw.impurity_charge, mi, mimp=raw.impurity_mass, chi1=2π * equil.psio)
            for ψ in 0.0:0.1:1.0
                @test view.Ti_spline(ψ) == ref.Ti_spline(ψ)
                @test view.nui_spline(ψ) == ref.nui_spline(ψ)
                @test view.zeff_spline(ψ) == ref.zeff_spline(ψ)
            end
            @test KF.ntv_species(kf, equil) === nothing
            with_e = KF.ntv_species(KF.KineticForcesControl(; electron=true), equil)
            @test any(sp -> sp.electron, with_e)
        end
    end

    # =========================================================================
    # Multi-n kinetic geometry: each n-block must match an independent single-n build
    # =========================================================================
    @testset "multi-n kinetic geometry and F̄ blocks" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        # The default Solovev plasma on a coarse 16-interval grid, with the n = 1, 2 mode space truncated at psihigh.
        eq_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(; eq_type="sol", jac_type="pest",
            grid_type="core_edge_packed", psilow=1e-4, psihigh=0.9995, mpsi=16, mtheta=256, flux_surface_rtol=1e-7)
        equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(eq_config, GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig())
        ctrl = FFS.ForceFreeStatesControl(; nn_low=1, nn_high=2, qlow=1.02, qhigh=1e3, singfac_min=1e-4, truncate_at_rational_offset=false)
        # One shared poloidal band so the blocks of every mode space are directly comparable.
        mlow = floor(Int, min(equil.params.qmin, 0)) - 4
        mhigh = trunc(Int, 2 * equil.params.qmax)
        function mode_space(nlow, nhigh)
            intr = FFS.ForceFreeStatesInternal()
            intr.nlow, intr.nhigh, intr.npert = nlow, nhigh, nhigh - nlow + 1
            FFS.sing_lim!(intr, ctrl, equil)
            intr.mlow, intr.mhigh = mlow, mhigh
            intr.mpert = mhigh - mlow + 1
            intr.numpert_total = intr.mpert * intr.npert
            return intr
        end
        intr12 = mode_space(1, 2)
        mpert = intr12.mpert
        metric = FFS.make_metric(equil, mpert)
        geom12 = FFS.build_kinetic_metric_matrices(equil, intr12, metric)
        psis = [0.05, 0.3, 0.61, 0.87]

        # Every geometric matrix of block k equals the single-n build at n = k.
        for n in 1:2
            geom_n = FFS.build_kinetic_metric_matrices(equil, mode_space(n, n), metric)
            for name in (:smats, :tmats, :xmats, :ymats, :zmats), psi in psis
                @test FFS.kinetic_metric_block(geom12[name], psi, mpert, n) ≈ reshape(geom_n[name](psi), mpert, mpert) rtol = 1e-13
            end
        end
        # Y and Z carry n, so the n = 2 block is not a copy of n = 1.
        @test !(FFS.kinetic_metric_block(geom12.ymats, 0.3, mpert, 2) ≈ FFS.kinetic_metric_block(geom12.ymats, 0.3, mpert, 1))
        @test !(FFS.kinetic_metric_block(geom12.zmats, 0.3, mpert, 2) ≈ FFS.kinetic_metric_block(geom12.zmats, 0.3, mpert, 1))

        # The condition number of each F̄ block equals the single-n F̄ built from the same kinetic block.
        # Single-n kinetic matrices are tiled into a block-diagonal multi-n set, as the calculated source does.
        mats12 = FFS.build_matrix_splines(equil, intr12, metric)
        xs = metric.xs
        mpsi = length(xs)
        kw12 = zeros(ComplexF64, mpsi, (2mpert)^2, 6)
        kt12 = zeros(ComplexF64, mpsi, (2mpert)^2, 6)
        singles = map(1:2) do n
            intr = mode_space(n, n)
            mats = FFS.build_matrix_splines(equil, intr, metric)
            kw, _ = FFS.fixed_kinetic_matrices(mpert, mpert, mpsi, 0.05, mlow, mats, xs)
            kt = 0.3im .* kw
            for k in 1:6, j in 1:mpert, i in 1:mpert
                idx = ((n - 1) * mpert + j - 1) * 2mpert + (n - 1) * mpert + i
                kw12[:, idx, k] .= kw[:, i+(j-1)*mpert, k]
                kt12[:, idx, k] .= kt[:, i+(j-1)*mpert, k]
            end
            (intr, FFS._compute_fkg_matrices(mats, equil, intr, metric, kw, kt))
        end
        kin12 = FFS._compute_fkg_matrices(mats12, equil, intr12, metric, kw12, kt12).kinetic
        for psi in psis
            conds12 = FFS.fbar_block_conditions(psi, kin12, equil, intr12)
            for n in 1:2
                intr_n, mats_n = singles[n]
                @test conds12[n] ≈ only(FFS.fbar_block_conditions(psi, mats_n.kinetic, equil, intr_n)) rtol = 1e-8
            end
            @test FFS.evaluate_fbar_condition(psi, kin12, equil, intr12) == maximum(conds12)
        end
    end

    @testset "_alloc_energy_segbuf smooth-to-narrow-pole zero allocation" begin
        pk_smooth = KF.EnergyKernelParams(
            KF.EnergyParams(1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1, "harmonic", "maxwellian", 1.0, false))
        pk_narrow = KF.EnergyKernelParams(
            KF.EnergyParams(1e3, 2e3, -5e4, 1e4, 2e5, 0.01, 1.0, 1, "harmonic", "maxwellian", 1.0, false))
        a_smooth, a_narrow_first, a_narrow_repeat, nsegs, val_narrow =
            _d3_check_energy_segbuf_alloc(pk_smooth, pk_narrow)
        @test isfinite(val_narrow)
        @test 16 <= nsegs <= 128
        @test a_smooth == 0
        @test a_narrow_first == 0
        @test a_narrow_repeat == 0
    end

    @testset "_gk15 matches QuadGK cached rule and exact final panel sum" begin
        p_smooth = KF.EnergyParams(1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1,
            "harmonic", "maxwellian", 1.0, false)
        pk = KF.EnergyKernelParams(p_smooth)
        f = KF.ResonantIntegrandU(pk, 0, zero(ComplexF64), zero(ComplexF64),
            zero(ComplexF64), zero(ComplexF64))
        pts = [0.0, sqrt(KF.X_ENERGY_MAX)]

        # (a) The scalar fallback reproduces QuadGK's cached rule bit for bit: node order and
        # accumulation order both match `QuadGK.evalrule`, so panels, errors and heap ties are exact.
        atol = 2.75912435e-9
        segs = KF._alloc_energy_segbuf()
        qsegs = KF._alloc_energy_segbuf()
        I, E = KF._gk15_integrate_u_scalar(f, pts, length(pts), atol, 0.0, segs)
        qI, qE = KF.quadgk(f, pts...; atol=atol, rtol=0.0, segbuf=qsegs)
        @test I == qI
        @test E == qE
        @test length(segs) == length(qsegs)
        @test sort(segs; by=s -> (s.a, s.b)) == sort(qsegs; by=s -> (s.a, s.b))

        # Equal-error ties must follow DataStructures' Reverse heap exactly: percolate_down! picks
        # the right child on a tie, so refinement matches QuadGK's 34 panels with no warning.
        # The old swap-based heap picked the left child, stopped at 32 panels, and warned.
        atol_tie = 5.3626347932218024e-17
        segs_tie = KF._alloc_energy_segbuf()
        qsegs_tie = KF._alloc_energy_segbuf()
        I_tie, E_tie = KF._gk15_integrate_u_scalar(f, pts, length(pts), atol_tie, 0.0, segs_tie)
        qI_tie, qE_tie = KF.quadgk(f, pts...; atol=atol_tie, rtol=0.0, segbuf=qsegs_tie)
        @test I_tie == qI_tie
        @test E_tie == qE_tie
        @test length(segs_tie) == length(qsegs_tie) == 34
        @test segs_tie == qsegs_tie
        @test E_tie <= atol_tie

        # The returned error is the exact sum of the final panels, not a drifted rolling estimate
        # that could hide an unconverged result from check_inner_quadrature.
        atol_sum = 2.759124443192e-9
        segs_sum = KF._alloc_energy_segbuf()
        _, E_sum = KF._gk15_integrate_u_scalar(f, pts, length(pts), atol_sum, 0.0, segs_sum)
        @test E_sum == sum(seg.E for seg in segs_sum)

        # (b) The production SIMD path: with a 5% margin on the stopping threshold both rules stop
        # on the same panel count, and the integral agrees with QuadGK far inside `rtol = 1e-13`.
        # (Bit equality is impossible by design: vector `exp` + FMA accumulation shift each node by
        # ~1 ulp, so exact ties and the ν=0/CGL/extreme-magnitude edges use the scalar fallback.)
        atol_simd = 1.05 * E
        simd_segs = KF._alloc_energy_segbuf()
        hits = Ref(0)
        I_simd, E_simd = KF._gk15_integrate_u(f, pts, length(pts), atol_simd, 0.0, simd_segs, hits)
        nsimd = length(simd_segs)
        @test nsimd == length(segs)
        @test isapprox(I_simd, qI; rtol=1e-13)
        @test isapprox(E_simd, qE; rtol=1e-6)
        @test hits[] == 1 + 2 * (nsimd - 1)

        # Zero heap allocations on the production SIMD path with a preallocated segbuf.
        a_simd, hits_alloc, nseg_alloc, I_alloc = _d3_check_gk15_simd_alloc(f, pts, atol_simd, 0.0)
        @test a_simd == 0
        @test hits_alloc > 0
        @test nseg_alloc == nsimd
        @test I_alloc == I_simd

        # Fixed-panel parity on the identical partitions (fresh buffers: `resize!` shrinks them).
        I_fixed_simd = _d3_gk15_fixed_sum(f, pts, length(pts), KF._alloc_energy_segbuf(), false)
        I_fixed_scal = _d3_gk15_fixed_sum(f, pts, length(pts), KF._alloc_energy_segbuf(), true)
        @test isapprox(I_fixed_simd, I_fixed_scal; rtol=1e-13)

        # (c) Fallbacks must return exactly the scalar rule: CGL, panels beyond u = 26, extreme
        # 1e±150 magnitudes, and a ν = 0 pole sitting exactly on a node (0/0 regular-part path).
        p_cgl = KF.EnergyParams(1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1,
            "zero", "cgl", 1.0, false)
        f_cgl = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_cgl), 0, zero(ComplexF64),
            zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
        @test !KF._gk15_segment_simd(f_cgl, 0.0, 1.0)[1]
        @test KF._gk15_segment(f_cgl, 0.0, 1.0) == KF._gk15_segment_scalar(f_cgl, 0.0, 1.0)

        @test !KF._gk15_segment_simd(f, 0.0, 30.0)[1]
        @test KF._gk15_segment(f, 0.0, 30.0) == KF._gk15_segment_scalar(f, 0.0, 30.0)

        p_big = KF.EnergyParams(1e150, 1e150, 1e150, 1e150, 1e150, 1e150, 1.0, 1,
            "krook", "maxwellian", 1.0, false)
        f_big = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_big), 0, zero(ComplexF64),
            zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
        @test !KF._gk15_segment_simd(f_big, 0.0, 1.0)[1]
        @test isfinite(KF._gk15_segment(f_big, 0.0, 1.0).I)
        @test KF._gk15_segment(f_big, 0.0, 1.0) == KF._gk15_segment_scalar(f_big, 0.0, 1.0)

        p_tiny = KF.EnergyParams(1e-150, 1e-150, 1e-150, 1e-150, 1e-150, 1e-150, 1.0, 1,
            "krook", "maxwellian", 1.0, false)
        f_tiny = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_tiny), 0, zero(ComplexF64),
            zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
        @test !KF._gk15_segment_simd(f_tiny, 0.0, 1.0)[1]
        @test KF._gk15_segment(f_tiny, 0.0, 1.0) == KF._gk15_segment_scalar(f_tiny, 0.0, 1.0)

        # ν = 0 pole exactly on the leftmost node of [0, 1]: d1 = dx1² = 0 must fall back.
        u_node = muladd(KF._GK15_X[1], 0.5, 0.5)
        f_pole = KF.ResonantIntegrandU(pk, 1, complex(u_node^2, -0.0), zero(ComplexF64),
            ComplexF64(1.0), zero(ComplexF64))
        @test !KF._gk15_segment_simd(f_pole, 0.0, 1.0)[1]
        @test isfinite(KF._gk15_segment(f_pole, 0.0, 1.0).I)
        @test KF._gk15_segment(f_pole, 0.0, 1.0) == KF._gk15_segment_scalar(f_pole, 0.0, 1.0)

        # Non-finite integrand values still throw DomainError from the scalar fallback.
        p_nan = KF.EnergyParams(NaN, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1,
            "krook", "maxwellian", 1.0, false)
        f_nan = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_nan), 0, zero(ComplexF64),
            zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
        @test !KF._gk15_segment_simd(f_nan, 0.0, 1.0)[1]
        @test_throws DomainError KF._gk15_segment(f_nan, 0.0, 1.0)
    end

    @testset "_fast_exp_neg accuracy and SIMD positive activation" begin
        # Cody–Waite degree-13: max relative error below a couple of Float64 ulp of `Base.exp`
        # on the SIMD domain (the polynomial itself is accurate to 5.7e-18 vs 50-digit mpmath).
        xs = range(0.0, 700.0; length=20001)
        max_rel = maximum(abs(KF._fast_exp_neg(x) - exp(-x)) / exp(-x) for x in xs)
        @test max_rel < 1e-15
        @test KF._fast_exp_neg(0.0) == 1.0
        @test abs(KF._fast_exp_neg(676.0) - exp(-676.0)) <= 1e-15 * exp(-676.0)

        # Positive activation: representative DIIID-like scales with npole ∈ 0:2 for the harmonic
        # and krook operators must run on the SIMD path for essentially every segment, while
        # staying within 1e-13 of QuadGK on the identical production panels and allocating nothing.
        cases = [
            ((1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1), "harmonic", "maxwellian", false, 0),
            ((1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1), "krook", "maxwellian", false, 0),
            ((1e3, 2e3, -5e4, 1e4, 3e4, 1e3, 1.0, 1), "harmonic", "maxwellian", false, 1),
            ((1e3, 2e3, -5e4, 1e4, 3e4, 1e3, 1.0, 1), "krook", "maxwellian", false, 1),
            ((1e3, 2e3, 6e4, 1e4, -5e4, 1e3, 1.0, 1), "harmonic", "maxwellian", false, 2),
            ((1e3, 2e3, 6e4, 1e4, -5e4, 1e3, 1.0, 1), "krook", "maxwellian", false, 2),
            ((1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1), "zero", "maxwellian", false, 0),
            ((1e3, 2e3, -5e4, 1e4, 3e4, 1e3, 1.0, 1), "small", "park", false, 1),
            ((1e3, 2e3, -5e4, 1e4, 3e4, 1e3, 1.0, 1), "harmonic", "maxwellian", true, 1)
        ]
        total_hits = 0
        total_evals = 0
        for (args, nu, f0, qt, npole_expected) in cases
            pk_case = KF.EnergyKernelParams(KF.EnergyParams(args..., nu, f0, 1.0, qt))
            npole, xp1, xp2, r1, r2, pc = KF._energy_poles(pk_case)
            @test npole == npole_expected
            f_case = KF.ResonantIntegrandU(pk_case, npole, xp1, xp2, r1, r2)
            pts_case = Vector{Float64}(undef, KF.MAX_ENERGY_BREAKS)
            npts = KF._energy_breakpoints!(pts_case, npole, xp1, xp2)
            @test 2 <= npts <= KF.MAX_ENERGY_BREAKS

            # Per-panel and fixed-sum parity: every individual segment stays within rtol < 1e-13.
            for j in 1:npts-1
                s_simd = KF._gk15_segment(f_case, pts_case[j], pts_case[j+1])
                s_scal = KF._gk15_segment_scalar(f_case, pts_case[j], pts_case[j+1])
                @test isapprox(s_simd.I, s_scal.I; rtol=1e-13)
            end
            I_simd = _d3_gk15_fixed_sum(f_case, pts_case, npts, KF._alloc_energy_segbuf(), false)
            I_scal = _d3_gk15_fixed_sum(f_case, pts_case, npts, KF._alloc_energy_segbuf(), true)
            @test isapprox(I_simd, I_scal; rtol=1e-13)

            # Adaptive SIMD vs QuadGK on the same integrand and breakpoints.
            segs_case = KF._alloc_energy_segbuf()
            I_ad, _ = KF._gk15_integrate_u(f_case, pts_case, npts, 1e-10, 0.0, segs_case)
            qI_ad, _ = KF.quadgk(f_case, pts_case[1:npts]...; atol=1e-10, rtol=0.0)
            @test isapprox(I_ad, qI_ad; rtol=1e-13)

            val, hits, total, nfinal, alloc = _d3_check_energy_simd_activation(pk_case, 1e-10, 1e-8)
            @test isfinite(val)
            @test isfinite(pc)
            @test hits > 0
            @test nfinal >= 2
            min_frac = nu == "small" ? 0.5 : (npole_expected == 2 ? 0.8 : 0.95)
            @test hits >= min_frac * total
            @test alloc == 0
            total_hits += hits
            total_evals += total
        end
        @test total_hits / total_evals > 0.90

        # Severe pole-subtraction cancellation right on an ultra-narrow "small" pole falls back
        # to the exact scalar rule so single-panel error stays below 1e-13.
        pk_cancel = KF.EnergyKernelParams(
            KF.EnergyParams(1e3, 2e3, -5e4, 1e4, 3e4, 1e3, 1.0, 1, "small", "maxwellian", 1.0, true))
        np_c, xp1_c, xp2_c, r1_c, r2_c, _ = KF._energy_poles(pk_cancel)
        f_cancel = KF.ResonantIntegrandU(pk_cancel, np_c, xp1_c, xp2_c, r1_c, r2_c)
        a_c, b_c = 1.1925638338888604, 1.192582403567252
        @test !KF._gk15_segment_simd(f_cancel, a_c, b_c)[1]
        @test KF._gk15_segment(f_cancel, a_c, b_c) == KF._gk15_segment_scalar(f_cancel, a_c, b_c)

        # Severe cancellation between two subtracted pole terms on a tail panel also falls back
        # to the exact scalar rule.
        pk_p2c = KF.EnergyKernelParams(
            KF.EnergyParams(-36378.15215, -1e4, 1.8e5, 1e4, 8.5e4, 1e3, -1.0, 1, "zero", "maxwellian", 1.0, false))
        np_2c, xp1_2c, xp2_2c, r1_2c, r2_2c, _ = KF._energy_poles(pk_p2c)
        f_p2c = KF.ResonantIntegrandU(pk_p2c, np_2c, xp1_2c, xp2_2c, r1_2c, r2_2c)
        @test !KF._gk15_segment_simd(f_p2c, 7.25, 10.0)[1]
        @test KF._gk15_segment(f_p2c, 7.25, 10.0) == KF._gk15_segment_scalar(f_p2c, 7.25, 10.0)
    end

    # =========================================================================
    # G-4.3: Estrin exp and u³-cleared harmonic-ν guards
    # =========================================================================
    @testset "G-4.3 Estrin exp and u³-cleared harmonic-ν guards" begin
        @test KF._fast_exp_neg(0.0) === 1.0
        ln2 = log(2.0)
        for k in 1:1000
            x = (k - 0.5) * ln2
            x <= 700.0 || break
            @test abs(KF._fast_exp_neg(x) - exp(-x)) <= 1e-15 * exp(-x)
        end

        # _fast_abs_complex agrees with hypot across normal, zero, tiny, and huge scales.
        for z in (0.0 + 0.0im, 3.0 + 4.0im, -1.5 + 2.7im, 1e-200 + 2e-200im, 1e200 - 3e200im)
            got = KF._fast_abs_complex(z)
            ref = abs(z)
            @test (ref == 0.0 ? got === 0.0 : isapprox(got, ref; rtol=1e-15))
        end

        # Harmonic-ν extreme-magnitude and tiny-u³ underflow guards must fall back bit-identically.
        p_hbig = KF.EnergyParams(1e150, 1e150, 1e150, 1e150, 1e150, 1e150, 1.0, 1, "harmonic", "maxwellian", 1.0, false)
        f_hbig = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_hbig), 0, zero(ComplexF64), zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
        @test !KF._gk15_segment_simd(f_hbig, 0.0, 1.0)[1]
        @test KF._gk15_segment(f_hbig, 0.0, 1.0) == KF._gk15_segment_scalar(f_hbig, 0.0, 1.0)

        p_htiny = KF.EnergyParams(1e-150, 1e-150, 1e-150, 1e-150, 1e-150, 1e-150, 1.0, 1, "harmonic", "maxwellian", 1.0, false)
        f_htiny = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_htiny), 0, zero(ComplexF64), zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
        @test !KF._gk15_segment_simd(f_htiny, 0.0, 1.0)[1]
        @test KF._gk15_segment(f_htiny, 0.0, 1.0) == KF._gk15_segment_scalar(f_htiny, 0.0, 1.0)

        p_hnorm = KF.EnergyParams(1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1, "harmonic", "maxwellian", 1.0, false)
        f_hnorm = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_hnorm), 0, zero(ComplexF64), zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
        # Panel [0, 1e-110]: u_lo ~ 4e-113 so u_lo^3 underflows to 0.0 — must fall back to scalar.
        @test !KF._gk15_segment_simd(f_hnorm, 0.0, 1e-110)[1]
        @test KF._gk15_segment(f_hnorm, 0.0, 1e-110) == KF._gk15_segment_scalar(f_hnorm, 0.0, 1e-110)

        # Sub-physical tiny num_re / b_d on [0.5e-20, 1.5e-20] where u^3 > 0 but num_re*u^3 or
        # b_d*u^3 would underflow to 0.0 must also fall back bit-identically to scalar.
        for p_uf in (
            KF.EnergyParams(1e-166, 0.0, 0.0, 0.0, 0.0, 1e-70, 0.0, 1, "harmonic", "maxwellian", 1.0, false),
            KF.EnergyParams(1e95, 0.0, 1e-265, 0.0, 0.0, 1e-70, 0.0, 1, "harmonic", "maxwellian", 1.0, false)
        )
            f_uf = KF.ResonantIntegrandU(KF.EnergyKernelParams(p_uf), 0,
                zero(ComplexF64), zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
            @test !KF._gk15_segment_simd(f_uf, 0.5e-20, 1.5e-20)[1]
            @test KF._gk15_segment(f_uf, 0.5e-20, 1.5e-20) == KF._gk15_segment_scalar(f_uf, 0.5e-20, 1.5e-20)
        end

        # General harmonic panels: < 1e-14 relative error vs scalar across npole 0:2 and qt/f0type.
        for (args, f0, qt) in (
            ((1e3, 2e3, 5e4, 1e4, 3e4, 1e3, 1.0, 1), "maxwellian", false),
            ((1e3, 2e3, -5e4, 1e4, 3e4, 1e3, 1.0, 1), "maxwellian", true),
            ((1e3, 2e3, 6e4, 1e4, -5e4, 1e3, 1.0, 1), "park", false)
        )
            pk = KF.EnergyKernelParams(KF.EnergyParams(args..., "harmonic", f0, 1.0, qt))
            np, xp1, xp2, r1, r2, _ = KF._energy_poles(pk)
            f_h = KF.ResonantIntegrandU(pk, np, xp1, xp2, r1, r2)
            ok, s_simd = KF._gk15_segment_simd(f_h, 0.1, 3.5)
            s_scal = KF._gk15_segment_scalar(f_h, 0.1, 3.5)
            @test ok
            @test isapprox(s_simd.I, s_scal.I; rtol=1e-14)
        end
    end

    # =========================================================================
    # K4b: Fused co+counter passing GK15 single-heap energy integral
    # =========================================================================
    @testset "K4b fused co+counter passing GK15 energy integration" begin
        # Default KineticForcesControl leaves fuse_passing_energy=false.
        @test KF.KineticForcesControl().fuse_passing_energy == false

        segbuf = KF._alloc_energy_segbuf()
        ptsbuf = Vector{Float64}(undef, KF.MAX_ENERGY_BREAKS)

        # Sweep across circulating regimes: normal, 2-pole split, 2-pole same-branch, near-pole,
        # wb=0 coincident pole, all 4 nutypes (zero/small/krook/harmonic), all 3 f0types
        # (maxwellian/park/cgl), and qt=false/true.
        cases = [
            ("harmonic maxwellian normal", 1e3, 2e3, 5e4, 1e2, 3e4, 1e3, 2.5, 1, 1.0, false, 4, 1),
            ("harmonic maxwellian qt=true", 1e3, 2e3, 5e4, 1e2, 3e4, 1e3, 2.5, 1, 1.0, true, 4, 1),
            ("harmonic maxwellian 2-pole split", 1e3, 2e3, -2e4, 5e3, 1.5e4, 5e2, 2.5, 1, 1.0, false, 4, 1),
            ("harmonic maxwellian 2-pole same", 1e3, 2e3, 2e4, 5e3, 1.8e4, 2e2, 2.5, 1, 1.0, false, 4, 1),
            ("harmonic maxwellian narrow pole", 1e3, 2e3, -2e4, 5e3, 1.5e4, 1.0, 2.5, 1, 1.0, false, 4, 1),
            ("harmonic park", 1e3, 2e3, 5e4, 1e2, 3e4, 1e3, 2.5, 1, 1.0, false, 4, 2),
            ("harmonic park qt=true", 1e3, 2e3, -2e4, 5e3, 1.5e4, 5e2, 2.5, 1, 1.0, true, 4, 2),
            ("krook maxwellian", 1e3, 2e3, -2e4, 5e3, 1.5e4, 5e2, 2.5, 1, 1.0, false, 3, 1),
            ("small maxwellian", 1e3, 2e3, -2e4, 5e3, 1.5e4, 5e2, 2.5, 1, 1.0, false, 2, 1),
            ("zero maxwellian (real poles)", 1e3, 2e3, -2e4, 5e3, 1.5e4, 0.0, 2.5, 1, 1.0, false, 1, 1),
            ("wb=0 coincident pole", 1e3, 2e3, -2e4, 5e3, 0.0, 5e2, 2.5, 1, 1.0, false, 4, 1),
            ("cgl", 1e3, 2e3, 5e4, 1e2, 3e4, 1e3, 2.5, 1, 1.0, false, 4, 3),
            ("cgl qt=true", 1e3, 2e3, 5e4, 1e2, 3e4, 1e3, 2.5, 1, 1.0, true, 4, 3)
        ]
        for (label, wn, wt, we, wd, wb, nuk, leff, n, nufac, qt, nuid, f0id) in cases
            pk_co = KF.EnergyKernelParams(wn, wt, we, wd, wb, nuk, leff, n, nufac, qt, nuid, f0id)
            pk_ctr = KF.EnergyKernelParams(wn, wt, we, wd, -wb, nuk, leff, n, nufac, qt, nuid, f0id)
            v_sep = KF._integrate_energy_fast(pk_co, 1e-10, 1e-8, segbuf, ptsbuf) +
                    KF._integrate_energy_fast(pk_ctr, 1e-10, 1e-8, segbuf, ptsbuf)
            v_fus, hits, alloc = _k4b_alloc_and_val(pk_co, 1e-10, 1e-8)
            @test isapprox(v_fus, v_sep; atol=1e-10, rtol=1e-8)
            if f0id != 3
                @test alloc == 0
                @test hits > 0
            end
        end

        # Per-panel SIMD vs exact scalar parity (< 1e-13) and domain-guard fallback trigger.
        pk_split = KF.EnergyKernelParams(1e3, 2e3, -2e4, 5e3, 1.5e4, 5e2, 2.5, 1, 1.0, false, 4, 1)
        pk_split_ctr = KF.EnergyKernelParams(1e3, 2e3, -2e4, 5e3, -1.5e4, 5e2, 2.5, 1, 1.0, false, 4, 1)
        np1, xp1, xp2, r1, r2, _ = KF._energy_poles(pk_split)
        np2, xp3, xp4, r3, r4, _ = KF._energy_poles(pk_split_ctr)
        f_cc = KF.ResonantCoCounterIntegrandU(
            KF.ResonantIntegrandU(pk_split, np1, xp1, xp2, r1, r2),
            KF.ResonantIntegrandU(pk_split_ctr, np2, xp3, xp4, r3, r4))
        f_union = KF.ResonantIntegrandU(pk_split, 2, xp1, xp3, r1, r3)
        pre = KF._prep_gk15_simd(f_union, Val(2), Val(true))
        ok_p, seg_p = KF._gk15_segment_simd_co_counter_pre(pre, 0.5, 1.0, Val(2), Val(true))
        seg_s = KF._gk15_segment_scalar(f_cc, 0.5, 1.0)
        @test ok_p
        @test abs(seg_p.I - seg_s.I) / abs(seg_s.I) < 1e-13
        # Fallback domain triggers: b > _SIMD_UMAX, tiny u near 0 for harmonic, and out-of-range a_d.
        ok_hi, _ = KF._gk15_segment_simd_co_counter_pre(pre, 0.5, 30.0, Val(2), Val(true))
        @test !ok_hi
        ok_lo, _ = KF._gk15_segment_simd_co_counter_pre(pre, 0.0, 1e-25, Val(2), Val(true))
        @test !ok_lo
        pk_extreme = KF.EnergyKernelParams(1e3, 2e3, 5e4, 1e2, 3e4, 1e80, 2.5, 1, 1.0, false, 3, 1)
        pk_extreme_ctr = KF.EnergyKernelParams(1e3, 2e3, 5e4, 1e2, -3e4, 1e80, 2.5, 1, 1.0, false, 3, 1)
        hits_ex = Ref(0)
        v_ex_fus = KF._integrate_energy_co_counter_fast(pk_extreme, 0.0, 1e-12, segbuf, ptsbuf, hits_ex)
        v_ex_sep = KF._integrate_energy_fast(pk_extreme, 0.0, 1e-12, segbuf, ptsbuf) +
                   KF._integrate_energy_fast(pk_extreme_ctr, 0.0, 1e-12, segbuf, ptsbuf)
        @test hits_ex[] == 0
        @test isapprox(v_ex_fus, v_ex_sep; rtol=1e-10)

        # End-to-end torque computation with fuse_passing_energy=false vs true.
        E = GeneralizedPerturbedEquilibrium.Equilibrium
        eq_config = E.EquilibriumConfig(; eq_type="sol", jac_type="pest",
            grid_type="core_edge_packed", psilow=1e-4, psihigh=0.9995, mpsi=16, mtheta=64, flux_surface_rtol=1e-7)
        equil = E.PlasmaEquilibrium(eq_config, E.SolovevConfig())
        psi_k = collect(range(0.0, 1.0; length=21))
        kdata = E.KineticProfileData(;
            psi=psi_k,
            n_i=@.(5.0e19 * (1.0 - 0.5 * psi_k)),
            n_e=@.(5.5e19 * (1.0 - 0.5 * psi_k)),
            T_i=@.(2.0e3 * (1.0 - 0.5 * psi_k)),
            T_e=@.(2.5e3 * (1.0 - 0.5 * psi_k)),
            omega_E=@.(2.0e4 * (1.0 - 0.4 * psi_k)))
        kprof = E.kinetic_profile_splines(kdata; zi=1, zimp=6, mi=2, mimp=12, chi1=2π * equil.psio)
        kf_intr = KF.KineticForcesInternal(equil; verbose=false)
        kf_intr.mlow, kf_intr.mhigh, kf_intr.mpert = -2, 2, 5
        kf_intr.nlow, kf_intr.nhigh, kf_intr.npert, kf_intr.numpert_total = 1, 1, 1, 5
        kf_intr.mfac = collect(-2:2)
        kf_intr.psilow, kf_intr.psilim = 0.05, 0.95
        kf_intr.sing_psis = Float64[]
        psi_p = collect(range(0.0, 1.0; length=17))
        db_mat = [ComplexF64(0.05 * (1 + k) * (0.2 + p), 0.01 * k) for p in psi_p, k in 1:5]
        dv_mat = [ComplexF64(0.02 * (0.3 + p), -0.01 * k) for p in psi_p, k in 1:5]
        kf_intr.dbob_m = cubic_interp(psi_p, Series(db_mat); extrap=ExtendExtrap())
        kf_intr.divx_m = cubic_interp(psi_p, Series(dv_mat); extrap=ExtendExtrap())
        st_def = KF.KineticForcesState()
        st_fus = KF.KineticForcesState()
        c_def = KF.KineticForcesControl(; fgar_flag=true, pgar_flag=true, bounce_harmonic_max=2,
            rtol_psi=1e-2, rtol_pitch=1e-3, axis_validity_suppression=false, fuse_passing_energy=false)
        c_fus = KF.KineticForcesControl(; fgar_flag=true, pgar_flag=true, bounce_harmonic_max=2,
            rtol_psi=1e-2, rtol_pitch=1e-3, axis_validity_suppression=false, fuse_passing_energy=true)
        KF.compute_torque_all_methods!(st_def, kf_intr, c_def, equil, kprof; z=1, m=2)
        KF.compute_torque_all_methods!(st_fus, kf_intr, c_fus, equil, kprof; z=1, m=2)
        for mname in ("fgar", "pgar")
            r0 = st_def.method_results[mname]
            r1 = st_fus.method_results[mname]
            @test isapprox(r1.total_torque, r0.total_torque; rtol=1e-6)
            @test isapprox(r1.total_energy, r0.total_energy; rtol=1e-6)
        end

        # CalculatedKineticMatrices forwarding: fuse_passing_energy=true must exercise the fused
        # passing energy path inside compute_calculated_kinetic_matrices and match default parity.
        let FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
            sp_ion = E.ResolvedNTVSpecies(1, 2, false, "D", kprof)
            ctrl_ffs = FFS.ForceFreeStatesControl(; nn_low=1, nn_high=1, qlow=1.02, qhigh=1e3,
                singfac_min=1e-4, truncate_at_rational_offset=false)
            intr_ckm = FFS.ForceFreeStatesInternal()
            intr_ckm.nlow, intr_ckm.nhigh, intr_ckm.npert = 1, 1, 1
            FFS.sing_lim!(intr_ckm, ctrl_ffs, equil)
            intr_ckm.mlow, intr_ckm.mhigh, intr_ckm.mpert = -2, 2, 5
            intr_ckm.numpert_total = 5
            metric_ckm = FFS.make_metric(equil, intr_ckm.mpert)
            kw_def, kt_def = KF.compute_calculated_kinetic_matrices(
                ctrl_ffs, equil, intr_ckm, metric_ckm, nothing;
                kf_ctrl=c_def, kinetic_profiles=kprof, species=[sp_ion], psis=[0.35, 0.65])
            kw_fus, kt_fus = KF.compute_calculated_kinetic_matrices(
                ctrl_ffs, equil, intr_ckm, metric_ckm, nothing;
                kf_ctrl=c_fus, kinetic_profiles=kprof, species=[sp_ion], psis=[0.35, 0.65])
            @test isapprox(kw_fus, kw_def; rtol=1e-6)
            @test isapprox(kt_fus, kt_def; rtol=1e-6)
            @test kw_fus != kw_def || kt_fus != kt_def
        end
    end

    # =========================================================================
    # G-4.1: 9-band Toeplitz kinetic metric splines vs independent dense splines
    # =========================================================================
    @testset "G-4.1 KineticMetricBandInterp vs dense splines" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        UT = GeneralizedPerturbedEquilibrium.Utilities
        eq_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(; eq_type="sol", jac_type="pest",
            grid_type="core_edge_packed", psilow=1e-4, psihigh=0.9995, mpsi=16, mtheta=128, flux_surface_rtol=1e-7)
        equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(eq_config, GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig())
        ctrl = FFS.ForceFreeStatesControl(; nn_low=1, nn_high=3, qlow=1.02, qhigh=1e3, singfac_min=1e-4, truncate_at_rational_offset=false)
        mlow = -4
        mhigh = 6
        mpert = mhigh - mlow + 1

        function make_intr(nlow, nhigh)
            intr = FFS.ForceFreeStatesInternal()
            intr.nlow, intr.nhigh, intr.npert = nlow, nhigh, nhigh - nlow + 1
            FFS.sing_lim!(intr, ctrl, equil)
            intr.mlow, intr.mhigh, intr.mpert = mlow, mhigh, mpert
            intr.numpert_total = intr.mpert * intr.npert
            return intr
        end

        metric = FFS.make_metric(equil, mpert)
        mpsi = metric.mpsi

        # Independent dense spline oracle built straight from the nodal equations (pre-G-4.1 formula).
        function dense_kinetic_metric_oracle(equil_, intr_, metric_)
            (; mpert, nlow, nhigh, mlow, mhigh) = intr_
            mpsi_ = metric_.mpsi
            mtheta_ = metric_.mtheta
            chi1 = 2π * equil_.psio
            fmodb_fs = zeros(Float64, mpsi_, mtheta_, 8)
            hint = Ref(1)
            p1_vec = [equil_.profiles.P_deriv(metric_.xs[i]; hint=hint) for i in 1:mpsi_]
            for jtheta in 1:mtheta_, ipsi in 1:mpsi_
                theta_norm = equil_.rzphi_ys[jtheta]
                p1 = p1_vec[ipsi]
                q = equil_.profiles.q_spline.y[ipsi]
                r_coord_sq = equil_.rzphi_rsquared.nodal_derivs.partials[1, ipsi, jtheta]
                eta_offset = equil_.rzphi_offset.nodal_derivs.partials[1, ipsi, jtheta]
                jac = equil_.rzphi_jac.nodal_derivs.partials[1, ipsi, jtheta]
                jac1 = equil_.rzphi_jac.nodal_derivs.partials[2, ipsi, jtheta]
                rfac = sqrt(r_coord_sq)
                eta = 2π * (theta_norm + eta_offset)
                rs = equil_.ro + rfac * cos(eta)
                fx1 = equil_.rzphi_rsquared.nodal_derivs.partials[2, ipsi, jtheta]
                fx2 = equil_.rzphi_offset.nodal_derivs.partials[2, ipsi, jtheta]
                fx3 = equil_.rzphi_nu.nodal_derivs.partials[2, ipsi, jtheta]
                fy1 = equil_.rzphi_rsquared.nodal_derivs.partials[3, ipsi, jtheta]
                fy2 = equil_.rzphi_offset.nodal_derivs.partials[3, ipsi, jtheta]
                fy3 = equil_.rzphi_nu.nodal_derivs.partials[3, ipsi, jtheta]
                v11 = fx1 / (2.0 * rfac)
                v12 = fx2 * 2π * rfac
                v13 = fx3 * rs
                v21 = fy1 / (2.0 * rfac)
                v22 = (1.0 + fy2) * 2π * rfac
                v23 = fy3 * rs
                v33 = 2π * rs
                g12 = v11 * v21 + v12 * v22 + v13 * v23
                g13 = v33 * v13
                g22 = v21^2 + v22^2 + v23^2
                g23 = v23 * v33
                g33 = v33^2
                B = equil_.eqfun_B.nodal_derivs.partials[1, ipsi, jtheta]
                dBdpsi = equil_.eqfun_B.nodal_derivs.partials[2, ipsi, jtheta]
                dBdtheta = equil_.eqfun_B.nodal_derivs.partials[3, ipsi, jtheta]
                b2h = B^2 / 2
                b2hp = B * dBdpsi
                b2ht = B * dBdtheta
                eqfun_fy2 = equil_.eqfun_metric1.nodal_derivs.partials[3, ipsi, jtheta]
                eqfun_fy3 = equil_.eqfun_metric2.nodal_derivs.partials[3, ipsi, jtheta]
                fmodb_fs[ipsi, jtheta, 1] = jac * (p1 + b2hp) - chi1^2 * b2ht * (g12 + q * g13) / (jac * b2h * 2)
                fmodb_fs[ipsi, jtheta, 2] = chi1^2 * b2ht * (g23 + q * g33) / (jac * b2h * 2)
                fmodb_fs[ipsi, jtheta, 3] = jac * b2h * 2
                fmodb_fs[ipsi, jtheta, 4] = jac1 * b2h * 2 - chi1^2 * b2h * 2 * eqfun_fy2
                fmodb_fs[ipsi, jtheta, 5] = -2π * chi1^2 / jac * (g12 + q * g13)
                fmodb_fs[ipsi, jtheta, 6] = chi1^2 * b2h * 2 * eqfun_fy3
                fmodb_fs[ipsi, jtheta, 7] = 2π * chi1^2 / jac * (g23 + q * g33)
                fmodb_fs[ipsi, jtheta, 8] = 2π * chi1^2 / jac * (g22 + q * g23)
            end
            fc = UT.FourierCoefficients(metric_.xs, metric_.ys, fmodb_fs, mpert - 1)
            npert_ = nhigh - nlow + 1
            sf = zeros(ComplexF64, mpsi_, mpert^2 * npert_)
            tf = zeros(ComplexF64, mpsi_, mpert^2 * npert_)
            xf = zeros(ComplexF64, mpsi_, mpert^2 * npert_)
            yf = zeros(ComplexF64, mpsi_, mpert^2 * npert_)
            zf = zeros(ComplexF64, mpsi_, mpert^2 * npert_)
            sb = Vector{ComplexF64}(undef, 2mpert - 1)
            tb = similar(sb)
            xb = similar(sb)
            y1b = similar(sb)
            y2b = similar(sb)
            z1b = similar(sb)
            z2b = similar(sb)
            z3b = similar(sb)
            for ipsi in 1:mpsi_
                q = equil_.profiles.q_spline.y[ipsi]
                for m in 0:(mpert-1)
                    sb[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 1)
                    tb[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 2)
                    xb[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 3)
                    y1b[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 4)
                    y2b[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 5)
                    z1b[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 6)
                    z2b[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 7)
                    z3b[mpert-m] = UT.get_complex_coeff(fc, ipsi, m, 8)
                end
                for k in 1:(mpert-1)
                    sb[k+mpert] = conj(sb[mpert-k])
                    tb[k+mpert] = conj(tb[mpert-k])
                    xb[k+mpert] = conj(xb[mpert-k])
                    y1b[k+mpert] = conj(y1b[mpert-k])
                    y2b[k+mpert] = conj(y2b[mpert-k])
                    z1b[k+mpert] = conj(z1b[mpert-k])
                    z2b[k+mpert] = conj(z2b[mpert-k])
                    z3b[k+mpert] = conj(z3b[mpert-k])
                end
                for n in nlow:nhigh
                    boff = (n - nlow) * mpert^2
                    for m1 in mlow:mhigh
                        ipert = m1 - mlow + 1
                        for dm in (1-ipert):(mpert-ipert)
                            m2 = m1 + dm
                            jpert = ipert + dm
                            dmidx = dm + mpert
                            iflat = boff + ipert + (jpert - 1) * mpert
                            sf[ipsi, iflat] = sb[dmidx]
                            tf[ipsi, iflat] = tb[dmidx]
                            xf[ipsi, iflat] = xb[dmidx]
                            yf[ipsi, iflat] = y1b[dmidx] + im * (m2 - n * q) * y2b[dmidx]
                            zf[ipsi, iflat] = z1b[dmidx] + im * (m2 * z2b[dmidx] + n * z3b[dmidx])
                        end
                    end
                end
            end
            opts = (; extrap=ExtendExtrap())
            return (;
                smats=cubic_interp(metric_.xs, Series(sf); opts...),
                tmats=cubic_interp(metric_.xs, Series(tf); opts...),
                xmats=cubic_interp(metric_.xs, Series(xf); opts...),
                ymats=cubic_interp(metric_.xs, Series(yf); opts...),
                zmats=cubic_interp(metric_.xs, Series(zf); opts...))
        end

        test_psis = vcat(
            [metric.xs[1], metric.xs[mpsi÷2], metric.xs[end]],
            collect(range(0.013, 0.987; length=17)),
            [0.0, 1.002])  # includes both interior off-knot points and ExtendExtrap bounds

        for (nlo, nhi) in ((1, 1), (1, 2), (1, 3))
            intr = make_intr(nlo, nhi)
            npert = nhi - nlo + 1
            band = FFS.build_kinetic_metric_matrices(equil, intr, metric)
            dense = dense_kinetic_metric_oracle(equil, intr, metric)

            out_buf = Vector{ComplexF64}(undef, mpert^2 * npert)
            b1 = Vector{ComplexF64}(undef, mpert)
            b3 = Vector{ComplexF64}(undef, 3 * mpert)
            for name in (:smats, :tmats, :xmats, :ymats, :zmats)
                itp = band[name]
                ref = dense[name]
                @test itp isa FFS.KineticMetricBandInterp
                hint = Ref(1)
                bhint = Ref(1)
                bbuf = name in (:smats, :tmats, :xmats) ? b1 : b3
                max_rel = 0.0
                for psi in test_psis
                    v_ref = ref(psi)
                    v_alloc = itp(psi)
                    itp(out_buf, psi; hint=hint, buf=bbuf)
                    @test out_buf == v_alloc
                    rel = KF.norm(v_alloc - v_ref) / max(KF.norm(v_ref), 1e-30)
                    max_rel = max(max_rel, rel)
                    for k in 1:npert
                        blk = FFS.kinetic_metric_block(itp, psi, mpert, k; hint=bhint)
                        blk_ref = reshape(v_ref[((k-1)*mpert^2+1):(k*mpert^2)], mpert, mpert)
                        @test KF.norm(blk - blk_ref) / max(KF.norm(blk_ref), 1e-30) < 1e-14
                    end
                end
                @test max_rel < 1e-14
            end

            # Boundary/contract validation guards
            @test_throws DimensionMismatch band.smats(Vector{ComplexF64}(undef, mpert^2 * npert - 1), 0.3)
            @test_throws DimensionMismatch band.ymats(out_buf, 0.3; buf=b1)
            @test_throws DimensionMismatch FFS.kinetic_metric_block(band.smats, 0.3, mpert + 1, 1)
            @test_throws BoundsError FFS.kinetic_metric_block(band.smats, 0.3, mpert, 0)
            @test_throws BoundsError FFS.kinetic_metric_block(band.smats, 0.3, mpert, npert + 1)

            if npert == 3
                @test Base.summarysize(band) < 0.15 * Base.summarysize(dense)
            end
        end
    end

    # =========================================================================
    # G-4.2: Passing-orbit invariant cache (0 ULP) & batched bounce_harmonics
    # =========================================================================
    @testset "G-4.2 passing-orbit cache and batched bounce_harmonics" begin
        xs = collect(range(0.0, 1.0; length=65))
        B = @. 1.0 + 0.3 * cos(2pi * xs) + 0.05 * sin(4pi * xs)
        B[end] = B[1]
        dBdth = @. -0.3 * 2pi * sin(2pi * xs) + 0.05 * 4pi * cos(4pi * xs)
        dBdth[end] = dBdth[1]
        tspl = cubic_interp(xs, Series(hcat(B, 0.1 .* B, dBdth, 1.0 .+ 0.15 .* B, 0.05 .* B)); bc=PeriodicBC())
        B_vpar = cubic_interp(xs, B; bc=PeriodicBC())
        bo = 1.0
        bmax, bmin, theta_bmax = maximum(B), minimum(B), xs[argmax(B)]
        n_mode, q_val, chi1, ro = 1, 2.37, 1.2, 1.7
        mass, chrg, T_s = 3.3e-27, 1.6e-19, 1.6e-16

        @testset "parallel velocity uses the same spline as the bounce points" begin
            # Wrapping the scalar spline prevents shortcuts based on matching knots.
            field = KF._surface_b_field(B_vpar)
            for matrices in (false, true)
                orbit(bv) = KF.compute_bounce_geometry(
                    0.5, n_mode, q_val, bo, bmax, bmin, theta_bmax,
                    tspl, bv, [-1, 0, 1], chi1, ro, ones(ComplexF64, 3), zeros(ComplexF64, 3),
                    1.0, 1.0, mass, chrg, T_s, "fgar";
                    nlmda=32, ntheta=48, do_matrices=matrices, surface_field=field)
                geom = orbit(B_vpar)
                ref = orbit(θ -> B_vpar(θ))
                @test geom.total_wb == ref.total_wb
                @test geom.wd == ref.wd
                @test geom.fsi_wb == ref.fsi_wb
            end
        end

        # (a) Passing-orbit cache matches direct _bounce_samples! bit-for-bit (0.0 ULP)
        # across both scalar/matrix paths, contiguous & non-contiguous mfac, and distinct B_vpar.
        B_alt = @. 1.0 + 0.28 * cos(2pi * xs)
        B_alt[end] = B_alt[1]
        B_vpar_alt = cubic_interp(xs, B_alt; bc=PeriodicBC())
        for (mfac, use_alt_bvpar) in ((collect(-4:4), false), ([-5, -2, 0, 1, 4], false), (collect(-2:2), true))
            mp = length(mfac)
            dbob = ComplexF64[0.1 * k + 0.05im * (-1)^k for k in 1:mp]
            divx = ComplexF64[0.03 * (-1)^k - 0.04im * k for k in 1:mp]
            bv = use_alt_bvpar ? B_vpar_alt : B_vpar
            bmax_c = use_alt_bvpar ? maximum(B_alt) : bmax
            bmin_c = use_alt_bvpar ? minimum(B_alt) : bmin
            for do_mat in (false, true)
                geom = KF.compute_bounce_geometry(
                    0.5, n_mode, q_val, bo, bmax_c, bmin_c, theta_bmax,
                    tspl, bv, mfac, chi1, ro, dbob, divx, 1.3, 0.9,
                    mass, chrg, T_s, "fgar"; nlmda=32, ntheta=48, do_matrices=do_mat)
                scr_ref = KF.BounceScratch(48, mp; do_matrices=do_mat)
                pts_ref = Vector{Float64}(undef, 48)
                wts_ref = Vector{Float64}(undef, 48)
                KF._fill_powspace!(pts_ref, wts_ref, theta_bmax, theta_bmax + 1.0, 2, "both")
                bhat = sqrt(2 * T_s / mass) / ro
                dhat = (T_s / chrg) / (bo * ro^2)
                n_passing = 0
                for ilmda in 1:geom.nlmda
                    geom.sigma[ilmda] == 1 || continue
                    n_passing += 1
                    fsi_ref = zeros(Float64, 48)
                    jv_ref = zeros(ComplexF64, 48)
                    wmu_ref = do_mat ? zeros(ComplexF64, mp, 48) : nothing
                    wen_ref = do_mat ? zeros(ComplexF64, mp, 48) : nothing
                    twb, twd = KF._bounce_samples!(fsi_ref, jv_ref, wmu_ref, wen_ref,
                        pts_ref, wts_ref, geom.lambda[ilmda], n_mode, q_val, bo,
                        tspl, bv, chi1, mfac, dbob, divx, 1.3, do_mat, mp, scr_ref)
                    @test geom.fsi_wb[:, ilmda] == fsi_ref
                    @test geom.jvtheta[:, ilmda] == jv_ref
                    @test geom.total_wb[ilmda] == twb
                    wbbar_ref = ro * KF.twopi / twb
                    wdbar_ref = ro * bo * 0.9 * wbbar_ref * 2 * twd
                    @test geom.wbbar[ilmda] == wbbar_ref
                    @test geom.wdbar[ilmda] == wdbar_ref
                    @test geom.wb[ilmda] == wbbar_ref * bhat
                    @test geom.wd[ilmda] == wdbar_ref * dhat
                    if do_mat
                        @test geom.wmu_mt[:, :, ilmda] == wmu_ref
                        @test geom.wen_mt[:, :, ilmda] == wen_ref
                    end
                end
                @test n_passing == 16
            end
        end

        # (b) Batched bounce_harmonics matches single-harmonic bounce_harmonic to < 1e-13
        # up to nl = 16 (including stride-12 re-anchoring), with exact trapped ±ℓ symmetry.
        mfac = collect(-2:2)
        dbob = ComplexF64[0.1, 0.2im, 0.5, -0.3im, 0.05]
        divx = ComplexF64[0.02, -0.1, 0.3im, 0.1, 0.04]
        geom_s = KF.compute_bounce_geometry(
            0.5, n_mode, q_val, bo, bmax, bmin, theta_bmax,
            tspl, B_vpar, mfac, chi1, ro, dbob, divx, 1.0, 1.0,
            mass, chrg, T_s, "fgar"; nlmda=32, ntheta=48, do_matrices=false)
        @test_throws ArgumentError KF.bounce_harmonics(geom_s, -1, n_mode, q_val, ro, 5)
        trapped_idx = findall(==(0), geom_s.sigma)
        @test !isempty(trapped_idx)
        for nl in (0, 1, 6, 12, 16)
            batched = KF.bounce_harmonics(geom_s, nl, n_mode, q_val, ro, 5)
            @test length(batched) == 2 * nl + 1
            for l in -nl:nl
                ref = KF.bounce_harmonic(geom_s, l, n_mode, q_val, ro, 5)
                got = batched[l+nl+1]
                @test got.wb === geom_s.wb && got.wd === geom_s.wd
                @test KF.norm(got.dJdJ - ref.dJdJ) / max(KF.norm(ref.dJdJ), 1e-30) < 1e-13
            end
            for k in 1:nl
                @test batched[nl+1+k].dJdJ[trapped_idx] == batched[nl+1-k].dJdJ[trapped_idx]
            end
        end

        # Matrix path batched bounce_harmonics parity & trapped ±ℓ symmetry
        I5 = ComplexF64[i == j ? 1.0 + 0.05im * (i - j) : 0.02 * (i + j) + 0.01im * (i - j) for i in 1:5, j in 1:5]
        geom_m = KF.compute_bounce_geometry(
            0.5, n_mode, q_val, bo, bmax, bmin, theta_bmax,
            tspl, B_vpar, mfac, chi1, ro, dbob, divx, 1.0, 1.0,
            mass, chrg, T_s, "fwmm"; nlmda=16, ntheta=48, do_matrices=true)
        trapped_m = findall(==(0), geom_m.sigma)
        for nl in (0, 2, 12)
            batched_m = KF.bounce_harmonics(geom_m, nl, n_mode, q_val, ro, 5;
                smat=I5, tmat=0.5 * I5, xmat=1.1 * I5, ymat=0.2 * I5, zmat=0.1 * I5)
            for l in -nl:nl
                ref = KF.bounce_harmonic(geom_m, l, n_mode, q_val, ro, 5;
                    smat=I5, tmat=0.5 * I5, xmat=1.1 * I5, ymat=0.2 * I5, zmat=0.1 * I5)
                got = batched_m[l+nl+1]
                @test KF.norm(got.dJdJ - ref.dJdJ) / max(KF.norm(ref.dJdJ), 1e-30) < 1e-13
                @test KF.norm(got.wmats_vs_lambda - ref.wmats_vs_lambda) / max(KF.norm(ref.wmats_vs_lambda), 1e-30) < 1e-13
            end
            for k in 1:nl
                @test batched_m[nl+1+k].wmats_vs_lambda[trapped_m, :] ==
                      batched_m[nl+1-k].wmats_vs_lambda[trapped_m, :]
            end
        end
    end

    # =========================================================================
    # G-4.4: Species-invariant CalculatedKineticMatrices & hoisted _jbb_deweight!
    # =========================================================================
    @testset "G-4.4 species-invariant CKM and _jbb_deweight! parity" begin
        E = GeneralizedPerturbedEquilibrium.Equilibrium
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        UT = GeneralizedPerturbedEquilibrium.Utilities
        eq_config = E.EquilibriumConfig(; eq_type="sol", jac_type="pest",
            grid_type="core_edge_packed", psilow=1e-4, psihigh=0.9995, mpsi=16, mtheta=64, flux_surface_rtol=1e-7)
        equil = E.PlasmaEquilibrium(eq_config, E.SolovevConfig())

        # (a) Hoisted inv_jbb _jbb_deweight! matches the 7-arg (psi, equil) overload to < 1e-14.
        mth = length(equil.rzphi_ys) - 1
        ft = UT.FourierTransforms.FourierTransform(mth, 7, -3)
        modes = ComplexF64[0.1 * k + 0.03im * (-1)^k for k in 1:7]
        out_ref = zeros(ComplexF64, 7)
        out_new = zeros(ComplexF64, 7)
        tbuf = Vector{ComplexF64}(undef, mth)
        psi_test = 0.42
        KF._jbb_deweight!(out_ref, modes, ft, psi_test, equil, mth, tbuf)
        inv_jbb = [1.0 / (equil.rzphi_jac((psi_test, (j - 1) / mth)) * equil.eqfun_B((psi_test, (j - 1) / mth))^2) for j in 1:mth]
        KF._jbb_deweight!(out_new, modes, ft, inv_jbb, tbuf)
        @test KF.norm(out_new - out_ref) / max(KF.norm(out_ref), 1e-30) < 1e-14

        # (b) Multi-species CKM matches the sum of independent single-species CKM calls,
        # zeros psi > 1, and handles empty species.
        psi_k = collect(range(0.0, 1.0; length=21))
        kdata = E.KineticProfileData(;
            psi=psi_k,
            n_i=@.(5.0e19 * (1.0 - 0.5 * psi_k)),
            n_e=@.(5.5e19 * (1.0 - 0.5 * psi_k)),
            T_i=@.(2.0e3 * (1.0 - 0.5 * psi_k)),
            T_e=@.(2.5e3 * (1.0 - 0.5 * psi_k)),
            omega_E=@.(2.0e4 * (1.0 - 0.4 * psi_k)))
        kprof = E.kinetic_profile_splines(kdata; zi=1, zimp=6, mi=2, mimp=12, chi1=2π * equil.psio)
        sp_ion = E.ResolvedNTVSpecies(1, 2, false, "D", kprof)
        sp_ele = E.ResolvedNTVSpecies(-1, 0, true, "e", kprof)

        ctrl_ffs = FFS.ForceFreeStatesControl(; nn_low=1, nn_high=2, qlow=1.02, qhigh=1e3, singfac_min=1e-4, truncate_at_rational_offset=false)
        intr = FFS.ForceFreeStatesInternal()
        intr.nlow, intr.nhigh, intr.npert = 1, 2, 2
        FFS.sing_lim!(intr, ctrl_ffs, equil)
        intr.mlow, intr.mhigh = -2, 3
        intr.mpert = 6
        intr.numpert_total = intr.mpert * intr.npert
        metric = FFS.make_metric(equil, intr.mpert)
        kf_ctrl = KF.KineticForcesControl(; bounce_harmonic_max=1, rtol_pitch=1e-2, axis_validity_suppression=false)
        psis_eval = [0.25, 0.65, 1.05]

        kw_both, kt_both = KF.compute_calculated_kinetic_matrices(
            ctrl_ffs, equil, intr, metric, nothing;
            kf_ctrl, kinetic_profiles=kprof, species=[sp_ion, sp_ele], psis=psis_eval)
        kw_i, kt_i = KF.compute_calculated_kinetic_matrices(
            ctrl_ffs, equil, intr, metric, nothing;
            kf_ctrl, kinetic_profiles=kprof, species=[sp_ion], psis=psis_eval)
        kw_e, kt_e = KF.compute_calculated_kinetic_matrices(
            ctrl_ffs, equil, intr, metric, nothing;
            kf_ctrl, kinetic_profiles=kprof, species=[sp_ele], psis=psis_eval)

        @test KF.norm(kw_both - (kw_i + kw_e)) / max(KF.norm(kw_i + kw_e), 1e-30) < 1e-12
        @test KF.norm(kt_both - (kt_i + kt_e)) / max(KF.norm(kt_i + kt_e), 1e-30) < 1e-12
        @test all(iszero, view(kw_both, 3, :, :))
        @test all(iszero, view(kt_both, 3, :, :))

        kw_empty, kt_empty = KF.compute_calculated_kinetic_matrices(
            ctrl_ffs, equil, intr, metric, nothing;
            kf_ctrl, kinetic_profiles=kprof, species=E.ResolvedNTVSpecies[], psis=psis_eval)
        @test all(iszero, kw_empty) && all(iszero, kt_empty)
    end

    @testset "Pitch spline lookup, scalar fast path, and scratch pools" begin
        # _SharedHarmonicFbnce & _eval_fbnce_scalar match direct CubicSeriesInterpolant evaluation.
        lam_grid = sort(vcat(collect(range(0.0, 0.72; length=17)), collect(range(0.73, 1.15; length=19))))
        wb_col = @. 2.5e4 * (1.0 + 0.1 * lam_grid)
        wd_col = @. 1.2e4 * (0.5 - 0.3 * lam_grid)
        djdj_cols = [sin((j - 3) * 0.4 + 2.1 * lam_grid[i]) + 0.2 * cos(lam_grid[i]) for i in eachindex(lam_grid), j in 3:7]
        fb_mat = hcat(wb_col, wd_col, djdj_cols)
        fb_shared = cubic_interp(lam_grid, Series(fb_mat); bc=CubicFit())
        bhat = 1.35
        dhat = 0.85
        fb_l0 = KF._SharedHarmonicFbnce(fb_shared, 5, bhat, dhat)
        lmin, lmax = KF._fbnce_lambda_bounds(fb_l0)
        @test lmin == first(lam_grid) && lmax == last(lam_grid)
        hint_s = Ref(1)
        hint_r = Ref(1)
        fbuf = Vector{ComplexF64}(undef, 3)
        for lam in range(lmin, lmax; length=25)
            wb_s, wd_s, fl_s = KF._eval_fbnce_scalar(fb_l0, fbuf, lam, hint_s)
            vref = fb_shared(lam; hint=hint_r)
            @test isapprox(wb_s, bhat * vref[1]; rtol=1e-15, atol=0.0)
            @test isapprox(wd_s, dhat * vref[2]; rtol=1e-15, atol=0.0)
            @test isapprox(fl_s, ComplexF64(vref[5], 0.0); rtol=1e-15, atol=0.0)
        end
        # Custom callable fbnce fallback in _eval_fbnce_scalar.
        custom_fb = (out, lam; hint=nothing) -> (out[1] = 10.0; out[2] = -2.0; out[3] = 3.0 + 0.5im; out)
        @test KF._eval_fbnce_scalar(custom_fb, fbuf, 0.5, Ref(1)) == (10.0, -2.0, 3.0 + 0.5im)

        # Scalar-path nqty==1 matches vector-path kernel and pools pitch scratch cleanly.
        fb_1 = cubic_interp(lam_grid, Series(hcat(wb_col, wd_col, djdj_cols[:, 3])); bc=CubicFit())
        fb_2 = cubic_interp(lam_grid, Series(hcat(wb_col, wd_col, djdj_cols[:, 3], djdj_cols[:, 4])); bc=CubicFit())
        KF._reset_pitch_caches!()
        @test isempty(KF._PITCH_SCALAR_SCRATCH_POOL) && isempty(KF._PITCH_VECTOR_SCRATCH_POOL)
        @test KF._PITCH_SCRATCH_HITS[] == 0
        for _ in 1:5
            res_s = KF.integrate_pitch_gar_quadgk(1e3, 2e3, 5e4, 1e3, 0.725, 0.3, 2.0,
                fb_1, [1.0], 1, 0, 1, 1.0, 1.0, 0.5, "fgar"; pitch_atol=1e-6, pitch_rtol=1e-4)
            res_v = KF.integrate_pitch_gar_quadgk(1e3, 2e3, 5e4, 1e3, 0.725, 0.3, 2.0,
                fb_2, [1.0, 1.0], 2, 0, 1, 1.0, 1.0, 0.5, "fgar"; pitch_atol=1e-6, pitch_rtol=1e-4)
            @test length(res_s) == 1
            @test isapprox(res_s[1], res_v[1]; rtol=1e-12)
        end
        @test KF._PITCH_SCRATCH_HITS[] > 0
        @test length(KF._PITCH_SCALAR_SCRATCH_POOL) == 1
        @test length(KF._PITCH_VECTOR_SCRATCH_POOL[(4, 2)]) == 1

        # Oversized scratch buffer must be rejected on checkin rather than retained in pools.
        KF._reset_pitch_caches!()
        big_p = KF._PitchScalarScratch()
        resize!(big_p.esegbuf, KF._PITCH_SCRATCH_MAX_SEGS + 1)
        KF._checkin_pitch_scalar_scratch!(big_p)
        @test isempty(KF._PITCH_SCALAR_SCRATCH_POOL)
        KF._reset_pitch_caches!()
        @test isempty(KF._PITCH_SCALAR_SCRATCH_POOL) && isempty(KF._PITCH_VECTOR_SCRATCH_POOL)
        @test KF._PITCH_SCRATCH_HITS[] == 0
    end

    # =========================================================================
    # Clenshaw Fourier, direct 4-ch tspl, shared fbnce, and pooled scratch
    # =========================================================================
    @testset "Clenshaw Fourier, direct 4-ch tspl, shared fbnce, and pooled scratch" begin
        E = GeneralizedPerturbedEquilibrium.Equilibrium

        # Direct 4-ch uniform periodic tspl (Vector and Range) matches FastInterpolations bit-for-bit,
        # and falls back cleanly on non-uniform grids, non-periodic BCs, and custom callbacks.
        xs_vec = collect(range(0.0, 1.0; length=65))
        xs_rng = range(0.0, 1.0; length=65)
        B = @. 1.0 + 0.3 * cos(2pi * xs_vec) + 0.05 * sin(4pi * xs_vec)
        dBdpsi = @. 0.1 * B + 0.02 * sin(2pi * xs_vec)
        dBdth = @. -0.3 * 2pi * sin(2pi * xs_vec) + 0.05 * 4pi * cos(4pi * xs_vec)
        jac = @. 1.2 + 0.15 * cos(2pi * xs_vec)
        djdpsi = @. 0.04 * jac - 0.01 * cos(4pi * xs_vec)
        mat5 = hcat(B, dBdpsi, dBdth, jac, djdpsi)
        mat5[end, :] .= mat5[1, :]
        tspl_vec = cubic_interp(xs_vec, Series(mat5); bc=PeriodicBC())
        tspl_rng = cubic_interp(xs_rng, Series(mat5); bc=PeriodicBC())
        scr = KF.BounceScratch(64, 5; do_matrices=false)
        KF._reset_tspl_4ch_hits!()
        tf_vec = KF._prepare_tspl_4ch!(scr, tspl_vec)
        tf_rng = KF._prepare_tspl_4ch!(scr, tspl_rng)
        @test tf_vec isa KF._Tspl4ChFastVec
        @test tf_rng isa KF._Tspl4ChFastRange
        @test KF._TSPL_4CH_HITS[] == 2
        out5 = zeros(Float64, 5)
        h5 = Ref(1)
        for th in (0.0, 1e-15, 0.123456, 0.5, 0.999999999999999, 1.0 - 1e-15)
            tspl_vec(out5, th; hint=h5)
            b1, db1, j1, dj1 = KF._eval_tspl_4ch(tf_vec, th)
            # `-Cgeneric` compiles FastInterpolations `muladd` without FMA while `_series_*`
            # explicitly calls `fma` (1-2 ULP difference on non-FMA targets).
            @test isapprox(b1, out5[1]; rtol=1e-15, atol=1e-15)
            @test isapprox(db1, out5[2]; rtol=1e-15, atol=1e-15)
            @test isapprox(j1, out5[4]; rtol=1e-15, atol=1e-15)
            @test isapprox(dj1, out5[5]; rtol=1e-15, atol=1e-15)
            b2, j2 = KF._eval_tspl_2ch(tf_vec, th)
            @test isapprox(b2, out5[1]; rtol=1e-15, atol=1e-15)
            @test isapprox(j2, out5[4]; rtol=1e-15, atol=1e-15)
            tspl_rng(out5, th; hint=h5)
            br, dbr, jr, djr = KF._eval_tspl_4ch(tf_rng, th)
            @test isapprox(br, out5[1]; rtol=1e-15, atol=1e-15)
            @test isapprox(dbr, out5[2]; rtol=1e-15, atol=1e-15)
            @test isapprox(jr, out5[4]; rtol=1e-15, atol=1e-15)
            @test isapprox(djr, out5[5]; rtol=1e-15, atol=1e-15)
        end
        @test all(isnan, KF._eval_tspl_4ch(tf_vec, NaN))
        @test all(isnan, KF._eval_tspl_4ch(tf_rng, Inf))

        # Zero-allocation cell lookup (via top-level typed helper to avoid Core.Box capture).
        @test _d9_check_locate_alloc(tf_vec, 0.123456) == 0
        @test _d9_check_locate_alloc(tf_rng, 0.123456) == 0

        # Guard fallbacks: non-uniform grid, non-periodic BC, and custom callable return nothing.
        xs_nonunif = @. xs_vec^1.4
        xs_nonunif[end] = 1.0
        tspl_nonunif = cubic_interp(xs_nonunif, Series(mat5); bc=PeriodicBC())
        tspl_cubicfit = cubic_interp(xs_vec, Series(mat5); bc=CubicFit())
        custom_tspl = (out, th) -> (out[1] = 1.0; out[2] = 0.2; out[3] = 0.0; out[4] = 1.1; out[5] = 0.05; out)
        @test KF._prepare_tspl_4ch!(scr, tspl_nonunif) === nothing
        @test KF._prepare_tspl_4ch!(scr, tspl_cubicfit) === nothing
        @test KF._prepare_tspl_4ch!(scr, custom_tspl) === nothing
        @test KF._eval_tspl_4ch_or_fallback(nothing, custom_tspl, zeros(5), 0.3, Ref(1)) == (1.0, 0.2, 1.1, 0.05)

        # Docstring bindings intact on BounceScratch, reset_caches!, and _bounce_samples_passing!
        @test haskey(Docs.meta(KF), Base.Docs.Binding(KF, :BounceScratch))
        @test haskey(Docs.meta(KF), Base.Docs.Binding(KF, :reset_caches!))
        @test haskey(Docs.meta(KF), Base.Docs.Binding(KF, :_bounce_samples_passing!))

        # Real-split Clenshaw Fourier (Standard mpert <= 48, Reinsch mpert > 48, single-mode,
        # empty, and non-contiguous mfac) matches direct cispi oracle to < 1e-13 including near θ = 0, 0.5, 1.
        ths = vcat(
            Float64[0.0, 1e-12, 1e-7, 1e-4, 0.25, 0.5-1e-7, 0.5, 0.5+1e-7, 0.75, 1.0-1e-7, 1.0-1e-12, 1.0],
            collect(range(0.0, 1.0; length=52))
        )
        nt = length(ths)
        for mp in (0, 1, 2, 35, 48, 49, 65, 129)
            mfac = mp == 0 ? Int[] : collect(-div(mp, 2):(mp-div(mp, 2)-1))
            db = ComplexF64[cos(0.7 * k) + im * sin(1.3 * k) for k in 1:mp]
            dv = ComplexF64[sin(0.9 * k) - im * cos(0.4 * k) for k in 1:mp]
            scr_c = KF.BounceScratch(nt, max(mp, 1); do_matrices=false)
            out_db = zeros(ComplexF64, nt)
            out_dv = zeros(ComplexF64, nt)
            KF._eval_fourier_batch!(out_db, out_dv, ths, 1, nt, mfac, db, dv, 1.25, true, mp, scr_c)
            if mp == 0
                @test all(iszero, out_db) && all(iszero, out_dv)
            else
                ref_db = [sum(db[k] * cispi(2.0 * mfac[k] * ths[i]) for k in 1:mp) for i in 1:nt]
                ref_dv = [sum(dv[k] * cispi(2.0 * mfac[k] * ths[i]) for k in 1:mp) * 1.25 for i in 1:nt]
                @test maximum(abs.(out_db .- ref_db)) / maximum(abs, ref_db) < 1e-13
                @test maximum(abs.(out_dv .- ref_dv)) / maximum(abs, ref_dv) < 1e-13
            end
        end
        mfac_nc = [-7, -2, 0, 3, 9]
        db_nc = ComplexF64[0.3+0.1im, -0.2+0.4im, 0.5, 0.1-0.3im, -0.4-0.2im]
        dv_nc = ComplexF64[-0.1+0.2im, 0.3, -0.2im, 0.4+0.1im, 0.05]
        out_db_nc = zeros(ComplexF64, nt)
        out_dv_nc = zeros(ComplexF64, nt)
        KF._eval_fourier_batch!(out_db_nc, out_dv_nc, ths, 1, nt, mfac_nc, db_nc, dv_nc, 0.8, false, length(mfac_nc), scr)
        ref_db_nc = [sum(db_nc[k] * cispi(2.0 * mfac_nc[k] * ths[i]) for k in eachindex(mfac_nc)) for i in 1:nt]
        ref_dv_nc = [sum(dv_nc[k] * cispi(2.0 * mfac_nc[k] * ths[i]) for k in eachindex(mfac_nc)) * 0.8 for i in 1:nt]
        @test maximum(abs.(out_db_nc .- ref_db_nc)) / maximum(abs, ref_db_nc) < 1e-14
        @test maximum(abs.(out_dv_nc .- ref_dv_nc)) / maximum(abs, ref_dv_nc) < 1e-14

        # Fused compute_bounce_harmonics_scalar, _EquilOrbitGeometry reuse, and _SharedHarmonicFbnce parity.
        B_vpar = cubic_interp(xs_vec, B; bc=PeriodicBC())
        mfac5 = collect(-2:2)
        db_a = ComplexF64[0.1, 0.2im, 0.5, -0.3im, 0.05]
        dv_a = ComplexF64[0.02, -0.1, 0.3im, 0.1, 0.04]
        db_b = ComplexF64[-0.2+0.1im, 0.15, -0.3+0.2im, 0.08im, 0.12]
        dv_b = ComplexF64[0.05, 0.07im, -0.04, 0.09-0.02im, -0.03]
        bo = 1.0
        mass = 3.3e-27
        chrg = 1.6e-19
        T_s = 1.6e-16
        ro = 1.7
        geom_ref = KF.compute_bounce_geometry(0.5, 1, 2.0, bo, maximum(B), minimum(B), xs_vec[argmax(B)],
            tspl_vec, B_vpar, mfac5, 1.0, ro, db_a, dv_a, 1.0, 1.0, mass, chrg, T_s, "fgar"; nlmda=32, ntheta=48)
        harms_ref = KF.bounce_harmonics(geom_ref, 4, 1, 2.0, ro, 5)
        res_a = KF.compute_bounce_harmonics_scalar(0.5, 1, 4, 2.0, bo, maximum(B), minimum(B), xs_vec[argmax(B)],
            tspl_vec, B_vpar, mfac5, 1.0, ro, db_a, dv_a, 1.0, 1.0, mass, chrg, T_s, "fgar";
            nlmda=32, ntheta=48, capture_orbit=true)
        @test res_a.captured_orbit isa KF._EquilOrbitGeometry
        for l in -4:4
            col = l + 5
            @test KF.norm(res_a.dJdJ_mat[:, col] - harms_ref[col].dJdJ) / max(KF.norm(harms_ref[col].dJdJ), 1e-30) < 1e-14
        end
        res_b_direct = KF.compute_bounce_harmonics_scalar(0.5, 1, 4, 2.0, bo, maximum(B), minimum(B), xs_vec[argmax(B)],
            tspl_vec, B_vpar, mfac5, 1.0, ro, db_b, dv_b, 1.0, 1.0, mass, chrg, T_s, "fgar"; nlmda=32, ntheta=48)
        res_b_orbit = KF.compute_bounce_harmonics_scalar(0.5, 1, 4, 2.0, bo, maximum(B), minimum(B), xs_vec[argmax(B)],
            tspl_vec, B_vpar, mfac5, 1.0, ro, db_b, dv_b, 1.0, 1.0, mass, chrg, T_s, "fgar";
            nlmda=32, ntheta=48, orbit_geom=res_a.captured_orbit)
        @test res_b_orbit.dJdJ_mat == res_b_direct.dJdJ_mat
        @test res_b_orbit.wbbar == res_b_direct.wbbar
        @test res_b_orbit.wdbar == res_b_direct.wdbar

        # Shared [wbbar, wdbar, dJdJ(-nl:nl)] spline matches per-harmonic cubic_interp + pitch quadrature.
        fb_shared, norm_shared = KF._build_shared_scalar_fbnce(res_a.lambda, res_a.wbbar, res_a.wdbar, res_a.dJdJ_mat, 4)
        bhat = sqrt(2 * T_s / mass) / ro
        dhat = (T_s / chrg) / (bo * ro^2)
        fb_l0 = KF._SharedHarmonicFbnce(fb_shared, 7, bhat, dhat)
        lmin, lmax = KF._fbnce_lambda_bounds(fb_l0)
        @test lmin == first(res_a.lambda) && lmax == last(res_a.lambda)
        hint_s = Ref(1)
        hint_r = Ref(1)
        for lam in range(lmin, lmax; length=25)
            wb_s, wd_s, fl_s = KF._eval_fbnce_scalar(fb_l0, Vector{ComplexF64}(undef, 3), lam, hint_s)
            vref = fb_shared(lam; hint=hint_r)
            @test isapprox(wb_s, bhat * vref[1]; rtol=1e-15, atol=1e-15)
            @test isapprox(wd_s, dhat * vref[2]; rtol=1e-15, atol=1e-15)
            @test isapprox(fl_s, ComplexF64(vref[7], 0.0); rtol=1e-15, atol=1e-15)
        end
        # Custom callable fbnce fallback in _eval_fbnce_scalar.
        custom_fb = (out, lam; hint=nothing) -> (out[1] = 10.0; out[2] = -2.0; out[3] = 3.0 + 0.5im; out)
        @test KF._eval_fbnce_scalar(custom_fb, Vector{ComplexF64}(undef, 3), 0.5, Ref(1)) == (10.0, -2.0, 3.0 + 0.5im)

        # Pooled scratch activation, oversized-buffer rejection, reset_caches!, and 10-iteration zero-leak check.
        eq_config = E.EquilibriumConfig(; eq_type="sol", jac_type="pest",
            grid_type="core_edge_packed", psilow=1e-4, psihigh=0.9995, mpsi=16, mtheta=64, flux_surface_rtol=1e-7)
        equil = E.PlasmaEquilibrium(eq_config, E.SolovevConfig())
        psi_k = collect(range(0.0, 1.0; length=21))
        kdata = E.KineticProfileData(;
            psi=psi_k,
            n_i=@.(5.0e19 * (1.0 - 0.5 * psi_k)),
            n_e=@.(5.5e19 * (1.0 - 0.5 * psi_k)),
            T_i=@.(2.0e3 * (1.0 - 0.5 * psi_k)),
            T_e=@.(2.5e3 * (1.0 - 0.5 * psi_k)),
            omega_E=@.(2.0e4 * (1.0 - 0.4 * psi_k)))
        kprof = E.kinetic_profile_splines(kdata; zi=1, zimp=6, mi=2, mimp=12, chi1=2π * equil.psio)
        kf_intr = KF.KineticForcesInternal(equil; verbose=false)
        kf_intr.mlow, kf_intr.mhigh, kf_intr.mpert = -2, 2, 5
        kf_intr.nlow, kf_intr.nhigh, kf_intr.npert, kf_intr.numpert_total = 1, 1, 1, 5
        kf_intr.mfac = collect(-2:2)
        kf_intr.psilow, kf_intr.psilim = 0.05, 0.95
        kf_intr.sing_psis = Float64[]
        psi_p = collect(range(0.0, 1.0; length=17))
        db_mat = [ComplexF64(0.05 * (1 + k) * (0.2 + p), 0.01 * k) for p in psi_p, k in 1:5]
        dv_mat = [ComplexF64(0.02 * (0.3 + p), -0.01 * k) for p in psi_p, k in 1:5]
        kf_intr.dbob_m = cubic_interp(psi_p, Series(db_mat); extrap=ExtendExtrap())
        kf_intr.divx_m = cubic_interp(psi_p, Series(dv_mat); extrap=ExtendExtrap())
        kf_ctrl = KF.KineticForcesControl(; bounce_harmonic_max=2, rtol_psi=1e-1, rtol_pitch=1e-2, axis_validity_suppression=false)

        KF.reset_caches!()
        @test isempty(KF._QUAD_WEIGHTS)
        @test isempty(KF._POWSPACE_TEMPLATE_CACHE)
        @test isempty(KF._BOUNCE_SCRATCH_POOL)
        @test isempty(KF._PITCH_SCALAR_SCRATCH_POOL)
        @test isempty(KF._PITCH_VECTOR_SCRATCH_POOL)
        @test KF._BOUNCE_SCRATCH_HITS[] == 0 && KF._TSPL_4CH_HITS[] == 0 && KF._PITCH_SCRATCH_HITS[] == 0

        pool_snap = Tuple{Int,Int,Int,Int}[]
        for _ in 1:10
            st = KF.KineticForcesState()
            KF.compute_torque_all_methods!(st, kf_intr, kf_ctrl, equil, kprof; z=1, m=2)
            push!(
                pool_snap,
                (
                    length(KF._BOUNCE_SCRATCH_POOL),
                    sum(length, values(KF._BOUNCE_SCRATCH_POOL); init=0),
                    length(KF._PITCH_SCALAR_SCRATCH_POOL),
                    sum(length, values(KF._PITCH_VECTOR_SCRATCH_POOL); init=0)
                )
            )
        end
        @test KF._BOUNCE_SCRATCH_HITS[] > 0
        @test KF._TSPL_4CH_HITS[] > 0
        @test KF._PITCH_SCRATCH_HITS[] > 0
        @test all(s -> s[1] == pool_snap[1][1] && s[2] <= max(8, 2 * Threads.nthreads()) &&
                           s[3] <= max(8, 2 * Threads.nthreads()) && s[4] == 0, pool_snap)
        @test pool_snap[end][1] == pool_snap[2][1] && pool_snap[end][4] == 0

        # Oversized bounce scratch buffers (tspl_y4 and fsi_wb_mat) must be rejected on checkin.
        KF.reset_caches!()
        big_b = KF.BounceScratch(16, 2; do_matrices=false)
        big_b.tspl_y4 = Matrix{Float64}(undef, 4, KF._BOUNCE_SCRATCH_MAX_TSPL_PTS + 1)
        KF._checkin_bounce_scratch!(16, 2, false, big_b)
        @test isempty(KF._BOUNCE_SCRATCH_POOL)
        big_m = KF.BounceScratch(16, 2; do_matrices=false)
        big_m.fsi_wb_mat = Matrix{Float64}(undef, 16, KF._BOUNCE_SCRATCH_MAX_NLMDA + 1)
        KF._checkin_bounce_scratch!(16, 2, false, big_m)
        @test isempty(KF._BOUNCE_SCRATCH_POOL)

        KF.reset_caches!()
        @test isempty(KF._QUAD_WEIGHTS) && isempty(KF._POWSPACE_TEMPLATE_CACHE)
        @test isempty(KF._BOUNCE_SCRATCH_POOL) && isempty(KF._PITCH_SCALAR_SCRATCH_POOL) && isempty(KF._PITCH_VECTOR_SCRATCH_POOL)
        @test KF._BOUNCE_SCRATCH_HITS[] == 0 && KF._TSPL_4CH_HITS[] == 0 && KF._PITCH_SCRATCH_HITS[] == 0
    end
end
