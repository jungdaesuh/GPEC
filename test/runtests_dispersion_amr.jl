const _HAS_DELAUNAY_TRI_AMR = Base.find_package("DelaunayTriangulation") !== nothing
if _HAS_DELAUNAY_TRI_AMR
    import DelaunayTriangulation
end

@testset "Dispersion AMR scan + triangulation extraction" begin
    using GeneralizedPerturbedEquilibrium.InnerLayer
    using GeneralizedPerturbedEquilibrium.InnerLayer: InnerLayerModel, solve_inner
    using GeneralizedPerturbedEquilibrium.Tearing.Dispersion
    using StaticArrays
    using Random: Xoshiro, randperm

    @testset "amr_scan: basic structure and hash-caching" begin
        eval_count = Threads.Atomic{Int}(0)
        function counting_f(Q)
            Threads.atomic_add!(eval_count, 1)
            return ComplexF64(Q)^2 - 1
        end

        # Small 2×2 initial grid → 9 unique corners
        amr = amr_scan(counting_f, (-1.0, 1.0), (-1.0, 1.0);
            nre0=2, nim0=2, passes=0)
        @test amr isa AMRResult
        @test length(amr.cells) == 4       # 2×2 cells
        # Dedup: 9 unique corners (3×3)
        @test length(amr.Q) == 9
        @test length(amr.Δ) == 9
        @test eval_count[] == 9            # exactly one call per unique Q
    end

    @testset "amr_scan: refinement concentrates cells near zero crossings" begin
        f(Q) = ComplexF64(Q) - (0.3 + 0.4im)       # single zero
        amr0 = amr_scan(f, (-1.0, 1.0), (-1.0, 1.0); nre0=4, nim0=4, passes=0)
        amr3 = amr_scan(f, (-1.0, 1.0), (-1.0, 1.0); nre0=4, nim0=4, passes=3)
        @test length(amr3.cells) > length(amr0.cells)
        @test length(amr3.Q) > length(amr0.Q)
        # A 4×4 coarse grid is 16 cells; adding 3 refinement passes must
        # leave the total bounded by exponential growth of only the cells
        # bracketing the root (roughly linear in the path length).
        @test length(amr3.cells) < 1000    # not exponential in passes
    end

    @testset "amr_scan: argument validation" begin
        @test_throws ArgumentError amr_scan(identity, (0.0, 1.0), (0.0, 1.0);
            nre0=0, nim0=2, passes=1)
        @test_throws ArgumentError amr_scan(identity, (0.0, 1.0), (0.0, 1.0);
            nre0=2, nim0=0, passes=1)
        @test_throws ArgumentError amr_scan(identity, (0.0, 1.0), (0.0, 1.0);
            nre0=2, nim0=2, passes=-1)
    end

    @testset "amr_scan: max_cells safety cap fires" begin
        # A pathological f that forces every cell to subdivide every pass
        f(Q) = 0.0 + 0.0im        # identically zero → every cell crosses
        @test_throws ErrorException amr_scan(f, (-1.0, 1.0), (-1.0, 1.0);
            nre0=4, nim0=4, passes=10,
            max_cells=100)
    end

    @testset "find_growth_rates(AMR): single isolated root" begin
        Q_root = 0.42 + 0.27im
        f(Q) = ComplexF64(Q) - Q_root
        amr = amr_scan(f, (-1.0, 1.5), (-0.5, 1.0);
            nre0=8, nim0=6, passes=4)
        result = find_growth_rates(amr, 1.0)
        @test result isa GrowthRateResult
        @test abs(result.Q_root - Q_root) < 1e-3     # AMR-resolution limited
        @test isempty(result.poles)
        @test length(result.valid_roots) == 1
    end

    @testset "find_growth_rates(AMR): extraction does not draw from the global RNG" begin
        # The AMR grid's cocircular points make the Delaunay triangulation non-unique, so the
        # insertion order picks the diagonals and hence the contours; it must not come from the
        # global RNG, which is seeded from entropy at startup.
        using Random
        amr = amr_scan(Q -> ComplexF64(Q) - (0.42 + 0.27im), (-1.0, 1.5), (-0.5, 1.0); nre0=8, nim0=6, passes=2)
        Random.seed!(7)
        find_growth_rates(amr, 1.0)
        after = rand()
        Random.seed!(7)
        @test after == rand()
    end

    @testset "find_growth_rates(AMR): higher-γ root selected" begin
        Q1 = 0.3 + 0.5im      # higher γ
        Q2 = -0.4 + 0.1im
        f(Q) = (ComplexF64(Q) - Q1) * (ComplexF64(Q) - Q2)
        amr = amr_scan(f, (-1.0, 1.0), (-0.3, 0.8);
            nre0=10, nim0=8, passes=4)
        result = find_growth_rates(amr, 1.0)
        @test length(result.valid_roots) == 2
        @test abs(result.Q_root - Q1) < 1e-2
    end

    @testset "find_growth_rates(AMR): pole detection" begin
        Q_r = 0.4 + 0.2im
        Q_p = -0.5 + 0.6im
        f(Q) = (ComplexF64(Q) - Q_r) / (ComplexF64(Q) - Q_p)
        amr = amr_scan(f, (-1.5, 1.5), (-0.5, 1.5);
            nre0=10, nim0=8, passes=5)
        result = find_growth_rates(amr, 1.0; pole_threshold=10.0)
        @test length(result.poles) >= 1
        @test any(p -> abs(p - Q_p) < 0.05, result.poles)
        @test abs(result.Q_root - Q_r) < 1e-3
    end

    @testset "find_growth_rates(AMR): tauk normalization" begin
        Q_root = 1.0 + 2.0im
        f(Q) = ComplexF64(Q) - Q_root
        amr = amr_scan(f, (-2.0, 3.0), (-1.0, 4.0);
            nre0=8, nim0=8, passes=4)
        tauk = 5e-5
        result = find_growth_rates(amr, tauk)
        @test result.omega ≈ real(result.Q_root) / tauk
        @test result.gamma ≈ imag(result.Q_root) / tauk
    end

    @testset "find_growth_rates(AMR): argument validation" begin
        # Too few points to triangulate
        GRE = GeneralizedPerturbedEquilibrium.Tearing.Dispersion
        @test_throws ArgumentError GRE._extract_growth_rates_amr(
            ComplexF64[0.0+0im, 1.0+0im], ComplexF64[1.0+0im, 2.0+0im], 1.0;
            re_target=0.0, im_target=0.0, pole_threshold=10.0,
            filter_above_poles=true, filter_outside_re=true)
        # Length mismatch
        @test_throws ArgumentError GRE._extract_growth_rates_amr(
            ComplexF64[0.0+0im, 1.0+0im, 1.0+1im],
            ComplexF64[1.0+0im, 2.0+0im], 1.0;
            re_target=0.0, im_target=0.0, pole_threshold=10.0,
            filter_above_poles=true, filter_outside_re=true)
    end

    @testset "AMR vs brute-force: same root to within AMR refinement precision" begin
        # Sanity: the AMR and brute-force paths should find the same root
        # (to roughly the AMR resolution — the AMR typically resolves
        # better per-evaluation than a uniform grid).
        Q_root = 0.5 + 0.3im
        f(Q) = ComplexF64(Q) - Q_root
        scan = brute_force_scan(f, (-1.0, 1.0), (-0.5, 1.0);
            nre=80, nim=60, threaded=false)
        amr = amr_scan(f, (-1.0, 1.0), (-0.5, 1.0);
            nre0=8, nim0=6, passes=4)
        r_grid = find_growth_rates(scan, 1.0)
        r_amr = find_growth_rates(amr, 1.0)
        @test abs(r_grid.Q_root - Q_root) < 1e-3
        @test abs(r_amr.Q_root - Q_root) < 1e-3
        @test abs(r_grid.Q_root - r_amr.Q_root) < 5e-3
    end

    @testset "API: SurfaceCoupling and MultiSurfaceCoupling through amr_scan" begin
        struct LinModel <: InnerLayerModel
            a::ComplexF64
            b::ComplexF64
        end
        GeneralizedPerturbedEquilibrium.InnerLayer.solve_inner(
            m::LinModel, params, Q::Number) =
            InnerLayerResponse(m.a + m.b * ComplexF64(Q), zero(ComplexF64))

        Q_pin = 0.7 - 0.3im
        sc = surface_coupling(LinModel(0.0im, 1.0 + 0im), nothing,
            Q_pin; scale=1.0, tauk=1.0)
        amr = amr_scan(sc, (-0.5, 1.5), (-1.0, 0.5);
            nre0=8, nim0=6, passes=4)
        r = find_growth_rates(amr, sc.tauk)
        @test abs(r.Q_root - Q_pin) < 1e-2

        # Multi-surface coupled scan through AMR
        Q_a, Q_b = 0.7 - 0.3im, -0.4 + 0.5im
        sc1 = surface_coupling(LinModel(0.0im, 1.0 + 0im), nothing,
            ComplexF64(0); scale=1.0, tauk=1.0)
        sc2 = surface_coupling(LinModel(0.0im, 1.0 + 0im), nothing,
            ComplexF64(0); scale=1.0, tauk=1.0)
        dp = ComplexF64[Q_a 0.0; 0.0 Q_b]
        mc = multi_surface_coupling([sc1, sc2], dp)
        amr_c = amr_scan(mc, (-1.0, 1.5), (-1.0, 1.0);
            nre0=10, nim0=8, passes=4)
        r_c = find_growth_rates(amr_c, mc.surfaces[mc.ref_idx].tauk)
        @test abs(r_c.Q_root - Q_b) < 1e-2     # higher-γ root
    end

    # =========================================================================
    # multi_box_amr_scan
    # =========================================================================
    using GeneralizedPerturbedEquilibrium.Tearing.Dispersion:
        BoxActivity, NoActivity,
        ReZeroCrossing, ImZeroCrossing, PoleMagnitude, MultiBoxAMRResult,
        multi_box_amr_scan, as_amr_result

    @testset "multi_box_amr_scan: 3-box stripe with zero, pole, and inactive box" begin
        # Synthetic residual: zero at Q=0 (centre stripe), pole at Q=-50
        # (left stripe), nothing in right stripe. Complex offset 1+1im keeps
        # Im(f) above zero in the right stripe so its sign-change tests don't
        # fire spuriously on rational-function residuals (Im=0 contour
        # otherwise crosses the entire real axis).
        f(Q) = (ComplexF64(Q) - 0.0) / (ComplexF64(Q) - (-50.0)) + (1.0 + 1.0im)
        boxes = [((-75.0, -25.0), (-25.0, 25.0)),
            ((-25.0, 25.0), (-25.0, 25.0)),
            ((25.0, 75.0), (-25.0, 25.0))]
        result = multi_box_amr_scan(f, boxes;
            pole_magnitude_threshold=10.0,
            prescreen_nre=25, prescreen_nim=25,
            nre0=25, nim0=25, passes=2,
            max_cells=100_000,
            max_cells_action=:warn_truncate,
            parallel=false)
        @test result isa MultiBoxAMRResult
        @test length(result.box_results) == 3
        @test length(result.box_activity) == 3
        @test result.box_activity[1] != NoActivity   # contains pole
        @test result.box_activity[2] != NoActivity   # contains zero
        @test result.box_activity[3] == NoActivity   # empty stripe
        @test result.box_results[3] === nothing
        @test result.box_results[1] !== nothing
        @test result.box_results[2] !== nothing
        # prescreen_evals is bounded by 3 boxes × 26×26 = 2028 (some shared
        # boundary corners are deduplicated within each box's local cache, so
        # the count is ≤ 2028).
        @test result.prescreen_evals ≤ 3 * 26 * 26

        # as_amr_result wraps cleanly
        amr = as_amr_result(result)
        @test amr isa AMRResult
        @test length(amr.cells) == length(result.cells)
        @test length(amr.Q) == length(result.Q)
    end

    @testset "multi_box_amr_scan: pole-only path" begin
        # Sharp pole at Q=-50+0i with complex offset that keeps Re(f),Im(f) one-
        # signed across the prescreen grid except in the cell containing the
        # pole. Confirms the |Δ| ≥ pole_magnitude_threshold criterion fires
        # independent of sign-change tests.
        g(Q) = 1000.0 / (ComplexF64(Q) - (-50.0))^2 + (5.0 + 5.0im)
        boxes = [((-75.0, -25.0), (-25.0, 25.0)),
            ((-25.0, 25.0), (-25.0, 25.0)),
            ((25.0, 75.0), (-25.0, 25.0))]
        result = multi_box_amr_scan(g, boxes;
            pole_magnitude_threshold=50.0,
            prescreen_nre=25, prescreen_nim=25,
            nre0=25, nim0=25, passes=1,
            max_cells=100_000,
            max_cells_action=:warn_truncate,
            parallel=false)
        @test result.box_activity[1] != NoActivity
        @test result.box_activity[2] == NoActivity
        @test result.box_activity[3] == NoActivity
    end

    @testset "multi_box_amr_scan: argument validation" begin
        f(Q) = ComplexF64(Q)
        boxes = [((-1.0, 1.0), (-1.0, 1.0))]
        @test_throws ArgumentError multi_box_amr_scan(f, boxes;
            pole_magnitude_threshold=1.0, prescreen_nre=0)
        @test_throws ArgumentError multi_box_amr_scan(f, boxes;
            pole_magnitude_threshold=1.0, prescreen_nim=0)
        @test_throws ArgumentError multi_box_amr_scan(f, boxes;
            pole_magnitude_threshold=-1.0)
    end

    @testset "amr_scan initial_cache reuse and multi_box_amr_scan zero duplicate prescreen evals" begin
        # initial_cache skips pre-populated points without mutating caller's dictionary.
        seed_cache = Dict{ComplexF64,ComplexF64}()
        f_poly(Q) = ComplexF64(Q)^2 - (0.25 + 0.1im)
        for re in range(-1.0, 1.0; length=3), imv in range(-1.0, 1.0; length=3)
            q = ComplexF64(re, imv)
            seed_cache[q] = f_poly(q)
        end
        seed_snap = copy(seed_cache)
        evals = Threads.Atomic{Int}(0)
        function counting_poly(Q)
            Threads.atomic_add!(evals, 1)
            return f_poly(Q)
        end
        amr_cached = amr_scan(counting_poly, (-1.0, 1.0), (-1.0, 1.0);
            nre0=2, nim0=2, passes=0, initial_cache=seed_cache)
        @test evals[] == 0
        @test seed_cache == seed_snap
        @test length(amr_cached.Q) == 9

        # multi_box_amr_scan passes each active box's prescreen cache to amr_scan so the
        # initial grid is not evaluated twice when prescreen grid matches nre0 × nim0.
        box_evals = Threads.Atomic{Int}(0)
        function counting_stripe(Q)
            Threads.atomic_add!(box_evals, 1)
            return (ComplexF64(Q) - 0.0) / (ComplexF64(Q) - (-50.0)) + (1.0 + 1.0im)
        end
        boxes = [((-75.0, -25.0), (-25.0, 25.0)),
            ((-25.0, 25.0), (-25.0, 25.0)),
            ((25.0, 75.0), (-25.0, 25.0))]
        res0 = multi_box_amr_scan(counting_stripe, boxes;
            pole_magnitude_threshold=10.0,
            prescreen_nre=8, prescreen_nim=8,
            nre0=8, nim0=8, passes=0,
            max_cells=10_000,
            max_cells_action=:warn_truncate,
            parallel=false)
        @test res0.box_activity[1] != NoActivity && res0.box_activity[2] != NoActivity
        @test res0.box_activity[3] == NoActivity
        # With passes=0 and identical prescreen/initial grids, AMR adds zero extra evaluations.
        @test box_evals[] == res0.prescreen_evals
    end

    @testset "Delaunay2D exact-predicate Bowyer-Watson geometric properties and oracle parity" begin
        D = GeneralizedPerturbedEquilibrium.Tearing.Dispersion

        function _verify_delaunay_mesh(pts::Vector{Tuple{Float64,Float64}}, tris::Vector{NTuple{3,Int}})
            uniq = unique([(iszero(x) ? 0.0 : x, iszero(y) ? 0.0 : y) for (x, y) in pts])
            @test !isempty(tris)
            edges = Dict{Tuple{Int,Int},Int}()
            verts = Set{Int}()
            for (a, b, c) in tris
                @test 1 <= a <= length(pts) && 1 <= b <= length(pts) && 1 <= c <= length(pts)
                @test D._orient2d_exact(pts[a], pts[b], pts[c]) > 0
                push!(verts, a, b, c)
                for (u, v) in ((a, b), (b, c), (c, a))
                    key = u < v ? (u, v) : (v, u)
                    edges[key] = get(edges, key, 0) + 1
                end
            end
            @test length(verts) == length(uniq)
            @test all(c -> c == 1 || c == 2, values(edges))
            # Planar triangulation Euler characteristic: V - E + F == 1.
            @test length(verts) - length(edges) + length(tris) == 1
            # Strict empty-circumcircle invariant checked with exact arithmetic.
            for (a, b, c) in tris
                pa, pb, pc = pts[a], pts[b], pts[c]
                for j in verts
                    (j == a || j == b || j == c) && continue
                    @test D._incircle_exact(pa, pb, pc, pts[j]) <= 0
                end
            end
            return (V=length(verts), E=length(edges), F=length(tris))
        end

        # Exact predicate stress checks: near-collinear/cocircular 1-ULP, cancellation, subnormals, overflow/underflow.
        e64 = eps(Float64)
        @test D._orient2d((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)) == 0
        @test D._orient2d((0.0, 0.0), (1.0, 1.0), (2.0, 2.0 + 2 * e64)) == 1
        @test D._orient2d((0.0, 0.0), (1.0, 1.0), (2.0, 2.0 - e64)) == -1
        @test D._orient2d((1e-160, 0.0), (2e-160, 1e-160), (3e-160, 2e-160)) == 0
        @test D._orient2d((1e160, 0.0), (2e160, 1e160), (3e160, 2e160)) == 1
        @test D._orient2d((ldexp(1.0, 530), 0.0), (ldexp(2.0, 530), ldexp(1.0, 530)), (ldexp(3.0, 530), ldexp(2.0, 530))) == 0
        @test D._orient2d((5e-324, 0.0), (1e-323, 5e-324), (1.5e-323, 1.5e-323)) == 1

        @test D._incircle((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)) == 0
        @test D._incircle((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0 - e64)) == 1
        @test D._incircle((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0 + e64)) == -1
        @test D._incircle((1e6, 1e6), (1e6 + 1.0, 1e6), (1e6 + 1.0, 1e6 + 1.0), (1e6, 1e6 + 1.0)) == 0
        @test D._incircle((1e-100, 0.0), (2e-100, 0.0), (2e-100, 1e-100), (1e-100, 1e-100)) == 0
        @test D._incircle((1e100, 0.0), (2e100, 0.0), (2e100, 1e100), (1e100, 1e100)) == 0

        # Subnormal-underflow amplification guard: Float64 fast filter must defer to exact predicate.
        let a = (-ldexp(1.0, 495), -ldexp(1.0, 453)),
            b = (-ldexp(1.0, -537), 0.0),
            c = (-sqrt(1.2), -1.4 * ldexp(1.0, -537)),
            d = (0.0, 0.0)
            @test D._incircle_exact(a, b, c, d) == 1
            @test D._incircle(a, b, c, d) == 1
            pts_sub = [a, b, c, d]
            _verify_delaunay_mesh(pts_sub, D._delaunay_triangulate_2d(pts_sub))
        end

        # Tiny-scale finite point sets where 2147483647.0 / dx overflows Float64 must triangulate cleanly.
        let pts_tiny = [(0.0, 0.0), (1e-300, 0.0), (0.0, 1e-300)]
            @test _verify_delaunay_mesh(pts_tiny, D._delaunay_triangulate_2d(pts_tiny)).F == 1
        end

        # Degenerate and boundary inputs: empty, < 3 points, collinear, non-finite.
        @test isempty(D._delaunay_triangulate_2d(Tuple{Float64,Float64}[]))
        @test isempty(D._delaunay_triangulate_2d([(0.0, 0.0)]))
        @test isempty(D._delaunay_triangulate_2d([(0.0, 0.0), (1.0, 1.0)]))
        @test isempty(D._delaunay_triangulate_2d([(Float64(k), 2.0 * k) for k in 0:8]))
        @test_throws ArgumentError D._delaunay_triangulate_2d([(0.0, 0.0), (1.0, NaN), (0.0, 1.0)])
        @test_throws ArgumentError D._delaunay_triangulate_2d([(0.0, 0.0), (Inf, 0.0), (0.0, 1.0)])

        # Minimal 3-point triangle (both CW and CCW input order yield positive orientation).
        @test _verify_delaunay_mesh([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)],
            D._delaunay_triangulate_2d([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)])).F == 1

        # Random point clouds across sizes.
        rng = Xoshiro(2026)
        for n in (4, 8, 25, 80)
            pts = [(randn(rng), randn(rng)) for _ in 1:n]
            _verify_delaunay_mesh(pts, D._delaunay_triangulate_2d(pts))
        end

        # AMR cocircular quadtree grid with 3 levels of collinear hanging midpoints.
        amr_set = Set{Tuple{Float64,Float64}}()
        for i in 0:6, j in 0:6
            push!(amr_set, (i / 6.0, j / 6.0))
        end
        for lvl in 1:3
            h = 1.0 / (6 * 2^lvl)
            for x in range(1.0 / 3.0, 2.0 / 3.0; step=h), y in range(1.0 / 3.0, 2.0 / 3.0; step=h)
                push!(amr_set, (x, y))
            end
        end
        amr_pts = collect(amr_set)
        tris_amr = D._delaunay_triangulate_2d(amr_pts)
        _verify_delaunay_mesh(amr_pts, tris_amr)
        # Strict determinism across repeated runs.
        @test D._delaunay_triangulate_2d(amr_pts) == tris_amr

        # Exact 36-point Pythagorean circle (x^2 + y^2 = 65^2) + duplicates (including -0.0) across permutations.
        pyth = [(Float64(x), Float64(y)) for x in -65:65 for y in -65:65 if x * x + y * y == 4225]
        append!(pyth, [(65.0, 0.0), (65.0, -0.0), (0.0, 0.0), (-0.0, 0.0)])
        for _ in 1:5
            shuf = pyth[randperm(rng, length(pyth))]
            _verify_delaunay_mesh(shuf, D._delaunay_triangulate_2d(shuf))
        end

        # Differential parity vs DelaunayTriangulation on real AMR quadtree snapshots when test extra is available.
        if _HAS_DELAUNAY_TRI_AMR
            re_lo, re_hi = -1.2, 1.2
            im_lo, im_hi = -0.5, 1.2
            nre0, nim0, passes = 8, 6, 3
            finest_cell_diag = hypot((re_hi - re_lo) / (nre0 * 2^passes), (im_hi - im_lo) / (nim0 * 2^passes))
            for (f_test, expected_roots) in (
                (Q -> ComplexF64(Q) - (0.42 + 0.27im), ComplexF64[0.42 + 0.27im]),
                (Q -> (ComplexF64(Q) - (0.3 + 0.5im)) * (ComplexF64(Q) - (-0.4 + 0.1im)), ComplexF64[0.3 + 0.5im, -0.4 + 0.1im]),
                (Q -> (ComplexF64(Q) - (0.4 + 0.2im)) / (ComplexF64(Q) - (-0.5 + 0.6im)), ComplexF64[0.4 + 0.2im]),
            )
                amr_snap = amr_scan(f_test, (re_lo, re_hi), (im_lo, im_hi); nre0=nre0, nim0=nim0, passes=passes)
                pts_snap = [(real(q), imag(q)) for q in amr_snap.Q]
                tris_own = D._delaunay_triangulate_2d(pts_snap)
                tri_ref = DelaunayTriangulation.triangulate(pts_snap; rng=Xoshiro(0))
                tris_ref = collect(DelaunayTriangulation.each_solid_triangle(tri_ref))
                @test length(tris_own) == length(tris_ref)
                area(ts) = sum(0.5 * abs((pts_snap[b][1] - pts_snap[a][1]) * (pts_snap[c][2] - pts_snap[a][2]) -
                                         (pts_snap[b][2] - pts_snap[a][2]) * (pts_snap[c][1] - pts_snap[a][1]))
                               for (a, b, c) in ts)
                @test area(tris_own) ≈ area(tris_ref) rtol = 1e-12
                # Verify empty-circumcircle and Euler invariant on the real AMR snapshot.
                if length(pts_snap) <= 300
                    _verify_delaunay_mesh(pts_snap, tris_own)
                end

                # Root-level differential parity: run the exact same marching-triangles +
                # chaining + analysis pipeline on both triangulations (own Bowyer-Watson vs
                # DelaunayTriangulation oracle), verifying both unpolished (within finest cell
                # diagonal) and polished (<= 1e-10) root agreement.
                function _extract_from_tris(tris, Q, Δ; residual=nothing, polish=false)
                    re_segs = NamedTuple{(:p1, :p2, :a1, :a2),Tuple{ComplexF64,ComplexF64,Float64,Float64}}[]
                    im_segs = NamedTuple{(:p1, :p2, :a1, :a2),Tuple{ComplexF64,ComplexF64,Float64,Float64}}[]
                    for (i1, i2, i3) in tris
                        re_seg, im_seg = D._march_triangle(Q[i1], Q[i2], Q[i3], Δ[i1], Δ[i2], Δ[i3], 0.0, 0.0)
                        re_seg !== nothing && push!(re_segs, re_seg)
                        im_seg !== nothing && push!(im_segs, im_seg)
                    end
                    re_paths, _ = D._chain_segments(re_segs)
                    im_paths, im_re_vals = D._chain_segments(im_segs)
                    return D._run_analysis(
                        re_paths,
                        im_paths,
                        im_re_vals,
                        1.0;
                        pole_threshold=10.0,
                        filter_above_poles=true,
                        filter_outside_re=true,
                        residual=residual,
                        validity_scale=D._residual_scale(Δ),
                        polish=polish
                    )
                end
                res_own_unpol = _extract_from_tris(tris_own, amr_snap.Q, amr_snap.Δ; residual=f_test, polish=false)
                res_ref_unpol = _extract_from_tris(tris_ref, amr_snap.Q, amr_snap.Δ; residual=f_test, polish=false)
                res_own_pol = _extract_from_tris(tris_own, amr_snap.Q, amr_snap.Δ; residual=f_test, polish=true)
                res_ref_pol = _extract_from_tris(tris_ref, amr_snap.Q, amr_snap.Δ; residual=f_test, polish=true)
                @test length(res_own_unpol.valid_roots) == length(expected_roots)
                @test length(res_ref_unpol.valid_roots) == length(expected_roots)
                for z0 in expected_roots
                    own_u = res_own_unpol.valid_roots[argmin(abs.(res_own_unpol.valid_roots .- z0))]
                    ref_u = res_ref_unpol.valid_roots[argmin(abs.(res_ref_unpol.valid_roots .- z0))]
                    own_p = res_own_pol.valid_roots[argmin(abs.(res_own_pol.valid_roots .- z0))]
                    ref_p = res_ref_pol.valid_roots[argmin(abs.(res_ref_pol.valid_roots .- z0))]
                    @test abs(own_u - ref_u) <= finest_cell_diag
                    @test abs(own_u - z0) <= finest_cell_diag
                    @test abs(own_p - ref_p) <= 1e-10
                    @test abs(own_p - z0) <= 1e-10
                end
                gr_unpol = find_growth_rates(amr_snap, 1.0; residual=f_test, polish=false)
                gr_pol = find_growth_rates(amr_snap, 1.0; residual=f_test, polish=true)
                top_expected = expected_roots[argmax(imag.(expected_roots))]
                @test abs(gr_unpol.Q_root - res_ref_unpol.Q_root) <= finest_cell_diag
                @test abs(gr_pol.Q_root - res_ref_pol.Q_root) <= 1e-10
                @test abs(gr_pol.Q_root - top_expected) <= 1e-10
            end
        else
            loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
            @test !("DelaunayTriangulation" in loaded)
        end
    end
end
