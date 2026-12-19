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

    @testset "shared contour edges have identical keys in both directions" begin
        cross = Dispersion._cross_edge
        a = 0.1 + 0.7im
        b = 0.8 - 0.4im
        for level in (-1.0, 0.0, 0.1, 2.0)
            @test isequal(cross(a, b, -1.0, 2.0, 0.3, -0.1, level), cross(b, a, 2.0, -1.0, -0.1, 0.3, level))
        end
        @test isequal(cross(a, b, -1.0, 2.0, 0.3, -0.1, 2.0), (b, -0.1))

        # Build a closed contour with each shared crossing approached from opposite sides.
        ring = ComplexF64[1, im, -1, -im]
        segments = map(eachindex(ring)) do i
            p1, a1 = cross(0.0im, ring[i], -1.0, 2.0, 0.3, -0.1, 0.0)
            p2, a2 = cross(ring[mod1(i + 1, 4)], 0.0im, 2.0, -1.0, -0.1, 0.3, 0.0)
            (; p1, p2, a1, a2)
        end
        paths, values = Dispersion._chain_segments(segments)
        @test length(paths) == 1
        @test length(only(paths)) == 5
        @test isequal(first(only(paths)), last(only(paths)))
        @test all(==(first(only(values))), only(values))
    end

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
                (Q -> ComplexF64(Q) - (0.42 + 0.27im), ComplexF64[0.42+0.27im]),
                (Q -> (ComplexF64(Q) - (0.3 + 0.5im)) * (ComplexF64(Q) - (-0.4 + 0.1im)), ComplexF64[0.3+0.5im, -0.4+0.1im]),
                (Q -> (ComplexF64(Q) - (0.4 + 0.2im)) / (ComplexF64(Q) - (-0.5 + 0.6im)), ComplexF64[0.4+0.2im])
            )
                amr_snap = amr_scan(f_test, (re_lo, re_hi), (im_lo, im_hi); nre0=nre0, nim0=nim0, passes=passes)
                pts_snap = [(real(q), imag(q)) for q in amr_snap.Q]
                tris_own = D._delaunay_triangulate_2d(pts_snap)
                tri_ref = DelaunayTriangulation.triangulate(pts_snap; rng=Xoshiro(0))
                tris_ref = collect(DelaunayTriangulation.each_solid_triangle(tri_ref))
                @test length(tris_own) == length(tris_ref)
                area(ts) = sum(
                    0.5 * abs((pts_snap[b][1] - pts_snap[a][1]) * (pts_snap[c][2] - pts_snap[a][2]) -
                              (pts_snap[b][2] - pts_snap[a][2]) * (pts_snap[c][1] - pts_snap[a][1]))
                    for (a, b, c) in ts
                )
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

    @testset "Delaunay2D: exact empty-circle, CCW, manifold, and exact area invariance on AMR permutations" begin
        D = GeneralizedPerturbedEquilibrium.Tearing.Dispersion

        function _exact_twice_area(pts::Vector{Tuple{Float64,Float64}}, tris::Vector{NTuple{3,Int}})::Rational{BigInt}
            tot = Rational{BigInt}(0)
            for (a, b, c) in tris
                ax, ay = Rational{BigInt}(pts[a][1]), Rational{BigInt}(pts[a][2])
                bx, by = Rational{BigInt}(pts[b][1]), Rational{BigInt}(pts[b][2])
                cx, cy = Rational{BigInt}(pts[c][1]), Rational{BigInt}(pts[c][2])
                area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                @test area2 > 0
                tot += area2
            end
            return tot
        end

        function _verify_full_delaunay_invariants(pts::Vector{Tuple{Float64,Float64}}, tris::Vector{NTuple{3,Int}})
            uniq = unique([(iszero(x) ? 0.0 : x, iszero(y) ? 0.0 : y) for (x, y) in pts])
            @test !isempty(tris)
            edges = Dict{Tuple{Int,Int},Int}()
            dir_edges = Dict{Tuple{Int,Int},Int}()
            verts = Set{Int}()
            for (a, b, c) in tris
                @test 1 <= a <= length(pts) && 1 <= b <= length(pts) && 1 <= c <= length(pts)
                @test D._orient2d_exact(pts[a], pts[b], pts[c]) > 0
                push!(verts, a, b, c)
                for (u, v) in ((a, b), (b, c), (c, a))
                    key = u < v ? (u, v) : (v, u)
                    edges[key] = get(edges, key, 0) + 1
                    dir_edges[(u, v)] = get(dir_edges, (u, v), 0) + 1
                end
            end
            @test length(verts) == length(uniq)
            @test all(c -> c == 1 || c == 2, values(edges))
            @test all(c -> c == 1, values(dir_edges))
            @test length(verts) - length(edges) + length(tris) == 1

            # Boundary edges must form a single CCW convex hull loop containing all vertices.
            bnd = Tuple{Int,Int}[(u, v) for ((u, v), _) in dir_edges if !haskey(dir_edges, (v, u))]
            nxt = Dict{Int,Int}()
            for (u, v) in bnd
                @test !haskey(nxt, u)
                nxt[u] = v
            end
            cur = bnd[1][1]
            visited = 0
            for _ in 1:length(bnd)
                v = nxt[cur]
                for j in verts
                    @test D._orient2d_exact(pts[cur], pts[v], pts[j]) >= 0
                end
                cur = v
                visited += 1
            end
            @test cur == bnd[1][1] && visited == length(bnd)

            # Strict empty-circumcircle invariant via exact arithmetic.
            for (a, b, c) in tris
                pa, pb, pc = pts[a], pts[b], pts[c]
                for j in verts
                    (j == a || j == b || j == c) && continue
                    @test D._incircle_exact(pa, pb, pc, pts[j]) <= 0
                end
            end
            return _exact_twice_area(pts, tris)
        end

        # Multi-level cocircular AMR mesh with both boundary and interior T-junction hanging midpoints.
        amr_pts = unique(
            vcat(
                [(i / 4.0, j / 4.0) for i in 0:4 for j in 0:4],
                [(i / 8.0, j / 8.0) for i in 0:4 for j in 0:8],
                [(i / 16.0, j / 16.0) for i in 2:6 for j in 2:6],
                [(i / 32.0, j / 32.0) for i in 5:9 for j in 5:9]
            )
        )
        expected_twice_area = Rational{BigInt}(2)   # 2 * (1.0 * 1.0)
        base_tris = D._delaunay_triangulate_2d(amr_pts)
        @test _verify_full_delaunay_invariants(amr_pts, base_tris) == expected_twice_area
        rng = Xoshiro(1337)
        for _ in 1:8
            shuf = amr_pts[randperm(rng, length(amr_pts))]
            ts = D._delaunay_triangulate_2d(shuf)
            @test length(ts) == length(base_tris)
            @test _verify_full_delaunay_invariants(shuf, ts) == expected_twice_area
        end

        # Extreme-scale coordinates: floatmax square + mixed subnormal/floatmax + collinear hull chains.
        fm = floatmax(Float64)
        sn = nextfloat(0.0)
        pts_fm = [(-fm, -fm), (fm, -fm), (fm, fm), (-fm, fm), (0.0, 0.0), (fm, 0.0), (-fm, 0.0)]
        @test _verify_full_delaunay_invariants(pts_fm, D._delaunay_triangulate_2d(pts_fm)) ==
              Rational{BigInt}(8) * Rational{BigInt}(fm)^2
        pts_mix = [(0.0, 0.0), (sn, 0.0), (0.0, sn), (sn, sn), (fm, 0.0), (0.0, fm), (-fm, -fm)]
        @test _verify_full_delaunay_invariants(pts_mix, D._delaunay_triangulate_2d(pts_mix)) ==
              _exact_twice_area([(fm, 0.0), (0.0, fm), (-fm, -fm)], [(1, 2, 3)])
        pts_col = vcat([(Float64(i), 0.0) for i in 0:10], [(3.5, 1.0)])
        shuf_col = pts_col[randperm(rng, length(pts_col))]
        tris_col = D._delaunay_triangulate_2d(shuf_col)
        @test length(tris_col) == 10
        @test _verify_full_delaunay_invariants(shuf_col, tris_col) == Rational{BigInt}(10)
    end

    @testset "find_growth_rates: opt-in pole polishing (polish_poles) and triangulation invariance" begin
        D = GeneralizedPerturbedEquilibrium.Tearing.Dispersion

        function _results_bit_identical(a::GrowthRateResult, b::GrowthRateResult)
            return isequal(a.Q_root, b.Q_root) &&
                   isequal(a.omega, b.omega) &&
                   isequal(a.gamma, b.gamma) &&
                   isequal(a.Q_root_secondary, b.Q_root_secondary) &&
                   isequal(a.omega_secondary, b.omega_secondary) &&
                   isequal(a.gamma_secondary, b.gamma_secondary) &&
                   a.warning_flags == b.warning_flags &&
                   isequal(a.valid_roots, b.valid_roots) &&
                   isequal(a.poles, b.poles) &&
                   isequal(a.filtered_roots, b.filtered_roots) &&
                   isequal(a.re_contours, b.re_contours) &&
                   isequal(a.im_contours, b.im_contours) &&
                   isequal(a.pole_threshold, b.pole_threshold) &&
                   a.classification === b.classification &&
                   isequal(a.valid_roots_winding, b.valid_roots_winding) &&
                   isequal(a.poles_winding, b.poles_winding) &&
                   isequal(a.filtered_roots_winding, b.filtered_roots_winding)
        end

        Q_r = 0.413 + 0.217im
        Q_p = -0.523 + 0.619im
        f(Q) = (ComplexF64(Q) - Q_r) / (ComplexF64(Q) - Q_p)

        # Two AMR refinement depths where the cell enclosing Q_p is a cocircular square,
        # flipping square diagonals via deterministic (+re, +im) vs (+re, -im) point ordering.
        for passes in (2, 4)
            amr = amr_scan(f, (-1.5, 1.5), (-0.5, 1.5); nre0=10, nim0=8, passes=passes)
            perm_a = sortperm(amr.Q; by=q -> (real(q), imag(q)))
            perm_b = sortperm(amr.Q; by=q -> (real(q), -imag(q)))
            amr_a = AMRResult(amr.cells, amr.Q[perm_a], amr.Δ[perm_a], amr.truncated)
            amr_b = AMRResult(amr.cells, amr.Q[perm_b], amr.Δ[perm_b], amr.truncated)

            # Confirm the two cocircular point orderings genuinely produce flipped diagonals.
            tris_a = D._delaunay_triangulate_2d([(real(q), imag(q)) for q in amr_a.Q])
            tris_b = D._delaunay_triangulate_2d([(real(q), imag(q)) for q in amr_b.Q])
            set_a = Set(Tuple(sort([perm_a[t[1]], perm_a[t[2]], perm_a[t[3]]])) for t in tris_a)
            set_b = Set(Tuple(sort([perm_b[t[1]], perm_b[t[2]], perm_b[t[3]]])) for t in tris_b)
            @test length(set_a) == length(set_b)
            @test !isempty(symdiff(set_a, set_b))

            # Default polish_poles=false must be bit-identical to explicit polish_poles=false.
            r_a_def = find_growth_rates(amr_a, 1.0; pole_threshold=10.0, residual=f)
            r_a_off = find_growth_rates(amr_a, 1.0; pole_threshold=10.0, residual=f, polish_poles=false)
            @test _results_bit_identical(r_a_def, r_a_off)
            r_b_off = find_growth_rates(amr_b, 1.0; pole_threshold=10.0, residual=f, polish_poles=false)

            r_a_on = find_growth_rates(amr_a, 1.0; pole_threshold=10.0, residual=f, polish_poles=true)
            r_b_on = find_growth_rates(amr_b, 1.0; pole_threshold=10.0, residual=f, polish_poles=true)

            @test length(r_a_off.poles) == 1 && length(r_b_off.poles) == 1
            @test length(r_a_on.poles) == 1 && length(r_b_on.poles) == 1

            # Unpolished poles shift by O(h) ~ 1e-3..1e-2 across diagonal flips;
            # polish_poles=true collapses the discrepancy and exact error to < 1e-10.
            unpol_shift = abs(only(r_a_off.poles) - only(r_b_off.poles))
            pol_shift = abs(only(r_a_on.poles) - only(r_b_on.poles))
            @test 1e-3 < unpol_shift < 5e-2
            @test pol_shift < 1e-10
            @test abs(only(r_a_on.poles) - Q_p) < 1e-10
            @test abs(only(r_b_on.poles) - Q_p) < 1e-10
            @test abs(r_a_on.Q_root - Q_r) < 1e-10
            @test abs(r_b_on.Q_root - Q_r) < 1e-10
        end

        # Independence of polish and polish_poles flags, plus residual=nothing no-op contract.
        amr_ind = amr_scan(f, (-1.5, 1.5), (-0.5, 1.5); nre0=10, nim0=8, passes=4)
        r_no_res_off = find_growth_rates(amr_ind, 1.0; pole_threshold=10.0, residual=nothing, polish_poles=false)
        r_no_res_on = find_growth_rates(amr_ind, 1.0; pole_threshold=10.0, residual=nothing, polish_poles=true)
        @test _results_bit_identical(r_no_res_off, r_no_res_on)

        r_roots_off_poles_off = find_growth_rates(amr_ind, 1.0; pole_threshold=10.0, residual=f,
            polish=false, polish_poles=false)
        r_roots_off_poles_on = find_growth_rates(amr_ind, 1.0; pole_threshold=10.0, residual=f,
            polish=false, polish_poles=true)
        @test isequal(r_roots_off_poles_on.Q_root, r_roots_off_poles_off.Q_root)
        @test abs(only(r_roots_off_poles_on.poles) - Q_p) < 1e-10
        @test abs(only(r_roots_off_poles_off.poles) - Q_p) > 1e-4

        # Regular-grid ScanResult path and :winding classification path also forward polish_poles.
        scan = brute_force_scan(f, (-1.5, 1.5), (-0.5, 1.5); nre=40, nim=30, threaded=false)
        rs_def = find_growth_rates(scan, 1.0; pole_threshold=10.0, residual=f)
        rs_off = find_growth_rates(scan, 1.0; pole_threshold=10.0, residual=f, polish_poles=false)
        rs_on = find_growth_rates(scan, 1.0; pole_threshold=10.0, residual=f, polish_poles=true)
        @test _results_bit_identical(rs_def, rs_off)
        @test length(rs_on.poles) == 1
        @test abs(only(rs_off.poles) - Q_p) > 1e-3
        @test abs(only(rs_on.poles) - Q_p) < 1e-10

        rw_off = find_growth_rates(amr_ind, 1.0; residual=f, classification=:winding, polish_poles=false)
        rw_on = find_growth_rates(amr_ind, 1.0; residual=f, classification=:winding, polish_poles=true)
        @test length(rw_on.poles) == 1 && length(rw_on.poles_winding) == 1
        @test isapprox(only(rw_on.poles_winding), -1.0; atol=1e-6)
        @test abs(only(rw_on.poles) - Q_p) < 1e-10
        @test abs(only(rw_off.poles) - Q_p) > 1e-4

        # max_pole_gamma / filter_above_poles uses the polished pole coordinate when polish_poles=true.
        # Build a synthetic closed Re=0 loop around a root at Q=0.0+0.605im (top half of loop, so
        # filter_outside_re rejects it iff imag(cand) > max_pole_gamma) and a raw pole crossing at
        # Q_p_raw = -0.5 + 0.600im whose true pole sits at Q_p_true = -0.5 + 0.615im.
        Q_p_true = -0.5 + 0.615im
        Q_cand = 0.0 + 0.605im
        f_gamma(Q) = (ComplexF64(Q) - Q_cand) / (ComplexF64(Q) - Q_p_true)
        # Closed Re=0 loop (>= 3 distinct ω values for quadratic _is_geom_spurious fit) with top edge
        # passing through Q_cand = 0.0 + 0.605im, plus a Re=0 segment crossing the pole at Q_p_raw = -0.5 + 0.600im.
        re_loop = ComplexF64[
            -0.05+0.50im, 0.0+0.49im, 0.05+0.50im,
            0.05+0.605im, -0.05+0.605im, -0.05+0.50im
        ]
        re_pole_seg = ComplexF64[-0.55+0.600im, -0.45+0.600im]
        im_root_seg = ComplexF64[0.0+0.55im, 0.0+0.65im]
        im_pole_seg = ComplexF64[-0.5+0.55im, -0.5+0.65im]
        im_re_vals = [Float64[0.1, 0.1], Float64[100.0, 100.0]]
        res_unpol_filt = D._run_analysis([re_loop, re_pole_seg], [im_root_seg, im_pole_seg], im_re_vals, 1.0;
            pole_threshold=10.0, filter_above_poles=true, filter_outside_re=true,
            residual=f_gamma, polish=false, polish_poles=false)
        res_pol_filt = D._run_analysis([re_loop, re_pole_seg], [im_root_seg, im_pole_seg], im_re_vals, 1.0;
            pole_threshold=10.0, filter_above_poles=true, filter_outside_re=true,
            residual=f_gamma, polish=false, polish_poles=true)
        @test :no_root in res_unpol_filt.warning_flags
        @test !(:no_root in res_pol_filt.warning_flags)
        @test abs(only(res_pol_filt.poles) - Q_p_true) < 1e-10
        @test isapprox(res_pol_filt.Q_root, Q_cand; atol=1e-12)

        # Defective, non-pole, singular-overflow, trust-region, and domain-radius fallback checks.
        Q0 = -0.51 + 0.61im
        R_test = 0.05
        for bad_f in (
            Q -> ComplexF64(50.0, 0.0),                         # constant non-pole
            Q -> ComplexF64(0.0, 0.0),                          # exact zero (reciprocal singular)
            Q -> ComplexF64(Inf, Inf),                          # singular overflow at Q0
            Q -> ComplexF64(NaN, NaN),                          # NaN residual
            Q -> ComplexF64(1e-320, 0.0),                       # subnormal whose inv overflows to Inf
            Q -> ComplexF64(100.0 / (1.0 + abs2(Q - Q0)), 0.0) # local |f| maximum already at Q0
        )
            qp, _, imp = D._polish_pole(bad_f, Q0, R_test; maxit=20)
            @test !imp
            @test isfinite(qp)
            @test isequal(qp, Q0)
        end

        # Overflowing pole f(Q) = 1e305 / (Q - Q_p): never throws or returns NaN.
        f_ovf(Q) = 1e305 / (ComplexF64(Q) - Q_p)
        qp_ovf, _, _ = D._polish_pole(f_ovf, Q0, R_test; maxit=20)
        @test isfinite(qp_ovf)
        @test abs(qp_ovf - Q0) <= R_test * (1.0 + 16.0 * eps(Float64))
        @test isequal(qp_ovf, Q0) || abs(f_ovf(qp_ovf)) > abs(f_ovf(Q0))

        # End-to-end find_growth_rates with defective NaN/Inf residual keeps the unpolished pole intact.
        for bad_res in (Q -> ComplexF64(NaN, NaN), Q -> ComplexF64(Inf, Inf))
            r_bad = find_growth_rates(amr_ind, 1.0; pole_threshold=10.0, residual=bad_res,
                polish=false, polish_poles=true)
            @test length(r_bad.poles) == length(r_roots_off_poles_off.poles)
            @test all(isfinite, r_bad.poles)
            @test isequal(r_bad.poles, r_roots_off_poles_off.poles)
        end

        # Trust-region containment prevents migrating to a neighbour pole's basin.
        Q_p1, Q_p2 = 0.0 + 0.0im, 0.1 + 0.0im
        f_two_poles(Q) = 1.0 / (ComplexF64(Q) - Q_p1) + 1.0 / (ComplexF64(Q) - Q_p2)
        qp_near1, _, imp1 = D._polish_pole(f_two_poles, 0.02 + 0.01im, 0.03; maxit=20)
        @test imp1 && abs(qp_near1 - Q_p1) < 1e-10
        qp_capped, _, _ = D._polish_pole(f_two_poles, 0.045 + 0.0im, 0.01; maxit=20)
        @test isfinite(qp_capped) && abs(qp_capped - (0.045 + 0.0im)) <= 0.01 * (1.0 + 16.0 * eps(Float64))

        # Domain-radius guard is preserved through _ReciprocalResidual (e.g. GGJ γ > 0 half-plane).
        struct UpperHalfPlanePole
            Qp::ComplexF64
            min_imag::Base.RefValue{Float64}
        end
        function (u::UpperHalfPlanePole)(Q::Number)
            q = ComplexF64(Q)
            u.min_imag[] = min(u.min_imag[], imag(q))
            return 1.0 / (q - u.Qp)
        end
        D._residual_domain_radius(::UpperHalfPlanePole, Q::ComplexF64) = 0.9 * max(imag(Q), 0.0)

        uhp = UpperHalfPlanePole(0.0 - 0.05im, Ref(Inf))
        qp_dom, _, _ = D._polish_pole(uhp, 0.0 + 0.02im, 0.5; maxit=20)
        @test isfinite(qp_dom)
        @test imag(qp_dom) > 0.0
        @test uhp.min_imag[] > 0.0
    end
end
