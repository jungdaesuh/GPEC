using Test
using LinearAlgebra
using Random
using TOML

# The Galerkin banded LU solve must survive the ~25-decade diagonal spread of the assembled system:
# A = D·A0·D with A0 well conditioned, weakly coupled, and D alternating 4e-8 / 1e5 drives
# unscaled partial-pivoting LU to ~1e-4 relative error; Jacobi scaling recovers ~1e-15.
@testset "Galerkin scaled banded LU" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates

    n, kl = 24, 2
    A0 = zeros(ComplexF64, n, n)
    for j in 1:n, i in max(1, j - kl):min(n, j + kl)
        A0[i, j] = i == j ? 2 + 0.1 * sin(j) : 1e-5 * cis(0.3i + 0.7j)
    end
    A0 = (A0 + A0') / 2
    d = [isodd(j) ? 4e-8 : 1e5 for j in 1:n]
    A = Diagonal(d) * A0 * Diagonal(d)
    x = ComplexF64[cis(0.1j) for j in 1:n] ./ d
    b = A * hcat(x, 2x)

    # LAPACK gbtrf! band storage, as GalWorkspace lays it out for "LU"
    function band(A)
        m = size(A, 2)
        ab = zeros(ComplexF64, 3kl + 1, m)
        for j in 1:m, i in max(1, j - kl):min(m, j + kl)
            ab[2kl+1+i-j, j] = A[i, j]
        end
        return ab
    end

    sol = copy(b)
    FFS.gal_scaled_lu_solve!(band(A), sol, kl, kl)
    @test maximum(abs.(sol[:, 1] .- x) ./ abs.(x)) < 1e-12
    @test sol[:, 2] ≈ 2 * sol[:, 1]  # every right-hand side is un-scaled

    @testset "zero diagonal entry" begin
        Z = ComplexF64[0 1 0; 1 1 1; 0 1 3]
        z = ComplexF64[1, -2, 0.5]
        sol = Z * z
        FFS.gal_scaled_lu_solve!(band(Z), sol, kl, kl)
        @test sol ≈ z
    end
end

# The Hermiticity gate must compare A_ij with conj(A_ji) without forming |A_ii|·|A_jj|: at
# |A_ii| ~ 1e±200 the product overflows to Inf or underflows to 0, and `Inf <= Inf` / `0 <= 0`
# would accept a hugely asymmetric upper triangle.  With finite components near 1.6e308 even the
# difference |A_ij - conj(A_ji)| overflows, so the comparison must rescale before subtracting.
@testset "Galerkin Cholesky rejects extreme-scale asymmetry" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates

    # Full-band (gbtrf) storage for a 2×2 with kl = ku = 1.
    function band2(A)
        ab = zeros(ComplexF64, 3 * 1 + 1, 2)
        for j in 1:2, i in max(1, j - 1):min(2, j + 1)
            ab[2 * 1 + 1 + i - j, j] = A[i, j]
        end
        return ab
    end

    for (d, u) in ((1e200, 1e210), (1e-200, 1e-201),
        (1.6e308 + 1.6e308im, 1.6e308 + 1.6e308im))
        A = ComplexF64[d u; 0 d]
        b = ComplexF64[1.0 + 2im, -3.0 + 4im]
        sol = copy(b)
        @test !FFS.gal_cholesky_solve!(band2(A), sol, 1, 1)
        @test sol == b               # rejected before any RHS elimination or factorization
    end
end

# Exact mixed-scale underflow counterexample: the imaginary difference 1e-100 between the lower
# entry 1e308 and conj(upper) must not be flushed by an exponent shift derived from the 1e308 real
# part.  The guard must reject it, so Cholesky falls back to LU and full storage keeps the 1e-100im
# that a compact lower-only representation would drop.
@testset "Galerkin mixed-scale Hermiticity keeps small imaginary differences" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates

    d = ComplexF64(1e-102)
    lo = ComplexF64(1e308)
    hi = ComplexF64(1e308, 1e-100)
    @test !FFS._hermitian_pair_ok(lo, hi, d, d)
    @test FFS._hermitian_pair_ok(conj(hi), hi, d, d)
    @test conj(lo) != hi        # compact storage would lose the surviving 1e-100im

    function band2(A)
        ab = zeros(ComplexF64, 3 * 1 + 1, 2)
        for j in 1:2, i in max(1, j - 1):min(2, j + 1)
            ab[2 * 1 + 1 + i - j, j] = A[i, j]
        end
        return ab
    end

    A = ComplexF64[d lo; hi d]
    b = ComplexF64[1.0 + 2im, -3.0 + 4im]
    sol = copy(b)
    @test !FFS.gal_cholesky_solve!(band2(A), sol, 1, 1)
    @test sol == b
    @test_logs (:info, r"solving by LU") (@test FFS.gal_banded_solve!(
        band2(A), copy(b), 1, 1, "auto") == "LU")

    # Exact baseline tolerance boundary: fast path must reproduce `<= 1e-10 * sqrt(abs(a_ii)) * sqrt(abs(a_jj))`
    # bit-for-bit without squaring rounding drift.
    d_b = 1.0 + 3.0im
    t_b = 1e-10 * sqrt(abs(d_b)) * sqrt(abs(d_b))
    A_b = ComplexF64[d_b (0.25 + t_b * im); 0.25 d_b]
    b_b = ComplexF64[1.0, 2.0]
    sol_b = copy(b_b)
    @test FFS.gal_banded_solve!(band2(A_b), sol_b, 1, 1, "auto") == "cholesky"
    @test isapprox(real(sol_b[1]), 0.5333; atol=1e-3)
end

# With nx=4, cutoff=2 the interval-0 EXT2 cell reaches the regular axis boundary, so its
# big-solution drive puts a nonzero RHS on an identity (fixed) row even with ncoil == 0.  The
# streamed compact system must reject that (`ok == false`), and `galerkin_solve` must fall back to
# the full-band LU, whose Δ′ has to match a direct full-band assembly + LU solve.
@testset "Galerkin extension-cell boundary overlap falls back to full-band LU" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    GPEC = GeneralizedPerturbedEquilibrium
    template = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
    deck = TOML.parsefile(joinpath(template, "gpec.toml"))
    equil = GPEC.Equilibrium.PlasmaEquilibrium(
        GPEC.equilibrium_config(deck, template), GPEC.analytic_config(deck))

    alg = Galerkin(; nx=4, cutoff=2, rpec_flag=false)
    prob = ForceBalanceProblem(equil; nn=1, vac_flag=false, qlow=1.02, qhigh=1e3,
        delta_mlow=4, delta_mhigh=4, singfac_min=1e-6)
    ctrl, intr, equil, metric, mats, _, _ = FFS._prepare_solve(prob, alg; verbose=false)
    sings, psilow, psihigh = FFS.gal_resonant_surfaces(intr, equil)
    msing = length(sings)
    @test intr.npert == 1             # single toroidal mode
    @test msing == 1                  # single resonance inside the truncated domain

    # The same two-sided asymptotic data `_galerkin_solve` builds.
    asymps = FFS.GalSingAsymp[]
    for s in sings
        sing_order = ctrl.frobenius_order
        ar = FFS.compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=1.0, sing_order=sing_order)
        if ctrl.algorithm.frobenius_order_ceiling
            order = ctrl.frobenius_order + ceil(Int, 2 * real(ar.alpha[1]))
            if order > ctrl.frobenius_order
                sing_order = order
                ar = FFS.compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=1.0, sing_order=sing_order)
            end
        end
        al = FFS.compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=-1.0, sing_order=sing_order)
        push!(asymps, FFS.GalSingAsymp(ar, al))
    end

    mpert, np, nx = intr.numpert_total, FFS.GAL_NP, ctrl.algorithm.nx
    kl = mpert * (np + 1)
    ku = kl
    nsol = 2 * msing
    cell_mat = Array{ComplexF64}(undef, mpert, mpert, np + 1, np + 1)

    function workspace(ldab)
        intvl = [FFS.GalInterval(zeros(Float64, nx + 1), zeros(Float64, nx + 1),
                     [FFS.GalCell(mpert; alloc_mat=false) for _ in 1:nx]) for _ in 0:msing]
        ws = FFS.GalWorkspace("auto", nx, ctrl.algorithm.nq, np, 0, kl, ku, kl + 1, nsol, intvl,
            Matrix{ComplexF64}(undef, 0, 0), Matrix{ComplexF64}(undef, 0, 0),
            Matrix{ComplexF64}(undef, 0, 0))
        for ising in 0:msing
            FFS.gal_make_grid!(ws.intvl[ising+1], ising, msing, sings, intr.nlow, psilow, psihigh, ctrl)
        end
        FFS.gal_make_map!(ws, mpert)
        fixed = falses(ws.ndim)
        axis_map = ws.intvl[1].cells[1].map
        for ipert in 1:mpert
            fixed[axis_map[ipert, 1]] = true
        end
        edge_map = ws.intvl[msing+1].cells[ws.nx].map
        for ipert in 1:mpert
            fixed[edge_map[ipert, 4]] = true
        end
        ws.sol = zeros(ComplexF64, ws.ndim, nsol)
        ws.rhs = ws.sol
        ws.mat = zeros(ComplexF64, ldab, ws.ndim)
        return ws, fixed
    end

    # Compact streamed system: this is the configuration whose guard must fire.
    ws_compact, fixed_compact = workspace(kl + 1)
    ok_compact = FFS.gal_stream_arrays!(ws_compact, ctrl, equil, mats, intr, asymps, sings,
        intr.nlow, nothing, ws_compact.mat, ws_compact.sol, fixed_compact, cell_mat, false)
    @test !ok_compact

    # The public compact wrapper must surface that fallback signal instead of returning a
    # silently incomplete RHS.
    @test_throws ArgumentError FFS.gal_make_arrays!(ws_compact, ctrl, equil, mats, intr,
        asymps, sings, intr.nlow, nothing)

    # Full-band streamed assembly (the fallback path) solved directly by LU.
    ws_full, fixed_full = workspace(3 * kl + 1)
    @test FFS.gal_stream_arrays!(ws_full, ctrl, equil, mats, intr, asymps, sings,
        intr.nlow, nothing, ws_full.mat, ws_full.sol, fixed_full, cell_mat, true)
    FFS.gal_scaled_lu_solve!(ws_full.mat, ws_full.sol, ws_full.kl, ws_full.ku)

    delta = zeros(ComplexF64, nsol, 2 * msing)
    jsol = 0
    for ising in 0:msing, cell in ws_full.intvl[ising+1].cells
        cell.etype == FFS.GCT_RES || continue
        jsol += 1
        delta[:, jsol] .= ws_full.sol[cell.emap, :]
    end

    # The public solve must report the LU fallback and reproduce this direct full-band solution.
    result, dp, _ = FFS.galerkin_solve(ctrl, equil, mats, intr; wv=nothing)
    @test result.solver == "LU"
    @test dp.raw ≈ delta[1:(2 * msing), 1:(2 * msing)] rtol = 1e-12
end

@testset "Galerkin blocked BLAS-3 gal_zpbtrs_blocked! parity and boundaries" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    rng = Random.MersenneTwister(20261205)

    function make_spd_lower_band(rng, n::Int, kl::Int; diag_scale=1.0)
        AB = zeros(ComplexF64, kl + 1, n)
        for j in 1:n
            d = diag_scale isa AbstractVector ? diag_scale[j] : diag_scale
            # Diagonally dominant Hermitian lower band ensures Cholesky succeeds.
            AB[1, j] = ComplexF64(d * (2.0 * kl + 5.0 + 0.5 * sin(j)), 0.0)
            for off in 1:min(kl, n - j)
                s = sqrt(d * (diag_scale isa AbstractVector ? diag_scale[j + off] : diag_scale))
                AB[1 + off, j] = 0.25 * s * ComplexF64(randn(rng), randn(rng))
            end
        end
        @assert FFS.gal_zpbtrf!(AB, kl)
        return AB
    end

    # Randomized cases covering exact block multiples, partial last blocks, ndim < kl,
    # nrhs == 1, single-element systems, and multi-column threaded solves.
    cases = [
        (ndim=1, kl=1, nrhs=1),
        (ndim=1, kl=4, nrhs=3),
        (ndim=5, kl=12, nrhs=4),      # ndim < kl
        (ndim=17, kl=5, nrhs=1),      # nrhs == 1, partial last block
        (ndim=24, kl=6, nrhs=7),      # exact multiple
        (ndim=67, kl=16, nrhs=13),    # multi-block + partial last block
        (ndim=128, kl=32, nrhs=19),   # realistic multi-block width
    ]
    for c in cases
        AB = make_spd_lower_band(rng, c.ndim, c.kl)
        B0 = randn(rng, ComplexF64, c.ndim, c.nrhs)
        B_lap = copy(B0)
        B_blk = copy(B0)
        B_par = copy(B0)
        FFS._gal_zpbtrs_lapack!(AB, c.kl, B_lap)
        FFS.gal_zpbtrs_blocked!(AB, c.kl, B_blk)
        FFS.gal_zpbtrs!(AB, c.kl, B_par)
        @test norm(B_blk - B_lap) / norm(B_lap) < 1e-14
        @test norm(B_par - B_lap) / norm(B_lap) < 1e-14
    end

    # Ill-conditioned diagonal scaling (8 decades) matches LAPACK reference within 1e-14.
    let n = 45, kl = 12, nrhs = 6
        scales = [10.0^(-4.0 + 8.0 * (j - 1) / (n - 1)) for j in 1:n]
        AB = make_spd_lower_band(rng, n, kl; diag_scale=scales)
        B0 = randn(rng, ComplexF64, n, nrhs)
        B_lap = copy(B0); B_blk = copy(B0)
        FFS._gal_zpbtrs_lapack!(AB, kl, B_lap)
        FFS.gal_zpbtrs_blocked!(AB, kl, B_blk)
        @test norm(B_blk - B_lap) / norm(B_lap) < 1e-14
    end

    # Vector RHS (nrhs == 1 as 1D StridedVector) and non-unit-stride view fallback.
    let n = 29, kl = 8
        AB = make_spd_lower_band(rng, n, kl)
        b_vec = randn(rng, ComplexF64, n)
        v_lap = copy(b_vec); v_blk = copy(b_vec)
        FFS._gal_zpbtrs_lapack!(AB, kl, v_lap)
        FFS.gal_zpbtrs_blocked!(AB, kl, v_blk)
        @test norm(v_blk - v_lap) / norm(v_lap) < 1e-14

        B_pad = randn(rng, ComplexF64, 2n, 3)
        B_view = @view B_pad[1:2:end, :]
        B_ref = Matrix{ComplexF64}(B_view)
        FFS._gal_zpbtrs_lapack!(AB, kl, B_ref)
        FFS.gal_zpbtrs_blocked!(AB, kl, B_view)
        @test norm(B_view - B_ref) / norm(B_ref) < 1e-14
    end

    # kl == 0 (pure diagonal), including extreme magnitudes that would overflow abs2(d).
    let n = 8, nrhs = 3
        AB = zeros(ComplexF64, 1, n)
        for j in 1:n
            AB[1, j] = ComplexF64(1.0 + 0.3 * j, 0.0)
        end
        B0 = randn(rng, ComplexF64, n, nrhs)
        B_lap = copy(B0); B_blk = copy(B0)
        FFS._gal_zpbtrs_lapack!(AB, 0, B_lap)
        FFS.gal_zpbtrs_blocked!(AB, 0, B_blk)
        @test norm(B_blk - B_lap) / norm(B_lap) < 1e-14

        # Extreme-scale diagonal: sequential division by d and conj(d) avoids d^2 overflow/underflow.
        AB_ext = ComplexF64[1e200 1e-200]
        b_ext = ComplexF64[2e200 + 4e200im, 3e-200 - 5e-200im]
        FFS.gal_zpbtrs_blocked!(AB_ext, 0, b_ext)
        @test all(isfinite, b_ext)
        @test b_ext[1] ≈ (2.0 + 4.0im) * 1e-200 rtol = 1e-14
        @test b_ext[2] ≈ (3.0 - 5.0im) * 1e200 rtol = 1e-14
    end

    # Empty dimensions are clean no-ops; mismatched shapes throw.
    @test FFS.gal_zpbtrs_blocked!(zeros(ComplexF64, 3, 0), 2, zeros(ComplexF64, 0, 2)) == zeros(ComplexF64, 0, 2)
    @test FFS.gal_zpbtrs_blocked!(zeros(ComplexF64, 3, 4), 2, zeros(ComplexF64, 4, 0)) == zeros(ComplexF64, 4, 0)
    @test_throws ArgumentError FFS.gal_zpbtrs_blocked!(zeros(ComplexF64, 2, 4), -1, zeros(ComplexF64, 4, 2))
    @test_throws DimensionMismatch FFS.gal_zpbtrs_blocked!(zeros(ComplexF64, 2, 4), 2, zeros(ComplexF64, 4, 2))
    @test_throws DimensionMismatch FFS.gal_zpbtrs_blocked!(zeros(ComplexF64, 3, 4), 2, zeros(ComplexF64, 5, 2))
end

@testset "GalerkinAssembly strict Hermitian fast-pass, fallback boundary, and typed barrier" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    GPEC = GeneralizedPerturbedEquilibrium
    rng = Random.MersenneTwister(20261210)

    template = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
    deck = TOML.parsefile(joinpath(template, "gpec.toml"))
    equil = GPEC.Equilibrium.PlasmaEquilibrium(
        GPEC.equilibrium_config(deck, template), GPEC.analytic_config(deck))
    alg = Galerkin(; nx=16, rpec_flag=true)
    prob = ForceBalanceProblem(equil; nn=1, vac_flag=false, qlow=1.02, qhigh=1e3,
        delta_mlow=2, delta_mhigh=2, singfac_min=1e-6)
    ctrl, intr, equil, _, mats, _, _ = FFS._prepare_solve(prob, alg; verbose=false)
    sings, psilow, psihigh = FFS.gal_resonant_surfaces(intr, equil)
    msing = length(sings)
    @test msing >= 1
    N = intr.numpert_total

    # Ideal mats pass the strict 1e-14 knot Hermitian pre-check.
    @test FFS._mats_knots_strictly_hermitian(mats, nothing, equil.profiles)

    # gal_gauss_quad! hermitian=true matches hermitian=false to machine precision.
    nodes, weights = FFS.gausslobatto(ctrl.algorithm.nq + 1)
    cell = FFS.GalCell(N; alloc_mat=false)
    cell.x = (0.15, 0.25)
    cm_full = Array{ComplexF64}(undef, N, N, FFS.GAL_NP + 1, FFS.GAL_NP + 1)
    cm_herm = Array{ComplexF64}(undef, N, N, FFS.GAL_NP + 1, FFS.GAL_NP + 1)
    FFS.gal_gauss_quad!(cell, mats, equil.profiles, intr, nodes, weights, false;
        cell_mat=cm_full, hermitian=false)
    FFS.gal_gauss_quad!(cell, mats, equil.profiles, intr, nodes, weights, false;
        cell_mat=cm_herm, hermitian=true, fill_upper=true)
    @test norm(cm_herm - cm_full) / norm(cm_full) < 1e-14

    # Perturbing G_spline knots beyond 1e-14 must disable the strict fast-pass and engage the
    # exact per-cell _hermitian_pair_ok fallback: a 1e-12 skew perturbation stays below the 1e-10
    # cell tolerance (accepted), while a 1e-7 skew perturbation exceeds it (rejected).
    asymps = FFS.GalSingAsymp[]
    for s in sings
        ar = FFS.compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=1.0, sing_order=ctrl.frobenius_order)
        al = FFS.compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=-1.0, sing_order=ctrl.frobenius_order)
        push!(asymps, FFS.GalSingAsymp(ar, al))
    end
    function make_ws()
        nx = ctrl.algorithm.nx
        kl = N * (FFS.GAL_NP + 1)
        nsol = 2 * msing + N
        intvl = [FFS.GalInterval(zeros(Float64, nx + 1), zeros(Float64, nx + 1),
                     [FFS.GalCell(N; alloc_mat=false) for _ in 1:nx]) for _ in 0:msing]
        ws = FFS.GalWorkspace("auto", nx, ctrl.algorithm.nq, FFS.GAL_NP, 0, kl, kl, kl + 1, nsol, intvl,
            Matrix{ComplexF64}(undef, 0, 0), Matrix{ComplexF64}(undef, 0, 0),
            Matrix{ComplexF64}(undef, 0, 0))
        for ising in 0:msing
            FFS.gal_make_grid!(ws.intvl[ising+1], ising, msing, sings, intr.nlow, psilow, psihigh, ctrl)
        end
        FFS.gal_make_map!(ws, N)
        fixed = falses(ws.ndim)
        for ipert in 1:N
            fixed[ws.intvl[1].cells[1].map[ipert, 1]] = true
            fixed[ws.intvl[msing+1].cells[ws.nx].map[ipert, 4]] = true
        end
        ws.sol = zeros(ComplexF64, ws.ndim, nsol)
        ws.rhs = ws.sol
        ws.mat = zeros(ComplexF64, kl + 1, ws.ndim)
        return ws, fixed
    end
    function mats_with_skew_G(eps_skew::Float64)
        Gy = copy(mats.ideal.G_spline.y)
        gscale = maximum(abs, Gy)
        # Add skew-Hermitian coupling (i=1, j=2) across all knots so G(x) is uniformly non-Hermitian.
        for k in axes(Gy, 1)
            Gy[k, (2 - 1) * N + 1] += eps_skew * gscale
            Gy[k, (1 - 1) * N + 2] -= eps_skew * gscale
        end
        new_G = FFS.cubic_interp(collect(mats.ideal.G_spline.cache.x), FFS.Series(Gy); extrap=FFS.ExtendExtrap())
        ideal = mats.ideal
        new_ideal = FFS.IdealMatrices(;
            A_spline=ideal.A_spline, B_spline=ideal.B_spline, C_spline=ideal.C_spline,
            D_spline_prim=ideal.D_spline_prim, E_spline_prim=ideal.E_spline_prim, H_spline=ideal.H_spline,
            F_spline_prim=ideal.F_spline_prim, F_spline_lower=ideal.F_spline_lower, F_spline_gal=ideal.F_spline_gal,
            G_spline=new_G, K_spline=ideal.K_spline, J_spline=ideal.J_spline)
        return FFS.MatrixSplines(new_ideal, mats.kinetic, Ref(1))
    end

    # Mild 1e-12 skew: fails 1e-14 knot pre-check, passes exact per-cell 1e-10 fallback.
    mats_mild = mats_with_skew_G(1e-12)
    @test !FFS._mats_knots_strictly_hermitian(mats_mild, nothing, equil.profiles)
    ws_mild, fixed_mild = make_ws()
    @test FFS.gal_stream_arrays!(ws_mild, ctrl, equil, mats_mild, intr, asymps, sings,
        intr.nlow, nothing, ws_mild.mat, ws_mild.sol, fixed_mild, copy(cm_full), false)

    # Strong 1e-7 skew: fails 1e-14 knot pre-check AND fails exact per-cell _hermitian_pair_ok fallback.
    mats_bad = mats_with_skew_G(1e-7)
    @test !FFS._mats_knots_strictly_hermitian(mats_bad, nothing, equil.profiles)
    ws_bad, fixed_bad = make_ws()
    @test !FFS.gal_stream_arrays!(ws_bad, ctrl, equil, mats_bad, intr, asymps, sings,
        intr.nlow, nothing, ws_bad.mat, ws_bad.sol, fixed_bad, copy(cm_full), false)

    # Non-Hermitian edge vacuum matrix must also disable the fast-pass, including multi-scale
    # diagonal imaginary skew and multi-scale G_spline skew hidden below 1e-14 * max_abs.
    wv_bad = Matrix{ComplexF64}(I, N, N)
    wv_bad[1, 2] = 1e-12
    @test !FFS._mats_knots_strictly_hermitian(mats, wv_bad, equil.profiles)

    wv_ms_diag = Matrix{ComplexF64}(I, N, N)
    wv_ms_diag[N, N] = 1e10
    wv_ms_diag[1, 1] = 1.0 + 1e-5im
    @test !FFS._mats_knots_strictly_hermitian(mats, wv_ms_diag, equil.profiles)

    let Gy_ms = copy(mats.ideal.G_spline.y)
        for k in axes(Gy_ms, 1)
            Gy_ms[k, (N - 1) * N + N] = 1e10
            Gy_ms[k, (1 - 1) * N + 1] = 1.0
            Gy_ms[k, (2 - 1) * N + 2] = 1.0
            Gy_ms[k, (2 - 1) * N + 1] = 1e-5
            Gy_ms[k, (1 - 1) * N + 2] = -1e-5
        end
        new_G = FFS.cubic_interp(collect(mats.ideal.G_spline.cache.x), FFS.Series(Gy_ms); extrap=FFS.ExtendExtrap())
        ideal = mats.ideal
        mats_ms = FFS.MatrixSplines(
            FFS.IdealMatrices(; A_spline=ideal.A_spline, B_spline=ideal.B_spline, C_spline=ideal.C_spline,
                D_spline_prim=ideal.D_spline_prim, E_spline_prim=ideal.E_spline_prim, H_spline=ideal.H_spline,
                F_spline_prim=ideal.F_spline_prim, F_spline_lower=ideal.F_spline_lower, F_spline_gal=ideal.F_spline_gal,
                G_spline=new_G, K_spline=ideal.K_spline, J_spline=ideal.J_spline),
            mats.kinetic, Ref(1))
        @test !FFS._mats_knots_strictly_hermitian(mats_ms, nothing, equil.profiles)
    end
    let Gy_diag = copy(mats.ideal.G_spline.y)
        for k in axes(Gy_diag, 1)
            Gy_diag[k, (N - 1) * N + N] = 1e10
            Gy_diag[k, (1 - 1) * N + 1] = 1.0 + 1e-5im
        end
        new_G = FFS.cubic_interp(collect(mats.ideal.G_spline.cache.x), FFS.Series(Gy_diag); extrap=FFS.ExtendExtrap())
        ideal = mats.ideal
        mats_diag = FFS.MatrixSplines(
            FFS.IdealMatrices(; A_spline=ideal.A_spline, B_spline=ideal.B_spline, C_spline=ideal.C_spline,
                D_spline_prim=ideal.D_spline_prim, E_spline_prim=ideal.E_spline_prim, H_spline=ideal.H_spline,
                F_spline_prim=ideal.F_spline_prim, F_spline_lower=ideal.F_spline_lower, F_spline_gal=ideal.F_spline_gal,
                G_spline=new_G, K_spline=ideal.K_spline, J_spline=ideal.J_spline),
            mats.kinetic, Ref(1))
        @test !FFS._mats_knots_strictly_hermitian(mats_diag, nothing, equil.profiles)
    end

    # Typed Dirichlet elimination barrier allocates zero bytes.
    let ndim = 64, bw = 8, nsol = 10, nfixed = 4
        sol_d = randn(rng, ComplexF64, ndim, nsol)
        bcoup_d = randn(rng, ComplexF64, 2 * bw + 1, nfixed)
        nzf = [ndim - 3, ndim - 2, ndim - 1, ndim]
        sol_ref = copy(sol_d)
        function _measure_dirichlet_alloc(s1, s2, bc, nz, b, nd)
            GeneralizedPerturbedEquilibrium.ForceFreeStates._eliminate_dirichlet_columns!(s1, bc, nz, b, nd)
            return @allocated GeneralizedPerturbedEquilibrium.ForceFreeStates._eliminate_dirichlet_columns!(s2, bc, nz, b, nd)
        end
        @test _measure_dirichlet_alloc(sol_ref, sol_d, bcoup_d, nzf, bw, ndim) == 0
        @test sol_d == sol_ref
    end
end
