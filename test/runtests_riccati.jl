using LinearAlgebra, Logging, Random, TOML

const FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates

# A fixture (Solovev by default) prepared as solve prepares it, up to the integration. Each integration mutates its
# intr (sing[s].delta_prime etc.), so every run takes a freshly prepared one.
function prepared_solovev(; fixture="regression_solovev_ideal_example", integrator="Riccati", singfac_min=nothing, nchunks=0, over=Dict{String,Any}())
    GPEC = GeneralizedPerturbedEquilibrium
    ex = joinpath(@__DIR__, "test_data", fixture)
    inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
    # The fixture's [Forward] tolerance drives both integrators; the Riccati control also carries the chunking.
    inputs["ForceFreeStates"]["integrator"] = integrator
    if integrator == "Riccati"
        inputs["Riccati"] = delete!(pop!(inputs, "Forward"), "renorm_threshold")
        inputs["Riccati"]["nchunks"] = nchunks
    end
    singfac_min === nothing || (inputs["ForceFreeStates"]["singfac_min"] = singfac_min)
    merge!(inputs["ForceFreeStates"], over)
    equil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(inputs, ex), GPEC.analytic_config(inputs))
    prob = GPEC.ForceBalanceProblem(equil; GPEC.force_balance_keywords(inputs, ex)...)
    ctrl, intr, equil, metric, mats = GPEC._prepare_solve(prob, GPEC.force_balance_algorithm(inputs))
    return ctrl, intr, equil, metric, mats
end

# Free-boundary energy eigenvalues of a Solovev fixture, crossing each surface at `singfac_min`.
function solovev_energies(integrator, singfac_min; fixture="regression_solovev_ideal_example")
    ctrl, intr, equil, _, mats = prepared_solovev(; fixture, integrator, singfac_min)
    odet = first(FFS.eulerlagrange_integration(ctrl, equil, mats, intr))
    return FFS.free_run(odet, ctrl, equil, mats, intr).et
end

@testset "Riccati Integration Tests" begin

    # ── Pure matrix unit tests — no equilibrium needed ────────────────────────

    @testset "renormalize_riccati_inplace!" begin
        N = 4
        # Build a random (U₁, U₂) pair and verify renorm gives S = U₁·U₂⁻¹ with U₂_new = I
        rng = [1.0+0.5im 0.2im 0.1 0.3im;
            0.0 1.2+0.1im 0.0im 0.2;
            0.1+0.1im 0.0 0.9+0.3im 0.1im;
            0.0im 0.2 0.0 1.1+0.2im]
        U1 = rng .+ 0.5 * I(N)
        U2 = 0.5 * rng .+ I(N)  # near-identity to ensure invertibility

        u = zeros(ComplexF64, N, N, 2)
        u[:, :, 1] .= U1
        u[:, :, 2] .= U2

        S_expected = U1 / U2  # = U₁ · U₂⁻¹

        FFS.renormalize_riccati_inplace!(u, N)

        @test u[:, :, 2] ≈ I(N)
        @test u[:, :, 1] ≈ S_expected rtol = 1e-12
    end

    @testset "renormalize_riccati_inplace! idempotent" begin
        N = 3
        # If U₂ = I already, renorm should leave u unchanged
        S = [1.0+0.5im 0.2im 0.1;
            0.0im 1.2+0.1im 0.0;
            0.1+0.1im 0.0 0.9+0.3im]
        u = zeros(ComplexF64, N, N, 2)
        u[:, :, 1] .= S
        u[:, :, 2] .= I(N)

        FFS.renormalize_riccati_inplace!(u, N)

        @test u[:, :, 2] ≈ I(N)
        @test u[:, :, 1] ≈ S rtol = 1e-12
    end

    # ── Shared Solovev setup ──────────────────────────────────────────────────
    #
    # equil (Grad-Shafranov solve) and mats (metric matrices) are expensive and
    # immutable after construction — built ONCE and shared across all tests below.
    # intr is cheap to (re)initialize but is mutated by each integration run
    # (sing[s].delta_prime etc.), so a fresh copy is made for each integration.

    ctrl, intr_ric, equil, metric, mats = prepared_solovev()
    N = intr_ric.numpert_total

    odet_ric = first(FFS.riccati_eulerlagrange_integration(ctrl, equil, mats, intr_ric))

    # ─────────────────────────────────────────────────────────────────────────

    @testset "energy does not depend on the crossing distance" begin
        et_far = solovev_energies("Riccati", 1e-3)
        et_near = solovev_energies("Riccati", 1e-5)
        @test isapprox(et_far[1], et_near[1]; rtol=1e-6)
        # Forward crosses the same way, so it gives the same energy at either distance.
        @test isapprox(solovev_energies("Forward", 1e-3)[1], et_far[1]; rtol=1e-6)
        @test isapprox(solovev_energies("Forward", 1e-5)[1], et_far[1]; rtol=1e-6)
    end

    @testset "surface with two resonances" begin
        fixture = "regression_solovev_ideal_example_multi_n"
        et_far = solovev_energies("Riccati", 1e-3; fixture)
        et_near = solovev_energies("Riccati", 1e-5; fixture)
        et_forward = solovev_energies("Forward", 1e-3; fixture)
        # The least-stable multi-n eigenvalue is near marginal, so its relative tolerances are looser.
        @test isapprox(et_far[1], et_near[1]; rtol=1e-4)
        @test isapprox(et_far[1], et_forward[1]; rtol=1e-4)
    end

    @testset "stored solution" begin
        # Every solver step of every chunk is stored, in increasing ψ, ending at the edge state.
        @test odet_ric.step == length(odet_ric.psi_store) == size(odet_ric.u_store, 4)
        @test all(diff(odet_ric.psi_store) .> 0)
        @test odet_ric.u_store[:, :, :, end] ≈ odet_ric.u

        # Each stored column is a solution: integrated directly from one stored node it lands on the next.
        psi = odet_ric.psi_store
        for k in (1, odet_ric.step ÷ 4, odet_ric.step ÷ 2, odet_ric.step - 1)
            any(s -> psi[k] < s.psifac < psi[k+1], intr_ric.sing) && continue
            params = (ctrl, equil, mats, intr_ric, FFS.OdeState(N, 1, 1, 0), FFS.IntegrationChunk(psi[k], psi[k+1], false, 0, 1))
            direct = FFS.solve_el(FFS.ODEProblem(FFS.sing_der!, odet_ric.u_store[:, :, :, k], (psi[k], psi[k+1]), params),
                ctrl.algorithm.eulerlagrange_tolerance).u[end]
            @test isapprox(direct, odet_ric.u_store[:, :, :, k+1]; rtol=1e-5)
        end

        # Inside the crossing distance of each surface the stored states come from its asymptotic series, and they
        # continue the integrated solution: integrating from where the integration stopped lands on the first of them.
        for s in intr_ric.sing
            near = findall(p -> abs(p - s.psifac) < (1 - 1e-9) * ctrl.singfac_min / abs(s.n[1] * s.q1), psi)
            @test length(near) == 2 * ctrl.crossing_fill_points
            k = first(near) - 1
            params = (ctrl, equil, mats, intr_ric, FFS.OdeState(N, 1, 1, 0), FFS.IntegrationChunk(psi[k], psi[k+1], false, 0, 1))
            direct = FFS.solve_el(FFS.ODEProblem(FFS.sing_der!, odet_ric.u_store[:, :, :, k], (psi[k], psi[k+1]), params),
                ctrl.algorithm.eulerlagrange_tolerance).u[end]
            @test isapprox(direct, odet_ric.u_store[:, :, :, k+1]; rtol=1e-5)
        end

        # They are the solutions Forward stores: scaled to a unit edge displacement, ξ and its conjugate momentum
        # agree at the nodes the two integrators share, which lie on each side of every surface.
        function edge_scaled(integrator)
            ctrl, intr, equil, _, mats = prepared_solovev(; integrator)
            odet = first(FFS.eulerlagrange_integration(ctrl, equil, mats, intr))
            edge = odet.u_store[:, :, 1, odet.step]
            return odet, intr, [cat(odet.u_store[:, :, 1, k] / edge, odet.u_store[:, :, 2, k] / edge; dims=3) for k in 1:odet.step]
        end
        ric, intr, state_ric = edge_scaled("Riccati")
        fwd, _, state_fwd = edge_scaled("Forward")
        shared = [(findfirst(==(p), ric.psi_store), k) for (k, p) in enumerate(fwd.psi_store[1:fwd.step]) if p in ric.psi_store]
        @test length(shared) >= 2 * intr.msing
        for component in 1:2
            @test maximum(norm(state_ric[i][:, :, component] - state_fwd[k][:, :, component]) / norm(state_fwd[k][:, :, component]) for (i, k) in shared) < 1e-4
        end
    end

    # Note: a Solovev per-surface Δ' regression testset previously lived here,
    # exercising the (1 - ca_l[res,res,2]) / (4π²·psio) calculation from the
    # Riccati path. Per-surface Δ' is now treated as a stub (left in the code
    # for future work but de-emphasized): not reported, not output, and not
    # regression-tested on any actual equilibrium. The canonical Δ' is the
    # STRIDE BVP Δ' matrix (see runtests_parallel_integration.jl).

    @testset "Riccati end state has U₂ ≈ I" begin
        # The edge state is reduced to the canonical Riccati form (S, I).
        @test odet_ric.u[:, :, 2] ≈ I(N) rtol = 1e-10
    end

    @testset "Δ′ does not depend on the chunk layout" begin
        # The TJ fixture has a well-conditioned Δ′; the smallest layout has two chunks per segment.
        function delta_prime(nchunks)
            ctrl, intr, equil, _, mats = prepared_solovev(; fixture="regression_tj_ideal_example", nchunks)
            odet, riccati = FFS.riccati_eulerlagrange_integration(ctrl, equil, mats, intr)
            wv = FFS.free_run(odet, ctrl, equil, mats, intr).wv
            result, _ = FFS.compute_delta_prime_matrix(intr, riccati.propagators, riccati.chunks, riccati.columns.axis_state; wv, psio=equil.psio)
            return result.matrix, riccati.chunks
        end
        dp_auto, chunks_auto = delta_prime(0)
        dp_few, chunks_few = delta_prime(1)
        @test length(chunks_few) < length(chunks_auto)
        @test !isempty(dp_auto) && all(isfinite, dp_auto)
        @test isapprox(dp_few, dp_auto; rtol=1e-4)
    end

    @testset "a surface whose small solution the tolerance cannot resolve is named" begin
        function surface_warnings(fixture)
            ctrl, intr, equil, _, mats = prepared_solovev(; fixture)
            _, riccati = FFS.riccati_eulerlagrange_integration(ctrl, equil, mats, intr)
            return () -> FFS.warn_unresolved_surfaces(riccati.bases, intr.sing[1:intr.msing], ctrl.algorithm.eulerlagrange_tolerance)
        end
        @test_logs (:warn, r"big solution is .* times the small one") match_mode = :any surface_warnings("regression_solovev_ideal_example")()
        @test_logs min_level = Logging.Warn surface_warnings("regression_tj_ideal_example")()
    end

    @testset "the Δ′ solutions on the stored grid" begin
        ctrl, intr, equil, _, mats = prepared_solovev(; fixture="regression_tj_ideal_example")
        odet, riccati = FFS.riccati_eulerlagrange_integration(ctrl, equil, mats, intr)
        wv = FFS.free_run(odet, ctrl, equil, mats, intr).wv
        delta_prime, coefficients = FFS.compute_delta_prime_matrix(intr, riccati.propagators, riccati.chunks, riccati.columns.axis_state; wv, psio=equil.psio)
        basis = FFS.outer_solution_basis(coefficients, riccati.propagators, riccati.chunks, riccati.columns, riccati.bases, intr.sing, equil, mats,
            FFS.ModeIndices(intr), FFS.crossing_fill_fractions(ctrl))
        N, msing = intr.numpert_total, intr.msing
        ideal = (2msing+1):(2msing+N)
        @test basis.psi == odet.psi_store && size(basis.xi) == size(basis.xi_deriv) == size(basis.xi_cut) == (N, odet.step, 2msing + N)
        # The Δ_EF solutions carry no big solution and a unit edge displacement: the ideal solution, which the
        # integrator's own columns give when scaled the same way.
        @test basis.xi[:, end, ideal] ≈ I(N)
        edge = odet.u_store[:, :, 1, end]
        @test all(k -> isapprox(basis.xi[:, k, ideal], odet.u_store[:, :, 1, k] / edge; rtol=1e-6), 1:odet.step)
        # The cut solution differs from the solution only next to the surfaces, where it is what remains of the
        # resonant harmonic once the leading big and small terms are gone.
        for (j, s) in enumerate(intr.sing)
            lo, hi = basis.cut_range[j, :]
            @test lo < s.psifac < hi
            ires = 1 + s.m[1] - intr.mlow
            right = findfirst(>(s.psifac), basis.psi)
            @test abs(basis.xi_cut[ires, right, 2j]) < 1e-2 * abs(basis.xi[ires, right, 2j])
            @test abs(basis.xi_cut[ires, right-1, 2j-1]) < 1e-2 * abs(basis.xi[ires, right-1, 2j-1])
        end
        outside = [all(j -> !(basis.cut_range[j, 1] <= p <= basis.cut_range[j, 2]), 1:msing) for p in basis.psi]
        @test any(outside) && basis.xi_cut[:, outside, :] == basis.xi[:, outside, :]
    end

    @testset "truncation at the edge energy peak" begin
        # The chunks, their propagators and the Δ′ system follow the edge to the peak.
        ctrl, intr, equil, _, mats = prepared_solovev(; over=Dict{String,Any}("truncate_at_dW_peak" => true))
        odet, riccati = FFS.riccati_eulerlagrange_integration(ctrl, equil, mats, intr)
        (; propagators, chunks) = riccati
        axis_state = riccati.columns.axis_state
        @test intr.psilim == odet.psi_store[end] == chunks[end].psi_end
        @test length(propagators) == length(chunks) && count(c -> c.needs_crossing, chunks) == intr.msing
        @test odet.u_store[:, :, :, end] ≈ odet.u
        free = FFS.free_run(odet, ctrl, equil, mats, intr)
        @test isfinite(free.et[1])
        # The Δ′ system reproduces the plasma response of the axis-to-edge products, and says so when it does not.
        delta_prime, coefficients = @test_logs min_level = Logging.Warn FFS.compute_delta_prime_matrix(intr, propagators, chunks, axis_state;
            wv=free.wv, wp=free.wp, psio=equil.psio)
        @test size(delta_prime.matrix) == (intr.msing, intr.msing) && all(isfinite, delta_prime.matrix)
        @test size(delta_prime.coil) == (2 * intr.msing, intr.numpert_total)
        basis = FFS.outer_solution_basis(
            coefficients,
            propagators,
            chunks,
            riccati.columns,
            riccati.bases,
            intr.sing,
            equil,
            mats,
            FFS.ModeIndices(intr),
            FFS.crossing_fill_fractions(ctrl)
        )
        @test basis.psi == odet.psi_store && all(isfinite, basis.xi)
        @test_logs (:warn, r"differs from the axis-to-edge one") FFS.compute_delta_prime_matrix(intr, propagators, chunks, axis_state;
            wv=free.wv, wp=1.01 .* free.wp, psio=equil.psio)
    end

    @testset "pooled chunk propagators are bit-exact and never alias" begin
        # The pooled path reuses one integrator per direction across chunks; the reference path solves
        # each chunk from scratch with the backward-compatible no-pool `chunk_propagator`.
        ctrl, intr, equil, _, mats = prepared_solovev(; fixture="regression_tj_ideal_example")
        odet = FFS._initialize_parallel_odet(ctrl, equil, mats, intr)
        chunks = FFS.balance_integration_chunks(
            FFS.chunk_el_integration_bounds(odet, ctrl, intr; bidirectional=true), ctrl, intr)
        bases = FFS.asymptotic_bases(chunks, ctrl, equil, mats, intr)
        modes = FFS.ModeIndices(intr)
        rtol = ctrl.algorithm.eulerlagrange_tolerance
        @test any(c -> c.direction == 1, chunks)
        @test any(c -> c.direction == -1, chunks)

        FFS._reset_riccati_reinit_hits!()
        pooled = FFS.chunk_propagators(chunks, bases, rtol, equil, mats, modes)
        @test FFS._RICCATI_REINIT_HITS[] > 0

        for i in eachindex(chunks)
            u0 = FFS.propagator_start(chunks, i, bases, modes.numpert_total)
            ref = FFS.chunk_propagator(chunks[i], u0, rtol, equil, mats, modes)
            @test pooled[i].psi == ref.psi
            @test pooled[i].u == ref.u
            @test length(pooled[i].steps) == length(ref.steps)
            @test all(k -> pooled[i].steps[k] == ref.steps[k], eachindex(ref.steps))
        end

        # Reusing one pool must hand back owned arrays, never views into the integrator's solution.
        pool = FFS._RiccatiIntegratorPool()
        for direction in (1, -1)
            i = findfirst(c -> c.direction == direction, chunks)
            i === nothing && continue
            u0 = FFS.propagator_start(chunks, i, bases, modes.numpert_total)
            first_prop = FFS.chunk_propagator(chunks[i], u0, rtol, equil, mats, modes, pool)
            second_prop = FFS.chunk_propagator(chunks[i], u0, rtol, equil, mats, modes, pool)
            @test first_prop.psi == second_prop.psi
            @test first_prop.u == second_prop.u
            @test first_prop.psi !== second_prop.psi
            @test first_prop.u !== second_prop.u
            @test all(k -> first_prop.steps[k] == second_prop.steps[k], eachindex(first_prop.steps))
            @test all(k -> first_prop.steps[k] !== second_prop.steps[k], eachindex(first_prop.steps))
        end
    end

    @testset "banded DeltaPrimeBVP matches dense reference across msing, edge-BC, and singular fallback" begin
        rng = Random.MersenneTwister(20261208)
        @test FFS._use_dense_bvp(2, 32)
        @test FFS._use_dense_bvp(1, 85)
        @test !FFS._use_dense_bvp(1, 86)  # dense matrix exceeds 4 MiB
        @test !FFS._use_dense_bvp(4, 8)   # narrow band

        # msing == 0 empty boundary returns cleanly shaped empty arrays.
        bvp0 = FFS._assemble_bvp_banded(Matrix{ComplexF64}[], Matrix{ComplexF64}[], zeros(ComplexF64, 6, 3),
            Int[], 0, 3, Matrix{ComplexF64}(I, 3, 3), 1.0)
        dp0, dpr0, dps0 = FFS._solve_bvp_banded_pest3(bvp0)
        @test size(dp0) == (0, 0) && size(dpr0) == (0, 0) && size(dps0) == (6, 0)
        def0, defs0 = FFS._solve_bvp_banded_delta_ef(bvp0)
        @test size(def0) == (0, 3) && size(defs0) == (6, 3)

        # Randomized property tests across msing ∈ {1, 3, 5}, with and without vacuum edge (wv).
        for (msing, N, use_wv) in ((1, 1, true), (1, 6, false), (1, 8, true), (3, 10, true), (3, 10, false), (5, 16, true), (5, 16, false))
            eps_pert = 0.02 / sqrt(N)
            uShootR = [Matrix{ComplexF64}(I, 2N, 2N) .+ eps_pert * randn(rng, ComplexF64, 2N, 2N) for _ in 1:msing]
            uShootL = [Matrix{ComplexF64}(I, 2N, 2N) .+ eps_pert * randn(rng, ComplexF64, 2N, 2N) for _ in 1:msing]
            uAxis = [Matrix{ComplexF64}(I, N, N); eps_pert * randn(rng, ComplexF64, N, N)]
            ipert_all = [clamp(mod1(2 * j + 1, N), 1, N) for j in 1:msing]
            C = randn(rng, ComplexF64, N, N)
            wv = use_wv ? (0.5 * (C' * C + (C' * C)') ./ N + 2.0 * I) : nothing
            psio = 1.15

            M_dense, col_edge = FFS._assemble_bvp(uShootR, uShootL, uAxis, ipert_all, msing, N, wv, psio)
            dp_ref, dpr_ref, dps_ref = FFS._solve_bvp_and_combine_pest3(M_dense, msing, N, ipert_all, false)

            bvp = FFS._assemble_bvp_banded(uShootR, uShootL, uAxis, ipert_all, msing, N, wv, psio)
            @test bvp.kl <= 3 * N && bvp.ku <= 3 * N
            dp_b, dpr_b, dps_b = FFS._solve_bvp_banded_pest3(bvp)

            @test norm(dp_b - dp_ref) / max(norm(dp_ref), 1e-30) < 1e-14
            @test norm(dpr_b - dpr_ref) / max(norm(dpr_ref), 1e-30) < 1e-14
            @test norm(dps_b - dps_ref) / max(norm(dps_ref), 1e-30) < 1e-14

            if use_wv
                def_ref, defs_ref = FFS._solve_bvp_delta_ef(M_dense, col_edge, msing, N, ipert_all)
                def_b, defs_b = FFS._solve_bvp_banded_delta_ef(bvp)
                @test norm(def_b - def_ref) / max(norm(def_ref), 1e-30) < 1e-14
                @test norm(defs_b - defs_ref) / max(norm(defs_ref), 1e-30) < 1e-14
                # Dirichlet edge condition: edge coefficients equal identity.
                @test defs_b[col_edge, :] == Matrix{ComplexF64}(I, N, N)
            else
                @test_throws ArgumentError FFS._solve_bvp_banded_delta_ef(bvp)
            end
        end

        # Singular BVP fallback: rank-deficient uAxis triggers gbtrf! info > 0 -> dense pinv fallback
        # with matching warning and < 1e-13 agreement against dense _solve_bvp_and_combine_pest3.
        let msing = 2, N = 4
            uShootR = [Matrix{ComplexF64}(I, 2N, 2N) .+ 0.05 * randn(rng, ComplexF64, 2N, 2N) for _ in 1:msing]
            uShootL = [Matrix{ComplexF64}(I, 2N, 2N) .+ 0.05 * randn(rng, ComplexF64, 2N, 2N) for _ in 1:msing]
            uAxis = [Matrix{ComplexF64}(I, N, N); 0.05 * randn(rng, ComplexF64, N, N)]
            uAxis[:, end] .= 0  # exact zero column -> rank-deficient BVP (gbtrf! returns info > 0)
            ipert_all = [2, 3]
            wv = Matrix{ComplexF64}(2.0 * I, N, N)
            psio = 1.0

            M_sing, _ = FFS._assemble_bvp(uShootR, uShootL, uAxis, ipert_all, msing, N, wv, psio)
            dp_ref, dpr_ref, dps_ref = @test_logs (:warn, r"LU factorization singular.*pseudo-inverse fallback") (
                FFS._solve_bvp_and_combine_pest3(M_sing, msing, N, ipert_all, false))
            bvp_sing = FFS._assemble_bvp_banded(uShootR, uShootL, uAxis, ipert_all, msing, N, wv, psio)
            dp_b, dpr_b, dps_b = @test_logs (:warn, r"LU factorization singular.*pseudo-inverse fallback") (
                FFS._solve_bvp_banded_pest3(bvp_sing))

            @test dp_b ≈ dp_ref rtol = 1e-13 atol = 1e-13
            @test dpr_b ≈ dpr_ref rtol = 1e-13 atol = 1e-13
            @test dps_b ≈ dps_ref rtol = 1e-13 atol = 1e-13
        end
    end

    @testset "Riccati on-the-fly stability criterion matches full reduced u_store reference" begin
        # Compare _evaluate_riccati_stability_criterion! (computed directly from chunk propagators
        # without writing (S, I) to u_store) against the full store_propagated!(reduce=true) +
        # evaluate_stability_criterion! reference.
        ctrl_s, intr_s, equil_s, _, mats_s = prepared_solovev(; fixture="regression_solovev_ideal_example")
        odet_ref = FFS._initialize_parallel_odet(ctrl_s, equil_s, mats_s, intr_s)
        chunks = FFS.balance_integration_chunks(
            FFS.chunk_el_integration_bounds(odet_ref, ctrl_s, intr_s; bidirectional=true), ctrl_s, intr_s)
        bases = FFS.asymptotic_bases(chunks, ctrl_s, equil_s, mats_s, intr_s)
        props = FFS.chunk_propagators(chunks, bases, ctrl_s.algorithm.eulerlagrange_tolerance,
            equil_s, mats_s, FFS.ModeIndices(intr_s))

        cols_ref = FFS._assemble_propagators_serially!(odet_ref, props, chunks, ctrl_s, equil_s, intr_s;
            populate_u_store=:all)
        nzero_ref = FFS.evaluate_stability_criterion!(odet_ref, equil_s.profiles; npert=intr_s.npert)

        # Fresh OdeState with populate_u_store=:none and on-the-fly stability evaluation.
        odet_otf = FFS._initialize_parallel_odet(ctrl_s, equil_s, mats_s, intr_s)
        cols_otf = FFS._assemble_propagators_serially!(odet_otf, props, chunks, ctrl_s, equil_s, intr_s;
            populate_u_store=:none)
        nzero_otf = FFS._evaluate_riccati_stability_criterion!(odet_otf, props, cols_otf, equil_s.profiles;
            npert=intr_s.npert)

        @test nzero_otf == nzero_ref
        @test length(odet_otf.crit_store) == length(odet_ref.crit_store)
        @test maximum(abs.(odet_otf.crit_store .- odet_ref.crit_store) ./
                      max.(abs.(odet_ref.crit_store), 1e-30)) < 1e-14

        # Synthetic zero-crossing test: verify on-the-fly midpoint confirmation counts genuine sign
        # changes identically to evaluate_stability_criterion! on full u_store.
        let N_syn = 2
            I2 = Matrix{ComplexF64}(I, N_syn, N_syn)
            S_pos = ComplexF64[1.0 0.0; 0.0 2.0]
            S_neg = ComplexF64[-1.0 0.0; 0.0 2.0]
            # 2-step propagator stepping from (S_pos, I) to (S_neg, I).
            p1 = zeros(ComplexF64, N_syn, 2 * N_syn, 2)
            p1[:, 1:N_syn, 1] .= S_pos
            p1[:, 1:N_syn, 2] .= I2
            p2 = zeros(ComplexF64, N_syn, 2 * N_syn, 2)
            p2[:, 1:N_syn, 1] .= S_neg
            p2[:, 1:N_syn, 2] .= I2
            prop_syn = FFS.ChunkPropagator(p2, [0.2, 0.3], [p1, p2])
            coeff_syn = [I2; zeros(ComplexF64, N_syn, N_syn)]
            cols_syn = (; starts=[coeff_syn], stored=[[1, 2]], slots=[0, 2])

            odet_syn_ref = FFS.OdeState(N_syn, 2, 1, 0)
            odet_syn_ref.step = 2
            odet_syn_ref.psi_store = [0.2, 0.3]
            odet_syn_ref.u_store = Array{ComplexF64,4}(undef, N_syn, N_syn, 2, 2)
            FFS.store_propagated!(odet_syn_ref.u_store, [prop_syn], [coeff_syn], [[1, 2]], [0, 2]; reduce=true)
            nz_syn_ref = FFS.evaluate_stability_criterion!(odet_syn_ref, equil_s.profiles; npert=1)

            odet_syn_otf = FFS.OdeState(N_syn, 2, 1, 0)
            odet_syn_otf.step = 2
            odet_syn_otf.psi_store = [0.2, 0.3]
            nz_syn_otf = FFS._evaluate_riccati_stability_criterion!(odet_syn_otf, [prop_syn], cols_syn, equil_s.profiles;
                npert=1)
            @test nz_syn_ref == 1
            @test nz_syn_otf == nz_syn_ref
            @test odet_syn_otf.crit_store ≈ odet_syn_ref.crit_store rtol = 1e-14
        end
    end

end
