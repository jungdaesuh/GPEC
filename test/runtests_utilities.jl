@testset "Utilities Unit Tests" begin
    @testset "adaptive_sample resolves a narrow resonance and brackets a zero crossing" begin
        adaptive_sample = GeneralizedPerturbedEquilibrium.Utilities.adaptive_sample
        # A Lorentzian narrower than the initial spacing, plus a linear component crossing zero.
        calls = Ref(0)
        f(x) = (calls[] += 1; [1 / (1 + ((x - 0.37) / 0.03)^2), x - 0.2])
        x, y = adaptive_sample(f, range(-1, 1; length=9); max_points=41, rtol=0.02)
        @test issorted(x) && allunique(x) && size(y) == (length(x), 2) && calls[] == length(x)
        @test 0.0 in x                                                        # the initial grid survives
        @test length(x) <= 41
        # The peak is resolved: the sampled maximum is within 5 % of the true peak value 1.
        @test maximum(y[:, 1]) > 0.95
        # The zero crossing of the second component is bracketed by neighbours closer than the initial spacing.
        i = findfirst(k -> y[k, 2] * y[k+1, 2] <= 0, 1:(length(x)-1))
        @test i !== nothing && x[i+1] - x[i] < 0.25
        # The same peak riding on a background ten times its height, as one component: the tails are
        # below rtol of the range, so only the scale-free feature trigger can find it.
        g(x) = [1 / (1 + ((x - 0.37) / 0.03)^2) + 5 * (x - 0.2)]
        xg, yg = adaptive_sample(g, range(-1, 1; length=9); max_points=41, rtol=0.02)
        @test maximum(yg[:, 1] .- 5 .* (xg .- 0.2)) > 0.9
        # A smooth function on a fine grid stops immediately.
        x2, y2 = adaptive_sample(x -> [x^2], range(0, 1; length=11); max_points=41, rtol=0.05)
        @test length(x2) == 11
        # Determinism and the point cap.
        x3, _ = adaptive_sample(f, range(-1, 1; length=9); max_points=15, rtol=0.0)
        x4, _ = adaptive_sample(f, range(-1, 1; length=9); max_points=15, rtol=0.0)
        @test x3 == x4 && length(x3) == 15
        @test_throws ArgumentError adaptive_sample(f, [0.0]; max_points=5)
        @test_throws ArgumentError adaptive_sample(f, [0.0, 0.0, 1.0]; max_points=5)
    end

    @testset "shift_exb_rotation moves only the E×B profile" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        xs = collect(range(0.0, 1.0; length=21))
        kp = Eq.KineticProfileSplines(xs, fill(1e19, 21), fill(1e19, 21), 1e3 .* (1 .- xs) .* 1.602e-19 .+ 1e-17, 1e3 .* (1 .- xs) .* 1.602e-19 .+ 1e-17,
            1e4 .* (1 .- xs .^ 2), fill(17.0, 21), fill(1e3, 21), fill(1e4, 21), fill(1.5, 21))
        kp2 = Eq.shift_exb_rotation(kp, -2.5e4)
        for ψ in (0.0, 0.31, 0.77, 1.0)
            @test kp2.omegaE_spline(ψ) ≈ kp.omegaE_spline(ψ) - 2.5e4
            @test kp2.Ti_spline(ψ) ≈ kp.Ti_spline(ψ) && kp2.ni_spline(ψ) ≈ kp.ni_spline(ψ) && kp2.nui_spline(ψ) ≈ kp.nui_spline(ψ)
            @test kp2.Ti_deriv(ψ) ≈ kp.Ti_deriv(ψ)
        end
        @test kp2.xs == kp.xs
    end
    @testset "FourierCoefficients" begin
        @info "Testing FourierCoefficients from Utilities module"

        # Create 2D function with known Fourier content: cos(2*y)
        npsi, ntheta = 20, 64
        xs = collect(range(0.0; stop=1.0, length=npsi))
        ys = collect(range(0.0; stop=1.0, length=ntheta + 1)[1:(end-1)])  # Periodic domain

        fs = zeros(Float64, npsi, ntheta, 1)
        for (ix, x) in enumerate(xs), (iy, y) in enumerate(ys)
            # f(psi, theta) = psi * cos(2 * 2π * theta)
            fs[ix, iy, 1] = x * cos(2 * 2π * y)
        end

        fc = GeneralizedPerturbedEquilibrium.Utilities.FourierCoefficients(xs, ys, fs, 4)

        # Check structure
        @test fc.mmax == 4
        @test fc.nqty == 1
        @test length(fc.xs) == npsi

        # Mode 2 should have significant content at ipsi=10 (x=0.5)
        c2 = GeneralizedPerturbedEquilibrium.Utilities.get_complex_coeff(fc, 10, 2, 1)
        @test abs(real(c2)) > 0.1  # Should have cosine content

        # Get all coefficients
        out = zeros(ComplexF64, 5)
        GeneralizedPerturbedEquilibrium.Utilities.get_complex_coeffs!(out, fc, 10, 1)
        @test out[3] == c2  # Mode 2 is at index 3 (0-indexed mode)
    end

    @testset "with_blas_threads scoped BLAS thread control" begin
        with_blas_threads = GeneralizedPerturbedEquilibrium.Utilities.with_blas_threads
        orig = BLAS.get_num_threads()
        try
            # Normal return when target != current
            target = orig == 1 ? 2 : 1
            seen = Ref(0)
            val = with_blas_threads(target) do
                seen[] = BLAS.get_num_threads()
                return 42
            end
            @test val == 42
            @test seen[] == target
            @test BLAS.get_num_threads() == orig

            # Default argument sets BLAS threads to 1 and restores
            BLAS.set_num_threads(2)
            seen_default = Ref(0)
            val_default = with_blas_threads() do
                seen_default[] = BLAS.get_num_threads()
                return :ok
            end
            @test val_default === :ok
            @test seen_default[] == 1
            @test BLAS.get_num_threads() == 2

            # No-op branch when target == current
            @test with_blas_threads(() -> BLAS.get_num_threads(), 2) == 2
            @test BLAS.get_num_threads() == 2

            # Exception restoration
            seen_err = Ref(0)
            @test_throws ErrorException with_blas_threads(1) do
                seen_err[] = BLAS.get_num_threads()
                error("intentional failure")
            end
            @test seen_err[] == 1
            @test BLAS.get_num_threads() == 2

            # Invalid thread count
            @test_throws ArgumentError with_blas_threads(() -> 1, 0)
            @test BLAS.get_num_threads() == 2
        finally
            BLAS.set_num_threads(orig)
        end
    end

    @testset "with_blas_threads concurrent NoOversubscription and ExactRestore" begin
        with_blas_threads = GeneralizedPerturbedEquilibrium.Utilities.with_blas_threads
        orig = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(orig == 1 ? 2 : orig)
            saved = BLAS.get_num_threads()

            # Overlapping tasks with different caps: each must observe at most its own cap, so the
            # shared BLAS count is the minimum of the active caps, and the final exit restores `saved`.
            violated = Threads.Atomic{Bool}(false)
            @sync for k in 1:8
                Threads.@spawn begin
                    cap = isodd(k) ? 1 : 2
                    with_blas_threads(cap) do
                        BLAS.get_num_threads() <= cap || (violated[] = true)
                        sleep(0.01)
                        BLAS.get_num_threads() <= cap || (violated[] = true)
                    end
                end
            end
            @test !violated[]
            @test BLAS.get_num_threads() == saved

            # Exception exits also decrement and restore while overlapping.
            failures = Threads.Atomic{Int}(0)
            oversub = Threads.Atomic{Bool}(false)
            @sync for _ in 1:4
                Threads.@spawn begin
                    try
                        with_blas_threads(1) do
                            BLAS.get_num_threads() <= 1 || (oversub[] = true)
                            sleep(0.01)
                            error("intentional concurrent failure")
                        end
                    catch err
                        err isa ErrorException && Threads.atomic_add!(failures, 1)
                    end
                end
            end
            @test failures[] == 4
            @test !oversub[]
            @test BLAS.get_num_threads() == saved

            # Nested caps: the inner call tightens to its cap, the outer cap returns on its exit.
            BLAS.set_num_threads(2)
            outer_seen = Ref(0)
            inner_seen = Ref(0)
            after_seen = Ref(0)
            with_blas_threads(2) do
                outer_seen[] = BLAS.get_num_threads()
                with_blas_threads(1) do
                    inner_seen[] = BLAS.get_num_threads()
                end
                after_seen[] = BLAS.get_num_threads()
            end
            @test outer_seen[] == 2
            @test inner_seen[] == 1
            @test after_seen[] == 2
            @test BLAS.get_num_threads() == 2
        finally
            BLAS.set_num_threads(orig)
        end
    end

    @testset "with_blas_threads rejects unrepresentable caps before mutating state" begin
        U = GeneralizedPerturbedEquilibrium.Utilities
        with_blas_threads = U.with_blas_threads
        orig = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(orig == 1 ? 2 : orig)
            saved = BLAS.get_num_threads()
            @test_throws InexactError with_blas_threads(identity, typemax(Int))
            @test BLAS.get_num_threads() == saved
            @test isempty(U._BLAS_ACTIVE_CAPS)

            # A later call still works from a clean guard: it caps, runs, and restores the entry count.
            seen = Ref(0)
            val = with_blas_threads(1) do
                seen[] = BLAS.get_num_threads()
                :ok
            end
            @test val === :ok
            @test seen[] == 1
            @test BLAS.get_num_threads() == saved
            @test isempty(U._BLAS_ACTIVE_CAPS)
        finally
            BLAS.set_num_threads(orig)
        end
    end

    @testset "_with_inner_threads task-scoped inner-thread guard" begin
        U = GeneralizedPerturbedEquilibrium.Utilities
        @test U._ALLOW_INNER_THREADS[] === true
        @test U._use_threads() == (Threads.nthreads() > 1)

        # Disabling inner threads propagates to child tasks and restores on exit.
        child_seen = U._with_inner_threads(false) do
            @test U._ALLOW_INNER_THREADS[] === false
            @test U._use_threads() === false
            return fetch(Threads.@spawn (U._ALLOW_INNER_THREADS[], U._use_threads()))
        end
        @test child_seen === (false, false)
        @test U._ALLOW_INNER_THREADS[] === true
        @test U._use_threads() == (Threads.nthreads() > 1)

        # Nested overrides restore inner then outer bindings, including on exception.
        U._with_inner_threads(false) do
            @test !U._ALLOW_INNER_THREADS[]
            @test U._with_inner_threads(() -> U._ALLOW_INNER_THREADS[], true) === true
            @test !U._ALLOW_INNER_THREADS[]
            @test_throws ErrorException U._with_inner_threads(true) do
                @test U._ALLOW_INNER_THREADS[]
                error("boom")
            end
            @test !U._ALLOW_INNER_THREADS[]
        end
        @test U._ALLOW_INNER_THREADS[] === true

        # Sibling tasks retain independent bindings.
        entered = Channel{Nothing}(1)
        release = Channel{Nothing}(1)
        t_disabled = Threads.@spawn U._with_inner_threads(false) do
            put!(entered, nothing)
            take!(release)
            return U._ALLOW_INNER_THREADS[]
        end
        take!(entered)
        @test U._ALLOW_INNER_THREADS[] === true
        sibling_seen = fetch(Threads.@spawn U._ALLOW_INNER_THREADS[])
        put!(release, nothing)
        @test fetch(t_disabled) === false
        @test sibling_seen === true
    end

    @testset "internal _fastpower and _fastlog2" begin
        U = GeneralizedPerturbedEquilibrium.Utilities

        # Mantissa unpacking keeps signif in [0.75, 1.5) and reconstructs x exactly.
        for x in (0.5f0, 0.75f0, 1.0f0, 1.25f0, 1.5f0, 2.0f0, 3.5f0, 1024.0f0)
            signif, expo = U._fastlog2_unpack(x)
            @test 0.75f0 <= signif < 1.5f0
            @test ldexp(signif, expo) === x
        end

        for fma_mode in (Val(0), Val(false), Val(1), Val(true)), guard in (Val(false), Val(true))
            @test U._fastpower(0.0, 0.17, fma_mode, guard) === 0.0
            @test U._fastpower(-2.0, 2.0, fma_mode, guard) === 4.0
            @test U._fastpower(-2.0, 3.0, fma_mode, guard) === -8.0
            @test isnan(U._fastpower(NaN, 0.17, fma_mode, guard))
            @test isnan(U._fastpower(0.5, NaN, fma_mode, guard))
            @test isinf(U._fastpower(Inf, 0.17, fma_mode, guard))
            @test U._fastpower(0.5, Inf, fma_mode, guard) === 0.0
            @test isinf(U._fastpower(0.5, -Inf, fma_mode, guard))

            for x in (1e-6, 0.05, 0.5, 1.0, 2.5, 1e4), y in (-0.25, 0.04, 0.17, 0.5, 1.0, 2.0)
                @test isapprox(U._fastpower(x, y, fma_mode, guard), x^y; rtol=1e-3)
            end
        end

        # Subnormal and overflow Float32 guard falls back to Float64 `x^y`.
        for fma_mode in (Val(0), Val(1))
            @test isapprox(U._fastpower(1e-42, 0.17, fma_mode, Val(true)), (1e-42)^0.17; rtol=1e-12)
            @test isapprox(U._fastpower(1e300, 0.17, fma_mode, Val(true)), (1e300)^0.17; rtol=1e-12)
        end
    end
end
