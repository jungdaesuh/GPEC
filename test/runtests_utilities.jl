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

    @testset "BLAS backend introspection and ABI verification" begin
        U = GeneralizedPerturbedEquilibrium.Utilities
        info = U.blas_backend_info()
        @test info isa NamedTuple
        @test haskey(info, :libraries) && haskey(info, :num_threads)
        @test info.libraries isa Vector
        @test !isempty(info.libraries)
        @test all(l -> l isa NamedTuple && l.libname isa String && l.interface isa Symbol,
            info.libraries)
        @test info.num_threads == BLAS.get_num_threads()

        orig = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(orig == 1 ? 2 : orig)
            saved = BLAS.get_num_threads()
            seen = Ref(0)
            ok_inside = U.with_blas_threads(1) do
                seen[] = BLAS.get_num_threads()
                U.verify_blas_abi() === true
            end
            @test ok_inside
            @test seen[] == 1
            @test BLAS.get_num_threads() == saved
            @test isempty(U._BLAS_ACTIVE_CAPS)
        finally
            BLAS.set_num_threads(orig)
        end

        @test U.verify_blas_abi() === true
        @test U.verify_blas_abi(; throw_on_fail=true) === true
        @test U.verify_blas_abi(; rtol=1e-8) === true
        @test_throws ArgumentError U.verify_blas_abi(rtol=-1.0)
        @test_throws ArgumentError U.verify_blas_abi(rtol=NaN)
        @test_throws ArgumentError U.verify_blas_abi(rtol=Inf)
    end

    @testset "configure_blas! validation and OpenBLAS re-forwarding" begin
        U = GeneralizedPerturbedEquilibrium.Utilities
        info = U.blas_backend_info()
        libpath = info.libraries[end].libname
        orig = BLAS.get_num_threads()
        try
            @test_throws ArgumentError U.configure_blas!(""; verify=false)
            @test_throws ArgumentError U.configure_blas!("gpec-f1-no-such-blas-library.so"; verify=false)
            @test_throws ArgumentError U.configure_blas!(libpath; threads=0, verify=false)
            @test_throws ArgumentError U.configure_blas!(libpath; threads=-2, verify=false)
            @test BLAS.get_num_threads() == orig
            @test isempty(U._BLAS_ACTIVE_CAPS)
            @test any(l -> l.libname == libpath, U.blas_backend_info().libraries)

            cfg = BLAS.get_config()
            idx = findlast(l -> occursin("openblas", lowercase(l.libname)), cfg.loaded_libs)
            idx = idx === nothing ? lastindex(cfg.loaded_libs) : idx
            lib = cfg.loaded_libs[idx]
            suffix = isempty(lib.suffix) ? nothing : lib.suffix

            BLAS.set_num_threads(orig == 1 ? 2 : orig)
            saved = BLAS.get_num_threads()
            seen = Ref(0)
            err = try
                U.with_blas_threads(1) do
                    seen[] = BLAS.get_num_threads()
                    U.configure_blas!(lib.libname; clear=true, suffix_hint=suffix)
                end
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin("active with_blas_threads", sprint(showerror, err))
            @test seen[] == 1
            @test BLAS.get_num_threads() == saved
            @test isempty(U._BLAS_ACTIVE_CAPS)

            newinfo = U.configure_blas!(lib.libname; clear=true, suffix_hint=suffix,
                threads=nothing, verify=true)
            @test newinfo isa NamedTuple
            @test newinfo.num_threads == BLAS.get_num_threads()
            @test any(l -> l.libname == lib.libname, newinfo.libraries)
            @test U.verify_blas_abi() === true

            # Corrupt shared library must fail cleanly and preserve backend and thread count.
            BLAS.set_num_threads(orig == 1 ? 2 : orig)
            saved_bad = BLAS.get_num_threads()
            mktempdir() do dir
                bad_so = joinpath(dir, "corrupt_blas.so")
                write(bad_so, "not an ELF shared library")
                @test_throws ErrorException U.configure_blas!(bad_so; clear=true, threads=1, verify=true)
            end
            @test BLAS.get_num_threads() == saved_bad
            @test any(l -> l.libname == lib.libname, U.blas_backend_info().libraries)
            @test U.verify_blas_abi() === true
        finally
            BLAS.set_num_threads(orig)
        end
    end

    @testset "configure_hybrid_blas! validation, guards, pinning, and atomic rollback" begin
        U = GeneralizedPerturbedEquilibrium.Utilities
        cfg0 = BLAS.get_config()
        iface = Base.USE_BLAS64 ? :ilp64 : :lp64
        ob_idx = findlast(l -> occursin("openblas", lowercase(l.libname)), cfg0.loaded_libs)
        ob_idx = ob_idx === nothing ? lastindex(cfg0.loaded_libs) : ob_idx
        ob_lib = cfg0.loaded_libs[ob_idx]
        ob_path = String(ob_lib.libname)
        ob_suffix = isempty(ob_lib.suffix) ? nothing : String(ob_lib.suffix)
        orig_threads = BLAS.get_num_threads()
        orig_zpbtrf = BLAS.lbt_get_forward("zpbtrf_", iface)
        orig_zpbtrs = BLAS.lbt_get_forward("zpbtrs_", iface)

        try
            # Argument validation rejects bad inputs before mutating LBT state.
            @test_throws ArgumentError U.configure_hybrid_blas!(""; verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!("gpec-no-such-primary.so"; verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!(ob_path; fallback_lib="", verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!(ob_path; fallback_lib="gpec-no-such-fallback.so", verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!(ob_path; threads=0, verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!(ob_path; threads=-1, verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!(ob_path; fallback_symbols=String[], verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!(ob_path; fallback_symbols=[""], verify=false)
            @test_throws ArgumentError U.configure_hybrid_blas!(ob_path; fallback_symbols=["not_a_real_blas_sym_"], verify=false)
            @test BLAS.get_num_threads() == orig_threads
            @test BLAS.lbt_get_forward("zpbtrf_", iface) == orig_zpbtrf

            # Refuses to run inside an active with_blas_threads scope.
            BLAS.set_num_threads(orig_threads == 1 ? 2 : orig_threads)
            saved_t = BLAS.get_num_threads()
            err_scope = try
                U.with_blas_threads(1) do
                    U.configure_hybrid_blas!(ob_path; suffix_hint=ob_suffix)
                end
                nothing
            catch e
                e
            end
            @test err_scope isa ErrorException
            @test occursin("active with_blas_threads", sprint(showerror, err_scope))
            @test BLAS.get_num_threads() == saved_t
            @test isempty(U._BLAS_ACTIVE_CAPS)

            # Pinning zpbtrf_/zpbtrs_ installs exact OpenBLAS pointers via BLAS.lbt_set_forward.
            hybrid_info = U.configure_hybrid_blas!(ob_path;
                fallback_symbols=("zpbtrf_", "zpbtrs_"),
                suffix_hint=ob_suffix,
                threads=1,
                verify=true)
            @test hybrid_info.num_threads == 1
            @test hybrid_info.fallback_symbols == ["zpbtrf_", "zpbtrs_"]
            @test BLAS.lbt_get_forward("zpbtrf_", iface) == orig_zpbtrf
            @test BLAS.lbt_get_forward("zpbtrs_", iface) == orig_zpbtrs
            # lbt_set_forward clears library provenance for pinned symbols while keeping zgemm_ tracked.
            @test BLAS.lbt_find_backing_library("zpbtrf_", iface) === nothing
            @test BLAS.lbt_find_backing_library("zgemm_", iface) !== nothing
            @test U.verify_blas_abi() === true

            if Base.USE_BLAS64
                # Suffixed ILP64 symbol names ("zpbtrf_64_") normalize cleanly to canonical LBT names.
                hybrid_suf = U.configure_hybrid_blas!(ob_path;
                    fallback_symbols=("zpbtrf_64_", "zpbtrs_64_"),
                    suffix_hint=ob_suffix,
                    threads=1,
                    verify=true)
                @test hybrid_suf.fallback_symbols == ["zpbtrf_", "zpbtrs_"]
                @test BLAS.lbt_get_forward("zpbtrf_", :ilp64) == orig_zpbtrf
                @test BLAS.lbt_get_forward("zpbtrs_", :ilp64) == orig_zpbtrs
            end

            # Atomic rollback on invalid primary shared library preserves previous backend,
            # pinned overrides, and thread count.
            BLAS.set_num_threads(2)
            mktempdir() do dir
                bad_so = joinpath(dir, "corrupt_blas.so")
                write(bad_so, "not an ELF shared library")
                err_bad = try
                    U.configure_hybrid_blas!(bad_so; threads=1, verify=true)
                    nothing
                catch e
                    e
                end
                @test err_bad isa ErrorException
                @test BLAS.get_num_threads() == 2
                @test BLAS.lbt_get_forward("zpbtrf_", iface) == orig_zpbtrf
                @test BLAS.lbt_get_forward("zpbtrs_", iface) == orig_zpbtrs
                @test U.verify_blas_abi() === true

                # Fallback library lacking required symbols fails cleanly without touching LBT.
                err_fb = try
                    U.configure_hybrid_blas!(ob_path; fallback_lib=bad_so, suffix_hint=ob_suffix, verify=true)
                    nothing
                catch e
                    e
                end
                @test err_fb isa ErrorException
                @test BLAS.get_num_threads() == 2
                @test U.verify_blas_abi() === true
            end

            # When AOCL_jll artifacts are present in the depot, test live AOCL64 + OpenBLAS hybrid
            # routing and LP64 ABI rejection/rollback.
            aocl64_candidates = String[]
            aocl32_candidates = String[]
            for depot in DEPOT_PATH
                art_dir = joinpath(depot, "artifacts")
                isdir(art_dir) || continue
                for entry in readdir(art_dir; join=true)
                    p64 = joinpath(entry, "lib", "libaocl64.so")
                    p32 = joinpath(entry, "lib", "libaocl.so")
                    isfile(p64) && push!(aocl64_candidates, p64)
                    isfile(p32) && push!(aocl32_candidates, p32)
                end
            end
            if Base.USE_BLAS64 && !isempty(aocl64_candidates)
                aocl64 = first(aocl64_candidates)
                aocl_h = Base.Libc.Libdl.dlopen(aocl64, Base.Libc.Libdl.RTLD_LAZY | Base.Libc.Libdl.RTLD_LOCAL)
                aocl_zpbtrf = Base.Libc.Libdl.dlsym_e(aocl_h, :zpbtrf_)
                aocl_zpbtrs = Base.Libc.Libdl.dlsym_e(aocl_h, :zpbtrs_)
                Base.Libc.Libdl.dlclose(aocl_h)

                hinfo = U.configure_hybrid_blas!(aocl64; threads=4, verify=true)
                @test hinfo.num_threads == 4
                @test any(l -> occursin("libaocl64", l.libname), hinfo.libraries)
                zgemm_backing = BLAS.lbt_find_backing_library("zgemm_", :ilp64)
                @test zgemm_backing !== nothing && occursin("libaocl64", zgemm_backing.libname)
                @test BLAS.lbt_get_forward("zpbtrf_", :ilp64) == orig_zpbtrf
                @test BLAS.lbt_get_forward("zpbtrs_", :ilp64) == orig_zpbtrs
                @test BLAS.lbt_get_forward("zpbtrf_", :ilp64) != aocl_zpbtrf
                @test BLAS.lbt_get_forward("zpbtrs_", :ilp64) != aocl_zpbtrs
                @test U.verify_blas_abi() === true

                # with_blas_threads(1) must also cap the pinned OpenBLAS fallback handle (no oversubscription),
                # and restore it on exit; configure_hybrid_blas!(...; threads=nothing) must sync to current LBT threads.
                ob_h = Base.Libc.Libdl.dlopen(ob_path, Base.Libc.Libdl.RTLD_LAZY | Base.Libc.Libdl.RTLD_NOLOAD)
                ob_get = Base.Libc.Libdl.dlsym_e(ob_h, :openblas_get_num_threads64_)
                ob_get == C_NULL && (ob_get = Base.Libc.Libdl.dlsym_e(ob_h, :openblas_get_num_threads))
                if ob_get != C_NULL
                    @test ccall(ob_get, Cint, ()) == 4
                    U.with_blas_threads(1) do
                        @test BLAS.get_num_threads() == 1
                        @test ccall(ob_get, Cint, ()) == 1
                    end
                    @test BLAS.get_num_threads() == 4
                    @test ccall(ob_get, Cint, ()) == 4

                    BLAS.set_num_threads(2)
                    U.configure_hybrid_blas!(aocl64; threads=nothing, verify=true)
                    @test BLAS.get_num_threads() == 2
                    @test ccall(ob_get, Cint, ()) == 2
                end
                Base.Libc.Libdl.dlclose(ob_h)

                # Reset to 1 thread for subsequent rollback checks.
                U.configure_hybrid_blas!(aocl64; threads=1, verify=true)
                @test BLAS.get_num_threads() == 1

                if !isempty(aocl32_candidates)
                    aocl32 = first(aocl32_candidates)
                    # LP64-only library as primary must fail and roll back to the active hybrid config.
                    err_lp64 = try
                        U.configure_hybrid_blas!(aocl32; threads=2, verify=true)
                        nothing
                    catch e
                        e
                    end
                    @test err_lp64 isa ErrorException
                    @test BLAS.get_num_threads() == 1
                    @test BLAS.lbt_get_forward("zpbtrf_", :ilp64) == orig_zpbtrf
                    @test BLAS.lbt_get_forward("zpbtrs_", :ilp64) == orig_zpbtrs
                    zgemm_after = BLAS.lbt_find_backing_library("zgemm_", :ilp64)
                    @test zgemm_after !== nothing && occursin("libaocl64", zgemm_after.libname)
                    @test U.verify_blas_abi() === true

                    # Forcing an LP64 fallback symbol via fallback_suffix_hint="" must fail verify_blas_abi()
                    # and roll back cleanly.
                    err_abi = try
                        U.configure_hybrid_blas!(aocl64; fallback_lib=aocl32,
                            fallback_suffix_hint="", threads=2, verify=true)
                        nothing
                    catch e
                        e
                    end
                    @test err_abi isa ErrorException
                    @test occursin("ABI verification failed", sprint(showerror, err_abi))
                    @test BLAS.get_num_threads() == 1
                    @test BLAS.lbt_get_forward("zpbtrf_", :ilp64) == orig_zpbtrf
                    @test U.verify_blas_abi() === true
                end

                # configure_blas!(...; clear=false) overwriting pinned symbols must prune them so a later
                # failed swap rolls back to AOCL rather than resurrecting stale OpenBLAS pins.
                U.configure_blas!(aocl64; clear=false, verify=true)
                @test BLAS.lbt_get_forward("zpbtrf_", :ilp64) == aocl_zpbtrf
                @test BLAS.lbt_get_forward("zpbtrs_", :ilp64) == aocl_zpbtrs
                mktempdir() do dir_rb
                    bad_rb = joinpath(dir_rb, "bad_rb.so")
                    write(bad_rb, "not an ELF shared library")
                    @test_throws ErrorException U.configure_blas!(bad_rb; clear=true, verify=true)
                end
                @test BLAS.lbt_get_forward("zpbtrf_", :ilp64) == aocl_zpbtrf
                @test BLAS.lbt_get_forward("zpbtrs_", :ilp64) == aocl_zpbtrs
                @test U.verify_blas_abi() === true
            end
        finally
            U.configure_blas!(ob_path; clear=true, suffix_hint=ob_suffix,
                threads=orig_threads, verify=true)
        end
    end

    @testset "threaded brute_force_scan respects concurrent and nested BLAS caps" begin
        U = GeneralizedPerturbedEquilibrium.Utilities
        scan = GeneralizedPerturbedEquilibrium.Tearing.brute_force_scan
        orig = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(orig == 1 ? 2 : orig)
            saved = BLAS.get_num_threads()

            # Overlapping scans under an outer cap must all see the scan's one-thread floor.
            observed = Threads.Atomic{Int}(0)
            residual(q) = begin
                Threads.atomic_max!(observed, BLAS.get_num_threads())
                sleep(0.002)
                q * q - 1
            end
            oversub = Threads.Atomic{Bool}(false)
            @sync for _ in 1:4
                Threads.@spawn U.with_blas_threads(saved) do
                    scan(residual, (-2.0, 2.0), (-2.0, 2.0); nre=7, nim=7, threaded=true)
                    BLAS.get_num_threads() <= saved || (oversub[] = true)
                end
            end
            # On multi-threaded Julia, `brute_force_scan` pins BLAS to 1 thread; on `-t 1` it runs
            # serially under the outer `with_blas_threads(saved)` cap.
            @test observed[] == (Threads.nthreads() > 1 ? 1 : saved)
            @test !oversub[]
            @test BLAS.get_num_threads() == saved

            # Nesting the scan under an explicit one-thread cap restores that cap on exit.
            U.with_blas_threads(1) do
                scan(residual, (-2.0, 2.0), (-2.0, 2.0); nre=5, nim=5, threaded=true)
                @test BLAS.get_num_threads() == 1
            end
            @test BLAS.get_num_threads() == saved
        finally
            BLAS.set_num_threads(orig)
        end
    end

    @testset "ballooning FFT plan cache prunes stale FIFO entries after empty!" begin
        LS = GeneralizedPerturbedEquilibrium.LocalStability
        maxcache = LS.MAX_FFT_PLAN_CACHE
        cache = LS._BALLOONING_FFT_PLAN_CACHE
        order = LS._BALLOONING_FFT_PLAN_ORDER
        try
            lock(LS._BALLOONING_FFT_PLAN_LOCK) do
                empty!(cache)
                empty!(order)
            end
            for n in 100:(100+maxcache-1)
                LS._ballooning_fft_plans(n)
            end
            @test length(cache) == maxcache
            @test length(order) == maxcache

            # Removing cached keys leaves stale entries in _BALLOONING_FFT_PLAN_ORDER; the next insertion prunes them.
            lock(LS._BALLOONING_FFT_PLAN_LOCK) do
                empty!(cache)
            end
            @test isempty(cache)
            @test length(order) == maxcache
            first_new = 500
            for n in first_new:(first_new+maxcache+2)
                LS._ballooning_fft_plans(n)
            end
            @test length(order) == length(cache) <= maxcache
            @test Set(order) == Set(keys(cache))
            @test order == collect((first_new+3):(first_new+maxcache+2))
        finally
            lock(LS._BALLOONING_FFT_PLAN_LOCK) do
                empty!(cache)
                empty!(order)
            end
        end
    end
end
