using Test
using TOML
using HDF5

const _BATCH_FIXTURES = joinpath(@__DIR__, "test_data")
const _BATCH_SOLOVEV = joinpath(_BATCH_FIXTURES, "regression_solovev_ideal_example")
const _BATCH_SOLOVEV_MULTI_N = joinpath(_BATCH_FIXTURES, "regression_solovev_ideal_example_multi_n")

@testset "BatchRunner" begin
    @testset "argument validation" begin
        @test run_batch(BatchTask[]) == BatchTaskResult[]
        @test_throws ArgumentError BatchTask(_BATCH_SOLOVEV; nn_modes=[1, 0])
        @test_throws ArgumentError BatchTask(_BATCH_SOLOVEV; write_output=true)
        @test BatchTask(_BATCH_SOLOVEV * "/").id == basename(_BATCH_SOLOVEV)
        @test BatchTask(_BATCH_SOLOVEV * "///").id == basename(_BATCH_SOLOVEV)
        @test_throws ArgumentError BatchTask(_BATCH_SOLOVEV; id="")
        @test_throws ArgumentError BatchTask(_BATCH_SOLOVEV; id="   ")
        @test_throws ArgumentError BatchTask("/")
        @test_throws ArgumentError run_batch([
            BatchTask(_BATCH_SOLOVEV; id="dup_id"),
            BatchTask(_BATCH_SOLOVEV; id="dup_id")
        ])

        mktempdir() do dir
            task = BatchTask(dir; id="validation")
            @test_throws ArgumentError run_batch([task]; nworkers=0)
            @test_throws ArgumentError run_batch([task]; threads_per_worker=0)
            @test_throws ArgumentError run_batch([task]; blas_threads=0)
            @test_throws ArgumentError run_batch([task]; task_timeout_s=0)
            @test_throws ArgumentError run_batch([task]; worker_startup_timeout_s=0)
            @test_throws ArgumentError run_batch([task]; blas_pkg="foo;rm")
            @test_throws ArgumentError run_batch([task]; blas_pkg="AOCL", blas_lib="/tmp/libblas.so")
            @test_throws ArgumentError run_batch([task]; blas_pkg="1bad")
            @test_throws ArgumentError run_batch([task]; extra_pkgs=["IMASdd", "bad;pkg"])

            out = joinpath(dir, "same_out")
            t1 = BatchTask(_BATCH_SOLOVEV; id="dup_1", write_output=true, output_dir=out)
            t2 = BatchTask(_BATCH_SOLOVEV; id="dup_2", write_output=true, output_dir=out)
            @test_throws ArgumentError run_batch([t1, t2])
            @test_throws ArgumentError run_batch([BatchTask(_BATCH_SOLOVEV; id="same_deck", write_output=true, output_dir=_BATCH_SOLOVEV)])

            # Symlinked duplicate output directories and symlink/.. deck collisions must be rejected.
            if Sys.isunix()
                real_out = joinpath(dir, "real_out")
                mkpath(real_out)
                sym_out = joinpath(dir, "sym_out")
                symlink(real_out, sym_out)
                s1 = BatchTask(_BATCH_SOLOVEV; id="sym_1", write_output=true, output_dir=joinpath(real_out, "sub"))
                s2 = BatchTask(_BATCH_SOLOVEV; id="sym_2", write_output=true, output_dir=joinpath(sym_out, "sub"))
                @test_throws ArgumentError run_batch([s1, s2])

                # A deck path containing symlink/.. resolving back to output_dir must be caught.
                sub_dir = joinpath(dir, "nested", "inner")
                mkpath(sub_dir)
                link_to_inner = joinpath(dir, "link_inner")
                symlink(sub_dir, link_to_inner)
                deck_via_dotdot = joinpath(link_to_inner, "..")
                @test_throws ArgumentError run_batch([
                    BatchTask(deck_via_dotdot; id="dotdot_collide", write_output=true, output_dir=joinpath(dir, "nested"))
                ])

                # A non-existent segment followed by .. onto a symlink to deck_dir must also be caught.
                link_to_deck = joinpath(dir, "link_deck")
                symlink(joinpath(dir, "nested"), link_to_deck)
                missing_then_link = joinpath(dir, "missing_dir", "..", "link_deck")
                @test_throws ArgumentError run_batch([
                    BatchTask(joinpath(dir, "nested"); id="missing_link_collide", write_output=true, output_dir=missing_then_link)
                ])
                # Two output_dirs aliasing through missing/../link must also be caught as duplicates.
                @test_throws ArgumentError run_batch([
                    BatchTask(_BATCH_SOLOVEV; id="dup_a", write_output=true, output_dir=joinpath(dir, "nested")),
                    BatchTask(_BATCH_SOLOVEV; id="dup_b", write_output=true, output_dir=missing_then_link)
                ])
                # Chained missing/../symlink/.. must collapse missing/.., resolve symlink, then apply ..
                chained_dotdot = joinpath(dir, "missing_dir", "..", "link_inner", "..")
                @test_throws ArgumentError run_batch([
                    BatchTask(joinpath(dir, "nested"); id="chained_collide", write_output=true, output_dir=chained_dotdot)
                ])
            end

            # _build_load_path preserves @v#.#, inherited JULIA_LOAD_PATH, and explicitly empty JULIA_LOAD_PATH="".
            BR = GeneralizedPerturbedEquilibrium.BatchRunner
            lp_default = BR._build_load_path(Dict{String,String}(), ["/opt/extra"])
            @test occursin("@v#.#", lp_default)
            @test occursin("/opt/extra", lp_default)
            @test endswith(lp_default, "@stdlib")
            sep = Sys.iswindows() ? ";" : ":"
            lp_inherit = BR._build_load_path(Dict("JULIA_LOAD_PATH" => join(["@", "/opt/keep", "@stdlib"], sep)), ["/opt/extra"])
            @test lp_inherit == join(["@", "/opt/keep", "/opt/extra", "@stdlib"], sep)
            lp_empty = BR._build_load_path(Dict("JULIA_LOAD_PATH" => ""), ["/opt/extra"])
            @test lp_empty == "/opt/extra"
        end
    end

    @testset "persistent worker reuse and bit-exact duplicate decks" begin
        tasks = [BatchTask(_BATCH_SOLOVEV; id="repeat_$(i)") for i in 1:3]
        results = run_batch(tasks; nworkers=2, task_timeout_s=900.0,
            worker_startup_timeout_s=300.0)
        @test length(results) == length(tasks)
        @test [r.id for r in results] == [t.id for t in tasks]
        @test [r.deck_dir for r in results] == [t.deck_dir for t in tasks]
        @test all(r -> r.ok, results)
        @test all(r -> r.error === nothing, results)
        @test all(r -> haskey(r.metrics, "et1"), results)
        et1 = [Float64(r.metrics["et1"]) for r in results]
        @test all(isfinite, et1)
        @test allequal(et1)
        # Verify genuine OS-process reuse: 3 tasks over <= 2 distinct worker PIDs means at least one PID served >= 2 tasks.
        pids = [r.worker_pid for r in results]
        @test all(>(0), pids)
        @test 1 <= length(unique(pids)) <= 2
        @test maximum(count(==(p), pids) for p in unique(pids)) >= 2
        @test all(r -> r.wall_s >= 0.0, results)
        if Sys.islinux()
            @test all(r -> isfinite(r.rss_mib) && r.rss_mib > 0.0, results)
            # Every child must be dead and reaped before run_batch returns.
            @test all(p -> !isdir("/proc/$p"), unique(pids))
        end
    end

    @testset "write_output isolates gpec.h5 per task (including relative output_dir)" begin
        mktempdir() do dir
            out1 = joinpath(dir, "case_1")
            rel_out2 = relpath(joinpath(dir, "case_2"))
            tasks = [
                BatchTask(_BATCH_SOLOVEV; id="w1", write_output=true, output_dir=out1),
                BatchTask(_BATCH_SOLOVEV; id="w2", write_output=true, output_dir=rel_out2)
            ]
            results = run_batch(tasks; nworkers=1, task_timeout_s=900.0,
                worker_startup_timeout_s=300.0)
            @test all(r -> r.ok, results)
            @test isfile(joinpath(out1, "gpec.h5"))
            @test h5read(joinpath(out1, "gpec.h5"), "Info/git_version") == GeneralizedPerturbedEquilibrium._gpec_git_version()
            @test isfile(joinpath(dir, "case_2", "gpec.h5"))
            @test !isfile(joinpath(_BATCH_SOLOVEV, rel_out2, "gpec.h5"))
            @test results[1].metrics["et1"] == results[2].metrics["et1"]
            @test results[1].worker_pid == results[2].worker_pid
        end
    end

    @testset "a bad deck does not take down the pool" begin
        mktempdir() do dir
            missing_deck = joinpath(dir, "does_not_exist")
            tasks = [
                BatchTask(_BATCH_SOLOVEV; id="good_before"),
                BatchTask(missing_deck; id="bad_deck"),
                BatchTask(_BATCH_SOLOVEV; id="good_after")
            ]
            results = run_batch(tasks; nworkers=2, task_timeout_s=900.0,
                worker_startup_timeout_s=300.0)
            @test length(results) == 3
            @test results[2].id == "bad_deck"
            @test !results[2].ok
            @test results[2].error !== nothing
            @test !isempty(results[2].error)
            @test results[1].ok
            @test results[3].ok
            @test results[1].metrics["et1"] == results[3].metrics["et1"]
        end
    end

    @testset "timed-out worker is killed, replaced, and does not poison later tasks" begin
        # Task 1 records the initial worker PID; Task 2 (multi-n DIII-D) exceeds the 2 s timeout,
        # forcing the pool to SIGKILL that worker; Task 3 runs on a fresh replacement PID.
        mktempdir() do dir
            missing_deck = joinpath(dir, "missing_deck")
            slow_deck = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
            tasks = [
                BatchTask(missing_deck; id="before_timeout"),
                BatchTask(slow_deck; id="will_timeout", nn_modes=[1, 2, 3]),
                BatchTask(missing_deck; id="after_timeout")
            ]
            results = run_batch(tasks; nworkers=1, task_timeout_s=2.0,
                worker_startup_timeout_s=300.0)
            @test length(results) == 3
            @test !results[1].ok && results[1].worker_pid > 0
            @test !occursin("timed out", results[1].error)
            @test !results[2].ok && occursin("timed out", results[2].error)
            @test results[2].worker_pid == results[1].worker_pid
            @test !results[3].ok && results[3].worker_pid > 0
            @test !occursin("timed out", results[3].error)
            @test results[3].worker_pid != results[1].worker_pid
            if Sys.islinux()
                @test !isdir("/proc/$(results[1].worker_pid)")
                @test !isdir("/proc/$(results[3].worker_pid)")
            end
        end
    end

    @testset "invalid blas_lib fails worker startup cleanly" begin
        task = BatchTask(_BATCH_SOLOVEV; id="bad_blas")
        results = run_batch([task]; nworkers=1, blas_lib="/nonexistent/libfake_blas.so",
            task_timeout_s=300.0, worker_startup_timeout_s=300.0)
        @test length(results) == 1
        @test !results[1].ok
        @test results[1].error !== nothing
        @test occursin("worker startup failed", results[1].error)
    end

    @testset "multi-n shared auto grid (custom singfac_min and non-contiguous modes)" begin
        mktempdir() do dir
            deck = TOML.parsefile(joinpath(_BATCH_SOLOVEV_MULTI_N, "gpec.toml"))
            deck["Equilibrium"]["grid_type"] = "auto"
            deck["Equilibrium"]["mpsi"] = 0
            deck["Equilibrium"]["psi_accuracy"] = 0.01
            deck["ForceFreeStates"]["singfac_min"] = 2e-4
            open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")

            task = BatchTask(dir; id="multi_n_auto", nn_modes=[1, 3],
                shared_auto_grid=true, write_output=false)
            out = joinpath(dir, "saved")
            saved = BatchTask(dir; id="saved", nn_modes=[1, 3], write_output=true, output_dir=out)
            results = run_batch([task, saved]; nworkers=1, task_timeout_s=900.0,
                worker_startup_timeout_s=300.0)
            @test length(results) == 2
            @test all(r -> r.ok, results)
            result = first(results)
            @test haskey(result.metrics, "n_1")
            @test haskey(result.metrics, "n_3")
            @test isfinite(Float64(result.metrics["n_1"]["et1"]))
            @test isfinite(Float64(result.metrics["n_3"]["et1"]))
            @test !isfile(joinpath(dir, "gpec.h5"))
            @test !isfile(joinpath(dir, "gpec_n1.h5"))
            @test !isfile(joinpath(dir, "gpec_n3.h5"))
            for n in saved.nn_modes
                path = joinpath(out, "gpec_n$(n).h5")
                replay = GeneralizedPerturbedEquilibrium.main([path]; write_output=false)
                h5open(path, "r") do h
                    @test read(h["Info/git_version"]) == GeneralizedPerturbedEquilibrium._gpec_git_version()
                    @test read(h["Equilibrium/Profiles/psi"]) == replay.equil.profiles.xs
                    alpha = read(h["LocalStability/alpha_critical"])
                    @test !isempty(alpha)
                    @test isfinite.(alpha) == isfinite.(replay.local_stability.alpha_critical)
                    @test isapprox(alpha, replay.local_stability.alpha_critical; nans=true, rtol=1e-10)
                    @test read(h["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"]) ≈ replay.ffs.free_boundary.et
                end
            end
        end
    end

    @testset "LPT static scheduling, fallback safety and determinism" begin
        BR = GeneralizedPerturbedEquilibrium.BatchRunner
        mktempdir() do dir
            function _write_deck(name, text)
                d = joinpath(dir, name)
                mkpath(d)
                write(joinpath(d, "gpec.toml"), text)
                return d
            end

            d_sol_n1 = _write_deck("sol_n1", "[Equilibrium]\ngrid_type = \"core_edge_packed\"\n[ForceFreeStates]\nnn = 1\n")
            d_sol_n2 = _write_deck("sol_n2", "[Equilibrium]\ngrid_type = \"core_edge_packed\"\n[ForceFreeStates]\nnn = 2\n")
            d_sol_auto_vec = _write_deck("sol_auto_vec", "[Equilibrium]\ngrid_type = \"auto\"\n[ForceFreeStates]\nnn = [1, 2]\n")
            d_efit_fixed = _write_deck("efit_fixed", "[Equilibrium]\neq_type = \"efit\"\ngrid_type = \"core_edge_packed\"\n[ForceFreeStates]\nnn = 1\n")
            d_efit_auto = _write_deck("efit_auto", "[Equilibrium]\neq_type = \"efit_by_inversion\"\ngrid_type = \"auto\"\n[ForceFreeStates]\nnn = 1\n")
            d_missing = joinpath(dir, "does_not_exist")
            d_bad_toml = _write_deck("bad_toml", "[[[ not valid toml")
            d_empty_nn = _write_deck("empty_nn", "[ForceFreeStates]\nnn = []\n")
            d_bool_nn = _write_deck("bool_nn", "[ForceFreeStates]\nnn = true\n")
            d_bad_ffs = _write_deck("bad_ffs", "ForceFreeStates = 42\n")

            @test BR._task_cost(BatchTask(d_sol_n1; nn_modes=Int[])) == 1.0
            @test BR._task_cost(BatchTask(d_sol_n2; nn_modes=Int[])) == 4.0
            @test BR._task_cost(BatchTask(d_sol_auto_vec; nn_modes=Int[])) == 12.0
            @test BR._task_cost(BatchTask(d_efit_fixed; nn_modes=Int[])) == 2.5
            @test BR._task_cost(BatchTask(d_efit_auto; nn_modes=Int[])) == 3.75
            @test BR._task_cost(BatchTask(d_efit_auto; nn_modes=[1, 2, 3])) == 3.0 * 9.0 * 2.5 * 1.5
            for d_fallback in (d_missing, d_bad_toml, d_empty_nn, d_bool_nn, d_bad_ffs)
                @test BR._task_cost(BatchTask(d_fallback; nn_modes=Int[])) == 1.0
            end

            tasks = [
                BatchTask(d_sol_n1; id="t1_sol_n1"),
                BatchTask(d_missing; id="t2_missing"),
                BatchTask(d_efit_auto; id="t3_efit_auto_m3", nn_modes=[1, 2, 3]),
                BatchTask(d_bad_toml; id="t4_bad_toml"),
                BatchTask(d_sol_auto_vec; id="t5_sol_auto_vec"),
                BatchTask(d_efit_fixed; id="t6_efit_fixed"),
                BatchTask(d_sol_n2; id="t7_sol_n2"),
                BatchTask(d_sol_n1; id="t8_sol_n1_tie")
            ]
            # Single active worker preserves strict FIFO ordering.
            @test BR._schedule_order(tasks, 1) == collect(1:length(tasks))

            # Multiple active workers dispatch in descending cost order with deterministic index tie-breaking.
            ord = BR._schedule_order(tasks, 2)
            @test ord == [3, 5, 7, 6, 1, 2, 4, 8]
            @test ord == BR._schedule_order(tasks, 4)

            # Live multi-worker batch with mixed valid + invalid TOML decks returns results in original input order.
            live_tasks = [
                BatchTask(_BATCH_SOLOVEV; id="light_first"),
                BatchTask(d_bad_toml; id="malformed_toml"),
                BatchTask(_BATCH_SOLOVEV; id="heavier_multi", nn_modes=[1, 2]),
                BatchTask(d_missing; id="missing_last")
            ]
            results = run_batch(live_tasks; nworkers=2, task_timeout_s=900.0,
                worker_startup_timeout_s=300.0)
            @test [r.id for r in results] == [t.id for t in live_tasks]
            @test results[1].ok && isfinite(Float64(results[1].metrics["et1"]))
            @test !results[2].ok && results[2].error !== nothing && !isempty(results[2].error)
            @test results[3].ok && haskey(results[3].metrics, "n_1") && haskey(results[3].metrics, "n_2")
            @test !results[4].ok && results[4].error !== nothing && !isempty(results[4].error)
            @test Float64(results[3].metrics["n_1"]["et1"]) == Float64(results[1].metrics["et1"])
        end
    end

    @testset "heap_size_hint defaults, overrides, opt-out, inherited flags, and allocator env hygiene" begin
        BR = GeneralizedPerturbedEquilibrium.BatchRunner
        @test BR._resolve_heap_size_hint(nothing) == "1.5G"
        @test BR._resolve_heap_size_hint("4G") == "4G"
        @test BR._resolve_heap_size_hint(" 1.5G ") == "1.5G"
        @test BR._resolve_heap_size_hint("") === nothing
        @test BR._resolve_heap_size_hint("   ") === nothing
        @test BR._resolve_heap_size_hint("none") === nothing
        @test BR._resolve_heap_size_hint("NONE") === nothing
        @test BR._resolve_heap_size_hint(:none) === nothing
        @test_throws ArgumentError BR._resolve_heap_size_hint(:invalid_hint)
        @test_throws ArgumentError run_batch([BatchTask(_BATCH_SOLOVEV; id="bad_hint")]; heap_size_hint=:invalid_hint)

        cmd_default = BR._worker_cmd(1, "julia", ".", 1, 1, nothing, nothing, String[],
            BR._resolve_heap_size_hint(nothing), "worker.jl", "TOK")
        @test "--heap-size-hint=1.5G" in cmd_default
        opts = Base.JLOptions()
        opts.check_bounds == 1 && @test "--check-bounds=yes" in cmd_default
        opts.check_bounds == 2 && @test "--check-bounds=no" in cmd_default
        opts.opt_level != 2 && @test "--optimize=$(Int(opts.opt_level))" in cmd_default
        cpu_target = opts.cpu_target == C_NULL ? "native" : unsafe_string(opts.cpu_target)
        (cpu_target != "native" && !isempty(cpu_target)) && @test "-C$(cpu_target)" in cmd_default

        cmd_override = BR._worker_cmd(1, "julia", ".", 1, 1, nothing, nothing, String[],
            BR._resolve_heap_size_hint("3G"), "worker.jl", "TOK")
        @test "--heap-size-hint=3G" in cmd_override
        for opt_out in ("", "none", :none)
            cmd_none = BR._worker_cmd(1, "julia", ".", 1, 1, nothing, nothing, String[],
                BR._resolve_heap_size_hint(opt_out), "worker.jl", "TOK")
            @test !any(arg -> startswith(arg, "--heap-size-hint"), cmd_none)
        end

        env_default = BR._worker_env(Dict{String,String}(), 1, 1, String[])
        @test env_default["MALLOC_MMAP_THRESHOLD_"] == "131072"
        @test env_default["MALLOC_ARENA_MAX"] == "2"
        env_custom = BR._worker_env(Dict("MALLOC_MMAP_THRESHOLD_" => "262144", "MALLOC_ARENA_MAX" => "4"), 1, 1, String[])
        @test env_custom["MALLOC_MMAP_THRESHOLD_"] == "262144"
        @test env_custom["MALLOC_ARENA_MAX"] == "4"

        # Live worker runs cleanly with heap_size_hint opt-out (:none) and slimmed scalar sweep
        # matches write_output=true bit-for-bit.
        mktempdir() do out_dir
            t_slim = BatchTask(_BATCH_SOLOVEV; id="opt_out_hint", write_output=false)
            t_full = BatchTask(_BATCH_SOLOVEV; id="with_output", write_output=true, output_dir=joinpath(out_dir, "out"))
            results = run_batch([t_slim, t_full];
                nworkers=1, heap_size_hint=:none, task_timeout_s=900.0, worker_startup_timeout_s=300.0)
            @test length(results) == 2 && results[1].ok && results[2].ok
            @test isfinite(Float64(results[1].metrics["et1"]))
            @test Float64(results[1].metrics["et1"]) == Float64(results[2].metrics["et1"])
            @test Float64(results[1].metrics["et1_im"]) == Float64(results[2].metrics["et1_im"])
            @test Float64(results[1].metrics["q95"]) == Float64(results[2].metrics["q95"])
        end
    end

    @testset "malloc_trim probe portability and safety" begin
        BR = GeneralizedPerturbedEquilibrium.BatchRunner
        @test BR._probe_c_symbol(:__gpec_nonexistent_malloc_trim_sym__) == C_NULL
        @test BR._malloc_trim(C_NULL) == Cint(0)
        ptr = BR._probe_c_symbol(:malloc_trim)
        @test ptr isa Ptr{Cvoid}
        @test BR._malloc_trim(ptr) in (Cint(0), Cint(1))
    end

    @testset "JSONL codec and BatchTaskResult display" begin
        BR = GeneralizedPerturbedEquilibrium.BatchRunner
        encoded = BR._json_encode_obj(
            "token" => "T\"\\1",
            "type" => "done",
            "worker_id" => 2,
            "task_id" => 7,
            "path" => "/tmp/a b/c\td",
            "ok" => true
        )
        parsed = BR._json_parse_flat_obj(encoded)
        @test parsed !== nothing
        @test parsed["token"] == "T\"\\1"
        @test parsed["type"] == "done"
        @test parsed["worker_id"] == 2
        @test parsed["task_id"] == 7
        @test parsed["path"] == "/tmp/a b/c\td"
        @test parsed["ok"] === true
        parsed_u = BR._json_parse_flat_obj("{\"type\":\"\\u0064one\",\"worker_id\":1}")
        @test parsed_u !== nothing && parsed_u["type"] == "done"
        @test BR._json_parse_flat_obj("not json") === nothing
        @test BR._json_parse_flat_obj("{\"a\":1} trailing") === nothing
        @test BR._json_parse_flat_obj("{\"a\":") === nothing
        bad_utf8 = String(UInt8[0x61, 0xff, 0x62])
        @test BR._json_escape(bad_utf8) == "a\\ufffdb"

        r_ok = BatchTaskResult("case_001", "/tmp/decks/case_001", true, 1.234, 2, 43210, 412.5,
            Dict{String,Any}("q0" => 1.5, "et1" => -0.12), nothing)
        r_err = BatchTaskResult("case_002", "/tmp/decks/case_002", false, 0.5, 1, 43211, NaN,
            Dict{String,Any}(), "ErrorException: " * repeat("x", 200) * "\nsecond line")
        for r in (r_ok, r_err)
            compact = repr(r)
            plain = repr(MIME"text/plain"(), r)
            @test !occursin('\n', compact) && length(compact) <= 160
            @test count('\n', plain) <= 15 && length(plain) <= 2000
        end
        @test occursin("case_001", repr(r_ok))
        @test occursin("Metrics", repr(MIME"text/plain"(), r_ok))
        @test occursin("Error", repr(MIME"text/plain"(), r_err))
    end
end
