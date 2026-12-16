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
            BatchTask(_BATCH_SOLOVEV; id="dup_id"),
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
                    BatchTask(_BATCH_SOLOVEV; id="dup_b", write_output=true, output_dir=missing_then_link),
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
                BatchTask(_BATCH_SOLOVEV; id="w2", write_output=true, output_dir=rel_out2),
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
                BatchTask(_BATCH_SOLOVEV; id="good_after"),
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
                BatchTask(missing_deck; id="after_timeout"),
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

    @testset "heap_size_hint defaults, overrides, opt-out and allocator env hygiene" begin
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

    @testset "hybrid slots_per_worker, gcthreads, heap scaling, and JSONL codec" begin
        BR = GeneralizedPerturbedEquilibrium.BatchRunner
        @test_throws ArgumentError run_batch([BatchTask(_BATCH_SOLOVEV; id="bad_slots")]; slots_per_worker=0)
        @test_throws ArgumentError run_batch([BatchTask(_BATCH_SOLOVEV; id="bad_gc")]; gcthreads="0,1")
        @test_throws ArgumentError run_batch([BatchTask(_BATCH_SOLOVEV; id="bad_gc2")]; gcthreads="2;rm")
        @test_throws ArgumentError run_batch([BatchTask(_BATCH_SOLOVEV; id="bad_gc_sym")]; gcthreads=:auto)

        @test BR._resolve_heap_size_hint(nothing, 1) == "1.5G"
        @test BR._resolve_heap_size_hint(nothing, 2) == "3G"
        @test BR._resolve_heap_size_hint(nothing, 3) == "4.5G"
        @test BR._resolve_heap_size_hint(nothing, 4) == "6G"
        @test BR._resolve_heap_size_hint("5G", 4) == "5G"
        @test BR._resolve_heap_size_hint("", 4) === nothing
        @test BR._resolve_heap_size_hint("none", 4) === nothing
        @test BR._resolve_heap_size_hint(:none, 4) === nothing

        @test BR._resolve_gcthreads(nothing, 1) === nothing
        @test BR._resolve_gcthreads(nothing, 2) == "2,1"
        @test BR._resolve_gcthreads(nothing, 4) == "2,1"
        @test BR._resolve_gcthreads("3,1", 1) == "3,1"
        @test BR._resolve_gcthreads("", 4) === nothing
        @test BR._resolve_gcthreads("none", 4) === nothing
        @test BR._resolve_gcthreads(:none, 4) === nothing

        cmd_4 = BR._worker_cmd(1, "julia", ".", 4, 1, nothing, nothing, String[],
            BR._resolve_heap_size_hint(nothing, 4), "worker.jl", "TOK", 4,
            BR._resolve_gcthreads(nothing, 4))
        @test "--heap-size-hint=6G" in cmd_4
        @test "--gcthreads=2,1" in cmd_4
        @test cmd_4[end] == "4"

        # JSONL flat-object round-trip including quotes, backslashes, control chars, and \uXXXX escapes.
        encoded = BR._json_encode_obj(
            "token" => "T\"\\1",
            "type" => "done",
            "worker_id" => 2,
            "task_id" => 7,
            "attempt" => 3,
            "path" => "/tmp/a b/c\td",
            "ok" => true,
        )
        parsed = BR._json_parse_flat_obj(encoded)
        @test parsed !== nothing
        @test parsed["token"] == "T\"\\1"
        @test parsed["type"] == "done"
        @test parsed["worker_id"] == 2
        @test parsed["task_id"] == 7
        @test parsed["attempt"] == 3
        @test parsed["path"] == "/tmp/a b/c\td"
        @test parsed["ok"] === true
        parsed_u = BR._json_parse_flat_obj("{\"type\":\"\\u0064one\",\"worker_id\":1}")
        @test parsed_u !== nothing && parsed_u["type"] == "done"
        @test BR._json_parse_flat_obj("not json") === nothing
        @test BR._json_parse_flat_obj("{\"a\":1} trailing") === nothing
        @test BR._json_parse_flat_obj("{\"a\":") === nothing

        # Strict (worker_id, task_id, attempt, run_id) ABA reply matching rejects stale attempts.
        entry = BR._InFlightEntry("w1_g2_t3_a2_s5", 3, 2, "req.toml", "resp.toml", 0.0, 10.0)
        in_flight = Dict{String,BR._InFlightEntry}(entry.run_id => entry)
        @test BR._match_reply(Dict{String,Any}("type" => "done", "worker_id" => 1, "task_id" => 3, "attempt" => 2, "run_id" => entry.run_id), 1, in_flight) === entry
        @test BR._match_reply(Dict{String,Any}("type" => "done", "worker_id" => 1, "task_id" => 3, "attempt" => 1, "run_id" => entry.run_id), 1, in_flight) === nothing
        @test BR._match_reply(Dict{String,Any}("type" => "done", "worker_id" => 2, "task_id" => 3, "attempt" => 2, "run_id" => entry.run_id), 1, in_flight) === nothing
        @test BR._match_reply(Dict{String,Any}("type" => "done", "worker_id" => 1, "task_id" => 4, "attempt" => 2, "run_id" => entry.run_id), 1, in_flight) === nothing
        @test BR._match_reply(Dict{String,Any}("type" => "done", "worker_id" => 1, "task_id" => 3, "attempt" => 2, "run_id" => "w1_g1_t3_a1_s1"), 1, in_flight) === nothing
    end

    @testset "hybrid slots_per_worker=2 and 4 match slots_per_worker=1 bit-for-bit" begin
        ref_tasks = [BatchTask(_BATCH_SOLOVEV; id="ref_1")]
        ref_res = only(run_batch(ref_tasks; nworkers=1, slots_per_worker=1,
            task_timeout_s=900.0, worker_startup_timeout_s=300.0))
        @test ref_res.ok

        for nslots in (2, 4)
            mktempdir() do out_root
                tasks = [
                    BatchTask(_BATCH_SOLOVEV; id="s$(nslots)_mem_$(i)", write_output=false)
                    for i in 1:nslots
                ]
                push!(tasks, BatchTask(_BATCH_SOLOVEV; id="s$(nslots)_h5", write_output=true,
                    output_dir=joinpath(out_root, "case_h5")))
                results = run_batch(tasks; nworkers=1, slots_per_worker=nslots,
                    task_timeout_s=900.0, worker_startup_timeout_s=300.0)
                @test length(results) == length(tasks)
                @test [r.id for r in results] == [t.id for t in tasks]
                @test all(r -> r.ok && r.error === nothing, results)
                # All tasks ran inside one single persistent worker process with `nslots` concurrent slots.
                pids = unique(r.worker_pid for r in results)
                @test length(pids) == 1 && pids[1] > 0
                @test isfile(joinpath(out_root, "case_h5", "gpec.h5"))
                for r in results
                    for key in ("q0", "q95", "qmin", "et1", "et1_im")
                        @test Float64(r.metrics[key]) === Float64(ref_res.metrics[key])
                    end
                end
                if Sys.islinux()
                    @test !isdir("/proc/$(pids[1])")
                end
            end
        end
    end

    @testset "multi-slot SIGKILL timeout re-queues innocent sibling, rejects ABA, and leaves zero orphans" begin
        if Sys.isunix()
            BR = GeneralizedPerturbedEquilibrium.BatchRunner
            mktempdir() do dir
                # Real OS child-process shim driven by BatchRunner's actual coordinator, pipe, and SIGKILL logic.
                # Replays the exact TLA+ fault scenario:
                #   1. Task 1 ("hang") occupies slot 1 and blocks past task_timeout_s (1.2 s).
                #   2. Task 2 ("warmup") completes in slot 2 at 0.3 s, freeing slot 2.
                #   3. Task 3 ("innocent") starts in slot 2 at ~0.35 s (deadline ~1.55 s) and sleeps 0.95 s,
                #      so at t = 1.2 s it is mid-flight and strictly innocent when PID 1 is SIGKILLed.
                #   4. Coordinator marks ONLY Task 1 timed out, re-queues Task 3, respawns PID 2,
                #      PID 2 emits a hostile stale ABA reply for (task 3, attempt 1) before attempt 2 finishes,
                #      coordinator drops the stale reply and accepts attempt 2 cleanly.
                marker = "GPEC_BATCH_FAKE_WORKER_$(getpid())_$(time_ns())"
                shim_jl = joinpath(dir, "fake_worker.jl")
                shim_exe = joinpath(dir, "fake_julia.sh")
                attempts_log = joinpath(dir, "attempts.log")
                write(shim_jl, """
                const _PROTO = let
                    proto_fd = ccall(:dup, Cint, (Cint,), Cint(1))
                    ccall(:fcntl, Cint, (Cint, Cint, Cint...), proto_fd, Cint(2), Cint(1))
                    flush(stdout)
                    ccall(:dup2, Cint, (Cint, Cint), Cint(2), Cint(1))
                    redirect_stdout(stderr)
                    fdio(proto_fd, true)
                end
                const _PROTO_LOCK = ReentrantLock()
                using TOML
                include($(repr(joinpath(@__DIR__, "..", "src", "BatchRunner.jl"))))
                const BR = Main.BatchRunner
                const _WID = parse(Int, ARGS[1])
                const _TOKEN = ARGS[5]
                const _SLOTS = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 1
                const _ATTEMPTS_LOG = $(repr(attempts_log))
                function emit(s::String)
                    lock(_PROTO_LOCK) do
                        println(_PROTO, s)
                        flush(_PROTO)
                    end
                end
                # Pre-warm TOML parsing/printing before emitting ready so JIT never steals task_timeout_s.
                let warm_io = IOBuffer()
                    TOML.print(warm_io, Dict{String,Any}("id" => "w", "metrics" => Dict{String,Any}("et1" => 1.0)))
                    TOML.parse(String(take!(warm_io)))
                end
                # Exercise stdout noise right after boot redirect (must never reach _PROTO).
                println("NOISE_ON_STDOUT_FROM_WORKER_", getpid())
                emit(BR._json_encode_obj("token" => _TOKEN, "type" => "ready", "worker_id" => _WID, "pid" => Int(getpid()), "slots" => _SLOTS))
                slot_tokens = Channel{Int}(_SLOTS)
                for s in 1:_SLOTS; put!(slot_tokens, s); end
                tasks = Task[]
                while !eof(stdin)
                    line = readline(stdin)
                    isempty(strip(line)) && continue
                    msg = BR._json_parse_flat_obj(line)
                    msg === nothing && continue
                    run_id = String(msg["run_id"])
                    task_id = Int(msg["task_id"])
                    attempt = Int(msg["attempt"])
                    req_path = String(msg["req_path"])
                    resp_path = String(msg["resp_path"])
                    tok = take!(slot_tokens)
                    push!(tasks, Threads.@spawn begin
                        try
                            req = TOML.parsefile(req_path)
                            id = String(req["id"])
                            open(_ATTEMPTS_LOG, "a") do io
                                println(io, id, "\\t", attempt, "\\t", getpid())
                            end
                            println("TASK_STDOUT_NOISE ", id, " att=", attempt)
                            if id == "hang_slot1"
                                sleep(30.0)
                            elseif id == "warmup_slot2"
                                sleep(0.25)
                            elseif id == "innocent_sibling"
                                if attempt == 1
                                    sleep(3.5)
                                else
                                    # Inject a hostile stale ABA reply for attempt 1 while attempt 2 is running.
                                    emit(BR._json_encode_obj("token" => _TOKEN, "type" => "done",
                                        "worker_id" => _WID, "task_id" => task_id, "attempt" => 1, "run_id" => run_id))
                                    emit(BR._json_encode_obj("token" => _TOKEN, "type" => "done",
                                        "worker_id" => _WID, "task_id" => task_id, "attempt" => 1, "run_id" => "stale_run_id"))
                                    sleep(0.15)
                                end
                            elseif id == "crash_ambiguous"
                                exit(137)
                            elseif id == "good_crash_sibling"
                                sleep(0.25)
                            end
                            out = Dict{String,Any}(
                                "id" => id, "deck_dir" => String(req["deck_dir"]), "ok" => true,
                                "wall_s" => 0.1,
                                "worker_id" => (id == "malformed_worker_id" ? "not_an_int" : _WID),
                                "worker_pid" => Int(getpid()),
                                "task_id" => task_id, "attempt" => attempt, "run_id" => run_id,
                                "rss_mib" => 42.0, "metrics" => Dict{String,Any}("et1" => Float64(attempt)),
                                "error" => "",
                            )
                            tmp = resp_path * ".tmp"
                            open(io -> TOML.print(io, out), tmp, "w")
                            mv(tmp, resp_path; force=true)
                            emit(BR._json_encode_obj("token" => _TOKEN, "type" => "done",
                                "worker_id" => _WID, "task_id" => task_id, "attempt" => attempt, "run_id" => run_id))
                        finally
                            put!(slot_tokens, tok)
                        end
                    end)
                end
                for t in tasks; try wait(t) catch end; end
                """)
                real_julia = joinpath(Sys.BINDIR, "julia")
                # Wrapper forwards worker CLI args to shim_jl while carrying unique `marker` in argv for pgrep.
                write(shim_exe, """
                #!/usr/bin/env bash
                shift_args=()
                saw_script=0
                for a in "\$@"; do
                    if [[ "\$saw_script" -eq 0 && "\$a" == *.jl ]]; then
                        saw_script=1
                        shift_args+=($(repr(shim_jl)))
                    else
                        shift_args+=("\$a")
                    fi
                done
                exec $(repr(real_julia)) "\${shift_args[@]}" $(repr(marker))
                """)
                chmod(shim_exe, 0o755)

                # Weight deck costs so LPT places hang_slot1 (cost 27) and warmup_slot2 (cost 4) first,
                # then innocent_sibling (cost 1) immediately enters slot 2 once warmup_slot2 finishes at 0.25 s.
                d_hang = joinpath(dir, "d_hang"); mkpath(d_hang)
                write(joinpath(d_hang, "gpec.toml"), "[ForceFreeStates]\nnn = [1, 2, 3]\n")
                d_warm = joinpath(dir, "d_warm"); mkpath(d_warm)
                write(joinpath(d_warm, "gpec.toml"), "[ForceFreeStates]\nnn = 2\n")
                d_sib = joinpath(dir, "d_sib"); mkpath(d_sib)
                write(joinpath(d_sib, "gpec.toml"), "[ForceFreeStates]\nnn = 1\n")

                tasks = [
                    BatchTask(d_hang; id="hang_slot1"),
                    BatchTask(d_warm; id="warmup_slot2"),
                    BatchTask(d_sib; id="innocent_sibling"),
                ]
                results = run_batch(tasks; nworkers=1, slots_per_worker=2, task_timeout_s=2.0,
                    worker_startup_timeout_s=60.0, julia_exe=shim_exe)

                @test length(results) == 3
                @test !results[1].ok && occursin("timed out", results[1].error)
                @test results[2].ok && results[2].worker_pid == results[1].worker_pid
                # Innocent sibling was killed in PID 1's blast radius (attempt 1), re-queued, and succeeded on PID 2 (attempt 2).
                @test results[3].ok && results[3].error === nothing
                @test results[3].worker_pid != results[1].worker_pid
                @test results[3].metrics["et1"] == 2.0
                log_lines = readlines(attempts_log)
                @test any(l -> startswith(l, "innocent_sibling\t1\t$(results[1].worker_pid)"), log_lines)
                @test any(l -> startswith(l, "innocent_sibling\t2\t$(results[3].worker_pid)"), log_lines)

                # Ambiguous multi-slot worker crash isolates both tasks into solo retries: good sibling succeeds, crasher fails.
                crash_tasks = [
                    BatchTask(d_warm; id="good_crash_sibling"),
                    BatchTask(d_sib; id="crash_ambiguous"),
                ]
                crash_res = run_batch(crash_tasks; nworkers=1, slots_per_worker=2, task_timeout_s=5.0,
                    worker_startup_timeout_s=60.0, julia_exe=shim_exe)
                @test crash_res[1].ok && crash_res[1].error === nothing
                @test !crash_res[2].ok && occursin("worker exited", crash_res[2].error)

                # Malformed response field types (e.g. non-integer worker_id) must become clean task failures
                # without crashing worker_loop, deadlocking sibling workers, or leaking processes.
                malformed_tasks = [
                    BatchTask(d_warm; id="malformed_worker_id"),
                    BatchTask(d_sib; id="good_after_malformed"),
                ]
                malformed_res = run_batch(malformed_tasks; nworkers=2, slots_per_worker=1, task_timeout_s=5.0,
                    worker_startup_timeout_s=60.0, julia_exe=shim_exe)
                @test length(malformed_res) == 2
                @test !malformed_res[1].ok && occursin("failed to parse worker response", malformed_res[1].error)
                @test malformed_res[2].ok && malformed_res[2].error === nothing

                # Verify zero orphan worker processes via both /proc and pgrep.
                if Sys.islinux()
                    for r in vcat(results, crash_res)
                        r.worker_pid > 0 && @test !isdir("/proc/$(r.worker_pid)")
                    end
                    pgrep_bin = Sys.which("pgrep")
                    if pgrep_bin !== nothing
                        @test !success(`$pgrep_bin -f $marker`)
                    end
                end
            end
        end

        # Real GPEC worker multi-slot timeout test: 1 slow DIII-D multi-n task + fast Solov'ev tasks on 1 worker (2 slots).
        # Use 6 unshared modes on DIII-D (>30 s even on fast CPUs) with a 15 s timeout so cold Solov'ev
        # siblings reliably complete well inside the budget on slower CI runners (--check-bounds=yes).
        slow_deck = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        real_tasks = [
            BatchTask(slow_deck; id="real_timeout_diiid", nn_modes=[1, 2, 3, 4, 5, 6],
                shared_auto_grid=false),
            BatchTask(_BATCH_SOLOVEV; id="real_sib_1"),
            BatchTask(_BATCH_SOLOVEV; id="real_sib_2"),
        ]
        real_res = run_batch(real_tasks; nworkers=1, slots_per_worker=2, task_timeout_s=15.0,
            worker_startup_timeout_s=300.0)
        @test !real_res[1].ok && occursin("timed out", real_res[1].error)
        @test real_res[2].ok && isfinite(Float64(real_res[2].metrics["et1"]))
        @test real_res[3].ok && isfinite(Float64(real_res[3].metrics["et1"]))
        @test Float64(real_res[2].metrics["et1"]) === Float64(real_res[3].metrics["et1"])
        if Sys.islinux()
            for r in real_res
                r.worker_pid > 0 && @test !isdir("/proc/$(r.worker_pid)")
            end
        end
    end

    @testset "_with_inner_threads serial guard and concurrent Vacuum cache safety" begin
        UT = GeneralizedPerturbedEquilibrium.Utilities
        @test UT._ALLOW_INNER_THREADS[] === true
        @test UT._use_threads() === (Threads.nthreads() > 1)
        @test UT._with_inner_threads(false) do
            @test UT._ALLOW_INNER_THREADS[] === false
            @test UT._use_threads() === false
            # Nested override restores properly on exit and exception.
            @test UT._with_inner_threads(true) do
                UT._ALLOW_INNER_THREADS[] === true
            end
            @test UT._ALLOW_INNER_THREADS[] === false
            true
        end
        @test UT._ALLOW_INNER_THREADS[] === true
        @test_throws ErrorException UT._with_inner_threads(false) do
            @test UT._use_threads() === false
            error("intentional rollback check")
        end
        @test UT._ALLOW_INNER_THREADS[] === true

        # Verify intra-solve @threads stays strictly on the calling task when _with_inner_threads(false) is active.
        Disp = GeneralizedPerturbedEquilibrium.Tearing.Dispersion
        caller_task = current_task()
        seen_serial = Set{Task}()
        seen_lock = ReentrantLock()
        UT._with_inner_threads(false) do
            Disp.brute_force_scan(q -> begin
                @lock seen_lock push!(seen_serial, current_task())
                q^2 - 1.0
            end, (-1.0, 1.0), (-1.0, 1.0); nre=6, nim=8, threaded=true)
        end
        @test seen_serial == Set([caller_task])

        if Threads.nthreads() > 1
            seen_par = Set{Task}()
            Disp.brute_force_scan(q -> begin
                @lock seen_lock push!(seen_par, current_task())
                sleep(0.002)
                q^2 - 1.0
            end, (-1.0, 1.0), (-1.0, 1.0); nre=4, nim=16, threaded=true)
            @test length(seen_par) > 1
        end

        # Concurrent stress on Vacuum.get_singular_quadrature across > MAX_CACHE_ENTRIES keys (triggers evictions).
        VAC = GeneralizedPerturbedEquilibrium.Vacuum
        VAC.reset_caches!()
        n_keys = 40
        keys_list = [(3 + (k % 4), 4 + (k ÷ 4), 3 + 2 * (k % 2)) for k in 0:(n_keys-1)]
        results_ok = fill(false, 4 * n_keys)
        Threads.@threads :greedy for idx in 1:(4*n_keys)
            pr, rd, io = keys_list[mod1(idx, n_keys)]
            qd = VAC.get_singular_quadrature(pr, rd, io)
            results_ok[idx] = (qd.PATCH_RAD == pr && qd.RAD_DIM == rd && qd.INTERP_ORDER == io)
        end
        @test all(results_ok)
        @test VAC._singular_quad_cache() !== nothing
    end

    @testset "static check: zero :static scheduling or executable threadid() in src/" begin
        src_root = abspath(joinpath(@__DIR__, "..", "src"))
        static_hits = String[]
        threadid_hits = String[]
        for (root, _, files) in walkdir(src_root)
            for fname in files
                endswith(fname, ".jl") || continue
                fpath = joinpath(root, fname)
                for (lineno, line) in enumerate(eachline(fpath))
                    occursin(":static", line) && push!(static_hits, "$(relpath(fpath, src_root)):$(lineno)")
                    code = first(split(line, '#'; limit=2))
                    occursin("threadid(", code) && push!(threadid_hits, "$(relpath(fpath, src_root)):$(lineno)")
                end
            end
        end
        @test isempty(static_hits)
        @test isempty(threadid_hits)
    end

    @testset "scripts/run_batch.jl CLI --slots-per-worker and --gcthreads" begin
        script = abspath(joinpath(@__DIR__, "..", "scripts", "run_batch.jl"))
        project = abspath(joinpath(@__DIR__, ".."))
        julia_exe = joinpath(Sys.BINDIR, "julia")
        help_out = read(`$julia_exe --startup-file=no --project=$project $script --help`, String)
        @test occursin("--slots-per-worker", help_out)
        @test occursin("--gcthreads", help_out)
        @test occursin("--sysimage", help_out)
        @test occursin("AOCL", help_out)
        @test occursin("zpbtrf", help_out)
        @test occursin("configure_hybrid_blas!", help_out)

        mktempdir() do dir
            json_out = joinpath(dir, "summary.json")
            toml_out = joinpath(dir, "summary.toml")
            cmd = Cmd([julia_exe, "--startup-file=no", "--project=$project", script,
                "--workers", "1", "--slots-per-worker", "2", "--gcthreads", "2,1",
                "--timeout", "300", "--json-out", json_out, "--toml-out", toml_out,
                _BATCH_SOLOVEV, _BATCH_SOLOVEV])
            out = read(cmd, String)
            @test occursin("Tasks: 2   succeeded: 2   failed: 0", out)
            @test isfile(json_out) && occursin("\"succeeded\": 2", read(json_out, String))
            @test isfile(toml_out)
            summary = TOML.parsefile(toml_out)
            @test summary["tasks"] == 2
            @test summary["succeeded"] == 2
            @test summary["failed"] == 0
            @test summary["successful_solves"] == 2
            @test summary["solves_per_minute"] ≈ 120 / summary["wall_s"]
            @test haskey(summary, "sum_worker_max_post_task_rss_mib")
            @test !haskey(summary, "aggregate_peak_rss_mib")
            @test occursin("\"successful_solves\": 2", read(json_out, String))
            @test occursin("\"sum_worker_max_post_task_rss_mib\"", read(json_out, String))
            @test length(summary["results"]) == 2
            @test summary["results"][1]["worker_pid"] == summary["results"][2]["worker_pid"]
            @test Float64(summary["results"][1]["metrics"]["et1"]) === Float64(summary["results"][2]["metrics"]["et1"])
        end
    end

    @testset "--sysimage validation, worker command placement, and live forwarding" begin
        BR = GeneralizedPerturbedEquilibrium.BatchRunner
        mktempdir() do dir
            dummy_so = joinpath(dir, "custom.so")
            write(dummy_so, "placeholder")
            @test BR._resolve_sysimage(nothing) === nothing
            @test BR._resolve_sysimage(dummy_so) == realpath(dummy_so)
            @test_throws ArgumentError BR._resolve_sysimage("")
            @test_throws ArgumentError BR._resolve_sysimage("   ")
            @test_throws ArgumentError BR._resolve_sysimage(joinpath(dir, "missing.so"))
            @test_throws ArgumentError BR._resolve_sysimage(dir)

            task = BatchTask(_BATCH_SOLOVEV; id="sysimg_val")
            @test_throws ArgumentError run_batch([task]; sysimage="")
            @test_throws ArgumentError run_batch([task]; sysimage=joinpath(dir, "missing.so"))
            @test_throws ArgumentError run_batch([task]; sysimage=dir)

            if Sys.isunix()
                link_so = joinpath(dir, "link_custom.so")
                symlink(dummy_so, link_so)
                @test BR._resolve_sysimage(link_so) == realpath(dummy_so)
            end

            cmd_no_sys = BR._worker_cmd(1, "julia", ".", 2, 1, nothing, nothing, String[],
                "1.5G", "worker.jl", "TOK", 1, nothing)
            @test !any(arg -> startswith(arg, "--sysimage"), cmd_no_sys)

            cmd_with_sys = BR._worker_cmd(1, "julia", ".", 2, 1, nothing, nothing, String[],
                "1.5G", "worker.jl", "TOK", 1, nothing, "/opt/gpec.so")
            idx_startup = findfirst(==("--startup-file=no"), cmd_with_sys)
            idx_sys = findfirst(==("--sysimage=/opt/gpec.so"), cmd_with_sys)
            idx_proj = findfirst(==("--project=."), cmd_with_sys)
            @test idx_startup !== nothing && idx_sys !== nothing && idx_proj !== nothing
            @test idx_startup < idx_sys < idx_proj
        end

        # Live forwarding of the active Julia sysimage matches no-sysimage bit-for-bit
        # on both API and CLI paths.
        base_sysimg = unsafe_string(Base.JLOptions().image_file)
        @test isfile(base_sysimg)
        ref_res = only(run_batch([BatchTask(_BATCH_SOLOVEV; id="no_sysimg")];
            nworkers=1, task_timeout_s=900.0, worker_startup_timeout_s=300.0))
        sys_res = only(run_batch([BatchTask(_BATCH_SOLOVEV; id="with_sysimg")];
            nworkers=1, sysimage=base_sysimg, task_timeout_s=900.0,
            worker_startup_timeout_s=300.0))
        @test ref_res.ok && sys_res.ok
        for key in ("q0", "q95", "qmin", "et1", "et1_im")
            @test Float64(sys_res.metrics[key]) === Float64(ref_res.metrics[key])
        end

        script = abspath(joinpath(@__DIR__, "..", "scripts", "run_batch.jl"))
        project = abspath(joinpath(@__DIR__, ".."))
        julia_exe = joinpath(Sys.BINDIR, "julia")
        cli_cmd = Cmd([julia_exe, "--startup-file=no", "--project=$project", script,
            "--workers", "1", "--sysimage", base_sysimg, "--timeout", "300", _BATCH_SOLOVEV])
        cli_out = read(cli_cmd, String)
        @test occursin("Tasks: 1   succeeded: 1   failed: 0", cli_out)

        bad_cli = ignorestatus(Cmd([julia_exe, "--startup-file=no", "--project=$project", script,
            "--workers", "1", "--sysimage", "/nonexistent/gpec_missing.so", _BATCH_SOLOVEV]))
        @test !success(pipeline(bad_cli; stdout=devnull, stderr=devnull))
    end

    @testset "scripts/build_sysimage.jl CLI, arg parsing, and external build-env guard" begin
        build_script = abspath(joinpath(@__DIR__, "..", "scripts", "build_sysimage.jl"))
        @test isfile(build_script)
        julia_exe = joinpath(Sys.BINDIR, "julia")
        help_out = read(`$julia_exe --startup-file=no $build_script --help`, String)
        for token in ("--output", "--project", "--extra-pkgs", "--cpu-target", "native",
                      "znver5", "--precompile-script", "--build-env", "--incremental",
                      "--no-incremental", "Project.toml")
            @test occursin(token, help_out)
        end

        sandbox = Module()
        Base.include(sandbox, build_script)
        defaults = Base.invokelatest(sandbox.parse_args, String[])
        @test defaults["help"] === false
        @test defaults["cpu_target"] == "native"
        @test defaults["incremental"] === true
        @test isempty(defaults["extra_pkgs"])
        @test !startswith(defaults["output"], abspath(joinpath(@__DIR__, "..")))

        mktempdir() do dir
            pre_file = joinpath(dir, "pre.jl")
            write(pre_file, "using GeneralizedPerturbedEquilibrium\n")
            env_dir = joinpath(dir, "pc_env")
            mkpath(env_dir)
            out_so = joinpath(dir, "out.so")
            parsed = Base.invokelatest(sandbox.parse_args, [
                "--output", out_so,
                "--project", abspath(joinpath(@__DIR__, "..")),
                "--extra-pkgs", "IMASdd,ExtraPkg",
                "--cpu-target=generic;znver5,clone_all",
                "--precompile-script", pre_file,
                "--build-env", env_dir,
                "--no-incremental",
            ])
            @test parsed["output"] == abspath(out_so)
            @test parsed["extra_pkgs"] == ["IMASdd", "ExtraPkg"]
            @test parsed["cpu_target"] == "generic;znver5,clone_all"
            @test parsed["precompile_script"] == abspath(pre_file)
            @test parsed["build_env"] == abspath(env_dir)
            @test parsed["incremental"] === false

            ErrT = getfield(sandbox, :BuildSysimageError)
            @test_throws ErrT Base.invokelatest(sandbox.parse_args, ["--unknown-flag"])
            @test_throws ErrT Base.invokelatest(sandbox.parse_args, ["--extra-pkgs", "bad;pkg"])
            @test_throws ErrT Base.invokelatest(sandbox.parse_args, ["--output", dir])
            @test_throws ErrT Base.invokelatest(sandbox.parse_args, ["--precompile-script", joinpath(dir, "nope.jl")])
            @test_throws ErrT Base.invokelatest(sandbox.parse_args, ["--build-env", joinpath(dir, "nope_env")])
            @test_throws ErrT Base.invokelatest(sandbox.parse_args, ["unexpected_positional"])

            # Default precompile workload covers every required GPEC stage.
            src_txt = Base.invokelatest(sandbox.default_precompile_script_source, String["IMASdd"])
            for needle in ("Riccati", "Forward", "Galerkin", "LocalStability", "TearingProblem",
                           "ErrorFields", "KineticForces", "verify_blas_abi", "using IMASdd")
                @test occursin(needle, src_txt)
            end

            # Explicit --build-env without PackageCompiler fails cleanly with actionable message.
            write(joinpath(env_dir, "Project.toml"), "")
            err_buf = IOBuffer()
            proc = run(pipeline(ignorestatus(`$julia_exe --startup-file=no $build_script --build-env $env_dir --output $out_so`);
                stdout=devnull, stderr=err_buf))
            err_text = String(take!(err_buf))
            @test !success(proc)
            @test occursin("PackageCompiler is not available", err_text)
            @test occursin("Project.toml", err_text)
            @test !isfile(out_so)
        end
    end

    @testset "BatchTaskResult display and CLI trailing-slash JSON metadata" begin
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

        script = abspath(joinpath(@__DIR__, "..", "scripts", "run_batch.jl"))
        project = abspath(joinpath(@__DIR__, ".."))
        julia_exe = joinpath(Sys.BINDIR, "julia")
        mktempdir() do dir
            json_path = joinpath(dir, "summary.json")
            cli_cmd = Cmd([julia_exe, "--startup-file=no", "--project=$project", script,
                "--workers", "1", "--timeout", "300", "--json-out", json_path,
                _BATCH_SOLOVEV * "/"])
            @test success(pipeline(cli_cmd; stdout=devnull, stderr=devnull))
            raw_json = read(json_path, String)
            expected_id = "1_" * basename(_BATCH_SOLOVEV)
            @test occursin("\"id\": \"$expected_id\"", raw_json)
            @test occursin("\"deck_dir\":", raw_json)
            @test occursin(basename(_BATCH_SOLOVEV), raw_json)
        end

        sandbox = @eval module $(gensym(:RunBatchSandbox)) end
        Base.include(sandbox, script)
        summary = Base.invokelatest(sandbox.batch_summary, [r_ok, r_err], [1, 2, 3], 30.0)
        @test summary.successful_solves == 3
        @test summary.solves_per_minute == 6.0
        @test summary.sum_worker_max_post_task_rss_mib == r_ok.rss_mib
        failed = Base.invokelatest(sandbox.batch_summary, [r_err], Int[], 30.0)
        @test failed.solves_per_minute == 0.0
        @test isnan(failed.sum_worker_max_post_task_rss_mib)
        escaped = Base.invokelatest(sandbox.json_escape, "a\x00b\x07c\nd\"e\\f")
        @test escaped == "a\\u0000b\\u0007c\\nd\\\"e\\\\f"
        bad_utf8 = String(UInt8[0x61, 0xff, 0x62])
        @test Base.invokelatest(sandbox.json_escape, bad_utf8) == "a\\ufffdb"
        @test BatchRunner._json_escape(bad_utf8) == "a\\ufffdb"
    end

    if Sys.islinux()
        @testset "forking julia_exe wrapper reports clear parent PID diagnostic" begin
            project = abspath(joinpath(@__DIR__, ".."))
            julia_exe = joinpath(Sys.BINDIR, "julia")
            mktempdir() do dir
                wrapper = joinpath(dir, "fork_julia.sh")
                write(wrapper, "#!/bin/sh\n\"$julia_exe\" \"\$@\" &\nwait \$!\n")
                chmod(wrapper, 0o755)
                res = run_batch([BatchTask(_BATCH_SOLOVEV; id="fork_check")];
                    nworkers=1, threads_per_worker=1, blas_threads=1,
                    julia_exe=wrapper, project=project, log_dir=dir,
                    task_timeout_s=60.0, worker_startup_timeout_s=30.0)
                @test length(res) == 1
                @test !res[1].ok
                @test res[1].error !== nothing
                @test occursin("parent PID mismatch", res[1].error)
            end
        end

        @testset "coordinator death (SIGKILL and SIGTERM) leaves zero orphan workers" begin
            project = abspath(joinpath(@__DIR__, ".."))
            julia_exe = joinpath(Sys.BINDIR, "julia")
            slow_deck = abspath(joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example"))
            for (label, sig) in (("SIGKILL", Base.SIGKILL), ("SIGTERM", Base.SIGTERM))
                mktempdir() do dir
                    out1 = joinpath(dir, "out1")
                    out2 = joinpath(dir, "out2")
                    ipc_parent = joinpath(dir, "ipc_tmp")
                    mkdir(ipc_parent)
                    driver = joinpath(dir, "coord.jl")
                    # Run a fast Solovev task first (writing out1/gpec.h5 as a deterministic barrier
                    # proving the worker booted, installed PR_SET_PDEATHSIG, and loaded GPEC), then
                    # enter a long multi-n DIII-D solve so the worker is actively mid-solve on kill.
                    write(driver, """
                    include($(repr(abspath(joinpath(@__DIR__, "..", "src", "BatchRunner.jl")))))
                    using .BatchRunner
                    run_batch([
                        BatchTask($(repr(_BATCH_SOLOVEV)); id="warmup_barrier", write_output=true, output_dir=$(repr(out1))),
                        BatchTask($(repr(slow_deck)); id="slow_orphan_check", nn_modes=[1, 2, 3, 4], write_output=true, output_dir=$(repr(out2))),
                    ];
                        nworkers=1, threads_per_worker=1, blas_threads=1,
                        project=$(repr(project)), log_dir=$(repr(dir)),
                        task_timeout_s=300.0, worker_startup_timeout_s=180.0)
                    """)
                    coord_cmd = addenv(Cmd([julia_exe, "--startup-file=no", "--project=$project", driver]),
                        "TMPDIR" => ipc_parent)
                    coord = open(pipeline(coord_cmd; stdout=devnull, stderr=devnull), "r")
                    coord_pid = Int(getpid(coord))
                    worker_pid = 0
                    ipc_dir_path = ""
                    try
                        barrier = joinpath(out1, "gpec.h5")
                        deadline = time() + 90.0
                        while time() < deadline
                            if isfile(barrier)
                                for entry in readdir("/proc")
                                    all(isdigit, entry) || continue
                                    p = parse(Int, entry)
                                    st_path = "/proc/$p/status"
                                    isfile(st_path) || continue
                                    st = try
                                        read(st_path, String)
                                    catch
                                        continue
                                    end
                                    m = match(r"(?m)^PPid:\s+(\d+)", st)
                                    if m !== nothing && parse(Int, m.captures[1]) == coord_pid
                                        worker_pid = p
                                        break
                                    end
                                end
                                worker_pid > 0 && break
                            end
                            sleep(0.1)
                        end
                        @test worker_pid > 0
                        ipc_dirs = filter(d -> isfile(joinpath(ipc_parent, d, "worker.jl")), readdir(ipc_parent))
                        @test length(ipc_dirs) == 1
                        ipc_dir_path = length(ipc_dirs) == 1 ? joinpath(ipc_parent, only(ipc_dirs)) : ""
                        # Give the worker a brief moment to begin the slow DIII-D solve.
                        sleep(0.3)
                        # Kill coordinator abruptly while worker is mid-solve.
                        ccall(:kill, Cint, (Cint, Cint), Cint(coord_pid), Cint(sig))
                        Base.timedwait(() -> !Base.process_running(coord), 15.0; pollint=0.05)
                        if Base.process_running(coord)
                            # Guard against rare upstream Julia SIGTERM signal-exit stalls after atexit runs.
                            ccall(:kill, Cint, (Cint, Cint), Cint(coord_pid), Cint(Base.SIGKILL))
                        end
                        try
                            wait(coord)
                        catch
                        end
                        # Worker must terminate promptly via PR_SET_PDEATHSIG / atexit reaper.
                        alive = true
                        if worker_pid > 0
                            wait_end = time() + 10.0
                            while time() < wait_end
                                if ccall(:kill, Cint, (Cint, Cint), Cint(worker_pid), Cint(0)) != 0
                                    alive = false
                                    break
                                end
                                sleep(0.1)
                            end
                        end
                        @test !alive
                        @test !isfile(joinpath(out2, "gpec_n4.h5"))
                        if sig == Base.SIGTERM && !isempty(ipc_dir_path)
                            # Proves the coordinator's atexit reaper executed (distinct from Linux PR_SET_PDEATHSIG).
                            @test !isdir(ipc_dir_path)
                        end
                    finally
                        if worker_pid > 0
                            ccall(:kill, Cint, (Cint, Cint), Cint(-worker_pid), Cint(Base.SIGKILL))
                        end
                        try
                            Base.process_running(coord) && kill(coord, Base.SIGKILL)
                        catch
                        end
                        try
                            wait(coord)
                        catch
                        end
                    end
                end
            end
        end
    end
end

@testset "BatchRunner dispatch ownership and loop failure" begin
    if Sys.isunix()
        source = abspath(joinpath(@__DIR__, "..", "src", "BatchRunner.jl"))
        mktempdir() do dir
            worker_script = joinpath(dir, "dispatch_worker.jl")
            worker_code = """
            using TOML
            include($(repr(source)))
            const BR = BatchRunner
            script_idx = findfirst(x -> endswith(x, "worker.jl"), ARGS)
            args = ARGS[script_idx+1:end]
            wid = parse(Int, args[1])
            token = args[5]
            write(joinpath(@__DIR__, "pid_\$(getpid())"), string(getpid()))
            println(BR._json_encode_obj("token" => token, "type" => "ready", "worker_id" => wid))
            flush(stdout)
            for line in eachline(stdin)
                msg = BR._json_parse_flat_obj(line)
                response = Dict{String,Any}("ok" => true, "worker_id" => wid,
                    "task_id" => msg["task_id"], "attempt" => msg["attempt"], "run_id" => msg["run_id"],
                    "wall_s" => 0.01, "metrics" => Dict("et1" => 2.0), "error" => "")
                open(io -> TOML.print(io, response), msg["resp_path"], "w")
                println(BR._json_encode_obj("token" => token, "type" => "done", "worker_id" => wid,
                    "task_id" => msg["task_id"], "attempt" => msg["attempt"], "run_id" => msg["run_id"]))
                flush(stdout)
            end
            """
            write(worker_script, worker_code)
            wrapper = joinpath(dir, "julia-worker")
            write(wrapper, "#!/bin/sh\nexec $(repr(joinpath(Sys.BINDIR, "julia"))) --startup-file=no $(repr(worker_script)) \"\$@\"\n")
            chmod(wrapper, 0o700)
            for mode in (:control, :request_failure, :io_failure, :loop_failure)
                previous = Set(readdir(dir))
                sandbox = @eval module $(gensym(:DispatchOwnership)) end
                Base.include(sandbox, source)
                br = Base.invokelatest(getproperty, sandbox, :BatchRunner)
                if mode in (:request_failure, :io_failure)
                    @eval br begin
                        const dispatch_injections = Threads.Atomic{Int}(0)
                        function _write_request(path::String, task::BatchTask, out::Union{Nothing,String})
                            if task.id in ("io_fault", "serialization_fault")
                                Threads.atomic_add!(dispatch_injections, 1)
                                # Let the peer finish and wait before settling the failed claim.
                                sleep(0.5)
                                task.id == "io_fault" && throw(SystemError("injected request ENOSPC", 28))
                                throw(ArgumentError("injected request serialization failure"))
                            end
                            return invoke(_write_request, Tuple{AbstractString,BatchTask,Union{Nothing,String}}, path, task, out)
                        end
                    end
                elseif mode == :loop_failure
                    @eval br begin
                        const loop_injections = Threads.Atomic{Int}(0)
                        function _match_reply(msg::Dict{String,Any}, wid::Int, in_flight::Dict{String,_InFlightEntry})
                            Threads.atomic_add!(loop_injections, 1)
                            error("injected unexpected coordinator loop failure")
                        end
                    end
                end
                task_type = Base.invokelatest(getproperty, br, :BatchTask)
                ids = mode == :io_failure ? ("io_fault", "good") : ("io_fault", "good", "serialization_fault", "last")
                tasks = [Base.invokelatest(task_type, dir; id=id) for id in ids]
                operation = Threads.@spawn Base.invokelatest(Base.invokelatest(getproperty, br, :run_batch), tasks; nworkers=2, slots_per_worker=(mode == :io_failure ? 1 : 2),
                    julia_exe=wrapper, project=dirname(@__DIR__), log_dir=dir,
                    task_timeout_s=10.0, worker_startup_timeout_s=30.0)
                status = Base.timedwait(() -> istaskdone(operation), 40.0; pollint=0.02)
                @test status == :ok
                if status != :ok
                    Base.invokelatest(Base.invokelatest(getproperty, br, :_reap_live_workers_atexit))
                elseif mode == :loop_failure
                    failure = try
                        fetch(operation)
                    catch err
                        err
                    end
                    @test failure isa TaskFailedException
                    @test occursin("injected unexpected coordinator loop failure", Base.invokelatest(sprint, showerror, failure))
                    @test Base.invokelatest(getproperty, br, :loop_injections)[] >= 1
                else
                    results = fetch(operation)
                    @test [r.id for r in results] == [t.id for t in tasks]
                    expected_ok = mode == :control ? fill(true, 4) : mode == :io_failure ? [false, true] : [false, true, false, true]
                    @test [r.ok for r in results] == expected_ok
                    if mode == :io_failure
                        @test Base.invokelatest(getproperty, br, :dispatch_injections)[] == 1
                        @test occursin("ENOSPC", results[1].error)
                    elseif mode == :request_failure
                        @test Base.invokelatest(getproperty, br, :dispatch_injections)[] == 2
                        @test occursin("ENOSPC", results[1].error)
                        @test occursin("serialization failure", results[3].error)
                    end
                end
                @test isempty(Base.invokelatest(getproperty, br, :_LIVE_PGIDS))
                @test isempty(Base.invokelatest(getproperty, br, :_LIVE_IPC_DIRS))
                pids = [parse(Int, read(joinpath(dir, name), String)) for name in setdiff(readdir(dir), previous) if startswith(name, "pid_")]
                @test !isempty(pids)
                mode == :io_failure && @test length(pids) == 2
                @test all(pid -> ccall(:kill, Cint, (Cint, Cint), Cint(pid), Cint(0)) != 0, pids)
            end
        end
    end
end
