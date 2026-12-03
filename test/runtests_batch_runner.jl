using Test
using TOML

const _BATCH_FIXTURES = joinpath(@__DIR__, "test_data")
const _BATCH_SOLOVEV = joinpath(_BATCH_FIXTURES, "regression_solovev_ideal_example")
const _BATCH_SOLOVEV_MULTI_N = joinpath(_BATCH_FIXTURES, "regression_solovev_ideal_example_multi_n")

@testset "BatchRunner" begin
    @testset "argument validation" begin
        @test run_batch(BatchTask[]) == BatchTaskResult[]
        @test_throws ArgumentError BatchTask(_BATCH_SOLOVEV; nn_modes=[1, 0])
        @test_throws ArgumentError BatchTask(_BATCH_SOLOVEV; write_output=true)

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
            @test_throws ArgumentError run_batch([task]; extra_pkgs=["DelaunayTriangulation", "bad;pkg"])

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
            results = run_batch([task]; nworkers=1, task_timeout_s=900.0,
                worker_startup_timeout_s=300.0)
            @test length(results) == 1
            result = only(results)
            @test result.ok
            @test haskey(result.metrics, "n_1")
            @test haskey(result.metrics, "n_3")
            @test isfinite(Float64(result.metrics["n_1"]["et1"]))
            @test isfinite(Float64(result.metrics["n_3"]["et1"]))
            @test !isfile(joinpath(dir, "gpec.h5"))
            @test !isfile(joinpath(dir, "gpec_n1.h5"))
            @test !isfile(joinpath(dir, "gpec_n3.h5"))
        end
    end
end
