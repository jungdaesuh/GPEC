#!/usr/bin/env julia
const _USAGE = """
Run a directory of GPEC decks through the persistent multi-process pool.

    julia --project=. scripts/run_batch.jl [options] deck_dir [deck_dir ...]
    julia --project=. scripts/run_batch.jl --manifest decks.txt [options]

Options:
  --workers N            Worker processes (default: min(task count, max(1, (CPU_THREADS ÷ 2) ÷ slots)))
  --threads N            Julia threads per worker (default 1; raised to >= slots when slots > 1)
  --slots-per-worker N   Concurrent solve slots per worker process (default 1)
  --blas-threads N       BLAS threads per worker (default 1)
  --blas-pkg NAME        Load a BLAS package before GPEC (e.g. AOCL, MKL)
  --blas-lib PATH        Forward a BLAS shared library instead of a package
  --load-pkg NAME        Load an optional package in each worker (e.g. IMASdd; repeatable)
  --heap-size-hint H     Julia --heap-size-hint per worker (default: 1.5G * slots; "" or "none" to disable)
  --gcthreads SPEC       Julia --gcthreads per worker (default: auto for slots > 1; "" or "none" to disable)
  --sysimage PATH        Custom Julia sysimage per worker (built via scripts/build_sysimage.jl)
  --nn 1,2,3             Solve each listed toroidal mode separately per deck
  --write-output         Write gpec.h5 / gpec_n<n>.h5 under --output-root
  --output-root DIR      Root for isolated per-task output directories
  --timeout SECONDS      Per-task timeout (default 600)
  --load-path DIR        Extra Julia load path for optional packages (repeatable)
  --json-out FILE        Write a JSON summary
  --toml-out FILE        Write a TOML summary

BLAS notes (Zen 5):
  --blas-pkg AOCL speeds up ideal/Riccati/Vacuum sweeps on Zen 5, whereas AOCL
  libFLAME regresses Galerkin banded Cholesky (zpbtrf) by ~29%. For Galerkin
  workloads, keep OpenBLAS or use Utilities.configure_hybrid_blas! to pin
  zpbtrf_/zpbtrs_ to OpenBLAS while forwarding other BLAS/LAPACK calls to AOCL.
"""
# Load BatchRunner standalone so the coordinator avoids loading GPEC (~740 MiB).
include(joinpath(@__DIR__, "..", "src", "BatchRunner.jl"))
using .BatchRunner: BatchTask, BatchTaskResult, run_batch
using TOML
using Printf

function usage_error(message)
    println(stderr, "run_batch.jl: ", message)
    println(stderr, "Run with --help for options.")
    exit(2)
end

function parse_args(args)
    options = Dict{String,Any}(
        "workers" => nothing,
        "threads" => 1,
        "slots_per_worker" => 1,
        "blas_threads" => 1,
        "blas_pkg" => nothing,
        "blas_lib" => nothing,
        "extra_pkgs" => String[],
        "heap_size_hint" => nothing,
        "gcthreads" => nothing,
        "sysimage" => nothing,
        "nn" => Int[],
        "write_output" => false,
        "output_root" => nothing,
        "timeout" => 600.0,
        "load_paths" => String[],
        "json_out" => nothing,
        "toml_out" => nothing,
        "manifest" => nothing,
    )
    decks = String[]
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--help" || arg == "-h"
            println(_USAGE)
            exit(0)
        elseif arg == "--write-output"
            options["write_output"] = true
            i += 1
        elseif startswith(arg, "--")
            key, value = occursin('=', arg) ? split(arg, '='; limit=2) : (arg, nothing)
            key = replace(key[3:end], "-" => "_")
            if value === nothing
                i += 1
                i <= length(args) || usage_error("missing value for --$(replace(key, "_" => "-"))")
                value = args[i]
            end
            if key == "workers"
                options[key] = parse(Int, value)
            elseif key == "threads"
                options[key] = parse(Int, value)
            elseif key == "slots_per_worker"
                options[key] = parse(Int, value)
            elseif key == "blas_threads"
                options[key] = parse(Int, value)
            elseif key == "timeout"
                options[key] = parse(Float64, value)
            elseif key == "nn"
                raw = split(value, ','; keepempty=false)
                isempty(raw) && usage_error("--nn needs at least one mode")
                options[key] = [parse(Int, strip(s)) for s in raw]
            elseif key == "load_path"
                push!(options["load_paths"], String(value))
            elseif key == "load_pkg"
                push!(options["extra_pkgs"], String(value))
            elseif key in ("blas_pkg", "blas_lib", "heap_size_hint", "gcthreads",
                           "sysimage", "output_root", "json_out", "toml_out", "manifest")
                options[key] = String(value)
            else
                usage_error("unknown option --$(replace(key, "_" => "-"))")
            end
            i += 1
        else
            push!(decks, String(arg))
            i += 1
        end
    end
    if options["manifest"] !== nothing
        path = options["manifest"]
        isfile(path) || usage_error("manifest not found: $path")
        for line in eachline(path)
            entry = strip(line)
            (isempty(entry) || startswith(entry, "#")) && continue
            push!(decks, String(entry))
        end
    end
    isempty(decks) && usage_error("no deck directories given")
    if options["write_output"] && options["output_root"] === nothing
        usage_error("--write-output requires --output-root")
    end
    return decks, options
end

function json_escape(s::AbstractString)
    io = IOBuffer()
    for c in String(s)
        if !isvalid(c)
            write(io, "\\ufffd")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '"'
            write(io, "\\\"")
        elseif c == '\n'
            write(io, "\\n")
        elseif c == '\r'
            write(io, "\\r")
        elseif c == '\t'
            write(io, "\\t")
        elseif UInt32(c) < 0x20
            @printf(io, "\\u%04x", UInt32(c))
        else
            write(io, c)
        end
    end
    return String(take!(io))
end

function json_number(x)
    x isa Real || return "null"
    isfinite(x) || return "null"
    return string(Float64(x))
end

function write_json_summary(path, results, total_wall, throughput, peak_rss)
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"tasks\": ", length(results), ",")
        println(io, "  \"succeeded\": ", count(r -> r.ok, results), ",")
        println(io, "  \"failed\": ", count(r -> !r.ok, results), ",")
        println(io, "  \"wall_s\": ", json_number(total_wall), ",")
        println(io, "  \"solves_per_minute\": ", json_number(throughput), ",")
        println(io, "  \"aggregate_peak_rss_mib\": ", json_number(peak_rss), ",")
        println(io, "  \"results\": [")
        for (i, r) in enumerate(results)
            comma = i == length(results) ? "" : ","
            err = r.error === nothing ? "null" : "\"" * json_escape(r.error) * "\""
            println(io, "    {\"id\": \"", json_escape(r.id),
                "\", \"deck_dir\": \"", json_escape(r.deck_dir),
                "\", \"ok\": ", r.ok,
                ", \"wall_s\": ", json_number(r.wall_s),
                ", \"worker_id\": ", r.worker_id,
                ", \"worker_pid\": ", r.worker_pid,
                ", \"rss_mib\": ", json_number(r.rss_mib),
                ", \"error\": ", err,
                "}", comma)
        end
        println(io, "  ]")
        println(io, "}")
    end
    return nothing
end

function write_toml_summary(path, results, total_wall, throughput, peak_rss)
    summary = Dict{String,Any}(
        "tasks" => length(results),
        "succeeded" => count(r -> r.ok, results),
        "failed" => count(r -> !r.ok, results),
        "wall_s" => total_wall,
        "solves_per_minute" => throughput,
        "aggregate_peak_rss_mib" => peak_rss,
        "results" => [Dict{String,Any}(
            "id" => r.id,
            "deck_dir" => r.deck_dir,
            "ok" => r.ok,
            "wall_s" => r.wall_s,
            "worker_id" => r.worker_id,
            "worker_pid" => r.worker_pid,
            "rss_mib" => r.rss_mib,
            "metrics" => r.metrics,
            "error" => something(r.error, ""),
        ) for r in results],
    )
    open(path, "w") do io
        TOML.print(io, summary)
    end
    return nothing
end

function main(args)
    # Allow Ctrl-C to raise InterruptException so `run_batch`'s `finally` kills and reaps all workers.
    Base.exit_on_sigint(false)
    decks, options = parse_args(args)
    write_output = Bool(options["write_output"])
    output_root = options["output_root"]
    tasks = BatchTask[]
    for (i, deck) in enumerate(decks)
        base = BatchRunner._default_task_id(deck)
        id = isempty(base) ? string(i) : string(i, "_", base)
        out_dir = write_output ? joinpath(String(output_root), id) : nothing
        push!(tasks, BatchTask(deck; id=id, nn_modes=options["nn"],
            write_output=write_output, output_dir=out_dir, shared_auto_grid=true))
    end

    project = Base.find_package("GeneralizedPerturbedEquilibrium") === nothing ?
        abspath(joinpath(@__DIR__, "..")) : Base.active_project()

    wall_start = time()
    results = try
        run_batch(tasks;
            nworkers=options["workers"],
            threads_per_worker=Int(options["threads"]),
            slots_per_worker=Int(options["slots_per_worker"]),
            blas_threads=Int(options["blas_threads"]),
            blas_pkg=options["blas_pkg"],
            blas_lib=options["blas_lib"],
            extra_pkgs=options["extra_pkgs"],
            heap_size_hint=options["heap_size_hint"],
            gcthreads=options["gcthreads"],
            sysimage=options["sysimage"],
            project=project,
            load_paths=options["load_paths"],
            task_timeout_s=Float64(options["timeout"]),
        )
    catch err
        if err isa InterruptException
            println(stderr, "run_batch.jl: interrupted; all workers stopped.")
            return 130
        end
        rethrow()
    end
    total_wall = time() - wall_start
    succeeded = count(r -> r.ok, results)
    failed = length(results) - succeeded
    throughput = total_wall > 0 ? 60.0 * length(results) / total_wall : 0.0
    per_worker_peak = Dict{Int,Float64}()
    for r in results
        r.worker_id > 0 || continue
        per_worker_peak[r.worker_id] = max(get(per_worker_peak, r.worker_id, 0.0),
            isfinite(r.rss_mib) ? r.rss_mib : 0.0)
    end
    peak_rss = sum(values(per_worker_peak); init=0.0)

    println()
    @printf("%-32s %-6s %10s %8s %10s  %s\n", "id", "ok", "wall[s]", "worker", "rss[MiB]", "et1 / error")
    for r in results
        et1 = get(r.metrics, "et1", nothing)
        if et1 === nothing && haskey(r.metrics, "n_1")
            et1 = get(r.metrics["n_1"], "et1", nothing)
        end
        detail = r.ok ? (et1 === nothing ? "" : @sprintf("%.9g", Float64(et1))) : something(r.error, "failed")
        @printf("%-32s %-6s %10.3f %8d %10.1f  %s\n", r.id, r.ok ? "yes" : "NO",
            r.wall_s, r.worker_id, r.rss_mib, detail)
    end
    println()
    @printf("Tasks: %d   succeeded: %d   failed: %d\n", length(results), succeeded, failed)
    @printf("Wall: %.2f s   throughput: %.2f solves/min   aggregate peak worker RSS: %.1f MiB\n",
        total_wall, throughput, peak_rss)

    options["json_out"] === nothing || write_json_summary(options["json_out"], results,
        total_wall, throughput, peak_rss)
    options["toml_out"] === nothing || write_toml_summary(options["toml_out"], results,
        total_wall, throughput, peak_rss)
    return failed == 0 ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
