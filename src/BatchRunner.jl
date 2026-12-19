"""
    BatchRunner

Run many independent GPEC decks through a pool of persistent OS worker processes.

The module is deliberately self-contained: it uses only `Base`, `TOML`, `Printf`, `Dates`,
`LinearAlgebra` and `Logging`, and the workers load `GeneralizedPerturbedEquilibrium` by name.
It therefore works identically when `include`d as a submodule of
`GeneralizedPerturbedEquilibrium` and when `include`d standalone by a script or test.

Each worker is one Julia process with a dedicated stdin pipe, a boot-duplicated protocol pipe
(`_PROTO`) with `FD_CLOEXEC`, and fd 1/2 permanently redirected to its per-worker log file at
boot. GPEC `println`, `@info`, and C-library output can never corrupt the protocol even when
multiple concurrent task slots (`slots_per_worker > 1`) run inside one worker. Task payloads
and responses travel through per-attempt atomic TOML files, while coordinator/worker control
frames use JSONL carrying `(worker_id, task_id, attempt, run_id)` tokens so stale replies are
rejected and innocent siblings killed by a slot timeout are cleanly re-queued.
"""
module BatchRunner

using TOML
using Printf
using Dates
using LinearAlgebra

export BatchTask, BatchTaskResult, run_batch

# Derive a default task id from a deck path, stripping trailing path separators so
# shell globs such as `decks/case_*/` keep the directory name instead of `""`.
function _default_task_id(deck_dir::AbstractString)::String
    cleaned = rstrip(normpath(String(deck_dir)), ('/', '\\'))
    return isempty(cleaned) ? "" : basename(cleaned)
end

"""
    BatchTask(deck_dir; id=_default_task_id(deck_dir), nn_modes=Int[],
              write_output=false, output_dir=nothing, shared_auto_grid=true)

One deck run for [`run_batch`](@ref).

## Fields

  - `id::String`: non-empty unique identifier for this task in the batch.
  - `deck_dir::String`: directory containing `gpec.toml`.
  - `nn_modes::Vector{Int}`: empty to run the deck's `[ForceFreeStates] nn` as-is; otherwise run one
    solve per listed toroidal mode number (e.g. `[1, 2, 3]`).
  - `write_output::Bool`: when `false` (the default), the run is in memory and never touches
    `gpec.h5`. When `true`, `output_dir` is required and the worker writes
    `gpec.h5` (or `gpec_n<n>.h5` for a multi-`n` task) there.
  - `output_dir::Union{Nothing,String}`: isolated output directory when `write_output=true`.
  - `shared_auto_grid::Bool`: in memory, reuse a non-kinetic two-pass auto grid and its local
    stability result across modes. File output always refines each mode independently so its
    recorded single-mode deck can reproduce the calculation.
"""
struct BatchTask
    id::String
    deck_dir::String
    nn_modes::Vector{Int}
    write_output::Bool
    output_dir::Union{Nothing,String}
    shared_auto_grid::Bool
end

function BatchTask(
    deck_dir::AbstractString;
    id::AbstractString=_default_task_id(deck_dir),
    nn_modes::AbstractVector{<:Integer}=Int[],
    write_output::Bool=false,
    output_dir::Union{Nothing,AbstractString}=nothing,
    shared_auto_grid::Bool=true
)
    deck = String(deck_dir)
    task_id = String(id)
    isempty(strip(task_id)) &&
        throw(ArgumentError("BatchTask id must not be empty (deck_dir=$(repr(deck)))"))
    modes = Int.(collect(nn_modes))
    all(>(0), modes) ||
        throw(ArgumentError("BatchTask nn_modes must all be positive, got $modes"))
    out = output_dir === nothing ? nothing : String(output_dir)
    write_output && out === nothing &&
        throw(ArgumentError("BatchTask write_output=true requires an isolated output_dir"))
    return BatchTask(task_id, deck, modes, write_output, out, Bool(shared_auto_grid))
end

"""
    BatchTaskResult

Outcome of one [`BatchTask`](@ref) returned by [`run_batch`](@ref).

## Fields

  - `id::String`: task identifier from [`BatchTask`](@ref).
  - `deck_dir::String`: deck directory executed for this task.
  - `ok::Bool`: `true` if all requested solves succeeded, `false` otherwise.
  - `wall_s::Float64`: task wall-clock runtime in seconds.
  - `worker_id::Int`: pool slot index (`1..nworkers`, or `0` if no worker ran it).
  - `worker_pid::Int`: OS PID of the persistent worker that handled the task (`0` if none).
  - `rss_mib::Float64`: worker `VmRSS` in MiB after the task (`NaN` if unavailable).
  - `metrics::Dict{String,Any}`: scalar diagnostics (`q0`, `q95`, `et1`, `dp_norm`, `torque`,
    `ballooning_alpha_crit_mean`, ...); multi-`n` tasks nest one dictionary per mode under `"n_<n>"`.
  - `error::Union{Nothing,String}`: error message when `ok == false`, or `nothing` on success.
"""
struct BatchTaskResult
    id::String
    deck_dir::String
    ok::Bool
    wall_s::Float64
    worker_id::Int
    worker_pid::Int
    rss_mib::Float64
    metrics::Dict{String,Any}
    error::Union{Nothing,String}
end

mutable struct _Worker
    id::Int
    gen::Int
    pid::Int
    pgid::Int
    reaped::Bool
    stop_lock::ReentrantLock
    proc::Base.Process
    channel::Channel{Dict{String,Any}}
    reader::Task
    log_path::String
    log_io::IO
end

struct _InFlightEntry
    run_id::String
    task_idx::Int
    attempt::Int
    req_path::String
    resp_path::String
    start_time::Float64
    deadline::Float64
end

const _DEFAULT_HEAP_SIZE_HINT_GB_PER_SLOT = 1.5
const _DEFAULT_HEAP_SIZE_HINT = "1.5G"
const _FULL_GC_RSS_THRESHOLD_MIB = 1536.0

# Track active worker process groups and IPC temp dirs so an abnormal coordinator exit
# (e.g. SIGTERM firing `atexit` without unwinding `finally`) still reaps every worker group.
const _LIVE_STATE_LOCK = ReentrantLock()
const _LIVE_PGIDS = Set{Int}()
const _LIVE_IPC_DIRS = Set{String}()
const _ATEXIT_REGISTERED = Threads.Atomic{Bool}(false)
const _EXITING = Threads.Atomic{Bool}(false)

function _reap_live_workers_atexit()
    _EXITING[] = true
    pgids = Int[]
    dirs = String[]
    if trylock(_LIVE_STATE_LOCK)
        try
            append!(pgids, _LIVE_PGIDS)
            empty!(_LIVE_PGIDS)
            append!(dirs, _LIVE_IPC_DIRS)
            empty!(_LIVE_IPC_DIRS)
        finally
            unlock(_LIVE_STATE_LOCK)
        end
    else
        # Best-effort snapshot without deadlocking if SIGTERM interrupted a holder of _LIVE_STATE_LOCK.
        try
            append!(pgids, collect(_LIVE_PGIDS))
        catch
        end
        try
            append!(dirs, collect(_LIVE_IPC_DIRS))
        catch
        end
    end
    if Sys.isunix()
        for pgid in pgids
            pgid > 0 || continue
            try
                ccall(:kill, Cint, (Cint, Cint), Cint(-pgid), Cint(Base.SIGKILL))
            catch
            end
        end
    end
    for dir in dirs
        try
            rm(dir; recursive=true, force=true)
        catch
        end
    end
    return nothing
end

function _ensure_atexit_reaper!()
    if Threads.atomic_cas!(_ATEXIT_REGISTERED, false, true) == false
        atexit(_reap_live_workers_atexit)
    end
    return nothing
end

function __init__()
    _ATEXIT_REGISTERED[] = false
    _EXITING[] = false
    _ensure_atexit_reaper!()
    return nothing
end

function _probe_c_symbol(sym::Symbol)::Ptr{Cvoid}
    try
        h = Base.Libc.Libdl.dlopen_e("")
        h == C_NULL && return C_NULL
        try
            return Base.Libc.Libdl.dlsym_e(h, sym)
        finally
            Base.Libc.Libdl.dlclose(h)
        end
    catch
        return C_NULL
    end
end

function _malloc_trim(ptr::Ptr{Cvoid})::Cint
    ptr == C_NULL && return Cint(0)
    return ccall(ptr, Cint, (Csize_t,), Csize_t(0))
end

# ── Minimal stdlib-only JSONL codec for flat control frames ──────────────────────────────────────

function _json_escape(s::AbstractString)::String
    io = IOBuffer()
    for c in s
        if !isvalid(c)
            write(io, "\\ufffd")
        elseif c == '"'
            write(io, "\\\"")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '\b'
            write(io, "\\b")
        elseif c == '\f'
            write(io, "\\f")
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

function _json_encode_obj(pairs::Pair{String,<:Any}...)::String
    io = IOBuffer()
    write(io, '{')
    for (idx, (k, v)) in enumerate(pairs)
        idx > 1 && write(io, ',')
        write(io, '"', _json_escape(k), "\":")
        if v isa AbstractString
            write(io, '"', _json_escape(v), '"')
        elseif v isa Bool
            write(io, v ? "true" : "false")
        elseif v isa Integer
            print(io, Int(v))
        elseif v === nothing
            write(io, "null")
        else
            throw(ArgumentError("unsupported JSONL control value type: $(typeof(v))"))
        end
    end
    write(io, '}')
    return String(take!(io))
end

function _json_skip_ws(s::String, pos::Int, n::Int)::Int
    while pos <= n
        c = s[pos]
        (c == ' ' || c == '\t' || c == '\r' || c == '\n') || break
        pos = nextind(s, pos)
    end
    return pos
end

function _json_parse_hex4(s::String, pos::Int, n::Int)::Tuple{Union{Nothing,UInt32},Int}
    val = UInt32(0)
    for _ in 1:4
        pos <= n || return (nothing, pos)
        c = s[pos]
        d = if '0' <= c <= '9'
            UInt32(c - '0')
        elseif 'a' <= c <= 'f'
            UInt32(c - 'a') + UInt32(10)
        elseif 'A' <= c <= 'F'
            UInt32(c - 'A') + UInt32(10)
        else
            return (nothing, pos)
        end
        val = (val << 4) | d
        pos = nextind(s, pos)
    end
    return (val, pos)
end

function _json_parse_string(s::String, pos::Int, n::Int)::Tuple{Union{Nothing,String},Int}
    (pos <= n && s[pos] == '"') || return (nothing, pos)
    pos = nextind(s, pos)
    io = IOBuffer()
    while pos <= n
        c = s[pos]
        if c == '"'
            return (String(take!(io)), nextind(s, pos))
        elseif c == '\\'
            pos = nextind(s, pos)
            pos <= n || return (nothing, pos)
            esc = s[pos]
            pos = nextind(s, pos)
            if esc == '"'
                write(io, '"')
            elseif esc == '\\'
                write(io, '\\')
            elseif esc == '/'
                write(io, '/')
            elseif esc == 'b'
                write(io, '\b')
            elseif esc == 'f'
                write(io, '\f')
            elseif esc == 'n'
                write(io, '\n')
            elseif esc == 'r'
                write(io, '\r')
            elseif esc == 't'
                write(io, '\t')
            elseif esc == 'u'
                cp, pos = _json_parse_hex4(s, pos, n)
                cp === nothing && return (nothing, pos)
                if 0xd800 <= cp <= 0xdbff
                    # UTF-16 surrogate pair
                    (pos <= n && s[pos] == '\\') || return (nothing, pos)
                    pos = nextind(s, pos)
                    (pos <= n && s[pos] == 'u') || return (nothing, pos)
                    pos = nextind(s, pos)
                    lo, pos = _json_parse_hex4(s, pos, n)
                    (lo === nothing || !(0xdc00 <= lo <= 0xdfff)) && return (nothing, pos)
                    cp = UInt32(0x10000) + ((cp - UInt32(0xd800)) << 10) + (lo - UInt32(0xdc00))
                elseif 0xdc00 <= cp <= 0xdfff
                    return (nothing, pos)
                end
                write(io, Char(cp))
            else
                return (nothing, pos)
            end
        elseif UInt32(c) < 0x20
            return (nothing, pos)
        else
            write(io, c)
            pos = nextind(s, pos)
        end
    end
    return (nothing, pos)
end

function _json_parse_flat_obj(raw::AbstractString)::Union{Nothing,Dict{String,Any}}
    s = String(raw)
    n = lastindex(s)
    pos = _json_skip_ws(s, firstindex(s), n)
    (pos <= n && s[pos] == '{') || return nothing
    pos = _json_skip_ws(s, nextind(s, pos), n)
    out = Dict{String,Any}()
    if pos <= n && s[pos] == '}'
        pos = _json_skip_ws(s, nextind(s, pos), n)
        return pos > n ? out : nothing
    end
    while true
        key, pos = _json_parse_string(s, pos, n)
        key === nothing && return nothing
        pos = _json_skip_ws(s, pos, n)
        (pos <= n && s[pos] == ':') || return nothing
        pos = _json_skip_ws(s, nextind(s, pos), n)
        pos <= n || return nothing
        c = s[pos]
        val = if c == '"'
            v, pos = _json_parse_string(s, pos, n)
            v === nothing && return nothing
            v
        elseif c == '-' || ('0' <= c <= '9')
            start_pos = pos
            c == '-' && (pos = nextind(s, pos))
            digit_start = pos
            while pos <= n && ('0' <= s[pos] <= '9')
                pos = nextind(s, pos)
            end
            pos == digit_start && return nothing
            end_pos = prevind(s, pos)
            parsed = tryparse(Int, s[start_pos:end_pos])
            parsed === nothing && return nothing
            parsed
        elseif startswith(SubString(s, pos), "true")
            pos += 4
            true
        elseif startswith(SubString(s, pos), "false")
            pos += 5
            false
        elseif startswith(SubString(s, pos), "null")
            pos += 4
            nothing
        else
            return nothing
        end
        out[key] = val
        pos = _json_skip_ws(s, pos, n)
        pos <= n || return nothing
        if s[pos] == '}'
            pos = _json_skip_ws(s, nextind(s, pos), n)
            return pos > n ? out : nothing
        elseif s[pos] == ','
            pos = _json_skip_ws(s, nextind(s, pos), n)
        else
            return nothing
        end
    end
end

# Extract (n_count, max_n) from task.nn_modes or parsed [ForceFreeStates] nn; falls back to (1, 1).
function _task_nn_stats(task::BatchTask, parsed)::Tuple{Int,Int}
    if !isempty(task.nn_modes)
        return length(task.nn_modes), maximum(task.nn_modes)
    end
    if parsed isa AbstractDict
        ffs = get(parsed, "ForceFreeStates", nothing)
        if ffs isa AbstractDict && haskey(ffs, "nn")
            nn = ffs["nn"]
            if nn isa Integer && !(nn isa Bool) && nn > 0
                return 1, Int(nn)
            elseif nn isa AbstractVector
                vals = Int[Int(x) for x in nn if x isa Integer && !(x isa Bool) && x > 0]
                isempty(vals) || return length(vals), maximum(vals)
            end
        end
    end
    return 1, 1
end

# Static solve-cost estimate for LPT ordering; tolerates missing or malformed gpec.toml without throwing.
function _task_cost(task::BatchTask)::Float64
    parsed = try
        TOML.parsefile(joinpath(task.deck_dir, "gpec.toml"))
    catch
        nothing
    end
    eq_type = ""
    grid_type = ""
    if parsed isa AbstractDict
        eq_sec = get(parsed, "Equilibrium", nothing)
        if eq_sec isa AbstractDict
            raw_eq = get(eq_sec, "eq_type", "")
            raw_eq isa AbstractString && (eq_type = lowercase(strip(String(raw_eq))))
            raw_grid = get(eq_sec, "grid_type", "")
            raw_grid isa AbstractString && (grid_type = lowercase(strip(String(raw_grid))))
        end
    end
    n_count, max_n = _task_nn_stats(task, parsed)
    eq_weight = startswith(eq_type, "efit") ? 2.5 : 1.0
    grid_weight = grid_type == "auto" ? 1.5 : 1.0
    return Float64(n_count) * Float64(max_n)^2 * eq_weight * grid_weight
end

# Order task indices by descending estimated cost when multiple workers/slots run; keep FIFO for one slot.
function _schedule_order(tasks::AbstractVector{BatchTask}, n_active::Int)::Vector{Int}
    n = length(tasks)
    order = collect(1:n)
    n_active > 1 || return order
    costs = Float64[_task_cost(tasks[i]) for i in 1:n]
    sort!(order; by=i -> (-costs[i], i))
    return order
end

function _default_heap_size_hint(slots_per_worker::Int=1)::String
    slots_per_worker >= 1 || throw(ArgumentError("slots_per_worker must be >= 1, got $slots_per_worker"))
    gb = _DEFAULT_HEAP_SIZE_HINT_GB_PER_SLOT * slots_per_worker
    return isinteger(gb) ? "$(Int(gb))G" : "$(gb)G"
end

# Resolve heap_size_hint: nothing -> scaled default ("1.5G" * slots_per_worker), "" / "none" / :none -> no flag.
function _resolve_heap_size_hint(
    heap_size_hint::Union{Nothing,Symbol,AbstractString},
    slots_per_worker::Int=1
)::Union{Nothing,String}
    heap_size_hint === nothing && return _default_heap_size_hint(slots_per_worker)
    if heap_size_hint isa Symbol
        heap_size_hint === :none && return nothing
        throw(ArgumentError("heap_size_hint symbol must be :none, got $(repr(heap_size_hint))"))
    end
    s = strip(String(heap_size_hint))
    (isempty(s) || lowercase(s) == "none") && return nothing
    return s
end

# Resolve --gcthreads: nothing -> auto ("2,1" when slots_per_worker > 1, omitted for 1 slot),
# "" / "none" / :none -> omitted, otherwise "N" or "N,M" with positive N.
function _resolve_gcthreads(
    gcthreads::Union{Nothing,Symbol,AbstractString},
    slots_per_worker::Int=1
)::Union{Nothing,String}
    slots_per_worker >= 1 || throw(ArgumentError("slots_per_worker must be >= 1, got $slots_per_worker"))
    if gcthreads === nothing
        return slots_per_worker > 1 ? "$(min(2, slots_per_worker)),1" : nothing
    end
    if gcthreads isa Symbol
        gcthreads === :none && return nothing
        throw(ArgumentError("gcthreads symbol must be :none, got $(repr(gcthreads))"))
    end
    s = strip(String(gcthreads))
    (isempty(s) || lowercase(s) == "none") && return nothing
    occursin(r"^[1-9]\d*(,\d+)?$", s) ||
        throw(ArgumentError("gcthreads must be \"N\" or \"N,M\" with N >= 1, got $(repr(s))"))
    return s
end

# Resolve optional custom sysimage path: nothing -> omitted; otherwise must name an existing file.
function _resolve_sysimage(sysimage::Union{Nothing,AbstractString})::Union{Nothing,String}
    sysimage === nothing && return nothing
    s = strip(String(sysimage))
    isempty(s) && throw(ArgumentError("sysimage must not be empty"))
    path = _canonical_path(s)
    isdir(path) && throw(ArgumentError("sysimage must be a file, not a directory: $(repr(s))"))
    isfile(path) || throw(ArgumentError("sysimage file not found: $(repr(s))"))
    return path
end

# The worker driver is generated once per run. Keeping it in a file avoids all shell quoting
# and lets the worker read task payloads from per-request TOML files.
const _WORKER_SCRIPT = raw"""
# Duplicate the coordinator protocol pipe once at boot and permanently redirect fd 1 to stderr (log file).
# Never mutate process-global stdio descriptors again, so concurrent task slots cannot race on fd 1.
const _PROTO = let
    if Sys.isunix()
        proto_fd = ccall(:dup, Cint, (Cint,), Cint(1))
        proto_fd >= 0 || error("BatchRunner worker dup(1) failed")
        # Set FD_CLOEXEC so precompiler or other child processes cannot inherit the protocol pipe.
        ccall(:fcntl, Cint, (Cint, Cint, Cint...), proto_fd, Cint(2), Cint(1))
        flush(stdout)
        ccall(:dup2, Cint, (Cint, Cint), Cint(2), Cint(1)) >= 0 ||
            error("BatchRunner worker dup2(2, 1) failed")
        redirect_stdout(stderr)
        fdio(proto_fd, true)
    else
        orig = stdout
        redirect_stdout(stderr)
        orig
    end
end
const _PROTO_LOCK = ReentrantLock()
const _TOKEN = ARGS[5]
const _WID = parse(Int, ARGS[1])
const _BLAS_PKG = ARGS[2]
const _BLAS_LIB = ARGS[3]
const _BLAS_THREADS = parse(Int, ARGS[4])
const _EXTRA_PKGS = (length(ARGS) >= 6 && !isempty(ARGS[6])) ? String.(split(ARGS[6], ',')) : String[]
const _SLOTS_PER_WORKER = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 1
const _PARENT_PID = length(ARGS) >= 8 ? parse(Int, ARGS[8]) : 0

function _parent_alive()::Bool
    (_PARENT_PID > 0 && Sys.isunix()) || return true
    return Int(ccall(:getppid, Cint, ())) == _PARENT_PID
end

# On Unix, bind worker lifetime on Linux via PR_SET_PDEATHSIG(SIGKILL) and verify getppid()
# at boot to close the startup race and fail fast if a wrapper julia_exe forked instead of exec'ing.
if Sys.isunix() && _PARENT_PID > 0
    if Sys.islinux()
        rc = ccall(:prctl, Cint, (Cint, Culong...),
            Cint(1), Culong(9), Culong(0), Culong(0), Culong(0))
        rc == 0 || println(stderr, "BatchRunner worker $(_WID): prctl(PR_SET_PDEATHSIG) failed (rc=$rc)")
    end
    if !_parent_alive()
        actual_ppid = Int(ccall(:getppid, Cint, ()))
        println(stderr, "BatchRunner worker $(_WID): parent PID mismatch (expected $(_PARENT_PID), got $(actual_ppid)); ensure julia_exe execs the Julia binary directly")
        flush(stderr)
        ccall(:_exit, Cvoid, (Cint,), Cint(1))
    end
end

using TOML, Printf, Dates, LinearAlgebra, Logging

function _emit_proto(line::String)
    lock(_PROTO_LOCK) do
        println(_PROTO, line)
        flush(_PROTO)
    end
    return nothing
end

function _atomic_toml(path::AbstractString, data)
    tmp = path * ".tmp"
    open(tmp, "w") do io
        TOML.print(io, data)
    end
    GPEC._publish_file(tmp, path)
    return nothing
end

function _rss_mib()
    Sys.islinux() || return NaN
    try
        for line in eachline("/proc/self/status")
            startswith(line, "VmRSS:") || continue
            parts = split(line)
            length(parts) >= 2 || return NaN
            return parse(Float64, parts[2]) / 1024.0
        end
    catch
    end
    return NaN
end

function _num(x)
    x === nothing && return NaN
    try
        return Float64(real(x))
    catch
        return NaN
    end
end

function _metrics(res)
    m = Dict{String,Any}()
    eq = res.equil
    if eq !== nothing && hasproperty(eq, :params)
        p = eq.params
        m["q0"] = hasproperty(p, :q0) ? _num(p.q0) : NaN
        m["q95"] = hasproperty(p, :q95) ? _num(p.q95) : NaN
        m["qmin"] = hasproperty(p, :qmin) ? _num(p.qmin) : NaN
    else
        m["q0"] = NaN
        m["q95"] = NaN
        m["qmin"] = NaN
    end

    ffs = res.ffs
    if ffs !== nothing
        fb = ffs.free_boundary
        if fb !== nothing && !isempty(fb.et)
            m["et1"] = _num(fb.et[1])
            m["et1_im"] = _num(imag(fb.et[1]))
        else
            m["et1"] = NaN
            m["et1_im"] = NaN
        end
        dp = ffs.delta_prime
        dpn = NaN
        if dp !== nothing
            if !isempty(dp.matrix)
                dpn = norm(dp.matrix)
            elseif !isempty(dp.raw)
                dpn = norm(dp.raw)
            end
        end
        m["dp_norm"] = dpn
    else
        m["et1"] = NaN
        m["et1_im"] = NaN
        m["dp_norm"] = NaN
    end

    torque = NaN
    pe = res.pe
    if pe !== nothing && hasproperty(pe, :toroidal_torque)
        torque = _num(pe.toroidal_torque)
    end
    kin = res.kinetic
    if kin !== nothing && hasproperty(kin, :total)
        total = kin.total
        if total !== nothing && hasproperty(total, :method_results) && !isempty(total.method_results)
            mr = haskey(total.method_results, "fgar") ? total.method_results["fgar"] : first(values(total.method_results))
            hasproperty(mr, :total_torque) && (torque = _num(mr.total_torque))
        elseif total !== nothing && hasproperty(total, :total_torque)
            torque = _num(total.total_torque)
        end
    end
    m["torque"] = torque

    alpha_mean = NaN
    ls = res.local_stability
    if ls !== nothing && hasproperty(ls, :alpha_critical)
        vals = filter(isfinite, ls.alpha_critical)
        isempty(vals) || (alpha_mean = sum(vals) / length(vals))
    end
    m["ballooning_alpha_crit_mean"] = alpha_mean
    return m
end

function _apply_output!(inputs, output_dir::AbstractString, filename::AbstractString)
    abs_dir = abspath(normpath(String(output_dir)))
    mkpath(abs_dir)
    run_section = get!(inputs, "Run", Dict{String,Any}())
    run_section isa AbstractDict || error("[Run] must be a TOML table")
    run_section["output_file"] = joinpath(abs_dir, filename)
    return nothing
end

function _run_task(req)
    deck = String(req["deck_dir"])
    write_output = Bool(get(req, "write_output", false))
    raw_out = String(get(req, "output_dir", ""))
    out_dir = isempty(raw_out) ? nothing : raw_out
    modes = Int.(get(req, "nn_modes", Int[]))
    # Each saved deck describes only its own mode, so it must reproduce its grid independently.
    shared_auto = !write_output && Bool(get(req, "shared_auto_grid", true))
    git_version = write_output ? GPEC._gpec_git_version() : "unknown"

    inputs, eq_config, additional = GPEC.build_inputs_from_toml(deck)

    if isempty(modes)
        out_dir !== nothing && _apply_output!(inputs, out_dir, "gpec.h5")
        res = GPEC.main_from_inputs(inputs, eq_config, additional, deck, git_version;
            write_output=write_output, _store_solution=write_output, _retain_mats=write_output)
        return _metrics(res)
    end

    shared_eq = nothing
    if length(modes) > 1
        eq_pass1 = GPEC.Equilibrium.PlasmaEquilibrium(eq_config, additional)
        refine_modes = sort!(unique(modes))
        if shared_auto && GPEC.Equilibrium.wants_two_pass(eq_config) && haskey(inputs, "ForceFreeStates")
            # Parse [ForceFreeStates] so singfac_min and kinetic match what each mode's solve requests.
            inputs_ref = deepcopy(inputs)
            ffs_ref = inputs_ref["ForceFreeStates"]
            ffs_ref isa AbstractDict || error("[ForceFreeStates] must be a TOML table")
            ffs_ref["nn"] = first(refine_modes)
            fb_kw = GPEC.force_balance_keywords(inputs_ref, deck)
            kin = get(fb_kw, :kinetic, nothing)
            # Kinetic two-pass grids require an exact mode-range match, so only pre-refine
            # non-kinetic decks over first:last (covers non-contiguous lists such as [1, 3]).
            if GPEC.ForceFreeStates.kinetic_source(kin) === nothing
                sf_min = get(fb_kw, :singfac_min, nothing)
                shared_eq = GPEC.refine_equilibrium(eq_pass1, first(refine_modes):last(refine_modes);
                    singfac_min=sf_min)
            else
                shared_eq = eq_pass1
            end
        else
            shared_eq = eq_pass1
        end
    end

    shared_ls = nothing
    metrics = Dict{String,Any}()
    for n in modes
        inputs_n = deepcopy(inputs)
        ffs = get!(inputs_n, "ForceFreeStates", Dict{String,Any}())
        ffs isa AbstractDict || error("[ForceFreeStates] must be a TOML table")
        ffs["nn"] = n
        out_dir !== nothing && _apply_output!(inputs_n, out_dir, "gpec_n$(n).h5")
        res = GPEC.main_from_inputs(inputs_n, eq_config, additional, deck, git_version;
            write_output=write_output, equil=shared_eq, local_stability=shared_ls,
            _store_solution=write_output, _retain_mats=write_output)
        if shared_eq !== nothing && res.equil === shared_eq
            shared_ls = res.local_stability
        end
        metrics["n_$(n)"] = _metrics(res)
    end
    return metrics
end

try
    if !isempty(_BLAS_PKG)
        @eval using $(Symbol(_BLAS_PKG))
    end
    LinearAlgebra.BLAS.set_num_threads(_BLAS_THREADS)
    @eval using GeneralizedPerturbedEquilibrium
    for pkg in _EXTRA_PKGS
        @eval using $(Symbol(pkg))
    end
catch err
    println(stderr, "GPEC BatchRunner worker ", _WID, " startup failed: ", sprint(showerror, err))
    flush(stderr)
    exit(1)
end
const GPEC = Main.GeneralizedPerturbedEquilibrium
const _MALLOC_TRIM_PTR = GPEC.BatchRunner._probe_c_symbol(:malloc_trim)
const _GC_IN_PROGRESS = Threads.Atomic{Bool}(false)
const _FULL_GC_THRESHOLD_MIB = GPEC.BatchRunner._FULL_GC_RSS_THRESHOLD_MIB * _SLOTS_PER_WORKER

function _do_reclaim!()::Float64
    GC.gc(false)
    GPEC.BatchRunner._malloc_trim(_MALLOC_TRIM_PTR)
    rss = _rss_mib()
    if isfinite(rss) && rss > _FULL_GC_THRESHOLD_MIB
        GC.gc(true)
        GPEC.BatchRunner._malloc_trim(_MALLOC_TRIM_PTR)
        rss = _rss_mib()
    end
    return rss
end

function _reclaim_between_tasks!()::Float64
    _SLOTS_PER_WORKER <= 1 && return _do_reclaim!()
    # Non-blocking atomic gate: never hold a mutex across GC pauses or pile up redundant collections.
    if Threads.atomic_cas!(_GC_IN_PROGRESS, false, true) == false
        try
            return _do_reclaim!()
        finally
            _GC_IN_PROGRESS[] = false
        end
    end
    return _rss_mib()
end

try
    if !isempty(_BLAS_PKG)
        GPEC.Utilities.verify_blas_abi(; throw_on_fail=true)
    end
    if !isempty(_BLAS_LIB)
        GPEC.Utilities.configure_blas!(_BLAS_LIB; threads=_BLAS_THREADS)
    end
catch err
    println(stderr, "GPEC BatchRunner worker ", _WID, " BLAS setup failed: ", sprint(showerror, err))
    flush(stderr)
    exit(1)
end

function _execute_request(run_id::String, task_id::Int, attempt::Int, req_path::String, resp_path::String; emit_done::Bool=true)
    _parent_alive() || ccall(:_exit, Cvoid, (Cint,), Cint(1))
    t0 = time()
    ok = true
    errmsg = ""
    metrics = Dict{String,Any}()
    req = Dict{String,Any}()
    try
        req = TOML.parsefile(req_path)
        metrics = Logging.with_logger(Logging.ConsoleLogger(stderr)) do
            if _SLOTS_PER_WORKER > 1
                GPEC.Utilities._with_inner_threads(false) do
                    _run_task(req)
                end
            else
                _run_task(req)
            end
        end
    catch err
        ok = false
        errmsg = string(typeof(err), ": ", sprint(showerror, err))
    end
    _parent_alive() || ccall(:_exit, Cvoid, (Cint,), Cint(1))
    wall = time() - t0
    rss = _reclaim_between_tasks!()
    out = Dict{String,Any}(
        "id" => String(get(req, "id", "")),
        "deck_dir" => String(get(req, "deck_dir", "")),
        "ok" => ok,
        "wall_s" => wall,
        "worker_id" => _WID,
        "worker_pid" => Int(getpid()),
        "task_id" => task_id,
        "attempt" => attempt,
        "run_id" => run_id,
        "rss_mib" => rss,
        "metrics" => metrics,
        "error" => errmsg,
    )
    try
        _atomic_toml(resp_path, out)
    catch err
        try
            _atomic_toml(resp_path, Dict{String,Any}(
                "id" => String(get(req, "id", "")),
                "deck_dir" => String(get(req, "deck_dir", "")),
                "ok" => false,
                "wall_s" => wall,
                "worker_id" => _WID,
                "worker_pid" => Int(getpid()),
                "task_id" => task_id,
                "attempt" => attempt,
                "run_id" => run_id,
                "rss_mib" => NaN,
                "metrics" => Dict{String,Any}(),
                "error" => "result serialization failed: " * sprint(showerror, err),
            ))
        catch
        end
    end
    frame = GPEC.BatchRunner._json_encode_obj(
        "token" => _TOKEN,
        "type" => "done",
        "worker_id" => _WID,
        "task_id" => task_id,
        "attempt" => attempt,
        "run_id" => run_id,
    )
    emit_done && _emit_proto(frame)
    return nothing
end

# Pre-warm the exact request/response/error/reclaim path before emitting 'ready' so
# one-time JIT compilation does not consume tight task_timeout_s budgets on the first task.
function _warmup_worker!()
    mktempdir() do dir
        req_p = joinpath(dir, "w_req.toml")
        resp_p = joinpath(dir, "w_resp.toml")
        open(io -> TOML.print(io, Dict{String,Any}("id" => "w", "deck_dir" => joinpath(dir, "missing"),
            "nn_modes" => Int[], "write_output" => false, "output_dir" => "", "shared_auto_grid" => true)), req_p, "w")
        _execute_request("warmup", 0, 0, req_p, resp_p; emit_done=false)
        TOML.parsefile(resp_p)
        frame = GPEC.BatchRunner._json_encode_obj("token" => _TOKEN, "type" => "done",
            "worker_id" => _WID, "task_id" => 0, "attempt" => 0, "run_id" => "w")
        GPEC.BatchRunner._json_parse_flat_obj(frame)
    end
    return nothing
end

_warmup_worker!()

_emit_proto(GPEC.BatchRunner._json_encode_obj(
    "token" => _TOKEN,
    "type" => "ready",
    "worker_id" => _WID,
    "pid" => Int(getpid()),
    "slots" => _SLOTS_PER_WORKER,
))

if _SLOTS_PER_WORKER <= 1
    while !eof(stdin)
        line = readline(stdin)
        isempty(strip(line)) && continue
        msg = GPEC.BatchRunner._json_parse_flat_obj(line)
        msg === nothing && continue
        run_id = string(get(msg, "run_id", ""))
        task_id = Int(get(msg, "task_id", 0))
        attempt = Int(get(msg, "attempt", 0))
        req_path = string(get(msg, "req_path", ""))
        resp_path = string(get(msg, "resp_path", ""))
        (isempty(run_id) || task_id <= 0 || attempt <= 0 || isempty(req_path) || isempty(resp_path)) && continue
        _execute_request(run_id, task_id, attempt, req_path, resp_path)
    end
else
    slot_tokens = Channel{Int}(_SLOTS_PER_WORKER)
    for s in 1:_SLOTS_PER_WORKER
        put!(slot_tokens, s)
    end
    active_tasks = Task[]
    while !eof(stdin)
        line = readline(stdin)
        isempty(strip(line)) && continue
        msg = GPEC.BatchRunner._json_parse_flat_obj(line)
        msg === nothing && continue
        run_id = string(get(msg, "run_id", ""))
        task_id = Int(get(msg, "task_id", 0))
        attempt = Int(get(msg, "attempt", 0))
        req_path = string(get(msg, "req_path", ""))
        resp_path = string(get(msg, "resp_path", ""))
        (isempty(run_id) || task_id <= 0 || attempt <= 0 || isempty(req_path) || isempty(resp_path)) && continue
        slot_tok = take!(slot_tokens)
        filter!(!istaskdone, active_tasks)
        push!(active_tasks, Threads.@spawn begin
            try
                _execute_request(run_id, task_id, attempt, req_path, resp_path)
            finally
                put!(slot_tokens, slot_tok)
            end
        end)
    end
    for t in active_tasks
        try
            wait(t)
        catch
        end
    end
end
"""

function _read_worker_lines(proc::Base.Process, token::String, channel::Channel{Dict{String,Any}})
    try
        while true
            line = readline(proc)
            if isempty(line) && eof(proc)
                break
            end
            msg = _json_parse_flat_obj(line)
            if msg !== nothing && get(msg, "token", "") == token
                put!(channel, msg)
            end
        end
    catch
    # The process died or the pipe closed; the channel close below tells the coordinator.
    finally
        close(channel)
    end
    return nothing
end

function _log_tail(log_path::AbstractString; max_bytes::Int=4096, max_chars::Int=400)
    isfile(log_path) || return ""
    try
        bytes = open(log_path, "r") do io
            sz = filesize(io)
            sz > max_bytes && seek(io, sz - max_bytes)
            read(io)
        end
        i = 1
        while i <= length(bytes) && (bytes[i] & 0xc0) == 0x80
            i += 1
        end
        txt = strip(String(bytes[i:end]))
        isempty(txt) && return ""
        return length(txt) > max_chars ? "…" * last(txt, max_chars) : txt
    catch
        return ""
    end
end

function _wait_ready(channel::Channel{Dict{String,Any}}, timeout_s::Real, wid::Int)
    deadline = time() + Float64(timeout_s)
    while true
        if isready(channel)
            msg = take!(channel)
            if get(msg, "type", "") == "ready" && get(msg, "worker_id", -1) == wid
                return msg
            end
            continue
        end
        if !isopen(channel)
            error("worker exited before 'READY'")
        end
        remaining = deadline - time()
        if remaining <= 0
            error("timed out after $(timeout_s) s waiting for 'READY'")
        end
        Base.timedwait(() -> isready(channel) || !isopen(channel), remaining; pollint=0.01)
    end
end

function _format_worker_error(base_msg::AbstractString, log_path::AbstractString)
    tail = _log_tail(log_path)
    detail = isempty(tail) ? "see log $log_path" : tail
    return "$(base_msg) ($(detail))"
end

function _stop_worker!(worker::Union{Nothing,_Worker})
    worker === nothing && return nothing
    lock(worker.stop_lock) do
        worker.reaped && return nothing
        # On Unix each worker runs in its own process group (via `detach`), so signaling `-pgid`
        # reaps any descendant processes (e.g. a Julia precompiler child) alongside the worker.
        if Sys.isunix() && worker.pgid > 0
            try
                ccall(:kill, Cint, (Cint, Cint), Cint(-worker.pgid), Cint(Base.SIGKILL))
            catch
            end
        end
        sig = Sys.iswindows() ? Base.SIGTERM : Base.SIGKILL
        try
            Base.process_running(worker.proc) && kill(worker.proc, sig)
        catch
            try
                Base.process_running(worker.proc) && kill(worker.proc)
            catch
            end
        end
        try
            wait(worker.proc)
        catch
        end
        worker.reaped = true
        if worker.pgid > 0
            lock(_LIVE_STATE_LOCK) do
                delete!(_LIVE_PGIDS, worker.pgid)
            end
        end
        try
            close(worker.proc)
        catch
        end
        try
            close(worker.log_io)
        catch
        end
    end
    return nothing
end

function _canonical_path(p::AbstractString)
    # Resolve left-to-right (like POSIX/Python Path.resolve): resolve symlinks on each existing
    # prefix before applying the next segment, so chains like `missing/../symlink/..` collapse
    # `missing/..`, resolve `symlink`, and then apply the second `..` to the symlink's target.
    s = String(p)
    raw = isabspath(s) ? s : joinpath(pwd(), s)
    parts = splitpath(raw)
    isempty(parts) && return raw
    cur = parts[1]
    ispath(cur) && (cur = realpath(cur))
    for i in 2:length(parts)
        seg = parts[i]
        (isempty(seg) || seg == ".") && continue
        if seg == ".."
            cand = joinpath(cur, "..")
            cur = ispath(cand) ? realpath(cand) : normpath(cand)
        else
            cand = joinpath(cur, seg)
            cur = ispath(cand) ? realpath(cand) : cand
        end
    end
    return cur
end

function _build_load_path(env::AbstractDict{String,String}, load_paths::AbstractVector{<:AbstractString})
    sep = Sys.iswindows() ? ";" : ":"
    entries = if !haskey(env, "JULIA_LOAD_PATH")
        String["@", "@v#.#", "@stdlib"]
    else
        raw_lp = env["JULIA_LOAD_PATH"]
        isempty(raw_lp) ? String[] : String.(split(raw_lp, sep))
    end
    extra = [String(p) for p in load_paths if !(String(p) in entries)]
    stdlib_idx = findfirst(==("@stdlib"), entries)
    if stdlib_idx === nothing
        append!(entries, extra)
    else
        splice!(entries, stdlib_idx:(stdlib_idx-1), extra)
    end
    return join(entries, sep)
end

# Forward active Julia compilation/bounds flags so workers hit precompiled pkgimages (e.g.
# `--check-bounds=yes` under `Pkg.test`) and match parent optimization/CPU-target semantics.
function _inherited_julia_flags()::Vector{String}
    opts = Base.JLOptions()
    flags = String[]
    if opts.check_bounds == 1
        push!(flags, "--check-bounds=yes")
    elseif opts.check_bounds == 2
        push!(flags, "--check-bounds=no")
    end
    if opts.opt_level != 2
        push!(flags, "--optimize=$(Int(opts.opt_level))")
    end
    if opts.cpu_target != C_NULL
        target = unsafe_string(opts.cpu_target)
        isempty(target) || target == "native" || push!(flags, "-C$(target)")
    end
    return flags
end

function _worker_cmd(
    wid::Int,
    julia_exe::AbstractString,
    project::AbstractString,
    threads_per_worker::Int,
    blas_threads::Int,
    blas_pkg::Union{Nothing,AbstractString},
    blas_lib::Union{Nothing,AbstractString},
    extra_pkgs::AbstractVector{<:AbstractString},
    heap_size_hint::Union{Nothing,AbstractString},
    script_path::AbstractString,
    token::String,
    slots_per_worker::Int=1,
    gcthreads::Union{Nothing,AbstractString}=nothing,
    sysimage::Union{Nothing,AbstractString}=nothing,
    parent_pid::Int=0;
    julia_flags::AbstractVector{<:AbstractString}=_inherited_julia_flags()
)::Vector{String}
    cmd = String[julia_exe, "--startup-file=no"]
    sysimage === nothing || push!(cmd, "--sysimage=$(sysimage)")
    append!(cmd, String.(julia_flags))
    append!(cmd, String["--project=$(project)", "-t", string(threads_per_worker)])
    heap_size_hint === nothing || push!(cmd, "--heap-size-hint=$(heap_size_hint)")
    gcthreads === nothing || push!(cmd, "--gcthreads=$(gcthreads)")
    append!(
        cmd,
        String[script_path, string(wid),
            blas_pkg === nothing ? "" : String(blas_pkg),
            blas_lib === nothing ? "" : String(blas_lib),
            string(blas_threads), token, join(String.(extra_pkgs), ","),
            string(slots_per_worker)]
    )
    parent_pid > 0 && push!(cmd, string(parent_pid))
    return cmd
end

function _worker_env(
    base_env::AbstractDict,
    threads_per_worker::Int,
    blas_threads::Int,
    load_paths::AbstractVector{<:AbstractString}
)::Dict{String,String}
    env = Dict{String,String}(String(k) => String(v) for (k, v) in base_env)
    env["OPENBLAS_NUM_THREADS"] = string(blas_threads)
    env["OMP_NUM_THREADS"] = string(blas_threads)
    env["MKL_NUM_THREADS"] = string(blas_threads)
    env["BLIS_NUM_THREADS"] = string(blas_threads)
    env["JULIA_NUM_THREADS"] = string(threads_per_worker)
    env["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
    get!(env, "MALLOC_MMAP_THRESHOLD_", "131072")
    get!(env, "MALLOC_ARENA_MAX", "2")
    if !isempty(load_paths)
        env["JULIA_LOAD_PATH"] = _build_load_path(env, load_paths)
    end
    return env
end

function _start_worker(
    wid::Int,
    gen::Int,
    julia_exe::AbstractString,
    project::AbstractString,
    threads_per_worker::Int,
    blas_threads::Int,
    blas_pkg::Union{Nothing,AbstractString},
    blas_lib::Union{Nothing,AbstractString},
    extra_pkgs::AbstractVector{<:AbstractString},
    heap_size_hint::Union{Nothing,AbstractString},
    slots_per_worker::Int,
    gcthreads::Union{Nothing,AbstractString},
    sysimage::Union{Nothing,AbstractString},
    load_paths::AbstractVector{<:AbstractString},
    script_path::AbstractString,
    ipc_dir::AbstractString,
    log_dir::Union{Nothing,AbstractString},
    token::String,
    startup_timeout_s::Real,
    register_worker!,
    unregister_worker!
)
    log_path = if log_dir === nothing
        joinpath(ipc_dir, "worker_$(wid)_g$(gen).log")
    else
        mkpath(log_dir)
        joinpath(log_dir, "worker_$(wid)_g$(gen)_$(getpid())_$(time_ns()).log")
    end
    log_io = open(log_path, "w")

    cmd = _worker_cmd(wid, julia_exe, project, threads_per_worker, blas_threads,
        blas_pkg, blas_lib, extra_pkgs, heap_size_hint, script_path, token,
        slots_per_worker, gcthreads, sysimage, Int(getpid()))
    env = _worker_env(ENV, threads_per_worker, blas_threads, load_paths)

    local proc
    try
        base_cmd = setenv(Cmd(cmd), env)
        child = pipeline(Sys.isunix() ? detach(base_cmd) : base_cmd; stderr=log_io)
        proc = open(child, "r+")
    catch
        close(log_io)
        rethrow()
    end
    pid = try
        Int(getpid(proc))
    catch
        0
    end
    pgid = Sys.isunix() ? pid : 0
    if pgid > 0
        lock(_LIVE_STATE_LOCK) do
            push!(_LIVE_PGIDS, pgid)
        end
    end
    channel = Channel{Dict{String,Any}}(max(256, 8 * slots_per_worker))
    reader = @async _read_worker_lines(proc, token, channel)
    worker = _Worker(wid, gen, pid, pgid, false, ReentrantLock(), proc, channel, reader, String(log_path), log_io)
    if !register_worker!(worker)
        _stop_worker!(worker)
        return nothing
    end
    try
        _wait_ready(channel, startup_timeout_s, wid)
    catch err
        unregister_worker!(worker)
        _stop_worker!(worker)
        err isa InterruptException && rethrow()
        error(_format_worker_error(sprint(showerror, err), String(log_path)))
    end
    return worker
end

function _write_request(path::AbstractString, task::BatchTask, resolved_output_dir::Union{Nothing,String})
    open(path, "w") do io
        TOML.print(
            io,
            Dict{String,Any}(
                "id" => task.id,
                "deck_dir" => task.deck_dir,
                "nn_modes" => task.nn_modes,
                "write_output" => task.write_output,
                "output_dir" => something(resolved_output_dir, ""),
                "shared_auto_grid" => task.shared_auto_grid
            )
        )
    end
    return nothing
end

function _failure(task::BatchTask, worker_id::Int, elapsed::Float64, message::AbstractString;
    worker_pid::Int=0)
    return BatchTaskResult(task.id, task.deck_dir, false, elapsed, worker_id, worker_pid, NaN,
        Dict{String,Any}(), String(message))
end

# Match a JSONL reply strictly by (worker_id, task_id, attempt, run_id) to reject stale ABA frames.
function _match_reply(msg::Dict{String,Any}, wid::Int, in_flight::Dict{String,_InFlightEntry})::Union{Nothing,_InFlightEntry}
    get(msg, "type", "") == "done" || return nothing
    get(msg, "worker_id", -1) == wid || return nothing
    run_id = string(get(msg, "run_id", ""))
    entry = get(in_flight, run_id, nothing)
    entry === nothing && return nothing
    get(msg, "task_id", -1) == entry.task_idx || return nothing
    get(msg, "attempt", -1) == entry.attempt || return nothing
    return entry
end

function _parse_task_response(
    entry::_InFlightEntry,
    task::BatchTask,
    wid::Int,
    wpid::Int,
    wlog::String
)::BatchTaskResult
    elapsed = time() - entry.start_time
    if !isfile(entry.resp_path)
        return _failure(task, wid, elapsed,
            _format_worker_error("worker returned no response file for task '$(task.id)'", wlog);
            worker_pid=wpid)
    end
    try
        response = TOML.parsefile(entry.resp_path)
        if Int(get(response, "worker_id", -1)) != wid ||
           Int(get(response, "task_id", -1)) != entry.task_idx ||
           Int(get(response, "attempt", -1)) != entry.attempt ||
           String(get(response, "run_id", "")) != entry.run_id
            return _failure(task, wid, elapsed,
                _format_worker_error("worker response identity mismatch for task '$(task.id)'", wlog);
                worker_pid=wpid)
        end
        metrics = get(response, "metrics", Dict{String,Any}())
        metrics isa AbstractDict || (metrics = Dict{String,Any}())
        ok = Bool(get(response, "ok", false))
        err = get(response, "error", "")
        return BatchTaskResult(
            task.id,
            task.deck_dir,
            ok,
            Float64(get(response, "wall_s", elapsed)),
            wid,
            Int(get(response, "worker_pid", wpid)),
            Float64(get(response, "rss_mib", NaN)),
            Dict{String,Any}(String(k) => v for (k, v) in metrics),
            (isempty(String(err)) || ok) ? nothing : String(err)
        )
    catch err
        return _failure(task, wid, elapsed,
            _format_worker_error("failed to parse worker response for task '$(task.id)': $(sprint(showerror, err))", wlog);
            worker_pid=wpid)
    end
end

"""
    run_batch(tasks; nworkers=..., threads_per_worker=1, slots_per_worker=1, ...) -> Vector{BatchTaskResult}

Run `tasks` through a pool of persistent worker processes and return the results in the same
order as `tasks`.

Each worker is launched with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `BLIS_NUM_THREADS` set to `blas_threads`, with `-t max(threads_per_worker, slots_per_worker)` when `slots_per_worker > 1` (otherwise `-t threads_per_worker`), and with default glibc allocator bounds (`MALLOC_MMAP_THRESHOLD_=131072`
and `MALLOC_ARENA_MAX=2`, preserving any caller environment overrides). When `slots_per_worker

> 1`, each worker runs up to `slots_per_worker`tasks concurrently on separate Julia threads with intra-solve`@threads` loops disabled (`Utilities._with_inner_threads(false)`) to prevent
> nested oversubscription.

`heap_size_hint` sets Julia's `--heap-size-hint` flag on each worker: `nothing` (the default)
scales linearly as `1.5G * slots_per_worker`, a non-empty size string overrides it, and `""`,
`"none"`, or `:none` omits the flag. `gcthreads` sets `--gcthreads`: `nothing` defaults to
`"\$(min(2, slots_per_worker)),1"` when `slots_per_worker > 1` and omits the flag for a single
slot; `""`, `"none"`, or `:none` omits the flag. When more than one concurrent slot is active,
tasks are dispatched in static longest-processing-time (LPT) order with deterministic index
tie-breaking while results are always returned in the original input order; a single active
worker with one slot runs strictly FIFO. `task_timeout_s` bounds one task,
`worker_startup_timeout_s` bounds loading GPEC. When a slot times out, the coordinator
SIGKILLs its worker, marks only the timed-out task failed, and re-queues innocent in-flight
sibling tasks onto a fresh or idle worker (bounded retries). All children (including any still
starting up) are killed and reaped before the function returns.

`blas_pkg` (for example `"AOCL"` or `"MKL"`) is loaded before GPEC in each worker and
verified with `Utilities.verify_blas_abi`; `blas_lib` is forwarded via
`Utilities.configure_blas!`. Pass at most one of the two. On Zen 5, `blas_pkg="AOCL"` speeds
up ideal/Riccati/Vacuum sweeps, whereas `AOCL` `libFLAME` regresses Galerkin banded Cholesky
(`zpbtrf`) by ~29%; keep OpenBLAS or use `Utilities.configure_hybrid_blas!` for Galerkin
workloads. `sysimage` forwards `--sysimage=<path>` to each worker process (validated up front
as an existing file and canonicalized), cutting worker startup time and per-worker private
dirty memory when using a custom sysimage built with `PackageCompiler`. `extra_pkgs`
names optional packages (for example `["IMASdd"]`) to load inside each worker after GPEC.
`load_paths` are inserted into `JULIA_LOAD_PATH` before `@stdlib`, preserving `@`, `@v#.#`
and any inherited entries, so optional packages can live in an external environment.
`julia_exe` selects the Julia executable spawned for each worker; on Unix it must `exec` the
Julia binary directly (rather than forking a child) because workers verify their parent PID
against the coordinator to avoid orphans. On Linux, workers also arm
`PR_SET_PDEATHSIG(SIGKILL)` and the coordinator registers an `atexit` process-group reaper so
`SIGKILL` or `SIGTERM` of the coordinator does not leave orphaned worker processes behind.
"""
function run_batch(
    tasks::AbstractVector{BatchTask};
    nworkers::Union{Nothing,Int}=nothing,
    threads_per_worker::Int=1,
    slots_per_worker::Int=1,
    blas_threads::Int=1,
    blas_pkg::Union{Nothing,AbstractString}=nothing,
    blas_lib::Union{Nothing,AbstractString}=nothing,
    extra_pkgs::AbstractVector{<:AbstractString}=String[],
    heap_size_hint::Union{Nothing,Symbol,AbstractString}=nothing,
    gcthreads::Union{Nothing,Symbol,AbstractString}=nothing,
    sysimage::Union{Nothing,AbstractString}=nothing,
    project::AbstractString=Base.active_project(),
    load_paths::AbstractVector{<:AbstractString}=String[],
    task_timeout_s::Real=600.0,
    worker_startup_timeout_s::Real=180.0,
    log_dir::Union{Nothing,AbstractString}=nothing,
    julia_exe::AbstractString=joinpath(Sys.BINDIR, "julia")
)::Vector{BatchTaskResult}
    isempty(tasks) && return BatchTaskResult[]
    _ensure_atexit_reaper!()

    slots_per_worker >= 1 ||
        throw(ArgumentError("slots_per_worker must be >= 1, got $slots_per_worker"))
    nworkers_eff = nworkers === nothing ?
                   max(1, min(length(tasks), max(1, (Sys.CPU_THREADS ÷ 2) ÷ slots_per_worker))) :
                   nworkers
    nworkers_eff >= 1 || throw(ArgumentError("nworkers must be >= 1, got $nworkers_eff"))
    threads_per_worker >= 1 ||
        throw(ArgumentError("threads_per_worker must be >= 1, got $threads_per_worker"))
    blas_threads >= 1 || throw(ArgumentError("blas_threads must be >= 1, got $blas_threads"))
    task_timeout_s > 0 || throw(ArgumentError("task_timeout_s must be > 0"))
    worker_startup_timeout_s > 0 ||
        throw(ArgumentError("worker_startup_timeout_s must be > 0"))
    !(blas_pkg !== nothing && blas_lib !== nothing) ||
        throw(ArgumentError("pass at most one of blas_pkg and blas_lib"))
    if blas_pkg !== nothing
        occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", blas_pkg) ||
            throw(ArgumentError("blas_pkg must be a Julia identifier, got $(repr(blas_pkg))"))
    end
    for pkg in extra_pkgs
        occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", pkg) ||
            throw(ArgumentError("extra_pkgs entries must be Julia identifiers, got $(repr(pkg))"))
    end
    effective_threads = slots_per_worker > 1 ? max(threads_per_worker, slots_per_worker) : threads_per_worker
    resolved_heap_hint = _resolve_heap_size_hint(heap_size_hint, slots_per_worker)
    resolved_gcthreads = _resolve_gcthreads(gcthreads, slots_per_worker)
    resolved_sysimage = _resolve_sysimage(sysimage)

    seen_ids = Set{String}()
    seen_outputs = Set{String}()
    resolved_output_dirs = Vector{Union{Nothing,String}}(nothing, length(tasks))
    for (i, task) in enumerate(tasks)
        isempty(strip(task.id)) &&
            throw(ArgumentError("task $i: id must not be empty"))
        task.id in seen_ids &&
            throw(ArgumentError("duplicate task id $(repr(task.id)) across batch tasks"))
        push!(seen_ids, task.id)
        all(>(0), task.nn_modes) ||
            throw(ArgumentError("task $(task.id): nn_modes must all be positive"))
        if task.write_output
            task.output_dir === nothing &&
                throw(ArgumentError("task $(task.id): write_output=true requires output_dir"))
            out_canon = _canonical_path(task.output_dir)
            deck_canon = _canonical_path(task.deck_dir)
            out_canon == deck_canon &&
                throw(ArgumentError("task $(task.id): output_dir must differ from deck_dir"))
            out_canon in seen_outputs &&
                throw(ArgumentError("task $(task.id): duplicate output_dir $(task.output_dir) across write_output tasks"))
            push!(seen_outputs, out_canon)
            resolved_output_dirs[i] = out_canon
        end
    end

    n_active = min(nworkers_eff, length(tasks))
    total_slots = min(n_active * slots_per_worker, length(tasks))
    task_order = _schedule_order(tasks, total_slots)
    ipc_dir = mktempdir(; cleanup=false)
    lock(_LIVE_STATE_LOCK) do
        push!(_LIVE_IPC_DIRS, ipc_dir)
    end
    script_path = joinpath(ipc_dir, "worker.jl")
    open(script_path, "w") do io
        write(io, _WORKER_SCRIPT)
    end

    results = Vector{Union{Nothing,BatchTaskResult}}(nothing, length(tasks))
    state_lock = ReentrantLock()
    work_cond = Threads.Condition(state_lock)
    pending = copy(task_order)
    attempts = zeros(Int, length(tasks))
    sibling_retries = zeros(Int, length(tasks))
    solo_retry = fill(false, length(tasks))
    max_sibling_retries = max(3, slots_per_worker)
    remaining_unfinished = Ref(length(tasks))
    active_loops = Ref(n_active)
    next_seq = Ref(0)
    worker_gens = zeros(Int, n_active)
    workers = _Worker[]
    shutdown = Ref(false)

    function take_seq()
        return lock(state_lock) do
            next_seq[] += 1
            return next_seq[]
        end
    end

    function try_take_task!(worker_empty::Bool, worker_has_solo::Bool)
        return lock(state_lock) do
            (shutdown[] || _EXITING[]) && return nothing
            worker_has_solo && return nothing
            isempty(pending) && return nothing
            for k in eachindex(pending)
                idx = pending[k]
                if !solo_retry[idx] || worker_empty
                    deleteat!(pending, k)
                    attempts[idx] += 1
                    return (idx, attempts[idx], solo_retry[idx])
                end
            end
            return nothing
        end
    end

    function record_terminal!(idx::Int, res::BatchTaskResult)
        lock(state_lock) do
            if results[idx] === nothing
                results[idx] = res
                solo_retry[idx] = false
                remaining_unfinished[] -= 1
                notify(work_cond; all=true)
            end
        end
        return nothing
    end

    function requeue_task_unlocked!(idx::Int)
        if results[idx] === nothing && !(idx in pending)
            pushfirst!(pending, idx)
        end
        return nothing
    end

    function register_worker!(w::_Worker)
        return lock(state_lock) do
            (shutdown[] || _EXITING[]) && return false
            push!(workers, w)
            return true
        end
    end

    function unregister_worker!(w::_Worker)
        lock(state_lock) do
            filter!(x -> x !== w, workers)
        end
        return nothing
    end

    function spawn_worker(wid::Int)
        gen = lock(state_lock) do
            (shutdown[] || _EXITING[]) && return 0
            worker_gens[wid] += 1
            return worker_gens[wid]
        end
        gen == 0 && return nothing
        token = "__GPEC_BATCH_MSG_$(getpid())_$(wid)_$(gen)_$(time_ns())__"
        return try
            _start_worker(wid, gen, julia_exe, project, effective_threads, blas_threads,
                blas_pkg, blas_lib, extra_pkgs, resolved_heap_hint, slots_per_worker,
                resolved_gcthreads, resolved_sysimage, load_paths, script_path, ipc_dir,
                log_dir, token, worker_startup_timeout_s, register_worker!,
                unregister_worker!)
        catch err
            err isa InterruptException && rethrow()
            return err
        end
    end

    function drop_worker(worker)
        worker === nothing && return nothing
        unregister_worker!(worker)
        _stop_worker!(worker)
        return nothing
    end

    function worker_loop(wid::Int)
        worker = nothing
        in_flight = Dict{String,_InFlightEntry}()
        has_solo = false
        # A claim stays owned until dispatch registration, requeue, or terminal failure.
        claimed_idx = nothing

        function consume_message!(msg::Dict{String,Any}, w::_Worker)
            entry = _match_reply(msg, wid, in_flight)
            entry === nothing && return false
            res = _parse_task_response(entry, tasks[entry.task_idx], wid, w.pid, w.log_path)
            record_terminal!(entry.task_idx, res)
            delete!(in_flight, entry.run_id)
            isempty(in_flight) && (has_solo = false)
            return true
        end

        function drain_ready!(w::_Worker)
            drained = false
            while isready(w.channel)
                msg = take!(w.channel)
                drained |= consume_message!(msg, w)
            end
            return drained
        end

        function handle_worker_crash!(w::_Worker)
            drain_ready!(w)
            if isopen(w.channel)
                # When stdin write failed before the reader saw EOF, close stdin and briefly
                # await reader EOF so already-buffered frames from finished siblings are drained.
                try
                    close(w.proc.in)
                catch
                end
                Base.timedwait(() -> isready(w.channel) || !isopen(w.channel), 0.25; pollint=0.005)
                drain_ready!(w)
            end
            wpid = w.pid
            wlog = w.log_path
            drop_worker(w)
            worker = nothing
            drain_ready!(w)
            if !isempty(in_flight)
                ambiguous = length(in_flight) > 1
                now_t = time()
                lock(state_lock) do
                    for entry in values(in_flight)
                        results[entry.task_idx] === nothing || continue
                        if ambiguous && !solo_retry[entry.task_idx]
                            solo_retry[entry.task_idx] = true
                            requeue_task_unlocked!(entry.task_idx)
                        else
                            msg = _format_worker_error(
                                "worker exited before completing task '$(tasks[entry.task_idx].id)'", wlog)
                            results[entry.task_idx] = _failure(tasks[entry.task_idx], wid,
                                now_t - entry.start_time, msg; worker_pid=wpid)
                            solo_retry[entry.task_idx] = false
                            remaining_unfinished[] -= 1
                        end
                    end
                    notify(work_cond; all=true)
                end
                empty!(in_flight)
                has_solo = false
            end
            return nothing
        end

        try
            while true
                lock(state_lock) do
                    shutdown[] || _EXITING[]
                end && break
                # Fill free slots on this worker up to slots_per_worker (or 1 for a solo_retry task).
                while length(in_flight) < slots_per_worker && !has_solo
                    claimed = try_take_task!(isempty(in_flight), has_solo)
                    claimed === nothing && break
                    idx, att, is_solo = claimed
                    claimed_idx = idx

                    if worker !== nothing && !isopen(worker.channel) && isempty(in_flight)
                        drop_worker(worker)
                        worker = nothing
                    end

                    if worker === nothing
                        started = spawn_worker(wid)
                        if started === nothing
                            lock(state_lock) do
                                requeue_task_unlocked!(idx)
                                notify(work_cond; all=true)
                            end
                            claimed_idx = nothing
                            return nothing
                        end
                        if started isa Exception
                            record_terminal!(idx, _failure(tasks[idx], wid, 0.0,
                                "worker startup failed: " * sprint(showerror, started)))
                            claimed_idx = nothing
                            # Other workers may still finish the remaining tasks; give up this loop.
                            return nothing
                        end
                        worker = started
                    end

                    seq = take_seq()
                    run_id = "w$(wid)_g$(worker.gen)_t$(idx)_a$(att)_s$(seq)"
                    req_path = joinpath(ipc_dir, "req_$(run_id).toml")
                    resp_path = joinpath(ipc_dir, "resp_$(run_id).toml")
                    start_t = time()
                    req_line = try
                        _write_request(req_path, tasks[idx], resolved_output_dirs[idx])
                        _json_encode_obj(
                            "run_id" => run_id,
                            "worker_id" => wid,
                            "task_id" => idx,
                            "attempt" => att,
                            "req_path" => req_path,
                            "resp_path" => resp_path
                        )
                    catch err
                        err isa InterruptException && rethrow()
                        record_terminal!(
                            idx,
                            _failure(tasks[idx], wid, time() - start_t,
                                "failed to prepare worker request for task '$(tasks[idx].id)': " * sprint(showerror, err);
                                worker_pid=worker.pid)
                        )
                        claimed_idx = nothing
                        continue
                    end
                    write_ok = true
                    try
                        write(worker.proc, req_line, '\n')
                        flush(worker.proc)
                    catch err
                        err isa InterruptException && rethrow()
                        write_ok = false
                    end
                    if write_ok
                        in_flight[run_id] = _InFlightEntry(
                            run_id, idx, att, req_path, resp_path, start_t, start_t + Float64(task_timeout_s)
                        )
                        claimed_idx = nothing
                        is_solo && (has_solo = true)
                    else
                        # Dispatch never reached the worker: re-queue idx (bounded) and resolve prior in-flight tasks.
                        w_dead = worker::_Worker
                        wpid = w_dead.pid
                        wlog = w_dead.log_path
                        handle_worker_crash!(w_dead)
                        lock(state_lock) do
                            if results[idx] === nothing
                                if sibling_retries[idx] < max_sibling_retries
                                    sibling_retries[idx] += 1
                                    requeue_task_unlocked!(idx)
                                else
                                    msg = _format_worker_error(
                                        "worker stdin closed before dispatching task '$(tasks[idx].id)'", wlog)
                                    results[idx] = _failure(tasks[idx], wid, 0.0, msg; worker_pid=wpid)
                                    solo_retry[idx] = false
                                    remaining_unfinished[] -= 1
                                end
                            end
                            notify(work_cond; all=true)
                        end
                        claimed_idx = nothing
                        break
                    end
                end

                # No active tasks on this worker: wait for re-queued work or pool completion.
                if isempty(in_flight)
                    should_exit = lock(state_lock) do
                        while true
                            (shutdown[] || _EXITING[] || remaining_unfinished[] <= 0) && return true
                            !isempty(pending) && return false
                            wait(work_cond)
                        end
                    end
                    should_exit && break
                    continue
                end

                # Wait for either a reply, the earliest in-flight deadline, or worker channel closure.
                w = worker::_Worker
                drain_ready!(w)
                isempty(in_flight) && continue

                min_deadline = minimum(e.deadline for e in values(in_flight))
                wait_s = max(0.0, min_deadline - time())
                if wait_s > 0.0 && !isready(w.channel) && isopen(w.channel)
                    Base.timedwait(() -> isready(w.channel) || !isopen(w.channel) || lock(() -> shutdown[], state_lock), wait_s; pollint=0.01)
                end

                lock(() -> shutdown[], state_lock) && break

                # Always drain buffered replies before evaluating timeouts or worker exit.
                drain_ready!(w)
                isempty(in_flight) && continue

                now_t = time()
                expired = _InFlightEntry[e for e in values(in_flight) if now_t >= e.deadline]
                if !isempty(expired)
                    wpid = w.pid
                    wlog = w.log_path
                    drop_worker(w)
                    worker = nothing
                    expired_ids = Set{String}(e.run_id for e in expired)
                    innocent = _InFlightEntry[e for e in values(in_flight) if !(e.run_id in expired_ids)]
                    lock(state_lock) do
                        for e in expired
                            results[e.task_idx] === nothing || continue
                            msg = _format_worker_error(
                                "timed out after $(task_timeout_s) s waiting for '$(tasks[e.task_idx].id)'", wlog)
                            results[e.task_idx] = _failure(tasks[e.task_idx], wid,
                                now_t - e.start_time, msg; worker_pid=wpid)
                            solo_retry[e.task_idx] = false
                            remaining_unfinished[] -= 1
                        end
                        for e in innocent
                            results[e.task_idx] === nothing || continue
                            if sibling_retries[e.task_idx] < max_sibling_retries
                                sibling_retries[e.task_idx] += 1
                                requeue_task_unlocked!(e.task_idx)
                            else
                                msg = _format_worker_error(
                                    "task '$(tasks[e.task_idx].id)' exceeded sibling retry limit ($(max_sibling_retries)) after worker timeout reset",
                                    wlog)
                                results[e.task_idx] = _failure(tasks[e.task_idx], wid,
                                    now_t - e.start_time, msg; worker_pid=wpid)
                                solo_retry[e.task_idx] = false
                                remaining_unfinished[] -= 1
                            end
                        end
                        notify(work_cond; all=true)
                    end
                    empty!(in_flight)
                    has_solo = false
                    continue
                end

                if !isopen(w.channel)
                    handle_worker_crash!(w)
                end
            end
        catch
            lock(state_lock) do
                shutdown[] = true
                notify(work_cond; all=true)
            end
            rethrow()
        finally
            wpid = worker === nothing ? 0 : worker.pid
            wlog = worker === nothing ? "" : worker.log_path
            if claimed_idx !== nothing
                idx = claimed_idx::Int
                record_terminal!(idx, _failure(tasks[idx], wid, 0.0,
                    "worker loop $(wid) terminated unexpectedly while dispatching task '$(tasks[idx].id)'";
                    worker_pid=wpid))
            end
            drop_worker(worker)
            worker = nothing
            if !isempty(in_flight)
                now_t = time()
                for entry in values(in_flight)
                    msg = _format_worker_error(
                        "worker loop $(wid) terminated unexpectedly while running task '$(tasks[entry.task_idx].id)'",
                        wlog)
                    record_terminal!(entry.task_idx, _failure(tasks[entry.task_idx], wid,
                        now_t - entry.start_time, msg; worker_pid=wpid))
                end
                empty!(in_flight)
            end
            lock(state_lock) do
                active_loops[] -= 1
                notify(work_cond; all=true)
            end
        end
        return nothing
    end

    worker_tasks = Task[]
    try
        for wid in 1:n_active
            push!(worker_tasks, Threads.@spawn worker_loop(wid))
        end
        for task in worker_tasks
            wait(task)
        end

        for i in eachindex(tasks)
            if results[i] === nothing
                results[i] = _failure(tasks[i], 0, 0.0,
                    "no worker completed this task; inspect the worker logs")
            end
        end
        return BatchTaskResult[results[i]::BatchTaskResult for i in eachindex(tasks)]
    finally
        to_stop = lock(state_lock) do
            shutdown[] = true
            notify(work_cond; all=true)
            w = copy(workers)
            empty!(workers)
            return w
        end
        for worker in to_stop
            try
                _stop_worker!(worker)
            catch
            end
        end
        for task in worker_tasks
            try
                wait(task)
            catch
            end
        end
        leftover = lock(state_lock) do
            w = copy(workers)
            empty!(workers)
            return w
        end
        for worker in leftover
            try
                _stop_worker!(worker)
            catch
            end
        end
        rm(ipc_dir; recursive=true, force=true)
        lock(_LIVE_STATE_LOCK) do
            delete!(_LIVE_IPC_DIRS, ipc_dir)
        end
    end
end

end # module BatchRunner
