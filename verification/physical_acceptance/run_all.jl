# Physical acceptance suite driver.
#
# Usage:
#   julia --project=. -t4 verification/physical_acceptance/run_all.jl OUT.toml [CASE_ROOT] [--quick]
#
# The output path is the only file written by this suite. The three modules read the frozen
# `gpec.h5` files and the TJ deck read-only; `main(...; write_output=false)` is used for the
# one stage that must be re-solved (the kinetic matrices are not stored in the archive).

using Dates
using TOML

import GeneralizedPerturbedEquilibrium

include(joinpath(@__DIR__, "coils_identifiability.jl"))
include(joinpath(@__DIR__, "kinetic_convergence.jl"))
include(joinpath(@__DIR__, "tearing_5_1_certification.jl"))

const _CASE_ROOT_ENV = "GPEC_CASE_ROOT"

function _clean(x)
    if x isa Bool || x isa Integer
        return x
    elseif x isa Real
        return isfinite(x) ? Float64(x) : string(x)
    elseif x isa Complex
        return (isfinite(real(x)) && isfinite(imag(x))) ?
               [Float64(real(x)), Float64(imag(x))] : string(x)
    elseif x isa Symbol
        return String(x)
    elseif x isa AbstractString
        return String(x)
    elseif x === nothing
        return "nothing"
    elseif x isa NamedTuple
        return Dict(String(k) => _clean(getfield(x, k)) for k in keys(x))
    elseif x isa AbstractDict
        return Dict(String(k) => _clean(v) for (k, v) in x)
    elseif x isa AbstractVector || x isa Tuple
        return [_clean(v) for v in x]
    else
        return string(x)
    end
end

function _coil_metric(m)
    return Dict("name" => m.name, "ncoil" => m.ncoil, "nsec" => m.nsec,
        "radial_deviation" => m.radial_deviation, "z_span" => m.z_span,
        "closure_gap" => m.closure_gap,
        "current_n1_moment" => _clean(m.current_n1_moment),
        "current_sum" => m.current_sum, "peak_current" => m.peak_current)
end

function _coil_records(records)
    return [Dict("kind" => r.kind, "h" => r.h, "mtheta" => r.mtheta,
        "nzeta" => r.nzeta, "nominal" => r.nominal, "b0" => _clean(r.b0),
        "Sx" => _clean(r.Sx), "Sy" => _clean(r.Sy),
        "sigma" => collect(r.sigma), "condition_number" => r.condition_number,
        "rel_sv" => collect(r.rel_sv), "linearity" => r.linearity,
        "noise_floor" => r.noise_floor) for r in records]
end

function _coil_summary(result)
    decks = Dict{String,Any}()
    for (deck, data) in result.decks
        sweeps = [Dict("name" => s.name,
            "shift_verdict" => _clean(s.shift_verdict),
            "tilt_verdict" => _clean(s.tilt_verdict),
            "grid_verdict" => _clean(s.grid_verdict),
            "shift_scaling" => s.shift_scaling,
            "tilt_scaling" => s.tilt_scaling,
            "grid_scaling" => s.grid_scaling,
            "shift_records" => _coil_records(s.shift_records),
            "tilt_records" => _coil_records(s.tilt_records),
            "grid_records" => _coil_records(s.grid_records)) for s in data.sweeps]
        decks[deck] = Dict("h5" => data.h5,
            "metrics" => [_coil_metric(m) for m in data.metrics],
            "sweeps" => sweeps, "psilim" => data.psilim, "b_t0" => data.b_t0,
            "mtheta_coil" => data.mtheta_coil, "nzeta_coil" => data.nzeta_coil)
    end
    return Dict{String,Any}("decks" => decks,
        "positive" => _clean(result.positive),
        "negative" => _clean(result.negative))
end

function _kinetic_summary(result)
    return Dict("case_dir" => result.case_dir,
        "wide_window" => collect(result.wide_window),
        "discovered_bracket" => collect(result.discovered_bracket),
        "frozen_peak" => result.frozen_peak, "frozen_cond" => result.frozen_cond,
        "f64_peak" => result.f64_peak, "f64_peak_cond" => result.f64_peak_cond,
        "big_peak" => result.big_peak, "big_peak_cond" => result.big_peak_cond,
        "big_precision_rel_diff" => result.big_precision_rel_diff,
        "peak_shift_big_minus_frozen" => result.peak_shift_big_minus_frozen,
        "peak_shift_f64_minus_frozen" => result.peak_shift_f64_minus_frozen,
        "fscan_n" => result.fscan_n, "bscan_n" => result.bscan_n,
        "fscan_min_cond" => result.fscan_min_cond, "fscan_max_cond" => result.fscan_max_cond,
        "bscan_min_cond" => result.bscan_min_cond, "bscan_max_cond" => result.bscan_max_cond,
        "davis_kahan" => [_clean(d) for d in result.davis_kahan],
        "observables" => _clean(result.observables),
        "negative_control" => _clean(result.negative_control))
end

function _tearing_summary(result)
    rows = [Dict("tol" => r.tol, "passes" => r.passes, "scan_kind" => r.scan_kind,
        "truncated" => r.truncated, "n_cells" => r.n_cells,
        "n_roots" => r.n_roots, "n_poles" => r.n_poles, "n_filtered" => r.n_filtered,
        "n_unique_roots" => r.n_unique_roots,
        "n_winding_roots" => r.n_winding_roots, "n_winding_poles" => r.n_winding_poles,
        "root" => _clean(r.root), "root_converged" => r.root_converged,
        "root_distance" => r.root_distance,
        "pole" => _clean(r.pole), "pole_converged" => r.pole_converged,
        "pole_distance" => r.pole_distance,
        "polished_pole" => _clean(r.polished_pole),
        "winding_polished_pole" => _clean(r.winding_polished_pole),
        "root_residual" => _clean(r.root_residual),
        "root_residual_relative" => _clean(r.root_residual_relative),
        "pole_residual" => _clean(r.pole_residual),
        "outer_winding" => r.outer_winding, "outer_valid" => r.outer_valid,
        "outer_max_step" => r.outer_max_step,
        "outer_max_segment_length" => r.outer_max_segment_length,
        "outer_certified_between_samples" => r.outer_certified_between_samples,
        "upper_winding" => r.upper_winding,
        "upper_valid" => r.upper_valid, "upper_max_step" => r.upper_max_step,
        "upper_max_segment_length" => r.upper_max_segment_length,
        "upper_certified_between_samples" => r.upper_certified_between_samples,
        "upper_tight_winding" => _clean(r.upper_tight_winding),
        "upper_tight_valid" => _clean(r.upper_tight_valid),
        "upper_n_roots" => r.upper_n_roots, "upper_n_poles" => r.upper_n_poles,
        "root_box_winding" => r.root_box_winding, "pole_box_winding" => r.pole_box_winding,
        "root_above_cut_winding" => r.root_above_cut_winding,
        "threshold_rejected" => r.threshold_rejected) for r in result.rows]
    return Dict("h5" => result.h5, "surface" => collect(result.surface),
        "dp_diag" => _clean(result.dp_diag), "scale" => result.scale, "dc" => result.dc,
        "root" => _clean(result.root), "pole" => _clean(result.pole),
        "frozen_root" => _clean(result.frozen_root), "frozen_pole" => _clean(result.frozen_pole),
        "certified" => _clean(result.certified), "rows" => rows,
        "negative_control" => _clean(result.negative_control), "caveat" => result.caveat,
        "upper_note" => result.upper_note)
end

function _fsync_fd(rawfd::Union{Integer,RawFD}, path::AbstractString)
    rc = ccall(:fsync, Cint, (Cint,), rawfd)
    rc == 0 || Base.systemerror("fsync($(repr(path)))", Libc.errno())
    return nothing
end

function _fsync_dir(dir::AbstractString)
    dirfd = ccall(:open, Cint, (Cstring, Cint), dir, Cint(0))
    dirfd < 0 && Base.systemerror("open($(repr(dir)))", Libc.errno())
    try
        _fsync_fd(dirfd, dir)
    finally
        ccall(:close, Cint, (Cint,), dirfd)
    end
    return nothing
end

function _atomic_write_toml(out::AbstractString, data;
    _fsync::F=_fsync_fd,
    _publish::P=GeneralizedPerturbedEquilibrium._publish_file,
    _fsync_parent::D=_fsync_dir) where {F,P,D}
    out_abs = abspath(out)
    isdir(out_abs) && error("output path is an existing directory: $out_abs")
    dir = dirname(out_abs)
    mkpath(dir)
    tmp = tempname(dir; cleanup=false)
    try
        open(tmp, "w") do io
            TOML.print(io, _clean(data))
            flush(io)
            _fsync(fd(io), tmp)
        end
        # Reuse GPEC's atomic rename helper: calls `jl_fs_rename` directly on Julia 1.11
        # (and `Base.rename` on 1.12+) so rename errors propagate without falling back to copy.
        _publish(tmp, out_abs)
        _fsync_parent(dir)
    catch
        isfile(tmp) && rm(tmp; force=true)
        rethrow()
    end
    return out_abs
end

function main(args::Vector{String}=ARGS)
    quick = "--quick" in args
    positional = filter(a -> !startswith(a, "--"), args)
    isempty(positional) &&
        error("usage: run_all.jl OUT.toml [CASE_ROOT] [--quick]")
    out = abspath(positional[1])
    isdir(out) && error("output path is an existing directory: $out")
    raw_root = length(positional) >= 2 ? positional[2] : get(ENV, _CASE_ROOT_ENV, "")
    isempty(raw_root) &&
        error("usage: run_all.jl OUT.toml CASE_ROOT [--quick] (or set $_CASE_ROOT_ENV)")
    case_root = abspath(raw_root)
    isdir(case_root) || error("case root does not exist: $case_root")

    summary = Dict{String,Any}()
    summary["meta"] = Dict("julia_version" => string(VERSION),
        "threads" => Threads.nthreads(), "quick" => quick,
        "case_root" => case_root, "generated_at" => string(now(UTC)),
        "program" => @__FILE__)
    errors = Dict{String,String}()

    for (name, f) in (("coils", () -> run_coils_identifiability(case_root; quick)),
                      ("kinetic", () -> run_kinetic_convergence(case_root; quick)),
                      ("tearing", () -> run_tearing_certification(case_root; quick)))
        try
            result = f()
            summary[name] = name == "coils" ? _coil_summary(result) :
                            name == "kinetic" ? _kinetic_summary(result) :
                            _tearing_summary(result)
            summary[name]["status"] = "pass"
        catch err
            errors[name] = sprint(showerror, err)
            summary[name] = Dict("status" => "fail", "error" => errors[name])
        end
    end

    _atomic_write_toml(out, summary)
    println("physical acceptance summary written to $out")
    isempty(errors) || begin
        for (name, msg) in errors
            println("  $name failed: $msg")
        end
        exit(1)
    end
    return summary
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
