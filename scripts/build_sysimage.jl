#!/usr/bin/env julia
const _BUILD_SYSIMAGE_USAGE = """
Build a custom PackageCompiler sysimage for GeneralizedPerturbedEquilibrium using an
external build environment (NEVER add PackageCompiler to GPEC's Project.toml).

    julia --startup-file=no scripts/build_sysimage.jl [options]

Options:
  --output PATH             Output sysimage path (default: <tempdir>/gpec_sysimage.<dlext>;
                            keep generated .so/.dylib/.dll files outside the repository)
  --project DIR             GPEC project directory (default: repository root)
  --extra-pkgs PKG1,PKG2    Extra packages to bundle alongside GeneralizedPerturbedEquilibrium
                            (e.g. IMASdd; repeatable or comma-separated)
  --cpu-target SPEC         LLVM CPU target for PackageCompiler (default: "native", which keeps
                            the AVX-512F vrsqrt14pd vacuum kernel enabled on Zen 5).
                            Portable multi-arch example:
                              "generic;sandybridge,-xsaveopt,clone_all;haswell,-rdrnd,base(1);znver5,clone_all"
  --precompile-script PATH  Custom precompile execution script. When omitted, runs a minimal
                            built-in workload covering Equilibrium, LocalStability,
                            ForceFreeStates (Forward/Riccati/Galerkin), Vacuum, ErrorFields,
                            KineticForces, and Tearing.
  --build-env DIR           External Julia environment containing PackageCompiler. When
                            omitted, uses PackageCompiler if already on LOAD_PATH or creates
                            a disposable temporary environment referencing the local depot.
  --incremental             Build incrementally on top of Julia's base sysimage (default)
  --no-incremental          Build a standalone non-incremental sysimage from scratch
  -h, --help                Show this help text and exit

Using the resulting sysimage with BatchRunner:
    julia --startup-file=no --project=. scripts/run_batch.jl --sysimage /path/to/gpec.so ...
"""

using Pkg
using Printf
using TOML

const _DEFAULT_OUTPUT_FILENAME = "gpec_sysimage." * Base.Libc.Libdl.dlext
const _PKG_IDENT_RE = r"^[A-Za-z_][A-Za-z0-9_]*$"

struct BuildSysimageError <: Exception
    msg::String
end
Base.showerror(io::IO, err::BuildSysimageError) = print(io, err.msg)

function _usage_error(message::AbstractString)
    throw(BuildSysimageError("build_sysimage.jl: " * String(message) * "\nRun with --help for options."))
end

function default_sysimage_output()::String
    return joinpath(tempdir(), _DEFAULT_OUTPUT_FILENAME)
end

function default_project_dir()::String
    return abspath(joinpath(@__DIR__, ".."))
end

function parse_args(args::AbstractVector{<:AbstractString})
    opts = Dict{String,Any}(
        "help" => false,
        "output" => default_sysimage_output(),
        "project" => default_project_dir(),
        "extra_pkgs" => String[],
        "cpu_target" => "native",
        "precompile_script" => nothing,
        "build_env" => nothing,
        "incremental" => true,
    )
    i = 1
    while i <= length(args)
        arg = String(args[i])
        if arg == "--help" || arg == "-h"
            opts["help"] = true
            return opts
        elseif arg == "--incremental"
            opts["incremental"] = true
            i += 1
        elseif arg == "--no-incremental"
            opts["incremental"] = false
            i += 1
        elseif startswith(arg, "--")
            key, value = occursin('=', arg) ? split(arg, '='; limit=2) : (arg, nothing)
            key_norm = replace(key[3:end], "-" => "_")
            if !(key_norm in ("output", "project", "extra_pkgs", "cpu_target",
                              "precompile_script", "build_env"))
                _usage_error("unknown option --$(replace(key_norm, "_" => "-"))")
            end
            if value === nothing
                i += 1
                i <= length(args) || _usage_error("missing value for --$(replace(key_norm, "_" => "-"))")
                value = String(args[i])
            else
                value = String(value)
            end
            if key_norm == "extra_pkgs"
                parts = [strip(String(p)) for p in split(value, ','; keepempty=false)]
                isempty(parts) && _usage_error("--extra-pkgs requires at least one package name")
                for pkg in parts
                    occursin(_PKG_IDENT_RE, pkg) ||
                        _usage_error("invalid package identifier in --extra-pkgs: $(repr(pkg))")
                    pkg in opts["extra_pkgs"] || push!(opts["extra_pkgs"], pkg)
                end
            elseif key_norm == "cpu_target"
                s = strip(value)
                isempty(s) && _usage_error("--cpu-target must not be empty")
                opts["cpu_target"] = s
            elseif key_norm == "output"
                s = strip(value)
                isempty(s) && _usage_error("--output must not be empty")
                opts["output"] = abspath(s)
            elseif key_norm == "project"
                s = strip(value)
                isempty(s) && _usage_error("--project must not be empty")
                opts["project"] = abspath(s)
            elseif key_norm == "precompile_script"
                s = strip(value)
                isempty(s) && _usage_error("--precompile-script must not be empty")
                opts["precompile_script"] = abspath(s)
            elseif key_norm == "build_env"
                s = strip(value)
                isempty(s) && _usage_error("--build-env must not be empty")
                opts["build_env"] = abspath(s)
            end
            i += 1
        else
            _usage_error("unexpected positional argument: $(repr(arg))")
        end
    end

    isdir(opts["output"]) && _usage_error("--output must name a file, not a directory: $(opts["output"])")
    isdir(opts["project"]) || _usage_error("--project directory not found: $(opts["project"])")
    (isfile(joinpath(opts["project"], "Project.toml")) ||
     isfile(joinpath(opts["project"], "JuliaProject.toml"))) ||
        _usage_error("--project has no Project.toml: $(opts["project"])")
    if opts["precompile_script"] !== nothing && !isfile(opts["precompile_script"])
        _usage_error("--precompile-script file not found: $(opts["precompile_script"])")
    end
    if opts["build_env"] !== nothing && !isdir(opts["build_env"])
        _usage_error("--build-env directory not found: $(opts["build_env"])")
    end
    return opts
end

# Minimal representative workload covering every GPEC stage while keeping sysimage size lean.
function default_precompile_script_source(extra_pkgs::AbstractVector{<:AbstractString}=String[])::String
    extra_loads = join(["using $(pkg)" for pkg in extra_pkgs], "\n")
    return """
    using GeneralizedPerturbedEquilibrium
    using TOML
    using Printf
    import Logging
    $(extra_loads)

    const _GPEC = GeneralizedPerturbedEquilibrium

    function _run_deck(inputs; files=(), write_output::Bool=false)
        mktempdir() do workdir
            for (name, text) in files
                write(joinpath(workdir, name), text)
            end
            open(io -> TOML.print(io, inputs), joinpath(workdir, "gpec.toml"), "w")
            Logging.with_logger(Logging.NullLogger()) do
                redirect_stdio(; stdout=devnull) do
                    return _GPEC.main([workdir]; write_output=write_output)
                end
            end
        end
    end

    function _fmt_gfile_block(vals::AbstractVector{Float64})
        io = IOBuffer()
        for (i, v) in enumerate(vals)
            @printf(io, "%16.9e", v)
            if i % 5 == 0 || i == length(vals)
                write(io, "\\n")
            end
        end
        return String(take!(io))
    end

    function _tiny_efit_gfile()
        nw, nh = 17, 17
        r0, rleft, rdim, zmid, zdim = 1.7, 1.0, 1.4, 0.0, 1.4
        simag, sibry, bcentr, current = 0.0, 0.25, 5.0, 1.0e6
        s = collect(range(0.0, 1.0; length=nw))
        fpol = r0 * bcentr .* (1.0 .+ 0.3 .* s .^ 2)
        pres = 2.0e4 .* (1.0 .- s) .^ 2
        ffprime = zeros(nw)
        pprime = -4.0e4 .* (1.0 .- s) ./ sibry
        qprof = 1.5 .+ 1.2 .* s
        rgrid = range(rleft, rleft + rdim; length=nw)
        zgrid = range(zmid - zdim / 2, zmid + zdim / 2; length=nh)
        psi_rz = [(r - r0)^2 + (z - zmid)^2 for r in rgrid, z in zgrid]
        hdr = Float64[rdim, zdim, r0, rleft, zmid, r0, zmid, simag, sibry, bcentr,
            current, simag, 0.0, r0, 0.0, zmid, 0.0, sibry, 0.0, 0.0]
        io = IOBuffer()
        write(io, "PRECOMPILE                                        0   17   17\\n")
        write(io, _fmt_gfile_block(hdr))
        write(io, _fmt_gfile_block(fpol))
        write(io, _fmt_gfile_block(pres))
        write(io, _fmt_gfile_block(ffprime))
        write(io, _fmt_gfile_block(pprime))
        write(io, _fmt_gfile_block(vec(psi_rz)))
        write(io, _fmt_gfile_block(qprof))
        return String(take!(io))
    end

    # Solovev stability: Riccati (+ LocalStability/Ballooning + Tearing), Forward, Galerkin (+ Match), Vacuum.
    stability = Dict{String,Any}(
        "Equilibrium" => Dict{String,Any}(
            "jac_type" => "pest", "grid_type" => "core_edge_packed",
            "psilow" => 1e-4, "psihigh" => 0.9995,
            "mpsi" => 16, "mtheta" => 64, "newq0" => 0, "flux_surface_rtol" => 1e-7
        ),
        "Wall" => Dict{String,Any}(
            "shape" => "conformal", "standoff_fraction" => 0.2415, "equal_arc_wall" => true
        ),
        "ForceFreeStates" => Dict{String,Any}(
            "vac_flag" => true, "dW_edge_scan_start" => 0.99,
            "qlow" => 1.02, "qhigh" => 1e3, "nn" => 1,
            "mtheta_vacuum" => 64, "singfac_min" => 1e-4
        ),
        "Solovev" => Dict{String,Any}(
            "mr" => 64, "mz" => 64, "ma" => 64,
            "elongation" => 1.6, "a" => 0.33, "r0" => 1.0, "q0" => 1.9
        )
    )

    for formalism in ("Riccati", "Forward", "Galerkin")
        stability["ForceFreeStates"]["integrator"] = formalism
        for name in ("Riccati", "Forward", "Galerkin", "LocalStability", "Ballooning", "Match")
            delete!(stability, name)
        end
        stability[formalism] = formalism == "Galerkin" ?
            Dict{String,Any}("nx" => 32, "rpec_flag" => true) :
            Dict{String,Any}("eulerlagrange_tolerance" => 1e-7)
        if formalism == "Riccati"
            stability["LocalStability"] = Dict{String,Any}(
                "theta_k" => 0.0, "alpha_boundary_scan" => true
            )
            stability["Ballooning"] = Dict{String,Any}(
                "n_scan" => 4, "psi_window" => [0.45, 0.55]
            )
        elseif formalism == "Galerkin"
            stability["Match"] = Dict{String,Any}(
                "eta" => 8e-8, "rho" => 3.3e-7, "rotation" => 1.0, "gamma" => 5 / 3
            )
        end
        res = _run_deck(stability)
        if formalism == "Riccati" && res.ffs !== nothing && !isempty(res.ffs.surfaces)
            Logging.with_logger(Logging.NullLogger()) do
                _GPEC.solve(
                    _GPEC.TearingProblem(res.ffs; eta=1e-7, rho=1e-7, coupling_mode=:uncoupled),
                    _GPEC.GGJModel();
                    config=_GPEC.TearingConfig(;
                        gamma_range=(100.0, 2000.0), omega_range=(-1000.0, 1000.0),
                        nre=4, nim=4, amr_passes=1
                    )
                )
            end
        end
    end

    # Synthetic EFIT auto-grid multi-n path.
    efit_auto = Dict{String,Any}(
        "Equilibrium" => Dict{String,Any}(
            "eq_filename" => "tiny.geqdsk", "eq_type" => "efit", "jac_type" => "hamada",
            "grid_type" => "auto", "psilow" => 1e-3, "psihigh" => 0.95, "mpsi" => 0,
            "psi_accuracy" => 0.02, "mtheta" => 32, "newq0" => 0, "flux_surface_rtol" => 1e-6
        ),
        "ForceFreeStates" => Dict{String,Any}(
            "vac_flag" => true, "qlow" => 1.02, "qhigh" => 3.5, "nn" => [1, 2],
            "delta_mlow" => 2, "delta_mhigh" => 2, "mtheta_vacuum" => 32,
            "singfac_min" => 1e-3, "integrator" => "Forward", "truncate_at_rational_offset" => false
        ),
        "Forward" => Dict{String,Any}("eulerlagrange_tolerance" => 1e-6)
    )
    _run_deck(efit_auto; files=("tiny.geqdsk" => _tiny_efit_gfile(),))

    # TJ-analytic kinetic + coil forcing: PerturbedEquilibrium, ErrorFields, KineticForces.
    kinetic_table = join(
        ("\$(x) 1.2e19 1.2e19 \$(20 + 180 * (1 - x)) \$(20 + 180 * (1 - x)) \$(2e4 * (1 - x))"
         for x in range(0, 1; length=12)),
        "\\n"
    )
    response = Dict{String,Any}(
        "Equilibrium" => Dict{String,Any}(
            "kinetic_file" => "kinetic.dat", "jac_type" => "hamada",
            "grid_type" => "core_edge_packed", "psilow" => 0.01, "psihigh" => 0.99,
            "mpsi" => 16, "mtheta" => 64
        ),
        "TJAnalytic" => Dict{String,Any}(
            "r0" => 1.7, "a" => 0.17, "q0" => 1.6, "qa" => 3.2,
            "p0" => 0.1, "pressure_peaking" => 2.0, "B0" => 1.0,
            "ma" => 32, "mtheta" => 64, "solver" => "direct"
        ),
        "ForceFreeStates" => Dict{String,Any}(
            "vac_flag" => true, "qlow" => 1.02, "qhigh" => 1e3, "nn" => 1,
            "delta_mlow" => 4, "delta_mhigh" => 4, "mtheta_vacuum" => 64,
            "singfac_min" => 1e-4, "integrator" => "Forward", "truncate_at_rational_offset" => false
        ),
        "Forward" => Dict{String,Any}("eulerlagrange_tolerance" => 1e-6),
        "ForcingTerms" => Dict{String,Any}(
            "forcing_data_format" => "coil", "machine" => "d3d",
            "mtheta_coil" => 32, "nzeta_coil" => 8,
            "coil_set" => [Dict{String,Any}(
                "name" => "c", "currents" => [1000.0, 500.0, -500.0, -1000.0, -500.0, 500.0]
            )]
        ),
        "PerturbedEquilibrium" => Dict{String,Any}(
            "compute_singular_coupling" => true, "regularization_width" => 0.05
        ),
        "ErrorFields" => Dict{String,Any}(
            "fd_step_shift_m" => 1e-3, "fd_step_tilt_deg" => 0.1, "rotation_center" => "conductor"
        ),
        "KineticForces" => Dict{String,Any}(
            "bounce_harmonic_max" => 1, "electron" => false, "nutype" => "harmonic",
            "f0type" => "maxwellian", "atol_pitch" => 1e-4, "axis_validity_suppression" => true
        )
    )
    _run_deck(response; files=("kinetic.dat" => kinetic_table,))

    # Exercise BLAS ABI verification and reset stateful caches cleanly.
    _GPEC.Utilities.verify_blas_abi()
    _GPEC.Vacuum.reset_caches!()
    _GPEC.KineticForces.reset_caches!()
    _GPEC.LocalStability.reset_caches!()
    """
end

function _is_offline_env()::Bool
    return lowercase(strip(get(ENV, "JULIA_PKG_OFFLINE", ""))) in ("1", "true", "yes")
end

function _load_package_compiler(build_env::Union{Nothing,String})
    temp_env = nothing
    if build_env !== nothing
        proj_toml = isfile(joinpath(build_env, "Project.toml")) ?
            joinpath(build_env, "Project.toml") :
            joinpath(build_env, "JuliaProject.toml")
        isfile(proj_toml) || throw(BuildSysimageError(
            "PackageCompiler build environment $(repr(build_env)) has no Project.toml.\n" *
            "Create an external build environment (NEVER add PackageCompiler to GPEC's Project.toml):\n" *
            "    julia --project=$(build_env) -e 'using Pkg; Pkg.add(\"PackageCompiler\")'"
        ))
        Pkg.activate(build_env; io=devnull)
        pkgid = Base.identify_package("PackageCompiler")
        if pkgid === nothing || Base.locate_package(pkgid) === nothing
            throw(BuildSysimageError(
                "PackageCompiler is not available in build environment $(repr(build_env)).\n" *
                "Install it into that external environment (NEVER add PackageCompiler to GPEC's Project.toml):\n" *
                "    julia --project=$(build_env) -e 'using Pkg; Pkg.add(\"PackageCompiler\")'"
            ))
        end
        return Base.require(pkgid), temp_env
    end

    existing = Base.identify_package("PackageCompiler")
    if existing !== nothing && Base.locate_package(existing) !== nothing
        return Base.require(existing), temp_env
    end

    temp_env = mktempdir(; prefix="gpec_pkgcompiler_env_")
    try
        Pkg.activate(temp_env; io=devnull)
        _is_offline_env() && Pkg.offline(true)
        Pkg.add("PackageCompiler"; io=stderr)
        pkgid = Base.identify_package("PackageCompiler")
        (pkgid === nothing || Base.locate_package(pkgid) === nothing) &&
            error("PackageCompiler could not be located after Pkg.add")
        return Base.require(pkgid), temp_env
    catch err
        rm(temp_env; recursive=true, force=true)
        throw(BuildSysimageError(
            "PackageCompiler is unavailable in the active depot or environment " *
            "($(sprint(showerror, err))).\n" *
            "Install PackageCompiler into an external build environment (NEVER add it to GPEC's Project.toml) " *
            "and pass --build-env DIR, for example:\n" *
            "    julia --project=/tmp/gpec_pc_env -e 'using Pkg; Pkg.add(\"PackageCompiler\")'\n" *
            "    julia --startup-file=no scripts/build_sysimage.jl --build-env /tmp/gpec_pc_env --output /tmp/gpec.so"
        ))
    end
end

function _prepare_target_project(project::String, extra_pkgs::Vector{String})
    isempty(extra_pkgs) && return project, nothing
    proj_file = isfile(joinpath(project, "Project.toml")) ?
        joinpath(project, "Project.toml") : joinpath(project, "JuliaProject.toml")
    parsed = TOML.parsefile(proj_file)
    deps = get(parsed, "deps", Dict{String,Any}())
    pkg_name = get(parsed, "name", "")
    missing_pkgs = String[p for p in extra_pkgs if !haskey(deps, p) && p != pkg_name]
    isempty(missing_pkgs) && return project, nothing

    # Stage a disposable combined project outside the repo so GPEC's Project.toml/Manifest.toml stay untouched.
    stage_dir = mktempdir(; prefix="gpec_sysimg_stage_")
    prev_proj = Base.active_project()
    try
        Pkg.activate(stage_dir; io=devnull)
        _is_offline_env() && Pkg.offline(true)
        Pkg.develop(Pkg.PackageSpec(path=project); io=stderr)
        Pkg.add(missing_pkgs; io=stderr)
        return stage_dir, stage_dir
    catch err
        rm(stage_dir; recursive=true, force=true)
        throw(BuildSysimageError(
            "Failed to stage --extra-pkgs $(join(missing_pkgs, ", ")) in a temporary build project: " *
            "$(sprint(showerror, err))"
        ))
    finally
        prev_proj !== nothing && Pkg.activate(prev_proj; io=devnull)
    end
end

function build_sysimage(opts::Dict{String,Any})
    output_path = String(opts["output"])
    project = String(opts["project"])
    extra_pkgs = String.(opts["extra_pkgs"])
    cpu_target = String(opts["cpu_target"])
    precompile_script = opts["precompile_script"]
    build_env = opts["build_env"]
    incremental = Bool(opts["incremental"])

    packages = String["GeneralizedPerturbedEquilibrium"]
    for pkg in extra_pkgs
        pkg in packages || push!(packages, pkg)
    end

    pc_mod, temp_build_env = _load_package_compiler(build_env)
    temp_stage_proj = nothing
    temp_precompile_dir = nothing
    try
        target_project, temp_stage_proj = _prepare_target_project(project, extra_pkgs)
        exec_file = if precompile_script !== nothing
            String(precompile_script)
        else
            temp_precompile_dir = mktempdir(; prefix="gpec_sysimg_precompile_")
            p = joinpath(temp_precompile_dir, "precompile_gpec.jl")
            write(p, default_precompile_script_source(extra_pkgs))
            p
        end

        mkpath(dirname(output_path))
        println(stderr, "Building GPEC sysimage:")
        println(stderr, "  output:      ", output_path)
        println(stderr, "  project:     ", target_project)
        println(stderr, "  packages:    ", join(packages, ", "))
        println(stderr, "  cpu_target:  ", cpu_target)
        println(stderr, "  incremental: ", incremental)
        println(stderr, "  precompile:  ", exec_file)
        flush(stderr)

        t0 = time()
        Base.invokelatest(
            pc_mod.create_sysimage,
            packages;
            sysimage_path=output_path,
            project=target_project,
            precompile_execution_file=exec_file,
            cpu_target=cpu_target,
            incremental=incremental,
        )
        elapsed = time() - t0
        size_mib = isfile(output_path) ? filesize(output_path) / (1024.0 * 1024.0) : NaN
        @printf(stderr, "Sysimage built successfully in %.1f s (%.1f MiB): %s\n",
            elapsed, size_mib, output_path)
        return output_path
    finally
        temp_precompile_dir !== nothing && rm(temp_precompile_dir; recursive=true, force=true)
        temp_stage_proj !== nothing && rm(temp_stage_proj; recursive=true, force=true)
        temp_build_env !== nothing && rm(temp_build_env; recursive=true, force=true)
    end
end

function main(args::AbstractVector{<:AbstractString})
    opts = try
        parse_args(args)
    catch err
        if err isa BuildSysimageError
            println(stderr, err.msg)
            return 2
        end
        rethrow()
    end
    if opts["help"]
        println(_BUILD_SYSIMAGE_USAGE)
        return 0
    end
    try
        build_sysimage(opts)
        return 0
    catch err
        if err isa BuildSysimageError
            println(stderr, err.msg)
            return 1
        end
        rethrow()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
