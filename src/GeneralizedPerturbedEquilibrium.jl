# GeneralizedPerturbedEquilibrium.jl
module GeneralizedPerturbedEquilibrium

# External dependencies used by main and the rerun helpers
using TOML
using Printf
using HDF5
using FastInterpolations

import CommonSolve: solve

const _BANNER = "="^60
const _SECTION = "-"^40

include("Utilities/Utilities.jl")
import .Utilities as Utilities
export Utilities
import .Utilities: save_to_hdf5
export save_to_hdf5

include("Equilibrium/Equilibrium.jl")
import .Equilibrium as Equilibrium
export Equilibrium

# Local high-n stability (Mercier, resistive interchange, ballooning Δ'); depends only on Equilibrium.
include("LocalStability/LocalStability.jl")
import .LocalStability as LocalStability
export LocalStability

include("Vacuum/Vacuum.jl")
import .Vacuum as Vacuum
export Vacuum

# InnerLayer holds the pure inner-region solvers and must load before
# ForceFreeStates, which calls them for the matched-Δ′ Galerkin solve.
include("InnerLayer/InnerLayer.jl")
import .InnerLayer as InnerLayer
export InnerLayer

include("ForcingTerms/ForcingTerms.jl")
import .ForcingTerms as ForcingTerms
export ForcingTerms

include("ForceFreeStates/ForceFreeStates.jl")
import .ForceFreeStates as ForceFreeStates
export ForceFreeStates

include("Tearing/Tearing.jl")
import .Tearing as Tearing
export Tearing
import .Tearing.CriticalResonantField as CriticalResonantField

include("PerturbedEquilibrium/PerturbedEquilibrium.jl")
import .PerturbedEquilibrium as PerturbedEquilibrium
export PerturbedEquilibrium

include("KineticForces/KineticForces.jl")
import .KineticForces as KineticForces
export KineticForces

include("ErrorFields/ErrorFields.jl")
import .ErrorFields as ErrorFields
export ErrorFields

include("Analysis/Analysis.jl")
import .Analysis as Analysis
export Analysis

include("BatchRunner.jl")
import .BatchRunner as BatchRunner
export BatchRunner
using .BatchRunner: BatchTask, BatchTaskResult, run_batch

include("Rerun.jl")

# Scripting-API surface: the integrator selectors, the published result, the equilibrium
# constructor and the forcing description, re-exported so a user needs one `using`.
using .ForceFreeStates: AbstractIntegrator, Forward, Riccati, Galerkin, TestKineticMatrices, KineticMatrices, ForceFreeStatesResult
using .ForceFreeStates: MatchProblem
using .InnerLayer: GGJModel, CCCModel, SLAYERModel
using .Tearing: TearingProblem, TearingConfig, TearingResult, CriticalResonantFieldControl
using .LocalStability: LocalStabilityProblem, Ballooning, LocalStabilityResult
using .Equilibrium: PlasmaEquilibrium, KineticProfileData, IonSpecies, attach_kinetic_profiles!
using .ForcingTerms: RMPField
using .PerturbedEquilibrium: plasma_response, perturbed_equilibrium, PlasmaResponse
using .KineticForces: kinetic_torque, KineticForcesControl, KineticForcesResult
using .ErrorFields: error_fields, ErrorFieldsResult
# The plots and `available_plots`, so one `using` reaches every figure.
for name in names(Analysis)
    name === :Analysis && continue
    @eval using .Analysis: $name
    @eval export $name
end

using .ForceFreeStates: ForceBalanceProblem, kinetic_matrices, _prepare_solve, maybe_reform_equilibrium, refine_equilibrium,
    ForceFreeStatesControl, kinetic_source
include("Deck.jl")
include("Display.jl")

# Validate the `dd` keyword passed to `main` and `build_inputs_from_toml`.
# `GPECIMASddExt` adds the method accepting `IMASdd.dd` once `IMASdd` is loaded.
_validate_imas_dd(::Nothing) = nothing
function _validate_imas_dd(dd)
    throw(ArgumentError("IMAS `dd` support requires `IMASdd`: run `using IMASdd` and pass an `IMASdd.dd` (got $(typeof(dd)))"))
end

function main(args::Vector{String}=String[]; dd=nothing,
              write_output::Bool=true,
              equil::Union{Nothing,Equilibrium.PlasmaEquilibrium}=nothing,
              local_stability::Union{Nothing,LocalStability.LocalStabilityResult}=nothing)
    _validate_imas_dd(dd)
    # Every input source builds a ready `(inputs, eq_config, additional_input)` and hands it to
    # `main_from_inputs`: a gpec.toml working directory, an IMAS `dd`, or a gpec.h5 snapshot.
    if !isempty(args) && endswith(lowercase(args[1]), ".h5")
        if write_output
            inputs, eq_config, additional_input, path, git_version, preloaded_coils = build_inputs_from_h5(args)
            return main_from_inputs(inputs, eq_config, additional_input, path, git_version;
                preloaded_coil_sets=preloaded_coils, write_output, equil, local_stability)
        else
            return mktempdir() do tmpdir
                inputs, eq_config, additional_input, path, git_version, preloaded_coils =
                    build_inputs_from_h5(args; side_file_dir=tmpdir)
                return main_from_inputs(inputs, eq_config, additional_input, path, git_version;
                    preloaded_coil_sets=preloaded_coils, write_output, equil, local_stability)
            end
        end
    end

    path = length(args) >= 1 ? args[1] : "./"

    # Capture git version for reproducibility
    git_version = _gpec_git_version()

    @info "\n$_BANNER\n  GPEC - Generalized Perturbed Equilibrium Code  [$git_version]\n$_BANNER"

    inputs, eq_config, additional_input = build_inputs_from_toml(path; dd=dd)
    return main_from_inputs(inputs, eq_config, additional_input, path, git_version;
        write_output, equil, local_stability)
end

"""
    build_inputs_from_toml(path; dd=nothing) -> (inputs, eq_config, additional_input)

Build the pipeline inputs from a working directory containing `gpec.toml`. Returns the
parsed `inputs` dict, the `EquilibriumConfig`, and the `additional_input` consumed by
`PlasmaEquilibrium` — the analytic `*Config` a `[Solovev]`, `[LargeAspectRatio]` or
`[TJAnalytic]` section states, the `dd` data dictionary for IMAS (load `IMASdd` with `using
IMASdd` first), or `nothing` for file-based equilibria (efit, chease) that `PlasmaEquilibrium`
reads from disk.
"""
function build_inputs_from_toml(path::String; dd=nothing)
    _validate_imas_dd(dd)
    inputs = TOML.parsefile(joinpath(path, "gpec.toml"))

    _stop_on_deprecated_deck_keys(inputs)
    eq_config = equilibrium_config(inputs, path)

    # An equilibrium is IMAS-fed (via the dd kwarg), analytic (stated by its section), or read from a file (nothing).
    additional_input = eq_config.eq_type == "imas" ? dd : analytic_config(inputs)

    return inputs, eq_config, additional_input
end

"""
    main_from_inputs(inputs, eq_config, additional_input, path, git_version;
                     preloaded_coil_sets=nothing, write_output=true, equil=nothing,
                     local_stability=nothing)

Run the pipeline every input source (`build_inputs_from_*`) funnels into. `additional_input` is forwarded
to `PlasmaEquilibrium`: a prebuilt `DirectRunInput`/`InverseRunInput` (rerun), an analytic `*Config` or
IMAS `dd`, or `nothing` for file-based equilibria.

Each section present runs its stage through the public API, exactly as a script would, and saves
the result into the one `[Run] output_file`; a deck without `[ForceFreeStates]` stops after the
equilibrium and writes nothing. The raw forcing file contents are captured in
`Input/RawInputs/ForcingTerms/`, and `preloaded_coil_sets` lets the rerun path inject the coil
geometry stored in `Input/RawInputs/Coils/`.

`write_output=false` skips every HDF5 write (the output file is never created or touched) and
returns the same named tuple, for surrogate campaigns that only consume the results in memory.

`equil` reuses an already-built equilibrium instead of constructing one; its stage is recorded
with `0.0` s. `local_stability` is reused only when the force-free-states solve kept that exact
equilibrium object (`ffs.equil === equil`) and the supplied problem and algorithm still match the
deck (`problem.equil === equil`, `theta_k`, `alpha_boundary_scan`, and `Ballooning` settings);
otherwise it is recomputed on `ffs.equil`. A deck without `[LocalStability]`, or without
`[ForceFreeStates]`, returns `local_stability = nothing` so no stale result leaks into the tuple
or the output file.

An auto-grid equilibrium records the refinement it was formed for; [`refine_equilibrium`](@ref)
pre-refines it once for a wider mode range (e.g. `refine_equilibrium(pass1, 1:3)`), after which
solves over covered modes reuse that same object and a matching supplied `local_stability`.

Returns `(; equil, local_stability, ffs, match, resp, pe, kinetic, error_fields, tearing)`, each
`nothing` when its section is absent. `equil` is the equilibrium the stages used (the solve's, on
the two-pass grid), `ffs` the result the later stages read (the matched one when the deck has
`[Match]`), and `match` its `MatchResult`.
"""
# True when HDF5 output or any downstream stage requires full `ForceFreeStatesResult` solution
# profiles, outer basis, or retained matrix splines.
function _deck_requires_ffs_state(deck, write_output::Bool)::Bool
    return write_output ||
        deck.match !== nothing ||
        deck.perturbed_equilibrium !== nothing ||
        deck.kinetic_forces !== nothing ||
        deck.error_fields !== nothing ||
        deck.tearing !== nothing
end

# Publish a closed sibling file in one rename. Never unlink the destination or fall back to copying.
function _publish_file(staged::AbstractString, destination::AbstractString)
    @static if VERSION >= v"1.12"
        Base.rename(staged, destination)
    else
        # Julia 1.11's rename helper falls back to copy on error.
        err = ccall(:jl_fs_rename, Int32, (Cstring, Cstring), staged, destination)
        err < 0 && Base.uv_error("rename($(repr(staged)), $(repr(destination)))", err)
    end
    return nothing
end

"""
    main_from_inputs(inputs, eq_config, additional_input, path, git_version; kwargs...)

Execute the parsed GPEC pipeline stages and return a named tuple of stage results.
When `write_output=true` and a force-balance solve runs, all HDF5 outputs are staged into a
sibling temporary file (`<output_file>.tmp.<pid>.<ns>`) and atomically renamed into
`output_file` only after every enabled stage succeeds; if an exception is thrown partway
through, the temporary file is removed and any pre-existing `output_file` is left untouched
(callers should check the exception/exit status rather than file existence alone).
"""
function main_from_inputs(
    inputs::Dict{String,Any},
    eq_config::Equilibrium.EquilibriumConfig,
    additional_input,
    path::String,
    git_version::String;
    preloaded_coil_sets::Union{Nothing,Vector{ForcingTerms.CoilSet}}=nothing,
    write_output::Bool=true,
    equil::Union{Nothing,Equilibrium.PlasmaEquilibrium}=nothing,
    local_stability::Union{Nothing,LocalStability.LocalStabilityResult}=nothing,
    _store_solution::Bool=true,
    _retain_mats::Bool=true
)
    total_start = time()
    # Per-stage wall-clock seconds, written to Info/Runtimes at the end of the run.
    runtimes = Vector{Pair{String,Float64}}()
    deck = parse_deck(inputs, path)
    (; output_file, verbose) = deck.run
    if write_output && deck.force_balance !== nothing && isdir(output_file)
        throw(ArgumentError("[Run] output_file must name a file, got directory $(repr(output_file))"))
    end
    ffs = match = resp = pe = kinetic = error_fields = tearing = nothing

    # A caller may hand in a built equilibrium (a fixed-grid campaign); its stage costs nothing here.
    supplied_equil = equil
    equil = if supplied_equil === nothing
        _timed_stage(runtimes, "equilibrium", "Equilibrium") do
            Equilibrium.PlasmaEquilibrium(eq_config, additional_input)
        end
    else
        push!(runtimes, "equilibrium" => 0.0)
        supplied_equil
    end
    # The KineticForces stage needs the NTV view; stop before any solve rather than after the perturbed equilibrium.
    deck.kinetic_forces !== nothing && equil.kinetic !== nothing && !Equilibrium.has_ntv_fields(equil.kinetic) &&
        error("[KineticForces] needs n_e, T_i, T_e and omega_E in the kinetic profiles; the kinetic file lacks at least one")

    h5_target = nothing
    tmp_output_file = nothing
    total_dt = 0.0
    try
        if deck.force_balance !== nothing
            needs_ffs_state = _deck_requires_ffs_state(deck, write_output)
            eff_store_solution = _store_solution || needs_ffs_state
            eff_retain_mats = _retain_mats || needs_ffs_state
            ffs = _timed_stage(runtimes, "force_free_states", "Force-Free States") do
                solve(ForceBalanceProblem(equil; deck.force_balance.keywords...), deck.force_balance.algorithm;
                    verbose, _store_solution=eff_store_solution, _retain_mats=eff_retain_mats)
            end
            # Every later stage, local stability included, sees the equilibrium the solve formed (re-formed on the two-pass grid).
            # A supplied local stability is only valid if it was solved on this exact equilibrium with this deck's settings.
            kept_equil = ffs.equil === equil
            equil = ffs.equil
            if deck.local_stability !== nothing
                expected_ls_prob = LocalStabilityProblem(equil; deck.local_stability.problem...)
                reuse_local_stability = local_stability !== nothing && kept_equil &&
                    local_stability.problem.equil === equil &&
                    isequal(local_stability.problem.theta_k, expected_ls_prob.theta_k) &&
                    local_stability.problem.alpha_boundary_scan == expected_ls_prob.alpha_boundary_scan &&
                    isequal(local_stability.algorithm, deck.local_stability.algorithm)
                if reuse_local_stability
                    push!(runtimes, "local_stability" => 0.0)
                else
                    local_stability = _timed_stage(runtimes, "local_stability", "Local Stability") do
                        solve(expected_ls_prob, deck.local_stability.algorithm; verbose)
                    end
                end
            else
                local_stability = nothing
            end
            if deck.match !== nothing
                ffs = _timed_stage(runtimes, "match", "Match") do
                    solve(MatchProblem(ffs; deck.match.problem...), deck.match.model)
                end
                match = ffs.match
            end
            if write_output
                # Stage all stages into one open sibling HDF5 handle and publish atomically on completion.
                tmp_output_file = "$(output_file).tmp.$(getpid()).$(time_ns())"
                h5_target = h5open(tmp_output_file, "w")
                save_to_hdf5(h5_target, ffs; git_version, local_stability)
            end
        else
            # No solve means no valid local-stability result for this deck; never leak a supplied one.
            local_stability = nothing
        end

        if deck.perturbed_equilibrium !== nothing
            pe = _timed_stage(runtimes, "perturbed_equilibrium", "Perturbed Equilibrium") do
                # A replay from stored coil geometry skips the source checks: the geometry files they read may be gone.
                rmp = preloaded_coil_sets === nothing ? RMPField(deck.forcing) : ForcingTerms.RMPSource(deck.forcing, 1)
                perturbed_equilibrium(plasma_response(ffs; verbose, deck.perturbed_equilibrium.response...), rmp;
                    coil_sets=preloaded_coil_sets, verbose, deck.perturbed_equilibrium.drive...)
            end
            resp = pe.response
            h5_target !== nothing && save_to_hdf5(h5_target, pe)
        end

        # Without [PerturbedEquilibrium], [KineticForces] only sets the kinetic source of the force-free-states solve.
        if deck.kinetic_forces !== nothing && pe !== nothing
            kinetic = _timed_stage(runtimes, "kinetic_forces", "KineticForces") do
                kinetic_torque(pe, deck.kinetic_forces; verbose)
            end
            h5_target !== nothing && save_to_hdf5(h5_target, kinetic)
        end

        if deck.error_fields !== nothing
            ef = deck.error_fields
            error_fields = _timed_stage(runtimes, "error_fields", "ErrorFields") do
                scenario = ef.scenario === nothing ? nothing : ErrorFields.ScenarioParameters(equil; ef.scenario...)
                ErrorFields.error_fields(resp, pe.coil_sets, ForcingTerms.CoilConfig(deck.forcing); ef.ctrl, ef.tolerances, ef.monte_carlo,
                    scenario, ef.risk, ef.ntv, kinetic=something(deck.kinetic_forces, KineticForcesControl()), pe.regularization_width, verbose)
            end
            h5_target !== nothing && save_to_hdf5(h5_target, error_fields)
        end

        if deck.tearing !== nothing
            tearing = _timed_stage(runtimes, "tearing", "Tearing") do
                solve(TearingProblem(ffs; deck.tearing.problem...), deck.tearing.model; config=deck.tearing.config)
            end
            h5_target !== nothing && save_to_hdf5(h5_target, tearing)
        end

        total_dt = time() - total_start
        push!(runtimes, "total" => total_dt)
        if h5_target !== nothing
            Utilities.preserve_input_option_presence!(h5_target, inputs)
            _write_runtimes!(h5_target, runtimes)
            close(h5_target)
            h5_target = nothing
            _publish_file(tmp_output_file, output_file)
            tmp_output_file = nothing
            @info "Results written to $output_file"
        end
    catch
        if h5_target !== nothing
            try
                isopen(h5_target) && close(h5_target)
            catch
            end
        end
        if tmp_output_file !== nothing
            try
                rm(tmp_output_file; force=true)
            catch
            end
        end
        rethrow()
    end
    @info "\n$_BANNER\n  GPEC completed successfully in $(@sprintf("%.3f", total_dt)) s\n$_BANNER"

    return (; equil, local_stability, ffs, match, resp, pe, kinetic, error_fields, tearing)
end

"""
    _timed_stage(f, runtimes, key, label) -> f()

Run the pipeline stage `f` under a `label` section banner, log its wall-clock time and record
it in `runtimes` as `key => seconds` for the `Info/Runtimes` record.
"""
function _timed_stage(f, runtimes::Vector{Pair{String,Float64}}, key::String, label::String)
    @info "\n  $label\n$_SECTION"
    start = time()
    out = f()
    dt = time() - start
    push!(runtimes, key => dt)
    @info "$label completed in $(@sprintf("%.3f", dt)) s"
    return out
end

"""
    _write_runtimes!(target, runtimes)

Write the `stage => seconds` pairs of `runtimes` into `Info/Runtimes/` of an open HDF5 handle or an
existing `gpec.h5` path. The timings are informational, never a regression quantity. Call the path
method only when this run produced the file: the `isfile` guard alone would also stamp a stale
`gpec.h5`.
"""
function _write_runtimes!(out_h5::Union{HDF5.File,HDF5.Group}, runtimes)
    haskey(out_h5, "Info/Runtimes") && HDF5.delete_object(out_h5, "Info/Runtimes")
    for (stage, dt) in runtimes
        out_h5["Info/Runtimes/$stage"] = dt
    end
    Utilities.HDF5Annotations.annotate!(out_h5, Utilities.RUNTIME_H5_ANNOTATIONS)
    return nothing
end

function _write_runtimes!(h5_path::AbstractString, runtimes)
    isfile(h5_path) || return nothing
    h5open(h5_path, "r+") do out_h5
        _write_runtimes!(out_h5, runtimes)
    end
    return nothing
end

"""
    write_imas(dd, result)

Write one `dd.mhd_linear` `toroidal_mode` entry per toroidal mode number, with the least-stable
(minimum real part) free-boundary `energy_perturbed` of that n. `result` is the named tuple `main` returns.
"""
function write_imas(dd, result)
    ffs = result.ffs
    if ffs.free_boundary === nothing
        @warn "Skipping IMAS mhd_linear write: the $(ffs.integrator) run produced no free-boundary energies. " *
              "Set vac_flag=true in [ForceFreeStates]."
        return
    end
    free_energies = ffs.free_boundary

    # Top-level metadata
    dd.mhd_linear.code.name = "GPEC"
    dd.mhd_linear.ideal_flag = 1

    # Time slice at the current global_time; wipe=false reuses an existing one or appends.
    ts = resize!(dd.mhd_linear.time_slice; wipe=false)

    # n_tor_idx[i] (0-based) is the n-block of eigenvalue i.
    resize!(ts.toroidal_mode, ffs.npert)
    for j in 0:(ffs.npert-1)
        n_indices = findall(==(j), free_energies.n_tor_idx) # indices of eigenvalues in the j-th n-block
        mode = ts.toroidal_mode[j+1]
        mode.n_tor = ffs.nlow + j
        mode.energy_perturbed = minimum(real.(free_energies.et[n_indices])) # least-stable energy for this n-toroidal mode
    end

    return dd
end

export main, write_imas
export solve, plasma_response, perturbed_equilibrium, kinetic_torque, error_fields
export KineticProfileData, IonSpecies, attach_kinetic_profiles!
export PlasmaEquilibrium, ForceBalanceProblem, Forward, Riccati, Galerkin, TestKineticMatrices, KineticMatrices, kinetic_matrices, ForceFreeStatesResult, RMPField, PlasmaResponse
export refine_equilibrium
export MatchProblem, TearingProblem, TearingConfig, TearingResult, GGJModel, CCCModel, SLAYERModel
export LocalStabilityProblem, Ballooning, LocalStabilityResult
export KineticForcesControl, KineticForcesResult, ErrorFieldsResult
export available_plots
export BatchTask, BatchTaskResult, run_batch

include("Precompile.jl")

end # module GeneralizedPerturbedEquilibrium
