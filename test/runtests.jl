module GPECTests

# Test orchestration needs little optimization; imported package kernels retain their defaults.
Base.Experimental.@optlevel 0

using Test
using Pkg
using GeneralizedPerturbedEquilibrium.Vacuum
using GeneralizedPerturbedEquilibrium.Equilibrium
using GeneralizedPerturbedEquilibrium.ForceFreeStates
using GeneralizedPerturbedEquilibrium.LocalStability
using GeneralizedPerturbedEquilibrium.ForcingTerms
using GeneralizedPerturbedEquilibrium.PerturbedEquilibrium
using GeneralizedPerturbedEquilibrium.Utilities
using FastInterpolations
using LinearAlgebra

# Activate the project environment one level up
Pkg.activate(joinpath(@__DIR__, ".."))
using GeneralizedPerturbedEquilibrium

function run_test_file(testfile)
    @info "Running test file" testfile
    measurement = @timed include(testfile)
    @info "Completed test file" testfile elapsed_seconds = measurement.time compile_seconds = measurement.compile_time recompile_seconds = measurement.recompile_time
    return nothing
end

include("suites.jl")

# Fail if a new test file is omitted or accidentally assigned to multiple groups.
registered = first.(TEST_SUITES)
discovered = filter(f -> startswith(f, "runtests_") && endswith(f, ".jl"), readdir(@__DIR__))
length(unique(registered)) == length(registered) || error("Duplicate test file in suites.jl")
Set(registered) == Set(discovered) || error("Update test/suites.jl to cover every runtests_*.jl file")

group = get(ENV, "GPEC_TEST_GROUP", "")
isempty(group) || group in last.(TEST_SUITES) || error("Unknown GPEC_TEST_GROUP: $group")
selected = isempty(ARGS) ? [file for (file, suite) in TEST_SUITES if isempty(group) || suite == group] : ARGS
# The plots group draws with CairoMakie, which is not a dependency: a full run without it skips the group and says so,
# while naming the group or one of its files still fails.
if isempty(ARGS) && isempty(group) && Base.find_package("CairoMakie") === nothing
    plot_files = [file for (file, suite) in TEST_SUITES if suite == "plots"]
    @warn "Skipping the plots test group: CairoMakie is not installed. Add it to the default environment to run these files." plot_files
    setdiff!(selected, plot_files)
end
# IMASdd and DelaunayTriangulation are optional extensions (provided automatically under Pkg.test()).
# Direct `julia --project=. test/runtests.jl` runs skip only those test files when absent from LOAD_PATH,
# while `runtests_extensions.jl` always runs to verify unloaded-package behavior.
if isempty(ARGS) && isempty(group) && Base.find_package("IMASdd") === nothing
    imas_files = ["runtests_imas.jl"]
    @warn "Skipping IMAS extension tests: IMASdd is not installed. Run via Pkg.test() or add IMASdd to your default environment." imas_files
    setdiff!(selected, imas_files)
end
if isempty(ARGS) && isempty(group) && Base.find_package("DelaunayTriangulation") === nothing
    amr_files = ["runtests_slayer_runner.jl", "runtests_dispersion_amr.jl", "runtests_solve_api.jl",
        "runtests_dispersion_ggj.jl", "runtests_dispersion_winding.jl"]
    @warn "Skipping AMR triangulation extension tests: DelaunayTriangulation is not installed. Run via Pkg.test() or add DelaunayTriangulation to your default environment." amr_files
    setdiff!(selected, amr_files)
end
for testfile in selected
    run_test_file(testfile)
end

end
