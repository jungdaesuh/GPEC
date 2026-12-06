"""
Regenerate the pinned CI dependency sets in `ci/manifests/`.

Run once per Julia minor version that `.github/workflows/test.yaml` builds, from
anywhere:

    julia +1.11 ci/manifests/update.jl
    julia +1.12 ci/manifests/update.jl
    julia +1.13 ci/manifests/update.jl

Each run resolves `Project.toml` for the running Julia version and writes
`ci/manifests/Manifest-v<major>.<minor>.toml`, then refreshes
`ci/manifests/project.sha256` so CI can tell when a pin has fallen behind
`Project.toml`. Resolution happens in a temporary directory, so the developer's
own `Manifest.toml` is left untouched.
"""

using SHA
using Pkg
using TOML

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const PIN_DIR = joinpath(REPO_ROOT, "ci", "manifests")
const PROJECT = joinpath(REPO_ROOT, "Project.toml")

pin = joinpath(PIN_DIR, "Manifest-v$(VERSION.major).$(VERSION.minor).toml")
test_pin = joinpath(PIN_DIR, "Manifest-test-v$(VERSION.major).$(VERSION.minor).toml")

# Resolve a bare copy of Project.toml so the pin records a clean maximal resolve
# rather than whatever the working tree happens to be sitting on.
mktempdir() do dir
    cp(PROJECT, joinpath(dir, "Project.toml"))
    withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
        Pkg.activate(dir)
        Pkg.resolve()
        Pkg.instantiate()
    end
    cp(joinpath(dir, "Manifest.toml"), pin; force=true)
end

# Also pin the [targets].test extras (e.g. IMASdd, DelaunayTriangulation, OrdinaryDiffEqRosenbrock)
# seeded from the runtime manifest so CI test jobs reuse the precompiled runtime graph with zero live drift.
proj = TOML.parsefile(PROJECT)
test_extras = get(get(proj, "targets", Dict{String,Any}()), "test", String[])
extras_map = get(proj, "extras", Dict{String,Any}())
if !isempty(test_extras)
    mktempdir() do dir
        test_proj = deepcopy(proj)
        deps = get!(test_proj, "deps", Dict{String,Any}())
        weakdeps = get(test_proj, "weakdeps", Dict{String,Any}())
        exts = get(test_proj, "extensions", Dict{String,Any}())
        for pkg in test_extras
            if haskey(extras_map, pkg) && !haskey(deps, pkg)
                deps[pkg] = extras_map[pkg]
            end
            delete!(weakdeps, pkg)
            for (ext_name, triggers) in collect(exts)
                if triggers == pkg || (triggers isa AbstractVector && pkg in triggers)
                    delete!(exts, ext_name)
                end
            end
        end
        isempty(weakdeps) && delete!(test_proj, "weakdeps")
        isempty(exts) && delete!(test_proj, "extensions")
        open(joinpath(dir, "Project.toml"), "w") do io
            TOML.print(io, test_proj)
        end
        cp(pin, joinpath(dir, "Manifest.toml"))
        withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
            Pkg.activate(dir)
            Pkg.resolve()
            Pkg.instantiate()
        end
        cp(joinpath(dir, "Manifest.toml"), test_pin; force=true)
    end
end

write(joinpath(PIN_DIR, "project.sha256"), bytes2hex(open(sha256, PROJECT)) * "\n")

@info "Wrote $(relpath(pin, REPO_ROOT)) and $(relpath(test_pin, REPO_ROOT)) for Julia $VERSION"
