using TOML
using HDF5

@testset "recorded opt-in input presence" begin
    GPEC = GeneralizedPerturbedEquilibrium
    options = (("Synthetic", "flag_a", false, true), ("Synthetic", "mode", "default", "alt"))
    option_specs = Tuple((s, k, d) for (s, k, d, _) in options)
    mktempdir() do dir
        for explicit in (false, true), nondefault in (false, true), section_present in (false, true)
            inputs = Dict{String,Any}()
            written = Dict{String,Any}()
            for (section, key, default, alternative) in options
                table = get!(written, section, Dict{String,Any}("unrelated" => 0.125))
                table[key] = nondefault ? alternative : default
                if explicit || section_present
                    original = get!(inputs, section, Dict{String,Any}("unrelated" => 0.125))
                    explicit && (original[key] = table[key])
                end
            end
            before = deepcopy(inputs)
            h5open(joinpath(dir, "record.h5"), "w") do file
                file["Input/gpec_toml_raw"] = sprint(TOML.print, written)
                GPEC.Utilities.preserve_input_option_presence!(file, inputs; options=option_specs)
                actual = TOML.parse(read(file["Input/gpec_toml_raw"]))
                expected = deepcopy(written)
                if !explicit && !nondefault
                    for (section, key, _, _) in options
                        delete!(expected[section], key)
                    end
                end
                @test actual == expected
                raw = read(file["Input/gpec_toml_raw"])
                GPEC.Utilities.preserve_input_option_presence!(file, inputs; options=option_specs)
                @test read(file["Input/gpec_toml_raw"]) == raw
            end
            @test inputs == before
        end

        # Default empty option table and missing sections leave the record untouched.
        h5open(joinpath(dir, "noop.h5"), "w") do file
            initial = Dict{String,Any}("Other" => Dict{String,Any}("x" => 1))
            file["Input/gpec_toml_raw"] = sprint(TOML.print, initial)
            raw = read(file["Input/gpec_toml_raw"])
            GPEC.Utilities.preserve_input_option_presence!(file, Dict{String,Any}())
            @test read(file["Input/gpec_toml_raw"]) == raw
            GPEC.Utilities.preserve_input_option_presence!(file, Dict{String,Any}(); options=option_specs)
            @test read(file["Input/gpec_toml_raw"]) == raw
        end

        # Registered opt-in Ballooning and Forward control defaults are stripped only when implicit and at default.
        for explicit in (false, true), nondefault in (false, true)
            inputs = Dict{String,Any}()
            written = Dict{String,Any}(
                "Ballooning" => Dict{String,Any}("unrelated" => 0.125, "fast_alpha_scan" => nondefault, "fast_eval" => nondefault),
                "Forward" => Dict{String,Any}(
                    "unrelated" => 0.125,
                    "decouple_toroidal_modes" => nondefault,
                    "ode_solver" => nondefault ? "vern8" : "vern9"
                )
            )
            if explicit
                inputs["Ballooning"] = Dict{String,Any}("fast_alpha_scan" => nondefault, "fast_eval" => nondefault)
                inputs["Forward"] = Dict{String,Any}(
                    "decouple_toroidal_modes" => nondefault,
                    "ode_solver" => nondefault ? "vern8" : "vern9"
                )
            end
            h5open(joinpath(dir, "opt_$(explicit)_$(nondefault).h5"), "w") do file
                file["Input/gpec_toml_raw"] = sprint(TOML.print, written)
                GPEC.Utilities.preserve_input_option_presence!(file, inputs)
                actual = TOML.parse(read(file["Input/gpec_toml_raw"]))
                expected = deepcopy(written)
                if !explicit && !nondefault
                    delete!(expected["Ballooning"], "fast_alpha_scan")
                    delete!(expected["Ballooning"], "fast_eval")
                    delete!(expected["Forward"], "decouple_toroidal_modes")
                    delete!(expected["Forward"], "ode_solver")
                end
                @test actual == expected
            end
        end
    end
    @test !GPEC.Ballooning().fast_alpha_scan
    @test !GPEC.Ballooning().fast_eval
    @test GPEC.Forward().ode_solver == :vern9
    @test !GPEC.Forward().decouple_toroidal_modes
    @test ("KineticForces", "fuse_passing_energy", false) in GPEC.Utilities._OPT_IN_INPUT_OPTIONS
    @test !GPEC.KineticForces.KineticForcesControl().fuse_passing_energy
    mktempdir() do dir
        written = Dict{String,Any}("KineticForces" => Dict{String,Any}("fuse_passing_energy" => false, "unrelated" => 0.125))
        h5open(joinpath(dir, "kf_optin.h5"), "w") do file
            file["Input/gpec_toml_raw"] = sprint(TOML.print, written)
            GPEC.Utilities.preserve_input_option_presence!(file, Dict{String,Any}("KineticForces" => Dict{String,Any}()))
            actual = TOML.parse(read(file["Input/gpec_toml_raw"]))
            @test !haskey(actual["KineticForces"], "fuse_passing_energy")
        end
    end
end

# Structural equality, NaN-aware, through dictionaries, arrays and the fields of structs.
deck_same(a, b) = isequal(a, b)
deck_same(a::AbstractDict, b::AbstractDict) = keys(a) == keys(b) && all(deck_same(a[k], b[k]) for k in keys(a))
deck_same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(deck_same(x, y) for (x, y) in zip(a, b))
deck_same(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(deck_same(a[k], b[k]) for k in keys(a))
function deck_same(a::T, b::T) where {T}
    isstructtype(T) && !(a isa Number || a isa AbstractString || a isa Symbol) || return isequal(a, b)
    return all(deck_same(getfield(a, f), getfield(b, f)) for f in fieldnames(T))
end

# The deck a run records is the inverse of the parser: parsing it gives back every problem, algorithm and control the
# original deck gave, for every example and test-fixture deck.
@testset "deck round trip" begin
    GPEC = GeneralizedPerturbedEquilibrium

    roots = (joinpath(@__DIR__, "..", "examples"), joinpath(@__DIR__, "test_data"))
    decks = [dir for root in roots for dir in readdir(root; join=true) if isfile(joinpath(dir, "gpec.toml"))]
    @test length(decks) >= 20
    for dir in decks
        @testset "$(basename(dir))" begin
            inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
            deck = GPEC.parse_deck(inputs, dir)
            config, analytic = GPEC.equilibrium_config(inputs, dir), GPEC.analytic_config(inputs)
            recorded = GPEC.deck_inputs(deck, config, analytic)
            # The record is a deck: it prints as TOML and parses back to the same objects.
            again = TOML.parse(sprint(TOML.print, recorded))
            norun(d) = Base.structdiff(d, (; run=nothing))
            @test deck_same(norun(GPEC.parse_deck(again, dir)), norun(deck))
            @test GPEC.parse_deck(again, dir).run.verbose == deck.run.verbose
            @test deck_same(GPEC.equilibrium_config(again, dir), config)
            @test deck_same(GPEC.analytic_config(again), analytic)
            mktempdir() do tmp
                h5open(joinpath(tmp, "record.h5"), "w") do file
                    file["Input/gpec_toml_raw"] = sprint(TOML.print, again)
                    GPEC.Utilities.preserve_input_option_presence!(file, inputs)
                    again = TOML.parse(read(file["Input/gpec_toml_raw"]))
                end
            end
            @test deck_same(norun(GPEC.parse_deck(again, dir)), norun(deck))
            @test GPEC.parse_deck(again, dir).run.verbose == deck.run.verbose
            @test deck_same(GPEC.equilibrium_config(again, dir), config)
            @test deck_same(GPEC.analytic_config(again), analytic)
        end
    end
end

# A saved run records the deck that reproduces it: a deck run and a script run of the same workflow record the same
# deck, and either replays from its gpec.h5 alone, a forcing no deck states included.
@testset "runs record the deck that replays them" begin
    GPEC = GeneralizedPerturbedEquilibrium
    recorded(path) = h5open(f -> TOML.parse(read(f["Input/gpec_toml_raw"])), path)
    stages(deck, dir) = Base.structdiff(GPEC.parse_deck(deck, dir), (; run=nothing))
    mktempdir() do dir
        example = joinpath(@__DIR__, "..", "examples", "TJ_ideal_example")
        foreach(name -> cp(joinpath(example, name), joinpath(dir, name)), readdir(example))
        inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
        inputs["Run"]["verbose"] = false
        open(io -> TOML.print(io, inputs), joinpath(dir, "gpec.toml"), "w")
        deck_run = GPEC.main([dir])
        deck_h5 = joinpath(dir, "gpec.h5")
        @test !haskey(recorded(deck_h5)["Forward"], "ode_solver")
        @test !haskey(recorded(deck_h5)["Forward"], "decouple_toroidal_modes")
        @test !haskey(recorded(deck_h5)["Ballooning"], "fast_eval")
        @test !haskey(recorded(deck_h5)["Ballooning"], "fast_alpha_scan")
        # Replaying the recorded defaults reproduces the run.
        rerun = GPEC.main([deck_h5, "--output-dir", joinpath(dir, "rerun")])
        @test rerun.ffs.free_boundary.et == deck_run.ffs.free_boundary.et
        @test rerun.pe.forcing_b == deck_run.pe.forcing_b
        @test rerun.local_stability.D_I == deck_run.local_stability.D_I

        # The same workflow as a script records the same deck.
        deck = GPEC.parse_deck(inputs, dir)
        equil = PlasmaEquilibrium(GPEC.equilibrium_config(inputs, dir), GPEC.analytic_config(inputs))
        ffs = solve(ForceBalanceProblem(equil; deck.force_balance.keywords...), deck.force_balance.algorithm)
        ls = solve(LocalStabilityProblem(ffs.equil; deck.local_stability.problem...), deck.local_stability.algorithm)
        resp = plasma_response(ffs; deck.perturbed_equilibrium.response...)
        pe = perturbed_equilibrium(resp, RMPField(deck.forcing); deck.perturbed_equilibrium.drive...)
        script_h5 = joinpath(dir, "script.h5")
        foreach(r -> save_to_hdf5(script_h5, r), (ffs, ls, pe))
        @test deck_same(stages(recorded(script_h5), dir), stages(recorded(deck_h5), dir))
        energies(path) = h5open(f -> read(f["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"]), path)
        @test energies(script_h5) == energies(deck_h5)
        # Saving into a group of an open file leaves the caller's other contents in place.
        h5open(joinpath(dir, "group.h5"), "w") do file
            file["unrelated"] = 42
            save_to_hdf5(create_group(file, "run"), ffs)
            @test read(file["unrelated"]) == 42
            @test haskey(file, "run/Input/gpec_toml_raw")
        end

        # The script run replays from its gpec.h5 alone.
        replay = GPEC.main([script_h5, "--output-dir", joinpath(dir, "replay")])
        @test replay.ffs.free_boundary.et == ffs.free_boundary.et
        @test replay.pe.forcing_b == pe.forcing_b

        # A weighted field has no [ForcingTerms]: the replay drives the recorded control-surface modes.
        doubled = perturbed_equilibrium(resp, 2 * RMPField(deck.forcing); deck.perturbed_equilibrium.drive...)
        weighted_h5 = joinpath(dir, "weighted.h5")
        foreach(r -> save_to_hdf5(weighted_h5, r), (ffs, doubled))
        @test recorded(weighted_h5)["ForcingTerms"]["forcing_data_file"] == "Input/RawInputs/ForcingTerms"
        again = GPEC.main([weighted_h5, "--output-dir", joinpath(dir, "replay_weighted")])
        @test [m.amplitude for m in again.pe.forcing_modes] == [m.amplitude for m in doubled.forcing_modes]
        @test again.pe.forcing_b == doubled.forcing_b
    end
end
