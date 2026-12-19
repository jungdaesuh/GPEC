using HDF5
import TOML

"""
    save_to_hdf5(target, result; kwargs...)

Save a computed result to an HDF5 path, open file, or group. Each producing module
implements the method for its result type and an open `HDF5.File` or `HDF5.Group`.
The path method opens or creates the file, preserves existing contents, and closes
its handle after saving. An open target remains owned by the caller.
"""
function save_to_hdf5 end

function save_to_hdf5(path::AbstractString, result; kwargs...)
    return h5open(path, "cw") do target
        save_to_hdf5(target, result; kwargs...)
    end
end

"""
    deck_sections(result) -> Dict{String,Any}

The deck sections stating the inputs `result` was computed from, so a saved run records a deck that reproduces it.
The methods live with the deck translation of the top module, the inverse of its section parser.
"""
function deck_sections end

"""
    record_inputs!(target, result)

Merge the deck sections of `result` into the run record `Input/gpec_toml_raw` of `target`, replacing any section of
the same name, so every saved result adds the deck it was computed from.
"""
function record_inputs!(target::Union{HDF5.File,HDF5.Group}, result)
    path = "Input/gpec_toml_raw"
    sections = deck_sections(result)
    exists = haskey(target, path)
    # Nothing to add and nothing to create: leave the record untouched.
    isempty(sections) && exists && return nothing
    deck = exists ? TOML.parse(read(target[path])) : Dict{String,Any}()
    # Every section already recorded identically: skip the delete and rewrite.
    exists && all(p -> haskey(deck, first(p)) && isequal(deck[first(p)], last(p)), sections) && return nothing
    merge!(deck, sections)
    exists && HDF5.delete_object(target, path)
    target[path] = sprint(TOML.print, deck)
    return nothing
end

# Opt-in backward-compatible controls omitted from recorded decks when implicit and at default.
# Feature modules register `(section, key, default)` entries here.
const _OPT_IN_INPUT_OPTIONS = (
    ("Ballooning", "fast_alpha_scan", false),
    ("Ballooning", "fast_eval", false),
    ("Forward", "decouple_toroidal_modes", false),
    ("Forward", "ode_solver", "vern9"),
    ("KineticForces", "fuse_passing_energy", false)
)

"""
    preserve_input_option_presence!(target, inputs; options=_OPT_IN_INPUT_OPTIONS)

Keep implicit defaults of backward-compatible opt-in controls absent from a deck run's final record.
Explicit controls and computed nondefaults remain recorded; `inputs` stays owned by the caller.
Call after all result sections have been written. Script-only saves retain their complete controls.
"""
function preserve_input_option_presence!(target::Union{HDF5.File,HDF5.Group}, inputs::AbstractDict; options=_OPT_IN_INPUT_OPTIONS)
    isempty(options) && return nothing
    path = "Input/gpec_toml_raw"
    deck = TOML.parse(read(target[path]))
    changed = false
    for (section, key, default) in options
        haskey(deck, section) || continue
        original = get(inputs, section, nothing)
        original isa AbstractDict && haskey(original, key) && continue
        table = deck[section]
        if haskey(table, key) && isequal(table[key], default)
            delete!(table, key)
            changed = true
        end
    end
    if changed
        HDF5.delete_object(target, path)
        target[path] = sprint(TOML.print, deck)
    end
    return nothing
end
