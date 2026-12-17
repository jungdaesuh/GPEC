# Recheck immutable records independently of the production driver.
using HDF5, TOML, SHA
hashfile(path) = open(io -> bytes2hex(sha256(io)), path)
const archive = ARGS[1]
const cases_dir = ARGS[2]
const outfile = ARGS[3]
const comparator_path = joinpath(archive, "parity_h5_diff.jl")
(hashfile(comparator_path) == "682b2bf985f670cc2b7ac3f2ade779dd6f9b97b729e114dafa6b9ac72bcc1294") || error("unexpected comparator digest")
include(abspath(comparator_path))

function inventory(file)
    h5open(file, "r") do h
        paths = String[]
        walk_h5(h, "", String[], paths)
        rows = map(paths) do name
            ds = h[name]
            (; name, shape=collect(size(ds)), units=string(get(attrs(ds), "units", "")),
                axes=_read_dim_labels(ds), family=string(classify_path(name)), matched_nan=allow_matched_nan_for(name))
        end
        return rows
    end
end

function audit()
    cases = readlines(joinpath(cases_dir, "cases.txt"))
    records = TOML.parsefile(joinpath(cases_dir, "comparison.toml"))
    (length(cases) == length(unique(cases)) == 13 && Set(cases) == Set(keys(records))) || error("expected exactly 13 distinct case records")
    # Canonical commitment to the original 13 names, input files and reference files.
    frozen = join((name * " " * records[name]["input"] * " " * records[name]["base"] * "\n" for name in sort(cases)))
    bytes2hex(sha256(frozen)) == "dc72bb1c85625addb4cfd63c6a77071d146ee6c92d0c933851c3807993aa63be" || error("unexpected frozen cases, decks or reference hashes")
    (!ispath(outfile)) || error("refusing to overwrite inventory")
    counts = zeros(Int, 2)
    report = Dict{String,Any}()
    for name in cases
        entry = records[name]
        original = joinpath(archive, "lockdown_bench", "base_2c8f84312_h5", name, "gpec.h5")
        current = joinpath(cases_dir, name, "gpec.h5")
        input = joinpath(cases_dir, name, "gpec.toml")
        (hashfile(original) == entry["base"] && hashfile(current) == entry["current"] && hashfile(input) == entry["input"]) ||
            error("reference, candidate or input hash mismatch for $name")
        fields = inventory(current)
        reference = inventory(original)
        (getproperty.(fields, :name) == getproperty.(reference, :name)) || error("different dataset paths for $name")
        deltas = Dict{String,Any}()
        for (ref, seen) in zip(reference, fields)
            if ref != seen
                println(name, " schema difference ", ref, " => ", seen)
                deltas[ref.name] = Dict(string(k) => v for (k, v) in pairs(ref))
            end
        end
        for level in (1, 2)
            known = entry["level_$level"]
            actual = compare_h5_files(original, current; contract=level)
            (known["datasets"] == actual.n_datasets && known["pass"] == actual.ok) || error("comparison count or status mismatch for $name at level $level")
            (sort([(f["path"], f["reason"]) for f in known["failures"]]) == sort([(f.path, f.reason) for f in actual.failures])) ||
                error("different failures for $name at level $level")
            expected = Set(field.name for field in fields if field.family != "volatile")
            Set(keys(actual.details)) == expected || error("unaccounted dataset for $name at level $level")
            counts[level] += actual.n_datasets
            println(name, " level ", level, " evaluated ", actual.n_datasets, " failures ", actual.n_failures)
        end
        report[name] = Dict("entry" => entry, "different_reference_fields" => deltas, "fields" => [Dict(string(k) => v for (k, v) in pairs(field)) for field in fields])
    end
    (counts == [2702, 2702]) || error("expected 2702 comparisons per level")
    open(io -> TOML.print(io, report; sorted=true), outfile, "w")
end
audit()
