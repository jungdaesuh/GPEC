# Use the original, hash-verified comparator and a trusted production gpec.h5.
using Test, SHA, HDF5

const comparator = ARGS[1]
const original = ARGS[2]
(bytes2hex(sha256(read(comparator))) == "682b2bf985f670cc2b7ac3f2ade779dd6f9b97b729e114dafa6b9ac72bcc1294") || error("unexpected comparator digest")
include(abspath(comparator))

@testset "historical comparison decisions" begin
    run_self_test_part_a()
    @test allow_matched_nan_for("Tearing/Roots/Q_root")
    @test !allow_matched_nan_for("SingularSurfaces/Kinetic/rational_psi")
    for xs in ([NaN, 1.0], [1.0, NaN], [NaN, Inf]), permit in (true, false)
        result = safe_array_l2_check([NaN, 1.0], xs; atol=0.0, rtol=0.0, allow_matched_nan=permit)
        @test result.ok == (permit && isequal(xs, [NaN, 1.0]))
    end
    for x in (prevfloat(0.125), 0.125, nextfloat(0.125))
        @test safe_scalar_check(0.0, x; atol=0.125, rtol=0.0).ok == (x <= 1 // 8)
    end
    path = "ForceFreeStates/FreeBoundaryStability/eigenmode_energies"
    for contract in (1, 2)
        baseline = compare_h5_files(original, original; contract)
        @test baseline.ok && baseline.n_datasets > 0
        for change in (:ulp, :large, :shape, :missing)
            mktempdir() do dir
                file = joinpath(dir, "mutant.h5")
                cp(original, file)
                chmod(file, 0o600)
                h5open(file, "r+") do h
                    a = read(h[path])
                    @test isfinite(first(a))
                    if change in (:ulp, :large)
                        a[1] = change == :ulp ? complex(reinterpret(Float64, reinterpret(UInt64, real(a[1])) ⊻ UInt64(1)), imag(a[1])) : a[1] + max(1.0, abs(a[1]))
                        h[path][:] = a
                    else
                        delete_object(h, path)
                        if change == :shape
                            h[path] = vcat(a, a)
                        end
                    end
                end
                result = compare_h5_files(original, file; contract)
                @test result.ok == (change == :ulp)
                if change != :ulp
                    if change == :shape
                        @test any(f -> f.path == path && f.reason == "size mismatch", result.failures)
                    elseif change == :missing
                        @test any(f -> f.path == "/datasets" && occursin("dataset tree mismatch", f.reason) && occursin(path, f.reason), result.failures)
                    else
                        @test any(f -> f.path == path && occursin("‖Δ‖", f.reason), result.failures)
                    end
                    println(contract, " ", change, " ", first(result.failures))
                end
            end
        end
    end
end

# The frozen comparator masks NaNs at the complex-element level. Require
# both components explicitly for this sentinel, independently of its result.
missing_q(q) = isnan(real(q)) && isnan(imag(q))
function check_missing_root(file)
    h5open(file, "r") do h
        g = h["Tearing/Roots"]
        @test attrs(g)["frequency_frame"] == "lab"
        @test read(h["Tearing/PerSurface/m"])[4] == 5
        @test read(h["Tearing/PerSurface/n"])[4] == 1
        q = read(g["Q_root"])[4]
        @test missing_q(q)
        @test read(g["omega"])[4] == read(g["gamma"])[4] == 0
        @test read(g["no_root"])[4] == 1
    end
end

@testset "5/1 missing-root persistence" begin
    layer = joinpath(dirname(dirname(original)), "DIIID-like_SLAYER_example", "gpec.h5")
    check_missing_root(layer)
    @test !missing_q(complex(NaN, 0.0))
    @test !missing_q(complex(0.0, NaN))
    mktempdir() do dir
        file = joinpath(dir, "flag.h5")
        cp(layer, file)
        chmod(file, 0o600)
        h5open(file, "r+") do h
            ds = h["Tearing/Roots/no_root"]
            ds[4] = 0
        end
        for contract in (1, 2)
            @test compare_h5_files(layer, layer; contract).ok
            failed = compare_h5_files(layer, file; contract)
            @test any(f -> f.path == "Tearing/Roots/no_root", failed.failures)
        end
    end
end
