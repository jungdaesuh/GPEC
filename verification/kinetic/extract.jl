using GeneralizedPerturbedEquilibrium, Test, Logging, Serialization, LinearAlgebra
const G = GeneralizedPerturbedEquilibrium
const K = G.KineticForces
const S = G.InnerLayer.SLAYER
const T = G.Tearing
historical = length(ARGS) == 3 && ARGS[3] == "historical"
if !historical
    K.reset_caches!()
end
function getresult(n)
    with_logger(NullLogger()) do
        path = joinpath(ARGS[1], n)
        if historical
            ispath(joinpath(path, "gpec.h5")) && error("historical main requires a fresh case directory")
            return G.main([path])
        end
        G.main([path]; write_output=false)
    end
end
println("runtime ", VERSION, " ", pathof(G), " ", Threads.nthreads(), " ", BLAS.get_num_threads())
flush(stdout)
r = getresult("TJ_kinetic_calculated_example")
f = r.ffs
if !historical
    @test K._BOUNCE_SCRATCH_HITS[] > 0
    @test K._TSPL_4CH_HITS[] > 0
    println("activation ", K._BOUNCE_SCRATCH_HITS[], " ", K._TSPL_4CH_HITS[])
end
@show f.mpert f.mlow f.nlow f.kinetic.kinsing[1].psifac
@test f.npert == 1 && f.mpert == 32 && length(f.kinetic.kinsing) == 1
s = f.mats.kinetic
qs = f.equil.profiles.q_spline
spls = (qs, s.F0_spline, s.P_spline, s.P_spline_adj, s.R1_spline)
pl = map(spls) do x
    @test size(x.y) == size(x.z)
    @test all(diff(collect(x.cache.x)) .> 0)
    (collect(x.cache.x), copy(x.y), copy(x.z), x(0.9550109949029135))
end
serialize(joinpath(ARGS[2], "peak.bin"), (; pl, mlow=f.mlow, n=f.nlow, m=f.mpert, peak=f.kinetic.kinsing[1].psifac))
flush(stdout)
historical && exit(0)
t = getresult("DIIID-like_SLAYER_example").tearing
k = 4
@test (t.params[k].m, t.params[k].n) == (5, 1)
sc = T._build_surface_coupling(t.model, t.params[k], t.dp_matrix[k, k], 0.0)
println(sc)
@show t.per_surface_extraction[k].warning_flags
p = sc.params
g = -im * (complex(-1.022315329199046, -0.28948151756256324) + sc.q_shift)
@show S._riccati_f_initial(p, g)
fields = (:D_norm, :P_perp, :P_tor, :iota_e, :Q_e, :Q_i)
vals = NamedTuple{fields}(map(i -> getproperty(p, i), fields))
serialize(joinpath(ARGS[2], "layer.bin"), (; vals, sc.dp_diag, sc.scale, sc.dc, sc.q_shift))
