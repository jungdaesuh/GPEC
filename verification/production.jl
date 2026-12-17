using Test
include("multimode/replay.jl")
module CoilChecks
include("coils/offsets.jl")
end
module GeometryChecks
include("tearing/geometry.jl")
end

module PoolChecks
using Test, SHA, GeneralizedPerturbedEquilibrium
const K = GeneralizedPerturbedEquilibrium.KineticForces
const keysizes = Dict("A" => (16, 3, false), "B" => (24, 4, true))

# Worker steps are serialized at the pool lock. A failure discards a lease at the
# caller. This does not inject exceptions inside a solver or model concurrent reset.
function replay(line)
    K.reset_caches!()
    held = Dict{Int,Tuple{String,Int}}()
    objects = K.BounceScratch[]
    hits = 0
    for event in split(line)
        if event == "reset"
            K.reset_caches!()
            hits = 0
            continue
        end
        w, action, token = split(event, ",")
        worker, id = parse(Int, w), parse(Int, token)
        if haskey(keysizes, action)
            @test !haskey(held, worker)
            @test all(pair -> last(pair) != id, values(held))
            n, m, matrices = keysizes[action]
            obj = K._checkout_bounce_scratch!(n, m, matrices)
            @test length(obj.int_w) == n
            @test size(obj.pass_expm) == (matrices ? (m, n) : (0, 0))
            if id > length(objects)
                @test id == length(objects) + 1
                @test all(o -> o !== obj, objects)
                push!(objects, obj)
            else
                @test objects[id] === obj
                hits += 1
            end
            held[worker] = (action, id)
        else
            key, lease = pop!(held, worker)
            @test lease == id
            @test action in ("ok", "oversize", "fail")
            if action != "fail"
                obj = objects[id]
                action == "oversize" && resize!(obj.bpts_buf, 257)
                K._checkin_bounce_scratch!(keysizes[key]..., obj)
            end
        end
        @test K._BOUNCE_SCRATCH_HITS[] == hits
    end
end

# Pin the seeded traces including the two-worker forced failure, oversize,
# cache hit and live-lease reset. Never count a discarded generator example.
function validate_traces(lines)
    length(lines) == 201 || error("expected 201 traces")
    all(line -> !isempty(strip(line)), lines) || error("empty history")
    digest = bytes2hex(sha256(join(lines, "\n") * "\n"))
    digest == "ef789650ef83fbc82c5bf534e02dd3a8d2ade81d31d7f7a6cfb81fe6b74d5778" || error("unexpected trace corpus")
end

@testset "scratch leases across worker interleavings" begin
    lines = readlines(only(ARGS))
    @test_throws "empty history" validate_traces(fill("", 201))
    @test_throws "unexpected trace" validate_traces(fill("reset", 201))
    validate_traces(lines)
    try
        foreach(replay, lines)
        # Force overlapping leases on the actual tasks, including -t1 scheduling.
        K.reset_caches!()
        key = keysizes["A"]
        leases = [Threads.@spawn(K._checkout_bounce_scratch!(key...)) for _ in 1:2]
        a, b = fetch.(leases)
        @test a !== b
        K._checkin_bounce_scratch!(key..., a)
        K._checkin_bounce_scratch!(key..., b)
        @test length(K._BOUNCE_SCRATCH_POOL[key]) == 2
        # More leases than a real bucket can retain. Compare first and last kept.
        cap = max(8, 2 * Threads.nthreads())
        objects = [K._checkout_bounce_scratch!(key...) for _ in 1:cap+1]
        for obj in objects
            K._checkin_bounce_scratch!(key..., obj)
        end
        @test length(K._BOUNCE_SCRATCH_POOL[key]) == cap
        for obj in reverse(objects[1:cap])
            @test K._checkout_bounce_scratch!(key...) === obj
        end
    finally
        K.reset_caches!()
    end
end
end
