# verification/tearing/geometry.jl
# Read-only checks for GPEC Tearing.Dispersion Delaunay predicates and contour tearing.
# Oracle: independent exact Rational{BigInt} determinants over the stored Float64 values.
using Test
import GeneralizedPerturbedEquilibrium

const D = GeneralizedPerturbedEquilibrium.Tearing.Dispersion

_q(x::Float64)::Rational{BigInt} = Rational{BigInt}(x)
_sgn(x::Rational{BigInt})::Int = x > 0 ? 1 : (x < 0 ? -1 : 0)

function _orient_ref(a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64}, c::Tuple{Float64,Float64})
    ax, ay = _q(a[1]), _q(a[2])
    bx, by = _q(b[1]), _q(b[2])
    cx, cy = _q(c[1]), _q(c[2])
    return _sgn((ax - cx) * (by - cy) - (ay - cy) * (bx - cx))
end

function _incircle_ref(a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64},
    c::Tuple{Float64,Float64}, d::Tuple{Float64,Float64})
    ax, ay = _q(a[1]) - _q(d[1]), _q(a[2]) - _q(d[2])
    bx, by = _q(b[1]) - _q(d[1]), _q(b[2]) - _q(d[2])
    cx, cy = _q(c[1]) - _q(d[1]), _q(c[2]) - _q(d[2])
    det = (ax^2 + ay^2) * (bx * cy - cx * by) +
          (bx^2 + by^2) * (cx * ay - ax * cy) +
          (cx^2 + cy^2) * (ax * by - bx * ay)
    return _sgn(det)
end

@testset "orientation/incircle against exact rational determinant" begin
    a, b, c = (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)
    @test D._orient2d(a, b, c) == 1 == _orient_ref(a, b, c)
    @test D._orient2d(a, c, b) == -1 == _orient_ref(a, c, b)
    @test D._orient2d((-0.0, -0.0), b, c) == 1 == _orient_ref((-0.0, -0.0), b, c)
    tiny_b, tiny_c = (5.0e-324, 0.0), (0.0, 5.0e-324)
    @test D._orient2d((0.0, 0.0), tiny_b, tiny_c) == 1 == _orient_ref((0.0, 0.0), tiny_b, tiny_c)

    far, base = (1.0e8, 1.0e8), (2.0e8, 2.0e8)
    up, dn = (base[1], nextfloat(base[2])), (base[1], prevfloat(base[2]))
    @test D._orient2d((0.0, 0.0), far, base) == 0 == _orient_ref((0.0, 0.0), far, base)
    @test D._orient2d((0.0, 0.0), far, up) == 1 == _orient_ref((0.0, 0.0), far, up)
    @test D._orient2d((0.0, 0.0), far, dn) == -1 == _orient_ref((0.0, 0.0), far, dn)

    d_on, d_in, d_out = (1.0, 1.0), (prevfloat(1.0), 1.0), (nextfloat(1.0), 1.0)
    @test D._incircle(a, b, c, d_on) == 0 == _incircle_ref(a, b, c, d_on)
    @test D._incircle(a, b, c, a) == 0 == _incircle_ref(a, b, c, a)
    @test D._incircle(a, b, c, d_in) == 1 == _incircle_ref(a, b, c, d_in)
    @test D._incircle(a, b, c, d_out) == -1 == _incircle_ref(a, b, c, d_out)
    @test D._incircle(b, c, a, d_in) == _incircle_ref(b, c, a, d_in) == 1
    @test D._incircle(b, a, c, d_in) == _incircle_ref(b, a, c, d_in) == -1

    A, B, C = (0.0, 0.0), (1.0e8, 0.0), (0.0, 1.0e8)
    Don, Dout = (1.0e8, 1.0e8), (nextfloat(1.0e8), 1.0e8)
    @test D._incircle(A, B, C, Don) == 0 == _incircle_ref(A, B, C, Don)
    @test D._incircle(A, B, C, Dout) == -1 == _incircle_ref(A, B, C, Dout)
end

@testset "contour crossings: exact vertex, shared reversal, triangle order" begin
    za, zb = ComplexF64(-0.3, 0.7), ComplexF64(0.9, -0.2)
    ga, gb = 0.25, -0.4
    @test isequal(D._cross_edge(za, zb, 0.0, 2.0, ga, gb, 0.0), (za, ga))
    @test isequal(D._cross_edge(zb, za, 2.0, 0.0, gb, ga, 0.0), (za, ga))
    @test isequal(D._cross_edge(za, zb, -1.0, 0.0, ga, gb, 0.0), (zb, gb))
    @test isequal(D._cross_edge(zb, za, 0.0, -1.0, gb, ga, 0.0), (zb, gb))

    p1, p2 = ComplexF64(0.1, -0.6), ComplexF64(1.2, 0.4)
    for L in (-0.5, 0.0, 0.35)
        @test isequal(D._cross_edge(p1, p2, -1.0, 2.0, 0.3, -0.1, L),
            D._cross_edge(p2, p1, 2.0, -1.0, -0.1, 0.3, L))
    end

    q1, q2, q3 = ComplexF64(-1.0, 0.0), ComplexF64(1.0, 0.0), ComplexF64(0.0, 1.0)
    m = D._march_single(q1, q2, q3, -1.0, 2.0, 0.5, 0.1, -0.3, 2.0, 0.0)
    mr = D._march_single(q3, q2, q1, 0.5, 2.0, -1.0, 2.0, -0.3, 0.1, 0.0)
    @test m isa NamedTuple
    @test mr isa NamedTuple
    if m isa NamedTuple && mr isa NamedTuple
        @test isequal((m.p1, m.p2), (mr.p2, mr.p1))
        @test isequal((m.a1, m.a2), (mr.a2, mr.a1))
    end
end

@testset "shuffled/reversed closed ring chains to one exact loop" begin
    ring = ComplexF64[1.0+0.0im, 0.2+0.9im, -0.7+0.5im, -0.8-0.6im, 0.4-0.9im]
    n = length(ring)
    segs = map(eachindex(ring)) do i
        p1, a1 = D._cross_edge(0.0im, ring[i], -1.0, 2.0, 0.3, -0.1, 0.0)
        p2, a2 = D._cross_edge(ring[mod1(i + 1, n)], 0.0im, 2.0, -1.0, -0.1, 0.3, 0.0)
        (; p1, p2, a1, a2)
    end
    shuffled = map(circshift(reverse(segs), 2)) do s
        (; p1=s.p2, p2=s.p1, a1=s.a2, a2=s.a1)
    end
    paths, auxs = D._chain_segments(shuffled)
    @test length(paths) == 1
    @test length(auxs) == 1
    if length(paths) == 1 && length(auxs) == 1
        path, aux = only(paths), only(auxs)
        @test length(path) == n + 1
        @test isequal(first(path), last(path))
        @test length(aux) == n + 1
        @test isequal(first(aux), last(aux))
        endpoints = reduce(vcat, ([s.p1, s.p2] for s in shuffled))
        @test all(p -> any(e -> isequal(e, p), endpoints), path)
    end
end

@testset "threshold extraction: :no_root rejection and root sensitivity" begin
    flat = D.brute_force_scan(Q -> 1.0 + 0.0im, (-0.5, 0.5), (-0.5, 0.5);
        nre=9, nim=9, threaded=false)
    r0 = D.find_growth_rates(flat, 1.0)
    @test r0.classification === :threshold
    @test :no_root in r0.warning_flags
    @test isnan(real(r0.Q_root))
    @test r0.omega == 0.0 && r0.gamma == 0.0
    @test isempty(r0.valid_roots)

    z = 0.1 + 0.1im
    scan = D.brute_force_scan(Q -> ComplexF64(Q) - z, (-0.5, 0.5), (-0.5, 0.5);
        nre=17, nim=17, threaded=false)
    r1 = D.find_growth_rates(scan, 1.0)
    @test r1.classification === :threshold
    @test !(:no_root in r1.warning_flags)
    @test !isempty(r1.valid_roots)
    if !isempty(r1.valid_roots)
        @test minimum(abs.(r1.valid_roots .- z)) < 1e-6
    end
end
