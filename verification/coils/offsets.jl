# Offline verification of ErrorFields.cancelling_offset and its sensitivity_table caller.
# Synthetic spectra only: no solver, HDF5, threading or physical reference is exercised.
using Test
using LinearAlgebra
import GeneralizedPerturbedEquilibrium as GPE
const EF = GPE.ErrorFields
const PE = GPE.PerturbedEquilibrium
# Exact rank oracle for A [x; y] = -[Re δ; Im δ], A = [Re Sx Re Sy; Im Sx Im Sy].
# Inputs are exact rationals; rank 2 uses Cramer's rule, rank 1 the minimum-norm
# least-squares solution. Certifies only these exact 2x2 rational systems, not the
# Float64 caller or larger problems.
function exact_rank_offset(delta::Complex{Rational{Int}}, sx::Complex{Rational{Int}}, sy::Complex{Rational{Int}})
    a, c, b, d = real(sx), imag(sx), real(sy), imag(sy)
    p, q = -real(delta), -imag(delta)
    det = a * d - b * c
    !iszero(det) && return (2, ((p * d - b * q) / det, (a * q - c * p) / det))
    n1 = a * a + c * c
    if !iszero(n1)
        r = (a * b + c * d) / n1
        t = (a * p + c * q) / (n1 * (1 + r * r))
        return (1, (t, r * t))
    end
    n2 = b * b + d * d
    iszero(n2) && return (0, (zero(p), zero(q)))
    t = (b * p + d * q) / n2
    return (1, (zero(t), t))
end
cancellation_residual(delta, sx, sy, offset) =
    norm([real(sx) real(sy); imag(sx) imag(sy)] * [offset[1], offset[2]] + [real(delta), imag(delta)])

@testset "offsets: linear inverse and analytic solution" begin
    sxq = 2 // 1 + 1 // 1 * im
    syq = -1 // 2 + 3 // 1 * im
    deltaq = 6 // 5 - 7 // 10 * im
    rank, (xq, yq) = exact_rank_offset(deltaq, sxq, syq)
    @test rank == 2
    delta, sx, sy = ComplexF64(deltaq), ComplexF64(sxq), ComplexF64(syq)
    offset = EF.cancelling_offset(delta, sx, sy)
    @test all(isapprox.(offset, (Float64(xq), Float64(yq)); rtol=1e-12, atol=1e-14))
    @test cancellation_residual(delta, sx, sy, offset) <= 1e-12 * abs(delta)
    for scale in (2.75, -1.5)
        shifted = EF.cancelling_offset(scale * delta, scale * sx, scale * sy)
        @test all(isapprox.(shifted, offset; atol=1e-13))
        driven = EF.cancelling_offset(scale * delta, sx, sy)
        @test all(isapprox.(driven, scale .* offset; rtol=1e-12, atol=1e-13))
    end
    rotated = cis(0.37)
    phased = EF.cancelling_offset(rotated * delta, rotated * sx, rotated * sy)
    @test all(isapprox.(phased, offset; atol=1e-13))
    # Central difference in δ is linear; a sensitivity control, not a solver claim.
    h = 1e-6
    unit = EF.cancelling_offset(1.0 + 0.0im, sx, sy)
    plus = EF.cancelling_offset(delta + h, sx, sy)
    minus = EF.cancelling_offset(delta - h, sx, sy)
    @test all(isapprox.(((plus[1] - minus[1]) / (2h), (plus[2] - minus[2]) / (2h)), unit; atol=1e-8))
end

@testset "offsets: zero, collinear and rank ambiguity" begin
    @test all(iszero, EF.cancelling_offset(1.0 - 2.0im, 0.0, 0.0))
    @test all(iszero, EF.cancelling_offset(0.0 + 0.0im, 1.0 + 1.0im, 2.0 - 1.0im))
    blocked = EF.cancelling_offset(1.0 - 2.0im, 0.0, 0.0)
    @test abs(1.0 - 2.0im) ≈ cancellation_residual(1.0 - 2.0im, 0.0, 0.0, blocked)
    sxq = 3 // 4 + 1 // 2 * im
    syq = (1 // 2) * sxq
    deltaq = (5 // 4) * sxq
    rank, (xq, yq) = exact_rank_offset(deltaq, sxq, syq)
    @test rank == 1
    @test (xq, yq) == (-1 // 1, -1 // 2)
    sx, sy, delta = ComplexF64(sxq), ComplexF64(syq), ComplexF64(deltaq)
    offset = EF.cancelling_offset(delta, sx, sy)
    @test all(isapprox.(offset, (-1.0, -0.5); atol=1e-12))
    @test cancellation_residual(delta, sx, sy, offset) <= 1e-12 * abs(delta)
    # Out-of-span drive: exact rank 1 cannot cancel it; residual is the full drive.
    out = 1.0im * sx
    out_offset = EF.cancelling_offset(out, sx, sy)
    @test cancellation_residual(out, sx, sy, out_offset) ≈ abs(out) atol = 1e-12
    @test abs(out) > 0.5
    # A tiny perpendicular error makes the pair rank 2 and selects a different exact
    # solution; the shift is O(1), so no stable-rank or near-null certificate is valid.
    η = 1e-6
    sy_bad = sy + η * (1.0im * sx)
    ambiguous = EF.cancelling_offset(delta, sx, sy_bad)
    @test isapprox(ambiguous[1], -1.25; atol=1e-8) && abs(ambiguous[2]) <= 1e-8
    @test norm([ambiguous[1] - offset[1], ambiguous[2] - offset[2]]) > 0.5
    @test cancellation_residual(delta, sx, sy_bad, ambiguous) <= 1e-12 * abs(delta)
end

@testset "offsets: sensitivity_table caller projection" begin
    v = 0.6 + 0.8im
    b_t0 = 2.5
    delta = 0.2 - 0.35im
    sx = -1.1 + 0.7im
    sy = 0.4 + 1.3im
    sens = EF.CoilSensitivities(
        ["SYNTH"], [1], [1], b_t0,
        reshape(ComplexF64[delta*b_t0/conj(v)], 1, 1),
        reshape(ComplexF64[sx*b_t0/conj(v), sy*b_t0/conj(v), 0.0], 1, 3, 1),
        reshape(ComplexF64[0.0, 0.0, 0.0], 1, 3, 1),
        zeros(1, 2), zeros(1, 2), [1.0], [1.0], [1.0]
    )
    dom = PE.DominantCoupling([1.0], reshape(ComplexF64[v], 1, 1), reshape(ComplexF64[1.0], 1, 1), [1])
    table = EF.sensitivity_table(sens, dom)
    expected = EF.cancelling_offset(delta, sx, sy)
    @test table.delta_as_designed[1] ≈ delta rtol = 1e-13 atol = 1e-14
    @test all(isapprox.((table.cancelling_shift_m[1, 1], table.cancelling_shift_m[2, 1]),
        expected; rtol=1e-12, atol=1e-14))
    @test all(iszero, table.cancelling_tilt_deg[:, 1])
    @test abs(delta + sx * table.cancelling_shift_m[1, 1] + sy * table.cancelling_shift_m[2, 1]) <= 1e-12
    @test_throws ArgumentError EF.sensitivity_table(sens, dom; mode=2)
end
