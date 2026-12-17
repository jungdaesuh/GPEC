include("certify.jl")

# Normalized t in [-1,1]. Four coefficients a,b,c,d stand for a+b*t+c*t²+d(t)*t³.
# Only the last coefficient is a remainder. No differential assumptions on it.
struct Jet{T}
    a::T
    b::T
    c::T
    d::T
end
jet(x) = Jet(x, zero(x), zero(x), zero(x))
unit() = interval(BigFloat, -1, 1)
bound(x::Jet) = x.a + unit() * (x.b + unit() * (x.c + unit() * x.d))
Base.conj(x::Jet) = Jet(conj(x.a), conj(x.b), conj(x.c), conj(x.d))
Base.real(x::Jet) = Jet(real(x.a), real(x.b), real(x.c), real(x.d))
Base.:-(x::Jet) = Jet(-x.a, -x.b, -x.c, -x.d)
Base.:+(x::Jet, y::Jet) = Jet(x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d)
Base.:-(x::Jet, y::Jet) = x + (-y)
function Base.:*(x::Jet, y::Jet)
    t = unit()
    return Jet(x.a * y.a, x.a * y.b + x.b * y.a, x.a * y.c + x.b * y.b + x.c * y.a,
        x.a * y.d + x.b * (y.c + t * y.d) + x.c * (y.b + t * (y.c + t * y.d)) + x.d * bound(y))
end
function reciprocal(x::Jet)
    # The first three coefficients of x*y are exactly (1,0,0) by construction.
    a = inv(x.a)
    b = -a * x.b * a
    c = -a * (x.b * b + x.c * a)
    y = Jet(a, b, c, zero(a))
    return Jet(a, b, c, -(x * y).d / bound(x))
end
function series(spl, center, span)
    knots, y, z, _ = spl
    i = searchsortedlast(knots, center)
    x = Jet(box(center), box(span), box(0), box(0))
    (knots[i] < inf(bound(x)) && sup(bound(x)) < knots[i+1]) || error("band crosses a knot")
    h = box(knots[i+1]) - box(knots[i])
    l = (jet(box(knots[i+1])) - x) * jet(inv(h))
    r = (x - jet(box(knots[i]))) * jet(inv(h))
    zl = (l * l * l - l) * jet(h * h / box(6))
    zr = (r * r * r - r) * jet(h * h / box(6))
    [l * jet(box(y[i, j])) + r * jet(box(y[i+1, j])) + zl * jet(box(z[i, j])) + zr * jet(box(z[i+1, j])) for j in axes(y, 2)]
end
function gram_series(data, center, span)
    q, f, p, pa, r = map(s -> series(s, center, span), data.pl)
    m = data.m
    d = [jet(box(data.mlow + j - 1)) - jet(box(data.n)) * only(q) for j in 1:m]
    mat(s) = reshape(s, m, m)
    A = [d[i] * mat(f)[i, j] * d[j] - d[i] * mat(p)[i, j] - conj(mat(pa)[j, i]) * d[j] + mat(r)[i, j] for i in 1:m, j in 1:m]
    [sum(conj(A[k, i]) * A[k, j] for k in 1:m) for i in 1:m, j in 1:m]
end
function prove(H, shift, sign)
    B = sign == 1 ? copy(H) : -H
    for k in axes(B, 1)
        B[k, k] -= sign == 1 ? shift : -shift
    end
    for k in axes(B, 1)
        p = real(B[k, k])
        b = bound(p)
        println("pivot ", sign, " ", k, " ", Float64(inf(b)), " ", Float64(sup(b)))
        isguaranteed(b) && isfinite(sup(b)) && inf(b) > 0 || error("inconclusive Schur pivot")
        recip = reciprocal(p)
        for j in k+1:size(B, 2)
            factor = conj(B[j, k]) * recip
            for i in j:size(B, 1)
                B[i, j] -= B[i, k] * factor
            end
        end
    end
end
function checkband(data, span)
    center = 0.9550109949029135
    # A slightly enlarged interval covers both the decimal limit and binary64 evaluation.
    (inf(box(span)) > 1.1000000000000001e-10) || error("insufficient coverage of frozen tolerance")
    witness = certificate(data, 0.9550109926934479)
    top(x) = maximum(svdvals(block(data, x)))^2
    mu = top(BigFloat(center))
    slope = (top(BigFloat(center) + span) - top(BigFloat(center) - span)) / 2
    upper = Jet(box(mu * (1 + BigFloat("7e-13"))), box(slope), box(0), box(0))
    (inf(bound(upper)) > 0) || error("nonpositive spectral upper bound")
    H = gram_series(data, center, span)
    prove(H, upper, -1)
    prove(H, upper * jet(inv(box(inf(witness)) * box(inf(witness)))), 1)
    println("Strict point dominance over the entire band ", center, " +/- ", span)
end

setprecision(256) do
    data = deserialize(only(ARGS))
    checkband(data, 1.101e-10)
    # Widening to include the witness rules out strict dominance. Check the cause.
    @test_throws "inconclusive Schur pivot" checkband(data, 3e-9)
end
