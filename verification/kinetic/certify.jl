# Pointwise comparison of the exact real cubics defined by stored binary64 data.
using IntervalArithmetic
include("peak.jl")

box(x::Real) = interval(BigFloat, x)
box(z::Complex) = complex(box(real(z)), box(imag(z)))

function enclosed_spline(spl, x)
    knots, y, z, _ = spl
    i = searchsortedlast(knots, x)
    (1 <= i < length(knots)) || error("point outside knot grid")
    lo, hi = box(knots[i]), box(knots[i+1])
    h = hi - lo
    l, r = (hi - box(x)) / h, (box(x) - lo) / h
    zl, zr = (l * l * l - l) * h * h / box(6), (r * r * r - r) * h * h / box(6)
    return [l * box(y[i, j]) + r * box(y[i+1, j]) + zl * box(z[i, j]) + zr * box(z[i+1, j]) for j in axes(y, 2)]
end

function gram(data, x)
    q, f, p, pa, r = map(s -> enclosed_spline(s, x), data.pl)
    d = [box(data.mlow + j - 1) - box(data.n) * only(q) for j in 1:data.m]
    m = data.m
    mat(s) = reshape(s, m, m)
    a = d .* mat(f) .* transpose(d) .- d .* mat(p) .- mat(pa)' .* transpose(d) .+ mat(r)
    # Explicit scalar products keep the proof independent of BLAS rounding.
    return [sum(conj(a[k, i]) * a[k, j] for k in 1:m) for i in 1:m, j in 1:m]
end

function definite(h, shift, direction)
    # Test positive definiteness of direction * (H - shift I) by Schur complements.
    b = direction > 0 ? copy(h) : -h
    for j in axes(b, 1)
        b[j, j] -= direction > 0 ? box(shift) : -box(shift)
    end
    for k in axes(b, 1)
        pivot = real(b[k, k])
        isguaranteed(pivot) && isfinite(inf(pivot)) && isfinite(sup(pivot)) || error("invalid pivot")
        sup(pivot) < 0 && return false
        inf(pivot) > 0 || error("ambiguous pivot")
        for j in (k+1):size(b, 2)
            multiplier = conj(b[j, k]) / pivot
            for i in j:size(b, 1)
                b[i, j] -= b[i, k] * multiplier
            end
        end
    end
    return true
end

function certificate(data, x)
    h = gram(data, x)
    # SVD selects trial bounds only. Both sides of each bound require independent checks.
    s = svdvals(block(data, BigFloat(x)))
    margin = BigFloat(2)^(-51)
    lo, hi = map((minimum(s), maximum(s))) do v
        (v^2 * (1 - margin), v^2 * (1 + margin))
    end
    definite(h, lo[1], 1) && !definite(h, lo[2], 1) || error("smallest value not enclosed")
    !definite(h, hi[1], -1) && definite(h, hi[2], -1) || error("largest value not enclosed")
    lo[1] > 0 || error("singular matrix")
    kappa = sqrt(interval(BigFloat, hi...) / interval(BigFloat, lo...))
    isguaranteed(kappa) || error("unguaranteed result")
    println("point ", x, " condition in [", inf(kappa), ", ", sup(kappa), "]")
    return kappa
end

if abspath(PROGRAM_FILE) == @__FILE__
    setprecision(256) do
        data = deserialize(only(ARGS))
        # Independently fixed witness from the bracket sweep. No grid-wide claim.
        frozen = certificate(data, 0.9550109949029135)
        witness = certificate(data, 0.9550109926934479)
        production = certificate(data, 0.9550109880812279)
        @test inf(witness) > max(sup(frozen), sup(production))
    end
end
