# Offline reconstruction of the single-n kinetic objective from saved cubic moments.
using GenericLinearAlgebra, LinearAlgebra, Serialization, Test

function cubic(data, x)
    knots, y, z, _ = data
    i = searchsortedlast(knots, x)
    (1 <= i < length(knots)) || error("point outside knot grid")
    a, b = BigFloat(knots[i]), BigFloat(knots[i+1])
    h = b - a
    l, r = (b - x) / h, (x - a) / h
    # Each moment is a second derivative, not a polynomial coefficient.
    return l .* view(y, i, :) .+ r .* view(y, i + 1, :) .+
           ((l^3 - l) * h^2 / 6) .* view(z, i, :) .+ ((r^3 - r) * h^2 / 6) .* view(z, i + 1, :)
end

function block(data, x)
    q, f, p, pa, r = map(s -> cubic(s, x), data.pl)
    modes = data.mlow .+ (0:(data.m-1))
    d = modes .- data.n * only(q)
    mat(s) = reshape(s, data.m, data.m)
    return d .* mat(f) .* transpose(d) .- d .* mat(p) .- mat(pa)' .* transpose(d) .+ mat(r)
end

function objective(data, x)
    s = svdvals(block(data, x))
    (eltype(s) == BigFloat && all(isfinite, s) && minimum(s) > 0) || error("nonfinite or singular condition estimate")
    return maximum(s) / minimum(s)
end

# A bracket search is a diagnostic. It neither establishes uniqueness nor excludes other peaks.
function maximize(f, a, b)
    ratio = (sqrt(BigFloat(5)) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    u, v = f(c), f(d)
    for _ in 1:90
        b - a < big"1e-16" && return (a + b) / 2
        if u > v
            b, d, v = d, c, u
            c = b - ratio * (b - a)
            u = f(c)
        else
            a, c, u = c, d, v
            d = a + ratio * (b - a)
            v = f(d)
        end
    end
    error("bracket iteration limit")
end

function scan(data, center, bits, radii)
    setprecision(bits) do
        for spl in data.pl
            y = cubic(spl, BigFloat(center))
            v = spl[4] isa Number ? [spl[4]] : spl[4]
            @test norm(y - v) <= 1e-13 * max(1, norm(v))
        end
        for radius in radii
            x = maximize(q -> objective(data, q), BigFloat(center) - radius, BigFloat(center) + radius)
            println("peak ", bits, " ", radius, " ", Float64(x), " ", Float64(x - center),
                " gain ", Float64(objective(data, x) / objective(data, BigFloat(center)) - 1))
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Only deserialize trusted local extractions made by the same Julia version.
    data = deserialize(only(ARGS))
    println("recorded ", data.peak, " block ", data.m)
    for bits in (128, 256, 512)
        scan(data, 0.9550109949029135, bits, (1e-3, 1e-4, 1e-5, 1e-6, 1e-7))
    end
end
