using IntervalArithmetic, Serialization
# t = (p0-p)/h, 0 <= t <= 1. Residual is tested after clearing denominators.
B(x::Real) = interval(Float64, x)
B(x::Complex) = complex(B(real(x)), B(imag(x)))
middle(x) = complex(mid(real(x)), mid(imag(x)))
const CI = Complex{Interval{Float64}}
const Z = B(0im)
function prodpoly(a, b)
    c = fill(Z, length(a) + length(b) - 1)
    for i in eachindex(a), j in eachindex(b)
        c[i+j-1] += a[i] * b[j]
    end
    c
end
function plus(a, b)
    n = max(length(a), length(b))
    [get(a, k, Z) + get(b, k, Z) for k in 1:n]
end
function val(a, t)
    v = last(a)
    for k in length(a)-1:-1:1
        v = v * t + a[k]
    end
    v
end
absbox(z) = sqrt(real(z)^2 + imag(z)^2)
function quotient(z, w)
    z * conj(w) / (real(w)^2 + imag(w)^2)
end
# V=(W+1)/p. Then V' = 2(pV-1)/u - V² + fB*u/fC.
# D below, local to stage, clears u*fC. In validate, D means W'(pmin).
# A complex scalar ball controls the solution error at each step.
function stage(par, q, p0, p1, v0, r0; degree=15)
    a, b, pp, pt, d2, io = par
    h = B(p0) - B(p1)
    p = CI[B(p0), -h]
    p2 = prodpoly(p, p)
    p4 = prodpoly(p2, p2)
    u = plus([a], p2)

    fb = plus(plus([q * b], (b * (pp + pt)) .* p2), (pp * pt) .* p4)
    fc = plus(plus([a], (pp + b * d2) .* p2), (pt * d2 / io) .* p4)
    # D y' = C0 + C1 y + C2 y²
    den = prodpoly(u, fc)
    c0 = h .* plus(B(2) .* fc, -prodpoly(fb, prodpoly(u, u)))
    c1 = -B(2) * h .* prodpoly(p, fc)
    c2 = h .* prodpoly(u, fc)
    # A trial polynomial. Its coefficients need not be certified before checking the defect.
    d, e, f, g = map(poly -> middle.(poly), (den, c0, c1, c2))
    y = zeros(ComplexF64, degree + 1)
    y[1] = v0
    yy = similar(y)
    for n in 0:degree-1
        yy[n+1] = sum(y[j+1] * y[n-j+1] for j in 0:n)
        s = get(e, n + 1, 0im)
        for j in 0:n
            s += get(f, j + 1, 0im) * y[n-j+1] + get(g, j + 1, 0im) * yy[n-j+1]
            if j > 0
                s -= get(d, j + 1, 0im) * (n - j + 1) * y[n-j+2]
            end
        end
        y[n+2] = s / ((n + 1) * d[1])
    end
    Y = B.(y)
    dY = [B(i) * Y[i+1] for i in 1:degree]
    res = plus(plus(c0, prodpoly(c1, Y)), plus(prodpoly(c2, prodpoly(Y, Y)), -prodpoly(den, dY)))
    t = interval(0, 1)
    U = val(u, t)
    C = val(fc, t)
    P = val(p, t)
    D = val(den, t)
    for v in (U, C, P, D)
        isguaranteed(absbox(v)) && inf(absbox(v)) > 0 || error("singular denominator")
    end
    defect = absbox(quotient(val(res, t), D))
    # Complex radial inequality r' <= mu r + beta r² + defect.
    beta = h
    mu = real(quotient(val(c1, t) + B(2) * val(c2, t) * val(Y, t), D))
    tube = max(1e-6, 10 * r0, 4 * sup(defect))
    L = B(sup(mu + beta * B(tube)))
    # Integral of exp(L t) bounded by max(1,exp(L)).
    factor = exp(L)
    enclosure = factor * B(r0) + B(max(1.0, sup(factor))) * defect
    cap = B(max(1.0, sup(factor))) * (B(r0) + defect)
    all(isguaranteed, (enclosure, cap, mu, beta, defect)) || error("arithmetic guarantee lost")
    sup(cap) < tube || error("tube exhausted at p=$p0 r=$r0 cap=$cap")
    endpoint = val(Y, B(1))
    vcenter = middle(endpoint)
    total = enclosure + absbox(endpoint - B(vcenter))
    isguaranteed(total) && isfinite(sup(total)) || error("invalid endpoint")
    return vcenter, sup(total)
end
function validate(data, center, radius)
    p = data.vals
    pp, pt, io, d2 = B(p.P_perp), B(p.P_tor), B(p.iota_e), B(p.D_norm)^2
    (all(x -> inf(x) > 0, (pp, pt, io))) || error("nonpositive layer parameters")
    (sup(d2) < inf(io * pp / (pt^(B(2) / B(3)))) && sup(inv(pt^(B(1) / B(6)))) < 6) || error("boundary or small-D hypothesis failed")
    t = interval(-radius, radius)
    g = -B(im) * (B(center) + complex(t, t) + B(data.q_shift))
    a, b = g - B(im) * B(p.Q_e), g - B(im) * B(p.Q_i)
    ck = B(im) * (B(p.Q_e) - B(p.Q_i)) * (pt / pp) + b
    s = sqrt(pt)
    init = (-a * pt - ck) / (B(2) * s) - s * B(36)
    vcenter = middle(init)
    radius0 = absbox(init - B(vcenter))
    isguaranteed(radius0) || error("unguaranteed initial data")
    r = sup(radius0)
    p0 = 6.0
    steps = 0
    while p0 > 1e-6
        p1 = max(1e-6, p0 - 0.06 / max(1.0, abs(vcenter)))
        vcenter, r = stage((a, b, pp, pt, d2, io), g, p0, p1, vcenter, r)
        steps += 1
        p0 = p1
        steps < 25000 || error("step budget")
    end
    V = B(vcenter) + complex(interval(-r, r), interval(-r, r))
    x = B(p0)
    v = x * x
    u = a + v
    fb = g * b + b * (pp + pt) * v + pp * pt * v * v
    fc = a + (pp + b * d2) * v + pt * d2 / io * v * v
    D = V + x * (B(2) * quotient(x * V - B(1), u) - V * V + quotient(fb * u, fc))
    N = (B(data.dp_diag) - B(data.dc)) * D - B(data.scale) * B(π)
    for value in (D, N)
        all(b -> isguaranteed(b) && isfinite(sup(b)) && isfinite(inf(b)), (real(value), imag(value))) || error("invalid endpoint")
    end

    return D, N
end

# Approximate predictors only. The proof evaluates the proposed centers from scratch.
function refine(data, q, index)
    for _ in 1:2
        y = middle(validate(data, q, 0.0)[index])
        z = middle(validate(data, q + 1e-8, 0.0)[index])
        q -= 1e-8 * y / (z - y)
    end
    return q
end

function isolate(data, q, index; r=1e-9, R=1e-4)
    whole = validate(data, q, R)
    # For a zero of N, exclude D=0, and conversely at a proposed pole.
    other = absbox(whole[3-index])
    isguaranteed(other) && inf(other) > 0 || error("other factor might vanish")
    F0 = validate(data, q, 0.0)[index]
    z = q + 1e-8
    h = B(real(z)) - B(real(q))
    (imag(q) == imag(z) && 0 < inf(h) && sup(h) < R && 0 < r < R) || error("invalid disc or secant")
    Fh = validate(data, z, 0.0)[index]
    # Holomorphic dependence throughout the square follows from the regular
    # rational ODE and the strict solution tubes on every closed time step.
    # Cauchy gives |a_k| <= M/R^k on the inscribed disc. Bound the linear
    # term by a certified secant minus the omitted tail divided by h.
    M = absbox(whole[index])
    tail(x) = M * (x / B(R))^2 / (B(1) - x / B(R))
    slope = absbox(Fh - F0) / h - tail(h) / h
    margin = B(r) * slope - absbox(F0) - tail(B(r))
    isguaranteed(margin) && isfinite(inf(margin)) && inf(margin) > 0 || error("inconclusive Rouche margin")
    println(index == 2 ? "N zero" : "D zero", " center ", q, " radius ", r, " lower margin ", inf(margin))
    return interval(Float64, imag(q)) + interval(-r, r)
end

function runcheck(data)
    root = refine(data, complex(-1.022315329199046, -0.28948151756256324), 2)
    pole = refine(data, complex(-1.361708181611813, -0.34727005143815065), 1)
    height = isolate(data, root, 2)
    threshold = isolate(data, pole, 1)
    (inf(height) > sup(threshold)) || error("height ordering unresolved")
    (sup(height) < 0) || error("zero may not be damped")
    println("The isolated zero is below the real axis and above this one pole.")
end
runcheck(deserialize(only(ARGS)))
