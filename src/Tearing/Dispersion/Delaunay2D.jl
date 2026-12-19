# Delaunay2D.jl
#
# Self-contained deterministic 2D Delaunay triangulation using incremental Bowyer-Watson
# with a symbolic vertex at infinity, Shewchuk-style Float64 error-bounded predicates with
# exact dyadic `BigInt` fallback (`_orient2d`, `_incircle`), and deterministic Simulation of
# Simplicity (SoS) tie-breaking on exact cocircular configurations. Uses zero RNG state and
# handles AMR quadtree cocircular rectangles, collinear hanging midpoints, duplicate points,
# and degenerate (< 3 non-collinear) inputs cleanly.

@inline function _exact_dyadic(x::Float64)::Tuple{Int64,Int}
    iszero(x) && return (Int64(0), 0)
    bits = reinterpret(UInt64, x)
    neg = (bits >> 63) != 0
    exp_bits = Int((bits >> 52) & UInt64(0x7ff))
    frac = bits & UInt64(0x000fffffffffffff)
    if exp_bits == 0
        # Subnormal IEEE-754 value: (-1)^s * frac * 2^(-1074).
        m = Int64(frac)
        e = -1074
    else
        # Normal IEEE-754 value: (-1)^s * (2^52 + frac) * 2^(exp_bits - 1075).
        m = Int64((UInt64(1) << 52) | frac)
        e = exp_bits - 1075
    end
    return (neg ? -m : m, e)
end

@inline _scale_bigint(m::Int64, e::Int, emin::Int)::BigInt = iszero(m) ? BigInt(0) : (BigInt(m) << (e - emin))

const _ORIENT_ERRBOUND = 4.0 * eps(Float64)
const _INCIRCLE_ERRBOUND = 16.0 * eps(Float64)

function _orient2d_exact(a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64}, c::Tuple{Float64,Float64})::Int
    ma1, ea1 = _exact_dyadic(a[1])
    ma2, ea2 = _exact_dyadic(a[2])
    mb1, eb1 = _exact_dyadic(b[1])
    mb2, eb2 = _exact_dyadic(b[2])
    mc1, ec1 = _exact_dyadic(c[1])
    mc2, ec2 = _exact_dyadic(c[2])
    emin = typemax(Int)
    iszero(ma1) || (emin = min(emin, ea1))
    iszero(ma2) || (emin = min(emin, ea2))
    iszero(mb1) || (emin = min(emin, eb1))
    iszero(mb2) || (emin = min(emin, eb2))
    iszero(mc1) || (emin = min(emin, ec1))
    iszero(mc2) || (emin = min(emin, ec2))
    emin == typemax(Int) && return 0

    ax = _scale_bigint(ma1, ea1, emin)
    ay = _scale_bigint(ma2, ea2, emin)
    bx = _scale_bigint(mb1, eb1, emin)
    by = _scale_bigint(mb2, eb2, emin)
    cx = _scale_bigint(mc1, ec1, emin)
    cy = _scale_bigint(mc2, ec2, emin)
    det = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)
    return det > 0 ? 1 : (det < 0 ? -1 : 0)
end

# Exact orientation sign (+1 CCW, -1 CW, 0 collinear) with fast Float64 error-bounded filter.
@inline function _orient2d(a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64}, c::Tuple{Float64,Float64})::Int
    detleft = (a[1] - c[1]) * (b[2] - c[2])
    detright = (a[2] - c[2]) * (b[1] - c[1])
    det = detleft - detright
    detsum = abs(detleft) + abs(detright)
    if isfinite(detsum) && detsum < 1e290 && abs(det) > max(_ORIENT_ERRBOUND * detsum, 1e-290)
        return det > 0.0 ? 1 : -1
    end
    return _orient2d_exact(a, b, c)
end

function _incircle_exact(
    a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64}, c::Tuple{Float64,Float64}, d::Tuple{Float64,Float64}
)::Int
    ma1, ea1 = _exact_dyadic(a[1])
    ma2, ea2 = _exact_dyadic(a[2])
    mb1, eb1 = _exact_dyadic(b[1])
    mb2, eb2 = _exact_dyadic(b[2])
    mc1, ec1 = _exact_dyadic(c[1])
    mc2, ec2 = _exact_dyadic(c[2])
    md1, ed1 = _exact_dyadic(d[1])
    md2, ed2 = _exact_dyadic(d[2])
    emin = typemax(Int)
    iszero(ma1) || (emin = min(emin, ea1))
    iszero(ma2) || (emin = min(emin, ea2))
    iszero(mb1) || (emin = min(emin, eb1))
    iszero(mb2) || (emin = min(emin, eb2))
    iszero(mc1) || (emin = min(emin, ec1))
    iszero(mc2) || (emin = min(emin, ec2))
    iszero(md1) || (emin = min(emin, ed1))
    iszero(md2) || (emin = min(emin, ed2))
    emin == typemax(Int) && return 0

    dx = _scale_bigint(md1, ed1, emin)
    dy = _scale_bigint(md2, ed2, emin)
    adx = _scale_bigint(ma1, ea1, emin) - dx
    ady = _scale_bigint(ma2, ea2, emin) - dy
    bdx = _scale_bigint(mb1, eb1, emin) - dx
    bdy = _scale_bigint(mb2, eb2, emin) - dy
    cdx = _scale_bigint(mc1, ec1, emin) - dx
    cdy = _scale_bigint(mc2, ec2, emin) - dy
    det = (adx * adx + ady * ady) * (bdx * cdy - cdx * bdy) +
          (bdx * bdx + bdy * bdy) * (cdx * ady - adx * cdy) +
          (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady)
    return det > 0 ? 1 : (det < 0 ? -1 : 0)
end

# Exact circumcircle sign (+1 strictly inside CCW (a,b,c), -1 outside, 0 cocircular).
@inline function _incircle(
    a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64}, c::Tuple{Float64,Float64}, d::Tuple{Float64,Float64}
)::Int
    adx = a[1] - d[1]
    ady = a[2] - d[2]
    bdx = b[1] - d[1]
    bdy = b[2] - d[2]
    cdx = c[1] - d[1]
    cdy = c[2] - d[2]
    # Require every nonzero delta to stay strictly clear of subnormal-product underflow (2^-537)
    # and degree-4 overflow (2^250) so `alift * (bdx * cdy)` stays in normal Float64 range and
    # Shewchuk's error bound cannot be invalidated by subnormal underflow amplification.
    max_d = max(abs(adx), abs(ady), abs(bdx), abs(bdy), abs(cdx), abs(cdy))
    if max_d < 1e70
        min_nz = Inf
        for v in (adx, ady, bdx, bdy, cdx, cdy)
            av = abs(v)
            (av > 0.0 && av < min_nz) && (min_nz = av)
        end
        if min_nz > 1e-70
            bdxcdy = bdx * cdy
            cdxbdy = cdx * bdy
            cdxady = cdx * ady
            adxcdy = adx * cdy
            adxbdy = adx * bdy
            bdxady = bdx * ady
            alift = adx * adx + ady * ady
            blift = bdx * bdx + bdy * bdy
            clift = cdx * cdx + cdy * cdy
            det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady)
            perm = (abs(bdxcdy) + abs(cdxbdy)) * alift +
                   (abs(cdxady) + abs(adxcdy)) * blift +
                   (abs(adxbdy) + abs(bdxady)) * clift
            if isfinite(perm) && perm < 1e280 && abs(det) > max(_INCIRCLE_ERRBOUND * perm, 1e-280)
                return det > 0.0 ? 1 : -1
            end
        end
    end
    return _incircle_exact(a, b, c, d)
end

# Exact strict-betweenness check for three already-known collinear points a, b, p.
@inline function _strictly_between(a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64}, p::Tuple{Float64,Float64})::Bool
    if a[1] != b[1]
        lo, hi = a[1] < b[1] ? (a[1], b[1]) : (b[1], a[1])
        return lo < p[1] < hi
    else
        lo, hi = a[2] < b[2] ? (a[2], b[2]) : (b[2], a[2])
        return lo < p[2] < hi
    end
end

# Bowyer-Watson cavity membership for triangle (a, b, c) and point p.
# Ghost triangles store the symbolic vertex at infinity as c == 0.
# Exact cocircular ties on solid triangles are broken deterministically via lifted-height SoS.
@inline function _in_cavity(pts::Vector{Tuple{Float64,Float64}}, a::Int, b::Int, c::Int, p::Int)::Bool
    @inbounds begin
        if c == 0
            o = _orient2d(pts[a], pts[b], pts[p])
            o > 0 && return true
            o < 0 && return false
            return _strictly_between(pts[a], pts[b], pts[p])
        end
        s = _incircle(pts[a], pts[b], pts[c], pts[p])
        s > 0 && return true
        s < 0 && return false
        # Perturb lifted height z_i = x_i^2 + y_i^2 + eps^i (0 < eps << 1): smallest index dominates.
        m = min(a, b, c, p)
        if m == a
            return _orient2d(pts[b], pts[c], pts[p]) > 0
        elseif m == b
            return _orient2d(pts[c], pts[a], pts[p]) > 0
        elseif m == c
            return _orient2d(pts[a], pts[b], pts[p]) > 0
        else
            return false
        end
    end
end

@inline function _part1by1(v::UInt32)::UInt64
    x = UInt64(v)
    x = (x | (x << 16)) & 0x0000ffff0000ffff
    x = (x | (x << 8)) & 0x00ff00ff00ff00ff
    x = (x | (x << 4)) & 0x0f0f0f0f0f0f0f0f
    x = (x | (x << 2)) & 0x3333333333333333
    x = (x | (x << 1)) & 0x5555555555555555
    return x
end

@inline _morton2d(ux::UInt32, uy::UInt32)::UInt64 = _part1by1(ux) | (_part1by1(uy) << 1)

@inline function _set_edge_nbr!(
    n1::Vector{Int}, n2::Vector{Int}, n3::Vector{Int},
    v1::Vector{Int}, v2::Vector{Int}, v3::Vector{Int},
    t::Int, a::Int, b::Int, nb::Int
)
    @inbounds begin
        if v2[t] == a && v3[t] == b
            n1[t] = nb
        elseif v3[t] == a && v1[t] == b
            n2[t] = nb
        else
            n3[t] = nb
        end
    end
    return nothing
end

"""
    _delaunay_triangulate_2d(pts_in::AbstractVector{Tuple{Float64,Float64}}) -> Vector{NTuple{3,Int}}

Compute the deterministic 2D Delaunay triangulation of `pts_in` using exact geometric predicates
and index-ordered Simulation-of-Simplicity tie-breaking (no global RNG usage). Returns positively
oriented (CCW) vertex-index triples `(i1, i2, i3)` indexing into `pts_in`, or an empty vector when
fewer than 3 non-collinear points exist. Duplicate coordinates retain their first index.
"""
function _delaunay_triangulate_2d(pts_in::AbstractVector{Tuple{Float64,Float64}})::Vector{NTuple{3,Int}}
    n = length(pts_in)
    pts = Vector{Tuple{Float64,Float64}}(undef, n)
    seen = Dict{Tuple{Float64,Float64},Int}()
    sizehint!(seen, n)
    uniq = Int[]
    sizehint!(uniq, n)

    xmin = Inf
    xmax = -Inf
    ymin = Inf
    ymax = -Inf
    @inbounds for i in 1:n
        x, y = pts_in[i]
        (isfinite(x) && isfinite(y)) || throw(ArgumentError("Delaunay2D: point $i has non-finite coordinates ($x, $y)"))
        cx = iszero(x) ? 0.0 : x
        cy = iszero(y) ? 0.0 : y
        key = (cx, cy)
        pts[i] = key
        if !haskey(seen, key)
            seen[key] = i
            push!(uniq, i)
            cx < xmin && (xmin = cx)
            cx > xmax && (xmax = cx)
            cy < ymin && (ymin = cy)
            cy > ymax && (ymax = cy)
        end
    end

    m = length(uniq)
    m < 3 && return NTuple{3,Int}[]

    # Deterministic Morton Z-order spatial sorting keeps directed walks O(1) amortized.
    dx = xmax - xmin
    dy = ymax - ymin
    sx = (dx > 0.0 && isfinite(dx)) ? (2147483647.0 / dx) : 0.0
    sy = (dy > 0.0 && isfinite(dy)) ? (2147483647.0 / dy) : 0.0
    isfinite(sx) || (sx = 0.0)
    isfinite(sy) || (sy = 0.0)
    morton_keys = Vector{UInt64}(undef, m)
    @inbounds for k in 1:m
        p = pts[uniq[k]]
        tx = sx > 0.0 ? (p[1] - xmin) * sx : 0.0
        ty = sy > 0.0 ? (p[2] - ymin) * sy : 0.0
        ux = (sx > 0.0 && isfinite(tx)) ? UInt32(floor(Int64, clamp(tx, 0.0, 2147483647.0))) : UInt32(0)
        uy = (sy > 0.0 && isfinite(ty)) ? UInt32(floor(Int64, clamp(ty, 0.0, 2147483647.0))) : UInt32(0)
        morton_keys[k] = _morton2d(ux, uy)
    end
    perm = sortperm(1:m; by=k -> @inbounds (morton_keys[k], pts[uniq[k]][1], pts[uniq[k]][2], uniq[k]))
    order = [uniq[k] for k in perm]

    # Seed the triangulation with the first 3 non-collinear points in CCW order.
    i1 = order[1]
    i2 = order[2]
    third_pos = 0
    o0 = 0
    @inbounds for k in 3:m
        o = _orient2d(pts[i1], pts[i2], pts[order[k]])
        if o != 0
            third_pos = k
            o0 = o
            break
        end
    end
    third_pos == 0 && return NTuple{3,Int}[]
    if third_pos != 3
        order[3], order[third_pos] = order[third_pos], order[3]
    end
    i3 = order[3]
    if o0 < 0
        i2, i3 = i3, i2
    end

    # Sphere triangulation holds exactly 2m - 2 triangles (solid + ghost around convex hull).
    max_tris = 2 * m - 2
    v1 = Vector{Int}(undef, max_tris)
    v2 = Vector{Int}(undef, max_tris)
    v3 = Vector{Int}(undef, max_tris)
    n1 = Vector{Int}(undef, max_tris)
    n2 = Vector{Int}(undef, max_tris)
    n3 = Vector{Int}(undef, max_tris)

    @inbounds begin
        v1[1] = i1
        v2[1] = i2
        v3[1] = i3
        n1[1] = 3
        n2[1] = 4
        n3[1] = 2
        v1[2] = i2
        v2[2] = i1
        v3[2] = 0
        n1[2] = 4
        n2[2] = 3
        n3[2] = 1
        v1[3] = i3
        v2[3] = i2
        v3[3] = 0
        n1[3] = 2
        n2[3] = 4
        n3[3] = 1
        v1[4] = i1
        v2[4] = i3
        v3[4] = 0
        n1[4] = 3
        n2[4] = 2
        n3[4] = 1
    end
    ntris = 4
    last_solid = 1

    tri_state = zeros(Int, max_tris)
    stamp = 0
    cavity = Int[]
    sizehint!(cavity, 32)
    bnd_u = Int[]
    bnd_v = Int[]
    bnd_nb = Int[]
    sizehint!(bnd_u, 32)
    sizehint!(bnd_v, 32)
    sizehint!(bnd_nb, 32)
    fan_out = Vector{Int}(undef, n + 1)
    new_tids = Int[]
    sizehint!(new_tids, 32)

    @inbounds for k in 4:m
        p = order[k]
        pt = pts[p]

        # Directed walk from last_solid locates a guaranteed cavity seed (solid or ghost).
        t = v3[last_solid] == 0 ? n3[last_solid] : last_solid
        seed = 0
        steps = 0
        max_walk = 2 * ntris + 4
        while steps < max_walk
            steps += 1
            if v3[t] == 0
                seed = t
                break
            end
            a = v1[t]
            b = v2[t]
            c = v3[t]
            if _orient2d(pts[b], pts[c], pt) < 0
                t = n1[t]
            elseif _orient2d(pts[c], pts[a], pt) < 0
                t = n2[t]
            elseif _orient2d(pts[a], pts[b], pt) < 0
                t = n3[t]
            else
                seed = t
                break
            end
        end
        if seed == 0 || !_in_cavity(pts, v1[seed], v2[seed], v3[seed], p)
            seed = 0
            for ti in 1:ntris
                if _in_cavity(pts, v1[ti], v2[ti], v3[ti], p)
                    seed = ti
                    break
                end
            end
            seed == 0 && error("Delaunay2D: failed to locate cavity seed for point $p")
        end

        # Flood-fill cavity and record directed boundary edges (u -> v) with outside neighbor nb.
        stamp += 2
        in_mark = stamp
        out_mark = stamp - 1
        empty!(cavity)
        empty!(bnd_u)
        empty!(bnd_v)
        empty!(bnd_nb)
        push!(cavity, seed)
        tri_state[seed] = in_mark

        qhead = 1
        while qhead <= length(cavity)
            ct = cavity[qhead]
            qhead += 1
            a = v1[ct]
            b = v2[ct]
            c = v3[ct]
            for edge_i in 1:3
                eu, ev, nb = if edge_i == 1
                    (b, c, n1[ct])
                elseif edge_i == 2
                    (c, a, n2[ct])
                else
                    (a, b, n3[ct])
                end
                st = tri_state[nb]
                if st == in_mark
                    continue
                elseif st == out_mark
                    push!(bnd_u, eu)
                    push!(bnd_v, ev)
                    push!(bnd_nb, nb)
                elseif _in_cavity(pts, v1[nb], v2[nb], v3[nb], p)
                    tri_state[nb] = in_mark
                    push!(cavity, nb)
                else
                    tri_state[nb] = out_mark
                    push!(bnd_u, eu)
                    push!(bnd_v, ev)
                    push!(bnd_nb, nb)
                end
            end
        end

        # Retriangulate the star-shaped cavity: ncav removed -> ncav + 2 added.
        nbnd = length(bnd_u)
        ncav = length(cavity)
        nbnd == ncav + 2 || error("Delaunay2D: non-manifold cavity ($ncav triangles, $nbnd boundary edges)")
        empty!(new_tids)
        for j in 1:nbnd
            tid = j <= ncav ? cavity[j] : (ntris += 1; ntris)
            push!(new_tids, tid)
            u = bnd_u[j]
            v = bnd_v[j]
            nb = bnd_nb[j]
            if u == 0
                v1[tid] = v
                v2[tid] = p
                v3[tid] = 0
            elseif v == 0
                v1[tid] = p
                v2[tid] = u
                v3[tid] = 0
            else
                v1[tid] = u
                v2[tid] = v
                v3[tid] = p
                last_solid = tid
            end
            _set_edge_nbr!(n1, n2, n3, v1, v2, v3, tid, u, v, nb)
            _set_edge_nbr!(n1, n2, n3, v1, v2, v3, nb, v, u, tid)
            fan_out[u+1] = tid
        end
        for j in 1:nbnd
            tid = new_tids[j]
            v = bnd_v[j]
            tid_next = fan_out[v+1]
            _set_edge_nbr!(n1, n2, n3, v1, v2, v3, tid, v, p, tid_next)
            _set_edge_nbr!(n1, n2, n3, v1, v2, v3, tid_next, p, v, tid)
        end
    end

    tris = NTuple{3,Int}[]
    sizehint!(tris, ntris)
    @inbounds for ti in 1:ntris
        v3[ti] != 0 && push!(tris, (v1[ti], v2[ti], v3[ti]))
    end
    return tris
end
