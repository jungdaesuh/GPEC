# GalerkinAssembly.jl
#
# Element-level assembly for the outer-region Galerkin solver. Ports:
#   gal_hermite       (gal.f)   Hermite cubic basis: Utilities.HermiteFEM.hermite_basis
#   gal_get_fkg       (gal.f)  F, K, G at a point from F̄/K̄/Ḡ + singfac
#   gal_gauss_quad    (gal.f) nonresonant stiffness via Gauss-Lobatto quadrature
#   gal_extension     (gal.f) extension-cell matrix/rhs (big-solution driving + surface terms)
#   gal_resonant      (gal.f)   resonant-cell integral (QuadGK in place of Fortran LSODE)
#   gal_assemble_mat  (gal.f)   scatter cell blocks into the full-band global matrix
#   gal_assemble_rhs  (gal.f)   scatter cell rhs into the global RHS
#   gal_set_boundary  (gal.f) axis identity + edge (vacuum or fixed) BCs
#
# Hermite DOF index ip (Fortran 0:3) ↔ Julia array index ip+1 throughout.

import QuadGK

# Two-sided asymptotic evaluation (z = ψ - ψ_s). Right (z≥0) uses the sig=+1 series at z; left (z<0)
# uses the sig=-1 series at the positive distance |z| (real √, no renorm), matching Fortran sing.f.
# The derivative on the left picks up d|z|/dψ = -1. Only the big (col 1) and small (col 2) resonant
# columns are evaluated (sing_get_ua_res/sing_get_dua_res); the in-place `!` forms write into a
# caller-owned (numpert_total, 2, 2) buffer for the hot quadrature/reconstruction loops.
@inline sing_get_ua_gal(g::GalSingAsymp, z::Float64) =
    z >= 0 ? sing_get_ua_res(g.right, z) : sing_get_ua_res(g.left, -z)
@inline sing_get_dua_gal(g::GalSingAsymp, z::Float64) =
    z >= 0 ? sing_get_dua_res(g.right, z) : (-1) .* sing_get_dua_res(g.left, -z)

# Leading-order ("cut") resonant basis, used to build the cut outer solution that the inner-layer
# solution is added to. Same two-sided convention as `sing_get_ua_gal`.
@inline sing_get_ua_gal_cut(g::GalSingAsymp, z::Float64) =
    z >= 0 ? sing_get_ua_res_cut(g.right, z) : sing_get_ua_res_cut(g.left, -z)

@inline sing_get_ua_gal!(out, g::GalSingAsymp, z::Float64) =
    z >= 0 ? sing_get_ua_res!(out, g.right, z) : sing_get_ua_res!(out, g.left, -z)
@inline sing_get_ua_gal_cut!(out, g::GalSingAsymp, z::Float64) =
    z >= 0 ? sing_get_ua_res_cut!(out, g.right, z) : sing_get_ua_res_cut!(out, g.left, -z)
@inline function sing_get_dua_gal!(out, g::GalSingAsymp, z::Float64)
    if z >= 0
        sing_get_dua_res!(out, g.right, z)
    else
        sing_get_dua_res!(out, g.left, -z)
        @inbounds for i in eachindex(out)
            out[i] = -out[i]
        end
    end
    return out
end

"""
    gal_get_fkg(mats, intr, x, q; Fbuf=nothing, Kbuf=nothing, Gbuf=nothing) -> (F, K, G)

Evaluate the ideal-MHD Euler–Lagrange coefficients of the outer-region weak form (Glasser 2016, PoP 23,
112506), `F = Q F̄ Qᴴ`, `K = Q K̄`, `G = Ḡ`, at flux `x` with safety factor `q`, where `Q = diag(m - n q)`.
F̄ is rebuilt from its Cholesky factor `mats.ideal.F_spline_lower`, matching the Euler–Lagrange kernel.
Optional `*buf` matrices are filled and returned instead of allocating. Port of `gal_get_fkg` (gal.f).
"""
function gal_get_fkg(mats::MatrixSplines, intr::ForceFreeStatesInternal, x::Float64, q::Float64;
    Fbuf::Union{Nothing,Matrix{ComplexF64}}=nothing, Kbuf::Union{Nothing,Matrix{ComplexF64}}=nothing,
    Gbuf::Union{Nothing,Matrix{ComplexF64}}=nothing, sf_buf::Union{Nothing,Vector{Float64}}=nothing,
    hint::Base.RefValue{Int}=mats._hint)
    N = intr.numpert_total
    nm = intr.mhigh - intr.mlow + 1
    nn = intr.nhigh - intr.nlow + 1
    sf = sf_buf === nothing ? Vector{Float64}(undef, N) : sf_buf
    @inbounds for j in 1:nn
        nq = q * (intr.nlow + j - 1)
        base = (j - 1) * nm
        for i in 1:nm
            sf[base + i] = (intr.mlow + i - 1) - nq
        end
    end

    F = Fbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Fbuf
    K = Kbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Kbuf
    G = Gbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Gbuf
    # Reuse G as factor scratch before evaluating Ḡ.
    mats.ideal.F_spline_lower(vec(G), x; hint=hint)
    mul!(F, LowerTriangular(G), adjoint(LowerTriangular(G)))
    mats.ideal.K_spline(vec(K), x; hint=hint)
    mats.ideal.G_spline(vec(G), x; hint=hint)

    # scale F̄→F=Q F̄ Qᴴ and K̄→K=Q K̄ in place (Q = diag(sf))
    @inbounds for j in 1:N, i in 1:N
        F[i, j] = F[i, j] * sf[i] * sf[j]
        K[i, j] = K[i, j] * sf[i]
    end
    return F, K, G
end

# Per-interval cache of F/K/G at the right endpoint of the previous cell. Gauss-Lobatto nodes include
# -1 and +1 exactly, so adjacent cells share that endpoint and its gal_get_fkg evaluation.
mutable struct GalFGKCache
    x::Float64
    valid::Bool
    F::Matrix{ComplexF64}
    K::Matrix{ComplexF64}
    G::Matrix{ComplexF64}
    Kadj::Matrix{ComplexF64}
end

function GalFGKCache(N::Int)
    return GalFGKCache(0.0, false, Matrix{ComplexF64}(undef, N, N), Matrix{ComplexF64}(undef, N, N),
        Matrix{ComplexF64}(undef, N, N), Matrix{ComplexF64}(undef, N, N))
end

"""
    gal_gauss_quad!(cell, mats, profiles, intr, nodes, weights, swap_edge; cell_mat=cell.mat, ...)

Accumulate the nonresonant Hermite stiffness block `cell_mat` by Gauss-Lobatto quadrature. Port of
`gal_gauss_quad` (gal.f). When `swap_edge` (the final cell of the last interval), the
right-node value/slope DOFs (Fortran pb(2)↔pb(3)) are swapped so the edge-value DOF lands at index 3,
matching the free-boundary BC (gal.f). Optional hoisted `Fbuf`/`Kbuf`/`Gbuf`/`sf_buf`, the per-interval
`qhint`/`hint` and a `GalFGKCache` make the streamed assembly allocation-free; the cached right endpoint
skips the duplicated `gal_get_fkg` at the left node of the next cell. When `hermitian=true`, only the
lower triangle is accumulated during quadrature (mirroring the upper triangle once at the end when
`fill_upper=true`).
"""
function gal_gauss_quad!(cell::GalCell, mats::MatrixSplines, profiles, intr::ForceFreeStatesInternal,
    nodes::Vector{Float64}, weights::Vector{Float64}, swap_edge::Bool;
    cell_mat::Array{ComplexF64,4}=cell.mat,
    Fbuf::Union{Nothing,Matrix{ComplexF64}}=nothing, Kbuf::Union{Nothing,Matrix{ComplexF64}}=nothing,
    Gbuf::Union{Nothing,Matrix{ComplexF64}}=nothing, sf_buf::Union{Nothing,Vector{Float64}}=nothing,
    qhint::Base.RefValue{Int}=Ref(1), hint::Base.RefValue{Int}=mats._hint,
    cache::Union{Nothing,GalFGKCache}=nothing,
    hermitian::Bool=false, fill_upper::Bool=true)

    N = intr.numpert_total
    np = GAL_NP
    fill!(cell_mat, 0)
    x1, x2 = cell.x
    x0c = (x2 + x1) / 2
    dxc = (x2 - x1) / 2
    Fbuf = Fbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Fbuf
    Kbuf = Kbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Kbuf
    Gbuf = Gbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Gbuf
    sf_buf = sf_buf === nothing ? Vector{Float64}(undef, N) : sf_buf
    Kadj = cache === nothing ? Matrix{ComplexF64}(undef, N, N) : cache.Kadj

    @inbounds for iq in eachindex(nodes)
        x = x0c + dxc * nodes[iq]
        w = dxc * weights[iq]
        cached = cache !== nothing && cache.valid && nodes[iq] == -1.0 && cache.x == x
        local F, K, G
        if cached
            F, K, G = cache.F, cache.K, cache.G
        else
            q = profiles.q_spline(x; hint=qhint)
            F, K, G = gal_get_fkg(mats, intr, x, q; Fbuf=Fbuf, Kbuf=Kbuf, Gbuf=Gbuf,
                sf_buf=sf_buf, hint=hint)
        end
        pbt, qbt = hermite_basis(x, x1, x2)
        # swap the right-node value/slope DOFs (Fortran pb(2)↔pb(3)) for the free-boundary edge
        pb = swap_edge ? (pbt[1], pbt[2], pbt[4], pbt[3]) : pbt
        qb = swap_edge ? (qbt[1], qbt[2], qbt[4], qbt[3]) : qbt
        # Transpose the conjugate once per node: every subsequent read is stride-1 in ipert.
        for jpert in 1:N, ipert in 1:N
            Kadj[ipert, jpert] = conj(K[jpert, ipert])
        end
        if hermitian
            for jp in 0:np
                pbj = pb[jp+1]
                qbj = qb[jp+1]
                # Diagonal Hermite block (ip == jp): accumulate lower triangle only, preserving
                # exact `(w * qbj) * pbj` vs `(w * pbj) * qbj` multiplication order.
                w_ff = w * qbj * qbj
                w_kp = w * qbj * pbj
                w_kc = w * pbj * qbj
                w_gg = w * pbj * pbj
                if !(w_ff == 0.0 && w_kp == 0.0 && w_kc == 0.0 && w_gg == 0.0)
                    for jpert in 1:N
                        for ipert in jpert:N
                            cell_mat[ipert, jpert, jp+1, jp+1] +=
                                F[ipert, jpert] * w_ff + K[ipert, jpert] * w_kp +
                                Kadj[ipert, jpert] * w_kc + G[ipert, jpert] * w_gg
                        end
                    end
                end
                # Strictly lower Hermite blocks (ip > jp).
                for ip in (jp+1):np
                    pbi = pb[ip+1]
                    qbi = qb[ip+1]
                    w_ff = w * qbi * qbj
                    w_kp = w * qbi * pbj
                    w_kc = w * pbi * qbj
                    w_gg = w * pbi * pbj
                    (w_ff == 0.0 && w_kp == 0.0 && w_kc == 0.0 && w_gg == 0.0) && continue
                    for jpert in 1:N, ipert in 1:N
                        cell_mat[ipert, jpert, ip+1, jp+1] +=
                            F[ipert, jpert] * w_ff + K[ipert, jpert] * w_kp +
                            Kadj[ipert, jpert] * w_kc + G[ipert, jpert] * w_gg
                    end
                end
            end
        else
            # Only skip literal-zero basis blocks when the nodal F/K/G are finite so NaNs still propagate.
            node_finite = true
            for idx in 1:(N*N)
                if !(isfinite(F[idx]) && isfinite(K[idx]) && isfinite(G[idx]))
                    node_finite = false
                    break
                end
            end
            for jp in 0:np, ip in 0:np
                w_ff = w * qb[ip+1] * qb[jp+1]
                w_kp = w * qb[ip+1] * pb[jp+1]
                w_kc = w * pb[ip+1] * qb[jp+1]
                w_gg = w * pb[ip+1] * pb[jp+1]
                node_finite && w_ff == 0.0 && w_kp == 0.0 && w_kc == 0.0 && w_gg == 0.0 && continue
                for jpert in 1:N, ipert in 1:N
                    cell_mat[ipert, jpert, ip+1, jp+1] +=
                        F[ipert, jpert] * w_ff + K[ipert, jpert] * w_kp +
                        Kadj[ipert, jpert] * w_kc + G[ipert, jpert] * w_gg
                end
            end
        end
        if cache !== nothing && nodes[iq] == 1.0
            copyto!(cache.F, F)
            copyto!(cache.K, K)
            copyto!(cache.G, G)
            cache.x = x
            cache.valid = true
        end
    end

    if hermitian && fill_upper
        @inbounds for jp in 0:np
            for jpert in 1:N
                for ipert in (jpert+1):N
                    cell_mat[jpert, ipert, jp+1, jp+1] = conj(cell_mat[ipert, jpert, jp+1, jp+1])
                end
            end
            for ip in (jp+1):np
                for jpert in 1:N, ipert in 1:N
                    cell_mat[jpert, ipert, jp+1, ip+1] = conj(cell_mat[ipert, jpert, ip+1, jp+1])
                end
            end
        end
    end
    return cell
end

# Resolve (jsing, ψ_s, sign) for an extension/resonant cell from its side.
@inline function _cell_jsing(cell::GalCell, ising::Int)
    return cell.extra == GAL_SIDE_LEFT ? ising + 1 : ising
end

"""
    gal_extension!(cell, ising, mats, profiles, intr, asymps, sings, nn, nodes, weights)

Build `cell.emat`, `cell.ediag`, `cell.rhs`, `cell.erhs` for an extension cell (`ext`/`ext1`/`ext2`).
Port of `gal_extension` (gal.f). The big solution (column 1 of the gal asymptotic) drives the RHS;
for `ext` cells the small solution (column 2) also forms the resonant coupling `emat`/`ediag`.
"""
function gal_extension!(cell::GalCell, ising::Int, mats::MatrixSplines, profiles,
    intr::ForceFreeStatesInternal, asymps::Vector{GalSingAsymp}, sings::Vector{SingType},
    nn::Int, nodes::Vector{Float64}, weights::Vector{Float64};
    mat::Array{ComplexF64,4}=cell.mat,
    Fbuf::Union{Nothing,Matrix{ComplexF64}}=nothing, Kbuf::Union{Nothing,Matrix{ComplexF64}}=nothing,
    Gbuf::Union{Nothing,Matrix{ComplexF64}}=nothing, sf_buf::Union{Nothing,Vector{Float64}}=nothing,
    qhint::Base.RefValue{Int}=Ref(1), hint::Base.RefValue{Int}=mats._hint)

    N = intr.numpert_total
    np = GAL_NP
    x1, x2 = cell.x
    # Reused F/K/G buffers for gal_get_fkg (each call's result is consumed before the next).
    Fbuf = Fbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Fbuf
    Kbuf = Kbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Kbuf
    Gbuf = Gbuf === nothing ? Matrix{ComplexF64}(undef, N, N) : Gbuf
    sf_buf = sf_buf === nothing ? Vector{Float64}(undef, N) : sf_buf

    jsing = _cell_jsing(cell, ising)
    asymp = asymps[jsing]
    psi_s = sings[jsing].psifac
    # sing_get_*_gal returns only the two resonant columns: 1 = big solution, 2 = small solution.
    ua_at(x) = sing_get_ua_gal(asymp, x - psi_s)
    dua_at(x) = sing_get_dua_gal(asymp, x - psi_s)

    # Boundary node and weights (gal.f)
    if cell.extra == GAL_SIDE_LEFT
        jp = 2          # Fortran jp (0-based) -> Julia jp+1
        xb = x2
        ws = -1.0
    else
        jp = 0
        xb = x1
        ws = 1.0
    end
    if cell.etype == GCT_EXT || cell.etype == GCT_EXT1
        w1 = 1.0
        w2 = 1.0
    else # GCT_EXT2
        w1 = (cell.extra == GAL_SIDE_LEFT) ? 0.0 : 1.0
        w2 = (cell.extra == GAL_SIDE_LEFT) ? 1.0 : 0.0
    end

    fill!(cell.emat, 0)
    cell.ediag = zero(ComplexF64)

    # --- emat and ediag (ext cells only) (gal.f) ---
    if cell.etype == GCT_EXT
        uab = ua_at(xb)
        duab = dua_at(xb)
        u = uab[:, 2, 1]      # small solution
        du = duab[:, 2, 1]
        for ipert in 1:N
            @views cell.emat .+= mat[:, ipert, :, jp+1] .* u[ipert] .+
                                 mat[:, ipert, :, jp+2] .* du[ipert]
        end
        for ipert in 1:N
            cell.ediag += conj(u[ipert]) * cell.emat[ipert, jp+1] +
                          conj(du[ipert]) * cell.emat[ipert, jp+2]
        end
        # surface term at xb
        qb = profiles.q_spline(xb; hint=qhint)
        Fb, Kb, _ = gal_get_fkg(mats, intr, xb, qb; Fbuf=Fbuf, Kbuf=Kbuf, Gbuf=Gbuf,
            sf_buf=sf_buf, hint=hint)
        pbt, _ = hermite_basis(xb, x1, x2)
        Fdu_Ku = Fb * du .+ Kb * u
        for ip in 0:np
            @views cell.emat[:, ip+1] .+= Fdu_Ku .* (pbt[ip+1] * ws)
        end
        cell.ediag += sum(conj.(u) .* Fdu_Ku) * ws
    end

    # --- rhs (gal.f) ---
    ua1 = ua_at(x1)[:, 1, 1]    # big solution at left node
    du1 = dua_at(x1)[:, 1, 1]
    ua2 = ua_at(x2)[:, 1, 1]    # big solution at right node
    du2 = dua_at(x2)[:, 1, 1]
    fill!(cell.rhs, 0)

    if cell.etype == GCT_EXT || cell.etype == GCT_EXT1
        cell.erhs = zero(ComplexF64)
        x0c = (x2 + x1) / 2
        dxc = (x2 - x1) / 2
        for iq in eachindex(nodes)
            x = x0c + dxc * nodes[iq]
            w = dxc * weights[iq]
            q = profiles.q_spline(x; hint=qhint)
            F, K, G = gal_get_fkg(mats, intr, x, q; Fbuf=Fbuf, Kbuf=Kbuf, Gbuf=Gbuf,
                sf_buf=sf_buf, hint=hint)
            pbt, qbt = hermite_basis(x, x1, x2)
            uax = ua_at(x)
            ub = uax[:, 1, 1]
            dub = dua_at(x)[:, 1, 1]
            term1 = F * dub .+ K * ub
            term2 = adjoint(K) * dub .+ G * ub
            for ip in 0:np
                @views cell.rhs[:, ip+1] .-= (term1 .* qbt[ip+1] .+ term2 .* pbt[ip+1]) .* w
            end
        end
        if cell.etype == GCT_EXT
            for ipert in 1:N
                cell.erhs += conj(ua_at(xb)[ipert, 2, 1]) * cell.rhs[ipert, jp+1] +
                             conj(dua_at(xb)[ipert, 2, 1]) * cell.rhs[ipert, jp+2]
            end
        end
    elseif cell.etype == GCT_EXT2
        for ipert in 1:N
            @views cell.rhs .-= w1 .* (mat[:, ipert, :, 0+1] .* ua1[ipert] .+
                                       mat[:, ipert, :, 1+1] .* du1[ipert])
            @views cell.rhs .-= w2 .* (mat[:, ipert, :, 2+1] .* ua2[ipert] .+
                                       mat[:, ipert, :, 3+1] .* du2[ipert])
        end
    end

    # --- surface terms (always; gal.f) ---
    q_l = profiles.q_spline(x1; hint=qhint)
    Fl, Kl, _ = gal_get_fkg(mats, intr, x1, q_l; Fbuf=Fbuf, Kbuf=Kbuf, Gbuf=Gbuf,
        sf_buf=sf_buf, hint=hint)
    pbt, _ = hermite_basis(x1, x1, x2)
    surf_l = Fl * du1 .+ Kl * ua1
    for ip in 0:np
        @views cell.rhs[:, ip+1] .-= surf_l .* (pbt[ip+1] * w1)
    end
    if cell.etype == GCT_EXT && cell.extra == GAL_SIDE_RIGHT
        cell.erhs -= sum(conj.(ua_at(x1)[:, 2, 1]) .* surf_l)
    end

    q_r = profiles.q_spline(x2; hint=qhint)
    Fr, Kr, _ = gal_get_fkg(mats, intr, x2, q_r; Fbuf=Fbuf, Kbuf=Kbuf, Gbuf=Gbuf,
        sf_buf=sf_buf, hint=hint)
    pbt, _ = hermite_basis(x2, x1, x2)
    surf_r = Fr * du2 .+ Kr * ua2
    for ip in 0:np
        @views cell.rhs[:, ip+1] .+= surf_r .* (pbt[ip+1] * w2)
    end
    if cell.etype == GCT_EXT && cell.extra == GAL_SIDE_LEFT
        cell.erhs += sum(conj.(ua_at(x2)[:, 2, 1]) .* surf_r)
    end
    return cell
end

"""
    GalResonantScratch

Reusable per-solve scratch for [`gal_resonant!`](@ref): the asymptotic-series buffers, the
`sing_matvec!` temporaries, the quadrature result and its segment buffer.  Allocated once per
`gal_stream_arrays!` call and reused across every resonant surface instead of a fresh multi-MB
working set per cell.
"""
struct GalResonantScratch
    ua_buf::Array{ComplexF64,3}
    dua_buf::Array{ComplexF64,3}
    kmat::Matrix{ComplexF64}
    gmat::Matrix{ComplexF64}
    d1::Vector{ComplexF64}
    mvtmp::Vector{ComplexF64}
    sfvec::Vector{Float64}
    mv::Matrix{ComplexF64}
    w::Vector{ComplexF64}
    pbuf::Vector{ComplexF64}
    result::Vector{ComplexF64}
    psegbuf::Vector{QuadGK.Segment{Float64,Vector{ComplexF64},Float64}}
    qhint::Base.RefValue{Int}
    mhint::Base.RefValue{Int}
end

function GalResonantScratch(N::Int, np::Int)
    L = 2 + 2 * N * (np + 1)
    return GalResonantScratch(
        Array{ComplexF64,3}(undef, N, 2, 2), Array{ComplexF64,3}(undef, N, 2, 2),
        Matrix{ComplexF64}(undef, N, N), Matrix{ComplexF64}(undef, N, N),
        Vector{ComplexF64}(undef, N), Vector{ComplexF64}(undef, N), Vector{Float64}(undef, N),
        Matrix{ComplexF64}(undef, N, 2), Vector{ComplexF64}(undef, N), Vector{ComplexF64}(undef, N),
        Vector{ComplexF64}(undef, L),
        QuadGK.alloc_segbuf(Float64, Vector{ComplexF64}, Float64), Ref(1), Ref(1))
end

"""
    gal_resonant!(cell, ising, mats, profiles, intr, asymps, sings, nn, gal_tol, gal_gnstep, verbose)

Compute the resonant-cell contributions `cell.erhs`, `cell.ediag`, `cell.rhs`, `cell.emat` by adaptive
quadrature (QuadGK) of the residual-operator integrand. Port of `gal_lsode_int`/`gal_lsode_der`
(gal.f): the Fortran LSODE accumulation is replaced by `quadgk` over `[x_bdy, x_lsode]`.
"""
function gal_resonant!(cell::GalCell, ising::Int, mats::MatrixSplines, profiles,
    intr::ForceFreeStatesInternal, asymps::Vector{GalSingAsymp}, sings::Vector{SingType},
    nn::Int, gal_tol::Float64, gal_gnstep::Int, verbose::Bool;
    scratch::Union{Nothing,GalResonantScratch}=nothing)

    N = intr.numpert_total
    np = GAL_NP
    x1, x2 = cell.x
    scr = scratch === nothing ? GalResonantScratch(N, np) : scratch
    qhint = scr.qhint
    mhint = scr.mhint
    qhint[] = 1
    mhint[] = 1

    jsing = _cell_jsing(cell, ising)
    asymp = asymps[jsing]
    psi_s = sings[jsing].psifac

    # Integration limits (gal.f): right → [x2, x_lsode]; left → [x1, x_lsode]
    x0 = (cell.extra == GAL_SIDE_LEFT) ? x1 : x2
    x1l = cell.x_lsode
    sgn_u = (cell.extra == GAL_SIDE_RIGHT) ? -1.0 : 1.0

    # Preallocated buffers (col 1 = big, col 2 = small) so the integrand allocates nothing
    ua_buf = scr.ua_buf
    dua_buf = scr.dua_buf
    kmat = scr.kmat
    gmat = scr.gmat
    d1 = scr.d1
    mvtmp = scr.mvtmp
    sfvec = scr.sfvec
    mv = scr.mv
    w = scr.w
    pbuf = scr.pbuf

    L = length(scr.result)
    function integrand!(out, x)
        z = x - psi_s
        sing_get_ua_gal!(ua_buf, asymp, z)
        sing_get_dua_gal!(dua_buf, asymp, z)
        q = profiles.q_spline(x; hint=qhint)
        sing_matvec!(mv, kmat, gmat, d1, mvtmp, sfvec, mats, intr, x, q, ua_buf, dua_buf; hint=mhint)  # N×2 (col1=big, col2=small)
        pbt, _ = hermite_basis(x, x1, x2)
        # Pairwise sum over the materialized product (reuses buffers) — matches sum(w .* mv) bit-for-bit.
        w .= conj.(@view ua_buf[:, 2, 1])               # conj small solution, qty1
        pbuf .= w .* @view mv[:, 1]
        out[1] = sum(pbuf)                              # res1
        pbuf .= w .* @view mv[:, 2]
        out[2] = sum(pbuf)                              # res2
        idx = 3
        @inbounds for ip in 0:np, ipert in 1:N
            out[idx] = pbt[ip+1] * mv[ipert, 1]         # hbig (ipert fastest, then ip)
            idx += 1
        end
        @inbounds for ip in 0:np, ipert in 1:N
            out[idx] = pbt[ip+1] * mv[ipert, 2]         # hsmall
            idx += 1
        end
        return out
    end

    # QuadGK replaces Fortran LSODE over the same integrand (not bit-exact); gal_gnstep caps evals so a
    # near-singular integrand cannot hang.  Result and segment buffers are reused across surfaces.
    result = scr.result
    raw, qerr = quadgk!(integrand!, result, x0, x1l; rtol=gal_tol, atol=1e-30,
        maxevals=gal_gnstep, segbuf=scr.psegbuf)
    if verbose
        @info "  resonant jsing=$jsing side=$(cell.extra) qerr=$(qerr) res1=$(raw[1]) res2=$(raw[2])"
    end
    hbig = reshape(@view(raw[3:(2+N*(np+1))]), N, np + 1)
    hsmall = reshape(@view(raw[(3+N*(np+1)):end]), N, np + 1)

    # Apply the right-side negation and the gal_make_arrays signs (gal.f gal_make_arrays)
    cell.erhs = -sgn_u * raw[1]
    cell.ediag = sgn_u * raw[2]
    cell.rhs .= (-sgn_u) .* hbig
    cell.emat .= sgn_u .* hsmall
    return cell
end

# Split |re + i·im| into (mantissa, exp2) with mantissa ∈ [1, 2), so that no intermediate
# product overflows (|aii|,|ajj| ~ 1e308) or flushes to zero (|aii|,|ajj| ~ 1e-308).
@inline function _scaled_abs_parts(re::Float64, im::Float64)
    s = max(abs(re), abs(im))
    s == 0.0 && return 0.0, 0
    isfinite(s) || return Inf, 0
    k = exponent(s)
    return hypot(ldexp(re, -k), ldexp(im, -k)), k
end

# Mixed-scale Hermiticity test: each quantity below (`|a_ij - conj(a_ji)|`, `|a_ii|`, `|a_jj|`)
# is scaled into its own (mantissa, exp2) form, so a shared power-of-two shift can never flush a
# small entry (1e-100 next to 1e308) to 0.0 and silently accept a broken pair.  The real and
# imaginary differences are scaled independently, because the imaginary difference can be many
# decades below the real scale.  The comparison `md·2^kd ≤ 1e-10·sqrt(m1·m2)·2^((k1+k2)/2)` is
# evaluated with exponents only (sqrt of an odd exponent sum pulls out one sqrt(2) from the
# mantissas), so neither side is ever formed in floating point at full scale.
@inline function _hermitian_pair_ok(a_ij::ComplexF64, a_ji::ComplexF64,
    a_ii::ComplexF64, a_jj::ComplexF64)::Bool
    reij, imij = real(a_ij), imag(a_ij)
    reji, imji = real(a_ji), imag(a_ji)
    reii, imii = real(a_ii), imag(a_ii)
    rejj, imjj = real(a_jj), imag(a_jj)
    # Normal-scale fast path: any NaN/Inf fails `s_all_hi <= 1e50`, falling through to slow path.
    s_all_hi = max(abs(reij), abs(imij), abs(reji), abs(imji),
        abs(reii), abs(imii), abs(rejj), abs(imjj))
    s_diag_lo = min(max(abs(reii), abs(imii)), max(abs(rejj), abs(imjj)))
    if s_diag_lo >= 1e-50 && s_all_hi <= 1e50
        return abs(a_ij - conj(a_ji)) <= 1e-10 * sqrt(abs(a_ii)) * sqrt(abs(a_jj))
    end
    (isfinite(reij) && isfinite(imij) && isfinite(reji) && isfinite(imji) &&
     isfinite(reii) && isfinite(imii) && isfinite(rejj) && isfinite(imjj)) || return false
    sr = max(abs(reij), abs(reji))
    if sr == 0.0
        mr, kr = 0.0, 0
    else
        kr0 = exponent(sr)
        dr = abs(ldexp(reij, -kr0) - ldexp(reji, -kr0))
        if dr == 0.0
            mr, kr = 0.0, 0
        else
            kr1 = exponent(dr)
            mr, kr = ldexp(dr, -kr1), kr0 + kr1
        end
    end
    si = max(abs(imij), abs(imji))
    if si == 0.0
        mi, ki = 0.0, 0
    else
        ki0 = exponent(si)
        di = abs(ldexp(imij, -ki0) + ldexp(imji, -ki0))
        if di == 0.0
            mi, ki = 0.0, 0
        else
            ki1 = exponent(di)
            mi, ki = ldexp(di, -ki1), ki0 + ki1
        end
    end
    if mr == 0.0 && mi == 0.0
        return true
    elseif mi == 0.0
        md, kd = mr, kr
    elseif mr == 0.0
        md, kd = mi, ki
    else
        kd = max(kr, ki)
        md = hypot(ldexp(mr, kr - kd), ldexp(mi, ki - kd))
    end
    m1, k1 = _scaled_abs_parts(reii, imii)
    m2, k2 = _scaled_abs_parts(rejj, imjj)
    (isfinite(m1) && isfinite(m2)) || return false
    (m1 == 0.0 || m2 == 0.0) && return false
    ksum = k1 + k2
    khalf = fld(ksum, 2)
    extra = isodd(ksum) ? 1.4142135623730951 : 1.0 # sqrt(2)
    de = kd - khalf
    de > 50 && return false
    de < -100 && return true
    return ldexp(md, de) <= (1e-10 * sqrt(m1 * m2)) * extra
end

# Strict knot-level Hermitian fast-pass for ideal Galerkin assembly.
# Because F = Q(L Lᴴ)Qᴴ and (K qb pb' + Kᴴ pb qb') are Hermitian by construction, the cell stiffness
# matrix is Hermitian whenever every spline knot of G (and optional `wv_edge`) is finite, normal-scale,
# and Hermitian to 1e-14 globally and 1e-12 relative to each pair's diagonal geometric mean (100× tighter
# than per-cell `_hermitian_pair_ok`'s 1e-10). Any knot outside these bounds falls back to full 16-block
# quadrature and exact per-cell `_hermitian_pair_ok` validation.
function _mats_knots_strictly_hermitian(
    mats::MatrixSplines,
    wv_edge::Union{Nothing,Matrix{ComplexF64}},
    profiles
)::Bool
    ideal = mats.ideal
    F_y = ideal.F_spline_lower.y
    K_y = ideal.K_spline.y
    G_y = ideal.G_spline.y
    for Y in (F_y, K_y, G_y)
        @inbounds for v in Y
            (isfinite(v) && abs(real(v)) <= 1e50 && abs(imag(v)) <= 1e50) || return false
        end
    end
    @inbounds for v in profiles.q_spline.y
        (isfinite(v) && abs(v) <= 1e50) || return false
    end
    nknots, n2 = size(G_y)
    N = isqrt(n2)
    N * N == n2 || return false
    @inbounds for k in 1:nknots
        max_abs = 0.0
        for idx in 1:n2
            v = G_y[k, idx]
            a = max(abs(real(v)), abs(imag(v)))
            a > max_abs && (max_abs = a)
        end
        tol = 1e-14 * max_abs
        for j in 1:N
            gjj = G_y[k, (j - 1) * N + j]
            agjj = abs(gjj)
            abs(imag(gjj)) <= tol || return false
            2.0 * abs(imag(gjj)) <= 1e-12 * agjj || return false
            for i in (j + 1):N
                gij = G_y[k, (j - 1) * N + i]
                gji = G_y[k, (i - 1) * N + j]
                diff_ij = abs(gij - conj(gji))
                diff_ij <= tol || return false
                agii = abs(G_y[k, (i - 1) * N + i])
                d_lo = min(agii, agjj)
                if d_lo > 0.0
                    diff_ij <= 1e-12 * sqrt(agii) * sqrt(agjj) || return false
                else
                    diff_ij == 0.0 || return false
                end
            end
        end
    end
    if wv_edge !== nothing
        Nw = size(wv_edge, 1)
        Nw == size(wv_edge, 2) || return false
        max_w = 0.0
        @inbounds for v in wv_edge
            (isfinite(v) && abs(real(v)) <= 1e50 && abs(imag(v)) <= 1e50) || return false
            a = max(abs(real(v)), abs(imag(v)))
            a > max_w && (max_w = a)
        end
        tol_w = 1e-14 * max_w
        @inbounds for j in 1:Nw
            wjj = wv_edge[j, j]
            awjj = abs(wjj)
            abs(imag(wjj)) <= tol_w || return false
            2.0 * abs(imag(wjj)) <= 1e-12 * awjj || return false
            for i in (j + 1):Nw
                wij = wv_edge[i, j]
                wji = wv_edge[j, i]
                diff_ij = abs(wij - conj(wji))
                diff_ij <= tol_w || return false
                awii = abs(wv_edge[i, i])
                d_lo = min(awii, awjj)
                if d_lo > 0.0
                    diff_ij <= 1e-14 * sqrt(awii) * sqrt(awjj) || return false
                else
                    diff_ij == 0.0 || return false
                end
            end
        end
    end
    return true
end

# Typed barrier for Dirichlet fixed-column elimination so `sol[r, col] -= a * sol[c, col]`
# executes with concrete types and zero boxed ComplexF64 allocations.
@noinline function _eliminate_dirichlet_columns!(
    sol::Matrix{ComplexF64},
    bcoup::Matrix{ComplexF64},
    nonzero_fixed::Vector{Int},
    bw::Int,
    ndim::Int
)
    nsol = size(sol, 2)
    nb = 2 * bw + 1
    @inbounds for (k, c) in enumerate(nonzero_fixed)
        for off in 1:nb
            r = c + off - bw - 1
            (1 <= r <= ndim) || continue
            a = bcoup[off, k]
            iszero(a) && continue
            for col in 1:nsol
                sol[r, col] -= a * sol[c, col]
            end
        end
    end
    return nothing
end

@inline function _cell_has_fixed(cell::GalCell, fixed::BitVector, mpert::Int, np::Int)::Bool
    @inbounds for ip in 0:np, ipert in 1:mpert
        fixed[cell.map[ipert, ip+1]] && return true
    end
    return false
end

# Scatter one finished cell's stiffness block, resonant coupling, and RHS into global storage.
function _scatter_gal_cell!(
    cell::GalCell,
    cell_mat::Array{ComplexF64,4},
    M::Matrix{ComplexF64},
    sol::Matrix{ComplexF64},
    fixed::BitVector,
    fidx::Vector{Int},
    bcoup::Matrix{ComplexF64},
    bw::Int,
    kl::Int,
    offset::Int,
    mpert::Int,
    np::Int,
    full::Bool,
    lower_only::Bool,
    isol::Int
)
    res = cell.etype == GCT_RES || cell.etype == GCT_EXT
    if full
        @inbounds for ip in 0:np, ipert in 1:mpert
            i = cell.map[ipert, ip+1]
            for jp in 0:np, jpert in 1:mpert
                j = cell.map[jpert, jp+1]
                M[offset+i-j, j] += cell_mat[ipert, jpert, ip+1, jp+1]
            end
            if res
                j = cell.emap
                e = cell.emat[ipert, ip+1]
                M[offset+i-j, j] += e
                M[offset+j-i, i] += conj(e)
            end
        end
        res && (@inbounds M[offset, cell.emap] += cell.ediag)
    elseif lower_only
        # Interior non-boundary cell with strictly Hermitian lower-triangle `cell_mat` and no fixed DOFs.
        @inbounds for jp in 0:np
            for jpert in 1:mpert
                jj = cell.map[jpert, jp+1]
                for ipert in jpert:mpert
                    ii = cell.map[ipert, jp+1]
                    ii - jj <= kl || error("gal_stream_arrays!: compact band overflow i-j=$(ii-jj) > kl=$kl")
                    M[1+ii-jj, jj] += cell_mat[ipert, jpert, jp+1, jp+1]
                end
            end
            for ip in (jp+1):np
                for jpert in 1:mpert
                    jj = cell.map[jpert, jp+1]
                    for ipert in 1:mpert
                        ii = cell.map[ipert, ip+1]
                        ii - jj <= kl || error("gal_stream_arrays!: compact band overflow i-j=$(ii-jj) > kl=$kl")
                        M[1+ii-jj, jj] += cell_mat[ipert, jpert, ip+1, jp+1]
                    end
                end
            end
        end
    else
        @inbounds for jp in 0:np, ip in 0:np, jpert in 1:mpert, ipert in 1:mpert
            ii = cell.map[ipert, ip+1]
            jj = cell.map[jpert, jp+1]
            v = cell_mat[ipert, jpert, ip+1, jp+1]
            if fixed[ii]
                continue
            elseif fixed[jj]
                k = fidx[jj]
                if k != 0
                    off = ii - jj + bw + 1
                    (1 <= off <= 2 * bw + 1) ||
                        error("gal_stream_arrays!: fixed-column coupling out of band")
                    bcoup[off, k] += v
                end
            elseif ii >= jj
                ii - jj <= kl ||
                    error("gal_stream_arrays!: compact band overflow i-j=$(ii-jj) > kl=$kl")
                M[1+ii-jj, jj] += v
            end
        end
        if res
            @inbounds for ip in 0:np, ipert in 1:mpert
                i = cell.map[ipert, ip+1]
                j = cell.emap
                e = cell.emat[ipert, ip+1]
                if !fixed[i]
                    if !fixed[j]
                        if i > j
                            i - j <= kl ||
                                error("gal_stream_arrays!: compact band overflow i-j=$(i-j) > kl=$kl")
                            M[1+i-j, j] += e
                        elseif i < j
                            j - i <= kl ||
                                error("gal_stream_arrays!: compact band overflow j-i=$(j-i) > kl=$kl")
                            M[1+j-i, i] += conj(e)
                        else
                            M[1, i] += e + conj(e)
                        end
                    else
                        k = fidx[j]
                        if k != 0
                            off = i - j + bw + 1
                            (1 <= off <= 2 * bw + 1) ||
                                error("gal_stream_arrays!: fixed-column coupling out of band")
                            bcoup[off, k] += e
                        end
                    end
                elseif !fixed[j]
                    k = fidx[i]
                    if k != 0
                        off = j - i + bw + 1
                        (1 <= off <= 2 * bw + 1) ||
                            error("gal_stream_arrays!: fixed-column coupling out of band")
                        bcoup[off, k] += conj(e)
                    end
                end
            end
            @inbounds fixed[cell.emap] || (M[1, cell.emap] += cell.ediag)
        end
    end

    if isol > 0
        @inbounds for ip in 0:np, ipert in 1:mpert
            sol[cell.map[ipert, ip+1], isol] += cell.rhs[ipert, ip+1]
        end
        if res
            @inbounds sol[cell.emap, isol] += cell.erhs
        end
    end
    return nothing
end

# Assemble all cells of one interval `ising`, using task-local buffers so intervals can run in
# parallel via `:greedy` threading with zero shared mutable scratch or Core.Box captures. When
# `defer_boundaries=true`, the left/right shared boundary cells save their `cell_mat` into
# `bdy_left_mat`/`bdy_right_mat` for deterministic post-loop scatter into `M`/`sol`.
function _assemble_gal_interval!(
    ws::GalWorkspace,
    ctrl::ForceFreeStatesControl,
    profiles,
    mats::MatrixSplines,
    intr::ForceFreeStatesInternal,
    asymps::Vector{GalSingAsymp},
    sings::Vector{SingType},
    nn::Int,
    wv_edge::Union{Nothing,Matrix{ComplexF64}},
    M::Matrix{ComplexF64},
    sol::Matrix{ComplexF64},
    fixed::BitVector,
    fidx::Vector{Int},
    bcoup::Matrix{ComplexF64},
    bw::Int,
    offset::Int,
    full::Bool,
    strict_hermitian::Bool,
    nodes::Vector{Float64},
    weights::Vector{Float64},
    isol_row::Vector{Int},
    ising::Int,
    msing::Int,
    ncoil::Int,
    defer_boundaries::Bool,
    cell_mat::Array{ComplexF64,4},
    bdy_left_mat::Array{ComplexF64,4},
    bdy_right_mat::Array{ComplexF64,4},
    Fbuf::Matrix{ComplexF64},
    Kbuf::Matrix{ComplexF64},
    Gbuf::Matrix{ComplexF64},
    sf_buf::Vector{Float64},
    cache::GalFGKCache,
    rscratch::GalResonantScratch
)::Bool
    mpert = intr.numpert_total
    np = ws.np
    nx = ws.nx
    kl = ws.kl
    ok = true
    qhint = Ref(1)
    mhint = Ref(1)
    cache.valid = false
    cells = ws.intvl[ising+1].cells

    for ix in 1:nx
        cell = cells[ix]
        is_axis_cell = (ising == 0 && ix == 1)
        is_edge_cell = (ising == msing && ix == nx)
        has_fixed = _cell_has_fixed(cell, fixed, mpert, np)
        need_upper = full || !strict_hermitian || (cell.etype != GCT_NONE) || is_axis_cell || is_edge_cell || has_fixed
        use_herm_quad = !need_upper

        gal_gauss_quad!(cell, mats, profiles, intr, nodes, weights, is_edge_cell;
            cell_mat=cell_mat, Fbuf=Fbuf, Kbuf=Kbuf, Gbuf=Gbuf, sf_buf=sf_buf,
            qhint=qhint, hint=mhint, cache=cache,
            hermitian=use_herm_quad, fill_upper=false)
        if cell.etype == GCT_RES
            gal_resonant!(cell, ising, mats, profiles, intr, asymps, sings, nn,
                ctrl.algorithm.tol, ctrl.algorithm.gnstep, intr.verbose; scratch=rscratch)
        elseif cell.etype == GCT_EXT || cell.etype == GCT_EXT1 || cell.etype == GCT_EXT2
            gal_extension!(cell, ising, mats, profiles, intr, asymps, sings, nn, nodes, weights;
                mat=cell_mat, Fbuf=Fbuf, Kbuf=Kbuf, Gbuf=Gbuf, sf_buf=sf_buf,
                qhint=qhint, hint=mhint)
        end

        # Boundary conditions on the boundary cells, exactly as gal_set_boundary! did on cell.mat.
        if is_axis_cell
            cell_mat[:, :, 1, :] .= 0
            @inbounds for idx in 1:mpert
                cell_mat[idx, idx, 1, 1] = 1
            end
        end
        if is_edge_cell
            if ncoil > 0 || wv_edge === nothing
                cell_mat[:, :, 4, :] .= 0
                @inbounds for idx in 1:mpert
                    cell_mat[idx, idx, 4, 4] = 1
                end
            elseif wv_edge !== nothing
                @views cell_mat[:, :, 4, 4] .+= wv_edge
            end
        end

        res = cell.etype == GCT_RES || cell.etype == GCT_EXT
        if !full
            if res
                isfinite(cell.ediag) || (ok = false)
                @inbounds for v in cell.emat
                    isfinite(v) || (ok = false)
                end
            end
            if strict_hermitian
                # Lower-triangle finiteness guard (knots were pre-verified strictly Hermitian to 1e-14).
                @inbounds for jp in 0:np
                    for jpert in 1:mpert, ipert in jpert:mpert
                        isfinite(cell_mat[ipert, jpert, jp+1, jp+1]) || (ok = false)
                    end
                    for ip in (jp+1):np, jpert in 1:mpert, ipert in 1:mpert
                        isfinite(cell_mat[ipert, jpert, ip+1, jp+1]) || (ok = false)
                    end
                end
            else
                # Full exact per-cell finiteness and Hermiticity fallback.
                @inbounds for jp in 0:np, ip in 0:np
                    for jpert in 1:mpert, ipert in 1:mpert
                        isfinite(cell_mat[ipert, jpert, ip+1, jp+1]) || (ok = false)
                    end
                end
                @inbounds for jp in 0:np, ip in 0:np, jpert in 1:mpert, ipert in 1:mpert
                    ii = cell.map[ipert, ip+1]
                    jj = cell.map[jpert, jp+1]
                    (ii > jj && !fixed[ii] && !fixed[jj]) || continue
                    _hermitian_pair_ok(cell_mat[ipert, jpert, ip+1, jp+1],
                        cell_mat[jpert, ipert, jp+1, ip+1],
                        cell_mat[ipert, ipert, ip+1, ip+1],
                        cell_mat[jpert, jpert, jp+1, jp+1]) || (ok = false)
                end
            end
        end

        if defer_boundaries && ix == 1 && ising > 0
            copyto!(bdy_left_mat, cell_mat)
        elseif defer_boundaries && ix == nx && ising < msing
            copyto!(bdy_right_mat, cell_mat)
        else
            lower_only = use_herm_quad && !need_upper
            _scatter_gal_cell!(cell, cell_mat, M, sol, fixed, fidx, bcoup, bw, kl, offset,
                mpert, np, full, lower_only, isol_row[ix])
        end
    end
    return ok
end

"""
    gal_stream_arrays!(ws, ctrl, equil, mats, intr, asymps, sings, nn, wv_edge,
                       M, sol, fixed, cell_mat, full) -> ok

Streamed replacement for `gal_make_arrays!`: build one cell at a time in the shared `cell_mat` scratch,
apply the resonant/extension and boundary terms, then scatter directly into either the compact lower
Hermitian band `M` (`full=false`, `kl+1 × ndim`) or the full LAPACK band (`full=true`, `3kl+1 × ndim`)
and the RHS `sol`. `ok` is `false` when a cell block is nonfinite or (for two free DOFs) not Hermitian,
or when a compact fixed-column coupling cannot be represented. No per-cell stiffness matrices are stored.
"""
function gal_stream_arrays!(ws::GalWorkspace, ctrl::ForceFreeStatesControl, equil, mats::MatrixSplines,
    intr::ForceFreeStatesInternal, asymps::Vector{GalSingAsymp}, sings::Vector{SingType},
    nn::Int, wv_edge::Union{Nothing,Matrix{ComplexF64}}, M::Matrix{ComplexF64},
    sol::Matrix{ComplexF64}, fixed::BitVector, cell_mat::Array{ComplexF64,4}, full::Bool)

    mpert = intr.numpert_total
    np = ws.np
    nx = ws.nx
    msing = length(ws.intvl) - 1
    profiles = equil.profiles
    ncoil = ws.nsol - 2 * msing
    offset = full ? ws.kl + ws.ku + 1 : 1
    nodes, weights = gausslobatto(ws.nq + 1)

    fill!(M, 0)
    fill!(sol, 0)

    fixed_cols = findall(fixed)
    # Only prescribed fixed values that can be nonzero need a coupling matrix.  Axis fixed rows
    # (and every fixed row without rpec) have zero RHS; with rpec the unit coil sources make only
    # the edge value DOFs nonzero.  Store their couplings as a band around each fixed column
    # instead of a dense (ndim × nfixed) block (~55 MiB for the example).
    nonzero_fixed = if ncoil > 0
        emap = ws.intvl[msing+1].cells[nx].map
        Int[emap[ipert, 4] for ipert in 1:mpert]
    else
        Int[]
    end
    fidx = zeros(Int, ws.ndim)
    for (k, c) in enumerate(nonzero_fixed)
        fidx[c] = k
    end
    bw = ws.kl + mpert
    bcoup = isempty(nonzero_fixed) ? Matrix{ComplexF64}(undef, 0, 0) :
        zeros(ComplexF64, 2 * bw + 1, length(nonzero_fixed))

    # Precompute each cell's RHS column index in exact serial order so intervals can assemble in parallel.
    cell_isol = [zeros(Int, nx) for _ in 0:msing]
    isol_cur = 0
    for ising in 0:msing
        cells = ws.intvl[ising+1].cells
        row = cell_isol[ising+1]
        for ix in 1:nx
            cell = cells[ix]
            cell.etype == GCT_NONE && continue
            if cell.etype == GCT_EXT2 && cell.extra == GAL_SIDE_LEFT
                isol_cur += 1
            elseif cell.etype == GCT_RES && cell.extra == GAL_SIDE_RIGHT
                isol_cur += 1
            end
            row[ix] = isol_cur
        end
    end

    strict_hermitian = !full && _mats_knots_strictly_hermitian(mats, wv_edge, profiles)
    ok = true

    if Utilities._use_threads() && msing >= 1 && nx >= 3
        # Warm matrix spline lazy transposes once serially before spawning parallel interval tasks.
        warm_buf = Vector{ComplexF64}(undef, mpert * mpert)
        warm_x = ws.intvl[1].cells[1].x[1]
        mats.ideal.F_spline_lower(warm_buf, warm_x; hint=Ref(1))
        mats.ideal.K_spline(warm_buf, warm_x; hint=Ref(1))
        mats.ideal.G_spline(warm_buf, warm_x; hint=Ref(1))

        bdy_left_mats = [ising > 0 ? Array{ComplexF64,4}(undef, mpert, mpert, np + 1, np + 1) :
                         Array{ComplexF64,4}(undef, 0, 0, 0, 0) for ising in 0:msing]
        bdy_right_mats = [ising < msing ? Array{ComplexF64,4}(undef, mpert, mpert, np + 1, np + 1) :
                          Array{ComplexF64,4}(undef, 0, 0, 0, 0) for ising in 0:msing]
        interval_ok = fill(true, msing + 1)

        Threads.@threads :greedy for ising in 0:msing
            t_cell_mat = Array{ComplexF64,4}(undef, mpert, mpert, np + 1, np + 1)
            t_Fbuf = Matrix{ComplexF64}(undef, mpert, mpert)
            t_Kbuf = Matrix{ComplexF64}(undef, mpert, mpert)
            t_Gbuf = Matrix{ComplexF64}(undef, mpert, mpert)
            t_sf = Vector{Float64}(undef, mpert)
            t_cache = GalFGKCache(mpert)
            t_rscr = GalResonantScratch(mpert, np)
            interval_ok[ising+1] = _assemble_gal_interval!(
                ws, ctrl, profiles, mats, intr, asymps, sings, nn, wv_edge,
                M, sol, fixed, fidx, bcoup, bw, offset, full, strict_hermitian,
                nodes, weights, cell_isol[ising+1], ising, msing, ncoil, true,
                t_cell_mat, bdy_left_mats[ising+1], bdy_right_mats[ising+1],
                t_Fbuf, t_Kbuf, t_Gbuf, t_sf, t_cache, t_rscr)
        end
        ok = all(interval_ok)

        # Scatter deferred shared interval-boundary cells in exact 0:msing order.
        for ising in 0:msing
            cells = ws.intvl[ising+1].cells
            row = cell_isol[ising+1]
            if ising > 0
                c_left = cells[1]
                lower_only = !full && strict_hermitian && (c_left.etype == GCT_NONE) &&
                    !_cell_has_fixed(c_left, fixed, mpert, np)
                _scatter_gal_cell!(c_left, bdy_left_mats[ising+1], M, sol, fixed, fidx, bcoup, bw,
                    ws.kl, offset, mpert, np, full, lower_only, row[1])
            end
            if ising < msing
                c_right = cells[nx]
                lower_only = !full && strict_hermitian && (c_right.etype == GCT_NONE) &&
                    !_cell_has_fixed(c_right, fixed, mpert, np)
                _scatter_gal_cell!(c_right, bdy_right_mats[ising+1], M, sol, fixed, fidx, bcoup, bw,
                    ws.kl, offset, mpert, np, full, lower_only, row[nx])
            end
        end
    else
        Fbuf = Matrix{ComplexF64}(undef, mpert, mpert)
        Kbuf = Matrix{ComplexF64}(undef, mpert, mpert)
        Gbuf = Matrix{ComplexF64}(undef, mpert, mpert)
        sf_buf = Vector{Float64}(undef, mpert)
        cache = GalFGKCache(mpert)
        rscratch = GalResonantScratch(mpert, np)
        empty_bdy = Array{ComplexF64,4}(undef, 0, 0, 0, 0)
        for ising in 0:msing
            ok &= _assemble_gal_interval!(
                ws, ctrl, profiles, mats, intr, asymps, sings, nn, wv_edge,
                M, sol, fixed, fidx, bcoup, bw, offset, full, strict_hermitian,
                nodes, weights, cell_isol[ising+1], ising, msing, ncoil, false,
                cell_mat, empty_bdy, empty_bdy,
                Fbuf, Kbuf, Gbuf, sf_buf, cache, rscratch)
        end
    end

    # rpec coil unit sources: identity edge rows, RHS = 1 at the edge-value DOF.
    if ncoil > 0
        edge_cell_map = ws.intvl[msing+1].cells[nx].map
        for ipert in 1:mpert
            sol[edge_cell_map[ipert, 4], 2*msing+ipert] = 1
        end
    end

    if !full
        # Any fixed row outside `nonzero_fixed` must have a zero RHS; otherwise the compact
        # prescribed-column elimination below cannot represent it, and the full-band LU fallback
        # must take over (it solves with identity fixed rows directly).
        if length(nonzero_fixed) < length(fixed_cols)
            @inbounds for c in fixed_cols
                fidx[c] != 0 && continue
                for col in 1:size(sol, 2)
                    if !iszero(sol[c, col])
                        ok = false
                        break
                    end
                end
                ok || break
            end
        end

        # Dirichlet-column elimination for nonzero prescribed values (rpec edge), matching
        # gal_cholesky_solve!: sol[free] -= A[free, fixed] · sol[fixed].
        if !isempty(nonzero_fixed)
            _eliminate_dirichlet_columns!(sol, bcoup, nonzero_fixed, bw, ws.ndim)
        end
        for c in fixed_cols
            M[1, c] = 1
        end
    end
    return ok
end

"""
    gal_assemble_mat!(ws, mpert)

Scatter every cell's `mat`/`emat`/`ediag` into the full-band global matrix `ws.mat`
(`offset = kl+ku+1`). Port of `gal_assemble_mat` (gal.f); kept for the full-band fallback and direct
callers, while `gal_stream_arrays!` is the allocation-free assembly used by `galerkin_solve`.
"""
function gal_assemble_mat!(ws::GalWorkspace, mpert::Int)
    np = ws.np
    msing = length(ws.intvl) - 1
    offset = ws.kl + ws.ku + 1

    for ising in 0:msing
        for cell in ws.intvl[ising+1].cells
            res = cell.etype == GCT_RES || cell.etype == GCT_EXT
            for ip in 0:np, ipert in 1:mpert
                i = cell.map[ipert, ip+1]
                # nonresonant stiffness
                for jp in 0:np, jpert in 1:mpert
                    j = cell.map[jpert, jp+1]
                    ws.mat[offset+i-j, j] += cell.mat[ipert, jpert, ip+1, jp+1]
                end
                # resonant coupling (res/ext only)
                if res
                    j = cell.emap
                    e = cell.emat[ipert, ip+1]
                    ws.mat[offset+i-j, j] += e
                    ws.mat[offset+j-i, i] += conj(e)
                end
            end
            if res
                ws.mat[offset, cell.emap] += cell.ediag
            end
        end
    end
    return ws
end

"""
    gal_assemble_rhs!(ws, mpert)

Scatter every cell's `rhs`/`erhs` into the global RHS `ws.rhs`. Port of `gal_assemble_rhs`
(gal.f). A new RHS column (`isol`) begins at each big-solution driver: an `ext2`-left cell or a
`res`-right cell.
"""
function gal_assemble_rhs!(ws::GalWorkspace, mpert::Int)
    np = ws.np
    msing = length(ws.intvl) - 1
    isol = 0
    for ising in 0:msing
        for cell in ws.intvl[ising+1].cells
            cell.etype == GCT_NONE && continue
            if cell.etype == GCT_EXT2 && cell.extra == GAL_SIDE_LEFT
                isol += 1
            elseif cell.etype == GCT_RES && cell.extra == GAL_SIDE_RIGHT
                isol += 1
            end
            for ip in 0:np, ipert in 1:mpert
                imap = cell.map[ipert, ip+1]
                ws.rhs[imap, isol] += cell.rhs[ipert, ip+1]
            end
            if cell.etype == GCT_EXT || cell.etype == GCT_RES
                ws.rhs[cell.emap, isol] += cell.erhs
            end
        end
    end
    return ws
end

"""
    gal_set_boundary!(ws, mpert, wv_edge)

Apply the axis (`u(0)=0` identity) and edge boundary conditions to the boundary cells' `mat`, plus the
rpec coil-source RHS injection, before global assembly. Port of `gal_set_boundary` (gal.f). The edge
branch is one of:

  - rpec (`ncoil = ws.nsol - 2*msing > 0`): identity edge and a unit source at the edge value DOF of coil
    column `2*msing+ipert` for each poloidal mode `ipert`. `gal_assemble_rhs!` only fills columns
    `1:2*msing`, so the injection is not clobbered.
  - free boundary (`wv_edge !== nothing`): add the vacuum block `wvac·psio²` at the edge value DOF.
  - fixed boundary (else): identity edge.
"""
function gal_set_boundary!(ws::GalWorkspace, mpert::Int, wv_edge::Union{Nothing,Matrix{ComplexF64}})
    msing = length(ws.intvl) - 1
    ncoil = ws.nsol - 2 * msing

    # axis u(0): first cell of interval 0, Hermite value DOF ip=0 (Julia index 1)
    cell = ws.intvl[1].cells[1]
    cell.mat[:, :, 1, :] .= 0
    for idx in 1:mpert
        cell.mat[idx, idx, 1, 1] = 1
    end

    # edge u(1): last cell of last interval, edge-value DOF ip=3 (Julia index 4, see gauss_quad swap)
    cell = ws.intvl[msing+1].cells[ws.nx]
    if ncoil > 0
        # rpec: identity edge + unit coil sources (gal.f)
        cell.mat[:, :, 4, :] .= 0
        for idx in 1:mpert
            cell.mat[idx, idx, 4, 4] = 1
        end
        for ipert in 1:mpert
            ws.rhs[cell.map[ipert, 4], 2*msing+ipert] = 1
        end
    elseif wv_edge !== nothing
        # free boundary: vacuum block wvac·psio² (gal.f)
        @views cell.mat[:, :, 4, 4] .+= wv_edge
    else
        # fixed boundary: identity edge (gal.f)
        cell.mat[:, :, 4, :] .= 0
        for idx in 1:mpert
            cell.mat[idx, idx, 4, 4] = 1
        end
    end
    return ws
end
