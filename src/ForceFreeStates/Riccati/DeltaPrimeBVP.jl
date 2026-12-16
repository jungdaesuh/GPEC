# STRIDE global boundary-value problem: Delta-prime matrix assembly, solve, PEST-3 decomposition.

# Relative difference between the two plasma response matrices above which `compute_delta_prime_matrix` warns.
const DELTA_PRIME_RESPONSE_MISMATCH = 1e-6
# Integration tolerance times the size of the big solution against the small one at the crossing distance, above which
# the small solution of a surface is not resolved.
const UNRESOLVED_SMALL_SOLUTION = 1.0

# In a short chain of surfaces, LAPACK's band storage (9N - 2 rows) can be
# wider than the reduced system. Keep the original pivot order in this regime
# to avoid amplifying elimination roundoff in the edge response. Limit each
# dense ComplexF64 matrix to 4 MiB even for a single, high-order crossing.
_use_dense_bvp(msing::Int, N::Int) =
    (2 + 2 * msing) * N <= 9 * N - 2 && (2 + 4 * msing) * N <= 512

"""
    warn_unresolved_surfaces(bases, surfaces, rtol)

Warn for each crossed surface whose big asymptotic solution exceeds its small one, at the crossing distance, by more
than the integration tolerance `rtol` resolves, so that Δ' and the outer solutions there are unreliable. `bases` is
from `asymptotic_bases`; `surfaces` are the singular surfaces it indexes.
"""
function warn_unresolved_surfaces(bases::AbstractDict, surfaces::Vector{SingType}, rtol::Float64)
    for ising in sort!(collect(keys(bases)))
        ising <= length(surfaces) || continue
        alpha = maximum(real, bases[ising].left_series.alpha)
        ratio = bases[ising].dpsi^(-2 * alpha)
        rtol * ratio > UNRESOLVED_SMALL_SOLUTION &&
            @warn "Riccati: at the rational surface ψ = $(@sprintf("%.4f", surfaces[ising].psifac)) (m = $(join(surfaces[ising].m, ", "))) the big solution is " *
                  "$(@sprintf("%.1e", ratio)) times the small one at the crossing distance (Mercier exponent α = $(@sprintf("%.2f", alpha))), more than " *
                  "eulerlagrange_tolerance = $rtol resolves. Δ' and the outer solutions at this surface are unreliable."
    end
end

"""
    compute_delta_prime_matrix(intr, propagators, chunks, axis_state; wv=nothing, wp=nothing, psio=0.0, extended_precision=false) -> (delta_prime, coefficients)

Solve the STRIDE boundary-value problem for the inter-surface Δ' matrix
[Glasser & Kolemen 2018, Phys. Plasmas 25, 082502, Eq. 37].

### Arguments

  - `intr`: Read for its mode space and singular surfaces.
  - `propagators`, `chunks`, `axis_state`: From `riccati_eulerlagrange_integration`.
  - `wv`: Singfac-scaled vacuum response for the edge condition `wp + wv = 0`; `nothing` puts a conducting wall there.
  - `wp`: The run's plasma response, used only as a check: a warning is issued when the edge momentum of the Δ_EF
    solve differs from it by more than `DELTA_PRIME_RESPONSE_MISMATCH`.
  - `psio`: Poloidal flux normalization.
  - `extended_precision`: Solve in `Complex{Double64}`.

### Returns

  - `delta_prime`: A [`DeltaPrimeData`](@ref) whose `coil` is Δ_EF (empty without `wv`).
  - `coefficients`: The BVP's solution vectors, one column per solution: the 2·msing Δ' solves, side-major, then the
    N of Δ_EF. Input of `outer_solution_basis`; `nothing` without `wv`.

Both are `nothing` when no surface is crossed or, with a warning, when a surface carries more than one resonant mode.
"""
function compute_delta_prime_matrix(
    intr::ForceFreeStatesInternal,
    propagators::Vector{ChunkPropagator},
    chunks::Vector{IntegrationChunk},
    axis_state::Matrix{ComplexF64};
    wv::Union{Nothing,Matrix{ComplexF64}}=nothing,
    wp::Union{Nothing,Matrix{ComplexF64}}=nothing,
    psio::Float64=0.0,
    extended_precision::Bool=false
)
    intr.msing == 0 && return nothing, nothing
    _has_unsupported_multi_resonance(intr) && return nothing, nothing

    sing, i_crossings, msing = _select_active_surfaces(intr, chunks)
    msing == 0 && return nothing, nothing
    N = intr.numpert_total
    ipert_all = [1 + sing[j].m[1] - intr.mlow + (sing[j].n[1] - intr.nlow) * intr.mpert for j in 1:msing]

    uShootR, uShootL = _shooting_matrices(propagators, chunks, i_crossings)
    uAxis = Matrix(qr(axis_state).Q)[:, 1:N]

    # Δ_EF: needs a vacuum edge in the assembled matrix.
    delta_ef = Matrix{ComplexF64}(undef, 0, 0)
    delta_ef_solutions = nothing
    if extended_precision || _use_dense_bvp(msing, N)
        M, col_edge = _assemble_bvp(uShootR, uShootL, uAxis, ipert_all, msing, N, wv, psio)
        if wv !== nothing
            delta_ef, delta_ef_solutions = _solve_bvp_delta_ef(M, col_edge, msing, N, ipert_all)
        end
        # The raw side-major D' (Fortran gal_write_delta layout) feeds `pest3_decompose`; Riccati leaves the blocks unfilled.
        delta_prime, delta_prime_raw, delta_prime_solutions = _solve_bvp_and_combine_pest3(M, msing, N, ipert_all, extended_precision)
    else
        delta_ef, delta_ef_solutions, delta_prime, delta_prime_raw, delta_prime_solutions = Utilities.with_blas_threads(1) do
            bvp = _assemble_bvp_banded(uShootR, uShootL, uAxis, ipert_all, msing, N, wv, psio)
            def_mat = Matrix{ComplexF64}(undef, 0, 0)
            def_sol = nothing
            if wv !== nothing
                def_mat, def_sol = _solve_bvp_banded_delta_ef(bvp)
            end
            dp_mat, dp_raw, dp_sol = _solve_bvp_banded_pest3(bvp)
            return def_mat, def_sol, dp_mat, dp_raw, dp_sol
        end
    end

    if wv !== nothing && wp !== nothing
        # Unit edge displacement, so the edge U₂ is the plasma response times ψ₀².
        wp_bvp = uShootR[msing][(N+1):(2N), :] * delta_ef_solutions[_col_right(msing, N), :] ./ psio^2
        mismatch = norm(wp_bvp - wp) / norm(wp)
        if mismatch > DELTA_PRIME_RESPONSE_MISMATCH
            @warn "Riccati: the plasma response from the Δ' system differs from the axis-to-edge one by $(@sprintf("%.1e", mismatch)) " *
                  "(relative), so the chunk propagators have lost accuracy. Raise [Riccati] nchunks (now $(length(chunks)) chunks); " *
                  "beyond about 150 poloidal harmonics also set extended_precision_bvp."
        end
    end
    coefficients = wv === nothing ? nothing : [delta_prime_solutions delta_ef_solutions]
    return DeltaPrimeData(delta_prime, delta_prime_raw, delta_ef, nothing, nothing, nothing), coefficients
end

# Column index helpers for the BVP matrix. j is the 1-based singular-surface index,
# N is numpert_total. Layout: c_axis(N), c_left[1](2N), c_right[1](2N), ..., c_edge(N).
_col_left(j::Int, N::Int) = (N+4N*(j-1)+1):(N+4N*(j-1)+2N)
_col_right(j::Int, N::Int) = (N+4N*(j-1)+2N+1):(N+4N*j)

# True (with a warning) if any surface carries more than one resonant (m, n), which the BVP does not handle.
function _has_unsupported_multi_resonance(intr::ForceFreeStatesInternal)
    msing = intr.msing
    n_res_per_surface = [length(intr.sing[j].m) for j in 1:msing]
    any(>(1), n_res_per_surface) || return false
    offenders = [(j, intr.sing[j].m, intr.sing[j].n) for j in 1:msing if n_res_per_surface[j] > 1]
    @warn "compute_delta_prime_matrix: skipping inter-surface Δ' BVP because some surfaces carry more than one resonant mode " *
          "(multi-n collision; generalization tracked as follow-up). " *
          "Per-surface Δ' is unaffected. Multi-resonance surfaces: $offenders"
    return true
end

# Map BVP surface index (1:msing_active) → intr.sing index using chunk.ising. Surfaces
# may be excluded at either end (below qlow or beyond psilim); each crossing chunk
# records its original surface index. Returns (sing alias, i_crossings, msing_active).
function _select_active_surfaces(intr::ForceFreeStatesInternal, chunks::Vector{IntegrationChunk})
    msing = intr.msing
    i_crossings = findall(c -> c.needs_crossing, chunks)
    sing_indices = [chunks[ic].ising for ic in i_crossings]
    msing_active = length(i_crossings)
    if msing_active < msing
        excluded = setdiff(1:msing, sing_indices)
        excluded_ms = [intr.sing[j].m for j in excluded]
        @debug "compute_delta_prime_matrix: $msing singular surfaces, $msing_active crossed (excluded: m=$excluded_ms)"
    end
    sing = [intr.sing[si] for si in sing_indices]
    return sing, i_crossings, msing_active
end

# Shooting matrices of the BVP [Glasser & Kolemen 2018, Phys. Plasmas 25, 082502, Eqs. 33-35]: `uShootR[j]` and
# `uShootL[j]` map the asymptotic coefficients right and left of surface j to the state at the matching point
# toward the next and the previous surface.
function _shooting_matrices(propagators::Vector{ChunkPropagator}, chunks::Vector{IntegrationChunk}, i_crossings::Vector{Int})
    msing = length(i_crossings)
    matrix(i) = [propagators[i].u[:, :, 1]; propagators[i].u[:, :, 2]]
    uShootR = Vector{Matrix{ComplexF64}}(undef, msing)
    uShootL = Vector{Matrix{ComplexF64}}(undef, msing)
    for j in 1:msing
        # The chunk after the surface starts from the right basis; the rest multiply on.
        range_R = _midpoint_shoot_range(chunks, i_crossings, j, msing; side=:right)
        uShootR[j] = foldl((X, i) -> matrix(i) * X, range_R[2:end]; init=matrix(first(range_R)))
        # The crossing chunk carries the left basis back to its start; forward chunks before it are inverted.
        range_L = j == 1 ? (1:0) : _midpoint_shoot_range(chunks, i_crossings, j, msing; side=:left)
        uShootL[j] = foldl((X, i) -> matrix(i) \ X, reverse(range_L); init=matrix(i_crossings[j]))
    end
    return uShootR, uShootL
end

# Chunk range from surface j to the ψ midpoint toward the next surface (`:right`; the edge for
# j == msing) or from the midpoint after surface j-1 to surface j (`:left`). The ψ midpoint, not the
# chunk-index midpoint, matches Fortran since chunks pack tighter near singularities.
function _midpoint_shoot_range(chunks::Vector{IntegrationChunk}, i_crossings::Vector{Int},
    j::Int, msing::Int; side::Symbol)
    if side === :right
        j == msing && return (i_crossings[msing]+1):length(chunks)
        chunk_start = i_crossings[j] + 1
        chunk_end = i_crossings[j+1] - 1
    else  # :left, j >= 2
        chunk_start = i_crossings[j-1] + 1
        chunk_end = i_crossings[j] - 1
    end
    psi_mid_target = (chunks[chunk_start].psi_start + chunks[chunk_end].psi_end) / 2
    i_mid_inter = chunk_start
    for ic in chunk_start:(chunk_end-1)
        if chunks[ic].psi_end >= psi_mid_target
            i_mid_inter = ic
            break
        end
        i_mid_inter = ic
    end
    return side === :right ? (chunk_start:i_mid_inter) : ((i_mid_inter+1):chunk_end)
end

# Assemble the BVP matrix M with the axis matched to the axis-regular solutions `uAxis` at the start of the first
# crossing chunk. Fortran-matched layout, nMat = (2 + 4·msing)·N. Returns (M, col_edge).
function _assemble_bvp(uShootR::Vector{Matrix{ComplexF64}},
    uShootL::Vector{Matrix{ComplexF64}},
    uAxis::Matrix{ComplexF64}, ipert_all::Vector{Int},
    msing::Int, N::Int,
    wv::Union{Nothing,Matrix{ComplexF64}}, psio::Float64)
    # STRIDE global BVP block structure [Glasser & Kolemen 2018, Phys. Plasmas 25, 082502, Eq. 37].
    nMat = (2 + 4 * msing) * N
    col_axis = 1:N
    col_edge = (nMat-N+1):nMat
    M = zeros(ComplexF64, nMat, nMat)

    # Axis matching: uShootL[1] · c_left[1] = uAxis · c_axis  (2N equations)
    M[1:2N, _col_left(1, N)] .= uShootL[1]
    M[1:2N, col_axis] .= -uAxis
    row_offset = 2N

    for j in 1:msing
        ipert_j = ipert_all[j]
        # Crossing: non-resonant modes continuity (asymptotic basis = identity)
        for i in 1:2N
            if i != ipert_j && i != ipert_j + N
                row_offset += 1
                M[row_offset, _col_left(j, N)[i]] = 1
                M[row_offset, _col_right(j, N)[i]] = -1
            end
        end

        junc_rows = (row_offset+1):(row_offset+2N)
        if j < msing
            # Midpoint matching between consecutive surfaces
            M[junc_rows, _col_right(j, N)] .= -uShootR[j]
            M[junc_rows, _col_left(j + 1, N)] .= uShootL[j+1]
        else
            # Edge junction
            M[junc_rows, _col_right(msing, N)] .= uShootR[msing]
            if wv !== nothing
                M[junc_rows[1:N], col_edge] .= -I(N)
                M[junc_rows[(N+1):end], col_edge] .= wv .* psio^2
            else
                M[junc_rows[(N+1):end], col_edge] .= -I(N)
            end
        end
        row_offset = last(junc_rows)
    end

    # Driving rows: set big-solution coefficient = 1 at each surface (asymptotic basis)
    for j in 1:msing
        ipert_j = ipert_all[j]
        row_offset += 1
        M[row_offset, _col_left(j, N)[ipert_j]] = 1
        row_offset += 1
        M[row_offset, _col_right(j, N)[ipert_j]] = 1
    end
    @assert row_offset == nMat "Row count mismatch: expected $nMat, got $row_offset"
    return M, col_edge
end

# Δ_EF (2·msing × N): the small-solution coefficient at each surface side per unit displacement of each edge mode,
# from the BVP with its edge fixed. Also returns the N solution vectors.
function _solve_bvp_delta_ef(M::Matrix{ComplexF64}, col_edge, msing::Int, N::Int, ipert_all::Vector{Int})
    nMat = size(M, 1)
    bot = (nMat-2msing-N+1):(nMat-2msing)   # Eq. (38) bottom rows, carrying the W_V block
    Mc = copy(M)
    Mc[bot, :] .= 0
    Mc[bot, col_edge] .= I(N)               # Dirichlet edge: the edge coefficients equal the source
    B = zeros(ComplexF64, nMat, N)
    B[bot, :] .= I(N)                       # unit displacement, one column per edge poloidal mode
    X = lu!(Mc) \ B
    delta_ef = zeros(ComplexF64, 2msing, N)
    for j in 1:msing
        row_left = _col_left(j, N)[ipert_all[j]+N]
        row_right = _col_right(j, N)[ipert_all[j]+N]
        @views delta_ef[2j-1, :] .= X[row_left, :]
        @views delta_ef[2j, :] .= X[row_right, :]
    end
    return delta_ef, X
end

# Solve the BVP and apply the PEST3 four-term combination, in Complex{Double64} when `extended_precision`. Returns
# Δ', the raw side-major D' and the 2·msing solution vectors.
function _solve_bvp_and_combine_pest3(M::Matrix{ComplexF64}, msing::Int, N::Int, ipert_all::Vector{Int}, extended_precision::Bool)
    nMat = size(M, 1)
    s2 = 2 * msing
    Tc = extended_precision ? Complex{Double64} : ComplexF64
    M_solve = Tc.(M)
    M_lu = lu!(M_solve; check=false)
    use_lu = issuccess(M_lu)
    M_pinv = use_lu ? nothing : pinv(Tc.(M))
    if !use_lu
        @warn "Δ' BVP: LU factorization singular (rank $(rank(M))/$nMat), using pseudo-inverse fallback"
    end

    # One solve per surface side, driving that side's big-solution coefficient.
    dp_raw = zeros(Tc, s2, s2)
    solutions = zeros(ComplexF64, nMat, s2)
    b = zeros(Tc, nMat)
    for dRow in 1:s2
        fill!(b, 0)
        b[nMat-s2+dRow] = 1
        x = use_lu ? (M_lu \ b) : (M_pinv * b)
        solutions[:, dRow] .= x
        for ksing in 1:msing
            ipert_k = ipert_all[ksing]
            dp_raw[dRow, 2ksing-1] = x[_col_left(ksing, N)[ipert_k+N]]
            dp_raw[dRow, 2ksing] = x[_col_right(ksing, N)[ipert_k+N]]
        end
    end

    # PEST3 four-term combination [Chance PPPL-2527]: Δ'[i,j] = (NW − NE − SW + SE) on each 2×2 block of dp_raw.
    deltap = zeros(Tc, msing, msing)
    for i in 1:msing, j in 1:msing
        deltap[i, j] = dp_raw[2i, 2j] - dp_raw[2i, 2j-1] - dp_raw[2i-1, 2j] + dp_raw[2i-1, 2j-1]
    end
    return ComplexF64.(deltap), ComplexF64.(dp_raw), solutions
end

# Banded representation of the STRIDE BVP after exact elimination of the 2N trivial
# crossing/driving equations per surface (`c_R[i] = c_L[i]` for non-resonant modes,
# `c_L[ipert] = b_L`, `c_R[ipert] = b_R`). Each surface j keeps 2N reduced unknowns `y_j`
# (`y_j[i]` shared non-resonant, `y_j[ipert] = c_L[ipert+N]`, `y_j[ipert+N] = c_R[ipert+N]`),
# reducing the system from `nMat = (2 + 4*msing)*N` to `nRed = (2 + 2*msing)*N` with
# symmetric bandwidth `kl = ku = 3N - 1` and preserving exact solution equivalence.
# The original shooting inputs are retained by reference solely for the rare singular `pinv` fallback.
struct _BandedBVP
    AB::Matrix{ComplexF64}
    rhs_pest3::Matrix{ComplexF64}
    kl::Int
    ku::Int
    msing::Int
    N::Int
    ipert_all::Vector{Int}
    uShootR::Vector{Matrix{ComplexF64}}
    uShootL::Vector{Matrix{ComplexF64}}
    uAxis::Matrix{ComplexF64}
    wv::Union{Nothing,Matrix{ComplexF64}}
    psio::Float64
end

# Column range of surface j's 2N reduced unknowns `y_j` inside the reduced BVP.
_col_red(j::Int, N::Int) = (N + 2N * (j - 1) + 1):(N + 2N * j)

# Write α * blk into LAPACK gbtrf band storage `AB` (diagonal at row `off = kl + ku + 1`).
function _set_bvp_band_block!(
    AB::Matrix{ComplexF64},
    off::Int,
    rows::UnitRange{Int},
    cols::UnitRange{Int},
    blk::AbstractMatrix{ComplexF64},
    α::Float64=1.0
)
    r0 = first(rows) - 1
    c0 = first(cols) - 1
    nr, nc = size(blk)
    @inbounds for jc in 1:nc
        c = c0 + jc
        for ir in 1:nr
            r = r0 + ir
            AB[off + r - c, c] = α * blk[ir, jc]
        end
    end
    return AB
end

# Write α * uShootL_red[j] (left shooting acting on reduced unknowns `y_j`) into band `AB`:
# non-resonant cols copy unchanged, col `p` takes col `p + N` (left small), col `p + N` is zero.
function _set_bvp_band_shootL!(
    AB::Matrix{ComplexF64},
    off::Int,
    rows::UnitRange{Int},
    cols::UnitRange{Int},
    uL::Matrix{ComplexF64},
    p::Int,
    N::Int,
    α::Float64=1.0
)
    r0 = first(rows) - 1
    c0 = first(cols) - 1
    p_small = p + N
    @inbounds for jc in 1:(2N)
        jc == p_small && continue
        src_col = jc == p ? p_small : jc
        c = c0 + jc
        for ir in 1:(2N)
            r = r0 + ir
            AB[off + r - c, c] = α * uL[ir, src_col]
        end
    end
    return AB
end

# Write α * uShootR_red[j] (right shooting acting on reduced unknowns `y_j`) into band `AB`:
# col `p` (left small) is zero; all other cols (shared non-resonant and col `p + N` right small) copy unchanged.
function _set_bvp_band_shootR!(
    AB::Matrix{ComplexF64},
    off::Int,
    rows::UnitRange{Int},
    cols::UnitRange{Int},
    uR::Matrix{ComplexF64},
    p::Int,
    N::Int,
    α::Float64=1.0
)
    r0 = first(rows) - 1
    c0 = first(cols) - 1
    @inbounds for jc in 1:(2N)
        jc == p && continue
        c = c0 + jc
        for ir in 1:(2N)
            r = r0 + ir
            AB[off + r - c, c] = α * uR[ir, jc]
        end
    end
    return AB
end

# Low-level LAPACK zgbtrf! returning `(AB, ipiv, info)` without throwing on `info > 0` (singular),
# so `_solve_bvp_banded_pest3` can fall back cleanly to dense `pinv`. Throws on `info < 0`.
function _zgbtrf!(kl::Int, ku::Int, m::Int, AB::Matrix{ComplexF64})
    n = size(AB, 2)
    ipiv = Vector{LinearAlgebra.BlasInt}(undef, min(m, n))
    info = Ref{LinearAlgebra.BlasInt}()
    ccall((LinearAlgebra.BLAS.@blasfunc(zgbtrf_), LinearAlgebra.libblastrampoline), Cvoid,
        (Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt},
         Ref{LinearAlgebra.BlasInt}, Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt},
         Ptr{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}),
        m, n, kl, ku, AB, max(1, stride(AB, 2)), ipiv, info)
    LAPACK.chklapackerror(min(info[], LinearAlgebra.BlasInt(0)))
    return AB, ipiv, info[]
end

# Assemble the crossing-reduced BVP directly into LAPACK `zgbtrf` band storage `(2*kl + ku + 1, nRed)`
# along with its batched `2*msing` driving RHS columns (`rhs_pest3`).
function _assemble_bvp_banded(
    uShootR::Vector{Matrix{ComplexF64}},
    uShootL::Vector{Matrix{ComplexF64}},
    uAxis::Matrix{ComplexF64},
    ipert_all::Vector{Int},
    msing::Int,
    N::Int,
    wv::Union{Nothing,Matrix{ComplexF64}},
    psio::Float64
)
    if msing == 0
        return _BandedBVP(zeros(ComplexF64, 1, 0), zeros(ComplexF64, 0, 0), 0, 0,
            0, N, ipert_all, uShootR, uShootL, uAxis, wv, psio)
    end

    nRed = (2 + 2 * msing) * N
    kl = min(3 * N - 1, nRed - 1)
    ku = kl
    off = kl + ku + 1
    AB = zeros(ComplexF64, 2 * kl + ku + 1, nRed)
    rhs_pest3 = zeros(ComplexF64, nRed, 2 * msing)

    col_axis = 1:N
    col_edge = (nRed - N + 1):nRed

    # Axis matching (rows 1:2N): uShootL_red[1] · y_1 - uAxis · c_axis = -uShootL[1][:, p_1] * b_{1,L}
    _set_bvp_band_block!(AB, off, 1:2N, col_axis, uAxis, -1.0)
    _set_bvp_band_shootL!(AB, off, 1:2N, _col_red(1, N), uShootL[1], ipert_all[1], N, 1.0)
    @views rhs_pest3[1:2N, 1] .= .-uShootL[1][:, ipert_all[1]]

    # Midpoint junctions (j = 1 .. msing-1) and edge junction (j = msing).
    for j in 1:msing
        junc_rows = (2N * j + 1):(2N * (j + 1))
        pj = ipert_all[j]
        if j < msing
            # -uShootR_red[j] · y_j + uShootL_red[j+1] · y_{j+1} = +uShootR[j][:, pj]*b_{j,R} - uShootL[j+1][:, p_{j+1}]*b_{j+1,L}
            _set_bvp_band_shootR!(AB, off, junc_rows, _col_red(j, N), uShootR[j], pj, N, -1.0)
            _set_bvp_band_shootL!(AB, off, junc_rows, _col_red(j + 1, N), uShootL[j + 1], ipert_all[j + 1], N, 1.0)
            @views rhs_pest3[junc_rows, 2j] .= uShootR[j][:, pj]
            @views rhs_pest3[junc_rows, 2j + 1] .= .-uShootL[j + 1][:, ipert_all[j + 1]]
        else
            # Edge junction (last 2N rows): uShootR_red[msing] · y_msing + E_edge · c_edge = -uShootR[msing][:, p_msing]*b_{msing,R}
            _set_bvp_band_shootR!(AB, off, junc_rows, _col_red(msing, N), uShootR[msing], pj, N, 1.0)
            @views rhs_pest3[junc_rows, 2msing] .= .-uShootR[msing][:, pj]
            if wv !== nothing
                @inbounds for k in 1:N
                    r = junc_rows[k]
                    c = col_edge[k]
                    AB[off + r - c, c] = -one(ComplexF64)
                end
                _set_bvp_band_block!(AB, off, junc_rows[(N + 1):end], col_edge, wv, psio^2)
            else
                @inbounds for k in 1:N
                    r = junc_rows[N + k]
                    c = col_edge[k]
                    AB[off + r - c, c] = -one(ComplexF64)
                end
            end
        end
    end

    return _BandedBVP(AB, rhs_pest3, kl, ku, msing, N, ipert_all, uShootR, uShootL, uAxis, wv, psio)
end

# Expand reduced BVP solutions `Y` (`nRed × nrhs`, or `(nRed - N) × N` when `dirichlet_edge=true`)
# back to the canonical full BVP vector layout `X` (`(2 + 4*msing)*N × nrhs`).
function _expand_bvp_solutions(
    Y::Matrix{ComplexF64},
    msing::Int,
    N::Int,
    ipert_all::Vector{Int};
    dirichlet_edge::Bool=false,
    pest3_drive::Bool=false
)
    nMat = (2 + 4 * msing) * N
    nrhs = size(Y, 2)
    X = zeros(ComplexF64, nMat, nrhs)
    @views X[1:N, :] .= Y[1:N, :]

    for j in 1:msing
        p = ipert_all[j]
        p_small = p + N
        cy = _col_red(j, N)
        cl = _col_left(j, N)
        cr = _col_right(j, N)
        @inbounds for col in 1:nrhs
            for i in 1:(2N)
                if i == p
                    continue
                elseif i == p_small
                    X[cl[p_small], col] = Y[cy[p], col]
                    X[cr[p_small], col] = Y[cy[p_small], col]
                else
                    val = Y[cy[i], col]
                    X[cl[i], col] = val
                    X[cr[i], col] = val
                end
            end
        end
        if pest3_drive
            X[cl[p], 2j - 1] = one(ComplexF64)
            X[cr[p], 2j] = one(ComplexF64)
        end
    end

    col_edge = (nMat - N + 1):nMat
    if dirichlet_edge
        @inbounds for k in 1:N
            X[col_edge[k], k] = one(ComplexF64)
        end
    else
        nRed = size(Y, 1)
        @views X[col_edge, :] .= Y[(nRed - N + 1):nRed, :]
    end
    return X
end

# Banded Δ_EF solve on the crossing-reduced BVP: the Dirichlet edge `c_edge = I(N)` eliminates
# the final N columns and bottom N edge-BC rows, leaving the leading `(nRed - N) × (nRed - N)`
# principal banded submatrix with unit RHS on the top N edge rows.
function _solve_bvp_banded_delta_ef(bvp::_BandedBVP)
    (; AB, kl, ku, msing, N, ipert_all, wv) = bvp
    wv !== nothing || throw(ArgumentError("_solve_bvp_banded_delta_ef requires a vacuum edge (wv !== nothing)"))
    msing == 0 && return zeros(ComplexF64, 0, N), zeros(ComplexF64, 2N, N)

    nSub = size(AB, 2) - N
    ABc = Matrix{ComplexF64}(@view(AB[:, 1:nSub]))
    Y = zeros(ComplexF64, nSub, N)
    edge_top = (nSub - N + 1):nSub
    @inbounds for k in 1:N
        Y[edge_top[k], k] = one(ComplexF64)
    end

    _, ipiv, info = _zgbtrf!(kl, ku, nSub, ABc)
    info == 0 || throw(SingularException(info))
    LAPACK.gbtrs!('N', kl, ku, nSub, ABc, ipiv, Y)

    X = _expand_bvp_solutions(Y, msing, N, ipert_all; dirichlet_edge=true)
    delta_ef = zeros(ComplexF64, 2msing, N)
    @inbounds for j in 1:msing
        cy = _col_red(j, N)
        p = ipert_all[j]
        for k in 1:N
            delta_ef[2j - 1, k] = Y[cy[p], k]
            delta_ef[2j, k] = Y[cy[p + N], k]
        end
    end
    return delta_ef, X
end

# Banded Δ' BVP solve + PEST-3 four-term combination with batched `2*msing` RHS.
# Falls back to the exact dense `_assemble_bvp` + `pinv` path whenever `_zgbtrf!` reports `info != 0`.
function _solve_bvp_banded_pest3(bvp::_BandedBVP)
    (; AB, rhs_pest3, kl, ku, msing, N, ipert_all) = bvp
    msing == 0 && return zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), zeros(ComplexF64, 2N, 0)

    nRed = size(AB, 2)
    s2 = 2 * msing
    AB_work = copy(AB)
    _, ipiv, info = _zgbtrf!(kl, ku, nRed, AB_work)
    if info != 0
        # Singular system: delegate to the exact dense assembly + pinv fallback so rank diagnostic
        # and minimum-norm solution match `_solve_bvp_and_combine_pest3` identically.
        M_dense, _ = _assemble_bvp(bvp.uShootR, bvp.uShootL, bvp.uAxis, ipert_all, msing, N, bvp.wv, bvp.psio)
        return _solve_bvp_and_combine_pest3(M_dense, msing, N, ipert_all, false)
    end

    Y = copy(rhs_pest3)
    LAPACK.gbtrs!('N', kl, ku, nRed, AB_work, ipiv, Y)
    solutions = _expand_bvp_solutions(Y, msing, N, ipert_all; pest3_drive=true)

    dp_raw = zeros(ComplexF64, s2, s2)
    @inbounds for dRow in 1:s2
        for ksing in 1:msing
            cy = _col_red(ksing, N)
            p = ipert_all[ksing]
            dp_raw[dRow, 2ksing - 1] = Y[cy[p], dRow]
            dp_raw[dRow, 2ksing] = Y[cy[p + N], dRow]
        end
    end

    # PEST3 four-term combination [Chance PPPL-2527]: Δ'[i,j] = (NW − NE − SW + SE) on each 2×2 block of dp_raw.
    deltap = zeros(ComplexF64, msing, msing)
    @inbounds for i in 1:msing, j in 1:msing
        deltap[i, j] = dp_raw[2i, 2j] - dp_raw[2i, 2j - 1] - dp_raw[2i - 1, 2j] + dp_raw[2i - 1, 2j - 1]
    end
    return deltap, dp_raw, solutions
end

"""
    pest3_decompose(dp_raw::AbstractMatrix) -> NamedTuple{(:A, :B, :Γ, :Δ)}

Rotate the raw 2m×2m outer-region matching matrix `dp_raw` (side-major
ordering `[L_s1, R_s1, L_s2, R_s2, …]`) into the Pletzer–Dewar 1991 parity
blocks. Given rows and columns paired by surface (odd index = left, even
index = right), the Fortran RDCON parity combination is

```
A'(i,j) = RR + RL + LR + LL    (even-i, even-j)   — interchange↔interchange
B'(i,j) = RR − RL + LR − LL    (even-i, odd-j)    — interchange↔tearing
Γ'(i,j) = RR + RL − LR − LL    (odd-i,  even-j)   — tearing↔interchange
Δ'(i,j) = RR − RL − LR + LL    (odd-i,  odd-j)    — tearing↔tearing
```

where `RR = dp_raw[2i, 2j]`, `RL = dp_raw[2i, 2j−1]`,
`LR = dp_raw[2i−1, 2j]`, `LL = dp_raw[2i−1, 2j−1]`. Each block is m×m.

No Pletzer–Dewar ½ prefactor, matching Fortran RDCON; it cancels in `det(D' − D(γ)) = 0`.

The Δ' block returned here equals `DeltaPrimeData.matrix`.

# Arguments

  - `dp_raw` — 2m×2m complex matrix (typically `DeltaPrimeData.raw`).

# Returns

Named tuple `(A, B, Γ, Δ)` of m×m matrices, the blocks of `D' = [[A' B'] [Γ' Δ']]` in the
`det(D' − D(γ)) = 0` problem (interchange upper-left, tearing lower-right).
"""
function pest3_decompose(dp_raw::AbstractMatrix)
    s2 = size(dp_raw, 1)
    size(dp_raw, 2) == s2 ||
        throw(ArgumentError("pest3_decompose: dp_raw must be square, got $(size(dp_raw))"))
    iseven(s2) ||
        throw(ArgumentError("pest3_decompose: dp_raw side must be 2m for integer m, got $s2"))
    m = s2 ÷ 2
    Tc = eltype(dp_raw)
    Ap = zeros(Tc, m, m)
    Bp = zeros(Tc, m, m)
    Gp = zeros(Tc, m, m)
    Dp = zeros(Tc, m, m)
    for i in 1:m, j in 1:m
        LL = dp_raw[2i-1, 2j-1]
        LR = dp_raw[2i-1, 2j]
        RL = dp_raw[2i, 2j-1]
        RR = dp_raw[2i, 2j]
        Ap[i, j] = RR + RL + LR + LL
        Bp[i, j] = RR - RL + LR - LL
        Gp[i, j] = RR + RL - LR - LL
        Dp[i, j] = RR - RL - LR + LL
    end
    return (A=Ap, B=Bp, Γ=Gp, Δ=Dp)
end
