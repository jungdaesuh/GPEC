const _FBSBlasInt = LinearAlgebra.BlasInt

# Reusable LAPACK zheevr workspace for eigenvalue-only Hermitian solves (`jobz='N', range='A', uplo='U'`).
# Reusing one workspace per task avoids allocating work/rwork/iwork/w buffers on every radial step.
mutable struct _SyevrWorkspace
    n::Int
    w::Vector{Float64}
    Z::Matrix{ComplexF64}
    isuppz::Vector{_FBSBlasInt}
    work::Vector{ComplexF64}
    rwork::Vector{Float64}
    iwork::Vector{_FBSBlasInt}
    m::Base.RefValue{_FBSBlasInt}
    info::Base.RefValue{_FBSBlasInt}
end

function _SyevrWorkspace(n::Int)
    w = Vector{Float64}(undef, n)
    Z = Matrix{ComplexF64}(undef, 1, 0)
    isuppz = Vector{_FBSBlasInt}(undef, 2 * n)
    work = Vector{ComplexF64}(undef, 1)
    rwork = Vector{Float64}(undef, 1)
    iwork = Vector{_FBSBlasInt}(undef, 1)
    m = Ref{_FBSBlasInt}(0)
    info = Ref{_FBSBlasInt}(0)
    if n > 0
        A_dummy = Matrix{ComplexF64}(undef, 1, 1)
        ccall((BLAS.@blasfunc(zheevr_), BLAS.libblastrampoline), Cvoid,
            (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{_FBSBlasInt},
                Ptr{ComplexF64}, Ref{_FBSBlasInt}, Ref{Float64}, Ref{Float64},
                Ref{_FBSBlasInt}, Ref{_FBSBlasInt}, Ref{Float64}, Ptr{_FBSBlasInt},
                Ptr{Float64}, Ptr{ComplexF64}, Ref{_FBSBlasInt}, Ptr{_FBSBlasInt},
                Ptr{ComplexF64}, Ref{_FBSBlasInt}, Ptr{Float64}, Ref{_FBSBlasInt},
                Ptr{_FBSBlasInt}, Ref{_FBSBlasInt}, Ptr{_FBSBlasInt},
                Clong, Clong, Clong),
            UInt8('N'), UInt8('A'), UInt8('U'), _FBSBlasInt(n),
            A_dummy, _FBSBlasInt(max(1, n)), 0.0, 0.0,
            _FBSBlasInt(0), _FBSBlasInt(0), -1.0, m,
            w, Z, _FBSBlasInt(1), isuppz,
            work, _FBSBlasInt(-1), rwork, _FBSBlasInt(-1),
            iwork, _FBSBlasInt(-1), info,
            1, 1, 1)
        LAPACK.chklapackerror(info[])
        resize!(work, max(1, Int(_FBSBlasInt(real(work[1])))))
        resize!(rwork, max(1, Int(_FBSBlasInt(rwork[1]))))
        resize!(iwork, max(1, Int(iwork[1])))
    end
    return _SyevrWorkspace(n, w, Z, isuppz, work, rwork, iwork, m, info)
end

# Compute all eigenvalues of Hermitian upper-triangle `A` in place using `ws` and return
# the signed eigenvalue of smallest magnitude. Zero heap allocations.
function _zheevr_min_abs_eigval!(A::AbstractMatrix{ComplexF64}, ws::_SyevrWorkspace)::Float64
    n = ws.n
    n == 0 && return 0.0
    @inbounds for j in 1:n
        for i in 1:j
            isfinite(A[i, j]) || throw(ArgumentError("matrix contains Infs or NaNs"))
        end
    end
    lda = _FBSBlasInt(max(1, stride(A, 2)))
    ccall((BLAS.@blasfunc(zheevr_), BLAS.libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{_FBSBlasInt},
            Ptr{ComplexF64}, Ref{_FBSBlasInt}, Ref{Float64}, Ref{Float64},
            Ref{_FBSBlasInt}, Ref{_FBSBlasInt}, Ref{Float64}, Ptr{_FBSBlasInt},
            Ptr{Float64}, Ptr{ComplexF64}, Ref{_FBSBlasInt}, Ptr{_FBSBlasInt},
            Ptr{ComplexF64}, Ref{_FBSBlasInt}, Ptr{Float64}, Ref{_FBSBlasInt},
            Ptr{_FBSBlasInt}, Ref{_FBSBlasInt}, Ptr{_FBSBlasInt},
            Clong, Clong, Clong),
        UInt8('N'), UInt8('A'), UInt8('U'), _FBSBlasInt(n),
        A, lda, 0.0, 0.0,
        _FBSBlasInt(0), _FBSBlasInt(0), -1.0, ws.m,
        ws.w, ws.Z, _FBSBlasInt(1), ws.isuppz,
        ws.work, _FBSBlasInt(length(ws.work)), ws.rwork, _FBSBlasInt(length(ws.rwork)),
        ws.iwork, _FBSBlasInt(length(ws.iwork)), ws.info,
        1, 1, 1)
    LAPACK.chklapackerror(ws.info[])
    w = ws.w
    best = @inbounds w[1]
    best_abs = abs(best)
    @inbounds for k in 2:n
        ak = abs(w[k])
        if ak < best_abs
            best = w[k]
            best_abs = ak
        end
    end
    return best
end

# Overwrite the upper triangle of `A` with its Hermitian part `0.5 * (A + A')` (matching Julia's
# default `Hermitian` uplo = `:U`) and return `(skew_norm, sym_norm)` without temporary matrices.
function _symmetrize_and_nonherm_norms!(A::AbstractMatrix{ComplexF64})::Tuple{Float64,Float64}
    n = size(A, 1)
    max_abs = 0.0
    @inbounds for j in 1:n, i in 1:n
        v = A[i, j]
        isfinite(v) || throw(ArgumentError("matrix contains Infs or NaNs"))
        a = max(abs(real(v)), abs(imag(v)))
        a > max_abs && (max_abs = a)
    end
    max_abs == 0.0 && return 0.0, 0.0
    inv_s = inv(max_abs)
    sym_sq = 0.0
    skew_sq = 0.0
    @inbounds for j in 1:n
        for i in 1:(j-1)
            a = A[i, j]
            b = A[j, i]
            s = 0.5 * (a + conj(b))
            t = 0.5 * (a - conj(b))
            sym_sq += 2.0 * abs2(s * inv_s)
            skew_sq += 2.0 * abs2(t * inv_s)
            A[i, j] = s
        end
        d = A[j, j]
        rd = real(d)
        id = imag(d)
        sym_sq += abs2(rd * inv_s)
        skew_sq += abs2(id * inv_s)
        A[j, j] = ComplexF64(rd, 0.0)
    end
    return sqrt(skew_sq) * max_abs, sqrt(sym_sq) * max_abs
end

# Per-task scratch for fixed-boundary stability evaluation across radial steps.
struct _StabilityScratch
    npert::Int
    mpert::Int
    wp_full::Matrix{ComplexF64}
    u2_full::Matrix{ComplexF64}
    ws_full::_SyevrWorkspace
    blk_buf::Matrix{ComplexF64}
    u2_blk::Matrix{ComplexF64}
    ws_blk::Union{Nothing,_SyevrWorkspace}
end

function _StabilityScratch(N::Int, npert::Int)
    use_blk = npert > 1 && N % npert == 0
    mpert = use_blk ? N ÷ npert : N
    return _StabilityScratch(
        use_blk ? npert : 1,
        mpert,
        Matrix{ComplexF64}(undef, N, N),
        Matrix{ComplexF64}(undef, N, N),
        _SyevrWorkspace(N),
        use_blk ? Matrix{ComplexF64}(undef, mpert, mpert) : Matrix{ComplexF64}(undef, 0, 0),
        use_blk ? Matrix{ComplexF64}(undef, mpert, mpert) : Matrix{ComplexF64}(undef, 0, 0),
        use_blk ? _SyevrWorkspace(mpert) : nothing
    )
end

# Return true iff square matrix `A` of size `(mpert*npert, mpert*npert)` has exact zero off-blocks
# across its `npert` toroidal diagonal blocks. Local copy until EulerLagrange `_is_block_diagonal` lands.
function _fbs_is_block_diagonal(A::AbstractMatrix{ComplexF64}, mpert::Int, npert::Int)::Bool
    N = size(A, 1)
    (npert > 1 && N == size(A, 2) && N == mpert * npert) || return false
    @inbounds for jb in 1:npert
        j1 = (jb - 1) * mpert + 1
        j2 = jb * mpert
        for j in j1:j2
            for i in 1:(j1-1)
                iszero(A[i, j]) || return false
            end
            for i in (j2+1):N
                iszero(A[i, j]) || return false
            end
        end
    end
    return true
end

# Core stability eigenvalue from an already-formed `wp_inverse` (e.g. reduced Riccati S = U₁U₂⁻¹).
# Mutates `wp_inverse` in place on the dense path; uses per-n M×M `zheevr` when `npert > 1`
# and all off-block entries are strictly zero.
function _compute_smallest_eigenvalue_from_wp_inv!(
    wp_inverse::AbstractMatrix{ComplexF64},
    scr::_StabilityScratch
)::Tuple{Float64,Bool}
    npert = scr.npert
    mpert = scr.mpert
    if npert > 1 && _fbs_is_block_diagonal(wp_inverse, mpert, npert)
        ws_blk = scr.ws_blk::_SyevrWorkspace
        blk_buf = scr.blk_buf
        skew_tot = 0.0
        sym_tot = 0.0
        best_crit = Inf
        best_abs = Inf
        for ib in 1:npert
            r = ((ib-1)*mpert+1):(ib*mpert)
            copyto!(blk_buf, @view(wp_inverse[r, r]))
            skew_b, sym_b = _symmetrize_and_nonherm_norms!(blk_buf)
            skew_tot = hypot(skew_tot, skew_b)
            sym_tot = hypot(sym_tot, sym_b)
            crit_b = _zheevr_min_abs_eigval!(blk_buf, ws_blk)
            ab = abs(crit_b)
            if ab < best_abs
                best_crit = crit_b
                best_abs = ab
            end
        end
        return best_crit, (skew_tot / sym_tot) > 1e-3
    end

    skew_tot, sym_tot = _symmetrize_and_nonherm_norms!(wp_inverse)
    crit = _zheevr_min_abs_eigval!(wp_inverse, scr.ws_full)
    return crit, (skew_tot / sym_tot) > 1e-3
end

# Form W⁻¹ = U₁U₂⁻¹ from `u` using `scr` and return `(crit, nonherm)`. When `npert > 1` and
# both U₁ and U₂ are strictly block-diagonal in n, runs per-block M×M `lu!`/`rdiv!`/`zheevr`.
function _compute_smallest_eigenvalue_with_scratch!(
    u::AbstractArray{ComplexF64,3},
    scr::_StabilityScratch;
    reduced::Bool=false
)::Tuple{Float64,Bool}
    npert = scr.npert
    mpert = scr.mpert
    if reduced
        copyto!(scr.wp_full, @view(u[:, :, 1]))
        return _compute_smallest_eigenvalue_from_wp_inv!(scr.wp_full, scr)
    end
    u1 = @view u[:, :, 1]
    u2 = @view u[:, :, 2]
    if npert > 1 && _fbs_is_block_diagonal(u1, mpert, npert) && _fbs_is_block_diagonal(u2, mpert, npert)
        ws_blk = scr.ws_blk::_SyevrWorkspace
        blk_buf = scr.blk_buf
        u2_blk = scr.u2_blk
        skew_tot = 0.0
        sym_tot = 0.0
        best_crit = Inf
        best_abs = Inf
        for ib in 1:npert
            r = ((ib-1)*mpert+1):(ib*mpert)
            copyto!(blk_buf, @view(u1[r, r]))
            copyto!(u2_blk, @view(u2[r, r]))
            rdiv!(blk_buf, lu!(u2_blk))
            skew_b, sym_b = _symmetrize_and_nonherm_norms!(blk_buf)
            skew_tot = hypot(skew_tot, skew_b)
            sym_tot = hypot(sym_tot, sym_b)
            crit_b = _zheevr_min_abs_eigval!(blk_buf, ws_blk)
            ab = abs(crit_b)
            if ab < best_abs
                best_crit = crit_b
                best_abs = ab
            end
        end
        return best_crit, (skew_tot / sym_tot) > 1e-3
    end

    copyto!(scr.wp_full, u1)
    copyto!(scr.u2_full, u2)
    rdiv!(scr.wp_full, lu!(scr.u2_full))
    return _compute_smallest_eigenvalue_from_wp_inv!(scr.wp_full, scr)
end

function _evaluate_stability_range!(
    crit_store::Vector{Float64},
    nonherm::Vector{Bool},
    u_store::Array{ComplexF64,4},
    psi_store::Vector{Float64},
    profiles::Equilibrium.ProfileSplines,
    step_range::UnitRange{Int},
    npert::Int,
    reduced::Bool
)
    N = size(u_store, 1)
    scr = _StabilityScratch(N, npert)
    hint = Ref(1)
    @inbounds for istep in step_range
        crit, nonherm[istep] = _compute_smallest_eigenvalue_with_scratch!(@view(u_store[:, :, :, istep]), scr; reduced=reduced)
        crit_store[istep] = crit * profiles.dVdpsi_spline(psi_store[istep]; hint=hint)^2
    end
    return nothing
end

"""
    evaluate_stability_criterion!(odet, profiles; npert=1, reduced=false) -> nzero

Fill `odet.crit_store` over all saved steps and return the number of zero crossings of the
critical eigenvalue (each signals a fixed-boundary instability). Warns with a count if W⁻¹ was
non-Hermitian beyond tolerance at any step. Passing `npert > 1` enables axisymmetric block-diagonal
M×M eigensolves whenever off-blocks are zero; `reduced=true` skips `lu!(U₂)` when `u_store` is
already reduced to `(S, I)`.
"""
function evaluate_stability_criterion!(
    odet::OdeState,
    profiles::Equilibrium.ProfileSplines;
    npert::Int=1,
    reduced::Bool=false
)
    nstep = odet.step
    resize!(odet.crit_store, nstep)
    nonherm = fill(false, nstep)
    if nstep > 0
        Utilities.with_blas_threads(1) do
            if Utilities._use_threads() && nstep >= 2
                nchunk = min(Threads.nthreads(), nstep)
                Threads.@threads :greedy for t in 1:nchunk
                    i1 = 1 + div((t - 1) * nstep, nchunk)
                    i2 = div(t * nstep, nchunk)
                    _evaluate_stability_range!(odet.crit_store, nonherm, odet.u_store, odet.psi_store,
                        profiles, i1:i2, npert, reduced)
                end
            else
                _evaluate_stability_range!(odet.crit_store, nonherm, odet.u_store, odet.psi_store,
                    profiles, 1:nstep, npert, reduced)
            end
        end
    end
    nzero = count(istep -> is_zero_crossing(odet, profiles, istep; npert=npert, reduced=reduced), 2:nstep)

    nonherm_count = count(nonherm)
    if nonherm_count > 0
        @warn "W inverse matrix was non-Hermitian beyond tolerance at $nonherm_count integration step(s)"
    end

    return nzero
end

"""
    is_zero_crossing(odet, profiles, istep; npert=1, reduced=false) -> Bool

Whether `odet.crit_store` (the smallest-magnitude eigenvalue of W⁻¹, scaled by (dV/dψ)²) changes sign between steps
`istep - 1` and `istep` at a genuine crossing rather than noise: its value at the interpolated crossing must lie
between its two neighbors and well below both.
"""
function is_zero_crossing(
    odet::OdeState,
    profiles::Equilibrium.ProfileSplines,
    istep::Int;
    npert::Int=1,
    reduced::Bool=false
)
    crit, crit_prev = odet.crit_store[istep], odet.crit_store[istep-1]
    crit * crit_prev < 0 || return false
    psi = odet.psi_store[istep]
    fac = crit / (crit - crit_prev)
    psi_mid = psi - fac * (psi - odet.psi_store[istep-1])
    u_mid = @views odet.u_store[:, :, :, istep] .- fac .* (odet.u_store[:, :, :, istep] .- odet.u_store[:, :, :, istep-1])
    crit_mid = first(compute_smallest_eigenvalue(u_mid; npert=npert, reduced=reduced)) *
               profiles.dVdpsi_spline(psi_mid; hint=odet.spline_hint)^2
    confirmed = (crit_mid - crit) * (crit_mid - crit_prev) < 0 && abs(crit_mid) < 0.5 * min(abs(crit), abs(crit_prev))
    confirmed && @info "Zero crossing detected at ψ = $(@sprintf("%.3f", psi_mid))"
    return confirmed
end

"""
    compute_smallest_eigenvalue(u; npert=1, reduced=false) -> crit, nonherm

Form W⁻¹ = U₁U₂⁻¹ from the solution `u`, symmetrize it, and return its signed eigenvalue of
smallest magnitude. Also flags whether W⁻¹ was non-Hermitian beyond tolerance before symmetrizing.
Passing `npert > 1` applies axisymmetric block-diagonal M×M `zheevr` when off-blocks vanish;
`reduced=true` skips `lu!(U₂)` for states already reduced to `(S, I)`.

### Returns

  - `crit::Float64`: the computed scaled critical eigenvalue
  - `nonherm::Bool`: true if W⁻¹ was non-Hermitian beyond tolerance (> 1e-3)
"""
function compute_smallest_eigenvalue(u::AbstractArray{ComplexF64,3}; npert::Int=1, reduced::Bool=false)
    N = size(u, 1)
    scr = _StabilityScratch(N, npert)
    return _compute_smallest_eigenvalue_with_scratch!(u, scr; reduced=reduced)
end
