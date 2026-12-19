# GalerkinSolve.jl
#
# Top-level driver for the RDCON outer-region singular Galerkin Δ′ solve, plus the per-cell assembly
# orchestration, the banded solve, Δ′ extraction, PEST-3 blocks, and HDF5 output.
# Ports gal_make_arrays (gal.f), gal_solve (gal.f), and gal_write_pest3_data
# (gal.f). Inner-layer matching is applied afterwards by MatchProblem.

"""
    gal_make_arrays!(ws, ctrl, equil, mats, intr, asymps, sings, nn, wv_edge)

Assemble the global banded matrix and RHS through the streamed cell-by-cell assembly
(`gal_stream_arrays!`), into `ws.mat`/`ws.rhs`. Kept as the public entry point; `galerkin_solve` uses
the compact lower-band path directly. Port of `gal_make_arrays`.

Throws `ArgumentError` when `ws.mat` is the compact lower band (`kl+1` rows) but the system cannot
be represented there: a non-Hermitian off-diagonal block or a nonzero RHS on a fixed (Dirichlet)
row. Pass full-band storage (`3*kl+1` rows) to use `gal_scaled_lu_solve!`, or call
`gal_stream_arrays!` directly and handle its `ok` return value.
"""
function gal_make_arrays!(ws::GalWorkspace, ctrl::ForceFreeStatesControl, equil, mats::MatrixSplines,
    intr::ForceFreeStatesInternal, asymps::Vector{GalSingAsymp}, sings::Vector{SingType},
    nn::Int, wv_edge::Union{Nothing,Matrix{ComplexF64}})

    mpert = intr.numpert_total
    msing = length(ws.intvl) - 1
    ncoil = ws.nsol - 2 * msing
    full = size(ws.mat, 1) != ws.kl + 1
    fixed = falses(ws.ndim)
    axis_map = ws.intvl[1].cells[1].map
    for ipert in 1:mpert
        fixed[axis_map[ipert, 1]] = true
    end
    if ncoil > 0 || wv_edge === nothing
        edge_map = ws.intvl[msing+1].cells[ws.nx].map
        for ipert in 1:mpert
            fixed[edge_map[ipert, 4]] = true
        end
    end
    cell_mat = Array{ComplexF64}(undef, mpert, mpert, ws.np + 1, ws.np + 1)
    ok = gal_stream_arrays!(ws, ctrl, equil, mats, intr, asymps, sings, nn, wv_edge,
        ws.mat, ws.rhs, fixed, cell_mat, full)
    if !full && !ok
        throw(
            ArgumentError(
                "gal_make_arrays!: compact lower-band ws.mat cannot represent this system " *
                "(non-Hermitian or nonzero fixed-row RHS); pass full-band ws.mat (3*kl+1 rows) " *
                "or call gal_stream_arrays! directly")
        )
    end
    return ws
end

"""
Empty `GalerkinResult` for a domain with no resonant surfaces.
"""
function empty_galerkin_result()
    return GalerkinResult(0, Float64[], Float64[], Int[], Int[], Float64[], ComplexF64[], "none")
end

"""
    galerkin_solve(ctrl::ForceFreeStatesControl, equil, mats::MatrixSplines,
                   intr::ForceFreeStatesInternal; wv=nothing, cut_solution=false)
        -> (GalerkinResult, Union{Nothing,DeltaPrimeData}, Union{Nothing,OuterSolutionBasis})

Compute the outer-region Δ′ matching matrix by the singular Galerkin method. Port of `gal_solve`
(gal.f). Single toroidal mode only (`intr.npert == 1`). Returns the solver internals as a
`GalerkinResult`, the Δ′ payload as the shared [`DeltaPrimeData`](@ref) and the solutions on the Galerkin grid
as an [`OuterSolutionBasis`](@ref); if there are no resonant surfaces in the domain it returns an empty result
and two `nothing`s.

`wv` is the vacuum energy matrix from `free_run`, which supplies the free-boundary edge term
`wv_edge = wv · psio²`; pass `nothing` for a fixed-boundary edge. `cut_solution` also keeps the
cut solution, for a later `MatchProblem`'s composite inner profiles.
"""
function galerkin_solve(ctrl::ForceFreeStatesControl, equil, mats::MatrixSplines,
    intr::ForceFreeStatesInternal; wv=nothing, cut_solution::Bool=false)
    # BLAS is only used in the final banded factorization/solve; run it with one thread and restore
    # the caller's setting even if the solve throws.
    return Utilities.with_blas_threads(1) do
        _galerkin_solve(ctrl, equil, mats, intr; wv, cut_solution)
    end
end

function _galerkin_solve(ctrl::ForceFreeStatesControl, equil, mats::MatrixSplines,
    intr::ForceFreeStatesInternal; wv=nothing, cut_solution::Bool=false)

    intr.npert == 1 || error("galerkin_solve: only single-n (npert == 1) is supported")
    validate_algorithm(ctrl)
    nn = intr.nlow
    mpert = intr.numpert_total
    np = GAL_NP

    sings, psilow, psihigh = gal_resonant_surfaces(intr, equil)
    msing = length(sings)
    if msing == 0
        intr.verbose && @info "galerkin_solve: no resonant surfaces in domain; skipping Δ′ solve"
        return empty_galerkin_result(), nothing, nothing
    end

    intr.verbose && @info "Starting outer-region Galerkin Δ′ solve (msing=$msing, automatic factorization)"

    # Per-surface two-sided asymptotic series (sig = ±1). Each side uses its own resonant block,
    # sharing one set of F, G, K spline derivatives 0..3 per surface.
    asymps = GalSingAsymp[]
    for s in sings
        sing_order = ctrl.frobenius_order
        derivs = _eval_surface_matrix_derivs(mats, s.psifac, mpert)
        ar = compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=1.0, sing_order=sing_order, surface_derivs=derivs)
        if ctrl.algorithm.frobenius_order_ceiling
            # The order is raised for high-Mercier-index surfaces
            order = ctrl.frobenius_order + ceil(Int, 2 * real(ar.alpha[1]))
            if order > ctrl.frobenius_order
                sing_order = order
                ar = compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=1.0, sing_order=sing_order, surface_derivs=derivs)
            end
        end
        al = compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=-1.0, sing_order=sing_order, surface_derivs=derivs)
        push!(asymps, GalSingAsymp(ar, al))
    end

    # --- allocate workspace ---
    nx = ctrl.algorithm.nx
    kl = mpert * (np + 1)
    ku = kl
    ldab = 2kl + ku + 1
    # rpec_flag (RDCON, gal.f): append mpert coil-response columns. Each is a unit source at
    # the edge value DOF in one poloidal mode; the recorded plasma response is the coil block of Δ_gw.
    ncoil = ctrl.algorithm.rpec_flag ? mpert : 0
    nsol = 2 * msing + ncoil
    intvl = [GalInterval(zeros(Float64, nx + 1), zeros(Float64, nx + 1),
        [GalCell(mpert; alloc_mat=false) for _ in 1:nx]) for _ in 0:msing]
    ws = GalWorkspace("auto", nx, ctrl.algorithm.nq, np, 0, kl, ku, kl + 1, nsol,
        intvl, Matrix{ComplexF64}(undef, 0, 0), Matrix{ComplexF64}(undef, 0, 0), Matrix{ComplexF64}(undef, 0, 0))

    for ising in 0:msing
        gal_make_grid!(ws.intvl[ising+1], ising, msing, sings, nn, psilow, psihigh, ctrl)
    end
    gal_make_map!(ws, mpert)

    # Free-boundary edge term wvac·psio² (wv is already singfac-scaled at qlim in free_run).
    # rpec passes wv_edge=nothing; gal_set_boundary! then applies the identity edge AND injects the coil
    # unit sources (its three-way branch). The vacuum block is only built for the non-rpec free case.
    wv_edge = nothing
    if ctrl.vac_flag && wv !== nothing && ncoil == 0
        wv_edge = Matrix{ComplexF64}(wv .* equil.psio^2)
    end

    # Dirichlet DOFs (identity rows): axis, plus the edge when rpec or fixed-boundary. Free-boundary
    # edge DOFs remain unknowns (the vacuum block is added to their diagonal).
    fixed = falses(ws.ndim)
    axis_map = ws.intvl[1].cells[1].map
    for ipert in 1:mpert
        fixed[axis_map[ipert, 1]] = true
    end
    if ncoil > 0 || wv_edge === nothing
        edge_map = ws.intvl[msing+1].cells[ws.nx].map
        for ipert in 1:mpert
            fixed[edge_map[ipert, 4]] = true
        end
    end

    # Single RHS/solution buffer and the compact lower Hermitian band (ldab = kl + 1).
    ws.sol = zeros(ComplexF64, ws.ndim, nsol)
    ws.rhs = ws.sol
    ws.mat = zeros(ComplexF64, kl + 1, ws.ndim)
    cell_mat = Array{ComplexF64}(undef, mpert, mpert, np + 1, np + 1)

    ok = gal_stream_arrays!(ws, ctrl, equil, mats, intr, asymps, sings, nn, wv_edge,
        ws.mat, ws.sol, fixed, cell_mat, false)
    if ok && gal_zpbtrf!(ws.mat, ws.kl)
        gal_zpbtrs!(ws.mat, ws.kl, ws.sol)
        ws.solver = "cholesky"
    else
        @info "Galerkin off-diagonal entries are not Hermitian or the real-diagonal system is not positive definite; solving by LU"
        # Rare pathological fallback: reassemble the full band and solve exactly as gal_banded_solve! would.
        ws.ldab = ldab
        ws.mat = zeros(ComplexF64, ldab, ws.ndim)
        fill!(ws.sol, 0)
        gal_stream_arrays!(ws, ctrl, equil, mats, intr, asymps, sings, nn, wv_edge,
            ws.mat, ws.sol, fixed, cell_mat, true)
        gal_scaled_lu_solve!(ws.mat, ws.sol, ws.kl, ws.ku)
        ws.solver = "LU"
    end
    ws.rhs = ws.sol

    if intr.verbose
        offdbg = ws.solver == "cholesky" ? 1 : ws.kl + ws.ku + 1
        @info "Galerkin assembly: ndim=$(ws.ndim) nsol=$nsol kl=$(ws.kl) ldab=$(ws.ldab) |rhs|=$(norm(ws.sol))"
        for ising in 0:msing
            for cell in ws.intvl[ising+1].cells
                if cell.etype == GCT_RES || cell.etype == GCT_EXT
                    @info "  cell ising=$ising etype=$(cell.etype) side=$(cell.extra) emap=$(cell.emap) ediag=$(cell.ediag) erhs=$(cell.erhs) |rhs|=$(norm(cell.rhs)) |emat|=$(norm(cell.emat)) matdiag[emap]=$(ws.mat[offdbg, cell.emap])"
                end
            end
        end
    end
    intr.verbose && @info "Galerkin banded solve: $(ws.solver)"

    # --- extract Δ′ from the small resonant coefficients (gal.f) ---
    delta = zeros(ComplexF64, nsol, 2 * msing)
    jsol = 0
    for ising in 0:msing
        for cell in ws.intvl[ising+1].cells
            if cell.etype == GCT_RES
                jsol += 1
                @views delta[:, jsol] .= ws.sol[cell.emap, :]
            end
        end
    end

    Ap, Bp, Gammap, Deltap = gal_pest3_blocks(delta, msing)

    # Mercier index D_I = -Re(α²). α is the half-separation of the resonant exponents.
    di = [real(-asymps[i].right.alpha[1]^2) for i in 1:msing]
    alpha = [asymps[i].right.alpha[1] for i in 1:msing]

    # Pack the Δ′ payload in the shared layout: the raw D′ is the leading 2msing×2msing side-major
    # block, and the coil-response rows 2*msing+1 : 2*msing+mpert (rpec_flag) transpose into the
    # (surface-side × edge mode) orientation the Riccati BVP also produces.
    dp_raw = delta[1:(2*msing), 1:(2*msing)]
    dp_coil = ncoil > 0 ? permutedims(delta[(2*msing+1):(2*msing+ncoil), :]) : Matrix{ComplexF64}(undef, 0, 0)
    dp = DeltaPrimeData(Deltap, dp_raw, dp_coil, Ap, Bp, Gammap)

    # Reconstruct ξ(ψ) AND analytic ξ′(ψ) on the gal-native grid (gal_output_solution); the cut
    # solution only when a later match needs the composite inner profiles.
    intr.verbose && @info "Reconstructing outer-region ξ and analytic ξ′ on the gal grid"
    basis = gal_output_solution(ws, asymps, sings, intr, equil.profiles, psihigh;
        delta=(cut_solution ? delta : nothing))

    sing_psi = [s.psifac for s in sings]
    sing_q = [s.q for s in sings]
    sing_m = [s.m[1] for s in sings]
    sing_n = [s.n[1] for s in sings]
    return GalerkinResult(msing, sing_psi, sing_q, sing_m, sing_n, di, alpha, ws.solver), dp, basis
end

"""
    gal_scaled_lu_solve!(mat, sol, kl, ku) -> sol

Banded LU solve in place: `mat` (LAPACK `gbtrf!` band storage, `ldab = 2kl + ku + 1`) is overwritten by
its factor and `sol` (the right-hand sides on entry) by the solution. The system is first symmetrically
Jacobi-scaled, `D·A·D` with `d_j = |A_jj|^(-1/2)` (1 for a zero diagonal): the assembled diagonal spans
~25 decades, and unscaled banded LU loses the small resonant coefficients that carry Δ′.
"""
function gal_scaled_lu_solve!(mat::Matrix{ComplexF64}, sol::AbstractVecOrMat{ComplexF64}, kl::Int, ku::Int)
    n = size(mat, 2)
    off = kl + ku + 1  # band row holding the diagonal
    d = [iszero(mat[off, j]) ? 1.0 : 1 / sqrt(abs(mat[off, j])) for j in 1:n]
    for j in 1:n, i in max(1, j - ku):min(n, j + kl)
        mat[off+i-j, j] *= d[i] * d[j]
    end
    sol .*= d
    _, ipiv = LAPACK.gbtrf!(kl, ku, n, mat)
    LAPACK.gbtrs!('N', kl, ku, n, mat, ipiv, sol)
    sol .*= d
    return sol
end

"""
    gal_pest3_blocks(delta, msing) -> (Ap, Bp, Gammap, Deltap)

PEST-3 matching blocks (each `msing×msing`) as ± combinations of the left/right Δ′ entries. Port of
`gal_write_pest3_data`. Row index `2i-1`/`2i` = left/right of surface `i`.
"""
function gal_pest3_blocks(delta::Matrix{ComplexF64}, msing::Int)
    Ap = zeros(ComplexF64, msing, msing)
    Bp = zeros(ComplexF64, msing, msing)
    Gammap = zeros(ComplexF64, msing, msing)
    Deltap = zeros(ComplexF64, msing, msing)
    for i in 1:msing, j in 1:msing
        d11 = delta[2i-1, 2j-1]
        d12 = delta[2i-1, 2j]
        d21 = delta[2i, 2j-1]
        d22 = delta[2i, 2j]
        Ap[i, j] = d22 + d21 + d12 + d11
        Bp[i, j] = d22 - d21 + d12 - d11
        Gammap[i, j] = d22 + d21 - d12 - d11
        Deltap[i, j] = d22 - d21 - d12 + d11
    end
    return Ap, Bp, Gammap, Deltap
end

"""
    write_galerkin!(out_h5, result::GalerkinResult, basis; basis_output=false)

Write the Galerkin surface list (a subset of `SingularSurfaces/` when the domain or the m-band excludes
rationals) under `ForceFreeStates/Solutions/GalerkinIntegration/`. The Δ′/PEST-3 matrices and closed ξ
profiles are written by the driver writer, not here. With `basis_output`, the solve's `basis`
(an [`OuterSolutionBasis`](@ref) or `nothing`) is written under `Basis/`.
"""
function write_galerkin!(out_h5, result::GalerkinResult, basis::Union{Nothing,OuterSolutionBasis}; basis_output::Bool=false)
    gal = "ForceFreeStates/Solutions/GalerkinIntegration"
    out_h5["$gal/rational_count"] = result.msing
    out_h5["$gal/solver"] = result.solver
    if result.msing == 0
        annotate_galerkin!(out_h5)
        return nothing
    end
    out_h5["$gal/rational_psi"] = result.sing_psi
    out_h5["$gal/rational_q"] = result.sing_q
    out_h5["$gal/rational_m"] = result.sing_m
    out_h5["$gal/rational_n"] = result.sing_n
    out_h5["$gal/D_I"] = result.di
    out_h5["$gal/alpha"] = result.alpha
    if basis_output && basis !== nothing
        sol = basis
        out_h5["$gal/Basis/psi"] = sol.psi
        out_h5["$gal/Basis/is_rational"] = collect(sol.issing)
        out_h5["$gal/Basis/xi_psi"] = permutedims(sol.xi, (1, 3, 2))
        out_h5["$gal/Basis/dxi_psidpsi"] = permutedims(sol.xi_deriv, (1, 3, 2))
        isempty(sol.xi_cut) || (out_h5["$gal/Basis/xi_psi_cut"] = permutedims(sol.xi_cut, (1, 3, 2)))
        isempty(sol.cut_range) || (out_h5["$gal/Basis/cut_range"] = sol.cut_range)
    end
    annotate_galerkin!(out_h5)
    return nothing
end

# Metadata tables for the Galerkin outputs (see docs/development/hdf5-conventions.md).
const GALERKIN_H5_ANNOTATIONS = [
    "ForceFreeStates/Solutions/GalerkinIntegration/rational_count" => (; long_name="number of rational (singular) surfaces in the Galerkin solve"),
    "ForceFreeStates/Solutions/GalerkinIntegration/solver" =>
        (; long_name="banded solver used for the Galerkin system: cholesky, LU, or none when no rational surfaces were present"),
    "ForceFreeStates/Solutions/GalerkinIntegration/Basis/psi" => (; long_name="normalized poloidal flux ψ_N grid of the raw Galerkin basis", scale="psi_gal_basis"),
    "ForceFreeStates/Solutions/GalerkinIntegration/Basis/is_rational" =>
        (; long_name="flag: grid node lies on a rational surface", dims=("psi",), attach=(1 => "ForceFreeStates/Solutions/GalerkinIntegration/Basis/psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/Basis/xi_psi" =>
        (; long_name="raw Galerkin outer-region basis functions ξ^ψ (per-interval, unconstrained at the rationals; debug output)", dims=("mode", "solution", "psi")),
    "ForceFreeStates/Solutions/GalerkinIntegration/Basis/dxi_psidpsi" =>
        (; long_name="ψ_N derivative of the raw Galerkin basis functions (debug output)", dims=("mode", "solution", "psi")),
    "ForceFreeStates/Solutions/GalerkinIntegration/Basis/xi_psi_cut" =>
        (; long_name="raw Galerkin basis functions with the leading-order resonant response excised (debug output)", dims=("mode", "solution", "psi")),
    "ForceFreeStates/Solutions/GalerkinIntegration/Basis/cut_range" =>
        (; long_name="ψ_N bounds of the excised resonant + extension cells per surface", dims=("surface", "bound")),
    "ForceFreeStates/Solutions/GalerkinIntegration/rational_psi" =>
        (; long_name="normalized poloidal flux ψ_N of each rational surface in the Galerkin solve", scale="psi_gal_rational"),
    "ForceFreeStates/Solutions/GalerkinIntegration/rational_q" =>
        (; long_name="safety factor q = m/n at each rational surface in the Galerkin solve", dims=("surface",),
            attach=(1 => "ForceFreeStates/Solutions/GalerkinIntegration/rational_psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/rational_m" =>
        (; long_name="resonant poloidal mode number m at each rational surface in the Galerkin solve", dims=("surface",),
            attach=(1 => "ForceFreeStates/Solutions/GalerkinIntegration/rational_psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/rational_n" =>
        (; long_name="resonant toroidal mode number n at each rational surface in the Galerkin solve", dims=("surface",),
            attach=(1 => "ForceFreeStates/Solutions/GalerkinIntegration/rational_psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/D_I" =>
        (; long_name="Mercier D_I at each rational surface in the Galerkin solve", dims=("surface",),
            attach=(1 => "ForceFreeStates/Solutions/GalerkinIntegration/rational_psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/alpha" =>
        (; long_name="Frobenius small-solution exponent α at each rational surface in the Galerkin solve", dims=("surface",),
            attach=(1 => "ForceFreeStates/Solutions/GalerkinIntegration/rational_psi",))
]

# Attach long_name/units/dims + dimension scales (declared in-table) to everything
# write_galerkin! wrote.
function annotate_galerkin!(out_h5)
    Utilities.HDF5Annotations.annotate!(out_h5, GALERKIN_H5_ANNOTATIONS)
    return nothing
end

"""
    gal_banded_solve!(mat, sol, kl, ku, solver) -> String

Solve the full-band system `mat` (LAPACK `gbtrf` storage) in place of `sol` and return the
solver used. `"auto"` tries `gal_cholesky_solve!` and reports a fallback to
`gal_scaled_lu_solve!` for unequal bandwidths, asymmetric off-diagonal entries, or a
non-positive-definite real-diagonal system. `"cholesky"` errors instead of falling back.
"""
function gal_banded_solve!(mat::Matrix{ComplexF64}, sol::AbstractVecOrMat{ComplexF64}, kl::Int, ku::Int, solver::String)
    if solver != "LU"
        if kl != ku
            solver == "cholesky" && throw(ArgumentError("solver=\"cholesky\" requires equal lower and upper bandwidths (kl=$kl, ku=$ku)"))
            @info "Galerkin Cholesky requires equal lower and upper bandwidths; solving by LU" kl ku
        else
            gal_cholesky_solve!(mat, sol, kl, ku) && return "cholesky"
            solver == "cholesky" &&
                error("solver=\"cholesky\": off-diagonal entries are not Hermitian or the real-diagonal system is not positive definite; use \"auto\" or \"LU\"")
            @info "Galerkin off-diagonal entries are not Hermitian or the real-diagonal system is not positive definite; solving by LU"
        end
    end
    gal_scaled_lu_solve!(mat, sol, kl, ku)
    return "LU"
end

"""
    gal_cholesky_solve!(mat, sol, kl, ku) -> Bool

Banded Cholesky solve of the full-band system `mat`, leaving `mat` untouched. Rows that are
identity rows (Dirichlet DOFs: axis, fixed or coil edge) have their columns moved to the
right-hand side. The free block's off-diagonal entries must agree with their conjugate
partners within `1e-10 * sqrt(abs(A_ii)) * sqrt(abs(A_jj))`. Cholesky uses the lower band
and deliberately projects the diagonal onto its real part. Returns `false`, with `sol`
unchanged, for unequal bandwidths, nonfinite entries, off-diagonal asymmetry, or a
non-positive-definite projected matrix.
"""
function gal_cholesky_solve!(mat::Matrix{ComplexF64}, sol::AbstractVecOrMat{ComplexF64}, kl::Int, ku::Int)
    kl == ku || return false
    n = size(mat, 2)
    off = 2kl + 1
    a(i, j) = mat[off+i-j, j]
    band(i) = max(1, i - kl):min(n, i + kl)
    fixed = [all(j == i ? a(i, j) == 1 : iszero(a(i, j)) for j in band(i)) for i in 1:n]
    for j in 1:n
        isfinite(a(j, j)) || return false
        for i in (j+1):min(n, j + kl)
            isfinite(a(i, j)) && isfinite(a(j, i)) || return false
            fixed[i] || fixed[j] ||
                _hermitian_pair_ok(a(i, j), a(j, i), a(i, i), a(j, j)) || return false
        end
    end
    ab = zeros(ComplexF64, kl + 1, n)
    for j in 1:n, i in j:min(n, j + kl)
        ab[1+i-j, j] = fixed[i] || fixed[j] ? (i == j ? one(ComplexF64) : zero(ComplexF64)) : a(i, j)
    end
    gal_zpbtrf!(ab, kl) || return false
    for c in 1:n
        fixed[c] || continue
        for r in band(c)
            r == c || fixed[r] || (@views sol[r, :] .-= a(r, c) .* sol[c, :])
        end
    end
    gal_zpbtrs!(ab, kl, sol)
    return true
end

# Lower-band Hermitian Cholesky (LAPACK zpbtrf/zpbtrs, 'L'). LinearAlgebra.LAPACK has no
# pbtrf!/pbtrs! wrapper, so call LAPACK directly. Returns false if not positive definite.
function gal_zpbtrf!(AB::Matrix{ComplexF64}, kd::Int)
    info = Ref{LinearAlgebra.BlasInt}()
    ccall((LinearAlgebra.BLAS.@blasfunc(zpbtrf_), LinearAlgebra.libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt},
            Ref{LinearAlgebra.BlasInt}, Clong),
        'L', size(AB, 2), kd, AB, max(1, stride(AB, 2)), info, 1)
    LAPACK.chklapackerror(min(info[], 0))
    return info[] == 0
end

# Direct LAPACK zpbtrs call on one contiguous block of RHS columns (retained as reference for tests).
function _gal_zpbtrs_lapack!(AB::Matrix{ComplexF64}, kd::Int, B::AbstractVecOrMat{ComplexF64})
    info = Ref{LinearAlgebra.BlasInt}()
    ccall((LinearAlgebra.BLAS.@blasfunc(zpbtrs_), LinearAlgebra.libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ptr{ComplexF64},
            Ref{LinearAlgebra.BlasInt}, Ptr{ComplexF64}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Clong),
        'L', size(AB, 2), kd, size(B, 2), AB, max(1, stride(AB, 2)), pointer(B), max(1, stride(B, 2)), info, 1)
    LAPACK.chklapackerror(info[])
    return B
end

# Blocked BLAS-3 kernel for `gal_zpbtrs_blocked!` on a unit-stride matrix `B` (`kl >= 1`, `n >= 1`).
# Partitions the lower-band Cholesky factor `L` into `kl × kl` diagonal (`L_kk`, lower triangular) and
# subdiagonal (`E_k`, upper triangular) tiles using one reusable `min(kl, n) × min(kl, n)` scratch tile,
# streaming `AB` only twice via `BLAS.trsm!` + `BLAS.gemm!` instead of `2 * nrhs` BLAS-2 `ztbsv` passes.
@with_pool pool function _gal_zpbtrs_blocked_mat!(AB::Matrix{ComplexF64}, kl::Int, B::StridedMatrix{ComplexF64})
    n = size(AB, 2)
    bsize = min(kl, n)
    T = acquire!(pool, ComplexF64, bsize, bsize)

    # Forward solve: L * Y = B
    i0 = 1
    while i0 <= n
        i1 = min(i0 + kl - 1, n)
        m = i1 - i0 + 1
        @inbounds for j_loc in 1:m
            j = i0 + j_loc - 1
            for i_loc in j_loc:m
                T[i_loc, j_loc] = AB[1+i_loc-j_loc, j]
            end
        end
        Bk = @view B[i0:i1, :]
        BLAS.trsm!('L', 'L', 'N', 'N', one(ComplexF64), @view(T[1:m, 1:m]), Bk)
        if i1 < n
            j0 = i1 + 1
            j1 = min(j0 + kl - 1, n)
            m2 = j1 - j0 + 1
            # Subdiagonal block E_k[r, c] = L[j0+r-1, i0+c-1] is nonzero only for r <= c (upper triangular).
            @inbounds for c_loc in 1:m
                j = i0 + c_loc - 1
                rmax = min(m2, c_loc)
                for r_loc in 1:rmax
                    T[r_loc, c_loc] = AB[1+(j0+r_loc-1)-j, j]
                end
                for r_loc in (rmax+1):m2
                    T[r_loc, c_loc] = zero(ComplexF64)
                end
            end
            BLAS.gemm!('N', 'N', -one(ComplexF64), @view(T[1:m2, 1:m]), Bk, one(ComplexF64), @view(B[j0:j1, :]))
        end
        i0 += kl
    end

    # Backward solve: L^H * X = Y
    nblk = cld(n, kl)
    for blk in nblk:-1:1
        i0 = (blk - 1) * kl + 1
        i1 = min(i0 + kl - 1, n)
        m = i1 - i0 + 1
        Bk = @view B[i0:i1, :]
        if i1 < n
            j0 = i1 + 1
            j1 = min(j0 + kl - 1, n)
            m2 = j1 - j0 + 1
            @inbounds for c_loc in 1:m
                j = i0 + c_loc - 1
                rmax = min(m2, c_loc)
                for r_loc in 1:rmax
                    T[r_loc, c_loc] = AB[1+(j0+r_loc-1)-j, j]
                end
                for r_loc in (rmax+1):m2
                    T[r_loc, c_loc] = zero(ComplexF64)
                end
            end
            BLAS.gemm!('C', 'N', -one(ComplexF64), @view(T[1:m2, 1:m]), @view(B[j0:j1, :]), one(ComplexF64), Bk)
        end
        @inbounds for j_loc in 1:m
            j = i0 + j_loc - 1
            for i_loc in j_loc:m
                T[i_loc, j_loc] = AB[1+i_loc-j_loc, j]
            end
        end
        BLAS.trsm!('L', 'L', 'C', 'N', one(ComplexF64), @view(T[1:m, 1:m]), Bk)
    end
    return B
end

"""
    gal_zpbtrs_blocked!(AB, kl, B) -> B

Solve `L * Lᴴ * X = B` in place for a lower-band Cholesky factor `AB` (`(ldab, n)` with `ldab >= kl + 1`,
`L[j + d, j] = AB[1 + d, j]`) using blocked `kl × kl` BLAS-3 `trsm!` + `gemm!` forward/back substitution
with a single reusable `min(kl, n) × min(kl, n)` scratch tile. Handles `kl == 0`, `n < kl`, `nrhs == 1`,
and partial last blocks. Caller owns BLAS thread count (`Utilities.with_blas_threads(1)`).
"""
function gal_zpbtrs_blocked!(AB::Matrix{ComplexF64}, kl::Int, B::AbstractVecOrMat{ComplexF64})
    n = size(AB, 2)
    kl >= 0 || throw(ArgumentError("gal_zpbtrs_blocked!: kl must be non-negative (got $kl)"))
    size(AB, 1) >= kl + 1 ||
        throw(DimensionMismatch("gal_zpbtrs_blocked!: AB requires at least $(kl + 1) rows, got $(size(AB, 1))"))
    size(B, 1) == n ||
        throw(DimensionMismatch("gal_zpbtrs_blocked!: AB has $n columns, B has $(size(B, 1)) rows"))
    (n == 0 || size(B, 2) == 0) && return B

    if kl == 0
        @inbounds for c in axes(B, 2), j in 1:n
            d = AB[1, j]
            B[j, c] = (B[j, c] / d) / conj(d)
        end
        return B
    end

    if B isa StridedVector{ComplexF64} && stride(B, 1) == 1
        _gal_zpbtrs_blocked_mat!(AB, kl, reshape(B, n, 1))
    elseif B isa StridedMatrix{ComplexF64} && stride(B, 1) == 1
        _gal_zpbtrs_blocked_mat!(AB, kl, B)
    else
        Btmp = B isa AbstractVector ? reshape(collect(ComplexF64, B), n, 1) : Matrix{ComplexF64}(B)
        _gal_zpbtrs_blocked_mat!(AB, kl, Btmp)
        copyto!(B, Btmp)
    end
    return B
end

"""
    gal_zpbtrs!(AB, kd, B) -> B

Solve the factored compact lower-band Hermitian system in place using blocked BLAS-3 substitution
(`gal_zpbtrs_blocked!`). Multiple RHS columns are independent: with more than one Julia thread they
are split into contiguous column chunks and solved in parallel via `:greedy` scheduling, while BLAS
itself stays single-threaded so the two levels cannot oversubscribe.
"""
function gal_zpbtrs!(AB::Matrix{ComplexF64}, kd::Int, B::AbstractVecOrMat{ComplexF64})
    return Utilities.with_blas_threads(1) do
        ncol = size(B, 2)
        if B isa StridedMatrix{ComplexF64} && stride(B, 1) == 1 && ncol > 1 && Utilities._use_threads()
            nchunk = min(Threads.nthreads(), ncol)
            Threads.@threads :greedy for t in 1:nchunk
                c1 = div((t - 1) * ncol, nchunk) + 1
                c2 = div(t * ncol, nchunk)
                gal_zpbtrs_blocked!(AB, kd, @view B[:, c1:c2])
            end
        else
            gal_zpbtrs_blocked!(AB, kd, B)
        end
        B
    end
end
