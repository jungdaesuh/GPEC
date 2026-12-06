"""
    resize_storage!(odet::OdeState)

Double the length of `u_store`, `psi_store` and `q_store`, keeping the stored steps. The derivative
stores are not grown here; `materialize_derivative_stores!` fills them at exact size after integration.
"""
function resize_storage!(odet::OdeState)
    oldlen = size(odet.u_store, 4)
    newlen = 2 * oldlen
    nkeep = min(odet.step, oldlen)

    u_new = Array{ComplexF64,4}(undef, odet.numpert_total, odet.numpert_total, 2, newlen)
    psi_new = Vector{Float64}(undef, newlen)
    q_new = Vector{Float64}(undef, newlen)
    crit_new = Vector{Float64}(undef, newlen)

    if nkeep > 0
        stride_step = odet.numpert_total * odet.numpert_total * 2
        copyto!(u_new, 1, odet.u_store, 1, stride_step * nkeep)
        copyto!(psi_new, 1, odet.psi_store, 1, nkeep)
        copyto!(q_new, 1, odet.q_store, 1, nkeep)
        copyto!(crit_new, 1, odet.crit_store, 1, nkeep)
    end

    odet.u_store = u_new
    odet.psi_store = psi_new
    odet.q_store = q_new
    odet.crit_store = crit_new
end

"""
    trim_storage!(odet::OdeState)

Trim `u_store`, `psi_store` and `q_store` to the current step count. The derivative stores are left
alone: they are either empty (filled later by `materialize_derivative_stores!`) or already exact-size.
"""
function trim_storage!(odet::OdeState)
    nstep = odet.step
    resize!(odet.psi_store, nstep)
    resize!(odet.q_store, nstep)
    resize!(odet.crit_store, nstep)
    if size(odet.u_store, 4) != nstep
        N = odet.numpert_total
        u_trimmed = Array{ComplexF64,4}(undef, N, N, 2, nstep)
        nstep > 0 && copyto!(u_trimmed, 1, odet.u_store, 1, N * N * 2 * nstep)
        odet.u_store = u_trimmed
    end
end

"""
    truncate_integration!(odet, intr, equil, step)

Make stored step `step` the plasma edge, resetting every piece of state derived from the old one:
the stores, the fixups recorded beyond it, the edge limits, and the rational surfaces outside it.
"""
function truncate_integration!(odet::OdeState, intr::ForceFreeStatesInternal, equil::Equilibrium.PlasmaEquilibrium, step::Int)
    odet.step = step
    trim_storage!(odet)
    # fixstep is nondecreasing; a fixup at fixstep == step was applied after the last stored step.
    odet.ifix = count(<(step), view(odet.fixstep, 1:odet.ifix))
    @views odet.u .= odet.u_store[:, :, :, end]
    odet.psifac, odet.q = odet.psi_store[end], odet.q_store[end]
    intr.psilim, intr.qlim = odet.psifac, odet.q
    intr.q1lim = equil.profiles.q_deriv(intr.psilim)
    keep = remove_singular_surfs!(intr)
    # Kinetic runs and msing == 0 leave ca_l/ca_r empty; otherwise slice to surviving indices.
    if !isempty(odet.ca_l)
        odet.ca_l, odet.ca_r = odet.ca_l[:, :, :, keep], odet.ca_r[:, :, :, keep]
    end
    return odet
end

"""
    store_ode_data!(odet::OdeState, psi::Float64, u)

Save the current integration state at `psi`: `u` plus `odet.q`, which callers set for the
accepted point. Derivatives are not stored — `materialize_derivative_stores!` recomputes
them from `(psi_store, u_store)` after integration, where they are actually consumed.
"""
function store_ode_data!(odet::OdeState, psi::Float64, u)
    if odet.step >= size(odet.u_store, 4)
        resize_storage!(odet)
    end
    odet.psi_store[odet.step] = psi
    odet.q_store[odet.step] = odet.q
    @views odet.u_store[:, :, :, odet.step] .= u
    odet.step += 1
end

# Compute du_store (du1 only) and xi_s_store across a contiguous step range using per-task scratch
# and spline hints. Caller owns `Utilities.with_blas_threads(1)`.
@with_pool pool function _materialize_deriv_range!(
    du_store::Array{ComplexF64,3},
    xi_s_store::Array{ComplexF64,3},
    u_store::Array{ComplexF64,4},
    psi_store::Vector{Float64},
    equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines,
    intr::ModeSpace,
    kinetic::Bool,
    step_range::UnitRange{Int}
)
    N = intr.numpert_total
    npert = intr.npert
    amat = acquire!(pool, ComplexF64, N, N)
    bmat = similar!(pool, amat)
    cmat = similar!(pool, amat)
    spline_hint = Ref(1)
    mats_hint = Ref(1)

    if !kinetic
        singfac_vec = acquire!(pool, Float64, N)
        fmat_lower = similar!(pool, amat)
        kmat = similar!(pool, amat)
        @views for istep in step_range
            psi = psi_store[istep]
            u1 = u_store[:, :, 1, istep]
            u2 = u_store[:, :, 2, istep]
            du1 = du_store[:, :, istep]
            _el_du1_ideal_scratch!(du1, u1, u2, equil, mats, intr, psi, spline_hint, mats_hint,
                singfac_vec, fmat_lower, kmat)
            _compute_node_xi_s_singlethread!(xi_s_store[:, :, istep], du1, u1, mats, psi,
                amat, bmat, cmat; kinetic=false, hint=mats_hint, npert=npert)
        end
    else
        @views for istep in step_range
            psi = psi_store[istep]
            u1 = u_store[:, :, 1, istep]
            u2 = u_store[:, :, 2, istep]
            du1 = du_store[:, :, istep]
            _el_du1!(du1, u1, u2, true, equil, mats, intr, psi, spline_hint, mats_hint)
            _compute_node_xi_s_singlethread!(xi_s_store[:, :, istep], du1, u1, mats, psi,
                amat, bmat, cmat; kinetic=true, hint=mats_hint, npert=npert)
        end
    end
    return nothing
end

"""
    materialize_derivative_stores!(odet, equil, mats, intr) -> Bool

Fill `odet.du_store` (dΞ_ψ/dψ) and `odet.xi_s_store` from the stored solution, returning
whether they hold valid data afterwards. Idempotent: a no-op when `du_store_populated` is
already true, so the galerkin-matched path keeps its analytic derivatives.

Derivatives are recomputed rather than accumulated during integration because they are
needed only at saved nodes, not at every Runge-Kutta stage. Recomputing after the Gaussian
fixup transforms and the free-boundary normalization is exact rather than merely close: the
Euler-Lagrange system is linear in `u`, and both operations right-multiply the solution by a
mixing matrix `T`, so `du(ψ, u·T) = du(ψ, u)·T`.

Returns `false` without allocating when there is nothing to work from: no `mats` or no stored steps.
"""
function materialize_derivative_stores!(
    odet::OdeState,
    equil::Equilibrium.PlasmaEquilibrium,
    mats::Union{MatrixSplines,Nothing},
    intr::ModeSpace
)
    return Utilities.with_blas_threads(1) do
        odet.du_store_populated && return true
        (isnothing(mats) || odet.step == 0 || isempty(odet.u_store)) && return false

        kinetic = mats.kinetic !== nothing
        nstep = min(odet.step, size(odet.u_store, 4))
        N = odet.numpert_total
        odet.du_store = Array{ComplexF64}(undef, N, N, nstep)
        odet.xi_s_store = Array{ComplexF64}(undef, N, N, nstep)

        nthreads = Threads.nthreads()
        if nthreads > 1 && nstep >= 2
            # Warm step 1 serially so lazy spline transposes initialize once before spawning tasks.
            _materialize_deriv_range!(odet.du_store, odet.xi_s_store, odet.u_store, odet.psi_store,
                equil, mats, intr, kinetic, 1:1)
            rem = nstep - 1
            nchunk = min(nthreads, rem)
            Threads.@threads :greedy for t in 1:nchunk
                i1 = 2 + div((t - 1) * rem, nchunk)
                i2 = 1 + div(t * rem, nchunk)
                _materialize_deriv_range!(odet.du_store, odet.xi_s_store, odet.u_store, odet.psi_store,
                    equil, mats, intr, kinetic, i1:i2)
            end
        else
            _materialize_deriv_range!(odet.du_store, odet.xi_s_store, odet.u_store, odet.psi_store,
                equil, mats, intr, kinetic, 1:nstep)
        end
        odet.q = equil.profiles.q_spline(odet.psi_store[nstep]; hint=odet.spline_hint)
        odet.du_store_populated = true
        return true
    end
end
