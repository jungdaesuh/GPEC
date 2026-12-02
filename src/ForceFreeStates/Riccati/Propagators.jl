# Chunk propagators: their integration and application, and the reduction of a state to (S, I).

"""
    renormalize_riccati_inplace!(u, N)

Reduce the N × N × 2 state `u` = (U₁, U₂) in place to (S, I), S = U₁U₂⁻¹.
"""
function renormalize_riccati_inplace!(u::Array{ComplexF64,3}, N::Int,
    U2_work::Union{Nothing,Matrix{ComplexF64}}=nothing)
    U2 = U2_work === nothing ? copy(@view u[:, :, 2]) : U2_work
    U2_work === nothing || copyto!(U2, @view u[:, :, 2])
    rdiv!(@view(u[:, :, 1]), lu!(U2))
    fill!(@view(u[:, :, 2]), 0)
    for i in 1:N
        u[i, i, 2] = 1
    end
end

"""
    propagator_start(chunks, i, bases, N) -> Array{ComplexF64,3}

Start basis (N × 2N × 2) of chunk `i`'s propagator: the left basis of its surface for a crossing chunk, the
right basis for the chunk after one [Glasser & Kolemen 2018, Phys. Plasmas 25, 082502, Eq. 33], else the identity.
"""
function propagator_start(chunks::Vector{IntegrationChunk}, i::Int, bases::AbstractDict, N::Int)
    chunks[i].needs_crossing && return bases[chunks[i].ising].left
    i > 1 && chunks[i-1].needs_crossing && return bases[chunks[i-1].ising].right
    u0 = zeros(ComplexF64, N, 2N, 2)
    for j in 1:N
        u0[j, j, 1] = 1
        u0[j, N+j, 2] = 1
    end
    return u0
end

"""
    _riccati_chunk_der!(du, u, p, psi)

Top-level typed right-hand side of the ideal EL ODE for a chunk propagator. Keeping it out of the solve closure
lets `FullSpecialize` generate a direct call instead of a `FunctionWrappers` indirection.
"""
function _riccati_chunk_der!(du::Array{ComplexF64,3}, u::Array{ComplexF64,3},
    p::Tuple{Equilibrium.PlasmaEquilibrium,MatrixSplines,ModeIndices,Base.RefValue{Int},Base.RefValue{Int}},
    psi::Float64)
    equil, mats, modes, spline_hint, mats_hint = p
    el_derivatives!(du, u, false, equil, mats, modes, psi, spline_hint, mats_hint)
    return nothing
end

"""
    _RiccatiIntegratorPool

Pool of reusable chunk integrators. Forward and backward chunks keep separate buckets: an `ODEIntegrator`'s
`tstops` heap is parameterized by `FasterForward`/`FasterReverse`, so its direction cannot change on `reinit!`.
`fwd` holds `direction == 1` integrators, `bwd` holds `direction == -1`, both behind `lock`.
"""
mutable struct _RiccatiIntegratorPool
    lock::ReentrantLock
    fwd::Vector{Any}
    bwd::Vector{Any}
end

_RiccatiIntegratorPool() = _RiccatiIntegratorPool(ReentrantLock(), Any[], Any[])

function _checkout_integrator!(pool::_RiccatiIntegratorPool, direction::Int)
    bucket = direction == 1 ? pool.fwd : pool.bwd
    return lock(pool.lock) do
        isempty(bucket) ? nothing : pop!(bucket)
    end
end

function _checkin_integrator!(pool::_RiccatiIntegratorPool, direction::Int, integrator)
    bucket = direction == 1 ? pool.fwd : pool.bwd
    lock(pool.lock) do
        push!(bucket, integrator)
    end
    return nothing
end

const _RICCATI_REINIT_HITS = Threads.Atomic{Int}(0)
_reset_riccati_reinit_hits!() = (_RICCATI_REINIT_HITS[] = 0)

"""
    chunk_propagator(chunk, u0, rtol, equil, mats, modes, pool=nothing) -> ChunkPropagator

Integrate the ideal EL ODE over `chunk` from the start basis `u0` at relative tolerance `rtol`, keeping every
solver step. With a `pool`, a previously initialized integrator of the same direction is reused via `reinit!`;
without one, each call solves from scratch exactly as before.
"""
function chunk_propagator(chunk::IntegrationChunk, u0::Array{ComplexF64,3}, rtol::Float64,
    equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, modes::ModeIndices,
    pool::Union{Nothing,_RiccatiIntegratorPool}=nothing)
    # A zero-width chunk only carries its start basis.
    chunk.psi_start == chunk.psi_end && return ChunkPropagator(copy(u0), [chunk.psi_start], [copy(u0)])
    tspan = chunk.direction == 1 ? (chunk.psi_start, chunk.psi_end) : (chunk.psi_end, chunk.psi_start)
    if pool === nothing
        params = (equil, mats, modes, Ref(1), Ref(1))
        prob = ODEProblem{true,OrdinaryDiffEqVerner.SciMLBase.FullSpecialize}(
            _riccati_chunk_der!, copy(u0), tspan, params)
        sol = solve_el(prob, rtol; save_everystep=true)
        return ChunkPropagator(sol.u[end], sol.t, sol.u)
    end

    integ = _checkout_integrator!(pool, chunk.direction)
    ok = false
    try
        if integ === nothing
            params = (equil, mats, modes, Ref(1), Ref(1))
            prob = ODEProblem{true,OrdinaryDiffEqVerner.SciMLBase.FullSpecialize}(
                _riccati_chunk_der!, copy(u0), tspan, params)
            integ = init(prob, Vern9(); reltol=rtol, abstol=column_abstol(prob.u0, rtol),
                callback=COLUMN_ABSTOL_CALLBACK, save_everystep=true, dense=false, save_end=true)
            solve!(integ)
        else
            if integ.p[1] === equil && integ.p[2] === mats && integ.p[3] === modes
                integ.p[4][] = 1
                integ.p[5][] = 1
            else
                integ.p = (equil, mats, modes, Ref(1), Ref(1))
            end
            # reset_dt=true selects the initial step from opts.abstol, so refresh both options first.
            # dtmax defaults to the signed tspan width (dtmin is always 0.0 for Float64 Vern9); reinit!
            # does not update dtmax across chunks.
            integ.opts.dtmax = tspan[2] - tspan[1]
            column_abstol!(integ.opts.abstol, u0, rtol)
            integ.opts.reltol = rtol
            reinit!(integ, u0; t0=tspan[1], tf=tspan[2], erase_sol=true, reset_dt=true)
            solve!(integ)
            Threads.atomic_add!(_RICCATI_REINIT_HITS, 1)
        end
        sol = integ.sol
        SciMLBase.successful_retcode(sol.retcode) ||
            error(
                "Euler-Lagrange integration aborted at ψ = $(@sprintf("%.6f", sol.t[end])) before ψ = $(@sprintf("%.6f", tspan[2])) " *
                "(retcode $(sol.retcode)). Loosen eulerlagrange_tolerance or refine the ψ grid; for kinetic runs, lower kinetic_factor."
            )
        # Detach owned arrays before returning the integrator to the pool: reinit!(erase_sol=true)
        # shrinks sol.u to length 1 and overwrites sol.u[1] in place, while steps 2:end are freshly
        # pushed arrays that are safe to transfer without a second deep copy (still guard any alias
        # to integ.u/integ.uprev).
        t_out = copy(sol.t)
        u_out = copy(sol.u)
        @inbounds for k in eachindex(u_out)
            if k == 1 || u_out[k] === integ.u || u_out[k] === integ.uprev
                u_out[k] = copy(u_out[k])
            end
        end
        ok = true
        return ChunkPropagator(u_out[end], t_out, u_out)
    finally
        if ok
            _checkin_integrator!(pool, chunk.direction, integ)
        end
    end
end

"""
    apply_propagator!(odet, prop)

Multiply `odet.u` by the chunk propagator `prop` [Glasser, Kolemen & Glasser 2018, Phys. Plasmas 25, 032507, Eq. 29].
"""
@with_pool pool function apply_propagator!(odet::OdeState, prop::ChunkPropagator)
    N = size(odet.u, 1)
    work = acquire!(pool, ComplexF64, 2N, N)
    @views work[1:N, :] .= odet.u[:, :, 1]
    @views work[(N+1):(2N), :] .= odet.u[:, :, 2]
    state_from_basis!(odet.u, prop.u, work)
end

"""
    apply_propagator_inverse!(odet, prop)

Solve the chunk propagator `prop` against `odet.u`, which carries a state across a backward chunk
[Glasser, Kolemen & Glasser 2018, Phys. Plasmas 25, 032507, Eq. 33].
"""
@with_pool pool function apply_propagator_inverse!(odet::OdeState, prop::ChunkPropagator)
    N = size(odet.u, 1)
    lhs = acquire!(pool, ComplexF64, 2N, 2N)
    rhs = acquire!(pool, ComplexF64, 2N, N)
    @views lhs[1:N, :] .= prop.u[:, :, 1]
    @views lhs[(N+1):(2N), :] .= prop.u[:, :, 2]
    @views rhs[1:N, :] .= odet.u[:, :, 1]
    @views rhs[(N+1):(2N), :] .= odet.u[:, :, 2]
    Utilities.with_blas_threads(1) do
        # `lhs \ rhs` reaches `Diagonal` before `istril`/`istriu`; keep the same dispatch order so a diagonal
        # propagator inverts via `Diagonal` exactly as the baseline `lhs \ rhs` did.
        if isdiag(lhs)
            ldiv!(Diagonal(lhs), rhs)
        elseif istril(lhs)
            ldiv!(LowerTriangular(lhs), rhs)
        elseif istriu(lhs)
            ldiv!(UpperTriangular(lhs), rhs)
        else
            ldiv!(lu!(lhs), rhs)
        end
    end
    @views odet.u[:, :, 1] .= rhs[1:N, :]
    @views odet.u[:, :, 2] .= rhs[(N+1):(2N), :]
end
