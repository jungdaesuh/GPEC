"""
    riccati_eulerlagrange_integration(ctrl, equil, mats, intr) -> (odet, riccati)

Integrate the Euler-Lagrange equations from the axis to `intr.psilim` with parallel chunk propagators
[Glasser, Kolemen & Glasser 2018, Phys. Plasmas 25, 032507; Glasser & Kolemen 2018, Phys. Plasmas 25, 082502].

Returns `odet`, whose stores hold the solution at every stored solver step in columns that are continuous in ψ
and equal (S, I), S = U₁U₂⁻¹, at the edge, and `riccati`, the inputs of `compute_delta_prime_matrix` and
`outer_solution_basis`: `(; propagators, chunks, columns, bases)`, with `columns` from
`_assemble_propagators_serially!` and `bases` from `asymptotic_bases`.
"""
function riccati_eulerlagrange_integration(
    ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines, intr::ForceFreeStatesInternal
)
    return Utilities.with_blas_threads(1) do
        odet = _initialize_parallel_odet(ctrl, equil, mats, intr)
        chunks = balance_integration_chunks(chunk_el_integration_bounds(odet, ctrl, intr; bidirectional=true), ctrl, intr)
        bases = asymptotic_bases(chunks, ctrl, equil, mats, intr)
        if intr.verbose
            @info "   ψ = $((@sprintf "%.3f" odet.psifac)),  q = $((@sprintf "%.3f" equil.profiles.q_spline(odet.psifac)))"
            @info "   Riccati FM: $(length(chunks)) chunks over $(Threads.nthreads()) thread$(Threads.nthreads() == 1 ? "" : "s")"
        end

        rtol = ctrl.algorithm.eulerlagrange_tolerance
        propagators = chunk_propagators(chunks, bases, rtol, equil, mats, ModeIndices(intr))
        odet.total_steps += sum(p -> length(p.psi) - 1, propagators)
        edge_scan_active = ctrl.dW_edge_scan_start < intr.psilim
        columns = _assemble_propagators_serially!(odet, propagators, chunks, ctrl, equil, intr;
            populate_u_store=edge_scan_active ? :edge : :none)

        if scan_edge_dW!(odet, ctrl, equil, mats, intr)
            # The edge moved in: shorten the chunk list and multiply the propagators again over the new domain.
            rebuild = truncate_chunks!(chunks, intr.psilim, intr.msing)
            resize!(propagators, length(chunks))
            if rebuild !== nothing
                start = propagator_start(chunks, rebuild, bases, intr.numpert_total)
                propagators[rebuild] = chunk_propagator(chunks[rebuild], start, rtol, equil, mats, ModeIndices(intr))
            end
            fill!(odet.u, 0)
            initialize_el_at_axis!(odet, ctrl, mats, equil.profiles, intr)
            columns = _assemble_propagators_serially!(odet, propagators, chunks, ctrl, equil, intr;
                populate_u_store=:none)
        end
        compute_delta_prime_from_ca!(odet, intr, equil)

        if intr.verbose
            @info "Evaluating fixed-boundary stability criterion"
        end
        odet.nzero = _evaluate_riccati_stability_criterion!(odet, propagators, columns, equil.profiles; npert=intr.npert)
        restore_solution_columns!(odet, propagators, chunks, columns)
        fill_crossings!(odet, bases, crossing_fill_fractions(ctrl), equil, intr)

        return odet, (; propagators, chunks, columns, bases)
    end
end

# OdeState at the axis start, with empty stores.
function _initialize_parallel_odet(ctrl::ForceFreeStatesControl,
    equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines,
    intr::ForceFreeStatesInternal)
    odet = OdeState(intr.numpert_total, 1, 1, intr.msing)
    initialize_el_at_axis!(odet, ctrl, mats, equil.profiles, intr)
    odet.new = false
    fill!(odet.unorm0, 1.0)
    return odet
end

# Every chunk's propagator, integrated across threads from inputs none of them can modify.
function chunk_propagators(chunks::Vector{IntegrationChunk}, bases::AbstractDict, rtol::Float64,
    equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, modes::ModeIndices)
    propagators = Vector{ChunkPropagator}(undef, length(chunks))
    # One integrator pool for this call only, so no state leaks between solves.
    pool = _RiccatiIntegratorPool()
    Utilities.with_blas_threads(1) do
        # Chunks differ in cost, so each task takes the next one when it is free.
        if Utilities._use_threads() && length(chunks) >= 2
            Threads.@threads :greedy for i in eachindex(chunks)
                propagators[i] = chunk_propagator(chunks[i], propagator_start(chunks, i, bases, modes.numpert_total),
                    rtol, equil, mats, modes, pool)
            end
        else
            for i in eachindex(chunks)
                propagators[i] = chunk_propagator(chunks[i], propagator_start(chunks, i, bases, modes.numpert_total),
                    rtol, equil, mats, modes, pool)
            end
        end
    end
    return propagators
end

# Solver steps of a chunk whose states are stored, in increasing ψ: every `save_interval`-th, all from
# `dW_edge_scan_start` on, and the upper end. `after_crossing` adds the first, the state right of the surface.
function stored_step_indices(prop::ChunkPropagator, chunk::IntegrationChunk, after_crossing::Bool, ctrl::ForceFreeStatesControl)
    nstep = length(prop.psi)
    order = chunk.direction == 1 ? ((after_crossing ? 1 : 2):1:nstep) : ((nstep-1):-1:1)
    return [k for (i, k) in enumerate(order) if
            i == length(order) || i % ctrl.algorithm.save_interval == 0 || prop.psi[k] >= ctrl.dW_edge_scan_start]
end

# Multiply the chunk propagators from the axis outward, crossing each singular surface, and fill `odet`'s stores.
# `populate_u_store` controls how much of `odet.u_store` is populated with reduced `(S, I)` states:
#   - `:all`  - every stored step (default for direct callers)
#   - `:edge` - only steps with `psi >= ctrl.dW_edge_scan_start` (consumed by `scan_edge_dW!`)
#   - `:none` - skip writing `u_store` (stability is evaluated on the fly, then `restore_solution_columns!` writes once)
function _assemble_propagators_serially!(odet::OdeState, propagators::Vector{ChunkPropagator},
    chunks::Vector{IntegrationChunk}, ctrl::ForceFreeStatesControl,
    equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal;
    populate_u_store::Symbol=:all)
    N = intr.numpert_total
    stored = [stored_step_indices(propagators[i], chunks[i], i > 1 && chunks[i-1].needs_crossing, ctrl) for i in eachindex(chunks)]
    slots = cumsum([0; length.(stored)])
    odet.step = slots[end]
    odet.psi_store = Vector{Float64}(undef, odet.step)
    odet.q_store = Vector{Float64}(undef, odet.step)
    odet.u_store = Array{ComplexF64}(undef, N, N, 2, odet.step)

    starts = Vector{Matrix{ComplexF64}}(undef, length(chunks))
    continuations = Dict{Int,Matrix{ComplexF64}}()
    axis_state = Matrix{ComplexF64}(undef, 0, 0)
    for (i, chunk) in enumerate(chunks)
        if chunk.needs_crossing
            isempty(axis_state) && (axis_state = [odet.u[:, :, 1]; odet.u[:, :, 2]])
            apply_propagator_inverse!(odet, propagators[i])
            starts[i] = [odet.u[:, :, 1]; odet.u[:, :, 2]]
            continuations[i] = cross_singular_surface!(odet, intr, chunk.ising)
            odet.psifac = chunks[i+1].psi_start
        else
            starts[i] = [odet.u[:, :, 1]; odet.u[:, :, 2]]
            apply_propagator!(odet, propagators[i])
            renormalize_riccati_inplace!(odet.u, N)
            odet.psifac = chunk.psi_end
        end
        if intr.verbose
            @info "   ψ = $((@sprintf "%.3f" odet.psifac)),  q= $((@sprintf "%.3f" equil.profiles.q_spline(odet.psifac))),  steps = $(slots[i+1])"
        end
    end
    odet.q = equil.profiles.q_spline(odet.psifac)
    qhint = Ref(1)
    for (i, prop) in enumerate(propagators), (j, k) in enumerate(stored[i])
        odet.psi_store[slots[i]+j] = prop.psi[k]
        odet.q_store[slots[i]+j] = equil.profiles.q_spline(prop.psi[k]; hint=qhint)
    end
    if populate_u_store === :all
        store_propagated!(odet.u_store, propagators, starts, stored, slots; reduce=true)
    elseif populate_u_store === :edge
        store_propagated!(odet.u_store, propagators, starts, stored, slots;
            reduce=true, min_psi=ctrl.dW_edge_scan_start)
    elseif populate_u_store !== :none
        throw(ArgumentError("populate_u_store must be :all, :edge, or :none, got :$populate_u_store"))
    end
    return (; axis_state, starts, stored, slots, continuations)
end

# Fill `u_store` with each chunk's propagator at its stored steps times that chunk's `coefficients` (2N × N),
# reduced to (S, I) when `reduce`. When `min_psi` is finite, only steps with `psi >= min_psi` are computed.
function store_propagated!(u_store::Array{ComplexF64,4}, propagators::Vector{ChunkPropagator},
    coefficients::Vector{Matrix{ComplexF64}}, stored::Vector{Vector{Int}}, slots::Vector{Int};
    reduce::Bool, min_psi::Float64=-Inf)
    N = size(u_store, 1)
    Utilities.with_blas_threads(1) do
        function _store_chunk!(i::Int, u::Array{ComplexF64,3}, U2_work::Matrix{ComplexF64})
            prop = propagators[i]
            idxs = stored[i]
            # Skip chunks whose stored steps all lie below min_psi.
            if isfinite(min_psi) && !any(k -> prop.psi[k] >= min_psi, idxs)
                return nothing
            end
            for (j, k) in enumerate(idxs)
                isfinite(min_psi) && prop.psi[k] < min_psi && continue
                state_from_basis!(u, prop.steps[k], coefficients[i])
                reduce && renormalize_riccati_inplace!(u, N, U2_work)
                @views u_store[:, :, :, slots[i]+j] .= u
            end
            return nothing
        end
        if Utilities._use_threads() && length(propagators) >= 2
            Threads.@threads :greedy for i in eachindex(propagators)
                local u = Array{ComplexF64,3}(undef, N, N, 2)
                local U2_work = reduce ? Matrix{ComplexF64}(undef, N, N) : Matrix{ComplexF64}(undef, 0, 0)
                _store_chunk!(i, u, U2_work)
            end
        else
            let u = Array{ComplexF64,3}(undef, N, N, 2),
                U2_work = reduce ? Matrix{ComplexF64}(undef, N, N) : Matrix{ComplexF64}(undef, 0, 0)

                for i in eachindex(propagators)
                    _store_chunk!(i, u, U2_work)
                end
            end
        end
    end
end

# Reconstruct a single reduced `(S, I)` state at global step index `istep` on demand (used only
# when a sign change in `crit_store` needs midpoint zero-crossing confirmation).
function _riccati_reduced_state_at!(
    u::Array{ComplexF64,3},
    U2_work::Matrix{ComplexF64},
    propagators::Vector{ChunkPropagator},
    starts::Vector{Matrix{ComplexF64}},
    stored::Vector{Vector{Int}},
    slots::Vector{Int},
    istep::Int
)
    # Find chunk `ic` whose stored range `(slots[ic]+1):slots[ic+1]` contains `istep`.
    ic = searchsortedlast(slots, istep - 1)
    j = istep - slots[ic]
    k = stored[ic][j]
    state_from_basis!(u, propagators[ic].steps[k], starts[ic])
    renormalize_riccati_inplace!(u, size(u, 1), U2_work)
    return u
end

# Evaluate fixed-boundary stability across one chunk's stored steps using task-local scratch.
function _evaluate_riccati_chunk_stability!(
    crit_store::Vector{Float64},
    nonherm::Vector{Bool},
    psi_store::Vector{Float64},
    prop::ChunkPropagator,
    coeff::Matrix{ComplexF64},
    idxs::Vector{Int},
    base::Int,
    profiles::Equilibrium.ProfileSplines,
    N::Int,
    npert::Int
)
    u = Array{ComplexF64,3}(undef, N, N, 2)
    U2_work = Matrix{ComplexF64}(undef, N, N)
    scr = _StabilityScratch(N, npert)
    hint = Ref(1)
    for (j, k) in enumerate(idxs)
        istep = base + j
        state_from_basis!(u, prop.steps[k], coeff)
        renormalize_riccati_inplace!(u, N, U2_work)
        # `u[:, :, 1]` holds reduced S = U₁U₂⁻¹ directly (skipping redundant lu!(I)).
        crit, nonherm[istep] = _compute_smallest_eigenvalue_from_wp_inv!(@view(u[:, :, 1]), scr)
        crit_store[istep] = crit * profiles.dVdpsi_spline(psi_store[istep]; hint=hint)^2
    end
    return nothing
end

# Compute `odet.crit_store` and zero-crossing count on the fly from per-chunk reduced `(S, I)`
# states during a single parallel pass without writing `(S, I)` into `odet.u_store`.
function _evaluate_riccati_stability_criterion!(
    odet::OdeState,
    propagators::Vector{ChunkPropagator},
    columns,
    profiles::Equilibrium.ProfileSplines;
    npert::Int=1
)
    (; starts, stored, slots) = columns
    nstep = odet.step
    N = size(odet.u, 1)
    resize!(odet.crit_store, nstep)
    nonherm = fill(false, nstep)

    if nstep > 0
        Utilities.with_blas_threads(1) do
            if Utilities._use_threads() && length(propagators) >= 2
                Threads.@threads :greedy for i in eachindex(propagators)
                    idxs = stored[i]
                    isempty(idxs) && continue
                    _evaluate_riccati_chunk_stability!(odet.crit_store, nonherm, odet.psi_store,
                        propagators[i], starts[i], idxs, slots[i], profiles, N, npert)
                end
            else
                for i in eachindex(propagators)
                    idxs = stored[i]
                    isempty(idxs) && continue
                    _evaluate_riccati_chunk_stability!(odet.crit_store, nonherm, odet.psi_store,
                        propagators[i], starts[i], idxs, slots[i], profiles, N, npert)
                end
            end
        end
    end

    # Confirm sign changes using the exact reduced (S, I) endpoints at only the crossing steps.
    nzero = 0
    if nstep >= 2
        u_curr = Array{ComplexF64,3}(undef, N, N, 2)
        u_prev = Array{ComplexF64,3}(undef, N, N, 2)
        u_mid = Array{ComplexF64,3}(undef, N, N, 2)
        U2_work = Matrix{ComplexF64}(undef, N, N)
        scr = _StabilityScratch(N, npert)
        for istep in 2:nstep
            crit, crit_prev = odet.crit_store[istep], odet.crit_store[istep-1]
            crit * crit_prev < 0 || continue
            psi = odet.psi_store[istep]
            fac = crit / (crit - crit_prev)
            psi_mid = psi - fac * (psi - odet.psi_store[istep-1])
            _riccati_reduced_state_at!(u_curr, U2_work, propagators, starts, stored, slots, istep)
            _riccati_reduced_state_at!(u_prev, U2_work, propagators, starts, stored, slots, istep - 1)
            @. u_mid = u_curr - fac * (u_curr - u_prev)
            # Linear combination of two (S, I) states keeps U₂ == I, so reduced=true is exact.
            crit_mid = first(_compute_smallest_eigenvalue_with_scratch!(u_mid, scr; reduced=true)) *
                       profiles.dVdpsi_spline(psi_mid; hint=odet.spline_hint)^2
            confirmed = (crit_mid - crit) * (crit_mid - crit_prev) < 0 && abs(crit_mid) < 0.5 * min(abs(crit), abs(crit_prev))
            if confirmed
                @info "Zero crossing detected at ψ = $(@sprintf("%.3f", psi_mid))"
                nzero += 1
            end
        end
    end

    nonherm_count = count(nonherm)
    if nonherm_count > 0
        @warn "W inverse matrix was non-Hermitian beyond tolerance at $nonherm_count integration step(s)"
    end

    return nzero
end

# Rewrite `odet.u_store` from (S, I) into solution columns that are continuous in ψ and equal (S, I) at the edge:
# what `transform_u!` leaves for the forward integrator.
function restore_solution_columns!(odet::OdeState, propagators::Vector{ChunkPropagator},
    chunks::Vector{IntegrationChunk}, columns)
    (; starts, stored, slots, continuations) = columns
    N = size(odet.u, 1)
    edge_columns = Matrix{ComplexF64}(I, N, N)   # each chunk's start columns in terms of the edge columns
    coefficients = similar(starts)
    for i in reverse(eachindex(chunks))
        if chunks[i].needs_crossing
            edge_columns = continuations[i] * edge_columns
        else
            chunk_end = [propagators[i].u[:, :, 1]; propagators[i].u[:, :, 2]] * starts[i]
            edge_columns = chunk_end[(N+1):(2N), :] \ edge_columns
        end
        coefficients[i] = starts[i] * edge_columns
    end
    store_propagated!(odet.u_store, propagators, coefficients, stored, slots; reduce=false)
end

"""
    truncate_chunks!(chunks, psi_edge, msing) -> Union{Int,Nothing}

Cut `chunks` back to an edge at `psi_edge`: drop those past it, end the straddling one at it, and turn a
crossing chunk whose surface is no longer in the plasma into a forward chunk. An edge at the right boundary of
a surface keeps the chunk after its crossing, at zero width. Returns the index of a chunk that changed and so
must be re-integrated.
"""
function truncate_chunks!(chunks::Vector{IntegrationChunk}, psi_edge::Real, msing::Int)
    last = findlast(i -> chunks[i].psi_start < psi_edge || (i > 1 && chunks[i-1].needs_crossing && chunks[i].psi_start == psi_edge),
        eachindex(chunks))
    last === nothing && error("truncate_chunks!: edge ψ=$psi_edge lies before all chunk starts")
    resize!(chunks, last)
    c = chunks[last]
    # Truncation drops surfaces from the outside, so ising <= msing means the surface survived.
    crosses = c.needs_crossing && c.ising <= msing
    (c.psi_end > psi_edge || crosses != c.needs_crossing) || return nothing
    chunks[last] = IntegrationChunk(; psi_start=c.psi_start, psi_end=min(c.psi_end, psi_edge),
        needs_crossing=crosses, ising=crosses ? c.ising : 0, direction=crosses ? c.direction : 1)
    return last
end
