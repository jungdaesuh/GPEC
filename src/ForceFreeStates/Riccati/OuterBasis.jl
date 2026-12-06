# The solutions of the Δ' boundary-value problem on the stored radial grid.

"""
    outer_solution_basis(coefficients, propagators, chunks, columns, bases, surfaces, equil, mats, modes, fill_fractions)
        -> OuterSolutionBasis

Rebuild the solutions of the Δ' boundary-value problem [Glasser & Kolemen 2018, Phys. Plasmas 25, 082502, Eq. 37]
at every stored step of the chunk propagators and, inside the crossing distance of each surface, from its asymptotic
series at the fractions `fill_fractions` of that distance, big solution included. The cut solution leaves out the leading-order big and small
terms over the two chunks next to each surface.

### Arguments

  - `coefficients`: The BVP's solution vectors, one column per solution, from `compute_delta_prime_matrix`.
  - `propagators`, `chunks`, `columns`, `bases`: From `riccati_eulerlagrange_integration`.
  - `surfaces`: The singular surfaces `chunks` index.
  - `modes`: Mode indexing.
  - `fill_fractions`: From `crossing_fill_fractions`.
"""
function outer_solution_basis(coefficients::Matrix{ComplexF64}, propagators::Vector{ChunkPropagator},
    chunks::Vector{IntegrationChunk}, columns, bases::AbstractDict, surfaces::Vector{SingType},
    equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, modes::ModeIndices, fill_fractions::Vector{Float64})
    (; stored, slots) = columns
    N = modes.numpert_total
    nsol = size(coefficients, 2)
    i_crossings = findall(c -> c.needs_crossing, chunks)
    chunk_coefficients = basis_chunk_coefficients(coefficients, propagators, chunks, columns)

    # Inside the crossing distance the solutions are their series on each side, with every coefficient they carry.
    fills = Tuple{Float64,Array{ComplexF64,3}}[]
    for ic in i_crossings
        surface = surfaces[chunks[ic].ising]
        basis = bases[chunks[ic].ising]
        for (sig, series, i) in ((-1.0, basis.left_series, ic), (1.0, basis.right_series, ic + 1))
            append!(fills, crossing_fill(series, chunk_coefficients[i], surface.psifac, sig, basis.dpsi, fill_fractions))
        end
    end
    # Where each node, the stored steps of every chunk and then the series nodes, falls on the grid sorted in ψ.
    place = invperm(sortperm([[propagators[i].psi[k] for i in eachindex(chunks) for k in stored[i]]; first.(fills)]))
    ngrid = length(place)

    psi = Vector{Float64}(undef, ngrid)
    q = Vector{Float64}(undef, ngrid)
    xi = Array{ComplexF64}(undef, N, ngrid, nsol)
    xi_deriv = Array{ComplexF64}(undef, N, ngrid, nsol)
    # ξ and ξ′ of the state `u` at ψ, into `node`, computing du1 only (skipping G_spline and du2).
    function store!(node, psi_node, u, du1, hints, singfac_vec, fmat_lower, kmat)
        psi[node] = psi_node
        q[node] = _el_du1_ideal_scratch!(du1, @view(u[:, :, 1]), @view(u[:, :, 2]),
            equil, mats, modes, psi_node, hints[1], hints[2], singfac_vec, fmat_lower, kmat)
        @views xi[:, node, :] .= u[:, :, 1]
        @views xi_deriv[:, node, :] .= du1
    end
    Utilities.with_blas_threads(1) do
        use_threads = Utilities._use_threads() && length(chunks) >= 2
        # Warm spline transposes serially on the first stored chunk when threading.
        first_chunk = findfirst(i -> !isempty(stored[i]), eachindex(chunks))
        if use_threads && first_chunk !== nothing
            u0 = Array{ComplexF64,3}(undef, N, nsol, 2)
            du1_0 = Matrix{ComplexF64}(undef, N, nsol)
            sf0 = Vector{Float64}(undef, N)
            fm0 = Matrix{ComplexF64}(undef, N, N)
            km0 = Matrix{ComplexF64}(undef, N, N)
            hints0 = (Ref(1), Ref(1))
            k0 = stored[first_chunk][1]
            store!(place[slots[first_chunk]+1], propagators[first_chunk].psi[k0],
                state_from_basis!(u0, propagators[first_chunk].steps[k0], chunk_coefficients[first_chunk]),
                du1_0, hints0, sf0, fm0, km0)
        end
        if use_threads
            Threads.@threads :greedy for i in eachindex(chunks)
                isempty(stored[i]) && continue
                local u = Array{ComplexF64,3}(undef, N, nsol, 2)
                local du1 = Matrix{ComplexF64}(undef, N, nsol)
                local sf_vec = Vector{Float64}(undef, N)
                local fmat_l = Matrix{ComplexF64}(undef, N, N)
                local kmat_l = Matrix{ComplexF64}(undef, N, N)
                local hints = (Ref(1), Ref(1))
                for (j, k) in enumerate(stored[i])
                    store!(place[slots[i]+j], propagators[i].psi[k],
                        state_from_basis!(u, propagators[i].steps[k], chunk_coefficients[i]),
                        du1, hints, sf_vec, fmat_l, kmat_l)
                end
            end
        else
            let u = Array{ComplexF64,3}(undef, N, nsol, 2),
                du1 = Matrix{ComplexF64}(undef, N, nsol),
                sf_vec = Vector{Float64}(undef, N),
                fmat_l = Matrix{ComplexF64}(undef, N, N),
                kmat_l = Matrix{ComplexF64}(undef, N, N),
                hints = (Ref(1), Ref(1))
                for i in eachindex(chunks)
                    isempty(stored[i]) && continue
                    for (j, k) in enumerate(stored[i])
                        store!(place[slots[i]+j], propagators[i].psi[k],
                            state_from_basis!(u, propagators[i].steps[k], chunk_coefficients[i]),
                            du1, hints, sf_vec, fmat_l, kmat_l)
                    end
                end
            end
        end
    end

    series_du1 = Matrix{ComplexF64}(undef, N, nsol)
    series_sf = Vector{Float64}(undef, N)
    series_fm = Matrix{ComplexF64}(undef, N, N)
    series_km = Matrix{ComplexF64}(undef, N, N)
    series_hints = (Ref(1), Ref(1))
    for (k, (psi_node, u)) in enumerate(fills)
        store!(place[slots[end]+k], psi_node, u, series_du1, series_hints, series_sf, series_fm, series_km)
    end

    xi_cut = copy(xi)
    cut_range = Matrix{Float64}(undef, length(i_crossings), 2)
    leading = Array{ComplexF64,3}(undef, N, 2, 2)
    for (j, ic) in enumerate(i_crossings)
        surface = surfaces[chunks[ic].ising]
        ipert = 1 + surface.m[1] - modes.mlow + (surface.n[1] - modes.nlow) * modes.mpert
        cut_range[j, 1] = chunks[ic].psi_start
        cut_range[j, 2] = chunks[ic+1].psi_end
        basis = bases[chunks[ic].ising]
        sides = ((basis.left_series, ic, findall(p -> cut_range[j, 1] <= p < surface.psifac, psi)),
            (basis.right_series, ic + 1, findall(p -> surface.psifac < p <= cut_range[j, 2], psi)))
        for (series, i, nodes) in sides
            cc = chunk_coefficients[i]
            for node in nodes
                sing_get_ua_res_cut!(leading, series, abs(psi[node] - surface.psifac))
                @inbounds for col in 1:nsol
                    b_c = cc[ipert, col]
                    s_c = cc[ipert + N, col]
                    for row in 1:N
                        xi_cut[row, node, col] -= leading[row, 1, 1] * b_c + leading[row, 2, 1] * s_c
                    end
                end
            end
        end
    end
    return OuterSolutionBasis(psi, q, fill(false, ngrid), xi, xi_deriv, xi_cut, cut_range)
end

"""
    basis_chunk_coefficients(coefficients, propagators, chunks, columns) -> Vector{Matrix{ComplexF64}}

Per chunk, the 2N × nsol matrix that its propagator's stored steps multiply to give the solutions `coefficients`
of the Δ' boundary-value problem there.
"""
function basis_chunk_coefficients(coefficients::Matrix{ComplexF64}, propagators::Vector{ChunkPropagator},
    chunks::Vector{IntegrationChunk}, columns)
    (; axis_state, starts) = columns
    N = size(axis_state, 2)
    matrix(i) = [propagators[i].u[:, :, 1]; propagators[i].u[:, :, 2]]
    i_crossings = findall(c -> c.needs_crossing, chunks)
    msing = length(i_crossings)
    chunk_coefficients = Vector{Matrix{ComplexF64}}(undef, length(chunks))

    # Axis side: the BVP's axis coefficients multiply the orthonormalized `axis_state`; trace them to each chunk's
    # start columns as `restore_solution_columns!` does.
    axis_columns = qr(axis_state).R \ coefficients[1:N, :]
    for i in (i_crossings[1]-1):-1:1
        chunk_end = matrix(i) * starts[i]
        axis_columns = chunk_end[(N+1):(2N), :] \ axis_columns
        chunk_coefficients[i] = starts[i] * axis_columns
    end

    for j in 1:msing
        ic = i_crossings[j]
        # The crossing chunk starts from the left basis; the forward chunks before it, back to the matching point,
        # from the state at their lower end.
        chunk_coefficients[ic] = coefficients[_col_left(j, N), :]
        state = matrix(ic) * chunk_coefficients[ic]
        range_L = j == 1 ? (1:0) : _midpoint_shoot_range(chunks, i_crossings, j, msing; side=:left)
        for i in reverse(range_L)
            state = matrix(i) \ state
            chunk_coefficients[i] = state
        end
        # The chunk after the surface starts from the right basis; the rest multiply on.
        range_R = _midpoint_shoot_range(chunks, i_crossings, j, msing; side=:right)
        chunk_coefficients[ic+1] = coefficients[_col_right(j, N), :]
        for i in range_R[2:end]
            chunk_coefficients[i] = matrix(i - 1) * chunk_coefficients[i-1]
        end
    end
    return chunk_coefficients
end
