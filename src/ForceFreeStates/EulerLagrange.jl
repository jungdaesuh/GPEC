"""
EdgeScanState

Holds the state and results for the edge dW stability scan over ψ ∈ [dW_edge_scan_start, psilim].
Initialized and populated by `findmax_dW_edge!`; results written to HDF5 under `EdgeScan/`.
The energies are generalized (W, N) pencil values: power-normalized and invariant to the
working (Jacobian) coordinate (see `power_norm_matrix!`).

## Fields

  - `wvmat` - Precomputed wv matrix spline (raw, no singfac); singfac applied analytically in `free_compute_total`.
  - `wv_hint::Base.RefValue{Int}` - Search hint for wvmat spline (different grid from equilibrium profiles).
  - `psi, q` - ψ and q values at each edge scan step.
  - `total_eigenvalue, plasma_energy, vacuum_energy, vacuum_eigenvalue` - Power-normalized energy components at each step (NaN for steps where the wp solve was singular).
    These drive the truncation choice and are written to `EdgeScan/`.
"""
@kwdef mutable struct EdgeScanState
    numpert_total::Int
    N_edge::Int

    # Vacuum matrix spline and evaluation infrastructure; built only when an edge scan runs
    wvmat::Union{Nothing,CubicSeriesInterpolant{Float64,ComplexF64}} = nothing
    wv_hint::Base.RefValue{Int} = Ref(1)

    # Scan results; NaN where the wp solve was singular
    psi::Vector{Float64} = Vector{Float64}(undef, N_edge)
    q::Vector{Float64} = Vector{Float64}(undef, N_edge)
    total_eigenvalue::Vector{ComplexF64} = fill(complex(NaN), N_edge)
    plasma_energy::Vector{ComplexF64} = fill(complex(NaN), N_edge)
    vacuum_energy::Vector{ComplexF64} = fill(complex(NaN), N_edge)
    vacuum_eigenvalue::Vector{Float64} = fill(NaN, N_edge)
end

EdgeScanState(numpert_total::Int, N_edge::Int) = EdgeScanState(; numpert_total, N_edge)

"""
OdeState

Mutable state of a Forward Euler-Lagrange integration: the stored solution, Gaussian-reduction
records needed to undo it, and singular-surface asymptotic coefficients.

## Fields

  - `numpert_total::Int` - Total number of (m, n) modes.
  - `numunorms_init::Int` - Allocated number of Gaussian-reduction records.
  - `msing::Int` - Number of singular surfaces (sizes `ca_l`/`ca_r`).
  - `numsteps_init::Int` - Initial allocation of stored steps.
  - `step::Int` - Index of the next stored step (1-based).
  - `total_steps::Int` - Total ODE steps taken, saved or not.
  - `psi_store::Vector{Float64}` - ψ at each stored step.
  - `q_store::Vector{Float64}` - q at each stored step.
  - `u_store::Array{ComplexF64,4}` - Solution `(u₁, u₂)` at each stored step, shape `(numpert_total, numpert_total, 2, nstep)`.
  - `du_store::Array{ComplexF64,3}` - du₁/dψ at each stored step, shape `(numpert_total, numpert_total, step)`; empty until `materialize_derivative_stores!` fills it (the
    galerkin-matched path supplies it at construction).
  - `xi_s_store::Array{ComplexF64,3}` - Clebsch displacement Ξ_s (Glasser 2016 Eq. 18) at each stored step; empty until materialized, like `du_store`.
  - `du_store_populated::Bool` - True once `du_store`/`xi_s_store` hold valid data in the final basis.
  - `crit_store::Vector{Float64}` - Critical eigenvalue (smallest eigenvalue of W⁻¹) at each stored step.
  - `ca_r::Array{ComplexF64,4}` - Asymptotic coefficients right of each singular surface, shape `(numpert_total, numpert_total, 2, msing)`.
  - `ca_l::Array{ComplexF64,4}` - Asymptotic coefficients left of each singular surface, same shape.
  - `ca_populated::Bool` - True once an ideal crossing has filled `ca_l`/`ca_r`; false on kinetic and galerkin-matched runs, where the writer emits zero-extent datasets.
  - `edge_scan::EdgeScanState` - Edge dW scan results; a disabled sentinel (`N_edge = 0`) unless `findmax_dW_edge!` ran.
  - `psifac::Float64` - Current ψ of the integrator.
  - `q::Float64` - q at `psifac`.
  - `u::Array{ComplexF64,3}` - Current solution, shape `(numpert_total, numpert_total, 2)`.
  - `ising_start::Int` - Index of the last singular surface inside the starting ψ.
  - `needs_crossing::Bool` - Whether a rational surface must be crossed after the current region.
  - `nzero::Int` - Number of detected zero crossings of the critical eigenvalue.
  - `new::Bool` - Whether the next norm call records fresh reference norms `unorm0`.
  - `unorm::Vector{Float64}` - Current solution-column norms.
  - `unorm0::Vector{Float64}` - Reference norms since the last reduction.
  - `ifix::Int` - Number of Gaussian reductions performed.
  - `index::Array{Int,2}` - Pivot column order for each reduction, shape `(numpert_total, numunorms_init)`.
  - `sing_flag::Vector{Bool}` - Whether each reduction was at a singular surface.
  - `zeroed_idx::Vector{Vector{Int}}` - For each ideal crossing, the positions in `index` of the zeroed resonant solutions.
  - `fixfac::Array{ComplexF64,3}` - Gaussian-reduction factors, shape `(numpert_total, numpert_total, numunorms_init)`.
  - `fixstep::Vector{Int64}` - Last stored step before each reduction.
  - `spline_hint::Base.RefValue{Int}` - Shared interval hint for profile splines evaluated at the same ψ.
  - `mats_hint::Base.RefValue{Int}` - Interval hint for the matrix splines; per `OdeState`, so per-thread copies do not race.
"""
@kwdef mutable struct OdeState
    # Initialization parameters
    numpert_total::Int
    numunorms_init::Int
    msing::Int
    numsteps_init::Int

    # Saved data throughout integration
    step::Int = 1
    total_steps::Int = 0
    psi_store::Vector{Float64} = Vector{Float64}(undef, numsteps_init)
    q_store::Vector{Float64} = Vector{Float64}(undef, numsteps_init)
    u_store::Array{ComplexF64,4} = Array{ComplexF64}(undef, numpert_total, numpert_total, 2, numsteps_init)
    du_store::Array{ComplexF64,3} = Array{ComplexF64}(undef, numpert_total, numpert_total, 0)
    xi_s_store::Array{ComplexF64,3} = Array{ComplexF64}(undef, numpert_total, numpert_total, 0)
    du_store_populated::Bool = false
    crit_store::Vector{Float64} = Vector{Float64}(undef, numsteps_init)
    ca_r::Array{ComplexF64,4} = zeros(ComplexF64, numpert_total, numpert_total, 2, msing)
    ca_l::Array{ComplexF64,4} = zeros(ComplexF64, numpert_total, numpert_total, 2, msing)
    ca_populated::Bool = false

    edge_scan::EdgeScanState = EdgeScanState(numpert_total, 0)

    # Data for integrator
    psifac::Float64 = 0.0
    q::Float64 = 0.0
    u::Array{ComplexF64,3} = zeros(ComplexF64, numpert_total, numpert_total, 2)
    ising_start::Int = 0
    needs_crossing::Bool = false
    nzero::Int = 0

    # Used for Gaussian reduction
    new::Bool = true
    unorm::Vector{Float64} = zeros(Float64, numpert_total)
    unorm0::Vector{Float64} = zeros(Float64, numpert_total)
    ifix::Int = 0
    index::Array{Int,2} = zeros(Int, numpert_total, numunorms_init)
    sing_flag::Vector{Bool} = falses(numunorms_init)
    zeroed_idx::Vector{Vector{Int}} = [Int[] for _ in 1:numunorms_init]
    fixfac::Array{ComplexF64,3} = zeros(ComplexF64, numpert_total, numpert_total, numunorms_init)
    fixstep::Vector{Int64} = zeros(Int64, numunorms_init)

    # Spline interval hints
    spline_hint::Base.RefValue{Int} = Ref(1)
    mats_hint::Base.RefValue{Int} = Ref(1)
end

OdeState(numpert_total::Int, numsteps_init::Int, numunorms_init::Int, msing::Int) =
    OdeState(; numpert_total, numsteps_init, numunorms_init, msing)

"""
    compute_delta_prime_from_ca!(odet, intr, equil)

**Stub, not physically valid.** Fill each surface's `delta_prime` with the per-surface estimate
`(1 - ca_l[i,c,2,s]) / (4π²·psio)` from the asymptotic coefficients, `c` being the column in which the small
solution of resonance `i` starts. It ignores inter-surface coupling and the vacuum, so it does not agree with the
physical `ForceFreeStatesResult.delta_prime`.
"""
function compute_delta_prime_from_ca!(odet::OdeState, intr::ForceFreeStatesInternal, equil::Equilibrium.PlasmaEquilibrium)
    denom = (2π)^2 * equil.psio  # = twopi * chi1 in SingularCoupling.jl
    for s in 1:intr.msing
        sing = intr.sing[s]
        n_modes = length(sing.m)
        resize!(intr.sing[s].delta_prime, n_modes)
        for i in 1:n_modes
            ipert_res = 1 + sing.m[i] - intr.mlow + (sing.n[i] - intr.nlow) * intr.mpert
            column = 1 <= ipert_res <= intr.numpert_total ? findfirst(isone, @view odet.ca_r[ipert_res, :, 2, s]) : nothing
            intr.sing[s].delta_prime[i] = column === nothing ? 0.0 + 0.0im : (1 - odet.ca_l[ipert_res, column, 2, s]) / denom
        end
    end
end

# Empirical (a, b) of STRIDE's log-divergent ODE cost model at the axis, rational surfaces and edge.
# Changing them changes the chunk split, and hence every Riccati output.
const ODE_COST_AXIS = (a=39695.0, b=212830.0)
const ODE_COST_RAT = (a=17147.0, b=470710.0)
const ODE_COST_EDGE = (a=1646.0, b=4683.0)

"""
    ode_itime_cost(psi1, psi2, intr) -> Float64

Relative ODE integration cost of [ψ₁, ψ₂] from STRIDE's empirical log-divergent model (Glasser 2018),
with coefficients `ODE_COST_AXIS`, `ODE_COST_RAT`, `ODE_COST_EDGE`. Additive over sub-intervals,
so `balance_integration_chunks` can bisect for equal cost.
"""
function ode_itime_cost(psi1::Float64, psi2::Float64, intr::ForceFreeStatesInternal)
    _logdiv(a, b, x1, x2) = (a / b) * abs(log(1.0 + b * abs(x2)) - log(1.0 + b * abs(x1)))

    cost = _logdiv(ODE_COST_AXIS.a, ODE_COST_AXIS.b, psi1, psi2)
    for sing in intr.sing
        cost += _logdiv(ODE_COST_RAT.a, ODE_COST_RAT.b, psi1 - sing.psifac, psi2 - sing.psifac)
    end
    cost += _logdiv(ODE_COST_EDGE.a, ODE_COST_EDGE.b, psi1 - intr.psilim, psi2 - intr.psilim)
    return cost
end

"""
    balance_integration_chunks(chunks, ctrl, intr) -> Vector{IntegrationChunk}

Split every crossing chunk once, then the costliest chunk (`ode_itime_cost`) until there are
`ctrl.algorithm.nchunks` (`0` = auto). Splits are at the equal-cost point; the upper part keeps the crossing.
"""
function balance_integration_chunks(chunks::Vector{IntegrationChunk}, ctrl::ForceFreeStatesControl, intr::ForceFreeStatesInternal)
    function split(chunk::IntegrationChunk)
        half_cost = ode_itime_cost(chunk.psi_start, chunk.psi_end, intr) / 2
        lo, hi = chunk.psi_start, chunk.psi_end
        for _ in 1:50
            mid = (lo + hi) / 2
            if ode_itime_cost(chunk.psi_start, mid, intr) < half_cost
                lo = mid
            else
                hi = mid
            end
        end
        psi_mid = (lo + hi) / 2
        return [IntegrationChunk(; psi_start=chunk.psi_start, psi_end=psi_mid, needs_crossing=false),
            IntegrationChunk(; psi_start=psi_mid, psi_end=chunk.psi_end, chunk.needs_crossing, chunk.ising, chunk.direction)]
    end

    result = IntegrationChunk[]
    for chunk in chunks
        append!(result, chunk.needs_crossing ? split(chunk) : [chunk])
    end

    target_n = length(result)
    if ctrl.algorithm.nchunks > 0
        if ctrl.algorithm.nchunks < target_n
            @warn "nchunks = $(ctrl.algorithm.nchunks) is below the $target_n chunks required by the singular surfaces crossed; clamping up."
        end
        target_n = max(ctrl.algorithm.nchunks, target_n)
    else
        # Enough sub-chunks per segment that no single long-span propagator is too ill-conditioned for the BVP
        target_n = max(target_n, 8 * (intr.msing + 1) + intr.msing)
    end

    while length(result) < target_n
        costs = [c.psi_end - c.psi_start > 1e-8 ? ode_itime_cost(c.psi_start, c.psi_end, intr) : -Inf for c in result]
        cost, costliest = findmax(costs)
        isfinite(cost) || break  # nothing left wide enough to split
        splice!(result, costliest, split(result[costliest]))
    end

    return result
end

"""
    eulerlagrange_integration(ctrl, equil, mats, intr) -> (odet, riccati)

Integrate the Euler-Lagrange equations from the axis to `intr.psilim`, crossing each singular
surface on the way. Dispatches on `ctrl.algorithm` to
[`riccati_eulerlagrange_integration`](@ref) (the chunked propagator BVP) or
[`forward_eulerlagrange_integration`](@ref). `riccati` holds the inputs of
`compute_delta_prime_matrix`; it is `nothing` on the forward branch.
"""
function eulerlagrange_integration(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal)

    if ctrl.algorithm isa Riccati
        ctrl.kinetic !== nothing && error("Riccati() does not support kinetic runs; use Forward().")
        return riccati_eulerlagrange_integration(ctrl, equil, mats, intr)
    elseif ctrl.algorithm isa Forward
        return forward_eulerlagrange_integration(ctrl, equil, mats, intr)
    elseif ctrl.algorithm isa Galerkin
        error("Galerkin() solves the Euler-Lagrange system variationally, not by ODE integration; " *
              "it is dispatched to galerkin_solve.")
    end
    error("Unknown integrator: $(typeof(ctrl.algorithm)). Expected Forward, Riccati or Galerkin.")
end

"""
    forward_eulerlagrange_integration(ctrl, equil, mats, intr; verbose=intr.verbose) -> (odet, nothing)

Forward branch of [`eulerlagrange_integration`](@ref): integrates chunk by chunk from the axis,
applying Gaussian reduction whenever a solution norm ratio exceeds `ctrl.algorithm.renorm_threshold` and undoing it
via `transform_u!` at the end, so `odet.u_store` comes back dense in the axis basis. `ctrl.algorithm`
must be a `Forward`, whose settings it reads; `verbose` overrides `intr.verbose` for progress logging.
"""
function forward_eulerlagrange_integration(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal;
    verbose::Bool=intr.verbose, _skip_edge_scan::Bool=false,
    _crossing_dpsi::Union{Nothing,AbstractVector{Float64}}=nothing,
    _bases_out::Union{Nothing,Base.RefValue{Any}}=nothing)

    if ctrl.algorithm.decouple_toroidal_modes && ctrl.kinetic === nothing &&
       intr.npert > 1 && intr.numpert_total == intr.mpert * intr.npert &&
       _ideal_mats_block_diagonal(mats, intr.mpert, intr.npert)
        edge_safe = ctrl.dW_edge_scan_start >= intr.psilim ||
                    (!ctrl.truncate_at_dW_peak && all(s -> s.psifac < ctrl.dW_edge_scan_start, intr.sing[1:intr.msing]))
        if edge_safe
            return _forward_eulerlagrange_decoupled(ctrl, equil, mats, intr; verbose)
        end
    end

    return Utilities.with_blas_threads(1) do
        # Pre-size storage closer to expected step count to avoid repeated doubling copies;
        # kinetic runs never write ca_l/ca_r.
        msing_est = max(intr.msing, intr.kmsing)
        est_steps = div(300 + 250 * msing_est, max(ctrl.algorithm.save_interval, 1))
        init_steps = min(ctrl.algorithm.numsteps_init, max(256, est_steps))
        init_unorms = min(ctrl.algorithm.numunorms_init, 32)
        msing_alloc = ctrl.kinetic !== nothing ? 0 : intr.msing
        odet = OdeState(intr.numpert_total, init_steps, init_unorms, msing_alloc)
        initialize_el_at_axis!(odet, ctrl, mats, equil.profiles, intr)

        chunks = chunk_el_integration_bounds(odet, ctrl, intr; _crossing_dpsi)
        bases = ctrl.kinetic === nothing ? asymptotic_bases(chunks, ctrl, equil, mats, intr) : nothing
        _bases_out === nothing || (_bases_out[] = bases)

        if verbose
            @info "   ψ = $((@sprintf "%.3f" odet.psifac)),  q = $((@sprintf "%.3f" equil.profiles.q_spline(odet.psifac)))"
        end

        integrator_ref = Ref{Any}(nothing)
        for chunk in chunks
            integrate_el_region!(odet, ctrl, equil, mats, intr, chunk, integrator_ref)
            if verbose
                @info "   ψ = $((@sprintf "%.3f" odet.psifac)),  q = $((@sprintf "%.3f" odet.q)),  steps = $(odet.total_steps)"
            end

            # Cross a singular surface after integration if this chunk requires it
            if chunk.needs_crossing
                if ctrl.kinetic !== nothing
                    cross_kinetic_singular_surf!(odet, ctrl, equil, mats, intr, chunk.ising)
                else
                    cross_ideal_singular_surf!(odet, ctrl, equil, intr, chunk.ising, bases[chunk.ising])
                end
            end
        end

        # `odet.step` points one past the last stored step; trim unused storage
        odet.step -= 1
        trim_storage!(odet)

        _skip_edge_scan || scan_edge_dW!(odet, ctrl, equil, mats, intr; verbose)

        if verbose
            @info "Evaluating fixed-boundary stability criterion"
        end
        odet.nzero = evaluate_stability_criterion!(odet, equil.profiles; npert=intr.npert)

        # Undo Gaussian reduction to get true solution vectors
        transform_u!(odet, intr; decouple=ctrl.algorithm.decouple_toroidal_modes && ctrl.kinetic === nothing)
        bases === nothing || fill_crossings!(odet, bases, crossing_fill_fractions(ctrl), equil, intr)

        return odet, nothing
    end
end

"""
    compute_axis_init(mats, profiles, intr, psi_low) -> (U1_init, U2_init)

Opt-in diagonal approximation to the axis Frobenius problem [Glasser Phys. Plasmas 2016 112506 Eq. 51],
evaluated at finite `psi_low` rather than in the limit ψ → 0. Used only when `frobenius_psi_max` is
positive and the integration starts at or below it.

For each mode, forms the 2×2 diagonal block of ψ_low · M from the diagonal entries of F̄⁻¹, K̄, and Ḡ,
discards mode coupling, and returns that block's eigenvector normalized so that U₂ = I (or U₁ = 1, U₂ = 0
when the momentum component underflows). The component ratio does not scale as a positive power of
`psi_low`. A negative Ḡ diagonal, including the m = 0 block, gives an imaginary conjugate pair, so the
returned U₁ is non-real and which branch is stored follows the eigen-solver's column order.
"""
function compute_axis_init(mats::MatrixSplines, profiles::Equilibrium.ProfileSplines,
    intr::ForceFreeStatesInternal, psi_low::Float64)
    N = intr.numpert_total
    hint = Ref(1)

    F_lower = zeros(ComplexF64, N, N)
    kmat = zeros(ComplexF64, N, N)
    gmat = zeros(ComplexF64, N, N)
    mats.ideal.F_spline_lower(vec(F_lower), psi_low; hint=hint)
    mats.ideal.K_spline(vec(kmat), psi_low; hint=hint)
    mats.ideal.G_spline(vec(gmat), psi_low; hint=hint)

    # singfac[j] = 1 / (m_j − n_j · q) for each mode j
    q0 = profiles.q_spline(psi_low; hint=hint)
    singfac = vec(1.0 ./ ((intr.mlow:intr.mhigh) .- q0 .* (intr.nlow:intr.nhigh)'))

    # F̄⁻¹ = (F_lower · F_lower')⁻¹ via the Cholesky factor
    Finv = Matrix{ComplexF64}(I, N, N)
    ldiv!(LowerTriangular(F_lower), Finv)
    ldiv!(UpperTriangular(F_lower'), Finv)

    U1_init = zeros(ComplexF64, N, N)
    U2_init = Matrix{ComplexF64}(I, N, N)

    for j in 1:N
        sf = singfac[j]
        fi = Finv[j, j]
        k = kmat[j, j]
        kd = conj(k)          # K̄†[j,j]
        g = gmat[j, j]

        # 2×2 ODE matrix block for mode j [Glasser 2016 Eq. 22-24, diagonal approximation]
        m11 = -sf * fi * k
        m12 = sf^2 * fi
        m21 = g - kd * fi * k
        m22 = sf * kd * fi

        # Frobenius matrix A₀_j = ψ_low · M_j [Glasser 2016 Eq. 51]
        #! format: off
        F_eig = eigen([psi_low*m11  psi_low*m12;
                       psi_low*m21  psi_low*m22])
        #! format: on
        eig_vals = F_eig.values
        eig_vecs = F_eig.vectors

        # Regular eigenvector: larger Re(a); if degenerate (m = 0), the one dominated by U₁
        r1 = real(eig_vals[1])
        r2 = real(eig_vals[2])
        i_reg = if abs(r1 - r2) > Base.sqrt(Base.eps(Float64))
            r1 > r2 ? 1 : 2
        else
            abs(eig_vecs[1, 1]) >= abs(eig_vecs[2, 1]) ? 1 : 2
        end

        v1, v2 = eig_vecs[1, i_reg], eig_vecs[2, i_reg]

        # Normalize to U₂ = 1, or U₁ = 1, U₂ = 0 if v₂ ≈ 0
        if abs(v2) > Base.sqrt(Base.eps(Float64)) * abs(v1)
            U1_init[j, j] = v1 / v2
        else
            U1_init[j, j] = one(ComplexF64)
            U2_init[j, j] = zero(ComplexF64)
        end
    end

    return U1_init, U2_init
end

"""
    initialize_el_at_axis!(odet::OdeState, ctrl::ForceFreeStatesControl, mats::MatrixSplines, profiles::Equilibrium.ProfileSplines, intr::ForceFreeStatesInternal)

Initialize the OdeState at the axis start: `psifac`, `ising_start` and `u`.
The default `ctrl.frobenius_psi_max = 0` uses the fixed start, U₁ = 0, U₂ = I, with no warning. The
Frobenius start is used only when `frobenius_psi_max` is positive and the starting surface lies at or
below it.
"""
function initialize_el_at_axis!(odet::OdeState, ctrl::ForceFreeStatesControl, mats::MatrixSplines,
    profiles::Equilibrium.ProfileSplines, intr::ForceFreeStatesInternal)

    # Start at the qlow bound set by sing_min!, or the first grid node
    odet.psifac = max(intr.psilow, profiles.xs[1])

    # Last singular (kinsing on kinetic runs) surface inside the start
    if ctrl.kinetic !== nothing
        odet.ising_start = searchsortedfirst(getfield.(intr.kinsing, :psifac), odet.psifac) - 1
    else
        odet.ising_start = searchsortedfirst(getfield.(intr.sing, :psifac), odet.psifac) - 1
    end

    fixed_start = odet.psifac > ctrl.frobenius_psi_max
    if fixed_start
        # U₁ = 0, U₂ = I: ξ^ψ = 0 at the starting surface [Glasser 2016 §VI]
        for ipert in 1:intr.numpert_total
            odet.u[ipert, ipert, 2] = 1
        end
    else
        @warn "Frobenius axis start at ψ_N = $(round(odet.psifac; sigdigits=4)). " *
              "This start is currently unreliable - use only if explicitly requested." *
              "Set frobenius_psi_max = 0 for the fixed start (U₁ = 0, U₂ = I)."
        U1_init, U2_init = compute_axis_init(mats, profiles, intr, odet.psifac)
        odet.u[:, :, 1] .= U1_init
        odet.u[:, :, 2] .= U2_init
    end
end

"""
    chunk_el_integration_bounds(odet::OdeState, ctrl::ForceFreeStatesControl, intr::ForceFreeStatesInternal)

Split the domain from `odet.psifac` to the edge into `IntegrationChunk`s, each ending
`singfac_min` short of the next singular surface to cross (kinetic runs: kinetic singular surfaces).
"""
function chunk_el_integration_bounds(odet::OdeState, ctrl::ForceFreeStatesControl, intr::ForceFreeStatesInternal;
    bidirectional::Bool=false, _crossing_dpsi::Union{Nothing,AbstractVector{Float64}}=nothing)
    chunks = IntegrationChunk[]

    psi_current = odet.psifac
    ising_current = odet.ising_start

    # Next singular surface that is resonant in [mlow, mhigh] or beyond psilim
    function find_next_resonant_surface!(ising::Int, intr::ForceFreeStatesInternal)
        ising += 1
        while ising <= intr.msing
            if intr.psilim < intr.sing[ising].psifac ||
               any(m -> intr.mlow <= m <= intr.mhigh, intr.sing[ising].m)
                break
            end
            ising += 1
        end
        return ising
    end

    # Next kinetic singular surface that is resonant in [mlow, mhigh] or beyond psilim
    function find_next_kinsing!(ising::Int, intr::ForceFreeStatesInternal)
        ising += 1
        while ising <= intr.kmsing
            if intr.psilim < intr.kinsing[ising].psifac
                break
            end
            nq = intr.kinsing[ising].q * minimum(intr.kinsing[ising].n)
            if intr.mlow <= nq && nq <= intr.mhigh
                break
            end
            ising += 1
        end
        return ising
    end

    if ctrl.kinetic !== nothing && intr.kmsing > 0 && ctrl.singfac_min > 0
        # Kinetic: chunk around each kinetic singular surface, where F̄⁻¹ blows up
        ising_current = find_next_kinsing!(ising_current, intr)
        while ising_current <= intr.kmsing && intr.psilim >= intr.kinsing[ising_current].psifac && ctrl.singfac_min != 0
            # Stop singfac_min/|n q'| short of the surface
            psi_end = intr.kinsing[ising_current].psifac -
                      ctrl.singfac_min / abs(minimum(intr.kinsing[ising_current].n) * intr.kinsing[ising_current].q1)

            if psi_current >= psi_end
                # The crossing standoff reaches back past the current chunk start: skip this surface, loudly.
                ks = intr.kinsing[ising_current]
                @warn "Skipping kinetic singular surface m/n=$(join(string.(ks.m, "/", ks.n), ", ")) at ψ=$(ks.psifac) (q'=$(ks.q1)): " *
                      "its crossing standoff singfac_min/|n q'| = $(ks.psifac - psi_end) reaches back past the current chunk start ψ=$psi_current."
                ising_current = find_next_kinsing!(ising_current, intr)
                continue
            end

            push!(chunks, IntegrationChunk(;
                psi_start=psi_current,
                psi_end=psi_end,
                needs_crossing=true,
                ising=ising_current
            ))

            # After crossing, jump to the other side of the singular surface
            dpsi = intr.kinsing[ising_current].psifac - psi_end
            psi_current = psi_end + 2 * dpsi

            ising_current = find_next_kinsing!(ising_current, intr)
        end

        # Final chunk to the edge
        push!(chunks, IntegrationChunk(;
            psi_start=psi_current,
            psi_end=(intr.psilim * (1 - eps)),
            needs_crossing=false,
            ising=0
        ))
    elseif ctrl.kinetic !== nothing
        # Kinetic with no kinsing surfaces (or singfac_min = 0): a single chunk
        push!(chunks, IntegrationChunk(;
            psi_start=psi_current,
            psi_end=(intr.psilim * (1 - eps)),
            needs_crossing=false,
            ising=0
        ))
    else
        ising_current = find_next_resonant_surface!(ising_current, intr)
        while ising_current <= intr.msing && intr.psilim >= intr.sing[ising_current].psifac && ctrl.singfac_min != 0
            dpsi_s =
                (_crossing_dpsi !== nothing && ising_current <= length(_crossing_dpsi)) ?
                _crossing_dpsi[ising_current] :
                ctrl.singfac_min / abs(minimum(intr.sing[ising_current].n) * intr.sing[ising_current].q1)
            psi_end = intr.sing[ising_current].psifac - dpsi_s

            # The crossing standoff singfac_min/|n q'| must not reach back past the current chunk start.
            if psi_end <= psi_current
                sg = intr.sing[ising_current]
                error(
                    "Singular surface q=$(sg.q) at ψ=$(sg.psifac) (q'=$(sg.q1)): its crossing standoff " *
                    "singfac_min/|n q'| = $(sg.psifac - psi_end) reaches back past the current chunk start ψ=$psi_current. " *
                    "Move the domain start (psilow, or a qlow that lands on this surface) off it, or lower singfac_min if a neighboring crossing is too close."
                )
            end
            @assert isempty(chunks) || psi_current >= chunks[end].psi_end "Overlapping chunks detected"

            push!(chunks, IntegrationChunk(;
                psi_start=psi_current,
                psi_end=psi_end,
                needs_crossing=true,
                ising=ising_current,
                direction=bidirectional ? -1 : 1
            ))

            # After crossing, jump to the other side of the singular surface
            dpsi = intr.sing[ising_current].psifac - psi_end
            psi_current = psi_end + 2 * dpsi

            ising_current = find_next_resonant_surface!(ising_current, intr)
        end

        @assert psi_current < intr.psilim * (1 - eps) "Final chunk has invalid bounds"
        @assert isempty(chunks) || psi_current >= chunks[end].psi_end "Final chunk overlaps with previous chunk"

        push!(chunks, IntegrationChunk(;
            psi_start=psi_current,
            psi_end=(intr.psilim * (1 - eps)),
            needs_crossing=false,
            ising=0
        ))
    end

    return chunks
end

"""
    cross_ideal_singular_surf!(odet, ctrl, equil, intr, ising, basis)

Cross ideal singular surface `ising` in its asymptotic basis [Glasser & Kolemen 2018, Phys. Plasmas 25, 082502,
Eq. 36]: the solutions are expanded in the left basis, the column carrying each resonance's big solution ends at
the surface, the nonresonant coefficients continue into the right basis, and each small solution starts there in
the freed column. `basis` is the surface's entry of `asymptotic_bases`. Records both coefficient sets in
`odet.ca_l` and `odet.ca_r`, and the column reduction for `transform_u!`. Fortran `ode_ideal_cross` steps across
with a trapezoidal rule instead.
"""
function cross_ideal_singular_surf!(
    odet::OdeState,
    ctrl::ForceFreeStatesControl,
    equil::Equilibrium.PlasmaEquilibrium,
    intr::ForceFreeStatesInternal,
    ising::Int,
    basis
)
    singp = intr.sing[ising]
    ipert_res = 1 .+ singp.m .- intr.mlow .+ (singp.n .- intr.nlow) .* intr.mpert

    # Reduce first: columns left nearly parallel by the integration would lose their difference in the basis change.
    compute_solution_norms!(odet.u, odet, ctrl, intr, true)
    ca = sing_get_ca(odet.u, basis.left, intr)
    pivots, factors = eliminate_big_solutions!(ca, ipert_res)
    next_fixup!(odet, ctrl)
    record_crossing!(odet, pivots, factors)
    odet.ca_l[:, :, :, ising] .= ca
    start_small_solutions!(ca, ipert_res, pivots)
    odet.ca_r[:, :, :, ising] .= ca
    odet.ca_populated = true

    odet.psifac += 2 * basis.dpsi
    state_from_basis!(odet.u, basis.right, [ca[:, :, 1]; ca[:, :, 2]])
    # The next solver step records fresh reference norms.
    odet.new = true

    # No Δ' here: it needs the Riccati propagators; see compute_delta_prime_matrix
    odet.q = equil.profiles.q_spline(odet.psifac; hint=odet.spline_hint)
    store_ode_data!(odet, odet.psifac, odet.u)
end

"""
    record_crossing!(odet, pivots, factors)

Record the reduction `eliminate_big_solutions!` made at an ideal crossing as fixup `odet.ifix`, in the form
`transform_u!` undoes, with the `pivots` columns ending there.
"""
function record_crossing!(odet::OdeState, pivots::Vector{Int}, factors::Matrix{ComplexF64})
    ifix = odet.ifix
    N = size(factors, 2)
    odet.sing_flag[ifix] = true
    # The previous region ends at the step before this fixup
    odet.fixstep[ifix] = odet.step - 1
    odet.fixfac[:, :, ifix] .= 0
    for isol in 1:N
        odet.fixfac[isol, isol, ifix] = 1
    end
    for (i, pivot) in enumerate(pivots)
        @views odet.fixfac[pivot, :, ifix] .+= factors[i, :]
    end
    odet.index[:, ifix] .= [pivots; setdiff(1:N, pivots)]
    odet.zeroed_idx[ifix] = collect(eachindex(pivots))
end

"""
    cross_kinetic_singular_surf!(odet, ctrl, equil, mats, intr, ising)

Cross kinetic singular surface `ising` with a trapezoidal step between the two sides, with no
asymptotics. Port of Fortran `ode_kin_cross` with `con_flag=true`.
"""
function cross_kinetic_singular_surf!(
    odet::OdeState,
    ctrl::ForceFreeStatesControl,
    equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines,
    intr::ForceFreeStatesInternal,
    ising::Int
)
    compute_solution_norms!(odet.u, odet, ctrl, intr, true)

    # Trapezoidal step across the surface
    ksurf = intr.kinsing[ising]
    dpsi = ksurf.psifac - odet.psifac

    params = (ctrl, equil, mats, intr, odet, IntegrationChunk(0.0, 0.0, false, ising, 1))
    du1 = zeros(ComplexF64, intr.numpert_total, intr.numpert_total, 2)
    du2 = zeros(ComplexF64, intr.numpert_total, intr.numpert_total, 2)

    sing_der!(du1, odet.u, params, odet.psifac)
    odet.psifac = ksurf.psifac + dpsi
    sing_der!(du2, odet.u, params, odet.psifac)
    odet.u .+= (du1 .+ du2) .* dpsi

    odet.q = equil.profiles.q_spline(odet.psifac; hint=odet.spline_hint)
    store_ode_data!(odet, odet.psifac, odet.u)
end

"""
    column_abstol!(abstol, u, rtol) -> abstol

Per-column absolute tolerance `max|u[:, j, k]|·rtol` for each column `j` of U₁ (`k = 1`) and U₂ (`k = 2`),
so each solution column's error is controlled relative to its own magnitude. An all-zero block (e.g. U₁ = 0
at a fixed start) takes the scale of its column's other block; the blocks differ in units, so this is a first-step safeguard.
"""
function column_abstol!(abstol::AbstractArray{Float64,3}, u::AbstractArray{<:Number,3}, rtol::Real)
    for j in axes(u, 2)
        a1 = maximum(abs, @view u[:, j, 1])
        a2 = maximum(abs, @view u[:, j, 2])
        afill = max(a1, a2, floatmin(Float64))  # keeps an all-zero column's abstol nonzero
        abstol[:, j, 1] .= (a1 > 0 ? a1 : afill) * rtol
        abstol[:, j, 2] .= (a2 > 0 ? a2 : afill) * rtol
    end
    return abstol
end

column_abstol(u::AbstractArray{<:Number,3}, rtol::Real) = column_abstol!(similar(u, Float64), u, rtol)

function refresh_column_abstol!(integrator)
    column_abstol!(integrator.opts.abstol, integrator.u, integrator.opts.reltol)
    u_modified!(integrator, false)
end

# Refresh-only callback for solves with no reduction, renormalization or storage of their own.
const COLUMN_ABSTOL_CALLBACK = DiscreteCallback((u, t, integrator) -> true, refresh_column_abstol!; save_positions=(false, false))

function _forward_ode_solver(sym::Symbol)
    sym === :vern9 && return Vern9()
    sym === :vern8 && return Vern8()
    sym === :vern7 && return Vern7()
    throw(ArgumentError("Unknown Forward ode_solver `:$sym`. Expected one of :vern9, :vern8, :vern7."))
end

"""
    solve_el(prob, rtol; callback=COLUMN_ABSTOL_CALLBACK, save_everystep=false, ode_solver=:vern9)

Verner ODE solve (`:vern9` default, `:vern8`, or `:vern7`) of an Euler-Lagrange problem with the
per-column abstol of `column_abstol!`, returning the end state or, with `save_everystep`, the state
at every solver step.
A custom `callback` must refresh that abstol itself, after any reduction or renormalization of the state.
Errors when the solver stops short of the interval's end (e.g. the step size underflows), naming the ψ reached.
"""
function solve_el(prob, rtol; callback=COLUMN_ABSTOL_CALLBACK, save_everystep::Bool=false,
    ode_solver::Symbol=:vern9)
    alg = _forward_ode_solver(ode_solver)
    # dense=false: saved steps keep the state only, not the interpolation stages.
    sol = solve(prob, alg; reltol=rtol, abstol=column_abstol(prob.u0, rtol), callback, save_everystep, dense=false, save_end=true)
    SciMLBase.successful_retcode(sol) ||
        error(
            "Euler-Lagrange integration aborted at ψ = $(@sprintf("%.6f", sol.t[end])) before ψ = $(@sprintf("%.6f", prob.tspan[2])) " *
            "(retcode $(sol.retcode)). Loosen eulerlagrange_tolerance or refine the ψ grid; for kinetic runs, lower kinetic_factor."
        )
    return sol
end

# Compact point-layout spline storage for the npert diagonal mpert×mpert blocks of ideal
# (F_spline_lower, K_spline, G_spline), built once per solve when `decouple_toroidal_modes=true`
# and every off-block knot & moment entry is verified exact zero.
struct _BlockDiagIdealMats
    mpert::Int
    npert::Int
    x::Vector{Float64}
    h::Vector{Float64}
    inv_h::Vector{Float64}
    yF::Matrix{ComplexF64}   # (mpert*mpert*npert, n_knots)
    zF::Matrix{ComplexF64}
    yK::Matrix{ComplexF64}
    zK::Matrix{ComplexF64}
    yG::Matrix{ComplexF64}
    zG::Matrix{ComplexF64}
    f_blks::Array{ComplexF64,3}   # (mpert, mpert, npert) scratch
    k_blks::Array{ComplexF64,3}
    g_blks::Array{ComplexF64,3}
    singfac_vec::Vector{Float64}  # (mpert*npert,) scratch
end

function _is_spline_block_diagonal(spl, mpert::Int, npert::Int)::Bool
    spl isa CubicSeriesInterpolant || return false
    N = mpert * npert
    (npert > 1 && size(spl.y, 2) == N * N && size(spl.z) == size(spl.y)) || return false
    y = spl.y
    z = spl.z
    n_knots = size(y, 1)
    @inbounds for jb in 1:npert
        j1 = (jb - 1) * mpert + 1
        j2 = jb * mpert
        for j in j1:j2
            col_off = (j - 1) * N
            for i in 1:(j1-1)
                c = col_off + i
                for k in 1:n_knots
                    (iszero(y[k, c]) && iszero(z[k, c])) || return false
                end
            end
            for i in (j2+1):N
                c = col_off + i
                for k in 1:n_knots
                    (iszero(y[k, c]) && iszero(z[k, c])) || return false
                end
            end
        end
    end
    return true
end

function _ideal_mats_block_diagonal(mats::MatrixSplines, mpert::Int, npert::Int)::Bool
    ideal = mats.ideal
    return _is_spline_block_diagonal(ideal.F_spline_lower, mpert, npert) &&
           _is_spline_block_diagonal(ideal.K_spline, mpert, npert) &&
           _is_spline_block_diagonal(ideal.G_spline, mpert, npert)
end

# Extract the `ib`-th mpert×mpert diagonal block of an N×N CubicSeriesInterpolant into a
# standalone mpert×mpert CubicSeriesInterpolant for independent single-n ODE integration.
function _slice_block_series_spline(spl::CubicSeriesInterpolant, ib::Int, mpert::Int, npert::Int)
    N = mpert * npert
    n_knots = size(spl.y, 1)
    y_blk = Matrix{ComplexF64}(undef, n_knots, mpert * mpert)
    r0 = (ib - 1) * mpert
    @inbounds for jm in 1:mpert
        j = r0 + jm
        col_off = (j - 1) * N
        dst_off = (jm - 1) * mpert
        for im_ in 1:mpert
            c = col_off + r0 + im_
            d = dst_off + im_
            for k in 1:n_knots
                y_blk[k, d] = spl.y[k, c]
            end
        end
    end
    return cubic_interp(collect(Float64, spl.cache.x), Series(y_blk); extrap=ExtendExtrap())
end

# In-place 2-point cubic Hermite evaluation of `(u1, u2)` at `p ∈ (psi_a, psi_b)` from exact endpoint
# states and Euler-Lagrange derivatives (`O(h^4)` without forward-integration amplification).
@inline function _hermite_cubic_state!(
    dst::AbstractArray{ComplexF64,3},
    u_a::AbstractArray{ComplexF64,3},
    u_b::AbstractArray{ComplexF64,3},
    du_a::AbstractArray{ComplexF64,3},
    du_b::AbstractArray{ComplexF64,3},
    psi_a::Float64,
    psi_b::Float64,
    p::Float64
)
    h = psi_b - psi_a
    t = (p - psi_a) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = h * (t3 - 2.0 * t2 + t)
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = h * (t3 - t2)
    @inbounds for i in eachindex(dst, u_a, u_b, du_a, du_b)
        dst[i] = h00 * u_a[i] + h10 * du_a[i] + h01 * u_b[i] + h11 * du_b[i]
    end
    return dst
end

@inline function _in_any_unfilled_gap(p::Float64, gaps::Vector{Tuple{Float64,Float64}})::Bool
    tol = 1e-13 * max(1.0, abs(p))
    @inbounds for (glo, ghi) in gaps
        if p > glo + tol && p < ghi - tol
            return true
        end
    end
    return false
end

# Assemble independent single-n OdeStates onto one sorted union ψ grid: exclude knots strictly inside
# any mode's innermost unfilled crossing gap, evaluate foreign knots inside a mode's crossing-fill band
# from its exact asymptotic series, and interpolate foreign smooth-interval knots with 2-point cubic
# Hermite using exact Euler-Lagrange endpoint derivatives.
function _assemble_decoupled_odestate(
    odets::Vector{OdeState},
    intrs_n::Vector{ForceFreeStatesInternal},
    mats_ns::Vector{MatrixSplines},
    bases_ns::Vector{Any},
    sing_maps::Vector{Vector{Int}},
    equil::Equilibrium.PlasmaEquilibrium,
    intr::ForceFreeStatesInternal
)::OdeState
    M = intr.mpert
    npert = intr.npert
    N = intr.numpert_total

    # Collect every mode's innermost unfilled crossing gap (psi_left, psi_right) so no foreign knot
    # is ever placed inside a rational-surface gap where asymptotic cancellation would break.
    unfilled_gaps = Tuple{Float64,Float64}[]
    for ib in 1:npert
        bases = bases_ns[ib]
        bases === nothing && continue
        o = odets[ib]
        psi_n = o.psi_store
        n_n = o.step
        intr_n = intrs_n[ib]
        for (sn, _) in bases
            sn <= intr_n.msing || continue
            psi_s = intr_n.sing[sn].psifac
            left = searchsortedlast(@view(psi_n[1:n_n]), psi_s)
            if 1 <= left < n_n
                push!(unfilled_gaps, (psi_n[left], psi_n[left+1]))
            end
        end
    end

    # Build sorted, near-duplicate-free union ψ grid excluding strictly interior crossing-gap knots.
    total_raw = sum(o.step for o in odets)
    raw_psi = Vector{Float64}(undef, total_raw)
    pos = 1
    for o in odets
        n_o = o.step
        copyto!(raw_psi, pos, o.psi_store, 1, n_o)
        pos += n_o
    end
    sort!(raw_psi)
    psi_union = Float64[]
    sizehint!(psi_union, length(raw_psi))
    @inbounds for p in raw_psi
        _in_any_unfilled_gap(p, unfilled_gaps) && continue
        if isempty(psi_union) || (p - psi_union[end] > 1e-13 * max(1.0, abs(p)))
            push!(psi_union, p)
        end
    end
    @inbounds psi_union[end] = odets[1].psifac
    nstep_u = length(psi_union)

    odet = OdeState(N, nstep_u, 1, intr.msing)
    odet.step = nstep_u
    odet.total_steps = sum(o.total_steps for o in odets)
    odet.psifac = odets[1].psifac
    odet.q = odets[1].q
    odet.psi_store .= psi_union
    q_hint = Ref(1)
    @inbounds for k in 1:nstep_u
        odet.q_store[k] = equil.profiles.q_spline(psi_union[k]; hint=q_hint)
    end
    fill!(odet.u_store, zero(ComplexF64))
    fill!(odet.u, zero(ComplexF64))
    fill!(odet.crit_store, Inf)
    odet.nzero = sum(o.nzero for o in odets)
    odet.ca_populated = any(o -> o.ca_populated, odets)

    crit_per_mode = [Vector{Float64}(undef, nstep_u) for _ in 1:npert]

    function _assemble_mode!(ib::Int)
        o = odets[ib]
        intr_n = intrs_n[ib]
        mats_n = mats_ns[ib]
        bases = bases_ns[ib]
        r = ((ib-1)*M+1):(ib*M)

        # Exact edge state and resonant asymptotic coefficients.
        @views odet.u[r, r, :] .= o.u
        smap = sing_maps[ib]
        for (sn, s_orig) in enumerate(smap)
            @views odet.ca_l[r, r, :, s_orig] .= o.ca_l[:, :, :, sn]
            @views odet.ca_r[r, r, :, s_orig] .= o.ca_r[:, :, :, sn]
        end

        psi_n = o.psi_store
        u_n = o.u_store
        crit_n = o.crit_store
        n_n = o.step
        crit_ib = crit_per_mode[ib]

        # Precompute asymptotic-series evaluators for each crossed surface's [psi_s - dpsi, psi_s + dpsi] band.
        cross_bands = @NamedTuple{
            psi_s::Float64, dpsi::Float64,
            left_series::SingAsymptotics, right_series::SingAsymptotics,
            coeff_l::Matrix{ComplexF64}, coeff_r::Matrix{ComplexF64}
        }[]
        if bases !== nothing
            for (sn, basis) in bases
                sn <= intr_n.msing || continue
                singp = intr_n.sing[sn]
                psi_s = singp.psifac
                idx_l = argmin(i -> abs((psi_s - basis.dpsi) - psi_n[i]), 1:n_n)
                idx_r = argmin(i -> abs((psi_s + basis.dpsi) - psi_n[i]), 1:n_n)
                (isapprox(psi_s - psi_n[idx_l], basis.dpsi; rtol=1e-7) &&
                 isapprox(psi_n[idx_r] - psi_s, basis.dpsi; rtol=1e-7)) || continue
                ipert_res = 1 .+ singp.m .- intr_n.mlow .+ (singp.n .- intr_n.nlow) .* intr_n.mpert
                ca_l = sing_get_ca(u_n[:, :, :, idx_l], basis.left, intr_n)
                ca_l[ipert_res, :, 1] .= 0
                ca_r = sing_get_ca(u_n[:, :, :, idx_r], basis.right, intr_n)
                ca_r[ipert_res, :, 1] .= 0
                push!(
                    cross_bands,
                    (
                        psi_s=psi_s, dpsi=basis.dpsi,
                        left_series=basis.left_series, right_series=basis.right_series,
                        coeff_l=[ca_l[:, :, 1]; ca_l[:, :, 2]],
                        coeff_r=[ca_r[:, :, 1]; ca_r[:, :, 2]]
                    )
                )
            end
            sort!(cross_bands; by=cb -> cb.psi_s)
        end

        ua_buf = Array{ComplexF64,3}(undef, M, 2 * M, 2)
        u_tmp = Array{ComplexF64,3}(undef, M, M, 2)
        du_a = Array{ComplexF64,3}(undef, M, M, 2)
        du_b = Array{ComplexF64,3}(undef, M, M, 2)
        sp_hint = Ref(1)
        mt_hint = Ref(1)
        hermite_j = 0

        j = 1
        cb_idx = 1
        n_cb = length(cross_bands)
        @inbounds for k in 1:nstep_u
            p = psi_union[k]
            while j < n_n && psi_n[j+1] <= p
                j += 1
            end
            tol_p = 1e-13 * max(1.0, abs(p))
            if j == n_n || p <= psi_n[1] || abs(p - psi_n[j]) <= tol_p
                @views odet.u_store[r, r, :, k] .= u_n[:, :, :, j]
                crit_ib[k] = crit_n[j]
                continue
            elseif abs(psi_n[j+1] - p) <= tol_p
                @views odet.u_store[r, r, :, k] .= u_n[:, :, :, j+1]
                crit_ib[k] = crit_n[j+1]
                continue
            end

            w = (p - psi_n[j]) / (psi_n[j+1] - psi_n[j])
            crit_ib[k] = (1.0 - w) * crit_n[j] + w * crit_n[j+1]

            # Advance crossing-band pointer past any band strictly to the left of p.
            while cb_idx <= n_cb && p >= cross_bands[cb_idx].psi_s + cross_bands[cb_idx].dpsi
                cb_idx += 1
            end
            if cb_idx <= n_cb
                cb = cross_bands[cb_idx]
                dist = abs(p - cb.psi_s)
                if dist < cb.dpsi && dist > 0.0
                    series, coeff = p < cb.psi_s ? (cb.left_series, cb.coeff_l) : (cb.right_series, cb.coeff_r)
                    sing_get_ua!(ua_buf, series, dist)
                    state_from_basis!(@view(odet.u_store[r, r, :, k]), ua_buf, coeff)
                    continue
                end
            end

            # Smooth ODE interval outside every crossing band: 2-point cubic Hermite using exact
            # Euler-Lagrange endpoint derivatives (cached per interval, bounded, O(h^4)).
            if hermite_j != j
                hermite_j = j
                copyto!(u_tmp, @view(u_n[:, :, :, j]))
                el_derivatives!(du_a, u_tmp, false, equil, mats_n, intr_n, psi_n[j], sp_hint, mt_hint)
                copyto!(u_tmp, @view(u_n[:, :, :, j+1]))
                el_derivatives!(du_b, u_tmp, false, equil, mats_n, intr_n, psi_n[j+1], sp_hint, mt_hint)
            end
            _hermite_cubic_state!(@view(odet.u_store[r, r, :, k]),
                @view(u_n[:, :, :, j]), @view(u_n[:, :, :, j+1]),
                du_a, du_b, psi_n[j], psi_n[j+1], p)
        end
        return nothing
    end

    Utilities.with_blas_threads(1) do
        if Utilities._use_threads()
            Threads.@threads for ib in 1:npert
                _assemble_mode!(ib)
            end
        else
            for ib in 1:npert
                _assemble_mode!(ib)
            end
        end
    end

    @inbounds for ib in 1:npert
        crit_ib = crit_per_mode[ib]
        for k in 1:nstep_u
            c_ib = crit_ib[k]
            if abs(c_ib) < abs(odet.crit_store[k])
                odet.crit_store[k] = c_ib
            end
        end
    end

    return odet
end

# Opt-in decoupled multi-n forward integration: solves each toroidal mode n ∈ nlow:nhigh as an
# independent mpert×mpert Forward integration (in parallel across n when threading is active)
# and assembles the unified OdeState.
function _forward_eulerlagrange_decoupled(
    ctrl::ForceFreeStatesControl,
    equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines,
    intr::ForceFreeStatesInternal;
    verbose::Bool=intr.verbose
)
    M = intr.mpert
    npert = intr.npert
    empty_sp = _empty_series_interp_complex(1; extrap=ExtendExtrap())
    odets = Vector{OdeState}(undef, npert)
    intrs_n = Vector{ForceFreeStatesInternal}(undef, npert)
    mats_ns = Vector{MatrixSplines}(undef, npert)
    bases_ns = Vector{Any}(undef, npert)
    sing_maps = Vector{Vector{Int}}(undef, npert)

    function _solve_mode(ib::Int)
        n = intr.nlow + ib - 1
        sings_n = SingType[]
        dpsis_n = Float64[]
        smap = Int[]
        for (si, s) in enumerate(intr.sing[1:intr.msing])
            idxs = findall(==(n), s.n)
            isempty(idxs) && continue
            push!(sings_n, SingType(;
                m=s.m[idxs], n=s.n[idxs], psifac=s.psifac, rho=s.rho,
                q=s.q, q1=s.q1, restype=s.restype))
            # Match the coupled multi-n crossing distance so shared surfaces align identically.
            push!(dpsis_n, ctrl.singfac_min / abs(minimum(s.n) * s.q1))
            push!(smap, si)
        end
        intr_n = ForceFreeStatesInternal(;
            mlow=intr.mlow, mhigh=intr.mhigh, mpert=M,
            nlow=n, nhigh=n, npert=1, numpert_total=M,
            msing=length(sings_n), sing=sings_n,
            psilim=intr.psilim, psilow=intr.psilow, qlim=intr.qlim, q1lim=intr.q1lim,
            wall_settings=intr.wall_settings, verbose=false)
        ideal_n = IdealMatrices(;
            A_spline=empty_sp, B_spline=empty_sp, C_spline=empty_sp,
            D_spline_prim=empty_sp, E_spline_prim=empty_sp, H_spline=empty_sp,
            F_spline_lower=_slice_block_series_spline(mats.ideal.F_spline_lower, ib, M, npert),
            F_spline_prim=empty_sp, F_spline_gal=empty_sp,
            K_spline=_slice_block_series_spline(mats.ideal.K_spline, ib, M, npert),
            G_spline=_slice_block_series_spline(mats.ideal.G_spline, ib, M, npert),
            J_spline=mats.ideal.J_spline)
        mats_n = MatrixSplines(; ideal=ideal_n)
        # Keep each isolated single-n block well-conditioned for interior derivative/coupling
        # evaluations (a single n has a narrower column norm spread than the coupled multi-n pool).
        rt_n = min(ctrl.algorithm.renorm_threshold, 100.0)
        alg_n = Forward(ctrl.algorithm.eulerlagrange_tolerance, rt_n,
            ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, ctrl.algorithm.save_interval,
            false, ctrl.algorithm.ode_solver)
        ctrl_n = ForceFreeStatesControl(;
            algorithm=alg_n, vac_flag=ctrl.vac_flag, mtheta_vacuum=ctrl.mtheta_vacuum,
            nzeta_vacuum=ctrl.nzeta_vacuum, nn_low=n, nn_high=n,
            delta_mlow=ctrl.delta_mlow, delta_mhigh=ctrl.delta_mhigh,
            kinetic=nothing, kinetic_factor=1.0, singfac_min=ctrl.singfac_min,
            crossing_fill_points=ctrl.crossing_fill_points, crossing_fill_min=ctrl.crossing_fill_min,
            truncate_at_rational_offset=ctrl.truncate_at_rational_offset,
            psilim_from_layer_overlap=ctrl.psilim_from_layer_overlap,
            rational_offset_fraction=ctrl.rational_offset_fraction,
            frobenius_order=ctrl.frobenius_order, qhigh=ctrl.qhigh, qlow=ctrl.qlow,
            dW_edge_scan_start=ctrl.dW_edge_scan_start, truncate_at_dW_peak=false,
            write_el_matrices=ctrl.write_el_matrices, frobenius_psi_max=ctrl.frobenius_psi_max)
        bases_ref = Ref{Any}(nothing)
        odet_n, _ = forward_eulerlagrange_integration(ctrl_n, equil, mats_n, intr_n;
            verbose=false, _skip_edge_scan=true, _crossing_dpsi=dpsis_n, _bases_out=bases_ref)
        intrs_n[ib] = intr_n
        mats_ns[ib] = mats_n
        bases_ns[ib] = bases_ref[]
        sing_maps[ib] = smap
        odets[ib] = odet_n
        Threads.atomic_add!(_FORWARD_DECOUPLED_HITS, 1)
        return nothing
    end

    Utilities.with_blas_threads(1) do
        if Utilities._use_threads()
            Threads.@threads for ib in 1:npert
                _solve_mode(ib)
            end
        else
            for ib in 1:npert
                _solve_mode(ib)
            end
        end
    end

    odet = _assemble_decoupled_odestate(odets, intrs_n, mats_ns, bases_ns, sing_maps, equil, intr)
    scan_edge_dW!(odet, ctrl, equil, mats, intr; verbose)
    return odet, nothing
end

function _try_build_blockdiag_ideal_mats(mats::MatrixSplines, intr::ModeSpace)::Union{Nothing,_BlockDiagIdealMats}
    mpert = intr.mpert
    npert = intr.npert
    N = intr.numpert_total
    (npert > 1 && N == mpert * npert) || return nothing
    ideal = mats.ideal
    F = ideal.F_spline_lower
    K = ideal.K_spline
    G = ideal.G_spline
    (_is_spline_block_diagonal(F, mpert, npert) &&
     _is_spline_block_diagonal(K, mpert, npert) &&
     _is_spline_block_diagonal(G, mpert, npert)) || return nothing
    xF = collect(Float64, F.cache.x)
    xK = collect(Float64, K.cache.x)
    xG = collect(Float64, G.cache.x)
    (xF == xK && xF == xG && length(xF) >= 2) || return nothing
    n_knots = length(xF)
    h = diff(xF)
    all(>(0.0), h) || return nothing
    inv_h = inv.(h)
    nb = mpert * mpert * npert
    yF = Matrix{ComplexF64}(undef, nb, n_knots)
    zF = Matrix{ComplexF64}(undef, nb, n_knots)
    yK = Matrix{ComplexF64}(undef, nb, n_knots)
    zK = Matrix{ComplexF64}(undef, nb, n_knots)
    yG = Matrix{ComplexF64}(undef, nb, n_knots)
    zG = Matrix{ComplexF64}(undef, nb, n_knots)
    @inbounds for k in 1:n_knots
        dst = 1
        for ib in 1:npert
            r0 = (ib - 1) * mpert
            for jm in 1:mpert
                j = r0 + jm
                col_off = (j - 1) * N
                for im_ in 1:mpert
                    c = col_off + r0 + im_
                    yF[dst, k] = F.y[k, c]
                    zF[dst, k] = F.z[k, c]
                    yK[dst, k] = K.y[k, c]
                    zK[dst, k] = K.z[k, c]
                    yG[dst, k] = G.y[k, c]
                    zG[dst, k] = G.z[k, c]
                    dst += 1
                end
            end
        end
    end
    return _BlockDiagIdealMats(mpert, npert, xF, h, inv_h,
        yF, zF, yK, zK, yG, zG,
        Array{ComplexF64,3}(undef, mpert, mpert, npert),
        Array{ComplexF64,3}(undef, mpert, mpert, npert),
        Array{ComplexF64,3}(undef, mpert, mpert, npert),
        Vector{Float64}(undef, N))
end

@inline function _locate_knot_cell(x::Vector{Float64}, xq::Float64, hint::Base.RefValue{Int})::Int
    n = length(x)
    n_cells = n - 1
    idx = clamp(hint[], 1, n_cells)
    @inbounds begin
        if xq >= x[idx]
            if xq < x[idx+1]
                return idx
            elseif idx < n_cells && xq < x[idx+2]
                idx += 1
                hint[] = idx
                return idx
            end
        elseif idx > 1 && xq >= x[idx-1]
            idx -= 1
            hint[] = idx
            return idx
        end
        if xq <= x[1]
            hint[] = 1
            return 1
        elseif xq >= x[n]
            hint[] = n_cells
            return n_cells
        end
        lo = 1
        hi = n_cells
        while hi - lo > 1
            mid = (lo + hi) >>> 1
            if x[mid] <= xq
                lo = mid
            else
                hi = mid
            end
        end
        idx = xq >= x[hi] ? hi : lo
        hint[] = idx
        return idx
    end
end

@inline function _zero_offblocks!(A::AbstractMatrix{ComplexF64}, mpert::Int, npert::Int)
    N = mpert * npert
    @inbounds for jb in 1:npert
        j1 = (jb - 1) * mpert + 1
        j2 = jb * mpert
        for j in j1:j2
            for i in 1:(j1-1)
                A[i, j] = zero(ComplexF64)
            end
            for i in (j2+1):N
                A[i, j] = zero(ComplexF64)
            end
        end
    end
    return nothing
end

"""
    _eval_blockdiag_mats!(bm, psieval, mats_hint) -> nothing

Evaluate the ideal Euler-Lagrange blocks `f_blks`, `k_blks`, and `g_blks` of `bm` at `psieval`.
Uses the same single-cell search and shared cubic weights for all entries, mirroring
FastInterpolations 0.4.20's `_compute_anchor_weights(::EvalValue, ...)` and
`_cubic_payload_kernel!` expression trees (including their `muladd` intrinsics) so the result is
bit-identical to the `F_spline_lower`/`K_spline`/`G_spline` reference on every LLVM version.
"""
function _eval_blockdiag_mats!(
    bm::_BlockDiagIdealMats,
    psieval::Float64,
    mats_hint::Base.RefValue{Int}
)
    idxL = _locate_knot_cell(bm.x, psieval, mats_hint)
    idxR = idxL + 1
    @inbounds begin
        h = bm.h[idxL]
        inv_h = bm.inv_h[idxL]
        t = (psieval - bm.x[idxL]) * inv_h
        c = (h * h * (1.0 / 6.0)) * muladd(-t, t, t)
        wyL = 1.0 - t
        wyR = t
        wzL = muladd(c, t, -2.0 * c)
        wzR = muladd(-c, t, -c)
        f_vec = vec(bm.f_blks)
        k_vec = vec(bm.k_blks)
        g_vec = vec(bm.g_blks)
        yF = bm.yF
        zF = bm.zF
        yK = bm.yK
        zK = bm.zK
        yG = bm.yG
        zG = bm.zG
        nb = length(f_vec)
        @simd for i in 1:nb
            f_vec[i] = muladd(wyR, yF[i, idxR],
                muladd(wyL, yF[i, idxL], muladd(wzR, zF[i, idxR], wzL * zF[i, idxL])))
            k_vec[i] = muladd(wyR, yK[i, idxR],
                muladd(wyL, yK[i, idxL], muladd(wzR, zK[i, idxR], wzL * zK[i, idxL])))
            g_vec[i] = muladd(wyR, yG[i, idxR],
                muladd(wyL, yG[i, idxL], muladd(wzR, zG[i, idxR], wzL * zG[i, idxL])))
        end
    end
    return nothing
end

function _el_derivatives_blockdiag!(
    du::Array{ComplexF64,3},
    u::Array{ComplexF64,3},
    equil::Equilibrium.PlasmaEquilibrium,
    bm::_BlockDiagIdealMats,
    intr::ModeSpace,
    psieval::Float64,
    spline_hint::Base.RefValue{Int},
    mats_hint::Base.RefValue{Int}
)
    mpert = bm.mpert
    npert = bm.npert
    N = mpert * npert
    singfac_vec = bm.singfac_vec

    q = equil.profiles.q_spline(psieval; hint=spline_hint)
    idx_sf = 1
    @inbounds for n in intr.nlow:intr.nhigh, m in intr.mlow:intr.mhigh
        singfac_vec[idx_sf] = inv(m - n * q)
        idx_sf += 1
    end

    _eval_blockdiag_mats!(bm, psieval, mats_hint)

    u1 = @view u[:, :, 1]
    u2 = @view u[:, :, 2]
    du1 = @view du[:, :, 1]
    du2 = @view du[:, :, 2]
    block_u = size(u, 2) == N && _is_block_diagonal(u1, mpert, npert) && _is_block_diagonal(u2, mpert, npert)
    if block_u
        _zero_offblocks!(du1, mpert, npert)
        _zero_offblocks!(du2, mpert, npert)
    end
    for ib in 1:npert
        r = ((ib-1)*mpert+1):(ib*mpert)
        sf_b = @view singfac_vec[r]
        f_b = @view bm.f_blks[:, :, ib]
        k_b = @view bm.k_blks[:, :, ib]
        g_b = @view bm.g_blks[:, :, ib]
        u1_b = block_u ? @view(u1[r, r]) : @view(u1[r, :])
        u2_b = block_u ? @view(u2[r, r]) : @view(u2[r, :])
        du1_b = block_u ? @view(du1[r, r]) : @view(du1[r, :])
        du2_b = block_u ? @view(du2[r, r]) : @view(du2[r, :])
        du1_b .= u2_b .* sf_b
        mul!(du1_b, k_b, u1_b, -1.0, 1.0)
        _solve_cholesky_lower!(f_b, du1_b)
        mul!(du2_b, g_b, u1_b)
        mul!(du2_b, adjoint(k_b), du1_b, 1.0, 1.0)
        du1_b .*= sf_b
    end
    Threads.atomic_add!(_FORWARD_DECOUPLED_HITS, 1)
    return q
end

# Concrete parameter box for Forward Verner pooling via `reinit!`, avoiding per-chunk
# callback closures and allowing `FullSpecialize` reuse across inter-surface segments.
mutable struct _ForwardOdeParams{E<:Equilibrium.PlasmaEquilibrium,M<:MatrixSplines,B<:Union{Nothing,_BlockDiagIdealMats}}
    ctrl::ForceFreeStatesControl
    equil::E
    mats::M
    intr::ForceFreeStatesInternal
    odet::OdeState
    block_mats::B
    q_start::Float64
    q_end::Float64
    q_range::Float64
    steps_in_segment::Int
end

function _forward_el_der!(du::Array{ComplexF64,3}, u::Array{ComplexF64,3}, p::_ForwardOdeParams, psieval::Float64)
    if p.block_mats !== nothing
        p.odet.q = _el_derivatives_blockdiag!(du, u, p.equil, p.block_mats, p.intr, psieval,
            p.odet.spline_hint, p.odet.mats_hint)
        return nothing
    end
    p.odet.q = el_derivatives!(du, u, p.ctrl.kinetic !== nothing, p.equil, p.mats, p.intr, psieval,
        p.odet.spline_hint, p.odet.mats_hint)
    return nothing
end

function _forward_segment_callback!(integrator)
    p = integrator.p::_ForwardOdeParams
    odet = p.odet
    ctrl = p.ctrl
    intr = p.intr

    odet.total_steps += 1
    p.steps_in_segment += 1

    compute_solution_norms!(integrator.u, odet, ctrl, intr, false)
    column_abstol!(integrator.opts.abstol, integrator.u, integrator.opts.reltol)

    # Fraction of the chunk's q-range stored densely at each end; the first step is always saved.
    near_q_frac = 0.05
    near_start = abs(odet.q - p.q_start) < near_q_frac * p.q_range || p.steps_in_segment == 1
    near_end = abs(odet.q - p.q_end) < near_q_frac * p.q_range
    # Always save in the edge scan region so findmax_dW_edge! has dense q coverage.
    in_edge_scan = ctrl.dW_edge_scan_start < intr.psilim && integrator.t >= ctrl.dW_edge_scan_start

    if near_start || near_end || (odet.total_steps % ctrl.algorithm.save_interval == 0) || in_edge_scan
        # q at the accepted point, not the last internal Runge-Kutta stage
        odet.q = p.equil.profiles.q_spline(integrator.t; hint=odet.spline_hint)
        store_ode_data!(odet, integrator.t, integrator.u)
    end
    return nothing
end

const _FORWARD_SEGMENT_CALLBACK = DiscreteCallback((u, t, integrator) -> true, _forward_segment_callback!; save_positions=(false, false))
const _FORWARD_REINIT_HITS = Threads.Atomic{Int}(0)
_reset_forward_reinit_hits!() = (_FORWARD_REINIT_HITS[] = 0)
const _FORWARD_DECOUPLED_HITS = Threads.Atomic{Int}(0)
_reset_forward_decoupled_hits!() = (_FORWARD_DECOUPLED_HITS[] = 0)

function _init_forward_integrator(prob, ode_solver::Symbol, rtol::Float64)
    abstol = column_abstol(prob.u0, rtol)
    if ode_solver === :vern9
        return init(prob, Vern9(); reltol=rtol, abstol=abstol,
            callback=_FORWARD_SEGMENT_CALLBACK, save_everystep=false, dense=false, save_end=true)
    elseif ode_solver === :vern8
        return init(prob, Vern8(); reltol=rtol, abstol=abstol,
            callback=_FORWARD_SEGMENT_CALLBACK, save_everystep=false, dense=false, save_end=true)
    elseif ode_solver === :vern7
        return init(prob, Vern7(); reltol=rtol, abstol=abstol,
            callback=_FORWARD_SEGMENT_CALLBACK, save_everystep=false, dense=false, save_end=true)
    end
    throw(ArgumentError("Unknown Forward ode_solver `:$ode_solver`. Expected one of :vern9, :vern8, :vern7."))
end

"""
    integrate_el_region!(odet, ctrl, equil, mats, intr, chunk[, integrator_ref])

Integrate the Euler-Lagrange equations over `chunk`, applying Gaussian reduction and storing steps
in `odet` from a per-step callback. Steps are stored densely near both chunk ends (in q), in the
edge-scan band, and every `save_interval` steps otherwise. When `integrator_ref` is supplied, the
Vern9 integrator is initialized on the first chunk and reused via `reinit!` across later chunks.
"""
function integrate_el_region!(
    odet::OdeState,
    ctrl::ForceFreeStatesControl,
    equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines,
    intr::ForceFreeStatesInternal,
    chunk::IntegrationChunk,
    integrator_ref::Union{Nothing,Base.RefValue{Any}}=nothing
)
    q_start = equil.profiles.q_spline(chunk.psi_start)
    q_end = equil.profiles.q_spline(chunk.psi_end)
    q_range = abs(q_end - q_start)
    rtol = ctrl.algorithm.eulerlagrange_tolerance
    tspan = (chunk.psi_start, chunk.psi_end)

    integ = integrator_ref === nothing ? nothing : integrator_ref[]
    can_reuse =
        integ !== nothing && integ.p isa _ForwardOdeParams &&
        integ.p.ctrl === ctrl && integ.p.equil === equil &&
        integ.p.mats === mats && integ.p.intr === intr && integ.p.odet === odet
    if !can_reuse
        block_mats = (ctrl.algorithm.decouple_toroidal_modes && ctrl.kinetic === nothing && intr.npert > 1) ?
                     _try_build_blockdiag_ideal_mats(mats, intr) : nothing
        params = _ForwardOdeParams(ctrl, equil, mats, intr, odet, block_mats, q_start, q_end, q_range, 0)
        prob = ODEProblem{true,OrdinaryDiffEqVerner.SciMLBase.FullSpecialize}(
            _forward_el_der!, copy(odet.u), tspan, params)
        integ = _init_forward_integrator(prob, ctrl.algorithm.ode_solver, rtol)
        integrator_ref === nothing || (integrator_ref[] = integ)
    else
        p = integ.p::_ForwardOdeParams
        p.q_start = q_start
        p.q_end = q_end
        p.q_range = q_range
        p.steps_in_segment = 0
        # Refresh dtmax and per-column abstol before reinit!(reset_dt=true) selects the initial step.
        integ.opts.dtmax = tspan[2] - tspan[1]
        column_abstol!(integ.opts.abstol, odet.u, rtol)
        integ.opts.reltol = rtol
        reinit!(integ, odet.u; t0=tspan[1], tf=tspan[2], erase_sol=true, reset_dt=true)
        Threads.atomic_add!(_FORWARD_REINIT_HITS, 1)
    end

    solve!(integ)
    sol = integ.sol
    SciMLBase.successful_retcode(sol) ||
        error(
            "Euler-Lagrange integration aborted at ψ = $(@sprintf("%.6f", sol.t[end])) before ψ = $(@sprintf("%.6f", tspan[2])) " *
            "(retcode $(sol.retcode)). Loosen eulerlagrange_tolerance or refine the ψ grid; for kinetic runs, lower kinetic_factor."
        )

    # Always store the final (pre-crossing or edge) state
    if odet.step == 1 || odet.psi_store[odet.step-1] != sol.t[end]
        odet.q = equil.profiles.q_spline(sol.t[end]; hint=odet.spline_hint)
        store_ode_data!(odet, sol.t[end], sol.u[end])
    end

    odet.u .= sol.u[end]
    odet.psifac = sol.t[end]
end

"""
    compute_solution_norms!(u::Array{ComplexF64,3}, odet::OdeState, ctrl::ForceFreeStatesControl, intr::ForceFreeStatesInternal, sing_flag::Bool)

Compute the column norms of u₁ and apply `apply_gaussian_reduction!` to `u` in place when their
growth since the last reduction exceeds `ctrl.algorithm.renorm_threshold`, and always when `sing_flag` is set.
The first call after a reduction records reference norms; if `sing_flag` forces a reduction there, it keeps
the previous reduction's pivot order. Errors if any norm is zero. Port of Fortran `ode_unorm`.

### Arguments

  - `u` - Solution array, updated in place (the integrator state, to avoid copies)
  - `sing_flag` - Whether this call is at a singular surface
"""
function compute_solution_norms!(u::Array{ComplexF64,3}, odet::OdeState, ctrl::ForceFreeStatesControl, intr::ForceFreeStatesInternal, sing_flag::Bool)

    @inbounds for j in axes(u, 2)
        odet.unorm[j] = norm(@view u[:, j, 1])
    end
    if minimum(odet.unorm) == 0
        jmax = argmin(odet.unorm)
        error("One of the first solution vector norms unorm(1,$jmax) = 0")
    end

    # A singular surface always reduces; otherwise reduce when the growth since the last reduction is too uneven
    fix_required = sing_flag
    if odet.new
        odet.new = false
        odet.unorm0 .= odet.unorm
        # A forced reduction right after another keeps that reduction's pivot order (none to keep before the first)
        if sing_flag && odet.ifix > 0
            @views odet.unorm[odet.index[:, odet.ifix]] .= (intr.numpert_total-1):-1:0
        end
    else
        odet.unorm ./= odet.unorm0
        fix_required |= maximum(odet.unorm) / minimum(odet.unorm) > ctrl.algorithm.renorm_threshold
    end

    if fix_required
        next_fixup!(odet, ctrl)
        apply_gaussian_reduction!(u, odet, intr, sing_flag)
        odet.new = true
    end
end

# Advance to the next slot of the reduction record, growing its storage geometrically as needed.
function next_fixup!(odet::OdeState, ctrl::ForceFreeStatesControl)
    if odet.ifix >= size(odet.fixfac, 3)
        oldcap = size(odet.fixfac, 3)
        newcap = max(2 * oldcap, 32)
        N = odet.numpert_total
        fixfac = zeros(ComplexF64, N, N, newcap)
        index = zeros(Int, N, newcap)
        sing_flag = falses(newcap)
        zeroed_idx = [Int[] for _ in 1:newcap]
        fixstep = zeros(Int64, newcap)
        @views fixfac[:, :, 1:oldcap] .= odet.fixfac
        @views index[:, 1:oldcap] .= odet.index
        @views sing_flag[1:oldcap] .= odet.sing_flag
        @views fixstep[1:oldcap] .= odet.fixstep
        for i in 1:oldcap
            zeroed_idx[i] = odet.zeroed_idx[i]
        end
        odet.fixfac = fixfac
        odet.index = index
        odet.sing_flag = sing_flag
        odet.zeroed_idx = zeroed_idx
        odet.fixstep = fixstep
    end
    odet.ifix += 1
    return odet.ifix
end

"""
    apply_gaussian_reduction!(u::Array{ComplexF64,3}, odet::OdeState, intr::ForceFreeStatesInternal, sing_flag::Bool)

Triangularize the solution columns of `u` in place by Gaussian reduction, recording the factors in
`odet.fixfac`/`odet.index` for `transform_u!`. Port of Fortran `ode_fixup`.
"""
function apply_gaussian_reduction!(u::Array{ComplexF64,3}, odet::OdeState, intr::ForceFreeStatesInternal, sing_flag::Bool)

    ifix = odet.ifix
    odet.sing_flag[ifix] = sing_flag
    # The previous region ends at the step before this fixup
    odet.fixstep[ifix] = odet.step - 1

    for isol in 1:intr.numpert_total
        odet.fixfac[isol, isol, ifix] = 1
    end

    # Triangularize primary solutions, columns from largest to smallest growth
    growth_order = sortperm(odet.unorm; rev=true)
    row_free = trues(intr.numpert_total)
    col_free = trues(intr.numpert_total)
    for isol in 1:intr.numpert_total
        ksol = growth_order[isol]
        kpert, best = 1, -Inf
        @inbounds for i in 1:intr.numpert_total
            row_free[i] || continue
            a = abs(u[i, ksol, 1])
            if a > best
                best, kpert = a, i
            end
        end
        odet.index[isol, ifix] = ksol
        col_free[ksol] = false
        row_free[kpert] = false
        # Eliminate other solution vectors below the pivot
        for jsol in 1:intr.numpert_total
            if col_free[jsol]
                odet.fixfac[ksol, jsol, ifix] = -u[kpert, jsol, 1] / u[kpert, ksol, 1]
                @. @views u[:, jsol, :] .= u[:, jsol, :] .+ u[:, ksol, :] .* odet.fixfac[ksol, jsol, ifix]
                u[kpert, jsol, 1] = 0
            end
        end
    end
end

"""
    findmax_dW_edge!(odet::OdeState, ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal)

Fill `odet.edge_scan` with the total dW at every stored step in [`ctrl.dW_edge_scan_start`, `intr.psilim`]
and return the stored-step index of the peak total eigenvalue (NaN steps ignored).
"""
function findmax_dW_edge!(odet::OdeState, ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal)

    # Stored steps from dW_edge_scan_start on are contiguous
    edge_start = findfirst(i -> odet.psi_store[i] >= ctrl.dW_edge_scan_start, 1:odet.step)
    N_edge = odet.step - edge_start + 1

    odet.edge_scan = EdgeScanState(intr.numpert_total, N_edge)
    es = odet.edge_scan

    es.psi .= odet.psi_store[edge_start:odet.step]
    es.q .= odet.q_store[edge_start:odet.step]

    es.wvmat = free_compute_wv_spline(ctrl, equil, intr)

    # Steps with a singular wp solve stay NaN
    for j in 1:N_edge
        istep = edge_start + j - 1
        odet.psifac = odet.psi_store[istep]
        odet.u .= odet.u_store[:, :, :, istep]
        try
            result = free_compute_total(equil, mats, intr, odet)
            es.total_eigenvalue[j] = result.total_eigenvalue
            es.plasma_energy[j] = result.plasma_energy
            es.vacuum_energy[j] = result.vacuum_energy
            es.vacuum_eigenvalue[j] = result.vacuum_eigenvalue
        catch e
            e isa LinearAlgebra.SingularException || rethrow()
        end
    end

    peak_j = argmax(j -> isnan(real(es.total_eigenvalue[j])) ? typemin(Float64) : real(es.total_eigenvalue[j]), 1:N_edge)
    return edge_start + peak_j - 1
end

"""
    scan_edge_dW!(odet, ctrl, equil, mats, intr; verbose=intr.verbose) -> Bool

Record the edge-dW scan over [dW_edge_scan_start, psilim] on `odet.edge_scan`. With `truncate_at_dW_peak`, the
scan's peak becomes the plasma edge via `truncate_integration!`; otherwise the integration is left
untouched. Returns whether it truncated.
"""
function scan_edge_dW!(odet::OdeState, ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines, intr::ForceFreeStatesInternal; verbose::Bool=intr.verbose)
    ctrl.dW_edge_scan_start < intr.psilim || return false
    saved_psifac, saved_u = odet.psifac, copy(odet.u)
    peak_step = findmax_dW_edge!(odet, ctrl, equil, mats, intr)
    psi_peak, q_peak = odet.psi_store[peak_step], odet.q_store[peak_step]
    if ctrl.truncate_at_dW_peak
        truncate_integration!(odet, intr, equil, peak_step)
    else
        odet.psifac = saved_psifac
        odet.u .= saved_u
    end
    verbose && @info "Edge-dW peak at ψ = $(@sprintf("%.4f", psi_peak)), q = $(@sprintf("%.3f", q_peak)); " *
          (ctrl.truncate_at_dW_peak ? "adopted as the plasma edge" : "integration domain unchanged")
    return ctrl.truncate_at_dW_peak
end

"""
    transform_u!(odet::OdeState, intr::ForceFreeStatesInternal)

Undo the Gaussian reductions applied during integration, transforming the stored solutions in
`odet` in place into the true solution vectors.
"""
function transform_u!(odet::OdeState, intr::ForceFreeStatesInternal; decouple::Bool=false)

    return Utilities.with_blas_threads(1) do
        odet.ifix == 0 && return nothing
        N = intr.numpert_total
        M = intr.mpert
        npert = intr.npert
        use_blk = decouple && npert > 1 && N == M * npert
        # One running region transform, one rank-1 reduction matrix, one product buffer.
        curr_T = Matrix{ComplexF64}(undef, N, N)
        G = Matrix{ComplexF64}(undef, N, N)
        buf = Matrix{ComplexF64}(undef, N, N)
        buf_blk = use_blk ? Matrix{ComplexF64}(undef, M, M) : nothing
        # Two-column GEMM work buffers for the pivot update. `C2lo`/`C2hi` keep the pivot column
        # in the slot that the 2x2 triangular factor needs, so only the target column is copied
        # per (pivot, target) pair. `T2lo`/`T2hi` are the lower/upper order-preserving factors.
        C2lo = Matrix{ComplexF64}(undef, N, 2)
        C2hi = Matrix{ComplexF64}(undef, N, 2)
        prod2 = Matrix{ComplexF64}(undef, N, 2)
        T2lo = Matrix{ComplexF64}(undef, 2, 2)
        T2hi = Matrix{ComplexF64}(undef, 2, 2)
        mask = trues(N)
        curr_T .= 0
        @inbounds for i in 1:N
            curr_T[i, i] = 1
        end

        # Sweep backwards: region ifix uses G_ifix · G_{ifix+1} · … · G_last. The region after the
        # last fixup needs no multiplication at all because its transform is the identity.
        for ifix in odet.ifix:-1:1
            G .= 0
            @inbounds for i in 1:N
                G[i, i] = 1
            end
            mask .= true
            for isol in 1:N
                ksol = odet.index[isol, ifix]
                mask[ksol] = false
                # Right-multiplying by I + e_ksol·rowᴴ updates only the masked columns:
                # G[:, jsol] += fixfac[ksol, jsol] · G[:, ksol]. Evaluate each pair through a
                # 2-column BLAS GEMM whose k-order reproduces the historical full `G * temp`
                # zgemm product bit-for-bit on the same BLAS micro-kernel when `4 <= N <= GEMM_Q`
                # (for `N <= 3` generic small-matmul does not call BLAS, and above OpenBLAS's
                # K-panel blocking size `GEMM_Q` the full GEMM splits panels; a scalar re/im
                # emulation drifted at the 1e-11 level on ill-conditioned multi-n runs).
                # Column `ksol` is staged once per pivot; the target column is copied in/out.
                @inbounds for i in 1:N
                    v = G[i, ksol]
                    C2lo[i, 2] = v
                    C2hi[i, 1] = v
                end
                for jsol in 1:N
                    mask[jsol] || continue
                    f = odet.fixfac[ksol, jsol, ifix]
                    iszero(f) && continue
                    if jsol < ksol
                        # Ascending k-order: identity at jsol, then pivot factor at ksol.
                        @inbounds for i in 1:N
                            C2lo[i, 1] = G[i, jsol]
                        end
                        T2lo[1, 1] = 1
                        T2lo[1, 2] = 1
                        T2lo[2, 1] = 0
                        T2lo[2, 2] = f
                        mul!(prod2, C2lo, T2lo)
                    else
                        # Ascending k-order: pivot factor at ksol, then identity at jsol.
                        @inbounds for i in 1:N
                            C2hi[i, 2] = G[i, jsol]
                        end
                        T2hi[1, 1] = 1
                        T2hi[1, 2] = f
                        T2hi[2, 1] = 0
                        T2hi[2, 2] = 1
                        mul!(prod2, C2hi, T2hi)
                    end
                    @inbounds for i in 1:N
                        G[i, jsol] = prod2[i, 2]
                    end
                end
            end
            # Drop the resonant solutions zeroed at an ideal crossing
            if odet.sing_flag[ifix]
                for zeroed_idx in odet.zeroed_idx[ifix]
                    @views G[:, odet.index[zeroed_idx, ifix]] .= 0
                end
            end

            mul!(buf, G, curr_T)
            copyto!(curr_T, buf)

            jfix = ifix == 1 ? 1 : odet.fixstep[ifix-1] + 1
            kfix = odet.fixstep[ifix]
            if jfix <= kfix
                blk_T = use_blk && _is_block_diagonal(curr_T, M, npert)
                for istep in jfix:kfix
                    u1_s = @view(odet.u_store[:, :, 1, istep])
                    u2_s = @view(odet.u_store[:, :, 2, istep])
                    if blk_T && _is_block_diagonal(u1_s, M, npert) && _is_block_diagonal(u2_s, M, npert)
                        for ib in 1:npert
                            r = ((ib-1)*M+1):(ib*M)
                            t_b = @view curr_T[r, r]
                            mul!(buf_blk, @view(u1_s[r, r]), t_b)
                            @views u1_s[r, r] .= buf_blk
                            mul!(buf_blk, @view(u2_s[r, r]), t_b)
                            @views u2_s[r, r] .= buf_blk
                        end
                    else
                        mul!(buf, u1_s, curr_T)
                        u1_s .= buf
                        mul!(buf, u2_s, curr_T)
                        u2_s .= buf
                    end
                    # Only analytically supplied (galerkin) derivative stores exist yet; materialized ones come after
                    if !isempty(odet.du_store)
                        mul!(buf, @view(odet.du_store[:, :, istep]), curr_T)
                        @views odet.du_store[:, :, istep] .= buf
                        mul!(buf, @view(odet.xi_s_store[:, :, istep]), curr_T)
                        @views odet.xi_s_store[:, :, istep] .= buf
                    end
                end
            end
        end
        return nothing
    end
end

"""
    sing_der!(
        du::Array{ComplexF64,3},
        u::Array{ComplexF64,3},
        params::Tuple{ForceFreeStatesControl, Equilibrium.PlasmaEquilibrium, MatrixSplines, ForceFreeStatesInternal, OdeState, IntegrationChunk},
        psieval::Float64
    )

In-place Euler-Lagrange derivative du/dψ at `psieval` [Glasser Phys. Plasmas 2016 112506 Eq. 24],
ideal or kinetic, in the `(du, u, p, t)` form the ODE solver calls; `du` and `u` have shape
`(numpert_total, ncolumns, 2)`. Ξ_s is not computed here; see [`compute_node_xi_s!`](@ref).
"""
function sing_der!(du::Array{ComplexF64,3}, u::Array{ComplexF64,3},
    params::Tuple{ForceFreeStatesControl,Equilibrium.PlasmaEquilibrium,
        MatrixSplines,ForceFreeStatesInternal,OdeState,IntegrationChunk},
    psieval::Float64)
    ctrl, equil, mats, intr, odet, _ = params
    return sing_der!(du, u, ctrl, equil, mats, intr, odet, psieval)
end

"""
    sing_der!(du, u, ctrl, equil, mats, intr, odet, psieval)

Unpacked-argument form of the Euler-Lagrange derivative, using `odet`'s spline hints and
recording q at `psieval` in `odet.q`. Not safe to call concurrently on a shared `odet`;
multi-threaded callers should use [`el_derivatives!`](@ref) with their own hints.
"""
function sing_der!(du::Array{ComplexF64,3}, u::Array{ComplexF64,3},
    ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines,
    intr::ForceFreeStatesInternal, odet::OdeState, psieval::Float64)
    odet.q = el_derivatives!(du, u, ctrl.kinetic !== nothing, equil, mats, intr, psieval, odet.spline_hint, odet.mats_hint)
    return nothing
end

"""
    _solve_cholesky_lower!(L, B) -> B

Solve `L·Lᴴ·X = B` in place (overwriting `B`) where `L` holds the lower Cholesky factor of a
Hermitian matrix and only its lower triangle is read. Strided complex operands take a single
`LAPACK.potrs!('L', ...)`; anything else falls back to the explicit two-triangle solve.
"""
@inline function _solve_cholesky_lower!(L::AbstractMatrix, B::AbstractMatrix)
    size(B, 2) == 0 && return B
    if L isa StridedMatrix{ComplexF64} && B isa StridedMatrix{ComplexF64} &&
       stride(L, 1) == 1 && stride(B, 1) == 1
        LAPACK.potrs!('L', L, B)
    else
        ldiv!(LowerTriangular(L), B)
        ldiv!(UpperTriangular(L'), B)
    end
    return B
end

"""
    el_derivatives!(du, u, kinetic, equil, mats, intr, psieval, spline_hint, mats_hint) -> q

Euler-Lagrange (or, when `kinetic` is true, FKG) derivative kernel: writes du₁/dψ and du₂/dψ at
`psieval` into `du` and returns q there, for any number of solution columns. Holds no state of its own — the two hints are the
caller's interval-search accelerators, so concurrent callers just pass their own.
"""
@with_pool pool function el_derivatives!(du::Array{ComplexF64,3}, u::Array{ComplexF64,3},
    kinetic::Bool, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines,
    intr::ModeSpace, psieval::Float64, spline_hint::Base.RefValue{Int}, mats_hint::Base.RefValue{Int};
    decouple_toroidal_modes::Bool=false)

    Npert = intr.numpert_total

    singfac_vec = acquire!(pool, Float64, Npert)

    fmat_lower = acquire!(pool, ComplexF64, Npert, Npert)
    kmat = similar!(pool, fmat_lower)
    gmat = similar!(pool, fmat_lower)

    u1 = @view(u[:, :, 1])
    u2 = @view(u[:, :, 2])
    du1 = @view(du[:, :, 1])
    du2 = @view(du[:, :, 2])

    # singfac = 1 / (m - nq), filled in the same (m inner, n outer) order as the reshaped matrix
    q = equil.profiles.q_spline(psieval; hint=spline_hint)
    idx = 1
    @inbounds for n in intr.nlow:intr.nhigh, m in intr.mlow:intr.mhigh
        singfac_vec[idx] = inv(m - n * q)
        idx += 1
    end

    kin = mats.kinetic
    if kinetic
        kin === nothing && error("el_derivatives! called with kinetic=true but mats carries no kinetic matrices")
        # Kinetic path: FKG matrices, evaluated with the caller's hint (never a shared one)
        f0mat = similar!(pool, fmat_lower)
        pmat_kin = similar!(pool, fmat_lower)
        paat_kin = similar!(pool, fmat_lower)
        kkmat_kin = similar!(pool, fmat_lower)
        kkaat_kin = similar!(pool, fmat_lower)
        r1mat_kin = similar!(pool, fmat_lower)
        r2mat_kin = similar!(pool, fmat_lower)
        r3mat_kin = similar!(pool, fmat_lower)
        gaat_kin = similar!(pool, fmat_lower)

        kin.F0_spline(vec(f0mat), psieval; hint=mats_hint)
        kin.P_spline(vec(pmat_kin), psieval; hint=mats_hint)
        kin.P_spline_adj(vec(paat_kin), psieval; hint=mats_hint)
        kin.Kk_spline(vec(kkmat_kin), psieval; hint=mats_hint)
        kin.Kk_spline_adj(vec(kkaat_kin), psieval; hint=mats_hint)
        kin.R1_spline(vec(r1mat_kin), psieval; hint=mats_hint)
        kin.R2_spline(vec(r2mat_kin), psieval; hint=mats_hint)
        kin.R3_spline(vec(r3mat_kin), psieval; hint=mats_hint)
        kin.G_spline_adj(vec(gaat_kin), psieval; hint=mats_hint)

        # Build singfac-dependent F̄, K̄, K̄†, Ḡ† matrices (Logan 2015 Appendix C, Eqs C.5-C.11):
        # F̄(i,j) = q1*f0*q2 - q1*P - P†'*q2 + R1
        # K̄(i,j) = q1*KK + R2
        # K̄†(i,j) = KK†*q2 + R3
        # where q1 = (m₁ - n*q), q2 = (m₂ - n*q) — direct singfac, NOT 1/(m-nq) as in ideal path
        singfac_direct = acquire!(pool, Float64, Npert)
        idx = 1
        @inbounds for n in intr.nlow:intr.nhigh, m in intr.mlow:intr.mhigh
            singfac_direct[idx] = m - n * q
            idx += 1
        end

        # fmat_lower, kmat, kaat_kin hold F̄, K̄, K̄†
        kaat_kin = similar!(pool, fmat_lower)
        for j in 1:Npert
            q2 = singfac_direct[j]
            for i in 1:Npert
                q1 = singfac_direct[i]
                fmat_lower[i, j] = q1 * f0mat[i, j] * q2 - q1 * pmat_kin[i, j] -
                                   conj(paat_kin[j, i]) * q2 + r1mat_kin[i, j]
                kmat[i, j] = q1 * kkmat_kin[i, j] + r2mat_kin[i, j]
                kaat_kin[i, j] = kkaat_kin[i, j] * q2 + r3mat_kin[i, j]
            end
        end
        gmat .= gaat_kin

        # Kinetic ODE (Logan 2015 Eq 7.46): singfac absorbed into F̄/K̄/K̄†, no explicit Q⁻¹
        # du₁ = F̄⁻¹(u₂ - K̄·u₁), accumulated directly in du1
        du1 .= u2
        mul!(du1, kmat, u1, -1.0, 1.0)
        # Kinetic F̄ is non-Hermitian: LU rather than Cholesky
        _, ipiv2, _ = LAPACK.getrf!(fmat_lower)
        LAPACK.getrs!('N', fmat_lower, ipiv2, du1)

        # du₂ = Ḡ†·u₁ + K̄†·du₁  (Logan 2015 Eq C.10-C.11)
        mul!(du2, gmat, u1)
        mul!(du2, kaat_kin, du1, 1.0, 1.0)

    else
        # Ideal path [Glasser 2016 Eqs. 22-24]
        mats.ideal.F_spline_lower(vec(fmat_lower), psieval; hint=mats_hint)
        mats.ideal.K_spline(vec(kmat), psieval; hint=mats_hint)
        mats.ideal.G_spline(vec(gmat), psieval; hint=mats_hint)

        # Solve the full Npert system on every call by default. When opt-in `decouple_toroidal_modes`
        # is enabled and F/K/G are verified block-diagonal across toroidal modes, execute npert
        # independent mpert×mpert block solves (falling back cleanly to the full Npert solve on any
        # nonzero off-block coupling).
        mpert = intr.mpert
        npert = intr.npert
        if decouple_toroidal_modes && npert > 1 && Npert == mpert * npert &&
           _is_block_diagonal(fmat_lower, mpert, npert) &&
           _is_block_diagonal(kmat, mpert, npert) &&
           _is_block_diagonal(gmat, mpert, npert)
            block_u = size(u, 2) == Npert && _is_block_diagonal(u1, mpert, npert) && _is_block_diagonal(u2, mpert, npert)
            if block_u
                _zero_offblocks!(du1, mpert, npert)
                _zero_offblocks!(du2, mpert, npert)
            end
            for ib in 1:npert
                r = ((ib-1)*mpert+1):(ib*mpert)
                sf_b = @view singfac_vec[r]
                f_b = @view fmat_lower[r, r]
                k_b = @view kmat[r, r]
                g_b = @view gmat[r, r]
                u1_b = block_u ? @view(u1[r, r]) : @view(u1[r, :])
                u2_b = block_u ? @view(u2[r, r]) : @view(u2[r, :])
                du1_b = block_u ? @view(du1[r, r]) : @view(du1[r, :])
                du2_b = block_u ? @view(du2[r, r]) : @view(du2[r, :])
                du1_b .= u2_b .* sf_b
                mul!(du1_b, k_b, u1_b, -1.0, 1.0)
                _solve_cholesky_lower!(f_b, du1_b)
                mul!(du2_b, g_b, u1_b)
                mul!(du2_b, adjoint(k_b), du1_b, 1.0, 1.0)
                du1_b .*= sf_b
            end
            Threads.atomic_add!(_FORWARD_DECOUPLED_HITS, 1)
            return q
        end
        # du[1] = - F̄⁻¹ * K̄ * u[1] + F̄⁻¹ * Q⁻¹ * u[2]
        du1 .= u2 .* singfac_vec
        mul!(du1, kmat, u1, -1.0, 1.0)
        _solve_cholesky_lower!(fmat_lower, du1)
        # du[2] = G * u[1] + K̄^† * du[1] = G * u[1] - K̄^† * F̄⁻¹ * K̄ * u[1] + K̄^† * F̄⁻¹ * Q⁻¹ * u[2]
        mul!(du2, gmat, u1)
        mul!(du2, adjoint(kmat), du1, 1.0, 1.0)
        # du[1] = - Q⁻¹ * F̄⁻¹ * K̄ * u[1] + Q⁻¹ * F̄⁻¹ * Q⁻¹ * u[2]
        du1 .*= singfac_vec
    end
    return q
end

# Return true iff square matrix `A` of size `(mpert*npert, mpert*npert)` has exact zero off-blocks
# across its `npert` toroidal diagonal blocks. Used to guard axisymmetric multi-n block shortcuts.
function _is_block_diagonal(A::AbstractMatrix{ComplexF64}, mpert::Int, npert::Int)::Bool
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

# Compute only du1 = d(u1)/dψ for the ideal system using caller-supplied scratch, skipping
# G_spline evaluation and both du2 BLAS products. Bit-exact with the first half of `el_derivatives!`.
function _el_du1_ideal_scratch!(
    du1::AbstractMatrix{ComplexF64},
    u1::AbstractMatrix{ComplexF64},
    u2::AbstractMatrix{ComplexF64},
    equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines,
    intr::ModeSpace,
    psieval::Float64,
    spline_hint::Base.RefValue{Int},
    mats_hint::Base.RefValue{Int},
    singfac_vec::Vector{Float64},
    fmat_lower::Matrix{ComplexF64},
    kmat::Matrix{ComplexF64}
)
    q = equil.profiles.q_spline(psieval; hint=spline_hint)
    idx = 1
    @inbounds for n in intr.nlow:intr.nhigh, m in intr.mlow:intr.mhigh
        singfac_vec[idx] = inv(m - n * q)
        idx += 1
    end

    mats.ideal.F_spline_lower(vec(fmat_lower), psieval; hint=mats_hint)
    mats.ideal.K_spline(vec(kmat), psieval; hint=mats_hint)

    du1 .= u2 .* singfac_vec
    mul!(du1, kmat, u1, -1.0, 1.0)
    _solve_cholesky_lower!(fmat_lower, du1)
    du1 .*= singfac_vec
    return q
end

# Compute only du1 = d(u1)/dψ (ideal or kinetic), skipping G_spline / adjoint kinetic splines and
# du2 BLAS work. Bit-exact with the first half of `el_derivatives!`.
@with_pool pool function _el_du1!(
    du1::AbstractMatrix{ComplexF64},
    u1::AbstractMatrix{ComplexF64},
    u2::AbstractMatrix{ComplexF64},
    kinetic::Bool,
    equil::Equilibrium.PlasmaEquilibrium,
    mats::MatrixSplines,
    intr::ModeSpace,
    psieval::Float64,
    spline_hint::Base.RefValue{Int},
    mats_hint::Base.RefValue{Int}
)
    Npert = intr.numpert_total
    if !kinetic
        singfac_vec = acquire!(pool, Float64, Npert)
        fmat_lower = acquire!(pool, ComplexF64, Npert, Npert)
        kmat = similar!(pool, fmat_lower)
        return _el_du1_ideal_scratch!(du1, u1, u2, equil, mats, intr, psieval,
            spline_hint, mats_hint, singfac_vec, fmat_lower, kmat)
    end

    kin = mats.kinetic
    kin === nothing && error("_el_du1! called with kinetic=true but mats carries no kinetic matrices")
    q = equil.profiles.q_spline(psieval; hint=spline_hint)
    singfac_direct = acquire!(pool, Float64, Npert)
    idx = 1
    @inbounds for n in intr.nlow:intr.nhigh, m in intr.mlow:intr.mhigh
        singfac_direct[idx] = m - n * q
        idx += 1
    end

    fbar = acquire!(pool, ComplexF64, Npert, Npert)
    kmat = similar!(pool, fbar)
    f0mat = similar!(pool, fbar)
    pmat_kin = similar!(pool, fbar)
    paat_kin = similar!(pool, fbar)
    kkmat_kin = similar!(pool, fbar)
    r1mat_kin = similar!(pool, fbar)
    r2mat_kin = similar!(pool, fbar)

    kin.F0_spline(vec(f0mat), psieval; hint=mats_hint)
    kin.P_spline(vec(pmat_kin), psieval; hint=mats_hint)
    kin.P_spline_adj(vec(paat_kin), psieval; hint=mats_hint)
    kin.Kk_spline(vec(kkmat_kin), psieval; hint=mats_hint)
    kin.R1_spline(vec(r1mat_kin), psieval; hint=mats_hint)
    kin.R2_spline(vec(r2mat_kin), psieval; hint=mats_hint)

    @inbounds for j in 1:Npert
        q2 = singfac_direct[j]
        for i in 1:Npert
            q1 = singfac_direct[i]
            fbar[i, j] = q1 * f0mat[i, j] * q2 - q1 * pmat_kin[i, j] -
                         conj(paat_kin[j, i]) * q2 + r1mat_kin[i, j]
            kmat[i, j] = q1 * kkmat_kin[i, j] + r2mat_kin[i, j]
        end
    end

    du1 .= u2
    mul!(du1, kmat, u1, -1.0, 1.0)
    _, ipiv, _ = LAPACK.getrf!(fbar)
    LAPACK.getrs!('N', fbar, ipiv, du1)
    return q
end

# Single-threaded BLAS kernel of `compute_node_xi_s!` with caller-supplied scratch matrices.
# Callers already inside `Utilities.with_blas_threads(1)` (including multi-threaded radial loops)
# invoke this directly to avoid per-node LBT queries and share task-local scratch. When `npert > 1`
# and A/B/C are block-diagonal in n, executes per M×M toroidal block.
function _compute_node_xi_s_singlethread!(
    xi_s::AbstractMatrix{ComplexF64},
    du1::AbstractMatrix{ComplexF64},
    u1::AbstractMatrix{ComplexF64},
    mats::MatrixSplines,
    psieval::Float64,
    amat::Matrix{ComplexF64},
    bmat::Matrix{ComplexF64},
    cmat::Matrix{ComplexF64};
    kinetic::Bool=false,
    hint::Base.RefValue{Int}=Ref(1),
    npert::Int=1
)
    # The kinetic A is non-Hermitian, hence LU below instead of Cholesky
    active_mats = kinetic ? mats.kinetic : mats.ideal
    active_mats === nothing && error("compute_node_xi_s! called with kinetic=true but mats carries no kinetic matrices")
    active_mats.A_spline(vec(amat), psieval; hint=hint)
    active_mats.B_spline(vec(bmat), psieval; hint=hint)
    active_mats.C_spline(vec(cmat), psieval; hint=hint)

    N = size(u1, 1)
    mpert = (npert > 1 && N % npert == 0) ? N ÷ npert : N
    if npert > 1 && N == mpert * npert &&
       _is_block_diagonal(amat, mpert, npert) &&
       _is_block_diagonal(bmat, mpert, npert) &&
       _is_block_diagonal(cmat, mpert, npert)
        block_rhs = size(u1, 2) == N && _is_block_diagonal(u1, mpert, npert) && _is_block_diagonal(du1, mpert, npert)
        block_rhs && fill!(xi_s, zero(ComplexF64))
        for ib in 1:npert
            r = ((ib-1)*mpert+1):(ib*mpert)
            ab = @view amat[r, r]
            bb = @view bmat[r, r]
            cb = @view cmat[r, r]
            xb = block_rhs ? @view(xi_s[r, r]) : @view(xi_s[r, :])
            db = block_rhs ? @view(du1[r, r]) : @view(du1[r, :])
            ub = block_rhs ? @view(u1[r, r]) : @view(u1[r, :])
            mul!(xb, bb, db)
            mul!(xb, cb, ub, 1.0, 1.0)
            xb .*= -1
            if kinetic
                _, ipiv, _ = LAPACK.getrf!(ab)
                LAPACK.getrs!('N', ab, ipiv, xb)
            else
                LAPACK.potrf!('U', ab)
                LAPACK.potrs!('U', ab, xb)
            end
        end
        return xi_s
    end

    # Form the right-hand side first, then solve A·xi_s = rhs once.
    mul!(xi_s, bmat, du1)
    mul!(xi_s, cmat, u1, 1.0, 1.0)
    xi_s .*= -1

    if kinetic
        _, ipiv, _ = LAPACK.getrf!(amat)
        LAPACK.getrs!('N', amat, ipiv, xi_s)
    else
        LAPACK.potrf!('U', amat)
        LAPACK.potrs!('U', amat, xi_s)
    end
    return xi_s
end

"""
    compute_node_xi_s!(xi_s, du1, u1, mats, psieval; kinetic=false, hint=Ref(1), npert=1)

Evaluate Ξ_s = -A⁻¹(B·Ξ′_ψ + C·Ξ_ψ) [Glasser Phys. Plasmas 2016 112506 Eq. 18] at `psieval` into
`xi_s`. `du1` and `u1` are the Ξ′_ψ and Ξ_ψ blocks at that ψ (an `el_derivatives!` result and its input).
With `kinetic=true` the non-Hermitian kinetic A is used. Passing `npert > 1` enables per-n block
execution when `A`, `B`, `C` are axisymmetric block-diagonal.
"""
@with_pool pool function compute_node_xi_s!(xi_s::AbstractMatrix{ComplexF64}, du1::AbstractMatrix{ComplexF64},
    u1::AbstractMatrix{ComplexF64}, mats::MatrixSplines, psieval::Float64;
    kinetic::Bool=false, hint::Base.RefValue{Int}=Ref(1), npert::Int=1)

    return Utilities.with_blas_threads(1) do
        Npert = size(u1, 1)
        amat = acquire!(pool, ComplexF64, Npert, Npert)
        bmat = similar!(pool, amat)
        cmat = similar!(pool, amat)
        return _compute_node_xi_s_singlethread!(xi_s, du1, u1, mats, psieval, amat, bmat, cmat;
            kinetic=kinetic, hint=hint, npert=npert)
    end
end
