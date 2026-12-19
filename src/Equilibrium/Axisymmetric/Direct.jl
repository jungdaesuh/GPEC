"""
    DirectBField

Internal mutable struct to hold B-field components and their derivatives at a point.
It is used as a temporary workspace to avoid allocations in tight loops.
"""
@kwdef mutable struct DirectBField
    psi::Float64 = 0.0
    psir::Float64 = 0.0   # d(psi)/dr
    psiz::Float64 = 0.0   # d(psi)/dz
    psirz::Float64 = 0.0  # d2(psi)/drdz
    psirr::Float64 = 0.0  # d2(psi)/drdr
    psizz::Float64 = 0.0  # d2(psi)/dzdz
    f::Float64 = 0.0      # F = R*Bt
    f1::Float64 = 0.0     # dF/d(psi_norm)
    p::Float64 = 0.0      # mu0*Pressure
    p1::Float64 = 0.0     # dP/d(psi_norm)
    br::Float64 = 0.0     # Br
    bz::Float64 = 0.0     # Bz
    brr::Float64 = 0.0    # d(Br)/dr
    brz::Float64 = 0.0    # d(Br)/dz
    bzr::Float64 = 0.0    # d(Bz)/dr
    bzz::Float64 = 0.0    # d(Bz)/dz
    f_sq::Vector{Float64} = Float64[]   # reusable scratch for sq_in values
    f1_sq::Vector{Float64} = Float64[]  # reusable scratch for sq_in derivative values
end

"""
    FieldLineDerivParams

Constant parameters of the field-line ODE, read by `direct_fieldline_der!` and `arclength_fieldline_der!`.
"""
struct FieldLineDerivParams{I2D<:FastInterpolations.CubicInterpolantND,S<:FastInterpolations.CubicSeriesInterpolant,D}
    ro::Float64
    zo::Float64
    psi_in::I2D
    sq_in::S
    sq_in_deriv::D
    psio::Float64
    power_bp::Int
    power_b::Int
    power_r::Int
    power_rc::Int  # minor radius rfac = √((R-R₀)²+(Z-Z₀)²) power exponent
    bfield::DirectBField
    psi_hint::Tuple{Base.RefValue{Int},Base.RefValue{Int}}  # reusable 2D interpolation hint
    sq_hint::Base.RefValue{Int}                             # reusable profile interpolation hint
    psi0::Base.RefValue{Float64}                            # ψ of the surface being traced (updated per surface)
end

# Backward-compatible 13-argument constructor (used by DirectArcLength.jl), defaulting psi0 to 0.
function FieldLineDerivParams(ro::Float64, zo::Float64, psi_in::I2D, sq_in::S, sq_in_deriv::D, psio::Float64,
    power_bp::Int, power_b::Int, power_r::Int, power_rc::Int, bfield::DirectBField,
    psi_hint::Tuple{Base.RefValue{Int},Base.RefValue{Int}}, sq_hint::Base.RefValue{Int}
) where {I2D<:FastInterpolations.CubicInterpolantND,S<:FastInterpolations.CubicSeriesInterpolant,D}
    return FieldLineDerivParams(ro, zo, psi_in, sq_in, sq_in_deriv, psio, power_bp, power_b, power_r, power_rc,
        bfield, psi_hint, sq_hint, Ref(0.0))
end

"""
    direct_get_bfield!(bf_out, r, z, psi_in, sq_in, sq_in_deriv, psio; derivs=0)

Evaluates ψ, the profiles F and P, and the poloidal field with its derivatives at (R, Z), in place in `bf_out`.
Port of Fortran `direct_get_bfield`.

## Arguments

  - `psi_in`: 2D cubic interpolant of the poloidal flux `ψ(R,Z)`
  - `sq_in`, `sq_in_deriv`: profile series `F(ψ_norm)`, `P(ψ_norm)` and its derivative
  - `psio`: ψ at the magnetic axis; ψ_norm = 1 - ψ/psio
  - `derivs`: number of ψ derivatives to evaluate (0, 1, or 2)
"""
function direct_get_bfield!(
    bf_out::DirectBField,
    r::Float64,
    z::Float64,
    psi_in::FastInterpolations.CubicInterpolantND,
    sq_in::FastInterpolations.CubicSeriesInterpolant,
    sq_in_deriv,
    psio::Float64;
    derivs::Int=0,
    hint::Union{Nothing,Tuple{Base.RefValue{Int},Base.RefValue{Int}}}=nothing,
    sq_hint::Union{Nothing,Base.RefValue{Int}}=nothing,
    need_profiles::Bool=true,
    need_profile_derivs::Bool=need_profiles
)
    # Evaluate 2D interpolant for psi(r,z) and its derivatives
    if derivs == 0
        bf_out.psi = psi_in((r, z); hint=hint)
    elseif derivs == 1
        bf_out.psi = psi_in((r, z); hint=hint)
        bf_out.psir = psi_in((r, z); deriv=DerivOp(1, 0), hint=hint)
        bf_out.psiz = psi_in((r, z); deriv=DerivOp(0, 1), hint=hint)
    else # derivs >= 2
        bf_out.psi = psi_in((r, z); hint=hint)
        bf_out.psir = psi_in((r, z); deriv=DerivOp(1, 0), hint=hint)
        bf_out.psiz = psi_in((r, z); deriv=DerivOp(0, 1), hint=hint)
        bf_out.psirr = psi_in((r, z); deriv=DerivOp(2, 0), hint=hint)
        bf_out.psirz = psi_in((r, z); deriv=DerivOp(1, 1), hint=hint)
        bf_out.psizz = psi_in((r, z); deriv=DerivOp(0, 2), hint=hint)
    end

    # Evaluate magnetic fields from equilibrium profiles
    if need_profiles
        psi_norm = (psio > 1e-12) ? (1.0 - bf_out.psi / psio) : 0.0
        psi_norm = clamp(psi_norm, 0.0, 1.0)

        nser = n_series(sq_in)
        f_sq = bf_out.f_sq
        length(f_sq) == nser || (bf_out.f_sq = f_sq = Vector{Float64}(undef, nser))
        sq_in(f_sq, psi_norm; hint=sq_hint)
        bf_out.f = f_sq[1]  # F = R*Bt
        bf_out.p = f_sq[2]  # μ0*Pressure

        if need_profile_derivs
            nser_deriv = n_series(sq_in_deriv.parent)
            f1_sq = bf_out.f1_sq
            length(f1_sq) == nser_deriv || (bf_out.f1_sq = f1_sq = Vector{Float64}(undef, nser_deriv))
            sq_in_deriv(f1_sq, psi_norm; hint=sq_hint)
            bf_out.f1 = f1_sq[1] # dF/dψ
            bf_out.p1 = f1_sq[2] # dP/dψ
        end
    end

    (derivs == 0) && return

    # Evaluate B-field derivative components
    bf_out.br = bf_out.psiz / r # Br = (1/R) * ∂ψ/∂Z
    bf_out.bz = -bf_out.psir / r # Bz = -(1/R) * ∂ψ/∂R

    (derivs == 1) && return

    # Evaluate more derivatives of B-field components
    bf_out.brr = (bf_out.psirz - bf_out.br) / r
    bf_out.brz = bf_out.psizz / r
    bf_out.bzr = -(bf_out.psirr + bf_out.bz) / r
    bf_out.bzz = -bf_out.psirz / r
end

# Numerical controls of the magnetic-axis search.
const AXIS_MARCH_STEPS = 200      # midplane march steps allowed before giving up on a B_z sign change
const AXIS_NEWTON_ITERATIONS = 200
const AXIS_SINGULAR_DET = 1e-20   # absolute floor on |det ∂(B_R,B_Z)/∂(R,Z)| in T²/m²; it does not scale with ψ₀ or machine size
const AXIS_STEP_RTOL = 1e-12      # Newton step test, relative to R
const AXIS_RESIDUAL_RTOL = 1e-10  # bound on |B_p| relative to B_scale, applied on the restart path only
const AXIS_SEED_CELL_TOL = 0.1    # the bisection sweep has settled when a pass moves the point by less than this many cells
const AXIS_SEED_PASSES = 50
const AXIS_PSI_RATIO = (0.5, 2.0) # accepted band of ψ(axis)/ψ₀; every reader puts ψ = ψ₀ at the axis
const SEPARATRIX_STEPS = 2000     # the Fortran allows more Newton steps here than for the axis solve

_axis_jacobian_det(bf::DirectBField) = bf.brr * bf.bzz - bf.brz * bf.bzr

# Poloidal-field scale |ψ₀| / (R ΔR), about a sixth of the edge poloidal field.
_axis_field_scale(rp::DirectRunInput, r::Float64) = abs(rp.psio) / (r * (rp.rmax - rp.rmin))

"""
    _midplane_axis_guess(rp, bfield, sq_in_deriv) -> (r, z, step)

Initial guess for the axis: march outward along the grid's midplane `Z`, in steps of a twentieth of the grid width, until
`B_z ≥ 0`.
"""
function _midplane_axis_guess(rp::DirectRunInput, bfield::DirectBField, sq_in_deriv)
    r = (rp.rmax + rp.rmin) / 2.0
    z = (rp.zmax + rp.zmin) / 2.0
    step = (rp.rmax - rp.rmin) / 20.0
    for _ in 1:AXIS_MARCH_STEPS
        direct_get_bfield!(bfield, r, z, rp.psi_in, rp.sq_in, sq_in_deriv, rp.psio; derivs=1, need_profiles=false)
        bfield.bz >= 0.0 && return r, z, step
        r += step
    end
    error("Took too many iterations to get bz=0.")
end

"""
    _axis_newton(rp, bfield, sq_in_deriv, r, z, cap) -> (r, z, failure)

Newton iteration for the O-point `B_R = B_Z = 0`, each step capped at `cap`. `failure` is `nothing` once a step passes
`|δR|, |δZ| ≤ AXIS_STEP_RTOL × R`, else why the iteration stopped. A singular Jacobian stops it, where the Fortran divides
by the determinant unguarded.
"""
function _axis_newton(rp::DirectRunInput, bfield::DirectBField, sq_in_deriv, r::Float64, z::Float64, cap::Float64)
    for _ in 1:AXIS_NEWTON_ITERATIONS
        direct_get_bfield!(bfield, r, z, rp.psi_in, rp.sq_in, sq_in_deriv, rp.psio; derivs=2, need_profiles=false)
        det = _axis_jacobian_det(bfield)
        abs(det) < AXIS_SINGULAR_DET && return r, z, "stopped on a singular Jacobian, |det ∂(B_R,B_Z)/∂(R,Z)| < $AXIS_SINGULAR_DET"
        # Δx = -J⁻¹ F
        δr = (bfield.brz * bfield.bz - bfield.bzz * bfield.br) / det
        δz = (bfield.bzr * bfield.br - bfield.brr * bfield.bz) / det
        step = hypot(δr, δz)
        step > cap && ((δr, δz) = (δr * cap / step, δz * cap / step))
        r += δr
        z += δz
        abs(δr) <= AXIS_STEP_RTOL * abs(r) && abs(δz) <= AXIS_STEP_RTOL * abs(r) && return r, z, nothing
    end
    return r, z, "stopped without convergence in $AXIS_NEWTON_ITERATIONS iterations"
end

"""
    _axis_bisection_seed(rp, bfield, sq_in_deriv, r, z, halfwidth; passes) -> (r, z, failure)

Seed for the Newton restart: alternate 1-D bisections on `B_Z` along `R` and on `B_R` along `Z`, each bracketed by doubling
`halfwidth` up to the grid edges. The sweep is a nonlinear Gauss–Seidel iteration that contracts by ψ_RZ²/(ψ_RR ψ_ZZ) per
pass, so stopping once a pass moves the point by less than `AXIS_SEED_CELL_TOL` cells leaves it within about a cell of the
axis for contractions up to 0.9. `failure` names a missing sign change or a sweep that did not settle in `passes` passes.
"""
function _axis_bisection_seed(rp::DirectRunInput, bfield::DirectBField, sq_in_deriv, r::Float64, z::Float64, halfwidth::Float64;
    passes::Int=AXIS_SEED_PASSES)
    _bz(rr, zz) = (direct_get_bfield!(bfield, rr, zz, rp.psi_in, rp.sq_in, sq_in_deriv, rp.psio; derivs=1, need_profiles=false); bfield.bz)
    _br(rr, zz) = (direct_get_bfield!(bfield, rr, zz, rp.psi_in, rp.sq_in, sq_in_deriv, rp.psio; derivs=1, need_profiles=false); bfield.br)
    hr = (rp.rmax - rp.rmin) / (length(rp.psi_in_xs) - 1)
    hz = (rp.zmax - rp.zmin) / (length(rp.psi_in_ys) - 1)
    # Nearest sign change of f around x, bisected to a hundredth of a cell h; `nothing` if the whole grid line has none.
    function _bracketed_root(f, x, xmin, xmax, h)
        hw = halfwidth
        while true
            lo, hi = max(x - hw, xmin), min(x + hw, xmax)
            sign(f(lo)) * sign(f(hi)) <= 0 && return find_zero(f, (lo, hi), Roots.Bisection(); xatol=0.01 * h)
            (lo == xmin && hi == xmax) && return nothing
            hw *= 2
        end
    end
    for _ in 1:passes
        r_new = _bracketed_root(rr -> _bz(rr, z), r, rp.rmin, rp.rmax, hr)
        r_new === nothing && return r, z, "B_z has no sign change along Z = $z"
        z_new = _bracketed_root(zz -> _br(r_new, zz), z, rp.zmin, rp.zmax, hz)
        z_new === nothing && return r, z, "B_r has no sign change along R = $r_new"
        moved = max(abs(r_new - r) / hr, abs(z_new - z) / hz)
        r, z = r_new, z_new
        moved < AXIS_SEED_CELL_TOL && return r, z, nothing
    end
    return r, z, "the bisection sweep did not settle in $passes passes"
end

"""
    _axis_failure(rp, bfield, sq_in_deriv, r, z; bound_residual) -> failure

Why `(r, z)` is not an acceptable magnetic axis, or `nothing`. It must lie on the ψ grid (a root off it is an artifact of
spline extrapolation), be an O-point (`det ∂(B_R,B_Z)/∂(R,Z) = det(Hess ψ)/R² > 0`; an X-point has `det < 0`) that is a
maximum of ψ (`ψ_RR < 0` and `ψ > 0`), and carry ψ within `AXIS_PSI_RATIO` of ψ₀, which rejects a secondary maximum
elsewhere in the grid. With `bound_residual`, `|B_p| ≤ AXIS_RESIDUAL_RTOL × B_scale` must hold as well.
"""
function _axis_failure(rp::DirectRunInput, bfield::DirectBField, sq_in_deriv, r::Float64, z::Float64; bound_residual::Bool)
    (rp.rmin <= r <= rp.rmax && rp.zmin <= z <= rp.zmax) ||
        return "converged at (R, Z) = ($r, $z), outside the ψ grid R ∈ [$(rp.rmin), $(rp.rmax)], Z ∈ [$(rp.zmin), $(rp.zmax)]"
    direct_get_bfield!(bfield, r, z, rp.psi_in, rp.sq_in, sq_in_deriv, rp.psio; derivs=2, need_profiles=false)
    det = _axis_jacobian_det(bfield)
    residual = hypot(bfield.br, bfield.bz)
    det > 0 || return "converged at (R, Z) = ($r, $z), which is not an O-point (det ∂(B_R,B_Z)/∂(R,Z) = $det ≤ 0, |B_p| = $residual T)"
    (bfield.psirr < 0 && bfield.psi > 0) ||
        return "converged at (R, Z) = ($r, $z), an O-point that is not the maximum of ψ (ψ = $(bfield.psi), ψ_RR = $(bfield.psirr))"
    lo, hi = AXIS_PSI_RATIO
    lo < bfield.psi / rp.psio < hi ||
        return "converged at (R, Z) = ($r, $z), a maximum of ψ that is not the main axis (ψ/ψ₀ = $(bfield.psi / rp.psio), outside ($lo, $hi))"
    if bound_residual
        bound = AXIS_RESIDUAL_RTOL * _axis_field_scale(rp, r)
        residual <= bound || return "converged at (R, Z) = ($r, $z) with |B_p| = $residual T, above $AXIS_RESIDUAL_RTOL × B_scale = $bound T"
    end
    return nothing
end

# Field diagnostics at an accepted axis, for the restart warning.
function _axis_diagnostics(rp::DirectRunInput, bfield::DirectBField, sq_in_deriv, r::Float64, z::Float64)
    direct_get_bfield!(bfield, r, z, rp.psi_in, rp.sq_in, sq_in_deriv, rp.psio; derivs=2, need_profiles=false)
    residual = hypot(bfield.br, bfield.bz)
    return "at (R, Z) = ($r, $z) with |B_p| = $residual T ($(residual / _axis_field_scale(rp, r)) × B_scale) and " *
           "det ∂(B_R,B_Z)/∂(R,Z) = $(_axis_jacobian_det(bfield)) T²/m²"
end

"""
    _find_magnetic_axis(rp, bfield, sq_in_deriv, r0, z0, march_step) -> (r, z)

The magnetic axis, by the first attempt whose Newton result passes `_axis_failure`: plain Newton from the midplane guess
`(r0, z0)`, accepted on the step test alone, then Newton restarted from
a bisection seed with steps capped at one march step and the residual bound added. A restart warns with the field at the
axis; two failures error.
"""
function _find_magnetic_axis(rp::DirectRunInput, bfield::DirectBField, sq_in_deriv, r0::Float64, z0::Float64, march_step::Float64)
    restart_cap = march_step    # Newton step cap on the restart path
    seed_halfwidth = march_step # initial bracket half-width of the bisection seed
    attempts = (
        (label="Newton from the midplane guess", seed=() -> (r0, z0, nothing), cap=Inf, bound_residual=false),
        (label="Newton restarted from a first-derivative bisection seed",
            seed=() -> _axis_bisection_seed(rp, bfield, sq_in_deriv, r0, z0, seed_halfwidth), cap=restart_cap, bound_residual=true)
    )
    failures = String[]
    for a in attempts
        rs, zs, why = a.seed()
        if why !== nothing
            push!(failures, "$(a.label): the seed failed, $why")
            continue
        end
        r, z, why = _axis_newton(rp, bfield, sq_in_deriv, rs, zs, a.cap)
        why === nothing && (why = _axis_failure(rp, bfield, sq_in_deriv, r, z; bound_residual=a.bound_residual))
        if why === nothing
            isempty(failures) || @warn "$(join(failures, "; ")); magnetic axis found by $(a.label) " *
                  "$(_axis_diagnostics(rp, bfield, sq_in_deriv, r, z)). Check ψ near the axis in the equilibrium file."
            return r, z
        end
        push!(failures, "$(a.label) $why")
    end
    error("Failed to find magnetic axis: $(join(failures, "; ")).")
end

"""
    _separatrix_crossing(rp, bfield, sq_in_deriv, ro, zo, r_edge, label) -> r

Midplane separatrix crossing on the `r_edge` side of the axis: unbracketed Newton `δR = −ψ/ψ_R` toward ψ = 0 of the
renormalized spline, as in the Fortran, so that it extrapolates past the grid edge for limited equilibria whose box hugs
the LCFS. Each failed attempt moves the initial guess, a blend of `r_edge` and the axis, inward.
"""
function _separatrix_crossing(rp::DirectRunInput, bfield::DirectBField, sq_in_deriv, ro::Float64, zo::Float64, r_edge::Float64, label::String)
    for restart in 0:5
        r = ((3 - 0.5 * restart) * r_edge + ro) / (4 - 0.5 * restart)
        for _ in 1:SEPARATRIX_STEPS
            direct_get_bfield!(bfield, r, zo, rp.psi_in, rp.sq_in, sq_in_deriv, rp.psio; derivs=1, need_profiles=false)
            dr = -bfield.psi / bfield.psir
            r += dr
            if abs(dr) <= AXIS_STEP_RTOL * abs(r)
                @info "$label separatrix found at R = $(@sprintf("%.3f", r))"
                return r
            end
        end
    end
    error("Took too many steps to find $label separatrix.")
end

"""
    direct_position!(raw_profile)

Finds the magnetic axis (O-point, see `_find_magnetic_axis`) and the inboard and outboard separatrix crossings on its
midplane, and replaces the `ψ(R, Z)` spline in `raw_profile` by one renormalized so that ψ at the axis equals ψ₀.
A g-file whose header signs disagree with its ψ grid errors here.

## Returns

  - `ro`, `zo`: magnetic axis coordinates, in m
  - `rs1`, `rs2`: R of the inboard and outboard separatrix crossings, in m
"""
function direct_position!(raw_profile::DirectRunInput)
    bfield = DirectBField()
    sq_in_deriv = deriv1(raw_profile.sq_in)

    r0, z0, march_step = _midplane_axis_guess(raw_profile, bfield, sq_in_deriv)
    ro, zo = _find_magnetic_axis(raw_profile, bfield, sq_in_deriv, r0, z0, march_step)
    @info "Magnetic axis found at R = $(@sprintf("%.3f", ro)), Z = $(@sprintf("%.3f", zo))"

    # Renormalize psi based on the value at the magnetic axis
    direct_get_bfield!(bfield, ro, zo, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio; derivs=0, need_profiles=false)
    x_coords = raw_profile.psi_in_xs
    y_coords = raw_profile.psi_in_ys
    # partials[1, :, :] holds the nodal ψ values
    new_psi_fs = raw_profile.psi_in.nodal_derivs.partials[1, :, :] .* raw_profile.psio / bfield.psi
    raw_profile.psi_in = cubic_interp((x_coords, y_coords), new_psi_fs; extrap=ExtendExtrap())

    rs1 = _separatrix_crossing(raw_profile, bfield, sq_in_deriv, ro, zo, raw_profile.rmin, "inboard")
    rs2 = _separatrix_crossing(raw_profile, bfield, sq_in_deriv, ro, zo, raw_profile.rmax, "outboard")

    return ro, zo, rs1, rs2
end

"""
    sfl_sample_time(sol, ts, sfl, sfl_index, x) -> (t, lo)

Solver time `t` at which the normalised straight-fieldline angle reaches `x` ∈ [0, 1], and the index
`lo` of the saved step that starts its bracket. `sfl` is the SFL integral ∫jac·dl/Bp at the saved
times `ts`; it is monotone, so it brackets the root to one step, and Brent finishes on component
`sfl_index` of the dense solution.
"""
function sfl_sample_time(sol, ts::Vector{Float64}, sfl::AbstractVector{Float64}, sfl_index::Int, x::Float64,
    u_tmp::Union{Nothing,Vector{Float64}}=nothing)
    n = length(ts)
    x <= 0 && return ts[1], 1
    x >= 1 && return ts[n], n - 1
    target = x * sfl[n]
    hi = clamp(searchsortedfirst(sfl, target), 2, n)
    lo = hi - 1
    flo, fhi = sfl[lo] - target, sfl[hi] - target
    flo == 0 && return ts[lo], lo
    fhi == 0 && return ts[hi], lo
    flo < 0 < fhi || error("sfl_sample_time: SFL integral is not monotone across a solver step (x = $x)")
    if u_tmp === nothing
        return find_zero(t -> sol(t)[sfl_index] - target, (ts[lo], ts[hi]), Roots.Brent()), lo
    else
        return find_zero(t -> (sol(u_tmp, t); u_tmp[sfl_index] - target), (ts[lo], ts[hi]), Roots.Brent()), lo
    end
end

"""
    sample_trace_at_sfl_angles(sol, y_out, sfl_index, theta_nodes, state_row) -> Matrix{Float64}

Sample a traced flux surface at the straight-fieldline angles `theta_nodes` (0 to 1). Row `i` is
`state_row(sol(t), t, lo)` at the time `t` where the normalised SFL angle reaches `theta_nodes[i]`
(see `sfl_sample_time`), in the 5-column `y_out` layout. The last row is the saved closed endpoint,
so the surface totals `y_out[end, :]` are exact. Every surface sharing the same abscissae keeps the
resample error from varying between neighbouring surfaces. Every field-line tracer must return its
surface through this function.
"""
function sample_trace_at_sfl_angles(sol, y_out::Matrix{Float64}, sfl_index::Int, theta_nodes, state_row::F) where {F}
    # Out-of-place solvers expose SVector states; only in-place solvers need a state buffer.
    u_tmp = sol.u[1] isa SVector ? nothing : Vector{Float64}(undef, length(sol.u[1]))
    return _sample_trace_at_sfl_angles!(sol, y_out, size(y_out, 1), sfl_index, theta_nodes, state_row, u_tmp, nothing)
end

# Shared implementation; `u_tmp === nothing` uses the SVector dense solution, otherwise the caller's buffer is reused.
# `samples` may be a reusable buffer; the `y_out` buffer has capacity >= `n` and valid rows `1:n`.
function _sample_trace_at_sfl_angles!(sol, y_out::Matrix{Float64}, n::Int, sfl_index::Int, theta_nodes, state_row::F,
    u_tmp::Union{Nothing,Vector{Float64}}, samples::Union{Nothing,Matrix{Float64}}) where {F}
    samples === nothing && (samples = Matrix{Float64}(undef, length(theta_nodes), 5))
    if u_tmp === nothing
        _sample_trace_sv!(sol, y_out, n, sfl_index, theta_nodes, state_row, samples)
    else
        _sample_trace_vec!(sol, y_out, n, sfl_index, theta_nodes, state_row, u_tmp, samples)
    end
    return samples
end

function _sample_trace_sv!(sol, y_out::Matrix{Float64}, n::Int, sfl_index::Int, theta_nodes, state_row::F,
    samples::Matrix{Float64}) where {F}
    ts = sol.t::Vector{Float64}
    sfl = @view y_out[1:n, 5]
    for i in 1:(length(theta_nodes)-1)
        t, lo = sfl_sample_time(sol, ts, sfl, sfl_index, Float64(theta_nodes[i]))
        u = sol(t)
        samples[i, 1], samples[i, 2], samples[i, 3], samples[i, 4], samples[i, 5] =
            state_row(u, t, lo)
    end
    samples[end, :] .= @view y_out[n, :]
    return samples
end

function _sample_trace_vec!(sol, y_out::Matrix{Float64}, n::Int, sfl_index::Int, theta_nodes, state_row::F,
    u_tmp::Vector{Float64}, samples::Matrix{Float64}) where {F}
    ts = sol.t::Vector{Float64}
    sfl = @view y_out[1:n, 5]
    for i in 1:(length(theta_nodes)-1)
        t, lo = sfl_sample_time(sol, ts, sfl, sfl_index, Float64(theta_nodes[i]), u_tmp)
        sol(u_tmp, t)
        samples[i, 1], samples[i, 2], samples[i, 3], samples[i, 4], samples[i, 5] =
            state_row(u_tmp, t, lo)
    end
    samples[end, :] .= @view y_out[n, :]
    return samples
end

"""
    _direct_start_point!(bfield, sq_in_deriv, psifac, raw_profile, ro, zo, rs2) -> (r, z)

Refine the outboard-midplane start of the surface `psifac` onto ψ = ψ₀, filling `bfield` with the field and
its first two derivatives there.
"""
function _direct_start_point!(bfield::DirectBField, sq_in_deriv, psifac::Float64, raw_profile::DirectRunInput,
    ro::Float64, zo::Float64, rs2::Float64)
    psi0_guess = raw_profile.psio * (1.0 - psifac)
    r = ro + sqrt(psifac) * (rs2 - ro)
    z = zo

    # Refine starting R: find r where ψ(r, zo) = ψ₀. The df closure reads bfield.psir
    # which is populated by the preceding f call — Newton guarantees f is evaluated first.
    r = find_zero(
        (r -> (direct_get_bfield!(bfield, r, z, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio; derivs=1, need_profiles=false); bfield.psi - psi0_guess),
            _ -> bfield.psir),
        r, Roots.Newton()
    )

    direct_get_bfield!(bfield, r, z, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio; derivs=2)
    return r, z
end

# Verner 9(8) Runge-Kutta tableau and order-9 lazy dense interpolant (Verner 2010),
# matching OrdinaryDiffEqVerner.Vern9() Float64 coefficients bit-for-bit.
const _VERN9_C = (
    0.03462, 0.09702435063878045, 0.14553652595817068, 0.561, 0.22900791159048503, 0.544992088409515, 0.645,
    0.48375, 0.06757, 0.25, 0.6590650618730999, 0.8206, 0.9012
)
const _VERN9_B = (
    0.014611976858423152, -0.3915211862331339, 0.23109325002895065, 0.12747667699928525, 0.2246434176204158,
    0.5684352689748513, 0.058258715572158275, 0.13643174034822156, 0.030570139830827976
)
const _VERN9_BTILDE = (
    -0.005357988290444578, -2.583020491182464, 0.14252253154686625, 0.013420653512688676, -0.02867296291409493,
    2.624999655215792, -0.2825509643291537, 0.13643174034822156, 0.030570139830827976, -0.04834231373823958
)
const _VERN9_A0201 = 0.03462
const _VERN9_A03 = (-0.03893354388572875, 0.13595789452450918)
const _VERN9_A04 = (0.03638413148954267, 0.10915239446862801)
const _VERN9_A05 = (2.0257639143939694, -7.638023836496291, 6.173259922102322)
const _VERN9_A06 = (0.05112275589406061, 0.17708237945550218, 0.0008027762409222536)
const _VERN9_A07 = (0.13160063579752163, -0.2957276252669636, 0.08781378035642955, 0.6213052975225274)
const _VERN9_A08 = (0.07166666666666667, 0.33055335789153195, 0.2427799754418014)
const _VERN9_A09 = (0.071806640625, 0.3294380283228177, 0.1165190029271823, -0.034013671875)
const _VERN9_A10 = (0.04836757646340646, 0.03928989925676164, 0.10547409458903446, -0.021438652846483126, -0.10412291746271944)
const _VERN9_A11 = (-0.026645614872014785, 0.03333333333333333, -0.1631072244872467, 0.03396081684127761, 0.1572319413814626, 0.21522674780318796)
const _VERN9_A12 = (
    0.03689009248708622, -0.1465181576725543, 0.2242577768172024, 0.02294405717066073, -0.0035850052905728597,
    0.08669223316444385, 0.43838406519683376
)
const _VERN9_A13 = (
    -0.4866012215113341, -6.304602650282853, -0.2812456182894729, -2.679019236219849, 0.5188156639241577,
    1.3653531876033418, 5.8850910885039465, 2.8028087862720628
)
const _VERN9_A14 = (
    0.4185367457753472, 6.724547581906459, -0.42544428016461133, 3.3432791530012653, 0.6170816631175374,
    -0.9299661239399329, -6.099948804751011, -3.002206187889399, 0.2553202529443446
)
const _VERN9_A15 = (
    -0.7793740861228848, -13.937342538107776, 1.2520488533793563, -14.691500408016868, -0.494705058533141,
    2.2429749091462368, 13.367893803828643, 14.396650486650687, -0.79758133317768, 0.4409353709534278
)
const _VERN9_A16 = (
    2.0580513374668867, 22.357937727968032, 0.9094981099755646, 35.89110098240264, -3.442515027624454,
    -4.865481358036369, -18.909803813543427, -34.26354448030452, 1.2647565216956427
)
const _VERN9_C_EXTRA = (
    1.0, 0.7404185470631561, 0.888, 0.696, 0.487,
    0.025, 0.15, 0.32, 0.78, 0.96
)
const _VERN9_A17 = (
    0.014611976858423152, -0.3915211862331339, 0.23109325002895065, 0.12747667699928525, 0.2246434176204158,
    0.5684352689748513, 0.058258715572158275, 0.13643174034822156, 0.030570139830827976
)
const _VERN9_A18 = (
    0.015499736681895594, 0.3355153219059635, 0.20036139441918607, 0.12520606592835493, 0.22986763931842066,
    -0.20202506534761813, 0.05917103230665457, -0.026518347830476387, -0.023840946021309713, 0.027181715702085017
)
const _VERN9_A19 = (
    0.013024539431143383, -0.7452850902413112, 0.2643867896429301, 0.1313961758372754, 0.21672538151229273,
    0.8734117564076053, 0.011859056439357767, 0.05876002941689551, 0.003266518630202088, -0.00895930864841793,
    0.06941415157202692
)
const _VERN9_A20 = (
    0.013970899969259426, -0.46657653359576745, 0.24163727872162571, 0.12903633413456747, 0.22167006717351054,
    0.6257275123364645, 0.04355312415679284, 0.10119624916672908, 0.01808582254679721, -0.020798755876891697,
    -0.09022232517086219, -0.12127967356222542
)
const _VERN9_A21 = (
    0.016046388883181127, 0.09517712399458336, 0.13591872646553177, 0.1237765280959854, 0.2335656264102966,
    -0.09051508172625873, -0.02537574270006131, -0.13596316968871622, -0.04679214284145113, 0.05177958859391748,
    0.09672595677476774, 0.14773126903407427, -0.11507507129585039
)
const _VERN9_A22 = (
    0.018029186238936207, 0.06983601042028874, -0.025412476607916634, 0.008487827035463275, -0.002427525516089802,
    -0.10478397528938199, -0.014731477952480419, -0.03916338390816177, -0.010056573432939595, 0.011025103922048344,
    0.005092830749095398, 0.04759715599420645, 0.03386307003288383, 0.02764422831404798
)
const _VERN9_A23 = (
    0.01677431640522778, 0.6220437408820475, -0.2060859809768842, 0.11563949897660589, 0.026641017933783588,
    -0.937681079341877, -0.13678064667021603, -0.3678480995268297, -0.09547871314402478, 0.10134920184223697,
    -0.08911323084568594, 0.46641409889747604, 0.450273629235458, 0.18385224633268188
)
const _VERN9_A24 = (
    0.010711497314914442, -0.07094336118221108, 0.10021649003400916, 0.13834539804680251, 0.17963306335781634,
    0.09048246545576182, -0.005460662294523339, -0.030004579051196197, -0.011451920269627991, 0.010033946861093851,
    -0.09506485282809046, 0.04853358804093592, 0.08013325919783924, -0.1251643326835242
)
const _VERN9_A25 = (
    0.014101720888692213, -0.3713379753704491, 0.22312655481171803, 0.12870053459181202, 0.22246006596754947,
    0.5382853042550702, 0.05417202616988763, 0.1256968791308744, 0.027844927890020542, -0.0307740924620506,
    0.008569805293689777, -0.15351746905870445, -0.021799570305481963, 0.014471288197371868
)
const _VERN9_A26 = (
    0.014246004117356466, -0.3767107393295407, 0.22523997807304214, 0.128360307629253, 0.22302387052616926,
    0.5463127827750747, 0.0552619079137578, 0.12856135087499826, 0.028572506812964065, -0.02398761886357109,
    0.055562244589105095, -0.017406756507628386, -0.03815462365996979, 0.011118785048989178
)
const _VERN9_R011 = 1.0
# Columns correspond to dense stages (1, 8..15, 17..26); rows are polynomial powers theta^2..theta^9.
const _VERN9_R =
    let cols = (
            (-28.330488700617398, 257.6535452078578, -1152.1544557434572, 2909.390878345409,
                -4355.005172868188, 3834.083497036262, -1835.419052683407, 368.7958613829998),
            (2.649656243770091, -96.30312807816006, 869.3095462492796, -3395.688567551074,
                6796.933987158715, -7340.848417712072, 4082.8488969923656, -919.2934944890586),
            (-1.5639451819287329, 56.8423973927286, -513.1052300304285, 2004.2867021103232,
                -4011.8533059139295, 4332.895839278586, -2409.8793479371448, 542.6079835318221),
            (-0.8627103334967224, 31.355653751851733, -283.0413682227354, 1105.613463426007,
                -2213.0362006784526, 2390.1310977541207, -1329.3482661468738, 299.31580712657853),
            (-1.5202953379012147, 55.25592121120227, -498.7844190970741, 1948.346888525776,
                -3899.8821364075516, 4211.964345158858, -2342.619408856117, 527.4637482204279),
            (-3.8469388441255234, 139.81898409868404, -1262.1186876216004, 4930.075848057311,
                -9868.21948606954, 10657.908924348867, -5927.738759872814, 1334.688551172191),
            (-0.39427130612001415, 14.329994760676497, -129.35406659945582, 505.28160770025175,
                -1011.3900801394333, 1092.3250517818917, -607.531701930281, 136.79172444804232),
            (-0.9233145622082102, 33.55834582309799, -302.9246397549736, 1183.2813069678675,
                -2368.4989867901113, 2558.034559755808, -1422.7331755778803, 320.3423358787482),
            (-0.20688628029300538, 7.519388975651663, -67.87605708082904, 265.136799698415,
                -530.7074807559026, 573.176549564149, -318.7905688834869, 71.77882490212657),
            (-0.44724419067440996, 16.44684676010504, -154.40861059212955, 641.8986298540249,
                -1391.9392256879823, 1643.890568302952, -1004.0652972233179, 248.6243327770223),
            (-0.1507876007899798, 5.527328824824632, -51.33833743084619, 209.60220027032804,
                -442.7692650421826, 505.0579312588053, -295.63364106156195, 69.70457078142275),
            (-0.6413652207435296, 23.510132486246846, -218.36426832469724, 891.5292818535365,
                -1883.290177206008, 2148.2309544883997, -1257.4584015217124, 296.4838434449778),
            (1.8107293134448457, -66.37479657295337, 616.4952025401107, -2517.0030307773227,
                5316.984175781034, -6064.976140789574, 3550.1095388883914, -837.0456783831302),
            (0.05176008760353718, -1.8973378625803488, 17.622648207936294, -71.94907400242467,
                151.9871383765666, -173.36864987478606, 101.4806461521468, -23.927131084462175),
            (31.321782556688, -355.6570858339106, 1752.6852824895159, -4708.092293138363,
                7370.900776193489, -6716.504964764566, 3303.940398161186, -678.5938956640391),
            (-2.7196073341859246, 86.64045615858264, -454.1926030939031, 1014.7492211005434,
                -1133.583456714544, 610.4671827718666, -109.02334994495438, -12.337842943405471),
            (3.1772148014329233, -113.8098697715143, 978.0935981825675, -3575.1293776236703,
                6764.3615198384505, -6987.161043852012, 3751.9057627895713, -821.4378043648254),
            (0.877284308346553, -31.51810423988375, 273.1229151353221, -993.2198643101782,
                1787.888078312664, -1677.394835799641, 781.3579535062688, -141.11342691289855),
            (1.7194275817987157, -62.89867309250732, 580.333550787398, -2348.110620506761,
                4921.119298612906, -5597.912448707917, 3288.5977751496216, -782.8483098245397)
        )
        M = Matrix{Float64}(undef, 8, 19)
        for j in 1:19, i in 1:8
            M[i, j] = cols[j][i]
        end
        M
    end

# PI controller defaults matching OrdinaryDiffEqCore.PIController for order-9 Vern9.
const _VERN9_BETA1 = 7.0 / 90.0
const _VERN9_BETA2 = 2.0 / 45.0
const _VERN9_GAMMA = 0.9
const _VERN9_INV_QMIN = 5.0
const _VERN9_INV_QMAX = 0.1
const _VERN9_INV_QMAX_FIRST = 1e-4
const _VERN9_QOLDINIT = 1e-4
const _VERN9_MAXITERS = 1_000_000

# FastPower 1.5.1 `fastlog2`/`fastpower` equivalents matching OrdinaryDiffEqCore.PIController.
# Keep `GUARD_SUBNORMAL=Val(false)` to mirror FastPower's exact Float32-subnormal path.
@inline _direct_fastlog2(x::Float32, fma_mode::Val)::Float32 = Utilities._fastlog2(x, fma_mode)
@inline _direct_fastlog2(x::Float32)::Float32 =
    _vern9_step_t_fma() ? Utilities._fastlog2(x, Val(true)) : Utilities._fastlog2(x, Val(false))
@inline _direct_fastpower(x::Float64, y::Float64, fma_mode::Val)::Float64 =
    Utilities._fastpower(x, y, fma_mode, Val(false))
@inline _direct_fastpower(x::Float64, y::Float64)::Float64 =
    _vern9_step_t_fma() ? Utilities._fastpower(x, y, Val(true), Val(false)) : Utilities._fastpower(x, y, Val(false), Val(false))

@inline function _sv4_fma(a::Float64, k::SVector{4,Float64}, acc::SVector{4,Float64})::SVector{4,Float64}
    return SVector{4,Float64}(
        fma(a, k[1], acc[1]),
        fma(a, k[2], acc[2]),
        fma(a, k[3], acc[3]),
        fma(a, k[4], acc[4])
    )
end

@inline _sv4_acc(::Val{0}, a::Float64, k::SVector{4,Float64}, acc::SVector{4,Float64})::SVector{4,Float64} =
    a * k + acc
@inline _sv4_acc(::Val, a::Float64, k::SVector{4,Float64}, acc::SVector{4,Float64})::SVector{4,Float64} =
    _sv4_fma(a, k, acc)

@inline _v9_scalar_muladd(::Val{0}, a::Float64, b::Float64, c::Float64)::Float64 = a * b + c
@inline _v9_scalar_muladd(::Val, a::Float64, b::Float64, c::Float64)::Float64 = fma(a, b, c)

@inline _v9_stage_time(::Val{false}, c::Float64, h::Float64, t::Float64)::Float64 = c * h + t
@inline _v9_stage_time(::Val{true}, c::Float64, h::Float64, t::Float64)::Float64 = fma(c, h, t)

@inline _v9_eest(::Val{0}, r1::Float64, r2::Float64, r3::Float64, r4::Float64)::Float64 =
    sqrt((((r1 * r1 + r2 * r2) + r3 * r3) + r4 * r4) * 0.25)
@inline _v9_eest(::Val, r1::Float64, r2::Float64, r3::Float64, r4::Float64)::Float64 =
    sqrt(fma(r4, r4, fma(r3, r3, fma(r2, r2, r1 * r1))) * 0.25)

# One-time runtime probe of the actually loaded `OrdinaryDiffEqVerner.Vern9()` (all four
# atomics reset to `-1` in `Equilibrium.__init__()`). Passing a GPEC-defined `_Vern9ProbeParams`
# triggers the same pkgimage-vs-JIT specialization boundary as `FieldLineDerivParams` across
# homogeneous native, `-Cgeneric`, and mixed `-Cgeneric`-pkgimage-on-native-host runs (e.g. Julia
# 1.11 JITs `FieldLineDerivParams` specializations while Julia 1.13 executes AOT `-Cgeneric`
# pkgimage code for both `perform_step!` and `_ode_addsteps!`). A single `step!` + dense query at
# non-zero `(t0, dt)` directly measures:
# 1. `_VERN9_STEP_T_FMA`: whether `perform_step!` / `PIController` contracts `t + c_i * dt`
# 2. `_VERN9_PAIR2_MODE`: `perform_step!` `@muladd @..` contraction order (`0`, `1`, `2`)
# 3. `_VERN9_EXTRA_T_FMA`: whether `_ode_addsteps!` contracts `t + c_i * dt`
# 4. `_VERN9_EXTRA_PAIR2_MODE`: `_ode_addsteps!` (`k17..k26`) contraction order (`0`, `1`, `2`)
const _VERN9_PROBE_T0 = 0.09941592653589794
const _VERN9_PROBE_DT = 0.140863689103465
const _VERN9_PROBE_U0 = (0.18, -0.28, 0.4, -0.32)
const _VERN9_PAIR2_MODE = Threads.Atomic{Int8}(Int8(-1))
const _VERN9_STEP_T_FMA = Threads.Atomic{Int8}(Int8(-1))
const _VERN9_EXTRA_PAIR2_MODE = Threads.Atomic{Int8}(Int8(-1))
const _VERN9_EXTRA_T_FMA = Threads.Atomic{Int8}(Int8(-1))
const _VERN9_PROBE_LOCK = ReentrantLock()

struct _Vern9ProbeParams
    ts::Vector{Float64}
end

function _vern9_probe_rhs!(du::Vector{Float64}, u::Vector{Float64}, p::_Vern9ProbeParams, t::Float64)
    push!(p.ts, t)
    @inbounds begin
        du[1] = 1.0 + 0.3 * u[2] + 0.1 * t
        du[2] = -0.7 * u[1] + 0.2 * u[3] + 0.05 * t
        du[3] = 0.5 * u[4] - 0.2 * u[2]
        du[4] = -0.4 * u[3] + 0.6 * u[1]
    end
    return nothing
end

@inline function _vern9_probe_rhs_sv(u::SVector{4,Float64}, ::Nothing, t::Float64)::SVector{4,Float64}
    return SVector{4,Float64}(
        1.0 + 0.3 * u[2] + 0.1 * t,
        -0.7 * u[1] + 0.2 * u[3] + 0.05 * t,
        0.5 * u[4] - 0.2 * u[2],
        -0.4 * u[3] + 0.6 * u[1]
    )
end

@inline function _vern9_best_mode(d0::Float64, d1::Float64, d2::Float64)::Int8
    return (d0 <= d1 && d0 <= d2) ? Int8(0) :
           (d1 <= d2) ? Int8(1) : Int8(2)
end

function _vern9_probe_extra_diff(
    u0::SVector{4,Float64}, t0::Float64, h::Float64,
    k1::SVector{4,Float64}, k8::SVector{4,Float64}, k9::SVector{4,Float64}, k10::SVector{4,Float64},
    k11::SVector{4,Float64}, k12::SVector{4,Float64}, k13::SVector{4,Float64}, k14::SVector{4,Float64},
    k15::SVector{4,Float64}, k_ref::Vector{Vector{Float64}},
    extra_mode::Val{M}, extra_t_fma::Val{TF}
)::Float64 where {M,TF}
    ks = _vern9_compute_extra(
        _vern9_probe_rhs_sv, u0, t0, h, nothing,
        k1, k8, k9, k10, k11, k12, k13, k14, k15, extra_mode, extra_t_fma
    )
    d = 0.0
    @inbounds for j in 1:10
        kj = ks[j]
        rj = k_ref[10+j]
        for c in 1:4
            d = max(d, abs(kj[c] - rj[c]))
        end
    end
    return d
end

@noinline function _detect_vern9_modes!()::Nothing
    lock(_VERN9_PROBE_LOCK)
    try
        _VERN9_EXTRA_T_FMA[] >= Int8(0) && return nothing
        t0 = _VERN9_PROBE_T0
        h = _VERN9_PROBE_DT
        c2 = _VERN9_C[2]
        c18 = _VERN9_C_EXTRA[2]
        u0 = Float64[_VERN9_PROBE_U0[1], _VERN9_PROBE_U0[2], _VERN9_PROBE_U0[3], _VERN9_PROBE_U0[4]]
        ts_seen = Float64[]
        integ = init(
            ODEProblem(_vern9_probe_rhs!, copy(u0), (t0, t0 + 1.0), _Vern9ProbeParams(ts_seen)),
            Vern9();
            adaptive=true, reltol=1e-7, abstol=1e-10, dt=h, dense=true
        )
        OrdinaryDiffEqVerner.step!(integ)
        step_t_fma = ts_seen[3] === fma(c2, h, t0)
        n_step = length(ts_seen)
        _ = integ(t0 + 0.37 * h)
        extra_t_fma = ts_seen[n_step+2] === fma(c18, h, t0)

        ut_ref = integ.cache.utilde
        u0s = SVector{4,Float64}(_VERN9_PROBE_U0[1], _VERN9_PROBE_U0[2], _VERN9_PROBE_U0[3], _VERN9_PROBE_U0[4])
        k1s = _vern9_probe_rhs_sv(u0s, nothing, t0)
        s0 = _direct_vern9_step_stages(_vern9_probe_rhs_sv, u0s, t0, h, nothing, k1s, Val(0), Val(step_t_fma))
        s1 = _direct_vern9_step_stages(_vern9_probe_rhs_sv, u0s, t0, h, nothing, k1s, Val(1), Val(step_t_fma))
        s2 = _direct_vern9_step_stages(_vern9_probe_rhs_sv, u0s, t0, h, nothing, k1s, Val(2), Val(step_t_fma))
        d0 = max(abs(s0[2][1] - ut_ref[1]), abs(s0[2][2] - ut_ref[2]), abs(s0[2][3] - ut_ref[3]), abs(s0[2][4] - ut_ref[4]))
        d1 = max(abs(s1[2][1] - ut_ref[1]), abs(s1[2][2] - ut_ref[2]), abs(s1[2][3] - ut_ref[3]), abs(s1[2][4] - ut_ref[4]))
        d2 = max(abs(s2[2][1] - ut_ref[1]), abs(s2[2][2] - ut_ref[2]), abs(s2[2][3] - ut_ref[3]), abs(s2[2][4] - ut_ref[4]))
        step_mode = _vern9_best_mode(d0, d1, d2)

        win = step_mode == Int8(0) ? s0 : step_mode == Int8(1) ? s1 : s2
        k8, k9, k10, k11, k12, k13, k14, k15 = win[3], win[4], win[5], win[6], win[7], win[8], win[9], win[10]
        k_ref = integ.k
        e0 = _vern9_probe_extra_diff(u0s, t0, h, k1s, k8, k9, k10, k11, k12, k13, k14, k15, k_ref, Val(0), Val(extra_t_fma))
        e1 = _vern9_probe_extra_diff(u0s, t0, h, k1s, k8, k9, k10, k11, k12, k13, k14, k15, k_ref, Val(1), Val(extra_t_fma))
        e2 = _vern9_probe_extra_diff(u0s, t0, h, k1s, k8, k9, k10, k11, k12, k13, k14, k15, k_ref, Val(2), Val(extra_t_fma))
        extra_mode = _vern9_best_mode(e0, e1, e2)

        _VERN9_PAIR2_MODE[] = step_mode
        _VERN9_STEP_T_FMA[] = step_t_fma ? Int8(1) : Int8(0)
        _VERN9_EXTRA_PAIR2_MODE[] = extra_mode
        _VERN9_EXTRA_T_FMA[] = extra_t_fma ? Int8(1) : Int8(0)
        return nothing
    finally
        unlock(_VERN9_PROBE_LOCK)
    end
end

@inline function _vern9_pair2_mode()::Int8
    m = _VERN9_PAIR2_MODE[]
    m >= Int8(0) && return m
    _detect_vern9_modes!()
    return _VERN9_PAIR2_MODE[]
end

@inline function _vern9_step_t_fma()::Bool
    m = _VERN9_STEP_T_FMA[]
    if m < Int8(0)
        _detect_vern9_modes!()
        m = _VERN9_STEP_T_FMA[]
    end
    return m == Int8(1)
end

@inline function _vern9_extra_pair2_mode()::Int8
    m = _VERN9_EXTRA_PAIR2_MODE[]
    m >= Int8(0) && return m
    _detect_vern9_modes!()
    return _VERN9_EXTRA_PAIR2_MODE[]
end

@inline function _vern9_extra_t_fma()::Bool
    m = _VERN9_EXTRA_T_FMA[]
    if m < Int8(0)
        _detect_vern9_modes!()
        m = _VERN9_EXTRA_T_FMA[]
    end
    return m == Int8(1)
end

@inline _sv4_pair2(::Val{1}, a1::Float64, k1::SVector{4,Float64}, a2::Float64, k2::SVector{4,Float64})::SVector{4,Float64} =
    _sv4_fma(a1, k1, a2 * k2)
@inline _sv4_pair2(::Val{2}, a1::Float64, k1::SVector{4,Float64}, a2::Float64, k2::SVector{4,Float64})::SVector{4,Float64} =
    _sv4_fma(a2, k2, a1 * k1)
@inline _sv4_pair2(::Val{0}, a1::Float64, k1::SVector{4,Float64}, a2::Float64, k2::SVector{4,Float64})::SVector{4,Float64} =
    a1 * k1 + a2 * k2

@inline _v9_fma_tail(::Val, acc::SVector{4,Float64}, ::Tuple{}, ::Tuple{}) = acc
@inline function _v9_fma_tail(
    pair_mode::Val{M},
    acc::SVector{4,Float64},
    a::Tuple{Float64,Vararg{Float64}},
    k::Tuple{SVector{4,Float64},Vararg{SVector{4,Float64}}}
) where {M}
    return _v9_fma_tail(pair_mode, _sv4_acc(pair_mode, a[1], k[1], acc), Base.tail(a), Base.tail(k))
end

# Exact left-to-right fold matching MuladdMacro.@muladd on Vern9 stage sums: the initial
# 2-term seed uses compile-time-specialized `_sv4_pair2(::Val{M}, ...)`, while every
# remaining term uses `_sv4_acc(::Val{M}, ...)` (`fma` on FMA targets, unfused on `Val(0)`).
@inline _v9_lincomb(::Val, a::Tuple{Float64}, k::Tuple{SVector{4,Float64}})::SVector{4,Float64} = a[1] * k[1]
@inline function _v9_lincomb(pair_mode::Val{M}, a::NTuple{N,Float64}, k::NTuple{N,SVector{4,Float64}})::SVector{4,Float64} where {M,N}
    return _v9_fma_tail(pair_mode, _sv4_pair2(pair_mode, a[1], k[1], a[2], k[2]), Base.tail(Base.tail(a)), Base.tail(Base.tail(k)))
end

@inline function _direct_vern9_step_stages(
    rhs::F,
    u::SVector{4,Float64}, t::Float64, h::Float64, p, k1::SVector{4,Float64},
    pair_mode::Val{M}, t_fma::Val{TF}
) where {F,M,TF}
    _, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13 = _VERN9_C
    a = h * _VERN9_A0201
    # Upstream computes `a = dt * a0201` (with `a0201 === c1`) before `@muladd t + c1 * dt`,
    # so LLVM CSEs `c1 * dt` with `a` and evaluates stage-2 time as `t + a` (unfused) across
    # LLVM 16/20, native, `-Cgeneric`, and mixed pkgimage runs; stages `k3..k14` have no
    # precomputed product and contract via `_v9_stage_time(t_fma, c_i, h, t)`. Stage vector
    # sums run through `FastBroadcast.@..` in the loaded pkgimage (`pair_mode`).
    k2 = rhs(_sv4_acc(pair_mode, a, k1, u), p, t + a)
    k3 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A03, (k1, k2)), u), p, _v9_stage_time(t_fma, c2, h, t))
    k4 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A04, (k1, k3)), u), p, _v9_stage_time(t_fma, c3, h, t))
    k5 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A05, (k1, k3, k4)), u), p, _v9_stage_time(t_fma, c4, h, t))
    k6 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A06, (k1, k4, k5)), u), p, _v9_stage_time(t_fma, c5, h, t))
    k7 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A07, (k1, k4, k5, k6)), u), p, _v9_stage_time(t_fma, c6, h, t))
    k8 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A08, (k1, k6, k7)), u), p, _v9_stage_time(t_fma, c7, h, t))
    k9 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A09, (k1, k6, k7, k8)), u), p, _v9_stage_time(t_fma, c8, h, t))
    k10 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A10, (k1, k6, k7, k8, k9)), u), p, _v9_stage_time(t_fma, c9, h, t))
    k11 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A11, (k1, k6, k7, k8, k9, k10)), u), p, _v9_stage_time(t_fma, c10, h, t))
    k12 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A12, (k1, k6, k7, k8, k9, k10, k11)), u), p, _v9_stage_time(t_fma, c11, h, t))
    k13 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A13, (k1, k6, k7, k8, k9, k10, k11, k12)), u), p, _v9_stage_time(t_fma, c12, h, t))
    k14 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A14, (k1, k6, k7, k8, k9, k10, k11, k12, k13)), u), p, _v9_stage_time(t_fma, c13, h, t))
    t_end = t + h
    k15 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A15, (k1, k6, k7, k8, k9, k10, k11, k12, k13, k14)), u), p, t_end)
    k16 = rhs(_sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_A16, (k1, k6, k7, k8, k9, k10, k11, k12, k13)), u), p, t_end)

    u_new = _sv4_acc(pair_mode, h, _v9_lincomb(pair_mode, _VERN9_B, (k1, k8, k9, k10, k11, k12, k13, k14, k15)), u)
    utilde = h * _v9_lincomb(pair_mode, _VERN9_BTILDE, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k16))
    return u_new, utilde, k8, k9, k10, k11, k12, k13, k14, k15
end

@inline function _direct_vern9_step_stages(
    rhs::F,
    u::SVector{4,Float64}, t::Float64, h::Float64, p, k1::SVector{4,Float64},
    pair_mode::Val{M}
) where {F,M}
    t_fma = pair_mode === Val(0) ? Val(false) : Val(true)
    return _direct_vern9_step_stages(rhs, u, t, h, p, k1, pair_mode, t_fma)
end

"""
    _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1[, pair_mode::Val[, t_fma::Val]]) -> (u_new, utilde)

Compute one proposed Verner-9(8) step (stages `k2..k16`, candidate state `u_new`, embedded
difference `utilde`) and store the dense stages `(k1, k8..k15)` for `step` in `k_main`.
"""
function _direct_vern9_step!(
    k_main::Array{Float64,3}, step::Int, rhs::F,
    u::SVector{4,Float64}, t::Float64, h::Float64, p, k1::SVector{4,Float64},
    pair_mode::Val{M}, t_fma::Val{TF}
) where {F,M,TF}
    u_new, utilde, k8, k9, k10, k11, k12, k13, k14, k15 = _direct_vern9_step_stages(rhs, u, t, h, p, k1, pair_mode, t_fma)
    _vern9_store_stage!(k_main, 1, step, k1)
    _vern9_store_stage!(k_main, 2, step, k8)
    _vern9_store_stage!(k_main, 3, step, k9)
    _vern9_store_stage!(k_main, 4, step, k10)
    _vern9_store_stage!(k_main, 5, step, k11)
    _vern9_store_stage!(k_main, 6, step, k12)
    _vern9_store_stage!(k_main, 7, step, k13)
    _vern9_store_stage!(k_main, 8, step, k14)
    _vern9_store_stage!(k_main, 9, step, k15)
    return u_new, utilde
end

function _direct_vern9_step!(
    k_main::Array{Float64,3}, step::Int, rhs::F,
    u::SVector{4,Float64}, t::Float64, h::Float64, p, k1::SVector{4,Float64},
    pair_mode::Val{M}
) where {F,M}
    t_fma = pair_mode === Val(0) ? Val(false) : Val(true)
    return _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1, pair_mode, t_fma)
end

function _direct_vern9_step!(
    k_main::Array{Float64,3}, step::Int, rhs::F,
    u::SVector{4,Float64}, t::Float64, h::Float64, p, k1::SVector{4,Float64}
) where {F}
    m = _vern9_pair2_mode()
    if _vern9_step_t_fma()
        if m == Int8(1)
            return _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1, Val(1), Val(true))
        elseif m == Int8(2)
            return _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1, Val(2), Val(true))
        else
            return _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1, Val(0), Val(true))
        end
    else
        if m == Int8(1)
            return _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1, Val(1), Val(false))
        elseif m == Int8(2)
            return _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1, Val(2), Val(false))
        else
            return _direct_vern9_step!(k_main, step, rhs, u, t, h, p, k1, Val(0), Val(false))
        end
    end
end

@inline function _v9_evalpoly8(x::Float64, c1::Float64, c2::Float64, c3::Float64, c4::Float64,
    c5::Float64, c6::Float64, c7::Float64, c8::Float64)::Float64
    return muladd(x, muladd(x, muladd(x, muladd(x, muladd(x, muladd(x, muladd(x, c8, c7), c6), c5), c4), c3), c2), c1)
end

@inline function _v9_evalpoly9(x::Float64, c1::Float64, c2::Float64, c3::Float64, c4::Float64,
    c5::Float64, c6::Float64, c7::Float64, c8::Float64, c9::Float64)::Float64
    return muladd(x, _v9_evalpoly8(x, c2, c3, c4, c5, c6, c7, c8, c9), c1)
end

# Verner-9's order-9 monomial dense basis has alternating coefficients up to ~15,000, creating a
# ~1e-12 Float64 Horner cancellation band near Θ = 1 where even 1-ULP shifts in Roots.Brent amplify
# through rzphi_jac / eqfun_metric1 / auto_psi_grid past 1e-10. Dispatch dense evaluation to
# OrdinaryDiffEqVerner._ode_interpolant! with per-worker buffers when its signature is present for
# bit-exact E2E parity, falling back to the self-contained muladd evaluator (_vern9_interp_*) otherwise.
const _VERN9_ODE_MOD = parentmodule(typeof(Vern9()))
const _VERN9_ODE_CACHE = let m = _VERN9_ODE_MOD
    if isdefined(m, :Vern9ConstantCache)
        T = getfield(m, :Vern9ConstantCache)
        hasmethod(T, Tuple{Val{true}}) ? T(Val(true)) : nothing
    else
        nothing
    end
end
const _VERN9_ODE_INTERP! = isdefined(_VERN9_ODE_MOD, :_ode_interpolant!) ?
                           getfield(_VERN9_ODE_MOD, :_ode_interpolant!) : nothing
const _VERN9_HAS_ODE_INTERP =
    _VERN9_ODE_CACHE !== nothing &&
    _VERN9_ODE_INTERP! !== nothing &&
    hasmethod(
        _VERN9_ODE_INTERP!,
        Tuple{Vector{Float64},Float64,Float64,Vector{Float64},Vector{Float64},
            Vector{Vector{Float64}},typeof(_VERN9_ODE_CACHE),Nothing,Type{Val{0}},Nothing}
    )

"""
    _DirectVern9OdeWorkspace{C}

Per-trace reusable 4-component stage/output buffers for zero-allocation calls to
`OrdinaryDiffEqVerner._ode_interpolant!`, owned exclusively by one `_DirectVern9Trace` (never
shared across workers or threads).

## Fields

  - `k_vec`: 20 preallocated 4-element stage vectors matching `Vern9Cache` slot layout (`1..9` main, `11..20` extra)
  - `y0`: 4-element step-start state buffer
  - `y1`: 4-element step-end state buffer
  - `out`: 4-element interpolation output buffer
  - `loaded_step`: step index currently loaded into `k_vec`/`y0`/`y1` (`0` when unpopulated)
  - `end_sfl_step`: step index whose `Θ = 1` component-4 endpoint is cached in `end_sfl_val` (`0` when unset)
  - `end_sfl_val`: cached component-4 dense value at `t = ts[end_sfl_step + 1]`
  - `ode_cache`: immutable `Vern9ConstantCache{Val{true}}` singleton (or `nothing` when fallback is active)
"""
mutable struct _DirectVern9OdeWorkspace{C}
    k_vec::Vector{Vector{Float64}}
    y0::Vector{Float64}
    y1::Vector{Float64}
    out::Vector{Float64}
    loaded_step::Int
    end_sfl_step::Int
    end_sfl_val::Float64
    ode_cache::C
end

function _DirectVern9OdeWorkspace()
    return _DirectVern9OdeWorkspace(
        [zeros(Float64, 4) for _ in 1:20],
        zeros(Float64, 4),
        zeros(Float64, 4),
        zeros(Float64, 4),
        0, 0, 0.0, _VERN9_ODE_CACHE
    )
end

"""
    _DirectVern9Trace

Reusable dense trajectory storage for the self-contained 4-component Verner-9(8) integrator.
Stores the 9 main dense stages `(k1, k8..k15)` per accepted step in a flat `(4, 9, cap)` array
that grows geometrically only when a surface exceeds current capacity, and computes the 10
lazy order-9 dense extra stages `(k17..k26)` on demand into a single `(4, 10)` buffer.

## Fields

  - `ts`: accepted step times `ts[1:(nsteps+1)]`
  - `sfl`: contiguous copy of component-4 SFL integral `u_saved[4, 1:(nsteps+1)]` for bracket lookup
  - `u_saved`: saved states `(4, cap+1)` at `ts` (matching `DiscreteCallback(..., save_positions=(true, false))`)
  - `k_main`: saved main dense stages `(4, 9, cap)` for stages `(1, 8..15)`
  - `k_extra`: lazy extra dense stages `(4, 10)` for stages `(17..26)` of step `extra_step`
  - `ode_ws`: per-trace reusable dense-interpolation workspace (never shared between workers)
  - `extra_step`: step index currently cached in `k_extra` (`0` when unpopulated)
  - `cap`: allocated step capacity
  - `nsteps`: number of accepted steps in the completed trace
  - `retcode`: completion status (`:Success`, `:MaxIters`, `:DtLessThanMin`, `:DtNaN`, `:Unstable`)
"""
mutable struct _DirectVern9Trace
    ts::Vector{Float64}
    sfl::Vector{Float64}
    u_saved::Matrix{Float64}
    k_main::Array{Float64,3}
    k_extra::Matrix{Float64}
    ode_ws::_DirectVern9OdeWorkspace{typeof(_VERN9_ODE_CACHE)}
    extra_step::Int
    cap::Int
    nsteps::Int
    retcode::Symbol
end

function _DirectVern9Trace(cap::Int=256)
    cap = max(cap, 1)
    return _DirectVern9Trace(
        Vector{Float64}(undef, cap + 1),
        Vector{Float64}(undef, cap + 1),
        Matrix{Float64}(undef, 4, cap + 1),
        Array{Float64,3}(undef, 4, 9, cap),
        Matrix{Float64}(undef, 4, 10),
        _DirectVern9OdeWorkspace(),
        0, cap, 0, :Default
    )
end

function _vern9_ensure_capacity!(trace::_DirectVern9Trace, need::Int)
    need <= trace.cap && return nothing
    old_cap = trace.cap
    new_cap = max(need, 2 * old_cap)
    resize!(trace.ts, new_cap + 1)
    resize!(trace.sfl, new_cap + 1)
    new_u_saved = Matrix{Float64}(undef, 4, new_cap + 1)
    new_k_main = Array{Float64,3}(undef, 4, 9, new_cap)
    copyto!(new_u_saved, 1, trace.u_saved, 1, 4 * (old_cap + 1))
    copyto!(new_k_main, 1, trace.k_main, 1, 4 * 9 * old_cap)
    trace.u_saved = new_u_saved
    trace.k_main = new_k_main
    trace.cap = new_cap
    return nothing
end

@inline function _vern9_store_sv4!(A::Matrix{Float64}, col::Int, v::SVector{4,Float64})
    @inbounds begin
        A[1, col] = v[1]
        A[2, col] = v[2]
        A[3, col] = v[3]
        A[4, col] = v[4]
    end
    return nothing
end

@inline function _vern9_store_stage!(K::Array{Float64,3}, stage::Int, step::Int, v::SVector{4,Float64})
    @inbounds begin
        K[1, stage, step] = v[1]
        K[2, stage, step] = v[2]
        K[3, stage, step] = v[3]
        K[4, stage, step] = v[4]
    end
    return nothing
end

@inline function _vern9_load_stage(K::Array{Float64,3}, stage::Int, step::Int)::SVector{4,Float64}
    @inbounds return SVector{4,Float64}(K[1, stage, step], K[2, stage, step], K[3, stage, step], K[4, stage, step])
end

@inline _direct_vern9_no_refine(u::SVector{4,Float64}, ::Float64, ::Any) = u

@inline function _direct_vern9_refine_rfac(u::SVector{4,Float64}, t::Float64, params::FieldLineDerivParams)::SVector{4,Float64}
    r_ref = direct_refine(u[2], t, params.psi0[], params)
    return SVector{4,Float64}(u[1], r_ref, u[3], u[4])
end

"""
    _direct_vern9_solve!(trace, rhs, u0, tspan, p; reltol, abstol, dt, dtmin=0.0, maxiters=_VERN9_MAXITERS, refine=_direct_vern9_no_refine) -> trace

Self-contained zero-allocation adaptive Verner-9(8) integrator for 4-component ODE systems.
Matches `OrdinaryDiffEqVerner.Vern9()`'s tableau, `@muladd` contraction order, RMS residual norm,
tstop landing, and PI step-size controller while guarding `maxiters`, `dt <= dtmin`, `dt` NaN/Inf,
and non-finite state/derivative values cleanly. Stage sums use the runtime-probed contraction
mode (`_vern9_pair2_mode()`), matching the active LLVM target's `OrdinaryDiffEqVerner`
contraction (FMA modes `1`/`2` or unfused mode `0`) bit-for-bit without version branches.
"""
function _direct_vern9_solve!(
    trace::_DirectVern9Trace,
    rhs::F,
    u0::SVector{4,Float64},
    tspan::Tuple{Float64,Float64},
    p;
    reltol::Float64,
    abstol::Float64,
    dt::Float64,
    dtmin::Float64=0.0,
    maxiters::Int=_VERN9_MAXITERS,
    refine::R=_direct_vern9_no_refine
)::_DirectVern9Trace where {F,R}
    t0, tf = tspan
    trace.extra_step = 0
    trace.ode_ws.loaded_step = 0
    trace.ode_ws.end_sfl_step = 0
    trace.nsteps = 0
    trace.ts[1] = t0
    trace.sfl[1] = u0[4]
    _vern9_store_sv4!(trace.u_saved, 1, u0)

    if !all(isfinite, u0)
        trace.retcode = :Unstable
        return trace
    end
    if !isfinite(dt) || dt <= 0.0
        trace.retcode = isnan(dt) ? :DtNaN : :DtLessThanMin
        return trace
    end
    if t0 >= tf
        trace.retcode = :Success
        return trace
    end

    pair_mode = _vern9_pair2_mode()
    if _vern9_step_t_fma()
        if pair_mode == Int8(1)
            return _direct_vern9_solve_loop!(trace, rhs, u0, t0, tf, p, reltol, abstol, dt, dtmin, maxiters, refine, Val(1), Val(true))
        elseif pair_mode == Int8(2)
            return _direct_vern9_solve_loop!(trace, rhs, u0, t0, tf, p, reltol, abstol, dt, dtmin, maxiters, refine, Val(2), Val(true))
        else
            return _direct_vern9_solve_loop!(trace, rhs, u0, t0, tf, p, reltol, abstol, dt, dtmin, maxiters, refine, Val(0), Val(true))
        end
    else
        if pair_mode == Int8(1)
            return _direct_vern9_solve_loop!(trace, rhs, u0, t0, tf, p, reltol, abstol, dt, dtmin, maxiters, refine, Val(1), Val(false))
        elseif pair_mode == Int8(2)
            return _direct_vern9_solve_loop!(trace, rhs, u0, t0, tf, p, reltol, abstol, dt, dtmin, maxiters, refine, Val(2), Val(false))
        else
            return _direct_vern9_solve_loop!(trace, rhs, u0, t0, tf, p, reltol, abstol, dt, dtmin, maxiters, refine, Val(0), Val(false))
        end
    end
end

function _direct_vern9_solve_loop!(
    trace::_DirectVern9Trace,
    rhs::F,
    u0::SVector{4,Float64},
    t0::Float64,
    tf::Float64,
    p,
    reltol::Float64,
    abstol::Float64,
    dt::Float64,
    dtmin::Float64,
    maxiters::Int,
    refine::R,
    pair_mode::Val{M}
)::_DirectVern9Trace where {F,R,M}
    t_fma = pair_mode === Val(0) ? Val(false) : Val(true)
    return _direct_vern9_solve_loop!(trace, rhs, u0, t0, tf, p, reltol, abstol, dt, dtmin, maxiters, refine, pair_mode, t_fma)
end

function _direct_vern9_solve_loop!(
    trace::_DirectVern9Trace,
    rhs::F,
    u0::SVector{4,Float64},
    t0::Float64,
    tf::Float64,
    p,
    reltol::Float64,
    abstol::Float64,
    dt::Float64,
    dtmin::Float64,
    maxiters::Int,
    refine::R,
    pair_mode::Val{M},
    t_fma::Val{TF}
)::_DirectVern9Trace where {F,R,M,TF}
    dtmax = tf - t0
    t = t0
    u = u0
    qold = _VERN9_QOLDINIT
    iter = 0
    success_iter = 0
    accept_step = true

    while t < tf
        iter += 1
        if !isfinite(dt)
            trace.retcode = :DtNaN
            return trace
        end
        if iter > maxiters
            trace.retcode = :MaxIters
            return trace
        end

        dt = min(dtmax, dt)
        dt = max(dt, max(eps(t), dtmin))
        distance = tf - t
        tstop_tol = 100.0 * eps(max(abs(t), abs(tf)))
        dtpropose = dt
        next_step_tstop = !(dt + tstop_tol < distance)
        h = min(dt, distance)

        if dtmin > 0.0 && h <= dtmin && (!accept_step || t + h < tf)
            trace.retcode = :DtLessThanMin
            return trace
        elseif !accept_step && h <= eps(t)
            trace.retcode = :Unstable
            return trace
        end

        if next_step_tstop && abs(h) < eps(abs(t))
            trace.retcode = :Success
            return trace
        end

        k1 = rhs(u, p, t)
        if !all(isfinite, k1)
            trace.retcode = :Unstable
            return trace
        end
        u_new, utilde, k8, k9, k10, k11, k12, k13, k14, k15 =
            _direct_vern9_step_stages(rhs, u, t, h, p, k1, pair_mode, t_fma)
        t_end = t + h

        # Match DiffEqBase.calculate_residuals + ODE_DEFAULT_NORM(::Vector{Float64}): plain
        # elementwise quotient and left-to-right sum-of-squares without reassociation (contracted
        # FMA on FMA targets because `ODE_DEFAULT_NORM` lowers to contracted FMA on Julia 1.11,
        # verified 0/10,000 mismatches vs 1,227 with `muladd`; unfused on `Val(0)`).
        r1 = utilde[1] / _v9_scalar_muladd(pair_mode, max(abs(u[1]), abs(u_new[1])), reltol, abstol)
        r2 = utilde[2] / _v9_scalar_muladd(pair_mode, max(abs(u[2]), abs(u_new[2])), reltol, abstol)
        r3 = utilde[3] / _v9_scalar_muladd(pair_mode, max(abs(u[3]), abs(u_new[3])), reltol, abstol)
        r4 = utilde[4] / _v9_scalar_muladd(pair_mode, max(abs(u[4]), abs(u_new[4])), reltol, abstol)
        EEst = _v9_eest(pair_mode, r1, r2, r3, r4)

        if !all(isfinite, u_new) || !isfinite(EEst)
            accept_step = false
            dt = h * 0.2
        elseif EEst <= 1.0
            accept_step = true
            inv_qmax = success_iter == 0 ? _VERN9_INV_QMAX_FIRST : _VERN9_INV_QMAX
            q = if iszero(EEst)
                inv_qmax
            else
                q11 = _direct_fastpower(EEst, _VERN9_BETA1, t_fma)
                # OrdinaryDiffEqCore.PIController lowers `(q11 / qold^β2) / γ` under `@fastmath`
                # to `q11 / (qold^β2 * γ)` on both LLVM 16 and LLVM 20.
                q_div = q11 / (_direct_fastpower(qold, _VERN9_BETA2, t_fma) * _VERN9_GAMMA)
                max(inv_qmax, min(_VERN9_INV_QMIN, q_div))
            end

            t_new = next_step_tstop ? tf : t_end
            dt_base = next_step_tstop ? dtpropose : h
            qold = max(EEst, _VERN9_QOLDINIT)
            dt_next = clamp(dt_base / q, max(eps(t_new), dtmin), dtmax)

            success_iter += 1
            _vern9_ensure_capacity!(trace, success_iter)
            @inbounds begin
                trace.ts[success_iter+1] = t_new
                trace.sfl[success_iter+1] = u_new[4]
            end
            _vern9_store_sv4!(trace.u_saved, success_iter + 1, u_new)
            k_main = trace.k_main
            _vern9_store_stage!(k_main, 1, success_iter, k1)
            _vern9_store_stage!(k_main, 2, success_iter, k8)
            _vern9_store_stage!(k_main, 3, success_iter, k9)
            _vern9_store_stage!(k_main, 4, success_iter, k10)
            _vern9_store_stage!(k_main, 5, success_iter, k11)
            _vern9_store_stage!(k_main, 6, success_iter, k12)
            _vern9_store_stage!(k_main, 7, success_iter, k13)
            _vern9_store_stage!(k_main, 8, success_iter, k14)
            _vern9_store_stage!(k_main, 9, success_iter, k15)
            trace.nsteps = success_iter

            u_ref = refine(u_new, t_new, p)
            if !all(isfinite, u_ref)
                trace.retcode = :Unstable
                return trace
            end

            t = t_new
            u = u_ref
            dt = dt_next
            next_step_tstop && break
        else
            accept_step = false
            q11 = _direct_fastpower(EEst, _VERN9_BETA1, t_fma)
            dt = h / min(_VERN9_INV_QMIN, q11 / _VERN9_GAMMA)
        end
    end

    trace.retcode = :Success
    return trace
end

# Lazily compute the 10 extra stages (k17..k26) for step `lo` into `trace.k_extra` (zero heap allocations).
function _vern9_materialize_extra!(trace::_DirectVern9Trace, lo::Int, rhs::F, p) where {F}
    trace.extra_step == lo && return nothing
    extra_mode = _vern9_extra_pair2_mode()
    if _vern9_extra_t_fma()
        if extra_mode == Int8(1)
            return _vern9_materialize_extra_mode!(trace, lo, rhs, p, Val(1), Val(true))
        elseif extra_mode == Int8(2)
            return _vern9_materialize_extra_mode!(trace, lo, rhs, p, Val(2), Val(true))
        else
            return _vern9_materialize_extra_mode!(trace, lo, rhs, p, Val(0), Val(true))
        end
    else
        if extra_mode == Int8(1)
            return _vern9_materialize_extra_mode!(trace, lo, rhs, p, Val(1), Val(false))
        elseif extra_mode == Int8(2)
            return _vern9_materialize_extra_mode!(trace, lo, rhs, p, Val(2), Val(false))
        else
            return _vern9_materialize_extra_mode!(trace, lo, rhs, p, Val(0), Val(false))
        end
    end
end

function _vern9_materialize_extra_mode!(trace::_DirectVern9Trace, lo::Int, rhs::F, p, extra_mode::Val{M}) where {F,M}
    t_fma = extra_mode === Val(0) ? Val(false) : Val(true)
    return _vern9_materialize_extra_mode!(trace, lo, rhs, p, extra_mode, t_fma)
end

@inline function _vern9_compute_extra(
    rhs::F, u0::SVector{4,Float64}, t0::Float64, h::Float64, p,
    k1::SVector{4,Float64}, k8::SVector{4,Float64}, k9::SVector{4,Float64}, k10::SVector{4,Float64},
    k11::SVector{4,Float64}, k12::SVector{4,Float64}, k13::SVector{4,Float64}, k14::SVector{4,Float64},
    k15::SVector{4,Float64}, extra_mode::Val{M}, t_fma::Val{TF}
) where {F,M,TF}
    c17, c18, c19, c20, c21, c22, c23, c24, c25, c26 = _VERN9_C_EXTRA
    k17 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A17, (k1, k8, k9, k10, k11, k12, k13, k14, k15)), u0), p, t0 + h)
    k18 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A18, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17)), u0), p, _v9_stage_time(t_fma, c18, h, t0))
    k19 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A19, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18)), u0), p, _v9_stage_time(t_fma, c19, h, t0))
    k20 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A20, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18, k19)), u0), p, _v9_stage_time(t_fma, c20, h, t0))
    k21 =
        rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A21, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18, k19, k20)), u0), p, _v9_stage_time(t_fma, c21, h, t0))
    ks14 = (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18, k19, k20, k21)
    k22 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A22, ks14), u0), p, _v9_stage_time(t_fma, c22, h, t0))
    k23 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A23, ks14), u0), p, _v9_stage_time(t_fma, c23, h, t0))
    k24 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A24, ks14), u0), p, _v9_stage_time(t_fma, c24, h, t0))
    k25 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A25, ks14), u0), p, _v9_stage_time(t_fma, c25, h, t0))
    k26 = rhs(_sv4_acc(extra_mode, h, _v9_lincomb(extra_mode, _VERN9_A26, ks14), u0), p, _v9_stage_time(t_fma, c26, h, t0))
    return (k17, k18, k19, k20, k21, k22, k23, k24, k25, k26)
end

function _vern9_materialize_extra_mode!(trace::_DirectVern9Trace, lo::Int, rhs::F, p, extra_mode::Val{M}, t_fma::Val{TF}) where {F,M,TF}
    @inbounds begin
        t0 = trace.ts[lo]
        h = trace.ts[lo+1] - t0
        y0 = SVector{4,Float64}(trace.u_saved[1, lo], trace.u_saved[2, lo], trace.u_saved[3, lo], trace.u_saved[4, lo])
    end
    k_main = trace.k_main
    k17, k18, k19, k20, k21, k22, k23, k24, k25, k26 = _vern9_compute_extra(
        rhs, y0, t0, h, p,
        _vern9_load_stage(k_main, 1, lo),
        _vern9_load_stage(k_main, 2, lo),
        _vern9_load_stage(k_main, 3, lo),
        _vern9_load_stage(k_main, 4, lo),
        _vern9_load_stage(k_main, 5, lo),
        _vern9_load_stage(k_main, 6, lo),
        _vern9_load_stage(k_main, 7, lo),
        _vern9_load_stage(k_main, 8, lo),
        _vern9_load_stage(k_main, 9, lo),
        extra_mode, t_fma
    )

    k_extra = trace.k_extra
    _vern9_store_sv4!(k_extra, 1, k17)
    _vern9_store_sv4!(k_extra, 2, k18)
    _vern9_store_sv4!(k_extra, 3, k19)
    _vern9_store_sv4!(k_extra, 4, k20)
    _vern9_store_sv4!(k_extra, 5, k21)
    _vern9_store_sv4!(k_extra, 6, k22)
    _vern9_store_sv4!(k_extra, 7, k23)
    _vern9_store_sv4!(k_extra, 8, k24)
    _vern9_store_sv4!(k_extra, 9, k25)
    _vern9_store_sv4!(k_extra, 10, k26)
    trace.extra_step = lo
    return nothing
end

# Evaluate a single component `comp` of the order-9 dense polynomial at `t` within step `lo`.
# Caller must ensure `_vern9_materialize_extra!(trace, lo, ...)` has been called.
@inline function _vern9_interp_comp(trace::_DirectVern9Trace, lo::Int, t::Float64, comp::Int)::Float64
    @inbounds begin
        t0 = trace.ts[lo]
        t1 = trace.ts[lo+1]
        h = t1 - t0
        y0 = trace.u_saved[comp, lo]
        if t == t0 || iszero(h)
            return y0
        elseif t == t1
            return trace.u_saved[comp, lo+1]
        end
        Θ = (t - t0) / h
        Θ2 = Θ * Θ
        R = _VERN9_R
        k_main = trace.k_main
        k_extra = trace.k_extra
        b1 = Θ * _v9_evalpoly9(Θ, _VERN9_R011, R[1, 1], R[2, 1], R[3, 1], R[4, 1], R[5, 1], R[6, 1], R[7, 1], R[8, 1])
        acc = k_main[comp, 1, lo] * b1
        for j in 2:9
            bj = Θ2 * _v9_evalpoly8(Θ, R[1, j], R[2, j], R[3, j], R[4, j], R[5, j], R[6, j], R[7, j], R[8, j])
            acc = muladd(k_main[comp, j, lo], bj, acc)
        end
        for j in 1:10
            c = j + 9
            bj = Θ2 * _v9_evalpoly8(Θ, R[1, c], R[2, c], R[3, c], R[4, c], R[5, c], R[6, c], R[7, c], R[8, c])
            acc = muladd(k_extra[comp, j], bj, acc)
        end
        return muladd(h, acc, y0)
    end
end

# Evaluate all 4 components of the order-9 dense polynomial at `t` within step `lo`.
# Caller must ensure `_vern9_materialize_extra!(trace, lo, ...)` has been called.
@inline function _vern9_interp_all(trace::_DirectVern9Trace, lo::Int, t::Float64)::SVector{4,Float64}
    @inbounds begin
        t0 = trace.ts[lo]
        t1 = trace.ts[lo+1]
        h = t1 - t0
        y0 = SVector{4,Float64}(trace.u_saved[1, lo], trace.u_saved[2, lo], trace.u_saved[3, lo], trace.u_saved[4, lo])
        if t == t0 || iszero(h)
            return y0
        elseif t == t1
            return SVector{4,Float64}(trace.u_saved[1, lo+1], trace.u_saved[2, lo+1], trace.u_saved[3, lo+1], trace.u_saved[4, lo+1])
        end
        Θ = (t - t0) / h
        Θ2 = Θ * Θ
        R = _VERN9_R
        k_main = trace.k_main
        k_extra = trace.k_extra
        b1 = Θ * _v9_evalpoly9(Θ, _VERN9_R011, R[1, 1], R[2, 1], R[3, 1], R[4, 1], R[5, 1], R[6, 1], R[7, 1], R[8, 1])
        a1 = k_main[1, 1, lo] * b1
        a2 = k_main[2, 1, lo] * b1
        a3 = k_main[3, 1, lo] * b1
        a4 = k_main[4, 1, lo] * b1
        for j in 2:9
            bj = Θ2 * _v9_evalpoly8(Θ, R[1, j], R[2, j], R[3, j], R[4, j], R[5, j], R[6, j], R[7, j], R[8, j])
            a1 = muladd(k_main[1, j, lo], bj, a1)
            a2 = muladd(k_main[2, j, lo], bj, a2)
            a3 = muladd(k_main[3, j, lo], bj, a3)
            a4 = muladd(k_main[4, j, lo], bj, a4)
        end
        for j in 1:10
            c = j + 9
            bj = Θ2 * _v9_evalpoly8(Θ, R[1, c], R[2, c], R[3, c], R[4, c], R[5, c], R[6, c], R[7, c], R[8, c])
            a1 = muladd(k_extra[1, j], bj, a1)
            a2 = muladd(k_extra[2, j], bj, a2)
            a3 = muladd(k_extra[3, j], bj, a3)
            a4 = muladd(k_extra[4, j], bj, a4)
        end
        return SVector{4,Float64}(muladd(h, a1, y0[1]), muladd(h, a2, y0[2]), muladd(h, a3, y0[3]), muladd(h, a4, y0[4]))
    end
end

# Bit-exact float midpoint matching Roots._middle(a, b) (guaranteed <=64 Float64 bisections).
@inline function _direct_brent_middle(a::Float64, b::Float64)::Float64
    isinf(a) && (a = nextfloat(a))
    isinf(b) && (b = prevfloat(b))
    sign(a) * sign(b) < 0 && return 0.0
    mid = (reinterpret(UInt64, abs(a)) + reinterpret(UInt64, abs(b))) >> 1
    return sign(a + b) * reinterpret(Float64, mid)
end

# Zero-allocation scalar Brent–Dekker rootfinder avoiding `Roots.ZeroProblemIterator` heap
# boxing on Julia 1.11. Matches `Roots.find_zero(f, (x0, x1), Roots.Brent())` bit-for-bit on
# GPEC SFL field-line brackets (`_direct_trace_surface!` matches `Vern9` + `Roots.Brent`);
# nearly flat non-SFL functions can stop differently within bracket tolerance.
function _direct_brent(f::F, x0::Float64, x1::Float64)::Float64 where {F}
    x0 == x1 && throw(ArgumentError("_direct_brent: bracket endpoints must be distinct"))
    a0, b0 = x0 < x1 ? (x0, x1) : (x1, x0)
    isinf(a0) && (a0 = nextfloat(a0))
    isinf(b0) && (b0 = prevfloat(b0))
    fa0 = f(a0)
    fb0 = f(b0)
    iszero(fa0) && return a0
    iszero(fb0) && return b0
    (isnan(fa0) || isnan(fb0)) && return isnan(fa0) ? a0 : b0
    sign(fa0) * sign(fb0) < 0 || throw(ArgumentError("_direct_brent: interval does not bracket a root"))

    # Match Roots.init_state(::Brent): b holds the endpoint with smaller |f|, a/c/d hold the other.
    if abs(fa0) > abs(fb0)
        b, a, fb, fa = b0, a0, fb0, fa0
    else
        b, a, fb, fa = a0, b0, fa0, fb0
    end
    c, d, fc = a, a, fa
    mflag = true
    xatol = eps(Float64)^3
    xrtol = eps(Float64)

    # Roots.default_tolerances(::AbstractBracketingMethod) caps at maxevals=60 (58 update steps);
    # 64 covers every Float64 bisection step and matches Roots.Brent's bracket exit behavior.
    for _ in 1:64
        u_sm = abs(fa) < abs(fb) ? a : b
        abs(b - a) <= max(xatol, 2.0 * (abs(u_sm) * xrtol)) && break

        s = 0.0
        s += a * fb * fc / (fa - fb) / (fa - fc)
        s += b * fa * fc / (fb - fa) / (fb - fc)
        s += c * fa * fb / (fc - fa) / (fc - fb)
        (isnan(s) || isinf(s)) && (s = a - fa * (b - a) / (fb - fa))

        u = (3.0 * a + b) / 4.0
        v = b
        if u > v
            u, v = v, u
        end
        tol = max(xatol, max(abs(b), abs(c), abs(d)) * xrtol)
        if !(u < s < v) ||
           (mflag && abs(s - b) >= abs(b - c) / 2.0) ||
           (!mflag && abs(s - b) >= abs(c - d) / 2.0) ||
           (mflag && abs(b - c) <= tol) ||
           (!mflag && abs(c - d) <= tol)
            s = _direct_brent_middle(a, b)
            mflag = true
        else
            mflag = false
        end

        fs = f(s)
        iszero(fs) && return s
        (isnan(fs) || isinf(fs)) && break

        d = c
        c, fc = b, fb
        if sign(fa) * sign(fs) < 0
            b, fb = s, fs
        else
            a, fa = s, fs
        end
        if abs(fa) < abs(fb)
            a, b, fa, fb = b, a, fb, fa
        end
    end

    iszero(fa) && return a
    iszero(fb) && return b
    isnan(fa) && return a
    isnan(fb) && return b
    if b == nextfloat(nextfloat(a))
        cm = nextfloat(a)
        fcm = f(cm)
        m = min(abs(fa), abs(fb), abs(fcm))
        abs(fcm) == m && return cm
        abs(fa) == m && return a
        return b
    end
    return abs(fa) < abs(fb) ? a : b
end

# Zero-allocation callable residual for Roots.Brent on component 4 at known step bracket `lo`
# (self-contained muladd dense-polynomial fallback).
struct _Vern9SFLResidual
    trace::_DirectVern9Trace
    lo::Int
    target::Float64
end

@inline (f::_Vern9SFLResidual)(t::Float64)::Float64 = _vern9_interp_comp(f.trace, f.lo, t, 4) - f.target

@inline function _vern9_store_vec4!(dst::Vector{Float64}, v::SVector{4,Float64})
    @inbounds begin
        dst[1] = v[1]
        dst[2] = v[2]
        dst[3] = v[3]
        dst[4] = v[4]
    end
    return nothing
end

# Concrete 5-arg `@muladd @..` stage-state builders matching `OrdinaryDiffEqVerner._ode_addsteps!`
# contraction order bit-for-bit across LLVM 16 (Julia 1.11), LLVM 20 (Julia 1.13), and non-FMA
# targets. Keeping tableau weights as module constants prevents LLVM 20 SLP from unfusing scalar
# tails; the trailing `::Val{M}` isolates FMA (`Val(2)`) from `-Cgeneric` (`Val(0)`) pkgimage code
# if a generic pkgimage is loaded on an FMA host, while keeping allocations strictly 0 B.
@muladd @noinline function _v9_fb_k17!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9]
    a1, a2, a3, a4, a5, a6, a7, a8, a9 = _VERN9_A17
    @.. broadcast = false tmp = y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9)
    return nothing
end

@muladd @noinline function _v9_fb_k18!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = _VERN9_A18
    @.. broadcast = false tmp = y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11)
    return nothing
end

@muladd @noinline function _v9_fb_k19!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11 = _VERN9_A19
    @.. broadcast = false tmp = y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12)
    return nothing
end

@muladd @noinline function _v9_fb_k20!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12, k13 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12], kv[13]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 = _VERN9_A20
    @.. broadcast = false tmp = y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12 + a12 * k13)
    return nothing
end

@muladd @noinline function _v9_fb_k21!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12, k13, k14 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12], kv[13], kv[14]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13 = _VERN9_A21
    @.. broadcast = false tmp = y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12 + a12 * k13 + a13 * k14)
    return nothing
end

@muladd @noinline function _v9_fb_k22!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12, k13, k14, k15 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12], kv[13], kv[14], kv[15]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 = _VERN9_A22
    @.. broadcast = false tmp =
        y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12 + a12 * k13 + a13 * k14 + a14 * k15)
    return nothing
end

@muladd @noinline function _v9_fb_k23!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12, k13, k14, k15 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12], kv[13], kv[14], kv[15]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 = _VERN9_A23
    @.. broadcast = false tmp =
        y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12 + a12 * k13 + a13 * k14 + a14 * k15)
    return nothing
end

@muladd @noinline function _v9_fb_k24!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12, k13, k14, k15 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12], kv[13], kv[14], kv[15]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 = _VERN9_A24
    @.. broadcast = false tmp =
        y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12 + a12 * k13 + a13 * k14 + a14 * k15)
    return nothing
end

@muladd @noinline function _v9_fb_k25!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12, k13, k14, k15 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12], kv[13], kv[14], kv[15]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 = _VERN9_A25
    @.. broadcast = false tmp =
        y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12 + a12 * k13 + a13 * k14 + a14 * k15)
    return nothing
end

@muladd @noinline function _v9_fb_k26!(tmp::Vector{Float64}, y0::Vector{Float64}, dt::Float64, kv::Vector{Vector{Float64}}, ::Val{M}) where {M}
    @inbounds k1, k2, k3, k4, k5, k6, k7, k8, k9, k11, k12, k13, k14, k15 = kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kv[8], kv[9], kv[11], kv[12], kv[13], kv[14], kv[15]
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 = _VERN9_A26
    @.. broadcast = false tmp =
        y0 + dt * (a1 * k1 + a2 * k2 + a3 * k3 + a4 * k4 + a5 * k5 + a6 * k6 + a7 * k7 + a8 * k8 + a9 * k9 + a10 * k11 + a11 * k12 + a12 * k13 + a13 * k14 + a14 * k15)
    return nothing
end

# Load step `lo`'s states and 9 main stages into `ws`, then materialize the 10 extra dense stages
# (`k17..k26`) directly into `ws.k_vec[11..20]` via `_v9_fb_k17!.._v9_fb_k26!`. Uses `ws.out` as scratch.
function _vern9_load_ode_ws_extra!(
    ws::_DirectVern9OdeWorkspace,
    trace::_DirectVern9Trace,
    lo::Int,
    rhs::F,
    p::P
) where {F,P}
    ws.loaded_step == lo && return nothing
    # On homogeneous native FMA hosts (pkgimage and runtime JIT share the FMA target),
    # `_v9_fb_k17!..k26!` runs the `@muladd @..` path; on `-Cgeneric` or mixed
    # `-Cgeneric`-pkgimage-on-native-host targets, `_vern9_load_ode_ws_extra_explicit!` matches the
    # probed `(_vern9_extra_pair2_mode(), _vern9_extra_t_fma())` directly with 0 B allocations.
    extra_mode = _vern9_extra_pair2_mode()
    extra_t_fma = _vern9_extra_t_fma()
    if extra_t_fma
        if _vern9_pair2_mode() != Int8(0) && extra_mode == _vern9_pair2_mode()
            return _vern9_load_ode_ws_extra_mode!(ws, trace, lo, rhs, p, Val(2), Val(true))
        elseif extra_mode == Int8(1)
            return _vern9_load_ode_ws_extra_explicit!(ws, trace, lo, rhs, p, Val(1), Val(true))
        elseif extra_mode == Int8(2)
            return _vern9_load_ode_ws_extra_explicit!(ws, trace, lo, rhs, p, Val(2), Val(true))
        else
            return _vern9_load_ode_ws_extra_explicit!(ws, trace, lo, rhs, p, Val(0), Val(true))
        end
    else
        if extra_mode == Int8(1)
            return _vern9_load_ode_ws_extra_explicit!(ws, trace, lo, rhs, p, Val(1), Val(false))
        elseif extra_mode == Int8(2)
            return _vern9_load_ode_ws_extra_explicit!(ws, trace, lo, rhs, p, Val(2), Val(false))
        else
            return _vern9_load_ode_ws_extra_explicit!(ws, trace, lo, rhs, p, Val(0), Val(false))
        end
    end
end

# Explicit register-only extra-stage builder for non-FMA (`Val(0)`) and mixed `-Cgeneric`-on-FMA
# (`Val(1)` / `Val(2)`) execution: uses explicit `fma` or unfused ops rather than `@muladd @..`,
# making contraction order independent of AOT `-Cgeneric` pkgimage vs runtime-JIT compilation
# while keeping allocations strictly 0 B.
function _vern9_load_ode_ws_extra_explicit!(
    ws::_DirectVern9OdeWorkspace,
    trace::_DirectVern9Trace,
    lo::Int,
    rhs::F,
    p::P,
    mode::Val{M},
    t_fma::Val{TF}
) where {F,P,M,TF}
    @inbounds begin
        t = trace.ts[lo]
        dt = trace.ts[lo+1] - t
        u_saved = trace.u_saved
        y0 = ws.y0
        y1 = ws.y1
        for c in 1:4
            y0[c] = u_saved[c, lo]
            y1[c] = u_saved[c, lo+1]
        end
        y0s = SVector{4,Float64}(y0[1], y0[2], y0[3], y0[4])
        k_vec = ws.k_vec
        k_main = trace.k_main
        for j in 1:9
            kv = k_vec[j]
            for c in 1:4
                kv[c] = k_main[c, j, lo]
            end
        end
        k1 = _vern9_load_stage(k_main, 1, lo)
        k8 = _vern9_load_stage(k_main, 2, lo)
        k9 = _vern9_load_stage(k_main, 3, lo)
        k10 = _vern9_load_stage(k_main, 4, lo)
        k11 = _vern9_load_stage(k_main, 5, lo)
        k12 = _vern9_load_stage(k_main, 6, lo)
        k13 = _vern9_load_stage(k_main, 7, lo)
        k14 = _vern9_load_stage(k_main, 8, lo)
        k15 = _vern9_load_stage(k_main, 9, lo)
        kv11, kv12, kv13, kv14, kv15, kv16, kv17, kv18, kv19, kv20 =
            k_vec[11], k_vec[12], k_vec[13], k_vec[14], k_vec[15], k_vec[16], k_vec[17], k_vec[18], k_vec[19], k_vec[20]
    end
    c17, c18, c19, c20, c21, c22, c23, c24, c25, c26 = _VERN9_C_EXTRA
    k17 = rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A17, (k1, k8, k9, k10, k11, k12, k13, k14, k15)), y0s), p, _v9_stage_time(t_fma, c17, dt, t))
    _vern9_store_vec4!(kv11, k17)
    k18 = rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A18, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17)), y0s), p, _v9_stage_time(t_fma, c18, dt, t))
    _vern9_store_vec4!(kv12, k18)
    k19 = rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A19, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18)), y0s), p, _v9_stage_time(t_fma, c19, dt, t))
    _vern9_store_vec4!(kv13, k19)
    k20 = rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A20, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18, k19)), y0s), p, _v9_stage_time(t_fma, c20, dt, t))
    _vern9_store_vec4!(kv14, k20)
    k21 = rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A21, (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18, k19, k20)), y0s), p, _v9_stage_time(t_fma, c21, dt, t))
    _vern9_store_vec4!(kv15, k21)
    ks14 = (k1, k8, k9, k10, k11, k12, k13, k14, k15, k17, k18, k19, k20, k21)
    _vern9_store_vec4!(kv16, rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A22, ks14), y0s), p, _v9_stage_time(t_fma, c22, dt, t)))
    _vern9_store_vec4!(kv17, rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A23, ks14), y0s), p, _v9_stage_time(t_fma, c23, dt, t)))
    _vern9_store_vec4!(kv18, rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A24, ks14), y0s), p, _v9_stage_time(t_fma, c24, dt, t)))
    _vern9_store_vec4!(kv19, rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A25, ks14), y0s), p, _v9_stage_time(t_fma, c25, dt, t)))
    _vern9_store_vec4!(kv20, rhs(_sv4_acc(mode, dt, _v9_lincomb(mode, _VERN9_A26, ks14), y0s), p, _v9_stage_time(t_fma, c26, dt, t)))
    ws.loaded_step = lo
    return nothing
end

_vern9_load_ode_ws_extra_mode!(
    ws::_DirectVern9OdeWorkspace,
    trace::_DirectVern9Trace,
    lo::Int,
    rhs::F,
    p::P,
    ::Val{0},
    t_fma::Val{TF}
) where {F,P,TF} = _vern9_load_ode_ws_extra_explicit!(ws, trace, lo, rhs, p, Val(0), t_fma)

function _vern9_load_ode_ws_extra_mode!(
    ws::_DirectVern9OdeWorkspace,
    trace::_DirectVern9Trace,
    lo::Int,
    rhs::F,
    p::P,
    extra_mode::Val{M},
    t_fma::Val{TF}
) where {F,P,M,TF}
    @inbounds begin
        t = trace.ts[lo]
        dt = trace.ts[lo+1] - t
        u_saved = trace.u_saved
        y0 = ws.y0
        y1 = ws.y1
        tmp = ws.out
        for c in 1:4
            y0[c] = u_saved[c, lo]
            y1[c] = u_saved[c, lo+1]
        end
        k_vec = ws.k_vec
        k_main = trace.k_main
        for j in 1:9
            kv = k_vec[j]
            for c in 1:4
                kv[c] = k_main[c, j, lo]
            end
        end
        k11, k12, k13, k14, k15, k16, k17, k18, k19, k20 = k_vec[11], k_vec[12], k_vec[13], k_vec[14], k_vec[15], k_vec[16], k_vec[17], k_vec[18], k_vec[19], k_vec[20]
    end
    c17, c18, c19, c20, c21, c22, c23, c24, c25, c26 = _VERN9_C_EXTRA

    _v9_fb_k17!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k11, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c17, dt, t)))
    _v9_fb_k18!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k12, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c18, dt, t)))
    _v9_fb_k19!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k13, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c19, dt, t)))
    _v9_fb_k20!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k14, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c20, dt, t)))
    _v9_fb_k21!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k15, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c21, dt, t)))
    _v9_fb_k22!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k16, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c22, dt, t)))
    _v9_fb_k23!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k17, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c23, dt, t)))
    _v9_fb_k24!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k18, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c24, dt, t)))
    _v9_fb_k25!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k19, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c25, dt, t)))
    _v9_fb_k26!(tmp, y0, dt, k_vec, extra_mode)
    _vern9_store_vec4!(k20, rhs(@inbounds(SVector{4,Float64}(tmp[1], tmp[2], tmp[3], tmp[4])), p, _v9_stage_time(t_fma, c26, dt, t)))
    ws.loaded_step = lo
    return nothing
end

# Zero-allocation callable residual for Roots.Brent dispatching to OrdinaryDiffEqVerner._ode_interpolant!.
struct _Vern9OdeSFLResidual{C}
    ws::_DirectVern9OdeWorkspace{C}
    t0::Float64
    t1::Float64
    h::Float64
    v_t0::Float64
    v_t1::Float64
    target::Float64
end

@inline function (f::_Vern9OdeSFLResidual)(t::Float64)::Float64
    if t == f.t0
        return f.v_t0 - f.target
    elseif t == f.t1
        return f.v_t1 - f.target
    end
    ws = f.ws
    Θ = (t - f.t0) / f.h
    _VERN9_ODE_INTERP!(ws.out, Θ, f.h, ws.y0, ws.y1, ws.k_vec, ws.ode_cache, nothing, Val{0}, nothing)
    return @inbounds ws.out[4] - f.target
end

# Bit-exact SFL sampler delegating the 19-term order-9 dense polynomial to `_VERN9_ODE_INTERP!`
# using per-trace preallocated buffers (zero heap allocations).
function _direct_sample_sfl_ode!(
    samples::Matrix{Float64},
    trace::_DirectVern9Trace,
    rhs::F,
    params,
    theta_nodes
)::Matrix{Float64} where {F}
    n = trace.nsteps + 1
    ts = trace.ts
    sfl = trace.sfl
    u_saved = trace.u_saved
    ws = trace.ode_ws
    ws.loaded_step = 0
    ws.end_sfl_step = 0
    sfl_end = @inbounds sfl[n]
    sfl_view = @view sfl[1:n]
    nt = length(theta_nodes)

    @inbounds for i in 1:(nt-1)
        x = Float64(theta_nodes[i])
        if x <= 0.0
            samples[i, 1] = ts[1]
            samples[i, 2] = u_saved[1, 1]
            samples[i, 3] = u_saved[2, 1]
            samples[i, 4] = u_saved[3, 1]
            samples[i, 5] = u_saved[4, 1]
            continue
        elseif x >= 1.0
            samples[i, 1] = ts[n]
            samples[i, 2] = u_saved[1, n]
            samples[i, 3] = u_saved[2, n]
            samples[i, 4] = u_saved[3, n]
            samples[i, 5] = u_saved[4, n]
            continue
        end
        target = x * sfl_end
        hi = clamp(searchsortedfirst(sfl_view, target), 2, n)
        lo = hi - 1
        flo = sfl[lo] - target
        fhi = sfl[hi] - target
        if flo == 0.0
            samples[i, 1] = ts[lo]
            samples[i, 2] = u_saved[1, lo]
            samples[i, 3] = u_saved[2, lo]
            samples[i, 4] = u_saved[3, lo]
            samples[i, 5] = u_saved[4, lo]
            continue
        elseif fhi == 0.0
            samples[i, 1] = ts[hi]
            samples[i, 2] = u_saved[1, hi]
            samples[i, 3] = u_saved[2, hi]
            samples[i, 4] = u_saved[3, hi]
            samples[i, 5] = u_saved[4, hi]
            continue
        end
        flo < 0.0 < fhi || error("sfl_sample_time: SFL integral is not monotone across a solver step (x = $x)")

        t0 = ts[lo]
        t1 = ts[hi]
        h = t1 - t0
        # OrdinaryDiffEqCore evaluates sol(t0) on step lo-1 at Θ=1 for lo > 1; cache each step's
        # Θ=1 endpoint so consecutive brackets avoid redundant extra-stage evaluations.
        v_t0 = if lo == 1
            u_saved[4, 1]
        elseif ws.end_sfl_step == lo - 1
            ws.end_sfl_val
        else
            _vern9_load_ode_ws_extra!(ws, trace, lo - 1, rhs, params)
            hp = t0 - ts[lo-1]
            _VERN9_ODE_INTERP!(ws.out, 1.0, hp, ws.y0, ws.y1, ws.k_vec, ws.ode_cache, nothing, Val{0}, nothing)
            val = ws.out[4]
            ws.end_sfl_step = lo - 1
            ws.end_sfl_val = val
            val
        end

        _vern9_load_ode_ws_extra!(ws, trace, lo, rhs, params)
        v_t1 = if ws.end_sfl_step == lo
            ws.end_sfl_val
        else
            _VERN9_ODE_INTERP!(ws.out, 1.0, h, ws.y0, ws.y1, ws.k_vec, ws.ode_cache, nothing, Val{0}, nothing)
            val = ws.out[4]
            ws.end_sfl_step = lo
            ws.end_sfl_val = val
            val
        end

        r0 = v_t0 - target
        r1 = v_t1 - target
        t_root = if r0 == 0.0
            t0
        elseif r1 == 0.0
            t1
        elseif r0 < 0.0 < r1
            _direct_brent(_Vern9OdeSFLResidual(ws, t0, t1, h, v_t0, v_t1, target), t0, t1)
        else
            # Guard rare < 1e-12 sign flips at a knot from Θ=1 polynomial cancellation.
            _direct_brent(_Vern9OdeSFLResidual(ws, t0, t1, h, u_saved[4, lo], u_saved[4, hi], target), t0, t1)
        end

        if t_root == t0 && lo > 1
            _vern9_load_ode_ws_extra!(ws, trace, lo - 1, rhs, params)
            _VERN9_ODE_INTERP!(ws.out, 1.0, t0 - ts[lo-1], ws.y0, ws.y1, ws.k_vec, ws.ode_cache, nothing, Val{0}, nothing)
        else
            Θ_root = (t_root - t0) / h
            _VERN9_ODE_INTERP!(ws.out, Θ_root, h, ws.y0, ws.y1, ws.k_vec, ws.ode_cache, nothing, Val{0}, nothing)
        end
        out = ws.out
        samples[i, 1] = t_root
        samples[i, 2] = out[1]
        samples[i, 3] = out[2]
        samples[i, 4] = out[3]
        samples[i, 5] = out[4]
    end
    @inbounds begin
        samples[nt, 1] = ts[n]
        samples[nt, 2] = u_saved[1, n]
        samples[nt, 3] = u_saved[2, n]
        samples[nt, 4] = u_saved[3, n]
        samples[nt, 5] = u_saved[4, n]
    end
    return samples
end

# Self-contained muladd SFL sampler (automatic fallback if OrdinaryDiffEqVerner._ode_interpolant! changes).
function _direct_sample_sfl_self!(
    samples::Matrix{Float64},
    trace::_DirectVern9Trace,
    rhs::F,
    params,
    theta_nodes
)::Matrix{Float64} where {F}
    n = trace.nsteps + 1
    ts = trace.ts
    sfl = trace.sfl
    u_saved = trace.u_saved
    sfl_end = @inbounds sfl[n]
    sfl_view = @view sfl[1:n]
    nt = length(theta_nodes)

    @inbounds for i in 1:(nt-1)
        x = Float64(theta_nodes[i])
        if x <= 0.0
            samples[i, 1] = ts[1]
            samples[i, 2] = u_saved[1, 1]
            samples[i, 3] = u_saved[2, 1]
            samples[i, 4] = u_saved[3, 1]
            samples[i, 5] = u_saved[4, 1]
            continue
        elseif x >= 1.0
            samples[i, 1] = ts[n]
            samples[i, 2] = u_saved[1, n]
            samples[i, 3] = u_saved[2, n]
            samples[i, 4] = u_saved[3, n]
            samples[i, 5] = u_saved[4, n]
            continue
        end
        target = x * sfl_end
        hi = clamp(searchsortedfirst(sfl_view, target), 2, n)
        lo = hi - 1
        flo = sfl[lo] - target
        fhi = sfl[hi] - target
        if flo == 0.0
            samples[i, 1] = ts[lo]
            samples[i, 2] = u_saved[1, lo]
            samples[i, 3] = u_saved[2, lo]
            samples[i, 4] = u_saved[3, lo]
            samples[i, 5] = u_saved[4, lo]
            continue
        elseif fhi == 0.0
            samples[i, 1] = ts[hi]
            samples[i, 2] = u_saved[1, hi]
            samples[i, 3] = u_saved[2, hi]
            samples[i, 4] = u_saved[3, hi]
            samples[i, 5] = u_saved[4, hi]
            continue
        end
        flo < 0.0 < fhi || error("sfl_sample_time: SFL integral is not monotone across a solver step (x = $x)")
        _vern9_materialize_extra!(trace, lo, rhs, params)
        t_root = _direct_brent(_Vern9SFLResidual(trace, lo, target), ts[lo], ts[hi])
        u_root = _vern9_interp_all(trace, lo, t_root)
        samples[i, 1] = t_root
        samples[i, 2] = u_root[1]
        samples[i, 3] = u_root[2]
        samples[i, 4] = u_root[3]
        samples[i, 5] = u_root[4]
    end
    @inbounds begin
        samples[nt, 1] = ts[n]
        samples[nt, 2] = u_saved[1, n]
        samples[nt, 3] = u_saved[2, n]
        samples[nt, 4] = u_saved[3, n]
        samples[nt, 5] = u_saved[4, n]
    end
    return samples
end

# Sample a completed `_DirectVern9Trace` at prescribed SFL angles `theta_nodes` into `samples`.
function _direct_sample_sfl!(
    samples::Matrix{Float64},
    trace::_DirectVern9Trace,
    rhs::F,
    params,
    theta_nodes;
    use_ode_interp::Bool=true,
    has_ode_interp::Bool=_VERN9_HAS_ODE_INTERP
)::Matrix{Float64} where {F}
    if use_ode_interp
        if has_ode_interp
            return _direct_sample_sfl_ode!(samples, trace, rhs, params, theta_nodes)
        end
        @warn "OrdinaryDiffEqVerner._ode_interpolant! is unavailable; falling back to the self-contained Verner-9 dense evaluator (may differ by >1e-10 near Θ = 1)" maxlog = 1
    end
    return _direct_sample_sfl_self!(samples, trace, rhs, params, theta_nodes)
end

# A failed solve returns a truncated trace instead of throwing; check both retcode and that
# the field line reached η = 2π.
function _direct_check_solution(trace::_DirectVern9Trace, psifac::Float64)
    if trace.retcode !== :Success
        error(
            "direct_fieldline_int: field-line integration failed at psifac = " *
            "$(@sprintf("%.6f", psifac)) (retcode $(trace.retcode)); the flux surface did not " *
            "close. This usually means psihigh is too close to the separatrix for the " *
            "equilibrium grid to resolve."
        )
    end
    t_end = trace.ts[trace.nsteps+1]
    if !isapprox(t_end, 2π; atol=1e-8)
        error(
            "direct_fieldline_int: field-line integration at psifac = " *
            "$(@sprintf("%.6f", psifac)) stopped at eta = $(@sprintf("%.6f", t_end)) " *
            "instead of 2*pi; the flux surface did not close."
        )
    end
    return nothing
end

const _DIRECT_REINIT_HITS = Threads.Atomic{Int}(0)
_reset_direct_reinit_hits!() = (_DIRECT_REINIT_HITS[] = 0)

"""
    _DirectTraceWorker

Per-worker reusable state of the pooled direct field-line tracer: a reusable `_DirectVern9Trace`
stage/trajectory buffer, its parameters and working field buffer, and the output/θ-fit buffers
`equilibrium_solver` writes through. Allocated once per worker and reused across surfaces; never
shared between workers.

## Fields

  - `trace`: reusable `_DirectVern9Trace` dense-stage and trajectory buffer
  - `initialized`: whether this worker has already traced at least one surface (tracks reuse hits)
  - `params`: `FieldLineDerivParams` with per-worker field workspace and sticky interpolation hints
  - `bfield`: `DirectBField` at the start point of the current surface (carries F and P at ψ₀)
  - `ff_col4`: reusable column-4 θ-fit buffer for `_store_surface!`
  - `samples`: reusable `(mtheta + 1, 5)` surface sample matrix
"""
mutable struct _DirectTraceWorker{P<:FieldLineDerivParams}
    trace::_DirectVern9Trace
    initialized::Bool
    params::P
    bfield::DirectBField
    ff_col4::Vector{Float64}
    samples::Matrix{Float64}
end

function _direct_trace_worker(raw_profile::DirectRunInput, ro::Float64, zo::Float64, mtheta::Int)
    cfg = raw_profile.config
    sq_in_deriv = deriv1(raw_profile.sq_in)
    params = FieldLineDerivParams(ro, zo, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio,
        cfg.power_bp, cfg.power_b, cfg.power_r, cfg.power_rc, DirectBField(),
        (Ref(1), Ref(1)), Ref(1))
    return _DirectTraceWorker(_DirectVern9Trace(256), false, params, DirectBField(),
        Vector{Float64}(undef, mtheta + 1), Matrix{Float64}(undef, mtheta + 1, 5))
end

# Shared trace + SFL sampling path used by both pooled `_direct_trace_surface!` and standalone `direct_fieldline_int`.
function _direct_vern9_trace_and_sample!(
    trace::_DirectVern9Trace,
    samples::Matrix{Float64},
    u0::SVector{4,Float64},
    params::FieldLineDerivParams,
    psifac::Float64,
    rtol::Float64,
    theta_nodes
)::Matrix{Float64}
    _direct_vern9_solve!(trace, _direct_fieldline_rhs, u0, (0.0, 2π), params;
        reltol=rtol, abstol=equil_abstol(rtol), dt=2π / 200, refine=_direct_vern9_refine_rfac)
    _direct_check_solution(trace, psifac)
    return _direct_sample_sfl!(samples, trace, _direct_fieldline_rhs, params, theta_nodes)
end

"""
    _direct_trace_surface!(worker, psifac, raw_profile, ro, zo, rs2, theta_nodes) -> (samples, bfield)

Trace one surface on `worker`, reusing its `_DirectVern9Trace` dense buffers across surfaces.
"""
function _direct_trace_surface!(worker::_DirectTraceWorker, psifac::Float64, raw_profile::DirectRunInput,
    ro::Float64, zo::Float64, rs2::Float64, theta_nodes)
    r, z = _direct_start_point!(worker.bfield, worker.params.sq_in_deriv, psifac, raw_profile, ro, zo, rs2)
    psi0 = worker.bfield.psi
    rtol = raw_profile.config.flux_surface_rtol

    worker.params.psi0[] = psi0
    worker.params.psi_hint[1][] = 1
    worker.params.psi_hint[2][] = 1
    worker.params.sq_hint[] = 1
    u0 = SVector{4,Float64}(0.0, sqrt((r - ro)^2 + (z - zo)^2), 0.0, 0.0)

    nt = length(theta_nodes)
    if size(worker.samples, 1) != nt
        worker.samples = Matrix{Float64}(undef, nt, 5)
    end
    if worker.initialized
        Threads.atomic_add!(_DIRECT_REINIT_HITS, 1)
    else
        worker.initialized = true
    end
    samples = _direct_vern9_trace_and_sample!(worker.trace, worker.samples, u0, worker.params, psifac, rtol, theta_nodes)
    return samples, worker.bfield
end

function _checkout_direct_worker!(pool::Vector{_DirectTraceWorker}, pool_lock::ReentrantLock,
    raw_profile::DirectRunInput, ro::Float64, zo::Float64, mtheta::Int)::_DirectTraceWorker
    worker = lock(pool_lock) do
        isempty(pool) ? nothing : pop!(pool)
    end
    return worker === nothing ? _direct_trace_worker(raw_profile, ro, zo, mtheta) : worker
end

function _checkin_direct_worker!(pool::Vector{_DirectTraceWorker}, pool_lock::ReentrantLock,
    worker::_DirectTraceWorker)
    lock(pool_lock) do
        push!(pool, worker)
    end
    return nothing
end

"""
    direct_fieldline_int(psifac, raw_profile, ro, zo, rs2, theta_nodes) -> (y_out, bfield)

Traces the flux surface `psifac` (ψ_norm) in the geometric angle η from the outboard midplane, refining onto the
surface after every step.

## Arguments

  - `ro`, `zo`: magnetic axis coordinates, in m
  - `rs2`: R of the outboard separatrix crossing, in m
  - `theta_nodes`: straight-fieldline angles (0 to 1) at which to sample the surface

## Returns

  - `y_out`: rows at `theta_nodes` (see `sample_trace_at_sfl_angles`), columns η, ∫dl/Bp, rfac (distance from the axis),
    ∫dl/(R²Bp), ∫jac·dl/Bp
  - `bfield`: the `DirectBField` at the start point
"""
function direct_fieldline_int(psifac::Float64, raw_profile::DirectRunInput, ro::Float64, zo::Float64, rs2::Float64,
    theta_nodes)::Tuple{Matrix{Float64},DirectBField}

    bfield = DirectBField()
    sq_in_deriv = deriv1(raw_profile.sq_in)
    r, z = _direct_start_point!(bfield, sq_in_deriv, psifac, raw_profile, ro, zo, rs2)
    psi0 = bfield.psi

    # Initial state [∫dl/Bp, rfac, ∫dl/(R²Bp), ∫jac·dl/Bp]
    u0 = SVector{4,Float64}(0.0, sqrt((r - ro)^2 + (z - zo)^2), 0.0, 0.0)

    # The ODE right-hand side overwrites its own field buffer, so keep `bfield` at the start point (F, P at ψ₀).
    bfield_ode = DirectBField()
    equil_config = raw_profile.config
    params = FieldLineDerivParams(ro, zo, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio,
        equil_config.power_bp, equil_config.power_b, equil_config.power_r, equil_config.power_rc, bfield_ode,
        (Ref(1), Ref(1)), Ref(1), Ref(psi0))

    trace = _DirectVern9Trace(256)
    samples = Matrix{Float64}(undef, length(theta_nodes), 5)
    _direct_vern9_trace_and_sample!(trace, samples, u0, params, psifac, equil_config.flux_surface_rtol, theta_nodes)
    return samples, bfield
end

@inline function _direct_fieldline_rhs(u::SVector{4,Float64}, params::FieldLineDerivParams, eta::Float64)::SVector{4,Float64}
    rfac = u[2]
    sin_eta, cos_eta = sincos(eta)
    r = params.ro + rfac * cos_eta
    z = params.zo + rfac * sin_eta
    direct_get_bfield!(params.bfield, r, z, params.psi_in, params.sq_in, params.sq_in_deriv, params.psio;
        derivs=1, hint=params.psi_hint, sq_hint=params.sq_hint, need_profile_derivs=false)

    bp = sqrt(params.bfield.br^2 + params.bfield.bz^2)
    bt = params.bfield.f / r
    b = sqrt(bp^2 + bt^2)
    jac = (bp^params.power_bp) * (b^params.power_b) / (r^params.power_r * rfac^params.power_rc)

    # Denominator for d(l_pol)/d(eta) = rfac |B_pol|/denominator
    denominator = params.bfield.bz * cos_eta - params.bfield.br * sin_eta
    if abs(denominator) < 1e-14
        @warn "Denominator in direct_fieldline_der! near zero at eta=$eta."
        return SVector{4,Float64}(1e20, 1e20, 1e20, 1e20)
    end

    # d/dη [∫(dl/Bp)] = 1/|B_P| dl/d(eta) = rfac/denominator
    d1 = rfac / denominator
    # d(rfac)/d(eta) = rfac/denom *( Br cos(eta) + Bz sin(eta) )
    d2 = d1 * (params.bfield.br * cos_eta + params.bfield.bz * sin_eta)
    # d/dη [∫(dl/(R²Bp))]
    d3 = d1 / (r^2)
    # d/dη [∫(jac*dl/Bp)]
    d4 = d1 * jac
    return SVector{4,Float64}(d1, d2, d3, d4)
end

"""
    direct_fieldline_der!(dy, y, params, eta)

Right-hand side of the geometric-angle field-line ODE, with state `y = [∫dl/Bp, rfac, ∫dl/(R²Bp), ∫jac·dl/Bp]` and
independent variable the geometric angle `eta`. Port of Fortran `direct_fl_der`, guarded against a vanishing denominator.
"""
function direct_fieldline_der!(dy, y, params::FieldLineDerivParams, eta)
    d = _direct_fieldline_rhs(SVector{4,Float64}(Float64(y[1]), Float64(y[2]), Float64(y[3]), Float64(y[4])), params, Float64(eta))
    @inbounds begin
        dy[1] = d[1]
        dy[2] = d[2]
        dy[3] = d[3]
        dy[4] = d[4]
    end
    return nothing
end

"""
    direct_refine(rfac, eta, psi0, params) -> Float64

Newton-refines the distance `rfac` from the axis at geometric angle `eta` so the point lies on the
surface ψ = `psi0`. Evaluates ψ and ∇ψ in a single bicubic lookup and mirrors `Roots.Newton`
(`atol = 1e-12 * abs(psi0)`, `rtol = 1e-12`, `maxevals = 50`) without iterator allocations.
"""
function direct_refine(rfac::Float64, eta::Float64, psi0::Float64, params::FieldLineDerivParams)::Float64
    sin_eta, cos_eta = sincos(eta)
    ro = params.ro
    zo = params.zo
    psi_in = params.psi_in
    hint = params.psi_hint

    atol = 1e-12 * abs(psi0)
    rtol = 1e-12
    xatol = eps(Float64)
    xrtol = eps(Float64)

    # Initial Newton step matching Roots.init_state(Roots.Newton(), F, rfac).
    xn0 = rfac
    r0 = ro + xn0 * cos_eta
    z0 = zo + xn0 * sin_eta
    if isfinite(r0) && isfinite(z0)
        val0, (psir0, psiz0) = FastInterpolations.value_gradient(psi_in, (r0, z0); hint=hint)
        fxn0 = val0 - psi0
        dfx0 = psir0 * cos_eta + psiz0 * sin_eta
        Δ = fxn0 / dfx0
    else
        fxn0 = NaN
        Δ = NaN
    end
    xn1 = xn0 - Δ

    # Already an exact zero with a finite non-zero derivative (xn1 == xn0, fxn1 == 0).
    if iszero(fxn0) && iszero(Δ)
        return xn1
    end

    # Loop mirrors Roots.solve! with Roots.Newton() and maxiters = 50 (passed as maxevals = 50).
    ctr = 1
    while true
        # Check non-finite xn1 in Roots.assess_convergence order (NaN before Inf).
        if isnan(xn1)
            u = min(abs(xn0), abs(xn1))
            if abs(xn1 - xn0) <= max(xatol, 2.0 * u * xrtol)
                return xn1
            elseif abs(fxn0) <= max(atol, abs(xn0) * rtol)
                return xn0
            else
                throw(Roots.ConvergenceFailed("Algorithm failed to converge"))
            end
        elseif isinf(xn1)
            throw(Roots.ConvergenceFailed("Algorithm failed to converge"))
        end

        r1 = ro + xn1 * cos_eta
        z1 = zo + xn1 * sin_eta
        val1 = psi_in((r1, z1); hint=hint)
        fxn1 = val1 - psi0

        if iszero(fxn1)
            return xn1
        elseif isnan(fxn1)
            u = min(abs(xn0), abs(xn1))
            if abs(xn1 - xn0) <= max(xatol, 2.0 * u * xrtol)
                return xn1
            elseif abs(fxn0) <= max(atol, abs(xn0) * rtol)
                return xn0
            else
                throw(Roots.ConvergenceFailed("Algorithm failed to converge"))
            end
        elseif isinf(fxn1)
            throw(Roots.ConvergenceFailed("Algorithm failed to converge"))
        elseif abs(fxn1) <= max(atol, abs(xn1) * rtol)
            return xn1
        elseif isapprox(xn0, xn1; atol=xatol, rtol=xrtol)
            # Roots.decide_convergence(:x_converged) with strict = false checks a relaxed residual.
            if abs(fxn1) <= cbrt(max(atol, abs(xn1) * rtol))
                return xn1
            else
                throw(Roots.ConvergenceFailed("Algorithm failed to converge"))
            end
        end

        # Another step is needed: evaluate gradient at the current point (hint is already on cell).
        _, (psir1, psiz1) = FastInterpolations.value_gradient(psi_in, (r1, z1); hint=hint)
        dfx1 = psir1 * cos_eta + psiz1 * sin_eta
        Δ = fxn1 / dfx1

        if ctr > 50 || iszero(Δ) || isnan(Δ) || isinf(Δ)
            # Roots.decide_convergence(:not_converged) with strict = false.
            tol_f = cbrt(max(atol, abs(xn1) * rtol))
            tol_x = sqrt(sqrt(sqrt(max(xatol, abs(xn1) * xrtol))))
            if abs(fxn1) <= tol_f && abs(xn1 - xn0) <= tol_x
                return xn1
            else
                throw(Roots.ConvergenceFailed("Algorithm failed to converge"))
            end
        end

        xn0 = xn1
        xn1 = xn1 - Δ
        fxn0 = fxn1
        ctr += 1
    end
end

"""
    equilibrium_solver(raw_profile, fieldline_int=direct_fieldline_int; override_psi_nodes=nothing) -> PlasmaEquilibrium

Direct equilibrium driver: locates the axis, traces each flux surface with `fieldline_int`, and builds the profile,
`rzphi` coordinate and `eqfun` splines in straight-fieldline coordinates.

## Arguments

  - `fieldline_int`: flux-surface tracer, called as `fieldline_int(psifac, raw_profile, ro, zo, rs2, theta_nodes) -> (y_out, bfield)`
    with `y_out` sampled at `theta_nodes` through `sample_trace_at_sfl_angles`
  - `override_psi_nodes`: explicit ψ grid used instead of the configured one
"""
function equilibrium_solver(raw_profile::DirectRunInput, fieldline_int=direct_fieldline_int;
    override_psi_nodes::Union{Nothing,Vector{Float64}}=nothing)

    equil_params = raw_profile.config
    psio = raw_profile.psio
    mtheta = equil_params.mtheta
    psilow = equil_params.psilow
    psihigh = raw_profile.psihigh_resolved

    # Locate the magnetic axis and separatrix for the field-line integrations
    ro, zo, _, rs2 = direct_position!(raw_profile)

    psi_nodes = override_psi_nodes === nothing ?
                _build_psi_grid(equil_params, psilow, psihigh) :
                _validate_psi_nodes(override_psi_nodes, psilow, psihigh)
    mpsi = length(psi_nodes) - 1
    theta_nodes = range(0.0, 1.0; length=mtheta + 1)

    ff_x_nodes = collect(theta_nodes)
    # Immutable periodic cubic factorization shared read-only across all surfaces and threads.
    ff_cache = FastInterpolations.CubicSplineCache(ff_x_nodes; bc=PeriodicBC())
    sq_nodes = zeros(Float64, mpsi + 1, 4)
    rzphi_nodes = zeros(Float64, mpsi + 1, mtheta + 1, 4)

    function _store_surface!(ipsi::Int, y_out, bfield, ff_col4::Vector{Float64})
        y_end2 = y_out[end, 2]
        y_end4 = y_out[end, 4]
        f_val = bfield.f

        # Cols 1-3 are exact at the θ knots; only col 4 requires its periodic cubic derivative for the Jacobian.
        @inbounds for itheta in 1:mtheta
            th = ff_x_nodes[itheta]
            rzphi_nodes[ipsi, itheta, 1] = y_out[itheta, 3]^2
            rzphi_nodes[ipsi, itheta, 2] = y_out[itheta, 1] / (2π) - th
            rzphi_nodes[ipsi, itheta, 3] = f_val * (y_out[itheta, 4] - th * y_end4)
            ff_col4[itheta] = y_out[itheta, 2] / y_end2 - th
        end
        @inbounds begin
            rzphi_nodes[ipsi, mtheta+1, 1] = rzphi_nodes[ipsi, 1, 1]
            rzphi_nodes[ipsi, mtheta+1, 2] = rzphi_nodes[ipsi, 1, 2]
            rzphi_nodes[ipsi, mtheta+1, 3] = rzphi_nodes[ipsi, 1, 3]
            ff_col4[mtheta+1] = ff_col4[1]  # enforce periodic endpoint
        end

        ff_interp = cubic_interp(ff_cache, ff_col4)
        y4 = ff_interp.y
        z4 = ff_interp.z
        @inbounds for itheta in 1:mtheta
            h = ff_x_nodes[itheta+1] - ff_x_nodes[itheta]
            inv_h = inv(h)
            wyL = -inv_h
            wyR = inv_h
            inv_2h = inv_h * 0.5
            h_div6 = h * (1.0 / 6.0)
            wzL = -(h * h) * inv_2h + h_div6
            wzR = -h_div6
            # Unfused parentheses match CubicSeriesInterpolant(..., deriv=DerivOp(1)) bit-for-bit across FMA/generic.
            dcol4 = wyR * y4[itheta+1] + (wyL * y4[itheta] + (wzR * z4[itheta+1] + wzL * z4[itheta]))
            rzphi_nodes[ipsi, itheta, 4] = (1.0 + dcol4) * y_end2 * 2π * psio
        end
        @inbounds rzphi_nodes[ipsi, mtheta+1, 4] = rzphi_nodes[ipsi, 1, 4]

        sq_nodes[ipsi, 1] = f_val * 2π
        sq_nodes[ipsi, 2] = bfield.p
        sq_nodes[ipsi, 3] = y_end2 * 2π * psio
        sq_nodes[ipsi, 4] = y_end4 * f_val / (2π)
        return nothing
    end

    function _trace_surface!(ipsi::Int)
        # Every tracer returns the surface sampled at theta_nodes, so all surfaces share SFL abscissae.
        y_out, bfield = fieldline_int(psi_nodes[ipsi], raw_profile, ro, zo, rs2, theta_nodes)
        _store_surface!(ipsi, y_out, bfield, Vector{Float64}(undef, mtheta + 1))
        return nothing
    end

    # Built-in tracers own all per-surface state (DirectBField, hint refs, buffers) and are
    # thread-safe; custom caller-supplied tracers run serially in original order so stateful
    # buffers cannot race.
    if fieldline_int === direct_fieldline_int
        # Reuse one integrator per worker across surfaces; `Threads.@threads :greedy` migrates tasks
        # between threads, so workers are checked out of a lock-guarded local pool, never keyed by thread id.
        pool = _DirectTraceWorker[]
        pool_lock = ReentrantLock()
        function _trace_surface_pooled!(ipsi::Int)
            worker = _checkout_direct_worker!(pool, pool_lock, raw_profile, ro, zo, mtheta)
            ok = false
            try
                y_out, bfield = _direct_trace_surface!(worker, psi_nodes[ipsi], raw_profile, ro, zo, rs2, theta_nodes)
                _store_surface!(ipsi, y_out, bfield, worker.ff_col4)
                ok = true
            finally
                ok && _checkin_direct_worker!(pool, pool_lock, worker)
            end
            return nothing
        end
        if Utilities._use_threads()
            Threads.@threads :greedy for ipsi in 1:(mpsi+1)
                _trace_surface_pooled!(ipsi)
            end
        else
            for ipsi in (mpsi+1):-1:1
                _trace_surface_pooled!(ipsi)
            end
        end
    elseif fieldline_int === arclength_fieldline_int && Utilities._use_threads()
        Threads.@threads :greedy for ipsi in 1:(mpsi+1)
            _trace_surface!(ipsi)
        end
    else
        for ipsi in (mpsi+1):-1:1
            _trace_surface!(ipsi)
        end
    end

    # Temporary splines for q0 extrapolation and optional newq0 revision
    profiles = ProfileSplines(
        psi_nodes,
        sq_nodes[:, 1],  # F * 2π
        sq_nodes[:, 2],  # P * μ₀
        sq_nodes[:, 3],  # dV/dψ
        sq_nodes[:, 4]   # q
    )
    # q(0) by linear extrapolation from innermost surface
    q0 = profiles.q_spline.y[1] - profiles.q_deriv(psi_nodes[1]; hint=Ref(1)) * psi_nodes[1]
    if q0 <= 0.0
        @warn "q0 extrapolation to axis gives q0 = $(@sprintf("%.3f", q0)) ≤ 0 — likely a spline artifact from psilow being too large; check psilow or use newq0 to override."
    end
    newq0 = equil_params.newq0
    if newq0 != 0.0
        @info "Revising q-profile for newq0 = $(@sprintf("%.3f", newq0))"
        f0 = profiles.F_spline.y[1] - profiles.F_deriv(psi_nodes[1]; hint=Ref(1)) * psi_nodes[1]
        f0fac = f0^2 * ((newq0 / q0)^2 - 1.0)
        for i in 1:(mpsi+1)
            ffac = sqrt(1.0 + f0fac / profiles.F_spline.y[i]^2)
            sq_nodes[i, 1] *= ffac
            sq_nodes[i, 4] *= ffac
            rzphi_nodes[i, :, 3] .*= ffac
        end
        profiles = ProfileSplines(
            psi_nodes,
            sq_nodes[:, 1],  # F * 2π
            sq_nodes[:, 2],  # P * μ₀
            sq_nodes[:, 3],  # dV/dψ
            sq_nodes[:, 4]   # q
        )
    end

    rzphi_xs = psi_nodes
    # rzphi_ys is a materialized Vector (not the Range) so PlasmaEquilibrium can index it directly
    rzphi_ys = collect(theta_nodes)

    grid2d = (rzphi_xs, theta_nodes)
    opts2d = (bc=(CubicFit(), PeriodicBC()), extrap=(ExtendExtrap(), WrapExtrap()))

    # Snap periodic endpoint: ff_interp evaluation at theta_nodes[end] may drift by machine eps from theta_nodes[1]
    @views rzphi_nodes[:, end, :] .= rzphi_nodes[:, 1, :]

    rzphi_rsquared = cubic_interp(grid2d, rzphi_nodes[:, :, 1]; opts2d...)
    rzphi_offset = cubic_interp(grid2d, rzphi_nodes[:, :, 2]; opts2d...)
    rzphi_nu = cubic_interp(grid2d, rzphi_nodes[:, :, 3]; opts2d...)
    rzphi_jac = cubic_interp(grid2d, rzphi_nodes[:, :, 4]; opts2d...)

    eqfun_B, eqfun_metric1, eqfun_metric2 = _eqfun_from_geometry(
        profiles, rzphi_rsquared, rzphi_offset, rzphi_nu, rzphi_jac, ro, psio, grid2d, opts2d)

    geometry = compute_geometry_profiles(rzphi_xs, rzphi_ys,
        rzphi_rsquared, rzphi_offset, rzphi_jac, ro)

    params = EquilibriumParameters()
    params.bt_sign = raw_profile.bt_sign
    params.ip_sign = raw_profile.ip_sign
    params.psihigh_resolved = psihigh

    return PlasmaEquilibrium(raw_profile.config, params, profiles, geometry,
        rzphi_xs, rzphi_ys,
        rzphi_rsquared, rzphi_offset, rzphi_nu, rzphi_jac,
        eqfun_B, eqfun_metric1, eqfun_metric2,
        ro, zo, psio)
end

# Reuse the processed geometry when restoring a frozen equilibrium snapshot.
function _eqfun_from_geometry(profiles, rzphi_rsquared, rzphi_offset, rzphi_nu, rzphi_jac, ro, psio, grid2d, opts2d)
    mpsi = length(grid2d[1]) - 1
    theta_nodes = grid2d[2]
    mtheta = length(theta_nodes) - 1
    eqfun_fs_nodes = Array{Float64,3}(undef, mpsi + 1, mtheta + 1, 3)

    # partials indexing: [1,:,:] = f, [2,:,:] = ∂f/∂x, [3,:,:] = ∂f/∂y, [4,:,:] = ∂²f/∂x∂y
    p_r2 = rzphi_rsquared.nodal_derivs.partials
    p_off = rzphi_offset.nodal_derivs.partials
    p_nu = rzphi_nu.nodal_derivs.partials
    p_jac = rzphi_jac.nodal_derivs.partials
    q_y = profiles.q_spline.y
    F_y = profiles.F_spline.y

    @inbounds for ipsi in 1:(mpsi+1)
        q = q_y[ipsi]
        f_val = F_y[ipsi]
        for itheta in 1:(mtheta+1)
            theta_norm = theta_nodes[itheta]
            f1 = p_r2[1, ipsi, itheta]
            f2 = p_off[1, ipsi, itheta]
            jacfac = p_jac[1, ipsi, itheta]
            fx1 = p_r2[2, ipsi, itheta]
            fx2 = p_off[2, ipsi, itheta]
            fx3 = p_nu[2, ipsi, itheta]
            fy1 = p_r2[3, ipsi, itheta]
            fy2 = p_off[3, ipsi, itheta]
            fy3 = p_nu[3, ipsi, itheta]

            rfac = sqrt(max(0.0, f1))  # guard against spline overshoot near separatrix
            eta = 2π * (theta_norm + f2)
            r = ro + rfac * cos(eta)

            v11 = (rfac > 0) ? fx1 / (2.0 * rfac) : 0.0  # 1/(2rfac) * d(rfac)/d(psi_norm)
            v12 = fx2 * 2π * rfac                        # 2π*rfac * d(eta)/d(psi_norm)
            v13 = fx3 * r                                # r * d(phi_s)/d(psi_norm)
            v21 = (rfac > 0) ? fy1 / (2.0 * rfac) : 0.0  # 1/(2rfac) d(rfac)/d(theta_new)
            v22 = (1.0 + fy2) * 2π * rfac                # 2π*rfac * d(eta)/d(theta_new)
            v23 = fy3 * r                                # r * d(phi_s)/d(theta_new)
            v33 = 2π * r
            w11 = (jacfac != 0) ? (1.0 + fy2) * (2π)^2 * rfac * r / jacfac : 0.0
            w12 = (jacfac * rfac != 0) ? -fy1 * π * r / (rfac * jacfac) : 0.0
            delpsi_norm = sqrt(w11^2 + w12^2)
            modB = sqrt(((2π * psio * delpsi_norm)^2 + f_val^2) / (2π * r)^2)

            eqfun_fs_nodes[ipsi, itheta, 1] = modB
            denom = jacfac * modB^2
            if abs(denom) > 1e-20
                numerator_2 = dot(SVector(v11, v12, v13), SVector(v21, v22, v23)) + q * v33 * v13  # gyrokinetic C1
                eqfun_fs_nodes[ipsi, itheta, 2] = numerator_2 / denom
                numerator_3 = v23 * v33 + q * v33^2                                # gyrokinetic C2
                eqfun_fs_nodes[ipsi, itheta, 3] = numerator_3 / denom
            else
                eqfun_fs_nodes[ipsi, itheta, 2] = 0.0
                eqfun_fs_nodes[ipsi, itheta, 3] = 0.0
            end
        end
    end

    @views eqfun_fs_nodes[:, end, :] .= eqfun_fs_nodes[:, 1, :]

    eqfun_B = cubic_interp(grid2d, eqfun_fs_nodes[:, :, 1]; opts2d...)
    eqfun_metric1 = cubic_interp(grid2d, eqfun_fs_nodes[:, :, 2]; opts2d...)
    eqfun_metric2 = cubic_interp(grid2d, eqfun_fs_nodes[:, :, 3]; opts2d...)

    return eqfun_B, eqfun_metric1, eqfun_metric2
end
