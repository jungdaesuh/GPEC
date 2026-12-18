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

# A failed solve returns a truncated solution instead of throwing; check both the retcode and
# that the field line reached η = 2π, since a callback can end it early and still report Success.
function _direct_check_solution(sol, psifac::Float64)
    if sol.retcode != ReturnCode.Success
        error(
            "direct_fieldline_int: field-line integration failed at psifac = " *
            "$(@sprintf("%.6f", psifac)) (retcode $(sol.retcode)); the flux surface did not " *
            "close. This usually means psihigh is too close to the separatrix for the " *
            "equilibrium grid to resolve."
        )
    end
    if !isapprox(sol.t[end], 2π; atol=1e-8)
        error(
            "direct_fieldline_int: field-line integration at psifac = " *
            "$(@sprintf("%.6f", psifac)) stopped at eta = $(@sprintf("%.6f", sol.t[end])) " *
            "instead of 2*pi; the flux surface did not close."
        )
    end
    return nothing
end

# Fill the first n rows of the (>=n, 5) trace matrix from the solver steps, growing capacity only when needed.
function _direct_fill_y_out!(y_out::Matrix{Float64}, sol)
    n = length(sol.t)
    if size(y_out, 1) < n
        y_out = Matrix{Float64}(undef, max(n, 2 * size(y_out, 1)), 5)
    end
    @inbounds for k in 1:n
        y_out[k, 1] = sol.t[k]
        u = sol.u[k]
        y_out[k, 2] = u[1]
        y_out[k, 3] = u[2]
        y_out[k, 4] = u[3]
        y_out[k, 5] = u[4]
    end
    return y_out, n
end

@inline _direct_state_row(u, eta, _) = (eta, u[1], u[2], u[3], u[4])

_direct_always_true(u, t, integrator) = true
function _direct_refine_affect!(integrator)
    p = integrator.p
    integrator.u[2] = direct_refine(integrator.u[2], integrator.t, p.psi0[], p)
    return nothing
end
const _DIRECT_REFINE_CALLBACK = DiscreteCallback(_direct_always_true, _direct_refine_affect!; save_positions=(true, false))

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

const _DIRECT_REINIT_HITS = Threads.Atomic{Int}(0)
_reset_direct_reinit_hits!() = (_DIRECT_REINIT_HITS[] = 0)

"""
    _DirectTraceWorker

Per-worker reusable state of the pooled direct field-line tracer: one in-place `Vern9` integrator,
its parameters and working field buffer, the start/label buffers, and the θ-fit column-4 buffer
`equilibrium_solver` writes through. Allocated once per worker and reused across surfaces; never
shared between workers.
"""
mutable struct _DirectTraceWorker
    integrator::Any
    params::FieldLineDerivParams
    bfield::DirectBField
    u0::Vector{Float64}
    u_tmp::Vector{Float64}
    ff_col4::Vector{Float64}
    y_out::Matrix{Float64}
    samples::Matrix{Float64}
end

function _direct_trace_worker(raw_profile::DirectRunInput, ro::Float64, zo::Float64, mtheta::Int)
    cfg = raw_profile.config
    sq_in_deriv = deriv1(raw_profile.sq_in)
    params = FieldLineDerivParams(ro, zo, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio,
        cfg.power_bp, cfg.power_b, cfg.power_r, cfg.power_rc, DirectBField(),
        (Ref(1), Ref(1)), Ref(1))
    return _DirectTraceWorker(nothing, params, DirectBField(), zeros(Float64, 4), zeros(Float64, 4),
        Vector{Float64}(undef, mtheta + 1), Matrix{Float64}(undef, 0, 5), Matrix{Float64}(undef, mtheta + 1, 5))
end

# Function barrier: `integ` is concretely typed here even though the worker's field is `Any`.
function _solve_and_sample_direct!(integ, worker::_DirectTraceWorker, psifac::Float64, theta_nodes,
    do_reinit::Bool)
    if do_reinit
        reinit!(integ, worker.u0; t0=0.0, tf=2π, erase_sol=true, reset_dt=false)
        integ.dt = 2π / 200
        solve!(integ)
        Threads.atomic_add!(_DIRECT_REINIT_HITS, 1)
    else
        solve!(integ)
    end
    sol = integ.sol
    _direct_check_solution(sol, psifac)
    y_out, n = _direct_fill_y_out!(worker.y_out, sol)
    worker.y_out = y_out
    samples = _sample_trace_at_sfl_angles!(sol, worker.y_out, n, 4, theta_nodes,
        _direct_state_row, worker.u_tmp, worker.samples)
    return samples, worker.bfield
end

"""
    _direct_trace_surface!(worker, psifac, raw_profile, ro, zo, rs2, theta_nodes) -> (samples, bfield)

Trace one surface on `worker`, initializing its integrator on first use and reinitializing it afterwards.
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
    worker.u0[1] = 0.0
    worker.u0[2] = sqrt((r - ro)^2 + (z - zo)^2)
    worker.u0[3] = 0.0
    worker.u0[4] = 0.0

    if worker.integrator === nothing
        prob = ODEProblem{true,OrdinaryDiffEq.SciMLBase.FullSpecialize}(
            direct_fieldline_der!, worker.u0, (0.0, 2π), worker.params)
        # Dense output so the surface can be sampled at prescribed SFL angles between solver steps.
        worker.integrator = init(prob, Vern9(); callback=_DIRECT_REFINE_CALLBACK, reltol=rtol,
            abstol=equil_abstol(rtol), dt=2π / 200, adaptive=true, dense=true)
        return _solve_and_sample_direct!(worker.integrator, worker, psifac, theta_nodes, false)
    else
        return _solve_and_sample_direct!(worker.integrator, worker, psifac, theta_nodes, true)
    end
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
    u0 = zeros(Float64, 4)
    u0[2] = sqrt((r - ro)^2 + (z - zo)^2)

    # The ODE right-hand side overwrites its own field buffer, so keep `bfield` at the start point (F, P at ψ₀).
    bfield_ode = DirectBField()
    equil_config = raw_profile.config
    params = FieldLineDerivParams(ro, zo, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio,
        equil_config.power_bp, equil_config.power_b, equil_config.power_r, equil_config.power_rc, bfield_ode,
        (Ref(1), Ref(1)), Ref(1), Ref(psi0))

    prob = ODEProblem{true,OrdinaryDiffEq.SciMLBase.FullSpecialize}(
        direct_fieldline_der!, u0, (0.0, 2π), params)
    # Dense output so the surface can be sampled at prescribed SFL angles between solver steps.
    rtol = equil_config.flux_surface_rtol
    sol = solve(prob, Vern9(); callback=_DIRECT_REFINE_CALLBACK, reltol=rtol, abstol=equil_abstol(rtol),
        dt=2π / 200, adaptive=true, dense=true)

    _direct_check_solution(sol, psifac)
    y_out, n = _direct_fill_y_out!(Matrix{Float64}(undef, 0, 5), sol)
    # State is [∫dl/Bp, rfac, ∫dl/(R²Bp), ∫jac·dl/Bp] and the integration variable is η itself.
    return _sample_trace_at_sfl_angles!(sol, y_out, n, 4, theta_nodes,
        _direct_state_row, zeros(Float64, 4), nothing), bfield
end

"""
    direct_fieldline_der!(dy, y, params, eta)

Right-hand side of the geometric-angle field-line ODE, with state `y = [∫dl/Bp, rfac, ∫dl/(R²Bp), ∫jac·dl/Bp]` and
independent variable the geometric angle `eta`. Port of Fortran `direct_fl_der`, guarded against a vanishing denominator.
"""
function direct_fieldline_der!(dy, y, params::FieldLineDerivParams, eta)

    sin_eta, cos_eta = sincos(eta)
    r = params.ro + y[2] * cos_eta
    z = params.zo + y[2] * sin_eta
    direct_get_bfield!(params.bfield, r, z, params.psi_in, params.sq_in, params.sq_in_deriv, params.psio;
        derivs=1, hint=params.psi_hint, sq_hint=params.sq_hint, need_profile_derivs=false)

    bp = sqrt(params.bfield.br^2 + params.bfield.bz^2)
    bt = params.bfield.f / r
    b = sqrt(bp^2 + bt^2)
    rfac = y[2]
    jac = (bp^params.power_bp) * (b^params.power_b) / (r^params.power_r * rfac^params.power_rc)

    # Denominator for d(l_pol)/d(eta) = rfac |B_pol|/denominator
    denominator = params.bfield.bz * cos_eta - params.bfield.br * sin_eta
    if abs(denominator) < 1e-14
        fill!(dy, 1e20) # Return large derivatives for solver to handle stiffness
        @warn "Denominator in direct_fieldline_der! near zero at eta=$eta."
        return
    end

    # d/dη [∫(dl/Bp)] = 1/|B_P| dl/d(eta) = rfac/denominator
    dy[1] = y[2] / denominator
    # d(rfac)/d(eta) = rfac/denom *( Br cos(eta) + Bz sin(eta) )
    dy[2] = dy[1] * (params.bfield.br * cos_eta + params.bfield.bz * sin_eta)
    # d/dη [∫(dl/(R²Bp))]
    dy[3] = dy[1] / (r^2)
    # d/dη [∫(jac*dl/Bp)]
    dy[4] = dy[1] * jac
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
            # Unfused sum matches FastInterpolations CubicSeriesInterpolant deriv1 at knots bit-for-bit across targets.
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
