"""
    GaussLegendreRule{N,T}

Allocation-free Gauss–Legendre nodes/weights on the canonical interval [-1, 1].
Stored as `SVector`s so tight loops can index them efficiently.
"""
struct GaussLegendreRule{N,T}
    x::SVector{N,T}
    w::SVector{N,T}
end

@inline function gausslegendre_rule(::Val{N}) where {N}
    x, w = gausslegendre(N) # canonical [-1, 1]
    return GaussLegendreRule{N,Float64}(
        SVector{N,Float64}(ntuple(i -> Float64(x[i]), N)),
        SVector{N,Float64}(ntuple(i -> Float64(w[i]), N))
    )
end

# Precomputed Gauss-Legendre rule
const GL8 = gausslegendre_rule(Val(8))

# Direct axisymmetric construction from coordinates (ν = 0).
PlasmaGeometry(x::Vector{Float64}, z::Vector{Float64}) =
    PlasmaGeometry(x, z, zeros(Float64, length(x)))

"""
    precompute_lagrange_stencils(gaussian_points)

Precompute 5-point Lagrange interpolation stencils for Gaussian quadrature points.

Returns a tuple `(left, right)` where each entry is a Vector of SVector{5,Float64}
containing the stencil weights for points on the left/right panel.
"""
function precompute_lagrange_stencils(gaussian_points::AbstractVector{<:Real})
    stencil_points = SVector(-2, -1, 0, 1, 2)
    npts = length(gaussian_points)
    left = Vector{SVector{5,Float64}}(undef, npts)
    right = Vector{SVector{5,Float64}}(undef, npts)

    for ig in 1:npts
        p_left = -1.0 + gaussian_points[ig]
        p_right = 1.0 + gaussian_points[ig]

        left[ig] = ntuple(5) do i
            xi = stencil_points[i]
            prod(j -> j == i ? 1.0 : (p_left - stencil_points[j]) / (xi - stencil_points[j]), 1:5)
        end |> SVector

        right[ig] = ntuple(5) do i
            xi = stencil_points[i]
            prod(j -> j == i ? 1.0 : (p_right - stencil_points[j]) / (xi - stencil_points[j]), 1:5)
        end |> SVector
    end

    return left, right
end

# Precomputed 5-point Lagrange stencils for the 8-point Gaussian nodes.
const GL8_LAGRANGE_STENCILS = precompute_lagrange_stencils(GL8.x)

# Pre-computed Gauss quadrature constants (_PN_TG02, _PN_WANUMR, _PN_AGAUS, _PN_BGAUS)
# and per-n sinh/cosh cache are defined in PnQuadCache.jl.

# ── Portable SIMD Backend Dispatch (AVX-512F + 4-Wide / Scalar Fallback) ─────

const _Vec8 = NTuple{8,VecElement{Float64}}

struct _AVX512Backend end
struct _PortableBackend end

const _AVX512F_CPU_TARGETS = (
    "znver5", "znver4", "skylake-avx512", "cascadelake", "cooperlake",
    "icelake-client", "icelake-server", "tigerlake", "rocketlake",
    "sapphirerapids", "emeraldrapids", "graniterapids", "cannonlake", "knl", "knm"
)

function _target_supports_avx512f(cpu_target::AbstractString)::Bool
    isempty(cpu_target) && return true
    for spec in split(cpu_target, ';')
        parts = split(strip(spec), ',')
        isempty(parts) && return false
        name = lowercase(strip(parts[1]))
        has_avx512f = (name == "native") || (name in _AVX512F_CPU_TARGETS)
        has_fma = has_avx512f
        for feat in @view(parts[2:end])
            f = lowercase(strip(feat))
            if f == "+avx512f"
                has_avx512f = true
            elseif f == "-avx512f"
                has_avx512f = false
            elseif f == "+fma"
                has_fma = true
            elseif f == "-fma"
                has_fma = false
            end
        end
        (has_avx512f && has_fma) || return false
    end
    return true
end

function _detect_avx512f()::Bool
    @static if Sys.ARCH === :x86_64
        Base.BinaryPlatforms.CPUID.test_cpu_feature(Base.BinaryPlatforms.CPUID.JL_X86_avx512f) || return false
        Base.BinaryPlatforms.CPUID.test_cpu_feature(Base.BinaryPlatforms.CPUID.JL_X86_fma) || return false
        ct_ptr = Base.JLOptions().cpu_target
        ct = ct_ptr == C_NULL ? "native" : unsafe_string(ct_ptr)
        return _target_supports_avx512f(ct)
    else
        return false
    end
end

const _COMPILE_AVX512F = _detect_avx512f()
const _RUNTIME_AVX512F = Ref{Bool}(_COMPILE_AVX512F)

# Number of vectorized kernel ranges entered; the vacuum tests read it (reset first) to prove the
# AVX-512 path ran on real input instead of only the scalar tail.
const _AVX_PAIR_RANGES = Threads.Atomic{Int}(0)

@inline _use_avx512f() = _COMPILE_AVX512F && _RUNTIME_AVX512F[]

@inline _vb8(x::Float64) = ntuple(_ -> VecElement(x), Val(8))
@inline _vload8(v::AbstractVector{Float64}, i0::Int) = ntuple(k -> VecElement(@inbounds v[i0+k-1]), Val(8))
@inline _vtuple8(t::NTuple{32,Float64}, offset::Int) = ntuple(k -> VecElement(@inbounds t[offset+k]), Val(8))

@inline function _vadd8(a::_Vec8, b::_Vec8)
    Base.llvmcall("%r = fadd <8 x double> %0, %1\nret <8 x double> %r", _Vec8, Tuple{_Vec8,_Vec8}, a, b)
end
@inline function _vsub8(a::_Vec8, b::_Vec8)
    Base.llvmcall("%r = fsub <8 x double> %0, %1\nret <8 x double> %r", _Vec8, Tuple{_Vec8,_Vec8}, a, b)
end
@inline function _vmul8(a::_Vec8, b::_Vec8)
    Base.llvmcall("%r = fmul <8 x double> %0, %1\nret <8 x double> %r", _Vec8, Tuple{_Vec8,_Vec8}, a, b)
end
@inline function _vdiv8(a::_Vec8, b::_Vec8)
    Base.llvmcall("%r = fdiv <8 x double> %0, %1\nret <8 x double> %r", _Vec8, Tuple{_Vec8,_Vec8}, a, b)
end
@inline function _vfma8(a::_Vec8, b::_Vec8, c::_Vec8)
    Base.llvmcall(("""
        declare <8 x double> @llvm.fma.v8f64(<8 x double>, <8 x double>, <8 x double>)
        define <8 x double> @entry(<8 x double> %a, <8 x double> %b, <8 x double> %c) alwaysinline {
            %r = call <8 x double> @llvm.fma.v8f64(<8 x double> %a, <8 x double> %b, <8 x double> %c)
            ret <8 x double> %r
        }
    """, "entry"), _Vec8, Tuple{_Vec8,_Vec8,_Vec8}, a, b, c)
end
@inline function _vsqrt8(x::_Vec8)
    Base.llvmcall(("""
        declare <8 x double> @llvm.sqrt.v8f64(<8 x double>)
        define <8 x double> @entry(<8 x double> %x) alwaysinline {
            %r = call <8 x double> @llvm.sqrt.v8f64(<8 x double> %x)
            ret <8 x double> %r
        }
    """, "entry"), _Vec8, Tuple{_Vec8}, x)
end

# 8-wide AVX-512F reciprocal square root: vrsqrt14pd (14-bit) + 2 Newton-Raphson FMA steps (< 0.8 ULP).
@inline function _vrsqrt_exact8(x::_Vec8)
    Base.llvmcall(("""
        declare <8 x double> @llvm.x86.avx512.rsqrt14.pd.512(<8 x double>, <8 x double>, i8)
        declare <8 x double> @llvm.fma.v8f64(<8 x double>, <8 x double>, <8 x double>)
        define <8 x double> @entry(<8 x double> %x) alwaysinline {
            %y0 = call <8 x double> @llvm.x86.avx512.rsqrt14.pd.512(<8 x double> %x, <8 x double> zeroinitializer, i8 -1)
            %cmh0 = insertelement <8 x double> poison, double -5.0e-1, i32 0
            %cmh = shufflevector <8 x double> %cmh0, <8 x double> poison, <8 x i32> zeroinitializer
            %c150 = insertelement <8 x double> poison, double 1.5e0, i32 0
            %c15 = shufflevector <8 x double> %c150, <8 x double> poison, <8 x i32> zeroinitializer
            %c050 = insertelement <8 x double> poison, double 5.0e-1, i32 0
            %c05 = shufflevector <8 x double> %c050, <8 x double> poison, <8 x i32> zeroinitializer
            %mhx = fmul <8 x double> %x, %cmh
            %y02 = fmul <8 x double> %y0, %y0
            %t1 = call <8 x double> @llvm.fma.v8f64(<8 x double> %mhx, <8 x double> %y02, <8 x double> %c15)
            %y1 = fmul <8 x double> %y0, %t1
            %y12 = fmul <8 x double> %y1, %y1
            %r2 = call <8 x double> @llvm.fma.v8f64(<8 x double> %mhx, <8 x double> %y12, <8 x double> %c05)
            %y2 = call <8 x double> @llvm.fma.v8f64(<8 x double> %y1, <8 x double> %r2, <8 x double> %y1)
            ret <8 x double> %y2
        }
    """, "entry"), _Vec8, Tuple{_Vec8}, x)
end

# Split normal positive Float64 vector into integer exponent e and mantissa m in [sqrt(0.5), sqrt(2)).
@inline function _vsplit_exp8(x::_Vec8)
    e = Base.llvmcall("""
        %xi = bitcast <8 x double> %0 to <8 x i64>
        %b0 = insertelement <8 x i64> poison, i64 4604544271217802189, i32 0
        %bias = shufflevector <8 x i64> %b0, <8 x i64> poison, <8 x i32> zeroinitializer
        %s0 = insertelement <8 x i64> poison, i64 52, i32 0
        %sh = shufflevector <8 x i64> %s0, <8 x i64> poison, <8 x i32> zeroinitializer
        %adj = sub <8 x i64> %xi, %bias
        %ei = ashr <8 x i64> %adj, %sh
        %ef = sitofp <8 x i64> %ei to <8 x double>
        ret <8 x double> %ef
    """, _Vec8, Tuple{_Vec8}, x)
    m = Base.llvmcall("""
        %xi = bitcast <8 x double> %0 to <8 x i64>
        %b0 = insertelement <8 x i64> poison, i64 4604544271217802189, i32 0
        %bias = shufflevector <8 x i64> %b0, <8 x i64> poison, <8 x i32> zeroinitializer
        %m0 = insertelement <8 x i64> poison, i64 4503599627370495, i32 0
        %mask = shufflevector <8 x i64> %m0, <8 x i64> poison, <8 x i32> zeroinitializer
        %adj = sub <8 x i64> %xi, %bias
        %mi0 = and <8 x i64> %adj, %mask
        %mi = add <8 x i64> %mi0, %bias
        %mf = bitcast <8 x i64> %mi to <8 x double>
        ret <8 x double> %mf
    """, _Vec8, Tuple{_Vec8}, x)
    return e, m
end

# Full-precision (< 1 ULP) 8-wide natural log for normal x in [1e-15, 0.5].
@inline function _vlog8_exact(x::_Vec8)
    e, m = _vsplit_exp8(x)
    one8 = _vb8(1.0)
    u = _vdiv8(_vsub8(m, one8), _vadd8(m, one8))
    u2 = _vmul8(u, u)
    u4 = _vmul8(u2, u2)
    pe = _vfma8(u4, _vb8(2.0 / 19.0), _vb8(2.0 / 15.0))
    po = _vfma8(u4, _vb8(2.0 / 17.0), _vb8(2.0 / 13.0))
    pe = _vfma8(u4, pe, _vb8(2.0 / 11.0))
    po = _vfma8(u4, po, _vb8(2.0 / 9.0))
    pe = _vfma8(u4, pe, _vb8(2.0 / 7.0))
    po = _vfma8(u4, po, _vb8(2.0 / 5.0))
    pe = _vfma8(u4, pe, _vb8(2.0 / 3.0))
    p = _vfma8(u2, po, pe)
    u3 = _vmul8(u, u2)
    logm = _vadd8(_vfma8(u3, p, u), u)
    # Cody-Waite split of ln(2) for < 1 ULP accuracy across all normal exponents
    r1 = _vfma8(e, _vb8(1.9082149292705877e-10), logm)
    return _vfma8(e, _vb8(0.6931471803691238), r1)
end

@inline function _evalpoly8(x::_Vec8, c::NTuple{19,Float64})
    x2 = _vmul8(x, x)
    pe = _vb8(c[19])
    po = _vb8(c[18])
    @inbounds begin
        pe = _vfma8(x2, pe, _vb8(c[17])); po = _vfma8(x2, po, _vb8(c[16]))
        pe = _vfma8(x2, pe, _vb8(c[15])); po = _vfma8(x2, po, _vb8(c[14]))
        pe = _vfma8(x2, pe, _vb8(c[13])); po = _vfma8(x2, po, _vb8(c[12]))
        pe = _vfma8(x2, pe, _vb8(c[11])); po = _vfma8(x2, po, _vb8(c[10]))
        pe = _vfma8(x2, pe, _vb8(c[9]));  po = _vfma8(x2, po, _vb8(c[8]))
        pe = _vfma8(x2, pe, _vb8(c[7]));  po = _vfma8(x2, po, _vb8(c[6]))
        pe = _vfma8(x2, pe, _vb8(c[5]));  po = _vfma8(x2, po, _vb8(c[4]))
        pe = _vfma8(x2, pe, _vb8(c[3]));  po = _vfma8(x2, po, _vb8(c[2]))
        pe = _vfma8(x2, pe, _vb8(c[1]))
    end
    return _vfma8(x, po, pe)
end

@inline function _vsum8(v::_Vec8)
    return ((v[1].value + v[2].value) + (v[3].value + v[4].value)) + ((v[5].value + v[6].value) + (v[7].value + v[8].value))
end

# ── Compensated diagonal accumulation ────────────────────────────────────────
# A self-surface or cross-surface diagonal subtracts mtheta-3 smooth-kernel terms of magnitude
# O(1..100) that cancel to O(1), so the diagonal is the one matrix entry where naive summation
# loses 4–6e-15. Two-sum (Knuth) keeps the exact rounding residual separately: contiguous
# vector/scalar sweeps accumulate into per-row (sum, compensation) buffers and the final merge
# folds the residuals back in. In the self-surface hot AVX lane loops, the scattered reverse
# `diag[isrc]` contribution is left direct because compensating it inside that inner loop cost
# ~15% of kernel time for no measurable accuracy gain; the cross-parity lane loops compensate
# their `diag_wp` updates directly via `_diag_add!`.

@inline function _two_sum(a::Float64, b::Float64)::Tuple{Float64,Float64}
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)
end

# Neumaier-style accumulation of a running (sum, compensation) pair.
@inline function _compensated_add(sum::Float64, comp::Float64, x::Float64)::Tuple{Float64,Float64}
    s, e = _two_sum(sum, x)
    return s, comp + e
end

# Accumulate one diagonal subtraction into a per-row (sum, compensation) buffer pair.
@inline function _diag_add!(diag::Vector{Float64}, diag_comp::Vector{Float64}, i::Int, x::Float64)
    @inbounds begin
        s, e = _two_sum(diag[i], x)
        diag[i] = s
        diag_comp[i] += e
    end
    return nothing
end

# Fold one (sum, compensation) buffer into the running (sum, compensation) total.
@inline function _diag_merge!(s::Float64, c::Float64, diag::Vector{Float64}, diag_comp::Vector{Float64}, i::Int)::Tuple{Float64,Float64}
    @inbounds begin
        s, c = _compensated_add(s, c, diag[i])
        s, c = _compensated_add(s, c, diag_comp[i])
    end
    return s, c
end

@inline function _vpow_int8(x::_Vec8, n::Int)
    n == 1 && return x
    n == 2 && return _vmul8(x, x)
    n == 3 && return _vmul8(_vmul8(x, x), x)
    return ntuple(k -> VecElement(@inbounds x[k].value^n), Val(8))
end

@inline function _simpson_weight(d::Int, mtheta::Int, dtheta::Float64)
    k = d - 1
    return (dtheta / 3.0) * ((k == 1 || k == mtheta - 3) ? 1.0 : (iseven(k) ? 4.0 : 2.0))
end

@inline function _simpson_weight_vec8(d0::Int, dtheta::Float64)
    w_hi = (4.0 / 3.0) * dtheta
    w_lo = (2.0 / 3.0) * dtheta
    a = isodd(d0) ? w_hi : w_lo
    b = isodd(d0) ? w_lo : w_hi
    return (VecElement(a), VecElement(b), VecElement(a), VecElement(b), VecElement(a), VecElement(b), VecElement(a), VecElement(b))
end

"""
    compute_2D_kernel_matrices!(grad_greenfunction, greenfunction, observer, source, n)

Compute kernels of integral equation for Laplace's equation in a torus.
**WARNING: This kernel only supports closed toroidal walls currently.
The residue calculation needs to be updated for open walls.**

# Arguments

  - `grad_greenfunction`: Gradient Green's function matrix (output)
  - `greenfunction`: Green's function matrix (output)
  - `observer`: Observer geometry struct (PlasmaGeometry or WallGeometry)
  - `source`: Source geometry struct (PlasmaGeometry or WallGeometry)
  - `n`: Toroidal mode number

# Returns

Modifies `grad_greenfunction` and `greenfunction` in place.
Note that greenfunction is zeroed only when the source is plasma;
grad_greenfunction is not zeroed since it fills a different block of the
(2 * mtheta, 2 * mtheta) depending on the source/observer.

# Notes

  - Uses Simpson's rule for integration away from singular points
  - Uses Gaussian quadrature near singular points for improved accuracy
  - Implements analytical singularity removal [Chance Phys. Plasmas 1997 2161]
"""
function compute_2D_kernel_matrices!(
    grad_greenfunction::AbstractMatrix{Float64},
    greenfunction::AbstractMatrix{Float64},
    observer::Union{PlasmaGeometry,WallGeometry},
    source::Union{PlasmaGeometry,WallGeometry},
    n::Int;
    threaded::Bool=true
)

    mtheta = length(observer.x)
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    # Take a view of the corresponding block of the grad_greenfunction
    col_index = (source isa PlasmaGeometry ? 1 : 2)
    row_index = (observer isa PlasmaGeometry ? 1 : 2)
    grad_greenfunction_block = view(
        grad_greenfunction,
        ((row_index-1)*mtheta+1):(row_index*mtheta),
        ((col_index-1)*mtheta+1):(col_index*mtheta)
    )

    # 𝒢ⁿ only needed for plasma as source term (RHS of eqs. 26/27 in Chance 1997)
    populate_greenfunction = source isa PlasmaGeometry
    populate_greenfunction && fill!(greenfunction, 0.0)

    # S₁ᵢ logarithmic correction factors [Chance Phys. Plasmas 1997 2161 eq. 78]
    log_correction_0 = 16.0 * dtheta * (log(2 * dtheta) - 68.0 / 15.0) / 15.0
    log_correction_1 = 128.0 * dtheta * (log(2 * dtheta) - 8.0 / 15.0) / 45.0
    log_correction_2 = 4.0 * dtheta * (7.0 * log(2 * dtheta) - 11.0 / 15.0) / 45.0
    log_correction_array = SVector(log_correction_2, log_correction_1, log_correction_0, log_correction_1, log_correction_2)

    # Precompute the n-dependent prefactor 2√π·Γ(1/2-n) [Chance Phys. Plasmas 1997 2161 eq. 40]
    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    # Set up periodic splines used for off-grid Gaussian quadrature points
    spline_x = cubic_interp(theta_grid, source.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_z = cubic_interp(theta_grid, source.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_x = deriv1(spline_x)
    d1_spline_z = deriv1(spline_z)

    # Precompute 5-point Lagrange stencils for the 8-point Gaussian nodes.
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    # Source derivatives on the grid for the Simpson sum; the off-grid Gaussian points use the splines directly
    dx_dtheta_grid = Vector{Float64}(undef, mtheta)
    dz_dtheta_grid = Vector{Float64}(undef, mtheta)
    d1_spline_x(dx_dtheta_grid, theta_grid)
    d1_spline_z(dz_dtheta_grid, theta_grid)

    x_obs_all, z_obs_all = observer.x, observer.z
    x_src_all, z_src_all = source.x, source.z
    self_block = observer === source
    use_threads = threaded && Utilities._use_threads()

    # Singular 8-point Gaussian quadrature on row j; rows are disjoint.
    @inline function singular_row!(j::Int)
        x_obs, z_obs, theta_obs = x_obs_all[j], z_obs_all[j], theta_grid[j]
        sing_idx = (
            mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
            mod1(j + 1, mtheta), mod1(j + 2, mtheta)
        )
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_x(theta_gauss0)
                dx_dtheta_gauss = d1_spline_x(theta_gauss0)
                z_gauss = spline_z(theta_gauss0)
                dz_dtheta_gauss = d1_spline_z(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_dtheta_gauss, dz_dtheta_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta

                if populate_greenfunction
                    if observer isa PlasmaGeometry
                        G_n += log((theta_obs - theta_gauss)^2) / x_obs
                    end
                    @inbounds for stencil_idx in 1:5
                        greenfunction[j, sing_idx[stencil_idx]] += G_n * stencil[stencil_idx] * (wgauss * inv_2pi)
                    end
                end

                @inbounds for stencil_idx in 1:5
                    grad_greenfunction_block[j, sing_idx[stencil_idx]] += gradG_n * stencil[stencil_idx] * wgauss
                end
                grad_greenfunction_block[j, j] -= gradG_0 * wgauss
            end
        end

        if populate_greenfunction && observer isa PlasmaGeometry
            @inbounds for stencil_idx in 1:5
                greenfunction[j, sing_idx[stencil_idx]] -= log_correction_array[stencil_idx] * inv_2pi / x_obs
            end
        end
        return nothing
    end

    @inline function simpson_nonself_row!(j::Int)
        x_obs, z_obs = x_obs_all[j], z_obs_all[j]
        @inbounds for k in 1:(mtheta-3)
            isrc = mod1(j + 1 + k, mtheta)
            G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_src_all[isrc], z_src_all[isrc], dx_dtheta_grid[isrc], dz_dtheta_grid[isrc], n; gamma_prefactor, pn_cache)
            wsimpson = dtheta / 3 * ((k == 1 || k == mtheta - 3) ? 1 : (iseven(k) ? 4 : 2))
            populate_greenfunction && (greenfunction[j, isrc] += G_n * (wsimpson * inv_2pi))
            grad_greenfunction_block[j, isrc] += gradG_n * wsimpson
            grad_greenfunction_block[j, j] -= gradG_0 * wsimpson
        end
        return nothing
    end

    if !self_block
        # Each row owns its output, so the nonsingular and singular phases thread together.
        # Dynamic scheduling without threadid()-indexed scratch remains safe when nested inside outer @threads.
        if use_threads
            Threads.@threads for j in 1:mtheta
                simpson_nonself_row!(j)
                singular_row!(j)
            end
        else
            for j in 1:mtheta
                simpson_nonself_row!(j)
                singular_row!(j)
            end
        end
    else
        # Phase 1: every unordered pair is evaluated once, producing both ordered contributions.
        # The diagonal depends on both directions, so accumulate into per-chunk buffers (indexed by
        # chunk ID, not threadid(), and using default :dynamic scheduling so nested @threads is safe).
        nt = use_threads ? min(Threads.nthreads(), mtheta) : 1
        diag_bufs = [zeros(Float64, mtheta) for _ in 1:nt]
        diag_comp_bufs = [zeros(Float64, mtheta) for _ in 1:nt]
        half = fld(mtheta, 2)
        maxd = iseven(mtheta) ? half - 1 : half

        @inline function self_pair!(j::Int, d::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
            isrc = mod1(j + d, mtheta)
            k = d - 1
            krev = mtheta - d - 1
            w = dtheta / 3 * ((k == 1 || k == mtheta - 3) ? 1 : (iseven(k) ? 4 : 2))
            wrev = dtheta / 3 * ((krev == 1 || krev == mtheta - 3) ? 1 : (iseven(krev) ? 4 : 2))
            G_n, cn, c0, cn_rev, c0_rev = _green_self_pair(
                x_obs_all[j], z_obs_all[j], x_src_all[isrc], z_src_all[isrc],
                dx_dtheta_grid[isrc], dz_dtheta_grid[isrc], dx_dtheta_grid[j], dz_dtheta_grid[j],
                n, gamma_prefactor, pn_cache
            )
            if populate_greenfunction
                greenfunction[j, isrc] += G_n * (w * inv_2pi)
                greenfunction[isrc, j] += G_n * (wrev * inv_2pi)
            end
            grad_greenfunction_block[j, isrc] += cn * w
            grad_greenfunction_block[isrc, j] += cn_rev * wrev
            _diag_add!(diag, diag_comp, j, -c0 * w)
            diag[isrc] -= c0_rev * wrev
            return nothing
        end

        @inline function self_pair_range!(j::Int, d1::Int, d2::Int, isrc_off::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
            d = d1
            if _use_avx512f()
                x_obs = x_obs_all[j]
                z_obs = z_obs_all[j]
                dx_rev = dx_dtheta_grid[j]
                dz_rev = dz_dtheta_grid[j]
                diag_j = 0.0
                diag_j_comp = 0.0
                d + 7 <= d2 && Threads.atomic_add!(_AVX_PAIR_RANGES, 1)
                @inbounds while d + 7 <= d2
                    i0 = d + isrc_off
                    G_n, cn, c0, cn_rev, c0_rev = _green_pair_vec8(
                        x_obs, z_obs, dx_rev, dz_rev,
                        _vload8(x_src_all, i0), _vload8(z_src_all, i0),
                        _vload8(dx_dtheta_grid, i0), _vload8(dz_dtheta_grid, i0),
                        n, gamma_prefactor, pn_cache
                    )
                    w_vec = _simpson_weight_vec8(d, dtheta)
                    wrev_vec = _simpson_weight_vec8(mtheta - d, dtheta)
                    cn_w = _vmul8(cn, w_vec)
                    cnr_w = _vmul8(cn_rev, wrev_vec)
                    c0_w = _vmul8(c0, w_vec)
                    c0r_w = _vmul8(c0_rev, wrev_vec)
                    diag_j, diag_j_comp = _compensated_add(diag_j, diag_j_comp, -_vsum8(c0_w))
                    if populate_greenfunction
                        gw = _vmul8(G_n, _vmul8(w_vec, _vb8(inv_2pi)))
                        gwr = _vmul8(G_n, _vmul8(wrev_vec, _vb8(inv_2pi)))
                        for lane in 1:8
                            isrc = i0 + lane - 1
                            greenfunction[j, isrc] += gw[lane].value
                            greenfunction[isrc, j] += gwr[lane].value
                            grad_greenfunction_block[j, isrc] += cn_w[lane].value
                            grad_greenfunction_block[isrc, j] += cnr_w[lane].value
                            diag[isrc] -= c0r_w[lane].value
                        end
                    else
                        for lane in 1:8
                            isrc = i0 + lane - 1
                            grad_greenfunction_block[j, isrc] += cn_w[lane].value
                            grad_greenfunction_block[isrc, j] += cnr_w[lane].value
                            diag[isrc] -= c0r_w[lane].value
                        end
                    end
                    d += 8
                end
                _diag_add!(diag, diag_comp, j, diag_j + diag_j_comp)
            end
            while d <= d2
                self_pair!(j, d, diag, diag_comp)
                d += 1
            end
            return nothing
        end

        @inline function self_row!(j::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
            maxd >= 2 && self_pair!(j, 2, diag, diag_comp)
            if maxd >= 3
                d_split = mtheta - j
                d_a2 = min(maxd, d_split)
                d_a2 >= 3 && self_pair_range!(j, 3, d_a2, j, diag, diag_comp)
                d_b1 = max(3, d_split + 1)
                d_b1 <= maxd && self_pair_range!(j, d_b1, maxd, j - mtheta, diag, diag_comp)
            end
            return nothing
        end

        if use_threads
            Threads.@threads for tid in 1:nt
                local diag_t = diag_bufs[tid]
                local diag_comp_t = diag_comp_bufs[tid]
                local j_start = fld((tid - 1) * mtheta, nt) + 1
                local j_end = fld(tid * mtheta, nt)
                for j in j_start:j_end
                    self_row!(j, diag_t, diag_comp_t)
                end
            end
        else
            local diag_s = diag_bufs[1]
            local diag_comp_s = diag_comp_bufs[1]
            for j in 1:mtheta
                self_row!(j, diag_s, diag_comp_s)
            end
        end

        # Antipodal pairs for even mtheta: one unordered pair covers both ordered cells.
        if iseven(mtheta) && half >= 2
            if use_threads
                nt_half = min(nt, half)
                Threads.@threads for tid in 1:nt_half
                    local diag_t = diag_bufs[tid]
                    local diag_comp_t = diag_comp_bufs[tid]
                    local j_start = fld((tid - 1) * half, nt_half) + 1
                    local j_end = fld(tid * half, nt_half)
                    for j in j_start:j_end
                        self_pair!(j, half, diag_t, diag_comp_t)
                    end
                end
            else
                for j in 1:half
                    self_pair!(j, half, diag_bufs[1], diag_comp_bufs[1])
                end
            end
        end

        @inbounds for j in 1:mtheta
            diag_sum = 0.0
            diag_comp = 0.0
            for i in eachindex(diag_bufs)
                diag_sum, diag_comp = _diag_merge!(diag_sum, diag_comp, diag_bufs[i], diag_comp_bufs[i], j)
            end
            grad_greenfunction_block[j, j] += diag_sum + diag_comp
        end

        # Phase 2: singular quadrature, one independent row per observer.
        if use_threads
            Threads.@threads for j in 1:mtheta
                singular_row!(j)
            end
        else
            for j in 1:mtheta
                singular_row!(j)
            end
        end
    end

    # Normals need to point outward from the vacuum region. With counter-clockwise θ the normal used in `green`
    # points into the enclosed region: out of the vacuum for the plasma but into it for the wall, so wall sources flip.
    if source isa WallGeometry
        grad_greenfunction_block .*= -1
    end

    # Add analytic singular integral (second type) to block diagonal [Chance Phys. Plasmas 1997 2161 Table I, eq. 69, 89]
    residue = (observer isa WallGeometry) ? 0.0 : (source isa PlasmaGeometry ? 2.0 : -2.0)
    @inbounds for i in 1:mtheta
        grad_greenfunction_block[i, i] += residue
    end
end

# Legendre functions of the first kind P^n_{-1/2} [Chance 1997 eqs. 47-50]

"""
    elliptic_integral_k(m1) -> Float64

Polynomial approximation of the complete elliptic integral of the first kind at parameter `1 - m1`.
Takes the complementary parameter `m1`, not the modulus k.
"""
function elliptic_integral_k(m1)

    (m1 < 0.0 || m1 > 1.0) && throw(DomainError(m1, "Input `m1` must be in the range (0, 1]."))
    log_m1 = log(m1)

    ak0 = 1.38629436112
    ak1 = 0.09666344259
    ak2 = 0.03590092383
    ak3 = 0.03742563713
    ak4 = 0.01451196212
    bk0 = 0.5
    bk1 = 0.12498593597
    bk2 = 0.06880248576
    bk3 = 0.03328355346
    bk4 = 0.00441787012

    p = @evalpoly(m1, ak0, ak1, ak2, ak3, ak4)
    q = @evalpoly(m1, bk0, bk1, bk2, bk3, bk4)

    ellipk = p - q * log_m1
    return ellipk
end


"""
    elliptic_integral_e(m1) -> Float64

Polynomial approximation of the complete elliptic integral of the second kind at parameter `1 - m1`.
Takes the complementary parameter `m1`, not the modulus k.
"""
function elliptic_integral_e(m1)

    (m1 < 0.0 || m1 > 1.0) && throw(DomainError(m1, "Input `x1` must be in the range (0, 1]."))
    log_x1 = log(m1)

    ae1 = 0.44325141463
    ae2 = 0.0626060122
    ae3 = 0.04757383546
    ae4 = 0.01736506451
    be1 = 0.2499836831
    be2 = 0.09200180037
    be3 = 0.04069697526
    be4 = 0.00526449639

    p = @evalpoly(m1, 1.0, ae1, ae2, ae3, ae4)
    q = @evalpoly(m1, 0.0, be1, be2, be3, be4)

    ellipe = p - q * log_x1
    return ellipe

end


# Chance 1997 eq.(49) (original)
function P0_minus_half(s)
    m1 = 2 / (s + 1)
    return 2 / π * sqrt(m1) * elliptic_integral_k(m1)
end

# Chance 1997 eq.(50) (original)
# The paper's eq. 50 has a typo: the exponent is -1/4, not +1/2
function P0_plus_half(s)
    m1 = (s + sqrt(s^2 - 1))^(-2)
    return 2 / π * m1^(-1 / 4) * elliptic_integral_e(m1) # This is correct
end


# Chance 1997 eq.(48) (original)
function P1_minus_half(s)
    return 0.5 / ((s^2 - 1)^0.5) * (P0_plus_half(s) - s * P0_minus_half(s))
end

"""
    Pn_minus_half_1997(s, n) -> Vector{Float64}

Legendre functions of the first kind P^n_{-1/2}(s) by upward recurrence (Chance 1997 eq. 47) from the
elliptic-integral base cases (eqs. 48-50, with the eq. 50 exponent typo corrected).

# Arguments

  - `s::Real`: Legendre function parameter (s > 1)
  - `n::Int`: Maximum order n (n ≥ 0)

# Returns

  - `P::Vector{Float64}`: Array of values P^0_{-1/2}(s) through P^{n+1}_{-1/2}(s)
"""
function Pn_minus_half_1997(s::Real, n::Int)
    P = Vector{Float64}(undef, n + 2)
    return Pn_minus_half_1997!(P, s, n)
end

function Pn_minus_half_1997!(P::AbstractVector{Float64}, s::Real, n::Int)
    P .= 0.0

    # n = 0
    P[1] = P0_minus_half(s)
    P[2] = P1_minus_half(s)
    if n == 0
        return P
    end

    # n ≥ 1: populate all intermediate orders P^0..P^{n+1}
    for i in 1:n
        # Chance 1997 eq.(47)
        P[i+2] = -2 * i * s / sqrt(s^2 - 1) * P[i+1] - (i - 0.5)^2 * P[i]
    end
    return P
end

@inline function _pn_pair_1997(s::Float64, n::Int)
    y = sqrt(s^2 - 1)
    p0 = P0_minus_half(s)
    p1 = P1_minus_half(s)
    n == 0 && return (p0, p1, p0, p1)
    pn = p0
    pp = p1
    for i in 1:n
        pm = pn
        pn = pp
        pp = -2 * i * s / y * pn - (i - 0.5)^2 * pm
    end
    return (p0, p1, pn, pp)
end

"""
    elliptic_integrals_bulirsch(m1; error=1e-8, maxit=10)

Complete elliptic integrals K and E at complementary parameter `m1` by Bulirsch's algorithm.
Port of Fortran `ek3`.

# Arguments

  - `m1::Float64`: Complementary parameter (1 - k²), where k is the elliptic modulus
  - `error::Float64`: Convergence tolerance (default 1e-8)
  - `maxit::Int`: Maximum iterations (default 10)

# Returns

  - `K::Float64`: Complete elliptic integral of the first kind K(m1)
  - `E::Float64`: Complete elliptic integral of the second kind E(m1)
  - `convergence::Float64`: Convergence metric
  - `iterations::Int`: Number of iterations performed

Precision is approximately `error²`. See Chance, J. Comput. Phys. 221 (2007) 330-348.
"""
function elliptic_integrals_bulirsch(m1::Float64; error::Float64=1e-8, maxit::Int=10)

    # Check valid input
    if m1 <= 0.0 || m1 > 1.0
        throw(DomainError(m1, "Input m1 must be in range (0, 1]"))
    end

    # Initialize for K and E calculation
    pp = 1.0
    aa = 1.0
    bb1 = 1.0      # for K
    bb2 = abs(m1)  # for E

    qcval = sqrt(abs(m1))
    aval0 = aa
    bval1 = bb1
    bval2 = bb2
    pval0 = pp

    eval = qcval
    emval = 1.0

    # Initialize based on pval0 > 0
    if pval0 > 0.0
        pval = sqrt(pval0)
        aval1 = aval0
        aval2 = aval0
        bval1 = bval1 / pval
        bval2 = bval2 / pval
    else
        fval = qcval * qcval
        tval = 1.0 - fval
        gval = 1.0 - pval0
        fval = fval - pval0
        qval1 = tval * (bval1 - aval0 * pval0)
        qval2 = tval * (bval2 - aval0 * pval0)

        pval = sqrt(fval / gval)
        aval1 = (aval0 - bval1) / gval
        aval2 = (aval0 - bval2) / gval
        bval1 = aval1 * pval - qval1 / (gval * gval * pval)
        bval2 = aval2 * pval - qval2 / (gval * gval * pval)
    end

    # Iterate until convergence
    kounter = 0
    sval = 0.0

    while kounter < maxit
        kounter += 1

        hval1 = aval1
        hval2 = aval2
        aval1 = aval1 + bval1 / pval
        aval2 = aval2 + bval2 / pval
        rval = eval / pval
        bval1 = bval1 + hval1 * rval
        bval1 = bval1 + bval1
        bval2 = bval2 + hval2 * rval
        bval2 = bval2 + bval2
        pval = rval + pval

        sval = emval
        emval = qcval + emval

        if abs(sval - qcval) <= sval * error
            break
        end

        qcval = sqrt(eval)
        qcval = qcval + qcval
        eval = qcval * emval
    end

    # Calculate convergence metric
    snorm = (sval != 0.0) ? sval * sval : 1.0
    convergence = (sval - qcval)^2 / snorm
    convergence = max(convergence, 1.0e-100)

    # Calculate final K and E values
    K = π / 2 * (bval1 + aval1 * emval) / (emval * (emval + pval))
    E = π / 2 * (bval2 + aval2 * emval) / (emval * (emval + pval))

    return K, E, convergence, kounter
end

# ── Chebyshev-minimax K/E approximation on m1 ∈ (0, 1] ──────────────────────
# Certified against 50-digit mpmath over m1 ∈ [1e-15, 1.0]: max relative errors
# K = 3.04e-16, E = 1.33e-15. The two branches use t = 4m1 - 1 and t = 4(1-m1) - 1,
# both in [-1, 1]; log(m1) supplies the endpoint singularity of K and E at m1 = 0.
const _EK_PK_LO = (
    1.4126425650163983, 0.028876927342018157, 0.002912281267787142, 0.000455710154702866,
    8.751988228730054e-5, 1.8914877084804682e-5, 4.41351868291305e-6, 1.0866471335949723e-6,
    2.783758616932732e-7, 7.35255334280095e-8, 1.9895149831527237e-8, 5.4872260559402055e-9,
    1.5390159477746117e-9, 4.4220623748881844e-10, 1.2728208054265487e-10, 3.279881432666331e-11,
    9.582282826277144e-12, 4.92567524005793e-12, 1.4728135967145132e-12,
)
const _EK_QK_LO = (
    0.5365910035746821, 0.04310965076855779, 0.007988074892759713, 0.0018384508381255377,
    0.00046759313866627647, 0.0001259673730575926, 3.5226583063117195e-5, 1.0112683754082124e-5,
    2.959994283792628e-6, 8.794716690133227e-7, 2.644180838486858e-7, 8.019006946311868e-8,
    2.4537852260596373e-8, 7.681324952915424e-9, 2.380958786533798e-9, 6.300847567618157e-10,
    1.965936354622785e-10, 1.1738081186176252e-10, 3.708042241442609e-11,
)
const _EK_PE_LO = (
    1.1147317556030956, 0.11913507630971892, 0.004937794546575264, 0.000625668176451532,
    0.00010959592320553377, 2.2506890040019087e-5, 5.084569902288187e-6, 1.224299027838302e-6,
    3.08584327378989e-7, 8.050213193862826e-8, 2.1572028387606563e-8, 5.903306256566378e-9,
    1.6450422308286347e-9, 4.700106705056821e-10, 1.3466584127834008e-10, 3.4622724268534196e-11,
    1.0079164741936146e-11, 5.147054480110218e-12, 1.535218956820211e-12,
)
const _EK_QE_LO = (
    0.06948327474083513, 0.07785128813897538, 0.010080078242294564, 0.0021237949788170322,
    0.0005190594055052412, 0.0001367003001557168, 3.7674168771428635e-5, 1.0705765047871704e-5,
    3.110158757280491e-6, 9.187794176109633e-7, 2.7497924084949775e-7, 8.308630310947556e-8,
    2.534632960538127e-8, 7.912665050097198e-9, 2.4473222220201808e-9, 6.471572100848597e-10,
    2.0156833035473887e-10, 1.1992557900759205e-10, 3.7839942175501645e-11,
)
const _EK_K_HI = (
    1.685750354812596, 0.13543296215332276, 0.02509527739941899, 0.0057756636470411874,
    0.0014689871693029676, 0.0003957381737897378, 0.00011066757456215963, 3.176993298990125e-5,
    9.299096296630702e-6, 2.7629417344126086e-6, 8.306939096953212e-7, 2.5192453311618886e-7,
    7.708793639676127e-8, 2.4131594041915065e-8, 7.480002632274648e-9, 1.979469642981832e-9,
    6.17617120910804e-10, 3.687626962173188e-10, 1.164915826491673e-10,
)
const _EK_E_HI = (
    1.4674622093394272, -0.1091440727365845, -0.006572222354183925, -0.0008964350561412915,
    -0.000161686045808984, -3.3718484922981827e-5, -7.68931728026259e-6, -1.8632198355508745e-6,
    -4.717556067396483e-7, -1.2348893422350222e-7, -3.3178853247159335e-8, -9.098786346474338e-9,
    -2.539906486970008e-9, -7.267763497870071e-10, -2.0848688139100096e-10,
    -5.3634693938429853e-11, -1.5628464928004162e-11, -7.994621770434732e-12,
    -2.3861017016512333e-12,
)

"""
    _elliptic_ke_fast(m1) -> (K, E)

Branchless complete elliptic integrals at complementary parameter `m1 = 1 - k²`, using the
Chebyshev-minimax coefficients above. Domain `(0, 1]`; about an order of magnitude faster than
the iterative Bulirsch algorithm and accurate to a few ulp. `elliptic_integrals_bulirsch` remains
available as the reference implementation.
"""
@inline function _elliptic_ke_fast(m1::Float64)::Tuple{Float64,Float64}
    !(0.0 < m1 <= 1.0) && throw(DomainError(m1, "Input m1 must be in range (0, 1]"))
    m1 == 1.0 && return (Float64(π / 2), Float64(π / 2))
    if m1 < 1e-15
        lm = -log(m1)
        c = lm + log(16.0)
        return (
            0.5 * c * (1.0 + 0.25 * m1) - 0.25 * m1,
            1.0 + 0.25 * m1 * (c - 1.0),
        )
    elseif m1 <= 0.5
        t = 4.0 * m1 - 1.0
        lm = -log(m1)
        return (
            evalpoly(t, _EK_PK_LO) + evalpoly(t, _EK_QK_LO) * lm,
            evalpoly(t, _EK_PE_LO) + evalpoly(t, _EK_QE_LO) * lm,
        )
    else
        t = 4.0 * (1.0 - m1) - 1.0
        return (evalpoly(t, _EK_K_HI), evalpoly(t, _EK_E_HI))
    end
end

@inline function _elliptic_ke_fast_vec8(m1::_Vec8)::Tuple{_Vec8,_Vec8}
    all_lo = true
    all_hi = true
    @inbounds for k in 1:8
        v = m1[k].value
        all_lo &= (v >= 1e-15) & (v <= 0.5)
        all_hi &= (v > 0.5) & (v < 1.0)
    end
    if all_lo
        t = _vfma8(_vb8(4.0), m1, _vb8(-1.0))
        lm = _vsub8(_vb8(0.0), _vlog8_exact(m1))
        K = _vfma8(_evalpoly8(t, _EK_QK_LO), lm, _evalpoly8(t, _EK_PK_LO))
        E = _vfma8(_evalpoly8(t, _EK_QE_LO), lm, _evalpoly8(t, _EK_PE_LO))
        return (K, E)
    elseif all_hi
        t = _vfma8(_vb8(-4.0), m1, _vb8(3.0))
        return (_evalpoly8(t, _EK_K_HI), _evalpoly8(t, _EK_E_HI))
    else
        ks = ntuple(Val(8)) do k
            @inbounds _elliptic_ke_fast(m1[k].value)
        end
        return (
            ntuple(k -> VecElement(@inbounds ks[k][1]), Val(8)),
            ntuple(k -> VecElement(@inbounds ks[k][2]), Val(8))
        )
    end
end

"""
    Pn_minus_half_2007(s, n) -> Vector{Float64}

Legendre functions of the first kind P^n_{-1/2}(s) by the method of Chance, J. Comput. Phys. 221 (2007) 330-348:
Bulirsch elliptic integrals for the base cases, then Gaussian integration when `n * rhohat >= 0.1`
(`rhohat = 1/√(2yw)`) and upward recurrence otherwise. More accurate than `Pn_minus_half_1997` at large n.

# Arguments

  - `s::Real`: Legendre function parameter (s > 1)
  - `n::Int`: Maximum order n (n ≥ 0)

# Returns

  - `P::Vector{Float64}`: P^0_{-1/2}(s), P^1_{-1/2}(s), then P^n_{-1/2}(s) and P^{n+1}_{-1/2}(s) in the last two slots (rest zero)
"""
function Pn_minus_half_2007(s::Real, n::Int)
    P = Vector{Float64}(undef, n + 2)
    return Pn_minus_half_2007!(P, s, n; pn_cache=get_pn_quad_cache(n))
end

function Pn_minus_half_2007!(P::AbstractVector{Float64}, s::Real, n::Int; pn_cache::PnQuadEntry)
    p0, p1, pn, pnp1 = _pn_pair_2007(Float64(s), n, pn_cache)
    P .= 0.0
    P[1] = p0
    P[2] = p1
    n == 0 || (P[end-1] = pn; P[end] = pnp1)
    return P
end

@inline function _pn_quad_sum(s::Float64, pn_cache::PnQuadEntry, ::_AVX512Backend)
    sv = _vb8(s)
    acc = _vb8(0.0)
    accp = _vb8(0.0)
    sh2 = pn_cache.sh2
    shch = pn_cache.shch
    shp2 = pn_cache.shp2
    shchp = pn_cache.shchp
    @inbounds for b in 1:4
        off = 8 * (b - 1)
        x1 = _vfma8(sv, _vtuple8(sh2, off), _vtuple8(shch, off))
        x2 = _vfma8(sv, _vtuple8(shp2, off), _vtuple8(shchp, off))
        w8 = _PN_WANUMR_VEC8[b]
        acc = _vfma8(w8, _vrsqrt_exact8(x1), acc)
        accp = _vfma8(w8, _vrsqrt_exact8(x2), accp)
    end
    return (_vsum8(acc) * _PN_BGAUS, _vsum8(accp) * _PN_BGAUS)
end

# Portable 4-wide unrolled Gauss-32 quadrature (auto-vectorizes to AVX2 / NEON / SSE2 without x86 intrinsics).
@inline function _pn_quad_sum(s::Float64, pn_cache::PnQuadEntry, ::_PortableBackend)
    sh2 = pn_cache.sh2
    shch = pn_cache.shch
    shp2 = pn_cache.shp2
    shchp = pn_cache.shchp
    g1 = 0.0; g2 = 0.0; g3 = 0.0; g4 = 0.0
    gp1 = 0.0; gp2 = 0.0; gp3 = 0.0; gp4 = 0.0
    @inbounds for b in 0:4:28
        i1 = b + 1; i2 = b + 2; i3 = b + 3; i4 = b + 4
        w1 = _PN_WANUMR[i1]; w2 = _PN_WANUMR[i2]; w3 = _PN_WANUMR[i3]; w4 = _PN_WANUMR[i4]
        g1 = muladd(w1, inv(sqrt(muladd(s, sh2[i1], shch[i1]))), g1)
        g2 = muladd(w2, inv(sqrt(muladd(s, sh2[i2], shch[i2]))), g2)
        g3 = muladd(w3, inv(sqrt(muladd(s, sh2[i3], shch[i3]))), g3)
        g4 = muladd(w4, inv(sqrt(muladd(s, sh2[i4], shch[i4]))), g4)
        gp1 = muladd(w1, inv(sqrt(muladd(s, shp2[i1], shchp[i1]))), gp1)
        gp2 = muladd(w2, inv(sqrt(muladd(s, shp2[i2], shchp[i2]))), gp2)
        gp3 = muladd(w3, inv(sqrt(muladd(s, shp2[i3], shchp[i3]))), gp3)
        gp4 = muladd(w4, inv(sqrt(muladd(s, shp2[i4], shchp[i4]))), gp4)
    end
    return (((g1 + g2) + (g3 + g4)) * _PN_BGAUS, ((gp1 + gp2) + (gp3 + gp4)) * _PN_BGAUS)
end

@inline function _pn_pair_2007(s::Float64, n::Int, pn_cache::PnQuadEntry, backend::Union{_AVX512Backend,_PortableBackend})
    pii = 2.0 / π

    # Factored (s - 1)(s + 1) avoids catastrophic cancellation near s = 1 (e.g. s = 1 + 1e-12).
    ysq = (s - 1.0) * (s + 1.0)
    y = sqrt(ysq)
    w = s + y

    # Complementary parameter m1 = 1/w; reuse sqrt(w) to avoid a redundant sqrt.
    m1 = inv(w)
    m1sq = m1 * m1
    m1sqrti = sqrt(w)
    m1sqrt = inv(m1sqrti)

    K, E = _elliptic_ke_fast(m1sq)

    p0 = pii * m1sqrt * K
    pnp = pii * m1sqrti * E
    p1 = muladd(-s, p0, pnp) / (2.0 * y)

    # n * rhohat >= 0.1 with rhohat = 1 / sqrt(2*y*w) is equivalent to 50*n^2 >= y*w.
    if 50.0 * (n * n) >= y * w
        gint, gintp = _pn_quad_sum(s, pn_cache, backend)

        # pcoef = sqrt((s - 1)/(s + 1)) stays <= 0.5 ULP across s > 1, preserving < 1e-15 accuracy even at pcoef^50.
        pcoef = sqrt((s - 1.0) / (s + 1.0))
        pcoef_n = n == 1 ? pcoef : (n == 2 ? pcoef * pcoef : pcoef^n)

        pn = pcoef_n * gint * pn_cache.gauss_norm_n
        pnp1 = pcoef_n * pcoef * gintp * pn_cache.gauss_norm_np1
        # Preserve original P[end-1] = pn aliasing P[2] when n == 1 (avoids cancellation in elliptic P1 near s=1)
        n == 1 && (p1 = pn)
        return (p0, p1, pn, pnp1)
    else
        n == 0 && return (p0, p1, p0, p1)
        pn = p0
        pp = p1
        invy = inv(y)
        s_invy = s * invy
        for i in 1:n
            ak02 = 0.5 - i
            pm = pn
            pn = pp
            pp = muladd(-2.0 * i * s_invy, pn, -(ak02 * ak02) * pm)
        end
        return (p0, p1, pn, pp)
    end
end

@inline function _pn_pair_2007(s::Float64, n::Int, pn_cache::PnQuadEntry)
    if _use_avx512f()
        return _pn_pair_2007(s, n, pn_cache, _AVX512Backend())
    else
        return _pn_pair_2007(s, n, pn_cache, _PortableBackend())
    end
end

# 8-lane AVX-512 batched Legendre pair evaluator across 8 simultaneous s values.
@inline function _pn_pair_2007_vec8(s::_Vec8, n::Int, pn_cache::PnQuadEntry)
    pii = _vb8(2.0 / π)
    one8 = _vb8(1.0)
    ysq = _vmul8(_vsub8(s, one8), _vadd8(s, one8))
    y = _vsqrt8(ysq)
    w = _vadd8(s, y)

    m1 = _vdiv8(one8, w)
    m1sq = _vmul8(m1, m1)
    m1sqrti = _vsqrt8(w)
    m1sqrt = _vdiv8(one8, m1sqrti)

    K, E = _elliptic_ke_fast_vec8(m1sq)

    p0 = _vmul8(_vmul8(pii, m1sqrt), K)
    pnp = _vmul8(_vmul8(pii, m1sqrti), E)
    p1 = _vdiv8(_vfma8(_vsub8(_vb8(0.0), s), p0, pnp), _vadd8(y, y))

    yw = _vmul8(y, w)
    thresh = 50.0 * (n * n)
    all_gauss = true
    all_rec = true
    @inbounds for k in 1:8
        c = thresh >= yw[k].value
        all_gauss &= c
        all_rec &= !c
    end
    if all_gauss
        gint = _vb8(0.0)
        gintp = _vb8(0.0)
        sh2 = pn_cache.sh2
        shch = pn_cache.shch
        shp2 = pn_cache.shp2
        shchp = pn_cache.shchp
        @inbounds for ig in 1:32
            d1 = _vfma8(s, _vb8(sh2[ig]), _vb8(shch[ig]))
            d2 = _vfma8(s, _vb8(shp2[ig]), _vb8(shchp[ig]))
            wv = _vb8(_PN_WANUMR[ig])
            gint = _vfma8(wv, _vrsqrt_exact8(d1), gint)
            gintp = _vfma8(wv, _vrsqrt_exact8(d2), gintp)
        end
        pcoef = _vsqrt8(_vdiv8(_vsub8(s, one8), _vadd8(s, one8)))
        pcoef_n = _vpow_int8(pcoef, n)
        pn = _vmul8(_vmul8(pcoef_n, gint), _vb8(_PN_BGAUS * pn_cache.gauss_norm_n))
        pnp1 = _vmul8(_vmul8(_vmul8(pcoef_n, pcoef), gintp), _vb8(_PN_BGAUS * pn_cache.gauss_norm_np1))
        n == 1 && (p1 = pn)
        return (p0, p1, pn, pnp1)
    elseif all_rec
        n == 0 && return (p0, p1, p0, p1)
        pn = p0
        pp = p1
        s_invy = _vdiv8(s, y)
        for i in 1:n
            ak2 = _vb8(-(0.5 - i)^2)
            c2i = _vb8(-2.0 * i)
            pm = pn
            pn = pp
            pp = _vfma8(_vmul8(c2i, s_invy), pn, _vmul8(ak2, pm))
        end
        return (p0, p1, pn, pp)
    else
        res = ntuple(Val(8)) do k
            @inbounds _pn_pair_2007(s[k].value, n, pn_cache, _AVX512Backend())
        end
        return (
            ntuple(k -> VecElement(@inbounds res[k][1]), Val(8)),
            ntuple(k -> VecElement(@inbounds res[k][2]), Val(8)),
            ntuple(k -> VecElement(@inbounds res[k][3]), Val(8)),
            ntuple(k -> VecElement(@inbounds res[k][4]), Val(8))
        )
    end
end

# 8-lane AVX-512 fused dual-direction Green's pair evaluator: scalar point a vs 8 contiguous points b.
# Returns (G_n, cn_ab, c0_ab, cn_ba, c0_ba) where ab has observer a / source b and ba swaps their roles.
@inline function _green_pair_vec8(
    x_a::Float64, z_a::Float64, dx_a::Float64, dz_a::Float64,
    x_b::_Vec8, z_b::_Vec8, dx_b::_Vec8, dz_b::_Vec8,
    n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry
)
    xa = _vb8(x_a)
    za = _vb8(z_a)
    dxa = _vb8(dx_a)
    dza = _vb8(dz_a)
    xa2 = _vb8(x_a * x_a)
    xb2 = _vmul8(x_b, x_b)
    dx_ab = _vsub8(xa, x_b)
    x_minus2 = _vmul8(dx_ab, dx_ab)
    x_mult = _vmul8(xa, x_b)
    ζ = _vsub8(za, z_b)
    ζ2 = _vmul8(ζ, ζ)

    ρ2 = _vadd8(x_minus2, ζ2)
    fourXmult = _vmul8(_vb8(4.0), x_mult)
    R4 = _vmul8(ρ2, _vadd8(ρ2, fourXmult))
    R2 = _vsqrt8(R4)
    R = _vsqrt8(R2)
    R5 = _vmul8(R4, R)

    S = _vadd8(_vadd8(xa2, xb2), ζ2)
    a = _vsub8(xa2, xb2)
    D = _vadd8(a, ζ2)
    E = _vsub8(ζ2, a)
    xObsD = _vmul8(xa, D)
    twoXobsD = _vadd8(xObsD, xObsD)
    xSrcE = _vmul8(x_b, E)
    twoXsrcE = _vadd8(xSrcE, xSrcE)

    s = _vdiv8(S, R2)
    p0, p1, pn, pnp1 = _pn_pair_2007_vec8(s, n, pn_cache)

    gg = _vdiv8(_vb8(gamma_prefactor), R)
    G_n = _vmul8(gg, pn)
    grad_gg = _vdiv8(gg, _vmul8(_vb8(2π), R4))
    inv_R5 = _vdiv8(_vb8(1.0), R5)

    n_S_pn = _vmul8(_vmul8(_vb8(Float64(n)), S), pn)
    z_term_n = _vmul8(grad_gg, _vfma8(_vb8(Float64(2n + 1)), _vmul8(S, pn), _vmul8(fourXmult, pnp1)))
    z_term_0 = _vfma8(S, p0, _vmul8(fourXmult, p1))

    # Direction ab: observer a, source b
    dG_dX_ab = _vmul8(grad_gg, _vfma8(twoXobsD, pnp1, _vsub8(_vdiv8(_vmul8(n_S_pn, D), x_b), _vmul8(xSrcE, pn))))
    dG_dZ_ab = _vmul8(z_term_n, ζ)
    cn_ab = _vmul8(_vsub8(_vb8(0.0), x_b), _vsub8(_vmul8(dz_b, dG_dX_ab), _vmul8(dx_b, dG_dZ_ab)))

    dG_dX0_ab = _vsub8(_vmul8(twoXobsD, p1), _vmul8(xSrcE, p0))
    dG_dZ0_ab = _vmul8(ζ, z_term_0)
    c0_ab = _vmul8(_vmul8(_vsub8(_vb8(0.0), x_b), _vsub8(_vmul8(dz_b, dG_dX0_ab), _vmul8(dx_b, dG_dZ0_ab))), inv_R5)

    # Direction ba: observer b, source a (D <-> E, ζ -> -ζ)
    neg_ζ = _vsub8(_vb8(0.0), ζ)
    dG_dX_ba = _vmul8(grad_gg, _vfma8(twoXsrcE, pnp1, _vsub8(_vmul8(_vb8(inv(x_a)), _vmul8(n_S_pn, E)), _vmul8(xObsD, pn))))
    dG_dZ_ba = _vmul8(z_term_n, neg_ζ)
    cn_ba = _vmul8(_vb8(-x_a), _vsub8(_vmul8(dza, dG_dX_ba), _vmul8(dxa, dG_dZ_ba)))

    dG_dX0_ba = _vsub8(_vmul8(twoXsrcE, p1), _vmul8(xObsD, p0))
    dG_dZ0_ba = _vmul8(neg_ζ, z_term_0)
    c0_ba = _vmul8(_vmul8(_vb8(-x_a), _vsub8(_vmul8(dza, dG_dX0_ba), _vmul8(dxa, dG_dZ0_ba))), inv_R5)

    return (G_n, cn_ab, c0_ab, cn_ba, c0_ba)
end

"""
    green(x_obs, z_obs, x_source, z_source, dx_dtheta, dz_dtheta, n; gamma_prefactor, pn_cache, uselegacygreenfunction=false)

Axisymmetric Green's function and its normal-derivative coupling terms, Chance 1997 eqs. 36-42.
Port of Fortran `green`.

# Arguments

  - `x_obs`: Observation point R-coordinate (Float64)
  - `z_obs`: Observation point Z-coordinate (Float64)
  - `x_source`: Source point R-coordinate (Float64)
  - `z_source`: Source point Z-coordinate (Float64)
  - `dx_dtheta`: Derivative ∂R'/∂θ at source point (Float64)
  - `dz_dtheta`: Derivative ∂Z'/∂θ at source point (Float64)
  - `n`: Toroidal mode number (Int)
  - `gamma_prefactor`: `2√π · Γ(1/2 - n)` (Chance 1997 eq. 40); tight-loop callers compute it once and pass it in.
  - `pn_cache`: `get_pn_quad_cache(n)`; takes a lock, so tight-loop callers look it up once and pass it in.
  - `uselegacygreenfunction::Bool`: Flag to use the 1997 version of the Legendre function (default false, uses 2007 version)

# Returns

  - `G_n`: 2π𝒢ⁿ(θ,θ′) — Green's function value
  - `coupling_n`: 𝒥 ∇'𝒢ⁿ∇'ℒ — Coupling term for mode n
  - `coupling_0`: 1/(2π) 𝒥 ∇'𝒢⁰∇'ℒ — Coupling term for mode 0
"""
@inline function green(
    x_obs::Float64,
    z_obs::Float64,
    x_source::Float64,
    z_source::Float64,
    dx_dtheta::Float64,
    dz_dtheta::Float64,
    n::Int;
    gamma_prefactor::Float64=2 * sqrt(π) * gamma(0.5 - n),
    pn_cache::PnQuadEntry,
    uselegacygreenfunction::Bool=false
)
    x_obs2 = x_obs^2
    x_source2 = x_source^2
    x_minus2 = (x_obs - x_source)^2
    x_multiple = x_obs * x_source
    ζ = z_obs - z_source
    ζ2 = ζ^2

    ρ2 = x_minus2 + ζ2

    # Distance parameter ℛ [Chance Phys. Plasmas 1997 2161 eq. 41]
    R4 = ρ2 * (ρ2 + 4 * x_multiple)
    R2 = sqrt(R4)
    R = sqrt(R2)
    R5 = R4 * R

    S = x_obs2 + x_source2 + ζ2
    a = x_obs2 - x_source2
    D = a + ζ2            # x_obs2 - x_source2 + ζ2
    E = ζ2 - a             # x_source2 - x_obs2 + ζ2
    fourXmult = 4 * x_multiple
    twoXobsD = 2 * x_obs * D
    xSourceE = x_source * E

    s = S / R2

    p0, p1, pn, pnp1 = uselegacygreenfunction ? _pn_pair_1997(s, n) : _pn_pair_2007(s, n, pn_cache)

    gg = gamma_prefactor / R
    G_n = gg * pn
    grad_gg = gg / (2π * R4)

    dG_dX = grad_gg * ((n * S * D - x_source * xSourceE) * pn / x_source + twoXobsD * pnp1)
    dG_dZ = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * ζ

    coupling_n = -x_source * (dz_dtheta * dG_dX - dx_dtheta * dG_dZ)

    dG_dX0_R5 = twoXobsD * p1 - xSourceE * p0
    dG_dZ0_R5 = ζ * (S * p0 + fourXmult * p1)
    coupling_0 = -x_source * (dz_dtheta * dG_dX0_R5 - dx_dtheta * dG_dZ0_R5) / R5
    return G_n, coupling_n, coupling_0
end

"""
    _green_self_pair(...) -> (G_n, cn_fwd, c0_fwd, cn_rev, c0_rev)

Evaluate both directions of one unordered plasma-plasma pair from a single set of symmetric
geometric quantities. The scene swaps `D ↔ E`, flips `ζ`, and uses the other point's tangents.
"""
@inline function _green_self_pair(
    x_obs::Float64, z_obs::Float64, x_source::Float64, z_source::Float64,
    dx_fwd::Float64, dz_fwd::Float64, dx_rev::Float64, dz_rev::Float64,
    n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry
)
    x_obs2 = x_obs^2
    x_source2 = x_source^2
    x_minus2 = (x_obs - x_source)^2
    x_multiple = x_obs * x_source
    ζ = z_obs - z_source
    ζ2 = ζ^2

    ρ2 = x_minus2 + ζ2
    R4 = ρ2 * (ρ2 + 4 * x_multiple)
    R2 = sqrt(R4)
    R = sqrt(R2)
    R5 = R4 * R

    S = x_obs2 + x_source2 + ζ2
    a = x_obs2 - x_source2
    D = a + ζ2
    E = ζ2 - a
    fourXmult = 4 * x_multiple
    twoXobsD = 2 * x_obs * D
    xSourceE = x_source * E
    twoXsourceE = 2 * x_source * E
    xObsD = x_obs * D

    s = S / R2
    p0, p1, pn, pnp1 = _pn_pair_2007(s, n, pn_cache)

    gg = gamma_prefactor / R
    G_n = gg * pn
    grad_gg = gg / (2π * R4)

    # Forward: observer at x_obs, source at x_source
    dG_dX = grad_gg * ((n * S * D - x_source * xSourceE) * pn / x_source + twoXobsD * pnp1)
    dG_dZ = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * ζ
    coupling_n = -x_source * (dz_fwd * dG_dX - dx_fwd * dG_dZ)

    dG_dX0_R5 = twoXobsD * p1 - xSourceE * p0
    dG_dZ0_R5 = ζ * (S * p0 + fourXmult * p1)
    coupling_0 = -x_source * (dz_fwd * dG_dX0_R5 - dx_fwd * dG_dZ0_R5) / R5

    # Reverse: observer at x_source, source at x_obs; D↔E and ζ→-ζ
    dG_dX_r = grad_gg * ((n * S * E - x_obs * xObsD) * pn / x_obs + twoXsourceE * pnp1)
    dG_dZ_r = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * (-ζ)
    coupling_n_r = -x_obs * (dz_rev * dG_dX_r - dx_rev * dG_dZ_r)

    dG_dX0_R5_r = twoXsourceE * p1 - xObsD * p0
    dG_dZ0_R5_r = (-ζ) * (S * p0 + fourXmult * p1)
    coupling_0_r = -x_obs * (dz_rev * dG_dX0_R5_r - dx_rev * dG_dZ0_R5_r) / R5

    return G_n, coupling_n, coupling_0, coupling_n_r, coupling_0_r
end

"""
    _green_cross_pair(...) -> (G_n, cn_pw, c0_pw, cn_wp, c0_wp)

Evaluate the Plasma–Wall and Wall–Plasma directions of one geometric pair from a single set of
symmetric quantities and a single `_pn_pair_2007` call. `cn_pw`/`c0_pw` are for observer on the
plasma point and source on the wall point; `cn_wp`/`c0_wp` are the swapped roles (`D ↔ E`, `ζ → -ζ`).
"""
@inline function _green_cross_pair(
    x_plasma::Float64, z_plasma::Float64, x_wall::Float64, z_wall::Float64,
    dx_plasma::Float64, dz_plasma::Float64, dx_wall::Float64, dz_wall::Float64,
    n::Int, gamma_prefactor::Float64, pn_cache::PnQuadEntry
)
    x_plasma2 = x_plasma^2
    x_wall2 = x_wall^2
    x_minus2 = (x_plasma - x_wall)^2
    x_multiple = x_plasma * x_wall
    ζ = z_plasma - z_wall
    ζ2 = ζ^2

    ρ2 = x_minus2 + ζ2
    R4 = ρ2 * (ρ2 + 4 * x_multiple)
    R2 = sqrt(R4)
    R = sqrt(R2)
    R5 = R4 * R

    S = x_plasma2 + x_wall2 + ζ2
    a = x_plasma2 - x_wall2
    D = a + ζ2
    E = ζ2 - a
    fourXmult = 4 * x_multiple
    twoXplasmaD = 2 * x_plasma * D
    xWallE = x_wall * E
    twoXwallE = 2 * x_wall * E
    xPlasmaD = x_plasma * D

    s = S / R2
    p0, p1, pn, pnp1 = _pn_pair_2007(s, n, pn_cache)

    gg = gamma_prefactor / R
    G_n = gg * pn
    grad_gg = gg / (2π * R4)

    # Plasma observer, wall source
    dG_dX_pw = grad_gg * ((n * S * D - x_wall * xWallE) * pn / x_wall + twoXplasmaD * pnp1)
    dG_dZ_pw = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * ζ
    cn_pw = -x_wall * (dz_wall * dG_dX_pw - dx_wall * dG_dZ_pw)

    dG_dX0_R5_pw = twoXplasmaD * p1 - xWallE * p0
    dG_dZ0_R5_pw = ζ * (S * p0 + fourXmult * p1)
    c0_pw = -x_wall * (dz_wall * dG_dX0_R5_pw - dx_wall * dG_dZ0_R5_pw) / R5

    # Wall observer, plasma source: D ↔ E and ζ → -ζ
    dG_dX_wp = grad_gg * ((n * S * E - x_plasma * xPlasmaD) * pn / x_plasma + twoXwallE * pnp1)
    dG_dZ_wp = grad_gg * ((2n + 1) * S * pn + fourXmult * pnp1) * (-ζ)
    cn_wp = -x_plasma * (dz_plasma * dG_dX_wp - dx_plasma * dG_dZ_wp)

    dG_dX0_R5_wp = twoXwallE * p1 - xPlasmaD * p0
    dG_dZ0_R5_wp = (-ζ) * (S * p0 + fourXmult * p1)
    c0_wp = -x_plasma * (dz_plasma * dG_dX0_R5_wp - dx_plasma * dG_dZ0_R5_wp) / R5

    return G_n, cn_pw, c0_pw, cn_wp, c0_wp
end

"""
    _compute_2D_cross_blocks!(grad_greenfunction, greenfunction, plasma, wall, n; threaded=true)

Fill the Plasma–Wall and Wall–Plasma blocks of the 2D kernel from one shared pair evaluator.
Each `(j_plasma, k_wall)` pair calls `_pn_pair_2007` once and feeds both directions; the singular
5-point stencil is still evaluated independently on each contour. Matches separate
`compute_2D_kernel_matrices!` calls for `(plasma, wall)` and `(wall, plasma)`.
"""
@with_pool pool function _compute_2D_cross_blocks!(
    grad_greenfunction::AbstractMatrix{Float64},
    greenfunction::AbstractMatrix{Float64},
    plasma::PlasmaGeometry,
    wall::WallGeometry,
    n::Int;
    threaded::Bool=true
)
    mtheta = length(plasma.x)
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    # Source splines for the off-grid singular quadrature (wall for P–W, plasma for W–P)
    spline_xp = cubic_interp(theta_grid, plasma.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_zp = cubic_interp(theta_grid, plasma.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_xp = deriv1(spline_xp)
    d1_spline_zp = deriv1(spline_zp)

    spline_xw = cubic_interp(theta_grid, wall.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_zw = cubic_interp(theta_grid, wall.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_xw = deriv1(spline_xw)
    d1_spline_zw = deriv1(spline_zw)

    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    dxp_grid = Vector{Float64}(undef, mtheta)
    dzp_grid = Vector{Float64}(undef, mtheta)
    d1_spline_xp(dxp_grid, theta_grid)
    d1_spline_zp(dzp_grid, theta_grid)

    dxw_grid = Vector{Float64}(undef, mtheta)
    dzw_grid = Vector{Float64}(undef, mtheta)
    d1_spline_xw(dxw_grid, theta_grid)
    d1_spline_zw(dzw_grid, theta_grid)

    x_plasma_all, z_plasma_all = plasma.x, plasma.z
    x_wall_all, z_wall_all = wall.x, wall.z
    use_threads = threaded && Utilities._use_threads()

    # W–P is the only greenfunction block produced by these two calls (source = plasma).
    fill!(greenfunction, 0.0)

    # ── Simpson part: every directed pair with cyclic distance 2 … mtheta-2 ──
    # Row j owns P–W[j, ·] and the P–W diagonal, so each thread subtracts its own diagonal entries
    # directly in exact unfused (d = 2:dmax) order. The W–P diagonal entry [mtheta+k, k] is shared
    # by many j, so every unique (dwp, k) contribution is stored once in a pooled scratch matrix
    # and reduced below in the same increasing-dwp order as the unfused `simpson_nonself_row!`.
    dmax = mtheta - 2
    c0_wp_buf = acquire!(pool, Float64, dmax, mtheta)

    @inline function simpson_cross!(j::Int, d::Int)
        k = mod1(j + d, mtheta)
        dwp = mtheta - d
        kpw = d - 1
        kwp = dwp - 1
        w_pw = dtheta / 3 * ((kpw == 1 || kpw == mtheta - 3) ? 1 : (iseven(kpw) ? 4 : 2))
        w_wp = dtheta / 3 * ((kwp == 1 || kwp == mtheta - 3) ? 1 : (iseven(kwp) ? 4 : 2))
        G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_cross_pair(
            x_plasma_all[j], z_plasma_all[j], x_wall_all[k], z_wall_all[k],
            dxp_grid[j], dzp_grid[j], dxw_grid[k], dzw_grid[k],
            n, gamma_prefactor, pn_cache
        )
        grad_greenfunction[j, mtheta+k] += cn_pw * w_pw
        grad_greenfunction[j, mtheta+j] -= c0_pw * w_pw
        grad_greenfunction[mtheta+k, j] += cn_wp * w_wp
        @inbounds c0_wp_buf[dwp, k] = c0_wp * w_wp
        greenfunction[k, j] += G_n * (w_wp * inv_2pi)
        return nothing
    end

    @inline function simpson_cross_range!(j::Int, d1::Int, d2::Int, k_off::Int)
        d = d1
        if _use_avx512f() && d + 7 <= d2
            Threads.atomic_add!(_AVX_PAIR_RANGES, 1)
            xp = x_plasma_all[j]
            zp = z_plasma_all[j]
            dxp = dxp_grid[j]
            dzp = dzp_grid[j]
            c0_pw_acc = 0.0
            c0_pw_comp = 0.0
            @inbounds while d + 7 <= d2
                k0 = d + k_off
                G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_pair_vec8(
                    xp, zp, dxp, dzp,
                    _vload8(x_wall_all, k0), _vload8(z_wall_all, k0),
                    _vload8(dxw_grid, k0), _vload8(dzw_grid, k0),
                    n, gamma_prefactor, pn_cache
                )
                w_pw = _simpson_weight_vec8(d, dtheta)
                w_wp = _simpson_weight_vec8(mtheta - d, dtheta)
                cn_pw_w = _vmul8(cn_pw, w_pw)
                c0_pw_w = _vmul8(c0_pw, w_pw)
                cn_wp_w = _vmul8(cn_wp, w_wp)
                c0_wp_w = _vmul8(c0_wp, w_wp)
                g_wp = _vmul8(G_n, _vmul8(w_wp, _vb8(inv_2pi)))
                c0_pw_acc, c0_pw_comp = _compensated_add(c0_pw_acc, c0_pw_comp, -_vsum8(c0_pw_w))
                for lane in 1:8
                    k = k0 + lane - 1
                    dwp = mtheta - (d + lane - 1)
                    grad_greenfunction[j, mtheta+k] += cn_pw_w[lane].value
                    grad_greenfunction[mtheta+k, j] += cn_wp_w[lane].value
                    c0_wp_buf[dwp, k] = c0_wp_w[lane].value
                    greenfunction[k, j] += g_wp[lane].value
                end
                d += 8
            end
            @inbounds grad_greenfunction[j, mtheta+j] += c0_pw_acc + c0_pw_comp
        end
        while d <= d2
            simpson_cross!(j, d)
            d += 1
        end
        return nothing
    end

    @inline function simpson_cross_row!(j::Int)
        dmax >= 2 && simpson_cross!(j, 2)
        if dmax >= 4
            d_end = dmax - 1
            d_split = mtheta - j
            d_a2 = min(d_end, d_split)
            d_a2 >= 3 && simpson_cross_range!(j, 3, d_a2, j)
            d_b1 = max(3, d_split + 1)
            d_b1 <= d_end && simpson_cross_range!(j, d_b1, d_end, j - mtheta)
        end
        dmax >= 3 && simpson_cross!(j, dmax)
        return nothing
    end

    if use_threads
        Threads.@threads for j in 1:mtheta
            simpson_cross_row!(j)
        end
    else
        for j in 1:mtheta
            simpson_cross_row!(j)
        end
    end

    @inbounds for k in 1:mtheta
        diag_sum = 0.0
        diag_comp = 0.0
        for dwp in 2:dmax
            diag_sum, diag_comp = _compensated_add(diag_sum, diag_comp, -c0_wp_buf[dwp, k])
        end
        grad_greenfunction[mtheta+k, k] += diag_sum + diag_comp
    end

    # ── Singular 8-point Gauss quadrature, one independent row per surface ──
    @inline function singular_pw_row!(j::Int)
        x_obs, z_obs, theta_obs = x_plasma_all[j], z_plasma_all[j], theta_grid[j]
        sing_idx = (
            mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
            mod1(j + 1, mtheta), mod1(j + 2, mtheta)
        )
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_xw(theta_gauss0)
                dx_dtheta_gauss = d1_spline_xw(theta_gauss0)
                z_gauss = spline_zw(theta_gauss0)
                dz_dtheta_gauss = d1_spline_zw(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_dtheta_gauss, dz_dtheta_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta
                @inbounds for stencil_idx in 1:5
                    grad_greenfunction[j, mtheta+sing_idx[stencil_idx]] += gradG_n * stencil[stencil_idx] * wgauss
                end
                grad_greenfunction[j, mtheta+j] -= gradG_0 * wgauss
            end
        end
        return nothing
    end

    @inline function singular_wp_row!(k::Int)
        x_obs, z_obs, theta_obs = x_wall_all[k], z_wall_all[k], theta_grid[k]
        sing_idx = (
            mod1(k - 2, mtheta), mod1(k - 1, mtheta), k,
            mod1(k + 1, mtheta), mod1(k + 2, mtheta)
        )
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_xp(theta_gauss0)
                dx_dtheta_gauss = d1_spline_xp(theta_gauss0)
                z_gauss = spline_zp(theta_gauss0)
                dz_dtheta_gauss = d1_spline_zp(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_dtheta_gauss, dz_dtheta_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta
                @inbounds for stencil_idx in 1:5
                    grad_greenfunction[mtheta+k, sing_idx[stencil_idx]] += gradG_n * stencil[stencil_idx] * wgauss
                    greenfunction[k, sing_idx[stencil_idx]] += G_n * stencil[stencil_idx] * (wgauss * inv_2pi)
                end
                grad_greenfunction[mtheta+k, k] -= gradG_0 * wgauss
            end
        end
        return nothing
    end

    if use_threads
        Threads.@threads for j in 1:mtheta
            singular_pw_row!(j)
            singular_wp_row!(j)
        end
    else
        for j in 1:mtheta
            singular_pw_row!(j)
            singular_wp_row!(j)
        end
    end

    # Wall is the source of the P–W block, so its normals flip; the double-layer residue is -2.
    @views grad_greenfunction[1:mtheta, (mtheta+1):(2mtheta)] .*= -1.0
    @inbounds for j in 1:mtheta
        grad_greenfunction[j, mtheta+j] -= 2.0
    end
    return nothing
end

# ── Up-Down Parity-Reduced 2D Kernel Assembly ────────────────────────────────
# Under θ -> -θ (mod 2π) on an even mtheta grid with θ_1 = 0, h = mtheta ÷ 2, fixed points
# are {1, h+1} and paired points are (i, mtheta + 2 - i) for i in 2:h. The orthogonal parity
# basis U = [U_+ | U_-] has n_plus = h + 1 even columns and n_minus = h - 1 odd columns.

const _PARITY_SQRT2 = sqrt(2.0)
const _PARITY_INV_SQRT2 = 1.0 / _PARITY_SQRT2

@inline function _scatter_parity_row!(
    M_plus::AbstractMatrix{Float64},
    M_minus::AbstractMatrix{Float64},
    j::Int,
    c::Int,
    val::Float64,
    mtheta::Int,
    h::Int
)
    @inbounds if j == 1 || j == h + 1
        if c == 1 || c == h + 1
            M_plus[j, c] += val
        elseif c <= h
            M_plus[j, c] += _PARITY_INV_SQRT2 * val
        else
            M_plus[j, mtheta+2-c] += _PARITY_INV_SQRT2 * val
        end
    else
        if c == 1 || c == h + 1
            M_plus[j, c] += _PARITY_SQRT2 * val
        elseif c <= h
            M_plus[j, c] += val
            M_minus[j-1, c-1] += val
        else
            cp = mtheta + 2 - c
            M_plus[j, cp] += val
            M_minus[j-1, cp-1] -= val
        end
    end
    return nothing
end

"""
    _compute_2D_kernel_matrices_parity!(D_plus_block, D_minus_block, S_plus, S_minus, surface, n; populate_greenfunction, is_wall, residue, threaded=true)

Assemble a self-surface 2D kernel block (`P-P` or `W-W`) directly in the up-down even/odd parity
basis, evaluating half as many geometric pairs and half as many singular rows as the general path.
"""
function _compute_2D_kernel_matrices_parity!(
    D_plus_block::AbstractMatrix{Float64},
    D_minus_block::AbstractMatrix{Float64},
    S_plus::AbstractMatrix{Float64},
    S_minus::AbstractMatrix{Float64},
    surface::Union{PlasmaGeometry,WallGeometry},
    n::Int;
    populate_greenfunction::Bool,
    is_wall::Bool,
    residue::Float64,
    threaded::Bool=true
)
    mtheta = length(surface.x)
    h = mtheta ÷ 2
    n_plus = h + 1
    n_minus = h - 1
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    if populate_greenfunction
        fill!(S_plus, 0.0)
        fill!(S_minus, 0.0)
    end

    log_correction_0 = 16.0 * dtheta * (log(2 * dtheta) - 68.0 / 15.0) / 15.0
    log_correction_1 = 128.0 * dtheta * (log(2 * dtheta) - 8.0 / 15.0) / 45.0
    log_correction_2 = 4.0 * dtheta * (7.0 * log(2 * dtheta) - 11.0 / 15.0) / 45.0
    log_correction_array = SVector(log_correction_2, log_correction_1, log_correction_0, log_correction_1, log_correction_2)

    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    spline_x = cubic_interp(theta_grid, surface.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_z = cubic_interp(theta_grid, surface.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_x = deriv1(spline_x)
    d1_spline_z = deriv1(spline_z)
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    dx_grid = Vector{Float64}(undef, mtheta)
    dz_grid = Vector{Float64}(undef, mtheta)
    d1_spline_x(dx_grid, theta_grid)
    d1_spline_z(dz_grid, theta_grid)

    x_all, z_all = surface.x, surface.z
    use_threads = threaded && Utilities._use_threads()
    nt = use_threads ? min(Threads.nthreads(), n_plus) : 1
    diag_bufs = [zeros(Float64, n_plus) for _ in 1:nt]
    diag_comp_bufs = [zeros(Float64, n_plus) for _ in 1:nt]

    @inline function upper_pair_scalar!(j::Int, k::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
        w = _simpson_weight(k - j, mtheta, dtheta)
        G_n, cn, c0, cn_rev, c0_rev = _green_self_pair(
            x_all[j], z_all[j], x_all[k], z_all[k],
            dx_grid[k], dz_grid[k], dx_grid[j], dz_grid[j],
            n, gamma_prefactor, pn_cache
        )
        @inbounds if j == 1
            if k == n_plus
                D_plus_block[1, n_plus] += cn * w
                D_plus_block[n_plus, 1] += cn_rev * w
                if populate_greenfunction
                    g = G_n * (w * inv_2pi)
                    S_plus[1, n_plus] += g
                    S_plus[n_plus, 1] += g
                end
                _diag_add!(diag, diag_comp, 1, -c0 * w)
                _diag_add!(diag, diag_comp, n_plus, -c0_rev * w)
            else
                D_plus_block[1, k] += _PARITY_SQRT2 * cn * w
                D_plus_block[k, 1] += _PARITY_SQRT2 * cn_rev * w
                if populate_greenfunction
                    g = _PARITY_SQRT2 * G_n * (w * inv_2pi)
                    S_plus[1, k] += g
                    S_plus[k, 1] += g
                end
                _diag_add!(diag, diag_comp, 1, -2.0 * c0 * w)
                _diag_add!(diag, diag_comp, k, -c0_rev * w)
            end
        elseif k == n_plus
            D_plus_block[j, n_plus] += _PARITY_SQRT2 * cn * w
            D_plus_block[n_plus, j] += _PARITY_SQRT2 * cn_rev * w
            if populate_greenfunction
                g = _PARITY_SQRT2 * G_n * (w * inv_2pi)
                S_plus[j, n_plus] += g
                S_plus[n_plus, j] += g
            end
            _diag_add!(diag, diag_comp, j, -c0 * w)
            _diag_add!(diag, diag_comp, n_plus, -2.0 * c0_rev * w)
        else
            cw = cn * w
            crw = cn_rev * w
            D_plus_block[j, k] += cw
            D_minus_block[j-1, k-1] += cw
            D_plus_block[k, j] += crw
            D_minus_block[k-1, j-1] += crw
            if populate_greenfunction
                g = G_n * (w * inv_2pi)
                S_plus[j, k] += g
                S_minus[j-1, k-1] += g
                S_plus[k, j] += g
                S_minus[k-1, j-1] += g
            end
            _diag_add!(diag, diag_comp, j, -c0 * w)
            _diag_add!(diag, diag_comp, k, -c0_rev * w)
        end
        return nothing
    end

    @inline function upper_row!(j::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
        k_first = j + 2
        k_first <= n_plus && upper_pair_scalar!(j, k_first, diag, diag_comp)
        k = j + 3
        if _use_avx512f() && k + 7 <= h
            Threads.atomic_add!(_AVX_PAIR_RANGES, 1)
            xj = x_all[j]; zj = z_all[j]; dxj = dx_grid[j]; dzj = dz_grid[j]
            diag_j = 0.0
            diag_j_comp = 0.0
            is_fixed_j = (j == 1)
            @inbounds while k + 7 <= h
                G_n, cn, c0, cn_rev, c0_rev = _green_pair_vec8(
                    xj, zj, dxj, dzj,
                    _vload8(x_all, k), _vload8(z_all, k), _vload8(dx_grid, k), _vload8(dz_grid, k),
                    n, gamma_prefactor, pn_cache
                )
                w_vec = _simpson_weight_vec8(k - j, dtheta)
                cw = _vmul8(cn, w_vec)
                crw = _vmul8(cn_rev, w_vec)
                c0w = _vmul8(c0, w_vec)
                c0rw = _vmul8(c0_rev, w_vec)
                if is_fixed_j
                    diag_j, diag_j_comp = _compensated_add(diag_j, diag_j_comp, -2.0 * _vsum8(c0w))
                    cw_s = _vmul8(_vb8(_PARITY_SQRT2), cw)
                    crw_s = _vmul8(_vb8(_PARITY_SQRT2), crw)
                    if populate_greenfunction
                        gw = _vmul8(G_n, _vmul8(w_vec, _vb8(_PARITY_SQRT2 * inv_2pi)))
                        for lane in 1:8
                            kk = k + lane - 1
                            D_plus_block[1, kk] += cw_s[lane].value
                            D_plus_block[kk, 1] += crw_s[lane].value
                            S_plus[1, kk] += gw[lane].value
                            S_plus[kk, 1] += gw[lane].value
                            diag[kk] -= c0rw[lane].value
                        end
                    else
                        for lane in 1:8
                            kk = k + lane - 1
                            D_plus_block[1, kk] += cw_s[lane].value
                            D_plus_block[kk, 1] += crw_s[lane].value
                            diag[kk] -= c0rw[lane].value
                        end
                    end
                else
                    diag_j, diag_j_comp = _compensated_add(diag_j, diag_j_comp, -_vsum8(c0w))
                    if populate_greenfunction
                        gw = _vmul8(G_n, _vmul8(w_vec, _vb8(inv_2pi)))
                        for lane in 1:8
                            kk = k + lane - 1
                            c_val = cw[lane].value
                            cr_val = crw[lane].value
                            g_val = gw[lane].value
                            D_plus_block[j, kk] += c_val
                            D_minus_block[j-1, kk-1] += c_val
                            D_plus_block[kk, j] += cr_val
                            D_minus_block[kk-1, j-1] += cr_val
                            S_plus[j, kk] += g_val
                            S_minus[j-1, kk-1] += g_val
                            S_plus[kk, j] += g_val
                            S_minus[kk-1, j-1] += g_val
                            diag[kk] -= c0rw[lane].value
                        end
                    else
                        for lane in 1:8
                            kk = k + lane - 1
                            c_val = cw[lane].value
                            cr_val = crw[lane].value
                            D_plus_block[j, kk] += c_val
                            D_minus_block[j-1, kk-1] += c_val
                            D_plus_block[kk, j] += cr_val
                            D_minus_block[kk-1, j-1] += cr_val
                            diag[kk] -= c0rw[lane].value
                        end
                    end
                end
                k += 8
            end
            _diag_add!(diag, diag_comp, j, diag_j + diag_j_comp)
        end
        while k <= h
            upper_pair_scalar!(j, k, diag, diag_comp)
            k += 1
        end
        k_first < n_plus && upper_pair_scalar!(j, n_plus, diag, diag_comp)
        return nothing
    end

    # Upper-upper pairs (1 <= j < k <= h+1, k >= j+2); round-robin row assignment balances triangular work.
    if use_threads
        Threads.@threads for tid in 1:nt
            local diag_t = diag_bufs[tid]
            local diag_comp_t = diag_comp_bufs[tid]
            for j in tid:nt:(h-1)
                upper_row!(j, diag_t, diag_comp_t)
            end
        end
    else
        for j in 1:(h-1)
            upper_row!(j, diag_bufs[1], diag_comp_bufs[1])
        end
    end

    @inline function lower_row!(j::Int, diag::Vector{Float64}, diag_comp::Vector{Float64})
        # Self-reflected pair (j, σ(j))
        k_self = mtheta + 2 - j
        w_self = _simpson_weight(k_self - j, mtheta, dtheta)
        G_n0, cn0, c00 = green(x_all[j], z_all[j], x_all[k_self], z_all[k_self], dx_grid[k_self], dz_grid[k_self], n; gamma_prefactor, pn_cache)
        @inbounds begin
            D_plus_block[j, j] += cn0 * w_self
            D_minus_block[j-1, j-1] -= cn0 * w_self
            if populate_greenfunction
                g0 = G_n0 * (w_self * inv_2pi)
                S_plus[j, j] += g0
                S_minus[j-1, j-1] -= g0
            end
            _diag_add!(diag, diag_comp, j, -c00 * w_self)
        end

        # Off-diagonal upper-lower pairs: k_low in (h+2):(mtheta+1-j) maps to k' = mtheta + 2 - k_low in (j+1):h.
        k_lo = h + 2
        k_hi = mtheta + 1 - j
        k = k_lo
        if _use_avx512f() && k + 7 <= k_hi
            Threads.atomic_add!(_AVX_PAIR_RANGES, 1)
            xj = x_all[j]; zj = z_all[j]; dxj = dx_grid[j]; dzj = dz_grid[j]
            diag_j = 0.0
            diag_j_comp = 0.0
            @inbounds while k + 7 <= k_hi
                G_n, cn, c0, cn_rev, c0_rev = _green_pair_vec8(
                    xj, zj, dxj, dzj,
                    _vload8(x_all, k), _vload8(z_all, k), _vload8(dx_grid, k), _vload8(dz_grid, k),
                    n, gamma_prefactor, pn_cache
                )
                w_vec = _simpson_weight_vec8(k - j, dtheta)
                cw = _vmul8(cn, w_vec)
                crw = _vmul8(cn_rev, w_vec)
                c0w = _vmul8(c0, w_vec)
                c0rw = _vmul8(c0_rev, w_vec)
                diag_j, diag_j_comp = _compensated_add(diag_j, diag_j_comp, -_vsum8(c0w))
                if populate_greenfunction
                    gw = _vmul8(G_n, _vmul8(w_vec, _vb8(inv_2pi)))
                    for lane in 1:8
                        kp = mtheta + 2 - (k + lane - 1)
                        c_val = cw[lane].value
                        cr_val = crw[lane].value
                        g_val = gw[lane].value
                        D_plus_block[j, kp] += c_val
                        D_minus_block[j-1, kp-1] -= c_val
                        D_plus_block[kp, j] += cr_val
                        D_minus_block[kp-1, j-1] -= cr_val
                        S_plus[j, kp] += g_val
                        S_minus[j-1, kp-1] -= g_val
                        S_plus[kp, j] += g_val
                        S_minus[kp-1, j-1] -= g_val
                        diag[kp] -= c0rw[lane].value
                    end
                else
                    for lane in 1:8
                        kp = mtheta + 2 - (k + lane - 1)
                        c_val = cw[lane].value
                        cr_val = crw[lane].value
                        D_plus_block[j, kp] += c_val
                        D_minus_block[j-1, kp-1] -= c_val
                        D_plus_block[kp, j] += cr_val
                        D_minus_block[kp-1, j-1] -= cr_val
                        diag[kp] -= c0rw[lane].value
                    end
                end
                k += 8
            end
            _diag_add!(diag, diag_comp, j, diag_j + diag_j_comp)
        end
        @inbounds while k <= k_hi
            kp = mtheta + 2 - k
            w = _simpson_weight(k - j, mtheta, dtheta)
            G_n, cn, c0, cn_rev, c0_rev = _green_self_pair(
                x_all[j], z_all[j], x_all[k], z_all[k],
                dx_grid[k], dz_grid[k], dx_grid[j], dz_grid[j],
                n, gamma_prefactor, pn_cache
            )
            cw = cn * w
            crw = cn_rev * w
            D_plus_block[j, kp] += cw
            D_minus_block[j-1, kp-1] -= cw
            D_plus_block[kp, j] += crw
            D_minus_block[kp-1, j-1] -= crw
            if populate_greenfunction
                g = G_n * (w * inv_2pi)
                S_plus[j, kp] += g
                S_minus[j-1, kp-1] -= g
                S_plus[kp, j] += g
                S_minus[kp-1, j-1] -= g
            end
            _diag_add!(diag, diag_comp, j, -c0 * w)
            _diag_add!(diag, diag_comp, kp, -c0_rev * w)
            k += 1
        end
        return nothing
    end

    # Upper-lower pairs (2 <= j <= k' <= h), separated from upper-upper pass for race-free updates.
    if use_threads
        Threads.@threads for tid in 1:nt
            local diag_t = diag_bufs[tid]
            local diag_comp_t = diag_comp_bufs[tid]
            for j in (1+tid):nt:h
                lower_row!(j, diag_t, diag_comp_t)
            end
        end
    else
        for j in 2:h
            lower_row!(j, diag_bufs[1], diag_comp_bufs[1])
        end
    end

    @inbounds for j in 1:n_plus
        diag_sum = 0.0
        diag_comp = 0.0
        for i in eachindex(diag_bufs)
            diag_sum, diag_comp = _diag_merge!(diag_sum, diag_comp, diag_bufs[i], diag_comp_bufs[i], j)
        end
        diag_sum += diag_comp
        D_plus_block[j, j] += diag_sum
        if 2 <= j <= h
            D_minus_block[j-1, j-1] += diag_sum
        end
    end

    # Singular 8-point Gauss quadrature on representative rows j in 1:(h+1).
    @inline function singular_parity_row!(j::Int)
        x_obs, z_obs, theta_obs = x_all[j], z_all[j], theta_grid[j]
        sing_idx = (
            mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
            mod1(j + 1, mtheta), mod1(j + 2, mtheta)
        )
        diag_s = 0.0
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_x(theta_gauss0)
                dx_gauss = d1_spline_x(theta_gauss0)
                z_gauss = spline_z(theta_gauss0)
                dz_gauss = d1_spline_z(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_gauss, dz_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta

                if populate_greenfunction
                    if !is_wall
                        G_n += log((theta_obs - theta_gauss)^2) / x_obs
                    end
                    g_scale = G_n * (wgauss * inv_2pi)
                    for stencil_idx in 1:5
                        _scatter_parity_row!(S_plus, S_minus, j, sing_idx[stencil_idx], g_scale * stencil[stencil_idx], mtheta, h)
                    end
                end

                d_scale = gradG_n * wgauss
                for stencil_idx in 1:5
                    _scatter_parity_row!(D_plus_block, D_minus_block, j, sing_idx[stencil_idx], d_scale * stencil[stencil_idx], mtheta, h)
                end
                diag_s -= gradG_0 * wgauss
            end
        end
        @inbounds begin
            D_plus_block[j, j] += diag_s
            if 2 <= j <= h
                D_minus_block[j-1, j-1] += diag_s
            end
        end
        if populate_greenfunction && !is_wall
            @inbounds for stencil_idx in 1:5
                val = -log_correction_array[stencil_idx] * inv_2pi / x_obs
                _scatter_parity_row!(S_plus, S_minus, j, sing_idx[stencil_idx], val, mtheta, h)
            end
        end
        return nothing
    end

    if use_threads
        Threads.@threads for j in 1:n_plus
            singular_parity_row!(j)
        end
    else
        for j in 1:n_plus
            singular_parity_row!(j)
        end
    end

    if is_wall
        D_plus_block .*= -1.0
        D_minus_block .*= -1.0
    end
    if residue != 0.0
        @inbounds for i in 1:n_plus
            D_plus_block[i, i] += residue
        end
        @inbounds for i in 1:n_minus
            D_minus_block[i, i] += residue
        end
    end
    return nothing
end

"""
    _compute_2D_cross_blocks_parity!(D_plus, D_minus, S_plus, S_minus, plasma, wall, n; threaded=true)

Assemble the Plasma–Wall and Wall–Plasma 2D kernel blocks directly into the even/odd parity
operators `D_plus`, `D_minus`, `S_plus`, `S_minus`, evaluating half as many cross pairs and singular
rows as `_compute_2D_cross_blocks!`.
"""
function _compute_2D_cross_blocks_parity!(
    D_plus::AbstractMatrix{Float64},
    D_minus::AbstractMatrix{Float64},
    S_plus::AbstractMatrix{Float64},
    S_minus::AbstractMatrix{Float64},
    plasma::PlasmaGeometry,
    wall::WallGeometry,
    n::Int;
    threaded::Bool=true
)
    mtheta = length(plasma.x)
    h = mtheta ÷ 2
    n_plus = h + 1
    n_minus = h - 1
    dtheta = 2π / mtheta
    inv_2pi = 1.0 / (2π)
    theta_grid = range(; start=0, length=mtheta, step=dtheta)

    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    spline_xp = cubic_interp(theta_grid, plasma.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_zp = cubic_interp(theta_grid, plasma.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_xp = deriv1(spline_xp)
    d1_spline_zp = deriv1(spline_zp)

    spline_xw = cubic_interp(theta_grid, wall.x; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    spline_zw = cubic_interp(theta_grid, wall.z; bc=PeriodicBC(; endpoint=:exclusive, period=2π))
    d1_spline_xw = deriv1(spline_xw)
    d1_spline_zw = deriv1(spline_zw)
    stencils_left, stencils_right = GL8_LAGRANGE_STENCILS

    dxp_grid = Vector{Float64}(undef, mtheta)
    dzp_grid = Vector{Float64}(undef, mtheta)
    d1_spline_xp(dxp_grid, theta_grid)
    d1_spline_zp(dzp_grid, theta_grid)

    dxw_grid = Vector{Float64}(undef, mtheta)
    dzw_grid = Vector{Float64}(undef, mtheta)
    d1_spline_xw(dxw_grid, theta_grid)
    d1_spline_zw(dzw_grid, theta_grid)

    xp_all, zp_all = plasma.x, plasma.z
    xw_all, zw_all = wall.x, wall.z

    D_pw_p = view(D_plus, 1:n_plus, (n_plus+1):(2n_plus))
    D_wp_p = view(D_plus, (n_plus+1):(2n_plus), 1:n_plus)
    D_pw_m = view(D_minus, 1:n_minus, (n_minus+1):(2n_minus))
    D_wp_m = view(D_minus, (n_minus+1):(2n_minus), 1:n_minus)

    fill!(S_plus, 0.0)
    fill!(S_minus, 0.0)

    use_threads = threaded && Utilities._use_threads()
    nt = use_threads ? min(Threads.nthreads(), n_plus) : 1
    diag_wp_bufs = [zeros(Float64, n_plus) for _ in 1:nt]
    diag_wp_comp_bufs = [zeros(Float64, n_plus) for _ in 1:nt]

    @inline function cross_fixed_scalar!(j::Int, k::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        d = mod(k - j, mtheta)
        w = _simpson_weight(d, mtheta, dtheta)
        G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_cross_pair(
            xp_all[j], zp_all[j], xw_all[k], zw_all[k],
            dxp_grid[j], dzp_grid[j], dxw_grid[k], dzw_grid[k],
            n, gamma_prefactor, pn_cache
        )
        @inbounds if k == 1 || k == n_plus
            D_pw_p[j, k] += cn_pw * w
            D_pw_p[j, j] -= c0_pw * w
            D_wp_p[k, j] += cn_wp * w
            S_plus[k, j] += G_n * (w * inv_2pi)
            _diag_add!(diag_wp, diag_wp_comp, k, -c0_wp * w)
        else
            D_pw_p[j, k] += _PARITY_SQRT2 * cn_pw * w
            D_pw_p[j, j] -= 2.0 * c0_pw * w
            D_wp_p[k, j] += _PARITY_SQRT2 * cn_wp * w
            S_plus[k, j] += _PARITY_SQRT2 * G_n * (w * inv_2pi)
            _diag_add!(diag_wp, diag_wp_comp, k, -c0_wp * w)
        end
        return nothing
    end

    @inline function cross_fixed_range!(j::Int, k1::Int, k2::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        k = k1
        if _use_avx512f() && k + 7 <= k2
            Threads.atomic_add!(_AVX_PAIR_RANGES, 1)
            xp = xp_all[j]; zp = zp_all[j]; dxp = dxp_grid[j]; dzp = dzp_grid[j]
            diag_pw_j = 0.0
            diag_pw_comp = 0.0
            @inbounds while k + 7 <= k2
                G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_pair_vec8(
                    xp, zp, dxp, dzp,
                    _vload8(xw_all, k), _vload8(zw_all, k), _vload8(dxw_grid, k), _vload8(dzw_grid, k),
                    n, gamma_prefactor, pn_cache
                )
                w_vec = _simpson_weight_vec8(mod(k - j, mtheta), dtheta)
                cnpw_s = _vmul8(_vb8(_PARITY_SQRT2), _vmul8(cn_pw, w_vec))
                cnwp_s = _vmul8(_vb8(_PARITY_SQRT2), _vmul8(cn_wp, w_vec))
                c0pw_w = _vmul8(c0_pw, w_vec)
                c0wp_w = _vmul8(c0_wp, w_vec)
                g_s = _vmul8(G_n, _vmul8(w_vec, _vb8(_PARITY_SQRT2 * inv_2pi)))
                diag_pw_j, diag_pw_comp = _compensated_add(diag_pw_j, diag_pw_comp, -2.0 * _vsum8(c0pw_w))
                for lane in 1:8
                    kk = k + lane - 1
                    D_pw_p[j, kk] += cnpw_s[lane].value
                    D_wp_p[kk, j] += cnwp_s[lane].value
                    S_plus[kk, j] += g_s[lane].value
                    _diag_add!(diag_wp, diag_wp_comp, kk, -c0wp_w[lane].value)
                end
                k += 8
            end
            @inbounds D_pw_p[j, j] += diag_pw_j + diag_pw_comp
        end
        while k <= k2
            cross_fixed_scalar!(j, k, diag_wp, diag_wp_comp)
            k += 1
        end
        return nothing
    end

    @inline function cross_paired_scalar!(j::Int, k::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        d = mod(k - j, mtheta)
        w = _simpson_weight(d, mtheta, dtheta)
        G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_cross_pair(
            xp_all[j], zp_all[j], xw_all[k], zw_all[k],
            dxp_grid[j], dzp_grid[j], dxw_grid[k], dzw_grid[k],
            n, gamma_prefactor, pn_cache
        )
        @inbounds begin
            c0_pw_w = c0_pw * w
            D_pw_p[j, j] -= c0_pw_w
            D_pw_m[j-1, j-1] -= c0_pw_w
            if k == 1 || k == n_plus
                D_pw_p[j, k] += _PARITY_SQRT2 * cn_pw * w
                D_wp_p[k, j] += _PARITY_SQRT2 * cn_wp * w
                S_plus[k, j] += _PARITY_SQRT2 * G_n * (w * inv_2pi)
                _diag_add!(diag_wp, diag_wp_comp, k, -2.0 * c0_wp * w)
            elseif k <= h
                pw_v = cn_pw * w
                wp_v = cn_wp * w
                g_v = G_n * (w * inv_2pi)
                D_pw_p[j, k] += pw_v
                D_pw_m[j-1, k-1] += pw_v
                D_wp_p[k, j] += wp_v
                D_wp_m[k-1, j-1] += wp_v
                S_plus[k, j] += g_v
                S_minus[k-1, j-1] += g_v
                _diag_add!(diag_wp, diag_wp_comp, k, -c0_wp * w)
            else
                kp = mtheta + 2 - k
                pw_v = cn_pw * w
                wp_v = cn_wp * w
                g_v = G_n * (w * inv_2pi)
                D_pw_p[j, kp] += pw_v
                D_pw_m[j-1, kp-1] -= pw_v
                D_wp_p[kp, j] += wp_v
                D_wp_m[kp-1, j-1] -= wp_v
                S_plus[kp, j] += g_v
                S_minus[kp-1, j-1] -= g_v
                _diag_add!(diag_wp, diag_wp_comp, kp, -c0_wp * w)
            end
        end
        return nothing
    end

    @inline function cross_paired_range!(j::Int, k1::Int, k2::Int, is_lower::Bool, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        k = k1
        if _use_avx512f() && k + 7 <= k2
            Threads.atomic_add!(_AVX_PAIR_RANGES, 1)
            xp = xp_all[j]; zp = zp_all[j]; dxp = dxp_grid[j]; dzp = dzp_grid[j]
            diag_pw_j = 0.0
            diag_pw_comp = 0.0
            @inbounds while k + 7 <= k2
                G_n, cn_pw, c0_pw, cn_wp, c0_wp = _green_pair_vec8(
                    xp, zp, dxp, dzp,
                    _vload8(xw_all, k), _vload8(zw_all, k), _vload8(dxw_grid, k), _vload8(dzw_grid, k),
                    n, gamma_prefactor, pn_cache
                )
                w_vec = _simpson_weight_vec8(mod(k - j, mtheta), dtheta)
                cnpw_w = _vmul8(cn_pw, w_vec)
                c0pw_w = _vmul8(c0_pw, w_vec)
                cnwp_w = _vmul8(cn_wp, w_vec)
                c0wp_w = _vmul8(c0_wp, w_vec)
                g_w = _vmul8(G_n, _vmul8(w_vec, _vb8(inv_2pi)))
                diag_pw_j, diag_pw_comp = _compensated_add(diag_pw_j, diag_pw_comp, -_vsum8(c0pw_w))
                if is_lower
                    for lane in 1:8
                        kp = mtheta + 2 - (k + lane - 1)
                        pw_v = cnpw_w[lane].value
                        wp_v = cnwp_w[lane].value
                        g_v = g_w[lane].value
                        D_pw_p[j, kp] += pw_v
                        D_pw_m[j-1, kp-1] -= pw_v
                        D_wp_p[kp, j] += wp_v
                        D_wp_m[kp-1, j-1] -= wp_v
                        S_plus[kp, j] += g_v
                        S_minus[kp-1, j-1] -= g_v
                        _diag_add!(diag_wp, diag_wp_comp, kp, -c0wp_w[lane].value)
                    end
                else
                    for lane in 1:8
                        kk = k + lane - 1
                        pw_v = cnpw_w[lane].value
                        wp_v = cnwp_w[lane].value
                        g_v = g_w[lane].value
                        D_pw_p[j, kk] += pw_v
                        D_pw_m[j-1, kk-1] += pw_v
                        D_wp_p[kk, j] += wp_v
                        D_wp_m[kk-1, j-1] += wp_v
                        S_plus[kk, j] += g_v
                        S_minus[kk-1, j-1] += g_v
                        _diag_add!(diag_wp, diag_wp_comp, kk, -c0wp_w[lane].value)
                    end
                end
                k += 8
            end
            @inbounds begin
                diag_pw_total = diag_pw_j + diag_pw_comp
                D_pw_p[j, j] += diag_pw_total
                D_pw_m[j-1, j-1] += diag_pw_total
            end
        end
        while k <= k2
            cross_paired_scalar!(j, k, diag_wp, diag_wp_comp)
            k += 1
        end
        return nothing
    end

    @inline function cross_parity_row!(j::Int, diag_wp::Vector{Float64}, diag_wp_comp::Vector{Float64})
        if j == 1
            3 <= n_plus && cross_fixed_scalar!(1, 3, diag_wp, diag_wp_comp)
            4 <= h && cross_fixed_range!(1, 4, h, diag_wp, diag_wp_comp)
            n_plus > 3 && cross_fixed_scalar!(1, n_plus, diag_wp, diag_wp_comp)
        elseif j == n_plus
            cross_fixed_scalar!(n_plus, 1, diag_wp, diag_wp_comp)
            2 <= h - 2 && cross_fixed_range!(n_plus, 2, h - 2, diag_wp, diag_wp_comp)
            h - 1 >= 2 && cross_fixed_scalar!(n_plus, h - 1, diag_wp, diag_wp_comp)
        else
            j >= 3 && cross_paired_scalar!(j, 1, diag_wp, diag_wp_comp)
            2 <= j - 3 && cross_paired_range!(j, 2, j - 3, false, diag_wp, diag_wp_comp)
            j - 2 >= 2 && cross_paired_scalar!(j, j - 2, diag_wp, diag_wp_comp)

            j + 2 <= h && cross_paired_scalar!(j, j + 2, diag_wp, diag_wp_comp)
            j + 3 <= h && cross_paired_range!(j, j + 3, h, false, diag_wp, diag_wp_comp)
            j <= h - 1 && cross_paired_scalar!(j, n_plus, diag_wp, diag_wp_comp)

            k_lo = h + 2
            k_hi = mtheta
            if k_lo <= k_hi
                if j == h
                    cross_paired_scalar!(j, k_lo, diag_wp, diag_wp_comp)
                    k_lo += 1
                end
                if j == 2 && k_lo <= k_hi
                    cross_paired_scalar!(j, k_hi, diag_wp, diag_wp_comp)
                    k_hi -= 1
                end
                k_lo <= k_hi && cross_paired_range!(j, k_lo, k_hi, true, diag_wp, diag_wp_comp)
            end
        end
        return nothing
    end

    if use_threads
        Threads.@threads for tid in 1:nt
            local diag_t = diag_wp_bufs[tid]
            local diag_comp_t = diag_wp_comp_bufs[tid]
            for j in tid:nt:n_plus
                cross_parity_row!(j, diag_t, diag_comp_t)
            end
        end
    else
        for j in 1:n_plus
            cross_parity_row!(j, diag_wp_bufs[1], diag_wp_comp_bufs[1])
        end
    end

    @inbounds for k in 1:n_plus
        diag_sum = 0.0
        diag_comp = 0.0
        for i in eachindex(diag_wp_bufs)
            diag_sum, diag_comp = _diag_merge!(diag_sum, diag_comp, diag_wp_bufs[i], diag_wp_comp_bufs[i], k)
        end
        diag_sum += diag_comp
        D_wp_p[k, k] += diag_sum
        if 2 <= k <= h
            D_wp_m[k-1, k-1] += diag_sum
        end
    end

    @inline function singular_pw_parity_row!(j::Int)
        x_obs, z_obs, theta_obs = xp_all[j], zp_all[j], theta_grid[j]
        sing_idx = (
            mod1(j - 2, mtheta), mod1(j - 1, mtheta), j,
            mod1(j + 1, mtheta), mod1(j + 2, mtheta)
        )
        diag_s = 0.0
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_xw(theta_gauss0)
                dx_gauss = d1_spline_xw(theta_gauss0)
                z_gauss = spline_zw(theta_gauss0)
                dz_gauss = d1_spline_zw(theta_gauss0)
                _, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_gauss, dz_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta
                d_scale = gradG_n * wgauss
                for stencil_idx in 1:5
                    _scatter_parity_row!(D_pw_p, D_pw_m, j, sing_idx[stencil_idx], d_scale * stencil[stencil_idx], mtheta, h)
                end
                diag_s -= gradG_0 * wgauss
            end
        end
        @inbounds begin
            D_pw_p[j, j] += diag_s
            if 2 <= j <= h
                D_pw_m[j-1, j-1] += diag_s
            end
        end
        return nothing
    end

    @inline function singular_wp_parity_row!(k::Int)
        x_obs, z_obs, theta_obs = xw_all[k], zw_all[k], theta_grid[k]
        sing_idx = (
            mod1(k - 2, mtheta), mod1(k - 1, mtheta), k,
            mod1(k + 1, mtheta), mod1(k + 2, mtheta)
        )
        diag_s = 0.0
        for leftpanel in (true, false)
            gauss_mid = theta_obs + (leftpanel ? -dtheta : dtheta)
            @inbounds for ig in 1:8
                theta_gauss = gauss_mid + GL8.x[ig] * dtheta
                theta_gauss0 = mod(theta_gauss, 2π)
                x_gauss = spline_xp(theta_gauss0)
                dx_gauss = d1_spline_xp(theta_gauss0)
                z_gauss = spline_zp(theta_gauss0)
                dz_gauss = d1_spline_zp(theta_gauss0)
                G_n, gradG_n, gradG_0 = green(x_obs, z_obs, x_gauss, z_gauss, dx_gauss, dz_gauss, n; gamma_prefactor, pn_cache)

                stencil = leftpanel ? stencils_left[ig] : stencils_right[ig]
                wgauss = GL8.w[ig] * dtheta
                d_scale = gradG_n * wgauss
                g_scale = G_n * (wgauss * inv_2pi)
                for stencil_idx in 1:5
                    c = sing_idx[stencil_idx]
                    s_w = stencil[stencil_idx]
                    _scatter_parity_row!(D_wp_p, D_wp_m, k, c, d_scale * s_w, mtheta, h)
                    _scatter_parity_row!(S_plus, S_minus, k, c, g_scale * s_w, mtheta, h)
                end
                diag_s -= gradG_0 * wgauss
            end
        end
        @inbounds begin
            D_wp_p[k, k] += diag_s
            if 2 <= k <= h
                D_wp_m[k-1, k-1] += diag_s
            end
        end
        return nothing
    end

    if use_threads
        Threads.@threads for j in 1:n_plus
            singular_pw_parity_row!(j)
            singular_wp_parity_row!(j)
        end
    else
        for j in 1:n_plus
            singular_pw_parity_row!(j)
            singular_wp_parity_row!(j)
        end
    end

    D_pw_p .*= -1.0
    D_pw_m .*= -1.0
    @inbounds for i in 1:n_plus
        D_pw_p[i, i] -= 2.0
    end
    @inbounds for i in 1:n_minus
        D_pw_m[i, i] -= 2.0
    end
    return nothing
end
