# Precomputed constants for the 32-point Gauss quadrature in Pn_minus_half_2007!: node constants fixed at load
# time, and a per-n sinh/cosh cache (independent of s) behind a SpinLock that callers query once per kernel call.

# ── Quadrature node constants (integration limits: xl=0, xu=5) ───────────────
# Uses gausslegendre(32) directly because this file is included before Kernel2D.jl.
# _PN_TG02[ig]   = tg0² = (agaus + x[ig] * bgaus)²
# _PN_WANUMR[ig] = w[ig] * tg0 * exp(-tg0²)
const _PN_AGAUS = 2.5
const _PN_BGAUS = 2.5
const (_PN_TG02, _PN_WANUMR) = let
    x32, w32 = gausslegendre(32)
    tg0 = [_PN_AGAUS + x32[i] * _PN_BGAUS for i in 1:32]
    tg02 = NTuple{32,Float64}(t * t for t in tg0)
    wanumr = NTuple{32,Float64}(w32[i] * tg0[i] * exp(-tg0[i]^2) for i in 1:32)
    (tg02, wanumr)
end

# ── Per-n sinh/cosh cache ────────────────────────────────────────────────────

"""
    PnQuadEntry

Cached hyperbolic quadrature values for the 32-point Gaussian quadrature at toroidal mode number `n`,
stored as fixed 32-tuples indexed by Gauss node `ig` (so the hot kernel loop has no heap indirections),
plus the n-only scale factors of the final Legendre values.

## Fields

  - `sinh::NTuple{32,Float64}`: `sinh(tg0²/(2n))` at the 32 Gauss nodes
  - `cosh::NTuple{32,Float64}`: `cosh(tg0²/(2n))` at the 32 Gauss nodes
  - `sinhp::NTuple{32,Float64}`: `sinh(tg0²/(2n+2))` at the 32 Gauss nodes
  - `coshp::NTuple{32,Float64}`: `cosh(tg0²/(2n+2))` at the 32 Gauss nodes
  - `sh2::NTuple{32,Float64}`: `sinh²(tg0²/(2n))` at the 32 Gauss nodes
  - `shch::NTuple{32,Float64}`: `sinh(tg0²/(2n)) * cosh(tg0²/(2n))` at the 32 Gauss nodes
  - `shp2::NTuple{32,Float64}`: `sinh²(tg0²/(2n+2))` at the 32 Gauss nodes
  - `shchp::NTuple{32,Float64}`: `sinh(tg0²/(2n+2)) * cosh(tg0²/(2n+2))` at the 32 Gauss nodes
  - `gauss_norm_n::Float64`: `√2 / (n √π Γ(1/2 - n))` prefactor for `P^n_{-1/2}`
  - `gauss_norm_np1::Float64`: `√2 / ((n+1) √π Γ(-1/2 - n))` prefactor for `P^{n+1}_{-1/2}`
"""
struct PnQuadEntry
    sinh::NTuple{32,Float64}
    cosh::NTuple{32,Float64}
    sinhp::NTuple{32,Float64}
    coshp::NTuple{32,Float64}

    sh2::NTuple{32,Float64}
    shch::NTuple{32,Float64}
    shp2::NTuple{32,Float64}
    shchp::NTuple{32,Float64}

    gauss_norm_n::Float64
    gauss_norm_np1::Float64
end

const MAX_PN_CACHE_ENTRIES = 32
const MAX_CACHE_ENTRIES = 32

const _PN_CACHE = Dict{Int,PnQuadEntry}()
const _PN_CACHE_ORDER = Int[]
const _PN_CACHE_LOCK = Threads.SpinLock()

"""
    reset_caches!()

Empty Vacuum's run-filled module-level caches: the per-n Legendre quadrature entries, the
singular-quadrature data, and the 3D kernel workspace pool. Called after the precompile workload
so no run state is serialized into the package image.
"""
function reset_caches!()
    @lock _PN_CACHE_LOCK begin
        empty!(_PN_CACHE)
        empty!(_PN_CACHE_ORDER)
    end
    @lock _SINGULAR_QUAD_LOCK begin
        SINGULAR_QUAD_CACHE[] = nothing
        empty!(_SINGULAR_QUAD_DICT)
        empty!(_SINGULAR_QUAD_ORDER)
    end
    @lock _KERNEL_WS_LOCK begin
        _KERNEL_WS_GEN[] += 1
        empty!(_KERNEL_WS_CACHE)
        empty!(_KERNEL_WS_ORDER)
    end
    return nothing
end

"""
    get_pn_quad_cache(n::Int) -> PnQuadEntry

Return cached sinh/cosh values for toroidal mode `n`, computing on first access. The cache is a
capacity-bounded FIFO (`MAX_PN_CACHE_ENTRIES`) so arbitrary mode sweeps stay bounded in memory.
Takes a lock, so call it once per kernel call and pass the entry down.
"""
function get_pn_quad_cache(n::Int)
    @lock _PN_CACHE_LOCK begin
        haskey(_PN_CACHE, n) && return _PN_CACHE[n]
        if length(_PN_CACHE) >= MAX_PN_CACHE_ENTRIES
            old = popfirst!(_PN_CACHE_ORDER)
            delete!(_PN_CACHE, old)
        end
        entry = _make_pn_quad_entry(n)
        _PN_CACHE[n] = entry
        push!(_PN_CACHE_ORDER, n)
        return entry
    end
end

function _make_pn_quad_entry(n::Int)
    @assert n >= 1 "PnQuadEntry is only defined for n ≥ 1 (Γ(1/2 - n) diverges at n = 0)"
    inv_2n = 1.0 / (2.0 * n)
    inv_2np2 = 1.0 / (2.0 * n + 2.0)
    sh = ntuple(ig -> sinh(_PN_TG02[ig] * inv_2n), 32)
    ch = ntuple(ig -> cosh(_PN_TG02[ig] * inv_2n), 32)
    shp = ntuple(ig -> sinh(_PN_TG02[ig] * inv_2np2), 32)
    chp = ntuple(ig -> cosh(_PN_TG02[ig] * inv_2np2), 32)
    sh2 = ntuple(ig -> sh[ig] * sh[ig], 32)
    shch = ntuple(ig -> sh[ig] * ch[ig], 32)
    shp2 = ntuple(ig -> shp[ig] * shp[ig], 32)
    shchp = ntuple(ig -> shp[ig] * chp[ig], 32)

    # Γ(1/2 - n) = √π / ∏_{i=1}^{n} (1/2 - i) for n ≥ 1
    sqpi = sqrt(π)
    gamn = sqpi / prod(0.5 - i for i in 1:n)  # Γ(1/2 - n)
    gamp = -gamn / (n + 0.5)                   # Γ(-1/2 - n) = Γ(1/2 - (n+1)), via Γ(z-1) = Γ(z)/(z-1)

    sqtwo = sqrt(2.0)
    gauss_norm_n = sqtwo / (n * sqpi * gamn)
    gauss_norm_np1 = sqtwo / ((n + 1.0) * sqpi * gamp)

    return PnQuadEntry(sh, ch, shp, chp, sh2, shch, shp2, shchp, gauss_norm_n, gauss_norm_np1)
end
