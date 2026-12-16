# Fast unit and negative-control tests for the physical acceptance suite.
#
# These tests use only synthetic spectra and rational functions; the frozen-deck runs live in
# `verification/physical_acceptance/run_all.jl` and are not part of the unit-test budget.

module PhysicalAcceptanceTests

using Test
using LinearAlgebra
using Random
using HDF5

import GeneralizedPerturbedEquilibrium

const _PA_ROOT = joinpath(@__DIR__, "..", "verification", "physical_acceptance")
include(joinpath(_PA_ROOT, "run_all.jl"))

@testset "physical acceptance: BigFloat Jacobi eigenproblem" begin
    rng = MersenneTwister(20261213)
    A = randn(rng, ComplexF64, 12, 12)
    H = A' * A
    e = sort(jacobi_eig_herm!(copy(H)))
    ref = sort(eigvals(Hermitian(H)))
    @test length(e) == length(ref)
    @test maximum(abs.(e .- ref)) <= 1e-10 * maximum(abs, ref)
    @test isempty(jacobi_eig_herm!(zeros(ComplexF64, 0, 0)))

    setprecision(128) do
        B = BigFloat.(real.(A)) .+ im * BigFloat.(imag.(A))
        eb = sort(jacobi_eig_herm!(B' * B))
        @test maximum(abs.(Float64.(eb) .- ref)) <= 1e-9 * maximum(abs, ref)
    end

    # The BigFloat Gram eigenvalues are the squared singular values; compare directly with
    # LAPACK's Float64 svdvals on a non-square matrix.
    C = randn(rng, ComplexF64, 9, 16)
    s64 = svdvals(C)
    setprecision(128) do
        Cb = BigFloat.(real.(C)) .+ im * BigFloat.(imag.(C))
        eb = sort(jacobi_eig_herm!(Cb' * Cb); rev=true)
        sb = sqrt.(max.(eb, zero(BigFloat)))
        @test length(sb) >= length(s64)
        @test maximum(abs.(Float64.(sb[1:length(s64)]) .- s64)) <= 1e-9 * first(s64)
        @test maximum(abs.(Float64.(sb[(length(s64) + 1):end]))) <= 1e-10 * first(s64)
    end

    H2 = [2.0 1.0im; -1.0im 3.0]
    e2 = sort(jacobi_eig_herm!(copy(H2)))
    @test isapprox(e2[1], (5 - sqrt(5)) / 2; rtol=1e-12)
    @test isapprox(e2[2], (5 + sqrt(5)) / 2; rtol=1e-12)
end

@testset "physical acceptance: coil identifiability controls" begin
    pos = synthetic_control(:positive)
    @test pos.verdict.identifiable
    @test pos.verdict.reason == :converged_full_rank
    @test pos.verdict.rel_sv_min > 1e-6
    @test pos.verdict.convergence < 1e-3
    @test pos.offset_error < 1e-2

    neg = synthetic_control(:negative)
    @test !neg.verdict.identifiable
    @test neg.verdict.reason == :vanishing_nominal_resonant_spectrum

    # A nominal signal whose derivatives are at the subtraction-noise floor must be rejected
    # even though its 2x2 matrix is numerically nonsingular.
    b0 = 1.0e-4 + 2.0e-5im
    noise = complex(1e-18, -2e-18)
    records = [fd_record(h, b0, noise, noise, 0.0) for h in (1e-2, 1e-3, 1e-4)]
    verdict = classify_identifiability(records)
    @test !verdict.identifiable
    @test verdict.reason == :roundoff_dominated_rank

    # Swapping derivative columns (Sx <-> Sy) must trip convergence even when hypot(Sx, Sy) is unchanged.
    swap_recs = [
        fd_record(1e-2, 1.0, 1.0 + 0.0im, 0.0 + 1.0im, 0.0),
        fd_record(1e-3, 1.0, 0.0 + 1.0im, 1.0 + 0.0im, 0.0),
    ]
    swap_v = classify_identifiability(swap_recs)
    @test !swap_v.identifiable && swap_v.reason === :nonconvergent_step_size
    @test isapprox(swap_v.convergence, sqrt(2); rtol=1e-12)

    # Fixed-h grid sweep must pick the finest (mtheta, nzeta) and report finite matrix convergence
    # even when rank is roundoff-dominated.
    grid_recs = [
        fd_record(1e-3, 1.0e-4, 1e-18 + 0im, 0 + 1e-18im, 0.0; kind=:grid, mtheta=64, nzeta=16),
        fd_record(1e-3, 1.0e-4, 2e-18 + 0im, 0 + 2e-18im, 0.0; kind=:grid, mtheta=128, nzeta=32),
        fd_record(1e-3, 1.0e-4, 5e-18 + 0im, 0 + 5e-18im, 0.0; kind=:grid, mtheta=256, nzeta=64),
    ]
    gv = classify_identifiability(grid_recs)
    @test !gv.identifiable && gv.reason === :roundoff_dominated_rank
    @test isfinite(gv.convergence) && gv.convergence > 0
    @test isapprox(gv.rel_sv_min, 5e-18 * 1e-3 / 1e-4; rtol=1e-12)

    # An exact centered hoop has zero n = 1 moment, so an n = 1 nominal source is undefined.
    hoop = points_moment(loop_points(; radius=1.0, center=(0.0, 0.0, 0.0), n=256))
    @test abs(hoop) < 1e-12
end

@testset "physical acceptance: argument-principle winding" begin
    z = complex(-0.2, -0.1)
    p1 = complex(-0.5, -0.4)
    p2 = complex(0.3, 0.6)
    f(Q) = (ComplexF64(Q) - z) / ((ComplexF64(Q) - p1) * (ComplexF64(Q) - p2))

    outer = winding_number_box(f, (-1.0, 1.0), (-1.0, 1.0))
    @test outer.valid
    @test outer.max_step < π / 4
    @test outer.winding == -1       # one zero, two poles

    zero_box = winding_number_box(f, (-0.45, 0.05), (-0.35, 0.15))
    @test zero_box.valid && zero_box.winding == 1
    pole_box = winding_number_box(f, (0.05, 0.55), (0.35, 0.85))
    @test pole_box.valid && pole_box.winding == -1

    # A double zero counts two; a zero-pole pair inside counts zero.
    g(Q) = (ComplexF64(Q) - z)^2
    @test winding_number_box(g, (-0.5, 0.2), (-0.5, 0.3)).winding == 2
    h(Q) = (ComplexF64(Q) - z) / (ComplexF64(Q) - p1)
    @test winding_number_box(h, (-0.6, 0.0), (-0.5, 0.0)).winding == 0

    # 4-fold symmetric z^4 - (1/4)^4 encloses 4 zeros and must never alias to winding 0.
    f4(Q) = ComplexF64(Q)^4 - (0.25)^4
    w4 = winding_number_box(f4, (-1.0, 1.0), (-1.0, 1.0))
    @test w4.valid && w4.winding == 4 && w4.max_step < π / 4 && !w4.certified_between_samples

    # Adversarial narrow boundary dipole (width 2e-5 at midpoint of 66-segment grid):
    # without an inter-sample bound, sampled winding explicitly reports certified_between_samples=false;
    # with an exact segmentwise derivative bound, it subdivides and certifies exact winding +1.
    a_dip = complex(35 / 66, -0.99999)
    b_dip = complex(35 / 66, -1.00001)
    f_dip(Q) = (ComplexF64(Q) - a_dip) / (ComplexF64(Q) - b_dip)
    dbound_dip(z0, z1) = begin
        d = _segment_point_dist(z0, z1, b_dip)
        d > 0.0 ? abs(a_dip - b_dip) / d^2 : Inf
    end
    w_dip_uncert = winding_number_box(f_dip, (-1.0, 1.0), (-1.0, 1.0))
    @test !w_dip_uncert.certified_between_samples && w_dip_uncert.max_segment_length > 0.0
    w_dip_cert = winding_number_box(f_dip, (-1.0, 1.0), (-1.0, 1.0); deriv_bound=dbound_dip)
    @test w_dip_cert.valid && w_dip_cert.certified_between_samples && w_dip_cert.winding == 1 && w_dip_cert.max_step < π / 4

    # Segment budget must be enforced BEFORE allocating or evaluating seed points (including refinement),
    # and must never overflow Int arithmetic on extreme min_samples_per_edge or max_segments values.
    calls = Ref(0)
    f_counted(Q) = (calls[] += 1; ComplexF64(Q) - complex(0.1, 0.2))
    w_low = winding_number_box(f_counted, (-1.0, 1.0), (-1.0, 1.0); min_samples_per_edge=33, max_segments=20)
    @test !w_low.valid && w_low.reason === :segment_budget && w_low.segments == 0 && calls[] == 0
    w_ref_low = winding_number_box(f_counted, (-1.0, 1.0), (-1.0, 1.0); min_samples_per_edge=33, max_segments=200, verify_refinement=true)
    @test !w_ref_low.valid && w_ref_low.reason === :segment_budget && w_ref_low.segments == 0 && calls[] == 0
    for n_big in (1 << 62, typemax(Int)), vref in (true, false), cap in (20, typemax(Int))
        w_ovf = winding_number_box(f_counted, (-1.0, 1.0), (-1.0, 1.0);
            min_samples_per_edge=n_big, max_segments=cap, verify_refinement=vref)
        @test !w_ovf.valid && w_ovf.reason === :segment_budget && w_ovf.segments == 0 && calls[] == 0
    end
    # Huge max_segments with ordinary sampling must work without overflow in subdivision checks.
    w_huge_cap = winding_number_box(f_dip, (-1.0, 1.0), (-1.0, 1.0);
        min_samples_per_edge=33, max_segments=typemax(Int), deriv_bound=dbound_dip)
    @test w_huge_cap.valid && w_huge_cap.certified_between_samples && w_huge_cap.winding == 1
    # Subdivision mid-pass must also respect max_segments without exceeding the budget.
    w_sub_cap = winding_number_box(f_dip, (-1.0, 1.0), (-1.0, 1.0);
        min_samples_per_edge=33, max_segments=150, verify_refinement=false, deriv_bound=dbound_dip)
    @test !w_sub_cap.valid && w_sub_cap.reason === :segment_budget && w_sub_cap.segments <= 150

    control = tearing_negative_control()
    @test control.detected_extra_pole
    @test control.certified_between_samples
    @test control.max_step_ok
    @test control.inferred_poles == 2

    # slayer_5_1_parameters must map Delta_prime_norm [1/m] into delta_n and d_beta [m] into d_beta.
    mktempdir() do d
        h5p = joinpath(d, "slayer_units.h5")
        h5open(h5p, "w") do f
            ps = create_group(f, "Tearing/PerSurface")
            ps["rational_index"] = Int[1]
            ps["m"] = Int[5]
            ps["n"] = Int[1]
            ps["tau"] = Float64[1.0]
            ps["S"] = Float64[2.0e7]
            ps["c_beta"] = Float64[0.1]
            ps["D_norm"] = Float64[0.2]
            ps["P_perp"] = Float64[1.0]
            ps["P_tor"] = Float64[1.0]
            ps["Q_e"] = Float64[0.5]
            ps["Q_i"] = Float64[-0.5]
            ps["iota_e"] = Float64[0.5]
            ps["tau_k"] = Float64[1.0e-4]
            ps["tau_R"] = Float64[1.0]
            ps["Delta_prime_norm"] = Float64[516.0636971871593]
            ps["rs"] = Float64[0.526]
            ps["R0"] = Float64[1.7]
            ps["bt"] = Float64[2.0]
            ps["sval_r"] = Float64[2.5]
            ps["D_R"] = Float64[-0.01]
            ps["D_geo"] = Float64[0.0]
            ps["eta"] = Float64[1.0e-7]
            ps["d_beta"] = Float64[0.0018461155712777403]
            ps["D_c_offset"] = Float64[0.0]
            ps["D_c_type"] = String["none"]
            ps["k_ref"] = Float64[1.0]
            ps["alpha_mercier"] = Float64[0.5]
            ps["Delta_prime_matrix_rs"] = reshape(ComplexF64[-1911.13 + 0.0im], 1, 1)
        end
        parsed = slayer_5_1_parameters(h5p)
        p51 = parsed.params[parsed.k]
        @test p51.delta_n == 516.0636971871593
        @test p51.d_beta == 0.0018461155712777403
        @test p51.delta_n != p51.d_beta
    end
end

@testset "physical acceptance: kinetic conditioning and negative control" begin
    knots = collect(range(0.0, 1.0; length=8))
    zeros_like(y) = zeros(size(y))
    make(vals) = begin
        y = repeat(reshape(Float64.(vals), 1, :), length(knots), 1)
        (knots, y, zeros_like(y))
    end
    q = make([0.0])
    F0 = make([1.0, 0.0, 0.0, 1.0e6])
    Z = make([0.0, 0.0, 0.0, 0.0])
    data = (; pl=(q, F0, Z, Z, Z), mlow=10, n=1, m=2, peak=0.5)

    base = kinetic_condition(data, 0.5)
    @test isapprox(base.cond, 1.21e6; rtol=1e-10)
    setprecision(128) do
        big = kinetic_condition(data, 0.5; precision=BigFloat)
        @test isapprox(Float64(big.cond), base.cond; rtol=1e-10)
    end

    negative = negative_control(data, 0.5; gate_tolerance=1e-5)
    @test negative.gate_status == :detected_failure
    @test negative.relative_change > 1e-5
    @test negative.tiny_relative_change < 1e-5

    # Newton polish on a rational zero and pole, independent of the solver.
    f(Q) = (ComplexF64(Q) - complex(0.3, -0.2)) / (ComplexF64(Q) - complex(-0.4, 0.1))
    root = newton_polish(f, complex(0.25, -0.15); radius=0.2)
    @test root.converged
    @test abs(root.q - complex(0.3, -0.2)) < 1e-9
    pole = newton_polish(f, complex(-0.38, 0.12); radius=0.2, pole=true)
    @test pole.converged
    @test abs(pole.q - complex(-0.4, 0.1)) < 1e-9

    # Pole polish must never treat a zero, NaN, or mixed Inf+NaN residual as a converged pole,
    # total displacement must stay within radius, slight residual drops must not claim convergence,
    # and a zero on the winding-box boundary must be rejected explicitly.
    @test !newton_polish(Q -> ComplexF64(Q), complex(0.0, 0.0); radius=0.2, pole=true).converged
    @test !newton_polish(Q -> ComplexF64(NaN, NaN), complex(0.1, 0.1); radius=0.2, pole=true).converged
    @test !newton_polish(Q -> ComplexF64(Inf, NaN), complex(0.0, 0.0); radius=0.2, pole=true).converged
    @test !newton_polish(Q -> ComplexF64(NaN, Inf), complex(0.0, 0.0); radius=0.2, pole=true).converged
    @test !newton_polish(Q -> ComplexF64(-Inf, NaN), complex(0.0, 0.0); radius=0.2, pole=true).converged
    @test !newton_polish(Q -> abs(Q) < 1e-12 ? complex(10.0, 0.0) : ComplexF64(Inf, NaN),
        complex(0.0, 0.0); radius=0.2, pole=true).converged
    @test newton_polish(Q -> ComplexF64(Inf, 0.0), complex(0.0, 0.0); radius=0.2, pole=true).converged
    tr_check = newton_polish(Q -> ComplexF64(Q) - 10.0, complex(0.0, 0.0); radius=0.05, maxit=20)
    @test abs(tr_check.q - complex(0.0, 0.0)) <= 0.05 + 1e-12
    @test !tr_check.converged && tr_check.improved
    bzero = winding_number_box(Q -> ComplexF64(Q) - complex(0.0, -1.0), (-1.0, 1.0), (-1.0, 1.0))
    @test !bzero.valid && bzero.reason === :zero_on_boundary

    # Interior singular mode bound (2‖ΔA‖/δ) must hold even when non-Hermitian coupling exceeds ‖ΔA‖/δ.
    let n = 32, σ = [32.0 - 0.5 * (i - 1) for i in 1:n]
        K1 = diagm(0 => ComplexF64.(σ))
        E = zeros(ComplexF64, n, n)
        E[25, 26] = 1e-4; E[26, 25] = 1e-4; E[27, 26] = 1e-4; E[26, 27] = 1e-4
        # Build 2-knot linear spline data reproducing K1 at x=0 and K1+E at x=1.
        knots2 = [0.0, 1.0]
        mk2(M0, M1) = (knots2, vcat(reshape(vec(M0), 1, :), reshape(vec(M1), 1, :)), zeros(ComplexF64, 2, n * n))
        q2 = (knots2, zeros(Float64, 2, 1), zeros(Float64, 2, 1))
        Z2 = mk2(zeros(ComplexF64, n, n), zeros(ComplexF64, n, n))
        d2 = (; pl=(q2, Z2, Z2, Z2, mk2(K1, K1 + E)), mlow=1, n=1, m=n, peak=0.5)
        dk26 = davis_kahan(d2, 0.0, 1.0, 26)
        @test dk26.actual_sin_theta <= dk26.davis_kahan_bound

        # Identical seeded 32-mode complex matrix must report 0 movement against 0 bound (no near-1 cancellation).
        rng_dk = MersenneTwister(20261213)
        Kc = randn(rng_dk, ComplexF64, n, n)
        d_const = (; pl=(q2, Z2, Z2, Z2, mk2(Kc, Kc)), mlow=1, n=1, m=n, peak=0.5)
        dk_id = davis_kahan(d_const, 0.0, 1.0, 26)
        @test dk_id.delta_W_norm == 0.0
        @test dk_id.davis_kahan_bound == 0.0
        @test dk_id.actual_sin_theta == 0.0
        @test dk_id.actual_sin_theta <= dk_id.davis_kahan_bound
    end

    # 1-mode matrix has no competing positive singular value; gap reduces to σ_1(K1) + σ_1(K2).
    let knots1 = [0.0, 1.0]
        mk1(v0, v1) = (knots1, reshape(ComplexF64[v0, v1], 2, 1), zeros(ComplexF64, 2, 1))
        q1 = (knots1, zeros(Float64, 2, 1), zeros(Float64, 2, 1))
        Z1 = mk1(0.0 + 0.0im, 0.0 + 0.0im)
        d1 = (; pl=(q1, Z1, Z1, Z1, mk1(3.0 + 0.0im, 4.0 + 0.0im)), mlow=1, n=1, m=1, peak=0.5)
        dk1 = davis_kahan(d1, 0.0, 1.0, 1)
        @test dk1.gap == 7.0
        @test dk1.actual_sin_theta == 0.0
        @test dk1.actual_sin_theta <= dk1.davis_kahan_bound
    end

    # Concurrent BigFloat precision scopes must not leak precision across tasks.
    init_prec = precision(BigFloat)
    tasks = [Threads.@spawn _with_bigfloat_precision(() -> (sleep(0.01); precision(BigFloat)), 128) for _ in 1:4]
    @test all(t -> fetch(t) == 128, tasks)
    @test precision(BigFloat) == init_prec

    # Atomic report publication: refuse directories, propagate fsync/rename/interrupt failures,
    # never fall back to copying, preserve prior reports, and leave zero stray temp files.
    mktempdir() do d
        sub = joinpath(d, "keepdir")
        mkdir(sub)
        sentinel = joinpath(sub, "sentinel.txt")
        write(sentinel, "preserve")
        @test_throws ErrorException _atomic_write_toml(sub, Dict("ok" => true))
        @test isdir(sub) && read(sentinel, String) == "preserve"

        # Direct real-OS rename onto an existing directory must throw IOError without copying or unlinking.
        staged = joinpath(d, "staged_direct.toml")
        write(staged, "staged = true\n")
        @test_throws Base.IOError GeneralizedPerturbedEquilibrium._publish_file(staged, sub)
        @test isfile(staged) && isdir(sub) && read(sentinel, String) == "preserve"
        rm(staged; force=true)

        # Invalid file descriptor must propagate SystemError from _fsync_fd.
        @test_throws SystemError _fsync_fd(Cint(-1), joinpath(d, "invalid"))

        out = joinpath(d, "report.toml")
        write(out, "old = true\n")
        before_entries = sort(readdir(d))

        # Injected fsync failure must abort before rename, keep old report, and remove temp file.
        @test_throws SystemError _atomic_write_toml(out, Dict("updated" => true);
            _fsync=(fd, p) -> Base.systemerror("injected fsync", Libc.EIO))
        @test read(out, String) == "old = true\n"
        @test sort(readdir(d)) == before_entries

        # Injected publish failure and mid-publish InterruptException must keep old report and remove temp file.
        @test_throws ErrorException _atomic_write_toml(out, Dict("updated" => true);
            _publish=(src, dst) -> error("injected rename failure"))
        @test read(out, String) == "old = true\n"
        @test sort(readdir(d)) == before_entries

        @test_throws InterruptException _atomic_write_toml(out, Dict("updated" => true);
            _publish=(src, dst) -> throw(InterruptException()))
        @test read(out, String) == "old = true\n"
        @test sort(readdir(d)) == before_entries

        # Real-OS read-only destination directory must fail without clobbering existing report,
        # without falling back to copying onto a fresh destination, and without leaving temps.
        if ccall(:geteuid, Cuint, ()) != 0
            ro_dir = joinpath(d, "readonly")
            mkdir(ro_dir)
            ro_out = joinpath(ro_dir, "report.toml")
            write(ro_out, "readonly_old = true\n")
            staged_ro = joinpath(d, "staged_ro.toml")
            write(staged_ro, "staged_ro = true\n")
            chmod(ro_dir, 0o555)
            try
                @test_throws Exception _atomic_write_toml(ro_out, Dict("updated" => true))
                @test read(ro_out, String) == "readonly_old = true\n"
                @test readdir(ro_dir) == ["report.toml"]
                # Fresh destination inside read-only dir: _publish_file must throw IOError,
                # never fall back to copying on Julia 1.11, and leave no partial destination file.
                ro_fresh = joinpath(ro_dir, "fresh.toml")
                @test_throws Base.IOError GeneralizedPerturbedEquilibrium._publish_file(staged_ro, ro_fresh)
                @test !ispath(ro_fresh) && isfile(staged_ro)
            finally
                chmod(ro_dir, 0o755)
                rm(staged_ro; force=true)
                rm(ro_dir; recursive=true, force=true)
            end
        end

        _atomic_write_toml(out, Dict("updated" => true))
        @test occursin("updated = true", read(out, String))
        @test sort(readdir(d)) == before_entries
    end
end

end # module PhysicalAcceptanceTests
