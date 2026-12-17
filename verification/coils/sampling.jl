# Diagnostic only. The tiny singular values below are estimates without an error bound.
using GeneralizedPerturbedEquilibrium, LinearAlgebra, Test
const EF = GeneralizedPerturbedEquilibrium.ErrorFields
const FT = GeneralizedPerturbedEquilibrium.ForcingTerms

function report(ctx, sens, label)
    j = only(findall(==("d3d_c"), lowercase.(sens.coil_names)))
    table = EF.sensitivity_table(sens, ctx.dom)
    v = ctx.dom.right_singular_vectors[:, 1]
    for (field, pair) in ((:shift_sensitivity_per_m, table.cancelling_shift_m), (:tilt_sensitivity_per_deg, table.cancelling_tilt_deg))
        spectra = getproperty(sens, field)[:, 1:2, j]
        projected = getproperty(table, field)[1:2, j]
        @test projected ≈ vec(v' * spectra) / sens.b_t0 rtol = 1e-12
        A = [real.(projected)'; imag.(projected)']
        sig = svdvals(A)
        @test all(isfinite, sig)
        println(label, " ", field, " raw=", norm(spectra), " singular=", sig, " offset=", pair[:, j])
    end
end

for case in ("DIIID-like_ideal_example", "DIIID-like_error_field_example")
    file = joinpath(only(ARGS), case, "gpec.h5")
    ctx = EF.ResonantDriveContext(file)
    c = ctx.cfg
    coil = only(filter(s -> lowercase(s.name) == "d3d_c", FT.load_coil_sets(c, 1; equil=ctx.equil)))
    @test unique(ctx.rc.n_modes) == [1]
    n = c.mtheta_coil
    m = c.nzeta_coil > 0 ? c.nzeta_coil : FT.NZETA_POINTS_PER_PERIOD
    println(case, " top spectrum=", ctx.dom.singular_values[1:2], " currents=", coil.currents)
    report(ctx, EF.CoilSensitivities(file), "saved")
    trials = [(n, m, 0.001, 0.1), (n, m, 0.01, 0.1), (n, m, 0.0001, 0.1), (n, m, 0.001, 1.0), (n, m, 0.001, 0.01),
        (n ÷ 2, m, 0.001, 0.1), (2n, m, 0.001, 0.1), (n, m ÷ 2, 0.001, 0.1), (n, 2m, 0.001, 0.1)]
    for (a, b, h, t) in trials
        cfg = FT.CoilConfig(; c.machine, c.dat_dir, c.coil_sets, mtheta_coil=a, nzeta_coil=b)
        ctrl = EF.ErrorFieldsControl(; fd_step_shift_m=h, fd_step_tilt_deg=t)
        sens = EF.compute_coil_sensitivities([coil], ctx.rc, ctx.equil, cfg, ctrl; psi=ctx.psilim, b_t0=ctx.b_t0)
        report(ctx, sens, (a, b, h, t))
    end
    asym = deepcopy(coil)
    asym.currents[1] += maximum(abs, coil.currents) / 10
    signal = EF.compute_coil_sensitivities(ctx, [asym])
    report(ctx, signal, "one current changed")
    saved = EF.CoilSensitivities(file)
    j = only(findall(==("d3d_c"), lowercase.(saved.coil_names)))
    @test norm(signal.shift_sensitivity_per_m[:, 1:2, 1]) > 100 * norm(saved.shift_sensitivity_per_m[:, 1:2, j])
end
