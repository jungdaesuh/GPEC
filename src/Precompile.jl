# Precompile workload: run small cases through each stage at build time so a fresh process skips most
# first-call compilation. A Solovev case covers Riccati (with LocalStability and DeltaPrimeBVP),
# Forward, and Galerkin (with MatchProblem/GGJModel); a tiny 17x17 EFIT case covers GFile/Direct
# auto-grid and multi-n; a TJ-analytic case with kinetic profiles and coil forcing covers
# PerturbedEquilibrium, ErrorFields, and KineticForces.
# Disable with the PrecompileTools preference `precompile_workload = false` (see docs/src/set_up.md).
using PrecompileTools: @setup_workload, @compile_workload
import Logging

@setup_workload begin
    # Run one deck silently in a scratch directory; `files` are written beside it first.
    function run_workload(inputs; files=())
        mktempdir() do workdir
            foreach(((name, text),) -> write(joinpath(workdir, name), text), files)
            open(io -> TOML.print(io, inputs), joinpath(workdir, "gpec.toml"), "w")
            Logging.with_logger(Logging.NullLogger()) do
                redirect_stdio(; stdout=devnull) do
                    return main([workdir])
                end
            end
        end
    end

    # Minimal synthetic 17x17 circular EFIT g-file exercising GFile.read_efit and Direct auto-grid.
    function fmt_gfile_block(vals::AbstractVector{Float64})
        io = IOBuffer()
        for (i, v) in enumerate(vals)
            @printf(io, "%16.9e", v)
            if i % 5 == 0 || i == length(vals)
                write(io, "\n")
            end
        end
        return String(take!(io))
    end

    function tiny_efit_gfile()
        nw = 17
        nh = 17
        r0 = 1.7
        rleft = 1.0
        rdim = 1.4
        zmid = 0.0
        zdim = 1.4
        simag = 0.0
        sibry = 0.25
        bcentr = 5.0
        current = 1.0e6
        s = collect(range(0.0, 1.0; length=nw))
        fpol = r0 * bcentr .* (1.0 .+ 0.3 .* s .^ 2)
        pres = 2.0e4 .* (1.0 .- s) .^ 2
        ffprime = zeros(nw)
        pprime = -4.0e4 .* (1.0 .- s) ./ sibry
        qprof = 1.5 .+ 1.2 .* s
        rgrid = range(rleft, rleft + rdim; length=nw)
        zgrid = range(zmid - zdim / 2, zmid + zdim / 2; length=nh)
        psi_rz = [(r - r0)^2 + (z - zmid)^2 for r in rgrid, z in zgrid]
        hdr = Float64[rdim, zdim, r0, rleft, zmid, r0, zmid, simag, sibry, bcentr,
            current, simag, 0.0, r0, 0.0, zmid, 0.0, sibry, 0.0, 0.0]
        io = IOBuffer()
        write(io, "PRECOMPILE                                        0   17   17\n")
        write(io, fmt_gfile_block(hdr))
        write(io, fmt_gfile_block(fpol))
        write(io, fmt_gfile_block(pres))
        write(io, fmt_gfile_block(ffprime))
        write(io, fmt_gfile_block(pprime))
        write(io, fmt_gfile_block(vec(psi_rz)))
        write(io, fmt_gfile_block(qprof))
        return String(take!(io))
    end

    # examples/Solovev_ideal_example, coarsened in mpsi and mtheta_vacuum to keep the build short.
    stability = Dict{String,Any}(
        "Equilibrium" => Dict{String,Any}(
            "jac_type" => "pest", "grid_type" => "core_edge_packed", "psilow" => 1e-4, "psihigh" => 0.9995,
            "mpsi" => 16, "mtheta" => 64, "newq0" => 0, "flux_surface_rtol" => 1e-7
        ),
        "Wall" => Dict{String,Any}("shape" => "conformal", "standoff_fraction" => 0.2415, "equal_arc_wall" => true),
        "ForceFreeStates" => Dict{String,Any}(
            "vac_flag" => true, "dW_edge_scan_start" => 0.99, "qlow" => 1.02, "qhigh" => 1e3, "nn" => 1,
            "mtheta_vacuum" => 64, "singfac_min" => 1e-4
        ),
        "Solovev" => Dict{String,Any}("mr" => 64, "mz" => 64, "ma" => 64, "elongation" => 1.6, "a" => 0.33, "r0" => 1.0, "q0" => 1.9)
    )

    efit_auto = Dict{String,Any}(
        "Equilibrium" => Dict{String,Any}(
            "eq_filename" => "tiny.geqdsk", "eq_type" => "efit", "jac_type" => "hamada",
            "grid_type" => "auto", "psilow" => 1e-3, "psihigh" => 0.95, "mpsi" => 0,
            "psi_accuracy" => 0.02, "mtheta" => 32, "newq0" => 0, "flux_surface_rtol" => 1e-6
        ),
        "ForceFreeStates" => Dict{String,Any}(
            "vac_flag" => true, "qlow" => 1.02, "qhigh" => 3.5, "nn" => [1, 2],
            "delta_mlow" => 2, "delta_mhigh" => 2, "mtheta_vacuum" => 32,
            "singfac_min" => 1e-3, "integrator" => "Forward", "truncate_at_rational_offset" => false
        ),
        "Forward" => Dict{String,Any}("eulerlagrange_tolerance" => 1e-6)
    )
    efit_gfile_text = tiny_efit_gfile()

    # examples/TJ_kinetic_NTV_example, coarsened, at a DIII-D-like size so the DIII-D C-coil forcing applies, and on the
    # direct solver, so the inverse-solver path stays compiled on first use as before.
    kinetic_table = join(("$(x) 1.2e19 1.2e19 $(20 + 180 * (1 - x)) $(20 + 180 * (1 - x)) $(2e4 * (1 - x))" for x in range(0, 1; length=12)), "\n")
    response = Dict{String,Any}(
        "Equilibrium" => Dict{String,Any}(
            "kinetic_file" => "kinetic.dat", "jac_type" => "hamada", "grid_type" => "core_edge_packed",
            "psilow" => 0.01, "psihigh" => 0.99, "mpsi" => 16, "mtheta" => 64
        ),
        "TJAnalytic" => Dict{String,Any}(
            "r0" => 1.7, "a" => 0.17, "q0" => 1.6, "qa" => 3.2, "p0" => 0.1, "pressure_peaking" => 2.0, "B0" => 1.0,
            "ma" => 32, "mtheta" => 64, "solver" => "direct"
        ),
        "ForceFreeStates" => Dict{String,Any}(
            "vac_flag" => true, "qlow" => 1.02, "qhigh" => 1e3, "nn" => 1, "delta_mlow" => 4, "delta_mhigh" => 4,
            "mtheta_vacuum" => 64, "singfac_min" => 1e-4, "integrator" => "Forward", "truncate_at_rational_offset" => false
        ),
        "Forward" => Dict{String,Any}("eulerlagrange_tolerance" => 1e-6),
        "ForcingTerms" => Dict{String,Any}(
            "forcing_data_format" => "coil", "machine" => "d3d", "mtheta_coil" => 32, "nzeta_coil" => 8,
            "coil_set" => [Dict{String,Any}("name" => "c", "currents" => [1000.0, 500.0, -500.0, -1000.0, -500.0, 500.0])]
        ),
        "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => true, "regularization_width" => 0.05),
        "ErrorFields" => Dict{String,Any}("fd_step_shift_m" => 1e-3, "fd_step_tilt_deg" => 0.1, "rotation_center" => "conductor"),
        "KineticForces" => Dict{String,Any}(
            "bounce_harmonic_max" => 1, "electron" => false, "nutype" => "harmonic", "f0type" => "maxwellian",
            "atol_pitch" => 1e-4, "axis_validity_suppression" => true
        )
    )

    @compile_workload begin
        for formalism in ("Riccati", "Forward", "Galerkin")
            stability["ForceFreeStates"]["integrator"] = formalism
            foreach(name -> delete!(stability, name), ("Riccati", "Forward", "Galerkin", "LocalStability", "Ballooning", "Match"))
            stability[formalism] =
                formalism == "Galerkin" ? Dict{String,Any}("nx" => 32, "rpec_flag" => true) :
                Dict{String,Any}("eulerlagrange_tolerance" => 1e-7)
            if formalism == "Riccati"
                stability["LocalStability"] = Dict{String,Any}("theta_k" => 0.0, "alpha_boundary_scan" => true)
                stability["Ballooning"] = Dict{String,Any}("n_scan" => 4, "psi_window" => [0.45, 0.55])
            elseif formalism == "Galerkin"
                stability["Match"] = Dict{String,Any}("eta" => 8e-8, "rho" => 3.3e-7, "rotation" => 1.0, "gamma" => 5 / 3)
            end
            run_workload(stability)
        end
        run_workload(efit_auto; files=("tiny.geqdsk" => efit_gfile_text,))
        run_workload(response; files=("kinetic.dat" => kinetic_table,))
    end
    # Start each session with empty caches and zero diagnostic counters, as a JIT build does,
    # instead of the workload's run state (also avoids serializing raw FFTW C pointers).
    Vacuum.reset_caches!()
    KineticForces.reset_caches!()
    LocalStability.reset_caches!()
    Equilibrium._reset_direct_reinit_hits!()
    ForceFreeStates._reset_riccati_reinit_hits!()
    ForceFreeStates._reset_forward_reinit_hits!()
    ForceFreeStates._reset_auto_equil_reuse_hits!()
    KineticForces._reset_bounce_scratch_hits!()
end
