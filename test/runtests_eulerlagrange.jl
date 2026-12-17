using TOML
using LinearAlgebra
using Random

# TODO: this helper may belong in a shared test-utilities file rather than here.

function load_u_matrix(filename)
    lines = readlines(filename)
    data = [parse.(Float64, split(l)) for l in lines[2:end]]
    i_vals = Int.(getindex.(data, 1))
    j_vals = Int.(getindex.(data, 2))
    ncols = (length(data[1]) - 2) ÷ 2
    imax = maximum(i_vals)
    jmax = maximum(j_vals)
    mat = zeros(ComplexF64, imax, jmax, ncols)
    for row in data
        i = Int(row[1])
        j = Int(row[2])
        for k in 1:ncols
            re = Float64(row[2*k+1])
            im = Float64(row[2*k+2])
            mat[i, j, k] = complex(re, im)
        end
    end
    return mat
end

@testset "ODE Tests" begin
    @testset "resize_storage!" begin
        # Test that resize_storage! doubles the size of storage arrays
        mpert = 3
        numsteps_init = 10
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, numsteps_init, 10, 5)

        # Fill some data
        odet.step = 8
        for i in 1:odet.step
            odet.psi_store[i] = Float64(i)
            odet.q_store[i] = Float64(i * 2)
            odet.u_store[:, :, :, i] .= ComplexF64(i)
        end

        # Resize storage
        GeneralizedPerturbedEquilibrium.ForceFreeStates.resize_storage!(odet)

        # Check new size is doubled
        @test length(odet.psi_store) == 2 * numsteps_init
        @test length(odet.q_store) == 2 * numsteps_init
        @test size(odet.u_store, 4) == 2 * numsteps_init

        # Derivative stores are materialized after integration, so growth never touches them
        @test isempty(odet.du_store)
        @test isempty(odet.xi_s_store)

        # Check data is preserved
        @test all(odet.psi_store[1:odet.step] .== Float64.(1:odet.step))
        @test all(odet.q_store[1:odet.step] .== Float64.(2:2:(2*odet.step)))
        for i in 1:odet.step
            @test all(odet.u_store[:, :, :, i] .== ComplexF64(i))
        end

        # Check that you can resize again
        GeneralizedPerturbedEquilibrium.ForceFreeStates.resize_storage!(odet)
        @test length(odet.psi_store) == 4 * numsteps_init
        @test length(odet.q_store) == 4 * numsteps_init
        @test size(odet.u_store, 4) == 4 * numsteps_init
    end

    @testset "trim_storage!" begin
        # Test that trim_storage! resizes arrays to actual step count
        mpert = 3
        numsteps_init = 20
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, numsteps_init, 10, 5)

        # Set step to less than initial size
        odet.step = 12
        for i in 1:odet.step
            odet.psi_store[i] = Float64(i)
            odet.q_store[i] = Float64(i * 2)
            odet.u_store[:, :, :, i] .= ComplexF64(i)
        end

        # Trim storage
        GeneralizedPerturbedEquilibrium.ForceFreeStates.trim_storage!(odet)

        # Check sizes match step count
        @test length(odet.psi_store) == odet.step
        @test length(odet.q_store) == odet.step
        @test size(odet.u_store, 4) == odet.step

        # Check all data is preserved
        @test all(odet.psi_store .== Float64.(1:odet.step))
        @test all(odet.q_store .== Float64.(2:2:(2*odet.step)))
    end

    @testset "truncate_integration! drops every trace of the old edge" begin
        F = GeneralizedPerturbedEquilibrium.ForceFreeStates
        ex = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
        inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
        equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(
            GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, ex),
            GeneralizedPerturbedEquilibrium.analytic_config(inputs))

        mpert = 2
        intr = F.ForceFreeStatesInternal(; mpert=mpert, numpert_total=mpert)
        intr.sing = [F.SingType(; psifac=p, q=q, m=[m], n=[1]) for (p, q, m) in ((0.30, 2.0, 2), (0.60, 3.0, 3), (0.90, 4.0, 4))]
        intr.msing = 3
        odet = F.OdeState(mpert, 10, 5, 3)
        odet.step = 7
        odet.psi_store[1:7] = [0.10, 0.25, 0.40, 0.55, 0.75, 0.85, 0.95]
        odet.q_store[1:7] = 1 .+ odet.psi_store[1:7]
        for i in 1:7
            odet.u_store[:, :, 1, i] = ComplexF64[i 0; 0 i]
            odet.u_store[:, :, 2, i] = ComplexF64[i+0.1 0; 0 i+0.1]
        end
        # Two fixups; the second lies past the new edge and is a singular-surface crossing with a zeroed column.
        odet.ifix = 2
        odet.fixstep[1:2] = [3, 6]
        odet.sing_flag[1:2] = [false, true]
        odet.zeroed_idx[1], odet.zeroed_idx[2] = Int[], [1]
        for ifix in 1:2
            odet.fixfac[:, :, ifix] = ComplexF64[1 0.5; 0 1]
            odet.index[:, ifix] = [1, 2]
        end

        F.truncate_integration!(odet, intr, equil, 5)
        @test odet.ifix == 1
        @test intr.psilim == 0.75 && intr.msing == 2 && size(odet.ca_l, 4) == 2 && size(odet.ca_r, 4) == 2
        @test intr.q1lim ≈ equil.profiles.q_deriv(0.75)

        edge = copy(odet.u_store[:, :, 1, end])
        F.transform_u!(odet, intr)
        @test odet.u_store[:, :, 1, end] ≈ edge && rank(odet.u_store[:, :, 1, end]) == mpert  # rank-deficient before the fix
    end

    @testset "truncate_chunks! cuts the Riccati chunks back to the edge" begin
        F = GeneralizedPerturbedEquilibrium.ForceFreeStates
        # Backward crossing chunks end just short of surfaces 1-3; the edge drops surface 3 (msing = 2).
        chunks() = [
            F.IntegrationChunk(; psi_start=a, psi_end=b, needs_crossing=i <= 3, ising=i <= 3 ? i : 0, direction=i <= 3 ? -1 : 1)
            for (i, (a, b)) in enumerate(((0.10, 0.29), (0.31, 0.59), (0.61, 0.89), (0.91, 0.99)))
        ]
        cs = chunks()
        @test F.truncate_chunks!(cs, 0.75, 2) == 3  # straddling chunk shortened, so re-integrate it
        @test length(cs) == 3 && cs[3].psi_end == 0.75 && count(c -> c.needs_crossing, cs) == 2
        @test cs[3].direction == 1  # no surface left to cross: a forward chunk

        # Edge exactly at a crossing chunk's end: its surface is dropped, so it turns forward and is re-integrated.
        cs = chunks()
        @test F.truncate_chunks!(cs, 0.89, 2) == 3
        @test cs[3].psi_end == 0.89 && !cs[3].needs_crossing && cs[3].direction == 1

        # Edge at the end of the last chunk with every surface kept: nothing changes.
        cs = chunks()
        @test F.truncate_chunks!(cs, 0.99, 3) === nothing
        @test cs[3].needs_crossing && cs[3].direction == -1 && cs[4].psi_end == 0.99
    end

    @testset "transform_u!" begin
        # Test transformation of solution vectors
        mpert = 2
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; mpert=mpert, numpert_total=mpert)
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, 10, 5, 2)

        # Set up a simple fixup scenario
        odet.ifix = 1
        odet.step = 5
        odet.sing_flag[1] = false
        odet.fixstep[1] = 3
        odet.zeroed_idx[1] = Int[]

        # Initialize fixfac with some transformation
        odet.fixfac[1, 1, 1] = 1.0
        odet.fixfac[1, 2, 1] = 0.5
        odet.fixfac[2, 1, 1] = 0.0
        odet.fixfac[2, 2, 1] = 1.0

        # Initialize index (sorted by unorm)
        odet.index[:, 1] = [1, 2]

        # Set up some u_store data; derivative stores stay empty on this path
        for i in 1:odet.step
            odet.u_store[:, :, 1, i] .= ComplexF64(i)
            odet.u_store[:, :, 2, i] .= ComplexF64(i + 0.1)
        end

        u_orig = copy(odet.u_store)

        # Apply transformation
        GeneralizedPerturbedEquilibrium.ForceFreeStates.transform_u!(odet, intr)

        # Check that u_store was modified (transformation applied)
        @test !all(odet.u_store .== u_orig)

        # The transformation should preserve the structure but apply the fixfac matrices
        # transform_u! doesn't resize arrays - it only applies transformations in-place
        # The storage arrays retain their original allocated size
        @test size(odet.u_store) == size(u_orig)

        # Empty derivative stores must be skipped, not indexed into
        @test isempty(odet.du_store)
        @test isempty(odet.xi_s_store)
    end

    @testset "transform_u! follows the pivot order through cancellation" begin
        F = GeneralizedPerturbedEquilibrium.ForceFreeStates
        intr = F.ForceFreeStatesInternal(; mpert=3, numpert_total=3)
        for (pivot, target) in ((3, 2), (2, 3))
            odet = F.OdeState(3, 1, 1, 1)
            odet.ifix = odet.step = odet.fixstep[1] = 1
            odet.index[:, 1] .= (1, pivot, target)
            odet.fixfac[1, target, 1] = -1 - im
            odet.fixfac[1, pivot, 1] = (1 + eps()) * (1 + im)
            odet.fixfac[pivot, target, 1] = 1 - eps()
            odet.u_store[:, :, 1, 1] .= I(3)
            F.transform_u!(odet, intr)
            # A later pivot fuses the product with the existing entry. An earlier
            # pivot rounds the product before adding the diagonal contribution.
            residual = target < pivot ? -eps()^2 : 0.0
            @test odet.u_store[1, target, 1, 1] == complex(residual, residual)
        end
    end

    @testset "transform_u! matches the historical full-GEMM transform" begin
        F = GeneralizedPerturbedEquilibrium.ForceFreeStates
        rng_t = Random.MersenneTwister(20261213)
        Nt = 22
        intr_t = F.ForceFreeStatesInternal(; mpert=Nt, numpert_total=Nt)
        odet = F.OdeState(Nt, 12, 6, 4)
        odet.ifix = 3
        odet.step = 9
        odet.fixstep[1:3] = [2, 5, 9]
        odet.sing_flag[1:3] = [false, true, false]
        odet.zeroed_idx[1], odet.zeroed_idx[2], odet.zeroed_idx[3] = Int[], [7], Int[]
        for ifix in 1:3
            odet.index[:, ifix] = randperm(rng_t, Nt)
            odet.fixfac[:, :, ifix] = randn(rng_t, ComplexF64, Nt, Nt)
            for i in 1:Nt
                odet.fixfac[i, i, ifix] = 1 + 0im
            end
        end
        odet.u_store .= randn(rng_t, ComplexF64, size(odet.u_store))
        odet.du_store = randn(rng_t, ComplexF64, Nt, Nt, odet.step)
        odet.xi_s_store = randn(rng_t, ComplexF64, Nt, Nt, odet.step)

        ref = deepcopy(odet)
        function ref_transform!(odet)
            gauss = Matrix{ComplexF64}(undef, Nt, Nt)
            buf = Matrix{ComplexF64}(undef, Nt, Nt)
            temp = Matrix{ComplexF64}(undef, Nt, Nt)
            gauss_store = Array{ComplexF64,3}(undef, Nt, Nt, odet.ifix)
            transforms = Array{ComplexF64,3}(undef, Nt, Nt, odet.ifix + 1)
            mask = trues(Nt)
            for ifix in 1:odet.ifix
                gauss .= 0
                for i in 1:Nt
                    gauss[i, i] = 1
                end
                mask .= true
                for isol in 1:Nt
                    ksol = odet.index[isol, ifix]
                    mask[ksol] = false
                    temp .= 0
                    for i in 1:Nt
                        temp[i, i] = 1
                    end
                    for jsol in 1:Nt
                        mask[jsol] && (temp[ksol, jsol] = odet.fixfac[ksol, jsol, ifix])
                    end
                    mul!(buf, gauss, temp)
                    copyto!(gauss, buf)
                end
                if odet.sing_flag[ifix]
                    for zeroed_idx in odet.zeroed_idx[ifix]
                        @views gauss[:, odet.index[zeroed_idx, ifix]] .= 0
                    end
                end
                gauss_store[:, :, ifix] .= gauss
            end
            transforms[:, :, end] .= 0
            for i in 1:Nt
                transforms[i, i, end] = 1
            end
            for ifix in odet.ifix:-1:1
                mul!(view(transforms, :, :, ifix), view(gauss_store, :, :, ifix),
                    view(transforms, :, :, ifix + 1))
            end
            for ifix in 1:odet.ifix
                jfix = ifix == 1 ? 1 : odet.fixstep[ifix - 1] + 1
                kfix = odet.fixstep[ifix]
                for istep in jfix:kfix
                    T = view(transforms, :, :, ifix)
                    mul!(buf, @view(odet.u_store[:, :, 1, istep]), T)
                    @views odet.u_store[:, :, 1, istep] .= buf
                    mul!(buf, @view(odet.u_store[:, :, 2, istep]), T)
                    @views odet.u_store[:, :, 2, istep] .= buf
                    mul!(buf, @view(odet.du_store[:, :, istep]), T)
                    @views odet.du_store[:, :, istep] .= buf
                    mul!(buf, @view(odet.xi_s_store[:, :, istep]), T)
                    @views odet.xi_s_store[:, :, istep] .= buf
                end
            end
            return nothing
        end
        ref_transform!(ref)
        F.transform_u!(odet, intr_t)
        @test odet.u_store == ref.u_store
        @test odet.du_store == ref.du_store
        @test odet.xi_s_store == ref.xi_s_store

        # Also check larger N (Nt = 64) to verify agreement beyond typical single-n mode counts.
        let Nt64 = 64, rng64 = Random.MersenneTwister(20261214)
            intr64 = F.ForceFreeStatesInternal(; mpert=Nt64, numpert_total=Nt64)
            od64 = F.OdeState(Nt64, 4, 2, 2)
            od64.ifix = 2
            od64.step = 4
            od64.fixstep[1:2] = [2, 4]
            od64.sing_flag[1:2] = [false, false]
            od64.zeroed_idx[1], od64.zeroed_idx[2] = Int[], Int[]
            for ifix in 1:2
                od64.index[:, ifix] = randperm(rng64, Nt64)
                od64.fixfac[:, :, ifix] = 0.05 .* randn(rng64, ComplexF64, Nt64, Nt64)
                for i in 1:Nt64
                    od64.fixfac[i, i, ifix] = 1 + 0im
                end
            end
            od64.u_store .= randn(rng64, ComplexF64, size(od64.u_store))
            ref64 = deepcopy(od64)
            # Full-GEMM reference on Nt64
            gauss = Matrix{ComplexF64}(undef, Nt64, Nt64)
            buf = Matrix{ComplexF64}(undef, Nt64, Nt64)
            temp = Matrix{ComplexF64}(undef, Nt64, Nt64)
            gstore = Array{ComplexF64,3}(undef, Nt64, Nt64, 2)
            tstore = Array{ComplexF64,3}(undef, Nt64, Nt64, 3)
            mask = trues(Nt64)
            for ifix in 1:2
                gauss .= 0
                for i in 1:Nt64; gauss[i, i] = 1; end
                mask .= true
                for isol in 1:Nt64
                    ksol = ref64.index[isol, ifix]
                    mask[ksol] = false
                    temp .= 0
                    for i in 1:Nt64; temp[i, i] = 1; end
                    for jsol in 1:Nt64; mask[jsol] && (temp[ksol, jsol] = ref64.fixfac[ksol, jsol, ifix]); end
                    mul!(buf, gauss, temp)
                    copyto!(gauss, buf)
                end
                gstore[:, :, ifix] .= gauss
            end
            tstore[:, :, 3] .= 0
            for i in 1:Nt64; tstore[i, i, 3] = 1; end
            for ifix in 2:-1:1
                mul!(view(tstore, :, :, ifix), view(gstore, :, :, ifix), view(tstore, :, :, ifix + 1))
            end
            for ifix in 1:2
                jfix = ifix == 1 ? 1 : ref64.fixstep[ifix - 1] + 1
                for istep in jfix:ref64.fixstep[ifix], ic in 1:2
                    mul!(buf, @view(ref64.u_store[:, :, ic, istep]), view(tstore, :, :, ifix))
                    @views ref64.u_store[:, :, ic, istep] .= buf
                end
            end
            F.transform_u!(od64, intr64)
            @test isapprox(od64.u_store, ref64.u_store; rtol=1e-13, atol=1e-13)
        end
    end

    @testset "transform_u! with pre-filled derivative stores" begin
        # The galerkin-matched path supplies analytic derivatives before the fixup transforms,
        # so those arrays must be mixed by the same fixfac matrices as u_store.
        mpert = 2
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; mpert=mpert, numpert_total=mpert)
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, 10, 5, 2)

        odet.ifix = 1
        odet.step = 5
        odet.sing_flag[1] = false
        odet.fixstep[1] = 3
        odet.zeroed_idx[1] = Int[]
        odet.fixfac[1, 1, 1] = 1.0
        odet.fixfac[1, 2, 1] = 0.5
        odet.fixfac[2, 1, 1] = 0.0
        odet.fixfac[2, 2, 1] = 1.0
        odet.index[:, 1] = [1, 2]

        odet.du_store = zeros(ComplexF64, mpert, mpert, odet.step)
        odet.xi_s_store = zeros(ComplexF64, mpert, mpert, odet.step)
        for i in 1:odet.step
            odet.u_store[:, :, 1, i] .= ComplexF64(i)
            odet.u_store[:, :, 2, i] .= ComplexF64(i + 0.1)
            odet.du_store[:, :, i] .= ComplexF64(i + 0.2)
            odet.xi_s_store[:, :, i] .= ComplexF64(i + 0.4)
        end
        du_orig = copy(odet.du_store)
        xi_s_orig = copy(odet.xi_s_store)

        GeneralizedPerturbedEquilibrium.ForceFreeStates.transform_u!(odet, intr)

        @test size(odet.du_store) == size(du_orig)
        @test size(odet.xi_s_store) == size(xi_s_orig)
        @test !all(odet.du_store .== du_orig)
        @test !all(odet.xi_s_store .== xi_s_orig)
    end

    @testset "apply_gaussian_reduction!" begin
        # Initialize to random u
        mpert = 5
        ifix = 1
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, 10, 10, 10)
        odet.u = randn(ComplexF64, mpert, mpert, 2)
        odet.unorm = [norm(odet.u[:, i, 1]) for i in 1:mpert]
        odet.ifix = ifix
        odet.fixfac = zeros(ComplexF64, mpert, mpert, ifix)
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; numpert_total=mpert)

        # Save copy of original u and run
        u_orig = copy(odet.u)
        GeneralizedPerturbedEquilibrium.ForceFreeStates.apply_gaussian_reduction!(odet.u, odet, intr, false)

        # Very simple tests
        @test !all(odet.u .== u_orig)  # u should have changed
        @test all(abs.(diag(odet.fixfac[:, :, ifix])) .≈ 1)  # diagonal of fixfac = 1
        @test odet.fixstep[1] == odet.step - 1 # fixstep should be set
        @test odet.sing_flag[1] == false # sing_flag should match input

        mpert = 31
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, 10, 10, 10)
        # We'll load in Fortran data for u pulled before and after a fixup
        # Note that this was generated by manually setting
        # unorm = [norm(odet.u[:,i,1]) for i in 1:msol] in the Fortran to avoid
        # also having to save unorm0
        odet.u = load_u_matrix(joinpath(@__DIR__, "test_data", "u_prefixup.dat"))
        odet.unorm = [norm(odet.u[:, i, 1]) for i in 1:mpert]
        odet.ifix = ifix
        odet.fixfac = zeros(ComplexF64, mpert, mpert, ifix)
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; numpert_total=mpert)

        GeneralizedPerturbedEquilibrium.ForceFreeStates.apply_gaussian_reduction!(odet.u, odet, intr, false)

        u_fortran = load_u_matrix(joinpath(@__DIR__, "test_data", "u_postfixup.dat"))
        # test that the outputs are approximately equivalent (1e-3 seems ok to account for loading differences)
        @test all(abs.(odet.u .- u_fortran) .< 1e-3)

        # Test with a simple 2x2 case where we can predict the result
        mpert = 2
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, 10, 10, 10)

        # Set up a simple u matrix where first column has larger norm
        # u[:, 1, 1] = [3, 4] (norm = 5)
        # u[:, 2, 1] = [1, 0] (norm = 1)
        odet.u[:, 1, 1] .= [3.0 + 0.0im, 4.0 + 0.0im]
        odet.u[:, 2, 1] .= [1.0 + 0.0im, 0.0 + 0.0im]
        odet.u[:, :, 2] .= 0.0  # Set second equation to zero for simplicity

        odet.unorm = [norm(odet.u[:, i, 1]) for i in 1:mpert]
        odet.ifix = 1
        odet.fixfac = zeros(ComplexF64, mpert, mpert, 1)
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; numpert_total=mpert)

        u_before = copy(odet.u)

        GeneralizedPerturbedEquilibrium.ForceFreeStates.apply_gaussian_reduction!(odet.u, odet, intr, false)

        # After fixup:
        # - index should sort by norm: [1, 2] (largest first)
        @test odet.index[:, 1] == [1, 2]

        # - The largest element in the first column should be used as pivot
        # - The second column should be modified to eliminate that element
        # - fixfac should capture the elimination factor
        @test odet.fixfac[1, 1, 1] == 1.0  # Diagonal

        # The pivot element should not change
        pivot_idx = argmax(abs.(u_before[:, 1, 1]))
        @test abs(odet.u[pivot_idx, 1, 1] - u_before[pivot_idx, 1, 1]) < 1e-10
    end

    @testset "column_abstol" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        u = zeros(ComplexF64, 2, 2, 2)
        u[:, 1, 1] .= [3.0, -4.0im]   # column 1: U₁ max 4, U₂ max 2
        u[:, 1, 2] .= [2.0, 0.5]
        u[:, 2, 2] .= [0.0, 1e-8]     # column 2: U₁ zero (fixed start), U₂ max 1e-8
        tol = FFS.column_abstol(u, 1e-6)
        @test size(tol) == size(u)
        @test all(tol[:, 1, 1] .== 4e-6)
        @test all(tol[:, 1, 2] .== 2e-6)
        # A zero block takes its column's other block, so each column is controlled relative to its own scale
        @test all(tol[:, 2, 1] .≈ 1e-14)
        @test all(tol[:, 2, 2] .≈ 1e-14)
        @test FFS.column_abstol!(tol, u, 1e-6) === tol
        @test all(FFS.column_abstol(zeros(ComplexF64, 2, 2, 2), 1e-6) .> 0)
        # Pin the defaults: every shipped deck sets both, so the harness would not catch a revert
        @test Forward().renorm_threshold == 1e3
        @test Forward().save_interval == 1 && Riccati().save_interval == 1
    end

    @testset "compute_solution_norms!" begin
        mpert = 2
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(mpert, 10, 10, 10)
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; mpert=mpert)
        ctrl = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; algorithm=Forward(; renorm_threshold=10.0))

        # Case 1: Basic norm computation
        odet.u = zeros(ComplexF64, 2, 2, 2)
        odet.u[:, 1, 1] .= [3, 4]          # norm = 5
        odet.u[:, 2, 1] .= [0, 2]          # norm = 2

        GeneralizedPerturbedEquilibrium.ForceFreeStates.compute_solution_norms!(odet.u, odet, ctrl, intr, false)
        # After the first run with new=True (default), unorm0 should be set to unorm
        # and new should be false
        @test odet.unorm[1:intr.mpert] ≈ [5, 2]
        @test odet.unorm0 == odet.unorm
        @test odet.new == false

        # Case 2: Error on zero norm
        odet.u[:, 1, 1] .= 0
        odet.new = true
        @test_throws ErrorException GeneralizedPerturbedEquilibrium.ForceFreeStates.compute_solution_norms!(odet.u, odet, ctrl, intr, false)

        # Case 3: Normalization on second call
        odet.u[:, 1, 1] .= [3, 4]   # norm = 5
        odet.u[:, 2, 1] .= [0, 2]   # norm = 2
        odet.new = false
        GeneralizedPerturbedEquilibrium.ForceFreeStates.compute_solution_norms!(odet.u, odet, ctrl, intr, false)
        @test odet.unorm[1:intr.mpert] ≈ [1, 1]

        # Case 4: Trigger fixup via renorm_threshold
        odet.unorm0 = ones(intr.mpert)
        odet.u[:, 1, 1] .= [1000, 0]   # large norm
        odet.u[:, 2, 1] .= [1, 0]      # small norm
        GeneralizedPerturbedEquilibrium.ForceFreeStates.compute_solution_norms!(odet.u, odet, ctrl, intr, false)
        @test odet.new == true  # implies fixup ran

        # Case 5: Trigger fixup via sing_flag
        odet.new = false
        odet.u[:, 1, 1] .= [1, 0]
        odet.u[:, 2, 1] .= [1, 0]
        GeneralizedPerturbedEquilibrium.ForceFreeStates.compute_solution_norms!(odet.u, odet, ctrl, intr, true)
        @test odet.new == true  # fixup triggered

        # Case 6: a singular call right after a reduction still reduces, keeping that reduction's pivot order
        # rather than the raw-norm order [1, 2, 3]
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        odet = FFS.OdeState(3, 10, 10, 1)
        odet.u[:, :, 1] .= [6.0 0.4 0.2; 0.5 0.3 2.0; 0.1 5.0 1.5]
        odet.u[:, :, 2] .= 1.0
        odet.ifix = 1
        odet.index[:, 1] .= [3, 1, 2]
        odet.new = true
        FFS.compute_solution_norms!(odet.u, odet, ctrl, FFS.ForceFreeStatesInternal(; numpert_total=3), true)
        @test odet.ifix == 2
        @test odet.new
        @test odet.sing_flag[2]
        @test odet.index[:, 2] == [3, 1, 2]
    end

    @testset "ideal-crossing reduction leaves each big solution in one column" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        # Asymptotic coefficients of three solutions; the resonance is basis row 3 and column 2 has most of its big solution.
        ca0 = zeros(ComplexF64, 3, 3, 2)
        ca0[:, 1, 1] .= [6.0, 0.5, 0.2]
        ca0[:, 2, 1] .= [0.4, 0.3, 5.0]
        ca0[:, 3, 1] .= [0.2, 2.0, 1.5]
        ca0[:, :, 2] .= [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
        ca = copy(ca0)
        pivots, factors = FFS.eliminate_big_solutions!(ca, [3])
        @test pivots == [2] && factors[1, 2] == 0
        @test ca[3, 1, 1] == 0 && ca[3, 3, 1] == 0 && ca[:, 2, :] == ca0[:, 2, :]
        for j in (1, 3)
            @test ca[:, j, :] ≈ ca0[:, j, :] .+ factors[1, j] .* ca0[:, 2, :]
        end
        # Forward records it in the form transform_u! undoes, with the pivot column ending at the surface.
        odet = FFS.OdeState(3, 10, 10, 1)
        odet.ifix = 1
        FFS.record_crossing!(odet, pivots, factors)
        @test odet.index[:, 1] == [2, 1, 3] && odet.sing_flag[1] && odet.zeroed_idx[1] == [1]
        @test odet.fixfac[2, :, 1] == [factors[1, 1], 1, factors[1, 3]]
        # Right of the surface the freed column is the small solution and no other column has a resonant coefficient.
        FFS.start_small_solutions!(ca, [3], pivots)
        @test all(iszero, ca[3, [1, 3], :])
        @test ca[:, 2, 1] == zeros(3) && ca[:, 2, 2] == [0, 0, 1]
    end

    @testset "OdeState construction" begin
        # Test basic OdeState initialization
        numpert_total = 5
        numsteps_init = 100
        numunorms_init = 20
        msing = 10

        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(numpert_total, numsteps_init, numunorms_init, msing)

        # Check fields are initialized correctly
        @test odet.numpert_total == numpert_total
        @test odet.numsteps_init == numsteps_init
        @test odet.numunorms_init == numunorms_init
        @test odet.msing == msing
        @test odet.step == 1
        @test odet.new == true
        @test odet.ifix == 0
        @test odet.nzero == 0

        # Check array dimensions
        @test size(odet.u) == (numpert_total, numpert_total, 2)
        @test size(odet.u_store) == (numpert_total, numpert_total, 2, numsteps_init)
        # Derivative stores start empty and are sized when materialized
        @test size(odet.du_store) == (numpert_total, numpert_total, 0)
        @test size(odet.xi_s_store) == (numpert_total, numpert_total, 0)
        @test odet.du_store_populated == false
        @test length(odet.psi_store) == numsteps_init
        @test length(odet.q_store) == numsteps_init
        @test size(odet.ca_r) == (numpert_total, numpert_total, 2, msing)
        @test size(odet.ca_l) == (numpert_total, numpert_total, 2, msing)
        @test size(odet.fixfac) == (numpert_total, numpert_total, numunorms_init)
        @test length(odet.unorm) == numpert_total
        @test length(odet.unorm0) == numpert_total
    end

    @testset "axis start defaults to the fixed initialization" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        ex = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
        inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
        function axis_state(psilow; kwargs...)
            eq_inputs = copy(inputs["Equilibrium"])
            eq_inputs["psilow"] = psilow
            eq_config = GeneralizedPerturbedEquilibrium.equilibrium_config(merge(inputs, Dict{String,Any}("Equilibrium" => eq_inputs)), ex)
            equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(eq_config, GeneralizedPerturbedEquilibrium.analytic_config(inputs))
            deck = deepcopy(inputs)
            merge!(deck["ForceFreeStates"], Dict{String,Any}(String(k) => v for (k, v) in kwargs))
            ctrl = GeneralizedPerturbedEquilibrium.force_balance_control(deck, ex)
            intr = FFS.ForceFreeStatesInternal()
            intr.nlow = ctrl.nn_low
            intr.nhigh = ctrl.nn_high
            intr.npert = 1
            FFS.sing_lim!(intr, ctrl, equil)
            FFS.sing_find!(intr, equil)
            intr.mlow = min(intr.nlow * equil.params.qmin, 0) - 4 - ctrl.delta_mlow
            intr.mhigh = trunc(Int, intr.nhigh * equil.params.qmax) + ctrl.delta_mhigh
            intr.mpert = intr.mhigh - intr.mlow + 1
            intr.numpert_total = intr.mpert * intr.npert
            mats = FFS.build_matrix_splines(equil, intr, FFS.make_metric(equil, intr.mpert))
            odet = FFS.OdeState(intr.numpert_total, ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, intr.msing)
            return odet, ctrl, mats, equil, intr
        end
        # The default threshold is 0: near the axis the fixed start is used, with no warning.
        odet, ctrl, mats, equil, intr = axis_state(1e-4)
        @test ctrl.frobenius_psi_max == 0
        @test_logs FFS.initialize_el_at_axis!(odet, ctrl, mats, equil.profiles, intr)
        @test iszero(odet.u[:, :, 1]) && odet.u[:, :, 2] ≈ I
        # A start above a positive threshold uses the fixed start, still with no warning.
        odet, ctrl, mats, equil, intr = axis_state(0.3; frobenius_psi_max=0.01)
        @test_logs FFS.initialize_el_at_axis!(odet, ctrl, mats, equil.profiles, intr)
        @test iszero(odet.u[:, :, 1]) && odet.u[:, :, 2] ≈ I
        # Raising the threshold to cover the start opts into the Frobenius start and warns.
        odet, ctrl, mats, equil, intr = axis_state(0.3; frobenius_psi_max=0.5)
        @test_logs (:warn, r"Frobenius axis start") FFS.initialize_el_at_axis!(odet, ctrl, mats, equil.profiles, intr)
        @test odet.u[:, :, 2] ≈ I
        @test any(!iszero, odet.u[:, :, 1])
        # An explicit zero selects the fixed start silently even near the axis.
        odet, ctrl, mats, equil, intr = axis_state(1e-4; frobenius_psi_max=0.0)
        @test_logs FFS.initialize_el_at_axis!(odet, ctrl, mats, equil.profiles, intr)
        @test iszero(odet.u[:, :, 1]) && odet.u[:, :, 2] ≈ I
    end

    @testset "chunk_el_integration_bounds tests" begin
        # Helper to build a minimal control and internal structs
        ctrl = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; algorithm=Forward(; numsteps_init=10, numunorms_init=5), singfac_min=1e-4)

        # Case 1: No singular surfaces -> single chunk to edge
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; mpert=1, numpert_total=1)
        intr.msing = 0
        intr.psilim = 1.0

        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(1, ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, intr.msing)
        odet.psifac = 0.0

        chunks = GeneralizedPerturbedEquilibrium.ForceFreeStates.chunk_el_integration_bounds(odet, ctrl, intr)
        @test length(chunks) == 1
        @test chunks[1].needs_crossing == false

        # Case 2: One singular surface within limits -> crossing chunk then edge
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; mpert=1, numpert_total=1)
        s = GeneralizedPerturbedEquilibrium.ForceFreeStates.SingType()
        s.psifac = 0.5
        s.n = [1]
        s.m = [1]
        s.q1 = 2.0
        intr.sing = [s]
        intr.msing = 1
        intr.psilim = 1.0
        intr.mlow = 1
        intr.mhigh = 1

        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(1, ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, intr.msing)
        odet.psifac = 0.0

        chunks = GeneralizedPerturbedEquilibrium.ForceFreeStates.chunk_el_integration_bounds(odet, ctrl, intr)
        @test length(chunks) == 2
        @test chunks[1].needs_crossing == true
        @test chunks[2].needs_crossing == false
        # Ensure the first chunk ends just before the singular surface
        @test chunks[1].psi_end < intr.sing[1].psifac

        # Case 3: Multiple singular surfaces -> multiple crossing chunks
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; mpert=1, numpert_total=1)
        s1 = GeneralizedPerturbedEquilibrium.ForceFreeStates.SingType(; psifac=0.3, n=[1], m=[1], q1=1.5)
        s2 = GeneralizedPerturbedEquilibrium.ForceFreeStates.SingType(; psifac=0.6, n=[1], m=[1], q1=2.5)
        intr.sing = [s1, s2]
        intr.msing = 2
        intr.psilim = 1.0
        intr.mlow = 1
        intr.mhigh = 1
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(1, ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, intr.msing)
        odet.psifac = 0.0
        ctrl = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; algorithm=Forward(; numsteps_init=10, numunorms_init=5), singfac_min=1e-6)
        chunks = GeneralizedPerturbedEquilibrium.ForceFreeStates.chunk_el_integration_bounds(odet, ctrl, intr)
        @test length(chunks) == 3
        @test all(c.needs_crossing == true for c in chunks[1:2])
        @test chunks[3].needs_crossing == false

        # Case 4: singfac_min == 0 should disable crossing logic -> single chunk
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal(; mpert=1, numpert_total=1)
        intr.sing = [GeneralizedPerturbedEquilibrium.ForceFreeStates.SingType(; psifac=0.4, n=[1], m=[1], q1=2.0)]
        intr.msing = 1
        intr.psilim = 1.0
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(1, ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, intr.msing)
        odet.psifac = 0.0
        ctrl = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; algorithm=Forward(; numsteps_init=10, numunorms_init=5), singfac_min=0.0)
        chunks = GeneralizedPerturbedEquilibrium.ForceFreeStates.chunk_el_integration_bounds(odet, ctrl, intr)
        @test length(chunks) == 1
        @test chunks[1].needs_crossing == false

        # Case 5: both crossings of q = 2 on q = (2 - ε) + a(ψ - ψ0)², at ψ0 ∓ √(ε/a) with q' = ∓2√(aε).
        # With n = 1 their standoffs singfac_min/|q'| overlap exactly when 2ε ≤ singfac_min.
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        ctrl = FFS.ForceFreeStatesControl(; algorithm=Forward(; numsteps_init=10, numunorms_init=5), singfac_min=1e-4)
        function reverse_shear_pair(ε; a=3.0, psi0=0.4)
            intr = FFS.ForceFreeStatesInternal(; mpert=1, numpert_total=1)
            dpsi, q1 = sqrt(ε / a), 2 * sqrt(a * ε)
            intr.sing = [FFS.SingType(; psifac=psi0 - dpsi, n=[1], m=[2], q=2.0, q1=-q1), FFS.SingType(; psifac=psi0 + dpsi, n=[1], m=[2], q=2.0, q1=q1)]
            intr.msing = 2
            intr.psilim = 1.0
            intr.mlow = 1
            intr.mhigh = 3
            odet = FFS.OdeState(1, ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, intr.msing)
            odet.psifac = 0.0
            return odet, intr
        end
        odet, intr = reverse_shear_pair(1e-3)
        chunks = FFS.chunk_el_integration_bounds(odet, ctrl, intr)
        @test length(chunks) == 3
        @test all(c.needs_crossing for c in chunks[1:2])
        odet, intr = reverse_shear_pair(1e-5)
        @test_throws ErrorException FFS.chunk_el_integration_bounds(odet, ctrl, intr)

        # Case 6: a surface tangent to q_min (q' = 0) has an unbounded standoff.
        intr = FFS.ForceFreeStatesInternal(; mpert=1, numpert_total=1)
        intr.sing = [FFS.SingType(; psifac=0.4, n=[1], m=[2], q=2.0, q1=0.0)]
        intr.msing = 1
        intr.psilim = 1.0
        intr.mlow = 1
        intr.mhigh = 3
        odet = FFS.OdeState(1, ctrl.algorithm.numsteps_init, ctrl.algorithm.numunorms_init, intr.msing)
        odet.psifac = 0.0
        @test_throws ErrorException FFS.chunk_el_integration_bounds(odet, ctrl, intr)

        # Case 7: the kinetic path skips the second of two overlapping crossings, with a warning naming it.
        ctrl_kin = FFS.ForceFreeStatesControl(; algorithm=Forward(; numsteps_init=10, numunorms_init=5), singfac_min=1e-4, kinetic=FFS.TestKineticMatrices(; scale=1.0))
        odet, intr = reverse_shear_pair(1e-5)
        intr.kinsing, intr.kmsing = intr.sing, intr.msing
        chunks = @test_logs (:warn, r"Skipping kinetic singular surface m/n=2/1") match_mode = :any FFS.chunk_el_integration_bounds(odet, ctrl_kin, intr)
        @test length(chunks) == 2
        @test chunks[1].needs_crossing && !chunks[2].needs_crossing
    end

    @testset "a kinetic run crosses closer by default" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        kinetic = FFS.TestKineticMatrices(; scale=1.0)
        @test FFS.ForceFreeStatesControl().singfac_min == 5e-4
        @test FFS.ForceFreeStatesControl(; kinetic).singfac_min == 1e-5
        @test FFS.ForceFreeStatesControl(; kinetic, singfac_min=1e-4).singfac_min == 1e-4
    end

    @testset "EdgeScanState" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        # Default construction with sentinel values
        es = FFS.EdgeScanState(2, 0)
        @test es.numpert_total == 2
        @test es.N_edge == 0
        @test length(es.psi) == 0
        @test length(es.total_eigenvalue) == 0

        # Non-trivial N_edge: arrays initialized to NaN
        es2 = FFS.EdgeScanState(3, 5)
        @test es2.N_edge == 5
        @test length(es2.psi) == 5
        @test length(es2.q) == 5
        @test all(isnan, real.(es2.total_eigenvalue))
        @test all(isnan, real.(es2.plasma_energy))
        @test all(isnan, real.(es2.vacuum_energy))
        @test all(isnan, es2.vacuum_eigenvalue)

        # OdeState default construction (smoke test)
        ode = FFS.OdeState(2, 100, 10, 0)
        @test ode.numpert_total == 2
        @test ode.step == 1
    end
end

@testset "materialize_derivative_stores!" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates

    # Integrate a small ideal case and hand back everything the materializer needs.
    function setup_solovev_run()
        example_dir = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
        inputs = TOML.parsefile(joinpath(example_dir, "gpec.toml"))
        intr = FFS.ForceFreeStatesInternal()
        ctrl = GeneralizedPerturbedEquilibrium.force_balance_control(inputs, example_dir)
        eq_config = GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, example_dir)
        sol_cfg = GeneralizedPerturbedEquilibrium.analytic_config(inputs)
        equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(eq_config, sol_cfg)
        intr.wall_settings = GeneralizedPerturbedEquilibrium.Vacuum.parse_wall(get(inputs, "Wall", nothing))
        FFS.sing_lim!(intr, ctrl, equil)
        intr.nlow = ctrl.nn_low
        intr.nhigh = ctrl.nn_high
        intr.npert = 1
        FFS.sing_find!(intr, equil)
        intr.mlow = min(intr.nlow * equil.params.qmin, 0) - 4 - ctrl.delta_mlow
        intr.mhigh = trunc(Int, intr.nhigh * equil.params.qmax) + ctrl.delta_mhigh
        intr.mpert = intr.mhigh - intr.mlow + 1
        intr.numpert_total = intr.mpert * intr.npert
        metric = FFS.make_metric(equil, intr.mpert)
        mats = FFS.build_matrix_splines(equil, intr, metric)
        odet = first(FFS.eulerlagrange_integration(ctrl, equil, mats, intr))
        return odet, ctrl, equil, mats, intr
    end

    odet, ctrl, equil, mats, intr = setup_solovev_run()
    # Untouched copy of the solution, for the column-transform check further down.
    odet_pristine = deepcopy(odet)

    @testset "fills the stores once" begin
        @test isempty(odet.du_store)
        @test !odet.du_store_populated
        @test FFS.materialize_derivative_stores!(odet, equil, mats, intr)
        @test odet.du_store_populated
        @test size(odet.du_store) == (intr.numpert_total, intr.numpert_total, odet.step)
        @test size(odet.xi_s_store) == (intr.numpert_total, intr.numpert_total, odet.step)
        @test all(isfinite, abs.(odet.du_store))
        @test all(isfinite, abs.(odet.xi_s_store))

        # Idempotent: a second call must not overwrite what is already there.
        du_first = copy(odet.du_store)
        @test FFS.materialize_derivative_stores!(odet, equil, mats, intr)
        @test odet.du_store == du_first
    end

    @testset "agrees with a direct kernel evaluation" begin
        npert = intr.numpert_total
        du = zeros(ComplexF64, npert, npert, 2)
        xi_s = zeros(ComplexF64, npert, npert)
        for istep in (1, odet.step ÷ 2, odet.step)
            psi = odet.psi_store[istep]
            u = odet.u_store[:, :, :, istep]
            FFS.el_derivatives!(du, u, false, equil, mats, intr, psi, Ref(1), Ref(1))
            FFS.compute_node_xi_s!(xi_s, @view(du[:, :, 1]), @view(u[:, :, 1]), mats, psi)
            @test odet.du_store[:, :, istep] == du[:, :, 1]
            @test odet.xi_s_store[:, :, istep] == xi_s
        end
    end

    @testset "commutes with a column transform" begin
        # The design relies on du(psi, u*T) == du(psi, u)*T, which is what makes it exact to
        # materialize after the Gaussian fixups and free-boundary normalization rather than
        # transforming stored derivatives alongside u_store.
        npert = intr.numpert_total
        T = Matrix{ComplexF64}(I, npert, npert) .+ 0.25 .* ComplexF64.(reshape(sin.(1:(npert^2)), npert, npert))
        odet_t = deepcopy(odet_pristine)
        for istep in 1:odet_t.step
            odet_t.u_store[:, :, 1, istep] = odet_t.u_store[:, :, 1, istep] * T
            odet_t.u_store[:, :, 2, istep] = odet_t.u_store[:, :, 2, istep] * T
        end
        @test FFS.materialize_derivative_stores!(odet_t, equil, mats, intr)

        for istep in (1, odet.step ÷ 2, odet.step)
            @test isapprox(odet_t.du_store[:, :, istep], odet.du_store[:, :, istep] * T; rtol=1e-10)
            @test isapprox(odet_t.xi_s_store[:, :, istep], odet.xi_s_store[:, :, istep] * T; rtol=1e-10)
        end
    end
end

@testset "resonant block Frobenius exponents" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates

    @testset "traceless block reduces to ∓√(−det) on both sides" begin
        m0 = ComplexF64[1 2; 3 -1]
        α0 = sqrt(-(m0[1, 1] * m0[2, 2] - m0[2, 1] * m0[1, 2]))
        for sig in (1.0, -1.0)
            α, p_big, p_small = FFS.resonant_block_exponents(m0, sig)
            @test α ≈ α0
            @test p_big ≈ -α0
            @test p_small ≈ α0
        end
    end

    @testset "nonzero trace uses the block eigenvalues" begin
        m0 = ComplexF64[2 1; 0.5 4]
        tr = m0[1, 1] + m0[2, 2]
        block_det = m0[1, 1] * m0[2, 2] - m0[2, 1] * m0[1, 2]
        α0 = sqrt(tr * tr / 4 - block_det)
        α, p_big, p_small = FFS.resonant_block_exponents(m0, 1.0)
        @test α === α0
        @test p_big === tr / 2 - α0
        @test p_small === tr / 2 + α0
        @test abs(det(m0 - p_big * I)) < 1e-12
        @test abs(det(m0 - p_small * I)) < 1e-12

        α, p_big, p_small = FFS.resonant_block_exponents(m0, -1.0)
        p_minus = -(tr / 2 - α0)
        p_plus = -(tr / 2 + α0)
        @test p_big === (real(p_minus) < real(p_plus) ? p_minus : p_plus)
        @test p_small === (real(p_minus) < real(p_plus) ? p_plus : p_minus)
        @test real(p_big) < real(p_small)
        @test abs(det(m0 - (-p_big) * I)) < 1e-12
        @test abs(det(m0 - (-p_small) * I)) < 1e-12
    end

    @testset "equal real parts keep the sig ≥ 0 ordering" begin
        # tr = 2, det = 2 → α = √(−1). Both powers have the same real part.
        m0 = ComplexF64[1 1; -1 1]
        tr = m0[1, 1] + m0[2, 2]
        block_det = m0[1, 1] * m0[2, 2] - m0[2, 1] * m0[1, 2]
        α0 = sqrt(tr * tr / 4 - block_det)
        @test real(α0) == 0
        α, p_big, p_small = FFS.resonant_block_exponents(m0, 1.0)
        @test p_big === tr / 2 - α0
        @test p_small === tr / 2 + α0
        α, p_big, p_small = FFS.resonant_block_exponents(m0, -1.0)
        @test p_big === -(tr / 2 + α0)
        @test p_small === -(tr / 2 - α0)
    end

    @testset "Hermitian-structured block: shared imaginary shift, real eigenvectors, same powers on both sides" begin
        # Shape the assembly produces: [−κ+σ/2 φ; γ conj(κ)−σ/2] with φ, γ real and κ → −κ on the left side.
        κ, φ, γ = 0.3 + 0.02im, 0.7, 2.5
        m_right = ComplexF64[-κ+0.5 φ; γ conj(κ)-0.5]
        m_left = ComplexF64[κ-0.5 φ; γ -conj(κ)+0.5]
        α_right, big_right, small_right = FFS.resonant_block_exponents(m_right, 1.0)
        α_left, big_left, small_left = FFS.resonant_block_exponents(m_left, -1.0)
        @test α_right ≈ sqrt((real(κ) - 0.5)^2 + φ * γ)
        @test α_left ≈ α_right
        @test imag(big_right) ≈ -imag(κ)
        @test imag(small_right) ≈ -imag(κ)
        @test big_left ≈ big_right
        @test small_left ≈ small_right
        # ξ′ entries of both leading eigenvectors are real, so the big/small cross-Wronskian 2α/φ is real.
        @test abs(imag(-(m_right[1, 1] - big_right) / φ)) < 1e-14
        @test abs(imag(-(m_right[1, 1] - small_right) / φ)) < 1e-14
        @test -(m_right[1, 1] - small_right) / φ + (m_right[1, 1] - big_right) / φ ≈ 2 * α_right / φ
    end

    @testset "Mercier-unstable block: round-off sign of Im(tr²/4 − det) does not flip α or the big root" begin
        # tr²/4 − det = −0.36 ± 1e-17i; without canonicalisation α = ±0.6i, so the big root depends on that sign.
        for δ in (1e-17, -1e-17)
            m0 = ComplexF64[0.1im 1.0; -0.36+δ*im 0.1im]
            α, p_big, p_small = FFS.resonant_block_exponents(m0, 1.0)
            @test real(α) == 0 && α ≈ 0.6im
            @test p_big ≈ -0.5im
            @test p_small ≈ 0.7im
        end
    end

    @testset "column scaling multiplies each column by dpsi^power" begin
        dpsi = 1.3e-4
        p_big = ComplexF64(-1.2 + 0.1im)
        p_small = ComplexF64(1.8)
        big = ones(ComplexF64, 1, 1)
        small = ones(ComplexF64, 1, 1)
        FFS._apply_column_powers!(big, small, p_big, p_small, dpsi)
        big_ref = ones(ComplexF64, 1, 1)
        small_ref = ones(ComplexF64, 1, 1)
        big_ref .*= dpsi^p_big
        small_ref .*= dpsi^p_small
        @test big == big_ref
        @test small == small_ref
    end
end

@testset "solve_el reports an aborted integration" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    # du/dψ = u² blows up at ψ = 1, so the solver stops short of the interval's end.
    blowup = FFS.ODEProblem((du, u, p, t) -> (du .= u .^ 2), ones(ComplexF64, 1, 1, 2), (0.0, 2.0))
    @test_throws "Euler-Lagrange integration aborted" FFS.solve_el(blowup, 1e-8)
    calm = FFS.ODEProblem((du, u, p, t) -> (du .= -u), ones(ComplexF64, 1, 1, 2), (0.0, 1.0))
    @test FFS.solve_el(calm, 1e-8).u[end] ≈ fill(exp(-1), 1, 1, 2) rtol = 1e-6
end

@testset "Fourfit matrix splines and multi-n Euler-Lagrange reference parity" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    ex = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
    inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
    equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(
        GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, ex),
        GeneralizedPerturbedEquilibrium.analytic_config(inputs))
    intr = FFS.ForceFreeStatesInternal(; mlow=-6, mhigh=12, mpert=19, nlow=1, nhigh=1, npert=1, numpert_total=19)
    metric = FFS.make_metric(equil, intr.mpert)
    m_false = FFS.build_matrix_splines(equil, intr, metric; need_primitives=false, need_abc=true, need_f_gal=false)
    m_true = FFS.build_matrix_splines(equil, intr, metric; need_primitives=true, need_abc=true, need_f_gal=true)
    @test m_false.ideal.F_spline_lower.y == m_true.ideal.F_spline_lower.y
    @test m_false.ideal.G_spline.y == m_true.ideal.G_spline.y
    @test m_false.ideal.K_spline.y == m_true.ideal.K_spline.y
    @test m_false.ideal.A_spline.y == m_true.ideal.A_spline.y
    @test m_false.ideal.C_spline.y == m_true.ideal.C_spline.y

    # Verify stored lower factor matches `cholesky(Hermitian(F_gal)).L` bit-for-bit on every surface.
    F_gal = m_true.ideal.F_spline_gal.y
    F_low = m_false.ideal.F_spline_lower.y
    N = intr.numpert_total
    for ipsi in axes(F_gal, 1)
        Fmat = reshape(copy(@view(F_gal[ipsi, :])), N, N)
        ref_L = Matrix(cholesky(Hermitian(Fmat)).L)
        got_L = reshape(@view(F_low[ipsi, :]), N, N)
        @test got_L == ref_L
    end

    # Multi-n full-matrix path: need_primitives=false/true bit-exact, full Cholesky bit-exact, and off-blocks zero.
    intr2 = FFS.ForceFreeStatesInternal(; mlow=-6, mhigh=12, mpert=19, nlow=1, nhigh=2, npert=2, numpert_total=38)
    m2_false = FFS.build_matrix_splines(equil, intr2, metric; need_primitives=false, need_abc=true, need_f_gal=false)
    m2_true = FFS.build_matrix_splines(equil, intr2, metric; need_primitives=true, need_abc=true, need_f_gal=true)
    @test m2_false.ideal.F_spline_lower.y == m2_true.ideal.F_spline_lower.y
    @test m2_false.ideal.G_spline.y == m2_true.ideal.G_spline.y
    @test m2_false.ideal.K_spline.y == m2_true.ideal.K_spline.y
    F2_gal = m2_true.ideal.F_spline_gal.y
    F2_low = m2_false.ideal.F_spline_lower.y
    blk = intr2.mpert
    for ipsi in axes(F2_gal, 1)
        Fmat = reshape(copy(@view(F2_gal[ipsi, :])), 2 * blk, 2 * blk)
        got_L = reshape(@view(F2_low[ipsi, :]), 2 * blk, 2 * blk)
        @test got_L == Matrix(cholesky(Hermitian(Fmat)).L)
        @test iszero(got_L[1:blk, (blk+1):(2*blk)]) && iszero(got_L[(blk+1):(2*blk), 1:blk])
    end

    @testset "multi-n el_derivatives! matches the full-matrix reference" begin
        N = intr2.numpert_total
        # Pick a flux surface away from every m - n*q resonance so singfac stays finite.
        psi = 0.0
        for cand in range(0.2, 0.9; length=141)
            qc = equil.profiles.q_spline(cand)
            if all(abs(m - n * qc) > 1e-3 for n in intr2.nlow:intr2.nhigh, m in intr2.mlow:intr2.mhigh)
                psi = cand
                break
            end
        end
        @test psi > 0

        # Block-diagonal state: the exact axisymmetric start. The derivative must stay block diagonal
        # and must equal the dense full-matrix solve, with no block shortcut changing the arithmetic.
        u_block = zeros(ComplexF64, N, N, 2)
        for ib in 1:intr2.npert
            r = ((ib - 1) * blk + 1):(ib * blk)
            for j in r, i in r
                u_block[i, j, 1] = complex(sin(0.13 * (i + 2j)), cos(0.17 * (i - j)))
                u_block[i, j, 2] = complex(cos(0.07 * (i * j)), sin(0.11 * (i + 3j)))
            end
        end
        @test all(iszero, u_block[1:blk, (blk + 1):(2blk), :]) &&
              all(iszero, u_block[(blk + 1):(2blk), 1:blk, :])

        du_block = zeros(ComplexF64, N, N, 2)
        q = FFS.el_derivatives!(du_block, u_block, false, equil, m2_false, intr2, psi, Ref(1), Ref(1))
        qref = equil.profiles.q_spline(psi)
        # Under `--check-bounds=yes -O1` (CI), `el_derivatives!` runs from the `-O2` pkgimage while the
        # test script runs at `-O1`, which can shift `q_spline(psi)` by 1 ULP via FMA contraction.
        @test isapprox(q, qref; rtol=0, atol=eps(qref))

        singfac = zeros(Float64, N)
        idx = 1
        for n in intr2.nlow:intr2.nhigh, m in intr2.mlow:intr2.mhigh
            singfac[idx] = inv(m - n * q)
            idx += 1
        end
        fmat = zeros(ComplexF64, N, N)
        kmat = similar(fmat)
        gmat = similar(fmat)
        m2_false.ideal.F_spline_lower(vec(fmat), psi; hint=Ref(1))
        m2_false.ideal.K_spline(vec(kmat), psi; hint=Ref(1))
        m2_false.ideal.G_spline(vec(gmat), psi; hint=Ref(1))
        function full_reference(u1, u2)
            du1 = u2 .* singfac
            mul!(du1, kmat, u1, -1.0, 1.0)
            LAPACK.potrs!('L', fmat, du1)
            du2 = similar(u2)
            mul!(du2, gmat, u1)
            mul!(du2, adjoint(kmat), du1, 1.0, 1.0)
            du1 .*= singfac
            return du1, du2
        end
        # Exact full-matrix N×N BLAS/LAPACK identity on a block-diagonal state: guards both
        # removal of any per-n block shortcut (different M×M blocking) and activation of LAPACK.potrs!.
        ref1, ref2 = full_reference(u_block[:, :, 1], u_block[:, :, 2])
        @test du_block[:, :, 1] == ref1
        @test du_block[:, :, 2] == ref2
        @test all(iszero, du_block[1:blk, (blk + 1):(2blk), :]) &&
              all(iszero, du_block[(blk + 1):(2blk), 1:blk, :])

        # Dense state produced by the Gaussian fixups: every column must participate, so a
        # block-diagonal-only shortcut is not allowed to discard the off-block contributions.
        u_dense = copy(u_block)
        for jb in 1:intr2.npert, ib in 1:intr2.npert
            ib == jb && continue
            ri = ((ib - 1) * blk + 1):(ib * blk)
            rj = ((jb - 1) * blk + 1):(jb * blk)
            for j in rj, i in ri
                u_dense[i, j, 1] += complex(1e-3 * sin(0.31 * (i + 4j)), 1e-3 * cos(0.23 * (i - j)))
                u_dense[i, j, 2] += complex(1e-3 * cos(0.19 * (2i + j)), 1e-3 * sin(0.29 * (i + j)))
            end
        end
        du_dense = zeros(ComplexF64, N, N, 2)
        FFS.el_derivatives!(du_dense, u_dense, false, equil, m2_false, intr2, psi, Ref(1), Ref(1))
        ref1, ref2 = full_reference(u_dense[:, :, 1], u_dense[:, :, 2])
        @test du_dense[:, :, 1] == ref1
        @test du_dense[:, :, 2] == ref2
        @test any(!iszero, du_dense[1:blk, (blk + 1):(2blk), :])

        # Riccati-shaped state (2N right-hand sides) uses the same full-matrix solve.
        u_riccati = zeros(ComplexF64, N, 2N, 2)
        for j in 1:(2N), i in 1:N
            u_riccati[i, j, 1] = complex(sin(0.05 * (i + 3j)), cos(0.09 * (i - j)))
            u_riccati[i, j, 2] = complex(cos(0.03 * (2i + j)), sin(0.07 * (i + 2j)))
        end
        du_riccati = zeros(ComplexF64, N, 2N, 2)
        FFS.el_derivatives!(du_riccati, u_riccati, false, equil, m2_false, intr2, psi, Ref(1), Ref(1))
        ref1, ref2 = full_reference(u_riccati[:, :, 1], u_riccati[:, :, 2])
        @test du_riccati[:, :, 1] == ref1
        @test du_riccati[:, :, 2] == ref2
    end
end

@testset "Free.jl shared-Cholesky eigensolve guards and fallback" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    rng = Random.MersenneTwister(20261206)
    N = 14

    function make_herm_pd(rng, n; shift=5.0)
        A = randn(rng, ComplexF64, n, n)
        return 0.5 * (A' * A + (A' * A)') + shift * I
    end
    function ref_pencils(wp, wv, Nmat)
        wt = wp + wv
        Ev = eigen(wt, Nmat)
        idx = sortperm(real.(Ev.values); rev=true)[end]
        v = Ev.vectors[:, idx]
        vn = real(dot(v, Nmat, v))
        vac_ev = try
            minimum(real.(eigvals(Hermitian(wv), Hermitian(Nmat))))
        catch
            minimum(real.(eigvals(Matrix(Hermitian(wv)), Matrix(Hermitian(Nmat)))))
        end
        return (
            total_eigenvalue=ComplexF64(Ev.values[idx]),
            plasma_energy=ComplexF64(dot(v, wp * v)) / vn,
            vacuum_energy=ComplexF64(dot(v, wv * v)) / vn,
            vacuum_eigenvalue=max(0.0, vac_ev),
        )
    end

    A = randn(rng, ComplexF64, N, N)
    wp_herm = 0.5 * (A + A')
    wv = make_herm_pd(rng, N; shift=1.0)
    Nmat = make_herm_pd(rng, N; shift=5.0)
    S_skew = 1.0im * make_herm_pd(rng, N; shift=2.0)  # strictly skew-Hermitian with strictly positive imaginary Rayleigh quotient

    # 1. 1e-13 Hermitian noise -> fast path activates (exact real total_eigenvalue) and matches QZ reference.
    wt_scale = norm(wp_herm + wv)
    skew_norm = norm(S_skew - S_skew')
    wp_noisy = wp_herm + (1e-13 * wt_scale / skew_norm) * S_skew
    @test FFS._is_nearly_hermitian(wp_noisy + wv, 1e-12)
    res_fast = FFS._solve_free_total_pencils(wp_noisy, wv, Nmat)
    ref_fast = ref_pencils(wp_noisy, wv, Nmat)
    @test imag(res_fast.total_eigenvalue) === 0.0
    @test abs(real(res_fast.total_eigenvalue) - real(ref_fast.total_eigenvalue)) / abs(ref_fast.total_eigenvalue) < 1e-14
    @test abs(res_fast.plasma_energy - ref_fast.plasma_energy) / max(abs(ref_fast.plasma_energy), 1.0) < 1e-12
    @test abs(res_fast.vacuum_energy - ref_fast.vacuum_energy) / max(abs(ref_fast.vacuum_energy), 1.0) < 1e-12
    @test abs(res_fast.vacuum_eigenvalue - ref_fast.vacuum_eigenvalue) / max(abs(ref_fast.vacuum_eigenvalue), 1.0) < 1e-13

    # 2. 1e-11 skew perturbation -> fallback to eigen(wt, Nmat) preserves observable imaginary part.
    wp_skew = wp_herm + (1e-11 * wt_scale / skew_norm) * S_skew
    @test !FFS._is_nearly_hermitian(wp_skew + wv, 1e-12)
    res_skew = FFS._solve_free_total_pencils(wp_skew, wv, Nmat)
    ref_skew = ref_pencils(wp_skew, wv, Nmat)
    @test abs(imag(ref_skew.total_eigenvalue)) > 1e-12
    @test abs(imag(res_skew.total_eigenvalue)) > 1e-12
    @test abs(res_skew.total_eigenvalue - ref_skew.total_eigenvalue) / abs(ref_skew.total_eigenvalue) < 1e-14
    @test abs(res_skew.plasma_energy + res_skew.vacuum_energy - res_skew.total_eigenvalue) / abs(res_skew.total_eigenvalue) < 1e-13

    # 3. Non-PD Hermitian Nmat -> Cholesky guard triggers fallback cleanly without PosDefException.
    Nmat_indef = Matrix{ComplexF64}(Diagonal([isodd(i) ? -2.0 - 0.1 * i : 3.0 + 0.2 * i for i in 1:N]))
    @test !issuccess(cholesky(Hermitian(Nmat_indef); check=false))
    res_nonpd = FFS._solve_free_total_pencils(wp_herm, wv, Nmat_indef)
    ref_nonpd = ref_pencils(wp_herm, wv, Nmat_indef)
    @test abs(res_nonpd.total_eigenvalue - ref_nonpd.total_eigenvalue) / max(abs(ref_nonpd.total_eigenvalue), 1.0) < 1e-13
    @test abs(res_nonpd.vacuum_eigenvalue - ref_nonpd.vacuum_eigenvalue) / max(abs(ref_nonpd.vacuum_eigenvalue), 1.0) < 1e-13

    # 4. Zero, nonfinite, and extreme-scale guards on _is_nearly_hermitian.
    @test !FFS._is_nearly_hermitian(zeros(ComplexF64, 4, 4), 1e-12)
    bad_nan = copy(wp_herm); bad_nan[2, 3] = ComplexF64(NaN, 0.0)
    @test !FFS._is_nearly_hermitian(bad_nan, 1e-12)
    @test FFS._is_nearly_hermitian(1e200 .* wp_herm, 1e-12)
    @test FFS._is_nearly_hermitian(1e-200 .* wp_herm, 1e-12)
end

@testset "Asymptotics sing_matmul!, shared surface derivatives, and _matched_profiles" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    rng = Random.MersenneTwister(20261207)

    # sing_matmul! BLAS-3 vs direct scalar reference, zero allocations, empty/error boundaries.
    let m = 17, n = 34, nrow = 17
        a = randn(rng, ComplexF64, nrow, 2m, 2)
        b = randn(rng, ComplexF64, m, n, 2)
        out_fast = zeros(ComplexF64, nrow, n, 2)
        out_ref = zeros(ComplexF64, nrow, n, 2)
        for j in 1:2, col in 1:n
            out_ref[:, col, j] .= a[:, 1:m, j] * b[:, col, 1] .+ a[:, (m+1):(2m), j] * b[:, col, 2]
        end
        FFS.sing_matmul!(out_fast, a, b)
        @test norm(out_fast - out_ref) / norm(out_ref) < 1e-15
        @test (@allocated FFS.sing_matmul!(out_fast, a, b)) == 0
        @test_throws ErrorException FFS.sing_matmul!(out_fast, zeros(ComplexF64, nrow, 2m + 1, 2), b)
    end

    # Shared surface spline derivatives match unshared evaluation bit-for-bit on both sig = ±1
    # without mutating the cached derivative arrays.
    ex = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
    inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
    equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(
        GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, ex),
        GeneralizedPerturbedEquilibrium.analytic_config(inputs))
    prob = GeneralizedPerturbedEquilibrium.ForceBalanceProblem(equil; GeneralizedPerturbedEquilibrium.force_balance_keywords(inputs, ex)...)
    ctrl, intr, equil, _, mats = GeneralizedPerturbedEquilibrium._prepare_solve(prob, GeneralizedPerturbedEquilibrium.force_balance_algorithm(inputs))
    @test intr.msing >= 1
    s = intr.sing[1]
    derivs = FFS._eval_surface_matrix_derivs(mats, s.psifac, intr.numpert_total)
    f_snap = copy(derivs.f_lower); g_snap = copy(derivs.g); k_snap = copy(derivs.k)
    for sig in (-1.0, 1.0)
        a_shared = FFS.compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=sig, surface_derivs=derivs)
        a_direct = FFS.compute_sing_asymptotics(s, ctrl, equil, mats, intr; sig=sig)
        @test a_shared.alpha == a_direct.alpha
        @test a_shared.power == a_direct.power
        @test a_shared.vmat == a_direct.vmat
    end
    @test derivs.f_lower == f_snap && derivs.g == g_snap && derivs.k == k_snap

    # _compute_node_xi_s_singlethread! and _matched_profiles shape/zeroing/parity (including ngrid_f=0, 1, multi).
    N = intr.numpert_total
    psi_grid = collect(range(0.15, 0.85; length=12))
    q_grid = equil.profiles.q_spline.(psi_grid)
    issing = falses(length(psi_grid)); issing[4] = true; issing[9] = true
    xi_m = randn(rng, ComplexF64, N, length(psi_grid), N)
    dxi_m = randn(rng, ComplexF64, N, length(psi_grid), N)
    basis = FFS.OuterSolutionBasis(psi_grid, q_grid, issing, xi_m, dxi_m, Array{ComplexF64,3}(undef, 0, 0, 0), zeros(Float64, 0, 2))
    dummy_model = GeneralizedPerturbedEquilibrium.GGJModel()
    dummy_match = FFS.MatchResult(zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 2),
        ComplexF64[], 0.0, zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), xi_m, dxi_m,
        Vector{Float64}[], Matrix{ComplexF64}[], Matrix{ComplexF64}[],
        GeneralizedPerturbedEquilibrium.InnerLayer.ToroidalLayerParameters[], dummy_model, nothing)
    prof = FFS._matched_profiles(basis, dummy_match, mats)
    keep_idx = findall(!, issing)
    @test prof.step == length(keep_idx)
    @test size(prof.u_store) == (N, N, 2, length(keep_idx))
    @test all(iszero, prof.u_store[:, :, 2, :])
    ref_xis = Matrix{ComplexF64}(undef, N, N)
    for (ip, k) in enumerate(keep_idx)
        @test prof.u_store[:, :, 1, ip] == xi_m[:, k, :]
        @test prof.du_store[:, :, ip] == dxi_m[:, k, :]
        FFS.compute_node_xi_s!(ref_xis, @view(dxi_m[:, k, :]), @view(xi_m[:, k, :]), mats, psi_grid[k])
        @test prof.xi_s_store[:, :, ip] == ref_xis
    end

    # Edge cases: all points singular (ngrid_f == 0) and single kept node (ngrid_f == 1).
    basis_empty = FFS.OuterSolutionBasis(psi_grid[1:2], q_grid[1:2], trues(2), xi_m[:, 1:2, :], dxi_m[:, 1:2, :],
        Array{ComplexF64,3}(undef, 0, 0, 0), zeros(Float64, 0, 2))
    match_empty = FFS.MatchResult(zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 2),
        ComplexF64[], 0.0, zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), xi_m[:, 1:2, :], dxi_m[:, 1:2, :],
        Vector{Float64}[], Matrix{ComplexF64}[], Matrix{ComplexF64}[],
        GeneralizedPerturbedEquilibrium.InnerLayer.ToroidalLayerParameters[], dummy_model, nothing)
    prof_empty = FFS._matched_profiles(basis_empty, match_empty, mats)
    @test prof_empty.step == 0 && size(prof_empty.u_store) == (N, N, 2, 0)

    basis_one = FFS.OuterSolutionBasis(psi_grid[1:1], q_grid[1:1], falses(1), xi_m[:, 1:1, :], dxi_m[:, 1:1, :],
        Array{ComplexF64,3}(undef, 0, 0, 0), zeros(Float64, 0, 2))
    match_one = FFS.MatchResult(zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 2),
        ComplexF64[], 0.0, zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), xi_m[:, 1:1, :], dxi_m[:, 1:1, :],
        Vector{Float64}[], Matrix{ComplexF64}[], Matrix{ComplexF64}[],
        GeneralizedPerturbedEquilibrium.InnerLayer.ToroidalLayerParameters[], dummy_model, nothing)
    prof_one = FFS._matched_profiles(basis_one, match_one, mats)
    @test prof_one.step == 1 && size(prof_one.u_store) == (N, N, 2, 1) && all(iszero, prof_one.u_store[:, :, 2, :])
    FFS.compute_node_xi_s!(ref_xis, @view(dxi_m[:, 1, :]), @view(xi_m[:, 1, :]), mats, psi_grid[1])
    @test prof_one.xi_s_store[:, :, 1] == ref_xis
end

@testset "Multi-n block-diagonal kernels, Forward Vern9 pooling, and FixedBoundaryStability guards" begin
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    rng = Random.MersenneTwister(20261209)

    ex = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
    inputs = TOML.parsefile(joinpath(ex, "gpec.toml"))
    equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(
        GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, ex),
        GeneralizedPerturbedEquilibrium.analytic_config(inputs))
    intr2 = FFS.ForceFreeStatesInternal(; mlow=-6, mhigh=12, mpert=19, nlow=1, nhigh=2, npert=2, numpert_total=38)
    metric2 = FFS.make_metric(equil, intr2.mpert)
    mats2 = FFS.build_matrix_splines(equil, intr2, metric2; need_primitives=false, need_abc=true, need_f_gal=false)
    N = intr2.numpert_total
    M = intr2.mpert

    # Pick a nonresonant flux surface.
    psi = 0.0
    for cand in range(0.2, 0.9; length=141)
        qc = equil.profiles.q_spline(cand)
        if all(abs(m - n * qc) > 1e-3 for n in intr2.nlow:intr2.nhigh, m in intr2.mlow:intr2.mhigh)
            psi = cand
            break
        end
    end
    @test psi > 0

    @testset "compute_node_xi_s! multi-n block-diagonal and dense RHS parity" begin
        u1_blk = zeros(ComplexF64, N, N)
        du1_blk = zeros(ComplexF64, N, N)
        for ib in 1:2
            r = ((ib - 1) * M + 1):(ib * M)
            u1_blk[r, r] .= randn(rng, ComplexF64, M, M)
            du1_blk[r, r] .= randn(rng, ComplexF64, M, M)
        end
        xi_ref = zeros(ComplexF64, N, N)
        xi_blk = zeros(ComplexF64, N, N)
        FFS.compute_node_xi_s!(xi_ref, du1_blk, u1_blk, mats2, psi; npert=1)
        FFS.compute_node_xi_s!(xi_blk, du1_blk, u1_blk, mats2, psi; npert=2)
        @test norm(xi_blk - xi_ref) / norm(xi_ref) < 1e-14
        @test iszero(xi_blk[1:M, (M+1):N]) && iszero(xi_blk[(M+1):N, 1:M])

        # Dense RHS (off-block nonzeros): must match full dense reference without dropping off-blocks.
        u1_dense = randn(rng, ComplexF64, N, N)
        du1_dense = randn(rng, ComplexF64, N, N)
        FFS.compute_node_xi_s!(xi_ref, du1_dense, u1_dense, mats2, psi; npert=1)
        FFS.compute_node_xi_s!(xi_blk, du1_dense, u1_dense, mats2, psi; npert=2)
        @test norm(xi_blk - xi_ref) / norm(xi_ref) < 1e-14
    end

    @testset "_el_du1! bit-exact parity with el_derivatives! first half" begin
        u = randn(rng, ComplexF64, N, N, 2)
        du_full = zeros(ComplexF64, N, N, 2)
        du1_only = zeros(ComplexF64, N, N)
        q_full = FFS.el_derivatives!(du_full, u, false, equil, mats2, intr2, psi, Ref(1), Ref(1))
        q_only = FFS._el_du1!(du1_only, @view(u[:, :, 1]), @view(u[:, :, 2]), false,
            equil, mats2, intr2, psi, Ref(1), Ref(1))
        @test q_only == q_full
        @test du1_only == du_full[:, :, 1]
    end

    @testset "_eval_blockdiag_mats! matches FastInterpolations cubic evaluation" begin
        bm = FFS._try_build_blockdiag_ideal_mats(mats2, intr2)
        @test bm !== nothing
        fref = zeros(ComplexF64, N * N)
        kref = zeros(ComplexF64, N * N)
        gref = zeros(ComplexF64, N * N)
        for psi_test in (0.19, 0.47, 0.83)
            FFS._eval_blockdiag_mats!(bm, psi_test, Ref(1))
            mats2.ideal.F_spline_lower(fref, psi_test; hint=Ref(1))
            mats2.ideal.K_spline(kref, psi_test; hint=Ref(1))
            mats2.ideal.G_spline(gref, psi_test; hint=Ref(1))
            for ib in 1:2, j in 1:M, i in 1:M
                r0 = (ib - 1) * M
                col = (r0 + j - 1) * N + r0 + i
                @test bm.f_blks[i, j, ib] == fref[col]
                @test bm.k_blks[i, j, ib] == kref[col]
                @test bm.g_blks[i, j, ib] == gref[col]
            end
        end
    end

    @testset "FixedBoundaryStability block-diagonal, off-block fallback guard, reduced skip-LU, and 0-alloc zheevr" begin
        # Block-diagonal Hermitian U1 * U2^{-1} state: npert=2 matches npert=1 to < 1e-13.
        u_blk = zeros(ComplexF64, N, N, 2)
        for ib in 1:2
            r = ((ib - 1) * M + 1):(ib * M)
            A = randn(rng, ComplexF64, M, M)
            H = 0.5 * (A + A') + (ib == 1 ? 0.25 : 2.5) * I
            B = randn(rng, ComplexF64, M, M) + 3.0 * I
            u_blk[r, r, 1] .= H * B
            u_blk[r, r, 2] .= B
        end
        val_ref, nh_ref = FFS.compute_smallest_eigenvalue(u_blk; npert=1)
        val_blk, nh_blk = FFS.compute_smallest_eigenvalue(u_blk; npert=2)
        @test abs(val_blk - val_ref) / max(abs(val_ref), 1.0) < 1e-13
        @test nh_blk == nh_ref

        # Reduced (S, I) state: reduced=true skips lu!(I) and matches reduced=false to < 1e-14.
        u_red = zeros(ComplexF64, N, N, 2)
        u_red[:, :, 1] .= u_blk[:, :, 1] / u_blk[:, :, 2]
        u_red[:, :, 2] .= Matrix{ComplexF64}(I, N, N)
        val_r0, _ = FFS.compute_smallest_eigenvalue(u_red; npert=2, reduced=false)
        val_r1, _ = FFS.compute_smallest_eigenvalue(u_red; npert=2, reduced=true)
        @test abs(val_r1 - val_r0) / max(abs(val_r0), 1.0) < 1e-14

        # Non-zero off-block coupling guard: if off-block entries are non-zero, npert=2 MUST fall back
        # to full N×N zheevr rather than ignoring the off-diagonal blocks.
        u_coupled = zeros(ComplexF64, N, N, 2)
        for i in 1:N
            u_coupled[i, i, 1] = 2.0
            u_coupled[i, i, 2] = 1.0
        end
        # Strong off-block coupling shifts full smallest eigenvalue from 2.0 to 2.0 - 1.5 = 0.5.
        u_coupled[1, M + 1, 1] = 1.5
        u_coupled[M + 1, 1, 1] = 1.5
        val_c_ref, _ = FFS.compute_smallest_eigenvalue(u_coupled; npert=1)
        val_c_got, _ = FFS.compute_smallest_eigenvalue(u_coupled; npert=2)
        @test abs(val_c_ref - 0.5) < 1e-13
        @test abs(val_c_got - val_c_ref) < 1e-13

        # Reusable _SyevrWorkspace runs zero-allocation.
        ws = FFS._SyevrWorkspace(M)
        H_mat = randn(rng, ComplexF64, M, M)
        H_mat = 0.5 * (H_mat + H_mat')
        H_tmp = copy(H_mat)
        function _measure_zheevr_alloc(A, A0, w)
            copyto!(A, A0)
            ev0 = GeneralizedPerturbedEquilibrium.ForceFreeStates._zheevr_min_abs_eigval!(A, w)
            copyto!(A, A0)
            return ev0, (@allocated GeneralizedPerturbedEquilibrium.ForceFreeStates._zheevr_min_abs_eigval!(A, w))
        end
        ev, zheevr_bytes = _measure_zheevr_alloc(H_tmp, H_mat, ws)
        @test isfinite(ev)
        @test zheevr_bytes == 0

        # Non-finite entries strictly in the lower triangle must throw ArgumentError (matching baseline
        # hermitianpart! + eigvals!), never silently return a finite eigenvalue from the upper triangle.
        for bad_u1 in (ComplexF64[1.0 0.0; Inf 1.0], ComplexF64[0.0 0.0; NaN 0.0],
                       ComplexF64[1.0 0.0; -Inf 1.0], ComplexF64[1.0 0.0; ComplexF64(0.0, NaN) 1.0])
            u_bad = zeros(ComplexF64, 2, 2, 2)
            u_bad[:, :, 1] .= bad_u1
            u_bad[1, 1, 2] = 1.0
            u_bad[2, 2, 2] = 1.0
            @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad; npert=1, reduced=true)
            @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad; npert=1, reduced=false)
        end
        u_bad_blk = zeros(ComplexF64, 4, 4, 2)
        for i in 1:4
            u_bad_blk[i, i, 1] = 1.0
            u_bad_blk[i, i, 2] = 1.0
        end
        u_bad_blk[4, 3, 1] = Inf
        @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad_blk; npert=2, reduced=true)
        @test_throws ArgumentError FFS.compute_smallest_eigenvalue(u_bad_blk; npert=2, reduced=false)
    end

    @testset "Asymptotics _sing_matmul_blockdiag! and multi-n block-diagonal parity" begin
        a = zeros(ComplexF64, N, 2N, 2)
        b = zeros(ComplexF64, N, N, 2)
        for ib in 1:2
            r = ((ib - 1) * M + 1):(ib * M)
            a[r, r, 1] .= randn(rng, ComplexF64, M, M)
            a[r, r .+ N, 1] .= randn(rng, ComplexF64, M, M)
            a[r, r, 2] .= randn(rng, ComplexF64, M, M)
            a[r, r .+ N, 2] .= randn(rng, ComplexF64, M, M)
            b[r, r, 1] .= randn(rng, ComplexF64, M, M)
            b[r, r, 2] .= randn(rng, ComplexF64, M, M)
        end
        out_ref = zeros(ComplexF64, N, N, 2)
        out_blk = zeros(ComplexF64, N, N, 2)
        FFS.sing_matmul!(out_ref, a, b)
        FFS._sing_matmul_blockdiag!(out_blk, a, b, M, 2)
        @test norm(out_blk - out_ref) / norm(out_ref) < 1e-14
        @test iszero(out_blk[1:M, (M+1):N, :]) && iszero(out_blk[(M+1):N, 1:M, :])
    end

    @testset "Forward Vern9 integrator pooling activates reinit! across segments" begin
        prob = GeneralizedPerturbedEquilibrium.ForceBalanceProblem(
            equil; GeneralizedPerturbedEquilibrium.force_balance_keywords(inputs, ex)...)
        ctrl, intr, eq_p, _, mats = GeneralizedPerturbedEquilibrium._prepare_solve(
            prob, GeneralizedPerturbedEquilibrium.force_balance_algorithm(inputs))
        @test intr.msing >= 1
        FFS._reset_forward_reinit_hits!()
        odet, _ = FFS.forward_eulerlagrange_integration(ctrl, eq_p, mats, intr)
        @test FFS._FORWARD_REINIT_HITS[] >= intr.msing
        @test odet.step > 0 && isfinite(odet.crit_store[end])
    end

    @testset "Forward opt-in ode_solver (:vern9/:vern8/:vern7) and decouple_toroidal_modes" begin
        # Defaults and 5-arg positional constructor compatibility.
        f_def = Forward()
        @test f_def.decouple_toroidal_modes == false
        @test f_def.ode_solver == :vern9
        f_pos = Forward(1e-9, 5e2, 2000, 50, 2)
        @test f_pos.eulerlagrange_tolerance == 1e-9 && f_pos.renorm_threshold == 5e2
        @test f_pos.numsteps_init == 2000 && f_pos.numunorms_init == 50 && f_pos.save_interval == 2
        @test f_pos.decouple_toroidal_modes == false && f_pos.ode_solver == :vern9

        # Validation rejects unknown ode_solver symbols with ArgumentError.
        @test_throws ArgumentError Forward(; ode_solver=:invalid)
        @test_throws ArgumentError FFS._validate_forward_ode_solver(:rk4)
        @test_throws ArgumentError FFS._forward_ode_solver(:rk4)
        @test FFS._forward_ode_solver(:vern9) isa FFS.Vern9
        @test FFS._forward_ode_solver(:vern8) isa FFS.Vern8
        @test FFS._forward_ode_solver(:vern7) isa FFS.Vern7

        # Single-n Verner solver parity (:vern8 and :vern7 vs :vern9) with reinit! pooling active.
        prob_s = GeneralizedPerturbedEquilibrium.ForceBalanceProblem(
            equil; GeneralizedPerturbedEquilibrium.force_balance_keywords(inputs, ex)...)
        alg_v9 = Forward(; eulerlagrange_tolerance=1e-9, ode_solver=:vern9)
        res_v9 = solve(prob_s, alg_v9; verbose=false)
        for sym in (:vern8, :vern7)
            FFS._reset_forward_reinit_hits!()
            res_s = solve(prob_s, Forward(; eulerlagrange_tolerance=1e-9, ode_solver=sym); verbose=false)
            @test FFS._FORWARD_REINIT_HITS[] >= length(res_s.surfaces)
            @test abs(res_s.free_boundary.et[1] - res_v9.free_boundary.et[1]) /
                  abs(res_v9.free_boundary.et[1]) < 1e-6
            @test norm(res_s.wp - res_v9.wp) / norm(res_v9.wp) < 1e-6
            @test (res_s.diagnostics.nzero > 0) == (res_v9.diagnostics.nzero > 0)
        end

        # Direct solve_el supports :vern8/:vern7 and rejects invalid symbols.
        let prob_dummy = FFS.ODEProblem((du, u, p, t) -> (du .= -u), ones(ComplexF64, 1, 1, 2), (0.0, 0.2))
            s9 = FFS.solve_el(prob_dummy, 1e-9; ode_solver=:vern9)
            s8 = FFS.solve_el(prob_dummy, 1e-9; ode_solver=:vern8)
            s7 = FFS.solve_el(prob_dummy, 1e-9; ode_solver=:vern7)
            @test abs(s8.u[end][1] - s9.u[end][1]) < 1e-8
            @test abs(s7.u[end][1] - s9.u[end][1]) < 1e-8
            @test_throws ArgumentError FFS.solve_el(prob_dummy, 1e-9; ode_solver=:invalid)
        end

        # Direct el_derivatives! opt-in decouple_toroidal_modes=true parity (block-diagonal & dense u)
        # and off-block coupling fallback guard.
        u_blk = zeros(ComplexF64, N, N, 2)
        for ib in 1:2
            r = ((ib - 1) * M + 1):(ib * M)
            u_blk[r, r, 1] .= randn(rng, ComplexF64, M, M)
            u_blk[r, r, 2] .= randn(rng, ComplexF64, M, M)
        end
        du_ref = zeros(ComplexF64, N, N, 2)
        du_dec = zeros(ComplexF64, N, N, 2)
        q_ref = FFS.el_derivatives!(du_ref, u_blk, false, equil, mats2, intr2, psi, Ref(1), Ref(1))
        FFS._reset_forward_decoupled_hits!()
        q_dec = FFS.el_derivatives!(du_dec, u_blk, false, equil, mats2, intr2, psi, Ref(1), Ref(1);
            decouple_toroidal_modes=true)
        @test FFS._FORWARD_DECOUPLED_HITS[] == 1
        @test q_dec == q_ref
        @test norm(du_dec - du_ref) / norm(du_ref) < 1e-13
        @test iszero(du_dec[1:M, (M+1):N, :]) && iszero(du_dec[(M+1):N, 1:M, :])

        # Dense u (nonzero off-blocks) with block-diagonal mats still matches full solve to < 1e-13.
        u_dense = randn(rng, ComplexF64, N, N, 2)
        FFS.el_derivatives!(du_ref, u_dense, false, equil, mats2, intr2, psi, Ref(1), Ref(1))
        FFS._reset_forward_decoupled_hits!()
        FFS.el_derivatives!(du_dec, u_dense, false, equil, mats2, intr2, psi, Ref(1), Ref(1);
            decouple_toroidal_modes=true)
        @test FFS._FORWARD_DECOUPLED_HITS[] == 1
        @test norm(du_dec - du_ref) / norm(du_ref) < 1e-13

        # Multi-n end-to-end Forward(; decouple_toroidal_modes=true) parity (< 1e-9) & positive activation.
        ex_mn = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example_multi_n")
        in_mn = TOML.parsefile(joinpath(ex_mn, "gpec.toml"))
        in_mn64 = deepcopy(in_mn)
        in_mn64["Equilibrium"]["mpsi"] = 64
        eq_mn64 = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(
            GeneralizedPerturbedEquilibrium.equilibrium_config(in_mn64, ex_mn),
            GeneralizedPerturbedEquilibrium.analytic_config(in_mn64))
        prob_mn64 = GeneralizedPerturbedEquilibrium.ForceBalanceProblem(
            eq_mn64; GeneralizedPerturbedEquilibrium.force_balance_keywords(in_mn64, ex_mn)...)
        res_mn_def = solve(prob_mn64, Forward(; eulerlagrange_tolerance=1e-10, decouple_toroidal_modes=false); verbose=false)
        FFS._reset_forward_decoupled_hits!()
        res_mn_dec = solve(prob_mn64, Forward(; eulerlagrange_tolerance=1e-10, decouple_toroidal_modes=true); verbose=false)
        @test FFS._FORWARD_DECOUPLED_HITS[] == 2
        @test norm(res_mn_dec.free_boundary.et - res_mn_def.free_boundary.et) /
              norm(res_mn_def.free_boundary.et) < 1e-9
        @test norm(res_mn_dec.wp - res_mn_def.wp) / norm(res_mn_def.wp) < 1e-8
        @test res_mn_dec.diagnostics.nzero == res_mn_def.diagnostics.nzero
        @test isfinite(res_mn_dec.diagnostics.crit_store[end])

        # Downstream interior-solution parity: materialized derivatives (du_store, xi_s_store),
        # singular-surface coupling (C_delta_prime, C_resonant_current, C_island_width_sq), and
        # perturbed_equilibrium must have zero crossing-gap spikes and match coupled Forward.
        let PE = GeneralizedPerturbedEquilibrium.PerturbedEquilibrium,
            FT = GeneralizedPerturbedEquilibrium.ForcingTerms
            kw_nw = merge(Dict(GeneralizedPerturbedEquilibrium.force_balance_keywords(in_mn64, ex_mn)),
                Dict{Symbol,Any}(:wall => nothing))
            prob_nw = GeneralizedPerturbedEquilibrium.ForceBalanceProblem(eq_mn64; kw_nw...)
            res_nw_def = solve(prob_nw, Forward(; eulerlagrange_tolerance=1e-10, decouple_toroidal_modes=false); verbose=false)
            res_nw_dec = solve(prob_nw, Forward(; eulerlagrange_tolerance=1e-10, decouple_toroidal_modes=true); verbose=false)
            @test all(isfinite, abs.(res_nw_dec.solution.du_store))
            @test all(isfinite, abs.(res_nw_dec.solution.xi_s_store))
            @test isapprox(maximum(abs, res_nw_dec.solution.du_store), maximum(abs, res_nw_def.solution.du_store); rtol=1e-6)
            @test isapprox(maximum(abs, res_nw_dec.solution.xi_s_store), maximum(abs, res_nw_def.solution.xi_s_store); rtol=1e-6)

            # Singular-surface coupling and perturbed_equilibrium under unit RMP forcing (matching
            # both default singfac_min=5e-4 and deck singfac_min=1e-4).
            resp_def = PE.plasma_response(res_nw_def; compute_singular_coupling=true, verbose=false)
            resp_dec = PE.plasma_response(res_nw_dec; compute_singular_coupling=true, verbose=false)
            for row in 1:size(resp_def.C_delta_prime, 1)
                @test norm(resp_dec.C_delta_prime[row, :] - resp_def.C_delta_prime[row, :]) /
                      max(norm(resp_def.C_delta_prime[row, :]), 1e-30) < 5e-3
                @test norm(resp_dec.C_resonant_current[row, :] - resp_def.C_resonant_current[row, :]) /
                      max(norm(resp_def.C_resonant_current[row, :]), 1e-30) < 5e-3
                @test norm(resp_dec.C_resonant_area_weighted_field[row, :] - resp_def.C_resonant_area_weighted_field[row, :]) /
                      max(norm(resp_def.C_resonant_area_weighted_field[row, :]), 1e-30) < 5e-3
                @test norm(resp_dec.C_island_width_sq[row, :] - resp_def.C_island_width_sq[row, :]) /
                      max(norm(resp_def.C_island_width_sq[row, :]), 1e-30) < 5e-3
            end
            modes_u = [FT.ForcingMode(m, n, 1.0 + 0.0im) for (m, n) in zip(resp_def.m_modes, resp_def.n_modes)]
            rmp = FT.RMPField(modes_u)
            pe_def = PE.perturbed_equilibrium(resp_def, rmp; verbose=false)
            pe_dec = PE.perturbed_equilibrium(resp_dec, rmp; verbose=false)
            @test norm(abs.(pe_dec.dominant_forcing_overlap) .- abs.(pe_def.dominant_forcing_overlap)) /
                  max(norm(abs.(pe_def.dominant_forcing_overlap)), 1e-30) < 5e-3
            @test isapprox(maximum(abs, pe_dec.xi_modes.clebsch_psi1), maximum(abs, pe_def.xi_modes.clebsch_psi1); rtol=1e-4)
            @test isapprox(maximum(abs, pe_dec.xi_modes.zeta), maximum(abs, pe_def.xi_modes.zeta); rtol=1e-4)
            @test isapprox(maximum(abs, pe_dec.xi_modes.R), maximum(abs, pe_def.xi_modes.R); rtol=1e-4)
            @test isapprox(maximum(abs, pe_dec.b_modes.Z), maximum(abs, pe_def.b_modes.Z); rtol=1e-4)
        end

        # Non-block-diagonal synthetic fallback guard: mutating an off-block entry of K_spline
        # must reject decoupling and fall back cleanly to the full Npert×Npert solve.
        eq_mn = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(
            GeneralizedPerturbedEquilibrium.equilibrium_config(in_mn, ex_mn),
            GeneralizedPerturbedEquilibrium.analytic_config(in_mn))
        prob_mn = GeneralizedPerturbedEquilibrium.ForceBalanceProblem(
            eq_mn; GeneralizedPerturbedEquilibrium.force_balance_keywords(in_mn, ex_mn)...)
        ctrl_m, intr_m, eq_m, _, mats_m = GeneralizedPerturbedEquilibrium._prepare_solve(
            prob_mn, Forward(; eulerlagrange_tolerance=1e-8, decouple_toroidal_modes=true))
        Nm = intr_m.numpert_total
        Mm = intr_m.mpert
        @test FFS._ideal_mats_block_diagonal(mats_m, Mm, 2)
        off_col = 1 + Mm * Nm  # matrix entry (1, Mm + 1): strictly off-block
        k_saved = copy(mats_m.ideal.K_spline.y[:, off_col])
        kz_saved = copy(mats_m.ideal.K_spline.z[:, off_col])
        try
            mats_m.ideal.K_spline.y[:, off_col] .= 1e-3 + 2e-3im
            @test !FFS._ideal_mats_block_diagonal(mats_m, Mm, 2)
            # Direct el_derivatives! fallback must match full solve bit-for-bit with 0 decoupled hits.
            u_t = randn(rng, ComplexF64, Nm, Nm, 2)
            d_full = zeros(ComplexF64, Nm, Nm, 2)
            d_guard = zeros(ComplexF64, Nm, Nm, 2)
            FFS.el_derivatives!(d_full, u_t, false, eq_m, mats_m, intr_m, 0.5, Ref(1), Ref(1);
                decouple_toroidal_modes=false)
            FFS._reset_forward_decoupled_hits!()
            FFS.el_derivatives!(d_guard, u_t, false, eq_m, mats_m, intr_m, 0.5, Ref(1), Ref(1);
                decouple_toroidal_modes=true)
            @test FFS._FORWARD_DECOUPLED_HITS[] == 0
            @test d_guard == d_full
            # Full forward_eulerlagrange_integration also falls back cleanly (0 decoupled hits).
            ctrl_f = FFS.ForceFreeStatesControl(;
                algorithm=Forward(; eulerlagrange_tolerance=1e-8, decouple_toroidal_modes=false),
                nn_low=1, nn_high=2, qlow=ctrl_m.qlow, qhigh=ctrl_m.qhigh,
                singfac_min=ctrl_m.singfac_min, truncate_at_rational_offset=false)
            odet_f, _ = FFS.forward_eulerlagrange_integration(ctrl_f, eq_m, mats_m, intr_m)
            FFS._reset_forward_decoupled_hits!()
            odet_g, _ = FFS.forward_eulerlagrange_integration(ctrl_m, eq_m, mats_m, intr_m)
            @test FFS._FORWARD_DECOUPLED_HITS[] == 0
            @test odet_g.u == odet_f.u
        finally
            mats_m.ideal.K_spline.y[:, off_col] .= k_saved
            mats_m.ideal.K_spline.z[:, off_col] .= kz_saved
        end
    end
end
