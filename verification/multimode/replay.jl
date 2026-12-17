module PivotReplay
using GeneralizedPerturbedEquilibrium, LinearAlgebra, Random, Test, SHA
const F = GeneralizedPerturbedEquilibrium.ForceFreeStates

# Identity inputs expose the actual column updates with no later cancellation.
function fixture(n, order; blocks=1)
    intr = F.ForceFreeStatesInternal(; numpert_total=n, mpert=n ÷ blocks, npert=blocks)
    state = F.OdeState(n, 2, 1, 0)
    state.ifix = 1
    state.index[:, 1] .= order
    state.fixstep[1] = 1
    for k in 1:2, step in 1:2
        state.u_store[:, :, k, step] .= Matrix{ComplexF64}(I, n, n)
    end
    return intr, state
end

# The published pre-patch source uses the split expression for both orders.
# Only an explicitly requested, source-pinned control may use that expectation.
const split_control = ARGS == ["--split-control"] && abspath(PROGRAM_FILE) == @__FILE__
if split_control
    source = joinpath(dirname(pathof(GeneralizedPerturbedEquilibrium)), "ForceFreeStates", "EulerLagrange.jl")
    bytes2hex(sha256(read(source))) == "9b2f309e3f0f6c54854ffcd8b57b456a9f9aa3bc4d6e154fa1146a4f1ca33255" || error("expected the unmodified split control")
    println("Unmodified split control only")
end

# Expect round-to-nearest binary64, contraction only in the explicitly fused branch.
# A compiler change that contracts the split branch must surface as a replay failure.
@testset "binary64 witness in transform_u!" begin
    for (k, j) in [(2, 3), (3, 2)]
        intr, state = fixture(3, [1, k, j])
        state.fixfac[1, j, 1] = -1
        state.fixfac[1, k, 1] = 1 + 2.0^-27
        state.fixfac[k, j, 1] = 1 - 2.0^-27
        F.transform_u!(state, intr)
        @test state.u_store[1, j, 1, 1] == (!split_control && j < k ? -2.0^-54 : 0.0)
        @test state.u_store[1, j, 2, 1] == state.u_store[1, j, 1, 1]
    end
end

@testset "dense pivot and block eligibility" begin
    rng = MersenneTwister(6319)
    for n in (1, 2, 33, 127, 128, 129, 255, 256, 257), coupled in (false, true)
        blocks = iseven(n) ? 2 : 1
        order = randperm(rng, n)
        intr, state = fixture(n, order; blocks)
        k = first(order)
        R = Matrix{ComplexF64}(I, n, n)
        for j in order[2:end]
            if coupled || (j - 1) ÷ intr.mpert == (k - 1) ÷ intr.mpert
                R[k, j] = state.fixfac[k, j, 1] = randn(rng, ComplexF64)
            end
        end
        if blocks == 2
            @test F._is_block_diagonal(R, intr.mpert, blocks) == !coupled
        end
        # One populated pivot gives an exact dense reference independent of operand order.
        F.transform_u!(state, intr; decouple=true)
        for k in 1:2
            @test state.u_store[:, :, k, 1] == R
            @test state.u_store[:, :, k, 2] == I
        end
    end
end
end
