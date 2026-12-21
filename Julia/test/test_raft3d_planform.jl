# Raft3D planform dependence: continuity through the disc (a = b) and monotone width dependence at fixed motor and areal mass.
using Test
using Surferbot
include("raft3d/thresholds.jl"); include("raft3d/reference.jl"); include("raft3d/helpers.jl")
const R3 = Surferbot.Raft3D

const SWEEP = [0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.6]
const SWEEP_U = Dict(r => R3.speed(R3.Params(; SURFERBOT_DISC_KW..., b = 0.025 * r))[1] for r in SWEEP)

@testset "T3D-4 planform continuity through the disc" begin
    rs = [0.8, 0.9, 1.0, 1.1, 1.25]
    lU = [log(SWEEP_U[r]) for r in rs]
    slopes = diff(lU) ./ diff(log.(rs))
    @test all(slopes .< 0)                                   # a wider raft carries more mass for the same motor
    @test maximum(abs.(diff(slopes))) < 0.5 * abs(sum(slopes) / length(slopes))   # no kink at the disc
end

@testset "T3D-20 width dependence is monotone and finite" begin
    U = [SWEEP_U[r] for r in (0.6, 1.0, 1.6)]
    @test all(isfinite, U) && U[1] > U[2] > U[3] > 0
end
