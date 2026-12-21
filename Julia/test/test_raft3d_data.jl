# Raft3D against the SurferBot literature: speed (T3D-14), motor position (T3D-16), printed stiffness (T3D-19).
using Test
using Surferbot
include("raft3d/thresholds.jl"); include("raft3d/reference.jl"); include("raft3d/helpers.jl")
const R3 = Surferbot.Raft3D
design(; kw...) = R3.Params(; SURFERBOT_DISC_KW..., kw...)

@testset "T3D-14 SurferBot speed with a unit friction factor" begin
    U = R3.speed(design(alpha_f = 1.0))[1]
    ref = 0.018                                    # Rhee et al. 2022, 1.8 +- 0.3 cm/s
    @test ref / TOL.speed_factor <= U <= ref * TOL.speed_factor
end

@testset "T3D-16 rigid raft, motor position sweep" begin
    xs = [0.0, -0.006, -0.012, -0.018, -0.022]
    U = [R3.speed(design(D = 1e3, x_m = x))[1] for x in xs]
    @test U[1] < 0.01 * U[3]                        # centred motor: no thrust
    @test issorted(U)                               # grows toward the edge
end

@testset "T3D-19 the printed stiffness is nearly rigid" begin
    Uflex = R3.speed(design(D = D_of_kappa(SURFERBOT.kappa_printed)))[1]
    Urigid = R3.speed(design(D = 1e3))[1]
    @test isapprox(Uflex, Urigid; rtol = 0.05)      # disc with the strip-defined D: 2.7 % apart, so the strip-based 2 % does not carry over
end
