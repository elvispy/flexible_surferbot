# Raft3D, first-order solve: radiated power (T3D-5), power balance (T3D-6), reciprocity and mirror symmetry (T3D-7), symmetry (T3D-11).
using Test, LinearAlgebra
using Surferbot
include("raft3d/thresholds.jl"); include("raft3d/reference.jl"); include("raft3d/helpers.jl")
const R3 = Surferbot.Raft3D
design(; kw...) = R3.Params(; SURFERBOT_DISC_KW..., kw...)

@testset "T3D-5 radiated power of a uniform disc load (nu -> 0+ limit of the power form)" begin
    a, omega, H = 0.025, 2pi * 80, 0.2
    p = R3.Params(; a = a, b = a, H = H, nu = 1e-9, omega = omega, load = :uniform_pressure, p0 = 1.0)
    @test isapprox(R3.solve(p; U = 0.0).W, kochin_power_uniform_disc(1.0, a, omega, H, 1000.0, 9.81, 0.0722); rtol = TOL.kochin_power)
end

@testset "T3D-6 power balance" begin
    for U in (0.0, 0.02, 0.05)
        s = R3.solve(design(tau = 1e-4); U = U)
        @test s.P_plate_loss > 0
        @test abs(s.P_motor - (s.omega * s.J + s.P_plate_loss)) <= TOL.power_balance * abs(s.P_motor)
        @test s.W > 0                                                  # dissipation of the water is positive
        @test isapprox(s.W, s.omega * s.J - U * s.Fx; rtol = 1e-12)
    end
end

@testset "T3D-7 reciprocity and mirror symmetry" begin
    p = design()
    Zp, Zm = R3.Z_matrix(p, 0.03), R3.Z_matrix(p, -0.03)
    @test norm(transpose(Zp) - Zm) <= TOL.reciprocity * norm(Zp)
    sL = R3.solve(design(x_m = -0.003, tangential_load = false); U = 0.02)
    sR = R3.solve(design(x_m = 0.003, tangential_load = false); U = -0.02)
    @test isapprox(sL.Fx, -sR.Fx; rtol = 1e-8)
end

@testset "T3D-11 symmetric centred normal motor gives no force at rest" begin
    off = abs(R3.solve(design(tangential_load = false); U = 0.0).Fx)
    @test off > 0
    @test abs(R3.solve(design(x_m = 0.0, tangential_load = false); U = 0.0).Fx) <= TOL.zero_force * off
end
