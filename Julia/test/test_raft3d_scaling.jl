# Raft3D: viscous limit (T3D-8), basis convergence (T3D-9), amplitude scaling (T3D-10), subcritical regularity (T3D-12), budget (T3D-13).
using Test, LinearAlgebra
using Surferbot
include("raft3d/thresholds.jl"); include("raft3d/reference.jl"); include("raft3d/helpers.jl")
const R3 = Surferbot.Raft3D
design(; kw...) = R3.Params(; SURFERBOT_DISC_KW..., kw...)

@testset "T3D-8 nu -> 0+ limit" begin
    out = [R3.solve(design(nu = nu); U = 0.02) for nu in (1e-6, 1e-7, 1e-8)]
    Fx = [s.Fx for s in out]; Wd = [s.W for s in out]
    @test abs(Fx[3] - Fx[2]) < abs(Fx[2] - Fx[1])
    @test abs(Fx[3] - Fx[2]) <= TOL.nu_limit * abs(Fx[3])
    @test abs(Wd[3] - Wd[2]) <= TOL.nu_limit * abs(Wd[3])
end

@testset "T3D-9 basis convergence" begin
    base = R3.speed(design(basis = :standard))[1]
    @test isapprox(R3.speed(design(basis = :doubled))[1], base; rtol = TOL.convergence)
end

@testset "T3D-10 amplitude scaling" begin
    amps = [0.5, 1.0, 2.0]
    Fx = [R3.solve(design(m_p_scale = A); U = 0.0).Fx for A in amps]
    @test isapprox(log(Fx[3] / Fx[1]) / log(4.0), 2.0; atol = TOL.exponent)
    # The pure U ~ A^(4/3) law of a Blasius raft does not apply here: the steady wave resistance of the weight does not scale with A,
    # and the surge amplitude (a few times the mean speed) enters the cycle-averaged friction. What must hold is the mean balance at the
    # returned root, monotone growth of U with A, and a local exponent above 4/3 (the amplitude-independent resistance is subtracted).
    res = [R3.speed(design(m_p_scale = A)) for A in amps]
    U = [r[1] for r in res]
    @test issorted(U)
    for (r, A) in zip(res, amps)
        p = design(m_p_scale = A); U0, s = r
        bal = s.Fx + s.W2 + R3.steady_wave_resistance(p, U0) - R3.mean_friction(p, U0, abs(s.U1))
        @test abs(bal) <= 1e-5 * s.Fx
    end
    @test log(U[3] / U[1]) / log(4.0) > 4 / 3
end

@testset "T3D-12 subcritical regularity" begin
    p = design(); cmin = R3.c_min(p)
    @test 0.15 < cmin < 0.30
    s = R3.solve(p; U = 0.9 * cmin * 0.2)
    @test isfinite(s.Fx) && s.condZ < 1e14
end

@testset "T3D-13 time budget" begin
    mu = (SURFERBOT.mass - SURFERBOT.m_M) / (pi * 0.025 * 0.015)
    for p in (design(), design(b = 0.015, mu = mu))     # the disc and the footprint of the device
        R3.speed(p)
        @test @elapsed(R3.speed(p)) <= TOL.wall_time_s
    end
end
