# Raft3D against the SurferBot literature: speed (T3D-14), motor position (T3D-16), printed stiffness (T3D-19).
using Test, LinearAlgebra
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

# SurferBot footprint (5 cm x 3 cm) as an ellipse, against Rhee et al. 2022: edge motion, wave field and speed.
@testset "T3D-15 edge motion of the SurferBot footprint" begin
    mu = (SURFERBOT.mass - SURFERBOT.m_M) / (pi * 0.025 * 0.015)
    p = R3.Params(; SURFERBOT_DISC_KW..., b = 0.015, mu = mu)
    U0, s = R3.speed(p)
    pm = R3.plate_modes(p; n = R3._sizes(p).nplate)
    peak_to_peak(x) = 2 * abs(dot(R3.eval_modes(p, pm, x, 0.0)[1], s.a))
    @test isapprox(peak_to_peak(-p.a), 125e-6; rtol = TOL.amp_rel_rhee)     # rear edge, motor side
    @test isapprox(peak_to_peak(p.a), 25e-6; rtol = TOL.amp_rel_rhee)       # front edge
    # At the measured speed: thrust against the wave-asymmetry estimate of Rhee et al. (83 uN, their plane-wave formula)
    at = R3.solve(p; U = 0.018)
    @test isapprox(at.Fx + at.W2, 83e-6; rtol = TOL.amp_rel_rhee)
    sz = R3._sizes(p); B = R3.pressure_basis(sz.M, sz.nrad)
    d = collect(range(0.005, 0.035, length = 61))
    wave(x; kw...) = R3.first_order_fields(p, B, at, x, fill(1e-9, length(x)), p.a + 0.04; kw...)[:, 1]
    behind = wave(-(p.a .+ d))
    @test isapprox(behind, wave(-(p.a .+ d); mmax = 80); rtol = 1e-3)       # enough angular harmonics for the wavelength
    # Known failures. Decay of the rear wave: 0.26 per cm in the model, their fit is 0.41 +- 0.04.
    decay = (hcat(ones(length(d)), -d) \ log.(abs.(behind)))[2] / 100       # per cm
    @test_broken 0.37 <= decay <= 0.45
    # Wave 1 cm ahead of the front edge: about 100 um in their figure 5(d), about 10 um in the model.
    @test_broken isapprox(abs(wave([p.a + 0.01])[1]), 100e-6; rtol = TOL.amp_rel_rhee)
    # Speed: about 5.3 cm/s against 1.8 +- 0.3 measured. Not explained.
    @test_broken 0.018 / TOL.speed_factor <= U0 <= 0.018 * TOL.speed_factor
end

# T3D-18, plate alone: a rigid disc carrying the motor mass, water removed, against rigid-body dynamics.
@testset "T3D-18 rigid disc in vacuum" begin
    p = R3.Params(; SURFERBOT_DISC_KW..., D = 1e6, rho = 1e-6, sigma = 1e-10, tangential_load = false)
    s = R3.solve(p)
    pm = R3.plate_modes(p; n = R3._sizes(p).nplate)
    disc = p.mu * pi * p.a^2
    m = disc + p.m_p
    xc = p.m_p * p.x_m / m
    I = disc * p.a^2 / 4 + disc * xc^2 + p.m_p * (p.x_m - xc)^2
    f = p.m_p * p.omega^2 * p.r_e
    for x in (-p.a, 0.0, p.a)
        exact = -f / p.omega^2 * (1 / m + (x - xc) * (p.x_m - xc) / I)
        @test isapprox(dot(R3.eval_modes(p, pm, x, 0.0)[1], s.a), exact; rtol = TOL.analytic_modes)
    end
end
