# Raft3D, exact limits: static stiffness of a disc (T3D-1, T3D-2) and free-plate frequencies (T3D-3).
using Test
using Surferbot
include("raft3d/thresholds.jl"); include("raft3d/reference.jl"); include("raft3d/helpers.jl")
const R3 = Surferbot.Raft3D

@testset "T3D-1 static heave stiffness" begin
    for a in (0.015, 0.025, 0.04)
        p = R3.Params(; a = a, b = a, rho = 1000.0, g = 9.81, sigma = 0.0722)
        @test isapprox(R3.static_stiffness(p).heave, heave_stiffness_disc(a, 1000.0, 9.81, 0.0722); rtol = TOL.static_stiffness)
    end
end

@testset "T3D-2 static pitch stiffness" begin
    for a in (0.015, 0.025, 0.04)
        p = R3.Params(; a = a, b = a, rho = 1000.0, g = 9.81, sigma = 0.0722)
        @test isapprox(R3.static_stiffness(p).pitch, pitch_stiffness_disc(a, 1000.0, 9.81, 0.0722); rtol = TOL.static_stiffness)
    end
end

# T3D-1 and T3D-2 again, through the water block and plate basis that the solver uses.
@testset "T3D-1, T3D-2 static stiffness of the solver's water block" begin
    for a in (0.015, 0.025, 0.04)
        p = R3.Params(; a = a, b = a, rho = 1000.0, g = 9.81, sigma = 0.0722)
        sz = R3._sizes(p); B = R3.pressure_basis(sz.M, sz.nrad); pm = R3.plate_modes(p; n = sz.nplate)
        Bm = R3.coupling_matrix(p, B, pm)
        K = transpose(Bm) * (R3.water_block(p, B; omega = 0.0, U = 0.0, nphi = sz.nphi) \ Bm)
        pts = [(a * r * cos(t), a * r * sin(t)) for r in range(0.1, 1, 8) for t in range(0, 2pi, 17)]
        Psi = permutedims(reduce(hcat, [R3.eval_modes(p, pm, x, y)[1] for (x, y) in pts]))
        heave = Psi \ fill(1.0, length(pts)); pitch = Psi \ [x for (x, _) in pts]
        @test isapprox(real(transpose(heave) * K * heave), heave_stiffness_disc(a, 1000.0, 9.81, 0.0722); rtol = TOL.static_stiffness)
        @test isapprox(real(transpose(pitch) * K * pitch), pitch_stiffness_disc(a, 1000.0, 9.81, 0.0722); rtol = TOL.static_stiffness)
    end
end

@testset "T3D-3 free-plate frequencies in vacuum" begin
    f = R3.plate_frequencies(1.0, 1.0, 0.3; n = 12)
    @test isapprox(f[1], BESSEL_ROOTS_NU03.m2n0; rtol = TOL.plate_bessel)
    @test isapprox(f[2], BESSEL_ROOTS_NU03.m0n1; rtol = TOL.plate_bessel)
    g33 = R3.plate_frequencies(1.0, 1.0, 0.33; n = 12)
    @test isapprox(g33[1], free_disc_root(2, 0.33, 1.8, 2.8); rtol = TOL.plate_bessel)
    @test isapprox(g33[2], free_disc_root(0, 0.33, 2.5, 3.5); rtol = TOL.plate_bessel)
    @test isapprox(free_disc_root(2, 0.3, 1.8, 2.8), BESSEL_ROOTS_NU03.m2n0; rtol = TOL.plate_bessel)
    for ratio in (1.0, 1.5, 2.0, 3.0)                                      # frequencies do not increase with the basis degree
        lo = R3.plate_frequencies(1.0, ratio, 0.3; n = 8); hi = R3.plate_frequencies(1.0, ratio, 0.3; n = 12)
        @test all(hi[1:3] .<= lo[1:3] .+ 1e-9)
    end
end
