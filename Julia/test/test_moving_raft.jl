using Test
using Surferbot
using QuadGK: quadgk

# Test battery for the moving-raft solver (see docs/moving_raft/design.md).
# Every entry is @test_broken until the solver exists: an undefined name counts as broken, and
# an entry that starts to pass errors, which forces the placeholder to be replaced by a real test.

const _TESTS = [
    "null: no loads gives zero response and U = 0",
    "tethered limit: U -> 0 reproduces flexible_solver",
    "Doppler consistency of free waves",
    "mirror covariance and zero thrust for a symmetric raft at U = 0",
    "energy balance and nu -> 0 convergence",
    "thrust identity against the momentum-flux integral",
    "internal motor: zero mean horizontal force",
    "rigid-raft limit (EI -> infinity)",
    "hydrostatic limit (omega -> 0)",
    "far-field wavenumbers match viscous-corrected roots",
    "independence of the truncation ell",
    "scaling: linear response, quadratic mean thrust",
    "motor orbit limits and rotation reversal",
]

@testset "Moving raft battery" begin
    for name in _TESTS
        @testset "$name" begin
            @test_broken Surferbot.moving_raft_solve(Surferbot.MovingRaftParams()) isa Any
        end
    end
end

const _fl = (rho = 1000.0, nu = 1e-6, d = 0.03, L = 0.05)

@testset "Moving raft: friction law" begin
    for U in (0.004, 0.02, -0.01)
        # D is the integral of b; b(xi, U) = -b(-xi, -U) (mirror image, sign of the motion).
        D, _ = quadgk(xi -> blasius_b(xi, U; _fl...), -_fl.L / 2, _fl.L / 2; rtol = 1e-10)
        @test D ≈ blasius_D(U; _fl...) rtol = 1e-7
        @test blasius_b(0.01, U; _fl...) ≈ -blasius_b(-0.01, -U; _fl...)
        # D' is the derivative of D.
        h = 1e-6 * abs(U)
        @test blasius_dD(U; _fl...) ≈ (blasius_D(U + h; _fl...) - blasius_D(U - h; _fl...)) / 2h rtol = 1e-6
    end
end

@testset "Moving raft: surge transfer function" begin
    # Independent check: integrate m U' = Re(F e^{i w t}) - D' U with RK4 until the transient
    # (rate D'/m) has decayed, then compare with Re(U1 e^{i w t}).
    m, Dp, F = 2e-3, 0.05, 1.3e-2
    for w in (2pi * 0.5, 2pi * 5, 2pi * 80)
        U1 = surge_U1(F, 0.0, 0.0, w, m, Dp)
        f(t, U) = (F * cos(w * t) - Dp * U) / m
        T = 2pi / w
        n = 400
        h = T / n
        U, t = 0.0, 0.0
        for _ in 1:(n * ceil(Int, 40 * m / Dp / T + 2))
            k1 = f(t, U); k2 = f(t + h / 2, U + h * k1 / 2)
            k3 = f(t + h / 2, U + h * k2 / 2); k4 = f(t + h, U + h * k3)
            U += h * (k1 + 2k2 + 2k3 + k4) / 6; t += h
        end
        @test U ≈ real(U1 * exp(im * w * t)) atol = 1e-6 * abs(U1)
    end
    # Limits: quasi-static, and inertia dominated.
    @test surge_U1(F, 0.0, 0.0, 1e-9, m, Dp) ≈ F / Dp rtol = 1e-6
    @test abs(surge_U1(F, 0.0, 0.0, 1e9, m, Dp)) * 1e9 * m ≈ F rtol = 1e-6
    # The pitch force enters with the opposite sign to the applied load.
    @test surge_U1(F, 0.0, F, 3.0, m, Dp) == 0
end

@testset "Moving raft: self-propelled speed" begin
    FT0 = 3e-5
    G(U, s) = s * FT0 - blasius_D(U; _fl...)
    Ustar = (FT0 / (0.664 * _fl.rho * _fl.d * sqrt(_fl.nu * _fl.L)))^(2 / 3)
    U = speed_root(U -> G(U, 1), 0.0, 1.0)
    @test U ≈ Ustar rtol = 1e-9
    # Reversing the drive reverses the speed.
    @test speed_root(U -> G(U, -1), -1.0, 0.0) ≈ -Ustar rtol = 1e-9
    # An unstable crossing (G increasing) is refused.
    @test_throws ErrorException speed_root(U -> -G(U, 1), 0.0, 1.0)
end

@testset "Moving raft: dimensional invariance" begin
    # Rescale length by a, time by b, mass by c; forces scale as c a / b^2.
    a, b, c = 3.0, 0.7, 5.0
    U = 0.01
    D1 = blasius_D(U; _fl...)
    D2 = blasius_D(U * a / b; rho = _fl.rho * c / a^3, nu = _fl.nu * a^2 / b, d = _fl.d * a, L = _fl.L * a)
    @test D2 ≈ D1 * c * a / b^2 rtol = 1e-12
end
