using Test
using Surferbot
using QuadGK: quadgk

# Test battery for the moving-raft solver (see docs/moving_raft/design.md).
# Every entry is @test_broken until the solver exists: an undefined name counts as broken, and
# an entry that starts to pass errors, which forces the placeholder to be replaced by a real test.

# Solver-level battery. CI-sized grids: the horizontal resolution (about 8 nodes per wavelength
# at n = 81) controls the error of thrust-like quadratic quantities, so n = 81 is the floor
# where thrust is quoted to 1%; field quantities converge faster.
using LinearAlgebra: norm
using Statistics: mean, std
unwrap_phase(a) = (b = copy(a); for i in 2:length(b); b[i] -= 2pi * round((b[i] - b[i - 1]) / 2pi); end; b)

const _OM = 2pi * 20
_P(; kw...) = Surferbot.MovingRaftParams(; n = 81, Nz = 24, H = 0.02, ell = 2.0, omega = _OM,
    motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = 0.01), nu = 1e-6, N = :self_propelled, kw...)

@testset "Moving raft battery" begin
    @testset "null: no loads gives zero response" begin
        p = _P(motor = Surferbot.PointMotor(Fn = 0.0im, xi_m = 0.0))
        h = Surferbot.solve_harmonic(p)
        @test maximum(abs, h.eta) == 0
        @test h.F_T == 0
        @test_throws ErrorException Surferbot.solve_steady(_P(U = 0.5))     # |U| above sqrt(g H) = 0.443: outside the steady closures
    end

    @testset "tethered limit: U -> 0 reproduces flexible_solver" begin
        p = Surferbot.MovingRaftParams(n = 41, Nz = 30, H = 0.02, ell = 3.0, omega = _OM, N = :tethered, nu = 1e-6, z_growth = 1.0,
            motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = 0.01))
        r = Surferbot.solve_harmonic(p)
        v = Surferbot.flexible_solver(Surferbot.FlexibleParams(omega = _OM, nu = 1e-6, motor_position = 0.01,
            motor_force = 1e-3, forcing_width = 0.01, domain_depth = 0.02, L_domain = 0.3, n = 41, Nz = 30, ooa = 4,
            align_raft_edges = true, grid = :legacy))
        ev = v.eta[Bool.(v.metadata.args.x_contact)]
        @test norm(r.eta[r.raft] - ev) / norm(ev) < 1e-3           # measured 3.2e-4
        # v1 thrust omits the motor load, i.e. it is the pressure-only force of a lab-vertical motor
        @test abs(r.F_T_pressure - v.thrust) / abs(v.thrust) < 0.03  # measured 1.3%
    end

    @testset "Doppler consistency of free waves" begin
        for U in (0.0, 0.02, -0.02)
            h = Surferbot.solve_harmonic(_P(U = U, n = 41))
            k_R, k_L = real(h.kR[1]), real(h.kL[1])
            g, sg, rho = 9.81, 72.2e-3, 1000.0
            Om2(k) = (g * abs(k) + sg / rho * abs(k)^3) * tanh(abs(k) * 0.02)
            # phase exp(i(w t + k xi)): the Doppler-shifted frequency is w - U k
            @test (_OM - U * k_R)^2 ≈ Om2(k_R) rtol = 1e-2
            @test (_OM - U * k_L)^2 ≈ Om2(k_L) rtol = 1e-2
            @test k_R < 0 < k_L
        end
        hp = Surferbot.solve_harmonic(_P(U = 0.02, n = 41))
        h0 = Surferbot.solve_harmonic(_P(U = 0.0, n = 41))
        @test abs(real(hp.kR[1])) > abs(real(h0.kR[1])) > 0        # shorter waves ahead of the raft
        @test abs(real(hp.kL[1])) < abs(real(h0.kL[1]))            # longer waves behind it
    end

    @testset "mirror covariance and symmetric raft at U = 0" begin
        hp = Surferbot.solve_harmonic(_P(U = 0.02))
        hm = Surferbot.solve_harmonic(_P(U = -0.02, motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = -0.01)))
        # the contact-corner correction uses S = Re(zeta log zeta)/pi, whose mirror image differs from -S by the linear function z;
        # the vertical stencils on the graded grid are not exact for z, so mirror covariance holds to the truncation error (measured 7e-7)
        @test abs(hp.F_T + hm.F_T) < 1e-5 * abs(hp.F_T)
        @test norm(hp.eta[hp.raft] - reverse(hm.eta[hm.raft])) < 1e-5 * norm(hp.eta[hp.raft])
        hc = Surferbot.solve_harmonic(_P(U = 0.0, motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = 0.0)))
        @test abs(hc.F_T) < 1e-6 * abs(hp.F_T)                    # centred normal load: no net thrust
    end

    @testset "energy balance: motor power = beam loss + radiated flux" begin
        # P_motor - P_beam - U F_T_pressure = J_R - J_L; U = 0 error is the Nz, n resolution error (measured 7% -> 1.5%).
        errs = Float64[]
        for (n, Nz) in ((41, 24), (81, 60))
            p = _P(n = n, Nz = Nz, Cv = 1e-4, nu = 1e-9)
            h = Surferbot.solve_harmonic(p; keep_system = true)
            pb = Surferbot.power_balance(h, p; offset = 4)
            push!(errs, abs((pb.J_R - pb.J_L) / (pb.P_motor - pb.P_beam) - 1))
            @test pb.J_R > 0 > pb.J_L                               # radiation leaves on both sides
        end
        @test errs[1] < 0.09 && errs[2] < 0.03 && errs[2] < errs[1]
        for U in (0.02, -0.02, 0.069, -0.069)                        # up to 0.3 c_min
            p = _P(U = U, n = 81, Nz = 60, Cv = 1e-4, nu = 1e-9)
            h = Surferbot.solve_harmonic(p; keep_system = true)
            pb = Surferbot.power_balance(h, p; offset = 4)
            # The fluid receives the motor power minus the beam loss, minus U times the pressure force on
            # the raft (the contact patch slides at U): P_motor - P_beam - U F_T_pressure = J_R - J_L.
            @test (pb.J_R - pb.J_L) / (pb.P_motor - pb.P_beam - U * h.F_T_pressure) ≈ 1 rtol = 0.04
        end
    end

    @testset "minimum phase speed c_min" begin
        for H in (0.005, 0.01, 0.02, 0.05, 0.1)
            ks = 10 .^ range(0, 4; length = 200001)
            brute = minimum(sqrt.((9.81 ./ ks .+ 72.2e-3 / 1000 .* ks) .* tanh.(ks .* H)))
            nd = Surferbot.nondim(Surferbot.MovingRaftParams(H = H, omega = _OM, L = 0.05))
            @test Surferbot._cmin(nd.g, nd.sigma, nd.H) * _OM * 0.05 ≈ brute rtol = 1e-6
        end
        # deep-water limit: the classical 23.1 cm/s
        @test Surferbot._cmin(9.81 / (_OM^2 * 0.05), 72.2e-3 / (1000 * _OM^2 * 0.05^3), 50.0) * _OM * 0.05 ≈ 0.2307 rtol = 1e-3
    end

    @testset "nu -> 0: radiated flux converges, bulk dissipation accounts for the deficit" begin
        function ratios(nu)
            p = _P(U = 0.02, n = 61, Nz = 30, Cv = 1e-4, nu = nu)
            h = Surferbot.solve_harmonic(p; keep_system = true)
            pb = Surferbot.power_balance(h, p; offset = 4)
            P = pb.P_motor - pb.P_beam - 0.02 * h.F_T_pressure
            ((pb.J_R - pb.J_L) / P, (pb.J_R - pb.J_L + pb.P_visc) / P)
        end
        (j5, t5), (j7, t7), (j9, t9) = ratios(1e-5), ratios(1e-7), ratios(1e-9)
        @test abs(j7 - j9) < 5e-3                                   # measured 1.4e-3
        @test 0.05 < j7 - j5 < 0.2                                  # flux deficit grows with nu (measured 0.12)
        @test abs(t5 - t9) < 0.04 && abs(t7 - t9) < 5e-3            # flux plus bulk dissipation: measured 2.2% at nu = 1e-5
    end

    @testset "far-field viscous decay" begin
        h = Surferbot.solve_harmonic(_P(ell = 4.0, n = 61, Nz = 24, nu = 1e-5))
        js = (last(h.raft) + 10):(last(h.raft) + 60)
        slope = (log(abs(h.eta[js[end]])) - log(abs(h.eta[js[1]]))) / (h.xi[js[end]] - h.xi[js[1]])
        @test slope ≈ -imag(h.kR[1]) rtol = 0.1                    # measured 4.7%
    end

    @testset "thrust identity against the momentum-flux integral" begin
        for U in (0.0, 0.02)
            h = Surferbot.solve_harmonic(_P(U = U))
            @test h.F_T ≈ h.F_T_direct rtol = 3e-3                  # measured 6e-4 to 1.2e-3
        end
    end

    @testset "internal motor: lab-vertical load cancels the tangential reaction" begin
        mk(v) = _P(motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = 0.01, vertical = v))
        h, hf = Surferbot.solve_harmonic(mk(true)), Surferbot.solve_harmonic(mk(false))
        @test abs(h.F_t2) > 0.5 * abs(h.F_T)                        # the reaction is not negligible ...
        @test h.F_T ≈ h.F_T_pressure rtol = 3e-3                    # ... and it cancels the load term exactly
        @test hf.F_t2 == 0
        @test abs(hf.F_T - hf.F_T_pressure) > 1e-2 * abs(hf.F_T_pressure)   # a body-normal load does not
        @test h.F_T_pressure ≈ hf.F_T_pressure rtol = 1e-12        # same fluid problem
    end

    @testset "rigid-raft limit (EI -> infinity)" begin
        h = Surferbot.solve_harmonic(_P(EI = 1e3 * 3.0e9 * 3e-2 * 9e-4^3 / 12))
        e, x = h.eta[h.raft], h.xi[h.raft]
        A = [ones(length(x)) x]
        @test norm(e - A * (A \ e)) < 1e-4 * norm(e)               # heave and pitch only (measured 2e-6)
    end

    @testset "hydrostatic limit (omega -> 0)" begin
        h = Surferbot.solve_harmonic(_P(omega = 2pi * 0.02, EI = 1e3 * 3.0e9 * 3e-2 * 9e-4^3 / 12,
            motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = 0.0)))
        ratio = mean(h.eta[h.raft]) / (1e-3 / (1000 * 9.81 * 0.03 * 0.05))   # F / (rho g d L), downward load
        @test -1.05 < real(ratio) < -0.85                          # meniscus stiffens it (measured -0.90)
        @test abs(imag(ratio)) < 0.02
    end

    @testset "far-field wavenumber matches the viscous-corrected root" begin
        h = Surferbot.solve_harmonic(_P(ell = 4.0))
        i0 = last(h.raft)
        ks = [angle(h.eta[j + 1] / h.eta[j]) / (h.xi[j + 1] - h.xi[j]) for j in (i0 + 8):(i0 + 30)]
        @test mean(ks) ≈ real(h.kR[1]) rtol = 0.03                 # measured 0.8%
    end

    @testset "independence of the truncation ell" begin
        ha, hb = Surferbot.solve_harmonic(_P(ell = 1.5)), Surferbot.solve_harmonic(_P(ell = 4.0))
        @test norm(ha.eta[ha.raft] - hb.eta[hb.raft]) < 1e-3 * norm(hb.eta[hb.raft])   # measured 2e-4
        @test ha.F_T ≈ hb.F_T rtol = 1e-2                                               # measured 0.2%
    end

    @testset "absorbing layers reproduce the outgoing-wave closure" begin
        a = Surferbot.solve_harmonic(_P(U = 0.02, ell = 2.0))
        b = Surferbot.solve_harmonic(_P(U = 0.02, ell = 4.0, sponge = 3.0, sponge_start = 0.4))
        @test norm(a.eta[a.raft] - b.eta[b.raft]) < 2e-3 * norm(a.eta[a.raft])   # measured 2e-4
        @test b.F_T ≈ a.F_T rtol = 5e-3                                           # measured 0.17%
    end

    @testset "scaling: linear response, quadratic mean thrust" begin
        h1 = Surferbot.solve_harmonic(_P(U = 0.01))
        h2 = Surferbot.solve_harmonic(_P(U = 0.01, motor = Surferbot.PointMotor(Fn = 2e-3 + 0im, xi_m = 0.01)))
        @test norm(h2.eta - 2h1.eta) < 1e-9 * norm(h2.eta)
        @test h2.F_T ≈ 4h1.F_T rtol = 1e-9
    end

    @testset "motor orbit limits and rotation reversal" begin
        orb(st) = Surferbot.Orbit(m_p = 1e-3, xi_m = 0.0, s_n = 2e-3 + 0im, s_t = st)
        ho = Surferbot.solve_harmonic(_P(motor = orb(1e-3im)))
        hr = Surferbot.solve_harmonic(_P(motor = orb(-1e-3im)))
        h0 = Surferbot.solve_harmonic(_P(motor = orb(0.0im)))
        @test ho.F_T ≈ -hr.F_T rtol = 1e-8                          # reversing the rotation reverses the thrust
        @test abs(h0.F_T) < 1e-6 * abs(ho.F_T)                      # purely normal centred orbit: no thrust
        pm = _P(motor = Surferbot.PointMotor(Fn = -1e-3 * _OM^2 * 2e-3 + 0im, xi_m = 0.0, m_p = 1e-3))
        hp = Surferbot.solve_harmonic(pm)
        @test norm(h0.eta - hp.eta) < 1e-10 * norm(hp.eta)           # s_t = 0 equals a normal point load
    end

    @testset "steady problem" begin
        s0 = Surferbot.solve_steady(_P(U = 0.0, lambda = 0.052))
        s1 = Surferbot.solve_steady(_P(U = 0.02, lambda = 0.052))
        weight = 0.052 * 0.05 * 9.81
        @test abs(s0.vertical_residual) < 1e-5 * weight             # measured 1.4e-7
        @test abs(s1.vertical_residual) < 2e-3 * weight             # measured 5e-4 (finite-difference error)
        @test all(abs.(s1.eta[[1, end]]) .< 1e-4)                      # draught decays away from the raft
    end

    @testset "steady drag vanishes with viscosity (d'Alembert below c_min)" begin
        f(nu) = (s = Surferbot.solve_steady(_P(U = 0.02, nu = nu, n = 61, Nz = 24, lambda = 0.052,
                    motor = Surferbot.PointMotor(Fn = 0.0im))); s.F_s + s.W)
        f6, f7 = f(1e-6), f(1e-7)
        @test f6 < 0 && f7 < 0                                      # a drag
        @test f6 / f7 ≈ 10 rtol = 0.03                              # proportional to nu (measured 9.997)
        @test abs(f6) < 1e-4 * 0.052 * 0.05 * 9.81                  # and tiny against the weight
    end

    @testset "static equilibrium: no net horizontal force, fourth-order convergence" begin
        f(n) = (s = Surferbot.solve_steady(_P(U = 0.0, n = n, Nz = 12, lambda = 0.052,
                    motor = Surferbot.Orbit(m_p = 1e-3, xi_m = 0.01, s_n = 2e-3 + 0im, s_t = 1e-3im)));
                (abs(s.F_s + s.W), abs(s.W)))
        (e1, w1), (e2, _) = f(41), f(81)
        @test e1 < 2e-2 * w1                                        # measured 1e-2
        @test e2 < 0.2 * e1                                         # measured 0.08
    end

    @testset "convergence in n at U != 0" begin
        r(n) = (h = Surferbot.solve_harmonic(_P(U = 0.02, n = n, Nz = 12, ell = 1.2));
                (abs(h.eta[(first(h.raft) + last(h.raft)) ÷ 2]), h.F_T, maximum(abs, h.eta[1:(length(h.eta) ÷ 6)])))
        a, b, c = r(61), r(101), r(141)
        @test a[1] ≈ c[1] rtol = 5e-3
        @test a[2] ≈ c[2] rtol = 4e-2                               # measured 3.1% (the thrust converges slowly in n)
        @test b[2] ≈ c[2] rtol = 1.5e-2                             # measured 0.8%
        @test c[3] < 5 * c[1]                                       # no grid-scale field behind the raft
    end

    @testset "mean-balance driver" begin
        mk(; kw...) = _P(; n = 41, Nz = 20, lambda = 0.052, motor = Surferbot.PointMotor(Fn = 0.0im), kw...)
        r = Surferbot.moving_raft_solve(mk(); U = 0.01)
        @test r.balance ≈ r.steady.F_s + r.W + r.harmonic.F_T - r.D_mean
        @test isfinite(r.D_mean) && r.D_mean > 0
        rd = Surferbot.moving_raft_solve(mk(regime = :driven, Fa = 1e-4))
        @test 0.07 < rd.U < 0.08                                    # balance changes sign near 0.0765
        # self-propelled root: the orbit pushes the raft toward -x (negative harmonic thrust)
        po = mk(motor = Surferbot.Orbit(m_p = 1e-3, xi_m = 0.01, s_n = 2e-3 + 0im, s_t = 1e-3im))
        b0 = Surferbot.moving_raft_solve(po; U = 0.0)
        rs = Surferbot.moving_raft_solve(po; tol = 0.02)
        @test -0.23 < rs.U < 0                                      # below c_min = 0.23 m/s
        @test abs(rs.balance) < 0.1 * abs(b0.balance)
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

@testset "Moving raft: dimensional invariance of the solver" begin
    # Rescale length by a, time by b, mass by c: g -> g a/b^2, sigma -> sigma c/b^2, rho -> rho c/a^3,
    # nu -> nu a^2/b, lambda -> lambda c/a, EI -> EI c a^3/b^2, Cv -> Cv c a^3/b, force -> c a/b^2.
    a, b, c = 3.0, 0.7, 5.0
    base = Surferbot.MovingRaftParams(n = 41, Nz = 20, H = 0.02, ell = 2.0, omega = _OM, U = 0.02, nu = 1e-6,
        Cv = 1e-4, motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = 0.01, width = 0.01))
    sc = Surferbot.MovingRaftParams(n = 41, Nz = 20, H = 0.02 * a, ell = 2.0, omega = _OM / b, U = 0.02 * a / b,
        nu = 1e-6 * a^2 / b, Cv = 1e-4 * c * a^3 / b, rho = 1000.0 * c / a^3, g = 9.81 * a / b^2,
        sigma = 72.2e-3 * c / b^2, L = 0.05 * a, d = 0.03 * a, lambda = 0.052 * c / a,
        EI = base.EI * c * a^3 / b^2,
        motor = Surferbot.PointMotor(Fn = (1e-3 + 0im) * c * a / b^2, xi_m = 0.01 * a, width = 0.01 * a))
    h1, h2 = Surferbot.solve_harmonic(base), Surferbot.solve_harmonic(sc)
    @test norm(h2.eta - a .* h1.eta) < 1e-9 * a * norm(h1.eta)
    @test h2.F_T ≈ h1.F_T * c * a / b^2 rtol = 1e-9
end

@testset "Moving raft: thrust extrapolation" begin
    # the thrust still converges at first order in n, with a smaller constant after the corner correction; Richardson pairs (61,121) and (81,161) must agree
    mk(n) = _P(U = 0.3 * 0.2307, n = n, Nz = 16, Cv = 1e-4)
    f1 = Surferbot.extrapolated_thrust(mk(61))
    f2 = Surferbot.extrapolated_thrust(mk(81))
    @test f1[1] ≈ f2[1] rtol = 3e-2
    @test abs(f1[1] - f1[3]) > 0.005 * abs(f1[1])   # the extrapolation is a real correction, not a no-op (1.6% with the corner correction, 4% without)
    @test f1[1] * f1[3] > 0 && abs(f1[1]) > abs(f1[3]) > abs(f1[2])   # monotone sequence at this speed
end

@testset "Moving raft: steady wave pattern above c_min (case ii)" begin
    # |U| between c_min = 0.2307 and sqrt(g H) = 0.443: capillary pair upstream, gravity pair downstream
    U = 0.26
    mk(ell) = _P(U = U, n = 81, Nz = 24, ell = ell, lambda = 0.052, Cv = 1e-4)
    L = 0.05
    roots = Surferbot._real_roots(U / (_OM * L), 9.81 / (_OM^2 * L), 0.072e-3 / (_OM^2 * L^3), 0.02 / L; w = 0.0)
    kc = maximum(abs(k) for (k, _) in roots) / L
    kg = minimum(abs(k) for (k, _) in roots) / L
    function fit(x, e, k, lo, hi)
        m = (x .>= lo) .& (x .<= hi)
        X = hcat(cos.(k .* x[m]), sin.(k .* x[m]), ones(sum(m)))
        c = X \ e[m]
        return hypot(c[1], c[2]), norm(X * c - e[m]) / norm(e[m] .- sum(e[m]) / sum(m))
    end
    res = map((3.0, 5.0)) do ell
        s = Surferbot.solve_steady(mk(ell); keep_system = true)
        x, e = s.xi, s.eta
        iL, iR = first(s.raft), last(s.raft)
        up = fit(x, e, kc, x[iR] + 0.3L, x[iR] + 1.0L)       # upstream: capillary wave
        dn = fit(x, e, kg, x[iL] - 1.5L, x[iL] - 0.3L)       # downstream: gravity wave
        (s, up, dn)
    end
    (s3, up3, dn3), (s5, up5, dn5) = res
    @test dn3[2] < 0.15 && dn5[2] < 0.15         # the downstream elevation is a single gravity wave of wavenumber k_g
    @test up3[2] < 0.35 && up5[2] < 0.35         # upstream: capillary wave (damped by viscosity, hence the looser fit)
    @test dn3[1] ≈ dn5[1] rtol = 5e-2            # independent of the domain length
    @test up3[1] ≈ up5[1] rtol = 5e-2
    @test s3.R_wave > 0
    @test s3.F_s + s3.W ≈ -s3.R_wave rtol = 1e-9                     # the steady force is the wave resistance
    @test s3.R_wave ≈ s5.R_wave rtol = 8e-2                          # independent of the domain length
    s101 = Surferbot.solve_steady(_P(U = U, n = 101, Nz = 28, ell = 3.0, lambda = 0.052, Cv = 1e-4))
    @test s101.R_wave ≈ s3.R_wave rtol = 0.15                        # moves slowly with n (pressure integral: 2x)
    @test 5e-4 < s3.R_wave < 1.5e-2                                   # order of magnitude of the wave power
    # no waves below c_min: the same configuration at U = 0.02 has no pattern (resistance proportional to nu)
    s_lo = Surferbot.solve_steady(mk(3.0) |> p -> Surferbot.MovingRaftParams(; (k => getfield(p, k) for k in fieldnames(typeof(p)))..., U = 0.02))
    @test s_lo.R_wave == 0
    @test abs(s_lo.F_s + s_lo.W) < 0.05 * s3.R_wave
    # two independent routes to the wave resistance agree: the pressure integral on the raft (contact-line
    # sensitive) and the radiated wave power (far field); measured ratio 1.01 at n = 121, 1.04 at n = 161
    s121 = Surferbot.solve_steady(_P(U = U, n = 121, Nz = 24, ell = 3.0, lambda = 0.052, Cv = 1e-4))
    @test -(s121.F_s_pressure + s121.W) ≈ s121.R_wave rtol = 6e-2

    # independent check of the closure: absorbing layers on the surface rows instead of the product condition
    # (the layers leave the near field, the wave amplitudes and the resistance unchanged)
    pa = mk(5.0)
    pb = Surferbot.MovingRaftParams(; (k => getfield(pa, k) for k in fieldnames(typeof(pa)))..., sponge = 40.0, sponge_start = 0.5)
    sa = Surferbot.solve_steady(pa); sb = Surferbot.solve_steady(pb)
    mid = (first(sa.raft) + last(sa.raft)) ÷ 2
    @test sb.eta[mid] ≈ sa.eta[mid] rtol = 3e-2
    @test sb.R_wave ≈ sa.R_wave rtol = 6e-2
end

@testset "Moving raft: coverage additions" begin
    # friction product-integration weights integrate b exactly
    xs = collect(range(-_fl.L / 2, _fl.L / 2; length = 81))
    for U in (0.01, -0.02)
        @test sum(Surferbot._friction_weights(xs, U; rho = _fl.rho, nu = _fl.nu, d = _fl.d, L = _fl.L, alpha = 1.0)) ≈
              blasius_D(U; _fl...) rtol = 1e-9
    end

    # static equilibrium: heave of a stiff raft carrying its own weight (hydrostatic plus capillary restoring
    # force, effective length L + 2 l_c)
    ps = _P(U = 0.0, n = 41, Nz = 8, lambda = 0.052, EI = 1e3 * _P().EI,
            motor = Surferbot.PointMotor(Fn = 0.0im, xi_m = 0.0))
    st = Surferbot.solve_steady(ps)
    lc = sqrt(ps.sigma / (ps.rho * ps.g))
    heave = -ps.lambda * ps.L / (ps.rho * ps.d * (ps.L + 2lc))
    @test st.eta[first(st.raft) + (length(st.raft) - 1) ÷ 2] ≈ heave rtol = 3e-3

    # continuity of the harmonic solution as U -> 0 (the U = 0 and U != 0 paths differ)
    h0 = Surferbot.solve_harmonic(_P(U = 0.0, n = 61, Nz = 16, Cv = 1e-4))
    h1 = Surferbot.solve_harmonic(_P(U = 1e-5, n = 61, Nz = 16, Cv = 1e-4))
    @test norm(h1.eta[h1.raft] - h0.eta[h0.raft]) / norm(h0.eta[h0.raft]) < 6e-3   # measured 4.7e-3: the two paths differ at O(h) (contact-slope stencil, corner correction)
    @test h1.F_T ≈ h0.F_T rtol = 1e-2

    # mirror covariance of the steady problem (uniform raft, no point mass)
    mk(U) = _P(U = U, n = 61, Nz = 16, lambda = 0.052, motor = Surferbot.PointMotor(Fn = 0.0im, xi_m = 0.0))
    sp, sm = Surferbot.solve_steady(mk(0.02)), Surferbot.solve_steady(mk(-0.02))
    @test norm(sp.eta - reverse(sm.eta)) / norm(sp.eta) < 1e-6

    # A4: the rho g part of the underside pressure gives the horizontal force (1/4) rho g d [|eta|^2] between the ends
    hh = Surferbot.solve_harmonic(_P(U = 0.0, n = 61, Nz = 16))
    pp = _P(U = 0.0, n = 61, Nz = 16)
    xr = hh.xi[hh.raft]; er = hh.eta[hh.raft]
    e1 = Surferbot.getNonCompactFDmatrix(length(xr), xr[2] - xr[1], 1, 4) * er
    wr = fill(xr[2] - xr[1], length(xr)); wr[[1, end]] ./= 2
    F_quad = 0.5 * pp.rho * pp.g * pp.d * sum(wr .* real.(er .* conj.(e1)))
    @test F_quad ≈ 0.25 * pp.rho * pp.g * pp.d * (abs2(er[end]) - abs2(er[1])) rtol = 1e-3

    # A4/A5: a vertical load balance, int (p d - lambda g) = -sigma d (s_R - s_L), holds for the steady raft
    for U in (0.0, 0.02, -0.02)
        sv = Surferbot.solve_steady(_P(U = U, n = 61, Nz = 16, lambda = 0.052))
        @test abs(sv.vertical_residual) < 1e-2 * 0.052 * 9.81 * 0.05
    end

    # A5: an applied couple chi (motor couple C) enters the power balance of the energy flux
    pc = _P(U = 0.0, n = 61, Nz = 40, Cv = 1e-4,
            motor = Surferbot.PointMotor(Fn = 0.0im, C = 2e-5 + 0im, xi_m = 0.01))
    hc = Surferbot.solve_harmonic(pc; keep_system = true)
    bc = Surferbot.power_balance(hc, pc; offset = 4)
    @test bc.P_motor > 0
    @test (bc.J_R - bc.J_L + bc.P_visc) / (bc.P_motor - bc.P_beam) ≈ 1 rtol = 6e-2

    # A1/A9: the computed field carries the Doppler-shifted outgoing waves (phase gradient of eta on both
    # sides equals the real part of the outgoing root) and the energy flux leaves the raft on both sides
    for U in (0.02, -0.02, 0.069)
        pd = _P(U = U, n = 81, Nz = 24, ell = 2.0, Cv = 1e-4)
        hd = Surferbot.solve_harmonic(pd; keep_system = true)
        L = pd.L
        x = hd.xi
        iR, iL = last(hd.raft), first(hd.raft)
        kphase(lo, hi) = (m = findall(xx -> lo <= xx <= hi, x);
                          mean(diff(unwrap_phase(angle.(hd.eta[m]))) ./ diff(x[m])))
        kR = real(hd.kR[1]); kL = real(hd.kL[1])
        @test kphase(x[iR] + 0.4L, x[iR] + 1.2L) ≈ kR rtol = 5e-2
        @test kphase(x[iL] - 1.2L, x[iL] - 0.4L) ≈ kL rtol = 5e-2
        bd = Surferbot.power_balance(hd, pd; offset = 4)
        @test bd.J_R > 0 > bd.J_L
    end

    # A2/A4/A5 all terms: damped (Cv), non-uniform mass and stiffness, internal orbit with a tangential offset;
    # the thrust identity (end terms and sources) equals the direct integral of the pressure times the slope
    n0 = 81
    ramp(a) = collect(a .* (1 .+ 0.2 .* range(-1, 1; length = n0)))
    po = Surferbot.MovingRaftParams(; n = n0, Nz = 16, H = 0.02, ell = 2.0, omega = _OM, nu = 1e-6, N = :self_propelled,
        U = 0.02, Cv = 1e-4, lambda = ramp(0.052), EI = ramp(_P().EI),
        motor = Surferbot.Orbit(m_p = 1e-4, xi_m = 0.01, s_t = 2e-4, s_n = 3e-4, width = 0.01))
    ho = Surferbot.solve_harmonic(po)
    @test ho.F_T ≈ ho.F_T_direct rtol = 5e-3

    # A3: the steady slope jump at the contact lines is small, so that N = sigma d cos(theta_o - theta) = sigma d
    # to O(jump^2 / 2). The steady problem is linear in the weight, so the jump is proportional to lambda; at
    # lambda = 0.005 kg/m the correction jump^2/2 is below 1.5e-3, and at the 0.052 kg/m of the other tests it is
    # about 0.14, i.e. A3 holds only for lighter rafts or with the nonlinear steady problem.
    function jump(lam)
        ss = Surferbot.solve_steady(_P(U = 0.02, n = 121, Nz = 16, lambda = lam, motor = Surferbot.PointMotor(Fn = 0.0im, xi_m = 0.0)))
        xs_, ra = ss.xi, ss.raft
        i = last(ra)
        (ss.eta[i + 1] - ss.eta[i]) / (xs_[i + 1] - xs_[i]) - (ss.eta[i] - ss.eta[i - 1]) / (xs_[i] - xs_[i - 1])
    end
    j1, j2 = jump(0.005), jump(0.01)
    @test j2 / j1 ≈ 2 rtol = 1e-2
    @test j1^2 / 2 < 1.5e-3

    # A8/A10: the surge oscillation is small against the mean speed, |U1| << |U0| (quasi-steady friction law and
    # constant mean speed), measured ratio 7e-4
    pu = _P(U = 0.02, n = 61, Nz = 16, Cv = 1e-4, lambda = 0.052, regime = :driven, Fa = 1e-4)
    bu = Surferbot.evaluate_balance(pu)
    @test abs(bu.U1) < 1e-2 * abs(pu.U)

    # A6: the contact lines transmit no couple: the bending moment vanishes at both ends of the raft, in the
    # harmonic and in the steady problem
    hm = Surferbot.solve_harmonic(_P(U = 0.02, n = 61, Nz = 16, Cv = 1e-4))
    @test abs(hm.M[1]) < 1e-9 * maximum(abs, hm.M) && abs(hm.M[end]) < 1e-9 * maximum(abs, hm.M)
    sm_ = Surferbot.solve_steady(_P(U = 0.02, n = 61, Nz = 16, lambda = 0.052))
    @test abs(sm_.M[1]) < 1e-9 * maximum(abs, sm_.M) && abs(sm_.M[end]) < 1e-9 * maximum(abs, sm_.M)

    # A6: the steady contact angles are mirror images at U = 0, and of the size of the slope jump at U != 0
    ps0 = _P(U = 0.0, n = 61, Nz = 16, lambda = 0.01, motor = Surferbot.PointMotor(Fn = 0.0im, xi_m = 0.0))
    a0 = Surferbot.contact_angles(Surferbot.solve_steady(ps0), ps0)
    @test a0[1] ≈ a0[2] rtol = 1e-6
    ps1 = _P(U = 0.02, n = 121, Nz = 16, lambda = 0.01, motor = Surferbot.PointMotor(Fn = 0.0im, xi_m = 0.0))
    a1 = Surferbot.contact_angles(Surferbot.solve_steady(ps1), ps1)
    @test 0.05 < abs(a1[2]) < 0.2          # about atan(0.10): the measured slope jump at lambda = 0.01 kg/m

    # the mean-balance driver can report the extrapolated thrust: the balance changes by the thrust correction only
    pe = _P(U = 0.02, n = 61, Nz = 16, Cv = 1e-4, lambda = 0.052)
    b0, b1 = Surferbot.evaluate_balance(pe), Surferbot.evaluate_balance(pe; extrapolate = true)
    @test b1.F_T - b0.F_T ≈ Surferbot.extrapolated_thrust(pe)[1] - Surferbot.solve_harmonic(pe).F_T rtol = 1e-9
    @test b1.balance - b0.balance ≈ b1.F_T - b0.F_T rtol = 1e-9

    # A4: the force on the raft equals the difference of the far-field momentum flux (U = 0); it needs no mean
    # elevation because the Bernoulli constant cancels between the planes. Measured 0.75% at n = 81, 0.3% at 121.
    pm = _P(U = 0.0, n = 81, Nz = 40, ell = 3.0, nu = 1e-9, Cv = 1e-4)
    hm_ = Surferbot.solve_harmonic(pm; keep_system = true)
    Fa = Surferbot.momentum_flux_thrust(hm_, pm; offset = 16)
    Fb = Surferbot.momentum_flux_thrust(hm_, pm; offset = 40)
    @test Fa ≈ hm_.F_T_pressure rtol = 2e-2
    @test Fa ≈ Fb rtol = 1e-3                         # independent of the position of the planes
end

@testset "Moving raft: mean second-order tilt (A12)" begin
    om = _OM
    mk(; xm = 0.01, Fn = 1e-3 + 0im, H = 0.004) =
        _P(U = 0.0, n = 81, Nz = 40, H = H, ell = 3.0, nu = 1e-9, Cv = 1e-4,
           motor = PointMotor(Fn = Fn, xi_m = xm))
    mt(p) = Surferbot.mean_tilt(p; h = Surferbot.solve_harmonic(p; keep_system = true))
    m1 = mt(mk())
    # far field: g eta_2 = -Q is the generalised Longuet-Higgins set-down, -omega^2 a^2 / (4 g sinh^2 kH)
    p1 = mk(); h1 = Surferbot.solve_harmonic(p1; keep_system = true)
    ix = last(m1.raft) + 100      # the free-surface row is g eta2 - (sigma/rho) eta2'' = -Q: the local set-down holds where Q varies slowly on the capillary length
    k = abs(real(h1.kR[1])); a = abs(h1.eta[ix])
    # the raft-frame mean adds the Doppler product of the surge velocity to the set-down 
    @test m1.eta2[ix] ≈ -om^2 * a^2 / (4 * p1.g * sinh(k * 0.004)^2) rtol = 3e-2
    @test m1.eta2[ix] * p1.g ≈ -m1.Q[ix] rtol = 3e-2   # local relation in the smooth far field (it fails within about 60 nodes of the raft, where Q has structure on the capillary length)
    # a symmetric (centred) drive produces no mean tilt; mirroring the drive mirrors the tilt
    m0 = mt(mk(xm = 0.0))
    @test abs(m0.W2) < 1e-6 * abs(m1.W2)
    mm = mt(mk(xm = -0.01))
    @test mm.W2 ≈ -m1.W2 rtol = 1e-3
    # second order in the amplitude
    m2 = mt(mk(Fn = 2e-3 + 0im))
    @test m2.W2 ≈ 4 * m1.W2 rtol = 1e-6
    # size relative to the thrust it corrects
    @test 0 < abs(m1.W2) < 0.5 * abs(Surferbot.solve_harmonic(mk()).F_T)

    # U != 0 (below c_min): mean flow and Doppler terms enter through the steady operator
    mku(U, xm) = Surferbot.mean_tilt(_P(U = U, n = 61, Nz = 24, motor = PointMotor(Fn = 1e-3 + 0im, xi_m = xm)))
    w0 = Surferbot.mean_tilt(_P(U = 0.0, n = 61, Nz = 24)).W2
    wU = mku(0.001, 0.01).W2
    @test wU ≈ w0 rtol = 0.12                           # continuity as U -> 0 (measured 10.8%: the contact-slope stencil switches from five points at U = 0 to three at U != 0, an O(h) change of W2)
    @test mku(-0.01, -0.01).W2 ≈ -mku(0.01, 0.01).W2 rtol = 1e-6   # mirror: (U, xi_m) -> (-U, -xi_m)
    @test abs(mku(0.01, 0.0).W2) < 0.1 * abs(mku(0.01, 0.01).W2)   # a centred drive tilts the raft only through U
    # the balance picks W2 up
    pb = _P(U = 0.02, n = 61, Nz = 24)
    @test Surferbot.evaluate_balance(pb; mean_tilt = true).W - Surferbot.evaluate_balance(pb).W ≈ Surferbot.mean_tilt(pb).W2 rtol = 1e-6
end

@testset "Moving raft: contact-line corner correction" begin
    # thrust at 0.3 c_min on two grids with and without the defect correction of the singular function S
    thr(n, cr) = Surferbot.solve_harmonic(_P(U = 0.0692, n = n, Nz = 24, ell = 2.0, corner_radius = cr)).F_T
    d_off = abs(thr(61, 0.0) - thr(121, 0.0)) / abs(thr(121, 0.0))
    d_on = abs(thr(61, 0.12) - thr(121, 0.12)) / abs(thr(121, 0.12))
    @test d_on < 0.7 * d_off                       # measured 1.5% against 2.5%
    @test d_on < 0.02
    # the corrected solution stays close to the uncorrected one (the correction is a discretisation effect)
    @test thr(81, 0.12) ≈ thr(81, 0.0) rtol = 3e-2
    # graded free-surface grid (spacing a quarter of the raft spacing at the contact lines, growing by 1.25): the drift is as small as on the uniform grid with the three-point contact slope
    thr_g(n) = Surferbot.solve_harmonic(_P(U = 0.0692, n = n, Nz = 24, ell = 2.0, x_refine = 0.25)).F_T
    d_gr = abs(thr_g(61) - thr_g(121)) / abs(thr_g(121))
    @test d_gr < 0.01                                  # measured 0.53%; the three-point contact slope already gives 0.55% on the uniform grid
    @test thr_g(121) ≈ thr(121, 0.12) rtol = 5e-3       # same limit as the uniform grid
    # the correction does nothing at U = 0 (no jump of the surface datum)
    @test thr(61, 0.12) != thr(61, 0.0)
end


@testset "Moving raft: a purely horizontal oscillating force makes no waves" begin
    # a horizontal load moves a flat raft along itself: no vertical motion, so no waves and no mean thrust from the wave field;
    # the normal load of the same size does radiate
    hx = Surferbot.solve_harmonic(_P(U = 0.0, motor = Surferbot.PointMotor(Fn = 0.0im, xi_m = 0.01), Fx1 = 1e-3 + 0im))
    hn = Surferbot.solve_harmonic(_P(U = 0.0, motor = Surferbot.PointMotor(Fn = 1e-3 + 0im, xi_m = 0.01)))
    @test maximum(abs.(hx.eta)) < 1e-9 * maximum(abs.(hn.eta))
    @test abs(hx.F_T) < 1e-9 * abs(hn.F_T)
    @test maximum(abs.(hn.eta)) > 1e-6
end

@testset "Moving raft: speed root with a rotating mass" begin
    # a rotating eccentric mass makes the raft surge, which adds drag at low speed (the friction law is not monotone in U),
    # so the balance is positive at rest, may rise, and crosses zero once: the root finder must find that crossing, not U = 0
    om = 2pi * 80
    m = Surferbot.Orbit(m_p = 0.13e-3, xi_m = -0.12 * 0.05, s_n = 2.5e-3 + 0im, s_t = 2.5e-3im, width = 0.05 * 0.05)
    p = Surferbot.MovingRaftParams(; n = 41, Nz = 24, H = 0.005, ell = 2.0, omega = om, motor = m, nu = 1e-6)
    sol = Surferbot.moving_raft_solve(p)
    @test sol.U > 0.01                                    # about 4 cm/s
    @test abs(sol.balance) < 1e-2 * abs(sol.F_T)          # the mean force balance closes at the returned speed
    @test sol.balance == Surferbot.evaluate_balance(Surferbot._with_U(p, sol.U)).balance
end

@testset "Moving raft: rectified drag when the surge is as large as the speed" begin
    # |U1| is of the order of U for a rotating mass. The expansion D + D'' |U1|^2/4 has D'' ~ U^(-1/2) and collapsed the speed to 0 at c_P = 2;
    # the exact cycle average stays bounded, exceeds D(U), and matches the expansion for a small surge
    om = 2pi * 80
    m = Surferbot.Orbit(m_p = 0.13e-3, xi_m = -0.12 * 0.05, s_n = 2.5e-3 + 0im, s_t = 2.5e-3im, width = 0.05 * 0.05)
    p2 = Surferbot.MovingRaftParams(; n = 41, Nz = 24, H = 0.005, ell = 2.0, omega = om, motor = m, nu = 1e-6, c_P = 2.0)
    sol = Surferbot.moving_raft_solve(p2)
    @test sol.U > 0.005
    fr = (rho = p2.rho, nu = p2.nu, d = p2.d, L = p2.L, alpha = p2.c_P)
    @test sol.D_mean > Surferbot.blasius_D(sol.U; fr...) * 0.99           # rectification increases the drag (D'' > 0), up to the tilt term
    ps = Surferbot.MovingRaftParams(; n = 41, Nz = 24, H = 0.02, ell = 2.0, omega = 2pi * 20, nu = 1e-6, U = 0.05,
        motor = Surferbot.PointMotor(Fn = 1e-6 + 0im, xi_m = 0.0), Fx1 = 1e-4 + 0im)
    r = Surferbot.evaluate_balance(ps)
    @test r.D_mean ≈ Surferbot.blasius_D(0.05; rho = ps.rho, nu = ps.nu, d = ps.d, L = ps.L, alpha = ps.c_P) rtol = 0.05
end
