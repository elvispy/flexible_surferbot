using Test, LinearAlgebra, SpecialFunctions, Surferbot
const R3s = Surferbot.Raft3D

# points under the disc of radius a
_inner(a) = [(a * r * cos(t), a * r * sin(t)) for r in 0.05:0.1:0.95 for t in 0.2:0.4:3.0]

@testset "Raft3D mean-field sources" begin
    @testset "Bessel table against SpecialFunctions" begin
        for nmax in (1, 16, 34), x in (0.0, 1e-5, 0.09, 0.11, 1.0, 7.3, 15.9, 40.0)
            J = zeros(nmax + 1); R3s._bessel_table!(J, nmax, x)
            @test maximum(abs(J[n+1] - besselj(n, x)) for n in 0:nmax) < 1e-10
        end
    end

    p = R3s.Params(basis = :doubled)
    sz = R3s._sizes(p); B = R3s.pressure_basis(sz.M, sz.nrad); pm = R3s.plate_modes(p; n = sz.nplate)
    pts = _inner(p.a); x = first.(pts); y = last.(pts); rmax = 0.047
    plate(a) = [dot(R3s.eval_modes(p, pm, x[k], y[k])[1], a) for k in eachindex(x)]

    @testset "Surface rebuilt from the effective load is pinned to the plate" begin
        for U in (0.0, 0.02)
            s = R3s.solve(p; U = U)
            eta = R3s.first_order_fields(p, B, s, x, y, rmax)[:, 1]
            w = [dot(R3s.eval_modes(p, pm, x[k], y[k])[1], s.a) for k in eachindex(x)]
            @test norm(eta - w) < 0.03 * norm(w)
        end
    end

    @testset "Adjoint surface matches the adjoint plate shape" begin
        Bm = R3s.coupling_matrix(p, B, pm)
        Z0 = R3s.water_block(p, B; omega = 0.0, nphi = sz.nphi)
        v = zeros(size(Bm, 2)); v[1:4] .= (1.0, -0.5, 0.3, 0.2)
        lambda = real.(Z0 \ (Bm * v))
        eta = R3s.adjoint_fields(p, B, lambda, 0.0, x, y, rmax)[:, 1]
        # Z carries 1/rho and the source vector does not, so eta_adj = rho * (plate shape)
        @test norm(eta - p.rho * plate(v)) < 0.03 * p.rho * norm(plate(v))
    end

    W2src(q; U = 0.0) = (s = R3s.solve(q; U = U); R3s.mean_tilt_force(q, s) - R3s.mean_tilt_force(q, s; sources = false))

    @testset "Sources give no tilt force for a fore-aft symmetric drive and flip with the motor" begin
        drive(xm) = R3s.Params(x_m = xm, tangential_load = false)
        ref = W2src(drive(-0.006))
        @test ref != 0
        @test abs(W2src(drive(0.0))) < 1e-6 * abs(ref)
        @test W2src(drive(0.006)) ≈ -ref rtol = 1e-6
    end

    @testset "Source tilt force is converged in the basis" begin
        @test W2src(R3s.Params(); U = 0.02) ≈ W2src(p; U = 0.02) rtol = 0.01
    end

    @testset "Second-order contact-line ring load is negligible in the tilt force" begin
        # line load rho U^2 n_x Re(conj(eta_edge) ring) / (2 sigma) on the disc edge, ring = first-order line force per length
        q = R3s.Params()
        sq = R3s._sizes(q); Bq = R3s.pressure_basis(sq.M, sq.nrad); pq = R3s.plate_modes(q; n = sq.nplate)
        U = 0.03
        s = R3s.solve(q; U = U)
        F2 = zeros(size(pq.T, 2))
        nt = 128
        for it in 1:nt
            t = 2pi * (it - 0.5) / nt
            psi = R3s.eval_modes(q, pq, q.a * cos(t), q.a * sin(t))[1]
            ring = sum(s.c[j] * cos(Bq.m[j] * t) for j in 1:length(Bq) if Bq.kind[j] === :ring) / q.a
            load = q.rho * U^2 * cos(t) * real(conj(dot(psi, s.a)) * ring) / (2 * q.sigma)
            F2 .+= load .* psi .* (q.a * 2pi / nt)
        end
        Bm = R3s.coupling_matrix(q, Bq, pq)
        Z0 = R3s.water_block(q, Bq; omega = 0.0, nphi = sq.nphi)
        S0 = (q.D / q.a^2) * pq.Kt + transpose(Bm) * (Z0 \ Bm)
        ell = q.mu * R3s.mean_slope_integrals(q, pq) + q.m_p * R3s.eval_modes(q, pq, q.x_m, 0.0)[2]
        @test abs(q.g * dot(ell, real.(S0 \ F2))) < 1e-3 * abs(R3s.mean_tilt_force(q, s))
    end
end
