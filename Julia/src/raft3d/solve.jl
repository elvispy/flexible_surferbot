# First-order harmonic solve of the free raft: plate equation with the water block, quadratic force/power forms, surge.

"""Result of a first-order solve (complex amplitudes, e^{i omega t} convention)."""
struct Solution
    a::Vector{ComplexF64}        # plate coefficients (orthonormal basis)
    c::Vector{ComplexF64}        # effective-load coefficients (pressure basis)
    F_m::Vector{ComplexF64}      # motor load on the plate basis
    Fx::Float64                  # mean horizontal force of the water on the raft, quadratic form
    J::Float64
    W::Float64                   # dissipation = omega J - U Fx
    P_motor::Float64             # mean power of the normal motor load on the plate
    P_plate_loss::Float64        # Kelvin-Voigt dissipation in the plate
    U1::ComplexF64               # first-order surge amplitude
    heave_amp::Float64           # |w| at the motor
    condZ::Float64
    omega::Float64
    U::Float64
end

"""Basis sizes (harmonics, radial orders, plate degree) for a given `p.basis`."""
function _sizes(p::Params)
    p.basis === :doubled && return (M = 16, nrad = 12, nplate = 12)
    return (M = 8, nrad = 6, nplate = 8)
end

"""Friction law D(U) of the raft (Blasius on the elliptical chord, friction factor alpha_f) and its derivative."""
function friction(p::Params, U)
    cst = p.alpha_f * 0.664 * p.rho * sqrt(p.nu) * sqrt(2 * p.a) * p.b * sqrt(pi) * gamma(5 / 4) / gamma(7 / 4)
    return cst * abs(U)^1.5 * sign(U), 1.5 * cst * sqrt(abs(U))
end

"""Motor load on the plate basis: f_n psi(x_m) - chi dpsi/dx(x_m), with f_n = m_p w^2 s_n, chi = m_p (h_m w^2 + g) s_t, s_n = r_e, s_t = -i r_e."""
function motor_load(p::Params, pm::PlateModes)
    s_n = p.r_e * p.m_p_scale; s_t = -im * p.r_e * p.m_p_scale
    f_n = p.m_p * p.omega^2 * s_n
    f_t = p.m_p * p.omega^2 * s_t
    chi = p.m_p * (p.h_m * p.omega^2 + p.g) * s_t * (p.tangential_load ? 1 : 0)
    psi, dpsi = eval_modes(p, pm, p.x_m, 0.0)
    return ComplexF64.(f_n .* psi .- chi .* dpsi), ComplexF64(p.tangential_load ? f_t : 0.0), psi
end

"""
Solve the first-order problem at mean speed U. Returns a `Solution`. For `load = :uniform_pressure` the pressure p0 is
prescribed on the planform (no plate) and only the power forms are computed.
"""
function solve(p::Params; U::Real = 0.0)
    sz = _sizes(p)
    PB = pressure_basis(sz.M, sz.nrad)
    if p.load === :uniform_pressure
        Bu = PBasis([:smooth], [0], [0])
        q = quadratic_forms(p, Bu, [ComplexF64(p.p0)]; U = U)
        return Solution(ComplexF64[], ComplexF64[], ComplexF64[], q.F, q.J, q.W, NaN, 0.0, 0.0im, NaN, NaN, p.omega, U)
    end
    pm = plate_modes(p; n = sz.nplate)
    Bm = coupling_matrix(p, PB, pm)
    Z = water_block(p, PB; U = U)
    F_m, f_t, psi_m = motor_load(p, pm)
    nw = length(F_m)
    Kp = (p.D / p.a^2) * (1 + im * p.omega * p.tau) * pm.Kt
    Mp = p.mu * p.a^2 * Matrix{Float64}(I, nw, nw) + p.m_p * (psi_m * transpose(psi_m))
    S = Kp - p.omega^2 * Mp + transpose(Bm) * (Z \ Bm)
    a = S \ F_m
    c = -(Z \ (Bm * a))
    q = quadratic_forms(p, PB, c; U = U)
    P_motor = 0.5 * real(dot(im * p.omega * a, F_m))
    P_loss = 0.5 * p.omega^2 * p.tau * (p.D / p.a^2) * real(dot(a, pm.Kt * a))
    ell = p.mu * mean_slope_integrals(p, pm) + p.m_p * eval_modes(p, pm, p.x_m, 0.0)[2]
    m_tot = p.mu * pi * p.a * p.b + p.m_p
    _, dD = friction(p, U)
    U1 = (f_t - p.g * dot(ell, a)) / (im * p.omega * m_tot + dD)
    heave = abs(dot(psi_m, a))
    return Solution(a, c, F_m, q.F, q.J, q.W, P_motor, P_loss, U1, heave, cond(Z), p.omega, U)
end

"""Water coupling matrix Z at mean speed U for the default pressure basis (used by reciprocity tests)."""
function Z_matrix(p::Params, U::Real)
    sz = _sizes(p)
    return water_block(p, pressure_basis(sz.M, sz.nrad); U = U)
end
