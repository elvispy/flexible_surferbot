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
    S_surge::ComplexF64          # surge forcing f_t - g ell.a
    W2::Float64                  # mean tilt force of the weight (see `mean_tilt_force`)
    heave_amp::Float64           # |w| at the motor
    condZ::Float64
    omega::Float64
    U::Float64
end

_gl(n) = QuadGK.gauss(Float64, n)

"""Basis sizes (harmonics, radial orders, plate degree) for a given `p.basis`."""
function _sizes(p::Params)
    p.basis === :doubled && return (M = 16, nrad = 12, nplate = 12, nphi = 32)
    return (M = 8, nrad = 6, nplate = 8, nphi = 16)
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
prescribed on the planform (no plate) and only the power forms are computed. `W2`, if given, replaces the computed mean tilt
force, which is most of the cost of a solve.
"""
function solve(p::Params; U::Real = 0.0, W2 = nothing)
    sz = _sizes(p)
    PB = pressure_basis(sz.M, sz.nrad)
    if p.load === :uniform_pressure
        Bu = PBasis([:smooth], [0], [0])
        q = quadratic_forms(p, Bu, [ComplexF64(p.p0)]; U = U, nphi = sz.nphi)
        return Solution(ComplexF64[], ComplexF64[], ComplexF64[], q.F, q.J, q.W, NaN, 0.0, 0.0im, 0.0im, 0.0, NaN, NaN, p.omega, U)
    end
    pm = plate_modes(p; n = sz.nplate)
    Bm = coupling_matrix(p, PB, pm)
    Z = water_block(p, PB; U = U, nphi = sz.nphi)
    F_m, f_t, psi_m = motor_load(p, pm)
    nw = length(F_m)
    Kp = (p.D / p.a^2) * (1 + im * p.omega * p.tau) * pm.Kt
    Mp = p.mu * p.a^2 * Matrix{Float64}(I, nw, nw) + p.m_p * (psi_m * transpose(psi_m))
    S = Kp - p.omega^2 * Mp + transpose(Bm) * (Z \ Bm)
    a = S \ F_m
    c = -(Z \ (Bm * a))
    q = quadratic_forms(p, PB, c; U = U, nphi = sz.nphi)
    P_motor = 0.5 * real(dot(im * p.omega * a, F_m))
    P_loss = 0.5 * p.omega^2 * p.tau * (p.D / p.a^2) * real(dot(a, pm.Kt * a))
    ell = p.mu * mean_slope_integrals(p, pm) + p.m_p * eval_modes(p, pm, p.x_m, 0.0)[2]
    m_tot = p.mu * pi * p.a * p.b + p.m_p
    _, dD = friction(p, U)
    S_surge = f_t - p.g * dot(ell, a)
    U1 = S_surge / (im * p.omega * m_tot + dD)
    heave = abs(dot(psi_m, a))
    sol0 = Solution(a, c, F_m, q.F, q.J, q.W, P_motor, P_loss, U1, S_surge, 0.0, heave, cond(Z), p.omega, U)
    W2 === nothing && (W2 = mean_tilt_force(p, sol0))
    return Solution((f == :W2 ? W2 : getfield(sol0, f) for f in fieldnames(Solution))...)
end

"""Water coupling matrix Z at mean speed U for the default pressure basis (used by reciprocity tests)."""
function Z_matrix(p::Params, U::Real)
    sz = _sizes(p)
    return water_block(p, pressure_basis(sz.M, sz.nrad); U = U, nphi = sz.nphi)
end


"""
Steady wave resistance F_s of the weight (steady effective load of the raft at speed U, omega = 0): the steady plate response to the weight
is loaded through the water block Z_0 at omega = 0, and the force is the steady Parseval form, with prefactor 1/(4 pi^2 rho) = 2 x the oscillating one.
"""
function steady_wave_resistance(p::Params, U::Real)
    sz = _sizes(p)
    PB = pressure_basis(sz.M, sz.nrad)
    pm = plate_modes(p; n = sz.nplate)
    Bm = coupling_matrix(p, PB, pm)
    Z0 = water_block(p, PB; omega = 0.0, U = U, nphi = sz.nphi)
    psi_m, _ = eval_modes(p, pm, p.x_m, 0.0)
    fw = -p.g * (p.mu * area_integrals(p, pm) + p.m_p * psi_m)
    S = (p.D / p.a^2) * pm.Kt + transpose(Bm) * (Z0 \ Bm)
    a_s = S \ fw
    c_s = -(Z0 \ (Bm * a_s))
    q = quadratic_forms(p, PB, c_s; omega = 0.0, U = U, nphi = sz.nphi)
    return 2 * q.F
end

const _Z0_CACHE = Dict{Any,Matrix{ComplexF64}}()

"""
Mean tilt term W2 of the surge balance: -g mu int dw2/dx dA - m_p g dw2/dx(x_m), with w2 the mean plate deflection under the mean loads
that follow from the first-order solution `s`: the motor's mean normal load and couple, the weight on the tilted plate,
-(1/4) mu g |grad w|^2 per unit area, and, if `sources`, the field sources Q and K2 of the mean surface conditions. The mean water
response is the static one. The second-order contact-line ring load, rho U pi b_c per unit edge length, is of order 1e-10 N at
design values (thrust: 1e-5 N) and is left out.
"""
function mean_tilt_force(p::Params, s; sources::Bool = true)
    p.load === :uniform_pressure && return 0.0
    sz = _sizes(p)
    PB = pressure_basis(sz.M, sz.nrad)
    pm = plate_modes(p; n = sz.nplate)
    Bm = coupling_matrix(p, PB, pm)
    key = (p.a, p.b, p.H, p.rho, p.nu, p.sigma, p.g, sz.M, sz.nrad, sz.nphi)
    Z0 = get!(_Z0_CACHE, key) do
        water_block(p, PB; omega = 0.0, U = 0.0, nphi = sz.nphi)
    end
    nw = length(s.a)
    psi_m, dpsi_m = eval_modes(p, pm, p.x_m, 0.0)
    dw_m = dot(dpsi_m, s.a)
    s_n = p.r_e * p.m_p_scale; s_t = -im * p.r_e * p.m_p_scale
    Fn2 = -0.5 * p.m_p * p.omega^2 * real(dw_m * conj(s_t))
    chi2 = 0.5 * p.m_p * (p.h_m * p.omega^2 - p.g) * real(s_n * conj(dw_m))
    F2 = Fn2 .* psi_m .- chi2 .* dpsi_m
    # weight on the tilted plate: load density -(1/4) mu g |grad w|^2, integrated over the ellipse with polar Gauss-Legendre
    xg, wg = _gl(24)
    nth = 32
    for it in 1:nth
        th = 2pi * (it - 0.5) / nth
        for (rho_, w_) in zip((xg .+ 1) ./ 2, wg ./ 2)
            x, y = p.a * rho_ * cos(th), p.b * rho_ * sin(th)
            psi, dpsi = eval_modes(p, pm, x, y)
            dyp = eval_dy(p, pm, x, y)
            gw2 = abs2(dot(dpsi, s.a)) + abs2(dot(dyp, s.a))
            F2 .+= -0.25 * p.mu * p.g * gw2 .* psi .* (p.a * p.b * rho_ * w_ * 2pi / nth)
        end
    end
    S0 = (p.D / p.a^2) * pm.Kt + transpose(Bm) * (Z0 \ Bm)
    a2 = real.(S0 \ F2)
    ell = p.mu * mean_slope_integrals(p, pm) + p.m_p * dpsi_m
    W2 = -p.g * dot(ell, a2)
    sources || return W2
    lambda = transpose(Z0) \ (Bm * (transpose(S0) \ ell))
    return W2 + p.g * source_integral(p, PB, s, real.(lambda))
end

"""
Mean friction on a raft of mean speed U0 whose speed also oscillates with amplitude A at the drive frequency: the steady law at
U0. The oscillation lives in a Stokes layer about 60 um thick and does not rectify, because the flow changes much faster than
water travels along the raft (omega L / U0 > 100). Averaging the steady law over the cycle would overstate the mean by up to
2 times; an unsteady boundary-layer solution gives 1.01 to 1.05 times the steady value.
"""
mean_friction(p::Params, U0, A) = friction(p, U0)[1]

"""Chebyshev-type interpolation of a function sampled at `us` (polynomial through the nodes, evaluated by barycentric form)."""
function _interp(us, vs)
    n = length(us)
    w = [prod(us[k] - us[j] for j in 1:n if j != k)^-1 for k in 1:n]
    return x -> begin
        for k in 1:n
            x == us[k] && return vs[k]
        end
        num = sum(w[k] * vs[k] / (x - us[k]) for k in 1:n)
        den = sum(w[k] / (x - us[k]) for k in 1:n)
        return num / den
    end
end

"""
Mean swimming speed: root U0 > 0 of  F_x(U0) + F_s(U0) - D_bar(U0, |U1|) = 0 plus W_2(U0), with F_x, W_2 and the surge forcing interpolated on Chebyshev nodes in U.
W_2 is computed at the nodes only (it is smooth in U and a small part of the balance). Returns (U0, solution at U0).
"""
function speed(p::Params; Umax::Real = 0.12, nodes::Integer = 2)
    us = [Umax * (1 - cos(pi * (2k - 1) / (2nodes))) / 2 for k in 1:nodes]
    sols = [solve(p; U = u) for u in us]
    Fs_mid = steady_wave_resistance(p, us[end ÷ 2 + 1]); Fs = U -> Fs_mid * U / us[end ÷ 2 + 1]     # F_s is close to linear in U and vanishes at rest
    Fx = _interp(us, [s.Fx + s.W2 for s in sols])
    W2 = _interp(us, [s.W2 for s in sols])
    at(U) = solve(p; U = U, W2 = W2(U))
    Sr = _interp(us, [real(s.S_surge) for s in sols]); Si = _interp(us, [imag(s.S_surge) for s in sols])
    m_tot = p.mu * pi * p.a * p.b + p.m_p
    balance(U) = begin
        S = complex(Sr(U), Si(U))
        A = abs(S / (im * p.omega * m_tot + friction(p, U)[2]))
        Fx(U) + Fs(U) - mean_friction(p, U, A)
    end
    lo, hi = 1e-6, Umax
    flo, fhi = balance(lo), balance(hi)
    flo > 0 || return (0.0, at(0.0))
    fhi < 0 || return (NaN, at(Umax))
    for _ in 1:80
        mid = (lo + hi) / 2
        balance(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    U0 = (lo + hi) / 2
    # polish with exact solves: Newton steps using the slope of the interpolated balance
    s = at(U0)
    exact(U, s) = s.Fx + s.W2 + steady_wave_resistance(p, U) - mean_friction(p, U, abs(s.U1))
    for _ in 1:5
        r = exact(U0, s)
        h = 1e-4 * U0
        slope = (balance(U0 + h) - balance(U0 - h)) / (2h)
        abs(r) <= 5e-6 * abs(s.Fx) && break      # the relative error in U0 is about r / Fx
        U0 = max(U0 - r / slope, 1e-6)
        s = at(U0)
    end
    return (U0, s)
end

"""Minimum phase speed of linear capillary-gravity waves on depth H (the critical speed of the mean problem)."""
function c_min(p::Params)
    qs = range(50.0, 3000.0, length = 6000)
    return minimum(sqrt((p.g + p.sigma * q^2 / p.rho) * tanh(q * p.H) / q) for q in qs)
end
