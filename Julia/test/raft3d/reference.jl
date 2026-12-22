# Independent references: closed forms and analytic limits. Nothing here calls the solver.
using SpecialFunctions

capillary_length(sigma, rho, g) = sqrt(sigma / (rho * g))

"Static heave stiffness of a rigid disc with meniscus (T3D-1): rho g pi a^2 + 2 pi a sigma K1(x)/(l K0(x))."
function heave_stiffness_disc(a, rho, g, sigma)
    l = capillary_length(sigma, rho, g); x = a / l
    return rho * g * pi * a^2 + 2pi * a * sigma * besselk(1, x) / (l * besselk(0, x))
end

"Static pitch stiffness of a rigid disc (T3D-2): buoyancy + vertical meniscus moment + horizontal edge-pull moment sigma pi a^2."
function pitch_stiffness_disc(a, rho, g, sigma)
    l = capillary_length(sigma, rho, g); x = a / l
    return rho * g * pi * a^4 / 4 + pi * a^3 * sigma * (besselk(0, x) + besselk(1, x) / x) / (l * besselk(1, x)) + sigma * pi * a^2
end

"Roots lambda^2 a^2 of the free-edge circular plate characteristic equation (T3D-3, nu_p = 0.3): (m=2,n=0) and (m=0,n=1)."
const BESSEL_ROOTS_NU03 = (m2n0 = 5.35833, m0n1 = 9.00314)
"Root lambda^2 of the free-edge circular plate equation with m nodal diameters, lambda bracketed by (lo, hi)."
function free_disc_root(m, nu, lo, hi)
    dJ(x) = (besselj(m - 1, x) - besselj(m + 1, x)) / 2
    dI(x) = (besseli(m - 1, x) + besseli(m + 1, x)) / 2
    function f(x)
        J, I, J1, I1 = besselj(m, x), besseli(m, x), dJ(x), dI(x)
        moment_J = x^2 * J + (1 - nu) * (x * J1 - m^2 * J); moment_I = x^2 * I - (1 - nu) * (x * I1 - m^2 * I)
        shear_J = x^3 * J1 + (1 - nu) * m^2 * (x * J1 - J); shear_I = x^3 * I1 - (1 - nu) * m^2 * (x * I1 - I)
        return moment_J * shear_I - shear_J * moment_I
    end
    f(lo) * f(hi) < 0 || error("no root bracketed")
    for _ in 1:100
        mid = (lo + hi) / 2
        f(lo) * f(mid) <= 0 ? (hi = mid) : (lo = mid)
    end
    return lo^2
end


"Radiated power of a uniform pressure p0 on a disc in the nu -> 0+ limit, from the analytic limit of the power form (T3D-5): W = omega q* |phat(q*)|^2 / (4 rho |Lambda'(q*)|)  [pi delta(Re Lambda) from the Lorentzian Im Lambda/|Lambda|^2]."
function kochin_power_uniform_disc(p0, a, omega, H, rho, g, sigma; qmax = 1e5)
    Lam(q) = -omega^2 / (q * tanh(q * H)) + g + sigma * q^2 / rho
    # first positive root of Lambda: bisection on a log grid
    qs = exp.(range(log(1e-3), log(qmax), length = 4000)); vals = Lam.(qs)
    i = findfirst(k -> vals[k] * vals[k+1] < 0, 1:length(qs)-1)
    lo, hi = qs[i], qs[i+1]
    for _ in 1:200
        mid = (lo + hi) / 2
        Lam(lo) * Lam(mid) <= 0 ? (hi = mid) : (lo = mid)
    end
    q = (lo + hi) / 2
    dLam = (Lam(q * (1 + 1e-6)) - Lam(q * (1 - 1e-6))) / (2e-6 * q)
    phat = p0 * 2pi * a^2 * besselj1(q * a) / (q * a)
    return omega * q * abs2(phat) / (4 * rho * abs(dLam))
end
