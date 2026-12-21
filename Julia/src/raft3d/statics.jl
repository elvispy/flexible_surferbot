# Static heave and pitch stiffness of a disc from the Galerkin water block at omega = U = 0.
# Pressure basis per azimuthal index m: the smooth function s^m cos(m theta) and the edge ring delta(r - a) cos(m theta).
# Transforms (radial parts): smooth 2 pi a J_{m+1}(q a)/q, ring 2 pi a J_m(q a).  Static symbol: rho Lambda = rho g + sigma q^2.

"""Integral of f over (0, Inf) for a Bessel-product integrand of scale 1/a: Gauss-Legendre panels of width pi/a up to q a = qa_max; the tail decays as q^-3 and is neglected."""
function _int0inf(f, a; qa_max = 600.0, npts = 24)
    xs, ws = QuadGK.gauss(Float64, npts)
    width = pi / a
    total = 0.0
    for k in 0:ceil(Int, qa_max / pi)-1
        lo = k * width
        for (x, w) in zip(xs, ws)
            total += w * width / 2 * f(lo + width * (x + 1) / 2)
        end
    end
    return total
end

"""Static stiffness of mode m (0 heave, 1 pitch about the y-axis) of a disc."""
function _static_mode(p::Params, m::Integer)
    a = p.a
    den(q) = p.rho * p.g + p.sigma * q^2
    az = m == 0 ? 2pi : pi
    pref = az / (4pi^2) * (2pi * a)^2
    Zcc = pref * _int0inf(q -> besselj(m + 1, q * a)^2 / (q * den(q)), a)
    Zcr = pref * _int0inf(q -> besselj(m + 1, q * a) * besselj(m, q * a) / den(q), a)
    x = a / capillary_length(p)
    Zrr = pref * besseli(m, x) * besselk(m, x) / p.sigma        # closed form of the ring-ring block
    Z = [Zcc Zcr; Zcr Zrr]
    B = m == 0 ? [pi * a^2, 2pi * a] : [pi * a^3 / 4, pi * a^2]
    return dot(B, Z \ B)
end

"""Static (heave, pitch) stiffness of a disc, N/m and N m/rad, from the Galerkin water block."""
function static_stiffness(p::Params)
    p.a == p.b || throw(ArgumentError("static_stiffness is implemented for a disc (a == b); use the general water block for ellipses"))
    return (heave = _static_mode(p, 0), pitch = _static_mode(p, 1))
end
