# Water block: Z_jl = int conj(phihat_j) phihat_l / (rho Lambda) d^2k / (2 pi)^2 on a polar wavenumber grid.
#
# Lambda(k; omega, U) = (-Om^2 + 4 i nu q^2 Om)/N + g + sigma q^2/rho,  Om = omega - U k_x,  N = q tanh(q H)
# (the O(nu^2) term is dropped, as in the quasi-potential model).  Im Lambda = 4 nu q^2 Om / N exactly.

"""Symbol of the water at wavenumber q, angle phi."""
function Lambda(p::Params, q, phi, omega, U)
    N = q * tanh(q * p.H)
    Om = omega - U * q * cos(phi)
    return (-Om^2 + 4im * p.nu * q^2 * Om) / N + p.g + p.sigma * q^2 / p.rho
end

# --- pressure basis -----------------------------------------------------------------------------------------------------------
# kinds: :smooth (Zernike R_n^m(s) cos(m theta)) and :ring (delta on the edge, cos(m t) per unit parameter t)
struct PBasis
    kind::Vector{Symbol}
    n::Vector{Int}
    m::Vector{Int}
end
Base.length(B::PBasis) = length(B.kind)

"""Pressure basis with azimuthal harmonics 0..M (even in y: cos only), radial orders n = m, m+2, ..., m + 2 (nrad-1), and a ring per harmonic."""
function pressure_basis(M::Integer, nrad::Integer)
    kind = Symbol[]; n = Int[]; m = Int[]
    for mm in 0:M
        for k in 0:nrad-1
            push!(kind, :smooth); push!(n, mm + 2k); push!(m, mm)
        end
        push!(kind, :ring); push!(n, 0); push!(m, mm)
    end
    return PBasis(kind, n, m)
end

"""J_0..J_nmax at x >= 0: upward recurrence for x >= nmax, otherwise downward (Miller) recurrence, or the series for tiny x."""
function _bessel_table!(Jt::Vector{Float64}, nmax::Integer, x::Float64)
    if x >= nmax
        Jt[1] = besselj0(x); nmax >= 1 && (Jt[2] = besselj1(x))
        for n in 1:nmax-1
            Jt[n+2] = 2n / x * Jt[n+1] - Jt[n]
        end
    elseif x < 0.1
        h = x / 2; lead = 1.0
        for n in 0:nmax
            Jt[n+1] = lead * (1 - h^2 / (n + 1) * (1 - h^2 / (2 * (n + 2)) * (1 - h^2 / (3 * (n + 3)))))
            lead *= h / (n + 1)
        end
    else
        above, here, norm2 = 0.0, 1e-30, 0.0       # J_{n+1}, J_n up to a common factor; J0 + 2 sum J_{2k} = 1
        for n in nmax+30:-1:1
            n <= nmax && (Jt[n+1] = here)
            iseven(n) && (norm2 += 2 * here)
            above, here = here, 2n / x * here - above
            if abs(here) > 1e100
                above *= 1e-100; here *= 1e-100; norm2 *= 1e-100
                for k in max(n + 1, 1):nmax+1
                    Jt[k] *= 1e-100
                end
            end
        end
        Jt[1] = here
        norm2 += here
        for n in 0:nmax
            Jt[n+1] /= norm2
        end
    end
    return Jt
end

"""Per-ray coefficients (-i)^m cos(m beta) of the transforms."""
_ray_coeffs(B::PBasis, beta) = ComplexF64[(-im)^B.m[j] * cos(B.m[j] * beta) for j in 1:length(B)]

function _fill!(out, B::PBasis, a, b, kappa, cb, Jt)
    nmax = maximum(j -> max(B.n[j] + 1, B.m[j]), 1:length(B))      # no temporary array: this runs at every wavenumber
    _bessel_table!(Jt, nmax, kappa)
    for j in 1:length(B)
        if B.kind[j] === :smooth
            n = B.n[j]; m = B.m[j]
            out[j] = 2pi * a * b * (-1)^((n - m) ÷ 2) * Jt[n+2] / kappa * cb[j]
        else
            out[j] = 2pi * Jt[B.m[j]+1] * cb[j]
        end
    end
    return out
end

"""Horizontal Fourier transform of the basis functions at (kappa, beta): fills out[j] (length(B))."""
function transforms!(out::AbstractVector{ComplexF64}, B::PBasis, a, b, kappa, beta)
    Jt = zeros(maximum(max.(B.n .+ 1, B.m)) + 1)
    return _fill!(out, B, a, b, kappa, _ray_coeffs(B, beta), Jt)
end

# --- radial quadrature along a ray -------------------------------------------------------------------------------------------
const _GL = QuadGK.gauss(Float64, 16)
const _GL8 = QuadGK.gauss(Float64, 8)      # field inversions: panels are short against the oscillation of J_m

function _add_panel!(qs, ws, lo, hi, rule = _GL)
    xs, wx = rule
    h = (hi - lo) / 2
    for (x, w) in zip(xs, wx)
        push!(qs, lo + h * (x + 1)); push!(ws, w * h)
    end
end

"""Positive roots of Re Lambda along a ray, by sign changes on a log grid followed by bisection."""
function real_roots(p::Params, phi, omega, U; qmin = 1.0, qmax = 2e5, ngrid = 3000)
    f(q) = real(Lambda(p, q, phi, omega, U))
    qs = exp.(range(log(qmin), log(qmax), length = ngrid))
    vals = f.(qs)
    roots = Float64[]
    for i in 1:ngrid-1
        if vals[i] * vals[i+1] < 0
            lo, hi = qs[i], qs[i+1]
            for _ in 1:80
                mid = (lo + hi) / 2
                f(lo) * f(mid) <= 0 ? (hi = mid) : (lo = mid)
            end
            push!(roots, (lo + hi) / 2)
        end
    end
    return roots
end

"""Quadrature nodes and weights on (0, Qmax) along one ray: Bessel-scale panels, with sinh-refined windows around each real pole."""
function ray_nodes(p::Params, phi, omega, U, r; qa_max = 600.0)
    # cutoff where cos(2 kappa) = 0, so that the oscillating part of the Bessel products leaves no O(1/Q^2) remainder
    Qmax = (round((qa_max - pi / 4) / (pi / 2)) * (pi / 2) + pi / 4) / r
    width = pi / r
    roots = real_roots(p, phi, omega, U; qmax = Qmax)
    qs = Float64[]; ws = Float64[]
    # windows
    wins = Tuple{Float64,Float64,Float64}[]            # (lo, hi, root)
    for qr in roots
        eps_q = 1e-6 * qr
        dRe = (real(Lambda(p, qr + eps_q, phi, omega, U)) - real(Lambda(p, qr - eps_q, phi, omega, U))) / (2eps_q)
        gam = max(abs(imag(Lambda(p, qr, phi, omega, U)) / dRe), 1e-12 * qr)
        W = min(0.45 * width, 0.2 * qr)
        push!(wins, (max(qr - W, 0.0), qr + W, qr))
        wins[end] = (wins[end][1], wins[end][2], qr)
        # sinh-substitution window
        tm = asinh(W / gam)
        nt = max(2, ceil(Int, tm / 1.2))
        for k in 0:nt-1
            t0 = -tm + 2tm * k / nt; t1 = -tm + 2tm * (k + 1) / nt
            xs, wx = _GL
            h = (t1 - t0) / 2
            for (x, w) in zip(xs, wx)
                t = t0 + h * (x + 1)
                push!(qs, qr + gam * sinh(t)); push!(ws, w * h * gam * cosh(t))
            end
        end
    end
    # regular panels outside the windows
    edges = sort(unique(vcat(collect(0.0:width:Qmax), Qmax)))
    for i in 1:length(edges)-1
        lo, hi = edges[i], edges[i+1]
        segs = [(lo, hi)]
        for (wl, wh, _) in wins
            new = Tuple{Float64,Float64}[]
            for (s, e) in segs
                if wh <= s || wl >= e
                    push!(new, (s, e))
                else
                    wl > s && push!(new, (s, wl))
                    wh < e && push!(new, (wh, e))
                end
            end
            segs = new
        end
        for (s, e) in segs
            e - s > 1e-14 * Qmax && _add_panel!(qs, ws, s, e)
        end
    end
    return qs, ws, Qmax
end

"""
Water block for a pressure basis: Z = int conj(phihat) phihat^T / (rho Lambda) d^2k / (2 pi)^2.
`nphi` angles on [0, pi] (the integrand is even in k_y, and symmetric under phi -> -phi), doubled.
"""
function water_block(p::Params, B::PBasis; omega = p.omega, U = 0.0, nphi::Integer = 48, qa_max = 600.0)
    np_ = length(B)
    Z = zeros(ComplexF64, np_, np_)
    row = zeros(ComplexF64, np_)
    # trapezoid in phi over [0, 2 pi) using symmetry: even in phi -> phi_i = pi (i - 1/2)/nphi on [0, pi], weight 2 pi/nphi... full circle
    for ip in 1:nphi
        phi = pi * (ip - 0.5) / nphi                 # midpoint nodes on (0, pi); the integrand is even in phi so the full circle doubles it
        wphi = 2 * pi / nphi                          # = 2 * (pi / nphi)
        r = sqrt(p.a^2 * cos(phi)^2 + p.b^2 * sin(phi)^2)
        beta = atan(p.b * sin(phi), p.a * cos(phi))
        qs, ws, Qmax = ray_nodes(p, phi, omega, U, r; qa_max = qa_max)
        Phi = Matrix{ComplexF64}(undef, np_, length(qs))
        wq = Vector{ComplexF64}(undef, length(qs))
        cb = _ray_coeffs(B, beta); Jt = zeros(maximum(max.(B.n .+ 1, B.m)) + 1)
        for (i, q) in enumerate(qs)
            _fill!(row, B, p.a, p.b, q * r, cb, Jt)
            Phi[:, i] = row
            wq[i] = ws[i] * q / (p.rho * Lambda(p, q, phi, omega, U)) * wphi / (2pi)^2
        end
        Z .+= conj.(Phi) * (wq .* transpose(Phi))
        # analytic tail of the ring-ring block: mean of J_m J_m' is cos((m-m') pi/2)/(pi kappa); 1/(rho Lambda) -> 1/(sigma q^2)
        for j in 1:np_, l in 1:np_
            if B.kind[j] === :ring && B.kind[l] === :ring && iseven(B.m[j] - B.m[l])
                Z[j, l] += wphi * cos(B.m[j] * beta) * cos(B.m[l] * beta) / (pi * r * p.sigma * Qmax)
            end
        end
    end
    return Z
end

"""
Quadratic forms of the load `c` (coefficients on the pressure basis B):
  J = (1/(8 pi^2 rho)) int Im(Lambda) |phat|^2 / |Lambda|^2 d^2k,   F = (1/(8 pi^2 rho)) int k_x Im(Lambda) |phat|^2 / |Lambda|^2 d^2k.
Mean horizontal force F, dissipation (power) W = omega J - U F.
"""
function quadratic_forms(p::Params, B::PBasis, c::AbstractVector; omega = p.omega, U = 0.0, nphi::Integer = 48, qa_max = 600.0)
    row = zeros(ComplexF64, length(B))
    J = 0.0; F = 0.0
    for ip in 1:nphi
        phi = pi * (ip - 0.5) / nphi
        wphi = 2 * pi / nphi
        r = sqrt(p.a^2 * cos(phi)^2 + p.b^2 * sin(phi)^2)
        beta = atan(p.b * sin(phi), p.a * cos(phi))
        qs, ws, _ = ray_nodes(p, phi, omega, U, r; qa_max = qa_max)
        cb = _ray_coeffs(B, beta); Jt = zeros(maximum(max.(B.n .+ 1, B.m)) + 1)
        for (i, q) in enumerate(qs)
            _fill!(row, B, p.a, p.b, q * r, cb, Jt)
            ph = sum(c[j] * row[j] for j in 1:length(B))
            L = Lambda(p, q, phi, omega, U)
            w = ws[i] * q * wphi / (8pi^2 * p.rho) * imag(L) * abs2(ph) / abs2(L)
            J += w; F += w * q * cos(phi)
        end
    end
    return (J = J, F = F, W = omega * J - U * F)
end

# --- coupling of the pressure basis to the plate basis: B_jk = int phi_j psi_k dA -------------------------------------------
# Zernike radial polynomial coefficients: R_n^m(s) = sum_k c_k s^(n - 2k)
function _zernike_coeffs(n::Integer, m::Integer)
    return [(-1)^k * factorial(big(n - k)) / (factorial(big(k)) * factorial(big((n + m) ÷ 2 - k)) * factorial(big((n - m) ÷ 2 - k))) |> Float64
            for k in 0:(n - m) ÷ 2]
end

# angular integral  int_0^2pi cos(m t) cos^i t sin^j t dt  (exact by the trapezoid rule)
function _ang(m, i, j; N = 128)
    s = 0.0
    for k in 0:N-1
        t = 2pi * k / N
        s += cos(m * t) * cos(t)^i * sin(t)^j
    end
    return s * 2pi / N
end

"""Matrix B (n_p x n_w) of integrals of the pressure basis against the orthonormal plate basis."""
function coupling_matrix(p::Params, B::PBasis, pm::PlateModes)
    nmono = length(pm.idx)
    Bm = zeros(length(B), nmono)
    for j in 1:length(B), (q, (i, k)) in enumerate(pm.idx)
        m = B.m[j]
        if B.kind[j] === :smooth
            n = B.n[j]
            cs = _zernike_coeffs(n, m)
            rad = sum(cs[kk+1] / (n - 2kk + i + k + 2) for kk in 0:length(cs)-1)
            Bm[j, q] = p.a * p.b * rad * _ang(m, i, k)
        else
            Bm[j, q] = _ang(m, i, k)      # monomials are in the scaled coordinates, (X, Y) = (cos t, sin t) on the edge
        end
    end
    return Bm * pm.T
end
