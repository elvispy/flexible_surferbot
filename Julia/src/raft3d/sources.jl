# Field sources Q and K2 of the mean second-order problem, evaluated through one adjoint field.
#
# The mean problem is  Z0 c2 = -B a2 - s,  K a2 - B' c2 = F2,  with s_j = int conj(phihat_j) That / Lambda0 d^2k/(2 pi)^2 and
# That = Qhat + K0hat K2hat / N.  Only the tilt force W2 = -g ell.a2 is needed, so the sources enter as g int (eta_adj Q + h K2) dA,
# where eta_adj is the static surface under the adjoint load and h = (U d/dx - 2 nu laplacian) eta_adj / N.  K2 is a divergence
# plus the surge term and is integrated by parts, which keeps its edge singularity integrable.

"""
Wavenumber nodes for the inverse transforms, 8-point Gauss panels. The wave poles move with the angle through the Doppler
shift and lie about 10 rad/m off the real axis at 80 Hz (Im Lambda / (d Re Lambda / dq)), so the band `poles = (lo, hi)`
gets 8 rad/m panels; 15 rad/m up to the capillary scale, then `coarse`.
"""
function _q_nodes(poles, qmax, coarse)
    qs = Float64[]; ws = Float64[]
    lo = 0.0
    while lo < qmax - 1e-9
        inband = poles[1] <= lo < poles[2]
        step = inband ? 8.0 : (lo < max(2 * poles[2], 600.0) ? 15.0 : coarse)
        hi = min(lo + step, qmax)
        !inband && lo < poles[1] && (hi = min(hi, poles[1]))
        _add_panel!(qs, ws, lo, hi, _GL8)
        lo = hi
    end
    return qs, ws
end

"""
Fields f(x, y) = int fhat(q, phi) e^{ik.x} d^2k / (2 pi)^2 at the points `(x, y)`, for transforms fhat that are even or odd in k_y.
`spec!(vals, q, phi, phat)` fills the field transforms at one wavenumber from the transforms `phat` of the pressure basis;
`odd[f]` marks the fields odd in y. The angular dependence is expanded in harmonics 0..mmax and inverted by Hankel transforms.
"""
function _fields(p::Params, B::PBasis, spec!, odd, x, y; poles, qmax, coarse, mmax = 16, nphi = 3mmax ÷ 2)
    qs, ws = _q_nodes(poles, qmax, coarse)
    nf = length(odd); nq = length(qs)
    E = zeros(ComplexF64, mmax + 1, nq, nf)
    row = zeros(ComplexF64, length(B)); vals = zeros(ComplexF64, nf)
    Jt = zeros(max(maximum(max.(B.n .+ 1, B.m)), mmax) + 1)
    for ip in 1:nphi
        phi = pi * (ip - 0.5) / nphi
        r = sqrt(p.a^2 * cos(phi)^2 + p.b^2 * sin(phi)^2)
        cb = _ray_coeffs(B, atan(p.b * sin(phi), p.a * cos(phi)))
        cm = [(m == 0 ? 1 : 2) / nphi * cos(m * phi) for m in 0:mmax]
        sm = [2 / nphi * sin(m * phi) for m in 0:mmax]
        for (i, q) in enumerate(qs)
            _fill!(row, B, p.a, p.b, q * r, cb, Jt)
            spec!(vals, q, phi, row)
            for f in 1:nf, m in 0:mmax
                E[m+1, i, f] += (odd[f] ? sm[m+1] : cm[m+1]) * vals[f]
            end
        end
    end
    return _invert(E, qs, ws, odd, x, y)
end

"""
Inverse Hankel transforms of the angular harmonics `E[m, q, field]` at the points. The radial sums are shared by equal radii
and done as matrix products, `block` radii at a time.
"""
function _invert(E::Array{ComplexF64,3}, qs, ws, odd, x, y; block = 32)
    nm, nq, nf = size(E)
    r = hypot.(x, y)
    radii = unique(round.(r; sigdigits = 12))
    index = Dict(v => k for (k, v) in enumerate(radii))
    # G[q, field, m] = i^m E q w / (2 pi), split into real and imaginary parts
    G = [im^(m - 1) * E[m, i, f] * qs[i] * ws[i] / (2pi) for i in 1:nq, f in 1:nf, m in 1:nm]
    Gr, Gi = real.(G), imag.(G)
    V = zeros(ComplexF64, length(radii), nf, nm)
    J = zeros(block, nq, nm); Jm = zeros(nm)
    Vr = zeros(block, nf); Vi = zeros(block, nf)
    for first_ in 1:block:length(radii)
        ks = first_:min(first_ + block - 1, length(radii))
        for (row, k) in enumerate(ks), i in 1:nq
            _bessel_table!(Jm, nm - 1, qs[i] * radii[k])
            @inbounds for m in 1:nm
                J[row, i, m] = Jm[m]
            end
        end
        n = length(ks)
        for m in 1:nm
            Jv = view(J, 1:n, :, m)
            mul!(view(Vr, 1:n, :), Jv, view(Gr, :, :, m))
            mul!(view(Vi, 1:n, :), Jv, view(Gi, :, :, m))
            @views V[ks, :, m] .= complex.(Vr[1:n, :], Vi[1:n, :])
        end
    end
    out = zeros(ComplexF64, length(x), nf)
    for k in eachindex(x)
        row = index[round(r[k]; sigdigits = 12)]; th = atan(y[k], x[k])
        for m in 1:nm
            s_, c_ = sincos((m - 1) * th)
            for f in 1:nf
                out[k, f] += V[row, f, m] * (odd[f] ? s_ : c_)
            end
        end
    end
    return out
end

"""Quadrature points on the half plane y > 0 around the raft, under it and out to where the static meniscus has decayed; weights count both halves."""
function _source_grid(p::Params; nr = 24, nt = 16)
    # ponytail: the meniscus is followed to at most 5 raft radii; only rafts much smaller than the capillary length need more
    rmax = min(1 + 8 * capillary_length(p) / min(p.a, p.b), 5.0)
    xg, wg = _gl(nr)
    x = Float64[]; y = Float64[]; w = Float64[]
    for (lo, hi) in ((0.0, 1.0), (1.0, rmax)), (xi, wi) in zip(xg, wg), it in 1:nt
        rho = lo + (hi - lo) * (xi + 1) / 2
        t = pi * (it - 0.5) / nt
        push!(x, p.a * rho * cos(t)); push!(y, p.b * rho * sin(t))
        push!(w, 2 * p.a * p.b * rho * (wi * (hi - lo) / 2) * (pi / nt))
    end
    return x, y, w, rmax * max(p.a, p.b)
end

"""First-order surface and velocity fields at z = 0 for the load `s.c`: columns eta, d eta/dx, phi_x, phi_y, phi_z, D phi_z."""
function first_order_fields(p::Params, B::PBasis, s, x, y, rmax; mmax = nothing)
    function spec!(v, q, phi, row)
        N = q * tanh(q * p.H); kx = q * cos(phi); ky = q * sin(phi)
        Om = s.omega - s.U * kx; K = im * Om + 2 * p.nu * q^2
        eta = -sum(s.c[j] * row[j] for j in eachindex(s.c)) / (p.rho * Lambda(p, q, phi, s.omega, s.U))
        v[1] = eta; v[2] = im * kx * eta
        v[3] = im * kx * K * eta / N; v[4] = im * ky * K * eta / N
        v[5] = K * eta; v[6] = im * Om * K * eta
    end
    roots = vcat(real_roots(p, 0.0, s.omega, s.U), real_roots(p, pi, s.omega, s.U))
    poles = isempty(roots) ? (0.0, 0.0) : (max(minimum(roots) - 10, 0.0), maximum(roots) + 10)
    odd = (false, false, false, true, false, false)
    # waves radiated by a source of size a have angular harmonics up to about k a
    mmax === nothing && (mmax = isempty(roots) ? 16 : max(16, ceil(Int, maximum(roots) * max(p.a, p.b))))
    return _fields(p, B, spec!, odd, x, y; poles = poles, qmax = 400 / min(p.a, p.b), coarse = 2pi / rmax, mmax = mmax)
end

"""Adjoint fields of the pressure-basis vector `lambda` at speed U: columns eta_adj, h, dh/dx, dh/dy (all real)."""
function adjoint_fields(p::Params, B::PBasis, lambda, U, x, y, rmax)
    function spec!(v, q, phi, row)
        N = q * tanh(q * p.H); kx = q * cos(phi); ky = q * sin(phi)
        eta = sum(lambda[j] * row[j] for j in eachindex(lambda)) / (p.g + p.sigma * q^2 / p.rho)
        h = (im * U * kx + 2 * p.nu * q^2) * eta / N
        v[1] = eta; v[2] = h; v[3] = im * kx * h; v[4] = im * ky * h
    end
    odd = (false, false, false, true)
    return real.(_fields(p, B, spec!, odd, x, y; poles = (0.0, 0.0), qmax = 400 / min(p.a, p.b), coarse = 2pi / rmax))
end

"""int (eta_adj Q + h K2) dA for the first-order solution `s` and the adjoint load `lambda`."""
function source_integral(p::Params, B::PBasis, s, lambda)
    x, y, w, rmax = _source_grid(p)
    F = first_order_fields(p, B, s, x, y, rmax)
    A = adjoint_fields(p, B, lambda, s.U, x, y, rmax)
    total = 0.0
    for k in eachindex(x)
        eta, etax, phix, phiy, phiz, Dphiz = ntuple(j -> F[k, j], 6)
        Q = 0.25 * (abs2(phix) + abs2(phiy) + abs2(phiz)) + 0.5 * real(conj(eta) * Dphiz) - 0.5 * real(conj(s.U1) * phix)
        mx = 0.5 * real(conj(eta) * phix); my = 0.5 * real(conj(eta) * phiy)
        u = 0.5 * real(conj(s.U1) * etax)
        total += w[k] * (A[k, 1] * Q - A[k, 3] * mx - A[k, 4] * my - A[k, 2] * u)
    end
    return total
end
