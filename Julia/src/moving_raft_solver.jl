# Harmonic problem of the moving-raft model (steps 2 and 4 of the closed problem).
# Everything is assembled in units with rho = L = omega = 1; `MovingRaftParams` holds SI values.
# See docs/moving_raft/design.md.

abstract type Motor end

"""
    PointMotor(; Fn = 0, Ft = 0, C = 0, xi_m = 0, width = 0.01, m_p = 0)

Point loads at `xi_m`, spread over a Gaussian of standard deviation `width` (m): normal load
`Fn` (N, positive downward), tangential load `Ft` (N) and couple `C` (N m). `m_p` is a point mass
added to the raft mass per length at the same place. The normal load turns with the raft, as in
the paper; with `vertical = true` it keeps the laboratory vertical direction, which adds the mean
tangential force `-<f eta_xi>` that cancels its horizontal component (an internal motor, see [`Orbit`](@ref)).
"""
Base.@kwdef struct PointMotor <: Motor
    Fn::ComplexF64 = 0.0
    Ft::ComplexF64 = 0.0
    C::ComplexF64 = 0.0
    xi_m::Float64 = 0.0
    width::Float64 = 0.01
    m_p::Float64 = 0.0
    vertical::Bool = false
end

"""
    Orbit(; m_p, xi_m, s_t, s_n, width)

Internal mass `m_p` orbiting at `xi_m` with complex tangential and normal offsets `s_t`, `s_n`
(m). The loads are `f = -m_p w^2 s_n`, `f_t1 = m_p w^2 s_t`, `chi = -m_p g s_t`.
"""
Base.@kwdef struct Orbit <: Motor
    m_p::Float64 = 0.0
    xi_m::Float64 = 0.0
    s_t::ComplexF64 = 0.0 + 0.0im
    s_n::ComplexF64 = 0.0 + 0.0im
    width::Float64 = 0.01
end

"""
    MovingRaftParams

SI parameters of the moving raft. `U` is the mean speed (m/s, positive toward +x). `N` is the
axial force: `:self_propelled` (`sigma d`, the harmonic closure of the self-propelled regime),
`:tethered` (zero, the model of the tethered paper), or a number in N. `H = nothing` uses the
deep-water rule `H = deep_X / min(k1, 2/L)`. `motor` is a [`PointMotor`](@ref) or an
[`Orbit`](@ref). `regime` is `:self_propelled` (mean balance with no applied force) or `:driven`
(applied steady force `Fa`); `c_P` scales the Blasius friction and `Fx1` is a first-order
horizontal load. Numerical parameters: `n` nodes on the raft (odd), `ell` the half length of the
computed domain in units of `L` (`nothing`: `max(H/L, 3)`), `Nz` vertical nodes (geometric spacing
growth `z_growth`; `nothing` chooses it so that the surface spacing resolves the shortest outgoing wave, `1` is uniform), `ooa` the finite-difference order.
"""
Base.@kwdef struct MovingRaftParams{T<:Real}
    rho::T = 1000.0
    nu::T = 1e-6
    sigma::T = 72.2e-3
    g::T = 9.81
    H::Union{Nothing,T} = nothing
    deep_X::T = 4.5
    L::T = 0.05
    d::T = 0.03
    lambda::Union{T,Vector{T}} = 0.052
    EI::Union{T,Vector{T}} = 3.0e9 * 3e-2 * 9e-4^3 / 12
    Cv::T = 0.0
    omega::T = 2pi * 80.0
    motor::Motor = PointMotor()
    N::Union{Symbol,T} = :self_propelled
    U::T = 0.0
    regime::Symbol = :self_propelled     # or :driven (steady applied force Fa, speed U0 from D(U0) = Fa)
    Fa::T = 0.0
    c_P::T = 1.0                         # calibration factor of the Blasius friction
    Fx1::ComplexF64 = 0.0 + 0.0im                # first-order horizontal load (N)
    ooa::Int = 4
    n::Int = 81
    ell::Union{Nothing,T} = nothing
    Nz::Int = 60
    sponge::T = 0.0                      # peak relaxation rate gamma/omega of the absorbing layers (0: none)
    sponge_start::T = 0.5                # layers start at this fraction of the free half-width
    z_growth::Union{Nothing,T} = nothing
    x_refine::T = 1.0                    # free-surface spacing next to the contact lines, as a fraction of the raft spacing (1: uniform)
    corner_radius::T = 0.12              # defect correction of the contact-line corner within this radius (units of L; 0: off)
end

# ---------------------------------------------------------------- dispersion relation

"Real roots of `w = U k + s Omega(|k|)` (`w = 1` by default; `w = 0` for the steady pattern), `s = +-1`, with the branch slope (units rho = L = omega = 1)."
function _real_roots(U, g, sigma, H; w = 1.0)
    Om(k) = sqrt((g * abs(k) + sigma * abs(k)^3) * tanh(abs(k) * H))
    dOm(k) = ForwardDiff.derivative(Om, k)
    wb(k, s) = U * k + s * Om(k)
    dwb(k, s) = U + s * dOm(abs(k)) * sign(k)
    K = 10.0 * max(1.0, g, 1 / sqrt(sigma + eps()))
    while Om(K) - abs(U) * K - 1.0 <= 0
        K *= 2
    end
    pos = exp10.(range(-6, log10(K); length = 4000))
    ks = vcat(-reverse(pos), pos)
    roots = Tuple{Float64,Float64}[]
    for s in (+1, -1)
        f(k) = wb(k, s) - w
        for i in 1:(length(ks) - 1)
            a, b = ks[i], ks[i + 1]
            fa, fb = f(a), f(b)
            fa * fb > 0 && continue
            for _ in 1:200
                m = (a + b) / 2
                fm = f(m)
                (fa * fm <= 0) ? (b = m) : (a = m; fa = fm)
            end
            k = (a + b) / 2
            push!(roots, (k, dwb(k, s)))
        end
    end
    return roots
end

"""
    outgoing_roots(U, g, sigma, nu, H)

Viscous-corrected outgoing wavenumbers `(kR, kL)` kept at the right (`omega_b' < 0`) and left
(`omega_b' > 0`) ends, for `e^{i(t + k xi)}`, in units `rho = L = omega = 1`.
"""
function outgoing_roots(U, g, sigma, nu, H; w = 1.0)
    roots = _real_roots(U, g, sigma, H; w = w)
    corr(k, s) = k - 2im * nu * k^2 / s
    kR = [corr(k, s) for (k, s) in roots if s < 0]
    kL = [corr(k, s) for (k, s) in roots if s > 0]
    return kR, kL
end

"Minimum phase speed of gravity-capillary waves on depth `H` (units rho = L = omega = 1)."
function _cmin(g, sigma, H)
    c(k) = sqrt((g + sigma * k^2) * tanh(k * H) / k)
    ks = exp10.(range(-4, 4; length = 20000))
    return minimum(c.(ks))
end

# ---------------------------------------------------------------- scaling

"Dimensionless parameters (rho = L = omega = 1)."
function nondim(p::MovingRaftParams)
    L, w, rho = p.L, p.omega, p.rho
    k1 = real(dispersion_k(p.omega, p.g, one(p.g), p.nu, p.sigma, p.rho; deep = true))
    H = isnothing(p.H) ? p.deep_X / min(k1, 2 / L) / L : p.H / L
    return (g = p.g / (w^2 * L), sigma = p.sigma / (rho * w^2 * L^3), nu = p.nu / (w * L^2),
            H = H, U = p.U / (w * L), d = p.d / L, Cv = p.Cv / (rho * w * L^6),
            EI = (p.EI isa AbstractVector ? p.EI : fill(p.EI, p.n)) ./ (rho * w^2 * L^6),
            lam = (p.lambda isa AbstractVector ? p.lambda : fill(p.lambda, p.n)) ./ (rho * L^2))
end

# ---------------------------------------------------------------- the linear system

_fdm(n, q, ooa) = getNonCompactFDmatrix(n, 1.0, q, ooa)

"Finite-difference weights of the `q`-th derivative at `x0` on the nodes `xw`."
function _fw(xw::AbstractVector{<:Real}, x0::Real, q::Int)
    m = length(xw)
    V = [(xw[j] - x0)^k / factorial(k) for k in 0:(m - 1), j in 1:m]
    rhs = zeros(m); rhs[q + 1] = 1.0
    return V \ rhs
end

"Trapezoid weights on nonuniform nodes."
function _trapw(x)
    w = zeros(length(x))
    for k in 1:(length(x) - 1)
        h = x[k + 1] - x[k]; w[k] += h / 2; w[k + 1] += h / 2
    end
    return w
end

"""
    _xgrid(p, ell)

Uniform surface nodes `xi` (units of `L`, spacing `1/(n-1)`), the raft on `[-1/2, 1/2]`, and the indices
`iL`, `iR` of the contact nodes. The last free node on each side lies at `ell` or just beyond.
"""
function _xgrid(p::MovingRaftParams, ell)
    n = p.n
    dx0 = 1 / (n - 1)
    xr = collect(range(0, 1; length = n)) .- 0.5
    if p.x_refine >= 1
        Nf = ceil(Int, (ell - 0.5) / dx0)
        xf = 0.5 .+ dx0 .* (1:Nf)
    else
        # geometric growth (factor 1.25) from x_refine * dx0 at the contact line to dx0
        xf = Float64[]; xcur = 0.5; sp = p.x_refine * dx0
        while xcur < ell
            xcur += sp; push!(xf, xcur); sp = min(dx0, 1.25 * sp)
        end
        Nf = length(xf)
    end
    xi = vcat(-reverse(xf), xr, xf)
    return xi, Nf + 1, Nf + n
end

"Entries `(columns, values)` of row `i` from the transpose `Mt = sparse(transpose(M))` (row access of a CSC matrix without indexing)."
_rz(Mt, i) = (r = nzrange(Mt, i); (rowvals(Mt)[r], nonzeros(Mt)[r]))

"""
    _D(x, q, ooa)

`q`-th derivative matrix on the (possibly nonuniform) nodes `x`, with the same stencil windows as
`getNonCompactFDmatrix`: centred windows in the interior and one-sided windows of `ooa + q` points
at the ends. Weights solve the moment equations on the actual node positions.
"""
function _D(x::AbstractVector{<:Real}, q::Int, ooa::Int)
    N = length(x)
    ooa_eff = isodd(ooa) ? ooa + 1 : ooa
    s = ooa_eff + q
    sC = iseven(q) ? s - 1 : s
    N < s && throw(ArgumentError("Not enough grid points for the specified order of accuracy."))
    U = (sC - 1) ÷ 2
    rows, cols, vals = Int[], Int[], Float64[]
    weights(win, xi) = _fw(x[win], xi, q)
    for i in 1:N
        if i <= U
            win = 1:s
        elseif i > N - U
            win = (N - s + 1):N
        else
            win = (i - U):(i + U)
        end
        w = weights(win, x[i])
        append!(rows, fill(i, length(win))); append!(cols, collect(win)); append!(vals, w)
    end
    return sparse(rows, cols, vals, N, N)
end

"""
Vertical stretching so that the surface spacing resolves the shortest outgoing wave (`2 pi / kmax / 24`
at the surface, where the potential decays like `exp(kmax z)`); `nothing` when the uniform spacing
already does.
"""
function _auto_z_growth(H, Nz, kmax)
    dzs = 2pi / kmax / 24
    dz0 = H / (Nz - 1)
    dzs >= dz0 && return nothing
    f(b) = H * b / expm1(b) / (Nz - 1)
    lo, hi = 1e-8, 40.0
    f(hi) > dzs && return exp(hi / (Nz - 1))
    for _ in 1:80
        mid = (lo + hi) / 2
        f(mid) > dzs ? (lo = mid) : (hi = mid)
    end
    return exp((lo + hi) / 2 / (Nz - 1))
end

"Chain coefficients `(E, c_a, c_b)`: `u_b = E u_a + c_a q_a + c_b q_b` for `(1 - |U| d/dxi... )`, see text."
function _chain_coeffs(beta, h)
    x = beta * h
    E = exp(-im * x)
    if abs(x) < 0.3
        f0 = sum((-im * x)^m / factorial(m + 1) for m in 0:16)
        f1 = sum((-im * x)^m / (factorial(m) * (m + 1) * (m + 2)) for m in 0:16)
    else
        f0 = (1 - E) / (im * x)
        f1 = f0 - (1 - E * (1 + im * x)) / (im * x)^2
    end
    return E, x * (f0 - f1), x * f1
end

"Embed a segment matrix acting on nodes `nodes` into an `Nx x Nx` matrix, keeping only rows `rows`."
function _embed(Dseg, nodes, rows, Nx)
    r, c, v = findnz(Dseg)
    keep = [nodes[ri] in rows for ri in r]
    return sparse(nodes[r[keep]], nodes[c[keep]], v[keep], Nx, Nx)
end

"Coefficients of `prod_j (d - i k_j)` in powers of `d`."
function _polycoef(ks)
    c = ComplexF64[1.0]
    for k in ks
        new = zeros(ComplexF64, length(c) + 1)
        new[2:end] .+= c
        new[1:(end - 1)] .-= (im * k) .* c
        c = new
    end
    return c
end

"""
    assemble_harmonic(p)

Sparse system of the harmonic problem, in units `rho = L = omega = 1`. Unknowns: `phi` and `phi_z`
on the grid, `u`, `w`, `eta` on the surface (`eta = u + W`, with `u = G phi_z` and
`W = 2 nu G d_xixi u`, `G` the causal inverse of `i - U d_xi`) and `M` on the raft.
"""
function assemble_harmonic(p::MovingRaftParams; steady::Bool = false, mean = nothing)
    nd = nondim(p)
    (; g, sigma, nu, H, U, d) = nd
    ooa, n = p.ooa, p.n
    isodd(n) || throw(ArgumentError("n must be odd so that the raft edges are grid nodes"))
    wavy = false
    if steady
        U == 0 && error("assemble_harmonic(steady = true) needs U != 0; use solve_static for U = 0")
        if abs(U) < _cmin(g, sigma, H)
            kR = kL = ComplexF64[]
        else
            abs(U) < sqrt(g * H) || error("steady problem: |U| >= sqrt(g H) (long-wave critical speed) is not supported")
            # steady wave pattern: a +-k pair (the field is real) of capillary waves upstream and of gravity waves downstream
            kR, kL = outgoing_roots(U, g, sigma, nu, H; w = 0.0)
            (length(kR) == 2 && length(kL) == 2) || error("steady problem: expected one +-k pair of steady waves on each side")
            wavy = true
        end
    else
        kR, kL = outgoing_roots(U, g, sigma, nu, H)
        (isempty(kR) || isempty(kL)) && error("no outgoing wave on one side: outside the verified range")
    end
    iom = steady ? 0.0im : 1.0im
    ell = isnothing(p.ell) ? max(H, 3.0) : p.ell
    xi, iL, iR = _xgrid(p, ell)
    Nx = length(xi)
    # absorbing layers: i omega -> i omega + gamma(xi) in the surface conditions, cubic ramp
    xa = 0.5 + (ell - 0.5) * p.sponge_start
    gam = [(steady && !wavy) ? 0.0 : p.sponge * clamp((abs(x) - xa) / (ell - xa), 0.0, 1.0)^3 for x in xi]
    nr = n
    Nz = p.Nz
    zg = p.z_growth
    if isnothing(zg) && (!steady || wavy)
        zg = _auto_z_growth(H, Nz, maximum(abs.(real.(vcat(kR, kL)))))
    end
    if isnothing(zg) || zg == 1
        z = collect(range(-H, 0; length = Nz))
        hv0 = fill(H / (Nz - 1), Nz)
        zfac = 0.0
    else
        beta = (Nz - 1) * log(zg)
        zeta = range(0, 1; length = Nz)
        z = collect(-H .* (exp.(beta .* (1 .- zeta)) .- 1) ./ (exp(beta) - 1))
        hv0 = collect(H * beta / (exp(beta) - 1) .* exp.(beta .* (1 .- zeta)) ./ (Nz - 1))
        zfac = beta / (Nz - 1)
    end
    NP = Nx * Nz
    Ntot = 2NP + 3Nx + nr
    ph(ix, iz) = (ix - 1) * Nz + iz
    pz(ix, iz) = NP + (ix - 1) * Nz + iz
    iu(ix) = 2NP + ix
    iw(ix) = 2NP + Nx + ix
    ie(ix) = 2NP + 2Nx + ix
    im_(j) = 2NP + 3Nx + j

    Ti = Int[]; Tj = Int[]; Tv = ComplexF64[]
    add!(r, c, v) = (v == 0 || (push!(Ti, r); push!(Tj, c); push!(Tv, ComplexF64(v))); nothing)
    b = zeros(ComplexF64, Ntot)

    # surface derivative operators, each Nx x Nx
    Lf, Rf = 1:iL, iR:Nx
    emb(q, seg) = seg == :Lf ? _embed(_D(xi[Lf], q, ooa), collect(Lf), 1:(iL - 1), Nx) :
                  seg == :Rf ? _embed(_D(xi[Rf], q, ooa), collect(Rf), (iR + 1):Nx, Nx) :
                  seg == :raft ? _embed(_D(xi[iL:iR], q, ooa), collect(iL:iR), iL:iR, Nx) :
                  _embed(_D(xi, q, ooa), collect(1:Nx), 1:Nx, Nx)
    Df1 = emb(1, :Lf) + emb(1, :Rf); Df2 = emb(2, :Lf) + emb(2, :Rf)
    Dr1 = emb(1, :raft); Dr2 = emb(2, :raft)
    Da1 = emb(1, :all); Da2 = emb(2, :all)
    # one-sided outer slopes at the contact nodes (free-side stencils)
    # one-sided slope of the free surface at the contact nodes: three points. The surface next to a contact line contains
    # y^2 log|y| (appendix, contact-line corner), for which this stencil has error O(h) without the logarithm and a small constant
    # (at U = 0 there is no corner, c = 0, and the higher-order stencil is kept)
    Lout = _embed(_D(xi[Lf], 1, ooa), collect(Lf), iL:iL, Nx)
    Rout = _embed(_D(xi[Rf], 1, ooa), collect(Rf), iR:iR, Nx)
    if U != 0
        L3 = (iL - 2):iL; R3 = iR:(iR + 2)
        Lout = _embed(_D(xi[L3], 1, 2), collect(L3), iL:iL, Nx)
        Rout = _embed(_D(xi[R3], 1, 2), collect(R3), iR:iR, Nx)
    end
    Ix = sparse(1.0I, Nx, Nx)

    # ---- loads on the raft
    mot = p.motor
    Fn, Ft, Cc, xim, wdt, mp = mot isa Orbit ?
        (-mot.m_p * p.omega^2 * mot.s_n, mot.m_p * p.omega^2 * mot.s_t, -mot.m_p * p.g * mot.s_t,
         mot.xi_m, mot.width, mot.m_p) : (mot.Fn, mot.Ft, mot.C, mot.xi_m, mot.width, mot.m_p)
    gl = gaussian_load(xim / p.L, wdt / p.L, xi[iL:iR])
    fvec = ComplexF64.(Fn / (p.rho * p.omega^2 * p.L^4) .* gl)
    cvec = ComplexF64.(Cc / (p.rho * p.omega^2 * p.L^5) .* gl)
    lam = nd.lam .+ mp / (p.rho * p.L^3) .* gl
    Nax = p.N === :self_propelled ? p.sigma * p.d : p.N === :tethered ? 0.0 : Float64(p.N)
    Nnd = Nax / (p.rho * p.omega^2 * p.L^4)
    cfull = zeros(ComplexF64, Nx); cfull[iL:iR] .= cvec
    chi_x = (Dr1 * cfull)[iL:iR]

    # ---- phi block (rows 1..NP)
    ksR, ksL = kR, kL
    function radiation!(ix, iz, ks, side)
        c = _polycoef(ks)
        row = ph(ix, iz)
        for q in 0:(length(c) - 1)
            s = q + ooa
            st = side == :right ? collect(-(s - 1):0) : collect(0:(s - 1))
            w = q == 0 ? Float64.(st .== 0) : _fw(xi[ix .+ st], xi[ix], q)
            for (m, off) in enumerate(st)
                add!(row, ph(ix + off, iz), c[q + 1] * w[m])
            end
        end
    end
    _, Dzz1 = getNonCompactFDmatrix2D(Nx, Nz, 1.0, 1.0, 2, ooa)
    _, Dz1 = getNonCompactFDmatrix2D(Nx, Nz, 1.0, 1.0, 1, ooa)
    hv = repeat(hv0, Nx)
    Dxx = kron(_D(xi, 2, ooa), sparse(1.0I, Nz, Nz))
    Lap = Dxx + Diagonal(1 ./ hv .^ 2) * (Dzz1 + zfac * Dz1)
    Lap_t = sparse(transpose(Lap)); Dz1_t = sparse(transpose(Dz1))
    for ix in 1:Nx, iz in 1:Nz
        row = ph(ix, iz)
        out_edge = U > 0 ? 1 : Nx
        if steady && ix == out_edge && iz == Nz - 1
            add!(row, ph(1, 1), 1.0)       # gauge phi_s(-ell, -H) = 0 replaces one (dependent) Neumann row
        elseif steady && !wavy && ix == out_edge && iz == Nz - 2
            add!(row, ie(out_edge), 1.0)   # eta_s = 0 at the outflow end; with the Neumann rows it is a flux balance
        elseif ix == 1
            radiation!(ix, iz, steady ? vcat(0.0, ksL) : ksL, :left)
        elseif ix == Nx
            radiation!(ix, iz, steady ? vcat(0.0, ksR) : ksR, :right)
        elseif iz == 1
            add!(row, pz(ix, iz), 1.0)
        elseif iz < Nz
            cols, vals = _rz(Lap_t, row)
            for (c, v) in zip(cols, vals)
                add!(row, c, v)
            end
        end
    end
    # surface rows: K phi = i phi - U phi_xi - 2 nu phi_xixi on the top row
    Kf = iom * Ix - U * Df1 - 2nu * Df2
    Kr = iom * Ix - U * Dr1 - 2nu * Dr2
    topcols(ix) = ph(ix, Nz)
    for ix in 2:(Nx - 1)
        row = ph(ix, Nz)
        if ix < iL || ix > iR
            cs, vs = findnz(Kf[ix, :])
            for (c, v) in zip(cs, vs); add!(row, topcols(c), v); end
            gam[ix] != 0 && add!(row, topcols(ix), gam[ix])
            add!(row, ie(ix), g)
            cs, vs = findnz(Df2[ix, :])
            for (c, v) in zip(cs, vs); add!(row, ie(c), -sigma * v); end
            isnothing(mean) || (b[row] = -mean.Q[ix])
        elseif iL < ix < iR
            j = ix - iL + 1
            # -lam eta + M'' - N eta'' + d (K phi + g eta) = -f - chi'
            add!(row, ie(ix), (steady ? 0.0 : -lam[j]) + d * g)
            cs, vs = findnz(Dr2[ix, :])
            for (c, v) in zip(cs, vs)
                add!(row, im_(c - iL + 1), v)
                add!(row, ie(c), -Nnd * v)
            end
            cs, vs = findnz(Kr[ix, :])
            for (c, v) in zip(cs, vs); add!(row, topcols(c), d * v); end
            b[row] = isnothing(mean) ? (steady ? -lam[j] * g : -fvec[j] - chi_x[j]) : -d * mean.Q[ix] + mean.R[j]
        end
    end
    # shear conditions at the contact nodes: M_xi - N eta_xi(raft) + chi + sigma d eta_xi(outer) = 0
    for (ix, out) in ((iL, Lout), (iR, Rout))
        row = ph(ix, Nz)
        cs, vs = findnz(Dr1[ix, :])
        for (c, v) in zip(cs, vs)
            add!(row, im_(c - iL + 1), v)
            add!(row, ie(c), -Nnd * v)
        end
        cs, vs = findnz(out[ix, :])
        for (c, v) in zip(cs, vs); add!(row, ie(c), sigma * d * v); end
        b[row] = steady ? 0.0 : -cvec[ix == iL ? 1 : nr]
    end

    # ---- phi_z block: (Dz phi)_p - h_p phi_z,p = 0
    for ix in 1:Nx, iz in 1:Nz
        row = pz(ix, iz)
        cs, vs = _rz(Dz1_t, ph(ix, iz))
        for (c, v) in zip(cs, vs); add!(row, c, v); end
        add!(row, pz(ix, iz), -hv0[iz])
    end

    # ---- surface chains u = G phi_z, w = G u_xixi
    inflow = U > 0 ? Nx : (U < 0 ? 1 : 0)
    if U == 0
        for ix in 1:Nx
            add!(iu(ix), iu(ix), im + gam[ix]); add!(iu(ix), pz(ix, Nz), -1.0)
            add!(iw(ix), iw(ix), im + gam[ix])
            cs, vs = findnz(Da2[ix, :])
            for (c, v) in zip(cs, vs); add!(iw(ix), iu(c), -2nu * v); end
        end
    else
        beta = 1 / abs(U)
        step = U > 0 ? -1 : 1              # marching direction, from the inflow end
        for ix in 1:Nx
            if ix == inflow
                if steady && !wavy
                    add!(iu(ix), iu(ix), 1.0)         # eta_s = 0 at the inflow end
                    isnothing(mean) || (b[iu(ix)] = -mean.Q[ix] / g)   # mean problem: local set-down g eta_2 = -Q at the inflow end
                else
                    # product condition on eta at the inflow end: the fluid that enters carries only
                    # the outgoing waves (a frozen-pattern component would violate it)
                    c = _polycoef(steady ? vcat(0.0, U > 0 ? kR : kL) : (U > 0 ? kR : kL))
                    side = U > 0 ? :right : :left
                    for q in 0:(length(c) - 1)
                        s_ = q + ooa
                        st = side == :right ? collect(-(s_ - 1):0) : collect(0:(s_ - 1))
                        wq = q == 0 ? Float64.(st .== 0) : _fw(xi[ix .+ st], xi[ix], q)
                        for (m, off) in enumerate(st)
                            add!(iu(ix), ie(ix + off), c[q + 1] * wq[m])
                        end
                    end
                end
                add!(iw(ix), iw(ix), 1.0)
            else
                ia = ix - step                  # upstream node a, current node b = ix
                hloc = abs(xi[ix] - xi[ia])
                E, ca, cb = steady ? (1.0 + 0im, hloc * beta / 2, hloc * beta / 2) : _chain_coeffs(beta, hloc)
                add!(iu(ix), iu(ix), 1.0); add!(iu(ix), iu(ia), -E)
                add!(iu(ix), pz(ia, Nz), -ca); add!(iu(ix), pz(ix, Nz), -cb)
                if steady
                    add!(iw(ix), iw(ix), 1.0); add!(iw(ix), iw(ia), -E)
                    cs, vs = findnz(Da2[ia, :])
                    for (c, v) in zip(cs, vs); add!(iw(ix), iu(c), -2nu * ca * v); end
                    cs, vs = findnz(Da2[ix, :])
                    for (c, v) in zip(cs, vs); add!(iw(ix), iu(c), -2nu * cb * v); end
                end
            end
        end
    end
    if U != 0
        # eta solves the kinematic condition K eta = (i - U d - 2 nu d^2) eta = phi_z directly, with
        # the product condition at the inflow end (row iu(inflow) above). Composing eta = (u + W) from
        # the chain is not usable here: the two-point exponential chain has a discrete symbol
        # (c_a z + c_b) / (1 - E z), z = e^{i k dx}, with |c_a| = |c_b|, i.e. a zero on the real k axis
        # at grid scale, so G^-1 has a real pole and the coupled system a spurious neutral mode; and
        # the truncation G + 2 nu G^2 d^2 has a zero next to the frozen pole, mirrored into the
        # wrong (growing toward the outflow) half plane. u stays the chain G phi_z (diagnostic), W = eta - u.
        # piecewise stencils: eta has a slope jump at the contact lines, so the raft nodes use raft-only
        # stencils, the free nodes one-sided free stencils and the contact nodes their average; a stencil across a contact line puts O(U [eta_xi]) errors
        # into the vertical velocity next to it
        Dk1 = Df1 + Dr1; Dk2 = Df2 + Dr2
        # at the contact nodes the kinematic row averages the raft-side and the free-side stencils: the fluid
        # there sees both slopes, and the average halves the O(h) error that the slope jump -U[eta_xi] puts in
        # the power and the thrust (measured: 4% to 2% drift of the motor power between n = 61 and 161)
        begin
            L1 = _embed(_D(xi[Lf], 1, ooa), collect(Lf), iL:iL, Nx); R1 = _embed(_D(xi[Rf], 1, ooa), collect(Rf), iR:iR, Nx)
            L2 = _embed(_D(xi[Lf], 2, ooa), collect(Lf), iL:iL, Nx); R2 = _embed(_D(xi[Rf], 2, ooa), collect(Rf), iR:iR, Nx)
            Dk1 = Matrix(Dk1); Dk2 = Matrix(Dk2)
            Dk1[iL, :] .= 0.5 .* (Dr1[iL, :] .+ L1[iL, :]); Dk1[iR, :] .= 0.5 .* (Dr1[iR, :] .+ R1[iR, :])
            Dk2[iL, :] .= 0.5 .* (Dr2[iL, :] .+ L2[iL, :]); Dk2[iR, :] .= 0.5 .* (Dr2[iR, :] .+ R2[iR, :])
            Dk1 = sparse(Dk1); Dk2 = sparse(Dk2)
        end
        for ix in 1:Nx
            if ix != inflow
                (steady ? gam[ix] != 0 && add!(ie(ix), ie(ix), gam[ix]) : add!(ie(ix), ie(ix), iom + gam[ix])); add!(ie(ix), pz(ix, Nz), -1.0)
                cs, vs = findnz(Dk1[ix, :]); for (c, v) in zip(cs, vs); add!(ie(ix), ie(c), -U * v); end
                cs, vs = findnz(Dk2[ix, :]); for (c, v) in zip(cs, vs); add!(ie(ix), ie(c), -2nu * v); end
            else
                add!(ie(ix), ie(ix), 1.0); add!(ie(ix), iu(ix), -1.0)   # u = eta at the inflow node
            end
            (isnothing(mean) || ix == inflow) || (b[ie(ix)] = -mean.K[ix])
            ix == inflow || (add!(iw(ix), iw(ix), 1.0); add!(iw(ix), ie(ix), -1.0); add!(iw(ix), iu(ix), 1.0))
        end
    else
        for ix in 1:Nx
            add!(ie(ix), ie(ix), 1.0); add!(ie(ix), iu(ix), -1.0); add!(ie(ix), iw(ix), -1.0)
        end
    end

    # ---- moment law
    for j in 1:nr
        row = im_(j)
        if j == 1 || j == nr
            add!(row, row, 1.0)
        else
            add!(row, row, 1.0)
            cs, vs = findnz(Dr2[iL + j - 1, :])
            for (c, v) in zip(cs, vs); add!(row, ie(c), -(nd.EI[j] + im * nd.Cv) * v); end
        end
    end

    # ---- contact-line corner: defect correction (Appendix `The contact-line corner`)
    # The potential contains c S(xi - xi_c, z) with S = Re(zeta log zeta)/pi and c = U (s_+ - s_-), the jump of the
    # surface datum. The discrete rows near the corner do not annihilate S; their residual times c is moved to the left
    # side as a coupling to the (linear) slopes that define c, so that the discrete system mimics phi = phi_smooth + c S.
    # applied to the harmonic problem only: the steady problem of the weight has slope jumps of order one, where the singular
    # part of eta (not included) is large and the correction worsened the agreement of the wave resistance with the radiated power
    if p.corner_radius > 0 && U != 0 && !steady
        A0 = sparse(Ti, Tj, Tv, Ntot, Ntot)
        rho_c = p.corner_radius
        for (ic, sraft, sfree, raft_right) in ((iL, Dr1, Lout, true), (iR, Dr1, Rout, false))
            Xs = zeros(ComplexF64, Ntot)
            Sg = zeros(Nz, Nx)
            for ix in 1:Nx, iz in 1:Nz
                x_ = xi[ix] - xi[ic]; zz = z[iz]
                r_ = hypot(x_, zz)
                r_ > 3rho_c && continue
                if r_ == 0
                    Sg[iz, ix] = 0.0; Xs[pz(ix, iz)] = 0.5
                else
                    th = atan(iz == Nz ? -0.0 : zz, x_)
                    Sg[iz, ix] = (x_ * log(r_) - zz * th) / pi
                    Xs[pz(ix, iz)] = -th / pi
                end
                Xs[ph(ix, iz)] = Sg[iz, ix]
            end
            res = A0 * Xs
            # slopes that define c = U (s_+ - s_-)
            cs_r, vs_r = findnz(sraft[ic, :]); cs_f, vs_f = findnz(sfree[ic, :])
            slope_cols = Pair{Int,ComplexF64}[]
            sgn_r = raft_right ? 1.0 : -1.0                      # raft slope is s_+ at the left contact line, s_- at the right one
            for (c, v) in zip(cs_r, vs_r); push!(slope_cols, c => U * sgn_r * v); end
            for (c, v) in zip(cs_f, vs_f); push!(slope_cols, c => -U * sgn_r * v); end
            for ix in 2:(Nx - 1), iz in 1:Nz
                ix == ic && iz == Nz && continue
                hypot(xi[ix] - xi[ic], z[iz]) <= rho_c || continue
                # rows: Laplace (1 < iz < Nz), phi-phi_z relation (all iz), surface dynamic rows (iz = Nz)
                for (row, isphi) in ((ph(ix, iz), true), (pz(ix, iz), false))
                    isphi && (iz == 1) && continue
                    r0 = res[row]
                    if isphi && iz == Nz
                        # surface dynamic row: exact value of K S at the node, coefficient 1 (free) or d (raft)
                        x_ = xi[ix] - xi[ic]
                        coef = (iL < ix < iR) ? d : 1.0
                        r0 -= coef * (iom * Sg[iz, ix] - U * (log(abs(x_)) + 1) / pi - 2nu / (pi * x_))
                    end
                    abs(r0) == 0 && continue
                    for (c, v) in slope_cols
                        add!(row, ie(c), -r0 * v)
                    end
                end
            end
        end
    end
    nrows = Ntot
    A = sparse(Ti, Tj, Tv, nrows, Ntot)
    return (A = A, b = b, nd = nd, Nx = Nx, Nz = Nz, NP = NP, xi = xi, z = z, iL = iL, iR = iR,
            nr = nr, lam = lam, Nnd = Nnd, fvec = fvec, cvec = cvec, kR = kR, kL = kL)
end

"""
    MovingRaftResult

Harmonic solution in SI units: `xi` (m), `eta`, `phi_top`, `phi_z_top` and `M` complex
amplitudes, `raft` the node indices of the raft, and the mean forces `F_T` (end-term identity),
`F_T_direct` (direct integral of the pressure and load times the slope), `F_T_pressure` (the same without the motor load, the definition of the tethered solver) and `F_t2`.
"""
struct MovingRaftResult{T<:Real}
    U::T
    xi::Vector{T}
    z::Vector{T}
    eta::Vector{Complex{T}}
    phi::Matrix{Complex{T}}
    phi_z::Matrix{Complex{T}}
    phi_top::Vector{Complex{T}}
    M::Vector{Complex{T}}
    p_raft::Vector{Complex{T}}
    raft::UnitRange{Int}
    F_T::T
    F_T_direct::T
    F_t2::T
    F_T_pressure::T
    kR::Vector{Complex{T}}
    kL::Vector{Complex{T}}
    system
end

"""
    solve_harmonic(p; keep_system = false)

Solve the harmonic problem at the mean speed `p.U` and evaluate the mean thrust.
"""
function solve_harmonic(p::MovingRaftParams{T}; keep_system::Bool = false) where {T}
    sys = assemble_harmonic(p)
    if abs(sys.nd.U) > 0.2 * _cmin(sys.nd.g, sys.nd.sigma, sys.nd.H)
        @warn "the mean thrust converges at first order in n; use extrapolated_thrust, or check its convergence in n" maxlog = 1
    end
    x = sys.A \ sys.b
    (; Nx, Nz, NP, iL, iR, nr, nd) = sys
    xr = sys.xi[iL:iR]
    wr = _trapw(xr)
    L, w, rho = p.L, p.omega, p.rho
    phi = reshape(x[1:NP], Nz, Nx)
    phiz = reshape(x[(NP + 1):(2NP)], Nz, Nx)
    eta = x[(2NP + 2Nx + 1):(2NP + 3Nx)]
    M = x[(2NP + 3Nx + 1):end]
    raft = iL:iR
    e = eta[raft]
    D1 = _D(xr, 1, p.ooa)
    D2 = _D(xr, 2, p.ooa)
    D3 = _D(xr, 3, p.ooa)
    e1, e2, e3 = D1 * e, D2 * e, D3 * e
    phit = phi[end, :]
    Dr1 = D1
    Dr2 = D2
    Kphi = im .* phit[raft] .- nd.U .* (Dr1 * phit[raft]) .- 2nd.nu .* (Dr2 * phit[raft])
    praft = -(Kphi .+ nd.g .* e)
    # outer slopes at the contact lines
    sL = _D(sys.xi[1:iL], 1, p.ooa)[end, :]' * eta[1:iL]
    sR = _D(sys.xi[iR:Nx], 1, p.ooa)[1, :]' * eta[iR:Nx]
    lam, sig, d = sys.lam, nd.sigma, nd.d
    N = sys.Nnd
    mot = p.motor
    # lab-vertical loads (internal motors): mean tangential reaction -<f eta_xi>, which cancels
    # the horizontal component of the load on the tilted raft
    vert = mot isa Orbit || mot.vertical
    Ft2 = vert ? -0.5 * sum(wr .* real.(sys.fvec .* conj.(e1))) : 0.0
    # (e1 is the slope and sys.fvec the normal load: Re(f conj(e1)) = Re(conj(f) e1))
    # contact-line term: -sigma d <s+^2>/2 + sigma d <s+ s->  - N <s-^2>/2 with s+- the outer and
    # raft-side slopes (N = sigma d gives the squared slope jump)
    cl(sout, sin_) = -0.25 * sig * d * abs2(sout) + 0.5 * sig * d * real(sout * conj(sin_)) - 0.25 * N * abs2(sin_)
    ends = 0.25 * (lam[end] * abs2(e[end]) - lam[1] * abs2(e[1])) + cl(sR, e1[end]) - cl(sL, e1[1])
    dl = D1 * lam
    dEI = D1 * nd.EI
    dN = zeros(nr)
    chi = sys.cvec
    S = -0.25 .* abs2.(e) .* dl .+ 0.25 .* abs2.(e2) .* dEI .- 0.25 .* abs2.(e1) .* dN .+
        0.5 .* real.(chi .* conj.(e2)) .+ 0.5 * nd.Cv .* imag.(e2 .* conj.(e3))
    Sint = sum(wr .* S)
    FT = Ft2 + ends + Sint
    fv = sys.fvec
    capl = 0.25 * sig * d * (abs2(sR) - abs2(sL))
    pressure = -0.5 * sum(wr .* real.((d .* praft) .* conj.(e1))) - capl
    direct = Ft2 - 0.5 * sum(wr .* real.((d .* praft .- fv) .* conj.(e1))) - capl
    Fs = rho * w^2 * L^4
    return MovingRaftResult{T}(p.U, sys.xi .* L, sys.z .* L, eta .* L,
                               phi .* (w * L^2), phiz .* (w * L), phit .* (w * L^2), M .* (rho * w^2 * L^5),
                               praft .* (rho * w^2 * L^2), raft, FT * Fs, direct * Fs, Ft2 * Fs, pressure * Fs,
                               Complex{T}.(sys.kR ./ L), Complex{T}.(sys.kL ./ L),
                               keep_system ? sys : nothing)
end

# ---------------------------------------------------------------- steady problem

"""
    SteadyResult

Steady response (omega = 0) in SI units: `eta` (m), `p_raft` (Pa), `M` (N m), the steady force
`F_s` of the thrust identity with the weight counted as a raft-fixed load, and the weight term
`W = -g int lambda eta_s' dxi`. `F_s + W` is the horizontal force of the steady pressure and of the
contact-line tension.
"""
struct SteadyResult{T<:Real}
    U::T
    xi::Vector{T}
    eta::Vector{T}
    p_raft::Vector{T}
    M::Vector{T}
    raft::UnitRange{Int}
    F_s::T
    W::T
    vertical_residual::T
    F_s_pressure::T      # F_s from the pressure integral on the raft (not grid-converged above c_min)
    R_wave::T            # wave resistance from the radiated wave power (0 below c_min)
    system
end

"""
Static problem at `U = 0` (no flow): `g eta - sigma eta'' = 0` outside, the loaded beam on the raft.
"""
function _assemble_static(p::MovingRaftParams)
    nd = nondim(p)
    (; g, sigma, H, d) = nd
    ooa, n = p.ooa, p.n
    isodd(n) || throw(ArgumentError("n must be odd so that the raft edges are grid nodes"))
    ell = isnothing(p.ell) ? max(H, 3.0) : p.ell
    xi, iL, iR = _xgrid(p, ell)
    Nx = length(xi)
    nr = n
    Ntot = Nx + nr
    Ti = Int[]; Tj = Int[]; Tv = ComplexF64[]
    add!(r, c, v) = (v == 0 || (push!(Ti, r); push!(Tj, c); push!(Tv, ComplexF64(v))); nothing)
    b = zeros(ComplexF64, Ntot)
    Df2 = _embed(_D(xi[1:iL], 2, ooa), collect(1:iL), 1:(iL - 1), Nx) +
          _embed(_D(xi[iR:Nx], 2, ooa), collect(iR:Nx), (iR + 1):Nx, Nx)
    Dr1 = _embed(_D(xi[iL:iR], 1, ooa), collect(iL:iR), iL:iR, Nx)
    Dr2 = _embed(_D(xi[iL:iR], 2, ooa), collect(iL:iR), iL:iR, Nx)
    Lout = _embed(_D(xi[1:iL], 1, ooa), collect(1:iL), iL:iL, Nx)
    Rout = _embed(_D(xi[iR:Nx], 1, ooa), collect(iR:Nx), iR:iR, Nx)
    lam = nd.lam .+ (p.motor isa Orbit ? p.motor.m_p : p.motor.m_p) / (p.rho * p.L^3) .*
          gaussian_load(p.motor.xi_m / p.L, p.motor.width / p.L, xi[iL:iR])
    Nnd = (p.N === :self_propelled ? p.sigma * p.d : p.N === :tethered ? 0.0 : Float64(p.N)) /
          (p.rho * p.omega^2 * p.L^4)
    im_(j) = Nx + j
    for ix in 1:Nx
        if ix == 1 || ix == Nx
            add!(ix, ix, 1.0)
        elseif ix < iL || ix > iR
            add!(ix, ix, g)
            cs, vs = findnz(Df2[ix, :]); for (c, v) in zip(cs, vs); add!(ix, c, -sigma * v); end
        elseif iL < ix < iR
            j = ix - iL + 1
            add!(ix, ix, d * g)
            cs, vs = findnz(Dr2[ix, :])
            for (c, v) in zip(cs, vs); add!(ix, im_(c - iL + 1), v); add!(ix, c, -Nnd * v); end
            b[ix] = -lam[j] * g
        end
    end
    for (ix, out) in ((iL, Lout), (iR, Rout))
        cs, vs = findnz(Dr1[ix, :])
        for (c, v) in zip(cs, vs); add!(ix, im_(c - iL + 1), v); add!(ix, c, -Nnd * v); end
        cs, vs = findnz(out[ix, :]); for (c, v) in zip(cs, vs); add!(ix, c, sigma * d * v); end
    end
    for j in 1:nr
        row = im_(j)
        add!(row, row, 1.0)
        if 1 < j < nr
            cs, vs = findnz(Dr2[iL + j - 1, :])
            for (c, v) in zip(cs, vs); add!(row, c, -nd.EI[j] * v); end
        end
    end
    return (A = sparse(Ti, Tj, Tv, Ntot, Ntot), b = b, nd = nd, Nx = Nx, xi = xi, iL = iL, iR = iR,
            nr = nr, lam = lam, Nnd = Nnd)
end

"""
    solve_steady(p; keep_system = false)

Steady problem at the mean speed `p.U` for `|U| < c_min` (case (i) of the derivation).
"""
function solve_steady(p::MovingRaftParams{T}; keep_system::Bool = false) where {T}
    static = p.U == 0
    sys = static ? _assemble_static(p) : assemble_harmonic(p; steady = true)
    x = sys.A \ sys.b
    (; Nx, iL, iR, nr, nd) = sys
    xr = sys.xi[iL:iR]
    wr = _trapw(xr)
    L, w, rho = p.L, p.omega, p.rho
    if static
        eta = real.(x[1:Nx]); M = real.(x[(Nx + 1):end])
        phit = zeros(Nx)
    else
        NP, Nz = sys.NP, sys.Nz
        eta = real.(x[(2NP + 2Nx + 1):(2NP + 3Nx)])
        M = real.(x[(2NP + 3Nx + 1):end])
        phit = real.(reshape(x[1:NP], Nz, Nx)[end, :])
    end
    e = eta[iL:iR]
    D1 = _D(xr, 1, p.ooa)
    D2 = _D(xr, 2, p.ooa)
    e1 = D1 * e
    Ks = -nd.U .* (D1 * phit[iL:iR]) .- 2nd.nu .* (D2 * phit[iL:iR])
    praft = -(Ks .+ nd.g .* e)
    sL = _D(sys.xi[1:iL], 1, p.ooa)[end, :]' * eta[1:iL]
    sR = _D(sys.xi[iR:Nx], 1, p.ooa)[1, :]' * eta[iR:Nx]
    lam, sig, d = sys.lam, nd.sigma, nd.d
    Fs = -sum(wr .* (d .* praft .- lam .* nd.g) .* e1) - 0.5 * sig * d * (sR^2 - sL^2)
    W = -nd.g * sum(wr .* lam .* e1)
    # vertical force balance: int (d p - lambda g) = -sigma d (s_R - s_L) (from the beam equation)
    vres = (sum(wr .* (d .* praft .- lam .* nd.g)) + sig * d * (sR - sL))
    Fscale = rho * w^2 * L^4
    Rw = 0.0
    if !static && abs(nd.U) >= _cmin(nd.g, nd.sigma, nd.H)
        Rw = _wave_resistance(p, sys.xi .* L, eta .* L, iL, iR)
        Fs_p = Fs * Fscale
        Fs = (-Rw - W * Fscale) / Fscale       # the resistance replaces the contact-line-sensitive pressure integral
    else
        Fs_p = Fs * Fscale
    end
    return SteadyResult{T}(p.U, sys.xi .* L, eta .* L, praft .* (rho * w^2 * L^2), M .* (rho * w^2 * L^5),
                           iL:iR, Fs * Fscale, W * Fscale, vres * Fscale, Fs_p, Rw, keep_system ? sys : nothing)
end

"""
Wave resistance `R = P / U` of the steady pattern above `c_min` (SI): `P = d sum_j E_j |U - c_g,j|` over the
capillary wave upstream and the gravity wave downstream, with `E_j = rho (g + sigma k^2 / rho) A_j^2 / 2`
per unit area. The amplitudes come from least-squares fits of `eta` on windows `0.3 L` to `1 L` from the raft.
"""
function _wave_resistance(p::MovingRaftParams, x, eta, iL, iR)
    L, U, g, rho, sg = p.L, p.U, p.g, p.rho, p.sigma
    H = nondim(p).H * L                                # the depth the solver uses (also when p.H is deep_X-based)
    roots = _real_roots(U / (p.omega * L), g / (p.omega^2 * L), sg / (rho * p.omega^2 * L^3), H / L; w = 0.0)
    ks = abs.(first.(roots)) ./ L
    kc, kg = maximum(ks), minimum(ks)
    Om(k) = sqrt((g * k + sg / rho * k^3) * tanh(k * H))
    cg(k) = (h = 1e-6 * k; (Om(k + h) - Om(k - h)) / (2h))
    # amplitude at the contact line: the wave decays in space like exp(-kappa d), kappa = 2 nu k^2 / |c_g - U|
    nu = p.nu
    function amp(k, lo, hi, x0)
        kap = 2nu * k^2 / abs(cg(k) - abs(U))
        m = (x .>= lo) .& (x .<= hi)
        dec = exp.(-kap .* abs.(x[m] .- x0))
        X = hcat(dec .* cos.(k .* x[m]), dec .* sin.(k .* x[m]), ones(count(m)))
        c = X \ eta[m]
        return hypot(c[1], c[2])
    end
    Ac = U > 0 ? amp(kc, x[iR] + 0.3L, x[iR] + L, x[iR]) : amp(kc, x[iL] - L, x[iL] - 0.3L, x[iL])
    Ag = U > 0 ? amp(kg, x[iL] - 1.5L, x[iL] - 0.3L, x[iL]) : amp(kg, x[iR] + 0.3L, x[iR] + 1.5L, x[iR])
    E(k, A) = 0.5 * (rho * g + sg * k^2) * A^2
    P = p.d * (E(kc, Ac) * abs(cg(kc) - abs(U)) + E(kg, Ag) * abs(abs(U) - cg(kg)))
    return P / abs(U)
end

"""
    extrapolated_thrust(p; refine = 2)

Mean thrust `F_T` extrapolated to zero grid spacing. The thrust converges at first order in `n` (the
contact lines carry a weak singularity of the potential), so the solver is run at `p.n` and at
`refine (p.n - 1) + 1` raft nodes and the two values are combined by Richardson extrapolation of order 1.
Returns `(F_T, F_T_coarse, F_T_fine)`.
"""
function extrapolated_thrust(p::MovingRaftParams{T}; refine::Integer = 2) where {T}
    p2 = MovingRaftParams{T}(; (k => getfield(p, k) for k in fieldnames(MovingRaftParams))...,
                             n = refine * (p.n - 1) + 1)
    a = solve_harmonic(p).F_T
    b = solve_harmonic(p2).F_T
    return (b + (b - a) / (refine - 1), a, b)
end

"""
    contact_angles(s::SteadyResult, p)

Steady contact angles `(left, right)` in radians between the free surface and the raft, from the outer
one-sided slopes and the raft slopes at the two contact lines. Assumption A6 requires them to stay inside the
Gibbs window of the contact lines: compare `maximum(abs, contact_angles)` with the pinning limit of the raft.
"""
function contact_angles(s::SteadyResult, p::MovingRaftParams)
    x, e, ra = s.xi, s.eta, s.raft
    iL, iR = first(ra), last(ra)
    out_L = _D(x[1:iL], 1, p.ooa)[end, :]' * e[1:iL]
    out_R = _D(x[iR:end], 1, p.ooa)[1, :]' * e[iR:end]
    in_L = _D(x[iL:iR], 1, p.ooa)[1, :]' * e[iL:iR]
    in_R = _D(x[iL:iR], 1, p.ooa)[end, :]' * e[iL:iR]
    return (atan(out_L) - atan(in_L), atan(in_R) - atan(out_R))
end

"""
    momentum_flux_thrust(h, p; offset = 3)

Mean horizontal force on the raft (pressure and contact-line tension, without the motor load) from the
momentum flux through two planes `offset` nodes outside the contact lines, for `U = 0`:
`F = d (S_a - S_b)` with `S = int (p + rho u^2) dz - sigma cos(theta)` per unit width. The Bernoulli
constant cancels between the planes, so no mean elevation is needed. It equals `h.F_T_pressure`
(assumption A4: the force on the raft is consistent with the far-field momentum flux).
"""
function momentum_flux_thrust(h::MovingRaftResult, p::MovingRaftParams; offset::Int = 3)
    sys = h.system
    sys === nothing && error("solve_harmonic(...; keep_system = true) is required")
    p.U == 0 || error("momentum_flux_thrust is implemented for U = 0 (the mean flow phi_2 enters otherwise)")
    D1 = _D(h.xi, 1, p.ooa)
    phix = (D1 * h.phi')'
    etax = D1 * h.eta
    wz = _quad_weights(h.z)
    w, rho, g, sg = p.omega, p.rho, p.g, p.sigma
    function S(ix)
        bulk = 0.25 * rho * sum(wz .* (abs2.(phix[:, ix]) .- abs2.(h.phi_z[:, ix])))
        surf = -rho * 0.5 * real(h.eta[ix] * conj(im * w * h.phi[end, ix])) - 0.25 * rho * g * abs2(h.eta[ix])
        return bulk + surf + 0.25 * sg * abs2(etax[ix])
    end
    return p.d * (S(sys.iL - offset) - S(sys.iR + offset))
end

"""
    mean_tilt(p; h = solve_harmonic(p; keep_system = true))

Time-mean second-order elevation `eta_2` for `U = 0` (assumption A12) and the weight term `W2 = -g int lambda
d(eta_2)/dxi` of the mean balance that it gives, in SI units. The mean problem is the static problem
(`rho g eta - sigma eta'' = 0` outside, the loaded beam on the raft) forced by the products of the first-order
solution:

* free surface: `rho g eta_2 - sigma eta_2'' = -rho Q`, `Q = <|grad phi|^2>/2 + <eta d_t phi_z>` (Bernoulli, with the
  Taylor term); in the far field this is the set-down `-k a^2 / (2 sinh 2kH)`;
* raft: the beam equation of the mean forced by `-d rho Q`, by `R_2 = <N_1 eta_xixi> + <(lambda U_1' - f_x1) eta_xi>
  + lambda g <eta_xi^2> / 2` and by the mean motor reaction `<F_n2>` and weight couple `m_p g <s_n eta_xi>`
  of an internal mass.

Returns `(xi, eta2, raft, W2, Q)`.
"""
function mean_tilt(p::MovingRaftParams{T}; h = solve_harmonic(p; keep_system = true)) where {T}
    ooa, w, rho, g, sg, d, L = p.ooa, p.omega, p.rho, p.g, p.sigma, p.d, p.L
    xi = h.xi; Nx = length(xi); raft = h.raft; iL, iR = first(raft), last(raft); nr = length(raft)
    xr = xi[raft]; wr = _trapw(xr)
    D1 = _D(xi, 1, ooa)
    # ---- Bernoulli forcing at the surface
    phit = h.phi[end, :]; phiz = h.phi_z[end, :]
    phix = D1 * phit
    U = p.U
    phizx = D1 * phiz
    Q = 0.25 .* (abs2.(phix) .+ abs2.(phiz)) .+ 0.5 .* real.(h.eta .* conj.(im * w .* phiz .- U .* phizx))
    # ---- first-order raft quantities
    e = h.eta[raft]
    Dr1, Dr2 = _D(xr, 1, ooa), _D(xr, 2, ooa)
    e1, e2 = Dr1 * e, Dr2 * e
    mot = p.motor
    gl = gaussian_load(mot.xi_m / L, mot.width / L, xr ./ L) ./ L
    lam = (p.lambda isa AbstractVector ? p.lambda : fill(p.lambda, nr)) .+ mot.m_p .* gl
    Ft1 = mot isa Orbit ? mot.m_p * w^2 * mot.s_t : mot.Ft
    pitch = g * sum(wr .* lam .* e1)
    Dp = U == 0 ? 0.0 : blasius_dD(U; rho = rho, nu = p.nu, d = d, L = L, alpha = p.c_P)
    U1 = surge_U1(p.Fx1, Ft1, pitch, w, sum(wr .* lam), Dp)
    Q = Q .- 0.5 .* real.(U1 .* conj.(phix))           # Doppler products of the surge velocity, -<U1 phi_xi>
    fx = fill(p.Fx1 / L, nr)
    ft = Ft1 .* gl
    integrand = im * w .* lam .* U1 .+ g .* lam .* e1 .- fx .- ft
    # N_1(xi) = -int_xi^{L/2} integrand
    cum = zeros(ComplexF64, nr)
    for j in (nr - 1):-1:1
        cum[j] = cum[j + 1] + 0.5 * (integrand[j] + integrand[j + 1]) * (xr[j + 1] - xr[j])
    end
    N1 = -cum
    R2 = 0.5 .* real.(N1 .* conj.(e2)) .+ 0.5 .* real.((im * w .* lam .* U1 .- fx) .* conj.(e1)) .+
         0.25 .* g .* lam .* abs2.(e1)
    # internal mass: mean reaction and weight couple at the motor (Orbit only; a PointMotor prescribes its loads)
    Fn2 = zeros(nr); chi = zeros(nr)
    if mot isa Orbit
        th = sum(gl .* e1 .* wr)            # eta_xi at the motor (the load is a narrow Gaussian)
        Fn2 .= (-0.5 * mot.m_p * w^2 * real(th * conj(mot.s_t))) .* gl
        chi .= (0.5 * mot.m_p * g * real(mot.s_n * conj(th))) .* gl
    end
    dchi = Dr1 * chi
    if U != 0
        abs(U) < _cmin(g, sg / rho, -h.z[1]) || error("mean_tilt: |U| >= c_min is not supported (the mean problem is not grid- or domain-converged there)")
        # kinematic source K = <phi_x eta_x> + <eta phi_xx>, with the piecewise slope of eta (slope jumps at the contact lines)
        Lf, Rf = 1:iL, iR:Nx
        Pe = _embed(_D(xi[Lf], 1, ooa), collect(Lf), 1:(iL - 1), Nx) + _embed(_D(xi[Rf], 1, ooa), collect(Rf), (iR + 1):Nx, Nx) +
             _embed(_D(xr, 1, ooa), collect(raft), (iL + 1):(iR - 1), Nx)
        Pe = Matrix(Pe)
        Pe[iL, :] .= 0.5 .* (_embed(_D(xr, 1, ooa), collect(raft), iL:iL, Nx)[iL, :] .+ _embed(_D(xi[Lf], 1, ooa), collect(Lf), iL:iL, Nx)[iL, :])
        Pe[iR, :] .= 0.5 .* (_embed(_D(xr, 1, ooa), collect(raft), iR:iR, Nx)[iR, :] .+ _embed(_D(xi[Rf], 1, ooa), collect(Rf), iR:iR, Nx)[iR, :])
        etax = Pe * h.eta
        phixx = _D(xi, 2, ooa) * phit
        Kk = 0.5 .* real.(phix .* conj.(etax)) .+ 0.5 .* real.(h.eta .* conj.(phixx)) .- 0.5 .* real.(U1 .* conj.(etax))
        # nondimensional sources (rho = L = omega = 1)
        Rn = (R2 .+ Fn2 .- dchi) ./ (rho * w^2 * L^3)
        src = (Q = Q ./ (w^2 * L^2), K = Kk ./ (w * L), R = Rn)
        sys = assemble_harmonic(p; steady = true, mean = src)
        x = real.(sys.A \ sys.b)
        etan = x[(2 * sys.NP + 2Nx + 1):(2 * sys.NP + 3Nx)]
        eta2 = etan .* L
        slope = Dr1 * eta2[raft]
        W2 = -g * sum(wr .* lam .* slope)
        return (xi = xi, eta2 = eta2, raft = raft, W2 = W2, Q = Q, R2 = R2, slope = slope, U1 = U1, phix = phix)
    end
    N0 = p.N === :self_propelled ? sg * d : p.N === :tethered ? 0.0 : Float64(p.N)
    EI = p.EI isa AbstractVector ? p.EI : fill(p.EI, nr)
    Ti = Int[]; Tj = Int[]; Tv = Float64[]
    add!(r, c, v) = (v == 0 || (push!(Ti, r); push!(Tj, c); push!(Tv, v)); nothing)
    Ntot = Nx + nr
    b = zeros(Ntot)
    Lf, Rf = 1:iL, iR:Nx
    Df2 = _embed(_D(xi[Lf], 2, ooa), collect(Lf), 1:(iL - 1), Nx) + _embed(_D(xi[Rf], 2, ooa), collect(Rf), (iR + 1):Nx, Nx)
    Lout = _embed(_D(xi[Lf], 1, ooa), collect(Lf), iL:iL, Nx)
    Rout = _embed(_D(xi[Rf], 1, ooa), collect(Rf), iR:iR, Nx)
    Dr1e = _embed(Dr1, collect(raft), iL:iR, Nx); Dr2e = _embed(Dr2, collect(raft), iL:iR, Nx)
    mi(j) = Nx + j
    for ix in 1:Nx
        if ix == 1 || ix == Nx
            add!(ix, ix, g); b[ix] = -Q[ix]                       # far field: g eta_2 = -Q
        elseif ix < iL || ix > iR
            add!(ix, ix, rho * g)
            cs, vs = findnz(Df2[ix, :]); for (c, v) in zip(cs, vs); add!(ix, c, -sg * v); end
            b[ix] = -rho * Q[ix]
        elseif iL < ix < iR
            j = ix - iL + 1
            add!(ix, ix, d * rho * g)
            cs, vs = findnz(Dr2e[ix, :])
            for (c, v) in zip(cs, vs); add!(ix, mi(c - iL + 1), v); add!(ix, c, -N0 * v); end
            b[ix] = -d * rho * Q[ix] + R2[j] + Fn2[j] - dchi[j]       # -f_2 = +<F_n2>, couple chi_2 enters as d(chi)/dxi
        end
    end
    for (ix, out) in ((iL, Lout), (iR, Rout))
        cs, vs = findnz(Dr1e[ix, :])
        for (c, v) in zip(cs, vs); add!(ix, mi(c - iL + 1), v); add!(ix, c, -N0 * v); end
        cs, vs = findnz(out[ix, :]); for (c, v) in zip(cs, vs); add!(ix, c, sg * d * v); end
    end
    for j in 1:nr
        row = mi(j)
        add!(row, row, 1.0)
        if 1 < j < nr
            cs, vs = findnz(Dr2e[iL + j - 1, :])
            for (c, v) in zip(cs, vs); add!(row, c, -EI[j] * v); end
        end
    end
    x = sparse(Ti, Tj, Tv, Ntot, Ntot) \ b
    eta2 = x[1:Nx]
    slope = Dr1 * eta2[raft]
    W2 = -g * sum(wr .* lam .* slope)
    return (xi = xi, eta2 = eta2, raft = raft, W2 = W2, Q = Q, R2 = R2, slope = slope, U1 = U1, phix = phix)
end

const _mean_tilt_fn = mean_tilt   # `evaluate_balance` has a keyword of the same name

# ---------------------------------------------------------------- full model

"""
    MovingRaftSolution

Result of [`moving_raft_solve`](@ref) at the mean speed `U`: the `harmonic` and `steady`
solutions, the first-order surge `U1` (complex, m/s), the pitch force, the mean forces `F_T`
(harmonic part of the thrust identity plus the steady part with the weight as a raft-fixed load),
`W` (weight term with the steady slope), `D_mean` (mean friction) and the residual of the mean
balance `F_a - D_mean + F_T + W`.
"""
struct MovingRaftSolution{T<:Real}
    U::T
    harmonic::MovingRaftResult{T}
    steady::SteadyResult{T}
    U1::Complex{T}
    pitch::Complex{T}
    F_T::T
    W::T
    D_mean::T
    balance::T
end

"""
Product-integration weights of the Blasius friction: `int b f dxi ~ sum(w .* f)` for `f` linear on each
cell (the `1/sqrt` singularity at the leading edge is integrated exactly).
"""
function _friction_weights(xi, U; rho, nu, d, L, alpha = 1.0)
    sg = sign(U)
    t = sg > 0 ? (L / 2 .- xi) : (xi .+ L / 2)          # distance from the leading edge
    ord = sg > 0 ? reverse(1:length(xi)) : (1:length(xi)) # increasing t
    C = alpha * 0.332 * rho * d * sqrt(nu) * abs(U)^(3 / 2) * sg
    w = zeros(length(xi))
    for m in 1:(length(xi) - 1)
        a, b = ord[m], ord[m + 1]
        t1, t2 = max(t[a], 0.0), max(t[b], 0.0)
        h = t2 - t1
        I0 = 2 * (sqrt(t2) - sqrt(t1))
        I1 = (2 / 3) * (t2^1.5 - t1^1.5)
        w[a] += C * (t2 * I0 - I1) / h
        w[b] += C * (I1 - t1 * I0) / h
    end
    return w
end

_mass(p::MovingRaftParams) = (p.lambda isa AbstractVector ? sum(p.lambda) / length(p.lambda) : p.lambda) * p.L +
                             p.motor.m_p

function _with_U(p::MovingRaftParams{T}, U) where {T}
    return MovingRaftParams{T}(; (k => getfield(p, k) for k in fieldnames(MovingRaftParams))..., U = T(U))
end

"""
    evaluate_balance(p; extrapolate = false)

Harmonic and steady problems, first-order surge and mean balance at the speed `p.U`.
"""
function evaluate_balance(p::MovingRaftParams{T}; extrapolate::Bool = false, mean_tilt::Bool = false) where {T}
    h = solve_harmonic(p)
    st = solve_steady(p)
    L, w = p.L, p.omega
    xi = h.xi[h.raft]
    e = h.eta[h.raft]
    wr = _trapw(xi)
    e1 = _D(xi, 1, p.ooa) * e
    lam = p.lambda isa AbstractVector ? p.lambda : fill(p.lambda, p.n)
    mot = p.motor
    gl = gaussian_load(mot.xi_m / L, mot.width / L, xi ./ L) ./ L
    lamtot = lam .+ mot.m_p .* gl
    wts = ones(p.n); wts[1] = wts[end] = 0.5
    pitch = p.g * sum(wr .* lamtot .* e1)
    Ft1 = mot isa Orbit ? mot.m_p * w^2 * mot.s_t : mot.Ft
    m = sum(wr .* lamtot)
    fr = (rho = p.rho, nu = p.nu, d = p.d, L = L, alpha = p.c_P)
    Dp = blasius_dD(p.U; fr...)
    U1 = surge_U1(p.Fx1, Ft1, pitch, w, m, Dp)
    bw = p.U == 0 ? zeros(p.n) : _friction_weights(xi, p.U; fr...)   # int b f dxi = sum(bw .* f)
    ddD = p.U == 0 ? 0.0 : p.c_P * 0.664 * 0.75 * p.rho * p.d * sqrt(p.nu * L) / sqrt(abs(p.U)) * sign(p.U)
    # rectified drag of the surge: exact cycle average of the quasi-steady law at the speed U + |U1| cos(theta); it equals the
    # expansion D + D'' |U1|^2 / 4 for |U1| << |U| and stays bounded when the surge is as large as the mean speed
    if p.U == 0
        Dmean = -0.25 * sum(bw .* abs2.(e1))
    elseif abs(U1) < 1e-3 * abs(p.U)
        Dmean = blasius_D(p.U; fr...) + 0.25 * ddD * abs2(U1) - 0.25 * sum(bw .* abs2.(e1))
    else
        th = range(0, 2pi; length = 129)[1:128]
        Dc(u) = sign(u) * blasius_D(abs(u); fr...)
        Dmean = sum(Dc(p.U + abs(U1) * cos(t)) for t in th) / 128 - 0.25 * sum(bw .* abs2.(e1))
    end
    # extrapolate: the harmonic thrust is replaced by its first-order Richardson limit (see `extrapolated_thrust`)
    FT = (extrapolate ? extrapolated_thrust(p)[1] : h.F_T) + st.F_s
    # mean_tilt: add the weight term of the mean second-order tilt (A12), implemented for U = 0
    W = st.W + (mean_tilt ? _mean_tilt_fn(p; h = solve_harmonic(p; keep_system = true)).W2 : 0.0)
    bal = p.Fa - Dmean + FT + W
    return MovingRaftSolution{T}(p.U, h, st, U1, pitch, FT, W, Dmean, bal)
end

"""
    moving_raft_solve(p; U = nothing, Umax = nothing, tol = 1e-3)

Solve the moving-raft model. With `U` given, evaluate the mean balance at that speed. With
`U = nothing` in the self-propelled regime, the speed is the stable root of the mean balance
(bracketed in `|U| < Umax`, default `0.9 c_min`, with relative tolerance `tol`); in the driven
regime `U0` solves `D(U0) = F_a` and the mean balance gives the shift `Delta U`
(`solution.U = U0 + Delta U`).
"""
function moving_raft_solve(p::MovingRaftParams{T}; U = nothing, Umax = nothing, tol = 1e-3) where {T}
    if !isnothing(U)
        return evaluate_balance(_with_U(p, U))
    end
    nd = nondim(p)
    cmin = _cmin(nd.g, nd.sigma, nd.H) * p.omega * p.L
    Um = isnothing(Umax) ? 0.9 * cmin : Umax
    if p.regime == :driven
        U0 = (abs(p.Fa) / (p.c_P * 0.664 * p.rho * p.d * sqrt(p.nu * p.L)))^(2 / 3) * sign(p.Fa)
        r = evaluate_balance(_with_U(p, U0))
        Dp = blasius_dD(U0; rho = p.rho, nu = p.nu, d = p.d, L = p.L, alpha = p.c_P)
        sol = r
        return MovingRaftSolution{T}(U0 + r.balance / Dp, r.harmonic, r.steady, r.U1, r.pitch, r.F_T, r.W,
                                    r.D_mean, r.balance)
    end
    G(u) = evaluate_balance(_with_U(p, u)).balance
    # direction: sign of the balance at rest (friction vanishes there); the friction law is not monotone in U when the
    # raft surges, because the oscillation adds drag at low speed, so the first stable root is found by scanning
    sgn = G(0.0) > 0 ? 1.0 : -1.0
    nscan = 16
    a = 0.0; ga = sgn * G(0.0)
    b = NaN
    for k in 1:nscan
        c = sgn * Um * k / nscan
        gc = sgn * G(c)
        if ga > 0 && gc <= 0
            b = c; break
        end
        a = c; ga = gc
    end
    isnan(b) && error("no root of the mean balance with |U| < $(Um) m/s")
    a *= 1.0
    ga = sgn * G(a)
    for _ in 1:60
        c = (a + b) / 2
        gc = sgn * G(c)
        (ga * gc <= 0) ? (b = c) : (a = c; ga = gc)
        abs(b - a) <= tol * max(abs(c), 1e-12) && break
    end
    return evaluate_balance(_with_U(p, (a + b) / 2))
end

# ---------------------------------------------------------------- power balance

"""
Quadrature weights on a nonuniform grid: composite Simpson (quadratic interpolation on each pair of
intervals), with a trapezoid on the last interval when the number of intervals is odd. The
integrands of the wave fluxes go like `exp(2 k z)`, for which the trapezoid rule overestimates by
several percent when `2 k dz` is of order one at the surface.
"""
function _quad_weights(z)
    N = length(z)
    w = zeros(N)
    k = 1
    while k + 2 <= N
        h1, h2 = z[k + 1] - z[k], z[k + 2] - z[k + 1]
        s = h1 + h2
        w[k] += s / 6 * (2 - h2 / h1)
        w[k + 1] += s^3 / (6 * h1 * h2)
        w[k + 2] += s / 6 * (2 - h1 / h2)
        k += 2
    end
    if k < N
        w[k] += (z[k + 1] - z[k]) / 2; w[k + 1] += (z[k + 1] - z[k]) / 2
    end
    return w
end

"""
    power_balance(h, p; offset = 3)

Mean powers (W) of a harmonic solution `h`: `P_motor` (work of the normal loads and couples on the
raft), `P_beam` (structural damping), and the mean energy flux `J(xi)` through the planes `offset`
nodes outside the right and left contact lines (`J_R`, `J_L`), with
`J = int <p phi_xi> dz - sigma <eta_xi D eta> - U e`, `D = i omega - U d_xi`, and `e` the energy per unit length.
`P_visc` is the bulk viscous dissipation between the two planes, so that
`P_motor - P_beam - U F_T_pressure = J_R - J_L + P_visc`.
"""
function power_balance(h::MovingRaftResult, p::MovingRaftParams; offset::Int = 3)
    sys = h.system
    sys === nothing && error("solve_harmonic(...; keep_system = true) is required")
    Nx, Nz, iL, iR, nr = sys.Nx, sys.Nz, sys.iL, sys.iR, sys.nr
    L, w, rho = p.L, p.omega, p.rho
    xall = h.xi
    U = p.U
    D1 = _D(xall, 1, p.ooa)
    phi, phiz, eta = h.phi, h.phi_z, h.eta
    phix = (D1 * phi')'                       # Nz x Nx
    etax = D1 * eta
    Dphi = im * w .* phi .- U .* phix
    Deta = im * w .* eta .- U .* etax
    z = h.z
    wz = _quad_weights(z)
    function J(ix)
        Fp = -rho * 0.5 * sum(wz .* real.(Dphi[:, ix] .* conj.(phix[:, ix])))
        Fs = -p.sigma * 0.5 * real(etax[ix] * conj(Deta[ix]))
        e = rho * 0.25 * sum(wz .* (abs2.(phix[:, ix]) .+ abs2.(phiz[:, ix]))) +
            0.25 * rho * p.g * abs2(eta[ix]) + 0.25 * p.sigma * abs2(etax[ix])
        return p.d * 0 + (Fp + Fs - U * e) * 1.0
    end
    # per unit width the fluid fields carry the factor d for the raft but the flux is per unit
    # width of the strip, which is d for the raft forces; scale by d to compare with the motor power
    JR, JL = J(iR + offset) * p.d, J(iL - offset) * p.d
    # motor power
    mot = p.motor
    Fn, Cc, xim, wdt = mot isa Orbit ? (-mot.m_p * w^2 * mot.s_n, -mot.m_p * p.g * mot.s_t, mot.xi_m, mot.width) :
                                       (mot.Fn, mot.C, mot.xi_m, mot.width)
    xr = h.xi[iL:iR]
    gl = gaussian_load(xim / L, wdt / L, xr ./ L) ./ L
    e = eta[iL:iR]
    e1 = _D(xr, 1, p.ooa) * e
    e2 = _D(xr, 2, p.ooa) * e
    wr = _trapw(xr)
    Pm = sum(wr .* (-0.5 * real.(Fn .* gl .* conj.(im * w .* e)) .+ 0.5 * real.(Cc .* gl .* conj.(im * w .* e1))))
    Pb = 0.5 * w^2 * p.Cv * sum(wr .* abs2.(e2))
    # bulk viscous dissipation between the two planes: 4 mu <phi_xx^2 + phi_xz^2> per unit area (width d)
    D2 = _D(xall, 2, p.ooa)
    phixx = (D2 * phi')'
    phixz = (D1 * phiz')'
    ia, ib = iL - offset, iR + offset
    integrand = [2 * rho * p.nu * (abs2(phixx[k, i]) + abs2(phixz[k, i])) for k in 1:Nz, i in ia:ib]
    wxs = _trapw(xall[ia:ib])
    Pv = p.d * sum(wz[k] * wxs[i - ia + 1] * integrand[k, i - ia + 1] for k in 1:Nz, i in ia:ib)
    return (P_motor = Pm, P_beam = Pb, P_visc = Pv, J_R = JR, J_L = JL)
end
