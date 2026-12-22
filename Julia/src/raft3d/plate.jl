# Free Kirchhoff plate with elliptical planform: Rayleigh-Ritz with even-in-y monomials in the scaled coordinates (X, Y) = (x/a, y/b).
# The Gram matrix of monomials is ill conditioned in Float64, so the generalised eigenproblem is whitened in BigFloat.

# integral of X^i Y^j over the unit disc (zero unless i and j are both even)
function _disc_moment(i::Integer, j::Integer, ::Type{T}) where {T}
    (isodd(i) || isodd(j)) && return zero(T)
    return 2 * gamma(T((i + 1) // 2)) * gamma(T((j + 1) // 2)) / ((i + j + 2) * gamma(T((i + j + 2) // 2)))
end

# derivative of the monomial X^i Y^j: (coef, i', j') or nothing
function _dmono(i, j, dx, dy)
    (dx > i || dy > j) && return nothing
    c = 1
    for k in 0:dx-1; c *= (i - k); end
    for k in 0:dy-1; c *= (j - k); end
    return (c, i - dx, j - dy)
end

"""Monomial exponents (i, j) with i + j <= n and j even."""
_mono_index(n::Integer) = [(i, j) for i in 0:n for j in 0:2:(n - i)]

"""Bending (K) and mass (M) matrices of the monomial basis, lengths in units of a, D = mu = 1, type T."""
function _plate_KM(::Type{T}, a, b, nu_p, n::Integer) where {T}
    a_, b_, nu_ = T(a) / T(a), T(b) / T(a), T(nu_p)
    idx = _mono_index(n)
    N = length(idx)
    K = zeros(T, N, N); M = zeros(T, N, N)
    sxx, syy, sxy = 1 / a_^2, 1 / b_^2, 1 / (a_ * b_)
    term(u, v, su, sv) = (u === nothing || v === nothing) ? zero(T) :
        T(u[1]) * T(v[1]) * _disc_moment(u[2] + v[2], u[3] + v[3], T) * su * sv * a_ * b_
    for r in 1:N, c in r:N
        (i, j), (k, l) = idx[r], idx[c]
        M[r, c] = M[c, r] = _disc_moment(i + k, j + l, T) * a_ * b_
        uxx, uyy, uxy = _dmono(i, j, 2, 0), _dmono(i, j, 0, 2), _dmono(i, j, 1, 1)
        vxx, vyy, vxy = _dmono(k, l, 2, 0), _dmono(k, l, 0, 2), _dmono(k, l, 1, 1)
        lap = term(uxx, vxx, sxx, sxx) + term(uxx, vyy, sxx, syy) + term(uyy, vxx, syy, sxx) + term(uyy, vyy, syy, syy)
        hess = term(uxx, vyy, sxx, syy) + term(uyy, vxx, syy, sxx) - 2 * term(uxy, vxy, sxy, sxy)
        K[r, c] = K[c, r] = lap - (1 - nu_) * hess
    end
    return K, M, idx
end

"""
Eigenvalues `lambda^2 a^2` (square roots of the generalised eigenvalues, D = mu = 1, lengths in units of a) of the
free plate, ascending, rigid modes removed. Only y-even modes are represented.
"""
function plate_frequencies(a::Real, b::Real, nu_p::Real; n::Integer = 12, prec::Integer = 256)
    setprecision(BigFloat, prec) do
        K, M, _ = _plate_KM(BigFloat, a, b, nu_p, n)
        L = cholesky(Symmetric(M)).L
        W = L \ (K / L')
        W = (W + W') / 2
        ev = eigvals(Symmetric(Float64.(W)))
        return sqrt.(sort([e for e in ev if e > 1e-7]))
    end
end

"""Orthonormal polynomial plate basis: psi_k = sum_m T[m, k] X^i_m Y^j_m, with M = I and bending matrix Kt (units D/a^2)."""
struct PlateModes
    idx::Vector{Tuple{Int,Int}}
    T::Matrix{Float64}
    Kt::Matrix{Float64}
end

const _PLATE_CACHE = Dict{Tuple{Float64,Float64,Float64,Int},PlateModes}()

function plate_modes(p::Params; n::Integer = 8, prec::Integer = 256)
    key = (p.a, p.b, p.nu_p, Int(n))
    get!(_PLATE_CACHE, key) do
        setprecision(BigFloat, prec) do
            K, M, idx = _plate_KM(BigFloat, p.a, p.b, p.nu_p, n)
            L = cholesky(Symmetric(M)).L
            C = L' \ Matrix{BigFloat}(I, size(M)...)            # psi~ = monomials * C, orthonormal
            Kt = C' * K * C
            Kt = (Kt + Kt') / 2
            PlateModes(idx, Float64.(C), Float64.(Kt))
        end
    end
end

"""Values psi_k(x, y) and x-derivatives d psi_k / dx of the orthonormal plate basis."""
function eval_modes(p::Params, pm::PlateModes, x, y)
    X, Y = x / p.a, y / p.b
    mono = [X^i * Y^j for (i, j) in pm.idx]
    dmono = [i == 0 ? 0.0 : i * X^(i - 1) * Y^j / p.a for (i, j) in pm.idx]
    return transpose(pm.T) * mono, transpose(pm.T) * dmono
end

"""int over the planform of d psi_k / dx (psi_k in the orthonormal basis)."""
function mean_slope_integrals(p::Params, pm::PlateModes)
    v = [(i == 0 ? 0.0 : i * _disc_moment(i - 1, j, Float64)) * p.b for (i, j) in pm.idx]     # (1/a)(a b) int d_X psi
    return transpose(pm.T) * v
end

"""int over the planform of psi_k (orthonormal plate basis)."""
function area_integrals(p::Params, pm::PlateModes)
    v = [_disc_moment(i, j, Float64) * p.a * p.b for (i, j) in pm.idx]
    return transpose(pm.T) * v
end

"""Values of the y-derivative d psi_k / dy of the orthonormal plate basis."""
function eval_dy(p::Params, pm::PlateModes, x, y)
    X, Y = x / p.a, y / p.b
    dmono = [j == 0 ? 0.0 : j * X^i * Y^(j - 1) / p.b for (i, j) in pm.idx]
    return transpose(pm.T) * dmono
end
