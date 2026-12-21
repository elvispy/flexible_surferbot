# Free Kirchhoff plate with elliptical planform: Rayleigh-Ritz with even-in-y monomials in the scaled coordinates (X, Y) = (x/a, y/b).
# The Gram matrix of monomials is ill conditioned in Float64, so the generalised eigenproblem is whitened in BigFloat.

# integral of X^i Y^j over the unit disc (zero unless i and j are both even)
function _disc_moment(i::Integer, j::Integer, ::Type{T}) where {T}
    (isodd(i) || isodd(j)) && return zero(T)
    return 2 * gamma(T((i + 1) // 2)) * gamma(T((j + 1) // 2)) / ((i + j + 2) * gamma(T((i + j + 2) // 2)))
end

# derivatives of the monomial X^i Y^j: list of (coef, i', j') for d^dx/dX^dx d^dy/dY^dy
function _dmono(i, j, dx, dy)
    (dx > i || dy > j) && return nothing
    c = 1
    for k in 0:dx-1; c *= (i - k); end
    for k in 0:dy-1; c *= (j - k); end
    return (c, i - dx, j - dy)
end

"""
Eigenvalues `lambda^2 a^2` (square roots of the generalised eigenvalues, D = mu = 1, lengths in units of a) of the
free plate of semi-axes a, b, ascending, rigid modes (zero eigenvalue) removed. Only y-even modes are represented.
Monomials X^i Y^j with i + j <= n, j even.
"""
function plate_frequencies(a::Real, b::Real, nu_p::Real; n::Integer = 12, prec::Integer = 256)
    setprecision(BigFloat, prec) do
        T = BigFloat
        a_, b_, nu_ = T(a) / T(a), T(b) / T(a), T(nu_p)     # lengths in units of a
        idx = [(i, j) for i in 0:n for j in 0:2:(n - i)]
        N = length(idx)
        K = zeros(T, N, N); M = zeros(T, N, N)
        for r in 1:N, c in r:N
            (i, j), (k, l) = idx[r], idx[c]
            m_ = _disc_moment(i + k, j + l, T) * a_ * b_
            # second derivatives of u (r) and v (c) in physical coordinates
            function second(i, j)
                uxx = _dmono(i, j, 2, 0); uyy = _dmono(i, j, 0, 2); uxy = _dmono(i, j, 1, 1)
                return (uxx, uyy, uxy)
            end
            (uxx, uyy, uxy), (vxx, vyy, vxy) = second(i, j), second(k, l)
            # integral of the product of two monomial derivative terms
            term(u, v, su, sv) = (u === nothing || v === nothing) ? zero(T) :
                T(u[1]) * T(v[1]) * _disc_moment(u[2] + v[2], u[3] + v[3], T) * su * sv * a_ * b_
            sxx, syy, sxy = 1 / a_^2, 1 / b_^2, 1 / (a_ * b_)
            lap = term(uxx, vxx, sxx, sxx) + term(uxx, vyy, sxx, syy) + term(uyy, vxx, syy, sxx) + term(uyy, vyy, syy, syy)
            hess = term(uxx, vyy, sxx, syy) + term(uyy, vxx, syy, sxx) - 2 * term(uxy, vxy, sxy, sxy)
            e = lap - (1 - nu_) * hess
            K[r, c] = K[c, r] = e
            M[r, c] = M[c, r] = m_
        end
        L = cholesky(Symmetric(M)).L
        W = L \ (K / L')                                  # L^-1 K L^-T
        W = (W + W') / 2
        S = Symmetric(Float64.(W))
        ev = eigvals(S)
        return sqrt.(sort([e for e in ev if e > 1e-7]))
    end
end
