# Moving-raft model: friction law, first-order surge and mean-speed balance.
# These pieces need no wave field; the wave problem enters through the forces passed in.
# See docs/moving_raft/design.md.

"""
    blasius_D(U; rho, nu, d, L, alpha = 1)

Laminar skin friction on a strip of length `L` and width `d`, one face, signed with `U`:
`alpha * 0.664 rho d sqrt(nu L) |U|^(3/2) sign(U)`.
"""
blasius_D(U; rho, nu, d, L, alpha = 1.0) =
    alpha * 0.664 * rho * d * sqrt(nu * L) * abs(U)^(3 / 2) * sign(U)

"Derivative `dD/dU` of [`blasius_D`](@ref)."
blasius_dD(U; rho, nu, d, L, alpha = 1.0) =
    alpha * 0.664 * 1.5 * rho * d * sqrt(nu * L) * sqrt(abs(U))

"""
    blasius_b(xi, U; rho, nu, d, L, alpha = 1)

Friction per unit length. The leading edge is at `xi = +L/2` for `U > 0` and at `-L/2` for `U < 0`.
"""
function blasius_b(xi, U; rho, nu, d, L, alpha = 1.0)
    s = sign(U)
    return alpha * 0.332 * rho * d * sqrt(nu) * abs(U)^(3 / 2) * s / sqrt(L / 2 - s * xi)
end

"""
    surge_U1(F_x1, F_t1, pitch, omega, m, Dprime)

First-order surge amplitude `(F_x1 + F_t1 - pitch) / (i omega m + D')`, where `pitch = g int lambda d_xi eta`.
"""
surge_U1(F_x1, F_t1, pitch, omega, m, Dprime) = (F_x1 + F_t1 - pitch) / (im * omega * m + Dprime)

"""
    speed_root(G, Umin, Umax; tol = 1e-12)

Root of the mean balance `G(U) = F_T + W - D + F_a` in `[Umin, Umax]` by bisection. It must be a
sign change with `G` decreasing through it (a stable speed); otherwise an error is raised.
"""
function speed_root(G, Umin, Umax; tol = 1e-12)
    a, b = Umin, Umax
    ga, gb = G(a), G(b)
    ga > 0 > gb || error("no stable sign change of the mean balance in [$Umin, $Umax]")
    while b - a > tol * max(1, abs(a), abs(b))
        c = (a + b) / 2
        G(c) > 0 ? (a = c) : (b = c)
    end
    return (a + b) / 2
end
