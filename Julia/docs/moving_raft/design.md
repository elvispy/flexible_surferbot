# Moving raft: implementation design

Extension of the tethered Surferbot model to a free raft that translates at a mean speed `U`
and surges at first order. The equations are those of the companion derivation (closed problem,
steps 1 to 7 of its summary table). This note fixes the code layout, the interface and the
test battery. The v1 solver is not modified.

## Layout

* `Julia/src/moving_raft.jl`: Blasius friction (`blasius_D`, `blasius_dD`, `blasius_b`), surge
  transfer function `surge_U1` and the bisection `speed_root`.
* `Julia/src/moving_raft_solver.jl`: `MovingRaftParams`, motors (`PointMotor`, `Orbit`),
  `outgoing_roots`, `solve_harmonic`, `solve_steady`, `power_balance`, `evaluate_balance` and
  `moving_raft_solve`. Both files are included from `Surferbot.jl` after `utils.jl`.
* Reuses `fd.jl`. No v1 function changes.
* Tests in `Julia/test/test_moving_raft.jl`, included from `runtests.jl`.

## Interface

```julia
p = MovingRaftParams(; rho, nu, sigma, g, H, L, d, lambda, EI, Cv, omega,
                       motor = PointMotor(...) | Orbit(...),
                       N = :self_propelled | :tethered | number,
                       U, regime = :self_propelled | :driven, Fa, c_P, Fx1,
                       n, ell, Nz, ooa)
solve_harmonic(p; keep_system = false) -> MovingRaftResult   # first-order fields and thrusts at speed p.U
solve_steady(p) -> SteadyResult                              # mean draught and steady forces
moving_raft_solve(p; U = nothing) -> MovingRaftSolution      # surge, friction and mean balance
```

With `U` given the solve is at fixed mean speed. With `U = nothing` the speed is the root of the
mean balance (self-propelled) or `U0 + Delta U` (driven). `power_balance` returns the motor
power, the structural loss and the energy flux through planes outside the contact lines.

## Discretisation notes

* The kinematic condition is applied to `eta` directly, `(i omega - U d + ... ) eta = phi_z`,
  from the inflow end, with the viscous term `-2 nu d^2`. A two-point exponential march for the
  inverse Doppler operator has a unit-modulus symbol zero at grid scale and produces a spurious
  neutral mode, so it is kept only as a diagnostic.
* At the inflow end the surface node carries the product condition on `eta` for the outgoing
  waves. The steady problem imposes `eta_s = 0` at both ends and a gauge on `phi_s`.
* The closure is verified only for one outgoing root per side and, for the steady problem,
  `|U| < c_min` and case (ii). Other cases raise an error.

* `sponge` and `sponge_start` add absorbing layers (`i omega -> i omega + gamma(xi)`, cubic ramp) in
  the surface conditions. They make the closure independent of the number of outgoing roots; in
  the one-root regime they reproduce the product condition to 2e-4 in `eta`. With two outgoing
  roots per side the layers give an `eta` and thrust independent of `ell` and `gamma` to 1.5%, but
  the waves are long (about 1 m at `U = 0.9 c_min`), so the domain is large and the 2-D sparse
  factorisation is the cost limit.

## Build order

1. Fixed `U`, no steady problem: reproduces v1 as `U -> 0`.
2. Harmonic problem at `U != 0`.
3. Steady problem, case `|U| < c_min` only.
4. Surge step, mean forces, self-propelled root.

## Test battery

All tests run in CI at reduced size. Tolerances start as stated below and are replaced by
measured values once the solver exists; they are never loosened silently.

| # | Test | Condition |
|---|------|-----------|
| 1 | Null | no loads gives zero response and `U = 0` |
| 2 | Tethered limit | `U -> 0` matches `flexible_solver` (dispersion roots, `c_min` for H = 0.5, 1, 2, 5, 10 mm, thrust) |
| 3 | Doppler consistency | free waves satisfy `omega - U k` equal to the lab frequency |
| 4 | Mirror covariance | `(xi, U, loads) -> (-xi, -U, mirrored)`; symmetric case at `U = 0` has zero thrust |
| 5 | Energy balance | `P_motor = P_rad + P_visc + P_beam + P_drag`, converging as `nu -> 0` |
| 6 | Thrust identity | end-term thrust equals the direct momentum-flux integral |
| 7 | Internal motor | lab-vertical load: the tangential reaction cancels the load term of the thrust |
| 8 | Rigid-raft limit | `EI -> infinity` matches rigid heave and pitch with stiffness `rho g d L` |
| 9 | Hydrostatics | `omega -> 0` gives Archimedes and the weight couple |
| 10 | Far-field waves | measured wavenumbers match the viscous-corrected roots, error `O(nu)` |
| 11 | Radiation | independent of `ell`; converges as the Rayleigh shift goes to zero |
| 12 | Scaling | response linear in drive, mean thrust slope 2 on log-log |
| 13 | Motor orbit | line, circle, ellipse limits; reversing rotation flips `F_t2` |
| 14 | Surge transfer function | `U1` equals `1/(i omega m + D')` times the force, with pitch term |
| 15 | Self-propelled speed | unique stable root; reversing the drive reverses `U` |
| 16 | Dimensional invariance | rescaling units leaves dimensionless outputs unchanged |
| 17 | Drag validation (optional) | Pucci, Ho and Harris drag data; validates the drag law only |

Tests 8, 9, 14, 15 and 16 need no wave field and are built first.

Further checks added with the solver: static equilibrium has no horizontal force (fourth-order
convergence), the steady drag below `c_min` is proportional to `nu`, the harmonic solution
converges in `n` at `U != 0`, and the mean-balance driver finds the speed root in both regimes.
Energy balance holds to 3% at `U = 0` (Nz = 60) and to 4% up to `|U| = 0.3 c_min`, with the work
`U F_T_pressure` of the pressure force on the sliding contact patch and the bulk dissipation `P_visc`
included. With the automatic vertical grading the ratio is within 1% of 1 at 0.9 `c_min` (n = 121 and 181); the
mean thrust converges at first order in `n` (3% between n = 61 and 161 at 0.3 `c_min` since the kinematic row at the contact nodes averages the raft-side and free-side stencils; 10% before) (about 10% error at 80 raft intervals at 0.3 `c_min`), so
`extrapolated_thrust` combines two grids by Richardson extrapolation, and the solver warns above
0.2 `c_min`. The steady problem above `c_min` (case (ii), `c_min < |U| < sqrt(g H)`) closes each side with
`d/dxi (d^2/dxi^2 + k^2)` for the `+-k` pair of steady waves (capillary upstream, gravity downstream). The
far-field elevation is a single wave of the expected wavenumber, independent of the domain length to
5%, and the force is resistive. The drag from the pressure integral on the raft and the radiated wave power `P/U` are independent routes to
the wave resistance. With the averaged contact-node stencils they agree to 1% at 120 raft intervals and 4% at
160 (1.05e-2 and 1.09e-2 N against 1.07e-2 and 1.13e-2 N); both still rise by about 5% between those grids. `SteadyResult.R_wave` is `P/U` from the far-field amplitudes, and above `c_min` `F_s + W = -R_wave`
(the pressure integral stays available as `F_s_pressure`). The closure is checked independently by
absorbing layers (`sponge`) in the steady surface rows: at `U = 0.26 m/s`, `ell = 5 L`, the raft elevation agrees to
1.4% and the resistance to 3% with the product closure, and the resistance changes by 1% between
`ell = 5 L` and `8 L`.

## Stated limits

* **Thrust accuracy.** At `U != 0` the mean thrust still converges at first order in `n`. The contact-line corner
  correction (`corner_radius`, default 0.12 `L`, harmonic problem only) lowers the drift at 0.3 `c_min` from 2.5% to
  1.5% between 60 and 120 raft intervals; it adds to the corner function `S = Re(zeta log zeta)/pi` of the
  derivation (appendix on the contact-line corner) the residual of the discrete rows times the jump `c = U [eta_xi]`.
  At `U != 0` the free-surface slope at the contact nodes uses a three-point one-sided stencil, not the high-order one: next to the
  contact line the surface contains `y^2 log|y|` (derivation, claim W6), for which the three-point stencil has an error of
  `O(h)` without the logarithm. With it the drift at 0.3 `c_min` between 60 and 120 raft intervals is 0.55% on the uniform grid
  (1.5% with the high-order stencil); the graded grid gives the same 0.55%.
  A graded free-surface grid (`x_refine = 0.25`: spacing a quarter of the raft spacing at the contact lines, growing by
  1.25 per node) lowers the drift between 60 and 120 raft intervals to 0.55%; `x_refine = 0.125` is not better (0.96%).
  It is opt-in, because tests that compare with the uniform-grid tethered solver assume a uniform grid.
  The remaining error comes from the part of `eta` proportional to `r^2 log r` on the free side, which extends over the
  capillary length (about three to ten cells); including it with its leading term made the solution worse, so it is not
  included. `extrapolated_thrust(p)` and `evaluate_balance(p; extrapolate = true)` give the two-grid Richardson value.
  The graded grid does not repair the steady problem either: at U = 0.26 the pressure drag over the radiated-power resistance goes from 1.03 to 1.10 between n = 81 and 161 with `x_refine = 0.25` (uniform: 0.94 to 1.03).
  The correction is not used in the steady problem of the weight (slope jumps of order one), where it worsened the agreement of the
  wave resistance with the radiated power. Mirror covariance holds to 1e-6 with the correction (graded vertical stencils).
* **Mean tilt (A12).** `mean_tilt(p)` solves the time-mean second-order problem at `U = 0`: the free surface
  and the raft are forced by the Bernoulli mean `Q`, by `<R_2>` and by the mean motor reaction, and the result
  gives the weight term `W2`. Far from the raft `eta_2` equals the set-down `-omega^2 a^2 / (4 g sinh^2 kH)`.
  `evaluate_balance(p; mean_tilt = true)` adds `W2`. For `U != 0` below `c_min` the same sources, plus the mean
  kinematic source `<phi_x eta_x> + <eta phi_xx>` and the Doppler term `-U <eta phi_zxi>` of the Bernoulli mean,
  drive the steady operator, so the mean current is part of the solution. Above `c_min` `mean_tilt` raises an error: the mean sources are built from the first-order contact-line fields
  (`phi_x`, `eta_x`), which are not grid-converged there (the thrust limit above), and `W2` then changes by a factor of
  2-3 with `n` and with the domain length. A Dirichlet set-down at the inflow end did not change this, so the closure
  is not the cause. The U -> 0 limit of the `U != 0` branch differs from the static
  branch by about 3% (inflow condition and contact-node stencils).
* **Steady slopes (A3).** The steady problem is linear in the raft weight. For the reference raft of the
  manuscript (`lambda = 0.052 kg/m`) the steady slope next to the contact line is about 0.5, so the small-slope
  assumption holds only approximately; at `lambda = 0.005 kg/m` it is 0.05.
* **Steady waves above `c_min`.** The wave resistance from the pressure integral and from the radiated power agree
  to 4% at 160 raft intervals and both still rise by about 5% between 120 and 160.

### Rectified drag

The mean drag of a surging raft uses the exact cycle average of the quasi-steady Blasius law at the speed `U + |U1| cos(theta)`
(derivation, claim T5), not the second-order expansion `D + D'' |U1|^2 / 4`. The expansion requires `|U1| << U` and `D''`
grows like `U^(-1/2)`; for a rotating eccentric mass `|U1|` is of the order of `U`, and the expansion collapsed the self-propelled
speed to zero at a friction factor of 2. The exact average is a model choice, an upper estimate of the rectified drag (the oscillating part sits in a Stokes layer whose leading response is linear and adds no mean drag), and the surge amplitude still uses the linearised damping `D'(U)`, adequate when `omega m >> D'`. The quasi-steady law itself is questionable at the motor frequency, where the Stokes layer
(about 60 micrometres at 80 Hz) is much thinner than the Blasius layer (about 1 mm).

