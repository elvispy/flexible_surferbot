# Moving raft: implementation design

Extension of the tethered Surferbot model to a free raft that translates at a mean speed `U`
and surges at first order. The equations are those of the companion derivation (closed problem,
steps 1 to 7 of its summary table). This note fixes the code layout, the interface and the
test battery. The v1 solver is not modified.

## Layout

* `Julia/src/moving_raft.jl`, included from `Surferbot.jl` after `flexible_solver`.
  Exports `MovingRaftParams`, `MovingRaftResult`, `moving_raft_solve`.
* Reuses `fd.jl` (finite-difference weights) and `solve_tensor_system`. No v1 function changes.
* Tests in `Julia/test/test_moving_raft.jl`, included from `runtests.jl`.

## Interface

```julia
MovingRaftParams(; rho, nu, sigma, g, H,          # fluid
                   L, d, lambda, EI, Cv, h_r,       # raft (vectors allowed)
                   omega, motor,                    # motor = Orbit(m_p, xi_m, s_t, s_n) or Loads(f, ft, chi)
                   regime = :self_propelled,        # or :driven with U0 and F_a
                   drag = BlasiusDrag(c_P),         # or NoDrag()
                   ell, n, Nz, ooa)                 # truncation and grid
moving_raft_solve(p; U = nothing) -> MovingRaftResult
```

With `U` given the solve is at fixed mean speed (steps 2 to 6). With `U = nothing` the speed
is the stable root of the mean balance (step 7). The result holds the steady fields
`phi_s, eta_s`, the harmonic fields `phi, eta, M, p`, the surge `U1, N1`, and the mean forces
`F_T, F_t2, F_n2, W, D, F_a`, plus the power split `P_motor, P_rad, P_visc, P_beam, P_drag`.

## Build order

1. Fixed `U`, rigid-free limit, no steady problem: reproduces v1 as `U -> 0` (test 2).
2. Harmonic problem at `U != 0` with the causal inverse and the viscous product condition.
3. Steady problem, case (i) of the derivation only (`|U| < c_min`).
4. Surge step, mean forces, self-propelled root.

Regions where the closure is not established (two or more outgoing roots per side; steady
problem above `c_min`) raise an error instead of returning a result.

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
| 7 | Momentum conservation | internal motor, no drag, no `F_a`: mean horizontal force is zero |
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
