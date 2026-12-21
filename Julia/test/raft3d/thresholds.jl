# Pass thresholds for the 20 tests, fixed before any solver exists. Do not edit after a failing run.
const TOL = (
    static_stiffness = 1e-6,      # T3D-1, T3D-2
    plate_bessel     = 1e-4,      # T3D-3 against the Bessel characteristic equation (disc)
    plate_leissa     = 5e-3,      # T3D-3 secondary, published table values
    strip_amp        = 0.05,      # T3D-4
    strip_thrust     = 0.05,      # T3D-4
    kochin_power     = 0.03,      # T3D-5
    power_balance    = 1e-8,      # T3D-6
    reciprocity      = 1e-10,     # T3D-7
    nu_limit         = 0.02,      # T3D-8
    convergence      = 0.01,      # T3D-9
    exponent         = 0.02,      # T3D-10
    zero_force       = 1e-12,     # T3D-11
    wall_time_s      = 10.0,      # T3D-13
    speed_factor     = 1.5,       # T3D-14
    amp_rel_rhee     = 0.30,      # T3D-15
    regress_manuscript = 0.05,    # T3D-17
    analytic_modes   = 0.01,      # T3D-18
    rigid_equiv      = 0.02,      # T3D-19
)
