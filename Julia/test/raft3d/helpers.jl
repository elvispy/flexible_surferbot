# SurferBot reference case and conversions, from the manuscript (Results, reference rigid-raft response) and Table 1.
const SURFERBOT = (
    L = 0.05, d = 0.03, mass = 2.6e-3, m_M = 0.13e-3, r_M = 2.5e-3, f = 80.0,
    xM_over_L = -0.12, s_over_L = 0.05,            # Gaussian line load width of the 2D model
    rho = 1000.0, sigma = 72.2e-3, g = 9.81, H = 5e-3, nu = 1e-6,
    kappa_printed = 0.3,                            # estimated stiffness of the printed SurferBot (manuscript)
)
# Keyword sets for Raft3D.Params (the disc design of the user directive; the strip case keeps the 2D reference a)
const SURFERBOT_DISC_KW = (a = 0.025, b = 0.025, H = SURFERBOT.H, rho = SURFERBOT.rho, nu = SURFERBOT.nu, sigma = SURFERBOT.sigma, g = SURFERBOT.g,
    D = 1e3, nu_p = 0.3, mu = (SURFERBOT.mass - SURFERBOT.m_M) / (pi * 0.025^2), tau = 0.0, m_p = SURFERBOT.m_M, r_e = SURFERBOT.r_M,
    h_m = 0.0, x_m = SURFERBOT.xM_over_L * SURFERBOT.L, omega = 2pi * SURFERBOT.f, alpha_f = 1.0, motor = :point)
const SURFERBOT_STRIP_KW = merge(SURFERBOT_DISC_KW, (mu = (SURFERBOT.mass - SURFERBOT.m_M) / (SURFERBOT.L * SURFERBOT.d), motor = :line))
omega_ref() = 2pi * SURFERBOT.f
lambda_ref() = SURFERBOT.mass / SURFERBOT.L          # linear density used in the 2D model
"Flexural parameter of the manuscript, kappa = EI/(lambda L^4 omega^2), as EI = D d for a strip of width d."
kappa_of_D(D; L = SURFERBOT.L, d = SURFERBOT.d) = D * d / (lambda_ref() * L^4 * omega_ref()^2)
D_of_kappa(kappa; L = SURFERBOT.L, d = SURFERBOT.d) = kappa * lambda_ref() * L^4 * omega_ref()^2 / d

"Thrust normalisation F_T^* of the manuscript: inviscid rigid reference thrust, from the strip-limit solver (T3D-17)."
function reference_thrust_star() end   # defined in the code branch with the solver

"Reference 2D solver (waves_code, Surferbot.flexible_solver); wired in the code branch."
function ref2d_response end
