"""Experiment parameters of the VIX-Derived Volatility (VDV) replication.

Every parameter is a module-level variable; the comment states meaning, unit and source.
Variables ending in _PAPER hold the paper's configuration, variables ending in _RUN the
executed one (equal unless a reduction is stated in results/RESULTS.md).
"""
import math

# ---------------------------------------------------------------- common
SEED = 12345  # random seed for all Monte-Carlo simulations; not specified in the paper
THETA_WINDOW = 30 / 365  # VIX window Theta in years (30 calendar days); Sections 2, 4
DAYS_PER_YEAR = 365.0  # year-fraction convention T = calendar days / 365; Section 4.1 (T = 0.060 for 22 days)

# ---------------------------------------------------------------- exp_1: GBM-driven VDV model (Section 2.3)
EXP1_THETA = 1 / 12  # VIX window Theta in years; Section 2.3
EXP1_T_F = 11 / 12  # final time T_F in years; Section 2.3
EXP1_SIGMA = 0.7  # volatility of the driftless GBM VIX; Section 2.3
EXP1_X0 = 20.0  # initial VIX in percentage points; Section 2.3
EXP1_S0 = 500.0  # initial SPX level; Section 2.3
EXP1_RHOS = (-0.6, -0.3, 0.0)  # SPX-VIX driver correlations; Section 2.3
EXP1_N_PATHS_PAPER = 100_000  # Monte-Carlo paths; Section 2.3
EXP1_N_PATHS_RUN = 100_000  # executed Monte-Carlo paths
EXP1_N_STEPS = 600  # time steps on [0, 1] (50 per window Theta); Section 2.3
EXP1_HORIZON = 1.0  # simulation horizon in years, T_F + Theta = 1; Section 2.3
EXP1_MATURITIES = (8 / 12, 9 / 12, 10 / 12)  # option maturities in years; Section 2.3
EXP1_VIX_MONEYNESS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7)  # VIX strikes / ATM; Fig. 1 range 0.5-1.7
EXP1_SPX_MONEYNESS = (0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.25, 1.35, 1.45, 1.55, 1.6, 1.65)  # SPX strikes / ATM; Fig. 1 range 0.75-1.65

# ---------------------------------------------------------------- exp_2: Heston coupling function by polynomial projection (Section 2.8)
EXP2_KAPPA = 2.0  # Heston mean-reversion speed; Section 2.8
EXP2_ETA = 0.04  # Heston long-run variance; Section 2.8
EXP2_XI = 0.5  # Heston vol-of-variance; Section 2.8
EXP2_THETA = 30 / 365  # VIX window Theta in years; Section 2.8
EXP2_T_F = 30 / 365  # terminal time T_F in years; not specified in the paper (time-homogeneous, so immaterial)
EXP2_X_MAX = 1.5  # upper end of the VIX grid for the backward PDE; not specified in the paper
EXP2_N_X = 4000  # number of space grid points of the backward PDE; not specified in the paper
EXP2_N_T = 400  # number of implicit-Euler steps on [T_F, T_F + Theta]; not specified in the paper
EXP2_POLY_DEGREE = 2  # degree m of the coupling polynomial; Section 2.8 (a0, a1, a2)

# ---------------------------------------------------------------- SBS-VIX market experiments (Sections 3, 4, Appendices A, D)
MARKET_DAY_APRIL = "2026-04-27"  # snapshot date of the main market experiment (4:30 PM ET); Section 4.1
MARKET_DAY_STRESS = "2026-11-20"  # snapshot date of the stress experiment; Appendix D
VIX_EXPIRIES_APRIL = ("2026-05-19", "2026-06-17", "2026-07-22", "2026-08-19", "2026-09-16", "2026-10-21")  # Table 3
VIX_EXPIRIES_STRESS = ("2026-12-16", "2027-01-20", "2027-02-17", "2027-03-17", "2027-04-21", "2027-05-18")  # Appendix D
SPX_EXPIRIES_APRIL = ("2026-05-15", "2026-06-18", "2026-07-17", "2026-08-21", "2026-09-18", "2026-10-16")  # Table 3
SPX_EXPIRIES_STRESS = ("2026-11-27", "2026-12-04", "2026-12-11", "2026-12-18", "2027-01-15", "2027-02-19",
                       "2027-03-19", "2027-04-16", "2027-05-21")  # Appendix D (three weeklies + monthlies; last one unused)
SPOT_VIX_APRIL = 18.02  # spot VIX on 2026-04-27; Section 4.1 / Table 3
SPOT_VIX_STRESS = 35.89  # spot VIX on 2026-11-20; Appendix D
K_MEAN_REVERSION = 16.0  # mean-reversion speed k; Section 4.2
L_LOWER_BOUND_APRIL = 13.0  # lower bound L selected on 2026-04-27; Section 4.2
L_LOWER_BOUND_STRESS = 11.0  # lower bound L selected on 2026-11-20; Appendix D
L_GRID_APRIL = (10.0, 11.0, 12.0, 13.0, 14.0)  # candidate lower bounds; Table 4
L_GRID_STRESS = (6.0, 8.0, 10.0, 11.0, 12.0, 13.0, 14.0)  # candidate lower bounds; Table D.8
K_GRID_STRESS = (8.0, 12.0, 16.0, 18.0, 20.0, 24.0)  # candidate mean-reversion speeds; Appendix D
RHO_CALIBRATED = -0.95  # SPX-VIX correlation calibrated to the SPX skew; Section 4.3
MAX_VIX_STRIKE = 60.0  # VIX quotes with strikes up to this value enter the eta calibration; Section 4.2
CALIB_MID_WEIGHT = 0.3  # weight of the squared distance to the mid IV relative to the bid-ask distance; "small" in Section 4.2, value not specified in the paper (see the sensitivity table of exp_4)
CALIB_MID_WEIGHT_SENSITIVITY = (0.0, 0.1, 1.0, 3.0)  # alternative mid weights of the exp_4 sensitivity table; not specified in the paper
THETA_DAYS = 30  # VIX window Theta in calendar days; Section 4.3
T_F_DAYS = 150  # T_F in calendar days from t0 (T_F = 150/365); Section 4.3
STEPS_PER_DAY_COUPLING = 4  # time grid of the coupling-function recursion (3.6); Table 6
ODE_RTOL = 1e-10  # Runge-Kutta tolerance of the moment ODEs (3.4); Table 6
ODE_ATOL = 1e-10  # Runge-Kutta absolute tolerance of the moment ODEs (3.4); Table 6
FP_CALIB_N_GRID = 1300  # grid points of the calibration forward Kolmogorov solver; Section 4.2
FP_CALIB_Z_MIN = -6.907755278982137  # log(1e-3), lower end of the log(X-L) grid for calibration; Section 4.2
FP_CALIB_Z_MAX = 8.517193191416238  # log(5000), upper end of the log(X-L) grid for calibration; Section 4.2
FP_CALIB_STEPS_PER_DAY = 4  # implicit Euler steps of 6 hours; Section 4.2
FP_CONS_N_GRID = 2000  # grid points of the consistency-analysis solver; Table 6
FP_CONS_Z_MIN = -6.907755278982137  # log(1e-3); Table 6
FP_CONS_Z_MAX = 13.815510557964274  # log(1e6); Table 6
FP_CONS_STEPS_PER_DAY = 8  # implicit Euler steps of 3 hours; Table 6
MC_N_PATHS_PAPER = 200_000  # Monte-Carlo paths of the joint SPX-VIX simulation; Table 6
MC_N_PATHS_RUN = 200_000  # executed Monte-Carlo paths
MC_STEPS_PER_DAY = 8  # Monte-Carlo steps per day; Table 6
MC_SEED = 12345  # random seed of the joint Monte-Carlo; not specified in the paper
N_CONSISTENCY_LEVELS = 66  # VIX levels x_b of Procedure 1; Section 4.3

# ---------------------------------------------------------------- exp_4 / exp_7: calibration outputs compared with the paper
PAPER_THETA_APRIL = (21.30, 21.51, 22.18, 22.30, 22.72, 23.12)  # calibrated theta_1..theta_6, Section 4.2
PAPER_ETA_APRIL = (4.62, 5.05, 5.50, 5.78, 6.05, 6.11)  # calibrated eta_1..eta_6, Section 4.2
PAPER_L_SHARES_APRIL = (0.58, 0.73, 0.80, 0.84, 0.70)  # share of quotes within bid-ask for L = 10..14, Table 4
PAPER_SHARE_APRIL = 0.84  # overall share of quotes within bid-ask at L = 13, Section 4.2
PAPER_PER_EXPIRY_SHARE_RANGE_APRIL = (0.62, 0.97)  # per-expiry share range, Section 4.2
FUTURES_TOLERANCE = 0.03  # maximal futures reproduction error in VIX points, Section 4.2

# ---------------------------------------------------------------- exp_3: parameter study (Section 3.2)
EXP3_K_GRID = (1.0, 3.0, 5.0, 8.0, 12.0, 16.0, 24.0)  # mean-reversion speeds of the study; Section 3.2
EXP3_RHO_GRID = (-1.0, -0.8, -0.6, -0.4, -0.2, 0.0)  # correlations of the rho panel (k = 16); Section 3.2
EXP3_RHO_FOR_K = -0.95  # correlation of the k panel; Section 3.2
EXP3_SPX_DAYS = 153  # SPX maturity T ~ 0.42 in calendar days (0.42 * 365); Section 3.2
EXP3_SPX_MONEYNESS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)  # strikes relative to the forward; Section 3.2 (grid not specified)
EXP3_N_PLOT_PATHS = 3  # number of VIX paths drawn in the path figure; not specified in the paper

# ---------------------------------------------------------------- exp_6: LV-VIX (Section 3.3, Appendix A.2)
LV_RATE = 0.0  # discount rate r in (3.8)/(3.9); zero rates as in the other experiments (not stated for April 2026)
LV_MAX_STRIKE = 100.0  # quotes with strikes up to this value enter the interpolation-function fit; Appendix A.2
LV_MIN_TIME_VALUE = 0.01  # minimal time value (VIX points) of a quote used in the fit; Appendix A.2
LV_K_MAX = 150.0  # upper end of the equally spaced strike grid K_1 < ... < K_L; not specified in the paper
LV_N_STRIKES = 601  # number of strike-grid points L; not specified in the paper
LV_N_SUBSTEPS = 8  # intermediate maturities per expiry interval for dC/dT in (3.8); not specified in the paper
LV_SMOOTHING = 0.5  # smoothing factor of the bivariate spline of sigma_LV between expiries; not specified in the paper
LV_SIGMA_MAX = 6.0  # cap on sigma_LV (lognormal units) to keep the Dupire ratio finite; not specified in the paper
LV_SIGMA_MIN = 0.05  # floor on sigma_LV; not specified in the paper
LV_PROJ_X_LO = 10.0  # lower end of the VIX range of the weighted L2 projection (2.19); not specified in the paper
LV_PROJ_X_HI = 60.0  # upper end of the VIX range of the weighted L2 projection (2.19); not specified in the paper
LV_PDE_X_MIN = 1.0  # lower end of the geometric VIX grid of the Feynman-Kac PDEs; not specified in the paper
LV_PDE_X_MAX = 1.0e10  # upper end of the geometric VIX grid of the Feynman-Kac PDEs (heavy right tail); not specified in the paper
LV_PDE_N_X = 3000  # VIX grid points of the Feynman-Kac PDEs; not specified in the paper
LV_PDE_STEPS_PER_DAY = 2  # Crank-Nicolson steps per day of the Feynman-Kac PDEs; not specified in the paper
LV_MC_N_PATHS = 200_000  # paths of the VIX repricing check; not specified in the paper
LV_MC_STEPS_PER_DAY = 4  # time steps per day of the VIX repricing check; not specified in the paper
