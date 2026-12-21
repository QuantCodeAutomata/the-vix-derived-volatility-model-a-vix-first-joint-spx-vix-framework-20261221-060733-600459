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
