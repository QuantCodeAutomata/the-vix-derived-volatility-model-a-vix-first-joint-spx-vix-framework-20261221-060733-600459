"""Experiment 3: SBS-VIX parameter study, effect of mean reversion k and correlation rho (Section 3.2, Figures 3-5).

Run from the repository root: ``python -m exp.exp3_parameter_study``.
Uses the VIX options and futures of 2026-04-27; writes aggregate tables and static figures to results/.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.black import implied_vol  # noqa: E402
from src.joint_pipeline import build_coupling, run_joint_simulation  # noqa: E402
from src.market_setup import load_expiry_quotes  # noqa: E402
from src.sbs_vix import SbsParams, quadratic_zero  # noqa: E402
from src.vix_calibration import calibrate_sbs_vix  # noqa: E402

RESULTS = Path("results")


def spx_smile(s_samples: np.ndarray, moneyness: np.ndarray, maturity: float) -> np.ndarray:
    """SPX implied vols at forward moneyness ``moneyness`` from simulated terminal samples (mean rescaled to 1)."""
    s = np.sort(s_samples / s_samples.mean())
    prices = np.maximum(s[None, :] - moneyness[:, None], 0.0).mean(axis=1)
    return implied_vol(prices, 1.0, moneyness, maturity)


def simulate_vix_paths(params: SbsParams, n_paths: int, days: int, seed: int) -> np.ndarray:
    """Exact lognormal-factor VIX paths on a daily grid (Section 3.2); the same normals are used for every k."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / C.DAYS_PER_YEAR
    z = rng.standard_normal((days, n_paths))
    y = np.full(n_paths, C.SPOT_VIX_APRIL - params.lower)
    out = np.zeros((days + 1, n_paths))
    out[0] = y + params.lower
    for n in range(days):
        m = params.piece(n * dt)
        th, eta = params.theta[m], params.eta[m]
        y = (y * np.exp(-params.k * dt) + (th - params.lower) * (1 - np.exp(-params.k * dt))) * np.exp(
            eta * np.sqrt(dt) * z[n] - 0.5 * eta**2 * dt)
        out[n + 1] = y + params.lower
    return out


def main() -> None:
    t0 = time.time()
    eq, days = load_expiry_quotes("VIX", C.MARKET_DAY_APRIL, C.VIX_EXPIRIES_APRIL, C.MAX_VIX_STRIKE)
    mny = np.asarray(C.EXP3_SPX_MONEYNESS)
    t_spx = C.EXP3_SPX_DAYS / C.DAYS_PER_YEAR
    rows, k_smiles, fits, paths = [], {}, {}, {}
    for k in C.EXP3_K_GRID:
        params, st = calibrate_sbs_vix(k, C.L_LOWER_BOUND_APRIL, C.SPOT_VIX_APRIL, days, eq, C.FP_CALIB_N_GRID,
                                       C.FP_CALIB_Z_MIN, C.FP_CALIB_Z_MAX, C.FP_CALIB_STEPS_PER_DAY, C.DAYS_PER_YEAR,
                                       C.CALIB_MID_WEIGHT)
        fits[k] = params
        coupling = build_coupling(params, C.T_F_DAYS, C.THETA_DAYS, C.STEPS_PER_DAY_COUPLING, C.DAYS_PER_YEAR,
                                  C.ODE_RTOL, C.ODE_ATOL)
        sim = run_joint_simulation(params, C.SPOT_VIX_APRIL, coupling, (C.EXP3_RHO_FOR_K,), C.MC_N_PATHS_RUN,
                                   C.MC_STEPS_PER_DAY, C.T_F_DAYS + C.THETA_DAYS, C.DAYS_PER_YEAR,
                                   (C.EXP3_SPX_DAYS,), C.MC_SEED)
        iv = spx_smile(sim["s"][0, 0], mny, t_spx)
        k_smiles[k] = iv
        eta_t = lambda t: float(params.eta[params.piece(t)])  # noqa: E731
        rows.append({"k": k, "share_within_bid_ask": st["share_within"], "max_abs_futures_error": float(np.max(np.abs(st["futures_error"]))),
                     "eta_t0": eta_t(0.0), "eta_t0.2": eta_t(0.2),
                     "local_vol_eta_at_VIX20_t0.2": eta_t(0.2) * (1 - C.L_LOWER_BOUND_APRIL / 20.0),
                     "zero_psi_t0": quadratic_zero(coupling["coeffs"][0], -np.inf),
                     "floor_share": sim["floor_share"],
                     **{f"spx_iv_{m:.2f}": float(v) for m, v in zip(mny, iv)}})
        print(rows[-1], flush=True)
        if k in (1.0, 16.0):
            paths[k] = simulate_vix_paths(params, C.EXP3_N_PLOT_PATHS, 180, C.MC_SEED)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "exp3_k_study.csv", index=False)

    params16 = fits[16.0]
    coupling = build_coupling(params16, C.T_F_DAYS, C.THETA_DAYS, C.STEPS_PER_DAY_COUPLING, C.DAYS_PER_YEAR,
                              C.ODE_RTOL, C.ODE_ATOL)
    sim = run_joint_simulation(params16, C.SPOT_VIX_APRIL, coupling, C.EXP3_RHO_GRID, C.MC_N_PATHS_RUN,
                               C.MC_STEPS_PER_DAY, C.T_F_DAYS + C.THETA_DAYS, C.DAYS_PER_YEAR, (C.EXP3_SPX_DAYS,), C.MC_SEED)
    rho_smiles = {r: spx_smile(sim["s"][i, 0], mny, t_spx) for i, r in enumerate(C.EXP3_RHO_GRID)}
    pd.DataFrame([{"rho": r, **{f"spx_iv_{m:.2f}": float(v) for m, v in zip(mny, iv)}}
                  for r, iv in rho_smiles.items()]).to_csv(RESULTS / "exp3_rho_study.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (k, p) in zip(axes, paths.items()):
        ax.plot(np.arange(p.shape[0]) / C.DAYS_PER_YEAR, p)
        ax.axhline(C.L_LOWER_BOUND_APRIL, color="k", ls="--", label="L = 13")
        ax.set(title=f"Simulated VIX paths, k = {k:g}", xlabel="t (years)", ylabel="VIX")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp3_vix_paths.png", dpi=110)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k, iv in k_smiles.items():
        axes[0].plot(mny, 100 * iv, label=f"k = {k:g}")
    for r, iv in rho_smiles.items():
        axes[1].plot(mny, 100 * iv, label=f"rho = {r:g}")
    axes[0].set(title=f"SPX implied vol, T = {t_spx:.2f}, rho = {C.EXP3_RHO_FOR_K}", xlabel="K / forward", ylabel="implied vol (%)")
    axes[1].set(title="SPX implied vol, k = 16", xlabel="K / forward", ylabel="implied vol (%)")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp3_spx_smiles.png", dpi=110)
    json.dump({"runtime_seconds": time.time() - t0, "n_paths": C.MC_N_PATHS_RUN, "spx_days": C.EXP3_SPX_DAYS},
              open(RESULTS / "exp3_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
