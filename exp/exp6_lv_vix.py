"""Experiment 6: LV-VIX local-volatility extension (Section 3.3, Appendix A.2).

Run from the repository root: ``python -m exp.exp6_lv_vix``.
Calibrates the interpolation functions nu_i to the VIX smiles of 2026-04-27, builds sigma_LV with the adjusted
Dupire formula (3.8), derives the coupling function with the polynomial approximation scheme (Section 2.5) and
checks the VIX smile reproduction and the conditional consistency. Writes aggregate tables, metrics and figures.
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
from src.lv_coupling import (consistency_residual, propagate_coupling, simulate_lv_vix,  # noqa: E402
                             terminal_curve)
from src.lv_vix import calibrate_lv_vix, dupire_local_vol, select_fit_quotes, slice_implied_vols  # noqa: E402
from src.market_setup import load_expiry_quotes  # noqa: E402
from src.sbs_vix import calibrate_theta  # noqa: E402

RESULTS = Path("results")
SIGMA_TABLE_STRIKES = (15, 20, 25, 30, 40, 60, 80, 100)


def smile_fit_table(eq, surface, expiry_index: int) -> pd.DataFrame:
    """Market mid vs surface implied vol of the quotes used in the fit, for one expiry."""
    q = select_fit_quotes(eq[expiry_index], C.LV_MAX_STRIKE, C.LV_MIN_TIME_VALUE)
    row = 1 + (expiry_index + 1) * C.LV_N_SUBSTEPS - C.LV_N_SUBSTEPS + C.LV_N_SUBSTEPS - 1
    iv = slice_implied_vols(surface["grid"], surface["prices"][row], eq[expiry_index].forward, q.strike.to_numpy(),
                            eq[expiry_index].maturity)
    return pd.DataFrame({"expiry_index": expiry_index + 1, "strike": q.strike.to_numpy(), "iv_mid": q.iv_mid.to_numpy(),
                         "iv_model": iv, "within_bid_ask": (iv >= q.iv_bid.to_numpy()) & (iv <= q.iv_ask.to_numpy())})


def main() -> None:
    t_start = time.time()
    eq, days = load_expiry_quotes("VIX", C.MARKET_DAY_APRIL, C.VIX_EXPIRIES_APRIL, C.LV_MAX_STRIKE)
    breaks = np.array([q.maturity for q in eq])
    futures = np.array([q.forward for q in eq])
    k, x0 = C.K_MEAN_REVERSION, C.SPOT_VIX_APRIL
    theta = calibrate_theta(k, x0, breaks, futures)
    print("theta", theta.round(2), "quotes", [len(q.quotes) for q in eq])

    surface = calibrate_lv_vix(k, theta, x0, eq, C.LV_RATE, C.LV_K_MAX, C.LV_N_STRIKES, C.LV_N_SUBSTEPS,
                               C.LV_MAX_STRIKE, C.LV_MIN_TIME_VALUE)
    fits = pd.concat([smile_fit_table(eq, surface, i) for i in range(len(eq))])
    fits.to_csv(RESULTS / "exp6_smile_fit.csv", index=False)
    per_expiry = fits.groupby("expiry_index").apply(
        lambda g: pd.Series({"n_quotes": len(g), "rms_iv_error_vol_points": 100 * np.sqrt(np.mean((g.iv_model - g.iv_mid) ** 2)),
                             "share_within_bid_ask": g.within_bid_ask.mean()}), include_groups=False)
    per_expiry.to_csv(RESULTS / "exp6_fit_per_expiry.csv")
    print(per_expiry)

    fit_strikes = np.concatenate([select_fit_quotes(q, C.LV_MAX_STRIKE, C.LV_MIN_TIME_VALUE).strike.to_numpy() for q in eq])
    k_lo, k_hi = float(fit_strikes.min()), float(fit_strikes.max())
    lv = dupire_local_vol(surface, k, C.LV_RATE, k_lo, k_hi, C.LV_SIGMA_MIN, C.LV_SIGMA_MAX, C.LV_SMOOTHING)
    sigma = lv["sigma"]
    rows = [{"T": float(t), **{f"K={s}": float(sigma(t, np.array([float(s)]))[0]) for s in SIGMA_TABLE_STRIKES}}
            for t in breaks]
    pd.DataFrame(rows).to_csv(RESULTS / "exp6_local_vol_surface.csv", index=False)

    window = C.THETA_DAYS / C.DAYS_PER_YEAR
    t_f = C.T_F_DAYS / C.DAYS_PER_YEAR
    x = np.geomspace(C.LV_PDE_X_MIN, C.LV_PDE_X_MAX, C.LV_PDE_N_X)
    a = terminal_curve(k, theta, breaks, sigma, x, t_f, window, C.LV_PDE_STEPS_PER_DAY, C.DAYS_PER_YEAR,
                       C.LV_PROJ_X_LO, C.LV_PROJ_X_HI)
    psi = propagate_coupling(k, theta, breaks, sigma, x, a, C.T_F_DAYS, C.THETA_DAYS, C.LV_PDE_STEPS_PER_DAY,
                             C.DAYS_PER_YEAR)
    print("terminal polynomial (a0, a1, a2)", a)

    # Positivity and conditional consistency (Procedure 1 analogue on the PDE grid)
    levels = np.array([14.0, 16.0, 18.0, 20.0, 25.0, 30.0, 40.0, 60.0])
    cons_rows = []
    for j in (0, 30, 60, 90, 120, 135, C.T_F_DAYS):
        m = consistency_residual(k, theta, breaks, sigma, x, psi, j, C.THETA_DAYS, C.LV_PDE_STEPS_PER_DAY,
                                 C.DAYS_PER_YEAR)
        for lv_x in levels:
            cons_rows.append({"t_days": j, "x_b": lv_x, "rel_dev": float(np.interp(lv_x, x, m) / lv_x**2 - 1.0)})
    cons = pd.DataFrame(cons_rows)
    cons.to_csv(RESULTS / "exp6_consistency.csv", index=False)

    # Monte-Carlo repricing of the VIX smile under the calibrated local volatility
    sim = simulate_lv_vix(k, theta, breaks, sigma, x0, breaks, C.LV_MC_N_PATHS, C.LV_MC_STEPS_PER_DAY,
                          C.DAYS_PER_YEAR, C.MC_SEED)
    mc_rows = []
    for i, (q, xs) in enumerate(zip(eq, sim)):
        strikes = q.quotes.strike.to_numpy()
        prices = np.maximum(xs[None, :] - strikes[:, None], 0.0).mean(axis=1)
        iv = implied_vol(prices, float(xs.mean()), strikes, q.maturity)
        inside = (iv >= q.quotes.iv_bid.to_numpy()) & (iv <= q.quotes.iv_ask.to_numpy())
        mc_rows.append({"expiry": C.VIX_EXPIRIES_APRIL[i], "market_forward": q.forward, "mc_forward": float(xs.mean()),
                        "n_quotes": len(strikes), "share_within_bid_ask": float(inside.mean()),
                        "rms_iv_vs_mid_vol_points": float(100 * np.sqrt(np.nanmean((iv - q.quotes.iv_mid.to_numpy()) ** 2)))})
    mc = pd.DataFrame(mc_rows)
    mc.to_csv(RESULTS / "exp6_mc_repricing.csv", index=False)
    print(mc)

    zero_t = {int(j): float(x[np.argmax((psi[j] > 0) & (x > 10.0))]) for j in (0, 60, C.T_F_DAYS)}
    sel = (x >= 10) & (x <= 100)
    metrics = {
        "theta": theta.tolist(), "n_fit_quotes": int(len(fits)),
        "nu_coefficients": surface["nu_coefficients"].tolist(),
        "surface_fit_rms_vol_points": per_expiry.rms_iv_error_vol_points.tolist(),
        "surface_fit_share_within_bid_ask": per_expiry.share_within_bid_ask.tolist(),
        "surface_fit_share_within_bid_ask_overall": float(fits.within_bid_ask.mean()),
        "sigma_lv_min": float(lv["raw"].min()), "sigma_lv_max": float(lv["raw"].max()),
        "terminal_polynomial_a0_a1_a2": a.tolist(),
        "psi_negative_share_of_grid_10_100": {int(j): float((psi[j][sel] < 0).mean()) for j in (0, 60, C.T_F_DAYS)},
        "psi_first_positive_level_above_10": zero_t,
        "max_abs_consistency_rel_dev": float(cons.rel_dev.abs().max()),
        "mc_share_within_bid_ask_overall": float((mc.share_within_bid_ask * mc.n_quotes).sum() / mc.n_quotes.sum()),
        "mc_max_abs_forward_error": float((mc.mc_forward - mc.market_forward).abs().max()),
        "runtime_seconds": time.time() - t_start,
    }
    (RESULTS / "exp6_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for i, g in fits.groupby("expiry_index"):
        axes[0].plot(g.strike, 100 * g.iv_mid, "k.", alpha=0.4)
        axes[0].plot(g.strike, 100 * g.iv_model, "-", label=f"expiry {i}")
    axes[0].set(title="VIX smiles: market mid (dots) vs LV-VIX surface", xlabel="strike", ylabel="implied vol (%)")
    axes[0].legend()
    ks = lv["strikes"]
    for t in breaks:
        axes[1].plot(ks, sigma(t, ks), label=f"T={t:.3f}")
    axes[1].set(title="Local volatility sigma_LV(T, K)", xlabel="K", ylabel="sigma_LV")
    axes[1].legend()
    for j in (0, 60, C.T_F_DAYS):
        axes[2].plot(x[(x > 8) & (x < 60)], psi[j][(x > 8) & (x < 60)], label=f"t={j}/365")
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].set(title="Coupling function psi_t (LV-VIX)", xlabel="VIX level x", ylabel="psi")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp6_lv_vix.png", dpi=110)


if __name__ == "__main__":
    main()
