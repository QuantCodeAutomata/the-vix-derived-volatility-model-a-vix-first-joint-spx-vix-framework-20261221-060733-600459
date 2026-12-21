"""Experiment 4: SBS-VIX calibration to VIX futures and options on 2026-04-27 (Section 4.2, Tables 3-4).

Run from the repository root: ``python -m exp.exp4_calibration``.
Writes aggregate calibration tables, a metrics file and the smile-fit figure to results/.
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
from src.market_setup import load_expiry_quotes  # noqa: E402
from src.vix_calibration import calibrate_sbs_vix, model_implied_vols  # noqa: E402

RESULTS = Path("results")


def calibrate(k: float, lower: float, spot: float, eq, days, mid_weight: float = C.CALIB_MID_WEIGHT):
    """Calibrate the VIX process for given (k, L) on the loaded quotes."""
    return calibrate_sbs_vix(k, lower, spot, days, eq, C.FP_CALIB_N_GRID, C.FP_CALIB_Z_MIN, C.FP_CALIB_Z_MAX,
                             C.FP_CALIB_STEPS_PER_DAY, C.DAYS_PER_YEAR, mid_weight)


def main() -> None:
    t0 = time.time()
    eq, days = load_expiry_quotes("VIX", C.MARKET_DAY_APRIL, C.VIX_EXPIRIES_APRIL, C.MAX_VIX_STRIKE)
    n_quotes = [len(q.quotes) for q in eq]
    print("expiry days", days.tolist(), "quotes", n_quotes, "forwards", [round(q.forward, 3) for q in eq])
    rows, fits = [], {}
    for lower in C.L_GRID_APRIL:
        params, stats = calibrate(C.K_MEAN_REVERSION, lower, C.SPOT_VIX_APRIL, eq, days)
        fits[lower] = (params, stats)
        rows.append({"L": lower, "share_within_bid_ask": stats["share_within"],
                     "max_abs_futures_error": float(np.max(np.abs(stats["futures_error"]))),
                     **{f"eta_{i + 1}": e for i, e in enumerate(params.eta)}})
        print("L", lower, round(stats["share_within"], 3), params.eta.round(2))
    sel = pd.DataFrame(rows)
    sel["paper_share"] = C.PAPER_L_SHARES_APRIL
    sel.to_csv(RESULTS / "exp4_L_selection.csv", index=False)

    sens = []
    for w in C.CALIB_MID_WEIGHT_SENSITIVITY:
        for lower in C.L_GRID_APRIL:
            _, st = calibrate(C.K_MEAN_REVERSION, lower, C.SPOT_VIX_APRIL, eq, days, w)
            sens.append({"mid_weight": w, "L": lower, "share_within_bid_ask": st["share_within"]})
    pd.DataFrame(sens).to_csv(RESULTS / "exp4_mid_weight_sensitivity.csv", index=False)
    l_best = float(sel.loc[sel.share_within_bid_ask.idxmax(), "L"])
    params, stats = fits[C.L_LOWER_BOUND_APRIL]
    table = pd.DataFrame({
        "expiry": C.VIX_EXPIRIES_APRIL, "T": params.breaks, "n_quotes": n_quotes,
        "market_forward": [q.forward for q in eq], "model_futures": stats["futures"],
        "futures_error": stats["futures_error"], "theta": params.theta, "paper_theta": C.PAPER_THETA_APRIL,
        "eta": params.eta, "paper_eta": C.PAPER_ETA_APRIL,
        "within_bid_ask": [c[0] for c in stats["per_expiry_counts"]],
        "share_within": stats["per_expiry_share"],
    })
    table.to_csv(RESULTS / "exp4_calibrated_parameters.csv", index=False)
    sqrt_2k = float(np.sqrt(2 * C.K_MEAN_REVERSION))
    metrics = {
        "k": C.K_MEAN_REVERSION, "L_used": C.L_LOWER_BOUND_APRIL, "L_best_in_grid": l_best,
        "mid_weight": C.CALIB_MID_WEIGHT, "total_quotes": int(sum(n_quotes)), "share_within_bid_ask": stats["share_within"],
        "paper_share_within_bid_ask": C.PAPER_SHARE_APRIL,
        "per_expiry_share_min": float(stats["per_expiry_share"].min()),
        "per_expiry_share_max": float(stats["per_expiry_share"].max()),
        "max_abs_futures_error": float(np.max(np.abs(stats["futures_error"]))),
        "futures_tolerance": C.FUTURES_TOLERANCE, "sqrt_2k": sqrt_2k,
        "eta_above_sqrt_2k": [bool(e > sqrt_2k) for e in params.eta],
        "max_abs_theta_diff_vs_paper": float(np.max(np.abs(params.theta - np.array(C.PAPER_THETA_APRIL)))),
        "max_abs_eta_diff_vs_paper": float(np.max(np.abs(params.eta - np.array(C.PAPER_ETA_APRIL)))),
        "runtime_seconds": time.time() - t0,
    }
    (RESULTS / "exp4_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    grid = stats["grid"]
    for m, ax in enumerate(axes.ravel()):
        q = eq[m]
        iv = model_implied_vols(grid, stats["densities"][m], q)
        s = q.quotes
        ax.vlines(s.strike, 100 * s.iv_bid, 100 * s.iv_ask, color="grey", label="market bid-ask")
        ax.plot(s.strike, 100 * iv, "r.-", label="SBS-VIX model")
        ax.set(title=f"T={q.maturity:.3f} ({C.VIX_EXPIRIES_APRIL[m]})", xlabel="strike", ylabel="implied vol (%)")
        ax.legend()
    fig.suptitle("VIX smiles, k=16, L=13, 2026-04-27")
    fig.tight_layout()
    fig.savefig(RESULTS / "exp4_vix_smiles.png", dpi=110)


if __name__ == "__main__":
    main()
