"""Experiment 7: stress test on 2026-11-20 (Appendix D, Tables D.8-D.9, Figures D.10-D.12).

Run from the repository root: ``python -m exp.exp7_stress``.
Writes aggregate tables, a metrics file and static figures to results/.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.joint_market import run_market_day  # noqa: E402
from src.joint_pipeline import build_coupling, run_joint_simulation  # noqa: E402
from src.joint_report import consistency_summary, coupling_summary, plot_consistency, plot_spx_smiles  # noqa: E402
from src.market_setup import load_expiry_quotes  # noqa: E402
from src.vix_calibration import calibrate_sbs_vix  # noqa: E402

RESULTS = Path("results")
K_FLOOR_PATHS = 50_000  # paths used to measure the floor share for the alternative k values (aggregate statistic only)


def select_lower_bound(eq, days) -> pd.DataFrame:
    """Table D.8: share of VIX quotes within bid-ask for each candidate L at k = 16."""
    rows = []
    for lower in C.L_GRID_STRESS:
        _, st = calibrate_sbs_vix(C.K_MEAN_REVERSION, lower, C.SPOT_VIX_STRESS, days, eq, C.FP_CALIB_N_GRID,
                                  C.FP_CALIB_Z_MIN, C.FP_CALIB_Z_MAX, C.FP_CALIB_STEPS_PER_DAY, C.DAYS_PER_YEAR,
                                  C.CALIB_MID_WEIGHT)
        rows.append({"L": lower, "share_within_bid_ask": st["share_within"]})
        print("L", lower, round(st["share_within"], 3), flush=True)
    return pd.DataFrame(rows)


def study_mean_reversion(eq, days) -> pd.DataFrame:
    """Share within bid-ask and floor share of psi for k in K_GRID_STRESS at L = 11."""
    rows = []
    for k in C.K_GRID_STRESS:
        params, st = calibrate_sbs_vix(k, C.L_LOWER_BOUND_STRESS, C.SPOT_VIX_STRESS, days, eq, C.FP_CALIB_N_GRID,
                                       C.FP_CALIB_Z_MIN, C.FP_CALIB_Z_MAX, C.FP_CALIB_STEPS_PER_DAY, C.DAYS_PER_YEAR,
                                       C.CALIB_MID_WEIGHT)
        coupling = build_coupling(params, C.T_F_DAYS, C.THETA_DAYS, C.STEPS_PER_DAY_COUPLING, C.DAYS_PER_YEAR,
                                  C.ODE_RTOL, C.ODE_ATOL)
        sim = run_joint_simulation(params, C.SPOT_VIX_STRESS, coupling, (C.RHO_CALIBRATED,), K_FLOOR_PATHS,
                                   C.MC_STEPS_PER_DAY, C.T_F_DAYS + C.THETA_DAYS, C.DAYS_PER_YEAR, (), C.MC_SEED)
        rows.append({"k": k, "share_within_bid_ask": st["share_within"], "floor_share": sim["floor_share"]})
        print("k", k, rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    eq, days = load_expiry_quotes("VIX", C.MARKET_DAY_STRESS, C.VIX_EXPIRIES_STRESS, C.MAX_VIX_STRIKE)
    print("VIX expiry days", days.tolist(), "quotes", [len(q.quotes) for q in eq],
          "forwards", [round(q.forward, 3) for q in eq], flush=True)
    sel = select_lower_bound(eq, days)
    sel["paper_share"] = (0.17, 0.25, 0.57, 0.64, 0.55, 0.41, 0.29)
    sel.to_csv(RESULTS / "exp7_L_selection.csv", index=False)
    kstudy = study_mean_reversion(eq, days)
    kstudy.to_csv(RESULTS / "exp7_k_study.csv", index=False)

    rhos = (-0.9, C.RHO_CALIBRATED, -1.0)
    out = run_market_day(C.MARKET_DAY_STRESS, C.VIX_EXPIRIES_STRESS, C.SPX_EXPIRIES_STRESS, C.SPOT_VIX_STRESS,
                         C.L_LOWER_BOUND_STRESS, C.K_MEAN_REVERSION, rhos, C.MC_N_PATHS_RUN, C.MC_SEED)
    params, stats = out["cal"]["params"], out["cal"]["stats"]
    table = pd.DataFrame({"expiry": C.VIX_EXPIRIES_STRESS, "T": params.breaks, "n_quotes": [len(q.quotes) for q in eq],
                          "market_forward": [q.forward for q in eq], "model_futures": stats["futures"],
                          "futures_error": stats["futures_error"], "theta": params.theta, "eta": params.eta,
                          "within_bid_ask": [c[0] for c in stats["per_expiry_counts"]]})
    table.to_csv(RESULTS / "exp7_calibrated_parameters.csv", index=False)
    consistency_summary(out["consistency"]).to_csv(RESULTS / "exp7_consistency_summary.csv", index=False)
    out["reprice"].to_csv(RESULTS / "exp7_vix_repricing.csv", index=False)
    spx = out["spx"]
    mad = spx["mad"]
    mad.to_csv(RESULTS / "exp7_spx_mad.csv", index=False)
    plot_consistency(out["consistency"], RESULTS / "exp7_consistency.png", "November 20, 2026")
    base = spx["smiles"][spx["smiles"].rho == C.RHO_CALIBRATED]
    plot_spx_smiles(base, RESULTS / "exp7_spx_smiles.png", "November 20, 2026", rho=C.RHO_CALIBRATED)

    main_mad = mad[mad.rho == C.RHO_CALIBRATED]
    metrics = {
        **coupling_summary(params, out["coupling"]),
        "paper": {"terminal": [-96.17, -10.64, 1.303], "t0": [-56.15, -27.85, 1.947], "zero_terminal": 13.60,
                  "zero_t0": 16.10, "floor_share": 0.0245, "max_rel_dev_first_maturity": 0.127,
                  "mad_overall": 0.94, "mad_range": [0.22, 1.75], "mad_weekly": [0.22, 0.46, 1.12],
                  "mad_rho_-0.9": 1.05, "mad_rho_-1.0": 0.89, "share_within_bid_ask": 0.64,
                  "theta": [22.78, 24.76, 24.33, 23.87, 23.90, 23.52], "eta": [3.57, 4.29, 4.61, 4.85, 5.03, 5.03]},
        "total_quotes": int(sum(len(q.quotes) for q in eq)),
        "share_within_bid_ask": stats["share_within"],
        "max_abs_futures_error": float(np.max(np.abs(stats["futures_error"]))),
        "floor_share": spx["floor_share"],
        "max_abs_futures_diff_Xtilde_vs_market": float(np.max(np.abs(out["reprice"].E_Xtilde - out["reprice"].market_future))),
        "max_iv_diff_by_maturity": out["reprice"].max_iv_diff_vol_points.tolist(),
        "bid_ask_X": int(out["reprice"].within_bid_ask_X.sum()),
        "bid_ask_Xtilde": int(out["reprice"].within_bid_ask_Xtilde.sum()),
        "n_quotes_reprice": int(out["reprice"].n_quotes.sum()),
        "spx_maturities": main_mad["T"].tolist(),
        "spx_mad_per_maturity": main_mad.mad_all.tolist(),
        "spx_mad_overall": float(main_mad.mad_all.mean()),
        "spx_mad_85_108_per_maturity": main_mad.mad_85_108.tolist(),
        "spx_mad_overall_by_rho": {str(r): float(g.mad_all.mean()) for r, g in mad.groupby("rho")},
        "n_paths": C.MC_N_PATHS_RUN, "runtime_seconds": time.time() - t0,
    }
    (RESULTS / "exp7_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
