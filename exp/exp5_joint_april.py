"""Experiment 5: coupling function, conditional consistency analysis and SPX-skew fit on 2026-04-27 (Section 4.3).

Run from the repository root: ``python -m exp.exp5_joint_april``.
Writes aggregate tables, a metrics file and static figures to results/.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.joint_market import paper_parameter_run, run_market_day, spx_fit  # noqa: E402
from src.joint_report import consistency_summary, coupling_summary, plot_consistency, plot_spx_smiles  # noqa: E402

RESULTS = Path("results")


def main() -> None:
    t0 = time.time()
    out = run_market_day(C.MARKET_DAY_APRIL, C.VIX_EXPIRIES_APRIL, C.SPX_EXPIRIES_APRIL, C.SPOT_VIX_APRIL,
                         C.L_LOWER_BOUND_APRIL, C.K_MEAN_REVERSION, (C.RHO_CALIBRATED,), C.MC_N_PATHS_RUN, C.MC_SEED)
    cons_sum = consistency_summary(out["consistency"])
    cons_sum.to_csv(RESULTS / "exp5_consistency_summary.csv", index=False)
    out["reprice"].to_csv(RESULTS / "exp5_vix_repricing.csv", index=False)
    spx = out["spx"]
    spx["mad"].to_csv(RESULTS / "exp5_spx_mad.csv", index=False)
    plot_consistency(out["consistency"], RESULTS / "exp5_consistency.png", "April 27, 2026")
    plot_spx_smiles(spx["smiles"], RESULTS / "exp5_spx_smiles.png", "April 27, 2026")
    mad = spx["mad"]
    ref = paper_parameter_run(out["cal"]["days"], C.PAPER_THETA_APRIL, C.PAPER_ETA_APRIL, C.SPOT_VIX_APRIL,
                              C.L_LOWER_BOUND_APRIL, C.K_MEAN_REVERSION, C.MC_N_PATHS_RUN, C.MC_SEED)
    ref_spx = spx_fit({"params": ref["params"]}, ref["coupling"], C.SPOT_VIX_APRIL, C.MARKET_DAY_APRIL,
                      C.SPX_EXPIRIES_APRIL, (C.RHO_CALIBRATED,), C.MC_N_PATHS_RUN, C.MC_SEED)
    ref_spx["mad"].to_csv(RESULTS / "exp5_spx_mad_paper_parameters.csv", index=False)
    consistency_summary(ref["consistency"]).to_csv(RESULTS / "exp5_consistency_summary_paper_parameters.csv", index=False)
    plot_consistency(ref["consistency"], RESULTS / "exp5_consistency_paper_parameters.png",
                     "April 27, 2026, paper-reported theta and eta")
    metrics = {
        "paper_parameters_run": {**coupling_summary(ref["params"], ref["coupling"]), "floor_share": ref["floor_share"],
                                  "spx_mad_overall": float(ref_spx["mad"].mad_all.mean()),
                                  "spx_mad_per_maturity": ref_spx["mad"].mad_all.tolist(),
                                  "spx_mad_85_108_per_maturity": ref_spx["mad"].mad_85_108.tolist()},
        **coupling_summary(out["cal"]["params"], out["coupling"]),
        "paper": {"terminal": [-287.3, 10.81, 0.797], "t0": [-258.6, -7.01, 1.389],
                  "zero_terminal": 13.38, "zero_t0": 16.40, "zero_60": 14.56, "floor_share": 0.0077,
                  "max_rel_dev_first_maturity": 0.042, "mad_overall": 0.87, "mad_range": [0.73, 1.00],
                  "futures_tolerance": 0.04, "bid_ask_count": "142 of 170"},
        "floor_share": spx["floor_share"],
        "max_abs_futures_diff_Xtilde_vs_market": float(np.max(np.abs(out["reprice"].E_Xtilde - out["reprice"].market_future))),
        "max_abs_futures_diff_X_vs_market": float(np.max(np.abs(out["reprice"].E_X - out["reprice"].market_future))),
        "max_iv_diff_by_maturity": out["reprice"].max_iv_diff_vol_points.tolist(),
        "bid_ask_X": int(out["reprice"].within_bid_ask_X.sum()),
        "bid_ask_Xtilde": int(out["reprice"].within_bid_ask_Xtilde.sum()),
        "n_quotes_reprice": int(out["reprice"].n_quotes.sum()),
        "spx_mad_overall": float(mad.mad_all.mean()), "spx_mad_per_maturity": mad.mad_all.tolist(),
        "spx_mad_85_108_per_maturity": mad.mad_85_108.tolist(),
        "spx_maturities": mad["T"].tolist(), "n_paths": C.MC_N_PATHS_RUN,
        "runtime_seconds": time.time() - t0,
    }
    (RESULTS / "exp5_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
