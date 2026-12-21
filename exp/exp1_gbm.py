"""Experiment 1: GBM-driven VDV model, Monte-Carlo check of the consistent coupling (Section 2.3, Fig. 1).

Run from the repository root: ``python -m exp.exp1_gbm [--full]``.
Only aggregate tables (by maturity, moneyness, rho) and plots are written.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (EXP1_MATURITIES, EXP1_N_PATHS_PAPER, EXP1_N_PATHS_RUN, EXP1_N_STEPS,  # noqa: E402
                        EXP1_RHOS, EXP1_SIGMA, EXP1_SPX_MONEYNESS, EXP1_THETA, EXP1_VIX_MONEYNESS,
                        EXP1_X0, SEED)
from src.vdv_gbm import (gbm_coupling_constant, simulate_gbm_vdv, spx_implied_vols,  # noqa: E402
                         vix_implied_vols)

RESULTS = Path("results")
# Reference SPX implied vols at T = 8/12 read from Fig. 1 of the paper: {moneyness: {rho: IV}}.
PAPER_REF = {
    0.75: {-0.6: 0.273, -0.3: 0.260, 0.0: 0.240},
    1.0: {-0.6: 0.193, -0.3: 0.198, 0.0: 0.204},
    1.6: {-0.6: 0.187, -0.3: 0.229, 0.0: 0.264},
}
PAPER_VIX_IV = 0.697
REF_MATURITY = EXP1_MATURITIES[0]


def run_vix(rho: float, n_paths: int) -> pd.DataFrame:
    """VIX implied vol table (flat-vol check) built from the X_T samples of one run."""
    sims = simulate_gbm_vdv(rho, n_paths=n_paths)
    rows = []
    for T in EXP1_MATURITIES:
        iv_x, iv_xt, exact = vix_implied_vols(sims[T][0], T, EXP1_VIX_MONEYNESS)
        for m, a, b, e in zip(EXP1_VIX_MONEYNESS, iv_x, iv_xt, exact):
            rows.append({"maturity": T, "moneyness": m, "iv_simulated_X": a,
                         "iv_reconstructed_Xtilde": b, "iv_exact_flat": e})
    return pd.DataFrame(rows)


def run_spx(n_paths: int) -> pd.DataFrame:
    """SPX implied vol table over rho, maturity and moneyness."""
    rows = []
    for rho in EXP1_RHOS:
        sims = simulate_gbm_vdv(rho, n_paths=n_paths)
        for T in EXP1_MATURITIES:
            iv = spx_implied_vols(sims[T][1], T, EXP1_SPX_MONEYNESS)
            for m, v in zip(EXP1_SPX_MONEYNESS, iv):
                rows.append({"rho": rho, "maturity": T, "moneyness": m, "implied_vol": v})
    return pd.DataFrame(rows)


def paper_comparison(spx: pd.DataFrame) -> pd.DataFrame:
    """Compare simulated SPX implied vols at T = 8/12 with the paper reference points."""
    rows = []
    for m, by_rho in PAPER_REF.items():
        for rho, ref in by_rho.items():
            sel = spx[(spx.rho == rho) & np.isclose(spx.maturity, REF_MATURITY)
                      & np.isclose(spx.moneyness, m)]
            sim = float(sel.implied_vol.iloc[0])
            rows.append({"rho": rho, "maturity": REF_MATURITY, "moneyness": m,
                         "iv_simulated": sim, "iv_paper": ref, "diff_vol_points": 100 * (sim - ref)})
    return pd.DataFrame(rows)


def plot_vix(vix: pd.DataFrame, path: Path) -> None:
    """Plot VIX implied vol against K/ATM for each maturity."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for T in EXP1_MATURITIES:
        d = vix[np.isclose(vix.maturity, T)]
        ax.plot(d.moneyness, d.iv_simulated_X, "o-", label=f"simulated X_T, T={12 * T:.0f}/12")
        ax.plot(d.moneyness, d.iv_reconstructed_Xtilde, "x--", label=f"reconstructed, T={12 * T:.0f}/12")
    ax.axhline(EXP1_SIGMA, color="k", ls=":", label=f"exact flat vol {EXP1_SIGMA}")
    ax.set_xlabel("Strike / ATM forward (K/X0)")
    ax.set_ylabel("VIX option implied volatility")
    ax.set_title("GBM-driven VDV: VIX smile reproduction")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_spx(spx: pd.DataFrame, path: Path) -> None:
    """Plot SPX implied vol against K/ATM, one panel per maturity, one curve per rho."""
    fig, axes = plt.subplots(1, len(EXP1_MATURITIES), figsize=(12, 4), sharey=True)
    for ax, T in zip(axes, EXP1_MATURITIES):
        for rho in EXP1_RHOS:
            d = spx[(spx.rho == rho) & np.isclose(spx.maturity, T)]
            ax.plot(d.moneyness, d.implied_vol, "o-", ms=3, label=f"rho={rho}")
        ax.set_title(f"T = {12 * T:.0f}/12")
        ax.set_xlabel("Strike / ATM forward (K/S0)")
    axes[0].set_ylabel("SPX implied volatility")
    axes[0].legend()
    fig.suptitle("GBM-driven VDV: SPX implied volatility skew")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    """Run the experiment and write tables, metrics and plots to results/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's number of paths")
    n_paths = EXP1_N_PATHS_PAPER if parser.parse_args().full else EXP1_N_PATHS_RUN
    RESULTS.mkdir(exist_ok=True)

    vix = run_vix(EXP1_RHOS[0], n_paths)
    spx = run_spx(n_paths)
    comp = paper_comparison(spx)
    vix.to_csv(RESULTS / "exp1_vix_implied_vol.csv", index=False)
    spx.to_csv(RESULTS / "exp1_spx_implied_vol.csv", index=False)
    comp.to_csv(RESULTS / "exp1_spx_vs_paper.csv", index=False)
    plot_vix(vix, RESULTS / "exp1_vix_iv.png")
    plot_spx(spx, RESULTS / "exp1_spx_iv.png")

    metrics = {
        "n_paths": n_paths, "n_steps": EXP1_N_STEPS, "seed": SEED,
        "coupling_constant_c": gbm_coupling_constant(EXP1_SIGMA, EXP1_THETA),
        "vix_iv_mean": float(vix.iv_simulated_X.mean()),
        "vix_iv_paper": PAPER_VIX_IV,
        "vix_max_abs_dev_from_sigma_vol_points": float(100 * (vix.iv_simulated_X - EXP1_SIGMA).abs().max()),
        "vix_max_abs_dev_reconstructed_from_sigma_vol_points":
            float(100 * (vix.iv_reconstructed_Xtilde - EXP1_SIGMA).abs().max()),
        "vix_max_abs_diff_X_vs_Xtilde_vol_points":
            float(100 * (vix.iv_simulated_X - vix.iv_reconstructed_Xtilde).abs().max()),
        "vix_exact_inversion_max_abs_err_vol_points": float(100 * (vix.iv_exact_flat - EXP1_SIGMA).abs().max()),
        "spx_vs_paper_max_abs_diff_vol_points": float(comp.diff_vol_points.abs().max()),
        "spx_vs_paper": comp.to_dict(orient="records"),
        "spx_nan_count": int(spx.implied_vol.isna().sum()),
        "x0": EXP1_X0,
    }
    with open(RESULTS / "exp1_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(comp.to_string(index=False))
    print({k: v for k, v in metrics.items() if k != "spx_vs_paper"})


if __name__ == "__main__":
    main()
