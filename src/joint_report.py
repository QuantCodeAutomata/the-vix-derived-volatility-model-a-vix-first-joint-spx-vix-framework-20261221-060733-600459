"""Aggregate summaries and static figures of the joint SPX-VIX market experiments."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.sbs_vix import SbsParams  # noqa: E402


def coupling_summary(params: SbsParams, coupling: dict) -> dict:
    """Terminal and t0 quadratic coefficients (a0, a1, a2) of psi and the zeros of psi (Section 4.3)."""
    return {"terminal_coeffs_a0_a1_a2": [float(c) for c in coupling["terminal"]],
            "t0_coeffs_a0_a1_a2": [float(c) for c in coupling["coeffs"][0]],
            "zero_terminal": float(coupling["zero_terminal"]), "zero_t0": float(coupling["zero_t0"]),
            "zero_by_day": {str(d): float(z) for d, z in coupling["zero_by_day"].items()}}


def consistency_summary(cons: pd.DataFrame, level_split: float = 20.0) -> pd.DataFrame:
    """Largest |m_hat/x_b^2 - 1| per maturity, overall and for levels above ``level_split`` (rows = maturities)."""
    rows = []
    for t, g in cons.groupby("T"):
        g = g.reset_index(drop=True)
        i = g.rel_dev.abs().idxmax()
        rows.append({"T": t, "max_abs_rel_dev": abs(g.rel_dev[i]), "at_level": g.x_b[i],
                     "max_abs_rel_dev_above_20": g.rel_dev[g.x_b > level_split].abs().max()})
    return pd.DataFrame(rows)


def plot_consistency(cons: pd.DataFrame, path: Path, title: str) -> None:
    """m_hat(x_b) against x_b^2 and the relative deviation per maturity."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for t, g in cons.groupby("T"):
        axes[0].plot(g.x_b**2, g.m_hat, ".", label=f"T={t:.3f}")
        axes[1].plot(g.x_b, 100 * g.rel_dev, label=f"T={t:.3f}")
    lim = [0, cons.x_b.max() ** 2]
    axes[0].plot(lim, lim, "k--", lw=0.8)
    axes[0].set(xlabel="$x_b^2$", ylabel=r"$\hat m(x_b)$", title=f"Conditional consistency, {title}")
    axes[1].set(xlabel="VIX level $x_b$", ylabel="relative deviation (%)", xlim=(cons.x_b.min(), 40))
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_spx_smiles(smiles: pd.DataFrame, path: Path, title: str, rho: float | None = None) -> None:
    """Model implied vol against market bid/ask/mid, one panel per SPX maturity (first rho unless given)."""
    rho = smiles.rho.iloc[0] if rho is None else rho
    sm = smiles[smiles.rho == rho]
    mats = sorted(sm["T"].unique())
    ncol = min(3, len(mats))
    nrow = int(np.ceil(len(mats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax, t in zip(axes.ravel(), mats):
        g = sm[sm["T"] == t]
        ax.fill_between(g.moneyness, 100 * g.bid_iv, 100 * g.ask_iv, color="lightgray", label="market bid-ask")
        ax.plot(g.moneyness, 100 * g.mid_iv, "k.", ms=3, label="market mid")
        ax.plot(g.moneyness, 100 * g.model_iv, "r-", label=f"model, rho={rho}")
        ax.set(title=f"T={t:.3f}", xlabel="K / forward", ylabel="implied vol (%)", xlim=(0.7, 1.3))
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"SPX implied volatilities, {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
