"""Experiment 2: polynomial-projection recovery of the Heston coupling function (Sections 2.5, 2.8, Table 1).

Run from the repository root: ``python -m exp.exp2_heston``.
Only the aggregate coefficient table, a metrics file and one projection plot are written.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (EXP2_ETA, EXP2_KAPPA, EXP2_N_T, EXP2_N_X, EXP2_POLY_DEGREE, EXP2_THETA,  # noqa: E402
                        EXP2_T_F, EXP2_X_MAX, EXP2_XI)
from src.heston_vdv import (exact_coupling_coefficients, heston_B, heston_vix_diffusion,  # noqa: E402
                            heston_vix_drift)
from src.poly_projection import (feynman_kac_integrated_moment, terminal_polynomial_from_projection,  # noqa: E402
                                 weighted_polynomial_fit)

RESULTS = Path("results")
# Table 1 of the paper: approximation and exact value of (a0, a1, a2).
PAPER_APPROX = (-0.0033771, -4.74265e-8, 1.084442)
PAPER_EXACT = (-0.003378, 0.0, 1.084443)
# The paper does not state the projection range of (2.18). The Heston-implied VIX concentrates
# in [x_min, ~0.5] (VIX up to 50%), so the default range is [x_min, PROJ_X_HI]; the upper part of the
# grid is excluded because the artificial upper boundary of the PDE perturbs the moments there.
PROJ_X_HI = 0.6
SENSITIVITY_RANGES = {
    "x_min..0.4": (None, 0.4),
    "0.1..1.0": (0.1, 1.0),
    "full_grid": (None, None),
}


def heston_fields():
    """Return time-dependent drift and diffusion callables of the Heston-implied VIX diffusion."""
    def mu(t: float, x: np.ndarray) -> np.ndarray:
        return heston_vix_drift(x, EXP2_KAPPA, EXP2_ETA, EXP2_XI, EXP2_THETA)

    def sigma(t: float, x: np.ndarray) -> np.ndarray:
        return heston_vix_diffusion(x, EXP2_KAPPA, EXP2_ETA, EXP2_XI, EXP2_THETA)

    return mu, sigma


def recover(x_grid: np.ndarray, n_steps: int, x_lo: float | None, x_hi: float | None) -> np.ndarray:
    """Recover (a0, a1, a2) on the given grid and projection range."""
    mu, sigma = heston_fields()
    return terminal_polynomial_from_projection(mu, sigma, x_grid, EXP2_T_F, EXP2_THETA, n_steps,
                                               EXP2_POLY_DEGREE, x_lo, x_hi)


def plot_projection(x_grid: np.ndarray, x_min: float, path: Path) -> None:
    """Plot Mbar^k(x) against its fitted polynomial for k = 1, 2."""
    mu, sigma = heston_fields()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, k in zip(axes, (1, 2)):
        moment = feynman_kac_integrated_moment(mu, sigma, k, x_grid, EXP2_T_F, EXP2_T_F + EXP2_THETA, EXP2_N_T)
        coef = weighted_polynomial_fit(x_grid, moment, k, None, PROJ_X_HI)
        sel = x_grid <= PROJ_X_HI
        ax.plot(x_grid[sel], moment[sel], label=f"PDE solution $\\bar M^{k}(x)$")
        ax.plot(x_grid[sel], np.polyval(coef[::-1], x_grid[sel]), "--", label=f"projection $p_{k}(x)$")
        ax.set_xlabel("VIX level x (decimal)")
        ax.set_ylabel(f"$\\bar M^{k}(x)$")
        ax.set_title(f"Heston: integrated moment of order {k}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Run the experiment, print the table and write the result files."""
    start = time.time()
    x_min = float(np.sqrt(EXP2_ETA * (1.0 - heston_B(EXP2_KAPPA, EXP2_THETA))))
    x_grid = np.linspace(x_min, EXP2_X_MAX, EXP2_N_X)
    exact = exact_coupling_coefficients(EXP2_KAPPA, EXP2_ETA, EXP2_THETA)
    approx = recover(x_grid, EXP2_N_T, None, PROJ_X_HI)
    table = pd.DataFrame(
        {
            "approximation": approx,
            "exact": exact,
            "paper approximation": PAPER_APPROX,
            "paper exact": PAPER_EXACT,
            "abs error": np.abs(approx - np.array(exact)),
        },
        index=["a0", "a1", "a2"],
    )
    RESULTS.mkdir(exist_ok=True)
    table.index.name = "coefficient"
    table.to_csv(RESULTS / "exp2_heston_table.csv", float_format="%.10g")
    plot_projection(x_grid, x_min, RESULTS / "exp2_heston_projection.png")

    sensitivity = {}
    for name, (lo, hi) in SENSITIVITY_RANGES.items():
        sensitivity[name] = dict(zip(("a0", "a1", "a2"), map(float, recover(x_grid, EXP2_N_T, lo, hi))))
    coarse_grid = np.linspace(x_min, EXP2_X_MAX, EXP2_N_X // 2)
    sensitivity["half_grid_half_steps"] = dict(
        zip(("a0", "a1", "a2"), map(float, recover(coarse_grid, EXP2_N_T // 2, None, PROJ_X_HI)))
    )
    metrics = {
        "n_x": EXP2_N_X,
        "n_t": EXP2_N_T,
        "x_min": x_min,
        "x_max": EXP2_X_MAX,
        "projection_range": [x_min, PROJ_X_HI],
        "B": heston_B(EXP2_KAPPA, EXP2_THETA),
        "relative_error": {n: float(abs(a - e) / abs(e)) if e else None for n, a, e in zip(("a0", "a1", "a2"), approx, exact)},
        "sensitivity": sensitivity,
        "runtime_seconds": time.time() - start,
    }
    with open(RESULTS / "exp2_heston_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(table.to_string(float_format=lambda v: f"{v:.8g}"))
    print(json.dumps(metrics["sensitivity"], indent=2))


if __name__ == "__main__":
    main()
