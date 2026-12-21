"""End-to-end market pipeline of Section 4 / Appendix D: calibration, coupling function, consistency, SPX fit.

Shared by exp_5 (2026-04-27) and exp_7 (2026-11-20); every step calls the components of src/.
"""

import numpy as np
import pandas as pd

from src import config as C
from src.joint_pipeline import (build_coupling, consistency_table, m_hat, reprice_floor, run_joint_simulation,
                                spx_mad, spx_model_vols, vix_levels)
from src.kolmogorov import LogGrid
from src.market_setup import load_expiry_quotes
from src.sbs_vix import SbsParams
from src.vix_calibration import calibrate_sbs_vix


def calibrate_vix_process(day: str, vix_expiries: tuple[str, ...], spot_vix: float, lower: float, k: float) -> dict:
    """Load the VIX quotes of ``day`` and calibrate theta (closed form) and eta (forward PDE) for given (k, L)."""
    eq, days = load_expiry_quotes("VIX", day, vix_expiries, C.MAX_VIX_STRIKE)
    params, stats = calibrate_sbs_vix(k, lower, spot_vix, days, eq, C.FP_CALIB_N_GRID, C.FP_CALIB_Z_MIN,
                                      C.FP_CALIB_Z_MAX, C.FP_CALIB_STEPS_PER_DAY, C.DAYS_PER_YEAR, C.CALIB_MID_WEIGHT)
    return {"eq": eq, "days": days, "params": params, "stats": stats}


def consistency_and_repricing(cal: dict, coupling: dict) -> dict:
    """Procedure 1 at the VIX maturities T <= T_F and at T_F, and repricing of the VIX with X~ = m_hat^{1/2}."""
    params, days = cal["params"], cal["days"]
    grid = LogGrid(params.lower, C.FP_CONS_Z_MIN, C.FP_CONS_Z_MAX, C.FP_CONS_N_GRID)
    levels = vix_levels(params.lower, C.N_CONSISTENCY_LEVELS)
    maturities = [int(d) for d in days if d <= C.T_F_DAYS] + [C.T_F_DAYS]
    cons, reprice = [], []
    for t_days in maturities:
        m = m_hat(params, coupling, grid, levels, t_days, C.THETA_DAYS, C.FP_CONS_STEPS_PER_DAY, C.DAYS_PER_YEAR)
        tab = consistency_table(m, levels)
        tab.insert(0, "T", t_days / C.DAYS_PER_YEAR)
        cons.append(tab)
        if t_days in days:
            i = int(np.flatnonzero(days == t_days)[0])
            q = cal["eq"][i]
            res = reprice_floor(cal["stats"]["grid"], cal["stats"]["densities"][i], levels, m, q)
            reprice.append({"T": t_days / C.DAYS_PER_YEAR, "market_future": q.forward, "n_quotes": len(q.quotes),
                            "E_X": res["X"]["future"], "E_Xtilde": res["Xtilde"]["future"],
                            "max_iv_diff_vol_points": 100 * res["max_iv_diff"],
                            "within_bid_ask_X": res["X"]["within"], "within_bid_ask_Xtilde": res["Xtilde"]["within"]})
    return {"consistency": pd.concat(cons, ignore_index=True), "reprice": pd.DataFrame(reprice)}


def spx_fit(cal: dict, coupling: dict, spot_vix: float, day: str, spx_expiries: tuple[str, ...], rhos: tuple[float, ...],
            n_paths: int, seed: int) -> dict:
    """Simulate (X, S) and compare model SPX implied vols with the market mid at every SPX expiry.

    Expiries beyond T_F + Theta are skipped. Returns per-(rho, expiry) MAD tables and the model/market smiles.
    """
    sq, sdays = load_expiry_quotes("SPX", day, spx_expiries)
    horizon = C.T_F_DAYS + C.THETA_DAYS
    keep = [i for i, d in enumerate(sdays) if d <= horizon]
    record = tuple(int(sdays[i]) for i in keep)
    sim = run_joint_simulation(cal["params"], spot_vix, coupling, rhos, n_paths,
                               C.MC_STEPS_PER_DAY, horizon, C.DAYS_PER_YEAR, record, seed)
    rows, smiles = [], []
    for r, rho in enumerate(rhos):
        for j, i in enumerate(keep):
            q = sq[i]
            iv = spx_model_vols(sim["s"][r, j], q.quotes, q.maturity, q.forward)
            mny = q.quotes.strike.to_numpy() / q.forward
            rows.append({"rho": rho, "T": q.maturity, "n_quotes": len(q.quotes),
                         "mad_all": spx_mad(iv, q.quotes, mny, (0.0, np.inf)),
                         "mad_85_108": spx_mad(iv, q.quotes, mny, (0.85, 1.08))})
            smiles.append(pd.DataFrame({"rho": rho, "T": q.maturity, "moneyness": mny, "model_iv": iv,
                                        "mid_iv": q.quotes.iv_mid, "bid_iv": q.quotes.iv_bid,
                                        "ask_iv": q.quotes.iv_ask}))
    return {"mad": pd.DataFrame(rows), "smiles": pd.concat(smiles, ignore_index=True),
            "floor_share": sim["floor_share"], "x_samples": sim["x"]}


def run_market_day(day: str, vix_expiries: tuple[str, ...], spx_expiries: tuple[str, ...], spot_vix: float,
                   lower: float, k: float, rhos: tuple[float, ...], n_paths: int, seed: int) -> dict:
    """Calibration, coupling function, consistency analysis, repricing and SPX fit for one market snapshot."""
    cal = calibrate_vix_process(day, vix_expiries, spot_vix, lower, k)
    coupling = build_coupling(cal["params"], C.T_F_DAYS, C.THETA_DAYS, C.STEPS_PER_DAY_COUPLING, C.DAYS_PER_YEAR,
                              C.ODE_RTOL, C.ODE_ATOL)
    cons = consistency_and_repricing(cal, coupling)
    spx = spx_fit(cal, coupling, spot_vix, day, spx_expiries, rhos, n_paths, seed)
    return {"cal": cal, "coupling": coupling, **cons, "spx": spx}


def paper_parameter_run(vix_days: np.ndarray, theta: tuple[float, ...], eta: tuple[float, ...], spot_vix: float,
                        lower: float, k: float, n_paths: int, seed: int) -> dict:
    """Coupling function, floor share and Procedure 1 for the SBS-VIX parameters (theta, eta) given by the paper."""
    params = SbsParams(k, lower, vix_days / C.DAYS_PER_YEAR, np.array(theta), np.array(eta))
    coupling = build_coupling(params, C.T_F_DAYS, C.THETA_DAYS, C.STEPS_PER_DAY_COUPLING, C.DAYS_PER_YEAR,
                              C.ODE_RTOL, C.ODE_ATOL)
    horizon = C.T_F_DAYS + C.THETA_DAYS
    sim = run_joint_simulation(params, spot_vix, coupling, (C.RHO_CALIBRATED,), n_paths, C.MC_STEPS_PER_DAY, horizon,
                               C.DAYS_PER_YEAR, (horizon,), seed)
    grid = LogGrid(lower, C.FP_CONS_Z_MIN, C.FP_CONS_Z_MAX, C.FP_CONS_N_GRID)
    levels = vix_levels(lower, C.N_CONSISTENCY_LEVELS)
    cons = []
    for t_days in [int(d) for d in vix_days if d <= C.T_F_DAYS] + [C.T_F_DAYS]:
        m = m_hat(params, coupling, grid, levels, t_days, C.THETA_DAYS, C.FP_CONS_STEPS_PER_DAY, C.DAYS_PER_YEAR)
        tab = consistency_table(m, levels)
        tab.insert(0, "T", t_days / C.DAYS_PER_YEAR)
        cons.append(tab)
    return {"params": params, "coupling": coupling, "floor_share": sim["floor_share"],
            "consistency": pd.concat(cons, ignore_index=True)}
