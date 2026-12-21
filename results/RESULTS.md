# Replication results

Paper: *The VIX-Derived Volatility Model: A VIX-first Joint SPX-VIX Framework*, Nicola F. Zaugg and Lech A. Grzelak (arXiv:2608.01479v2 [q-fin.MF], December 2026).

All numbers below are read from the files in `results/` written by the final run of the experiment commands in `README.md`.
Every experiment was run in the paper's configuration (100,000 paths for exp_1; 200,000 paths, 8 steps per day, the grids of Table 6 for the market experiments); no scale was reduced.

Verdict rule: *reproduced* = within the paper's range or within 10% of the paper's value with the same sign; *not reproduced* = opposite sign or more than 50% away (or a qualitative result that fails); otherwise *partially reproduced*.

## Data used

| Item | Paper | Used here |
|---|---|---|
| VIX and SPX option quotes (27 Apr 2026 and 20 Nov 2026, 4:30 PM ET) | Theta Data | Massive REST option contracts and quotes (last quote up to 16:30 ET per contract, `data/data_loader.py`) |
| VIX futures | CBOE settlement prices | Not served by the Massive plan used (no futures entitlement); forwards implied by put-call parity of each VIX expiry's own quotes (zero rates) are used for both dates |
| Spot VIX | Theta Data | The paper's values 18.02 and 35.89 are set in `src/config.py`; SPX forwards come from put-call parity of the SPX quotes |
| OHLCV bars | – | Not needed (option experiments), the QuantX Dataloader is not called |

exp_1, exp_2 are purely synthetic, as in the paper.

## Deviations from the paper

* **Quote source.** Massive option quotes replace Theta Data quotes. The quote sets differ: 214 VIX quotes with strikes up to 60 on 27 Apr (paper 201), 221 on 20 Nov (paper 212), 182 vs 170 quotes in the repricing check of exp_5, 154 vs 148 in exp_7. Quote-dependent numbers (share of quotes within bid-ask, calibrated theta and eta, coupling-function coefficients of the market experiments) therefore differ from the paper. The test that isolates this: exp_5 repeated with the paper's printed theta and eta reproduces the paper's coupling function, zeros and floor share (see exp_5); evaluating the paper's printed eta on our quotes gives 64.5% of quotes within bid-ask against 79.0% for our own calibration (exp_4), so the gap in fit is a property of the quote set, not of the optimiser (a finer eta scan changes nothing).
* **Futures.** Put-call-parity forwards replace CBOE settlements on 27 Apr (the paper's forwards 20.05, 21.09, 21.95, 22.20, 22.57, 23.00 vs ours 20.03, 21.07, 21.87, 22.14, 22.68, 23.01) and, as in the paper, on 20 Nov (first forward 27.35 vs paper 26.975; the cause of this 0.37-point difference is not identified, it can come from the quote snapshot time or the parity-implied forward).
* **Calibration weight.** The paper does not give the weight of the distance to the mid in the calibration objective; 0.3 is used (sensitivity to 0, 0.1, 1, 3 is in `exp4_mid_weight_sensitivity.csv`; L = 13 has the highest share within bid-ask for weights 0.3, 1 and 3, while L = 11 does for weights 0 and 0.1).
* **Numerical settings not given by the paper** (domain/grids of the Heston backward PDE of exp_2, the PDE grid of exp_6, optimiser bounds, random seed) are listed with the note "not specified in the paper" in `src/config.py`.
* **Realized exp_6 setup.** The paper gives no numbers for LV-VIX; the numerical choices (grid size, Crank-Nicolson time stepping, spline smoothing, projection order, blending width) are our own and listed in `src/config.py`.
* Sample dates are the paper's (27 Apr 2026, 20 Nov 2026).

## exp_1 – GBM-driven VDV model: Monte-Carlo validation of the consistent coupling function

Setup: Section 2.3; 100,000 paths, 600 steps, Theta = 1/12, sigma = 0.7, rho in {-0.6, -0.3, 0}. Files: `exp1_metrics.json`, `exp1_vix_implied_vol.csv`, `exp1_spx_implied_vol.csv`, `exp1_spx_vs_paper.csv`, `exp1_vix_iv.png`, `exp1_spx_iv.png`.

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Coupling constant c | 0.98 | 0.9797 | reproduced |
| VIX implied vol, all maturities, strikes 0.5–1.7 ATM | flat 69.7% | mean 69.99%, max deviation from 70% 0.23 vol pts | reproduced |
| VIX implied vol of X vs reconstructed X̃ | identical | max difference 0.0 vol pts | reproduced |
| SPX IV, rho = -0.6, 0.75 ATM | 27.3% | 26.2% | reproduced (4.0%) |
| SPX IV, rho = -0.3, 0.75 | 26.0% | 24.8% | reproduced (4.6%) |
| SPX IV, rho = 0, 0.75 | 24.0% | 23.0% | reproduced (4.1%) |
| SPX IV, ATM (rho = -0.6 / -0.3 / 0) | 19.3 / 19.8 / 20.4% | 19.8 / 20.1 / 20.3% | reproduced (2.7% / 1.7% / 0.3%) |
| SPX IV, 1.6 ATM (rho = -0.6 / -0.3 / 0) | 18.7 / 22.9 / 26.4% | 18.1 / 22.5 / 25.7% | reproduced (3.1% / 1.9% / 2.5%) |
| Skew slope monotone in rho | yes | yes | reproduced |

The largest SPX difference is 1.2 vol points (rho = -0.3, 0.75 ATM, always the same sign, lower than the paper). The cause was not identified (the paper does not specify the strike grid or the implied-volatility inversion used, and no seed or time-grid check was run).

## exp_2 – Polynomial-projection recovery of the Heston coupling function in the VDV framework

Setup: Section 2.8, kappa = 2, eta = 0.04, xi = 0.5, Theta = 30/365 (B = 0.92213). Files: `exp2_heston_table.csv`, `exp2_heston_metrics.json`, `exp2_heston_projection.png`.

| Coefficient | Paper approx. | Paper exact | Here approx. | Here exact | Verdict |
|---|---|---|---|---|---|
| a2 | 1.084442 | 1.084443 | 1.084442583 | 1.084442597 | reproduced |
| a1 | -4.74e-8 | 0 | 1.4e-13 | 0 | reproduced (zero to the paper's precision) |
| a0 | -0.0033771 | -0.003378 | -0.0033777033 | -0.0033777039 | reproduced |

Spatial domain, grid, projection range and time steps are not specified in the paper (`src/config.py`); the sensitivity entries in `exp2_heston_metrics.json` (projection range, grid, time steps) change a2 by at most 7e-6 and a0 by at most 5e-5 in relative terms.

## exp_3 – SBS-VIX model parameter study: effect of mean-reversion speed k and correlation rho

Setup: Section 3.2, L = 13, April 27 2026 quotes, 200,000 paths, 8 steps per day, T = 153/365 = 0.42, rho = -0.95 for the k study, k = 16 for the rho study. Files: `exp3_k_study.csv`, `exp3_rho_study.csv`, `exp3_metrics.json`, `exp3_vix_paths.png`, `exp3_spx_smiles.png`.

| k | eta(t = 0) here / paper | eta(t = 0.2) here / paper | local vol at VIX 20, t = 0.2, here / paper | Verdict (eta) |
|---|---|---|---|---|
| 1 | 3.54 / 3.5 | 2.56 / 2.3 | 0.90 / 0.8 | partially reproduced (11% at t = 0.2) |
| 3 | 3.70 / 3.7 | 3.89 / 2.9 | 1.36 / 1.0 | partially reproduced (34% above at t = 0.2, non-monotone in k) |
| 5 | 3.85 / 3.8 | 3.53 / 3.4 | 1.24 / 1.4 | reproduced |
| 8 | 4.08 / 4.1 | 4.29 / 4.1 | 1.50 / 1.8 | reproduced |
| 12 | 4.39 / 4.3 | 4.82 / 4.8 | 1.69 / 2.1 | reproduced |
| 16 | 4.70 / 4.6 | 5.46 / 5.5 | 1.91 / 2.4 | reproduced |

Local volatility at VIX 20: partially reproduced for every k (11–20% off for k = 1, 5, 8, 12, 16; 36% above for k = 3). The non-monotone eta for k = 3 comes from the calibration to the quotes (a finer eta scan gives the same minimiser); the share of quotes within bid-ask for k = 1, 3, 5, 8 is only 50.5, 44.4, 60.3, 47.7%, against 78–81% for k ≥ 12 (not compared with the paper, which reports only k ≥ 12).

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Share within bid-ask, k = 12 / 16 / 24 | 83–85% | 78.5 / 79.0 / 80.8% | reproduced (within 6%) |
| Zero of psi_t0, k = 12 / 16 | 13.8 / 16.4 | 12.18 / 14.21 | partially reproduced (12% / 13%) |
| Zero of psi_t0, k = 1 | 5.1 | none found | not reproduced |
| Floor share, k = 12 | 0% | 0.0% | reproduced |
| Floor share, k = 16 | 0.8% | 0.0007% | not reproduced |
| Floor share, k = 24 | 19% | 11.2% | partially reproduced |
| SPX ATM IV, k = 1…8 (rho = -0.95) | ≈18% | 18.8 / 18.5 / 18.5 / 18.2% | reproduced |
| SPX ATM IV, k = 12 / 16 | 17.5 / 17.0% | 18.1 / 17.8% | reproduced (3.4% / 4.5%) |
| SPX IV at strike 1.3, k = 1 → 16 | 14.0 → 11.0% | 14.4 → 11.1% | reproduced |
| Left wing independent of k | yes | 0.7 strike: 33.3 → 32.9% | reproduced |
| SPX IV at 1.3, k = 16, rho = -1 / 0 | 10.5 / 25.0% | 10.7 / 25.0% | reproduced |
| Skew slope monotone in rho | yes | yes | reproduced |
| Paths: k = 1 smooth persistent excursions, k = 16 short sharp spikes | qualitative | see `exp3_vix_paths.png` | reproduced |

The floor share and the zero of psi at k = 16 depend on the calibrated theta and eta: exp_5 with the paper's printed theta and eta gives zero 16.41 and floor share 0.72% (paper 16.40 and 0.77%), so these differences originate in the quote set, not in the coupling-function code.

## exp_4 – SBS-VIX calibration to VIX futures and options: April 27, 2026

Setup: Section 4.2, k = 16, grid of 1300 points on [log 1e-3, log 5000], 6-hour implicit Euler steps. Files: `exp4_calibrated_parameters.csv`, `exp4_L_selection.csv`, `exp4_mid_weight_sensitivity.csv`, `exp4_metrics.json`, `exp4_vix_smiles.png`.

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Futures reproduced within 0.03 | yes | max error 0.019 | reproduced |
| theta_1…6 | 21.30, 21.51, 22.18, 22.30, 22.72, 23.12 | 21.27, 21.48, 22.09, 22.25, 22.90, 23.10 | reproduced (all within 1%) |
| eta_1…6 | 4.62, 5.05, 5.50, 5.78, 6.05, 6.11 | 4.70, 5.04, 5.46, 5.65, 5.83, 5.68 | reproduced (largest difference 7% at eta_6) |
| Share within bid-ask, all quotes | 84% (201 quotes) | 79.0% (214 quotes) | reproduced (6%) |
| Share per expiry | 62% … 97% | 67.5% … 90.5% | partially reproduced (third expiry 82% vs 97%) |
| L = 10 / 11 / 12 / 13 / 14 | 58 / 73 / 80 / 84 / 70% | 65.9 / 73.4 / 72.9 / 79.0 / 54.7% | L = 13 is the maximum (reproduced); values: 11, 12, 13 reproduced, 10 and 14 partially reproduced (14% and 22%) |
| eta_4, eta_5, eta_6 > sqrt(2k) = 5.66 | all three | eta_5, eta_6 (eta_4 = 5.651, marginally below) | partially reproduced |

## exp_5 – Coupling function, conditional consistency analysis and joint SPX-VIX calibration (April 27, 2026)

Setup: Section 4.3, rho = -0.95, 200,000 paths, 8 steps per day, Procedure 1 with 66 levels, 2000 grid points, 3-hour steps. Two runs: with theta/eta calibrated here (`exp5_*.csv` without suffix) and with the paper's printed theta and eta (`*_paper_parameters.*`). Files: `exp5_metrics.json`, `exp5_consistency_summary*.csv`, `exp5_vix_repricing.csv`, `exp5_spx_mad*.csv`, `exp5_consistency*.png`, `exp5_spx_smiles.png`.

| Metric | Paper | Paper's theta, eta | Calibrated here | Verdict (paper's theta, eta / calibrated) |
|---|---|---|---|---|
| Terminal a2, a1, a0 | 0.797, 10.81, -287.3 | 0.7968, 10.83, -287.43 | 0.991, 4.90, -243.0 | reproduced / not reproduced (a1), partially (a2, a0) |
| Zero at T_F | 13.38 | 13.38 | 13.38 | reproduced / reproduced |
| psi_t0 coefficients | 1.389, -7.01, -258.6 | 1.3879, -7.00, -259.07 | 1.389, -5.63, -200.6 | reproduced / partially |
| Zero at t0 | 16.40 | 16.41 | 14.21 | reproduced / partially (13%) |
| Zero at t = 60/365 | 14.56 | 14.57 | 13.34 | reproduced / partially (8%) |
| Floor active on | 0.77% of steps | 0.72% | 0.0007% | reproduced / not reproduced |
| Worst consistency deviation, first maturity | 4.2% | 5.5% (at x = 13.02) | 0.25% | partially / not reproduced |
| Consistency deviation at later maturities | ≤ 0.4% | 1.25%, 0.86%, 0.23%, 0.07%, 0.07% (T = 0.14 … 0.41) | ≤ 0.18% | not reproduced for the 2nd and 3rd maturity, reproduced afterwards / reproduced |
| Consistency deviation at T_F | ≤ 0.07% | 0.069% | 0.053% | reproduced / reproduced |
| Consistency above VIX level 20 | ≤ 0.43% | ≤ 0.53% | ≤ 0.23% | partially / reproduced |
| Futures of X̃ within 0.04 of market | yes | – | max 0.017 | reproduced |
| Max IV difference X̃ vs X (vol pts), 5 maturities | 0.50, 0.27, 0.15, 0.06, 0.01 | – | 0.24, 0.06, 0.02, 0.01, 0.02 | partially (below the paper's values, since the floor is rarely active here) |
| Bid-ask count X̃ vs X | 142 of 170, unchanged | – | 142 vs 142 of 182 | reproduced (count unchanged) |
| SPX MAD over all quotes, overall (0.73–1.00 per maturity) | 0.87 | 1.40 (1.03–3.00 per maturity) | 1.35 (0.95–2.87) | not reproduced / not reproduced |
| SPX MAD over 85–108% of the forward | not stated | 0.92–1.01 per maturity | 0.67–0.98 (mean 0.87) | – |

The paper does not state the strike range of its mean absolute deviation. Over all quotes the first maturity (T = 0.049) is off by 2.9–3.0 vol points; the paper also notes that the model skew is too flat for deep OTM puts at the first maturity. Over the 85–108% forward range the mean is 0.87 vol points (the paper's number) with 0.67–0.98 per maturity (paper 0.73–1.00); this reading of the paper's statistic is an interpretation, not stated in the paper. The SPX fit uses the calibrated rho = -0.95 only.

## exp_6 – LV-VIX local-volatility extension: exact VIX smile calibration via an adjusted Dupire formula

The paper reports no numbers for LV-VIX (Figure A.9 is schematic), so no verdicts against paper values apply; the paper's qualitative expectations are checked. Files: `exp6_metrics.json`, `exp6_smile_fit.csv`, `exp6_fit_per_expiry.csv`, `exp6_local_vol_surface.csv`, `exp6_consistency.csv`, `exp6_mc_repricing.csv`, `exp6_lv_vix.png`.

* Interpolation scheme: 256 quotes (strikes up to 100, time value ≥ 0.01 VIX points), five-parameter interpolation function per expiry; RMS implied-vol error per expiry 2.37, 1.25, 0.85, 1.65, 1.62, 1.84 vol points; 97.7% of quotes within bid-ask (per expiry 93–100%). The calibration to the smile is therefore close but not exact: the paper's "exact up to interpolation error" claim is only partially reproduced (nonzero RMS error, first expiry largest).
* Local-volatility surface: positive, smooth between expiries, increasing in strike (first expiry: 1.10 at K = 15, 5.68 at K = 100 for the first expiry's surface `exp6_local_vol_surface.csv`), constant beyond boundaries.
* Coupling function: terminal curve a0, a1, a2 = -254.5, 2.97, 1.094 by the polynomial scheme; psi is negative on 15–18% of the VIX grid 10–100 (first positive level 15.0 at t0, 14.1 at 60 days, 14.0 at T_F), so flooring is needed; the maximum relative consistency deviation of Procedure 1 is 18.5%. Monte-Carlo repricing of the VIX options with the LV process: 91.4% of quotes within bid-ask, maximum forward error 0.06 VIX points. Component check (`tests/test_lv_and_consistency.py`): the polynomial scheme applied to a driftless GBM VIX recovers the analytic constant c = sigma² Theta/(e^(sigma² Theta) − 1) to 1e-3.

## exp_7 – Stress test: joint SPX-VIX calibration during the NVDA crisis (20 November 2026)

Setup: Appendix D, k = 16, same numerical settings as April, rho = -0.95 carried over. Files: `exp7_L_selection.csv`, `exp7_k_study.csv`, `exp7_calibrated_parameters.csv`, `exp7_consistency_summary.csv`, `exp7_vix_repricing.csv`, `exp7_spx_mad.csv`, `exp7_metrics.json`, `exp7_consistency.png`, `exp7_spx_smiles.png`.

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Selected L | 11 | 11 | reproduced |
| Share within bid-ask at L = 11 | 64% of 212 | 70.6% of 221 | partially reproduced (10.3%) |
| L = 6 / 8 / 10 / 12 / 13 / 14 | 17 / 25 / 57 / 55 / 41 / 29% | 15.8 / 27.1 / 57.0 / 62.9 / 32.1 / 19.0% | L = 6, 8, 10 reproduced; 12, 13, 14 partially reproduced (14%, 22%, 34%) |
| k = 24 share / floor share | 73% / 28% | 73.8% / 27.8% | reproduced |
| Floor share at k = 16 | 2.45% | 2.39% | reproduced |
| theta_1…6 | 22.78, 24.76, 24.33, 23.87, 23.90, 23.52 | 23.33, 25.03, 24.57, 24.07, 24.08, 23.69 | reproduced (≤ 2.4%) |
| eta_1…6 | 3.57, 4.29, 4.61, 4.85, 5.03, 5.03 | 3.51, 4.21, 4.52, 4.72, 4.89, 4.95 | reproduced (≤ 3%) |
| Futures reproduced within 0.03 | yes | max 0.025 | reproduced |
| Terminal polynomial | 1.303 x² - 10.64 x - 96.17 | 1.345 x² - 12.11 x - 87.05 | reproduced (a2, a0), partially (a1, 14%) |
| Zero at T_F / t0 | 13.60 / 16.10 | 13.72 / 16.43 | reproduced |
| psi_t0 | 1.947 x² - 27.85 x - 56.15 | 1.976 x² - 29.50 x - 49.02 | reproduced (a2, a1), partially (a0, 12.7%) |
| Worst consistency deviation (first maturity, x = 11.02) | 12.7% | 13.05% | reproduced |
| Deviation at T_F | 5.0% | 5.4% | reproduced |
| Deviation above level 20 | ≤ 0.14% | ≤ 0.28% | not reproduced (both below 0.3%) |
| Futures of X̃ within 0.03 of market | yes | max 0.071 | not reproduced |
| Max IV difference X̃ vs X | 0.89 vol pts | 3.25 (first maturity), 1.86, 0.75, 0.69 | not reproduced |
| Bid-ask count X̃ vs X | 91 vs 90 of 148 | 94 (X̃) vs 96 (X) of 154 | reproduced (essentially unchanged) |
| SPX MAD overall | 0.94 (0.22–1.75 per maturity) | 2.06 (1.12–3.70) | not reproduced |
| Weekly expiries (7, 14, 21 d), all quotes | 0.22, 0.46, 1.12 | 3.70, 2.95, 2.16 | not reproduced |
| Weekly expiries, 85–108% of forward | 0.90, 0.49, 1.09 | 1.17, 0.63, 1.16 | partially reproduced (30%, 29%, 6%) |
| MAD for rho = -1 / -0.9 relative to -0.95 | 0.89 < 0.94 < 1.05 | 1.87 < 2.06 < 2.17 | reproduced (ordering) |

The paper does not state the strike range over which its MAD values are computed; the weekly figures match far better over the 85–108% range. The largest deviations are in deep out-of-the-money puts of the short expiries, where the model skew is too flat (as for the first maturity of exp_5). The first VIX expiry is fitted with a forward of 27.35 against the paper's 26.975 and with 14 of 40 quotes within bid-ask (paper 10 of 38); the larger repricing deviations at the first maturities occur where the floor is active at the lowest VIX levels; their cause beyond the quote difference was not identified.

## Not reproduced

* Per-strike model-versus-quote tables behind the paper's smile figures (Figures 6–8, D.12) are not written; the smiles are shown as static plots and the fits as aggregate statistics.
* The paper's CBOE VIX futures settlement prices and Theta Data quotes are not available; see "Deviations from the paper".
* Quantitative LV-VIX results: the paper has none.
