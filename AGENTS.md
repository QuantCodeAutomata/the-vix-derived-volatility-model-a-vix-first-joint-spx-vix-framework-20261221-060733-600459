# Guide for coding agents

Implements Zaugg and Grzelak, *The VIX-Derived Volatility Model: A VIX-first Joint SPX-VIX Framework* (arXiv:2608.01479v2): GBM and Heston checks of the coupling function, the SBS-VIX model calibrated to VIX futures/options, the coupling function and SPX skew fit (27 Apr 2026), the LV-VIX extension and the stress test (20 Nov 2026).

## Layout
- `src/` flat library modules: `config.py` (all parameters), `vdv_gbm.py`, `heston_vdv.py`, `poly_projection.py`, `sbs_vix.py`, `kolmogorov.py` (forward Kolmogorov solver), `vix_calibration.py`, `joint_market.py`, `joint_pipeline.py`, `joint_report.py`, `lv_vix.py`, `lv_coupling.py`, `black.py`, `market_quotes.py`, `market_setup.py`.
- `exp/` one script per experiment (`python -m exp.<name>`); `data/data_loader.py` the only market-data access (Massive REST option chains and quotes, cache under `data/cache/`, git-ignored); `tests/` pytest suite; `results/` aggregate tables, static plots and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`; put `MASSIVE_API_KEY` in an uncommitted `.env` (see `.env.example`).
- Tests: `python -m pytest -m "not market_data"` (all tests: `python -m pytest`).
- Experiments (paper configuration): `python -m exp.exp1_gbm --full`, then `exp.exp2_heston`, `exp.exp3_parameter_study`, `exp.exp4_calibration`, `exp.exp5_joint_april`, `exp.exp6_lv_vix`, `exp.exp7_stress`; or `./reproduce.sh`.

## Conventions
- Parameters only in `src/config.py` as module-level variables with source comments; `_PAPER` and `_RUN` variants where a run could be reduced.
- Data only through `data/`; never commit downloaded data, caches, time series or `.html` plots; API keys only in `.env`.
- Market-data tests carry the `market_data` marker and skip without keys.
- Rerunning an experiment overwrites its files in `results/`; numbers and verdicts in `results/RESULTS.md` must then be checked against the new files and updated by hand.
