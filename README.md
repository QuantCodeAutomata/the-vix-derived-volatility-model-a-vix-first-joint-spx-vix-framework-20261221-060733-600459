# The VIX-Derived Volatility Model: A VIX-first Joint SPX-VIX Framework

Replication of Nicola F. Zaugg and Lech A. Grzelak, *The VIX-Derived Volatility Model: A VIX-first Joint SPX-VIX Framework*, arXiv:2608.01479v2 [q-fin.MF], December 2026.

The VIX is modelled first and calibrated to VIX futures and options; a coupling function maps it to the instantaneous SPX variance consistently with the rolling-window VIX definition. The repository implements:

| Experiment | Paper section | Module / script |
|---|---|---|
| exp_1 GBM-driven VDV model, Monte-Carlo validation | 2.3 | `exp/exp1_gbm.py` |
| exp_2 Polynomial-projection recovery of the Heston coupling function | 2.5-2.8, Table 1 | `exp/exp2_heston.py` |
| exp_3 SBS-VIX parameter study (k and rho) | 3.2 | `exp/exp3_parameter_study.py` |
| exp_4 SBS-VIX calibration to VIX futures and options (27 Apr 2026) | 4.2 | `exp/exp4_calibration.py` |
| exp_5 Coupling function, consistency analysis, SPX skew fit (27 Apr 2026) | 4.3 | `exp/exp5_joint_april.py` |
| exp_6 LV-VIX local-volatility extension | 3.3, Appendix A.2 | `exp/exp6_lv_vix.py` |
| exp_7 Stress test, 20 Nov 2026 | Appendix D | `exp/exp7_stress.py` |

Findings, deviations and items not reproduced: `results/RESULTS.md`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in MASSIVE_API_KEY (option quotes); DATALOADER_API_KEY is unused by these experiments
```

exp_1 and exp_2 are synthetic and need no keys. exp_3-exp_7 use option quotes from the Massive REST API (`data/data_loader.py`), cached outside the repository.

## Run

```bash
python -m pytest -m "not market_data"   # unit tests on synthetic inputs
python -m pytest                         # also the market-data tests (need MASSIVE_API_KEY)
python -m exp.exp1_gbm --full            # paper configuration: 100,000 paths
python -m exp.exp2_heston
python -m exp.exp3_parameter_study
python -m exp.exp4_calibration
python -m exp.exp5_joint_april
python -m exp.exp6_lv_vix
python -m exp.exp7_stress
./reproduce.sh                           # tests and all experiments
```

All experiments run in the paper's configuration (`src/config.py`; the `_PAPER` and `_RUN` values coincide), and write aggregate tables and static plots to `results/`.
