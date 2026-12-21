#!/usr/bin/env bash
# Runs the tests and every experiment of the paper's configuration (needs MASSIVE_API_KEY for the market experiments).
set -e
python -m pytest -m "not market_data"
python -m exp.exp1_gbm --full
python -m exp.exp2_heston
python -m exp.exp3_parameter_study
python -m exp.exp4_calibration
python -m exp.exp5_joint_april
python -m exp.exp6_lv_vix
python -m exp.exp7_stress
