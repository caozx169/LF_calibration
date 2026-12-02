#!/usr/bin/env bash
# Complete run behind docs/calibration/experiments/20261129_13x13_degradation_operator.md.
# Run from the repository root:  bash docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/run_v4_all.sh
# Part 2 can be repeated alone: it only reads the fit JSONs of part 1.
set -euo pipefail
EV=docs/calibration/evidence/20261129_13x13_degradation_operator
bash $EV/scripts/run_v4_fits.sh
bash $EV/scripts/run_v4_postfit.sh
echo V4_ALL_DONE
