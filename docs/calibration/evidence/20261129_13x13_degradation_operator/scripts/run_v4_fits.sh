#!/usr/bin/env bash
# Part 1 (diagnose and all fits) of the run behind docs/calibration/experiments/20261129_13x13_degradation_operator.md (revision after the
# first independent review). One GPU process at a time; stops at the first failing step.
# Run from the repository root:  bash docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/run_v4_all.sh
set -euo pipefail
PY=C:/Users/Admin/.conda/envs/soap/python.exe
BASE=runs/20261129_degradation_operator
OUT=$BASE/v4
EV=docs/calibration/evidence/20261129_13x13_degradation_operator
CACHE="--cache-dir runs/20261129_raw_domain_mle_100m/raw_roi_cache"
CAL="--calib-json runs/20261129_raw_domain_mle_100m/calibration_30m_raw_and_2d.json"
S=scripts/tools/calibrate_13x13_degradation_operator.py
BM="--bank-module $BASE/old_bank/mla13_optics_beafc57.py"
mkdir -p $OUT/logs
FIT="$PY -X faulthandler $S fit $CACHE $CAL --out-dir $OUT --threads 6 --device cuda --split even_odd --max-nfev 12"
W="--white-weight 0.5 --white-max-ring 4.5"
step() { echo "== $1"; }

step "pixel-domain residuals of fixed operators (CPU)"
$PY -X faulthandler $S diagnose $CACHE $CAL --out-dir $OUT --tag scan30m_circ --regions circ --threads 10 > $OUT/logs/diagnose.log 2>&1

step "fixed-optics baselines: target profile, edge blur and focus-to-disparity map only"
$FIT --tag evenodd_fixed_pure_shift   --model fixed_optics --outer 2 --set "pure_shift=1" > $OUT/logs/fit_evenodd_fixed_pure_shift.log 2>&1
$FIT --tag evenodd_fixed_nogap_matched --model fixed_optics --outer 2 --set "g_um=116.48,N_img=2.803,t_gap=0,blur_px=0.02,c_sa=0" > $OUT/logs/fit_evenodd_fixed_nogap_matched.log 2>&1
$FIT --tag evenodd_fixed_bankT1       --model fixed_optics --outer 2 --set "g_um=140,N_img=3.0,t_gap=1,blur_px=1.2,c_sa=0" > $OUT/logs/fit_evenodd_fixed_bankT1.log 2>&1
$FIT --tag evenodd_fixed_r2d_p1_gap_sa --model fixed_optics --outer 2 > $OUT/logs/fit_evenodd_fixed_r2d_p1_gap_sa.log 2>&1

step "operator fits on the 16 even focus steps"
$FIT --tag evenodd_P1 --model P1 --outer 3 > $OUT/logs/fit_evenodd_P1.log 2>&1
$FIT --tag evenodd_P1_altinit --model P1 --outer 3 --set "g_um=125,N_img=2.8,blur_px=1.3,c_sa=0,sigma_edge=0.3,kf_e3=2.2,f0=32600,kf2=0" > $OUT/logs/fit_evenodd_P1_altinit.log 2>&1
$FIT --tag evenodd_P1_w --model P1 --outer 3 $W > $OUT/logs/fit_evenodd_P1_w.log 2>&1
for M in P1_gapblur P1_full; do
  $FIT --tag evenodd_$M --model $M --outer 3 > $OUT/logs/fit_evenodd_$M.log 2>&1
  $FIT --tag evenodd_${M}_w --model $M --outer 3 $W > $OUT/logs/fit_evenodd_${M}_w.log 2>&1
done

step "synthetic controls (two generating operators x two texture/noise seeds)"
for SEED in 7 29; do
  $FIT --tag synth_truthP1full_seed$SEED --model P1_full --outer 3 --synthetic-from $OUT/fit_evenodd_P1_full.json --synthetic-seed $SEED > $OUT/logs/fit_synth_truthP1full_seed$SEED.log 2>&1
  $FIT --tag synth_truthR2D_seed$SEED --model P1_full --outer 3 --synthetic-from $OUT/fit_evenodd_fixed_r2d_p1_gap_sa.json --synthetic-seed $SEED --set "tail_frac=0.05,t_gap=1.3,apod2=-0.3" > $OUT/logs/fit_synth_truthR2D_seed$SEED.log 2>&1
done

step "final fits on all 31 focus steps (the two export centres)"
$PY -X faulthandler $S fit $CACHE $CAL --out-dir $OUT --threads 6 --device cuda --max-nfev 12 --tag all31_P1 --model P1 --split all --outer 2 --init-json $OUT/fit_evenodd_P1.json > $OUT/logs/fit_all31_P1.log 2>&1
$PY -X faulthandler $S fit $CACHE $CAL --out-dir $OUT --threads 6 --device cuda --max-nfev 12 --tag all31_P1_gapblur_w --model P1_gapblur --split all --outer 2 $W --init-json $OUT/fit_evenodd_P1_gapblur_w.json > $OUT/logs/fit_all31_P1_gapblur_w.log 2>&1
echo V4_FITS_DONE
