#!/usr/bin/env bash
# Part 2 (everything after the fits) of the run behind docs/calibration/experiments/20261129_13x13_degradation_operator.md (revision after the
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

step "pupil-coordinate scale: reference (9.6e7 rays) and the ray sets of fit / validate / bank-eval / describe / export"
GJ=""
for T in evenodd_fixed_pure_shift evenodd_fixed_nogap_matched evenodd_fixed_bankT1 evenodd_fixed_r2d_p1_gap_sa evenodd_P1 evenodd_P1_w evenodd_P1_gapblur evenodd_P1_gapblur_w evenodd_P1_full evenodd_P1_full_w all31_P1 all31_P1_gapblur_w; do GJ="$GJ,$T=$OUT/fit_$T.json"; done
$PY -X faulthandler $S gauge $CACHE --fit-jsons "${GJ:1}" --out-dir $OUT --device cuda > $OUT/logs/gauge.log 2>&1

step "operator composition"
for T in all31_P1 all31_P1_gapblur_w evenodd_P1; do
  $PY $S describe $CACHE --fit-json $OUT/fit_$T.json --out-dir $OUT --tag $T > $OUT/logs/describe_$T.log 2>&1
done

step "training-bank representation on the 15 held-out focus steps (reference operator fitted on the other 16)"
for L in 9v 17v; do
  $PY -X faulthandler $S bank-eval $CACHE $CAL --out-dir $OUT --fit-json $OUT/fit_evenodd_P1.json --bank-file $BASE/old_bank/bank_${L}_primary.pt $BM --tag heldout_${L} --presets all --station-stride 2 --station-offset 1 --supersample 2,4 --threads 6 --device cuda > $OUT/logs/bank_eval_heldout_${L}.log 2>&1
done

step "export and read-back of the exported files"
$PY -X faulthandler $S export-bank $CACHE --fit-json $OUT/fit_all31_P1.json,$OUT/fit_all31_P1_gapblur_w.json $BM --layout-from $BASE/old_bank/bank_9v_primary.pt,$BASE/old_bank/bank_17v_primary.pt --out-dir $OUT/export --tag v4 --n-jitter 8 --supersample 1,2 --device cuda > $OUT/logs/export_v4.log 2>&1
for L in 9v 17v; do
  $PY -X faulthandler $S bank-eval $CACHE $CAL --out-dir $OUT --fit-json $OUT/fit_all31_P1.json --bank-file $OUT/export/bank_${L}_cal30m_v4.pt $BM --tag exported_readback_${L} --presets 0,9 --station-stride 2 --station-offset 1 --supersample "" --threads 6 --device cuda > $OUT/logs/bank_eval_exported_readback_${L}.log 2>&1
done

step "frozen operators on the 100 m three-focus sets"
FJ="pure_shift=$OUT/fit_evenodd_fixed_pure_shift.json,nogap_matched=$OUT/fit_evenodd_fixed_nogap_matched.json,bankT1=$OUT/fit_evenodd_fixed_bankT1.json,r2d_p1_gap_sa=$OUT/fit_evenodd_fixed_r2d_p1_gap_sa.json,P1=$OUT/fit_evenodd_P1.json,P1_w=$OUT/fit_evenodd_P1_w.json,P1_gapblur_w=$OUT/fit_evenodd_P1_gapblur_w.json,P1_full_w=$OUT/fit_evenodd_P1_full_w.json,P1_full=$OUT/fit_evenodd_P1_full.json"
$PY -X faulthandler $S validate $CACHE $CAL --out-dir $OUT --fit-jsons "$FJ" --tag 100m_strict --saturation strict --threads 6 --device cuda > $OUT/logs/validate_100m_strict.log 2>&1
$PY -X faulthandler $S validate $CACHE $CAL --out-dir $OUT --fit-jsons "$FJ" --datasets focus_32344 --tag 32344_loose_saturation --saturation loose --threads 6 --device cuda > $OUT/logs/validate_32344_loose.log 2>&1

step "checks, figure, summary"
$PY $EV/scripts/check_nrays.py $OUT evenodd_fixed_bankT1,evenodd_P1,evenodd_P1_gapblur_w,evenodd_P1_full_w,evenodd_P1_full 2>&1 | grep -v -i "warn\|minimize_scalar" > $OUT/check_ray_count_and_seed.txt
$PY $EV/scripts/check_white_reference.py $OUT/fit_evenodd_fixed_bankT1.json $OUT/fit_evenodd_P1.json 2>&1 | grep -v -i "warn\|minimize_scalar" > $OUT/check_white_reference.txt
$PY $EV/scripts/probe_floor.py $OUT 2>&1 | grep -v -i "warn\|minimize_scalar" > $OUT/probe_pixel_floor.txt
$PY $EV/scripts/check_pupil_scale_ray_sets.py $OUT evenodd_P1,evenodd_P1_gapblur_w,evenodd_fixed_nogap_matched 2>&1 | grep -v -i "warn\|minimize_scalar" > $OUT/check_pupil_scale_ray_sets.txt
$PY $EV/scripts/sens_32344_no_disc_sample_saturated.py $OUT 2>&1 | grep -v -i "warn\|minimize_scalar" > $OUT/logs/sens_32344.log
$PY $EV/scripts/check_synth_truth_rays.py $OUT synth_truthP1full_seed7,synth_truthP1full_seed29,synth_truthR2D_seed7,synth_truthR2D_seed29 2>&1 | grep -v -i "warn\|minimize_scalar" > $OUT/check_synth_truth_rays.txt
$PY $EV/scripts/check_exported_banks.py $OUT/export $BASE/old_bank/mla13_optics_beafc57.py 2>&1 | grep -v -i "warn\|minimize_scalar" > $OUT/check_exported_banks.txt
$PY $EV/scripts/plot_fit_profiles.py "pure shift=$OUT/fit_evenodd_fixed_pure_shift.json,old bank centre optics=$OUT/fit_evenodd_fixed_bankT1.json,calibrated (P1)=$OUT/fit_evenodd_P1.json" $OUT/fig_heldout_profiles.png s04_ref_pos_f32344,s18_core_f32585,s30_wing_neg_f32800 > $OUT/logs/plot.log 2>&1
$PY scripts/tools/summarize_13x13_degradation_operator.py $OUT
echo V4_POSTFIT_DONE
