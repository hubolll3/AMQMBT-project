#!/bin/bash
# Fast run: everything except N=6 and N=8.
#   bash submit_small.sh            (on the Euler login node, in this directory; also works via sbatch)
#   - Neel N=2, Neel N=4, singlet N=4: open chain and ring
#   - N=4 Neel single-pulse scans (pulse lengths 5 ... 40 + constant loss): open chain and ring
#   - N=4 Neel double-pulse scans (patterns below): open chain and ring
#   - the OBC/PBC comparison after all of these have ended
# tmax=80, 1000 trajectories, spin-stratified sampling; dt=0.01 on the ring, 0.05 on the open chain.
set -euo pipefail
# If submitted with sbatch by mistake, $0 points into Slurm's spool directory.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Preflight: every script must be here and have Unix line endings.
NEEDED="run_pbc_suite.slurm run_obc_suite.slurm run_pulse_scan_neel_N4.slurm
        run_pulse_scan_neel_N4_obc.slurm run_compare_boundaries.slurm
        pair_loss_mps_core.py simulate_pair_loss_mps.py simulate_no_loss_mps.py
        analyse_pair_loss_mps.py validate_pair_loss_mps.py exact_long_time_limits.py
        exact_long_time_limits_table.json compare_boundaries.py"
missing=""
for f in $NEEDED; do [ -f "$f" ] || missing="$missing $f"; done
if [ -n "$missing" ]; then
    echo "ERROR: missing in $(pwd):$missing"
    echo "Unzip the whole package on Euler (unzip pair_loss_mps.zip && cd pair_loss_mps) and run from there."
    exit 1
fi
if grep -l $'\r' $NEEDED >/dev/null 2>&1; then
    echo "Windows (CRLF) line endings found; converting in place: $(grep -l $'\r' $NEEDED | tr '\n' ' ')"
    sed -i 's/\r$//' $NEEDED
fi

export TMAX=${TMAX:-80}
export SUITE_CASES="neel 2;neel 4;singlet 4"
N_CASES=3
# Double pulses (every window >= 5): gap scan for 5-long pulses, then longer pulses.
DOUBLE_PATTERNS="0-5,10-15 0-5,15-20 0-5,25-30 0-5,45-50 0-10,20-30 0-10,40-50 0-20,30-50 0-20,50-70"
N_PATTERNS=$(wc -w <<< "$DOUBLE_PATTERNS")

J1=$(sbatch --parsable --export=ALL --array=0-$((N_CASES - 1)) run_pbc_suite.slurm)
J2=$(sbatch --parsable --export=ALL --array=0-$((N_CASES - 1)) run_obc_suite.slurm)
J3=$(sbatch --parsable --export=ALL run_pulse_scan_neel_N4.slurm)
J4=$(sbatch --parsable --export=ALL run_pulse_scan_neel_N4_obc.slurm)
J5=$(PULSE_PATTERNS="$DOUBLE_PATTERNS" sbatch --parsable --export=ALL --array=0-$((N_PATTERNS - 1)) \
     --job-name=pairloss_2pulse_N4 run_pulse_scan_neel_N4.slurm)
J6=$(PULSE_PATTERNS="$DOUBLE_PATTERNS" sbatch --parsable --export=ALL --array=0-$((N_PATTERNS - 1)) \
     --job-name=pairloss_2pulse_N4_obc run_pulse_scan_neel_N4_obc.slurm)
J7=$(sbatch --parsable --export=ALL --dependency=afterany:$J1:$J2:$J3:$J4:$J5:$J6 run_compare_boundaries.slurm)

cat <<INFO
Submitted (tmax=$TMAX):
  ring suite ($SUITE_CASES)        $J1
  open-chain suite                 $J2
  ring single-pulse scan (9 tasks x 16 cores) $J3
  open single-pulse scan (9 tasks x 16 cores) $J4
  ring double-pulse scan           $J5   ($DOUBLE_PATTERNS)
  open double-pulse scan           $J6
  comparison (after all)           $J7
Expected once running (16 cores per task): ring N=4 tasks ~45 min each, open-chain tasks ~5-10 min.  squeue -u \$USER
INFO
