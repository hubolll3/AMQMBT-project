#!/bin/bash
# Large systems: N=6 and N=8 on the open chain and the ring, then the comparison.
#   bash submit_large.sh            (on the Euler login node, in this directory; also works via sbatch)
#   Neel N=6, Neel N=8, singlet N=6, singlet N=8; tmax=80 (export TMAX=120 before running to
#   get closer to the limits: the slowest decays take ~25-50 time units at these sizes).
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
export SUITE_CASES="neel 6;neel 8;singlet 6;singlet 8"
N_CASES=4

J1=$(sbatch --parsable --export=ALL --array=0-$((N_CASES - 1)) run_pbc_suite.slurm)
J2=$(sbatch --parsable --export=ALL --array=0-$((N_CASES - 1)) run_obc_suite.slurm)
J3=$(sbatch --parsable --export=ALL --dependency=afterany:$J1:$J2 run_compare_boundaries.slurm)

cat <<INFO
Submitted (tmax=$TMAX, cases: $SUITE_CASES):
  ring suite        $J1   (4 tasks x 16 cores)
  open-chain suite  $J2   (4 tasks x 16 cores)
  comparison        $J3   (after both)
Expected (Euler cores ~2x slower than my benchmarks): ring N=8 Neel ~4-7 h, ring N=6 ~1.5-2.5 h,\n  open chain (dt=0.05) N=8 ~1 h, N=6 < 30 min, singlets less (at tmax=80).
INFO
