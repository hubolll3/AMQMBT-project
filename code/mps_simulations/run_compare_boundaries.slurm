#!/bin/bash
#SBATCH --job-name=pairloss_compare
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=pairloss_compare_%j.out
#
# Overlay every open-chain run under RESULTS (default: results) with its ring
# counterpart (same state, N, loss profile / pulse window, tmax, t, U, gamma;
# the newest run of each kind is used).  Output:
#   $RESULTS/boundary_comparison/<case>/*_obc_vs_pbc.pdf, comparison_summary.csv/.json
#
# Submit after the suites, e.g.
#   J1=$(sbatch --parsable run_pbc_suite.slurm)
#   J2=$(sbatch --parsable run_obc_suite.slurm)
#   sbatch --dependency=afterany:$J1:$J2 run_compare_boundaries.slurm
# (the same works for the two pulse scans; one comparison job handles everything
# found under RESULTS).  It only reads the analysis output, so it is quick and
# can also be run by hand: python compare_boundaries.py --auto results

set -euo pipefail
module load stack/2024-06 python/3.12.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"

RESULTS=${RESULTS:-results}
python -u compare_boundaries.py --auto "$RESULTS"
