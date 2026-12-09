#!/bin/bash
#SBATCH --job-name=mps_pair_loss_ana
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/ana_%j.out
#SBATCH --error=logs/ana_%j.err

# Exit on error
set -e

# Create log directory if it doesn't exist
mkdir -p logs

# Load ETH Euler modules (adjust Python version or activate your conda/venv below if needed)
module load stack/2024-06 python/3.11.6
# source ~/venv/bin/activate

# Prevent BLAS/OpenMP oversubscription across multiprocessing workers
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Running analysis on $(hostname) with $SLURM_CPUS_PER_TASK CPUs"

# Leave --dataset-dir omitted to automatically pick the latest dataset in pair_loss_datasets/,
# or specify explicitly: --dataset-dir pair_loss_datasets/pairloss_neel_N8_D16_Ntraj200_dt0p05_seed12345
python3 analyse_pair_loss_mps.py \
    --pairs "0,1;0,2;0,3;0,4" \
    --workers "$SLURM_CPUS_PER_TASK"
