# Fast error sweep (exact Lindblad vs. MPS trajectories)

Files
- `pair_loss_parameter_sweep_fast.py`  simulation + plotting in one script (replaces `pair_loss_parameter_sweep_parallel.py` and `plot_pair_loss_parameter_sweep.py`)
- `run_pair_loss_error_sweep_fast.slurm`  16 cores, 1 h limit (needs ~5-10 min)

Run
    sbatch run_pair_loss_error_sweep_fast.slurm                      # defaults
    SWEEP_ARGS="--ntraj 2000" sbatch run_pair_loss_error_sweep_fast.slurm   # N_traj grid 1000..4000
    python pair_loss_parameter_sweep_fast.py --estimate-only --workers 16  # timing estimate on this machine
    python pair_loss_parameter_sweep_fast.py --plot-only pair_loss_parameter_sweep/<folder>

If a job dies (time limit, node failure) submit the same command again: finished chunks are read from `<run folder>/chunks/`
and only the missing ones are computed. `metrics_summary.csv` is updated after every finished (D, dt) pair.

Defaults: N=4, Neel, t=1, U=gamma=10, tmax=20, error evaluated at t = 2.5, 5, ..., 20,
D=8 (grid 4..16), dt=0.05 (grid 0.025..0.1, snapped so every dt hits the sample times exactly),
N_traj=500 (grid 250..1000).  `--with-n2` adds the N=2 comparison (dashed lines), off by default.

Output (in `pair_loss_parameter_sweep/<run folder>/`)
- `metrics_summary.csv`  one row per (D, dt, N_traj):
  - `max_norm_fro`  = max over the sampled times of ||rho_exact - rho_MPS||_F  (the only error measure)
  - `time_of_max`   time at which that maximum occurs
  - `max_fro_noise_floor`  = max_t sqrt((1 - Tr rho_exact^2)/N_traj): the Frobenius error a *perfect* sampler would still have
  - `max_fro_bias_estimate` = max_t sqrt(max(0, F_t^2 - floor_t^2)): rough estimate of the systematic (Trotter + truncation) part;
    noisy (about +-30 % of the floor), use it as a guide only
  - `nojump_infidelity_max/final`  deterministic no-jump infidelity vs. exact (no sampling noise at all: cleanest Trotter/truncation test)
  - `calc_time_s` CPU seconds, discarded-weight statistics, mean number of loss events
- `error_vs_time.csv`  F(t) and noise floor at every sample time
- `plots/`  `all_6_plots_normF.pdf` (+ the six single plots), `time_vs_error.pdf`, `error_vs_time.pdf`;
  dotted lines in the plots = sampling-noise floor c/sqrt(N_traj)
- `sweep_config.json`  all settings + exact purity vs. time

Notes
- Trajectory `tr` uses seed `seed + tr*104729` (as before), so N_traj = 250, 354, ... are *prefixes* of one run: nested, not independent.
- Equivalence with the old code was checked: identical to ~1e-14 where nothing is truncated; with truncation the discarded weights and
  numbers of loss events are identical, states differ only where truncation cuts through exactly degenerate singular values.
