# Pair-loss Fermi-Hubbard MPS package for Euler (ring and open chain)

This package simulates a one-dimensional Fermi-Hubbard **ring** (default) or **open chain** with on-site pair loss, analyses stochastic quantum trajectories, and runs a **separate deterministic no-jump MPS evolution**. The code writes PDF figures and the numerical arrays used to recreate them. It does not save per-trajectory MPS states or full trajectory histories.

## 1. Model and conventions

Local basis \(|0\rangle, |\uparrow\rangle, |\downarrow\rangle, |\uparrow\downarrow\rangle\) with \(|\uparrow\downarrow\rangle=c^\dagger_\uparrow c^\dagger_\downarrow|0\rangle\); Jordan-Wigner order is site-major (mode = 2·site + spin), the same convention as `dissipative_spectral_function.py`.

\[
H=-t\sum_{\langle i,j\rangle,\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.})
+U\sum_i(n_{i\uparrow}-\tfrac12)(n_{i\downarrow}-\tfrac12),
\qquad L_i=\sqrt{2\gamma}\,c_{i\downarrow}c_{i\uparrow},
\qquad H_{\rm eff}=H-i\gamma\sum_i n_{i\uparrow}n_{i\downarrow}.
\]

Units \(t=\hbar=1\). Production defaults: \(U=\gamma=10\), **periodic boundary conditions**, \(\Delta t=0.01\) with observables recorded every 5 steps (every 0.05, the same time grid as before), \(t_{\max}=120\), \(N_{\rm traj}=1000\), constant loss.

### Boundary conditions

`--boundary pbc` (default) adds the ring bond \((N-1,0)\) for \(N>2\), exactly as `bond_list` in the spectral-function code. For \(N=2\) the ring has a single bond, so PBC and OBC coincide there. `--boundary obc` reproduces the previous open chain.

The MPS itself stays an open MPS; the ring bond is applied by moving site \(N-1\) next to site 0 with **fermionic swap gates** \(\mathrm{FSWAP}|a,b\rangle=(-1)^{p(a)p(b)}|b,a\rangle\), applying the ordinary bond gate, and swapping back. Fermionic swaps permute the Jordan-Wigner order exactly, so the particle-number-dependent sign of the fermionic ring is produced automatically. `validate_pair_loss_mps.py` checks this against dense exact evolution under \(H_{\rm eff}\) with PBC for N=4 (\(N_\sigma=2\)) and N=6 (\(N_\sigma=3\)), which have opposite boundary signs: infidelity \(\sim 10^{-9}\) at \(\Delta t=0.005\), while the OBC code compared with the PBC reference gives \(1.3\times10^{-2}\), so the test discriminates.

### Trotter scheme

\(H_{\rm eff}=A+B\), \(A=\sum_{\rm even\ bonds}[h_{\rm bond}+h_{\rm loc}\otimes1+1\otimes h_{\rm loc}]\), \(B=\sum_{\rm odd\ bonds}h_{\rm bond}\) + ring bond. One step is \(e^{-iA\,dt/2}e^{-iB\,dt}e^{-iA\,dt/2}\) (second order; every site belongs to exactly one even bond, so N must be even). Every operation is a two-site gate followed by a charge-block SVD. The no-jump norm error against exact evolution scales as \(dt^2\) (\(-1.07\times10^{-3}, -2.7\times10^{-4}, -6.7\times10^{-5}, -1.7\times10^{-5}\) at \(dt=0.02, 0.01, 0.005, 0.0025\), N=4, t=0.5).

**Why dt=0.01 on the ring.** The ring has extra dark states (Section 4). Unlike the maximal-spin dark states, which SU(2) symmetry protects exactly in every Trotter step, one of these extra states is dark only through interference between neighbouring bonds, and the even/odd splitting breaks that at order \(dt^2\): it decays at a rate \(\approx1.7\,dt^2\) (0.0042 at dt=0.05, 1.7e-4 at dt=0.01, same for N=4 and 8; alternating the even/odd partition does not help). An exact ensemble calculation with the same Trotter gates (N=4) reproduces the dt=0.05 MPS trajectories (P(n=2, t=40) = 0.213 against 0.223 ± 0.024 from 300 MPS trajectories, exact 0.168). At t=120 the bias in P(n=2) is +0.10 at dt=0.05, +0.024 at dt=0.02 and +0.006 at dt=0.01, below the statistical error of 1000 trajectories. Recording only every 5th step keeps the output on the old 0.05 grid and keeps the measurement cost down.

### MPS charge conservation, total spin and truncation

Virtual bonds carry \((N_\uparrow,N_\downarrow)\); QR/SVD are done per charge block. The orthogonality centre is tracked, so a gate only costs the QRs needed to move the centre to its bond, and successive steps alternate sweep direction. At the truncation edge, a numerically degenerate group of singular values (an SU(2) multiplet split over charge blocks) is never cut in half. \(\langle\mathbf S_{\rm tot}^2\rangle\) is computed with a bond-dimension-5 MPO and periodically cross-checked against \(\frac34\sum_i\langle\Pi_i^{(1)}\rangle+2\sum_{i<j}\langle\mathbf S_i\cdot\mathbf S_j\rangle\).

### Spin-stratified trajectory sampling (default)

\(H_{\rm eff}\), the jump operators \(c_{i\downarrow}c_{i\uparrow}\) and every recorded observable (particle number, \(S^2_{\rm tot}\), \(\mathbf S_i\cdot\mathbf S_j\), \(\Pi_i\Pi_j\)) are SU(2) scalars. The initial state is therefore split into its total-spin components, \(|\psi\rangle=\sum_S\sqrt{w_S}|\psi_S\rangle\). Trajectories are run separately in each sector, with \(\max(25,\ {\rm round}(w_S N_{\rm traj}))\) trajectories per sector, and averages are combined with the exact weights: \(\langle O\rangle=\sum_S w_S\langle O\rangle_S\), \({\rm SEM}^2=\sum_S w_S^2\,{\rm var}_S/n_S\). Cross terms between sectors vanish by the Wigner–Eckart theorem, and the jump-record statistics are the same mixture, so this is exact, not an approximation. The benefits:

- \(S^2=S(S+1)\) holds in every trajectory, so the ensemble \(\langle S^2_{\rm tot}\rangle\) is conserved to machine precision. The per-trajectory deviation is reported as a direct measure of truncation-induced SU(2) breaking.
- With plain sampling, 1000 trajectories put a ~3.2% statistical error on \(\langle S^2\rangle\) (one standard error for every N). The same sector-sampling noise moves P(n) by 0.01–0.016 and the particle fraction by ~0.01. All late-time curves come from the same trajectories, so this shows up as a flat, consistent offset from the long-time limits. Stratification removes it: on the open chain every sector S ends with exactly \(N_f=2S\), so the late-time P(n) and particle fraction carry no sampling noise. A 300-trajectory N=4 test gives exactly [1/6, 1/2, 1/3] at t=40. On the ring the S=0 sector can still end with 2 or 0 particles, so some noise remains there.
- In the first production runs (plain sampling, the same seed for every run), the stochastic quantities sat 1–2 standard errors off the limits. They were all off in the same direction, because every run reused the same random numbers. Meanwhile the deterministic no-loss probability matched the limits to four digits, and the truncation error was ~1e-15. So the offsets were statistical, not numerical.
- Remaining differences from the limits at t_max are physical. The slowest decaying states have probability decay times of about 9/3 (N=4, OBC/PBC), 23/33 (N=6) and 48/38 (N=8; the 4-pair sector of N=8 was not diagonalised). N=6 and N=8 therefore still drift slowly at t=80–120.

The singlet product and the Dicke state are pure S=0 and S=N/2, so for them stratification changes nothing. `--spin-strata off` restores plain Monte Carlo.

### Bond dimension

On a ring every cut separates two boundaries, so the open-chain bond dimension is not enough (Schollwöck notes roughly \(D\to D^2\)). The largest exact Schmidt rank at half filling is 4, 16, 64, 256 for N=2, 4, 6, 8. Defaults: **D=16, 16, 64, 128 for N=2, 4, 6, 8**; N≤6 are therefore exact (no truncation, only Trotter error).

N=8 no-jump tests (PBC, t up to 10):

| D | Néel P(no loss) at t=10 | max discarded weight / SVD (Néel / singlet) | singlet \(S^2\) at t=5 | ms / step |
|---:|---:|---:|---:|---:|
| 48 | 0.016109 | 3e-6 / 6e-5 | 0.03 (multiplet-aware) – 0.3 (plain) | 35 |
| 64 | — | — / 1e-6 | 9e-8 | 44 |
| 96 | 0.016051 | 2e-9 / 1e-7 | 3e-16 | 48 |
| 128 | 0.016048 | 2e-10 / 1e-8 | 2e-9 | 57 |
| 256 (exact) | 0.016048 | 4e-16 / — | — | 86 |

D=48, the previous open-chain choice, is not adequate on the ring; D=128 is converged to ~1e-6 in these tests.

## 2. Loss profile: constant or square pulse

- `--loss-profile constant` (default): \(\gamma\) on at all times.
- `--loss-profile pulse --pulse-start T0 --pulse-duration T`: \(\gamma\) on for \(T_0\le t<T_0+T\), zero otherwise (unitary evolution, no jumps). Edges are snapped to the time grid; requested and actual edges are stored in the metadata.
- `--pulses "0-5,10-15"`: several square pulses (implies `--loss-profile pulse`). Windows must not overlap; they are stored as `pulse_windows`. The plots shade every window, and the exponential fits use the first window.
- The pulse-scan scripts run single pulses of length 5, 10, …, 40 (`PULSE_DURATIONS`) plus a constant-loss reference. With `PULSE_PATTERNS="0-5,10-15 0-5,20-25 …"` they run one multi-pulse pattern per task instead. `submit_small.sh` uses the double pulses 0-5,10-15; 0-5,15-20; 0-5,25-30; 0-5,45-50; 0-10,20-30; 0-10,40-50; 0-20,30-50; 0-20,50-70.

With a pulse, every time-axis plot shades the pulse window, the final-distribution bar chart states it, the exponential fits use only the pulse window with \(t'=t-t_{\rm on}\) (fit JSON then also stores `t0` and `fit_window`), and the constant-loss long-time limits are drawn in grey as **reference only** (they are not the long-time limits of a finite pulse). The total-spin conservation line is exact for either profile.

## 3. SLURM jobs

### Quick start

```bash
bash submit_small.sh    # N=2, 4 (Neel 2, Neel 4, singlet 4), single- and double-pulse scans, both boundaries, comparison (~1 h)
bash submit_large.sh    # Neel and singlet at N=6 and 8, both boundaries, comparison (N=8 ring: 2.5-4 h)
```

Both use tmax=80 (`export TMAX=120` first for longer runs). Run them on the login node with `bash`; they also work when started with `sbatch`. Each suite case gets its own seed (12345 + 1009·N, +517 for the singlet), so different runs no longer share random numbers. The open-chain and ring runs of the same case do share one, which makes their difference less noisy.

### Individual scripts

Copy this directory to Euler, `cd` into it, and submit:

```bash
sbatch run_pbc_suite.slurm                # ring:  Neel N=2,4,6,8 and singlet N=8, constant loss, tmax=120
sbatch run_obc_suite.slurm                # open chain: the same five cases, identical settings
sbatch run_pulse_scan_neel_N4.slurm       # ring:  Neel N=4, pulse lengths 1, 2, 5, 10, 15, 20, 30, 40 + constant-loss reference
sbatch run_pulse_scan_neel_N4_obc.slurm   # open chain: the same scan
```

The OBC scripts are copies of the ring scripts with `BOUNDARY=obc` and the same D, tmax, trajectory count and seed. They differ in one setting: the open chain uses **dt=0.05** (recorded every step) instead of the ring's dt=0.01 (recorded every 5th step), so both have the same 0.05 time grid. On the open chain every dark state is protected by SU(2) symmetry in each Trotter step. dt=0.05 then costs only ~1% in the early decay rates and leaves the long-time limits exact. On the ring, dt=0.01 is needed because of the interference-protected dark states (Section 1). Use `DT=0.01 MEASURE_EVERY=5` for identical settings.

**Run times on Euler.** Euler's cores ran these jobs about 2× slower per worker than my benchmarks. Small systems are dominated by Python overhead, so a trajectory costs the full number of steps even after it has lost particles. A t=80 trajectory takes roughly: ring N=4 ~40 s, open chain N=4 (dt=0.05) ~5 s, ring N=6 ~2.5 min, ring N=8 ~10 min if it keeps all particles. With 1000 trajectories on 16 cores, a ring N=4 task takes ~45 min. The core routines were optimised (cached charge blocks, fast paths for 1×n blocks, leakage test on every 50th call); results are unchanged to 12 digits and steps are 1.2–1.7× faster.

### Comparing open chain and ring

`compare_boundaries.py` pairs every finished open-chain run with the ring run that has the same initial state, N, loss profile / pulse window, tmax, t, U and γ (the newest of each), and writes to `results/boundary_comparison/<case>/`:

- `particle_survival`, `no_loss_probability`, `total_spin_squared_no_loss`: both boundaries in one panel, with the OBC analytic and PBC exact limits as dotted lines in the matching colour;
- `loss_event_probabilities` and `total_spin_squared_by_current_loss_sector`: OBC and PBC side by side with their limits;
- `final_loss_event_distribution`: grouped bars (MPS at t_max with SEM, and the limit, for each boundary);
- `spin_correlations_unconditioned`, `spin_correlations_occupancy_conditioned`: one panel per site pair;
- `comparison_summary.csv` / `.json`: value at t_max ± SEM and the limit for both boundaries (particle fraction, no-loss probability, P(n), sector S², conditioned correlations).

```bash
J1=$(sbatch --parsable run_pbc_suite.slurm)
J2=$(sbatch --parsable run_obc_suite.slurm)
sbatch --dependency=afterany:$J1:$J2 run_compare_boundaries.slurm   # or: python compare_boundaries.py --auto results
python compare_boundaries.py --obc results/obc_neel_N8_... --pbc results/pbc_neel_N8_...   # one explicit pair
```

The comparison only reads the analysis output and takes seconds. N=2 is the same model for both boundaries (a single bond), and with the same seed the two runs are identical.

Each array task runs the preflight validation, the trajectories, the deterministic no-loss branch and the plots, in a job-tagged directory under `results/`. Both scripts accept overrides via `--export=ALL,...` (see their headers), e.g.

```bash
sbatch --export=ALL,LOSS_PROFILE=pulse,PULSE_START=2,PULSE_DURATION=5 run_pbc_suite.slurm
sbatch --export=ALL,PULSE_DURATIONS="1 3 10",PULSE_START=0 --array=0-3 run_pulse_scan_neel_N4.slurm
```

Old job scripts still run, but they now get periodic boundaries by default, and if they pass `D=48` explicitly for N=8 that is too small on the ring. To reproduce the earlier open-chain production runs exactly, use `sbatch --export=ALL,D=48,DT=0.05,MEASURE_EVERY=1 run_obc_suite.slurm` (the D override applies to every task, so submit N=8 tasks separately with `--array=3-4`).

### Cost

Measured with one worker per core, measuring every step: N=4 about 3 ms per trajectory step, N=6 about 17 ms, N=8 (D=128) about 57 ms for a trajectory that keeps all particles (measurements are ~30% of this, so recording every 5th step saves most of it). Trajectories that lose pairs early are much cheaper (at dt=0.05 a full t=120 N=8 trajectory took 36 s for Néel and 19 s for the singlet in a test, against ~140 s for one that keeps all particles). On the same open-chain setting (N=8, D=48) the new code needs 22 ms per step, against ~130 ms in the previous benchmark. The ring (larger D, swap gates) and the 5× smaller dt more than use up that gain, so the trajectory count stays at 1000. Estimates at dt=0.01 on 16 cores: N≤6 up to roughly 1.5 h, N=8 several hours (a trajectory that keeps all 8 particles ~10 min, typical ones a few minutes). The suite requests 24 h per task, the pulse scan 8 h per task (about 1–2 h each on 8 cores). Memory per worker is ~150 MB (1 GB per CPU is requested); computing the exact N=8 limits without the table needs ~6 GB.

## 4. Long-time limits

### Ring: extra dark states, exact limits

On the open chain the only dark states (zero doublon weight, eigenstates of \(H_{\rm eff}\)) with \(N_f\) particles are the maximal-spin states \(S=N_f/2\), which gives the analytic formulas below. On the ring the two-particle sector (\(N_\uparrow=N_\downarrow=1\)) has **additional S=0 dark states**: 8 dark states instead of 6 for N=4, 17 instead of 15 for N=6 and 32 instead of 28 for N=8; all other sectors have exactly the maximal-spin ones (checked for N=8 up to the (4,4) sector). All the extra states carry total momentum \(K=\pi\) and zero kinetic energy. For two particles with centre-of-mass momentum K, the relative coordinate hops with amplitude \(2t\cos(K/2)\), which vanishes at \(K=\pi\). The relative motion is frozen, so a singlet pair with no amplitude at zero separation never meets on a site. Counting such singlets reproduces the numbers: separations {1,3}, {2} for N=4; {1,7}, {2,6}, {3,5}, {4} for N=8. For N=6 the boundary phase \(e^{iKN/2}=-1\) twists the relative coordinate and removes the r=3 state, leaving 2. The open chain has no momentum conservation, so these states do not exist there. The even/odd Trotter splitting breaks translation symmetry, which is why one of them leaks at finite dt. Part of the weight therefore ends with two particles in a singlet: the singlet product no longer loses everything, and the Néel event distribution, particle fraction, sector \(S^2\) and occupancy-conditioned correlations change. Only \(P_{\rm NL}(\infty)\), the no-loss \(S^2\) and the conservation of the unconditioned \(\langle S^2\rangle\) are unchanged.

These limits depend on the dynamics, so **no long-time limits are drawn for ring runs** (N>2) by default; only the exact S² conservation line stays. `analyse_pair_loss_mps.py --theory exact` draws the exact ring limits from `exact_long_time_limits.py`. Starting from the initial state, it propagates the Lindbladian's sector structure \((a,a)\to(a-1,a-1)\) analytically: Sylvester equations give the total weight each sector feeds into the next, and dark-subspace populations are conserved. The result is the exact \(t\to\infty\) state, with coherences between non-degenerate dark states time-averaged. It reproduces the analytic open-chain values to 1e-8, and for the N=4 ring it agrees with brute-force integration of the full Liouvillian to T=2000 to 1e-6 (both are checks in `validate_pair_loss_mps.py`). Precomputed values for the production cases are in `exact_long_time_limits_table.json` and are loaded when the parameters match. Otherwise they are computed and cached in `plot_data/exact_long_time_limits.json` (N=8 takes tens of minutes and ~6 GB, which is why they are precomputed). `--theory analytic|exact` overrides the choice.

Exact ring values (U=γ=10, t=1), events n = 0, 1, …, N/2:

| Initial state | N | P(n) on the ring, n = 0 … N/2 | particle fraction (ring) | particle fraction (open chain) |
|---|---:|---|---:|---:|
| Néel | 4 | 0.1667, 0.6650, 0.1683 | 0.4992 | 0.4167 |
| Néel | 6 | 0.0500, 0.2500, 0.4660, 0.2340 | 0.3720 | 0.3667 |
| Néel | 8 | 0.0143, 0.1000, 0.2857, 0.4492, 0.1508 | 0.3444 | 0.3321 |
| Singlet product | 4 | 0, 0.3713, 0.6287 | 0.1856 | 0 |
| Singlet product | 6 | 0, 0, 0.1320, 0.8680 | 0.0440 | 0 |
| Singlet product | 8 | 0, 0, 0, 0.1913, 0.8087 | 0.0478 | 0 |

Only the two-particle (and hence the fully lost) entries change; sectors with ≥4 particles keep their symmetry values. The Néel nearest-neighbour occupancy-conditioned correlation tends to 0.113 (N=4), 0.241 (N=6) and 0.236 (N=8) instead of 1/4; for the 4-site ring the (0,2) pair stays exactly at +1/4 by reflection symmetry. Sector \(S^2\) with two survivors: 1.50 (N=4), 1.93 (N=6), 1.78 (N=8) instead of 2. Computing the N=8 entries took ~17 min each.

The slowest decay rates of non-dark states on the ring are 0.16 (N=4), 0.015 (N=6) and 0.013 (N=8), so N=6 and N=8 are still approaching these limits at t=120, as they were on the open chain.

### Open chain: analytic limits

On the open chain the analytic limits are exact: counting the dark subspace of every \((a,a)\) sector for N=4, 6, 8 gives exactly \(\binom{N}{2a}\) states, the maximal-spin ones (on the ring the \((1,1)\) sector has the extra 2, 2, 4), and the exact solver reproduces the formulas to 1e-8 (checked in the validator for N=4, 6). The analysis therefore uses the formulas for OBC runs.

The Néel spin-sector weights
\[ w_S=\frac{\binom{N}{N/2-S}-\binom{N}{N/2-S-1}}{\binom{N}{N/2}} \]
give \(P(n)_\infty=w_{N/2-n}\), \(\langle N\rangle_\infty=\sum_S 2S\,w_S\) and \(P_{\rm NL}(\infty)=w_{N/2}\); the singlet product loses all particles. These follow from SU(2) symmetry when the maximal-spin states are the only dark states, which is true on the open chain (and for N=2).

| Initial state (open chain) | N | Mean particle fraction | No-loss probability |
|---|---:|---:|---:|
| Néel | 2 | 0.500000 | 0.500000 |
| Néel | 4 | 0.416667 | 0.166667 |
| Néel | 6 | 0.366667 | 0.050000 |
| Néel | 8 | 0.332143 | 0.014286 |
| Singlet product | 8 | 0 | 0 |

Final loss-event probabilities (n = 0, 1, …, N/2): Néel N=2 `[1/2, 1/2]`, N=4 `[1/6, 1/2, 1/3]`, N=6 `[1/20, 1/4, 9/20, 1/4]`, N=8 `[1/70, 1/10, 2/7, 2/5, 1/5]`; singlet N=8 `[0,0,0,0,1]`. Unconditioned \(\langle S^2_{\rm tot}\rangle\) is N/2 (Néel) or 0 (singlet) at all times; in the no-loss branch the Néel value tends to \((N/2)(N/2+1)\); in the current-event sector with \(N_f\) particles to \((N_f/2)(N_f/2+1)\); the occupancy-conditioned correlation of Néel survivors tends to +1/4.

## 5. Output (unchanged file names and keys)

Each run directory contains `trajectory_summary.npz`, `simulation_metadata.json`, `spin_symmetry_diagnostics.json`, `no_loss_summary.npz`, `no_loss_metadata.json`, `plots/*.pdf` (the same 13 figures as before), `plot_data/plot_data.npz`, `plot_data/fit_parameters.json`, `plot_data/plot_metadata.json` and `analysis_report.json`. Additions only: `loss_on_per_step` in both summaries (and `pulse_window` in `plot_data.npz` for pulses), the boundary / loss-profile / pulse / `measure_every` fields in the metadata, per-pair conditioned-correlation limits and the source of the limits in `plot_metadata.json`, and `plot_data/exact_long_time_limits.json` for ring runs. Figure titles now carry (PBC) or (OBC). On the ring the conditioned-correlation limits differ between pairs, so they are drawn as dashed lines in each pair's colour.

Figures: particle survival; no-loss probability; loss-event probabilities vs time; final event distribution; unconditioned \(S^2\); \(S^2\) by current loss sector; no-loss \(S^2\); unconditioned pair correlations; pair single-occupancy probabilities with fits; occupancy-conditioned correlations; no-loss correlations; no-loss conditioned correlations; no-loss pair occupancies with fits. Default pairs are (0,1)…(0,4); on the ring (0,j) and (0,N−j) are equivalent.

## 6. Running by hand

```bash
python -m pip install -r requirements.txt
python validate_pair_loss_mps.py          # ~30 s: exact-diagonalisation, exact-limit and Trotter-leak checks
python -u simulate_pair_loss_mps.py --N 8 --initial neel --N-traj 1000 --workers 16 --run-dir results/neel_N8
python -u simulate_no_loss_mps.py   --N 8 --initial neel --run-dir results/neel_N8
python -u analyse_pair_loss_mps.py  --run-dir results/neel_N8
```

Add `--loss-profile pulse --pulse-start 0 --pulse-duration 5` to both simulation commands for a pulse, and `--boundary obc` for the open chain. The no-loss run must use the same `--D`, `--dt`, `--tmax`, boundary and loss settings as the trajectory run (the analysis warns otherwise).

## 7. Dicke dark-state benchmark

`--initial dicke` prepares the zero-magnetisation maximum-spin state (exact MPS bond dimension N/2+1). It is an exact dark state on the ring as well: `N_particles=N`, `P(no loss)=1`, \(S^2=N(N+2)/4\), unit pair occupancy and \(\langle\mathbf S_i\cdot\mathbf S_j\rangle=+1/4\). The preflight validator tests it for N=2,4,6,8 with both boundary conditions.
