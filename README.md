# Loss-induced magnetism with Lindblad dynamics and MPS

Final project for *Advanced Methods in Quantum Many-Body Theory*, ETH Zürich, HS 2026 (Project 3).
Felix Brenner, David Fey, Lovro Lotrič.

## The project

**Question.** How can particle loss change magnetic correlations, and how do the initial state and
conditioning of measurements affect the answer?

We study a 1D Fermi–Hubbard chain at μ = 0, starting from one fermion per site, with on-site pair loss
described by a Lindblad master equation:

```
dρ/dt = -i[H_Hub, ρ] + Σ_j ( L_j ρ L_j† - ½{L_j† L_j, ρ} ),     L_j = sqrt(2γ) c_{j↓} c_{j↑}
```

**What we have to do (required outcomes):**

1. **Trajectories and mechanism:** derive the effective non-Hermitian Hamiltonian, jump probabilities
   and post-jump state. Tell no-loss evolution apart from the unconditioned Lindblad ensemble. Explain
   the role of virtual doublons and spin-dependent lifetimes in the strong-coupling spin picture.
2. **MPS calculation and validation:** simulate quantum trajectories with stochastic jumps on an
   interacting chain beyond a dimer using MPS. Validate against an exact small-system calculation and
   reproduce a published many-site result (Nakagawa et al., PRL 124, 147203, Figs. 3–4, eight sites).
   Assess time-step, bond-dimension and trajectory-sampling errors.
3. **Correlations and symmetry:** compare unconditioned, no-loss and occupancy-conditioned spin
   correlations; report particle-survival and conditioning probabilities; compare a Néel state with a
   product of nearest-neighbour singlets; derive the constraint on total-spin-sector populations, check
   ⟨S²_tot⟩, and use this to qualify claims that loss produces ferromagnetism.

**Our independent questions:**

- **Spectral analysis:** does the lossy system behave as an insulator or as a metal (conductor)?
  We track the time-resolved spectral function A(ω; t₀) and its single-particle gap as particles are lost.
- **Constant loss vs. loss pulse:** how do constant loss and a finite loss pulse compare at a common
  observation time, once particle survival is accounted for?

## Repository layout
**ALL CODING DONE WITH CLAUDE!**
```
.
├── README.md
├── Useful links and reading materials   project brief and the four reference papers
└── code/
    ├── mps_simulations/          MPS quantum trajectories (outcomes 2 and 3, loss pulse)
    ├── error_analysis/           exact Lindblad vs. MPS error sweep (outcome 2)
    └── spectral_func_analysis/   exact time-resolved spectral function (insulator vs. metal)
```

### `code/mps_simulations/`: trajectories, correlations and the loss pulse

Charge-conserving MPS/TEBD simulation of the pair-loss Hubbard chain, on a ring (default) or an open
chain. Produces particle survival, no-loss probability, ⟨S²_tot⟩, and unconditioned and
occupancy-conditioned spin correlations for Néel, singlet-product and Dicke initial states, with
constant loss or a square loss pulse. See `README_EULER.md` for the full details.

| File | Purpose |
|---|---|
| `pair_loss_mps_core.py` | MPS core: TEBD gates, charge-block SVD, fermionic swaps for the ring bond, observables, loss schedule |
| `simulate_pair_loss_mps.py` | Parallel stochastic trajectories (unconditioned ensemble) |
| `simulate_no_loss_mps.py` | Deterministic no-jump evolution and P(no loss) |
| `analyse_pair_loss_mps.py` | Turns run summaries into PDF figures and `plot_data.npz` |
| `validate_pair_loss_mps.py` | Preflight tests against dense exact evolution |
| `exact_long_time_limits.py` (+ `_table.json`) | Exact t → ∞ limits, including the extra dark states on the ring |
| `compare_boundaries.py` | Open chain vs. ring comparison |
| `run_*.slurm`, `submit_*.sh` | Euler job scripts: OBC and PBC suites, N = 4 Néel pulse scans, boundary comparison |

### `code/error_analysis/`: numerical errors

`pair_loss_parameter_sweep_fast.py` compares MPS trajectories with the exact Lindblad density matrix
(N = 4) and sweeps bond dimension D, time step dt and the number of trajectories. It separates the
systematic (Trotter and truncation) error from the sampling noise floor. Run it with
`run_pair_loss_error_sweep_fast.slurm`; see `README_error_sweep_fast.md`.

### `code/spectral_func_analysis/`: insulator or metal?

`dissipative_spectral_function.py` computes the exact retarded Green function of the full Lindbladian
at waiting time t₀ (quantum regression theorem), split into particle addition and removal. At each t₀
it extracts the gap and edge damping and classifies the state, for example as Mott insulator,
loss-broadened, doped/metal-like or empty. Run it with `run_dissipative_spectral_function.slurm`.

## Running

All jobs were run on ETH's Euler cluster (`module load stack/2024-06 python/3.12.8`; numpy and scipy are
needed). Each SLURM script runs the validation first and writes results into its own run folder, e.g.

```bash
cd code/mps_simulations && sbatch run_obc_suite.slurm
cd code/error_analysis && sbatch run_pair_loss_error_sweep_fast.slurm
cd code/spectral_func_analysis && sbatch run_dissipative_spectral_function.slurm
```

Conventions across all codes: t = ħ = 1, default U = γ = 10, local basis {|0⟩, |↑⟩, |↓⟩, |↑↓⟩},
site-major Jordan–Wigner order.

## References

- M. Nakagawa et al., *Dynamical Sign Reversal of Magnetic Correlations in Dissipative Hubbard Models*, PRL 124, 147203 (2020)
- A. J. Daley, *Quantum trajectories and open many-body quantum systems*, Adv. Phys. 63, 77 (2014)
- U. Schollwöck, *The density-matrix renormalization group in the age of matrix product states*, Ann. Phys. 326, 96 (2011)
- M. Foss-Feig et al., *Steady-State Many-Body Entanglement of Hot Reactive Fermions*, PRL 109, 230501 (2012)
