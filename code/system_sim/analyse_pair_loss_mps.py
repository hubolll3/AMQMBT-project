#!/usr/bin/env python3
"""Parallelized analysis of an MPS pair-loss dataset created by simulate_pair_loss_mps.py.

Designed for multi-core / cluster execution (e.g., ETH Euler).
Reads saved MPS snapshots across trajectories in parallel, computes observables,
saves trajectory-resolved and ensemble data, and generates PDF plots.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless cluster nodes
import matplotlib.pyplot as plt

I4 = np.eye(4, dtype=complex)
CUP = np.zeros((4, 4), complex); CUP[0, 1] = 1.; CUP[2, 3] = 1.
CDN = np.zeros((4, 4), complex); CDN[0, 2] = 1.; CDN[1, 3] = -1.
NUP = CUP.conj().T @ CUP; NDN = CDN.conj().T @ CDN
DOUB = NUP @ NDN; NLOC = NUP + NDN
SZ = 0.5 * (NUP - NDN)
SP = CUP.conj().T @ CDN; SM = CDN.conj().T @ CUP
PSINGLE = NUP + NDN - 2 * DOUB


def expect(A, ops):
    """Expectation of a product of local operators on an MPS."""
    E = np.ones((1, 1), complex)
    for i, a in enumerate(A):
        O = ops.get(i, I4)
        E = np.einsum('ab,asr,st,btu->ru', E, a.conj(), O, a, optimize=True)
    return float(E[0, 0].real)


def restore_mps_from_arrays(flat, shapes, offsets):
    """Reconstruct one MPS snapshot from arrays already loaded from disk."""
    tensors = []
    for site in range(len(shapes)):
        lo = int(offsets[site])
        hi = int(offsets[site + 1])
        tensors.append(flat[lo:hi].reshape(tuple(int(x) for x in shapes[site])).copy())
    return tensors


def calculate_observables(A):
    """Calculate all-site spin and occupancy matrices for a single MPS."""
    N = len(A)
    particle_number = sum(expect(A, {i: NLOC}) for i in range(N))
    single = np.array([expect(A, {i: PSINGLE}) for i in range(N)], dtype=float)
    corr = np.zeros((N, N), dtype=float)
    cond_prob = np.zeros((N, N), dtype=float)

    for i in range(N):
        corr[i, i] = 0.75 * single[i]
        cond_prob[i, i] = single[i]
        for j in range(i + 1, N):
            pij = expect(A, {i: PSINGLE, j: PSINGLE})
            cij = expect(A, {i: SZ, j: SZ})
            cij += 0.5 * expect(A, {i: SP, j: SM})
            cij += 0.5 * expect(A, {i: SM, j: SP})
            corr[i, j] = corr[j, i] = cij
            cond_prob[i, j] = cond_prob[j, i] = pij

    s2_total = float(np.sum(corr))
    return particle_number, single, corr, cond_prob, s2_total


def mean_sem(values, axis=0):
    mean = np.mean(values, axis=axis)
    n = values.shape[axis]
    if n > 1:
        sem = np.std(values, axis=axis, ddof=1) / np.sqrt(n)
    else:
        sem = np.zeros_like(mean, dtype=float)
    return mean, sem


def choose_pairs(pairs, N):
    if isinstance(pairs, str) and pairs.lower() == 'all':
        selected = [(i, j) for i in range(N) for j in range(i + 1, N)]
    elif pairs is None:
        selected = [(0, 1), (0, N - 1), (N // 2 - 1, N // 2)]
        selected = list(dict.fromkeys(selected))
    else:
        selected = [tuple(map(int, pair)) for pair in pairs]
    for i, j in selected:
        if i < 0 or j < 0 or i >= N or j >= N or i == j:
            raise ValueError(f'Invalid site pair {(i, j)} for N={N}; use distinct 0-based indices.')
    return selected


def save_plot(fig, path_base):
    fig.savefig(path_base.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_pair_timeseries(times, mean, sem, pairs, outdir, prefix, quantity, ylabel):
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for i, j in pairs:
        y = mean[:, i, j]
        e = sem[:, i, j]
        ax.plot(times, y, lw=1.8, label=f'({i},{j})')
        ax.fill_between(times, y - e, y + e, alpha=0.14)
    ax.set_xlabel('Time')
    ax.set_ylabel(ylabel)
    ax.set_title(quantity)
    ax.grid(alpha=0.25)
    ax.legend(title='Sites (0-based)', fontsize=8, ncol=2)
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_{quantity.lower().replace(" ", "_")}')


def plot_matrix(matrix, path_base, title, cbar_label):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, origin='lower', aspect='equal', cmap='viridis')
    ax.set_xlabel('Site j')
    ax.set_ylabel('Site i')
    ax.set_title(title)
    ax.set_xticks(range(matrix.shape[0]))
    ax.set_yticks(range(matrix.shape[0]))
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    save_plot(fig, path_base)


def get_default_workers() -> int:
    slurm_cpus = os.environ.get('SLURM_CPUS_PER_TASK')
    if slurm_cpus:
        return max(1, int(slurm_cpus))
    return max(1, os.cpu_count() or 1)


def _analyse_single_trajectory(args):
    """Worker function to compute observables across all time steps for one trajectory."""
    tr, dataset_dir_str, initial, N, times = args
    dataset_dir = Path(dataset_dir_str)
    ntime = len(times)

    state_file = dataset_dir / f'pairloss_{initial}_N{N}_traj{tr:05d}_states.npz'
    if not state_file.is_file():
        raise FileNotFoundError(f'Missing trajectory file: {state_file}')

    p_num = np.zeros(ntime, float)
    s_occ = np.zeros((ntime, N), float)
    s_corr = np.zeros((ntime, N, N), float)
    c_prob = np.zeros((ntime, N, N), float)
    s2_tot = np.zeros(ntime, float)

    with np.load(state_file, allow_pickle=False) as saved:
        state_times = saved['times']
        if len(state_times) != ntime or not np.allclose(state_times, times):
            raise ValueError(f'Time grid mismatch in {state_file.name}')
        flat = saved['tensors']
        shapes = saved['tensor_shapes']
        offsets = saved['tensor_offsets']

        for it in range(ntime):
            A = restore_mps_from_arrays(flat, shapes[it], offsets[it])
            n_part, one_occ, corr, pcond, s2 = calculate_observables(A)
            p_num[it] = n_part
            s_occ[it] = one_occ
            s_corr[it] = corr
            c_prob[it] = pcond
            s2_tot[it] = s2

    return tr, p_num, s_occ, s_corr, c_prob, s2_tot


def main(dataset_dir=None, pairs=None, make_all_pair_lines=False, n_workers=None):
    """Analyse a dataset directory in parallel across worker processes."""
    wall_start = time.perf_counter()

    if dataset_dir is None:
        root = Path('pair_loss_datasets')
        candidates = [p for p in root.glob('pairloss_*') if p.is_dir()]
        if not candidates:
            raise FileNotFoundError(
                "No dataset directory found in ./pair_loss_datasets. "
                "Set --dataset-dir to the folder created by the simulation."
            )
        dataset_dir = max(candidates, key=lambda p: p.stat().st_mtime)

    dataset_dir = Path(dataset_dir)
    metadata_files = list(dataset_dir.glob('*_metadata.json'))
    if not metadata_files:
        raise FileNotFoundError(f'No *_metadata.json found in {dataset_dir}')
    with metadata_files[0].open('r', encoding='utf-8') as f:
        metadata = json.load(f)

    N = int(metadata['N'])
    ntraj = int(metadata['N_traj'])
    initial = metadata['initial_condition']
    prefix = f'pairloss_{initial}_N{N}'

    workers = get_default_workers() if n_workers is None else max(1, int(n_workers))
    workers = min(workers, ntraj)

    jump_file = dataset_dir / metadata['jump_log_file']
    if not jump_file.is_file():
        raise FileNotFoundError(f'Missing jump log: {jump_file}')

    with np.load(jump_file, allow_pickle=False) as jdata:
        times = jdata['times'].astype(float)
        loss_events = jdata['loss_events_cumulative'].astype(np.int16)
        loss_events_step = jdata['loss_events_per_step'].astype(np.int16)
        jump_event_times = jdata['jump_event_times'].astype(float)
        jump_event_sites = jdata['jump_event_sites'].astype(np.int16)

    ntime = len(times)
    selected_pairs = choose_pairs('all' if make_all_pair_lines else pairs, N)

    particle_number = np.zeros((ntraj, ntime), float)
    single_occ = np.zeros((ntraj, ntime, N), float)
    spin_corr = np.zeros((ntraj, ntime, N, N), float)
    conditioning_prob = np.zeros((ntraj, ntime, N, N), float)
    s2_total = np.zeros((ntraj, ntime), float)

    print(
        f'Parallel analysis of {dataset_dir} '
        f'({ntraj} trajectories, {ntime} time points, workers={workers}).'
    )

    tasks = [(tr, str(dataset_dir), initial, N, times) for tr in range(ntraj)]
    completed = 0
    progress_step = max(1, min(10, ntraj // 10 if ntraj >= 10 else 1))

    if workers == 1:
        for task in tasks:
            tr, p_num, s_occ, s_corr, c_prob, s2_tot = _analyse_single_trajectory(task)
            particle_number[tr] = p_num
            single_occ[tr] = s_occ
            spin_corr[tr] = s_corr
            conditioning_prob[tr] = c_prob
            s2_total[tr] = s2_tot
            completed += 1
            if completed % progress_step == 0 or completed == ntraj:
                print(f'  analysed trajectory {completed}/{ntraj}', flush=True)
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_analyse_single_trajectory, task) for task in tasks]
            for fut in cf.as_completed(futures):
                tr, p_num, s_occ, s_corr, c_prob, s2_tot = fut.result()
                particle_number[tr] = p_num
                single_occ[tr] = s_occ
                spin_corr[tr] = s_corr
                conditioning_prob[tr] = c_prob
                s2_total[tr] = s2_tot
                completed += 1
                if completed % progress_step == 0 or completed == ntraj:
                    print(f'  analysed trajectory {completed}/{ntraj}', flush=True)

    particle_survival = particle_number / float(N)
    particle_mean, particle_sem = mean_sem(particle_survival)
    particle_number_mean, particle_number_sem = mean_sem(particle_number)
    single_mean, single_sem = mean_sem(single_occ)
    corr_mean, corr_sem = mean_sem(spin_corr)
    cond_mean, cond_sem = mean_sem(conditioning_prob)
    s2_mean, s2_sem = mean_sem(s2_total)

    conditioned_corr = np.divide(
        corr_mean, cond_mean, out=np.full_like(corr_mean, np.nan), where=cond_mean > 1e-14
    )
    influence = spin_corr - conditioned_corr[None, :, :, :] * conditioning_prob
    conditioned_corr_sem = np.divide(
        np.std(influence, axis=0, ddof=1) / np.sqrt(ntraj) if ntraj > 1 else np.zeros_like(corr_mean),
        cond_mean,
        out=np.full_like(corr_mean, np.nan),
        where=cond_mean > 1e-14,
    )

    outdir = dataset_dir / f'analysis_{initial}_N{N}'
    outdir.mkdir(exist_ok=True)
    np.savez_compressed(
        outdir / f'{prefix}_analysis_data.npz',
        times=times,
        particle_number_per_trajectory=particle_number,
        particle_survival_per_trajectory=particle_survival,
        single_occupancy_probability_per_trajectory=single_occ,
        spin_correlation_per_trajectory=spin_corr,
        conditioning_probability_per_trajectory=conditioning_prob,
        S2_total_per_trajectory=s2_total,
        loss_events_cumulative=loss_events,
        loss_events_per_step=loss_events_step,
        jump_event_times=jump_event_times,
        jump_event_sites=jump_event_sites,
        particle_number_mean=particle_number_mean,
        particle_number_sem=particle_number_sem,
        particle_survival_mean=particle_mean,
        particle_survival_sem=particle_sem,
        single_occupancy_probability_mean=single_mean,
        single_occupancy_probability_sem=single_sem,
        spin_correlation_mean=corr_mean,
        spin_correlation_sem=corr_sem,
        conditioning_probability_mean=cond_mean,
        conditioning_probability_sem=cond_sem,
        conditioned_spin_correlation=conditioned_corr,
        conditioned_spin_correlation_sem=conditioned_corr_sem,
        S2_total_mean=s2_mean,
        S2_total_sem=s2_sem,
        selected_pairs=np.asarray(selected_pairs, dtype=np.int16),
        metadata_json=np.asarray(json.dumps(metadata)),
    )

    plot_pair_timeseries(
        times, corr_mean, corr_sem, selected_pairs, outdir, prefix,
        'Spin correlations', '<S_i . S_j>'
    )
    plot_pair_timeseries(
        times, conditioned_corr, conditioned_corr_sem, selected_pairs, outdir, prefix,
        'Conditioned spin correlations', '<S_i . S_j> conditioned on both sites singly occupied'
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.plot(times, particle_mean, lw=2, label='Ensemble mean')
    ax.fill_between(times, particle_mean - particle_sem, particle_mean + particle_sem, alpha=0.2)
    ax.set(xlabel='Time', ylabel='Remaining particle fraction', title='Particle survival')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_particle_survival')

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.plot(times, s2_mean, lw=2, label=r'$\langle S_{\mathrm{tot}}^2\rangle$')
    ax.fill_between(times, s2_mean - s2_sem, s2_mean + s2_sem, alpha=0.2)
    ax.set(xlabel='Time', ylabel=r'$\langle \mathbf{S}_{\rm tot}^2\rangle$', title=r'Total spin squared')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_S2_total')

    plot_pair_timeseries(
        times, cond_mean, cond_sem, selected_pairs, outdir, prefix,
        'Conditioning probabilities', 'P(both sites singly occupied)'
    )
    plot_matrix(
        cond_mean[-1], outdir / f'{prefix}_conditioning_probability_matrix_final',
        'Pair single-occupancy probability at final time', r'$P(\Pi_i^{(1)}=1,\Pi_j^{(1)}=1)$'
    )
    plot_matrix(
        corr_mean[-1], outdir / f'{prefix}_spin_correlation_matrix_final',
        'Spin-correlation matrix at final time', r'$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle$'
    )

    max_events = N // 2
    event_distribution = np.zeros((max_events + 1, ntime), float)
    for m in range(max_events + 1):
        event_distribution[m] = np.mean(loss_events == m, axis=0)
    fig, ax = plt.subplots(figsize=(9, 5.8))
    image = ax.imshow(
        event_distribution,
        origin='lower',
        aspect='auto',
        interpolation='nearest',
        extent=[times[0], times[-1], -0.5, max_events + 0.5],
        cmap='viridis',
        vmin=0,
        vmax=max(1e-15, event_distribution.max()),
    )
    ax.set(
        xlabel='Time',
        ylabel='Cumulative number of pair-loss events',
        title='Trajectory distribution of pair-loss events',
    )
    ax.set_yticks(range(max_events + 1))
    fig.colorbar(image, ax=ax, label='Probability')
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_loss_event_distribution')

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    bins = np.arange(-0.5, max_events + 1.5, 1)
    ax.hist(loss_events[:, -1], bins=bins, density=True, rwidth=0.85)
    ax.set(
        xlabel='Total pair-loss events in a trajectory',
        ylabel='Fraction of trajectories',
        title='Final loss-event count distribution',
    )
    ax.set_xticks(range(max_events + 1))
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_final_loss_event_histogram')

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for tr in range(min(ntraj, 20)):
        ax.step(times, loss_events[tr], where='post', lw=1, label=f'Traj. {tr}' if tr < 8 else None)
    ax.set(xlabel='Time', ylabel='Cumulative loss events', title='Loss events in individual trajectories')
    ax.grid(alpha=0.25)
    if ntraj:
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_individual_trajectory_loss_events')

    # 5) No-loss spin correlations: only trajectories with zero total loss events (n_loss == 0).
    noloss_mask = loss_events[:, -1] == 0
    n_noloss = int(np.sum(noloss_mask))
    if n_noloss > 0:
        noloss_corr_mean, noloss_corr_sem = mean_sem(spin_corr[noloss_mask], axis=0)
    else:
        noloss_corr_mean = np.full((ntime, N, N), np.nan, dtype=float)
        noloss_corr_sem = np.full((ntime, N, N), np.nan, dtype=float)

    fig, ax = plt.subplots(figsize=(9, 5.8))
    if n_noloss > 0:
        for i, j in selected_pairs:
            y = noloss_corr_mean[:, i, j]
            e = noloss_corr_sem[:, i, j]
            ax.plot(times, y, lw=1.8, label=f'({i},{j}) [n=0, N_traj={n_noloss}]')
            ax.fill_between(times, y - e, y + e, alpha=0.14)
    else:
        ax.text(
            0.5, 0.5, 'No trajectories with 0 loss events (n=0)',
            ha='center', va='center', transform=ax.transAxes, fontsize=11
        )
    ax.set_xlabel('Time')
    ax.set_ylabel('<S_i . S_j>')
    ax.set_title(f'No-loss spin correlations (n=0 loss events, {n_noloss}/{ntraj} trajectories)')
    ax.grid(alpha=0.25)
    if n_noloss > 0:
        ax.legend(title='Sites (0-based)', fontsize=8, ncol=2)
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_noloss_spin_correlations')

    # 6) Conditioned (pair single-occupancy) probabilities P(Pi_0^(1)=1, Pi_1^(1)=1) for sites (0,1)
    # across total loss-event counts n = 0, 1, 2, 3 compared to the full ensemble.
    if N < 2:
        raise ValueError('Need N >= 2 to evaluate pair (0,1).')
    pair_cond_01 = conditioning_prob[:, :, 0, 1]
    full_01_mean, full_01_sem = mean_sem(pair_cond_01, axis=0)

    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.plot(times, full_01_mean, lw=2.2, color='black', label=f'Full ensemble (all {ntraj} traj.)')
    ax.fill_between(times, full_01_mean - full_01_sem, full_01_mean + full_01_sem, color='black', alpha=0.12)

    loss_counts_to_compare = [0, 1, 2, 3]
    count_stats = {}
    for m_events in loss_counts_to_compare:
        mask_m = loss_events[:, -1] == m_events
        cnt_m = int(np.sum(mask_m))
        count_stats[m_events] = cnt_m
        if cnt_m > 0:
            m_mean, m_sem = mean_sem(pair_cond_01[mask_m], axis=0)
            ax.plot(times, m_mean, lw=1.8, linestyle='--', label=f'n = {m_events} loss events ({cnt_m} traj.)')
            ax.fill_between(times, m_mean - m_sem, m_mean + m_sem, alpha=0.14)
        else:
            ax.plot([], [], lw=1.8, linestyle='--', label=f'n = {m_events} loss events (0 traj.)')

    ax.set_xlabel('Time')
    ax.set_ylabel(r'$P(\Pi_0^{(1)}=1, \Pi_1^{(1)}=1)$')
    ax.set_title('Pair (0,1) single-occupancy probability by loss-event count (n=0,1,2,3) vs. full ensemble')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc='best')
    fig.tight_layout()
    save_plot(fig, outdir / f'{prefix}_pair_0_1_cond_prob_by_loss_events')

    expected_particles = N - 2 * loss_events
    max_number_event_mismatch = float(np.max(np.abs(particle_number - expected_particles)))
    elapsed = time.perf_counter() - wall_start
    report = {
        'dataset_directory': str(dataset_dir.resolve()),
        'analysis_directory': str(outdir.resolve()),
        'N': N,
        'N_traj': ntraj,
        'n_workers': int(workers),
        'analysis_wall_time_s': elapsed,
        'initial_condition': initial,
        'pairs_plotted': [list(pair) for pair in selected_pairs],
        'n_noloss_trajectories': n_noloss,
        'pair_0_1_loss_event_counts': count_stats,
        'max_abs_particle_number_minus_(N-2*events)': max_number_event_mismatch,
        'note_conditioning': 'P_ij=<Pi_i^(1) Pi_j^(1)>; conditional correlator is ensemble mean <Si.Sj> divided by ensemble mean P_ij.',
        'note_S2': 'S_total^2=sum_i <S_i^2> + 2 sum_{i<j}<S_i.S_j>; S_i^2=(3/4)Pi_i^(1).',
    }
    with (outdir / f'{prefix}_analysis_report.json').open('w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f'Max particle-number / event-count consistency deviation: {max_number_event_mismatch:.3e}')
    print(f'Finished analysis in {elapsed:.1f} s ({workers} workers). Saved in:\n{outdir.resolve()}')
    return outdir


def parse_pairs_arg(pairs_str: str | None):
    if pairs_str is None:
        return None
    if pairs_str.strip().lower() == 'all':
        return 'all'
    pairs = []
    for item in pairs_str.split(';'):
        item = item.strip()
        if not item:
            continue
        i_str, j_str = item.split(',')
        pairs.append((int(i_str), int(j_str)))
    return pairs


def parse_args():
    parser = argparse.ArgumentParser(description='Parallel analysis of MPS pair-loss dataset.')
    parser.add_argument('--dataset-dir', type=str, default=None,
                        help='Path to dataset directory (defaults to latest in ./pair_loss_datasets)')
    parser.add_argument('--pairs', type=str, default='0,1;0,2;0,3;0,4',
                        help='Semicolon-separated 0-based site pairs (e.g. "0,1;0,2;0,3;0,4") or "all"')
    parser.add_argument('--all-pairs', action='store_true',
                        help='Plot all distinct pairs i < j')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of worker processes (defaults to SLURM_CPUS_PER_TASK or CPU count)')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    parsed_pairs = parse_pairs_arg(args.pairs)
    main(
        dataset_dir=args.dataset_dir,
        pairs=parsed_pairs,
        make_all_pair_lines=args.all_pairs,
        n_workers=args.workers,
    )
