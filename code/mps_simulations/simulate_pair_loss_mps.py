#!/usr/bin/env python3
"""Parallel MPS quantum-trajectory simulation for pair loss.

This version deliberately does NOT save full MPS snapshots for every trajectory.
It streams per-trajectory observables into online ensemble/sector statistics and
writes only a compact summary NPZ plus metadata. This keeps scratch usage low.

Boundary conditions are periodic by default (``--boundary pbc``); ``obc``
reproduces the previous open chain.  The loss is on at all times by default
(``--loss-profile constant``); ``--loss-profile pulse --pulse-duration T``
switches it on only for t in [pulse_start, pulse_start + T].

Examples
--------
python -u simulate_pair_loss_mps.py --N 8 --D 48 --N-traj 1000 \
    --initial neel --dt 0.05 --tmax 120 --workers 16 --run-dir results/neel_N8

python -u simulate_pair_loss_mps.py --N 4 --initial neel --loss-profile pulse \
    --pulse-start 0 --pulse-duration 5 --run-dir results/neel_N4_pulse5

Supported states: neel, singlet, dicke. Sites are 0-based.
"""
from __future__ import annotations

import os

# One BLAS thread per worker process: the parallelism is over trajectories.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures as cf
import json
import math
import time
from pathlib import Path

import numpy as np

import pair_loss_mps_core as core

_WORKER = None


def default_pairs(n_sites: int):
    # Match the pair selection used in the N=8 figures, while remaining valid
    # for the smaller chains.  On the ring (0,j) and (0,N-j) are equivalent.
    return [(0, j) for j in range(1, min(4, n_sites - 1) + 1)]


def parse_pairs(text: str | None, n_sites: int):
    if text is None or text.strip().lower() == "default":
        pairs = default_pairs(n_sites)
    else:
        pairs = []
        for item in text.split(";"):
            item = item.strip()
            if not item:
                continue
            a, b = item.split(",")
            pairs.append((int(a), int(b)))
    pairs = list(dict.fromkeys(tuple(sorted(p)) for p in pairs))
    for i, j in pairs:
        if i < 0 or j >= n_sites or i == j:
            raise ValueError(f"Invalid pair {(i, j)} for N={n_sites}.")
    if not pairs:
        raise ValueError("At least one distinct pair is required.")
    return pairs


def _measure(state, pairs, check_pair_sum=False):
    n_particles, s2_mpo, corr, cond, s2_pair = core.measure_observables(
        state, pairs, full_pair_sum=check_pair_sum
    )
    consistency_error = 0.0
    if check_pair_sum:
        consistency_error = abs(s2_pair - s2_mpo)
        if consistency_error > 5e-8 * max(1.0, abs(s2_mpo)):
            raise RuntimeError(
                "S_tot^2 consistency failure: independent MPO and full pair-sum "
                f"give {s2_mpo:.12g} and {s2_pair:.12g} (difference {consistency_error:.3e})."
            )
    return n_particles, s2_mpo, corr, cond, consistency_error


def make_gate_sets(t_hop, U, gamma, dt, n_sites, boundary):
    """Full- and half-step gates with the loss on and off."""
    return {
        "full_on": core.make_gate_set(t_hop, U, gamma, dt, n_sites, boundary),
        "half_on": core.make_gate_set(t_hop, U, gamma, dt / 2.0, n_sites, boundary),
        "full_off": core.make_gate_set(t_hop, U, 0.0, dt, n_sites, boundary),
    }


def loss_settings_from_args(args):
    windows = core.parse_pulse_windows(args.pulses) if args.pulses else None
    return {
        "profile": "pulse" if windows else args.loss_profile,
        "pulse_start": float(args.pulse_start),
        "pulse_duration": None if args.pulse_duration is None else float(args.pulse_duration),
        "windows": windows,
    }


def _init_worker(config):
    global _WORKER
    _WORKER = config


def _simulate_one_trajectory(trajectory_id: int):
    """One trajectory. Function is process-pool safe and returns compact data."""
    cfg = _WORKER
    n_sites = cfg["N"]
    n_steps = cfg["n_steps"]
    every = cfg["measure_every"]
    n_records = n_steps // every
    times = cfg["times"]
    dt = cfg["dt_actual"]
    pairs = cfg["pairs"]
    gamma = cfg["gamma"]
    max_bond = cfg["D"]
    cutoff = cfg["svd_cutoff"]
    seed = cfg["seed"]
    gates = cfg["gates"]
    step_on = cfg["step_on"]

    rng = np.random.default_rng(seed + int(trajectory_id) * 104729)
    stratum = int(cfg["traj_stratum"][trajectory_id]) if cfg["strata_states"] else -1
    if stratum >= 0:
        state = core.copy_mps(cfg["strata_states"][stratum])
        s2_target = cfg["strata_S2"][stratum]
    else:
        state = core.initial_mps(n_sites, cfg["initial"])
        s2_target = None
    max_sector_s2_deviation = 0.0
    n_pairs = len(pairs)
    particle_number = np.empty(n_records + 1, dtype=np.float64)
    s2_values = np.empty(n_records + 1, dtype=np.float64)
    spin_corr = np.empty((n_records + 1, n_pairs), dtype=np.float64)
    conditioning = np.empty((n_records + 1, n_pairs), dtype=np.float64)
    loss_events = np.zeros(n_records + 1, dtype=np.int16)

    max_s2_error = 0.0
    max_number_event_error = 0.0
    discarded_sum = 0.0
    discarded_count = 0
    discarded_max = 0.0
    suppressed_norm_loss = 0.0
    max_unitary_norm_error = 0.0

    def add_discarded(values):
        nonlocal discarded_sum, discarded_count, discarded_max
        if values:
            discarded_sum += float(np.sum(values))
            discarded_count += len(values)
            discarded_max = max(discarded_max, float(np.max(values)))

    def record(index: int):
        nonlocal max_s2_error, max_number_event_error
        check = (index == 0 or index == n_records or index % cfg["check_every"] == 0)
        pn, s2, corr, cond, error = _measure(state, pairs, check_pair_sum=check)
        if check:
            core.validate_charge_conservation(state)
        particle_number[index] = pn
        s2_values[index] = s2
        spin_corr[index] = corr
        conditioning[index] = cond
        loss_events[index] = n_events
        max_s2_error = max(max_s2_error, error)
        if s2_target is not None:
            nonlocal_dev[0] = max(nonlocal_dev[0], abs(s2 - s2_target))
        max_number_event_error = max(
            max_number_event_error, abs(pn - (n_sites - 2 * n_events))
        )

    def after_step(step: int):
        if (step + 1) % every == 0:
            record((step + 1) // every)

    nonlocal_dev = [0.0]
    n_events = 0
    record(0)
    max_events = n_sites // 2
    maximum_event_warning_printed = False

    for step in range(n_steps):
        loss_on = bool(step_on[step])
        state_full = core.copy_mps(state)
        try:
            add_discarded(core.tebd_step(
                state_full, gates["full_on"] if loss_on else gates["full_off"], max_bond, cutoff,
                context=f"trajectory={trajectory_id}, step={step}, full step",
            ))
        except Exception as exc:
            raise RuntimeError(
                f"TEBD full-step failure in trajectory {trajectory_id}, step {step}, "
                f"t={step * dt:.8g}.") from exc

        no_jump_norm = core.norm2(state_full)
        if no_jump_norm < -1e-12 or not np.isfinite(no_jump_norm):
            raise FloatingPointError(
                f"Invalid no-jump norm in trajectory {trajectory_id}, step {step}: {no_jump_norm}"
            )
        if no_jump_norm > 1.0 + 2e-8:
            raise FloatingPointError(
                f"Non-Hermitian step increased norm in trajectory {trajectory_id}, "
                f"step {step}: norm^2={no_jump_norm:.12g}"
            )

        if not loss_on:
            # Loss switched off: unitary step, no jump can occur.
            max_unitary_norm_error = max(max_unitary_norm_error, abs(1.0 - no_jump_norm))
            state = state_full
            core.normalize(state)
            after_step(step)
            continue

        no_jump_norm = min(1.0, max(0.0, no_jump_norm))
        p_jump = 1.0 - no_jump_norm
        if p_jump < 2e-14:
            p_jump = 0.0

        # A fully exhausted even-N trajectory has no physical pair left.
        # Do not sample numerical leakage as another pair-loss event.
        if n_events >= max_events:
            suppressed_norm_loss = max(suppressed_norm_loss, p_jump)
            if p_jump > 1e-8 and not maximum_event_warning_printed:
                print(
                    f"[warning] trajectory {trajectory_id}: numerical norm loss "
                    f"{p_jump:.3e} after the maximum {max_events} physical pair-loss "
                    "events; further jumps are suppressed.", flush=True
                )
                maximum_event_warning_printed = True
            state = state_full
            core.normalize(state)
            after_step(step)
            continue

        if p_jump > 0.0 and rng.random() < p_jump:
            # Midpoint state determines the spatial jump channel. The full-step
            # no-jump norm determines the total jump probability.
            state_mid = core.copy_mps(state)
            add_discarded(core.tebd_step(
                state_mid, gates["half_on"], max_bond, cutoff,
                context=f"trajectory={trajectory_id}, step={step}, jump midpoint",
            ))
            core.normalize(state_mid)
            rates = 2.0 * gamma * core.site_expectations(state_mid, core.DOUB)
            rates = np.maximum(rates, 0.0)
            total_rate = float(np.sum(rates))
            if total_rate > 1e-13:
                site = int(rng.choice(n_sites, p=rates / total_rate))
                core.apply_pair_loss_jump(state_mid, site)
                core.validate_charge_conservation(state_mid)
                core.normalize(state_mid)
                add_discarded(core.tebd_step(
                    state_mid, gates["half_on"], max_bond, cutoff,
                    context=f"trajectory={trajectory_id}, step={step}, post-jump half-step",
                ))
                core.normalize(state_mid)
                state = state_mid
                n_events += 1
            else:
                # A numerically non-zero norm decrement with no available
                # doublon channel is a diagnostic, not a fabricated jump.
                state = state_full
                core.normalize(state)
        else:
            state = state_full
            core.normalize(state)

        after_step(step)

    return {
        "trajectory_id": int(trajectory_id),
        "stratum": stratum,
        "max_S2_deviation_from_sector_value": float(nonlocal_dev[0]),
        "particle_number": particle_number,
        "S2_total": s2_values,
        "spin_correlation": spin_corr,
        "conditioning_probability": conditioning,
        "loss_events_cumulative": loss_events,
        "max_s2_pair_mpo_error": float(max_s2_error),
        "max_particle_event_mismatch": float(max_number_event_error),
        "discarded_weight_sum": float(discarded_sum),
        "discarded_weight_count": int(discarded_count),
        "max_discarded_weight": float(discarded_max),
        "max_suppressed_post_max_event_norm_loss": float(suppressed_norm_loss),
        "max_norm_error_with_loss_off": float(max_unitary_norm_error),
    }


class OnlineMoments:
    """Welford mean/variance accumulator for a fixed-shaped observable."""
    def __init__(self, shape):
        self.count = 0
        self.mean = np.zeros(shape, dtype=np.float64)
        self.m2 = np.zeros(shape, dtype=np.float64)

    def update(self, value):
        value = np.asarray(value, dtype=np.float64)
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def mean_sem(self):
        if self.count < 2:
            return self.mean.copy(), np.zeros_like(self.mean)
        variance = self.m2 / (self.count - 1)
        return self.mean.copy(), np.sqrt(np.maximum(variance, 0.0) / self.count)


class OnlineBivariateMoments:
    """Online means, variances and covariance for (spin numerator, occupancy)."""
    def __init__(self, shape):
        self.count = 0
        self.mean_x = np.zeros(shape, dtype=np.float64)
        self.mean_y = np.zeros(shape, dtype=np.float64)
        self.m2_x = np.zeros(shape, dtype=np.float64)
        self.m2_y = np.zeros(shape, dtype=np.float64)
        self.co_moment = np.zeros(shape, dtype=np.float64)

    def update(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.count += 1
        dx = x - self.mean_x
        dy = y - self.mean_y
        self.mean_x += dx / self.count
        self.mean_y += dy / self.count
        self.m2_x += dx * (x - self.mean_x)
        self.m2_y += dy * (y - self.mean_y)
        self.co_moment += dx * (y - self.mean_y)

    def ratio_mean_sem(self, denominator_floor=1e-12):
        ratio = np.divide(
            self.mean_x, self.mean_y,
            out=np.full_like(self.mean_x, np.nan),
            where=self.mean_y > denominator_floor,
        )
        if self.count < 2:
            return ratio, np.full_like(ratio, np.nan)
        var_x = self.m2_x / (self.count - 1)
        var_y = self.m2_y / (self.count - 1)
        cov_xy = self.co_moment / (self.count - 1)
        residual_var = var_x + ratio * ratio * var_y - 2.0 * ratio * cov_xy
        sem = np.divide(
            np.sqrt(np.maximum(residual_var, 0.0) / self.count),
            self.mean_y,
            out=np.full_like(ratio, np.nan),
            where=self.mean_y > denominator_floor,
        )
        return ratio, sem


def _update_sector_moments(counts, means, m2, loss_events, values):
    """Group at each time by the current cumulative jump count (not final count)."""
    n_sector, n_time = counts.shape
    for sector in range(n_sector):
        mask = loss_events == sector
        if not np.any(mask):
            continue
        old_count = counts[sector, mask].astype(np.float64)
        old_mean = means[sector, mask]
        v = values[mask]
        new_count = old_count + 1.0
        delta = v - old_mean
        new_mean = old_mean + delta / new_count
        m2[sector, mask] += delta * (v - new_mean)
        means[sector, mask] = new_mean
        counts[sector, mask] += 1


class StratumStats:
    """Per-stratum online statistics of one trajectory ensemble."""
    def __init__(self, n_times, n_pairs, max_events):
        self.max_events = max_events
        self.particle = OnlineMoments((n_times,))
        self.s2 = OnlineMoments((n_times,))
        self.corr = OnlineMoments((n_times, n_pairs))
        self.cond = OnlineMoments((n_times, n_pairs))
        self.corr_occ = OnlineBivariateMoments((n_times, n_pairs))
        self.events = OnlineMoments((max_events + 1, n_times))        # indicator of n events
        self.sector = OnlineBivariateMoments((max_events + 1, n_times))  # (S2 * indicator, indicator)

    def update(self, pnum, s2, corr, cond, events):
        self.particle.update(pnum)
        self.s2.update(s2)
        self.corr.update(corr)
        self.cond.update(cond)
        self.corr_occ.update(corr, cond)
        ind = np.stack([(events == n).astype(np.float64) for n in range(self.max_events + 1)])
        self.events.update(ind)
        self.sector.update(ind * s2[None, :], ind)


def combine_mean(stats, weights, attr):
    """Stratified mean and SEM: sum_k w_k mean_k, sqrt(sum_k w_k^2 var_k / n_k)."""
    mean = sum(w * getattr(st, attr).mean for st, w in zip(stats, weights))
    var = 0.0
    for st, w in zip(stats, weights):
        mom = getattr(st, attr)
        if mom.count > 1:
            var = var + w * w * np.maximum(mom.m2 / (mom.count - 1), 0.0) / mom.count
    return np.asarray(mean, dtype=float), np.sqrt(np.asarray(var + 0.0 * mean, dtype=float))


def combine_ratio(stats, weights, attr, floor=1e-12):
    """Stratified ratio of means sum w mx / sum w my with a delta-method SEM (NaN where my=0)."""
    mx = sum(w * getattr(st, attr).mean_x for st, w in zip(stats, weights))
    my = sum(w * getattr(st, attr).mean_y for st, w in zip(stats, weights))
    ok = my > floor
    ratio = np.divide(mx, my, out=np.full_like(mx, np.nan), where=ok)
    var = np.zeros_like(mx)
    r0 = np.where(ok, ratio, 0.0)
    for st, w in zip(stats, weights):
        b = getattr(st, attr)
        if b.count > 1:
            vx, vy, cxy = b.m2_x / (b.count - 1), b.m2_y / (b.count - 1), b.co_moment / (b.count - 1)
            var += w * w * np.maximum(vx + r0 * r0 * vy - 2.0 * r0 * cxy, 0.0) / b.count
    sem = np.divide(np.sqrt(var), my, out=np.full_like(mx, np.nan), where=ok)
    return ratio, sem


def time_grid(tmax: float, dt: float, measure_every: int):
    """Steps of length <= dt; observables on every measure_every-th step."""
    n_records = max(1, int(math.ceil(tmax / (dt * measure_every) - 1e-9)))
    n_steps = n_records * measure_every
    return n_steps, float(tmax / n_steps), np.linspace(0.0, tmax, n_records + 1)


def run_label(initial, n_sites, D, tmax, dt, n_traj, seed, boundary, loss):
    label = f"{initial}_N{n_sites}_{boundary}_D{D}_T{tmax:g}_dt{dt:g}_traj{n_traj}_seed{seed}"
    if loss["profile"] == "pulse":
        windows = loss.get("windows") or [(loss["pulse_start"], loss["pulse_start"] + loss["pulse_duration"])]
        label += "_pulse" + "+".join(f"{a:g}-{b:g}" for a, b in windows)
    return label


def make_run_directory(run_dir: str | None, output_root: str, label: str):
    if run_dir:
        path = Path(run_dir).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / label
    suffix = 1
    while path.exists():
        path = root / f"{label}_run{suffix:02d}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def loss_metadata(schedule, gamma):
    windows_text = ", ".join(f"[{a:g}, {b:g})" for a, b in schedule["pulse_windows"])
    return {
        "pulse_windows": schedule["pulse_windows"],
        "pulse_windows_requested": schedule["pulse_windows_requested"],
        "loss_profile": schedule["profile"],
        "pulse_start": schedule["pulse_start"],
        "pulse_end": schedule["pulse_end"],
        "pulse_duration": schedule["pulse_duration"],
        "pulse_start_requested": schedule["pulse_start_requested"],
        "pulse_duration_requested": schedule["pulse_duration_requested"],
        "loss_description": (
            f"gamma={gamma:g} at all times" if schedule["profile"] == "constant" else
            f"square pulse(s): gamma={gamma:g} for t in {windows_text}, gamma=0 otherwise"
        ),
    }


def run_simulation(*, n_sites: int, max_bond: int, n_traj: int, dt: float,
                   tmax: float, t_hop: float, U: float, gamma: float,
                   initial: str, svd_cutoff: float, seed: int, workers: int,
                   pairs, check_every: int, run_dir: Path, boundary: str = "pbc",
                   loss: dict | None = None, measure_every: int = 1,
                   spin_strata: str = "auto", min_per_stratum: int = 25):
    loss = loss or {"profile": "constant", "pulse_start": 0.0, "pulse_duration": None}
    if n_sites not in (2, 4, 6, 8):
        raise ValueError("This production suite is configured for N=2,4,6,8.")
    if initial not in ("neel", "singlet", "dicke"):
        raise ValueError("Initial state must be 'neel', 'singlet', or 'dicke'.")
    if boundary not in core.BOUNDARIES:
        raise ValueError(f"boundary must be one of {core.BOUNDARIES}")
    if min(max_bond, n_traj, workers, check_every, measure_every) < 1 or dt <= 0 or tmax <= 0:
        raise ValueError("D, N_traj, workers, check_every, measure_every, dt and tmax must be positive.")
    if min(t_hop, U, gamma, svd_cutoff) < 0:
        raise ValueError("t-hop, U, gamma and SVD cutoff must be nonnegative.")

    n_steps, dt_actual, times = time_grid(tmax, dt, measure_every)
    schedule = core.build_loss_schedule(tmax, n_steps, loss["profile"],
                                        loss["pulse_start"], loss["pulse_duration"],
                                        windows=loss.get("windows"))
    gates = make_gate_sets(t_hop, U, gamma, dt_actual, n_sites, boundary)

    max_events = n_sites // 2
    n_pairs = len(pairs)
    n_times = len(times)
    sector_counts = np.zeros((max_events + 1, n_times), dtype=np.int32)
    event_counts = np.zeros((max_events + 1, n_times), dtype=np.int32)

    # Total-spin strata: exact weights, trajectories allocated proportionally.
    strata = core.spin_sector_states(n_sites, initial) if spin_strata == "auto" else None
    if strata is not None and len(strata) < 2:
        strata = None
    if strata is None:
        weights = [1.0]
        alloc = [int(n_traj)]
        strata_states, strata_S2 = [], []
    else:
        weights = [w for _, w, _ in strata]
        alloc = [max(int(min_per_stratum), int(round(w * n_traj))) for w in weights]
        strata_states = [m for _, _, m in strata]
        strata_S2 = [S * (S + 1.0) for S, _, _ in strata]
    traj_stratum = np.concatenate([np.full(n, k, dtype=np.int32) for k, n in enumerate(alloc)])
    np.random.default_rng(seed).shuffle(traj_stratum)
    n_traj_requested = int(n_traj)
    n_traj = int(traj_stratum.size)
    stats = [StratumStats(n_times, n_pairs, max_events) for _ in weights]

    config = {
        "N": n_sites,
        "D": max_bond,
        "n_steps": n_steps,
        "dt_actual": dt_actual,
        "times": times,
        "gamma": gamma,
        "initial": initial,
        "svd_cutoff": svd_cutoff,
        "seed": seed,
        "pairs": pairs,
        "check_every": check_every,
        "measure_every": int(measure_every),
        "gates": gates,
        "step_on": schedule["step_on"],
        "strata_states": strata_states,
        "strata_S2": strata_S2,
        "traj_stratum": traj_stratum,
    }

    wall_start = time.perf_counter()
    completed = 0
    max_s2_error = 0.0
    max_number_error = 0.0
    total_discarded_sum = 0.0
    total_discarded_count = 0
    global_max_discarded = 0.0
    max_postlimit_norm_loss = 0.0
    max_off_norm_error = 0.0
    max_sector_s2_dev = 0.0

    workers = min(int(workers), int(n_traj))
    print(
        f"Parallel MPS trajectories: initial={initial}, N={n_sites}, boundary={boundary}, "
        f"D={max_bond}, N_traj={n_traj}, workers={workers}, tmax={tmax:g}, dt={dt_actual:g}, "
        f"measured every {measure_every} steps",
        flush=True,
    )
    print(f"Loss: {loss_metadata(schedule, gamma)['loss_description']}", flush=True)
    print(f"Selected pairs (0-based): {pairs}", flush=True)
    if strata is not None:
        print("Spin-stratified sampling: " + ", ".join(
            f"S={S:g} (weight {w:.4f}, {n} traj)" for (S, w, _), n in zip(strata, alloc)), flush=True)
    print("Full MPS snapshots are not written; only compact observable statistics are retained.", flush=True)

    with cf.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(config,)
    ) as executor:
        pending = {}
        next_id = 0
        inflight_limit = max(2 * workers, workers + 1)
        while next_id < n_traj and len(pending) < inflight_limit:
            fut = executor.submit(_simulate_one_trajectory, next_id)
            pending[fut] = next_id
            next_id += 1

        while pending:
            done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for future in done:
                pending.pop(future, None)
                result = future.result()
                completed += 1
                pnum = result["particle_number"]
                s2 = result["S2_total"]
                corr = result["spin_correlation"]
                cond = result["conditioning_probability"]
                events = result["loss_events_cumulative"]

                stats[max(result["stratum"], 0)].update(pnum, s2, corr, cond, events)
                for sector in range(max_events + 1):
                    indicator = (events == sector).astype(np.int32)
                    event_counts[sector] += indicator
                    sector_counts[sector] += indicator
                max_sector_s2_dev = max(max_sector_s2_dev, result["max_S2_deviation_from_sector_value"])

                max_s2_error = max(max_s2_error, result["max_s2_pair_mpo_error"])
                max_number_error = max(max_number_error, result["max_particle_event_mismatch"])
                total_discarded_sum += result["discarded_weight_sum"]
                total_discarded_count += result["discarded_weight_count"]
                global_max_discarded = max(global_max_discarded, result["max_discarded_weight"])
                max_postlimit_norm_loss = max(
                    max_postlimit_norm_loss, result["max_suppressed_post_max_event_norm_loss"]
                )
                max_off_norm_error = max(max_off_norm_error, result["max_norm_error_with_loss_off"])

                if completed == 1 or completed % max(1, n_traj // 20) == 0 or completed == n_traj:
                    elapsed = time.perf_counter() - wall_start
                    rate = completed / max(elapsed, 1e-9)
                    eta = (n_traj - completed) / max(rate, 1e-9)
                    print(
                        f"  completed {completed}/{n_traj} trajectories; "
                        f"elapsed={elapsed/60:.1f} min; estimated remaining={eta/60:.1f} min",
                        flush=True,
                    )
                if next_id < n_traj:
                    fut = executor.submit(_simulate_one_trajectory, next_id)
                    pending[fut] = next_id
                    next_id += 1

    particle_mean, particle_sem = combine_mean(stats, weights, "particle")
    s2_mean, s2_sem = combine_mean(stats, weights, "s2")
    corr_mean, corr_sem = combine_mean(stats, weights, "corr")
    cond_mean, cond_sem = combine_mean(stats, weights, "cond")
    conditioned_corr_mean, conditioned_corr_sem = combine_ratio(stats, weights, "corr_occ")
    sector_s2_mean, sector_s2_sem = combine_ratio(stats, weights, "sector")
    event_probability, event_probability_sem = combine_mean(stats, weights, "events")

    if initial == "neel":
        expected_initial_s2 = n_sites / 2.0
    elif initial == "singlet":
        expected_initial_s2 = 0.0
    else:
        expected_initial_s2 = (n_sites / 2.0) * (n_sites / 2.0 + 1.0)
    s2_drift = float(np.max(np.abs(s2_mean - expected_initial_s2)))
    allowed_drift = np.maximum(5.0 * s2_sem, 2e-2)
    spin_invariant_pass = bool(np.all(np.abs(s2_mean - expected_initial_s2) <= allowed_drift))

    dicke_dark_checks = None
    if initial == "dicke":
        observed_loss_trajectory_samples = int(np.sum(event_counts[1:, :]))
        max_particle_drift = float(np.max(np.abs(particle_mean - float(n_sites))))
        max_corr_drift = float(np.max(np.abs(corr_mean - 0.25))) if corr_mean.size else 0.0
        max_condition_drift = float(np.max(np.abs(cond_mean - 1.0))) if cond_mean.size else 0.0
        dicke_dark_checks = {
            "loss_event_samples_over_all_times": observed_loss_trajectory_samples,
            "max_particle_number_drift": max_particle_drift,
            "max_S2_drift": s2_drift,
            "max_pair_spin_correlation_drift_from_1_over_4": max_corr_drift,
            "max_pair_occupancy_probability_drift_from_1": max_condition_drift,
        }
        if observed_loss_trajectory_samples != 0:
            raise RuntimeError(
                "Dicke dark-state validation failed: at least one stochastic loss event was sampled. "
                f"Diagnostics: {dicke_dark_checks}"
            )
        if max_particle_drift > 2e-8 or s2_drift > 2e-7 or max_corr_drift > 2e-7 or max_condition_drift > 2e-7:
            raise RuntimeError(
                "Dicke dark-state observables drifted beyond tolerance. "
                f"Diagnostics: {dicke_dark_checks}"
            )

    elapsed = time.perf_counter() - wall_start
    summary_file = run_dir / "trajectory_summary.npz"
    np.savez_compressed(
        summary_file,
        times=times,
        pairs=np.asarray(pairs, dtype=np.int16),
        particle_number_mean=particle_mean,
        particle_number_sem=particle_sem,
        particle_fraction_mean=particle_mean / float(n_sites),
        particle_fraction_sem=particle_sem / float(n_sites),
        S2_total_mean=s2_mean,
        S2_total_sem=s2_sem,
        spin_correlation_mean=corr_mean,
        spin_correlation_sem=corr_sem,
        conditioning_probability_mean=cond_mean,
        conditioning_probability_sem=cond_sem,
        conditioned_spin_correlation_mean=conditioned_corr_mean,
        conditioned_spin_correlation_sem=conditioned_corr_sem,
        loss_event_probability=event_probability,
        loss_event_probability_sem=event_probability_sem,
        sector_S2_mean=sector_s2_mean,
        sector_S2_sem=sector_s2_sem,
        sector_sample_count=sector_counts,
        loss_event_sample_count=event_counts,
        loss_on_per_step=schedule["step_on"],
    )

    spin_checks = {
        "local_hamiltonian_and_jump_spin_scalar_check": core.validate_spin_symmetry(t_hop, U, gamma),
        "initial_state_S2_tests": core.validate_initial_s2(),
        "expected_unconditioned_S2": float(expected_initial_s2),
        "max_abs_full_ensemble_S2_drift": s2_drift,
        "full_ensemble_S2_invariant_within_5SEM_or_0p02": spin_invariant_pass,
        "dicke_dark_state_checks": dicke_dark_checks,
        "max_MPO_vs_pair_sum_S2_error_during_trajectories": float(max_s2_error),
        "max_particle_number_vs_event_count_mismatch": float(max_number_error),
        "max_suppressed_norm_loss_after_maximum_events": float(max_postlimit_norm_loss),
        "max_norm_error_during_loss_free_steps": float(max_off_norm_error),
        "max_per_trajectory_S2_deviation_from_sector_value": (
            float(max_sector_s2_dev) if strata is not None else None),
    }
    metadata = {
        "format": "compact MPS pair-loss trajectory observables",
        "format_version": 3,
        "N": int(n_sites),
        "D": int(max_bond),
        "N_traj": int(n_traj),
        "N_traj_requested": int(n_traj_requested),
        "sampling": ("stratified by total spin S (exact weights, trajectories allocated "
                     "proportionally, at least min_per_stratum each)" if strata is not None
                     else "plain Monte Carlo"),
        "spin_strata": None if strata is None else [
            {"S": S, "weight": w, "n_traj": int(n)} for (S, w, _), n in zip(strata, alloc)],
        "initial": initial,
        "t_hop": float(t_hop),
        "U": float(U),
        "gamma": float(gamma),
        "tmax": float(tmax),
        "dt_requested": float(dt),
        "dt_actual": float(dt_actual),
        "n_time_steps": int(n_steps),
        "measure_every": int(measure_every),
        "record_dt": float(dt_actual * measure_every),
        "svd_cutoff": float(svd_cutoff),
        "seed": int(seed),
        "workers": int(workers),
        "boundary_conditions": "periodic" if boundary == "pbc" else "open",
        "boundary": boundary,
        "bonds": [list(b) for b in core.bond_list(n_sites, boundary)],
        "ring_bond_method": ("fermionic swap gates (exact Jordan-Wigner reordering)"
                             if boundary == "pbc" and n_sites > 2 else None),
        "trotter_scheme": "2nd order: exp(-iA dt/2) exp(-iB dt) exp(-iA dt/2); "
                          "A = even bonds + all on-site terms, B = odd bonds + ring bond",
        **loss_metadata(schedule, gamma),
        "local_basis": ["empty", "up", "down", "up_down"],
        "interaction": "U*(n_up-1/2)*(n_down-1/2)",
        "jump_operator": "sqrt(2*gamma)*c_down*c_up",
        "jump_probability_method": "1 - squared_norm(exp(-i H_eff dt) psi)",
        "jump_site_method": "midpoint 2*gamma*<n_up n_down> rates",
        "MPS_snapshots_saved": False,
        "summary_file": summary_file.name,
        "selected_pairs": [list(p) for p in pairs],
        "mean_discarded_weight_per_split": float(total_discarded_sum / max(total_discarded_count, 1)),
        "max_discarded_weight": float(global_max_discarded),
        "number_of_svd_splits": int(total_discarded_count),
        "simulation_wall_time_s": float(elapsed),
        "spin_symmetry_checks": spin_checks,
    }
    with (run_dir / "simulation_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    with (run_dir / "spin_symmetry_diagnostics.json").open("w", encoding="utf-8") as stream:
        json.dump(spin_checks, stream, indent=2)

    print(f"Saved compact trajectory observables: {summary_file}", flush=True)
    print(f"Maximum S2 MPO/pair-sum discrepancy: {max_s2_error:.3e}", flush=True)
    print(f"Maximum |N_particles - (N-2*n_loss)|: {max_number_error:.3e}", flush=True)
    print(f"Maximum discarded weight per SVD: {global_max_discarded:.3e}", flush=True)
    print(
        f"Full-ensemble S2 maximum drift={s2_drift:.4g}; "
        f"5SEM/0.02 test={'PASS' if spin_invariant_pass else 'WARNING'}",
        flush=True,
    )
    print(f"Finished stochastic trajectories in {elapsed/3600:.3f} hours.", flush=True)
    return summary_file


def add_common_arguments(parser):
    parser.add_argument("--N", type=int, required=True, choices=(2, 4, 6, 8))
    parser.add_argument("--D", type=int, default=None,
                        help="Bond dimension (default: 16, 16, 64, 128 for N=2, 4, 6, 8; ring needs ~D^2 of the open chain).")
    parser.add_argument("--dt", type=float, default=0.01,
                        help="Trotter step (default 0.01; see README: ring dark states need a small dt).")
    parser.add_argument("--measure-every", type=int, default=5,
                        help="Record observables every this many steps (default 5 -> every 0.05).")
    parser.add_argument("--tmax", type=float, default=120.0)
    parser.add_argument("--t-hop", type=float, default=1.0)
    parser.add_argument("--U", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=10.0)
    parser.add_argument("--initial", choices=("neel", "singlet", "dicke"), required=True)
    parser.add_argument("--boundary", choices=core.BOUNDARIES, default="pbc",
                        help="pbc (ring, default) or obc (open chain).")
    parser.add_argument("--loss-profile", choices=core.LOSS_PROFILES, default="constant",
                        help="constant: loss on at all times (default); pulse: square loss pulse.")
    parser.add_argument("--pulse-start", type=float, default=0.0,
                        help="Start time of the square loss pulse (snapped to the time grid).")
    parser.add_argument("--pulse-duration", type=float, default=None,
                        help="Length of a single square loss pulse.")
    parser.add_argument("--pulses", type=str, default=None,
                        help="Several square pulses, e.g. '0-5,10-15' (implies --loss-profile pulse).")
    parser.add_argument("--svd-cutoff", type=float, default=1e-12)
    parser.add_argument("--pairs", type=str, default="default",
                        help='Semicolon-separated site pairs, e.g. "0,1;0,2", or "default".')
    parser.add_argument("--check-every", type=int, default=20,
                        help="Cross-check MPO S2 against the full pair sum every this many records.")


def parse_args():
    parser = argparse.ArgumentParser(description="Parallel MPS pair-loss trajectories (compact outputs).")
    add_common_arguments(parser)
    parser.add_argument("--N-traj", type=int, default=1000)
    parser.add_argument("--spin-strata", choices=("auto", "off"), default="auto",
                        help="auto: split the initial state into total-spin sectors and sample them "
                             "with their exact weights (removes the sector-sampling noise); off: plain MC.")
    parser.add_argument("--min-per-stratum", type=int, default=25)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output-root", type=str, default="results")
    parser.add_argument("--run-dir", type=str, default=None)
    args = parser.parse_args()
    if args.loss_profile == "pulse" and args.pulse_duration is None and not args.pulses:
        parser.error("--loss-profile pulse needs --pulse-duration or --pulses")
    return args


def main():
    args = parse_args()
    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    D = args.D if args.D is not None else core.default_bond_dimension(args.N)
    pairs = parse_pairs(args.pairs, args.N)
    loss = loss_settings_from_args(args)
    label = run_label(args.initial, args.N, D, args.tmax, args.dt, args.N_traj, args.seed,
                      args.boundary, loss)
    run_dir = make_run_directory(args.run_dir, args.output_root, label)
    # Validate local symmetries and both S2 contractions before consuming CPU hours.
    core.validate_spin_symmetry(args.t_hop, args.U, args.gamma)
    core.validate_initial_s2()
    run_simulation(
        n_sites=args.N, max_bond=D, n_traj=args.N_traj, dt=args.dt,
        tmax=args.tmax, t_hop=args.t_hop, U=args.U, gamma=args.gamma,
        initial=args.initial, svd_cutoff=args.svd_cutoff, seed=args.seed,
        workers=workers, pairs=pairs, check_every=args.check_every, run_dir=run_dir,
        boundary=args.boundary, loss=loss, measure_every=args.measure_every,
        spin_strata=args.spin_strata, min_per_stratum=args.min_per_stratum,
    )


if __name__ == "__main__":
    main()
