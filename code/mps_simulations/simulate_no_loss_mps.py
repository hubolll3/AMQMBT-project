#!/usr/bin/env python3
"""Deterministic normalized no-jump MPS evolution, with cumulative survival norm.

This is intentionally a separate calculation from the stochastic trajectories.
It propagates H_eff without applying jumps, normalizes the conditional state
at every step, and stores the cumulative squared norm as P(no jump up to t).
The no-loss probability is therefore not inferred from the finite N_traj sample.
With ``--loss-profile pulse`` the evolution is unitary (gamma=0) outside the
pulse, so P(no jump) stays constant there.

Example:
python -u simulate_no_loss_mps.py --N 8 --D 48 --initial neel \
    --dt 0.05 --tmax 120 --run-dir results/neel_N8
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import pair_loss_mps_core as core
from simulate_pair_loss_mps import (parse_pairs, _measure, add_common_arguments,
                                    loss_settings_from_args, loss_metadata, time_grid)


def run_no_loss(*, n_sites: int, max_bond: int, dt: float, tmax: float,
                t_hop: float, U: float, gamma: float, initial: str,
                svd_cutoff: float, pairs, check_every: int, run_dir: Path,
                boundary: str = "pbc", loss: dict | None = None, measure_every: int = 1):
    loss = loss or {"profile": "constant", "pulse_start": 0.0, "pulse_duration": None}
    if initial not in ("neel", "singlet", "dicke"):
        raise ValueError("Initial state must be 'neel', 'singlet', or 'dicke'.")
    if n_sites < 2 or (initial in ("singlet", "dicke") and n_sites % 2):
        raise ValueError("Invalid N for requested initial state.")
    if min(max_bond, check_every, measure_every) < 1 or min(dt, tmax) <= 0:
        raise ValueError("D, dt, tmax, check_every and measure_every must be positive.")

    n_steps, dt_actual, times = time_grid(tmax, dt, measure_every)
    n_records = n_steps // measure_every
    schedule = core.build_loss_schedule(tmax, n_steps, loss["profile"],
                                        loss["pulse_start"], loss["pulse_duration"],
                                        windows=loss.get("windows"))
    gates_on = core.make_gate_set(t_hop, U, gamma, dt_actual, n_sites, boundary)
    gates_off = core.make_gate_set(t_hop, U, 0.0, dt_actual, n_sites, boundary)

    state = core.initial_mps(n_sites, initial)
    n_pairs = len(pairs)
    particle_number = np.empty(n_records + 1, dtype=np.float64)
    s2 = np.empty(n_records + 1, dtype=np.float64)
    corr = np.empty((n_records + 1, n_pairs), dtype=np.float64)
    cond = np.empty((n_records + 1, n_pairs), dtype=np.float64)
    no_loss_probability = np.ones(n_records + 1, dtype=np.float64)
    log_no_loss_probability = np.zeros(n_records + 1, dtype=np.float64)
    # Product of the per-step norm factors over each recording interval.
    step_norm_probability = np.ones(n_records + 1, dtype=np.float64)

    max_s2_error = 0.0
    max_particle_number_error = 0.0
    discarded_sum = 0.0
    discarded_count = 0
    max_discarded = 0.0
    log_probability = 0.0
    max_off_norm_error = 0.0

    def record(index):
        nonlocal max_s2_error, max_particle_number_error
        check = index == 0 or index == n_records or index % check_every == 0
        pn, s2_value, corr_value, cond_value, error = _measure(
            state, pairs, check_pair_sum=check
        )
        if check:
            core.validate_charge_conservation(state)
        particle_number[index] = pn
        s2[index] = s2_value
        corr[index] = corr_value
        cond[index] = cond_value
        max_s2_error = max(max_s2_error, error)
        max_particle_number_error = max(max_particle_number_error, abs(pn - n_sites))

    record(0)
    started = time.perf_counter()
    progress_every = max(1, n_steps // 20)
    interval_log = 0.0
    print(
        f"Deterministic no-jump MPS run: initial={initial}, N={n_sites}, boundary={boundary}, "
        f"D={max_bond}, tmax={tmax:g}, dt={dt_actual:g}", flush=True
    )
    print(f"Loss: {loss_metadata(schedule, gamma)['loss_description']}", flush=True)
    print("No stochastic jump events are sampled in this calculation.", flush=True)

    for step in range(n_steps):
        loss_on = bool(schedule["step_on"][step])
        discarded = core.tebd_step(
            state, gates_on if loss_on else gates_off, max_bond, svd_cutoff,
            context=f"deterministic no-jump step={step}, t={step * dt_actual:.8g}",
        )
        if discarded:
            discarded_sum += float(np.sum(discarded))
            discarded_count += len(discarded)
            max_discarded = max(max_discarded, float(np.max(discarded)))

        q = core.norm2(state)
        if not np.isfinite(q) or q < 0.0:
            raise FloatingPointError(f"Invalid no-jump norm factor at step {step}: {q}")
        if q > 1.0 + 2e-8:
            raise FloatingPointError(
                f"No-jump norm increased at step {step}: q={q:.12g}; "
                "check the non-Hermitian gates and SVD normalization."
            )
        if not loss_on:
            max_off_norm_error = max(max_off_norm_error, abs(1.0 - q))
            q = 1.0
        q = min(q, 1.0)
        if q == 0.0:
            log_probability = -np.inf
            interval_log = -np.inf
        elif np.isfinite(log_probability):
            log_probability += float(np.log(q))
            interval_log += float(np.log(q))

        core.normalize(state)
        if (step + 1) % measure_every == 0:
            r = (step + 1) // measure_every
            step_norm_probability[r] = float(np.exp(interval_log)) if np.isfinite(interval_log) else 0.0
            interval_log = 0.0
            log_no_loss_probability[r] = log_probability
            no_loss_probability[r] = float(np.exp(log_probability)) if np.isfinite(log_probability) else 0.0
            record(r)

        if (step + 1) % progress_every == 0 or step + 1 == n_steps:
            elapsed = time.perf_counter() - started
            print(
                f"  no-jump {step + 1}/{n_steps} steps; t={(step + 1) * dt_actual:g}; "
                f"elapsed={elapsed/60:.1f} min; P_NL={np.exp(log_probability):.5e}",
                flush=True,
            )

    output = run_dir / "no_loss_summary.npz"
    np.savez_compressed(
        output,
        times=times,
        pairs=np.asarray(pairs, dtype=np.int16),
        particle_number=particle_number,
        S2_total=s2,
        spin_correlation=corr,
        conditioning_probability=cond,
        no_loss_probability=no_loss_probability,
        log_no_loss_probability=log_no_loss_probability,
        step_no_loss_probability=step_norm_probability,
        loss_on_per_step=schedule["step_on"],
    )
    metadata = {
        "format": "normalized deterministic no-jump MPS observables",
        "format_version": 3,
        "N": int(n_sites),
        "D": int(max_bond),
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
        "boundary_conditions": "periodic" if boundary == "pbc" else "open",
        "boundary": boundary,
        **loss_metadata(schedule, gamma),
        "evolution": "normalized conditional state under H_eff; no jumps applied",
        "no_loss_probability_definition": "cumulative product of squared norms before normalization",
        "no_loss_probability_final": float(no_loss_probability[-1]),
        "max_S2_MPO_vs_pair_sum_error": float(max_s2_error),
        "max_particle_number_deviation_from_N": float(max_particle_number_error),
        "max_norm_error_during_loss_free_steps": float(max_off_norm_error),
        "mean_discarded_weight_per_split": float(discarded_sum / max(discarded_count, 1)),
        "max_discarded_weight": float(max_discarded),
        "summary_file": output.name,
    }
    with (run_dir / "no_loss_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(f"Saved no-loss data: {output}", flush=True)
    print(f"Final deterministic no-loss probability: {no_loss_probability[-1]:.8g}", flush=True)
    print(f"Maximum MPO/pair-sum S2 discrepancy: {max_s2_error:.3e}", flush=True)
    print(f"Maximum no-loss particle-number deviation: {max_particle_number_error:.3e}", flush=True)
    return output


def parse_args():
    parser = argparse.ArgumentParser(description="Separate deterministic no-jump MPS evolution.")
    add_common_arguments(parser)
    parser.add_argument("--run-dir", type=str, required=True)
    args = parser.parse_args()
    if args.loss_profile == "pulse" and args.pulse_duration is None and not args.pulses:
        parser.error("--loss-profile pulse needs --pulse-duration or --pulses")
    return args


def main():
    args = parse_args()
    D = args.D if args.D is not None else core.default_bond_dimension(args.N)
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    pairs = parse_pairs(args.pairs, args.N)
    core.validate_spin_symmetry(args.t_hop, args.U, args.gamma)
    core.validate_initial_s2()
    run_no_loss(
        n_sites=args.N, max_bond=D, dt=args.dt, tmax=args.tmax,
        t_hop=args.t_hop, U=args.U, gamma=args.gamma, initial=args.initial,
        svd_cutoff=args.svd_cutoff, pairs=pairs, check_every=args.check_every,
        run_dir=run_dir, boundary=args.boundary, loss=loss_settings_from_args(args),
        measure_every=args.measure_every,
    )


if __name__ == "__main__":
    main()
