#!/usr/bin/env python3
"""Analyse compact stochastic/no-loss summaries and write PDF figures only.

No MPS snapshots, matrices, per-trajectory event plots, or heatmaps are read or
produced. All figure data needed for later reconstruction is saved in
<run-dir>/plot_data/plot_data.npz.

If the run used a square loss pulse (``--loss-profile pulse``), every
time-axis figure shades the pulse window, the bar chart states it, the
exponential fits are restricted to the pulse window (time measured from the
pulse start), and the constant-loss long-time limits are drawn in grey as a
reference only: with a finite pulse they are not the long-time limits.  The
total-spin conservation line is exact for either profile.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import exact_long_time_limits as exact_limits


def theory_predictions(initial: str, n_sites: int):
    max_events = n_sites // 2
    event_prob = np.zeros(max_events + 1, dtype=float)
    sector_s2 = np.zeros(max_events + 1, dtype=float)
    if initial == "singlet":
        event_prob[max_events] = 1.0
        particle_fraction = 0.0
        no_loss_probability = 0.0
        full_ensemble_s2 = 0.0
        no_loss_s2 = 0.0
        sector_s2[:] = 0.0
    elif initial == "dicke":
        # Fully symmetric S=N/2, M=0 state is an exact dark state.
        event_prob[0] = 1.0
        particle_fraction = 1.0
        no_loss_probability = 1.0
        full_ensemble_s2 = (n_sites / 2.0) * (n_sites / 2.0 + 1.0)
        no_loss_s2 = full_ensemble_s2
        sector_s2[0] = full_ensemble_s2
    elif initial == "neel":
        denominator = math.comb(n_sites, n_sites // 2)
        for spin in range(n_sites // 2 + 1):
            multiplicity = (
                math.comb(n_sites, n_sites // 2 - spin)
                - (math.comb(n_sites, n_sites // 2 - spin - 1)
                   if (n_sites // 2 - spin - 1) >= 0 else 0)
            )
            probability = multiplicity / denominator
            n_events = n_sites // 2 - spin
            event_prob[n_events] = probability
            n_final = n_sites - 2 * n_events
            sector_s2[n_events] = (n_final / 2.0) * (n_final / 2.0 + 1.0)
        mean_particles = float(np.dot(event_prob, n_sites - 2 * np.arange(max_events + 1)))
        particle_fraction = mean_particles / n_sites
        no_loss_probability = float(event_prob[0])
        full_ensemble_s2 = n_sites / 2.0
        no_loss_s2 = (n_sites / 2.0) * (n_sites / 2.0 + 1.0)
    else:
        raise ValueError(f"Unknown initial state {initial!r}")
    return {
        "event_probability": event_prob,
        "particle_fraction": float(particle_fraction),
        "no_loss_probability": float(no_loss_probability),
        "full_ensemble_S2": float(full_ensemble_s2),
        "no_loss_S2": float(no_loss_s2),
        "sector_S2_by_event_count": sector_s2,
        "conditioned_spin_correlation": (0.25 if initial in ("neel", "dicke") else None),
    }


def predictions_for_run(metadata, pairs, cache_dir: Path, mode: str = "auto"):
    """Long-time limits for this run.

    Open chain (and N=2, where the ring is a single bond): the analytic
    SU(2)/dark-state formulas.  Ring with N>2: exact Lindblad asymptotics from
    exact_long_time_limits.py, because the ring has extra S=0 two-particle dark
    states and the analytic formulas do not apply.
    """
    n_sites = int(metadata["N"])
    initial = str(metadata["initial"])
    boundary = str(metadata.get("boundary", "obc" if metadata.get("boundary_conditions") == "open" else "pbc"))
    if mode == "auto" and boundary == "pbc" and n_sites > 2:
        # No long-time limits are drawn for the ring (its extra dark states make
        # them dynamics dependent); use --theory exact to show the exact values.
        analytic = theory_predictions(initial, n_sites)
        nan_events = np.full(n_sites // 2 + 1, np.nan)
        return {
            "event_probability": nan_events, "particle_fraction": np.nan, "no_loss_probability": np.nan,
            "full_ensemble_S2": analytic["full_ensemble_S2"],    # exact symmetry, not a long-time limit
            "no_loss_S2": None, "sector_S2_by_event_count": nan_events.copy(),
            "conditioned_spin_correlation": None,
            "conditioned_spin_correlation_by_pair": None,
            "no_loss_conditioned_spin_correlation_by_pair": None,
            "label": None, "has_limits": False,
            "source": "none (ring): long-time limits not drawn; S2 line is the exact SU(2) conservation law",
        }
    use_exact = mode == "exact"
    if use_exact:
        pred = exact_limits.cached_long_time_limits(
            cache_dir / "exact_long_time_limits.json", initial, n_sites, boundary,
            float(metadata["t_hop"]), float(metadata["U"]), float(metadata["gamma"]), pairs)
        pred = dict(pred)
        pred["label"] = "Exact long-time limit"
        pred["has_limits"] = True
        pred["source"] = "exact_long_time_limits.py (sector-resolved Lindblad asymptotics)"
        pred["conditioned_spin_correlation"] = None
        return pred
    pred = theory_predictions(initial, n_sites)
    quarter = pred["conditioned_spin_correlation"]
    pred["conditioned_spin_correlation_by_pair"] = None if quarter is None else [quarter] * len(pairs)
    pred["no_loss_conditioned_spin_correlation_by_pair"] = (
        None if initial == "singlet" else [0.25] * len(pairs))
    pred["label"] = "Predicted long-time limit"
    pred["has_limits"] = True
    pred["source"] = "analytic SU(2) dark-state prediction (max-spin dark states only)"
    return pred


def fit_exp_offset(times, values):
    """Fit A exp(-t/tau)+C; return None when the data cannot constrain a fit."""
    t = np.asarray(times, dtype=float)
    y = np.asarray(values, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    t, y = t[valid], y[valid]
    if t.size < 6 or np.ptp(t) <= 0.0 or np.ptp(y) < 1e-7:
        return None

    def model(x, amplitude, tau, offset):
        return amplitude * np.exp(-x / tau) + offset

    tail = y[-max(3, y.size // 10):]
    offset0 = float(np.clip(np.median(tail), 0.0, 1.0))
    amp0 = float(np.clip(y[0] - offset0, 1e-5, 1.0))
    tau0 = float(max((t[-1] - t[0]) / 5.0, (t[1] - t[0]) * 2.0))
    try:
        params, _ = curve_fit(
            model, t, y,
            p0=(amp0, tau0, offset0),
            bounds=((0.0, max(np.diff(t).min() / 10.0, 1e-8), 0.0),
                    (1.0, max(20.0 * (t[-1] - t[0]), 1.0), 1.0)),
            maxfev=50000,
        )
        fitted = model(t, *params)
        rmse = float(np.sqrt(np.mean((y - fitted) ** 2)))
        return {
            "A": float(params[0]),
            "tau": float(params[1]),
            "C": float(params[2]),
            "rmse": rmse,
        }
    except (RuntimeError, ValueError, FloatingPointError):
        return None


# ---------------------------------------------------------------------------
# Loss-pulse helpers
# ---------------------------------------------------------------------------
def pulse_window(metadata):
    """List of (t_on, t_off) loss windows for a pulsed run, None for constant loss."""
    if metadata.get("loss_profile", "constant") != "pulse":
        return None
    windows = metadata.get("pulse_windows") or [[metadata["pulse_start"], metadata["pulse_end"]]]
    return [(float(a), float(b)) for a, b in windows]


def pulse_text(pulse):
    return ", ".join(f"[{a:g},{b:g}]" for a, b in pulse)


def mark_pulse(ax, pulse):
    if pulse is None:
        return
    for k, (a, b) in enumerate(pulse):
        ax.axvspan(a, b, color="tab:red", alpha=0.09, lw=0, zorder=0,
                   label=(("Loss pulse " if len(pulse) == 1 else "Loss pulses ") + f"$t\\in${pulse_text(pulse)}")
                   if k == 0 else None)
        for edge in (a, b):
            ax.axvline(edge, color="tab:red", lw=0.8, alpha=0.6, zorder=0)


def ref_style(pulse, strong=True):
    if pulse is None:
        return {"color": "black", "ls": "--", "lw": 1.5 if strong else 1.0}
    return {"color": "0.55", "ls": "--", "lw": 1.1 if strong else 0.8}


def limit_label(value, pulse, name="Predicted long-time limit"):
    if value is None or not np.isfinite(value):
        return None
    if pulse is None:
        return f"{name} = {value:.6g}"
    return f"Constant-loss $t\\to\\infty$ limit (reference) = {value:.6g}"


def fit_on_window(times, values, pulse):
    """Exponential fit on the whole run, or on the pulse window for a pulse."""
    if pulse is None:
        return fit_exp_offset(times, values), np.ones(times.shape, dtype=bool), 0.0
    a, b = pulse[0]
    mask = (times >= a - 1e-12) & (times <= b + 1e-12)
    fit = fit_exp_offset(times[mask] - a, np.asarray(values)[mask])
    if fit:
        fit["t0"] = float(a)
        fit["fit_window"] = [float(a), float(b)]
        fit["model"] = "A*exp(-(t-t0)/tau)+C on the (first) pulse window"
    return fit, mask, a


def fit_curve(fit, times, t0):
    return fit["A"] * np.exp(-(times - t0) / fit["tau"]) + fit["C"]


def fit_model_label(pulse):
    return "Fit $A e^{-t/\\tau}+C$" if pulse is None else "Fit $A e^{-(t-t_{on})/\\tau}+C$ (first pulse window)"


def sem_fill(ax, times, mean, sem, label=None, alpha=0.16):
    mean = np.asarray(mean, dtype=float)
    sem = np.asarray(sem, dtype=float)
    ax.plot(times, mean, lw=1.9, label=label)
    if np.any(np.isfinite(sem)):
        ax.fill_between(times, mean - sem, mean + sem, alpha=alpha)


def save_figure(fig, out_path: Path):
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def fit_label(name, fit):
    if fit is None:
        return f"{name}: fit unavailable"
    return f"{name}: A={fit['A']:.3g}, tau={fit['tau']:.3g}, C={fit['C']:.3g}"


def _clean(obj):
    """Replace NaN/inf by None so the JSON output stays standard."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def draw_pair_limits(ax, values, pulse, label_name):
    """Per-pair long-time limits of the conditioned correlation (one line if all equal)."""
    if values is None:
        return False
    finite = [v for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return False
    if np.ptp(finite) < 1e-9:
        ax.axhline(finite[0], **ref_style(pulse),
                   label=(f"{label_name} = {finite[0]:.4g}" if pulse is None
                          else f"Constant-loss $t\\to\\infty$ limit (reference) = {finite[0]:.4g}"))
        return True
    lines = [ln for ln in ax.get_lines() if not ln.get_label().startswith("_")]
    for k, v in enumerate(values):
        if v is None or not np.isfinite(v):
            continue
        color = lines[k].get_color() if k < len(lines) else "black"
        ax.axhline(v, color=color, ls="--", lw=1.1, alpha=0.8 if pulse is None else 0.4)
    ax.plot([], [], color="0.3", ls="--",
            label=(f"{label_name} (per pair, dashed)" if pulse is None
                   else "Constant-loss $t\\to\\infty$ limits (reference, dashed)"))
    return True


def analyse(run_dir: Path, theory_mode: str = "auto"):
    run_dir = run_dir.resolve()
    trajectory_file = run_dir / "trajectory_summary.npz"
    metadata_file = run_dir / "simulation_metadata.json"
    if not trajectory_file.is_file() or not metadata_file.is_file():
        raise FileNotFoundError(
            f"Missing {trajectory_file.name} or {metadata_file.name} in {run_dir}. "
            "Run simulate_pair_loss_mps.py first."
        )
    metadata = load_json(metadata_file)
    with np.load(trajectory_file, allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}

    n_sites = int(metadata["N"])
    initial = str(metadata["initial"])
    n_traj = int(metadata["N_traj"])
    boundary = str(metadata.get("boundary", "obc" if metadata.get("boundary_conditions") == "open" else "pbc"))
    pulse = pulse_window(metadata)
    tag = f"{initial}, N={n_sites} ({boundary.upper()})"
    times = np.asarray(data["times"], dtype=float)
    pairs = [tuple(map(int, p)) for p in data["pairs"]]
    plot_dir = run_dir / "plots"
    plot_data_dir = run_dir / "plot_data"
    plot_dir.mkdir(exist_ok=True)
    plot_data_dir.mkdir(exist_ok=True)
    prediction = predictions_for_run(metadata, pairs, plot_data_dir, theory_mode)
    lname = prediction["label"]
    print(f"Long-time limits: {prediction['source']}", flush=True)
    if pulse is not None:
        tag += ", pulses " + pulse_text(pulse)

    no_loss_file = run_dir / "no_loss_summary.npz"
    no_loss_metadata_file = run_dir / "no_loss_metadata.json"
    no_loss = None
    if no_loss_file.is_file():
        with np.load(no_loss_file, allow_pickle=False) as z:
            no_loss = {key: z[key] for key in z.files}
        if len(no_loss["times"]) != len(times) or not np.allclose(no_loss["times"], times):
            raise ValueError("Stochastic and deterministic no-loss time grids do not match.")
        if no_loss_metadata_file.is_file():
            nl_meta = load_json(no_loss_metadata_file)
            for key in ("boundary", "loss_profile", "pulse_start", "pulse_end", "gamma", "U", "D"):
                if key in nl_meta and key in metadata and nl_meta[key] != metadata[key]:
                    print(f"[warning] no-loss run differs from the trajectory run in {key}: "
                          f"{nl_meta[key]!r} vs {metadata[key]!r}")
    else:
        print("[warning] no_loss_summary.npz not found; deterministic no-loss plots will be omitted.")

    fits = {"particle_survival": None, "no_loss_probability": None, "conditioning_probabilities": {}}
    generated = []
    box = {"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "0.7"}

    particle = np.asarray(data["particle_fraction_mean"], dtype=float)
    particle_sem = np.asarray(data["particle_fraction_sem"], dtype=float)
    no_loss_mc = np.asarray(data["loss_event_probability"][0], dtype=float)
    no_loss_mc_sem = np.asarray(data["loss_event_probability_sem"][0], dtype=float)

    # 1. Remaining particle fraction, including exact predicted asymptote.
    fig, ax = plt.subplots(figsize=(8.7, 5.6))
    mark_pulse(ax, pulse)
    sem_fill(ax, times, particle, particle_sem, "MPS trajectory ensemble")
    if prediction["has_limits"]:
        ax.axhline(prediction["particle_fraction"], **ref_style(pulse),
                   label=limit_label(prediction["particle_fraction"], pulse, lname))
    particle_fit, mask, t0 = fit_on_window(times, particle, pulse)
    fits["particle_survival"] = particle_fit
    if particle_fit:
        ax.plot(times[mask], fit_curve(particle_fit, times[mask], t0), ls=":", lw=2.0,
                label=fit_model_label(pulse))
        fit_text = fit_label("Fit", particle_fit)
    else:
        fit_text = "Fit unavailable"
    ax.text(0.98, 0.97, fit_text, transform=ax.transAxes, ha="right", va="top", fontsize=8, bbox=box)
    ax.set(xlabel="Time", ylabel="Remaining particle fraction", title=f"Particle survival: {tag}")
    ax.set_ylim(bottom=0, top=1.04)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(fig, plot_dir / "particle_survival.pdf")
    generated.append("particle_survival.pdf")

    # 2. No-loss probability: deterministic norm probability is the primary
    # estimate; the fraction of no-jump stochastic trajectories is a check.
    fig, ax = plt.subplots(figsize=(8.7, 5.6))
    mark_pulse(ax, pulse)
    ax.plot(times, no_loss_mc, lw=1.3, alpha=0.75, label="Trajectory fraction with zero jumps")
    ax.fill_between(times, no_loss_mc - no_loss_mc_sem, no_loss_mc + no_loss_mc_sem, alpha=0.16)
    if no_loss is not None:
        deterministic = np.asarray(no_loss["no_loss_probability"], dtype=float)
        ax.plot(times, deterministic, lw=2.0, label="Separate deterministic no-jump norm")
        no_loss_fit, mask, t0 = fit_on_window(times, deterministic, pulse)
        fits["no_loss_probability"] = no_loss_fit
        if no_loss_fit:
            ax.plot(times[mask], fit_curve(no_loss_fit, times[mask], t0), ls=":", lw=2.0,
                    label=fit_model_label(pulse))
            fit_text = fit_label("Fit", no_loss_fit)
        else:
            fit_text = "Fit unavailable"
    else:
        fit_text = "Deterministic no-loss run unavailable"
    if prediction["has_limits"]:
        ax.axhline(prediction["no_loss_probability"], **ref_style(pulse),
                   label=limit_label(prediction["no_loss_probability"], pulse, lname))
    ax.text(0.98, 0.97, fit_text, transform=ax.transAxes, ha="right", va="top", fontsize=8, bbox=box)
    ax.set(xlabel="Time", ylabel="$P$(no pair-loss jumps up to $t$)", title=f"No-loss probability: {tag}")
    ax.set_ylim(bottom=0, top=1.04)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(fig, plot_dir / "no_loss_probability.pdf")
    generated.append("no_loss_probability.pdf")

    # 3. Probability of every cumulative pair-loss count as a function of time.
    event_probability = np.asarray(data["loss_event_probability"], dtype=float)
    event_sem = np.asarray(data["loss_event_probability_sem"], dtype=float)
    max_events = n_sites // 2
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    mark_pulse(ax, pulse)
    limit_word = "limit" if pulse is None else "const.-loss limit"
    for n_events in range(max_events + 1):
        label = f"n={n_events} losses (Nf={n_sites - 2*n_events})"
        if prediction["has_limits"]:
            label += f", {limit_word}={prediction['event_probability'][n_events]:.4g}"
        sem_fill(ax, times, event_probability[n_events], event_sem[n_events], label, alpha=0.10)
        color = ax.get_lines()[-1].get_color()
        if prediction["has_limits"]:
            ax.axhline(prediction["event_probability"][n_events], color=color, lw=1.0, ls="--",
                       alpha=0.65 if pulse is None else 0.35)
    ax.set(xlabel="Time", ylabel="Probability",
           title=f"Cumulative pair-loss event distribution: {tag}")
    ax.set_ylim(bottom=0, top=1.04)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, plot_dir / "loss_event_probabilities_vs_time.pdf")
    generated.append("loss_event_probabilities_vs_time.pdf")

    # 4. Final event distribution as a bar chart (no heatmap/matrix).
    fig, ax = plt.subplots(figsize=(8.7, 5.5))
    xx = np.arange(max_events + 1)
    width = 0.38
    ax.bar(xx - width / 2, event_probability[:, -1], width, label="MPS at $t_{max}$")
    if prediction["has_limits"]:
        ax.bar(xx + width / 2, prediction["event_probability"], width,
               label=(("Exact asymptotic" if lname.startswith("Exact") else "Predicted asymptotic")
                      if pulse is None else "Constant-loss asymptotic (reference)"),
               color=None if pulse is None else "0.7")
    ax.set_xticks(xx, [f"{n}\n(Nf={n_sites-2*n})" for n in range(max_events + 1)])
    ax.set(xlabel="Cumulative pair-loss events", ylabel="Probability",
           title=f"Final loss-sector probabilities: {tag}")
    if pulse is not None:
        ax.text(0.02, 0.97, f"Loss pulse(s): $t\\in${pulse_text(pulse)}, $t_{{max}}={times[-1]:g}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=9, color="tab:red", bbox=box)
    ax.set_ylim(bottom=0, top=1.04)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    save_figure(fig, plot_dir / "final_loss_event_distribution.pdf")
    generated.append("final_loss_event_distribution.pdf")

    # 5. Full unconditioned <S_tot^2>, which must stay constant (any loss profile).
    s2_full = np.asarray(data["S2_total_mean"], dtype=float)
    s2_full_sem = np.asarray(data["S2_total_sem"], dtype=float)
    fig, ax = plt.subplots(figsize=(8.7, 5.6))
    mark_pulse(ax, pulse)
    sem_fill(ax, times, s2_full, s2_full_sem, "MPS trajectory ensemble")
    ax.axhline(prediction["full_ensemble_S2"], color="black", ls="--", lw=1.5,
               label=f"Spin-symmetry prediction = {prediction['full_ensemble_S2']:.6g}")
    deviation = np.abs(s2_full - prediction["full_ensemble_S2"])
    drift = float(np.max(deviation))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s2_full_sem > 1e-9 * max(1.0, abs(prediction["full_ensemble_S2"])),
                     deviation / s2_full_sem, np.nan)
    if metadata.get("spin_strata"):
        s2_note = (f"max drift = {drift:.2g}\nspin-stratified sampling: S2 = S(S+1) in every trajectory\n"
                   f"(max per-trajectory deviation "
                   f"{metadata['spin_symmetry_checks'].get('max_per_trajectory_S2_deviation_from_sector_value', float('nan')):.1e})")
    else:
        s2_note = (f"max drift = {drift:.3g}" +
                   (f" = {np.nanmax(z):.1f} SEM (statistical: the exact invariant is the ensemble mean)"
                    if np.any(np.isfinite(z)) else ""))
    ax.text(0.98, 0.97, s2_note, transform=ax.transAxes,
            ha="right", va="top", fontsize=8, bbox=box)
    ax.set(xlabel="Time", ylabel=r"$\langle \mathbf{S}_{tot}^2\rangle$",
           title=f"Unconditioned total spin squared: {tag}")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, plot_dir / "total_spin_squared_full_ensemble.pdf")
    generated.append("total_spin_squared_full_ensemble.pdf")

    # 6. <S_tot^2> grouped dynamically at each time by current loss count.
    sector_mean = np.asarray(data["sector_S2_mean"], dtype=float)
    sector_sem = np.asarray(data["sector_S2_sem"], dtype=float)
    sector_counts = np.asarray(data["sector_sample_count"], dtype=int)
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    mark_pulse(ax, pulse)
    for n_events in range(max_events + 1):
        y = sector_mean[n_events]
        e = sector_sem[n_events]
        label = f"n={n_events}, Nf={n_sites-2*n_events}"
        line, = ax.plot(times, y, lw=1.8, label=label)
        if np.any(np.isfinite(e)):
            ax.fill_between(times, y - e, y + e, alpha=0.10)
        if np.isfinite(prediction["sector_S2_by_event_count"][n_events]):
            ax.axhline(prediction["sector_S2_by_event_count"][n_events], color=line.get_color(),
                       ls="--", lw=0.9, alpha=0.5 if pulse is None else 0.3)
    if pulse is not None and prediction["has_limits"]:
        ax.text(0.02, 0.03, "Dashed: constant-loss late-time sector values (reference)",
                transform=ax.transAxes, fontsize=8, va="bottom", bbox=box)
    ax.set(xlabel="Time", ylabel=r"$\langle \mathbf{S}_{tot}^2\rangle$ within current loss sector",
           title=f"Spin squared resolved by current pair-loss count: {tag}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    save_figure(fig, plot_dir / "total_spin_squared_by_current_loss_sector.pdf")
    generated.append("total_spin_squared_by_current_loss_sector.pdf")

    # 7. Deterministic no-loss S2 plus stochastic zero-jump trajectories as a check.
    if no_loss is not None:
        fig, ax = plt.subplots(figsize=(8.7, 5.6))
        mark_pulse(ax, pulse)
        ax.plot(times, no_loss["S2_total"], lw=2.0, label="Separate deterministic no-jump branch")
        stoch_mean = sector_mean[0]
        stoch_sem = sector_sem[0]
        ax.plot(times, stoch_mean, ls="--", lw=1.5, label="Trajectory subset with zero jumps")
        ax.fill_between(times, stoch_mean - stoch_sem, stoch_mean + stoch_sem, alpha=0.12)
        style = ref_style(pulse)
        style["ls"] = ":"
        if prediction["no_loss_S2"] is not None:
            ax.axhline(prediction["no_loss_S2"], **style,
                       label=limit_label(prediction["no_loss_S2"], pulse, lname))
        ax.set(xlabel="Time", ylabel=r"$\langle \mathbf{S}_{tot}^2\rangle$",
               title=f"No-loss total spin squared: {tag}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        save_figure(fig, plot_dir / "total_spin_squared_no_loss.pdf")
        generated.append("total_spin_squared_no_loss.pdf")

    # 8. Unconditioned selected-pair correlations.
    corr_mean = np.asarray(data["spin_correlation_mean"], dtype=float)
    corr_sem = np.asarray(data["spin_correlation_sem"], dtype=float)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    mark_pulse(ax, pulse)
    for pair_index, pair in enumerate(pairs):
        sem_fill(ax, times, corr_mean[:, pair_index], corr_sem[:, pair_index], str(pair), 0.10)
    ax.set(xlabel="Time", ylabel=r"$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle$",
           title=f"Unconditioned spin correlations: {tag}")
    ax.grid(alpha=0.25)
    ax.legend(title="Site pair", fontsize=8, ncol=2)
    save_figure(fig, plot_dir / "spin_correlations_unconditioned.pdf")
    generated.append("spin_correlations_unconditioned.pdf")

    # 9. Pair occupancy probabilities, each with a constant-offset exponential fit.
    cond_mean = np.asarray(data["conditioning_probability_mean"], dtype=float)
    cond_sem = np.asarray(data["conditioning_probability_sem"], dtype=float)
    fig, ax = plt.subplots(figsize=(9.1, 6.3))
    mark_pulse(ax, pulse)
    fit_strings = []
    for pair_index, pair in enumerate(pairs):
        y = cond_mean[:, pair_index]
        e = cond_sem[:, pair_index]
        data_line, = ax.plot(times, y, lw=1.8, label=str(pair))
        ax.fill_between(times, y - e, y + e, color=data_line.get_color(), alpha=0.10)
        fit, mask, t0 = fit_on_window(times, y, pulse)
        fits["conditioning_probabilities"][str(pair)] = fit
        if fit:
            ax.plot(times[mask], fit_curve(fit, times[mask], t0), color=data_line.get_color(),
                    ls=":", lw=1.2, alpha=0.9)
            fit_strings.append(f"{pair}: A={fit['A']:.2g}, tau={fit['tau']:.2g}, C={fit['C']:.2g}")
        else:
            fit_strings.append(f"{pair}: fit unavailable")
    if pulse is not None:
        fit_strings.append("fits on the first pulse window, t' = t - t_on")
    ax.text(0.98, 0.97, "\n".join(fit_strings), transform=ax.transAxes,
            ha="right", va="top", fontsize=7,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"})
    ax.set(xlabel="Time", ylabel=r"$P(\Pi_i^{(1)}=1,\Pi_j^{(1)}=1)$",
           title=f"Pair single-occupancy conditioning probabilities: {tag}")
    ax.set_ylim(bottom=0, top=1.04)
    ax.grid(alpha=0.25)
    ax.legend(title="Site pair", fontsize=8)
    save_figure(fig, plot_dir / "conditioning_probabilities_with_fits.pdf")
    generated.append("conditioning_probabilities_with_fits.pdf")

    # 10. Occupancy-conditioned spin correlations: ratio of ensemble averages.
    conditioned = np.asarray(data["conditioned_spin_correlation_mean"], dtype=float).copy()
    conditioned_sem = np.asarray(data["conditioned_spin_correlation_sem"], dtype=float).copy()
    conditioned_denominator_floor = 1e-3 if initial == "singlet" else 1e-12
    conditioned[cond_mean < conditioned_denominator_floor] = np.nan
    conditioned_sem[cond_mean < conditioned_denominator_floor] = np.nan
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    mark_pulse(ax, pulse)
    for pair_index, pair in enumerate(pairs):
        y = conditioned[:, pair_index]
        e = conditioned_sem[:, pair_index]
        ax.plot(times, y, lw=1.8, label=str(pair))
        finite = np.isfinite(y) & np.isfinite(e)
        ax.fill_between(times, y - e, y + e, where=finite, alpha=0.10)
    if not draw_pair_limits(ax, prediction["conditioned_spin_correlation_by_pair"], pulse, lname) \
            and prediction["has_limits"]:
        ax.text(0.02, 0.03,
                "Late-time ratio is not a stable limit: the single-occupancy denominator vanishes.",
                transform=ax.transAxes, fontsize=8, va="bottom", bbox=box)
    ax.set(xlabel="Time", ylabel=r"$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle / P(\Pi_i^{(1)}\Pi_j^{(1)})$",
           title=f"Occupancy-conditioned spin correlations: {tag}")
    ax.grid(alpha=0.25)
    ax.legend(title="Site pair", fontsize=8, ncol=2)
    save_figure(fig, plot_dir / "spin_correlations_occupancy_conditioned.pdf")
    generated.append("spin_correlations_occupancy_conditioned.pdf")

    # 11. Separate no-loss spin correlations and their occupancy-conditioned ratio.
    if no_loss is not None:
        no_corr = np.asarray(no_loss["spin_correlation"], dtype=float)
        no_cond = np.asarray(no_loss["conditioning_probability"], dtype=float)
        no_conditioned_floor = 1e-3 if initial == "singlet" else 1e-12
        no_conditioned = np.divide(
            no_corr, no_cond, out=np.full_like(no_corr, np.nan), where=no_cond > no_conditioned_floor
        )
        fig, ax = plt.subplots(figsize=(9.0, 5.8))
        mark_pulse(ax, pulse)
        for pair_index, pair in enumerate(pairs):
            ax.plot(times, no_corr[:, pair_index], lw=1.8, label=str(pair))
        ax.set(xlabel="Time", ylabel=r"$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle$",
               title=f"No-loss spin correlations: {tag}")
        ax.grid(alpha=0.25)
        ax.legend(title="Site pair", fontsize=8, ncol=2)
        save_figure(fig, plot_dir / "spin_correlations_no_loss.pdf")
        generated.append("spin_correlations_no_loss.pdf")

        fig, ax = plt.subplots(figsize=(9.0, 5.8))
        mark_pulse(ax, pulse)
        for pair_index, pair in enumerate(pairs):
            ax.plot(times, no_conditioned[:, pair_index], lw=1.8, label=str(pair))
        if not draw_pair_limits(ax, prediction["no_loss_conditioned_spin_correlation_by_pair"], pulse, lname) \
                and prediction["has_limits"]:
            ax.text(0.02, 0.03,
                    "Conditioning becomes ill-defined as the no-loss probability vanishes.",
                    transform=ax.transAxes, fontsize=8, va="bottom")
        ax.set(xlabel="Time", ylabel=r"$C_{ij}/P(\Pi_i^{(1)}\Pi_j^{(1)})$",
               title=f"No-loss occupancy-conditioned spin correlations: {tag}")
        ax.grid(alpha=0.25)
        ax.legend(title="Site pair", fontsize=8, ncol=2)
        save_figure(fig, plot_dir / "spin_correlations_no_loss_conditioned.pdf")
        generated.append("spin_correlations_no_loss_conditioned.pdf")

        fig, ax = plt.subplots(figsize=(9.0, 5.8))
        mark_pulse(ax, pulse)
        no_cond_fit_meta = {}
        fit_lines = []
        for pair_index, pair in enumerate(pairs):
            y = no_cond[:, pair_index]
            data_line, = ax.plot(times, y, lw=1.8, label=str(pair))
            fit, mask, t0 = fit_on_window(times, y, pulse)
            no_cond_fit_meta[str(pair)] = fit
            fit_lines.append(fit_label(str(pair), fit))
            if fit:
                ax.plot(times[mask], fit_curve(fit, times[mask], t0),
                        color=data_line.get_color(), ls=":", lw=1.0)
        if pulse is not None:
            fit_lines.append("fits on the first pulse window, t' = t - t_on")
        ax.text(0.98, 0.97, "\n".join(fit_lines), transform=ax.transAxes,
                ha="right", va="top", fontsize=7,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"})
        ax.set(xlabel="Time", ylabel=r"$P(\Pi_i^{(1)}=1,\Pi_j^{(1)}=1)$",
               title=f"No-loss pair conditioning probabilities: {tag}")
        ax.set_ylim(bottom=0, top=1.04)
        ax.grid(alpha=0.25)
        ax.legend(title="Site pair", fontsize=8)
        save_figure(fig, plot_dir / "conditioning_probabilities_no_loss_with_fits.pdf")
        generated.append("conditioning_probabilities_no_loss_with_fits.pdf")
        fits["no_loss_conditioning_probabilities"] = no_cond_fit_meta

    # Store the data used for every figure.
    plot_payload = {
        "times": times,
        "pairs": np.asarray(pairs, dtype=np.int16),
        "particle_fraction_mean": particle,
        "particle_fraction_sem": particle_sem,
        "no_loss_probability_MC": no_loss_mc,
        "no_loss_probability_MC_sem": no_loss_mc_sem,
        "loss_event_probability": event_probability,
        "loss_event_probability_sem": event_sem,
        "S2_total_mean": s2_full,
        "S2_total_sem": s2_full_sem,
        "sector_S2_mean": sector_mean,
        "sector_S2_sem": sector_sem,
        "sector_sample_count": sector_counts,
        "spin_correlation_mean": corr_mean,
        "spin_correlation_sem": corr_sem,
        "conditioning_probability_mean": cond_mean,
        "conditioning_probability_sem": cond_sem,
        "conditioned_spin_correlation_mean": conditioned,
        "conditioned_spin_correlation_sem": conditioned_sem,
        "predicted_particle_fraction": np.asarray(prediction["particle_fraction"]),
        "predicted_no_loss_probability": np.asarray(prediction["no_loss_probability"]),
        "predicted_event_probability": prediction["event_probability"],
        "predicted_full_ensemble_S2": np.asarray(prediction["full_ensemble_S2"]),
        "predicted_no_loss_S2": np.asarray(np.nan if prediction["no_loss_S2"] is None else prediction["no_loss_S2"]),
        "predicted_sector_S2_by_event_count": prediction["sector_S2_by_event_count"],
    }
    if "loss_on_per_step" in data:
        plot_payload["loss_on_per_step"] = data["loss_on_per_step"]
    if pulse is not None:
        plot_payload["pulse_window"] = np.asarray(pulse)
    if no_loss is not None:
        for name in ("no_loss_probability", "log_no_loss_probability", "S2_total",
                     "spin_correlation", "conditioning_probability"):
            plot_payload[f"no_loss_{name}"] = no_loss[name]
    np.savez_compressed(plot_data_dir / "plot_data.npz", **plot_payload)

    notes = [
        "Loss sectors are grouped dynamically at each time by the cumulative number of pair-loss events at that time.",
        "Occupancy-conditioned spin correlations are ratios of ensemble-averaged numerator and denominator.",
        "For the singlet, the late-time occupancy-conditioned ratio is not assigned a finite limit because its denominator vanishes.",
        "The deterministic no-loss probability is the cumulative norm squared of the separately propagated H_eff branch.",
        "For the singlet, occupancy-conditioned spin-correlation curves are masked once the pair single-occupancy probability falls below 1e-3; the late-time ratio has no finite asymptotic interpretation.",
    ]
    if pulse is not None:
        notes.append("Square loss pulse: theory lines are the constant-loss t->infinity limits, drawn for reference "
                     "only; exponential fits use only the pulse window with t measured from the pulse start.")
    metadata_out = {
        "source_simulation_metadata": metadata,
        "loss": {"profile": "constant" if pulse is None else "pulse",
                 "pulse_window": None if pulse is None else list(pulse)},
        "theoretical_predictions": {
            "particle_fraction": prediction["particle_fraction"],
            "no_loss_probability": prediction["no_loss_probability"],
            "event_probability_by_number_of_losses": prediction["event_probability"].tolist(),
            "full_ensemble_S2": prediction["full_ensemble_S2"],
            "no_loss_S2": prediction["no_loss_S2"],
            "sector_S2_by_event_count": [None if not np.isfinite(x) else float(x)
                                         for x in prediction["sector_S2_by_event_count"]],
            "conditioned_spin_correlation_limit": prediction["conditioned_spin_correlation"],
            "conditioned_spin_correlation_neel": prediction["conditioned_spin_correlation"],
            "conditioned_spin_correlation_by_pair": prediction["conditioned_spin_correlation_by_pair"],
            "no_loss_conditioned_spin_correlation_by_pair": prediction["no_loss_conditioned_spin_correlation_by_pair"],
            "source": prediction["source"],
            "valid_as_long_time_limits": pulse is None,
        },
        "fits": fits,
        "figures": generated,
        "excluded_outputs": ["MPS state snapshots", "matrix plots", "heatmaps", "individual trajectory jump-event plots"],
        "notes": notes,
    }
    with (plot_data_dir / "plot_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(_clean(metadata_out), stream, indent=2)
    with (plot_data_dir / "fit_parameters.json").open("w", encoding="utf-8") as stream:
        json.dump(_clean(fits), stream, indent=2)
    with (run_dir / "analysis_report.json").open("w", encoding="utf-8") as stream:
        json.dump(_clean({"run_dir": str(run_dir), "figures": generated,
                          "plot_data": str(plot_data_dir / "plot_data.npz"),
                          "fits": fits, "theory": metadata_out["theoretical_predictions"]}), stream, indent=2)

    print(f"Created {len(generated)} PDF figures in {plot_dir}", flush=True)
    print(f"Saved plot-recreation data: {plot_data_dir / 'plot_data.npz'}", flush=True)
    print(f"Saved fit parameters: {plot_data_dir / 'fit_parameters.json'}", flush=True)
    return generated


def main():
    parser = argparse.ArgumentParser(description="Generate pair-loss MPS PDF plots from compact summary files.")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--theory", choices=("auto", "analytic", "exact"), default="auto",
                        help="Long-time limits: auto = exact Lindblad asymptotics on the ring (N>2), "
                             "analytic SU(2) formulas on the open chain.")
    args = parser.parse_args()
    analyse(Path(args.run_dir), args.theory)


if __name__ == "__main__":
    main()
