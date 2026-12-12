#!/usr/bin/env python3
"""Compare open-chain (OBC) and ring (PBC) pair-loss runs.

Reads only the files written by analyse_pair_loss_mps.py
(plot_data/plot_data.npz, plot_data/plot_metadata.json) and
simulation_metadata.json, so run the analysis for both runs first.

Usage
-----
# pair every OBC run under results/ with its ring counterpart (same initial
# state, N, loss profile / pulse window, tmax, t, U, gamma; newest run wins):
python compare_boundaries.py --auto results

# or one explicit pair:
python compare_boundaries.py --obc results/obc_neel_N8_... --pbc results/pbc_neel_N8_... \
    --out results/boundary_comparison/neel_N8

Output per pair (PDF figures, CSV + JSON summary):
  particle_survival, no_loss_probability, total_spin_squared_no_loss,
  loss_event_probabilities (two panels), final_loss_event_distribution (bars),
  total_spin_squared_by_current_loss_sector (two panels),
  spin_correlations_unconditioned and spin_correlations_occupancy_conditioned
  (one panel per site pair), comparison_summary.csv / .json.

Long-time limits: analytic SU(2) values on the open chain (exact there: only
maximal-spin dark states exist).  No limits are drawn for the ring (its
extra S=0 two-particle dark states make them dynamics dependent), unless its
analysis was run with --theory exact.  For loss pulses the limits are the
constant-loss values and are drawn as references only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"obc": "tab:blue", "pbc": "tab:orange"}
NAMES = {"obc": "open chain (OBC)", "pbc": "ring (PBC)"}
LIMIT_NAMES = {"obc": "OBC analytic limit", "pbc": "PBC exact limit"}
KEY_FIELDS = ("initial", "N", "loss_profile", "pulse_windows_key", "tmax", "t_hop", "U", "gamma")
SOFT_FIELDS = ("D", "dt_actual", "N_traj", "seed", "measure_every")


# ---------------------------------------------------------------------------
def load_run(run_dir: Path):
    run_dir = Path(run_dir).resolve()
    meta = json.loads((run_dir / "simulation_metadata.json").read_text())
    plot_meta = json.loads((run_dir / "plot_data" / "plot_metadata.json").read_text())
    with np.load(run_dir / "plot_data" / "plot_data.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    boundary = meta.get("boundary", "obc" if meta.get("boundary_conditions") == "open" else "pbc")
    meta.setdefault("loss_profile", "constant")
    if meta["loss_profile"] == "constant":
        meta["pulse_windows"] = [[0.0, float(meta["tmax"])]]
    elif not meta.get("pulse_windows"):
        meta["pulse_windows"] = [[meta["pulse_start"], meta["pulse_end"]]]
    meta["pulse_windows_key"] = "+".join(f"{float(a):g}-{float(b):g}" for a, b in meta["pulse_windows"])
    return {"dir": run_dir, "meta": meta, "theory": plot_meta["theoretical_predictions"],
            "data": data, "boundary": boundary}


def run_key(run):
    m = run["meta"]
    return tuple(round(float(m[k]), 9) if isinstance(m[k], (int, float)) else m[k] for k in KEY_FIELDS)


def find_pairs(root: Path):
    newest = {}
    for meta_file in Path(root).rglob("simulation_metadata.json"):
        run_dir = meta_file.parent
        if not (run_dir / "plot_data" / "plot_data.npz").is_file():
            continue
        if "boundary_comparison" in run_dir.parts:
            continue
        try:
            run = load_run(run_dir)
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            print(f"[skip] {run_dir}: {exc}")
            continue
        mtime = (run_dir / "plot_data" / "plot_data.npz").stat().st_mtime
        slot = (run_key(run), run["boundary"])
        if slot not in newest or mtime > newest[slot][0]:
            newest[slot] = (mtime, run)
    pairs = []
    for (key, bc), (_, run) in sorted(newest.items(), key=lambda kv: str(kv[0])):
        if bc == "obc" and (key, "pbc") in newest:
            pairs.append((run, newest[(key, "pbc")][1]))
    return pairs


# ---------------------------------------------------------------------------
def pulse_of(run):
    m = run["meta"]
    return None if m["loss_profile"] != "pulse" else [(float(a), float(b)) for a, b in m["pulse_windows"]]


def pulse_text(pulse):
    return ", ".join(f"[{a:g},{b:g}]" for a, b in pulse)


def mark_pulse(ax, pulse):
    if pulse is None:
        return
    for k, (a, b) in enumerate(pulse):
        ax.axvspan(a, b, color="tab:red", alpha=0.08, lw=0, zorder=0,
                   label=f"Loss pulse(s) $t\\in${pulse_text(pulse)}" if k == 0 else None)
        for edge in (a, b):
            ax.axvline(edge, color="tab:red", lw=0.8, alpha=0.6, zorder=0)


def band(ax, t, y, e, color, label, ls="-"):
    y = np.asarray(y, float)
    ax.plot(t, y, color=color, lw=1.8, ls=ls, label=label)
    if e is not None and np.any(np.isfinite(e)):
        e = np.asarray(e, float)
        ax.fill_between(t, y - e, y + e, color=color, alpha=0.15, lw=0)


def limit_line(ax, value, bc, pulse, fmt=".4g"):
    if value is None or not np.isfinite(value):
        return
    suffix = "" if pulse is None else " (constant loss, reference)"
    ax.axhline(value, color=COLORS[bc], ls=":", lw=1.6, alpha=0.9 if pulse is None else 0.5,
               label=f"{LIMIT_NAMES[bc]}{suffix} = {value:{fmt}}")


def finite(x):
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def compare(obc, pbc, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = {"obc": obc, "pbc": pbc}
    m = obc["meta"]
    n_sites, initial = int(m["N"]), m["initial"]
    pulse = pulse_of(obc)
    tag = f"{initial}, N={n_sites}" + ("" if pulse is None else f", loss pulses {pulse_text(pulse)}")
    notes = []
    for f in SOFT_FIELDS:
        a, b = obc["meta"].get(f), pbc["meta"].get(f)
        if a != b:
            notes.append(f"{f} differs: OBC={a}, PBC={b}")
    if n_sites == 2:
        notes.append("N=2: the ring has a single bond, so OBC and PBC are the same model.")
    t = {bc: np.asarray(r["data"]["times"], float) for bc, r in runs.items()}
    pairs = [tuple(map(int, p)) for p in obc["data"]["pairs"]]
    if [tuple(map(int, p)) for p in pbc["data"]["pairs"]] != pairs:
        raise ValueError("The two runs measured different site pairs.")
    figures = []

    # 1. particle survival
    fig, ax = plt.subplots(figsize=(8.7, 5.6))
    mark_pulse(ax, pulse)
    for bc, r in runs.items():
        band(ax, t[bc], r["data"]["particle_fraction_mean"], r["data"]["particle_fraction_sem"],
             COLORS[bc], NAMES[bc])
        limit_line(ax, r["theory"]["particle_fraction"], bc, pulse)
    ax.set(xlabel="Time", ylabel="Remaining particle fraction", title=f"Particle survival: {tag}", ylim=(0, 1.04))
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    save(fig, out_dir / "particle_survival_obc_vs_pbc.pdf"); figures.append("particle_survival_obc_vs_pbc.pdf")

    # 2. no-loss probability (deterministic branch, MC zero-jump fraction as thin line)
    fig, ax = plt.subplots(figsize=(8.7, 5.6))
    mark_pulse(ax, pulse)
    for bc, r in runs.items():
        d = r["data"]
        if "no_loss_no_loss_probability" in d:
            ax.plot(t[bc], d["no_loss_no_loss_probability"], color=COLORS[bc], lw=2.0,
                    label=f"{NAMES[bc]}: deterministic no-jump norm")
        ax.plot(t[bc], d["no_loss_probability_MC"], color=COLORS[bc], lw=1.0, alpha=0.6, ls="--",
                label=f"{NAMES[bc]}: zero-jump trajectory fraction")
        limit_line(ax, r["theory"]["no_loss_probability"], bc, pulse)
    ax.set(xlabel="Time", ylabel="$P$(no pair-loss jumps up to $t$)", title=f"No-loss probability: {tag}",
           ylim=(0, 1.04))
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    save(fig, out_dir / "no_loss_probability_obc_vs_pbc.pdf"); figures.append("no_loss_probability_obc_vs_pbc.pdf")

    # 3. no-loss S^2
    if all("no_loss_S2_total" in r["data"] for r in runs.values()):
        fig, ax = plt.subplots(figsize=(8.7, 5.6))
        mark_pulse(ax, pulse)
        for bc, r in runs.items():
            ax.plot(t[bc], r["data"]["no_loss_S2_total"], color=COLORS[bc], lw=2.0, label=NAMES[bc])
            limit_line(ax, r["theory"]["no_loss_S2"], bc, pulse)
        ax.set(xlabel="Time", ylabel=r"$\langle \mathbf{S}_{tot}^2\rangle$ (no-loss branch)",
               title=f"No-loss total spin squared: {tag}")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
        save(fig, out_dir / "total_spin_squared_no_loss_obc_vs_pbc.pdf")
        figures.append("total_spin_squared_no_loss_obc_vs_pbc.pdf")

    # 4. loss-event probabilities vs time, one panel per boundary
    max_events = n_sites // 2
    ncolors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    for ax, (bc, r) in zip(axes, runs.items()):
        mark_pulse(ax, pulse)
        P, E = r["data"]["loss_event_probability"], r["data"]["loss_event_probability_sem"]
        lim = r["theory"]["event_probability_by_number_of_losses"]
        for n in range(max_events + 1):
            c = ncolors[n % len(ncolors)]
            has = finite(lim[n])
            band(ax, t[bc], P[n], E[n], c, f"n={n} (Nf={n_sites - 2 * n})" + (f", limit {lim[n]:.4f}" if has else ""))
            if has:
                ax.axhline(lim[n], color=c, ls=":", lw=1.3, alpha=0.9 if pulse is None else 0.45)
        ax.set(xlabel="Time", title=f"{NAMES[bc]}", ylim=(0, 1.04))
        ax.grid(alpha=0.25); ax.legend(fontsize=7)
    axes[0].set_ylabel("Probability of n pair-loss events")
    fig.suptitle(f"Cumulative pair-loss event distribution: {tag}  (dotted: open-chain long-time limits)")
    save(fig, out_dir / "loss_event_probabilities_obc_vs_pbc.pdf"); figures.append("loss_event_probabilities_obc_vs_pbc.pdf")

    # 5. final distribution as grouped bars
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    x = np.arange(max_events + 1)
    w = 0.2
    for k, (bc, r) in enumerate(runs.items()):
        P, E = r["data"]["loss_event_probability"][:, -1], r["data"]["loss_event_probability_sem"][:, -1]
        lim = np.array([np.nan if v is None else v for v in r["theory"]["event_probability_by_number_of_losses"]], float)
        ax.bar(x + (2 * k - 1.5) * w, P, w, yerr=E, color=COLORS[bc], capsize=2, label=f"{NAMES[bc]}: MPS at $t_{{max}}$")
        if np.any(np.isfinite(lim)):
            ax.bar(x + (2 * k - 0.5) * w, lim, w, color=COLORS[bc], alpha=0.35, hatch="//", edgecolor=COLORS[bc],
                   label=f"{LIMIT_NAMES[bc]}" + ("" if pulse is None else " (constant loss, reference)"))
    ax.set_xticks(x, [f"{n}\n(Nf={n_sites - 2 * n})" for n in x])
    ax.set(xlabel="Cumulative pair-loss events", ylabel="Probability", ylim=(0, 1.04),
           title=f"Final loss-sector probabilities: {tag}, $t_{{max}}={t['obc'][-1]:g}$")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
    save(fig, out_dir / "final_loss_event_distribution_obc_vs_pbc.pdf")
    figures.append("final_loss_event_distribution_obc_vs_pbc.pdf")

    # 6. sector-resolved S^2, one panel per boundary
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    for ax, (bc, r) in zip(axes, runs.items()):
        mark_pulse(ax, pulse)
        S, E = r["data"]["sector_S2_mean"], r["data"]["sector_S2_sem"]
        lim = r["theory"]["sector_S2_by_event_count"]
        for n in range(max_events + 1):
            c = ncolors[n % len(ncolors)]
            lab = f"n={n}, Nf={n_sites - 2 * n}" + (f", limit {lim[n]:.3g}" if finite(lim[n]) else "")
            band(ax, t[bc], S[n], E[n], c, lab)
            if finite(lim[n]):
                ax.axhline(lim[n], color=c, ls=":", lw=1.3, alpha=0.9 if pulse is None else 0.45)
        ax.set(xlabel="Time", title=NAMES[bc])
        ax.grid(alpha=0.25); ax.legend(fontsize=7)
    axes[0].set_ylabel(r"$\langle \mathbf{S}_{tot}^2\rangle$ within current loss sector")
    fig.suptitle(f"Spin squared by current pair-loss count: {tag}  (dotted: open-chain long-time limits)")
    save(fig, out_dir / "total_spin_squared_by_current_loss_sector_obc_vs_pbc.pdf")
    figures.append("total_spin_squared_by_current_loss_sector_obc_vs_pbc.pdf")

    # 7./8. correlations, one panel per pair
    def pair_panels(key_mean, key_sem, limits_key, ylabel, fname, title, mask_floor=None):
        ncol = min(2, len(pairs))
        nrow = int(np.ceil(len(pairs) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.5 * ncol, 4.2 * nrow), squeeze=False, sharex=True)
        for k, pair in enumerate(pairs):
            ax = axes[k // ncol, k % ncol]
            mark_pulse(ax, pulse)
            for bc, r in runs.items():
                y = np.asarray(r["data"][key_mean][:, k], float).copy()
                e = np.asarray(r["data"][key_sem][:, k], float).copy()
                if mask_floor is not None:
                    bad = r["data"]["conditioning_probability_mean"][:, k] < mask_floor(r)
                    y[bad], e[bad] = np.nan, np.nan
                band(ax, t[bc], y, e, COLORS[bc], NAMES[bc])
                if limits_key:
                    lims = r["theory"].get(limits_key)
                    if lims is not None and finite(lims[k]):
                        limit_line(ax, float(lims[k]), bc, pulse, ".3f")
            ax.set(title=f"pair {pair}", xlabel="Time" if k // ncol == nrow - 1 else None)
            ax.grid(alpha=0.25); ax.legend(fontsize=7)
        for k in range(len(pairs), nrow * ncol):
            axes[k // ncol, k % ncol].axis("off")
        for row in axes:
            row[0].set_ylabel(ylabel)
        fig.suptitle(f"{title}: {tag}")
        save(fig, out_dir / fname)
        figures.append(fname)

    pair_panels("spin_correlation_mean", "spin_correlation_sem", None,
                r"$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle$",
                "spin_correlations_unconditioned_obc_vs_pbc.pdf", "Unconditioned spin correlations")
    pair_panels("conditioned_spin_correlation_mean", "conditioned_spin_correlation_sem",
                "conditioned_spin_correlation_by_pair",
                r"$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle / P(\Pi_i^{(1)}\Pi_j^{(1)})$",
                "spin_correlations_occupancy_conditioned_obc_vs_pbc.pdf", "Occupancy-conditioned spin correlations",
                mask_floor=lambda r: 1e-3 if initial == "singlet" else 1e-12)

    # Summary table: value at t_max (+- SEM) against both limits.
    rows = []

    def add(name, bc_vals):
        row = {"quantity": name}
        for bc in ("obc", "pbc"):
            v, e, lim = bc_vals[bc]
            row[f"{bc}_t_max"] = None if not finite(v) else float(v)
            row[f"{bc}_sem"] = None if not finite(e) else float(e)
            row[f"{bc}_limit"] = None if not finite(lim) else float(lim)
        rows.append(row)

    def last(r, key, idx=None):
        a = np.asarray(r["data"][key], float)
        return a[..., -1] if idx is None else a[idx]

    add("particle_fraction", {bc: (last(r, "particle_fraction_mean"), last(r, "particle_fraction_sem"),
                                   r["theory"]["particle_fraction"]) for bc, r in runs.items()})
    add("no_loss_probability_deterministic",
        {bc: (r["data"]["no_loss_no_loss_probability"][-1] if "no_loss_no_loss_probability" in r["data"] else None,
              None, r["theory"]["no_loss_probability"]) for bc, r in runs.items()})
    add("no_loss_probability_zero_jump_fraction",
        {bc: (last(r, "no_loss_probability_MC"), last(r, "no_loss_probability_MC_sem"),
              r["theory"]["no_loss_probability"]) for bc, r in runs.items()})
    add("S2_unconditioned", {bc: (last(r, "S2_total_mean"), last(r, "S2_total_sem"),
                                  r["theory"]["full_ensemble_S2"]) for bc, r in runs.items()})
    for n in range(max_events + 1):
        add(f"P(n={n} losses)", {bc: (r["data"]["loss_event_probability"][n, -1],
                                      r["data"]["loss_event_probability_sem"][n, -1],
                                      r["theory"]["event_probability_by_number_of_losses"][n])
                                 for bc, r in runs.items()})
    for n in range(max_events + 1):
        add(f"S2 in sector n={n}", {bc: (r["data"]["sector_S2_mean"][n, -1], r["data"]["sector_S2_sem"][n, -1],
                                        r["theory"]["sector_S2_by_event_count"][n]) for bc, r in runs.items()})
    for k, pair in enumerate(pairs):
        add(f"conditioned S_i.S_j {pair}",
            {bc: (r["data"]["conditioned_spin_correlation_mean"][-1, k],
                  r["data"]["conditioned_spin_correlation_sem"][-1, k],
                  (r["theory"].get("conditioned_spin_correlation_by_pair") or [None] * len(pairs))[k])
             for bc, r in runs.items()})

    with (out_dir / "comparison_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "obc_run": str(obc["dir"]), "pbc_run": str(pbc["dir"]),
        "initial": initial, "N": n_sites, "pulse_window": pulse, "t_max": float(t["obc"][-1]),
        "limit_sources": {"obc": obc["theory"].get("source", "analytic"), "pbc": pbc["theory"].get("source")},
        "notes": notes, "figures": figures, "rows": rows,
    }
    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2))
    for note in notes:
        print(f"[note] {note}")
    print(f"{tag}: {len(figures)} figures + comparison_summary.csv -> {out_dir}", flush=True)
    return out_dir


def comparison_name(obc):
    m = obc["meta"]
    name = f"{m['initial']}_N{m['N']}_T{float(m['tmax']):g}"
    if m["loss_profile"] == "pulse":
        name += "_pulse" + m["pulse_windows_key"]
    return name


def main():
    p = argparse.ArgumentParser(description="Compare open-chain and ring pair-loss runs.")
    p.add_argument("--auto", type=Path, help="Search this directory and compare every OBC/PBC pair.")
    p.add_argument("--obc", type=Path)
    p.add_argument("--pbc", type=Path)
    p.add_argument("--out", type=Path, default=None,
                   help="Output directory (default: <root>/boundary_comparison/<case>).")
    args = p.parse_args()
    if args.auto:
        pairs = find_pairs(args.auto)
        if not pairs:
            raise SystemExit(f"No matching OBC/PBC pairs with finished analyses under {args.auto}.")
        base = args.out or (args.auto / "boundary_comparison")
        for obc, pbc in pairs:
            compare(obc, pbc, base / comparison_name(obc))
    elif args.obc and args.pbc:
        obc, pbc = load_run(args.obc), load_run(args.pbc)
        if obc["boundary"] != "obc" or pbc["boundary"] != "pbc":
            raise SystemExit("--obc must be an open-chain run and --pbc a ring run.")
        if run_key(obc) != run_key(pbc):
            print("[warning] the two runs differ in physical settings: "
                  f"{dict(zip(KEY_FIELDS, run_key(obc)))} vs {dict(zip(KEY_FIELDS, run_key(pbc)))}")
        compare(obc, pbc, args.out or (args.obc.parent / "boundary_comparison" / comparison_name(obc)))
    else:
        p.error("give --auto DIR, or both --obc and --pbc")


if __name__ == "__main__":
    main()
