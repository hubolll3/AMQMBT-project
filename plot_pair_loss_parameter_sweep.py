#!/usr/bin/env python3
"""Reliable plotting for pair-loss parameter-sweep results.

Reads sweep_config.json and metrics_summary.csv produced by
pair_loss_parameter_sweep_parallel.py. It generates six convergence plots for
each of the three matrix norms (18 individual PDFs), plus one six-page PDF per
norm. A calculation-time/error plot is also produced when timing data exists.

The script deliberately does NOT silently drop missing rows or NaN values.
It validates that the CSV contains every parameter combination needed for all
six figures and raises a descriptive error before plotting if it does not.

Usage:
    python plot_pair_loss_parameter_sweep.py
    python plot_pair_loss_parameter_sweep.py --dataset-dir path/to/one/run
    python plot_pair_loss_parameter_sweep.py --root pair_loss_parameter_sweep

The default behavior selects the newest COMPLETE dataset below --root.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


REQUIRED_CONFIG_KEYS = (
    "N",
    "base_D",
    "base_dt",
    "base_N_traj",
    "D_values",
    "dt_values",
    "N_traj_values",
)

REQUIRED_NUMERIC_COLUMNS = (
    "N",
    "D",
    "dt_requested",
    "N_traj",
    "max_norm_1",
    "max_norm_2",
    "max_norm_fro",
    "n2_max_norm_1",
    "n2_max_norm_2",
    "n2_max_norm_fro",
)

NORM_SPECS = (
    (
        "norm1",
        r"$\|\rho_{\mathrm{exact}}-\rho_{\mathrm{MPS}}\|_1$",
        "max_norm_1",
        "n2_max_norm_1",
    ),
    (
        "norm2",
        r"$\|\rho_{\mathrm{exact}}-\rho_{\mathrm{MPS}}\|_2$",
        "max_norm_2",
        "n2_max_norm_2",
    ),
    (
        "normF",
        r"$\|\rho_{\mathrm{exact}}-\rho_{\mathrm{MPS}}\|_F$",
        "max_norm_fro",
        "n2_max_norm_fro",
    ),
)


class DatasetError(RuntimeError):
    """Raised when a sweep dataset cannot support all requested figures."""


def _as_float(value: Any, field: str, row_number: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise DatasetError(
            f"CSV row {row_number}: field {field!r} is not numeric: {value!r}."
        ) from exc
    if not math.isfinite(result):
        raise DatasetError(
            f"CSV row {row_number}: field {field!r} is not finite ({value!r}). "
            "The plotting script will not replace or silently discard NaN/Inf data."
        )
    return result


def _read_config(dataset_dir: Path) -> dict[str, Any]:
    config_path = dataset_dir / "sweep_config.json"
    if not config_path.is_file():
        raise DatasetError(f"Missing configuration file: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Could not read {config_path}: {exc}") from exc

    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise DatasetError(
            f"{config_path} is missing required keys: {', '.join(missing)}."
        )
    return config


def _read_csv(dataset_dir: Path) -> list[dict[str, Any]]:
    csv_path = dataset_dir / "metrics_summary.csv"
    if not csv_path.is_file():
        raise DatasetError(f"Missing metrics file: {csv_path}")

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DatasetError(f"{csv_path} is empty or has no CSV header.")

        missing_columns = [
            column for column in REQUIRED_NUMERIC_COLUMNS
            if column not in reader.fieldnames
        ]
        if missing_columns:
            raise DatasetError(
                "metrics_summary.csv is missing columns required by the plots: "
                + ", ".join(missing_columns)
            )

        for row_number, raw in enumerate(reader, start=2):
            row: dict[str, Any] = {}
            for key in REQUIRED_NUMERIC_COLUMNS:
                raw_value = raw.get(key)
                if raw_value is None or str(raw_value).strip() == "":
                    raise DatasetError(
                        f"CSV row {row_number}: required field {key!r} is empty."
                    )
                row[key] = _as_float(raw_value, key, row_number)

            # All plotted x coordinates are positive and all norms are >= 0.
            for x_key in ("N", "D", "dt_requested", "N_traj"):
                if row[x_key] <= 0:
                    raise DatasetError(
                        f"CSV row {row_number}: {x_key} must be positive; got {row[x_key]}.")
            for y_key in REQUIRED_NUMERIC_COLUMNS[4:]:
                if row[y_key] < 0:
                    raise DatasetError(
                        f"CSV row {row_number}: error {y_key} is negative ({row[y_key]}).")

            # Preserve optional metadata used by supplementary diagnostics.
            for optional_key in ("calc_time_s", "simulation_time_s", "total_combo_time_s"):
                optional_value = raw.get(optional_key)
                if optional_value is not None and str(optional_value).strip() != "":
                    row[optional_key] = _as_float(optional_value, optional_key, row_number)
            if raw.get("initial") is not None:
                row["initial"] = raw["initial"]
            rows.append(row)

    if not rows:
        raise DatasetError(f"{csv_path} contains a header but no data rows.")
    return rows


def _parameter_values(config: dict[str, Any]) -> tuple[list[int], list[float], list[int]]:
    d_values = sorted({int(x) for x in config["D_values"]})
    dt_values = sorted({round(float(x), 12) for x in config["dt_values"]})
    n_values = sorted({int(x) for x in config["N_traj_values"]})
    if not d_values or not dt_values or not n_values:
        raise DatasetError("One or more parameter grids in sweep_config.json are empty.")
    if any(x <= 0 for x in d_values + n_values) or any(x <= 0 for x in dt_values):
        raise DatasetError("All D, dt, and N_traj grid values must be positive.")
    return d_values, dt_values, n_values


def _line_values(config: dict[str, Any]) -> tuple[list[int], list[float], list[int]]:
    base_D = int(config["base_D"])
    base_dt = round(float(config["base_dt"]), 12)
    base_n = int(config["base_N_traj"])

    # These are the exact three line values used by the sweep generator.
    d_lines = config.get("D_line_values")
    dt_lines = config.get("dt_line_values")
    n_lines = config.get("N_traj_line_values")

    # Older config files may omit N_traj_line_values. In that case derive the
    # values using the same log-spaced convention as the sweep script.
    if not d_lines:
        d_lines = np.rint(np.geomspace(base_D * 0.5, base_D * 2.0, 3)).astype(int).tolist()
    if not dt_lines:
        dt_lines = np.geomspace(base_dt * 0.5, base_dt * 2.0, 3).tolist()
    if not n_lines:
        n_lines = np.rint(np.geomspace(base_n * 0.5, base_n * 2.0, 3)).astype(int).tolist()

    return (
        sorted({int(x) for x in d_lines}),
        sorted({round(float(x), 12) for x in dt_lines}),
        sorted({int(x) for x in n_lines}),
    )


def _row_key(row: dict[str, Any]) -> tuple[int, float, int]:
    return (int(round(row["D"])), round(float(row["dt_requested"]), 12), int(round(row["N_traj"])))


def _validate_dataset(
    config: dict[str, Any], rows: list[dict[str, Any]], dataset_dir: Path
) -> dict[tuple[int, float, int], dict[str, Any]]:
    d_values, dt_values, n_values = _parameter_values(config)
    base_D = int(config["base_D"])
    base_dt = round(float(config["base_dt"]), 12)
    base_n = int(config["base_N_traj"])

    row_map: dict[tuple[int, float, int], dict[str, Any]] = {}
    duplicate_keys: list[tuple[int, float, int]] = []
    for row in rows:
        if int(round(row["N"])) != int(config["N"]):
            raise DatasetError(
                f"CSV contains N={row['N']} but config specifies N={config['N']}."
            )
        key = _row_key(row)
        if key in row_map:
            duplicate_keys.append(key)
        row_map[key] = row

    if duplicate_keys:
        sample = ", ".join(map(str, duplicate_keys[:5]))
        raise DatasetError(f"Duplicate (D, dt, N_traj) rows found, e.g. {sample}.")

    expected_keys: set[tuple[int, float, int]] = set()

    # 1. Error vs D: lines at dt values, N_traj fixed at baseline.
    for d in d_values:
        for dt in _line_values(config)[1]:
            expected_keys.add((d, dt, base_n))

    # 2. Error vs D: lines at N_traj values, dt fixed at baseline.
    for d in d_values:
        for n in _line_values(config)[2]:
            expected_keys.add((d, base_dt, n))

    # 3. Error vs dt: lines at D values, N_traj fixed at baseline.
    for dt in dt_values:
        for d in _line_values(config)[0]:
            expected_keys.add((d, dt, base_n))

    # 4. Error vs dt: lines at N_traj values, D fixed at baseline.
    for dt in dt_values:
        for n in _line_values(config)[2]:
            expected_keys.add((base_D, dt, n))

    # 5. Error vs N_traj: lines at dt values, D fixed at baseline.
    for n in n_values:
        for dt in _line_values(config)[1]:
            expected_keys.add((base_D, dt, n))

    # 6. Error vs N_traj: lines at D values, dt fixed at baseline.
    for n in n_values:
        for d in _line_values(config)[0]:
            expected_keys.add((d, base_dt, n))

    missing = sorted(expected_keys - set(row_map))
    unexpected = sorted(set(row_map) - expected_keys)

    expected_count = config.get("total_unique_simulations")
    if expected_count is not None and int(expected_count) != len(expected_keys):
        raise DatasetError(
            "The parameter combinations implied by sweep_config.json do not match "
            f"total_unique_simulations ({len(expected_keys)} vs {expected_count})."
        )

    if missing:
        preview = "\n".join(
            f"  D={d}, dt={dt:g}, N_traj={n}" for d, dt, n in missing[:15]
        )
        extra = "" if len(missing) <= 15 else f"\n  ... and {len(missing) - 15} more"
        raise DatasetError(
            f"Incomplete sweep in {dataset_dir}: {len(missing)} required parameter "
            f"combination(s) are missing:\n{preview}{extra}\n"
            "The plotter will not create partially empty figures. Finish or rerun "
            "the sweep, then plot that completed dataset."
        )
    if unexpected:
        preview = ", ".join(map(str, unexpected[:5]))
        raise DatasetError(
            "The CSV contains parameter combinations not described by the config, "
            f"for example: {preview}. Check that the CSV and config belong to the same run."
        )

    # The set construction above must match the full row count exactly.
    if len(row_map) != len(expected_keys):
        raise DatasetError(
            f"Expected {len(expected_keys)} unique rows, found {len(row_map)}."
        )
    return row_map


def _candidate_dataset_dirs(root: Path) -> list[Path]:
    candidates: list[Path] = []
    if (root / "metrics_summary.csv").is_file() and (root / "sweep_config.json").is_file():
        candidates.append(root)
    if root.is_dir():
        candidates.extend(
            p for p in root.iterdir()
            if p.is_dir()
            and (p / "metrics_summary.csv").is_file()
            and (p / "sweep_config.json").is_file()
        )
    return candidates


def _choose_dataset(root: Path) -> Path:
    if not root.exists():
        raise DatasetError(f"Sweep root does not exist: {root.resolve()}")
    candidates = _candidate_dataset_dirs(root)
    if not candidates:
        raise DatasetError(
            f"No folder containing both metrics_summary.csv and sweep_config.json was found under {root.resolve()}."
        )

    complete: list[Path] = []
    rejected: list[str] = []
    for candidate in candidates:
        try:
            config = _read_config(candidate)
            rows = _read_csv(candidate)
            _validate_dataset(config, rows, candidate)
            complete.append(candidate)
        except DatasetError as exc:
            rejected.append(f"- {candidate.name}: {exc}")

    if not complete:
        details = "\n".join(rejected[:5])
        raise DatasetError(
            "No complete sweep dataset was found. Candidate folders were rejected:\n"
            + details
        )

    chosen = max(complete, key=lambda p: (p / "metrics_summary.csv").stat().st_mtime)
    if len(complete) > 1:
        print("Several complete datasets were found; selecting the newest metrics_summary.csv:")
        for candidate in sorted(complete, key=lambda p: (p / "metrics_summary.csv").stat().st_mtime, reverse=True):
            print(f"  {candidate.resolve()}")
    return chosen


def _plotting_floor(values: np.ndarray) -> tuple[np.ndarray, float | None]:
    """Map exact zero errors to a finite visual floor for logarithmic axes.

    No NaN/Inf values are accepted here. A zero cannot be represented on a log
    axis, so it is shown at half the smallest positive value (or 1e-16 if all
    values are exactly zero). The source CSV is not modified.
    """
    if not np.all(np.isfinite(values)):
        raise DatasetError("A non-finite error value reached the plotting stage.")
    if np.any(values < 0):
        raise DatasetError("Negative error values cannot be plotted on a logarithmic axis.")
    zeros = values == 0.0
    if not np.any(zeros):
        return values.copy(), None
    positive = values[values > 0.0]
    if positive.size:
        floor = max(float(np.min(positive)) * 0.5, np.finfo(float).tiny)
    else:
        floor = 1e-16
    plotted = values.copy()
    plotted[zeros] = floor
    return plotted, floor


def _fixed_and_line_values(
    varied: str,
    line_parameter: str,
    config: dict[str, Any],
) -> tuple[dict[str, float], list[float | int], str, str]:
    base_D = int(config["base_D"])
    base_dt = round(float(config["base_dt"]), 12)
    base_n = int(config["base_N_traj"])

    d_lines, dt_lines, n_lines = _line_values(config)
    if varied == "D":
        x_label = r"MPS bond dimension $D$"
        x_values: list[float | int] = [int(x) for x in config["D_values"]]
        if line_parameter == "dt":
            return {"N_traj": base_n}, dt_lines, x_label, rf"$N_{{\mathrm{{traj}}}}={base_n}$"
        return {"dt_requested": base_dt}, n_lines, x_label, rf"$\Delta t={base_dt:g}$"

    if varied == "dt":
        x_label = r"Time step $\Delta t$"
        x_values = [round(float(x), 12) for x in config["dt_values"]]
        if line_parameter == "D":
            return {"N_traj": base_n}, d_lines, x_label, rf"$N_{{\mathrm{{traj}}}}={base_n}$"
        return {"D": base_D}, n_lines, x_label, rf"$D={base_D}$"

    if varied == "N_traj":
        x_label = r"Number of trajectories $N_{\mathrm{traj}}$"
        x_values = [int(x) for x in config["N_traj_values"]]
        if line_parameter == "dt":
            return {"D": base_D}, dt_lines, x_label, rf"$D={base_D}$"
        return {"dt_requested": base_dt}, d_lines, x_label, rf"$\Delta t={base_dt:g}$"

    raise ValueError(f"Unsupported varied parameter {varied!r}.")


def _get_row(
    row_map: dict[tuple[int, float, int], dict[str, Any]],
    D: int,
    dt: float,
    ntraj: int,
) -> dict[str, Any]:
    key = (int(D), round(float(dt), 12), int(ntraj))
    try:
        return row_map[key]
    except KeyError as exc:
        raise DatasetError(
            f"Missing data point D={key[0]}, dt={key[1]:g}, N_traj={key[2]}."
        ) from exc


def _curve_rows(
    row_map: dict[tuple[int, float, int], dict[str, Any]],
    config: dict[str, Any],
    varied: str,
    line_parameter: str,
    line_value: float | int,
) -> tuple[np.ndarray, list[dict[str, Any]], str, str]:
    d_values, dt_values, n_values = _parameter_values(config)
    base_D = int(config["base_D"])
    base_dt = round(float(config["base_dt"]), 12)
    base_n = int(config["base_N_traj"])

    fixed, _, xlabel, fixed_desc = _fixed_and_line_values(varied, line_parameter, config)
    selected: list[dict[str, Any]] = []

    if varied == "D":
        x_values = d_values
        for x in x_values:
            if line_parameter == "dt":
                selected.append(_get_row(row_map, x, float(line_value), base_n))
            else:
                selected.append(_get_row(row_map, x, base_dt, int(line_value)))
    elif varied == "dt":
        x_values = dt_values
        for x in x_values:
            if line_parameter == "D":
                selected.append(_get_row(row_map, int(line_value), x, base_n))
            else:
                selected.append(_get_row(row_map, base_D, x, int(line_value)))
    else:
        x_values = n_values
        for x in x_values:
            if line_parameter == "dt":
                selected.append(_get_row(row_map, base_D, float(line_value), x))
            else:
                selected.append(_get_row(row_map, int(line_value), base_dt, x))

    x_array = np.asarray(x_values, dtype=float)
    if x_array.size == 0 or not np.all(np.isfinite(x_array)) or np.any(x_array <= 0):
        raise DatasetError(f"Invalid x-axis values for {varied} plot.")
    if len(selected) != len(x_array):
        raise DatasetError("Internal plot selection error: not every x value has a data row.")
    return x_array, selected, xlabel, fixed_desc


def _line_label(line_parameter: str, line_value: float | int) -> str:
    if line_parameter == "dt":
        return rf"$\Delta t={float(line_value):g}$"
    if line_parameter == "D":
        return rf"$D={int(line_value)}$"
    return rf"$N_{{\mathrm{{traj}}}}={int(line_value)}$"


def _draw_one_plot(
    row_map: dict[tuple[int, float, int], dict[str, Any]],
    config: dict[str, Any],
    varied: str,
    line_parameter: str,
    line_values: list[float | int],
    col_main: str,
    col_n2: str,
    norm_label: str,
    output_path: Path,
) -> plt.Figure:
    main_N = int(config["N"])
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    any_zero = False

    if not line_values:
        plt.close(fig)
        raise DatasetError(f"No line values were configured for {varied} vs {line_parameter}.")

    for index, line_value in enumerate(line_values):
        x, selected, xlabel, fixed_desc = _curve_rows(
            row_map, config, varied, line_parameter, line_value
        )
        y_main_raw = np.asarray([r[col_main] for r in selected], dtype=float)
        y_n2_raw = np.asarray([r[col_n2] for r in selected], dtype=float)

        if not np.all(np.isfinite(y_main_raw)) or not np.all(np.isfinite(y_n2_raw)):
            plt.close(fig)
            raise DatasetError(
                f"Non-finite values found in {col_main} or {col_n2} while plotting "
                f"{varied} with {line_parameter}={line_value}."
            )

        y_main, floor_main = _plotting_floor(y_main_raw)
        y_n2, floor_n2 = _plotting_floor(y_n2_raw)
        any_zero = any_zero or floor_main is not None or floor_n2 is not None
        color = colors[index % len(colors)]
        line_label = _line_label(line_parameter, line_value)

        ax.plot(
            x, y_main,
            color=color, linestyle="-", marker="o", linewidth=2.0,
            markersize=6, label=rf"$N={main_N}$, {line_label}",
        )
        if main_N != 2:
            ax.plot(
                x, y_n2,
                color=color, linestyle="--", marker="s", linewidth=1.7,
                markersize=5.5, alpha=0.9, label=rf"$N=2$, {line_label}",
            )

    _, _, xlabel, fixed_desc = _fixed_and_line_values(
        varied, line_parameter, config
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(rf"Maximum sampled {norm_label}")
    ax.set_title(
        f"Error vs. {varied}\nFixed: {fixed_desc}; initial={config.get('initial', 'unknown')}"
    )
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(fontsize=8.0, ncol=2, frameon=True)
    if any_zero:
        ax.text(
            0.01, 0.015,
            "Exact zero values are displayed at a finite plotting floor on the log axis.",
            transform=ax.transAxes, fontsize=7.5, ha="left", va="bottom",
        )
    fig.tight_layout()
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    return fig


def _plot_time_vs_error(rows: list[dict[str, Any]], output_path: Path) -> bool:
    """Create an optional calculation-time vs L1 error figure if timing exists."""
    time_key = "calc_time_s" if all("calc_time_s" in r for r in rows) else "simulation_time_s"
    if not all(time_key in r for r in rows):
        return False

    times = np.asarray([_as_float(r[time_key], time_key, i + 2) for i, r in enumerate(rows)])
    errors = np.asarray([r["max_norm_1"] for r in rows], dtype=float)
    if np.any(times <= 0):
        raise DatasetError(f"{time_key} must be positive for a logarithmic time axis.")
    errors_plot, _ = _plotting_floor(errors)

    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.scatter(times, errors_plot, s=42, alpha=0.8, label="All sweep configurations")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Calculation time (s)")
    ax.set_ylabel(r"Maximum sampled $\|\rho_{\mathrm{exact}}-\rho_{\mathrm{MPS}}\|_1$")
    ax.set_title("Calculation time vs. L1 error")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return True


def plot_dataset(dataset_dir: Path, output_subdir: str = "plots") -> Path:
    dataset_dir = dataset_dir.expanduser().resolve()
    config = _read_config(dataset_dir)
    rows = _read_csv(dataset_dir)
    row_map = _validate_dataset(config, rows, dataset_dir)
    output_dir = dataset_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    d_lines, dt_lines, n_lines = _line_values(config)
    plot_specs = (
        ("vs_D_lines_dt", "D", "dt", dt_lines),
        ("vs_D_lines_Ntraj", "D", "N_traj", n_lines),
        ("vs_dt_lines_D", "dt", "D", d_lines),
        ("vs_dt_lines_Ntraj", "dt", "N_traj", n_lines),
        ("vs_Ntraj_lines_dt", "N_traj", "dt", dt_lines),
        ("vs_Ntraj_lines_D", "N_traj", "D", d_lines),
    )

    print(f"Dataset: {dataset_dir}")
    print(f"Validated {len(rows)} complete parameter combinations; no non-finite plotted values.")
    generated: list[Path] = []

    for norm_tag, norm_label, col_main, col_n2 in NORM_SPECS:
        combined_path = output_dir / f"all_6_plots_{norm_tag}.pdf"
        with PdfPages(combined_path) as pdf:
            for slug, varied, line_parameter, line_values in plot_specs:
                output_path = output_dir / f"{norm_tag}_{slug}.pdf"
                fig = _draw_one_plot(
                    row_map=row_map,
                    config=config,
                    varied=varied,
                    line_parameter=line_parameter,
                    line_values=line_values,
                    col_main=col_main,
                    col_n2=col_n2,
                    norm_label=norm_label,
                    output_path=output_path,
                )
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                generated.append(output_path)
                print(f"Saved: {output_path.name}")
        generated.append(combined_path)
        print(f"Saved: {combined_path.name}")

    time_plot = output_dir / "time_vs_error.pdf"
    if _plot_time_vs_error(rows, time_plot):
        generated.append(time_plot)
        print(f"Saved: {time_plot.name}")

    manifest = {
        "dataset": str(dataset_dir),
        "rows_validated": len(rows),
        "expected_rows": config.get("total_unique_simulations", len(rows)),
        "generated_pdfs": [p.name for p in generated],
        "all_plotted_values_finite": True,
        "zero_error_rendering": "exact zeros are shown at a finite plotting floor on log axes",
    }
    (output_dir / "plot_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nFinished. Generated {len(generated)} PDF figure(s) in {output_dir}")
    return output_dir


def main(
    argv: list[str] | None = None,
    *,
    dataset_dir: str | Path | None = None,
    output_root: str | Path = "pair_loss_parameter_sweep",
    run_if_missing: bool = False,
    output_subdir: str = "plots",
) -> int:
    """CLI entry point and backwards-compatible programmatic entry point.

    The sweep script imports this module and calls main(dataset_dir=...,
    output_root=..., run_if_missing=False), so those keyword arguments are
    intentionally supported in addition to command-line execution.
    """
    if dataset_dir is not None:
        try:
            selected = Path(dataset_dir).expanduser()
            if not selected.is_dir():
                raise DatasetError(f"Dataset directory does not exist: {selected.resolve()}")
            plot_dataset(selected, output_subdir=output_subdir)
            return 0
        except DatasetError as exc:
            print(f"\nPLOTTING ABORTED: {exc}", file=sys.stderr)
            return 2

    parser = argparse.ArgumentParser(
        description="Generate complete, NaN-safe convergence plots from a pair-loss sweep."
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=None,
        help="Exact folder containing sweep_config.json and metrics_summary.csv.",
    )
    parser.add_argument(
        "--root", type=Path, default=Path(output_root),
        help="Sweep root used only when --dataset-dir is not supplied.",
    )
    parser.add_argument(
        "--output-subdir", default=output_subdir,
        help="Output folder inside the dataset (default: plots).",
    )
    args = parser.parse_args(argv)

    try:
        if args.dataset_dir is not None:
            selected = args.dataset_dir
            if not selected.is_dir():
                raise DatasetError(f"Dataset directory does not exist: {selected.resolve()}")
        else:
            selected = _choose_dataset(args.root.expanduser())
        plot_dataset(selected, output_subdir=args.output_subdir)
        return 0
    except DatasetError as exc:
        print(f"\nPLOTTING ABORTED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
