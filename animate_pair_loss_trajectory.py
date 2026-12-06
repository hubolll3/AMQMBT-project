#!/usr/bin/env python3
"""
Animate one MPS quantum trajectory saved by simulate_pair_loss_mps.py.

The animation is reconstructed from the saved MPS tensors; no simulation is
rerun and no dense 4**N state vector is constructed.

Panels:
  1. Local probabilities of |0>, |up>, |down>, |up down> at each site.
  2. Local magnetization <S_i^z>.
  3. Spin-correlation matrix <S_i . S_j>.
  4. Conditioning-probability matrix <Pi_i^(1) Pi_j^(1)>.

Pair-loss events in the selected trajectory are marked at their jump sites.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter


# Local basis: |0>, |up>, |down>, |up down>.
I4 = np.eye(4, dtype=np.complex128)
CUP = np.zeros((4, 4), dtype=np.complex128)
CUP[0, 1] = 1.0
CUP[2, 3] = 1.0
CDN = np.zeros((4, 4), dtype=np.complex128)
CDN[0, 2] = 1.0
CDN[1, 3] = -1.0

NUP = CUP.conj().T @ CUP
NDN = CDN.conj().T @ CDN
DOUB = NUP @ NDN
SZ = 0.5 * (NUP - NDN)
SP = CUP.conj().T @ CDN
SM = CDN.conj().T @ CUP
PSINGLE = NUP + NDN - 2.0 * DOUB

P_EMPTY = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
P_UP = np.diag([0.0, 1.0, 0.0, 0.0]).astype(np.complex128)
P_DOWN = np.diag([0.0, 0.0, 1.0, 0.0]).astype(np.complex128)
P_DOUB = np.diag([0.0, 0.0, 0.0, 1.0]).astype(np.complex128)


def expect_mps(A: list[np.ndarray], operators: dict[int, np.ndarray]) -> float:
    """Expectation of local operators on an MPS using transfer contractions."""
    environment = np.ones((1, 1), dtype=np.complex128)
    for site, tensor in enumerate(A):
        operator = operators.get(site, I4)
        environment = np.einsum(
            "ab,asr,st,btu->ru",
            environment,
            tensor.conj(),
            operator,
            tensor,
            optimize=True,
        )
    return float(environment[0, 0].real)


def restore_mps(flat, shapes, offsets) -> list[np.ndarray]:
    """Restore all site tensors for one saved time step."""
    tensors = []
    for site in range(len(shapes)):
        lo = int(offsets[site])
        hi = int(offsets[site + 1])
        shape = tuple(int(x) for x in shapes[site])
        tensors.append(flat[lo:hi].reshape(shape).copy())
    return tensors


def calculate_frame_data(A: list[np.ndarray]):
    """Calculate single-site probabilities and two-site observables."""
    N = len(A)
    local_probabilities = np.zeros((N, 4), dtype=float)
    local_sz = np.zeros(N, dtype=float)
    single_probability = np.zeros(N, dtype=float)

    projectors = [P_EMPTY, P_UP, P_DOWN, P_DOUB]
    for site in range(N):
        for state, projector in enumerate(projectors):
            local_probabilities[site, state] = max(
                0.0, expect_mps(A, {site: projector})
            )
        local_sz[site] = expect_mps(A, {site: SZ})
        single_probability[site] = (
            local_probabilities[site, 1] + local_probabilities[site, 2]
        )

    spin_correlation = np.zeros((N, N), dtype=float)
    conditioning_probability = np.zeros((N, N), dtype=float)

    for i in range(N):
        spin_correlation[i, i] = 0.75 * single_probability[i]
        conditioning_probability[i, i] = single_probability[i]
        for j in range(i + 1, N):
            p_ij = expect_mps(A, {i: PSINGLE, j: PSINGLE})
            c_ij = expect_mps(A, {i: SZ, j: SZ})
            c_ij += 0.5 * expect_mps(A, {i: SP, j: SM})
            c_ij += 0.5 * expect_mps(A, {i: SM, j: SP})
            spin_correlation[i, j] = spin_correlation[j, i] = c_ij
            conditioning_probability[i, j] = (
                conditioning_probability[j, i]
            ) = p_ij

    particle_number = float(
        np.sum(
            local_probabilities[:, 1]
            + local_probabilities[:, 2]
            + 2.0 * local_probabilities[:, 3]
        )
    )
    s2_total = float(np.sum(spin_correlation))

    return (
        local_probabilities,
        local_sz,
        spin_correlation,
        conditioning_probability,
        particle_number,
        s2_total,
    )


def find_dataset(dataset_dir=None) -> Path:
    if dataset_dir is not None:
        selected = Path(dataset_dir).expanduser()
        if not selected.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {selected}")
        return selected

    root = Path("pair_loss_datasets")
    candidates = [
        path for path in root.glob("pairloss_*")
        if path.is_dir() and list(path.glob("*_metadata.json"))
    ]
    if not candidates:
        raise FileNotFoundError(
            "No simulation dataset found in ./pair_loss_datasets. "
            "Set DATASET_DIR near the bottom of this script."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def event_indices_by_frame(times, event_times, event_sites):
    """Map midpoint jump times to the first saved frame after each jump."""
    events = [[] for _ in range(len(times))]
    for event_time, event_site in zip(event_times, event_sites):
        if not np.isfinite(event_time) or event_site < 0:
            continue
        frame = int(np.searchsorted(times, event_time, side="left"))
        frame = min(max(frame, 1), len(times) - 1)
        events[frame].append(int(event_site))
    return events


def animate_trajectory(
    dataset_dir=None,
    trajectory_index=0,
    fps=8,
    frame_stride=1,
    output_format="gif",
    output_dir=None,
):
    """Create a GIF or MP4 of a selected, already-simulated trajectory.

    trajectory_index is zero-based: 0 means the first trajectory.
    output_format may be 'gif' or 'mp4'.
    """
    if trajectory_index < 0:
        raise ValueError("trajectory_index must be nonnegative.")
    if fps < 1 or frame_stride < 1:
        raise ValueError("fps and frame_stride must be positive.")

    dataset_dir = find_dataset(dataset_dir)
    metadata_files = list(dataset_dir.glob("*_metadata.json"))
    if not metadata_files:
        raise FileNotFoundError(f"No metadata JSON found in {dataset_dir}")

    with metadata_files[0].open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    N = int(metadata["N"])
    n_traj = int(metadata["N_traj"])
    initial = metadata["initial_condition"]
    if trajectory_index >= n_traj:
        raise IndexError(
            f"Trajectory index {trajectory_index} is out of range; "
            f"valid indices are 0 to {n_traj - 1}."
        )

    state_file = (
        dataset_dir
        / f"pairloss_{initial}_N{N}_traj{trajectory_index:05d}_states.npz"
    )
    if not state_file.is_file():
        raise FileNotFoundError(f"Trajectory state file not found: {state_file}")

    jump_file = dataset_dir / metadata["jump_log_file"]
    if not jump_file.is_file():
        raise FileNotFoundError(f"Jump log not found: {jump_file}")

    with np.load(jump_file, allow_pickle=False) as jump_data:
        times = jump_data["times"].astype(float)
        cumulative_events = jump_data["loss_events_cumulative"][trajectory_index]
        event_times = jump_data["jump_event_times"][trajectory_index]
        event_sites = jump_data["jump_event_sites"][trajectory_index]

    print(f"Loading trajectory {trajectory_index} from {dataset_dir}")
    frame_data = []
    with np.load(state_file, allow_pickle=False) as saved:
        saved_times = saved["times"].astype(float)
        if len(saved_times) != len(times) or not np.allclose(saved_times, times):
            raise ValueError("Trajectory state times do not match the jump-log times.")

        flat = saved["tensors"]
        shapes = saved["tensor_shapes"]
        offsets = saved["tensor_offsets"]

        for frame in range(len(times)):
            A = restore_mps(flat, shapes[frame], offsets[frame])
            frame_data.append(calculate_frame_data(A))
            if (frame + 1) % max(1, min(50, len(times))) == 0 or frame + 1 == len(times):
                print(f"  processed frame {frame + 1}/{len(times)}")

    local_prob = np.asarray([item[0] for item in frame_data])
    local_sz = np.asarray([item[1] for item in frame_data])
    spin_corr = np.asarray([item[2] for item in frame_data])
    cond_prob = np.asarray([item[3] for item in frame_data])
    particle_number = np.asarray([item[4] for item in frame_data])
    s2_total = np.asarray([item[5] for item in frame_data])

    events_at_frame = event_indices_by_frame(times, event_times, event_sites)
    frame_indices = list(range(0, len(times), frame_stride))
    if frame_indices[-1] != len(times) - 1:
        frame_indices.append(len(times) - 1)

    sites = np.arange(N)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    ax_prob, ax_sz = axes[0]
    ax_corr, ax_cond = axes[1]

    # Panel 1: local reduced-state probabilities. These are probabilities,
    # not a sampled classical configuration of the chain.
    probability_labels = ["Empty", r"$|\uparrow\rangle$", r"$|\downarrow\rangle$", "Doublon"]
    probability_colors = ["#b9c0c9", "#3977b7", "#d65a52", "#d9a441"]
    bottoms = np.zeros(N, dtype=float)
    probability_bars = []
    for state in range(4):
        bars = ax_prob.bar(
            sites,
            local_prob[0, :, state],
            bottom=bottoms.copy(),
            width=0.72,
            color=probability_colors[state],
            edgecolor="white",
            linewidth=0.5,
            label=probability_labels[state],
        )
        probability_bars.append(bars)
        bottoms += local_prob[0, :, state]
    ax_prob.set(
        xlabel="Site",
        ylabel="Local-state probability",
        title="Local Fock-state probabilities",
        xticks=sites,
        ylim=(0.0, 1.18),
    )
    ax_prob.legend(fontsize=8, ncol=2, loc="upper right")
    ax_prob.grid(axis="y", alpha=0.2)
    jump_marker = ax_prob.scatter([], [], marker="*", s=150, color="black", zorder=10)

    # Panel 2: local magnetization.
    sz_bars = ax_sz.bar(
        sites,
        local_sz[0],
        width=0.72,
        color=["#3977b7" if value >= 0 else "#d65a52" for value in local_sz[0]],
        edgecolor="white",
    )
    ax_sz.axhline(0.0, color="black", linewidth=0.8)
    ax_sz.set(
        xlabel="Site",
        ylabel=r"$\langle S_i^z\rangle$",
        title="Local magnetization",
        xticks=sites,
        ylim=(-0.55, 0.55),
    )
    ax_sz.grid(axis="y", alpha=0.2)

    # Panel 3: spin correlations for this trajectory.
    corr_image = ax_corr.imshow(
        spin_corr[0],
        origin="lower",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-0.75,
        vmax=0.75,
        aspect="equal",
    )
    ax_corr.set(
        xlabel="Site j",
        ylabel="Site i",
        title=r"Spin correlations $\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$",
        xticks=sites,
        yticks=sites,
    )
    fig.colorbar(corr_image, ax=ax_corr, fraction=0.046, pad=0.04)

    # Panel 4: probability that both sites are singly occupied.
    cond_image = ax_cond.imshow(
        cond_prob[0],
        origin="lower",
        interpolation="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    ax_cond.set(
        xlabel="Site j",
        ylabel="Site i",
        title=r"Conditioning probability $\langle\Pi_i^{(1)}\Pi_j^{(1)}\rangle$",
        xticks=sites,
        yticks=sites,
    )
    fig.colorbar(cond_image, ax=ax_cond, fraction=0.046, pad=0.04)

    title = fig.suptitle("", fontsize=13)
    event_note = fig.text(0.5, 0.015, "", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))

    def update(animation_frame):
        index = frame_indices[animation_frame]
        current_prob = local_prob[index]
        for state, bars in enumerate(probability_bars):
            bottom = np.sum(current_prob[:, :state], axis=1) if state else np.zeros(N)
            for site, bar in enumerate(bars):
                bar.set_height(current_prob[site, state])
                bar.set_y(bottom[site])

        current_sz = local_sz[index]
        for site, bar in enumerate(sz_bars):
            bar.set_height(current_sz[site])
            bar.set_color("#3977b7" if current_sz[site] >= 0 else "#d65a52")

        corr_image.set_data(spin_corr[index])
        cond_image.set_data(cond_prob[index])

        jumped_sites = events_at_frame[index]
        if jumped_sites:
            jump_marker.set_offsets(
                np.column_stack(
                    [np.asarray(jumped_sites, dtype=float), np.full(len(jumped_sites), 1.105)]
                )
            )
            event_text = "Pair-loss event(s) in this step at site(s): " + ", ".join(
                str(site) for site in jumped_sites
            )
        else:
            jump_marker.set_offsets(np.empty((0, 2)))
            event_text = "No pair-loss event in this time interval"

        time = times[index]
        count = int(cumulative_events[index])
        title.set_text(
            f"{initial.capitalize()} trajectory {trajectory_index} | "
            f"t = {time:.4f} | pair-loss events = {count} | "
            f"particles = {particle_number[index]:.3f} | "
            f"$\\langle S_{{\\rm tot}}^2\\rangle$ = {s2_total[index]:.4f}"
        )
        event_note.set_text(event_text)
        return (
            *[bar for group in probability_bars for bar in group],
            *sz_bars,
            corr_image,
            cond_image,
            jump_marker,
            title,
            event_note,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=1000.0 / fps,
        blit=False,
        repeat=True,
    )

    output_dir = Path(output_dir) if output_dir is not None else dataset_dir / "animations"
    output_dir.mkdir(parents=True, exist_ok=True)
    extension = output_format.lower().lstrip(".")
    filename = (
        f"trajectory_{trajectory_index:05d}_{initial}_N{N}_"
        f"{len(frame_indices)}frames.{extension}"
    )
    output_path = output_dir / filename

    if extension == "gif":
        animation.save(output_path, writer=PillowWriter(fps=fps), dpi=110)
    elif extension == "mp4":
        if not matplotlib.animation.writers.is_available("ffmpeg"):
            raise RuntimeError(
                "MP4 output requires FFmpeg. Use output_format='gif' instead, "
                "or install FFmpeg and add it to PATH."
            )
        animation.save(
            output_path,
            writer=FFMpegWriter(fps=fps, bitrate=1800),
            dpi=140,
        )
    else:
        raise ValueError("output_format must be 'gif' or 'mp4'.")

    plt.close(fig)
    print(f"Animation saved to: {output_path.resolve()}")
    return output_path


if __name__ == "__main__":
    # Edit these values and press Run. Trajectory indices are zero-based.
    DATASET_DIR = None          # None selects the latest run in pair_loss_datasets/
    TRAJECTORY_INDEX = 0        # 0 = first trajectory, 1 = second, ...
    FPS = 8
    FRAME_STRIDE = 1            # 1 = every saved time step; 2 = every second step
    OUTPUT_FORMAT = "gif"       # "gif" or "mp4"
    OUTPUT_DIR = None           # None saves to DATASET_DIR/animations/

    animate_trajectory(
        dataset_dir=DATASET_DIR,
        trajectory_index=TRAJECTORY_INDEX,
        fps=FPS,
        frame_stride=FRAME_STRIDE,
        output_format=OUTPUT_FORMAT,
        output_dir=OUTPUT_DIR,
    )
