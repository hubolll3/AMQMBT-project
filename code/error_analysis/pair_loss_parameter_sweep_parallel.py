#!/usr/bin/env python3
"""
Full Exact Lindblad vs. MPS Quantum Trajectories Parameter Sweep & Diagnostics.

Runs the parameter convergence sweep across D, dt, and N_traj around a base
configuration, computes exact Lindblad and MPS trajectory ensemble density
matrices, evaluates matrix-norm errors (||rho_exact - rho_MPS||_1,
||rho_exact - rho_MPS||_2, and ||rho_exact - rho_MPS||_F) for both main N
and two-site N=2, tracks no-jump infidelity and per-run timing, saves sweep
outputs (sweep_config.json, metrics_summary.csv, timeseries_*.csv), and saves
plots exclusively as PDFs (.pdf).
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.sparse import coo_matrix, csr_matrix, identity, kron
from scipy.sparse.linalg import expm_multiply


# Local basis: 0=empty, 1=up, 2=down, 3=up-down
d = 4
I4 = np.eye(d, dtype=complex)
CUP = np.zeros((d, d), complex); CUP[0, 1] = 1.0; CUP[2, 3] = 1.0
CDN = np.zeros((d, d), complex); CDN[0, 2] = 1.0; CDN[1, 3] = -1.0
NUP, NDN = CUP.conj().T @ CUP, CDN.conj().T @ CDN
DOUB = NUP @ NDN
NLOC = NUP + NDN
PAR = np.diag([1.0, -1.0, -1.0, 1.0]).astype(complex)
SZ = 0.5 * (NUP - NDN)
SP = CUP.conj().T @ CDN
SM = CDN.conj().T @ CUP
PSINGLE = NUP + NDN - 2.0 * DOUB
JLOC = CDN @ CUP


def mask_to_index(mask: int, N: int) -> int:
    idx = 0
    for i in range(N):
        idx = 4 * idx + ((mask >> (2 * i)) & 3)
    return idx


def index_to_mask(idx: int, N: int) -> int:
    mask = 0
    for i in range(N):
        mask |= ((idx // (4 ** (N - 1 - i))) % 4) << (2 * i)
    return mask


def annihilator(N: int, mode: int) -> csr_matrix:
    dim = 4**N
    rows, cols, vals = [], [], []
    lower = (1 << mode) - 1
    for col in range(dim):
        bits = index_to_mask(col, N)
        if (bits >> mode) & 1:
            rows.append(mask_to_index(bits ^ (1 << mode), N))
            cols.append(col)
            vals.append(-1.0 if (bits & lower).bit_count() % 2 else 1.0)
    return coo_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=complex).tocsr()


def initial_dense(N: int, kind: str) -> np.ndarray:
    psi = np.zeros(4**N, dtype=complex)
    kind_norm = str(kind).lower()
    if kind_norm == "neel":
        local = [1 if i % 2 == 0 else 2 for i in range(N)]
        idx = 0
        for s in local:
            idx = 4 * idx + s
        psi[idx] = 1.0
    elif kind_norm in ("singlet", "singlet_product"):
        if N % 2:
            raise ValueError("singlet initial state requires even N")
        terms = [(1.0 + 0.0j, [])]
        for _ in range(N // 2):
            terms = (
                [(a / np.sqrt(2.0), ss + [1, 2]) for a, ss in terms]
                + [(-a / np.sqrt(2.0), ss + [2, 1]) for a, ss in terms]
            )
        for amp, ss in terms:
            idx = 0
            for s in ss:
                idx = 4 * idx + s
            psi[idx] += amp
    elif kind_norm in ("triplet", "triplet_product"):
        if N % 2:
            raise ValueError("triplet initial state requires even N")
        terms = [(1.0 + 0.0j, [])]
        for _ in range(N // 2):
            terms = (
                [(a / np.sqrt(2.0), ss + [1, 2]) for a, ss in terms]
                + [(a / np.sqrt(2.0), ss + [2, 1]) for a, ss in terms]
            )
        for amp, ss in terms:
            idx = 0
            for s in ss:
                idx = 4 * idx + s
            psi[idx] += amp
    else:
        raise ValueError(f"Unsupported initial condition: {kind}")
    return psi / np.linalg.norm(psi)


def build_exact(N: int, t: float, U: float, gamma: float):
    dim = 4**N
    c = [annihilator(N, m) for m in range(2 * N)]
    cd = [x.getH().tocsr() for x in c]
    n = [(cd[m] @ c[m]).tocsr() for m in range(2 * N)]
    I = identity(dim, format="csr", dtype=complex)
    H = csr_matrix((dim, dim), dtype=complex)
    for i in range(N - 1):
        for s in (0, 1):
            a, b = 2 * i + s, 2 * (i + 1) + s
            H += -t * (cd[a] @ c[b] + cd[b] @ c[a])
    for i in range(N):
        H += U * ((n[2 * i] - 0.5 * I) @ (n[2 * i + 1] - 0.5 * I))
    H = H.tocsr()
    jumps = [(np.sqrt(2.0 * gamma) * (c[2 * i + 1] @ c[2 * i])).tocsr() for i in range(N)]
    Q = csr_matrix((dim, dim), dtype=complex)
    for J in jumps:
        Q += J.getH() @ J
    Heff = (H - 0.5j * Q).tocsr()
    L = -1j * (kron(I, H, format="csr") - kron(H.transpose(), I, format="csr"))
    for J in jumps:
        q = (J.getH() @ J).tocsr()
        L += kron(J.conjugate(), J, format="csr")
        L += -0.5 * kron(I, q, format="csr") - 0.5 * kron(q.transpose(), I, format="csr")
    return H, jumps, Heff, L, c, n


def exact_observable_ops(N, c, n):
    dim = 4**N
    zero = csr_matrix((dim, dim), dtype=complex)
    sz, sp, sm, ps, doubles = [], [], [], [], []
    for i in range(N):
        nu, nd = n[2 * i], n[2 * i + 1]
        sz.append(0.5 * (nu - nd))
        sp.append(c[2 * i].getH() @ c[2 * i + 1])
        sm.append(c[2 * i + 1].getH() @ c[2 * i])
        ps.append(nu + nd - 2.0 * (nu @ nd))
        doubles.append(nu @ nd)
    nt = sum(n, zero).tocsr()
    dtot = sum(doubles, zero).tocsr()
    bonds = []
    for i in range(N - 1):
        j = i + 1
        sd = (sz[i] @ sz[j] + 0.5 * (sp[i] @ sm[j] + sm[i] @ sp[j])).tocsr()
        st = (-(sz[i] @ sz[j])).tocsr()
        po = (ps[i] @ ps[j]).tocsr()
        bonds.append((sd, st, po, (po @ sd).tocsr()))
    return nt, dtot, bonds


def tr_op(rho, O):
    return float(np.trace(rho @ O.toarray()).real)


def measure_rho(rho, ops, N):
    nt, dtot, bonds = ops
    s, z, p, num = [], [], [], []
    for sd, st, po, psd in bonds:
        s.append(tr_op(rho, sd))
        z.append(tr_op(rho, st))
        p.append(tr_op(rho, po))
        num.append(tr_op(rho, psd))
    pbar = float(np.mean(p))
    nbar = float(np.mean(num))
    return {
        "density": tr_op(rho, nt) / N,
        "doublon": tr_op(rho, dtot) / N,
        "spin_nn": float(np.mean(s)),
        "staggered_sz": float(np.mean(z)),
        "occ_prob": pbar,
        "occ_num": nbar,
        "occ_cond_spin": nbar / pbar if pbar > 1e-14 else np.nan,
    }


def solve_exact_full(N, t, U, gamma, initial, times):
    _, _, Heff, L, c, n = build_exact(N, t, U, gamma)
    ops = exact_observable_ops(N, c, n)
    psi0 = initial_dense(N, initial)
    rho0 = np.outer(psi0, psi0.conj())
    dim = 4**N

    n_samples = min(9, len(times))
    sample_indices = sorted(
        set(np.round(np.linspace(0, len(times) - 1, n_samples)).astype(int).tolist())
    )
    sample_set = set(sample_indices)

    rv = expm_multiply(
        L, rho0.reshape(-1, order="F"),
        start=0.0, stop=float(times[-1]), num=len(times), endpoint=True
    )
    keys = ["density", "doublon", "spin_nn", "staggered_sz", "occ_prob", "occ_num", "occ_cond_spin"]
    obs = {k: np.zeros(len(times), dtype=float) for k in keys}
    snaps = {}

    for k, v in enumerate(rv):
        rho = v.reshape((dim, dim), order="F")
        rho = 0.5 * (rho + rho.conj().T)
        tr = float(np.trace(rho).real)
        if abs(tr) > 1e-14:
            rho = rho / tr
        m = measure_rho(rho, ops, N)
        for key in keys:
            obs[key][k] = m[key]
        if k in sample_set:
            snaps[k] = rho.copy()

    psi_nj = expm_multiply(
        -1j * Heff, psi0,
        start=0.0, stop=float(times[-1]), num=len(times), endpoint=True
    )
    return obs, snaps, psi_nj, sample_indices


def initial_mps(N: int, kind: str):
    kind_norm = str(kind).lower()
    if kind_norm == "neel":
        return [
            np.eye(4, dtype=complex)[1 if i % 2 == 0 else 2].reshape(1, 4, 1).copy()
            for i in range(N)
        ]
    if kind_norm in ("singlet", "singlet_product", "triplet", "triplet_product"):
        if N % 2:
            raise ValueError("Pair-product initial state requires even N")
        M = np.zeros((4, 4), dtype=complex)
        if kind_norm in ("singlet", "singlet_product"):
            M[1, 2] = 1.0 / np.sqrt(2.0)
            M[2, 1] = -1.0 / np.sqrt(2.0)
        else:
            M[1, 2] = 1.0 / np.sqrt(2.0)
            M[2, 1] = 1.0 / np.sqrt(2.0)
        u, s, vh = np.linalg.svd(M, full_matrices=False)
        keep = int(np.sum(s > 1e-14))
        out = []
        for _ in range(N // 2):
            out.append(u[:, :keep].reshape(1, 4, keep).copy())
            out.append((s[:keep, None] * vh[:keep]).reshape(keep, 4, 1).copy())
        return out
    raise ValueError(f"Unsupported initial condition: {kind}")


def copy_mps(A):
    return [x.copy() for x in A]


def norm2_mps(A):
    E = np.ones((1, 1), dtype=complex)
    for a in A:
        E = np.einsum("ab,asr,bsu->ru", E, a.conj(), a, optimize=True)
    return max(0.0, float(E[0, 0].real))


def normalize_mps(A):
    q = norm2_mps(A)
    if q < 1e-15:
        raise FloatingPointError("MPS norm became zero")
    A[0] /= np.sqrt(q)
    return q


def to_dense_mps(A):
    x = A[0][0, :, :]
    for a in A[1:]:
        x = np.tensordot(x, a, axes=([-1], [0]))
    return np.asarray(x[..., 0]).reshape(-1, order="C")


def expect_mps(A, ops):
    E = np.ones((1, 1), dtype=complex)
    for i, a in enumerate(A):
        O = ops.get(i, I4)
        E = np.einsum("ab,asr,st,btu->ru", E, a.conj(), O, a, optimize=True)
    return float(E[0, 0].real)


def canon_left(A, bond):
    for i in range(bond):
        x = A[i]
        dl, dp, dr = x.shape
        q, r = np.linalg.qr(x.reshape(dl * dp, dr), mode="reduced")
        rank = q.shape[1]
        A[i] = q.reshape(dl, dp, rank)
        A[i + 1] = np.einsum("ab,bsd->asd", r, A[i + 1], optimize=True)


def canon_right(A, bond):
    for i in range(len(A) - 1, bond + 1, -1):
        x = A[i]
        dl, dp, dr = x.shape
        q, r = np.linalg.qr(x.reshape(dl, dp * dr).T, mode="reduced")
        rank = q.shape[1]
        A[i] = q.T.reshape(rank, dp, dr)
        A[i - 1] = np.einsum("asb,br->asr", A[i - 1], r.T, optimize=True)


def one_site_mps(A, i, O):
    A[i] = np.einsum("st,atb->asb", O, A[i], optimize=True)


def two_site_gate(A, bond, G, D, cut):
    canon_left(A, bond)
    canon_right(A, bond)
    a, b = A[bond], A[bond + 1]
    dl, dp, db = a.shape
    db2, dp2, dr = b.shape
    if db != db2 or dp != dp2:
        raise RuntimeError("MPS bond mismatch")
    theta = np.einsum("asb,btc->astc", a, b, optimize=True)
    theta = np.einsum("uvst,lstr->luvr", G.reshape(dp, dp, dp, dp), theta, optimize=True)
    M = theta.reshape(dl * dp, dp * dr)
    u, s, vh = np.linalg.svd(M, full_matrices=False)
    if len(s) == 0 or s[0] < 1e-15:
        raise FloatingPointError("Zero SVD tensor")
    total = float(np.sum(s * s))
    keep_cut = max(1, int(np.sum(s > cut * s[0])))
    keep = min(D, keep_cut)
    retained = float(np.sum(s[:keep] ** 2))
    dw = max(0.0, float(1.0 - retained / max(total, 1e-300)))
    A[bond] = u[:, :keep].reshape(dl, dp, keep)
    right = s[:keep, None] * vh[:keep]
    if retained > 0:
        right *= np.sqrt(total / retained)
    A[bond + 1] = right.reshape(keep, dp, dr)
    return dw


def local_hams(t: float, U: float, gamma: float):
    hloc = np.diag([U / 4.0, -U / 4.0, -U / 4.0, U / 4.0 - 1j * gamma]).astype(complex)
    forward = np.kron(CUP.conj().T @ PAR, CUP) + np.kron(CDN.conj().T @ PAR, CDN)
    hb = -t * (forward + forward.conj().T)
    return hloc, hb


def make_gates(hloc, hb, dt):
    return expm(-1j * hloc * dt / 2.0), expm(-1j * hb * dt / 2.0), expm(-1j * hb * dt)


def tebd_step(A, gates, D, cut):
    gl, ge, go = gates
    discarded = []
    for i in range(len(A)):
        one_site_mps(A, i, gl)
    for b in range(0, len(A) - 1, 2):
        discarded.append(two_site_gate(A, b, ge, D, cut))
    for b in range(1, len(A) - 1, 2):
        discarded.append(two_site_gate(A, b, go, D, cut))
    for b in range(0, len(A) - 1, 2):
        discarded.append(two_site_gate(A, b, ge, D, cut))
    for i in range(len(A)):
        one_site_mps(A, i, gl)
    return discarded


def spin_dot_mps(A, i, j, project=False):
    pi = PSINGLE if project else I4
    pj = PSINGLE if project else I4
    x = expect_mps(A, {i: pi @ SZ, j: pj @ SZ})
    x += 0.5 * expect_mps(A, {i: pi @ SP, j: pj @ SM})
    x += 0.5 * expect_mps(A, {i: pi @ SM, j: pj @ SP})
    return x


def measure_mps(A):
    N = len(A)
    dens = sum(expect_mps(A, {i: NLOC}) for i in range(N)) / N
    doub = sum(expect_mps(A, {i: DOUB}) for i in range(N)) / N
    spin, stag, occ, num = [], [], [], []
    for i in range(N - 1):
        j = i + 1
        spin.append(spin_dot_mps(A, i, j))
        stag.append(-expect_mps(A, {i: SZ, j: SZ}))
        occ.append(expect_mps(A, {i: PSINGLE, j: PSINGLE}))
        num.append(spin_dot_mps(A, i, j, project=True))
    p = float(np.mean(occ))
    n = float(np.mean(num))
    return {
        "density": dens,
        "doublon": doub,
        "spin_nn": float(np.mean(spin)),
        "staggered_sz": float(np.mean(stag)),
        "occ_prob": p,
        "occ_num": n,
        "occ_cond_spin": n / p if p > 1e-14 else np.nan,
    }


def run_trajectories_full(N, t, U, gamma, initial, times, dt, D, ntraj, cut, seed, snap_idx):
    hloc, hb = local_hams(t, U, gamma)
    gates_full = make_gates(hloc, hb, dt)
    gates_half = make_gates(hloc, hb, dt / 2.0)
    keys = ["density", "doublon", "spin_nn", "staggered_sz", "occ_prob", "occ_num", "occ_cond_spin"]
    data = np.zeros((ntraj, len(times), len(keys)), dtype=float)
    dim = 4**N
    rho_sum = {i: np.zeros((dim, dim), dtype=complex) for i in snap_idx}
    trunc = []
    loss_counts = np.zeros(ntraj, dtype=np.int32)

    for tr in range(ntraj):
        rng = np.random.default_rng(seed + tr * 104729)
        A = initial_mps(N, initial)
        m = measure_mps(A)
        data[tr, 0] = [m[k] for k in keys]
        if 0 in rho_sum:
            v = to_dense_mps(A)
            rho_sum[0] += np.outer(v, v.conj())

        for k in range(len(times) - 1):
            A0 = copy_mps(A)
            trunc.extend(tebd_step(A0, gates_full, D, cut))
            p0 = float(np.clip(norm2_mps(A0), 0.0, 1.0))
            pjump = 1.0 - p0
            if pjump > 0.0 and rng.random() < pjump:
                Am = copy_mps(A)
                trunc.extend(tebd_step(Am, gates_half, D, cut))
                normalize_mps(Am)
                rates = np.array(
                    [max(0.0, 2.0 * gamma * expect_mps(Am, {i: DOUB})) for i in range(N)],
                    dtype=float,
                )
                if rates.sum() <= 1e-14:
                    A = A0
                    normalize_mps(A)
                else:
                    site = int(rng.choice(N, p=rates / rates.sum()))
                    one_site_mps(Am, site, JLOC)
                    normalize_mps(Am)
                    trunc.extend(tebd_step(Am, gates_half, D, cut))
                    normalize_mps(Am)
                    A = Am
                    loss_counts[tr] += 1
            else:
                A = A0
                normalize_mps(A)

            m = measure_mps(A)
            data[tr, k + 1] = [m[x] for x in keys]
            if (k + 1) in rho_sum:
                v = to_dense_mps(A)
                rho_sum[k + 1] += np.outer(v, v.conj())

    mean = np.mean(data, axis=0)
    sem = np.std(data, axis=0, ddof=1) / np.sqrt(ntraj) if ntraj > 1 else np.zeros_like(mean)
    means = {key: mean[:, i] for i, key in enumerate(keys)}
    sems = {key: sem[:, i] for i, key in enumerate(keys)}
    ni, pi = keys.index("occ_num"), keys.index("occ_prob")
    ratio = np.divide(mean[:, ni], mean[:, pi], out=np.full(len(times), np.nan), where=mean[:, pi] > 1e-14)
    if ntraj > 1:
        influence = (data[:, :, ni] - ratio[None, :] * data[:, :, pi]) / np.maximum(mean[:, pi][None, :], 1e-14)
        ratio_sem = np.std(influence, axis=0, ddof=1) / np.sqrt(ntraj)
    else:
        ratio_sem = np.zeros(len(times), dtype=float)
    means["occ_cond_spin"] = ratio
    sems["occ_cond_spin"] = ratio_sem

    rhos = {i: x / float(ntraj) for i, x in rho_sum.items()}
    stats = {
        "mean_discarded_weight_per_split": float(np.mean(trunc)) if trunc else 0.0,
        "max_discarded_weight": float(np.max(trunc)) if trunc else 0.0,
        "number_of_svd_splits": int(len(trunc)),
        "mean_loss_events_per_trajectory": float(np.mean(loss_counts)),
    }
    return means, sems, rhos, stats


def run_nojump_mps_infidelity(N, t, U, gamma, initial, times, dt, D, cut, exact_states):
    """Return survival probability and no-jump pure-state infidelity (1 - F)."""
    hloc, hb = local_hams(t, U, gamma)
    gates = make_gates(hloc, hb, dt)
    A = initial_mps(N, initial)
    surv = np.zeros(len(times), dtype=float)
    infid = np.zeros(len(times), dtype=float)
    cumulative = 1.0
    surv[0] = 1.0
    p = exact_states[0] / np.linalg.norm(exact_states[0])
    f0 = abs(np.vdot(p, to_dense_mps(A))) ** 2
    infid[0] = max(0.0, float(1.0 - f0))
    for k in range(1, len(times)):
        tebd_step(A, gates, D, cut)
        q = norm2_mps(A)
        cumulative *= q
        normalize_mps(A)
        surv[k] = cumulative
        p = exact_states[k]
        pn = np.linalg.norm(p)
        if pn > 1e-14:
            p = p / pn
            v = to_dense_mps(A)
            v = v / np.linalg.norm(v)
            fk = abs(np.vdot(p, v)) ** 2
            infid[k] = max(0.0, float(1.0 - fk))
        else:
            infid[k] = np.nan
    return surv, infid


def matrix_norms_diff(a: np.ndarray, b: np.ndarray):
    """Return (norm_1, norm_2, norm_fro) of (a - b)."""
    diff = a - b
    herm = 0.5 * (diff + diff.conj().T)
    norm_1 = float(np.sum(np.abs(np.linalg.eigvalsh(herm))))
    norm_2 = float(np.linalg.norm(diff, ord=2))
    norm_fro = float(np.linalg.norm(diff, ord="fro"))
    return norm_1, norm_2, norm_fro


def trace_distance(a, b):
    x = a - b
    x = 0.5 * (x + x.conj().T)
    return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(x))))


def logarithmic_values(base_value, lower_factor, upper_factor, count, integer=False):
    values = np.logspace(
        np.log10(base_value * lower_factor),
        np.log10(base_value * upper_factor),
        int(count),
    )
    if integer:
        values = np.maximum(1, np.rint(values).astype(int))
        values = np.unique(np.append(values, max(1, int(base_value))))
        return np.sort(values).astype(int)

    values = np.append(values, float(base_value))
    values = np.unique(np.round(values, 12))
    return np.sort(values).astype(float)


def unique_output_directory(path):
    path = Path(path)
    if not path.exists():
        return path
    suffix = 1
    while True:
        candidate = path.with_name(f"{path.name}_run{suffix:02d}")
        if not candidate.exists():
            return candidate
        suffix += 1


def write_metrics_csv(path, rows):
    if not rows:
        return
    temp_path = path.with_suffix(".tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def save_timeseries_csv(path, times, exact_obs, mps_means, mps_sems, snap_idx, exact_rhos, mps_rhos, exact_surv, mps_surv, infid):
    snap_set = set(snap_idx)
    obs_keys = ["density", "doublon", "spin_nn", "staggered_sz", "occ_prob", "occ_cond_spin"]
    fieldnames = ["time"]
    for k in obs_keys:
        fieldnames.extend([f"exact_{k}", f"mps_{k}", f"sem_{k}"])
    fieldnames.extend([
        "trace_distance_if_sampled",
        "norm_1_if_sampled",
        "norm_2_if_sampled",
        "norm_fro_if_sampled",
        "exact_nojump_survival",
        "mps_nojump_survival",
        "nojump_infidelity",
    ])

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, t_val in enumerate(times):
            row = {"time": float(t_val)}
            for k in obs_keys:
                row[f"exact_{k}"] = float(exact_obs[k][idx])
                row[f"mps_{k}"] = float(mps_means[k][idx])
                row[f"sem_{k}"] = float(mps_sems[k][idx])
            if idx in snap_set:
                n1, n2, nf = matrix_norms_diff(exact_rhos[idx], mps_rhos[idx])
                row["trace_distance_if_sampled"] = trace_distance(exact_rhos[idx], mps_rhos[idx])
                row["norm_1_if_sampled"] = n1
                row["norm_2_if_sampled"] = n2
                row["norm_fro_if_sampled"] = nf
            else:
                row["trace_distance_if_sampled"] = ""
                row["norm_1_if_sampled"] = ""
                row["norm_2_if_sampled"] = ""
                row["norm_fro_if_sampled"] = ""
            row["exact_nojump_survival"] = float(exact_surv[idx])
            row["mps_nojump_survival"] = float(mps_surv[idx])
            row["nojump_infidelity"] = float(infid[idx])
            writer.writerow(row)


def build_all_six_plot_configurations(D_values, dt_values, N_traj_values, base_D, base_dt, base_ntraj):
    D_line_values = logarithmic_values(base_D, 0.5, 2.0, 3, integer=True)
    dt_line_values = logarithmic_values(base_dt, 0.5, 2.0, 3, integer=False)
    ntraj_line_values = logarithmic_values(base_ntraj, 0.5, 2.0, 3, integer=True)

    configs = set()
    for d_val in D_values:
        for dt_val in dt_line_values:
            configs.add((int(d_val), float(dt_val), int(base_ntraj)))
    for d_val in D_values:
        for ntr_val in ntraj_line_values:
            configs.add((int(d_val), float(base_dt), int(ntr_val)))
    for dt_val in dt_values:
        for d_val in D_line_values:
            configs.add((int(d_val), float(dt_val), int(base_ntraj)))
    for dt_val in dt_values:
        for ntr_val in ntraj_line_values:
            configs.add((int(base_D), float(dt_val), int(ntr_val)))
    for ntr_val in N_traj_values:
        for dt_val in dt_line_values:
            configs.add((int(base_D), float(dt_val), int(ntr_val)))
    for ntr_val in N_traj_values:
        for d_val in D_line_values:
            configs.add((int(d_val), float(base_dt), int(ntr_val)))

    return (
        sorted(configs, key=lambda item: (item[1], item[0], item[2])),
        [int(x) for x in D_line_values],
        [float(x) for x in dt_line_values],
        [int(x) for x in ntraj_line_values],
    )


def _pareto_best(times_arr, errs_arr):
    order = np.argsort(errs_arr)
    best_idx = []
    min_time = np.inf
    for idx in order:
        if times_arr[idx] <= min_time:
            best_idx.append(int(idx))
            min_time = times_arr[idx]
    return best_idx


def save_time_vs_error_pdf(rows, output_pdf_path):
    valid = [
        r for r in rows
        if np.isfinite(r.get("calc_time_s", np.nan))
        and np.isfinite(r.get("max_norm_1", np.nan))
        and r["calc_time_s"] > 0
        and r["max_norm_1"] > 0
    ]
    if not valid:
        return
    t_arr = np.asarray([r["calc_time_s"] for r in valid], dtype=float)
    e_arr = np.asarray([r["max_norm_1"] for r in valid], dtype=float)
    pareto = _pareto_best(t_arr, e_arr)

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.loglog(t_arr, e_arr, "o", alpha=0.75, label="All sweep runs")
    ax.loglog(t_arr[pareto], e_arr[pareto], "s", markersize=8, color="crimson", label="Pareto trade-off")
    for idx in pareto[:6]:
        r = valid[idx]
        ax.annotate(
            f"D={int(r['D'])}, N={int(r['N_traj'])}, dt={r['dt_requested']:g}",
            (t_arr[idx], e_arr[idx]),
            textcoords="offset points", xytext=(6, 4), fontsize=8,
        )
    ax.set_xlabel("Calculation time (s)")
    ax.set_ylabel(r"$\max_t \|\rho_{\mathrm{exact}} - \rho_{\mathrm{MPS}}\|_1$")
    ax.set_title("Calculation Time vs. Error")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def run_sweep(
    N=4,
    D=8,
    dt=0.05,
    N_traj=200,
    t=1.0,
    U=10.0,
    gamma=10.0,
    tmax=40.0,
    initial="neel",
    svd_cutoff=1e-10,
    seed=12345,
    n_log_points=5,
    output_root="pair_loss_parameter_sweep",
    save_timeseries=True,
):
    if N < 2 or N > 4:
        raise ValueError("N must be between 2 and 4 for exact Lindblad reference.")
    if D < 1 or N_traj < 1:
        raise ValueError("D and N_traj must be positive integers.")
    if dt <= 0 or tmax <= 0:
        raise ValueError("dt and tmax must be positive.")
    if min(t, U, gamma) < 0:
        raise ValueError("t, U and gamma must be nonnegative.")
    if n_log_points < 3:
        raise ValueError("n_log_points must be at least 3.")

    D_values = logarithmic_values(D, 0.25, 4.0, n_log_points, integer=True)
    dt_values = logarithmic_values(dt, 0.25, 4.0, n_log_points, integer=False)
    N_traj_values = logarithmic_values(N_traj, 0.25, 4.0, n_log_points, integer=True)

    configurations, D_line_values, dt_line_values, ntraj_line_values = build_all_six_plot_configurations(
        D_values, dt_values, N_traj_values, D, dt, N_traj
    )

    folder_name = f"N{N}_{initial}_baseD{D}_dt{str(dt).replace('.', 'p')}_Ntraj{N_traj}"
    output_dir = unique_output_directory(Path(output_root) / folder_name)
    ts_dir = output_dir / "timeseries"
    plots_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=False)
    plots_dir.mkdir(parents=True, exist_ok=True)
    if save_timeseries:
        ts_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "N": int(N),
        "initial": initial,
        "t": float(t),
        "U": float(U),
        "gamma": float(gamma),
        "tmax": float(tmax),
        "base_D": int(D),
        "base_dt": float(dt),
        "base_N_traj": int(N_traj),
        "D_values": [int(x) for x in D_values],
        "dt_values": [float(x) for x in dt_values],
        "N_traj_values": [int(x) for x in N_traj_values],
        "D_line_values": D_line_values,
        "dt_line_values": dt_line_values,
        "N_traj_line_values": ntraj_line_values,
        "n_log_points": int(n_log_points),
        "seed": int(seed),
        "svd_cutoff": float(svd_cutoff),
        "total_unique_simulations": len(configurations),
    }
    (output_dir / "sweep_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = []
    total = len(configurations)
    completed = 0

    dt_groups = {}
    for D_value, dt_value, ntraj_value in configurations:
        dt_key = round(float(dt_value), 12)
        dt_groups.setdefault(dt_key, []).append((D_value, float(dt_value), ntraj_value))

    for dt_requested in sorted(dt_groups):
        n_steps = max(1, int(math.ceil(tmax / dt_requested - 1e-12)))
        dt_actual = float(tmax / n_steps)
        times = np.linspace(0.0, tmax, n_steps + 1)

        exact_obs_N, exact_rhos_N, psi_nj_N, sample_indices = solve_exact_full(
            N, t, U, gamma, initial, times
        )
        exact_surv_N = np.abs(psi_nj_N) ** 2

        if N == 2:
            exact_rhos_2 = exact_rhos_N
        else:
            _, exact_rhos_2, _, _ = solve_exact_full(
                2, t, U, gamma, initial, times
            )

        for D_value, _, ntraj_value in dt_groups[dt_requested]:
            completed += 1
            combo_start = time.perf_counter()
            print(f"[{completed}/{total}] D={D_value}, N_traj={ntraj_value}, dt={dt_requested:g}")

            t0 = time.perf_counter()
            mps_means_N, mps_sems_N, mps_rhos_N, stats = run_trajectories_full(
                N=N, t=t, U=U, gamma=gamma, initial=initial, times=times,
                dt=dt_actual, D=D_value, ntraj=ntraj_value, cut=svd_cutoff,
                seed=seed, snap_idx=sample_indices,
            )
            traj_time_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            mps_surv_N, infid_N = run_nojump_mps_infidelity(
                N=N, t=t, U=U, gamma=gamma, initial=initial, times=times,
                dt=dt_actual, D=D_value, cut=svd_cutoff, exact_states=psi_nj_N,
            )
            nojump_time_s = time.perf_counter() - t1

            if N == 2:
                mps_rhos_2 = mps_rhos_N
            else:
                _, _, mps_rhos_2, _ = run_trajectories_full(
                    N=2, t=t, U=U, gamma=gamma, initial=initial, times=times,
                    dt=dt_actual, D=D_value, ntraj=ntraj_value, cut=svd_cutoff,
                    seed=seed, snap_idx=sample_indices,
                )

            diffs_N = [matrix_norms_diff(exact_rhos_N[idx], mps_rhos_N[idx]) for idx in sample_indices]
            diffs_2 = [matrix_norms_diff(exact_rhos_2[idx], mps_rhos_2[idx]) for idx in sample_indices]
            td_vals = np.array([trace_distance(exact_rhos_N[idx], mps_rhos_N[idx]) for idx in sample_indices], dtype=float)

            n1_vals = np.array([x[0] for x in diffs_N], dtype=float)
            n2_vals = np.array([x[1] for x in diffs_N], dtype=float)
            nfro_vals = np.array([x[2] for x in diffs_N], dtype=float)

            two_n1_vals = np.array([x[0] for x in diffs_2], dtype=float)
            two_n2_vals = np.array([x[1] for x in diffs_2], dtype=float)
            two_nfro_vals = np.array([x[2] for x in diffs_2], dtype=float)

            calc_time_s = traj_time_s + nojump_time_s
            total_combo_time_s = time.perf_counter() - combo_start

            if save_timeseries:
                tag = f"N{N}_dt{dt_requested:g}_D{D_value}_ntraj{ntraj_value}_seed{seed}"
                save_timeseries_csv(
                    ts_dir / f"timeseries_{tag}.csv",
                    times=times,
                    exact_obs=exact_obs_N,
                    mps_means=mps_means_N,
                    mps_sems=mps_sems_N,
                    snap_idx=sample_indices,
                    exact_rhos=exact_rhos_N,
                    mps_rhos=mps_rhos_N,
                    exact_surv=exact_surv_N,
                    mps_surv=mps_surv_N,
                    infid=infid_N,
                )

            row = {
                "N": int(N),
                "initial": initial,
                "D": int(D_value),
                "dt_requested": float(dt_requested),
                "dt_actual": float(dt_actual),
                "N_traj": int(ntraj_value),
                "max_trace_distance": float(np.max(td_vals)),
                "max_norm_1": float(np.max(n1_vals)),
                "max_norm_2": float(np.max(n2_vals)),
                "max_norm_fro": float(np.max(nfro_vals)),
                "n2_max_norm_1": float(np.max(two_n1_vals)),
                "n2_max_norm_2": float(np.max(two_n2_vals)),
                "n2_max_norm_fro": float(np.max(two_nfro_vals)),
                "nojump_infidelity_final": float(infid_N[-1]),
                "nojump_infidelity_max": float(np.nanmax(infid_N)),
                "traj_time_s": float(traj_time_s),
                "nojump_time_s": float(nojump_time_s),
                "calc_time_s": float(calc_time_s),
                "total_combo_time_s": float(total_combo_time_s),
                "mean_discarded_weight_per_split": stats["mean_discarded_weight_per_split"],
                "max_discarded_weight": stats["max_discarded_weight"],
                "number_of_svd_splits": stats["number_of_svd_splits"],
                "mean_loss_events_per_trajectory": stats["mean_loss_events_per_trajectory"],
            }
            rows.append(row)
            write_metrics_csv(output_dir / "metrics_summary.csv", rows)

        del exact_rhos_N, exact_rhos_2

    save_time_vs_error_pdf(rows, plots_dir / "time_vs_error.pdf")
    return output_dir


def main(
    N=4,
    D=8,
    dt=0.05,
    N_traj=200,
    t=1.0,
    U=10.0,
    gamma=10.0,
    tmax=40.0,
    initial="neel",
    svd_cutoff=1e-10,
    seed=12345,
    n_log_points=5,
    output_root="pair_loss_parameter_sweep",
    save_timeseries=True,
):
    out_dir = run_sweep(
        N=N, D=D, dt=dt, N_traj=N_traj, t=t, U=U, gamma=gamma,
        tmax=tmax, initial=initial, svd_cutoff=svd_cutoff, seed=seed,
        n_log_points=n_log_points, output_root=output_root,
        save_timeseries=save_timeseries,
    )
    plotter_path = Path(__file__).with_name("plot_pair_loss_parameter_sweep.py")
    if plotter_path.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("plot_pair_loss_parameter_sweep", plotter_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main(dataset_dir=str(out_dir), output_root=output_root, run_if_missing=False)
    return out_dir


if __name__ == "__main__":
    main()
