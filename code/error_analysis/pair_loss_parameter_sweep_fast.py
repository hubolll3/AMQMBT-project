#!/usr/bin/env python3
"""
Fast error sweep: exact Lindblad vs. MPS quantum trajectories (pair loss).

Error measure: ONLY the maximum (over the sampled times) Frobenius norm
    max_t || rho_exact(t) - rho_MPS(t) ||_F .

What is different from pair_loss_parameter_sweep_parallel.py
-------------------------------------------------------------
* Trajectory reuse.  Trajectory number `tr` always uses the random seed
  `seed + tr*104729`, so the first 250 trajectories of a 500-trajectory run
  ARE the 250-trajectory run.  We therefore simulate every (D, dt) pair once
  with N_max trajectories and read off all N_traj values as prefixes.  (The old
  script re-simulated them separately: ~2.8x redundant work, and noisy,
  non-nested error curves.)
* Parallelism over trajectory CHUNKS (all CPUs, perfect load balance) instead
  of over dt groups with a hard cap of 2 workers.
* Every finished chunk is written to disk; metrics_summary.csv is updated after
  every finished (D, dt) pair; re-running the same command resumes.  A time-out
  can no longer destroy hours of finished work.
* Much faster MPS time step: orthogonality centre is tracked (no full QR sweeps
  per gate), the on-site gate is applied as a diagonal multiply, the norm is
  contracted once, no einsum(optimize=True) path searches in the hot loop.
  Same algorithm / same random numbers -> same trajectories as the old code
  (up to rounding).
* Observables (means, SEM) that were computed but never used are gone.
* dt grid is snapped so that every sample time is hit exactly by every dt.  The
  exact Lindblad reference is therefore computed ONCE (not once per dt group).
* Plotting is part of this file.

Usage
-----
    python pair_loss_parameter_sweep_fast.py                  # defaults below
    python pair_loss_parameter_sweep_fast.py --estimate-only  # timing estimate
    python pair_loss_parameter_sweep_fast.py --ntraj 1000 --tmax 20 --dt 0.05
    python pair_loss_parameter_sweep_fast.py --plot-only pair_loss_parameter_sweep/<run folder>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import scipy.linalg as sla
from scipy.linalg import expm
from scipy.sparse import coo_matrix, csr_matrix, identity, kron
from scipy.sparse.linalg import expm_multiply

CODE_VERSION = "fast-1"
SEED_STRIDE = 104729  # identical to the old script -> identical trajectories

# --------------------------------------------------------------------------
# Local operators.  Local basis: 0=empty, 1=up, 2=down, 3=up-down
# --------------------------------------------------------------------------
d = 4
I4 = np.eye(d, dtype=complex)
CUP = np.zeros((d, d), complex); CUP[0, 1] = 1.0; CUP[2, 3] = 1.0
CDN = np.zeros((d, d), complex); CDN[0, 2] = 1.0; CDN[1, 3] = -1.0
NUP, NDN = CUP.conj().T @ CUP, CDN.conj().T @ CDN
DOUB = NUP @ NDN
PAR = np.diag([1.0, -1.0, -1.0, 1.0]).astype(complex)
JLOC = CDN @ CUP


# --------------------------------------------------------------------------
# Exact Lindblad reference (computed once)
# --------------------------------------------------------------------------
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
    elif kind_norm in ("singlet", "singlet_product", "triplet", "triplet_product"):
        if N % 2:
            raise ValueError("pair-product initial state requires even N")
        sign = -1.0 if kind_norm.startswith("singlet") else 1.0
        terms = [(1.0 + 0.0j, [])]
        for _ in range(N // 2):
            terms = (
                [(a / np.sqrt(2.0), ss + [1, 2]) for a, ss in terms]
                + [(sign * a / np.sqrt(2.0), ss + [2, 1]) for a, ss in terms]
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
    return Heff, L


def exact_reference(N, t, U, gamma, initial, tmax, n_samples):
    """rho_exact and no-jump state at t_k = k*tmax/n_samples, k=0..n_samples."""
    Heff, L = build_exact(N, t, U, gamma)
    dim = 4**N
    psi = initial_dense(N, initial)
    rho_vec = np.outer(psi, psi.conj()).reshape(-1, order="F")
    traj = expm_multiply(L, rho_vec, start=0.0, stop=tmax, num=n_samples + 1, endpoint=True)
    rhos = np.zeros((n_samples + 1, dim, dim), dtype=complex)
    for k, v in enumerate(traj):
        rho = v.reshape((dim, dim), order="F")
        if not np.all(np.isfinite(rho)):
            raise FloatingPointError(f"exact Lindblad state non-finite at sample {k}")
        rho = 0.5 * (rho + rho.conj().T)
        tr = np.trace(rho)
        if not np.isfinite(tr) or abs(tr) < 1e-14:
            raise FloatingPointError(f"invalid exact trace at sample {k}: {tr}")
        rhos[k] = rho / tr
    psi_nj = expm_multiply(-1j * Heff, psi, start=0.0, stop=tmax, num=n_samples + 1, endpoint=True)
    if not np.all(np.isfinite(psi_nj)):
        raise FloatingPointError("exact no-jump state non-finite")
    return rhos, np.asarray(psi_nj)


# --------------------------------------------------------------------------
# MPS machinery
# --------------------------------------------------------------------------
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
        if kind_norm.startswith("singlet"):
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


def to_dense_mps(A):
    x = A[0][0, :, :]
    for a in A[1:]:
        x = np.tensordot(x, a, axes=([-1], [0]))
    return np.asarray(x[..., 0]).reshape(-1, order="C")


def norm2_mps(A):
    """<A|A> by full contraction (used only on the rare jump path)."""
    E = np.ones((1, 1), dtype=complex)
    for a in A:
        E = np.einsum("ab,asr,bsu->ru", E, a.conj(), a)
    return max(0.0, float(E[0, 0].real))


def expect_site(A, site, O):
    E = np.ones((1, 1), dtype=complex)
    for i, a in enumerate(A):
        if i == site:
            E = np.einsum("ab,asr,st,btu->ru", E, a.conj(), O, a)
        else:
            E = np.einsum("ab,asr,bsu->ru", E, a.conj(), a)
    return float(E[0, 0].real)


def local_hams(t: float, U: float, gamma: float):
    hloc = np.diag([U / 4.0, -U / 4.0, -U / 4.0, U / 4.0 - 1j * gamma]).astype(complex)
    forward = np.kron(CUP.conj().T @ PAR, CUP) + np.kron(CDN.conj().T @ PAR, CDN)
    hb = -t * (forward + forward.conj().T)
    return hloc, hb


def _gate_sequence(N):
    even = list(range(0, N - 1, 2))
    odd = list(range(1, N - 1, 2))
    return [(b, 0) for b in even] + [(b, 1) for b in odd] + [(b, 0) for b in even]


def make_gates(hloc, hb, dt, N):
    """Matrices of one symmetric Trotter step of length dt, in application order.

    Step = on-site(dt/2) . even bonds(dt/2) . odd bonds(dt) . even bonds(dt/2) . on-site(dt/2),
    exactly the old scheme.  The (diagonal) on-site gates are multiplied into the
    first / last two-site gate that touches each site (pure re-bracketing of the
    same operator product), so no separate on-site layer and no separate norm
    contraction are needed: the survival probability of the step is the total
    weight of the last SVD."""
    gd = np.exp(-1j * np.diag(hloc) * dt / 2.0)          # hloc is diagonal
    ge, go = expm(-1j * hb * dt / 2.0), expm(-1j * hb * dt)
    seq = _gate_sequence(N)
    first, last = {}, {}
    for j, (b, _) in enumerate(seq):
        for s in (b, b + 1):
            first.setdefault(s, j)
            last[s] = j
    one = np.ones(4, dtype=complex)
    mats = []
    for j, (b, which) in enumerate(seq):
        G = ge if which == 0 else go
        pre = np.kron(gd if first[b] == j else one, gd if first[b + 1] == j else one)
        post = np.kron(gd if last[b] == j else one, gd if last[b + 1] == j else one)
        mats.append(post[:, None] * G * pre[None, :])
    return mats


def _shift_right(B, c):
    """Orthogonality centre c -> c+1 (B is a private list; tensors are replaced, never edited)."""
    dl, dp, dr = B[c].shape
    q, r = sla.qr(B[c].reshape(dl * dp, dr), mode="economic", check_finite=False)
    B[c] = q.reshape(dl, dp, q.shape[1])
    d2l, d2p, d2r = B[c + 1].shape
    B[c + 1] = (r @ B[c + 1].reshape(d2l, d2p * d2r)).reshape(r.shape[0], d2p, d2r)


def _shift_left(B, c):
    """Orthogonality centre c -> c-1."""
    dl, dp, dr = B[c].shape
    q, r = sla.qr(B[c].reshape(dl, dp * dr).T, mode="economic", check_finite=False)
    B[c] = q.T.reshape(q.shape[1], dp, dr)
    d2l, d2p, d2r = B[c - 1].shape
    B[c - 1] = (B[c - 1].reshape(d2l * d2p, d2r) @ r.T).reshape(d2l, d2p, r.shape[0])


def _apply_gate(B, b, G, D, cut, acc, centre_right):
    """Two-site gate on bond (b,b+1); the pair must contain the orthogonality centre.

    Truncation rule as in the old code (relative cutoff and max bond D; the
    retained weight is rescaled to the full weight, so truncation never changes
    the norm).  Returns (new centre, total weight sum(s^2) before truncation)."""
    a, bb = B[b], B[b + 1]
    dl, dp, db = a.shape
    _, dp2, dr = bb.shape
    theta = (a.reshape(dl * dp, db) @ bb.reshape(db, dp2 * dr)).reshape(dl, dp * dp2, dr)
    M = np.matmul(G, theta).reshape(dl * dp, dp2 * dr)
    u, s, vh = np.linalg.svd(M, full_matrices=False)
    if s[0] < 1e-15:
        raise FloatingPointError("Zero SVD tensor")
    s2 = s * s
    total = float(s2.sum())
    keep = min(D, max(1, int(np.count_nonzero(s > cut * s[0]))))
    retained = float(s2[:keep].sum())
    dw = max(0.0, 1.0 - retained / total)
    acc[0] += dw
    if dw > acc[1]:
        acc[1] = dw
    acc[2] += 1
    sk = s[:keep] * math.sqrt(total / retained)
    uk, vk = u[:, :keep], vh[:keep]
    if centre_right:
        B[b] = uk.reshape(dl, dp, keep)
        B[b + 1] = (sk[:, None] * vk).reshape(keep, dp2, dr)
        return b + 1, total
    B[b] = (uk * sk[None, :]).reshape(dl, dp, keep)
    B[b + 1] = vk.reshape(keep, dp2, dr)
    return b, total


def tebd_step(A, c, mats, D, cut, acc, seq):
    """One symmetric Trotter step.  A (list of tensors) is NOT modified.

    c is the orthogonality centre of A (None = unknown -> full right sweep).
    Returns (B, c_new, p): B is the unnormalised new state in mixed-canonical
    form with centre c_new, p = its squared norm = survival probability of the
    step (A must be normalised).  Normalise with  B[c] /= sqrt(p)."""
    B = list(A)
    N = len(B)
    if c is None:
        for i in range(N - 1, 0, -1):
            _shift_left(B, i)
        c = 0
    last = len(seq) - 1
    total = 0.0
    for j, (b, _) in enumerate(seq):
        while c < b:
            _shift_right(B, c)
            c += 1
        while c > b + 1:
            _shift_left(B, c)
            c -= 1
        nxt = seq[j + 1][0] if j < last else seq[0][0]    # next gate (cyclic): put centre towards it
        c, total = _apply_gate(B, b, mats[j], D, cut, acc, nxt > b)
    return B, c, total


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------
_W: dict = {}


def _init_worker(shared):
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    try:
        from threadpoolctl import threadpool_limits
        _W["_limiter"] = threadpool_limits(limits=1)
    except ImportError:
        pass
    _W["shared"] = shared
    _W["gate_cache"] = {}


def _gates_for(sysN, n_sub):
    P = _W["shared"]["params"]
    key = (sysN, n_sub)
    cache = _W["gate_cache"]
    if key not in cache:
        dt = P["sample_interval"] / n_sub
        hloc, hb = local_hams(P["t"], P["U"], P["gamma"])
        cache[key] = (make_gates(hloc, hb, dt, sysN), make_gates(hloc, hb, dt / 2.0, sysN))
    return cache[key]


def _normalise(B, c, p):
    if p < 1e-15:
        raise FloatingPointError("MPS norm became zero")
    B[c] = B[c] / math.sqrt(p)


def simulate_trajectory(tr, N, P, mats_full, mats_half, D, n_sub, acc, vec_out):
    """One quantum trajectory (same algorithm and random numbers as the old script).

    vec_out[j] <- normalised state at sample j+1.  Returns the number of loss events."""
    cut, gamma = P["svd_cutoff"], P["gamma"]
    S = P["n_samples"]
    seq = _gate_sequence(N)
    rng = np.random.default_rng(P["seed"] + tr * SEED_STRIDE)
    A = initial_mps(N, P["initial"])
    c = None                                   # orthogonality centre unknown at the start
    losses = 0
    for k in range(1, S * n_sub + 1):
        B, cb, p0 = tebd_step(A, c, mats_full, D, cut, acc, seq)
        pjump = 1.0 - min(1.0, p0)
        if pjump > 0.0 and rng.random() < pjump:
            # jump: evolve half a step, pick the site, apply the jump, evolve the other half
            Bm, cm, pm = tebd_step(A, c, mats_half, D, cut, acc, seq)
            _normalise(Bm, cm, pm)
            rates = np.array([max(0.0, 2.0 * gamma * expect_site(Bm, i, DOUB)) for i in range(N)])
            if rates.sum() <= 1e-14:
                _normalise(B, cb, p0)
                A, c = B, cb
            else:
                site = int(rng.choice(N, p=rates / rates.sum()))
                Bm[site] = np.tensordot(JLOC, Bm[site], axes=(1, 1)).transpose(1, 0, 2)
                q = norm2_mps(Bm)
                if q < 1e-15:
                    raise FloatingPointError("MPS norm became zero after a jump")
                Bm[0] = Bm[0] / math.sqrt(q)
                B2, c2, p2 = tebd_step(Bm, None, mats_half, D, cut, acc, seq)
                _normalise(B2, c2, p2)
                A, c = B2, c2
                losses += 1
        else:
            _normalise(B, cb, p0)
            A, c = B, cb
        if k % n_sub == 0:
            vec_out[k // n_sub - 1] = to_dense_mps(A)
    return losses


def _run_chunk(task):
    sysN, D, n_sub, start, stop = task
    P = _W["shared"]["params"]
    mats_full, mats_half = _gates_for(sysN, n_sub)
    S = P["n_samples"]
    n = stop - start
    vecs = np.zeros((n, S, 4**sysN), dtype=complex)
    tsum = np.zeros(n); tmax_ = np.zeros(n); tcnt = np.zeros(n, dtype=np.int64)
    loss = np.zeros(n, dtype=np.int32); tcpu = np.zeros(n)
    for i, tr in enumerate(range(start, stop)):
        acc = [0.0, 0.0, 0]
        t0 = time.perf_counter()
        loss[i] = simulate_trajectory(tr, sysN, P, mats_full, mats_half, D, n_sub, acc, vecs[i])
        tcpu[i] = time.perf_counter() - t0
        tsum[i], tmax_[i], tcnt[i] = acc
    if not np.all(np.isfinite(vecs)):
        raise FloatingPointError(f"non-finite MPS state in chunk {task}")
    norm_dev = float(np.abs(np.linalg.norm(vecs, axis=2) - 1.0).max())
    if norm_dev > 1e-6:                        # canonical-form drift guard
        raise FloatingPointError(f"state norm deviates from 1 by {norm_dev:.2e} in chunk {task}")
    return task, dict(vecs=vecs, tsum=tsum, tmax=tmax_, tcnt=tcnt, loss=loss, tcpu=tcpu)


def _run_nojump(task):
    """Deterministic no-jump evolution: infidelity vs. the exact no-jump state (no sampling noise)."""
    sysN, D, n_sub = task
    P = _W["shared"]["params"]
    psi_ex = _W["shared"]["psi_nj"][sysN]
    mats_full, _ = _gates_for(sysN, n_sub)
    seq = _gate_sequence(sysN)
    S = P["n_samples"]
    t0 = time.perf_counter()
    A, c = initial_mps(sysN, P["initial"]), None
    acc = [0.0, 0.0, 0]
    infid = np.zeros(S)
    for k in range(1, S * n_sub + 1):
        B, c, q = tebd_step(A, c, mats_full, D, P["svd_cutoff"], acc, seq)
        _normalise(B, c, q)
        A = B
        if k % n_sub == 0:
            j = k // n_sub
            p = psi_ex[j] / np.linalg.norm(psi_ex[j])
            v = to_dense_mps(A)
            infid[j - 1] = max(0.0, 1.0 - abs(np.vdot(p, v / np.linalg.norm(v))) ** 2)
    return task, dict(infid=infid, time=np.array([time.perf_counter() - t0]))


def _dispatch(job):
    kind, task = job
    return (kind,) + (_run_chunk(task) if kind == "traj" else _run_nojump(task))


# --------------------------------------------------------------------------
# Grids, evaluation, bookkeeping
# --------------------------------------------------------------------------
def logarithmic_values(base_value, lower_factor, upper_factor, count, integer=False):
    values = np.logspace(np.log10(base_value * lower_factor),
                         np.log10(base_value * upper_factor), int(count))
    if integer:
        values = np.maximum(1, np.rint(values).astype(int))
        values = np.unique(np.append(values, max(1, int(round(base_value)))))
        return np.sort(values).astype(int)
    values = np.append(values, float(base_value))
    return np.sort(np.unique(np.round(values, 12))).astype(float)


def build_grids(N, D, dt, N_traj, tmax, n_samples, n_log_points):
    sample_interval = tmax / n_samples
    nsub_base = max(1, int(round(sample_interval / dt)))
    D_values = logarithmic_values(D, 0.5, 2.0, n_log_points, integer=True)
    nsub_values = logarithmic_values(nsub_base, 0.5, 2.0, n_log_points, integer=True)
    ntraj_values = logarithmic_values(N_traj, 0.5, 2.0, n_log_points, integer=True)
    D_lines = logarithmic_values(D, 0.5, 2.0, 3, integer=True)
    nsub_lines = logarithmic_values(nsub_base, 0.5, 2.0, 3, integer=True)
    ntraj_lines = logarithmic_values(N_traj, 0.5, 2.0, 3, integer=True)
    pairs = sorted({(int(a), int(b)) for a in D_values for b in nsub_lines}
                   | {(int(a), int(b)) for a in D_lines for b in nsub_values},
                   key=lambda x: (-x[1], -x[0]))  # most expensive (small dt) first
    return dict(
        sample_interval=sample_interval, nsub_base=nsub_base,
        D_values=[int(x) for x in D_values], nsub_values=[int(x) for x in nsub_values],
        ntraj_values=[int(x) for x in ntraj_values], D_lines=[int(x) for x in D_lines],
        nsub_lines=[int(x) for x in nsub_lines], ntraj_lines=[int(x) for x in ntraj_lines],
        pairs=[list(p) for p in pairs],
    )


def plan_chunks(checkpoints, chunk_size):
    """Chunk boundaries that never straddle a checkpoint, each chunk <= chunk_size."""
    edges = [0] + sorted(set(int(x) for x in checkpoints))
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = a
        while s < b:
            e = min(b, s + chunk_size)
            out.append((s, e))
            s = e
    return out


def _atomic_savez(path: Path, **arrays):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for r in rows:                       # union of columns, first-seen order
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def evaluate_pair(cfg, sysN, D, n_sub, chunk_data, nj, rho_ex):
    """Frobenius errors for every N_traj checkpoint of one (D, dt) pair."""
    S = cfg["n_samples"]
    chunk_data = sorted(chunk_data, key=lambda x: x[0])
    V = np.concatenate([c[1]["vecs"] for c in chunk_data], axis=0)
    cat = lambda key: np.concatenate([c[1][key] for c in chunk_data])
    tsum, tmx, tcnt, loss, tcpu = cat("tsum"), cat("tmax"), cat("tcnt"), cat("loss"), cat("tcpu")
    dim = 4**sysN
    purity = np.array([float(np.vdot(rho_ex[s + 1], rho_ex[s + 1]).real) for s in range(S)])
    times = cfg["sample_interval"] * np.arange(1, S + 1)
    rho_sum = np.zeros((S, dim, dim), dtype=complex)
    prev = 0
    rows, series = [], []
    dt = cfg["sample_interval"] / n_sub
    for n in cfg["N_traj_values"]:
        for s in range(S):
            block = V[prev:n, s, :]
            rho_sum[s] += block.T @ block.conj()
        prev = n
        err = np.array([np.linalg.norm(rho_sum[s] / n - rho_ex[s + 1], "fro") for s in range(S)])
        floor = np.sqrt(np.maximum(0.0, 1.0 - purity) / n)
        bias = np.sqrt(np.maximum(0.0, err**2 - floor**2))
        sl = slice(0, n)
        row = {
            "N": sysN, "initial": cfg["initial"], "D": D, "n_sub": n_sub,
            "dt_requested": dt, "dt_actual": dt, "N_traj": n,
            "max_norm_fro": float(err.max()),
            "time_of_max": float(times[int(err.argmax())]),
            "max_fro_noise_floor": float(floor.max()),
            "max_fro_bias_estimate": float(bias.max()),
            "nojump_infidelity_max": float(nj["infid"].max()),
            "nojump_infidelity_final": float(nj["infid"][-1]),
            "calc_time_s": float(tcpu[sl].sum() + nj["time"][0]),
            "mean_discarded_weight_per_split": float(tsum[sl].sum() / max(1, tcnt[sl].sum())),
            "max_discarded_weight": float(tmx[sl].max()),
            "mean_loss_events_per_trajectory": float(loss[sl].mean()),
        }
        rows.append(row)
        for s in range(S):
            series.append({"N": sysN, "D": D, "n_sub": n_sub, "dt": dt, "N_traj": n,
                           "time": float(times[s]), "norm_fro": float(err[s]),
                           "noise_floor": float(floor[s])})
    return rows, series


def make_config(args, grids, noise_coeff=None):
    return {
        "code_version": CODE_VERSION,
        "N": args["N"], "initial": args["initial"], "t": args["t"], "U": args["U"],
        "gamma": args["gamma"], "tmax": args["tmax"], "n_samples": args["n_samples"],
        "sample_interval": grids["sample_interval"],
        "base_D": args["D"], "base_dt": grids["sample_interval"] / grids["nsub_base"],
        "base_nsub": grids["nsub_base"], "base_N_traj": args["ntraj"],
        "D_values": grids["D_values"], "nsub_values": grids["nsub_values"],
        "dt_values": [grids["sample_interval"] / x for x in grids["nsub_values"]],
        "N_traj_values": grids["ntraj_values"],
        "D_line_values": grids["D_lines"], "nsub_line_values": grids["nsub_lines"],
        "N_traj_line_values": grids["ntraj_lines"],
        "pairs": grids["pairs"], "seed": args["seed"], "svd_cutoff": args["svd_cutoff"],
        "with_n2": bool(args["with_n2"]), "error_measure": "max_t Frobenius norm",
    }


DERIVED_KEYS = ("noise_floor_coefficient", "exact_purity_vs_time")


def _fingerprint(cfg):
    """Identity of a sweep = all settings that influence the data (derived fields excluded)."""
    return json.dumps({k: v for k, v in cfg.items() if k not in DERIVED_KEYS}, sort_keys=True)


def choose_output_dir(root, name, cfg):
    path = Path(root) / name
    k = 0
    while True:
        cand = path if k == 0 else path.with_name(f"{path.name}_run{k:02d}")
        cfg_file = cand / "sweep_config.json"
        if not cand.exists():
            return cand, False
        if cfg_file.is_file():
            try:
                if _fingerprint(json.loads(cfg_file.read_text())) == _fingerprint(cfg):
                    return cand, True       # identical settings -> resume
            except (OSError, ValueError):
                pass
        k += 1


# --------------------------------------------------------------------------
# Runtime estimate
# --------------------------------------------------------------------------
def estimate_runtime(cfg, workers, systems, verbose=True):
    """Time one full trajectory per (system, D) at the base dt on THIS machine and extrapolate."""
    P = {k: cfg[k] for k in ("t", "U", "gamma", "initial", "svd_cutoff", "seed", "n_samples")}
    P["sample_interval"] = cfg["sample_interval"]
    S = cfg["n_samples"]
    hloc, hb = local_hams(P["t"], P["U"], P["gamma"])
    n_sub = cfg["base_nsub"]
    per_step = {}
    for sysN in systems:
        gf = make_gates(hloc, hb, P["sample_interval"] / n_sub, sysN)
        gh = make_gates(hloc, hb, P["sample_interval"] / n_sub / 2, sysN)
        for D in cfg["D_values"]:
            vec = np.zeros((S, 4**sysN), dtype=complex)
            acc = [0.0, 0.0, 0]
            simulate_trajectory(0, sysN, P, gf, gh, D, n_sub, acc, vec)  # warm-up
            t0 = time.perf_counter()
            for tr in (1, 2, 3):
                simulate_trajectory(tr, sysN, P, gf, gh, D, n_sub, acc, vec)
            per_step[(sysN, D)] = (time.perf_counter() - t0) / (3 * S * n_sub)
    nmax = max(cfg["N_traj_values"])
    cpu = 0.0
    for sysN in systems:
        for D, ns in cfg["pairs"]:
            cpu += nmax * S * ns * per_step[(sysN, D)]
    wall = cpu / (workers * 0.92)
    if verbose:
        steps_main = {D: per_step[(systems[0], D)] for D in cfg["D_values"]}
        print("Runtime estimate (calibrated on this machine):")
        print("  time per MPS step per trajectory, N=%d: %s ms" % (
            systems[0], ", ".join(f"D={D}: {1e3*v:.2f}" for D, v in steps_main.items())))
        print(f"  {len(cfg['pairs'])} (D,dt) pairs x {nmax} trajectories, systems={systems}")
        print(f"  total CPU time  : {cpu/3600:.2f} core-hours")
        print(f"  wall on {workers:>2d} cores: {wall/60:.1f} min  (+ exact reference and plots, ~1-2 min)")
    return cpu, wall


# --------------------------------------------------------------------------
# Sweep driver
# --------------------------------------------------------------------------
def run_sweep(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if args["N"] < 2 or args["N"] > 4:
        raise ValueError("N must be 2..4 (exact Lindblad reference needs 4^(2N) states).")
    if min(args["D"], args["ntraj"]) < 1 or args["dt"] <= 0 or args["tmax"] <= 0:
        raise ValueError("D, ntraj, dt and tmax must be positive.")
    if args["n_log_points"] < 3:
        raise ValueError("n_log_points must be at least 3.")
    N = args["N"]
    systems = [N] + ([2] if args["with_n2"] and N != 2 else [])
    grids = build_grids(N, args["D"], args["dt"], args["ntraj"], args["tmax"],
                        args["n_samples"], args["n_log_points"])
    cfg = make_config(args, grids)
    workers = args["workers"] or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    workers = max(1, workers)

    print(f"Grid: D={cfg['D_values']}  dt={[round(x, 5) for x in cfg['dt_values']]}  "
          f"N_traj={cfg['N_traj_values']}  tmax={cfg['tmax']}  samples every {cfg['sample_interval']:g}")
    cpu_est, wall_est = estimate_runtime(cfg, workers, systems)
    if args["estimate_only"]:
        return None

    name = (f"N{N}_{args['initial']}_baseD{args['D']}_dt{cfg['base_dt']:.4g}_"
            f"Ntraj{args['ntraj']}_tmax{args['tmax']:g}").replace(".", "p")
    out_dir, resumed = choose_output_dir(args["output_root"], name, cfg)
    chunk_dir = out_dir / "chunks"
    done_marker = out_dir / "run_complete.txt"
    if resumed and done_marker.is_file():
        print(f"This sweep is already complete: {out_dir.resolve()}\n"
              f"Re-making the plots only (use --plot-only to do that directly; "
              f"change a setting or --output-root to start a new sweep).")
        make_plots(out_dir)
        return out_dir
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    t_ref = time.perf_counter()
    rho_ex, psi_nj = {}, {}
    for sysN in systems:
        rho_ex[sysN], psi_nj[sysN] = exact_reference(
            sysN, args["t"], args["U"], args["gamma"], args["initial"], args["tmax"], args["n_samples"])
    print(f"Exact reference done in {time.perf_counter() - t_ref:.1f} s")
    purity = np.array([float(np.vdot(rho_ex[N][s + 1], rho_ex[N][s + 1]).real)
                       for s in range(args["n_samples"])])
    cfg["noise_floor_coefficient"] = float(np.sqrt(np.maximum(0.0, 1.0 - purity)).max())
    cfg["exact_purity_vs_time"] = [float(x) for x in purity]
    (out_dir / "sweep_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Output: {out_dir.resolve()}  ({'resuming' if resumed else 'new run'})", flush=True)

    P = {k: cfg[k] for k in ("t", "U", "gamma", "initial", "svd_cutoff", "seed", "n_samples")}
    P["sample_interval"] = cfg["sample_interval"]
    shared = {"params": P, "psi_nj": psi_nj}

    chunks = plan_chunks(cfg["N_traj_values"], args["chunk_size"])
    keys = [(sysN, D, ns) for D, ns in cfg["pairs"] for sysN in systems]
    pending_chunks = {k: {} for k in keys}     # key -> {(start,stop): data}
    nojump_data = {}
    jobs = []
    n_cached = 0
    for key in keys:
        sysN, D, ns = key
        for (a, b) in chunks:
            f = chunk_dir / f"traj_N{sysN}_D{D}_s{ns}_{a:06d}_{b:06d}.npz"
            if f.is_file():
                try:
                    with np.load(f) as z:
                        pending_chunks[key][(a, b)] = {k: z[k] for k in z.files}
                    n_cached += 1
                    continue
                except Exception:
                    pass
            jobs.append(("traj", (sysN, D, ns, a, b)))
        f = chunk_dir / f"nojump_N{sysN}_D{D}_s{ns}.npz"
        loaded = False
        if f.is_file():
            try:
                with np.load(f) as z:
                    nojump_data[key] = {k: z[k] for k in z.files}
                loaded = True
            except Exception:
                pass
        if not loaded:
            jobs.append(("nojump", (sysN, D, ns)))
    # heaviest first: keys are already ordered by decreasing n_sub
    print(f"{len(jobs)} jobs to run on {workers} workers ({n_cached} chunks already on disk)", flush=True)

    rows_by_key, series_all = {}, []
    done_keys = set()
    t_start = time.perf_counter()

    def try_finish(key):
        sysN, D, ns = key
        if key in done_keys or key not in nojump_data:
            return
        got = pending_chunks[key]
        if len(got) != len(chunks):
            return
        rows, series = evaluate_pair(cfg, sysN, D, ns, [(k, v) for k, v in got.items()],
                                     nojump_data[key], rho_ex[sysN])
        done_keys.add(key)
        for r in rows:
            rows_by_key[(sysN, D, ns, r["N_traj"])] = r
        series_all.extend(series)
        pending_chunks[key] = {}               # free memory
        save_results(out_dir, cfg, rows_by_key, series_all, systems)
        print(f"[{len(done_keys)}/{len(keys)}] finished D={D}, dt={cfg['sample_interval']/ns:.4g}"
              f"{' (N=2)' if sysN != N else ''}   elapsed {time.perf_counter()-t_start:.0f} s", flush=True)

    for key in keys:                           # everything that was fully cached
        try_finish(key)

    if jobs:
        n_total = len(jobs)
        n_done = 0
        next_report = 0.1
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(shared,)) as pool:
            futures = [pool.submit(_dispatch, j) for j in jobs]
            for fut in as_completed(futures):
                kind, task, data = fut.result()
                if kind == "traj":
                    sysN, D, ns, a, b = task
                    key = (sysN, D, ns)
                    _atomic_savez(chunk_dir / f"traj_N{sysN}_D{D}_s{ns}_{a:06d}_{b:06d}.npz", **data)
                    pending_chunks[key][(a, b)] = data
                else:
                    sysN, D, ns = task
                    key = (sysN, D, ns)
                    _atomic_savez(chunk_dir / f"nojump_N{sysN}_D{D}_s{ns}.npz", **data)
                    nojump_data[key] = data
                try_finish(key)
                n_done += 1
                if n_done / n_total >= next_report:
                    el = time.perf_counter() - t_start
                    print(f"   progress {100*n_done/n_total:.0f}%  elapsed {el/60:.1f} min  "
                          f"ETA {el*(n_total-n_done)/max(n_done,1)/60:.1f} min", flush=True)
                    next_report += 0.1

    missing = [k for k in keys if k not in done_keys]
    if missing:
        raise RuntimeError(f"sweep incomplete, missing pairs: {missing[:5]}")
    print(f"All simulations finished in {(time.perf_counter()-t_start)/60:.1f} min "
          f"(estimate was {wall_est/60:.1f} min)", flush=True)
    make_plots(out_dir)
    done_marker.write_text(f"complete, code version {CODE_VERSION}\n", encoding="utf-8")
    if not args["keep_chunks"]:
        for f in chunk_dir.glob("*.npz"):
            f.unlink()
        try:
            chunk_dir.rmdir()
        except OSError:
            pass
    return out_dir


def save_results(out_dir, cfg, rows_by_key, series_all, systems):
    N = cfg["N"]
    main_rows = []
    for (sysN, D, ns, n), r in sorted(rows_by_key.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][3], kv[0][0])):
        if sysN != N:
            continue
        r = dict(r)
        if len(systems) > 1:
            other = rows_by_key.get((2, D, ns, n))
            if other is not None:
                r["n2_max_norm_fro"] = other["max_norm_fro"]
        main_rows.append(r)
    write_csv(out_dir / "metrics_summary.csv", main_rows)
    write_csv(out_dir / "error_vs_time.csv", [s for s in series_all if s["N"] == N])


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
class DatasetError(RuntimeError):
    pass


FRO_LABEL = r"$\|\rho_{\mathrm{exact}}-\rho_{\mathrm{MPS}}\|_F$"


def _read_rows(path):
    rows = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as h:
        for raw in csv.DictReader(h):
            row = {}
            for k, v in raw.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = v
            rows.append(row)
    return rows


def _row_map(rows):
    return {(int(r["D"]), int(r["n_sub"]), int(r["N_traj"])): r for r in rows}


def _required_keys(cfg):
    bD, bn, bN = cfg["base_D"], cfg["base_nsub"], cfg["base_N_traj"]
    Dv, nv, Nv = cfg["D_values"], cfg["nsub_values"], cfg["N_traj_values"]
    Dl, nl, Nl = cfg["D_line_values"], cfg["nsub_line_values"], cfg["N_traj_line_values"]
    keys = set()
    keys |= {(D, n, bN) for D in Dv for n in nl}
    keys |= {(D, bn, N) for D in Dv for N in Nl}
    keys |= {(D, n, bN) for n in nv for D in Dl}
    keys |= {(bD, n, N) for n in nv for N in Nl}
    keys |= {(bD, n, N) for N in Nv for n in nl}
    keys |= {(D, bn, N) for N in Nv for D in Dl}
    return keys


def _curve_keys(cfg, varied, line_param, line_value):
    bD, bn, bN = cfg["base_D"], cfg["base_nsub"], cfg["base_N_traj"]
    if varied == "D":
        xs = cfg["D_values"]
        return xs, [((x, int(line_value), bN) if line_param == "dt" else (x, bn, int(line_value))) for x in xs]
    if varied == "dt":
        xs = cfg["nsub_values"]
        return xs, [((int(line_value), x, bN) if line_param == "D" else (bD, x, int(line_value))) for x in xs]
    xs = cfg["N_traj_values"]
    return xs, [((bD, int(line_value), x) if line_param == "dt" else (int(line_value), bn, x)) for x in xs]


def _fix_zero(y):
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise DatasetError("non-finite or negative error value in the data")
    if np.any(y == 0):
        pos = y[y > 0]
        y = np.where(y == 0, (pos.min() * 0.5) if pos.size else 1e-16, y)
    return y


def _draw_plot(cfg, rmap, varied, line_param, line_values, out_path):
    Ds = cfg["sample_interval"]
    coeff = cfg.get("noise_floor_coefficient")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    has_n2 = "n2_max_norm_fro" in next(iter(rmap.values()))
    for i, lv in enumerate(line_values):
        xs, keys = _curve_keys(cfg, varied, line_param, lv)
        rows = [rmap[k] for k in keys]
        xplot = np.array([Ds / x for x in xs]) if varied == "dt" else np.array(xs, dtype=float)
        if line_param == "dt":
            lab = rf"$\Delta t={Ds/lv:.3g}$"
        elif line_param == "D":
            lab = rf"$D={int(lv)}$"
        else:
            lab = rf"$N_{{\mathrm{{traj}}}}={int(lv)}$"
        c = colors[i % len(colors)]
        ax.plot(xplot, _fix_zero([r["max_norm_fro"] for r in rows]), "-o", color=c, lw=2.0,
                ms=6, label=rf"$N={cfg['N']}$, {lab}")
        if has_n2 and cfg["N"] != 2:
            ax.plot(xplot, _fix_zero([r["n2_max_norm_fro"] for r in rows]), "--s", color=c, lw=1.6,
                    ms=5.5, alpha=0.9, label=rf"$N=2$, {lab}")
        if coeff is not None and varied != "N_traj" and line_param == "N_traj":
            ax.axhline(coeff / math.sqrt(lv), color=c, ls=":", lw=1.1, alpha=0.9)
    if coeff is not None:
        if varied == "N_traj":
            xn = np.array(cfg["N_traj_values"], dtype=float)
            ax.plot(xn, coeff / np.sqrt(xn), ":", color="k", lw=1.4,
                    label=r"sampling-noise floor $c/\sqrt{N_{\mathrm{traj}}}$")
        elif line_param != "N_traj":
            ax.axhline(coeff / math.sqrt(cfg["base_N_traj"]), color="k", ls=":", lw=1.4,
                       label=r"sampling-noise floor at $N_{\mathrm{traj}}=%d$" % cfg["base_N_traj"])
    xlabel = {"D": r"MPS bond dimension $D$", "dt": r"Time step $\Delta t$",
              "N_traj": r"Number of trajectories $N_{\mathrm{traj}}$"}[varied]
    if varied == "D":
        fixed = (rf"$N_{{\mathrm{{traj}}}}={cfg['base_N_traj']}$" if line_param == "dt"
                 else rf"$\Delta t={cfg['base_dt']:.3g}$")
    elif varied == "dt":
        fixed = (rf"$N_{{\mathrm{{traj}}}}={cfg['base_N_traj']}$" if line_param == "D"
                 else rf"$D={cfg['base_D']}$")
    else:
        fixed = rf"$D={cfg['base_D']}$" if line_param == "dt" else rf"$\Delta t={cfg['base_dt']:.3g}$"
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Maximum sampled " + FRO_LABEL)
    ax.set_title(f"Error vs. {varied}\nFixed: {fixed}; initial={cfg.get('initial', '?')}, "
                 rf"$t_{{\max}}={cfg['tmax']:g}$")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(fontsize=8, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    return fig


def _frontier(times, errors):
    """Lower convex envelope in log(time)-log(error)."""
    times = np.asarray(times, float); errors = np.asarray(errors, float)
    ok = np.flatnonzero(np.isfinite(times) & np.isfinite(errors) & (times > 0) & (errors > 0))
    if ok.size == 0:
        return []
    order = ok[np.lexsort((errors[ok], times[ok]))]
    uniq, last = [], None
    for i in order:
        if last is None or times[i] != last:
            uniq.append(int(i)); last = times[i]
        elif errors[i] < errors[uniq[-1]]:
            uniq[-1] = int(i)
    par, best = [], np.inf
    for i in uniq:
        if errors[i] < best:
            par.append(i); best = errors[i]
    if len(par) <= 2:
        return par
    lt, le = np.log10(times), np.log10(errors)
    hull = []
    for i in par:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (lt[b] - lt[a]) * (le[i] - le[b]) - (le[b] - le[a]) * (lt[i] - lt[b])
            if cross <= 1e-12:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def _plot_time_vs_error(rows, out_path):
    t = np.array([r["calc_time_s"] for r in rows]); e = _fix_zero([r["max_norm_fro"] for r in rows])
    opt = _frontier(t, e)
    if not opt:
        return False
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    ax.loglog(t[opt], e[opt], "o-", lw=1.8, ms=6, color="crimson",
              label="Optimal configurations (lower envelope)")
    roles = {}
    fast, acc = opt[0], min(opt, key=lambda i: e[i])
    if fast == acc:
        roles[fast] = "Fastest / most accurate"
    else:
        roles[fast] = "Fastest"; roles[acc] = "Most accurate"
        if len(opt) > 2:
            roles[opt[1:-1][len(opt[1:-1]) // 2]] = "Intermediate"
    ax.scatter(t[list(roles)], e[list(roles)], marker="D", s=64, facecolors="white",
               edgecolors="black", lw=1.2, zorder=4, label="Highlighted settings")
    off = {"Fastest": (9, -27), "Intermediate": (9, -38), "Most accurate": (9, 38),
           "Fastest / most accurate": (9, 22)}
    for i, role in roles.items():
        r = rows[i]
        ax.annotate(f"{role}\nD={int(r['D'])}, N_traj={int(r['N_traj'])}, dt={r['dt_requested']:.3g}",
                    (t[i], e[i]), textcoords="offset points", xytext=off[role], fontsize=8, va="center")
    ax.margins(x=0.28, y=0.25)
    ax.set_xlabel("CPU time of the simulation (s)")
    ax.set_ylabel(r"Maximum sampled " + FRO_LABEL)
    ax.set_title("Optimal CPU time vs. Frobenius error")
    ax.grid(True, which="both", alpha=0.28); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, format="pdf", bbox_inches="tight"); plt.close(fig)
    return True


def _plot_error_vs_time(cfg, series, out_path):
    bD, bn = cfg["base_D"], cfg["base_nsub"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    for i, n in enumerate(cfg["N_traj_line_values"]):
        pts = sorted([s for s in series if int(s["D"]) == bD and int(s["n_sub"]) == bn
                      and int(s["N_traj"]) == n], key=lambda s: s["time"])
        if not pts:
            continue
        c = colors[i % len(colors)]
        ax.plot([p["time"] for p in pts], [p["norm_fro"] for p in pts], "-o", color=c,
                label=rf"$N_{{\mathrm{{traj}}}}={n}$")
        ax.plot([p["time"] for p in pts], [p["noise_floor"] for p in pts], ":", color=c)
    ax.set_xlabel("time $t$"); ax.set_ylabel(FRO_LABEL)
    ax.set_title(rf"Error vs. time ($D={bD}$, $\Delta t={cfg['base_dt']:.3g}$); dotted: sampling-noise floor")
    ax.set_yscale("log"); ax.grid(True, which="both", alpha=0.28); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, format="pdf", bbox_inches="tight"); plt.close(fig)


def make_plots(dataset_dir):
    dataset_dir = Path(dataset_dir)
    cfg = json.loads((dataset_dir / "sweep_config.json").read_text(encoding="utf-8"))
    rows = _read_rows(dataset_dir / "metrics_summary.csv")
    rmap = _row_map(rows)
    missing = sorted(_required_keys(cfg) - set(rmap))
    if missing:
        raise DatasetError(f"{len(missing)} required (D, n_sub, N_traj) rows missing, e.g. {missing[:5]}")
    out = dataset_dir / "plots"
    out.mkdir(exist_ok=True)
    specs = (
        ("vs_D_lines_dt", "D", "dt", cfg["nsub_line_values"]),
        ("vs_D_lines_Ntraj", "D", "N_traj", cfg["N_traj_line_values"]),
        ("vs_dt_lines_D", "dt", "D", cfg["D_line_values"]),
        ("vs_dt_lines_Ntraj", "dt", "N_traj", cfg["N_traj_line_values"]),
        ("vs_Ntraj_lines_dt", "N_traj", "dt", cfg["nsub_line_values"]),
        ("vs_Ntraj_lines_D", "N_traj", "D", cfg["D_line_values"]),
    )
    with PdfPages(out / "all_6_plots_normF.pdf") as pdf:
        for slug, varied, lp, lvs in specs:
            fig = _draw_plot(cfg, rmap, varied, lp, lvs, out / f"normF_{slug}.pdf")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    _plot_time_vs_error(rows, out / "time_vs_error.pdf")
    ts = dataset_dir / "error_vs_time.csv"
    if ts.is_file():
        _plot_error_vs_time(cfg, _read_rows(ts), out / "error_vs_time.pdf")
    print(f"Plots written to {out}", flush=True)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--initial", default="neel")
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--U", type=float, default=10.0)
    p.add_argument("--gamma", type=float, default=10.0)
    p.add_argument("--tmax", type=float, default=20.0)
    p.add_argument("--n-samples", type=int, default=8, help="error is evaluated at tmax*k/n_samples")
    p.add_argument("--D", type=int, default=8, help="base bond dimension")
    p.add_argument("--dt", type=float, default=0.05, help="base time step (snapped to the sample grid); grid is 0.5x..2x")
    p.add_argument("--ntraj", type=int, default=500, help="base number of trajectories (grid: 0.5x..2x)")
    p.add_argument("--n-log-points", type=int, default=5)
    p.add_argument("--svd-cutoff", type=float, default=1e-10)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--workers", type=int, default=0, help="default: all SLURM/CPU cores")
    p.add_argument("--chunk-size", type=int, default=25, help="trajectories per work unit / checkpoint file")
    p.add_argument("--with-n2", action="store_true", help="also run the N=2 system (dashed lines)")
    p.add_argument("--keep-chunks", action="store_true", help="keep per-chunk checkpoint files")
    p.add_argument("--output-root", default="pair_loss_parameter_sweep")
    p.add_argument("--estimate-only", action="store_true")
    p.add_argument("--plot-only", metavar="DATASET_DIR", default=None)
    return vars(p.parse_args(argv))


def main(argv=None):
    args = parse_args(argv)
    if args["plot_only"]:
        make_plots(args["plot_only"])
        return None
    return run_sweep(args)


if __name__ == "__main__":
    main()
