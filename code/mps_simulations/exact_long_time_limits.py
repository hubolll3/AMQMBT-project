#!/usr/bin/env python3
"""Exact t -> infinity limits of the pair-loss Lindblad dynamics (any boundary).

Why this is needed
------------------
On the open chain the only dark states (eigenstates of H_eff with zero
doublon weight) in the sector with N_f particles are the maximal-spin states
S = N_f/2, so the long-time limits follow from SU(2) symmetry alone (the
analytic formulas in analyse_pair_loss_mps.theory_predictions).  On the ring
the two-particle sector (N_up = N_dn = 1) has additional S = 0 dark states
(2 extra for N=4 and N=6, 4 extra for N=8): a spin-singlet pair whose
relative motion is frozen never meets on a site.  Part of the weight then
ends with two surviving particles in a singlet, and the limits depend on
the dynamics.  They are computed exactly here.

Method
------
Starting in one (a, a) sector, the density matrix stays block diagonal in
sectors (a, a), (a-1, a-1), ...  Within a sector the no-jump part is
rho -> -i(H_eff rho - rho H_eff^dag); a jump feeds sector k-1 with
sum_j L_j rho_k L_j^dag.  Dark states d are simultaneously left and right
eigenvectors of H_eff with real energy and L_j d = 0, so
  * the population of the dark subspace P_k is conserved by the no-jump part;
  * the total weight fed into sector k-1 is F_{k-1} = sum_j L_j X_k L_j^dag with
    X_k = int_0^inf (decaying part of rho_k(t)) dt, which solves the Sylvester
    equation H' X - X H'^dag = -i Q F_k Q (H' = H_eff - i P_k, Q = 1 - P_k).
The final (time-averaged) state in sector k is the dark block P_k F_k P_k
dephased in the eigenbasis of H restricted to the dark subspace
(F_top = rho_0).  Coherences between non-degenerate dark states oscillate
forever; their weight is reported but they do not affect the populations.

The method reproduces the analytic open-chain values (validate_pair_loss_mps.py).
Cost: dominated by one Sylvester solve per sector; N=8 (largest sector 4900)
takes several minutes and ~3 GB.
"""
from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.linalg.lapack import ztrsyl

UP, DN = 0, 1


def _parity_below(mask: int, mode: int) -> float:
    return -1.0 if bin(mask & ((1 << mode) - 1)).count("1") % 2 else 1.0


def _bond_list(n_sites, boundary):
    bonds = [(i, i + 1) for i in range(n_sites - 1)]
    if boundary == "pbc" and n_sites > 2:
        bonds.append((n_sites - 1, 0))
    return bonds


class Sector:
    def __init__(self, n_sites, n_up, n_dn):
        self.N = n_sites
        states = []
        for ups in combinations(range(n_sites), n_up):
            mu = sum(1 << (2 * i) for i in ups)
            for dns in combinations(range(n_sites), n_dn):
                states.append(mu | sum(1 << (2 * i + 1) for i in dns))
        self.states = np.asarray(states, dtype=np.int64)
        self.index = {int(s): k for k, s in enumerate(states)}
        self.dim = len(states)

    def occ(self, site, spin):
        return (self.states >> (2 * site + spin)) & 1


def heff(sec: Sector, t_hop, U, gamma, boundary):
    n = sec.N
    H = np.zeros((sec.dim, sec.dim), dtype=np.complex128)
    diag = np.zeros(sec.dim, dtype=np.complex128)
    for j in range(n):
        nu, nd = sec.occ(j, UP), sec.occ(j, DN)
        diag += U * (nu - 0.5) * (nd - 0.5) - 1j * gamma * nu * nd
    H[np.diag_indices(sec.dim)] = diag
    for col, s in enumerate(sec.states.tolist()):
        for (i, j) in _bond_list(n, boundary):
            for spin in (UP, DN):
                mi, mj = 2 * i + spin, 2 * j + spin
                for create, destroy in ((mi, mj), (mj, mi)):
                    if (s >> destroy) & 1 and not (s >> create) & 1:
                        sign = _parity_below(s, destroy)
                        s1 = s ^ (1 << destroy)
                        sign *= _parity_below(s1, create)
                        H[sec.index[s1 | (1 << create)], col] += -t_hop * sign
    return H


def pair_jump_maps(src: Sector, dst: Sector):
    """For each site j: (source indices, target indices, signs) of c_{j dn} c_{j up}."""
    maps = []
    for j in range(src.N):
        mu, md = 2 * j, 2 * j + 1
        cols, rows, signs = [], [], []
        for col, s in enumerate(src.states.tolist()):
            if (s >> mu) & 1 and (s >> md) & 1:
                sign = _parity_below(s, mu)
                s1 = s ^ (1 << mu)
                sign *= _parity_below(s1, md)
                cols.append(col)
                rows.append(dst.index[s1 ^ (1 << md)])
                signs.append(sign)
        maps.append((np.asarray(cols, int), np.asarray(rows, int), np.asarray(signs, float)))
    return maps


def spin_pair_operator(sec: Sector, i: int, j: int):
    """Sparse S_i . S_j in a fixed (N_up, N_dn) sector (all signs are +1)."""
    szi = 0.5 * (sec.occ(i, UP) - sec.occ(i, DN))
    szj = 0.5 * (sec.occ(j, UP) - sec.occ(j, DN))
    rows, cols, vals = list(range(sec.dim)), list(range(sec.dim)), list(szi * szj)
    for col, s in enumerate(sec.states.tolist()):
        for a, b in ((i, j), (j, i)):
            # S+_a S-_b: a has only down -> up, b has only up -> down.
            if ((s >> (2 * a + 1)) & 1 and not (s >> (2 * a)) & 1
                    and (s >> (2 * b)) & 1 and not (s >> (2 * b + 1)) & 1):
                s1 = s ^ (1 << (2 * a + 1)) ^ (1 << (2 * a)) ^ (1 << (2 * b)) ^ (1 << (2 * b + 1))
                rows.append(sec.index[s1])
                cols.append(col)
                vals.append(0.5)
    return sp.csr_matrix((vals, (rows, cols)), shape=(sec.dim, sec.dim), dtype=np.complex128)


def single_occupancy(sec: Sector, i: int):
    return ((sec.occ(i, UP) + sec.occ(i, DN)) == 1).astype(float)


def dark_subspace(H, sec: Sector, tol=1e-9):
    """Orthonormal basis of the largest H_eff-invariant subspace without doublons.

    On doublon-free vectors H_eff acts as H, so these are exactly the states that
    never acquire a doublon amplitude (dark states)."""
    no_doublon = np.ones(sec.dim, dtype=bool)
    for j in range(sec.N):
        no_doublon &= ~((sec.occ(j, UP) == 1) & (sec.occ(j, DN) == 1))
    idx = np.nonzero(no_doublon)[0]
    basis = np.zeros((sec.dim, idx.size), dtype=np.complex128)
    basis[idx, np.arange(idx.size)] = 1.0
    scale = max(1.0, float(np.max(np.sum(np.abs(H), axis=1))))
    while basis.shape[1]:
        image = H @ basis
        leak = image - basis @ (basis.conj().T @ image)
        _, s, vh = np.linalg.svd(leak, full_matrices=True)
        rank = int(np.sum(s > tol * scale))
        if rank == 0:
            break
        basis = basis @ vh[rank:].conj().T
    if basis.shape[1]:
        resid = H @ basis - basis @ (basis.conj().T @ H @ basis)
        if np.linalg.norm(resid) > 1e-7 * scale:
            raise RuntimeError("Dark subspace is not invariant under H_eff.")
    return basis


def _dephased(Pk, Fk, H, energy_tol=1e-8):
    """Time-averaged dark block: return (eigvecs in full space, dephased density, oscillating weight)."""
    m = Pk.shape[1]
    if m == 0:
        return np.zeros((Fk.shape[0], 0)), np.zeros((0, 0)), 0.0
    Hd = Pk.conj().T @ H @ Pk
    Hd = 0.5 * (Hd + Hd.conj().T)
    E, U = np.linalg.eigh(Hd)
    vecs = Pk @ U
    R = vecs.conj().T @ Fk @ vecs
    same = np.abs(E[:, None] - E[None, :]) <= energy_tol * max(1.0, np.max(np.abs(E)))
    oscillating = float(np.linalg.norm(R[~same]))
    R = np.where(same, R, 0.0)
    return vecs, 0.5 * (R + R.conj().T), oscillating


def _integrated_density(Hreg, F):
    """X = int_0^inf exp(-i Hreg s) F exp(i Hreg^dag s) ds, i.e. Hreg X - X Hreg^dag = -i F.

    One complex Schur form Hreg = Z T Z^dag serves both sides:
    T Y - Y T^dag = -i Z^dag F Z, solved by LAPACK ztrsyl (op(B) = B^H, isgn=-1).
    """
    T, Z = sla.schur(Hreg, output="complex")
    rhs = Z.conj().T @ (-1j * F) @ Z
    Y, scale, info = ztrsyl(T, T, rhs, trana="N", tranb="C", isgn=-1)
    if info < 0:
        raise RuntimeError(f"ztrsyl failed (info={info})")
    if info > 0:
        print("[warning] ztrsyl: close eigenvalues, perturbed solution used", flush=True)
    return Z @ (Y / scale) @ Z.conj().T


def initial_vector(initial: str, sec: Sector):
    n = sec.N
    psi = np.zeros(sec.dim, dtype=np.complex128)
    if initial == "neel":
        mask = sum((1 << (2 * j)) if j % 2 == 0 else (1 << (2 * j + 1)) for j in range(n))
        psi[sec.index[mask]] = 1.0
    elif initial == "singlet":
        for choice in range(2 ** (n // 2)):
            mask, amp = 0, 1.0
            for p in range(n // 2):
                left, right = 2 * p, 2 * p + 1
                if (choice >> p) & 1:      # |down, up> with amplitude -1/sqrt2
                    mask |= (1 << (2 * left + 1)) | (1 << (2 * right))
                    amp *= -1.0 / np.sqrt(2.0)
                else:                      # |up, down> with amplitude +1/sqrt2
                    mask |= (1 << (2 * left)) | (1 << (2 * right + 1))
                    amp *= 1.0 / np.sqrt(2.0)
            psi[sec.index[mask]] = amp
    elif initial == "dicke":
        for ups in combinations(range(n), n // 2):
            mask = sum((1 << (2 * i)) if i in ups else (1 << (2 * i + 1)) for i in range(n))
            psi[sec.index[mask]] = 1.0
        psi /= np.linalg.norm(psi)
    else:
        raise ValueError(initial)
    return psi


def long_time_limits(initial: str, n_sites: int, boundary: str, t_hop: float, U: float,
                     gamma: float, pairs, verbose: bool = False):
    """Exact constant-loss t->infinity limits in the format of theory_predictions()."""
    started = time.perf_counter()
    a_top = n_sites // 2
    max_events = a_top
    pairs = [tuple(map(int, p)) for p in pairs]
    sectors = {a: Sector(n_sites, a, a) for a in range(a_top, -1, -1)}
    psi0 = initial_vector(initial, sectors[a_top])
    F = np.outer(psi0, psi0.conj())

    event_prob = np.zeros(max_events + 1)
    s2_by_sector = np.full(max_events + 1, np.nan)
    all_pairs = [(i, j) for i in range(n_sites) for j in range(i + 1, n_sites)]
    num_all = np.zeros(len(all_pairs))
    den_all = np.zeros(len(all_pairs))
    s2_total = 0.0
    no_loss = {}
    oscillating = {}
    dark_dims = {}

    for a in range(a_top, -1, -1):
        sec = sectors[a]
        n_events = a_top - a
        if a == 0:
            event_prob[n_events] = float(np.real(np.trace(F)))
            s2_by_sector[n_events] = 0.0
            break
        H = heff(sec, t_hop, U, gamma, boundary)
        P = dark_subspace(H, sec)
        dark_dims[f"({a},{a})"] = int(P.shape[1])
        vecs, R, osc = _dephased(P, F, H)
        oscillating[f"({a},{a})"] = osc
        p_k = float(np.real(np.trace(R)))
        event_prob[n_events] = p_k

        # Observables of the time-averaged dark state of this sector.
        s2_k = 0.0
        corr_k = np.zeros(len(all_pairs))
        occ_k = np.zeros(len(all_pairs))
        if P.shape[1]:
            rho = vecs @ R @ vecs.conj().T
            occs = [single_occupancy(sec, i) for i in range(n_sites)]
            s2_k = 0.75 * sum(float(np.real(np.sum(o * np.diag(rho)))) for o in occs)
            pair_cache = {}
            for i in range(n_sites):
                for j in range(i + 1, n_sites):
                    val = float(np.real(np.trace(spin_pair_operator(sec, i, j) @ rho)))
                    pair_cache[(i, j)] = val
                    s2_k += 2.0 * val
            for k, (i, j) in enumerate(all_pairs):
                corr_k[k] = pair_cache[(i, j)]
                occ_k[k] = float(np.real(np.sum(occs[i] * occs[j] * np.diag(rho))))
        s2_total += s2_k
        num_all += corr_k
        den_all += occ_k
        if p_k > 1e-12:
            s2_by_sector[n_events] = s2_k / p_k
        if a == a_top:
            no_loss = {
                "probability": p_k,
                "S2": s2_k / p_k if p_k > 1e-12 else None,
                "conditioned_corr": {f"{i},{j}": (float(c / o) if o > 1e-12 else None)
                                     for (i, j), c, o in zip(all_pairs, corr_k, occ_k)},
            }

        # Weight fed into the next sector over all time.
        Q_F = F - P @ (P.conj().T @ F @ P) @ P.conj().T if P.shape[1] else F
        Hreg = H - 1j * (P @ P.conj().T) if P.shape[1] else H
        X = _integrated_density(Hreg, Q_F)
        dst = sectors[a - 1]
        F_next = np.zeros((dst.dim, dst.dim), dtype=np.complex128)
        for cols, rows, signs in pair_jump_maps(sec, dst):
            if cols.size:
                F_next[np.ix_(rows, rows)] += 2.0 * gamma * np.outer(signs, signs) * X[np.ix_(cols, cols)]
        F = 0.5 * (F_next + F_next.conj().T)
        if verbose:
            print(f"  sector ({a},{a}) dim={sec.dim} dark={P.shape[1]} p={p_k:.6f} "
                  f"[{time.perf_counter() - started:.0f}s]", flush=True)

    total = float(np.sum(event_prob))
    particle_fraction = float(np.dot(event_prob, n_sites - 2 * np.arange(max_events + 1)) / n_sites)
    conditioned_all = {f"{i},{j}": (float(c / d) if d > 1e-9 else None)
                       for (i, j), c, d in zip(all_pairs, num_all, den_all)}
    no_loss_all = no_loss.get("conditioned_corr")
    return {
        "event_probability": event_prob,
        "particle_fraction": particle_fraction,
        "no_loss_probability": float(no_loss.get("probability", 0.0)),
        "full_ensemble_S2": float(s2_total),
        "no_loss_S2": no_loss.get("S2"),
        "sector_S2_by_event_count": s2_by_sector,
        "conditioned_spin_correlation_all_pairs": conditioned_all,
        "no_loss_conditioned_spin_correlation_all_pairs": no_loss_all,
        **select_pairs(conditioned_all, no_loss_all, pairs),
        "pairs": [list(p) for p in pairs],
        "probability_sum": total,
        "dark_subspace_dimensions": dark_dims,
        "oscillating_dark_coherence_norm": oscillating,
        "method": "exact sector-resolved Lindblad asymptotics (Sylvester equations), time-averaged dark states",
        "boundary": boundary, "t_hop": t_hop, "U": U, "gamma": gamma, "initial": initial, "N": n_sites,
        "runtime_s": time.perf_counter() - started,
    }


def select_pairs(conditioned_all, no_loss_all, pairs):
    def pick(table):
        if table is None:
            return None
        keys = [f"{min(i, j)},{max(i, j)}" for i, j in pairs]
        if any(k not in table for k in keys):
            raise KeyError("pair not available")
        return [table[k] for k in keys]
    return {"conditioned_spin_correlation_by_pair": pick(conditioned_all),
            "no_loss_conditioned_spin_correlation_by_pair": pick(no_loss_all)}


TABLE_FILE = Path(__file__).with_name("exact_long_time_limits_table.json")
_KEY_FIELDS = ("initial", "N", "boundary", "t_hop", "U", "gamma")


def _matches(entry, key):
    return all(entry.get(k) == key[k] if isinstance(key[k], str)
               else abs(float(entry.get(k, np.nan)) - float(key[k])) < 1e-12 for k in _KEY_FIELDS)


def to_json(limits):
    out = {}
    for k, v in limits.items():
        if isinstance(v, np.ndarray):
            out[k] = [None if not np.isfinite(x) else float(x) for x in v]
        else:
            out[k] = v
    return out


def from_json(data):
    out = dict(data)
    for k in ("event_probability", "sector_S2_by_event_count"):
        out[k] = np.asarray([np.nan if x is None else x for x in data[k]], dtype=float)
    return out


def cached_long_time_limits(cache_file: Path, initial, n_sites, boundary, t_hop, U, gamma, pairs):
    """Precomputed table -> per-run cache -> compute (and cache)."""
    key = {"initial": initial, "N": int(n_sites), "boundary": boundary, "t_hop": float(t_hop),
           "U": float(U), "gamma": float(gamma)}
    candidates = []
    if TABLE_FILE.is_file():
        candidates += [("table", e) for e in json.loads(TABLE_FILE.read_text()).get("entries", [])]
    if cache_file.is_file():
        candidates.append(("cache", json.loads(cache_file.read_text())))
    for source, entry in candidates:
        if not _matches(entry, key):
            continue
        try:
            picked = select_pairs(entry.get("conditioned_spin_correlation_all_pairs"),
                                  entry.get("no_loss_conditioned_spin_correlation_all_pairs"), pairs)
        except KeyError:
            continue
        print(f"Exact long-time limits loaded from the {source} ({TABLE_FILE.name if source == 'table' else cache_file}).",
              flush=True)
        return from_json({**entry, **picked, "pairs": [list(map(int, p)) for p in pairs]})
    print("Computing exact long-time limits (N=8 takes tens of minutes and ~6 GB) ...", flush=True)
    limits = long_time_limits(initial, n_sites, boundary, t_hop, U, gamma, pairs, verbose=True)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({**to_json(limits), **key}, indent=2))
    return limits


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--N", type=int, required=True)
    p.add_argument("--initial", choices=("neel", "singlet", "dicke"), required=True)
    p.add_argument("--boundary", choices=("pbc", "obc"), default="pbc")
    p.add_argument("--U", type=float, default=10.0)
    p.add_argument("--gamma", type=float, default=10.0)
    p.add_argument("--t-hop", type=float, default=1.0)
    args = p.parse_args()
    pairs = [(0, j) for j in range(1, min(4, args.N - 1) + 1)]
    res = long_time_limits(args.initial, args.N, args.boundary, args.t_hop, args.U, args.gamma, pairs, verbose=True)
    print(json.dumps(to_json(res), indent=2))
