#!/usr/bin/env python3
"""Exact time-resolved spectral function of the pair-loss Hubbard chain.

What is computed
----------------
For each (U, gamma, t0) the retarded local Green function

    G^R(omega; t0) = -i int_0^inf dtau e^{i omega tau - eta tau}
                     Tr( c e^{L tau} [ c^dag rho(t0) + rho(t0) c^dag ] )

with the quantum regression theorem for the full Lindbladian L (Hubbard H +
pair-loss jumps L_j = sqrt(2 gamma) c_{j dn} c_{j up}).
A(omega; t0) = -Im G^R / pi is split into particle ADDITION (c^dag rho) and
REMOVAL (rho c^dag) parts.  rho(t0) is obtained by evolving the initial state
EXACTLY with the same Lindbladian (no trajectories, no time step).

Initial states (--initial, comma list; one output folder each)
  neel       |up dn up dn ...>
  singlet    product of nearest-neighbour singlets on (0,1),(2,3),...
  dicke      dark state: fully symmetric spin state S=N/2, S_z=0, one fermion
             per site.  Immune to loss: A(omega; t0) must not depend on t0.
  ground     ground state of the loss-free Hubbard chain (half filling)
  mixed_mott equal mixture of all singly occupied S_z=0 configurations

How (why it is cheap)
---------------------
rho(t) is block-diagonal in (N_up, N_dn); pair loss only moves weight from a
sector to the sector with one up AND one down fermion fewer.  Both the
evolution of rho and the Green function therefore live in a few small blocks
(at most ~1300 numbers per block for N=4).  Inside a block the no-jump
generator X -> -i(H_eff,r X - X H_eff,q^dag) is diagonal in the eigenbases of
H_eff, so the Laplace transform is evaluated directly at every frequency:
no time grid, no FFT, exact sum rules.  The jump terms are included exactly.

Classification at every t0 (frame-independent: does not assume omega=0 is the
Fermi level, because after loss the density is no longer one per site)
  omega_+ : lowest addition-pole energy reached by 2% of the addition weight
  omega_- : highest removal-pole energy reached by 2% of the removal weight
  Delta    = omega_+ - omega_-   (single-particle gap; Fermi level mu* in between)
  kappa_+- : damping (HWHM) of the poles at the two edges
  Delta_res: finite-size resolution = U=0 kinetic level spacing at the Fermi level

  0 MOTT        density ~ 1, Delta > Delta_res, both edges coherent (kappa < Delta/2)
  1 LOSS_FILLED Delta > Delta_res but an edge is overdamped (kappa >= Delta/2):
                the band is broadened over the Fermi level by loss.  The weight
                there is incoherent (particles are lost before they hop): not a metal.
  2 GAPLESS     density ~ 1 and Delta <= Delta_res: no gap resolved at this size
  3 UNRESOLVED  numerically ill-conditioned (near an exceptional point)
  4 DOPED       particles lost (density < 0.98) and Delta <= Delta_res: holes make the
                lower Hubbard band partly empty -> gapless, metal-like (doped Mott)
  5 EMPTY       removal weight < 1e-3: (almost) all particles lost

Exact facts (checked numerically):
 * int A_add = 1 - n_sigma, int A_rem = n_sigma at every t0.
 * Every addition onto an occupied site creates a doublon: kappa >= gamma there.
 * The Dicke state is stationary: its spectra are t0-independent.

Usage
-----
  python dissipative_spectral_function.py                       # N=4, neel/singlet/dicke, t0=0..40
  python dissipative_spectral_function.py --initial neel --t0 0,5,10 --workers 8
  python dissipative_spectral_function.py --plot-only --data OUT/neel/spectral_scan.npz
  python dissipative_spectral_function.py --self-test           # brute-force check
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    # Force (not setdefault): clusters often pre-set OMP_NUM_THREADS to the
    # allocated core count, which with N workers gives N x cores BLAS threads.
    os.environ[_var] = os.environ.get("DSF_THREADS", "1")

import argparse
import concurrent.futures
import csv
import json
import math
import time
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.linalg.lapack import ztrsyl
from scipy.sparse.linalg import expm_multiply

UP, DN = 0, 1
MOTT, LOSS_FILLED, GAPLESS, UNRESOLVED, DOPED, EMPTY = 0, 1, 2, 3, 4, 5
CLASS_NAMES = {MOTT: "mott_insulator", LOSS_FILLED: "loss_filled_gap",
               GAPLESS: "no_gap_resolved", UNRESOLVED: "unresolved",
               DOPED: "doped_gapless", EMPTY: "empty"}
CLASS_LABELS = {MOTT: "Mott insulator (coherent gap)",
                LOSS_FILLED: "Gap filled by loss (overdamped, not metallic)",
                GAPLESS: "No gap resolved, half filling (metal-like)",
                UNRESOLVED: "Numerically unresolved",
                DOPED: "Holes from loss, gapless (doped, metal-like)",
                EMPTY: "Empty lattice (particles lost)"}
CLASS_COLORS = {MOTT: "#2b5c8a", LOSS_FILLED: "#e69f3c", GAPLESS: "#8fd0c0",
                UNRESOLVED: "#bdbdbd", DOPED: "#b0478f", EMPTY: "#f0ead6"}
INITIAL_KINDS = ("neel", "singlet", "dicke", "ground", "mixed_mott")


# =============================================================================
# Fock space in (N_up, N_dn) sectors.  Mode m = 2*site + spin (site-major
# Jordan-Wigner order, as in the group's code); bit m of an int is n_m.
# =============================================================================
def _parity_below(mask: int, mode: int) -> float:
    return -1.0 if bin(mask & ((1 << mode) - 1)).count("1") % 2 else 1.0


class Fock:
    def __init__(self, n_sites: int):
        self.N = n_sites
        self._basis: dict = {}
        self._index: dict = {}

    def valid(self, sec) -> bool:
        return 0 <= sec[0] <= self.N and 0 <= sec[1] <= self.N

    def basis(self, sec):
        if sec not in self._basis:
            states = []
            for ups in combinations(range(self.N), sec[0]):
                mu = sum(1 << (2 * i) for i in ups)
                for dns in combinations(range(self.N), sec[1]):
                    states.append(mu | sum(1 << (2 * i + 1) for i in dns))
            self._basis[sec] = states
            self._index[sec] = {s: k for k, s in enumerate(states)}
        return self._basis[sec]

    def index(self, sec):
        self.basis(sec)
        return self._index[sec]


def bond_list(n_sites: int, bc: str):
    bonds = [(i, i + 1, 1.0) for i in range(n_sites - 1)]
    if bc in ("pbc", "apbc") and n_sites > 2:
        bonds.append((n_sites - 1, 0, 1.0 if bc == "pbc" else -1.0))
    return bonds


def resolve_bc(n_sites: int, bc: str) -> str:
    """'auto' picks the open-shell boundary condition (a U=0 level at the Fermi
    energy, so the free cluster is gapless): PBC for N%4==0, APBC otherwise."""
    if bc != "auto":
        return bc
    if n_sites % 2:
        raise ValueError("half filling needs an even number of sites")
    return "pbc" if n_sites % 4 == 0 else "apbc"


def hamiltonian(fock: Fock, sec, t, U, gamma, bc) -> np.ndarray:
    """H_eff = -t sum (c^dag c + h.c.) + U sum (n_up-1/2)(n_dn-1/2) - i gamma sum n_up n_dn."""
    basis, idx = fock.basis(sec), fock.index(sec)
    H = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    bonds = bond_list(fock.N, bc)
    for col, s in enumerate(basis):
        diag = 0.0 + 0.0j
        for j in range(fock.N):
            nu, nd = (s >> (2 * j)) & 1, (s >> (2 * j + 1)) & 1
            diag += U * (nu - 0.5) * (nd - 0.5) - 1j * gamma * nu * nd
        H[col, col] = diag
        for (i, j, phase) in bonds:
            for spin in (UP, DN):
                mi, mj = 2 * i + spin, 2 * j + spin
                for create, destroy in ((mi, mj), (mj, mi)):
                    if (s >> destroy) & 1 and not (s >> create) & 1:
                        sign = _parity_below(s, destroy)
                        s1 = s ^ (1 << destroy)
                        sign *= _parity_below(s1, create)
                        H[idx[s1 | (1 << create)], col] += -t * phase * sign
    return H


def annihilation(fock: Fock, mode: int, r):
    """Matrix of c_mode from sector r to sector r - e_spin; shape (dim q, dim r)."""
    spin = mode % 2
    q = (r[0] - (spin == UP), r[1] - (spin == DN))
    br, iq = fock.basis(r), fock.index(q)
    M = np.zeros((len(fock.basis(q)), len(br)))
    for col, s in enumerate(br):
        if (s >> mode) & 1:
            M[iq[s ^ (1 << mode)], col] = _parity_below(s, mode)
    return M


def pair_annihilation(fock: Fock, site: int, r):
    """Matrix of c_{site,dn} c_{site,up} from sector r to r - (1,1)."""
    q = (r[0] - 1, r[1] - 1)
    br, iq = fock.basis(r), fock.index(q)
    M = np.zeros((len(fock.basis(q)), len(br)))
    mu, md = 2 * site, 2 * site + 1
    for col, s in enumerate(br):
        if (s >> mu) & 1 and (s >> md) & 1:
            sign = _parity_below(s, mu)
            s1 = s ^ (1 << mu)
            sign *= _parity_below(s1, md)
            M[iq[s1 ^ (1 << md)], col] = sign
    return M


def _apply_creators(modes):
    """c^dag_{m0} c^dag_{m1} ... |0>  ->  (mask, sign) or None."""
    mask, sign = 0, 1.0
    for m in reversed(modes):
        if (mask >> m) & 1:
            return None
        sign *= _parity_below(mask, m)
        mask |= 1 << m
    return mask, sign


# =============================================================================
# Initial states (all at half filling, sector (N/2, N/2))
# =============================================================================
def initial_state(fock: Fock, t, U, bc, kind: str):
    N = fock.N
    if N % 2:
        raise ValueError("even N required")
    sec = (N // 2, N // 2)
    basis, idx = fock.basis(sec), fock.index(sec)
    dim = len(basis)
    info = {}
    if kind == "ground":
        E, V = np.linalg.eigh(hamiltonian(fock, sec, t, U, 0.0, bc))
        g = int(np.sum(E < E[0] + 1e-8 * max(1.0, abs(E[0]))))
        rho = V[:, :g] @ V[:, :g].conj().T / g
        info["ground_degeneracy"] = g
    elif kind == "mixed_mott":
        single = [k for k, s in enumerate(basis)
                  if all(((s >> (2 * j)) & 1) + ((s >> (2 * j + 1)) & 1) == 1 for j in range(N))]
        rho = np.zeros((dim, dim), complex)
        rho[single, single] = 1.0 / len(single)
    else:
        psi = np.zeros(dim, complex)
        if kind == "neel":
            mask, sign = _apply_creators([2 * j + (UP if j % 2 == 0 else DN) for j in range(N)])
            psi[idx[mask]] = sign
        elif kind == "singlet":
            # prod_k (c^dag_{i up} c^dag_{j dn} - c^dag_{i dn} c^dag_{j up}) / sqrt2 |0>
            terms = [([], 1.0)]
            for k in range(N // 2):
                i, j = 2 * k, 2 * k + 1
                pair = [([2 * i + UP, 2 * j + DN], 1.0), ([2 * i + DN, 2 * j + UP], -1.0)]
                terms = [(m1 + m2, c1 * c2 / math.sqrt(2)) for m1, c1 in terms for m2, c2 in pair]
            for modes, coef in terms:
                res = _apply_creators(modes)
                if res is not None:
                    psi[idx[res[0]]] += coef * res[1]
        elif kind == "dicke":
            # (S^-_tot)^{N/2} |up up ... up>, normalised: S = N/2, S_z = 0
            cur = (N, 0)
            v = np.zeros(len(fock.basis(cur)), complex)
            v[0] = 1.0
            for _ in range(N // 2):
                nxt = (cur[0] - 1, cur[1] + 1)
                mid = (cur[0] - 1, cur[1])
                Sm = sum(annihilation(fock, 2 * j + DN, nxt).T @ annihilation(fock, 2 * j + UP, cur)
                         for j in range(N))
                v = Sm @ v
                v /= np.linalg.norm(v)
                cur = nxt
            psi = v
        else:
            raise ValueError(f"unknown initial state {kind}")
        psi /= np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj())
    return sec, rho, info


def kinetic_resolution(n_sites: int, bc: str, t: float) -> float:
    """Finite-size gap resolution from the U=0 single-particle spectrum."""
    h = np.zeros((n_sites, n_sites))
    for (i, j, ph) in bond_list(n_sites, bc):
        h[i, j] += -t * ph
        h[j, i] += -t * ph
    eps = np.sort(np.linalg.eigvalsh(h))
    nf = n_sites // 2
    homo, lumo = eps[nf - 1], eps[nf]
    if lumo - homo > 1e-9:
        return float(lumo - homo)
    above = eps[eps > lumo + 1e-9]
    return float(above[0] - lumo) if above.size else float("inf")


def lieb_wu_gap(U: float, t: float = 1.0) -> float:
    """Thermodynamic-limit charge gap of the half-filled 1D Hubbard model."""
    from scipy import integrate, special
    if U <= 0:
        return 0.0
    f = lambda x: special.j1(x) / (x * (1.0 + np.exp(min(x * U / (2 * t), 700.0))))
    val, _ = integrate.quad(f, 0, np.inf, limit=400)
    return float(U - 4 * t + 8 * t * val)


# =============================================================================
# Sector data, exact evolution of rho(t0)
# =============================================================================
class SectorCache:
    """H_eff of each sector with eigen and Schur decompositions."""

    def __init__(self, fock, t, U, gamma, bc):
        self.fock, self.t, self.U, self.gamma, self.bc = fock, t, U, gamma, bc
        self.data = {}

    def get(self, sec):
        if sec not in self.data:
            H = hamiltonian(self.fock, sec, self.t, self.U, self.gamma, self.bc)
            E, V = sla.eig(H)
            Vinv = sla.inv(V)
            cond = float(np.linalg.norm(V, 2) * np.linalg.norm(Vinv, 2))
            T, Q = sla.schur(H, output="complex")
            self.data[sec] = dict(H=H, E=E, V=V, Vinv=Vinv, cond=cond, T=T, Q=Q)
        return self.data[sec]


def evolve_reference(fock, cache, sec0, rho0, gamma, times):
    """Exact Lindblad evolution of a state in sector sec0.  Returns, for each
    time, a list of (sector, rho_block) for the sectors reached by pair loss."""
    a, b = sec0
    secs = [(a - k, b - k) for k in range(min(a, b) + 1)] if gamma > 0 else [sec0]
    dims = [len(fock.basis(s)) for s in secs]
    offs = np.cumsum([0] + [d * d for d in dims])
    n = len(secs)
    grid = [[None] * n for _ in range(n)]
    for k, s in enumerate(secs):
        H = sp.csr_matrix(cache.get(s)["H"])
        I = sp.identity(dims[k], format="csr", dtype=complex)
        # column-major vec: vec(A X B) = (B^T kron A) vec(X)
        grid[k][k] = -1j * (sp.kron(I, H) - sp.kron(H.conj(), I))
        if k + 1 < n:
            J = None
            for j in range(fock.N):
                Lj = sp.csr_matrix(math.sqrt(2.0 * gamma) * pair_annihilation(fock, j, s))
                term = sp.kron(Lj.conj(), Lj)
                J = term if J is None else J + term
            grid[k + 1][k] = J
    for k in range(n):
        for l in range(n):
            if grid[k][l] is None and k == l:
                grid[k][l] = sp.csr_matrix((dims[k] ** 2, dims[k] ** 2))
    Lv = sp.bmat(grid, format="csr")
    v = np.zeros(offs[-1], complex)
    v[:offs[1]] = rho0.reshape(-1, order="F")
    out, current = [], 0.0
    for t0 in times:
        if t0 - current > 1e-14:
            v = expm_multiply(Lv * (t0 - current), v)
            current = t0
        blocks = [(s, v[offs[k]:offs[k + 1]].reshape(dims[k], dims[k], order="F").copy())
                  for k, s in enumerate(secs)]
        out.append(blocks)
    return out


# =============================================================================
# Green-function families (rho-independent part is prepared once and reused)
# =============================================================================
def prepare_family(fock, cache, sec, mode, kind, gamma, cond_limit):
    """Block hierarchy for adding (kind='add') or removing ('rem') a particle in
    mode `mode` from a state living in sector `sec`.  Each level is a block of
    operators H_q -> H_r with r = q + e_spin; jumps lower both by (1,1)."""
    spin = mode % 2
    e = (1, 0) if spin == UP else (0, 1)
    if kind == "add":
        q, r = sec, (sec[0] + e[0], sec[1] + e[1])
    else:
        r, q = sec, (sec[0] - e[0], sec[1] - e[1])
    if not (fock.valid(q) and fock.valid(r)):
        return None
    chain, rr, qq = [], r, q
    while True:
        chain.append((rr, qq))
        if gamma > 0 and qq[0] >= 1 and qq[1] >= 1:
            rr, qq = (rr[0] - 1, rr[1] - 1), (qq[0] - 1, qq[1] - 1)
        else:
            break
    cond = max(max(cache.get(x)["cond"], cache.get(y)["cond"]) for x, y in chain)
    use_eigen = cond < cond_limit

    def P(s):
        return cache.get(s)["V"] if use_eigen else cache.get(s)["Q"]

    def Pinv(s):
        d = cache.get(s)
        return d["Vinv"] if use_eigen else d["Q"].conj().T

    levels = []
    for li, (rr, qq) in enumerate(chain):
        dr, dq = cache.get(rr), cache.get(qq)
        lev = {"C": P(qq).conj().T @ annihilation(fock, mode, rr) @ P(rr)}
        if use_eigen:
            lev["lam"] = -1j * (dr["E"][:, None] - np.conj(dq["E"])[None, :])
        else:
            lev["A0"] = -1j * dr["T"]
            lev["B"] = -1j * dq["T"]
        if li + 1 < len(chain):
            r2, q2 = chain[li + 1]
            amp = math.sqrt(2.0 * gamma)
            lev["A"] = [amp * Pinv(r2) @ pair_annihilation(fock, j, rr) @ P(rr) for j in range(fock.N)]
            lev["Bj"] = [amp * Pinv(q2) @ pair_annihilation(fock, j, qq) @ P(qq) for j in range(fock.N)]
        levels.append(lev)

    r0, q0 = chain[0]
    dr, dq = cache.get(r0), cache.get(q0)
    c_qr = annihilation(fock, mode, r0)
    return dict(kind=kind, sec=sec, r=r0, q=q0, use_eigen=use_eigen, levels=levels,
                cond=cond, cdag=c_qr.T, c=c_qr,
                Pinv_r=Pinv(r0), Pinv_q=Pinv(q0),
                Vinv_r=dr["Vinv"], Vinv_q=dq["Vinv"],
                Ce=dq["V"].conj().T @ c_qr @ dr["V"],
                eps=(dr["E"].real[:, None] - dq["E"].real[None, :]).ravel(),
                kappa=(-dr["E"].imag[:, None] - dq["E"].imag[None, :]).ravel(),
                Vinv_rho=(dq if kind == "add" else dr)["Vinv"],
                shape=(len(dr["E"]), len(dq["E"])))


def family_X0(fam, rho):
    return fam["cdag"] @ rho if fam["kind"] == "add" else rho @ fam["cdag"]


def family_green(fam, X0, omegas, eta):
    """(G_full, G_no_jump) on the omega grid for one family and one rho block."""
    levels = fam["levels"]
    x0 = fam["Pinv_r"] @ X0 @ fam["Pinv_q"].conj().T
    nW = len(omegas)
    G_full = np.zeros(nW, complex)
    G_top = np.zeros(nW, complex)
    if fam["use_eigen"]:
        size = max(x0.size, 1)
        chunk = max(1, min(nW, int(1.5e8 // (16 * size))))
        for s0 in range(0, nW, chunk):
            z = (1j * omegas[s0:s0 + chunk] - eta)[:, None, None]
            y = -x0[None] / (z + levels[0]["lam"][None])
            for li, lev in enumerate(levels):
                if li > 0:
                    y = rhs / (z + lev["lam"][None])
                val = np.einsum("wab,ba->w", y, lev["C"])
                G_full[s0:s0 + chunk] += -1j * val
                if li == 0:
                    G_top[s0:s0 + chunk] = -1j * val
                if "A" in lev:
                    rhs = -sum((Aj @ y) @ Bj.conj().T for Aj, Bj in zip(lev["A"], lev["Bj"]))
        return G_full, G_top
    for k, om in enumerate(omegas):            # Schur path (near exceptional points)
        z = 1j * om - eta
        rhs = -x0
        for li, lev in enumerate(levels):
            A = lev["A0"] + z * np.eye(lev["A0"].shape[0])
            y, scale, info = ztrsyl(A, lev["B"], rhs, tranb="C")
            if info < 0:
                raise RuntimeError(f"ztrsyl failed (info={info})")
            y = y / scale
            val = np.sum(y * lev["C"].T)
            G_full[k] += -1j * val
            if li == 0:
                G_top[k] = -1j * val
            if "A" in lev:
                rhs = -sum(Aj @ y @ Bj.conj().T for Aj, Bj in zip(lev["A"], lev["Bj"]))
    return G_full, G_top


def family_poles(fam, X0, rho):
    """Exact poles/residues of the no-jump block (always in the eigenbasis).
    Band edges use only poles whose rho-side index carries a dominant population
    of rho on the right eigenvectors of H_eff; the small doublon-rich components
    of a non-stationary rho give transient satellites, which stay in A(omega)."""
    xe = fam["Vinv_r"] @ X0 @ fam["Vinv_q"].conj().T
    w = (xe * fam["Ce"].T).ravel()
    pop = np.real(np.diag(fam["Vinv_rho"] @ rho @ fam["Vinv_rho"].conj().T))
    dom = pop >= 0.3 * max(pop.max(), 1e-300)
    nr, nq = fam["shape"]
    if fam["kind"] == "add":
        mask = np.broadcast_to(dom[None, :], (nr, nq)).ravel()
    else:
        mask = np.broadcast_to(dom[:, None], (nr, nq)).ravel()
    return dict(w=w, eps=fam["eps"], kappa=fam["kappa"], dominant=mask,
                exact=np.trace(fam["c"] @ X0))


def edge_from_poles(poles, side, frac=0.02, window=0.10):
    """Band edge = energy where the cumulative |residue| (from the Fermi side)
    first reaches `frac`; damping = |w|-weighted kappa up to cumulative `window`."""
    if poles is None or poles["w"].size == 0:
        return float("nan"), float("nan")
    w = np.abs(poles["w"])
    keep = (w > 1e-14 * max(w.max(), 1e-300)) & poles["dominant"]
    if not np.any(keep):
        return float("nan"), float("nan")
    eps, kap, w = poles["eps"][keep], poles["kappa"][keep], w[keep]
    order = np.argsort(eps) if side == "add" else np.argsort(-eps)
    eps, kap, w = eps[order], kap[order], w[order]
    cum = np.cumsum(w) / np.sum(w)
    i_edge = int(np.searchsorted(cum, frac))
    i_win = int(np.searchsorted(cum, window)) + 1
    return float(eps[i_edge]), float(np.sum(w[:i_win] * kap[:i_win]) / np.sum(w[:i_win]))


def classify(om_p, om_m, k_p, k_m, delta_res, ill, empty, density):
    if empty:
        return EMPTY
    if ill or not (np.isfinite(om_p) and np.isfinite(om_m)):
        return UNRESOLVED
    gap = om_p - om_m
    if gap <= delta_res:
        return DOPED if density < 0.98 else GAPLESS
    if k_p >= gap / 2 or k_m >= gap / 2:
        return LOSS_FILLED
    return MOTT


# =============================================================================
# One (U, gamma) point, all t0
# =============================================================================
METRIC_KEYS = ["cls", "omega_plus", "omega_minus", "gap_pole", "mu_star", "kappa_plus",
               "kappa_minus", "A_at_mu", "A_at_0", "density_per_site",
               "addition_weight_exact", "removal_weight_exact", "W_plus_window_fraction",
               "jump_weight_fraction", "min_A", "residue_ratio", "satellite_fraction",
               "max_eigvec_cond"]


def compute_point(task):
    (ig, iu, U, gamma, N, t, bc, initial, channels, omegas, eta,
     cond_limit, delta_res, edge_frac, t0s) = task
    started = time.perf_counter()
    fock = Fock(N)
    sec0, rho0, _ = initial_state(fock, t, U, bc, initial)
    cache = SectorCache(fock, t, U, gamma, bc)
    snaps = evolve_reference(fock, cache, sec0, rho0, gamma, t0s)
    fams = {}
    nT, nW = len(t0s), len(omegas)
    A_all = np.zeros((nT, nW)); Aadd_all = np.zeros((nT, nW)); Arem_all = np.zeros((nT, nW))
    nmax = sec0[0] + 1
    pNf = np.zeros((nT, nmax))
    metrics = []
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    for it, blocks in enumerate(snaps):
        A_add = np.zeros(nW); A_rem = np.zeros(nW); A_top = np.zeros(nW)
        pa, pr = [], []
        w_add = w_rem = 0.0
        density = 0.0
        for k, (sec, rho) in enumerate(blocks):
            p = float(np.real(np.trace(rho)))
            pNf[it, k] = p
            density += p * (sec[0] + sec[1]) / N
            if p < 1e-13:
                continue
            for (site, spin) in channels:
                mode = 2 * site + spin
                for kind in ("add", "rem"):
                    key = (sec, mode, kind)
                    if key not in fams:
                        fams[key] = prepare_family(fock, cache, sec, mode, kind, gamma, cond_limit)
                    fam = fams[key]
                    if fam is None:
                        continue
                    X0 = family_X0(fam, rho)
                    Gf, Gt = family_green(fam, X0, omegas, eta)
                    poles = family_poles(fam, X0, rho)
                    if kind == "add":
                        A_add += -Gf.imag / np.pi; pa.append(poles); w_add += poles["exact"].real
                    else:
                        A_rem += -Gf.imag / np.pi; pr.append(poles); w_rem += poles["exact"].real
                    A_top += -Gt.imag / np.pi
        nch = len(channels)
        A_add /= nch; A_rem /= nch; A_top /= nch
        A = A_add + A_rem
        A_all[it], Aadd_all[it], Arem_all[it] = A, A_add, A_rem

        def merged(pl):
            if not pl:
                return None
            return dict(w=np.concatenate([p["w"] for p in pl]),
                        eps=np.concatenate([p["eps"] for p in pl]),
                        kappa=np.concatenate([p["kappa"] for p in pl]),
                        dominant=np.concatenate([p["dominant"] for p in pl]),
                        exact=sum(p["exact"] for p in pl))
        PA, PR = merged(pa), merged(pr)
        removal_weight = w_rem / nch
        empty = removal_weight < 1e-3
        ratios = [np.sum(np.abs(P["w"])) / max(abs(P["exact"]), 1e-300)
                  for P in (PA, PR) if P is not None and abs(P["exact"]) > 1e-6]
        residue_ratio = max(ratios) if ratios else 1.0
        sat = (float(np.sum(np.abs(PA["w"][~PA["dominant"]])) / max(np.sum(np.abs(PA["w"])), 1e-300))
               if PA is not None else float("nan"))
        om_p, k_p = edge_from_poles(PA, "add", frac=edge_frac)
        om_m, k_m = (float("nan"), float("nan")) if empty else edge_from_poles(PR, "rem", frac=edge_frac)
        cls = classify(om_p, om_m, k_p, k_m, delta_res, residue_ratio > 50.0, empty, density)
        mu = 0.5 * (om_p + om_m) if np.isfinite(om_m) else float("nan")
        absA = np.abs(A)
        tot = trap(absA, omegas)
        cond = max((f["cond"] for f in fams.values() if f is not None), default=1.0)
        metrics.append(dict(
            cls=cls, omega_plus=om_p, omega_minus=om_m, gap_pole=om_p - om_m, mu_star=mu,
            kappa_plus=k_p, kappa_minus=k_m,
            A_at_mu=float(np.interp(mu, omegas, A)) if np.isfinite(mu) else float("nan"),
            A_at_0=float(np.interp(0.0, omegas, A)), density_per_site=density,
            addition_weight_exact=w_add / nch, removal_weight_exact=removal_weight,
            W_plus_window_fraction=float(trap(absA[omegas > 0], omegas[omegas > 0]) / tot),
            jump_weight_fraction=float(trap(np.abs(A - A_top), omegas) / tot),
            min_A=float(A.min()), residue_ratio=float(residue_ratio), satellite_fraction=sat,
            max_eigvec_cond=float(cond)))
    return ig, iu, A_all, Aadd_all, Arem_all, pNf, metrics, time.perf_counter() - started


def auto_channels(N, bc, initial):
    """Symmetry-reduced (site, spin) channels; all channels for open chains."""
    if bc in ("pbc", "apbc"):
        if initial in ("ground", "mixed_mott", "dicke", "singlet"):
            return [(0, UP)]                    # translation (by 2 for singlet) + spin symmetry
        if initial == "neel":
            return [(0, UP), (0, DN)]           # translation by 1 = spin flip
    return [(j, s) for j in range(N) for s in (UP, DN)]


# =============================================================================
# Plotting (plain matplotlib)
# =============================================================================
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
    return plt


def _stamp(x):
    return f"{x:g}".replace(".", "p")


def plot_spectra(path, omegas, A_t, U_vals, g_vals, U_show, g_show, title):
    """A(omega) at one t0: one panel per U, one curve per gamma (log scale)."""
    plt = _style()
    U_show = [u for u in U_show if np.any(np.isclose(U_vals, u))]
    g_idx = sorted({int(np.argmin(np.abs(g_vals - g))) for g in g_show})
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(g_idx)))
    fig, axes = plt.subplots(1, len(U_show), figsize=(7.2, 2.6), sharey=True, squeeze=False)
    for k, u in enumerate(U_show):
        ax = axes[0, k]
        iu = int(np.argmin(np.abs(U_vals - u)))
        for c, ig in zip(colors, g_idx):
            ax.plot(omegas, np.clip(A_t[ig, iu], 1e-4, None), color=c, lw=1.0,
                    label=f"{g_vals[ig]:g}")
        ax.axvline(0, color="0.55", lw=0.6, ls=":")
        lim = max(6.0, u / 2 + 5.0)
        ax.set_xlim(-lim, lim)
        ax.set_yscale("log"); ax.set_ylim(1e-3, 3)
        ax.set_xlabel(r"Frequency $\omega/t$")
        ax.set_title(rf"$U/t={u:g}$", loc="left")
        if k == 0:
            ax.set_ylabel(r"$A(\omega)\,t$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, title=r"Pair-loss rate $\gamma/t$", loc="upper center",
               bbox_to_anchor=(0.5, -0.04), ncol=len(g_idx), frameon=False)
    fig.suptitle(title, x=0.01, y=1.06, ha="left", fontsize=8, color="0.3")
    fig.savefig(path)
    plt.close(fig)


def _class_legend_handles(present, with_line=True):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hs = [Patch(facecolor=CLASS_COLORS[c], edgecolor="0.6", linewidth=0.4, label=CLASS_LABELS[c])
          for c in sorted(present)]
    if with_line:
        hs.append(Line2D([], [], color="k", ls="--", lw=1.0,
                         label=r"$\gamma=\omega_+(U)$ at $\gamma=0,\ t_0=0$"))
    return hs


def _class_mesh(ax, U_vals, g_vals, cls):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    codes = sorted(CLASS_COLORS)
    cmap = ListedColormap([CLASS_COLORS[c] for c in codes])
    norm = BoundaryNorm(np.arange(-0.5, len(codes) + 0.5), cmap.N)
    ax.pcolormesh(U_vals, g_vals, cls, cmap=cmap, norm=norm, shading="nearest",
                  edgecolors="white", linewidth=0.25)


def plot_phase_matrix(path, U_vals, g_vals, cls, line, Amu_rel, title):
    plt = _style()
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3),
                             gridspec_kw={"width_ratios": [1, 1.18], "wspace": 0.32})
    ax = axes[0]
    _class_mesh(ax, U_vals, g_vals, cls)
    ax.plot(U_vals, line, color="k", lw=1.0, ls="--")
    dU = U_vals[1] - U_vals[0] if len(U_vals) > 1 else 1
    dg = g_vals[1] - g_vals[0] if len(g_vals) > 1 else 1
    xl, yl = (U_vals[0] - dU / 2, U_vals[-1] + dU / 2), (g_vals[0] - dg / 2, g_vals[-1] + dg / 2)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel(r"Interaction $U/t$"); ax.set_ylabel(r"Pair-loss rate $\gamma/t$")
    ax.set_title("Type of spectrum", loc="left")
    ax2 = axes[1]
    m = ax2.pcolormesh(U_vals, g_vals, np.clip(np.nan_to_num(Amu_rel, nan=1e-4), 1e-4, None),
                       cmap="magma", shading="nearest", norm=LogNorm(1e-4, 1))
    ax2.plot(U_vals, line, color="w", lw=1.0, ls="--")
    ax2.set_xlim(xl); ax2.set_ylim(yl)
    ax2.set_xlabel(r"Interaction $U/t$")
    ax2.set_title("Weight at the effective Fermi level", loc="left")
    cb = fig.colorbar(m, ax=ax2, pad=0.03)
    cb.set_label(r"$A(\mu^*)\,/\,A_{\rm free}(0)$")
    fig.legend(handles=_class_legend_handles(np.unique(cls[np.isfinite(cls)]).astype(int)),
               loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    fig.suptitle(title, x=0.01, y=1.03, ha="left", fontsize=8, color="0.3")
    fig.savefig(path)
    plt.close(fig)


def plot_class_overview(path, U_vals, g_vals, cls_t, t0s, line, title):
    plt = _style()
    nT = len(t0s)
    fig, axes = plt.subplots(1, nT, figsize=(7.2, 2.3), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.08})
    for it, t0 in enumerate(t0s):
        ax = axes[0, it]
        _class_mesh(ax, U_vals, g_vals, cls_t[it])
        ax.plot(U_vals, line, color="k", lw=0.8, ls="--")
        ax.set_title(rf"$t_0\,t={t0:g}$", loc="left")
        ax.set_xlabel(r"$U/t$")
        if it == 0:
            ax.set_ylabel(r"$\gamma/t$")
    present = np.unique(cls_t[np.isfinite(cls_t)]).astype(int)
    fig.legend(handles=_class_legend_handles(present), loc="upper center",
               bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    fig.suptitle(title, x=0.01, y=1.1, ha="left", fontsize=8, color="0.3")
    fig.savefig(path)
    plt.close(fig)


def make_plots(out_dir: Path, npz_path: Path, U_show, g_show):
    d = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(d["meta_json"]))
    U_vals, g_vals, omegas, t0s = d["U_values"], d["gamma_values"], d["omegas"], d["t0"]
    cls = d["m_cls"]
    A_ref = meta["A_free_ref"]
    # reference line: addition edge at gamma=0, t0=0 where that point is a coherent gap
    ig0 = int(np.argmin(np.abs(g_vals)))
    line = np.where(cls[0, ig0] == MOTT, d["m_omega_plus"][0, ig0], np.nan)
    head = (f"N={meta['N']} ({meta['bc'].upper()}), initial: {meta['initial']}, "
            f"eta={meta['eta']:g}t, Delta_res={meta['delta_res']:.2f}t")
    for it, t0 in enumerate(t0s):
        plot_phase_matrix(out_dir / f"spectral_class_matrix_t0_{_stamp(t0)}.png", U_vals, g_vals,
                          cls[it], line, d["m_A_at_mu"][it] / A_ref, f"{head}, t0={t0:g}/t")
        plot_spectra(out_dir / f"spectral_functions_vs_gamma_t0_{_stamp(t0)}.png", omegas,
                     d["A"][it], U_vals, g_vals, U_show, g_show, f"{head}, t0={t0:g}/t")
    plot_class_overview(out_dir / "spectral_class_matrix_vs_t0.png", U_vals, g_vals, cls, t0s,
                        line, head)


# =============================================================================
# Driver
# =============================================================================
def parse_list(text):
    return np.array([float(x) for x in text.split(",") if x.strip()])


def free_reference(N, bc, t, omegas, eta, delta_res):
    """A(0) of the free half-filled chain (U=gamma=0, ground state): metallic scale."""
    task = (0, 0, 0.0, 0.0, N, t, bc, "ground", [(0, UP)], omegas, eta, 1e8, delta_res, 0.02, [0.0])
    A = compute_point(task)[2][0]
    return float(np.interp(0.0, omegas, A))


def run_one(args, initial, out: Path):
    N = args.N
    bc = resolve_bc(N, args.bc)
    U_vals = np.unique(args.U_values); g_vals = np.unique(args.gamma_values)
    t0s = np.unique(args.t0)
    omegas = np.linspace(-args.omega_max, args.omega_max, args.n_omega)
    channels = auto_channels(N, bc, initial) if args.channels == "auto" else \
        [(j, s) for j in range(N) for s in (UP, DN)]
    delta_res = args.gap_resolution if args.gap_resolution is not None \
        else kinetic_resolution(N, bc, args.t)
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or (os.cpu_count() or 1)
    A_ref = free_reference(N, bc, args.t, omegas, args.eta, delta_res)
    nT, nG, nU, nW = len(t0s), len(g_vals), len(U_vals), len(omegas)
    A = np.full((nT, nG, nU, nW), np.nan, np.float32)
    A_add = np.full_like(A, np.nan); A_rem = np.full_like(A, np.nan)
    pNf = np.full((nT, nG, nU, N // 2 + 1), np.nan)
    M = {k: np.full((nT, nG, nU), np.nan) for k in METRIC_KEYS}
    runtime = np.full((nG, nU), np.nan)
    done = np.zeros((nG, nU), bool)
    meta = dict(N=N, bc=bc, t=args.t, initial=initial, eta=args.eta, omega_max=args.omega_max,
                n_omega=args.n_omega, channels=channels, delta_res=delta_res,
                edge_frac=args.edge_frac, cond_limit=args.cond_limit, A_free_ref=A_ref,
                t0=t0s.tolist(), numpy=np.__version__, scipy=scipy.__version__,
                class_codes={str(k): v for k, v in CLASS_NAMES.items()})
    ckpt = out / "checkpoint.npz"
    if args.resume and ckpt.exists():
        old = np.load(ckpt, allow_pickle=False)
        if json.loads(str(old["meta_json"])) != json.loads(json.dumps(meta)) or not (
                np.array_equal(old["U_values"], U_vals) and np.array_equal(old["gamma_values"], g_vals)):
            raise ValueError(f"checkpoint settings differ in {out}; use a new --output-dir")
        A, A_add, A_rem, pNf = old["A"], old["A_add"], old["A_rem"], old["p_Nf"]
        M = {k: old["m_" + k].copy() for k in METRIC_KEYS}
        runtime, done = old["runtime_s"].copy(), old["done"].copy()
        print(f"[{initial}] resumed {done.sum()}/{done.size} points", flush=True)

    def save(path):
        np.savez_compressed(path, meta_json=np.array(json.dumps(meta)), U_values=U_vals,
                            gamma_values=g_vals, t0=t0s, omegas=omegas, A=A, A_add=A_add,
                            A_rem=A_rem, p_Nf=pNf, done=done, runtime_s=runtime,
                            **{"m_" + k: v for k, v in M.items()})

    tasks = [(ig, iu, float(U), float(g), N, args.t, bc, initial, channels, omegas, args.eta,
              args.cond_limit, delta_res, args.edge_frac, [float(x) for x in t0s])
             for ig, g in enumerate(g_vals) for iu, U in enumerate(U_vals) if not done[ig, iu]]
    print(f"[{initial}] N={N} bc={bc} channels={channels} t0={t0s.tolist()} points={len(tasks)} "
          f"workers={workers} Delta_res={delta_res:.3f}", flush=True)
    t_start = time.perf_counter()

    def absorb(res):
        ig, iu, a, aa, ar, pn, mets, rt = res
        A[:, ig, iu], A_add[:, ig, iu], A_rem[:, ig, iu] = a, aa, ar
        pNf[:, ig, iu] = pn
        for it, m in enumerate(mets):
            for k in METRIC_KEYS:
                M[k][it, ig, iu] = m[k]
        runtime[ig, iu] = rt
        done[ig, iu] = True

    def progress():
        el = time.perf_counter() - t_start
        print(f"[{initial}] [{done.sum()}/{done.size}] elapsed {el/60:.1f} min", flush=True)

    if workers == 1:
        for k, task in enumerate(tasks):
            absorb(compute_point(task))
            if (k + 1) % args.checkpoint_every == 0:
                save(ckpt); progress()
    else:
        os.environ["DSF_THREADS"] = str(args.threads_per_worker)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,
                                                    mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(compute_point, task) for task in tasks]
            for k, fut in enumerate(concurrent.futures.as_completed(futures)):
                absorb(fut.result())
                if (k + 1) % args.checkpoint_every == 0 or k + 1 == len(futures):
                    save(ckpt); progress()
    save(ckpt)
    final = out / "spectral_scan.npz"
    save(final)
    with (out / "spectral_scan.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t0", "U", "gamma", "class"] + METRIC_KEYS[1:] +
                   [f"p_Nf{N - 2 * k}" for k in range(N // 2 + 1)])
        for it, t0 in enumerate(t0s):
            for ig, g in enumerate(g_vals):
                for iu, U in enumerate(U_vals):
                    c = M["cls"][it, ig, iu]
                    w.writerow([t0, U, g, CLASS_NAMES.get(int(c), "nan") if np.isfinite(c) else "nan"] +
                               [M[k][it, ig, iu] for k in METRIC_KEYS[1:]] + list(pNf[it, ig, iu]))
    (out / "run_metadata.json").write_text(json.dumps(
        {**meta, "U_values": U_vals.tolist(), "gamma_values": g_vals.tolist(),
         "runtime_min": (time.perf_counter() - t_start) / 60}, indent=2))
    if not args.no_plots:
        make_plots(out, final, args.example_U, args.example_gamma)
    print(f"[{initial}] done in {(time.perf_counter()-t_start)/60:.1f} min -> {out.resolve()}",
          flush=True)


def run(args):
    inits = [s.strip() for s in args.initial.split(",") if s.strip()]
    for s in inits:
        if s not in INITIAL_KINDS:
            raise ValueError(f"unknown initial state '{s}'; choose from {INITIAL_KINDS}")
    if args.n_omega % 2 == 0:
        raise ValueError("use an odd --n-omega so that omega=0 is on the grid")
    root = args.output_dir or Path(f"spectral_scan_N{args.N}")
    for s in inits:
        run_one(args, s, root / s)


# =============================================================================
# Self-test: brute-force full Liouvillian (4^N x 4^N density matrices)
# =============================================================================
def self_test(N=4, U=6.0, gamma=2.0, t=1.0, bc="auto", eta=0.1, initial="neel", t0=3.0):
    from scipy.sparse import csr_matrix, identity, kron
    from scipy.sparse.linalg import spsolve
    bc = resolve_bc(N, bc)
    D = 4 ** N

    def c_full(m):
        rows, cols, vals = [], [], []
        for s in range(D):
            if (s >> m) & 1:
                rows.append(s ^ (1 << m)); cols.append(s); vals.append(_parity_below(s, m))
        return csr_matrix((vals, (rows, cols)), shape=(D, D), dtype=complex)
    c = [c_full(m) for m in range(2 * N)]
    cd = [x.getH().tocsr() for x in c]
    Id = identity(D, format="csr", dtype=complex)
    H = csr_matrix((D, D), dtype=complex)
    for (i, j, ph) in bond_list(N, bc):
        for s in (UP, DN):
            H += -t * ph * (cd[2*i+s] @ c[2*j+s] + cd[2*j+s] @ c[2*i+s])
    for j in range(N):
        nu, nd = cd[2*j] @ c[2*j], cd[2*j+1] @ c[2*j+1]
        H += U * (nu - 0.5 * Id) @ (nd - 0.5 * Id)
    Lv = -1j * (kron(Id, H) - kron(H.T, Id))
    for j in range(N):
        Lj = math.sqrt(2 * gamma) * (c[2*j+1] @ c[2*j])
        Q = Lj.getH() @ Lj
        Lv = Lv + kron(Lj.conj(), Lj) - 0.5 * kron(Id, Q) - 0.5 * kron(Q.T, Id)
    Lv = Lv.tocsc()
    fock = Fock(N)
    sec0, rho_s, _ = initial_state(fock, t, U, bc, initial)
    basis = fock.basis(sec0)
    rho = np.zeros((D, D), complex)
    rho[np.ix_(basis, basis)] = rho_s
    if t0 > 0:
        rho = expm_multiply(Lv * t0, rho.reshape(-1, order="F")).reshape(D, D, order="F")
    channels = auto_channels(N, bc, initial)
    omegas = np.array([-5.0, -1.3, 0.0, 0.7, 3.1, 6.4])
    brute = np.zeros(len(omegas))
    for (site, spin) in channels:
        m = 2 * site + spin
        X0 = (cd[m] @ rho + rho @ cd[m]).reshape(-1, order="F")
        for k, om in enumerate(omegas):
            Y = spsolve(Lv + (1j * om - eta) * identity(D * D, format="csc"), -np.asarray(X0))
            brute[k] += (-1j * np.trace(c[m] @ Y.reshape(D, D, order="F"))).imag * (-1 / np.pi)
    brute /= len(channels)
    task = (0, 0, U, gamma, N, t, bc, initial, channels, omegas, eta, 1e8,
            kinetic_resolution(N, bc, t), 0.02, [t0])
    A = compute_point(task)[2][0]
    err = float(np.max(np.abs(A - brute)))
    print(f"self-test N={N} {initial} U={U} gamma={gamma} t0={t0}: max|A_block - A_brute| = {err:.2e}")
    return err


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--N", type=int, default=4, help="sites (even); 4 default, 6 heavier")
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--bc", choices=("auto", "obc", "pbc", "apbc"), default="auto",
                   help="auto = open-shell choice (PBC for N%%4==0, APBC otherwise)")
    p.add_argument("--initial", default="neel,singlet,dicke",
                   help=f"comma list from {INITIAL_KINDS}; one output subfolder each")
    p.add_argument("--t0", type=parse_list, default=parse_list("0,10,20,30,40"),
                   help="reference times (units of 1/t) at which rho(t0) is probed")
    p.add_argument("--channels", choices=("auto", "all"), default="auto")
    p.add_argument("--U-values", type=parse_list, default=parse_list(",".join(str(u) for u in range(21))))
    p.add_argument("--gamma-values", type=parse_list,
                   default=parse_list(",".join(f"{0.5*k:g}" for k in range(21))))
    p.add_argument("--eta", type=float, default=0.1, help="extra Lorentzian broadening (units of t)")
    p.add_argument("--omega-max", type=float, default=16.0)
    p.add_argument("--n-omega", type=int, default=1601, help="odd, so that omega=0 is a grid point")
    p.add_argument("--gap-resolution", type=float, default=None)
    p.add_argument("--edge-frac", type=float, default=0.02)
    p.add_argument("--cond-limit", type=float, default=1e8)
    p.add_argument("--example-U", type=parse_list, default=parse_list("2,6,12"))
    p.add_argument("--example-gamma", type=parse_list, default=parse_list("0,1,2,4,6,10"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--threads-per-worker", type=int, default=1)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--output-dir", type=Path, default=None, help="root folder; subfolder per initial state")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--data", type=Path, default=None, help="spectral_scan.npz for --plot-only")
    p.add_argument("--self-test", action="store_true")
    return p


def main():
    args = build_parser().parse_args()
    if args.self_test:
        errs = [self_test(initial=s, t0=3.0) for s in ("neel", "singlet", "dicke")]
        errs.append(self_test(initial="ground", t0=0.0))
        raise SystemExit(0 if max(errs) < 1e-8 else 1)
    if args.plot_only:
        make_plots(args.data.parent, args.data, args.example_U, args.example_gamma)
        return
    run(args)


if __name__ == "__main__":
    main()
