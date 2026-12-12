#!/usr/bin/env python3
"""Charge-conserving MPS/TEBD core for the 1D Fermi-Hubbard pair-loss model.

Each MPS virtual bond carries the left-block U(1)xU(1) charges (N_up,N_down).
Two-site QR/SVD operations are performed independently in those charge blocks.
This prevents generic truncation from spuriously mixing different particle-number
sectors, a serious failure mode of an unconstrained SVD MPS for non-Hermitian
pair-loss evolution.

Local basis: |0>, |up>, |down>, |up down>, with
|up down> = c_up^dagger c_down^dagger |0>.  Jordan-Wigner order is site-major
(mode = 2*site + spin, up before down), the same convention as the exact
spectral-function code.

H = -t sum_<ij>,sigma (c^dagger_{i,sigma} c_{j,sigma} + h.c.)
    + U sum_i (n_{i,up}-1/2)(n_{i,down}-1/2)
L_i = sqrt(2 gamma) c_{i,down} c_{i,up}
H_eff = H - i gamma sum_i n_{i,up} n_{i,down}.

Boundary conditions
-------------------
``boundary="pbc"`` (default) adds the ring bond (N-1, 0) for N > 2, exactly as
``bond_list`` in dissipative_spectral_function.py (for N = 2 the ring has a
single bond, so PBC and OBC coincide).  The ring bond is applied by moving one
end site next to the other with *fermionic* swap gates
FSWAP|a,b> = (-1)^{p(a)p(b)} |b,a>, applying the ordinary nearest-neighbour
bond gate, and swapping back.  Fermionic swaps permute the Jordan-Wigner mode
order exactly, so the particle-number-dependent boundary sign of the
fermionic ring is produced automatically (checked against dense exact
diagonalisation in validate_pair_loss_mps.py).

Trotter scheme (second order, N even)
-------------------------------------
H_eff = A + B, A = sum_{even bonds}[h_bond + h_loc x 1 + 1 x h_loc],
B = sum_{odd bonds (incl. the ring bond)} h_bond.  Every site belongs to exactly
one even bond, so A contains every on-site term once.
One step: exp(-iA dt/2) exp(-iB dt) exp(-iA dt/2).  All operations are two-site
gates followed by a charge-block SVD; no one-site non-unitary gate breaks the
canonical form.

Speed
-----
The orthogonality centre is tracked (``MPSState.center``), so a gate only costs
the QRs needed to move the centre to its bond instead of re-canonicalising the
whole chain, and the step direction alternates so that consecutive steps start
where the previous one ended.  Observables are evaluated from left/right
environments built once per measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm, svd as scipy_svd

I4 = np.eye(4, dtype=np.complex128)
CUP = np.zeros((4, 4), dtype=np.complex128)
CDN = np.zeros((4, 4), dtype=np.complex128)
CUP[0, 1] = 1.0
CUP[2, 3] = 1.0
CDN[0, 2] = 1.0
CDN[1, 3] = -1.0
NUP = CUP.conj().T @ CUP
NDN = CDN.conj().T @ CDN
DOUB = NUP @ NDN
NLOC = NUP + NDN
PARITY = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.complex128)
JUMP_LOCAL = CDN @ CUP
SZ = 0.5 * (NUP - NDN)
SP = CUP.conj().T @ CDN
SM = CDN.conj().T @ CUP
SX = 0.5 * (SP + SM)
SY = (SP - SM) / (2.0j)
PSINGLE = NUP + NDN - 2.0 * DOUB
PHYSICAL_CHARGES = ((0, 0), (1, 0), (0, 1), (1, 1))
PHYS_Q = np.asarray(PHYSICAL_CHARGES, dtype=np.int64)
_PHYS_ODD = np.array([0, 1, 1, 0], dtype=np.int64)

# Fermionic swap in the two-site gate convention gate[(u,v),(s,t)]:
# output left = input right, sign -1 when both sites carry odd parity.
_FSWAP4 = np.zeros((4, 4, 4, 4), dtype=np.complex128)
for _s in range(4):
    for _t in range(4):
        _FSWAP4[_t, _s, _s, _t] = -1.0 if (_PHYS_ODD[_s] and _PHYS_ODD[_t]) else 1.0
FSWAP = _FSWAP4.reshape(16, 16)

BOUNDARIES = ("pbc", "obc")
# Relative gap below which neighbouring singular values count as one multiplet
# at the truncation edge (set to 0 to disable multiplet-aware truncation).
MULTIPLET_TOLERANCE = 1e-6
_QOFF = 64
_QBASE = 256


def _charge_key(q):
    q = np.asarray(q, dtype=np.int64)
    return (q[..., 0] + _QOFF) * _QBASE + (q[..., 1] + _QOFF)


def _as_charge_array(q):
    return np.asarray(q, dtype=np.int64).reshape(-1, 2)


@dataclass
class MPSState:
    """MPS tensors, U(1)xU(1) charges for every virtual index, and the centre.

    ``bond_charges[k]`` is an integer array of shape (D_k, 2) holding the
    (N_up, N_down) of the block to the left of cut k.  ``center`` is the site
    whose tensor carries the norm when the MPS is in mixed canonical form, or
    None when no canonical form is known.
    """
    tensors: list
    bond_charges: list
    center: int | None = None

    def __len__(self):
        return len(self.tensors)

    def __iter__(self):
        return iter(self.tensors)

    def __getitem__(self, index):
        return self.tensors[index]

    def __setitem__(self, index, value):
        self.tensors[index] = value


def _add_charge(a, b):
    return (int(a[0] + b[0]), int(a[1] + b[1]))


def initial_mps(n_sites: int, kind: str) -> MPSState:
    """Create Neel, singlet-product, or zero-magnetization Dicke MPS.

    ``dicke`` is the fully permutation-symmetric spin state with S=N/2,
    M=0, and exactly one fermion per site.  Its amplitudes are equal and
    positive in the local spin basis.  The exact MPS bond dimension is at
    most N/2+1.
    """
    kind = kind.lower()
    if n_sites < 2:
        raise ValueError("N must be at least 2.")
    tensors = []
    bonds = [[(0, 0)]]
    if kind == "neel":
        cumulative = (0, 0)
        for i in range(n_sites):
            phys = 1 if i % 2 == 0 else 2
            a = np.zeros((1, 4, 1), dtype=np.complex128)
            a[0, phys, 0] = 1.0
            tensors.append(a)
            cumulative = _add_charge(cumulative, PHYSICAL_CHARGES[phys])
            bonds.append([cumulative])
        return MPSState(tensors, [_as_charge_array(b) for b in bonds])

    if kind in ("singlet", "singlet_product"):
        if n_sites % 2:
            raise ValueError("The singlet-product state requires even N.")
        cumulative = (0, 0)
        for _ in range(n_sites // 2):
            left = np.zeros((1, 4, 2), dtype=np.complex128)
            right = np.zeros((2, 4, 1), dtype=np.complex128)
            # (|up,down> - |down,up>)/sqrt(2).
            left[0, 1, 0] = 1.0 / np.sqrt(2.0)
            left[0, 2, 1] = -1.0 / np.sqrt(2.0)
            right[0, 2, 0] = 1.0
            right[1, 1, 0] = 1.0
            tensors.extend((left, right))
            bonds.append([_add_charge(cumulative, (1, 0)), _add_charge(cumulative, (0, 1))])
            cumulative = _add_charge(cumulative, (1, 1))
            bonds.append([cumulative])
        return MPSState(tensors, [_as_charge_array(b) for b in bonds])

    if kind in ("dicke", "symmetric_dicke"):
        if n_sites % 2:
            raise ValueError("The zero-magnetization Dicke state requires even N.")
        n_each = n_sites // 2
        allowed_ups = []
        for cut in range(n_sites + 1):
            lo = max(0, cut - n_each)
            hi = min(cut, n_each)
            allowed_ups.append(list(range(lo, hi + 1)))
        bonds = [[(u, cut - u) for u in allowed_ups[cut]] for cut in range(n_sites + 1)]

        for site in range(n_sites):
            left_ups = allowed_ups[site]
            right_ups = allowed_ups[site + 1]
            right_index = {u: idx for idx, u in enumerate(right_ups)}
            a = np.zeros((len(left_ups), 4, len(right_ups)), dtype=np.complex128)
            remaining_sites = n_sites - site
            for left_index, n_up_prefix in enumerate(left_ups):
                n_down_prefix = site - n_up_prefix
                remaining_up = n_each - n_up_prefix
                remaining_down = n_each - n_down_prefix
                if remaining_up > 0 and (n_up_prefix + 1) in right_index:
                    a[left_index, 1, right_index[n_up_prefix + 1]] = np.sqrt(
                        remaining_up / remaining_sites
                    )
                if remaining_down > 0 and n_up_prefix in right_index:
                    a[left_index, 2, right_index[n_up_prefix]] = np.sqrt(
                        remaining_down / remaining_sites
                    )
            tensors.append(a)
        state = MPSState(tensors, [_as_charge_array(b) for b in bonds])
        state_norm = norm2(state)
        if abs(state_norm - 1.0) > 2e-12:
            raise RuntimeError(f"Dicke MPS is not normalized: norm^2={state_norm:.16g}")
        return state

    raise ValueError("Initial state must be 'neel', 'singlet', or 'dicke'.")


def copy_mps(state: MPSState) -> MPSState:
    return MPSState(
        [np.array(a, copy=True) for a in state.tensors],
        [np.array(q, copy=True) for q in state.bond_charges],
        state.center,
    )


# ---------------------------------------------------------------------------
# Contractions
# ---------------------------------------------------------------------------
def _transfer_left(env, a, op=None):
    """env(bra_l, ket_l) -> env(bra_r, ket_r) through tensor a (l, s, r)."""
    ket = a if op is None else np.tensordot(op, a, axes=(1, 1)).transpose(1, 0, 2)
    tmp = np.tensordot(env, ket, axes=(1, 0))
    return np.tensordot(a.conj(), tmp, axes=([0, 1], [0, 1]))


def _transfer_right(env, a, op=None):
    """env(bra_r, ket_r) -> env(bra_l, ket_l) through tensor a (l, s, r)."""
    ket = a if op is None else np.tensordot(op, a, axes=(1, 1)).transpose(1, 0, 2)
    tmp = np.tensordot(ket, env, axes=(2, 1))
    return np.tensordot(a.conj(), tmp, axes=([1, 2], [1, 2]))


def _environments(state: MPSState):
    n = len(state)
    left = [None] * (n + 1)
    right = [None] * (n + 1)
    left[0] = np.ones((1, 1), dtype=np.complex128)
    right[n] = np.ones((1, 1), dtype=np.complex128)
    for i in range(n):
        left[i + 1] = _transfer_left(left[i], state[i])
    for i in range(n - 1, -1, -1):
        right[i] = _transfer_right(right[i + 1], state[i])
    return left, right


def norm2(state: MPSState) -> float:
    env = np.ones((1, 1), dtype=np.complex128)
    for a in state.tensors:
        env = _transfer_left(env, a)
    value = float(env[0, 0].real)
    if not np.isfinite(value):
        raise FloatingPointError(f"Non-finite MPS norm squared: {value}")
    return value


def normalize(state: MPSState) -> float:
    """Normalize in place (scaling the centre tensor) and return the old norm^2."""
    value = norm2(state)
    if value <= 1e-280:
        raise FloatingPointError(f"MPS norm squared underflowed: {value:.6e}")
    site = state.center if state.center is not None else 0
    state[site] = state[site] / np.sqrt(value)
    return value


def expect_complex(state: MPSState, operators) -> complex:
    env = np.ones((1, 1), dtype=np.complex128)
    for i, a in enumerate(state.tensors):
        env = _transfer_left(env, a, operators.get(i))
    value = complex(env[0, 0])
    if not (np.isfinite(value.real) and np.isfinite(value.imag)):
        raise FloatingPointError(f"Non-finite MPS expectation value: {value}")
    return value


def expect(state: MPSState, operators) -> float:
    value = expect_complex(state, operators)
    if abs(value.imag) > 2e-8:
        raise FloatingPointError(
            f"Hermitian expectation should be real but has imaginary part {value.imag:.3e}"
        )
    return float(value.real)


def _site_values(state, left, right, op):
    vals = np.empty(len(state), dtype=np.complex128)
    for i, a in enumerate(state.tensors):
        vals[i] = np.sum(_transfer_left(left[i], a, op) * right[i + 1])
    return vals


def site_expectations(state: MPSState, op) -> np.ndarray:
    """<op_i> for every site i (state assumed normalized)."""
    left, right = _environments(state)
    vals = _site_values(state, left, right, op)
    if np.max(np.abs(vals.imag), initial=0.0) > 2e-8:
        raise FloatingPointError("One-site expectation of a Hermitian operator is complex.")
    return vals.real.copy()


def _two_point(state, left, right, i, js, op_pairs):
    """Return array [len(js), len(op_pairs)] of <A_i B_j> for j in js (all > i)."""
    js = sorted(js)
    out = np.empty((len(js), len(op_pairs)), dtype=np.complex128)
    envs = [_transfer_left(left[i], state[i], a) for a, _ in op_pairs]
    position = i + 1
    for row, j in enumerate(js):
        while position < j:
            envs = [_transfer_left(e, state[position]) for e in envs]
            position += 1
        for col, (_, b) in enumerate(op_pairs):
            out[row, col] = np.sum(_transfer_left(envs[col], state[j], b) * right[j + 1])
    return js, out


_HEIS_OPS = ((SZ, SZ), (SP, SM), (SM, SP))
_CORR_AND_COND_OPS = ((SZ, SZ), (SP, SM), (SM, SP), (PSINGLE, PSINGLE))


def _heis_from_columns(values):
    return values[..., 0] + 0.5 * (values[..., 1] + values[..., 2])


def expect_s2_mpo(state: MPSState) -> float:
    """Evaluate S_tot^2 with an independent bond-dimension-5 MPO contraction."""
    W = np.zeros((5, 5, 4, 4), dtype=np.complex128)
    W[0, 0] = I4
    W[0, 1] = 2.0 * SX
    W[1, 1] = I4
    W[1, 4] = SX
    W[0, 2] = 2.0 * SY
    W[2, 2] = I4
    W[2, 4] = SY
    W[0, 3] = 2.0 * SZ
    W[3, 3] = I4
    W[3, 4] = SZ
    W[0, 4] = SX @ SX + SY @ SY + SZ @ SZ
    W[4, 4] = I4
    env = np.zeros((1, 5, 1), dtype=np.complex128)
    env[0, 0, 0] = 1.0
    for a in state.tensors:
        tmp = np.tensordot(env, a.conj(), axes=(0, 0))            # (i, b, s, c)
        tmp = np.tensordot(tmp, W, axes=([0, 2], [0, 2]))          # (b, c, j, v)
        env = np.tensordot(tmp, a, axes=([0, 3], [0, 1]))          # (c, j, d)
    value = env[0, 4, 0]
    if abs(value.imag) > 2e-8 or not np.isfinite(value.real):
        raise FloatingPointError(f"Invalid S_tot^2 MPO contraction: {value}")
    return float(value.real)


def measure_observables(state: MPSState, pairs, full_pair_sum: bool = False):
    """All per-step observables from one set of environments.

    Returns (N_particles, S2_MPO, corr[pairs], P(Pi_i Pi_j)[pairs], S2_pair_sum or None).
    """
    left, right = _environments(state)
    n_part = _site_values(state, left, right, NLOC)
    s2 = expect_s2_mpo(state)
    by_first = {}
    for k, (i, j) in enumerate(pairs):
        by_first.setdefault(i, []).append((j, k))
    corr = np.empty(len(pairs), dtype=np.complex128)
    cond = np.empty(len(pairs), dtype=np.complex128)
    for i, items in by_first.items():
        js, vals = _two_point(state, left, right, i, [j for j, _ in items], _CORR_AND_COND_OPS)
        lookup = {j: r for r, j in enumerate(js)}
        for j, k in items:
            corr[k] = _heis_from_columns(vals[lookup[j]])
            cond[k] = vals[lookup[j], 3]
    for name, arr in (("particle number", n_part), ("pair correlation", corr), ("pair occupancy", cond)):
        if arr.size and np.max(np.abs(arr.imag)) > 2e-8:
            raise FloatingPointError(f"{name} expectation has an imaginary part.")
    s2_pair = None
    if full_pair_sum:
        s2_pair = _s2_pair_sum_from_envs(state, left, right)
    return float(np.sum(n_part.real)), s2, corr.real.copy(), cond.real.copy(), s2_pair


def _s2_pair_sum_from_envs(state, left, right):
    n = len(state)
    value = 0.75 * float(np.sum(_site_values(state, left, right, PSINGLE).real))
    for i in range(n - 1):
        _, vals = _two_point(state, left, right, i, list(range(i + 1, n)), _HEIS_OPS)
        corr = _heis_from_columns(vals)
        if np.max(np.abs(corr.imag)) > 2e-8:
            raise FloatingPointError("Heisenberg correlation should be real.")
        value += 2.0 * float(np.sum(corr.real))
    return value


# ---------------------------------------------------------------------------
# Local operations
# ---------------------------------------------------------------------------
def one_site(state: MPSState, site: int, operator):
    """Apply a (possibly non-unitary) one-site operator at the orthogonality centre."""
    if state.center is not None and state.center != site:
        move_center(state, site)
    state[site] = np.tensordot(operator, state[site], axes=(1, 1)).transpose(1, 0, 2)


def apply_pair_loss_jump(state: MPSState, site: int):
    """Apply c_down c_up and update all virtual charges to the right of site."""
    one_site(state, site, JUMP_LOCAL)
    for cut in range(site + 1, len(state.bond_charges)):
        state.bond_charges[cut] = state.bond_charges[cut] - 1


# ---------------------------------------------------------------------------
# Charge-block linear algebra
# ---------------------------------------------------------------------------
_GROUP_CACHE: dict = {}
# The charge-leakage test costs a full boolean mask per call; run it on every
# LEAKAGE_CHECK_EVERY-th call (charge conservation of the whole MPS is also
# checked at every recorded check point).  Set to 1 to test every call.
LEAKAGE_CHECK_EVERY = 50
_LEAK_COUNTER = [0]


def _group(keys):
    """Indices of equal charge keys; cached because the same charge layouts recur every step."""
    cache_key = keys.tobytes()
    hit = _GROUP_CACHE.get(cache_key)
    if hit is not None:
        return hit
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    unique, starts = np.unique(sorted_keys, return_index=True)
    ends = np.append(starts[1:], len(sorted_keys))
    groups = {int(k): order[s:e] for k, s, e in zip(unique, starts, ends)}
    if len(_GROUP_CACHE) > 20000:
        _GROUP_CACHE.clear()
    _GROUP_CACHE[cache_key] = groups
    return groups


def _leakage_due():
    _LEAK_COUNTER[0] += 1
    return _LEAK_COUNTER[0] % LEAKAGE_CHECK_EVERY == 0


def _small_svd(m):
    """SVD with a fast path for blocks with a single row or column."""
    r, c = m.shape
    if r == 1 or c == 1:
        nrm = float(np.linalg.norm(m))
        if r == 1:
            return np.ones((1, 1), dtype=m.dtype), np.array([nrm]), (m / nrm if nrm > 0 else m)
        return (m / nrm if nrm > 0 else m), np.array([nrm]), np.ones((1, 1), dtype=m.dtype)
    return np.linalg.svd(m, full_matrices=False)


def _small_qr(m):
    r, c = m.shape
    if c == 1:
        nrm = float(np.linalg.norm(m))
        if nrm > 0:
            return m / nrm, np.array([[nrm]], dtype=m.dtype)
    if r == 1:
        return np.ones((1, 1), dtype=m.dtype), m.copy()
    return np.linalg.qr(m, mode="reduced")


def _leakage(matrix, row_keys, col_keys):
    allowed = row_keys[:, None] == col_keys[None, :]
    total = float(np.linalg.norm(matrix))
    off = float(np.linalg.norm(matrix[~allowed])) if not np.all(allowed) else 0.0
    return off / max(total, 1e-300)


def _block_qr(matrix, row_q, col_q):
    """Charge-block QR: rows and columns carry U(1)^2 labels (arrays (n,2))."""
    row_keys, col_keys = _charge_key(row_q), _charge_key(col_q)
    if _leakage_due():
        leak = _leakage(matrix, row_keys, col_keys)
        if leak > 2e-9:
            raise RuntimeError(f"U(1)xU(1) charge leakage before QR: relative off-block norm={leak:.3e}")
    row_groups, col_groups = _group(row_keys), _group(col_keys)
    common = sorted(set(row_groups).intersection(col_groups))
    n_rows, n_cols = matrix.shape
    rank_total = sum(min(len(row_groups[k]), len(col_groups[k])) for k in common)
    q_full = np.zeros((n_rows, rank_total), dtype=np.complex128)
    r_full = np.zeros((rank_total, n_cols), dtype=np.complex128)
    new_q = np.zeros((rank_total, 2), dtype=np.int64)
    cursor = 0
    for k in common:
        rows, cols = row_groups[k], col_groups[k]
        q_block, r_block = _small_qr(matrix[rows[:, None], cols])
        rank = q_block.shape[1]
        sl = slice(cursor, cursor + rank)
        q_full[rows, sl] = q_block
        r_full[sl, cols] = r_block
        new_q[sl] = row_q[rows[0]]
        cursor += rank
    return q_full[:, :cursor], r_full[:cursor, :], new_q[:cursor]


def _qr_left_site(state: MPSState, i: int):
    x = state[i]
    dl, dp, dr = x.shape
    row_q = (state.bond_charges[i][:, None, :] + PHYS_Q[None, :, :]).reshape(-1, 2)
    q, r, new_q = _block_qr(x.reshape(dl * dp, dr), row_q, state.bond_charges[i + 1])
    state[i] = q.reshape(dl, dp, -1)
    state[i + 1] = np.tensordot(r, state[i + 1], axes=(1, 0))
    state.bond_charges[i + 1] = new_q


def _qr_right_site(state: MPSState, i: int):
    x = state[i]
    dl, dp, dr = x.shape
    row_q = (state.bond_charges[i + 1][None, :, :] - PHYS_Q[:, None, :]).reshape(-1, 2)
    q, r, new_q = _block_qr(x.reshape(dl, dp * dr).T, row_q, state.bond_charges[i])
    state[i] = q.T.reshape(-1, dp, dr)
    state[i - 1] = np.tensordot(state[i - 1], r.T, axes=(2, 0))
    state.bond_charges[i] = new_q


def move_center(state: MPSState, target: int):
    """Bring the MPS to mixed canonical form with the centre at ``target``."""
    n = len(state)
    if state.center is None:
        for i in range(target):
            _qr_left_site(state, i)
        for i in range(n - 1, target, -1):
            _qr_right_site(state, i)
        state.center = target
        return
    while state.center < target:
        _qr_left_site(state, state.center)
        state.center += 1
    while state.center > target:
        _qr_right_site(state, state.center)
        state.center -= 1


def canon_left(state: MPSState, bond: int):
    """Backward-compatible helper: left-canonicalise sites < bond."""
    state.center = None
    move_center(state, bond)


def canon_right(state: MPSState, bond: int):
    """Backward-compatible helper: right-canonicalise sites > bond+1."""
    state.center = None
    move_center(state, bond + 1)


def two_site_gate(state: MPSState, bond: int, gate, max_bond: int,
                  svd_cutoff: float, context: str = "", direction: str = "right") -> float:
    """Apply a gate on (bond, bond+1) and perform a globally D-limited charge-block SVD.

    ``direction='right'`` leaves the centre on bond+1, ``'left'`` on bond.
    The retained singular values are rescaled to the full pre-truncation norm,
    so truncation never masquerades as a pair-loss probability.
    """
    c = state.center
    if c is None or c not in (bond, bond + 1):
        move_center(state, bond if (c is None or c <= bond) else bond + 1)
    a, b = state[bond], state[bond + 1]
    dl, dp, db = a.shape
    db2, dp2, dr = b.shape
    if db != db2 or dp != dp2:
        raise RuntimeError(f"MPS bond mismatch at {bond}: {db}/{db2}, {dp}/{dp2}")

    theta = np.tensordot(a, b, axes=(2, 0))                                   # (l, s, t, r)
    theta = np.tensordot(gate.reshape(dp, dp, dp, dp), theta, axes=([2, 3], [1, 2]))  # (u, v, l, r)
    matrix = theta.transpose(2, 0, 1, 3).reshape(dl * dp, dp * dr)
    row_q = (state.bond_charges[bond][:, None, :] + PHYS_Q[None, :, :]).reshape(-1, 2)
    col_q = (state.bond_charges[bond + 2][None, :, :] - PHYS_Q[:, None, :]).reshape(-1, 2)
    row_keys, col_keys = _charge_key(row_q), _charge_key(col_q)
    where = f" ({context}, bond={bond})" if context else f" (bond={bond})"
    if _leakage_due():
        leak = _leakage(matrix, row_keys, col_keys)
        if leak > 2e-9:
            raise RuntimeError(
                f"U(1)xU(1) charge leakage before two-site SVD{where}: relative off-block norm={leak:.3e}"
            )
    if not np.all(np.isfinite(matrix)):
        raise FloatingPointError(f"Non-finite two-site tensor before SVD{where}")
    row_groups, col_groups = _group(row_keys), _group(col_keys)
    common = sorted(set(row_groups).intersection(col_groups))

    blocks = []
    sv_list, blk_list, loc_list = [], [], []
    for k in common:
        rows, cols = row_groups[k], col_groups[k]
        sub = matrix[rows[:, None], cols]
        scale = float(np.max(np.abs(sub))) if sub.size else 0.0
        if scale == 0.0:
            continue
        scaled = sub / scale
        try:
            u, singular, vh = _small_svd(scaled)
        except np.linalg.LinAlgError as first_error:
            try:
                u, singular, vh = scipy_svd(
                    scaled, full_matrices=False, check_finite=False, lapack_driver="gesvd"
                )
                print(f"[warning] NumPy SVD retry succeeded{where}.", flush=True)
            except Exception as retry_error:
                raise np.linalg.LinAlgError(
                    f"SVD failed{where}, block={sub.shape}; numpy={first_error!r}, scipy={retry_error!r}"
                ) from retry_error
        singular = singular * scale
        if not np.all(np.isfinite(singular)):
            raise FloatingPointError(f"Non-finite SVD result{where}")
        idx = len(blocks)
        blocks.append((row_q[rows[0]], rows, cols, u, singular, vh))
        sv_list.append(singular)
        blk_list.append(np.full(singular.size, idx, dtype=np.int64))
        loc_list.append(np.arange(singular.size, dtype=np.int64))

    if not blocks:
        raise FloatingPointError(f"Zero state after two-site gate{where}")
    sv = np.concatenate(sv_list)
    blk = np.concatenate(blk_list)
    loc = np.concatenate(loc_list)
    order_all = np.argsort(-sv, kind="stable")
    largest = sv[order_all[0]]
    candidates = order_all[sv[order_all] > svd_cutoff * largest]
    n_keep = max(1, min(int(max_bond), candidates.size))
    if MULTIPLET_TOLERANCE > 0 and n_keep < candidates.size:
        # Do not cut through a (numerically) degenerate group of singular
        # values: those are SU(2) multiplets split over charge blocks, and
        # keeping only part of one breaks the spin symmetry.
        s_sorted = sv[candidates]
        while n_keep > 1 and (s_sorted[n_keep - 1] - s_sorted[n_keep]) <= MULTIPLET_TOLERANCE * s_sorted[n_keep - 1]:
            n_keep -= 1
    order = candidates[:n_keep] if candidates.size else order_all[:1]

    total_weight = float(np.sum(sv * sv))
    retained_weight = float(np.sum(sv[order] ** 2))
    discarded_weight = max(0.0, 1.0 - retained_weight / max(total_weight, 1e-300))
    rescale = np.sqrt(total_weight / retained_weight) if retained_weight > 0.0 else 1.0

    n_keep = order.size
    u_full = np.zeros((dl * dp, n_keep), dtype=np.complex128)
    vh_full = np.zeros((n_keep, dp * dr), dtype=np.complex128)
    s_keep = sv[order] * rescale
    new_q = np.zeros((n_keep, 2), dtype=np.int64)
    kept_blocks = blk[order]
    kept_local = loc[order]
    for idx in np.unique(kept_blocks):
        q, rows, cols, u, _, vh = blocks[idx]
        columns = np.nonzero(kept_blocks == idx)[0]
        local = kept_local[columns]
        u_full[rows[:, None], columns] = u[:, local]
        vh_full[columns[:, None], cols] = vh[local, :]
        new_q[columns] = q

    if direction == "right":
        state[bond] = u_full.reshape(dl, dp, n_keep)
        state[bond + 1] = (s_keep[:, None] * vh_full).reshape(n_keep, dp, dr)
        state.center = bond + 1
    elif direction == "left":
        state[bond] = (u_full * s_keep[None, :]).reshape(dl, dp, n_keep)
        state[bond + 1] = vh_full.reshape(n_keep, dp, dr)
        state.center = bond
    else:
        raise ValueError("direction must be 'right' or 'left'")
    state.bond_charges[bond + 1] = new_q
    return discarded_weight


# ---------------------------------------------------------------------------
# Hamiltonian, gates and Trotter step
# ---------------------------------------------------------------------------
def local_hams(t_hop: float, U: float, gamma: float):
    hloc = np.diag([U / 4.0, -U / 4.0, -U / 4.0, U / 4.0 - 1j * gamma]).astype(np.complex128)
    forward = np.kron(CUP.conj().T @ PARITY, CUP) + np.kron(CDN.conj().T @ PARITY, CDN)
    hbond = -t_hop * (forward + forward.conj().T)
    return hloc, hbond


def bond_list(n_sites: int, boundary: str):
    """Bonds of the chain; identical to dissipative_spectral_function.bond_list."""
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}")
    bonds = [(i, i + 1) for i in range(n_sites - 1)]
    if boundary == "pbc" and n_sites > 2:
        bonds.append((n_sites - 1, 0))
    return bonds


@dataclass
class GateSet:
    """Gates of one second-order Trotter step of length dt."""
    n_sites: int
    boundary: str
    dt: float
    gamma: float
    a_half: np.ndarray   # exp(-i A dt/2), A = bond + on-site terms (even bonds)
    a_full: np.ndarray   # exp(-i A dt) (used for N=2, where the step is exact)
    b_full: np.ndarray   # exp(-i h_bond dt) (odd bonds and the ring bond)


def make_gate_set(t_hop: float, U: float, gamma: float, dt: float,
                  n_sites: int, boundary: str = "pbc") -> GateSet:
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}")
    if n_sites % 2:
        raise ValueError("The Trotter scheme requires even N (every site in one even bond).")
    hloc, hbond = local_hams(t_hop, U, gamma)
    h_a = hbond + np.kron(hloc, I4) + np.kron(I4, hloc)
    return GateSet(
        n_sites=n_sites, boundary=boundary, dt=float(dt), gamma=float(gamma),
        a_half=expm(-1j * h_a * dt / 2.0),
        a_full=expm(-1j * h_a * dt),
        b_full=expm(-1j * hbond * dt),
    )


def tebd_step(state: MPSState, gates: GateSet, max_bond: int, svd_cutoff: float,
              context: str = ""):
    """One second-order step exp(-iA dt/2) exp(-iB dt) exp(-iA dt/2).

    The sweep direction is chosen from the current centre, so consecutive
    steps alternate between a left-to-right and the mirrored right-to-left
    pattern without extra canonicalisation sweeps.
    Returns the list of discarded weights of every SVD.
    """
    if not isinstance(gates, GateSet):
        raise TypeError("tebd_step expects a GateSet from make_gate_set().")
    n = len(state)
    if n != gates.n_sites:
        raise ValueError("GateSet was built for a different N.")
    discarded = []

    def g(bond, gate, direction, label):
        discarded.append(two_site_gate(state, bond, gate, max_bond, svd_cutoff,
                                       f"{context}, {label}" if context else label, direction))

    if n == 2:
        g(0, gates.a_full, "right", "bond")
        return discarded
    periodic = gates.boundary == "pbc"
    A, B = gates.a_half, gates.b_full
    if state.center is None or state.center <= (n - 1) / 2.0:
        for b in range(0, n - 1, 2):
            g(b, A, "right", "even bond")
        if periodic:
            for b in range(n - 2, 0, -1):          # site N-1 travels to position 1
                g(b, FSWAP, "left", "fermionic swap")
            g(0, B, "right", "ring bond")          # positions (0,1) = sites (0,N-1)
            for b in range(1, n - 1):              # and back to position N-1
                g(b, FSWAP, "right", "fermionic swap")
        for b in range(n - 3, 0, -2):
            g(b, B, "left", "odd bond")
        for b in range(0, n - 1, 2):
            g(b, A, "right", "even bond")
    else:
        for b in range(n - 2, -1, -2):
            g(b, A, "left", "even bond")
        if periodic:
            for b in range(0, n - 2):              # site 0 travels to position N-2
                g(b, FSWAP, "right", "fermionic swap")
            g(n - 2, B, "left", "ring bond")       # positions (N-2,N-1) = sites (0,N-1)
            for b in range(n - 3, -1, -1):         # and back to position 0
                g(b, FSWAP, "left", "fermionic swap")
        for b in range(1, n - 2, 2):
            g(b, B, "right", "odd bond")
        for b in range(n - 2, -1, -2):
            g(b, A, "left", "even bond")
    return discarded


# ---------------------------------------------------------------------------
# Observables kept for backward compatibility
# ---------------------------------------------------------------------------
def calculate_pair_corr(state: MPSState, i: int, j: int) -> float:
    i, j = sorted((i, j))
    left, right = _environments(state)
    _, vals = _two_point(state, left, right, i, [j], _HEIS_OPS)
    value = _heis_from_columns(vals)[0]
    if abs(value.imag) > 2e-8:
        raise FloatingPointError(f"Heisenberg correlation should be real for {(i, j)}; got {value}")
    return float(value.real)


def calculate_pair_condition(state: MPSState, i: int, j: int) -> float:
    return expect(state, {i: PSINGLE, j: PSINGLE})


def calculate_particle_number(state: MPSState) -> float:
    return float(np.sum(site_expectations(state, NLOC)))


def calculate_s2_from_pair_sum(state: MPSState) -> float:
    left, right = _environments(state)
    return float(_s2_pair_sum_from_envs(state, left, right))


# ---------------------------------------------------------------------------
# Loss schedule (constant loss or a square pulse)
# ---------------------------------------------------------------------------
LOSS_PROFILES = ("constant", "pulse")


def parse_pulse_windows(text):
    """'0-5,10-15' -> [(0.0, 5.0), (10.0, 15.0)]."""
    windows = []
    for item in str(text).replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        a, b = item.split("-")
        windows.append((float(a), float(b)))
    return windows


def build_loss_schedule(tmax: float, n_steps: int, profile: str = "constant",
                        pulse_start: float = 0.0, pulse_duration: float | None = None,
                        windows=None):
    """Which Trotter steps carry the loss.

    ``profile='pulse'`` takes either one window (pulse_start, pulse_duration)
    or a list ``windows=[(t_on, t_off), ...]`` of non-overlapping square pulses.
    Edges are snapped to the time grid, so a step is fully inside or outside a
    pulse.  Returns ``step_on`` (bool, length n_steps), the actual windows, and
    pulse_start / pulse_end (first on, last off) and pulse_duration (total on-time).
    """
    dt = tmax / n_steps
    if profile == "constant":
        return {"profile": "constant", "step_on": np.ones(n_steps, dtype=bool),
                "pulse_windows": [[0.0, float(tmax)]],
                "pulse_start": 0.0, "pulse_end": float(tmax), "pulse_duration": float(tmax),
                "pulse_start_requested": None, "pulse_duration_requested": None,
                "pulse_windows_requested": None}
    if profile != "pulse":
        raise ValueError(f"loss profile must be one of {LOSS_PROFILES}")
    if windows:
        requested = [(float(a), float(b)) for a, b in windows]
    else:
        if pulse_duration is None or pulse_duration <= 0:
            raise ValueError("A pulse needs --pulse-duration > 0 or --pulses 't0-t1,t2-t3,...'.")
        requested = [(float(pulse_start), float(pulse_start) + float(pulse_duration))]
    requested.sort()
    step_on = np.zeros(n_steps, dtype=bool)
    actual = []
    for a, b in requested:
        if a < 0 or a >= tmax or b <= a:
            raise ValueError(f"Invalid pulse window [{a}, {b}] for tmax={tmax}.")
        k_on, k_off = int(round(a / dt)), min(n_steps, int(round(b / dt)))
        if k_off <= k_on:
            raise ValueError(f"Pulse [{a}, {b}] is shorter than one time step.")
        if actual and k_on * dt < actual[-1][1] - 1e-12:
            raise ValueError("Pulse windows overlap.")
        step_on[k_on:k_off] = True
        actual.append([k_on * dt, k_off * dt])
        if abs(k_on * dt - a) > 1e-9 or abs(k_off * dt - b) > 1e-9:
            print(f"[note] pulse [{a:g}, {b:g}] snapped to the time grid: [{k_on * dt:.6g}, {k_off * dt:.6g}]",
                  flush=True)
    return {"profile": "pulse", "step_on": step_on,
            "pulse_windows": [[float(a), float(b)] for a, b in actual],
            "pulse_start": float(actual[0][0]), "pulse_end": float(actual[-1][1]),
            "pulse_duration": float(sum(b - a for a, b in actual)),
            "pulse_start_requested": float(requested[0][0]),
            "pulse_duration_requested": float(sum(b - a for a, b in requested)),
            "pulse_windows_requested": [list(w) for w in requested]}


def default_bond_dimension(n_sites: int) -> int:
    """Production defaults for the ring.

    The largest exact Schmidt rank at half filling is 4, 16, 64 and 256 for
    N=2, 4, 6, 8, so N<=6 are exact.  For N=8 the ring roughly squares the
    open-chain requirement: D=48 underestimates P(no loss) by ~0.4% at t=10
    and lets the singlet's S^2 drift to O(0.1) by t=5, whereas D=128 keeps the
    discarded weight per SVD ~1e-10 and the singlet's S^2 at ~1e-9.
    """
    return {2: 16, 4: 16, 6: 64}.get(n_sites, 128)


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------
def validate_spin_symmetry(t_hop: float = 1.0, U: float = 10.0, gamma: float = 10.0):
    hloc, hbond = local_hams(t_hop, U, gamma)
    errors = {}
    for name, op in zip(("x", "y", "z"), (SX, SY, SZ)):
        pair_total = np.kron(op, I4) + np.kron(I4, op)
        errors[f"hloc_commutator_{name}"] = float(np.linalg.norm(hloc @ op - op @ hloc))
        errors[f"hbond_commutator_{name}"] = float(np.linalg.norm(hbond @ pair_total - pair_total @ hbond))
        errors[f"jump_commutator_{name}"] = float(np.linalg.norm(JUMP_LOCAL @ op - op @ JUMP_LOCAL))
        errors[f"fswap_commutator_{name}"] = float(np.linalg.norm(FSWAP @ pair_total - pair_total @ FSWAP))
    local_s2 = SX @ SX + SY @ SY + SZ @ SZ
    errors["local_spin_square"] = float(np.linalg.norm(local_s2 - 0.75 * PSINGLE))
    errors["fswap_involution"] = float(np.linalg.norm(FSWAP @ FSWAP - np.eye(16)))
    errors["bond_hamiltonian_swap_symmetry"] = float(np.linalg.norm(FSWAP @ hbond @ FSWAP - hbond))
    if max(errors.values(), default=0.0) > 1e-11:
        raise RuntimeError(f"Spin-rotation / swap invariance check failed: {errors}")
    return errors


def validate_charge_conservation(state: MPSState, atol=1e-10):
    """Check that every nonzero tensor entry obeys its U(1)xU(1) virtual charges."""
    max_violation = 0.0
    for site, a in enumerate(state.tensors):
        expected = state.bond_charges[site][:, None, :] + PHYS_Q[None, :, :]      # (dl, 4, 2)
        right = state.bond_charges[site + 1]                                         # (dr, 2)
        mismatch = np.any(expected[:, :, None, :] != right[None, None, :, :], axis=-1)
        bad = np.abs(a)[mismatch]
        if bad.size:
            max_violation = max(max_violation, float(np.max(bad)))
    if max_violation > atol:
        raise RuntimeError(f"MPS has charge-forbidden tensor entries up to {max_violation:.3e}")
    return max_violation


def validate_initial_s2():
    results = {}
    for n_sites in (2, 4, 6, 8):
        for kind in ("neel", "singlet", "dicke"):
            state = initial_mps(n_sites, kind)
            measured_mpo = expect_s2_mpo(state)
            measured_pair = calculate_s2_from_pair_sum(state)
            if kind == "neel":
                expected = n_sites / 2.0
            elif kind == "singlet":
                expected = 0.0
            else:
                expected = (n_sites / 2.0) * (n_sites / 2.0 + 1.0)
            validate_charge_conservation(state)
            if abs(measured_mpo - expected) > 1e-10:
                raise RuntimeError(f"Initial S2 MPO test failed for {kind}, N={n_sites}.")
            if abs(measured_pair - measured_mpo) > 1e-10:
                raise RuntimeError(f"Initial S2 pair/MPO test failed for {kind}, N={n_sites}.")
            results[f"{kind}_N{n_sites}"] = {
                "expected": float(expected), "mpo": float(measured_mpo), "pair_sum": float(measured_pair)
            }
    return results


# ---------------------------------------------------------------------------
# Total-spin decomposition of an initial state (stratified sampling)
# ---------------------------------------------------------------------------
def mps_to_dense(state: MPSState) -> np.ndarray:
    psi = state[0][0]
    for a in state.tensors[1:]:
        psi = np.tensordot(psi, a, axes=(psi.ndim - 1, 0))
    return psi[..., 0]


def mps_from_dense(psi: np.ndarray, tol: float = 1e-13) -> MPSState:
    """Exact charge-conserving MPS of a dense state psi[s_0, ..., s_{N-1}] (local dim 4)."""
    n = psi.ndim
    rest = psi.reshape(1, -1)
    left_q = np.zeros((1, 2), dtype=np.int64)
    tensors, bonds = [], [left_q]
    for k in range(n):
        dl = rest.shape[0]
        mat = rest.reshape(dl * 4, -1)
        row_q = (left_q[:, None, :] + PHYS_Q[None, :, :]).reshape(-1, 2)
        groups = _group(_charge_key(row_q))
        u_parts, r_parts, q_parts = [], [], []
        for _, rows in sorted(groups.items()):
            sub = mat[rows]
            if not np.any(np.abs(sub) > tol):
                continue
            u, s, vh = np.linalg.svd(sub, full_matrices=False)
            keep = s > tol
            if not np.any(keep):
                continue
            block = np.zeros((dl * 4, int(np.sum(keep))), dtype=np.complex128)
            block[rows] = u[:, keep]
            u_parts.append(block)
            r_parts.append(s[keep, None] * vh[keep])
            q_parts.append(np.repeat(row_q[rows[0]][None, :], int(np.sum(keep)), axis=0))
        U = np.hstack(u_parts)
        tensors.append(U.reshape(dl, 4, -1))
        rest = np.vstack(r_parts)
        left_q = np.vstack(q_parts)
        bonds.append(left_q)
    tensors[-1] = np.tensordot(tensors[-1], rest, axes=(2, 0))   # absorb the final 1x1 factor
    state = MPSState(tensors, bonds, center=n - 1)
    validate_charge_conservation(state)
    return state


def spin_sector_states(n_sites: int, kind: str, tol: float = 1e-12):
    """Split an initial state with one fermion per site into total-spin sectors.

    Returns [(S, weight, MPSState normalised), ...] with weights summing to 1.
    H_eff, the jump operators and every recorded observable are SU(2) scalars,
    so trajectories started in different S sectors never mix and ensemble
    averages are exactly sum_S weight_S <O>_S (cross terms vanish by the
    Wigner-Eckart theorem).  Each sector keeps S2 = S(S+1) along every trajectory.
    """
    psi = mps_to_dense(initial_mps(n_sites, kind))
    flat = psi.reshape(-1)
    configs = np.nonzero(np.abs(flat) > tol)[0]
    digits = np.array(np.unravel_index(configs, psi.shape)).T          # (n_conf, N)
    if not np.all((digits == 1) | (digits == 2)):
        return None                                                    # not purely singly occupied
    # Spin space: every configuration with one fermion per site and the same Sz.
    n_up = int(np.sum(digits[0] == 1))
    from itertools import combinations
    basis = []
    for ups in combinations(range(n_sites), n_up):
        basis.append(tuple(1 if i in ups else 2 for i in range(n_sites)))
    index = {b: k for k, b in enumerate(basis)}
    dim = len(basis)
    S2 = np.zeros((dim, dim))
    for col, b in enumerate(basis):
        sz = [0.5 if s == 1 else -0.5 for s in b]
        S2[col, col] += 0.75 * n_sites + 2.0 * sum(sz[i] * sz[j] for i in range(n_sites) for j in range(i + 1, n_sites))
        for i in range(n_sites):
            for j in range(i + 1, n_sites):
                if b[i] != b[j]:                     # S+_i S-_j + h.c. (sign +1 for one fermion per site)
                    nb = list(b)
                    nb[i], nb[j] = b[j], b[i]
                    S2[index[tuple(nb)], col] += 1.0
    vec = np.array([psi[b] for b in basis])
    evals, evecs = np.linalg.eigh(S2)
    sectors = []
    for S2val in np.unique(np.round(evals, 6)):
        V = evecs[:, np.abs(evals - S2val) < 1e-6]
        comp = V @ (V.conj().T @ vec)
        w = float(np.vdot(comp, comp).real)
        if w < tol:
            continue
        dense = np.zeros(psi.shape, dtype=np.complex128)
        for amp, b in zip(comp / np.sqrt(w), basis):
            dense[b] = amp
        S = 0.5 * (np.sqrt(1.0 + 4.0 * S2val) - 1.0)
        sectors.append((float(round(2 * S) / 2), w, mps_from_dense(dense)))
    total = sum(w for _, w, _ in sectors)
    if abs(total - 1.0) > 1e-10:
        raise RuntimeError(f"Spin-sector weights do not sum to 1: {total}")
    return sectors
