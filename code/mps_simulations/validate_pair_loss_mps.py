#!/usr/bin/env python3
"""Fast preflight tests for the charge-conserving pair-loss MPS implementation.

Besides the symmetry / particle-number tests, the no-jump TEBD evolution with
periodic boundary conditions is compared with dense exact evolution under
H_eff in the fixed (N_up, N_dn) sector (N=4 and N=6, which have an even and an
odd number of particles per spin and therefore opposite fermionic boundary
signs).  The same comparison with open boundaries shows that the test can tell
the two boundary conditions apart.
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
from scipy.linalg import expm

import pair_loss_mps_core as core
import exact_long_time_limits as exact_limits
from analyse_pair_loss_mps import theory_predictions


def close(name: str, value: float, target: float, atol: float = 1e-8):
    if not np.isfinite(value) or abs(value - target) > atol:
        raise RuntimeError(f"{name}: got {value:.12g}, expected {target:.12g} (tol {atol:g})")


# ---------------------------------------------------------------------------
# Dense exact reference (same conventions as dissipative_spectral_function.py)
# ---------------------------------------------------------------------------
def _parity_below(mask: int, mode: int) -> float:
    return -1.0 if bin(mask & ((1 << mode) - 1)).count("1") % 2 else 1.0


def _sector_basis(n_sites, n_up, n_dn):
    states = []
    for ups in combinations(range(n_sites), n_up):
        mu = sum(1 << (2 * i) for i in ups)
        for dns in combinations(range(n_sites), n_dn):
            states.append(mu | sum(1 << (2 * i + 1) for i in dns))
    return states


def exact_heff(n_sites, n_up, n_dn, t_hop, U, gamma, boundary):
    basis = _sector_basis(n_sites, n_up, n_dn)
    index = {s: k for k, s in enumerate(basis)}
    H = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    for col, s in enumerate(basis):
        for j in range(n_sites):
            nu, nd = (s >> (2 * j)) & 1, (s >> (2 * j + 1)) & 1
            H[col, col] += U * (nu - 0.5) * (nd - 0.5) - 1j * gamma * nu * nd
        for (i, j) in core.bond_list(n_sites, boundary):
            for spin in (0, 1):
                mi, mj = 2 * i + spin, 2 * j + spin
                for create, destroy in ((mi, mj), (mj, mi)):
                    if (s >> destroy) & 1 and not (s >> create) & 1:
                        sign = _parity_below(s, destroy)
                        s1 = s ^ (1 << destroy)
                        sign *= _parity_below(s1, create)
                        H[index[s1 | (1 << create)], col] += -t_hop * sign
    return basis, H


def mps_to_sector_vector(state, basis):
    """Contract the MPS; local index (0,up,dn,updn) -> bits (2i, 2i+1), no extra sign."""
    psi = state[0][0]
    for a in state.tensors[1:]:
        psi = np.tensordot(psi, a, axes=(psi.ndim - 1, 0))
    psi = psi[..., 0]
    n_sites = len(state)
    vec = np.zeros(len(basis), dtype=np.complex128)
    for k, mask in enumerate(basis):
        idx = tuple(((mask >> (2 * i)) & 1) + 2 * ((mask >> (2 * i + 1)) & 1) for i in range(n_sites))
        vec[k] = psi[idx]
    return vec


def neel_mask(n_sites):
    return sum((1 << (2 * j)) if j % 2 == 0 else (1 << (2 * j + 1)) for j in range(n_sites))


def compare_with_exact(n_sites, boundary_mps, boundary_exact, T=0.5, dt=0.005,
                       t_hop=1.0, U=10.0, gamma=10.0):
    basis, H = exact_heff(n_sites, n_sites // 2, n_sites // 2, t_hop, U, gamma, boundary_exact)
    psi0 = np.zeros(len(basis), dtype=np.complex128)
    psi0[basis.index(neel_mask(n_sites))] = 1.0
    psi_exact = expm(-1j * H * T) @ psi0
    norm_exact = float(np.vdot(psi_exact, psi_exact).real)

    state = core.initial_mps(n_sites, "neel")
    gates = core.make_gate_set(t_hop, U, gamma, dt, n_sites, boundary_mps)
    log_norm = 0.0
    for _ in range(int(round(T / dt))):
        core.tebd_step(state, gates, 256, 1e-14)
        log_norm += np.log(core.normalize(state))
    psi_mps = mps_to_sector_vector(state, basis)
    fidelity = abs(np.vdot(psi_exact, psi_mps)) ** 2 / norm_exact
    doublon_mps = core.site_expectations(state, core.DOUB)
    D = np.array([[((s >> (2 * j)) & 1) * ((s >> (2 * j + 1)) & 1) for s in basis] for j in range(n_sites)])
    weights = np.abs(psi_exact) ** 2 / norm_exact
    doublon_exact = D @ weights
    return {
        "N": n_sites,
        "mps_boundary": boundary_mps,
        "exact_boundary": boundary_exact,
        "infidelity": float(1.0 - fidelity),
        "no_jump_norm_mps": float(np.exp(log_norm)),
        "no_jump_norm_exact": norm_exact,
        "max_doublon_difference": float(np.max(np.abs(doublon_mps - doublon_exact))),
        "doublon_per_site_mps": doublon_mps.tolist(),
    }


def brute_force_lindblad_events(n_sites, boundary, T, t_hop=1.0, U=10.0, gamma=10.0):
    """P(n events) at time T from the full sector-resolved Liouvillian (small N only)."""
    secs = {a: exact_limits.Sector(n_sites, a, a) for a in range(n_sites // 2, -1, -1)}
    order = list(secs)
    dims = [secs[a].dim ** 2 for a in order]
    off = np.cumsum([0] + dims)
    L = np.zeros((off[-1], off[-1]), dtype=np.complex128)
    for k, a in enumerate(order):
        Ha = exact_limits.heff(secs[a], t_hop, U, gamma, boundary) if a else np.zeros((1, 1), complex)
        Ia = np.eye(secs[a].dim)
        L[off[k]:off[k + 1], off[k]:off[k + 1]] = -1j * (np.kron(Ia, Ha) - np.kron(Ha.conj(), Ia))
        if a:
            for cols, rows, signs in exact_limits.pair_jump_maps(secs[a], secs[a - 1]):
                Lj = np.zeros((secs[a - 1].dim, secs[a].dim))
                Lj[rows, cols] = signs
                L[off[k + 1]:off[k + 2], off[k]:off[k + 1]] += 2 * gamma * np.kron(Lj.conj(), Lj)
    psi = exact_limits.initial_vector("neel", secs[order[0]])
    rho0 = np.zeros(off[-1], dtype=np.complex128)
    rho0[:dims[0]] = np.outer(psi, psi.conj()).reshape(-1, order="F")
    r = expm(L * T) @ rho0
    return np.array([np.real(np.trace(r[off[k]:off[k + 1]].reshape(secs[a].dim, secs[a].dim, order="F")))
                     for k, a in enumerate(order)])


def trotter_dark_leak_rate(n_sites, dt, t_hop=1.0, U=10.0, gamma=10.0):
    """Largest decay rate that the TEBD Trotter step gives a ring dark state (N_up=N_dn=1)."""
    sec = exact_limits.Sector(n_sites, 1, 1)
    # Build the same Trotter step as tebd_step in the two-particle sector from dense parts.
    even = [(i, i + 1) for i in range(0, n_sites - 1, 2)]
    odd = [(i, i + 1) for i in range(1, n_sites - 1, 2)] + [(n_sites - 1, 0)]
    def hop(bonds):
        H = np.zeros((sec.dim, sec.dim), dtype=np.complex128)
        for col, s in enumerate(sec.states.tolist()):
            for (i, j) in bonds:
                for spin in (0, 1):
                    mi, mj = 2 * i + spin, 2 * j + spin
                    for c, d in ((mi, mj), (mj, mi)):
                        if (s >> d) & 1 and not (s >> c) & 1:
                            sg = _parity_below(s, d)
                            s1 = s ^ (1 << d)
                            sg *= _parity_below(s1, c)
                            H[sec.index[s1 | (1 << c)], col] += -t_hop * sg
        return H
    loc = np.zeros(sec.dim, dtype=np.complex128)
    for j in range(n_sites):
        nu, nd = sec.occ(j, 0), sec.occ(j, 1)
        loc += U * (nu - 0.5) * (nd - 0.5) - 1j * gamma * nu * nd
    A = hop(even) + np.diag(loc)
    B = hop(odd)
    step = expm(-1j * A * dt / 2) @ expm(-1j * B * dt) @ expm(-1j * A * dt / 2)
    dark = exact_limits.dark_subspace(A + B, sec)
    m = dark.conj().T @ step.conj().T @ step @ dark
    return float(-np.log(np.linalg.eigvalsh(0.5 * (m + m.conj().T)).min()) / dt), int(dark.shape[1])


# ---------------------------------------------------------------------------
def run_tests():
    report = {
        "spin_scalar_commutators": core.validate_spin_symmetry(1.0, 10.0, 10.0),
        "initial_S2_checks": core.validate_initial_s2(),
        "TEBD_particle_number_checks": {},
        "jump_particle_number_check": {},
        "exact_diagonalisation_checks": {},
        "theory_probability_checks": {},
        "exact_long_time_limit_checks": {},
    }

    # Exact long-time solver: reproduces the analytic open-chain limits, and on
    # the ring agrees with brute-force Lindblad integration (N=4, T=2000).
    for n_sites in (4, 6):
        for initial in ("neel", "singlet"):
            pairs = [(0, j) for j in range(1, min(4, n_sites - 1) + 1)]
            ex = exact_limits.long_time_limits(initial, n_sites, "obc", 1.0, 10.0, 10.0, pairs)
            th = theory_predictions(initial, n_sites)
            close(f"exact vs analytic OBC P(n) ({initial}, N={n_sites})",
                  float(np.max(np.abs(ex["event_probability"] - th["event_probability"]))), 0.0, 1e-8)
            if initial == "neel":
                close(f"exact OBC conditioned correlation ({initial}, N={n_sites})",
                      float(np.max(np.abs(np.array(ex["conditioned_spin_correlation_by_pair"]) - 0.25))), 0.0, 1e-8)
            ring = exact_limits.long_time_limits(initial, n_sites, "pbc", 1.0, 10.0, 10.0, pairs)
            close(f"exact PBC probability sum ({initial}, N={n_sites})", ring["probability_sum"], 1.0, 1e-8)
            close(f"exact PBC S2 conservation ({initial}, N={n_sites})", ring["full_ensemble_S2"],
                  th["full_ensemble_S2"], 1e-8)
            report["exact_long_time_limit_checks"][f"{initial}_N{n_sites}_pbc"] = {
                "event_probability": ring["event_probability"].tolist(),
                "dark_subspace_dimensions": ring["dark_subspace_dimensions"],
            }
    brute = brute_force_lindblad_events(4, "pbc", 2000.0)
    ring4 = exact_limits.long_time_limits("neel", 4, "pbc", 1.0, 10.0, 10.0, [(0, 1)])
    close("exact PBC limits vs brute-force Lindblad (neel, N=4)",
          float(np.max(np.abs(brute - ring4["event_probability"]))), 0.0, 1e-6)
    leak, n_dark = trotter_dark_leak_rate(4, 0.01)
    report["exact_long_time_limit_checks"]["brute_force_neel_N4_pbc_T2000"] = brute.tolist()
    report["exact_long_time_limit_checks"]["trotter_dark_state_leak_rate_dt0.01_N4"] = leak
    if leak > 1e-3:
        raise RuntimeError(f"Trotter leak rate of ring dark states unexpectedly large at dt=0.01: {leak:.3e}")

    # Dense-ED comparison of the no-jump evolution (Trotter dt=0.005, no truncation).
    for n_sites in (4, 6):
        pbc = compare_with_exact(n_sites, "pbc", "pbc")
        wrong = compare_with_exact(n_sites, "obc", "pbc")
        obc = compare_with_exact(n_sites, "obc", "obc")
        close(f"PBC infidelity vs exact (N={n_sites})", pbc["infidelity"], 0.0, 1e-5)
        # The norm carries the O(dt^2) Trotter error (6.7e-5 at dt=0.005, scaling as dt^2).
        close(f"PBC no-jump norm vs exact (N={n_sites})", pbc["no_jump_norm_mps"],
              pbc["no_jump_norm_exact"], 2e-4)
        close(f"PBC doublons vs exact (N={n_sites})", pbc["max_doublon_difference"], 0.0, 1e-6)
        close(f"OBC infidelity vs exact (N={n_sites})", obc["infidelity"], 0.0, 1e-5)
        dbl = np.asarray(pbc["doublon_per_site_mps"])
        close(f"PBC translation symmetry of doublons (N={n_sites})", float(np.ptp(dbl)), 0.0, 1e-7)
        if wrong["infidelity"] < 100 * max(pbc["infidelity"], 1e-9):
            raise RuntimeError("The ED test does not discriminate between PBC and OBC.")
        report["exact_diagonalisation_checks"][f"N{n_sites}"] = {
            "pbc_vs_exact_pbc": pbc, "obc_vs_exact_obc": obc, "obc_vs_exact_pbc_(should_differ)": wrong,
        }

    for boundary in core.BOUNDARIES:
        for n_sites in (2, 4, 6, 8):
            for initial in ("neel", "singlet", "dicke"):
                state = core.initial_mps(n_sites, initial)
                D = core.default_bond_dimension(n_sites)
                gates = core.make_gate_set(1.0, 10.0, 10.0, 0.05, n_sites, boundary)
                core.tebd_step(state, gates, D, 1e-12, context=f"preflight {initial} N={n_sites}")
                core.tebd_step(state, gates, D, 1e-12, context=f"preflight {initial} N={n_sites}")
                norm_before_normalization = core.norm2(state)
                core.normalize(state)
                core.validate_charge_conservation(state)
                number = core.calculate_particle_number(state)
                close(f"N after no-jump TEBD ({initial}, N={n_sites}, {boundary})", number, n_sites, 2e-8)
                s2_mpo = core.expect_s2_mpo(state)
                s2_pair = core.calculate_s2_from_pair_sum(state)
                close(f"MPO/pair-sum S2 ({initial}, N={n_sites}, {boundary})", s2_mpo, s2_pair, 2e-8)
                if initial == "singlet":
                    close(f"singlet S2 after TEBD (N={n_sites}, {boundary})", s2_mpo, 0.0, 2e-7)
                elif initial == "dicke":
                    expected_dicke_s2 = (n_sites / 2.0) * (n_sites / 2.0 + 1.0)
                    close(f"Dicke S2 after TEBD (N={n_sites})", s2_mpo, expected_dicke_s2, 2e-7)
                    close(f"Dicke no-jump norm (N={n_sites}, {boundary})", norm_before_normalization, 1.0, 2e-10)
                    doublon_total = float(np.sum(core.site_expectations(state, core.DOUB)))
                    close(f"Dicke doublon probability (N={n_sites}, {boundary})", doublon_total, 0.0, 2e-10)
                    for j in range(1, n_sites):
                        close(f"Dicke pair correlation (0,{j}), N={n_sites}",
                              core.calculate_pair_corr(state, 0, j), 0.25, 2e-8)
                        close(f"Dicke pair occupancy (0,{j}), N={n_sites}",
                              core.calculate_pair_condition(state, 0, j), 1.0, 2e-8)
                report["TEBD_particle_number_checks"][f"{initial}_N{n_sites}_{boundary}"] = {
                    "particle_number": number,
                    "S2_MPO": s2_mpo,
                    "S2_pair_sum": s2_pair,
                    "norm_before_normalization": float(norm_before_normalization),
                    "max_charge_forbidden_tensor_entry": core.validate_charge_conservation(state),
                }

    # Force one physical local pair-loss operation after a step that creates
    # a small doublon amplitude. It must remove exactly one up/down pair.
    state = core.initial_mps(4, "neel")
    core.tebd_step(state, core.make_gate_set(1.0, 10.0, 10.0, 0.05, 4, "pbc"), 16, 1e-12)
    core.normalize(state)
    doublons = core.site_expectations(state, core.DOUB)
    site = int(np.argmax(doublons))
    if doublons[site] <= 1e-12:
        raise RuntimeError("Preflight state did not develop a doublon amplitude; jump test inconclusive.")
    core.apply_pair_loss_jump(state, site)
    core.validate_charge_conservation(state)
    core.normalize(state)
    post_jump_n = core.calculate_particle_number(state)
    close("particle number after one pair-loss jump", post_jump_n, 2.0, 2e-8)
    post_jump_s2_mpo = core.expect_s2_mpo(state)
    post_jump_s2_pair = core.calculate_s2_from_pair_sum(state)
    close("MPO/pair-sum S2 after jump", post_jump_s2_mpo, post_jump_s2_pair, 2e-8)
    core.tebd_step(state, core.make_gate_set(1.0, 10.0, 10.0, 0.05, 4, "pbc"), 16, 1e-12)
    core.normalize(state)
    core.validate_charge_conservation(state)
    close("particle number one step after the jump", core.calculate_particle_number(state), 2.0, 2e-8)
    report["jump_particle_number_check"] = {
        "selected_site": site,
        "pre_jump_double_occupancy": float(doublons[site]),
        "post_jump_particle_number": post_jump_n,
        "post_jump_S2_MPO": post_jump_s2_mpo,
        "post_jump_S2_pair_sum": post_jump_s2_pair,
    }

    # Total-spin strata of the initial states: exact weights and S2 = S(S+1).
    for n_sites in (4, 6, 8):
        sectors = core.spin_sector_states(n_sites, "neel")
        th = theory_predictions("neel", n_sites)["event_probability"]
        weights = {S: w for S, w, _ in sectors}
        close(f"Neel spin-sector weights vs w_S (N={n_sites})",
              float(max(abs(weights.get(n_sites / 2 - n, 0.0) - th[n]) for n in range(n_sites // 2 + 1))), 0.0, 1e-10)
        for S, w, m in sectors:
            close(f"S2 of the S={S:g} sector state (N={n_sites})", core.expect_s2_mpo(m), S * (S + 1), 1e-10)
            close(f"norm of the S={S:g} sector state (N={n_sites})", core.norm2(m), 1.0, 1e-10)

    # Pulse schedule bookkeeping.
    sched = core.build_loss_schedule(10.0, 200, "pulse", 1.0, 2.0)
    close("pulse steps", float(np.sum(sched["step_on"])), 40.0, 0)
    close("pulse start", sched["pulse_start"], 1.0, 1e-12)
    close("pulse end", sched["pulse_end"], 3.0, 1e-12)

    for initial, n_sites in (("neel", 2), ("neel", 4), ("neel", 6), ("neel", 8), ("singlet", 8),
                             ("dicke", 2), ("dicke", 4), ("dicke", 6), ("dicke", 8)):
        theory = theory_predictions(initial, n_sites)
        probability_sum = float(np.sum(theory["event_probability"]))
        close(f"asymptotic event probabilities sum ({initial}, N={n_sites})", probability_sum, 1.0, 1e-12)
        report["theory_probability_checks"][f"{initial}_N{n_sites}"] = {
            "particle_fraction_limit": theory["particle_fraction"],
            "no_loss_probability_limit": theory["no_loss_probability"],
            "event_probabilities": theory["event_probability"].tolist(),
            "event_probability_sum": probability_sum,
            "unconditioned_S2_limit": theory["full_ensemble_S2"],
        }

    return report


if __name__ == "__main__":
    print(json.dumps(run_tests(), indent=2))
    print("ALL PREFLIGHT CHECKS PASSED")
