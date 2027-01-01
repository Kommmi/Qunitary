"""Comparison metrics. Definitions: docs/notation.md, section Metrics.

noise_mixedness      Lambda     mixedness caused by noise
resolved_mixedness   D          mixedness resolved by the ensemble
total_deviation      Gamma      W1 distance to the exact ensemble, full states
direction_deviation  Gamma_dir  the same, directions only
survival_score       eta        1 - Gamma / (pi/4)
aggregate_direction_deviation   Gamma_agg, directions pooled over all steps
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack

GAMMA_MIX = np.pi / 4  # Gamma of a fully mixed ensemble against any pure one


# --- need only the implemented ensemble ---------------------------------------

def noise_mixedness(ens):
    """Lambda = 1 - sum_j p_j |r_j|. Slightly negative values are shot noise."""
    return float(1 - ens.p @ ens.lengths)


def resolved_mixedness(ens):
    """D = sum_j p_j |r_j| - |r_S|, so that Lambda + D = 1 - |r_S|."""
    return float(ens.p @ ens.lengths - np.linalg.norm(ens.r_S))


# --- distances ----------------------------------------------------------------

def _into_ball(r):
    """Shorten vectors that shot noise made longer than 1; leave the rest alone."""
    return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1.0)


def bures_angle(r, s):
    """arccos sqrt(F) between qubit states, for all pairs of Bloch vectors in r and s."""
    r, s = _into_ball(np.atleast_2d(r)), _into_ball(np.atleast_2d(s))
    mixed_r = np.clip(1 - (r ** 2).sum(1), 0, None)
    mixed_s = np.clip(1 - (s ** 2).sum(1), 0, None)
    F = (1 + r @ s.T + np.sqrt(np.outer(mixed_r, mixed_s))) / 2
    return np.arccos(np.sqrt(np.clip(F, 0, 1)))


def wasserstein1(p, q, cost):
    """min sum_jk pi_jk cost_jk over couplings pi with marginals p and q."""
    p, q = np.asarray(p) / np.sum(p), np.asarray(q) / np.sum(q)
    m, k = len(p), len(q)
    marginals = vstack([kron(eye(m), np.ones((1, k))), kron(np.ones((1, m)), eye(k))]).tocsr()
    # The last constraint follows from the others.
    result = linprog(np.asarray(cost).ravel(), A_eq=marginals[:-1],
                     b_eq=np.concatenate([p, q])[:-1], method="highs")
    if not result.success:
        raise RuntimeError(f"Optimal transport failed: {result.message}")
    return max(float(result.fun), 0.0)


def _directions(ens, cutoff):
    keep = ens.lengths >= cutoff
    return ens.p[keep], ens.r[keep] / ens.lengths[keep, None]


# --- compare with the exact ensemble ------------------------------------------

def total_deviation(ens, exact):
    """Gamma = W1(implemented, exact) with the Bures angle as ground distance."""
    return wasserstein1(ens.p, exact.p, bures_angle(ens.r, exact.r))


def survival_score(ens, exact):
    """eta = 1 - Gamma/(pi/4): 1 is exact, 0 is no better than fully mixed."""
    return 1 - total_deviation(ens, exact) / GAMMA_MIX


def direction_deviation(ens, exact, cutoff=0.1):
    """Gamma_dir: Gamma with every r_j rescaled to length 1.

    Members with |r_j| < cutoff have no reliable direction and are left out.
    Returns nan if none remain. Report dropped_weight alongside.
    """
    p, u = _directions(ens, cutoff)
    if not len(p):
        return float("nan")
    return wasserstein1(p, exact.p, bures_angle(u, exact.r))


def dropped_weight(ens, cutoff=0.1):
    """Probability of the members left out by the direction cutoff."""
    return float(ens.p[ens.lengths < cutoff].sum())


def aggregate_direction_deviation(trajectory, exact, cutoff=0.1):
    """Gamma_agg = W1(mu_tilde, mu), with directions pooled over all steps.

    Ignores time order. Never exceeds the mean of Gamma_dir over the steps,
    provided the cutoff drops no members.
    """
    if len(trajectory) != len(exact):
        raise ValueError("Both trajectories need the same number of steps.")
    kept = [_directions(e, cutoff) for e in trajectory]
    p, u = np.concatenate([k[0] for k in kept]), np.concatenate([k[1] for k in kept])
    if not len(p):
        return float("nan")
    q, v = np.concatenate([e.p for e in exact]), np.concatenate([e.r for e in exact])
    return wasserstein1(p, q, bures_angle(u, v))


def reduced_state_infidelity(ens, exact):
    """1 - F(rho_S, exact rho_S): what the reduced state alone would tell you."""
    return float(1 - np.cos(bures_angle(ens.r_S, exact.r_S)[0, 0]) ** 2)


def summarize(trajectory, exact, cutoff=0.1):
    """Mean over the steps of every metric, plus Gamma_agg (one number per run)."""
    table = metric_table(trajectory, exact, cutoff)
    summary = {key: float(np.mean(values)) for key, values in table.items() if key != "n"}
    summary["Gamma_agg"] = aggregate_direction_deviation(trajectory, exact, cutoff)
    return summary


def metric_table(trajectory, exact, cutoff=0.1):
    """All per-step metrics as a dictionary of arrays, for steps 1, 2, ..."""
    if len(trajectory) != len(exact):
        raise ValueError("Both trajectories need the same number of steps.")
    pairs = list(zip(trajectory, exact))
    total = np.array([total_deviation(a, b) for a, b in pairs])
    return {
        "n": np.arange(1, len(exact) + 1),
        "Lambda": np.array([noise_mixedness(a) for a in trajectory]),
        "D": np.array([resolved_mixedness(a) for a in trajectory]),
        "Gamma": total,
        "Gamma_dir": np.array([direction_deviation(a, b, cutoff) for a, b in pairs]),
        "eta": 1 - total / GAMMA_MIX,
        "infidelity_S": np.array([reduced_state_infidelity(a, b) for a, b in pairs]),
        "dropped": np.array([dropped_weight(a, cutoff) for a in trajectory]),
    }
