"""Projected ensembles stored as probabilities p_j and Bloch vectors r_j."""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Ensemble:
    """Projected ensemble {p_j, rho_j} with rho_j = (1 + r_j . sigma)/2.

    outcomes : environment outcomes as strings "q1 q2 ..." (j = 1, 2, 3, 4 is
               "00", "01", "10", "11" for L = 3)
    p        : probabilities, normalized to 1
    r        : Bloch vectors, shape (number of members, 3). Estimates from
               finite shots can be slightly longer than 1.
    missing  : probability of outcomes left out because an axis had no shots
    """

    outcomes: tuple
    p: np.ndarray
    r: np.ndarray
    missing: float = field(default=0.0)

    def __post_init__(self):
        p = np.asarray(self.p, dtype=float)
        if not len(p) or p.sum() <= 0:
            raise ValueError("The ensemble has no members.")
        object.__setattr__(self, "outcomes", tuple(self.outcomes))
        object.__setattr__(self, "p", p / p.sum())
        object.__setattr__(self, "r", np.asarray(self.r, dtype=float).reshape(len(p), 3))

    @property
    def lengths(self):
        """|r_j| for every member."""
        return np.linalg.norm(self.r, axis=1)

    @property
    def r_S(self):
        """Bloch vector of the reduced state: r_S = sum_j p_j r_j."""
        return self.p @ self.r

    @property
    def angles(self):
        """(theta_j, phi_j); nan where |r_j| = 0."""
        length = self.lengths
        with np.errstate(invalid="ignore", divide="ignore"):
            theta = np.arccos(np.clip(self.r[:, 2] / length, -1, 1))
        phi = np.mod(np.arctan2(self.r[:, 1], self.r[:, 0]), 2 * np.pi)
        return theta, np.where(length > 0, phi, np.nan)

    @classmethod
    def from_records(cls, records):
        """Read the list-of-dictionaries format used in the original notebook."""
        return cls([s["environment"] for s in records], [s["lambda"] for s in records],
                   [[s["x"], s["y"], s["z"]] for s in records])


def environment_string(index, L, system=0):
    """Environment outcome of a basis state, ordered q1, q2, ... (S left out)."""
    return "".join(str((index >> q) & 1) for q in range(L) if q != system)


def exact_ensemble(state, system=0, cutoff=1e-12):
    """Projected ensemble of a pure state vector. Outcomes with p_j < cutoff are left out."""
    state = np.asarray(state, dtype=complex)
    L = int(np.log2(len(state)))
    branches = {}
    for index, amplitude in enumerate(state):
        branch = branches.setdefault(environment_string(index, L, system), np.zeros(2, complex))
        branch[(index >> system) & 1] = amplitude

    outcomes, p, r = [], [], []
    for outcome in sorted(branches):
        a, b = branches[outcome]
        prob = abs(a) ** 2 + abs(b) ** 2
        if prob < cutoff:
            continue
        coherence = np.conj(a) * b
        outcomes.append(outcome)
        p.append(prob)
        r.append(np.array([2 * coherence.real, 2 * coherence.imag,
                           abs(a) ** 2 - abs(b) ** 2]) / prob)
    return Ensemble(outcomes, p, r)


def exact_trajectory(model, steps):
    """Exact ensembles for n = 1, ..., steps. Entry [n - 1] is step n."""
    return [exact_ensemble(model.exact_state(n)) for n in range(1, steps + 1)]


def exact_snapshots(model, kicks):
    """{n: exact ensemble} at the chosen kicks. Kick 0 is the initial state."""
    return {n: exact_ensemble(model.exact_state(n)) for n in kicks}
