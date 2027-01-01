"""Conditional tomography: measure S in X, Y, Z and E in the computational basis."""
import numpy as np
from qiskit import QuantumCircuit

from .ensembles import Ensemble, environment_string

AXES = ("X", "Y", "Z")


def tomography_circuit(base, axis, system=0):
    """Add the basis change on S and measure every qubit."""
    L = base.num_qubits
    qc = QuantumCircuit(L, L)
    qc.compose(base, inplace=True)
    if axis == "X":
        qc.h(system)
    elif axis == "Y":
        qc.sdg(system)
        qc.h(system)
    elif axis != "Z":
        raise ValueError("axis must be X, Y or Z")
    qc.measure(range(L), range(L))
    return qc


def tomography_circuits(model, n, system=0):
    base = model.circuit(n)
    return {axis: tomography_circuit(base, axis, system) for axis in AXES}


def protocol_circuit(model, n=1, axis="X", system=0):
    """The full measurement circuit with its stages marked by labelled barriers.

    For drawing only: the gates are those of tomography_circuit, but the
    barriers would stop a compiler from merging gates across stages.
    """
    L = model.L
    qc = QuantumCircuit(L, L)
    qc.compose(model.circuit(0), inplace=True)
    qc.barrier(label="initial state")
    for k in range(1, n + 1):
        model.append_step(qc)
        qc.barrier(label=f"kick {k}")
    qc.compose(tomography_circuit(QuantumCircuit(L), axis, system), inplace=True)
    return qc


def _joint(counts, L, system):
    """{environment outcome: [weight with S = 0, weight with S = 1]}"""
    joint = {}
    for key, weight in counts.items():
        key = str(key).replace(" ", "")
        if len(key) != L or set(key) - {"0", "1"}:
            raise ValueError(f"Expected a {L}-bit outcome, got {key!r}")
        index = int(key, 2)
        branch = joint.setdefault(environment_string(index, L, system), np.zeros(2))
        branch[(index >> system) & 1] += weight
    return joint


def ensemble_from_counts(counts_by_axis, L, system=0):
    """Reconstruct the ensemble from X, Y and Z outcome counts (or probabilities).

    p_j is averaged over the three axes. Bloch vectors are not rescaled, so
    |r_j| can exceed 1 by shot noise. An outcome is left out if any axis has no
    shots for it.
    """
    joint = {axis: _joint(counts_by_axis[axis], L, system) for axis in AXES}
    totals = {axis: sum(b.sum() for b in joint[axis].values()) for axis in AXES}

    outcomes, p, r, missing = [], [], [], 0.0
    for outcome in sorted(set().union(*joint.values())):
        branch = {axis: joint[axis].get(outcome, np.zeros(2)) for axis in AXES}
        prob = np.mean([branch[a].sum() / totals[a] for a in AXES])
        if any(branch[a].sum() <= 0 for a in AXES):
            missing += prob
            continue
        outcomes.append(outcome)
        p.append(prob)
        r.append([(branch[a][0] - branch[a][1]) / branch[a].sum() for a in AXES])
    return Ensemble(outcomes, p, r, missing)
