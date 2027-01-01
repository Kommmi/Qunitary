"""Models: exact evolution and circuits.

Qubit 0 is the system S and the other qubits are the environment E. Matrices
use Qiskit's ordering, in which qubit 0 is the least significant bit.
"""
from dataclasses import asdict, dataclass
from functools import reduce
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from scipy.linalg import expm

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def pauli_on(P, i, L):
    """P acting on qubit i of L, in Qiskit ordering."""
    return reduce(np.kron, [P if q == i else I2 for q in reversed(range(L))])


def product_state(theta0, phi0, L):
    """|theta0, phi0>^L with |theta, phi> = cos(theta/2)|0> + e^{i phi} sin(theta/2)|1>."""
    single = np.array([np.cos(theta0 / 2), np.exp(1j * phi0) * np.sin(theta0 / 2)])
    return reduce(np.kron, [single] * L)


def append_product_state(qc, theta0, phi0):
    """Prepare |theta0, phi0> on every qubit. Adds no gates for |00...0>."""
    for q in range(qc.num_qubits):
        if theta0:
            qc.ry(theta0, q)
        if phi0:
            qc.rz(phi0, q)


@dataclass(frozen=True)
class QKT:
    """Quantum kicked top.

    U = exp[-i (kappa/L) J_z^2] exp[-i alpha J_y]. All ZZ terms commute, so one
    circuit step is exact: there is no Trotter error.
    """

    kappa: float
    alpha: float = np.pi / 2
    L: int = 3
    theta0: float = np.pi / 2  # spin coherent state along +y
    phi0: float = np.pi / 2

    name = "qkt"

    @property
    def zz_pairs(self):
        return list(combinations(range(self.L), 2))

    def params(self):
        return {"model": self.name, **{k: float(v) if k != "L" else int(v)
                                       for k, v in asdict(self).items()}}

    def label(self):
        """Folder name for saved data. Includes every parameter that changes the result."""
        return (f"qkt_L={self.L}_kappa={self.kappa:g}_alpha={self.alpha:.4f}"
                f"_theta0={self.theta0:.4f}_phi0={self.phi0:.4f}")

    # --- circuit ---
    def append_step(self, qc):
        for q in range(self.L):
            qc.ry(self.alpha, q)
        for i, j in self.zz_pairs:
            qc.rzz(self.kappa / self.L, i, j)

    def circuit(self, n):
        """State preparation followed by n steps, without measurements."""
        qc = QuantumCircuit(self.L)
        append_product_state(qc, self.theta0, self.phi0)
        for _ in range(n):
            self.append_step(qc)
        return qc

    # --- exact evolution, built from spin operators and independent of the circuit ---
    def step_unitary(self):
        Jy = sum(pauli_on(Y, i, self.L) for i in range(self.L)) / 2
        Jz = sum(pauli_on(Z, i, self.L) for i in range(self.L)) / 2
        return expm(-1j * self.kappa / self.L * Jz @ Jz) @ expm(-1j * self.alpha * Jy)

    def exact_state(self, n):
        psi0 = product_state(self.theta0, self.phi0, self.L)
        return np.linalg.matrix_power(self.step_unitary(), n) @ psi0
