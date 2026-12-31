"""TF-QuanONet in the gates of an IBM processor (RZ, SX, CZ) with Pauli twirling.

The single-qubit gates between two CZ gates merge into one block, RZ SX RZ SX RZ, or RZ SX RZ for a Hadamard gate.  The
twirl multiplies a random Pauli operator to every block, carries it through the CZ gates, and undoes it in the next
block, so it needs no extra pulses.  What is left at the end only flips measured bits.
"""
import numpy as np

from qno.models.catalog import TrainedModel
from qno.terrain.inputs import SECTIONS

QUBITS = 5
PAULI = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [0, -1]], [[0, 1], [-1, 0]]], complex)  # index x + 2 z
HADAMARD = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
OUTCOME_BITS = (np.arange(2 ** QUBITS)[:, None] >> np.arange(QUBITS)) & 1  # bit k = logical qubit k


def matrix(a, b, c, d):
    return np.stack([np.stack([a, b], -1), np.stack([c, d], -1)], -2)


def rx(angle):
    half = np.asarray(angle, float) / 2
    return matrix(np.cos(half), -1j * np.sin(half), -1j * np.sin(half), np.cos(half))


def ry(angle):
    half = np.asarray(angle, float) / 2
    return matrix(np.cos(half), -np.sin(half), np.sin(half), np.cos(half)).astype(complex)


def rz(angle):
    half = np.asarray(angle, float) / 2
    return matrix(np.exp(-1j * half), 0j * half, 0j * half, np.exp(1j * half))


def euler_angles(u):
    """u = RZ(phi) RY(theta) RZ(lambda) up to a phase."""
    a, b, c, d = u[..., 0, 0], u[..., 0, 1], u[..., 1, 0], u[..., 1, 1]
    no_a, no_c = np.abs(a) < 1e-9, np.abs(c) < 1e-9
    theta = 2 * np.arctan2(np.abs(c), np.abs(a))
    phi = np.where(no_a, np.angle(-c * np.conj(b)), np.where(no_c, np.angle(d * np.conj(a)), np.angle(c * np.conj(a))))
    return theta, phi, np.where(no_a | no_c, 0, np.angle(-b * np.conj(a)))


def z_sum(probabilities, flips):
    """Sum of Z over the qubits for every row, with the bit flips of the twirl undone."""
    signs = [1 - 2 * (OUTCOME_BITS[:, k][None] ^ flips[:, k][:, None]) for k in range(QUBITS)]
    return np.einsum("rj,rj->r", probabilities, np.stack(signs).sum(0).astype(float))


class DeviceCircuit:
    """events: ("block", position, factors, SX gates) or ("cz", position, position), in the order of the circuit.

    A factor is "H" or (part, layer, block, logical qubit).  Block 0 also holds the encoding gate.
    """

    def __init__(self, run, placement):
        model = TrainedModel(run)
        self.state = {name: value.double().numpy() for name, value in model.net.circuit(0).items()}
        self.mean, self.std, self.bias = model.mean, model.std, float(self.state["bias"][0])
        layers = [("trunk", k) for k in range(model.settings["trunk_layers"])]
        layers += [("branch", k) for k in range(model.settings["branch_layers"])]
        places, rings = placement["places"], placement["rings"]
        assert len(rings) == 2 * len(layers)

        self.qubits, self.events, waiting = placement["qubits"], [], [[] for _ in range(QUBITS)]

        def finish_block(p):
            factors, waiting[p] = waiting[p], []
            if all(factor == "H" for factor in factors):  # two Hadamard gates cancel
                if len(factors) % 2:
                    self.events.append(("block", p, ["H"], 1))
            else:
                self.events.append(("block", p, factors, 2))

        for r, ring in enumerate(rings):
            for q in range(QUBITS):
                waiting[places[r][q]].append((*layers[r // 2], r % 2, q))
            for control, target in ring:
                waiting[target].append("H")
                finish_block(control)
                finish_block(target)
                self.events.append(("cz", control, target))
                waiting[target].append("H")
        for p in range(QUBITS):
            finish_block(p)
        self.measured = places[-1]  # final positions of the logical qubits
        self.cz_gates = sum(event[0] == "cz" for event in self.events)
        self.angles_per_row = sum(event[3] for event in self.events if event[0] == "block")

    def factor(self, factor, x, y):
        if factor == "H":
            return HADAMARD
        part, layer, block, q = factor
        a0, a1, a2 = self.state[part + "_angles"][layer, block, q]
        u = ry(a2) @ rz(a1) @ ry(a0)
        if block == 0:
            values = y if part == "trunk" else x
            value = values[:, (layer * QUBITS + q) % values.shape[1]]
            u = u @ rx(self.state[part + "_scale"][layer, q] * value + self.state[part + "_offset"][layer, q])
        return u

    def angles(self, inputs, twirls=0, rng=None):
        """RZ angles (twirls, links, angles_per_row) and bit flips (twirls, links, 5).  twirls = 0: no twirl."""
        x, y = np.asarray(inputs[:, :SECTIONS], float), np.asarray(inputs[:, SECTIONS:], float)
        rows, links = max(twirls, 1), len(x)
        flip_x, flip_z = np.zeros((2, QUBITS, rows, links), np.int8)  # Pauli operator on every position
        carried = np.zeros((QUBITS, rows, links))                     # RZ moved to the next block
        angles, j = np.empty((rows, links, self.angles_per_row)), 0
        for event in self.events:
            if event[0] == "cz":
                _, a, b = event
                flip_z[a], flip_z[b] = flip_z[a] ^ flip_x[b], flip_z[b] ^ flip_x[a]
                continue
            _, p, factors, pulses = event
            u = np.eye(2, dtype=complex)
            for factor in factors:
                u = self.factor(factor, x, y) @ u
            u = np.broadcast_to(u, (rows, links, 2, 2))
            new = np.zeros((2, rows, links), np.int8)
            if twirls:
                new = rng.integers(0, 2, (2, rows, links)).astype(np.int8)
            undo = np.conj(np.swapaxes(PAULI[flip_x[p] + 2 * flip_z[p]], -1, -2))
            theta, phi, lam = euler_angles(PAULI[new[0] + 2 * new[1]] @ u @ undo)
            flip_x[p], flip_z[p] = new
            if pulses == 1:
                angles[..., j] = carried[p] + lam - np.pi / 2
                carried[p] = phi + np.pi / 2
            else:
                angles[..., j], angles[..., j + 1] = carried[p] + lam, theta + np.pi
                carried[p] = phi + np.pi
            j += pulses
        flips = np.stack([flip_x[self.measured[q]] for q in range(QUBITS)], -1)
        return (angles + np.pi) % (2 * np.pi) - np.pi, flips

    def probabilities(self, angles):
        rows, j = len(angles), 0
        state = np.zeros((rows,) + (2,) * QUBITS, complex)
        state[(slice(None),) + (0,) * QUBITS] = 1

        def apply(u, p):
            moved = np.moveaxis(state, p + 1, -1)
            u = u if u.ndim == 2 else u.reshape(rows, 1, 1, 1, 1, 2, 2)
            return np.moveaxis(np.einsum("...ij,...j->...i", u, moved), -1, p + 1)

        for event in self.events:
            if event[0] == "cz":
                both = [slice(None)] * (QUBITS + 1)
                both[event[1] + 1] = both[event[2] + 1] = 1
                state[tuple(both)] *= -1
                continue
            for _ in range(event[3]):
                state = apply(rz(angles[:, j]), event[1])
                state = apply(SX, event[1])
                j += 1
        order = [0] + [self.measured[q] + 1 for q in range(QUBITS - 1, -1, -1)]
        return np.transpose(np.abs(state) ** 2, order).reshape(rows, 2 ** QUBITS)

    def exact_z_sum(self, inputs, batch=200):
        angles = self.angles(inputs)[0][0]
        no_flips = np.zeros((batch, QUBITS), int)
        parts = [self.probabilities(angles[i:i + batch]) for i in range(0, len(angles), batch)]
        return np.concatenate([z_sum(p, no_flips[:len(p)]) for p in parts])

    def power(self, z):
        return (z + self.bias) * self.std + self.mean

    def qiskit_circuit(self, processor_qubits, directed_edges):
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector

        q, angles, j = self.qubits, ParameterVector("a", self.angles_per_row), 0
        circuit = QuantumCircuit(processor_qubits, QUBITS)
        for event in self.events:
            if event[0] == "cz":
                a, b = q[event[1]], q[event[2]]
                circuit.cz(*((a, b) if (a, b) in directed_edges else (b, a)))
                continue
            for _ in range(event[3]):
                circuit.rz(angles[j], q[event[1]])
                circuit.sx(q[event[1]])
                j += 1
        circuit.barrier(q)
        for k in range(QUBITS):
            circuit.measure(q[self.measured[k]], k)
        return circuit
