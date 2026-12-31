import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Kraus, Statevector

from qno.models.gate_errors import PAULI, CircuitWithGateErrors, z_sum_of_outcomes
from qno.models.quanonet import QuanONet

QUBITS, INPUTS = 5, torch.tensor([[0.3, -0.8, 1.1, 0.4, -0.2, 0.9, -1.3, 0.6, 0.1, -0.5, 0.7, 1.2, -0.9, 0.2, 0.5, -0.4,
                                   0.8, -0.1, 0.35, -0.6]])


def small_circuit():
    net = QuanONet(16, 4, branch_layers=2, trunk_layers=1, seeds=(3,), scale=0.7)
    with torch.no_grad():
        net.branch_offset += 0.2
        net.trunk_offset -= 0.4
    return net


def gates(net, inputs):
    p, x = net.circuit(0), {"trunk": inputs[16:], "branch": inputs[:16]}
    for part in ("trunk", "branch"):
        for layer in range(len(p[f"{part}_scale"])):
            for q in range(QUBITS):
                value = x[part][(layer * QUBITS + q) % len(x[part])]
                angle = p[f"{part}_scale"][layer, q] * value + p[f"{part}_offset"][layer, q]
                yield "rx", (q,), [float(angle)]
            for block in range(2):
                for q in range(QUBITS):
                    yield "ry rz ry", (q,), p[f"{part}_angles"][layer, block, q].tolist()
                for q in range(QUBITS):
                    yield "cx", (q, (q + 1) % QUBITS), []


def append(circuit, name, qubits, angles):
    if name == "cx":
        circuit.cx(*qubits)
    elif name == "rx":
        circuit.rx(angles[0], *qubits)
    else:
        for gate, angle in zip((circuit.ry, circuit.rz, circuit.ry), angles):
            gate(angle, *qubits)


def outcomes(probabilities):  # Qiskit counts qubit 0 as the last bit
    return np.array(probabilities).reshape((2,) * QUBITS).transpose(range(QUBITS - 1, -1, -1)).ravel()


def test_quanonet():
    net, circuit = small_circuit(), QuantumCircuit(QUBITS)
    for gate in gates(net, INPUTS[0]):
        append(circuit, *gate)
    expected = outcomes(Statevector(circuit).probabilities())
    computed = net.probabilities(INPUTS[None, :, :16], INPUTS[None, :, 16:])[0, 0].detach().numpy()
    assert np.allclose(computed, expected, atol=1e-6)


def depolarizing(p, qubits):
    operators = PAULI if qubits == 1 else [np.kron(a, b) for a in PAULI for b in PAULI]
    others = len(operators) - 1
    return Kraus([np.sqrt(1 - p if i == 0 else p / others) * matrix for i, matrix in enumerate(operators)])


@pytest.mark.parametrize("p", [0.0, 0.01])
def test_gate_errors(p):
    net, state = small_circuit(), DensityMatrix.from_label("0" * QUBITS)
    errors = {1: depolarizing(p / 10, 1), 2: depolarizing(p, 2)}
    for name, qubits, angles in gates(net, INPUTS[0]):
        circuit = QuantumCircuit(QUBITS)
        append(circuit, name, qubits, angles)
        state = state.evolve(circuit).evolve(errors[len(qubits)], qargs=list(qubits))
    computed = CircuitWithGateErrors(net.circuit(0), p).probabilities(INPUTS)[0]
    assert np.allclose(computed, outcomes(state.probabilities()), atol=1e-6)


def test_mean_and_variance():
    net = small_circuit()
    probabilities = CircuitWithGateErrors(net.circuit(0), 0.003).probabilities(INPUTS)[0]
    z = z_sum_of_outcomes(QUBITS)
    mean, variance = CircuitWithGateErrors(net.circuit(0), 0.003).mean_and_variance(INPUTS)
    assert mean[0] == pytest.approx(probabilities @ z, abs=1e-5)
    assert variance[0] == pytest.approx(probabilities @ z ** 2 - (probabilities @ z) ** 2, abs=1e-4)


def test_rbs_pyramid():
    # on the unary states the gates act as an orthogonal matrix
    n, rng = 4, np.random.default_rng(0)
    circuit, matrix = QuantumCircuit(n), np.eye(n)
    for q in [q for end in range(n - 1, 0, -1) for q in range(end)]:  # n (n - 1) / 2 gates
        angle = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(angle), np.sin(angle)
        circuit.unitary([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]], [q, q + 1])
        rotation = np.eye(n)
        rotation[q:q + 2, q:q + 2] = [[c, s], [-s, c]]
        matrix = rotation @ matrix
    vector = rng.normal(size=n)
    vector /= np.linalg.norm(vector)
    amplitudes = np.zeros(2 ** n)
    amplitudes[2 ** np.arange(n)] = vector
    result = Statevector(amplitudes).evolve(circuit).data
    assert np.allclose(result[2 ** np.arange(n)], matrix @ vector)
    assert np.allclose(matrix @ matrix.T, np.eye(n))
    assert np.sum(np.abs(result) ** 2) == pytest.approx(np.sum(np.abs(result[2 ** np.arange(n)]) ** 2))
