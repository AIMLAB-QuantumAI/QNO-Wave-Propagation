"""QuanONet circuits with gate errors, simulated with the 4^n Pauli coefficients of the state.

A CNOT gate permutes the coefficients up to signs, a rotation mixes X, Y, and Z of its qubit, and an error shrinks the
coefficients that it can change.

After every CNOT gate, one of the 15 two-qubit Pauli errors occurs with probability p.  After every single-qubit
rotation (RY RZ RY counts as one), one of the three Pauli errors occurs with probability p / 10.
"""
import itertools

import numpy as np
import torch

PAULI = (np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]))


def cnot_on_paulis():
    """CNOT P CNOT = sign P' for the two-qubit Pauli operators, control first."""
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    table = {}
    for a, b in itertools.product(range(4), repeat=2):
        image = cnot @ np.kron(PAULI[a], PAULI[b]) @ cnot
        for c, d in itertools.product(range(4), repeat=2):
            overlap = np.trace(image @ np.kron(PAULI[c], PAULI[d])).real / 4
            if abs(overlap) > 0.5:
                table[a, b] = (c, d, round(overlap))
    return table


def noisy_ring(qubits, p):
    """new[i] = factor[i] * old[source[i]] for the ring of CNOT gates with errors."""
    table = cnot_on_paulis()
    size = 4 ** qubits
    digits = np.array(list(itertools.product(range(4), repeat=qubits)))
    place = 4 ** np.arange(qubits - 1, -1, -1)
    source, factor = np.arange(size), np.ones(size)
    for control in range(qubits):
        target = (control + 1) % qubits
        image, sign = digits.copy(), np.ones(size)
        for i, row in enumerate(digits):
            image[i, control], image[i, target], sign[i] = table[row[control], row[target]]
        shrink = np.where((image[:, control] > 0) | (image[:, target] > 0), 1 - 16 / 15 * p, 1.0)
        position = image @ place
        new_source, new_factor = np.empty(size, int), np.empty(size)
        new_source[position], new_factor[position] = source, factor * sign * shrink
        source, factor = new_source, new_factor
    return torch.as_tensor(source), torch.as_tensor(factor)


def rotation_on_paulis(angles):
    """RY(a2) RZ(a1) RY(a0) as a matrix on the coefficients of X, Y, Z."""
    c, s = torch.cos(angles), torch.sin(angles)
    zero, one = torch.zeros_like(c[..., 0]), torch.ones_like(c[..., 0])

    def matrix(rows):
        return torch.stack([torch.stack(row, -1) for row in rows], -2)

    def ry(k):
        return matrix([[c[..., k], zero, s[..., k]], [zero, one, zero], [-s[..., k], zero, c[..., k]]])

    rz = matrix([[c[..., 1], -s[..., 1], zero], [s[..., 1], c[..., 1], zero], [zero, zero, one]])
    return ry(2) @ rz @ ry(0)


class CircuitWithGateErrors:
    def __init__(self, circuit, p, device="cpu"):  # circuit: parameters from QuanONet.circuit(r)
        self.n = n = circuit["branch_angles"].shape[2]
        self.device, self.keep = device, 1 - 4 / 3 * p / 10
        source, factor = noisy_ring(n, p)
        size = 4 ** n
        self.blocks = []  # one per layer, without the encoding
        for part in ("trunk", "branch"):
            rotations = rotation_on_paulis(circuit[part + "_angles"].double()) * self.keep
            for layer in rotations:
                block = torch.eye(size, dtype=torch.float64)
                for ring in layer:
                    for q in range(n):
                        w = block.reshape(size, 4 ** q, 4, -1)
                        block = torch.cat([w[:, :, :1], ring[q] @ w[:, :, 1:]], 2).reshape(size, size)
                    block = block[:, source] * factor
                self.blocks.append(block.float().to(device))
        self.encoding = {part: (circuit[part + "_scale"].to(device), circuit[part + "_offset"].to(device))
                         for part in ("trunk", "branch")}

        def index(*qubits):
            return sum(3 * 4 ** (n - 1 - q) for q in qubits)

        self.z_strings = [index(*(q for q in range(n) if bits[q])) for bits in itertools.product((0, 1), repeat=n)]
        self.one_z = [index(q) for q in range(n)]
        self.two_z = [index(q, r) for q in range(n) for r in range(q)]
        signs = torch.ones(1, 1)
        for _ in range(n):
            signs = torch.kron(signs, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        self.signs = signs.to(device)

    @torch.no_grad()
    def coefficients(self, inputs):
        inputs = torch.as_tensor(inputs, device=self.device)
        links, n, keep = len(inputs), self.n, self.keep
        v = torch.zeros(links, 4 ** n, device=self.device)
        v[:, self.z_strings] = 1.0
        blocks = iter(self.blocks)
        for part, values in (("trunk", inputs[:, 16:]), ("branch", inputs[:, :16])):
            scale, offset = self.encoding[part]
            index = torch.arange(scale.numel(), device=self.device).reshape(scale.shape) % values.shape[1]
            angle = scale * values[:, index] + offset
            cos, sin = torch.cos(angle) * keep, torch.sin(angle) * keep
            for layer in range(len(scale)):
                for q in range(n):  # RX turns Y into Z
                    w = v.view(links, 4 ** q, 4, -1)
                    c, s = cos[:, layer, q, None, None], sin[:, layer, q, None, None]
                    y, z = w[:, :, 2].clone(), w[:, :, 3].clone()
                    w[:, :, 1] *= keep
                    w[:, :, 2] = c * y - s * z
                    w[:, :, 3] = s * y + c * z
                v = v @ next(blocks)
        return v

    def probabilities(self, inputs, batch=1000):
        parts = [(self.coefficients(x)[:, self.z_strings] @ self.signs / 2 ** self.n).clamp_min(0).cpu()
                 for x in torch.as_tensor(inputs).split(batch)]
        p = torch.cat(parts).double().numpy()
        return p / p.sum(1, keepdims=True)

    def mean_and_variance(self, inputs, batch=8192):
        means, variances = [], []
        for x in torch.as_tensor(inputs).split(batch):
            v = self.coefficients(x)
            mean = v[:, self.one_z].sum(1)
            means.append(mean.cpu())
            variances.append((self.n + 2 * v[:, self.two_z].sum(1) - mean ** 2).clamp_min(0).cpu())
        return torch.cat(means).double().numpy(), torch.cat(variances).double().numpy()


def z_sum_of_outcomes(qubits):
    return np.array([qubits - 2 * bin(i).count("1") for i in range(2 ** qubits)], float)
