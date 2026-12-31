"""QuanONet (Wang et al., ICML 2025) and TF-QuanONet (Wang et al., Nat. Mach. Intell. 8, 1371, 2026).

The trunk layers load the output point, then the branch layers load the input function.  The output is the sum of Z over
all qubits plus a bias.  One layer is

    RX(scale * value + offset) on every qubit, then twice [RY RZ RY on every qubit, ring of CNOT gates].

The values go to the qubits in turn and start again after the last one.  TF-QuanONet trains scales and offsets, QuanONet
has one fixed scale.

The simulation is exact.  Several circuits (seeds) run in one batch, first dimension of every array.  The state is
stored in the X basis, where RX is diagonal, as a real vector: real parts, then imaginary parts.
"""
import math

import torch
import torch.nn as nn


def rotation_blocks(angles):
    """Real and imaginary part of RY(a2) RZ(a1) RY(a0) for angles (..., 3)."""
    c0, s0 = torch.cos(angles[..., 0] / 2), torch.sin(angles[..., 0] / 2)
    c1, s1 = torch.cos(angles[..., 1] / 2), torch.sin(angles[..., 1] / 2)
    c2, s2 = torch.cos(angles[..., 2] / 2), torch.sin(angles[..., 2] / 2)
    real = [(c2 * c0 - s2 * s0) * c1, -(c2 * s0 + s2 * c0) * c1, (s2 * c0 + c2 * s0) * c1, (c2 * c0 - s2 * s0) * c1]
    imag = [-(c2 * c0 + s2 * s0) * s1, (c2 * s0 - s2 * c0) * s1, (c2 * s0 - s2 * c0) * s1, (c2 * c0 + s2 * s0) * s1]
    return tuple(torch.stack([torch.stack(m[:2], -1), torch.stack(m[2:], -1)], -2) for m in (real, imag))


def kron(a, b):
    product = torch.einsum("...ab,...cd->...acbd", a, b)
    return product.reshape(*product.shape[:-4], a.shape[-2] * b.shape[-2], a.shape[-1] * b.shape[-1])


def kron_all(real, imag):
    """Kronecker product over the qubits, the first one is the most significant."""
    re, im = real[..., 0, :, :], imag[..., 0, :, :]
    for q in range(1, real.shape[-3]):
        c, d = real[..., q, :, :], imag[..., q, :, :]
        re, im = kron(re, c) - kron(im, d), kron(re, d) + kron(im, c)
    return re, im


def ring_of_cnots(qubits):
    """p with (E v)[i] = v[p[i]] for E = CNOT(n-1 -> 0) ... CNOT(1 -> 2) CNOT(0 -> 1)."""
    index = torch.arange(2 ** qubits)
    source = index.clone()
    for q in range(qubits):
        control, target = qubits - 1 - q, qubits - 1 - (q + 1) % qubits
        flipped = torch.where((index >> control) & 1 == 1, index ^ (1 << target), index)
        source = source[flipped]
    return source


class QuanONet(nn.Module):
    def __init__(self, branch_inputs, trunk_inputs, branch_layers, trunk_layers, qubits=5, seeds=(0,), scale=1.0,
                 trained_scales=True):
        super().__init__()
        self.qubits, self.branch_layers, self.trunk_layers = qubits, branch_layers, trunk_layers
        # scale: start value of the encoding, one number or one per circuit
        scales = list(scale) if isinstance(scale, (list, tuple)) else [scale] * len(seeds)
        branch, trunk = [], []
        for seed in seeds:
            torch.manual_seed(seed)
            branch.append(2 * math.pi * torch.rand(branch_layers, 2, qubits, 3))
            trunk.append(2 * math.pi * torch.rand(trunk_layers, 2, qubits, 3))
        self.branch_angles, self.trunk_angles = nn.Parameter(torch.stack(branch)), nn.Parameter(torch.stack(trunk))
        self.bias = nn.Parameter(torch.zeros(len(seeds), 1))
        for part, layers in (("branch", branch_layers), ("trunk", trunk_layers)):
            start = {"scale": torch.stack([torch.full((layers, qubits), float(s)) for s in scales]),
                     "offset": torch.zeros(len(seeds), layers, qubits)}
            for name, value in start.items():
                if trained_scales:
                    setattr(self, f"{part}_{name}", nn.Parameter(value))
                else:
                    self.register_buffer(f"{part}_{name}", value)

        self.register_buffer("branch_index", torch.arange(branch_layers * qubits).reshape(-1, qubits) % branch_inputs)
        self.register_buffer("trunk_index", torch.arange(trunk_layers * qubits).reshape(-1, qubits) % trunk_inputs)
        self.register_buffer("ring", ring_of_cnots(qubits))
        bits = (torch.arange(2 ** qubits)[:, None] >> torch.arange(qubits - 1, -1, -1)[None]) & 1
        self.register_buffer("signs", (1 - 2 * bits).float())  # (outcomes, qubits)
        self.register_buffer("z_sum", (1 - 2 * bits).sum(1).float())
        hadamard = torch.ones(1, 1)
        for _ in range(qubits):
            hadamard = torch.kron(hadamard, torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2))
        self.register_buffer("hadamard", hadamard)

    def trained_blocks(self, angles):
        """Everything after the encoding of a layer as one real matrix that acts on row vectors."""
        re, im = kron_all(*rotation_blocks(angles))
        n = 2 ** self.qubits
        r, i = torch.eye(n, device=re.device), torch.zeros(n, n, device=re.device)
        for k in range(angles.shape[2]):
            r, i = ((re[:, :, k] @ r - im[:, :, k] @ i)[..., self.ring, :],
                    (re[:, :, k] @ i + im[:, :, k] @ r)[..., self.ring, :])
        r = (self.hadamard @ r @ self.hadamard).transpose(-1, -2)
        i = (self.hadamard @ i @ self.hadamard).transpose(-1, -2)
        return torch.cat([torch.cat([r, i], -1), torch.cat([-i, r], -1)], -2)

    def encoding_phases(self, values, index, scale, offset):
        return -0.5 * ((scale[:, None] * values[:, :, index] + offset[:, None]) @ self.signs.T)

    def probabilities(self, x, y):
        """(circuits, batch, 2^qubits) for x and y of shape (circuits, batch, inputs)."""
        n = 2 ** self.qubits
        circuits, batch = x.shape[:2]
        phases = torch.cat([self.encoding_phases(y, self.trunk_index, self.trunk_scale, self.trunk_offset),
                            self.encoding_phases(x, self.branch_index, self.branch_scale, self.branch_offset)], 2)
        cos, sin = torch.cos(phases).repeat(1, 1, 1, 2), torch.sin(phases).repeat(1, 1, 1, 2)
        sin = torch.cat([-sin[..., :n], sin[..., n:]], -1)
        blocks = torch.cat([self.trained_blocks(self.trunk_angles), self.trained_blocks(self.branch_angles)], 1)
        start = torch.full((circuits, batch, n), 2 ** (-self.qubits / 2), device=x.device)
        state = torch.cat([start, torch.zeros_like(start)], -1)
        for c, s, block in zip(cos.unbind(2), sin.unbind(2), blocks.unbind(1)):
            state = (state * c + torch.roll(state, n, -1) * s) @ block
        return (state[..., :n] @ self.hadamard) ** 2 + (state[..., n:] @ self.hadamard) ** 2

    def forward(self, x, y):
        return self.probabilities(x, y) @ self.z_sum + self.bias

    def mean_and_variance(self, x, y):
        """Mean and variance of the sum of Z in a single run."""
        p = self.probabilities(x, y)
        mean = p @ self.z_sum
        return mean, (p @ self.z_sum ** 2 - mean ** 2).clamp_min(0)

    def circuit(self, r):
        names = [f"{part}_{kind}" for part in ("branch", "trunk") for kind in ("angles", "scale", "offset")]
        return {name: getattr(self, name)[r].detach().cpu() for name in names + ["bias"]}

    def set_circuits(self, states):
        with torch.no_grad():
            for name in states[0]:
                getattr(self, name).copy_(torch.stack([state[name] for state in states]))

    def count(self):
        return sum(p[0].numel() for p in self.parameters())
