"""Fully connected networks, DeepONet (Lu et al., Nat. Mach. Intell. 3, 218, 2021), and quantum DeepONet (Xiao et al.,
Quantum 9, 1761, 2025).

The hidden layers of quantum DeepONet are circuits: load a unit vector in the unary encoding, apply an orthogonal matrix
with a pyramid of RBS gates, read the output.  Bias and activation are classical.  As in the publication, the matrices
are trained directly.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseNet(nn.Module):
    def __init__(self, inputs, width, outputs):
        super().__init__()
        self.first, self.second = nn.Linear(inputs, width), nn.Linear(width, width)
        self.out = nn.Linear(width, outputs)

    def forward(self, x):
        return self.out(F.silu(self.second(F.silu(self.first(x)))))

    def count(self):
        return sum(p.numel() for p in self.parameters())


class ResidualNet(DenseNet):
    def forward(self, x):
        h = F.silu(self.first(x))
        return self.out(F.silu(self.second(h)) + h)


class OrthogonalLayer(nn.Module):
    """W v + b, where W has orthonormal rows or columns and stands for a pyramid of RBS gates.

    W is the orthogonal factor in the QR decomposition of the trained matrix `free`.
    """

    def __init__(self, inputs, outputs):
        super().__init__()
        n, m = max(inputs, outputs), min(inputs, outputs)
        free = torch.empty(n, m)
        nn.init.orthogonal_(free)
        self.free = nn.Parameter(free)
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.wide = outputs > inputs
        self.qubits, self.angles = n, m * (2 * n - m - 1) // 2

    def rotate(self, v):
        q, r = torch.linalg.qr(self.free)
        q = q * torch.sign(torch.diagonal(r))[None, :]
        return v @ q.T if self.wide else v @ q


class OrthogonalNet(nn.Module):
    def __init__(self, inputs, width, outputs):
        super().__init__()
        self.first, self.second = OrthogonalLayer(inputs + 1, width), OrthogonalLayer(width, width)
        self.out = nn.Linear(width, outputs)

    @staticmethod
    def load(x):
        """Unit vector from x in [-1, 1]^n, with one extra entry for the rest of the norm."""
        n = x.shape[-1]
        rest = (1 - (x * x).sum(-1, keepdim=True) / n).clamp_min(0).sqrt()
        return torch.cat([x / math.sqrt(n), rest], dim=-1)

    def forward(self, x, read=None):  # read: measured estimate of a circuit output
        g = self.first.rotate(self.load(x))
        g = g if read is None else read(g)
        h = F.silu(g + self.first.bias)
        v = h / torch.linalg.vector_norm(h, dim=-1, keepdim=True).clamp_min(1e-12)
        g = self.second.rotate(v)
        g = g if read is None else read(g)
        return self.out(F.silu(g + self.second.bias) + v)

    def count(self):
        circuits = sum(layer.angles + layer.bias.numel() for layer in (self.first, self.second))
        return circuits + sum(p.numel() for p in self.out.parameters())


def tomography(g, runs, rng):
    """Estimate of the unit vectors g (batch, n) with their signs from a number of runs.

    The output interferes with a uniform vector.  Outcome (a, j) has probability (g_j + (-1)^a / sqrt(n))^2 / 4.
    """
    exact = g.detach().cpu().double().numpy()
    n = exact.shape[1]
    reference = 1.0 / math.sqrt(n)
    p = np.concatenate([(exact + reference) ** 2, (exact - reference) ** 2], axis=1) / 4
    frequency = rng.multinomial(runs, p / p.sum(1, keepdims=True)) / runs
    plus, minus = frequency[:, :n], frequency[:, n:]
    magnitude = 2 * np.sqrt(np.maximum(plus, minus)) - reference
    return torch.as_tensor(np.where(plus >= minus, magnitude, -magnitude), dtype=g.dtype, device=g.device)


def position_features(samples, modes):
    position = torch.arange(samples, dtype=torch.float32) / samples
    k = torch.arange(1, modes, dtype=torch.float32)
    angle = 2 * math.pi * position[:, None] * k[None, :]
    return torch.cat([position[:, None], torch.cos(angle), torch.sin(angle)], dim=1)


class LinkDeepONet(nn.Module):
    def __init__(self, branch_inputs, trunk_inputs, width):
        super().__init__()
        self.branch = DenseNet(branch_inputs, width, width)
        self.trunk = DenseNet(trunk_inputs, width, width)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, y):
        return (self.branch(x) * self.trunk(y)).sum(1) + self.bias

    def count(self):
        return self.branch.count() + self.trunk.count() + 1


class LinkQuantumDeepONet(nn.Module):
    def __init__(self, branch_inputs, trunk_inputs, width):
        super().__init__()
        self.branch = OrthogonalNet(branch_inputs, width, width)
        self.trunk = OrthogonalNet(trunk_inputs, width, width)
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("receiver_scale", torch.tensor([1 / 3.1, 1.0, 1 / 3, 1 / 3]))

    def forward(self, x, y, read=None):
        x = ((4 * x - 4.5) / 7.5).clamp(-1, 1)  # -3 ... 12 to [-1, 1]
        y = (y * self.receiver_scale).clamp(-1, 1)
        return (self.branch(x, read) * self.trunk(y, read)).sum(1) + self.bias

    def count(self):
        return self.branch.count() + self.trunk.count() + 1


class PathQuantumDeepONet(nn.Module):
    def __init__(self, modes=128, width=96, samples=1024):
        super().__init__()
        self.register_buffer("features", position_features(samples, modes), persistent=False)
        self.branch = OrthogonalNet(2 * samples + 1, width, width)
        self.trunk = OrthogonalNet(2 * modes - 1, width, width)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        u = torch.cat([(x[..., 0] / 12).clamp(-1, 1), x[..., 1] / 4, x[:, :1, 3]], 1)
        return (self.branch(u) @ self.trunk(self.features).T + self.bias)[..., None]

    def count(self):
        return self.branch.count() + self.trunk.count() + 1
