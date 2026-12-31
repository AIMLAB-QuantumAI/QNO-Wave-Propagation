"""FNO, QFN, CV-QFNO, and PH-QFNO.

FNO       Li et al., ICLR 2021
QFN       Jain et al., Quantum Sci. Technol. 9, 035026 (2024)
CV-QFNO   Marcandelli et al., Entropy 28, 737 (2026)
PH-QFNO   Marcandelli et al., IEEE QCE 2025

Inputs are (batch, samples, inputs), outputs (batch, samples, outputs).  The quantum layers are simulated without noise:
their circuits apply a real orthogonal matrix exp(G - G^T) to every Fourier mode.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def expm_small(a):
    """Matrix exponential, Taylor series of order 8 with scaling and squaring."""
    norm = float(a.detach().abs().sum(-1).amax())
    squarings = max(0, math.ceil(math.log2(max(norm, 1e-12) / 0.35)))
    b = a / 2 ** squarings
    one = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    b2 = b @ b
    b4 = b2 @ b2
    e = one + b + b2 / 2 + b2 @ b / 6 + b4 @ (one / 24 + b / 120 + b2 / 720 + (b2 @ b) / 5040 + b4 / 40320)
    for _ in range(squarings):
        e = e @ e
    return e


def rotations(generators):
    g = generators.reshape(-1, *generators.shape[-2:])
    return expm_small(g - g.transpose(1, 2)).reshape(generators.shape)


def rotate_modes(h, matrices, keep_high_modes):
    """Apply one real matrix per mode to the channels of h (batch, channels, samples)."""
    batch, width, n = h.shape
    modes = len(matrices)
    f = torch.fft.rfft(h)
    low = torch.view_as_real(f[:, :, :modes]).permute(2, 1, 0, 3).reshape(modes, width, 2 * batch)
    low = (matrices @ low).reshape(modes, width, batch, 2).permute(2, 1, 0, 3).contiguous()
    high = f[:, :, modes:] if keep_high_modes else torch.zeros_like(f[:, :, modes:])
    return torch.fft.irfft(torch.cat([torch.view_as_complex(low), high], 2), n=n)


def make_projection(width, outputs):
    return nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, outputs))


class SpectralConv1d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.rand(width, width, modes, dtype=torch.cfloat) / (width * width))

    def forward(self, h):
        n = h.shape[-1]
        f = torch.fft.rfft(h)
        out = torch.zeros(h.shape[0], self.weight.shape[1], n // 2 + 1, dtype=torch.cfloat, device=h.device)
        out[:, :, :self.modes] = torch.einsum("bik,iok->bok", f[:, :, :self.modes], self.weight)
        return torch.fft.irfft(out, n=n)


class FNO1d(nn.Module):
    def __init__(self, modes=128, width=32, layers=4, inputs=4, outputs=1):
        super().__init__()
        self.lift = nn.Linear(inputs, width)
        self.spectral = nn.ModuleList([SpectralConv1d(width, modes) for _ in range(layers)])
        self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.projection = make_projection(width, outputs)

    def forward(self, x):
        h = self.lift(x).permute(0, 2, 1)
        for i, (spectral, pointwise) in enumerate(zip(self.spectral, self.pointwise)):
            h = spectral(h) + pointwise(h)
            if i < len(self.spectral) - 1:
                h = F.gelu(h)
        return self.projection(h.permute(0, 2, 1))

    def count(self):
        return sum(p.numel() * (2 if p.is_complex() else 1) for p in self.parameters())


class OrthogonalSpectralNet(nn.Module):
    """QFN, CV-QFNO, and three variants.

    kind      higher modes   pointwise path
    qfn       kept           no
    cvq       zero           yes
    qfnpw     kept           yes
    cvq0      zero           no
    cvqnone   zero           yes, no circuits
    """

    def __init__(self, kind, modes=128, width=32, layers=4, inputs=4, outputs=1):
        super().__init__()
        self.keep_high_modes = kind.startswith("qfn")
        self.circuits = kind != "cvqnone"
        self.generators = nn.Parameter(0.01 * torch.randn(layers, modes, width, width))
        self.lift = nn.Linear(inputs, width)
        self.pointwise = None
        if kind in ("cvq", "qfnpw", "cvqnone"):
            self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.projection = make_projection(width, outputs)

    def forward(self, x, read=None):  # read(layer, input, matrices, output): output with measurement errors
        h = self.lift(x).permute(0, 2, 1)
        layers = len(self.generators)
        matrices = rotations(self.generators) if self.circuits else None
        for i in range(layers):
            if self.circuits:
                s = rotate_modes(h, matrices[i], self.keep_high_modes)
                if read is not None:
                    s = read(i, h, matrices[i], s)
                h = s if self.pointwise is None else s + self.pointwise[i](h)
            else:
                h = self.pointwise[i](h)
            if i < layers - 1:
                h = F.gelu(h)
        return self.projection(h.permute(0, 2, 1))

    def count(self):
        layers, modes, width, _ = self.generators.shape
        angles = layers * modes * width * (width - 1) // 2 if self.circuits else 0
        return angles + sum(p.numel() for name, p in self.named_parameters() if name != "generators")


class ModifiedQFN(nn.Module):
    """QFN with one change.

    qfnbias   trained offset per channel
    qfnorth   offset and a pointwise path with an orthogonal matrix
    qfnpad    path extended by a quarter of its length with zeros
    qfngain   trained gain per channel and mode
    """

    def __init__(self, kind, modes=128, width=32, layers=4, inputs=4, outputs=1):
        super().__init__()
        self.kind = kind
        self.generators = nn.Parameter(0.01 * torch.randn(layers, modes, width, width))
        self.lift = nn.Linear(inputs, width)
        self.projection = make_projection(width, outputs)
        if kind in ("qfnbias", "qfnorth"):
            self.offset = nn.Parameter(torch.empty(layers, width).uniform_(-width ** -0.5, width ** -0.5))
        if kind == "qfnorth":
            self.register_buffer("start", torch.linalg.qr(torch.randn(layers, width, width))[0])
            self.path_generators = nn.Parameter(torch.zeros(layers, width, width))
        if kind == "qfngain":
            self.gain = nn.Parameter(torch.zeros(layers, modes, width))

    def forward(self, x):
        samples = x.shape[1]
        h = self.lift(x).permute(0, 2, 1)
        matrices = rotations(self.generators)
        if self.kind == "qfnpad":
            h = F.pad(h, (0, samples // 4))
        if self.kind == "qfngain":
            matrices = (1 + self.gain)[..., None] * matrices
        if self.kind == "qfnorth":
            pointwise = self.start @ rotations(self.path_generators)
        layers = len(self.generators)
        for i in range(layers):
            s = rotate_modes(h, matrices[i], keep_high_modes=True)
            if self.kind == "qfnorth":
                s = s + pointwise[i] @ h
            if self.kind in ("qfnbias", "qfnorth"):
                s = s + self.offset[i][:, None]
            h = F.gelu(s) if i < layers - 1 else s
        return self.projection(h[..., :samples].permute(0, 2, 1))

    def count(self):
        layers, modes, width, _ = self.generators.shape
        pairs = width * (width - 1) // 2
        free = {"generators": layers * modes * pairs, "path_generators": layers * pairs}
        return sum(free.get(name, p.numel()) for name, p in self.named_parameters())


class PHQFNO(nn.Module):
    """The first `quantum` channels go through circuits of four channels, the others through a Fourier layer.

    reading: how the measured probabilities return to the array, which the publication leaves open
      probn   probability of every (channel, sample) times the number of pairs
      prob    squared amplitude
      amp     signed amplitude
      none    circuits return zero
    """

    def __init__(self, modes=128, width=32, layers=4, inputs=4, outputs=1, quantum=16, reading="prob"):
        super().__init__()
        self.quantum, self.reading = quantum, reading
        self.generators = nn.Parameter(0.01 * torch.randn(layers, modes, quantum // 4, 4, 4))
        self.lift = nn.Linear(inputs, width)
        self.spectral = None
        if quantum < width:
            self.spectral = nn.ModuleList([SpectralConv1d(width - quantum, modes) for _ in range(layers)])
        self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.projection = make_projection(width, outputs)

    def circuits(self, q, matrices):
        batch, channels, n = q.shape
        modes, groups = matrices.shape[:2]  # (modes, groups, 4, 4)
        f = torch.fft.rfft(q)
        low = torch.view_as_real(f[:, :, :modes]).reshape(batch, groups, 4, modes, 2).permute(3, 1, 2, 0, 4)
        low = (matrices @ low.reshape(modes, groups, 4, 2 * batch)).reshape(modes, groups, 4, batch, 2)
        low = low.permute(3, 1, 2, 0, 4).reshape(batch, channels, modes, 2).contiguous()
        amplitude = torch.fft.irfft(torch.cat([torch.view_as_complex(low), f[:, :, modes:]], 2), n=n)
        if self.reading == "amp":
            return amplitude
        if self.reading == "prob":
            return amplitude ** 2
        mean_square = (q.reshape(batch, groups, 4 * n) ** 2).mean(2).clamp_min(1e-12)
        return amplitude ** 2 / mean_square.repeat_interleave(4, 1)[..., None]

    def forward(self, x, read=None):  # read(layer, input, matrices, output): output with measurement errors
        h = self.lift(x).permute(0, 2, 1)
        layers = len(self.generators)
        matrices = rotations(self.generators)
        for i in range(layers):
            q = h[:, :self.quantum]
            s = torch.zeros_like(q) if self.reading == "none" else self.circuits(q, matrices[i])
            if read is not None:
                s = read(i, q, matrices[i], s)
            if self.spectral is not None:
                s = torch.cat([s, self.spectral[i](h[:, self.quantum:])], 1)
            h = s + self.pointwise[i](h)
            if i < layers - 1:
                h = F.gelu(h)
        return self.projection(h.permute(0, 2, 1))

    def count(self):
        layers, modes, groups = self.generators.shape[:3]
        classical = [p for name, p in self.named_parameters() if name != "generators"]
        return 6 * layers * modes * groups + sum(p.numel() * (2 if p.is_complex() else 1) for p in classical)
