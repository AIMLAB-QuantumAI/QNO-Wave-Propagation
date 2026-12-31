"""80 km of standard single-mode fiber: signal, reference solver, and power in the neighboring channels.

    dA/dz = -(alpha/2) A - i (beta2/2) d^2A/dt^2 + i gamma |A|^2 A

Time in ps, distance in km, power in W.  With the sign convention of numpy.fft, the linear part multiplies mode k by
exp((i beta2 w_k^2 / 2 - alpha / 2) dz).  The models map A(0) / sqrt(P) to A(L) / sqrt(P exp(-alpha L)).
"""
import math

import numpy as np
import torch

BETA2 = -21.7                             # ps^2/km
GAMMA = 1.3                               # 1/(W km)
LOSS = 0.2 / (10.0 * math.log10(math.e))  # 0.2 dB/km
LENGTH = 80.0                             # km

SYMBOL_RATE = 32e9                    # baud, QPSK
SYMBOLS, SAMPLES_PER_SYMBOL = 128, 8  # per window
N = SYMBOLS * SAMPLES_PER_SYMBOL      # 1024 samples
TIME_STEP = 1e12 / (SYMBOL_RATE * SAMPLES_PER_SYMBOL)
ROLL_OFF = 0.1
OMEGA = 2.0 * np.pi * np.fft.fftfreq(N, d=TIME_STEP)  # rad/ps
FREQUENCY = np.fft.fftfreq(N, d=TIME_STEP * 1e-12)    # Hz
SLOT_EDGES = 18.75, 56.25                             # GHz from the carrier, on both sides


def pulse_shape():
    """Root-raised cosine in the frequency domain."""
    f = np.abs(FREQUENCY)
    flat, end = (1 - ROLL_OFF) * SYMBOL_RATE / 2, (1 + ROLL_OFF) * SYMBOL_RATE / 2
    h = np.zeros_like(f)
    h[f <= flat] = 1.0
    edge = (f > flat) & (f <= end)
    h[edge] = np.sqrt(0.5 * (1 + np.cos(np.pi / (ROLL_OFF * SYMBOL_RATE) * (f[edge] - flat))))
    return h


def random_windows(number, rng):
    bits = rng.integers(0, 2, size=(number, SYMBOLS, 2))
    symbols = ((2 * bits[..., 0] - 1) + 1j * (2 * bits[..., 1] - 1)) / np.sqrt(2)
    impulses = np.zeros((number, N), dtype=np.complex128)
    impulses[:, ::SAMPLES_PER_SYMBOL] = symbols
    field = np.fft.ifft(np.fft.fft(impulses, axis=1) * pulse_shape(), axis=1)
    return field / np.sqrt(np.mean(np.abs(field) ** 2, axis=1, keepdims=True))


def disperse(field, power):
    """Dispersion only, launch power in W."""
    launched = np.asarray(field) * np.sqrt(np.asarray(power))[:, None]
    received = np.fft.ifft(np.fft.fft(launched, axis=1) * np.exp((1j * BETA2 / 2 * OMEGA ** 2) * LENGTH), axis=1)
    return received / np.sqrt(power)[:, None]


def split_step(field, power, step=0.05, device="cpu"):
    """Symmetric split steps in double precision, the reference."""
    a = torch.as_tensor(field, dtype=torch.complex128, device=device)
    a = a * torch.sqrt(torch.as_tensor(power, dtype=torch.float64, device=device))[:, None]
    omega = torch.as_tensor(OMEGA, dtype=torch.float64, device=device)
    steps = int(round(LENGTH / step))
    step = LENGTH / steps
    half = torch.exp((1j * BETA2 / 2 * omega ** 2 - LOSS / 2) * step / 2)
    for _ in range(steps):
        a = torch.fft.ifft(torch.fft.fft(a) * half)
        a = a * torch.exp(1j * GAMMA * (a.abs() ** 2) * step)
        a = torch.fft.ifft(torch.fft.fft(a) * half)
    return a.cpu().numpy() / np.sqrt(power * np.exp(-LOSS * LENGTH))[:, None]


def few_steps(field, power, steps):
    omega = torch.as_tensor(OMEGA, device=field.device)
    step = LENGTH / steps
    effective = (2.0 / LOSS) * math.sinh(LOSS * step / 2)  # with the loss inside the step
    half = torch.exp(1j * BETA2 / 2 * omega ** 2 * step / 2).to(field.dtype)
    full = torch.exp(1j * BETA2 / 2 * omega ** 2 * step).to(field.dtype)
    u = torch.fft.ifft(torch.fft.fft(field) * half)
    for k in range(steps):
        strength = GAMMA * power[:, None] * math.exp(-LOSS * (k + 0.5) * step) * effective
        u = u * torch.exp(1j * strength * u.abs() ** 2)
        u = torch.fft.ifft(torch.fft.fft(u) * (full if k < steps - 1 else half))
    return u


def neighbor_share(field):
    spectrum = np.abs(np.fft.fft(field, axis=1)) ** 2
    spectrum /= spectrum.sum(axis=1, keepdims=True)
    f = FREQUENCY / 1e9
    low, high = SLOT_EDGES
    return spectrum[:, (f >= -high) & (f < -low)].sum(1) + spectrum[:, (f >= low) & (f < high)].sum(1)


def share_below(field, limit):
    """Part of the power in the neighboring slots that lies below `limit` (GHz from the carrier)."""
    spectrum = np.abs(np.fft.fft(field, axis=1)) ** 2
    f = np.abs(FREQUENCY) / 1e9
    slots = (f >= SLOT_EDGES[0]) & (f < SLOT_EDGES[1])
    return float(spectrum[:, slots & (f < limit)].sum() / spectrum[:, slots].sum())


def error_db(prediction, truth):
    return float(10.0 * np.log10(np.sum(np.abs(prediction - truth) ** 2) / np.sum(np.abs(truth) ** 2)))
