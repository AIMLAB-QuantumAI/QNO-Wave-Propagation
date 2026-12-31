"""Split-step solver of the parabolic equation over terrain.

The height zeta is measured from the ground, so the terrain h(x) enters only as a phase (shift map of Beilis and
Tappert, J. Acoust. Soc. Am. 66, 811, 1979; Donohue and Kuttler, IEEE Trans. Antennas Propag. 48, 260, 2000):

    d psi / dx = i / (2 k) d^2 psi / d zeta^2 + i k (g zeta - zeta h''(x)) psi,     psi = 0 at zeta = 0

k is the wavenumber and g the gradient of the modified refractive index.  The first term is applied with a sine
transform, the second one as a phase.  The upper 30 % of the heights absorb the field.  Accurate for slopes up to 10 to
15 degrees.
"""
import math

import numpy as np
import scipy.fft

from qno.terrain.setting import BEAM_WAIST, RECEIVER_HEIGHT, REFRACTION, SPACING, WAVENUMBER


def solve(height, antenna, spacing=SPACING, dz=0.25, levels=4096, absorber=0.3, refraction=REFRACTION):
    """Received power (dB relative to free space) along one path, on `levels` heights with spacing dz."""
    height = np.asarray(height, float)
    slope = np.diff(height) / spacing
    change = np.diff(slope, append=slope[-1])
    top = levels * dz

    zeta = np.arange(1, levels) * dz  # zero on the ground and at the top
    beam = np.exp(-((zeta - antenna) / BEAM_WAIST) ** 2) - np.exp(-((zeta + antenna) / BEAM_WAIST) ** 2)
    psi = beam * np.exp(-1j * WAVENUMBER * slope[0] * zeta)

    kz = math.pi * np.arange(1, levels) / top
    free_step = np.exp(-1j * kz ** 2 * spacing / (2 * WAVENUMBER))
    depth = np.clip((zeta - (1 - absorber) * top) / (absorber * top), 0, 1)
    window = (0.5 * (1 + np.cos(math.pi * depth))) ** (spacing / 300.0)
    air_step = np.exp(1j * WAVENUMBER * spacing * refraction * zeta) * window

    at_receiver = int(round(RECEIVER_HEIGHT / dz)) - 1
    power = np.zeros(len(height))
    for j in range(len(height) - 1):
        spectrum = scipy.fft.dst(psi, type=1) * free_step
        psi = scipy.fft.idst(spectrum, type=1) * air_step
        x = (j + 1) * spacing
        free_space = (1 + (2 * x / (WAVENUMBER * BEAM_WAIST ** 2)) ** 2) ** -0.5
        power[j + 1] = 10 * np.log10(max(np.abs(psi[at_receiver]) ** 2 / free_space, 1e-30))
        if change[j] != 0.0:
            psi = psi * np.exp(-1j * WAVENUMBER * change[j] * zeta)
    return power


def solve_batch(height, antenna, skip=1, dz=0.25, levels=4096, absorber=0.3, device="cuda"):
    """The same for many paths at once in single precision, one step per `skip` points.  For run times."""
    import torch

    step = SPACING * skip
    top = levels * dz
    exact = dict(device=device, dtype=torch.float64)
    height = torch.as_tensor(np.asarray(height[:, ::skip], float), **exact)
    antenna = torch.as_tensor(np.asarray(antenna, float), device=device)[:, None]
    slope = torch.diff(height) / step
    change = torch.diff(slope, append=slope[:, -1:])

    zeta = torch.arange(levels, **exact) * dz
    beam = torch.exp(-((zeta - antenna) / BEAM_WAIST) ** 2) - torch.exp(-((zeta + antenna) / BEAM_WAIST) ** 2)
    phase = torch.polar(torch.ones_like(beam), -WAVENUMBER * slope[:, :1] * zeta)
    psi = (beam * phase).to(torch.complex64)

    kz = 2 * math.pi * torch.fft.fftfreq(2 * levels, d=dz, **exact)
    free_step = torch.exp(-1j * kz ** 2 * step / (2 * WAVENUMBER)).to(torch.complex64)
    depth = ((zeta - (1 - absorber) * top) / (absorber * top)).clamp(0, 1)
    window = (0.5 * (1 + torch.cos(math.pi * depth))) ** (step / 300.0)
    air_step = (torch.exp(1j * WAVENUMBER * step * REFRACTION * zeta) * window).to(torch.complex64)

    at_receiver = int(round(RECEIVER_HEIGHT / dz))
    power = torch.zeros(height.shape, device=device)
    one = torch.ones((), device=device, dtype=torch.float32)
    for j in range(height.shape[1] - 1):
        odd = torch.zeros(len(height), 2 * levels, device=device, dtype=torch.complex64)
        odd[:, :levels] = psi  # sine transform by odd extension
        odd[:, levels + 1:] = -torch.flip(psi[:, 1:], [-1])
        psi = torch.fft.ifft(torch.fft.fft(odd) * free_step)[:, :levels] * air_step
        x = (j + 1) * step
        free_space = (1 + (2 * x / (WAVENUMBER * BEAM_WAIST ** 2)) ** 2) ** -0.5
        intensity = psi[:, at_receiver].abs() ** 2 / free_space
        power[:, j + 1] = 10 * torch.log10(intensity.clamp_min(1e-30))
        turn = -(change[:, j:j + 1] * (WAVENUMBER * zeta)) % (2 * math.pi)
        psi = psi * torch.polar(one, turn.float())
    return power
