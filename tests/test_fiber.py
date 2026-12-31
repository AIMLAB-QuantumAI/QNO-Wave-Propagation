import numpy as np
import pytest
import torch

from qno.fiber.link import BETA2, LENGTH, N, OMEGA, disperse, error_db, few_steps, random_windows, split_step
from qno.models.spectral import rotate_modes

WINDOWS = random_windows(3, np.random.default_rng(0))


def test_dispersion_as_qfn_layer():
    # real and imaginary part of the field are two channels
    phase = torch.as_tensor(BETA2 * OMEGA[:N // 2 + 1] ** 2 * LENGTH / 2)
    matrices = torch.stack([torch.stack([torch.cos(phase), -torch.sin(phase)], -1),
                            torch.stack([torch.sin(phase), torch.cos(phase)], -1)], -2)
    channels = torch.as_tensor(np.stack([WINDOWS.real, WINDOWS.imag], 1))
    rotated = rotate_modes(channels, matrices, keep_high_modes=True).numpy()
    assert np.allclose(rotated[:, 0] + 1j * rotated[:, 1], disperse(WINDOWS, np.full(3, 1e-3)))


def test_split_step_at_low_power():
    # only the dispersion remains
    received = split_step(WINDOWS, np.full(3, 1e-12), step=1.0)
    assert np.allclose(received, disperse(WINDOWS, np.full(3, 1e-12)), atol=1e-7)


def test_few_steps():
    power = np.full(3, 10 ** 0.6 * 1e-3)  # 6 dBm
    reference = split_step(WINDOWS, power, step=0.1)
    errors = [error_db(few_steps(torch.as_tensor(WINDOWS), torch.as_tensor(power), steps).numpy(), reference)
              for steps in (4, 8, 16)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < -30


def test_unit_power():
    assert np.mean(np.abs(WINDOWS) ** 2, 1) == pytest.approx(1)
