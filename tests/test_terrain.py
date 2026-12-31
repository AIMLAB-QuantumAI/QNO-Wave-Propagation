import numpy as np
import pytest

from qno.terrain import deygout, itu_p526
from qno.terrain.inputs import CLEARANCE_SCALE, SECTIONS, link_inputs, local_mean, path_inputs
from qno.terrain.setting import (BEAM_WAIST, DISTANCE, EARTH_RADIUS, RECEIVER_HEIGHT, RECEIVERS, SPACING, WAVELENGTH,
                                 WAVENUMBER)
from qno.terrain.solver import solve, solve_batch

FAR = slice(20, None)
HILLS = 60 * np.sin(DISTANCE / 900) ** 2 + 25 * np.sin(DISTANCE / 370 + 1)


def test_flat_ground():
    # without refraction: starting beam minus its image below the ground
    x, antenna = DISTANCE[1:], 30.0
    width = 1 + 2j * x / (WAVENUMBER * BEAM_WAIST ** 2)
    beam, image = (np.exp(-((RECEIVER_HEIGHT - z) / BEAM_WAIST) ** 2 / width) for z in (antenna, -antenna))
    exact = 20 * np.log10(np.abs(beam - image))
    computed = solve(np.zeros(RECEIVERS), antenna, refraction=0.0)[1:]
    assert np.abs(computed - exact)[FAR].max() < 0.05


def test_solve_batch():
    heights, antennas = np.stack([HILLS[:300], HILLS[300:600]]), np.array([30.0, 45.0])
    batched = solve_batch(heights, antennas, device="cpu").numpy()
    for height, antenna, power in zip(heights, antennas, batched):
        reference = solve(height, antenna)
        visible = reference[1:] > -60
        assert np.abs(power[1:] - reference[1:])[visible].max() < 0.05


def test_one_wall():
    # Deygout: one knife edge, P.526: the same edge and its extra term
    height, wall, end = np.zeros(601), 300, 600
    height[wall] = 80.0
    d1, d2 = wall * SPACING, (end - wall) * SPACING
    above = 80 + d1 * d2 / (2 * EARTH_RADIUS) - (30 * d2 + RECEIVER_HEIGHT * d1) / (d1 + d2)
    nu = above * np.sqrt(2 * (d1 + d2) / (WAVELENGTH * d1 * d2))
    edge = 6.9 + 20 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)
    assert deygout.loss_along_path(height, 30.0)[end] == pytest.approx(edge, abs=1e-6)
    length = (d1 + d2) / 1e3
    extended = edge + (1 - np.exp(-edge / 6)) * (10 + 0.02 * length)
    assert itu_p526.loss_along_path(height, 30.0)[end] == pytest.approx(extended, abs=1.0)


def test_knife_edge():
    assert itu_p526.knife_edge(0.0) == pytest.approx(6.0, abs=0.05)  # half of the field
    assert itu_p526.knife_edge(-1.0) == 0


def test_local_mean():
    power = np.tile([[0.0, 0.0, 0.0, 0.0, 10.0]], (1, 4))
    assert local_mean(power)[0, 10] == pytest.approx(10 * np.log10((4 + 10) / 5), abs=1e-5)
    assert local_mean(np.full((1, 30), -80.0)).max() == -50  # clipped at the power floor


def test_link_inputs():
    receiver, antenna = 480, 35.0
    x = link_inputs(HILLS, antenna, [receiver])[0]
    d1 = np.arange(1, receiver) * SPACING
    d2 = receiver * SPACING - d1
    sight = ((HILLS[0] + antenna) * d2 + (HILLS[receiver] + RECEIVER_HEIGHT) * d1) / (d1 + d2)
    above = HILLS[1:receiver] + d1 * d2 / (2 * EARTH_RADIUS) - sight
    nu = above * np.sqrt(2 * (d1 + d2) / (WAVELENGTH * d1 * d2))
    section = np.arange(1, receiver) * SECTIONS // receiver
    largest = [np.clip(nu[section == k].max(), -3, 12) for k in range(SECTIONS)]
    assert np.allclose(CLEARANCE_SCALE * x[:SECTIONS], largest, atol=1e-5)
    assert x[SECTIONS + 1] == 0


def test_path_inputs():
    x = path_inputs(np.zeros((1, RECEIVERS), np.float32), np.array([20.0], np.float32))[0]
    assert x.shape == (RECEIVERS, 4)
    assert x[0, 0] == pytest.approx(-20 / 60)
    assert (x[0, 2], x[-1, 2], x[0, 3]) == (-1, 1, -1)
