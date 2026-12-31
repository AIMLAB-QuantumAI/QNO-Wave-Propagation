import math

import numba
import numpy as np

from qno.terrain.setting import DISTANCE, EARTH_RADIUS, POWER_FLOOR, RECEIVER_HEIGHT, SPACING, WAVELENGTH

SECTIONS = 16  # of a link
LINK_INPUTS = SECTIONS + 4
CLEARANCE_SCALE = 4


def local_mean(power, window=5):
    """Mean over five receivers (75 m) in dB, clipped at the power floor.  This is the training target."""
    linear = 10 ** (power.astype(np.float64) / 10)
    total = np.cumsum(np.pad(linear, ((0, 0), (window // 2 + 1, window // 2)), mode="edge"), axis=1)
    mean = (total[:, window:] - total[:, :-window]) / window
    with np.errstate(divide="ignore"):
        return np.maximum(10 * np.log10(mean), POWER_FLOOR).astype(np.float32)


def path_inputs(height, antenna, distance=DISTANCE):
    """(paths, receivers, 4): ground height below the antenna, viewing angle, distance, antenna height."""
    x = distance.astype(np.float32)
    below = height - (height[:, :1] + antenna[:, None]) - (x ** 2 / (2 * EARTH_RADIUS))[None]
    slope = np.zeros_like(below)
    slope[:, 1:] = below[:, 1:] / x[1:]
    slope[:, 0] = slope[:, 1]
    angle = np.clip(np.degrees(np.arctan(slope)), -4, 4)
    position = np.broadcast_to(x / x[-1] * 2 - 1, below.shape)
    top = np.broadcast_to((antenna[:, None] - 35) / 15, below.shape)
    return np.stack([below / 60.0, angle, position, top], -1).astype(np.float32)


@numba.njit(cache=True)
def _link_values(height, antenna, receivers, spacing, receiver_height, radius, wavelength, sections):
    n, window = len(height), int(round(60.0 / spacing))
    values = np.zeros((len(receivers), sections + 4))
    for r in range(len(receivers)):
        j = receivers[r]
        length = j * spacing
        start, end = height[0] + antenna, height[j] + receiver_height
        clearance = np.full(sections, -3.0)
        for i in range(1, j):
            d1, d2 = i * spacing, (j - i) * spacing
            above = height[i] + d1 * d2 / (2 * radius) - (start * d2 + end * d1) / length
            nu = above * math.sqrt(2 * length / (wavelength * d1 * d2))
            k = min(int(i * sections / j), sections - 1)
            clearance[k] = max(clearance[k], min(nu, 12.0))
        first, last = max(j - window, 0), min(j + window, n - 1)
        values[r, :sections] = clearance
        values[r, sections] = math.log10(length)
        values[r, sections + 1] = antenna
        values[r, sections + 2] = end - start
        values[r, sections + 3] = (height[last] - height[first]) / ((last - first) * spacing)
    return values


def link_inputs(height, antenna, receivers, spacing=SPACING):
    """(links, 20): largest diffraction parameter in 16 sections of the link, then log distance, antenna height,
    height difference of the terminals, and slope of the ground at the receiver.
    """
    x = _link_values(np.asarray(height, np.float64), float(antenna), np.asarray(receivers), spacing, RECEIVER_HEIGHT,
                     EARTH_RADIUS, WAVELENGTH, SECTIONS)
    x[:, :SECTIONS] /= CLEARANCE_SCALE
    x[:, SECTIONS] = (x[:, SECTIONS] - 3.7) / 0.4
    x[:, SECTIONS + 1] = (x[:, SECTIONS + 1] - 35) / 15
    x[:, SECTIONS + 2] = np.clip(x[:, SECTIONS + 2] / 60, -3, 3)
    x[:, SECTIONS + 3] = np.clip(x[:, SECTIONS + 3] / 0.05, -3, 3)
    return x.astype(np.float32)
