"""Diffraction loss after Deygout (IEEE Trans. Antennas Propag. 14, 480, 1966) with up to three edges."""
import math

import numba
import numpy as np

from qno.terrain.itu_p526 import knife_edge
from qno.terrain.setting import EARTH_RADIUS, RECEIVER_HEIGHT, SPACING, WAVELENGTH


@numba.njit(cache=True)
def main_edge(d, h, first, last, start, end, wavelength):
    largest, position, length = -1e9, -1, d[last] - d[first]
    for i in range(first + 1, last):
        d1, d2 = d[i] - d[first], d[last] - d[i]
        clearance = h[i] - (start * d2 + end * d1) / length
        nu = clearance * math.sqrt(0.002 * length / (wavelength * d1 * d2))
        if nu > largest:
            largest, position = nu, i
    return largest, position


@numba.njit(cache=True)
def _along(height, antenna, spacing, receiver, radius, wavelength):
    n = len(height)
    d = np.arange(n) * spacing / 1e3
    loss = np.zeros(n)
    for j in range(3, n):
        h = np.empty(j + 1)  # with earth curvature
        for i in range(j + 1):
            h[i] = height[i] + 500 / radius * d[i] * (d[j] - d[i])
        start, end = height[0] + antenna, height[j] + receiver
        nu, edge = main_edge(d, h, 0, j, start, end, wavelength)
        loss[j] = knife_edge(nu)
        if nu > -0.78:
            if edge > 1:
                loss[j] += knife_edge(main_edge(d, h, 0, edge, start, h[edge], wavelength)[0])
            if edge < j - 1:
                loss[j] += knife_edge(main_edge(d, h, edge, j, h[edge], end, wavelength)[0])
    return loss


def loss_along_path(height, antenna):
    return _along(np.asarray(height, np.float64), float(antenna), SPACING, RECEIVER_HEIGHT, EARTH_RADIUS / 1e3,
                  WAVELENGTH)
