"""Diffraction loss after ITU-R P.526-16, Section 4.5.2 (delta-Bullington), for land and horizontal polarization.

Distances and the effective earth radius in km, heights in m, frequency in GHz.
"""
import math

import numba
import numpy as np

from qno.terrain.setting import EARTH_RADIUS, RECEIVER_HEIGHT, SPACING, WAVELENGTH

PERMITTIVITY, CONDUCTIVITY = 22.0, 0.003  # land


@numba.njit(cache=True)
def knife_edge(nu):
    if nu <= -0.78:
        return 0.0
    return 6.9 + 20 * math.log10(math.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)


@numba.njit(cache=True)
def bullington(d, h, start, end, radius, wavelength):
    length, curvature = d[-1], 1 / radius
    steepest_start, steepest_end, largest_nu = -1e9, -1e9, -1e9
    direct_slope = (end - start) / length
    for i in range(1, len(d) - 1):
        d1, d2 = d[i], length - d[i]
        ground = h[i] + 500 * curvature * d1 * d2
        steepest_start = max(steepest_start, (ground - start) / d1)
        steepest_end = max(steepest_end, (ground - end) / d2)
        clearance = ground - (start * d2 + end * d1) / length
        largest_nu = max(largest_nu, clearance * math.sqrt(0.002 * length / (wavelength * d1 * d2)))
    if steepest_start < direct_slope:  # line of sight
        edge = knife_edge(largest_nu)
    else:
        d1 = (end - start + steepest_end * length) / (steepest_start + steepest_end)
        d2 = length - d1
        clearance = start + steepest_start * d1 - (start * d2 + end * d1) / length
        edge = knife_edge(clearance * math.sqrt(0.002 * length / (wavelength * d1 * d2)))
    return edge + (1 - math.exp(-edge / 6)) * (10 + 0.02 * length)


@numba.njit(cache=True)
def residue_series(length, start, end, radius, frequency):
    """First term of the residue series over a smooth earth, start and end are heights above it."""
    ground = (PERMITTIVITY - 1) ** 2 + (18 * CONDUCTIVITY / frequency) ** 2
    k = 0.036 * (radius * frequency) ** (-1 / 3) * ground ** -0.25
    beta = (1 + 1.6 * k ** 2 + 0.67 * k ** 4) / (1 + 4.5 * k ** 2 + 1.53 * k ** 4)
    x = 21.88 * beta * (frequency / radius ** 2) ** (1 / 3) * length
    if x >= 1.6:
        field = 11 + 10 * math.log10(x) - 17.6 * x
    else:
        field = -20 * math.log10(x) - 5.6488 * x ** 1.425
    for height in (start, end):
        b = beta * 0.9575 * beta * (frequency ** 2 / radius) ** (1 / 3) * height
        if b > 2:
            gain = 17.6 * math.sqrt(b - 1.1) - 5 * math.log10(b - 1.1) - 8
        else:
            gain = 20 * math.log10(max(b + 0.1 * b ** 3, 1e-9))
        field += max(gain, 2 + 20 * math.log10(k))
    return -field


@numba.njit(cache=True)
def spherical_earth(length, start, end, radius, wavelength, frequency):
    horizon = math.sqrt(2 * radius) * (math.sqrt(0.001 * start) + math.sqrt(0.001 * end))
    if length >= horizon:
        return residue_series(length, start, end, radius, frequency)
    c = (start - end) / (start + end)
    m = 250 * length ** 2 / (radius * (start + end))
    angle = math.acos(3 * c / 2 * math.sqrt(3 * m / (m + 1) ** 3)) / 3
    b = 2 * math.sqrt((m + 1) / (3 * m)) * math.cos(math.pi / 3 + angle)
    d1 = length / 2 * (1 + b)
    d2 = length - d1
    clearance = ((start - 500 * d1 ** 2 / radius) * d2 + (end - 500 * d2 ** 2 / radius) * d1) / length
    required = 17.456 * math.sqrt(d1 * d2 * wavelength / length)
    if clearance > required:
        return 0.0
    grazing_radius = 500 * (length / (math.sqrt(start) + math.sqrt(end))) ** 2
    loss = residue_series(length, start, end, grazing_radius, frequency)
    return 0.0 if loss < 0 else (1 - clearance / required) * loss


@numba.njit(cache=True)
def delta_bullington(d, h, start, end, radius, wavelength, frequency):
    """start and end are the heights of the terminals above sea level."""
    n, length = len(d), d[-1]
    v1 = v2 = 0.0  # smooth surface
    for i in range(1, n):
        step = d[i] - d[i - 1]
        v1 += step * (h[i] + h[i - 1])
        v2 += step * (h[i] * (2 * d[i] + d[i - 1]) + h[i - 1] * (d[i] + 2 * d[i - 1]))
    surface_start, surface_end = (2 * v1 * length - v2) / length ** 2, (v2 - v1 * length) / length ** 2
    highest = angle_start = angle_end = -1e9
    for i in range(1, n - 1):
        above = h[i] - (start * (length - d[i]) + end * d[i]) / length
        highest = max(highest, above)
        angle_start = max(angle_start, above / d[i])
        angle_end = max(angle_end, above / (length - d[i]))
    if highest > 0:
        surface_start -= highest * angle_start / (angle_start + angle_end)
        surface_end -= highest * angle_end / (angle_start + angle_end)
    surface_start, surface_end = min(surface_start, h[0]), min(surface_end, h[-1])
    start_smooth, end_smooth = start - surface_start, end - surface_end

    real = bullington(d, h, start, end, radius, wavelength)
    smooth = bullington(d, np.zeros(n), start_smooth, end_smooth, radius, wavelength)
    sphere = spherical_earth(length, start_smooth, end_smooth, radius, wavelength, frequency)
    return real + max(sphere - smooth, 0.0)


@numba.njit(cache=True)
def _along(height, antenna, spacing, receiver, radius, wavelength):
    n = len(height)
    d = np.arange(n) * spacing / 1e3
    h = height.astype(np.float64)
    loss = np.zeros(n)
    for j in range(3, n):
        loss[j] = delta_bullington(d[:j + 1], h[:j + 1], h[0] + antenna, h[j] + receiver, radius, wavelength,
                                   0.299792458 / wavelength)
    return loss


def loss_along_path(height, antenna):
    return _along(height, antenna, SPACING, RECEIVER_HEIGHT, EARTH_RADIUS / 1e3, WAVELENGTH)
