"""Constants of the coverage problem.

A path starts at the base station and has 1024 receivers, one every 15 m.  Powers are in dB relative to free space.
"""
import math

import numpy as np

FREQUENCY_MHZ = 800.0
WAVELENGTH = 299.792458 / FREQUENCY_MHZ
WAVENUMBER = 2 * math.pi / WAVELENGTH

SPACING = 15.0  # m
RECEIVERS = 1024
DISTANCE = np.arange(RECEIVERS) * SPACING
RECEIVER_HEIGHT = 10.0     # m above the ground
SITE_ANTENNA = 30.0        # for the sites and the map
SITES, DIRECTIONS = 8, 16  # per region, per site

BEAM_WIDTH_DEG = 10.0  # half-power width
BEAM_WAIST = math.sqrt(2 * math.log(2)) / (WAVENUMBER * math.sin(math.radians(BEAM_WIDTH_DEG / 2)))
REFRACTION = 0.118e-6  # gradient of the modified refractive index (1/m)
EARTH_RADIUS = 8.5e6   # effective, in m

POWER_FLOOR = -50.0    # dB
FIRST_RECEIVER = 20    # losses and errors start at 300 m
SERVICE_LIMIT = 125.0  # path loss in dB


def free_space_loss(distance):
    return 20 * np.log10(4 * np.pi * np.maximum(np.asarray(distance, float), 1e-9) / WAVELENGTH)


def served(power, distance=DISTANCE, limit=SERVICE_LIMIT):
    return free_space_loss(distance) - power <= limit
