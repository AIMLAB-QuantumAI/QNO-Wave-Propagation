"""Elevation tiles and ground profiles.  Running this file downloads the 24 tiles (204 MB).

Source: Terrain Tiles on AWS (https://registry.opendata.aws/terrain-tiles), skadi format, 3601 x 3601 heights per tile.
"""
import gzip
import hashlib
import math
import urllib.request
from pathlib import Path

import numpy as np

from qno.folders import DATA
from qno.terrain.setting import DISTANCE, SPACING

SOURCE = "https://elevation-tiles-prod.s3.amazonaws.com/skadi"
FOLDER = DATA / "terrain" / "tiles"
CHECKSUMS = Path(__file__).with_name("tiles.sha256")

TEST_TILES = ["N36E126", "N47E003", "N51W002", "N50E009", "N38W085"]
TRAINING_TILES = ["N35E126", "N35E127", "N35E128", "N36E127", "N36E128", "N36W087", "N37E127", "N37E128", "N40W081",
                  "N42W077", "N46E002", "N47E001", "N47E002", "N48E003", "N49E009", "N49E014", "N51E010", "N52W001",
                  "N52W002"]
PIXELS = 3600                             # per degree
METERS_NORTH, METERS_EAST = 30.87, 30.92  # m per pixel, east at the equator


def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    expected = dict(reversed(line.split()) for line in CHECKSUMS.read_text().splitlines())
    for name in sorted(TRAINING_TILES + TEST_TILES):
        file = FOLDER / f"{name}.hgt.gz"
        if not file.exists():
            draft = file.with_suffix(".tmp")
            urllib.request.urlretrieve(f"{SOURCE}/{name[:3]}/{file.name}", draft)
            draft.replace(file)
        same = hashlib.sha256(file.read_bytes()).hexdigest() == expected[file.name]
        print(name, "ready" if same else "DIFFERS from the version used for the stored results", flush=True)


def read_tile(name):
    with gzip.open(FOLDER / f"{name}.hgt.gz") as f:
        heights = np.frombuffer(f.read(), dtype=">i2").reshape(PIXELS + 1, PIXELS + 1)
    return heights.astype(np.float32)[::-1]  # south first


def pixels_per_meter(name):
    latitude = float(name[1:3]) + 0.5
    return 1 / (METERS_EAST * math.cos(math.radians(latitude))), 1 / METERS_NORTH


def interpolate(tile, column, row):
    i = np.clip(row.astype(int), 0, PIXELS - 1)
    j = np.clip(column.astype(int), 0, PIXELS - 1)
    up, right = row - i, column - j
    corners = np.stack([tile[i, j], tile[i, j + 1], tile[i + 1, j], tile[i + 1, j + 1]])
    height = (corners[0] * (1 - up) * (1 - right) + corners[1] * (1 - up) * right
              + corners[2] * up * (1 - right) + corners[3] * up * right)
    return height, corners


def random_paths(name, count, seed, max_slope=15.0, max_change=15.0, min_relief=30.0):
    """Straight paths inside a tile, averaged over 135 m.  Too steep, too flat, or incomplete ones are drawn again."""
    rng = np.random.default_rng(seed)
    tile = read_tile(name)
    east, north = pixels_per_meter(name)
    paths = []
    while len(paths) < count:
        column, row, angle = rng.uniform(0, PIXELS), rng.uniform(0, PIXELS), rng.uniform(0, 2 * math.pi)
        columns = column + DISTANCE * math.cos(angle) * east
        rows = row + DISTANCE * math.sin(angle) * north
        if not (0 <= columns[-1] < PIXELS and 0 <= rows[-1] < PIXELS):
            continue
        height, corners = interpolate(tile, columns, rows)
        if corners.min() < -100:
            continue
        height = np.convolve(np.pad(np.maximum(height, 0.0), 4, mode="edge"), np.ones(9) / 9, mode="valid")
        slope = np.degrees(np.arctan(np.diff(height) / SPACING))
        if np.abs(slope).max() > max_slope or np.abs(np.diff(slope)).max() > max_change:
            continue
        if np.ptp(height) >= min_relief:
            paths.append(height)
    return np.array(paths, dtype=np.float32)


def radial_paths(tile, name, column, row, azimuth, max_slope=15.0, max_change=15.0):
    """Paths from given pixels, azimuth clockwise from north (rad), and whether the solver can handle them."""
    east, north = pixels_per_meter(name)
    columns = column[:, None] + DISTANCE * np.sin(azimuth)[:, None] * east
    rows = row[:, None] + DISTANCE * np.cos(azimuth)[:, None] * north
    height = np.maximum(interpolate(tile, columns, rows)[0], 0.0)
    padded = np.pad(height, ((0, 0), (4, 4)), mode="edge")
    total = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), 1)
    height = (total[:, 9:] - total[:, :-9]) / 9
    slope = np.degrees(np.arctan(np.diff(height, axis=1) / SPACING))
    usable = (np.abs(slope).max(1) <= max_slope) & (np.abs(np.diff(slope, axis=1)).max(1) <= max_change)
    return height.astype(np.float32), usable


if __name__ == "__main__":
    download()
