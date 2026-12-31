"""Candidate sites and coverage map from the test tiles.

sites: regions with 8 sites within 3 km of the center and 16 radial paths per site.  A region counts if at least 14
paths of every site stay within the slope limits of the solver.  Three test tiles give 50 regions each, the other two
give none in 6000 trials.
map: 360 radial paths around the first random position in N51W002 where all paths are usable and 40 to 60 % of the
receivers are served.
"""
import argparse
import itertools
import math
import time
from multiprocessing import Pool

import numpy as np

from qno.terrain.data import FOLDER
from qno.terrain.inputs import local_mean
from qno.terrain.make_paths import references
from qno.terrain.setting import DIRECTIONS, FIRST_RECEIVER, RECEIVERS, SITE_ANTENNA, SITES, SPACING, served
from qno.terrain.tiles import PIXELS, TEST_TILES, pixels_per_meter, radial_paths, read_tile

REGION_RADIUS = 3000.0
AZIMUTH = np.arange(DIRECTIONS) * math.pi / 8


def job(item):
    height, usable = item
    if not usable:
        return (np.full(RECEIVERS, np.nan, np.float32),) * 3
    return references(height, SITE_ANTENNA)


def solve_all(height, usable, workers):
    start = time.time()
    results = []
    with Pool(workers) as pool:
        for result in pool.imap(job, zip(height, usable), chunksize=16):
            results.append(result)
            if len(results) % 2000 == 0:
                print(f"{len(results)} of {len(height)} paths, {time.time() - start:.0f} s", flush=True)
    power, itu, deygout = (np.array(a) for a in zip(*results))
    return dict(power=power, itu=itu, deygout=deygout)


def random_regions(name, seed, trials=6000):
    rng = np.random.default_rng(seed)
    tile = read_tile(name)
    east, north = pixels_per_meter(name)
    margin_x, margin_y = 18500 * east, 18500 * north
    for _ in range(trials):
        x = rng.uniform(margin_x, PIXELS - margin_x)
        y = rng.uniform(margin_y, PIXELS - margin_y)
        radius = REGION_RADIUS * np.sqrt(rng.uniform(size=SITES))
        angle = rng.uniform(0, 2 * math.pi, SITES)
        column = np.repeat(x + radius * np.sin(angle) * east, DIRECTIONS)
        row = np.repeat(y + radius * np.cos(angle) * north, DIRECTIONS)
        height, usable = radial_paths(tile, name, column, row, np.tile(AZIMUTH, SITES))
        on_land = height.max(1).min() > 1
        if usable.reshape(SITES, DIRECTIONS).sum(1).min() >= 14 and on_land:
            yield height, usable


def make_sites(workers):
    search = {name: random_regions(name, 100 + i) for i, name in enumerate(TEST_TILES)}
    heights, flags, tiles = [], [], []
    for half in (1, 2):  # 25 regions per tile, twice
        for name in TEST_TILES:
            found = list(itertools.islice(search[name], 25))
            print(f"half {half}, tile {name}: {len(found)} regions", flush=True)
            heights += [height for height, _ in found]
            flags += [usable for _, usable in found]
            tiles += [name] * len(found) * SITES * DIRECTIONS
    height, usable = np.concatenate(heights), np.concatenate(flags)
    antenna = np.full(len(height), SITE_ANTENNA, np.float32)
    np.savez(FOLDER / "sites.npz", height=height, usable=usable, antenna=antenna, tile=np.array(tiles),
             **solve_all(height, usable, workers))
    print(f"{len(height)} paths, {usable.sum()} usable")


def make_map(workers, name="N51W002"):
    rng = np.random.default_rng(7)
    tile = read_tile(name)
    east, north = pixels_per_meter(name)
    margin_x, margin_y = 15400 * east, 15400 * north
    for _ in range(20000):
        x, y = rng.uniform(margin_x, PIXELS - margin_x), rng.uniform(margin_y, PIXELS - margin_y)
        for azimuth in (AZIMUTH, np.radians(np.arange(360.0))):
            n = len(azimuth)
            height, usable = radial_paths(tile, name, np.full(n, x), np.full(n, y), azimuth)
            if not usable.all():
                break
        if not usable.all():
            continue
        results = solve_all(height, usable, workers)
        share = served(local_mean(results["power"]))[:, FIRST_RECEIVER:].mean()
        print(f"{100 * share:.0f} % of the receivers served", flush=True)
        if 0.4 <= share <= 0.6:
            break
    offset = np.arange(-1100, 1101, 4) * SPACING  # square grid for the figure
    rows = np.clip((y + offset * north).round().astype(int), 0, PIXELS)
    columns = np.clip((x + offset * east).round().astype(int), 0, PIXELS)
    np.savez(FOLDER / "map.npz", height=height, antenna=np.full(360, SITE_ANTENNA, np.float32), **results,
             ground=tile[np.ix_(rows, columns)], offset=offset, tile=name, column=x, row=y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("sites", "map"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (make_sites if args.what == "sites" else make_map)(args.workers)


if __name__ == "__main__":
    main()
