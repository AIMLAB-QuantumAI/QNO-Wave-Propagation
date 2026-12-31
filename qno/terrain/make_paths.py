"""Training, validation, and test paths with the solver and both formulas.

19 tiles for training and validation, 5 other tiles for the test.
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from qno.terrain import deygout, itu_p526
from qno.terrain.data import FOLDER
from qno.terrain.solver import solve
from qno.terrain.tiles import TEST_TILES, TRAINING_TILES, random_paths

PART = 20  # paths per seed
NAMES = ("height", "antenna", "power", "itu", "deygout")


def references(height, antenna):
    return tuple(f(height, antenna).astype(np.float32)
                 for f in (solve, itu_p526.loss_along_path, deygout.loss_along_path))


def make_part(job):
    tile, seed = job
    height = random_paths(tile, PART, seed)
    antenna = np.random.default_rng(seed + 10 ** 6).uniform(20, 50, PART)
    power, itu, dey = (np.stack(a) for a in zip(*map(references, height, antenna)))
    return height, antenna.astype(np.float32), power, itu, dey, np.full(PART, tile)


def make_tiles(pool, tiles, parts, first_seed):
    jobs = sorted((tile, first_seed + 1000 * i + k) for i, tile in enumerate(tiles) for k in range(parts))
    results = []
    start = time.time()
    for result in pool.imap(make_part, jobs):
        results.append(result)
        if len(results) % 40 == 0 or len(results) == len(jobs):
            print(f"{len(results) * PART} of {len(jobs) * PART} paths, {time.time() - start:.0f} s", flush=True)
    return dict(zip(NAMES + ("tile",), (np.concatenate(a) for a in zip(*results))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    itu_p526.loss_along_path(np.zeros(16, np.float32), 30.0)  # compile before the processes start
    deygout.loss_along_path(np.zeros(16, np.float32), 30.0)
    with Pool(args.workers) as pool:
        training = make_tiles(pool, TRAINING_TILES, parts=22, first_seed=50000)
        test = make_tiles(pool, TEST_TILES, parts=4, first_seed=100)

    order = np.random.default_rng(0).permutation(len(training["antenna"]))
    arrays = {}
    for name, values in training.items():
        arrays["val_" + name], arrays["train_" + name] = values[order[:400]], values[order[400:]]
        arrays["test_" + name] = test[name]
    np.savez(FOLDER / "paths.npz", **arrays)
    print({name: values.shape for name, values in arrays.items() if name.endswith("height")})


if __name__ == "__main__":
    main()
