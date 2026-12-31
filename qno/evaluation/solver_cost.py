"""usage: python -m qno.evaluation.solver_cost steps | times | modes

steps   error of the solver with longer steps
times   run times of solver and models (idle GPU)
modes   variance of the received power above some Fourier modes
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

from qno.evaluation.measures import path_measures
from qno.folders import RESULTS, write_json
from qno.models.catalog import build_path_model, settings_of
from qno.terrain.data import FOLDER, load_paths
from qno.terrain.inputs import local_mean
from qno.terrain.setting import RECEIVERS, SPACING
from qno.terrain.solver import solve, solve_batch


def coarse(job):
    height, antenna, skip = job
    power = solve(height[::skip], antenna, spacing=SPACING * skip)
    return np.interp(np.arange(RECEIVERS), np.arange(0, RECEIVERS, skip), power)


def steps():
    paths, results = load_paths("test"), {}
    height, antenna, power = paths.height[::4], paths.antenna[::4], paths.power[::4]
    with Pool(8) as pool:
        for skip in (2, 4, 6, 8, 12):
            prediction = np.array(pool.map(coarse, [(h, a, skip) for h, a in zip(height, antenna)]))
            measures = path_measures(local_mean(np.maximum(prediction, -300)), power)
            results[f"{SPACING * skip:g} m"] = measures["rmse"]
            print(f"steps of {SPACING * skip:g} m: {measures['rmse']:.2f} dB", flush=True)
    write_json(RESULTS / "terrain" / "coarse_steps.json", results)


def times():
    import torch

    arrays, results = np.load(FOLDER / "paths.npz"), {}  # ms per path
    height, antenna = arrays["test_height"][:256], arrays["test_antenna"][:256]

    def shortest(function, repetitions):
        function()
        values = []
        for _ in range(repetitions):
            torch.cuda.synchronize()
            start = time.perf_counter()
            function()
            torch.cuda.synchronize()
            values.append(time.perf_counter() - start)
        return min(values)

    with torch.no_grad():
        for skip, points in ((1, 129), (8, RECEIVERS)):  # 128 of the 1023 short steps
            seconds = shortest(lambda: solve_batch(height[:, :points], antenna, skip), 3)
            done = (points - 1) // skip
            results[f"solver, steps of {SPACING * skip:g} m"] = 1e3 * seconds / done * (1023 / skip) / len(height)
        x = torch.randn(1000, RECEIVERS, 4, device="cuda")
        for name in ("fno32", "fno16", "cvq", "qfn"):
            net = build_path_model(settings_of(name)).cuda().eval()
            results[name] = 1e3 * shortest(lambda: net(x), 10) / len(x)
    for name, value in results.items():
        print(f"{name}: {value:.4f} ms per path")
    write_json(RESULTS / "terrain" / "times.json", results)


def modes():
    power = load_paths("test").power.astype(float)
    power -= power.mean(1, keepdims=True)
    results = {}
    # a periodic path jumps from the last to the first receiver, the mirrored one does not
    for name, values, factor in (("periodic", power, 1), ("mirrored", np.concatenate([power, power[:, ::-1]], 1), 2)):
        spectrum = np.abs(np.fft.rfft(values, axis=1)) ** 2
        spectrum[:, 1:-1] *= 2
        below = np.cumsum(spectrum.sum(0)) / spectrum.sum()
        results[name] = {str(k): 100 * float(1 - below[factor * k - 1]) for k in (16, 32, 64, 128, 256)}
        print(name, {k: round(value, 2) for k, value in results[name].items()}, "% of the variance above this mode")
    write_json(RESULTS / "terrain" / "modes.json", results)


if __name__ == "__main__":
    tasks = dict(steps=steps, times=times, modes=modes)
    if len(sys.argv) != 2 or sys.argv[1] not in tasks:
        sys.exit(__doc__)
    tasks[sys.argv[1]]()
