"""Trained models on grids of 7.5 and 30 m, without new training.

The reference at 7.5 m is the solver on linearly interpolated heights.  "7.5r" and "30r" run the model on the 15 m grid
and interpolate.
"""
import argparse
from multiprocessing import Pool

import numpy as np

from qno.folders import RESULTS, choose_device, write_json
from qno.models.catalog import TrainedModel, run_names
from qno.terrain.data import load_paths
from qno.terrain.inputs import link_inputs, path_inputs
from qno.terrain.setting import DISTANCE, FIRST_RECEIVER, POWER_FLOOR
from qno.terrain.solver import solve

FINE, COARSE = np.arange(2048) * 7.5, np.arange(512) * 30.0
PATH_NAMES = ("qfn", "ph16probn", "cvq", "fno32", "fno16", "unet34", "unet17")
LINK_NAMES = ("qdon24", "qon600", "tfq600", "tfq240", "don20", "mlp36")


def resample(values, old, new):
    return np.stack([np.interp(new, old, row) for row in values]).astype(np.float32)


def solve_fine(job):
    height, antenna = job
    fine = np.interp(FINE[:2047], DISTANCE, height.astype(float))
    return solve(fine, antenna, spacing=7.5).astype(np.float32)


def fine_reference(paths, workers):
    """Mean power over 75 m at 2047 receivers in steps of 7.5 m."""
    with Pool(workers) as pool:
        power = np.stack(pool.map(solve_fine, zip(paths.height, paths.antenna), chunksize=4)).astype(np.float64)
    j = np.arange(2047)  # average over receivers 15 m apart
    linear = 10 ** (power / 10)
    window = [linear[:, np.clip(j + shift, j % 2, 2046 - j % 2)] for shift in (-4, -2, 0, 2, 4)]
    return np.maximum(10 * np.log10(np.mean(window, 0)), POWER_FLOOR)


def rmse(prediction, power):
    return float(np.sqrt(np.mean((prediction - power) ** 2)))


def path_models(paths, reference):
    far = FINE[:2047] >= DISTANCE[FIRST_RECEIVER]
    grids = {"15": (paths.height, DISTANCE), "7.5": (resample(paths.height, DISTANCE, FINE), FINE),
             "30": (paths.height[:, ::2], COARSE),
             "30r": (resample(paths.height[:, ::2], COARSE, DISTANCE), DISTANCE)}
    results, device = {}, choose_device()
    for name in PATH_NAMES:
        errors = []
        for run in run_names(name):
            model = TrainedModel(run, device)
            power = {grid: model.power(path_inputs(height, paths.antenna, distance), batch=50)
                     for grid, (height, distance) in grids.items()}
            fine = resample(power["15"], DISTANCE, FINE[:2047])
            errors.append({"15": rmse(power["15"][:, FIRST_RECEIVER:], paths.power[:, FIRST_RECEIVER:]),
                           "7.5": rmse(power["7.5"][:, :2047][:, far], reference[:, far]),
                           "30": rmse(power["30"][:, FIRST_RECEIVER // 2:], paths.power[:, FIRST_RECEIVER::2]),
                           "7.5r": rmse(fine[:, far], reference[:, far]),
                           "30r": rmse(power["30r"][:, FIRST_RECEIVER::2], paths.power[:, FIRST_RECEIVER::2])})
        results[name] = {grid: float(np.mean([error[grid] for error in errors])) for grid in errors[0]}
        print(name, {grid: round(value, 2) for grid, value in results[name].items()}, "dB", flush=True)
    return results


def link_models(paths, reference):
    fine = np.stack([np.interp(FINE, DISTANCE, height.astype(float)) for height in paths.height])
    grids = {"15": (paths.height, 15.0, np.arange(20, 1024, 4)), "7.5": (fine, 7.5, np.arange(41, 2047, 8)),
             "30": (paths.height[:, ::2], 30.0, np.arange(10, 512, 2))}
    links = {}
    for grid, (heights, spacing, receivers) in grids.items():
        inputs = [link_inputs(h, a, receivers, spacing) for h, a in zip(heights, paths.antenna)]
        power = reference[:, receivers] if grid == "7.5" else paths.power[:, receivers * int(spacing // 15)]
        links[grid] = np.concatenate(inputs), power.ravel()
    results = {}
    for name in LINK_NAMES:
        models = [TrainedModel(run) for run in run_names(name)]
        results[name] = {grid: float(np.mean([rmse(model.power(inputs), power) for model in models]))
                         for grid, (inputs, power) in links.items()}
        print(name, {grid: round(value, 2) for grid, value in results[name].items()}, "dB", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    test_paths = load_paths("test")
    fine_power = fine_reference(test_paths, parser.parse_args().workers)
    write_json(RESULTS / "terrain" / "grids.json",
               {**path_models(test_paths, fine_power), **link_models(test_paths, fine_power)})
