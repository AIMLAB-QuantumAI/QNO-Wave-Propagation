"""ITU-R P.526 and Deygout as predictions, with and without a fitted correction."""
import numpy as np

from qno.terrain.data import load_links, load_paths
from qno.terrain.setting import FIRST_RECEIVER, POWER_FLOOR


def power_from(loss):
    return np.maximum(-np.nan_to_num(loss), POWER_FLOOR)


def fit_correction(prediction, power):
    return np.polyfit(prediction.ravel().astype(float), power.ravel().astype(float), 5)


def path_formulas():
    training = load_paths("train")
    part = slice(0, 4000), slice(FIRST_RECEIVER, None)
    curves = {name: fit_correction(power_from(getattr(training, name)[part]), training.power[part])
              for name in ("itu", "deygout")}
    return {"itu": lambda paths: power_from(paths.itu),
            "itu_corrected": lambda paths: np.polyval(curves["itu"], power_from(paths.itu).astype(float)),
            "deygout_corrected": lambda paths: np.polyval(curves["deygout"], power_from(paths.deygout).astype(float))}


def link_formulas(split="test", links=slice(None)):
    predictions = {}
    training, tested = load_paths("train"), load_paths(split)
    _, power, path, receiver = load_links("train")
    _, _, test_path, test_receiver = load_links(split)
    for name in ("itu", "deygout"):
        curve = fit_correction(power_from(getattr(training, name)[path, receiver]), power)
        plain = power_from(getattr(tested, name)[test_path[links], test_receiver[links]]).astype(float)
        predictions[name], predictions[name + "_corrected"] = plain, np.polyval(curve, plain)
    del predictions["deygout"]
    return predictions
