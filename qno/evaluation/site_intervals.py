"""Bootstrap over the 150 regions for the differences between two models in the choice of a site.

Uses the results of path_models and links_along_paths.
"""
import numpy as np

from qno.evaluation.measures import site_result
from qno.folders import RESULTS, read_json, write_json
from qno.models.catalog import run_names

FOLDER = RESULTS / "terrain"
ERRORS = "_1000runs_p0.001"
PAIRS = [("cvq", "fno16"), ("cvq", "unet17"), ("tfq240" + ERRORS, "mlp22")]
PAIRS += [(model, formula) for model in ("cvq", "tfq240" + ERRORS) for formula in ("itu", "deygout_corrected")]


def files_of(name):
    if name in ("itu", "deygout_corrected"):
        return [name]
    model, _, reading = name.partition("_")
    return [run + ("_" + reading if reading else "") for run in run_names(model)]


def main():
    area = np.array(read_json(FOLDER / "served_area.json")["served_area"])
    resampled = np.random.default_rng(0).integers(0, len(area), (20000, len(area)))

    def per_region(name):
        choices = [read_json(FOLDER / "whole_paths" / f"{file}.json")["chosen_sites"] for file in files_of(name)]
        return np.mean([site_result(np.array(choice), area) for choice in choices], 0)

    results = {}
    for first, second in PAIRS:
        for measure, a, b in zip(("best", "area_lost"), per_region(first), per_region(second)):
            low, high = np.percentile((a - b)[resampled].mean(1), [2.5, 97.5])
            results[f"{first} - {second}, {measure}"] = dict(first=a.mean(), second=b.mean(),
                                                             difference=(a - b).mean(), low=low, high=high)
            print(f"{first} - {second}, {measure}: {a.mean():.2f} and {b.mean():.2f}, "
                  f"difference {(a - b).mean():+.2f} [{low:+.2f}, {high:+.2f}]")
    write_json(FOLDER / "site_intervals.json", results)


if __name__ == "__main__":
    main()
