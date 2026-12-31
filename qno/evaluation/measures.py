import numpy as np

from qno.folders import RESULTS, write_json
from qno.terrain.data import load_map, load_paths, load_sites
from qno.terrain.setting import (DIRECTIONS, DISTANCE, FIRST_RECEIVER, POWER_FLOOR, SERVICE_LIMIT, SITES,
                                 free_space_loss, served)

NEAR_LIMIT = 10.0  # dB around the service limit


def path_measures(prediction, power):
    """RMSE and median error in dB, correct service decisions in %."""
    error = (prediction - power)[:, FIRST_RECEIVER:]
    same = (served(prediction) == served(power))[:, FIRST_RECEIVER:]
    return dict(rmse=float(np.sqrt(np.mean(error ** 2))), median=float(np.median(np.abs(error))),
                correct=100 * float(same.mean()))


def link_measures(prediction, power, distance):
    prediction = np.maximum(np.asarray(prediction, float), POWER_FLOOR)
    power = np.asarray(power, float)
    same = served(prediction, distance) == served(power, distance)
    near = np.abs(free_space_loss(distance) - power - SERVICE_LIMIT) <= NEAR_LIMIT
    error = prediction - power
    return dict(rmse=float(np.sqrt(np.mean(error ** 2))), median=float(np.median(np.abs(error))),
                correct=100 * float(same.mean()), near_limit=100 * float(same[near].mean()))


def served_area(power, usable):
    """Share of the area that each site serves, (regions, 8).

    A path stands for a sector around the site, so its receivers count with their distance.
    """
    shape = (-1, SITES, DIRECTIONS)
    weight = usable.reshape(shape)[..., None] * DISTANCE[FIRST_RECEIVER:]
    yes = np.where(np.isfinite(power), served(power), False)[:, FIRST_RECEIVER:]
    return (yes.reshape(*weight.shape) * weight).sum((2, 3)) / weight.sum((2, 3))


def site_result(choice, area):
    """Per region: best site chosen (0 or 100) and area lost against the best site in %."""
    chosen = area[np.arange(len(area)), choice]
    return 100.0 * (chosen >= area.max(1) - 1e-12), 100 * (1 - chosen / area.max(1))


class WholePathTest:
    def __init__(self):
        self.parts = {"paths": load_paths("test"), "sites": load_sites(), "map": load_map()}
        sites = self.parts["sites"]
        self.area = served_area(sites.power, sites.usable)

    def measure(self, power):
        choice = served_area(power["sites"], self.parts["sites"].usable).argmax(1)
        best, lost = site_result(choice, self.area)
        return dict(paths=path_measures(power["paths"], self.parts["paths"].power),
                    sites=dict(best=float(best.mean()), area_lost=float(lost.mean())),
                    map=path_measures(power["map"], self.parts["map"].power),
                    chosen_sites=choice.tolist())

    def save(self, name, result):
        write_json(RESULTS / "terrain" / "whole_paths" / f"{name}.json", result)
        paths, sites = result["paths"], result["sites"]
        print(f"{name}: {paths['rmse']:.2f} dB, {paths['correct']:.1f} % correct, best site in {sites['best']:.0f} % "
              f"of the regions, {sites['area_lost']:.2f} % less area", flush=True)

    def save_truth(self):
        area = self.area
        write_json(RESULTS / "terrain" / "served_area.json",
                   dict(mean_of_best_site=100 * float(area.max(1).mean()),
                        area_lost_by_a_random_site=100 * float((1 - area.mean(1) / area.max(1)).mean()),
                        served_area=area.tolist()))
