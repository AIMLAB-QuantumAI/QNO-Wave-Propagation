"""Loading of the coverage data.

paths.npz   train_, val_, test_ (7960, 400, 400 paths) with height, antenna (m), tile, itu, deygout (losses in dB), and
            power (solver, dB relative to free space, before the local mean)
links.npz   48 receivers of every path with inputs, power (local mean), path, receiver
sites.npz   150 regions x 8 sites x 16 directions, same arrays and usable (slope limits of the solver, else NaN)
map.npz     360 directions around one site, same arrays and ground, offset (square height grid for the figure)
"""
import numpy as np

from qno.folders import DATA
from qno.terrain.inputs import local_mean

FOLDER = DATA / "terrain"


class Paths:
    def __init__(self, arrays, prefix=""):
        self.height = arrays[prefix + "height"]
        self.antenna = arrays[prefix + "antenna"]
        self.itu = arrays[prefix + "itu"]
        self.deygout = arrays[prefix + "deygout"]
        self.usable = arrays["usable"] if "usable" in arrays else np.ones(len(self.antenna), bool)
        self.power = np.full(self.height.shape, np.nan, np.float32)
        self.power[self.usable] = local_mean(arrays[prefix + "power"][self.usable])

    def __len__(self):
        return len(self.antenna)


def load_paths(split):
    return Paths(np.load(FOLDER / "paths.npz"), split + "_")


def load_sites():
    return Paths(np.load(FOLDER / "sites.npz"))


def load_map():
    return Paths(np.load(FOLDER / "map.npz"))


def load_links(split):
    arrays = np.load(FOLDER / "links.npz")
    return tuple(arrays[f"{split}_{name}"] for name in ("inputs", "power", "path", "receiver"))
