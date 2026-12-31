"""48 random receivers from every path for the single-link models.  Run make_paths first."""
import numpy as np

from qno.terrain.data import FOLDER, load_paths
from qno.terrain.inputs import link_inputs
from qno.terrain.setting import FIRST_RECEIVER, RECEIVERS

LINKS_PER_PATH = 48


def main():
    rng = np.random.default_rng(5)
    arrays = {}
    for split in ("train", "val", "test"):
        paths = load_paths(split)
        receiver = np.sort(rng.integers(FIRST_RECEIVER, RECEIVERS, (len(paths), LINKS_PER_PATH)), 1)
        inputs = [link_inputs(h, a, r) for h, a, r in zip(paths.height, paths.antenna, receiver)]
        arrays[split + "_inputs"] = np.concatenate(inputs)
        arrays[split + "_power"] = np.take_along_axis(paths.power, receiver, 1).ravel()
        arrays[split + "_path"] = np.repeat(np.arange(len(paths)), LINKS_PER_PATH)
        arrays[split + "_receiver"] = receiver.ravel()
        print(split, arrays[split + "_inputs"].shape, flush=True)
    np.savez(FOLDER / "links.npz", **arrays)


if __name__ == "__main__":
    main()
