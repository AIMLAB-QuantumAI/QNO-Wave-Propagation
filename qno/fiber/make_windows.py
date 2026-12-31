"""Windows of the fiber example, takes several minutes on a CPU.

8000 training and 1000 validation windows with launch powers from -10 to 14 dBm, 200 test windows at each of 13 powers.
dispersed: dispersion only, received: dispersion, loss, and Kerr effect.
"""
import numpy as np

from qno.fiber.link import disperse, random_windows, split_step
from qno.folders import DATA

FILE = DATA / "fiber" / "windows.npz"
TEST_POWERS = np.arange(-10, 15, 2)  # dBm


def windows(number, seed, power_dbm=None, chunk=1000):
    rng = np.random.default_rng(seed)
    launched = random_windows(number, rng)
    if power_dbm is None:
        power_dbm = rng.uniform(-10.0, 14.0, size=number)
    power = 10 ** (power_dbm / 10) * 1e-3
    received = []
    for i in range(0, number, chunk):
        received.append(split_step(launched[i:i + chunk], power[i:i + chunk]))
        print(f"seed {seed}: {min(i + chunk, number)} of {number} windows", flush=True)
    return dict(launched=launched.astype(np.complex64), dispersed=disperse(launched, power).astype(np.complex64),
                received=np.concatenate(received).astype(np.complex64), power_dbm=power_dbm.astype(np.float32))


if __name__ == "__main__":
    splits = {"train": windows(8000, 1), "val": windows(1000, 2),
              "test": windows(200 * len(TEST_POWERS), 3, np.repeat(TEST_POWERS, 200).astype(np.float64))}
    FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FILE, **{f"{split}_{key}": value for split, part in splits.items() for key, value in part.items()})
