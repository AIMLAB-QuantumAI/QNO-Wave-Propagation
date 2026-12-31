import numpy as np

from qno.fiber.link import error_db
from qno.fiber.make_windows import FILE

TARGET = dict(dispersion="dispersed", kerr="received")


def load_windows(split, fiber):
    """Inputs (windows, 1024, 3), targets (windows, 1024, 2), and launch powers in dBm."""
    arrays = np.load(FILE)
    launched, power = arrays[f"{split}_launched"], arrays[f"{split}_power_dbm"].astype(float)
    received = arrays[f"{split}_{TARGET[fiber]}"]
    level = np.broadcast_to(((power - 2) / 12)[:, None], launched.shape)  # -10 ... 14 dBm to -1 ... 1
    inputs = np.stack([launched.real, launched.imag, level], -1).astype(np.float32)
    return inputs, np.stack([received.real, received.imag], -1).astype(np.float32), power


def to_field(values):
    return (values[..., 0] + 1j * values[..., 1]).astype(np.complex128)


def error_per_power(prediction, truth, power):
    return {f"{p:+.0f}": error_db(prediction[power == p], truth[power == p]) for p in np.unique(power)}
