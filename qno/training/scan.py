"""Choose the learning rate with seed 0 on the validation data, then train seeds 1 and 2.

usage: python -m qno.training.scan unet17
"""
import sys

from qno.folders import RESULTS, WEIGHTS, read_json
from qno.models.catalog import LINK_MODELS, PATH_MODELS
from qno.training import train_link, train_path

RATES = ["1e-4", "3e-4", "1e-3", "3e-3", "1e-2", "3e-2", "1e-1"]


def validation_error(name, rate, seed):
    run = f"{name}_lr{rate}_s{seed}"
    if (WEIGHTS / "terrain" / f"{run}.pt").exists():
        return read_json(RESULTS / "terrain" / "runs" / f"{run}.json")["validation_rmse"]
    return (train_path if name in PATH_MODELS else train_link).train(name, rate, seed)


def scan(name):
    errors = {i: validation_error(name, RATES[i], 0) for i in (2, 3, 4)}
    while True:
        best = min(errors, key=errors.get)
        missing = [i for i in (best - 1, best + 1) if 0 <= i < len(RATES) and i not in errors]
        if not missing:
            break
        errors.update({i: validation_error(name, RATES[i], 0) for i in missing})
    for seed in (1, 2):
        validation_error(name, RATES[best], seed)
    print(f"{name}: learning rate {RATES[best]}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or "scale" in {**PATH_MODELS, **LINK_MODELS}.get(sys.argv[1], "scale"):
        sys.exit(__doc__)
    scan(sys.argv[1])
