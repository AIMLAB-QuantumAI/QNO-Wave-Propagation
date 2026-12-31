#!/usr/bin/env bash
# usage: scripts/reproduce_training.sh [terrain | fiber]     5 h and 4 h on one GPU, default: both
set -e
cd "$(dirname "$0")/.."

if [ "$1" != "fiber" ]; then
  python - <<'PYTHON'
from qno.models.catalog import LINK_MODELS, PATH_MODELS, SEEDS
from qno.training import train_circuit, train_link, train_path

for name, model in PATH_MODELS.items():
    for seed in SEEDS[:1] if name in ("fno22k68", "fno32k32") else SEEDS:
        train_path.train(name, model["rate"], seed)
for name, model in LINK_MODELS.items():
    if model["kind"] in ("tfq", "qon"):
        train_circuit.train(name, model["rate"])
    else:
        for seed in SEEDS:
            train_link.train(name, model["rate"], seed)
PYTHON
fi

if [ "$1" != "terrain" ]; then
  python - <<'PYTHON'
from qno.fiber.models import MODELS, SEEDS
from qno.fiber.train import train

for name, model in MODELS.items():
    for fiber, rate in model["rates"].items():
        for seed in SEEDS:
            train(name, fiber, rate, seed)
PYTHON
fi
