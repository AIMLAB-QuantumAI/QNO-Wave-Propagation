import json
import os
from pathlib import Path

# QNO_DATA, QNO_WEIGHTS, and QNO_RESULTS replace the folders of the repository
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("QNO_DATA", ROOT / "data"))
WEIGHTS = Path(os.environ.get("QNO_WEIGHTS", ROOT / "weights"))
RESULTS = Path(os.environ.get("QNO_RESULTS", ROOT / "results"))


def choose_device():
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    if "QNO_GPU_FRACTION" in os.environ:
        torch.cuda.set_per_process_memory_fraction(float(os.environ["QNO_GPU_FRACTION"]))
    return "cuda"


def read_json(file):
    with open(file) as f:
        return json.load(f)


def write_json(file, value):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    draft = file.with_name(file.name + ".tmp")  # an interrupted run leaves no half-written file
    with open(draft, "w") as f:
        json.dump(value, f, indent=1)
        f.write("\n")
    os.replace(draft, file)


def add_to_json(file, entries):
    file = Path(file)
    value = read_json(file) if file.exists() else {}
    value.update(entries)
    write_json(file, value)
